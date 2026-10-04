"""Synthetic speech features and the three supplied production classifiers.

The calibrated SVM is evaluated from its exported support vectors. This keeps
the supplied decision function and Platt calibration without loading a pickle
or depending on the scikit-learn version used to train it.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.special import expit

from ._vendor import synthetic_features as generator
from .audio import ffmpeg_executable

SVM_MODEL_SCORE_THRESHOLD_FOR_SPAM = 0.5683
WEIGHTED_MODEL_SCORE_THRESHOLD_FOR_SPAM = 0.5262
LOGISTIC_MODEL_SCORE_THRESHOLD_FOR_SPAM = 0.5828

THRESHOLDS = {
    "svm": SVM_MODEL_SCORE_THRESHOLD_FOR_SPAM,
    "weighted": WEIGHTED_MODEL_SCORE_THRESHOLD_FOR_SPAM,
    "logistic": LOGISTIC_MODEL_SCORE_THRESHOLD_FOR_SPAM,
}

_ASSET_NAMES = (
    "weighted_model_v1_on_prod.json",
    "logistic_model_v1_on_prod.json",
    "svm_model_v1_on_prod.json",
    "svm_model_v1_on_prod.npz",
)


def synthetic_verdict(scores: Mapping[str, float]) -> bool:
    """True if any supplied model score is strictly above its cutoff.

    Missing/nonfinite scores are errors rather than an implicit real verdict.
    Equality to a threshold does not trigger the requested verdict.
    """
    for name in THRESHOLDS:
        if name not in scores or not np.isfinite(float(scores[name])):
            raise ValueError(f"Missing or nonfinite synthetic score: {name}")
        if not 0.0 <= float(scores[name]) <= 1.0:
            raise ValueError(f"Synthetic score outside [0, 1]: {name}")
    return any(float(scores[name]) > threshold for name, threshold in THRESHOLDS.items())


class SyntheticRiskScorer:
    """Extract bypass-refusal features and evaluate all three bundled models.

    ``model_dir`` may override the four production assets as a complete set.
    The default requires no repository path, network request, or database.
    """

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = (
            Path(model_dir).expanduser().resolve()
            if model_dir is not None
            else Path(__file__).parent / "assets" / "synthetic"
        )
        for name in _ASSET_NAMES:
            if not (self.model_dir / name).is_file():
                raise FileNotFoundError(f"Synthetic model asset missing: {self.model_dir / name}")
        self._weighted = self._load_json(_ASSET_NAMES[0])
        self._logistic = self._load_json(_ASSET_NAMES[1])
        self._svm = self._load_json(_ASSET_NAMES[2])
        self.features = tuple(generator.FEATURE_KEYS)
        for model in (self._weighted, self._logistic, self._svm):
            if tuple(model.get("features", ())) != self.features:
                raise ValueError("Synthetic model feature order differs from the feature generator")

        with np.load(self.model_dir / _ASSET_NAMES[3], allow_pickle=False) as support:
            self._support_vectors = np.array(support["support_vectors"], dtype=np.float64)
            self._dual_coef = np.array(support["dual_coef"], dtype=np.float64)
            self._intercept = float(support["intercept"].item())
            self._gamma = float(support["gamma"].item())
            if support["kernel"].item() != "rbf" or not np.array_equal(support["classes"], [0, 1]):
                raise ValueError("Only the supplied binary RBF SVM export is supported")
        if (
            self._support_vectors.ndim != 2
            or self._support_vectors.shape[1] != len(self.features)
            or self._dual_coef.shape != (len(self._support_vectors),)
        ):
            raise ValueError("Invalid SVM support vector dimensions")
        for value in (self._support_vectors, self._dual_coef, self._intercept, self._gamma):
            if not np.all(np.isfinite(value)):
                raise ValueError("SVM export contains nonfinite values")
        if self._gamma <= 0.0:
            raise ValueError("SVM kernel gamma must be positive")

        weights = np.array([self._weighted["weights"][key] for key in self.features], dtype=np.float64)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("Invalid weighted model weights")
        # Match the source inference script's conditional renormalization.
        self._weights = weights if np.isclose(weights.sum(), 1.0, rtol=1e-6, atol=1e-8) else weights / weights.sum()
        self._calibrators: list[tuple[np.ndarray, np.ndarray]] = []
        for key in self.features:
            calibrator = self._weighted["calibrators"][key]
            x = np.asarray(calibrator["x"], dtype=np.float64)
            y = np.asarray(calibrator["y"], dtype=np.float64)
            if (
                x.ndim != 1 or y.shape != x.shape or len(x) < 2
                or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                or np.any(np.diff(x) < 0)
            ):
                raise ValueError(f"Invalid weighted calibrator: {key}")
            self._calibrators.append((x, y))
        self._params = generator.relaxed_params(
            generator.SyntheticSpeechParams(), bypass_refusal=True, force_pause_stats=True
        )

    def _load_json(self, name: str) -> dict[str, Any]:
        return json.loads((self.model_dir / name).read_text(encoding="utf-8"))

    @property
    def cache_identity(self) -> str:
        """Digest of model data, algorithm code, and effective cutoff values."""
        digest = hashlib.sha256()
        for name in _ASSET_NAMES:
            digest.update(name.encode())
            digest.update((self.model_dir / name).read_bytes())
        digest.update(Path(generator.__file__).read_bytes())
        digest.update(Path(__file__).read_bytes())
        digest.update(json.dumps(THRESHOLDS, sort_keys=True).encode())
        return f"synthetic:{digest.hexdigest()}"

    def _standardize(self, row: np.ndarray, model: Mapping[str, Any]) -> np.ndarray:
        standardisation = model["standardisation"]
        mu = np.array([standardisation[key]["mu"] for key in self.features], dtype=np.float64)
        sigma = np.array([standardisation[key]["sigma"] for key in self.features], dtype=np.float64)
        sigma = np.where(sigma < 1e-12, 1.0, sigma)
        return (row - mu) / sigma

    def score_features(self, features: Mapping[str, float]) -> dict[str, float]:
        """Score a complete finite raw feature mapping, useful for audit/replay."""
        try:
            row = np.array([float(features[key]) for key in self.features], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("A complete numeric synthetic feature mapping is required") from exc
        if not np.all(np.isfinite(row)):
            raise ValueError("Synthetic features must all be finite")

        subscores = np.array(
            [np.interp(value, x, y, left=y[0], right=y[-1])
             for value, (x, y) in zip(row, self._calibrators)],
            dtype=np.float64,
        )
        weighted = float(np.clip(subscores @ self._weights, 0.0, 1.0))

        logistic_z = self._standardize(row, self._logistic)
        coefficients = np.array([self._logistic["coefficients"][key] for key in self.features])
        logistic = float(expit(float(self._logistic["intercept"]) + logistic_z @ coefficients))

        svm_z = self._standardize(row, self._svm)
        squared_distances = np.sum((self._support_vectors - svm_z) ** 2, axis=1)
        kernel_values = np.exp(-self._gamma * squared_distances)
        decision = float(kernel_values @ self._dual_coef + self._intercept)
        svm = float(expit(float(self._svm["platt"]["A"]) * decision + float(self._svm["platt"]["B"])))
        scores = {"svm": svm, "weighted": weighted, "logistic": logistic}
        synthetic_verdict(scores)  # Validate scores before exposing them.
        return scores

    def analyze(self, audio_filepath: str | Path) -> dict[str, Any]:
        """Analyze a local audio file using the source bypass-refusal pathway.

        Features use a mono 16 kHz PCM16 WAV converted from the original recording,
        with no loudness normalization.
        An unavailable feature extraction returns null scores/verdict; decode
        failures raise an actionable exception instead of fabricating scores.
        """
        with tempfile.TemporaryDirectory(prefix="crows-synthetic-") as tmp:
            converted = Path(tmp) / "processed.wav"
            subprocess.run(
                [ffmpeg_executable(), "-nostdin", "-y", "-i", str(audio_filepath),
                 "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(converted)],
                check=True, capture_output=True,
            )
            loaded = generator.load_audio_dual(converted, metrics_sr=16_000, synthetic_sr=48_000)
        audio = loaded.synthetic_audio if loaded.synthetic_audio is not None else loaded.metrics_audio
        sr = loaded.synthetic_sr if loaded.synthetic_sr is not None else loaded.metrics_sr
        if len(audio) == 0:
            raise ValueError("Audio is empty")
        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains nonfinite samples")
        analysis = generator.AnalysisParams()
        acoustic = generator.compute_acoustic_metrics(audio, sr, analysis)
        calibration = generator.calibration_from_buffer(
            audio, sr, source_sr=loaded.source_sr, source_channels=loaded.source_channels
        )
        metrics = generator.compute_synthetic_speech_metrics(
            audio, sr, params=self._params, acoustic=acoustic, calibration=calibration
        )
        quality = {
            "bypass_refusal": True,
            "force_pause_stats": True,
            "source_sample_rate": loaded.source_sr,
            "analysis_sample_rate": sr,
            "source_channels": loaded.source_channels,
            "acoustic_metrics": asdict(acoustic),
            "calibration": asdict(calibration),
            "feature_available": dict(metrics.feature_available),
            "feature_zscores": dict(metrics.feature_zscores),
            "feature_subscores": dict(metrics.subscores),
            "feature_extraction_confidence": float(metrics.confidence),
            "heuristic_suspicion_score": float(metrics.suspicion_score),
            "reasons": list(metrics.reasons),
            "analyzed_frame_count": metrics.analyzed_frame_count,
            "voiced_frame_count": metrics.voiced_frame_count,
            "voiced_duration_sec": metrics.voiced_duration_sec,
        }
        result: dict[str, Any] = {
            "available": metrics.available,
            "features": None,
            "predicted_synthetic_risk_scores": None,
            "predicted_synthetic_risk_verdict": None,
            "thresholds": dict(THRESHOLDS),
            "threshold_exceeded": None,
            "quality": quality,
            "refused_reason": metrics.refused_reason or None,
            "feature_algorithm": self._params.algorithm_version,
            "model_versions": {
                "svm": self._svm["version"],
                "weighted": self._weighted["version"],
                "logistic": self._logistic["version"],
            },
        }
        if metrics.available:
            features = generator.raw_feature_values(metrics)
            scores = self.score_features(features)
            result.update(
                features=features,
                predicted_synthetic_risk_scores=scores,
                predicted_synthetic_risk_verdict=synthetic_verdict(scores),
                threshold_exceeded={name: scores[name] > threshold for name, threshold in THRESHOLDS.items()},
            )
        return result
