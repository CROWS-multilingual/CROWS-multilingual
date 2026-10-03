"""Three-model language identification and source-grounded language groups."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from .audio import load_audio
from .embeddings import load_speechbrain_classifier

ECAPA_LID_MODEL_ID = "speechbrain/lang-id-voxlingua107-ecapa"
ECAPA_LID_REVISION = "0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9"
MMS_LID_MODEL_ID = "facebook/mms-lid-1024"
MMS_LID_REVISION = "6216408c37833201358b509224b019312577dd70"

# SpeechBrain/Whisper historical codes and common target-language names.
_ALIASES = {
    "iw": "he", "jw": "jv", "fil": "tl", "tgl": "tl",
    "arabic": "ar", "german": "de", "english": "en", "spanish": "es",
    "french": "fr", "hindi": "hi", "indonesian": "id", "japanese": "ja",
    "korean": "ko", "marathi": "mr", "portuguese": "pt", "russian": "ru",
    "turkish": "tr", "urdu": "ur", "vietnamese": "vi", "chinese": "zh",
    "mandarin": "cmn", "mandarin chinese": "cmn", "unknown": "unknown",
    "filipino": "tl", "javanese": "jv", "malay": "ms", "swahili": "sw",
    "punjabi": "pa", "farsi": "fa", "persian": "fa",
}


def normalize_language_code(value: str | None) -> str:
    """Normalize labels, ISO-3 and BCP-47 codes; preserve language varieties.

    In particular, MMS ``cmn``/``yue`` remain distinct codes rather than being
    collapsed into Mandarin, so the notebook's explicit group can apply.
    """
    if value is None:
        return "unknown"
    code = str(value).strip().lower().split(":", 1)[0].strip()
    code = _ALIASES.get(code, code)
    code = code.replace("_", "-").split("-", 1)[0]
    code = _ALIASES.get(code, code)
    if not code:
        return "unknown"
    # pycountry.lookup('en') can match the language named "En" (enc), and
    # lookup('ko') can match the language named "Ko" (fuj). Exact code fields
    # must take precedence over names.
    if len(code) == 2:
        return code
    try:
        import pycountry

        if len(code) == 3:
            language = pycountry.languages.get(alpha_3=code)
            if language is None:
                language = pycountry.languages.get(bibliographic=code)
            if language is None:
                return code
        else:
            language = pycountry.languages.lookup(code)
        resolved = getattr(language, "alpha_2", language.alpha_3)
        return _ALIASES.get(resolved, resolved)
    except LookupError:
        return code


def language_groups() -> dict[str, list[str]]:
    """Return observed+linguistic groups copied from inspection notebook cell 1."""
    resource = files("crows_multilingual").joinpath("assets/language_groups.json")
    return json.loads(resource.read_text(encoding="utf-8"))["groups"]


def accepted_language_group(target_language: str) -> tuple[str, list[str], str]:
    target = normalize_language_code(target_language)
    if target in {"unknown", "und"}:
        raise ValueError("A valid target language is required for LID grouping.")
    # Mandarin is the Chinese target represented by 'zh' in the source notebook.
    target = "zh" if target == "cmn" else target
    groups = language_groups()
    if target in groups:
        members = list(dict.fromkeys(normalize_language_code(v) for v in groups[target]))
        return target, members, "notebook_observed_plus_linguistic"
    return target, [target], "exact_language_fallback_no_notebook_group"


def _ranked_entries(prediction: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not prediction or prediction.get("status", "ok") != "ok":
        return []
    ranked = prediction.get("top_k_predictions")
    if ranked is not None:
        return list(ranked)
    scores = prediction.get("top_k_languages", {})
    return [
        {"language": language, "confidence": float(score)}
        for language, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
    ]


def _notebook_predicate(whisper: list[dict[str, Any]], votes: int, accepted: set[str]) -> bool:
    present = [normalize_language_code(p["language"]) in accepted for p in whisper[:3]]
    present += [False] * (3 - len(present))
    confidence_gap = float(whisper[0]["confidence"]) - float(whisper[1]["confidence"])
    p1, p2, p3 = present
    return bool(
        (p1 and confidence_gap > 0.1 and votes >= 1)
        or (p1 and confidence_gap <= 0.1 and votes >= 2)
        or (not p1 and p2 and confidence_gap <= 0.1 and votes >= 2)
        or ((p2 or p3) and votes >= 3)
    )


def evaluate_language_group(
    target_language: str,
    predictions: Mapping[str, Mapping[str, Any]],
    google_language: str | None = None,
) -> dict[str, Any]:
    """Apply notebook cell 23 predicates, bounding genuinely missing signals.

    Each ECAPA/MMS top-three label is a separate vote, as in the source SQL.
    Google Speech audio LID is the seventh optional vote. Google Translate text
    language detection cannot stand in for it. If a missing signal could change
    the verdict, the verdict is indeterminate and the boolean is ``None``.
    """
    target, members, source = accepted_language_group(target_language)
    accepted = set(members)
    votes, missing_votes = 0, 0
    match: dict[str, bool | None] = {}
    missing: list[str] = []
    for model in ("ecapa", "mms"):
        ranked = _ranked_entries(predictions.get(model))[:3]
        votes += sum(normalize_language_code(p["language"]) in accepted for p in ranked)
        missing_votes += max(0, 3 - len(ranked))
        if len(ranked) < 3:
            missing.append(f"{model}_top3")
        match[model] = normalize_language_code(ranked[0]["language"]) in accepted if ranked else None
    if google_language and normalize_language_code(google_language) not in {"unknown", "und"}:
        votes += int(normalize_language_code(google_language) in accepted)
    else:
        missing_votes += 1
        missing.append("google_speech_audio_lid")
    whisper = _ranked_entries(predictions.get("whisper"))[:3]
    match["whisper"] = normalize_language_code(whisper[0]["language"]) in accepted if whisper else None
    confidence_gap = None
    expected: bool | None = None
    # Source predicates use p1/p2 scores and can fall back to p3; all three are
    # required to make either bound complete.
    if len(whisper) >= 3:
        confidence_gap = float(whisper[0]["confidence"]) - float(whisper[1]["confidence"])
        lower = _notebook_predicate(whisper, votes, accepted)
        upper = _notebook_predicate(whisper, votes + missing_votes, accepted)
        if lower == upper:
            expected = lower
    else:
        missing.append("whisper_top3")
    verdict = (
        "Expected-Utterance-language" if expected is True else
        "Unexpected-Utterance-language" if expected is False else
        "Insufficient-LID-evidence"
    )
    return {
        "target_language": target,
        "accepted_languages": members,
        "group_source": source,
        "per_model_match": match,
        "expected_utterance_language": expected,
        "verdict": verdict,
        "secondary_votes": votes,
        "secondary_votes_maximum_with_missing": votes + missing_votes,
        "whisper_p1_p2_confidence_gap": confidence_gap,
        "source_complete": not missing,
        "missing_signals": missing,
        "rule_version": "inspection_notebook_cell23_v1",
    }


def probabilities_from_scores(scores: Any) -> np.ndarray:
    """SpeechBrain log-softmax to comparable probabilities, matching models.py."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Language model returned empty or nonfinite scores.")
    if np.any(values < 0) or not np.isclose(values.sum(), 1.0, atol=1e-3):
        values = np.exp(values - values.max())
    total = float(values.sum())
    if total <= 0:
        raise ValueError("Language model returned zero probability mass.")
    return values / total


def _prediction(model_id: str, labels: list[str], probabilities: Any) -> dict[str, Any]:
    probs = probabilities_from_scores(probabilities)
    if len(labels) != probs.size:
        raise ValueError("Language labels and probabilities have different lengths.")
    indices = np.argsort(-probs, kind="stable")[:5]
    top = [
        {"language": normalize_language_code(labels[int(i)]),
         "raw_language": str(labels[int(i)]), "confidence": float(probs[i])}
        for i in indices
    ]
    normalized_top: dict[str, float] = {}
    for entry in top:
        normalized_top[entry["language"]] = normalized_top.get(entry["language"], 0.0) + entry["confidence"]
    return {
        "status": "ok", "model_id": model_id, "language": top[0]["language"],
        "raw_language": top[0]["raw_language"], "confidence": top[0]["confidence"],
        "top_k_predictions": top, "top_k_languages": normalized_top,
    }


class LIDEnsemble:
    """ECAPA, multilingual Whisper, and MMS LID, loaded only on inference."""

    def __init__(self, cache_dir: Path, device: str = "cpu", whisper_model: str = "medium"):
        if whisper_model.endswith(".en"):
            raise ValueError("Language detection requires a multilingual Whisper model.")
        self.cache_dir = Path(cache_dir)
        self.device = str(device)
        self.whisper_model_name = whisper_model
        self.ecapa_classifier = None
        self.whisper_model = None
        self.mms_processor = None
        self.mms_model = None

    @property
    def cache_identity(self) -> str:
        return (
            f"ecapa@{ECAPA_LID_REVISION};whisper:{self.whisper_model_name};"
            f"mms@{MMS_LID_REVISION};mono16k:first30s:lid-v1"
        )

    def _load_ecapa(self) -> None:
        if self.ecapa_classifier is None:
            self.ecapa_classifier = load_speechbrain_classifier(
                ECAPA_LID_MODEL_ID, ECAPA_LID_REVISION, self.cache_dir, self.device
            )

    def _predict_ecapa(self, waveform: np.ndarray) -> dict[str, Any]:
        import torch

        self._load_ecapa()
        audio = torch.from_numpy(waveform).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            scores, _, _, _ = self.ecapa_classifier.classify_batch(audio)
        scores = scores.reshape(-1).detach().cpu().numpy()
        encoder = self.ecapa_classifier.hparams.label_encoder
        labels = [str(encoder.decode_ndim(i)) for i in range(scores.size)]
        return _prediction(ECAPA_LID_MODEL_ID, labels, scores)

    def _load_whisper(self) -> None:
        import whisper
        from filelock import FileLock

        if self.whisper_model is None:
            download_root = self.cache_dir / "whisper"
            download_root.mkdir(parents=True, exist_ok=True)
            lock_name = self.whisper_model_name.replace("/", "_").replace("\\", "_")
            # Different audio keys can initialize the same weight file in
            # separate processes; Whisper's downloader itself does not lock it.
            with FileLock(str(download_root / f"{lock_name}.lock")):
                if self.whisper_model is None:
                    self.whisper_model = whisper.load_model(
                        self.whisper_model_name, device=self.device, download_root=str(download_root)
                    )

    def _predict_whisper(self, waveform: np.ndarray) -> dict[str, Any]:
        import torch
        import whisper

        self._load_whisper()
        audio = whisper.pad_or_trim(waveform)
        mel = whisper.log_mel_spectrogram(audio, n_mels=self.whisper_model.dims.n_mels).to(self.device)
        with torch.inference_mode():
            _, probs = self.whisper_model.detect_language(mel)
        return _prediction(
            f"openai/whisper-{self.whisper_model_name}", list(probs), list(probs.values())
        )

    def _load_mms(self) -> None:
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

        cache = str(self.cache_dir / "huggingface")
        if self.mms_processor is None:
            try:
                self.mms_processor = AutoFeatureExtractor.from_pretrained(
                    MMS_LID_MODEL_ID, revision=MMS_LID_REVISION, cache_dir=cache, local_files_only=True
                )
            except OSError:
                self.mms_processor = AutoFeatureExtractor.from_pretrained(
                    MMS_LID_MODEL_ID, revision=MMS_LID_REVISION, cache_dir=cache
                )
        if self.mms_model is None:
            try:
                self.mms_model = Wav2Vec2ForSequenceClassification.from_pretrained(
                    MMS_LID_MODEL_ID, revision=MMS_LID_REVISION, cache_dir=cache, local_files_only=True
                ).to(self.device)
            except OSError:
                self.mms_model = Wav2Vec2ForSequenceClassification.from_pretrained(
                    MMS_LID_MODEL_ID, revision=MMS_LID_REVISION, cache_dir=cache
                ).to(self.device)
            self.mms_model.eval()

    def _predict_mms(self, waveform: np.ndarray) -> dict[str, Any]:
        import torch

        self._load_mms()
        inputs = self.mms_processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = self.mms_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).reshape(-1).detach().cpu().numpy()
        id2label = self.mms_model.config.id2label
        labels = [str(id2label[i] if i in id2label else id2label[str(i)]) for i in range(probs.size)]
        return _prediction(MMS_LID_MODEL_ID, labels, probs)

    def load(self) -> None:
        """Prefetch and load all three model weights, raising on any failure."""
        self._load_ecapa()
        self._load_whisper()
        self._load_mms()

    def predict(
        self,
        audio_filepath: str | Path,
        target_language: str | None = None,
        *,
        google_language: str | None = None,
    ) -> dict[str, Any]:
        waveform, sample_rate = load_audio(audio_filepath, target_sr=16000)
        if sample_rate != 16000 or waveform.size == 0 or not np.all(np.isfinite(waveform)):
            raise ValueError("LID models require nonempty finite audio sampled at 16 kHz.")
        # Same maximum duration as the upstream LID audio configuration.
        waveform = np.ascontiguousarray(waveform[:30 * sample_rate], dtype=np.float32)
        predictions: dict[str, dict[str, Any]] = {}
        for name, model_id, predictor in (
            ("ecapa", ECAPA_LID_MODEL_ID, self._predict_ecapa),
            ("whisper", f"openai/whisper-{self.whisper_model_name}", self._predict_whisper),
            ("mms", MMS_LID_MODEL_ID, self._predict_mms),
        ):
            try:
                predictions[name] = predictor(waveform)
            except Exception as error:  # noqa: BLE001 - preserve successful sibling model predictions
                predictions[name] = {
                    "status": "error", "model_id": model_id, "language": None,
                    "confidence": None, "top_k_predictions": [], "top_k_languages": {},
                    "error": {"type": type(error).__name__, "message": str(error)},
                }
        group = evaluate_language_group(target_language, predictions, google_language) if target_language else None
        return {
            "predictions": predictions,
            "group": group,
            "status": "ok" if all(p["status"] == "ok" for p in predictions.values()) else "partial",
            "analyzed_duration_seconds": float(waveform.size / sample_rate),
            "cache_identity": self.cache_identity,
        }
