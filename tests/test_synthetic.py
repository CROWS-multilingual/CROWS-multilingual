"""Golden outputs captured from the supplied production code and artifacts."""

import json
import subprocess

import numpy as np
import pytest
import soundfile as sf

from crows_multilingual.audio import ffmpeg_executable
from crows_multilingual._vendor import synthetic_features as generator
from crows_multilingual.synthetic import SyntheticRiskScorer, THRESHOLDS, synthetic_verdict


@pytest.fixture(scope="module")
def scorer():
    return SyntheticRiskScorer()


@pytest.mark.parametrize(
    "values, expected",
    [
        ([0.0] * 9, {"svm": 0.31255720896573896, "weighted": 0.10756475116177326, "logistic": 3.1374434648359004e-17}),
        ([0.93, 0.4, 0.06, 0.98, 26.8, 20.0, 0.4, 4.1, 0.04],
         {"svm": 0.343199356673707, "weighted": 0.7425796613386462, "logistic": 0.9986621896286323}),
        ([0.68, 0.1, 0.005, 0.12, 20.5, 1.2, 0.07, 1.2, 0.004],
         {"svm": 0.043436002970359884, "weighted": 0.15215510129190826, "logistic": 0.008318922940915931}),
    ],
)
def test_scores_match_supplied_production_models(scorer, values, expected):
    # Source SVC.decision_function + Platt sigmoid, logistic coefficients, and
    # weighted isotonic interpolation were evaluated independently for these.
    scores = scorer.score_features(dict(zip(scorer.features, values)))
    assert scores == pytest.approx(expected, abs=1e-12)


def test_threshold_equality_and_any_model_rule():
    assert synthetic_verdict(THRESHOLDS) is False
    for model, threshold in THRESHOLDS.items():
        scores = dict(THRESHOLDS)
        scores[model] = np.nextafter(threshold, 1.0)
        assert synthetic_verdict(scores) is True
    with pytest.raises(ValueError, match="Missing or nonfinite"):
        synthetic_verdict({"weighted": 0.0, "svm": np.nan, "logistic": 0.0})


def test_features_match_reference_bypass_refusal_for_short_audio(scorer, tmp_path):
    # Deterministic harmonic fixture with two pauses. The 1.6 sec duration is
    # deliberately below the source's standard refusal gates.
    sr = 16000
    t = np.arange(int(sr * 1.6), dtype=np.float64) / sr
    f0 = 130 + 12 * np.sin(2 * np.pi * 2.1 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    waveform = (
        0.23 * (np.sin(phase) + 0.34 * np.sin(2 * phase) + 0.19 * np.sin(3 * phase))
        * (0.8 + 0.2 * np.sin(2 * np.pi * 3.2 * t))
    )
    waveform[(t >= 0.43) & (t < 0.64)] = 0
    waveform[(t >= 1.08) & (t < 1.3)] = 0
    audio = tmp_path / "fixture.wav"
    sf.write(audio, waveform.astype(np.float32), sr, subtype="FLOAT")
    result = scorer.analyze(audio)
    expected = {
        "high_band_entropy": 0.8850737898565574,
        "high_band_grid": 0.45682333816339354,
        "jitter": 0.008096311781732231,
        "shimmer": 0.2684982381170493,
        "cpps": 26.072430152487307,
        "breath_pause": 20.0,
        "phase": 0.004747267611383031,
        "modulation": 3.76640321670532,
        "room_tone": 4.440892098500626e-15,
    }
    assert result["available"] is True
    # FFT/filter arithmetic differs slightly across Python/platform builds.
    # Linux Python 3.12 shifts modulation by 3.4e-5 relative.
    params = generator.relaxed_params(generator.SyntheticSpeechParams(),
                                      bypass_refusal=True, force_pause_stats=True)
    # Preserve the original float-audio golden check for the feature algorithm.
    raw = generator.process_path(str(audio), params)["raw"]
    for feature, value in expected.items():
        tolerance = 5e-5 if feature == "modulation" else 3e-5
        assert raw[feature] == pytest.approx(value, rel=tolerance, abs=1e-8), feature
    converted = tmp_path / "reference_processed.wav"
    subprocess.run([ffmpeg_executable(), "-y", "-i", str(audio), "-acodec", "pcm_s16le",
                    "-ar", "16000", "-ac", "1", str(converted)], check=True, capture_output=True)
    reference = generator.process_path(str(converted), params)
    assert result["features"] == pytest.approx(reference["raw"], abs=1e-10)
    expected_scores = scorer.score_features(reference["raw"])
    assert result["predicted_synthetic_risk_scores"] == pytest.approx(expected_scores, abs=1e-10)
    assert result["predicted_synthetic_risk_verdict"] is synthetic_verdict(expected_scores)
    assert result["threshold_exceeded"] == {k: expected_scores[k] > v for k, v in THRESHOLDS.items()}
    assert result["quality"]["bypass_refusal"] is True
    assert result["quality"]["force_pause_stats"] is True
    assert result["quality"]["analysis_sample_rate"] == sr
    assert result["quality"]["acoustic_metrics"]["duration_sec"] == 1.6
    # The source deliberately trims 5 sec at each end for acoustic silence
    # statistics, so its confidence is zero here; classifier scores still run.
    assert result["quality"]["feature_extraction_confidence"] == 0.0
    json.dumps(result, allow_nan=False)


def test_subframe_clip_retains_source_defaults_and_marks_missing_features(scorer, tmp_path):
    audio = tmp_path / "too_short.wav"
    sf.write(audio, np.zeros(80, dtype=np.float32), 16000, subtype="FLOAT")
    result = scorer.analyze(audio)
    assert result["available"] is True
    assert result["features"]["cpps"] == 0.0
    assert result["features"]["breath_pause"] == 20.0
    assert result["quality"]["feature_available"]["cpps"] is False
    assert result["quality"]["feature_available"]["jitter"] is False
    assert result["quality"]["feature_extraction_confidence"] == 0.0


def test_empty_audio_is_a_decode_error(scorer, tmp_path):
    audio = tmp_path / "empty.wav"
    sf.write(audio, np.zeros(0, dtype=np.float32), 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="empty"):
        scorer.analyze(audio)


def test_incomplete_or_nonfinite_features_are_errors(scorer):
    with pytest.raises(ValueError, match="complete numeric"):
        scorer.score_features({})
    row = dict.fromkeys(scorer.features, 0.0)
    row["cpps"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        scorer.score_features(row)


def test_cache_identity_contains_asset_and_cutoff_versions(scorer, tmp_path):
    import shutil

    target = tmp_path / "models"
    shutil.copytree(scorer.model_dir, target)
    same = SyntheticRiskScorer(target)
    assert same.cache_identity == scorer.cache_identity
    asset = target / "svm_model_v1_on_prod.json"
    asset.write_text(asset.read_text() + "\n", encoding="utf-8")
    assert SyntheticRiskScorer(target).cache_identity != scorer.cache_identity
