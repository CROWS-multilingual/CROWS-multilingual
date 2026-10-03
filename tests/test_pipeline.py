from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import sqlite3
import time

import numpy as np
import pytest
import soundfile as sf

from crows_multilingual import Config, CrowsProcessor, PipelineError
from crows_multilingual.cache import ArtifactCache
from crows_multilingual.providers import ProviderUnavailable


@pytest.fixture
def audio_pair(tmp_path):
    sr = 16000
    t = np.arange(sr) / sr
    paths = [tmp_path / "utterance.wav", tmp_path / "seed.wav"]
    for path, freq in zip(paths, [440, 550]):
        sf.write(path, 0.1 * np.sin(2 * np.pi * freq * t), sr)
    return paths


def fake_processor(tmp_path, strict=False):
    p = CrowsProcessor(Config(cache_dir=tmp_path / "cache", strict=strict, asr_backend="none"))
    calls = {name: 0 for name in ["embedding", "lid", "synthetic", "asr", "translation", "metrics"]}

    def embed(path):
        calls["embedding"] += 1
        return [1.0, 0.0] if Path(path).name == "seed.wav" else [0.8, 0.6]

    def lid(path, lang):
        calls["lid"] += 1
        return {"predictions": {n: {"status": "ok", "language": lang} for n in ["ecapa", "whisper", "mms"]},
                "group": {"accepted_languages": [lang], "expected_utterance_language": True}}

    def synthetic(path):
        calls["synthetic"] += 1
        return {"available": True, "predicted_synthetic_risk_scores": {"svm": .5, "weighted": .6, "logistic": .5},
                "predicted_synthetic_risk_verdict": True, "features": {"jitter": 0.1}}

    def asr(path, lang):
        calls["asr"] += 1
        return {"text": "generated transcript", "backend": "fake"}

    def translate(text, lang):
        calls["translation"] += 1
        return {"text": "English: " + text, "backend": "fake"}

    def compare(reference, hypothesis):
        calls["metrics"] += 1
        assert reference == "English: reference prompt"
        assert hypothesis == "English: generated transcript"
        return {"wer": 2.0, "cer": 1.5, "wer_bounded": 1.0, "cer_bounded": 1.0, "semantic_similarity": .7}

    p.speaker_embedder = SimpleNamespace(cache_identity="speaker-v1", embed=embed)
    p.lid_ensemble = SimpleNamespace(cache_identity="lid-v1", predict=lid)
    p.synthetic_scorer = SimpleNamespace(cache_identity="synthetic-v1", analyze=synthetic)
    p.transcriber = SimpleNamespace(cache_identity="asr-v1", transcribe=asr)
    p.translator = SimpleNamespace(cache_identity="translate-v1", translate=translate)
    p.text_metrics = SimpleNamespace(cache_identity="metrics-v1", compare=compare)
    return p, calls


def test_all_fields_cache_reuse_and_changed_seed(tmp_path, audio_pair):
    p, calls = fake_processor(tmp_path)
    first = p.analyze(*audio_pair, "Hindi", "reference prompt", "profile-1")
    assert first["status"] == "complete"
    assert first["duration"] == 1.0
    assert first["anchor_similarity"] == pytest.approx(.8)
    assert first["anchor_cosine_distance"] == pytest.approx(.2)
    assert first["predicted_synthetic_risk_verdict"] is True
    assert first["hypothesis_transcript_in_english"] == "English: generated transcript"
    assert first["reference_english_prompt"] == "English: reference prompt"
    assert first["wer"] == 1.0 and first["wer_raw"] == 2.0
    assert first["cer"] == 1.0 and first["cer_raw"] == 1.5
    assert not first["seed_embedding_cache_hit"]
    before = calls.copy()
    second = p.analyze(*audio_pair, "hi", "reference prompt", "profile-1")
    assert second["seed_embedding_cache_hit"]
    assert calls == before
    assert first["run_id"] != second["run_id"]
    with sqlite3.connect(p.cache.path) as db:
        assert db.execute("SELECT count(*) FROM analyses").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM profile_seeds").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM artifacts WHERE kind='speaker_embedding'").fetchone()[0] == 2
    sf.write(audio_pair[1], np.zeros(16000), 16000)
    changed = p.analyze(*audio_pair, "hi", "reference prompt", "profile-1")
    assert not changed["seed_embedding_cache_hit"]
    assert calls["embedding"] == before["embedding"] + 1
    json.dumps(changed, allow_nan=False)


def test_failed_stages_retry_and_strict_retains_result(tmp_path, audio_pair):
    p, _ = fake_processor(tmp_path, strict=True)
    attempts = []

    def unavailable(text, lang):
        attempts.append(text)
        raise ProviderUnavailable("Google credentials unavailable")

    p.translator.translate = unavailable
    for _ in range(2):
        with pytest.raises(PipelineError) as raised:
            p.analyze(*audio_pair, "hi", "reference prompt", "profile-1")
        result = raised.value.result
        assert result["status"] == "partial"
        assert result["wer"] is None and result["reference_english_prompt"] is None
        assert result["predicted_synthetic_risk_scores"] is not None
        assert result["stages"]["reference_translation"]["status"] == "unavailable"
        assert result["stages"]["hypothesis_translation"]["status"] == "unavailable"
    assert len(attempts) == 4


def test_invalid_input_precedes_model_calls(tmp_path, audio_pair):
    p, calls = fake_processor(tmp_path)
    with pytest.raises(ValueError, match="Unrecognized target"):
        p.analyze(*audio_pair, "not-a-language", "reference prompt", "profile-1")
    with pytest.raises(ValueError, match="nonempty"):
        p.analyze(*audio_pair, "hi", "", "profile-1")
    assert all(value == 0 for value in calls.values())


def test_seed_computed_once_across_workers(tmp_path):
    cache = ArtifactCache(tmp_path / "cache")
    calls = []

    def compute():
        calls.append(1)
        time.sleep(.03)
        return [1.0, 2.0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(lambda _: cache.get_or_compute("embedding", "same-seed", compute), range(4)))
    assert len(calls) == 1
    assert sum(hit for _, hit in values) == 3


def test_undefined_required_metric_is_partial(tmp_path, audio_pair):
    p, _ = fake_processor(tmp_path)
    p.text_metrics.compare = lambda *args: {"wer": None, "cer": None, "wer_bounded": None,
                                           "cer_bounded": None, "semantic_similarity": .5}
    result = p.analyze(*audio_pair, "en", "reference prompt", "profile-1")
    assert result["status"] == "partial"
    assert any(error["type"] == "UndefinedTextMetrics" for error in result["errors"])
