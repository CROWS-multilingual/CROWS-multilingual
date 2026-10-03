import json

import numpy as np
import pytest

from crows_multilingual.embeddings import cosine_distance, cosine_similarity
from crows_multilingual.lid import (
    LIDEnsemble,
    accepted_language_group,
    evaluate_language_group,
    normalize_language_code,
    probabilities_from_scores,
)


def prediction(languages, scores=(0.7, 0.2, 0.1)):
    return {
        "status": "ok", "language": languages[0], "confidence": scores[0],
        "top_k_predictions": [
            {"language": language, "confidence": score}
            for language, score in zip(languages, scores)
        ],
    }


def bundle(whisper, ecapa=("de", "fr", "es"), mms=("de", "fr", "es"), scores=(0.7, 0.2, 0.1)):
    return {
        "whisper": prediction(whisper, scores),
        "ecapa": prediction(ecapa),
        "mms": prediction(mms),
    }


@pytest.mark.parametrize(
    "value, normalized",
    [("en: English", "en"), ("eng", "en"), ("Korean", "ko"), ("cmn", "cmn"),
     ("ko-KR", "ko"), ("iw: Hebrew", "he"), ("jw", "jv"), ("fra", "fr"),
     ("Filipino", "tl"), ("fil", "tl"), ("Javanese", "jv"), ("jav", "jv"),
     ("Malay", "ms"), ("Swahili", "sw"), ("Punjabi", "pa"), ("Farsi", "fa"),
     ("Persian", "fa")],
)
def test_language_label_normalization(value, normalized):
    assert normalize_language_code(value) == normalized


def test_observed_groups_keep_notebook_extensions_and_varieties():
    target, members, source = accepted_language_group("Mandarin")
    assert target == "zh"
    assert {"cmn", "zh", "nan", "cdo", "yue", "min"} <= set(members)
    assert source == "notebook_observed_plus_linguistic"
    assert "fa" in accepted_language_group("ar")[1]
    assert "fy" in accepted_language_group("en")[1]


def test_three_secondary_labels_from_one_model_are_three_votes():
    result = evaluate_language_group(
        "zh", bundle(("en", "cmn", "zh"), ("cmn", "wuu", "yue")), google_language="de"
    )
    assert result["secondary_votes"] == 3
    assert result["expected_utterance_language"] is True
    assert result["source_complete"] is True


@pytest.mark.parametrize(
    "whisper, scores, ecapa, mms, expected",
    [
        (("en", "de", "fr"), (0.7, 0.2, 0.1), ("en", "de", "fr"), ("de", "fr", "es"), True),
        (("en", "de", "fr"), (0.4, 0.35, 0.25), ("en", "de", "fr"), ("en", "de", "fr"), True),
        (("de", "en", "fr"), (0.4, 0.35, 0.25), ("en", "de", "fr"), ("en", "de", "fr"), True),
        (("de", "fr", "en"), (0.7, 0.2, 0.1), ("en", "sco", "fy"), ("de", "fr", "es"), True),
        (("en", "de", "fr"), (0.4, 0.35, 0.25), ("en", "de", "fr"), ("de", "fr", "es"), False),
        (("de", "fr", "es"), (0.4, 0.35, 0.25), ("en", "sco", "fy"), ("en", "sco", "fy"), False),
    ],
)
def test_notebook_four_branches_and_failures(whisper, scores, ecapa, mms, expected):
    result = evaluate_language_group("en", bundle(whisper, ecapa, mms, scores), google_language="de")
    assert result["expected_utterance_language"] is expected


def test_gap_exactly_threshold_uses_unconfident_branch():
    result = evaluate_language_group(
        "en", bundle(("en", "de", "fr"), ("en", "de", "fr"), scores=(0.1, 0.0, 0.0)),
        google_language="de",
    )
    assert result["whisper_p1_p2_confidence_gap"] == 0.1
    assert result["expected_utterance_language"] is False


def test_missing_google_is_indeterminate_only_if_vote_could_change_verdict():
    maybe = evaluate_language_group("en", bundle(("en", "de", "fr")))
    assert maybe["expected_utterance_language"] is None
    assert maybe["verdict"] == "Insufficient-LID-evidence"
    assert maybe["secondary_votes_maximum_with_missing"] == 1
    stable = evaluate_language_group("en", bundle(("en", "de", "fr"), ("en", "de", "fr")))
    assert stable["expected_utterance_language"] is True
    assert stable["source_complete"] is False


def test_missing_model_increases_vote_bound_by_three():
    predictions = bundle(("en", "de", "fr"))
    predictions["ecapa"] = {"status": "error", "top_k_predictions": []}
    result = evaluate_language_group("en", predictions, google_language="de")
    assert result["expected_utterance_language"] is None
    assert result["secondary_votes_maximum_with_missing"] == 3
    assert result["per_model_match"]["ecapa"] is None


def test_model_error_does_not_hide_other_predictions(monkeypatch, tmp_path):
    from crows_multilingual import lid

    ensemble = LIDEnsemble(tmp_path)
    monkeypatch.setattr(lid, "load_audio", lambda *args, **kwargs: (np.ones(16000, np.float32), 16000))
    monkeypatch.setattr(ensemble, "_predict_ecapa", lambda waveform: prediction(("en", "de", "fr")))
    monkeypatch.setattr(ensemble, "_predict_whisper", lambda waveform: prediction(("en", "de", "fr")))

    def broken_mms(waveform):
        raise RuntimeError("weights are unavailable")

    monkeypatch.setattr(ensemble, "_predict_mms", broken_mms)
    result = ensemble.predict("test.wav", "en")
    assert result["status"] == "partial"
    assert result["predictions"]["ecapa"]["language"] == "en"
    assert result["predictions"]["mms"]["language"] is None
    assert result["predictions"]["mms"]["error"]["message"] == "weights are unavailable"
    json.dumps(result, allow_nan=False)


def test_whisper_load_holds_weight_file_lock(monkeypatch, tmp_path):
    import whisper
    from filelock import FileLock, Timeout

    ensemble = LIDEnsemble(tmp_path)
    model = object()
    calls = []
    lock_path = tmp_path / "whisper" / "medium.lock"

    def fake_load_model(name, **kwargs):
        # A second independent lock cannot enter while the downloader writes.
        with pytest.raises(Timeout):
            with FileLock(str(lock_path), timeout=0):
                pass
        calls.append((name, kwargs))
        return model

    monkeypatch.setattr(whisper, "load_model", fake_load_model)
    ensemble._load_whisper()
    ensemble._load_whisper()
    assert ensemble.whisper_model is model
    assert len(calls) == 1
    assert calls[0][0] == "medium"
    with FileLock(str(lock_path), timeout=0):
        pass


def test_speechbrain_initialization_holds_link_creation_lock(monkeypatch, tmp_path):
    import sys
    from types import ModuleType, SimpleNamespace

    import huggingface_hub
    from filelock import FileLock, Timeout

    from crows_multilingual.embeddings import load_speechbrain_classifier

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for filename in ("hyperparams.yaml", "embedding_model.ckpt", "classifier.ckpt", "label_encoder.txt"):
        (snapshot / filename).touch()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: str(snapshot))
    classifier_module = ModuleType("speechbrain.inference.classifiers")
    lock_path = tmp_path / "speechbrain" / "test_model" / "revision" / ".load.lock"
    checked = []
    model = SimpleNamespace(hparams=SimpleNamespace(
        out_n_neurons=107, label_encoder=SimpleNamespace(expect_len=checked.append)
    ))

    def fake_from_hparams(**kwargs):
        with pytest.raises(Timeout):
            with FileLock(str(lock_path), timeout=0):
                pass
        assert kwargs["source"] == str(snapshot)
        assert kwargs["overrides"]["pretrained_path"] == str(snapshot)
        return model

    classifier_module.EncoderClassifier = SimpleNamespace(from_hparams=fake_from_hparams)
    monkeypatch.setitem(sys.modules, "speechbrain.inference.classifiers", classifier_module)
    assert load_speechbrain_classifier("test/model", "revision", tmp_path, "cpu") is model
    assert checked == [107]
    with FileLock(str(lock_path), timeout=0):
        pass


def test_log_probabilities_and_probabilities_agree():
    probs = np.array([0.2, 0.7, 0.1])
    assert probabilities_from_scores(np.log(probs)) == pytest.approx(probs)
    assert probabilities_from_scores(probs) == pytest.approx(probs)
    with pytest.raises(ValueError, match="nonfinite"):
        probabilities_from_scores([np.nan, 1])


def test_cosine_reports_similarity_and_distance_without_rescaling():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_distance([1, 0], [1, 0]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_distance([1, 0], [-1, 0]) == pytest.approx(2.0)
    assert cosine_similarity([1e300, 0], [1e300, 0]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="zero embedding"):
        cosine_similarity([0, 0], [1, 0])
    with pytest.raises(ValueError, match="same dimensions"):
        cosine_similarity([1], [1, 0])
