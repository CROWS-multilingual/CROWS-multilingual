from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from crows_multilingual.audio import audio_metadata, load_audio
from crows_multilingual.config import Config
from crows_multilingual.providers import GoogleTranslator, ProviderUnavailable, WhisperTranscriber, split_translation_text


def test_stereo_metadata_and_mono_resampling(tmp_path):
    path = tmp_path / "stereo.wav"
    waveform = np.zeros((48000, 2), dtype=np.float32)
    waveform[:, 0] = .4
    sf.write(path, waveform, 48000, subtype="FLOAT")
    metadata = audio_metadata(path)
    mono, sr = load_audio(path, 16000)
    assert metadata["duration"] == 1 and metadata["channels"] == 2
    assert sr == 16000 and len(mono) == 16000
    assert mono[50:-50].mean() == pytest.approx(.2, abs=1e-4)


def test_missing_credentials_are_optional_and_english_identity(monkeypatch):
    for key in ["GOOGLE_APPLICATION_CREDENTIALS", "GCP_TRANSLATE_CREDENTIALS_JSON", "GOOGLE_TRANSLATE_CREDENTIALS_JSON", "GCP_GOOGLE_TRANSLATE_JSON", "OPENAI_API_KEY"]:
        monkeypatch.delenv(key, raising=False)
    translator = GoogleTranslator()
    assert translator.translate("Hello", "en")["text"] == "Hello"
    with pytest.raises(ProviderUnavailable):
        translator.translate("नमस्ते", "hi")
    transcriber = WhisperTranscriber(Config())
    assert transcriber.backend == "local"
    assert transcriber.config.local_whisper_model == "large-v2"
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    assert transcriber.backend == "openai"


def test_google_translates_actual_hypothesis_and_unescapes_html():
    requests = []
    translator = GoogleTranslator()

    def translate(text, **kwargs):
        requests.append((text, kwargs))
        return {"translatedText": "Hello &amp; goodbye"}

    translator._client = SimpleNamespace(translate=translate)
    assert translator.translate("नमस्ते", None)["text"] == "Hello & goodbye"
    assert "source_language" not in requests[0][1]
    assert requests[0][1]["target_language"] == "en"
    assert requests[0][1]["format_"] == "text"


def test_translation_chunking_preserves_words():
    text = "one two three. " * 2000
    chunks = split_translation_text(text)
    assert all(len(chunk) <= 4500 for chunk in chunks)
    assert " ".join(chunks).strip() == text.strip()


@pytest.mark.parametrize("language,whisper_code", [("cmn", "zh"), ("jv", "jw"), ("tl", "tl")])
def test_local_whisper_language_aliases(language, whisper_code, tmp_path):
    path = tmp_path / "audio.wav"
    sf.write(path, np.zeros(16000), 16000)
    provider = WhisperTranscriber(Config(asr_backend="local"))
    kwargs = []
    provider._model = SimpleNamespace(transcribe=lambda audio, **options: kwargs.append(options) or {"text": "test"})
    provider.transcribe(path, language)
    assert kwargs[0]["language"] == whisper_code


def test_google_empty_response_is_error():
    translator = GoogleTranslator()
    translator._client = SimpleNamespace(translate=lambda *args, **kwargs: {"translatedText": " "})
    with pytest.raises(ValueError, match="empty translation"):
        translator.translate("नमस्ते", "hi")


def test_google_json_credentials_and_configured_timeout(monkeypatch):
    from google.cloud import translate_v2
    from google.oauth2 import service_account

    monkeypatch.setenv("GCP_TRANSLATE_CREDENTIALS_JSON", '{"project_id":"test-project"}')
    monkeypatch.setattr(service_account.Credentials, "from_service_account_info", lambda info: "fake-credentials")
    observed = []

    class Client:
        def __init__(self, credentials, project):
            assert credentials == "fake-credentials" and project == "test-project"
            self._connection = SimpleNamespace(api_request=lambda **kwargs: observed.append(kwargs) or
                                               {"data": {"translations": [{"translatedText": "Hello"}]}})

        def translate(self, text, **kwargs):
            return self._connection.api_request(method="POST", path="", data={"q": text})["data"]["translations"][0]

    monkeypatch.setattr(translate_v2, "Client", Client)
    translator = GoogleTranslator(timeout=12.0)
    assert translator.translate("नमस्ते", "hi")["text"] == "Hello"
    assert observed[0]["timeout"] == 12.0


def test_whisper_api_whole_file_ffmpeg_conversion_and_source_parameters(tmp_path, monkeypatch):
    audio = tmp_path / "long.wav"
    sf.write(audio, np.zeros(301 * 16000, dtype=np.float32), 16000)
    transcriber = WhisperTranscriber(Config(asr_backend="openai"))
    calls = []

    def create(**kwargs):
        file = kwargs.pop("file")
        assert file.closed is False
        assert Path(file.name).stat().st_size < 25_000_000
        info = sf.info(file.name)
        assert info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
        assert info.duration == 301
        calls.append(kwargs)
        return SimpleNamespace(text=" full transcript ")

    transcriber._client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    response = transcriber.transcribe(audio, "hi-IN")
    assert response["text"] == " full transcript "
    assert response["chunk_count"] == 1
    assert calls == [{"model": "whisper-1", "language": "hi"}]
    assert all(call["model"] == "whisper-1" and call["language"] == "hi" for call in calls)
    assert all("prompt" not in call for call in calls)
    assert not list(tmp_path.glob("chunk-*.wav"))


def test_whisper_retries_rewind_whole_upload_and_backoff(tmp_path, monkeypatch):
    from crows_multilingual import providers

    audio = tmp_path / 'recording.wav'
    sf.write(audio, np.zeros(16000), 16000)
    transcriber = WhisperTranscriber(Config(asr_backend='openai', whisper_max_retries=2))
    uploads, delays, paths = [], [], []

    def create(**kwargs):
        paths.append(Path(kwargs['file'].name))
        uploads.append(kwargs['file'].read())
        if len(uploads) < 3:
            raise RuntimeError('temporary failure')
        return SimpleNamespace(text='transcript')

    transcriber._client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    monkeypatch.setenv('OPENAI_API_KEY', 'test-placeholder')
    monkeypatch.setattr(providers.time, 'sleep', delays.append)
    monkeypatch.setattr(providers.random, 'uniform', lambda low, high: high)
    assert transcriber.transcribe(audio, 'mr')['text'] == 'transcript'
    assert uploads[0] == uploads[1] == uploads[2] and uploads[0].startswith(b'RIFF')
    assert delays == pytest.approx([1.1, 2.2])
    assert not paths[0].exists()


def test_whisper_final_failure_propagates_and_cleans_upload(tmp_path, monkeypatch):
    from crows_multilingual import providers

    audio = tmp_path / 'recording.wav'
    sf.write(audio, np.zeros(16000), 16000)
    transcriber = WhisperTranscriber(Config(asr_backend='openai', whisper_max_retries=1,
                                          whisper_base_delay=10, whisper_max_delay=2))
    paths, delays = [], []

    def create(**kwargs):
        paths.append(Path(kwargs['file'].name))
        raise RuntimeError('API failure')

    transcriber._client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    monkeypatch.setenv('OPENAI_API_KEY', 'test-placeholder')
    monkeypatch.setattr(providers.time, 'sleep', delays.append)
    monkeypatch.setattr(providers.random, 'uniform', lambda low, high: 0)
    with pytest.raises(RuntimeError, match='API failure'):
        transcriber.transcribe(audio, 'mr')
    assert len(paths) == 2 and delays == [2]
    assert not paths[0].exists()
