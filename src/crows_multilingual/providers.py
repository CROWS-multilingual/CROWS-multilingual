"""Optional cloud providers and a genuine local Whisper fallback."""
from __future__ import annotations

import html
import json
import os
import random
import shutil
import subprocess
import time
import tempfile
from functools import partial
from pathlib import Path

from filelock import FileLock

from .audio import ffmpeg_executable, load_audio
from .config import Config


class ProviderUnavailable(RuntimeError):
    pass


class WhisperTranscriber:
    def __init__(self, config: Config):
        self.config = config
        self._client = None
        self._model = None

    @property
    def backend(self) -> str:
        if self.config.asr_backend == "auto":
            return "openai" if os.environ.get("OPENAI_API_KEY") else "local"
        return self.config.asr_backend

    @property
    def cache_identity(self) -> str:
        model = "whisper-1" if self.backend == "openai" else self.config.local_whisper_model
        if self.backend == "openai":
            return f"transcription-v3:openai:{model}:ffmpeg-mono16k-pcm16:whole-file:api-defaults:no-prompt"
        return f"transcription-v2:{self.backend}:{model}:300s-mono-16k:temperature0:no-reference-prompt"

    def load(self) -> None:
        if self.backend == "none":
            raise ProviderUnavailable("Transcription disabled by asr_backend=none")
        if self.backend == "openai":
            if not os.environ.get("OPENAI_API_KEY"):
                raise ProviderUnavailable("OpenAI transcription requires OPENAI_API_KEY")
            if self._client is None:
                from openai import OpenAI

                self._client = OpenAI(timeout=self.config.api_timeout_seconds,
                                      max_retries=0)
        elif self._model is None:
            import whisper

            download_root = self.config.cache_dir / "models" / "whisper"
            download_root.mkdir(parents=True, exist_ok=True)
            # Reuse already downloaded official weights, verifying their hash in load_model.
            existing = Path.home() / ".cache" / "whisper" / f"{self.config.local_whisper_model}.pt"
            destination = download_root / existing.name
            lock_name = self.config.local_whisper_model.replace("/", "_").replace("\\", "_")
            with FileLock(str(download_root / f"{lock_name}.lock")):
                if existing.is_file() and not destination.exists():
                    shutil.copy2(existing, destination)
                self._model = whisper.load_model(self.config.local_whisper_model,
                                                device=self.config.device, download_root=str(download_root))

    def transcribe(self, audio_filepath: str | Path, target_language: str) -> dict:
        import whisper

        language_code = target_language.split("-")[0]
        language_hint = {"cmn": "zh"}.get(language_code, language_code)
        local_hint = {"jv": "jw"}.get(language_hint, language_hint)
        if local_hint not in whisper.tokenizer.LANGUAGES:
            raise ProviderUnavailable(f"Whisper does not support target language {target_language}")
        self.load()
        # Shared decoder supports formats Whisper's system-ffmpeg loader cannot.
        if self.backend == "local":
            waveform, _ = load_audio(audio_filepath, target_sr=16_000)
            response = self._model.transcribe(
                waveform, language=local_hint, task="transcribe", temperature=0.0,
                fp16=self.config.device.startswith("cuda"),
            )
            return {"text": response["text"].strip(), "backend": "local",
                    "model": self.config.local_whisper_model,
                    "language": response.get("language", target_language)}
        # Match the source preprocessor: FFmpeg directly produces a whole PCM16 WAV.
        with tempfile.TemporaryDirectory(prefix="crows-whisper-") as tmp:
            path = Path(tmp) / f"{Path(audio_filepath).stem}_processed.wav"
            subprocess.run(
                [ffmpeg_executable(), "-nostdin", "-y", "-i", str(audio_filepath),
                 "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(path)],
                check=True, capture_output=True,
            )
            with path.open("rb") as audio_file:
                for attempt in range(self.config.whisper_max_retries + 1):
                    try:
                        # Rewind so a retry sends the complete file, even after consumption.
                        audio_file.seek(0)
                        response = self._client.audio.transcriptions.create(
                            file=audio_file, model="whisper-1", language=language_hint,
                        )
                        break
                    except Exception:
                        if attempt == self.config.whisper_max_retries:
                            raise
                        delay = min(self.config.whisper_base_delay * (2 ** attempt),
                                    self.config.whisper_max_delay)
                        time.sleep(delay + random.uniform(0, 0.1 * delay))
        return {"text": response.text, "backend": "openai", "model": "whisper-1",
                "language": target_language, "language_hint": language_hint, "chunk_count": 1}



class GoogleTranslator:
    """Cloud Translation v2; credentials stay in environment, outside artifacts."""

    cache_identity = "google-translate-v2:nmt:plain:en:v1"

    def __init__(self, timeout: float = 120.0):
        self.timeout = timeout
        self._client = None

    @property
    def configured(self) -> bool:
        return any(os.environ.get(name) for name in (
            "GOOGLE_APPLICATION_CREDENTIALS", "GCP_TRANSLATE_CREDENTIALS_JSON",
            "GOOGLE_TRANSLATE_CREDENTIALS_JSON", "GCP_GOOGLE_TRANSLATE_JSON",
        ))

    def _get_client(self):
        if self._client is not None:
            return self._client
        from google.cloud import translate_v2
        from google.oauth2 import service_account

        inline = next((os.environ[name] for name in (
            "GCP_TRANSLATE_CREDENTIALS_JSON", "GOOGLE_TRANSLATE_CREDENTIALS_JSON",
            "GCP_GOOGLE_TRANSLATE_JSON",
        ) if os.environ.get(name)), None)
        if inline:
            try:
                info = json.loads(inline) if inline.lstrip().startswith("{") else json.loads(
                    Path(inline).expanduser().read_text(encoding="utf-8"))
                credentials = service_account.Credentials.from_service_account_info(info)
            except (ValueError, OSError) as exc:
                raise ProviderUnavailable("Google Translate credentials JSON is invalid or unreadable") from exc
            self._client = translate_v2.Client(credentials=credentials, project=info.get("project_id"))
        elif os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
            self._client = translate_v2.Client()
        else:
            raise ProviderUnavailable(
                "English translation requires GOOGLE_APPLICATION_CREDENTIALS (JSON filepath) "
                "or GCP_TRANSLATE_CREDENTIALS_JSON (inline service-account JSON or filepath)"
            )
        # The v2 SDK omits timeout when calling its connection. Bind the same
        # documented connection request parameter so configuration takes effect.
        self._client._connection.api_request = partial(self._client._connection.api_request, timeout=self.timeout)
        return self._client

    def translate(self, text: str, source_language: str | None) -> dict:
        if source_language == "en" or not text.strip():
            return {"text": text, "backend": "identity", "source_language": source_language,
                    "target_language": "en"}
        client = self._get_client()
        source_language = {"cmn": "zh"}.get(source_language, source_language)
        # Stay within the Basic API's input character limit while preserving order.
        chunks = split_translation_text(text)
        translated = []
        for chunk in chunks:
            kwargs = {"target_language": "en", "format_": "text", "model": "nmt"}
            if source_language:
                kwargs["source_language"] = source_language
            response = client.translate(chunk, **kwargs)
            translated_text = html.unescape(response["translatedText"])
            if chunk.strip() and not translated_text.strip():
                raise ValueError("Google Translate returned an empty translation for nonempty text")
            translated.append(translated_text)
        return {"text": " ".join(translated), "backend": "google-translate-v2",
                "source_language": source_language, "target_language": "en", "model": "nmt"}


def split_translation_text(text: str, limit: int = 4500) -> list[str]:
    """Prefer sentence/word boundaries within the provider character limit."""
    chunks = []
    while len(text) > limit:
        window = text[:limit]
        sentence = max(window.rfind(delimiter) for delimiter in (". ", "! ", "? ", "。", "！", "？", "\n"))
        boundary = sentence + 1 if sentence >= limit // 2 else max(window.rfind(" "), window.rfind("\t"))
        if boundary < limit // 2:
            boundary = limit
        chunks.append(text[:boundary].strip())
        text = text[boundary:].lstrip()
    if text:
        chunks.append(text)
    return chunks
