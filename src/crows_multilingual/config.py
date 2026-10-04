from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def default_cache_dir() -> Path:
    from platformdirs import user_cache_path

    return Path(os.environ.get("CROWS_CACHE_DIR") or user_cache_path("crows-multilingual"))


@dataclass
class Config:
    cache_dir: Path = field(default_factory=default_cache_dir)
    device: str = "cpu"
    asr_backend: str = "auto"
    local_whisper_model: str = "large-v2"
    lid_whisper_model: str = "medium"
    normalizer_backend: str = "fst"
    strict: bool = False
    api_timeout_seconds: float = 120.0
    api_max_retries: int = 2
    whisper_max_retries: int = field(default_factory=lambda: int(os.getenv("TRANSCRIBE_MAX_RETRIES", "3")))
    whisper_base_delay: float = field(default_factory=lambda: float(os.getenv("OPENAI_WHISPER_BASE_DELAY", "1")))
    whisper_max_delay: float = field(default_factory=lambda: float(os.getenv("OPENAI_WHISPER_MAX_DELAY", "60")))

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir).expanduser().resolve()
        if self.asr_backend not in {"auto", "openai", "local", "none"}:
            raise ValueError("asr_backend must be auto, openai, local, or none")
        if self.normalizer_backend not in {"fst", "basic"}:
            raise ValueError("normalizer_backend must be fst or basic")
        if self.whisper_max_retries < 0 or self.whisper_base_delay < 0 or self.whisper_max_delay < 0:
            raise ValueError("Whisper retries and delays must be nonnegative")
        if self.api_timeout_seconds <= 0 or self.api_max_retries < 0:
            raise ValueError("API timeout must be positive and retries nonnegative")
