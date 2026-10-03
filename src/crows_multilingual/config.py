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

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir).expanduser().resolve()
        if self.asr_backend not in {"auto", "openai", "local", "none"}:
            raise ValueError("asr_backend must be auto, openai, local, or none")
        if self.normalizer_backend not in {"fst", "basic"}:
            raise ValueError("normalizer_backend must be fst or basic")
        if self.api_timeout_seconds <= 0 or self.api_max_retries < 0:
            raise ValueError("API timeout must be positive and retries nonnegative")
