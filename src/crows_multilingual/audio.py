"""Decode locally; FFmpeg is bundled by imageio-ffmpeg, not a system prerequisite."""
from __future__ import annotations

import hashlib
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def ffmpeg_executable() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode(path: str | Path) -> tuple[np.ndarray, int, str]:
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Audio path is not a regular file: {path}")
    try:
        waveform, sr = sf.read(path, dtype="float32", always_2d=True)
        decoder = "soundfile"
    except (sf.LibsndfileError, RuntimeError):
        # Output WAV header preserves source sample rate and channel count.
        with tempfile.TemporaryDirectory(prefix="crows-decode-") as tmp:
            decoded = Path(tmp) / "decoded.wav"
            process = subprocess.run(
                [ffmpeg_executable(), "-nostdin", "-v", "error", "-y", "-i",
                 str(path), "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", str(decoded)],
                capture_output=True, text=True, timeout=300,
            )
            if process.returncode:
                raise ValueError(f"Cannot decode audio: {path.name}: {process.stderr[-1000:].strip()}")
            waveform, sr = sf.read(decoded, dtype="float32", always_2d=True)
            decoder = "imageio-ffmpeg"
    if waveform.size == 0 or sr <= 0:
        raise ValueError("Audio is empty or has an invalid sample rate")
    if not np.isfinite(waveform).all():
        raise ValueError("Audio contains non-finite samples")
    return waveform, int(sr), decoder


def load_audio(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    waveform, sr, _ = _decode(path)
    waveform = waveform.mean(axis=1, dtype=np.float32)
    if target_sr is not None and sr != target_sr:
        if target_sr <= 0:
            raise ValueError("target_sr must be positive")
        divisor = math.gcd(sr, target_sr)
        waveform = resample_poly(waveform, target_sr // divisor, sr // divisor).astype(np.float32)
        sr = target_sr
    return np.ascontiguousarray(waveform, dtype=np.float32), sr


def audio_metadata(path: str | Path, sha256: str | None = None) -> dict:
    path = Path(path).expanduser().resolve(strict=True)
    waveform, sr, decoder = _decode(path)
    return {
        "filepath": str(path), "sha256": sha256 or file_sha256(path),
        "size_bytes": os.stat(path).st_size, "sample_rate": sr,
        "channels": waveform.shape[1], "frames": waveform.shape[0],
        "duration": waveform.shape[0] / sr, "decoder": decoder,
    }
