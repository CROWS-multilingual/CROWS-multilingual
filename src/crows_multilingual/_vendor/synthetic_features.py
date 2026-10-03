#!/usr/bin/env python3
"""Standalone synthetic-speech feature dump generator.

This script mirrors the logic used by
``speech-quality-scorer/scripts/calibrate_synthetic_path_robust.py`` with
``--bypass-refusal`` support, but keeps the relevant feature extraction and
scoring logic in one file so it can run outside the ``speech_quality_scorer``
package.

Example:

    python generate_synthetic_path_robust_features.py \
        --base /path/to/data \
        --out synthetic_features.json \
        --bypass-refusal \
        --workers 64

For WebM/Opus/M4A/etc. inputs, install the system ``ffmpeg`` binary in
addition to the Python packages in ``requirements.txt``. MP3 can be decoded by
newer libsndfile builds, with ``ffmpeg`` used as a fallback.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

# Per-file parallelism gives better CPU utilisation here than letting every
# NumPy/SciPy call spawn its own native thread pool. Users can override these
# from the shell when they want a different oversubscription policy.
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_env, "1")

import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt, hilbert

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is in requirements, but keep CLI usable.
    tqdm = None

logger = logging.getLogger("synthetic_feature_generation")

AUDIO_EXTS = (
    ".webm",
    ".wav",
    ".mp4",
    ".m4a",
    ".mp3",
    ".ogg",
    ".opus",
    ".flac",
)

_LIBSNDFILE_EXTS = {
    ".wav",
    ".flac",
    ".ogg",
    ".mp3",
    ".aiff",
    ".aif",
    ".au",
    ".raw",
    ".w64",
    ".caf",
    ".rf64",
}

FEATURE_KEYS: tuple[str, ...] = (
    "high_band_entropy",
    "high_band_grid",
    "jitter",
    "shimmer",
    "cpps",
    "breath_pause",
    "phase",
    "modulation",
    "room_tone",
)

_REAL_LABELS = {"real", "bonafide", "genuine", "human", "real_in_df", "real_plain"}
_FAKE_LABELS = {
    "df",
    "fake",
    "spoof",
    "synthetic",
    "deepfake",
    "tts",
    "ai",
    "df_in_real",
    "df_plain",
}

SYNTHETIC_REFERENCE_V1: dict[str, Any] = {
    "version": 2,
    "features": {
        "high_band_entropy": {"mean": 0.778, "std": 0.043, "sign": 1},
        "high_band_grid": {"mean": 0.119, "std": 0.044, "sign": 0},
        "jitter": {"mean": 0.0174, "std": 0.0086, "sign": 1},
        "shimmer": {"mean": 0.537, "std": 0.139, "sign": 0},
        "cpps": {"mean": 23.39, "std": 0.81, "sign": 1},
        "breath_pause": {"mean": 2.46, "std": 2.80, "sign": 0},
        "phase": {"mean": 0.088, "std": 0.017, "sign": 1},
        "modulation": {"mean": 0.0, "std": 1.0, "sign": 0},
        "room_tone": {"mean": 0.0086, "std": 0.0079, "sign": 0},
    },
}


@dataclass(frozen=True)
class MinGE:
    conservative: float
    aggressive: float


@dataclass(frozen=True)
class MaxLE:
    conservative: float
    aggressive: float


@dataclass(frozen=True)
class AnalysisParams:
    full_scale: float = 1.0
    numerical_eps: float = 1e-12
    snr_frame_ms: int = 30
    snr_noise_percentile: float = 10.0
    snr_speech_percentile: float = 90.0
    snr_clip_db_min: float = -10.0
    snr_clip_db_max: float = 80.0
    c50_early_lag_fraction: float = 0.05
    c50_min_lag_samples: int = 4
    c50_segment_fallback_db: float = 20.0
    c50_log_ratio_clip_db_min: float = -10.0
    c50_log_ratio_clip_db_max: float = 30.0
    c50_file_window_sec: float = 1.0
    c50_file_hop_sec: float = 0.5
    drr_direct_window_sec: float = 0.0025
    drr_min_lag_samples: int = 4
    drr_segment_fallback_db: float = 15.0
    drr_log_ratio_clip_db_min: float = -10.0
    drr_log_ratio_clip_db_max: float = 20.0
    drr_file_window_sec: float = 1.0
    drr_file_hop_sec: float = 0.5
    clipping_amplitude_threshold: float = 0.995
    silence_frame_ms: int = 30
    silence_energy_threshold_db: float = -50.0


@dataclass(frozen=True)
class SyntheticSpeechParams:
    algorithm_version: str = "synthetic-smell-test/0.2-empirical"
    frame_ms: int = 30
    hop_ms: int = 10
    min_duration_sec: MinGE = field(default_factory=lambda: MinGE(8.0, 6.0))
    min_voiced_duration_sec: MinGE = field(default_factory=lambda: MinGE(3.0, 2.0))
    min_voiced_frames: MinGE = field(default_factory=lambda: MinGE(240.0, 200.0))
    min_sample_rate_hz: MinGE = field(default_factory=lambda: MinGE(22050.0, 16000.0))
    max_clipping_percent: MaxLE = field(default_factory=lambda: MaxLE(0.5, 1.0))
    max_silence_ratio: MaxLE = field(default_factory=lambda: MaxLE(0.75, 0.85))
    refuse_on_loudness_normalised: bool = True
    refuse_on_non_speech: bool = True
    pause_stats_min_duration_sec: MinGE = field(default_factory=lambda: MinGE(35.0, 30.0))
    lower_entropy_band_hz: tuple[float, float] = (4000.0, 6000.0)
    upper_entropy_band_hz: tuple[float, float] = (6000.0, 7600.0)
    upper_band_preferred_min_sr_hz: int = 22050
    modulation_probe_hz: tuple[float, ...] = (12.5, 25.0, 50.0, 75.0, 86.0, 100.0)
    mains_notch_hz: tuple[float, ...] = (50.0, 60.0, 100.0, 120.0)
    mains_notch_bandwidth_hz: float = 6.0
    zscore_strong_threshold: MinGE = field(default_factory=lambda: MinGE(3.0, 2.5))
    zscore_note_threshold: MinGE = field(default_factory=lambda: MinGE(2.0, 1.5))
    missing_feature_subscore: float = 0.5
    aggregation_weights_v1: dict[str, float] = field(
        default_factory=lambda: {
            "cpps": 0.40,
            "phase": 0.25,
            "high_band_entropy": 0.12,
            "jitter": 0.10,
            "shimmer": 0.03,
            "high_band_grid": 0.03,
            "breath_pause": 0.03,
            "modulation": 0.02,
            "room_tone": 0.02,
        }
    )


@dataclass
class AcousticMetrics:
    duration_sec: float = 0.0
    sample_rate: int = 0
    snr_db: float = 0.0
    c50_db: float = 0.0
    drr_db: float = 0.0
    clipping_percent: float = 0.0
    silence_ratio: float = 0.0
    silence_max_sec: float = 0.0


@dataclass
class CalibrationInfo:
    working_sr: int = 0
    source_sr: int = 0
    source_channels: int = 0
    full_scale: float = 1.0
    normalised: bool = False
    peak_amplitude: float = 0.0


@dataclass
class SyntheticSpeechMetrics:
    available: bool = False
    suspicion_score: float = 0.5
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)
    subscores: dict[str, float] = field(default_factory=dict)
    feature_available: dict[str, bool] = field(default_factory=dict)
    feature_zscores: dict[str, float] = field(default_factory=dict)
    analyzed_frame_count: int = 0
    voiced_frame_count: int = 0
    voiced_duration_sec: float = 0.0
    spectral_entropy_4_6khz: float = 0.0
    spectral_entropy_6_7p6khz: float = 0.0
    high_band_grid_score: float = 0.0
    high_band_supported: bool = False
    jitter_local_median: float = 0.0
    jitter_local_p10: float = 0.0
    jitter_local_p90: float = 0.0
    jitter_method: str = ""
    shimmer_local_median_db: float = 0.0
    shimmer_local_p10_db: float = 0.0
    shimmer_local_p90_db: float = 0.0
    cpps_median_db: float = 0.0
    cpps_iqr_db: float = 0.0
    pause_rate_per_min: float = 0.0
    pause_duration_cv: float = 0.0
    breath_candidate_rate_per_min: float = 0.0
    pause_stats_available: bool = False
    phase_residual_std: float = 0.0
    modulation_peak_hz: float = 0.0
    modulation_peak_zscore: float = 0.0
    room_tone_consistency: float = 0.0
    digital_flat_silence_ratio: float = 0.0
    refused_reason: str = ""


@dataclass(frozen=True)
class LoadedAudio:
    metrics_audio: np.ndarray
    metrics_sr: int
    synthetic_audio: np.ndarray | None
    synthetic_sr: int | None
    source_sr: int
    source_channels: int


def _downmix_to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    n_channels = audio.shape[1]
    if n_channels == 1:
        return audio[:, 0].astype(np.float32, copy=False)
    summed = audio.sum(axis=1, dtype=np.float64)
    mono = summed / np.sqrt(n_channels)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1.0:
        mono = summed / n_channels
    return mono.astype(np.float32, copy=False)


def _ffmpeg_to_wav(src: str | Path, *, target_sr: int | None) -> tuple[np.ndarray, int]:
    # Packaging-only adaptation: the package supplies the same FFmpeg decoder
    # through imageio-ffmpeg even when there is no system binary on PATH.
    from ..audio import ffmpeg_executable

    ffmpeg_binary = ffmpeg_executable()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    cmd = [ffmpeg_binary, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-ac", "1"]
    if target_sr is not None:
        cmd.extend(["-ar", str(int(target_sr))])
    cmd.extend(["-acodec", "pcm_f32le", "-f", "wav", tmp_path])
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed for '{src}':\n{result.stderr.strip()}")
        audio, sr = sf.read(tmp_path, dtype="float32", always_2d=True)
        return _downmix_to_mono(audio), int(sr)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def probe_audio_metadata(path: str | Path) -> tuple[int, int]:
    path = Path(path)
    try:
        info = sf.info(str(path))
        return int(info.samplerate), int(info.channels)
    except Exception:
        if shutil.which("ffprobe") is None:
            return 0, 0
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=sample_rate,channels",
                    "-of",
                    "default=noprint_wrappers=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                return 0, 0
            sr_val, ch_val = 0, 0
            for line in result.stdout.splitlines():
                if line.startswith("sample_rate="):
                    sr_val = int(line.split("=", 1)[1])
                elif line.startswith("channels="):
                    ch_val = int(line.split("=", 1)[1])
            return sr_val, ch_val
        except Exception:
            return 0, 0


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int, path_hint: str) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot resample '{path_hint}' from {src_sr} Hz to {dst_sr} Hz: "
            "install librosa/soxr from requirements.txt or pre-resample inputs."
        ) from exc
    return librosa.resample(audio, orig_sr=src_sr, target_sr=dst_sr, res_type="soxr_hq")


def load_audio_dual(
    path: str | Path,
    *,
    metrics_sr: int = 16000,
    synthetic_sr: int | None = None,
) -> LoadedAudio:
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Audio file is empty (0 bytes): {path}")

    want_synth = synthetic_sr is not None
    probed_sr, probed_channels = probe_audio_metadata(path)
    decode_sr = None if want_synth else int(metrics_sr)

    if path.suffix.lower() in _LIBSNDFILE_EXTS:
        try:
            audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
            audio = _downmix_to_mono(audio)
            sr = int(sr)
        except Exception:
            audio, sr = _ffmpeg_to_wav(path, target_sr=decode_sr)
    else:
        audio, sr = _ffmpeg_to_wav(path, target_sr=decode_sr)

    source_sr = int(probed_sr or sr)
    source_channels = int(probed_channels)

    if want_synth:
        assert synthetic_sr is not None
        effective_synth_sr = min(int(synthetic_sr), int(source_sr))
        synth_audio = _resample(audio, sr, effective_synth_sr, str(path))
        metrics_audio = _resample(audio, sr, int(metrics_sr), str(path))
        return LoadedAudio(
            metrics_audio=metrics_audio,
            metrics_sr=int(metrics_sr),
            synthetic_audio=synth_audio,
            synthetic_sr=int(effective_synth_sr),
            source_sr=source_sr,
            source_channels=source_channels,
        )

    metrics_audio = _resample(audio, sr, int(metrics_sr), str(path))
    return LoadedAudio(
        metrics_audio=metrics_audio,
        metrics_sr=int(metrics_sr),
        synthetic_audio=None,
        synthetic_sr=None,
        source_sr=source_sr,
        source_channels=source_channels,
    )


def _autocorr_positive_lags(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, n=nfft)
    return np.fft.irfft(f * np.conj(f), n=nfft)[:n]


def _rms_dbfs(x: np.ndarray, p: AnalysisParams) -> float:
    if x.size == 0:
        return -np.inf
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + p.numerical_eps))
    return 20.0 * np.log10(rms / p.full_scale + p.numerical_eps)


def estimate_snr(audio: np.ndarray, sr: int, analysis: AnalysisParams) -> float:
    frame_len = int(sr * analysis.snr_frame_ms / 1000)
    n_frames = len(audio) // frame_len
    if n_frames < 2:
        return 0.0
    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + analysis.numerical_eps)
    rms_db = 20.0 * np.log10(rms / analysis.full_scale + analysis.numerical_eps)
    noise_floor = float(np.percentile(rms_db, analysis.snr_noise_percentile))
    speech_level = float(np.percentile(rms_db, analysis.snr_speech_percentile))
    return float(np.clip(speech_level - noise_floor, analysis.snr_clip_db_min, analysis.snr_clip_db_max))


def _estimate_c50_segment(segment: np.ndarray, sr: int, p: AnalysisParams) -> float:
    max_lag = min(sr, len(segment))
    if max_lag < p.c50_min_lag_samples:
        return p.c50_segment_fallback_db
    x = segment[:max_lag].astype(np.float64)
    x = (x - x.mean()) * np.hanning(len(x))
    autocorr = _autocorr_positive_lags(x)
    boundary = int(p.c50_early_lag_fraction * sr)
    if boundary >= len(autocorr):
        return p.c50_segment_fallback_db
    early = float(np.sum(autocorr[:boundary] ** 2))
    late = float(np.sum(autocorr[boundary:] ** 2))
    if late < p.numerical_eps:
        return p.c50_segment_fallback_db
    return float(
        np.clip(
            10.0 * np.log10(early / late + p.numerical_eps),
            p.c50_log_ratio_clip_db_min,
            p.c50_log_ratio_clip_db_max,
        )
    )


def estimate_c50(audio: np.ndarray, sr: int, analysis: AnalysisParams) -> float:
    if len(audio) < analysis.c50_min_lag_samples:
        return analysis.c50_segment_fallback_db
    win = max(int(round(analysis.c50_file_window_sec * sr)), 1)
    hop = max(int(round(analysis.c50_file_hop_sec * sr)), 1)
    if len(audio) <= win:
        return _estimate_c50_segment(audio, sr, analysis)
    values = [
        _estimate_c50_segment(audio[start : start + win], sr, analysis)
        for start in range(0, len(audio) - win + 1, hop)
    ]
    return float(np.median(values)) if values else _estimate_c50_segment(audio[-win:], sr, analysis)


def _estimate_drr_segment(segment: np.ndarray, sr: int, p: AnalysisParams) -> float:
    max_lag = min(sr, len(segment))
    if max_lag < p.drr_min_lag_samples:
        return p.drr_segment_fallback_db
    x = segment[:max_lag].astype(np.float64)
    x = (x - x.mean()) * np.hanning(len(x))
    autocorr = _autocorr_positive_lags(x)
    direct_samples = max(int(p.drr_direct_window_sec * sr), 1)
    direct_energy = float(np.sum(autocorr[:direct_samples] ** 2))
    reverb_energy = float(np.sum(autocorr[direct_samples:] ** 2))
    if reverb_energy < p.numerical_eps:
        return p.drr_segment_fallback_db
    return float(
        np.clip(
            10.0 * np.log10(direct_energy / reverb_energy + p.numerical_eps),
            p.drr_log_ratio_clip_db_min,
            p.drr_log_ratio_clip_db_max,
        )
    )


def estimate_drr(audio: np.ndarray, sr: int, analysis: AnalysisParams) -> float:
    if len(audio) < analysis.drr_min_lag_samples:
        return analysis.drr_segment_fallback_db
    win = max(int(round(analysis.drr_file_window_sec * sr)), 1)
    hop = max(int(round(analysis.drr_file_hop_sec * sr)), 1)
    if len(audio) <= win:
        return _estimate_drr_segment(audio, sr, analysis)
    values = [
        _estimate_drr_segment(audio[start : start + win], sr, analysis)
        for start in range(0, len(audio) - win + 1, hop)
    ]
    return float(np.median(values)) if values else _estimate_drr_segment(audio[-win:], sr, analysis)


def detect_clipping(audio: np.ndarray, analysis: AnalysisParams) -> float:
    if len(audio) == 0:
        return 0.0
    return float(np.sum(np.abs(audio) >= analysis.clipping_amplitude_threshold) / len(audio) * 100.0)


def compute_silence_stats(
    audio: np.ndarray,
    sr: int,
    *,
    analysis: AnalysisParams,
    skip_sec: float = 0.0,
    skip_end_sec: float = 0.0,
) -> tuple[float, float]:
    skip_samples = int(sr * skip_sec)
    audio = audio[skip_samples:]
    skip_end_samples = int(sr * skip_end_sec)
    if skip_end_samples > 0 and len(audio) > skip_end_samples:
        audio = audio[:-skip_end_samples]
    elif skip_end_samples > 0:
        return 1.0, 0.0

    frame_len = int(sr * analysis.silence_frame_ms / 1000)
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        return 1.0, 0.0

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + analysis.numerical_eps)
    rms_dbfs = 20.0 * np.log10(rms / analysis.full_scale + analysis.numerical_eps)
    silent = rms_dbfs < analysis.silence_energy_threshold_db
    ratio = float(np.sum(silent) / n_frames)

    if not silent.any():
        max_run_sec = 0.0
    else:
        padded = np.concatenate(([False], silent, [False]))
        edges = np.diff(padded.astype(np.int8))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        max_run_sec = float((ends - starts).max() * (analysis.silence_frame_ms / 1000.0))
    return ratio, max_run_sec


def compute_acoustic_metrics(audio: np.ndarray, sr: int, analysis: AnalysisParams) -> AcousticMetrics:
    silence_ratio, silence_max_sec = compute_silence_stats(
        audio,
        sr,
        analysis=analysis,
        skip_sec=5.0,
        skip_end_sec=5.0,
    )
    return AcousticMetrics(
        duration_sec=round(len(audio) / sr, 3),
        sample_rate=sr,
        snr_db=round(estimate_snr(audio, sr, analysis), 2),
        c50_db=round(estimate_c50(audio, sr, analysis), 2),
        drr_db=round(estimate_drr(audio, sr, analysis), 2),
        clipping_percent=round(detect_clipping(audio, analysis), 4),
        silence_ratio=round(silence_ratio, 4),
        silence_max_sec=round(silence_max_sec, 3),
    )


def calibration_from_buffer(
    audio: np.ndarray,
    sr: int,
    *,
    source_sr: int | None,
    source_channels: int | None,
) -> CalibrationInfo:
    return CalibrationInfo(
        working_sr=int(sr),
        source_sr=int(source_sr or 0),
        source_channels=int(source_channels or 0),
        full_scale=1.0,
        normalised=False,
        peak_amplitude=float(np.max(np.abs(audio))) if len(audio) else 0.0,
    )


def _refusal(
    reason: str,
    *,
    params: SyntheticSpeechParams,
    reasons_extra: list[str] | None = None,
) -> SyntheticSpeechMetrics:
    reasons = [reason]
    if reasons_extra:
        reasons.extend(reasons_extra)
    return SyntheticSpeechMetrics(
        available=False,
        suspicion_score=0.5,
        confidence=0.0,
        reasons=reasons,
        refused_reason=reason,
    )


def _ref_triplet(key: str) -> tuple[float, float, int]:
    block = SYNTHETIC_REFERENCE_V1["features"][key]
    return float(block["mean"]), float(block["std"]), int(block["sign"])


def _score_feature(z: float, sign: int, *, params: SyntheticSpeechParams) -> float:
    if sign == 0:
        return params.missing_feature_subscore
    if sign == 2:
        t = np.clip(abs(z) / (2.0 * params.zscore_strong_threshold.aggressive), 0.0, 0.5)
        return float(0.5 + t)
    t = np.clip((sign * z) / (2.0 * params.zscore_strong_threshold.aggressive), -0.5, 0.5)
    return float(0.5 + t)


def _aggregate(subscores: dict[str, float], weights: dict[str, float]) -> float:
    return float(sum(weights.get(k, 0.0) * subscores[k] for k in FEATURE_KEYS))


def _confidence(
    *,
    params: SyntheticSpeechParams,
    duration_sec: float,
    voiced_duration_sec: float,
    sr: int,
    silence_ratio: float,
    clipping_percent: float,
    snr_db: float,
    feature_available: dict[str, bool],
    weights: dict[str, float],
    codec_bandlimit: bool,
    loudness_norm_reduces: bool,
    music_rhythmic_penalty: float = 1.0,
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    d_f = min(1.0, duration_sec / 30.0)
    v_f = min(1.0, voiced_duration_sec / 10.0)
    if sr >= 22050:
        sr_f = 1.0
    elif sr >= 16000:
        sr_f = 0.7
    else:
        sr_f = 0.4
    silence_f = float(np.clip(1.0 - max(0.0, silence_ratio - 0.5) / 0.5, 0.0, 1.0))
    clip_f = 1.0 - min(1.0, clipping_percent / max(params.max_clipping_percent.aggressive, 1e-9))
    noise_f = float(np.clip(snr_db / 25.0, 0.0, 1.0))
    cov = sum(weights[k] for k in FEATURE_KEYS if feature_available.get(k, False))
    prod = d_f * v_f * sr_f * silence_f * clip_f * noise_f * cov * music_rhythmic_penalty
    if codec_bandlimit:
        prod *= 0.75
        reasons.append("codec_bandlimit_reduces_confidence")
    if loudness_norm_reduces:
        prod *= 0.75
        reasons.append("loudness_normalised_reduces_confidence")
    return float(np.clip(prod, 0.0, 1.0)), reasons


def _stft_mag(audio: np.ndarray, sr: int, frame_ms: int, hop_ms: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(audio, dtype=np.float64)
    wlen = max(int(sr * frame_ms / 1000), 2)
    hop = max(int(sr * hop_ms / 1000), 1)
    n_frames = 1 + max(0, (len(x) - wlen) // hop)
    if n_frames < 1:
        return np.zeros((0, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    win = np.hanning(wlen).astype(np.float64)
    n_fft = max(256, 1 << int(np.ceil(np.log2(wlen))))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    out = np.zeros((n_frames, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_frames):
        start = i * hop
        seg = np.zeros(n_fft, dtype=np.float64)
        chunk = x[start : start + wlen]
        seg[: len(chunk)] = chunk * win[: len(chunk)]
        out[i] = np.abs(np.fft.rfft(seg, n=n_fft)) + 1e-12
    return out, freqs


def _bin_mask(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (freqs >= lo) & (freqs <= hi)


def _norm_entropy(power_row: np.ndarray, mask: np.ndarray) -> float:
    p = power_row[mask].astype(np.float64)
    if p.size < 2:
        return 0.0
    p = p / (p.sum() + 1e-12)
    h = -np.sum(p * np.log(p + 1e-12))
    return float(h / math.log(p.size + 1e-12))


def _silence_mask_frames(
    audio: np.ndarray,
    sr: int,
    frame_ms: int,
    hop_ms: int,
    analysis: AnalysisParams,
) -> tuple[np.ndarray, int]:
    x = np.asarray(audio, dtype=np.float64)
    wlen = max(int(sr * frame_ms / 1000), 2)
    hop = max(int(sr * hop_ms / 1000), 1)
    n_frames = 1 + max(0, (len(x) - wlen) // hop)
    if n_frames < 1:
        return np.zeros(0, dtype=bool), hop
    silent = np.zeros(n_frames, dtype=bool)
    win = np.hanning(wlen).astype(np.float64)
    for i in range(n_frames):
        start = i * hop
        chunk = x[start : start + wlen]
        if len(chunk) < wlen:
            chunk = np.pad(chunk, (0, wlen - len(chunk)))
        rms = float(np.sqrt(np.mean((chunk * win) ** 2) + analysis.numerical_eps))
        db = 20.0 * math.log10(rms / analysis.full_scale + analysis.numerical_eps)
        silent[i] = db < analysis.silence_energy_threshold_db
    return silent, hop


def _harmonicity_frame(frame: np.ndarray, sr: int, f0_lo: float = 70.0, f0_hi: float = 500.0) -> float:
    x = frame.astype(np.float64)
    x = x - x.mean()
    if np.max(np.abs(x)) < 1e-9:
        return 0.0
    x = x * np.hanning(len(x))
    n = len(x)
    ac = np.correlate(x, x, mode="full")[n - 1 :]
    ac = ac / (ac[0] + 1e-12)
    lag_lo = max(1, int(sr / f0_hi))
    lag_hi = min(n - 1, int(sr / f0_lo))
    if lag_hi <= lag_lo:
        return 0.0
    return float(np.max(ac[lag_lo:lag_hi]))


def _voiced_mask(
    audio: np.ndarray,
    sr: int,
    frame_ms: int,
    hop_ms: int,
    analysis: AnalysisParams,
    *,
    min_harm: float = 0.12,
) -> np.ndarray:
    silent, hop = _silence_mask_frames(audio, sr, frame_ms, hop_ms, analysis)
    if len(silent) == 0:
        return np.zeros(0, dtype=bool)
    wlen = max(int(sr * frame_ms / 1000), 2)
    voiced = np.zeros(len(silent), dtype=bool)
    for i in range(len(silent)):
        if silent[i]:
            continue
        start = i * hop
        frame = audio[start : start + wlen]
        if len(frame) < wlen:
            frame = np.pad(frame.astype(np.float64), (0, wlen - len(frame)))
        voiced[i] = _harmonicity_frame(frame, sr) >= min_harm
    return voiced


def _check_non_speech(
    audio: np.ndarray,
    sr: int,
    frame_ms: int,
    hop_ms: int,
    analysis: AnalysisParams,
) -> bool:
    silent, hop = _silence_mask_frames(audio, sr, frame_ms, hop_ms, analysis)
    wlen = max(int(sr * frame_ms / 1000), 2)
    harms: list[float] = []
    for i in range(len(silent)):
        if silent[i]:
            continue
        start = i * hop
        frame = audio[start : start + wlen]
        if len(frame) < wlen:
            frame = np.pad(frame.astype(np.float64), (0, wlen - len(frame)))
        harms.append(_harmonicity_frame(frame, sr))
    if len(harms) < 5:
        return True
    return float(np.median(harms)) < 0.08


def _parabolic_peak(y: np.ndarray, x: int) -> tuple[float, float]:
    if x <= 0 or x >= len(y) - 1:
        return float(x), float(y[x])
    y0, y1, y2 = float(y[x - 1]), float(y[x]), float(y[x + 1])
    denom = y0 - 2 * y1 + y2
    if abs(denom) < 1e-12:
        return float(x), y1
    dx = 0.5 * (y0 - y2) / denom
    yv = y1 - 0.25 * (y0 - y2) * dx
    return x + dx, yv


def _track_periods(
    audio: np.ndarray,
    sr: int,
    voiced: np.ndarray,
    frame_ms: int,
    hop_ms: int,
    *,
    f0_lo: float = 70.0,
    f0_hi: float = 500.0,
) -> tuple[list[tuple[int, float, float]], str]:
    wlen = max(int(sr * frame_ms / 1000), 2)
    hop = max(int(sr * hop_ms / 1000), 1)
    entries: list[tuple[int, float, float]] = []
    x = np.asarray(audio, dtype=np.float64)
    for i in range(len(voiced)):
        if not voiced[i]:
            continue
        start = i * hop
        frame = x[start : start + wlen]
        if len(frame) < wlen:
            frame = np.pad(frame, (0, wlen - len(frame)))
        frame = (frame - frame.mean()) * np.hanning(len(frame))
        n = len(frame)
        ac = np.correlate(frame, frame, mode="full")[n - 1 :]
        if ac[0] < 1e-18:
            continue
        acn = ac / ac[0]
        lag_lo = max(1, int(sr / f0_hi))
        lag_hi = min(n - 1, int(sr / f0_lo))
        if lag_hi <= lag_lo + 2:
            continue
        seg = acn[lag_lo:lag_hi]
        rel_peak = float(np.max(seg))
        if rel_peak < 0.25:
            continue
        xi = int(np.argmax(seg)) + lag_lo
        refined_lag, pv = _parabolic_peak(acn, xi)
        if pv < 0.25:
            continue
        period = refined_lag / sr
        if period > 0:
            entries.append((i, float(period), rel_peak))
    return entries, "autocorr+parabolic" if entries else "unavailable"


def _jitter_stats(entries: list[tuple[int, float, float]]) -> tuple[float, float, float]:
    if len(entries) < 2:
        return 0.0, 0.0, 0.0
    local: list[float] = []
    for (i0, p0, _), (i1, p1, _) in pairwise(entries):
        if i1 == i0 + 1:
            local.append(abs(p1 - p0) / (0.5 * (p0 + p1) + 1e-12))
    if len(local) < 2:
        return 0.0, 0.0, 0.0
    arr = np.asarray(local, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 10)), float(np.percentile(arr, 90))


def _shimmer_stats(
    entries: list[tuple[int, float, float]],
    audio: np.ndarray,
    sr: int,
    frame_ms: int,
    hop_ms: int,
) -> tuple[float, float, float]:
    if len(entries) < 2:
        return 0.0, 0.0, 0.0
    wlen = max(int(sr * frame_ms / 1000), 2)
    hop = max(int(sr * hop_ms / 1000), 1)
    x = np.asarray(audio, dtype=np.float64)
    amps: list[float] = []
    for fr, _, _ in entries:
        start = fr * hop
        seg = x[start : start + wlen]
        if len(seg) < wlen:
            seg = np.pad(seg.astype(np.float64), (0, wlen - len(seg)))
        amps.append(float(np.max(np.abs(seg)) + 1e-12))
    sh: list[float] = []
    for k in range(len(entries) - 1):
        i0, _, _ = entries[k]
        i1, _, _ = entries[k + 1]
        if i1 != i0 + 1:
            continue
        sh.append(abs(20.0 * math.log10(amps[k + 1] / amps[k])))
    if len(sh) < 2:
        return 0.0, 0.0, 0.0
    arr = np.asarray(sh, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 10)), float(np.percentile(arr, 90))


def _n_consecutive_frame_pairs(entries: list[tuple[int, float, float]]) -> int:
    return sum(1 for (i0, _, _), (i1, _, _) in pairwise(entries) if i1 == i0 + 1)


def _cpps_frames(mag: np.ndarray, freqs: np.ndarray, voiced: np.ndarray) -> list[float]:
    lo_m = _bin_mask(freqs, 80.0, 5000.0)
    if not np.any(lo_m):
        return []
    out: list[float] = []
    for t in range(mag.shape[0]):
        if t >= len(voiced) or not voiced[t]:
            continue
        m = mag[t][lo_m]
        m = m / (np.max(m) + 1e-12)
        logm = np.log(m + 1e-8)
        c = np.fft.irfft(np.log(np.abs(np.fft.rfft(logm, n=len(logm) * 2)) + 1e-12))[: len(logm)]
        if len(c) < 8:
            continue
        mid = c[2 : len(c) // 2]
        peak = float(np.max(mid))
        med = float(np.median(mid))
        ratio = (peak + 1e-12) / (med + 1e-12)
        if not math.isfinite(ratio) or ratio <= 0.0:
            ratio = (abs(peak) + 1e-12) / (abs(med) + 1e-12)
        out.append(20.0 * math.log10(max(ratio, 1e-12)))
    return out


def _pause_breath_stats(
    audio: np.ndarray,
    sr: int,
    silent: np.ndarray,
    hop: int,
    frame_ms: int,
    mag: np.ndarray,
    voiced: np.ndarray,
    *,
    pause_stats_min_sec: float,
) -> tuple[float, float, float, bool, float]:
    hop_sec = hop / sr
    runs: list[int] = []
    in_run = False
    run_len = 0
    for s in silent:
        if s:
            if not in_run:
                in_run = True
                run_len = 1
            else:
                run_len += 1
        else:
            if in_run:
                runs.append(run_len)
            in_run = False
            run_len = 0
    if in_run:
        runs.append(run_len)

    dur_sec = len(audio) / sr
    pause_lens = [r * hop_sec for r in runs if r * hop_sec >= 0.2]
    ppm = float(len(pause_lens) / max(dur_sec / 60.0, 1e-9))
    if len(pause_lens) >= 2:
        pv = np.asarray(pause_lens, dtype=np.float64)
        pause_cv = float(np.std(pv) / (np.mean(pv) + 1e-9))
    else:
        pause_cv = 0.0
    stats_avail = dur_sec >= pause_stats_min_sec

    breaths = 0
    wlen = max(int(sr * frame_ms / 1000), 2)
    i = 0
    nv = len(voiced)
    while i < len(silent):
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < len(silent) and silent[j]:
            j += 1
        run = j - i
        seg_dur = run * hop_sec
        if 0.1 <= seg_dur <= 0.8:
            left_v = voiced[max(0, i - 1)] if i > 0 else False
            right_v = voiced[min(nv - 1, j)] if j < nv else False
            if left_v or right_v:
                start = i * hop
                seg = audio[start : start + run * hop + wlen]
                if len(seg) >= 4:
                    flat = float(np.std(seg) / (np.mean(np.abs(seg)) + 1e-9))
                    t0, t1 = max(0, i - 1), min(mag.shape[0], j + 2)
                    if t1 > t0:
                        spec_mean = np.mean(mag[t0:t1], axis=0)
                        spec_mean = spec_mean / (np.sum(spec_mean) + 1e-12)
                        flat_spec = float(
                            np.exp(np.mean(np.log(spec_mean + 1e-12)))
                            / (np.mean(spec_mean) + 1e-12)
                        )
                        if flat_spec > 0.25 and flat > 0.02:
                            breaths += 1
        i = j

    br = float(breaths / max(dur_sec / 60.0, 1e-9))
    return ppm, pause_cv, br, stats_avail, pause_cv


def _phase_residual_std(audio: np.ndarray, sr: int, voiced: np.ndarray, hop_ms: int) -> float:
    if sr < 16000 or len(audio) < 256:
        return 0.0
    nyq = sr * 0.5
    lo = 300.0 / nyq
    hi = min(3000.0 / nyq, 0.99)
    if hi <= lo:
        return 0.0
    b, a = butter(4, [lo, hi], btype="band")
    try:
        xf = filtfilt(b, a, np.asarray(audio, dtype=np.float64))
    except ValueError:
        return 0.0
    hop = max(int(sr * hop_ms / 1000), 1)
    wlen = max(int(sr * 0.03), 256)
    phase = np.unwrap(np.angle(hilbert(xf)))
    res: list[float] = []
    n_frames = 1 + max(0, (len(phase) - wlen) // hop)
    for i in range(min(n_frames, len(voiced))):
        if not voiced[i]:
            continue
        start = i * hop
        seg = phase[start : start + wlen]
        if len(seg) < wlen:
            continue
        d1 = np.diff(seg)
        d2 = np.diff(d1)
        res.extend(np.abs(d2).tolist())
    if len(res) < 8:
        return 0.0
    return float(np.std(np.asarray(res, dtype=np.float64)))


def _modulation_peak(audio: np.ndarray, sr: int, params: SyntheticSpeechParams) -> tuple[float, float, float]:
    x = np.asarray(audio, dtype=np.float64)
    if len(x) < sr:
        return 0.0, 0.0, 1.0
    raw_env = np.abs(hilbert(x)) + 1e-8
    if float(np.std(raw_env) / (np.mean(raw_env) + 1e-12)) < 0.08:
        return 0.0, 0.0, 1.0
    k = max(3, sr // 50)
    env = raw_env - np.convolve(raw_env, np.ones(k) / k, mode="same")
    env = np.maximum(env, 1e-8)
    if float(np.std(env) / (np.mean(env) + 1e-12)) < 0.015:
        return 0.0, 0.0, 1.0
    nfft = 1 << int(np.ceil(np.log2(len(env))))
    spec = np.abs(np.fft.rfft(env - env.mean(), n=nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    spec_db = 20.0 * np.log10(spec + 1e-12)
    mask = np.ones_like(freqs, dtype=bool)
    bw = params.mains_notch_bandwidth_hz
    for f0 in params.mains_notch_hz:
        mask &= ~((freqs >= f0 - bw) & (freqs <= f0 + bw))
        for h in (2, 3):
            fh = f0 * h
            if fh <= freqs[-1]:
                mask &= ~((freqs >= fh - bw) & (freqs <= fh + bw))
    masked = np.where(mask, spec_db, np.nan)
    floor = float(np.nanmedian(masked))
    spread = float(np.nanstd(masked)) + 1e-9
    best_hz = 0.0
    best_z = -1e9
    for fh in params.modulation_probe_hz:
        idx = int(np.argmin(np.abs(freqs - fh)))
        if idx < 0 or idx >= len(masked) or not mask[idx]:
            continue
        v = masked[idx]
        if not math.isfinite(v):
            continue
        zsc = (float(v) - floor) / spread
        if zsc > best_z:
            best_z = zsc
            best_hz = float(freqs[idx])
    music_pen = 1.0
    probe_set = [float(p) for p in params.modulation_probe_hz]
    for i, f in enumerate(freqs):
        if f < 2 or f > 200 or not mask[i]:
            continue
        v = masked[i]
        if not math.isfinite(v):
            continue
        near = any(abs(f - p) < 2.0 for p in probe_set)
        if not near and v > floor + 4 * spread:
            music_pen = 0.85
            break
    return best_hz, float(best_z), music_pen


def _codec_bandlimit(mag: np.ndarray, freqs: np.ndarray) -> bool:
    m4 = _bin_mask(freqs, 3500, 4500)
    m6 = _bin_mask(freqs, 5500, 6500)
    m7 = _bin_mask(freqs, 7000, min(7900.0, freqs[-1]))
    if not (np.any(m4) and np.any(m6) and np.any(m7)):
        return False
    e4 = float(np.mean(mag[:, m4]))
    e6 = float(np.mean(mag[:, m6]))
    e7 = float(np.mean(mag[:, m7]))
    return e6 > 1e-8 and e7 / (e6 + 1e-12) < 0.08 and e4 / (e6 + 1e-12) > 3.0


def _room_tone_consistency(
    audio: np.ndarray,
    sr: int,
    silent: np.ndarray,
    hop: int,
    mag: np.ndarray,
) -> tuple[float, float]:
    hop_sec = hop / sr
    segments: list[tuple[int, int]] = []
    i = 0
    n = len(silent)
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        if (j - i) * hop_sec >= 0.05:
            segments.append((i, j))
        i = j
    if len(segments) < 2:
        return 1.0, 0.0
    vecs: list[np.ndarray] = []
    for a, b in segments[:8]:
        t0 = max(0, a)
        t1 = min(mag.shape[0], b)
        if t1 <= t0:
            continue
        v = np.mean(np.log(mag[t0:t1] + 1e-12), axis=0)
        v = v / (np.linalg.norm(v) + 1e-12)
        vecs.append(v)
    if len(vecs) < 2:
        return 1.0, 0.0
    sims: list[float] = []
    for ii in range(len(vecs)):
        for jj in range(ii + 1, len(vecs)):
            sims.append(float(np.dot(vecs[ii], vecs[jj])))
    cons = float(np.clip(np.mean(sims), 0.0, 1.0))
    return cons, float(1.0 - cons)


def _digital_flat_ratio(audio: np.ndarray, sr: int, silent: np.ndarray, hop: int) -> float:
    total = 0
    flat = 0
    i = 0
    while i < len(silent):
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < len(silent) and silent[j]:
            j += 1
        dur = (j - i) * hop / sr
        if dur < 0.05:
            i = j
            continue
        start = i * hop
        seg = audio[start : start + int(dur * sr)]
        total += len(seg)
        if float(np.mean(np.abs(seg))) < 1e-5:
            flat += len(seg)
        i = j
    return float(flat / max(total, 1))


def _high_band_grid_frame(log_mag: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    m = _bin_mask(freqs, lo, hi)
    if np.sum(m) < 4:
        return 0.0
    y = log_mag[m].astype(np.float64)
    k = max(3, len(y) // 8)
    env = np.convolve(y, np.ones(k) / k, mode="same")
    r = y - env
    dct = np.fft.irfft(np.fft.rfft(r, n=len(r) * 2))[: len(r)]
    low = int(max(1, len(dct) // 12))
    e_low = float(np.sum(dct[:low] ** 2))
    e_tot = float(np.sum(dct**2) + 1e-12)
    return e_low / e_tot


def _input_refusal(
    audio: np.ndarray,
    sr: int,
    params: SyntheticSpeechParams,
    acoustic: AcousticMetrics,
    calibration: CalibrationInfo,
    analysis: AnalysisParams,
    voiced: np.ndarray,
    voiced_dur: float,
) -> str:
    if acoustic.duration_sec < params.min_duration_sec.aggressive:
        return "duration_too_short"
    if sr < int(params.min_sample_rate_hz.aggressive):
        return "sample_rate_too_low"
    if calibration.normalised and params.refuse_on_loudness_normalised:
        return "loudness_normalised_input"
    if acoustic.silence_ratio > params.max_silence_ratio.aggressive:
        return "mostly_silence"
    if acoustic.clipping_percent > params.max_clipping_percent.aggressive:
        return "excessive_clipping"
    if params.refuse_on_non_speech and _check_non_speech(audio, sr, params.frame_ms, params.hop_ms, analysis):
        return "non_speech_input"
    n_v = int(np.sum(voiced))
    if n_v < int(params.min_voiced_frames.aggressive) or voiced_dur < params.min_voiced_duration_sec.aggressive:
        return "insufficient_voiced_audio"
    return ""


def compute_synthetic_speech_metrics(
    audio: np.ndarray,
    sr: int,
    *,
    params: SyntheticSpeechParams,
    acoustic: AcousticMetrics,
    calibration: CalibrationInfo,
) -> SyntheticSpeechMetrics:
    analysis = AnalysisParams()
    a = np.asarray(audio, dtype=np.float32).astype(np.float64).ravel()

    silent, hop = _silence_mask_frames(a, sr, params.frame_ms, params.hop_ms, analysis)
    voiced = _voiced_mask(a, sr, params.frame_ms, params.hop_ms, analysis)
    hop_sec = hop / sr
    voiced_dur = float(np.sum(voiced) * hop_sec)

    refuse = _input_refusal(a, sr, params, acoustic, calibration, analysis, voiced, voiced_dur)
    if refuse:
        return _refusal(refuse, params=params)

    weights = params.aggregation_weights_v1
    mag, freqs = _stft_mag(a, sr, params.frame_ms, params.hop_ms)
    n_frames = mag.shape[0]
    if n_frames == 0 or len(voiced) != n_frames:
        return _refusal("insufficient_voiced_audio", params=params)

    m_lo = _bin_mask(freqs, params.lower_entropy_band_hz[0], params.lower_entropy_band_hz[1])
    m_hi = _bin_mask(freqs, params.upper_entropy_band_hz[0], params.upper_entropy_band_hz[1])
    ent_lo: list[float] = []
    ent_hi: list[float] = []
    for t in range(n_frames):
        if not voiced[t]:
            continue
        row = mag[t] ** 2
        ent_lo.append(_norm_entropy(row, m_lo))
        if sr >= params.upper_band_preferred_min_sr_hz:
            ent_hi.append(_norm_entropy(row, m_hi))
    se46 = float(np.median(ent_lo)) if ent_lo else 0.0
    se67 = float(np.median(ent_hi)) if ent_hi else 0.0
    high_band_supported = sr >= params.upper_band_preferred_min_sr_hz
    raw_entropy = 0.5 * (se46 + se67) if high_band_supported and ent_hi else se46

    grids: list[float] = []
    for t in range(n_frames):
        if not voiced[t]:
            continue
        lm = np.log(mag[t] + 1e-12)
        grids.append(_high_band_grid_frame(lm, freqs, 4000.0, min(8000.0, freqs[-1] * 0.95)))
    grid_score = float(np.median(grids)) if grids else 0.0

    codec_bl = _codec_bandlimit(mag, freqs)
    entries, j_method = _track_periods(a, sr, voiced, params.frame_ms, params.hop_ms)
    jit_med, jit_p10, jit_p90 = _jitter_stats(entries)
    shim_med, shim_p10, shim_p90 = _shimmer_stats(entries, a, sr, params.frame_ms, params.hop_ms)

    cpps_list = _cpps_frames(mag, freqs, voiced)
    cpps_med = float(np.median(cpps_list)) if cpps_list else 0.0
    cpps_iqr = float(np.subtract(*np.percentile(cpps_list, [75, 25]))) if len(cpps_list) >= 3 else 0.0

    ppm, pause_cv, breath_r, pause_stats_ok, pause_cv_raw = _pause_breath_stats(
        a,
        sr,
        silent,
        hop,
        params.frame_ms,
        mag,
        voiced,
        pause_stats_min_sec=params.pause_stats_min_duration_sec.aggressive,
    )
    breath_reg_raw = 1.0 / (pause_cv_raw + 0.05)

    ph_std = _phase_residual_std(a, sr, voiced, params.hop_ms)
    mod_hz, mod_z, music_pen = _modulation_peak(a, sr, params)
    room_cons, room_incons = _room_tone_consistency(a, sr, silent, hop, mag)
    dflat = _digital_flat_ratio(a, sr, silent, hop)

    fa: dict[str, bool] = {k: True for k in FEATURE_KEYS}
    if len(entries) < 3 or _n_consecutive_frame_pairs(entries) < 2:
        fa["jitter"] = fa["shimmer"] = False
    if len(cpps_list) < 3:
        fa["cpps"] = False
    if not pause_stats_ok:
        fa["breath_pause"] = False
    if ph_std <= 0:
        fa["phase"] = False
    if mod_hz <= 0.0 or not math.isfinite(mod_z) or mod_z < -1e8:
        fa["modulation"] = False
    if len(silent) < 2:
        fa["room_tone"] = False

    def z_for(key: str, raw: float) -> tuple[float, int]:
        mean, std, sign = _ref_triplet(key)
        if std < 1e-9:
            std = 1.0
        if key == "modulation":
            return raw, sign
        return (raw - mean) / std, sign

    fz: dict[str, float] = {}
    sub: dict[str, float] = {}

    z_e, s_e = z_for("high_band_entropy", raw_entropy)
    fz["high_band_entropy"] = float(z_e)
    sub["high_band_entropy"] = _score_feature(z_e, s_e, params=params)

    z_g, s_g = z_for("high_band_grid", grid_score)
    fz["high_band_grid"] = float(z_g)
    sub["high_band_grid"] = _score_feature(z_g, s_g, params=params)

    z_j, s_j = z_for("jitter", jit_med)
    fz["jitter"] = float(z_j)
    sub["jitter"] = params.missing_feature_subscore if not fa["jitter"] else _score_feature(z_j, s_j, params=params)

    z_sh, s_sh = z_for("shimmer", shim_med)
    fz["shimmer"] = float(z_sh)
    sub["shimmer"] = (
        params.missing_feature_subscore if not fa["shimmer"] else _score_feature(z_sh, s_sh, params=params)
    )

    z_c, s_c = z_for("cpps", cpps_med)
    fz["cpps"] = float(z_c)
    sub["cpps"] = params.missing_feature_subscore if not fa["cpps"] else _score_feature(z_c, s_c, params=params)

    z_b, s_b = z_for("breath_pause", breath_reg_raw)
    fz["breath_pause"] = float(z_b)
    sub["breath_pause"] = (
        params.missing_feature_subscore if not fa["breath_pause"] else _score_feature(z_b, s_b, params=params)
    )

    z_p, s_p = z_for("phase", ph_std)
    fz["phase"] = float(z_p)
    sub["phase"] = params.missing_feature_subscore if not fa["phase"] else _score_feature(z_p, s_p, params=params)

    fz["modulation"] = float(mod_z)
    _, _, s_m = _ref_triplet("modulation")
    sub["modulation"] = (
        params.missing_feature_subscore if not fa["modulation"] else _score_feature(mod_z, s_m, params=params)
    )

    z_r, s_r = z_for("room_tone", room_incons)
    fz["room_tone"] = float(z_r)
    sub["room_tone"] = (
        params.missing_feature_subscore if not fa["room_tone"] else _score_feature(z_r, s_r, params=params)
    )

    for k in FEATURE_KEYS:
        if not fa.get(k, False):
            sub[k] = params.missing_feature_subscore

    suspicion = _aggregate(sub, weights)
    loud_red = bool(calibration.normalised and not params.refuse_on_loudness_normalised)
    conf, conf_reasons = _confidence(
        params=params,
        duration_sec=acoustic.duration_sec,
        voiced_duration_sec=voiced_dur,
        sr=sr,
        silence_ratio=acoustic.silence_ratio,
        clipping_percent=acoustic.clipping_percent,
        snr_db=acoustic.snr_db,
        feature_available=fa,
        weights=weights,
        codec_bandlimit=codec_bl,
        loudness_norm_reduces=loud_red,
        music_rhythmic_penalty=music_pen,
    )

    reasons: list[str] = list(conf_reasons)
    if not high_band_supported:
        reasons.append("sample_rate_limits_high_band_analysis")
    if not pause_stats_ok:
        reasons.append("duration_too_short_for_pause_stats")

    zn = params.zscore_note_threshold.aggressive
    zs = params.zscore_strong_threshold.aggressive

    def add_scored(key: str, msg: str) -> None:
        _, _, sg = _ref_triplet(key)
        if fa.get(key, False) and sg != 0 and abs(fz[key]) >= zn:
            reasons.append(msg)

    def add_scored_two_sided(key: str, msg_high: str, msg_low: str) -> None:
        _, _, sg = _ref_triplet(key)
        if not fa.get(key, False) or sg != 2 or abs(fz[key]) < zn:
            return
        reasons.append(msg_high if fz[key] >= 0 else msg_low)

    def add_scored_one_sided(key: str, msg: str) -> None:
        _, _, sg = _ref_triplet(key)
        if fa.get(key, False) and sg not in (0, 2) and (fz[key] * float(sg)) >= zn:
            reasons.append(msg)

    add_scored("high_band_entropy", "high_band_entropy_unusual")
    add_scored("high_band_grid", "high_band_grid_unusual")
    add_scored_two_sided("phase", "phase_residual_unusual", "phase_residual_unusually_clean")
    add_scored_two_sided("breath_pause", "pause_timing_unusually_regular", "pause_timing_unusually_irregular")
    add_scored_two_sided("room_tone", "pause_acoustics_inconsistent", "pause_acoustics_unusually_uniform")
    add_scored_one_sided("jitter", "jitter_extreme")
    add_scored_one_sided("shimmer", "shimmer_extreme")
    add_scored_one_sided("cpps", "cpps_extreme")

    if fa.get("cpps", False) and fz.get("cpps", 0.0) >= zs:
        reasons.append("cpps_unusually_clean")
    if fa.get("modulation", False) and abs(mod_z) >= zn:
        near_probe = any(abs(mod_hz - fh) <= 2.5 for fh in params.modulation_probe_hz)
        if near_probe:
            reasons.append("modulation_peak_at_codec_frame_rate")

    if pause_stats_ok and breath_r < 0.05 and acoustic.duration_sec >= 45.0:
        _, _, s_br = _ref_triplet("breath_pause")
        if s_br != 0 and abs(fz.get("breath_pause", 0.0)) >= zn:
            reasons.append("breath_candidates_absent_in_long_clip")

    for key, label in (
        ("jitter", "descriptive_jitter_extreme"),
        ("shimmer", "descriptive_shimmer_extreme"),
        ("cpps", "descriptive_cpps_extreme"),
    ):
        _, _, sg = _ref_triplet(key)
        if fa.get(key, False) and sg == 0 and abs(fz[key]) >= zs:
            reasons.append(label)

    seen: set[str] = set()
    reasons_u: list[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            reasons_u.append(reason)

    return SyntheticSpeechMetrics(
        available=True,
        suspicion_score=float(np.clip(suspicion, 0.0, 1.0)),
        confidence=conf,
        reasons=reasons_u,
        subscores=sub,
        feature_available=fa,
        feature_zscores=fz,
        analyzed_frame_count=n_frames,
        voiced_frame_count=int(np.sum(voiced)),
        voiced_duration_sec=voiced_dur,
        spectral_entropy_4_6khz=se46,
        spectral_entropy_6_7p6khz=se67,
        high_band_grid_score=grid_score,
        high_band_supported=high_band_supported,
        jitter_local_median=jit_med,
        jitter_local_p10=jit_p10,
        jitter_local_p90=jit_p90,
        jitter_method=j_method,
        shimmer_local_median_db=shim_med,
        shimmer_local_p10_db=shim_p10,
        shimmer_local_p90_db=shim_p90,
        cpps_median_db=cpps_med,
        cpps_iqr_db=cpps_iqr,
        pause_rate_per_min=ppm,
        pause_duration_cv=pause_cv,
        breath_candidate_rate_per_min=breath_r,
        pause_stats_available=pause_stats_ok,
        phase_residual_std=ph_std,
        modulation_peak_hz=mod_hz,
        modulation_peak_zscore=mod_z,
        room_tone_consistency=room_cons,
        digital_flat_silence_ratio=dflat,
    )


def raw_feature_values(m: SyntheticSpeechMetrics) -> dict[str, float]:
    e46 = m.spectral_entropy_4_6khz
    e67 = m.spectral_entropy_6_7p6khz
    return {
        "high_band_entropy": (0.5 * (e46 + e67)) if m.high_band_supported else e46,
        "high_band_grid": m.high_band_grid_score,
        "jitter": m.jitter_local_median,
        "shimmer": m.shimmer_local_median_db,
        "cpps": m.cpps_median_db,
        "breath_pause": 1.0 / (m.pause_duration_cv + 0.05),
        "phase": m.phase_residual_std,
        "modulation": m.modulation_peak_zscore,
        "room_tone": 1.0 - m.room_tone_consistency,
    }


def relaxed_params(base: SyntheticSpeechParams, *, bypass_refusal: bool, force_pause_stats: bool) -> SyntheticSpeechParams:
    overrides: dict[str, Any] = {}
    if bypass_refusal:
        overrides.update(
            min_duration_sec=MinGE(0.0, 0.0),
            min_voiced_duration_sec=MinGE(0.0, 0.0),
            min_voiced_frames=MinGE(0.0, 0.0),
            min_sample_rate_hz=MinGE(0.0, 0.0),
            max_clipping_percent=MaxLE(100.0, 100.0),
            max_silence_ratio=MaxLE(1.0, 1.0),
            refuse_on_loudness_normalised=False,
            refuse_on_non_speech=False,
        )
    if force_pause_stats:
        overrides["pause_stats_min_duration_sec"] = MinGE(0.0, 0.0)
    return replace(base, **overrides) if overrides else base


def infer_label(rel_path: str) -> str | None:
    parts = {p.lower() for p in Path(rel_path).parts}
    if parts & _FAKE_LABELS:
        return "df"
    if parts & _REAL_LABELS:
        return "real"
    return None


def find_audio_files(base: str) -> list[str]:
    found: list[str] = []
    for root, _dirs, files in os.walk(base):
        for name in sorted(files):
            if name.lower().endswith(AUDIO_EXTS):
                found.append(os.path.join(root, name))
    return found


def process_path(path: str, params: SyntheticSpeechParams) -> dict[str, Any]:
    loaded = load_audio_dual(path, metrics_sr=16_000, synthetic_sr=48_000)
    if loaded.synthetic_audio is not None and loaded.synthetic_sr is not None:
        audio = loaded.synthetic_audio
        sr = loaded.synthetic_sr
    else:
        audio = loaded.metrics_audio
        sr = loaded.metrics_sr
    analysis = AnalysisParams()
    acoustic = compute_acoustic_metrics(audio, sr, analysis)
    calibration = calibration_from_buffer(
        audio,
        sr,
        source_sr=loaded.source_sr,
        source_channels=loaded.source_channels,
    )
    metrics = compute_synthetic_speech_metrics(
        audio,
        sr,
        params=params,
        acoustic=acoustic,
        calibration=calibration,
    )
    if not metrics.available:
        return {
            "available": False,
            "refused_reason": metrics.refused_reason,
            "suspicion_score": metrics.suspicion_score,
        }
    return {
        "available": True,
        "suspicion_score": metrics.suspicion_score,
        "confidence": metrics.confidence,
        "raw": raw_feature_values(metrics),
        "subscores": dict(metrics.subscores),
        "feature_zscores": dict(metrics.feature_zscores),
    }


def worker(task: tuple[int, str, str, SyntheticSpeechParams]) -> tuple[int, dict[str, Any] | None, str | None]:
    idx, full_path, rel_path, params = task
    try:
        row = process_path(full_path, params)
        row["path"] = rel_path
        row["label"] = infer_label(rel_path)
        return idx, row, None
    except Exception:
        return idx, None, traceback.format_exc()


def iter_progress(futures, *, total: int, disable: bool):
    if tqdm is None or disable:
        done = 0
        for fut in as_completed(futures):
            done += 1
            if not disable and (done == total or done % 100 == 0):
                print(f"processed {done}/{total}", file=sys.stderr)
            yield fut
        return
    yield from tqdm(as_completed(futures), total=total, unit="file")


def run_parallel(
    tasks: list[tuple[int, str, str, SyntheticSpeechParams]],
    *,
    workers: int,
    executor_kind: str,
    progress: bool,
) -> list[dict[str, Any]]:
    if workers <= 1:
        rows_by_index: dict[int, dict[str, Any]] = {}
        iterator = tasks
        if tqdm is not None and progress:
            iterator = tqdm(tasks, total=len(tasks), unit="file")
        for task in iterator:
            idx, row, err = worker(task)
            if err:
                print(err, file=sys.stderr)
                continue
            if row is not None:
                rows_by_index[idx] = row
        return [rows_by_index[i] for i in sorted(rows_by_index)]

    executor_cls = ProcessPoolExecutor if executor_kind == "process" else ThreadPoolExecutor
    rows_by_index: dict[int, dict[str, Any]] = {}
    with executor_cls(max_workers=workers) as ex:
        futures = [ex.submit(worker, task) for task in tasks]
        for fut in iter_progress(futures, total=len(futures), disable=not progress):
            idx, row, err = fut.result()
            if err:
                print(err, file=sys.stderr)
                continue
            if row is not None:
                rows_by_index[idx] = row
    return [rows_by_index[i] for i in sorted(rows_by_index)]


def print_summary(results: list[dict[str, Any]]) -> None:
    def all_raw(label: str) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {k: [] for k in FEATURE_KEYS}
        for row in results:
            if row.get("label") != label or not row.get("available"):
                continue
            for key, value in row["raw"].items():
                out[key].append(float(value))
        return out

    real = all_raw("real")
    fake = all_raw("df")
    print("\n=== feature stats (real vs fake) ===")
    for key in FEATURE_KEYS:
        r = np.asarray(real[key])
        f = np.asarray(fake[key])
        if len(r) == 0 or len(f) == 0:
            print(f"{key:20s} -- insufficient")
            continue
        print(
            f"{key:20s} real n={len(r):3d} mean={np.mean(r):+.4f} std={np.std(r):.4f} "
            f"med={np.median(r):+.4f} | fake n={len(f):3d} mean={np.mean(f):+.4f} "
            f"std={np.std(f):.4f} med={np.median(f):+.4f} | "
            f"delta_in_real_sd={(np.median(f) - np.mean(r)) / (np.std(r) + 1e-9):+.2f}"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="Input folder searched recursively.")
    ap.add_argument("--out", required=True, help="Output JSON path.")
    ap.add_argument("--max-files", type=int, default=0, help="Cap processed files after shuffle; 0 = no cap.")
    ap.add_argument("--seed", type=int, default=0, help="Shuffle seed.")
    ap.add_argument(
        "--bypass-refusal",
        action="store_true",
        help=(
            "Neutralise production input-refusal gates and force pause stats, matching "
            "calibrate_synthetic_path_robust.py --bypass-refusal."
        ),
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="Parallel workers. Default: all visible CPU cores.",
    )
    ap.add_argument(
        "--executor",
        choices=("process", "thread"),
        default="process",
        help="Parallel executor. Use process for CPU-heavy batches; thread can help mostly-I/O batches.",
    )
    ap.add_argument("--no-progress", action="store_true", help="Disable tqdm/progress output.")
    ap.add_argument("--no-summary", action="store_true", help="Skip real-vs-df feature summary.")
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args()
    base = os.path.abspath(args.base)
    if not os.path.isdir(base):
        print(f"--base is not a directory: {base}", file=sys.stderr)
        raise SystemExit(2)

    bypass_refusal = bool(args.bypass_refusal)
    params = relaxed_params(
        SyntheticSpeechParams(),
        bypass_refusal=bypass_refusal,
        force_pause_stats=bypass_refusal,
    )
    print(
        f"input gates: bypass_refusal={bypass_refusal} force_pause_stats={bypass_refusal}",
        file=sys.stderr,
    )

    random.seed(args.seed)
    files = find_audio_files(base)
    random.shuffle(files)
    if args.max_files > 0:
        files = files[: args.max_files]
    print(f"discovered {len(files)} audio file(s) under {base}", file=sys.stderr)

    tasks: list[tuple[int, str, str, SyntheticSpeechParams]] = []
    for idx, full in enumerate(files):
        rel = Path(os.path.relpath(full, base)).as_posix()
        tasks.append((idx, full, rel, params))

    results = run_parallel(
        tasks,
        workers=max(1, int(args.workers)),
        executor_kind=args.executor,
        progress=not args.no_progress,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)

    print(f"wrote {len(results)} record(s) to {out_path}", file=sys.stderr)
    if not args.no_summary:
        print_summary(results)


if __name__ == "__main__":
    main()
