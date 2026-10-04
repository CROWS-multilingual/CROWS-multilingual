"""ECAPA speaker embeddings from audio, without database dependencies."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


SPEAKER_MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
SPEAKER_MODEL_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"


def load_speechbrain_classifier(
    model_id: str, revision: str, cache_dir: Path, device: str
):
    """Resolve pinned weights once, then point every YAML weight path locally."""
    from filelock import FileLock
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from speechbrain.inference.classifiers import EncoderClassifier

    cache_dir = Path(cache_dir).expanduser().resolve()
    download_args = {
        "repo_id": model_id,
        "revision": revision,
        "cache_dir": str(cache_dir / "huggingface"),
        "allow_patterns": ["*.ckpt", "*.yaml", "*.txt", "*.py", "config.json"],
    }
    try:
        snapshot = snapshot_download(**download_args, local_files_only=True)
        required = ["hyperparams.yaml", "embedding_model.ckpt", "classifier.ckpt", "label_encoder.txt"]
        if model_id == SPEAKER_MODEL_ID:
            required.append("mean_var_norm_emb.ckpt")
        if not all((Path(snapshot) / name).is_file() for name in required):
            snapshot = snapshot_download(**download_args)
    except LocalEntryNotFoundError:
        snapshot = snapshot_download(**download_args)
    savedir = cache_dir / "speechbrain" / model_id.replace("/", "_") / revision
    savedir.mkdir(parents=True, exist_ok=True)
    # Hugging Face locks blob downloads, but SpeechBrain's local link creation
    # unlinks/recreates files and also needs synchronization across processes.
    with FileLock(str(savedir / ".load.lock")):
        classifier = EncoderClassifier.from_hparams(
            source=snapshot,
            savedir=str(savedir),
            overrides={"pretrained_path": snapshot},
            run_opts={"device": device},
        )
        # Validate the pinned checkpoint's label table against its classifier head.
        classifier.hparams.label_encoder.expect_len(classifier.hparams.out_n_neurons)
    return classifier


def cosine_similarity(first: Sequence[float], second: Sequence[float]) -> float:
    """Return cosine similarity in [-1, 1]; reject invalid/zero embeddings."""
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("Embeddings must be nonempty vectors with the same dimensions.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Embeddings must contain finite values.")
    # Normalize separately to avoid overflow of the product of the norms.
    a_scale, b_scale = float(np.max(np.abs(a))), float(np.max(np.abs(b)))
    if a_scale == 0 or b_scale == 0:
        raise ValueError("Cosine similarity is undefined for a zero embedding.")
    a, b = a / a_scale, b / b_scale
    result = float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b)))
    return float(np.clip(result, -1.0, 1.0))


def cosine_distance(first: Sequence[float], second: Sequence[float]) -> float:
    """Return 1 - cosine similarity, in [0, 2]."""
    return 1.0 - cosine_similarity(first, second)


class SpeakerEmbedder:
    """Lazy 192-dimensional VoxCeleb ECAPA speaker encoder.

    Weight caching is local to ``cache_dir``. The pipeline separately caches
    embeddings by audio content/model identity; this class always embeds the
    supplied audio when called.
    """

    model_id = SPEAKER_MODEL_ID
    model_revision = SPEAKER_MODEL_REVISION
    embedding_dim = 192

    def __init__(self, cache_dir: Path, device: str = "cpu"):
        self.cache_dir = Path(cache_dir)
        self.device = str(device)
        self.model = None

    @property
    def cache_identity(self) -> str:
        return f"{self.model_id}@{self.model_revision}:torchaudio-mono16k:first30s:peak-normalized:encode_batch-lengths:raw192:v2"

    def load(self) -> None:
        if self.model is None:
            self.model = load_speechbrain_classifier(
                self.model_id, self.model_revision, self.cache_dir, self.device
            )

    def embed(self, audio_filepath: str | Path) -> list[float]:
        import torch

        import torchaudio
        import soundfile as sf

        # Always decode the original recording, independently of Whisper conversion.
        path = Path(audio_filepath).expanduser().resolve(strict=True)
        try:
            waveform, sample_rate = torchaudio.load(str(path))
        except (RuntimeError, sf.LibsndfileError):
            # WebM may lack a Torchaudio backend on macOS. Decode the original
            # at its native rate/channels; keep all preprocessing below identical.
            from .audio import _decode

            decoded, sample_rate, _ = _decode(path)
            waveform = torch.from_numpy(decoded.T.copy())
        if waveform.numel() == 0 or not torch.isfinite(waveform).all():
            raise ValueError("Speaker encoder requires nonempty, finite audio.")
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(sample_rate, 16000)(waveform)
        waveform = waveform[:, :30 * 16000]
        waveform = waveform / (waveform.abs().max() + 1e-8)
        self.load()
        audio = waveform.squeeze(0).unsqueeze(0).to(self.device)
        # A single recording is a batch of one with relative length 1.0.
        wav_lens = torch.ones(1, device=self.device)
        with torch.inference_mode():
            embedding = self.model.encode_batch(audio, wav_lens).reshape(-1).detach().cpu().numpy()
        if embedding.size != self.embedding_dim or not np.all(np.isfinite(embedding)):
            raise ValueError("ECAPA returned an invalid speaker embedding.")
        return embedding.astype(np.float32).tolist()
