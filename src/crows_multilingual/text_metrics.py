"""Database-free NFC/FST transcript alignment and local semantic similarity.

The text cleanup and WER/CER definitions follow the source project's std_v3
backfill. Semantic similarity follows its MiniLM cosine calculation with the
launch scorer's ``(cosine + 1) / 2`` mapping to [0, 1].
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import re
import sqlite3
import string
import unicodedata
from pathlib import Path
from typing import Any, Callable


SEMANTIC_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
SEMANTIC_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SEMANTIC_EMBEDDING_DIM = 384
NORMALIZATION_VERSION = "std-v3-nfc-en-wfst-v1"
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WHITESPACE_RE = re.compile(r"\s+")
_DASH_LIKE_RE = re.compile(r"[-\u2010-\u2015/\u2044]")
_UNICODE_PUNCT_TABLE = str.maketrans(
    {
        "\u2019": "'",
        "\u2018": "'",
        "\u02bc": "'",
        "\u2032": "'",
        "\u00b4": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2033": '"',
        "\u2026": " ",
    }
)


def _post_clean(text: str) -> str:
    """Apply the exact std_v3 cleanup after the normalization backend."""
    out = text.lower().translate(_UNICODE_PUNCT_TABLE)
    out = _DASH_LIKE_RE.sub(" ", out).translate(_PUNCT_TABLE)
    return _WHITESPACE_RE.sub(" ", out).strip()


def compute_wer_cer(reference: str, hypothesis: str) -> tuple[float | None, float | None]:
    """Return conventional edit rates; an empty reference is undefined.

    Inputs must already be normalized. Insertions can make rates exceed one.
    CER includes the single spaces between words, as in ``jiwer.cer``.
    """
    if not reference:
        return None, None
    try:
        import jiwer
    except ImportError as exc:
        raise RuntimeError("WER/CER require jiwer; install this package's dependencies.") from exc
    return float(jiwer.wer(reference, hypothesis)), float(jiwer.cer(reference, hypothesis))


class TextMetrics:
    """Compute English alignment diagnostics without any database dependency.

    ``fst`` is the default and requires NeMo text processing with pynini. It
    never silently changes normalization rules when a dependency is missing.
    ``whisper`` and ``basic`` are explicit alternatives with distinct output
    labels, useful when FST installation is unavailable.

    Model weights, compiled grammars, and NFC text embeddings are cached below
    ``cache_dir``. Libraries/models are loaded only when they are used. The
    first semantic calculation can download public model weights; later calls
    reuse the cache. Set ``semantic_local_only=True`` for offline inference.
    """

    def __init__(
        self,
        cache_dir: Path,
        device: str = "cpu",
        *,
        normalize_backend: str = "fst",
        semantic_model_id: str = SEMANTIC_MODEL_ID,
        semantic_model_revision: str = SEMANTIC_MODEL_REVISION,
        semantic_local_only: bool = False,
    ) -> None:
        if normalize_backend not in {"fst", "whisper", "basic"}:
            raise ValueError("normalize_backend must be 'fst', 'whisper', or 'basic'")
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.device = device
        self.normalizer_backend = normalize_backend
        self.semantic_model_id = semantic_model_id
        self.semantic_model_revision = semantic_model_revision
        self.semantic_local_only = semantic_local_only
        self._normalize_fn: Callable[[str], str] | None = None
        self._sentence_model: Any = None
        self._norm_cache: dict[str, str] = {}
        self._embedding_db_path = self.cache_dir / "text_embeddings.sqlite3"

    @property
    def cache_identity(self) -> str:
        """Stable identity for pipeline cache invalidation, including grammars."""
        versions = {}
        for package in ("nemo_text_processing", "pynini", "jiwer", "sentence-transformers", "torch"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "unavailable"
        return json.dumps(
            {
                "normalization_version": NORMALIZATION_VERSION,
                "normalization_backend": self.normalizer_backend,
                "semantic_model_id": self.semantic_model_id,
                "semantic_model_revision": self.semantic_model_revision,
                "semantic_scale": "(cosine+1)/2",
                "dependency_versions": versions,
            },
            sort_keys=True,
        )

    @property
    def _semantic_cache_model_id(self) -> str:
        versions = json.loads(self.cache_identity)["dependency_versions"]
        return (
            f"{self.semantic_model_id}@{self.semantic_model_revision}"
            f"|nfc-normalized-384-v1|sentence-transformers={versions['sentence-transformers']}"
            f"|torch={versions['torch']}"
        )

    def load(self) -> TextMetrics:
        """Compile/load the selected normalizer and semantic model for prefetch."""
        self._resolve_normalizer()
        self._resolve_sentence_model()
        return self

    def _resolve_normalizer(self) -> Callable[[str], str]:
        if self._normalize_fn is not None:
            return self._normalize_fn
        if self.normalizer_backend == "fst":
            try:
                from nemo_text_processing.text_normalization.normalize import Normalizer
            except ImportError as exc:
                raise RuntimeError(
                    "NFC/FST normalization requires nemo_text_processing and pynini. "
                    "Install the FST dependencies, or explicitly select the documented "
                    "'whisper' or 'basic' alternative."
                ) from exc
            grammar_key = hashlib.sha256(self.cache_identity.encode("utf-8")).hexdigest()[:16]
            grammar_cache = self.cache_dir / "fst" / "en" / grammar_key
            grammar_cache.mkdir(parents=True, exist_ok=True)
            normalizer = Normalizer(input_case="cased", lang="en", cache_dir=str(grammar_cache))

            def normalize(text: str) -> str:
                try:
                    return normalizer.normalize(text, verbose=False, punct_post_process=True)
                except TypeError as exc:
                    # Match the source's support for older NeMo releases while
                    # avoiding masking unrelated errors inside normalization.
                    if "punct_post_process" not in str(exc):
                        raise
                    return normalizer.normalize(text, verbose=False)

            self._normalize_fn = normalize
        elif self.normalizer_backend == "whisper":
            try:
                from whisper_normalizer.english import EnglishTextNormalizer
            except ImportError as exc:
                raise RuntimeError(
                    "The explicit 'whisper' backend requires whisper-normalizer."
                ) from exc
            self._normalize_fn = EnglishTextNormalizer()
        else:
            self._normalize_fn = lambda text: text
        return self._normalize_fn

    def normalize(self, text: str) -> str:
        """NFC -> selected backend -> std_v3 punctuation/space cleanup."""
        if not isinstance(text, str):
            raise TypeError("Transcript text must be a string")
        if text not in self._norm_cache:
            if not text.strip():
                self._norm_cache[text] = ""
            else:
                normalizer = self._resolve_normalizer()
                self._norm_cache[text] = _post_clean(normalizer(unicodedata.normalize("NFC", text)))
        return self._norm_cache[text]

    def _resolve_sentence_model(self) -> Any:
        if self._sentence_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Semantic similarity requires sentence-transformers and torch."
                ) from exc
            model_kwargs = {
                "cache_folder": str(self.cache_dir / "sentence_transformers"),
                "device": self.device,
                "revision": self.semantic_model_revision,
            }
            try:
                self._sentence_model = SentenceTransformer(
                    self.semantic_model_id, local_files_only=True, **model_kwargs
                )
            except OSError:
                if self.semantic_local_only:
                    raise
                self._sentence_model = SentenceTransformer(
                    self.semantic_model_id, local_files_only=False, **model_kwargs
                )
        return self._sentence_model

    def _open_embedding_cache(self) -> sqlite3.Connection:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._embedding_db_path, timeout=60)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """CREATE TABLE IF NOT EXISTS text_embeddings (
                model_id TEXT NOT NULL,
                text_sha256 TEXT NOT NULL,
                text_nfc TEXT NOT NULL,
                embedding_dim INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (model_id, text_sha256)
            )"""
        )
        return conn

    def _semantic_embeddings(self, texts: list[str]) -> list[Any]:
        import numpy as np

        hashes = {text: hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts}
        embeddings: dict[str, Any] = {}
        conn = self._open_embedding_cache()
        try:
            for text, digest in hashes.items():
                row = conn.execute(
                    "SELECT text_nfc, embedding_dim, embedding FROM text_embeddings "
                    "WHERE model_id=? AND text_sha256=?",
                    (self._semantic_cache_model_id, digest),
                ).fetchone()
                if row is None or row[0] != text or row[1] != SEMANTIC_EMBEDDING_DIM:
                    continue
                try:
                    vector = np.frombuffer(row[2], dtype=np.float32).copy()
                except (ValueError, TypeError):
                    continue
                if (
                    vector.shape == (SEMANTIC_EMBEDDING_DIM,)
                    and np.isfinite(vector).all()
                    and np.linalg.norm(vector) > 0
                ):
                    embeddings[text] = vector / np.linalg.norm(vector)

            missing = [text for text in hashes if text not in embeddings]
            if missing:
                model = self._resolve_sentence_model()
                vectors = np.asarray(
                    model.encode(
                        missing,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ),
                    dtype=np.float32,
                )
                expected_shape = (len(missing), SEMANTIC_EMBEDDING_DIM)
                if vectors.shape != expected_shape or not np.isfinite(vectors).all():
                    raise ValueError(
                        f"Expected finite {expected_shape} MiniLM embeddings, got {vectors.shape}"
                    )
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                if (norms == 0).any():
                    raise ValueError("The semantic model returned a zero-length embedding")
                vectors = vectors / norms
                for text, vector in zip(missing, vectors):
                    embeddings[text] = vector
                    conn.execute(
                        "INSERT OR REPLACE INTO text_embeddings "
                        "(model_id, text_sha256, text_nfc, embedding_dim, embedding) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            self._semantic_cache_model_id,
                            hashes[text],
                            text,
                            SEMANTIC_EMBEDDING_DIM,
                            sqlite3.Binary(vector.astype(np.float32).tobytes()),
                        ),
                    )
            conn.commit()
        finally:
            conn.close()
        return [embeddings[text] for text in texts]

    def compare(self, reference_english: str, hypothesis_english: str) -> dict[str, Any]:
        """Return raw WER/CER, bounded versions, and semantic similarity.

        ``wer`` and ``cer`` retain the conventional unbounded edit rates.
        ``wer_bounded`` and ``cer_bounded`` cap them at one, matching the
        collection-time scorer. ``semantic_similarity`` maps cosine to [0, 1]
        and ``semantic_cosine`` preserves the original cosine. An empty
        normalized reference gives undefined edit rates (``None``); an empty
        NFC reference also gives undefined semantic similarity.

        FST applies to WER/CER. MiniLM sees NFC text with surrounding whitespace
        removed, following std_v3; it retains semantic punctuation and numbers.
        """
        reference = self.normalize(reference_english)
        hypothesis = self.normalize(hypothesis_english)
        wer, cer = compute_wer_cer(reference, hypothesis)
        semantic_reference = unicodedata.normalize("NFC", reference_english).strip()
        semantic_hypothesis = unicodedata.normalize("NFC", hypothesis_english).strip()
        cosine = None
        if semantic_reference:
            import numpy as np

            ref_vector, hyp_vector = self._semantic_embeddings([semantic_reference, semantic_hypothesis])
            cosine = float(np.dot(ref_vector, hyp_vector))
            if not math.isfinite(cosine):
                raise ValueError("Semantic cosine is not finite")
            cosine = max(-1.0, min(1.0, cosine))
        return {
            "wer": wer,
            "cer": cer,
            "wer_bounded": None if wer is None else min(1.0, wer),
            "cer_bounded": None if cer is None else min(1.0, cer),
            "semantic_similarity": None if cosine is None else (cosine + 1.0) / 2.0,
            "semantic_cosine": cosine,
            "normalized_reference_english": reference,
            "normalized_hypothesis_english": hypothesis,
            "normalization_backend": self.normalizer_backend,
            "normalization_language": "en",
            "normalization_version": NORMALIZATION_VERSION,
            "semantic_text_normalization": "NFC and surrounding whitespace only",
            "semantic_model_id": self.semantic_model_id,
            "semantic_model_revision": self.semantic_model_revision,
        }
