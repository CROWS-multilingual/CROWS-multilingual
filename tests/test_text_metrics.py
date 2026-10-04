"""Alignment behavior tests, including real NeMo grammar cases when installed."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from crows_multilingual.text_metrics import TextMetrics, compute_wer_cer


class FakeSentenceModel:
    """Model substitute: tests metric definitions and cache, without downloads."""

    def __init__(self, vectors: dict[str, tuple[float, ...]] | None = None) -> None:
        self.vectors = vectors or {}
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], **kwargs):
        self.calls.append(list(texts))
        result = np.zeros((len(texts), 384), dtype=np.float32)
        for i, text in enumerate(texts):
            vector = self.vectors.get(text, (1.0, 0.0))
            result[i, : len(vector)] = vector
        return result


class TextMetricsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cache = Path(self.temp.name)
        self.metrics = TextMetrics(self.cache, normalize_backend="basic")
        self.model = FakeSentenceModel()
        self.metrics._sentence_model = self.model

    def test_nfc_quotes_dashes_and_whitespace(self) -> None:
        reference = "  CAFE\u0301: don’t take twenty-five / apples…  "
        hypothesis = "café dont take twenty five apples"
        result = self.metrics.compare(reference, hypothesis)
        self.assertEqual(result["normalized_reference_english"], hypothesis)
        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["cer"], 0.0)
        self.assertEqual(result["normalization_backend"], "basic")
        # Semantic inputs are passed through exactly, including Unicode and whitespace.
        self.assertEqual(self.model.calls[0], [reference, hypothesis])
        self.assertEqual(result["semantic_text_normalization"], "none")
        self.assertNotIn("semantic_similarity", result)
        self.assertNotIn("semantic_cosine", result)

    def test_semantic_cache_distinguishes_unicode_and_whitespace(self) -> None:
        raw = "  CAFE\u0301  "
        composed = "CAFÉ"
        self.metrics.compare(raw, composed)
        self.assertEqual(self.model.calls[0], [raw, composed])
        self.metrics.compare(raw, composed)
        self.assertEqual(len(self.model.calls), 1)
        identity = json.loads(self.metrics.cache_identity)
        self.assertEqual(identity["semantic_text_normalization"], "none:raw-text-v2")

    def test_wer_cer_preserve_insertions_and_bounded_outputs(self) -> None:
        result = self.metrics.compare("a", "a b c d")
        self.assertEqual(result["wer"], 3.0)
        self.assertEqual(result["cer"], 6.0)
        self.assertEqual(result["wer_bounded"], 1.0)
        self.assertEqual(result["cer_bounded"], 1.0)

    def test_cer_counts_word_spaces(self) -> None:
        wer, cer = compute_wer_cer("ab cd", "ab xd")
        self.assertEqual(wer, 0.5)
        self.assertEqual(cer, 0.2)

    def test_empty_reference_is_undefined_without_loading_models(self) -> None:
        result = self.metrics.compare(" \n", "spoken words")
        for key in ("wer", "cer", "wer_bounded", "cer_bounded", "semantic_score"):
            self.assertIsNone(result[key])
        self.assertEqual(self.model.calls, [])

    def test_empty_hypothesis_has_full_deletion_rate(self) -> None:
        result = self.metrics.compare("one two", "")
        self.assertEqual(result["wer"], 1.0)
        self.assertEqual(result["cer"], 1.0)
        self.assertIn("", self.model.calls[0])

    def test_semantic_cosine_maps_full_range(self) -> None:
        for target, raw_cosine, bounded in [((1.0, 0.0), 1.0, 1.0), ((0.0, 1.0), 0.0, 0.5), ((-1.0, 0.0), -1.0, 0.0)]:
            with self.subTest(cosine=raw_cosine), tempfile.TemporaryDirectory() as temp:
                metrics = TextMetrics(Path(temp), normalize_backend="basic")
                metrics._sentence_model = FakeSentenceModel({"alpha": (1.0, 0.0), "beta": target})
                result = metrics.compare("alpha", "beta")
                self.assertAlmostEqual(result["semantic_score"], bounded)
                self.assertGreaterEqual(result["semantic_score"], 0)
                self.assertLessEqual(result["semantic_score"], 1)

    def test_semantic_cache_persists_between_instances_and_deduplicates(self) -> None:
        first = self.metrics.compare("same text", "same text")
        self.assertEqual(self.model.calls, [["same text"]])
        second_metrics = TextMetrics(self.cache, normalize_backend="basic")
        second_metrics._resolve_sentence_model = lambda: self.fail("Cached text loaded the model")
        second = second_metrics.compare("same text", "same text")
        self.assertEqual(first, second)
        with sqlite3.connect(self.cache / "text_embeddings.sqlite3") as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM text_embeddings").fetchone()[0], 1)

    def test_cache_revision_change_recomputes_embeddings(self) -> None:
        self.metrics.compare("one", "two")
        changed = TextMetrics(self.cache, normalize_backend="basic", semantic_model_revision="new-revision")
        changed._sentence_model = FakeSentenceModel()
        changed.compare("one", "two")
        self.assertEqual(changed._sentence_model.calls, [["one", "two"]])
        self.assertNotEqual(self.metrics.cache_identity, changed.cache_identity)

    def test_corrupt_embedding_cache_is_recomputed(self) -> None:
        self.metrics.compare("one", "two")
        with sqlite3.connect(self.cache / "text_embeddings.sqlite3") as conn:
            conn.execute("UPDATE text_embeddings SET embedding=? WHERE text_nfc='one'", (b"broken",))
        self.metrics.compare("one", "two")
        self.assertEqual(self.model.calls[-1], ["one"])

    def test_invalid_model_output_fails(self) -> None:
        class InvalidModel:
            def encode(self, texts, **kwargs):
                return np.zeros((len(texts), 384), dtype=np.float32)

        self.metrics._sentence_model = InvalidModel()
        with self.assertRaisesRegex(ValueError, "zero-length"):
            self.metrics.compare("alpha", "beta")

    def test_cache_identity_includes_rules_and_dependency_versions(self) -> None:
        identity = json.loads(self.metrics.cache_identity)
        self.assertIn("normalization_version", identity)
        self.assertIn("pynini", identity["dependency_versions"])
        self.assertEqual(identity["semantic_scale"], "(cosine+1)/2")

    def test_load_initializes_backends_once(self) -> None:
        self.assertIsNone(self.metrics._normalize_fn)
        self.assertIs(self.metrics.load(), self.metrics)
        normalizer = self.metrics._normalize_fn
        self.metrics.load()
        self.assertIs(self.metrics._normalize_fn, normalizer)
        self.assertIs(self.metrics._sentence_model, self.model)

    def test_semantic_loader_uses_local_cache_before_network(self) -> None:
        self.metrics._sentence_model = None
        constructor = Mock(return_value=self.model)
        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = constructor
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            self.assertIs(self.metrics._resolve_sentence_model(), self.model)
        self.assertEqual(constructor.call_count, 1)
        self.assertTrue(constructor.call_args.kwargs["local_files_only"])

    def test_semantic_loader_downloads_only_if_local_cache_is_missing(self) -> None:
        self.metrics._sentence_model = None
        constructor = Mock(side_effect=[OSError("missing local weights"), self.model])
        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = constructor
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            self.assertIs(self.metrics._resolve_sentence_model(), self.model)
        self.assertEqual(constructor.call_count, 2)
        self.assertTrue(constructor.call_args_list[0].kwargs["local_files_only"])
        self.assertFalse(constructor.call_args_list[1].kwargs["local_files_only"])
        self.assertEqual(
            constructor.call_args_list[0].kwargs["revision"],
            constructor.call_args_list[1].kwargs["revision"],
        )

    def test_semantic_loader_propagates_missing_offline_weights(self) -> None:
        metrics = TextMetrics(self.cache, normalize_backend="basic", semantic_local_only=True)
        constructor = Mock(side_effect=OSError("missing local weights"))
        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = constructor
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            with self.assertRaisesRegex(OSError, "missing local weights"):
                metrics._resolve_sentence_model()
        self.assertEqual(constructor.call_count, 1)

    def test_semantic_loader_does_not_retry_other_model_errors(self) -> None:
        self.metrics._sentence_model = None
        constructor = Mock(side_effect=ValueError("invalid model configuration"))
        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = constructor
        with patch.dict(sys.modules, {"sentence_transformers": module}):
            with self.assertRaisesRegex(ValueError, "invalid model configuration"):
                self.metrics._resolve_sentence_model()
        self.assertEqual(constructor.call_count, 1)

    def test_invalid_inputs_and_backend_fail_clearly(self) -> None:
        with self.assertRaisesRegex(TypeError, "string"):
            self.metrics.compare(None, "text")
        with self.assertRaisesRegex(ValueError, "normalize_backend"):
            TextMetrics(self.cache, normalize_backend="unknown")


@unittest.skipUnless(
    importlib.util.find_spec("nemo_text_processing") and importlib.util.find_spec("pynini"),
    "NeMo/pynini not installed; real FST integration requires the package's FST dependencies",
)
class FSTNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.metrics = TextMetrics(Path(cls.temp.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_number_currency_percentage_and_decimal_equivalence(self) -> None:
        pairs = [
            ("I have 12 apples.", "I have twelve apples."),
            ("I paid $12.50.", "I paid twelve dollars fifty cents."),
            ("10%", "ten percent"),
            ("3.5 hours", "three point five hours"),
            ("twenty-five apples", "twenty five apples"),
        ]
        for written, spoken in pairs:
            with self.subTest(written=written):
                self.assertEqual(self.metrics.normalize(written), self.metrics.normalize(spoken))
                self.assertEqual(compute_wer_cer(self.metrics.normalize(written), self.metrics.normalize(spoken)), (0.0, 0.0))

    def test_fst_unicode_composition_and_smart_quotes(self) -> None:
        self.assertEqual(self.metrics.normalize("CAFE\u0301"), self.metrics.normalize("CAFÉ"))
        self.assertEqual(self.metrics.normalize("I don’t know."), self.metrics.normalize("I don't know."))


if __name__ == "__main__":
    unittest.main()
