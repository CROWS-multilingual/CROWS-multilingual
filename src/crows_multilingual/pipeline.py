from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Callable

from .audio import audio_metadata, file_sha256
from .cache import ArtifactCache, cache_key
from .config import Config
from .providers import GoogleTranslator, ProviderUnavailable, WhisperTranscriber

logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    def __init__(self, result: dict):
        self.result = result
        super().__init__("Audio analysis is incomplete; inspect result['errors'] and result['stages']")


class CrowsProcessor:
    """Reuse one instance across utterances to reuse loaded neural models."""

    def __init__(self, config: Config | None = None):
        from .embeddings import SpeakerEmbedder
        from .lid import LIDEnsemble
        from .synthetic import SyntheticRiskScorer
        from .text_metrics import TextMetrics

        self.config = config or Config()
        self.cache = ArtifactCache(self.config.cache_dir)
        models = self.config.cache_dir / "models"
        self.speaker_embedder = SpeakerEmbedder(models, device=self.config.device)
        self.lid_ensemble = LIDEnsemble(models, device=self.config.device,
                                      whisper_model=self.config.lid_whisper_model)
        self.synthetic_scorer = SyntheticRiskScorer()
        self.transcriber = WhisperTranscriber(self.config)
        self.translator = GoogleTranslator(timeout=self.config.api_timeout_seconds)
        self.text_metrics = TextMetrics(models, device=self.config.device,
                                        normalize_backend=self.config.normalizer_backend)

    def analyze(self, utterance_audio_filepath: str | Path, seed_audio_filepath: str | Path,
                target_language: str, reference_target_language_prompt: str,
                profile_id: str) -> dict[str, Any]:
        from .embeddings import cosine_similarity
        from .lid import normalize_language_code

        if not isinstance(reference_target_language_prompt, str) or not reference_target_language_prompt.strip():
            raise ValueError("reference_target_language_prompt must be a nonempty string")
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ValueError("profile_id must be a nonempty string")
        language = normalize_language_code(target_language)
        import pycountry

        if not isinstance(target_language, str) or not target_language.strip():
            raise ValueError("target_language must be a language name or ISO language code")
        # Do not let arbitrary hyphenated words turn into an unrelated valid ISO3 code.
        if ("-" in target_language or "_" in target_language) and not re.fullmatch(
            r"[A-Za-z]{2,3}(?:[-_][A-Za-z]{2,4}){1,2}", target_language.strip()
        ):
            raise ValueError(f"Unrecognized target language: {target_language}")
        if language in {"unknown", "und", ""} or not (
            pycountry.languages.get(alpha_2=language) or pycountry.languages.get(alpha_3=language)
        ):
            raise ValueError(f"Unrecognized target language: {target_language}")
        utterance = Path(utterance_audio_filepath).expanduser().resolve(strict=True)
        seed = Path(seed_audio_filepath).expanduser().resolve(strict=True)
        utterance_hash, seed_hash = file_sha256(utterance), file_sha256(seed)
        result: dict[str, Any] = {
            "schema_version": "1.0", "run_id": str(uuid.uuid4()), "profile_id": profile_id,
            "target_language": language, "reference_target_language_prompt": reference_target_language_prompt,
            "seed_embedding": None, "seed_embedding_cache_hit": False, "utterance_embedding": None,
            "anchor_similarity": None, "anchor_cosine_distance": None, "duration": None,
            "lid_predictions": None, "lid_group": None,
            "predicted_synthetic_risk_scores": None, "predicted_synthetic_risk_verdict": None,
            "reference_english_prompt": None, "hypothesis_transcript_in_target_language": None,
            "hypothesis_transcript_in_english": None, "wer": None, "cer": None,
            "wer_raw": None, "cer_raw": None, "semantic_similarity": None,
            "audio_metadata": {}, "stages": {}, "errors": [],
            "cache": {"sqlite_filepath": str(self.cache.path), "hits": {}},
        }

        def stage(name: str, key: str, compute: Callable[[], Any],
                  cacheable: Callable[[Any], bool] | None = None, *, kind: str | None = None) -> Any:
            logger.info("Computing %s", name)
            try:
                value, hit = self.cache.get_or_compute(kind or name, key, compute, cacheable)
                result["cache"]["hits"][name] = hit
                result["stages"][name] = {"status": "cached" if hit else "ok"}
                return value
            except Exception as exc:
                status = "unavailable" if isinstance(exc, ProviderUnavailable) else "error"
                result["stages"][name] = {"status": status, "error_type": type(exc).__name__, "message": str(exc)}
                result["errors"].append({"stage": name, "type": type(exc).__name__, "message": str(exc)})
                logger.warning("%s: %s", name, exc)
                return None

        # Invalid audio is fatal before any expensive model computation or API calls.
        for name, path, sha in (("utterance", utterance, utterance_hash), ("seed", seed, seed_hash)):
            value, hit = self.cache.get_or_compute("audio_metadata", cache_key("decode-v1", sha),
                                                   lambda p=path, s=sha: audio_metadata(p, s))
            value["filepath"] = str(path)  # Identical bytes can occur at a new location.
            result["audio_metadata"][name] = value
            result["cache"]["hits"][f"audio_metadata_{name}"] = hit
        result["duration"] = result["audio_metadata"]["utterance"]["duration"]

        embedding_identity = self.speaker_embedder.cache_identity
        seed_key = cache_key(embedding_identity, seed_hash)
        result["seed_embedding"] = stage("seed_embedding", seed_key, lambda: self.speaker_embedder.embed(seed), kind="speaker_embedding")
        result["seed_embedding_cache_hit"] = result["cache"]["hits"].get("seed_embedding", False)
        if result["seed_embedding"] is not None:
            self.cache.register_seed(profile_id, seed_hash, embedding_identity, seed_key)
        # Shared content identity means seed and utterance with identical bytes need one computation.
        result["utterance_embedding"] = stage("utterance_embedding", cache_key(embedding_identity, utterance_hash),
                                                lambda: self.speaker_embedder.embed(utterance), kind="speaker_embedding")
        if result["seed_embedding"] is not None and result["utterance_embedding"] is not None:
            try:
                result["anchor_similarity"] = cosine_similarity(result["utterance_embedding"], result["seed_embedding"])
                result["anchor_cosine_distance"] = 1.0 - result["anchor_similarity"]
                result["stages"]["anchor_similarity"] = {"status": "ok"}
            except ValueError as exc:
                result["stages"]["anchor_similarity"] = {"status": "error", "message": str(exc)}
                result["errors"].append({"stage": "anchor_similarity", "type": type(exc).__name__, "message": str(exc)})

        lid = stage("lid", cache_key(self.lid_ensemble.cache_identity, utterance_hash, language),
                    lambda: self.lid_ensemble.predict(utterance, language),
                    lambda value: all(p.get("status") == "ok" for p in value["predictions"].values()))
        if lid is not None:
            result["lid_predictions"], result["lid_group"] = lid["predictions"], lid["group"]
            for name, prediction in lid["predictions"].items():
                if prediction.get("status") != "ok":
                    result["errors"].append({"stage": f"lid_{name}", "type": "LIDUnavailable",
                                              "message": prediction.get("error", "Prediction unavailable")})
            if lid["group"].get("expected_utterance_language") is None:
                result["errors"].append({"stage": "lid_group", "type": "InsufficientLIDEvidence",
                                          "message": "The notebook verdict depends on an unavailable LID signal",
                                          "missing_signals": lid["group"].get("missing_signals", [])})

        synthetic = stage("synthetic", cache_key(self.synthetic_scorer.cache_identity, utterance_hash),
                          lambda: self.synthetic_scorer.analyze(utterance), lambda v: bool(v.get("available")))
        result["synthetic"] = synthetic
        if synthetic is not None:
            result["predicted_synthetic_risk_scores"] = synthetic["predicted_synthetic_risk_scores"]
            result["predicted_synthetic_risk_verdict"] = synthetic["predicted_synthetic_risk_verdict"]
            if not synthetic["available"]:
                result["errors"].append({"stage": "synthetic", "type": "FeaturesUnavailable",
                                          "message": synthetic.get("refused_reason") or "Synthetic features unavailable"})

        transcript = stage("transcription", cache_key(self.transcriber.cache_identity, utterance_hash, language),
                           lambda: self.transcriber.transcribe(utterance, language))
        result["transcription"] = transcript
        if transcript is not None:
            result["hypothesis_transcript_in_target_language"] = transcript["text"]

        reference = stage("reference_translation", cache_key(self.translator.cache_identity, language, reference_target_language_prompt),
                          lambda: self.translator.translate(reference_target_language_prompt, language), kind="translation")
        if reference is not None:
            result["reference_english_prompt"] = reference["text"]
        hypothesis = None
        if transcript is not None:
            # Detect hypothesis language independently for translation: forced ASR language
            # can disagree with the language actually spoken in an invalid submission.
            source = "en" if language == "en" else None
            hypothesis = stage("hypothesis_translation", cache_key(self.translator.cache_identity, source, transcript["text"]),
                               lambda: self.translator.translate(transcript["text"], source), kind="translation")
            if hypothesis is not None:
                result["hypothesis_transcript_in_english"] = hypothesis["text"]
        result["translations"] = {"reference": reference, "hypothesis": hypothesis}
        if reference is not None and hypothesis is not None:
            metrics = stage("text_metrics", cache_key(self.text_metrics.cache_identity, reference["text"], hypothesis["text"]),
                            lambda: self.text_metrics.compare(reference["text"], hypothesis["text"]))
            result["text_metrics"] = metrics
            if metrics is not None:
                result.update(wer=metrics["wer_bounded"], cer=metrics["cer_bounded"],
                              wer_raw=metrics["wer"], cer_raw=metrics["cer"],
                              semantic_similarity=metrics["semantic_similarity"])
                if any(result[name] is None for name in ("wer", "cer", "semantic_similarity")):
                    result["errors"].append({"stage": "text_metrics", "type": "UndefinedTextMetrics",
                                              "message": "A normalized English reference is empty or a metric is undefined"})
        else:
            result["text_metrics"] = None
            result["stages"]["text_metrics"] = {"status": "unavailable", "message": "Both English texts are required"}
        result["status"] = "complete" if not result["errors"] else "partial"
        self.cache.save_analysis(result)
        if self.config.strict and result["status"] != "complete":
            raise PipelineError(result)
        return result


def analyze(utterance_audio_filepath: str | Path, seed_audio_filepath: str | Path,
            target_language: str, reference_target_language_prompt: str,
            profile_id: str, *, config: Config | None = None) -> dict[str, Any]:
    return CrowsProcessor(config).analyze(utterance_audio_filepath, seed_audio_filepath,
                                         target_language, reference_target_language_prompt, profile_id)
