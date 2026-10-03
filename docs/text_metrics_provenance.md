# Text metrics provenance

All inputs are provided by the caller or the pipeline's transcription and
translation providers. The package never looks up scripts, transcriptions,
embeddings, or scores in an external database.

The requested notebook,
`/Users/yash/Projects/experiments/audio-deepfake-detector/data/data_summary_and_cleaning/scripts/psdn_data_inspection_v2_slt_paper_before_camera_ready.ipynb`,
consumes existing `wer_std_v3`, `cer_std_v3`, and `semantic_score_std_v3` fields.
It does not implement NFC/FST normalization or text metric calculation.
Its transcript filtering uses WER <= 0.3 or CER <= 0.2, together with semantic
score >= 0.80; those filtering thresholds are not added to this package's text
metrics output.

The concrete normalization and text calculation implementation was found in
`/Users/yash/Projects/experiments/psdn_season1_scores_from_transcripts/update_files_wer_cer_std_v3.py`.
The standalone port uses these rules, in this order:

1. Compose canonical Unicode sequences with NFC.
2. Apply NeMo's deterministic English WFST `Normalizer(input_case="cased", lang="en")`,
   with `punct_post_process=True` where supported. Comparison is in English,
   so the FST language is English even when the recorded language differs.
3. Lowercase the normalized text.
4. Convert curly/modified apostrophes and primes to ASCII apostrophes; convert
   curly double quotes/primes to ASCII quotes; convert an ellipsis to a space.
5. Replace hyphens, Unicode dashes U+2010–U+2015, slashes, and fraction slashes
   with spaces (`twenty-five` becomes `twenty five`).
6. Delete remaining ASCII punctuation and collapse whitespace.

Numbers, currencies, decimals, percentages, dates, and other supported written
expressions are handled by the installed NeMo grammar, rather than an invented
regular-expression approximation. The NeMo version is part of the installed
environment and can affect grammar behavior. Generated FST grammar files are
cached below `cache_dir/fst/en`.

The default `fst` backend fails clearly if NeMo/pynini is unavailable. It does
not silently substitute weaker rules. Explicit `whisper` and `basic` backends
are provided and identified by `normalization_backend` in the result. They are
not equivalent to WFST. `whisper` requires `whisper-normalizer`; `basic` only
applies NFC and the post-cleanup rules.

WER/CER use `jiwer` edit distance after normalization, with the reference as
the denominator. Spaces count as characters for CER. Conventional WER/CER can
exceed 1 when the hypothesis contains insertions; `wer` and `cer` retain that
information. `wer_bounded` and `cer_bounded` cap the rates at 1, matching the
launch scorer's behavior in the local `audio_validator.py`. Empty normalized
reference text yields `None` for both rates, matching the std_v3 backfill.

The pipeline's top-level `wer` and `cer` use the bounded variants to fulfill
the requested [0, 1] output range. Top-level `wer_raw` and `cer_raw`, and the
nested `text_metrics` record, retain the conventional unbounded rates.

Semantic similarity uses the 384-dimensional
`sentence-transformers/all-MiniLM-L6-v2` model. Following std_v3, embeddings
receive NFC text with surrounding whitespace removed, preserving punctuation,
case, and written numbers. FST only changes the edit-rate inputs. Unit-normalized
embeddings are compared by cosine; `semantic_cosine` records the value in
[-1, 1], and `semantic_similarity = (semantic_cosine + 1) / 2` records [0, 1].
The mapping follows `TextSemanticSimilarityCalculator` in
`/Users/yash/Projects/experiments/psdn_season1_scores_from_transcripts/audio_validator.py`.
The newer std_v3 backfill stores raw cosine, despite its `std` column name;
these two different scales are made explicit in this package.

Weights load lazily and persist in `cache_dir/sentence_transformers`. NFC text
embeddings persist in `cache_dir/text_embeddings.sqlite3`, keyed by model ID
and text content hash. Both reference and hypothesis embeddings are cached.

The semantic model is pinned to Hugging Face revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, the locally observed model cache
revision. Its revision is included in each embedding cache key. The pipeline
cache identity also includes the normalization implementation version, backend,
and installed NeMo/pynini/jiwer/sentence-transformers versions so upgrades
invalidate previous scores.
The semantic embedding cache also includes sentence-transformers and torch
versions, preventing stale embeddings after encoder implementation upgrades.
Empty NFC reference text yields `None` semantic scores; an empty hypothesis is
encoded as an empty string, as in the std_v3 calculation. Scores are alignment
diagnostics downstream of recognition and translation, not native transcript
ground truth.

Dependencies: `jiwer`, `numpy`, `sentence-transformers`, `torch`,
`nemo_text_processing`, and `pynini`. `whisper-normalizer` is needed only for
the explicit Whisper normalization alternative.
