# Language and speaker calculation provenance

The package runs inference on the supplied local audio. It reads no database,
campaign IDs, precomputed predictions, or account credentials from the source
repositories.

## Cited GitHub commit

The actual [PSDN-AI commit 139e78f](https://github.com/PSDN-AI/post-processing/commit/139e78f95046b6eadc86572df5eb81974cb06e97)
was inspected through the authenticated GitHub API. It adds
`auto-lang-detector/language_detection_pipeline.ipynb` (Git blob
`ea1be3588dfc3d257083c5e7d87c7d37e2c3e0b2`). Its implementation detects audio
language through Google Speech-to-Text v2, using automatic decoding and the
`long` model. It does **not** define language groups or a three-model grouping
rule. A Markdown description mentioning Translation is inconsistent with the
actual Speech v2 implementation.

This package uses the three requested local LID models. It exposes an optional
`google_language` argument to `LIDEnsemble.predict` and `evaluate_language_group`
for callers already holding a Google Speech audio LID result. It does not
substitute Google Translate's text-language detection for an audio LID vote.
The package's optional translation credentials do not generate this seventh
audio LID signal automatically.

## Model wrappers

The calculation follows `EcapaTDNNModel`, `WhisperModel`, and `MMSLIDModel` in
the supplied local `lid_ensemble/lid_ensemble/models.py`:

- [ECAPA language ID](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa):
  classify a mono 16 kHz waveform; convert log-softmax output to probabilities;
  preserve the top five predictions.
- [Whisper](https://github.com/openai/whisper): pad/trim to 30 seconds, calculate
  the log-Mel spectrogram, and call `detect_language`. The default is `medium`
  because the inspection notebook's decision uses `whisper_medium_lid_*`.
  Select another multilingual model explicitly when speed matters. This local
  LID model is independent of the optional OpenAI transcription API.
- [MMS LID 1024](https://huggingface.co/facebook/mms-lid-1024): feature extraction
  at 16 kHz, sequence classification, and softmax probabilities. All three
  requested models are enabled; the old source configuration disabled MMS by
  default. MMS weights are published under CC-BY-NC 4.0.

LID analyzes the first 30 seconds, following the source audio configuration's
maximum duration. Original audio duration is calculated separately by the
pipeline. Raw labels remain in the JSON, while comparison uses normalized
ISO-639 labels. Historical `iw` and `jw` labels become `he` and `jv`.
Mandarin/Cantonese/other Chinese varieties retain their individual MMS codes.

SpeechBrain and MMS use pinned Hugging Face revisions recorded in `lid.py` and
`embeddings.py`. SpeechBrain YAML weight paths are redirected to the pinned
local snapshot, rather than fetching unpinned paths. Whisper's downloader
checks its model checksum. Downloaded weights stay in the supplied cache.
Whisper weight initialization and SpeechBrain local checkpoint link creation
use per-model file locks so separate audio jobs can safely share the cache.

## Notebook group and expected-language decision

`psdn_data_inspection_v2_slt_paper_before_camera_ready.ipynb`, cell 1, supplies
16 `LANGUAGE_GROUPS_OBSERVED` groups. The notebook appends each corresponding
`LANGUAGE_GROUPS_LINGUISTIC` tuple and removes duplicate labels. These exact
merged groups are copied into the package's `assets/language_groups.json`.
Aliases are normalized at comparison time. For an additional target language
without a notebook group, the package explicitly reports an exact-language
fallback group.

Cell 23's `expected_utterance_language_case_orig` is evaluated as follows. Let
`p1`, `p2`, and `p3` be Whisper's top three labels, `gap` be the confidence of
`p1` minus the confidence of `p2`, and `votes` be the count of in-group labels
among ECAPA's top three, MMS's top three, and Google's audio LID:

1. `p1` is in the target group, `gap > 0.1`, and `votes >= 1`; or
2. `p1` is in the target group, `gap <= 0.1`, and `votes >= 2`; or
3. `p1` is outside the group, `p2` is in the group, `gap <= 0.1`, and
   `votes >= 2`; or
4. `p2` or `p3` is in the group and `votes >= 3`.

Votes count individual ranked labels, including multiple labels from one
model; they are not a majority count across models. No per-model confidence
threshold is added to this notebook rule.

When Google's audio signal or a local prediction is missing, the package
evaluates the rule with both the minimum and maximum possible secondary vote
counts. A stable result remains available with `source_complete=false`. If a
missing vote could change the decision, the result is
`Insufficient-LID-evidence`, with `expected_utterance_language=null`. Missing
Whisper top-three predictions also yield insufficient evidence. Each model's
prediction, errors, target-group membership, and missing signals are reported.
The notebook also has a newer CASE expression reading a database boolean
`expected_utterance_language`; this package computes the explicit original
rule because it cannot assume that database boolean exists.

## Speaker embeddings and anchor score

The notebook references `speechbrain_spkrec_ecapa_voxceleb_embeddings_v2`.
The accompanying local `scripts/ecapa_embedding_extractor/extract_embeddings.py`
uses [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
to produce 192-dimensional `encode_batch` embeddings from mono 16 kHz audio.
`SpeakerEmbedder` follows that calculation. This is a speaker recognition model,
distinct from the language ID ECAPA model.

`anchor_similarity` is the cosine similarity `dot(seed, utterance)/(norm(seed)
* norm(utterance))`, preserving its range `[-1, 1]`. `anchor_cosine_distance`
is `1 - anchor_similarity`, with range `[0, 2]`. This distinction matters because
the source notebook filters low **similarity** values such as `< 0.3`. Zero,
nonfinite, empty, or mismatched embeddings fail with an explicit error.
The pipeline caches seed and utterance embeddings locally by their audio
content and encoder identity; cached vectors are generated from audio here.
