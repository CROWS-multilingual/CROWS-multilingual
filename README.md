# CROWS multilingual

Process an utterance and a seed recording using five inputs. All calculations run from audio and text; no application database, metadata CSV, or neighboring source repository is required at runtime. The three production synthetic models and language-group definitions are bundled in the package.

## Quick start

Clone the repository and create the environment. On macOS, install Miniforge first so the setup script can obtain the native FST dependencies; on Linux x86_64, Python 3.11 is sufficient.

```bash
git clone https://github.com/PSDN-AI/CROWS-multilingual.git
cd CROWS-multilingual
./setup.sh
source .venv/bin/activate
crows-multilingual doctor

crows-multilingual analyze \
  --utterance /absolute/path/utterance.webm \
  --seed /absolute/path/seed.wav \
  --target-language hi \
  --reference-prompt 'नमस्ते दुनिया' \
  --profile-id profile-001 \
  --output result.json
```

Use `--reference-prompt-file prompt.txt` for a UTF-8 prompt file. `python -m crows_multilingual` exposes the same CLI. Diagnostics go to stderr; JSON goes to stdout when `--output` is omitted. Add `--verbose` before the subcommand for stage progress. ISO language codes are preferred; supported names and regional codes such as `Hindi`, `English`, and `en-US` are normalized.

The Python API takes the same five inputs:

```python
from crows_multilingual import CrowsProcessor

processor = CrowsProcessor()  # Reuse this instance across utterances.
result = processor.analyze(
    utterance_audio_filepath="/absolute/path/utterance.wav",
    seed_audio_filepath="/absolute/path/seed.wav",
    target_language="hi",
    reference_target_language_prompt="नमस्ते दुनिया",
    profile_id="profile-001",
)
```

The top-level `crows_multilingual.analyze(...)` convenience function also works. Configuration is optional:

```python
from pathlib import Path
from crows_multilingual import Config, CrowsProcessor

processor = CrowsProcessor(Config(
    cache_dir=Path("./artifacts"),
    device="cpu",                  # Explicit CUDA device also supported.
    asr_backend="auto",            # auto | openai | local | none
    local_whisper_model="large-v2",
    lid_whisper_model="medium",
    normalizer_backend="fst",
    strict=True,
))
```

## Optional environment credentials

```bash
export OPENAI_API_KEY='your-key'
export GOOGLE_APPLICATION_CREDENTIALS='/absolute/path/service-account.json'
# Alternative to GOOGLE_APPLICATION_CREDENTIALS:
# export GCP_TRANSLATE_CREDENTIALS_JSON='/absolute/path/service-account.json'
# Inline JSON also works for GCP_TRANSLATE_CREDENTIALS_JSON.
```

`GOOGLE_TRANSLATE_CREDENTIALS_JSON` and `GCP_GOOGLE_TRANSLATE_JSON` are aliases for the Google JSON variable. Enable Cloud Translation and grant the service account permission to use it. Credentials are read from the environment and are not stored in caches or results. The package does not automatically load `.env` files.

- With `OPENAI_API_KEY`, `auto` transcription uses the OpenAI **`whisper-1`** endpoint. This is the hosted Whisper V2 model; the API does not offer a model literally named `whisper-large`. The reference prompt is not passed to Whisper, to keep transcript comparison independent. Audio is decoded to mono 16 kHz and split into 300-second WAV uploads below the API size limit. [Official OpenAI documentation](https://developers.openai.com/api/reference/python/resources/audio/subresources/transcriptions/methods/create).
- Without an OpenAI key, `auto` uses genuine local **Whisper large-v2**. Select `--asr-backend openai` to require the API, or `--asr-backend none` to skip transcription. The local model is slower on CPU and initially downloads approximately 3 GB. `--local-whisper-model base` provides a smaller explicit alternative.
- Google Cloud Translation v2 NMT translates both the reference prompt and the generated hypothesis to English. English input passes through unchanged. Non-English translation requires Google credentials; without them these fields and dependent metrics are `null`, while audio stages still run. Cached translations remain usable without credentials. [Google translation documentation](https://docs.cloud.google.com/translate/docs/translate-text).

`hypothesis_transcript_in_english` translates the **generated transcript**, as clarified in the request.

An API failure with a configured key is reported explicitly. It does not silently switch providers. `result["status"]` is `complete` or `partial`; `errors` and `stages` explain unavailable outputs. `--strict` still saves JSON and SQLite artifacts, but exits with code 2 for partial results. In Python, strict mode raises `PipelineError` with the partial output in `.result`. Invalid inputs exit 1. Non-strict partial results exit 0 with a stderr diagnostic.

## Output and calculation conventions

| Output | Calculation |
| --- | --- |
| `seed_embedding` | Raw 192-dimensional `speechbrain/spkrec-ecapa-voxceleb` vector; cached by seed content and model version. |
| `seed_embedding_cache_hit` | Whether this call reused a persisted seed vector. |
| `utterance_embedding` | The same speaker encoder on the utterance. |
| `anchor_similarity` | Cosine similarity, `[-1, 1]`; larger means closer speakers, matching the inspection notebook. |
| `anchor_cosine_distance` | `1 - anchor_similarity`, `[0, 2]`, also provided because the request mentions cosine distance. |
| `duration` | Decoded utterance frame count / sample rate, in seconds. |
| `lid_predictions` | Separate ECAPA VoxLingua107, local Whisper medium, and MMS1024 predictions with confidence and top five languages. Uses the first 30 seconds. |
| `lid_group` | Notebook observed + linguistic language group, model matches, vote counts, expected-language verdict, and missing-signal information. |
| `predicted_synthetic_risk_scores` | `svm`, `weighted`, and `logistic` scores in `[0, 1]`, using the supplied production artifacts and bypass-refusal features. |
| `predicted_synthetic_risk_verdict` | Boolean OR of the three strict cutoff comparisons below; `null` on unavailable extraction. |
| `reference_english_prompt` | English Google translation of the provided reference. |
| `hypothesis_transcript_in_target_language` | Whisper transcription, using the target language hint. |
| `hypothesis_transcript_in_english` | English Google translation of the generated transcript. |
| `wer`, `cer` | NFC → English NeMo FST → source punctuation/case/whitespace rules → edit rate, capped at 1. Lower is better. |
| `semantic_similarity` | MiniLM cosine mapped as `(cosine + 1) / 2`, in `[0, 1]`. Higher is better. |

`wer_raw` and `cer_raw` preserve conventional edit rates, which can exceed 1. `text_metrics` includes normalized texts, unbounded rates, raw semantic cosine, and normalization/model versions. Semantic embeddings use the NFC English texts, preserving punctuation and number wording, as in the source std_v3 calculation. An empty normalized reference produces undefined rates and a partial result. Explicit `--normalizer basic` omits FST and is labeled in the output; the default is strict FST with no silent substitute.

Synthetic cutoffs use **strict `>`**, exactly as requested:

| Model | Cutoff |
| --- | ---: |
| SVM v1.2 | 0.5683 |
| Weighted v1 | 0.5262 |
| Logistic v1.1 | 0.5828 |

The requested `--bypass-error` pathway corresponds to `--bypass-refusal` in the supplied feature generator: relaxed refusal gates plus forced pause statistics. The nested `synthetic` output preserves raw features, feature-availability flags, acoustic quality, extraction confidence, calibration, thresholds, and per-model threshold decisions. Extraction confidence is distinct from the classifier scores. Very short or silent audio retains the source's bypass behavior; see [synthetic provenance](docs/synthetic_provenance.md).

The GitHub commit adds Google Speech audio-language detection, while the actual group predicates are in notebook cells 1 and 23. The original verdict uses a Google Speech vote in addition to the three local models. Google **Translate** credentials are not treated as an audio-language prediction. Here the verdict is computed when the missing Google Speech vote cannot change it; otherwise it is `Insufficient-LID-evidence`, with a `null` boolean and a partial result. The complete accepted-language group and all three model predictions are still returned. See [LID provenance](docs/lid_provenance.md). A caller that already has a Google Speech prediction can use `LIDEnsemble.predict(..., google_language="en")` or `evaluate_language_group(...)` directly.

## Artifacts and model downloads

`CROWS_CACHE_DIR` or `Config.cache_dir` selects the artifact directory; otherwise it uses the OS user cache (`~/Library/Caches/crows-multilingual` on macOS). Neural model weights download on first use and are not included in Git. The default models have been verified with real local inference; see [validation results](docs/validation.json).

```text
cache/
  artifacts.sqlite3                 # Audio metadata, vectors, features, LID, ASR, translations, metrics
  locks/                            # Per-content process locks
  models/huggingface/                # Pinned SpeechBrain and MMS snapshots
  models/speechbrain/                # Local model materialization
  models/whisper/                    # Whisper weights
  models/sentence_transformers/      # Pinned MiniLM weights
  models/fst/                       # Compiled English normalization grammars
  models/text_embeddings.sqlite3    # Cached MiniLM text vectors
```

The SQLite `artifacts` table stores `{kind, cache_key, payload_json, created_at}`. Filter `kind='speaker_embedding'` for seed/utterance vectors, `synthetic` for features and scores, and `audio_metadata` for duration/sample rate/channels. `profile_seeds` links each profile and seed content to its embedding artifact; `analyses` stores every complete or partial run. There is no pre-existing database requirement.

Embedding keys include audio SHA-256 and model identity. The same unchanged seed is computed once across profiles/processes; replacing the audio or changing the model computes a new vector. Per-key locks prevent concurrent duplicate computation. Successful artifacts survive restarts. Failed stages retry on subsequent calls; model versions and synthetic asset hashes participate in cache keys.

On another machine, prefetch models before running offline:

```bash
crows-multilingual prefetch --include-local-asr
# When OpenAI provides ASR, only local embedding/LID/semantic/FST models are needed:
crows-multilingual prefetch
```

These downloads total several GB. After prefetch, local audio stages and local transcription work offline. Uncached Google translations and OpenAI transcription need network access. Audio decoding supports WAV/FLAC/MP3 through libsndfile and WebM/Opus/M4A/etc. using the bundled `imageio-ffmpeg` binary; system FFmpeg is unnecessary.

## Recreate the environment or install elsewhere

```bash
./setup.sh
source .venv/bin/activate
```

Python 3.11 or 3.12 is supported. On macOS, the script uses Miniforge/conda-forge to create a private `.runtime` containing Python 3.11 and Pynini/OpenFst, then creates a normal `.venv` with access to that runtime. The remaining Python dependencies are installed into `.venv`. Keep both directories together; neither is shipped in the wheel. Miniforge is required for this bootstrap because NeMo's native Pynini dependency has no macOS pip wheel. [Upstream installation guidance](https://github.com/NVIDIA/NeMo-text-processing/blob/main/README.md).

On Linux x86_64, `setup.sh` creates a regular Python 3.11 venv and pip installs the dependencies, including the Pynini wheel. Set `PYTHON=/path/to/python3.12` if desired. Other platforms need a compatible Pynini/OpenFst installation; the script will report installation failures.

`requirements.lock.txt` records the versions verified in this Python 3.11 environment. The installable package also contains complete dependency declarations:

```bash
python -m pip install .
# Or install the built wheel from dist/ into a compatible environment.
```

Torch and torchaudio are matched at 2.5.1, with compatible SpeechBrain/Transformers versions. Synthetic inference reads safe NumPy/JSON assets; the original SVM joblib is retained for provenance and is not unpickled at runtime. No imports refer to the original experiment repositories.

## Verification and sources

```bash
python -m pytest -q
python -m pip check
python -m build
```

Tests cover source-conformant synthetic scores, strict threshold equality/OR behavior, language grouping with missing votes, Unicode/FST rules, metric bounds, seed content invalidation and concurrent reuse, missing-credential retry, independent reference/hypothesis translation, and Whisper API upload chunking. Real local inference additionally verified the 192-dimensional speaker vector, all three LID models, Whisper large-v2, and NeMo/MiniLM. `examples/local_smoke_result.json` contains a real local run; OpenAI/Google live calls were not exercised because credentials were unset.

- [Synthetic feature and model provenance](docs/synthetic_provenance.md)
- [LID groups, model revisions, and commit provenance](docs/lid_provenance.md)
- [NFC/FST and semantic calculation provenance](docs/text_metrics_provenance.md)
- [Referenced GitHub commit](https://github.com/PSDN-AI/post-processing/commit/139e78f95046b6eadc86572df5eb81974cb06e97)
