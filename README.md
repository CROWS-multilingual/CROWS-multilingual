# CROWS multilingual

Analyze an utterance against a seed voice and reference prompt. The Python API and CLI take five inputs: utterance audio, seed audio, target language, reference prompt, and profile ID. Runtime processing needs no application database or neighboring repository. Production DF classifiers and language groups are bundled; neural weights download once and persist in the cache.

## Install and configure

```bash
git clone https://github.com/CROWS-multilingual/CROWS-multilingual.git
cd CROWS-multilingual
./setup.sh
source .venv/bin/activate
```

Linux installation (Ubuntu x86_64):

```bash
sudo apt-get update
sudo apt-get install -y python3-venv libsndfile1 libgomp1
PYTHON=python3.11 ./setup.sh  # Use python3.12 if that is your installed version.
```

Use a supported Python interpreter already installed on the machine. For CPU-only Linux, install matching CPU Torch/torchaudio wheels into `.venv` before setup to avoid downloading CUDA dependencies. System FFmpeg is unnecessary; `imageio-ffmpeg` provides the decoder. Linux ARM requires compatible native dependency wheels and is not covered by the Ubuntu x86_64 workflow.

Python 3.11–3.12 is supported. On macOS, install Miniforge first: setup creates a private `.runtime` for Python/Pynini and a `.venv` that uses it. Keep both directories together. Linux x86_64 uses Python 3.11 and pip wheels. Other platforms need compatible Pynini/OpenFst dependencies. `requirements.lock.txt` records the verified environment; `python -m pip install .` installs the package into an existing compatible environment.

For hosted transcription and English translation, populate `.env` from `.env.example`:

```bash
OPENAI_API_KEY=your-key
GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/service-account.json
```

Load it explicitly; the package does not load `.env` automatically:

```bash
set -a
source .env
set +a
export CROWS_CACHE_DIR="$HOME/Library/Caches/crows-multilingual" # macOS example
crows-multilingual doctor
crows-multilingual prefetch --include-local-asr
```

Prefetch loads speaker ECAPA, VoxLingua ECAPA, Whisper medium LID, MMS1024, MiniLM, English FST grammars, and optionally Whisper large-v2 ASR. Omit `--include-local-asr` when only hosted ASR is needed. Downloads total several GB. `Config.cache_dir` or `CROWS_CACHE_DIR` selects the cache; otherwise the OS user cache is used. Uncached OpenAI/Google calls still require network access.

Google Cloud Translation v2 must be enabled for the credential's project. `GCP_TRANSLATE_CREDENTIALS_JSON`, `GOOGLE_TRANSLATE_CREDENTIALS_JSON`, and `GCP_GOOGLE_TRANSLATE_JSON` also accept a credential-file path or inline service-account JSON. Keep credentials outside Git.

## Run analysis

```bash
crows-multilingual --verbose analyze \
  --utterance /absolute/path/utterance.webm \
  --seed /absolute/path/seed.webm \
  --target-language mr \
  --reference-prompt-file /absolute/path/reference_prompt.txt \
  --profile-id profile-001 \
  --output result.json
```

Use `--reference-prompt 'text'` instead of a prompt file. ISO codes, supported language names, and regional codes such as `mr-IN` are accepted. `python -m crows_multilingual` exposes the same CLI.

```python
from crows_multilingual import Config, CrowsProcessor

processor = CrowsProcessor(Config(asr_backend="auto", strict=False))
result = processor.analyze(
    utterance_audio_filepath="utterance.webm",
    seed_audio_filepath="seed.webm",
    target_language="mr",
    reference_target_language_prompt="मराठी संदर्भ मजकूर",
    profile_id="profile-001",
)
```

Reuse the processor to avoid reloading models. `auto` uses OpenAI `whisper-1` when `OPENAI_API_KEY` is set, otherwise local Whisper large-v2. Select `openai`, `local`, or `none` explicitly through `Config.asr_backend` or `--asr-backend`. CPU is the default device; CUDA is supported. Local ASR/LID model names are configurable.

## Audio and text processing

| Stage | Input and preprocessing |
| --- | --- |
| Speaker embeddings | Original seed/utterance file; Torchaudio loading, mono averaging, Torchaudio resampling to 16 kHz, first 30 seconds, peak division by `max(abs(audio)) + 1e-8`, ECAPA `encode_batch` with relative lengths. Unsupported formats fall back to decoding the original with bundled FFmpeg before the same preprocessing. |
| OpenAI transcription | Original utterance converted directly by FFmpeg to a temporary mono 16 kHz PCM16 WAV; one whole-file request with `model="whisper-1"` and language hint. No prompt, explicit temperature, or explicit response format. Response text is preserved. |
| DF confidence | Original utterance converted to a temporary mono 16 kHz PCM16 WAV, then analyzed with the bundled feature generator using bypass-refusal and forced pause statistics. All three classifiers use these features. |
| Language identification | Original utterance, first 30 seconds; ECAPA VoxLingua107, Whisper medium, and MMS1024. |
| WER/CER | English reference and generated English hypothesis: NFC, English NeMo FST, then case/punctuation/whitespace cleanup and JiWER edit rates. |
| Semantic score | Original English strings passed directly to MiniLM, without NFC/FST normalization or whitespace trimming; cosine mapped by `(cosine + 1) / 2`. |

Original recordings are preserved. Saved `_processed.wav` copies are not selected by audio regression tests. OpenAI uploads are not chunked: files exceeding the service upload limit fail. Custom retries default to three retries with exponential backoff and up to 10% jitter; configure `TRANSCRIBE_MAX_RETRIES`, `OPENAI_WHISPER_BASE_DELAY` (default 1 second), and `OPENAI_WHISPER_MAX_DELAY` (default 60 seconds). SDK retries are disabled; each retry rewinds the upload.

Google translates the reference and the generated transcript separately to English. Hypothesis translation detects the source language independently for non-English targets. English inputs pass through unchanged. Missing credentials or provider failures produce unavailable stages; configured OpenAI failures do not silently switch to local ASR.

## Outputs

| Field | Meaning |
| --- | --- |
| `seed_embedding`, `utterance_embedding` | Raw 192-dimensional ECAPA vectors. |
| `seed_embedding_cache_hit` | Whether a persisted seed vector was reused. |
| `anchor_similarity`, `anchor_cosine_distance` | Speaker cosine in `[-1, 1]` and `1 - cosine`. |
| `duration` | Original decoded utterance duration in seconds. |
| `lid_predictions`, `lid_group` | Model predictions, accepted language group, votes, verdict, and missing evidence. |
| `predicted_synthetic_risk_scores` | `weighted`, `logistic`, and `svm` confidence values in `[0, 1]`. |
| `predicted_synthetic_risk_verdict` | Boolean OR: SVM > 0.5683, weighted > 0.5262, or logistic > 0.5828. Equality does not trigger a flag. |
| `reference_english_prompt` | English reference translation. |
| `hypothesis_transcript_in_target_language`, `hypothesis_transcript_in_english` | Generated transcription and its English translation. |
| `wer`, `cer` | Edit rates capped at 1. |
| `wer_raw`, `cer_raw` | Unbounded edit rates; these correspond to std_v3 database WER/CER conventions. |
| `semantic_score` | Standardized cosine in `[0, 1]`; higher means closer. No `semantic_similarity` or raw semantic cosine output. |

Nested `synthetic` and `text_metrics` expose features, availability, quality, thresholds, normalized edit-rate texts, and model/algorithm versions. Empty normalized references give undefined WER/CER; blank semantic references give undefined semantic scores.

`status` is `complete` or `partial`; inspect `errors` and `stages` for the cause. Non-strict analysis returns partial results. Python strict mode raises `PipelineError` with the saved result in `.result`; CLI `--strict` saves output and exits 2 for partial analysis. Invalid inputs exit 1.

Language grouping follows the source notebook. A missing Google Speech audio-LID vote can make the verdict indeterminate; Google Translate credentials do not supply that vote. See [LID provenance](docs/lid_provenance.md).

## Tests and database fixtures

```bash
python -m pytest -q                  # Offline checks; audio regressions skipped by default
python -m pip check
```

Local fixture users (excluded from Git) contain original audio, seed audio, `seed_embedding.json`, and per-recording text/score files plus `expected.json`. Offline tests verify exported files and verdict thresholds. Live regression tests analyze each selected audio once, reuse persistent model weights, and share the result across 16 independent checks. Audio artifacts use a fresh temporary cache so saved expectations cannot be substituted for computed outputs.

After loading `.env` and selecting the model cache, run all checks for one recording:

```bash
CROWS_RUN_USER_AUDIO_TESTS=1 python -m pytest tests/test_user_audio_regression.py \
  -k '1cd4fa1d-e61a-49c3-b160-b7c52b99c908 and 29fc99af-90f7-4fd3-a21d-11c3816655c9' \
  -v --log-cli-level=INFO --tb=short
```

Select a whole user with `-k '1cd4fa1d-e61a-49c3-b160-b7c52b99c908'`; omit `-k` for all available local fixture users. These runs make live provider calls and can incur charges. Generated target-language transcripts are not compared directly. Expected and generated English hypotheses are embedded using all-MiniLM-L6-v2 and require raw cosine similarity >= 0.95. Reference text comparisons remain exact.

| Comparison | Tolerance |
| --- | --- |
| Three DF confidences | Absolute 0.01 |
| Anchor similarity | Relative 0.01; no absolute tolerance |
| WER / CER / semantic score | Absolute 0.05 / 0.1 / 0.05 |
| Duration | Absolute 0.1 second |
| Seed embedding | Raw cosine similarity >= 0.95 |
| English hypothesis | MiniLM embedding raw cosine similarity >= 0.95 |
| Reference text, identity, status, verdict | Exact |

To export fixtures for an existing `tests/<user_id>/<language>/<file_id>` audio tree:

```bash
python tools/export_test_references.py tests/<user_id>
```

For a new input user directory, copy it into `tests/`, fetch metadata, and remove incomplete recording copies:

```bash
./test_inputs/fetch_metadata_clean_missing_audio.sh test_input/<user_id>
```

The source directory is preserved. The destination must not already exist. Future users are automatically discovered by both fixture and audio regression tests. A `metadata_cleanup_report.json` records the retained count and removed IDs. Missing database rows, null values, and blank requested text fields are removed; zero numeric values remain valid. If the user seed embedding is missing/invalid, export stops before removing recordings.

To refresh an existing test directory explicitly:

```bash
python tools/export_test_references.py tests/<user_id> --clean-missing
```

The exporter reads PostgreSQL using `psql` and `PG*` environment variables (local analysis database defaults). It joins files to scripts and speaker embeddings and exports the user's seed vector. Missing values are preserved as JSON nulls; export itself does not remove incomplete recordings. Keep only complete database records in local fixture sets. User fixture directories are excluded from Git; an ordinary checkout skips fixture-dependent tests when these folders are absent.

Fixture verdicts preserve the original requested expression: SVM > 0.5683 OR weighted > 0.5262 OR weighted > 0.5828. Runtime verdicts use the logistic third condition documented above. These expressions can differ. Database std_v3 semantic values may also use raw cosine rather than the framework's standardized score; confirm provenance when comparing them.

## Caching and provenance

The cache stores `artifacts.sqlite3`, per-key locks, downloaded model snapshots, compiled grammars, and text embeddings under `models/`. Keys include audio/text content and model/preprocessing identities. Changed preprocessing invalidates previous results. Successful stages persist across runs; failed stages retry. Neural weights, credentials, environments, and generated artifacts are excluded from Git.

- [Synthetic feature/model provenance](docs/synthetic_provenance.md)
- [Language grouping/model provenance](docs/lid_provenance.md)
- [Text metric provenance](docs/text_metrics_provenance.md)

Historical validation files in `docs/` and `examples/` record their original runs; current tests define the updated behavior.

[Linux CI](.github/workflows/linux.yml) checks Ubuntu x86_64 on Python 3.11 and 3.12: setup/doctor, dependency consistency, lint, offline tests, distribution builds, and installed-wheel audio/DF smoke tests. Live API calls and large neural-model downloads are excluded from CI.
