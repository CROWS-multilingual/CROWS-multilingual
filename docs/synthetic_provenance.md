# Synthetic feature and model provenance

The package contains the supplied feature algorithm and fitted production
model data. Running synthetic scoring requires only the current audio file
and these local assets; it never reads an existing features database or an
external repository.

## Source snapshots

The source feature generator was copied from
`/Users/yash/Projects/experiments/test-speech-metrics/features/model_v1/feature_generation/generate_synthetic_path_robust_features.py`
to `src/crows_multilingual/_vendor/synthetic_features.py`.
Original SHA-256:
`1b821d8db0ca4d9ee15d88285fa3cfef27254b02c9832d8680d124716595969b`.
The numerical algorithm is retained. The sole packaging adaptation selects
the bundled `imageio-ffmpeg` decoder executable instead of requiring
`ffmpeg` on the system PATH. Optional `ffprobe` metadata probing remains as
in the source; libsndfile metadata and the decoded sample rate are fallbacks.

Models are copied from their respective `model_v1`, `model_v1.1_logistic`,
and `model_v1.2_svm` directories beneath
`/Users/yash/Projects/experiments/test-speech-metrics/models`.
The explicit `*_on_prod` snapshots were chosen for all three.

| Bundled original asset | SHA-256 |
| --- | --- |
| `weighted_model_v1_on_prod.json` | `1967f26f0d3e8b6470df3c410418b7ec1f110dba52a4ee74327b40de59f9f8e8` |
| `logistic_model_v1_on_prod.json` | `ca79023fbb675e8ddf822463f5d65d770ea11e212821e04be59daa997e47517b` |
| `svm_model_v1_on_prod.json` | `bb3338f44936d4cab4f93fbcf7a51dda270ea043541d166a4a111b31684c904a` |
| `svm_model_v1_on_prod.joblib` | `16ce11f8aa29cf8ffc6a0689eaa4f41655fb5b641623cb0c64742118333218e1` |

The original SVM bundle was inspected with scikit-learn 1.8.0. It contains a
binary `SVC` with the RBF kernel, gamma 0.1, classes `[0, 1]`, and 423 support
vectors with nine features. Its JSON metadata exactly matches the production
JSON. `svm_model_v1_on_prod.npz` exports its float64 support vectors,
dual coefficients, intercept, gamma, and classes. Runtime evaluates
`sum(alpha_i * exp(-gamma * ||x - support_i||^2)) + intercept`
and applies the saved Platt sigmoid. It does not unpickle the retained
original `.joblib` and does not need scikit-learn installed.

## Extraction behavior

The user's `--bypass-error` description maps to the source script's actual
`--bypass-refusal` flag. The package calls
`relaxed_params(..., bypass_refusal=True, force_pause_stats=True)`.
This removes duration, voiced-frame, sample-rate, clipping, silence,
loudness-normalization, and non-speech refusal gates, and attempts pause
statistics on short clips. The source zero-pads subframe audio and still
produces raw defaults in bypass mode; availability flags identify individual
missing features. If the extractor returns unavailable, the result has null
scores/verdict. Audio decoding errors remain errors. The wrapper rejects
empty decoded audio and nonfinite samples before extraction.

The exact source loader uses a 16 kHz metrics stream plus a synthetic stream
at `min(original_sample_rate, 48000)` Hz, preserving high-band information
and avoiding upsampling. Its stereo downmix is the source energy-preserving
rule with clipping fallback. The package keeps these choices; embeddings
may separately use their model's preferred audio representation.

Nine raw features are passed to each trained model in the saved order:
high-band entropy, high-band grid, jitter, shimmer, CPPS, breath/pause,
phase, modulation, and room tone. Raw defaults from the source are retained
when an individual feature is marked unavailable. No extra imputation or
refitting is performed. The `quality` object records per-feature
availability, reasons, acoustic metrics, calibration metadata, and the
source heuristic score and extraction confidence.

One source quirk is preserved: acoustic silence statistics skip five seconds
at each end. Short clips can therefore have `silence_ratio=1` and extraction
confidence zero despite voiced feature frames. This extraction confidence
is distinct from the three calibrated model risk scores and does not
suppress scoring in bypass-refusal mode.

## Classifier and verdict calculations

The weighted classifier interpolates each raw feature against its saved
isotonic calibration knots, clips extrapolation to the endpoint values,
applies the trained weights, and clips the aggregate to `[0, 1]`.
Logistic regression standardizes raw values with the saved training mean
and standard deviation, evaluates its stored coefficients and intercept,
and applies a sigmoid. The SVM uses its own saved standardization,
support vectors, and Platt coefficients. These are the calculations in
the source inference notebooks and `remote_inferencing` scripts.

The user-specified thresholds override rounded values in the artifacts:

| Score key | Model | Threshold |
| --- | --- | --- |
| `svm` | model_v1.2_svm | 0.5683 |
| `weighted` | model_v1 | 0.5262 |
| `logistic` | model_v1.1_logistic | 0.5828 |

The verdict is `True` if **any score is strictly greater** than its own
threshold. Equality returns `False` for that model. The reference inspection
notebook includes both `>=` spam counts and an all-model `<=` real-audio rule;
the explicit user request selects strict `>` here. An unavailable extraction
has null scores and null verdict, preventing a failure from becoming a
low-risk decision.

## Validation

The portable SVM was compared with the original production
`SVC.decision_function` plus its saved Platt calibration over 1,000
deterministic random feature vectors. Maximum absolute score difference was
`5.15e-14`. This is float64 summation variation, with no changed model or
probability calibration.

The deterministic 1.6-second harmonic audio fixture in
`tests/test_synthetic.py` was processed independently with the original
script's bypass-refusal pathway. All nine feature values exactly matched
the vendored pathway within the same runtime. NumPy 1.x versus 2.x arithmetic
shifts the fixture's modulation statistic by approximately `2e-5` relative;
the golden test allows this difference. Tests also verify independent model
score fixtures, threshold equality, the any-model rule, invalid features,
source defaults/availability for subframe audio, empty audio rejection, and
model-aware cache identity.

Synthetic extraction dependencies are NumPy, SciPy, SoundFile, librosa,
soxr, and the package's imageio-ffmpeg decoder. The vendored standalone
CLI's tqdm import is optional; package scoring does not use it.

An authentic audio smoke check used the local
`/Users/yash/Projects/experiments/speech-quality-scorer-test/audio/real_speech.wav`
(SHA-256 `03ef3557c2952c4bc3671d80a68262b420c891344ca2fc43ac5f9eb4e7844abb`).
It is a 14.84-second, 16 kHz mono WAV. In the package virtual environment,
all nine features and extraction confidence exactly matched the original
source's independent bypass-refusal calculation. Model scores were:

| Model | Risk score |
| --- | --- |
| SVM | 0.0011803103239756126 |
| Weighted | 0.3115511375868561 |
| Logistic | 0.0906677138080973 |

All were below their cutoffs, giving `predicted_synthetic_risk_verdict=False`.
These are model results for this smoke fixture; they are not a measured
accuracy claim. All nine synthetic tests passed in the package's Python
3.11 virtual environment.
