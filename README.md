# T-MLP Environmental Noise Cancellation

An experimental waveform speech-enhancement project comparing a five-frame MLP, bidirectional GRU, Temporal-MLP (T-MLP), and **TMLP-QAT**, the quantization-aware-trained INT8 version of the T-MLP.

> **Status:** Research prototype. Current results are preliminary and do not show reliable improvement over noisy input on speech intelligibility or SI-SDR. No earbud or other target-device deployment has been validated.

## Project goal

The project investigates whether a compact neural model can predict a clean speech frame from nearby noisy audio frames. It compares model quality, checkpoint size, and host-side inference latency. The intended edge-audio use case is motivation for the experiment, not a demonstrated deployment claim.

## Pipeline

LibriSpeech clean speech ─┐
                          ├─> mono, 16 kHz ─> SNR-controlled mixing
ESC-50 environmental noise┘                         │
                                                    ▼
                                    noisy/clean waveform pairs (.npz)
                                                    │
                                                    ▼
                                256-sample frames, 128-sample hop
                                                    │
                                                    ▼
                             five neighboring frames -> clean center frame
                                                    │
                           ┌────────────────────────┼──────────────────────┐
                           ▼                        ▼                      ▼
                       MLP-5Frame              GRU-5Frame             T-MLP-5Frame
                                                    │                      │
                                                    │           TMLP-QAT / PTQ INT8
                                                    ▼
                              overlap-add reconstruction and evaluation


## Data preparation

### Audio preprocessing

`data_pipeline/data_preprocessing.py` loads audio as `float32`, averages channels to mono, checks for empty/non-finite values, and resamples to 16 kHz with `scipy.signal.resample_poly`.

### Mixture generation

`data_pipeline/mixing.py` scales environmental noise to a requested SNR using whole-recording mean-square power, then adds it to clean speech. The dataset uses target SNRs of **−5, 0, +5, +10, and +15 dB**.

Noise longer than speech is cropped at a random offset. Noise shorter than speech is repeated. The current implementation does not clip or normalize the final sum; some mixtures can exceed `[-1, 1]`.

### Splits

`data_pipeline/dataset.py` separates LibriSpeech speakers approximately 80/10/10 for train/validation/test, then generates:

| Split | Mixtures | Target-SNR balance |
|---|---:|---:|
| Train | 800 | 160 per SNR |
| Validation | 100 | 20 per SNR |
| Test | 100 | 20 per SNR |

Each archive stores `noisy_speech`, `clean_speech`, source filenames, and target SNR. Speech speakers are split, but the same noise collection is available across splits. File selection is with replacement, so source recordings may appear in more than one mixture. The exact noise crop offset is not saved.

Raw audio and processed mixtures are excluded from Git by `.gitignore`. Obtain the source datasets separately and regenerate the processed data when needed.

## Five-frame task and models

The shared frame size is **256 samples (16 ms)** and the hop is **128 samples (8 ms)**. Each example contains five consecutive overlapping frames, with the middle clean frame as the target. The combined input context spans 768 samples, or 48 ms. Two later frames are available when predicting the center frame, so this setup uses future context and adds lookahead in a streaming system.

At recording boundaries, context construction repeats the first or last frame. Predicted center frames are joined with overlap-add, averaging values covered by multiple frames.

All models use MSE as the training loss, Adam with learning rate `0.001`, batch size 32, and up to 10 epochs. Checkpoints are selected using validation loss.

### MLP-5Frame

Input `(5, 256)` is flattened to 1,280 values, then passed through Dense(512), Dense(256), and a linear 256-sample output layer. This gives the MLP access to the full five-frame context.

### GRU-5Frame

Two bidirectional GRU layers with 64 units each process five time steps, each containing 256 waveform samples. The center-step representation predicts the clean center frame. Hidden state is used within each five-frame example and resets between examples.

### T-MLP-5Frame

Dense(64) projects each frame; the five projected frames are flattened and passed through Dense(128), Dropout(0.1), Dense(64), and a linear 256-sample output. Flattening before the later dense layers allows the model to combine information across the five frames.

### TMLP-QAT (quantization-aware training)

**TMLP-QAT** starts from the five-frame FP32 T-MLP weights, fine-tunes the model with fake quantization, and exports a full-integer TFLite model. The QAT notebook uses a legacy-Keras model. The recorded run used TensorFlow 2.22.0 and TFMOT 0.8.1; early stopping restored the best validation weights from epoch 2. The exported `TMLP_5frame_QAT_int8.tflite` model has INT8 input and output tensors. A separate post-training quantization (PTQ) export is also present.

## Evaluation

`evaluation/evaluation_all_models.ipynb` evaluates the three FP32 Keras models and the QAT INT8 TFLite model on the same 100 test recordings. STOI is called with the clean reference first and the estimate second. Metrics are computed per recording and then macro-averaged across recordings. Results are also grouped by input SNR.

Metrics:

- **MSE, RMSE, MAE:** waveform error; lower is better.
- **SI-SDR improvement:** enhanced SI-SDR minus noisy-input SI-SDR; positive means improvement under this metric.
- **STOI:** objective speech-intelligibility estimate; higher is better.

The evaluation artifacts are in `evaluation/results/`. The combined report is `evaluation_all_5frame.json`; separate per-model reports retain per-recording and per-SNR details.

### Current five-frame results

| Model | Parameters | File size | Mean MSE ↓ | Mean STOI ↑ | Mean SI-SDR improvement ↑ |
|---|---:|---:|---:|---:|---:|
| Noisy input baseline | — | — | 0.003262 | **0.8438** | 0 dB reference |
| MLP-5Frame-FP32 | 852,992 | 9.791 MB | 0.001667 | 0.6646 | −4.169 dB |
| GRU-5Frame-FP32 | 231,168 | 2.704 MB | **0.001323** | **0.7250** | **−1.846 dB** |
| TMLP-5Frame-FP32 | 82,432 | 0.980 MB | 0.001604 | 0.6506 | −4.506 dB |
| **TMLP-QAT (INT8)** | — | **0.086 MB** | 0.001586 | 0.6078 | −5.714 dB |

Although the models reduce mean MSE, each has lower mean STOI than the noisy input and negative mean SI-SDR improvement. GRU is strongest among these models on the reported aggregate quality metrics, but it still does not outperform the noisy baseline on mean STOI or SI-SDR improvement. The INT8 T-MLP is smallest, but its STOI and SI-SDR improvement are worse than the FP32 T-MLP. These findings do not demonstrate successful overall noise cancellation.

### SI-SDR improvement by input SNR

| Input SNR | MLP-5Frame | GRU-5Frame | T-MLP-5Frame | **TMLP-QAT INT8** |
|---:|---:|---:|---:|---:|
| −5 dB | −0.528 dB | **+1.603 dB** | −0.364 dB | −0.795 dB |
| 0 dB | +0.192 dB | **+2.333 dB** | +0.073 dB | −1.020 dB |
| +5 dB | −2.250 dB | **−0.469 dB** | −2.686 dB | −4.601 dB |
| +10 dB | −7.695 dB | **−5.076 dB** | −8.378 dB | −9.545 dB |
| +15 dB | −10.561 dB | **−7.620 dB** | −11.177 dB | −12.611 dB |

All models degrade SI-SDR at +5 dB and above in this run. This points to over-processing at higher input SNRs and is an area for follow-up work.

## Host-side latency benchmark

`evaluation/benchmark_diagnostic.py` benchmarks a batch-one context from a test recording, using 20 warmups and 300 timed runs. Keras models are measured in eager and `tf.function` graph modes; the table below shows graph-mode Keras and batch-one TFLite results from the saved benchmark JSON.

| Artifact | Mode | Median | p95 | File size |
|---|---|---:|---:|---:|
| MLP-5Frame-FP32 | `tf.function` | 1.046 ms | 2.004 ms | 9.791 MB |
| GRU-5Frame-FP32 | `tf.function` | 1.469 ms | 2.881 ms | 2.704 MB |
| TMLP-5Frame-FP32 | `tf.function` | 0.407 ms | 0.926 ms | 0.980 MB |
| TMLP-5Frame-FP32-TFLite | TFLite batch 1 | 0.013 ms | 0.020 ms | 0.318 MB |
| TMLP-5Frame-PTQ-INT8 | TFLite batch 1 | 0.009 ms | 0.013 ms | 0.095 MB |
| **TMLP-QAT INT8** | TFLite batch 1 | 0.009 ms | 0.014 ms | 0.086 MB |

The benchmark ran on Windows 10 with TensorFlow 2.21.0 and Keras 3.15.1, using CPU execution. It includes model calls and output materialization but excludes audio I/O, frame/context construction, input/output quantization conversion, and overlap-add. These are host measurements, not end-to-end streaming or target-device measurements. The results are in `evaluation/results/benchmark_5frame.json`.

## Run and reproduce

### Local data pipeline

From the project root, after placing the source audio under `data/speech/` and `data/noise/`:

```bash
python data_pipeline/inspect_data.py
python data_pipeline/dataset.py
python data_pipeline/check_amplitude.py
```

The model-training notebooks expect the project at `/content/drive/MyDrive/T-MLP` in Google Colab. Mount Drive and update that path if your folder differs. The QAT notebook requires `tf-keras` and `tensorflow-model-optimization`; set `TF_USE_LEGACY_KERAS=1` before importing TensorFlow in that runtime.

### Benchmark

From the repository root:

```bash
python evaluation/benchmark_diagnostic.py
```

The benchmark requires the five-frame saved models and processed test set. It writes `evaluation/results/benchmark_5frame.json`.

## Known limitations and next work

- Only 100 generated test mixtures are used, with 20 at each SNR; repeated source recordings and overlapping frames are not independent samples.
- Noise sources are not held out by split, so unseen-noise generalization has not been established.
- The mixture code does not clip or normalize after noise addition; some amplitudes can exceed `[-1, 1]`.
- MSE training does not ensure intelligibility improvement. Listening tests and losses that better reflect perceptual or spectral quality are needed.
- All four current enhanced outputs score below the noisy baseline on mean STOI; all mean SI-SDR improvements are negative.
- The QAT representative set uses a limited number of contexts from the first training files rather than a documented SNR-stratified calibration set.
- QAT quality is worse than the FP32 T-MLP on mean STOI and SI-SDR improvement in the current test run.
- **TMLP-QAT** is the quantized T-MLP model; its current evaluation does not show better enhancement quality than the noisy baseline.
- The test set has already been used for repeated diagnostics and comparisons; future model selection should use validation data and treat a new held-out test set as the final check.
- No listening study, target-device latency, power, or runtime-memory validation is reported.

Recommended next work is to improve the FP32 enhancement behavior first, including preserving already-clean speech, then repeat QAT on a stronger FP32 checkpoint and evaluate a new held-out test set.

## Repository contents

data_pipeline/                 Preprocessing, mixing, generation, inspection
models/                        Colab training and evaluation notebooks
saved_models/                  Five-frame FP32 and TFLite checkpoints
evaluation/evaluation_all_models.ipynb
                               Unified five-frame quality evaluation
evaluation/benchmark_diagnostic.py
                               Host-side five-frame latency benchmark
evaluation/results/            Combined and per-model JSON reports


Raw and processed datasets are excluded by `.gitignore`. Model artifacts are currently not ignored; check their size and repository policy before pushing them to GitHub.

## Datasets and license

The experiments use LibriSpeech for clean speech and ESC-50 for environmental sounds. Follow each dataset’s terms when obtaining or redistributing audio. This repository does not specify a project license; add one if you intend to grant permission to reuse the code.
