"""Benchmark batch-one inference for the five-frame model artifacts.

This measures model-call latency on the current host. It excludes audio I/O,
window extraction, context assembly, and overlap-add reconstruction. The result
must not be presented as target-device or end-to-end streaming latency.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import tensorflow as tf
import keras


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "saved_models"
TEST_DIR = PROJECT_ROOT / "processed_data" / "test"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
RESULTS_PATH = RESULTS_DIR / "benchmark_5frame.json"

FRAME_SIZE = 256
HOP_SIZE = 128
CONTEXT_FRAMES = 5
CENTER_INDEX = CONTEXT_FRAMES // 2
WARMUP_RUNS = 20
TIMED_RUNS = 300

MODEL_PATHS = {
    "MLP-5Frame-FP32": MODEL_DIR / "MLP_5frame_best.keras",
    "GRU-5Frame-FP32": MODEL_DIR / "GRU_5frame_best.keras",
    "TMLP-5Frame-FP32": MODEL_DIR / "TMLP_5frame_best.keras",
    "TMLP-5Frame-FP32-TFLite": MODEL_DIR / "TMLP_5frame_fp32.tflite",
    "TMLP-5Frame-PTQ-INT8": MODEL_DIR / "TMLP_5frame_PTQ_int8.tflite",
    "TMLP-5Frame-QAT-INT8": MODEL_DIR / "TMLP_5frame_QAT_int8.tflite",
}


def make_frames(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) < FRAME_SIZE:
        return np.empty((0, FRAME_SIZE), dtype=np.float32)
    return np.asarray(
        np.lib.stride_tricks.sliding_window_view(audio, FRAME_SIZE)[::HOP_SIZE],
        dtype=np.float32,
    )


def make_contexts(frames: np.ndarray) -> np.ndarray:
    count = len(frames)
    if count == 0:
        return np.empty((0, CONTEXT_FRAMES, FRAME_SIZE), dtype=np.float32)

    padded = np.pad(
        frames,
        ((CENTER_INDEX, CENTER_INDEX), (0, 0)),
        mode="edge",
    )
    return np.asarray(
        np.stack(
            [padded[i:i + count] for i in range(CONTEXT_FRAMES)],
            axis=1,
        ),
        dtype=np.float32,
    )


def get_benchmark_input() -> np.ndarray:
    """Use one real context from the held-out test set for all models."""
    test_files = sorted(TEST_DIR.glob("*.npz"))
    if not test_files:
        raise FileNotFoundError(f"No test .npz files found in {TEST_DIR}")

    with np.load(test_files[0]) as data:
        noisy = np.asarray(data["noisy_speech"], dtype=np.float32).reshape(-1)

    contexts = make_contexts(make_frames(noisy))
    if len(contexts) == 0:
        raise ValueError(f"First test recording is shorter than {FRAME_SIZE} samples")
    return contexts[:1].astype(np.float32, copy=False)


def latency_stats(call: Callable[[], Any]) -> dict[str, float]:
    for _ in range(WARMUP_RUNS):
        output = call()
        if hasattr(output, "numpy"):
            _ = output.numpy()

    timings_ms = np.empty(TIMED_RUNS, dtype=np.float64)
    for index in range(TIMED_RUNS):
        start = time.perf_counter()
        output = call()
        if hasattr(output, "numpy"):
            _ = output.numpy()
        timings_ms[index] = (time.perf_counter() - start) * 1000.0

    mean_ms = float(np.mean(timings_ms))
    median_ms = float(np.median(timings_ms))
    p95_ms = float(np.percentile(timings_ms, 95))
    p99_ms = float(np.percentile(timings_ms, 99))
    hop_ms = 1000.0 * HOP_SIZE / 16_000
    window_ms = 1000.0 * FRAME_SIZE / 16_000

    return {
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "p99_ms": p99_ms,
        "min_ms": float(np.min(timings_ms)),
        "max_ms": float(np.max(timings_ms)),
        "throughput_calls_per_second": 1000.0 / mean_ms if mean_ms > 0 else float("nan"),
        "median_over_hop_deadline": median_ms / hop_ms,
        "p95_over_hop_deadline": p95_ms / hop_ms,
        "median_over_window_duration": median_ms / window_ms,
    }


def benchmark_keras_model(
    model_path: Path,
    model_input: np.ndarray,
) -> dict[str, Any]:
    model = keras.models.load_model(model_path, compile=False)

    expected_shape = (CONTEXT_FRAMES, FRAME_SIZE)
    if tuple(model.input_shape[1:]) != expected_shape:
        raise ValueError(
            f"{model_path.name} input shape {model.input_shape}; "
            f"expected (None, {CONTEXT_FRAMES}, {FRAME_SIZE})"
        )

    tensor_input = tf.convert_to_tensor(model_input)
    eager_call = lambda: model(tensor_input, training=False)

    @tf.function(reduce_retracing=True)
    def graph_call(inputs):
        return model(inputs, training=False)

    graph_callable = lambda: graph_call(tensor_input)
    # Trace graph mode before timing.
    _ = graph_callable().numpy()

    result = {
        "artifact": str(model_path.relative_to(PROJECT_ROOT)),
        "size_bytes": int(model_path.stat().st_size),
        "size_mb": float(model_path.stat().st_size / (1024 ** 2)),
        "parameters": int(model.count_params()),
        "input_shape": list(model.input_shape),
        "eager": latency_stats(eager_call),
        "tf_function_graph": latency_stats(graph_callable),
    }

    del model
    keras.backend.clear_session()
    tf.keras.backend.clear_session()
    return result


def benchmark_tflite_model(
    model_path: Path,
    model_input: np.ndarray,
) -> dict[str, Any]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=2)
    input_info = interpreter.get_input_details()[0]
    interpreter.resize_tensor_input(
        input_info["index"],
        [1, CONTEXT_FRAMES, FRAME_SIZE],
        strict=False,
    )
    interpreter.allocate_tensors()

    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    input_dtype = input_info["dtype"]
    output_dtype = output_info["dtype"]
    input_scale, input_zero = input_info["quantization"]

    if np.issubdtype(input_dtype, np.integer):
        if input_scale <= 0:
            raise ValueError(f"Invalid input quantization scale in {model_path.name}")
        limits = np.iinfo(input_dtype)
        interpreter_input = np.clip(
            np.rint(model_input / input_scale + input_zero),
            limits.min,
            limits.max,
        ).astype(input_dtype)
    else:
        interpreter_input = model_input.astype(input_dtype, copy=False)

    def call() -> np.ndarray:
        interpreter.set_tensor(input_info["index"], interpreter_input)
        interpreter.invoke()
        return interpreter.get_tensor(output_info["index"])

    return {
        "artifact": str(model_path.relative_to(PROJECT_ROOT)),
        "size_bytes": int(model_path.stat().st_size),
        "size_mb": float(model_path.stat().st_size / (1024 ** 2)),
        "parameters": None,
        "input_shape": input_info["shape"].tolist(),
        "input_dtype": str(input_dtype),
        "output_dtype": str(output_dtype),
        "input_quantization": [float(input_scale), int(input_zero)],
        "output_quantization": [
            float(output_info["quantization"][0]),
            int(output_info["quantization"][1]),
        ],
        "tflite_batch1": latency_stats(call),
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_input = get_benchmark_input()

    results: dict[str, Any] = {
        "metadata": {
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
            "platform": platform.platform(),
            "input_shape": list(model_input.shape),
            "frame_size_samples": FRAME_SIZE,
            "hop_size_samples": HOP_SIZE,
            "warmup_runs": WARMUP_RUNS,
            "timed_runs": TIMED_RUNS,
            "batch_size": 1,
            "timing_scope": (
                "Model call plus output materialization. Excludes audio I/O, "
                "window/context construction, and overlap-add. Host benchmark only."
            ),
        },
        "models": {},
    }

    for name, model_path in MODEL_PATHS.items():
        if not model_path.is_file():
            print(f"Skipping {name}: missing {model_path.name}")
            continue

        print(f"Benchmarking {name} ...")
        try:
            if model_path.suffix.lower() == ".tflite":
                results["models"][name] = benchmark_tflite_model(
                    model_path,
                    model_input,
                )
            else:
                results["models"][name] = benchmark_keras_model(
                    model_path,
                    model_input,
                )
        except Exception as error:
            results["models"][name] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "artifact": str(model_path),
            }
            print(f"  Failed: {type(error).__name__}: {error}")

    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        json.dump(json_safe(results), file, indent=2, allow_nan=False)

    print(f"\nSaved benchmark results: {RESULTS_PATH}")
    for name, result in results["models"].items():
        if "status" in result:
            print(f"{name}: FAILED ({result['error']})")
            continue

        mode = "tflite_batch1" if "tflite_batch1" in result else "tf_function_graph"
        timing = result[mode]
        print(
            f"{name:27} median={timing['median_ms']:.3f} ms  "
            f"p95={timing['p95_ms']:.3f} ms  "
            f"size={result['size_mb']:.3f} MB  mode={mode}"
        )


if __name__ == "__main__":
    main()
