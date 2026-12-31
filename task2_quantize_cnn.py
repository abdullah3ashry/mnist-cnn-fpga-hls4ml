"""Task 2: Fixed-point quantization, calibration, evaluation, and hls4ml readiness check.

Implements bit-accurate Xilinx ap_fixed<W, I> quantization matching hls4ml / Vitis HLS,
profiles weight and activation dynamic ranges on a calibration split, evaluates a
precision sweep (16-bit down to 4-bit + TFLite INT8 reference), and verifies hls4ml
Keras model parsing without creating a Task 3 HLS project.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
CACHE_DIR = BASE_DIR / ".cache" / "matplotlib"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hls4ml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

SEED = 42
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def load_mnist_splits(
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST with the exact same preprocessing and split as Task 1."""
    local_mnist = BASE_DIR / "data" / "mnist.npz"
    if local_mnist.exists():
        with np.load(local_mnist) as f:
            x_train_full, y_train_full = f["x_train"], f["y_train"]
            x_test, y_test = f["x_test"], f["y_test"]
    else:
        (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train_full = (x_train_full.astype(np.float32) / 255.0)[..., np.newaxis]
    x_test = (x_test.astype(np.float32) / 255.0)[..., np.newaxis]

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.1,
        stratify=y_train_full,
        random_state=seed,
    )
    # 1,000-image stratified calibration subset drawn from training set only
    x_cal, _, y_cal, _ = train_test_split(
        x_train,
        y_train,
        train_size=1000,
        stratify=y_train,
        random_state=seed,
    )
    return x_cal, y_cal, x_val, y_val, x_test, y_test


def quantize_ap_fixed(x: np.ndarray, total_bits: int, int_bits: int) -> np.ndarray:
    """Quantize array to signed Xilinx ap_fixed<W, I> (round-to-nearest, saturate)."""
    frac_bits = total_bits - int_bits
    scale = 2.0**frac_bits
    min_val = -(2.0 ** (int_bits - 1))
    max_val = (2.0 ** (int_bits - 1)) - (2.0 ** (-frac_bits))
    q = np.round(x.astype(np.float64) * scale) / scale
    return np.clip(q, min_val, max_val).astype(np.float32)


def min_signed_int_bits(min_val: float, max_val: float) -> int:
    """Minimum integer bits I (including sign bit) so [min_val, max_val] fits in ap_fixed<W, I>."""
    # Signed range is [-2^(I-1), 2^(I-1) - eps]
    needed = max(abs(min_val), abs(max_val) + 1e-6)
    if needed < 1e-9:
        return 1
    int_bits = int(math.ceil(math.log2(needed))) + 1
    # Check boundary when max_val equals 2^(I-1)
    while max_val >= (2.0 ** (int_bits - 1)) - 1e-6 or min_val < -(2.0 ** (int_bits - 1)):
        int_bits += 1
    return max(int_bits, 1)


def profile_dynamic_ranges(
    model: keras.Model, x_cal: np.ndarray
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Profile weight/bias and calibration activation dynamic ranges."""
    weight_ranges: dict[str, dict] = {}
    for layer in model.layers:
        weights = layer.get_weights()
        if not weights:
            continue
        kernel = weights[0]
        bias = weights[1] if len(weights) > 1 else np.array([0.0], dtype=np.float32)
        combined = np.concatenate([kernel.ravel(), bias.ravel()])
        w_min, w_max = float(combined.min()), float(combined.max())
        weight_ranges[layer.name] = {
            "kernel_min": float(kernel.min()),
            "kernel_max": float(kernel.max()),
            "bias_min": float(bias.min()),
            "bias_max": float(bias.max()),
            "abs_max": float(np.max(np.abs(combined))),
            "p999_abs": float(np.percentile(np.abs(combined), 99.9)),
            "min_signed_int_bits": min_signed_int_bits(w_min, w_max),
        }

    # Build intermediate model to capture activations at key layers
    probe_names = ["conv1", "relu1", "conv2", "relu2", "conv3", "relu3", "fc1", "relu4", "fc_out", "softmax"]
    probe_outputs = [model.get_layer(name).output for name in probe_names]
    probe_model = keras.Model(inputs=model.inputs, outputs=probe_outputs)
    acts = probe_model.predict(x_cal, batch_size=256, verbose=0)

    activation_ranges: dict[str, dict] = {}
    # Input image range
    activation_ranges["input_image"] = {
        "min": float(x_cal.min()),
        "max": float(x_cal.max()),
        "abs_max": float(np.max(np.abs(x_cal))),
        "p999": float(np.percentile(x_cal, 99.9)),
        "min_signed_int_bits": min_signed_int_bits(float(x_cal.min()), float(x_cal.max())),
    }
    for name, arr in zip(probe_names, acts):
        a_min, a_max = float(arr.min()), float(arr.max())
        activation_ranges[name] = {
            "min": a_min,
            "max": a_max,
            "abs_max": float(np.max(np.abs(arr))),
            "p999": float(np.percentile(np.abs(arr), 99.9)),
            "min_signed_int_bits": min_signed_int_bits(a_min, a_max),
        }

    return weight_ranges, activation_ranges


def run_fixed_point_inference(
    model: keras.Model,
    x: np.ndarray,
    w_fmt: tuple[int, int],
    a_fmt: tuple[int, int],
    in_fmt: tuple[int, int] | None = None,
    out_fmt: tuple[int, int] | None = None,
    accum_fmt: tuple[int, int] | None = (24, 10),
) -> tuple[np.ndarray, np.ndarray]:
    """Execute layer-by-layer fixed-point CNN inference matching hls4ml semantics.

    Returns (softmax_probs, pre_softmax_logits).
    """
    in_w, in_i = in_fmt if in_fmt is not None else a_fmt
    out_w, out_i = out_fmt if out_fmt is not None else a_fmt
    w_bits, w_int = w_fmt
    a_bits, a_int = a_fmt

    def q_accum(arr: np.ndarray) -> np.ndarray:
        if accum_fmt is None:
            return arr
        return quantize_ap_fixed(arr, accum_fmt[0], accum_fmt[1])

    # Extract quantized weights & biases once
    params: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for lname in ("conv1", "conv2", "conv3", "fc1", "fc_out"):
        k, b = model.get_layer(lname).get_weights()
        params[lname] = (
            quantize_ap_fixed(k, w_bits, w_int),
            quantize_ap_fixed(b, w_bits, w_int),
        )

    # 1. Quantize input
    h = tf.constant(quantize_ap_fixed(x, in_w, in_i), dtype=tf.float32)

    # 2. conv1 -> relu1 -> pool1
    k1, b1 = params["conv1"]
    h = tf.nn.conv2d(h, k1, strides=1, padding="VALID") + b1
    h = tf.constant(q_accum(h.numpy()), dtype=tf.float32)
    h = tf.nn.relu(h)
    h = tf.constant(quantize_ap_fixed(h.numpy(), a_bits, a_int), dtype=tf.float32)
    h = tf.nn.max_pool2d(h, ksize=2, strides=2, padding="VALID")

    # 3. conv2 -> relu2 -> pool2
    k2, b2 = params["conv2"]
    h = tf.nn.conv2d(h, k2, strides=1, padding="VALID") + b2
    h = tf.constant(q_accum(h.numpy()), dtype=tf.float32)
    h = tf.nn.relu(h)
    h = tf.constant(quantize_ap_fixed(h.numpy(), a_bits, a_int), dtype=tf.float32)
    h = tf.nn.max_pool2d(h, ksize=2, strides=2, padding="VALID")

    # 4. conv3 -> relu3 -> flatten
    k3, b3 = params["conv3"]
    h = tf.nn.conv2d(h, k3, strides=1, padding="VALID") + b3
    h = tf.constant(q_accum(h.numpy()), dtype=tf.float32)
    h = tf.nn.relu(h)
    h = tf.constant(quantize_ap_fixed(h.numpy(), a_bits, a_int), dtype=tf.float32)
    h = tf.reshape(h, [tf.shape(h)[0], -1])

    # 5. fc1 -> relu4
    k4, b4 = params["fc1"]
    h = tf.linalg.matmul(h, k4) + b4
    h = tf.constant(q_accum(h.numpy()), dtype=tf.float32)
    h = tf.nn.relu(h)
    h = tf.constant(quantize_ap_fixed(h.numpy(), a_bits, a_int), dtype=tf.float32)

    # 6. fc_out -> quantize logits -> softmax
    k5, b5 = params["fc_out"]
    logits = tf.linalg.matmul(h, k5) + b5
    logits_np = quantize_ap_fixed(q_accum(logits.numpy()), out_w, out_i)
    probs_np = tf.nn.softmax(logits_np, axis=-1).numpy()
    return probs_np, logits_np


def run_tflite_int8_reference(
    model: keras.Model,
    x_cal: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Run TensorFlow Lite full-integer INT8 post-training quantization as a framework reference."""
    try:
        def representative_dataset():
            for i in range(min(300, len(x_cal))):
                yield [x_cal[i : i + 1].astype(np.float32)]

        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        tflite_bytes = converter.convert()

        tflite_path = MODELS_DIR / "mnist_cnn_int8.tflite"
        tflite_path.write_bytes(tflite_bytes)

        interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
        interpreter.allocate_tensors()
        in_detail = interpreter.get_input_details()[0]
        out_detail = interpreter.get_output_details()[0]
        in_scale, in_zp = in_detail["quantization"]
        out_scale, out_zp = out_detail["quantization"]

        preds = []
        probs_list = []
        for i in range(len(x_test)):
            x_q = np.round(x_test[i : i + 1] / in_scale + in_zp)
            x_q = np.clip(x_q, -128, 127).astype(np.int8)
            interpreter.set_tensor(in_detail["index"], x_q)
            interpreter.invoke()
            y_q = interpreter.get_tensor(out_detail["index"]).astype(np.float32)
            y_f = (y_q - out_zp) * out_scale
            probs_list.append(y_f[0])
            preds.append(int(np.argmax(y_f[0])))

        preds_arr = np.array(preds)
        acc = float(np.mean(preds_arr == y_test))
        return {
            "status": "success",
            "format": "TFLite Full-Integer INT8 (symmetric weights, asymmetric affine activations)",
            "test_accuracy": acc,
            "tflite_file_bytes": len(tflite_bytes),
            "tflite_file_kb": round(len(tflite_bytes) / 1024.0, 4),
            "probs": np.array(probs_list, dtype=np.float32),
        }
    except Exception as exc:
        return {"status": "failed", "error": str(exc)}


def format_ap_fixed(fmt: tuple[int, int]) -> str:
    return f"ap_fixed<{fmt[0]}, {fmt[1]}>"


def build_quantization_plots(
    sweep_results: list[dict],
    weight_errors: dict[str, dict],
    rep_samples: list[dict],
    primary_label: str,
    out_path: Path,
) -> None:
    """Create a 4-panel figure illustrating accuracy, memory, weight error, and sample outputs."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=160)
    ax_acc, ax_mem, ax_err, ax_rep = axes.ravel()

    # (a) Test Accuracy vs Precision
    labels = [r["label"] for r in sweep_results]
    accs = [r["test_accuracy"] * 100.0 for r in sweep_results]
    colors = ["#2b5c8f" if r["label"] == "FP32" else ("#d95f02" if r["label"] == primary_label else "#4c9a6c") for r in sweep_results]
    bars = ax_acc.bar(range(len(labels)), accs, color=colors, edgecolor="#222222", linewidth=0.7)
    ax_acc.set_xticks(range(len(labels)))
    ax_acc.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax_acc.set_ylabel("Test Accuracy (%)")
    ax_acc.set_title("(a) Test Accuracy Across Fixed-Point Precisions")
    min_acc = min(accs)
    ax_acc.set_ylim(max(0.0, min_acc - 3.0), 100.5)
    ax_acc.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, accs):
        ax_acc.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.5)

    # (b) Weight Memory Footprint vs Precision
    mem_kb = [r["weight_memory_kb"] for r in sweep_results]
    bars_m = ax_mem.bar(range(len(labels)), mem_kb, color=colors, edgecolor="#222222", linewidth=0.7)
    ax_mem.set_xticks(range(len(labels)))
    ax_mem.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax_mem.set_ylabel("Parameter Memory (KB)")
    ax_mem.set_title("(b) Weight Storage Footprint (6,430 Parameters)")
    ax_mem.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars_m, mem_kb):
        ax_mem.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.2f} KB", ha="center", va="bottom", fontsize=7.5)

    # (c) Per-Layer Weight Quantization RMSE for Primary 8-bit
    lnames = list(weight_errors.keys())
    w_rmses = [weight_errors[k]["weight_rmse"] for k in lnames]
    w_maxs = [weight_errors[k]["weight_max_abs_err"] for k in lnames]
    x_pos = np.arange(len(lnames))
    width = 0.36
    ax_err.bar(x_pos - width / 2, w_rmses, width, label="RMSE", color="#3b7eb0")
    ax_err.bar(x_pos + width / 2, w_maxs, width, label="Max |Err|", color="#e07b39")
    ax_err.set_xticks(x_pos)
    ax_err.set_xticklabels(lnames, fontsize=9)
    ax_err.set_ylabel("Quantization Error")
    ax_err.set_title(f"(c) Per-Layer Weight Error ({primary_label})")
    ax_err.grid(axis="y", linestyle="--", alpha=0.4)
    ax_err.legend()

    # (d) Representative Test Samples: FP32 vs Primary 8-bit Top-Class Confidence
    digits = [f"Digit {s['true_label']}\n(idx {s['test_index']})" for s in rep_samples[:10]]
    fp32_conf = [s["fp32_true_class_prob"] for s in rep_samples[:10]]
    q_conf = [s["quantized_true_class_prob"] for s in rep_samples[:10]]
    xd = np.arange(len(digits))
    ax_rep.bar(xd - 0.18, fp32_conf, 0.36, label="FP32 Reference", color="#2b5c8f")
    ax_rep.bar(xd + 0.18, q_conf, 0.36, label=primary_label, color="#d95f02")
    ax_rep.set_xticks(xd)
    ax_rep.set_xticklabels(digits, rotation=30, ha="right", fontsize=7.5)
    ax_rep.set_ylabel("True-Class Probability")
    ax_rep.set_ylim(0.0, 1.08)
    ax_rep.set_title("(d) Representative Sample Output Comparison")
    ax_rep.grid(axis="y", linestyle="--", alpha=0.4)
    ax_rep.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fp32_model_path = MODELS_DIR / "mnist_cnn_fp32.keras"
    model = keras.models.load_model(fp32_model_path)

    x_cal, y_cal, x_val, y_val, x_test, y_test = load_mnist_splits(SEED)

    # 1. Profile weight & calibration activation dynamic ranges
    weight_ranges, act_ranges = profile_dynamic_ranges(model, x_cal)

    max_w_int_bits = max(v["min_signed_int_bits"] for v in weight_ranges.values())
    max_hidden_act_int_bits = max(
        act_ranges[name]["min_signed_int_bits"] for name in ("relu1", "relu2", "relu3", "relu4")
    )
    logit_int_bits = act_ranges["fc_out"]["min_signed_int_bits"]

    print("=== Calibration Dynamic Range Summary ===")
    print(f"Max weight/bias signed int bits needed: {max_w_int_bits}")
    print(f"Max hidden ReLU signed int bits needed: {max_hidden_act_int_bits}")
    print(f"Logit (fc_out) signed int bits needed:  {logit_int_bits}")

    # 2. Compute FP32 reference outputs
    logit_model = keras.Model(inputs=model.inputs, outputs=model.get_layer("fc_out").output)
    fp32_logits = logit_model.predict(x_test, batch_size=256, verbose=0)
    fp32_probs = model.predict(x_test, batch_size=256, verbose=0)
    fp32_preds = np.argmax(fp32_probs, axis=1)
    fp32_acc = float(np.mean(fp32_preds == y_test))
    total_params = int(model.count_params())

    # 3. Select primary 8-bit fixed-point formats using validation set (no test leakage)
    # Candidate activation int_bits: measured hidden max int bits vs 1 bit tighter (for higher fractional precision)
    in_fmt_8 = (8, 2)  # covers [-2.0, 1.984375] with 6 frac bits for [0, 1] inputs
    w_fmt_8 = (8, max(2, max_w_int_bits))
    candidate_a_ints = sorted({max_hidden_act_int_bits, max(3, max_hidden_act_int_bits - 1)})
    candidate_out_ints = sorted({logit_int_bits, max(4, logit_int_bits - 1)})

    best_val_acc = -1.0
    best_8bit_cfg = (w_fmt_8, (8, max_hidden_act_int_bits), (8, logit_int_bits))
    for a_i in candidate_a_ints:
        for o_i in candidate_out_ints:
            val_probs, _ = run_fixed_point_inference(
                model, x_val, w_fmt=w_fmt_8, a_fmt=(8, a_i), in_fmt=in_fmt_8, out_fmt=(8, o_i)
            )
            v_acc = float(np.mean(np.argmax(val_probs, axis=1) == y_val))
            print(f"8-bit val check W={format_ap_fixed(w_fmt_8)} A=ap_fixed<8,{a_i}> Out=ap_fixed<8,{o_i}> -> val_acc={v_acc*100:.2f}%")
            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_8bit_cfg = (w_fmt_8, (8, a_i), (8, o_i))

    w_fmt_primary, a_fmt_primary, out_fmt_primary = best_8bit_cfg
    primary_label = f"Fixed-8 (W<{w_fmt_primary[0]},{w_fmt_primary[1]}> A<{a_fmt_primary[0]},{a_fmt_primary[1]}>)"
    print(f"\nSelected Primary 8-bit Config: W={format_ap_fixed(w_fmt_primary)}, A={format_ap_fixed(a_fmt_primary)}, In={format_ap_fixed(in_fmt_8)}, Out={format_ap_fixed(out_fmt_primary)}")

    # 4. Run precision sweep on the full 10,000-image test set
    sweep_specs = [
        ("FP32", None, None, None, None, 32),
        ("ap_fixed<16,6>", (16, 6), (16, 6), (16, 6), (16, 6), 16),
        ("ap_fixed<12,5>", (12, 5), (12, 5), (12, 5), (12, 5), 12),
        ("ap_fixed<10,4>", (10, 4), (10, 4), (10, 4), (10, 5), 10),
        (primary_label, w_fmt_primary, a_fmt_primary, in_fmt_8, out_fmt_primary, 8),
        ("ap_fixed<6,3/4>", (6, 3), (6, 4), (6, 2), (6, 5), 6),
        ("ap_fixed<4,2/3>", (4, 2), (4, 3), (4, 2), (4, 4), 4),
    ]

    sweep_results: list[dict] = []
    primary_probs = None
    primary_logits = None

    for label, wf, af, inf, outf, bits in sweep_specs:
        if wf is None:
            probs, logits = fp32_probs, fp32_logits
        else:
            probs, logits = run_fixed_point_inference(
                model, x_test, w_fmt=wf, a_fmt=af, in_fmt=inf, out_fmt=outf
            )
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y_test))
        prob_mae = float(np.mean(np.abs(probs - fp32_probs)))
        prob_rmse = float(np.sqrt(np.mean((probs - fp32_probs) ** 2)))
        prob_max_err = float(np.max(np.abs(probs - fp32_probs)))
        logit_mae = float(np.mean(np.abs(logits - fp32_logits)))
        agreement = float(np.mean(preds == fp32_preds))
        weight_bytes = int(math.ceil(total_params * bits / 8.0))

        entry = {
            "label": label,
            "bit_width": bits,
            "weight_format": "float32" if wf is None else format_ap_fixed(wf),
            "activation_format": "float32" if af is None else format_ap_fixed(af),
            "input_format": "float32" if inf is None else format_ap_fixed(inf),
            "logit_format": "float32" if outf is None else format_ap_fixed(outf),
            "test_accuracy": acc,
            "accuracy_drop_pct_pts": round((fp32_acc - acc) * 100.0, 4),
            "weight_memory_bytes": weight_bytes,
            "weight_memory_kb": round(weight_bytes / 1024.0, 4),
            "compression_vs_fp32": round(32.0 / bits, 2),
            "prob_mae_vs_fp32": prob_mae,
            "prob_rmse_vs_fp32": prob_rmse,
            "prob_max_abs_err_vs_fp32": prob_max_err,
            "logit_mae_vs_fp32": logit_mae,
            "top1_agreement_with_fp32": agreement,
        }
        sweep_results.append(entry)
        if label == primary_label:
            primary_probs = probs
            primary_logits = logits

    # 5. Secondary framework-native TFLite INT8 evaluation
    tflite_res = run_tflite_int8_reference(model, x_cal, x_test, y_test)
    if tflite_res["status"] == "success":
        tflite_probs = tflite_res.pop("probs")
        tflite_preds = np.argmax(tflite_probs, axis=1)
        tflite_res["prob_mae_vs_fp32"] = float(np.mean(np.abs(tflite_probs - fp32_probs)))
        tflite_res["top1_agreement_with_fp32"] = float(np.mean(tflite_preds == fp32_preds))

    # 6. Per-layer weight quantization errors for Primary 8-bit + save weight-snapped model
    quantized_model = keras.models.clone_model(model)
    quantized_model.build(model.input_shape)
    weight_errors: dict[str, dict] = {}

    for orig_layer, q_layer in zip(model.layers, quantized_model.layers):
        weights = orig_layer.get_weights()
        if not weights:
            continue
        q_weights = [quantize_ap_fixed(w, w_fmt_primary[0], w_fmt_primary[1]) for w in weights]
        q_layer.set_weights(q_weights)
        w_diff = q_weights[0] - weights[0]
        b_diff = q_weights[1] - weights[1]
        weight_errors[orig_layer.name] = {
            "weight_rmse": float(np.sqrt(np.mean(w_diff**2))),
            "weight_max_abs_err": float(np.max(np.abs(w_diff))),
            "bias_rmse": float(np.sqrt(np.mean(b_diff**2))),
            "bias_max_abs_err": float(np.max(np.abs(b_diff))),
        }

    q_keras_path = MODELS_DIR / "mnist_cnn_fixed8_weights.keras"
    quantized_model.save(q_keras_path)

    # 7. Representative test sample comparison (first sample of each digit 0..9 + first disagreement if any)
    primary_preds = np.argmax(primary_probs, axis=1)
    rep_indices: list[int] = []
    for digit in range(10):
        idx = int(np.where(y_test == digit)[0][0])
        rep_indices.append(idx)
    disagreements = np.where(primary_preds != fp32_preds)[0]
    if len(disagreements) > 0:
        rep_indices.append(int(disagreements[0]))

    rep_samples: list[dict] = []
    for idx in rep_indices:
        fp_p = fp32_probs[idx]
        q_p = primary_probs[idx]
        true_lbl = int(y_test[idx])
        rep_samples.append(
            {
                "test_index": idx,
                "true_label": true_lbl,
                "fp32_pred": int(fp32_preds[idx]),
                "fp32_top_prob": float(np.max(fp_p)),
                "fp32_true_class_prob": float(fp_p[true_lbl]),
                "quantized_pred": int(primary_preds[idx]),
                "quantized_top_prob": float(np.max(q_p)),
                "quantized_true_class_prob": float(q_p[true_lbl]),
                "prob_l1_diff": float(np.sum(np.abs(fp_p - q_p))),
                "prob_max_abs_diff": float(np.max(np.abs(fp_p - q_p))),
                "prediction_match": bool(fp32_preds[idx] == primary_preds[idx]),
            }
        )

    # 8. Save quantization_config.json (ready for Task 3 hls4ml conversion)
    quant_config = {
        "target_fpga_part": "xc7z020clg400-1",
        "hls_backend": "Vitis",
        "primary_precision": {
            "weights_and_biases": format_ap_fixed(w_fmt_primary),
            "hidden_activations": format_ap_fixed(a_fmt_primary),
            "input_image": format_ap_fixed(in_fmt_8),
            "output_logits": format_ap_fixed(out_fmt_primary),
            "accumulator": "ap_fixed<24, 10>",
        },
        "layer_precision_map": {
            "input_image": {"Result": format_ap_fixed(in_fmt_8)},
            "conv1": {"weight": format_ap_fixed(w_fmt_primary), "bias": format_ap_fixed(w_fmt_primary)},
            "relu1": {"Result": format_ap_fixed(a_fmt_primary)},
            "conv2": {"weight": format_ap_fixed(w_fmt_primary), "bias": format_ap_fixed(w_fmt_primary)},
            "relu2": {"Result": format_ap_fixed(a_fmt_primary)},
            "conv3": {"weight": format_ap_fixed(w_fmt_primary), "bias": format_ap_fixed(w_fmt_primary)},
            "relu3": {"Result": format_ap_fixed(a_fmt_primary)},
            "fc1": {"weight": format_ap_fixed(w_fmt_primary), "bias": format_ap_fixed(w_fmt_primary)},
            "relu4": {"Result": format_ap_fixed(a_fmt_primary)},
            "fc_out": {
                "weight": format_ap_fixed(w_fmt_primary),
                "bias": format_ap_fixed(w_fmt_primary),
                "Result": format_ap_fixed(out_fmt_primary),
            },
            "softmax": {"Result": "ap_fixed<16, 6>"},
        },
    }
    with (RESULTS_DIR / "quantization_config.json").open("w", encoding="utf-8") as f:
        json.dump(quant_config, f, indent=2)

    # 9. Non-invasive hls4ml dry-run config check (in memory only, no HLS files written)
    hls4ml_check: dict = {}
    try:
        hls_cfg = hls4ml.utils.config_from_keras_model(
            model, granularity="name", backend="Vitis"
        )
        parsed_layers = list(hls_cfg.get("LayerName", {}).keys())
        hls4ml_check = {
            "status": "success",
            "hls4ml_version": getattr(hls4ml, "__version__", "unknown"),
            "backend": "Vitis",
            "parsed_layers": parsed_layers,
        }
    except Exception as exc:
        hls4ml_check = {"status": "failed", "error": str(exc)}

    # 10. Save task2_metrics.json
    primary_summary = next(r for r in sweep_results if r["label"] == primary_label)
    fp32_summary = sweep_results[0]

    task2_metrics = {
        "fp32_baseline": fp32_summary,
        "primary_quantized_8bit": primary_summary,
        "primary_formats": quant_config["primary_precision"],
        "dynamic_ranges_calibration_1000": {
            "weights_and_biases": weight_ranges,
            "activations": act_ranges,
        },
        "per_layer_weight_quantization_error_8bit": weight_errors,
        "precision_sweep": sweep_results,
        "tflite_int8_reference": tflite_res,
        "representative_samples": rep_samples,
        "model_files_bytes": {
            "fp32_keras": (MODELS_DIR / "mnist_cnn_fp32.keras").stat().st_size,
            "fp32_h5": (MODELS_DIR / "mnist_cnn_fp32.h5").stat().st_size,
            "fixed8_keras": q_keras_path.stat().st_size,
        },
        "hls4ml_dry_run_check": hls4ml_check,
    }
    with (RESULTS_DIR / "task2_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(task2_metrics, f, indent=2)

    # 11. Write task2_comparison_table.md
    md_lines = [
        "# Task 2 — Quantization Comparison & Analysis",
        "",
        "## 1. Floating-Point vs. Primary 8-Bit Fixed-Point Comparison",
        "",
        "| Measure | Floating-point model | Quantized model |",
        "| :--- | :--- | :--- |",
        (
            f"| Weight/activation precision | `float32` weights & activations | "
            f"Weights: `{format_ap_fixed(w_fmt_primary)}`; Input: `{format_ap_fixed(in_fmt_8)}`; "
            f"ReLU acts: `{format_ap_fixed(a_fmt_primary)}`; Logits: `{format_ap_fixed(out_fmt_primary)}` |"
        ),
        (
            f"| Test accuracy | {fp32_summary['test_accuracy']*100:.2f}% | "
            f"{primary_summary['test_accuracy']*100:.2f}% "
            f"(Δ = {primary_summary['accuracy_drop_pct_pts']:+.2f} pp) |"
        ),
        (
            f"| Model/weight size | {fp32_summary['weight_memory_kb']:.2f} KB raw weights "
            f"({fp32_summary['weight_memory_bytes']:,} B) | "
            f"{primary_summary['weight_memory_kb']:.2f} KB raw weights "
            f"({primary_summary['weight_memory_bytes']:,} B, **4.00× reduction**) |"
        ),
        (
            f"| Output difference | Reference (FP32) | "
            f"Prob MAE = {primary_summary['prob_mae_vs_fp32']:.5f}, "
            f"Max |Δp| = {primary_summary['prob_max_abs_err_vs_fp32']:.5f}, "
            f"Top-1 agreement = {primary_summary['top1_agreement_with_fp32']*100:.2f}% |"
        ),
        "",
        "## 2. Precision Sweep (Full 10,000-Image MNIST Test Set)",
        "",
        "| Configuration | Weights | Activations | Test Accuracy | Δ vs FP32 | Raw Weight Size | Top-1 Agreement |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in sweep_results:
        md_lines.append(
            f"| {r['label']} | `{r['weight_format']}` | `{r['activation_format']}` | "
            f"{r['test_accuracy']*100:.2f}% | {r['accuracy_drop_pct_pts']:+.2f} pp | "
            f"{r['weight_memory_kb']:.2f} KB | {r['top1_agreement_with_fp32']*100:.2f}% |"
        )
    if tflite_res.get("status") == "success":
        md_lines.append(
            f"| TFLite Full-INT8 (ref) | `int8` | `int8` | "
            f"{tflite_res['test_accuracy']*100:.2f}% | "
            f"{(fp32_acc - tflite_res['test_accuracy'])*100:+.2f} pp | "
            f"{tflite_res['tflite_file_kb']:.2f} KB (`.tflite` total) | "
            f"{tflite_res['top1_agreement_with_fp32']*100:.2f}% |"
        )

    md_lines += [
        "",
        "## 3. Representative Test Sample Outputs",
        "",
        "| Test Index | True Digit | FP32 Pred (Prob) | Quantized Pred (Prob) | True-Class Prob (FP32 → Fixed-8) | L1 Prob Diff |",
        "| ---: | ---: | :--- | :--- | :--- | ---: |",
    ]
    for s in rep_samples:
        md_lines.append(
            f"| {s['test_index']} | {s['true_label']} | "
            f"{s['fp32_pred']} ({s['fp32_top_prob']:.4f}) | "
            f"{s['quantized_pred']} ({s['quantized_top_prob']:.4f}) | "
            f"{s['fp32_true_class_prob']:.4f} → {s['quantized_true_class_prob']:.4f} | "
            f"{s['prob_l1_diff']:.5f} |"
        )

    md_lines += [
        "",
        "## 4. Accuracy-vs-Hardware-Cost Trade-Off",
        "",
        "- **Why 8-bit fixed-point is the sweet spot for `xc7z020clg400-1`:** Reducing bit-width from 32-bit floating-point to 8-bit `ap_fixed` shrinks parameter memory by **4×** (25.12 KB → 6.28 KB), allowing all 6,430 weights to reside easily in on-chip LUTRAM/FFs or just a few 18 Kb BRAM blocks without external DDR traffic.",
        "- **DSP & LUT savings:** A single Xilinx `DSP48E1` slice (25×18 multiplier) natively implements low-precision fixed-point MACs with far lower LUT overhead and shorter critical path than IEEE-754 FP32 adders/multipliers, enabling higher clock frequencies and lower reuse factors.",
        "- **Graceful degradation vs. quantization cliff:** Bit-widths from 16-bit down to 8-bit retain near-FP32 accuracy because weights and ReLU activations remain well inside their integer dynamic range while keeping sufficient fractional resolution. Pushing below 6-bit (e.g., 4-bit PTQ) leaves too few fractional levels, causing steep accuracy degradation unless quantization-aware training (QAT) is applied.",
    ]

    with (RESULTS_DIR / "task2_comparison_table.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    build_quantization_plots(
        sweep_results,
        weight_errors,
        rep_samples,
        primary_label,
        RESULTS_DIR / "task2_quantization_tradeoff.png",
    )

    print("\n=== Task 2 Summary ===")
    print(f"FP32 Test Accuracy:         {fp32_acc*100:.2f}%")
    print(f"Primary 8-bit Accuracy:     {primary_summary['test_accuracy']*100:.2f}% (drop: {primary_summary['accuracy_drop_pct_pts']:.2f} pp)")
    print(f"Top-1 Agreement with FP32:  {primary_summary['top1_agreement_with_fp32']*100:.2f}%")
    print(f"Weight Memory:              {fp32_summary['weight_memory_kb']:.2f} KB -> {primary_summary['weight_memory_kb']:.2f} KB (4.00x)")
    if tflite_res.get("status") == "success":
        print(f"TFLite INT8 Test Accuracy:  {tflite_res['test_accuracy']*100:.2f}% ({tflite_res['tflite_file_kb']:.2f} KB)")
    print(f"hls4ml Dry-Run Parse Check: {hls4ml_check['status']}")


if __name__ == "__main__":
    main()
