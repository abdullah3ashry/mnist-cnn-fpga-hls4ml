"""Task 1: Train a compact, FPGA-friendly CNN on MNIST using TensorFlow/Keras.

Architecture is designed for xc7z020clg400-1 with hls4ml (io_stream):
- Every parameterized layer has < 4,096 weights
- No Dropout or BatchNormalization layers
- Explicit standalone Activation layers for per-layer fixed-point precision control
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
CACHE_DIR = BASE_DIR / ".cache" / "matplotlib"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

SEED = 42
EPOCHS = 20
BATCH_SIZE = 128
INITIAL_LR = 1e-3
L2_WEIGHT_DECAY = 1e-4

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"


def set_reproducibility(seed: int = SEED) -> None:
    """Fix random seeds for Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_and_preprocess_mnist(
    seed: int = SEED,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Load MNIST, normalize to [0, 1] float32, and create a stratified 54k/6k/10k split."""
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
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def build_mnist_cnn() -> keras.Model:
    """Build the 6,430-parameter FPGA-oriented MNIST CNN."""
    reg = keras.regularizers.l2(L2_WEIGHT_DECAY)
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28, 1), name="input_image"),
            keras.layers.Conv2D(
                8, (3, 3), padding="valid", kernel_regularizer=reg, name="conv1"
            ),
            keras.layers.Activation("relu", name="relu1"),
            keras.layers.MaxPooling2D((2, 2), name="pool1"),
            keras.layers.Conv2D(
                12, (3, 3), padding="valid", kernel_regularizer=reg, name="conv2"
            ),
            keras.layers.Activation("relu", name="relu2"),
            keras.layers.MaxPooling2D((2, 2), name="pool2"),
            keras.layers.Conv2D(
                16, (3, 3), padding="valid", kernel_regularizer=reg, name="conv3"
            ),
            keras.layers.Activation("relu", name="relu3"),
            keras.layers.Flatten(name="flatten"),
            keras.layers.Dense(24, kernel_regularizer=reg, name="fc1"),
            keras.layers.Activation("relu", name="relu4"),
            keras.layers.Dense(10, kernel_regularizer=reg, name="fc_out"),
            keras.layers.Activation("softmax", name="softmax"),
        ],
        name="mnist_fpga_cnn",
    )
    return model


def extract_layer_summary(model: keras.Model) -> list[dict]:
    """Extract per-layer metadata (name, type, output shape, parameter counts)."""
    layers_info: list[dict] = []
    # Trigger shape inference via model.output_shape on built layers
    for layer in model.layers:
        out_shape = getattr(layer, "output", None)
        shape_list = (
            [int(d) if d is not None else None for d in out_shape.shape]
            if out_shape is not None
            else None
        )
        weight_params = 0
        bias_params = 0
        for w in layer.weights:
            n = int(np.prod(w.shape))
            if "bias" in w.name:
                bias_params += n
            else:
                weight_params += n
        layers_info.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": shape_list,
                "param_count": int(layer.count_params()),
                "weight_count": weight_params,
                "bias_count": bias_params,
            }
        )
    return layers_info


def plot_training_curves(history_dict: dict, out_path: Path) -> None:
    """Save a 2-panel plot of training/validation accuracy and loss vs. epoch."""
    epochs = range(1, len(history_dict["accuracy"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)

    ax1.plot(epochs, [v * 100 for v in history_dict["accuracy"]], "o-", label="Train Accuracy")
    ax1.plot(epochs, [v * 100 for v in history_dict["val_accuracy"]], "s-", label="Validation Accuracy")
    ax1.set_title("MNIST CNN Accuracy vs. Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right")

    ax2.plot(epochs, history_dict["loss"], "o-", label="Train Loss")
    ax2.plot(epochs, history_dict["val_loss"], "s-", label="Validation Loss")
    ax2.set_title("MNIST CNN Loss vs. Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, out_path: Path
) -> None:
    """Save a 10x10 test confusion matrix with counts and row-normalized shading."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=160)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")

    ax.set_title("FP32 MNIST CNN Test Confusion Matrix (N = 10,000)")
    ax.set_xlabel("Predicted Digit")
    ax.set_ylabel("True Digit")
    ticks = np.arange(10)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    thresh = 0.5
    for i in range(10):
        for j in range(10):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_reproducibility(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_and_preprocess_mnist(SEED)
    print(
        f"Dataset shapes -> train: {x_train.shape}, val: {x_val.shape}, test: {x_test.shape}"
    )

    model = build_mnist_cnn()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=INITIAL_LR),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    model.summary()

    best_keras_path = MODELS_DIR / "mnist_cnn_fp32.keras"
    best_h5_path = MODELS_DIR / "mnist_cnn_fp32.h5"

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_keras_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=2,
    )

    # Reload best validation checkpoint and export H5 copy as well
    best_model = keras.models.load_model(best_keras_path)
    best_model.save(best_h5_path)

    train_loss, train_acc = best_model.evaluate(x_train, y_train, batch_size=256, verbose=0)
    val_loss, val_acc = best_model.evaluate(x_val, y_val, batch_size=256, verbose=0)
    test_loss, test_acc = best_model.evaluate(x_test, y_test, batch_size=256, verbose=0)

    test_probs = best_model.predict(x_test, batch_size=256, verbose=0)
    test_preds = np.argmax(test_probs, axis=1)

    total_params = int(best_model.count_params())
    fp32_weight_bytes = total_params * 4
    keras_file_bytes = best_keras_path.stat().st_size
    h5_file_bytes = best_h5_path.stat().st_size

    best_epoch = int(np.argmax(history.history["val_accuracy"])) + 1
    history_clean = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }

    metrics = {
        "seed": SEED,
        "dataset": {
            "name": "MNIST",
            "train_samples": int(x_train.shape[0]),
            "val_samples": int(x_val.shape[0]),
            "test_samples": int(x_test.shape[0]),
            "input_shape": [28, 28, 1],
            "preprocessing": "Cast to float32 and divide by 255.0 to range [0.0, 1.0]",
            "split_method": "Stratified 90/10 split of official 60,000 train set (random_state=42); official 10,000 test set untouched",
        },
        "architecture": {
            "model_name": best_model.name,
            "total_params": total_params,
            "trainable_params": int(
                sum(np.prod(w.shape) for w in best_model.trainable_weights)
            ),
            "non_trainable_params": int(
                sum(np.prod(w.shape) for w in best_model.non_trainable_weights)
            ),
            "fp32_parameter_bytes": fp32_weight_bytes,
            "fp32_parameter_kb": round(fp32_weight_bytes / 1024.0, 4),
            "keras_file_bytes": keras_file_bytes,
            "h5_file_bytes": h5_file_bytes,
            "layers": extract_layer_summary(best_model),
        },
        "training_config": {
            "framework": f"TensorFlow {tf.__version__} / Keras {keras.__version__}",
            "optimizer": "Adam",
            "initial_learning_rate": INITIAL_LR,
            "lr_schedule": "ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)",
            "loss": "SparseCategoricalCrossentropy",
            "l2_weight_decay": L2_WEIGHT_DECAY,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "best_epoch_by_val_acc": best_epoch,
        },
        "evaluation": {
            "train": {"loss": float(train_loss), "accuracy": float(train_acc)},
            "validation": {"loss": float(val_loss), "accuracy": float(val_acc)},
            "test": {"loss": float(test_loss), "accuracy": float(test_acc)},
        },
        "history": history_clean,
    }

    metrics_path = RESULTS_DIR / "task1_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_training_curves(history_clean, RESULTS_DIR / "task1_training_curves.png")
    plot_confusion_matrix(y_test, test_preds, RESULTS_DIR / "task1_confusion_matrix.png")

    print("\n=== Task 1 Evaluation (Best Checkpoint) ===")
    print(f"Best Epoch:      {best_epoch}/{EPOCHS}")
    print(f"Total Params:    {total_params} ({fp32_weight_bytes / 1024.0:.2f} KB in FP32)")
    print(f"Train Acc/Loss:  {train_acc * 100:.2f}% / {train_loss:.4f}")
    print(f"Val   Acc/Loss:  {val_acc * 100:.2f}% / {val_loss:.4f}")
    print(f"Test  Acc/Loss:  {test_acc * 100:.2f}% / {test_loss:.4f}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
