"""
Training & Evaluation Script for MNIST (Digits) and EMNIST Balanced (Alphanumeric) Models.

Reads IDX gzipped datasets from data/MNIST/raw and data/EMNIST/raw,
extracts hybrid HOG + Spatial Zoning + Projection + Pixel features,
trains Multi-Layer Perceptron Neural Networks with Adam & Early Stopping,
saves models + training curves + confusion matrices + held-out test char pool.
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.model import EMNIST_BALANCED_CLASSES, MNIST_CLASSES, extract_char_features


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def read_idx_images(gz_path: Path) -> np.ndarray:
    """Read IDX3-ubyte.gz into uint8 array of shape (N, 28, 28)."""
    with gzip.open(gz_path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image magic {magic} in {gz_path}")
        buf = f.read(num * rows * cols)
        return np.frombuffer(buf, dtype=np.uint8).reshape(num, rows, cols)


def read_idx_labels(gz_path: Path) -> np.ndarray:
    """Read IDX1-ubyte.gz into uint8 array of shape (N,)."""
    with gzip.open(gz_path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic {magic} in {gz_path}")
        buf = f.read(num)
        return np.frombuffer(buf, dtype=np.uint8)


def load_emnist_mapping(mapping_path: Path) -> List[str]:
    """Parse emnist-balanced-mapping.txt (class_id ascii_code) into ordered character list."""
    if not mapping_path.exists():
        return list(EMNIST_BALANCED_CLASSES)
    mapping = {}
    for line in mapping_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            mapping[int(parts[0])] = chr(int(parts[1]))
    return [mapping[i] for i in sorted(mapping.keys())]


def _save_training_curves(mlp: MLPClassifier, title: str, out_path: Path) -> None:
    loss_curve = list(getattr(mlp, "loss_curve_", []))
    val_scores = list(getattr(mlp, "validation_scores_", []))
    epochs = list(range(1, len(loss_curve) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
    ax1.plot(epochs, loss_curve, marker="o", color="#2563eb", label="Train Loss")
    ax1.set_title(f"{title} — Training Loss")
    ax1.set_xlabel("Iteration / Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    if val_scores:
        ax2.plot(
            list(range(1, len(val_scores) + 1)),
            [v * 100.0 for v in val_scores],
            marker="s",
            color="#16a34a",
            label="Validation Accuracy (%)",
        )
        ax2.set_title(f"{title} — Validation Accuracy")
        ax2.set_xlabel("Iteration / Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.grid(alpha=0.3)
        ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    title: str,
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    figsize = (7.5, 6.5) if len(classes) <= 12 else (13, 11)
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ticks = np.arange(len(classes))
    fontsize = 9 if len(classes) <= 12 else 6
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, fontsize=fontsize, rotation=45 if len(classes) > 12 else 0)
    ax.set_yticklabels(classes, fontsize=fontsize)

    if len(classes) <= 12:
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = cm[i, j]
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _count_mlp_params(mlp: MLPClassifier) -> int:
    total = 0
    for w in mlp.coefs_:
        total += int(w.size)
    for b in mlp.intercepts_:
        total += int(b.size)
    return total


def train_model(
    name: str,
    train_imgs: np.ndarray,
    train_lbls: np.ndarray,
    test_imgs: np.ndarray,
    test_lbls: np.ndarray,
    classes: List[str],
    max_iter: int = 30,
) -> Dict:
    t0 = time.time()
    print(f"\n[{name.upper()}] Extracting HOG + Zoning + Pixel features...")
    x_train = extract_char_features(train_imgs.astype(np.float32) / 255.0)
    x_test = extract_char_features(test_imgs.astype(np.float32) / 255.0)
    print(f"[{name.upper()}] Feature matrix: train={x_train.shape}, test={x_test.shape}")

    hidden = (384, 192) if name == "mnist" else (512, 256)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden,
                    activation="relu",
                    solver="adam",
                    alpha=5e-4,
                    batch_size=256,
                    learning_rate_init=1e-3,
                    max_iter=max_iter,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=5,
                    random_state=42,
                    verbose=True,
                ),
            ),
        ]
    )

    print(f"[{name.upper()}] Training Deep MLP Neural Network {hidden}...")
    pipeline.fit(x_train, train_lbls)

    y_pred = pipeline.predict(x_test)
    test_acc = float(accuracy_score(test_lbls, y_pred))
    report = classification_report(
        test_lbls,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    mlp = pipeline.named_steps["mlp"]
    elapsed = time.time() - t0
    param_count = _count_mlp_params(mlp)

    metrics = {
        "dataset": name,
        "num_classes": len(classes),
        "train_samples": int(len(train_imgs)),
        "test_samples": int(len(test_imgs)),
        "epochs": int(mlp.n_iter_),
        "parameters": param_count,
        "best_test_accuracy": round(test_acc, 5),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 5),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 5),
        "training_seconds": round(elapsed, 1),
    }

    ckpt_path = MODELS_DIR / f"{name}_mlp.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "classes": classes,
            "dataset_name": name,
            "metrics": metrics,
        },
        ckpt_path,
        compress=3,
    )
    print(
        f"[{name.upper()}] Saved -> {ckpt_path} | "
        f"Test Acc: {test_acc*100:.2f}% | Macro F1: {metrics['macro_f1']*100:.2f}% | Time: {elapsed:.1f}s"
    )

    title = "MNIST Digits Neural Net (10 Classes)" if name == "mnist" else "EMNIST Balanced Neural Net (47 Classes)"
    _save_training_curves(mlp, title, OUTPUTS_DIR / f"{name}_training_curves.png")
    _save_confusion_matrix(
        test_lbls,
        y_pred,
        classes,
        f"{title} — Confusion Matrix",
        OUTPUTS_DIR / f"{name}_confusion_matrix.png",
    )
    return metrics


def build_test_char_pool(
    mnist_test: Tuple[np.ndarray, np.ndarray] | None,
    emnist_test: Tuple[np.ndarray, np.ndarray, List[str]] | None,
    max_per_class: int = 35,
) -> None:
    pool: Dict[str, np.ndarray] = {}
    if emnist_test is not None:
        imgs, lbls, classes = emnist_test
        for idx, ch in enumerate(classes):
            sel = imgs[lbls == idx][:max_per_class]
            if len(sel) > 0:
                pool[ch] = sel.copy()

    if mnist_test is not None:
        imgs, lbls = mnist_test
        for d in range(10):
            sel = imgs[lbls == d][:max_per_class]
            if len(sel) > 0:
                pool[str(d)] = sel.copy()

    if pool:
        out_path = MODELS_DIR / "test_char_pool.npz"
        np.savez_compressed(out_path, **pool)
        print(f"[POOL] Saved {len(pool)} character classes -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MNIST and EMNIST Handwriting Models")
    parser.add_argument("--only", choices=["all", "mnist", "emnist"], default="all")
    parser.add_argument("--max-iter", type=int, default=30)
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = MODELS_DIR / "training_summary.json"
    summary: Dict = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    mnist_test_tuple = None
    emnist_test_tuple = None

    mnist_raw = DATA_DIR / "MNIST" / "raw"
    if (mnist_raw / "t10k-images-idx3-ubyte.gz").exists():
        te_x = read_idx_images(mnist_raw / "t10k-images-idx3-ubyte.gz")
        te_y = read_idx_labels(mnist_raw / "t10k-labels-idx1-ubyte.gz")
        mnist_test_tuple = (te_x, te_y)
        if args.only in ("all", "mnist") and (mnist_raw / "train-images-idx3-ubyte.gz").exists():
            tr_x = read_idx_images(mnist_raw / "train-images-idx3-ubyte.gz")
            tr_y = read_idx_labels(mnist_raw / "train-labels-idx1-ubyte.gz")
            summary["mnist"] = train_model(
                "mnist", tr_x, tr_y, te_x, te_y, list(MNIST_CLASSES), max_iter=args.max_iter
            )

    emnist_raw = DATA_DIR / "EMNIST" / "raw"
    if (emnist_raw / "emnist-balanced-test-images-idx3-ubyte.gz").exists():
        classes = load_emnist_mapping(emnist_raw / "emnist-balanced-mapping.txt")
        te_x = np.transpose(read_idx_images(emnist_raw / "emnist-balanced-test-images-idx3-ubyte.gz"), (0, 2, 1)).copy()
        te_y = read_idx_labels(emnist_raw / "emnist-balanced-test-labels-idx1-ubyte.gz")
        emnist_test_tuple = (te_x, te_y, classes)
        if args.only in ("all", "emnist") and (emnist_raw / "emnist-balanced-train-images-idx3-ubyte.gz").exists():
            # Transpose EMNIST images (N, 28, 28) -> (N, 28, 28) upright orientation
            tr_x = np.transpose(read_idx_images(emnist_raw / "emnist-balanced-train-images-idx3-ubyte.gz"), (0, 2, 1)).copy()
            tr_y = read_idx_labels(emnist_raw / "emnist-balanced-train-labels-idx1-ubyte.gz")
            summary["emnist"] = train_model(
                "emnist", tr_x, tr_y, te_x, te_y, classes, max_iter=args.max_iter
            )

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_test_char_pool(mnist_test_tuple, emnist_test_tuple)
    print("\nTraining complete! Summary saved to models/training_summary.json")


if __name__ == "__main__":
    main()
