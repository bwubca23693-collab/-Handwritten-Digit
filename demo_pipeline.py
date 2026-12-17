"""
End-to-End CLI Demo & Verification Script.

Generates realistic noisy scanned handwritten samples & university forms,
executes preprocessing (noise removal + binarization), segmentation, and CNN classification,
and saves visual stage-by-stage figures into outputs/ and samples/.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.form_processor import (
    generate_sample_form,
    generate_sample_handwriting,
    process_freeform_image,
    process_structured_form,
)
from src.model import HandwritingRecognizer


ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
SAMPLES_DIR = ROOT_DIR / "samples"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def _save_stage_grid(stages: dict, title: str, out_path: Path) -> None:
    items = [
        ("1. Scanned Input", stages["1_original"]),
        ("2. Grayscale", stages["2_grayscale"]),
        ("3. Noise Removed", stages["3_denoised"]),
        ("4. Binarized", stages["4_binarized"]),
        ("5. Morphological Clean", stages["5_cleaned"]),
        ("6. Segmented & Classified", stages["6_segmented"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=140)
    for ax, (label, img) in zip(axes.flat, items):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap="gray")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    recognizer = HandwritingRecognizer(MODELS_DIR)
    if not recognizer.is_ready():
        raise RuntimeError("No trained models found! Run 'python train.py' first.")

    # 1. Generate & evaluate a realistic noisy scanned University Form
    form_img, gt_form = generate_sample_form(MODELS_DIR, seed=42)
    form_sample_path = SAMPLES_DIR / "sample_scanned_form.png"
    cv2.imwrite(str(form_sample_path), form_img)

    form_res = process_structured_form(form_img, recognizer)
    _save_stage_grid(
        form_res["stages"],
        "Automated Form Processing Pipeline (Noise Removal -> Binarization -> Segmentation -> CNN)",
        OUTPUTS_DIR / "demo_form_pipeline.png",
    )

    print("=== STRUCTURED FORM DEMO ===")
    print("Ground Truth:", json.dumps(gt_form))
    print("Predicted:   ", json.dumps(form_res["form_data"]))
    print(f"Avg Confidence: {form_res['avg_confidence']*100:.2f}%")
    (OUTPUTS_DIR / "demo_form_output.json").write_text(form_res["json_text"], encoding="utf-8")
    (OUTPUTS_DIR / "demo_form_output.csv").write_text(form_res["csv_text"], encoding="utf-8")

    # 2. Generate & evaluate a noisy multi-line free-form handwriting scan
    free_img = generate_sample_handwriting(MODELS_DIR, text="CS407 EXAM\n2026 9581", seed=7)
    free_sample_path = SAMPLES_DIR / "sample_handwriting_scan.png"
    cv2.imwrite(str(free_sample_path), free_img)

    free_res = process_freeform_image(free_img, recognizer, mode="alphanumeric")
    _save_stage_grid(
        free_res["stages"],
        f"Free-Form Handwriting Recognition | Predicted: {free_res['recognized_text']!r}",
        OUTPUTS_DIR / "demo_freeform_pipeline.png",
    )

    print("\n=== FREE-FORM HANDWRITING DEMO ===")
    print("Predicted Text:\n" + free_res["recognized_text"])
    print(f"Characters Segmented: {free_res['char_count']} | Avg Confidence: {free_res['avg_confidence']*100:.2f}%")
    print(f"\nSaved sample images to {SAMPLES_DIR} and pipeline visualizations to {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
