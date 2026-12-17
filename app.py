"""
Flask Web Application for Handwritten Digit and Character Recognition System.

Provides:
- Interactive Drawing Canvas (single or multi-character handwriting)
- Scanned Document Upload + Step-by-Step Pipeline Visualizer
- Automated University Form Processor (JSON & CSV export)
- Model Metrics & Training Plots Viewer
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

from src.form_processor import (
    generate_sample_form,
    generate_sample_handwriting,
    process_freeform_image,
    process_structured_form,
)
from src.model import HandwritingRecognizer
from src.preprocessing import PreprocessingConfig

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
SAMPLES_DIR = ROOT_DIR / "samples"

app = Flask(__name__, template_folder="templates", static_folder="static")
recognizer = HandwritingRecognizer(MODELS_DIR)


def _encode_png_b64(img: np.ndarray) -> str:
    """Encode a BGR or grayscale numpy image (or float [0,1] patch) as data URI PNG."""
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _decode_data_url_image(data_url: str) -> np.ndarray:
    """Decode base64 data URL (from HTML5 canvas) into a BGR numpy image."""
    if "," in data_url:
        _, b64_part = data_url.split(",", 1)
    else:
        b64_part = data_url
    raw = base64.b64decode(b64_part)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Failed to decode canvas image.")
    return img


def _decode_uploaded_file(file_storage) -> np.ndarray:
    raw = file_storage.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Unsupported or corrupted image file.")
    return img


def _parse_config_from_dict(params: Dict) -> PreprocessingConfig:
    return PreprocessingConfig(
        denoise_method=str(params.get("denoise_method", "gaussian_median")),
        binarize_method=str(params.get("binarize_method", "adaptive")),
        correct_illumination=str(params.get("correct_illumination", "true")).lower() in ("true", "1", "yes", "on"),
        deskew=str(params.get("deskew", "true")).lower() in ("true", "1", "yes", "on"),
        remove_border_lines=str(params.get("remove_border_lines", "false")).lower() in ("true", "1", "yes", "on"),
        min_speck_area=int(params.get("min_speck_area", 12)),
    )


def _serialize_stages(stages: Dict[str, np.ndarray]) -> Dict[str, str]:
    return {k: _encode_png_b64(v) for k, v in stages.items()}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    if not recognizer.is_ready():
        recognizer.reload_models()
    status = recognizer.get_status()
    plots = []
    for fname in [
        "mnist_training_curves.png",
        "mnist_confusion_matrix.png",
        "emnist_training_curves.png",
        "emnist_confusion_matrix.png",
        "demo_form_pipeline.png",
        "demo_freeform_pipeline.png",
    ]:
        if (OUTPUTS_DIR / fname).exists():
            plots.append(fname)
    status["plots"] = plots
    return jsonify(status)


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    return send_from_directory(OUTPUTS_DIR, filename)


@app.route("/api/recognize-canvas", methods=["POST"])
def api_recognize_canvas():
    try:
        data = request.get_json(force=True)
        img = _decode_data_url_image(data["image"])
        mode = str(data.get("mode", "alphanumeric"))
        cfg = PreprocessingConfig(
            denoise_method=str(data.get("denoise_method", "gaussian_median")),
            binarize_method=str(data.get("binarize_method", "otsu")),
            correct_illumination=False,
            deskew=False,
            remove_border_lines=False,
            min_speck_area=8,
        )
        res = process_freeform_image(img, recognizer, mode=mode, config=cfg)

        chars_out = []
        for ch in res["characters"]:
            chars_out.append(
                {
                    "index": ch["index"],
                    "line": ch["line"],
                    "bbox": ch["bbox"],
                    "label": ch["label"],
                    "confidence": ch["confidence"],
                    "top_k": ch["top_k"],
                    "patch_b64": _encode_png_b64(ch["patch"]),
                }
            )

        return jsonify(
            {
                "ok": True,
                "recognized_text": res["recognized_text"],
                "avg_confidence": res["avg_confidence"],
                "char_count": res["char_count"],
                "line_count": res["line_count"],
                "model_used": res["model_used"],
                "characters": chars_out,
                "stages": _serialize_stages(res["stages"]),
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/process-scan", methods=["POST"])
def api_process_scan():
    try:
        if "file" in request.files and request.files["file"].filename:
            img = _decode_uploaded_file(request.files["file"])
            params = request.form.to_dict()
        else:
            payload = request.get_json(force=True)
            img = _decode_data_url_image(payload["image"])
            params = payload

        mode = str(params.get("mode", "alphanumeric"))
        cfg = _parse_config_from_dict(params)
        res = process_freeform_image(img, recognizer, mode=mode, config=cfg)

        chars_out = []
        for ch in res["characters"]:
            chars_out.append(
                {
                    "index": ch["index"],
                    "line": ch["line"],
                    "bbox": ch["bbox"],
                    "label": ch["label"],
                    "confidence": ch["confidence"],
                    "top_k": ch["top_k"],
                    "patch_b64": _encode_png_b64(ch["patch"]),
                }
            )

        return jsonify(
            {
                "ok": True,
                "recognized_text": res["recognized_text"],
                "avg_confidence": res["avg_confidence"],
                "char_count": res["char_count"],
                "line_count": res["line_count"],
                "skew_angle": res["skew_angle"],
                "model_used": res["model_used"],
                "characters": chars_out,
                "stages": _serialize_stages(res["stages"]),
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/sample-scan", methods=["POST"])
def api_sample_scan():
    try:
        data = request.get_json(silent=True) or {}
        text = str(data.get("text", "CS407 EXAM\n2026 9581"))
        mode = str(data.get("mode", "alphanumeric"))
        cfg = _parse_config_from_dict(data)

        sample_img = generate_sample_handwriting(MODELS_DIR, text=text)
        res = process_freeform_image(sample_img, recognizer, mode=mode, config=cfg)

        chars_out = []
        for ch in res["characters"]:
            chars_out.append(
                {
                    "index": ch["index"],
                    "line": ch["line"],
                    "bbox": ch["bbox"],
                    "label": ch["label"],
                    "confidence": ch["confidence"],
                    "top_k": ch["top_k"],
                    "patch_b64": _encode_png_b64(ch["patch"]),
                }
            )

        return jsonify(
            {
                "ok": True,
                "ground_truth_text": text,
                "recognized_text": res["recognized_text"],
                "avg_confidence": res["avg_confidence"],
                "char_count": res["char_count"],
                "line_count": res["line_count"],
                "skew_angle": res["skew_angle"],
                "model_used": res["model_used"],
                "characters": chars_out,
                "stages": _serialize_stages(res["stages"]),
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/process-form", methods=["POST"])
def api_process_form():
    try:
        if "file" in request.files and request.files["file"].filename:
            img = _decode_uploaded_file(request.files["file"])
            params = request.form.to_dict()
        else:
            payload = request.get_json(force=True)
            img = _decode_data_url_image(payload["image"])
            params = payload

        cfg = _parse_config_from_dict(params)
        res = process_structured_form(img, recognizer, config=cfg)
        return jsonify(
            {
                "ok": True,
                "form_data": res["form_data"],
                "fields": res["fields"],
                "avg_confidence": res["avg_confidence"],
                "csv_text": res["csv_text"],
                "json_text": res["json_text"],
                "stages": _serialize_stages(res["stages"]),
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/sample-form", methods=["POST"])
def api_sample_form():
    try:
        data = request.get_json(silent=True) or {}
        cfg = _parse_config_from_dict(data)
        sample_img, gt = generate_sample_form(MODELS_DIR)
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(SAMPLES_DIR / "latest_generated_form.png"), sample_img)

        res = process_structured_form(sample_img, recognizer, config=cfg)
        return jsonify(
            {
                "ok": True,
                "ground_truth": gt,
                "form_data": res["form_data"],
                "fields": res["fields"],
                "avg_confidence": res["avg_confidence"],
                "csv_text": res["csv_text"],
                "json_text": res["json_text"],
                "stages": _serialize_stages(res["stages"]),
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/blank-form-template", methods=["GET"])
def api_blank_form_template():
    """Generate and download a clean blank University Form PNG matching template ROIs."""
    from src.form_processor import UNIVERSITY_FORM_TEMPLATE

    w, h = 960, 640
    paper = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.rectangle(paper, (28, 22), (w - 28, h - 24), (70, 80, 95), 2)
    cv2.putText(
        paper,
        "UNIVERSITY EXAMINATION & AUTOMATED PROCESSING FORM",
        (58, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (30, 41, 59),
        2,
        cv2.LINE_AA,
    )
    cv2.line(paper, (50, 95), (w - 50, 95), (120, 130, 145), 2)

    for spec in UNIVERSITY_FORM_TEMPLATE:
        x1 = int(round(spec.roi_norm[0] * w))
        y1 = int(round(spec.roi_norm[1] * h))
        x2 = int(round(spec.roi_norm[2] * w))
        y2 = int(round(spec.roi_norm[3] * h))
        if spec.key == "grade":
            cv2.putText(paper, "Grade:", (x1 - 92, (y1 + y2) // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (40, 50, 65), 2, cv2.LINE_AA)
        else:
            cv2.putText(paper, f"{spec.display_name}:", (55, (y1 + y2) // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 50, 65), 2, cv2.LINE_AA)
        cv2.rectangle(paper, (x1, y1), (x2, y2), (90, 100, 115), 2)

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    out = SAMPLES_DIR / "blank_university_form.png"
    cv2.imwrite(str(out), paper)
    return send_file(out, as_attachment=True, download_name="blank_university_form.png")


if __name__ == "__main__":
    print("Starting Handwritten Digit & Character Recognition Server at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
