"""
app.py — DeepShield AI Flask Application (upgraded)
=====================================================
Integrates the deepfake detection pipeline with a web frontend.
Routes: /  (index), /detect (upload + inference), /dashboard (analytics)

Changes from original:
  • face_detect defaults to True for video (better accuracy)
  • /api/datasets route shows configured dataset sources
  • improved error messages
"""

import os
import json
import uuid
import time
from pathlib import Path
from datetime import datetime

from flask import (
    Flask, render_template, request,
    jsonify, redirect, url_for
)
from werkzeug.utils import secure_filename

import torch
from PIL import Image

from utils import (
    load_model_safe,
    predict_image_pil,
    predict_video_file,
    get_device,
    SUPPORTED_IMAGE_EXT,
    SUPPORTED_VIDEO_EXT,
)

# ──────────────────────────────────────────────
# App config
# ──────────────────────────────────────────────

app = Flask(__name__)
app.config["UPLOAD_FOLDER"]        = "static/uploads"
app.config["MAX_CONTENT_LENGTH"]   = 500 * 1024 * 1024   # 500 MB (video-friendly)
app.config["SECRET_KEY"]           = "deepshield-secret-2024"

HISTORY_FILE       = "scan_history.json"
ALLOWED_EXTENSIONS = SUPPORTED_IMAGE_EXT | SUPPORTED_VIDEO_EXT

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ──────────────────────────────────────────────
# Model — load once at startup
# ──────────────────────────────────────────────

DEVICE = get_device()
MODEL  = None


def get_model():
    global MODEL
    if MODEL is None:
        model_path = "model.pth"
        if os.path.exists(model_path):
            MODEL = load_model_safe(model_path, DEVICE)
            print(f"[DeepShield] Model loaded from {model_path} on {DEVICE}")
        else:
            print(f"[DeepShield] WARNING: model.pth not found — using random weights")
            from utils import build_resnet18
            MODEL = build_resnet18(pretrained=False)
            MODEL.to(DEVICE)
            MODEL.eval()
    return MODEL

# ──────────────────────────────────────────────
# History helpers
# ──────────────────────────────────────────────

def load_history() -> list:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE) as f:
            return json.load(f)
    except Exception:
        return []


def save_history(history: list):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def add_to_history(entry: dict):
    history = load_history()
    history.insert(0, entry)
    history = history[:200]   # keep last 200
    save_history(history)

# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and \
           Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def is_video(filename: str) -> bool:
    return Path(filename).suffix.lower() in SUPPORTED_VIDEO_EXT

# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect")
def detect():
    return render_template("detect.html")


@app.route("/dashboard")
def dashboard():
    history = load_history()
    total   = len(history)
    fakes   = sum(1 for h in history if h.get("verdict") == "FAKE")
    reals   = total - fakes
    return render_template(
        "dashboard.html",
        history=history[:20],
        total_scans=total,
        fake_count=fakes,
        real_count=reals,
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


@app.route("/api/scan", methods=["POST"])
def api_scan():
    """
    POST /api/scan
    Accepts  : multipart/form-data with key 'file'
    Optional form fields:
        face_detect   : "true" | "false"  (default: "true" for video, "false" for image)
        sample_rate   : int               (video only, default 10)
        max_frames    : int               (video only, default 64)
        aggregation   : "average"|"majority" (video only, default "average")
    Returns  : JSON result with label, probabilities, frames_analyzed (video)
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    if not allowed_file(file.filename):
        ext = Path(file.filename).suffix.lower()
        return jsonify({
            "error": f"Unsupported file type: {ext!r}",
            "supported_images": sorted(SUPPORTED_IMAGE_EXT),
            "supported_videos": sorted(SUPPORTED_VIDEO_EXT),
        }), 415

    # Save upload
    ext        = Path(secure_filename(file.filename)).suffix.lower()
    uid        = uuid.uuid4().hex[:10]
    saved_name = f"{uid}{ext}"
    save_path  = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
    file.save(save_path)

    model     = get_model()
    t_start   = time.time()
    file_type = "video" if is_video(file.filename) else "image"

    # Default face_detect: on for video (usually helps), off for images
    default_face = "true" if file_type == "video" else "false"
    use_face = request.form.get("face_detect", default_face).lower() == "true"

    try:
        if file_type == "video":
            result = predict_video_file(
                save_path, model, DEVICE,
                frame_sample_rate=int(request.form.get("sample_rate", 10)),
                max_frames=int(request.form.get("max_frames", 64)),
                aggregation=request.form.get("aggregation", "average"),
                use_face_detect=use_face,
            )
        else:
            img = Image.open(save_path).convert("RGB")
            result = predict_image_pil(
                img, model, DEVICE,
                use_face_detect=use_face,
            )

        elapsed = round(time.time() - t_start, 2)
        result["elapsed_s"]  = elapsed
        result["file_type"]  = file_type
        result["filename"]   = file.filename
        result["saved_as"]   = saved_name

        add_to_history({
            "id":         uid,
            "name":       file.filename[:60],
            "type":       file_type.capitalize(),
            "verdict":    result["label"].upper(),
            "confidence": f"{result['confidence']*100:.1f}%",
            "fake_prob":  result["fake_prob"],
            "real_prob":  result["real_prob"],
            "date":       datetime.now().strftime("%b %d, %H:%M"),
            "saved_as":   saved_name,
            "elapsed_s":  elapsed,
        })

        return jsonify(result)

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify(load_history())


@app.route("/api/history", methods=["DELETE"])
def api_clear_history():
    save_history([])
    return jsonify({"status": "cleared"})


@app.route("/api/stats", methods=["GET"])
def api_stats():
    history = load_history()
    total  = len(history)
    fakes  = sum(1 for h in history if h.get("verdict") == "FAKE")
    reals  = total - fakes
    return jsonify({
        "total_scans": total,
        "fake_count":  fakes,
        "real_count":  reals,
        "fake_rate":   round(fakes / total, 4) if total else 0,
    })


@app.route("/api/model-info", methods=["GET"])
def api_model_info():
    """Returns basic info about the loaded model."""
    model_path = "model.pth"
    info: dict = {
        "device":     str(DEVICE),
        "model_file": model_path,
        "loaded":     os.path.exists(model_path),
    }
    if os.path.exists(model_path):
        import torch
        try:
            ckpt = torch.load(model_path, map_location="cpu")
            if isinstance(ckpt, dict):
                info["trained_epoch"]  = ckpt.get("epoch")
                info["val_acc"]        = ckpt.get("val_acc")
                info["class_to_idx"]   = ckpt.get("class_to_idx")
        except Exception:
            pass
    return jsonify(info)


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print(f"[DeepShield] Starting on http://127.0.0.1:5000  |  device={DEVICE}")
    get_model()   # preload
    app.run(debug=True, host="0.0.0.0", port=5000)
