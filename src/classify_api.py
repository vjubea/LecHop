"""
Building Classification API  –  port 5002

Two endpoints:
  POST /classify   multipart form, field "image" → JSON result
  GET  /health     sanity check

Pipeline:
  1. Anomaly gate – logistic regression on ResNet50 backbone features (buildings vs pets)
  2. ResNet50 ensemble – average softmax over all K fold checkpoints (+ optional TTA)
"""

from __future__ import annotations

import io
import logging
import os
import sys
import time

import numpy as np
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image
from torchvision import transforms

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Logging — one clean format, written to stdout (nohup → classify_api.log)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("classify")

# Allow flat imports of src modules (works whether you run from src/ or project root)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import pickle

from config import CLASS_NAMES, DEVICE, K_FOLDS, MODEL_DIR
from model_builder import get_carleton_model

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Load models once at startup (avoids reloading on every request)
# ---------------------------------------------------------------------------
print("=== Classify API  ===")
print(f"Device  : {DEVICE}")
print(f"Classes : {CLASS_NAMES}")

# --- Anomaly detector (logistic regression on ResNet50 features) ---
_DETECTOR_PATH  = os.path.join(MODEL_DIR, "anomaly_detector.pkl")
_SCALER_PATH    = os.path.join(MODEL_DIR, "anomaly_scaler.pkl")
_THRESHOLD_PATH = os.path.join(MODEL_DIR, "anomaly_threshold.npy")
try:
    with open(_DETECTOR_PATH, "rb") as _f:
        _anomaly_clf = pickle.load(_f)
    with open(_SCALER_PATH, "rb") as _f:
        _anomaly_scaler = pickle.load(_f)
    _anomaly_threshold = float(np.load(_THRESHOLD_PATH))
    print(f"Anomaly detector loaded  – threshold {_anomaly_threshold:.4f}")
except FileNotFoundError as exc:
    print(f"WARNING: {exc}  →  anomaly detection disabled")
    _anomaly_clf = _anomaly_scaler = _anomaly_threshold = None

# --- CNN ensemble ---
_cnn_models: list = []
for _fold in range(1, K_FOLDS + 1):
    _ckpt = os.path.join(MODEL_DIR, f"best_model_fold_{_fold}.pth")
    if os.path.exists(_ckpt):
        _m = get_carleton_model(num_classes=len(CLASS_NAMES))
        _m.load_state_dict(torch.load(_ckpt, map_location=DEVICE))
        _m.eval().to(DEVICE)
        _cnn_models.append(_m)
        print(f"CNN fold {_fold} loaded")
    else:
        print(f"CNN fold {_fold} checkpoint not found – skipping")

if not _cnn_models:
    raise SystemExit(
        "No CNN fold checkpoints found under "
        f"{MODEL_DIR}. Run src/__init__.py to train first."
    )

print(f"Ensemble of {len(_cnn_models)}/{K_FOLDS} models ready.\n")

_NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Standard deterministic transform used during training's val/test phase
_CNN_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    _NORM,
])

# Test-Time Augmentation (TTA): 5 crops × 2 flips = 10 variants per image.
# Averaging their softmax outputs is nearly free compute-wise (single forward
# passes) and substantially reduces sensitivity to framing / viewpoint.
_TTA_TRANSFORMS = [
    # centre crop (same as val)
    transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                        transforms.ToTensor(), _NORM]),
    # horizontal flip of centre crop
    transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                        transforms.RandomHorizontalFlip(p=1.0),
                        transforms.ToTensor(), _NORM]),
    # top-left corner crop
    transforms.Compose([transforms.Resize(256),
                        transforms.Lambda(lambda img: transforms.functional.crop(img, 0, 0, 224, 224)),
                        transforms.ToTensor(), _NORM]),
    # top-right corner crop
    transforms.Compose([transforms.Resize(256),
                        transforms.Lambda(lambda img: transforms.functional.crop(img, 0, img.width - 224, 224, 224)),
                        transforms.ToTensor(), _NORM]),
    # bottom-centre crop
    transforms.Compose([transforms.Resize(256),
                        transforms.Lambda(lambda img: transforms.functional.crop(img, img.height - 224, (img.width - 224) // 2, 224, 224)),
                        transforms.ToTensor(), _NORM]),
]


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------
def _classify(pil_img: Image.Image, filename: str = "unknown"):
    """
    Returns a dict ready to be JSON-serialised.
    Logs every step so you can tail classify_api.log and watch it work.
    """
    t0 = time.perf_counter()
    w, h = pil_img.size
    log.info("┌─ REQUEST  file=%-30s  size=%dx%d", filename, w, h)

    # 1. Anomaly gate — logistic regression on ResNet50 backbone features
    # Extract penultimate (2048-d) features using the ensemble backbone average,
    # then check if the classifier scores it as a building.
    anomaly_score: float | None = None
    if _anomaly_clf is not None and _cnn_models:
        cnn_tensor = _CNN_TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
        feat_avg = torch.zeros(1, 2048).to(DEVICE)
        with torch.no_grad():
            for m in _cnn_models:
                # All children except fc head → [1, 2048, 1, 1]
                backbone = torch.nn.Sequential(*list(m.children())[:-1])
                feat_avg += backbone(cnn_tensor).squeeze(-1).squeeze(-1)
        feat_avg /= len(_cnn_models)
        feat_np = feat_avg.cpu().numpy()
        feat_scaled = _anomaly_scaler.transform(feat_np)
        anomaly_score = float(_anomaly_clf.decision_function(feat_scaled)[0])
        is_building = anomaly_score >= _anomaly_threshold
        verdict = "PASS ✓" if is_building else "FAIL ✗ (not a building)"
        log.info("│  ANOMALY  score=%.4f  threshold=%.4f  → %s",
                 anomaly_score, _anomaly_threshold, verdict)
        if not is_building:
            elapsed = (time.perf_counter() - t0) * 1000
            log.info("└─ REJECT   reason=not-a-building  (%.0f ms)", elapsed)
            return {
                "valid": False,
                "reason": "This does not appear to be a campus building.",
                "anomaly_score": round(anomaly_score, 4),
            }

    # 2. CNN ensemble + TTA
    # Build a batch of TTA variants so we do a single GPU forward pass per model
    tta_tensors = torch.stack([t(pil_img) for t in _TTA_TRANSFORMS]).to(DEVICE)  # [T, C, H, W]
    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for m in _cnn_models:
            logits = m(tta_tensors)                                      # [T, num_classes]
            probs = torch.nn.functional.softmax(logits, dim=1)          # [T, num_classes]
            all_probs.append(probs.mean(dim=0, keepdim=True).cpu().numpy())  # [1, num_classes]

    mean_probs = np.mean(all_probs, axis=0)[0]   # (num_classes,)
    pred_idx = int(np.argmax(mean_probs))
    confidence = float(mean_probs[pred_idx])
    building = CLASS_NAMES[pred_idx]
    class_probs = {CLASS_NAMES[i]: round(float(mean_probs[i]), 4) for i in range(len(CLASS_NAMES))}

    # Log per-class breakdown
    for cls, prob in sorted(class_probs.items(), key=lambda x: -x[1]):
        marker = " ◄" if cls == building else ""
        log.info("│  CNN      %-30s  %.2f%%%s", cls, prob * 100, marker)

    elapsed = (time.perf_counter() - t0) * 1000
    log.info("└─ ACCEPT   building=%-25s  confidence=%.1f%%  (%.0f ms)",
             building, confidence * 100, elapsed)

    return {
        "valid": True,
        "building": building,
        "building_display": building.replace("_", " "),
        "confidence": round(confidence, 4),
        "confidence_pct": f"{confidence * 100:.1f}%",
        "class_probabilities": class_probs,
        "anomaly_score": round(anomaly_score, 4) if anomaly_score is not None else None,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/classify", methods=["POST"])
def classify():
    if "image" not in request.files:
        log.warning("CLASSIFY called with no image field")
        return jsonify({"error": 'No image field in request. Send multipart/form-data with key "image".'}), 400

    file = request.files["image"]
    raw = file.read()
    log.info("CLASSIFY  filename=%-30s  bytes=%d", file.filename or "unnamed", len(raw))
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        log.error("Could not decode image: %s", exc)
        return jsonify({"error": f"Could not read image: {exc}"}), 400

    return jsonify(_classify(img, filename=file.filename or "unnamed"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "anomaly_detector": _anomaly_clf is not None,
        "cnn_models": len(_cnn_models),
        "classes": CLASS_NAMES,
    })


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5002)
