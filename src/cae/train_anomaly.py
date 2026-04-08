"""
Train a lightweight binary anomaly detector on top of the fine-tuned ResNet50.

Why ResNet50 features instead of CAE embeddings:
    The CAE was trained with pure reconstruction loss on only 733 images, so its
    latent space encodes generic image statistics — a dog photo can land squarely
    inside the building embedding cloud.  The ResNet50 backbone, by contrast, was
    fine-tuned ON building classification: its penultimate-layer activations are
    strongly shaped by building-vs-non-building structure.

Approach:
    1. Extract 2048-d penultimate features from all K fold ResNet50 models
       (average the 5 fold models for the most stable representation).
    2. Do the same for ~300 OOD images (Oxford-IIIT Pet dataset already present).
    3. Train a Logistic Regression binary classifier (regularised, fast to fit).
    4. Save to models/anomaly_detector.pkl

Run once after training the CNN:
    cd src && python train_anomaly_detector.py

Saves:
    models/anomaly_detector.pkl   — sklearn LogisticRegression
    models/anomaly_scaler.pkl       — StandardScaler on 2048-d features
    models/anomaly_threshold.npy    — decision-score threshold (float)
"""

import os
import pickle
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torchvision import datasets, transforms
from torchvision import models as tv_models

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src/
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from config import CLASS_NAMES, DATA_DIR, DEVICE, K_FOLDS, MODEL_DIR, ROOT_DIR
from cnn.model import get_carleton_model

DETECTOR_PATH   = os.path.join(MODEL_DIR, "anomaly_detector.pkl")
SCALER_PATH     = os.path.join(MODEL_DIR, "anomaly_scaler.pkl")
THRESHOLD_PATH  = os.path.join(MODEL_DIR, "anomaly_threshold.npy")

# Standard ImageNet transform (same as val_ts used during CNN training)
_FEAT_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _build_feature_extractor() -> nn.Module:
    """
    Return an ensemble feature extractor: average of K fold ResNet50
    penultimate (2048-d) activations.
    """
    backbones = []
    for fold in range(1, K_FOLDS + 1):
        ckpt = os.path.join(MODEL_DIR, f"best_model_fold_{fold}.pth")
        if not os.path.exists(ckpt):
            print(f"  fold {fold} missing — skipping")
            continue
        m = get_carleton_model(num_classes=len(CLASS_NAMES))
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        # Strip classification head — keep everything up to GAP
        backbone = nn.Sequential(*list(m.children())[:-1])  # → [B, 2048, 1, 1]
        backbone.eval().to(DEVICE)
        backbones.append(backbone)
        print(f"  fold {fold} backbone loaded")
    assert backbones, "No CNN checkpoints found."
    return backbones


@torch.no_grad()
def _extract_features(backbones, image_paths: list[str], label: int,
                       batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    feats, labels = [], []
    for i in range(0, len(image_paths), batch):
        batch_paths = image_paths[i:i + batch]
        tensors = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                tensors.append(_FEAT_TRANSFORM(img))
            except Exception:
                continue
        if not tensors:
            continue
        x = torch.stack(tensors).to(DEVICE)
        avg = torch.zeros(len(tensors), 2048).to(DEVICE)
        for b in backbones:
            out = b(x).squeeze(-1).squeeze(-1)  # [B, 2048]
            avg += out
        avg /= len(backbones)
        feats.append(avg.cpu().numpy())
        labels.extend([label] * len(tensors))
        print(f"  extracted {min(i+batch, len(image_paths))}/{len(image_paths)}", end="\r")
    print()
    return np.vstack(feats), np.array(labels, dtype=np.int32)


def main():
    print("=== Anomaly Detector Training ===\n")

    backbones = _build_feature_extractor()

    # --- Positive: building images ---
    print("Extracting building (positive) features...")
    ds = datasets.ImageFolder(root=DATA_DIR, transform=None)
    building_paths = [ds.samples[i][0] for i in range(len(ds))]
    X_pos, y_pos = _extract_features(backbones, building_paths, label=1)
    print(f"Buildings: {len(X_pos)} samples")

    # --- Negative: pet images (Oxford-IIIT, flat images/ dir) ---
    pet_root = os.path.join(ROOT_DIR, "data", "oxford-iiit-pet")
    if not os.path.exists(pet_root):
        print("Oxford-IIIT Pet not found — downloading...")
        from torchvision.datasets import OxfordIIITPet
        OxfordIIITPet(root=pet_root, split="trainval", download=True)

    # torchvision downloads into a nested oxford-iiit-pet/oxford-iiit-pet/images/
    pet_img_dir = os.path.join(pet_root, "oxford-iiit-pet", "images")
    import glob as _glob
    neg_paths = sorted(_glob.glob(os.path.join(pet_img_dir, "*.jpg")))[:500]
    assert neg_paths, f"No pet images found under {pet_img_dir}"

    print(f"Extracting pet (negative) features from {len(neg_paths)} images...")
    X_neg, y_neg = _extract_features(backbones, neg_paths, label=0)
    print(f"Pets: {len(X_neg)} samples")

    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([y_pos, y_neg])
    print(f"\nTotal: {len(X)} samples  (pos={y.sum()}  neg={(y==0).sum()})")

    # --- Scale → fit logistic regression ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("\nFitting Logistic Regression...")
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced",
                              random_state=42, n_jobs=-1)
    clf.fit(X_train_s, y_train)

    print("\nEvaluation on held-out 20%:")
    print(classification_report(y_test, clf.predict(X_test_s),
                                  target_names=["not-building", "building"]))

    # Threshold: 99th-percentile score of positive training examples
    # (so 99% of real building images score above it)
    pos_scores = clf.decision_function(scaler.transform(X_pos))
    threshold  = float(np.percentile(pos_scores, 1.0))
    print(f"Anomaly rejection threshold (1st pct of building scores): {threshold:.4f}")

    with open(DETECTOR_PATH, "wb") as f:
        pickle.dump(clf, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    np.save(THRESHOLD_PATH, np.float32(threshold))

    print(f"\nSaved: {DETECTOR_PATH}")
    print(f"Saved: {SCALER_PATH}")
    print(f"Saved: {THRESHOLD_PATH}")


if __name__ == "__main__":
    main()
