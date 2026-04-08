"""
Sanity-check the CAE anomaly gate using public pet images vs campus buildings.

Downloads the Oxford-IIIT Pet Dataset (cats + dogs) via torchvision on first run:
  https://www.robots.ox.ac.uk/~vgg/data/pets/

Run from src/ (with venv activated):
  python eval_cae_vs_pets.py

Requires trained CAE: train_cae.py → models/cae_best.pth + cae_threshold.npy
"""

from __future__ import annotations

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os
import random
import glob
from typing import List

import numpy as np
import torch
from PIL import Image
from torchvision.datasets import OxfordIIITPet

from config import DATA_DIR, ROOT_DIR, RANDOM_SEED
from cae.inference import load_cae, get_reconstruction_error, _CAE_TRANSFORM


def _collect_building_image_paths(max_n: int, seed: int) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths: List[str] = []
    for cls in sorted(os.listdir(DATA_DIR)):
        d = os.path.join(DATA_DIR, cls)
        if not os.path.isdir(d):
            continue
        for p in glob.glob(os.path.join(d, "**", "*"), recursive=True):
            if os.path.isfile(p) and os.path.splitext(p.lower())[1] in exts:
                paths.append(p)
    rng = random.Random(seed)
    rng.shuffle(paths)
    return paths[:max_n]


def main():
    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    n_each = 150
    pet_root = os.path.join(ROOT_DIR, "data", "oxford-iiit-pet")
    os.makedirs(pet_root, exist_ok=True)

    print("Loading CAE + threshold...")
    model, threshold = load_cae()

    print(f"Collecting up to {n_each} building image paths from {DATA_DIR} ...")
    building_paths = _collect_building_image_paths(n_each, RANDOM_SEED)
    if not building_paths:
        raise SystemExit(f"No building images found under {DATA_DIR}")

    print(f"Downloading / loading Oxford-IIIT Pet (first run may take a minute)...")
    pet_ds = OxfordIIITPet(
        root=pet_root,
        split="trainval",
        target_types="category",
        download=True,
    )
    pet_indices = list(range(len(pet_ds)))
    random.shuffle(pet_indices)
    pet_indices = pet_indices[: min(n_each, len(pet_ds))]

    def errors_from_paths(paths: List[str]) -> List[float]:
        out: List[float] = []
        for p in paths:
            img = Image.open(p).convert("RGB")
            t = _CAE_TRANSFORM(img)
            err, _ = get_reconstruction_error(model, t)
            out.append(err)
        return out

    def errors_from_pet_dataset(indices: List[int]) -> List[float]:
        out: List[float] = []
        for i in indices:
            img, _ = pet_ds[i]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.array(img))
            img = img.convert("RGB")
            t = _CAE_TRANSFORM(img)
            err, _ = get_reconstruction_error(model, t)
            out.append(err)
        return out

    b_err = errors_from_paths(building_paths)
    p_err = errors_from_pet_dataset(pet_indices)

    b_arr = np.array(b_err)
    p_arr = np.array(p_err)

    def summarize(name: str, arr: np.ndarray):
        return (
            f"{name}: n={len(arr)}  mean={arr.mean():.6f}  "
            f"std={arr.std():.6f}  min={arr.min():.6f}  max={arr.max():.6f}"
        )

    print()
    print("=" * 60)
    print("CAE reconstruction MSE (lower = better reconstruction)")
    print("=" * 60)
    print(summarize("Buildings (in-distribution)", b_arr))
    print(summarize("Pets (Oxford-IIIT, OOD)", p_arr))
    print()
    print(f"Saved anomaly threshold (train_cae): {threshold:.6f}")
    print()
    b_below = np.mean(b_arr <= threshold)
    p_above = np.mean(p_arr > threshold)
    print(f"Buildings with MSE <= threshold (want high): {100 * b_below:.1f}%")
    print(f"Pets with MSE > threshold (want high):     {100 * p_above:.1f}%")
    print()
    # Simple separation: no overlap of means ± 1 std is a strong sign
    sep = (p_arr.mean() - b_arr.mean()) / np.sqrt(
        0.5 * (b_arr.std() ** 2 + p_arr.std() ** 2) + 1e-12
    )
    print(f"Cohen's d (pets vs buildings, MSE): {sep:.2f}  (>0.8 is large effect)")
    print("=" * 60)


if __name__ == "__main__":
    main()
