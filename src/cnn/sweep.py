#!/usr/bin/env python3
"""
Overnight hyperparameter sweep: full 5-fold CV per configuration.

Writes:
  experiments/results/summary.csv
  experiments/results/cm_<exp_id>.png   — one confusion matrix per run
  experiments/results/sweep.log         — tee this from tmux

Does NOT overwrite production models/ best_model_fold_*.pth unless you set
SAVE_PRODUCTION_CHECKPOINTS=1 (default: checkpoints deleted after each fold).

Run:
  cd /path/to/project-group-99 && .venv/bin/python src/run_hparam_sweep.py
"""

from __future__ import annotations

import csv
import os
import sys
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")

_CNN_DIR = os.path.dirname(os.path.abspath(__file__))   # src/cnn/
_SRC = os.path.dirname(_CNN_DIR)                         # src/
_ROOT = os.path.dirname(_SRC)                            # project root
_RESULTS = os.path.join(_ROOT, "experiments", "results")
os.makedirs(_RESULTS, exist_ok=True)

if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from config import DATA_DIR, K_FOLDS, MODEL_DIR
from data_loader import prepare_carleton_dataloaders
from cnn.model import get_carleton_model
from cnn.train import cross_validate_with_test

SAVE_PRODUCTION = os.environ.get("SAVE_PRODUCTION_CHECKPOINTS", "").lower() in ("1", "true", "yes")


EXPERIMENTS = [
    {
        "id": "01_baseline_strong_aug",
        "description": "Strong aug, unfreeze layer4, head_lr=1e-3, label_smoothing=0.1",
        "aug_preset": "strong",
        "unfreeze_layers": True,
        "head_lr": 1e-3,
        "backbone_lr": 1e-4,
        "label_smoothing": 0.1,
    },
    {
        "id": "02_frozen_backbone",
        "description": "Strong aug, backbone frozen (head only)",
        "aug_preset": "strong",
        "unfreeze_layers": False,
        "head_lr": 1e-3,
        "backbone_lr": 1e-4,
        "label_smoothing": 0.1,
    },
    {
        "id": "03_no_label_smoothing",
        "description": "Strong aug, label_smoothing=0",
        "aug_preset": "strong",
        "unfreeze_layers": True,
        "head_lr": 1e-3,
        "backbone_lr": 1e-4,
        "label_smoothing": 0.0,
    },
    {
        "id": "04_head_lr_3e4",
        "description": "Strong aug, smaller head learning rate",
        "aug_preset": "strong",
        "unfreeze_layers": True,
        "head_lr": 3e-4,
        "backbone_lr": 1e-4,
        "label_smoothing": 0.1,
    },
    {
        "id": "05_weak_augmentation",
        "description": "Weak aug (resize 224 + mild jitter), unfreeze layer4",
        "aug_preset": "weak",
        "unfreeze_layers": True,
        "head_lr": 1e-3,
        "backbone_lr": 1e-4,
        "label_smoothing": 0.1,
    },
]


def main():
    summary_csv = os.path.join(_RESULTS, "summary.csv")
    file_exists = os.path.isfile(summary_csv)
    f_csv = open(summary_csv, "a", newline="")
    writer = csv.DictWriter(
        f_csv,
        fieldnames=[
            "timestamp_utc",
            "exp_id",
            "description",
            "aug_preset",
            "unfreeze_layers",
            "head_lr",
            "backbone_lr",
            "label_smoothing",
            "mean_test_acc",
            "ci95_half_width",
            "mean_val_acc",
            "macro_f1",
            "weighted_f1",
            "fold1",
            "fold2",
            "fold3",
            "fold4",
            "fold5",
            "duration_s",
            "cm_path",
        ],
    )
    if not file_exists:
        writer.writeheader()

    print(f"Results dir: {_RESULTS}")
    print(f"Experiments: {len(EXPERIMENTS)}  (each = full {K_FOLDS}-fold CV)")
    print(f"SAVE_PRODUCTION_CHECKPOINTS={SAVE_PRODUCTION}")

    for exp in EXPERIMENTS:
        t0 = time.perf_counter()
        exp_id = exp["id"]
        print("\n" + "=" * 70)
        print(f"EXPERIMENT {exp_id}")
        print(exp["description"])
        print("=" * 70)

        full_dataset, train_ts, val_ts = prepare_carleton_dataloaders(
            DATA_DIR, aug_preset=exp["aug_preset"]
        )
        n_cls = len(full_dataset.classes)

        def model_fn():
            return get_carleton_model(
                num_classes=n_cls,
                unfreeze_layers=exp["unfreeze_layers"],
            )

        cm_path = os.path.join(_RESULTS, f"cm_{exp_id}.png")
        ckpt_sub = None if SAVE_PRODUCTION else f"sweep_tmp_{exp_id}"
        remove_ckpt = not SAVE_PRODUCTION

        stats = cross_validate_with_test(
            full_dataset=full_dataset,
            train_ts=train_ts,
            val_ts=val_ts,
            model_fn=model_fn,
            num_epochs=50,
            k_folds=K_FOLDS,
            backbone_lr=exp["backbone_lr"],
            head_lr=exp["head_lr"],
            label_smoothing=exp["label_smoothing"],
            checkpoint_subdir=ckpt_sub,
            remove_fold_checkpoints=remove_ckpt,
            confusion_matrix_path=cm_path,
            confusion_matrix_title=f"Confusion Matrix — {exp_id}",
        )

        folds = stats["fold_test_accs"]
        duration = time.perf_counter() - t0
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "exp_id": exp_id,
            "description": exp["description"],
            "aug_preset": exp["aug_preset"],
            "unfreeze_layers": exp["unfreeze_layers"],
            "head_lr": exp["head_lr"],
            "backbone_lr": exp["backbone_lr"],
            "label_smoothing": exp["label_smoothing"],
            "mean_test_acc": stats["mean_test_acc"],
            "ci95_half_width": stats["ci95_half_width"],
            "mean_val_acc": stats["mean_val_acc"],
            "macro_f1": stats["macro_f1"],
            "weighted_f1": stats["weighted_f1"],
            "fold1": folds[0] if len(folds) > 0 else "",
            "fold2": folds[1] if len(folds) > 1 else "",
            "fold3": folds[2] if len(folds) > 2 else "",
            "fold4": folds[3] if len(folds) > 3 else "",
            "fold5": folds[4] if len(folds) > 4 else "",
            "duration_s": round(duration, 1),
            "cm_path": cm_path,
        }
        writer.writerow(row)
        f_csv.flush()
        print(f"Finished {exp_id} in {duration/60:.1f} min  |  mean test acc = {stats['mean_test_acc']:.4f}")

        if ckpt_sub and remove_ckpt:
            tmp_dir = os.path.join(MODEL_DIR, ckpt_sub)
            if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
                try:
                    os.rmdir(tmp_dir)
                except OSError:
                    pass

    f_csv.close()
    print("\nAll experiments done. Summary:", summary_csv)
    # Auto-plot
    plot_script = os.path.join(_ROOT, "experiments", "plot_sweep_results.py")
    if os.path.isfile(plot_script):
        import subprocess
        subprocess.run([sys.executable, plot_script], check=False)


if __name__ == "__main__":
    main()
