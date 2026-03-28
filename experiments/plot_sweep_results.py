#!/usr/bin/env python3
"""Bar charts from experiments/results/summary.csv (run after run_hparam_sweep.py)."""

from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CSV = os.path.join(_ROOT, "experiments", "results", "summary.csv")
_OUT = os.path.join(_ROOT, "experiments", "results")


def main():
    if not os.path.isfile(_CSV):
        print(f"No {_CSV} yet; run src/run_hparam_sweep.py first.", file=sys.stderr)
        return 1
    rows = []
    with open(_CSV, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        print("summary.csv is empty.", file=sys.stderr)
        return 1

    labels = [r["exp_id"] for r in rows]
    test_acc = [float(r["mean_test_acc"]) for r in rows]
    ci = [float(r["ci95_half_width"]) for r in rows]
    macro_f1 = [float(r["macro_f1"]) for r in rows]

    os.makedirs(_OUT, exist_ok=True)
    x = range(len(labels))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, test_acc, yerr=ci, capsize=4, color="steelblue", ecolor="black", alpha=0.85)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Mean test accuracy (5-fold)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Hyperparameter sweep — test accuracy ± 95% CI (fold-level)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(_OUT, "sweep_test_accuracy.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    print(f"Saved {p1}")

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.bar(x, macro_f1, color="darkseagreen", alpha=0.9)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=35, ha="right")
    ax2.set_ylabel("Macro F1 (pooled test preds)")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Hyperparameter sweep — macro F1")
    ax2.grid(axis="y", alpha=0.3)
    fig2.tight_layout()
    p2 = os.path.join(_OUT, "sweep_macro_f1.png")
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)
    print(f"Saved {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
