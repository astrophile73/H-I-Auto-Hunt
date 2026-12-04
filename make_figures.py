#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Figure: completeness of injected absorption lines versus
their peak per-channel S/N, for narrow (FWHM < 15 km/s) and broad (FWHM > 30 km/s)
lines, comparing the CNN with the matched filter and the N-sigma cut.

It reads only the stored run records (r2a_runs/w2_physical_seed{42,1,7}.json), so
it needs no data and no GPU, and it reproduces the figure exactly from the deposit.
Each curve is the mean over the three pointing splits; the band spans their
minimum to maximum.

    python make_figures.py            # -> figures/fig_completeness.{pdf,png} + .csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
RUNS = BASE / "r2a_runs"
OUT = BASE / "figures"
SEEDS = (42, 1, 7)

# Categorical slots 1-3 of the validated reference order (blue, orange, aqua).
# Identity is also carried by line style and marker, so the figure survives
# greyscale print and colour-vision deficiency.
DETECTORS = [
    ("cnn", "1D CNN", "#257de0", "-", "o"),
    ("mf", "Matched filter", "#f47230", "--", "s"),
    ("nsigma", "N-sigma (1 channel)", "#00b894", ":", "^"),
]
CLASSES = [
    ("narrow", r"Narrow lines (FWHM < 15 km s$^{-1}$)"),
    ("broad", r"Broad lines (FWHM > 30 km s$^{-1}$)"),
]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def load():
    """completeness[det][cls] -> (snr array, per-seed matrix [n_seeds, n_snr])."""
    recs = [json.loads((RUNS / f"w2_physical_seed{s}.json").read_text())["metrics"]["detectors"]
            for s in SEEDS]
    out = {}
    for det, *_ in DETECTORS:
        out[det] = {}
        for cls, _ in CLASSES:
            snr = sorted(recs[0][det]["completeness_vs_snr"][cls], key=float)
            mat = np.array([[r[det]["completeness_vs_snr"][cls][k] for k in snr] for r in recs])
            out[det][cls] = (np.array([float(k) for k in snr]), mat)
    return out


def main():
    data = load()
    OUT.mkdir(exist_ok=True)

    plt.rcParams.update({
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "text.color": TEXT, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=True)

    for ax, (cls, title) in zip(axes, CLASSES):
        for det, label, color, ls, mk in DETECTORS:
            x, mat = data[det][cls]
            mean, lo, hi = mat.mean(0), mat.min(0), mat.max(0)
            ax.fill_between(x, lo, hi, color=color, alpha=0.16, linewidth=0, zorder=1)
            ax.plot(x, mean, color=color, linestyle=ls, linewidth=1.5, marker=mk,
                    markersize=4.5, markeredgecolor="white", markeredgewidth=0.8,
                    label=label, zorder=3, solid_capstyle="round", dash_capstyle="round")
        ax.set_title(title, color=TEXT, pad=4)
        ax.set_xlabel("Injected peak S/N (per channel)")
        ax.set_xlim(1.6, 12.4)
        ax.set_xticks([2, 3, 4, 5, 6, 8, 10, 12])
        ax.set_ylim(-0.02, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)

    axes[0].set_ylabel("Completeness")

    # The narrow-panel curves run too close for clean direct labels, so the legend sits in
    # that panel's empty lower right, beside the region where the methods differ. Line
    # style and marker repeat the identity for greyscale print.
    axes[0].legend(loc="lower right", frameon=False, handlelength=2.6, borderaxespad=0.3)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_completeness.pdf")
    fig.savefig(OUT / "fig_completeness.png", dpi=300)
    plt.close(fig)

    # Table view of exactly what is plotted.
    with open(OUT / "fig_completeness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["line_class", "detector", "peak_snr", "mean", "min", "max"] +
                   [f"seed_{s}" for s in SEEDS])
        for cls, _ in CLASSES:
            for det, *_ in DETECTORS:
                x, mat = data[det][cls]
                for j, s in enumerate(x):
                    w.writerow([cls, det, f"{s:g}", f"{mat[:, j].mean():.4f}",
                                f"{mat[:, j].min():.4f}", f"{mat[:, j].max():.4f}"] +
                               [f"{v:.4f}" for v in mat[:, j]])
    print(f"Wrote {OUT / 'fig_completeness.pdf'}, .png and .csv")


if __name__ == "__main__":
    main()
