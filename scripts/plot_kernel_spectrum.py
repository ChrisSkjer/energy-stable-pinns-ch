"""Figure for the kernel test (scripts/kernel_spectrum.py output) in the notes.

(a) 2D noise amp1, hard IC: feature-kernel spectrum at init and at the end.
(b) Same runs: effective rank of the end feature kernel vs space-time u error.
(c) 1D cosine, heat and CH: alignment of the end kernel with the init kernel.

Usage: python scripts/plot_kernel_spectrum.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.plotting import LINE_COLORS, LINE_MARKERS  # noqa: E402

ROOT = os.path.join("results", "kernel_analysis")
OUT = os.path.join("Report", "Research_Notes", "figures", "_kernel", "kernel_spectrum.pdf")
RUNS = os.path.join("results", "pinn_models")

LABELS = {
    "none": "none", "init_only": "init only", "slow_readout": "slow readout only",
    "all_slower": "all layers slower", "full_osic": r"full, $s=\max|u_0|$",
    "s_x0.25": r"$s\times0.25$", "s_x0.05": r"$s\times0.05$",
}


def run_error(run_name: str) -> float:
    for dirpath, dirnames, _ in os.walk(RUNS):
        if run_name in dirnames:
            with open(os.path.join(dirpath, run_name, "metrics.json")) as f:
                return 100 * json.load(f)["vs_fem_fields"]["rel_l2_u_spacetime"]
    raise FileNotFoundError(run_name)


def main() -> None:
    ch = json.load(open(os.path.join(ROOT, "ch_noise_amp1", "summary.json")))
    c1 = json.load(open(os.path.join(ROOT, "cosine_1d", "summary.json")))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 0.8]})

    # (a) spectra
    ax = axes[0]
    init = np.load(os.path.join(ROOT, "ch_noise_amp1", "none.npz"))["eig_feature_init"]
    ax.semilogy(np.arange(1, len(init) + 1), init / init[0], color="black", ls="--", lw=1.5, label="init (all runs)")
    for k, name in enumerate(["none", "slow_readout", "full_osic", "s_x0.05"]):
        lam = np.load(os.path.join(ROOT, "ch_noise_amp1", f"{name}.npz"))["eig_feature_final"]
        ax.semilogy(np.arange(1, len(lam) + 1), lam / lam[0], color=LINE_COLORS[k], lw=2,
                    marker=LINE_MARKERS[k], markersize=5, markevery=20, label=f"end, {LABELS[name]}")
    ax.set_xlim(0, 205)
    ax.set_ylim(1e-14, 2)
    ax.set_xlabel("eigenvalue index $i$")
    ax.set_ylabel(r"$\lambda_i/\lambda_1$ of the feature kernel")
    ax.set_title("(a) 2D noise: feature-kernel spectrum", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    # (b) effective rank vs error
    ax = axes[1]
    for name, s in ch.items():
        err = run_error(s["run"])
        r = s["final"]["feature"]["eff_rank"]
        ax.plot(err, r, "o", color=LINE_COLORS[0], markersize=8)
        # (dx, dy) in points and alignment, placed by hand so no label covers a marker.
        dx, dy, ha = {
            "none": (8, 8, "left"), "all_slower": (-8, -12, "right"), "init_only": (-8, 10, "right"),
            "slow_readout": (-8, 10, "right"), "full_osic": (8, 0, "left"),
            "s_x0.25": (8, -10, "left"), "s_x0.05": (0, 11, "center"),
        }[name]
        ax.annotate(LABELS[name], (err, r), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                    va="center", ha=ha)
    init_rank = next(iter(ch.values()))["init"]["feature"]["eff_rank"]
    ax.axhline(init_rank, color="black", ls="--", lw=1)
    ax.text(0.6, init_rank + 0.25, "init", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 40)
    ax.set_ylim(3, 13.4)
    ax.set_xlabel(r"space-time rel. $L^2$ error of $u$ vs FEM (%)")
    ax.set_ylabel("effective rank, end feature kernel")
    ax.set_title("(b) 2D noise: richer features, lower error", fontsize=10)

    # (c) 1D alignment
    ax = axes[2]
    cats = [("none", "none"), ("osic", r"$s=\max|u_0|$"), ("s0.0025", r"$s=0.0025$")]
    for k, pde in enumerate(["heat", "ch"]):
        vals = [c1[f"{pde}_{c}"]["change_full"]["alignment"] for c, _ in cats]
        x = np.arange(len(cats)) + (k - 0.5) * 0.18
        ax.plot(x, vals, ls="none", marker=LINE_MARKERS[k], color=LINE_COLORS[k], markersize=8,
                label="heat" if pde == "heat" else "Cahn–Hilliard")
    ax.set_xticks(np.arange(len(cats)), [c for _, c in cats])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel(r"alignment of $K_{\mathrm{end}}$ with $K_0$")
    ax.set_title("(c) 1D cosine: kernel change", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    for ax in axes:
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=130)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
