#!/usr/bin/env python3
"""Regenerate Figs. 2, 3, 4, 5, 6 and 7 at their printed widths."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.labelsize": 9,
    "lines.linewidth": 1.3,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

REPO = Path(__file__).resolve().parents[1]

COLOR_DAR = "#1f4e79"
COLOR_PDS = "#c0504d"
COLOR_NHP = "#4e8b4e"


def fig3() -> None:
    from matplotlib.lines import Line2D
    df = pd.read_csv(REPO / "results/mechanism/direction_retention.csv")
    fig, ax = plt.subplots(figsize=(3.23, 2.35))
    for cohort, c in [("darwin", COLOR_DAR), ("pds77", COLOR_PDS), ("newhandpd", COLOR_NHP)]:
        d_ppr = df[(df.cohort == cohort) & (df.propagator == "PPR")].sort_values("K")
        d_gcn = df[(df.cohort == cohort) & (df.propagator == "GCN")].sort_values("K")
        ax.plot(d_ppr.K, d_ppr.rho_DR, "-",  color=c,
                marker={"darwin": "o", "pds77": "s", "newhandpd": "^"}[cohort],
                markersize=3.5, markevery=3)
        ax.plot(d_gcn.K, d_gcn.rho_DR, "--", color=c,
                marker={"darwin": "o", "pds77": "s", "newhandpd": "^"}[cohort],
                markersize=3.5, markevery=3)
    ax.axhline(0.15, color="gray", linestyle=":", linewidth=0.7)
    ax.text(19.6, 0.17, r"$\alpha=0.15$", fontsize=7, color="gray", ha="right")
    ax.set_xlabel("propagation depth $K$")
    ax.set_ylabel(r"retention $\rho_{DR}$")
    ax.set_xlim(2, 20); ax.set_ylim(0.0, 1.05)
    ax.set_xticks([2, 4, 8, 12, 16, 20])
    ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    leg = [
        Line2D([], [], color=COLOR_DAR, marker="o", markersize=4, label="DARWIN"),
        Line2D([], [], color=COLOR_PDS, marker="s", markersize=4, label="PDS-77"),
        Line2D([], [], color=COLOR_NHP, marker="^", markersize=4, label="NewHandPD"),
        Line2D([], [], color="gray", linestyle="-",  label="PPR"),
        Line2D([], [], color="gray", linestyle="--", label="GCN stack"),
    ]
    ax.legend(handles=leg, loc="center right",
              bbox_to_anchor=(0.99, 0.57), handlelength=1.8, handletextpad=0.5,
              frameon=True, framealpha=0.92, borderpad=0.4)
    out = REPO / "figures" / "fig03_direction_retention.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def fig5() -> None:
    from matplotlib.lines import Line2D
    df = pd.read_csv(REPO / "results/transfer/cross_disease_transfer.csv")
    fig, ax = plt.subplots(figsize=(3.23, 2.35))
    for col, name, c, marker in [
        ("disease_pd_to_darwin",     "PD→DAR", COLOR_DAR, "o"),
        ("disease_darwin_to_pds77",  "DAR→PDS", COLOR_PDS, "s"),
        ("disease_darwin_to_newhandpd", "DAR→NHP", COLOR_NHP, "^"),
    ]:
        d = df[df.experiment == col].sort_values("label_fraction")
        ax.plot(d.label_fraction * 100, d.auroc_transferred, "-", color=c,
                marker=marker, markersize=4, label=f"transferred, {name}")
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10", "25", "50", "100"])
    ax.set_xlim(9.0, 115); ax.set_ylim(0.78, 0.96)
    ax.set_xlabel("target labels used by the probe (%)")
    ax.set_ylabel("AUROC")
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.5)
    out = REPO / "figures" / "fig05_transfer_label_fraction.pdf"
    fig.savefig(out); plt.close(fig)
    print(f"Wrote {out}")


def fig7() -> None:
    df = pd.read_csv(REPO / "results/explanations/graph_aware_deletion_curves.csv")
    fig, ax = plt.subplots(figsize=(3.23, 2.35))
    for name, label, ls, color, marker in [
        ("IG_rebuilt", "IG order, graph rebuilt", "-",  COLOR_DAR, "o"),
        ("IG_fixed",   "IG order, graph fixed",   "-",  COLOR_NHP, "s"),
        ("random_rebuilt", "random order, graph rebuilt", "--", COLOR_PDS, "^"),
    ]:
        d = df[df.order == name].sort_values("families_removed")
        ax.plot(d.families_removed, d.probability, ls, color=color,
                marker=marker, markersize=4, label=label)
    ax.set_xlabel("characteristic families removed")
    ax.set_ylabel("predicted probability")
    ax.set_ylim(0.0, 1.0); ax.set_xlim(0, 6)
    ax.set_xticks(range(0, 7))
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend(loc="upper right", handlelength=1.8, handletextpad=0.5)
    out = REPO / "figures" / "fig07_graph_aware_deletion.pdf"
    fig.savefig(out); plt.close(fig)
    print(f"Wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", nargs="+", type=int, default=[3, 5, 7])
    args = parser.parse_args()
    for n in args.figures:
        {3: fig3, 5: fig5, 7: fig7}.get(n, lambda: print(f"Fig {n} is drawn elsewhere."))()
    return 0


if __name__ == "__main__":
    sys.exit(main())
