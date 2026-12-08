#!/usr/bin/env python3
"""
plot_all_4_kmeans.py

Generates individual 2D log-log convex-hull plots for each of the 4 K-means
variants (k=11) plus a 2x2 side-by-side comparison figure:
  1. Unbiased, Unbalanced  -> figures/scatter_kmeans_loglog.png
  2. Biased, Unbalanced    -> figures/scatter_kmeans_weighted_loglog.png
  3. Unbiased, Balanced    -> figures/scatter_kmeans_unbiased_balanced_loglog.png
  4. Biased, Balanced      -> figures/scatter_kmeans_biased_balanced_loglog.png
  5. 4-Way 2x2 Comparison  -> figures/scatter_kmeans_4way_comparison.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.cluster.vq import kmeans2
from scipy.spatial import ConvexHull, QhullError

from plot_balanced_kmeans import (
    load_data,
    fit_unbiased_balanced_kmeans,
    fit_biased_balanced_kmeans,
    sort_clusters,
    expand_hull_in_log_space,
    FIG_DIR,
)
from plot_weighted_kmeans import weighted_kmeans

PALETTE = [
    "#1f77b4", "#17becf", "#9467bd", "#8c564b", "#2ca02c",
    "#bcbd22", "#e377c2", "#ff7f0e", "#d62728", "#006d77", "#34495e"
]


def fit_unbiased_unbalanced(X_std, k=11, n_init=50):
    best_inertia = np.inf
    best_labels = None
    best_centers = None
    for seed in range(n_init):
        np.random.seed(seed)
        centers, labels = kmeans2(X_std, k, iter=150, minit="++")
        inertia = float(np.sum((X_std - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centers = centers
    return best_labels, best_centers


def draw_panel(ax, df, label_col, centers_data, w, title, prefix, legend_mode="right"):
    total = len(df)
    for cid in range(1, 12):
        mask = (df[label_col] == cid).to_numpy()
        sub = df[mask]
        col = PALETTE[cid - 1]
        pct_cols = len(sub) / total * 100
        pct_rows = float(w[mask].sum() * 100)
        med_c = sub["card"].median()
        med_s = sub["skew"].median()
        leg = f"{prefix}{cid} ({pct_cols:.1f}% cols | {pct_rows:.1f}% rows): C~{med_c:,.0f}, S~{med_s:.2f}"

        x = sub["c_plot"].to_numpy()
        y = sub["s_plot"].to_numpy()
        ax.scatter(x, y, s=15, alpha=0.62, color=col, edgecolors="none", label=leg, zorder=3)

        pts_log = np.column_stack([np.log10(x), np.log10(y)])
        if len(pts_log) >= 3:
            try:
                verts_log = expand_hull_in_log_space(pts_log, pad=0.025)
                verts_data = 10 ** verts_log
                ax.add_patch(Polygon(verts_data, closed=True, facecolor=col, alpha=0.10, edgecolor="none", zorder=2))
                ax.add_patch(Polygon(verts_data, closed=True, facecolor="none", edgecolor=col, linewidth=1.6, zorder=4))
            except QhullError:
                x_min, x_max = x.min(), x.max()
                y_min, y_max = y.min(), y.max()
                ax.add_patch(Polygon(
                    [[x_min * 0.85, y_min * 0.85], [x_max * 1.15, y_min * 0.85],
                     [x_max * 1.15, y_max * 1.15], [x_min * 0.85, y_max * 1.15]],
                    closed=True, facecolor=col, alpha=0.10, edgecolor=col, linewidth=1.6, zorder=2
                ))

        cx, cy = centers_data[cid]
        ax.text(
            cx, cy, f"{prefix}{cid}",
            fontsize=8.5, fontweight="bold", color="white",
            ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="circle,pad=0.2", facecolor=col, edgecolor="black", linewidth=0.8, alpha=0.92)
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.6, 3e8)
    ax.set_ylim(5e-4, 30)
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1.0, 10.0])
    ax.set_yticklabels(["≤10⁻³ (~0)", "10⁻²", "10⁻¹", "10⁰", "10¹"])
    ax.set_xlabel("Cardinality (C) [log scale]", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Zipfian Skew Parameter (s) [log scale]", fontsize=11.5, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=9)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)

    if legend_mode == "right":
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0, frameon=True, fontsize=9
        )
    elif legend_mode == "bottom":
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.14),
            ncol=2, frameon=True, fontsize=8
        )


def save_individual(df, label_col, centers_data, w, title, prefix, filename):
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    draw_panel(ax, df, label_col, centers_data, w, title, prefix, legend_mode="right")
    out_path = os.path.join(FIG_DIR, filename)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def main():
    df = load_data()
    df["c_plot"] = np.maximum(df["card"], 1.0)
    df["s_plot"] = np.maximum(df["skew"], 1e-3)

    lc = np.log10(df["c_plot"].to_numpy())
    ls = np.log10(df["s_plot"].to_numpy())
    X_log = np.column_stack([lc, ls])
    mean = X_log.mean(axis=0)
    std = X_log.std(axis=0)
    X_std = (X_log - mean) / std

    w = df["nrows"].to_numpy()
    w = w / w.sum()

    # 1. Unbiased, Unbalanced
    uu_raw, uu_c_raw = fit_unbiased_unbalanced(X_std, k=11, n_init=50)
    uu_labels, uu_centers = sort_clusters(uu_raw, uu_c_raw, lc, ls, mean, std, k=11)
    df["uu"] = uu_labels

    # 2. Biased, Unbalanced
    bu_raw, bu_c_raw, _ = weighted_kmeans(X_std, w, k=11, n_init=50)
    bu_labels, bu_centers = sort_clusters(bu_raw, bu_c_raw, lc, ls, mean, std, k=11)
    df["bu"] = bu_labels

    # 3. Unbiased, Balanced
    ub_raw, ub_c_raw, _ = fit_unbiased_balanced_kmeans(X_std, k=11, n_init=3, max_iter=15)
    ub_labels, ub_centers = sort_clusters(ub_raw, ub_c_raw, lc, ls, mean, std, k=11)
    df["ub"] = ub_labels

    # 4. Biased, Balanced
    bb_raw, bb_c_raw, _ = fit_biased_balanced_kmeans(X_std, w, k=11, n_init=15, max_iter=30)
    bb_labels, bb_centers = sort_clusters(bb_raw, bb_c_raw, lc, ls, mean, std, k=11)
    df["bb"] = bb_labels

    # Save individual copies of the two balanced variants (the two unbalanced ones already exist, refresh all 4 consistently)
    save_individual(
        df, "uu", uu_centers, w,
        "Unbiased, Unbalanced K-Means (k=11, Equal Point Weight)",
        "K", "scatter_kmeans_loglog.png"
    )
    save_individual(
        df, "bu", bu_centers, w,
        "Biased, Unbalanced K-Means (k=11, w ∝ Trace Length N)",
        "WK", "scatter_kmeans_weighted_loglog.png"
    )
    save_individual(
        df, "ub", ub_centers, w,
        "Unbiased, Balanced K-Means (k=11, Exact 275 Cols / Cluster)",
        "UB", "scatter_kmeans_unbiased_balanced_loglog.png"
    )
    save_individual(
        df, "bb", bb_centers, w,
        "Biased, Balanced K-Means (k=11, ~9.09% Row Volume / Cluster, w ∝ N)",
        "BB", "scatter_kmeans_biased_balanced_loglog.png"
    )

    # Save 2x2 comparison of all 4
    fig, axes = plt.subplots(2, 2, figsize=(20, 17.5))
    draw_panel(
        axes[0, 0], df, "uu", uu_centers, w,
        "1) Unbiased, Unbalanced K-Means (Standard)",
        "K", legend_mode="bottom"
    )
    draw_panel(
        axes[0, 1], df, "bu", bu_centers, w,
        "2) Biased, Unbalanced K-Means (w ∝ Trace Length N)",
        "WK", legend_mode="bottom"
    )
    draw_panel(
        axes[1, 0], df, "ub", ub_centers, w,
        "3) Unbiased, Balanced K-Means (275 Cols / Cluster)",
        "UB", legend_mode="bottom"
    )
    draw_panel(
        axes[1, 1], df, "bb", bb_centers, w,
        "4) Biased, Balanced K-Means (~9.09% Row Volume / Cluster)",
        "BB", legend_mode="bottom"
    )

    plt.suptitle(
        "4-Way K-Means (k=11) Comparison: (Un)Biased × (Un)Balanced in Log-Log Space (3,025 Traces)",
        fontsize=16, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985], h_pad=4.2, w_pad=2.5)
    out_4way = os.path.join(FIG_DIR, "scatter_kmeans_4way_comparison.png")
    plt.savefig(out_4way, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved 4-way comparison to {out_4way}")


if __name__ == "__main__":
    main()
