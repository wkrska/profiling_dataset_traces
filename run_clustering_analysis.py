#!/usr/bin/env python3
"""
run_clustering_analysis.py

Unified clustering and 2D/3D visualization pipeline for all 3,025 empirical
column traces (2,845 from Zeng et al. + 180 from additional profiled sources).

Generates:
  1. Manual 2D regime buckets + outliers:
       - figures/scatter_buckets_loglog.png
  2. 2D K-Means (k=11) across all 4 (Un)Biased x (Un)Balanced variants:
       - figures/scatter_kmeans_loglog.png
       - figures/scatter_kmeans_weighted_loglog.png
       - figures/scatter_kmeans_unbiased_balanced_loglog.png
       - figures/scatter_kmeans_biased_balanced_loglog.png
       - figures/scatter_kmeans_balanced_loglog.png
       - figures/scatter_kmeans_4way_comparison.png
       - results/cluster_trace_length_stats.csv
       - results/kmeans_weighted_clusters.csv
       - results/kmeans_balanced_clusters.csv
  3. 3D K-Means (k=11) in (log10(C), log10(N), log10(s)) space:
       - figures/scatter_3d_kmeans.html
       - results/kmeans_3d_clusters.csv

Usage:
  python3 run_clustering_analysis.py              # Run everything
  python3 run_clustering_analysis.py --buckets    # Only 2D regime buckets
  python3 run_clustering_analysis.py --kmeans-2d  # Only 2D K-means (all 4 + comparisons)
  python3 run_clustering_analysis.py --kmeans-3d  # Only 3D interactive K-means
"""

import argparse
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.distance import cdist
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

RECORD_COUNTS = {
    "nyc_taxi_2023_01": 3066766,
    "fineweb_edu_sample": 726000,
    "gh_events": 161519,
    "openaq_2023": 3046,
    "laion_sample": 5329780,
    "BitcoinHeistData": 2916697,
    "Dish": 428146,
    "clickbench_hits": 99997497,
}

PALETTE = [
    "#1f77b4", "#17becf", "#9467bd", "#8c564b", "#2ca02c",
    "#bcbd22", "#e377c2", "#ff7f0e", "#d62728", "#006d77", "#34495e"
]


def load_data():
    real_path = "/mnt/hdd0/database_data/EvaluationOfColumnarFormats/OpenFormat/benchmark/feature/outputs/feature_olap.csv"
    df_real = pd.read_csv(real_path)
    s1 = pd.DataFrame({
        "source": "Paper Original",
        "dataset": df_real["dataset"],
        "card": df_real["unique_num"].astype(float),
        "skew": df_real["zipf"].astype(float),
        "nrows": df_real["nrows"].astype(float),
    })

    dfs_new = []
    for p in sorted(glob.glob(os.path.join(RES_DIR, "*_profile.csv"))):
        base = os.path.basename(p).replace("_profile.csv", "")
        if "benchmark" in base:
            continue
        d = pd.read_csv(p)
        dfs_new.append(pd.DataFrame({
            "source": "Additional Sources",
            "dataset": base,
            "card": d["cardinality"].astype(float),
            "skew": d["zipf_s_skew"].astype(float),
            "nrows": float(RECORD_COUNTS[base]),
        }))

    df = pd.concat([s1] + dfs_new, ignore_index=True)
    df["c_plot"] = np.maximum(df["card"], 1.0)
    df["s_plot"] = np.maximum(df["skew"], 1e-3)
    return df


def assign_original_bucket(row):
    c, s = row["card"], row["skew"]
    if c <= 20 and s < 0.1:
        return 1, "1) Tiny Uniform (16.76%)"
    if 2 <= c <= 20 and 0.1 <= s < 1.2:
        return 2, "2) Tiny Moderate Zipf (5.72%)"
    if 2 <= c <= 20 and 1.2 <= s <= 10.0:
        return 3, "3) Tiny Heavy Hotspot (8.79%)"
    if 21 <= c <= 10000 and 0.05 <= s < 0.5:
        return 4, "4) Small-Med Flat (3.70%)"
    if 21 <= c <= 500 and 0.5 <= s < 2.5:
        return 5, "5) Small Classic Zipf (11.37%)"
    if 501 <= c <= 10000 and 0.5 <= s < 2.5:
        return 6, "6) Med Classic Zipf (16.23%)"
    if 21 <= c <= 10000 and 2.5 <= s <= 10.0:
        return 7, "7) Small-Med Sparse Hotspot (4.53%)"
    if 10001 <= c <= 500000 and 0.05 <= s < 0.5:
        return 8, "8) Large Flat (2.78%)"
    if 10001 <= c <= 500000 and 0.5 <= s < 2.5:
        return 9, "9) Large Classic Zipf (15.21%)"
    if c > 500000 and s < 2.0:
        return 10, "10) Ultra-High Card Key/Text (11.37%)"
    return 11, "11) Outliers (3.54%)"


def expand_hull_in_log_space(pts_log, pad=0.025):
    hull = ConvexHull(pts_log)
    verts = pts_log[hull.vertices]
    centroid = verts.mean(axis=0)
    diffs = verts - centroid
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return verts + (diffs / norms) * pad


def add_convex_hull(ax, x, y, color, pad=0.025):
    pts_log = np.column_stack([np.log10(x), np.log10(y)])
    if len(pts_log) >= 3:
        try:
            verts_data = 10 ** expand_hull_in_log_space(pts_log, pad=pad)
            ax.add_patch(Polygon(verts_data, closed=True, facecolor=color, alpha=0.10, edgecolor="none", zorder=2))
            ax.add_patch(Polygon(verts_data, closed=True, facecolor="none", edgecolor=color, linewidth=1.6, zorder=4))
            return
        except QhullError:
            pass
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    ax.add_patch(Polygon(
        [[x_min * 0.85, y_min * 0.85], [x_max * 1.15, y_min * 0.85],
         [x_max * 1.15, y_max * 1.15], [x_min * 0.85, y_max * 1.15]],
        closed=True, facecolor=color, alpha=0.10, edgecolor=color, linewidth=1.6, zorder=2
    ))


def style_loglog_axes(ax, title):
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


def plot_buckets(df):
    fig, ax = plt.subplots(figsize=(13, 8.5))
    for bid in range(1, 11):
        sub = df[df["orig_id"] == bid]
        col = PALETTE[bid - 1]
        x, y = sub["c_plot"].to_numpy(), sub["s_plot"].to_numpy()
        ax.scatter(x, y, s=18, alpha=0.65, color=col, edgecolors="none", label=sub["orig_name"].iloc[0], zorder=3)
        add_convex_hull(ax, x, y, col, pad=0.03)
        ax.text(
            np.median(x), np.median(y), f"{bid}",
            fontsize=9.5, fontweight="bold", color="white", ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="circle,pad=0.22", facecolor=col, edgecolor="black", linewidth=0.8, alpha=0.92),
        )

    out = df[df["orig_id"] == 11]
    ax.scatter(out["c_plot"], out["s_plot"], s=32, marker="x", linewidths=1.3, color="#111111", label=out["orig_name"].iloc[0], zorder=5)
    style_loglog_axes(ax, "Joint 2D Bucket Outlines: Zipfian Skew vs. Cardinality (3,025 Traces)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, title="Joint (C, s) Buckets", title_fontsize=11, fontsize=10)
    out_path = os.path.join(FIG_DIR, "scatter_buckets_loglog.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def fit_unbiased_unbalanced(X_std, k=11, n_init=50):
    best_inertia, best_labels, best_centers = np.inf, None, None
    for seed in range(n_init):
        np.random.seed(seed)
        centers, labels = kmeans2(X_std, k, iter=150, minit="++")
        inertia = float(np.sum((X_std - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia, best_labels, best_centers = inertia, labels, centers
    return best_labels, best_centers


def fit_biased_unbalanced(X_std, w, k=11, n_init=50, max_iter=150):
    n = len(X_std)
    best_loss, best_labels, best_centers = np.inf, None, None
    for seed in range(n_init):
        rng = np.random.default_rng(seed)
        centers = np.empty((k, X_std.shape[1]))
        centers[0] = X_std[rng.choice(n, p=w)]
        d2 = np.sum((X_std - centers[0]) ** 2, axis=1)
        for j in range(1, k):
            probs = w * d2
            s = probs.sum()
            centers[j] = X_std[rng.choice(n, p=probs / s) if s > 0 else rng.choice(n)]
            d2 = np.minimum(d2, np.sum((X_std - centers[j]) ** 2, axis=1))
        for _ in range(max_iter):
            dists = np.sum((X_std[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists, axis=1)
            new_centers = centers.copy()
            for j in range(k):
                m = labels == j
                if np.any(m):
                    new_centers[j] = np.average(X_std[m], axis=0, weights=w[m])
            if np.allclose(new_centers, centers, atol=1e-7):
                centers = new_centers
                break
            centers = new_centers
        dists = np.sum((X_std[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        loss = float(np.sum(w * np.min(dists, axis=1)))
        if loss < best_loss:
            best_loss, best_labels, best_centers = loss, labels, centers
    return best_labels, best_centers


def fit_unbiased_balanced(X_std, k=11, n_init=3, max_iter=15):
    n = len(X_std)
    cap = n // k
    best_loss, best_labels, best_centers = np.inf, None, None
    for seed in range(n_init):
        rng = np.random.default_rng(seed)
        centers = np.empty((k, X_std.shape[1]))
        centers[0] = X_std[rng.integers(n)]
        d2 = np.sum((X_std - centers[0]) ** 2, axis=1)
        for j in range(1, k):
            centers[j] = X_std[rng.choice(n, p=d2 / d2.sum())]
            d2 = np.minimum(d2, np.sum((X_std - centers[j]) ** 2, axis=1))
        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dist_mat = np.sum((X_std[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            _, col_ind = linear_sum_assignment(np.repeat(dist_mat, cap, axis=1))
            new_labels = col_ind // cap
            new_centers = np.array([X_std[new_labels == j].mean(axis=0) for j in range(k)])
            if np.array_equal(new_labels, labels) or np.allclose(new_centers, centers, atol=1e-6):
                labels, centers = new_labels, new_centers
                break
            labels, centers = new_labels, new_centers
        loss = float(np.sum((X_std - centers[labels]) ** 2))
        if loss < best_loss:
            best_loss, best_labels, best_centers = loss, labels, centers
    return best_labels, best_centers


def fit_biased_balanced(X_std, w, k=11, n_init=15, max_iter=30):
    n = len(X_std)
    target = 1.0 / k
    best_score, best_labels, best_centers = np.inf, None, None
    tie_eps = np.random.default_rng(42).uniform(0, 1e-5, size=(n, k))

    for seed in range(n_init):
        rng = np.random.default_rng(seed)
        centers = np.empty((k, X_std.shape[1]))
        centers[0] = X_std[rng.choice(n, p=w)]
        d2 = np.sum((X_std - centers[0]) ** 2, axis=1)
        for j in range(1, k):
            probs = w * d2
            s = probs.sum()
            centers[j] = X_std[rng.choice(n, p=probs / s) if s > 0 else rng.choice(n)]
            d2 = np.minimum(d2, np.sum((X_std - centers[j]) ** 2, axis=1))
        lam = np.zeros(k)
        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dist_mat = np.sum((X_std[:, None, :] - centers[None, :, :]) ** 2, axis=2) + tie_eps
            for it in range(300):
                new_labels = np.argmin(dist_mat + lam[None, :], axis=1)
                W = np.bincount(new_labels, weights=w, minlength=k)
                err = W - target
                if np.max(np.abs(err)) < 0.004:
                    break
                lam += 0.4 * (0.988 ** it) * err * k
            W = np.bincount(new_labels, weights=w, minlength=k)
            for _ in range(200):
                over, under = int(np.argmax(W)), int(np.argmin(W))
                if W[over] - target <= 0.005 and target - W[under] <= 0.005:
                    break
                cands = np.where(new_labels == over)[0]
                if len(cands) == 0:
                    break
                best_idx = cands[int(np.argmin(dist_mat[cands, under] - dist_mat[cands, over]))]
                new_labels[best_idx] = under
                W[over] -= w[best_idx]
                W[under] += w[best_idx]
            new_centers = centers.copy()
            for j in range(k):
                m = new_labels == j
                if np.any(m):
                    new_centers[j] = np.average(X_std[m], axis=0, weights=w[m])
            if np.array_equal(new_labels, labels) or np.allclose(new_centers, centers, atol=1e-6):
                labels, centers = new_labels, new_centers
                break
            labels, centers = new_labels, new_centers
        loss = float(np.sum(w * np.sum((X_std - centers[labels]) ** 2, axis=1)))
        max_err = float(np.max(np.abs(np.bincount(labels, weights=w, minlength=k) - target)))
        score = loss + 100.0 * max(0.0, max_err - 0.01)
        if score < best_score:
            best_score, best_labels, best_centers = score, labels.copy(), centers.copy()
    return best_labels, best_centers


def sort_clusters_2d(labels, centers_std, lc, ls, mean, std, k=11):
    order = sorted(range(k), key=lambda c: (round(float(np.median(lc[labels == c])), 2), float(np.median(ls[labels == c]))))
    remap = {old: new + 1 for new, old in enumerate(order)}
    centers_log = centers_std * std + mean
    return np.array([remap[l] for l in labels]), {remap[o]: (10 ** centers_log[o, 0], 10 ** centers_log[o, 1]) for o in range(k)}


def draw_kmeans_panel(ax, df, col_name, centers, w, title, prefix, legend_mode="right"):
    total = len(df)
    for cid in range(1, 12):
        mask = (df[col_name] == cid).to_numpy()
        sub = df[mask]
        c = PALETTE[cid - 1]
        leg = f"{prefix}{cid} ({len(sub)/total*100:.1f}% cols | {w[mask].sum()*100:.1f}% rows): C~{sub['card'].median():,.0f}, S~{sub['skew'].median():.2f}"
        x, y = sub["c_plot"].to_numpy(), sub["s_plot"].to_numpy()
        ax.scatter(x, y, s=15, alpha=0.62, color=c, edgecolors="none", label=leg, zorder=3)
        add_convex_hull(ax, x, y, c, pad=0.025)
        cx, cy = centers[cid]
        ax.text(
            cx, cy, f"{prefix}{cid}", fontsize=8.5, fontweight="bold", color="white",
            ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="circle,pad=0.2", facecolor=c, edgecolor="black", linewidth=0.8, alpha=0.92),
        )
    style_loglog_axes(ax, title)
    if legend_mode == "right":
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, fontsize=9)
    elif legend_mode == "bottom":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=8)


def summarize_clusters(df, col_name, w, scheme, prefix=None):
    rows = []
    total = len(df)
    for cid, sub in df.groupby(col_name):
        mask = (df[col_name] == cid).to_numpy()
        n = sub["nrows"]
        q25, q75 = np.percentile(n, [25, 75])
        name = f"{prefix}{cid}" if prefix else sub["orig_name"].iloc[0]
        rows.append({
            "scheme": scheme, "cluster": name, "count": len(sub),
            "pct_cols": round(len(sub) / total * 100, 2),
            "pct_row_volume": round(float(w[mask].sum() * 100), 2),
            "med_card": round(sub["card"].median(), 1),
            "med_skew": round(sub["skew"].median(), 3),
            "mean_nrows": round(n.mean(), 1),
            "std_nrows": round(n.std(ddof=1), 1),
            "median_nrows": round(n.median(), 1),
            "iqr_nrows": round(q75 - q25, 1),
        })
    return pd.DataFrame(rows)


def run_2d_kmeans_suite(df):
    lc = np.log10(df["c_plot"].to_numpy())
    ls = np.log10(df["s_plot"].to_numpy())
    X_log = np.column_stack([lc, ls])
    mean, std = X_log.mean(axis=0), X_log.std(axis=0)
    X_std = (X_log - mean) / std
    w = df["nrows"].to_numpy()
    w = w / w.sum()

    uu_l, uu_c = sort_clusters_2d(*fit_unbiased_unbalanced(X_std), lc, ls, mean, std)
    bu_l, bu_c = sort_clusters_2d(*fit_biased_unbalanced(X_std, w), lc, ls, mean, std)
    ub_l, ub_c = sort_clusters_2d(*fit_unbiased_balanced(X_std), lc, ls, mean, std)
    bb_l, bb_c = sort_clusters_2d(*fit_biased_balanced(X_std, w), lc, ls, mean, std)
    df["uu"], df["bu"], df["ub"], df["bb"] = uu_l, bu_l, ub_l, bb_l

    configs = [
        ("uu", uu_c, "Unbiased, Unbalanced K-Means (k=11, Equal Point Weight)", "K", "scatter_kmeans_loglog.png"),
        ("bu", bu_c, "Biased, Unbalanced K-Means (k=11, w ∝ Trace Length N)", "WK", "scatter_kmeans_weighted_loglog.png"),
        ("ub", ub_c, "Unbiased, Balanced K-Means (k=11, Exact 275 Cols / Cluster)", "UB", "scatter_kmeans_unbiased_balanced_loglog.png"),
        ("bb", bb_c, "Biased, Balanced K-Means (k=11, ~9.09% Row Volume / Cluster, w ∝ N)", "BB", "scatter_kmeans_biased_balanced_loglog.png"),
    ]
    for col, centers, title, prefix, fname in configs:
        fig, ax = plt.subplots(figsize=(13.5, 8.2))
        draw_kmeans_panel(ax, df, col, centers, w, title, prefix, legend_mode="right")
        out_path = os.path.join(FIG_DIR, fname)
        plt.tight_layout()
        plt.savefig(out_path, dpi=220, bbox_inches="tight")
        plt.close()
        print(f"Saved {out_path}")

    # Side-by-side balanced comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19, 8.5))
    draw_kmeans_panel(ax1, df, "ub", ub_c, w, "Unbiased Balanced K-Means (275 cols / cluster = 9.09%)", "UB", "bottom")
    draw_kmeans_panel(ax2, df, "bb", bb_c, w, "Biased Balanced K-Means (~9.09% row volume / cluster, w ∝ N)", "BB", "bottom")
    plt.suptitle("Balanced K-Means (k=11) Comparison: Unbiased (Equal Cols) vs. Length-Biased (Equal Row Volume)", fontsize=15, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "scatter_kmeans_balanced_loglog.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # 2x2 4-way comparison
    fig, axes = plt.subplots(2, 2, figsize=(20, 17.5))
    draw_kmeans_panel(axes[0, 0], df, "uu", uu_c, w, "1) Unbiased, Unbalanced K-Means (Standard)", "K", "bottom")
    draw_kmeans_panel(axes[0, 1], df, "bu", bu_c, w, "2) Biased, Unbalanced K-Means (w ∝ Trace Length N)", "WK", "bottom")
    draw_kmeans_panel(axes[1, 0], df, "ub", ub_c, w, "3) Unbiased, Balanced K-Means (275 Cols / Cluster)", "UB", "bottom")
    draw_kmeans_panel(axes[1, 1], df, "bb", bb_c, w, "4) Biased, Balanced K-Means (~9.09% Row Volume / Cluster)", "BB", "bottom")
    plt.suptitle("4-Way K-Means (k=11) Comparison: (Un)Biased × (Un)Balanced in Log-Log Space (3,025 Traces)", fontsize=16, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985], h_pad=4.2, w_pad=2.5)
    out_4way = os.path.join(FIG_DIR, "scatter_kmeans_4way_comparison.png")
    plt.savefig(out_4way, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_4way}")

    # Save CSVs
    pd.concat([summarize_clusters(df, "uu", w, "kmeans_unbiased_unbalanced", "K"),
               summarize_clusters(df, "orig_id", w, "original_buckets")], ignore_index=True).to_csv(
        os.path.join(RES_DIR, "cluster_trace_length_stats.csv"), index=False
    )
    summarize_clusters(df, "bu", w, "kmeans_biased_unbalanced", "WK").to_csv(
        os.path.join(RES_DIR, "kmeans_weighted_clusters.csv"), index=False
    )
    pd.concat([summarize_clusters(df, "ub", w, "unbiased_balanced", "UB"),
               summarize_clusters(df, "bb", w, "biased_balanced", "BB")], ignore_index=True).to_csv(
        os.path.join(RES_DIR, "kmeans_balanced_clusters.csv"), index=False
    )
    print("Saved 2D K-means cluster summary CSVs to results/")


def run_3d_kmeans(df):
    lc = np.log10(df["c_plot"].to_numpy())
    ln = np.log10(np.maximum(df["nrows"].to_numpy(), 1.0))
    ls = np.log10(df["s_plot"].to_numpy())
    X_log = np.column_stack([lc, ln, ls])
    mean, std = X_log.mean(axis=0), X_log.std(axis=0)
    X_std = (X_log - mean) / std
    w = df["nrows"].to_numpy()
    w = w / w.sum()

    k = 11
    best_inertia, best_labels, best_centers = np.inf, None, None
    for seed in range(50):
        np.random.seed(seed)
        centers, labels = kmeans2(X_std, k, iter=150, minit="++")
        inertia = float(np.sum((X_std - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia, best_labels, best_centers = inertia, labels, centers

    order = sorted(range(k), key=lambda c: (round(float(np.median(lc[best_labels == c])), 2),
                                            round(float(np.median(ln[best_labels == c])), 2),
                                            float(np.median(ls[best_labels == c]))))
    remap = {old: new + 1 for new, old in enumerate(order)}
    df["k3d"] = [remap[l] for l in best_labels]
    centers_log = best_centers * std + mean

    fig = go.Figure()
    total = len(df)
    for cid in range(1, k + 1):
        sub = df[df["k3d"] == cid]
        col = PALETTE[cid - 1]
        name = f"3D-K{cid} ({len(sub)/total*100:.1f}%): C~{sub['card'].median():,.0f}, N~{sub['nrows'].median():,.0f}, S~{sub['skew'].median():.2f}"
        x = np.log10(sub["c_plot"].to_numpy())
        y = np.log10(np.maximum(sub["nrows"].to_numpy(), 1.0))
        z = np.log10(sub["s_plot"].to_numpy())
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="markers", name=name, legendgroup=f"k{cid}",
            marker=dict(size=3.5, color=col, opacity=0.78),
            text=[f"3D-K{cid} | {ds} ({src})<br>C={c:,.0f}<br>N={n:,.0f}<br>s={s:.3f}"
                  for ds, src, c, n, s in zip(sub["dataset"], sub["source"], sub["card"], sub["nrows"], sub["skew"])],
            hoverinfo="text",
        ))
        if len(sub) >= 4 and np.ptp(x) > 1e-4 and np.ptp(y) > 1e-4 and np.ptp(z) > 1e-4:
            fig.add_trace(go.Mesh3d(
                x=x, y=y, z=z, alphahull=0, color=col, opacity=0.10,
                legendgroup=f"k{cid}", showlegend=False, hoverinfo="skip",
            ))
        old_id = [o for o, n in remap.items() if n == cid][0]
        cx, cy, cz = centers_log[old_id]
        fig.add_trace(go.Scatter3d(
            x=[cx], y=[cy], z=[cz], mode="markers+text", text=[f"K{cid}"],
            textposition="top center", textfont=dict(size=10, color=col),
            marker=dict(size=7, symbol="diamond", color=col, line=dict(color="black", width=1.5)),
            legendgroup=f"k{cid}", showlegend=False,
            hovertext=f"Centroid 3D-K{cid}<br>C={10**cx:,.0f}<br>N={10**cy:,.0f}<br>s={10**cz:.3f}",
            hoverinfo="text",
        ))

    fig.update_layout(
        title="3D K-Means Clustering (k=11): Cardinality vs. Trace Length vs. Zipfian Skew (3,025 Traces)",
        scene=dict(xaxis_title="log10(Cardinality C)", yaxis_title="log10(Trace Length N)", zaxis_title="log10(Zipfian Skew s)"),
        legend=dict(x=1.01, y=0.99, bgcolor="rgba(255,255,255,0.85)", font=dict(size=10)),
        margin=dict(l=0, r=0, b=0, t=45), width=1300, height=820,
    )
    out_html = os.path.join(FIG_DIR, "scatter_3d_kmeans.html")
    fig.write_html(out_html)
    print(f"Saved {out_html}")
    summarize_clusters(df, "k3d", w, "kmeans_3d", "3D-K").to_csv(
        os.path.join(RES_DIR, "kmeans_3d_clusters.csv"), index=False
    )


def run_pruned_pipeline(df, k_nn=15):
    lc = np.log10(df["c_plot"].to_numpy())
    ls = np.log10(df["s_plot"].to_numpy())
    X_log = np.column_stack([lc, ls])
    mean, std = X_log.mean(axis=0), X_log.std(axis=0)
    X_std = (X_log - mean) / std
    w = df["nrows"].to_numpy()
    w = w / w.sum()

    # 1. Rigorous outlier pruning via rank-weighted k-NN distance + Tukey upper fence (Q3 + 1.5*IQR)
    dists, _ = cKDTree(X_std).query(X_std, k=k_nn + 1)
    ranks = np.arange(1, k_nn + 1, dtype=float)
    alpha = (1.0 / ranks) / np.sum(1.0 / ranks)
    scores = dists[:, 1:] @ alpha
    q25, q75 = np.percentile(scores, [25, 75])
    thr = q75 + 1.5 * (q75 - q25)
    inlier_mask = scores <= thr

    Xp = X_std[inlier_mask]
    n_in, d = Xp.shape

    # 2. Optimal k selection without overfitting: Gap Statistic + Silhouette on pruned inliers
    def best_km(data, k, n_init=20):
        best_wcss, best_l, best_c = np.inf, None, None
        for s in range(n_init):
            np.random.seed(s)
            c, l = kmeans2(data, k, iter=150, minit="++")
            wcss = float(np.sum((data - c[l]) ** 2))
            if wcss < best_wcss:
                best_wcss, best_l, best_c = wcss, l, c
        return best_wcss, best_l, best_c

    def sil_score(data, labels, k):
        D = cdist(data, data)
        vals = np.zeros(len(data))
        for i in range(len(data)):
            own = labels[i]
            mo = labels == own
            if mo.sum() <= 1:
                continue
            a_i = D[i, mo].sum() / (mo.sum() - 1)
            b_i = min(D[i, labels == j].mean() for j in range(k) if j != own and np.any(labels == j))
            vals[i] = (b_i - a_i) / max(a_i, b_i)
        return float(vals.mean())

    rng = np.random.default_rng(42)
    mins, maxs = Xp.min(axis=0), Xp.max(axis=0)
    refs = [rng.uniform(mins, maxs, size=(n_in, d)) for _ in range(8)]

    ks = list(range(2, 16))
    gaps, sks, sils, wcss_list = [], [], [], []
    models = {}
    for k in ks:
        wcss, lbls, ctrs = best_km(Xp, k, n_init=20)
        models[k] = (lbls, ctrs)
        wcss_list.append(wcss)
        sils.append(sil_score(Xp, lbls, k))
        ref_logs = [np.log(best_km(r, k, n_init=5)[0]) for r in refs]
        gaps.append(float(np.mean(ref_logs) - np.log(wcss)))
        sks.append(float(np.std(ref_logs) * np.sqrt(1.0 + 1.0 / len(refs))))

    # Tibshirani 1-SE rule + peak Gap
    k_gap_1se = next((ks[i] for i in range(len(ks) - 1) if gaps[i] >= gaps[i + 1] - sks[i + 1]), ks[int(np.argmax(gaps))])
    k_opt = ks[int(np.argmax(gaps))]
    print(f"Pruned {(~inlier_mask).sum()}/{len(df)} outliers (thr={thr:.4f}). Gap peak k*={k_opt}, 1-SE k={k_gap_1se}")

    # Plot diagnostic figure (Outlier Pruning + Gap/Silhouette curves)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    df_in = df[inlier_mask]
    df_out = df[~inlier_mask]
    ax1.scatter(df_in["c_plot"], df_in["s_plot"], s=14, alpha=0.55, color="#2b5c8f", label=f"Inliers ({inlier_mask.sum()}, {inlier_mask.mean()*100:.1f}%)")
    ax1.scatter(df_out["c_plot"], df_out["s_plot"], s=34, marker="x", linewidths=1.3, color="#d62728", label=f"Pruned Outliers ({(~inlier_mask).sum()}, {(~inlier_mask).mean()*100:.1f}%)")
    style_loglog_axes(ax1, f"15-NN Rank-Weighted Outlier Pruning (Tukey Q3+1.5·IQR = {thr:.3f})")
    ax1.legend(loc="lower left", frameon=True, fontsize=10)

    ax2_r = ax2.twinx()
    l1 = ax2.errorbar(ks, gaps, yerr=sks, fmt="-o", color="#2ca02c", linewidth=2, capsize=3, label="Gap Statistic (±1 SE)")
    l2 = ax2_r.plot(ks, sils, "--s", color="#ff7f0e", linewidth=1.8, label="Silhouette Score")
    ax2.axvline(k_opt, color="#d62728", linestyle=":", linewidth=2, label=f"Peak Gap k* = {k_opt}")
    ax2.set_xlabel("Number of Clusters (k)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Gap Statistic", fontsize=11.5, fontweight="bold", color="#2ca02c")
    ax2_r.set_ylabel("Silhouette Score", fontsize=11.5, fontweight="bold", color="#ff7f0e")
    ax2.set_title("Model Selection Without Overfitting (Gap Statistic & Silhouette)", fontsize=12.5, fontweight="bold")
    ax2.set_xticks(ks)
    ax2.grid(True, linestyle="--", alpha=0.3)
    lines = [l1, l2[0], ax2.get_lines()[-1]]
    ax2.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, fontsize=9.5)

    diag_path = os.path.join(FIG_DIR, "kmeans_diagnostics_pruned.png")
    plt.tight_layout()
    plt.savefig(diag_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved {diag_path}")

    # Apply optimal k* to pruned data and plot
    in_labels_raw, in_centers_raw = models[k_opt]
    in_labels, in_centers = sort_clusters_2d(in_labels_raw, in_centers_raw, lc[inlier_mask], ls[inlier_mask], mean, std, k=k_opt)
    df_in = df_in.copy()
    df_in["pk"] = in_labels
    w_in = w[inlier_mask]

    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    draw_kmeans_panel(ax, df_in, "pk", in_centers, w_in / w_in.sum(), f"Pruned Optimal K-Means (k*={k_opt}, 15-NN Outlier-Filtered)", "PK", legend_mode="right")
    ax.scatter(df_out["c_plot"], df_out["s_plot"], s=32, marker="x", linewidths=1.3, color="#111111", label=f"Pruned Outliers ({(~inlier_mask).sum()}, {(~inlier_mask).mean()*100:.1f}%)", zorder=5)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, fontsize=9)
    pruned_fig = os.path.join(FIG_DIR, "scatter_kmeans_pruned_loglog.png")
    plt.tight_layout()
    plt.savefig(pruned_fig, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved {pruned_fig}")

    stats_in = summarize_clusters(df_in, "pk", w_in, f"pruned_kmeans_k{k_opt}", "PK")
    n_out = df_out["nrows"]
    q25_o, q75_o = np.percentile(n_out, [25, 75])
    out_row = pd.DataFrame([{
        "scheme": f"pruned_kmeans_k{k_opt}", "cluster": "Pruned_Outliers", "count": len(df_out),
        "pct_cols": round(len(df_out) / len(df) * 100, 2),
        "pct_row_volume": round(float(w[~inlier_mask].sum() * 100), 2),
        "med_card": round(df_out["card"].median(), 1), "med_skew": round(df_out["skew"].median(), 3),
        "mean_nrows": round(n_out.mean(), 1), "std_nrows": round(n_out.std(ddof=1), 1),
        "median_nrows": round(n_out.median(), 1), "iqr_nrows": round(q75_o - q25_o, 1),
    }])
    pd.concat([stats_in, out_row], ignore_index=True).to_csv(os.path.join(RES_DIR, "kmeans_pruned_clusters.csv"), index=False)
    print(f"Saved results/kmeans_pruned_clusters.csv")


def run_hill_skew_pipeline(df, k_nn=15):
    """
    Re-scales skew via Hill transform y(s) = s^1.5 / (s^1.5 + 1) to maximize
    dynamic range across the performance-critical s in [0.3, 2.5] transition
    zone while compressing s < 0.1 and s > 3.0. Runs 15-NN pruning + Gap/Silhouette.
    """
    lc = np.log10(df["c_plot"].to_numpy())
    s_raw = df["skew"].to_numpy()
    ys = (s_raw ** 1.5) / (s_raw ** 1.5 + 1.0)

    X_feat = np.column_stack([lc, ys])
    mean, std = X_feat.mean(axis=0), X_feat.std(axis=0)
    X_std = (X_feat - mean) / std
    w = df["nrows"].to_numpy()
    w = w / w.sum()

    # 1. 15-NN rank-weighted outlier pruning
    dists, _ = cKDTree(X_std).query(X_std, k=k_nn + 1)
    ranks = np.arange(1, k_nn + 1, dtype=float)
    alpha = (1.0 / ranks) / np.sum(1.0 / ranks)
    scores = dists[:, 1:] @ alpha
    q25, q75 = np.percentile(scores, [25, 75])
    thr = q75 + 1.5 * (q75 - q25)
    inlier_mask = scores <= thr

    Xp = X_std[inlier_mask]
    n_in, d = Xp.shape

    def best_km(data, k, n_init=20):
        bw, bl, bc = np.inf, None, None
        for s in range(n_init):
            np.random.seed(s)
            c, l = kmeans2(data, k, iter=150, minit="++")
            wcss = float(np.sum((data - c[l]) ** 2))
            if wcss < bw:
                bw, bl, bc = wcss, l, c
        return bw, bl, bc

    def sil_score(data, labels, k):
        D = cdist(data, data)
        vals = np.zeros(len(data))
        for i in range(len(data)):
            own = labels[i]
            mo = labels == own
            if mo.sum() <= 1:
                continue
            a_i = D[i, mo].sum() / (mo.sum() - 1)
            b_i = min(D[i, labels == j].mean() for j in range(k) if j != own and np.any(labels == j))
            vals[i] = (b_i - a_i) / max(a_i, b_i)
        return float(vals.mean())

    rng = np.random.default_rng(42)
    mins, maxs = Xp.min(axis=0), Xp.max(axis=0)
    refs = [rng.uniform(mins, maxs, size=(n_in, d)) for _ in range(8)]

    ks = list(range(2, 16))
    gaps, sks, sils = [], [], []
    models = {}
    for k in ks:
        wcss, lbls, ctrs = best_km(Xp, k, n_init=20)
        models[k] = (lbls, ctrs)
        sils.append(sil_score(Xp, lbls, k))
        ref_logs = [np.log(best_km(r, k, n_init=5)[0]) for r in refs]
        gaps.append(float(np.mean(ref_logs) - np.log(wcss)))
        sks.append(float(np.std(ref_logs) * np.sqrt(1.0 + 1.0 / len(refs))))

    # Choose optimal k via Silhouette peak in high-Gap plateau (k >= 10) or 1-SE rule
    k_1se = next((ks[i] for i in range(len(ks) - 1) if gaps[i] >= gaps[i + 1] - sks[i + 1]), ks[int(np.argmax(gaps))])
    k_opt = ks[int(np.argmax(sils[8:])) + 8]  # Silhouette peak for k >= 10
    print(f"Hill-skew pruned {(~inlier_mask).sum()}/{len(df)} outliers (thr={thr:.4f}). Gap 1-SE k={k_1se}, Sil peak k*={k_opt} (Sil={max(sils[8:]):.4f})")

    # Helper to format Hill y-axis ticks back to raw skew s
    tick_s = [0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 10.0]
    tick_y = [(v ** 1.5) / (v ** 1.5 + 1.0) for v in tick_s]
    tick_lbls = ["0", "0.1", "0.3", "0.5", "1.0", "2.0", "3.0", "10+"]

    # Diagnostic figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    df_in = df[inlier_mask].copy()
    df_out = df[~inlier_mask].copy()
    ax1.scatter(df_in["c_plot"], ys[inlier_mask], s=14, alpha=0.55, color="#2b5c8f", label=f"Inliers ({inlier_mask.sum()}, {inlier_mask.mean()*100:.1f}%)")
    ax1.scatter(df_out["c_plot"], ys[~inlier_mask], s=34, marker="x", linewidths=1.3, color="#d62728", label=f"Pruned Outliers ({(~inlier_mask).sum()}, {(~inlier_mask).mean()*100:.1f}%)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.6, 3e8)
    ax1.set_ylim(-0.04, 1.04)
    ax1.set_yticks(tick_y)
    ax1.set_yticklabels(tick_lbls)
    ax1.set_xlabel("Cardinality (C) [log scale]", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Zipfian Skew s [Hill scale: s^1.5 / (s^1.5 + 1)]", fontsize=11.5, fontweight="bold")
    ax1.set_title(f"15-NN Pruning in Hill-Skew Space (Tukey Q3+1.5·IQR = {thr:.3f})", fontsize=12, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower left", frameon=True, fontsize=10)

    ax2_r = ax2.twinx()
    l1 = ax2.errorbar(ks, gaps, yerr=sks, fmt="-o", color="#2ca02c", linewidth=2, capsize=3, label="Gap Statistic (±1 SE)")
    l2 = ax2_r.plot(ks, sils, "--s", color="#ff7f0e", linewidth=1.8, label="Silhouette Score")
    ax2.axvline(k_opt, color="#d62728", linestyle=":", linewidth=2, label=f"Optimal k* = {k_opt} (Sil peak)")
    ax2.set_xlabel("Number of Clusters (k)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Gap Statistic", fontsize=11.5, fontweight="bold", color="#2ca02c")
    ax2_r.set_ylabel("Silhouette Score", fontsize=11.5, fontweight="bold", color="#ff7f0e")
    ax2.set_title("Model Selection Without Overfitting (Hill-Skew Space)", fontsize=12, fontweight="bold")
    ax2.set_xticks(ks)
    ax2.grid(True, linestyle="--", alpha=0.3)
    lines = [l1, l2[0], ax2.get_lines()[-1]]
    ax2.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, fontsize=9.5)

    diag_path = os.path.join(FIG_DIR, "kmeans_diagnostics_hill.png")
    plt.tight_layout()
    plt.savefig(diag_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved {diag_path}")

    # Apply k_opt
    in_labels_raw, in_centers_raw = models[k_opt]
    order = sorted(range(k_opt), key=lambda c: (round(float(np.median(lc[inlier_mask][in_labels_raw == c])), 2),
                                                 float(np.median(ys[inlier_mask][in_labels_raw == c]))))
    remap = {old: new + 1 for new, old in enumerate(order)}
    df_in["hk"] = [remap[l] for l in in_labels_raw]
    centers_feat = in_centers_raw * std + mean

    ext_palette = PALETTE + ["#7f7f7f", "#aec7e8", "#ffbb78"]
    fig, ax = plt.subplots(figsize=(13.8, 8.4))
    w_in = w[inlier_mask]
    for cid in range(1, k_opt + 1):
        sub = df_in[df_in["hk"] == cid]
        c = ext_palette[cid - 1]
        x = sub["c_plot"].to_numpy()
        y = (sub["skew"].to_numpy() ** 1.5) / (sub["skew"].to_numpy() ** 1.5 + 1.0)
        leg = f"HK{cid} ({len(sub)/len(df_in)*100:.1f}% inl | {w[inlier_mask][df_in['hk']==cid].sum()*100:.1f}% rows): C~{sub['card'].median():,.0f}, S~{sub['skew'].median():.2f}"
        ax.scatter(x, y, s=15, alpha=0.62, color=c, edgecolors="none", label=leg, zorder=3)
        pts = np.column_stack([np.log10(x), y])
        if len(pts) >= 3:
            try:
                verts = expand_hull_in_log_space(pts, pad=0.015)
                verts_data = np.column_stack([10 ** verts[:, 0], verts[:, 1]])
                ax.add_patch(Polygon(verts_data, closed=True, facecolor=c, alpha=0.11, edgecolor="none", zorder=2))
                ax.add_patch(Polygon(verts_data, closed=True, facecolor="none", edgecolor=c, linewidth=1.6, zorder=4))
            except QhullError:
                pass
        old_id = [o for o, n in remap.items() if n == cid][0]
        cx, cy = 10 ** centers_feat[old_id, 0], centers_feat[old_id, 1]
        ax.text(cx, cy, f"HK{cid}", fontsize=8.5, fontweight="bold", color="white", ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.2", facecolor=c, edgecolor="black", linewidth=0.8, alpha=0.92))

    ax.scatter(df_out["c_plot"], ys[~inlier_mask], s=32, marker="x", linewidths=1.3, color="#111111",
               label=f"Pruned Outliers ({(~inlier_mask).sum()}, {(~inlier_mask).mean()*100:.1f}%)", zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 3e8)
    ax.set_ylim(-0.04, 1.04)
    ax.set_yticks(tick_y)
    ax.set_yticklabels(tick_lbls)
    ax.set_xlabel("Cardinality (C) [log scale]", fontsize=12, fontweight="bold")
    ax.set_ylabel("Zipfian Skew s [Hill scale: s^1.5 / (s^1.5 + 1)]", fontsize=12, fontweight="bold")
    ax.set_title(f"Hill-Transformed Skew K-Means (k*={k_opt}): Maximized Dynamic Range for s ∈ [0.3, 2.5]", fontsize=13.5, fontweight="bold", pad=10)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, fontsize=8.8)

    hill_fig = os.path.join(FIG_DIR, "scatter_kmeans_hill_skew.png")
    plt.tight_layout()
    plt.savefig(hill_fig, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved {hill_fig}")

    stats_in = summarize_clusters(df_in, "hk", w_in, f"hill_kmeans_k{k_opt}", "HK")
    n_out = df_out["nrows"]
    q25_o, q75_o = np.percentile(n_out, [25, 75])
    out_row = pd.DataFrame([{
        "scheme": f"hill_kmeans_k{k_opt}", "cluster": "Pruned_Outliers", "count": len(df_out),
        "pct_cols": round(len(df_out) / len(df) * 100, 2),
        "pct_row_volume": round(float(w[~inlier_mask].sum() * 100), 2),
        "med_card": round(df_out["card"].median(), 1), "med_skew": round(df_out["skew"].median(), 3),
        "mean_nrows": round(n_out.mean(), 1), "std_nrows": round(n_out.std(ddof=1), 1),
        "median_nrows": round(n_out.median(), 1), "iqr_nrows": round(q75_o - q25_o, 1),
    }])
    pd.concat([stats_in, out_row], ignore_index=True).to_csv(os.path.join(RES_DIR, "kmeans_hill_clusters.csv"), index=False)
    print("Saved results/kmeans_hill_clusters.csv")


def main():
    parser = argparse.ArgumentParser(description="Unified 2D/3D clustering and plotting pipeline.")
    parser.add_argument("--buckets", action="store_true", help="Generate 2D manual regime buckets plot")
    parser.add_argument("--kmeans-2d", action="store_true", help="Generate all 4 2D K-means plots and comparisons")
    parser.add_argument("--kmeans-3d", action="store_true", help="Generate 3D interactive K-means plot")
    parser.add_argument("--pruned", action="store_true", help="Run k-NN outlier pruning + Gap-statistic optimal-k K-means")
    parser.add_argument("--hill", action="store_true", help="Run Hill-transformed skew clustering (high dynamic range in s in [0.3, 2.5])")
    args = parser.parse_args()

    run_all = not (args.buckets or args.kmeans_2d or args.kmeans_3d or args.pruned or args.hill)
    df = load_data()
    orig = df.apply(assign_original_bucket, axis=1)
    df["orig_id"] = [o[0] for o in orig]
    df["orig_name"] = [o[1] for o in orig]

    if run_all or args.buckets:
        plot_buckets(df)
    if run_all or args.kmeans_2d:
        run_2d_kmeans_suite(df)
    if run_all or args.kmeans_3d:
        run_3d_kmeans(df)
    if run_all or args.pruned:
        run_pruned_pipeline(df)
    if run_all or args.hill:
        run_hill_skew_pipeline(df)


if __name__ == "__main__":
    main()
