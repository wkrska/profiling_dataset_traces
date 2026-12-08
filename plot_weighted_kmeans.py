#!/usr/bin/env python3
"""
plot_weighted_kmeans.py

Performs trace-length-weighted K-means clustering (k=11, weight w_i proportional
to trace length N_i) in standardized (log10(C), log10(s)) space across all 3,025
empirical column traces. Outputs a 2D log-log convex-hull plot and cluster stats.
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull, QhullError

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
    return pd.concat([s1] + dfs_new, ignore_index=True)


def weighted_kmeans(X, w, k=11, n_init=50, max_iter=150):
    n = len(X)
    best_loss = np.inf
    best_labels = None
    best_centers = None

    for seed in range(n_init):
        rng = np.random.default_rng(seed)
        centers = np.empty((k, X.shape[1]))
        idx0 = rng.choice(n, p=w)
        centers[0] = X[idx0]
        d2 = np.sum((X - centers[0]) ** 2, axis=1)

        for j in range(1, k):
            probs = w * d2
            s = probs.sum()
            idx = rng.choice(n, p=probs / s) if s > 0 else rng.choice(n)
            centers[j] = X[idx]
            d2 = np.minimum(d2, np.sum((X - centers[j]) ** 2, axis=1))

        for _ in range(max_iter):
            dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists, axis=1)
            new_centers = centers.copy()
            for j in range(k):
                mask = labels == j
                if np.any(mask):
                    new_centers[j] = np.average(X[mask], axis=0, weights=w[mask])
            if np.allclose(new_centers, centers, atol=1e-7):
                centers = new_centers
                break
            centers = new_centers

        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        loss = float(np.sum(w * np.min(dists, axis=1)))
        if loss < best_loss:
            best_loss = loss
            best_labels = labels
            best_centers = centers

    return best_labels, best_centers, best_loss


def expand_hull_in_log_space(pts_log, pad=0.03):
    hull = ConvexHull(pts_log)
    verts = pts_log[hull.vertices]
    centroid = verts.mean(axis=0)
    diffs = verts - centroid
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return verts + (diffs / norms) * pad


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

    k = 11
    raw_labels, raw_centers_std, loss = weighted_kmeans(X_std, w, k=k, n_init=50)

    # Sort deterministically by (median log10(C), median log10(s))
    order = sorted(
        range(k),
        key=lambda cid: (
            round(float(np.median(lc[raw_labels == cid])), 2),
            float(np.median(ls[raw_labels == cid])),
        ),
    )
    remap = {old: new + 1 for new, old in enumerate(order)}
    df["wk_id"] = [remap[l] for l in raw_labels]

    centers_log = raw_centers_std * std + mean
    centers_data = {
        remap[old]: (10 ** centers_log[old, 0], 10 ** centers_log[old, 1])
        for old in range(k)
    }

    palette = [
        "#1f77b4", "#17becf", "#9467bd", "#8c564b", "#2ca02c",
        "#bcbd22", "#e377c2", "#ff7f0e", "#d62728", "#006d77", "#34495e"
    ]

    fig, ax = plt.subplots(figsize=(14, 8.5))
    total = len(df)
    rows = []

    for cid in range(1, k + 1):
        mask = (df["wk_id"] == cid).to_numpy()
        sub = df[mask]
        pct_cols = len(sub) / total * 100
        pct_rows = float(w[mask].sum() * 100)
        med_c = sub["card"].median()
        med_s = sub["skew"].median()
        n_arr = sub["nrows"]
        q25, q75 = np.percentile(n_arr, [25, 75])

        rows.append({
            "cluster": f"WK{cid}",
            "count": len(sub),
            "pct_cols": round(pct_cols, 2),
            "pct_row_volume": round(pct_rows, 2),
            "med_card": round(med_c, 1),
            "med_skew": round(med_s, 3),
            "mean_nrows": round(n_arr.mean(), 1),
            "std_nrows": round(n_arr.std(ddof=1), 1),
            "median_nrows": round(n_arr.median(), 1),
            "iqr_nrows": round(q75 - q25, 1),
        })

        col = palette[cid - 1]
        label = f"WK{cid} ({pct_cols:.1f}% cols | {pct_rows:.1f}% rows): C~{med_c:,.0f}, S~{med_s:.2f}"

        x = sub["c_plot"].to_numpy()
        y = sub["s_plot"].to_numpy()
        sizes = 10 + 40 * (np.log10(n_arr.to_numpy()) - 3.0) / 5.0
        sizes = np.clip(sizes, 8, 65)

        ax.scatter(x, y, s=sizes, alpha=0.62, color=col, edgecolors="none", label=label, zorder=3)

        pts_log = np.column_stack([np.log10(x), np.log10(y)])
        if len(pts_log) >= 3:
            try:
                verts_log = expand_hull_in_log_space(pts_log, pad=0.03)
                verts_data = 10 ** verts_log
                ax.add_patch(Polygon(verts_data, closed=True, facecolor=col, alpha=0.11, edgecolor="none", zorder=2))
                ax.add_patch(Polygon(verts_data, closed=True, facecolor="none", edgecolor=col, linewidth=1.8, zorder=4))
            except QhullError:
                x_min, x_max = x.min(), x.max()
                y_min, y_max = y.min(), y.max()
                ax.add_patch(Polygon(
                    [[x_min * 0.85, y_min * 0.85], [x_max * 1.15, y_min * 0.85],
                     [x_max * 1.15, y_max * 1.15], [x_min * 0.85, y_max * 1.15]],
                    closed=True, facecolor=col, alpha=0.11, edgecolor=col, linewidth=1.8, zorder=2
                ))

        cx, cy = centers_data[cid]
        ax.text(
            cx, cy, f"WK{cid}",
            fontsize=9, fontweight="bold", color="white",
            ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="circle,pad=0.22", facecolor=col, edgecolor="black", linewidth=0.8, alpha=0.92)
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.6, 3e8)
    ax.set_ylim(5e-4, 30)
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1.0, 10.0])
    ax.set_yticklabels(["≤10⁻³ (~0)", "10⁻²", "10⁻¹", "10⁰", "10¹"])

    ax.set_xlabel("Cardinality (C) [log scale]", fontsize=13, fontweight="bold")
    ax.set_ylabel("Zipfian Skew Parameter (s) [log scale]", fontsize=13, fontweight="bold")
    ax.set_title(
        "Length-Weighted K-Means (k=11, w ∝ Trace Length N): Skew vs. Cardinality (3,025 Traces)",
        fontsize=14, fontweight="bold", pad=12
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0, frameon=True, title="Length-Weighted Clusters (marker size ∝ log N)",
        title_fontsize=10.5, fontsize=9
    )

    out_fig = os.path.join(FIG_DIR, "scatter_kmeans_weighted_loglog.png")
    plt.tight_layout()
    plt.savefig(out_fig, dpi=220, bbox_inches="tight")
    plt.close()

    stats_df = pd.DataFrame(rows)
    out_csv = os.path.join(RES_DIR, "kmeans_weighted_clusters.csv")
    stats_df.to_csv(out_csv, index=False)

    print(f"Saved weighted K-means plot to {out_fig}")
    print(f"Saved weighted K-means stats to {out_csv} (weighted loss={loss:.4f})\n")
    print(stats_df.to_string(index=False))


if __name__ == "__main__":
    main()
