#!/usr/bin/env python3
"""
analyze_kmeans_and_3d.py

1. Runs K-means (k=11) on standardized (log10(C), log10(s)) across all 3,025
   empirical column traces and plots the clusters with convex-hull outlines.
2. Computes trace-length (nrows) statistics (mean, std dev, median, min, max, IQR)
   for both the 11 K-means clusters and the 11 original 2D buckets.
3. Generates an interactive 3D Plotly scatter + fitted polynomial surface plot
   comparing Cardinality (C), Trace Length (N), and Zipfian Skew (s).
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.cluster.vq import kmeans2
from scipy.spatial import ConvexHull, QhullError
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


def assign_original_bucket(row):
    c, s = row["card"], row["skew"]
    if c <= 20 and s < 0.1:
        return 1, "1) Tiny Uniform"
    if 2 <= c <= 20 and 0.1 <= s < 1.2:
        return 2, "2) Tiny Moderate Zipf"
    if 2 <= c <= 20 and 1.2 <= s <= 10.0:
        return 3, "3) Tiny Heavy Hotspot"
    if 21 <= c <= 10000 and 0.05 <= s < 0.5:
        return 4, "4) Small-Med Flat"
    if 21 <= c <= 500 and 0.5 <= s < 2.5:
        return 5, "5) Small Classic Zipf"
    if 501 <= c <= 10000 and 0.5 <= s < 2.5:
        return 6, "6) Med Classic Zipf"
    if 21 <= c <= 10000 and 2.5 <= s <= 10.0:
        return 7, "7) Small-Med Sparse Hotspot"
    if 10001 <= c <= 500000 and 0.05 <= s < 0.5:
        return 8, "8) Large Flat"
    if 10001 <= c <= 500000 and 0.5 <= s < 2.5:
        return 9, "9) Large Classic Zipf"
    if c > 500000 and s < 2.0:
        return 10, "10) Ultra-High Card Key/Text"
    return 11, "11) Outliers"


def fit_kmeans(df, k=11, n_init=50):
    lc = np.log10(df["c_plot"].to_numpy())
    ls = np.log10(df["s_plot"].to_numpy())
    X_log = np.column_stack([lc, ls])
    mean = X_log.mean(axis=0)
    std = X_log.std(axis=0)
    X_std = (X_log - mean) / std

    best_inertia = np.inf
    best_labels = None
    best_centroids_std = None
    for seed in range(n_init):
        np.random.seed(seed)
        centroids, labels = kmeans2(X_std, k, iter=150, minit="++")
        inertia = float(np.sum((X_std - centroids[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids_std = centroids

    # Sort clusters deterministically by (median log10(C), median log10(s))
    order = sorted(
        range(k),
        key=lambda cid: (
            round(float(np.median(lc[best_labels == cid])), 2),
            float(np.median(ls[best_labels == cid])),
        ),
    )
    remap = {old: new + 1 for new, old in enumerate(order)}
    df["kmeans_id"] = [remap[l] for l in best_labels]

    # Map centroids back to data space
    centroids_log = best_centroids_std * std + mean
    centroids_data = {remap[old]: (10 ** centroids_log[old, 0], 10 ** centroids_log[old, 1]) for old in range(k)}
    return df, centroids_data, best_inertia


def summarize_trace_lengths(df, group_col, label_col):
    rows = []
    total = len(df)
    for gid, sub in df.groupby(group_col):
        n = sub["nrows"]
        q25, q75 = np.percentile(n, [25, 75])
        rows.append({
            "scheme": group_col,
            "cluster_id": gid,
            "cluster_name": sub[label_col].iloc[0],
            "count": len(sub),
            "pct": round(len(sub) / total * 100, 2),
            "med_card": round(sub["card"].median(), 1),
            "med_skew": round(sub["skew"].median(), 3),
            "mean_nrows": round(n.mean(), 1),
            "std_nrows": round(n.std(ddof=1), 1),
            "median_nrows": round(n.median(), 1),
            "iqr_nrows": round(q75 - q25, 1),
            "min_nrows": round(n.min(), 1),
            "max_nrows": round(n.max(), 1),
        })
    return pd.DataFrame(rows)


def expand_hull_in_log_space(pts_log, pad=0.03):
    hull = ConvexHull(pts_log)
    verts = pts_log[hull.vertices]
    centroid = verts.mean(axis=0)
    diffs = verts - centroid
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return verts + (diffs / norms) * pad


def plot_kmeans_2d(df, centroids_data):
    palette = [
        "#1f77b4", "#17becf", "#9467bd", "#8c564b", "#2ca02c",
        "#bcbd22", "#e377c2", "#ff7f0e", "#d62728", "#006d77", "#34495e"
    ]
    fig, ax = plt.subplots(figsize=(13.5, 8.5))
    total = len(df)

    for cid in range(1, 12):
        sub = df[df["kmeans_id"] == cid]
        pct = len(sub) / total * 100
        med_c = sub["card"].median()
        med_s = sub["skew"].median()
        col = palette[cid - 1]
        label = f"K{cid} ({pct:.2f}%): C~{med_c:,.0f}, S~{med_s:.2f}"

        x = sub["c_plot"].to_numpy()
        y = sub["s_plot"].to_numpy()
        ax.scatter(x, y, s=18, alpha=0.65, color=col, edgecolors="none", label=label, zorder=3)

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

        cx, cy = centroids_data[cid]
        ax.text(
            cx, cy, f"K{cid}",
            fontsize=9.5, fontweight="bold", color="white",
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
        "K-Means Clustering (k=11) in Log-Log Space: Zipfian Skew vs. Cardinality (3,025 Traces)",
        fontsize=14, fontweight="bold", pad=12
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0, frameon=True, title="K-Means Clusters (k=11)",
        title_fontsize=11, fontsize=9.5
    )

    out_path = os.path.join(FIG_DIR, "scatter_kmeans_loglog.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved K-means plot to {out_path}")


def fit_kmeans_3d(df, k=11, n_init=50):
    lc = np.log10(df["c_plot"].to_numpy())
    ln = np.log10(np.maximum(df["nrows"].to_numpy(), 1.0))
    ls = np.log10(df["s_plot"].to_numpy())
    X_log = np.column_stack([lc, ln, ls])
    mean = X_log.mean(axis=0)
    std = X_log.std(axis=0)
    X_std = (X_log - mean) / std

    best_inertia = np.inf
    best_labels = None
    best_centroids_std = None
    for seed in range(n_init):
        np.random.seed(seed)
        centroids, labels = kmeans2(X_std, k, iter=150, minit="++")
        inertia = float(np.sum((X_std - centroids[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids_std = centroids

    # Sort clusters deterministically by (median log10(C), median log10(N), median log10(s))
    order = sorted(
        range(k),
        key=lambda cid: (
            round(float(np.median(lc[best_labels == cid])), 2),
            round(float(np.median(ln[best_labels == cid])), 2),
            float(np.median(ls[best_labels == cid])),
        ),
    )
    remap = {old: new + 1 for new, old in enumerate(order)}
    df["kmeans3d_id"] = [remap[l] for l in best_labels]

    centroids_log = best_centroids_std * std + mean
    centroids_3d = {
        remap[old]: (
            float(centroids_log[old, 0]),
            float(centroids_log[old, 1]),
            float(centroids_log[old, 2]),
        )
        for old in range(k)
    }
    return df, centroids_3d, best_inertia


def build_3d_interactive_plot(df, centroids_3d):
    palette = [
        "#1f77b4", "#17becf", "#9467bd", "#8c564b", "#2ca02c",
        "#bcbd22", "#e377c2", "#ff7f0e", "#d62728", "#006d77", "#34495e"
    ]

    fig = go.Figure()
    total = len(df)

    for cid in range(1, 12):
        sub = df[df["kmeans3d_id"] == cid]
        col = palette[cid - 1]
        pct = len(sub) / total * 100
        med_c = sub["card"].median()
        med_n = sub["nrows"].median()
        med_s = sub["skew"].median()
        name = f"3D-K{cid} ({pct:.1f}%): C~{med_c:,.0f}, N~{med_n:,.0f}, S~{med_s:.2f}"

        x = np.log10(sub["c_plot"].to_numpy())
        y = np.log10(np.maximum(sub["nrows"].to_numpy(), 1.0))
        z = np.log10(sub["s_plot"].to_numpy())

        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z,
            mode="markers",
            name=name,
            legendgroup=f"k{cid}",
            marker=dict(size=3.5, color=col, opacity=0.78),
            text=[
                f"3D-K{cid} | {ds} ({src})<br>C={c:,.0f}<br>N={n:,.0f}<br>s={s:.3f}"
                for ds, src, c, n, s in zip(sub["dataset"], sub["source"], sub["card"], sub["nrows"], sub["skew"])
            ],
            hoverinfo="text",
        ))

        # 3D convex hull mesh for the cluster (toggles with legendgroup)
        if len(sub) >= 4 and np.ptp(x) > 1e-4 and np.ptp(y) > 1e-4 and np.ptp(z) > 1e-4:
            fig.add_trace(go.Mesh3d(
                x=x, y=y, z=z,
                alphahull=0,
                color=col,
                opacity=0.10,
                legendgroup=f"k{cid}",
                showlegend=False,
                hoverinfo="skip",
            ))

        # Centroid marker
        cx, cy, cz = centroids_3d[cid]
        fig.add_trace(go.Scatter3d(
            x=[cx], y=[cy], z=[cz],
            mode="markers+text",
            text=[f"K{cid}"],
            textposition="top center",
            textfont=dict(size=10, color=col),
            marker=dict(size=7, symbol="diamond", color=col, line=dict(color="black", width=1.5)),
            legendgroup=f"k{cid}",
            showlegend=False,
            hovertext=f"Centroid 3D-K{cid}<br>C={10**cx:,.0f}<br>N={10**cy:,.0f}<br>s={10**cz:.3f}",
            hoverinfo="text",
        ))

    fig.update_layout(
        title="3D K-Means Clustering (k=11): Cardinality vs. Trace Length vs. Zipfian Skew (3,025 Traces)",
        scene=dict(
            xaxis_title="log10(Cardinality C)",
            yaxis_title="log10(Trace Length N)",
            zaxis_title="log10(Zipfian Skew s)",
        ),
        legend=dict(x=1.01, y=0.99, bgcolor="rgba(255,255,255,0.85)", font=dict(size=10)),
        margin=dict(l=0, r=0, b=0, t=45),
        width=1300,
        height=820,
    )

    out_html = os.path.join(FIG_DIR, "scatter_3d_kmeans.html")
    fig.write_html(out_html)
    print(f"Saved 3D K-means interactive plot to {out_html}")


def main():
    df = load_data()
    df["c_plot"] = np.maximum(df["card"], 1.0)
    df["s_plot"] = np.maximum(df["skew"], 1e-3)

    orig = df.apply(assign_original_bucket, axis=1)
    df["orig_id"] = [o[0] for o in orig]
    df["orig_name"] = [o[1] for o in orig]

    df, centroids_data, _ = fit_kmeans(df, k=11, n_init=50)
    df["kmeans_name"] = df["kmeans_id"].apply(lambda i: f"K{i}")

    df, centroids_3d, inertia_3d = fit_kmeans_3d(df, k=11, n_init=50)
    df["kmeans3d_name"] = df["kmeans3d_id"].apply(lambda i: f"3D-K{i}")

    plot_kmeans_2d(df, centroids_data)
    build_3d_interactive_plot(df, centroids_3d)

    stats_3d = summarize_trace_lengths(df, "kmeans3d_id", "kmeans3d_name")
    stats_3d_path = os.path.join(RES_DIR, "kmeans_3d_clusters.csv")
    stats_3d.to_csv(stats_3d_path, index=False)
    print(f"Saved 3D K-means cluster stats to {stats_3d_path} (inertia={inertia_3d:.2f})")

    print("\n=== 3D K-MEANS CLUSTERS (k=11) ===")
    print(stats_3d[["cluster_name", "count", "pct", "med_card", "med_skew", "mean_nrows", "std_nrows", "median_nrows", "iqr_nrows"]].to_string(index=False))


if __name__ == "__main__":
    main()
