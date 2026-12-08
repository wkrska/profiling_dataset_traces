#!/usr/bin/env python3
"""
plot_balanced_kmeans.py

Generates both:
1. Unbiased (Unweighted) Balanced K-Means (k=11): exact 275 columns per cluster
   via linear_sum_assignment in standardized (log10(C), log10(s)) space.
2. Biased (Length-Weighted) Balanced K-Means (k=11, w_i proportional to N_i):
   ~9.09% of total row volume per cluster via dual-price ascent + weighted centroids.

Outputs:
  - figures/scatter_kmeans_balanced_loglog.png (side-by-side 2D log-log convex-hull plots)
  - results/kmeans_balanced_clusters.csv (full stats for both cluster sets)
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.optimize import linear_sum_assignment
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


def fit_unbiased_balanced_kmeans(X, k=11, n_init=3, max_iter=15):
    n = len(X)
    cap = n // k  # 3025 // 11 == 275 exactly
    assert cap * k == n
    best_loss = np.inf
    best_labels = None
    best_centers = None

    for seed in range(n_init):
        rng = np.random.default_rng(seed)
        centers = np.empty((k, X.shape[1]))
        centers[0] = X[rng.integers(n)]
        d2 = np.sum((X - centers[0]) ** 2, axis=1)
        for j in range(1, k):
            probs = d2 / d2.sum()
            centers[j] = X[rng.choice(n, p=probs)]
            d2 = np.minimum(d2, np.sum((X - centers[j]) ** 2, axis=1))

        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dist_mat = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            cost_expanded = np.repeat(dist_mat, cap, axis=1)
            _, col_ind = linear_sum_assignment(cost_expanded)
            new_labels = col_ind // cap
            new_centers = np.array([X[new_labels == j].mean(axis=0) for j in range(k)])
            if np.array_equal(new_labels, labels) or np.allclose(new_centers, centers, atol=1e-6):
                labels = new_labels
                centers = new_centers
                break
            labels = new_labels
            centers = new_centers

        loss = float(np.sum((X - centers[labels]) ** 2))
        if loss < best_loss:
            best_loss = loss
            best_labels = labels
            best_centers = centers

    return best_labels, best_centers, best_loss


def fit_biased_balanced_kmeans(X, w, k=11, n_init=15, max_iter=30):
    n = len(X)
    target = 1.0 / k
    best_score = np.inf
    best_labels = None
    best_centers = None

    # Tiny deterministic tie-breaker so identical (C, s) points can split smoothly
    tie_rng = np.random.default_rng(42)
    tie_eps = tie_rng.uniform(0, 1e-5, size=(n, k))

    for seed in range(n_init):
        rng = np.random.default_rng(seed)
        centers = np.empty((k, X.shape[1]))
        centers[0] = X[rng.choice(n, p=w)]
        d2 = np.sum((X - centers[0]) ** 2, axis=1)
        for j in range(1, k):
            probs = w * d2
            s = probs.sum()
            centers[j] = X[rng.choice(n, p=probs / s) if s > 0 else rng.choice(n)]
            d2 = np.minimum(d2, np.sum((X - centers[j]) ** 2, axis=1))

        lam = np.zeros(k)
        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            dist_mat = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2) + tie_eps
            for it in range(300):
                new_labels = np.argmin(dist_mat + lam[None, :], axis=1)
                W = np.bincount(new_labels, weights=w, minlength=k)
                err = W - target
                if np.max(np.abs(err)) < 0.004:
                    break
                lam += 0.4 * (0.988 ** it) * err * k

            # Greedy single-point rebalance if any cluster is off target by > 0.5%
            W = np.bincount(new_labels, weights=w, minlength=k)
            for _ in range(200):
                over = int(np.argmax(W))
                under = int(np.argmin(W))
                if W[over] - target <= 0.005 and target - W[under] <= 0.005:
                    break
                cands = np.where(new_labels == over)[0]
                if len(cands) == 0:
                    break
                # Pick candidate in 'over' with smallest penalty to move to 'under'
                penalties = dist_mat[cands, under] - dist_mat[cands, over]
                best_idx = cands[int(np.argmin(penalties))]
                new_labels[best_idx] = under
                W[over] -= w[best_idx]
                W[under] += w[best_idx]

            new_centers = centers.copy()
            for j in range(k):
                mask = new_labels == j
                if np.any(mask):
                    new_centers[j] = np.average(X[mask], axis=0, weights=w[mask])
            if np.array_equal(new_labels, labels) or np.allclose(new_centers, centers, atol=1e-6):
                labels = new_labels
                centers = new_centers
                break
            labels = new_labels
            centers = new_centers

        loss = float(np.sum(w * np.sum((X - centers[labels]) ** 2, axis=1)))
        W = np.bincount(labels, weights=w, minlength=k)
        max_err = float(np.max(np.abs(W - target)))
        score = loss + 100.0 * max(0.0, max_err - 0.01)
        if score < best_score:
            best_score = score
            best_labels = labels.copy()
            best_centers = centers.copy()

    return best_labels, best_centers, best_score


def sort_clusters(labels, centers_std, lc, ls, mean, std, k=11):
    order = sorted(
        range(k),
        key=lambda cid: (
            round(float(np.median(lc[labels == cid])), 2),
            float(np.median(ls[labels == cid])),
        ),
    )
    remap = {old: new + 1 for new, old in enumerate(order)}
    mapped_labels = np.array([remap[l] for l in labels])
    centers_log = centers_std * std + mean
    centers_data = {
        remap[old]: (10 ** centers_log[old, 0], 10 ** centers_log[old, 1])
        for old in range(k)
    }
    return mapped_labels, centers_data


def expand_hull_in_log_space(pts_log, pad=0.03):
    hull = ConvexHull(pts_log)
    verts = pts_log[hull.vertices]
    centroid = verts.mean(axis=0)
    diffs = verts - centroid
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return verts + (diffs / norms) * pad


def plot_panel(ax, df, label_col, centers_data, w, title, prefix, palette):
    total = len(df)
    for cid in range(1, 12):
        mask = (df[label_col] == cid).to_numpy()
        sub = df[mask]
        col = palette[cid - 1]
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
                pass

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
    ax.set_xlabel("Cardinality (C) [log scale]", fontsize=12, fontweight="bold")
    ax.set_ylabel("Zipfian Skew Parameter (s) [log scale]", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=8.3)


def build_stats_table(df, label_col, w, scheme_name, prefix):
    rows = []
    total = len(df)
    for cid in range(1, 12):
        mask = (df[label_col] == cid).to_numpy()
        sub = df[mask]
        n_arr = sub["nrows"]
        q25, q75 = np.percentile(n_arr, [25, 75])
        rows.append({
            "scheme": scheme_name,
            "cluster": f"{prefix}{cid}",
            "count": len(sub),
            "pct_cols": round(len(sub) / total * 100, 2),
            "pct_row_volume": round(float(w[mask].sum() * 100), 2),
            "med_card": round(sub["card"].median(), 1),
            "med_skew": round(sub["skew"].median(), 3),
            "mean_nrows": round(n_arr.mean(), 1),
            "std_nrows": round(n_arr.std(ddof=1), 1),
            "median_nrows": round(n_arr.median(), 1),
            "iqr_nrows": round(q75 - q25, 1),
        })
    return pd.DataFrame(rows)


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

    u_labels_raw, u_centers_raw, u_loss = fit_unbiased_balanced_kmeans(X_std, k=11, n_init=3, max_iter=15)
    u_labels, u_centers = sort_clusters(u_labels_raw, u_centers_raw, lc, ls, mean, std, k=11)
    df["unbiased_bal"] = u_labels

    b_labels_raw, b_centers_raw, b_loss = fit_biased_balanced_kmeans(X_std, w, k=11, n_init=15, max_iter=30)
    b_labels, b_centers = sort_clusters(b_labels_raw, b_centers_raw, lc, ls, mean, std, k=11)
    df["biased_bal"] = b_labels

    palette = [
        "#1f77b4", "#17becf", "#9467bd", "#8c564b", "#2ca02c",
        "#bcbd22", "#e377c2", "#ff7f0e", "#d62728", "#006d77", "#34495e"
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19, 8.5))
    plot_panel(
        ax1, df, "unbiased_bal", u_centers, w,
        "Unbiased Balanced K-Means (275 cols / cluster = 9.09%)",
        "UB", palette
    )
    plot_panel(
        ax2, df, "biased_bal", b_centers, w,
        "Biased Balanced K-Means (~9.09% row volume / cluster, w ∝ N)",
        "BB", palette
    )
    plt.suptitle("Balanced K-Means (k=11) Comparison: Unbiased (Equal Cols) vs. Length-Biased (Equal Row Volume)", fontsize=15, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "scatter_kmeans_balanced_loglog.png")
    plt.savefig(out_fig, dpi=220, bbox_inches="tight")
    plt.close()

    df_u = build_stats_table(df, "unbiased_bal", w, "unbiased_balanced", "UB")
    df_b = build_stats_table(df, "biased_bal", w, "biased_balanced", "BB")
    all_df = pd.concat([df_u, df_b], ignore_index=True)
    out_csv = os.path.join(RES_DIR, "kmeans_balanced_clusters.csv")
    all_df.to_csv(out_csv, index=False)

    print(f"Saved balanced K-means plot to {out_fig}")
    print(f"Saved balanced K-means stats to {out_csv}\n")
    print("=== UNBIASED BALANCED K-MEANS (Exact 275 cols/cluster) ===")
    print(df_u[["cluster", "count", "pct_cols", "pct_row_volume", "med_card", "med_skew", "mean_nrows", "std_nrows"]].to_string(index=False))
    print("\n=== BIASED BALANCED K-MEANS (~9.09% row volume/cluster) ===")
    print(df_b[["cluster", "count", "pct_cols", "pct_row_volume", "med_card", "med_skew", "mean_nrows", "std_nrows"]].to_string(index=False))


if __name__ == "__main__":
    main()
