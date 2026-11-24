#!/usr/bin/env python3
"""
plot_buckets.py

Creates a 2D log-log scatter plot of Zipfian Skew (s) vs. Cardinality (C)
across all 3,025 empirical column traces (2,845 from Zeng et al. + 180 from
additional sources), coloring each of the 10 main joint buckets and drawing
tight convex-hull outlines around each bucket's member points, with outliers
highlighted separately.
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull, QhullError

OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "figures", "scatter_buckets_loglog.png"
)
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)


def load_empirical_traces():
    real_path = "/mnt/hdd0/database_data/EvaluationOfColumnarFormats/OpenFormat/benchmark/feature/outputs/feature_olap.csv"
    df_real = pd.read_csv(real_path)
    s1 = pd.DataFrame({
        "group": "Paper Original",
        "dataset": df_real["dataset"],
        "card": df_real["unique_num"].astype(float),
        "skew": df_real["zipf"].astype(float),
    })

    dfs_new = []
    for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "*_profile.csv"))):
        base = os.path.basename(p).replace("_profile.csv", "")
        d = pd.read_csv(p)
        dfs_new.append(pd.DataFrame({
            "group": "Additional Sources",
            "dataset": base,
            "card": d["cardinality"].astype(float),
            "skew": d["zipf_s_skew"].astype(float),
        }))
    s2 = pd.concat(dfs_new, ignore_index=True)
    return pd.concat([s1, s2], ignore_index=True)


def assign_bucket(row):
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


def expand_hull_in_log_space(pts_log, pad=0.035):
    """Slightly expand convex hull vertices outward from centroid in log10 space."""
    hull = ConvexHull(pts_log)
    verts = pts_log[hull.vertices]
    centroid = verts.mean(axis=0)
    diffs = verts - centroid
    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return verts + (diffs / norms) * pad


def main():
    df = load_empirical_traces()
    assigned = df.apply(assign_bucket, axis=1)
    df["bucket_id"] = [a[0] for a in assigned]
    df["bucket_label"] = [a[1] for a in assigned]

    # Floor at 1 for cardinality and 1e-3 for skew so 0 values sit cleanly on log-log axes
    df["c_plot"] = np.maximum(df["card"], 1.0)
    df["s_plot"] = np.maximum(df["skew"], 1e-3)

    colors = {
        1: "#1f77b4",   # blue
        2: "#17becf",   # cyan
        3: "#9467bd",   # purple
        4: "#8c564b",   # brown
        5: "#2ca02c",   # green
        6: "#bcbd22",   # olive
        7: "#e377c2",   # pink
        8: "#ff7f0e",   # orange
        9: "#d62728",   # red
        10: "#006d77",  # deep teal
    }

    fig, ax = plt.subplots(figsize=(13, 8.5))

    # Plot buckets 1..10 with convex hull outlines built from their actual member points
    for bid in range(1, 11):
        sub = df[df["bucket_id"] == bid]
        label = sub["bucket_label"].iloc[0]
        col = colors[bid]

        x = sub["c_plot"].to_numpy()
        y = sub["s_plot"].to_numpy()

        ax.scatter(
            x, y,
            s=18, alpha=0.65, color=col, edgecolors="none",
            label=label, zorder=3
        )

        pts_log = np.column_stack([np.log10(x), np.log10(y)])
        if len(pts_log) >= 3:
            try:
                verts_log = expand_hull_in_log_space(pts_log, pad=0.03)
                verts_data = 10 ** verts_log
                poly = Polygon(
                    verts_data, closed=True,
                    facecolor=col, alpha=0.11,
                    edgecolor=col, linewidth=1.8, linestyle="-",
                    zorder=2
                )
                ax.add_patch(poly)
                # Also draw crisp outline on top of fill
                poly_edge = Polygon(
                    verts_data, closed=True,
                    facecolor="none",
                    edgecolor=col, linewidth=1.8, linestyle="-",
                    zorder=4
                )
                ax.add_patch(poly_edge)
            except QhullError:
                # Fallback if points are nearly collinear
                x_min, x_max = x.min(), x.max()
                y_min, y_max = y.min(), y.max()
                rect = Polygon(
                    [[x_min * 0.85, y_min * 0.85], [x_max * 1.15, y_min * 0.85],
                     [x_max * 1.15, y_max * 1.15], [x_min * 0.85, y_max * 1.15]],
                    closed=True, facecolor=col, alpha=0.11,
                    edgecolor=col, linewidth=1.8, zorder=2
                )
                ax.add_patch(rect)

        # Annotate bucket number near median member point
        med_x = np.median(x)
        med_y = np.median(y)
        ax.text(
            med_x, med_y, f"{bid}",
            fontsize=10, fontweight="bold", color="white",
            ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="circle,pad=0.22", facecolor=col, edgecolor="black", linewidth=0.8, alpha=0.9)
        )

    # Plot Outliers (Bucket 11) distinctly outside the hulls
    out = df[df["bucket_id"] == 11]
    ax.scatter(
        out["c_plot"], out["s_plot"],
        s=32, marker="x", linewidths=1.3, color="#111111",
        label=out["bucket_label"].iloc[0], zorder=5
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.6, 3e8)
    ax.set_ylim(5e-4, 30)

    # Clarify floored y-tick
    yticks = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    ax.set_yticks(yticks)
    ax.set_yticklabels(["≤10⁻³ (~0)", "10⁻²", "10⁻¹", "10⁰", "10¹"])

    ax.set_xlabel("Cardinality (C) [log scale]", fontsize=13, fontweight="bold")
    ax.set_ylabel("Zipfian Skew Parameter (s) [log scale]", fontsize=13, fontweight="bold")
    ax.set_title(
        "Joint 2D Bucket Outlines: Zipfian Skew vs. Cardinality (3,025 Real-World Column Traces)",
        fontsize=14, fontweight="bold", pad=12
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.3)

    ax.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0, frameon=True, title="Joint (C, s) Buckets",
        title_fontsize=11, fontsize=10
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")
    print(f"Saved bucket outline plot to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
