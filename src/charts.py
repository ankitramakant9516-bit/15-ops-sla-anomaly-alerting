from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_ops_charts(scored_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    # 1. SLA breach timeline for impacted city-queue streams
    anoms = scored_df[scored_df["is_anomaly"]]
    impacted_pairs = anoms[["city", "queue"]].drop_duplicates().head(4).to_records(index=False)

    if len(impacted_pairs) > 0:
        n_panels = len(impacted_pairs)
        fig, axes = plt.subplots(n_panels, 1, figsize=(10.5, 2.7 * n_panels), sharex=True)
        if n_panels == 1:
            axes = [axes]
        sev_colors = {"P1": "#c0392b", "P2": "#e67e22", "P3": "#f1c40f"}

        for ax, (city, queue) in zip(axes, impacted_pairs):
            sub = scored_df[(scored_df["city"] == city) & (scored_df["queue"] == queue)].sort_values("metric_date")
            ax.plot(sub["metric_date"], sub["sla_breach_pct"], color="#1f5aa6", linewidth=1.3, label="Daily SLA Breach %")
            ax.plot(sub["metric_date"], sub["rolling_14d_breach_pct"], color="#555555", linestyle="--", linewidth=1.1, label="14d Rolling Baseline")
            sub_a = sub[sub["is_anomaly"]]
            for sev, grp in sub_a.groupby("severity"):
                ax.scatter(grp["metric_date"], grp["sla_breach_pct"], color=sev_colors.get(sev, "#c0392b"), s=55, zorder=5, label=f"Alert {sev}")
            ax.set_ylabel("Breach %")
            ax.set_title(f"{city} | {queue}")
            ax.legend(frameon=False, loc="upper right", fontsize=8.5, ncol=3)

        axes[-1].set_xlabel("Date")
        fig.suptitle("Operations SLA Breach Rate vs 14-Day Rolling Baseline (Flagged Incidents)", y=0.995)
        fig.tight_layout()
        p1 = out_dir / "01_sla_breach_timeline.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved.append(p1)

    # 2. City x Queue average P95 vs SLA target utilization heatmap
    util = scored_df.copy()
    util["p95_pct_of_sla"] = 100.0 * util["p95_resolution_mins"] / util["sla_target_mins"]
    piv = util.pivot_table(index="city", columns="queue", values="p95_pct_of_sla", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    mat = piv.to_numpy(dtype=float)
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=15, ha="right")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_title("Mean Daily P95 Resolution Time as % of SLA Target")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", color="#111111", fontsize=9)
    fig.colorbar(im, ax=ax, label="P95 / SLA Target (%)")
    fig.tight_layout()
    p2 = out_dir / "02_queue_p95_heatmap.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Anomaly severity & detector score scatter (Composite Robust Z vs Isolation Forest Score)
    valid = scored_df[scored_df["composite_z"].notna()]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    normal = valid[~valid["is_anomaly"]]
    ax.scatter(normal["composite_z"], normal["iso_score"], alpha=0.22, s=14, color="#7f8c8d", label="Normal Ops Day")
    sev_colors = {"P1": "#c0392b", "P2": "#e67e22", "P3": "#d4ac0d"}
    for sev in ["P1", "P2", "P3"]:
        grp = valid[valid["severity"] == sev]
        if not grp.empty:
            ax.scatter(grp["composite_z"], grp["iso_score"], s=70, color=sev_colors[sev], edgecolors="#111111", linewidth=0.6, label=f"Alert {sev} (n={len(grp)})")
    ax.set_xlabel("Composite Causal Rolling Robust Z-Score")
    ax.set_ylabel("Multivariate IsolationForest Anomaly Score")
    ax.set_title("Hybrid SLA Anomaly Detector Decision Space")
    ax.legend(frameon=False)
    fig.tight_layout()
    p3 = out_dir / "03_detector_decision_space.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved
