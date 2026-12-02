from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import IsolationForest
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

RUNBOOK_MAP = {
    "dispatch": "Inspect WMS sorter/manifest sync logs, pause auto-batching if delayed >15m, and re-route overflow to backup hub.",
    "vendor_onboarding": "Activate temporary KYC verification pool and enable automated GSTIN pre-check queue prioritization.",
    "billing": "Check GST/ERP settlement API error codes, trigger dead-letter queue replay, and notify Finance Ops on-call.",
    "delivery_escalation": "Trigger last-mile fleet surge routing, check weather/hub congestion advisories, and auto-notify impacted customers.",
}


def load_daily_sla_metrics(db_path: Path, sql_path: Path) -> pd.DataFrame:
    query = sql_path.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    df["metric_date"] = pd.to_datetime(df["metric_date"])
    return df


def _trailing_robust_z(series: pd.Series, window: int = 21, min_periods: int = 10) -> pd.Series:
    """Strictly causal rolling MAD-based z-score (shifted by 1 day so spikes do not widen their own baseline)."""
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for i in range(min_periods, len(values)):
        hist = values[max(0, i - window) : i]
        med = float(np.median(hist))
        mad = float(np.median(np.abs(hist - med)))
        # Consistent normal-equivalent scale with floor to avoid division by zero on flat breach series
        scale = max(1.4826 * mad, float(np.std(hist)) * 0.5, 1e-3)
        out[i] = (values[i] - med) / scale
    return pd.Series(out, index=series.index)


def detect_sla_anomalies(
    daily_df: pd.DataFrame,
    window: int = 21,
    contamination: float = 0.004,
    seed: int = 42,
) -> pd.DataFrame:
    """Hybrid anomaly detector combining causal rolling MAD z-scores with multivariate IsolationForest."""
    df = daily_df.sort_values(["city", "queue", "metric_date"]).copy()
    df["is_weekend"] = df["metric_date"].dt.dayofweek.isin([5, 6]).astype(int)
    df["breached_tickets"] = np.round(df["ticket_count"] * df["sla_breach_pct"] / 100.0).astype(int)
    df["backlog_ratio_vs_14d"] = np.round(
        df["avg_backlog_age_hrs"] / df["rolling_14d_backlog_hrs"].clip(lower=0.1), 2
    )

    # Compute causal rolling robust z-scores per (city, queue)
    z_p95_list = []
    z_breach_list = []
    z_backlog_list = []
    z_vol_list = []

    for (_, _), grp in df.groupby(["city", "queue"], sort=False):
        z_p95_list.append(_trailing_robust_z(grp["p95_resolution_mins"], window=window))
        z_breach_list.append(_trailing_robust_z(grp["sla_breach_pct"], window=window))
        z_backlog_list.append(_trailing_robust_z(grp["avg_backlog_age_hrs"], window=window))
        z_vol_list.append(_trailing_robust_z(grp["ticket_count"], window=window))

    df["z_p95"] = pd.concat(z_p95_list).sort_index()
    df["z_breach"] = pd.concat(z_breach_list).sort_index()
    df["z_backlog"] = pd.concat(z_backlog_list).sort_index()
    df["z_volume"] = pd.concat(z_vol_list).sort_index()

    # Composite upward-only severity score across breach rate, P95 latency, and backlog aging
    df["composite_z"] = (
        0.40 * df["z_breach"].clip(lower=0.0)
        + 0.35 * df["z_p95"].clip(lower=0.0)
        + 0.25 * df["z_backlog"].clip(lower=0.0)
    )

    # Multivariate anomaly detection on standardized operational deviations
    feature_cols = [
        "z_p95", "z_breach", "z_backlog", "z_volume",
        "p95_ratio_vs_14d", "breach_delta_pp", "backlog_ratio_vs_14d",
    ]
    valid_mask = df[feature_cols].notna().all(axis=1)
    df["iso_score"] = 0.0
    df["iso_flag"] = False

    X = df.loc[valid_mask, feature_cols].to_numpy(dtype=float)

    if HAS_SKLEARN and len(X) > 30:
        iso = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=seed,
        )
        preds = iso.fit_predict(X)
        scores = -iso.decision_function(X)  # Higher means more anomalous
        df.loc[valid_mask, "iso_score"] = np.round(scores, 4)
        df.loc[valid_mask, "iso_flag"] = preds == -1
    else:
        pos = np.clip(X[:, :4], 0.0, None)
        dist = np.linalg.norm(pos, axis=1)
        thresh = float(np.quantile(dist, 1.0 - contamination))
        df.loc[valid_mask, "iso_score"] = np.round(dist, 4)
        df.loc[valid_mask, "iso_flag"] = dist >= thresh

    # Anti-fatigue gating: require minimum breached volume plus multi-signal confirmation (breach + P95 + backlog)
    min_impact = (df["ticket_count"] >= 12) & (df["breached_tickets"] >= 6)

    is_p1 = (
        valid_mask
        & min_impact
        & (df["iso_flag"])
        & (df["composite_z"] >= 6.0)
        & (df["sla_breach_pct"] >= 45.0)
        & (df["p95_ratio_vs_14d"] >= 1.90)
        & (df["backlog_ratio_vs_14d"] >= 1.60)
    )
    is_p2 = (
        valid_mask
        & min_impact
        & (~is_p1)
        & (df["iso_flag"])
        & (df["composite_z"] >= 5.0)
        & (df["breach_delta_pp"] >= 25.0)
        & (df["p95_ratio_vs_14d"] >= 1.55)
        & (df["backlog_ratio_vs_14d"] >= 1.50)
    )
    is_p3 = (
        valid_mask
        & min_impact
        & (~is_p1)
        & (~is_p2)
        & (df["iso_flag"])
        & (df["composite_z"] >= 4.5)
        & (df["breach_delta_pp"] >= 18.0)
        & (df["p95_ratio_vs_14d"] >= 1.50)
        & (df["backlog_ratio_vs_14d"] >= 1.40)
    )

    df["severity"] = None
    df.loc[is_p3, "severity"] = "P3"
    df.loc[is_p2, "severity"] = "P2"
    df.loc[is_p1, "severity"] = "P1"
    df["is_anomaly"] = df["severity"].notna()

    for col in ["z_p95", "z_breach", "z_backlog", "z_volume", "composite_z"]:
        df[col] = df[col].round(2)

    return df


def evaluate_against_planted(scored_df: pd.DataFrame, db_path: Path) -> dict[str, object]:
    """Verify incident recall and false-positive rate against ground-truth planted incidents."""
    with sqlite3.connect(db_path) as conn:
        incidents = pd.read_sql_query("SELECT * FROM planted_incidents", conn)

    planted_keys: set[tuple[str, str, str]] = set()
    incident_day_map: dict[str, list[tuple[str, str, str]]] = {}

    for _, inc in incidents.iterrows():
        keys = []
        for d in pd.date_range(inc["start_date"], inc["end_date"], freq="D"):
            k = (d.strftime("%Y-%m-%d"), inc["city"], inc["queue"])
            planted_keys.add(k)
            keys.append(k)
        incident_day_map[inc["incident_id"]] = keys

    flagged = scored_df[scored_df["is_anomaly"]]
    flagged_keys = {
        (row["metric_date"].strftime("%Y-%m-%d"), row["city"], row["queue"])
        for _, row in flagged.iterrows()
    }

    true_positive_days = len(planted_keys & flagged_keys)
    false_positive_days = len(flagged_keys - planted_keys)
    incidents_detected = sum(
        1 for keys in incident_day_map.values() if any(k in flagged_keys for k in keys)
    )

    precision = true_positive_days / len(flagged_keys) if flagged_keys else 0.0
    day_recall = true_positive_days / len(planted_keys) if planted_keys else 0.0
    incident_recall = incidents_detected / len(incident_day_map) if incident_day_map else 0.0

    return {
        "planted_incidents": len(incident_day_map),
        "incidents_detected": incidents_detected,
        "incident_recall_pct": round(incident_recall * 100.0, 2),
        "planted_incident_days": len(planted_keys),
        "flagged_days_total": len(flagged_keys),
        "true_positive_days": true_positive_days,
        "false_positive_days": false_positive_days,
        "day_precision_pct": round(precision * 100.0, 2),
        "day_recall_pct": round(day_recall * 100.0, 2),
    }


def build_webhook_alerts(scored_df: pd.DataFrame) -> list[dict]:
    """Convert flagged SLA anomalies into structured PagerDuty/Slack-compatible webhook JSON payloads."""
    flagged = scored_df[scored_df["is_anomaly"]].sort_values(
        ["severity", "metric_date", "composite_z"], ascending=[True, True, False]
    )
    alerts: list[dict] = []
    for _, row in flagged.iterrows():
        d_str = row["metric_date"].strftime("%Y-%m-%d")
        raw_key = f"{d_str}:{row['city']}:{row['queue']}"
        alert_id = "SLA-" + hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:8].upper()
        alerts.append(
            {
                "alert_id": alert_id,
                "event_type": "ops.sla.anomaly",
                "severity": row["severity"],
                "metric_date": d_str,
                "city": row["city"],
                "queue": row["queue"],
                "summary": (
                    f"[{row['severity']}] {row['city']} {row['queue']} SLA breach hit "
                    f"{row['sla_breach_pct']:.1f}% (+{row['breach_delta_pp']:.1f} pp vs 14d baseline), "
                    f"P95={row['p95_resolution_mins']:.0f}m ({row['p95_ratio_vs_14d']:.2f}x baseline)"
                ),
                "observed": {
                    "ticket_count": int(row["ticket_count"]),
                    "sla_breach_pct": float(row["sla_breach_pct"]),
                    "p50_resolution_mins": float(row["p50_resolution_mins"]),
                    "p90_resolution_mins": float(row["p90_resolution_mins"]),
                    "p95_resolution_mins": float(row["p95_resolution_mins"]),
                    "avg_backlog_age_hrs": float(row["avg_backlog_age_hrs"]),
                },
                "baseline_14d": {
                    "sla_breach_pct": float(row["rolling_14d_breach_pct"]),
                    "p95_resolution_mins": float(row["rolling_14d_p95_mins"]),
                    "ticket_count": float(row["rolling_14d_ticket_count"]),
                    "avg_backlog_age_hrs": float(row["rolling_14d_backlog_hrs"]),
                },
                "detector_scores": {
                    "composite_robust_z": float(row["composite_z"]),
                    "z_breach": float(row["z_breach"]),
                    "z_p95": float(row["z_p95"]),
                    "z_backlog": float(row["z_backlog"]),
                    "isolation_forest_score": float(row["iso_score"]),
                },
                "recommended_runbook": RUNBOOK_MAP.get(row["queue"], "Escalate to regional operations duty manager."),
            }
        )
    return alerts
