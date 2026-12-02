from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.detector import (
    build_webhook_alerts,
    detect_sla_anomalies,
    evaluate_against_planted,
    load_daily_sla_metrics,
)
from src.generate_ops_db import build_ops_sla_db

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "ops_sla.db"
SQL_PATH = ROOT / "sql" / "sla_metrics.sql"

st.set_page_config(page_title="Ops SLA Anomaly Command Center", layout="wide")


@st.cache_data
def load_pipeline() -> tuple[pd.DataFrame, list[dict], dict]:
    if not DB_PATH.exists():
        build_ops_sla_db(DB_PATH, n_days=180, seed=42)
    daily = load_daily_sla_metrics(DB_PATH, SQL_PATH)
    scored = detect_sla_anomalies(daily, window=21, contamination=0.004, seed=42)
    alerts = build_webhook_alerts(scored)
    eval_stats = evaluate_against_planted(scored, DB_PATH)
    return scored, alerts, eval_stats


scored_df, alerts, eval_stats = load_pipeline()
anoms_df = scored_df[scored_df["is_anomaly"]].copy()

st.title("Operations SLA Anomaly Detection & Alerting Command Center")
st.caption("180-day multi-city fulfillment SLA monitoring via SQLite window baselines, causal MAD z-scores, and IsolationForest.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tickets Monitored", f"{int(scored_df['ticket_count'].sum()):,}")
c2.metric("Mean Daily SLA Breach", f"{scored_df['sla_breach_pct'].mean():.2f}%")
c3.metric("Alerts Triggered", f"{len(alerts)}", f"P1: {sum(a['severity']=='P1' for a in alerts)} | P2: {sum(a['severity']=='P2' for a in alerts)}")
c4.metric("Planted Incident Recall", f"{eval_stats['incident_recall_pct']:.0f}%", f"Day Precision: {eval_stats['day_precision_pct']:.1f}%")

tab_feed, tab_drill, tab_heat, tab_webhook = st.tabs(
    ["Incident Alert Feed", "City & Queue Drilldown", "SLA Heatmap", "Webhook JSON Payloads"]
)

with tab_feed:
    sev_filter = st.multiselect("Filter Severities", ["P1", "P2", "P3"], default=["P1", "P2", "P3"])
    view = anoms_df[anoms_df["severity"].isin(sev_filter)].sort_values(["severity", "metric_date"])
    disp = view.copy()
    disp["metric_date"] = disp["metric_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(
        disp[
            [
                "metric_date", "severity", "city", "queue", "ticket_count",
                "sla_breach_pct", "rolling_14d_breach_pct", "p95_resolution_mins",
                "p95_ratio_vs_14d", "avg_backlog_age_hrs", "composite_z", "iso_score",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

with tab_drill:
    col_a, col_b = st.columns(2)
    city = col_a.selectbox("City", sorted(scored_df["city"].unique()))
    queue = col_b.selectbox("Ops Queue", sorted(scored_df["queue"].unique()))
    sub = scored_df[(scored_df["city"] == city) & (scored_df["queue"] == queue)].sort_values("metric_date")
    sub_anom = sub[sub["is_anomaly"]]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sub["metric_date"], y=sub["sla_breach_pct"], mode="lines", name="Daily SLA Breach %"))
    fig.add_trace(go.Scatter(x=sub["metric_date"], y=sub["rolling_14d_breach_pct"], mode="lines", name="14d Rolling Baseline", line=dict(dash="dash")))
    if not sub_anom.empty:
        fig.add_trace(
            go.Scatter(
                x=sub_anom["metric_date"],
                y=sub_anom["sla_breach_pct"],
                mode="markers",
                name="Flagged Anomaly",
                marker=dict(size=11, color="crimson", symbol="diamond"),
                text=sub_anom["severity"],
            )
        )
    fig.update_layout(title=f"{city} — {queue}: SLA Breach % vs 14-Day Trailing Baseline", yaxis_title="Breach %", height=400)
    st.plotly_chart(fig, use_container_width=True)

    fig_p95 = px.line(
        sub,
        x="metric_date",
        y=["p50_resolution_mins", "p90_resolution_mins", "p95_resolution_mins"],
        title=f"{city} — {queue}: P50 / P90 / P95 Resolution Time (SLA Target: {sub['sla_target_mins'].iloc[0]:.0f} mins)",
    )
    fig_p95.add_hline(y=float(sub["sla_target_mins"].iloc[0]), line_dash="dot", line_color="red")
    st.plotly_chart(fig_p95, use_container_width=True)

with tab_heat:
    util = scored_df.copy()
    util["p95_pct_of_sla"] = 100.0 * util["p95_resolution_mins"] / util["sla_target_mins"]
    piv = util.pivot_table(index="city", columns="queue", values="p95_pct_of_sla", aggfunc="mean")
    fig_hm = px.imshow(
        piv,
        text_auto=".1f",
        color_continuous_scale="YlOrRd",
        labels=dict(x="Ops Queue", y="City", color="P95 / SLA (%)"),
        aspect="auto",
    )
    st.plotly_chart(fig_hm, use_container_width=True)

with tab_webhook:
    st.subheader(f"Structured Webhook Alert Payloads ({len(alerts)} alerts)")
    if alerts:
        idx = st.selectbox("Select Alert", range(len(alerts)), format_func=lambda i: f"{alerts[i]['alert_id']} | {alerts[i]['severity']} | {alerts[i]['metric_date']} | {alerts[i]['city']} {alerts[i]['queue']}")
        st.json(alerts[idx])
        st.download_button(
            "Download alerts.json",
            data=json.dumps(alerts, indent=2),
            file_name="alerts.json",
            mime="application/json",
        )
