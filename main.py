from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.charts import generate_ops_charts
from src.detector import (
    build_webhook_alerts,
    detect_sla_anomalies,
    evaluate_against_planted,
    load_daily_sla_metrics,
)
from src.generate_ops_db import build_ops_sla_db
from src.notifier import dispatch_alerts

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "ops_sla.db"
SQL_PATH = ROOT / "sql" / "sla_metrics.sql"
OUT_DIR = ROOT / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Operations SLA Anomaly Detection & Alerting Pipeline")
    parser.add_argument("--rebuild", action="store_true", help="Force regeneration of data/ops_sla.db")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional webhook URL for live POST delivery")
    parser.add_argument("--live", action="store_true", help="Send live webhook POST requests (default is dry-run)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.rebuild or not DB_PATH.exists():
        db_stats = build_ops_sla_db(DB_PATH, n_days=180, seed=args.seed)
        print(f"Generated Ops SLA SQLite DB at {DB_PATH}: {db_stats}")
    else:
        print(f"Using existing Ops SLA DB at {DB_PATH}")

    daily_df = load_daily_sla_metrics(DB_PATH, SQL_PATH)
    scored_df = detect_sla_anomalies(daily_df, window=21, contamination=0.004, seed=args.seed)
    eval_metrics = evaluate_against_planted(scored_df, DB_PATH)
    alerts = build_webhook_alerts(scored_df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dispatch_receipt = dispatch_alerts(
        alerts=alerts,
        output_json_path=OUT_DIR / "alerts.json",
        webhook_url=args.webhook_url,
        dry_run=not args.live,
    )

    scored_out = scored_df.copy()
    scored_out["metric_date"] = scored_out["metric_date"].dt.strftime("%Y-%m-%d")
    scored_out.to_csv(OUT_DIR / "daily_sla_metrics.csv", index=False)

    anoms = scored_out[scored_out["is_anomaly"]].sort_values(["severity", "metric_date"])
    anoms.to_csv(OUT_DIR / "detected_anomalies.csv", index=False)

    sev_counts = anoms["severity"].value_counts().to_dict()
    queue_summary = (
        daily_df.groupby("queue", as_index=False)
        .agg(
            total_tickets=("ticket_count", "sum"),
            avg_breach_pct=("sla_breach_pct", "mean"),
            avg_p50_mins=("p50_resolution_mins", "mean"),
            avg_p95_mins=("p95_resolution_mins", "mean"),
            sla_target_mins=("sla_target_mins", "first"),
        )
        .round(2)
    )
    queue_summary.to_csv(OUT_DIR / "queue_sla_summary.csv", index=False)

    summary = {
        "total_city_queue_days": int(len(daily_df)),
        "total_tickets_evaluated": int(daily_df["ticket_count"].sum()),
        "overall_sla_breach_pct": round(float(daily_df["sla_breach_pct"].mean()), 2),
        "alerts_generated": len(alerts),
        "severity_breakdown": sev_counts,
        "detection_evaluation": eval_metrics,
        "dispatch": dispatch_receipt,
    }
    (OUT_DIR / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    charts = generate_ops_charts(scored_df, OUT_DIR)

    print("\n=== QUEUE SLA PERFORMANCE SUMMARY (180 DAYS) ===")
    print(queue_summary.to_string(index=False))

    print("\n=== DETECTION EVALUATION VS PLANTED INCIDENTS ===")
    for k, v in eval_metrics.items():
        print(f"  {k}: {v}")

    print("\n=== FLAGGED SLA ANOMALIES ===")
    cols = [
        "metric_date", "severity", "city", "queue", "ticket_count",
        "sla_breach_pct", "rolling_14d_breach_pct", "p95_resolution_mins",
        "p95_ratio_vs_14d", "composite_z", "iso_score",
    ]
    print(anoms[cols].to_string(index=False))
    print(f"\nDispatched {len(alerts)} alerts ({dispatch_receipt['mode']}) to {OUT_DIR / 'alerts.json'} and saved {len(charts)} charts.")


if __name__ == "__main__":
    main()
