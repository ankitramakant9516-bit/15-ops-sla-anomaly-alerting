from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.detector import (
    build_webhook_alerts,
    detect_sla_anomalies,
    evaluate_against_planted,
    load_daily_sla_metrics,
)
from src.generate_ops_db import build_ops_sla_db
from src.notifier import dispatch_alerts

SQL_PATH = Path(__file__).resolve().parents[1] / "sql" / "sla_metrics.sql"


@pytest.fixture(scope="module")
def ops_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_path = tmp_path_factory.mktemp("ops") / "ops_sla.db"
    stats = build_ops_sla_db(db_path, n_days=180, seed=42)
    assert stats["days"] == 180
    assert stats["cities"] == 6
    assert stats["queues"] == 4
    assert stats["tickets"] > 60_000
    return db_path


def test_sql_quantiles_and_rolling_baselines(ops_db: Path) -> None:
    df = load_daily_sla_metrics(ops_db, SQL_PATH)
    assert len(df) == 180 * 6 * 4
    assert (df["p50_resolution_mins"] <= df["p90_resolution_mins"]).all()
    assert (df["p90_resolution_mins"] <= df["p95_resolution_mins"]).all()
    assert df["sla_breach_pct"].between(0.0, 100.0).all()
    # First day per (city, queue) has NULL trailing 14d baseline because current day is excluded
    first_days = df.sort_values("metric_date").groupby(["city", "queue"]).nth(0)
    assert first_days["rolling_14d_p95_mins"].isna().all()


def test_detector_recovers_all_five_planted_incidents(ops_db: Path) -> None:
    df = load_daily_sla_metrics(ops_db, SQL_PATH)
    scored = detect_sla_anomalies(df, window=21, contamination=0.004, seed=42)
    eval_stats = evaluate_against_planted(scored, ops_db)

    assert eval_stats["incidents_detected"] == 5
    assert eval_stats["incident_recall_pct"] == 100.0
    assert eval_stats["day_precision_pct"] >= 85.0


def test_webhook_payload_schema_and_dry_run(ops_db: Path, tmp_path: Path) -> None:
    df = load_daily_sla_metrics(ops_db, SQL_PATH)
    scored = detect_sla_anomalies(df, window=21, contamination=0.004, seed=42)
    alerts = build_webhook_alerts(scored)
    assert len(alerts) >= 5

    out_json = tmp_path / "alerts.json"
    receipt = dispatch_alerts(alerts, out_json, dry_run=True)
    assert receipt["mode"] == "dry_run"
    assert receipt["alerts_written"] == len(alerts)

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded) == len(alerts)
    required = {"alert_id", "severity", "metric_date", "city", "queue", "summary", "observed", "baseline_14d", "recommended_runbook"}
    assert required.issubset(loaded[0].keys())
    assert all(a["severity"] in {"P1", "P2", "P3"} for a in loaded)
