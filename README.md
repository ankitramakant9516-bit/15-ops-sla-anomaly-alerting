# Automated Operations SLA Anomaly Detection & Alerting Pipeline

**Author:** Ankit Prajapati (`ankitramakant9516-bit`) | M.Tech, IIT Kanpur

An automated operations monitoring and incident alerting pipeline tracking **180 days** of fulfillment SLA telemetry (**88,531 tickets**) across **6 Indian metro cities** and **4 operational queues** (`dispatch`, `vendor_onboarding`, `billing`, `delivery_escalation`). Combines native SQLite window-function quantile & trailing-baseline computation with a hybrid **causal rolling MAD Z-score + multivariate `IsolationForest`** detector, SRE anti-fatigue gating, severity tiering (`P1/P2/P3`), and structured webhook JSON alert generation.

## Architecture & Repository Layout

```text
15-ops-sla-anomaly-alerting/
├── data/
│   └── ops_sla.db                     # 180-day SQLite SLA ticket warehouse (88,531 tickets)
├── sql/
│   └── sla_metrics.sql                # Native SQLite P50/P90/P95 percentiles & 14d trailing baselines
├── src/
│   ├── generate_ops_db.py             # Multi-city ops simulator with seasonality & 5 planted incidents
│   ├── detector.py                    # Causal rolling MAD z-score + IsolationForest + P1/P2/P3 tiering
│   ├── notifier.py                    # Webhook JSON serializer & optional HTTP POST dispatcher (dry-run)
│   └── charts.py                      # Matplotlib diagnostic chart builder
├── outputs/                           # alerts.json, daily_sla_metrics.csv, summary JSON, 3 PNG charts
├── tests/test_ops_sla.py              # SQL percentile, baseline leakage, recall/precision & webhook tests
├── main.py                            # End-to-end CLI pipeline runner
└── app.py                             # Streamlit Ops SLA Command Center
```

## Detection Methodology

1. **Leak-Free SQL Baselines (`sql/sla_metrics.sql`):** Computes exact daily empirical `P50`, `P90`, and `P95` resolution times using `ROW_NUMBER() OVER` and `COUNT(*) OVER`, alongside strictly trailing 14-day rolling baselines (`ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING`) so current-day spikes never contaminate their own baseline.
2. **Causal Rolling Robust Z-Score (MAD):** Computes trailing 21-day median/MAD z-scores independently per `(city, queue)` across SLA breach rate, P95 latency, backlog age, and volume, forming an upward-only weighted `composite_z`.
3. **Multivariate `IsolationForest` + Anti-Fatigue Gating:** Confirms anomalies jointly across breach delta, P95 ratio, backlog aging ratio, and volume shifts while enforcing a minimum operational impact gate (`ticket_count >= 12` and `breached_tickets >= 6`) to prevent low-volume weekend noise from paging on-call engineers.

## Key Verified Results (`main.py` Run)

### 1. 180-Day Queue SLA Summary (4,320 City-Queue Days | 88,531 Tickets)

| Ops Queue | Total Tickets | SLA Target (mins) | Mean Daily Breach % | Mean P50 (mins) | Mean P95 (mins) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dispatch` | 28,792 | 120.0 | 4.26% | 63.53 | 104.19 |
| `delivery_escalation` | 24,199 | 90.0 | 5.10% | 48.32 | 79.95 |
| `billing` | 19,896 | 240.0 | 2.93% | 120.33 | 190.10 |
| `vendor_onboarding` | 15,644 | 480.0 | 4.29% | 244.93 | 389.32 |

### 2. Incident Detection Accuracy vs 5 Planted SLA Incidents

- **Incident Recall:** `5 / 5` (**100.0%**)
- **Incident-Day Recall:** `8 / 8` (**100.0%**)
- **Incident-Day Precision:** `8 / 8` (**100.0%**, `0` false positives across 4,320 city-queue days)
- **Severity Breakdown:** `6 P1` alerts, `2 P2` alerts written to `outputs/alerts.json` (dry-run dispatch)

### 3. Flagged SLA Incidents (`outputs/alerts.json`)

| Date | Severity | City | Queue | Breach % (vs 14d) | P95 Mins (Ratio) | Composite Z | Iso Score |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `2025-07-18` | **P1** | Bengaluru | `dispatch` | 87.50% (5.98%) | 240.5m (2.17x) | 49.73 | 0.1419 |
| `2025-07-19` | **P1** | Bengaluru | `dispatch` | 85.71% (11.46%) | 297.5m (2.50x) | 9.50 | 0.1149 |
| `2025-08-11` | **P1** | Mumbai | `delivery_escalation` | 90.91% (4.12%) | 258.5m (3.16x) | 47.56 | 0.1488 |
| `2025-08-12` | **P1** | Mumbai | `delivery_escalation` | 80.60% (10.12%) | 218.9m (2.32x) | 8.00 | 0.1256 |
| `2025-09-04` | **P1** | Delhi NCR | `billing` | 50.00% (1.75%) | 367.4m (1.96x) | 31.15 | 0.1334 |
| `2025-11-22` | **P1** | Pune | `dispatch` | 62.07% (3.26%) | 198.1m (1.98x) | 21.86 | 0.1248 |
| `2025-10-15` | **P2** | Hyderabad | `vendor_onboarding` | 44.44% (4.75%) | 820.9m (2.03x) | 15.82 | 0.1086 |
| `2025-10-16` | **P2** | Hyderabad | `vendor_onboarding` | 42.86% (7.92%) | 705.0m (1.61x) | 6.65 | 0.0628 |

## Quickstart

```bash
pip install -r requirements.txt

# Build ops SQLite DB, compute SQL baselines, detect anomalies & generate dry-run webhook alerts
python main.py --rebuild

# Optional live webhook dispatch
python main.py --live --webhook-url https://hooks.example.com/ops-alerts

# Run test suite
pytest -q

# Launch interactive Streamlit Ops Command Center
streamlit run app.py
```
