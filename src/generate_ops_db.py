from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = ["Bengaluru", "Mumbai", "Delhi NCR", "Hyderabad", "Pune", "Chennai"]
CITY_VOL_MULT = {
    "Bengaluru": 1.25,
    "Mumbai": 1.20,
    "Delhi NCR": 1.15,
    "Hyderabad": 0.95,
    "Pune": 0.80,
    "Chennai": 0.85,
}

# Queue definitions: (sla_target_mins, base_daily_tickets, base_lognormal_median_mins, sigma)
QUEUE_CONFIG = {
    "dispatch": (120.0, 26, 62.0, 0.36),
    "vendor_onboarding": (480.0, 14, 240.0, 0.38),
    "billing": (240.0, 18, 118.0, 0.35),
    "delivery_escalation": (90.0, 22, 47.0, 0.37),
}

# Five planted SLA breach incidents across 180 days (2025-06-15 to 2025-12-11)
PLANTED_INCIDENTS = [
    {
        "incident_id": "INC-001",
        "start_date": "2025-07-18",
        "end_date": "2025-07-19",
        "city": "Bengaluru",
        "queue": "dispatch",
        "res_mult": 2.65,
        "vol_mult": 1.45,
        "backlog_add_hrs": 18.0,
        "expected_severity": "P1",
        "root_cause": "Fulfillment hub sorter PLC outage causing dispatch queue pileup",
    },
    {
        "incident_id": "INC-002",
        "start_date": "2025-08-11",
        "end_date": "2025-08-12",
        "city": "Mumbai",
        "queue": "delivery_escalation",
        "res_mult": 2.55,
        "vol_mult": 1.80,
        "backlog_add_hrs": 16.0,
        "expected_severity": "P1",
        "root_cause": "Monsoon last-mile fleet disruption driving escalation backlog",
    },
    {
        "incident_id": "INC-003",
        "start_date": "2025-09-04",
        "end_date": "2025-09-04",
        "city": "Delhi NCR",
        "queue": "billing",
        "res_mult": 2.45,
        "vol_mult": 1.55,
        "backlog_add_hrs": 15.0,
        "expected_severity": "P1",
        "root_cause": "GST invoice reconciliation API timeout spike",
    },
    {
        "incident_id": "INC-004",
        "start_date": "2025-10-15",
        "end_date": "2025-10-16",
        "city": "Hyderabad",
        "queue": "vendor_onboarding",
        "res_mult": 2.10,
        "vol_mult": 1.65,
        "backlog_add_hrs": 22.0,
        "expected_severity": "P2",
        "root_cause": "Festive season seller signup surge overwhelming KYC desk",
    },
    {
        "incident_id": "INC-005",
        "start_date": "2025-11-22",
        "end_date": "2025-11-22",
        "city": "Pune",
        "queue": "dispatch",
        "res_mult": 1.95,
        "vol_mult": 1.35,
        "backlog_add_hrs": 11.0,
        "expected_severity": "P2",
        "root_cause": "3PL carrier manifest sync delay",
    },
]

SCHEMA_SQL = """
DROP TABLE IF EXISTS sla_tickets;
DROP TABLE IF EXISTS sla_targets;
DROP TABLE IF EXISTS planted_incidents;

CREATE TABLE sla_targets (
    queue TEXT PRIMARY KEY,
    sla_target_mins REAL NOT NULL,
    owner_team TEXT NOT NULL
);

CREATE TABLE sla_tickets (
    ticket_id INTEGER PRIMARY KEY,
    created_date TEXT NOT NULL,
    city TEXT NOT NULL,
    queue TEXT NOT NULL,
    sla_target_mins REAL NOT NULL,
    resolution_mins REAL NOT NULL,
    breached_sla INTEGER NOT NULL,
    backlog_age_hrs REAL NOT NULL,
    FOREIGN KEY (queue) REFERENCES sla_targets(queue)
);

CREATE TABLE planted_incidents (
    incident_id TEXT PRIMARY KEY,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    city TEXT NOT NULL,
    queue TEXT NOT NULL,
    expected_severity TEXT NOT NULL,
    root_cause TEXT NOT NULL
);

CREATE INDEX idx_tickets_date_city_queue ON sla_tickets(created_date, city, queue);
CREATE INDEX idx_tickets_queue ON sla_tickets(queue);
"""


def build_ops_sla_db(
    db_path: str | Path,
    n_days: int = 180,
    seed: int = 42,
) -> dict[str, int]:
    """Simulate 180 days of fulfillment ops SLA logs across 6 cities and 4 queues with 5 planted incidents."""
    rng = np.random.default_rng(seed)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2025-06-15", periods=n_days, freq="D")

    # Map (date_str, city, queue) -> incident dict for fast lookup
    incident_map: dict[tuple[str, str, str], dict] = {}
    for inc in PLANTED_INCIDENTS:
        for d in pd.date_range(inc["start_date"], inc["end_date"], freq="D"):
            incident_map[(d.strftime("%Y-%m-%d"), inc["city"], inc["queue"])] = inc

    target_rows = [
        ("dispatch", 120.0, "Fulfillment Operations"),
        ("vendor_onboarding", 480.0, "Seller Trust & Onboarding"),
        ("billing", 240.0, "Finance & Settlements Ops"),
        ("delivery_escalation", 90.0, "Last-Mile Logistics Ops"),
    ]

    incident_rows = [
        (
            inc["incident_id"],
            inc["start_date"],
            inc["end_date"],
            inc["city"],
            inc["queue"],
            inc["expected_severity"],
            inc["root_cause"],
        )
        for inc in PLANTED_INCIDENTS
    ]

    tickets_rows: list[tuple] = []
    ticket_id = 0

    for d_idx, dt in enumerate(dates):
        d_str = dt.strftime("%Y-%m-%d")
        dow = dt.dayofweek  # 0=Mon .. 6=Sun

        # Realistic weekly cadence: Mon/Tue peak volume, Sat/Sun lighter volume + slight staffing latency bump
        dow_vol_mult = [1.14, 1.10, 1.02, 1.00, 1.04, 0.84, 0.80][dow]
        dow_res_mult = [1.04, 1.02, 0.99, 0.98, 1.00, 1.08, 1.10][dow]
        # Subtle festive H2 drift
        seasonal_drift = 1.0 + 0.06 * np.sin(2.0 * np.pi * d_idx / 180.0)

        for city in CITIES:
            c_mult = CITY_VOL_MULT[city]
            for queue, (sla_target, base_vol, base_med, sigma) in QUEUE_CONFIG.items():
                inc = incident_map.get((d_str, city, queue))
                vol_mult = inc["vol_mult"] if inc else 1.0
                res_mult = inc["res_mult"] if inc else 1.0
                backlog_add = inc["backlog_add_hrs"] if inc else 0.0

                lam = max(6.0, base_vol * c_mult * dow_vol_mult * seasonal_drift * vol_mult)
                n_tickets = int(rng.poisson(lam))

                # Resolution time drawn from lognormal; mild daily operational jitter
                day_jitter = float(rng.normal(1.0, 0.04))
                med_mins = base_med * dow_res_mult * res_mult * max(0.85, day_jitter)
                res_times = rng.lognormal(mean=np.log(med_mins), sigma=sigma, size=n_tickets)
                res_times = np.round(np.clip(res_times, 5.0, sla_target * 6.0), 1)
                breached = (res_times > sla_target).astype(int)

                # Backlog age correlates with resolution time and spikes during incidents
                backlog_base = (res_times / 60.0) * rng.uniform(1.1, 2.2, size=n_tickets) + backlog_add * rng.uniform(0.65, 1.35, size=n_tickets)
                backlog_hrs = np.round(np.clip(backlog_base, 0.2, 96.0), 2)

                for i in range(n_tickets):
                    ticket_id += 1
                    tickets_rows.append((
                        ticket_id,
                        d_str,
                        city,
                        queue,
                        sla_target,
                        float(res_times[i]),
                        int(breached[i]),
                        float(backlog_hrs[i]),
                    ))

    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.executemany("INSERT INTO sla_targets VALUES (?, ?, ?)", target_rows)
        conn.executemany("INSERT INTO planted_incidents VALUES (?, ?, ?, ?, ?, ?, ?)", incident_rows)
        conn.executemany("INSERT INTO sla_tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?)", tickets_rows)
        conn.commit()

    return {
        "days": n_days,
        "cities": len(CITIES),
        "queues": len(QUEUE_CONFIG),
        "tickets": len(tickets_rows),
        "planted_incidents": len(PLANTED_INCIDENTS),
    }


if __name__ == "__main__":
    out_db = Path(__file__).resolve().parents[1] / "data" / "ops_sla.db"
    stats = build_ops_sla_db(out_db)
    print(f"Built {out_db}: {stats}")
