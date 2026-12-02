-- Daily city-queue SLA KPIs (P50/P90/P95 resolution time, SLA breach %, backlog aging) and trailing 14-day rolling baselines.
WITH ranked_tickets AS (
    SELECT
        created_date AS metric_date,
        city,
        queue,
        sla_target_mins,
        resolution_mins,
        breached_sla,
        backlog_age_hrs,
        ROW_NUMBER() OVER (
            PARTITION BY created_date, city, queue
            ORDER BY resolution_mins
        ) AS rn,
        COUNT(*) OVER (
            PARTITION BY created_date, city, queue
        ) AS grp_n
    FROM sla_tickets
),
daily_agg AS (
    SELECT
        metric_date,
        city,
        queue,
        MAX(sla_target_mins) AS sla_target_mins,
        COUNT(*) AS ticket_count,
        ROUND(100.0 * SUM(breached_sla) / NULLIF(COUNT(*), 0), 2) AS sla_breach_pct,
        ROUND(AVG(resolution_mins), 1) AS avg_resolution_mins,
        -- Exact nearest-rank empirical percentiles computed natively via SQLite window functions
        ROUND(
            MAX(CASE WHEN rn = CAST(0.50 * (grp_n - 1) + 1 AS INTEGER) THEN resolution_mins END),
            1
        ) AS p50_resolution_mins,
        ROUND(
            MAX(CASE WHEN rn = CAST(0.90 * (grp_n - 1) + 1 AS INTEGER) THEN resolution_mins END),
            1
        ) AS p90_resolution_mins,
        ROUND(
            MAX(CASE WHEN rn = CAST(0.95 * (grp_n - 1) + 1 AS INTEGER) THEN resolution_mins END),
            1
        ) AS p95_resolution_mins,
        ROUND(AVG(backlog_age_hrs), 2) AS avg_backlog_age_hrs,
        SUM(CASE WHEN backlog_age_hrs >= 12.0 THEN 1 ELSE 0 END) AS aged_backlog_tickets
    FROM ranked_tickets
    GROUP BY metric_date, city, queue
),
with_baselines AS (
    SELECT
        metric_date,
        city,
        queue,
        sla_target_mins,
        ticket_count,
        sla_breach_pct,
        avg_resolution_mins,
        p50_resolution_mins,
        p90_resolution_mins,
        p95_resolution_mins,
        avg_backlog_age_hrs,
        aged_backlog_tickets,
        -- Strictly trailing 14-day window (14 PRECEDING .. 1 PRECEDING) avoids baseline leakage from current-day incidents
        ROUND(
            AVG(p95_resolution_mins) OVER (
                PARTITION BY city, queue
                ORDER BY metric_date
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ),
            1
        ) AS rolling_14d_p95_mins,
        ROUND(
            AVG(sla_breach_pct) OVER (
                PARTITION BY city, queue
                ORDER BY metric_date
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ),
            2
        ) AS rolling_14d_breach_pct,
        ROUND(
            AVG(ticket_count) OVER (
                PARTITION BY city, queue
                ORDER BY metric_date
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ),
            1
        ) AS rolling_14d_ticket_count,
        ROUND(
            AVG(avg_backlog_age_hrs) OVER (
                PARTITION BY city, queue
                ORDER BY metric_date
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ),
            2
        ) AS rolling_14d_backlog_hrs
    FROM daily_agg
)
SELECT
    metric_date,
    city,
    queue,
    sla_target_mins,
    ticket_count,
    sla_breach_pct,
    avg_resolution_mins,
    p50_resolution_mins,
    p90_resolution_mins,
    p95_resolution_mins,
    avg_backlog_age_hrs,
    aged_backlog_tickets,
    rolling_14d_p95_mins,
    rolling_14d_breach_pct,
    rolling_14d_ticket_count,
    rolling_14d_backlog_hrs,
    ROUND(p95_resolution_mins / NULLIF(rolling_14d_p95_mins, 0), 2) AS p95_ratio_vs_14d,
    ROUND(sla_breach_pct - rolling_14d_breach_pct, 2) AS breach_delta_pp
FROM with_baselines
ORDER BY metric_date, city, queue;
