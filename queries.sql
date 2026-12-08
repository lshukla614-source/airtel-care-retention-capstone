-- name: churn_by_contract
SELECT
    contract,
    COUNT(*) AS subscribers,
    SUM(churned) AS churned,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_pct
FROM subscribers
GROUP BY contract
ORDER BY churn_rate_pct DESC;

-- name: plan_revenue_and_usage
WITH sub_rev AS (
    SELECT
        plan_id,
        COUNT(*) AS subscribers,
        COALESCE(SUM(monthly_charges_inr), 0) AS mrr_inr
    FROM subscribers
    GROUP BY plan_id
),
sub_use AS (
    SELECT
        s.plan_id,
        AVG(u.data_gb) AS avg_gb
    FROM subscribers s
    JOIN monthly_usage u ON s.subscriber_id = u.subscriber_id
    GROUP BY s.plan_id
)
SELECT
    p.plan_id,
    p.plan_name,
    p.line,
    p.monthly_price_inr,
    p.data_cap_gb,
    COALESCE(r.subscribers, 0) AS subscribers,
    COALESCE(r.mrr_inr, 0) AS mrr_inr,
    ROUND(COALESCE(u.avg_gb, 0), 2) AS avg_monthly_gb,
    ROUND(COALESCE(100.0 * u.avg_gb / p.data_cap_gb, 0), 2) AS cap_utilisation_pct
FROM plans p
LEFT JOIN sub_rev r ON p.plan_id = r.plan_id
LEFT JOIN sub_use u ON p.plan_id = u.plan_id
ORDER BY p.plan_id;

-- name: city_sla_and_churn
SELECT
    s.city,
    COUNT(DISTINCT s.subscriber_id) AS subscribers,
    ROUND(100.0 * SUM(CASE WHEN s.churned = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct,
    COALESCE(t.closed_tickets, 0) AS closed_tickets,
    COALESCE(t.avg_res_hrs, 0) AS avg_res_hrs,
    COALESCE(t.p90_res_hrs, 0) AS p90_res_hrs
FROM (
    SELECT
        city,
        COUNT(*) AS sub_cnt,
        ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_pct
    FROM subscribers
    GROUP BY city
) c
JOIN subscribers s ON s.city = c.city
LEFT JOIN (
    WITH ordered AS (
        SELECT
            city,
            resolution_hours,
            ROW_NUMBER() OVER (PARTITION BY city ORDER BY resolution_hours) AS rn,
            COUNT(*) OVER (PARTITION BY city) AS cnt
        FROM tickets
        WHERE resolution_hours IS NOT NULL
    )
    SELECT
        city,
        MAX(cnt) AS closed_tickets,
        ROUND(AVG(resolution_hours), 2) AS avg_res_hrs,
        ROUND(MAX(CASE WHEN rn = CAST(CEIL(0.9 * cnt) AS INTEGER) THEN resolution_hours END), 2) AS p90_res_hrs
    FROM ordered
    GROUP BY city
) t ON c.city = t.city
GROUP BY s.city, t.closed_tickets, t.avg_res_hrs, t.p90_res_hrs
ORDER BY avg_res_hrs DESC;

-- name: usage_drop_vs_churn
WITH oct_usage AS (
    SELECT subscriber_id, data_gb AS oct_gb
    FROM monthly_usage
    WHERE month = '2026-10'
),
prev_usage AS (
    SELECT subscriber_id, AVG(data_gb) AS prev5_avg_gb
    FROM monthly_usage
    WHERE month IN ('2026-05', '2026-06', '2026-07', '2026-08', '2026-09')
    GROUP BY subscriber_id
),
flagged AS (
    SELECT
        s.subscriber_id,
        s.churned,
        CASE WHEN o.oct_gb < 0.70 * p.prev5_avg_gb THEN 'drop_gt_30pct' ELSE 'stable_or_mild' END AS usage_trend
    FROM subscribers s
    JOIN oct_usage o ON s.subscriber_id = o.subscriber_id
    JOIN prev_usage p ON s.subscriber_id = p.subscriber_id
)
SELECT
    usage_trend,
    COUNT(*) AS subscribers,
    SUM(churned) AS churned,
    ROUND(100.0 * SUM(churned) / COUNT(*), 2) AS churn_rate_pct
FROM flagged
GROUP BY usage_trend
ORDER BY churn_rate_pct DESC;

-- name: top_risk_subscribers
WITH open_tix AS (
    SELECT subscriber_id, COUNT(*) AS open_tickets
    FROM tickets
    WHERE resolution_hours IS NULL
    GROUP BY subscriber_id
)
SELECT
    s.subscriber_id,
    s.name,
    s.city,
    s.plan_id,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    COALESCE(o.open_tickets, 0) AS open_tickets
FROM subscribers s
LEFT JOIN open_tix o ON s.subscriber_id = o.subscriber_id
WHERE s.churned = 0
  AND s.contract = 'month-to-month'
  AND s.tenure_months < 12
  AND s.support_calls_30d >= 2
ORDER BY s.support_calls_30d DESC, open_tickets DESC, s.monthly_charges_inr DESC, s.subscriber_id ASC
LIMIT 25;

-- name: agent_load_vs_speed
WITH tix_stats AS (
    SELECT
        agent_id,
        COUNT(*) AS closed_tickets,
        ROUND(AVG(resolution_hours), 2) AS avg_res_hrs
    FROM tickets
    WHERE resolution_hours IS NOT NULL
    GROUP BY agent_id
)
SELECT
    a.agent_id,
    a.agent_name,
    a.city,
    COALESCE(t.closed_tickets, 0) AS closed_tickets,
    t.avg_res_hrs,
    RANK() OVER (ORDER BY t.avg_res_hrs ASC NULLS LAST) AS speed_rank
FROM agents a
LEFT JOIN tix_stats t ON a.agent_id = t.agent_id
ORDER BY speed_rank ASC, a.agent_id ASC;
-- name: channel_category_matrix
SELECT
    category,
    COUNT(*) AS total_closed,
    ROUND(AVG(CASE WHEN channel = 'app' THEN resolution_hours END), 2) AS app_avg_hrs,
    ROUND(AVG(CASE WHEN channel = 'call' THEN resolution_hours END), 2) AS call_avg_hrs,
    ROUND(AVG(CASE WHEN channel = 'store' THEN resolution_hours END), 2) AS store_avg_hrs
FROM tickets
WHERE resolution_hours IS NOT NULL
GROUP BY category
ORDER BY category;

-- name: cohort_retention
SELECT
    SUBSTR(signup_date, 1, 4) AS signup_year,
    COUNT(*) AS subscribers,
    SUM(churned) AS churned,
    ROUND(100.0 * (COUNT(*) - SUM(churned)) / COUNT(*), 2) AS retention_pct,
    ROUND(AVG(monthly_charges_inr), 2) AS avg_charges_inr
FROM subscribers
GROUP BY SUBSTR(signup_date, 1, 4)
ORDER BY signup_year;

-- name: subscriber_features
WITH u_oct AS (
    SELECT subscriber_id, data_gb AS oct_gb
    FROM monthly_usage
    WHERE month = '2026-10'
),
u_prev AS (
    SELECT subscriber_id, AVG(data_gb) AS prev5_avg_gb
    FROM monthly_usage
    WHERE month IN ('2026-05', '2026-06', '2026-07', '2026-08', '2026-09')
    GROUP BY subscriber_id
),
u_all AS (
    SELECT subscriber_id, AVG(data_gb) AS avg_gb_6m
    FROM monthly_usage
    GROUP BY subscriber_id
),
t_agg AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        SUM(CASE WHEN resolution_hours IS NULL THEN 1 ELSE 0 END) AS open_tickets,
        SUM(CASE WHEN category = 'billing' THEN 1 ELSE 0 END) AS billing_tickets,
        SUM(CASE WHEN category = 'cancellation' THEN 1 ELSE 0 END) AS cancel_tickets,
        COALESCE(AVG(resolution_hours), 0.0) AS avg_res_hrs
    FROM tickets
    GROUP BY subscriber_id
)
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    p.line,
    p.monthly_price_inr,
    p.data_cap_gb,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.total_billed_inr,
    s.support_calls_30d,
    s.autopay,
    ROUND(ua.avg_gb_6m, 2) AS avg_gb_6m,
    ROUND(uo.oct_gb, 2) AS oct_gb,
    ROUND(uo.oct_gb / NULLIF(up.prev5_avg_gb, 0), 4) AS oct_to_prev5_ratio,
    ROUND(ua.avg_gb_6m / p.data_cap_gb, 4) AS cap_utilisation,
    COALESCE(ta.tickets_90d, 0) AS tickets_90d,
    COALESCE(ta.open_tickets, 0) AS open_tickets,
    COALESCE(ta.billing_tickets, 0) AS billing_tickets,
    COALESCE(ta.cancel_tickets, 0) AS cancel_tickets,
    ROUND(COALESCE(ta.avg_res_hrs, 0.0), 2) AS avg_res_hrs,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
JOIN plans p ON s.plan_id = p.plan_id
JOIN u_oct uo ON s.subscriber_id = uo.subscriber_id
JOIN u_prev up ON s.subscriber_id = up.subscriber_id
JOIN u_all ua ON s.subscriber_id = ua.subscriber_id
LEFT JOIN t_agg ta ON s.subscriber_id = ta.subscriber_id
ORDER BY s.subscriber_id;