-- LLM Report Summariser with Guardrails: SQL equivalents
-- The fact pack is built in Python for this project. These queries show
-- how the same checked facts would be produced in a warehouse, so the
-- summariser never queries raw tables itself.

-- 1. Monthly KPI table with month-on-month change (LAG window function)
SELECT
    month,
    orders,
    revenue_gbp,
    avg_order_value_gbp,
    conversion_rate_pct,
    cancellation_rate_pct,
    online_revenue_share_pct,
    ROUND(100.0 * (revenue_gbp - LAG(revenue_gbp) OVER (ORDER BY month))
          / LAG(revenue_gbp) OVER (ORDER BY month), 2) AS revenue_mom_pct,
    ROUND(100.0 * (orders - LAG(orders) OVER (ORDER BY month))
          / LAG(orders) OVER (ORDER BY month), 2) AS orders_mom_pct
FROM kpi_monthly
ORDER BY month;

-- 2. Year-on-year change (LAG 12) for the same fact pack
SELECT
    month,
    revenue_gbp,
    ROUND(100.0 * (revenue_gbp - LAG(revenue_gbp, 12) OVER (ORDER BY month))
          / LAG(revenue_gbp, 12) OVER (ORDER BY month), 2) AS revenue_yoy_pct
FROM kpi_monthly
ORDER BY month;

-- 3. Data quality gate before any summary is written:
--    the run should stop if this returns any rows.
SELECT month, 'missing or non-positive revenue' AS issue
FROM kpi_monthly
WHERE revenue_gbp IS NULL OR revenue_gbp <= 0
UNION ALL
SELECT month, 'rate outside 0 to 100' AS issue
FROM kpi_monthly
WHERE conversion_rate_pct NOT BETWEEN 0 AND 100
   OR cancellation_rate_pct NOT BETWEEN 0 AND 100
   OR online_revenue_share_pct NOT BETWEEN 0 AND 100;
