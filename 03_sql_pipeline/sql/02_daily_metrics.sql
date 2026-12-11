DROP TABLE IF EXISTS daily_metrics;
CREATE TABLE daily_metrics AS
SELECT day,
       COUNT(DISTINCT CASE WHEN event_type = 'session' THEN user_id END) AS dau,
       SUM(event_type = 'offer_view')     AS offer_views,
       SUM(event_type = 'offer_complete') AS offer_completes,
       ROUND(1.0 * SUM(event_type = 'offer_complete') / NULLIF(SUM(event_type = 'offer_view'), 0), 4) AS completion_rate,
       ROUND(SUM(CASE WHEN event_type = 'payout' THEN amount ELSE 0 END), 2) AS payout_total
FROM stg_events
GROUP BY day;
