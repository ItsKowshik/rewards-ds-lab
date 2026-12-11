-- Staging: one clean row per event_id. Rejects are kept in a table, not silently dropped.
DROP TABLE IF EXISTS stg_events;
DROP TABLE IF EXISTS rejected_events;

CREATE TABLE rejected_events AS
SELECT *, CASE
    WHEN user_id IS NULL THEN 'null_user'
    WHEN ts > '2026-12-31 23:59:59' THEN 'future_ts'
    WHEN event_type = 'payout' AND amount < 0 THEN 'negative_payout'
  END AS reason
FROM raw_events
WHERE user_id IS NULL OR ts > '2026-12-31 23:59:59' OR (event_type = 'payout' AND amount < 0);

CREATE TABLE stg_events AS
WITH ranked AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY ts) AS rn
  FROM raw_events
  WHERE user_id IS NOT NULL
    AND ts <= '2026-12-31 23:59:59'
    AND NOT (event_type = 'payout' AND amount < 0)
)
SELECT event_id, CAST(user_id AS INTEGER) AS user_id, event_type, ts, DATE(ts) AS day, amount
FROM ranked WHERE rn = 1;
