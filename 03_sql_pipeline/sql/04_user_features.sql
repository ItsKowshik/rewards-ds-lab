-- One row per user, ready for a model. Features only use events within 14 days of install (no leakage past that window).
DROP TABLE IF EXISTS user_features;
CREATE TABLE user_features AS
WITH installs AS (SELECT user_id, MIN(day) AS install_day FROM stg_events WHERE event_type = 'install' GROUP BY user_id)
SELECT i.user_id, i.install_day,
       SUM(e.event_type = 'session')        AS sessions_14d,
       SUM(e.event_type = 'offer_view')     AS views_14d,
       SUM(e.event_type = 'offer_complete') AS completes_14d,
       ROUND(SUM(CASE WHEN e.event_type = 'payout' THEN e.amount ELSE 0 END), 2) AS payout_14d
FROM installs i
JOIN stg_events e ON e.user_id = i.user_id
 AND JULIANDAY(e.day) - JULIANDAY(i.install_day) BETWEEN 0 AND 13
GROUP BY i.user_id, i.install_day;
