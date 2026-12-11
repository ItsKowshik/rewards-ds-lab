-- Day-N retention by install week. A user is retained on day N if they had a session exactly N days after install.
DROP TABLE IF EXISTS retention;
CREATE TABLE retention AS
WITH installs AS (
  SELECT user_id, MIN(day) AS install_day FROM stg_events WHERE event_type = 'install' GROUP BY user_id
), sess AS (
  SELECT DISTINCT user_id, day FROM stg_events WHERE event_type = 'session'
), cohort AS (
  SELECT i.user_id, STRFTIME('%Y-%W', i.install_day) AS install_week,
         CAST(JULIANDAY(s.day) - JULIANDAY(i.install_day) AS INTEGER) AS age
  FROM installs i LEFT JOIN sess s ON s.user_id = i.user_id
)
SELECT install_week,
       COUNT(DISTINCT user_id) AS users,
       ROUND(1.0 * COUNT(DISTINCT CASE WHEN age = 1 THEN user_id END) / COUNT(DISTINCT user_id), 4) AS d1,
       ROUND(1.0 * COUNT(DISTINCT CASE WHEN age = 7 THEN user_id END) / COUNT(DISTINCT user_id), 4) AS d7,
       ROUND(1.0 * COUNT(DISTINCT CASE WHEN age = 14 THEN user_id END) / COUNT(DISTINCT user_id), 4) AS d14
FROM cohort GROUP BY install_week ORDER BY install_week;
