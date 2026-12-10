SELECT
  grp,
  COUNT(*) AS row_cnt,
  SUM(amount) AS total_amount,
  MIN(tag) AS min_tag,
  MAX(tag) AS max_tag
FROM wide_events
GROUP BY grp
ORDER BY grp ASC;
