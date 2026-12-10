SELECT
  k1,
  k2,
  COUNT(*) AS grp_cnt,
  SUM(val) AS total_val
FROM spill_data
GROUP BY k1, k2
ORDER BY total_val DESC, k1 ASC, k2 ASC
LIMIT 100;
