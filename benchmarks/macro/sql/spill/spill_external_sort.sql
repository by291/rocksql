SELECT
  id,
  k1,
  k2,
  val
FROM (
  SELECT
    id,
    k1,
    k2,
    val
  FROM spill_data
  ORDER BY k2 DESC, val ASC, id ASC
) sorted
LIMIT 50;
