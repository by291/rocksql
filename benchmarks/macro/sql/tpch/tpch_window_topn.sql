SELECT
  o_custkey,
  o_orderkey,
  o_totalprice,
  rn
FROM (
  SELECT
    o_custkey,
    o_orderkey,
    o_totalprice,
    ROW_NUMBER() OVER (
      PARTITION BY o_custkey
      ORDER BY o_totalprice DESC, o_orderkey ASC
    ) AS rn
  FROM orders
) ranked
WHERE rn <= 3
ORDER BY o_custkey ASC, rn ASC
LIMIT 200;
