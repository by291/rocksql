-- =============================================================================
-- benchmarks/wire/pgbench_oltp_rw.sql — Striped Multi-Statement Transfer Txn
-- =============================================================================
-- RockSQL defaults to REPEATABLE READ, so we explicitly open `READ COMMITTED`
-- (matching PostgreSQL pgbench semantics) and partition account IDs into
-- disjoint per-`:client_id` stripes with canonical `a1 < a2` lock ordering to
-- eliminate 40001/40P01 retry jitter across concurrent clients.
-- =============================================================================

\set stripe_len (:scale_rows / :nclients)
\set stripe_start (1 + :client_id * :stripe_len)
\set max_off1 (:stripe_len - 2)
\set off1 random(0, :max_off1)
\set min_off2 (:off1 + 1)
\set max_off2 (:stripe_len - 1)
\set off2 random(:min_off2, :max_off2)
\set a1 (:stripe_start + :off1)
\set a2 (:stripe_start + :off2)
\set delta random(1, 100)

BEGIN ISOLATION LEVEL READ COMMITTED;
SELECT abalance FROM wire_accounts WHERE aid = :a1;
SELECT abalance FROM wire_accounts WHERE aid = :a2;
UPDATE wire_accounts SET abalance = abalance - :delta WHERE aid = :a1;
UPDATE wire_accounts SET abalance = abalance + :delta WHERE aid = :a2;
COMMIT;
