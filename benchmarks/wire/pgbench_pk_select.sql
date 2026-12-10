-- =============================================================================
-- benchmarks/wire/pgbench_pk_select.sql — Single-Row Primary-Key Point Lookup
-- =============================================================================
\set aid random(1, :scale_rows)
SELECT abalance FROM wire_accounts WHERE aid = :aid;
