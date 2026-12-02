# `src/txn/` — MVCC, Row/MDL Locks, SSI & Group Commit

Read root `AGENTS.md` first. This file covers `txn`-specific concurrency and durability invariants.

## Global Lock Hierarchy (STRICT DAG — Zero Cycles)
Never invert or nest locks outside this order:
`LockManager` MDL -> `Catalog::cache_mu_` -> `[TxnManager Active Leader Role]` -> `SsiManager::State::mu` -> `ActiveTxnRegistry::mu` (leaf).
- `LockManager::State::mu` and `SessionActivity::mu_` are strict leaf locks and MUST NEVER be held simultaneously with each other or with `SsiManager::State::mu`.
- Register `ScopedWaitCancelCallback` (capturing `std::weak_ptr<State>`) **strictly BEFORE** acquiring `state_->mu` in both `LockManager` and `SsiManager::AcquireSafeSnapshot`.

## Core Invariants
- **Two-tier write buffering (`txn.hpp`, `txn_write_buffer.hpp`)**:
  - Reads (`Get`, `ScanPrefix`, `ScanRange`) merge ONLY `RocksDB cf_data @ read_ts_` + `write_buffer_.committed_`. They MUST NEVER see in-flight `stmt_write_set_` (prevents Halloween Problem and guarantees atomic `RollbackStatement`).
  - Defense-in-depth: `BufferPut`/`BufferDelete` enforce `READ_ONLY` (`25006`) and `txn_max_write_bytes` (`53400`).
- **Row locks & MDL (`lock_manager.hpp`)**:
  - `LockManager` unifies tuple locks (`0x01`/`0x02` KV keys) and table/object MDL (`"\x00mdl:..."` namespace, disjoint from `KeyCodec` prefixes) in one Wait-For Graph so `MDL <-> MDL` and `MDL <-> RowLock` cycles fail immediately with `40P01`.
  - Honor wait policies (`BLOCK`, `NOWAIT` -> `55P03`, `SKIP_LOCKED`) and interrupt priority (`57P01` > `57014` > `55P03`).
  - Maintain statement & savepoint undo marks so `RollbackStatement` / `ROLLBACK TO SAVEPOINT` release new locks and downgrade `SHARE -> EXCLUSIVE` upgrades back to `SHARE`.
- **SSI (`ssi_manager.hpp`)**:
  - Zero overhead for non-`SERIALIZABLE` or `safe_snapshot_exempt` transactions.
  - SIRead locks are NEVER released on statement rollback or `ROLLBACK TO SAVEPOINT`; escalate to table granularity at `max_pred_locks_per_table_` (default 256).
  - `ValidateCommit` MUST be pure on failure (`40001`): leave `state_->txns` and peer conflict edges untouched. Apply mutations only in `FinalizeCommit` / `FinalizeCommitBatch` after WAL write succeeds.
- **Watermark & Group Commit (`txn_manager.hpp`, `commit_watermark_tracker.hpp`)**:
  - Readers observe `watermark_->VisibleTs()` lock-free (`acquire`); never expose uncommitted `alloc_ts_`.
  - Coalesce only non-barrier DML commits (`!has_overlay && !write_buffer_.Empty()`). DDL overlays and `CommitExternalBatch` MUST run as solo barriers.

## Targeted Tests
`ctest --test-dir build -R "txn|mvcc|lock|ssi|watermark|group_commit|gc|spill_store" -j 4 --output-on-failure`
