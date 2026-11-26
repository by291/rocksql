# RockSQL Milestone 2 (Transactions, MVCC, Indexes & Full DML) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend RockSQL M1 into a transactional, indexed OLTP SQL engine supporting explicit `BEGIN`/`COMMIT`/`ROLLBACK` (`REPEATABLE READ` & `READ COMMITTED`), MVCC conflict detection & background version GC (`VACUUM`), primary/secondary/unique indexes (`CREATE/DROP INDEX` with atomic backfill & covering `IndexScan`), `UPDATE`, `DELETE`, `EXPLAIN`, and PG wire `ReadyForQuery` (`'I'`/`'T'`/`'E'`) verified via concurrent multi-session & live `psql` tests.

**Architecture:** Builds directly on M1's C++20 layered core (`KeyCodec`/`RowCodec` → `TxnManager`/`TxnIterator` → `Catalog` → `Parser`/`Binder`/`Planner` → Push-based Vectorized `Pipeline` → `Database`/`Session`/`PgServer`). Adds MemComparable descending & secondary/unique index keys, half-open `TxnIterator` range scans, a background/on-demand MVCC version garbage collector, transaction-scoped `schema_lock_` for race-free DDL backfill/drop, an index-matching RBO pass with covering-index detection, `IndexScan`/`Update`/`Delete` physical operators, and stateful PG transaction blocks (`I`/`T`/`E`).

**Tech Stack:** C++20, CMake + Ninja, vcpkg manifest mode (`rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `gtest`), POSIX TCP sockets + `std::thread`, local `psql` (PostgreSQL 18).

**Spec:** `docs/superpowers/specs/2026-11-26-rocksql-design.md`

---

## Global Constraints

- Language: portable C++20, compiled cleanly with `-Wall -Wextra -Wpedantic` (0 warnings); no raw exceptions crossing engine module boundaries.
- Dependencies: exclusively existing vcpkg manifest (`rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `gtest`); no new external dependencies required for M2.
- Key/Value binary layouts (Spec §7.2–7.3):
  - Table row key: `[0x01][table_id BE][0x00][encoded_pk_cols...][~commit_ts BE]`.
  - Non-unique index key: `[0x02][table_id BE][index_id BE][encoded_idx_cols...][encoded_pk_cols...][~commit_ts BE]` → value `[0x01]`.
  - Unique index key (PG NULL semantics — multiple NULLs allowed):
    - All indexed cols non-NULL: `[0x02][table_id BE][index_id BE][0x01][encoded_idx_cols...][~commit_ts BE]` → value `[0x01][encoded_pk_bytes]`.
    - Any indexed col NULL: `[0x02][table_id BE][index_id BE][0x00][encoded_idx_cols...][encoded_pk_cols...][~commit_ts BE]` → value `[0x01]`.
  - Nullable key column prefix: `0x00` = non-NULL, `0x01` = NULL (`ASC NULLS LAST`); `DESC` columns bitwise-invert every encoded byte of the column (`DESC NULLS FIRST`).
- Concurrency & Commit semantics (Spec §8.3, §8.6):
  - Concurrent duplicate `INSERT` (PK or non-NULL unique index) returns `23505`; concurrent `UPDATE`/`DELETE` write-write conflict returns `40001`.
  - Transaction-scoped `schema_lock_`: explicit transactions hold shared `schema_lock_` from `BEGIN` until `COMMIT`/`ROLLBACK`; DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`, `VACUUM`) is rejected inside `BEGIN...COMMIT` (`0A000`) and executes auto-committed under exclusive `schema_lock_` (except `VACUUM`, which reads `OldestActiveReadTs()` without blocking active transactions!).
  - Lock hierarchy preserved: `schema_lock_` -> `cache_mu_` -> `seq_mu_`, and `commit_mutex_` -> `registry_->mu`.
- User coding style mandate: clean, readable C++20 code with **logical blank lines** separating conceptual blocks and **rich, thorough explanatory comments**.

## Review Focus

1. **Unique index NULL semantics & `DESC` index ordering:** Two rows `(1, NULL)` and `(2, NULL)` in a `UNIQUE` index must both succeed; two `(3, 'dup')` rows must fail with `23505`; a `DESC` index must scan in descending order with `NULLS FIRST` matching PostgreSQL. (Pinned in Tasks 1, 3, and 6.)
2. **Halloween Problem & PK/indexed-column `UPDATE`:** `UPDATE t SET id = id + 1` on multi-row tables increments every row exactly once without colliding with pre-update keys; updating an indexed column removes the old index key so an `IndexScan` on the old value returns 0 rows and finds the row at the new value. (Pinned in Task 6.)
3. **MVCC GC safety with pinned snapshots & tombstones:** Running `VACUUM` / `MvccGc::RunOnce` while an older `REPEATABLE READ` snapshot is active must keep the version visible to that snapshot; once that snapshot ends, the next GC pass reclaims obsolete versions and dead tombstones completely from `cf_data`. (Pinned in Tasks 2 and 7.)
4. **Concurrent SI vs `READ COMMITTED`, `40001` vs `23505`, and disconnect rollback:** Concurrent `REPEATABLE READ` updates to the same row commit the first and abort the second with `40001`; concurrent duplicate PK/unique inserts abort the second with `23505`; `READ COMMITTED` sees newly committed rows on the next statement; dropping a client connection mid-transaction rolls back uncommitted writes and releases `schema_lock_`. (Pinned in Task 7.)
5. **PG failed-transaction state (`25P02` / `ReadyForQuery('E')`) & DDL-in-txn rejection (`0A000`):** A failed statement inside `BEGIN` puts `Session` into `FAILED_TXN` (`ReadyForQuery('E')`), rejecting subsequent statements with `25P02` until `ROLLBACK` (or `COMMIT`, which rolls back cleanly and returns `"ROLLBACK"`); attempting DDL inside `BEGIN` returns `0A000` without deadlocking `schema_lock_`. (Pinned in Task 7.)

---

## File Map (Milestone 2)

| Module | Files Created / Modified | Responsibility |
|---|---|---|
| `src/common/` | Modify: `status.hpp`, `config.hpp` | Add `25P02`, `25001`, `42704`, `42710` SQLSTATEs; add `gc_interval_ms` to `DbConfig` |
| `src/storage/` | Modify: `key_codec.hpp/.cpp` | `EncodeValueDesc`/`DecodeValueDesc`, secondary & unique index keys/values, index PK extraction |
| `src/txn/` | Modify: `txn.hpp`, `txn_manager.hpp/.cpp`, `txn_iterator.hpp/.cpp`; Create: `mvcc_gc.hpp/.cpp` | `Transaction::ScanRange`, `TxnManager::CommitExternalBatch` (for DDL backfill), `MvccGc` version & tombstone reclamation |
| `src/catalog/` | Modify: `catalog_types.hpp`, `catalog.hpp/.cpp` | `IndexCatalogEntry`, JSON persistence of indexes & `seq:next_index_id`, `CreateIndex` (atomic backfill), `DropIndex`, `DropTable` index range cleanup |
| `src/parser/` | Modify: `ast.hpp`, `parser.cpp` | Parse `BEGIN`/`COMMIT`/`ROLLBACK`, `CREATE [UNIQUE] INDEX`, `DROP INDEX`, `UPDATE`, `DELETE`, `EXPLAIN`, `VACUUM`, `BETWEEN`, `IN` |
| `src/binder/` | Modify: `bound_stmt.hpp`, `binder.cpp` | Bind all M2 statements, validate `UPDATE` targets & `CREATE INDEX` columns, desugar `BETWEEN`/`IN` |
| `src/planner/` | Modify: `logical_plan.hpp`, `physical_plan.hpp`, `planner.hpp/.cpp`; Create: `explain.hpp/.cpp` | `LogicalIndexScan`/`PhysicalIndexScanNode`, `LogicalUpdate`/`Delete`, index-matching & covering-index RBO pass, `Planner::FormatExplain` |
| `src/execution/` | Modify: `operator.hpp`, `pipeline.cpp`, `operators/insert.cpp`; Create: `operators/index_scan.cpp`, `operators/update.cpp`, `operators/delete.cpp` | Secondary/unique index maintenance on `Insert`/`Update`/`Delete`, PK-changing `UPDATE`, point & range `PhysicalIndexScan` (covering & table-fetch) |
| `src/server/` | Modify: `database.hpp/.cpp`, `session.hpp/.cpp`, `pg_server.cpp`, `src/main.cpp` | Background GC worker & `RunVacuum()`, stateful `Session` (`I`/`T`/`E` + txn-scoped `schema_lock_`), dynamic `ReadyForQuery`, `--gc-interval-ms` |
| `tests/` | Create: `unit/index_codec_range_test.cpp`, `unit/mvcc_gc_test.cpp`, `unit/catalog_index_test.cpp`, `unit/m2_parser_binder_test.cpp`, `unit/m2_planner_explain_test.cpp`, `integration/m2_dml_index_test.cpp`, `integration/m2_txn_concurrency_test.cpp`, `integration/psql_m2_e2e_test.cpp` | Unit, concurrency, GC, crash-recovery, and live `psql` M2 E2E suites |

---

### Task 1: M2 SQLSTATEs, Descending/Index `KeyCodec` & `Transaction::ScanRange`

**Files:**
- Modify: `src/common/status.hpp`
- Modify: `src/storage/key_codec.hpp`, `src/storage/key_codec.cpp`
- Modify: `src/txn/txn.hpp`, `src/txn/txn_iterator.hpp`, `src/txn/txn_iterator.cpp`, `src/txn/txn_manager.cpp`
- Modify: `CMakeLists.txt` (register `index_codec_range_test`)
- Test: `tests/unit/index_codec_range_test.cpp`

**Interfaces:**
- Consumes: M1 `KeyCodec`, `RowCodec`, `RocksEngine`, `Transaction`, `TxnIterator`.
- Produces:
  - New `SqlState` values in `src/common/status.hpp`:
    - `IN_FAILED_SQL_TRANSACTION` (`"25P02"`)
    - `ACTIVE_SQL_TRANSACTION` (`"25001"`)
    - `UNDEFINED_OBJECT` (`"42704"`)
    - `DUPLICATE_OBJECT` (`"42710"`)
  - New `KeyCodec` methods in `src/storage/key_codec.hpp`:
    - `static void EncodeValueDesc(const Value& val, std::string* out)` (encodes `EncodeValueAsc` then bitwise-inverts all appended bytes -> `DESC NULLS FIRST`).
    - `static Result<Value> DecodeValueDesc(TypeId type, std::string_view* cursor)` (inverts bytes lazily/in-buffer and delegates to `DecodeValueAsc`).
    - `static std::string EncodeIndexPrefix(uint32_t table_id, uint32_t index_id)` (`[0x02][table_id BE][index_id BE]`).
    - `static std::string EncodeNonUniqueIndexKey(uint32_t table_id, uint32_t index_id, std::span<const Value> idx_vals, std::span<const bool> is_desc, std::span<const Value> pk_vals)`.
    - `static std::string EncodeUniqueIndexKey(uint32_t table_id, uint32_t index_id, std::span<const Value> idx_vals, std::span<const bool> is_desc, std::span<const Value> pk_vals, bool* has_null_out)` (uses `0x01` + `idx_vals` when no NULL; `0x00` + `idx_vals` + `pk_vals` when any indexed value is NULL).
    - `static std::string EncodeIndexValue(bool is_unique_non_null, std::span<const Value> pk_vals)` (`[0x01]` or `[0x01][encoded_pk_vals...]`).
    - `static Result<std::vector<Value>> DecodeTablePkValues(std::string_view logical_key, std::span<const TypeId> pk_types)` (decodes PK columns after 6-byte table prefix).
    - `struct DecodedIndexEntry { std::vector<Value> idx_vals; std::vector<Value> pk_vals; };`
    - `static Result<DecodedIndexEntry> DecodeIndexEntry(std::string_view logical_key, std::string_view encoded_val, bool is_unique, std::span<const TypeId> idx_types, std::span<const bool> is_desc, std::span<const TypeId> pk_types)`.
  - New `Transaction` / `TxnIterator` range scan API:
    - `TxnIterator(const RocksEngine* engine, const std::map<std::string, WriteEntry>& txn_write_set, uint64_t read_ts, std::string_view start_key, std::string_view end_key)` (half-open logical-key range `[start_key, end_key)`, empty `end_key` means unbounded).
    - `std::unique_ptr<TxnIterator> Transaction::ScanRange(std::string_view start_key, std::string_view end_key) const` (`ScanPrefix(prefix)` delegates to `ScanRange(prefix, KeyCodec::PrefixUpperBound(prefix))`!).

- [ ] **Step 1: Write the failing test `tests/unit/index_codec_range_test.cpp` (pinning Review Focus #1)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "common/status.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

TEST(IndexCodecRangeTest, DescEncodingOrdersNullsFirstAndReversesValues) {
  std::vector<Value> vals = {Value::Null(TypeId::INT4), Value::MakeInt4(100),
                             Value::MakeInt4(0), Value::MakeInt4(-50)};
  std::vector<std::string> enc;
  for (const auto& v : vals) {
    std::string s;
    KeyCodec::EncodeValueDesc(v, &s);
    enc.push_back(s);
    std::string_view cur = s;
    auto dec = KeyCodec::DecodeValueDesc(TypeId::INT4, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_EQ(dec.value().IsNull(), v.IsNull());
    if (!v.IsNull()) EXPECT_EQ(dec.value().GetInt4(), v.GetInt4());
  }
  // PG DESC default: NULLS FIRST, then 100 < 0 < -50 in key byte order
  for (size_t i = 0; i + 1 < enc.size(); ++i) EXPECT_LT(enc[i], enc[i + 1]);
}

TEST(IndexCodecRangeTest, UniqueIndexNullsAreDistinctAndRoundTripPk) {
  bool has_null1 = false, has_null2 = false, has_null3 = false;
  std::vector<bool> desc = {false};
  std::vector<TypeId> idx_t = {TypeId::TEXT};
  std::vector<TypeId> pk_t = {TypeId::INT4};

  auto k_null1 = KeyCodec::EncodeUniqueIndexKey(
      1, 10, std::vector<Value>{Value::Null(TypeId::TEXT)}, desc,
      std::vector<Value>{Value::MakeInt4(1)}, &has_null1);
  auto k_null2 = KeyCodec::EncodeUniqueIndexKey(
      1, 10, std::vector<Value>{Value::Null(TypeId::TEXT)}, desc,
      std::vector<Value>{Value::MakeInt4(2)}, &has_null2);
  auto k_dup1 = KeyCodec::EncodeUniqueIndexKey(
      1, 10, std::vector<Value>{Value::MakeText("a")}, desc,
      std::vector<Value>{Value::MakeInt4(3)}, &has_null3);
  auto k_dup2 = KeyCodec::EncodeUniqueIndexKey(
      1, 10, std::vector<Value>{Value::MakeText("a")}, desc,
      std::vector<Value>{Value::MakeInt4(4)}, &has_null3);

  EXPECT_TRUE(has_null1);
  EXPECT_TRUE(has_null2);
  EXPECT_FALSE(has_null3);
  EXPECT_NE(k_null1, k_null2);  // PG: multiple NULLs distinct
  EXPECT_EQ(k_dup1, k_dup2);    // non-NULL duplicates collide on identical key

  auto val_non_null = KeyCodec::EncodeIndexValue(true, std::vector<Value>{Value::MakeInt4(3)});
  auto dec = KeyCodec::DecodeIndexEntry(k_dup1, val_non_null, true, idx_t, desc, pk_t);
  ASSERT_TRUE(dec.ok());
  EXPECT_EQ(dec.value().idx_vals[0].GetText(), "a");
  EXPECT_EQ(dec.value().pk_vals[0].GetInt4(), 3);
}

TEST(IndexCodecRangeTest, ScanRangeRespectsHalfOpenBoundsAndWriteSet) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_scan_range_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  auto t1 = mgr.Begin();
  for (int i = 1; i <= 5; ++i) {
    auto k = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(i)});
    t1->BufferPut(k, RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(i)}),
                  WriteIntent::INSERT);
  }
  t1->CommitStatement();
  ASSERT_TRUE(mgr.Commit(t1.get()).ok());

  auto t2 = mgr.Begin();
  // Buffer key 3 deleted and key 2 modified in txn_write_set_
  auto k2 = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(2)});
  auto k3 = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(3)});
  auto k5 = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(5)});
  t2->BufferDelete(k3);
  t2->CommitStatement();

  // Half-open [k2, k5) should return k2 and k4 only (k3 deleted, k5 excluded)
  auto it = t2->ScanRange(k2, k5);
  std::vector<int32_t> seen;
  while (it->Valid()) {
    auto pk = KeyCodec::DecodeTablePkValues(it->LogicalKey(), std::vector<TypeId>{TypeId::INT4});
    ASSERT_TRUE(pk.ok());
    seen.push_back(pk.value()[0].GetInt4());
    it->Next();
  }
  ASSERT_TRUE(it->status().ok());
  EXPECT_EQ(seen, (std::vector<int32_t>{2, 4}));
  mgr.Abort(t2.get());
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target index_codec_range_test`
Expected: FAIL (missing new `KeyCodec` / `ScanRange` symbols).

- [ ] **Step 3: Implement SQLSTATE additions, `KeyCodec` DESC/index codecs, and `TxnIterator` `ScanRange`**

Update `status.hpp` with the 4 new SQLSTATEs. Implement `EncodeValueDesc`/`DecodeValueDesc` (for `DecodeValueDesc` on `TEXT`, read inverted 9-byte chunks until marker `!= 0x00`—inverted `0xFF`—so arbitrary-length strings decode cleanly without knowing length up front!), secondary/unique index key & value codecs, and generalize `TxnIterator` from `prefix_` to `[start_key_, end_key_)` (seeking `db_iter_` to `start_key_` and `mem_it_` to `write_set_.lower_bound(start_key_)`, stopping when `logical_key >= end_key_` when `!end_key_.empty()`, and setting `RocksDB` `iterate_upper_bound` safely to `end_key_` while keeping `db_iter_` skipping any proper-prefix key `< start_key_` whose `~commit_ts` bytes sorted `>= start_key_`). Have `ScanPrefix(prefix)` delegate to `ScanRange(prefix, KeyCodec::PrefixUpperBound(prefix))`.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default --target index_codec_range_test && ctest --preset default -E psql_e2e_test --output-on-failure`
Expected: PASS (10/10 non-loopback suites pass, 0 compiler warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/status.hpp src/storage/key_codec.* src/txn/txn.hpp src/txn/txn_iterator.* src/txn/txn_manager.cpp tests/unit/index_codec_range_test.cpp
git commit -m "feat(storage,txn): add DESC/index key codecs, M2 SQLSTATEs, and Transaction::ScanRange"
```

---

### Task 2: MVCC Garbage Collector (`MvccGc`) & Background GC Worker

**Files:**
- Create: `src/txn/mvcc_gc.hpp`, `src/txn/mvcc_gc.cpp`
- Modify: `src/common/config.hpp` (add `uint64_t gc_interval_ms = 30000;`)
- Modify: `src/server/database.hpp`, `src/server/database.cpp` (background GC thread + `Result<GcStats> RunVacuum()`)
- Modify: `CMakeLists.txt` (add `mvcc_gc.cpp` & `mvcc_gc_test`)
- Test: `tests/unit/mvcc_gc_test.cpp`

**Interfaces:**
- Consumes: `RocksEngine`, `KeyCodec`, `RowCodec`, `TxnManager::OldestActiveReadTs()`, `DbConfig`.
- Produces:
  - `struct GcStats { uint64_t keys_scanned = 0; uint64_t versions_deleted = 0; uint64_t tombstones_deleted = 0; uint64_t safe_gc_ts = 0; };`
  - `class MvccGc`:
    - `static Result<GcStats> RunOnce(RocksEngine* engine, uint64_t safe_gc_ts, bool sync_wal = false)` (scans `cf_data` grouped by logical key; retains all versions `> safe_gc_ts`; among versions `<= safe_gc_ts`, retains the single newest version if it is live, OR deletes it too if it is a tombstone, and deletes all strictly older versions; batches deletes every e.g. 1024 keys via `RocksEngine::WriteBatch`).
  - `Database`:
    - Starts optional background GC thread when `config.gc_interval_ms > 0` (woken cleanly via `std::condition_variable` in `~Database()` before destroying `catalog_`/`txn_manager_`/`engine_`).
    - `Result<GcStats> RunVacuum()` (serializes with background GC via `gc_mu_`, computes `safe_gc_ts = txn_manager_->OldestActiveReadTs()`, runs `MvccGc::RunOnce`).

- [ ] **Step 1: Write the failing test `tests/unit/mvcc_gc_test.cpp` (pinning Review Focus #3)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "server/database.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/mvcc_gc.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

static size_t CountRawVersions(RocksEngine* eng, std::string_view logical_key) {
  size_t count = 0;
  auto it = eng->NewDataIterator();
  for (it->Seek(logical_key); it->Valid(); it->Next()) {
    std::string_view lk;
    uint64_t ts = 0;
    if (!KeyCodec::DecodeMvccKey({it->key().data(), it->key().size()}, &lk, &ts) || lk != logical_key) break;
    ++count;
  }
  return count;
}

TEST(MvccGcTest, PreservesPinnedSnapshotAndReclaimsObsoleteVersionsAndTombstones) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_mvcc_gc_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;  // deterministic manual GC
  auto db = Database::Open(cfg).value();
  auto* mgr = db->txn_manager();
  auto* eng = db->engine();

  auto k = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(1)});
  auto v1 = RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(10)});
  auto v2 = RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(20)});

  // Commit v1, pin an old snapshot, commit v2, then delete (tombstone)
  { auto t = mgr->Begin(); t->BufferPut(k, v1, WriteIntent::INSERT); t->CommitStatement(); ASSERT_TRUE(mgr->Commit(t.get()).ok()); }
  auto pinned = mgr->Begin();
  { auto t = mgr->Begin(); t->BufferPut(k, v2, WriteIntent::UPDATE_OR_DELETE); t->CommitStatement(); ASSERT_TRUE(mgr->Commit(t.get()).ok()); }
  { auto t = mgr->Begin(); t->BufferDelete(k); t->CommitStatement(); ASSERT_TRUE(mgr->Commit(t.get()).ok()); }
  EXPECT_EQ(CountRawVersions(eng, k), 3u);

  // GC while `pinned` is active: safe_gc_ts == pinned->read_ts(), so v1, v2, tombstone must all survive
  auto s1 = db->RunVacuum();
  ASSERT_TRUE(s1.ok());
  EXPECT_EQ(s1.value().versions_deleted, 0u);
  EXPECT_EQ(pinned->Get(k).value().value(), v1);
  mgr->Abort(pinned.get());

  // Once `pinned` finishes, GC sees newest <= safe_gc_ts is Tombstone -> reclaims all 3 versions!
  auto s2 = db->RunVacuum();
  ASSERT_TRUE(s2.ok());
  EXPECT_EQ(s2.value().versions_deleted, 3u);
  EXPECT_EQ(s2.value().tombstones_deleted, 1u);
  EXPECT_EQ(CountRawVersions(eng, k), 0u);

  db.reset();
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target mvcc_gc_test`
Expected: FAIL (missing `txn/mvcc_gc.hpp` and `Database::RunVacuum`).

- [ ] **Step 3: Implement `MvccGc`, `DbConfig::gc_interval_ms`, and `Database` background GC + `RunVacuum()`**

Carefully verify the GC per-key state machine: for each distinct `logical_key`, versions arrive newest-first (`commit_ts` descending). Track `bool saw_visible_at_safe_ts = false`:
- While `commit_ts > safe_gc_ts`: keep (newer than oldest snapshot).
- First version with `commit_ts <= safe_gc_ts`: set `saw_visible_at_safe_ts = true`. If `RowCodec::IsTombstone(val)`, delete THIS version too (`++tombstones_deleted; ++versions_deleted`); otherwise keep it (it is the baseline version visible at `safe_gc_ts`).
- Any subsequent version of the same `logical_key` (strictly older): always delete (`++versions_deleted`)!
In `Database`, declare the GC worker thread & mutex/cv AFTER `catalog_` (so `~Database()` stops and joins the GC thread BEFORE destroying `catalog_`, `txn_manager_`, and `engine_`!).

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default --target mvcc_gc_test && ctest --preset default -E psql_e2e_test --output-on-failure`
Expected: PASS (11/11 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/config.hpp src/txn/mvcc_gc.* src/server/database.* tests/unit/mvcc_gc_test.cpp
git commit -m "feat(txn): implement MVCC version garbage collector and Database background GC/VACUUM"
```

---

### Task 3: Catalog Index Metadata, `CREATE [UNIQUE] INDEX` Backfill & `DROP INDEX`

**Files:**
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp` (add `CommitExternalBatch` helper for atomic DDL backfill + `global_ts_` advance)
- Modify: `CMakeLists.txt` (register `catalog_index_test`)
- Test: `tests/unit/catalog_index_test.cpp`

**Interfaces:**
- Consumes: `KeyCodec` index encoding (Task 1), `RowCodec`, `TxnManager`, `Catalog`.
- Produces:
  - In `src/catalog/catalog_types.hpp`:
    - `struct IndexColumnDef { uint32_t col_idx = 0; bool is_desc = false; };`
    - `struct IndexCatalogEntry { uint32_t index_id = 0; uint32_t table_id = 0; std::string schema_name; std::string index_name; bool is_unique = false; std::vector<IndexColumnDef> key_columns; };`
    - Add `std::vector<IndexCatalogEntry> indexes;` to `TableCatalogEntry`.
    - `struct CreateIndexRequest { std::string schema_name = "public"; std::string index_name; std::string table_name; bool is_unique = false; bool if_not_exists = false; std::vector<IndexColumnDef> key_columns; };`
  - In `src/txn/txn_manager.hpp`:
    - `Status CommitExternalBatch(const std::function<Status(uint64_t commit_ts, rocksdb::WriteBatch* batch)>& populate)` (acquires `commit_mutex_`, allocates `commit_ts = global_ts_ + 1`, invokes `populate(commit_ts, &batch)`, appends `meta:last_commit_ts`, executes `WriteBatch`, and publishes `global_ts_`).
  - In `src/catalog/catalog.hpp`:
    - `Result<IndexCatalogEntry> CreateIndex(const CreateIndexRequest& req, TxnManager* txn_mgr)` (validates table exists `42P01`, index name unique in schema `42710` unless `if_not_exists`, column indices valid; backfills all live committed rows from `cf_data` at `txn_mgr->CurrentTimestamp()`, checks unique constraint `23505` over existing rows honoring PG NULL distinction, and commits all index KV entries + updated table JSON + `seq:next_index_id` atomically via `txn_mgr->CommitExternalBatch`!).
    - `Status DropIndex(std::string_view schema, std::string_view index_name, bool if_exists)` (`42704` if missing and `!if_exists`; atomically updates table JSON and `DeleteRange`s `[EncodeIndexPrefix(table_id, index_id), PrefixUpperBound(...))`).
    - Updated `Catalog::DropTable`: also `DeleteRange`s every secondary index prefix on the table and removes those index names from `indexes_by_name_`.

- [ ] **Step 1: Write the failing test `tests/unit/catalog_index_test.cpp` (pinning Review Focus #1 for backfill uniqueness)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "catalog/catalog.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

TEST(CatalogIndexTest, CreateIndexBackfillsPersistsEnforcesUniqueAndDropsCleanly) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_cat_idx_test";
  std::filesystem::remove_all(tmp);

  uint32_t table_id = 0, idx_id = 0;
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest treq;
    treq.table_name = "users";
    treq.columns = {{0, "id", {TypeId::INT4}, false}, {1, "email", {TypeId::TEXT}, true}};
    treq.pk_column_names = {"id"};
    auto tbl = cat->CreateTable(treq).value();
    table_id = tbl->table_id;

    // Insert 3 rows: two NULL emails (allowed in UNIQUE index!) and one non-NULL
    auto txn = mgr.Begin();
    auto put_row = [&](int32_t id, Value email) {
      auto pk = KeyCodec::EncodeTableLogicalKey(table_id, std::vector<Value>{Value::MakeInt4(id)});
      auto val = RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(id), email});
      txn->BufferPut(pk, val, WriteIntent::INSERT);
    };
    put_row(1, Value::Null(TypeId::TEXT));
    put_row(2, Value::Null(TypeId::TEXT));
    put_row(3, Value::MakeText("alice@x.com"));
    txn->CommitStatement();
    ASSERT_TRUE(mgr.Commit(txn.get()).ok());

    CreateIndexRequest ireq;
    ireq.index_name = "idx_users_email";
    ireq.table_name = "users";
    ireq.is_unique = true;
    ireq.key_columns = {{1, false}};
    auto idx = cat->CreateIndex(ireq, &mgr);
    ASSERT_TRUE(idx.ok()) << idx.status().message();
    idx_id = idx.value().index_id;

    // Verify backfilled index has 3 live entries visible to a new snapshot
    auto reader = mgr.Begin();
    auto it = reader->ScanPrefix(KeyCodec::EncodeIndexPrefix(table_id, idx_id));
    int count = 0;
    for (; it->Valid(); it->Next()) ++count;
    EXPECT_EQ(count, 3);
    mgr.Abort(reader.get());
  }

  // Reload catalog from disk: index survives, and DropIndex removes metadata + cf_data entries
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    auto cat = Catalog::Load(eng.get(), true).value();
    auto tbl = cat->GetTable("public", "users").value();
    ASSERT_EQ(tbl->indexes.size(), 1u);
    EXPECT_EQ(tbl->indexes[0].index_name, "idx_users_email");

    ASSERT_TRUE(cat->DropIndex("public", "idx_users_email", false).ok());
    EXPECT_TRUE(cat->GetTable("public", "users").value()->indexes.empty());
    auto reader = mgr.Begin();
    auto it = reader->ScanPrefix(KeyCodec::EncodeIndexPrefix(table_id, idx_id));
    EXPECT_FALSE(it->Valid());
    mgr.Abort(reader.get());
  }
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target catalog_index_test`
Expected: FAIL (missing `IndexCatalogEntry` / `CreateIndex` / `DropIndex`).

- [ ] **Step 3: Implement `CommitExternalBatch`, `CreateIndex` backfill, `DropIndex`, and JSON serialization**

Update `Catalog` JSON serialization (keeping backward compatibility with M1 table JSON where `"indexes"` may be absent -> defaults to empty vector!), persist `"seq:next_index_id"` in `cf_meta`, maintain `indexes_by_name_` (`(schema, index_name) -> {table_id, index_id}`) under `cache_mu_`, detect duplicate non-NULL keys during unique backfill via `std::unordered_set<std::string>` returning `23505`, and ensure `DropTable` deletes all secondary index ranges too.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default --target catalog_index_test && ctest --preset default -E psql_e2e_test --output-on-failure`
Expected: PASS (12/12 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/catalog/catalog_types.hpp src/catalog/catalog.* src/txn/txn_manager.* tests/unit/catalog_index_test.cpp
git commit -m "feat(catalog): add persistent secondary/unique indexes with atomic backfill and DROP INDEX"
```

---

### Task 4: M2 SQL Parser & Binder (`BEGIN/COMMIT/ROLLBACK`, `INDEX`, `UPDATE`, `DELETE`, `EXPLAIN`, `VACUUM`, `BETWEEN`/`IN`)

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parser.cpp`
- Modify: `src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`
- Modify: `CMakeLists.txt` (register `m2_parser_binder_test`)
- Test: `tests/unit/m2_parser_binder_test.cpp`

**Interfaces:**
- Consumes: `Catalog` (Task 3), `IsolationLevel` (`txn/txn.hpp`), M1 `Parser` & `Binder`.
- Produces:
  - New `ast::StmtKind` values & AST nodes:
    - `BEGIN` (`BeginStmt { IsolationLevel isolation_level = IsolationLevel::REPEATABLE_READ; }`)
    - `COMMIT` (`CommitStmt`)
    - `ROLLBACK` (`RollbackStmt`)
    - `CREATE_INDEX` (`CreateIndexStmt { std::string schema_name; std::string index_name; std::string table_name; bool is_unique; bool if_not_exists; std::vector<IndexColumnSpec { std::string col_name; bool is_desc; }> columns; }`)
    - `DROP_INDEX` (`DropIndexStmt { std::string schema_name; std::string index_name; bool if_exists; }`)
    - `UPDATE` (`UpdateStmt { TableRef target; std::vector<UpdateAssignment { std::string col_name; std::unique_ptr<Expr> value; }> assignments; std::unique_ptr<Expr> where_clause; }`)
    - `DELETE` (`DeleteStmt { TableRef target; std::unique_ptr<Expr> where_clause; }`)
    - `EXPLAIN` (`ExplainStmt { std::unique_ptr<Statement> inner; }`)
    - `VACUUM` (`VacuumStmt`)
  - `Parser` also translates PG `A_Expr` `AEXPR_BETWEEN` / `AEXPR_NOT_BETWEEN` (into `BoolOpExpr(AND/OR, ...)`) and `AEXPR_IN` (`x IN (a, b, ...)` / `NOT IN` into `BoolOpExpr(OR/AND, ...)` of `EQ`/`NEQ`) so downstream Binder/Planner/IndexSelector/ExpressionExecutor handle them uniformly!
  - New `BoundStmtKind` values & structs (`BoundBegin`, `BoundCommit`, `BoundRollback`, `BoundCreateIndex`, `BoundDropIndex`, `BoundUpdate`, `BoundDelete`, `BoundExplain`, `BoundVacuum`).

- [ ] **Step 1: Write the failing test `tests/unit/m2_parser_binder_test.cpp`**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "parser/parser.hpp"
#include "storage/rocks_engine.hpp"

using namespace rocksql;

TEST(M2ParserBinderTest, ParsesAndBindsM2StatementsAndDesugarsBetweenIn) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m2_pb_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  CreateTableRequest treq;
  treq.table_name = "t";
  treq.columns = {{0, "id", {TypeId::INT4}, false}, {1, "score", {TypeId::FLOAT8}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(cat->CreateTable(treq).ok());

  auto stmts = Parser::Parse(
      "BEGIN ISOLATION LEVEL READ COMMITTED;"
      "CREATE UNIQUE INDEX idx_s ON t (score DESC);"
      "DROP INDEX IF EXISTS idx_s;"
      "UPDATE t SET score = id + 1 WHERE id BETWEEN 1 AND 5;"
      "DELETE FROM t WHERE id IN (1, 2);"
      "EXPLAIN SELECT id FROM t WHERE id = 1;"
      "VACUUM;"
      "COMMIT;"
      "ROLLBACK;");
  ASSERT_TRUE(stmts.ok()) << stmts.status().message();
  ASSERT_EQ(stmts.value().size(), 9u);

  auto b_begin = Binder::Bind(*stmts.value()[0], *cat);
  ASSERT_TRUE(b_begin.ok());
  EXPECT_EQ(static_cast<BoundBegin*>(b_begin.value().get())->isolation_level,
            IsolationLevel::READ_COMMITTED);

  auto b_idx = Binder::Bind(*stmts.value()[1], *cat);
  ASSERT_TRUE(b_idx.ok());
  auto* ci = static_cast<BoundCreateIndex*>(b_idx.value().get());
  EXPECT_TRUE(ci->request.is_unique);
  EXPECT_EQ(ci->request.key_columns[0].col_idx, 1u);
  EXPECT_TRUE(ci->request.key_columns[0].is_desc);

  auto b_upd = Binder::Bind(*stmts.value()[3], *cat);
  ASSERT_TRUE(b_upd.ok()) << b_upd.status().message();
  auto b_del = Binder::Bind(*stmts.value()[4], *cat);
  ASSERT_TRUE(b_del.ok()) << b_del.status().message();
  auto b_exp = Binder::Bind(*stmts.value()[5], *cat);
  ASSERT_TRUE(b_exp.ok()) << b_exp.status().message();

  // Duplicate target column in UPDATE SET rejected
  auto bad_upd = Parser::Parse("UPDATE t SET score = 1, score = 2").value();
  EXPECT_FALSE(Binder::Bind(*bad_upd[0], *cat).ok());
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m2_parser_binder_test`
Expected: FAIL (missing M2 AST / bound statement types).

- [ ] **Step 3: Implement M2 Parser & Binder extensions**

In `parser.cpp`: handle `TransactionStmt` (`TRANS_STMT_BEGIN`/`START`, `TRANS_STMT_COMMIT`, `TRANS_STMT_ROLLBACK`, parsing `DefElem` `"transaction_isolation"` for `"repeatable read"` / `"read committed"`, rejecting `"serializable"` / `"read uncommitted"` with `0A000`), `IndexStmt` (rejecting expression indexes / `WHERE` partial indexes / `CONCURRENTLY` with `0A000`), `DropStmt` for `OBJECT_INDEX`, `UpdateStmt` (rejecting `FROM` / `RETURNING` with `0A000`), `DeleteStmt` (rejecting `USING` / `RETURNING` with `0A000`), `ExplainStmt` (rejecting `ANALYZE` option in M2 with `0A000` — reserved for M3), `VacuumStmt` (allowing bare `VACUUM`, rejecting `ANALYZE` / table-specific options if unsupported), and `AEXPR_BETWEEN` / `AEXPR_IN` desugaring. In `binder.cpp`: bind all new statements, coerce `UPDATE` RHS to column type, reject updating hidden `_rowid` (`42703`) and duplicate `SET` target columns (`42601`), validate `CREATE INDEX` column names & reject duplicate columns in one index.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default --target m2_parser_binder_test && ctest --preset default -E psql_e2e_test --output-on-failure`
Expected: PASS (13/13 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/parser/ast.hpp src/parser/parser.cpp src/binder/bound_stmt.hpp src/binder/binder.cpp tests/unit/m2_parser_binder_test.cpp
git commit -m "feat(frontend): parse and bind M2 transactions, indexes, UPDATE, DELETE, EXPLAIN, VACUUM"
```

---

### Task 5: Planner Index Selection, Covering Index Detection, `UPDATE`/`DELETE` Plans & `EXPLAIN` Formatter

**Files:**
- Modify: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/planner.hpp`, `src/planner/planner.cpp`
- Create: `src/planner/explain.hpp`, `src/planner/explain.cpp`
- Modify: `CMakeLists.txt` (add `explain.cpp` & `m2_planner_explain_test`)
- Test: `tests/unit/m2_planner_explain_test.cpp`

**Interfaces:**
- Consumes: `BoundUpdate`, `BoundDelete`, `BoundSelect`, `TableCatalogEntry::indexes`, `KeyCodec`.
- Produces:
  - `struct IndexKeyBound { Value value; bool inclusive = true; };`
  - `struct IndexScanSpec`:
    - `std::optional<IndexCatalogEntry> index;` (`std::nullopt` = Primary Key scan)
    - `std::vector<Value> eq_prefix_values;` (leading equality-matched key columns)
    - `std::optional<IndexKeyBound> range_low;` (optional lower bound on next key column)
    - `std::optional<IndexKeyBound> range_high;` (optional upper bound on next key column)
    - `bool is_point_lookup = false;` (true iff all PK or unique non-NULL index key columns are equality-matched!)
    - `bool is_covering = false;` (true iff all `projected_col_indices` are contained in `(index.key_columns ∪ table.pk_col_indices)`)
  - New `LogicalPlanKind` / `PhysicalPlanKind`: `INDEX_SCAN`, `UPDATE`, `DELETE`.
    - `LogicalIndexScan` / `PhysicalIndexScanNode` (`table`, `IndexScanSpec spec`, `projected_col_indices`).
    - `LogicalUpdate` / `PhysicalUpdateNode` (`table`, `std::vector<BoundUpdateAssignment>` — child scan always projects **all** table columns `[0..columns.size()-1]` including `_rowid` so old PK & secondary index keys are available!).
    - `LogicalDelete` / `PhysicalDeleteNode` (`table` — child scan projects all table columns!).
  - `Planner::OptimizeLogicalPlan`:
    1. Constant folding (existing).
    2. **Index Selection RBO pass**: inspects `LogicalFilter(LogicalGet)` (also underneath `LogicalProjection`, `LogicalUpdate`, `LogicalDelete`!). Splits `AND` conjuncts, extracts `col op constant` (and flipped `constant op col`), evaluates candidate access paths (PK and each secondary index) on leading key columns, picks best candidate (full PK point lookup > full unique index point lookup > longest matched prefix > covering index > PK tiebreak), replaces `LogicalGet` with `LogicalIndexScan`, and retains only unconsumed predicates in `LogicalFilter` (or removes `LogicalFilter` if all conjuncts were fully satisfied by exact bounds!).
    3. Column pruning (preserves all columns below `LogicalUpdate`/`LogicalDelete`, prunes `LogicalGet` and `LogicalIndexScan` below `LogicalProjection`, then re-evaluates `spec.is_covering` after pruning!).
  - `Planner::FormatExplain(const PhysicalPlanNode& plan) -> std::string` (clean indented multi-line tree showing `SeqScan`, `IndexScan` with PK/index name + `point`/`range` + `covering=true/false`, `Filter`, `Projection`, `Values`, `Insert`, `Update`, `Delete`).

- [ ] **Step 1: Write the failing test `tests/unit/m2_planner_explain_test.cpp`**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/planner.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

TEST(M2PlannerExplainTest, SelectsPkPointLookupSecondaryCoveringIndexAndFormatsExplain) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m2_plan_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  CreateTableRequest treq;
  treq.table_name = "users";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "age", {TypeId::INT4}, true},
                  {2, "bio", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(cat->CreateTable(treq).ok());

  CreateIndexRequest ireq;
  ireq.index_name = "idx_age";
  ireq.table_name = "users";
  ireq.key_columns = {{1, false}};
  ASSERT_TRUE(cat->CreateIndex(ireq, &mgr).ok());

  auto plan_sql = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], *cat).value();
    auto logical = Planner::OptimizeLogicalPlan(Planner::CreateLogicalPlan(*bound).value());
    return Planner::CreatePhysicalPlan(*logical).value();
  };

  // 1. PK point lookup removes redundant Filter
  auto p1 = plan_sql("SELECT bio FROM users WHERE id = 42");
  std::string e1 = Planner::FormatExplain(*p1);
  EXPECT_NE(e1.find("IndexScan"), std::string::npos);
  EXPECT_NE(e1.find("PRIMARY"), std::string::npos);
  EXPECT_NE(e1.find("point"), std::string::npos);

  // 2. Secondary covering index scan (projecting only `id` and `age` -> no table lookup!)
  auto p2 = plan_sql("SELECT id, age FROM users WHERE age >= 20 AND age < 30");
  std::string e2 = Planner::FormatExplain(*p2);
  EXPECT_NE(e2.find("idx_age"), std::string::npos);
  EXPECT_NE(e2.find("covering=true"), std::string::npos);

  // 3. Unindexed column falls back to SeqScan
  auto p3 = plan_sql("SELECT id FROM users WHERE bio = 'hi'");
  EXPECT_NE(Planner::FormatExplain(*p3).find("SeqScan"), std::string::npos);
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m2_planner_explain_test`
Expected: FAIL (missing `IndexScanSpec`, `explain.hpp`).

- [ ] **Step 3: Implement Index Selection RBO, `UPDATE`/`DELETE` planning, and `Planner::FormatExplain`**

Pay special attention to:
- **Index range soundness**: only consume a predicate into `IndexScanSpec` when the column is compared against a non-NULL constant of the exact same type (`BoundConstantExpr` with `!IsNull()`, since `col = NULL` or `col < NULL` is always UNKNOWN/empty, never matching via key range!), and when the bound matches the index column's direction (`is_desc`: for a `DESC` column, SQL `col >= 10` corresponds to the **upper** byte bound and `col <= 20` corresponds to the **lower** byte bound — keep `range_low`/`range_high` in SQL value space and let `PhysicalIndexScan` translate `DESC` bounds cleanly into bytewise `[start_key, end_key)`!).
- Never drop residual predicates for `col = NULL` or unmatched columns; for `!=` or non-leading columns, keep them in `LogicalFilter`.
- Also make sure `UPDATE`/`DELETE` can benefit from `IndexScan` (e.g., `UPDATE users SET age = 21 WHERE id = 42` uses PK `IndexScan`!) while preserving all columns in `projected_col_indices` so `PhysicalUpdate`/`PhysicalDelete` have all old column values!

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default --target m2_planner_explain_test && ctest --preset default -E psql_e2e_test --output-on-failure`
Expected: PASS (14/14 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/planner/logical_plan.hpp src/planner/physical_plan.hpp src/planner/planner.* src/planner/explain.* tests/unit/m2_planner_explain_test.cpp
git commit -m "feat(planner): add index selection, covering index detection, UPDATE/DELETE plans, and EXPLAIN"
```

---

### Task 6: `PhysicalIndexScan`, `PhysicalUpdate`, `PhysicalDelete` & Index-Aware `PhysicalInsert`

**Files:**
- Modify: `src/execution/operator.hpp`, `src/execution/pipeline.cpp`, `src/execution/operators/insert.cpp`
- Create: `src/execution/operators/index_scan.cpp`, `src/execution/operators/update.cpp`, `src/execution/operators/delete.cpp`
- Modify: `CMakeLists.txt` (add new operator `.cpp` files & `m2_dml_index_test`)
- Test: `tests/integration/m2_dml_index_test.cpp`

**Interfaces:**
- Consumes: `KeyCodec` index codecs & `Transaction::ScanRange` (Task 1), `TableCatalogEntry::indexes` (Task 3), `PhysicalIndexScanNode` / `PhysicalUpdateNode` / `PhysicalDeleteNode` (Task 5), `ExpressionExecutor`.
- Produces:
  - `PhysicalIndexScan final : public PhysicalSource`:
    - Translates `IndexScanSpec` (including `ASC` and `DESC` range bounds and inclusive/exclusive endpoints!) into either exact point `txn->Get(...)` or half-open `txn->ScanRange(start_key, end_key)` with precise endpoint filtering.
    - For PK scan: decodes projected columns from row value.
    - For secondary index with `is_covering == true`: decodes indexed + PK columns straight from `(index_key, index_val)` via `KeyCodec::DecodeIndexEntry` without calling `txn->Get(pk_key)`!
    - For non-covering secondary index: decodes PK via `KeyCodec::DecodeIndexEntry`, looks up table row via `txn->Get(pk_key)`, decodes projected columns.
  - Updated `PhysicalInsert`: after buffering PK row, encodes & buffers all secondary/unique index entries (checking `23505` on non-NULL unique index keys against both `stmt_write_set_` and `txn->Get()`!).
  - `PhysicalUpdate final : public PhysicalSink`:
    - Evaluates `SET` expressions on each incoming full-row `DataChunk`, checks `NOT NULL` (`23502`), computes old & new PK keys.
    - If PK unchanged: buffers new row at PK (`WriteIntent::UPDATE_OR_DELETE`); for each secondary index whose key/value changed, buffers `BufferDelete(old_idx_key)` + `BufferPut(new_idx_key, new_idx_val, WriteIntent::INSERT /*if unique non-null else UPDATE_OR_DELETE*/)`, checking `23505` on unique non-NULL keys (ignoring self-collision if same key was deleted in the same statement/row!).
    - If PK changed (Halloween-safe because `TxnIterator` reads pre-statement snapshot!): buffers `BufferDelete(old_pk_key)` + checks duplicate new PK (`23505` unless `old_pk_key` is being vacated in the same statement — wait: handle multi-row PK shift like `UPDATE t SET id = id + 1` cleanly! Notice: if rows 1, 2, 3 shift to 2, 3, 4 in one statement, checking `txn->Get(new_pk)` against pre-statement snapshot would falsely see old row `2` before row `2` is shifted to `3`! **Key invariant:** Buffer/validate PK & unique collisions across the whole `UPDATE` statement in `Finalize()` (or materialize updated rows in `PhysicalUpdate` before applying deletes then inserts), so `UPDATE t SET id = id + 1` on `{1, 2, 3}` deletes `{1, 2, 3}` and inserts `{2, 3, 4}` with zero false `23505`, while `UPDATE t SET id = 2` on `{1, 2}` properly detects duplicate `2` and returns `23505`!).
    - Exposes `uint64_t rows_updated() const noexcept`.
  - `PhysicalDelete final : public PhysicalSink`:
    - Encodes old PK key & every secondary/unique index key from incoming full rows and calls `txn->BufferDelete(...)` for each.
    - Exposes `uint64_t rows_deleted() const noexcept`.
  - `PipelineBuilder::Build`: extended to construct `PhysicalIndexScan`, `PhysicalUpdate`, and `PhysicalDelete`.

- [ ] **Step 1: Write the failing test `tests/integration/m2_dml_index_test.cpp` (pinning Review Focus #1 and #2)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "execution/pipeline.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

// Runs SQL directly through Parser -> Binder -> Planner -> Pipeline under TxnManager
TEST(M2DmlIndexTest, IndexMaintenanceDescScanCoveringScanAndHalloweenUpdate) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m2_dml_idx_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  // Create table with PK + DESC secondary index + UNIQUE nullable index
  CreateTableRequest treq;
  treq.table_name = "items";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "score", {TypeId::INT4}, true},
                  {2, "code", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(cat->CreateTable(treq).ok());
  ASSERT_TRUE(cat->CreateIndex({"public", "idx_score_desc", "items", false, false, {{1, true}}}, &mgr).ok());
  ASSERT_TRUE(cat->CreateIndex({"public", "idx_code_uniq", "items", true, false, {{2, false}}}, &mgr).ok());

  auto run_dml = [&](const char* sql) -> Status {
    auto stmts = Parser::Parse(sql); if (!stmts.ok()) return stmts.status();
    auto bound = Binder::Bind(*stmts.value()[0], *cat); if (!bound.ok()) return bound.status();
    auto log = Planner::OptimizeLogicalPlan(Planner::CreateLogicalPlan(*bound.value()).value());
    auto phys = Planner::CreatePhysicalPlan(*log); if (!phys.ok()) return phys.status();
    auto txn = mgr.Begin();
    auto pipe = PipelineBuilder::Build(*phys.value(), txn.get(), cat.get());
    if (!pipe.ok()) { mgr.Abort(txn.get()); return pipe.status(); }
    auto st = pipe.value()->Execute();
    if (!st.ok()) { txn->RollbackStatement(); mgr.Abort(txn.get()); return st; }
    txn->CommitStatement();
    return mgr.Commit(txn.get());
  };

  auto run_select = [&](const char* sql) -> std::vector<std::vector<Value>> {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], *cat).value();
    auto log = Planner::OptimizeLogicalPlan(Planner::CreateLogicalPlan(*bound).value());
    auto phys = Planner::CreatePhysicalPlan(*log).value();
    auto txn = mgr.Begin();
    auto pipe = PipelineBuilder::Build(*phys, txn.get(), cat.get()).value();
    EXPECT_TRUE(pipe->Execute().ok());
    auto rows = static_cast<QueryResultSink*>(pipe->sink())->TakeRows();
    mgr.Abort(txn.get());
    return rows;
  };

  // Review Focus #1: multiple NULLs in UNIQUE index succeed; duplicate non-NULL fails with 23505
  ASSERT_TRUE(run_dml("INSERT INTO items VALUES (1, 10, NULL), (2, 30, NULL), (3, 20, 'c1')").ok());
  auto dup_code = run_dml("INSERT INTO items VALUES (4, 40, 'c1')");
  EXPECT_EQ(dup_code.sql_state(), SqlState::UNIQUE_VIOLATION);

  // DESC index range scan returns rows in descending order
  auto r_desc = run_select("SELECT id, score FROM items WHERE score >= 15 AND score <= 30");
  ASSERT_EQ(r_desc.size(), 2u);
  EXPECT_EQ(r_desc[0][1].GetInt4(), 30);
  EXPECT_EQ(r_desc[1][1].GetInt4(), 20);

  // Review Focus #2: Halloween-safe PK shift `UPDATE items SET id = id + 1`
  ASSERT_TRUE(run_dml("UPDATE items SET id = id + 1").ok());
  auto after_shift = run_select("SELECT id FROM items");
  ASSERT_EQ(after_shift.size(), 3u);
  EXPECT_EQ(after_shift[0][0].GetInt4(), 2);
  EXPECT_EQ(after_shift[1][0].GetInt4(), 3);
  EXPECT_EQ(after_shift[2][0].GetInt4(), 4);

  // Updating indexed column removes stale index key
  ASSERT_TRUE(run_dml("UPDATE items SET code = 'c2' WHERE id = 4").ok());
  EXPECT_TRUE(run_select("SELECT id FROM items WHERE code = 'c1'").empty());
  auto found_c2 = run_select("SELECT id FROM items WHERE code = 'c2'");
  ASSERT_EQ(found_c2.size(), 1u);
  EXPECT_EQ(found_c2[0][0].GetInt4(), 4);

  // DELETE removes row and index entries
  ASSERT_TRUE(run_dml("DELETE FROM items WHERE code = 'c2'").ok());
  EXPECT_TRUE(run_select("SELECT id FROM items WHERE code = 'c2'").empty());
  EXPECT_EQ(run_select("SELECT id FROM items").size(), 2u);

  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m2_dml_index_test`
Expected: FAIL (missing `index_scan.cpp`, `update.cpp`, `delete.cpp`).

- [ ] **Step 3: Implement `PhysicalIndexScan`, `PhysicalUpdate`, `PhysicalDelete`, and index-aware `PhysicalInsert`**

Implement `PhysicalUpdate` cleanly by materializing `(old_row, new_row)` pairs in `Consume()` and applying mutations in `Finalize()`:
1. Collect all `deleted_pk_keys` and `deleted_unique_keys` from affected rows.
2. Validate every `new_pk_key` (must not collide with another updated row's `new_pk_key`, nor with an existing row in `txn->Get(new_pk_key)` unless `new_pk_key` is in `deleted_pk_keys`!) and every non-NULL `new_unique_key` (same rule!). Return `23505` before buffering any mutation on conflict.
3. Buffer deletes for vacated old PK/index keys first, then buffer puts for new PK/index keys (with `WriteIntent::UPDATE_OR_DELETE` for keys that existed in the snapshot—including shifted PKs that overwrote a vacated key—and `WriteIntent::INSERT` for genuinely brand-new PKs/unique keys!).
Implement `PhysicalIndexScan` carefully for both `ASC` and `DESC` bounds: compute tight `[start_key, end_key)` bytes (for exclusive lower bound on exact prefix key, use `PrefixUpperBound` or filter first matching value; for inclusive upper bound on prefix, use `PrefixUpperBound(prefix)` so composite suffix bytes are included!), and double-check decoded boundary values against `range_low`/`range_high` so edge cases (e.g., `NULL` entries in `DESC` scans where `NULL` sorts first!) never leak out-of-range rows.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default --target m2_dml_index_test && ctest --preset default -E psql_e2e_test --output-on-failure`
Expected: PASS (15/15 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/execution/operator.hpp src/execution/pipeline.cpp src/execution/operators/insert.cpp src/execution/operators/index_scan.cpp src/execution/operators/update.cpp src/execution/operators/delete.cpp tests/integration/m2_dml_index_test.cpp
git commit -m "feat(execution): implement PhysicalIndexScan, PhysicalUpdate, PhysicalDelete, and index maintenance"
```

---

### Task 7: Explicit `Session` Transactions, PG Wire `ReadyForQuery('I'/'T'/'E')`, Concurrency & Live `psql` M2 E2E

**Files:**
- Modify: `src/server/session.hpp`, `src/server/session.cpp`
- Modify: `src/server/pg_server.cpp` (wire `session->TransactionStatusChar()` into `SendReadyForQuery`; plus minor M1 polish: `std::call_once` on `SIGPIPE` and hex-escape non-printable unknown `msg.type`)
- Modify: `src/main.cpp` (add `--gc-interval-ms` flag)
- Modify: `CMakeLists.txt` (register `m2_txn_concurrency_test` and `psql_m2_e2e_test`)
- Test: `tests/integration/m2_txn_concurrency_test.cpp`, `tests/integration/psql_m2_e2e_test.cpp`

**Interfaces:**
- Consumes: `Database::RunVacuum()` (Task 2), `Catalog::CreateIndex`/`DropIndex` (Task 3), M2 `Parser`/`Binder` (Task 4), `Planner::FormatExplain` (Task 5), M2 operators (Task 6).
- Produces:
  - `Session`:
    - `enum class TxnState { IDLE, IN_TXN, FAILED_TXN };`
    - `char TransactionStatusChar() const noexcept` (`'I'`, `'T'`, or `'E'`).
    - Explicit transaction lifecycle:
      - `BEGIN`: acquires `txn_schema_lock_ = db_->catalog()->AcquireSchemaSharedLock()` + `active_txn_ = db_->txn_manager()->Begin(iso)`, transitions to `IN_TXN`, returns `"BEGIN"`. If already in `IN_TXN` or `FAILED_TXN`, fails with `25001` (`ACTIVE_SQL_TRANSACTION`) / `25P02`.
      - `COMMIT`: if `IDLE`, no-op `"COMMIT"` (matching PG warning-free behavior); if `FAILED_TXN`, aborts `active_txn_`, releases `txn_schema_lock_`, resets to `IDLE`, returns `"ROLLBACK"`; if `IN_TXN`, commits `active_txn_`, releases `txn_schema_lock_`, resets to `IDLE`, returns `"COMMIT"` (or aborts + resets to `IDLE` + returns `40001`/`23505` on commit conflict!).
      - `ROLLBACK`: aborts `active_txn_` if present, releases `txn_schema_lock_`, resets to `IDLE`, returns `"ROLLBACK"`.
      - In `FAILED_TXN`: any statement other than `ROLLBACK` or `COMMIT` returns `25P02` (`current transaction is aborted, commands ignored until end of transaction block`).
      - In `IN_TXN`: DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`, `VACUUM`) returns `0A000` and transitions to `FAILED_TXN`; DML/SELECT calls `txn_mgr->BeginStatement(active_txn_.get())`, runs inside `active_txn_` without committing it, commits statement on success (`active_txn_->CommitStatement()`), or rolls back statement (`RollbackStatement()`) and transitions to `FAILED_TXN` on error.
      - `EXPLAIN`: runs bind -> optimize -> physical plan under shared `schema_lock_` (or active txn's lock), formats via `Planner::FormatExplain`, returns 1-column `QUERY PLAN (TEXT)` result with `command_tag = "EXPLAIN"`.
      - `VACUUM`: calls `db_->RunVacuum()` (outside explicit txn), returns `command_tag = "VACUUM"`.
      - `~Session()`: cleanly aborts `active_txn_` and releases `txn_schema_lock_` on disconnect!

- [ ] **Step 1: Write failing tests `tests/integration/m2_txn_concurrency_test.cpp` and `tests/integration/psql_m2_e2e_test.cpp` (pinning Review Focus #3, #4, #5)**

```cpp
// tests/integration/m2_txn_concurrency_test.cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

TEST(M2TxnConcurrencyTest, SnapshotIsolationReadCommittedConflictsAndFailedTxnState) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m2_conc_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  ASSERT_TRUE(s1->Execute("CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES (1, 100)").ok());

  // 1. Snapshot Isolation: s1 & s2 both BEGIN, both update id=1 -> s1 commits, s2 aborts with 40001
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'T');
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("UPDATE acct SET bal = 150 WHERE id = 1").ok());
  ASSERT_TRUE(s2->Execute("UPDATE acct SET bal = 200 WHERE id = 1").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  auto c2 = s2->Execute("COMMIT");
  EXPECT_FALSE(c2.ok());
  EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  EXPECT_EQ(s2->TransactionStatusChar(), 'I');

  // 2. Concurrent duplicate INSERT returns 23505 (Review Focus #4)
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES (2, 10)").ok());
  ASSERT_TRUE(s2->Execute("INSERT INTO acct VALUES (2, 20)").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  auto dup_c = s2->Execute("COMMIT");
  EXPECT_FALSE(dup_c.ok());
  EXPECT_EQ(dup_c.status().sql_state(), SqlState::UNIQUE_VIOLATION);

  // 3. READ COMMITTED refreshes snapshot between statements
  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  EXPECT_EQ(s2->Execute("SELECT bal FROM acct WHERE id = 1").value()[0].rows[0][0].GetInt4(), 150);
  ASSERT_TRUE(s1->Execute("UPDATE acct SET bal = 175 WHERE id = 1").ok());
  EXPECT_EQ(s2->Execute("SELECT bal FROM acct WHERE id = 1").value()[0].rows[0][0].GetInt4(), 175);
  ASSERT_TRUE(s2->Execute("COMMIT").ok());

  // 4. Failed statement inside BEGIN -> 25P02 & 'E' until ROLLBACK; DDL inside BEGIN -> 0A000 (Review Focus #5)
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  auto ddl_err = s1->Execute("CREATE TABLE bad (x INT)");
  EXPECT_EQ(ddl_err.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(s1->TransactionStatusChar(), 'E');
  auto ignored = s1->Execute("SELECT 1");
  EXPECT_EQ(ignored.status().sql_state(), SqlState::IN_FAILED_SQL_TRANSACTION);
  ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  // 5. Disconnect/destruction mid-transaction rolls back cleanly and unblocks DDL
  {
    auto s3 = db->CreateSession();
    ASSERT_TRUE(s3->Execute("BEGIN").ok());
    ASSERT_TRUE(s3->Execute("INSERT INTO acct VALUES (99, 999)").ok());
  }  // s3 destroyed without COMMIT
  EXPECT_TRUE(s1->Execute("SELECT id FROM acct WHERE id = 99").value()[0].rows.empty());
  ASSERT_TRUE(s1->Execute("VACUUM").ok());
  ASSERT_TRUE(s1->Execute("DROP TABLE acct").ok());

  db.reset();
  std::filesystem::remove_all(tmp);
}
```

```cpp
// tests/integration/psql_m2_e2e_test.cpp
TEST(PsqlM2E2ETest, TransactionsIndexesExplainDmlVacuumAndRestart) {
  // Phase 1: CREATE TABLE + CREATE UNIQUE INDEX + EXPLAIN showing IndexScan
  //   - Run via psql: CREATE TABLE u (id INT PRIMARY KEY, email TEXT);
  //                   CREATE UNIQUE INDEX idx_email ON u (email);
  //                   EXPLAIN SELECT id FROM u WHERE email = 'a@b.com';
  //   - Assert output contains "IndexScan" and "idx_email" and "covering=true".
  //   - Run explicit BEGIN; INSERT INTO u VALUES (1, 'a@b.com'); ROLLBACK;
  //     and verify SELECT returns 0 rows.
  //   - Run BEGIN; INSERT INTO u VALUES (1, 'a@b.com'); UPDATE u SET email = 'b@b.com' WHERE id = 1; COMMIT;
  //   - Run BEGIN; SELECT missing_col FROM u; SELECT 1; ROLLBACK;
  //     and assert stderr contains "25P02" / "current transaction is aborted".
  //   - Run DELETE + VACUUM and verify clean exit code 0.
  // Phase 2: Restart PgServer on same data_dir and verify committed row + index survive via psql.
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m2_txn_concurrency_test psql_m2_e2e_test`
Expected: FAIL (missing `Session::TransactionStatusChar` and M2 dispatch in `Session`).

- [ ] **Step 3: Implement stateful `Session`, `PgServer` `ReadyForQuery` wiring, and `main.cpp` `--gc-interval-ms`**

Wire all M2 statements in `Session::ExecuteStatement` (`BEGIN`, `COMMIT`, `ROLLBACK`, `CREATE_INDEX`, `DROP_INDEX`, `UPDATE`, `DELETE`, `EXPLAIN`, `VACUUM`), manage `txn_schema_lock_` + `active_txn_` + `txn_state_` carefully across multi-statement `Session::Execute` calls (stopping on first error in a multi-statement string, leaving `txn_state_ == FAILED_TXN` if inside an explicit transaction!), update `PgServer::HandleClient` to pass `session->TransactionStatusChar()` to every `SendReadyForQuery`, guard `SIGPIPE` via `std::call_once`, and hex-escape non-printable unknown `msg.type`.

- [ ] **Step 4: Build entire project and run ALL Milestone 1 + Milestone 2 test suites**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure` and (with loopback access) `ctest --preset default -R 'psql_.*_test' --output-on-failure`
Expected: PASS — all 18 test suites (10 M1 + 8 M2) pass 100% with 0 compiler warnings!

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/server/session.* src/server/pg_server.cpp src/main.cpp tests/integration/m2_txn_concurrency_test.cpp tests/integration/psql_m2_e2e_test.cpp
git commit -m "feat(server): implement explicit MVCC transactions, PG ReadyForQuery I/T/E, VACUUM, EXPLAIN, and M2 E2E tests"
```

---

## Next Plans (After Milestone 2 Passes)

- **Plan 3 (`m3-pipelines-optimizer-slt.md`)**: Multi-pipeline DAG (`PipelineBuilder`), `HashJoin`, `NestedLoopJoin`, `HashAgg`, `Sort`, `Limit`, `Distinct`, full RBO + `ANALYZE` stats + DP join ordering CBO, `EXPLAIN ANALYZE`, `NUMERIC`/`DATE`/`TIMESTAMP`, `sqllogictest` runner.
- **Plan 4 (`m4-pg-ecosystem.md`)**: Extended Query Protocol, subqueries/CTEs, virtual `pg_catalog` views (`\dt`, `\d`).
