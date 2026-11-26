# RockSQL Milestone 1 (Vertical End-to-End MVP) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a working, persistent, `psql`-connectable single-node SQL database (`rocksql-server`) implementing Milestone 1 of RockSQL: `CREATE/DROP TABLE`, `INSERT`, `SELECT` with filtering/projection/expressions over RocksDB, `libpg-query`, and a push-based vectorized execution skeleton.

**Architecture:** Layered C++20 engine exposing both an in-process `Database`/`Session` API and a PostgreSQL v3 Simple Query TCP server. Queries flow through `libpg-query` (JSON parse tree) → internal AST → `Binder` (using persistent `Catalog`) → `Planner` (`LogicalPlan` → `PhysicalPlan`) → Push-based Vectorized `Pipeline` (`DataChunk` + `SelectionVector`) → `TxnManager`/`TxnIterator` (MVCC key layout, auto-commit in M1) → MemComparable `KeyCodec`/`RowCodec` → RocksDB (`cf_meta` + `cf_data`). Milestones 2–4 will each have their own follow-up implementation plans building directly on these M1 interfaces.

**Tech Stack:** C++20, CMake + Ninja, vcpkg manifest mode (`rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `gtest`), POSIX TCP sockets + `std::thread`, local `psql` (PostgreSQL 18) for E2E verification.

**Spec:** `docs/superpowers/specs/2026-11-26-rocksql-design.md`

---

## Global Constraints

- Language: standard portable C++20 (Apple Clang 21 on macOS arm64; must compile cleanly under Linux Clang/GCC).
- Build & dependencies: CMake + Ninja + **vcpkg manifest mode (`vcpkg.json`)** using `$env{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake`; exact vcpkg ports: `rocksdb`, `libpg-query` (CMake target `unofficial::libpg-query::libpg-query`), `nlohmann-json`, `spdlog`, `gtest`.
- RocksDB layout: single DB instance (`--data-dir`, default `./rocksql_data`) with two Column Families: `cf_meta` (non-MVCC system state) and `cf_data` (MVCC user table rows; prefix `0x01` + `table_id` BE + `0x00` + encoded PK + `~commit_ts` BE).
- Vector batch size: `STANDARD_VECTOR_SIZE = 1024`.
- Collation: UTF-8 binary (`C`) collation for all `TEXT` comparisons and key encoding.
- Error handling: `Status` / `Result<T>` carrying PostgreSQL 5-character `SQLSTATE` codes (`42601`, `42P01`, `42P07`, `42703`, `42883`, `23502`, `23505`, `22003`, `22012`, `0A000`); no raw exceptions crossing engine module boundaries.
- Default server bind address: `127.0.0.1:15432` (configurable via `--host`, `--port`, `--data-dir`).

## Review Focus

1. **Key sort order on boundary values:** `INT32_MIN < -1 < 0 < INT32_MAX`, `-Inf < -1.0 < -0.0 == +0.0 < +1.0 < +Inf < NaN`, strings with embedded `\0` bytes, and prefix strings (`"a"` vs `"ab"`) must preserve exact SQL order in bytewise RocksDB comparison. (Pinned in Task 2.)
2. **SQL three-valued logic & arithmetic edge cases:** `NULL = NULL` → `NULL` (excluded by `WHERE`), `FALSE AND NULL` → `FALSE`, `TRUE OR NULL` → `TRUE`, `NOT NULL` → `NULL`, `IS NULL`/`IS NOT NULL` never return `NULL`, `INT4`/`INT8` overflow → `22003`, integer/float division by zero → `22012`. (Pinned in Task 7.)
3. **Hidden `_rowid` and `global_ts_` monotonicity across restart:** Closing and reopening the DB must resume `global_ts_` strictly above `last_commit_ts` and resume per-table `_rowid` sequences strictly above the highest allocated `_rowid` so post-restart inserts never collide. (Pinned in Tasks 3, 4, and 8.)
4. **Multi-batch `DataChunk` and empty post-filter chunks:** Scanning > `STANDARD_VECTOR_SIZE` (e.g., 2,500 rows) must emit all chunks cleanly; a `Filter` eliminating 100% of rows in a middle chunk must skip emitting an empty chunk without stopping the pipeline early. (Pinned in Task 8.)
5. **PG wire protocol `psql` handshake & resilience:** `SSLRequest` receives `'N'` followed by `StartupMessage`; empty query (`""` or `";"`) returns `EmptyQueryResponse ('I')`; multi-statement `"SELECT 1; SELECT 2;"` returns both result sets; invalid SQL returns `ErrorResponse` with valid 5-char `SQLSTATE` while keeping the session alive for subsequent queries. (Pinned in Task 9.)

---

## File Map (Milestone 1)

| Directory | Files | Responsibility |
|---|---|---|
| Root | `vcpkg.json`, `CMakePresets.json`, `CMakeLists.txt` | vcpkg manifest, build presets, `rocksql_core` static lib, `rocksql-server` binary, GoogleTest targets |
| `src/common/` | `status.hpp`, `type.hpp`, `value.hpp/.cpp`, `config.hpp` | `SqlState`, `Status`, `Result<T>`, `TypeId`/`LogicalType` (+ PG OIDs), `Value`, `DbConfig` |
| `src/storage/` | `rocks_engine.hpp/.cpp`, `key_codec.hpp/.cpp`, `row_codec.hpp/.cpp` | RocksDB CF wrapper, MemComparable key encoder/decoder, live/tombstone row encoder & selective column decoder |
| `src/txn/` | `txn.hpp`, `txn_manager.hpp/.cpp`, `txn_iterator.hpp/.cpp` | `TxnManager` (`global_ts_` recovery, atomic `WriteBatch` commit), `Transaction` (statement & txn write buffers), `TxnIterator` |
| `src/catalog/` | `catalog_types.hpp`, `catalog.hpp/.cpp` | Persistent JSON catalog in `cf_meta`, `CatalogCache` (`shared_mutex`), hidden `_rowid` & persistent sequence allocator |
| `src/parser/` | `ast.hpp`, `parser.hpp/.cpp` | `libpg-query` C wrapper + `nlohmann::json` converter to internal C++20 AST |
| `src/binder/` | `bound_expr.hpp`, `bound_stmt.hpp`, `binder.hpp/.cpp` | Name/alias resolution, `*` expansion, type checking, PG implicit coercions |
| `src/planner/` | `logical_plan.hpp`, `physical_plan.hpp`, `planner.hpp/.cpp` | `LogicalPlan` IR, basic constant folding & column pruning, lowering to `PhysicalPlan` |
| `src/execution/` | `validity_mask.hpp`, `vector.hpp/.cpp`, `data_chunk.hpp/.cpp`, `expression_executor.hpp/.cpp`, `operator.hpp`, `pipeline.hpp/.cpp`, `operators/*.cpp` | Columnar `Vector`/`DataChunk`/`SelectionVector`, vectorized expression evaluation, push-based `Pipeline` & M1 physical operators |
| `src/server/` | `database.hpp/.cpp`, `session.hpp/.cpp`, `pg_wire.hpp/.cpp`, `pg_server.hpp/.cpp` | Embedded `Database`/`Session` API, PG v3 wire codec, multi-threaded TCP server |
| `src/` | `main.cpp` | `rocksql-server` CLI entry point (`--host`, `--port`, `--data-dir`) |
| `tests/` | `unit/*_test.cpp`, `integration/embedded_m1_test.cpp`, `integration/psql_e2e_test.cpp` | Unit, crash-recovery, and live `psql` end-to-end test suites |

---

### Task 1: Project Scaffolding, vcpkg Manifest, Status & Type System

**Files:**
- Create: `vcpkg.json`, `CMakePresets.json`, `CMakeLists.txt`
- Create: `src/common/status.hpp`, `src/common/type.hpp`, `src/common/value.hpp`, `src/common/value.cpp`, `src/common/config.hpp`
- Test: `tests/unit/common_test.cpp`

**Interfaces:**
- Consumes: none (foundation layer).
- Produces:
  - `namespace rocksql`:
    - `enum class SqlState` + `std::string_view SqlStateCode(SqlState)` (`OK="00000"`, `SYNTAX_ERROR="42601"`, `UNDEFINED_TABLE="42P01"`, `DUPLICATE_TABLE="42P07"`, `UNDEFINED_COLUMN="42703"`, `UNDEFINED_FUNCTION="42883"`, `NOT_NULL_VIOLATION="23502"`, `UNIQUE_VIOLATION="23505"`, `NUMERIC_OUT_OF_RANGE="22003"`, `DIVISION_BY_ZERO="22012"`, `INVALID_TEXT_REPRESENTATION="22P02"`, `SERIALIZATION_FAILURE="40001"`, `FEATURE_NOT_SUPPORTED="0A000"`, `INTERNAL_ERROR="XX000"`).
    - `class Status` (`Status::Ok()`, `Status::Error(SqlState, std::string msg)`, `ok()`, `sql_state()`, `message()`).
    - `template <typename T> class Result` (`ok()`, `value()`, `status()`, implicit construction from `T` or `Status`).
    - `enum class TypeId : uint8_t { INVALID, SQL_NULL, BOOLEAN, INT4, INT8, FLOAT8, TEXT }`.
    - `struct LogicalType { TypeId id; uint32_t PgOid() const; std::string Name() const; bool IsNumeric() const; }`.
    - `LogicalType CommonSuperType(LogicalType a, LogicalType b)` (`INT4 + INT8 -> INT8`, `INT* + FLOAT8 -> FLOAT8`, `SQL_NULL + T -> T`).
    - `class Value` (tagged `std::variant<std::monostate, bool, int32_t, int64_t, double, std::string>`, `Value::Null(TypeId)`, typed factories, `IsNull()`, `Type()`, typed accessors, `ToPgText()`, `Result<Value> ParseFromText(TypeId, std::string_view)`, `Result<Value> CastTo(LogicalType)`).
    - `struct DbConfig { std::string data_dir = "./rocksql_data"; bool sync_wal = true; std::string host = "127.0.0.1"; uint16_t port = 15432; }`.

- [ ] **Step 1: Create build scaffolding (`vcpkg.json`, `CMakePresets.json`, `CMakeLists.txt`)**

Configure `vcpkg.json` with dependencies `rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `gtest`. Configure `CMakePresets.json` with a `default` Ninja preset pointing `CMAKE_TOOLCHAIN_FILE` to `$env{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake` and `CMAKE_CXX_STANDARD=20`. In `CMakeLists.txt`, find all five packages (`RocksDB`, `unofficial-libpg-query`, `nlohmann_json`, `spdlog`, `GTest`), define `rocksql_core` static library, enable `CTest`, and register `common_test`.

- [ ] **Step 2: Write the failing unit test `tests/unit/common_test.cpp`**

```cpp
#include <gtest/gtest.h>
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"

using namespace rocksql;

TEST(CommonTest, StatusAndSqlStateCodes) {
  EXPECT_TRUE(Status::Ok().ok());
  auto err = Status::Error(SqlState::UNIQUE_VIOLATION, "dup key");
  EXPECT_FALSE(err.ok());
  EXPECT_EQ(SqlStateCode(err.sql_state()), "23505");
  Result<int> r = err;
  EXPECT_FALSE(r.ok());
  Result<int> ok_r = 42;
  ASSERT_TRUE(ok_r.ok());
  EXPECT_EQ(ok_r.value(), 42);
}

TEST(CommonTest, LogicalTypePgOidsAndPromotion) {
  EXPECT_EQ(LogicalType{TypeId::BOOLEAN}.PgOid(), 16u);
  EXPECT_EQ(LogicalType{TypeId::INT8}.PgOid(), 20u);
  EXPECT_EQ(LogicalType{TypeId::INT4}.PgOid(), 23u);
  EXPECT_EQ(LogicalType{TypeId::TEXT}.PgOid(), 25u);
  EXPECT_EQ(LogicalType{TypeId::FLOAT8}.PgOid(), 701u);
  EXPECT_EQ(CommonSuperType({TypeId::INT4}, {TypeId::INT8}).id, TypeId::INT8);
  EXPECT_EQ(CommonSuperType({TypeId::INT8}, {TypeId::FLOAT8}).id, TypeId::FLOAT8);
  EXPECT_EQ(CommonSuperType({TypeId::SQL_NULL}, {TypeId::TEXT}).id, TypeId::TEXT);
}

TEST(CommonTest, ValueParsingFormattingAndOverflowCast) {
  auto v = Value::ParseFromText(TypeId::INT4, "-42");
  ASSERT_TRUE(v.ok());
  EXPECT_EQ(v.value().GetInt4(), -42);
  EXPECT_EQ(v.value().ToPgText(), "-42");
  EXPECT_EQ(Value::MakeBool(true).ToPgText(), "t");
  EXPECT_EQ(Value::MakeBool(false).ToPgText(), "f");

  auto bad = Value::ParseFromText(TypeId::INT4, "999999999999");
  EXPECT_FALSE(bad.ok());
  EXPECT_EQ(bad.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto cast_overflow = Value::MakeInt8(int64_t{INT32_MAX} + 1).CastTo({TypeId::INT4});
  EXPECT_FALSE(cast_overflow.ok());
  EXPECT_EQ(cast_overflow.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
}
```

- [ ] **Step 3: Configure and run build to verify test fails before implementation**

Run: `cmake --preset default && cmake --build --preset default --target common_test`
Expected: Configure succeeds (vcpkg installs/resolves dependencies); build FAILS due to missing `common/status.hpp`, `type.hpp`, `value.hpp`.

- [ ] **Step 4: Implement `src/common/{status.hpp,type.hpp,value.hpp,value.cpp,config.hpp}`**

Implement `Status`, `Result<T>`, `LogicalType`, `CommonSuperType`, `Value` (`ParseFromText` using `std::from_chars` / PG bool literals `true/t/1/false/f/0`, checked narrowing casts returning `NUMERIC_OUT_OF_RANGE`, PG text output `"t"`/`"f"` for `BOOLEAN`), and `DbConfig`.

- [ ] **Step 5: Build and run `common_test`**

Run: `cmake --build --preset default --target common_test && ctest --preset default -R common_test --output-on-failure`
Expected: PASS (3/3 tests pass).

- [ ] **Step 6: Commit**

```bash
git add vcpkg.json CMakePresets.json CMakeLists.txt src/common/ tests/unit/common_test.cpp
git commit -m "feat(common): scaffold CMake+vcpkg project and implement Status, Type, and Value"
```

---

### Task 2: Storage Engine Wrapper (RocksDB CFs) & MemComparable Key/Row Codecs

**Files:**
- Create: `src/storage/rocks_engine.hpp`, `src/storage/rocks_engine.cpp`
- Create: `src/storage/key_codec.hpp`, `src/storage/key_codec.cpp`
- Create: `src/storage/row_codec.hpp`, `src/storage/row_codec.cpp`
- Modify: `CMakeLists.txt` (add storage sources & `storage_codec_test`)
- Test: `tests/unit/storage_codec_test.cpp`

**Interfaces:**
- Consumes: `Status`, `Result<T>`, `LogicalType`, `TypeId`, `Value` (Task 1).
- Produces:
  - `class RocksEngine`:
    - `static Result<std::unique_ptr<RocksEngine>> Open(const std::string& data_dir)` (creates/opens `default`, `cf_meta`, `cf_data`).
    - `rocksdb::DB* db()`, `rocksdb::ColumnFamilyHandle* cf_meta()`, `rocksdb::ColumnFamilyHandle* cf_data()`.
    - `Result<std::optional<std::string>> GetMeta(std::string_view key)`.
    - `Status WriteBatch(rocksdb::WriteBatch* batch, bool sync_wal)`.
    - `std::unique_ptr<rocksdb::Iterator> NewDataIterator(const rocksdb::ReadOptions& opts = {})`.
  - `class KeyCodec`:
    - `static constexpr uint8_t kTablePrefix = 0x01;`
    - `static void EncodeValueAsc(const Value& val, std::string* out)` (1-byte null prefix `0x00` non-null / `0x01` null; signed int sign-bit flip BE; IEEE-754 float order transform with `-0.0 -> +0.0` and `NaN > +Inf`; TiDB-style 8-byte chunk encoding for `TEXT`).
    - `static Result<Value> DecodeValueAsc(TypeId type, std::string_view* cursor)` (advances `cursor`).
    - `static std::string EncodeTablePrefix(uint32_t table_id)` (`[0x01][table_id BE][0x00]`).
    - `static std::string EncodeTableLogicalKey(uint32_t table_id, std::span<const Value> pk_values)`.
    - `static std::string EncodeMvccKey(std::string_view logical_key, uint64_t commit_ts)` (appends `~commit_ts` BE).
    - `static bool DecodeMvccKey(std::string_view raw_key, std::string_view* logical_key, uint64_t* commit_ts)`.
  - `class RowCodec`:
    - `static constexpr uint8_t kTombstoneTag = 0x00; static constexpr uint8_t kLiveTag = 0x01;`
    - `static std::string EncodeTombstone()`.
    - `static std::string EncodeLiveRow(uint16_t schema_version, std::span<const Value> cols)`.
    - `static bool IsTombstone(std::string_view raw_val)`.
    - `static Result<std::vector<Value>> DecodeRow(std::string_view raw_val, std::span<const LogicalType> schema, std::span<const uint32_t> projected_col_indices)`.

- [ ] **Step 1: Write the failing test `tests/unit/storage_codec_test.cpp` (pinning Review Focus #1)**

```cpp
#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <limits>
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"

using namespace rocksql;

TEST(StorageCodecTest, IntAndFloatMemComparableOrder) {
  std::vector<int32_t> ints = {INT32_MIN, -1000, -1, 0, 1, 1000, INT32_MAX};
  for (size_t i = 0; i + 1 < ints.size(); ++i) {
    std::string a, b;
    KeyCodec::EncodeValueAsc(Value::MakeInt4(ints[i]), &a);
    KeyCodec::EncodeValueAsc(Value::MakeInt4(ints[i + 1]), &b);
    EXPECT_LT(a, b);
    std::string_view cur = a;
    auto dec = KeyCodec::DecodeValueAsc(TypeId::INT4, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_EQ(dec.value().GetInt4(), ints[i]);
  }

  // Review Focus #1: -Inf < -1.0 < -0.0 == +0.0 < +1.0 < +Inf < NaN
  std::vector<double> floats = {
      -std::numeric_limits<double>::infinity(), -1.5, -0.0, 0.0, 1.5,
      std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
  std::vector<std::string> enc;
  for (double d : floats) {
    std::string s;
    KeyCodec::EncodeValueAsc(Value::MakeFloat8(d), &s);
    enc.push_back(std::move(s));
  }
  EXPECT_LT(enc[0], enc[1]);
  EXPECT_LT(enc[1], enc[2]);
  EXPECT_EQ(enc[2], enc[3]);  // -0.0 canonicalized to +0.0
  EXPECT_LT(enc[3], enc[4]);
  EXPECT_LT(enc[4], enc[5]);
  EXPECT_LT(enc[5], enc[6]);  // +Inf < NaN (PG ordering)
}

TEST(StorageCodecTest, TextEmbeddedNullsAndPrefixCompositeKeys) {
  using namespace std::string_literals;
  std::vector<std::string> strs = {""s, "\0"s, "\0a"s, "a"s, "a\0"s, "a\0b"s, "ab"s, "aaaaaaaa"s, "aaaaaaaa\0"s};
  for (size_t i = 0; i + 1 < strs.size(); ++i) {
    std::string a, b;
    KeyCodec::EncodeValueAsc(Value::MakeText(strs[i]), &a);
    KeyCodec::EncodeValueAsc(Value::MakeText(strs[i + 1]), &b);
    EXPECT_LT(a, b) << "Failed ordering at index " << i;
    std::string_view cur = a;
    auto dec = KeyCodec::DecodeValueAsc(TypeId::TEXT, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_EQ(dec.value().GetText(), strs[i]);
  }
  // NULL sorts after non-NULL (PG ASC NULLS LAST)
  std::string non_null_s, null_s;
  KeyCodec::EncodeValueAsc(Value::MakeText("zzz"), &non_null_s);
  KeyCodec::EncodeValueAsc(Value::Null(TypeId::TEXT), &null_s);
  EXPECT_LT(non_null_s, null_s);
}

TEST(StorageCodecTest, MvccTimestampSuffixOrdersNewestFirst) {
  std::string lk = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(7)});
  std::string k10 = KeyCodec::EncodeMvccKey(lk, 10);
  std::string k20 = KeyCodec::EncodeMvccKey(lk, 20);
  EXPECT_LT(k20, k10);  // newest sorts first
  std::string_view decoded_lk;
  uint64_t ts = 0;
  ASSERT_TRUE(KeyCodec::DecodeMvccKey(k20, &decoded_lk, &ts));
  EXPECT_EQ(decoded_lk, lk);
  EXPECT_EQ(ts, 20u);
}

TEST(StorageCodecTest, RowCodecSelectiveProjectionAndRocksPersistence) {
  std::vector<LogicalType> schema = {{TypeId::INT4}, {TypeId::TEXT}, {TypeId::BOOLEAN}};
  std::vector<Value> row = {Value::MakeInt4(9), Value::Null(TypeId::TEXT), Value::MakeBool(true)};
  std::string encoded = RowCodec::EncodeLiveRow(1, row);
  EXPECT_FALSE(RowCodec::IsTombstone(encoded));
  EXPECT_TRUE(RowCodec::IsTombstone(RowCodec::EncodeTombstone()));

  auto proj = RowCodec::DecodeRow(encoded, schema, std::vector<uint32_t>{2, 1});
  ASSERT_TRUE(proj.ok());
  ASSERT_EQ(proj.value().size(), 2u);
  EXPECT_EQ(proj.value()[0].GetBool(), true);
  EXPECT_TRUE(proj.value()[1].IsNull());

  auto tmp = std::filesystem::temp_directory_path() / "rocksql_storage_test";
  std::filesystem::remove_all(tmp);
  {
    auto eng = RocksEngine::Open(tmp.string());
    ASSERT_TRUE(eng.ok());
    rocksdb::WriteBatch batch;
    batch.Put(eng.value()->cf_meta(), "k1", "v1");
    ASSERT_TRUE(eng.value()->WriteBatch(&batch, true).ok());
  }
  {
    auto eng = RocksEngine::Open(tmp.string());
    ASSERT_TRUE(eng.ok());
    auto val = eng.value()->GetMeta("k1");
    ASSERT_TRUE(val.ok());
    ASSERT_TRUE(val.value().has_value());
    EXPECT_EQ(*val.value(), "v1");
  }
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to confirm test fails**

Run: `cmake --build --preset default --target storage_codec_test`
Expected: FAIL (missing `storage/*.hpp`).

- [ ] **Step 3: Implement `RocksEngine`, `KeyCodec`, and `RowCodec`**

Implement `RocksEngine::Open` opening existing or newly created `default`, `cf_meta`, `cf_data` handles (properly destroying CF handles before deleting `rocksdb::DB*` in destructor). Implement `KeyCodec` with TiDB 8-byte chunk text encoding (`[8 bytes][0xFF]` for full chunks; zero-padded final chunk + `0xFF - pad_count`), sign-bit-flipped integers, IEEE-754 float order transform, and inverted 64-bit BE MVCC timestamp suffix. Implement `RowCodec` with `[tag:1][schema_version:2 LE][col_count:2 LE][null_bitmap][col_offsets: col_count*4 LE][payloads]`.

- [ ] **Step 4: Run `storage_codec_test`**

Run: `cmake --build --preset default --target storage_codec_test && ctest --preset default -R storage_codec_test --output-on-failure`
Expected: PASS (4/4 tests pass).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/storage/ tests/unit/storage_codec_test.cpp
git commit -m "feat(storage): add RocksEngine column families and MemComparable key/row codecs"
```

---

### Task 3: MVCC Transaction Manager & `TxnIterator` (M1 Foundation)

**Files:**
- Create: `src/txn/txn.hpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`, `src/txn/txn_iterator.hpp`, `src/txn/txn_iterator.cpp`
- Modify: `CMakeLists.txt` (add txn sources & `txn_m1_test`)
- Test: `tests/unit/txn_m1_test.cpp`

**Interfaces:**
- Consumes: `RocksEngine`, `KeyCodec`, `RowCodec` (Task 2), `Status`/`Result<T>` (Task 1).
- Produces:
  - `enum class IsolationLevel { REPEATABLE_READ, READ_COMMITTED }`.
  - `enum class WriteIntent { INSERT, UPDATE_OR_DELETE }`.
  - `struct WriteEntry { bool is_delete; WriteIntent intent; std::string value; }`.
  - `class Transaction`:
    - `uint64_t txn_id() const`, `uint64_t read_ts() const`.
    - `void BufferPut(std::string logical_key, std::string encoded_value, WriteIntent intent)` (writes into `stmt_write_set_`).
    - `void BufferDelete(std::string logical_key)` (writes tombstone into `stmt_write_set_`).
    - `void CommitStatement()` (merges `stmt_write_set_` into `txn_write_set_`), `void RollbackStatement()` (clears `stmt_write_set_`).
    - `Result<std::optional<std::string>> Get(std::string_view logical_key) const` (checks `txn_write_set_` then RocksDB `cf_data` at `<= read_ts`; suppresses tombstones).
    - `std::unique_ptr<TxnIterator> ScanPrefix(std::string_view prefix) const` (reads `(RocksDB @ read_ts) MERGE txn_write_set_` — statement-start view, never sees `stmt_write_set_`).
  - `class TxnIterator`:
    - `bool Valid() const`, `void Next()`, `std::string_view LogicalKey() const`, `std::string_view Value() const`, `Status status() const`.
  - `class TxnManager`:
    - `explicit TxnManager(RocksEngine* engine, bool sync_wal = true)` (recovers `global_ts_` from `cf_meta["meta:last_commit_ts"]`).
    - `std::unique_ptr<Transaction> Begin(IsolationLevel iso = IsolationLevel::REPEATABLE_READ)`.
    - `Status Commit(Transaction* txn)` (writes `txn_write_set_` at `commit_ts = ++global_ts_` + `meta:last_commit_ts` atomically in one `WriteBatch`).
    - `void Abort(Transaction* txn)`.
    - `uint64_t CurrentTimestamp() const`.

- [ ] **Step 1: Write the failing test `tests/unit/txn_m1_test.cpp` (pinning Review Focus #3 for `global_ts_`)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

TEST(TxnM1Test, SnapshotVisibilityAndTimestampRecovery) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_m1_test";
  std::filesystem::remove_all(tmp);

  std::string k1 = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(1)});
  std::string v1 = RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(100)});
  std::string v2 = RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(200)});
  uint64_t ts_before_close = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);

    auto t1 = mgr.Begin();
    t1->BufferPut(k1, v1, WriteIntent::INSERT);
    t1->CommitStatement();
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());

    auto reader_old = mgr.Begin();  // pinned before v2
    auto t2 = mgr.Begin();
    t2->BufferPut(k1, v2, WriteIntent::UPDATE_OR_DELETE);
    t2->CommitStatement();
    ASSERT_TRUE(mgr.Commit(t2.get()).ok());

    // Old snapshot still sees v1; new snapshot sees v2
    EXPECT_EQ(reader_old->Get(k1).value().value(), v1);
    auto reader_new = mgr.Begin();
    EXPECT_EQ(reader_new->Get(k1).value().value(), v2);
    mgr.Abort(reader_old.get());
    mgr.Abort(reader_new.get());
    ts_before_close = mgr.CurrentTimestamp();
  }

  // Reopen DB: global_ts_ must resume >= ts_before_close and committed v2 survives
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), true);
    EXPECT_GE(mgr.CurrentTimestamp(), ts_before_close);
    auto t3 = mgr.Begin();
    EXPECT_EQ(t3->Get(k1).value().value(), v2);
    auto it = t3->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
    ASSERT_TRUE(it->Valid());
    EXPECT_EQ(it->LogicalKey(), k1);
    EXPECT_EQ(it->Value(), v2);
    it->Next();
    EXPECT_FALSE(it->Valid());
    mgr.Abort(t3.get());
  }
  std::filesystem::remove_all(tmp);
}

TEST(TxnM1Test, StatementRollbackPreservesEarlierWritesAndHidesInFlightWrites) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_txn_stmt_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);

  std::string k1 = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(1)});
  std::string k2 = KeyCodec::EncodeTableLogicalKey(1, std::vector<Value>{Value::MakeInt4(2)});
  std::string v = RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(10)});

  auto t = mgr.Begin();
  t->BufferPut(k1, v, WriteIntent::INSERT);
  t->CommitStatement();

  // In-flight stmt write to k2 is invisible to ScanPrefix and discarded on RollbackStatement
  t->BufferPut(k2, v, WriteIntent::INSERT);
  auto it = t->ScanPrefix(KeyCodec::EncodeTablePrefix(1));
  ASSERT_TRUE(it->Valid());
  EXPECT_EQ(it->LogicalKey(), k1);
  it->Next();
  EXPECT_FALSE(it->Valid());

  t->RollbackStatement();
  EXPECT_TRUE(t->Get(k1).value().has_value());
  EXPECT_FALSE(t->Get(k2).value().has_value());
  mgr.Abort(t.get());
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to confirm test fails**

Run: `cmake --build --preset default --target txn_m1_test`
Expected: FAIL (missing `txn/*.hpp`).

- [ ] **Step 3: Implement `TxnManager`, `Transaction`, and `TxnIterator`**

Implement `TxnIterator` as a two-way merge over `txn_write_set_` (filtered to `prefix`) and a RocksDB iterator over `cf_data` starting at `prefix`, skipping versions with `commit_ts > read_ts`, emitting at most the newest visible version per distinct `logical_key`, and suppressing tombstones. In `TxnManager`, hold `commit_mutex_` during `Commit()` to allocate `commit_ts = ++global_ts_` and atomically write all entries + `meta:last_commit_ts` into `cf_data`/`cf_meta`.

- [ ] **Step 4: Run `txn_m1_test`**

Run: `cmake --build --preset default --target txn_m1_test && ctest --preset default -R txn_m1_test --output-on-failure`
Expected: PASS (2/2 tests pass).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/txn/ tests/unit/txn_m1_test.cpp
git commit -m "feat(txn): implement MVCC TxnManager, statement write buffer, and TxnIterator"
```

---

### Task 4: Persistent Catalog & Sequence Allocator

**Files:**
- Create: `src/catalog/catalog_types.hpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `CMakeLists.txt` (add catalog sources & `catalog_test`)
- Test: `tests/unit/catalog_test.cpp`

**Interfaces:**
- Consumes: `RocksEngine`, `KeyCodec` (Task 2), `LogicalType`, `Status`/`Result<T>` (Task 1), `nlohmann/json.hpp`.
- Produces:
  - `struct ColumnDef { uint32_t col_id; std::string name; LogicalType type; bool nullable = true; }`.
  - `struct TableCatalogEntry { uint32_t table_id; std::string schema_name; std::string table_name; uint16_t schema_version; std::vector<ColumnDef> columns; std::vector<uint32_t> pk_col_indices; bool has_hidden_rowid; }`.
  - `struct CreateTableRequest { std::string schema_name = "public"; std::string table_name; std::vector<ColumnDef> columns; std::vector<std::string> pk_column_names; bool if_not_exists = false; }`.
  - `class Catalog`:
    - `static Result<std::unique_ptr<Catalog>> Load(RocksEngine* engine, bool sync_wal = true)`.
    - `std::shared_lock<std::shared_mutex> AcquireSchemaSharedLock()`.
    - `std::unique_lock<std::shared_mutex> AcquireSchemaExclusiveLock()`.
    - `Result<std::shared_ptr<const TableCatalogEntry>> CreateTable(const CreateTableRequest& req)` (returns `42P07` if exists and `!if_not_exists`; appends hidden `_rowid` `INT8 NOT NULL` if `pk_column_names` is empty).
    - `Status DropTable(std::string_view schema, std::string_view name, bool if_exists)` (returns `42P01` if missing and `!if_exists`; deletes `cf_data` prefix via `DeleteRange` and removes `cf_meta` entries atomically).
    - `Result<std::shared_ptr<const TableCatalogEntry>> GetTable(std::string_view schema, std::string_view name) const` (`42P01` if missing).
    - `Result<std::shared_ptr<const TableCatalogEntry>> GetTableById(uint32_t table_id) const`.
    - `Result<int64_t> AllocateRowId(uint32_t table_id)` (persists high-water mark in `cf_meta["seq:rowid:<table_id>"]` in batches of e.g. 64 or per-call so restart never reuses IDs).

- [ ] **Step 1: Write the failing test `tests/unit/catalog_test.cpp` (pinning Review Focus #3 for `_rowid` persistence)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "catalog/catalog.hpp"
#include "storage/rocks_engine.hpp"

using namespace rocksql;

TEST(CatalogTest, CreatePersistReloadAndDropTable) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_catalog_test";
  std::filesystem::remove_all(tmp);
  uint32_t tid = 0;
  int64_t last_rowid = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();

    CreateTableRequest req;
    req.table_name = "users";
    req.columns = {{0, "id", {TypeId::INT4}, false}, {1, "name", {TypeId::TEXT}, true}};
    // No explicit PK -> must generate hidden _rowid
    auto entry = cat->CreateTable(req);
    ASSERT_TRUE(entry.ok());
    EXPECT_TRUE(entry.value()->has_hidden_rowid);
    EXPECT_EQ(entry.value()->columns.back().name, "_rowid");
    tid = entry.value()->table_id;

    // Duplicate table returns 42P07
    auto dup = cat->CreateTable(req);
    EXPECT_FALSE(dup.ok());
    EXPECT_EQ(dup.status().sql_state(), SqlState::DUPLICATE_TABLE);

    last_rowid = cat->AllocateRowId(tid).value();
    EXPECT_GT(cat->AllocateRowId(tid).value(), last_rowid);
    last_rowid = cat->AllocateRowId(tid).value();
  }

  // Reload from disk: table definition and _rowid counter strictly advance
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), true).value();
    auto tbl = cat->GetTable("public", "users");
    ASSERT_TRUE(tbl.ok());
    EXPECT_EQ(tbl.value()->table_id, tid);
    EXPECT_GT(cat->AllocateRowId(tid).value(), last_rowid);

    ASSERT_TRUE(cat->DropTable("public", "users", false).ok());
    auto missing = cat->GetTable("public", "users");
    EXPECT_FALSE(missing.ok());
    EXPECT_EQ(missing.status().sql_state(), SqlState::UNDEFINED_TABLE);
  }
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to confirm test fails**

Run: `cmake --build --preset default --target catalog_test`
Expected: FAIL (missing `catalog/*.hpp`).

- [ ] **Step 3: Implement `Catalog` and JSON serialization in `src/catalog/`**

Store tables under `cf_meta` key `"table:" + std::to_string(table_id)`, `next_table_id` under `"seq:next_table_id"`, and rowid sequence high-water marks under `"seq:rowid:" + std::to_string(table_id)` (pre-allocating in chunks of 64 persisted to `cf_meta` so every call is fast in memory and a restart strictly resumes past the persisted high-water mark). On `DropTable`, delete `cf_data` range `[EncodeTablePrefix(id), next_prefix)` and delete `cf_meta` table & sequence keys in one atomic `WriteBatch`.

- [ ] **Step 4: Run `catalog_test`**

Run: `cmake --build --preset default --target catalog_test && ctest --preset default -R catalog_test --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/catalog/ tests/unit/catalog_test.cpp
git commit -m "feat(catalog): implement persistent JSON catalog and rowid sequence allocator"
```

---

### Task 5: SQL Parser (`libpg-query` JSON → Internal AST)

**Files:**
- Create: `src/parser/ast.hpp`, `src/parser/parser.hpp`, `src/parser/parser.cpp`
- Modify: `CMakeLists.txt` (add parser sources & `parser_test`)
- Test: `tests/unit/parser_test.cpp`

**Interfaces:**
- Consumes: `unofficial::libpg-query::libpg-query` (`<pg_query.h>`), `nlohmann/json.hpp`, `Status`/`Result<T>`, `LogicalType`, `Value` (Task 1).
- Produces:
  - `namespace rocksql::ast`:
    - `enum class ExprKind { LITERAL, COLUMN_REF, UNARY_OP, BINARY_OP, BOOL_OP, NULL_TEST, TYPE_CAST, STAR }`.
    - `struct Expr` hierarchy (`LiteralExpr`, `ColumnRefExpr`, `UnaryOpExpr`, `BinaryOpExpr`, `BoolOpExpr`, `NullTestExpr`, `TypeCastExpr`, `StarExpr`).
    - `struct ColumnSpec { std::string name; LogicalType type; bool nullable; bool is_primary_key; }`.
    - `struct CreateTableStmt { std::string schema_name; std::string table_name; std::vector<ColumnSpec> columns; std::vector<std::string> table_pk_cols; bool if_not_exists; }`.
    - `struct DropTableStmt { std::string schema_name; std::string table_name; bool if_exists; }`.
    - `struct InsertStmt { std::string schema_name; std::string table_name; std::vector<std::string> columns; std::vector<std::vector<std::unique_ptr<Expr>>> values_rows; }`.
    - `struct TargetEntry { std::unique_ptr<Expr> expr; std::string alias; }`.
    - `struct TableRef { std::string schema_name; std::string table_name; std::string alias; }`.
    - `struct SelectStmt { std::vector<TargetEntry> targets; std::optional<TableRef> from_table; std::unique_ptr<Expr> where_clause; }`.
    - `struct Statement` base (`StmtKind`: `CREATE_TABLE`, `DROP_TABLE`, `INSERT`, `SELECT`).
  - `class Parser`:
    - `static Result<std::vector<std::unique_ptr<ast::Statement>>> Parse(std::string_view sql)`.

- [ ] **Step 1: Write the failing test `tests/unit/parser_test.cpp`**

```cpp
#include <gtest/gtest.h>
#include "parser/parser.hpp"

using namespace rocksql;

TEST(ParserTest, ParsesM1StatementsAndMultiStatements) {
  auto r = Parser::Parse(
      "CREATE TABLE t (id INT PRIMARY KEY, name TEXT NOT NULL, score DOUBLE PRECISION);"
      "INSERT INTO t VALUES (1, 'alice', 9.5), (2, 'bob', NULL);"
      "SELECT id, name::TEXT AS n FROM t WHERE id > 0 AND score IS NOT NULL;");
  ASSERT_TRUE(r.ok()) << r.status().message();
  ASSERT_EQ(r.value().size(), 3u);
  EXPECT_EQ(r.value()[0]->kind, ast::StmtKind::CREATE_TABLE);
  EXPECT_EQ(r.value()[1]->kind, ast::StmtKind::INSERT);
  EXPECT_EQ(r.value()[2]->kind, ast::StmtKind::SELECT);

  auto* sel = static_cast<ast::SelectStmt*>(r.value()[2].get());
  ASSERT_EQ(sel->targets.size(), 2u);
  EXPECT_EQ(sel->targets[1].alias, "n");
  EXPECT_TRUE(sel->where_clause != nullptr);
}

TEST(ParserTest, EmptySyntaxErrorAndUnsupportedFeature) {
  auto empty = Parser::Parse("   ;  ");
  ASSERT_TRUE(empty.ok());
  EXPECT_TRUE(empty.value().empty());

  auto syn = Parser::Parse("SELEC 1");
  EXPECT_FALSE(syn.ok());
  EXPECT_EQ(syn.status().sql_state(), SqlState::SYNTAX_ERROR);

  auto unsup = Parser::Parse("CREATE VIEW v AS SELECT 1");
  EXPECT_FALSE(unsup.ok());
  EXPECT_EQ(unsup.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
}
```

- [ ] **Step 2: Run build to confirm test fails**

Run: `cmake --build --preset default --target parser_test`
Expected: FAIL (missing `parser/parser.hpp`).

- [ ] **Step 3: Implement `src/parser/{ast.hpp,parser.hpp,parser.cpp}`**

Wrap `pg_query_parse(std::string(sql).c_str())` with RAII `pg_query_free_parse_result`. Inspect the JSON `"stmts"` array (remembering `libpg-query` maps PG type names like `"int4"`, `"int8"`, `"float8"`, `"bool"`, `"text"`, `"varchar"` in `TypeName.names` and handles PG identifier lowercasing automatically for unquoted identifiers). Translate all M1 statement and expression nodes; return `FEATURE_NOT_SUPPORTED` (`0A000`) for unrecognized statement/clause nodes (e.g., `groupClause`, `sortClause`, `join` in M1).

- [ ] **Step 4: Run `parser_test`**

Run: `cmake --build --preset default --target parser_test && ctest --preset default -R parser_test --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/parser/ tests/unit/parser_test.cpp
git commit -m "feat(parser): integrate libpg-query JSON AST converter for M1 SQL"
```

---

### Task 6: Binder & Logical/Physical Planner

**Files:**
- Create: `src/binder/bound_expr.hpp`, `src/binder/bound_stmt.hpp`, `src/binder/binder.hpp`, `src/binder/binder.cpp`
- Create: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/planner.hpp`, `src/planner/planner.cpp`
- Modify: `CMakeLists.txt` (add binder/planner sources & `binder_planner_test`)
- Test: `tests/unit/binder_planner_test.cpp`

**Interfaces:**
- Consumes: `ast::Statement` (Task 5), `Catalog`, `TableCatalogEntry` (Task 4), `LogicalType`, `Value`, `Status`/`Result<T>` (Task 1).
- Produces:
  - `struct BoundExpr` hierarchy (`BoundConstantExpr`, `BoundColumnRefExpr { uint32_t col_idx; LogicalType type; }`, `BoundUnaryExpr`, `BoundBinaryExpr`, `BoundBoolExpr`, `BoundNullTestExpr`, `BoundCastExpr`).
  - `struct BoundStatement` hierarchy (`BoundCreateTable`, `BoundDropTable`, `BoundInsert`, `BoundSelect`).
  - `class Binder`: `static Result<std::unique_ptr<BoundStatement>> Bind(const ast::Statement& stmt, const Catalog& catalog)`.
  - `struct LogicalPlanNode` hierarchy (`LogicalGet`, `LogicalValues`, `LogicalFilter`, `LogicalProjection`, `LogicalInsert`).
  - `enum class PhysicalPlanKind { SEQ_SCAN, VALUES, FILTER, PROJECTION, INSERT }` and `struct PhysicalPlanNode` hierarchy (`PhysicalSeqScanNode`, `PhysicalValuesNode`, `PhysicalFilterNode`, `PhysicalProjectionNode`, `PhysicalInsertNode`), each carrying output `Schema` (`std::vector<ColumnSchema { std::string name; LogicalType type; }>`).
  - `class Planner`:
    - `static Result<std::unique_ptr<LogicalPlanNode>> CreateLogicalPlan(const BoundStatement& stmt)`.
    - `static std::unique_ptr<LogicalPlanNode> OptimizeLogicalPlan(std::unique_ptr<LogicalPlanNode> plan)` (M1 RBO: constant folding on constant subtrees + column pruning down into `LogicalGet`).
    - `static Result<std::unique_ptr<PhysicalPlanNode>> CreatePhysicalPlan(const LogicalPlanNode& logical)`.

- [ ] **Step 1: Write the failing test `tests/unit/binder_planner_test.cpp`**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "storage/rocks_engine.hpp"

using namespace rocksql;

TEST(BinderPlannerTest, BindsCoercesAndPrunesColumns) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_bp_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  CreateTableRequest req;
  req.table_name = "items";
  req.columns = {{0, "id", {TypeId::INT4}, false},
                 {1, "price", {TypeId::FLOAT8}, true},
                 {2, "note", {TypeId::TEXT}, true}};
  req.pk_column_names = {"id"};
  ASSERT_TRUE(cat->CreateTable(req).ok());

  // Mixed INT4 + FLOAT8 inserts implicit cast; column 'note' should be pruned from Scan
  auto stmts = Parser::Parse("SELECT id + 1.5 AS adjusted FROM items WHERE id = 1 + 2").value();
  auto bound = Binder::Bind(*stmts[0], *cat);
  ASSERT_TRUE(bound.ok()) << bound.status().message();

  auto logical = Planner::CreateLogicalPlan(*bound.value()).value();
  logical = Planner::OptimizeLogicalPlan(std::move(logical));
  auto physical = Planner::CreatePhysicalPlan(*logical);
  ASSERT_TRUE(physical.ok());

  // Walk down to PhysicalSeqScan and verify only column 0 ('id') is decoded
  const PhysicalPlanNode* cur = physical.value().get();
  while (!cur->children.empty()) cur = cur->children[0].get();
  ASSERT_EQ(cur->kind, PhysicalPlanKind::SEQ_SCAN);
  auto* scan = static_cast<const PhysicalSeqScanNode*>(cur);
  EXPECT_EQ(scan->projected_col_indices, (std::vector<uint32_t>{0}));

  // Unknown column returns 42703
  auto bad = Parser::Parse("SELECT nope FROM items").value();
  auto bad_bind = Binder::Bind(*bad[0], *cat);
  EXPECT_FALSE(bad_bind.ok());
  EXPECT_EQ(bad_bind.status().sql_state(), SqlState::UNDEFINED_COLUMN);
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to confirm test fails**

Run: `cmake --build --preset default --target binder_planner_test`
Expected: FAIL (missing `binder/` and `planner/`).

- [ ] **Step 3: Implement `Binder` and `Planner`**

In `Binder`: expand `*` excluding hidden `_rowid`; resolve table aliases; check `WHERE` expression resolves to `BOOLEAN` (or `SQL_NULL`); insert `BoundCastExpr` for mixed numeric operands and `INSERT` value-to-column coercion; enforce column count / unknown columns (`42703`) / unknown tables (`42P01`). In `Planner`: build `LogicalGet -> LogicalFilter -> LogicalProjection` (or `LogicalValues -> LogicalProjection` for `SELECT 1+1` without `FROM`, and `LogicalValues -> LogicalInsert` for `INSERT`); run constant folding (evaluating pure constant sub-expressions) and top-down column pruning (remapping `BoundColumnRefExpr::col_idx` to pruned scan positions); lower 1:1 to `PhysicalPlanNode`.

- [ ] **Step 4: Run `binder_planner_test`**

Run: `cmake --build --preset default --target binder_planner_test && ctest --preset default -R binder_planner_test --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/binder/ src/planner/ tests/unit/binder_planner_test.cpp
git commit -m "feat(frontend): implement Binder and Logical/Physical Planner with column pruning"
```

---

### Task 7: Vectorized Data Model (`Vector`, `DataChunk`, `SelectionVector`) & `ExpressionExecutor`

**Files:**
- Create: `src/execution/validity_mask.hpp`, `src/execution/vector.hpp`, `src/execution/vector.cpp`, `src/execution/data_chunk.hpp`, `src/execution/data_chunk.cpp`, `src/execution/expression_executor.hpp`, `src/execution/expression_executor.cpp`
- Modify: `CMakeLists.txt` (add execution vector sources & `vector_exec_test`)
- Test: `tests/unit/vector_exec_test.cpp`

**Interfaces:**
- Consumes: `LogicalType`, `TypeId`, `Value`, `Status`/`Result<T>` (Task 1), `BoundExpr` (Task 6).
- Produces:
  - `inline constexpr size_t kStandardVectorSize = 1024;`
  - `class ValidityMask` (`Reset`, `RowIsValid(idx)`, `SetInvalid(idx)`, `AllValid()`).
  - `struct SelectionVector { std::vector<uint32_t> indices; uint32_t get_index(size_t i) const; }`.
  - `class Vector`:
    - `enum class VectorType { FLAT, CONSTANT, DICTIONARY }`.
    - Constructors for flat (`LogicalType, size_t cap`) and constant (`const Value&`).
    - `void Slice(const SelectionVector& sel, size_t count)` (zero-copy `DICTIONARY` wrap).
    - `Value GetValue(size_t idx) const`, `void SetValue(size_t idx, const Value& v)`.
    - Typed fast-path getters/setters + `StringHeap` arena for `TEXT`.
  - `class DataChunk`:
    - `void Initialize(std::span<const LogicalType> types, size_t capacity = kStandardVectorSize)`.
    - `void Reset()`, `void SetCardinality(size_t n)`, `size_t size() const`.
    - `void Slice(const SelectionVector& sel, size_t count)`.
    - `Vector& data(size_t col)`, `const Vector& data(size_t col) const`.
  - `class ExpressionExecutor`:
    - `static Status Evaluate(const BoundExpr& expr, const DataChunk& chunk, Vector* out)`.
    - `static Result<size_t> Select(const BoundExpr& predicate, const DataChunk& chunk, SelectionVector* sel)` (selects only rows evaluating to `TRUE`, never `FALSE` or `NULL`).

- [ ] **Step 1: Write the failing test `tests/unit/vector_exec_test.cpp` (pinning Review Focus #2)**

```cpp
#include <gtest/gtest.h>
#include "binder/bound_expr.hpp"
#include "execution/data_chunk.hpp"
#include "execution/expression_executor.hpp"

using namespace rocksql;

TEST(VectorExecTest, ThreeValuedLogicAndNullPropagation) {
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{{TypeId::BOOLEAN}, {TypeId::BOOLEAN}}, 4);
  // Rows: (T, NULL), (F, NULL), (NULL, T), (NULL, F)
  chunk.data(0).SetValue(0, Value::MakeBool(true));   chunk.data(1).SetValue(0, Value::Null(TypeId::BOOLEAN));
  chunk.data(0).SetValue(1, Value::MakeBool(false));  chunk.data(1).SetValue(1, Value::Null(TypeId::BOOLEAN));
  chunk.data(0).SetValue(2, Value::Null(TypeId::BOOLEAN)); chunk.data(1).SetValue(2, Value::MakeBool(true));
  chunk.data(0).SetValue(3, Value::Null(TypeId::BOOLEAN)); chunk.data(1).SetValue(3, Value::MakeBool(false));
  chunk.SetCardinality(4);

  auto c0 = std::make_unique<BoundColumnRefExpr>(0, LogicalType{TypeId::BOOLEAN});
  auto c1 = std::make_unique<BoundColumnRefExpr>(1, LogicalType{TypeId::BOOLEAN});
  BoundBoolExpr and_expr(BoolOp::AND, std::move(c0), std::move(c1));

  Vector out({TypeId::BOOLEAN}, 4);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(and_expr, chunk, &out).ok());
  EXPECT_TRUE(out.GetValue(0).IsNull());        // T AND NULL = NULL
  EXPECT_EQ(out.GetValue(1).GetBool(), false);  // F AND NULL = FALSE
  EXPECT_TRUE(out.GetValue(2).IsNull());        // NULL AND T = NULL
  EXPECT_EQ(out.GetValue(3).GetBool(), false);  // NULL AND F = FALSE

  // Select excludes both FALSE and NULL
  BoundBoolExpr or_expr(
      BoolOp::OR,
      std::make_unique<BoundColumnRefExpr>(0, LogicalType{TypeId::BOOLEAN}),
      std::make_unique<BoundColumnRefExpr>(1, LogicalType{TypeId::BOOLEAN}));
  SelectionVector sel;
  auto matched = ExpressionExecutor::Select(or_expr, chunk, &sel);
  ASSERT_TRUE(matched.ok());
  ASSERT_EQ(matched.value(), 2u);  // rows 0 (T OR NULL) and 2 (NULL OR T)
  EXPECT_EQ(sel.get_index(0), 0u);
  EXPECT_EQ(sel.get_index(1), 2u);
}

TEST(VectorExecTest, OverflowAndDivisionByZeroAndDictionarySlice) {
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{{TypeId::INT4}}, 2);
  chunk.data(0).SetValue(0, Value::MakeInt4(INT32_MAX));
  chunk.data(0).SetValue(1, Value::MakeInt4(10));
  chunk.SetCardinality(2);

  BoundBinaryExpr add_overflow(
      BinaryOp::ADD, {TypeId::INT4},
      std::make_unique<BoundColumnRefExpr>(0, LogicalType{TypeId::INT4}),
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)));
  Vector out({TypeId::INT4}, 2);
  auto st = ExpressionExecutor::Evaluate(add_overflow, chunk, &out);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // Slice to row 1 only (10), then divide by 0 -> 22012
  SelectionVector sel{{1}};
  chunk.Slice(sel, 1);
  BoundBinaryExpr div_zero(
      BinaryOp::DIV, {TypeId::INT4},
      std::make_unique<BoundColumnRefExpr>(0, LogicalType{TypeId::INT4}),
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(0)));
  st = ExpressionExecutor::Evaluate(div_zero, chunk, &out);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::DIVISION_BY_ZERO);
}
```

- [ ] **Step 2: Run build to confirm test fails**

Run: `cmake --build --preset default --target vector_exec_test`
Expected: FAIL (missing `execution/vector.hpp`, `data_chunk.hpp`, `expression_executor.hpp`).

- [ ] **Step 3: Implement `ValidityMask`, `Vector`, `DataChunk`, and `ExpressionExecutor`**

Implement checked integer arithmetic (`__builtin_add_overflow`/`__builtin_sub_overflow`/`__builtin_mul_overflow`, plus `INT_MIN / -1` overflow guard returning `22003` and divisor `0` returning `22012`), full SQL 3-valued logic for `AND`/`OR`/`NOT`, `IS NULL`/`IS NOT NULL`, comparison ops (all M1 types, UTF-8 binary comparison for `TEXT`), and `Cast` delegating to `Value::CastTo`. Handle `FLAT`, `CONSTANT`, and `DICTIONARY` inputs uniformly.

- [ ] **Step 4: Run `vector_exec_test`**

Run: `cmake --build --preset default --target vector_exec_test && ctest --preset default -R vector_exec_test --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/execution/validity_mask.hpp src/execution/vector.* src/execution/data_chunk.* src/execution/expression_executor.* tests/unit/vector_exec_test.cpp
git commit -m "feat(execution): implement columnar Vector, DataChunk, SelectionVector, and ExpressionExecutor"
```

---

### Task 8: Push-Based Pipeline Operators & Embedded `Database` / `Session` API

**Files:**
- Create: `src/execution/operator.hpp`, `src/execution/pipeline.hpp`, `src/execution/pipeline.cpp`
- Create: `src/execution/operators/seq_scan.cpp`, `src/execution/operators/filter.cpp`, `src/execution/operators/projection.cpp`, `src/execution/operators/values.cpp`, `src/execution/operators/insert.cpp`
- Create: `src/server/database.hpp`, `src/server/database.cpp`, `src/server/session.hpp`, `src/server/session.cpp`
- Modify: `CMakeLists.txt` (add operator/server sources & `embedded_m1_test`)
- Test: `tests/integration/embedded_m1_test.cpp`

**Interfaces:**
- Consumes: `Catalog` (Task 4), `TxnManager`/`Transaction`/`TxnIterator` (Task 3), `Parser` (Task 5), `Binder`/`Planner` (Task 6), `Vector`/`DataChunk`/`ExpressionExecutor` (Task 7).
- Produces:
  - `enum class SourceResult { HAVE_MORE_OUTPUT, FINISHED }`, `OperatorResult { NEED_MORE_INPUT, FINISHED }`, `SinkResult { NEED_MORE_INPUT, FINISHED }`.
  - `class PhysicalSource`, `class PhysicalOperator`, `class PhysicalSink`, `class Pipeline` (`Status Execute()`).
  - `struct QueryResult { std::string command_tag; std::vector<ColumnSchema> columns; std::vector<std::vector<Value>> rows; uint64_t rows_affected = 0; }`.
  - `class Database`:
    - `static Result<std::unique_ptr<Database>> Open(const DbConfig& config)`.
    - `std::unique_ptr<Session> CreateSession()`.
  - `class Session`:
    - `Result<std::vector<QueryResult>> Execute(std::string_view sql)` (handles multi-statement SQL, DDL under exclusive `schema_lock_`, DML/queries under shared `schema_lock_` + auto-commit transaction).

- [ ] **Step 1: Write the failing integration test `tests/integration/embedded_m1_test.cpp` (pinning Review Focus #3 and #4)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

TEST(EmbeddedM1Test, MultiBatchScanEmptyFilterMiddleBatchAndRestartPersistence) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_embedded_m1_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg;
  cfg.data_dir = tmp.string();

  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    ASSERT_TRUE(sess->Execute("CREATE TABLE nums (k INT PRIMARY KEY, grp INT NOT NULL, label TEXT)").ok());
    // Insert 2,500 rows (> 2x STANDARD_VECTOR_SIZE) so middle batch [1024..2047] has grp=0
    for (int base = 0; base < 2500; base += 100) {
      std::string sql = "INSERT INTO nums VALUES ";
      for (int i = 0; i < 100; ++i) {
        int k = base + i;
        int grp = (k >= 1024 && k < 2048) ? 0 : 1;
        if (i > 0) sql += ",";
        sql += "(" + std::to_string(k) + "," + std::to_string(grp) + ",'row_" + std::to_string(k) + "')";
      }
      ASSERT_TRUE(sess->Execute(sql).ok());
    }

    // Review Focus #4: Filter eliminates 100% of middle chunk [1024..2047] but must still scan [2048..2499]
    auto res = sess->Execute("SELECT k, label FROM nums WHERE grp = 1 AND k >= 2498");
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 1u);
    ASSERT_EQ(res.value()[0].rows.size(), 2u);
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt4(), 2498);
    EXPECT_EQ(res.value()[0].rows[1][0].GetInt4(), 2499);

    // Constraint checks: NOT NULL -> 23502, Duplicate PK -> 23505
    auto nn = sess->Execute("INSERT INTO nums VALUES (9999, NULL, 'x')");
    EXPECT_FALSE(nn.ok());
    EXPECT_EQ(nn.status().sql_state(), SqlState::NOT_NULL_VIOLATION);

    auto dup = sess->Execute("INSERT INTO nums VALUES (0, 1, 'dup')");
    EXPECT_FALSE(dup.ok());
    EXPECT_EQ(dup.status().sql_state(), SqlState::UNIQUE_VIOLATION);

    // Hidden _rowid table across restart (Review Focus #3)
    ASSERT_TRUE(sess->Execute("CREATE TABLE log (msg TEXT)").ok());
    ASSERT_TRUE(sess->Execute("INSERT INTO log VALUES ('first')").ok());
  }

  // Restart and verify persisted data + no _rowid collision on new insert
  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();
    ASSERT_TRUE(sess->Execute("INSERT INTO log VALUES ('second')").ok());
    auto res = sess->Execute("SELECT msg FROM log");
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value()[0].rows.size(), 2u);
    EXPECT_EQ(res.value()[0].rows[0][0].GetText(), "first");
    EXPECT_EQ(res.value()[0].rows[1][0].GetText(), "second");
  }
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to confirm test fails**

Run: `cmake --build --preset default --target embedded_m1_test`
Expected: FAIL (missing operators & `server/database.hpp`).

- [ ] **Step 3: Implement push-based `Pipeline`, M1 operators, `Database`, and `Session`**

In `Pipeline::Execute()`: pull chunks from `source` until `FINISHED`; if any streaming `PhysicalOperator` reduces `out_chunk.size() == 0` (such as `PhysicalFilter` rejecting all rows in a chunk), `continue` to the next source chunk instead of stopping the pipeline. In `PhysicalInsert`: validate `NOT NULL` (`23502`), allocate hidden `_rowid` if needed, check `txn->Get(pk_key)` and `stmt_write_set_` for duplicate PK (`23505`), encode row and call `txn->BufferPut(..., WriteIntent::INSERT)`. In `Session::Execute`: parse SQL, loop over statements, acquire exclusive `schema_lock_` for `CREATE/DROP TABLE` and shared `schema_lock_` + auto-commit `Transaction` for `INSERT`/`SELECT`, populating PostgreSQL `command_tag` (`"CREATE TABLE"`, `"DROP TABLE"`, `"INSERT 0 N"`, `"SELECT N"`).

- [ ] **Step 4: Run `embedded_m1_test`**

Run: `cmake --build --preset default --target embedded_m1_test && ctest --preset default -R embedded_m1_test --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/execution/operator.hpp src/execution/pipeline.* src/execution/operators/ src/server/database.* src/server/session.* tests/integration/embedded_m1_test.cpp
git commit -m "feat(execution,server): implement vectorized push pipeline, M1 operators, and embedded Database/Session API"
```

---

### Task 9: PostgreSQL v3 Wire Protocol Server (`rocksql-server`) & Live `psql` E2E Test

**Files:**
- Create: `src/server/pg_wire.hpp`, `src/server/pg_wire.cpp`, `src/server/pg_server.hpp`, `src/server/pg_server.cpp`, `src/main.cpp`
- Modify: `CMakeLists.txt` (add `pg_wire`/`pg_server` sources, `rocksql-server` executable, `pg_wire_test`, and `psql_e2e_test`)
- Test: `tests/unit/pg_wire_test.cpp`, `tests/integration/psql_e2e_test.cpp`

**Interfaces:**
- Consumes: `Database`, `Session`, `QueryResult` (Task 8), `Status`, `LogicalType::PgOid()`, `Value::ToPgText()` (Task 1).
- Produces:
  - `class PgWire`:
    - `static Result<StartupPacket> ReadStartup(int fd)` (handles `SSLRequest` `80877103` -> replies `'N'` and loops to read `StartupMessage` v3.0 `196608`).
    - `static Status SendStartupOk(int fd, uint32_t backend_pid)` (`AuthenticationOk`, `ParameterStatus` pairs `server_version=16.0 (RockSQL)`, `client_encoding=UTF8`, `server_encoding=UTF8`, `DateStyle=ISO, MDY`, `TimeZone=UTC`, `standard_conforming_strings=on`, `BackendKeyData`, `ReadyForQuery('I')`).
    - `static Result<FrontendMessage> ReadMessage(int fd)` (`'Q'` SimpleQuery, `'X'` Terminate).
    - `static Status SendQueryResult(int fd, const QueryResult& res)` (`RowDescription 'T'`, `DataRow 'D'` with `-1` for NULL, `CommandComplete 'C'`).
    - `static Status SendEmptyQueryResponse(int fd)` (`'I'`).
    - `static Status SendErrorResponse(int fd, const Status& err)` (`'E'` with `S=ERROR`, `C=<5-char SQLSTATE>`, `M=<msg>`).
    - `static Status SendReadyForQuery(int fd, char txn_status)` (`'Z'`).
  - `class PgServer`:
    - `PgServer(Database* db, std::string host, uint16_t port)` (supports `port = 0` for ephemeral test port via `uint16_t bound_port() const`).
    - `Status Start()`, `void Stop()` (clean thread-per-connection shutdown).
  - CLI executable `rocksql-server` supporting `--host`, `--port` (default `15432`), `--data-dir` (default `./rocksql_data`).

- [ ] **Step 1: Write failing tests `tests/unit/pg_wire_test.cpp` and `tests/integration/psql_e2e_test.cpp` (pinning Review Focus #5)**

```cpp
// tests/unit/pg_wire_test.cpp
#include <gtest/gtest.h>
#include <sys/socket.h>
#include <unistd.h>
#include "server/pg_wire.hpp"

using namespace rocksql;

TEST(PgWireTest, SslRequestRejectedCleanlyAndStartupAccepted) {
  int fds[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);

  // Client sends SSLRequest (len=8, code=80877103), then StartupMessage (v3.0, user=test)
  uint8_t ssl_req[8] = {0, 0, 0, 8, 0x04, 0xd2, 0x16, 0x2f};
  ASSERT_EQ(write(fds[0], ssl_req, sizeof(ssl_req)), 8);

  // StartupMessage: len=23, proto=196608, "user\0test\0\0"
  const char payload[] = "user\0test\0";
  uint32_t total = htonl(8 + sizeof(payload));
  uint32_t proto = htonl(196608);
  ASSERT_EQ(write(fds[0], &total, 4), 4);
  ASSERT_EQ(write(fds[0], &proto, 4), 4);
  ASSERT_EQ(write(fds[0], payload, sizeof(payload)), static_cast<ssize_t>(sizeof(payload)));

  auto startup = PgWire::ReadStartup(fds[1]);
  ASSERT_TRUE(startup.ok());
  EXPECT_EQ(startup.value().user, "test");

  char ssl_reply = 0;
  ASSERT_EQ(read(fds[0], &ssl_reply, 1), 1);
  EXPECT_EQ(ssl_reply, 'N');
  close(fds[0]);
  close(fds[1]);
}
```

```cpp
// tests/integration/psql_e2e_test.cpp
#include <gtest/gtest.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include "server/database.hpp"
#include "server/pg_server.hpp"

using namespace rocksql;

// Helper runs local psql (postgresql@18) against host:port and captures stdout + exit code
static std::pair<int, std::string> RunPsql(uint16_t port, const std::string& sql);

TEST(PsqlE2ETest, FullLifecycleMultiStatementErrorsAndRestart) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_psql_e2e";
  std::filesystem::remove_all(tmp);
  DbConfig cfg;
  cfg.data_dir = tmp.string();

  // Phase 1: create, insert, multi-statement select, empty query, error recovery
  {
    auto db = Database::Open(cfg).value();
    PgServer srv(db.get(), "127.0.0.1", 0);
    ASSERT_TRUE(srv.Start().ok());
    uint16_t port = srv.bound_port();

    auto [rc1, out1] = RunPsql(port,
        "CREATE TABLE users (id INT PRIMARY KEY, name TEXT);"
        "INSERT INTO users VALUES (1, 'alice'), (2, NULL);"
        "; "
        "SELECT id, name FROM users WHERE id = 1;"
        "SELECT id FROM users WHERE name IS NULL;");
    EXPECT_EQ(rc1, 0) << out1;
    EXPECT_NE(out1.find("1|alice"), std::string::npos);
    EXPECT_NE(out1.find("2"), std::string::npos);

    // Invalid SQL returns error without dropping session; next query in same session succeeds
    auto [rc2, out2] = RunPsql(port, "SELECT nonexistent FROM users;\nSELECT 42;");
    EXPECT_NE(out2.find("42"), std::string::npos);
    srv.Stop();
  }

  // Phase 2: restart server on same data_dir and verify persistence via psql
  {
    auto db = Database::Open(cfg).value();
    PgServer srv(db.get(), "127.0.0.1", 0);
    ASSERT_TRUE(srv.Start().ok());
    auto [rc, out] = RunPsql(srv.bound_port(), "SELECT id, name FROM users WHERE id = 1;");
    EXPECT_EQ(rc, 0) << out;
    EXPECT_NE(out.find("1|alice"), std::string::npos);
    srv.Stop();
  }
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to confirm tests fail**

Run: `cmake --build --preset default --target pg_wire_test psql_e2e_test`
Expected: FAIL (missing `pg_wire.hpp`, `pg_server.hpp`).

- [ ] **Step 3: Implement `PgWire`, `PgServer`, and `src/main.cpp`**

Implement `PgWire` using big-endian network framing (`htonl`/`ntohl`, exact loop reads/writes handling partial TCP reads and `EINTR`). Implement `PgServer` using POSIX `socket`/`bind`/`listen`/`poll` (short poll timeout checking `stop_flag_` so `Stop()` exits cleanly without hanging) and detached/joined per-connection threads running a `Session` loop until `'X'` or EOF. Handle `psql` startup probe queries cleanly if any appear (or return `EmptyQueryResponse` for empty strings). Implement `src/main.cpp` parsing `--host`, `--port` (default `15432`), `--data-dir` (default `./rocksql_data`) and handling `SIGINT`/`SIGTERM` for clean RocksDB shutdown. In `psql_e2e_test.cpp`, locate `psql` via `PATH` or `/opt/homebrew/opt/postgresql@18/bin/psql` and invoke with `-h 127.0.0.1 -p <port> -At -F '|'`.

- [ ] **Step 4: Build entire project and run full Milestone 1 test suite**

Run: `cmake --build --preset default && ctest --preset default --output-on-failure`
Expected: PASS — all 10 test suites (`common_test`, `storage_codec_test`, `txn_m1_test`, `catalog_test`, `parser_test`, `binder_planner_test`, `vector_exec_test`, `embedded_m1_test`, `pg_wire_test`, `psql_e2e_test`) pass, and `rocksql-server` binary is built.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/server/pg_wire.* src/server/pg_server.* src/main.cpp tests/unit/pg_wire_test.cpp tests/integration/psql_e2e_test.cpp
git commit -m "feat(server): implement PostgreSQL v3 wire protocol server and psql E2E tests"
```

---

## Next Plans (After Milestone 1 Passes)

Once Milestone 1 is implemented, verified via `ctest` and interactive `psql`, and reviewed:
- **Plan 2 (`m2-mvcc-indexes-dml.md`)**: Explicit `BEGIN`/`COMMIT`/`ROLLBACK`, First-Committer-Wins `40001` & concurrent duplicate `23505` validation, background MVCC GC + `VACUUM`, `CREATE/DROP [UNIQUE] INDEX` with backfill, `PhysicalIndexScan` (PK & secondary + covering index), `UPDATE`/`DELETE`, `EXPLAIN`.
- **Plan 3 (`m3-pipelines-optimizer-slt.md`)**: Multi-pipeline DAG (`PipelineBuilder`), `HashJoin`, `NestedLoopJoin`, `HashAgg`, `Sort`, `Limit`, `Distinct`, full RBO + `ANALYZE` stats + DP join ordering CBO, `EXPLAIN ANALYZE`, `NUMERIC`/`DATE`/`TIMESTAMP`, `sqllogictest` runner.
- **Plan 4 (`m4-pg-ecosystem.md`)**: Extended Query Protocol, subqueries/CTEs, virtual `pg_catalog` views (`\dt`, `\d`).
