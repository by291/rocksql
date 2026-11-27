# RockSQL Milestone 3 (Modern Query Execution, Optimizer & Verification) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade RockSQL into a full relational query engine with push-based multi-pipeline DAG execution (`HashJoin`, `NestedLoopJoin`, `HashAgg`, `Sort`, `Limit`, `Distinct`), a complete RBO + statistics-driven lightweight CBO (`ANALYZE`, selectivity & access-path costing, DP join ordering), `EXPLAIN ANALYZE`, extended PostgreSQL types & expressions (`NUMERIC(p,s)`, `DATE`, `TIMESTAMP`, `LIKE`/`ILIKE`, `CASE WHEN`, `COALESCE`, `NULLIF`, `||`, `IS [NOT] DISTINCT FROM`), and an embedded `sqllogictest` regression suite.

**Architecture:** Extends M1/M2's layered C++20 engine while preserving every existing contract. Adds `NUMERIC`/`DATE`/`TIMESTAMP` across `LogicalType`, `Value`, `KeyCodec`, `RowCodec`, `Catalog`, and `Vector`; expands `Parser` and `Binder` for multi-table joins, `GROUP BY`/`HAVING`, `ORDER BY`, `LIMIT`/`OFFSET`, `DISTINCT`, `ANALYZE`, and `EXPLAIN ANALYZE`; introduces `src/optimizer/` (full RBO + `TableStats` selectivity/costing + Selinger subset-DP join ordering); generalizes `execution/pipeline` into a topological multi-pipeline `PipelineExecutor` with per-node telemetry; and verifies SQL correctness with both live `psql` / PostgreSQL 18 parity tests and a curated `.test` `sqllogictest` suite.

**Tech Stack:** C++20, CMake + Ninja, vcpkg manifest mode (`rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `gtest`), POSIX TCP sockets, local `psql` (PostgreSQL 18).

**Spec:** `docs/superpowers/specs/2026-11-26-rocksql-design.md`

---

## Global Constraints

- Language: portable C++20 compiled with `-Wall -Wextra -Wpedantic` (0 warnings); no raw exceptions crossing engine module boundaries.
- Dependencies: existing vcpkg manifest only (`rocksdb`, `libpg-query`, `nlohmann-json`, `spdlog`, `gtest`); no new external dependencies.
- Extended type representations & PG OIDs (Spec §6.1, §7.2, §13.2):
  - `NUMERIC(p, s)` / `DECIMAL(p, s)`: `__int128` scaled by `10^s`, `1 <= p <= 38`, `0 <= s <= p` (default bare `NUMERIC` -> `(18, 6)`), PG OID `1700`.
  - `DATE`: `int32_t` days since PostgreSQL epoch `2000-01-01`, ISO `YYYY-MM-DD`, PG OID `1082`.
  - `TIMESTAMP` (`TIMESTAMP WITHOUT TIME ZONE`): `int64_t` microseconds since `2000-01-01 00:00:00`, ISO `YYYY-MM-DD HH:MM:SS[.ffffff]`, PG OID `1114`.
  - Widening numeric promotion lattice: `INT4 -> INT8 -> NUMERIC -> FLOAT8`.
- Execution & Storage:
  - `kStandardVectorSize = 1024`; in-memory blocking operators for M3 (no external spill-to-disk); UTF-8 binary (`C`) collation.
  - Table stats persisted in `cf_meta` under `"stats:<table_id>"` JSON and cached in `CatalogCache`.
  - `sqllogictest` suites are newly authored / selectively adapted `.test` files scoped strictly to M1–M3 SQL features (Spec §14, §16: `UNION`/`INTERSECT`/`EXCEPT`, `COUNT(DISTINCT)`, `DEFAULT`/`CHECK`/`FOREIGN KEY`, subqueries/CTEs remain M4+).
- User coding style mandate: clean, readable C++20 code with **logical blank lines** separating conceptual blocks and **rich, thorough explanatory comments**.

## Review Focus

1. **`NUMERIC(p,s)` exact precision/overflow & `DATE`/`TIMESTAMP` calendar boundaries:** Exact `NUMERIC(10,2)` arithmetic (`0.10 + 0.20 == 0.30`), precision overflow returning `22003`, MemComparable ASC/DESC key ordering across negative/zero/positive `NUMERIC`, and leap-year calendar validation (`2000-02-29` valid, `2023-02-29` rejected with `22007`/`22P02`). (Pinned in Tasks 1 & 2.)
2. **Outer-join NULL semantics & predicate pushdown soundness:** `NULL = NULL` never joins; `WHERE right.col IS NULL` above a `LEFT JOIN` MUST NOT be pushed below the join; `WHERE left.col = 5` pushes safely into the left side; `RIGHT`/`FULL` `HashJoin` emits unmatched build rows with NULL-padded probe columns. (Pinned in Tasks 5 & 7.)
3. **Ungrouped vs grouped aggregation & `NULL` grouping:** `SELECT COUNT(*), SUM(x), AVG(x), MIN(x), MAX(x) FROM empty_t` emits **1 row** `(0, NULL, NULL, NULL, NULL)`, whereas `SELECT g, COUNT(*) FROM empty_t GROUP BY g` emits **0 rows**; multiple `NULL` group keys collapse into one group; `HAVING` filters post-aggregation groups. (Pinned in Task 6.)
4. **CBO access-path & DP join-ordering decisions after `ANALYZE`:** Low-selectivity predicates (~80% of rows) select `SeqScan` over non-covering `IndexScan`; high-selectivity predicates select `IndexScan`; 3-table inner joins orient smaller relations as `HashJoin` build sides in `EXPLAIN`. (Pinned in Tasks 4 & 5.)
5. **Multi-batch (>1024 rows) blocking execution & `EXPLAIN ANALYZE` telemetry:** Multi-batch joins, sorts, hash aggregations, `DISTINCT`, `LIMIT`/`OFFSET` (including `OFFSET > row_count`), and `EXPLAIN ANALYZE` actual row counts match PostgreSQL 18 exactly. (Pinned in Tasks 6, 7, 8, and 9.)

---

## File Map (Milestone 3)

| Module | Files Created / Modified | Responsibility |
|---|---|---|
| `src/common/` | Modify: `status.hpp`, `type.hpp`, `value.hpp/.cpp` | Add `42702`, `42803`, `22007`; add `NUMERIC(p,s)`, `DATE`, `TIMESTAMP` types, exact `__int128` arithmetic helpers, ISO calendar parsing/formatting |
| `src/storage/` | Modify: `key_codec.hpp/.cpp`, `row_codec.cpp` | MemComparable ASC/DESC encoding & RowCodec serialization for `NUMERIC`, `DATE`, `TIMESTAMP` |
| `src/catalog/` | Modify: `catalog_types.hpp`, `catalog.hpp/.cpp` | Persist `ColumnDef` `precision`/`scale`; add `ColumnStats`/`TableStats`, `"stats:<table_id>"` persistence, `UpdateTableStats`/`GetTableStats` |
| `src/parser/` | Modify: `ast.hpp`, `parser.cpp` | Parse joins, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`/`OFFSET`, `DISTINCT`, `ANALYZE`, `EXPLAIN ANALYZE`, `LIKE`/`ILIKE`, `CASE`, `COALESCE`, `NULLIF`, `||`, `IS [NOT] DISTINCT FROM`, scalar & aggregate `FuncCall` |
| `src/binder/` | Modify: `bound_expr.hpp`, `bound_stmt.hpp`, `binder.cpp` | Bind M3 expressions, multi-table join scopes (`42702`), aggregates & PG `GROUP BY` validation (`42803`), `HAVING`, `ORDER BY` (aliases/ordinals), `LIMIT`/`OFFSET`, `DISTINCT`, `ANALYZE`, `EXPLAIN ANALYZE` |
| `src/planner/` | Modify: `logical_plan.hpp`, `physical_plan.hpp`, `planner.hpp/.cpp`, `explain.hpp/.cpp` | Add `Join`, `Aggregate`, `Sort`, `Limit`, `Distinct` logical & physical nodes; `EXPLAIN` (cost/rows) & `EXPLAIN ANALYZE` (actual rows/ms) formatting |
| `src/optimizer/` | Create: `optimizer.hpp`, `rbo.cpp`, `cost_model.hpp/.cpp`, `join_order.cpp` | Predicate pushdown across joins, cross-to-HashJoin, multi-table column pruning, selectivity/access-path costing, Selinger DP join ordering (`<= 8` tables + greedy fallback) |
| `src/execution/` | Modify: `vector.hpp/.cpp`, `expression_executor.cpp`, `operator.hpp`, `pipeline.hpp/.cpp`; Create: `operators/{limit,sort,distinct,hash_agg,hash_join,nested_loop_join}.cpp` | Vectorized `NUMERIC`/`DATE`/`TIMESTAMP` & M3 expressions; multi-pipeline DAG `PipelineExecutor` + telemetry; `Limit`, `Sort`, `Distinct`, `HashAgg`, `HashJoin`, `NestedLoopJoin` |
| `src/server/` | Modify: `pg_wire.cpp`, `session.cpp` | PG wire type sizes for new OIDs; `ANALYZE` & `EXPLAIN ANALYZE` execution; multi-pipeline `PipelineExecutor` invocation |
| `tests/` | Create: `unit/{m3_types_codec,m3_expressions,m3_parser_binder,m3_stats_analyze,m3_optimizer}_test.cpp`, `integration/{m3_agg_sort_limit,m3_join_exec,psql_m3_e2e}_test.cpp`, `sqllogictest/{slt_runner.hpp,slt_runner.cpp,slt_test.cpp,suites/*.test}` | Unit, optimizer, multi-batch execution, live `psql` + PG18 parity, and `sqllogictest` suites |

---

### Task 1: Extended Types (`NUMERIC(p,s)`, `DATE`, `TIMESTAMP`) across Core, Storage, Catalog & Vector

**Files:**
- Modify: `src/common/status.hpp` (add `AMBIGUOUS_COLUMN="42702"`, `GROUPING_ERROR="42803"`, `INVALID_DATETIME_FORMAT="22007"`)
- Modify: `src/common/type.hpp`, `src/common/value.hpp`, `src/common/value.cpp`
- Modify: `src/storage/key_codec.hpp`, `src/storage/key_codec.cpp`, `src/storage/row_codec.cpp`
- Modify: `src/catalog/catalog.cpp` (serialize/deserialize `precision` & `scale` in `ColumnDef` JSON, backward-compatible with M1/M2 JSON)
- Modify: `src/execution/vector.hpp`, `src/execution/vector.cpp`
- Modify: `src/server/pg_wire.cpp` (`TypeSizeForOid` for `1082`->4, `1114`->8, `1700`->-1)
- Modify: `CMakeLists.txt` (register `m3_types_codec_test`)
- Test: `tests/unit/m3_types_codec_test.cpp`

**Interfaces:**
- Consumes: M1/M2 `TypeId`, `LogicalType`, `Value`, `KeyCodec`, `RowCodec`, `Catalog`, `Vector`, `PgWire`.
- Produces:
  - `TypeId` additions: `NUMERIC`, `DATE`, `TIMESTAMP`.
  - `LogicalType`: keeps aggregate initialization (`LogicalType{TypeId::INT4}` unchanged!) with defaulted fields `uint8_t precision = 0; uint8_t scale = 0;`, plus `static constexpr LogicalType Numeric(uint8_t p = 18, uint8_t s = 6)`.
    - `PgOid()`: `DATE -> 1082`, `TIMESTAMP -> 1114`, `NUMERIC -> 1700`.
    - `IsNumeric()`: includes `TypeId::NUMERIC`.
    - `CommonSuperType(a, b)`: `INT4 -> INT8 -> NUMERIC -> FLOAT8`; combining two `NUMERIC(p1,s1)` and `NUMERIC(p2,s2)` yields `NUMERIC(min(38, max(p1-s1, p2-s2) + max(s1, s2)), max(s1, s2))`.
  - `Value`:
    - `using Int128 = __int128;` (portable typedef; `Value::Variant` includes `Int128` for `NUMERIC` alongside `int32_t` for `DATE` and `int64_t` for `TIMESTAMP` — differentiated via `type_.id`!).
    - Factories & accessors: `Value::MakeNumeric(Int128 scaled, uint8_t precision, uint8_t scale)`, `GetNumeric() const -> Int128`; `Value::MakeDate(int32_t pg_days)`, `GetDate() const -> int32_t`; `Value::MakeTimestamp(int64_t pg_usecs)`, `GetTimestamp() const -> int64_t`.
    - `ToPgText()`, `ParseFromText(LogicalType, std::string_view)`, `CastTo(LogicalType)` for `NUMERIC(p,s)`, `DATE` (ISO `YYYY-MM-DD`, PG epoch `2000-01-01 = 0`, leap-year checked -> `22007`), `TIMESTAMP` (`YYYY-MM-DD HH:MM:SS[.ffffff]` or `YYYY-MM-DDTHH:MM:SS`, `DATE -> TIMESTAMP` cast at `00:00:00`, `TIMESTAMP -> DATE` truncating time).
  - `KeyCodec`: `EncodeValueAsc`/`DecodeValueAsc` (and `Desc`) support `NUMERIC` (16-byte sign-bit-flipped BE `__int128` — note `DecodeValueAsc(LogicalType, cursor)` overload preserves `(precision, scale)`!), `DATE` (4-byte sign-flipped BE), `TIMESTAMP` (8-byte sign-flipped BE).
  - `RowCodec`: encodes/decodes 16-byte `NUMERIC`, 4-byte `DATE`, 8-byte `TIMESTAMP`.
  - `Vector`: `VectorBuffer::PayloadStorage` includes `std::vector<__int128>` (`NUMERIC`), reusing `int32_t` (`DATE`) and `int64_t` (`TIMESTAMP`) cleanly; `GetNumeric`/`SetNumeric`, `GetDate`/`SetDate`, `GetTimestamp`/`SetTimestamp`.

- [ ] **Step 1: Write the failing test `tests/unit/m3_types_codec_test.cpp` (pinning Review Focus #1)**

```cpp
#include <gtest/gtest.h>
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/vector.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

using namespace rocksql;

TEST(M3TypesCodecTest, NumericParsingFormattingCastsAndMemComparableOrder) {
  auto t = LogicalType::Numeric(10, 2);
  EXPECT_EQ(t.PgOid(), 1700u);

  auto a = Value::ParseFromText(t, "-100.50");
  auto b = Value::ParseFromText(t, "0.00");
  auto c = Value::ParseFromText(t, "0.30");
  auto d = Value::ParseFromText(t, "99999999.99");
  ASSERT_TRUE(a.ok() && b.ok() && c.ok() && d.ok());
  EXPECT_EQ(a.value().ToPgText(), "-100.50");
  EXPECT_EQ(c.value().ToPgText(), "0.30");

  // Precision overflow -> 22003
  auto ov = Value::ParseFromText(LogicalType::Numeric(4, 2), "100.00");
  EXPECT_FALSE(ov.ok());
  EXPECT_EQ(ov.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // MemComparable ASC ordering: -100.50 < 0.00 < 0.30 < 99999999.99
  std::vector<Value> vals = {a.value(), b.value(), c.value(), d.value()};
  std::vector<std::string> enc;
  for (const auto& v : vals) {
    std::string s;
    KeyCodec::EncodeValueAsc(v, &s);
    enc.push_back(s);
    std::string_view cur = s;
    auto dec = KeyCodec::DecodeValueAsc(t, &cur);
    ASSERT_TRUE(dec.ok());
    EXPECT_EQ(dec.value().ToPgText(), v.ToPgText());
  }
  for (size_t i = 0; i + 1 < enc.size(); ++i) EXPECT_LT(enc[i], enc[i + 1]);
}

TEST(M3TypesCodecTest, DateAndTimestampCalendarValidationAndRowVectorRoundTrip) {
  auto d_leap = Value::ParseFromText(LogicalType{TypeId::DATE}, "2000-02-29");
  ASSERT_TRUE(d_leap.ok());
  EXPECT_EQ(d_leap.value().ToPgText(), "2000-02-29");

  auto d_bad = Value::ParseFromText(LogicalType{TypeId::DATE}, "2023-02-29");
  EXPECT_FALSE(d_bad.ok());
  EXPECT_EQ(d_bad.status().sql_state(), SqlState::INVALID_DATETIME_FORMAT);

  auto ts = Value::ParseFromText(LogicalType{TypeId::TIMESTAMP}, "2026-11-27 19:03:19.123456");
  ASSERT_TRUE(ts.ok());
  EXPECT_EQ(ts.value().ToPgText(), "2026-11-27 19:03:19.123456");

  // RowCodec + Vector round-trip across all 3 new types
  std::vector<LogicalType> schema = {LogicalType::Numeric(10, 2), {TypeId::DATE}, {TypeId::TIMESTAMP}};
  auto num = Value::ParseFromText(schema[0], "12.34").value();
  std::vector<Value> row = {num, d_leap.value(), ts.value()};
  auto encoded = RowCodec::EncodeLiveRow(1, row);
  auto decoded = RowCodec::DecodeRow(encoded, schema, std::vector<uint32_t>{0, 1, 2});
  ASSERT_TRUE(decoded.ok());
  EXPECT_EQ(decoded.value()[0].ToPgText(), "12.34");
  EXPECT_EQ(decoded.value()[1].ToPgText(), "2000-02-29");
  EXPECT_EQ(decoded.value()[2].ToPgText(), "2026-11-27 19:03:19.123456");

  Vector v_num(schema[0], 4);
  v_num.SetValue(0, num);
  EXPECT_EQ(v_num.GetValue(0).ToPgText(), "12.34");
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m3_types_codec_test`
Expected: FAIL (missing `NUMERIC`, `DATE`, `TIMESTAMP`).

- [ ] **Step 3: Implement `NUMERIC(p,s)`, `DATE`, and `TIMESTAMP` across Core, Storage, Catalog, Vector & PgWire**

Use Howard Hinnant's civil-from-days / days-from-civil O(1) calendar formulas (offset by `10957` days between Unix `1970-01-01` and PG `2000-01-01`) with strict month/day/leap-year range checks returning `22007`. For `NUMERIC(p,s)`, implement checked `__int128` power-of-10 scaling and round-half-away-from-zero when reducing scale, validating `abs(scaled) < 10^p` (returning `22003` on overflow). Add `KeyCodec::DecodeValueAsc(LogicalType, cursor)` and `DecodeValueDesc(LogicalType, cursor)` (plus `DecodeIndexEntry` / `DecodeTablePkValues` overloads accepting `std::span<const LogicalType>` so `NUMERIC(p,s)` preserves `precision`/`scale` in index scans!). Update exhaustive `TypeId` switches cleanly across the codebase.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (17/17 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/common/ src/storage/ src/catalog/ src/execution/vector.* src/server/pg_wire.cpp src/binder/ src/planner/ src/execution/expression_executor.cpp src/execution/operators/ tests/unit/m3_types_codec_test.cpp
git commit -m "feat(types): add NUMERIC(p,s), DATE, and TIMESTAMP across Value, KeyCodec, RowCodec, Catalog, and Vector"
```

---

### Task 2: M3 Scalar Expressions (`LIKE`/`ILIKE`, `CASE`, `COALESCE`, `NULLIF`, `||`, `IS [NOT] DISTINCT FROM`, Built-ins)

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parser.cpp`
- Modify: `src/binder/bound_expr.hpp`, `src/binder/binder.cpp`
- Modify: `src/planner/planner.cpp`, `src/planner/explain.cpp`
- Modify: `src/execution/expression_executor.cpp`
- Modify: `CMakeLists.txt` (register `m3_expressions_test`)
- Test: `tests/unit/m3_expressions_test.cpp`

**Interfaces:**
- Consumes: Task 1 extended types (`NUMERIC`, `DATE`, `TIMESTAMP`), M1/M2 `Parser`, `Binder`, `Planner`, `ExpressionExecutor`.
- Produces:
  - Parser supports `NUMERIC`/`DECIMAL[(p[,s])]`, `DATE`, `TIMESTAMP` type names in `CREATE TABLE` and `CAST`/`::`, plus:
    - `LIKE`, `NOT LIKE`, `ILIKE`, `NOT ILIKE` (`AEXPR_LIKE`, `AEXPR_ILIKE`)
    - `IS DISTINCT FROM`, `IS NOT DISTINCT FROM` (`AEXPR_DISTINCT`, `AEXPR_NOT_DISTINCT`)
    - `||` string concatenation (`BinaryOp::CONCAT`)
    - `CASE [arg] WHEN cond THEN res ... [ELSE default] END` (`CaseExpr`)
    - `COALESCE(a, b, ...)` (`CoalesceExpr`), `NULLIF(a, b)` (`A_Expr` / `FuncCall`)
    - Scalar `FuncCall`: `ABS(x)`, `LOWER(s)`, `UPPER(s)`, `LENGTH(s)` / `CHAR_LENGTH(s)`.
  - `BoundExprKind` additions: `CASE` (`BoundCaseExpr { std::vector<BoundCaseWhen { cond, result }> whens; std::unique_ptr<BoundExpr> else_expr; }`), `COALESCE` (`BoundCoalesceExpr { std::vector<std::unique_ptr<BoundExpr>> args; }`), `SCALAR_FUNC` (`BoundScalarFuncExpr { ScalarFuncKind func; std::vector<std::unique_ptr<BoundExpr>> args; }`); `BinaryOp` additions: `CONCAT`, `LIKE`, `ILIKE`, `IS_DISTINCT_FROM`, `IS_NOT_DISTINCT_FROM`.
  - `ExpressionExecutor` + `Planner` constant folding:
    - Exact checked `NUMERIC(p,s)` arithmetic (`+`, `-`, `*`, `/`, unary `-`), comparisons, and casts (`INT4`/`INT8` -> `NUMERIC` -> `FLOAT8`, `TEXT` <-> `NUMERIC`).
    - `DATE`/`TIMESTAMP` comparisons (`=`, `<>`, `<`, `<=`, `>`, `>=`), `DATE + INT4 -> DATE`, `DATE - DATE -> INT4`.
    - `LIKE`/`ILIKE` wildcard matching (`%`, `_`, `\` escape; linear-time iterative DP/two-pointer matcher — no exponential regex backtracking!).
    - `CASE WHEN` (desugar simple `CASE x WHEN v` cleanly in Binder into searched `CASE WHEN x = v`!), `COALESCE`, `NULLIF` (desugared to `CASE WHEN a = b THEN NULL ELSE a END`!), `IS [NOT] DISTINCT FROM` (returns non-NULL `BOOLEAN`: `NULL IS NOT DISTINCT FROM NULL` -> `TRUE`!).

- [ ] **Step 1: Write the failing test `tests/unit/m3_expressions_test.cpp` (pinning Review Focus #1 arithmetic)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

TEST(M3ExpressionsTest, NumericExactArithmeticCaseCoalesceLikeDistinctAndBuiltins) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m3_expr_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg; cfg.data_dir = tmp.string(); cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE prod (id INT PRIMARY KEY, price NUMERIC(10,2), name TEXT, d DATE)").ok());
  ASSERT_TRUE(s->Execute(
      "INSERT INTO prod VALUES "
      "(1, '0.10', 'Apple Pie', '2026-01-15'), "
      "(2, '0.20', NULL, '2026-02-28'), "
      "(3, '10.50', 'apricot_jam', '2026-03-01')").ok());

  // Exact NUMERIC(10,2) addition: 0.10 + 0.20 = 0.30 (no binary float drift)
  auto r1 = s->Execute("SELECT (0.10::NUMERIC(10,2) + 0.20::NUMERIC(10,2))::TEXT").value()[0];
  EXPECT_EQ(r1.rows[0][0].GetText(), "0.30");

  // CASE WHEN, COALESCE, NULLIF, ||, LOWER/UPPER/LENGTH, ABS, LIKE/ILIKE, IS NOT DISTINCT FROM
  auto r2 = s->Execute(
      "SELECT id, "
      "  CASE WHEN price > 1.00::NUMERIC(10,2) THEN 'high' ELSE 'low' END, "
      "  COALESCE(name, 'unknown'), "
      "  LOWER(COALESCE(name, 'NONE')) || '!' "
      "FROM prod "
      "WHERE name ILIKE 'ap%' OR name IS NOT DISTINCT FROM NULL").value()[0];
  ASSERT_EQ(r2.rows.size(), 3u);
  EXPECT_EQ(r2.rows[0][1].GetText(), "low");
  EXPECT_EQ(r2.rows[1][2].GetText(), "unknown");
  EXPECT_EQ(r2.rows[2][3].GetText(), "apricot_jam!");

  auto r3 = s->Execute("SELECT ABS(-7), LENGTH('hello'), NULLIF(5, 5), NULLIF(5, 6), '2026-03-01'::DATE - '2026-02-28'::DATE").value()[0];
  EXPECT_EQ(r3.rows[0][0].GetInt4(), 7);
  EXPECT_EQ(r3.rows[0][1].GetInt4(), 5);
  EXPECT_TRUE(r3.rows[0][2].IsNull());
  EXPECT_EQ(r3.rows[0][3].GetInt4(), 5);
  EXPECT_EQ(r3.rows[0][4].GetInt4(), 1);

  db.reset();
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m3_expressions_test`
Expected: FAIL (parser/binder/executor reject `NUMERIC`, `LIKE`, `CASE`, `COALESCE`, `ABS`, etc.).

- [ ] **Step 3: Implement M3 scalar expressions across Parser, Binder, Planner & ExpressionExecutor**

Use a linear-time two-pointer `MatchLike(std::string_view text, std::string_view pattern, bool case_insensitive)` algorithm (supporting `%`, `_`, and `\` escape). In `NUMERIC` arithmetic: align scales for `+`/`-`, multiply into checked `__int128` (`__builtin_mul_overflow` or 128-bit overflow guard) for `*`, scale dividend by `10^result_scale` before division for `/` (checking div-by-zero -> `22012`), and enforce result precision (`22003`). Handle `CASE WHEN` short-circuiting per-row cleanly so untaken branches (e.g., `CASE WHEN x = 0 THEN 0 ELSE 10 / x END`) never trigger `22012` on skipped rows!

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (18/18 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/parser/ src/binder/ src/planner/ src/execution/expression_executor.cpp tests/unit/m3_expressions_test.cpp
git commit -m "feat(expr): implement NUMERIC/DATE/TIMESTAMP ops, LIKE/ILIKE, CASE, COALESCE, NULLIF, and built-ins"
```

---

### Task 3: Multi-Table Joins, `GROUP BY`/`HAVING`, `ORDER BY`, `LIMIT`/`OFFSET`, `DISTINCT`, `ANALYZE`, `EXPLAIN ANALYZE` in Parser & Binder

**Files:**
- Modify: `src/parser/ast.hpp`, `src/parser/parser.cpp`
- Modify: `src/binder/bound_expr.hpp`, `src/binder/bound_stmt.hpp`, `src/binder/binder.cpp`
- Modify: `src/planner/planner.cpp` (exhaustive `BoundStmtKind` / `BoundExprKind` guards pending Tasks 4–5)
- Modify: `CMakeLists.txt` (register `m3_parser_binder_test`)
- Test: `tests/unit/m3_parser_binder_test.cpp`

**Interfaces:**
- Consumes: M2 `Parser` & `Binder`, `Catalog`, Task 1–2 `BoundExpr`.
- Produces:
  - `enum class JoinType { INNER, LEFT, RIGHT, FULL, CROSS };`
  - `enum class AggFuncKind { COUNT_STAR, COUNT, SUM, AVG, MIN, MAX };`
  - `ast::TableExpr` hierarchy (`TableRef`, `JoinTableExpr { JoinType; left; right; condition; using_cols; }`), `ast::OrderByItem { expr; is_desc; nulls_first (optional); }`, `ast::AggFuncExpr` (or `FuncCallExpr` resolved by Binder into `BoundAggExpr`), `ast::SelectStmt` extended with `from_list` (comma-joined `TableExpr`s), `distinct`, `group_by`, `having`, `order_by`, `limit`, `offset`; `ast::AnalyzeStmt { std::optional<TableRef> table; }`; `ast::ExplainStmt::analyze` (`bool`).
  - `BoundExprKind::AGGREGATE` (`BoundAggExpr { AggFuncKind func; std::unique_ptr<BoundExpr> arg; /*nullptr for COUNT(*)*/ }`) — return types per PostgreSQL: `COUNT* -> INT8`, `SUM(INT4) -> INT8`, `SUM(INT8) -> NUMERIC(38,0)` or `INT8` (let's match PG or pragmatic: `SUM(INT4)->INT8`, `SUM(INT8)->INT8`, `SUM(NUMERIC)->NUMERIC(38,s)`, `SUM(FLOAT8)->FLOAT8`; `AVG(INT4|INT8|FLOAT8)->FLOAT8`, `AVG(NUMERIC)->NUMERIC(38,max(6,s))`; `MIN`/`MAX` preserve input type!).
  - `BoundTableRef` tree (`BoundBaseTableRef { table; alias; col_offset; }`, `BoundJoinRef { JoinType; left; right; condition; }`) giving every joined column a flat 0-based `col_idx` in the combined `FROM` schema!
  - `BoundSelect` extended with `std::unique_ptr<BoundTableRef> from_ref`, `bool is_distinct`, `std::vector<std::unique_ptr<BoundExpr>> group_by`, `std::vector<std::unique_ptr<BoundAggExpr>> aggregates`, `std::unique_ptr<BoundExpr> having_expr`, `std::vector<BoundOrderByItem> order_by`, `std::optional<int64_t> limit`, `std::optional<int64_t> offset`.
  - `BoundAnalyze { std::optional<std::shared_ptr<const TableCatalogEntry>> table; }`; `BoundExplain::analyze` (`bool`).

- [ ] **Step 1: Write the failing test `tests/unit/m3_parser_binder_test.cpp`**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "parser/parser.hpp"
#include "storage/rocks_engine.hpp"

using namespace rocksql;

TEST(M3ParserBinderTest, BindsJoinsGroupByHavingOrderLimitDistinctAnalyzeExplainAnalyze) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m3_pb_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  auto cat = Catalog::Load(eng.get(), false).value();

  ASSERT_TRUE(cat->CreateTable({"public", "dept", {{0, "id", {TypeId::INT4}, false}, {1, "name", {TypeId::TEXT}, true}}, {"id"}, false}).ok());
  ASSERT_TRUE(cat->CreateTable({"public", "emp", {{0, "id", {TypeId::INT4}, false}, {1, "dept_id", {TypeId::INT4}, true}, {2, "sal", {TypeId::INT4}, true}}, {"id"}, false}).ok());

  auto stmts = Parser::Parse(
      "SELECT DISTINCT d.name AS dept_name, COUNT(*), SUM(e.sal) AS total "
      "FROM dept d LEFT JOIN emp e ON d.id = e.dept_id "
      "WHERE d.id > 0 "
      "GROUP BY d.name "
      "HAVING COUNT(*) >= 1 "
      "ORDER BY total DESC NULLS LAST, 1 ASC "
      "LIMIT 10 OFFSET 2;"
      "ANALYZE emp;"
      "EXPLAIN ANALYZE SELECT * FROM dept;");
  ASSERT_TRUE(stmts.ok()) << stmts.status().message();
  ASSERT_EQ(stmts.value().size(), 3u);

  auto b_sel = Binder::Bind(*stmts.value()[0], *cat);
  ASSERT_TRUE(b_sel.ok()) << b_sel.status().message();
  auto* sel = static_cast<BoundSelect*>(b_sel.value().get());
  EXPECT_TRUE(sel->is_distinct);
  EXPECT_EQ(sel->group_by.size(), 1u);
  EXPECT_TRUE(sel->having_expr != nullptr);
  EXPECT_EQ(sel->order_by.size(), 2u);
  EXPECT_EQ(sel->limit, 10);
  EXPECT_EQ(sel->offset, 2);

  // Ambiguous column across joined tables -> 42702
  auto amb = Parser::Parse("SELECT id FROM dept JOIN emp ON dept.id = emp.dept_id").value();
  EXPECT_EQ(Binder::Bind(*amb[0], *cat).status().sql_state(), SqlState::AMBIGUOUS_COLUMN);

  // Ungrouped column in SELECT with aggregate -> 42803
  auto grp_err = Parser::Parse("SELECT dept_id, COUNT(*) FROM emp").value();
  EXPECT_EQ(Binder::Bind(*grp_err[0], *cat).status().sql_state(), SqlState::GROUPING_ERROR);

  auto b_an = Binder::Bind(*stmts.value()[1], *cat);
  ASSERT_TRUE(b_an.ok());
  auto b_ea = Binder::Bind(*stmts.value()[2], *cat);
  ASSERT_TRUE(b_ea.ok());
  EXPECT_TRUE(static_cast<BoundExplain*>(b_ea.value().get())->analyze);
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m3_parser_binder_test`
Expected: FAIL (missing join/group/order/limit/analyze AST & binder structures).

- [ ] **Step 3: Implement M3 Parser & Binder extensions**

In `parser.cpp`: handle `JoinExpr` (`JOIN_INNER`, `JOIN_LEFT`, `JOIN_RIGHT`, `JOIN_FULL`, plus `JOIN_INNER` with null `quals` and no `usingClause` = `CROSS`), multi-element `fromClause` (left-deep `CROSS` joins), `distinctClause` (reject `DISTINCT ON (...)` with `0A000`), `groupClause`, `havingClause`, `sortClause` (`SORTBY_ASC`/`DESC`, `SORTBY_NULLS_FIRST`/`LAST`), `limitCount`/`limitOffset`, aggregate `FuncCall` (`COUNT(*)`, `COUNT`/`SUM`/`AVG`/`MIN`/`MAX`, rejecting `agg_distinct`/`over` window clauses with `0A000`), `VacuumStmt` with `is_vacuumcmd == false` -> `AnalyzeStmt`, and `ExplainStmt` `"analyze"` option!
In `binder.cpp`: build multi-table `BindContext` tracking every `(schema, table_name, alias, col_offset, col_count)` entry; detect duplicate table aliases (`42712`/`42601`) and ambiguous unqualified column refs (`42702`); disallow aggregates inside `WHERE` or `JOIN ON` (`42803`) and nested aggregates `SUM(COUNT(*))` (`42803`); validate `GROUP BY` completeness (`42803`); resolve `ORDER BY` integer ordinals (`1..select_list.size()`) and `SELECT` output aliases cleanly; validate non-negative constant `LIMIT`/`OFFSET` (`2201W`/`22003`).

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (19/19 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/parser/ src/binder/ src/planner/planner.cpp tests/unit/parser_test.cpp tests/unit/m3_parser_binder_test.cpp
git commit -m "feat(frontend): parse and bind joins, GROUP BY/HAVING, ORDER BY, LIMIT, DISTINCT, ANALYZE, EXPLAIN ANALYZE"
```

---

### Task 4: Persistent Table Statistics (`TableStats`/`ColumnStats`) & `ANALYZE` Collection

**Files:**
- Modify: `src/catalog/catalog_types.hpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `src/server/session.cpp` (wire `ANALYZE [table]` execution)
- Modify: `CMakeLists.txt` (register `m3_stats_analyze_test`)
- Test: `tests/unit/m3_stats_analyze_test.cpp`

**Interfaces:**
- Consumes: `Catalog`, `TxnManager`, `TxnIterator`, `RowCodec`, `BoundAnalyze` (Task 3).
- Produces:
  - In `src/catalog/catalog_types.hpp`:
    - `struct ColumnStats { uint32_t col_id = 0; double null_frac = 0.0; uint64_t ndv = 0; std::optional<Value> min_val; std::optional<Value> max_val; };`
    - `struct TableStats { uint32_t table_id = 0; uint64_t row_count = 0; std::vector<ColumnStats> column_stats; };`
  - In `src/catalog/catalog.hpp`:
    - `static constexpr const char* kStatsKeyPrefix = "stats:";`
    - `Status UpdateTableStats(const TableStats& stats)` (persists JSON to `cf_meta["stats:<table_id>"]` and updates `stats_by_table_id_` under `cache_mu_`).
    - `std::optional<TableStats> GetTableStats(uint32_t table_id) const`.
    - `std::vector<std::shared_ptr<const TableCatalogEntry>> ListTables() const` (for bare `ANALYZE;` across all tables).
    - `Catalog::DropTable` also deletes `"stats:<table_id>"` from `cf_meta` and `stats_by_table_id_`.
    - `Catalog::Load` loads persisted `"stats:<table_id>"` entries back into `stats_by_table_id_`.
  - `Session`: executes `ANALYZE [table]` (disallowed inside explicit `BEGIN...COMMIT` -> `0A000` like `VACUUM`, or executes under shared `schema_lock_`, scans live committed rows at `txn_mgr->CurrentTimestamp()`, computes `row_count`, `null_frac`, exact/capped `ndv` via 64-bit hash set up to 65,536 + linear extrapolation, and PG-ordered `min_val`/`max_val`, calls `Catalog::UpdateTableStats`, returns `command_tag = "ANALYZE"`).

- [ ] **Step 1: Write the failing test `tests/unit/m3_stats_analyze_test.cpp` (pinning Review Focus #4 stats collection)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "catalog/catalog.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

TEST(M3StatsAnalyzeTest, AnalyzeComputesPersistsAndReloadsTableAndColumnStats) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m3_stats_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg; cfg.data_dir = tmp.string(); cfg.gc_interval_ms = 0;
  uint32_t tid = 0;

  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();
    ASSERT_TRUE(s->Execute("CREATE TABLE metrics (id INT PRIMARY KEY, grp INT, tag TEXT)").ok());
    ASSERT_TRUE(s->Execute(
        "INSERT INTO metrics VALUES "
        "(1, 10, 'a'), (2, 10, 'b'), (3, 20, NULL), (4, 20, 'a')").ok());

    auto res = s->Execute("ANALYZE metrics");
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].command_tag, "ANALYZE");

    tid = db->catalog()->GetTable("public", "metrics").value()->table_id;
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->row_count, 4u);
    ASSERT_EQ(st->column_stats.size(), 3u);
    EXPECT_EQ(st->column_stats[0].ndv, 4u);        // id: 4 distinct
    EXPECT_EQ(st->column_stats[1].ndv, 2u);        // grp: {10, 20}
    EXPECT_EQ(st->column_stats[1].min_val->GetInt4(), 10);
    EXPECT_EQ(st->column_stats[1].max_val->GetInt4(), 20);
    EXPECT_NEAR(st->column_stats[2].null_frac, 0.25, 1e-6);  // 1 of 4 NULL
    EXPECT_EQ(st->column_stats[2].ndv, 2u);        // {'a', 'b'}
  }

  // Reload from disk: persisted stats survive restart
  {
    auto db = Database::Open(cfg).value();
    auto st = db->catalog()->GetTableStats(tid);
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->row_count, 4u);
    EXPECT_EQ(st->column_stats[1].ndv, 2u);
  }
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m3_stats_analyze_test`
Expected: FAIL (missing `TableStats`/`GetTableStats`/`ANALYZE`).

- [ ] **Step 3: Implement `TableStats` persistence in `Catalog` and `ANALYZE` in `Session`**

Serialize `min_val`/`max_val` using `Value::ToPgText()` alongside the table's column `LogicalType` (re-parsed via `Value::ParseFromText` on load with exception-safe JSON checks). Ensure `DropTable` deletes `"stats:<table_id>"` in the same `WriteBatch`. In `Session`, compute stats cleanly across all user columns (excluding hidden `_rowid`).

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (20/20 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/catalog/ src/server/session.cpp tests/unit/m3_stats_analyze_test.cpp
git commit -m "feat(catalog,stats): implement persistent TableStats/ColumnStats and ANALYZE collection"
```

---

### Task 5: Full RBO (Predicate Pushdown across Joins, Multi-Table Pruning) & Lightweight CBO (Cost Model + DP Join Ordering)

**Files:**
- Modify: `src/planner/logical_plan.hpp`, `src/planner/physical_plan.hpp`, `src/planner/planner.hpp`, `src/planner/planner.cpp`, `src/planner/explain.hpp`, `src/planner/explain.cpp`
- Create: `src/optimizer/optimizer.hpp`, `src/optimizer/rbo.cpp`, `src/optimizer/cost_model.hpp`, `src/optimizer/cost_model.cpp`, `src/optimizer/join_order.cpp`
- Modify: `src/execution/pipeline.cpp` (exhaustive placeholder arms for new `PhysicalPlanKind`s pending Tasks 6–7)
- Modify: `CMakeLists.txt` (add `src/optimizer/*.cpp` & `m3_optimizer_test`)
- Test: `tests/unit/m3_optimizer_test.cpp`

**Interfaces:**
- Consumes: `Catalog` (`GetTableStats`, Task 4), `BoundSelect` with joins/aggs/order/limit/distinct (Task 3), M2 `Planner` & `Explain`.
- Produces:
  - New `LogicalPlanKind`: `JOIN`, `AGGREGATE`, `SORT`, `LIMIT`, `DISTINCT` (`LogicalJoin`, `LogicalAggregate`, `LogicalSort`, `LogicalLimit`, `LogicalDistinct`).
  - New `PhysicalPlanKind`: `HASH_JOIN`, `NESTED_LOOP_JOIN`, `HASH_AGG`, `SORT`, `LIMIT`, `DISTINCT` (`PhysicalHashJoinNode`, `PhysicalNestedLoopJoinNode`, `PhysicalHashAggNode`, `PhysicalSortNode`, `PhysicalLimitNode`, `PhysicalDistinctNode`), each carrying `double estimated_rows = 0.0; double estimated_cost = 0.0;`.
  - `Planner::OptimizeLogicalPlan(std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog = nullptr)` (optional `const Catalog*` keeps all existing M1/M2 unit tests calling `OptimizeLogicalPlan(std::move(plan))` source-compatible while passing `catalog` enables stats-backed CBO!):
    1. **Constant folding & boolean simplification** (`WHERE FALSE` short-circuits; `x AND TRUE -> x`; `x OR FALSE -> x`).
    2. **Predicate pushdown across Projections and Joins**:
       - Split `AND` conjuncts.
       - Above `INNER` / `CROSS` join: push left-only conjuncts to left child, right-only conjuncts to right child, and move remaining equi-join predicates (`left_col = right_col`) into `LogicalJoin::condition` (upgrading `CROSS` -> `INNER`!).
       - Above `LEFT` join: push left-only conjuncts into left child; NEVER push right-referencing conjuncts (like `right.col IS NULL`!) below the `LEFT` join!
       - Above `RIGHT` join: symmetric (push right-only conjuncts into right child; keep left-referencing conjuncts above).
       - Above `FULL` join: keep all `WHERE` conjuncts above the join.
    3. **DP Join Ordering (`src/optimizer/join_order.cpp`)**: for contiguous trees of `INNER`/`CROSS` joins (`2 <= n <= 8` relations; greedy fallback `> 8`), run subset-DP minimizing estimated intermediate cardinality using `CostModel`; preserve outer joins as optimization barriers.
    4. **Stats-Aware Access-Path Costing & Index Selection (`src/optimizer/cost_model.cpp`)**: compute selectivity via `TableStats` (`1/ndv` for `=`, linear `[min, max]` interpolation for ranges, fallback `0.1`/`0.3` when stats absent). Compare `SeqScan` cost (`N * 1.0`) vs `IndexScan` cost (`est_rows * (is_covering ? 1.2 : 4.0) + 2.0`), choosing `SeqScan` when a non-covering index scan costs more than scanning the table!
    5. **Multi-Table Column Pruning**: prune unused columns top-down across `Projection`, `Filter`, `Join`, `Aggregate`, `Sort`, `Distinct`, `LogicalGet`, and `LogicalIndexScan`, remapping `BoundColumnRefExpr::col_idx` consistently and recomputing `is_covering`.
  - `Planner::CreatePhysicalPlan(const LogicalPlanNode& logical, const Catalog* catalog = nullptr)`:
    - Lowers `LogicalJoin` with at least one equality key `left_expr = right_expr` into `PhysicalHashJoinNode` (splitting equi-keys and residual condition; for `INNER`/`FULL` joins, automatically swapping children so the **smaller estimated input** is the Build side — for `LEFT`/`RIGHT` outer joins, flipping `LEFT <-> RIGHT` when swapping build/probe sides so the smaller side builds!). Non-equi / `CROSS` joins lower to `PhysicalNestedLoopJoinNode`.
    - Annotates every `PhysicalPlanNode` with `estimated_rows` and `estimated_cost`.
  - `struct OperatorTelemetry { const PhysicalPlanNode* plan_node = nullptr; uint64_t actual_rows = 0; double elapsed_ms = 0.0; };` (defined in `src/planner/physical_plan.hpp` so both `planner/explain` and `execution/pipeline` share it cleanly with zero circular dependencies).
  - `Planner::FormatExplain(const PhysicalPlanNode& plan, const std::vector<OperatorTelemetry>* actual_stats = nullptr)`: renders M3 nodes + `(cost=.. rows=..)` (and `actual rows=.. time=..ms` when `actual_stats` is provided!).

- [ ] **Step 1: Write the failing test `tests/unit/m3_optimizer_test.cpp` (pinning Review Focus #2 and #4)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

TEST(M3OptimizerTest, OuterJoinPushdownSoundnessAndCboAccessPathAndJoinOrdering) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m3_opt_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg; cfg.data_dir = tmp.string(); cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE big (id INT PRIMARY KEY, grp INT, flag INT)").ok());
  ASSERT_TRUE(s->Execute("CREATE INDEX idx_flag ON big (flag)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE small (id INT PRIMARY KEY, big_id INT)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE tiny (id INT PRIMARY KEY, small_id INT)").ok());

  // Populate synthetic TableStats directly: big=10000 (flag has ndv=2 -> 50% selectivity,
  // id has ndv=10000 -> 0.01% selectivity), small=100, tiny=5
  auto big_t = db->catalog()->GetTable("public", "big").value();
  auto small_t = db->catalog()->GetTable("public", "small").value();
  auto tiny_t = db->catalog()->GetTable("public", "tiny").value();
  ASSERT_TRUE(db->catalog()->UpdateTableStats({big_t->table_id, 10000, {
      {0, 0.0, 10000, Value::MakeInt4(1), Value::MakeInt4(10000)},
      {1, 0.0, 100, Value::MakeInt4(1), Value::MakeInt4(100)},
      {2, 0.0, 2, Value::MakeInt4(0), Value::MakeInt4(1)}}}).ok());
  ASSERT_TRUE(db->catalog()->UpdateTableStats({small_t->table_id, 100, {
      {0, 0.0, 100, Value::MakeInt4(1), Value::MakeInt4(100)},
      {1, 0.0, 100, Value::MakeInt4(1), Value::MakeInt4(100)}}}).ok());
  ASSERT_TRUE(db->catalog()->UpdateTableStats({tiny_t->table_id, 5, {
      {0, 0.0, 5, Value::MakeInt4(1), Value::MakeInt4(5)},
      {1, 0.0, 5, Value::MakeInt4(1), Value::MakeInt4(5)}}}).ok());

  auto plan_str = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], *db->catalog()).value();
    auto log = Planner::OptimizeLogicalPlan(Planner::CreateLogicalPlan(*bound).value(), db->catalog());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()).value();
    return Planner::FormatExplain(*phys);
  };

  // Review Focus #4: non-covering 50% filter picks SeqScan; selective PK filter picks IndexScan
  EXPECT_NE(plan_str("SELECT grp FROM big WHERE flag = 1").find("SeqScan"), std::string::npos);
  EXPECT_NE(plan_str("SELECT grp FROM big WHERE id = 42").find("IndexScan"), std::string::npos);

  // Review Focus #4: 3-table join chooses HashJoin and puts smaller side on build
  std::string j_exp = plan_str("SELECT big.id FROM big, small, tiny WHERE big.id = small.big_id AND small.id = tiny.small_id");
  EXPECT_NE(j_exp.find("HashJoin"), std::string::npos);

  // Review Focus #2: `WHERE small.id IS NULL` above LEFT JOIN MUST stay above Join (NOT pushed into small)
  std::string lj_exp = plan_str("SELECT big.id FROM big LEFT JOIN small ON big.id = small.big_id WHERE small.id IS NULL");
  EXPECT_LT(lj_exp.find("Filter"), lj_exp.find("HashJoin"));

  db.reset();
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m3_optimizer_test`
Expected: FAIL (missing `src/optimizer/` and M3 logical/physical plan nodes).

- [ ] **Step 3: Implement M3 Plan Nodes, RBO (`rbo.cpp`), Cost Model (`cost_model.cpp`), DP Join Ordering (`join_order.cpp`), and `EXPLAIN`**

Pay special attention to column-index tracking during join-order permutation and predicate pushdown: track each base table's `col_offset` and remap `BoundColumnRefExpr::col_idx` cleanly whenever join trees reorder or children swap build/probe sides (verify via `schema` assertions in unit tests!). Also verify `SELECT` with `GROUP BY`/`HAVING`/`ORDER BY`/`LIMIT`/`DISTINCT` lowers cleanly to `Scan/Join -> [Filter] -> [HashAgg] -> [Having Filter] -> Projection -> [Distinct] -> [Sort] -> [Limit]`.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (21/21 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/planner/ src/optimizer/ src/execution/pipeline.cpp tests/unit/m3_optimizer_test.cpp
git commit -m "feat(optimizer): implement predicate pushdown, multi-table pruning, stats CBO, and DP join ordering"
```

---

### Task 6: Multi-Pipeline DAG Execution (`PipelineExecutor` + Telemetry) & `Limit`, `Sort`, `Distinct`, `HashAgg` Operators

**Files:**
- Modify: `src/execution/operator.hpp`, `src/execution/pipeline.hpp`, `src/execution/pipeline.cpp`
- Create: `src/execution/operators/limit.cpp`, `src/execution/operators/sort.cpp`, `src/execution/operators/distinct.cpp`, `src/execution/operators/hash_agg.cpp`
- Modify: `CMakeLists.txt` (add new operator `.cpp` files & `m3_agg_sort_limit_test`)
- Test: `tests/integration/m3_agg_sort_limit_test.cpp`

**Interfaces:**
- Consumes: Task 5 `PhysicalSortNode`, `PhysicalLimitNode`, `PhysicalDistinctNode`, `PhysicalHashAggNode`, `ExpressionExecutor`.
- Produces:
  - `struct OperatorTelemetry { const PhysicalPlanNode* plan_node = nullptr; uint64_t actual_rows = 0; double elapsed_ms = 0.0; };`
  - `class PipelineExecutor`:
    - Holds topologically ordered `std::vector<std::unique_ptr<Pipeline>> pipelines_` (dependency pipelines first, root query pipeline last), `QueryResultSink* result_sink_` (or DML sink pointer), and optional `std::vector<OperatorTelemetry> telemetry_` collected when `collect_telemetry = true`!
    - `Status Execute()` runs every pipeline in topological order; stops cleanly on first error.
    - `PipelineBuilder::BuildExecutor(const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog, bool collect_telemetry = false) -> Result<std::unique_ptr<PipelineExecutor>>` (keeping `PipelineBuilder::Build` for M1/M2 single-pipeline callers or delegating cleanly).
  - Shared-state breaker pattern for blocking operators:
    - `PhysicalHashAgg`: `HashAggState` (`shared_ptr`) shared by `HashAggSink` (groups rows using composite `Value` key + PG equality where `NULL == NULL` in `GROUP BY`!, accumulates `COUNT*`/`COUNT`/`SUM`/`AVG`/`MIN`/`MAX`; handles ungrouped 0-input-row query emitting 1 row `(0, NULL, ...)`!) and `HashAggSource` (streams result chunks of `<= 1024` rows!).
    - `PhysicalSort`: `SortState` shared by `SortSink` (materializes rows + evaluates sort keys, `std::stable_sort` with exact PG `ASC NULLS LAST` / `DESC NULLS FIRST` and explicit `NULLS FIRST`/`LAST` overrides) and `SortSource`.
    - `PhysicalDistinct`: `DistinctState` shared by `DistinctSink` (deduplicating rows with `NULL == NULL` PG distinctness) and `DistinctSource`.
    - `PhysicalLimit`: streaming `PhysicalOperator` tracking `remaining_offset_` and `remaining_limit_`, slicing chunks lazily via `SelectionVector` and returning `OperatorResult::FINISHED` as soon as `remaining_limit_ == 0`!

- [ ] **Step 1: Write the failing test `tests/integration/m3_agg_sort_limit_test.cpp` (pinning Review Focus #3 and #5)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "binder/binder.hpp"
#include "execution/pipeline.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

TEST(M3AggSortLimitTest, EmptyTableAggNullGroupingHavingSortLimitAndMultiBatch) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m3_agg_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg; cfg.data_dir = tmp.string(); cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE sales (id INT PRIMARY KEY, region TEXT, amt INT)").ok());

  auto run_query = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], *db->catalog()).value();
    auto log = Planner::OptimizeLogicalPlan(Planner::CreateLogicalPlan(*bound).value(), db->catalog());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()).value();
    auto txn = db->txn_manager()->Begin();
    auto exec = PipelineBuilder::BuildExecutor(*phys, txn.get(), db->catalog(), true).value();
    EXPECT_TRUE(exec->Execute().ok());
    auto rows = exec->TakeResultRows();
    db->txn_manager()->Abort(txn.get());
    return rows;
  };

  // Review Focus #3: Ungrouped agg on empty table returns 1 row (0, NULL, NULL, NULL, NULL)
  auto empty_ungrouped = run_query("SELECT COUNT(*), SUM(amt), AVG(amt), MIN(amt), MAX(amt) FROM sales");
  ASSERT_EQ(empty_ungrouped.size(), 1u);
  EXPECT_EQ(empty_ungrouped[0][0].GetInt8(), 0);
  EXPECT_TRUE(empty_ungrouped[0][1].IsNull());
  EXPECT_TRUE(empty_ungrouped[0][2].IsNull());

  // Grouped agg on empty table returns 0 rows
  EXPECT_TRUE(run_query("SELECT region, COUNT(*) FROM sales GROUP BY region").empty());

  // Populate 1,200 rows (> STANDARD_VECTOR_SIZE) including NULL region group
  for (int base = 0; base < 1200; base += 100) {
    std::string sql = "INSERT INTO sales VALUES ";
    for (int i = 0; i < 100; ++i) {
      int id = base + i;
      if (i > 0) sql += ",";
      std::string reg = (id % 3 == 0) ? "NULL" : ((id % 3 == 1) ? "'east'" : "'west'");
      sql += "(" + std::to_string(id) + "," + reg + "," + std::to_string(id % 10) + ")";
    }
    ASSERT_TRUE(s->Execute(sql).ok());
  }

  // GROUP BY collapses all NULLs into one group; HAVING + ORDER BY DESC NULLS LAST + LIMIT/OFFSET
  auto grouped = run_query(
      "SELECT region, COUNT(*), SUM(amt) FROM sales "
      "GROUP BY region HAVING COUNT(*) = 400 ORDER BY region DESC NULLS LAST LIMIT 2 OFFSET 1");
  ASSERT_EQ(grouped.size(), 2u);
  EXPECT_EQ(grouped[0][0].GetText(), "east");
  EXPECT_TRUE(grouped[1][0].IsNull());

  // DISTINCT + OFFSET exceeding total rows -> 0 rows
  auto dist = run_query("SELECT DISTINCT region FROM sales ORDER BY region ASC NULLS FIRST");
  ASSERT_EQ(dist.size(), 3u);
  EXPECT_TRUE(dist[0][0].IsNull());
  EXPECT_TRUE(run_query("SELECT id FROM sales LIMIT 5 OFFSET 5000").empty());

  db.reset();
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m3_agg_sort_limit_test`
Expected: FAIL (missing `PipelineExecutor`, `PhysicalHashAgg`, `PhysicalSort`, `PhysicalLimit`, `PhysicalDistinct`).

- [ ] **Step 3: Implement `PipelineExecutor` and `Limit`, `Sort`, `Distinct`, `HashAgg`**

Implement shared hash/equality helper for `Value` tuples (remember: in `GROUP BY` and `DISTINCT`, `NULL == NULL`, `-0.0 == +0.0`, and `NaN == NaN` hash identically and compare equal — matching PostgreSQL!). In `PhysicalHashAgg`, handle `SUM` overflow checking (`22003`) and `AVG` over all-NULL group returning `NULL` (never dividing by 0!). In `PipelineExecutor`, wrap each pipeline's source/op/sink calls with `std::chrono::steady_clock` timing when `collect_telemetry == true` so `EXPLAIN ANALYZE` gets accurate per-node `actual_rows` and `elapsed_ms`.

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (22/22 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/execution/ tests/integration/m3_agg_sort_limit_test.cpp
git commit -m "feat(execution): implement multi-pipeline PipelineExecutor and Limit, Sort, Distinct, HashAgg"
```

---

### Task 7: `PhysicalHashJoin` & `PhysicalNestedLoopJoin` (Inner, Left, Right, Full, Cross)

**Files:**
- Modify: `src/execution/operator.hpp`, `src/execution/pipeline.cpp`
- Create: `src/execution/operators/hash_join.cpp`, `src/execution/operators/nested_loop_join.cpp`
- Modify: `CMakeLists.txt` (add `hash_join.cpp`, `nested_loop_join.cpp` & `m3_join_exec_test`)
- Test: `tests/integration/m3_join_exec_test.cpp`

**Interfaces:**
- Consumes: `PipelineExecutor` (Task 6), `PhysicalHashJoinNode`, `PhysicalNestedLoopJoinNode` (Task 5), `ExpressionExecutor`.
- Produces:
  - **`PhysicalHashJoin`** (3 cooperating pieces over shared `HashJoinState`):
    1. `HashJoinBuildSink` (child build pipeline): evaluates build-side join keys, inserts build rows into a chained hash table (`std::unordered_multimap` or flat open-addressed/bucketed vector table storing `matched` bool per build row!). Rows with any `NULL` build key never enter the hash table (since `NULL = NULL` never joins in SQL!), EXCEPT for `RIGHT`/`FULL` outer joins where they are still stored in `unmatched_null_build_rows_` so they emit NULL-padded on the outer pass!
    2. `HashJoinProbeOp` (probe pipeline): evaluates probe-side join keys, looks up matching build buckets, checks optional residual non-equi filter, emits combined `[left_cols..., right_cols...]` chunks (remembering `swap_output_order` if CBO swapped left/right to put the smaller side on build — emit columns in the exact `PhysicalHashJoinNode::schema` order!), marks matched build rows (`matched[idx] = true`), and for `LEFT`/`FULL` emits NULL-padded unmatched probe rows! (Handles probe expansions > `kStandardVectorSize` cleanly via a streaming cursor/buffered emit or emitting full output chunks via `Pipeline`!)
    3. `HashJoinUnmatchedSource` (only when build side is outer-preserved, i.e., `RIGHT` or `FULL` outer join!): runs in a follow-up pipeline (or merged via a `JoinResultSource` / shared output sink) emitting every build row with `matched[idx] == false` plus NULL-padded probe columns!
  - **`PhysicalNestedLoopJoin`**:
    - `NestedLoopBuildSink` materializes right-side rows (tracking `matched` bools for `RIGHT`/`FULL`) + `NestedLoopProbeOp` (and unmatched emitter for `RIGHT`/`FULL`), supporting `CROSS`, `INNER`, `LEFT`, `RIGHT`, `FULL` with arbitrary join condition expressions (including non-equi `a.x < b.y`).

- [ ] **Step 1: Write the failing test `tests/integration/m3_join_exec_test.cpp` (pinning Review Focus #2 and #5)**

```cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "binder/binder.hpp"
#include "execution/pipeline.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

TEST(M3JoinExecTest, InnerLeftRightFullCrossNonEquiNullKeysAndMultiWayJoins) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m3_join_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg; cfg.data_dir = tmp.string(); cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE a (id INT PRIMARY KEY, k INT, aval TEXT)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE b (id INT PRIMARY KEY, k INT, bval TEXT)").ok());
  ASSERT_TRUE(s->Execute("INSERT INTO a VALUES (1, 10, 'a1'), (2, 20, 'a2'), (3, NULL, 'a3')").ok());
  ASSERT_TRUE(s->Execute("INSERT INTO b VALUES (1, 10, 'b1'), (2, 10, 'b1b'), (3, 30, 'b3'), (4, NULL, 'b4')").ok());

  auto q = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], *db->catalog()).value();
    auto log = Planner::OptimizeLogicalPlan(Planner::CreateLogicalPlan(*bound).value(), db->catalog());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()).value();
    auto txn = db->txn_manager()->Begin();
    auto exec = PipelineBuilder::BuildExecutor(*phys, txn.get(), db->catalog()).value();
    EXPECT_TRUE(exec->Execute().ok());
    auto rows = exec->TakeResultRows();
    db->txn_manager()->Abort(txn.get());
    return rows;
  };

  // INNER JOIN: k=10 matches 2 rows; NULL never matches NULL
  EXPECT_EQ(q("SELECT a.id, b.id FROM a INNER JOIN b ON a.k = b.k").size(), 2u);

  // LEFT JOIN: a1->b1, a1->b1b, a2->NULL, a3(NULL)->NULL => 4 rows
  auto lj = q("SELECT a.id, b.bval FROM a LEFT JOIN b ON a.k = b.k ORDER BY a.id, b.id");
  ASSERT_EQ(lj.size(), 4u);
  EXPECT_TRUE(lj[2][1].IsNull());
  EXPECT_TRUE(lj[3][1].IsNull());

  // RIGHT JOIN: b1->a1, b1b->a1, b3->NULL, b4(NULL)->NULL => 4 rows
  EXPECT_EQ(q("SELECT a.aval, b.id FROM a RIGHT JOIN b ON a.k = b.k").size(), 4u);

  // FULL OUTER JOIN: 2 matched + 2 unmatched a + 2 unmatched b => 6 rows
  EXPECT_EQ(q("SELECT a.id, b.id FROM a FULL OUTER JOIN b ON a.k = b.k").size(), 6u);

  // Non-equi NestedLoopJoin + CROSS JOIN
  EXPECT_EQ(q("SELECT a.id, b.id FROM a CROSS JOIN b").size(), 12u);
  EXPECT_EQ(q("SELECT a.id, b.id FROM a INNER JOIN b ON a.k < b.k").size(), 2u);  // (10<30, 20<30)

  db.reset();
  std::filesystem::remove_all(tmp);
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target m3_join_exec_test`
Expected: FAIL (missing `PhysicalHashJoin` & `PhysicalNestedLoopJoin` in `PipelineBuilder`).

- [ ] **Step 3: Implement `PhysicalHashJoin` and `PhysicalNestedLoopJoin` in `PipelineBuilder`**

Important probe-fanout invariant: a single 1024-row probe chunk can produce >1024 output rows (e.g., many-to-many join!). Handle this cleanly by either supporting `OperatorResult::HAVE_MORE_OUTPUT` in `Pipeline::Execute()` (calling `op->Execute(same_input, &out_chunk)` repeatedly until the probe finishes emitting all chunks for that input batch before pulling the next source chunk!) OR emitting through a buffered `JoinProbeSink` -> `JoinOutputSource`! Adding `OperatorResult::HAVE_MORE_OUTPUT` (just like DuckDB's `OperatorResultType::HAVE_MORE_OUTPUT`!) is ~10 lines in `Pipeline::Execute()`, preserves streaming memory bounds, AND makes fan-out joins + `RIGHT`/`FULL` outer joins completely rock-solid! Also handle `RIGHT`/`FULL` unmatched build rows cleanly via a sink-backed or follow-up emission path so downstream operators (`Projection`, `HashAgg`, `Sort`, `Limit`) see both matched AND unmatched outer rows!

- [ ] **Step 4: Build and run tests to verify GREEN**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure`
Expected: PASS (23/23 non-loopback suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/execution/ tests/integration/m3_join_exec_test.cpp
git commit -m "feat(execution): implement HashJoin and NestedLoopJoin for INNER/LEFT/RIGHT/FULL/CROSS"
```

---

### Task 8: `Session` Wiring for M3 Queries, `EXPLAIN ANALYZE` & Live `psql` + PostgreSQL 18 Parity E2E

**Files:**
- Modify: `src/server/session.cpp` (switch `Session` DML/SELECT to `PipelineBuilder::BuildExecutor`, wire `EXPLAIN` with `Catalog` CBO stats, wire `EXPLAIN ANALYZE` with telemetry, ensure `ANALYZE` works cleanly)
- Modify: `src/planner/explain.hpp`, `src/planner/explain.cpp` (attach `OperatorTelemetry` actual rows & ms in `EXPLAIN ANALYZE`)
- Modify: `CMakeLists.txt` (register `psql_m3_e2e_test`)
- Test: `tests/integration/psql_m3_e2e_test.cpp`

**Interfaces:**
- Consumes: Tasks 1–7 (`PipelineExecutor`, `OperatorTelemetry`, `Catalog::GetTableStats`, `Planner::OptimizeLogicalPlan(..., catalog)`, `Planner::FormatExplain(..., telemetry)`).
- Produces:
  - `Session::Execute` handles full M3 `SELECT`, `ANALYZE`, `EXPLAIN`, and `EXPLAIN ANALYZE` (for `EXPLAIN ANALYZE`, executes the query with `collect_telemetry = true`, formats plan + actual rows/timing via `Planner::FormatExplain(*physical, &telemetry)`, and returns 1-column `QUERY PLAN (TEXT)` with `command_tag = "EXPLAIN"`!).
  - Live `psql` E2E test (`psql_m3_e2e_test.cpp`) verifying complex analytical queries (`JOIN` + `GROUP BY` + `HAVING` + `ORDER BY` + `LIMIT` + `NUMERIC`/`DATE`/`TIMESTAMP` + `ANALYZE` + `EXPLAIN ANALYZE`) against `rocksql-server` AND verifying identical query results against local PostgreSQL 18 (or pinned exact PG18 output!).

- [ ] **Step 1: Write the failing test `tests/integration/psql_m3_e2e_test.cpp` (pinning Review Focus #4 and #5)**

```cpp
// tests/integration/psql_m3_e2e_test.cpp
#include <gtest/gtest.h>
#include <filesystem>
#include "server/database.hpp"
#include "server/pg_server.hpp"

using namespace rocksql;

TEST(PsqlM3E2ETest, AnalyticalJoinAggSortLimitAnalyzeExplainAnalyzeViaPsql) {
  // Launches PgServer on ephemeral port, runs via local psql:
  //   - CREATE TABLE orders (id INT PRIMARY KEY, cust_id INT, amount NUMERIC(10,2), order_date DATE);
  //   - CREATE TABLE customers (id INT PRIMARY KEY, name TEXT, tier TEXT);
  //   - Inserts rows including NULLs, runs ANALYZE;
  //   - Runs multi-table LEFT JOIN + GROUP BY + HAVING + ORDER BY + LIMIT + CASE + COALESCE;
  //   - Runs EXPLAIN ANALYZE and asserts output contains "HashJoin", "HashAgg", "Sort",
  //     "actual rows=", and "time=";
  //   - Verifies exact formatted output rows match PostgreSQL 18 semantics.
}
```

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target psql_m3_e2e_test`
Expected: FAIL (until `Session` wires `PipelineExecutor` + `EXPLAIN ANALYZE` telemetry).

- [ ] **Step 3: Wire `Session` to `PipelineExecutor`, CBO `Catalog`, and `EXPLAIN ANALYZE` telemetry**

Update `Session::ExecuteStatement` so `SELECT`/`INSERT`/`UPDATE`/`DELETE` use `Planner::OptimizeLogicalPlan(..., db_->catalog())`, `Planner::CreatePhysicalPlan(..., db_->catalog())`, and `PipelineBuilder::BuildExecutor(...)`, and `EXPLAIN [ANALYZE]` runs with `collect_telemetry = explain.analyze` (inside explicit txn or auto-commit txn; for `EXPLAIN ANALYZE` on DML inside auto-commit, commits statement & txn just like PostgreSQL!).

- [ ] **Step 4: Build and run ALL tests including all 3 live `psql` E2E suites**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure` and `ctest --preset default -R 'psql_.*_test' --output-on-failure`
Expected: PASS (23/23 non-loopback + 3/3 `psql` E2E suites pass, 0 warnings).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/server/session.cpp src/planner/explain.* tests/integration/psql_m3_e2e_test.cpp
git commit -m "feat(server): wire multi-pipeline execution, CBO stats, EXPLAIN ANALYZE, and psql M3 E2E tests"
```

---

### Task 9: Embedded `sqllogictest` Runner & Curated M1–M3 Regression Suites

**Files:**
- Create: `tests/sqllogictest/slt_runner.hpp`, `tests/sqllogictest/slt_runner.cpp`, `tests/sqllogictest/slt_test.cpp`
- Create: `tests/sqllogictest/suites/basic_types_expr.test`
- Create: `tests/sqllogictest/suites/joins.test`
- Create: `tests/sqllogictest/suites/agg_sort_limit.test`
- Create: `tests/sqllogictest/suites/mvcc_indexes_dml.test`
- Modify: `CMakeLists.txt` (register `sqllogictest_suite` with `ROCKSQL_SLT_SUITE_DIR` compile definition)

**Interfaces:**
- Consumes: `Database`, `Session`, `QueryResult`, `Value::ToPgText()`, `SqlStateCode()`.
- Produces:
  - `class SltRunner`:
    - `static Result<SltSummary> RunFile(const std::filesystem::path& slt_path)` (creates an isolated temp `Database`, parses `.test` records: `#` comments, `statement ok`, `statement error [SQLSTATE]`, `query <col_types> [nosort|rowsort]`, `----`, expected output lines with `NULL` formatting, `halt`; compares actual flattened/tab-separated rows against expected lines with clear file:line diff diagnostics on mismatch!).
  - 4 curated `.test` suites scoped to M1–M3 SQL features exercising all types (`BOOL`, `INT4`, `INT8`, `FLOAT8`, `TEXT`, `NUMERIC`, `DATE`, `TIMESTAMP`), expressions (`CASE`, `COALESCE`, `NULLIF`, `LIKE`/`ILIKE`, `||`, `IS [NOT] DISTINCT FROM`, 3-valued logic), joins (`INNER`/`LEFT`/`RIGHT`/`FULL`/`CROSS`/3-way/self-join), aggregation/sorting/limits/distinct, and M2 transactions/indexes/DML/`ANALYZE`!

- [ ] **Step 1: Write `slt_runner.hpp`, `slt_test.cpp`, and the 4 `.test` suites; verify RED**

Write `slt_test.cpp` registering one GoogleTest per `.test` suite (`BasicTypesExpr`, `Joins`, `AggSortLimit`, `MvccIndexesDml`), asserting `SltRunner::RunFile(path).ok()`. Run `cmake --build --preset default --target sqllogictest_suite` -> FAIL (missing `slt_runner.cpp`).

- [ ] **Step 2: Implement `tests/sqllogictest/slt_runner.cpp` and populate the 4 curated `.test` files**

Keep `slt_runner.cpp` clean (~250 LOC), supporting:
- `statement ok` (fails test if `Session::Execute` returns error)
- `statement error` or `statement error <SQLSTATE>` (fails if statement succeeds or returns wrong SQLSTATE)
- `query <types> [nosort|rowsort]` where `<types>` has characters `I` (integer), `R` (float/numeric), `T` (text/bool/date/timestamp), formatting each row as space/tab-joined values (standard `.test` value-per-line OR tab-separated row-per-line — document clearly in `slt_runner.hpp` using `rowsort` sorting row strings lexicographically and rendering SQL `NULL` as `"NULL"`!)
- Multi-line SQL statements terminated by blank line (or `----` for `query`)
- Clear failure messages reporting exact `.test` file name, line number, SQL text, expected lines, and actual lines!

- [ ] **Step 3: Build entire project and run ALL 27 Milestone 1 + 2 + 3 test suites**

Run: `cmake --build --preset default && ctest --preset default -E 'psql_.*_test' --output-on-failure` and `ctest --preset default -R 'psql_.*_test' --output-on-failure`
Expected: PASS — all 27 test suites (10 M1 + 8 M2 + 9 M3 including `sqllogictest_suite` and `psql_m3_e2e_test`) pass 100% with 0 compiler warnings!

- [ ] **Step 4: Commit**

```bash
git add CMakeLists.txt tests/sqllogictest/
git commit -m "test(slt): add embedded sqllogictest runner and curated M1-M3 regression suites"
```

---

## Next Plan (After Milestone 3 Passes)

- **Plan 4 (`m4-pg-ecosystem.md`)**: PG v3 Extended Query Protocol (`Parse`/`Bind`/`Describe`/`Execute`/`Sync`, `$1..$n` parameters), subqueries (`IN`/`EXISTS`/scalar/derived tables) and non-recursive CTEs (`WITH`), and virtual `pg_catalog` views (`pg_class`, `pg_namespace`, `pg_attribute`, `pg_type`) supporting `psql` `\dt` and `\d <table>`.
