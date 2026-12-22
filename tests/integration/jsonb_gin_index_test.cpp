// =============================================================================
// tests/integration/jsonb_gin_index_test.cpp — End-to-End GIN Scan & MVCC Tests
// =============================================================================
//
// Verifies full SQL query execution over inline `USING gin` inverted indexes:
//   - `jsonb_ops`, `jsonb_path_ops`, expression GIN, and partial GIN plan
//     selection + `EXPLAIN ANALYZE` telemetry counters.
//   - Differential parity (`GinIndexScan` vs `enable_indexscan = off` SeqScan)
//     across `@>`, `<@`, `?`, `?|`, `?&`, nested `AND`/`OR`, empty containers,
//     NULLs, > 1024B strings, numeric scale equivalence, and `COUNT(*)`.
//   - Prepared statement (`$1`) runtime `FULL_SCAN_REQUIRED` (`'{}'`),
//     `EMPTY_MATCH` (`NULL`), and malformed array literal (`22P02`) parity.
//   - `REPEATABLE READ` snapshot gating + `PlanCache` safety, `SERIALIZABLE`
//     SSI rw-antidependency (`40001` incl. empty posting lists), and `DROP
//     INDEX` plan-cache invalidation.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "execution/operators/gin_index_scan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class JsonbGinIndexTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_gin_idx_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(db_dir_);
  }

  QueryResult ExecOk(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  "
                          << (res.ok() ? "" : res.status().message());
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  std::string ExplainText(Session& s, std::string_view sql) {
    QueryResult qr = ExecOk(s, "EXPLAIN " + std::string(sql));
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText() + "\n";
      }
    }
    return out;
  }

  std::vector<int32_t> CollectIds(Session& s, std::string_view sql) {
    QueryResult qr = ExecOk(s, sql);
    std::vector<int32_t> ids;
    ids.reserve(qr.rows.size());
    for (const auto& r : qr.rows) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    return ids;
  }

  void AssertParityWithSeqScan(Session& s, std::string_view sql,
                               bool expect_gin = true) {
    ExecOk(s, "SET enable_indexscan = on");
    if (expect_gin) {
      const std::string plan = ExplainText(s, sql);
      EXPECT_NE(plan.find("GinIndexScan"), std::string::npos)
          << "Expected GinIndexScan for:\n  " << sql << "\nGot plan:\n"
          << plan;
    }
    const std::vector<int32_t> gin_ids = CollectIds(s, sql);

    ExecOk(s, "SET enable_indexscan = off");
    const std::vector<int32_t> seq_ids = CollectIds(s, sql);
    ExecOk(s, "SET enable_indexscan = on");

    EXPECT_EQ(gin_ids, seq_ids) << "Parity mismatch for SQL:\n  " << sql;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(JsonbGinIndexTest, DifferentialParityAcrossOpsPathExprAndPartialGin) {
  auto s = db_->CreateSession();
  ExecOk(*s,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  active BOOL NOT NULL,"
         "  doc JSONB"
         ")");

  // Seed 240 rows: mostly noise + targeted edge-case documents (numeric scales,
  // long > 1024B strings, nested arrays vs object properties, empty containers,
  // NULLs).
  const std::string long_str(1200, 'z');
  ExecOk(*s, "BEGIN");
  for (int i = 1; i <= 200; ++i) {
    ExecOk(*s, "INSERT INTO docs VALUES (" + std::to_string(i) + ", " +
                   ((i % 10 == 0) ? "true" : "false") +
                   ", '{\"kind\": \"noise\", \"bucket\": " +
                   std::to_string(i % 20) + "}')");
  }
  ExecOk(*s,
         "INSERT INTO docs VALUES "
         "(201, true, '{\"tags\": [\"sql\", \"gin\"], \"n\": 1.0, \"z\": -0.0, "
         "\"flag\": true}'),"
         "(202, true, '{\"tags\": [\"sql\", \"rust\"], \"n\": 1e0, \"z\": 0, "
         "\"nested\": {\"k\": \"v\"}}'),"
         "(203, false, '{\"tags\": [\"gin\"], \"a\": \"hello\"}'),"
         "(204, true, '{\"a\": [\"hello\"], \"only_null\": null}'),"
         "(205, true, '[\"arr_elem\", \"sql\", 42]'),"
         "(206, true, '\"root_str\"'),"
         "(207, true, '{}'),"
         "(208, true, '[]'),"
         "(209, true, NULL),"
         "(210, true, '{\"long\": \"" +
             long_str + "\"}')");
  ExecOk(*s, "COMMIT");

  ExecOk(*s, "CREATE INDEX idx_docs_ops ON docs USING gin (doc)");
  ExecOk(*s, "ANALYZE docs");

  // 1. `@>`, `<@` (flipped), numeric scale equivalence, > 1024B string hash,
  //    array vs object string distinction, `AND` / `OR` Zig-Zag execution.
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc @> '{\"tags\": [\"sql\", \"gin\"]}'");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE '{\"n\": 1, \"z\": 0}'::jsonb <@ doc");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc @> '{\"a\": \"hello\"}'");
  AssertParityWithSeqScan(*s,
                          "SELECT id FROM docs WHERE doc @> '\"arr_elem\"'");
  AssertParityWithSeqScan(*s,
                          "SELECT id FROM docs WHERE doc @> '\"root_str\"'");
  AssertParityWithSeqScan(
      *s,
      "SELECT id FROM docs WHERE doc @> '{\"long\": \"" + long_str + "\"}'");
  AssertParityWithSeqScan(*s, "SELECT id FROM docs WHERE doc ? 'only_null'");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc ?| ARRAY['only_null', 'long']");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc ?& ARRAY['tags', 'nested']");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc ?| '{only_null,long}'");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc ?& ARRAY['tags', NULL]");
  AssertParityWithSeqScan(
      *s,
      "SELECT id FROM docs WHERE doc @> '{\"tags\": [\"sql\"]}' AND doc ? 'z'");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc ? 'only_null' OR doc ? 'long'");

  // Empty container `@> '{}'` must NOT pick GinIndexScan and still match parity.
  AssertParityWithSeqScan(*s, "SELECT id FROM docs WHERE doc @> '{}'",
                          /*expect_gin=*/false);

  // Zero-output-column `COUNT(*)` via GIN.
  const std::string cnt_plan = ExplainText(
      *s, "SELECT COUNT(*) FROM docs WHERE doc @> '{\"tags\": [\"sql\"]}'");
  EXPECT_NE(cnt_plan.find("GinIndexScan"), std::string::npos) << cnt_plan;
  auto cnt_res = ExecOk(
      *s, "SELECT COUNT(*) FROM docs WHERE doc @> '{\"tags\": [\"sql\"]}'");
  ASSERT_EQ(cnt_res.rows.size(), 1u);
  EXPECT_EQ(cnt_res.rows[0][0].GetInt8(), 2);

  // EXPLAIN ANALYZE surfaces `(gin: seeks=... postings=... candidates=...
  // recheck_filtered=...)`.
  auto ea = ExecOk(
      *s,
      "EXPLAIN ANALYZE SELECT id FROM docs WHERE doc @> '{\"tags\": [\"sql\", "
      "\"gin\"]}'");
  std::string ea_text;
  for (const auto& r : ea.rows) {
    ea_text += r[0].GetText() + "\n";
  }
  EXPECT_NE(ea_text.find("GinIndexScan"), std::string::npos) << ea_text;
  EXPECT_NE(ea_text.find("(gin: seeks="), std::string::npos) << ea_text;

  // 2. `jsonb_path_ops`, expression GIN, and partial GIN parity.
  ExecOk(*s, "DROP INDEX idx_docs_ops");
  ExecOk(*s,
         "CREATE INDEX idx_docs_path ON docs USING gin (doc jsonb_path_ops)");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc @> '{\"tags\": [\"sql\"], \"n\": 1}'");
  // `?` is unsupported by `jsonb_path_ops` -> cleanly declines GIN!
  AssertParityWithSeqScan(*s, "SELECT id FROM docs WHERE doc ? 'only_null'",
                          /*expect_gin=*/false);

  ExecOk(*s, "DROP INDEX idx_docs_path");
  ExecOk(*s, "CREATE INDEX idx_docs_tags ON docs USING gin ((doc->'tags'))");
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE (doc->'tags') @> '[\"gin\"]'");

  ExecOk(*s, "DROP INDEX idx_docs_tags");
  ExecOk(*s,
         "CREATE INDEX idx_docs_active ON docs USING gin (doc) "
         "WHERE active = true");
  ExecOk(*s, "ANALYZE docs");
  AssertParityWithSeqScan(*s,
                          "SELECT id FROM docs WHERE active = true AND doc @> "
                          "'{\"tags\": [\"gin\"]}'");
  // Without `active = true`, partial GIN must NOT be used.
  AssertParityWithSeqScan(
      *s, "SELECT id FROM docs WHERE doc @> '{\"tags\": [\"gin\"]}'",
      /*expect_gin=*/false);
}

TEST_F(JsonbGinIndexTest, PreparedParametersFallbackAndPlanCacheSafety) {
  auto s = db_->CreateSession();
  ExecOk(*s, "CREATE TABLE docs (id INT PRIMARY KEY, doc JSONB)");
  ExecOk(*s, "BEGIN");
  for (int i = 1; i <= 150; ++i) {
    ExecOk(*s, "INSERT INTO docs VALUES (" + std::to_string(i) +
                   ", '{\"k\": \"v" + std::to_string(i) + "\"}')");
  }
  ExecOk(*s, "COMMIT");
  ExecOk(*s, "CREATE INDEX idx_docs_gin ON docs USING gin (doc)");
  ExecOk(*s, "ANALYZE docs");

  // Force generic plan caching so one compiled `PhysicalGinIndexScan` plan is
  // reused across selective values (`{"k": "v42"}`), `'{}'`
  // (`FULL_SCAN_REQUIRED` fallback), and `NULL` (`EMPTY_MATCH`).
  ExecOk(*s, "SET plan_cache_mode = 'force_generic_plan'");
  ASSERT_TRUE(
      s->Parse("q_contains", "SELECT id FROM docs WHERE doc @> $1", {}).ok());
  for (int run = 0; run < 3; ++run) {
    ASSERT_TRUE(s->BindText("", "q_contains",
                            {std::optional<std::string>("{\"k\": \"v42\"}")})
                    .ok());
    auto pr = s->ExecutePortal("", 0);
    ASSERT_TRUE(pr.ok()) << pr.status().message();
    ASSERT_EQ(pr.value().rows.size(), 1u);
    EXPECT_EQ(pr.value().rows[0][0].GetInt4(), 42);
  }
  auto stats_before = s->GetPreparedStatementStats("q_contains");
  ASSERT_TRUE(stats_before.has_value());
  EXPECT_GE(stats_before->generic_plan_executions, 1u);

  ASSERT_TRUE(
      s->BindText("", "q_contains", {std::optional<std::string>("{}")}).ok());
  auto pr_all = s->ExecutePortal("", 0);
  ASSERT_TRUE(pr_all.ok()) << pr_all.status().message();
  EXPECT_EQ(pr_all.value().rows.size(), 150u);

  ASSERT_TRUE(s->BindText("", "q_contains", {std::nullopt}).ok());
  auto pr_null = s->ExecutePortal("", 0);
  ASSERT_TRUE(pr_null.ok()) << pr_null.status().message();
  EXPECT_EQ(pr_null.value().rows.size(), 0u);

  // Explicit `TEXT` (OID 25) parameter to `?|` must be rejected at bind time
  // with PostgreSQL `42883 UNDEFINED_FUNCTION`.
  Status oid25_st =
      s->Parse("q_any_oid25", "SELECT id FROM docs WHERE doc ?| $1", {25});
  if (oid25_st.ok()) {
    oid25_st = s->BindText("", "q_any_oid25",
                           {std::optional<std::string>("not_an_array")});
  }
  if (oid25_st.ok()) {
    auto bad_res = s->ExecutePortal("", 0);
    oid25_st = bad_res.ok() ? Status::Ok() : bad_res.status();
  }
  ASSERT_FALSE(oid25_st.ok());
  EXPECT_EQ(oid25_st.sql_state(), SqlState::UNDEFINED_FUNCTION);

  // Untyped (OID 0) and explicit `TEXT[]` (OID 1009) malformed array literals
  // bound to `?|` must raise PostgreSQL `22P02 INVALID_TEXT_REPRESENTATION`.
  ASSERT_TRUE(
      s->Parse("q_any_untyped", "SELECT id FROM docs WHERE doc ?| $1", {0})
          .ok());
  Status untyped_st = s->BindText("", "q_any_untyped",
                                  {std::optional<std::string>("not_an_array")});
  if (untyped_st.ok()) {
    auto bad_res = s->ExecutePortal("", 0);
    untyped_st = bad_res.ok() ? Status::Ok() : bad_res.status();
  }
  ASSERT_FALSE(untyped_st.ok());
  EXPECT_EQ(untyped_st.sql_state(), SqlState::INVALID_TEXT_REPRESENTATION);

  ASSERT_TRUE(
      s->Parse("q_any_arr", "SELECT id FROM docs WHERE doc ?| $1", {1009})
          .ok());
  Status arr_st = s->BindText("", "q_any_arr",
                              {std::optional<std::string>("not_an_array")});
  if (arr_st.ok()) {
    auto bad_res = s->ExecutePortal("", 0);
    arr_st = bad_res.ok() ? Status::Ok() : bad_res.status();
  }
  ASSERT_FALSE(arr_st.ok());
  EXPECT_EQ(arr_st.sql_state(), SqlState::INVALID_TEXT_REPRESENTATION);

  // Dropping the GIN index invalidates the cached prepared plan cleanly.
  ExecOk(*s, "DROP INDEX idx_docs_gin");
  ASSERT_TRUE(s->BindText("", "q_contains",
                          {std::optional<std::string>("{\"k\": \"v42\"}")})
                  .ok());
  auto pr_after_drop = s->ExecutePortal("", 0);
  ASSERT_TRUE(pr_after_drop.ok()) << pr_after_drop.status().message();
  ASSERT_EQ(pr_after_drop.value().rows.size(), 1u);
  EXPECT_EQ(pr_after_drop.value().rows[0][0].GetInt4(), 42);

  auto stats_after = s->GetPreparedStatementStats("q_contains");
  ASSERT_TRUE(stats_after.has_value());
  EXPECT_GE(stats_after->cache_invalidations, 1u);
}

TEST_F(JsonbGinIndexTest, RepeatableReadSnapshotGatingAndSerializableSsi) {
  auto s1 = db_->CreateSession();
  auto s2 = db_->CreateSession();
  ExecOk(*s1, "CREATE TABLE docs (id INT PRIMARY KEY, doc JSONB)");
  ExecOk(*s1, "BEGIN");
  for (int i = 1; i <= 120; ++i) {
    ExecOk(*s1, "INSERT INTO docs VALUES (" + std::to_string(i) +
                    ", '{\"k\": \"v" + std::to_string(i) + "\"}')");
  }
  ExecOk(*s1, "COMMIT");

  // 1. REPEATABLE READ snapshot opened BEFORE `CREATE INDEX ... USING gin`
  //    must NOT see or use the newly created GIN index (even after s2 warms
  //    a prepared generic plan referencing the new GIN index!).
  ExecOk(*s1, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  auto snap_cnt = ExecOk(*s1, "SELECT COUNT(*) FROM docs");
  EXPECT_EQ(snap_cnt.rows[0][0].GetInt8(), 120);

  ExecOk(*s2, "CREATE INDEX idx_new_gin ON docs USING gin (doc)");
  ExecOk(*s2, "ANALYZE docs");
  const std::string s2_plan =
      ExplainText(*s2, "SELECT id FROM docs WHERE doc @> '{\"k\": \"v10\"}'");
  EXPECT_NE(s2_plan.find("GinIndexScan"), std::string::npos) << s2_plan;

  const std::string s1_plan =
      ExplainText(*s1, "SELECT id FROM docs WHERE doc @> '{\"k\": \"v10\"}'");
  EXPECT_EQ(s1_plan.find("GinIndexScan"), std::string::npos)
      << "Older REPEATABLE READ snapshot illegally used newer GIN index:\n"
      << s1_plan;
  auto s1_res =
      ExecOk(*s1, "SELECT id FROM docs WHERE doc @> '{\"k\": \"v10\"}'");
  ASSERT_EQ(s1_res.rows.size(), 1u);
  EXPECT_EQ(s1_res.rows[0][0].GetInt4(), 10);
  ExecOk(*s1, "COMMIT");

  // 2. SERIALIZABLE SSI write-skew over empty GIN posting lists (`doc ? 'x'`):
  //    T1 reads `doc ? 'slot_a'` (0 rows) and inserts `'{"slot_b": 1}'`;
  //    T2 reads `doc ? 'slot_b'` (0 rows) and inserts `'{"slot_a": 1}'`.
  //    One transaction MUST abort with SQLSTATE 40001!
  ExecOk(*s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  ExecOk(*s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");

  EXPECT_EQ(ExecOk(*s1, "SELECT id FROM docs WHERE doc ? 'slot_a'").rows.size(),
            0u);
  EXPECT_EQ(ExecOk(*s2, "SELECT id FROM docs WHERE doc ? 'slot_b'").rows.size(),
            0u);

  ExecOk(*s1, "INSERT INTO docs VALUES (1001, '{\"slot_b\": 1}')");
  ExecOk(*s2, "INSERT INTO docs VALUES (1002, '{\"slot_a\": 1}')");

  auto c1 = s1->Execute("COMMIT");
  auto c2 = s2->Execute("COMMIT");
  const bool one_aborted_40001 =
      (c1.ok() && !c2.ok() &&
       c2.status().sql_state() == SqlState::SERIALIZATION_FAILURE) ||
      (c2.ok() && !c1.ok() &&
       c1.status().sql_state() == SqlState::SERIALIZATION_FAILURE);
  EXPECT_TRUE(one_aborted_40001)
      << "Expected SERIALIZABLE SSI 40001 write-skew abort on empty GIN terms";
  // Reset both sessions cleanly before step 3.
  (void)s1->Execute("ROLLBACK");
  (void)s2->Execute("ROLLBACK");

  // 3. True MVCC snapshot isolation across concurrent full-rewrite `ALTER TABLE`
  //    and `TRUNCATE`: an older `REPEATABLE READ` snapshot reads pre-DDL rows
  //    cleanly via its historical `CatalogSnapshot` + storage generation, while
  //    `PhysicalGinIndexScan::InitializeOnce()` enforces
  //    `Catalog::CheckTableSnapshotCompatible` (`40001`) if handed a
  //    `TableCatalogEntry` with `min_compatible_read_ts > txn.read_ts()`.
  ExecOk(*s2, "ALTER TABLE docs ADD COLUMN extra INT DEFAULT 1");
  const std::string pre_ddl_plan =
      ExplainText(*s2, "SELECT id FROM docs WHERE doc @> '{\"k\": \"v10\"}'");
  ASSERT_NE(pre_ddl_plan.find("GinIndexScan"), std::string::npos)
      << pre_ddl_plan;

  ExecOk(*s1, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  EXPECT_EQ(ExecOk(*s1, "SELECT 1").rows.size(), 1u);

  ExecOk(*s2, "ALTER TABLE docs ALTER COLUMN extra TYPE BIGINT");
  auto rr_alter =
      ExecOk(*s1, "SELECT id FROM docs WHERE doc @> '{\"k\": \"v10\"}'");
  ASSERT_EQ(rr_alter.rows.size(), 1u);
  EXPECT_EQ(rr_alter.rows[0][0].GetInt4(), 10);
  ExecOk(*s1, "COMMIT");

  ExecOk(*s1, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  EXPECT_EQ(ExecOk(*s1, "SELECT 1").rows.size(), 1u);

  ExecOk(*s2, "TRUNCATE docs");
  auto rr_trunc =
      ExecOk(*s1, "SELECT id FROM docs WHERE doc @> '{\"k\": \"v10\"}'");
  ASSERT_EQ(rr_trunc.rows.size(), 1u);
  EXPECT_EQ(rr_trunc.rows[0][0].GetInt4(), 10);
  ExecOk(*s1, "COMMIT");

  // Direct defense-in-depth verification of `CheckTableSnapshotCompatible`:
  // when a `PhysicalGinIndexScan` sees `table.min_compatible_read_ts >
  // txn.read_ts()`, it must fail cleanly with `40001 SERIALIZATION_FAILURE`.
  {
    std::unique_ptr<Transaction> txn =
        db_->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(txn, nullptr);
    auto tbl_opt = db_->catalog()->GetTable("public", "docs",
                                            CatalogReadContext{txn.get()});
    ASSERT_TRUE(tbl_opt.ok());
    auto future_tbl = std::make_shared<TableCatalogEntry>(*tbl_opt.value());
    future_tbl->min_compatible_read_ts = txn->read_ts() + 100;
    ASSERT_FALSE(future_tbl->indexes.empty());

    GinScanExpr dummy_expr;
    dummy_expr.kind = GinScanExprKind::PREDICATE;
    dummy_expr.op = BinaryOp::JSON_EXISTS;
    dummy_expr.rhs_expr =
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("k"));

    PhysicalGinIndexScan scan(future_tbl, future_tbl->indexes[0],
                              std::move(dummy_expr),
                              /*projected_col_indices=*/{0},
                              /*fetch_col_indices=*/{0},
                              /*residual_filter=*/nullptr, txn.get(),
                              /*exec_ctx=*/nullptr);
    DataChunk chunk;
    const std::vector<LogicalType> out_types = {LogicalType{TypeId::INT4}};
    chunk.Initialize(out_types, 16);
    auto scan_res = scan.GetData(&chunk);
    ASSERT_FALSE(scan_res.ok());
    EXPECT_EQ(scan_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    db_->txn_manager()->Abort(txn.get());
  }
}

TEST_F(JsonbGinIndexTest, BloomProbeAdaptiveLeapfrogFallbackAndProbeTermSsi) {
  auto s1 = db_->CreateSession();
  auto s2 = db_->CreateSession();

  ExecOk(*s1, "CREATE TABLE docs_skew (id INT PRIMARY KEY, doc JSONB)");
  ExecOk(*s1, "BEGIN");
  for (int i = 1; i <= 650; ++i) {
    std::string doc = "{\"dense_tag\":\"common_long_payload_value\"";
    if (i % 50 == 0) {
      doc += ",\"rare\":\"r1\"";
    }
    if (i == 550 || i == 600 || i == 625) {
      doc += ",\"ultra_rare\":\"u\"";
    }
    doc += "}";
    ExecOk(*s1, "INSERT INTO docs_skew VALUES (" + std::to_string(i) + ", '" +
                    doc + "')");
  }
  ExecOk(*s1, "COMMIT");
  ExecOk(*s1, "CREATE INDEX idx_skew_gin ON docs_skew USING gin (doc)");
  ExecOk(*s1, "ANALYZE docs_skew");

  // 1. Non-empty batch adaptive fallback (`pending_fallback_pk_` -> Leapfrog):
  //    `"common_long_payload_value"` is longer than `"r1"`, so `jsonb_ops`
  //    selectivity heuristic picks the 650-row term as driver while `"r1"`
  //    matches only 2% (13/650 rows). After >= 256 scanned rows at < 10%
  //    survival, `BloomProbingAndCursor` switches seamlessly to Leapfrog with
  //    zero duplicates and zero skipped rows.
  constexpr std::string_view kSqlNonEmptyFallback =
      "SELECT id FROM docs_skew "
      "WHERE doc @> '{\"dense_tag\":\"common_long_payload_value\","
      "\"rare\":\"r1\"}' ORDER BY id";
  const std::string plan1 = ExplainText(*s1, kSqlNonEmptyFallback);
  EXPECT_NE(plan1.find("GinIndexScan"), std::string::npos) << plan1;

  auto res1 = ExecOk(*s1, kSqlNonEmptyFallback);
  ASSERT_EQ(res1.rows.size(), 13u);
  for (size_t i = 0; i < 13u; ++i) {
    EXPECT_EQ(res1.rows[i][0].GetInt4(), static_cast<int32_t>((i + 1) * 50));
  }

  // 2. Empty batch adaptive fallback (0% survival across initial batches):
  //    Matches exist only past row 550, triggering immediate Leapfrog switch.
  constexpr std::string_view kSqlEmptyFallback =
      "SELECT id FROM docs_skew "
      "WHERE doc @> '{\"dense_tag\":\"common_long_payload_value\","
      "\"ultra_rare\":\"u\"}' ORDER BY id";
  auto res2 = ExecOk(*s1, kSqlEmptyFallback);
  ASSERT_EQ(res2.rows.size(), 3u);
  EXPECT_EQ(res2.rows[0][0].GetInt4(), 550);
  EXPECT_EQ(res2.rows[1][0].GetInt4(), 600);
  EXPECT_EQ(res2.rows[2][0].GetInt4(), 625);

  // 3. SERIALIZABLE SSI write-skew over a Bloom-probed secondary term:
  //    Both transactions drive from `"common_long_payload_value"` and probe
  //    empty secondary terms `"slot_a"` / `"slot_b"`. `RecordSsiReadRange` on
  //    probe terms must still catch the write-skew and abort one txn (40001).
  ExecOk(*s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  ExecOk(*s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");

  EXPECT_EQ(
      ExecOk(*s1,
             "SELECT id FROM docs_skew WHERE doc @> "
             "'{\"dense_tag\":\"common_long_payload_value\",\"slot_a\":\"x\"}'")
          .rows.size(),
      0u);
  EXPECT_EQ(
      ExecOk(*s2,
             "SELECT id FROM docs_skew WHERE doc @> "
             "'{\"dense_tag\":\"common_long_payload_value\",\"slot_b\":\"x\"}'")
          .rows.size(),
      0u);

  ExecOk(*s1,
         "INSERT INTO docs_skew VALUES (1001, "
         "'{\"dense_tag\":\"common_long_payload_value\",\"slot_b\":\"x\"}')");
  ExecOk(*s2,
         "INSERT INTO docs_skew VALUES (1002, "
         "'{\"dense_tag\":\"common_long_payload_value\",\"slot_a\":\"x\"}')");

  auto c1 = s1->Execute("COMMIT");
  auto c2 = s2->Execute("COMMIT");
  const bool one_aborted_40001 =
      (c1.ok() && !c2.ok() &&
       c2.status().sql_state() == SqlState::SERIALIZATION_FAILURE) ||
      (c2.ok() && !c1.ok() &&
       c1.status().sql_state() == SqlState::SERIALIZATION_FAILURE);
  EXPECT_TRUE(one_aborted_40001)
      << "c1=" << c1.status().message() << " c2=" << c2.status().message();
}

}  // namespace
}  // namespace rocksql
