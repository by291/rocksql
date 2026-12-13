// =============================================================================
// tests/unit/point_executor_test.cpp — PointPlan, PointPlanner & PointExecutor
// =============================================================================
//
// Verifies the zero-pipeline Point SELECT fast path (`PointPlan`,
// `PointPlanner::TryBuildPointSelectPlan`, `ExecutePointSelect`,
// `ResultBatchSink::ConsumeSingleRow` / `PgWireBatchSink::ConsumeSingleRow`)
// and direct Point DML physical plan bypass
// (`PointPlanner::TryBuildPointDmlPhysicalPlan`):
//   1. PK point SELECT differential parity across all scalar types & wire sink.
//   2. Unique secondary index covering & non-covering lookup (composite, DESC,
//      NULL keys, JSONB/INTERVAL non-covering fallback).
//   3. MVCC `created_commit_ts` snapshot gating for unique secondary indexes on
//      both Point SELECT and Point DML.
//   4. Residual filters, LIMIT/OFFSET, negative bound SQLSTATE parity, complex
//      expression fallback, and ineligible SELECT rejection.
//   5. Read-Your-Own-Writes (RYOW) and SERIALIZABLE SSI write-skew (`40001`).
//   6. Point DML bypass (`INSERT VALUES`, PK & unique-index `UPDATE`/`DELETE`
//      with DEFAULT/CHECK/RETURNING/EPQ) and ineligible DML rejection.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "execution/point_executor.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "optimizer/point_planner.hpp"
#include "parser/parser.hpp"
#include "plan/physical_plan.hpp"
#include "plan/point_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class TempDirGuard {
 public:
  explicit TempDirGuard(std::string_view tag) {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("rocksql_point_exec_" + std::string(tag) + "_" +
             std::to_string(nonce));
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string Path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

std::unique_ptr<Database> OpenTestDb(const TempDirGuard& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  EXPECT_TRUE(db_res.ok()) << db_res.status().message();
  return db_res.ok() ? std::move(db_res).value() : nullptr;
}

Result<std::unique_ptr<BoundStatement>> ParseAndBind(
    Database* db, Transaction* txn, std::string_view sql,
    const std::vector<LogicalType>& param_hints = {}) {
  auto ast_res = Parser::Parse(sql);
  if (!ast_res.ok()) {
    return ast_res.status();
  }
  if (ast_res.value().empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "empty SQL");
  }

  CatalogView cat_view(db->catalog(), txn);
  std::vector<LogicalType> out_param_types;
  return Binder::BindWithParams(*ast_res.value()[0], cat_view, param_hints,
                                &out_param_types);
}

OptimizerContext MakeOptCtx(
    Database* db, Transaction* txn,
    std::optional<uint64_t> override_read_ts = std::nullopt) {
  OptimizerContext ctx;
  ctx.catalog = CatalogView(db->catalog(), txn);
  ctx.snapshot_read_ts =
      override_read_ts.has_value() ? *override_read_ts : txn->read_ts();
  return ctx;
}

Result<std::vector<std::vector<Value>>> RunViaPipeline(
    Database* db, Transaction* txn, const BoundStatement& bound,
    const OptimizerContext& opt_ctx, const ExecContext& exec_ctx) {
  auto logical_res = Planner::CreateLogicalPlan(bound);
  if (!logical_res.ok()) {
    return logical_res.status();
  }
  auto optimized = Optimizer::Optimize(std::move(logical_res).value(), opt_ctx);
  auto phys_res = Planner::CreatePhysicalPlan(*optimized, opt_ctx);
  if (!phys_res.ok()) {
    return phys_res.status();
  }
  auto exec_res =
      PipelineBuilder::BuildExecutor(*phys_res.value(), txn, db->catalog(),
                                     /*collect_telemetry=*/false, &exec_ctx);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  if (Status st = exec_res.value()->Execute(); !st.ok()) {
    return st;
  }
  return exec_res.value()->TakeResultRows();
}

void ExpectPointAndPipelineParity(
    Database* db, Transaction* txn, std::string_view sql,
    const std::vector<Value>& params = {},
    const std::vector<LogicalType>& param_hints = {},
    std::optional<bool> expect_covering = std::nullopt,
    std::optional<bool> expect_unique_index = std::nullopt) {
  auto bound_res = ParseAndBind(db, txn, sql, param_hints);
  ASSERT_TRUE(bound_res.ok())
      << "SQL: " << sql << " err: " << bound_res.status().message();

  const OptimizerContext opt_ctx = MakeOptCtx(db, txn);
  auto point_res =
      PointPlanner::TryBuildPointSelectPlan(*bound_res.value(), opt_ctx);
  ASSERT_TRUE(point_res.ok())
      << "SQL: " << sql << " err: " << point_res.status().message();
  ASSERT_NE(point_res.value(), nullptr)
      << "Expected PointPlan for SQL: " << sql;

  const PointPlan& plan = *point_res.value();
  if (expect_covering.has_value()) {
    EXPECT_EQ(plan.is_covering, *expect_covering) << "SQL: " << sql;
  }
  if (expect_unique_index.has_value()) {
    EXPECT_EQ(plan.unique_index.has_value(), *expect_unique_index)
        << "SQL: " << sql;
  }

  ExecContext exec_ctx;
  exec_ctx.services.catalog = db->catalog();
  exec_ctx.config.txn = txn;
  exec_ctx.config.params = params.empty() ? nullptr : &params;

  std::vector<Value> point_row;
  auto pt_exec = ExecutePointSelect(plan, txn, exec_ctx, &point_row);
  auto pipe_exec =
      RunViaPipeline(db, txn, *bound_res.value(), opt_ctx, exec_ctx);

  ASSERT_EQ(pt_exec.ok(), pipe_exec.ok())
      << "SQL: " << sql << " point_status=" << pt_exec.status().message()
      << " pipe_status=" << pipe_exec.status().message();

  if (!pt_exec.ok()) {
    EXPECT_EQ(pt_exec.status().sql_state(), pipe_exec.status().sql_state())
        << "SQL: " << sql;
    return;
  }

  const auto& pipe_rows = pipe_exec.value();
  if (pt_exec.value()) {
    ASSERT_EQ(pipe_rows.size(), 1u) << "SQL: " << sql;
    ASSERT_EQ(point_row.size(), pipe_rows[0].size()) << "SQL: " << sql;
    for (size_t c = 0; c < point_row.size(); ++c) {
      EXPECT_EQ(point_row[c].IsNull(), pipe_rows[0][c].IsNull())
          << "SQL: " << sql << " col=" << c;
      EXPECT_EQ(point_row[c].Type(), pipe_rows[0][c].Type())
          << "SQL: " << sql << " col=" << c;
      if (!point_row[c].IsNull()) {
        EXPECT_EQ(point_row[c].ToPgText(), pipe_rows[0][c].ToPgText())
            << "SQL: " << sql << " col=" << c;
      }
    }
  } else {
    EXPECT_TRUE(point_row.empty()) << "SQL: " << sql;
    EXPECT_TRUE(pipe_rows.empty()) << "SQL: " << sql;
  }
}

// =============================================================================
// 1. PK Point SELECT & Differential Parity (All Scalar Types + Wire Sink)
// =============================================================================

TEST(PointExecutorTest, PkPointSelectAndDifferentialParity) {
  TempDirGuard dir("pk_parity");
  auto db = OpenTestDb(dir);
  ASSERT_NE(db, nullptr);
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE t_all ("
                            "  id INT PRIMARY KEY,"
                            "  b_col BIGINT,"
                            "  t_col TEXT,"
                            "  flag BOOLEAN,"
                            "  f_col DOUBLE PRECISION,"
                            "  n_col NUMERIC(12, 2),"
                            "  d_col DATE,"
                            "  ts_col TIMESTAMP,"
                            "  u_col UUID,"
                            "  j_col JSONB"
                            ")")
                  .ok());

  ASSERT_TRUE(
      sess->Execute("INSERT INTO t_all VALUES "
                    "(1, 90000000001, 'alpha', true, 3.14159, 12345.67, "
                    " DATE '2026-05-01', TIMESTAMP '2026-05-01 12:34:56', "
                    " '550e8400-e29b-41d4-a716-446655440000'::uuid, "
                    " '{\"k\": 1, \"arr\": [true, null]}'::jsonb), "
                    "(2, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)")
          .ok());

  ASSERT_TRUE(sess->Execute("CREATE TABLE t_comp ("
                            "  tenant_id INT NOT NULL,"
                            "  item_id TEXT NOT NULL,"
                            "  qty INT,"
                            "  note TEXT,"
                            "  PRIMARY KEY (tenant_id, item_id)"
                            ")")
                  .ok());

  ASSERT_TRUE(sess->Execute("INSERT INTO t_comp VALUES "
                            "(10, 'sku-a', 5, 'first'), "
                            "(10, 'sku-b', 8, NULL), "
                            "(20, 'sku-a', 12, 'other')")
                  .ok());

  auto txn = db->txn_manager()->Begin();
  ASSERT_NE(txn, nullptr);

  // Single PK: full row, NULL row, reordered subset, constant expr, missing PK,
  // swapped operands, ORDER BY elision, and parameterized lookup.
  ExpectPointAndPipelineParity(db.get(), txn.get(),
                               "SELECT id, b_col, t_col, flag, f_col, n_col, "
                               "d_col, ts_col, u_col, j_col "
                               "FROM t_all WHERE id = 1",
                               {}, {}, /*expect_covering=*/false,
                               /*expect_unique_index=*/false);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT j_col, t_col, flag, id FROM t_all WHERE id = 2", {}, {}, false,
      false);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT t_col FROM t_all WHERE 1 = id ORDER BY id DESC", {}, {}, false,
      false);
  ExpectPointAndPipelineParity(db.get(), txn.get(),
                               "SELECT 42 AS const_val FROM t_all WHERE id = 1",
                               {}, {}, false, false);
  ExpectPointAndPipelineParity(db.get(), txn.get(),
                               "SELECT id, t_col FROM t_all WHERE id = 999", {},
                               {}, false, false);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(), "SELECT id, t_col, n_col FROM t_all WHERE id = $1",
      {Value::MakeInt4(1)}, {LogicalType{TypeId::INT4}}, false, false);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(), "SELECT id, t_col FROM t_all WHERE id = $1",
      {Value::Null(TypeId::INT4)}, {LogicalType{TypeId::INT4}}, false, false);

  // Composite PK lookups (hit, reversed predicate order, miss, NULL key).
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT qty, note FROM t_comp WHERE item_id = 'sku-a' AND tenant_id = 10",
      {}, {}, false, false);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT qty, note FROM t_comp WHERE tenant_id = $1 AND item_id = $2",
      {Value::MakeInt4(10), Value::MakeText("sku-b")},
      {LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}}, false, false);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT qty FROM t_comp WHERE tenant_id = 10 AND item_id = 'missing'", {},
      {}, false, false);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT qty FROM t_comp WHERE tenant_id = $1 AND item_id = $2",
      {Value::MakeInt4(10), Value::Null(TypeId::TEXT)},
      {LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}}, false, false);

  // Verify `PgWireBatchSink::ConsumeSingleRow` produces byte-for-byte identical
  // PG v3 wire bytes to `PgWireBatchSink::ConsumeChunkSlice`.
  {
    auto bound_res = ParseAndBind(
        db.get(), txn.get(),
        "SELECT id, b_col, t_col, flag, n_col, j_col FROM t_all WHERE id = 1");
    ASSERT_TRUE(bound_res.ok());
    const OptimizerContext opt_ctx = MakeOptCtx(db.get(), txn.get());
    auto plan_res =
        PointPlanner::TryBuildPointSelectPlan(*bound_res.value(), opt_ctx);
    ASSERT_TRUE(plan_res.ok());
    ASSERT_NE(plan_res.value(), nullptr);

    ExecContext exec_ctx;
    exec_ctx.services.catalog = db->catalog();
    exec_ctx.config.txn = txn.get();

    std::vector<Value> row;
    auto pt_res =
        ExecutePointSelect(*plan_res.value(), txn.get(), exec_ctx, &row);
    ASSERT_TRUE(pt_res.ok());
    ASSERT_TRUE(pt_res.value());

    const TimeZoneSpec* tz = UtcTimeZone().get();
    wire_detail::PgWireBatchSink single_sink;
    single_sink.ConsumeSingleRow(row, tz);
    single_sink.OnCommandComplete("SELECT 1");

    DataChunk chunk;
    chunk.Initialize(ExtractSchemaTypes(plan_res.value()->output_schema), 1);
    for (size_t c = 0; c < row.size(); ++c) {
      chunk.data(c).SetValue(0, row[c]);
    }
    chunk.SetCardinality(1);

    wire_detail::PgWireBatchSink chunk_sink;
    chunk_sink.ConsumeChunkSlice(chunk, 0, 1, tz);
    chunk_sink.OnCommandComplete("SELECT 1");

    EXPECT_EQ(single_sink.rows_emitted(), 1u);
    EXPECT_EQ(single_sink.TakeWireBytes(), chunk_sink.TakeWireBytes());
  }

  ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
}

// =============================================================================
// 2. Unique Secondary Index (Covering, Non-Covering, Composite, DESC, NULLs)
// =============================================================================

TEST(PointExecutorTest, UniqueSecondaryIndexCoveringAndNonCovering) {
  TempDirGuard dir("unique_idx");
  auto db = OpenTestDb(dir);
  ASSERT_NE(db, nullptr);
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE t_uniq ("
                            "  id INT PRIMARY KEY,"
                            "  email TEXT UNIQUE,"
                            "  k1 INT,"
                            "  k2 TEXT,"
                            "  payload TEXT,"
                            "  meta JSONB"
                            ")")
                  .ok());
  ASSERT_TRUE(
      sess->Execute(
              "CREATE UNIQUE INDEX idx_comp_desc ON t_uniq (k1 ASC, k2 DESC)")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO t_uniq VALUES "
              "(1, 'a@example.com', 10, 'z', 'pay-1', '{\"a\": 1.0}'::jsonb), "
              "(2, NULL, 10, 'a', 'pay-2', '{\"a\": 2}'::jsonb), "
              "(3, NULL, 20, NULL, 'pay-3', NULL), "
              "(4, 'b@example.com', 20, 'm', 'pay-4', '{\"b\": true}'::jsonb)")
          .ok());

  auto txn = db->txn_manager()->Begin();
  ASSERT_NE(txn, nullptr);

  // Single-column unique index: covering (projects indexed col + PK) vs
  // non-covering (projects payload / jsonb).
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id, email FROM t_uniq WHERE email = 'a@example.com'", {}, {},
      /*expect_covering=*/true, /*expect_unique_index=*/true);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id, payload, meta FROM t_uniq WHERE email = 'a@example.com'", {},
      {}, /*expect_covering=*/false, /*expect_unique_index=*/true);

  // NULL key on unique index MUST return 0 rows cleanly even though rows with
  // `email IS NULL` exist in the table.
  ExpectPointAndPipelineParity(
      db.get(), txn.get(), "SELECT id, email FROM t_uniq WHERE email = $1",
      {Value::Null(TypeId::TEXT)}, {LogicalType{TypeId::TEXT}},
      /*expect_covering=*/true, /*expect_unique_index=*/true);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(), "SELECT id, payload FROM t_uniq WHERE email = NULL",
      {}, {}, /*expect_covering=*/false, /*expect_unique_index=*/true);

  // Composite unique index with mixed `ASC` + `DESC` columns: covering &
  // non-covering + miss + partial NULL key.
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id, k1, k2 FROM t_uniq WHERE k1 = 10 AND k2 = 'z'", {}, {},
      /*expect_covering=*/true, /*expect_unique_index=*/true);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT payload, k2 FROM t_uniq WHERE k2 = $2 AND k1 = $1",
      {Value::MakeInt4(20), Value::MakeText("m")},
      {LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}},
      /*expect_covering=*/false, /*expect_unique_index=*/true);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id FROM t_uniq WHERE k1 = 20 AND k2 = 'nonexistent'", {}, {},
      /*expect_covering=*/true, /*expect_unique_index=*/true);
  ExpectPointAndPipelineParity(
      db.get(), txn.get(), "SELECT id FROM t_uniq WHERE k1 = $1 AND k2 = $2",
      {Value::MakeInt4(20), Value::Null(TypeId::TEXT)},
      {LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}},
      /*expect_covering=*/true, /*expect_unique_index=*/true);

  ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
}

// =============================================================================
// 3. Unique Secondary Index Visibility Respects `opt_ctx.snapshot_read_ts`
// =============================================================================

TEST(PointExecutorTest, UniqueIndexVisibilityRespectsSnapshotReadTs) {
  TempDirGuard dir("idx_mvcc_vis");
  auto db = OpenTestDb(dir);
  ASSERT_NE(db, nullptr);
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE t_vis ("
                            "  id INT PRIMARY KEY,"
                            "  code INT,"
                            "  val TEXT"
                            ")")
                  .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO t_vis VALUES (1, 100, 'v1'), (2, 200, 'v2')")
          .ok());

  // Capture a snapshot timestamp strictly BEFORE `idx_code_u` is created.
  auto old_txn = db->txn_manager()->Begin();
  ASSERT_NE(old_txn, nullptr);
  const uint64_t snapshot_before_idx = old_txn->read_ts();
  ASSERT_TRUE(db->txn_manager()->Commit(old_txn.get()).ok());

  // Now create a unique secondary index whose `created_commit_ts` is strictly
  // greater than `snapshot_before_idx`.
  ASSERT_TRUE(
      sess->Execute("CREATE UNIQUE INDEX idx_code_u ON t_vis (code)").ok());

  auto tbl_res = db->catalog()->GetTable("public", "t_vis");
  ASSERT_TRUE(tbl_res.ok());
  ASSERT_EQ(tbl_res.value()->indexes.size(), 1u);
  const uint64_t idx_created_ts = tbl_res.value()->indexes[0].created_commit_ts;
  ASSERT_GT(idx_created_ts, snapshot_before_idx);

  auto cur_txn = db->txn_manager()->Begin();
  ASSERT_NE(cur_txn, nullptr);
  ASSERT_GE(cur_txn->read_ts(), idx_created_ts);

  // Bind SELECT, UPDATE, and DELETE targeting `WHERE code = 100`.
  auto sel_bound = ParseAndBind(db.get(), cur_txn.get(),
                                "SELECT val FROM t_vis WHERE code = 100");
  ASSERT_TRUE(sel_bound.ok());
  auto upd_bound = ParseAndBind(
      db.get(), cur_txn.get(), "UPDATE t_vis SET val = 'new' WHERE code = 100");
  ASSERT_TRUE(upd_bound.ok());
  auto del_bound = ParseAndBind(db.get(), cur_txn.get(),
                                "DELETE FROM t_vis WHERE code = 100");
  ASSERT_TRUE(del_bound.ok());

  // Older snapshot (`snapshot_read_ts < idx.created_commit_ts`): MUST NOT pick
  // the newly created unique index for either Point SELECT or Point DML!
  const OptimizerContext old_opt_ctx =
      MakeOptCtx(db.get(), cur_txn.get(), snapshot_before_idx);
  {
    auto sel_pt =
        PointPlanner::TryBuildPointSelectPlan(*sel_bound.value(), old_opt_ctx);
    ASSERT_TRUE(sel_pt.ok());
    EXPECT_EQ(sel_pt.value(), nullptr);

    auto upd_pt = PointPlanner::TryBuildPointDmlPhysicalPlan(*upd_bound.value(),
                                                             old_opt_ctx);
    ASSERT_TRUE(upd_pt.ok());
    EXPECT_EQ(upd_pt.value(), nullptr);

    auto del_pt = PointPlanner::TryBuildPointDmlPhysicalPlan(*del_bound.value(),
                                                             old_opt_ctx);
    ASSERT_TRUE(del_pt.ok());
    EXPECT_EQ(del_pt.value(), nullptr);
  }

  // Current snapshot (`snapshot_read_ts >= idx.created_commit_ts`): MUST pick
  // `idx_code_u` and propagate `max_index_created_commit_ts == idx_created_ts`.
  const OptimizerContext cur_opt_ctx = MakeOptCtx(db.get(), cur_txn.get());
  {
    auto sel_pt =
        PointPlanner::TryBuildPointSelectPlan(*sel_bound.value(), cur_opt_ctx);
    ASSERT_TRUE(sel_pt.ok());
    ASSERT_NE(sel_pt.value(), nullptr);
    ASSERT_TRUE(sel_pt.value()->unique_index.has_value());
    EXPECT_EQ(sel_pt.value()->unique_index->index_name, "idx_code_u");
    EXPECT_EQ(sel_pt.value()->max_index_created_commit_ts, idx_created_ts);

    auto upd_pt = PointPlanner::TryBuildPointDmlPhysicalPlan(*upd_bound.value(),
                                                             cur_opt_ctx);
    ASSERT_TRUE(upd_pt.ok());
    ASSERT_NE(upd_pt.value(), nullptr);
    EXPECT_EQ(upd_pt.value()->kind, PhysicalPlanKind::UPDATE);

    auto del_pt = PointPlanner::TryBuildPointDmlPhysicalPlan(*del_bound.value(),
                                                             cur_opt_ctx);
    ASSERT_TRUE(del_pt.ok());
    ASSERT_NE(del_pt.value(), nullptr);
    EXPECT_EQ(del_pt.value()->kind, PhysicalPlanKind::DELETE);
  }

  ASSERT_TRUE(db->txn_manager()->Commit(cur_txn.get()).ok());
}

// =============================================================================
// 4. Residual Filters, LIMIT/OFFSET, Error Codes & Complex Function Fallback
// =============================================================================

TEST(PointExecutorTest, ResidualFiltersLimitOffsetAndErrorCodes) {
  TempDirGuard dir("residual_limit");
  auto db = OpenTestDb(dir);
  ASSERT_NE(db, nullptr);
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE t_res ("
                            "  id INT PRIMARY KEY,"
                            "  name TEXT,"
                            "  score INT,"
                            "  deleted_at TIMESTAMP,"
                            "  amount NUMERIC(10, 2)"
                            ")")
                  .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO t_res VALUES "
                    "(1, 'Alice', 50, NULL, 19.95), "
                    "(2, 'Bob', 10, TIMESTAMP '2026-01-01 00:00:00', 5.00), "
                    "(3, NULL, 0, NULL, NULL)")
          .ok());

  auto txn = db->txn_manager()->Begin();
  ASSERT_NE(txn, nullptr);

  // Residual filters: IS NULL, IS NOT NULL, <>, CAST, arithmetic, 3VL BOOL,
  // duplicate conflicting PK predicate, COALESCE, CASE.
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id, name, score + 10 AS boosted, score::bigint AS score_big "
      "FROM t_res WHERE id = 1 AND deleted_at IS NULL AND name <> 'Bob'");
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id FROM t_res WHERE id = 1 AND deleted_at IS NOT NULL");
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id FROM t_res WHERE id = 2 AND deleted_at IS NOT NULL");
  ExpectPointAndPipelineParity(db.get(), txn.get(),
                               "SELECT id FROM t_res WHERE id = 1 AND id = 2");
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT COALESCE(name, 'anon'), "
      "       CASE WHEN score > 20 THEN 'hi' ELSE 'lo' END "
      "FROM t_res WHERE id = 3");
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id FROM t_res WHERE id = 1 AND NOT (score < 0 OR name = 'Bob')");

  // LIMIT & OFFSET behavior + negative parameterized LIMIT/OFFSET error parity.
  ExpectPointAndPipelineParity(db.get(), txn.get(),
                               "SELECT name FROM t_res WHERE id = 1 LIMIT 0");
  ExpectPointAndPipelineParity(db.get(), txn.get(),
                               "SELECT name FROM t_res WHERE id = 1 LIMIT 1");
  ExpectPointAndPipelineParity(db.get(), txn.get(),
                               "SELECT name FROM t_res WHERE id = 1 OFFSET 1");
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT name FROM t_res WHERE id = 1 LIMIT 1 OFFSET 0");
  ExpectPointAndPipelineParity(
      db.get(), txn.get(), "SELECT name FROM t_res WHERE id = 1 LIMIT $1",
      {Value::MakeInt8(-1)}, {LogicalType{TypeId::INT8}});
  ExpectPointAndPipelineParity(
      db.get(), txn.get(), "SELECT name FROM t_res WHERE id = 1 OFFSET $1",
      {Value::MakeInt8(-2)}, {LogicalType{TypeId::INT8}});

  // Complex expression fallback (`lower(name)`, `LIKE`, NUMERIC arithmetic,
  // runtime division-by-zero SQLSTATE `22012`).
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT lower(name), amount + 0.05::numeric(10, 2) "
      "FROM t_res WHERE id = 1 AND name LIKE 'Ali%'");
  ExpectPointAndPipelineParity(db.get(), txn.get(),
                               "SELECT 100 / score FROM t_res WHERE id = 3");

  // Unparameterized `CAST(NULL AS NUMERIC)` normalizes `NUMERIC(0, 0)` to
  // default `NUMERIC(18, 6)` identically to `ExpressionExecutor`.
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT CAST(NULL AS NUMERIC) FROM t_res WHERE id = 1");

  // Ineligible SELECT shapes MUST return `nullptr` from `TryBuildPointSelectPlan`.
  const OptimizerContext opt_ctx = MakeOptCtx(db.get(), txn.get());
  const std::vector<std::string> ineligible_queries = {
      "SELECT DISTINCT name FROM t_res WHERE id = 1",
      "SELECT count(*) FROM t_res WHERE id = 1",
      "SELECT id, count(*) FROM t_res WHERE id = 1 GROUP BY id",
      "SELECT id, row_number() OVER (ORDER BY id) FROM t_res WHERE id = 1",
      "SELECT id FROM t_res WHERE id = 1 FOR UPDATE",
      "SELECT id FROM t_res WHERE id = 1 AND score > (SELECT 0)",
      "WITH c AS (SELECT 1 AS x) SELECT name FROM t_res WHERE id = 1",
      "SELECT name FROM t_res WHERE id = 1 UNION ALL SELECT 'x'",
      "SELECT name FROM t_res WHERE id > 1",
  };
  for (const std::string& q : ineligible_queries) {
    auto b = ParseAndBind(db.get(), txn.get(), q);
    ASSERT_TRUE(b.ok()) << q << " err: " << b.status().message();
    auto pt = PointPlanner::TryBuildPointSelectPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(pt.ok()) << q;
    EXPECT_EQ(pt.value(), nullptr) << "Should be ineligible: " << q;
  }

  // `enable_indexscan = false` disables `PointPlan`.
  {
    OptimizerContext no_idx_ctx = opt_ctx;
    no_idx_ctx.config.toggles.enable_indexscan = false;
    auto b = ParseAndBind(db.get(), txn.get(),
                          "SELECT name FROM t_res WHERE id = 1");
    ASSERT_TRUE(b.ok());
    auto pt = PointPlanner::TryBuildPointSelectPlan(*b.value(), no_idx_ctx);
    ASSERT_TRUE(pt.ok());
    EXPECT_EQ(pt.value(), nullptr);
  }

  ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
}

// =============================================================================
// 5. Read-Your-Own-Writes (RYOW) & SERIALIZABLE SSI Write-Skew (`40001`)
// =============================================================================

TEST(PointExecutorTest, RyowAndSerializableSsiParity) {
  TempDirGuard dir("ryow_ssi");
  auto db = OpenTestDb(dir);
  ASSERT_NE(db, nullptr);
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE t_acc ("
                            "  id INT PRIMARY KEY,"
                            "  tag TEXT UNIQUE,"
                            "  bal INT NOT NULL"
                            ")")
                  .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO t_acc VALUES (1, 'a1', 100), (2, 'a2', 100)")
          .ok());

  auto run_point = [&](Transaction* txn, std::string_view sql,
                       std::vector<Value>* out_row) -> Result<bool> {
    auto b = ParseAndBind(db.get(), txn, sql);
    if (!b.ok()) {
      return b.status();
    }
    const OptimizerContext opt_ctx = MakeOptCtx(db.get(), txn);
    auto plan_res = PointPlanner::TryBuildPointSelectPlan(*b.value(), opt_ctx);
    if (!plan_res.ok()) {
      return plan_res.status();
    }
    if (plan_res.value() == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR, "expected PointPlan");
    }
    ExecContext exec_ctx;
    exec_ctx.services.catalog = db->catalog();
    exec_ctx.config.txn = txn;
    return ExecutePointSelect(*plan_res.value(), txn, exec_ctx, out_row);
  };

  auto run_dml = [&](Transaction* txn, std::string_view sql) -> Status {
    auto b = ParseAndBind(db.get(), txn, sql);
    if (!b.ok()) {
      return b.status();
    }
    const OptimizerContext opt_ctx = MakeOptCtx(db.get(), txn);
    auto dml_res =
        PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    if (!dml_res.ok()) {
      return dml_res.status();
    }
    if (dml_res.value() == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR, "expected PointDML plan");
    }
    ExecContext exec_ctx;
    exec_ctx.services.catalog = db->catalog();
    exec_ctx.config.txn = txn;
    auto exec_res =
        PipelineBuilder::BuildExecutor(*dml_res.value(), txn, db->catalog(),
                                       /*collect_telemetry=*/false, &exec_ctx);
    if (!exec_res.ok()) {
      return exec_res.status();
    }
    if (Status st = exec_res.value()->Execute(); !st.ok()) {
      return st;
    }
    return txn->CommitStatement();
  };

  // Part A: RYOW inside an uncommitted transaction (INSERT, UPDATE, DELETE)
  // observed identically through PK and unique-index `ExecutePointSelect`.
  {
    auto txn = db->txn_manager()->Begin();
    ASSERT_NE(txn, nullptr);

    ASSERT_TRUE(
        run_dml(txn.get(), "INSERT INTO t_acc VALUES (3, 'a3', 300)").ok());
    std::vector<Value> row;
    auto found =
        run_point(txn.get(), "SELECT bal FROM t_acc WHERE id = 3", &row);
    ASSERT_TRUE(found.ok());
    ASSERT_TRUE(found.value());
    EXPECT_EQ(row[0].GetInt4(), 300);

    found =
        run_point(txn.get(), "SELECT bal FROM t_acc WHERE tag = 'a3'", &row);
    ASSERT_TRUE(found.ok());
    ASSERT_TRUE(found.value());
    EXPECT_EQ(row[0].GetInt4(), 300);

    ASSERT_TRUE(
        run_dml(txn.get(),
                "UPDATE t_acc SET bal = 350, tag = 'a3_new' WHERE id = 3")
            .ok());
    found = run_point(txn.get(), "SELECT bal FROM t_acc WHERE id = 3", &row);
    ASSERT_TRUE(found.ok());
    ASSERT_TRUE(found.value());
    EXPECT_EQ(row[0].GetInt4(), 350);

    found =
        run_point(txn.get(), "SELECT bal FROM t_acc WHERE tag = 'a3'", &row);
    ASSERT_TRUE(found.ok());
    EXPECT_FALSE(found.value());

    found = run_point(txn.get(), "SELECT bal FROM t_acc WHERE tag = 'a3_new'",
                      &row);
    ASSERT_TRUE(found.ok());
    ASSERT_TRUE(found.value());
    EXPECT_EQ(row[0].GetInt4(), 350);

    ASSERT_TRUE(run_dml(txn.get(), "DELETE FROM t_acc WHERE id = 3").ok());
    found = run_point(txn.get(), "SELECT bal FROM t_acc WHERE id = 3", &row);
    ASSERT_TRUE(found.ok());
    EXPECT_FALSE(found.value());

    db->txn_manager()->Abort(txn.get());
  }

  // Part B: SERIALIZABLE SSI write-skew detection (`40001`) when both
  // transactions read via `ExecutePointSelect` (PK path).
  {
    auto t1 = db->txn_manager()->Begin(IsolationLevel::SERIALIZABLE);
    auto t2 = db->txn_manager()->Begin(IsolationLevel::SERIALIZABLE);
    ASSERT_NE(t1, nullptr);
    ASSERT_NE(t2, nullptr);

    std::vector<Value> r1;
    std::vector<Value> r2;
    auto f1 = run_point(t1.get(), "SELECT bal FROM t_acc WHERE id = 1", &r1);
    ASSERT_TRUE(f1.ok() && f1.value());
    auto f2 = run_point(t2.get(), "SELECT bal FROM t_acc WHERE id = 2", &r2);
    ASSERT_TRUE(f2.ok() && f2.value());

    ASSERT_TRUE(
        run_dml(t1.get(), "UPDATE t_acc SET bal = 50 WHERE id = 2").ok());
    ASSERT_TRUE(
        run_dml(t2.get(), "UPDATE t_acc SET bal = 50 WHERE id = 1").ok());

    const Status c1 = db->txn_manager()->Commit(t1.get());
    const Status c2 = db->txn_manager()->Commit(t2.get());
    EXPECT_TRUE(c1.ok()) << c1.message();
    EXPECT_FALSE(c2.ok());
    EXPECT_EQ(c2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  }

  // Part C: SERIALIZABLE SSI write-skew detection (`40001`) when reading via
  // unique secondary index `ExecutePointSelect`.
  {
    auto t1 = db->txn_manager()->Begin(IsolationLevel::SERIALIZABLE);
    auto t2 = db->txn_manager()->Begin(IsolationLevel::SERIALIZABLE);
    ASSERT_NE(t1, nullptr);
    ASSERT_NE(t2, nullptr);

    std::vector<Value> r1;
    std::vector<Value> r2;
    auto f1 =
        run_point(t1.get(), "SELECT bal FROM t_acc WHERE tag = 'a1'", &r1);
    ASSERT_TRUE(f1.ok() && f1.value());
    auto f2 =
        run_point(t2.get(), "SELECT bal FROM t_acc WHERE tag = 'a2'", &r2);
    ASSERT_TRUE(f2.ok() && f2.value());

    ASSERT_TRUE(
        run_dml(t1.get(), "UPDATE t_acc SET bal = 10 WHERE tag = 'a2'").ok());
    ASSERT_TRUE(
        run_dml(t2.get(), "UPDATE t_acc SET bal = 10 WHERE tag = 'a1'").ok());

    const Status c1 = db->txn_manager()->Commit(t1.get());
    const Status c2 = db->txn_manager()->Commit(t2.get());
    EXPECT_TRUE(c1.ok()) << c1.message();
    EXPECT_FALSE(c2.ok());
    EXPECT_EQ(c2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  }
}

// =============================================================================
// 6. Point DML Bypass (`INSERT VALUES`, PK & Unique-Index `UPDATE` / `DELETE`)
// =============================================================================

TEST(PointExecutorTest, PointDmlBypassInsertUpdateDelete) {
  TempDirGuard dir("point_dml");
  auto db = OpenTestDb(dir);
  ASSERT_NE(db, nullptr);
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE t_dml ("
                            "  id INT PRIMARY KEY,"
                            "  code TEXT UNIQUE,"
                            "  qty INT NOT NULL DEFAULT 10 CHECK (qty >= 0),"
                            "  note TEXT"
                            ")")
                  .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE t_other (id INT PRIMARY KEY)").ok());

  auto exec_dml_plan = [&](Transaction* txn, const PhysicalPlanNode& plan,
                           const std::vector<Value>& params = {})
      -> Result<std::pair<uint64_t, std::vector<std::vector<Value>>>> {
    ExecContext exec_ctx;
    exec_ctx.services.catalog = db->catalog();
    exec_ctx.config.txn = txn;
    exec_ctx.config.params = params.empty() ? nullptr : &params;

    auto exec_res = PipelineBuilder::BuildExecutor(
        plan, txn, db->catalog(), /*collect_telemetry=*/false, &exec_ctx);
    if (!exec_res.ok()) {
      return exec_res.status();
    }
    if (Status st = exec_res.value()->Execute(); !st.ok()) {
      return st;
    }
    if (Status st = txn->CommitStatement(); !st.ok()) {
      return st;
    }
    return std::make_pair(exec_res.value()->rows_affected(),
                          exec_res.value()->TakeResultRows());
  };

  auto txn = db->txn_manager()->Begin();
  ASSERT_NE(txn, nullptr);
  const OptimizerContext opt_ctx = MakeOptCtx(db.get(), txn.get());

  // 6a. INSERT VALUES with DEFAULT + RETURNING -> PhysicalValues -> PhysicalInsert -> PhysicalProjection.
  {
    auto b = ParseAndBind(
        db.get(), txn.get(),
        "INSERT INTO t_dml (id, code, note) VALUES (1, 'c1', 'hello') "
        "RETURNING id, qty, note");
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto plan_res =
        PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(plan_res.ok()) << plan_res.status().message();
    ASSERT_NE(plan_res.value(), nullptr);

    EXPECT_EQ(plan_res.value()->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(plan_res.value()->children.size(), 1u);
    EXPECT_EQ(plan_res.value()->children[0]->kind, PhysicalPlanKind::INSERT);
    ASSERT_EQ(plan_res.value()->children[0]->children.size(), 1u);
    EXPECT_EQ(plan_res.value()->children[0]->children[0]->kind,
              PhysicalPlanKind::VALUES);

    auto run = exec_dml_plan(txn.get(), *plan_res.value());
    ASSERT_TRUE(run.ok()) << run.status().message();
    EXPECT_EQ(run.value().first, 1u);
    ASSERT_EQ(run.value().second.size(), 1u);
    EXPECT_EQ(run.value().second[0][0].GetInt4(), 1);
    EXPECT_EQ(run.value().second[0][1].GetInt4(), 10);
    EXPECT_EQ(run.value().second[0][2].GetText(), "hello");
  }

  // 6b. INSERT VALUES CHECK constraint violation (`23514`) enforced identically.
  {
    auto b = ParseAndBind(db.get(), txn.get(),
                          "INSERT INTO t_dml VALUES (2, 'c2', -5, 'bad')");
    ASSERT_TRUE(b.ok());
    auto plan_res =
        PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(plan_res.ok());
    ASSERT_NE(plan_res.value(), nullptr);
    EXPECT_EQ(plan_res.value()->kind, PhysicalPlanKind::INSERT);

    auto run = exec_dml_plan(txn.get(), *plan_res.value());
    EXPECT_FALSE(run.ok());
    EXPECT_EQ(run.status().sql_state(), SqlState::CHECK_VIOLATION);
    txn->RollbackStatement();
  }

  // Insert second row for unique-index UPDATE & DELETE tests.
  {
    auto b = ParseAndBind(db.get(), txn.get(),
                          "INSERT INTO t_dml VALUES (2, 'c2', 20, 'second')");
    ASSERT_TRUE(b.ok());
    auto plan_res =
        PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(plan_res.ok() && plan_res.value() != nullptr);
    auto run = exec_dml_plan(txn.get(), *plan_res.value());
    ASSERT_TRUE(run.ok()) << run.status().message();
  }

  // 6c. PK Point UPDATE with residual filter & RETURNING: verifies full table
  // width non-covering IndexScan + Filter + Update (with EPQ predicate) + Proj.
  {
    auto b = ParseAndBind(
        db.get(), txn.get(),
        "UPDATE t_dml SET qty = qty + 5 WHERE id = 1 AND note = 'hello' "
        "RETURNING id, qty");
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto plan_res =
        PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(plan_res.ok()) << plan_res.status().message();
    ASSERT_NE(plan_res.value(), nullptr);

    EXPECT_EQ(plan_res.value()->kind, PhysicalPlanKind::PROJECTION);
    const auto& upd =
        static_cast<const PhysicalUpdateNode&>(*plan_res.value()->children[0]);
    EXPECT_EQ(upd.kind, PhysicalPlanKind::UPDATE);
    EXPECT_NE(upd.where_predicate, nullptr);
    EXPECT_EQ(upd.children[0]->kind, PhysicalPlanKind::FILTER);
    const auto& scan = static_cast<const PhysicalIndexScanNode&>(
        *upd.children[0]->children[0]);
    EXPECT_EQ(scan.kind, PhysicalPlanKind::INDEX_SCAN);
    EXPECT_FALSE(scan.spec.is_covering);
    EXPECT_FALSE(scan.spec.index.has_value());
    EXPECT_EQ(scan.projected_col_indices.size(), 4u);

    auto run = exec_dml_plan(txn.get(), *plan_res.value());
    ASSERT_TRUE(run.ok()) << run.status().message();
    EXPECT_EQ(run.value().first, 1u);
    ASSERT_EQ(run.value().second.size(), 1u);
    EXPECT_EQ(run.value().second[0][0].GetInt4(), 1);
    EXPECT_EQ(run.value().second[0][1].GetInt4(), 15);
  }

  // 6d. Unique-index Point UPDATE (2-node: IndexScan -> Update).
  {
    auto b = ParseAndBind(
        db.get(), txn.get(),
        "UPDATE t_dml SET note = 'updated_via_u' WHERE code = 'c2'");
    ASSERT_TRUE(b.ok());
    auto plan_res =
        PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(plan_res.ok());
    ASSERT_NE(plan_res.value(), nullptr);
    EXPECT_EQ(plan_res.value()->kind, PhysicalPlanKind::UPDATE);
    const auto& scan = static_cast<const PhysicalIndexScanNode&>(
        *plan_res.value()->children[0]);
    EXPECT_EQ(scan.kind, PhysicalPlanKind::INDEX_SCAN);
    EXPECT_FALSE(scan.spec.is_covering);
    ASSERT_TRUE(scan.spec.index.has_value());
    EXPECT_EQ(scan.projected_col_indices.size(), 4u);

    auto run = exec_dml_plan(txn.get(), *plan_res.value());
    ASSERT_TRUE(run.ok()) << run.status().message();
    EXPECT_EQ(run.value().first, 1u);
  }

  // 6e. Unique-index Point DELETE with RETURNING + PK Point DELETE.
  {
    auto b =
        ParseAndBind(db.get(), txn.get(),
                     "DELETE FROM t_dml WHERE code = 'c2' RETURNING id, note");
    ASSERT_TRUE(b.ok());
    auto plan_res =
        PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(plan_res.ok());
    ASSERT_NE(plan_res.value(), nullptr);
    EXPECT_EQ(plan_res.value()->kind, PhysicalPlanKind::PROJECTION);
    const auto& del =
        static_cast<const PhysicalDeleteNode&>(*plan_res.value()->children[0]);
    EXPECT_EQ(del.kind, PhysicalPlanKind::DELETE);
    EXPECT_NE(del.where_predicate, nullptr);
    EXPECT_EQ(del.target_col_slots.size(), 4u);
    const auto& scan =
        static_cast<const PhysicalIndexScanNode&>(*del.children[0]);
    EXPECT_FALSE(scan.spec.is_covering);
    ASSERT_TRUE(scan.spec.index.has_value());
    EXPECT_EQ(scan.projected_col_indices.size(), 4u);

    auto run = exec_dml_plan(txn.get(), *plan_res.value());
    ASSERT_TRUE(run.ok()) << run.status().message();
    EXPECT_EQ(run.value().first, 1u);
    ASSERT_EQ(run.value().second.size(), 1u);
    EXPECT_EQ(run.value().second[0][0].GetInt4(), 2);
    EXPECT_EQ(run.value().second[0][1].GetText(), "updated_via_u");
  }

  {
    auto b =
        ParseAndBind(db.get(), txn.get(), "DELETE FROM t_dml WHERE id = 1");
    ASSERT_TRUE(b.ok());
    auto plan_res =
        PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(plan_res.ok() && plan_res.value() != nullptr);
    EXPECT_EQ(plan_res.value()->kind, PhysicalPlanKind::DELETE);
    auto run = exec_dml_plan(txn.get(), *plan_res.value());
    ASSERT_TRUE(run.ok()) << run.status().message();
    EXPECT_EQ(run.value().first, 1u);
  }

  // 6f. Ineligible DML shapes MUST return `nullptr`.
  const std::vector<std::string> ineligible_dml = {
      "INSERT INTO t_dml VALUES (10, 'x', 1, 'a') ON CONFLICT DO NOTHING",
      "INSERT INTO t_dml SELECT id, 'k', 1, 'a' FROM t_other",
      "INSERT INTO t_dml VALUES ((SELECT 10), 'x', 1, 'a')",
      "WITH c AS (SELECT 10 AS id) INSERT INTO t_dml VALUES (10, 'x', 1, 'a')",
      "UPDATE t_dml SET qty = 1 FROM t_other WHERE t_dml.id = t_other.id",
      "UPDATE t_dml SET qty = (SELECT 1) WHERE id = 1",
      "WITH c AS (SELECT 1) UPDATE t_dml SET qty = 1 WHERE id = 1",
      "UPDATE t_dml SET qty = 1 WHERE qty = 5",
      "DELETE FROM t_dml USING t_other WHERE t_dml.id = t_other.id",
      "DELETE FROM t_dml WHERE id = (SELECT 1)",
      "WITH c AS (SELECT 1) DELETE FROM t_dml WHERE id = 1",
      "DELETE FROM t_dml WHERE qty = 5",
  };
  for (const std::string& q : ineligible_dml) {
    auto b = ParseAndBind(db.get(), txn.get(), q);
    ASSERT_TRUE(b.ok()) << q << " err: " << b.status().message();
    auto pt = PointPlanner::TryBuildPointDmlPhysicalPlan(*b.value(), opt_ctx);
    ASSERT_TRUE(pt.ok()) << q;
    EXPECT_EQ(pt.value(), nullptr) << "Should be ineligible DML: " << q;
  }

  ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
}

// =============================================================================
// 7. Regression Parity: NULL Key Short-Circuit & Recursive NUMERIC Param Casts
// =============================================================================

TEST(PointExecutorTest, NullKeyShortCircuitAndRecursiveNumericParamRescale) {
  TempDirGuard dir("review_regressions");
  auto db = OpenTestDb(dir);
  ASSERT_NE(db, nullptr);
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE t_pair_pk ("
                            "  k1 INT NOT NULL,"
                            "  k2 INT NOT NULL,"
                            "  val TEXT,"
                            "  PRIMARY KEY (k1, k2)"
                            ")")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t_pair_pk VALUES (1, 2, 'ok')").ok());

  ASSERT_TRUE(
      sess->Execute("CREATE TYPE num_pair AS (label TEXT, amt NUMERIC(10, 2))")
          .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE t_nested_num ("
                            "  id INT PRIMARY KEY,"
                            "  arr_col NUMERIC(10, 2)[],"
                            "  rec_col num_pair"
                            ")")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t_nested_num VALUES "
                            "(1, ARRAY[12.50, 3.25]::numeric(10, 2)[], "
                            "    ROW('item', 42.75)::num_pair)")
                  .ok());

  auto txn = db->txn_manager()->Begin();
  ASSERT_NE(txn, nullptr);

  // 1. Composite PK where the first key is NULL and the second key would fault
  //    with division-by-zero (`1 / $2` with `$2 = 0`): must break immediately
  //    on the first NULL key and return 0 rows identically to
  //    `PhysicalIndexScan::EvaluateSpecRanges`.
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT val FROM t_pair_pk WHERE k1 = $1 AND k2 = (1 / $2)",
      {Value::Null(TypeId::INT4), Value::MakeInt4(0)},
      {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4}},
      /*expect_covering=*/false, /*expect_unique_index=*/false);

  // 2. Recursive `NUMERIC` precision/scale rescaling on `ARRAY<NUMERIC>` and
  //    `STRUCT<..., NUMERIC>` bound parameters: caller supplies `NUMERIC(18, 6)`
  //    while the bound parameter expects `NUMERIC(10, 2)`.
  const LogicalType num_18_6 = LogicalType::Numeric(18, 6);
  const LogicalType num_10_2 = LogicalType::Numeric(10, 2);
  const LogicalType arr_18_6 = LogicalType::Array(num_18_6);
  const LogicalType arr_10_2 = LogicalType::Array(num_10_2);

  Value arr_param =
      Value::MakeArray(arr_18_6, {Value::MakeNumeric(12500000, 18, 6),
                                  Value::MakeNumeric(3250000, 18, 6)});
  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id, $1 AS echoed FROM t_nested_num WHERE id = 1 AND arr_col = $1",
      {arr_param}, {arr_10_2}, /*expect_covering=*/false,
      /*expect_unique_index=*/false);

  auto tbl_res = db->catalog()->GetTable("public", "t_nested_num");
  ASSERT_TRUE(tbl_res.ok());
  const LogicalType rec_type = tbl_res.value()->columns[2].type;
  ASSERT_EQ(rec_type.id, TypeId::STRUCT);
  const auto* rec_info = rec_type.GetStructInfo();
  ASSERT_NE(rec_info, nullptr);

  std::vector<StructField> wide_fields = rec_info->fields;
  wide_fields[1].type = num_18_6;
  const LogicalType wide_struct_type = LogicalType::Struct(
      std::move(wide_fields), rec_info->type_name, rec_info->type_oid);
  Value struct_param = Value::MakeStruct(
      wide_struct_type,
      {Value::MakeText("item"), Value::MakeNumeric(42750000, 18, 6)});

  ExpectPointAndPipelineParity(
      db.get(), txn.get(),
      "SELECT id, $1 AS echoed FROM t_nested_num WHERE id = 1 AND rec_col = $1",
      {struct_param}, {rec_type}, /*expect_covering=*/false,
      /*expect_unique_index=*/false);

  ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
}

}  // namespace
}  // namespace rocksql
