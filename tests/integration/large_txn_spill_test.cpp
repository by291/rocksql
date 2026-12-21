// =============================================================================
// tests/integration/large_txn_spill_test.cpp — Spill Integration Tests
// =============================================================================
//
// Embedded Tier-1b verification for Large-Transaction Memory
// Governance & Spill-to-Disk across TxnWriteBuffer, PhysicalUpdate, Catalog
// index backfill, Savepoints, SQLSTATE 53400 hard caps, crash-recovery
// cleanup, and Group Commit `force_solo` isolation:
//
//   1. InsertSelectSelfAndCreateIndexBackfillAcrossSpill:
//      Verifies simultaneous `TxnIterator` scan + spilled `TxnWriteBuffer`
//      writes (`PhysicalSeqScan -> PhysicalProjection -> PhysicalInsert`
//      self-insert AND transactional `CREATE INDEX` backfill) keep active
//      iterators valid across statement spills, support pre-commit RYOW and
//      `IndexScan`, survive Database reopen, and leave zero `.spill` files.
//   2. PhysicalUpdateStreamingFastPathAndSpilledPkUniqueShift:
//      Verifies non-PK/non-UNIQUE `PhysicalUpdate` streams directly into
//      `TxnWriteBuffer` creating zero `upd_*.spill` files even when
//      `TxnWriteBuffer` itself spills, while PK-shifting and UNIQUE-shifting
//      slow paths spill `upd_*.spill` files, compact across `>= 16` runs,
//      allow vacated-key reuse across runs, reject cross-run duplicate targets
//      with `23505`, and persist accurately across reopen.
//   3. SpilledSavepointRollbackRestoresCommittedRowsAndRestart:
//      Verifies `SAVEPOINT` -> spilled `UPDATE`/`DELETE`/`INSERT` -> `ROLLBACK
//      TO SAVEPOINT` restores pre-savepoint committed RocksDB row visibility
//      (`ERASED` shadowing without tombstoning underlying committed rows),
//      unlinks `undo` spill files on `RELEASE`, commits subsequent writes,
//      survives reopen, and leaks zero `.spill` files.
//   4. HardWriteCap53400RollbackAndCrashSpillCleanup:
//      Verifies `txn_max_write_bytes` enforcement (`53400`) across bulk
//      `INSERT`, streaming `UPDATE`, and PK-shifting `UPDATE` (early fail-fast
//      inside `PhysicalUpdate::Consume()`), `ROLLBACK TO SAVEPOINT` recovery,
//      zero leaked `.spill` files, and boot-time cleanup of pre-planted stale
//      `txn_*.spill` / `upd_*.spill` files in `Database::Open()`.
//   5. SpilledLargeTxnCommitsSoloAlongsideConcurrentSmallWriters:
//      Verifies spilled transactions set `force_solo` and never coalesce with
//      each other or with concurrent small writers under Group Commit
//      (`group_commit_delay_us = 2000`), while small writers still coalesce and
//      all durable state survives reopen with zero leftover `.spill` files.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/operators/dml_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

DbConfig MakeSpillDbConfig(const std::filesystem::path& data_dir,
                           uint64_t spill_bytes, uint64_t max_write_bytes) {
  DbConfig cfg;
  cfg.data_dir = data_dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.txn_buffer_spill_bytes = spill_bytes;
  cfg.txn_max_write_bytes = max_write_bytes;
  return cfg;
}

size_t CountSpillFilesWithPrefix(const std::filesystem::path& tmp_dir,
                                 std::string_view prefix) {
  if (!std::filesystem::exists(tmp_dir)) {
    return 0;
  }
  size_t count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string name = entry.path().filename().string();
    if (name.ends_with(".spill") &&
        (prefix.empty() || std::string_view(name).starts_with(prefix))) {
      ++count;
    }
  }
  return count;
}

size_t CountSpillFiles(const std::filesystem::path& tmp_dir) {
  return CountSpillFilesWithPrefix(tmp_dir, "");
}

QueryResult MustExecOne(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << sql << " failed: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
}

int32_t QueryInt4Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt4();
}

int64_t QueryInt8Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt8();
}

std::string QueryTextScalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return {};
  }
  return qr.rows[0][0].GetText();
}

std::string ExplainText(Session* sess, std::string_view sql) {
  QueryResult qr =
      MustExecOne(sess, std::string("EXPLAIN ") + std::string(sql));
  std::string out;
  for (size_t i = 0; i < qr.rows.size(); ++i) {
    if (i > 0) {
      out.push_back('\n');
    }
    if (!qr.rows[i].empty()) {
      out.append(qr.rows[i][0].GetText());
    }
  }
  return out;
}

std::string MakePaddedTag(int id, size_t pad_len, std::string_view prefix) {
  std::string out(prefix);
  out += "_" + std::to_string(id) + "_";
  if (out.size() < pad_len) {
    out.append(pad_len - out.size(), static_cast<char>('a' + (id % 26)));
  }
  return out;
}

// Builds a single multi-row `INSERT INTO t VALUES ...` statement inserting
// `(id, grp, val)` rows for `id in [start_id, start_id + count)`.
std::string BuildBulkIdGrpValInsertSql(std::string_view table, int start_id,
                                       int count, int grp_mod, size_t pad_len,
                                       std::string_view tag_prefix) {
  std::string sql = "INSERT INTO " + std::string(table) + " VALUES ";
  sql.reserve(static_cast<size_t>(count) * (pad_len + 32) + 64);
  for (int i = 0; i < count; ++i) {
    const int id = start_id + i;
    if (i > 0) {
      sql += ", ";
    }
    sql += "(" + std::to_string(id) + ", " + std::to_string(id % grp_mod) +
           ", '" + MakePaddedTag(id, pad_len, tag_prefix) + "')";
  }
  return sql;
}

// Builds `INSERT INTO t VALUES (id, u, v, pad)` for tables with both a UNIQUE
// column `u` and a non-unique indexed column `v`.
std::string BuildBulkFourColInsertSql(std::string_view table, int start_id,
                                      int count, size_t pad_len,
                                      std::string_view tag_prefix) {
  std::string sql = "INSERT INTO " + std::string(table) + " VALUES ";
  sql.reserve(static_cast<size_t>(count) * (pad_len + 40) + 64);
  for (int i = 0; i < count; ++i) {
    const int id = start_id + i;
    if (i > 0) {
      sql += ", ";
    }
    sql += "(" + std::to_string(id) + ", " + std::to_string(id) + ", " +
           std::to_string(id * 10) + ", '" +
           MakePaddedTag(id, pad_len, tag_prefix) + "')";
  }
  return sql;
}

// Executes a parsed/bound/planned single-statement DML SQL string directly on
// an explicit `Transaction` (outside `Session`) so callers can inspect spill
// buffers and `<data_dir>/tmp` between statements and before commit.
Status RunDmlSqlOnTxn(Database* db, Transaction* txn, std::string_view sql) {
  auto stmts = Parser::Parse(sql);
  if (!stmts.ok()) {
    return stmts.status();
  }
  if (stmts.value().size() != 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RunDmlSqlOnTxn expected exactly 1 statement");
  }
  auto bound = Binder::Bind(*stmts.value()[0], db->catalog()->View());
  if (!bound.ok()) {
    return bound.status();
  }
  auto log = Planner::CreateLogicalPlan(*bound.value());
  if (!log.ok()) {
    return log.status();
  }
  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  opt_ctx.snapshot_read_ts = txn->read_ts();
  auto opt = Planner::OptimizeLogicalPlan(std::move(log).value(), opt_ctx);
  auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
  if (!phys.ok()) {
    return phys.status();
  }
  auto exec = PipelineBuilder::BuildExecutor(*phys.value(), txn, db->catalog());
  if (!exec.ok()) {
    return exec.status();
  }
  return exec.value()->Execute();
}

// Helper holding a constructed `PhysicalSeqScan -> PhysicalUpdate` pair whose
// `Consume()` phase has finished (and whose `PhysicalSeqScan` iterator is
// already closed) so tests can inspect `<data_dir>/tmp` BEFORE calling
// `Finalize()`.
struct PreparedUpdateRun {
  std::unique_ptr<PhysicalUpdate> sink;
  Status consume_status = Status::Ok();
};

PreparedUpdateRun RunUpdateConsumePhaseOnly(Database* db, Transaction* txn,
                                            std::string_view update_sql) {
  PreparedUpdateRun out;

  auto stmts = Parser::Parse(update_sql);
  if (!stmts.ok() || stmts.value().size() != 1) {
    out.consume_status =
        stmts.ok() ? Status::Error(SqlState::INTERNAL_ERROR, "expected 1 stmt")
                   : stmts.status();
    return out;
  }
  auto bound = Binder::Bind(*stmts.value()[0], db->catalog()->View());
  if (!bound.ok()) {
    out.consume_status = bound.status();
    return out;
  }
  auto log = Planner::CreateLogicalPlan(*bound.value());
  if (!log.ok()) {
    out.consume_status = log.status();
    return out;
  }
  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  opt_ctx.snapshot_read_ts = txn->read_ts();
  auto opt = Planner::OptimizeLogicalPlan(std::move(log).value(), opt_ctx);
  auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
  if (!phys.ok()) {
    out.consume_status = phys.status();
    return out;
  }
  if (phys.value()->kind != PhysicalPlanKind::UPDATE) {
    out.consume_status = Status::Error(SqlState::INTERNAL_ERROR,
                                       "expected PhysicalUpdateNode plan");
    return out;
  }

  const auto& upd_node = static_cast<const PhysicalUpdateNode&>(*phys.value());
  std::vector<uint32_t> full_cols;
  full_cols.reserve(upd_node.table->columns.size());
  for (uint32_t c = 0; c < upd_node.table->columns.size(); ++c) {
    full_cols.push_back(c);
  }

  std::vector<PhysicalUpdateAssignment> assigns;
  assigns.reserve(upd_node.assignments.size());
  for (const PhysicalUpdateAssignment& a : upd_node.assignments) {
    assigns.push_back(PhysicalUpdateAssignment{
        a.col_idx, a.value ? a.value->Clone() : nullptr});
  }

  PhysicalSeqScan scan(upd_node.table, std::move(full_cols), txn);
  out.sink = std::make_unique<PhysicalUpdate>(
      upd_node.table, std::move(assigns), txn,
      upd_node.where_predicate ? upd_node.where_predicate->Clone() : nullptr);

  DataChunk chunk;
  chunk.Initialize(scan.OutputTypes(), kStandardVectorSize);

  while (true) {
    chunk.Reset();
    auto get_res = scan.GetData(&chunk);
    if (!get_res.ok()) {
      scan.Close();
      out.consume_status = get_res.status();
      return out;
    }
    if (chunk.size() > 0) {
      auto c_res = out.sink->Consume(chunk);
      if (!c_res.ok()) {
        scan.Close();
        out.consume_status = c_res.status();
        return out;
      }
      if (c_res.value() == SinkResult::FINISHED) {
        break;
      }
    }
    if (get_res.value() == SourceResult::FINISHED) {
      break;
    }
  }

  scan.Close();
  return out;
}

}  // namespace

// =============================================================================
// 1. Simultaneous Scan + Write Spill (INSERT..SELECT Self) & CREATE INDEX
// =============================================================================

TEST(LargeTxnSpillTest, InsertSelectSelfAndCreateIndexBackfillAcrossSpill) {
  ScopedTempDir tmp("rocksql_p34_insert_select_create_idx_spill");
  const std::filesystem::path spill_dir = tmp.path / "tmp";
  const DbConfig cfg =
      MakeSpillDbConfig(tmp.path, /*spill_bytes=*/8192, /*max_write_bytes=*/0);

  // Seed 120 committed rows, then open an explicit transaction, stage
  // and commit-statement another 120 rows (spilling `committed_`), and run a
  // self-inserting `PhysicalSeqScan -> PhysicalProjection -> PhysicalInsert`
  // pipeline (`INSERT INTO t SELECT id + 1000, grp, val FROM t`) that scans
  // both RocksDB and spilled `committed_` via a live `TxnIterator` while
  // simultaneously spilling `stmt_` writes without invalidating the cursor.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    {
      auto setup = db->CreateSession();
      ASSERT_TRUE(setup
                      ->Execute("CREATE TABLE t ("
                                "id INT PRIMARY KEY, "
                                "grp INT NOT NULL, "
                                "val TEXT NOT NULL)")
                      .ok());
      ASSERT_TRUE(setup
                      ->Execute(BuildBulkIdGrpValInsertSql(
                          "t", /*start_id=*/1, /*count=*/120, /*grp_mod=*/10,
                          /*pad_len=*/160, "seed"))
                      .ok());
      EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
    }

    auto tbl_res = db->catalog()->GetTable("public", "t");
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    std::shared_ptr<const TableCatalogEntry> table = tbl_res.value();

    std::unique_ptr<Transaction> txn = db->txn_manager()->Begin();
    ASSERT_NE(txn, nullptr);

    // Stage rows 121..240 and promote to `committed_` so `committed_spill_`
    // contains spilled runs BEFORE the self-insert scan starts.
    ASSERT_TRUE(
        RunDmlSqlOnTxn(db.get(), txn.get(),
                       BuildBulkIdGrpValInsertSql("t", /*start_id=*/121,
                                                  /*count=*/120, /*grp_mod=*/10,
                                                  /*pad_len=*/160, "staged"))
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    const TxnBufferStats after_committed_spill = txn->write_buffer_stats();
    EXPECT_TRUE(after_committed_spill.has_spilled);
    EXPECT_GE(after_committed_spill.spill_count, 1u);
    EXPECT_LE(after_committed_spill.resident_mem_bytes,
              cfg.txn_buffer_spill_bytes);
    EXPECT_GE(CountSpillFilesWithPrefix(spill_dir, "txn_"), 1u);

    // Construct `INSERT INTO t SELECT id + 1000, grp, val FROM t` physical plan.
    std::vector<uint32_t> col_indices = {0, 1, 2};
    std::vector<ColumnSchema> scan_schema;
    scan_schema.reserve(3);
    for (uint32_t col_idx : col_indices) {
      scan_schema.push_back(ColumnSchema{table->columns[col_idx].name,
                                         table->columns[col_idx].type});
    }
    auto seq_scan =
        std::make_unique<PhysicalSeqScanNode>(table, col_indices, scan_schema);

    std::vector<std::unique_ptr<PhysicalExpr>> proj_exprs;
    proj_exprs.push_back(std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::ADD, LogicalType{TypeId::INT4},
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1000))));
    proj_exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(1u, LogicalType{TypeId::INT4}));
    proj_exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(2u, LogicalType{TypeId::TEXT}));

    auto proj = std::make_unique<PhysicalProjectionNode>(
        std::move(proj_exprs), scan_schema, std::move(seq_scan));
    auto ins_plan = std::make_unique<PhysicalInsertNode>(table, col_indices,
                                                         std::move(proj));

    auto exec_res =
        PipelineBuilder::BuildExecutor(*ins_plan, txn.get(), db->catalog());
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    ASSERT_TRUE(exec_res.value()->Execute().ok());

    // Simultaneous scan + insert must spill statement writes (`stmt_spill_`)
    // without invalidating `PhysicalSeqScan`'s active `TxnIterator`.
    const TxnBufferStats mid_stmt_stats = txn->write_buffer_stats();
    EXPECT_GT(mid_stmt_stats.spill_count, after_committed_spill.spill_count);
    EXPECT_GE(CountSpillFilesWithPrefix(spill_dir, "txn_"), 2u);

    ASSERT_TRUE(txn->CommitStatement().ok());
    EXPECT_LE(txn->write_buffer_stats().resident_mem_bytes,
              cfg.txn_buffer_spill_bytes);
    EXPECT_EQ(txn->write_buffer_stats().committed_count, 360u);

    // Verify RYOW inside `txn` across RocksDB (`1..120`), spilled `committed_`
    // (`121..240`), and self-inserted (`1001..1240`) rows before commit.
    auto cnt_pipe_res = [&]() -> Result<size_t> {
      auto stmts = Parser::Parse("SELECT COUNT(*) FROM t");
      auto bound = Binder::Bind(*stmts.value()[0], db->catalog()->View());
      OptimizerContext opt_ctx;
      opt_ctx.catalog = db->catalog()->View();
      opt_ctx.snapshot_read_ts = txn->read_ts();
      auto log = Planner::OptimizeLogicalPlan(
          Planner::CreateLogicalPlan(*bound.value()).value(), opt_ctx);
      auto phys = Planner::CreatePhysicalPlan(*log.get(), opt_ctx);
      auto exec = PipelineBuilder::BuildExecutor(*phys.value(), txn.get(),
                                                 db->catalog());
      if (!exec.ok()) {
        return exec.status();
      }
      if (Status st = exec.value()->Execute(); !st.ok()) {
        return st;
      }
      auto rows = exec.value()->TakeResultRows();
      return static_cast<size_t>(rows[0][0].GetInt8());
    }();
    ASSERT_TRUE(cnt_pipe_res.ok()) << cnt_pipe_res.status().message();
    EXPECT_EQ(cnt_pipe_res.value(), 480u);

    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    // In a Session explicit transaction, spill another bulk INSERT
    // (`2001..2160`) and execute transactional `CREATE INDEX` backfill across
    // both RocksDB rows and spilled `committed_` runs.
    auto s = db->CreateSession();
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s->Execute(BuildBulkIdGrpValInsertSql("t", /*start_id=*/2001,
                                              /*count=*/160, /*grp_mod=*/10,
                                              /*pad_len=*/160, "pre_idx"))
            .ok());
    EXPECT_GE(CountSpillFilesWithPrefix(spill_dir, "txn_"), 1u);

    ASSERT_TRUE(s->Execute("CREATE INDEX idx_t_grp ON t (grp)").ok());
    EXPECT_GE(CountSpillFilesWithPrefix(spill_dir, "txn_"), 1u);

    // RYOW queries BEFORE commit must see all 640 rows and use the new index
    // over spilled backfill entries.
    const std::string pre_commit_plan =
        ExplainText(s.get(), "SELECT id FROM t WHERE grp = 5");
    EXPECT_NE(pre_commit_plan.find("IndexScan"), std::string::npos)
        << pre_commit_plan;
    EXPECT_NE(pre_commit_plan.find("idx_t_grp"), std::string::npos)
        << pre_commit_plan;

    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), 640);
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t WHERE grp = 5"),
              64);

    ASSERT_TRUE(s->Execute("COMMIT").ok());
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
  }

  // Reopen Database and confirm all 640 rows, the index, and index
  // scan results survived restart cleanly with zero leftover `.spill` files.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    auto s = db->CreateSession();
    const std::string post_plan =
        ExplainText(s.get(), "SELECT id FROM t WHERE grp = 5");
    EXPECT_NE(post_plan.find("IndexScan"), std::string::npos) << post_plan;
    EXPECT_NE(post_plan.find("idx_t_grp"), std::string::npos) << post_plan;

    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), 640);
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t WHERE grp = 5"),
              64);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MIN(id) FROM t"), 1);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MAX(id) FROM t"), 2160);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT grp FROM t WHERE id = 1125"), 5);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT grp FROM t WHERE id = 2155"), 5);
  }
}

// =============================================================================
// 2. PhysicalUpdate Streaming Fast Path & Spilled PK / UNIQUE Shift Slow Path
// =============================================================================

TEST(LargeTxnSpillTest,
     PhysicalUpdateStreamingFastPathAndSpilledPkUniqueShift) {
  ScopedTempDir tmp("rocksql_p34_physical_update_spill");
  const std::filesystem::path spill_dir = tmp.path / "tmp";
  const DbConfig cfg =
      MakeSpillDbConfig(tmp.path, /*spill_bytes=*/4096, /*max_write_bytes=*/0);

  constexpr int kRowCount = 600;

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(s->Execute("CREATE TABLE t ("
                           "id INT PRIMARY KEY, "
                           "u INT NOT NULL, "
                           "v INT NOT NULL, "
                           "pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(s->Execute("CREATE UNIQUE INDEX idx_t_u ON t (u)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_t_v ON t (v)").ok());

    // Seed 600 rows across batches of 150 rows.
    for (int start = 1; start <= kRowCount; start += 150) {
      ASSERT_TRUE(s->Execute(BuildBulkFourColInsertSql("t", start, 150,
                                                       /*pad_len=*/150, "upd"))
                      .ok());
    }
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    // -------------------------------------------------------------------------
    // A. Streaming Fast Path (`!modifies_pk_ && !modifies_unique_index_`):
    //    Must create ZERO `upd_*.spill` files even when `TxnWriteBuffer`
    //    spills `txn_*_stmt_*.spill` during `Consume()`.
    // -------------------------------------------------------------------------
    {
      std::unique_ptr<Transaction> txn = db->txn_manager()->Begin();
      PreparedUpdateRun fast_run = RunUpdateConsumePhaseOnly(
          db.get(), txn.get(), "UPDATE t SET v = v + 1");
      ASSERT_TRUE(fast_run.consume_status.ok())
          << fast_run.consume_status.message();

      EXPECT_TRUE(txn->write_buffer_stats().has_spilled);
      EXPECT_GE(CountSpillFilesWithPrefix(spill_dir, "txn_"), 1u);
      EXPECT_EQ(CountSpillFilesWithPrefix(spill_dir, "upd_"), 0u);

      ASSERT_TRUE(fast_run.sink->Finalize().ok());
      EXPECT_EQ(fast_run.sink->rows_updated(),
                static_cast<uint64_t>(kRowCount));
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
      EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
    }

    // Verify exact updated non-unique index entries & untouched unique index.
    const std::string v_plan =
        ExplainText(s.get(), "SELECT id FROM t WHERE v = 2501");
    EXPECT_NE(v_plan.find("IndexScan"), std::string::npos) << v_plan;
    EXPECT_NE(v_plan.find("idx_t_v"), std::string::npos) << v_plan;
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE v = 2501"), 250);
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t WHERE v = 2500"),
              0);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE u = 250"), 250);
    EXPECT_EQ(QueryInt8Scalar(s.get(),
                              "SELECT COUNT(*) FROM t WHERE v = id * 10 + 1"),
              kRowCount);

    // -------------------------------------------------------------------------
    // B. PK-shifting Slow Path (`UPDATE t SET id = id + 1`):
    //    600 rows under `spill_bytes = 4096` spill plans, vacated keys, and
    //    target keys across > 16 runs (triggering `SortedSpillFile` run
    //    compaction in `UpdatePlanBuffer`), allow 599 overlapping vacated-key
    //    reuses across spilled runs, and unlink all `upd_*.spill` files on
    //    `Finalize()`.
    // -------------------------------------------------------------------------
    {
      std::unique_ptr<Transaction> txn = db->txn_manager()->Begin();
      PreparedUpdateRun pk_run = RunUpdateConsumePhaseOnly(
          db.get(), txn.get(), "UPDATE t SET id = id + 1");
      ASSERT_TRUE(pk_run.consume_status.ok())
          << pk_run.consume_status.message();

      // Before Finalize(): slow-path `upd_<tid>_{plans,vacated,targets}_*.spill`
      // files must exist on disk while `txn_` has buffered 0 committed keys.
      EXPECT_EQ(CountSpillFilesWithPrefix(spill_dir, "upd_"), 3u);
      EXPECT_EQ(txn->write_buffer_stats().committed_count, 0u);

      ASSERT_TRUE(pk_run.sink->Finalize().ok());
      EXPECT_EQ(pk_run.sink->rows_updated(), static_cast<uint64_t>(kRowCount));

      // After Finalize(): `upd_*.spill` must be unlinked immediately while
      // Phase C1/C2 filled and spilled `txn_`.
      EXPECT_EQ(CountSpillFilesWithPrefix(spill_dir, "upd_"), 0u);
      EXPECT_TRUE(txn->write_buffer_stats().has_spilled);
      EXPECT_GE(CountSpillFilesWithPrefix(spill_dir, "txn_"), 1u);

      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
      EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
    }

    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), kRowCount);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MIN(id) FROM t"), 2);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MAX(id) FROM t"), kRowCount + 1);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE u = 1"), 2);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE u = 600"), 601);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE v = 11"), 2);

    // -------------------------------------------------------------------------
    // C. UNIQUE-shifting Slow Path (`UPDATE t SET u = u + 100`):
    //    Spills across multiple runs, reuses vacated unique keys `101..600`,
    //    removes stale keys `1..100`, and persists cleanly.
    // -------------------------------------------------------------------------
    ASSERT_TRUE(s->Execute("UPDATE t SET u = u + 100").ok());
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MIN(u) FROM t"), 101);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MAX(u) FROM t"), 700);
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t WHERE u = 1"),
              0);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE u = 700"), 601);

    // -------------------------------------------------------------------------
    // D. Cross-run Duplicate Target Detection (`23505`):
    //    1) PK shift colliding across spilled runs (`id=2 -> 3` in first run
    //       vs `id=601 -> 3` in final run/mem caught in Step B0).
    //    2) PK shift colliding across `>= 16`-run compaction boundary
    //       (`id=2 -> 3` in Run 0 vs `id=500 -> 3` in a middle run).
    //    3) UNIQUE index shift colliding across spilled runs (`id=2` -> `u=201`
    //       in Run 0 vs `id=601` -> `u=201` in final run/mem).
    // -------------------------------------------------------------------------
    auto dup_pk_tail = s->Execute(
        "UPDATE t SET id = CASE WHEN id = 601 THEN 3 ELSE id + 1 END");
    EXPECT_FALSE(dup_pk_tail.ok());
    EXPECT_EQ(dup_pk_tail.status().sql_state(), SqlState::UNIQUE_VIOLATION);
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    auto dup_pk_mid = s->Execute(
        "UPDATE t SET id = CASE WHEN id = 500 THEN 3 ELSE id + 1 END");
    EXPECT_FALSE(dup_pk_mid.ok());
    EXPECT_EQ(dup_pk_mid.status().sql_state(), SqlState::UNIQUE_VIOLATION);
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    auto dup_uq_tail = s->Execute(
        "UPDATE t SET u = CASE WHEN id = 601 THEN 201 ELSE u + 100 END");
    EXPECT_FALSE(dup_uq_tail.ok());
    EXPECT_EQ(dup_uq_tail.status().sql_state(), SqlState::UNIQUE_VIOLATION);
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    // All 600 rows remain untouched after the rejected duplicate updates.
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), kRowCount);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MIN(id) FROM t"), 2);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MAX(id) FROM t"), 601);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MIN(u) FROM t"), 101);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MAX(u) FROM t"), 700);
  }

  // ---------------------------------------------------------------------------
  // E. Reopen Database & Confirm Full Persistence + Index Integrity
  // ---------------------------------------------------------------------------
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    auto s = db->CreateSession();
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), kRowCount);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MIN(id) FROM t"), 2);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MAX(id) FROM t"), 601);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MIN(u) FROM t"), 101);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MAX(u) FROM t"), 700);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MIN(v) FROM t"), 11);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT MAX(v) FROM t"), 6001);

    const std::string u_plan =
        ExplainText(s.get(), "SELECT id FROM t WHERE u = 450");
    EXPECT_NE(u_plan.find("IndexScan"), std::string::npos) << u_plan;
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE u = 450"), 351);

    const std::string v_plan =
        ExplainText(s.get(), "SELECT id FROM t WHERE v = 3501");
    EXPECT_NE(v_plan.find("IndexScan"), std::string::npos) << v_plan;
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE v = 3501"), 351);
  }
}

// =============================================================================
// 3. Spilled Savepoint Rollback Restores Committed Rows & Restart Durability
// =============================================================================

TEST(LargeTxnSpillTest,
     SpilledSavepointRollbackRestoresCommittedRowsAndRestart) {
  ScopedTempDir tmp("rocksql_p34_spilled_savepoint_restart");
  const std::filesystem::path spill_dir = tmp.path / "tmp";
  const DbConfig cfg =
      MakeSpillDbConfig(tmp.path, /*spill_bytes=*/4096, /*max_write_bytes=*/0);

  const std::string baseline_note = MakePaddedTag(0, 140, "base");
  const std::string post_sp_note(160, 'Z');

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(s->Execute("CREATE TABLE t ("
                           "id INT PRIMARY KEY, "
                           "v INT NOT NULL, "
                           "note TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_t_v ON t (v)").ok());

    // Seed 200 committed baseline rows (`v = id`).
    {
      std::string sql = "INSERT INTO t VALUES ";
      for (int i = 1; i <= 200; ++i) {
        if (i > 1) {
          sql += ", ";
        }
        sql += "(" + std::to_string(i) + ", " + std::to_string(i) + ", '" +
               baseline_note + "')";
      }
      ASSERT_TRUE(s->Execute(sql).ok());
    }

    ASSERT_TRUE(s->Execute("BEGIN").ok());

    // Pre-savepoint mutations: update 1..20 (`v = id + 1000`) and insert
    // 201..260 so pre-savepoint `committed_` already spills to disk.
    ASSERT_TRUE(s->Execute("UPDATE t SET v = v + 1000 WHERE id <= 20").ok());
    {
      std::string sql = "INSERT INTO t VALUES ";
      for (int i = 201; i <= 260; ++i) {
        if (i > 201) {
          sql += ", ";
        }
        sql += "(" + std::to_string(i) + ", " + std::to_string(i) + ", '" +
               baseline_note + "')";
      }
      ASSERT_TRUE(s->Execute(sql).ok());
    }
    EXPECT_GE(CountSpillFilesWithPrefix(spill_dir, "txn_"), 1u);

    ASSERT_TRUE(s->Execute("SAVEPOINT sp1").ok());

    // Post-savepoint large spilled mutations touching pre-existing committed
    // rows (UPDATE 21..180, DELETE 181..200), pre-sp rows (DELETE 221..260),
    // and brand-new rows (INSERT 301..420), spilling both `committed_` and
    // `undo_spill_`.
    ASSERT_TRUE(s->Execute("UPDATE t SET v = v + 5000, note = '" +
                           post_sp_note + "' WHERE id >= 21 AND id <= 180")
                    .ok());
    ASSERT_TRUE(s->Execute("DELETE FROM t WHERE id >= 181 AND id <= 200").ok());
    ASSERT_TRUE(s->Execute("DELETE FROM t WHERE id >= 221 AND id <= 260").ok());
    {
      std::string sql = "INSERT INTO t VALUES ";
      for (int i = 301; i <= 420; ++i) {
        if (i > 301) {
          sql += ", ";
        }
        sql += "(" + std::to_string(i) + ", " + std::to_string(i) + ", '" +
               post_sp_note + "')";
      }
      ASSERT_TRUE(s->Execute(sql).ok());
    }
    EXPECT_GE(CountSpillFilesWithPrefix(spill_dir, "txn_"), 2u);
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), 320);

    // `ROLLBACK TO SAVEPOINT sp1` must unwind spilled undo chunks and place
    // `ERASED` markers for post-savepoint inserts while restoring pre-sp1
    // snapshots for updated/deleted committed rows (NEVER leaving them
    // tombstoned!).
    ASSERT_TRUE(s->Execute("ROLLBACK TO SAVEPOINT sp1").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'T');

    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), 260);
    EXPECT_EQ(
        QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t WHERE v >= 5000"), 0);
    EXPECT_EQ(
        QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t WHERE id >= 301"), 0);

    // Check pre-sp1 updated rows (1..20), untouched/restored committed rows
    // (21..200), and pre-sp1 inserted rows (201..260).
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM t WHERE id = 15"), 1015);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM t WHERE id = 100"), 100);
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT note FROM t WHERE id = 100"),
              baseline_note);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM t WHERE id = 190"), 190);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE v = 190"), 190);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM t WHERE id = 250"), 250);

    // Perform a small post-rollback write, release `sp1` (unlinking undo spill
    // file immediately), and commit cleanly.
    ASSERT_TRUE(
        s->Execute("INSERT INTO t VALUES (999, 999, 'post_rb_small')").ok());
    ASSERT_TRUE(s->Execute("RELEASE SAVEPOINT sp1").ok());
    EXPECT_EQ(CountSpillFilesWithPrefix(spill_dir, "txn_"), 1u);

    ASSERT_TRUE(s->Execute("COMMIT").ok());
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
  }

  // Restart DB and verify exact persisted state + zero leaked spill files.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    auto s = db->CreateSession();
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), 261);
    EXPECT_EQ(
        QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t WHERE v >= 5000"), 0);
    EXPECT_EQ(
        QueryInt8Scalar(s.get(),
                        "SELECT COUNT(*) FROM t WHERE id >= 301 AND id < 999"),
        0);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM t WHERE id = 15"), 1015);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM t WHERE id = 100"), 100);
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT note FROM t WHERE id = 100"),
              baseline_note);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM t WHERE id = 190"), 190);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM t WHERE v = 190"), 190);
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT v FROM t WHERE id = 250"), 250);
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT note FROM t WHERE id = 999"),
              "post_rb_small");
  }
}

// =============================================================================
// 4. Hard Write Cap 53400, Savepoint Recovery & Crash-Recovery Spill Cleanup
// =============================================================================

TEST(LargeTxnSpillTest, HardWriteCap53400RollbackAndCrashSpillCleanup) {
  ScopedTempDir tmp("rocksql_p34_hard_cap_53400_cleanup");
  const std::filesystem::path spill_dir = tmp.path / "tmp";
  const DbConfig cfg = MakeSpillDbConfig(tmp.path, /*spill_bytes=*/4096,
                                         /*max_write_bytes=*/32768);

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto s = db->CreateSession();

    ASSERT_TRUE(s->Execute("CREATE TABLE t ("
                           "id INT PRIMARY KEY, "
                           "u INT NOT NULL, "
                           "v INT NOT NULL, "
                           "pad TEXT NOT NULL)")
                    .ok());
    ASSERT_TRUE(s->Execute("CREATE UNIQUE INDEX idx_t_u ON t (u)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_t_v ON t (v)").ok());

    // Seed 300 rows in small committed batches (50 rows ~13 KiB < 32 KiB each)
    // so committed data exceeds 32768 bytes across full-table updates.
    for (int start = 1; start <= 300; start += 50) {
      ASSERT_TRUE(s->Execute(BuildBulkFourColInsertSql("t", start, 50,
                                                       /*pad_len=*/160, "cap"))
                      .ok());
    }
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    // 1. Direct operator verification of early fail-fast `53400` inside
    //    `PhysicalUpdate::Consume()` on a PK-shifting update (`Finalize()`
    //    never reached, zero `upd_*.spill` files leaked).
    {
      std::unique_ptr<Transaction> txn = db->txn_manager()->Begin();
      PreparedUpdateRun pk_cap_run = RunUpdateConsumePhaseOnly(
          db.get(), txn.get(), "UPDATE t SET id = id + 10000");
      ASSERT_FALSE(pk_cap_run.consume_status.ok());
      EXPECT_EQ(pk_cap_run.consume_status.sql_state(),
                SqlState::CONFIGURATION_LIMIT_EXCEEDED);
      EXPECT_EQ(pk_cap_run.sink->rows_updated(), 0u);
      EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
      db->txn_manager()->Abort(txn.get());
    }

    // 2. Auto-commit bulk INSERT exceeding `txn_max_write_bytes` fails cleanly
    //    with `53400` and leaks zero spill files.
    auto auto_cap = s->Execute(
        BuildBulkFourColInsertSql("t", 5000, 150, /*pad_len=*/160, "auto"));
    ASSERT_FALSE(auto_cap.ok());
    EXPECT_EQ(auto_cap.status().sql_state(),
              SqlState::CONFIGURATION_LIMIT_EXCEEDED);
    EXPECT_EQ(s->TransactionStatusChar(), 'I');
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    // 3. Explicit transaction with `SAVEPOINT sp_small`: test `53400` on bulk
    //    `INSERT`, streaming `UPDATE`, and PK-shifting `UPDATE`, recovering
    //    after each via `ROLLBACK TO SAVEPOINT sp_small` and finally
    //    committing earlier smaller writes.
    ASSERT_TRUE(s->Execute("BEGIN").ok());
    ASSERT_TRUE(s->Execute(BuildBulkFourColInsertSql("t", 1001, 20,
                                                     /*pad_len=*/160, "pre_sp"))
                    .ok());
    ASSERT_TRUE(s->Execute("SAVEPOINT sp_small").ok());
    ASSERT_TRUE(s->Execute(BuildBulkFourColInsertSql(
                               "t", 1021, 20, /*pad_len=*/160, "post_sp"))
                    .ok());
    EXPECT_GE(CountSpillFiles(spill_dir), 1u);

    // 3a. Bulk INSERT -> 53400
    auto ins_cap = s->Execute(
        BuildBulkFourColInsertSql("t", 2001, 150, /*pad_len=*/160, "over"));
    ASSERT_FALSE(ins_cap.ok());
    EXPECT_EQ(ins_cap.status().sql_state(),
              SqlState::CONFIGURATION_LIMIT_EXCEEDED);
    EXPECT_EQ(s->TransactionStatusChar(), 'E');
    ASSERT_TRUE(s->Execute("ROLLBACK TO SAVEPOINT sp_small").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'T');

    // 3b. Streaming UPDATE (non-PK, non-UNIQUE) -> 53400
    const std::string big_pad(180, 'Q');
    auto stream_cap = s->Execute("UPDATE t SET v = v + 1, pad = '" + big_pad +
                                 "' WHERE id <= 300");
    ASSERT_FALSE(stream_cap.ok());
    EXPECT_EQ(stream_cap.status().sql_state(),
              SqlState::CONFIGURATION_LIMIT_EXCEEDED);
    EXPECT_EQ(s->TransactionStatusChar(), 'E');
    ASSERT_TRUE(s->Execute("ROLLBACK TO SAVEPOINT sp_small").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'T');

    // 3c. PK-shifting UPDATE -> 53400 (early fail-fast + 0 upd_*.spill)
    auto pk_cap = s->Execute("UPDATE t SET id = id + 10000 WHERE id <= 300");
    ASSERT_FALSE(pk_cap.ok());
    EXPECT_EQ(pk_cap.status().sql_state(),
              SqlState::CONFIGURATION_LIMIT_EXCEEDED);
    EXPECT_EQ(s->TransactionStatusChar(), 'E');
    EXPECT_EQ(CountSpillFilesWithPrefix(spill_dir, "upd_"), 0u);
    ASSERT_TRUE(s->Execute("ROLLBACK TO SAVEPOINT sp_small").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'T');

    // Commit small post-recovery write alongside the pre-savepoint batch.
    ASSERT_TRUE(
        s->Execute("INSERT INTO t VALUES (1099, 1099, 10990, 'recovered')")
            .ok());
    ASSERT_TRUE(s->Execute("COMMIT").ok());
    EXPECT_EQ(s->TransactionStatusChar(), 'I');
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), 321);
    EXPECT_EQ(
        QueryInt8Scalar(
            s.get(), "SELECT COUNT(*) FROM t WHERE id >= 1021 AND id < 1099"),
        0);
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT pad FROM t WHERE id = 1099"),
              "recovered");
  }

  // 4. Crash-recovery spill sweep: pre-plant stale `txn_999_committed_1.spill`
  //    and `upd_999_plans_1.spill` inside `<data_dir>/tmp/`, reopen
  //    `Database::Open`, and verify both stale files are removed on boot.
  std::filesystem::create_directories(spill_dir);
  const std::filesystem::path stale_txn =
      spill_dir / "txn_999_committed_1.spill";
  const std::filesystem::path stale_upd = spill_dir / "upd_999_plans_1.spill";
  {
    std::ofstream f1(stale_txn, std::ios::binary);
    f1 << "orphaned_txn_spill_bytes";
    std::ofstream f2(stale_upd, std::ios::binary);
    f2 << "orphaned_upd_spill_bytes";
  }
  ASSERT_TRUE(std::filesystem::exists(stale_txn));
  ASSERT_TRUE(std::filesystem::exists(stale_upd));

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    EXPECT_FALSE(std::filesystem::exists(stale_txn));
    EXPECT_FALSE(std::filesystem::exists(stale_upd));
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    auto s = db->CreateSession();
    EXPECT_EQ(QueryInt8Scalar(s.get(), "SELECT COUNT(*) FROM t"), 321);
    EXPECT_EQ(QueryTextScalar(s.get(), "SELECT pad FROM t WHERE id = 1099"),
              "recovered");
  }
}

// =============================================================================
// 5. Spilled Large Txns Commit Solo Alongside Concurrent Small Writers
// =============================================================================

TEST(LargeTxnSpillTest,
     SpilledLargeTxnCommitsSoloAlongsideConcurrentSmallWriters) {
  ScopedTempDir tmp("rocksql_p34_solo_commit_group_commit");
  const std::filesystem::path spill_dir = tmp.path / "tmp";

  DbConfig cfg = MakeSpillDbConfig(tmp.path, /*spill_bytes=*/4096,
                                   /*max_write_bytes=*/0);
  cfg.sync_wal = false;
  cfg.group_commit_delay_us = 2000;
  cfg.group_commit_max_batch_size = 64;
  cfg.group_commit_max_batch_bytes = 4ULL * 1024ULL * 1024ULL;

  constexpr int kSoloLargeWorkers = 3;
  constexpr int kRowsPerSoloLarge = 120;
  constexpr int kSmallWorkers = 6;
  constexpr int kSmallRounds = 12;

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    {
      auto admin = db->CreateSession();
      ASSERT_TRUE(admin
                      ->Execute("CREATE TABLE large_t ("
                                "id INT PRIMARY KEY, "
                                "v INT NOT NULL, "
                                "pad TEXT NOT NULL)")
                      .ok());
      ASSERT_TRUE(admin
                      ->Execute("CREATE TABLE small_t ("
                                "id INT PRIMARY KEY, "
                                "worker INT NOT NULL, "
                                "v INT NOT NULL)")
                      .ok());
    }

    // Part A: 3 concurrent spilled transactions (each ~22 KiB << 4 MiB
    // max_batch_bytes) align at a barrier right before `COMMIT` under
    // `group_commit_delay_us = 2000`. Because `force_solo == true`, every
    // spilled transaction commits in its own 1-txn WAL batch
    // (`coalesced_batches == 0`, `total_batches == 3`).
    {
      std::vector<std::unique_ptr<Session>> solo_sessions;
      solo_sessions.reserve(kSoloLargeWorkers);
      for (int w = 0; w < kSoloLargeWorkers; ++w) {
        auto sess = db->CreateSession();
        ASSERT_TRUE(sess->Execute("BEGIN").ok());
        ASSERT_TRUE(sess->Execute(BuildBulkIdGrpValInsertSql(
                                      "large_t", /*start_id=*/w * 1000 + 1,
                                      kRowsPerSoloLarge, /*grp_mod=*/100,
                                      /*pad_len=*/160, "solo"))
                        .ok());
        solo_sessions.push_back(std::move(sess));
      }
      ASSERT_GE(CountSpillFiles(spill_dir),
                static_cast<size_t>(kSoloLargeWorkers));

      const CommitPipelineStats before_solo =
          db->txn_manager()->GetCommitPipelineStats();

      std::barrier solo_barrier(kSoloLargeWorkers);
      std::mutex err_mu;
      std::vector<std::string> errors;
      std::vector<std::thread> threads;
      threads.reserve(kSoloLargeWorkers);
      for (int w = 0; w < kSoloLargeWorkers; ++w) {
        threads.emplace_back([&, w]() {
          solo_barrier.arrive_and_wait();
          if (auto r = solo_sessions[w]->Execute("COMMIT"); !r.ok()) {
            std::lock_guard<std::mutex> lk(err_mu);
            errors.push_back("solo COMMIT failed: " + r.status().message());
          }
        });
      }
      for (std::thread& t : threads) {
        t.join();
      }
      ASSERT_TRUE(errors.empty()) << errors[0];
      EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

      const CommitPipelineStats after_solo =
          db->txn_manager()->GetCommitPipelineStats();
      EXPECT_EQ(after_solo.committed_txns - before_solo.committed_txns,
                static_cast<uint64_t>(kSoloLargeWorkers));
      EXPECT_EQ(after_solo.total_batches - before_solo.total_batches,
                static_cast<uint64_t>(kSoloLargeWorkers));
      EXPECT_EQ(after_solo.coalesced_batches - before_solo.coalesced_batches,
                0u);
      EXPECT_EQ(after_solo.failed_batches - before_solo.failed_batches, 0u);
    }

    // Part B: Run 1 spilled large writer (`large_t`) concurrently alongside 6
    // coalescing small writers (`small_t`) under Group Commit.
    {
      auto large_sess = db->CreateSession();
      ASSERT_TRUE(large_sess->Execute("BEGIN").ok());
      for (int chunk = 0; chunk < 3; ++chunk) {
        ASSERT_TRUE(
            large_sess
                ->Execute(BuildBulkIdGrpValInsertSql(
                    "large_t", /*start_id=*/10000 + chunk * 120 + 1, 120,
                    /*grp_mod=*/100, /*pad_len=*/160, "conc_large"))
                .ok());
      }
      ASSERT_GE(CountSpillFiles(spill_dir), 1u);

      const CommitPipelineStats before_mix =
          db->txn_manager()->GetCommitPipelineStats();

      std::barrier small_commit_barrier(kSmallWorkers);
      std::barrier launch_large_commit(kSmallWorkers + 1);
      std::mutex err_mu;
      std::vector<std::string> errors;
      auto record_err = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lk(err_mu);
        errors.push_back(msg);
      };

      std::vector<std::thread> workers;
      workers.reserve(kSmallWorkers + 1);

      workers.emplace_back([&]() {
        launch_large_commit.arrive_and_wait();
        if (auto r = large_sess->Execute("COMMIT"); !r.ok()) {
          record_err("large COMMIT failed: " + r.status().message());
        }
      });

      for (int w = 0; w < kSmallWorkers; ++w) {
        workers.emplace_back([&, w]() {
          auto sess = db->CreateSession();
          for (int step = 0; step < kSmallRounds; ++step) {
            const int id1 = w * kSmallRounds * 2 + step * 2 + 1;
            const int id2 = id1 + 1;
            if (auto r = sess->Execute("BEGIN"); !r.ok()) {
              record_err("small BEGIN failed: " + r.status().message());
              (void)sess->Execute("ROLLBACK");
            } else {
              const std::string sql =
                  "INSERT INTO small_t VALUES (" + std::to_string(id1) + ", " +
                  std::to_string(w) + ", " + std::to_string(id1 * 10) + "), (" +
                  std::to_string(id2) + ", " + std::to_string(w) + ", " +
                  std::to_string(id2 * 10) + ")";
              if (auto ir = sess->Execute(sql); !ir.ok()) {
                record_err("small INSERT failed: " + ir.status().message());
              }
            }

            if (step == 3) {
              // Align small writers AND the spilled large writer on round 3 so
              // the spilled transaction executes solo right amidst an active
              // coalescing small-writer wave.
              launch_large_commit.arrive_and_wait();
            } else {
              small_commit_barrier.arrive_and_wait();
            }

            if (sess->TransactionStatusChar() == 'T') {
              if (auto cr = sess->Execute("COMMIT"); !cr.ok()) {
                record_err("small COMMIT failed: " + cr.status().message());
              }
            } else if (sess->TransactionStatusChar() == 'E') {
              (void)sess->Execute("ROLLBACK");
            }
          }
        });
      }

      for (std::thread& t : workers) {
        t.join();
      }
      ASSERT_TRUE(errors.empty()) << errors[0];
      EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

      const CommitPipelineStats after_mix =
          db->txn_manager()->GetCommitPipelineStats();
      const uint64_t expected_txns =
          1u + static_cast<uint64_t>(kSmallWorkers * kSmallRounds);
      EXPECT_EQ(after_mix.committed_txns - before_mix.committed_txns,
                expected_txns);
      EXPECT_GT(after_mix.coalesced_batches - before_mix.coalesced_batches, 0u);
      EXPECT_EQ(after_mix.failed_batches - before_mix.failed_batches, 0u);
    }

    auto verify = db->CreateSession();
    EXPECT_EQ(QueryInt8Scalar(verify.get(), "SELECT COUNT(*) FROM large_t"),
              kSoloLargeWorkers * kRowsPerSoloLarge + 360);
    EXPECT_EQ(QueryInt8Scalar(verify.get(), "SELECT COUNT(*) FROM small_t"),
              kSmallWorkers * kSmallRounds * 2);
  }

  // Reopen and verify all solo + coalesced commits persisted intact.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);

    auto verify = db->CreateSession();
    EXPECT_EQ(QueryInt8Scalar(verify.get(), "SELECT COUNT(*) FROM large_t"),
              kSoloLargeWorkers * kRowsPerSoloLarge + 360);
    EXPECT_EQ(QueryInt8Scalar(verify.get(), "SELECT COUNT(*) FROM small_t"),
              kSmallWorkers * kSmallRounds * 2);
    const int64_t total_small = kSmallWorkers * kSmallRounds * 2;
    const int64_t expected_small_sum =
        (total_small * (total_small + 1) / 2) * 10;
    EXPECT_EQ(QueryInt8Scalar(verify.get(), "SELECT SUM(v) FROM small_t"),
              expected_small_sum);
  }
}

TEST(LargeTxnSpillTest, MultiChunkDmlAndDdlCommitWithIndexAndCtas) {
  ScopedTempDir tmp("rocksql_large_chunked_dml_ddl_it");
  const auto spill_dir = tmp.path / "tmp";

  DbConfig cfg = MakeSpillDbConfig(tmp.path, /*spill_bytes=*/32768,
                                   /*max_write_bytes=*/0);
  cfg.txn_commit_chunk_bytes = 64ULL * 1024ULL;
  cfg.sync_wal = true;

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    MustExecOne(sess.get(),
                "CREATE TABLE chunk_t (id INT PRIMARY KEY, grp INT, val TEXT)");
    MustExecOne(sess.get(), "CREATE INDEX idx_chunk_grp ON chunk_t (grp)");

    // 1. Multi-chunk DML commit (> 64 KiB across data + secondary index).
    size_t dml_chunks = 0;
    db->txn_manager()->SetLargeTxnChunkHook([&](size_t) -> Status {
      ++dml_chunks;
      return Status::Ok();
    });
    MustExecOne(sess.get(),
                BuildBulkIdGrpValInsertSql("chunk_t", 1, 320, 16, 650, "dml"));
    EXPECT_GE(dml_chunks, 3u);
    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM chunk_t"), 320);
    EXPECT_EQ(QueryInt8Scalar(sess.get(),
                              "SELECT COUNT(*) FROM chunk_t WHERE grp = 5"),
              20);

    // 2. Multi-chunk DDL commit: CTAS exceeding `commit_chunk_bytes`.
    size_t ctas_chunks = 0;
    db->txn_manager()->SetLargeTxnChunkHook([&](size_t) -> Status {
      ++ctas_chunks;
      return Status::Ok();
    });
    MustExecOne(sess.get(),
                "CREATE TABLE ctas_t AS SELECT id, grp, val FROM chunk_t");
    EXPECT_GE(ctas_chunks, 3u);
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM ctas_t"), 320);

    // 3. Multi-chunk DDL commit: CREATE INDEX backfill exceeding
    //    `commit_chunk_bytes` (writes `0x02` index keys across multiple chunks
    //    and `0x03` catalog metadata atomically in the final chunk).
    size_t idx_chunks = 0;
    db->txn_manager()->SetLargeTxnChunkHook([&](size_t) -> Status {
      ++idx_chunks;
      return Status::Ok();
    });
    MustExecOne(sess.get(), "CREATE INDEX idx_ctas_val ON ctas_t (val)");
    EXPECT_GE(idx_chunks, 3u);

    const std::string target_val = MakePaddedTag(123, 650, "dml");
    EXPECT_EQ(
        QueryInt4Scalar(sess.get(), "SELECT id FROM ctas_t WHERE val = '" +
                                        target_val + "'"),
        123);

    // 4. Mid-chunk failure on large DDL (`CTAS`): rolls back pre-written data
    //    chunks cleanly and leaves catalog completely untouched!
    db->txn_manager()->SetLargeTxnChunkHook([](size_t chunk_idx) -> Status {
      if (chunk_idx == 2) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "injected CTAS chunk 2 failure");
      }
      return Status::Ok();
    });
    auto failed_ctas = sess->Execute(
        "CREATE TABLE ctas_aborted AS SELECT id, grp, val FROM chunk_t");
    EXPECT_FALSE(failed_ctas.ok());
    EXPECT_NE(failed_ctas.status().message().find("CTAS chunk 2 failure"),
              std::string::npos);

    db->txn_manager()->SetLargeTxnChunkHook(nullptr);
    auto missing_tbl = sess->Execute("SELECT COUNT(*) FROM ctas_aborted");
    EXPECT_FALSE(missing_tbl.ok());
    EXPECT_EQ(missing_tbl.status().sql_state(), SqlState::UNDEFINED_TABLE);
  }

  // Reopen and verify all committed multi-chunk DML + DDL + index state
  // survived intact while the aborted CTAS left zero catalog or data residue.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    EXPECT_EQ(CountSpillFiles(spill_dir), 0u);
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM chunk_t"), 320);
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM ctas_t"), 320);
    const std::string target_val = MakePaddedTag(250, 650, "dml");
    EXPECT_EQ(
        QueryInt4Scalar(sess.get(), "SELECT id FROM ctas_t WHERE val = '" +
                                        target_val + "'"),
        250);
    auto missing_tbl = sess->Execute("SELECT COUNT(*) FROM ctas_aborted");
    EXPECT_FALSE(missing_tbl.ok());
    EXPECT_EQ(missing_tbl.status().sql_state(), SqlState::UNDEFINED_TABLE);
  }
}

TEST(LargeTxnSpillTest,
     MultiChunkRuntimeRollbackAndDoubleCrashRecoverySqlEndToEnd) {
  ScopedTempDir tmp("rocksql_large_chunked_recovery_sql_it");

  DbConfig cfg = MakeSpillDbConfig(tmp.path, /*spill_bytes=*/32768,
                                   /*max_write_bytes=*/0);
  cfg.txn_commit_chunk_bytes = 64ULL * 1024ULL;
  cfg.sync_wal = true;

  // Phase 1: Seed 200 rows + secondary index, test runtime mid-chunk rollback
  // of mixed INSERT + UPDATE + DELETE, then simulate an unclean crash mid-chunk
  // leaving `pending_large_txn:*` manifests on disk.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    MustExecOne(sess.get(),
                "CREATE TABLE t (id INT PRIMARY KEY, grp INT, val TEXT)");
    MustExecOne(sess.get(), "CREATE INDEX idx_t_grp ON t (grp)");
    MustExecOne(sess.get(),
                BuildBulkIdGrpValInsertSql("t", 1, 200, 10, 600, "v0"));
    ASSERT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 200);

    // 1. Runtime mid-chunk failure at Chunk 2 (mixed UPDATE + DELETE + INSERT).
    db->txn_manager()->SetLargeTxnChunkHook([](size_t chunk_idx) -> Status {
      if (chunk_idx == 2) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "injected sql chunk 2 EIO");
      }
      return Status::Ok();
    });

    MustExecOne(sess.get(), "BEGIN");
    MustExecOne(
        sess.get(),
        "UPDATE t SET grp = grp + 100, val = val || '_u' WHERE id <= 80");
    MustExecOne(sess.get(), "DELETE FROM t WHERE id > 80 AND id <= 140");
    MustExecOne(sess.get(),
                BuildBulkIdGrpValInsertSql("t", 201, 200, 10, 600, "ins"));
    auto commit_res = sess->Execute("COMMIT");
    EXPECT_FALSE(commit_res.ok());
    EXPECT_NE(commit_res.status().message().find("sql chunk 2 EIO"),
              std::string::npos);

    db->txn_manager()->SetLargeTxnChunkHook(nullptr);
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 200);
    EXPECT_EQ(
        QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t WHERE grp = 3"),
        20);
    EXPECT_EQ(
        QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t WHERE grp >= 100"),
        0);
    EXPECT_EQ(QueryTextScalar(sess.get(), "SELECT val FROM t WHERE id = 1"),
              MakePaddedTag(1, 600, "v0"));
    EXPECT_EQ(QueryTextScalar(sess.get(), "SELECT val FROM t WHERE id = 100"),
              MakePaddedTag(100, 600, "v0"));

    // 2. Simulate crash after Chunks 0..1 (disable runtime rollback via
    //    `SetRecoveryChunkHook` so `pending_large_txn:*` stays on disk).
    db->txn_manager()->SetLargeTxnChunkHook([](size_t chunk_idx) -> Status {
      if (chunk_idx == 2) {
        return Status::Error(SqlState::INTERNAL_ERROR, "simulated crash");
      }
      return Status::Ok();
    });
    db->txn_manager()->SetRecoveryChunkHook([](size_t) -> Status {
      return Status::Error(SqlState::INTERNAL_ERROR, "crash before rollback");
    });

    MustExecOne(sess.get(), "BEGIN");
    MustExecOne(
        sess.get(),
        "UPDATE t SET grp = grp + 200, val = val || '_c' WHERE id <= 80");
    MustExecOne(sess.get(), "DELETE FROM t WHERE id > 80 AND id <= 140");
    MustExecOne(sess.get(),
                BuildBulkIdGrpValInsertSql("t", 501, 200, 10, 600, "crash"));
    EXPECT_FALSE(sess->Execute("COMMIT").ok());
  }

  // Phase 2: Reopen #2 fails mid-recovery (recovery chunk 1) after recovery
  // chunk 0 already wrote partial restorations -> `Database::Open()` fails!
  TxnManager::SetStartupRecoveryChunkHookForTest(
      [](size_t chunk_idx) -> Status {
        if (chunk_idx == 1) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "simulated double crash in recovery");
        }
        return Status::Ok();
      });
  {
    auto db_res = Database::Open(cfg);
    EXPECT_FALSE(db_res.ok());
    EXPECT_NE(db_res.status().message().find("double crash in recovery"),
              std::string::npos);
  }
  TxnManager::SetStartupRecoveryChunkHookForTest(nullptr);

  // Phase 3: Reopen #3 succeeds idempotently with exact v0 data + index parity!
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 200);
    EXPECT_EQ(
        QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t WHERE grp = 3"),
        20);
    EXPECT_EQ(
        QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t WHERE grp >= 100"),
        0);
    EXPECT_EQ(QueryTextScalar(sess.get(), "SELECT val FROM t WHERE id = 1"),
              MakePaddedTag(1, 600, "v0"));
    EXPECT_EQ(QueryTextScalar(sess.get(), "SELECT val FROM t WHERE id = 100"),
              MakePaddedTag(100, 600, "v0"));

    // Subsequent writes succeed cleanly.
    MustExecOne(sess.get(), "INSERT INTO t VALUES (999, 9, 'post_recovery')");
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM t"), 201);
  }
}
