// Integration tests for RockSQL vertical embedded execution path:
//   - Push-based Pipeline (`SeqScan` / `Values` -> `Filter` -> `Projection` -> `Sink`)
//   - Multi-batch scans (> kStandardVectorSize = 1024) & empty post-filter chunks
//   - Zero-column pruned scans (`SELECT 1 FROM t`) & table-less `SELECT`
//   - Constraint validation (`23502` NOT NULL, `23505` duplicate PK) & atomic rollback
//   - Hidden `_rowid` persistence across restart, DDL lifecycle & multi-statement SQL

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "binder/bound_expr.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

}  // namespace

TEST(EmbeddedCoreTest,
     MultiBatchScanEmptyFilterMiddleBatchAndRestartPersistence) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_embedded_m1_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg;
  cfg.data_dir = tmp.string();

  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    ASSERT_TRUE(sess->Execute("CREATE TABLE nums (k INT PRIMARY KEY, grp INT "
                              "NOT NULL, label TEXT)")
                    .ok());
    // Insert 2,500 rows (> 2x STANDARD_VECTOR_SIZE) so middle batch [1024..2047] has grp=0
    for (int base = 0; base < 2500; base += 100) {
      std::string sql = "INSERT INTO nums VALUES ";
      for (int i = 0; i < 100; ++i) {
        int k = base + i;
        int grp = (k >= 1024 && k < 2048) ? 0 : 1;
        if (i > 0)
          sql += ",";
        sql += "(" + std::to_string(k) + "," + std::to_string(grp) + ",'row_" +
               std::to_string(k) + "')";
      }
      ASSERT_TRUE(sess->Execute(sql).ok());
    }

    // PK-accelerated IndexScan + residual filter (`k >= 2498 AND grp = 1`),
    // plus unindexed SeqScan (`grp = 1`) eliminating 100% of middle chunk [1024..2047]
    // while still scanning [2048..2499] across 3 batches (`1024 + 452 = 1476` rows).
    auto res =
        sess->Execute("SELECT k, label FROM nums WHERE grp = 1 AND k >= 2498");
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 1u);
    ASSERT_EQ(res.value()[0].rows.size(), 2u);
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt4(), 2498);
    EXPECT_EQ(res.value()[0].rows[1][0].GetInt4(), 2499);

    auto seq_res = sess->Execute("SELECT k FROM nums WHERE grp = 1");
    ASSERT_TRUE(seq_res.ok()) << seq_res.status().message();
    ASSERT_EQ(seq_res.value().size(), 1u);
    ASSERT_EQ(seq_res.value()[0].rows.size(), 1476u);
    // Unordered SeqScan may execute via parallel morsels; sort returned keys
    // before checking exact boundary values `[0..1023] U [2048..2499]`.
    std::vector<int32_t> seq_keys;
    seq_keys.reserve(seq_res.value()[0].rows.size());
    for (const auto& row : seq_res.value()[0].rows) {
      seq_keys.push_back(row[0].GetInt4());
    }
    std::sort(seq_keys.begin(), seq_keys.end());
    EXPECT_EQ(seq_keys.front(), 0);
    EXPECT_EQ(seq_keys[1023], 1023);
    EXPECT_EQ(seq_keys[1024], 2048);
    EXPECT_EQ(seq_keys.back(), 2499);

    // Constraint checks: NOT NULL -> 23502, Duplicate PK -> 23505
    auto nn = sess->Execute("INSERT INTO nums VALUES (9999, NULL, 'x')");
    EXPECT_FALSE(nn.ok());
    EXPECT_EQ(nn.status().sql_state(), SqlState::NOT_NULL_VIOLATION);

    auto dup = sess->Execute("INSERT INTO nums VALUES (0, 1, 'dup')");
    EXPECT_FALSE(dup.ok());
    EXPECT_EQ(dup.status().sql_state(), SqlState::UNIQUE_VIOLATION);

    // Hidden _rowid table across restart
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

TEST(EmbeddedCoreTest, MultiStatementDdlEmptyQueriesAndZeroColPrunedScan) {
  ScopedTempDir tmp("rocksql_embedded_m1_multi_stmt");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto sess = db_res.value()->CreateSession();

  // Empty and semicolon-only inputs succeed with zero QueryResult entries.
  for (std::string_view empty_sql : {"", "   \n\t ", "; ; ;"}) {
    auto empty_res = sess->Execute(empty_sql);
    ASSERT_TRUE(empty_res.ok()) << empty_res.status().message();
    EXPECT_TRUE(empty_res.value().empty());
  }

  // Multi-statement DDL + DML + SELECT batch checks command tags and schemas.
  auto batch = sess->Execute(
      "CREATE TABLE items (id INT PRIMARY KEY, val INT);"
      "CREATE TABLE IF NOT EXISTS items (id INT PRIMARY KEY, val INT);"
      "INSERT INTO items VALUES (1, 10), (2, 20), (3, NULL);"
      "SELECT id, val + 1 AS next_val FROM items WHERE val IS NOT NULL;"
      "SELECT 42 AS answer;"
      "SELECT 99 WHERE 1 = 2;");
  ASSERT_TRUE(batch.ok()) << batch.status().message();
  ASSERT_EQ(batch.value().size(), 6u);

  EXPECT_EQ(batch.value()[0].command_tag, "CREATE TABLE");
  EXPECT_EQ(batch.value()[1].command_tag, "CREATE TABLE");
  EXPECT_EQ(batch.value()[2].command_tag, "INSERT 0 3");
  EXPECT_EQ(batch.value()[2].rows_affected, 3u);

  const QueryResult& sel = batch.value()[3];
  EXPECT_EQ(sel.command_tag, "SELECT 2");
  ASSERT_EQ(sel.columns.size(), 2u);
  EXPECT_EQ(sel.columns[0].name, "id");
  EXPECT_EQ(sel.columns[0].type, LogicalType{TypeId::INT4});
  EXPECT_EQ(sel.columns[1].name, "next_val");
  EXPECT_EQ(sel.columns[1].type, LogicalType{TypeId::INT4});
  ASSERT_EQ(sel.rows.size(), 2u);
  EXPECT_EQ(sel.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(sel.rows[0][1].GetInt4(), 11);
  EXPECT_EQ(sel.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(sel.rows[1][1].GetInt4(), 21);

  const QueryResult& no_from = batch.value()[4];
  EXPECT_EQ(no_from.command_tag, "SELECT 1");
  ASSERT_EQ(no_from.columns.size(), 1u);
  EXPECT_EQ(no_from.columns[0].name, "answer");
  ASSERT_EQ(no_from.rows.size(), 1u);
  EXPECT_EQ(no_from.rows[0][0].GetInt4(), 42);

  const QueryResult& filtered_empty = batch.value()[5];
  EXPECT_EQ(filtered_empty.command_tag, "SELECT 0");
  ASSERT_EQ(filtered_empty.columns.size(), 1u);
  EXPECT_TRUE(filtered_empty.rows.empty());

  // Large multi-row INSERT (> 1024 rows) + zero-column pruned SeqScan (`SELECT 1 FROM big`).
  std::string big_insert = "INSERT INTO items VALUES ";
  for (int i = 100; i < 1600; ++i) {
    if (i > 100)
      big_insert += ",";
    big_insert += "(" + std::to_string(i) + "," + std::to_string(i % 2) + ")";
  }
  auto ins_big = sess->Execute(big_insert);
  ASSERT_TRUE(ins_big.ok()) << ins_big.status().message();
  EXPECT_EQ(ins_big.value()[0].command_tag, "INSERT 0 1500");
  EXPECT_EQ(ins_big.value()[0].rows_affected, 1500u);

  auto const_scan = sess->Execute("SELECT 7 FROM items");
  ASSERT_TRUE(const_scan.ok()) << const_scan.status().message();
  EXPECT_EQ(const_scan.value()[0].command_tag, "SELECT 1503");
  ASSERT_EQ(const_scan.value()[0].rows.size(), 1503u);
  EXPECT_EQ(const_scan.value()[0].rows[0][0].GetInt4(), 7);
  EXPECT_EQ(const_scan.value()[0].rows[1502][0].GetInt4(), 7);

  auto const_filtered = sess->Execute(
      "SELECT 7 FROM items WHERE 1 = 1;"
      "SELECT 7 FROM items WHERE 1 = 0;");
  ASSERT_TRUE(const_filtered.ok()) << const_filtered.status().message();
  ASSERT_EQ(const_filtered.value().size(), 2u);
  EXPECT_EQ(const_filtered.value()[0].rows.size(), 1503u);
  EXPECT_TRUE(const_filtered.value()[1].rows.empty());

  // DROP TABLE clears data and schema cleanly.
  auto drop = sess->Execute("DROP TABLE items; DROP TABLE IF EXISTS items;");
  ASSERT_TRUE(drop.ok()) << drop.status().message();
  EXPECT_EQ(drop.value()[0].command_tag, "DROP TABLE");
  EXPECT_EQ(drop.value()[1].command_tag, "DROP TABLE");

  auto missing = sess->Execute("SELECT * FROM items");
  EXPECT_FALSE(missing.ok());
  EXPECT_EQ(missing.status().sql_state(), SqlState::UNDEFINED_TABLE);
}

TEST(EmbeddedCoreTest, InsertAtomicRollbackAndIntraStatementDuplicatePk) {
  ScopedTempDir tmp("rocksql_embedded_m1_atomic_insert");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE acct (id INT PRIMARY KEY, balance "
                            "INT NOT NULL, note TEXT)")
                  .ok());

  // Intra-statement duplicate PK on row 2 must reject the entire statement (0 rows committed).
  auto intra_dup =
      sess->Execute("INSERT INTO acct VALUES (1, 100, 'ok'), (1, 200, 'dup')");
  EXPECT_FALSE(intra_dup.ok());
  EXPECT_EQ(intra_dup.status().sql_state(), SqlState::UNIQUE_VIOLATION);

  // Mid-statement NOT NULL violation (omitted non-null column) must leave table empty.
  auto omitted_nn = sess->Execute(
      "INSERT INTO acct (id, note) VALUES (2, 'missing balance')");
  EXPECT_FALSE(omitted_nn.ok());
  EXPECT_EQ(omitted_nn.status().sql_state(), SqlState::NOT_NULL_VIOLATION);

  // Mid-statement runtime expression error (div by 0) must roll back earlier buffered rows.
  auto div_zero = sess->Execute(
      "INSERT INTO acct VALUES (3, 50, 'row1'), (4, 10 / 0, 'boom')");
  EXPECT_FALSE(div_zero.ok());
  EXPECT_EQ(div_zero.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  // Mid-statement invalid text cast must roll back earlier buffered rows.
  auto bad_cast = sess->Execute(
      "INSERT INTO acct VALUES (5, 50, 'row1'), (6, 'not_an_int', 'boom')");
  EXPECT_FALSE(bad_cast.ok());
  EXPECT_EQ(bad_cast.status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);

  auto verify = sess->Execute("SELECT * FROM acct");
  ASSERT_TRUE(verify.ok());
  EXPECT_TRUE(verify.value()[0].rows.empty());
}

TEST(EmbeddedCoreTest, AllTypesNullLogicAndConcurrentSessions) {
  ScopedTempDir tmp("rocksql_embedded_m1_types_concurrency");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE all_types ("
                            "k1 INT, k2 TEXT, flag BOOLEAN, big BIGINT, ratio "
                            "DOUBLE PRECISION, "
                            "PRIMARY KEY (k1, k2))")
                  .ok());

  ASSERT_TRUE(
      sess->Execute("INSERT INTO all_types (k2, k1, flag, big, ratio) VALUES "
                    "('alpha', 1, true, 9000000000, 1.5), "
                    "('beta', 1, NULL, -42, 'NaN'::DOUBLE PRECISION), "
                    "('gamma', 2, false, NULL, NULL)")
          .ok());

  auto res = sess->Execute(
      "SELECT t.k1, t.k2, t.flag, t.big, t.ratio "
      "FROM all_types AS t "
      "WHERE (t.flag = true OR t.flag IS NULL) AND t.k1 <= 2");
  ASSERT_TRUE(res.ok()) << res.status().message();
  ASSERT_EQ(res.value()[0].rows.size(), 2u);
  EXPECT_EQ(res.value()[0].rows[0][1].GetText(), "alpha");
  EXPECT_EQ(res.value()[0].rows[0][2].GetBool(), true);
  EXPECT_EQ(res.value()[0].rows[0][3].GetInt8(), 9000000000LL);
  EXPECT_DOUBLE_EQ(res.value()[0].rows[0][4].GetFloat8(), 1.5);

  EXPECT_EQ(res.value()[0].rows[1][1].GetText(), "beta");
  EXPECT_TRUE(res.value()[0].rows[1][2].IsNull());
  EXPECT_TRUE(std::isnan(res.value()[0].rows[1][4].GetFloat8()));

  // Concurrent sessions inserting into a hidden-_rowid table must never collide.
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE events (src INT NOT NULL, msg TEXT)").ok());
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&db, t]() {
      auto s = db->CreateSession();
      for (int i = 0; i < 40; ++i) {
        auto st = s->Execute("INSERT INTO events VALUES (" + std::to_string(t) +
                             ", 'msg_" + std::to_string(i) + "')");
        EXPECT_TRUE(st.ok()) << st.status().message();
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }

  auto cnt = sess->Execute("SELECT * FROM events");
  ASSERT_TRUE(cnt.ok());
  ASSERT_EQ(cnt.value()[0].columns.size(), 2u);
  EXPECT_EQ(cnt.value()[0].columns[0].name, "src");
  EXPECT_EQ(cnt.value()[0].columns[1].name, "msg");
  EXPECT_EQ(cnt.value()[0].rows.size(), 160u);
}

namespace {

class TwoBatchInt4Source final : public PhysicalSource {
 public:
  explicit TwoBatchInt4Source(size_t* call_counter)
      : types_{LogicalType{TypeId::INT4}}, call_counter_(call_counter) {}

  const std::vector<LogicalType>& OutputTypes() const noexcept override {
    return types_;
  }

  Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    const size_t call_idx = (*call_counter_)++;
    if (call_idx == 0) {
      chunk->data(0).SetInt4(0, 10);
      chunk->data(0).SetInt4(1, 20);
      chunk->data(0).SetInt4(2, 30);
      chunk->SetCardinality(3);
      return SourceResult::HAVE_MORE_OUTPUT;
    }
    if (call_idx == 1) {
      chunk->data(0).SetInt4(0, 40);
      chunk->data(0).SetInt4(1, 50);
      chunk->SetCardinality(2);
      return SourceResult::HAVE_MORE_OUTPUT;
    }
    return SourceResult::FINISHED;
  }

 private:
  std::vector<LogicalType> types_;
  size_t* call_counter_ = nullptr;
};

class EarlyFinishLimitOp final : public PhysicalOperator {
 public:
  explicit EarlyFinishLimitOp(size_t limit)
      : limit_(limit), types_{LogicalType{TypeId::INT4}} {}

  const std::vector<LogicalType>& OutputTypes() const noexcept override {
    return types_;
  }

  Result<OperatorResult> Execute(const DataChunk& input,
                                 DataChunk* output) override {
    output->Reset();
    if (limit_ == 0) {
      output->SetCardinality(0);
      return OperatorResult::FINISHED;
    }

    const size_t take = std::min(limit_, input.size());
    SelectionVector sel;
    sel.resize(take);
    for (size_t i = 0; i < take; ++i) {
      sel.indices[i] = static_cast<uint32_t>(i);
    }
    output->data(0).ReferenceAndSlice(input.data(0), sel, take);
    output->SetCardinality(take);
    limit_ -= take;
    return (limit_ == 0) ? OperatorResult::FINISHED
                         : OperatorResult::NEED_MORE_INPUT;
  }

 private:
  size_t limit_ = 0;
  std::vector<LogicalType> types_;
};

}  // namespace

TEST(EmbeddedCoreTest, PipelineFinishedWithNonEmptyChunkFlowsDownstream) {
  // Case 1: Operator returns FINISHED with 2 rows from batch 1 -> downstream
  // PhysicalProjection (`col0 * 10 + 1`) MUST still transform those 2 rows
  // before QueryResultSink, and batch 2 MUST NOT be pulled.
  {
    size_t source_calls = 0;
    auto source = std::make_unique<TwoBatchInt4Source>(&source_calls);

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<EarlyFinishLimitOp>(2));

    std::vector<std::unique_ptr<PhysicalExpr>> proj_exprs;
    proj_exprs.push_back(std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::ADD, LogicalType{TypeId::INT4},
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::MUL, LogicalType{TypeId::INT4},
            std::make_unique<PhysicalColumnRefExpr>(0u,
                                                    LogicalType{TypeId::INT4}),
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(10))),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1))));
    ops.push_back(std::make_unique<PhysicalProjection>(
        std::move(proj_exprs),
        std::vector<LogicalType>{LogicalType{TypeId::INT4}}));

    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();

    Pipeline pipeline(std::move(source), std::move(ops), std::move(sink));
    ASSERT_TRUE(pipeline.Execute().ok());

    EXPECT_EQ(source_calls, 1u);
    const auto out_rows = sink_ptr->TakeRows();
    ASSERT_EQ(out_rows.size(), 2u);
    EXPECT_EQ(out_rows[0][0].GetInt4(), 101);
    EXPECT_EQ(out_rows[1][0].GetInt4(), 201);
  }

  // Case 2: Operator returns FINISHED with 0 rows (LIMIT 0) -> downstream
  // failing projection (1 / 0) and sink MUST be skipped, and batch 2 ignored.
  {
    size_t source_calls = 0;
    auto source = std::make_unique<TwoBatchInt4Source>(&source_calls);

    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<EarlyFinishLimitOp>(0));

    std::vector<std::unique_ptr<PhysicalExpr>> proj_exprs;
    proj_exprs.push_back(std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::DIV, LogicalType{TypeId::INT4},
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))));
    ops.push_back(std::make_unique<PhysicalProjection>(
        std::move(proj_exprs),
        std::vector<LogicalType>{LogicalType{TypeId::INT4}}));

    auto sink = std::make_unique<QueryResultSink>();
    QueryResultSink* sink_ptr = sink.get();

    Pipeline pipeline(std::move(source), std::move(ops), std::move(sink));
    ASSERT_TRUE(pipeline.Execute().ok());

    EXPECT_EQ(source_calls, 1u);
    EXPECT_TRUE(sink_ptr->TakeRows().empty());
  }
}
