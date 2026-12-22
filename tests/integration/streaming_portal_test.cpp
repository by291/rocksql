// =============================================================================
// tests/integration/streaming_portal_test.cpp
// =============================================================================
//
// embedded integration test suite verifying:
//   1. Lazy `ExecutePortal(name, max_rows)` never scans or evaluates unread
//      chunks (e.g., unread `1 / 0` row never triggers `22012` on early close),
//      exact `max_rows == total_rows` 1-chunk lookahead, chunk-boundary slices,
//      and re-executing already-exhausted portals.
//   2. `DML ... RETURNING` streaming pagination, `IN_TXN` interleaved `UPDATE`
//      snapshot preservation (`MaterializeSuspendedInTxnPortals`), `SAVEPOINT`
//      & `ROLLBACK TO SAVEPOINT` (from both `IN_TXN` and `FAILED_TXN`), and
//      `COMMIT` / `ROLLBACK` with open suspended portals.
//   3. `IDLE` suspended portal deadlock protection (`FOR UPDATE` + `UPDATE` /
//      `DROP TABLE`), thread-local `ScopedSearchPath` + `ScopedCatalogTxnView`
//      preservation on resumed batches, and `SimpleQueryStream` /
//      `ExecutePortalBatch` multi-batch wire encoding & mid-stream abort.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/vector/chunk_utils.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {
namespace {

class StreamingPortalTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_p24a_portal_" + std::string(info->name()) + "_" +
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
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. Lazy Evaluation, Exact Lookahead Boundaries & Exhausted Portal Reuse
// =============================================================================

TEST_F(StreamingPortalTest, LazyMaxRowsBoundariesAndExhaustedReuse) {
  auto sess = MakeSession();

  // (a) Lazy evaluation proof: row 5000 triggers `1 / 0`, yet fetching only
  //     5 rows and closing the portal succeeds without ever evaluating row 5000.
  ASSERT_TRUE(sess->Parse("s_lazy",
                          "SELECT g, CASE WHEN g = 5000 THEN 1 / 0 ELSE g END "
                          "FROM generate_series(1, 10000) AS g",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_lazy", "s_lazy", {}).ok());

  auto slice = sess->ExecutePortal("p_lazy", /*max_rows=*/5);
  ASSERT_TRUE(slice.ok()) << slice.status().message();
  EXPECT_TRUE(slice.value().suspended);
  ASSERT_EQ(slice.value().rows.size(), 5u);
  EXPECT_EQ(slice.value().rows[0][0].GetInt4(), 1);
  EXPECT_EQ(slice.value().rows[4][0].GetInt4(), 5);

  ASSERT_TRUE(sess->ClosePortal("p_lazy").ok());

  // Re-bind and pull past row 5000 -> fails cleanly with `22012`.
  ASSERT_TRUE(sess->BindText("p_fault", "s_lazy", {}).ok());
  auto first_k = sess->ExecutePortal("p_fault", /*max_rows=*/100);
  ASSERT_TRUE(first_k.ok());
  EXPECT_TRUE(first_k.value().suspended);

  auto hit_err = sess->ExecutePortal("p_fault", /*max_rows=*/0);
  ASSERT_FALSE(hit_err.ok());
  EXPECT_EQ(hit_err.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  // (b) Exact boundary `max_rows == total_rows` (`2048` rows / `1024` per call):
  //     1-chunk lookahead reports `suspended == true` on call 1 and
  //     `suspended == false` + `"SELECT 2048"` on call 2.
  ASSERT_TRUE(
      sess->Parse("s_exact", "SELECT g FROM generate_series(1, 2048) AS g", {})
          .ok());
  ASSERT_TRUE(sess->BindText("p_exact", "s_exact", {}).ok());

  auto b1 = sess->ExecutePortal("p_exact", /*max_rows=*/1024);
  ASSERT_TRUE(b1.ok()) << b1.status().message();
  EXPECT_EQ(b1.value().rows.size(), 1024u);
  EXPECT_TRUE(b1.value().suspended);

  auto b2 = sess->ExecutePortal("p_exact", /*max_rows=*/1024);
  ASSERT_TRUE(b2.ok()) << b2.status().message();
  EXPECT_EQ(b2.value().rows.size(), 1024u);
  EXPECT_FALSE(b2.value().suspended);
  EXPECT_EQ(b2.value().command_tag, "SELECT 2048");

  // Re-executing an already-exhausted portal emits 0 rows + `"SELECT 2048"`.
  auto b3 = sess->ExecutePortal("p_exact", /*max_rows=*/0);
  ASSERT_TRUE(b3.ok()) << b3.status().message();
  EXPECT_TRUE(b3.value().rows.empty());
  EXPECT_FALSE(b3.value().suspended);
  EXPECT_EQ(b3.value().command_tag, "SELECT 2048");

  sess.reset();
}

// =============================================================================
// 2. DML RETURNING Pagination, Interleaved IN_TXN Updates & Savepoint Recovery
// =============================================================================

TEST_F(StreamingPortalTest, DmlReturningInterleavedInTxnAndSavepointRecovery) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE items (id INT PRIMARY KEY, v INT NOT NULL)");

  // (a) `INSERT ... RETURNING` streamed in 600-row slices.
  ASSERT_TRUE(sess->Parse("s_ins",
                          "INSERT INTO items "
                          "SELECT g, g * 10 FROM generate_series(1, 2500) AS g "
                          "RETURNING id",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_ins", "s_ins", {}).ok());

  size_t total_ret = 0;
  std::string final_tag;
  while (true) {
    auto res = sess->ExecutePortal("p_ins", /*max_rows=*/600);
    ASSERT_TRUE(res.ok()) << res.status().message();
    total_ret += res.value().rows.size();
    if (!res.value().suspended) {
      final_tag = res.value().command_tag;
      break;
    }
  }
  EXPECT_EQ(total_ret, 2500u);
  EXPECT_EQ(final_tag, "INSERT 0 2500");

  // (b) Suspended `IN_TXN` portal + interleaved `UPDATE`: portal preserves its
  //     exact pre-UPDATE snapshot while `UPDATE` succeeds with zero iterator
  //     conflicts.
  ExecOk(*sess, "BEGIN");
  ASSERT_TRUE(
      sess->Parse("s_scan", "SELECT id, v FROM items ORDER BY id", {}).ok());
  ASSERT_TRUE(sess->BindText("p_snap", "s_scan", {}).ok());

  auto snap1 = sess->ExecutePortal("p_snap", /*max_rows=*/3);
  ASSERT_TRUE(snap1.ok());
  EXPECT_TRUE(snap1.value().suspended);
  EXPECT_EQ(snap1.value().rows[0][1].GetInt4(), 10);

  ExecOk(*sess, "UPDATE items SET v = v + 100000 WHERE id <= 10");

  auto snap2 = sess->ExecutePortal("p_snap", /*max_rows=*/3);
  ASSERT_TRUE(snap2.ok());
  ASSERT_EQ(snap2.value().rows.size(), 3u);
  // Row 4 still reflects the pre-UPDATE snapshot (`40`, NOT `100040`).
  EXPECT_EQ(snap2.value().rows[0][0].GetInt4(), 4);
  EXPECT_EQ(snap2.value().rows[0][1].GetInt4(), 40);

  // (c) `SAVEPOINT` + post-savepoint portal + `FAILED_TXN` -> `ROLLBACK TO`:
  //     verifies `active_iterators_ == 0` and clean `FAILED_TXN` unwinding.
  ExecOk(*sess, "SAVEPOINT sp1");
  ASSERT_TRUE(sess->BindText("p_after_sp", "s_scan", {}).ok());
  auto after_sp1 = sess->ExecutePortal("p_after_sp", /*max_rows=*/5);
  ASSERT_TRUE(after_sp1.ok());
  EXPECT_TRUE(after_sp1.value().suspended);

  // Force `FAILED_TXN` via a failing `Parse` while `p_after_sp` is suspended.
  ASSERT_FALSE(sess->Parse("bad_in_txn", "SELECT * FROM no_such_tbl", {}).ok());
  EXPECT_EQ(sess->txn_state(), Session::TxnState::FAILED_TXN);

  // `ROLLBACK TO SAVEPOINT sp1` aborts `p_after_sp`, recovers to `IN_TXN`, and
  // preserves pre-savepoint `p_snap`.
  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp1");
  EXPECT_EQ(sess->txn_state(), Session::TxnState::IN_TXN);

  auto snap3 = sess->ExecutePortal("p_snap", /*max_rows=*/2);
  ASSERT_TRUE(snap3.ok());
  ASSERT_EQ(snap3.value().rows.size(), 2u);
  EXPECT_EQ(snap3.value().rows[0][0].GetInt4(), 7);

  // `COMMIT` with open suspended portal closes cleanly.
  ExecOk(*sess, "COMMIT");
  EXPECT_EQ(sess->txn_state(), Session::TxnState::IDLE);

  // `ROLLBACK` with open suspended portal closes cleanly.
  ExecOk(*sess, "BEGIN");
  ASSERT_TRUE(sess->BindText("p_rb", "s_scan", {}).ok());
  auto rb1 = sess->ExecutePortal("p_rb", /*max_rows=*/10);
  ASSERT_TRUE(rb1.ok());
  EXPECT_TRUE(rb1.value().suspended);
  ExecOk(*sess, "ROLLBACK");
  EXPECT_EQ(sess->txn_state(), Session::TxnState::IDLE);

  sess.reset();
}

// =============================================================================
// 3. IDLE Self-Deadlock Protection, `search_path` Restoration & Wire Batching
// =============================================================================

TEST_F(StreamingPortalTest,
       IdleLockSafetySearchPathRestorationAndWireBatching) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE SCHEMA sc_stream");
  ExecOk(*sess, "CREATE TABLE sc_stream.t (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess,
         "INSERT INTO sc_stream.t "
         "SELECT g, g FROM generate_series(1, 2200) AS g");

  // (a) `ScopedSearchPath` restored on resumed batches #2+ (`current_schema()`
  //     evaluated lazily on chunk 2 returns `'sc_stream'`, NOT `'public'`).
  ExecOk(*sess, "SET search_path = sc_stream");
  ASSERT_TRUE(
      sess->Parse("s_sp", "SELECT id, current_schema() FROM t", {}).ok());
  ASSERT_TRUE(sess->BindText("p_sp", "s_sp", {}).ok());

  auto sp_b1 = sess->ExecutePortal("p_sp", /*max_rows=*/10);
  ASSERT_TRUE(sp_b1.ok());
  EXPECT_EQ(sp_b1.value().rows[0][1].GetText(), "sc_stream");

  auto sp_b2 = sess->ExecutePortal("p_sp", /*max_rows=*/0);
  ASSERT_TRUE(sp_b2.ok());
  EXPECT_EQ(sp_b2.value().rows.size(), 2190u);
  EXPECT_EQ(sp_b2.value().rows.back()[1].GetText(), "sc_stream");

  // (b) `IDLE` suspended `FOR UPDATE` portal followed by `IDLE` `UPDATE` and
  //     `DROP TABLE` must auto-materialize/release `owned_txn` without
  //     same-session self-deadlock.
  ASSERT_TRUE(
      sess->Parse("s_lock", "SELECT id, v FROM t ORDER BY id FOR UPDATE", {})
          .ok());
  ASSERT_TRUE(sess->BindText("p_lock", "s_lock", {}).ok());
  auto lk1 = sess->ExecutePortal("p_lock", /*max_rows=*/2);
  ASSERT_TRUE(lk1.ok());
  EXPECT_TRUE(lk1.value().suspended);

  ExecOk(*sess, "UPDATE t SET v = 999 WHERE id = 1");
  ExecOk(*sess, "DROP TABLE t");
  ASSERT_TRUE(sess->ClosePortal("p_lock").ok());

  // (c) `SimpleQueryStream` multi-batch wire encoding across 10,000 rows +
  //     mid-stream `1/0` error unwinding.
  ASSERT_TRUE(
      sess->BeginSimpleQueryStream("SELECT g, 'payload_' || g::text "
                                   "FROM generate_series(1, 10000) AS g")
          .ok());

  auto start_res = sess->StartNextSimpleStatement();
  ASSERT_TRUE(start_res.ok());
  EXPECT_TRUE(start_res.value().is_streaming);
  EXPECT_EQ(start_res.value().columns.size(), 2u);

  size_t batch_count = 0;
  size_t total_wire_bytes = 0;
  while (true) {
    wire_detail::PgWireBatchSink sink;
    auto b = sess->FetchNextSimpleBatch(sink);
    ASSERT_TRUE(b.ok()) << b.status().message();
    total_wire_bytes += sink.TakeWireBytes().size();
    ++batch_count;
    if (b.value().finished) {
      break;
    }
  }
  EXPECT_GT(batch_count, 2u);
  EXPECT_GT(total_wire_bytes, 100000u);

  auto done_res = sess->StartNextSimpleStatement();
  ASSERT_TRUE(done_res.ok());
  EXPECT_TRUE(done_res.value().done);

  // Mid-stream wire batch abort via `AbortActivePortalExecute`.
  ASSERT_TRUE(
      sess->Parse("s_big", "SELECT g FROM generate_series(1, 20000) AS g", {})
          .ok());
  ASSERT_TRUE(sess->BindText("p_big", "s_big", {}).ok());

  uint64_t fetched = 0;
  wire_detail::PgWireBatchSink big_sink;
  auto first_wire =
      sess->ExecutePortalBatch("p_big", /*max_rows=*/0,
                               /*is_first_batch=*/true, &fetched, big_sink);
  ASSERT_TRUE(first_wire.ok());
  EXPECT_FALSE(first_wire.value().finished);
  EXPECT_GT(fetched, 0u);
  EXPECT_LE(fetched, wire_detail::kWireStreamBatchMaxRows);

  sess->AbortActivePortalExecute("p_big");
  ASSERT_TRUE(sess->ClosePortal("p_big").ok());

  sess.reset();
}

// =============================================================================
// 4. Failed Portal Re-Execute Latched Error & `ADMIN_SHUTDOWN` Safety
// =============================================================================

TEST_F(StreamingPortalTest, FailedPortalReExecuteAndTerminationSafety) {
  auto sess = MakeSession();

  // (a) Direct mid-stream `22012` error during `ExecutePortal` must latch the
  //     error so re-executing the same portal never returns `Ok` with an empty
  //     `CommandComplete("")`.
  ASSERT_TRUE(sess->Parse("s_err",
                          "SELECT g, 1 / (g - 5000) "
                          "FROM generate_series(1, 10000) AS g",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_err", "s_err", {}).ok());

  auto r1 = sess->ExecutePortal("p_err", /*max_rows=*/0);
  ASSERT_FALSE(r1.ok());
  EXPECT_EQ(r1.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  auto r2 = sess->ExecutePortal("p_err", /*max_rows=*/0);
  ASSERT_FALSE(r2.ok());
  EXPECT_EQ(r2.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  uint64_t fetched = 0;
  wire_detail::PgWireBatchSink err_sink;
  auto r3 =
      sess->ExecutePortalBatch("p_err", /*max_rows=*/0,
                               /*is_first_batch=*/true, &fetched, err_sink);
  ASSERT_FALSE(r3.ok());
  EXPECT_EQ(r3.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  ASSERT_TRUE(sess->ClosePortal("p_err").ok());

  // (b) Suspended IDLE portal that fails during `MaterializeSuspendedIdlePortals`
  //     must NOT leak partial rows (6..4096) on subsequent `ExecutePortal`.
  ASSERT_TRUE(sess->BindText("p_partial", "s_err", {}).ok());
  auto first5 = sess->ExecutePortal("p_partial", /*max_rows=*/5);
  ASSERT_TRUE(first5.ok());
  EXPECT_TRUE(first5.value().suspended);
  EXPECT_EQ(first5.value().rows.size(), 5u);

  auto trig = sess->Execute("SELECT 1");
  ASSERT_FALSE(trig.ok());
  EXPECT_EQ(trig.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  auto re_exec = sess->ExecutePortal("p_partial", /*max_rows=*/0);
  ASSERT_FALSE(re_exec.ok());
  EXPECT_EQ(re_exec.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  ASSERT_TRUE(sess->ClosePortal("p_partial").ok());

  // (c) External termination (`ADMIN_SHUTDOWN`) during Simple Query streaming
  //     must cleanly return `57P01` without dereferencing freed `simple_stream_`.
  auto sess_term_simple = MakeSession();
  const std::string pid_simple =
      ExecOk(*sess_term_simple, "SELECT pg_backend_pid()")
          .rows[0][0]
          .ToPgText();
  ASSERT_TRUE(
      sess_term_simple
          ->BeginSimpleQueryStream(
              "SELECT g, pg_sleep(0.001) "
              "FROM generate_series(1, 50000) AS g "
              "/* long_sql_payload_to_force_heap_std_string_allocation */")
          .ok());
  auto st_simple = sess_term_simple->StartNextSimpleStatement();
  ASSERT_TRUE(st_simple.ok());
  ASSERT_TRUE(st_simple.value().is_streaming);

  // Terminate externally via `sess` while `sess_term_simple` is mid-stream.
  ExecOk(*sess, "SELECT pg_terminate_backend(" + pid_simple + ")");
  wire_detail::PgWireBatchSink term_simple_sink;
  auto term_batch = sess_term_simple->FetchNextSimpleBatch(term_simple_sink);
  ASSERT_FALSE(term_batch.ok());
  EXPECT_EQ(term_batch.status().sql_state(), SqlState::ADMIN_SHUTDOWN);
  sess_term_simple.reset();

  // (d) External termination (`ADMIN_SHUTDOWN`) during Extended Query streaming
  //     must cleanly return `57P01` without dereferencing freed `portal.sql`.
  auto sess_term_ext = MakeSession();
  const std::string pid_ext =
      ExecOk(*sess_term_ext, "SELECT pg_backend_pid()").rows[0][0].ToPgText();
  ASSERT_TRUE(
      sess_term_ext
          ->Parse("s_term",
                  "SELECT g, pg_sleep(0.001) "
                  "FROM generate_series(1, 50000) AS g "
                  "/* long_sql_payload_to_force_heap_std_string_allocation */",
                  {})
          .ok());
  ASSERT_TRUE(sess_term_ext->BindText("p_term", "s_term", {}).ok());
  uint64_t term_fetched = 0;
  wire_detail::PgWireBatchSink term_ext_sink1;
  auto b1 = sess_term_ext->ExecutePortalBatch("p_term", /*max_rows=*/2,
                                              /*is_first_batch=*/true,
                                              &term_fetched, term_ext_sink1);
  ASSERT_TRUE(b1.ok());
  EXPECT_TRUE(b1.value().suspended);

  ExecOk(*sess, "SELECT pg_terminate_backend(" + pid_ext + ")");
  uint64_t term_fetched2 = 0;
  wire_detail::PgWireBatchSink term_ext_sink2;
  auto b2 = sess_term_ext->ExecutePortalBatch("p_term", /*max_rows=*/0,
                                              /*is_first_batch=*/true,
                                              &term_fetched2, term_ext_sink2);
  ASSERT_FALSE(b2.ok());
  EXPECT_EQ(b2.status().sql_state(), SqlState::ADMIN_SHUTDOWN);
  sess_term_ext.reset();

  sess.reset();
}

TEST_F(StreamingPortalTest,
       PgWireBatchSinkYieldBoundariesAndDataChunkOnlyShowExplainPortals) {
  auto sess = MakeSession();
  ExecOk(*sess, "CREATE TABLE p_exp (id INT PRIMARY KEY, v TEXT)");

  // 1. Verify `PgWireBatchSink` yields strictly on both target-byte cap (across
  //    chunk boundaries) and row cap, emitting all rows with exact terminal
  //    `CommandComplete`.
  ASSERT_TRUE(sess->BeginSimpleQueryStream("SELECT g, repeat('x', 32) "
                                           "FROM generate_series(1, 5000) AS g")
                  .ok());
  auto st = sess->StartNextSimpleStatement();
  ASSERT_TRUE(st.ok());
  ASSERT_TRUE(st.value().is_streaming);

  size_t byte_bounded_batches = 0;
  size_t total_rows_via_sink = 0;
  std::string all_wire;
  while (true) {
    // Tight 4 KiB byte cap forces yield on every 1024-row chunk (~45 KiB),
    // yielding >= 5 batches instead of the 2 batches a 4096-row cap would take.
    wire_detail::PgWireBatchSink sink(/*max_rows=*/4096,
                                      /*target_bytes=*/4096);
    auto b = sess->FetchNextSimpleBatch(sink);
    ASSERT_TRUE(b.ok()) << b.status().message();
    total_rows_via_sink += sink.rows_emitted();
    all_wire.append(sink.TakeWireBytes());
    ++byte_bounded_batches;
    if (b.value().finished) {
      break;
    }
  }
  EXPECT_GE(byte_bounded_batches, 5u);
  EXPECT_EQ(total_rows_via_sink, 5000u);
  EXPECT_NE(all_wire.find("SELECT 5000"), std::string::npos);

  // Verify row-cap slicing inside a single chunk (`max_rows = 50` with huge
  // byte cap).
  ASSERT_TRUE(
      sess->BeginSimpleQueryStream("SELECT g FROM generate_series(1, 130) AS g")
          .ok());
  auto st_row = sess->StartNextSimpleStatement();
  ASSERT_TRUE(st_row.ok());
  size_t row_bounded_batches = 0;
  size_t row_cap_total = 0;
  while (true) {
    wire_detail::PgWireBatchSink sink(/*max_rows=*/50,
                                      /*target_bytes=*/1024 * 1024);
    auto b = sess->FetchNextSimpleBatch(sink);
    ASSERT_TRUE(b.ok()) << b.status().message();
    EXPECT_LE(sink.rows_emitted(), 50u);
    row_cap_total += sink.rows_emitted();
    ++row_bounded_batches;
    if (b.value().finished) {
      break;
    }
  }
  EXPECT_EQ(row_bounded_batches, 3u);
  EXPECT_EQ(row_cap_total, 130u);

  // 2. Verify `SHOW` portal executes cleanly via `DataChunk`-only materialization
  //    through both `ExecutePortal` and `ExecutePortalBatch`, releasing RAM at EOF.
  ASSERT_TRUE(sess->Parse("s_show", "SHOW work_mem", {}).ok());
  ASSERT_TRUE(sess->BindText("p_show", "s_show", {}).ok());
  auto show_res = sess->ExecutePortal("p_show", /*max_rows=*/0);
  ASSERT_TRUE(show_res.ok()) << show_res.status().message();
  EXPECT_FALSE(show_res.value().suspended);
  EXPECT_EQ(show_res.value().command_tag, "SHOW");
  ASSERT_EQ(show_res.value().rows.size(), 1u);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
  ASSERT_TRUE(sess->ClosePortal("p_show").ok());

  // 3. Verify `EXPLAIN` portal supports `max_rows=1` pagination over
  //    `DataChunk`-only materialization, releases `materialized_pool` at EOF,
  //    and returns 0 rows + `EXPLAIN` on re-execute.
  ASSERT_TRUE(
      sess->Parse("s_exp", "EXPLAIN SELECT id, v FROM p_exp ORDER BY id", {})
          .ok());
  ASSERT_TRUE(sess->BindText("p_exp", "s_exp", {}).ok());

  auto exp_page1 = sess->ExecutePortal("p_exp", /*max_rows=*/1);
  ASSERT_TRUE(exp_page1.ok()) << exp_page1.status().message();
  EXPECT_TRUE(exp_page1.value().suspended);
  ASSERT_EQ(exp_page1.value().rows.size(), 1u);
  EXPECT_GT(db_->memory_pool()->QueryCurrentBytes(), 0u);

  uint64_t exp_tail_rows = 0;
  wire_detail::PgWireBatchSink exp_sink;
  auto exp_tail = sess->ExecutePortalBatch("p_exp", /*max_rows=*/0,
                                           /*is_first_batch=*/true,
                                           &exp_tail_rows, exp_sink);
  ASSERT_TRUE(exp_tail.ok()) << exp_tail.status().message();
  EXPECT_TRUE(exp_tail.value().finished);
  EXPECT_FALSE(exp_tail.value().suspended);
  EXPECT_GT(exp_tail_rows, 0u);
  EXPECT_NE(exp_sink.TakeWireBytes().find("EXPLAIN"), std::string::npos);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);

  // Re-executing exhausted `EXPLAIN` portal yields 0 rows + `EXPLAIN`.
  auto exp_re = sess->ExecutePortal("p_exp", /*max_rows=*/0);
  ASSERT_TRUE(exp_re.ok()) << exp_re.status().message();
  EXPECT_FALSE(exp_re.value().suspended);
  EXPECT_TRUE(exp_re.value().rows.empty());
  EXPECT_EQ(exp_re.value().command_tag, "EXPLAIN");
  ASSERT_TRUE(sess->ClosePortal("p_exp").ok());
}

// =============================================================================
// 5. Embedded Zero-Boxing `Session::ExecuteChunks()` Parity Across All Classes
// =============================================================================

TEST_F(StreamingPortalTest,
       SessionExecuteChunksCoversAllStatementClassesAndMatchesExecute) {
  auto sess = MakeSession();

  auto flatten_chunks =
      [](const ChunkedQueryResult& res) -> std::vector<std::vector<Value>> {
    std::vector<LogicalType> types;
    types.reserve(res.columns.size());
    for (const ColumnSchema& col : res.columns) {
      types.push_back(col.type);
    }

    std::vector<std::vector<Value>> rows;
    rows.reserve(static_cast<size_t>(res.TotalRowCount()));
    for (const DataChunk& chunk : res.chunks) {
      for (size_t r = 0; r < chunk.size(); ++r) {
        rows.push_back(ExtractChunkRow(chunk, r, types));
      }
    }
    return rows;
  };

  auto expect_parity = [&](const ChunkedQueryResult& chunked,
                           const QueryResult& row_res,
                           std::string_view label) {
    SCOPED_TRACE(label);
    EXPECT_TRUE(row_res.chunks.empty());
    EXPECT_EQ(chunked.command_tag, row_res.command_tag);
    EXPECT_EQ(chunked.rows_affected, row_res.rows_affected);
    ASSERT_EQ(chunked.columns.size(), row_res.columns.size());
    for (size_t c = 0; c < chunked.columns.size(); ++c) {
      EXPECT_EQ(chunked.columns[c].name, row_res.columns[c].name);
      EXPECT_EQ(chunked.columns[c].type, row_res.columns[c].type);
    }

    const auto actual_rows = flatten_chunks(chunked);
    EXPECT_EQ(chunked.TotalRowCount(), row_res.TotalRowCount());
    ASSERT_EQ(actual_rows.size(), row_res.rows.size());
    for (size_t r = 0; r < actual_rows.size(); ++r) {
      ASSERT_EQ(actual_rows[r].size(), row_res.rows[r].size());
      for (size_t c = 0; c < actual_rows[r].size(); ++c) {
        const Value& a = actual_rows[r][c];
        const Value& b = row_res.rows[r][c];
        EXPECT_EQ(a.IsNull(), b.IsNull()) << "row=" << r << " col=" << c;
        EXPECT_EQ(a.Type(), b.Type()) << "row=" << r << " col=" << c;
        if (!a.IsNull() && !b.IsNull()) {
          EXPECT_EQ(a.ToPgText(), b.ToPgText()) << "row=" << r << " col=" << c;
        }
      }
    }
  };

  // 1. Multi-statement SQL returning 3 ChunkedQueryResults with exact
  //    command tags and rows_affected.
  auto multi_res = sess->ExecuteChunks(
      "CREATE TABLE ec_items ("
      "  id INT PRIMARY KEY,"
      "  big BIGINT,"
      "  score DOUBLE PRECISION,"
      "  note TEXT"
      ");"
      "INSERT INTO ec_items "
      "SELECT g, "
      "       CASE WHEN g % 5 = 0 THEN NULL ELSE g::BIGINT * 1000000000 END, "
      "       CASE WHEN g % 7 = 0 THEN NULL ELSE g::DOUBLE PRECISION * 0.25 END, "
      "       CASE WHEN g % 3 = 0 THEN NULL ELSE 'row_' || g::TEXT END "
      "FROM generate_series(1, 2500) AS g;"
      "SELECT id, big, score, note FROM ec_items ORDER BY id;");
  ASSERT_TRUE(multi_res.ok()) << multi_res.status().message();
  ASSERT_EQ(multi_res.value().size(), 3u);

  EXPECT_EQ(multi_res.value()[0].command_tag, "CREATE TABLE");
  EXPECT_TRUE(multi_res.value()[0].chunks.empty());
  EXPECT_EQ(multi_res.value()[0].TotalRowCount(), 0u);

  EXPECT_EQ(multi_res.value()[1].command_tag, "INSERT 0 2500");
  EXPECT_EQ(multi_res.value()[1].rows_affected, 2500u);
  EXPECT_TRUE(multi_res.value()[1].chunks.empty());
  EXPECT_EQ(multi_res.value()[1].TotalRowCount(), 0u);

  // 2. Large SELECT (> 2500 rows -> 2500 rows spanning >= 3 DataChunks)
  //    compared cell-by-cell against Session::Execute() including NULLs,
  //    INT4, INT8, FLOAT8, and TEXT.
  const ChunkedQueryResult& large_chunked = multi_res.value()[2];
  EXPECT_EQ(large_chunked.TotalRowCount(), 2500u);
  EXPECT_GE(large_chunked.chunks.size(), 3u);
  const QueryResult large_exec =
      ExecOk(*sess, "SELECT id, big, score, note FROM ec_items ORDER BY id");
  expect_parity(large_chunked, large_exec, "large_select_2500");

  // 3. Empty SELECT (WHERE 1 = 0): columns non-empty, chunks empty, 0 rows.
  auto empty_res = sess->ExecuteChunks(
      "SELECT id, big, score, note FROM ec_items WHERE 1 = 0");
  ASSERT_TRUE(empty_res.ok()) << empty_res.status().message();
  ASSERT_EQ(empty_res.value().size(), 1u);
  EXPECT_FALSE(empty_res.value()[0].columns.empty());
  EXPECT_TRUE(empty_res.value()[0].chunks.empty());
  EXPECT_EQ(empty_res.value()[0].TotalRowCount(), 0u);
  EXPECT_EQ(empty_res.value()[0].command_tag, "SELECT 0");
  expect_parity(
      empty_res.value()[0],
      ExecOk(*sess, "SELECT id, big, score, note FROM ec_items WHERE 1 = 0"),
      "empty_select");

  // 4. PointPlan (0-row and 1-row PK lookup).
  auto pt_miss = sess->ExecuteChunks(
      "SELECT id, big, score, note FROM ec_items WHERE id = 999999");
  ASSERT_TRUE(pt_miss.ok()) << pt_miss.status().message();
  ASSERT_EQ(pt_miss.value().size(), 1u);
  EXPECT_TRUE(pt_miss.value()[0].chunks.empty());
  EXPECT_EQ(pt_miss.value()[0].TotalRowCount(), 0u);
  expect_parity(
      pt_miss.value()[0],
      ExecOk(*sess,
             "SELECT id, big, score, note FROM ec_items WHERE id = 999999"),
      "point_miss");

  auto pt_hit =
      sess->ExecuteChunks("SELECT id, big, score, note FROM ec_items WHERE id = 42");
  ASSERT_TRUE(pt_hit.ok()) << pt_hit.status().message();
  ASSERT_EQ(pt_hit.value().size(), 1u);
  ASSERT_EQ(pt_hit.value()[0].chunks.size(), 1u);
  EXPECT_EQ(pt_hit.value()[0].TotalRowCount(), 1u);
  expect_parity(
      pt_hit.value()[0],
      ExecOk(*sess, "SELECT id, big, score, note FROM ec_items WHERE id = 42"),
      "point_hit");

  // 5. KvDirectPlan (IDLE and IN_TXN).
  auto kv_put =
      sess->ExecuteChunks("SELECT rocksql_kv_put('ec_ns', 'k1', 'v1')");
  ASSERT_TRUE(kv_put.ok()) << kv_put.status().message();
  ASSERT_EQ(kv_put.value().size(), 1u);
  ASSERT_EQ(kv_put.value()[0].chunks.size(), 1u);
  EXPECT_EQ(kv_put.value()[0].TotalRowCount(), 1u);
  EXPECT_EQ(kv_put.value()[0].command_tag, "SELECT 1");

  auto kv_get = sess->ExecuteChunks("SELECT rocksql_kv_get('ec_ns', 'k1')");
  ASSERT_TRUE(kv_get.ok()) << kv_get.status().message();
  ASSERT_EQ(kv_get.value().size(), 1u);
  expect_parity(kv_get.value()[0],
                ExecOk(*sess, "SELECT rocksql_kv_get('ec_ns', 'k1')"),
                "kv_get_idle");

  // 6. INSERT/UPDATE/DELETE ... RETURNING (both chunks and rows_affected)
  //    and non-RETURNING DML (rows_affected, empty chunks).
  auto ins_ret = sess->ExecuteChunks(
      "INSERT INTO ec_items VALUES (3001, 11, 2.5, 'new1'), "
      "(3002, NULL, 3.5, 'new2') RETURNING id, big, note");
  ASSERT_TRUE(ins_ret.ok()) << ins_ret.status().message();
  ASSERT_EQ(ins_ret.value().size(), 1u);
  EXPECT_EQ(ins_ret.value()[0].rows_affected, 2u);
  EXPECT_EQ(ins_ret.value()[0].TotalRowCount(), 2u);
  EXPECT_EQ(ins_ret.value()[0].command_tag, "INSERT 0 2");
  {
    auto rows = flatten_chunks(ins_ret.value()[0]);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    ASSERT_EQ(rows.size(), 2u);
    ASSERT_EQ(rows[0].size(), 3u);
    EXPECT_EQ(rows[0][0].GetInt4(), 3001);
    ASSERT_FALSE(rows[0][1].IsNull());
    EXPECT_EQ(rows[0][1].GetInt8(), 11);
    EXPECT_EQ(rows[0][2].GetText(), "new1");
    EXPECT_EQ(rows[1][0].GetInt4(), 3002);
    EXPECT_TRUE(rows[1][1].IsNull());
    EXPECT_EQ(rows[1][2].GetText(), "new2");
  }

  auto upd_ret = sess->ExecuteChunks(
      "UPDATE ec_items SET note = 'updated' WHERE id IN (3001, 3002) "
      "RETURNING id, note");
  ASSERT_TRUE(upd_ret.ok()) << upd_ret.status().message();
  ASSERT_EQ(upd_ret.value().size(), 1u);
  EXPECT_EQ(upd_ret.value()[0].rows_affected, 2u);
  EXPECT_EQ(upd_ret.value()[0].TotalRowCount(), 2u);
  EXPECT_EQ(upd_ret.value()[0].command_tag, "UPDATE 2");
  {
    auto rows = flatten_chunks(upd_ret.value()[0]);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    ASSERT_EQ(rows.size(), 2u);
    ASSERT_EQ(rows[0].size(), 2u);
    EXPECT_EQ(rows[0][0].GetInt4(), 3001);
    EXPECT_EQ(rows[0][1].GetText(), "updated");
    EXPECT_EQ(rows[1][0].GetInt4(), 3002);
    EXPECT_EQ(rows[1][1].GetText(), "updated");
  }

  auto del_ret = sess->ExecuteChunks(
      "DELETE FROM ec_items WHERE id IN (3001, 3002) RETURNING id");
  ASSERT_TRUE(del_ret.ok()) << del_ret.status().message();
  ASSERT_EQ(del_ret.value().size(), 1u);
  EXPECT_EQ(del_ret.value()[0].rows_affected, 2u);
  EXPECT_EQ(del_ret.value()[0].TotalRowCount(), 2u);
  EXPECT_EQ(del_ret.value()[0].command_tag, "DELETE 2");
  {
    auto rows = flatten_chunks(del_ret.value()[0]);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a[0].GetInt4() < b[0].GetInt4();
    });
    ASSERT_EQ(rows.size(), 2u);
    ASSERT_EQ(rows[0].size(), 1u);
    EXPECT_EQ(rows[0][0].GetInt4(), 3001);
    EXPECT_EQ(rows[1][0].GetInt4(), 3002);
  }

  auto ins_plain = sess->ExecuteChunks(
      "INSERT INTO ec_items VALUES (3003, 99, 1.0, 'plain')");
  ASSERT_TRUE(ins_plain.ok()) << ins_plain.status().message();
  ASSERT_EQ(ins_plain.value().size(), 1u);
  EXPECT_TRUE(ins_plain.value()[0].chunks.empty());
  EXPECT_EQ(ins_plain.value()[0].rows_affected, 1u);
  EXPECT_EQ(ins_plain.value()[0].command_tag, "INSERT 0 1");

  auto upd_plain =
      sess->ExecuteChunks("UPDATE ec_items SET note = 'plain2' WHERE id = 3003");
  ASSERT_TRUE(upd_plain.ok()) << upd_plain.status().message();
  ASSERT_EQ(upd_plain.value().size(), 1u);
  EXPECT_TRUE(upd_plain.value()[0].chunks.empty());
  EXPECT_EQ(upd_plain.value()[0].rows_affected, 1u);
  EXPECT_EQ(upd_plain.value()[0].command_tag, "UPDATE 1");

  auto del_plain =
      sess->ExecuteChunks("DELETE FROM ec_items WHERE id = 3003");
  ASSERT_TRUE(del_plain.ok()) << del_plain.status().message();
  ASSERT_EQ(del_plain.value().size(), 1u);
  EXPECT_TRUE(del_plain.value()[0].chunks.empty());
  EXPECT_EQ(del_plain.value()[0].rows_affected, 1u);
  EXPECT_EQ(del_plain.value()[0].command_tag, "DELETE 1");

  // 7. SET, SHOW work_mem, EXPLAIN SELECT ..., BEGIN, IN_TXN KV/SHOW, COMMIT.
  auto set_res = sess->ExecuteChunks("SET work_mem = '8MB'");
  ASSERT_TRUE(set_res.ok()) << set_res.status().message();
  ASSERT_EQ(set_res.value().size(), 1u);
  EXPECT_EQ(set_res.value()[0].command_tag, "SET");
  EXPECT_TRUE(set_res.value()[0].chunks.empty());

  auto show_res = sess->ExecuteChunks("SHOW work_mem");
  ASSERT_TRUE(show_res.ok()) << show_res.status().message();
  ASSERT_EQ(show_res.value().size(), 1u);
  expect_parity(show_res.value()[0], ExecOk(*sess, "SHOW work_mem"),
                "show_work_mem_idle");

  auto exp_res = sess->ExecuteChunks(
      "EXPLAIN SELECT id, note FROM ec_items WHERE id > 10 ORDER BY id");
  ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
  ASSERT_EQ(exp_res.value().size(), 1u);
  EXPECT_GE(exp_res.value()[0].TotalRowCount(), 1u);
  expect_parity(
      exp_res.value()[0],
      ExecOk(*sess,
             "EXPLAIN SELECT id, note FROM ec_items WHERE id > 10 ORDER BY id"),
      "explain_select");

  auto txn_res = sess->ExecuteChunks(
      "BEGIN;"
      "SELECT rocksql_kv_get('ec_ns', 'k1');"
      "SHOW work_mem;"
      "COMMIT;");
  ASSERT_TRUE(txn_res.ok()) << txn_res.status().message();
  ASSERT_EQ(txn_res.value().size(), 4u);
  EXPECT_EQ(txn_res.value()[0].command_tag, "BEGIN");
  EXPECT_EQ(txn_res.value()[1].command_tag, "SELECT 1");
  ASSERT_EQ(txn_res.value()[1].chunks.size(), 1u);
  expect_parity(txn_res.value()[1],
                ExecOk(*sess, "SELECT rocksql_kv_get('ec_ns', 'k1')"),
                "kv_get_in_txn");
  expect_parity(txn_res.value()[2], ExecOk(*sess, "SHOW work_mem"),
                "show_work_mem_in_txn");
  EXPECT_EQ(txn_res.value()[3].command_tag, "COMMIT");

  // 8. Empty and semicolon-only SQL return empty result vectors cleanly.
  for (std::string_view noop_sql : {"", "; ;"}) {
    auto chunk_noop = sess->ExecuteChunks(noop_sql);
    auto row_noop = sess->Execute(noop_sql);
    ASSERT_TRUE(chunk_noop.ok())
        << noop_sql << ": " << chunk_noop.status().message();
    ASSERT_TRUE(row_noop.ok())
        << noop_sql << ": " << row_noop.status().message();
    EXPECT_TRUE(chunk_noop.value().empty()) << noop_sql;
    EXPECT_EQ(chunk_noop.value().size(), row_noop.value().size()) << noop_sql;
  }

  // 9. Mid-batch error propagation halts execution before trailing statements.
  auto mid_err = sess->ExecuteChunks(
      "SELECT 1;"
      "SELECT 1 / 0;"
      "INSERT INTO ec_items VALUES (3011, 2, 2.0, 'should_not_exist');");
  ASSERT_FALSE(mid_err.ok());
  EXPECT_EQ(mid_err.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  EXPECT_TRUE(
      ExecOk(*sess, "SELECT id FROM ec_items WHERE id = 3011").rows.empty());

  // Inside an explicit transaction, a mid-batch failure also transitions the
  // session cleanly into `FAILED_TXN`.
  auto mid_txn_err = sess->ExecuteChunks(
      "BEGIN;"
      "SELECT 1;"
      "SELECT 1 / 0;"
      "INSERT INTO ec_items VALUES (3012, 3, 3.0, 'should_not_exist');");
  ASSERT_FALSE(mid_txn_err.ok());
  EXPECT_EQ(mid_txn_err.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  EXPECT_EQ(sess->txn_state(), Session::TxnState::FAILED_TXN);
  ExecOk(*sess, "ROLLBACK");
  EXPECT_EQ(sess->txn_state(), Session::TxnState::IDLE);
  EXPECT_TRUE(
      ExecOk(*sess, "SELECT id FROM ec_items WHERE id = 3012").rows.empty());
}

}  // namespace
}  // namespace rocksql
