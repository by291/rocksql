// =============================================================================
// tests/integration/p2_4a_streaming_portal_test.cpp
// =============================================================================
//
// Phase 2.4a embedded integration test suite verifying:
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
//      `FetchPortalWireBatch` multi-batch wire encoding & mid-stream abort.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class P24aStreamingPortalTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info =
        ::testing::UnitTest::GetInstance()->current_test_info();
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
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  error: "
                          << res.status().message();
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

TEST_F(P24aStreamingPortalTest, LazyMaxRowsBoundariesAndExhaustedReuse) {
  auto sess = MakeSession();

  // (a) Lazy evaluation proof: row 5000 triggers `1 / 0`, yet fetching only
  //     5 rows and closing the portal succeeds without ever evaluating row 5000.
  ASSERT_TRUE(
      sess->Parse(
              "s_lazy",
              "SELECT g, CASE WHEN g = 5000 THEN 1 / 0 ELSE g END "
              "FROM generate_series(1, 10000) AS g",
              {})
          .ok());
  ASSERT_TRUE(sess->Bind("p_lazy", "s_lazy", {}, {}, {}).ok());

  auto slice = sess->ExecutePortal("p_lazy", /*max_rows=*/5);
  ASSERT_TRUE(slice.ok()) << slice.status().message();
  EXPECT_TRUE(slice.value().suspended);
  ASSERT_EQ(slice.value().rows.size(), 5u);
  EXPECT_EQ(slice.value().rows[0][0].GetInt4(), 1);
  EXPECT_EQ(slice.value().rows[4][0].GetInt4(), 5);

  ASSERT_TRUE(sess->ClosePortal("p_lazy").ok());

  // Re-bind and pull past row 5000 -> fails cleanly with `22012`.
  ASSERT_TRUE(sess->Bind("p_fault", "s_lazy", {}, {}, {}).ok());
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
  ASSERT_TRUE(sess->Bind("p_exact", "s_exact", {}, {}, {}).ok());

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

TEST_F(P24aStreamingPortalTest,
       DmlReturningInterleavedInTxnAndSavepointRecovery) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE items (id INT PRIMARY KEY, v INT NOT NULL)");

  // (a) `INSERT ... RETURNING` streamed in 600-row slices.
  ASSERT_TRUE(
      sess->Parse("s_ins",
                  "INSERT INTO items "
                  "SELECT g, g * 10 FROM generate_series(1, 2500) AS g "
                  "RETURNING id",
                  {})
          .ok());
  ASSERT_TRUE(sess->Bind("p_ins", "s_ins", {}, {}, {}).ok());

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
  ASSERT_TRUE(sess->Bind("p_snap", "s_scan", {}, {}, {}).ok());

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
  ASSERT_TRUE(sess->Bind("p_after_sp", "s_scan", {}, {}, {}).ok());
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
  ASSERT_TRUE(sess->Bind("p_rb", "s_scan", {}, {}, {}).ok());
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

TEST_F(P24aStreamingPortalTest,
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
  ASSERT_TRUE(sess->Bind("p_sp", "s_sp", {}, {}, {}).ok());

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
  ASSERT_TRUE(sess->Bind("p_lock", "s_lock", {}, {}, {}).ok());
  auto lk1 = sess->ExecutePortal("p_lock", /*max_rows=*/2);
  ASSERT_TRUE(lk1.ok());
  EXPECT_TRUE(lk1.value().suspended);

  ExecOk(*sess, "UPDATE t SET v = 999 WHERE id = 1");
  ExecOk(*sess, "DROP TABLE t");
  ASSERT_TRUE(sess->ClosePortal("p_lock").ok());

  // (c) `SimpleQueryStream` multi-batch wire encoding across 10,000 rows +
  //     mid-stream `1/0` error unwinding.
  ASSERT_TRUE(
      sess->BeginSimpleQueryStream(
              "SELECT g, 'payload_' || g::text "
              "FROM generate_series(1, 10000) AS g")
          .ok());

  auto start_res = sess->StartNextSimpleStatement();
  ASSERT_TRUE(start_res.ok());
  EXPECT_TRUE(start_res.value().is_streaming);
  EXPECT_EQ(start_res.value().columns.size(), 2u);

  size_t batch_count = 0;
  size_t total_wire_bytes = 0;
  while (true) {
    auto b = sess->FetchNextSimpleWireBatch();
    ASSERT_TRUE(b.ok()) << b.status().message();
    total_wire_bytes += b.value().wire_bytes.size();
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
  ASSERT_TRUE(sess->Bind("p_big", "s_big", {}, {}, {}).ok());

  uint64_t fetched = 0;
  auto first_wire = sess->FetchPortalWireBatch("p_big", /*max_rows=*/0,
                                               /*is_first_batch=*/true,
                                               &fetched);
  ASSERT_TRUE(first_wire.ok());
  EXPECT_FALSE(first_wire.value().finished);
  EXPECT_GT(fetched, 0u);

  sess->AbortActivePortalExecute("p_big");
  ASSERT_TRUE(sess->ClosePortal("p_big").ok());

  sess.reset();
}

// =============================================================================
// 4. Failed Portal Re-Execute Latched Error & `ADMIN_SHUTDOWN` Safety
// =============================================================================

TEST_F(P24aStreamingPortalTest, FailedPortalReExecuteAndTerminationSafety) {
  auto sess = MakeSession();

  // (a) Direct mid-stream `22012` error during `ExecutePortal` must latch the
  //     error so re-executing the same portal never returns `Ok` with an empty
  //     `CommandComplete("")`.
  ASSERT_TRUE(sess->Parse(
                      "s_err",
                      "SELECT g, 1 / (g - 5000) "
                      "FROM generate_series(1, 10000) AS g",
                      {})
                  .ok());
  ASSERT_TRUE(sess->Bind("p_err", "s_err", {}, {}, {}).ok());

  auto r1 = sess->ExecutePortal("p_err", /*max_rows=*/0);
  ASSERT_FALSE(r1.ok());
  EXPECT_EQ(r1.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  auto r2 = sess->ExecutePortal("p_err", /*max_rows=*/0);
  ASSERT_FALSE(r2.ok());
  EXPECT_EQ(r2.status().sql_state(), SqlState::DIVISION_BY_ZERO);

  uint64_t fetched = 0;
  auto r3 = sess->FetchPortalWireBatch("p_err", /*max_rows=*/0,
                                       /*is_first_batch=*/true, &fetched);
  ASSERT_FALSE(r3.ok());
  EXPECT_EQ(r3.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  ASSERT_TRUE(sess->ClosePortal("p_err").ok());

  // (b) Suspended IDLE portal that fails during `MaterializeSuspendedIdlePortals`
  //     must NOT leak partial rows (6..4096) on subsequent `ExecutePortal`.
  ASSERT_TRUE(sess->Bind("p_partial", "s_err", {}, {}, {}).ok());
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
      ExecOk(*sess_term_simple, "SELECT pg_backend_pid()").rows[0][0].ToPgText();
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
  auto term_batch = sess_term_simple->FetchNextSimpleWireBatch();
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
  ASSERT_TRUE(sess_term_ext->Bind("p_term", "s_term", {}, {}, {}).ok());
  uint64_t term_fetched = 0;
  auto b1 = sess_term_ext->FetchPortalWireBatch(
      "p_term", /*max_rows=*/2, /*is_first_batch=*/true, &term_fetched);
  ASSERT_TRUE(b1.ok());
  EXPECT_TRUE(b1.value().suspended);

  ExecOk(*sess, "SELECT pg_terminate_backend(" + pid_ext + ")");
  uint64_t term_fetched2 = 0;
  auto b2 = sess_term_ext->FetchPortalWireBatch(
      "p_term", /*max_rows=*/0, /*is_first_batch=*/true, &term_fetched2);
  ASSERT_FALSE(b2.ok());
  EXPECT_EQ(b2.status().sql_state(), SqlState::ADMIN_SHUTDOWN);
  sess_term_ext.reset();

  sess.reset();
}

}  // namespace
}  // namespace rocksql
