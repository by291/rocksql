// =============================================================================
// tests/integration/group_commit_test.cpp — Group Commit Integration
// =============================================================================
//
// Embedded multi-session integration tests for Commit Watermark
// Tracker & Leader-Follower Group Commit:
//
//   1. SyncWalConcurrentSessionsCoalesceAndRecoverOnReopen:
//      8 concurrent sessions under `sync_wal = true` and
//      `group_commit_delay_us = 2000` commit 120 disjoint INSERT/UPDATE
//      transactions, verifying WAL batch coalescing (`coalesced_batches > 0`,
//      `total_batches < committed_txns`), exact row survival, and crash-safe
//      recovery of `CurrentTimestamp()` and all rows across Database reopen.
//   2. ConcurrentSerializableWriteSkewAndFeketeUnderGroupCommit:
//      Concurrent `SERIALIZABLE` sessions under `sync_wal = true` and
//      `group_commit_delay_us = 5000` run barrier-aligned Write Skew pairs,
//      3-txn cycles, and Fekete Read-Only Anomaly schedules, verifying exact
//      `40001` rejection and zero anomalies.
//   3. ConcurrentReadCommittedAndRepeatableReadContentionUnderGroupCommit:
//      Hot-row `UPDATE` contention and barrier-aligned `INSERT` uniqueness
//      stress (`23505`) across `READ COMMITTED` and `REPEATABLE READ` sessions
//      under active Group Commit, verifying zero lost updates and exact balance
//      conservation.
//   4. MixedDmlTransactionalDdlAndCreateIndexBarriers:
//      Concurrent DML writers alongside transactional `CREATE/DROP TABLE`
//      (`BEGIN ... COMMIT`) and non-transactional `CREATE INDEX`
//      (`CommitExternalBatch`), verifying zero deadlocks (`40P01`),
//      `barrier_batches > 0`, and intact catalog + index + data consistency.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"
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

}  // namespace

// =============================================================================
// 1. Concurrent sync_wal=true DML Coalescing & Crash-Safe Reopen Recovery
// =============================================================================

TEST(GroupCommitIntegrationTest,
     SyncWalConcurrentSessionsCoalesceAndRecoverOnReopen) {
  ScopedTempDir tmp("rocksql_gc_int_sync_coalesce");

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.group_commit_delay_us = 2000;
  cfg.group_commit_max_batch_size = 64;

  constexpr int kWorkers = 8;
  constexpr int kTxnsPerWorker = 15;
  constexpr int kTotalTxns = kWorkers * kTxnsPerWorker;

  uint64_t ts_before_close = 0;

  // Open Database with strict `sync_wal = true` and a 2ms Leader
  // coalescing window. All 8 sessions synchronize on `commit_barrier` right
  // before `COMMIT` each round so their disjoint INSERT + UPDATE transactions
  // consistently coalesce into multi-txn WAL WriteBatches.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto admin = db->CreateSession();
    MustExecOne(admin.get(),
                "CREATE TABLE gc_items ("
                "id INT PRIMARY KEY, "
                "worker INT NOT NULL, "
                "val INT NOT NULL, "
                "note TEXT NOT NULL)");

    std::barrier commit_barrier(kWorkers);
    std::mutex err_mu;
    std::vector<std::string> errors;
    std::atomic<int> committed_count{0};

    auto record_error = [&](const std::string& msg) {
      std::lock_guard<std::mutex> lk(err_mu);
      errors.push_back(msg);
    };

    std::vector<std::thread> workers;
    workers.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
      workers.emplace_back([&, w]() {
        auto sess = db->CreateSession();
        for (int step = 0; step < kTxnsPerWorker; ++step) {
          const int id = w * kTxnsPerWorker + step + 1;
          const int init_val = id * 10;
          const int final_val = id * 100 + w;
          bool txn_ok = true;

          if (auto r = sess->Execute("BEGIN"); !r.ok()) {
            txn_ok = false;
            record_error("BEGIN failed: " + r.status().message());
          }
          if (txn_ok) {
            const std::string ins_sql =
                "INSERT INTO gc_items VALUES (" + std::to_string(id) + ", " +
                std::to_string(w) + ", " + std::to_string(init_val) +
                ", 'staged')";
            if (auto r = sess->Execute(ins_sql); !r.ok()) {
              txn_ok = false;
              record_error("INSERT failed: " + r.status().message());
            }
          }
          if (txn_ok) {
            const std::string upd_sql =
                "UPDATE gc_items SET val = " + std::to_string(final_val) +
                ", note = 'committed' WHERE id = " + std::to_string(id);
            if (auto r = sess->Execute(upd_sql); !r.ok()) {
              txn_ok = false;
              record_error("UPDATE failed: " + r.status().message());
            }
          }

          // Align all 8 threads unconditionally before COMMIT so no worker can
          // leave peers stranded on an error path, and all 8 enter the commit
          // queue together inside the 2ms coalescing window.
          commit_barrier.arrive_and_wait();

          if (txn_ok) {
            if (auto r = sess->Execute("COMMIT"); !r.ok()) {
              record_error("COMMIT failed: " + r.status().message());
            } else {
              committed_count.fetch_add(1, std::memory_order_relaxed);
            }
          } else {
            (void)sess->Execute("ROLLBACK");
          }
        }
      });
    }

    for (std::thread& t : workers) {
      t.join();
    }

    ASSERT_TRUE(errors.empty()) << errors[0];
    EXPECT_EQ(committed_count.load(), kTotalTxns);

    // Account for the initial transactional `CREATE TABLE gc_items` DDL commit
    // (`+1`) alongside the `kTotalTxns` DML commits.
    const CommitPipelineStats stats =
        db->txn_manager()->GetCommitPipelineStats();
    EXPECT_EQ(stats.committed_txns, static_cast<uint64_t>(kTotalTxns) + 1u);
    EXPECT_GT(stats.coalesced_batches, 0u);
    EXPECT_LT(stats.total_batches, stats.committed_txns);
    EXPECT_GE(stats.max_batch_size, 2u);
    EXPECT_EQ(stats.failed_batches, 0u);

    ts_before_close = db->txn_manager()->CurrentTimestamp();
    EXPECT_EQ(ts_before_close, static_cast<uint64_t>(kTotalTxns) + 1u);

    QueryResult rows_qr = MustExecOne(
        admin.get(), "SELECT id, worker, val, note FROM gc_items ORDER BY id");
    ASSERT_EQ(rows_qr.rows.size(), static_cast<size_t>(kTotalTxns));
    for (int i = 0; i < kTotalTxns; ++i) {
      const int expected_id = i + 1;
      const int expected_worker = i / kTxnsPerWorker;
      const int expected_val = expected_id * 100 + expected_worker;
      EXPECT_EQ(rows_qr.rows[i][0].GetInt4(), expected_id);
      EXPECT_EQ(rows_qr.rows[i][1].GetInt4(), expected_worker);
      EXPECT_EQ(rows_qr.rows[i][2].GetInt4(), expected_val);
      EXPECT_EQ(rows_qr.rows[i][3].GetText(), "committed");
    }
  }

  // Reopen on the same `data_dir` and verify `meta:last_commit_ts`
  // (`CurrentTimestamp()`) and every durable row survived WAL recovery.
  {
    auto reopened_res = Database::Open(cfg);
    ASSERT_TRUE(reopened_res.ok()) << reopened_res.status().message();
    auto reopened = std::move(reopened_res).value();

    EXPECT_EQ(reopened->txn_manager()->CurrentTimestamp(), ts_before_close);

    auto check = reopened->CreateSession();
    QueryResult rows_qr = MustExecOne(
        check.get(), "SELECT id, worker, val, note FROM gc_items ORDER BY id");
    ASSERT_EQ(rows_qr.rows.size(), static_cast<size_t>(kTotalTxns));
    for (int i = 0; i < kTotalTxns; ++i) {
      const int expected_id = i + 1;
      const int expected_worker = i / kTxnsPerWorker;
      const int expected_val = expected_id * 100 + expected_worker;
      EXPECT_EQ(rows_qr.rows[i][0].GetInt4(), expected_id);
      EXPECT_EQ(rows_qr.rows[i][1].GetInt4(), expected_worker);
      EXPECT_EQ(rows_qr.rows[i][2].GetInt4(), expected_val);
      EXPECT_EQ(rows_qr.rows[i][3].GetText(), "committed");
    }
  }
}

// =============================================================================
// 2. Concurrent SERIALIZABLE Write Skew, 3-Txn Cycles & Fekete Anomaly
// =============================================================================

TEST(GroupCommitIntegrationTest,
     ConcurrentSerializableWriteSkewAndFeketeUnderGroupCommit) {
  ScopedTempDir tmp("rocksql_gc_int_ssi_skew_fekete");

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.group_commit_delay_us = 5000;
  cfg.group_commit_max_batch_size = 64;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto obs = db->CreateSession();
  MustExecOne(
      obs.get(),
      "CREATE TABLE doctors (id INT PRIMARY KEY, on_call BOOLEAN NOT NULL)");
  MustExecOne(obs.get(), "INSERT INTO doctors VALUES (1, true), (2, true)");
  MustExecOne(
      obs.get(),
      "CREATE TABLE disjoint_work (id INT PRIMARY KEY, v INT NOT NULL)");
  MustExecOne(obs.get(),
              "CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT NULL)");
  MustExecOne(obs.get(), "INSERT INTO acct VALUES (1, 100), (2, 100)");
  MustExecOne(obs.get(),
              "CREATE TABLE tri (id INT PRIMARY KEY, val INT NOT NULL)");
  MustExecOne(obs.get(), "INSERT INTO tri VALUES (1, 10), (2, 20), (3, 30)");

  // Part 1: Simultaneous Doctor-on-Call Write Skew pairs aligned on a barrier
  // with two disjoint SERIALIZABLE writers entering the same Group Commit
  // batch. Because `delay_us = 5000`, all 4 transactions coalesce together:
  // both disjoint writers and strictly ONE doctor-on-call writer commit, while
  // the conflicting write-skew partner fails with `40001` (`SsiManager` checks
  // same-batch `committing` peers via `pending_new_in_conflicts`).
  constexpr int kSkewRounds = 4;
  for (int r = 0; r < kSkewRounds; ++r) {
    MustExecOne(obs.get(), "UPDATE doctors SET on_call = true");

    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();
    auto s3 = db->CreateSession();
    auto s4 = db->CreateSession();

    std::barrier read_done_barrier(2);
    std::barrier commit_barrier(4);

    Result<std::vector<QueryResult>> c1_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    Result<std::vector<QueryResult>> c2_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    Result<std::vector<QueryResult>> c3_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    Result<std::vector<QueryResult>> c4_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");

    std::thread th1([&]() {
      EXPECT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      if (r % 2 == 0) {
        EXPECT_EQ(
            QueryInt8Scalar(
                s1.get(), "SELECT COUNT(*) FROM doctors WHERE on_call = true"),
            2);
      } else {
        auto qr =
            MustExecOne(s1.get(), "SELECT on_call FROM doctors WHERE id = 2");
        EXPECT_TRUE(qr.rows[0][0].GetBool());
      }
      read_done_barrier.arrive_and_wait();
      EXPECT_TRUE(
          s1->Execute("UPDATE doctors SET on_call = false WHERE id = 1").ok());
      commit_barrier.arrive_and_wait();
      c1_res = s1->Execute("COMMIT");
    });

    std::thread th2([&]() {
      EXPECT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      if (r % 2 == 0) {
        EXPECT_EQ(
            QueryInt8Scalar(
                s2.get(), "SELECT COUNT(*) FROM doctors WHERE on_call = true"),
            2);
      } else {
        auto qr =
            MustExecOne(s2.get(), "SELECT on_call FROM doctors WHERE id = 1");
        EXPECT_TRUE(qr.rows[0][0].GetBool());
      }
      read_done_barrier.arrive_and_wait();
      EXPECT_TRUE(
          s2->Execute("UPDATE doctors SET on_call = false WHERE id = 2").ok());
      commit_barrier.arrive_and_wait();
      c2_res = s2->Execute("COMMIT");
    });

    std::thread th3([&]() {
      EXPECT_TRUE(s3->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      const int id = r * 2 + 1;
      EXPECT_TRUE(s3->Execute("INSERT INTO disjoint_work VALUES (" +
                              std::to_string(id) + ", " +
                              std::to_string(100 + r) + ")")
                      .ok());
      commit_barrier.arrive_and_wait();
      c3_res = s3->Execute("COMMIT");
    });

    std::thread th4([&]() {
      EXPECT_TRUE(s4->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      const int id = r * 2 + 2;
      EXPECT_TRUE(s4->Execute("INSERT INTO disjoint_work VALUES (" +
                              std::to_string(id) + ", " +
                              std::to_string(200 + r) + ")")
                      .ok());
      commit_barrier.arrive_and_wait();
      c4_res = s4->Execute("COMMIT");
    });

    th1.join();
    th2.join();
    th3.join();
    th4.join();

    ASSERT_TRUE(c3_res.ok()) << c3_res.status().message();
    ASSERT_TRUE(c4_res.ok()) << c4_res.status().message();

    const int ok_count = (c1_res.ok() ? 1 : 0) + (c2_res.ok() ? 1 : 0);
    EXPECT_EQ(ok_count, 1) << "Expected exactly 1 write-skew winner in round "
                           << r;
    if (!c1_res.ok()) {
      EXPECT_EQ(c1_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    }
    if (!c2_res.ok()) {
      EXPECT_EQ(c2_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    }
    EXPECT_EQ(s1->TransactionStatusChar(), 'I');
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');
    EXPECT_EQ(
        QueryInt8Scalar(obs.get(),
                        "SELECT COUNT(*) FROM doctors WHERE on_call = true"),
        1);
  }

  EXPECT_EQ(QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM disjoint_work"),
            kSkewRounds * 2);

  // Part 2: Same-batch 3-transaction dependency cycle (`T1 --rw--> T2 --rw-->
  // T3 --rw--> T1`): every transaction writes a disjoint row (zero LockManager
  // blocking) and enters COMMIT on a 3-way barrier. Regardless of batch order,
  // strictly 2 commit and 1 aborts with `40001`.
  for (int r = 0; r < 2; ++r) {
    auto t1 = db->CreateSession();
    auto t2 = db->CreateSession();
    auto t3 = db->CreateSession();

    std::barrier read_barrier(3);
    std::barrier commit_barrier(3);

    Result<std::vector<QueryResult>> r1 =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    Result<std::vector<QueryResult>> r2 =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    Result<std::vector<QueryResult>> r3 =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");

    const int next_base = (r + 1) * 100;
    auto run_tri = [&](Session* s, int read_id, int write_id, int write_val,
                       Result<std::vector<QueryResult>>& out) {
      EXPECT_TRUE(s->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
      (void)QueryInt4Scalar(
          s, "SELECT val FROM tri WHERE id = " + std::to_string(read_id));
      read_barrier.arrive_and_wait();
      EXPECT_TRUE(
          s->Execute("UPDATE tri SET val = " + std::to_string(write_val) +
                     " WHERE id = " + std::to_string(write_id))
              .ok());
      commit_barrier.arrive_and_wait();
      out = s->Execute("COMMIT");
    };

    std::thread th1([&]() { run_tri(t1.get(), 1, 3, next_base + 3, r1); });
    std::thread th2([&]() { run_tri(t2.get(), 2, 1, next_base + 1, r2); });
    std::thread th3([&]() { run_tri(t3.get(), 3, 2, next_base + 2, r3); });

    th1.join();
    th2.join();
    th3.join();

    const int winners =
        (r1.ok() ? 1 : 0) + (r2.ok() ? 1 : 0) + (r3.ok() ? 1 : 0);
    EXPECT_EQ(winners, 2);
    for (const auto& res : {r1, r2, r3}) {
      if (!res.ok()) {
        EXPECT_EQ(res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
      }
    }
  }

  // Part 3: Fekete Read-Only Anomaly schedules under active Group Commit.
  // Schedule A: Deterministic order (`T_ro` commits first -> `T2` fails `40001`).
  {
    MustExecOne(obs.get(), "UPDATE acct SET bal = 100");
    auto s2 = db->CreateSession();
    auto s3 = db->CreateSession();
    auto s_ro = db->CreateSession();

    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s3.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    MustExecOne(s3.get(), "UPDATE acct SET bal = 200 WHERE id = 2");
    MustExecOne(s3.get(), "COMMIT");

    MustExecOne(s_ro.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY");
    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 1"),
              100);
    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 2"),
              200);
    MustExecOne(s_ro.get(), "COMMIT");

    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT bal FROM acct WHERE id = 2"),
              100);
    MustExecOne(s2.get(), "UPDATE acct SET bal = 150 WHERE id = 1");

    auto c2 = s2->Execute("COMMIT");
    EXPECT_FALSE(c2.ok());
    EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT bal FROM acct WHERE id = 1"),
              100);
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT bal FROM acct WHERE id = 2"),
              200);
  }

  // Schedule B: Concurrent Fekete where `T_ro` (`OnReadOnlyCommit`) and `T2`
  // (`ExecuteDmlGroupBatch` with 5ms delay + fsync) race across a barrier
  // right before `COMMIT`. Whether `T_ro` runs before, during `T2`'s
  // `WriteBatch` window (`committing == true`), or after `T2` finalizes,
  // strictly one commits and the other fails with `40001`.
  for (int trial = 0; trial < 3; ++trial) {
    MustExecOne(obs.get(), "UPDATE acct SET bal = 100");
    auto s2 = db->CreateSession();
    auto s3 = db->CreateSession();
    auto s_ro = db->CreateSession();

    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s3.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    MustExecOne(s3.get(), "UPDATE acct SET bal = 200 WHERE id = 2");
    MustExecOne(s3.get(), "COMMIT");

    MustExecOne(s_ro.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY");
    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 1"),
              100);
    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 2"),
              200);

    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT bal FROM acct WHERE id = 2"),
              100);
    MustExecOne(s2.get(), "UPDATE acct SET bal = 150 WHERE id = 1");

    std::barrier commit_barrier(2);
    Result<std::vector<QueryResult>> ro_commit_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    Result<std::vector<QueryResult>> t2_commit_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");

    std::thread th_ro([&]() {
      commit_barrier.arrive_and_wait();
      ro_commit_res = s_ro->Execute("COMMIT");
    });
    std::thread th_t2([&]() {
      commit_barrier.arrive_and_wait();
      t2_commit_res = s2->Execute("COMMIT");
    });

    th_ro.join();
    th_t2.join();

    const int fekete_winners =
        (ro_commit_res.ok() ? 1 : 0) + (t2_commit_res.ok() ? 1 : 0);
    EXPECT_EQ(fekete_winners, 1)
        << "Fekete read-only anomaly occurred on trial " << trial;
    if (!ro_commit_res.ok()) {
      EXPECT_EQ(ro_commit_res.status().sql_state(),
                SqlState::SERIALIZATION_FAILURE);
    }
    if (!t2_commit_res.ok()) {
      EXPECT_EQ(t2_commit_res.status().sql_state(),
                SqlState::SERIALIZATION_FAILURE);
    }
    EXPECT_EQ(s_ro->TransactionStatusChar(), 'I');
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');
  }

  const CommitPipelineStats stats = db->txn_manager()->GetCommitPipelineStats();
  EXPECT_GT(stats.coalesced_batches, 0u);
  EXPECT_EQ(stats.failed_batches, 0u);
  EXPECT_EQ(db->txn_manager()->ssi_manager()->TrackedTxnCount(), 0u);
  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}

// =============================================================================
// 3. READ COMMITTED & REPEATABLE READ Hot-Row Contention & Uniqueness Stress
// =============================================================================

TEST(GroupCommitIntegrationTest,
     ConcurrentReadCommittedAndRepeatableReadContentionUnderGroupCommit) {
  ScopedTempDir tmp("rocksql_gc_int_rc_rr_contention");

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.group_commit_delay_us = 2000;
  cfg.group_commit_max_batch_size = 32;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto admin = db->CreateSession();
  MustExecOne(admin.get(),
              "CREATE TABLE accounts (id INT PRIMARY KEY, bal INT NOT NULL)");
  MustExecOne(admin.get(),
              "INSERT INTO accounts VALUES (1, 1000), (2, 1000), "
              "(3, 1000), (4, 1000)");
  MustExecOne(
      admin.get(),
      "CREATE TABLE hot_counter (id INT PRIMARY KEY, hits INT NOT NULL)");
  MustExecOne(admin.get(), "INSERT INTO hot_counter VALUES (1, 0)");

  MustExecOne(admin.get(),
              "CREATE TABLE unique_claims ("
              "id INT PRIMARY KEY, slot INT NOT NULL, worker INT NOT NULL)");
  MustExecOne(
      admin.get(),
      "CREATE UNIQUE INDEX idx_unique_claims_slot ON unique_claims (slot)");
  MustExecOne(admin.get(),
              "CREATE TABLE pk_claims ("
              "id INT PRIMARY KEY, worker INT NOT NULL)");

  // Part A: Hot-row concurrent `UPDATE` transfers across 4 `READ COMMITTED`
  // and 4 `REPEATABLE READ` sessions. Canonical account-ID ordering (`lo < hi`)
  // eliminates AB-BA deadlocks while maximizing hot-row lock & MVCC conflict
  // contention; `READ COMMITTED` workers also increment `hot_counter(id=1)` to
  // verify zero lost updates under EPQ + Group Commit.
  {
    constexpr int kWorkers = 8;
    constexpr int kTransfersPerWorker = 10;
    std::barrier rr_overlap_barrier(4);
    std::atomic<int> rc_committed{0};
    std::atomic<int> rr_committed{0};
    std::atomic<int> rr_serialization_aborts{0};
    std::mutex err_mu;
    std::vector<std::string> errors;

    auto record_error = [&](const std::string& msg) {
      std::lock_guard<std::mutex> lk(err_mu);
      errors.push_back(msg);
    };

    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
      threads.emplace_back([&, w]() {
        auto sess = db->CreateSession();
        const bool is_rc = (w < 4);
        const std::string begin_sql =
            is_rc ? "BEGIN ISOLATION LEVEL READ COMMITTED"
                  : "BEGIN ISOLATION LEVEL REPEATABLE READ";

        int done = 0;
        bool first_rr_attempt = !is_rc;
        while (done < kTransfersPerWorker) {
          const int src = (w + done) % 4 + 1;
          const int dst = (w + done + 1) % 4 + 1;
          const int lo = std::min(src, dst);
          const int hi = std::max(src, dst);
          const int delta_lo = (lo == src) ? -10 : 10;
          const int delta_hi = -delta_lo;

          auto begin_res = sess->Execute(begin_sql);
          // Align all 4 REPEATABLE READ sessions right after BEGIN on their
          // initial attempt so their snapshots are guaranteed to overlap on
          // overlapping account pairs, deterministically exercising 40001.
          if (first_rr_attempt) {
            first_rr_attempt = false;
            rr_overlap_barrier.arrive_and_wait();
          }
          if (!begin_res.ok()) {
            record_error("BEGIN failed: " + begin_res.status().message());
            return;
          }

          auto handle_stmt_err = [&](const Status& st) -> bool {
            if (st.sql_state() == SqlState::SERIALIZATION_FAILURE && !is_rc) {
              rr_serialization_aborts.fetch_add(1, std::memory_order_relaxed);
              EXPECT_EQ(sess->TransactionStatusChar(), 'E');
              EXPECT_TRUE(sess->Execute("ROLLBACK").ok());
              return true;
            }
            record_error("Unexpected statement error (" +
                         std::string(SqlStateCode(st.sql_state())) +
                         "): " + st.message());
            (void)sess->Execute("ROLLBACK");
            return false;
          };

          const std::string upd_lo = "UPDATE accounts SET bal = bal + (" +
                                     std::to_string(delta_lo) +
                                     ") WHERE id = " + std::to_string(lo);
          if (auto r1 = sess->Execute(upd_lo); !r1.ok()) {
            if (handle_stmt_err(r1.status())) {
              continue;
            }
            return;
          }

          const std::string upd_hi = "UPDATE accounts SET bal = bal + (" +
                                     std::to_string(delta_hi) +
                                     ") WHERE id = " + std::to_string(hi);
          if (auto r2 = sess->Execute(upd_hi); !r2.ok()) {
            if (handle_stmt_err(r2.status())) {
              continue;
            }
            return;
          }

          if (is_rc) {
            if (auto r_hot = sess->Execute(
                    "UPDATE hot_counter SET hits = hits + 1 WHERE id = 1");
                !r_hot.ok()) {
              (void)handle_stmt_err(r_hot.status());
              return;
            }
          }

          auto com = sess->Execute("COMMIT");
          if (!com.ok()) {
            if (com.status().sql_state() == SqlState::SERIALIZATION_FAILURE &&
                !is_rc) {
              rr_serialization_aborts.fetch_add(1, std::memory_order_relaxed);
              EXPECT_EQ(sess->TransactionStatusChar(), 'I');
              continue;
            }
            record_error("Unexpected COMMIT error (" +
                         std::string(SqlStateCode(com.status().sql_state())) +
                         "): " + com.status().message());
            return;
          }

          ++done;
          if (is_rc) {
            rc_committed.fetch_add(1, std::memory_order_relaxed);
          } else {
            rr_committed.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }

    for (std::thread& t : threads) {
      t.join();
    }

    ASSERT_TRUE(errors.empty()) << errors[0];
    EXPECT_EQ(rc_committed.load(), 4 * kTransfersPerWorker);
    EXPECT_EQ(rr_committed.load(), 4 * kTransfersPerWorker);
    EXPECT_GT(rr_serialization_aborts.load(), 0);
    EXPECT_EQ(QueryInt8Scalar(admin.get(), "SELECT SUM(bal) FROM accounts"),
              4000);
    EXPECT_EQ(QueryInt4Scalar(admin.get(),
                              "SELECT hits FROM hot_counter WHERE id = 1"),
              4 * kTransfersPerWorker);
  }

  // Part B: Barrier-aligned `INSERT` uniqueness race (`23505`) across 8 mixed
  // `READ COMMITTED` / `REPEATABLE READ` sessions. All 8 sessions pass
  // statement-time checks before anyone commits `slot`, align right before
  // `COMMIT`, and collide inside Group Commit's `in_batch_writes` overlay on
  // both PK (`pk_claims`) and unique secondary index (`idx_unique_claims_slot`).
  {
    constexpr int kWorkers = 8;
    constexpr int kSlots = 12;

    std::barrier pre_insert_barrier(kWorkers);
    std::barrier pre_commit_barrier(kWorkers);
    std::mutex res_mu;
    std::vector<int> slot_winners(kSlots + 1, 0);
    std::vector<int> slot_unique_violations(kSlots + 1, 0);
    std::vector<std::string> errors;

    std::vector<std::thread> racers;
    racers.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
      racers.emplace_back([&, w]() {
        auto sess = db->CreateSession();
        const std::string begin_sql =
            (w % 2 == 0) ? "BEGIN ISOLATION LEVEL READ COMMITTED"
                         : "BEGIN ISOLATION LEVEL REPEATABLE READ";

        for (int slot = 1; slot <= kSlots; ++slot) {
          bool ready_to_commit = true;

          if (auto r = sess->Execute(begin_sql); !r.ok()) {
            ready_to_commit = false;
            std::lock_guard<std::mutex> lk(res_mu);
            errors.push_back("BEGIN failed: " + r.status().message());
          }

          pre_insert_barrier.arrive_and_wait();

          if (ready_to_commit) {
            const int uid = w * 100 + slot;
            const std::string ins_uniq =
                "INSERT INTO unique_claims VALUES (" + std::to_string(uid) +
                ", " + std::to_string(slot) + ", " + std::to_string(w) + ")";
            const std::string ins_pk = "INSERT INTO pk_claims VALUES (" +
                                       std::to_string(slot) + ", " +
                                       std::to_string(w) + ")";
            auto r1 = sess->Execute(ins_uniq);
            if (!r1.ok()) {
              ready_to_commit = false;
              if (r1.status().sql_state() == SqlState::UNIQUE_VIOLATION) {
                std::lock_guard<std::mutex> lk(res_mu);
                ++slot_unique_violations[slot];
              } else {
                std::lock_guard<std::mutex> lk(res_mu);
                errors.push_back("Unexpected unique_claims INSERT error: " +
                                 r1.status().message());
              }
              (void)sess->Execute("ROLLBACK");
            } else {
              auto r2 = sess->Execute(ins_pk);
              if (!r2.ok()) {
                ready_to_commit = false;
                if (r2.status().sql_state() == SqlState::UNIQUE_VIOLATION) {
                  std::lock_guard<std::mutex> lk(res_mu);
                  ++slot_unique_violations[slot];
                } else {
                  std::lock_guard<std::mutex> lk(res_mu);
                  errors.push_back("Unexpected pk_claims INSERT error: " +
                                   r2.status().message());
                }
                (void)sess->Execute("ROLLBACK");
              }
            }
          }

          pre_commit_barrier.arrive_and_wait();

          if (ready_to_commit) {
            auto com = sess->Execute("COMMIT");
            if (com.ok()) {
              std::lock_guard<std::mutex> lk(res_mu);
              ++slot_winners[slot];
            } else if (com.status().sql_state() == SqlState::UNIQUE_VIOLATION) {
              std::lock_guard<std::mutex> lk(res_mu);
              ++slot_unique_violations[slot];
            } else {
              std::lock_guard<std::mutex> lk(res_mu);
              errors.push_back("Unexpected COMMIT error: " +
                               com.status().message());
            }
            EXPECT_EQ(sess->TransactionStatusChar(), 'I');
          }
        }
      });
    }

    for (std::thread& t : racers) {
      t.join();
    }

    ASSERT_TRUE(errors.empty()) << errors[0];
    for (int slot = 1; slot <= kSlots; ++slot) {
      EXPECT_EQ(slot_winners[slot], 1) << "slot=" << slot;
      EXPECT_EQ(slot_unique_violations[slot], kWorkers - 1) << "slot=" << slot;
    }

    EXPECT_EQ(
        QueryInt8Scalar(admin.get(), "SELECT COUNT(*) FROM unique_claims"),
        kSlots);
    EXPECT_EQ(QueryInt8Scalar(admin.get(), "SELECT COUNT(*) FROM pk_claims"),
              kSlots);
  }

  const CommitPipelineStats stats = db->txn_manager()->GetCommitPipelineStats();
  EXPECT_GT(stats.coalesced_batches, 0u);
  EXPECT_LT(stats.total_batches, stats.committed_txns);
  EXPECT_EQ(stats.failed_batches, 0u);
  EXPECT_EQ(
      QueryInt8Scalar(admin.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}

// =============================================================================
// 4. Mixed DML, Transactional DDL & Non-Transactional CREATE INDEX Barriers
// =============================================================================

TEST(GroupCommitIntegrationTest,
     MixedDmlTransactionalDdlAndCreateIndexBarriers) {
  ScopedTempDir tmp("rocksql_gc_int_mixed_barriers");

  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.group_commit_delay_us = 2000;
  cfg.group_commit_max_batch_size = 32;

  constexpr int kDmlWorkers = 4;
  constexpr int kDmlTxnsPerWorker = 20;
  constexpr int kSeedRows = 20;
  constexpr int kDdlCycles = 4;
  constexpr int kIndexCycles = 4;

  uint64_t ts_before_close = 0;
  int64_t expected_sum_val = 0;
  for (int id = 1; id <= kSeedRows; ++id) {
    expected_sum_val += static_cast<int64_t>(id) * 10;
  }
  for (int w = 0; w < kDmlWorkers; ++w) {
    for (int step = 0; step < kDmlTxnsPerWorker; ++step) {
      const int id = 100 + w * kDmlTxnsPerWorker + step + 1;
      expected_sum_val += static_cast<int64_t>(id) * 10;
    }
  }

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto admin = db->CreateSession();
    MustExecOne(admin.get(),
                "CREATE TABLE dml_items ("
                "id INT PRIMARY KEY, "
                "val INT NOT NULL, "
                "k0 INT NOT NULL, "
                "k1 INT NOT NULL, "
                "k2 INT NOT NULL, "
                "k3 INT NOT NULL)");

    for (int id = 1; id <= kSeedRows; ++id) {
      const int val = id * 10;
      const int base = id * 100;
      const std::string sql =
          "INSERT INTO dml_items VALUES (" + std::to_string(id) + ", " +
          std::to_string(val) + ", " + std::to_string(base) + ", " +
          std::to_string(base + 1) + ", " + std::to_string(base + 2) + ", " +
          std::to_string(base + 3) + ")";
      MustExecOne(admin.get(), sql);
    }

    // Launch 4 DML writers, 1 transactional DDL runner (`BEGIN; CREATE/DROP
    // TABLE ...; COMMIT;` -> solo `ExecuteBarrierDdlCommit`), and 1
    // non-transactional `CREATE INDEX` runner (`Catalog::CreateIndex` -> solo
    // `CommitExternalBatch`) concurrently. Because only `s_ddl` performs
    // shared->exclusive upgrades while `s_idx` uses direct exclusive
    // acquisition and touches no row locks, the lock graph stays strictly
    // acyclic with zero deadlocks.
    std::barrier start_barrier(kDmlWorkers + 2);
    std::mutex err_mu;
    std::vector<std::string> errors;

    auto record_error = [&](const std::string& msg) {
      std::lock_guard<std::mutex> lk(err_mu);
      errors.push_back(msg);
    };

    std::vector<std::thread> threads;
    threads.reserve(kDmlWorkers + 2);

    for (int w = 0; w < kDmlWorkers; ++w) {
      threads.emplace_back([&, w]() {
        auto sess = db->CreateSession();
        start_barrier.arrive_and_wait();

        for (int step = 0; step < kDmlTxnsPerWorker; ++step) {
          const int id = 100 + w * kDmlTxnsPerWorker + step + 1;
          const int final_val = id * 10;
          const int base = id * 100;

          // Use `READ COMMITTED` so concurrent `CREATE INDEX` on `dml_items`
          // between `BEGIN` and `INSERT` refreshes the statement catalog
          // snapshot cleanly instead of tripping `REPEATABLE READ` schema
          // write-compatibility fencing (`40001`).
          if (auto r = sess->Execute("BEGIN ISOLATION LEVEL READ COMMITTED");
              !r.ok()) {
            record_error("DML BEGIN failed: " + r.status().message());
            return;
          }

          const std::string ins_sql =
              "INSERT INTO dml_items VALUES (" + std::to_string(id) + ", " +
              std::to_string(id * 5) + ", " + std::to_string(base) + ", " +
              std::to_string(base + 1) + ", " + std::to_string(base + 2) +
              ", " + std::to_string(base + 3) + ")";
          if (auto r = sess->Execute(ins_sql); !r.ok()) {
            record_error("DML INSERT failed: " + r.status().message());
            (void)sess->Execute("ROLLBACK");
            return;
          }

          const std::string upd_sql =
              "UPDATE dml_items SET val = " + std::to_string(final_val) +
              " WHERE id = " + std::to_string(id);
          if (auto r = sess->Execute(upd_sql); !r.ok()) {
            record_error("DML UPDATE failed: " + r.status().message());
            (void)sess->Execute("ROLLBACK");
            return;
          }

          if (auto r = sess->Execute("COMMIT"); !r.ok()) {
            record_error("DML COMMIT failed: " + r.status().message());
            return;
          }
        }
      });
    }

    // Transactional DDL worker creating surviving tables (`ddl_live_*`) and
    // creating + dropping ephemeral tables (`ddl_drop_*`) across explicit txns.
    threads.emplace_back([&]() {
      auto s_ddl = db->CreateSession();
      start_barrier.arrive_and_wait();

      for (int r = 0; r < kDdlCycles; ++r) {
        const std::string live_tbl = "ddl_live_" + std::to_string(r);
        const std::string drop_tbl = "ddl_drop_" + std::to_string(r);

        if (auto res = s_ddl->Execute("BEGIN; "
                                      "CREATE TABLE " +
                                      live_tbl +
                                      " (id INT PRIMARY KEY, v INT NOT NULL); "
                                      "INSERT INTO " +
                                      live_tbl + " VALUES (1, " +
                                      std::to_string(100 + r) + "), (2, " +
                                      std::to_string(200 + r) +
                                      "); "
                                      "COMMIT;");
            !res.ok()) {
          record_error("Transactional DDL live failed: " +
                       res.status().message());
          (void)s_ddl->Execute("ROLLBACK");
          return;
        }

        if (auto res =
                s_ddl->Execute("BEGIN; "
                               "CREATE TABLE " +
                               drop_tbl +
                               " (id INT PRIMARY KEY, v INT NOT NULL); "
                               "INSERT INTO " +
                               drop_tbl + " VALUES (1, " + std::to_string(r) +
                               "); "
                               "COMMIT;");
            !res.ok()) {
          record_error("Transactional DDL ephemeral create failed: " +
                       res.status().message());
          (void)s_ddl->Execute("ROLLBACK");
          return;
        }

        if (auto res =
                s_ddl->Execute("BEGIN; DROP TABLE " + drop_tbl + "; COMMIT;");
            !res.ok()) {
          record_error("Transactional DDL drop failed: " +
                       res.status().message());
          (void)s_ddl->Execute("ROLLBACK");
          return;
        }
      }
    });

    // Non-transactional `CREATE INDEX` worker invoking `CommitExternalBatch`.
    threads.emplace_back([&]() {
      auto s_idx = db->CreateSession();
      start_barrier.arrive_and_wait();

      for (int r = 0; r < kIndexCycles; ++r) {
        const std::string col = "k" + std::to_string(r);
        const std::string idx_name = "idx_dml_k" + std::to_string(r);
        if (auto res = s_idx->Execute("CREATE INDEX " + idx_name +
                                      " ON dml_items (" + col + ")");
            !res.ok()) {
          record_error("CREATE INDEX failed: " + res.status().message());
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
      }
    });

    for (std::thread& t : threads) {
      t.join();
    }

    ASSERT_TRUE(errors.empty()) << errors[0];

    const CommitPipelineStats stats =
        db->txn_manager()->GetCommitPipelineStats();
    const uint64_t expected_barriers =
        static_cast<uint64_t>(kDdlCycles * 3 + kIndexCycles);
    EXPECT_GE(stats.barrier_batches, expected_barriers);
    EXPECT_GT(stats.coalesced_batches, 0u);
    EXPECT_LT(stats.total_batches, stats.committed_txns);
    EXPECT_EQ(stats.failed_batches, 0u);

    ts_before_close = db->txn_manager()->CurrentTimestamp();

    // Verify full DML row count, exact sum, and IndexScan consistency for every
    // concurrently built secondary index (`idx_dml_k0..3`).
    EXPECT_EQ(QueryInt8Scalar(admin.get(), "SELECT COUNT(*) FROM dml_items"),
              kSeedRows + kDmlWorkers * kDmlTxnsPerWorker);
    EXPECT_EQ(QueryInt8Scalar(admin.get(), "SELECT SUM(val) FROM dml_items"),
              expected_sum_val);

    for (int r = 0; r < kIndexCycles; ++r) {
      const int probe_id = 100 + r * kDmlTxnsPerWorker + 1;
      const int probe_key = probe_id * 100 + r;
      const std::string sel_sql = "SELECT id FROM dml_items WHERE k" +
                                  std::to_string(r) + " = " +
                                  std::to_string(probe_key);
      const std::string plan = ExplainText(admin.get(), sel_sql);
      EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
      EXPECT_NE(plan.find("idx_dml_k" + std::to_string(r)), std::string::npos)
          << plan;
      EXPECT_EQ(QueryInt4Scalar(admin.get(), sel_sql), probe_id);
    }

    // Verify surviving transactional DDL tables and dropped-table invisibility.
    for (int r = 0; r < kDdlCycles; ++r) {
      const std::string live_tbl = "ddl_live_" + std::to_string(r);
      const std::string drop_tbl = "ddl_drop_" + std::to_string(r);

      QueryResult qr = MustExecOne(
          admin.get(), "SELECT id, v FROM " + live_tbl + " ORDER BY id");
      ASSERT_EQ(qr.rows.size(), 2u);
      EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
      EXPECT_EQ(qr.rows[0][1].GetInt4(), 100 + r);
      EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
      EXPECT_EQ(qr.rows[1][1].GetInt4(), 200 + r);

      auto missing = admin->Execute("SELECT * FROM " + drop_tbl);
      EXPECT_FALSE(missing.ok());
      EXPECT_EQ(missing.status().sql_state(), SqlState::UNDEFINED_TABLE);
    }

    EXPECT_EQ(QueryInt8Scalar(admin.get(),
                              "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
              0);
  }

  // Reopen the database and confirm all DML, indexes, and transactional DDL
  // catalog entries survived consistently.
  {
    auto reopened_res = Database::Open(cfg);
    ASSERT_TRUE(reopened_res.ok()) << reopened_res.status().message();
    auto reopened = std::move(reopened_res).value();

    EXPECT_EQ(reopened->txn_manager()->CurrentTimestamp(), ts_before_close);

    auto check = reopened->CreateSession();
    EXPECT_EQ(QueryInt8Scalar(check.get(), "SELECT COUNT(*) FROM dml_items"),
              kSeedRows + kDmlWorkers * kDmlTxnsPerWorker);
    EXPECT_EQ(QueryInt8Scalar(check.get(), "SELECT SUM(val) FROM dml_items"),
              expected_sum_val);

    for (int r = 0; r < kIndexCycles; ++r) {
      const int probe_id = 100 + r * kDmlTxnsPerWorker + 1;
      const int probe_key = probe_id * 100 + r;
      const std::string sel_sql = "SELECT id FROM dml_items WHERE k" +
                                  std::to_string(r) + " = " +
                                  std::to_string(probe_key);
      const std::string plan = ExplainText(check.get(), sel_sql);
      EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
      EXPECT_EQ(QueryInt4Scalar(check.get(), sel_sql), probe_id);
    }

    for (int r = 0; r < kDdlCycles; ++r) {
      const std::string live_tbl = "ddl_live_" + std::to_string(r);
      const std::string drop_tbl = "ddl_drop_" + std::to_string(r);
      EXPECT_EQ(QueryInt8Scalar(check.get(), "SELECT SUM(v) FROM " + live_tbl),
                300 + 2 * r);
      EXPECT_EQ(
          check->Execute("SELECT * FROM " + drop_tbl).status().sql_state(),
          SqlState::UNDEFINED_TABLE);
    }
  }
}
