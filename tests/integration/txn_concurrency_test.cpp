// =============================================================================
// tests/integration/txn_concurrency_test.cpp — Explicit Txns, GC & Concurrency
// =============================================================================
//
// Pins transaction & concurrency invariants:
//   - MVCC GC (`VACUUM`) respects pinned snapshot `read_ts`
//     across explicit `BEGIN` ... `ROLLBACK` and reclaims old versions/tombstones
//     once no active snapshot needs them.
//   - Concurrent `REPEATABLE READ` write-write conflicts
//     (`40001`), concurrent duplicate `INSERT` (`23505`) on PK & unique index,
//     `READ COMMITTED` statement snapshot refresh, disconnect/destruction
//     rollback unblocking DDL, multi-threaded concurrent transactions, and
//     restart durability of committed explicit txns & secondary indexes.
//   - PG failed-transaction state (`25P02`, `'E'`), `COMMIT` on
//     failed txn returning `"ROLLBACK"` and resetting to `'I'`, syntax/parse
//     errors inside `BEGIN`, nested `BEGIN` (`25001`), and DDL/VACUUM inside
//     `BEGIN` returning `0A000` without deadlocking `schema_lock_`.
// =============================================================================

#include <gtest/gtest.h>
#include <rocksdb/table_properties.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"

#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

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

// Polls lock-free `pg_catalog.pg_locks` until `pid` is visibly queued as a
// blocked lock waiter (`granted = false`), avoiding racy fixed-duration sleeps.
bool WaitForBlockedLockWaiter(
    Session* obs, uint64_t pid,
    std::chrono::milliseconds timeout = std::chrono::milliseconds(3000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  const std::string sql =
      "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
      std::to_string(pid) + " AND NOT granted";
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = obs->Execute(sql);
    if (res.ok() && !res.value().empty() && !res.value()[0].rows.empty() &&
        res.value()[0].rows[0][0].GetInt8() > 0) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return false;
}

}  // namespace

TEST(TxnConcurrencyTest,
     SnapshotIsolationReadCommittedConflictsAndFailedTxnState) {
  ScopedTempDir tmp("rocksql_m2_conc_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  EXPECT_EQ(s1->TransactionStatusChar(), 'I');
  EXPECT_EQ(s2->TransactionStatusChar(), 'I');

  ASSERT_TRUE(s1->Execute("CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT "
                          "NULL, tag TEXT)")
                  .ok());
  ASSERT_TRUE(
      s1->Execute("CREATE UNIQUE INDEX idx_acct_tag ON acct (tag)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES (1, 100, 't1')").ok());

  // 1. Pessimistic Row Locking + Snapshot Isolation: s1 & s2 both BEGIN;
  //    s1 updates id=1 (acquiring EXCLUSIVE row lock), s2's concurrent thread
  //    blocks on id=1 until s1 commits, then immediately fails with 40001 at
  //    UPDATE and rolls back cleanly to IDLE ('I').
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'T');
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  EXPECT_EQ(s2->TransactionStatusChar(), 'T');

  ASSERT_TRUE(s1->Execute("UPDATE acct SET bal = 150 WHERE id = 1").ok());

  std::atomic<bool> s2_upd_done{false};
  Result<std::vector<QueryResult>> s2_upd_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not started");
  std::thread s2_thread([&]() {
    s2_upd_res = s2->Execute("UPDATE acct SET bal = 200 WHERE id = 1");
    s2_upd_done.store(true, std::memory_order_release);
  });

  auto obs = db->CreateSession();
  ASSERT_TRUE(WaitForBlockedLockWaiter(obs.get(), s2->conn_id()));
  EXPECT_FALSE(s2_upd_done.load(std::memory_order_acquire));

  auto c1 = s1->Execute("COMMIT");
  ASSERT_TRUE(c1.ok()) << c1.status().message();
  EXPECT_EQ(c1.value()[0].command_tag, "COMMIT");
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  s2_thread.join();
  EXPECT_TRUE(s2_upd_done.load(std::memory_order_acquire));
  EXPECT_FALSE(s2_upd_res.ok());
  EXPECT_EQ(s2_upd_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  EXPECT_EQ(s2->TransactionStatusChar(), 'E');
  ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
  EXPECT_EQ(s2->TransactionStatusChar(), 'I');

  // 2. Concurrent duplicate INSERT returns 23505 on both PK and UNIQUE index.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES (2, 10, 't2')").ok());
  ASSERT_TRUE(s2->Execute("INSERT INTO acct VALUES (2, 20, 't2_other')").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  auto dup_pk = s2->Execute("COMMIT");
  EXPECT_FALSE(dup_pk.ok());
  EXPECT_EQ(dup_pk.status().sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(s2->TransactionStatusChar(), 'I');

  // Unique secondary index concurrent duplicate INSERT -> 23505.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO acct VALUES (3, 30, 'shared_tag')").ok());
  ASSERT_TRUE(
      s2->Execute("INSERT INTO acct VALUES (4, 40, 'shared_tag')").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  auto dup_idx = s2->Execute("COMMIT");
  EXPECT_FALSE(dup_idx.ok());
  EXPECT_EQ(dup_idx.status().sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(s2->TransactionStatusChar(), 'I');

  // 3. READ COMMITTED refreshes snapshot between statements.
  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  EXPECT_EQ(s2->TransactionStatusChar(), 'T');
  EXPECT_EQ(s2->Execute("SELECT bal FROM acct WHERE id = 1")
                .value()[0]
                .rows[0][0]
                .GetInt4(),
            150);
  ASSERT_TRUE(s1->Execute("UPDATE acct SET bal = 175 WHERE id = 1").ok());
  EXPECT_EQ(s2->Execute("SELECT bal FROM acct WHERE id = 1")
                .value()[0]
                .rows[0][0]
                .GetInt4(),
            175);
  ASSERT_TRUE(s2->Execute("COMMIT").ok());
  EXPECT_EQ(s2->TransactionStatusChar(), 'I');

  // 4. Failed statement inside BEGIN -> 25P02 & 'E' until ROLLBACK/COMMIT;
  //    VACUUM/ANALYZE inside BEGIN -> 0A000 without deadlocking schema_lock_.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  auto ddl_err = s1->Execute("VACUUM");
  EXPECT_EQ(ddl_err.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(s1->TransactionStatusChar(), 'E');

  auto ignored = s1->Execute("SELECT 1");
  EXPECT_EQ(ignored.status().sql_state(), SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(s1->TransactionStatusChar(), 'E');

  auto ignored_unsup = s1->Execute("SELECT 1 IN (SELECT 1)");
  EXPECT_EQ(ignored_unsup.status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(s1->TransactionStatusChar(), 'E');

  auto ignored_range = s1->Execute("SELECT 1e500");
  EXPECT_EQ(ignored_range.status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(s1->TransactionStatusChar(), 'E');

  auto rb = s1->Execute("ROLLBACK");
  ASSERT_TRUE(rb.ok());
  EXPECT_EQ(rb.value()[0].command_tag, "ROLLBACK");
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  // Parse-time numeric overflow (`22003`) inside BEGIN also transitions to 'E'.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  auto parse_range_err = s1->Execute("SELECT 1e500");
  EXPECT_FALSE(parse_range_err.ok());
  EXPECT_EQ(parse_range_err.status().sql_state(),
            SqlState::NUMERIC_OUT_OF_RANGE);
  EXPECT_EQ(s1->TransactionStatusChar(), 'E');
  ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  // Syntax error inside BEGIN transitions to 'E'; COMMIT on failed txn returns
  // "ROLLBACK", resets to 'I', and discards earlier buffered writes.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO acct VALUES (77, 777, 't77')").ok());
  auto syn_err = s1->Execute("SELECT FROM WHERE");
  EXPECT_FALSE(syn_err.ok());
  EXPECT_EQ(syn_err.status().sql_state(), SqlState::SYNTAX_ERROR);
  EXPECT_EQ(s1->TransactionStatusChar(), 'E');

  auto commit_on_failed = s1->Execute("COMMIT");
  ASSERT_TRUE(commit_on_failed.ok());
  EXPECT_EQ(commit_on_failed.value()[0].command_tag, "ROLLBACK");
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');
  EXPECT_TRUE(
      s1->Execute("SELECT id FROM acct WHERE id = 77").value()[0].rows.empty());

  // Nested BEGIN inside IN_TXN -> 25001 and 'E'.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  auto nested_begin = s1->Execute("BEGIN");
  EXPECT_FALSE(nested_begin.ok());
  EXPECT_EQ(nested_begin.status().sql_state(),
            SqlState::ACTIVE_SQL_TRANSACTION);
  EXPECT_EQ(s1->TransactionStatusChar(), 'E');
  ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  // EXPLAIN works inside explicit transaction without deadlocking txn_schema_lock_.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  auto exp_res = s1->Execute("EXPLAIN SELECT id FROM acct WHERE tag = 't1'");
  ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
  ASSERT_EQ(exp_res.value()[0].command_tag, "EXPLAIN");
  ASSERT_EQ(exp_res.value()[0].columns.size(), 1u);
  EXPECT_EQ(exp_res.value()[0].columns[0].name, "QUERY PLAN");
  EXPECT_EQ(exp_res.value()[0].columns[0].type, LogicalType{TypeId::TEXT});
  ASSERT_FALSE(exp_res.value()[0].rows.empty());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  // COMMIT / ROLLBACK while IDLE are warning-free no-ops matching PostgreSQL.
  auto idle_commit = s1->Execute("COMMIT");
  ASSERT_TRUE(idle_commit.ok());
  EXPECT_EQ(idle_commit.value()[0].command_tag, "COMMIT");
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  auto idle_rb = s1->Execute("ROLLBACK");
  ASSERT_TRUE(idle_rb.ok());
  EXPECT_EQ(idle_rb.value()[0].command_tag, "ROLLBACK");
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  // 5. Disconnect/destruction mid-transaction rolls back cleanly and unblocks DDL.
  {
    auto s3 = db->CreateSession();
    ASSERT_TRUE(s3->Execute("BEGIN").ok());
    ASSERT_TRUE(s3->Execute("INSERT INTO acct VALUES (99, 999, 't99')").ok());
  }  // s3 destroyed without COMMIT
  EXPECT_TRUE(
      s1->Execute("SELECT id FROM acct WHERE id = 99").value()[0].rows.empty());
  ASSERT_TRUE(s1->Execute("VACUUM").ok());
  ASSERT_TRUE(s1->Execute("DROP INDEX idx_acct_tag").ok());
  ASSERT_TRUE(s1->Execute("DROP TABLE acct").ok());
}

TEST(TxnConcurrencyTest, GcRespectsPinnedSnapshotAndReclaimsAfterRollback) {
  ScopedTempDir tmp("rocksql_m2_gc_pinned_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto reader = db->CreateSession();
  auto writer = db->CreateSession();

  ASSERT_TRUE(
      writer->Execute("CREATE TABLE kv (id INT PRIMARY KEY, val INT NOT NULL)")
          .ok());
  ASSERT_TRUE(writer->Execute("INSERT INTO kv VALUES (1, 10), (2, 100)").ok());

  // Pin an older MVCC snapshot in `reader`.
  ASSERT_TRUE(reader->Execute("BEGIN").ok());
  auto snap1 = reader->Execute("SELECT val FROM kv WHERE id = 1");
  ASSERT_TRUE(snap1.ok());
  EXPECT_EQ(snap1.value()[0].rows[0][0].GetInt4(), 10);

  // Writer produces multiple newer versions and a tombstone for id=2.
  ASSERT_TRUE(writer->Execute("UPDATE kv SET val = 20 WHERE id = 1").ok());
  ASSERT_TRUE(writer->Execute("UPDATE kv SET val = 30 WHERE id = 1").ok());
  ASSERT_TRUE(writer->Execute("DELETE FROM kv WHERE id = 2").ok());

  // VACUUM while `reader` holds its older snapshot must NOT reclaim versions
  // visible to `reader`.
  auto vac1 = writer->Execute("VACUUM");
  ASSERT_TRUE(vac1.ok()) << vac1.status().message();
  EXPECT_EQ(vac1.value()[0].command_tag, "VACUUM");

  auto snap_id1 = reader->Execute("SELECT val FROM kv WHERE id = 1");
  ASSERT_TRUE(snap_id1.ok());
  ASSERT_EQ(snap_id1.value()[0].rows.size(), 1u);
  EXPECT_EQ(snap_id1.value()[0].rows[0][0].GetInt4(), 10);

  auto snap_id2 = reader->Execute("SELECT val FROM kv WHERE id = 2");
  ASSERT_TRUE(snap_id2.ok());
  ASSERT_EQ(snap_id2.value()[0].rows.size(), 1u);
  EXPECT_EQ(snap_id2.value()[0].rows[0][0].GetInt4(), 100);

  // Release pinned snapshot, then RunVacuum() reclaims obsolete versions and
  // tombstones while preserving the single latest live row for id=1.
  ASSERT_TRUE(reader->Execute("ROLLBACK").ok());
  auto gc_res = db->RunVacuum();
  ASSERT_TRUE(gc_res.ok()) << gc_res.status().message();
  {
    rocksdb::TablePropertiesCollection props;
    ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                    ->GetPropertiesOfAllTables(
                        RocksEngineTestAccess::CfData(db->engine()), &props)
                    .ok());
    uint64_t total_entries = 0;
    uint64_t total_deletions = 0;
    for (const auto& [name, tp] : props) {
      (void)name;
      total_entries += tp->num_entries;
      total_deletions += tp->num_deletions;
    }
    EXPECT_EQ(total_entries, 1u);
    EXPECT_EQ(total_deletions, 0u);
  }

  auto latest = writer->Execute("SELECT id, val FROM kv");
  ASSERT_TRUE(latest.ok());
  ASSERT_EQ(latest.value()[0].rows.size(), 1u);
  EXPECT_EQ(latest.value()[0].rows[0][0].GetInt4(), 1);
  EXPECT_EQ(latest.value()[0].rows[0][1].GetInt4(), 30);
}

TEST(TxnConcurrencyTest,
     MultiThreadConflictsExplicitSchemaLockAndCrashRestart) {
  ScopedTempDir tmp("rocksql_m2_mt_restart_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  // Concurrent explicit transactions + DDL blocking until COMMIT.
  {
    auto db = Database::Open(cfg).value();
    auto admin = db->CreateSession();

    ASSERT_TRUE(admin
                    ->Execute("CREATE TABLE counters (id INT PRIMARY KEY, val "
                              "INT NOT NULL, label TEXT)")
                    .ok());
    ASSERT_TRUE(
        admin->Execute("INSERT INTO counters VALUES (1, 0, 'c1'), (2, 0, 'c2')")
            .ok());

    // Four worker threads increment id=1 concurrently using REPEATABLE READ
    // explicit transactions, retrying on 40001 serialization failures.
    constexpr int kWorkers = 4;
    constexpr int kIncrementsPerWorker = 15;
    std::atomic<int> committed_increments{0};
    std::atomic<int> conflict_aborts{0};

    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
      threads.emplace_back([&]() {
        auto s = db->CreateSession();
        int done = 0;
        while (done < kIncrementsPerWorker) {
          ASSERT_TRUE(s->Execute("BEGIN").ok());
          auto cur_res = s->Execute("SELECT val FROM counters WHERE id = 1");
          ASSERT_TRUE(cur_res.ok());
          const int32_t cur = cur_res.value()[0].rows[0][0].GetInt4();

          auto upd = s->Execute("UPDATE counters SET val = " +
                                std::to_string(cur + 1) + " WHERE id = 1");
          if (!upd.ok()) {
            EXPECT_EQ(upd.status().sql_state(),
                      SqlState::SERIALIZATION_FAILURE);
            EXPECT_EQ(s->TransactionStatusChar(), 'E');
            ASSERT_TRUE(s->Execute("ROLLBACK").ok());
            EXPECT_EQ(s->TransactionStatusChar(), 'I');
            conflict_aborts.fetch_add(1, std::memory_order_relaxed);
            continue;
          }

          auto com = s->Execute("COMMIT");
          if (com.ok()) {
            ++done;
            committed_increments.fetch_add(1, std::memory_order_relaxed);
          } else {
            EXPECT_EQ(com.status().sql_state(),
                      SqlState::SERIALIZATION_FAILURE);
            EXPECT_EQ(s->TransactionStatusChar(), 'I');
            conflict_aborts.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }

    EXPECT_EQ(committed_increments.load(), kWorkers * kIncrementsPerWorker);
    EXPECT_GT(conflict_aborts.load(), 0);

    auto final_val = admin->Execute("SELECT val FROM counters WHERE id = 1");
    ASSERT_TRUE(final_val.ok());
    EXPECT_EQ(final_val.value()[0].rows[0][0].GetInt4(),
              kWorkers * kIncrementsPerWorker);

    // Explicit transaction rejects non-transactional ANALYZE with 0A000 and
    // holds table-level `AccessShareLock` MDL on `counters`, serializing
    // concurrent DDL on `counters` cleanly until COMMIT without deadlock.
    auto holder = db->CreateSession();
    ASSERT_TRUE(holder->Execute("BEGIN").ok());
    EXPECT_EQ(holder->Execute("ANALYZE counters").status().sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED);
    EXPECT_EQ(holder->TransactionStatusChar(), 'E');
    ASSERT_TRUE(holder->Execute("ROLLBACK").ok());

    ASSERT_TRUE(
        holder->Execute("BEGIN; DELETE FROM counters WHERE id = -1;").ok());
    std::atomic<bool> ddl_done{false};
    std::thread ddl_thread([&]() {
      auto ddl_sess = db->CreateSession();
      EXPECT_TRUE(
          ddl_sess->Execute("CREATE UNIQUE INDEX idx_label ON counters (label)")
              .ok());
      ddl_done.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_FALSE(ddl_done.load(std::memory_order_acquire));

    ASSERT_TRUE(holder->Execute("COMMIT").ok());
    ddl_thread.join();
    EXPECT_TRUE(ddl_done.load(std::memory_order_acquire));

    // Start an uncommitted transaction right before shutdown to verify uncommitted
    // writes do not persist across reopen.
    ASSERT_TRUE(holder->Execute("BEGIN").ok());
    ASSERT_TRUE(
        holder->Execute("INSERT INTO counters VALUES (999, 999, 'uncommitted')")
            .ok());
  }

  // Reopen database and verify committed txns + unique index survive.
  {
    auto db = Database::Open(cfg).value();
    auto s = db->CreateSession();

    auto res = s->Execute("SELECT id, val FROM counters WHERE label = 'c1'");
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value()[0].rows.size(), 1u);
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.value()[0].rows[0][1].GetInt4(), 60);

    // Uncommitted row must not exist after restart.
    EXPECT_TRUE(s->Execute("SELECT id FROM counters WHERE id = 999")
                    .value()[0]
                    .rows.empty());

    // Unique index persisted across restart still rejects duplicates.
    auto dup = s->Execute("INSERT INTO counters VALUES (50, 5, 'c1')");
    EXPECT_FALSE(dup.ok());
    EXPECT_EQ(dup.status().sql_state(), SqlState::UNIQUE_VIOLATION);
  }
}

TEST(TxnConcurrencyTest,
     ReadCommittedGcPreservesTombstoneForConflictDetection) {
  ScopedTempDir tmp("rocksql_m2_rc_gc_tombstone_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO acct VALUES (1, 100), (2, 200), (3, 300)").ok());

  // 1. Session 1 starts READ COMMITTED and updates id=1, recording its
  //    write_conflict_ts_ and pinning min_write_conflict_ts_ at `conflict_ts`.
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  const uint64_t conflict_ts = db->txn_manager()->CurrentTimestamp();
  ASSERT_TRUE(s1->Execute("UPDATE acct SET bal = 150 WHERE id = 1").ok());

  // 2. Session 2 deletes a disjoint row id=3 (auto-committed at T_del >
  //    conflict_ts) while s1 holds the row lock on id=1.
  ASSERT_TRUE(s2->Execute("DELETE FROM acct WHERE id = 3").ok());
  const uint64_t t_del = db->txn_manager()->CurrentTimestamp();
  ASSERT_GT(t_del, conflict_ts);

  // 3. Session 1 runs another statement, refreshing s1.read_ts_ to >= T_del
  //    while keeping its GC watermark pinned at `conflict_ts`.
  auto sel1 = s1->Execute("SELECT 1");
  ASSERT_TRUE(sel1.ok()) << sel1.status().message();
  EXPECT_EQ(db->txn_manager()->OldestActiveReadTs(), conflict_ts);

  // 4. Session 2 runs VACUUM; MvccGc must preserve the tombstone at T_del
  //    because OldestActiveReadTs() <= conflict_ts < T_del.
  auto vac = s2->Execute("VACUUM");
  ASSERT_TRUE(vac.ok()) << vac.status().message();
  EXPECT_EQ(vac.value()[0].command_tag, "VACUUM");
  auto gc_pinned = db->RunVacuum();
  ASSERT_TRUE(gc_pinned.ok()) << gc_pinned.status().message();
  EXPECT_LE(gc_pinned.value().safe_gc_ts, conflict_ts);
  {
    rocksdb::TablePropertiesCollection props;
    ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                    ->GetPropertiesOfAllTables(
                        RocksEngineTestAccess::CfData(db->engine()), &props)
                    .ok());
    uint64_t total_deletions = 0;
    for (const auto& [name, tp] : props) {
      (void)name;
      total_deletions += tp->num_deletions;
    }
    EXPECT_GE(total_deletions, 1u);
  }

  // 5. Concurrent session 2 (READ COMMITTED) DELETE on locked row id=1 blocks
  //    on a separate thread until s1 commits `bal = 150`, then under READ
  //    COMMITTED EPQ refreshes `(1, 150)` and deletes id=1 cleanly.
  ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  std::atomic<bool> s2_del_done{false};
  Result<std::vector<QueryResult>> s2_del_res =
      Status::Error(SqlState::INTERNAL_ERROR, "not started");
  std::thread s2_del_thread([&]() {
    s2_del_res = s2->Execute("DELETE FROM acct WHERE id = 1");
    s2_del_done.store(true, std::memory_order_release);
  });

  auto obs = db->CreateSession();
  ASSERT_TRUE(WaitForBlockedLockWaiter(obs.get(), s2->conn_id()));
  EXPECT_FALSE(s2_del_done.load(std::memory_order_acquire));

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  s2_del_thread.join();
  ASSERT_TRUE(s2_del_res.ok()) << s2_del_res.status().message();
  EXPECT_EQ(s2_del_res.value()[0].command_tag, "DELETE 1");
  ASSERT_TRUE(s2->Execute("COMMIT").ok());

  auto check_deleted = s2->Execute("SELECT * FROM acct WHERE id = 1");
  ASSERT_TRUE(check_deleted.ok()) << check_deleted.status().message();
  EXPECT_TRUE(check_deleted.value()[0].rows.empty());

  // Read-only READ COMMITTED transactions still advance their GC watermark
  // freely on BeginStatement(), allowing VACUUM to reclaim prior tombstones.
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  auto ro_before = s1->Execute("SELECT bal FROM acct WHERE id = 2");
  ASSERT_TRUE(ro_before.ok());
  ASSERT_EQ(ro_before.value()[0].rows.size(), 1u);
  EXPECT_EQ(ro_before.value()[0].rows[0][0].GetInt4(), 200);

  ASSERT_TRUE(s2->Execute("DELETE FROM acct WHERE id = 2").ok());
  const uint64_t t_del2 = db->txn_manager()->CurrentTimestamp();

  auto ro_after = s1->Execute("SELECT bal FROM acct WHERE id = 2");
  ASSERT_TRUE(ro_after.ok());
  EXPECT_TRUE(ro_after.value()[0].rows.empty());
  EXPECT_GE(db->txn_manager()->OldestActiveReadTs(), t_del2);

  auto gc_ro = db->RunVacuum();
  ASSERT_TRUE(gc_ro.ok()) << gc_ro.status().message();
  EXPECT_GE(gc_ro.value().safe_gc_ts, t_del2);

  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  EXPECT_EQ(s1->TransactionStatusChar(), 'I');

  // Once idle, VACUUM reclaims the remaining tombstone at t_del2 completely.
  auto gc_idle = db->RunVacuum();
  ASSERT_TRUE(gc_idle.ok()) << gc_idle.status().message();
  {
    rocksdb::TablePropertiesCollection props;
    ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                    ->GetPropertiesOfAllTables(
                        RocksEngineTestAccess::CfData(db->engine()), &props)
                    .ok());
    uint64_t total_entries = 0;
    for (const auto& [name, tp] : props) {
      (void)name;
      total_entries += tp->num_entries;
    }
    EXPECT_EQ(total_entries, 0u);
  }
}
