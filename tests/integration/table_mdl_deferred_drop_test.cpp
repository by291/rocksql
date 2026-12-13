// =============================================================================
// tests/integration/table_mdl_deferred_drop_test.cpp — Integration
// =============================================================================
//
// Dedicated embedded integration tests for Table-Level Metadata
// Locking (MDL), Per-Transaction Catalog Overlays, Index Visibility
// (`created_commit_ts`), and Persistent Deferred Physical Drop Cleanup:
//
//   1. LongTxnOnTable1DoesNotBlockDdlOnTable2OrDmlOnTable3:
//      Verifies per-table MDL eliminates whole-database head-of-line blocking:
//      a long `BEGIN; SELECT * FROM t1;` holds `AccessShareLock` only on `t1`
//      while disjoint `CREATE/DROP TABLE|INDEX` on `t2` and `INSERT`/`SELECT`
//      on `t3` run concurrently with zero stalls.
//   2. ConcurrentDisjointTransactionalDdlIsIsolatedAndAtomic:
//      Runs two concurrent `BEGIN` DDL+DML transactions (`tx_a`, `tx_b`),
//      proves strict overlay isolation via `SELECT` and `pg_class`, commits
//      the higher-ID transaction (`tx_b`) BEFORE the lower-ID one (`tx_a`),
//      and verifies crash-safe survival plus monotonic `seq:next_table_id` and
//      `seq:next_index_id` persistence across Database reopen.
//   3. SameTableMdlBlockingAbBaDeadlockAndCrossLayerRowLockDeadlock:
//      Verifies same-table `AccessShareLock` blocks `DROP TABLE` (visible in
//      `pg_locks`), cross-table AB-BA MDL deadlocks (`40P01`), multi-hop
//      `MDL <-> RowLock` deadlocks (`40P01`) in both directions, and clean
//      serialization of concurrent same-table `CREATE INDEX` / `DROP INDEX`.
//   4. OlderSnapshotSkipsNewIndexCreatedCommitTsAndRaises40001OnBackfillUpdate:
//      Proves older `REPEATABLE READ` snapshots skip indexes with
//      `created_commit_ts > read_ts` (falling back to `SeqScan` while seeing
//      exact pre-index rows), permit `INSERT`, raise standard OCC `40001`
//      (Option 1) on `UPDATE`/`DELETE` touching rows backfilled after their
//      snapshot, and allow fresh snapshots (`IndexScan`) and `READ COMMITTED`
//      `UPDATE`s to succeed cleanly.
//   5. DeferredDropWatermarkGatingCrashRecoveryAndPhysicalReclamation:
//      Proves `DROP TABLE` / `DROP INDEX` decouple metadata removal from
//      physical `cf_data` deletion via persistent `cf_meta["gc_drop:..."]`,
//      respect `OldestActiveReadTs() < drop_ts` across `VACUUM` and DB reopen,
//      and physically purge all `cf_data` table + index keys once safe.
// =============================================================================

#include <gtest/gtest.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"
#include "txn/lock_manager.hpp"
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

// RAII thread join guard so early GTest `ASSERT_*` returns never unwind past
// an unjoined `std::thread` (which would invoke `std::terminate()`).
class ScopedThreadJoin {
 public:
  ScopedThreadJoin() = default;
  explicit ScopedThreadJoin(std::thread t) noexcept : t_(std::move(t)) {}
  ~ScopedThreadJoin() { Join(); }

  ScopedThreadJoin(const ScopedThreadJoin&) = delete;
  ScopedThreadJoin& operator=(const ScopedThreadJoin&) = delete;
  ScopedThreadJoin(ScopedThreadJoin&&) = delete;
  ScopedThreadJoin& operator=(ScopedThreadJoin&&) = delete;

  void Join() noexcept {
    if (t_.joinable()) {
      t_.join();
    }
  }

 private:
  std::thread t_;
};

// RAII scope exit guard used alongside `ScopedThreadJoin` (declared strictly
// AFTER the thread guard so C++ reverse destruction unwinds/cancels blocked
// sessions FIRST, allowing `ScopedThreadJoin` to join instantaneously even on
// assertion failures).
template <typename Fn>
class ScopedCleanupGuard {
 public:
  explicit ScopedCleanupGuard(Fn fn) noexcept
      : fn_(std::move(fn)), active_(true) {}
  ~ScopedCleanupGuard() {
    if (active_) {
      fn_();
    }
  }

  ScopedCleanupGuard(const ScopedCleanupGuard&) = delete;
  ScopedCleanupGuard& operator=(const ScopedCleanupGuard&) = delete;
  ScopedCleanupGuard(ScopedCleanupGuard&&) = delete;
  ScopedCleanupGuard& operator=(ScopedCleanupGuard&&) = delete;

  void Disarm() noexcept { active_ = false; }

 private:
  Fn fn_;
  bool active_ = true;
};

DbConfig MakeTestDbConfig(const std::filesystem::path& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  return cfg;
}

QueryResult MustExecOne(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << sql << " failed: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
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

int CountDataKeysInPrefix(const RocksEngine* eng, std::string_view prefix) {
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);
  auto it = eng->NewStorageIterator(
      prefix, std::numeric_limits<uint64_t>::max(), prefix, upper);
  int count = 0;
  for (it->Seek(prefix); it->Valid(); it->Next()) {
    ++count;
  }
  EXPECT_TRUE(it->status().ok()) << it->status().message();
  return count;
}

int CountMetaKeysWithPrefix(const RocksEngine* eng, std::string_view prefix) {
  auto it = eng->NewSysPrefixIterator(prefix);
  int count = 0;
  for (it->Seek(prefix); it->Valid(); it->Next()) {
    ++count;
  }
  EXPECT_TRUE(it->status().ok()) << it->status().message();
  return count;
}

// Polls lock-free `pg_catalog.pg_locks` until `target_pid` exposes at least one
// lock entry matching `(locktype, mode, granted)`.
bool WaitForLockEntry(Session* observer, uint32_t target_pid,
                      std::string_view locktype, std::string_view mode,
                      bool granted) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::string sql = "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                    std::to_string(target_pid) +
                    " AND granted = " + (granted ? "true" : "false");
  if (!locktype.empty()) {
    sql += " AND locktype = '" + std::string(locktype) + "'";
  }
  if (!mode.empty()) {
    sql += " AND mode = '" + std::string(mode) + "'";
  }
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = observer->Execute(sql);
    if (res.ok() && !res.value().empty() && !res.value()[0].rows.empty()) {
      if (res.value()[0].rows[0][0].GetInt8() > 0) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}

}  // namespace

// =============================================================================
// 1. Zero Head-of-Line Blocking Across Disjoint Tables
// =============================================================================

TEST(TableMdlDeferredDropTest,
     LongTxnOnTable1DoesNotBlockDdlOnTable2OrDmlOnTable3) {
  ScopedTempDir tmp("rocksql_p33_zero_hol_blocking_test");
  auto db_res = Database::Open(MakeTestDbConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto s3 = db->CreateSession();
  auto obs = db->CreateSession();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO t1 VALUES (1, 100)").ok());
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t3 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO t3 VALUES (1, 10)").ok());

  // Session 1 opens an explicit transaction and touches ONLY `t1`. Under lazy
  // per-statement Table-Level MDL, `s1` acquires `AccessShareLock` solely on
  // `t1` (`locktype = 'relation'`), leaving `t2` and `t3` completely unlocked.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM t1 WHERE id = 1"), 100);

  {
    QueryResult locks =
        MustExecOne(obs.get(),
                    "SELECT l.locktype, c.relname, l.mode, l.granted "
                    "FROM pg_catalog.pg_locks l "
                    "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
                    "WHERE l.pid = " +
                        std::to_string(s1->conn_id()));
    ASSERT_EQ(locks.rows.size(), 1u);
    EXPECT_EQ(locks.rows[0][0].GetText(), "relation");
    EXPECT_EQ(locks.rows[0][1].GetText(), "t1");
    EXPECT_EQ(locks.rows[0][2].GetText(), "AccessShareLock");
    EXPECT_TRUE(locks.rows[0][3].GetBool());
  }

  // Session 2 (disjoint DDL lifecycle on `t2`) and Session 3 (disjoint DML on
  // `t3`) synchronize on a barrier and run concurrently while `s1` stays open.
  // Neither may stall behind `s1`'s `AccessShareLock` on `t1`.
  std::barrier start_barrier(2);
  std::mutex err_mu;
  std::vector<std::string> errors;
  auto record_err = [&](const std::string& msg) {
    std::lock_guard<std::mutex> lk(err_mu);
    errors.push_back(msg);
  };

  const auto t0 = std::chrono::steady_clock::now();

  {
    ScopedThreadJoin t_ddl(std::thread([&]() {
      start_barrier.arrive_and_wait();

      auto exec = [&](std::string_view sql) -> bool {
        auto r = s2->Execute(sql);
        if (!r.ok()) {
          record_err("s2 [" + std::string(sql) +
                     "] failed: " + r.status().message());
          return false;
        }
        return true;
      };

      if (!exec("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)")) {
        return;
      }
      if (!exec("INSERT INTO t2 VALUES (1, 10), (2, 20)")) {
        return;
      }
      if (!exec("CREATE INDEX idx_t2 ON t2(v)")) {
        return;
      }

      const std::string plan =
          ExplainText(s2.get(), "SELECT id FROM t2 WHERE v = 20");
      EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
      EXPECT_NE(plan.find("idx_t2"), std::string::npos) << plan;
      EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT id FROM t2 WHERE v = 20"), 2);

      if (!exec("DROP INDEX idx_t2")) {
        return;
      }
      if (!exec("DROP TABLE t2")) {
        return;
      }

      // Also verify transactional DDL on an unrelated table commits cleanly
      // while `s1` still holds `t1`'s `AccessShareLock`.
      if (!exec("BEGIN")) {
        return;
      }
      if (!exec(
              "CREATE TABLE t2_txn (id INT PRIMARY KEY, tag TEXT NOT NULL)")) {
        (void)s2->Execute("ROLLBACK");
        return;
      }
      if (!exec("INSERT INTO t2_txn VALUES (1, 'ok')")) {
        (void)s2->Execute("ROLLBACK");
        return;
      }
      (void)exec("COMMIT");
    }));

    ScopedThreadJoin t_dml(std::thread([&]() {
      start_barrier.arrive_and_wait();

      if (auto r = s3->Execute("INSERT INTO t3 VALUES (2, 20), (3, 30)");
          !r.ok()) {
        record_err("s3 INSERT failed: " + r.status().message());
        return;
      }
      EXPECT_EQ(QueryInt8Scalar(s3.get(), "SELECT SUM(v) FROM t3"), 60);
    }));
  }

  const auto elapsed = std::chrono::steady_clock::now() - t0;
  EXPECT_LT(elapsed, std::chrono::milliseconds(2000));
  ASSERT_TRUE(errors.empty()) << errors[0];

  // `s1` completes normally and releases `t1`'s `AccessShareLock`; `t2` is gone
  // while `t2_txn` and `t3` preserve all committed state.
  EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM t1 WHERE id = 1"), 100);
  ASSERT_TRUE(s1->Execute("COMMIT").ok());

  EXPECT_EQ(obs->Execute("SELECT * FROM t2").status().sql_state(),
            SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(QueryTextScalar(obs.get(), "SELECT tag FROM t2_txn WHERE id = 1"),
            "ok");
  EXPECT_EQ(QueryInt8Scalar(obs.get(), "SELECT SUM(v) FROM t3"), 60);
  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);

  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);
}

// =============================================================================
// 2. Concurrent Disjoint Transactional DDL Isolation & Out-of-Order ID Safety
// =============================================================================

TEST(TableMdlDeferredDropTest,
     ConcurrentDisjointTransactionalDdlIsIsolatedAndAtomic) {
  ScopedTempDir tmp("rocksql_p33_concurrent_txn_ddl_test");
  uint32_t tx_a_tid = 0;
  uint32_t tx_b_tid = 0;
  uint32_t idx_a_iid = 0;
  uint32_t idx_b_iid = 0;

  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();
    auto obs = db->CreateSession();

    // `s1` stages `tx_a` + `idx_tx_a_k` FIRST, allocating the LOWER
    // `table_id` and `index_id` from global `Catalog::next_*_id_`.
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s1->Execute("CREATE TABLE tx_a (id INT PRIMARY KEY, k INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO tx_a VALUES (1, 100)").ok());
    ASSERT_TRUE(s1->Execute("CREATE UNIQUE INDEX idx_tx_a_k ON tx_a(k)").ok());
    {
      const CatalogView view = db->catalog()->View(s1->active_txn());
      tx_a_tid = view.GetTable("public", "tx_a").value()->table_id;
      idx_a_iid = view.GetIndex("public", "idx_tx_a_k").value().index_id;
    }

    // Concurrently, BEFORE `s1` commits, `s2` opens `BEGIN` and stages `tx_b`
    // + `idx_tx_b_k`, allocating the HIGHER `table_id` and `index_id`.
    // Per-table MDL and per-txn `Catalog::txn_overlays_` allow both to run
    // simultaneously with zero blocking and zero cross-contamination.
    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    ASSERT_TRUE(
        s2->Execute("CREATE TABLE tx_b (id INT PRIMARY KEY, k INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s2->Execute("INSERT INTO tx_b VALUES (1, 200)").ok());
    ASSERT_TRUE(s2->Execute("CREATE UNIQUE INDEX idx_tx_b_k ON tx_b(k)").ok());
    {
      const CatalogView view = db->catalog()->View(s2->active_txn());
      tx_b_tid = view.GetTable("public", "tx_b").value()->table_id;
      idx_b_iid = view.GetIndex("public", "idx_tx_b_k").value().index_id;
    }

    EXPECT_GT(tx_b_tid, tx_a_tid);
    EXPECT_GT(idx_b_iid, idx_a_iid);

    // Verify strict three-way isolation via both `pg_catalog.pg_class`,
    // `::regclass` lookup, and MDL-protected `SELECT`:
    //   - `s1` sees `tx_a` only (`tx_b` absent from `pg_class` & `'tx_b'::regclass`,
    //     and `SELECT * FROM tx_b` under `lock_timeout` hits `55P03` rather than
    //     observing uncommitted `tx_b`).
    //   - `s2` sees `tx_b` only (`tx_a` absent from `pg_class` & `'tx_a'::regclass`).
    //   - `obs` (committed viewer) sees neither (`42P01` via `::regclass`, `0`
    //     in `pg_class`), and zero `cf_meta` table entries have reached RocksDB.
    EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT id FROM tx_a WHERE k = 100"),
              1);
    EXPECT_EQ(QueryTextScalar(s1.get(),
                              "SELECT relname FROM pg_catalog.pg_class "
                              "WHERE relname IN ('tx_a', 'tx_b')"),
              "tx_a");
    ASSERT_TRUE(s1->Execute("SAVEPOINT sp_probe_a").ok());
    EXPECT_EQ(s1->Execute("SELECT 'tx_b'::regclass").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    ASSERT_TRUE(s1->Execute("ROLLBACK TO sp_probe_a").ok());
    ASSERT_TRUE(s1->Execute("SAVEPOINT sp_mdl_a").ok());
    ASSERT_TRUE(s1->Execute("SET LOCAL lock_timeout = '25ms'").ok());
    EXPECT_EQ(s1->Execute("SELECT * FROM tx_b").status().sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    ASSERT_TRUE(s1->Execute("ROLLBACK TO sp_mdl_a").ok());
    ASSERT_TRUE(s1->Execute("RELEASE sp_probe_a").ok());

    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT id FROM tx_b WHERE k = 200"),
              1);
    EXPECT_EQ(QueryTextScalar(s2.get(),
                              "SELECT relname FROM pg_catalog.pg_class "
                              "WHERE relname IN ('tx_a', 'tx_b')"),
              "tx_b");
    ASSERT_TRUE(s2->Execute("SAVEPOINT sp_probe_b").ok());
    EXPECT_EQ(s2->Execute("SELECT 'tx_a'::regclass").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    ASSERT_TRUE(s2->Execute("ROLLBACK TO sp_probe_b").ok());
    ASSERT_TRUE(s2->Execute("SAVEPOINT sp_mdl_b").ok());
    ASSERT_TRUE(s2->Execute("SET LOCAL lock_timeout = '25ms'").ok());
    EXPECT_EQ(s2->Execute("SELECT * FROM tx_a").status().sql_state(),
              SqlState::LOCK_NOT_AVAILABLE);
    ASSERT_TRUE(s2->Execute("ROLLBACK TO sp_mdl_b").ok());
    ASSERT_TRUE(s2->Execute("RELEASE sp_probe_b").ok());

    EXPECT_EQ(obs->Execute("SELECT 'tx_a'::regclass").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(obs->Execute("SELECT 'tx_b'::regclass").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(QueryInt8Scalar(obs.get(),
                              "SELECT COUNT(*) FROM pg_catalog.pg_class "
                              "WHERE relname IN ('tx_a', 'tx_b')"),
              0);
    std::string raw_meta_val;
    EXPECT_FALSE(db->engine()
                     ->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(tx_a_tid),
                                      std::numeric_limits<uint64_t>::max(),
                                      &raw_meta_val)
                     .value());
    EXPECT_FALSE(db->engine()
                     ->GetAtTimestamp(KeyCodec::EncodeMetaTableKey(tx_b_tid),
                                      std::numeric_limits<uint64_t>::max(),
                                      &raw_meta_val)
                     .value());

    // Out-of-order commit: commit `s2` (`tx_b`, higher IDs) STRICTLY BEFORE
    // `s1` (`tx_a`, lower IDs). `cf_sys` 64-chunk ID HWM (`seq:next_table_id`
    // and `seq:next_index_id`) must stay `>= tx_b_tid + 1` / `>= idx_b_iid + 1`
    // and NEVER regress when `s1` commits afterward.
    ASSERT_TRUE(s2->Execute("COMMIT").ok());
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT id FROM tx_b WHERE k = 200"),
              1);
    EXPECT_EQ(obs->Execute("SELECT 'tx_a'::regclass").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(
        QueryInt8Scalar(
            obs.get(),
            "SELECT COUNT(*) FROM pg_catalog.pg_class WHERE relname = 'tx_a'"),
        0);
    const uint64_t tid_hwm_after_s2 = std::stoull(
        db->engine()->GetSys(Catalog::kNextTableIdKey).value().value());
    const uint64_t iid_hwm_after_s2 = std::stoull(
        db->engine()->GetSys(Catalog::kNextIndexIdKey).value().value());
    EXPECT_GE(tid_hwm_after_s2, tx_b_tid + 1);
    EXPECT_GE(iid_hwm_after_s2, idx_b_iid + 1);

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT id FROM tx_a WHERE k = 100"),
              1);
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT id FROM tx_b WHERE k = 200"),
              1);

    // Crucial monotonic high-water-mark check after out-of-order commit:
    EXPECT_EQ(
        std::stoull(
            db->engine()->GetSys(Catalog::kNextTableIdKey).value().value()),
        tid_hwm_after_s2);
    EXPECT_EQ(
        std::stoull(
            db->engine()->GetSys(Catalog::kNextIndexIdKey).value().value()),
        iid_hwm_after_s2);
  }

  // Reopen Database from disk and confirm both tables, both unique indexes,
  // and monotonic ID allocation (`tx_c` gets `table_id > tx_b_tid`) survived.
  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();

    const std::string plan_a =
        ExplainText(s.get(), "SELECT id FROM tx_a WHERE k = 100");
    EXPECT_NE(plan_a.find("IndexScan"), std::string::npos) << plan_a;
    EXPECT_NE(plan_a.find("idx_tx_a_k"), std::string::npos) << plan_a;
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM tx_a WHERE k = 100"), 1);

    const std::string plan_b =
        ExplainText(s.get(), "SELECT id FROM tx_b WHERE k = 200");
    EXPECT_NE(plan_b.find("IndexScan"), std::string::npos) << plan_b;
    EXPECT_NE(plan_b.find("idx_tx_b_k"), std::string::npos) << plan_b;
    EXPECT_EQ(QueryInt4Scalar(s.get(), "SELECT id FROM tx_b WHERE k = 200"), 1);

    ASSERT_TRUE(
        s->Execute("CREATE TABLE tx_c (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_tx_c_v ON tx_c(v)").ok());
    const uint32_t tx_c_tid =
        db->catalog()->GetTable("public", "tx_c").value()->table_id;
    const uint32_t idx_c_iid =
        db->catalog()->GetIndex("public", "idx_tx_c_v").value().index_id;
    EXPECT_GT(tx_c_tid, tx_b_tid);
    EXPECT_GT(idx_c_iid, idx_b_iid);
  }
}

// =============================================================================
// 3. Same-Table Blocking, AB-BA MDL Deadlock, MDL <-> RowLock & Index Churn
// =============================================================================

TEST(TableMdlDeferredDropTest,
     SameTableMdlBlockingAbBaDeadlockAndCrossLayerRowLockDeadlock) {
  ScopedTempDir tmp("rocksql_p33_mdl_deadlocks_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto s3 = db->CreateSession();
  auto obs = db->CreateSession();
  LockManager* lm = db->txn_manager()->lock_manager();

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO t1 VALUES (1, 10)").ok());
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO t2 VALUES (1, 20)").ok());

  // 1. Shared MDL on `t1` blocks `DROP TABLE t1` (`AccessExclusiveLock`,
  //    `granted = false` in `pg_locks`) while `t2` remains readable until `s1`
  //    commits.
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM t1 WHERE id = 1"), 10);

    Result<std::vector<QueryResult>> drop_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    ScopedThreadJoin drop_join(
        std::thread([&]() { drop_res = s2->Execute("DROP TABLE t1"); }));
    ScopedCleanupGuard drop_unwind([&]() {
      (void)obs->Execute("SELECT pg_cancel_backend(" +
                         std::to_string(s2->conn_id()) + ")");
      (void)s1->Execute("ROLLBACK");
    });

    ASSERT_TRUE(WaitForLockEntry(obs.get(), s2->conn_id(), "relation",
                                 "AccessExclusiveLock", false));
    EXPECT_TRUE(
        lm->HasWaiterOnKey(LockManager::EncodeTableMdlKey("public", "t1")));

    // Inspect exact `pg_locks` JOIN `pg_class` rows while blocked.
    QueryResult rows =
        MustExecOne(obs.get(),
                    "SELECT l.pid, l.locktype, c.relname, l.mode, l.granted, "
                    "       l.waitstart IS NOT NULL "
                    "FROM pg_catalog.pg_locks l "
                    "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
                    "WHERE l.locktype = 'relation' AND c.relname = 't1' "
                    "ORDER BY l.granted DESC");
    ASSERT_EQ(rows.rows.size(), 2u);
    EXPECT_EQ(rows.rows[0][0].GetInt4(), static_cast<int32_t>(s1->conn_id()));
    EXPECT_EQ(rows.rows[0][1].GetText(), "relation");
    EXPECT_EQ(rows.rows[0][2].GetText(), "t1");
    EXPECT_EQ(rows.rows[0][3].GetText(), "AccessShareLock");
    EXPECT_TRUE(rows.rows[0][4].GetBool());
    EXPECT_FALSE(rows.rows[0][5].GetBool());

    EXPECT_EQ(rows.rows[1][0].GetInt4(), static_cast<int32_t>(s2->conn_id()));
    EXPECT_EQ(rows.rows[1][1].GetText(), "relation");
    EXPECT_EQ(rows.rows[1][2].GetText(), "t1");
    EXPECT_EQ(rows.rows[1][3].GetText(), "AccessExclusiveLock");
    EXPECT_FALSE(rows.rows[1][4].GetBool());
    EXPECT_TRUE(rows.rows[1][5].GetBool());

    // Disjoint table `t2` stays immediately accessible.
    EXPECT_EQ(QueryInt4Scalar(s3.get(), "SELECT v FROM t2 WHERE id = 1"), 20);

    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    drop_join.Join();
    drop_unwind.Disarm();

    ASSERT_TRUE(drop_res.ok()) << drop_res.status().message();
    EXPECT_EQ(obs->Execute("SELECT * FROM t1").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    ASSERT_TRUE(db->RunVacuum().ok());

    ASSERT_TRUE(
        s1->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO t1 VALUES (1, 10)").ok());
  }

  // 2. Cross-table AB-BA MDL deadlock (`T1` holds `t1` SHARE and requests `t2`
  //    EXCLUSIVE; `T2` holds `t2` SHARE and requests `t1` EXCLUSIVE -> strictly
  //    one `40P01`, rolling back victim lets survivor complete).
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM t1 WHERE id = 1"), 10);

    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT v FROM t2 WHERE id = 1"), 20);

    Result<std::vector<QueryResult>> s1_drop_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    ScopedThreadJoin s1_join(
        std::thread([&]() { s1_drop_res = s1->Execute("DROP TABLE t2"); }));
    ScopedCleanupGuard s1_unwind([&]() {
      (void)obs->Execute("SELECT pg_cancel_backend(" +
                         std::to_string(s1->conn_id()) + ")");
      (void)s2->Execute("ROLLBACK");
    });

    ASSERT_TRUE(WaitForLockEntry(obs.get(), s1->conn_id(), "relation",
                                 "AccessExclusiveLock", false));
    EXPECT_TRUE(
        lm->HasWaiterOnKey(LockManager::EncodeTableMdlKey("public", "t2")));

    const auto t0 = std::chrono::steady_clock::now();
    auto s2_drop_res = s2->Execute("DROP TABLE t1");
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(s2_drop_res.ok());
    EXPECT_EQ(s2_drop_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
    s1_join.Join();
    s1_unwind.Disarm();

    ASSERT_TRUE(s1_drop_res.ok()) << s1_drop_res.status().message();
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT v FROM t1 WHERE id = 1"), 10);
    EXPECT_EQ(obs->Execute("SELECT * FROM t2").status().sql_state(),
              SqlState::UNDEFINED_TABLE);

    ASSERT_TRUE(db->RunVacuum().ok());
    ASSERT_TRUE(
        s1->Execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO t2 VALUES (1, 20)").ok());
  }

  // 3. Multi-hop `MDL <-> RowLock` deadlock in BOTH acquisition orders:
  //    Order A: `T1` holds row lock on `t1.id=1`, blocks requesting `t2`
  //    EXCLUSIVE MDL behind `T2`'s `t2` SHARE MDL, then `T2` waits on row lock
  //    `t1.id=1` -> immediate `40P01`.
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    EXPECT_EQ(
        QueryInt4Scalar(s1.get(), "SELECT v FROM t1 WHERE id = 1 FOR UPDATE"),
        10);

    ASSERT_TRUE(s2->Execute("BEGIN").ok());
    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT v FROM t2 WHERE id = 1"), 20);

    Result<std::vector<QueryResult>> t1_mdl_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    ScopedThreadJoin t1_join(
        std::thread([&]() { t1_mdl_res = s1->Execute("DROP TABLE t2"); }));
    ScopedCleanupGuard t1_unwind([&]() {
      (void)obs->Execute("SELECT pg_cancel_backend(" +
                         std::to_string(s1->conn_id()) + ")");
      (void)s2->Execute("ROLLBACK");
    });

    ASSERT_TRUE(WaitForLockEntry(obs.get(), s1->conn_id(), "relation",
                                 "AccessExclusiveLock", false));

    const auto t0 = std::chrono::steady_clock::now();
    auto t2_row_res = s2->Execute("UPDATE t1 SET v = 99 WHERE id = 1");
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(t2_row_res.ok());
    EXPECT_EQ(t2_row_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s2->Execute("ROLLBACK").ok());
    t1_join.Join();
    t1_unwind.Disarm();

    ASSERT_TRUE(t1_mdl_res.ok()) << t1_mdl_res.status().message();
    ASSERT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT v FROM t1 WHERE id = 1"), 10);
    EXPECT_EQ(obs->Execute("SELECT * FROM t2").status().sql_state(),
              SqlState::UNDEFINED_TABLE);

    ASSERT_TRUE(db->RunVacuum().ok());
    ASSERT_TRUE(
        s1->Execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO t2 VALUES (1, 20)").ok());
  }

  //    Order B: `T1` holds row lock on `t1.id=1`, `T2` holds `t2`
  //    `RowExclusiveLock` MDL and blocks FIRST on row lock `t1.id=1`, then `T1`
  //    requests `t2` `ShareRowExclusiveLock` MDL (`CREATE INDEX`) -> `T1`
  //    immediately hits `40P01`.
  {
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    EXPECT_EQ(
        QueryInt4Scalar(s1.get(), "SELECT v FROM t1 WHERE id = 1 FOR UPDATE"),
        10);

    ASSERT_TRUE(s2->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    ASSERT_TRUE(s2->Execute("UPDATE t2 SET v = 20 WHERE id = 1").ok());

    Result<std::vector<QueryResult>> t2_row_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    ScopedThreadJoin t2_join(std::thread([&]() {
      t2_row_res = s2->Execute("UPDATE t1 SET v = 77 WHERE id = 1");
    }));
    ScopedCleanupGuard t2_unwind([&]() {
      (void)obs->Execute("SELECT pg_cancel_backend(" +
                         std::to_string(s2->conn_id()) + ")");
      (void)s1->Execute("ROLLBACK");
    });

    ASSERT_TRUE(WaitForLockEntry(obs.get(), s2->conn_id(), "tuple",
                                 "ExclusiveLock", false));

    const auto t0 = std::chrono::steady_clock::now();
    auto t1_mdl_res = s1->Execute("CREATE INDEX idx_t2_dl ON t2(v)");
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(t1_mdl_res.ok());
    EXPECT_EQ(t1_mdl_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);
    EXPECT_EQ(s1->TransactionStatusChar(), 'E');

    ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
    t2_join.Join();
    t2_unwind.Disarm();

    ASSERT_TRUE(t2_row_res.ok()) << t2_row_res.status().message();
    ASSERT_TRUE(s2->Execute("COMMIT").ok());
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT v FROM t1 WHERE id = 1"), 77);
    EXPECT_EQ(obs->Execute("DROP INDEX idx_t2_dl").status().sql_state(),
              SqlState::UNDEFINED_OBJECT);
  }

  // 4. Concurrent same-table `CREATE INDEX` / `DROP INDEX` serialization:
  //    First verify deterministic queuing behind an uncommitted `CREATE INDEX`
  //    holder, then run a 4-thread concurrent index-churn burst on the same
  //    table (`t_idx`) verifying zero deadlocks and intact catalog state.
  {
    ASSERT_TRUE(
        s1->Execute("CREATE TABLE t_idx "
                    "(id INT PRIMARY KEY, a INT NOT NULL, b INT NOT NULL)")
            .ok());
    ASSERT_TRUE(
        s1->Execute("INSERT INTO t_idx VALUES (1, 10, 100), (2, 20, 200)")
            .ok());
    ASSERT_TRUE(s1->Execute("CREATE INDEX idx_pre_drop ON t_idx(b)").ok());

    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    ASSERT_TRUE(s1->Execute("CREATE INDEX idx_hold_a ON t_idx(a)").ok());

    Result<std::vector<QueryResult>> c_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    Result<std::vector<QueryResult>> d_res =
        Status::Error(SqlState::INTERNAL_ERROR, "not run");
    {
      ScopedThreadJoin c_join(std::thread([&]() {
        c_res = s2->Execute("CREATE INDEX idx_wait_b ON t_idx(b)");
      }));
      ScopedThreadJoin d_join(std::thread(
          [&]() { d_res = s3->Execute("DROP INDEX idx_pre_drop"); }));
      ScopedCleanupGuard idx_unwind([&]() {
        (void)obs->Execute("SELECT pg_cancel_backend(" +
                           std::to_string(s2->conn_id()) + ")");
        (void)obs->Execute("SELECT pg_cancel_backend(" +
                           std::to_string(s3->conn_id()) + ")");
        (void)s1->Execute("ROLLBACK");
      });

      ASSERT_TRUE(WaitForLockEntry(obs.get(), s2->conn_id(), "relation",
                                   "ShareRowExclusiveLock", false));
      ASSERT_TRUE(WaitForLockEntry(obs.get(), s3->conn_id(), "relation",
                                   "AccessExclusiveLock", false));

      ASSERT_TRUE(s1->Execute("COMMIT").ok());
      c_join.Join();
      d_join.Join();
      idx_unwind.Disarm();
    }

    ASSERT_TRUE(c_res.ok()) << c_res.status().message();
    ASSERT_TRUE(d_res.ok()) << d_res.status().message();

    // 4-thread concurrent `CREATE INDEX` / `DROP INDEX` churn in auto-commit
    // mode: all threads serialize cleanly on `{RELATION, t_idx}` +
    // `AcquireDropIndexMdl` with zero `40P01` deadlocks or catalog corruption.
    constexpr int kWorkers = 4;
    constexpr int kRounds = 4;
    std::barrier burst_barrier(kWorkers);
    std::mutex burst_mu;
    std::vector<std::string> burst_errors;

    {
      std::vector<std::unique_ptr<ScopedThreadJoin>> worker_guards;
      worker_guards.reserve(kWorkers);
      for (int w = 0; w < kWorkers; ++w) {
        worker_guards.push_back(
            std::make_unique<ScopedThreadJoin>(std::thread([&, w]() {
              auto sess = db->CreateSession();
              const std::string idx_name = "idx_churn_" + std::to_string(w);
              const std::string col_name = (w % 2 == 0) ? "a" : "b";
              burst_barrier.arrive_and_wait();

              for (int r = 0; r < kRounds; ++r) {
                auto cr = sess->Execute("CREATE INDEX " + idx_name +
                                        " ON t_idx(" + col_name + ")");
                if (!cr.ok()) {
                  std::lock_guard<std::mutex> lk(burst_mu);
                  burst_errors.push_back("CREATE INDEX failed: " +
                                         cr.status().message());
                  return;
                }
                auto dr = sess->Execute("DROP INDEX " + idx_name);
                if (!dr.ok()) {
                  std::lock_guard<std::mutex> lk(burst_mu);
                  burst_errors.push_back("DROP INDEX failed: " +
                                         dr.status().message());
                  return;
                }
              }
            })));
      }
    }

    ASSERT_TRUE(burst_errors.empty()) << burst_errors[0];
    EXPECT_EQ(
        QueryInt8Scalar(
            obs.get(),
            "SELECT COUNT(*) FROM pg_catalog.pg_index "
            "WHERE indrelid = 't_idx'::regclass AND indisprimary = false"),
        2);
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT id FROM t_idx WHERE a = 20"),
              2);
    ASSERT_TRUE(db->RunVacuum().ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);
    EXPECT_EQ(
        QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
        0);
  }
}

// =============================================================================
// 4. Index `created_commit_ts` Snapshot Visibility & Option 1 OCC `40001`
// =============================================================================

TEST(TableMdlDeferredDropTest,
     OlderSnapshotSkipsNewIndexCreatedCommitTsAndRaises40001OnBackfillUpdate) {
  ScopedTempDir tmp("rocksql_p33_index_created_commit_ts_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s1 = db->CreateSession();
  auto s1_upd = db->CreateSession();
  auto s1_del = db->CreateSession();
  auto s_rc = db->CreateSession();
  auto s2 = db->CreateSession();
  auto s3 = db->CreateSession();

  ASSERT_TRUE(
      s2->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)").ok());
  ASSERT_TRUE(s2->Execute("INSERT INTO t1 VALUES (1, 100)").ok());
  ASSERT_TRUE(
      s2->Execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL, "
                  "note TEXT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      s2->Execute(
            "INSERT INTO t2 VALUES (1, 10, 'r1'), (2, 20, 'r2'), (3, 30, 'r3')")
          .ok());

  // Open pre-index snapshots touching ONLY `t1` (so `t2` holds zero MDL locks):
  //   - `s1` (`REPEATABLE READ`) tests `EXPLAIN`/`SELECT` `SeqScan` fallback +
  //     new-key `INSERT`.
  //   - `s1_upd` & `s1_del` (`REPEATABLE READ`) test Option 1 OCC `40001` on
  //     `UPDATE` / `DELETE` targeting pre-existing rows whose index keys were
  //     backfilled at `created_commit_ts > read_ts`.
  //   - `s_rc` (`READ COMMITTED`) proves statement-level snapshot refresh
  //     succeeds cleanly after `CREATE INDEX`.
  ASSERT_TRUE(s1->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM t1 WHERE id = 1"), 100);

  ASSERT_TRUE(s1_upd->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  EXPECT_EQ(QueryInt4Scalar(s1_upd.get(), "SELECT v FROM t1 WHERE id = 1"),
            100);

  ASSERT_TRUE(s1_del->Execute("BEGIN ISOLATION LEVEL REPEATABLE READ").ok());
  EXPECT_EQ(QueryInt4Scalar(s1_del.get(), "SELECT v FROM t1 WHERE id = 1"),
            100);

  ASSERT_TRUE(s_rc->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
  EXPECT_EQ(QueryInt4Scalar(s_rc.get(), "SELECT v FROM t1 WHERE id = 1"), 100);

  // `s2` creates `idx_t2_v` on `t2(v)` concurrently without blocking on any of
  // the `t1`-holding transactions, stamping `created_commit_ts > R`.
  ASSERT_TRUE(s2->Execute("CREATE INDEX idx_t2_v ON t2(v)").ok());
  const IndexCatalogEntry idx_meta =
      db->catalog()->GetIndex("public", "idx_t2_v").value();
  EXPECT_GT(idx_meta.created_commit_ts, 0u);

  // Older `REPEATABLE READ` snapshot `s1` MUST skip `idx_t2_v` (choosing
  // `SeqScan`, NOT `IndexScan`) and return the exact pre-index row.
  const std::string old_plan =
      ExplainText(s1.get(), "SELECT id, v, note FROM t2 WHERE v = 20");
  EXPECT_NE(old_plan.find("SeqScan"), std::string::npos) << old_plan;
  EXPECT_EQ(old_plan.find("IndexScan"), std::string::npos) << old_plan;
  EXPECT_EQ(old_plan.find("idx_t2_v"), std::string::npos) << old_plan;

  QueryResult old_rows =
      MustExecOne(s1.get(), "SELECT id, v, note FROM t2 WHERE v = 20");
  ASSERT_EQ(old_rows.rows.size(), 1u);
  EXPECT_EQ(old_rows.rows[0][0].GetInt4(), 2);
  EXPECT_EQ(old_rows.rows[0][1].GetInt4(), 20);
  EXPECT_EQ(old_rows.rows[0][2].GetText(), "r2");

  // Under true MVCC catalog snapshots, `s1`, `s1_upd`, and `s1_del` see the
  // pre-index `TableCatalogEntry` (without `idx_t2_v`), so any DML write
  // (`INSERT`, `UPDATE`, `DELETE`) targeting `t2` fails fast with `40001
  // SERIALIZATION_FAILURE` via `CheckTableWriteCompatible()` instead of writing
  // rows missing `idx_t2_v` index entries.
  {
    auto ins_res = s1->Execute("INSERT INTO t2 VALUES (4, 40, 'r4')");
    ASSERT_FALSE(ins_res.ok());
    EXPECT_EQ(ins_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    ASSERT_TRUE(s1->Execute("ROLLBACK").ok());
  }

  {
    auto upd_res = s1_upd->Execute("UPDATE t2 SET v = 22 WHERE id = 2");
    ASSERT_FALSE(upd_res.ok());
    EXPECT_EQ(upd_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    ASSERT_TRUE(s1_upd->Execute("ROLLBACK").ok());
    EXPECT_EQ(s1_upd->TransactionStatusChar(), 'I');
  }

  {
    auto del_res = s1_del->Execute("DELETE FROM t2 WHERE id = 3");
    ASSERT_FALSE(del_res.ok());
    EXPECT_EQ(del_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    ASSERT_TRUE(s1_del->Execute("ROLLBACK").ok());
    EXPECT_EQ(s1_del->TransactionStatusChar(), 'I');
  }

  // `READ COMMITTED` `s_rc` (started before `CREATE INDEX`) refreshes its
  // statement snapshot `read_ts_ >= created_commit_ts`, inserting `(4, 40)` and
  // updating row 2 (`v = 25`) cleanly while maintaining `idx_t2_v`.
  ASSERT_TRUE(s_rc->Execute("INSERT INTO t2 VALUES (4, 40, 'r4')").ok());
  ASSERT_TRUE(s_rc->Execute("UPDATE t2 SET v = 25 WHERE id = 2").ok());
  ASSERT_TRUE(s_rc->Execute("COMMIT").ok());

  // Fresh `s3` (`read_ts >= created_commit_ts`) uses `IndexScan` on `idx_t2_v`
  // and sees both `s_rc`'s updated row `(2, 25)` and newly inserted `(4, 40)`.
  const std::string fresh_plan =
      ExplainText(s3.get(), "SELECT id, v, note FROM t2 WHERE v = 25");
  EXPECT_NE(fresh_plan.find("IndexScan"), std::string::npos) << fresh_plan;
  EXPECT_NE(fresh_plan.find("idx_t2_v"), std::string::npos) << fresh_plan;
  EXPECT_EQ(QueryInt4Scalar(s3.get(), "SELECT id FROM t2 WHERE v = 25"), 2);
  EXPECT_EQ(QueryInt4Scalar(s3.get(), "SELECT id FROM t2 WHERE v = 40"), 4);
  EXPECT_TRUE(
      MustExecOne(s3.get(), "SELECT id FROM t2 WHERE v = 20").rows.empty());
}

// =============================================================================
// 5. Deferred Drop Watermark Gating, Crash Recovery & Physical Reclamation
// =============================================================================

TEST(TableMdlDeferredDropTest,
     DeferredDropWatermarkGatingCrashRecoveryAndPhysicalReclamation) {
  ScopedTempDir tmp("rocksql_p33_deferred_drop_gc_test");
  uint32_t t2_tid = 0;
  uint32_t idx_t2_v_iid = 0;
  std::string t2_table_prefix;
  std::string t2_index_prefix;

  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();
    auto obs = db->CreateSession();

    ASSERT_TRUE(
        s1->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s1->Execute("INSERT INTO t1 VALUES (1, 100)").ok());

    ASSERT_TRUE(
        s1->Execute("CREATE TABLE t2 (id INT PRIMARY KEY, v INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s1->Execute("CREATE INDEX idx_t2_v ON t2(v)").ok());
    ASSERT_TRUE(
        s1->Execute("INSERT INTO t2 VALUES (1, 10), (2, 20), (3, 30)").ok());

    t2_tid = db->catalog()->GetTable("public", "t2").value()->table_id;
    idx_t2_v_iid =
        db->catalog()->GetIndex("public", "idx_t2_v").value().index_id;
    t2_table_prefix = KeyCodec::EncodeTablePrefix(t2_tid);
    t2_index_prefix = KeyCodec::EncodeIndexPrefix(t2_tid, idx_t2_v_iid);
    ASSERT_EQ(CountDataKeysInPrefix(db->engine(), t2_table_prefix), 3);
    ASSERT_EQ(CountDataKeysInPrefix(db->engine(), t2_index_prefix), 3);

    // `T1` (`s1`) opens on `t1`, pinning `OldestActiveReadTs()` strictly below
    // the upcoming `DROP TABLE t2` `drop_ts` while leaving `t2` unlocked.
    ASSERT_TRUE(s1->Execute("BEGIN").ok());
    EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM t1 WHERE id = 1"), 100);

    // `T2` (`s2`) drops `t2` instantaneously (`gc_drop:<id>` written to
    // `cf_meta` with `drop_ts > OldestActiveReadTs()`, zero `cf_data`
    // `DeleteRange` emitted yet).
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(s2->Execute("DROP TABLE t2").ok());
    EXPECT_LT(std::chrono::steady_clock::now() - t0,
              std::chrono::milliseconds(2000));

    EXPECT_EQ(obs->Execute("SELECT * FROM t2").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
    EXPECT_EQ(CountMetaKeysWithPrefix(db->engine(), Catalog::kGcDropKeyPrefix),
              1);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t2_table_prefix), 3);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t2_index_prefix), 3);

    // Running `VACUUM` while `T1` holds an older snapshot (`safe_gc_ts <
    // drop_ts`) MUST retain both the `gc_drop:` entry and physical `cf_data`
    // SST keys so concurrent MVCC readers could never observe torn deletes.
    ASSERT_TRUE(obs->Execute("VACUUM").ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
    EXPECT_EQ(CountMetaKeysWithPrefix(db->engine(), Catalog::kGcDropKeyPrefix),
              1);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t2_table_prefix), 3);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t2_index_prefix), 3);
  }  // Simulates process restart/crash before GC after `T1` closes.

  // Reopen Database from disk: `Catalog::Load()` must recover the pending
  // deferred drop from `cf_meta["gc_drop:..."]` cleanly, and physical `cf_data`
  // keys still exist until `VACUUM` advances past `drop_ts`.
  {
    auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
    auto s = db->CreateSession();

    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
    EXPECT_EQ(CountMetaKeysWithPrefix(db->engine(), Catalog::kGcDropKeyPrefix),
              1);
    EXPECT_EQ(s->Execute("SELECT * FROM t2").status().sql_state(),
              SqlState::UNDEFINED_TABLE);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t2_table_prefix), 3);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t2_index_prefix), 3);

    // With no older active snapshot open, `VACUUM` reclaims the deferred drop
    // (`PendingDeferredDropCount() == 0`), deletes `cf_meta["gc_drop:..."]`,
    // and compacts away all physical `cf_data` table + index keys.
    ASSERT_TRUE(s->Execute("VACUUM").ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);
    EXPECT_EQ(CountMetaKeysWithPrefix(db->engine(), Catalog::kGcDropKeyPrefix),
              0);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t2_table_prefix), 0);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t2_index_prefix), 0);

    // Also verify transactional `DROP INDEX` enqueues a watermark-gated
    // deferred drop and reclaims cleanly once older snapshots finish.
    ASSERT_TRUE(
        s->Execute("CREATE TABLE t3 (id INT PRIMARY KEY, v INT NOT NULL)")
            .ok());
    ASSERT_TRUE(s->Execute("CREATE INDEX idx_t3_v ON t3(v)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO t3 VALUES (1, 10), (2, 20)").ok());
    const uint32_t t3_tid =
        db->catalog()->GetTable("public", "t3").value()->table_id;
    const uint32_t idx_t3_iid =
        db->catalog()->GetIndex("public", "idx_t3_v").value().index_id;
    const std::string t3_idx_prefix =
        KeyCodec::EncodeIndexPrefix(t3_tid, idx_t3_iid);
    ASSERT_EQ(CountDataKeysInPrefix(db->engine(), t3_idx_prefix), 2);

    auto s_pin = db->CreateSession();
    ASSERT_TRUE(s_pin->Execute("BEGIN").ok());
    EXPECT_EQ(QueryInt4Scalar(s_pin.get(), "SELECT v FROM t1 WHERE id = 1"),
              100);

    ASSERT_TRUE(s->Execute("BEGIN; DROP INDEX idx_t3_v; COMMIT;").ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
    ASSERT_TRUE(db->RunVacuum().ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 1u);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t3_idx_prefix), 2);

    ASSERT_TRUE(s_pin->Execute("COMMIT").ok());
    ASSERT_TRUE(db->RunVacuum().ok());
    EXPECT_EQ(db->catalog()->PendingDeferredDropCount(), 0u);
    EXPECT_EQ(CountDataKeysInPrefix(db->engine(), t3_idx_prefix), 0);
  }
}
