// =============================================================================
// tests/integration/serializable_ssi_test.cpp — SERIALIZABLE SSI Tests
// =============================================================================
//
// Embedded end-to-end integration tests for `SERIALIZABLE` Isolation
// Level (Serializable Snapshot Isolation — SSI):
//
//   1. Area 1 — Classic Write Skew (Doctor-on-Call):
//      Predicate-level `COUNT(*)` write skew AND disjoint-PK point-lookup
//      write skew (`WHERE id = 1` vs `WHERE id = 2`), verifying `40001`
//      (`SERIALIZATION_FAILURE`), session reset to `IDLE` (`'I'`), and
//      preservation of the domain invariant.
//   2. Area 2 — Fine-Grained Non-Conflict (Zero False Table-Level Aborts):
//      Concurrent `SERIALIZABLE` transactions touching disjoint PK point
//      lookups AND disjoint secondary-index ranges on the SAME table commit
//      cleanly without false aborts.
//   3. Area 3 — Phantom Write Skew Across All 4 Scan Paths:
//      (a) Empty PK point lookup (`WHERE id = 99`),
//      (b) PK range scan (`WHERE id BETWEEN 10 AND 20`),
//      (c) Secondary index range scan (`WHERE dept = 'eng'` verified as
//          `IndexScan` via `EXPLAIN`, while disjoint `'hr'` insert succeeds),
//      (d) Full `SeqScan` (`SELECT COUNT(*)`).
//   4. Area 4 — 3-Transaction Fekete Read-Only Anomaly:
//      Both commit orders (`T_ro` commits before `T2` -> `T2` fails `40001`;
//      `T2` commits before `T_ro` finishes reading -> `T_ro` fails `40001`),
//      plus non-conflicting early `READ ONLY` txn (`T_early.read_ts <
//      T3.commit_ts`) proving the `read_ts` optimization prevents false aborts.
//   5. Area 5 — `SERIALIZABLE READ ONLY DEFERRABLE`:
//      Blocks on first `SELECT` (not `BEGIN`/`SET TRANSACTION`) behind an active
//      RW `SERIALIZABLE` txn, unblocks cleanly on commit/rollback and runs
//      exempt (`safe_snapshot_exempt`), retries on unsafe RW commit
//      (`min_committed_out_ts <= S`), honors `statement_timeout` (`57014`) and
//      `pg_cancel_backend` (`57014`), skips blocking on lock-free admin views
//      (`pg_locks` / `pg_stat_activity`), works via Extended Query
//      (`Parse`/`Bind`/`ExecutePortal`), and preserves `DEFERRABLE` across
//      `ROLLBACK AND CHAIN` + restores `SET SESSION CHARACTERISTICS` on
//      `ROLLBACK TO SAVEPOINT`.
//   6. Area 6 — Savepoint SIRead Retention & `FOR UPDATE` in `SERIALIZABLE`:
//      `ROLLBACK TO SAVEPOINT` keeps SIRead locks so write skew still raises
//      `40001`, and `SELECT ... FOR UPDATE` in `SERIALIZABLE` waiting behind
//      a concurrent `UPDATE` immediately returns `40001` on commit (no EPQ).
//   7. Area 7 — Live `pg_catalog.pg_locks` `SIReadLock` & Escalation:
//      Verifies `'tuple'` vs `'relation'` `SIReadLock` rows joined with
//      `pg_class` & `pg_stat_activity`, `pid IS NULL` post-commit retained
//      locks, automatic pruning to 0 rows once overlapping `SERIALIZABLE` txns
//      finish, and escalation (`260` distinct PK point lookups collapsing down
//      to exactly 1 `'relation'` row).
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/ssi_manager.hpp"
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

QueryResult MustExecOne(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << sql << " failed: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
}

std::string ShowOne(Session* sess, std::string_view param) {
  QueryResult qr = MustExecOne(sess, std::string("SHOW ") + std::string(param));
  EXPECT_EQ(qr.command_tag, "SHOW");
  EXPECT_EQ(qr.columns.size(), 1u);
  EXPECT_EQ(qr.rows.size(), 1u);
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

int64_t QueryInt8Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt8();
}

int32_t QueryInt4Scalar(Session* sess, std::string_view sql) {
  QueryResult qr = MustExecOne(sess, sql);
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return -1;
  }
  return qr.rows[0][0].GetInt4();
}

// Polls lock-free `pg_catalog.pg_locks` until `target_pid` exposes at least one
// lock entry matching `(mode, granted)`.
bool WaitForLockEntry(Session* observer, uint32_t target_pid,
                      std::string_view mode, bool granted) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  std::string sql = "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                    std::to_string(target_pid) +
                    " AND granted = " + (granted ? "true" : "false");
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

// Polls `SsiManager::DeferrableWaiterCount()` until at least `min_waiters`
// `READ ONLY DEFERRABLE` sessions have entered `AcquireSafeSnapshot()`,
// pinned their candidate snapshot `S`, built `wait_set`, and slept on `cv`.
// This provides an exact happens-before guarantee with zero race against
// `ScopedStatementActivity` marking `pg_stat_activity.state = "active"`.
bool WaitForDeferrableWaiters(SsiManager* ssi_mgr, size_t min_waiters) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (ssi_mgr != nullptr && ssi_mgr->DeferrableWaiterCount() >= min_waiters) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

DbConfig MakeTestDbConfig(const std::filesystem::path& path) {
  DbConfig cfg;
  cfg.data_dir = path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  return cfg;
}

}  // namespace

// -----------------------------------------------------------------------------
// Area 1: Classic Write Skew (Doctor-on-Call)
// -----------------------------------------------------------------------------

TEST(SerializableSsiTest, Area1ClassicDoctorOnCallWriteSkew) {
  ScopedTempDir tmp("rocksql_ssi_area1_write_skew_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  MustExecOne(
      s1.get(),
      "CREATE TABLE doctors (id INT PRIMARY KEY, on_call BOOLEAN NOT NULL)");
  MustExecOne(s1.get(), "INSERT INTO doctors VALUES (1, true), (2, true)");

  // 1. Predicate-level Doctor-on-Call (`SELECT COUNT(*) WHERE on_call = true`):
  //    both sessions observe 2 doctors on call, then each takes a distinct
  //    doctor off call. First commits cleanly; second must fail at COMMIT with
  //    `40001` and reset to IDLE (`'I'`).
  {
    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_EQ(
        QueryInt8Scalar(s1.get(),
                        "SELECT COUNT(*) FROM doctors WHERE on_call = true"),
        2);
    EXPECT_EQ(
        QueryInt8Scalar(s2.get(),
                        "SELECT COUNT(*) FROM doctors WHERE on_call = true"),
        2);

    MustExecOne(s1.get(), "UPDATE doctors SET on_call = false WHERE id = 1");
    MustExecOne(s2.get(), "UPDATE doctors SET on_call = false WHERE id = 2");

    EXPECT_EQ(MustExecOne(s1.get(), "COMMIT").command_tag, "COMMIT");
    EXPECT_EQ(s1->TransactionStatusChar(), 'I');

    auto commit2 = s2->Execute("COMMIT");
    EXPECT_FALSE(commit2.ok());
    EXPECT_EQ(commit2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');

    // Domain invariant holds: exactly one doctor remains on call.
    EXPECT_EQ(
        QueryInt8Scalar(obs.get(),
                        "SELECT COUNT(*) FROM doctors WHERE on_call = true"),
        1);
  }

  // 2. Point-lookup Doctor-on-Call (`WHERE id = 1` & `WHERE id = 2` via PK
  //    point lookups, updating disjoint PKs): proves point SIRead locks also
  //    catch write skew without relying on a full-table scan.
  {
    MustExecOne(obs.get(), "UPDATE doctors SET on_call = true");

    const std::string plan =
        ExplainText(obs.get(), "SELECT on_call FROM doctors WHERE id = 1");
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;

    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_TRUE(
        MustExecOne(s1.get(), "SELECT on_call FROM doctors WHERE id = 1")
            .rows[0][0]
            .GetBool());
    EXPECT_TRUE(
        MustExecOne(s1.get(), "SELECT on_call FROM doctors WHERE id = 2")
            .rows[0][0]
            .GetBool());

    EXPECT_TRUE(
        MustExecOne(s2.get(), "SELECT on_call FROM doctors WHERE id = 1")
            .rows[0][0]
            .GetBool());
    EXPECT_TRUE(
        MustExecOne(s2.get(), "SELECT on_call FROM doctors WHERE id = 2")
            .rows[0][0]
            .GetBool());

    MustExecOne(s1.get(), "UPDATE doctors SET on_call = false WHERE id = 1");
    MustExecOne(s2.get(), "UPDATE doctors SET on_call = false WHERE id = 2");

    EXPECT_EQ(MustExecOne(s1.get(), "COMMIT").command_tag, "COMMIT");
    EXPECT_EQ(s1->TransactionStatusChar(), 'I');

    auto commit2 = s2->Execute("COMMIT");
    EXPECT_FALSE(commit2.ok());
    EXPECT_EQ(commit2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');

    EXPECT_EQ(
        QueryInt8Scalar(obs.get(),
                        "SELECT COUNT(*) FROM doctors WHERE on_call = true"),
        1);
  }

  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}

// -----------------------------------------------------------------------------
// Area 2: Fine-Grained Non-Conflict (Zero False Table-Level Aborts)
// -----------------------------------------------------------------------------

TEST(SerializableSsiTest, Area2FineGrainedNonConflictZeroFalseTableAborts) {
  ScopedTempDir tmp("rocksql_ssi_area2_nonconflict_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  MustExecOne(s1.get(),
              "CREATE TABLE emp ("
              "id INT PRIMARY KEY, "
              "dept TEXT NOT NULL, "
              "salary INT NOT NULL)");
  MustExecOne(s1.get(), "CREATE INDEX idx_dept ON emp (dept)");
  MustExecOne(s1.get(),
              "INSERT INTO emp VALUES "
              "(1, 'eng', 100), (2, 'sales', 200), (3, 'ops', 150)");

  // Confirm optimizer picks `IndexScan` for both PK point lookups and
  // secondary-index predicates on `idx_dept`.
  const std::string pk_plan =
      ExplainText(obs.get(), "SELECT salary FROM emp WHERE id = 1");
  EXPECT_NE(pk_plan.find("IndexScan"), std::string::npos) << pk_plan;

  const std::string idx_plan =
      ExplainText(obs.get(), "SELECT id, salary FROM emp WHERE dept = 'eng'");
  EXPECT_NE(idx_plan.find("IndexScan"), std::string::npos) << idx_plan;
  EXPECT_NE(idx_plan.find("idx_dept"), std::string::npos) << idx_plan;

  // (a) Disjoint PK point lookups + updates on the SAME table -> both commit!
  {
    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT salary FROM emp WHERE id = 1"),
              100);
    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT salary FROM emp WHERE id = 2"),
              200);

    MustExecOne(s1.get(), "UPDATE emp SET salary = salary + 10 WHERE id = 1");
    MustExecOne(s2.get(), "UPDATE emp SET salary = salary + 20 WHERE id = 2");

    EXPECT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_TRUE(s2->Execute("COMMIT").ok());
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT salary FROM emp WHERE id = 1"),
              110);
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT salary FROM emp WHERE id = 2"),
              220);
  }

  // (b) Disjoint secondary-index ranges (`dept = 'eng'` vs `dept = 'sales'`)
  //     with concurrent updates & inserts on the SAME index -> both commit!
  {
    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_EQ(QueryInt4Scalar(s1.get(),
                              "SELECT id, salary FROM emp WHERE dept = 'eng'"),
              1);
    EXPECT_EQ(QueryInt4Scalar(
                  s2.get(), "SELECT id, salary FROM emp WHERE dept = 'sales'"),
              2);

    MustExecOne(s1.get(),
                "UPDATE emp SET salary = salary + 50 WHERE dept = 'eng'");
    MustExecOne(s2.get(),
                "UPDATE emp SET salary = salary + 60 WHERE dept = 'sales'");
    MustExecOne(s2.get(), "INSERT INTO emp VALUES (4, 'sales', 250)");

    EXPECT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_TRUE(s2->Execute("COMMIT").ok());

    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT salary FROM emp WHERE id = 1"),
              160);
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT salary FROM emp WHERE id = 2"),
              280);
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT salary FROM emp WHERE id = 4"),
              250);
  }

  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}

// -----------------------------------------------------------------------------
// Area 3: Phantom Write Skew Across All 4 Scan Paths
// -----------------------------------------------------------------------------

TEST(SerializableSsiTest, Area3PhantomWriteSkewAcrossAllFourScanPaths) {
  ScopedTempDir tmp("rocksql_ssi_area3_phantoms_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  MustExecOne(s1.get(),
              "CREATE TABLE pt ("
              "id INT PRIMARY KEY, "
              "dept TEXT NOT NULL, "
              "v INT NOT NULL)");
  MustExecOne(s1.get(), "CREATE INDEX idx_pt_dept ON pt (dept)");
  MustExecOne(s1.get(), "INSERT INTO pt VALUES (1, 'init', 10)");

  // (a) Empty PK point lookup: T1 probes missing id=99 & inserts id=100;
  //     T2 probes missing id=100 & inserts id=99 -> second commit hits 40001.
  {
    const std::string plan =
        ExplainText(obs.get(), "SELECT v FROM pt WHERE id = 99");
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;

    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_TRUE(
        MustExecOne(s1.get(), "SELECT v FROM pt WHERE id = 99").rows.empty());
    EXPECT_TRUE(
        MustExecOne(s2.get(), "SELECT v FROM pt WHERE id = 100").rows.empty());

    MustExecOne(s1.get(), "INSERT INTO pt VALUES (100, 'init', 100)");
    MustExecOne(s2.get(), "INSERT INTO pt VALUES (99, 'init', 99)");

    EXPECT_TRUE(s1->Execute("COMMIT").ok());
    auto c2 = s2->Execute("COMMIT");
    EXPECT_FALSE(c2.ok());
    EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');
  }

  // (b) PK range scan: T1 scans BETWEEN 10 AND 20 & inserts id=35;
  //     T2 scans BETWEEN 30 AND 40 & inserts id=15 -> second commit hits 40001.
  {
    const std::string plan =
        ExplainText(obs.get(), "SELECT id FROM pt WHERE id BETWEEN 10 AND 20");
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;

    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_TRUE(
        MustExecOne(s1.get(), "SELECT id FROM pt WHERE id BETWEEN 10 AND 20")
            .rows.empty());
    EXPECT_TRUE(
        MustExecOne(s2.get(), "SELECT id FROM pt WHERE id BETWEEN 30 AND 40")
            .rows.empty());

    MustExecOne(s1.get(), "INSERT INTO pt VALUES (35, 'init', 35)");
    MustExecOne(s2.get(), "INSERT INTO pt VALUES (15, 'init', 15)");

    EXPECT_TRUE(s1->Execute("COMMIT").ok());
    auto c2 = s2->Execute("COMMIT");
    EXPECT_FALSE(c2.ok());
    EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');
  }

  // (c) Secondary index range scan: verified `IndexScan` via `EXPLAIN`.
  //     Mutual phantom (`'eng'` <-> `'sales'`) raises `40001`, while disjoint
  //     `dept = 'hr'` insert does NOT conflict and commits cleanly!
  {
    const std::string plan =
        ExplainText(obs.get(), "SELECT id FROM pt WHERE dept = 'eng'");
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_pt_dept"), std::string::npos) << plan;

    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_TRUE(MustExecOne(s1.get(), "SELECT id FROM pt WHERE dept = 'eng'")
                    .rows.empty());
    EXPECT_TRUE(MustExecOne(s2.get(), "SELECT id FROM pt WHERE dept = 'sales'")
                    .rows.empty());

    MustExecOne(s1.get(), "INSERT INTO pt VALUES (201, 'sales', 1)");
    MustExecOne(s2.get(), "INSERT INTO pt VALUES (202, 'eng', 2)");

    EXPECT_TRUE(s1->Execute("COMMIT").ok());
    auto c2 = s2->Execute("COMMIT");
    EXPECT_FALSE(c2.ok());
    EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');

    // Disjoint `dept = 'hr'` insert must NOT trigger a false conflict against
    // `dept = 'eng'` / `dept = 'sales'` scans on the same index.
    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_TRUE(MustExecOne(s1.get(), "SELECT id FROM pt WHERE dept = 'eng'")
                    .rows.empty());
    EXPECT_EQ(MustExecOne(s2.get(), "SELECT id FROM pt WHERE dept = 'sales'")
                  .rows.size(),
              1u);

    MustExecOne(s1.get(), "INSERT INTO pt VALUES (203, 'hr', 3)");
    MustExecOne(s2.get(), "INSERT INTO pt VALUES (204, 'hr', 4)");

    EXPECT_TRUE(s1->Execute("COMMIT").ok());
    EXPECT_TRUE(s2->Execute("COMMIT").ok());
  }

  // (d) Full `SeqScan`: both read `SELECT COUNT(*) FROM seq_tbl` and insert.
  {
    MustExecOne(s1.get(),
                "CREATE TABLE seq_tbl (id INT PRIMARY KEY, v INT NOT NULL)");
    MustExecOne(s1.get(), "INSERT INTO seq_tbl VALUES (1, 10)");

    const std::string plan =
        ExplainText(obs.get(), "SELECT COUNT(*) FROM seq_tbl");
    EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;

    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_EQ(QueryInt8Scalar(s1.get(), "SELECT COUNT(*) FROM seq_tbl"), 1);
    EXPECT_EQ(QueryInt8Scalar(s2.get(), "SELECT COUNT(*) FROM seq_tbl"), 1);

    MustExecOne(s1.get(), "INSERT INTO seq_tbl VALUES (101, 1)");
    MustExecOne(s2.get(), "INSERT INTO seq_tbl VALUES (102, 2)");

    EXPECT_TRUE(s1->Execute("COMMIT").ok());
    auto c2 = s2->Execute("COMMIT");
    EXPECT_FALSE(c2.ok());
    EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');
    EXPECT_EQ(QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM seq_tbl"), 2);
  }

  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}

// -----------------------------------------------------------------------------
// Area 4: 3-Transaction Fekete Read-Only Anomaly
// -----------------------------------------------------------------------------

TEST(SerializableSsiTest, Area4ThreeTxnFeketeReadOnlyAnomaly) {
  ScopedTempDir tmp("rocksql_ssi_area4_fekete_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s2 = db->CreateSession();
  auto s3 = db->CreateSession();
  auto s_ro = db->CreateSession();
  auto obs = db->CreateSession();

  MustExecOne(s2.get(),
              "CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT NULL)");
  MustExecOne(s2.get(), "INSERT INTO acct VALUES (1, 100), (2, 100)");

  // Case A: `T_ro` commits BEFORE `T2` -> `T2` must fail at `COMMIT` (`40001`).
  {
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s3.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    MustExecOne(s3.get(), "UPDATE acct SET bal = 200 WHERE id = 2");
    MustExecOne(s3.get(), "COMMIT");

    MustExecOne(s_ro.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY");
    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 1"),
              100);
    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 2"),
              200);
    EXPECT_TRUE(s_ro->Execute("COMMIT").ok());

    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT bal FROM acct WHERE id = 2"),
              100);
    MustExecOne(s2.get(), "UPDATE acct SET bal = 150 WHERE id = 1");

    auto c2 = s2->Execute("COMMIT");
    EXPECT_FALSE(c2.ok());
    EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'I');
  }

  // Case B: `T2` commits BEFORE `T_ro` finishes reading -> `T_ro` fails `40001`
  // immediately upon reading `id = 1`.
  {
    MustExecOne(obs.get(), "UPDATE acct SET bal = 100");

    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s3.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    MustExecOne(s3.get(), "UPDATE acct SET bal = 200 WHERE id = 2");
    MustExecOne(s3.get(), "COMMIT");

    MustExecOne(s_ro.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY");
    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 2"),
              200);

    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT bal FROM acct WHERE id = 2"),
              100);
    MustExecOne(s2.get(), "UPDATE acct SET bal = 150 WHERE id = 1");
    EXPECT_TRUE(s2->Execute("COMMIT").ok());

    auto ro_read1 = s_ro->Execute("SELECT bal FROM acct WHERE id = 1");
    EXPECT_FALSE(ro_read1.ok());
    EXPECT_EQ(ro_read1.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s_ro->TransactionStatusChar(), 'E');
    MustExecOne(s_ro.get(), "ROLLBACK");
  }

  // Case C: Non-conflicting early `READ ONLY` txn (`T_early.read_ts <
  // T3.commit_ts`): cannot observe `T3`, so BOTH `T_early` and `T2` commit!
  {
    MustExecOne(obs.get(), "UPDATE acct SET bal = 100");

    MustExecOne(s_ro.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s3.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 1"),
              100);
    EXPECT_EQ(QueryInt4Scalar(s_ro.get(), "SELECT bal FROM acct WHERE id = 2"),
              100);

    MustExecOne(s3.get(), "UPDATE acct SET bal = 200 WHERE id = 2");
    MustExecOne(s3.get(), "COMMIT");

    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT bal FROM acct WHERE id = 2"),
              100);
    MustExecOne(s2.get(), "UPDATE acct SET bal = 150 WHERE id = 1");

    EXPECT_TRUE(s2->Execute("COMMIT").ok());
    EXPECT_TRUE(s_ro->Execute("COMMIT").ok());
  }

  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}

// -----------------------------------------------------------------------------
// Area 5: `SERIALIZABLE READ ONLY DEFERRABLE`
// -----------------------------------------------------------------------------

TEST(SerializableSsiTest, Area5DeferrableSafeSnapshotRetryAndInterrupts) {
  ScopedTempDir tmp("rocksql_ssi_area5_deferrable_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s_rw = db->CreateSession();
  auto s3 = db->CreateSession();
  auto s_def = db->CreateSession();
  auto obs = db->CreateSession();

  MustExecOne(s_rw.get(),
              "CREATE TABLE acct (id INT PRIMARY KEY, bal INT NOT NULL)");
  MustExecOne(s_rw.get(), "INSERT INTO acct VALUES (1, 100), (2, 100)");

  // 1. `BEGIN` and `SET TRANSACTION` do NOT block; first `SELECT` blocks
  //    behind an active RW `SERIALIZABLE` txn, unblocks cleanly when RW
  //    commits, acquires an exempt safe snapshot (zero `SIReadLock`s), and
  //    avoids `40001` despite concurrent updates!
  {
    MustExecOne(s_rw.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    // Run a read/write so `s_rw` is visibly registered with `SIReadLock` in
    // `pg_locks` before starting the deferrable reader.
    EXPECT_EQ(QueryInt4Scalar(s_rw.get(), "SELECT bal FROM acct WHERE id = 1"),
              100);
    MustExecOne(s_rw.get(), "UPDATE acct SET bal = 120 WHERE id = 1");
    EXPECT_TRUE(
        WaitForLockEntry(obs.get(), s_rw->conn_id(), "SIReadLock", true));

    // `BEGIN` + `SET TRANSACTION` must return immediately without blocking.
    const auto t_begin = std::chrono::steady_clock::now();
    MustExecOne(s_def.get(), "BEGIN");
    MustExecOne(
        s_def.get(),
        "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE");
    EXPECT_LT(std::chrono::steady_clock::now() - t_begin,
              std::chrono::milliseconds(2000));
    EXPECT_EQ(ShowOne(s_def.get(), "transaction_isolation"), "serializable");
    EXPECT_EQ(ShowOne(s_def.get(), "transaction_read_only"), "on");
    EXPECT_EQ(ShowOne(s_def.get(), "transaction_deferrable"), "on");

    std::promise<Result<std::vector<QueryResult>>> def_promise;
    auto def_future = def_promise.get_future();
    std::thread def_thread([&]() {
      def_promise.set_value(
          s_def->Execute("SELECT id, bal FROM acct ORDER BY id"));
    });

    ASSERT_TRUE(WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));
    EXPECT_EQ(def_future.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    const auto t_unblock = std::chrono::steady_clock::now();
    MustExecOne(s_rw.get(), "COMMIT");

    auto def_res = def_future.get();
    def_thread.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t_unblock,
              std::chrono::milliseconds(2000));
    ASSERT_TRUE(def_res.ok()) << def_res.status().message();
    ASSERT_EQ(def_res.value()[0].rows.size(), 2u);
    // Because `s_rw` committed cleanly with zero outgoing `rw-antidependency`
    // conflicts, `s_def`'s original candidate snapshot `S` (taken before `s_rw`
    // committed) is already provably safe without retrying — so `s_def`
    // serializes strictly BEFORE `s_rw` and observes `100` (not `120`).
    EXPECT_EQ(def_res.value()[0].rows[0][1].GetInt4(), 100);
    EXPECT_EQ(def_res.value()[0].rows[1][1].GetInt4(), 100);

    // Exempt safe snapshot produces zero `SIReadLock` entries even while open,
    // and never receives `40001` when concurrent RW txns modify the same rows.
    EXPECT_EQ(
        QueryInt8Scalar(
            obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                           std::to_string(s_def->conn_id()) +
                           " AND mode = 'SIReadLock'"),
        0);

    MustExecOne(s_rw.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s_rw.get(), "UPDATE acct SET bal = 125 WHERE id = 1");
    MustExecOne(s_rw.get(), "COMMIT");

    EXPECT_EQ(QueryInt4Scalar(s_def.get(), "SELECT bal FROM acct WHERE id = 1"),
              100);
    EXPECT_TRUE(s_def->Execute("COMMIT").ok());
  }

  // 2. Unsafe-commit retry:
  //    `T3` commits `id = 2` (`100 -> 200`) at `ts = N+1` while `T2` (`read_ts
  //    = N`) already read `id = 2` (`T2 --rw--> T3`). `T_def` starts at `S =
  //    N+1` and waits on `T2`. `T2` updates `id = 1` (`125 -> 150`) and commits
  //    with `min_committed_out_ts <= S`. `T_def` retries cleanly, observes BOTH
  //    `150` and `200`, and commits without `40001`!
  {
    MustExecOne(obs.get(), "UPDATE acct SET bal = 100");

    // T2 starts (`read_ts = N`) and reads `id = 2`.
    MustExecOne(s_rw.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(QueryInt4Scalar(s_rw.get(), "SELECT bal FROM acct WHERE id = 2"),
              100);

    // T3 starts (`read_ts = N`), updates `id = 2` to `200`, and commits.
    MustExecOne(s3.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s3.get(), "UPDATE acct SET bal = 200 WHERE id = 2");
    MustExecOne(s3.get(), "COMMIT");

    // `T_def` begins at `S = N+1` (where `id = 1` is still `100`).
    MustExecOne(s_def.get(),
                "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE");
    std::promise<Result<std::vector<QueryResult>>> retry_promise;
    auto retry_future = retry_promise.get_future();
    std::thread retry_thread([&]() {
      retry_promise.set_value(
          s_def->Execute("SELECT id, bal FROM acct ORDER BY id"));
    });

    ASSERT_TRUE(WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));
    EXPECT_EQ(retry_future.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    // `T2` updates `id = 1` (`100 -> 150`) and commits -> unsafe commit forces
    // `T_def` to retry at `S = N+2`.
    MustExecOne(s_rw.get(), "UPDATE acct SET bal = 150 WHERE id = 1");
    const auto t_unblock = std::chrono::steady_clock::now();
    MustExecOne(s_rw.get(), "COMMIT");

    auto retry_res = retry_future.get();
    retry_thread.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t_unblock,
              std::chrono::milliseconds(2000));
    ASSERT_TRUE(retry_res.ok()) << retry_res.status().message();
    ASSERT_EQ(retry_res.value()[0].rows.size(), 2u);
    EXPECT_EQ(retry_res.value()[0].rows[0][1].GetInt4(), 150);
    EXPECT_EQ(retry_res.value()[0].rows[1][1].GetInt4(), 200);
    EXPECT_TRUE(s_def->Execute("COMMIT").ok());
  }

  // 3. Interruptibility (`statement_timeout` & `pg_cancel_backend` -> `57014`)
  //    AND lock-free admin bypass.
  {
    MustExecOne(s_rw.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(QueryInt4Scalar(s_rw.get(), "SELECT bal FROM acct WHERE id = 1"),
              150);

    // 3a. `statement_timeout = '60ms'` aborts waiting DEFERRABLE reader (`57014`).
    MustExecOne(s_def.get(), "SET statement_timeout = '60ms'");
    MustExecOne(s_def.get(),
                "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE");
    const auto t_to = std::chrono::steady_clock::now();
    auto to_res = s_def->Execute("SELECT bal FROM acct WHERE id = 1");
    EXPECT_LT(std::chrono::steady_clock::now() - t_to,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(to_res.ok());
    EXPECT_EQ(to_res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_EQ(s_def->TransactionStatusChar(), 'E');
    MustExecOne(s_def.get(), "ROLLBACK");
    MustExecOne(s_def.get(), "RESET statement_timeout");

    // 3b. `pg_cancel_backend()` aborts waiting DEFERRABLE reader (`57014`).
    MustExecOne(s_def.get(),
                "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE");
    std::promise<Result<std::vector<QueryResult>>> cancel_promise;
    auto cancel_future = cancel_promise.get_future();
    std::thread cancel_thread([&]() {
      cancel_promise.set_value(
          s_def->Execute("SELECT bal FROM acct WHERE id = 1"));
    });

    ASSERT_TRUE(WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));
    const auto t_cancel = std::chrono::steady_clock::now();
    EXPECT_TRUE(MustExecOne(obs.get(), "SELECT pg_cancel_backend(" +
                                           std::to_string(s_def->conn_id()) +
                                           ")")
                    .rows[0][0]
                    .GetBool());

    auto cancel_res = cancel_future.get();
    cancel_thread.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t_cancel,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(cancel_res.ok());
    EXPECT_EQ(cancel_res.status().sql_state(), SqlState::QUERY_CANCELED);
    EXPECT_EQ(s_def->TransactionStatusChar(), 'E');
    MustExecOne(s_def.get(), "ROLLBACK");

    // 3c. Lock-free admin bypass: session-default
    //     `SERIALIZABLE, READ ONLY, DEFERRABLE` must NOT block on autocommit
    //     `pg_catalog.pg_locks` / `pg_stat_activity`, while user-table
    //     autocommit SELECT still waits behind `s_rw`.
    MustExecOne(s_def.get(),
                "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL "
                "SERIALIZABLE, READ ONLY, DEFERRABLE");
    const auto t_admin = std::chrono::steady_clock::now();
    EXPECT_GE(QueryInt8Scalar(s_def.get(),
                              "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
              1);
    EXPECT_GE(
        QueryInt8Scalar(s_def.get(),
                        "SELECT COUNT(*) FROM pg_catalog.pg_stat_activity"),
        1);
    EXPECT_LT(std::chrono::steady_clock::now() - t_admin,
              std::chrono::milliseconds(2000));

    // User-table autocommit query under the same session defaults blocks until
    // `s_rw` finishes.
    std::promise<Result<std::vector<QueryResult>>> user_promise;
    auto user_future = user_promise.get_future();
    std::thread user_thread([&]() {
      user_promise.set_value(
          s_def->Execute("SELECT bal FROM acct WHERE id = 1"));
    });
    ASSERT_TRUE(WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));
    EXPECT_EQ(user_future.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    MustExecOne(s_rw.get(), "ROLLBACK");
    auto user_res = user_future.get();
    user_thread.join();
    ASSERT_TRUE(user_res.ok()) << user_res.status().message();
    EXPECT_EQ(user_res.value()[0].rows[0][0].GetInt4(), 150);

    MustExecOne(s_def.get(), "RESET ALL");
  }

  // 4. Extended Query (`Parse`/`Bind`/`ExecutePortal`) + `ROLLBACK AND CHAIN` +
  //    `SAVEPOINT` restoring `SET SESSION CHARACTERISTICS ... DEFERRABLE`.
  {
    MustExecOne(s_rw.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(QueryInt4Scalar(s_rw.get(), "SELECT bal FROM acct WHERE id = 1"),
              150);

    MustExecOne(s_def.get(),
                "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE");

    // `Parse` and `Bind` do not acquire a snapshot and must not block.
    ASSERT_TRUE(
        s_def->Parse("q_def", "SELECT bal FROM acct WHERE id = $1", {}).ok());
    ASSERT_TRUE(s_def->BindText("p_def", "q_def", {"1"}).ok());

    std::promise<Result<PortalExecuteResult>> portal_promise;
    auto portal_future = portal_promise.get_future();
    std::thread portal_thread(
        [&]() { portal_promise.set_value(s_def->ExecutePortal("p_def", 0)); });

    ASSERT_TRUE(WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));
    EXPECT_EQ(portal_future.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    MustExecOne(s_rw.get(), "COMMIT");

    auto portal_res = portal_future.get();
    portal_thread.join();
    ASSERT_TRUE(portal_res.ok()) << portal_res.status().message();
    ASSERT_EQ(portal_res.value().rows.size(), 1u);
    EXPECT_EQ(portal_res.value().rows[0][0].GetInt4(), 150);

    // `ROLLBACK AND CHAIN` preserves `SERIALIZABLE, READ ONLY, DEFERRABLE`.
    MustExecOne(s_def.get(), "ROLLBACK AND CHAIN");
    EXPECT_EQ(s_def->TransactionStatusChar(), 'T');
    EXPECT_EQ(ShowOne(s_def.get(), "transaction_isolation"), "serializable");
    EXPECT_EQ(ShowOne(s_def.get(), "transaction_read_only"), "on");
    EXPECT_EQ(ShowOne(s_def.get(), "transaction_deferrable"), "on");

    // `SAVEPOINT` rolls back `SET SESSION CHARACTERISTICS ... DEFERRABLE`.
    MustExecOne(s_def.get(), "SAVEPOINT sp_chars");
    MustExecOne(s_def.get(),
                "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL "
                "SERIALIZABLE, READ ONLY, DEFERRABLE");
    EXPECT_EQ(ShowOne(s_def.get(), "default_transaction_isolation"),
              "serializable");
    EXPECT_EQ(ShowOne(s_def.get(), "default_transaction_deferrable"), "on");

    MustExecOne(s_def.get(), "ROLLBACK TO SAVEPOINT sp_chars");
    EXPECT_EQ(ShowOne(s_def.get(), "default_transaction_isolation"),
              "repeatable read");
    EXPECT_EQ(ShowOne(s_def.get(), "default_transaction_deferrable"), "off");
    MustExecOne(s_def.get(), "ROLLBACK");
  }

  // 5. End-to-end `READ ONLY -> READ WRITE` pre-query upgrade
  //    inside `SERIALIZABLE` refreshes `read_ts_` so a txn skipped by a
  //    concurrent `DEFERRABLE` reader's `wait_set` cannot carry a stale
  //    snapshot), plus `EXPLAIN ANALYZE` blocking under `DEFERRABLE` and
  //    `pg_terminate_backend` (`57P01`) releasing `txn_schema_lock_` cleanly.
  {
    MustExecOne(obs.get(), "UPDATE acct SET bal = 100");

    // 5a. `s_rw` starts `SERIALIZABLE, READ ONLY` at `S_0` (skipped by `s_def`'s
    //     `wait_set`); `s3` commits `id = 2 -> 250` at `S_1`; `s_def` acquires
    //     safe snapshot at `S_1` immediately without waiting on `s_rw`. When
    //     `s_rw` then switches `SET TRANSACTION READ WRITE` before its first
    //     query, its `read_ts_` refreshes to `S_1` and observes `250` (not
    //     stale `100`), preventing an undetected `s_def --rw--> s_rw --rw--> s3`
    //     anomaly.
    MustExecOne(s_rw.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY");
    MustExecOne(s3.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s3.get(), "UPDATE acct SET bal = 250 WHERE id = 2");
    MustExecOne(s3.get(), "COMMIT");

    MustExecOne(s_def.get(),
                "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE");
    EXPECT_EQ(QueryInt4Scalar(s_def.get(), "SELECT bal FROM acct WHERE id = 2"),
              250);

    MustExecOne(s_rw.get(), "SET TRANSACTION READ WRITE");
    EXPECT_EQ(QueryInt4Scalar(s_rw.get(), "SELECT bal FROM acct WHERE id = 2"),
              250);
    MustExecOne(s_rw.get(), "UPDATE acct SET bal = 175 WHERE id = 1");
    MustExecOne(s_rw.get(), "COMMIT");
    MustExecOne(s_def.get(), "COMMIT");

    // 5b. `EXPLAIN ANALYZE SELECT ...` inside `SERIALIZABLE READ ONLY
    //     DEFERRABLE` blocks behind an active RW `SERIALIZABLE` txn until RW
    //     finishes (Spec Section 4.5 #3).
    MustExecOne(s_rw.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(QueryInt4Scalar(s_rw.get(), "SELECT bal FROM acct WHERE id = 1"),
              175);

    MustExecOne(s_def.get(),
                "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE");
    std::promise<Result<std::vector<QueryResult>>> exp_promise;
    auto exp_future = exp_promise.get_future();
    std::thread exp_thread([&]() {
      exp_promise.set_value(
          s_def->Execute("EXPLAIN ANALYZE SELECT bal FROM acct WHERE id = 1"));
    });

    ASSERT_TRUE(WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));
    EXPECT_EQ(exp_future.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    MustExecOne(s_rw.get(), "COMMIT");
    auto exp_res = exp_future.get();
    exp_thread.join();
    ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
    MustExecOne(s_def.get(), "COMMIT");

    // 5c. `pg_terminate_backend()` (`57P01`) interrupts a waiting `DEFERRABLE`
    //     session and immediately releases its `txn_schema_lock_` so DDL
    //     succeeds without blocking.
    auto victim = db->CreateSession();
    MustExecOne(s_rw.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(QueryInt4Scalar(s_rw.get(), "SELECT bal FROM acct WHERE id = 1"),
              175);

    MustExecOne(victim.get(),
                "BEGIN ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE");
    std::promise<Result<std::vector<QueryResult>>> term_promise;
    auto term_future = term_promise.get_future();
    std::thread term_thread([&]() {
      term_promise.set_value(
          victim->Execute("SELECT bal FROM acct WHERE id = 1"));
    });

    ASSERT_TRUE(WaitForDeferrableWaiters(db->txn_manager()->ssi_manager(), 1));
    EXPECT_TRUE(MustExecOne(obs.get(), "SELECT pg_terminate_backend(" +
                                           std::to_string(victim->conn_id()) +
                                           ")")
                    .rows[0][0]
                    .GetBool());

    auto term_res = term_future.get();
    term_thread.join();
    EXPECT_FALSE(term_res.ok());
    EXPECT_EQ(term_res.status().sql_state(), SqlState::ADMIN_SHUTDOWN);
    EXPECT_EQ(victim->TransactionStatusChar(), 'I');

    MustExecOne(s_rw.get(), "COMMIT");
    // Victim held zero MDL locks during safe-snapshot wait and cleaned up
    // cleanly upon `57P01`, so DDL on `acct` succeeds immediately.
    MustExecOne(obs.get(), "SET lock_timeout = '500ms'");
    MustExecOne(obs.get(), "CREATE INDEX idx_post_term ON acct(bal)");
    MustExecOne(obs.get(), "DROP INDEX idx_post_term");
    MustExecOne(obs.get(), "RESET lock_timeout");
  }

  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}

// -----------------------------------------------------------------------------
// Area 6: Savepoint SIRead Retention & `FOR UPDATE` in `SERIALIZABLE`
// -----------------------------------------------------------------------------

TEST(SerializableSsiTest, Area6SavepointSsiRetentionAndForUpdateNoEpq) {
  ScopedTempDir tmp("rocksql_ssi_area6_sp_for_update_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();
  auto obs = db->CreateSession();

  MustExecOne(s1.get(),
              "CREATE TABLE items (id INT PRIMARY KEY, v INT NOT NULL)");
  MustExecOne(s1.get(), "INSERT INTO items VALUES (1, 10), (2, 20)");

  // 1. Savepoint SIRead retention: `T1` reads `id = 1` inside `sp1`, runs
  //    `ROLLBACK TO sp1`, then updates `id = 2`. `T2` reads `id = 2`, updates
  //    `id = 1`, commits -> `T1` still fails `COMMIT` with `40001`!
  {
    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s1.get(), "SAVEPOINT sp1");
    EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM items WHERE id = 1"),
              10);
    MustExecOne(s1.get(), "ROLLBACK TO sp1");

    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT v FROM items WHERE id = 2"),
              20);
    MustExecOne(s2.get(), "UPDATE items SET v = 100 WHERE id = 1");

    MustExecOne(s1.get(), "UPDATE items SET v = 200 WHERE id = 2");

    EXPECT_TRUE(s2->Execute("COMMIT").ok());
    auto c1 = s1->Execute("COMMIT");
    EXPECT_FALSE(c1.ok());
    EXPECT_EQ(c1.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s1->TransactionStatusChar(), 'I');
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT v FROM items WHERE id = 1"),
              100);
    EXPECT_EQ(QueryInt4Scalar(obs.get(), "SELECT v FROM items WHERE id = 2"),
              20);
  }

  // 2. `SELECT ... FOR UPDATE` in `SERIALIZABLE` waiting behind another txn's
  //    `UPDATE` immediately raises `40001` once the holder commits (no EPQ).
  {
    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s1.get(), "UPDATE items SET v = 111 WHERE id = 1");

    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    std::promise<Result<std::vector<QueryResult>>> lock_promise;
    auto lock_future = lock_promise.get_future();
    std::thread lock_thread([&]() {
      lock_promise.set_value(
          s2->Execute("SELECT v FROM items WHERE id = 1 FOR UPDATE"));
    });

    ASSERT_TRUE(
        WaitForLockEntry(obs.get(), s2->conn_id(), "ExclusiveLock", false));

    const auto t_commit = std::chrono::steady_clock::now();
    MustExecOne(s1.get(), "COMMIT");

    auto lock_res = lock_future.get();
    lock_thread.join();
    EXPECT_LT(std::chrono::steady_clock::now() - t_commit,
              std::chrono::milliseconds(2000));
    EXPECT_FALSE(lock_res.ok());
    EXPECT_EQ(lock_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s2->TransactionStatusChar(), 'E');
    MustExecOne(s2.get(), "ROLLBACK");
  }

  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}

// -----------------------------------------------------------------------------
// Area 7: Live `pg_catalog.pg_locks` `SIReadLock` & Escalation
// -----------------------------------------------------------------------------

TEST(SerializableSsiTest, Area7LivePgLocksSiReadVisibilityAndEscalation) {
  ScopedTempDir tmp("rocksql_ssi_area7_pglocks_test");
  auto db = Database::Open(MakeTestDbConfig(tmp.path)).value();
  auto s1 = db->CreateSession(
      SessionInitInfo{/*conn_id=*/0, 0, "rocksql", "rocksql", "ssi_s1", ""});
  auto s2 = db->CreateSession(
      SessionInitInfo{/*conn_id=*/0, 0, "rocksql", "rocksql", "ssi_s2", ""});
  auto obs = db->CreateSession(
      SessionInitInfo{/*conn_id=*/0, 0, "rocksql", "rocksql", "ssi_obs", ""});

  MustExecOne(s1.get(),
              "CREATE TABLE esc_tbl (id INT PRIMARY KEY, v INT NOT NULL)");
  {
    std::string sql = "INSERT INTO esc_tbl VALUES ";
    for (int i = 1; i <= 261; ++i) {
      if (i > 1) {
        sql += ", ";
      }
      sql += "(" + std::to_string(i) + ", " + std::to_string(i * 10) + ")";
    }
    MustExecOne(s1.get(), sql);
  }

  MustExecOne(s1.get(),
              "CREATE TABLE other_tbl (id INT PRIMARY KEY, v INT NOT NULL)");
  MustExecOne(s1.get(), "INSERT INTO other_tbl VALUES (1, 10), (2, 20)");

  // 1. Point lookup shows `'tuple'`, `SIReadLock`, `granted = true`, `pid`,
  //    `waitstart IS NULL` joined with `pg_class` & `pg_stat_activity`.
  {
    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM esc_tbl WHERE id = 1"),
              10);

    QueryResult qr = MustExecOne(
        obs.get(),
        "SELECT l.locktype, c.relname, l.mode, l.granted, l.pid, "
        "       l.waitstart IS NULL, l.transactionid > 0, a.application_name, "
        "       a.state "
        "FROM pg_catalog.pg_locks l "
        "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
        "JOIN pg_catalog.pg_stat_activity a ON l.pid = a.pid "
        "WHERE l.pid = " +
            std::to_string(s1->conn_id()) + " AND l.mode = 'SIReadLock'");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "tuple");
    EXPECT_EQ(qr.rows[0][1].GetText(), "esc_tbl");
    EXPECT_EQ(qr.rows[0][2].GetText(), "SIReadLock");
    EXPECT_TRUE(qr.rows[0][3].GetBool());
    EXPECT_EQ(qr.rows[0][4].GetInt4(), static_cast<int32_t>(s1->conn_id()));
    EXPECT_TRUE(qr.rows[0][5].GetBool());
    EXPECT_TRUE(qr.rows[0][6].GetBool());
    EXPECT_EQ(qr.rows[0][7].GetText(), "ssi_s1");
    EXPECT_EQ(qr.rows[0][8].GetText(), "idle in transaction");

    // `SeqScan` on `other_tbl` shows `locktype = 'relation'`, `SIReadLock`.
    EXPECT_EQ(QueryInt8Scalar(s1.get(), "SELECT COUNT(*) FROM other_tbl"), 2);
    QueryResult qr_rel = MustExecOne(
        obs.get(),
        "SELECT l.locktype, l.mode, l.granted "
        "FROM pg_catalog.pg_locks l "
        "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
        "WHERE l.pid = " +
            std::to_string(s1->conn_id()) +
            " AND c.relname = 'other_tbl' AND l.mode = 'SIReadLock'");
    ASSERT_EQ(qr_rel.rows.size(), 1u);
    EXPECT_EQ(qr_rel.rows[0][0].GetText(), "relation");
    EXPECT_EQ(qr_rel.rows[0][1].GetText(), "SIReadLock");
    EXPECT_TRUE(qr_rel.rows[0][2].GetBool());

    MustExecOne(s1.get(), "ROLLBACK");
  }

  // 2. Range scan (`BETWEEN`) shows `'relation'`, and post-commit retained
  //    SIRead lock (while concurrent `s2` is open) shows `pid IS NULL` and
  //    vanishes (`COUNT(*) == 0`) as soon as `s2` ends!
  {
    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_EQ(MustExecOne(s1.get(),
                          "SELECT id FROM other_tbl WHERE id BETWEEN 1 AND 2")
                  .rows.size(),
              2u);
    // Commit a write on `esc_tbl` so `s1` advances `global_ts_` past
    // `s2.read_ts` while keeping `other_tbl` with strictly its single
    // `'relation'` `SIReadLock` entry from the range scan.
    MustExecOne(s1.get(), "UPDATE esc_tbl SET v = 15 WHERE id = 1");

    QueryResult before_commit =
        MustExecOne(obs.get(),
                    "SELECT l.locktype, l.mode, l.pid "
                    "FROM pg_catalog.pg_locks l "
                    "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
                    "WHERE c.relname = 'other_tbl' AND l.mode = 'SIReadLock'");
    ASSERT_EQ(before_commit.rows.size(), 1u);
    EXPECT_EQ(before_commit.rows[0][0].GetText(), "relation");
    EXPECT_EQ(before_commit.rows[0][1].GetText(), "SIReadLock");
    EXPECT_EQ(before_commit.rows[0][2].GetInt4(),
              static_cast<int32_t>(s1->conn_id()));

    MustExecOne(s1.get(), "COMMIT");

    QueryResult retained = MustExecOne(
        obs.get(),
        "SELECT l.locktype, l.mode, l.pid IS NULL, l.transactionid > 0, "
        "       l.granted "
        "FROM pg_catalog.pg_locks l "
        "JOIN pg_catalog.pg_class c ON l.relation = c.oid "
        "WHERE c.relname = 'other_tbl' AND l.mode = 'SIReadLock'");
    ASSERT_EQ(retained.rows.size(), 1u);
    EXPECT_EQ(retained.rows[0][0].GetText(), "relation");
    EXPECT_EQ(retained.rows[0][1].GetText(), "SIReadLock");
    EXPECT_TRUE(retained.rows[0][2].GetBool());
    EXPECT_TRUE(retained.rows[0][3].GetBool());
    EXPECT_TRUE(retained.rows[0][4].GetBool());

    MustExecOne(s2.get(), "COMMIT");
    EXPECT_EQ(
        QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
        0);
  }

  // 3. Escalation: 255 distinct PK point lookups produce 255 `'tuple'` rows
  //    and 0 `'relation'` rows; reaching 260 distinct PK point lookups
  //    collapses all `SIReadLock` rows on `esc_tbl` into exactly 1 `'relation'`
  //    row (`0` `'tuple'` rows) that covers unread key `id = 261`!
  {
    MustExecOne(obs.get(), "UPDATE esc_tbl SET v = 10 WHERE id = 1");
    const std::string pt_plan =
        ExplainText(obs.get(), "SELECT v FROM esc_tbl WHERE id = 1");
    EXPECT_NE(pt_plan.find("IndexScan"), std::string::npos) << pt_plan;

    MustExecOne(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    for (int i = 1; i <= 255; ++i) {
      EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM esc_tbl WHERE id = " +
                                              std::to_string(i)),
                i * 10);
    }

    EXPECT_EQ(
        QueryInt8Scalar(
            obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                           std::to_string(s1->conn_id()) +
                           " AND locktype = 'tuple' AND mode = 'SIReadLock'"),
        255);
    EXPECT_EQ(QueryInt8Scalar(
                  obs.get(),
                  "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                      std::to_string(s1->conn_id()) +
                      " AND locktype = 'relation' AND mode = 'SIReadLock'"),
              0);

    for (int i = 256; i <= 260; ++i) {
      EXPECT_EQ(QueryInt4Scalar(s1.get(), "SELECT v FROM esc_tbl WHERE id = " +
                                              std::to_string(i)),
                i * 10);
    }

    EXPECT_EQ(
        QueryInt8Scalar(
            obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                           std::to_string(s1->conn_id()) +
                           " AND locktype = 'tuple' AND mode = 'SIReadLock'"),
        0);
    EXPECT_EQ(QueryInt8Scalar(
                  obs.get(),
                  "SELECT COUNT(*) FROM pg_catalog.pg_locks WHERE pid = " +
                      std::to_string(s1->conn_id()) +
                      " AND locktype = 'relation' AND mode = 'SIReadLock'"),
              1);

    // Confirm the escalated relation lock catches a write skew cycle involving
    // unread row `id = 261`: `s2` reads `id = 1` and updates `id = 261`, while
    // `s1` (holding only the escalated relation lock) updates `id = 1`.
    MustExecOne(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(QueryInt4Scalar(s2.get(), "SELECT v FROM esc_tbl WHERE id = 1"),
              10);
    MustExecOne(s2.get(), "UPDATE esc_tbl SET v = 9999 WHERE id = 261");
    MustExecOne(s1.get(), "UPDATE esc_tbl SET v = 8888 WHERE id = 1");

    EXPECT_TRUE(s2->Execute("COMMIT").ok());
    auto c1 = s1->Execute("COMMIT");
    EXPECT_FALSE(c1.ok());
    EXPECT_EQ(c1.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(s1->TransactionStatusChar(), 'I');
  }

  EXPECT_EQ(
      QueryInt8Scalar(obs.get(), "SELECT COUNT(*) FROM pg_catalog.pg_locks"),
      0);
}
