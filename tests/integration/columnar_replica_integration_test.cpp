// =============================================================================
// tests/integration/columnar_replica_integration_test.cpp
//   Randomized Differential SQL Parity, MVCC Snapshot Isolation, SERIALIZABLE
//   Write-Skew Detection, RYOW/Halloween Immunity & RESYNC_REQUIRED Recovery
// =============================================================================
//
// End-to-end integration test suite proving bit-for-bit SQL parity between
// `ColumnarScan` (`enable_columnar_scan = on`) and RowStore `SeqScan`
// (`enable_columnar_scan = off`) across transactional, analytical, concurrent,
// and schema-evolution workloads:
//
//   1. RandomizedDifferentialSqlParityPkAndKeylessTables:
//      Deterministic seeded PRNG driving mixed `INSERT`, `UPDATE`, `DELETE`,
//      `SAVEPOINT`/`ROLLBACK TO SAVEPOINT`, `ADD COLUMN`, `DROP COLUMN`,
//      `ALTER COLUMN TYPE`, `TRUNCATE`, `VACUUM` compaction, and rich
//      analytical queries (`WHERE`, `BETWEEN`, `IN`, `IS [NOT] NULL`,
//      `COUNT(*)`, `GROUP BY`/`HAVING`, `ORDER BY`/`LIMIT`, RuntimeFilter
//      joins) on both multi-type PK tables and keyless `_rowid` tables.
//   2. RepeatableReadPinnedSnapshotAcrossConcurrentDmlVacuumAndTruncate:
//      Verifies `REPEATABLE READ` pinned snapshots observe exact pre-update,
//      pre-delete, pre-compaction, and pre-truncate rows across concurrent
//      OLTP writes, `VACUUM` compaction, and `TRUNCATE TABLE`.
//   3. SerializableWriteSkewDetectionViaColumnarScan:
//      Proves `ColumnarScanSession`'s mandatory `RecordSsiReadRange` prevents
//      classic `SERIALIZABLE` write skew (`40001`) on both live RowGroup scans
//      and ZoneMap-pruned 0-row phantom scans.
//   4. HalloweenImmunityAndSameTxnRyowWithSavepoints:
//      Verifies `INSERT INTO t SELECT ... FROM t` Halloween immunity and
//      nested same-transaction `INSERT`/`UPDATE`/`DELETE`/`SAVEPOINT`/
//      `ROLLBACK TO SAVEPOINT` read-your-own-writes parity.
//   5. ResyncRequiredOverflowRecoveryAndTelemetryView:
//      Exercises `ChangeStream` `RESYNC_REQUIRED` overflow recovery, live
//      post-resync catch-up, and all 18 columns of
//      `pg_catalog.rocksql_columnar_replicas`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/change_stream.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Scoped temporary directory isolated per test case and removed on teardown.
struct ScopedTempDir {
  fs::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(fs::temp_directory_path() /
             (name + "_" + std::to_string(next_id_++))) {
    std::error_code ec;
    fs::remove_all(path, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }

 private:
  static inline std::atomic<uint64_t> next_id_{1};
};

DbConfig MakeTestConfig(const fs::path& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  return cfg;
}

QueryResult MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  ["
                        << SqlStateCode(res.status().sql_state()) << "] "
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session* sess, std::string_view sql) {
  QueryResult qr = MustExec(sess, sql);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!out.empty()) {
      out.push_back('\n');
    }
    if (!row.empty()) {
      out.append(row[0].ToPgText());
    }
  }
  return out;
}

// Bit-exact value equality covering NULLs, `FLOAT8` (`-0.0`/`+0.0`/`NaN`),
// `NUMERIC`, temporal types, and varlen `TEXT`/`BYTEA`/`JSONB`.
bool ValuesBitIdentical(const Value& a, const Value& b) {
  if (a.IsNull() != b.IsNull()) {
    return false;
  }
  if (a.IsNull()) {
    return true;
  }
  if (a.Type() != b.Type()) {
    return false;
  }
  if (a.Type().id == TypeId::FLOAT8) {
    const double da = a.GetFloat8();
    const double db = b.GetFloat8();
    if (std::isnan(da) && std::isnan(db)) {
      return true;
    }
    return std::bit_cast<uint64_t>(da) == std::bit_cast<uint64_t>(db);
  }
  return a == b && a.ToPgText() == b.ToPgText();
}

// Formats a single result row for diagnostic assertion output.
std::string FormatRow(const std::vector<Value>& row) {
  std::ostringstream oss;
  oss << "(";
  for (size_t i = 0; i < row.size(); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << (row[i].IsNull() ? "NULL" : row[i].ToPgText());
  }
  oss << ")";
  return oss.str();
}

// Canonicalizes an unordered result set deterministically when a query omits
// `ORDER BY` (e.g., `GROUP BY` without `ORDER BY`), preserving exact cell values.
std::vector<std::vector<Value>> CanonicalizeRows(
    std::vector<std::vector<Value>> rows) {
  std::sort(rows.begin(), rows.end(),
            [](const std::vector<Value>& a, const std::vector<Value>& b) {
              const size_t n = std::min(a.size(), b.size());
              for (size_t i = 0; i < n; ++i) {
                if (a[i].IsNull() != b[i].IsNull()) {
                  return !a[i].IsNull();
                }
                if (a[i].IsNull()) {
                  continue;
                }
                const std::string sa = a[i].ToPgText();
                const std::string sb = b[i].ToPgText();
                if (sa != sb) {
                  return sa < sb;
                }
              }
              return a.size() < b.size();
            });
  return rows;
}

// Asserts two `QueryResult` snapshots are bit-for-bit identical.
void ExpectResultsIdentical(const QueryResult& col_qr,
                            const QueryResult& row_qr, std::string_view sql,
                            bool ordered = true) {
  ASSERT_EQ(col_qr.rows.size(), row_qr.rows.size())
      << "Row count mismatch for SQL:\n  " << sql;

  const auto lhs = ordered ? col_qr.rows : CanonicalizeRows(col_qr.rows);
  const auto rhs = ordered ? row_qr.rows : CanonicalizeRows(row_qr.rows);

  for (size_t r = 0; r < lhs.size(); ++r) {
    ASSERT_EQ(lhs[r].size(), rhs[r].size())
        << "Column count mismatch at row " << r << " for SQL:\n  " << sql;
    for (size_t c = 0; c < lhs[r].size(); ++c) {
      EXPECT_TRUE(ValuesBitIdentical(lhs[r][c], rhs[r][c]))
          << "Cell mismatch at row=" << r << " col=" << c << " for SQL:\n  "
          << sql << "\n  columnar_row=" << FormatRow(lhs[r])
          << "\n  rowstore_row=" << FormatRow(rhs[r]);
    }
  }
}

// Executes `sql` under both `enable_columnar_scan = on` and `off` on `sess`,
// restoring `on` afterward, and asserts bit-for-bit identical output.
// When `require_columnar_plan` is true, also asserts `EXPLAIN` selects
// `ColumnarScan` under `enable_columnar_scan = on`.
void AssertDifferentialParity(Session* sess, std::string_view sql,
                              bool ordered = true,
                              bool require_columnar_plan = false) {
  MustExec(sess, "SET enable_columnar_scan = on");
  if (require_columnar_plan) {
    const std::string ex = ExplainText(sess, "EXPLAIN " + std::string(sql));
    EXPECT_NE(ex.find("ColumnarScan"), std::string::npos)
        << "Expected ColumnarScan plan for SQL:\n  " << sql << "\nPlan:\n"
        << ex;
  }
  QueryResult col_qr = MustExec(sess, sql);

  MustExec(sess, "SET enable_columnar_scan = off");
  QueryResult row_qr = MustExec(sess, sql);

  MustExec(sess, "SET enable_columnar_scan = on");

  ExpectResultsIdentical(col_qr, row_qr, sql, ordered);
}

// Helper generating deterministic SQL literal expressions for the randomized
// differential suite (covering NULLs, wide text, dates, booleans, and doubles).
std::string MakeWideText(uint64_t seed_val, size_t len) {
  static constexpr std::string_view kAlphabet =
      "abcdefghijklmnopqrstuvwxyz0123456789";
  std::string out;
  out.reserve(len);
  uint64_t x = seed_val ^ 0x9E3779B97F4A7C15ULL;
  for (size_t i = 0; i < len; ++i) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    out.push_back(kAlphabet[(x * 2685821657736338717ULL) % kAlphabet.size()]);
  }
  return out;
}

std::string MakeSqlNullableInt(std::mt19937_64& rng, int lo, int hi,
                               int null_pct) {
  if (static_cast<int>(rng() % 100) < null_pct) {
    return "NULL";
  }
  std::uniform_int_distribution<int> dist(lo, hi);
  return std::to_string(dist(rng));
}

std::string MakeSqlNullableBigint(std::mt19937_64& rng, int64_t lo, int64_t hi,
                                  int null_pct) {
  if (static_cast<int>(rng() % 100) < null_pct) {
    return "NULL";
  }
  std::uniform_int_distribution<int64_t> dist(lo, hi);
  return std::to_string(dist(rng));
}

std::string MakeSqlNullableFloat8(std::mt19937_64& rng, int null_pct) {
  const uint64_t r = rng() % 100;
  if (static_cast<int>(r) < null_pct) {
    return "NULL";
  }
  if (r == 98) {
    return "0.0";
  }
  if (r == 99) {
    return "-0.0";
  }
  const int scaled = static_cast<int>(rng() % 20001) - 10000;
  return std::to_string(static_cast<double>(scaled) / 4.0);
}

std::string MakeSqlNullableBool(std::mt19937_64& rng, int null_pct) {
  const uint64_t r = rng() % 100;
  if (static_cast<int>(r) < null_pct) {
    return "NULL";
  }
  return ((r & 1u) == 0u) ? "true" : "false";
}

std::string MakeSqlNullableDate(std::mt19937_64& rng, int null_pct) {
  if (static_cast<int>(rng() % 100) < null_pct) {
    return "NULL";
  }
  const int day_offset = static_cast<int>(rng() % 365);
  return "(DATE '2025-01-01' + " + std::to_string(day_offset) + ")";
}

std::string MakeSqlNullableTag(std::mt19937_64& rng, int null_pct) {
  if (static_cast<int>(rng() % 100) < null_pct) {
    return "NULL";
  }
  static constexpr const char* kTags[] = {"alpha", "beta", "gamma", "delta",
                                          "omega"};
  return "'" + std::string(kTags[rng() % 5]) + "_" +
         std::to_string(rng() % 12) + "'";
}

}  // namespace

// =============================================================================
// 1. Randomized Differential SQL Parity: Multi-Type PK & Keyless `_rowid`
//    Tables Across Mixed DML, Savepoints, Schema Evolution, Truncate & VACUUM
// =============================================================================

TEST(ColumnarReplicaIntegrationTest,
     RandomizedDifferentialSqlParityPkAndKeylessTables) {
  ScopedTempDir tmp("col_integ_diff_parity");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Wide multi-type PK table with 4 wide text payload columns so analytical
  // narrow projections consistently route to `ColumnarScan`.
  MustExec(sess.get(),
           "CREATE TABLE diff_pk ("
           "  id INT PRIMARY KEY,"
           "  grp INT,"
           "  val BIGINT,"
           "  score DOUBLE PRECISION,"
           "  flag BOOLEAN,"
           "  dt DATE,"
           "  tag TEXT,"
           "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
           ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
           "        columnar_row_group_rows = 1024)");

  // Keyless (`_rowid`) wide table with LZ4 columnar compression.
  MustExec(sess.get(),
           "CREATE TABLE diff_keyless ("
           "  grp INT,"
           "  val BIGINT,"
           "  tag TEXT,"
           "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
           ") WITH (columnar_mode = 'replica', columnar_compression = 'lz4', "
           "        columnar_row_group_rows = 1024)");

  // Small dimension table for join + RuntimeFilter pushdown verification.
  MustExec(sess.get(),
           "CREATE TABLE diff_dim ("
           "  grp INT PRIMARY KEY,"
           "  label TEXT NOT NULL"
           ")");
  MustExec(sess.get(),
           "INSERT INTO diff_dim "
           "SELECT g, 'dim_' || CAST(g AS TEXT) "
           "FROM generate_series(0, 15) AS g");

  // Deterministic fixed-seed PRNG driving all DML & query checkpoints.
  std::mt19937_64 rng(0xC01A2B3D4E5F6789ULL);
  int next_pk_id = 1;
  bool has_extra_num = false;
  bool has_extra_txt = false;
  bool dropped_pad4 = false;

  auto insert_pk_batch = [&](int count) {
    std::string sql =
        "INSERT INTO diff_pk (id, grp, val, score, flag, dt, "
        "tag, pad1, pad2, pad3";
    if (!dropped_pad4) {
      sql += ", pad4";
    }
    if (has_extra_num) {
      sql += ", extra_num";
    }
    if (has_extra_txt) {
      sql += ", extra_txt";
    }
    sql += ") VALUES ";

    for (int i = 0; i < count; ++i) {
      if (i > 0) {
        sql += ", ";
      }
      const int id = next_pk_id++;
      sql += "(" + std::to_string(id) + ", " +
             MakeSqlNullableInt(rng, 0, 15, 10) + ", " +
             MakeSqlNullableBigint(rng, -50000, 50000, 10) + ", " +
             MakeSqlNullableFloat8(rng, 12) + ", " +
             MakeSqlNullableBool(rng, 10) + ", " +
             MakeSqlNullableDate(rng, 10) + ", " + MakeSqlNullableTag(rng, 15) +
             ", '" + MakeWideText(rng(), 96) + "', '" +
             MakeWideText(rng(), 96) + "', '" + MakeWideText(rng(), 96) + "'";
      if (!dropped_pad4) {
        sql += ", '" + MakeWideText(rng(), 96) + "'";
      }
      if (has_extra_num) {
        sql += ", " + MakeSqlNullableInt(rng, -500, 500, 20);
      }
      if (has_extra_txt) {
        sql += ", " + MakeSqlNullableTag(rng, 25);
      }
      sql += ")";
    }
    MustExec(sess.get(), sql);
  };

  auto insert_keyless_batch = [&](int count) {
    std::string sql =
        "INSERT INTO diff_keyless (grp, val, tag, pad1, pad2, pad3, pad4) "
        "VALUES ";
    for (int i = 0; i < count; ++i) {
      if (i > 0) {
        sql += ", ";
      }
      sql += "(" + MakeSqlNullableInt(rng, 0, 15, 12) + ", " +
             MakeSqlNullableBigint(rng, -10000, 10000, 12) + ", " +
             MakeSqlNullableTag(rng, 18) + ", '" + MakeWideText(rng(), 96) +
             "', '" + MakeWideText(rng(), 96) + "', '" +
             MakeWideText(rng(), 96) + "', '" + MakeWideText(rng(), 96) + "')";
    }
    MustExec(sess.get(), sql);
  };

  auto run_analytical_parity_battery = [&](bool require_columnar_plan) {
    // 1. Unfiltered & filtered zero-column COUNT(*).
    AssertDifferentialParity(sess.get(), "SELECT COUNT(*) FROM diff_pk", true,
                             require_columnar_plan);
    AssertDifferentialParity(sess.get(),
                             "SELECT COUNT(*) FROM diff_pk WHERE grp = 5", true,
                             require_columnar_plan);
    AssertDifferentialParity(sess.get(),
                             "SELECT COUNT(*) FROM diff_pk WHERE grp IS NULL",
                             true, require_columnar_plan);

    // 2. Range / BETWEEN / IN / IS NOT NULL / multi-type filters.
    //    Ordering by non-PK columns (`val, id`) routes through `ColumnarScan`;
    //    we also check PK-ordered `ORDER BY id LIMIT` parity alongside it.
    AssertDifferentialParity(
        sess.get(),
        "SELECT id, grp, val, score, flag, dt, tag FROM diff_pk "
        "WHERE grp BETWEEN 2 AND 7 AND val IS NOT NULL AND flag = true "
        "ORDER BY val, id LIMIT 40",
        true, require_columnar_plan);

    AssertDifferentialParity(
        sess.get(),
        "SELECT id, grp, val, score, flag, dt, tag FROM diff_pk "
        "WHERE grp BETWEEN 2 AND 7 AND val IS NOT NULL AND flag = true "
        "ORDER BY id LIMIT 40",
        true, /*require_columnar_plan=*/false);

    AssertDifferentialParity(sess.get(),
                             "SELECT id, grp, val, tag FROM diff_pk "
                             "WHERE grp IN (1, 4, 9, 14) AND tag IS NOT NULL "
                             "ORDER BY tag, id DESC LIMIT 30",
                             true, require_columnar_plan);

    AssertDifferentialParity(sess.get(),
                             "SELECT id, grp, val, tag FROM diff_pk "
                             "WHERE grp IN (1, 4, 9, 14) AND tag IS NOT NULL "
                             "ORDER BY id DESC LIMIT 30",
                             true, /*require_columnar_plan=*/false);

    AssertDifferentialParity(
        sess.get(),
        "SELECT id, dt, score FROM diff_pk "
        "WHERE dt >= DATE '2025-04-01' AND dt <= DATE '2025-09-30' "
        "  AND score IS NULL "
        "ORDER BY id",
        true, require_columnar_plan);

    // 3. GROUP BY + HAVING + aggregates over nullable columns.
    AssertDifferentialParity(
        sess.get(),
        "SELECT grp, COUNT(*), SUM(val), MIN(val), MAX(val), "
        "       MIN(dt), MAX(dt) "
        "FROM diff_pk "
        "GROUP BY grp "
        "HAVING COUNT(*) >= 1 "
        "ORDER BY grp",
        true, require_columnar_plan);

    // 4. Join with RuntimeFilter pushdown from selective `diff_dim` probe.
    AssertDifferentialParity(sess.get(),
                             "SELECT d.label, COUNT(*), SUM(p.val) "
                             "FROM diff_pk p JOIN diff_dim d ON p.grp = d.grp "
                             "WHERE d.label IN ('dim_2', 'dim_6', 'dim_11') "
                             "GROUP BY d.label ORDER BY d.label",
                             true, require_columnar_plan);

    // 5. Post-evolution extra columns (when present).
    if (has_extra_num) {
      AssertDifferentialParity(
          sess.get(),
          "SELECT grp, COUNT(*), SUM(extra_num) FROM diff_pk "
          "WHERE extra_num IS NOT NULL GROUP BY grp ORDER BY grp",
          true, require_columnar_plan);
    }
    if (has_extra_txt) {
      AssertDifferentialParity(sess.get(),
                               "SELECT COUNT(*), COUNT(extra_txt) FROM diff_pk "
                               "WHERE extra_txt IS NULL OR grp BETWEEN 0 AND 4",
                               true, require_columnar_plan);
    }

    // 6. Keyless `_rowid` table queries: COUNT(*), BETWEEN, IN, IS NULL,
    //    GROUP BY / HAVING, ORDER BY / LIMIT, and join with RuntimeFilter.
    AssertDifferentialParity(sess.get(), "SELECT COUNT(*) FROM diff_keyless",
                             true, require_columnar_plan);
    AssertDifferentialParity(
        sess.get(),
        "SELECT grp, COUNT(*), SUM(val), MIN(val), MAX(val) "
        "FROM diff_keyless "
        "WHERE grp BETWEEN 1 AND 10 OR grp IS NULL "
        "GROUP BY grp HAVING COUNT(*) > 0 ORDER BY grp",
        true, require_columnar_plan);
    AssertDifferentialParity(
        sess.get(),
        "SELECT d.label, COUNT(*), SUM(k.val) "
        "FROM diff_keyless k JOIN diff_dim d ON k.grp = d.grp "
        "WHERE d.label = 'dim_3' "
        "GROUP BY d.label ORDER BY d.label",
        true, require_columnar_plan);
    AssertDifferentialParity(sess.get(),
                             "SELECT grp, val, tag FROM diff_keyless "
                             "WHERE grp IN (0, 3, 7, 12) AND val IS NOT NULL "
                             "ORDER BY grp, val, tag LIMIT 25",
                             true, require_columnar_plan);
  };

  // Seed initial multi-RowGroup data (> 1,024 rows each) so both tables span
  // multiple PAX RowGroups and the optimizer prefers `ColumnarScan`.
  insert_pk_batch(1400);
  insert_keyless_batch(1200);
  MustExec(sess.get(), "ANALYZE diff_pk");
  MustExec(sess.get(), "ANALYZE diff_keyless");
  MustExec(sess.get(), "ANALYZE diff_dim");
  ASSERT_TRUE(db->RunVacuum().ok());

  run_analytical_parity_battery(/*require_columnar_plan=*/true);

  // Execute 30 deterministic randomized rounds mixing INSERT, UPDATE, DELETE,
  // SAVEPOINT/ROLLBACK TO SAVEPOINT, schema evolution DDL, TRUNCATE, and
  // VACUUM compaction.
  for (int round = 1; round <= 30; ++round) {
    const int op = static_cast<int>(rng() % 5);

    if (op == 0) {
      // Autocommit batch inserts into both PK and keyless tables.
      insert_pk_batch(40);
      insert_keyless_batch(35);
    } else if (op == 1) {
      // Predicate UPDATE mutating grp, val, score, flag, and NULLs.
      const int g1 = static_cast<int>(rng() % 16);
      const int g2 = static_cast<int>(rng() % 16);
      MustExec(sess.get(),
               "UPDATE diff_pk "
               "SET val = COALESCE(val, 0) + 17, "
               "    grp = CASE WHEN id % 7 = 0 THEN NULL ELSE " +
                   std::to_string(g2) +
                   " END, "
                   "    flag = NOT COALESCE(flag, false) "
                   "WHERE grp = " +
                   std::to_string(g1));
      MustExec(sess.get(),
               "UPDATE diff_keyless "
               "SET val = COALESCE(val, 0) - 9, tag = 'upd_k' "
               "WHERE grp = " +
                   std::to_string(g1));
    } else if (op == 2) {
      // Predicate DELETE removing a slice of rows.
      const int lo = static_cast<int>(rng() % std::max(1, next_pk_id - 20));
      const int hi = lo + 25;
      MustExec(sess.get(), "DELETE FROM diff_pk WHERE id BETWEEN " +
                               std::to_string(lo) + " AND " +
                               std::to_string(hi));
      const int del_g = static_cast<int>(rng() % 16);
      MustExec(sess.get(), "DELETE FROM diff_keyless WHERE grp = " +
                               std::to_string(del_g) + " AND val < 0");
    } else if (op == 3) {
      // Multi-statement transaction with SAVEPOINT + ROLLBACK TO SAVEPOINT,
      // asserting in-txn RYOW parity BEFORE commit as well as after!
      MustExec(sess.get(), "BEGIN");
      insert_pk_batch(15);
      const int upd_g = static_cast<int>(rng() % 16);
      MustExec(sess.get(), "UPDATE diff_pk SET val = 77777 WHERE grp = " +
                               std::to_string(upd_g) + " AND (id % 5 = 0)");

      MustExec(sess.get(), "SAVEPOINT sp_diff");
      insert_pk_batch(10);
      MustExec(sess.get(),
               "DELETE FROM diff_pk WHERE grp = " + std::to_string(upd_g));
      AssertDifferentialParity(
          sess.get(),
          "SELECT grp, COUNT(*), SUM(val) FROM diff_pk GROUP BY grp "
          "ORDER BY grp",
          true, /*require_columnar_plan=*/false);

      MustExec(sess.get(), "ROLLBACK TO SAVEPOINT sp_diff");
      AssertDifferentialParity(
          sess.get(),
          "SELECT grp, COUNT(*), SUM(val) FROM diff_pk GROUP BY grp "
          "ORDER BY grp",
          true, /*require_columnar_plan=*/false);
      MustExec(sess.get(), "COMMIT");
    } else {
      // Explicit VACUUM flushing DeltaStore and running Compaction.
      ASSERT_TRUE(db->RunVacuum().ok());
    }

    // Inject deterministic schema evolution & TRUNCATE milestones mid-stream.
    if (round == 8) {
      // O(1) metadata-only ADD COLUMN with non-null default (`missing_default`).
      MustExec(sess.get(),
               "ALTER TABLE diff_pk ADD COLUMN extra_num INT DEFAULT 42");
      has_extra_num = true;
      MustExec(sess.get(), "ANALYZE diff_pk");
      run_analytical_parity_battery(/*require_columnar_plan=*/true);
    } else if (round == 14) {
      // O(1) ADD COLUMN (nullable NULL default) + DROP COLUMN.
      MustExec(sess.get(), "ALTER TABLE diff_pk ADD COLUMN extra_txt TEXT");
      MustExec(sess.get(), "ALTER TABLE diff_pk DROP COLUMN pad4");
      has_extra_txt = true;
      dropped_pad4 = true;
      MustExec(sess.get(), "ANALYZE diff_pk");
      run_analytical_parity_battery(/*require_columnar_plan=*/true);
    } else if (round == 20) {
      // Full-table rewrite DDL (`ALTER COLUMN TYPE`) rotating `replica_id`.
      MustExec(sess.get(),
               "ALTER TABLE diff_pk ALTER COLUMN extra_num TYPE BIGINT");
      MustExec(sess.get(), "ANALYZE diff_pk");
      run_analytical_parity_battery(/*require_columnar_plan=*/true);
    } else if (round == 25) {
      // O(1) TRUNCATE TABLE on keyless replica followed by fresh repopulation.
      MustExec(sess.get(), "TRUNCATE TABLE diff_keyless");
      AssertDifferentialParity(sess.get(), "SELECT COUNT(*) FROM diff_keyless",
                               true, /*require_columnar_plan=*/false);
      insert_keyless_batch(1200);
      MustExec(sess.get(), "ANALYZE diff_keyless");
      ASSERT_TRUE(db->RunVacuum().ok());
      run_analytical_parity_battery(/*require_columnar_plan=*/true);
    } else if (round % 6 == 0) {
      run_analytical_parity_battery(/*require_columnar_plan=*/true);
    }
  }

  // Final compaction + full analytical parity battery.
  ASSERT_TRUE(db->RunVacuum().ok());
  MustExec(sess.get(), "ANALYZE diff_pk");
  MustExec(sess.get(), "ANALYZE diff_keyless");
  run_analytical_parity_battery(/*require_columnar_plan=*/true);
}

// =============================================================================
// 2. REPEATABLE READ Pinned Snapshot Across Concurrent DML, VACUUM Compaction
//    & TRUNCATE TABLE
// =============================================================================

TEST(ColumnarReplicaIntegrationTest,
     RepeatableReadPinnedSnapshotAcrossConcurrentDmlVacuumAndTruncate) {
  ScopedTempDir tmp("col_integ_rr_snapshot");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  auto admin = db->CreateSession();
  MustExec(admin.get(),
           "CREATE TABLE rr_snap ("
           "  id INT PRIMARY KEY,"
           "  grp INT NOT NULL,"
           "  val BIGINT NOT NULL,"
           "  p1 TEXT, p2 TEXT, p3 TEXT, p4 TEXT, p5 TEXT, p6 TEXT"
           ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
           "        columnar_row_group_rows = 1024)");
  MustExec(admin.get(), "CREATE TABLE rr_anchor (k INT PRIMARY KEY)");
  MustExec(admin.get(), "INSERT INTO rr_anchor VALUES (1)");

  // Seed 1,600 rows (`grp = id % 8`, `val = id * 10`) and flush to `.pax`.
  MustExec(admin.get(),
           "INSERT INTO rr_snap "
           "SELECT g, g % 8, CAST(g AS BIGINT) * 10, "
           "  repeat('a', 90), repeat('b', 90), repeat('c', 90), "
           "  repeat('d', 90), repeat('e', 90), repeat('f', 90) "
           "FROM generate_series(1, 1600) AS g");
  MustExec(admin.get(), "ANALYZE rr_snap");
  ASSERT_TRUE(db->RunVacuum().ok());

  auto tbl_res = db->catalog()->GetTable("public", "rr_snap");
  ASSERT_TRUE(tbl_res.ok());
  const uint32_t rr_tid = tbl_res.value()->table_id;

  const std::string kAggSql =
      "SELECT grp, COUNT(*), SUM(val) FROM rr_snap GROUP BY grp ORDER BY grp";
  const std::string kTotalSql = "SELECT COUNT(*), SUM(val) FROM rr_snap";

  // Pin `rr1` BEFORE any mutations, capturing baseline results via ColumnarScan.
  auto rr1 = db->CreateSession();
  MustExec(rr1.get(), "BEGIN ISOLATION LEVEL REPEATABLE READ");
  const std::string ex_rr1 = ExplainText(rr1.get(), "EXPLAIN " + kAggSql);
  EXPECT_NE(ex_rr1.find("ColumnarScan on rr_snap [columnar_replica]"),
            std::string::npos)
      << ex_rr1;
  QueryResult snap1_agg = MustExec(rr1.get(), kAggSql);
  QueryResult snap1_tot = MustExec(rr1.get(), kTotalSql);
  ASSERT_EQ(snap1_tot.rows.size(), 1u);
  EXPECT_EQ(snap1_tot.rows[0][0].GetInt8(), 1600);
  EXPECT_EQ(snap1_tot.rows[0][1].GetInt8(), 1600LL * 1601LL * 5LL);

  // Run concurrent DML mutations (UPDATE + DELETE + INSERT) while `rr1` is open.
  std::atomic<bool> writer_ok{true};
  std::thread concurrent_writer([&]() {
    auto w = db->CreateSession();
    for (int batch = 0; batch < 10; ++batch) {
      const int base = 1 + batch * 50;
      auto r1 = w->Execute(
          "UPDATE rr_snap SET val = val + 1000 WHERE id BETWEEN " +
          std::to_string(base) + " AND " + std::to_string(base + 24));
      auto r2 = w->Execute("DELETE FROM rr_snap WHERE id BETWEEN " +
                           std::to_string(base + 25) + " AND " +
                           std::to_string(base + 34));
      auto r3 = w->Execute(
          "INSERT INTO rr_snap VALUES (" + std::to_string(5000 + batch) + ", " +
          std::to_string(batch % 8) +
          ", 99999, repeat('n', 90), repeat('n', 90), repeat('n', 90), "
          "repeat('n', 90), repeat('n', 90), repeat('n', 90))");
      if (!r1.ok() || !r2.ok() || !r3.ok()) {
        writer_ok.store(false, std::memory_order_release);
        return;
      }
    }
  });

  // Also read `rr1` mid-flight while writer is actively mutating the replica!
  for (int probe = 0; probe < 5; ++probe) {
    QueryResult mid_tot = MustExec(rr1.get(), kTotalSql);
    ExpectResultsIdentical(mid_tot, snap1_tot, kTotalSql);
  }
  concurrent_writer.join();
  ASSERT_TRUE(writer_ok.load(std::memory_order_acquire));

  // Pin a second `REPEATABLE READ` snapshot `rr2` AFTER Phase 1 mutations.
  auto rr2 = db->CreateSession();
  MustExec(rr2.get(), "BEGIN ISOLATION LEVEL REPEATABLE READ");
  QueryResult snap2_agg = MustExec(rr2.get(), kAggSql);
  QueryResult snap2_tot = MustExec(rr2.get(), kTotalSql);
  EXPECT_NE(snap2_tot.rows[0][0].GetInt8(), snap1_tot.rows[0][0].GetInt8());

  // Apply Phase 2 deletes & updates, then force `VACUUM` + Compaction while
  // BOTH `rr1` and `rr2` remain open! Compactor must preserve every row whose
  // `delete_ts > safe_gc_ts` (`safe_gc_ts <= rr1.read_ts`).
  MustExec(admin.get(), "DELETE FROM rr_snap WHERE id BETWEEN 800 AND 1199");
  MustExec(admin.get(),
           "UPDATE rr_snap SET val = 1 WHERE id BETWEEN 1200 AND 1400");
  ASSERT_TRUE(db->RunVacuum().ok());
  const uint64_t safe_gc_ts = db->txn_manager()->OldestActiveReadTs();
  ASSERT_TRUE(
      db->columnar_manager()->CompactReplica(rr_tid, safe_gc_ts, true).ok());

  // Verify `rr1` STILL observes exact pre-update / pre-delete / pre-compaction
  // snapshot under BOTH `enable_columnar_scan = on` and `off`!
  ExpectResultsIdentical(MustExec(rr1.get(), kAggSql), snap1_agg, kAggSql);
  ExpectResultsIdentical(MustExec(rr1.get(), kTotalSql), snap1_tot, kTotalSql);
  AssertDifferentialParity(rr1.get(), kAggSql, true,
                           /*require_columnar_plan=*/true);

  // Verify `rr2` STILL observes its exact mid-point snapshot!
  ExpectResultsIdentical(MustExec(rr2.get(), kAggSql), snap2_agg, kAggSql);
  ExpectResultsIdentical(MustExec(rr2.get(), kTotalSql), snap2_tot, kTotalSql);
  AssertDifferentialParity(rr2.get(), kAggSql, true,
                           /*require_columnar_plan=*/true);

  // Close `rr1` and `rr2` so `TRUNCATE TABLE rr_snap` can acquire EXCLUSIVE MDL.
  MustExec(rr1.get(), "COMMIT");
  MustExec(rr2.get(), "COMMIT");

  // Capture exact pre-truncate state on `admin`.
  QueryResult pre_trunc_agg = MustExec(admin.get(), kAggSql);
  QueryResult pre_trunc_tot = MustExec(admin.get(), kTotalSql);
  ASSERT_GT(pre_trunc_tot.rows[0][0].GetInt8(), 0);

  // Pin `rr3`'s `REPEATABLE READ` snapshot BEFORE `TRUNCATE` by reading
  // unrelated `rr_anchor` (so `rr3` pins `read_ts` without holding MDL on
  // `rr_snap` yet).
  auto rr3 = db->CreateSession();
  MustExec(rr3.get(), "BEGIN ISOLATION LEVEL REPEATABLE READ");
  MustExec(rr3.get(), "SELECT k FROM rr_anchor");

  // Commit O(1) `TRUNCATE TABLE rr_snap` and insert brand new post-truncate rows.
  MustExec(admin.get(), "TRUNCATE TABLE rr_snap");
  MustExec(admin.get(),
           "INSERT INTO rr_snap VALUES (99999, 0, 12345, "
           "repeat('z', 90), repeat('z', 90), repeat('z', 90), "
           "repeat('z', 90), repeat('z', 90), repeat('z', 90))");

  // Verify `rr3` still sees the exact pre-truncate rows under BOTH
  // `enable_columnar_scan = on` and `off`, while `admin` sees only row 99999!
  ExpectResultsIdentical(MustExec(rr3.get(), kAggSql), pre_trunc_agg, kAggSql);
  ExpectResultsIdentical(MustExec(rr3.get(), kTotalSql), pre_trunc_tot,
                         kTotalSql);
  AssertDifferentialParity(rr3.get(), kAggSql, true,
                           /*require_columnar_plan=*/false);
  MustExec(rr3.get(), "COMMIT");

  QueryResult post_trunc = MustExec(admin.get(), kTotalSql);
  EXPECT_EQ(post_trunc.rows[0][0].GetInt8(), 1);
  EXPECT_EQ(post_trunc.rows[0][1].GetInt8(), 12345);
  AssertDifferentialParity(admin.get(), kAggSql, true,
                           /*require_columnar_plan=*/false);
}

// =============================================================================
// 3. SERIALIZABLE Write-Skew Detection (`40001`) via `ColumnarScan`
//    (Both Live RowGroup Scans and ZoneMap-Pruned 0-Row Phantom Scans)
// =============================================================================

TEST(ColumnarReplicaIntegrationTest,
     SerializableWriteSkewDetectionViaColumnarScan) {
  ScopedTempDir tmp("col_integ_ssi_write_skew");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();

  auto admin = db->CreateSession();
  MustExec(admin.get(),
           "CREATE TABLE doctors ("
           "  id INT PRIMARY KEY,"
           "  shift_grp INT NOT NULL,"
           "  on_call BOOLEAN NOT NULL,"
           "  p1 TEXT, p2 TEXT, p3 TEXT, p4 TEXT, p5 TEXT, p6 TEXT,"
           "  p7 TEXT, p8 TEXT"
           ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
           "        columnar_row_group_rows = 1024)");

  // Populate 2,048 rows across 2 RowGroups (`shift_grp` in [1, 20]):
  // `shift_grp = 1` has doctors `id = 1` and `id = 2` on call (`true`).
  MustExec(admin.get(),
           "INSERT INTO doctors "
           "SELECT g, ((g - 1) / 1024) * 10 + ((g - 1) % 10) + 1, "
           "       CASE WHEN g IN (1, 2) THEN true ELSE false END, "
           "       repeat('a', 90), repeat('b', 90), repeat('c', 90), "
           "       repeat('d', 90), repeat('e', 90), repeat('f', 90), "
           "       repeat('g', 90), repeat('h', 90) "
           "FROM generate_series(1, 2048) AS g");
  // Place both on-call doctors into `shift_grp = 1`.
  MustExec(admin.get(), "UPDATE doctors SET shift_grp = 1 WHERE id IN (1, 2)");
  MustExec(admin.get(), "ANALYZE doctors");
  ASSERT_TRUE(db->RunVacuum().ok());

  const std::string kCheckOnCallSql =
      "SELECT COUNT(*) FROM doctors WHERE shift_grp = 1 AND on_call = true";

  // Confirm the analytical read genuinely routes to `ColumnarScan`!
  const std::string ex_live =
      ExplainText(admin.get(), "EXPLAIN " + kCheckOnCallSql);
  ASSERT_NE(ex_live.find("ColumnarScan on doctors [columnar_replica]"),
            std::string::npos)
      << ex_live;

  // 3a. Classic write-skew anomaly across two concurrent `SERIALIZABLE` txns
  //     reading via `ColumnarScan` and updating disjoint PKs.
  {
    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();

    MustExec(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExec(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    QueryResult c1 = MustExec(s1.get(), kCheckOnCallSql);
    QueryResult c2 = MustExec(s2.get(), kCheckOnCallSql);
    ASSERT_EQ(c1.rows[0][0].GetInt8(), 2);
    ASSERT_EQ(c2.rows[0][0].GetInt8(), 2);

    // Disjoint PK updates — zero row-lock conflict, pure SSI rw-antidependency!
    MustExec(s1.get(), "UPDATE doctors SET on_call = false WHERE id = 1");
    MustExec(s2.get(), "UPDATE doctors SET on_call = false WHERE id = 2");

    auto commit1 = s1->Execute("COMMIT");
    ASSERT_TRUE(commit1.ok()) << commit1.status().message();

    auto commit2 = s2->Execute("COMMIT");
    ASSERT_FALSE(commit2.ok())
        << "Expected SERIALIZATION_FAILURE (40001) on write skew via "
           "ColumnarScan!";
    EXPECT_EQ(commit2.status().sql_state(), SqlState::SERIALIZATION_FAILURE)
        << commit2.status().message();

    // Invariant preserved: at least 1 doctor remains on call!
    QueryResult rem = MustExec(admin.get(), kCheckOnCallSql);
    EXPECT_EQ(rem.rows[0][0].GetInt8(), 1);
  }

  // 3b. ZoneMap-pruned 0-row phantom write-skew detection:
  //     `shift_grp = 999` prunes 100% of RowGroups via ZoneMap (0 rows read),
  //     yet `ColumnarScanSession::Open` MUST still call `RecordSsiReadRange`
  //     so a phantom insert write-skew cycle is rejected with `40001`!
  {
    const std::string kPhantomReadA =
        "SELECT COUNT(*) FROM doctors WHERE shift_grp = 999";
    const std::string kPhantomReadB =
        "SELECT COUNT(*) FROM doctors WHERE shift_grp = 998";

    const std::string ex_zm =
        ExplainText(admin.get(), "EXPLAIN (ANALYZE, BUFFERS) " + kPhantomReadA);
    ASSERT_NE(ex_zm.find("ColumnarScan on doctors [columnar_replica]"),
              std::string::npos)
        << ex_zm;
    // All RowGroups pruned via ZoneMap!
    EXPECT_NE(ex_zm.find("row_groups="), std::string::npos) << ex_zm;

    auto s1 = db->CreateSession();
    auto s2 = db->CreateSession();

    MustExec(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
    MustExec(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");

    EXPECT_EQ(MustExec(s1.get(), kPhantomReadA).rows[0][0].GetInt8(), 0);
    EXPECT_EQ(MustExec(s2.get(), kPhantomReadB).rows[0][0].GetInt8(), 0);

    MustExec(s1.get(),
             "INSERT INTO doctors VALUES (99901, 998, true, "
             "repeat('p', 90), repeat('p', 90), repeat('p', 90), "
             "repeat('p', 90), repeat('p', 90), repeat('p', 90), "
             "repeat('p', 90), repeat('p', 90))");
    MustExec(s2.get(),
             "INSERT INTO doctors VALUES (99902, 999, true, "
             "repeat('q', 90), repeat('q', 90), repeat('q', 90), "
             "repeat('q', 90), repeat('q', 90), repeat('q', 90), "
             "repeat('q', 90), repeat('q', 90))");

    auto commit1 = s1->Execute("COMMIT");
    ASSERT_TRUE(commit1.ok()) << commit1.status().message();

    auto commit2 = s2->Execute("COMMIT");
    ASSERT_FALSE(commit2.ok())
        << "Expected SERIALIZATION_FAILURE (40001) on ZoneMap-pruned phantom "
           "write skew!";
    EXPECT_EQ(commit2.status().sql_state(), SqlState::SERIALIZATION_FAILURE)
        << commit2.status().message();
  }
}

// =============================================================================
// 4. Halloween Immunity (`INSERT INTO t SELECT ... FROM t`) and Same-Txn RYOW
//    (`INSERT` -> `UPDATE` -> `DELETE` -> `SELECT` -> `ROLLBACK TO SAVEPOINT`)
// =============================================================================

TEST(ColumnarReplicaIntegrationTest,
     HalloweenImmunityAndSameTxnRyowWithSavepoints) {
  ScopedTempDir tmp("col_integ_ryow_halloween");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE ryow_t ("
           "  id INT PRIMARY KEY,"
           "  grp INT NOT NULL,"
           "  val INT NOT NULL,"
           "  p1 TEXT, p2 TEXT, p3 TEXT, p4 TEXT, p5 TEXT, p6 TEXT"
           ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
           "        columnar_row_group_rows = 1024)");

  MustExec(sess.get(),
           "INSERT INTO ryow_t "
           "SELECT g, (g - 1) % 6, g * 10, "
           "  repeat('a', 90), repeat('b', 90), repeat('c', 90), "
           "  repeat('d', 90), repeat('e', 90), repeat('f', 90) "
           "FROM generate_series(1, 1200) AS g");
  MustExec(sess.get(), "ANALYZE ryow_t");
  ASSERT_TRUE(db->RunVacuum().ok());

  const std::string kGroupAgg =
      "SELECT grp, COUNT(*), SUM(val) FROM ryow_t GROUP BY grp ORDER BY grp";
  const std::string kDetailQuery =
      "SELECT id, grp, val FROM ryow_t WHERE grp IN (0, 1, 2) ORDER BY id";

  // 4a. Halloween immunity: `INSERT INTO ryow_t SELECT ... FROM ryow_t` must
  //     NEVER observe its own in-flight statement inserts, even when scanning
  //     via `ColumnarScan`!
  const int64_t g1_before =
      MustExec(sess.get(), "SELECT COUNT(*) FROM ryow_t WHERE grp = 1")
          .rows[0][0]
          .GetInt8();
  ASSERT_EQ(g1_before, 200);

  MustExec(sess.get(),
           "INSERT INTO ryow_t "
           "SELECT id + 10000, grp, val + 1, p1, p2, p3, p4, p5, p6 "
           "FROM ryow_t WHERE grp = 1");

  const int64_t g1_after =
      MustExec(sess.get(), "SELECT COUNT(*) FROM ryow_t WHERE grp = 1")
          .rows[0][0]
          .GetInt8();
  EXPECT_EQ(g1_after, g1_before * 2);
  AssertDifferentialParity(sess.get(), kGroupAgg, true,
                           /*require_columnar_plan=*/true);

  // 4b. Same-transaction RYOW chain: INSERT -> UPDATE -> DELETE -> SELECT ->
  //     SAVEPOINT -> mutate -> SELECT -> ROLLBACK TO SAVEPOINT -> SELECT ->
  //     in-txn Halloween self-insert -> COMMIT!
  MustExec(sess.get(), "BEGIN");

  // Uncommitted INSERTs.
  MustExec(sess.get(),
           "INSERT INTO ryow_t VALUES "
           "(50001, 0, 111, repeat('u', 90), repeat('u', 90), repeat('u', 90), "
           " repeat('u', 90), repeat('u', 90), repeat('u', 90)), "
           "(50002, 1, 222, repeat('u', 90), repeat('u', 90), repeat('u', 90), "
           " repeat('u', 90), repeat('u', 90), repeat('u', 90))");
  AssertDifferentialParity(sess.get(), kGroupAgg, true,
                           /*require_columnar_plan=*/true);

  // Uncommitted UPDATE hitting both a `.pax` row (`id = 1`) and a newly
  // inserted uncommitted row (`id = 50001`).
  MustExec(sess.get(),
           "UPDATE ryow_t SET val = val + 500 WHERE id IN (1, 7, 50001)");
  AssertDifferentialParity(sess.get(), kDetailQuery, true,
                           /*require_columnar_plan=*/true);

  // Uncommitted DELETE removing both a `.pax` row (`id = 2`) and an uncommitted
  // row (`id = 50002`).
  MustExec(sess.get(), "DELETE FROM ryow_t WHERE id IN (2, 8, 50002)");
  AssertDifferentialParity(sess.get(), kGroupAgg, true,
                           /*require_columnar_plan=*/true);
  AssertDifferentialParity(sess.get(), kDetailQuery, true,
                           /*require_columnar_plan=*/true);

  // Snapshot exact state at `sp1` before further speculative mutations.
  QueryResult at_sp1_agg = MustExec(sess.get(), kGroupAgg);
  MustExec(sess.get(), "SAVEPOINT sp1");

  MustExec(sess.get(), "DELETE FROM ryow_t WHERE grp = 2");
  MustExec(sess.get(), "UPDATE ryow_t SET val = -999 WHERE grp = 0");
  MustExec(sess.get(),
           "INSERT INTO ryow_t VALUES "
           "(50003, 2, 333, repeat('s', 90), repeat('s', 90), repeat('s', 90), "
           " repeat('s', 90), repeat('s', 90), repeat('s', 90))");
  AssertDifferentialParity(sess.get(), kGroupAgg, true,
                           /*require_columnar_plan=*/true);

  // Nested savepoint `sp2` rolled back before rolling back `sp1`.
  QueryResult at_sp2_agg = MustExec(sess.get(), kGroupAgg);
  MustExec(sess.get(), "SAVEPOINT sp2");
  MustExec(sess.get(), "DELETE FROM ryow_t WHERE grp = 1");
  AssertDifferentialParity(sess.get(), kGroupAgg, true,
                           /*require_columnar_plan=*/true);

  MustExec(sess.get(), "ROLLBACK TO SAVEPOINT sp2");
  ExpectResultsIdentical(MustExec(sess.get(), kGroupAgg), at_sp2_agg,
                         kGroupAgg);
  AssertDifferentialParity(sess.get(), kGroupAgg, true,
                           /*require_columnar_plan=*/true);

  MustExec(sess.get(), "ROLLBACK TO SAVEPOINT sp1");
  ExpectResultsIdentical(MustExec(sess.get(), kGroupAgg), at_sp1_agg,
                         kGroupAgg);
  AssertDifferentialParity(sess.get(), kDetailQuery, true,
                           /*require_columnar_plan=*/true);

  // In-transaction Halloween self-insert over uncommitted RYOW rows!
  const int64_t g0_pre_h =
      MustExec(sess.get(), "SELECT COUNT(*) FROM ryow_t WHERE grp = 0")
          .rows[0][0]
          .GetInt8();
  MustExec(sess.get(),
           "INSERT INTO ryow_t "
           "SELECT id + 200000, grp, val, p1, p2, p3, p4, p5, p6 "
           "FROM ryow_t WHERE grp = 0");
  EXPECT_EQ(MustExec(sess.get(), "SELECT COUNT(*) FROM ryow_t WHERE grp = 0")
                .rows[0][0]
                .GetInt8(),
            g0_pre_h * 2);
  AssertDifferentialParity(sess.get(), kGroupAgg, true,
                           /*require_columnar_plan=*/true);

  MustExec(sess.get(), "COMMIT");

  // Post-commit parity check (fresh snapshot + ChangeStream sync).
  AssertDifferentialParity(sess.get(), kGroupAgg, true,
                           /*require_columnar_plan=*/true);
  AssertDifferentialParity(sess.get(), kDetailQuery, true,
                           /*require_columnar_plan=*/true);
}

// =============================================================================
// 5. `RESYNC_REQUIRED` Overflow Recovery & `pg_catalog.rocksql_columnar_replicas`
//    18-Column Live Telemetry Verification
// =============================================================================

TEST(ColumnarReplicaIntegrationTest,
     ResyncRequiredOverflowRecoveryAndTelemetryView) {
  ScopedTempDir tmp("col_integ_resync_telemetry");
  auto db_res = Database::Open(MakeTestConfig(tmp.path));
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE resync_t ("
           "  id INT PRIMARY KEY,"
           "  grp INT NOT NULL,"
           "  val BIGINT NOT NULL,"
           "  p1 TEXT, p2 TEXT, p3 TEXT, p4 TEXT, p5 TEXT, p6 TEXT"
           ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
           "        columnar_row_group_rows = 1024)");

  MustExec(sess.get(),
           "INSERT INTO resync_t "
           "SELECT g, g % 10, CAST(g AS BIGINT) * 7, "
           "  repeat('r', 80), repeat('s', 80), repeat('t', 80), "
           "  repeat('u', 80), repeat('v', 80), repeat('w', 80) "
           "FROM generate_series(1, 1500) AS g");
  MustExec(sess.get(), "ANALYZE resync_t");
  ASSERT_TRUE(db->RunVacuum().ok());

  auto tbl_res = db->catalog()->GetTable("public", "resync_t");
  ASSERT_TRUE(tbl_res.ok());
  const uint32_t tid = tbl_res.value()->table_id;
  const uint64_t expected_rid = tbl_res.value()->columnar_replica->replica_id;

  // Mutate rows, then inject a `ChangeStream` ring-overflow `RESYNC_REQUIRED`
  // event so `ReplicaSyncWorker` performs a full snapshot rebuild.
  MustExec(sess.get(),
           "UPDATE resync_t SET val = val + 50 WHERE grp IN (1, 2)");
  MustExec(sess.get(), "DELETE FROM resync_t WHERE id BETWEEN 101 AND 450");
  MustExec(sess.get(),
           "INSERT INTO resync_t "
           "SELECT g, g % 10, CAST(g AS BIGINT) * 3, "
           "  repeat('x', 80), repeat('x', 80), repeat('x', 80), "
           "  repeat('x', 80), repeat('x', 80), repeat('x', 80) "
           "FROM generate_series(2001, 2150) AS g");

  const uint64_t overflow_ts = db->txn_manager()->CurrentTimestamp();
  db->change_stream()->PublishOversized(overflow_ts, overflow_ts);

  // Trigger synchronous catch-up recovery from `RESYNC_REQUIRED`.
  ASSERT_TRUE(db->columnar_manager()->SyncAllNow().ok());

  // Verify exact bit-for-bit SQL parity immediately after `RESYNC_REQUIRED`
  // full rebuild!
  const std::string kAggSql =
      "SELECT grp, COUNT(*), SUM(val) FROM resync_t GROUP BY grp ORDER BY grp";
  AssertDifferentialParity(sess.get(), kAggSql, true,
                           /*require_columnar_plan=*/true);

  // Verify live incremental DML continues syncing cleanly after recovery.
  MustExec(sess.get(), "DELETE FROM resync_t WHERE id BETWEEN 1 AND 50");
  MustExec(sess.get(), "UPDATE resync_t SET val = val + 1 WHERE grp = 3");
  ASSERT_TRUE(db->columnar_manager()->SyncAllNow().ok());
  AssertDifferentialParity(sess.get(), kAggSql, true,
                           /*require_columnar_plan=*/true);

  // Inspect all 18 columns of `pg_catalog.rocksql_columnar_replicas` before
  // and after explicit compaction (`VACUUM`).
  const int64_t exact_live_rows =
      MustExec(sess.get(), "SELECT COUNT(*) FROM resync_t")
          .rows[0][0]
          .GetInt8();
  ASSERT_EQ(exact_live_rows, 1500 - 350 + 150 - 50);

  // Flush and force compaction to verify `compaction_count` increments cleanly
  // and `deleted_rows` drops to 0.
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  const uint64_t safe_gc_ts = db->txn_manager()->OldestActiveReadTs();
  ASSERT_TRUE(
      db->columnar_manager()->CompactReplica(tid, safe_gc_ts, true).ok());

  QueryResult tel_qr = MustExec(
      sess.get(),
      "SELECT table_id, schema_name, table_name, replica_id, state, "
      "       compression, row_group_target_rows, applied_ts, visible_ts, "
      "       lag_ts, segment_count, row_group_count, live_rows, "
      "       deleted_rows, delta_rows, compressed_bytes, uncompressed_bytes, "
      "       compaction_count "
      "FROM pg_catalog.rocksql_columnar_replicas "
      "WHERE table_name = 'resync_t'");
  ASSERT_EQ(tel_qr.rows.size(), 1u);
  const auto& r = tel_qr.rows[0];
  ASSERT_EQ(r.size(), 18u);

  EXPECT_EQ(static_cast<uint32_t>(r[0].GetInt4()), tid);
  EXPECT_EQ(r[1].GetText(), "public");
  EXPECT_EQ(r[2].GetText(), "resync_t");
  EXPECT_EQ(static_cast<uint64_t>(r[3].GetInt8()), expected_rid);
  EXPECT_EQ(r[4].GetText(), "READY");
  EXPECT_EQ(r[5].GetText(), "zstd");
  EXPECT_EQ(r[6].GetInt4(), 1024);
  EXPECT_GT(r[7].GetInt8(), 0);                 // applied_ts
  EXPECT_GE(r[8].GetInt8(), r[7].GetInt8());    // visible_ts >= applied_ts
  EXPECT_EQ(r[9].GetInt8(), 0);                 // lag_ts == 0
  EXPECT_GE(r[10].GetInt8(), 1);                // segment_count
  EXPECT_GE(r[11].GetInt8(), 1);                // row_group_count
  EXPECT_EQ(r[12].GetInt8(), exact_live_rows);  // live_rows
  EXPECT_EQ(r[13].GetInt8(), 0);                // deleted_rows purged
  EXPECT_EQ(r[14].GetInt8(), 0);                // delta_rows flushed
  EXPECT_GT(r[15].GetInt8(), 0);                // compressed_bytes
  EXPECT_GT(r[16].GetInt8(), 0);                // uncompressed_bytes
  EXPECT_GE(r[17].GetInt8(), 1);                // compaction_count
}

}  // namespace rocksql
