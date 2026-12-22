// =============================================================================
// tests/integration/columnar_tiered_storage_test.cpp — Tiered Hot/Cold Storage
//                                                      Integration & SIGKILL Suite
// =============================================================================
//
// End-to-end verification of the `TIERED` Hot/Cold Storage Engine:
//   1. `TIERED` DDL lifecycle, mode transitions (`NONE`/`REPLICA` <-> `TIERED`),
//      `ATTACH`/`DETACH`, `TRUNCATE`, `DROP`, `25001` in-txn tier-switch guard,
//      row-rewrite `0A000` guard vs O(1) metadata DDL on `COLD`, GUCs,
//      `pg_class.reloptions`, and 13-column `pg_catalog.rocksql_columnar_tables`.
//   2. Cold-partition DML (`INSERT`, `23505`, `ON CONFLICT`, `UPDATE`, PK shift
//      `pk = pk + 1`, cross-partition moves, `DELETE` + re-`INSERT`, same-txn
//      `INSERT -> DELETE` / `DELETE -> INSERT` / `SAVEPOINT`), TOAST blobs,
//      `PointSelect`, `FOR UPDATE`, `ANALYZE`, `ADD CHECK`, `VACUUM;` patch
//      re-compaction + re-clustering, `THAW`, and 100% flat RowStore oracle
//      equivalence.
//   3. Outgoing `FOREIGN KEY` (`ON DELETE CASCADE`, `ON UPDATE CASCADE`,
//      `RESTRICT`, `SET NULL`), `REPEATABLE READ` snapshot isolation across
//      seal/patch, `READ COMMITTED` EPQ cold tombstone (`SKIP_ROW`), and
//      O(1)-RAM streaming `S_patch` fallback.
//   4. Background `PartitionLifecycleManager` Phase 3 deterministic clock
//      auto-tiering (`columnar_tier_after`, locked-partition skip) and
//      automatic `S_patch` re-compaction threshold (`rocksql.tiered_patch_*`).
//   5. Real `fork() + execve()` `SIGKILL` crash-recovery across:
//        - Stage 1: Phase-1 Seal (`seal_phase1_before_commit`) orphan `.pax`
//        - Stage 2: Post-Phase-2 Seal + `S_patch` live/tombstone/TOAST
//        - Stage 3: Phase-1 Thaw (`thaw_phase1_before_commit`) `thaw_staging:`
//        - Stage 4: Post-Phase-2 Thaw retired `.pax` reclamation
// =============================================================================

#include <gtest/gtest.h>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <crt_externs.h>
#include <mach-o/dyld.h>
#else
extern char** environ;
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/tiered_storage_manager.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr const char* kEnvTieredChild = "ROCKSQL_TIERED_SIGKILL_CHILD";
constexpr const char* kEnvTieredDir = "ROCKSQL_TIERED_SIGKILL_DIR";
constexpr const char* kEnvTieredPipeFd = "ROCKSQL_TIERED_SIGKILL_PIPE_FD";
constexpr const char* kEnvTieredStage = "ROCKSQL_TIERED_SIGKILL_STAGE";
constexpr const char* kEnvCrashPoint = "ROCKSQL_TEST_TIERED_CRASH_POINT";

std::string MakeUniqueDir(const char* prefix) {
  static std::atomic<uint64_t> seq{0};
  fs::path p = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(::getpid()) + "_" +
                std::to_string(seq.fetch_add(1)));
  std::error_code ec;
  fs::remove_all(p, ec);
  return p.string();
}

struct ScopedTempDir {
  std::string path;
  explicit ScopedTempDir(const char* prefix) : path(MakeUniqueDir(prefix)) {}
  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

QueryResult MustExec(Session* sess, const std::string& sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\nError: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

Status ExecStatus(Session* sess, const std::string& sql) {
  auto res = sess->Execute(sql);
  return res.ok() ? Status::Ok() : res.status();
}

std::string CurrentExecutablePath() {
#if defined(__APPLE__)
  uint32_t size = 0;
  (void)::_NSGetExecutablePath(nullptr, &size);
  std::string raw(size, '\0');
  if (::_NSGetExecutablePath(raw.data(), &size) != 0) {
    return {};
  }
  char resolved[PATH_MAX];
  if (::realpath(raw.c_str(), resolved) != nullptr) {
    return std::string(resolved);
  }
  return std::string(raw.c_str());
#else
  char buf[PATH_MAX];
  const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) {
    return {};
  }
  buf[n] = '\0';
  return std::string(buf);
#endif
}

char** CurrentEnviron() noexcept {
#if defined(__APPLE__)
  return *_NSGetEnviron();
#else
  return environ;
#endif
}

void WriteExactFd(int fd, const void* data, size_t len) {
  const char* p = static_cast<const char*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, p + off, len - off);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      break;
    }
    off += static_cast<size_t>(n);
  }
}

bool ReadExactFdWithTimeout(int fd, void* data, size_t len, int timeout_ms) {
  char* p = static_cast<char*>(data);
  size_t off = 0;
  while (off < len) {
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1, timeout_ms);
    if (prc < 0 && errno == EINTR) {
      continue;
    }
    if (prc <= 0) {
      return false;
    }
    const ssize_t n = ::read(fd, p + off, len - off);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

int64_t PgUsecsFromUtcDate(int64_t year, unsigned month, unsigned day) {
  constexpr int64_t kUsecsPerDay = 86400LL * 1000000LL;
  return datetime_utils::PgDaysFromCivil(year, month, day) * kUsecsPerDay;
}

size_t CountPaxFilesUnder(const std::string& root_dir) {
  std::error_code ec;
  if (!fs::exists(root_dir, ec)) {
    return 0;
  }
  size_t count = 0;
  for (const auto& entry : fs::recursive_directory_iterator(root_dir, ec)) {
    if (entry.is_regular_file(ec) && entry.path().extension() == ".pax") {
      ++count;
    }
  }
  return count;
}

// =============================================================================
// Test 1: Tiered DDL, Mode Transitions, ATTACH/DETACH, TRUNCATE, DROP & Views
// =============================================================================

TEST(ColumnarTieredStorageTest,
     TieredDdlModeTransitionsAttachDetachTruncateDropAndTelemetry) {
  ScopedTempDir dir("stage2b_ddl_lifecycle");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1. Verify Stage 2B GUCs (`SHOW` / `SET` / `RESET`).
  {
    QueryResult r1 =
        MustExec(sess.get(), "SHOW rocksql.tiered_patch_compact_rows");
    ASSERT_EQ(r1.rows.size(), 1u);
    EXPECT_EQ(r1.rows[0][0].GetText(), "8192");

    QueryResult r2 =
        MustExec(sess.get(), "SHOW rocksql.tiered_patch_compact_bytes");
    ASSERT_EQ(r2.rows.size(), 1u);
    EXPECT_EQ(r2.rows[0][0].GetText(), "8388608");

    MustExec(sess.get(), "SET rocksql.tiered_patch_compact_rows = 256");
    MustExec(sess.get(), "SET rocksql.tiered_patch_compact_bytes = 65536");
    EXPECT_EQ(db->runtime_config()->tiered_patch_compact_rows(), 256u);
    EXPECT_EQ(db->runtime_config()->tiered_patch_compact_bytes(), 65536u);

    MustExec(sess.get(), "RESET rocksql.tiered_patch_compact_rows");
    MustExec(sess.get(), "RESET rocksql.tiered_patch_compact_bytes");
    EXPECT_EQ(db->runtime_config()->tiered_patch_compact_rows(), 8192u);
    EXPECT_EQ(db->runtime_config()->tiered_patch_compact_bytes(), 8388608u);
  }

  // 2. Create `TIERED` partitioned table + two manual children.
  MustExec(sess.get(),
           "CREATE TABLE metrics ("
           "  device_id INT NOT NULL,"
           "  ts TIMESTAMPTZ NOT NULL,"
           "  val DOUBLE PRECISION,"
           "  PRIMARY KEY (ts, device_id)"
           ") PARTITION BY RANGE (ts) WITH ("
           "  columnar_mode = 'tiered',"
           "  columnar_hot_replica = off,"
           "  columnar_order_by = 'device_id, ts DESC',"
           "  columnar_compression = 'lz4',"
           "  columnar_tier_after = '7 days',"
           "  retention = '30 days'"
           ")");

  MustExec(sess.get(),
           "CREATE TABLE metrics_jan PARTITION OF metrics "
           "FOR VALUES FROM ('2026-01-01 00:00:00+00') "
           "TO ('2026-02-01 00:00:00+00')");
  MustExec(sess.get(),
           "CREATE TABLE metrics_feb PARTITION OF metrics "
           "FOR VALUES FROM ('2026-02-01 00:00:00+00') "
           "TO ('2026-03-01 00:00:00+00')");

  MustExec(sess.get(),
           "INSERT INTO metrics VALUES "
           "(1, '2026-01-10 00:00:00+00', 10.5),"
           "(2, '2026-01-15 00:00:00+00', 20.5),"
           "(3, '2026-02-10 00:00:00+00', 30.5)");

  // 3. Inside `BEGIN ... COMMIT`, `SET (columnar_tier = 'cold')` -> `25001`.
  MustExec(sess.get(), "BEGIN");
  EXPECT_EQ(ExecStatus(sess.get(),
                       "ALTER TABLE metrics_jan SET (columnar_tier = 'cold')")
                .sql_state(),
            SqlState::ACTIVE_SQL_TRANSACTION);
  MustExec(sess.get(), "ROLLBACK");

  // Combined options/actions with `columnar_tier` -> `0A000`.
  EXPECT_EQ(ExecStatus(sess.get(),
                       "ALTER TABLE metrics_jan SET (columnar_tier = 'cold', "
                       "columnar_compression = 'zstd')")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // Non-child (parent) setting `columnar_tier` -> `22023`.
  EXPECT_EQ(
      ExecStatus(sess.get(), "ALTER TABLE metrics SET (columnar_tier = 'cold')")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  // 4. Online seal `metrics_jan` -> `COLD`, verify idempotent second seal no-op.
  MustExec(sess.get(), "ALTER TABLE metrics_jan SET (columnar_tier = 'cold')");
  MustExec(sess.get(), "ALTER TABLE metrics_jan SET (columnar_tier = 'cold')");

  // Verify `pg_class.reloptions` and 13-column `pg_catalog.rocksql_columnar_tables`.
  {
    QueryResult relopts =
        MustExec(sess.get(),
                 "SELECT relname, array_to_string(reloptions, ',') "
                 "FROM pg_catalog.pg_class "
                 "WHERE relname IN ('metrics', 'metrics_jan', 'metrics_feb') "
                 "ORDER BY relname");
    ASSERT_EQ(relopts.rows.size(), 3u);
    EXPECT_NE(relopts.rows[0][1].GetText().find("columnar_mode=tiered"),
              std::string::npos);
    EXPECT_NE(relopts.rows[0][1].GetText().find("columnar_tier_after="),
              std::string::npos);
    EXPECT_NE(relopts.rows[1][1].GetText().find("columnar_tier=hot"),
              std::string::npos);
    EXPECT_NE(relopts.rows[2][1].GetText().find("columnar_tier=cold"),
              std::string::npos);

    QueryResult tel = MustExec(
        sess.get(),
        "SELECT table_name, parent_table_name, columnar_mode, storage_tier, "
        "ledger_segments, total_rows, pax_disk_bytes, patch_rows, order_by, "
        "tier_after, retention "
        "FROM pg_catalog.rocksql_columnar_tables "
        "WHERE table_name IN ('metrics', 'metrics_jan', 'metrics_feb') "
        "ORDER BY table_name");
    ASSERT_EQ(tel.rows.size(), 3u);
    // Row 0: parent `metrics`
    EXPECT_EQ(tel.rows[0][0].GetText(), "metrics");
    EXPECT_TRUE(tel.rows[0][1].IsNull());
    EXPECT_EQ(tel.rows[0][2].GetText(), "tiered");
    EXPECT_TRUE(tel.rows[0][3].IsNull());
    EXPECT_FALSE(tel.rows[0][9].IsNull());
    EXPECT_FALSE(tel.rows[0][10].IsNull());
    // Row 1: hot `metrics_feb`
    EXPECT_EQ(tel.rows[1][0].GetText(), "metrics_feb");
    EXPECT_EQ(tel.rows[1][1].GetText(), "metrics");
    EXPECT_EQ(tel.rows[1][3].GetText(), "hot");
    // Row 2: cold `metrics_jan`
    EXPECT_EQ(tel.rows[2][0].GetText(), "metrics_jan");
    EXPECT_EQ(tel.rows[2][1].GetText(), "metrics");
    EXPECT_EQ(tel.rows[2][3].GetText(), "cold");
    EXPECT_EQ(tel.rows[2][4].GetInt8(), 1);
    EXPECT_EQ(tel.rows[2][5].GetInt8(), 2);
    EXPECT_GT(tel.rows[2][6].GetInt8(), 0);
    EXPECT_EQ(tel.rows[2][7].GetInt8(), 0);
  }

  // 5. Row-rewriting ALTER rejects while `metrics_jan` is `COLD`, while O(1)
  //    metadata-only `ADD COLUMN` / `ADD CHECK` / `SET NOT NULL` succeed!
  EXPECT_EQ(
      ExecStatus(sess.get(), "ALTER TABLE metrics ALTER COLUMN val TYPE TEXT")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);

  MustExec(sess.get(), "ALTER TABLE metrics ADD COLUMN tag TEXT DEFAULT 'v1'");
  MustExec(sess.get(), "ALTER TABLE metrics ADD CHECK (val > 0)");
  MustExec(sess.get(), "ALTER TABLE metrics ALTER COLUMN val SET NOT NULL");

  {
    QueryResult qr = MustExec(
        sess.get(), "SELECT device_id, tag FROM metrics ORDER BY device_id");
    ASSERT_EQ(qr.rows.size(), 3u);
    for (const auto& r : qr.rows) {
      EXPECT_EQ(r[1].GetText(), "v1");
    }
  }

  // 6. Mode transition off `TIERED` & `DETACH` reject while a child is `COLD`.
  EXPECT_EQ(
      ExecStatus(sess.get(), "ALTER TABLE metrics SET (columnar_mode = 'none')")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(
      ExecStatus(sess.get(), "ALTER TABLE metrics DETACH PARTITION metrics_jan")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);

  // 7. `ATTACH PARTITION` rejects indexed child (`0A000`), accepts clean child.
  MustExec(sess.get(),
           "CREATE TABLE stage_idx ("
           "  device_id INT NOT NULL,"
           "  ts TIMESTAMPTZ NOT NULL,"
           "  val DOUBLE PRECISION NOT NULL,"
           "  tag TEXT DEFAULT 'v1',"
           "  PRIMARY KEY (ts, device_id)"
           ")");
  MustExec(sess.get(), "CREATE INDEX idx_stage_val ON stage_idx (val)");
  EXPECT_EQ(ExecStatus(sess.get(),
                       "ALTER TABLE metrics ATTACH PARTITION stage_idx "
                       "FOR VALUES FROM ('2026-03-01 00:00:00+00') "
                       "TO ('2026-04-01 00:00:00+00')")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  MustExec(sess.get(), "DROP INDEX idx_stage_val");
  MustExec(sess.get(),
           "INSERT INTO stage_idx VALUES "
           "(4, '2026-03-10 00:00:00+00', 40.5, 'attached')");
  MustExec(sess.get(),
           "ALTER TABLE metrics ATTACH PARTITION stage_idx "
           "FOR VALUES FROM ('2026-03-01 00:00:00+00') "
           "TO ('2026-04-01 00:00:00+00')");

  // Attached child can immediately be sealed to `COLD`!
  MustExec(sess.get(), "ALTER TABLE stage_idx SET (columnar_tier = 'cold')");
  EXPECT_EQ(
      MustExec(sess.get(), "SELECT COUNT(*) FROM metrics").rows[0][0].GetInt8(),
      4);

  // 8. `TRUNCATE` on `COLD` child retires all cold segments and resets to `HOT`.
  MustExec(sess.get(), "TRUNCATE TABLE stage_idx");
  {
    auto stbl = db->catalog()->GetTable("public", "stage_idx").value();
    EXPECT_EQ(stbl->storage_tier, PartitionStorageTier::HOT);
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  stbl->pax_ledger_artifact_id),
              0u);
  }
  // Now `DETACH` succeeds on the `HOT` child and converts mode back to `NONE`.
  MustExec(sess.get(), "ALTER TABLE metrics DETACH PARTITION stage_idx");
  {
    auto stbl = db->catalog()->GetTable("public", "stage_idx").value();
    EXPECT_EQ(stbl->columnar_mode, ColumnarStorageMode::NONE);
    EXPECT_EQ(stbl->pax_ledger_artifact_id, 0u);
  }

  // 9. Thaw `metrics_jan` back to `HOT`, transition parent `TIERED -> NONE ->
  //    TIERED`, and verify `DROP TABLE` on a cold partition cleans up ledger.
  MustExec(sess.get(), "ALTER TABLE metrics_jan SET (columnar_tier = 'hot')");
  MustExec(sess.get(), "ALTER TABLE metrics SET (columnar_mode = 'none')");
  {
    auto p = db->catalog()->GetTable("public", "metrics").value();
    EXPECT_EQ(p->columnar_mode, ColumnarStorageMode::NONE);
  }
  MustExec(sess.get(),
           "ALTER TABLE metrics SET (columnar_mode = 'tiered', "
           "columnar_tier_after = '7 days')");
  MustExec(sess.get(), "ALTER TABLE metrics_jan SET (columnar_tier = 'cold')");

  const uint64_t jan_aid = db->catalog()
                               ->GetTable("public", "metrics_jan")
                               .value()
                               ->pax_ledger_artifact_id;
  EXPECT_GT(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(jan_aid),
            0u);
  MustExec(sess.get(), "DROP TABLE metrics_jan");
  EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(jan_aid),
            0u);
}

// =============================================================================
// Test 2: Cold DML, TOAST, PointSelect, ANALYZE, VACUUM, Thaw & Oracle Parity
// =============================================================================

TEST(ColumnarTieredStorageTest,
     ColdPartitionDmlPointSelectToastAnalyzeCheckAndOracleEquivalence) {
  ScopedTempDir dir("stage2b_cold_dml_oracle");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE metrics ("
           "  part_k INT NOT NULL,"
           "  id INT NOT NULL,"
           "  val INT NOT NULL,"
           "  payload TEXT,"
           "  PRIMARY KEY (part_k, id)"
           ") PARTITION BY RANGE (part_k) WITH ("
           "  columnar_mode = 'tiered',"
           "  columnar_compression = 'zstd'"
           ")");
  MustExec(sess.get(),
           "CREATE TABLE metrics_p1 PARTITION OF metrics "
           "FOR VALUES FROM (0) TO (100)");
  MustExec(sess.get(),
           "CREATE TABLE metrics_p2 PARTITION OF metrics "
           "FOR VALUES FROM (100) TO (200)");

  MustExec(sess.get(),
           "CREATE TABLE oracle_metrics ("
           "  part_k INT NOT NULL,"
           "  id INT NOT NULL,"
           "  val INT NOT NULL,"
           "  payload TEXT,"
           "  PRIMARY KEY (part_k, id)"
           ")");

  auto exec_both = [&](const std::string& sql_metrics) {
    MustExec(sess.get(), sql_metrics);
    std::string sql_oracle = sql_metrics;
    for (size_t pos = 0;
         (pos = sql_oracle.find("metrics", pos)) != std::string::npos;) {
      sql_oracle.replace(pos, 7, "oracle_metrics");
      pos += 14;
    }
    MustExec(sess.get(), sql_oracle);
  };

  auto assert_oracle_equal = [&](std::string_view label) {
    QueryResult a = MustExec(
        sess.get(),
        "SELECT part_k, id, val, payload FROM metrics ORDER BY part_k, id");
    QueryResult b = MustExec(sess.get(),
                             "SELECT part_k, id, val, payload FROM "
                             "oracle_metrics ORDER BY part_k, id");
    ASSERT_EQ(a.rows.size(), b.rows.size()) << "label=" << label;
    EXPECT_EQ(a.rows, b.rows) << "label=" << label;
  };

  const std::string big_toast_a(6000, 'A');
  const std::string big_toast_b(6500, 'B');
  const std::string big_toast_c(7000, 'C');

  // Populate initial rows (including large external TOAST blobs) while HOT.
  for (int i = 1; i <= 20; ++i) {
    const std::string payload =
        (i % 5 == 0) ? big_toast_a : ("hot_row_" + std::to_string(i));
    exec_both("INSERT INTO metrics VALUES (10, " + std::to_string(i) + ", " +
              std::to_string(i * 10) + ", '" + payload + "')");
  }
  for (int i = 1; i <= 5; ++i) {
    exec_both("INSERT INTO metrics VALUES (110, " + std::to_string(i) + ", " +
              std::to_string(i * 100) + ", 'p2_hot_" + std::to_string(i) +
              "')");
  }

  // Seal `metrics_p1` to `COLD` and verify `VACUUM;` reclaims `S_old`.
  MustExec(sess.get(), "ALTER TABLE metrics_p1 SET (columnar_tier = 'cold')");
  MustExec(sess.get(), "VACUUM");
  assert_oracle_equal("immediately_after_seal");

  // Cold PK `PointSelect` hits cold `.pax` (both normal and TOAST row!).
  {
    QueryResult pt = MustExec(
        sess.get(),
        "SELECT val, payload FROM metrics WHERE part_k = 10 AND id = 5");
    ASSERT_EQ(pt.rows.size(), 1u);
    EXPECT_EQ(pt.rows[0][0].GetInt4(), 50);
    EXPECT_EQ(pt.rows[0][1].GetText(), big_toast_a);
  }

  // Duplicate PK `INSERT` on cold row -> `23505`.
  EXPECT_EQ(
      ExecStatus(sess.get(), "INSERT INTO metrics VALUES (10, 5, 999, 'dup')")
          .sql_state(),
      SqlState::UNIQUE_VIOLATION);

  // Late `INSERT`, `ON CONFLICT DO NOTHING`, and `ON CONFLICT DO UPDATE`.
  exec_both("INSERT INTO metrics VALUES (10, 21, 210, '" + big_toast_b + "')");
  exec_both(
      "INSERT INTO metrics VALUES (10, 5, 555, 'ignored') "
      "ON CONFLICT (part_k, id) DO NOTHING");
  exec_both(
      "INSERT INTO metrics VALUES (10, 6, 666, 'upserted_cold') "
      "ON CONFLICT (part_k, id) DO UPDATE SET val = EXCLUDED.val, "
      "payload = EXCLUDED.payload");
  exec_both(
      "INSERT INTO metrics VALUES (10, 21, 211, 'upserted_patch') "
      "ON CONFLICT (part_k, id) DO UPDATE SET val = EXCLUDED.val, "
      "payload = EXCLUDED.payload");
  assert_oracle_equal("after_late_insert_and_on_conflict");

  // Same-PK `UPDATE` (with large TOAST blob), PK-changing `UPDATE`, and
  // same-statement overlapping PK shift `id = id + 1` on a gap-free slice!
  exec_both("UPDATE metrics SET val = 777, payload = '" + big_toast_c +
            "' WHERE part_k = 10 AND id = 7");
  exec_both("UPDATE metrics SET id = 50 WHERE part_k = 10 AND id = 8");
  exec_both("INSERT INTO metrics VALUES (10, 30, 300, 'shift_a')");
  exec_both("INSERT INTO metrics VALUES (10, 31, 310, 'shift_b')");
  exec_both("INSERT INTO metrics VALUES (10, 32, 320, 'shift_c')");
  exec_both(
      "UPDATE metrics SET id = id + 1 WHERE part_k = 10 AND id BETWEEN 30 AND "
      "32");
  assert_oracle_equal("after_cold_updates_and_pk_shift");

  // Cross-partition moves: `COLD -> HOT` and `HOT -> COLD`.
  exec_both(
      "UPDATE metrics SET part_k = 110, id = 99 WHERE part_k = 10 AND id = 9");
  exec_both(
      "UPDATE metrics SET part_k = 10, id = 98 WHERE part_k = 110 AND id = 2");
  assert_oracle_equal("after_cross_partition_moves");

  // `DELETE` cold row -> verify invisible -> re-`INSERT` same PK!
  exec_both("DELETE FROM metrics WHERE part_k = 10 AND id = 1");
  EXPECT_EQ(
      MustExec(sess.get(),
               "SELECT COUNT(*) FROM metrics WHERE part_k = 10 AND id = 1")
          .rows[0][0]
          .GetInt8(),
      0);
  exec_both(
      "INSERT INTO metrics VALUES (10, 1, 1001, 'reinserted_after_tomb')");
  assert_oracle_equal("after_cold_delete_and_reinsert");

  // Same-transaction `INSERT -> DELETE` (`COLD_DELETE_NEW`), `DELETE -> INSERT`,
  // and `SAVEPOINT` / `ROLLBACK TO SAVEPOINT`.
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "INSERT INTO metrics VALUES (10, 77, 770, 'ephemeral')");
  MustExec(sess.get(), "DELETE FROM metrics WHERE part_k = 10 AND id = 77");
  MustExec(sess.get(), "SAVEPOINT sp1");
  MustExec(sess.get(), "DELETE FROM metrics WHERE part_k = 10 AND id = 2");
  MustExec(sess.get(), "ROLLBACK TO SAVEPOINT sp1");
  MustExec(sess.get(), "DELETE FROM metrics WHERE part_k = 10 AND id = 3");
  MustExec(sess.get(),
           "INSERT INTO metrics VALUES (10, 3, 303, 'same_txn_reins')");
  MustExec(sess.get(), "COMMIT");

  MustExec(sess.get(),
           "UPDATE oracle_metrics SET val = 303, payload = 'same_txn_reins' "
           "WHERE part_k = 10 AND id = 3");
  assert_oracle_equal("after_same_txn_savepoint_and_cold_delete_new");

  // Verify `EXPLAIN ANALYZE` surfaces `patch_rows=` & `cold_tombstones=`.
  {
    QueryResult ex =
        MustExec(sess.get(), "EXPLAIN ANALYZE SELECT COUNT(*) FROM metrics_p1");
    std::string plan;
    for (const auto& r : ex.rows) {
      plan += r[0].GetText() + "\n";
    }
    EXPECT_NE(plan.find("patch_rows="), std::string::npos) << plan;
    EXPECT_NE(plan.find("cold_tombstones="), std::string::npos) << plan;
  }

  // `SELECT ... FOR UPDATE`, `ANALYZE`, and `ADD CHECK` on cold partition.
  {
    MustExec(sess.get(), "BEGIN");
    QueryResult lk = MustExec(
        sess.get(),
        "SELECT id, val FROM metrics WHERE part_k = 10 AND id = 7 FOR UPDATE");
    ASSERT_EQ(lk.rows.size(), 1u);
    EXPECT_EQ(lk.rows[0][1].GetInt4(), 777);
    MustExec(sess.get(), "COMMIT");
  }
  MustExec(sess.get(), "ANALYZE metrics");
  EXPECT_EQ(ExecStatus(sess.get(), "ALTER TABLE metrics ADD CHECK (val < 500)")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  MustExec(sess.get(), "ALTER TABLE metrics ADD CHECK (val >= 0)");

  // Online `ALTER TABLE metrics_p1 SET (columnar_order_by = 'val')` + bare
  // `VACUUM;` compacts `S_patch` into fresh sorted `.pax` segments!
  MustExec(sess.get(),
           "ALTER TABLE metrics_p1 SET (columnar_order_by = 'val')");
  MustExec(sess.get(), "VACUUM");
  {
    QueryResult tel = MustExec(
        sess.get(),
        "SELECT patch_rows, order_by FROM pg_catalog.rocksql_columnar_tables "
        "WHERE table_name = 'metrics_p1'");
    ASSERT_EQ(tel.rows.size(), 1u);
    EXPECT_EQ(tel.rows[0][0].GetInt8(), 0);
    EXPECT_EQ(tel.rows[0][1].GetText(), "val");
  }
  assert_oracle_equal("after_vacuum_cold_patch_recompaction");

  // Thaw `metrics_p1` back to `HOT`, verify 100% oracle parity + TOAST intact!
  MustExec(sess.get(), "ALTER TABLE metrics_p1 SET (columnar_tier = 'hot')");
  MustExec(sess.get(), "VACUUM");
  {
    auto p1 = db->catalog()->GetTable("public", "metrics_p1").value();
    EXPECT_EQ(p1->storage_tier, PartitionStorageTier::HOT);
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  p1->pax_ledger_artifact_id),
              0u);
  }
  assert_oracle_equal("after_thaw_to_hot");
}

// =============================================================================
// Test 3: Outgoing Foreign Key Cascades, SI, EPQ & Streaming Patch Fallback
// =============================================================================

TEST(ColumnarTieredStorageTest,
     OutgoingForeignKeyCascadesSnapshotIsolationEpqAndStreamingPatchFallback) {
  ScopedTempDir dir("stage2b_fk_si_epq_stream");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  // 1. Outgoing `FOREIGN KEY` (`ON DELETE CASCADE`, `ON UPDATE CASCADE`,
  //    `RESTRICT`, `SET NULL`) across `COLD` partitions.
  MustExec(s1.get(),
           "CREATE TABLE devices (device_id INT PRIMARY KEY, name TEXT)");
  MustExec(s1.get(),
           "INSERT INTO devices VALUES (1, 'd1'), (2, 'd2'), (3, 'd3'), "
           "(4, 'd4')");

  MustExec(s1.get(),
           "CREATE TABLE readings ("
           "  part_k INT NOT NULL,"
           "  id INT NOT NULL,"
           "  device_id INT REFERENCES devices(device_id) "
           "    ON DELETE CASCADE ON UPDATE CASCADE,"
           "  val INT,"
           "  PRIMARY KEY (part_k, id)"
           ") PARTITION BY RANGE (part_k) WITH (columnar_mode = 'tiered')");
  MustExec(s1.get(),
           "CREATE TABLE readings_p1 PARTITION OF readings "
           "FOR VALUES FROM (0) TO (100)");

  MustExec(s1.get(),
           "CREATE TABLE alerts ("
           "  part_k INT NOT NULL,"
           "  id INT NOT NULL,"
           "  device_id INT REFERENCES devices(device_id) ON DELETE SET NULL,"
           "  PRIMARY KEY (part_k, id)"
           ") PARTITION BY RANGE (part_k) WITH (columnar_mode = 'tiered')");
  MustExec(s1.get(),
           "CREATE TABLE alerts_p1 PARTITION OF alerts "
           "FOR VALUES FROM (0) TO (100)");

  MustExec(s1.get(),
           "CREATE TABLE audit_lock ("
           "  part_k INT NOT NULL,"
           "  id INT NOT NULL,"
           "  device_id INT REFERENCES devices(device_id) ON DELETE RESTRICT,"
           "  PRIMARY KEY (part_k, id)"
           ") PARTITION BY RANGE (part_k) WITH (columnar_mode = 'tiered')");
  MustExec(s1.get(),
           "CREATE TABLE audit_lock_p1 PARTITION OF audit_lock "
           "FOR VALUES FROM (0) TO (100)");

  MustExec(s1.get(),
           "INSERT INTO readings VALUES (1, 10, 1, 100), (1, 20, 2, 200), "
           "(1, 30, 3, 300)");
  MustExec(s1.get(), "INSERT INTO alerts VALUES (1, 1, 1), (1, 2, 3)");
  MustExec(s1.get(), "INSERT INTO audit_lock VALUES (1, 1, 4)");

  MustExec(s1.get(), "ALTER TABLE readings_p1 SET (columnar_tier = 'cold')");
  MustExec(s1.get(), "ALTER TABLE alerts_p1 SET (columnar_tier = 'cold')");
  MustExec(s1.get(), "ALTER TABLE audit_lock_p1 SET (columnar_tier = 'cold')");

  // Add one late `S_patch` row referencing device 1 as well.
  MustExec(s1.get(), "INSERT INTO readings VALUES (1, 11, 1, 110)");

  // `ON DELETE RESTRICT` blocks deleting device 4 referenced only in cold `.pax`.
  EXPECT_EQ(ExecStatus(s1.get(), "DELETE FROM devices WHERE device_id = 4")
                .sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  // `ON DELETE CASCADE` deletes both cold `.pax` row (10) and `S_patch` row (11);
  // `ON DELETE SET NULL` sets `alerts.device_id = NULL` on cold row (1)!
  MustExec(s1.get(), "DELETE FROM devices WHERE device_id = 1");
  EXPECT_EQ(
      MustExec(s1.get(), "SELECT COUNT(*) FROM readings WHERE device_id = 1")
          .rows[0][0]
          .GetInt8(),
      0);
  {
    QueryResult a =
        MustExec(s1.get(), "SELECT id, device_id FROM alerts ORDER BY id");
    ASSERT_EQ(a.rows.size(), 2u);
    EXPECT_TRUE(a.rows[0][1].IsNull());
    EXPECT_EQ(a.rows[1][1].GetInt4(), 3);
  }

  // `ON UPDATE CASCADE` updates cold `.pax` row (20) from device_id 2 -> 22.
  MustExec(s1.get(), "UPDATE devices SET device_id = 22 WHERE device_id = 2");
  {
    QueryResult r =
        MustExec(s1.get(), "SELECT id, device_id FROM readings ORDER BY id");
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 20);
    EXPECT_EQ(r.rows[0][1].GetInt4(), 22);
    EXPECT_EQ(r.rows[1][0].GetInt4(), 30);
    EXPECT_EQ(r.rows[1][1].GetInt4(), 3);
  }

  // 2. `REPEATABLE READ` snapshot isolation across cold mutations.
  MustExec(s1.get(), "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  EXPECT_EQ(MustExec(s1.get(),
                     "SELECT val FROM readings WHERE part_k = 1 AND id = 20")
                .rows[0][0]
                .GetInt4(),
            200);
  MustExec(s2.get(),
           "UPDATE readings SET val = 250 WHERE part_k = 1 AND id = 20");
  // s1 still observes its snapshot value `200`, and attempting to update fails
  // with `40001` (`SERIALIZATION_FAILURE`).
  EXPECT_EQ(MustExec(s1.get(),
                     "SELECT val FROM readings WHERE part_k = 1 AND id = 20")
                .rows[0][0]
                .GetInt4(),
            200);
  EXPECT_EQ(
      ExecStatus(s1.get(),
                 "UPDATE readings SET val = 260 WHERE part_k = 1 AND id = 20")
          .sql_state(),
      SqlState::SERIALIZATION_FAILURE);
  MustExec(s1.get(), "ROLLBACK");

  // 3a. `READ COMMITTED` EPQ cold live-update refresh (`REFRESHED`).
  // RockSQL defaults to `REPEATABLE READ`, so explicitly run `s2` inside a
  // `READ COMMITTED` transaction for EPQ verification.
  MustExec(s1.get(), "BEGIN");
  MustExec(s1.get(),
           "SELECT val FROM readings WHERE part_k = 1 AND id = 30 FOR UPDATE");
  {
    std::atomic<bool> s2_done{false};
    int64_t s2_updated_rows = -1;
    Status s2_st = Status::Ok();
    std::thread t2([&]() {
      auto bres =
          s2->Execute("BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED");
      if (!bres.ok()) {
        s2_st = bres.status();
      } else {
        auto res = s2->Execute(
            "UPDATE readings SET val = val + 5 WHERE part_k = 1 AND id = 30");
        if (!res.ok()) {
          s2_st = res.status();
          (void)s2->Execute("ROLLBACK");
        } else {
          if (!res.value().empty()) {
            s2_updated_rows =
                static_cast<int64_t>(res.value().back().rows_affected);
          }
          auto cres = s2->Execute("COMMIT");
          if (!cres.ok()) {
            s2_st = cres.status();
          }
        }
      }
      s2_done.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    MustExec(s1.get(),
             "UPDATE readings SET val = 350 WHERE part_k = 1 AND id = 30");
    MustExec(s1.get(), "COMMIT");

    t2.join();
    ASSERT_TRUE(s2_done.load(std::memory_order_acquire));
    ASSERT_TRUE(s2_st.ok()) << s2_st.message();
    EXPECT_EQ(s2_updated_rows, 1);
    EXPECT_EQ(MustExec(s1.get(),
                       "SELECT val FROM readings WHERE part_k = 1 AND id = 30")
                  .rows[0][0]
                  .GetInt4(),
              355);
  }

  // 3b. `READ COMMITTED` EPQ cold tombstone (`SKIP_ROW`, zero ghost resurrection).
  MustExec(s1.get(), "BEGIN");
  MustExec(s1.get(),
           "SELECT val FROM readings WHERE part_k = 1 AND id = 30 FOR UPDATE");

  std::atomic<bool> s2_done{false};
  int64_t s2_updated_rows = -1;
  Status s2_st = Status::Ok();
  std::thread t2([&]() {
    auto bres = s2->Execute("BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED");
    if (!bres.ok()) {
      s2_st = bres.status();
    } else {
      auto res = s2->Execute(
          "UPDATE readings SET val = 999 WHERE part_k = 1 AND id = 30");
      if (!res.ok()) {
        s2_st = res.status();
        (void)s2->Execute("ROLLBACK");
      } else {
        if (!res.value().empty()) {
          s2_updated_rows =
              static_cast<int64_t>(res.value().back().rows_affected);
        }
        auto cres = s2->Execute("COMMIT");
        if (!cres.ok()) {
          s2_st = cres.status();
        }
      }
    }
    s2_done.store(true, std::memory_order_release);
  });

  // Give t2 time to block on the row lock held by s1, then delete row 30 and
  // commit so t2 wakes up into `CheckPostLockRow` -> `IsColdPatchTombstone` ->
  // `SKIP_ROW`!
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  MustExec(s1.get(), "DELETE FROM readings WHERE part_k = 1 AND id = 30");
  MustExec(s1.get(), "COMMIT");

  t2.join();
  ASSERT_TRUE(s2_done.load(std::memory_order_acquire));
  ASSERT_TRUE(s2_st.ok()) << s2_st.message();
  EXPECT_EQ(s2_updated_rows, 0);
  EXPECT_EQ(
      MustExec(s1.get(),
               "SELECT COUNT(*) FROM readings WHERE part_k = 1 AND id = 30")
          .rows[0][0]
          .GetInt8(),
      0);

  // 4. Streaming `S_patch` O(1)-RAM fallback verification on a real cold child.
  for (int i = 100; i < 120; ++i) {
    MustExec(s1.get(), "INSERT INTO readings VALUES (1, " + std::to_string(i) +
                           ", 3, " + std::to_string(i * 10) + ")");
  }
  {
    auto cold_tbl = db->catalog()->GetTable("public", "readings_p1").value();
    auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                         AccessMode::READ_ONLY);
    ColumnarScanSession scan(db->columnar_manager());
    TableScanRequest req;
    req.table = cold_tbl;
    req.txn = rtxn.get();
    req.projected_col_indices = {1, 3};
    req.memory_pool = db->memory_pool();
    // Tiny ceiling (`64` bytes) forces O(1)-RAM streaming `S_patch` fallback!
    req.max_in_memory_patch_bytes = 64;

    ASSERT_TRUE(scan.Open(req).ok());
    EXPECT_TRUE(scan.IsStreamingPatchFallback());
    EXPECT_EQ(scan.RecommendedWorkers(4), 1u);
    ASSERT_TRUE(scan.OpenWorker(0, 1).ok());

    const std::array<LogicalType, 2> scan_types = {LogicalType{TypeId::INT4},
                                                   LogicalType{TypeId::INT4}};
    DataChunk chunk;
    chunk.Initialize(scan_types);
    size_t streamed_rows = 0;
    for (;;) {
      chunk.Reset();
      ASSERT_TRUE(scan.NextChunk(0, &chunk).ok());
      if (chunk.size() == 0) {
        break;
      }
      streamed_rows += chunk.size();
    }
    scan.CloseWorker(0);
    scan.Close();
    db->txn_manager()->Abort(rtxn.get());

    // Expected: row 20 + 20 newly inserted rows (100..119) = 21 rows!
    EXPECT_EQ(streamed_rows, 21u);
  }

  // 5. `REPEATABLE READ` parent `DELETE` (`ON DELETE CASCADE`) MUST raise
  //    `40001 SERIALIZATION_FAILURE` when a concurrent writer deletes a
  //    matching cold-partition child row (`kColdPatchTombstone`) after `s1`'s
  //    snapshot began (never silently skipping post-snapshot cold deletes!).
  MustExec(s1.get(), "INSERT INTO devices VALUES (40, 'dev40')");
  MustExec(s1.get(), "INSERT INTO readings VALUES (1, 400, 40, 4000)");
  MustExec(s1.get(), "VACUUM");  // Compact row 400 into cold `.pax`.

  MustExec(s1.get(), "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  // Pin `s1`'s snapshot before `s2` deletes cold child row 400.
  EXPECT_EQ(
      MustExec(s1.get(),
               "SELECT COUNT(*) FROM readings WHERE part_k = 1 AND id = 400")
          .rows[0][0]
          .GetInt8(),
      1);
  MustExec(s2.get(), "DELETE FROM readings WHERE part_k = 1 AND id = 400");
  EXPECT_EQ(ExecStatus(s1.get(), "DELETE FROM devices WHERE device_id = 40")
                .sql_state(),
            SqlState::SERIALIZATION_FAILURE);
  MustExec(s1.get(), "ROLLBACK");
}

// =============================================================================
// Test 4: Phase 3 Deterministic Clock Auto-Tiering & Auto Patch Compaction
// =============================================================================

TEST(ColumnarTieredStorageTest,
     AutoTieringDeterministicClockAndPatchCompactionThreshold) {
  ScopedTempDir dir("stage2b_auto_tiering_phase3");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;
  cfg.partition_maintenance_interval_ms = 0;  // Manual deterministic ticks.

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  std::atomic<int64_t> fake_now{PgUsecsFromUtcDate(2026, 6, 1)};
  db->SetPartitionClockForTest(
      [&]() { return fake_now.load(std::memory_order_acquire); });

  MustExec(s1.get(),
           "CREATE TABLE telemetry ("
           "  ts TIMESTAMPTZ NOT NULL,"
           "  id INT NOT NULL,"
           "  v INT,"
           "  PRIMARY KEY (ts, id)"
           ") PARTITION BY RANGE (ts) WITH ("
           "  columnar_mode = 'tiered',"
           "  partition_interval = '1 day',"
           "  partition_precreate = 0,"
           "  columnar_tier_after = '7 days',"
           "  retention = '30 days'"
           ")");

  // Auto-create 3 daily partitions: June 1, June 2, and June 10.
  MustExec(s1.get(),
           "INSERT INTO telemetry VALUES "
           "('2026-06-01 12:00:00+00', 1, 10),"
           "('2026-06-02 12:00:00+00', 2, 20),"
           "('2026-06-10 12:00:00+00', 3, 30)");

  auto find_child_for_day = [&](const std::string& tag) {
    for (const auto& t : db->catalog()->ListTables()) {
      if (t->IsPartitionChild() &&
          t->table_name.find(tag) != std::string::npos) {
        return t;
      }
    }
    return std::shared_ptr<const TableCatalogEntry>{};
  };

  auto p_jun01 = find_child_for_day("20260601");
  auto p_jun02 = find_child_for_day("20260602");
  auto p_jun10 = find_child_for_day("20260610");
  ASSERT_NE(p_jun01, nullptr);
  ASSERT_NE(p_jun02, nullptr);
  ASSERT_NE(p_jun10, nullptr);

  // Advance clock to June 11 (cutoff = June 4):
  //   - June 1 (`upper = June 2 <= June 4`) -> eligible for auto-seal!
  //   - June 2 (`upper = June 3 <= June 4`) -> eligible for auto-seal!
  //   - June 10 (`upper = June 11 > June 4`) -> stays `HOT`!
  // Hold an active reader on `p_jun02` so background NOWAIT MDL skips it cleanly!
  fake_now.store(PgUsecsFromUtcDate(2026, 6, 11), std::memory_order_release);

  MustExec(s2.get(), "BEGIN");
  MustExec(s2.get(), "SELECT COUNT(*) FROM " + p_jun02->table_name);

  auto st1 = db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(st1.ok()) << st1.status().message();
  EXPECT_EQ(st1.value().partitions_sealed, 1u);
  EXPECT_GE(st1.value().partitions_skipped_locked, 1u);
  EXPECT_EQ(
      db->catalog()->GetTableById(p_jun01->table_id).value()->storage_tier,
      PartitionStorageTier::COLD);
  EXPECT_EQ(
      db->catalog()->GetTableById(p_jun02->table_id).value()->storage_tier,
      PartitionStorageTier::HOT);
  EXPECT_EQ(
      db->catalog()->GetTableById(p_jun10->table_id).value()->storage_tier,
      PartitionStorageTier::HOT);

  // Release s2's lock and run a second tick -> `p_jun02` seals cleanly.
  MustExec(s2.get(), "COMMIT");
  auto st2 = db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(st2.ok()) << st2.status().message();
  EXPECT_EQ(st2.value().partitions_sealed, 1u);
  EXPECT_EQ(
      db->catalog()->GetTableById(p_jun02->table_id).value()->storage_tier,
      PartitionStorageTier::COLD);
  EXPECT_EQ(
      db->catalog()->GetTableById(p_jun10->table_id).value()->storage_tier,
      PartitionStorageTier::HOT);

  // Automatic `S_patch` re-compaction trigger via
  // `rocksql.tiered_patch_compact_rows`.
  MustExec(s1.get(), "SET rocksql.tiered_patch_compact_rows = 5");
  for (int i = 10; i < 16; ++i) {
    MustExec(s1.get(),
             "INSERT INTO telemetry VALUES ('2026-06-01 13:00:00+00', " +
                 std::to_string(i) + ", " + std::to_string(i * 10) + ")");
  }

  auto st3 = db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(st3.ok()) << st3.status().message();
  EXPECT_EQ(st3.value().partitions_patch_compacted, 1u);

  {
    QueryResult tel = MustExec(
        s1.get(),
        "SELECT patch_rows, total_rows FROM pg_catalog.rocksql_columnar_tables "
        "WHERE table_name = '" +
            p_jun01->table_name + "'");
    ASSERT_EQ(tel.rows.size(), 1u);
    EXPECT_EQ(tel.rows[0][0].GetInt8(), 0);
    EXPECT_EQ(tel.rows[0][1].GetInt8(), 7);  // 1 initial + 6 late rows.
  }

  EXPECT_EQ(
      MustExec(s1.get(), "SELECT COUNT(*) FROM telemetry").rows[0][0].GetInt8(),
      9);
}

// =============================================================================
// Test 5: Real `fork() + execve()` `SIGKILL` Crash-Recovery Across All 4 Points
// =============================================================================

void RunTieredSigkillChild(const std::string& data_dir, int pipe_fd,
                           const std::string& stage) {
  DbConfig cfg;
  cfg.data_dir = data_dir;
  cfg.sync_wal = true;

  auto db_res = Database::Open(cfg);
  if (!db_res.ok()) {
    ::_exit(10);
  }
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  if (stage == "seal_phase1_crash") {
    // Seed a `TIERED` parent + child with live rows + TOAST blob while `HOT`.
    const std::string big_val(5000, 'Z');
    (void)sess->Execute(
        "CREATE TABLE crash_t (part_k INT NOT NULL, id INT NOT NULL, "
        "val TEXT, PRIMARY KEY (part_k, id)) PARTITION BY RANGE (part_k) "
        "WITH (columnar_mode = 'tiered')");
    (void)sess->Execute(
        "CREATE TABLE crash_p1 PARTITION OF crash_t "
        "FOR VALUES FROM (0) TO (100)");
    (void)sess->Execute(
        "INSERT INTO crash_t VALUES (1, 1, 'alpha'), "
        "(1, 2, '" +
        big_val + "'), (1, 3, 'gamma')");

    const char ready = 'R';
    WriteExactFd(pipe_fd, &ready, 1);

    // Arm crash hook right before Phase-2 commit -> triggers `raise(SIGKILL)`
    // inside `TieredStorageManager::SealPartitionToCold`!
    ::setenv(kEnvCrashPoint, "seal_phase1_before_commit", 1);
    (void)sess->Execute("ALTER TABLE crash_p1 SET (columnar_tier = 'cold')");
    ::_exit(11);  // Unreachable; child must die via SIGKILL.
  }

  if (stage == "post_seal_and_patch") {
    ::unsetenv(kEnvCrashPoint);
    if (!sess->Execute("ALTER TABLE crash_p1 SET (columnar_tier = 'cold')")
             .ok()) {
      ::_exit(20);
    }
    const std::string big_patch(5500, 'P');
    if (!sess->Execute("INSERT INTO crash_t VALUES (1, 4, '" + big_patch + "')")
             .ok()) {
      ::_exit(21);
    }
    if (!sess->Execute("UPDATE crash_t SET val = 'alpha_v2' "
                       "WHERE part_k = 1 AND id = 1")
             .ok()) {
      ::_exit(22);
    }
    if (!sess->Execute("DELETE FROM crash_t WHERE part_k = 1 AND id = 3")
             .ok()) {
      ::_exit(23);
    }
    const char ready = 'R';
    WriteExactFd(pipe_fd, &ready, 1);
    (void)::raise(SIGKILL);
    ::_exit(24);
  }

  if (stage == "thaw_phase1_crash") {
    const char ready = 'R';
    WriteExactFd(pipe_fd, &ready, 1);

    // Arm crash hook right after Phase-1 wrote `thaw_staging:<S_hot>` + `S_hot`
    // rows -> triggers `raise(SIGKILL)` inside `ThawPartitionToHot`!
    ::setenv(kEnvCrashPoint, "thaw_phase1_before_commit", 1);
    (void)sess->Execute("ALTER TABLE crash_p1 SET (columnar_tier = 'hot')");
    ::_exit(31);
  }

  if (stage == "post_thaw") {
    ::unsetenv(kEnvCrashPoint);
    if (!sess->Execute("ALTER TABLE crash_p1 SET (columnar_tier = 'hot')")
             .ok()) {
      ::_exit(40);
    }
    const char ready = 'R';
    WriteExactFd(pipe_fd, &ready, 1);
    (void)::raise(SIGKILL);
    ::_exit(41);
  }

  ::_exit(99);
}

TEST(ColumnarTieredStorageTest,
     SigkillCrashRecoverySealPatchAndThawStagingCleanup) {
  if (const char* is_child = std::getenv(kEnvTieredChild);
      is_child != nullptr && std::strcmp(is_child, "1") == 0) {
    const char* dir_env = std::getenv(kEnvTieredDir);
    const char* fd_env = std::getenv(kEnvTieredPipeFd);
    const char* stage_env = std::getenv(kEnvTieredStage);
    if (dir_env == nullptr || fd_env == nullptr || stage_env == nullptr) {
      ::_exit(2);
    }
    RunTieredSigkillChild(dir_env, std::atoi(fd_env), stage_env);
    ::_exit(3);
  }

  const std::string exe = CurrentExecutablePath();
  ASSERT_FALSE(exe.empty());

  ScopedTempDir dir("stage2b_sigkill");

  auto spawn_and_wait_sigkill = [&](const std::string& stage) {
    int fds[2] = {-1, -1};
    ASSERT_EQ(::pipe(fds), 0);

    std::vector<std::string> arg_storage = {
        exe,
        "--gtest_filter=ColumnarTieredStorageTest."
        "SigkillCrashRecoverySealPatchAndThawStagingCleanup",
    };
    std::vector<char*> argv;
    for (std::string& a : arg_storage) {
      argv.push_back(a.data());
    }
    argv.push_back(nullptr);

    std::vector<std::string> env_storage;
    if (char** env = CurrentEnviron(); env != nullptr) {
      for (char** p = env; *p != nullptr; ++p) {
        const std::string_view e(*p);
        if (e.starts_with(std::string(kEnvTieredChild) + "=") ||
            e.starts_with(std::string(kEnvTieredDir) + "=") ||
            e.starts_with(std::string(kEnvTieredPipeFd) + "=") ||
            e.starts_with(std::string(kEnvTieredStage) + "=") ||
            e.starts_with(std::string(kEnvCrashPoint) + "=")) {
          continue;
        }
        env_storage.emplace_back(e);
      }
    }
    env_storage.push_back(std::string(kEnvTieredChild) + "=1");
    env_storage.push_back(std::string(kEnvTieredDir) + "=" + dir.path);
    env_storage.push_back(std::string(kEnvTieredPipeFd) + "=" +
                          std::to_string(fds[1]));
    env_storage.push_back(std::string(kEnvTieredStage) + "=" + stage);

    std::vector<char*> envp;
    for (std::string& kv : env_storage) {
      envp.push_back(kv.data());
    }
    envp.push_back(nullptr);

    const pid_t pid = ::fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      ::close(fds[0]);
      const int dn = ::open("/dev/null", O_WRONLY);
      if (dn >= 0) {
        (void)::dup2(dn, STDOUT_FILENO);
        ::close(dn);
      }
      ::execve(exe.c_str(), argv.data(), envp.data());
      ::_exit(127);
    }

    ::close(fds[1]);
    char ready = 0;
    const bool got_signal =
        ReadExactFdWithTimeout(fds[0], &ready, 1, /*timeout_ms=*/30000);
    ::close(fds[0]);

    int wstatus = 0;
    while (::waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {}
    ASSERT_TRUE(got_signal) << "stage=" << stage << " wstatus=" << wstatus;
    EXPECT_EQ(ready, 'R');
    ASSERT_TRUE(WIFSIGNALED(wstatus)) << "stage=" << stage;
    EXPECT_EQ(WTERMSIG(wstatus), SIGKILL) << "stage=" << stage;
  };

  const std::string big_val(5000, 'Z');
  const std::string big_patch(5500, 'P');

  // --- Stage 1: SIGKILL mid-Phase-1 Seal -> orphan `.pax` swept, still HOT ---
  {
    spawn_and_wait_sigkill("seal_phase1_crash");
    EXPECT_GE(CountPaxFilesUnder((fs::path(dir.path) / "columnar").string()),
              1u);

    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    auto p1 = db->catalog()->GetTable("public", "crash_p1").value();
    EXPECT_EQ(p1->storage_tier, PartitionStorageTier::HOT);
    EXPECT_EQ(CountPaxFilesUnder((fs::path(dir.path) / "columnar").string()),
              0u);

    QueryResult qr =
        MustExec(sess.get(), "SELECT id, val FROM crash_t ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][1].GetText(), "alpha");
    EXPECT_EQ(qr.rows[1][1].GetText(), big_val);
    EXPECT_EQ(qr.rows[2][1].GetText(), "gamma");
  }

  // --- Stage 2: SIGKILL post-Phase-2 Seal + `S_patch` DML & tombstones ---
  {
    spawn_and_wait_sigkill("post_seal_and_patch");

    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    auto p1 = db->catalog()->GetTable("public", "crash_p1").value();
    EXPECT_EQ(p1->storage_tier, PartitionStorageTier::COLD);
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  p1->pax_ledger_artifact_id),
              1u);

    QueryResult qr =
        MustExec(sess.get(), "SELECT id, val FROM crash_t ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetText(), "alpha_v2");
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(qr.rows[1][1].GetText(), big_val);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 4);
    EXPECT_EQ(qr.rows[2][1].GetText(), big_patch);
  }

  // --- Stage 3: SIGKILL mid-Phase-1 Thaw -> `thaw_staging:` swept, still COLD ---
  {
    spawn_and_wait_sigkill("thaw_phase1_crash");

    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    // Verify `Catalog::Load()` swept every `cf_sys["thaw_staging:*"]` marker!
    auto sys_iter =
        db->engine()->NewSysPrefixIterator(Catalog::kThawStagingKeyPrefix);
    ASSERT_NE(sys_iter, nullptr);
    EXPECT_FALSE(sys_iter->Valid());

    auto p1 = db->catalog()->GetTable("public", "crash_p1").value();
    EXPECT_EQ(p1->storage_tier, PartitionStorageTier::COLD);

    QueryResult qr =
        MustExec(sess.get(), "SELECT id, val FROM crash_t ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][1].GetText(), "alpha_v2");
    EXPECT_EQ(qr.rows[1][1].GetText(), big_val);
    EXPECT_EQ(qr.rows[2][1].GetText(), big_patch);
  }

  // --- Stage 4: SIGKILL post-Phase-2 Thaw -> retired `.pax` swept, now HOT ---
  {
    spawn_and_wait_sigkill("post_thaw");

    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    auto p1 = db->catalog()->GetTable("public", "crash_p1").value();
    EXPECT_EQ(p1->storage_tier, PartitionStorageTier::HOT);
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  p1->pax_ledger_artifact_id),
              0u);
    EXPECT_EQ(CountPaxFilesUnder((fs::path(dir.path) / "columnar").string()),
              0u);

    QueryResult qr =
        MustExec(sess.get(), "SELECT id, val FROM crash_t ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][1].GetText(), "alpha_v2");
    EXPECT_EQ(qr.rows[1][1].GetText(), big_val);
    EXPECT_EQ(qr.rows[2][1].GetText(), big_patch);
  }
}

// =============================================================================
// Test 6: Concurrent Phase-1 Tail-Delta Replay (Seal / Compact / Thaw),
//         Zero TOAST Blob Leaks, Direct-Child Mode Guard, and GLOBAL_ADMIN GUCs
// =============================================================================

TEST(ColumnarTieredStorageTest,
     OnlineConcurrentTailDeltasToastAndDirectChildGuard) {
  ScopedTempDir dir("stage2b_online_tail_deltas");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.partition_maintenance_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  // 1. Verify direct partition-child `columnar_mode` / `columnar_hot_replica` /
  //    `columnar_tier_after` mutations and removed legacy `columnar_replica`
  //    option are rejected.
  MustExec(s1.get(),
           "CREATE TABLE plain_p (part_k INT NOT NULL, id INT NOT NULL, "
           "PRIMARY KEY (part_k, id)) PARTITION BY RANGE (part_k)");
  MustExec(s1.get(),
           "CREATE TABLE plain_p1 PARTITION OF plain_p "
           "FOR VALUES FROM (0) TO (100)");
  EXPECT_EQ(ExecStatus(s1.get(),
                       "ALTER TABLE plain_p1 SET (columnar_mode = 'tiered')")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  MustExec(s1.get(),
           "CREATE TABLE tail_t ("
           "  part_k INT NOT NULL, id INT NOT NULL, payload TEXT, "
           "  PRIMARY KEY (part_k, id)"
           ") PARTITION BY RANGE (part_k) "
           "WITH (columnar_mode = 'tiered', columnar_hot_replica = false)");
  MustExec(s1.get(),
           "CREATE TABLE tail_p1 PARTITION OF tail_t "
           "FOR VALUES FROM (0) TO (100)");

  EXPECT_EQ(
      ExecStatus(s1.get(), "ALTER TABLE tail_p1 SET (columnar_mode = 'none')")
          .sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ExecStatus(s1.get(), "ALTER TABLE tail_p1 RESET (columnar_mode)")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(
      ExecStatus(s1.get(), "ALTER TABLE tail_p1 SET (columnar_replica = true)")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecStatus(s1.get(),
                       "ALTER TABLE tail_p1 SET (columnar_hot_replica = true)")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      ExecStatus(s1.get(),
                 "ALTER TABLE tail_p1 SET (columnar_tier_after = '7 days')")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  // 2. Verify `GLOBAL_ADMIN` semantics for `rocksql.tiered_patch_compact_*`.
  MustExec(s1.get(), "BEGIN");
  EXPECT_EQ(
      ExecStatus(s1.get(), "SET LOCAL rocksql.tiered_patch_compact_rows = 128")
          .sql_state(),
      SqlState::CANT_CHANGE_RUNTIME_PARAM);
  MustExec(s1.get(), "ROLLBACK");

  MustExec(s1.get(), "SET rocksql.tiered_patch_compact_rows = 256");
  EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.tiered_patch_compact_rows")
                .rows[0][0]
                .GetText(),
            "256");
  // `RESET ALL` preserves `GLOBAL_ADMIN` knobs; explicit `RESET` restores
  // startup default (`8192`).
  MustExec(s2.get(), "RESET ALL");
  EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.tiered_patch_compact_rows")
                .rows[0][0]
                .GetText(),
            "256");
  MustExec(s1.get(), "RESET rocksql.tiered_patch_compact_rows");
  EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.tiered_patch_compact_rows")
                .rows[0][0]
                .GetText(),
            "8192");

  // 3. Deterministic Phase-1 `(t0, switch_ts]` concurrent tail-delta replay
  //    across ALL THREE online transitions (`Seal`, `Compact`, `Thaw`),
  //    exercising `INSERT`, `UPDATE`, and `DELETE` on incompressible 6-7 KB
  //    external `cf_blob` TOAST payloads!
  auto make_incompressible = [](uint32_t seed, size_t len) -> std::string {
    std::string out;
    out.resize(len);
    uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 1u;
    static constexpr char kAlphabet[] =
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-";
    for (size_t i = 0; i < len; ++i) {
      s = s * 6364136223846793005ULL + 1442695040888963407ULL;
      out[i] = kAlphabet[(s >> 58) & 63u];
    }
    return out;
  };
  const std::string toast_1 = make_incompressible(1, 6000);
  const std::string toast_2 = make_incompressible(2, 6100);
  const std::string toast_3 = make_incompressible(3, 6200);
  const std::string toast_upd_seal = make_incompressible(4, 6500);
  const std::string toast_ins_seal = make_incompressible(5, 6600);
  const std::string toast_upd_compact = make_incompressible(6, 6700);
  const std::string toast_ins_compact = make_incompressible(7, 6800);
  const std::string toast_upd_thaw = make_incompressible(8, 6900);
  const std::string toast_ins_thaw = make_incompressible(9, 7000);

  MustExec(s1.get(), "INSERT INTO tail_t VALUES (10, 1, '" + toast_1 + "')");
  MustExec(s1.get(), "INSERT INTO tail_t VALUES (10, 2, '" + toast_2 + "')");
  MustExec(s1.get(), "INSERT INTO tail_t VALUES (10, 3, '" + toast_3 + "')");

  const uint32_t p1_tid =
      db->catalog()->GetTable("public", "tail_p1").value()->table_id;

  // --- 3a. Concurrent tail deltas during `SealPartitionToCold` ---
  bool seal_hook_fired = false;
  db->tiered_storage()->SetPhase1CompleteHookForTest([&](std::string_view op) {
    if (op != "seal" || seal_hook_fired) {
      return;
    }
    seal_hook_fired = true;
    MustExec(s2.get(), "UPDATE tail_t SET payload = '" + toast_upd_seal +
                           "' WHERE part_k = 10 AND id = 1");
    MustExec(s2.get(), "DELETE FROM tail_t WHERE part_k = 10 AND id = 2");
    MustExec(s2.get(),
             "INSERT INTO tail_t VALUES (10, 4, '" + toast_ins_seal + "')");
  });

  auto seal_res = db->tiered_storage()->SealPartitionToCold(p1_tid);
  db->tiered_storage()->SetPhase1CompleteHookForTest(nullptr);
  ASSERT_TRUE(seal_res.ok()) << seal_res.status().message();
  EXPECT_TRUE(seal_hook_fired);
  EXPECT_TRUE(seal_res.value().transitioned);
  EXPECT_EQ(seal_res.value().tail_deltas_replayed, 3u);

  // `S_patch` counter must reflect strictly the 3 replayed tail deltas (not
  // old `S_old` writes).
  EXPECT_EQ(db->catalog()->GetColdPatchCounters(p1_tid).first, 3u);

  // Verify live data (including re-externalized TOAST blobs under `S_patch`)
  // AFTER `S_old` / `0x04[S_old]` is retired and reclaimed!
  {
    QueryResult qr =
        MustExec(s1.get(), "SELECT id, payload FROM tail_t ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetText(), toast_upd_seal);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 3);
    EXPECT_EQ(qr.rows[1][1].GetText(), toast_3);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 4);
    EXPECT_EQ(qr.rows[2][1].GetText(), toast_ins_seal);
  }

  // --- 3b. Concurrent tail deltas during `CompactColdPartitionPatches` ---
  bool compact_hook_fired = false;
  db->tiered_storage()->SetPhase1CompleteHookForTest([&](std::string_view op) {
    if (op != "compact" || compact_hook_fired) {
      return;
    }
    compact_hook_fired = true;
    MustExec(s2.get(), "UPDATE tail_t SET payload = '" + toast_upd_compact +
                           "' WHERE part_k = 10 AND id = 3");
    MustExec(s2.get(), "DELETE FROM tail_t WHERE part_k = 10 AND id = 4");
    MustExec(s2.get(),
             "INSERT INTO tail_t VALUES (10, 5, '" + toast_ins_compact + "')");
  });

  auto compact_res = db->tiered_storage()->CompactColdPartitionPatches(
      p1_tid, /*force_if_any_patch_or_stale_order=*/true);
  db->tiered_storage()->SetPhase1CompleteHookForTest(nullptr);
  ASSERT_TRUE(compact_res.ok()) << compact_res.status().message();
  EXPECT_TRUE(compact_hook_fired);
  EXPECT_TRUE(compact_res.value().transitioned);
  EXPECT_EQ(compact_res.value().tail_deltas_replayed, 3u);
  EXPECT_EQ(db->catalog()->GetColdPatchCounters(p1_tid).first, 3u);

  {
    QueryResult qr =
        MustExec(s1.get(), "SELECT id, payload FROM tail_t ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetText(), toast_upd_seal);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 3);
    EXPECT_EQ(qr.rows[1][1].GetText(), toast_upd_compact);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 5);
    EXPECT_EQ(qr.rows[2][1].GetText(), toast_ins_compact);
  }

  // --- 3c. Concurrent tail deltas during `ThawPartitionToHot` (+ zero TOAST
  //     blob leak under `0x04[S_hot]`!) ---
  bool thaw_hook_fired = false;
  db->tiered_storage()->SetPhase1CompleteHookForTest([&](std::string_view op) {
    if (op != "thaw" || thaw_hook_fired) {
      return;
    }
    thaw_hook_fired = true;
    MustExec(s2.get(), "UPDATE tail_t SET payload = '" + toast_upd_thaw +
                           "' WHERE part_k = 10 AND id = 1");
    MustExec(s2.get(), "DELETE FROM tail_t WHERE part_k = 10 AND id = 5");
    MustExec(s2.get(),
             "INSERT INTO tail_t VALUES (10, 6, '" + toast_ins_thaw + "')");
  });

  auto thaw_res = db->tiered_storage()->ThawPartitionToHot(p1_tid);
  db->tiered_storage()->SetPhase1CompleteHookForTest(nullptr);
  ASSERT_TRUE(thaw_res.ok()) << thaw_res.status().message();
  EXPECT_TRUE(thaw_hook_fired);
  EXPECT_TRUE(thaw_res.value().transitioned);
  EXPECT_EQ(thaw_res.value().tail_deltas_replayed, 3u);

  // Reclaim all retired generations (`S_old`, `S_patch_old`) and verify all 3
  // surviving rows and their 6-7 KB TOAST payloads read cleanly from `S_hot`.
  MustExec(s1.get(), "VACUUM");
  {
    QueryResult qr =
        MustExec(s1.get(), "SELECT id, payload FROM tail_t ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetText(), toast_upd_thaw);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 3);
    EXPECT_EQ(qr.rows[1][1].GetText(), toast_upd_compact);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 6);
    EXPECT_EQ(qr.rows[2][1].GetText(), toast_ins_thaw);
  }

  // Verify ZERO leaked Phase-1 TOAST blobs under `0x04[S_hot]`: exactly 3 live
  // rows each have 1 external TOAST blob -> visible blob count MUST equal 3!
  {
    auto p1_hot = db->catalog()->GetTable("public", "tail_p1").value();
    ASSERT_EQ(p1_hot->storage_tier, PartitionStorageTier::HOT);
    const std::string blob_prefix =
        KeyCodec::EncodeBlobTablePrefix(p1_hot->effective_storage_id());
    const std::string blob_end = KeyCodec::PrefixUpperBound(blob_prefix);
    const uint64_t vis_ts = db->txn_manager()->CurrentTimestamp();
    auto it = db->engine()->NewStorageIterator(blob_prefix, vis_ts, blob_prefix,
                                               blob_end, kOlapScanReadOptions);
    ASSERT_NE(it, nullptr);
    size_t live_blob_count = 0;
    for (it->Seek(blob_prefix); it->Valid(); it->Next()) {
      if (!it->Key().starts_with(blob_prefix)) {
        break;
      }
      ++live_blob_count;
    }
    EXPECT_EQ(live_blob_count, 3u);
  }
}

}  // namespace
}  // namespace rocksql
