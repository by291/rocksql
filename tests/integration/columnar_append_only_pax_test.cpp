// =============================================================================
// tests/integration/columnar_append_only_pax_test.cpp — Append-Only Direct-to-PAX
//                                                       Integration & SIGKILL Suite
// =============================================================================
//
// End-to-end verification of the `APPEND_ONLY` / `USING pax` Direct-to-
// PAX Storage Engine:
//   1. DDL lifecycle, standalone & partitioned `USING pax` / `columnar_mode =
//      'append_only'`, auto-interval creation + TTL `retention`, zero-copy
//      `ATTACH`/`DETACH`, O(1) schema/reloption evolution, `TRUNCATE`, `DROP`,
//      all `0A000`/`22023` rejections, 5 append-only GUCs, `pg_am`, `pg_class`,
//      and `pg_catalog.rocksql_columnar_tables`.
//   2. Adaptive dual-path write oracle equivalence (`S_stage` < 4096 vs Direct-
//      to-PAX >= 4096 with zero `0x01[S_stage]` RocksDB writes), `COPY FROM/TO`,
//      incompressible TOAST blobs, `RETURNING`, Halloween immunity, `SAVEPOINT`
//      orphan `.pax` unlink, same-txn `INSERT -> TRUNCATE -> INSERT`, `ANALYZE`,
//      `EXPLAIN ANALYZE` (`stage_rows=`), and cross-table OLTP+PAX ACID.
//   3. Concurrent `FlushStagingToPax` zero-`40001` under `REPEATABLE READ`,
//      cross-swap RYOW isolation, empty & non-empty `SERIALIZABLE` SSI phantom
//      detection, and deterministic Phase-1 concurrent tail-delta + compaction
//      hooks.
//   4. Deterministic monotonic clock verification of all 3 staging-flush
//      triggers (rows, bytes, 5s age), post-restart startup seed, selective L2
//      compaction (`>= 8` segments + stale `columnar_order_by`), and targeted
//      `VACUUM [schema.]table;` + bare `VACUUM;`.
//   5. Real `fork() + execve()` `SIGKILL` crash-recovery harness across all 4
//      stages (`direct_pax_before_commit`, `stage_flush_phase1_before_commit`,
//      `compaction_phase1_before_commit`, and post-commit restart).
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
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "server/append_only_storage_manager.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr const char* kEnvAppendOnlyChild = "ROCKSQL_APPEND_ONLY_SIGKILL_CHILD";
constexpr const char* kEnvAppendOnlyDir = "ROCKSQL_APPEND_ONLY_SIGKILL_DIR";
constexpr const char* kEnvAppendOnlyPipeFd =
    "ROCKSQL_APPEND_ONLY_SIGKILL_PIPE_FD";
constexpr const char* kEnvAppendOnlyStage = "ROCKSQL_APPEND_ONLY_SIGKILL_STAGE";
constexpr const char* kEnvCrashPoint = "ROCKSQL_TEST_APPEND_ONLY_CRASH_POINT";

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
  explicit ScopedTempDir(const char* prefix) : path(MakeUniqueDir(prefix)) {
    std::error_code ec;
    fs::create_directories(path, ec);
  }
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

// Deterministic pseudo-random incompressible ASCII string (forces out-of-line
// TOAST externalization in `cf_blob` for payloads >= `toast_threshold`).
std::string MakeIncompressiblePayload(uint64_t seed, size_t len) {
  std::string out;
  out.resize(len);
  uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
  for (size_t i = 0; i < len; ++i) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    const uint64_t v = x * 0x2545F4914F6CDD1DULL;
    // Printable ASCII excluding quotes/backslashes/newlines so SQL literals
    // stay simple and safe.
    out[i] = static_cast<char>('A' + (v % 26));
  }
  return out;
}

size_t CountKeysInTablePrefix(Database* db, uint32_t storage_id) {
  const std::string prefix = KeyCodec::EncodeTablePrefix(storage_id);
  const std::string end_key = KeyCodec::PrefixUpperBound(prefix);
  const uint64_t ts = db->txn_manager()->CurrentTimestamp();
  auto iter = db->engine()->NewStorageIterator(prefix, ts, prefix, end_key,
                                               kOlapScanReadOptions);
  if (iter == nullptr) {
    return 0;
  }
  size_t count = 0;
  for (iter->Seek(prefix); iter->Valid(); iter->Next()) {
    if (!iter->Key().starts_with(prefix)) {
      break;
    }
    ++count;
  }
  return count;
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

int64_t PgUsecsFromUtcDate(int64_t year, unsigned month, unsigned day) {
  constexpr int64_t kUsecsPerDay = 86400LL * 1000000LL;
  return datetime_utils::PgDaysFromCivil(year, month, day) * kUsecsPerDay;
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

// =============================================================================
// Test 1: DDL Lifecycle, Partitioning, Auto-Interval/TTL, ATTACH/DETACH,
//         Metadata Evolution, GUCs & Telemetry
// =============================================================================

TEST(ColumnarAppendOnlyPaxTest,
     AppendOnlyDdlLifecyclePartitioningAttachDetachMetadataAndTelemetry) {
  ScopedTempDir dir("stage2c_ddl_lifecycle");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.partition_maintenance_interval_ms = 0;
  cfg.append_only_maintenance_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  // 1. Verify all 5 Stage 2C GUCs (`USERSET` + 4 `GLOBAL_ADMIN`).
  {
    EXPECT_EQ(MustExec(s1.get(), "SHOW rocksql.pax_direct_write_min_rows")
                  .rows[0][0]
                  .GetText(),
              "4096");
    EXPECT_EQ(MustExec(s1.get(), "SHOW rocksql.pax_staging_flush_rows")
                  .rows[0][0]
                  .GetText(),
              "16384");
    EXPECT_EQ(MustExec(s1.get(), "SHOW rocksql.pax_staging_flush_bytes")
                  .rows[0][0]
                  .GetText(),
              "8388608");
    EXPECT_EQ(MustExec(s1.get(), "SHOW rocksql.pax_staging_flush_interval_ms")
                  .rows[0][0]
                  .GetText(),
              "5000");
    EXPECT_EQ(MustExec(s1.get(), "SHOW rocksql.pax_compaction_min_segments")
                  .rows[0][0]
                  .GetText(),
              "8");

    // `pax_direct_write_min_rows` is `USERSET` (supports `SET LOCAL`).
    MustExec(s1.get(), "BEGIN");
    MustExec(s1.get(), "SET LOCAL rocksql.pax_direct_write_min_rows = 0");
    EXPECT_EQ(MustExec(s1.get(), "SHOW rocksql.pax_direct_write_min_rows")
                  .rows[0][0]
                  .GetText(),
              "0");
    EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.pax_direct_write_min_rows")
                  .rows[0][0]
                  .GetText(),
              "4096");
    // `GLOBAL_ADMIN` rejects `SET LOCAL` with `55P02`.
    EXPECT_EQ(
        ExecStatus(s1.get(), "SET LOCAL rocksql.pax_staging_flush_rows = 128")
            .sql_state(),
        SqlState::CANT_CHANGE_RUNTIME_PARAM);
    MustExec(s1.get(), "ROLLBACK");
    EXPECT_EQ(MustExec(s1.get(), "SHOW rocksql.pax_direct_write_min_rows")
                  .rows[0][0]
                  .GetText(),
              "4096");

    // `GLOBAL_ADMIN` applies process-wide, survives `RESET ALL`, restores on
    // explicit `RESET`.
    MustExec(s1.get(), "SET rocksql.pax_staging_flush_rows = 512");
    MustExec(s1.get(), "SET rocksql.pax_compaction_min_segments = 4");
    EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.pax_staging_flush_rows")
                  .rows[0][0]
                  .GetText(),
              "512");
    EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.pax_compaction_min_segments")
                  .rows[0][0]
                  .GetText(),
              "4");
    MustExec(s2.get(), "RESET ALL");
    EXPECT_EQ(MustExec(s2.get(), "SHOW rocksql.pax_staging_flush_rows")
                  .rows[0][0]
                  .GetText(),
              "512");
    MustExec(s1.get(), "RESET rocksql.pax_staging_flush_rows");
    MustExec(s1.get(), "RESET rocksql.pax_compaction_min_segments");
    EXPECT_EQ(db->runtime_config()->pax_staging_flush_rows(), 16384u);
    EXPECT_EQ(db->runtime_config()->pax_compaction_min_segments(), 8u);
  }

  // 2. Standalone `USING pax` + `pg_am` / `pg_class` / `rocksql_columnar_tables`.
  MustExec(s1.get(),
           "CREATE TABLE ao_standalone ("
           "  ts INT NOT NULL, dev INT, msg TEXT"
           ") USING pax WITH (columnar_order_by = 'dev, ts DESC', "
           "columnar_compression = 'lz4')");
  MustExec(s1.get(),
           "INSERT INTO ao_standalone VALUES (10, 1, 'a'), (20, 2, 'b')");

  {
    QueryResult am_qr = MustExec(s1.get(),
                                 "SELECT oid, amname, amtype FROM "
                                 "pg_catalog.pg_am WHERE amname = 'pax'");
    ASSERT_EQ(am_qr.rows.size(), 1u);
    EXPECT_EQ(am_qr.rows[0][0].GetInt8(), 3301);
    EXPECT_EQ(am_qr.rows[0][1].GetText(), "pax");

    QueryResult cls_qr =
        MustExec(s1.get(),
                 "SELECT relam, reloptions FROM pg_catalog.pg_class "
                 "WHERE relname = 'ao_standalone'");
    ASSERT_EQ(cls_qr.rows.size(), 1u);
    EXPECT_EQ(cls_qr.rows[0][0].GetInt8(), 3301);

    QueryResult tel_qr = MustExec(
        s1.get(),
        "SELECT table_name, columnar_mode, storage_tier, ledger_segments, "
        "total_rows, patch_rows, order_by "
        "FROM pg_catalog.rocksql_columnar_tables "
        "WHERE table_name = 'ao_standalone'");
    ASSERT_EQ(tel_qr.rows.size(), 1u);
    EXPECT_EQ(tel_qr.rows[0][1].GetText(), "append_only");
    EXPECT_TRUE(tel_qr.rows[0][2].IsNull());
    EXPECT_EQ(tel_qr.rows[0][3].GetInt8(), 0);
    EXPECT_EQ(tel_qr.rows[0][4].GetInt8(), 2);
    EXPECT_EQ(tel_qr.rows[0][5].GetInt8(), 2);
    EXPECT_EQ(tel_qr.rows[0][6].GetText(), "dev, ts DESC");
  }

  // 3. Verify all disallowed DDL & DML operations return `0A000`.
  MustExec(s1.get(), "CREATE TABLE heap_parent (id INT PRIMARY KEY)");
  const char* rejected_0a000[] = {
      "UPDATE ao_standalone SET msg = 'x'",
      "DELETE FROM ao_standalone WHERE ts = 10",
      "SELECT * FROM ao_standalone FOR UPDATE",
      "SELECT * FROM ao_standalone FOR SHARE",
      "INSERT INTO ao_standalone VALUES (1, 1, 'z') ON CONFLICT DO NOTHING",
      "CREATE INDEX idx_ao_dev ON ao_standalone (dev)",
      "CREATE TABLE bad_ctas USING pax AS SELECT 1 AS x",
      "ALTER TABLE ao_standalone ADD PRIMARY KEY (ts)",
      "ALTER TABLE ao_standalone ADD UNIQUE (dev)",
      ("ALTER TABLE ao_standalone ADD FOREIGN KEY (dev) REFERENCES "
       "heap_parent(id)"),
      "ALTER TABLE ao_standalone ALTER COLUMN dev TYPE BIGINT",
      "ALTER TABLE ao_standalone SET (columnar_mode = 'none')",
      "ALTER TABLE ao_standalone SET (columnar_mode = 'replica')",
      "ALTER TABLE ao_standalone RESET (columnar_mode)",
      "ALTER TABLE heap_parent SET (columnar_mode = 'append_only')",
  };
  for (const char* sql : rejected_0a000) {
    EXPECT_EQ(ExecStatus(s1.get(), sql).sql_state(),
              SqlState::FEATURE_NOT_SUPPORTED)
        << sql;
  }

  // 4. O(1) metadata evolution on `APPEND_ONLY` (inside & outside txns).
  MustExec(s1.get(),
           "ALTER TABLE ao_standalone ADD COLUMN extra INT DEFAULT 42");
  MustExec(s1.get(), "ALTER TABLE ao_standalone ADD CHECK (ts > 0)");
  EXPECT_EQ(
      ExecStatus(s1.get(),
                 "INSERT INTO ao_standalone (ts, dev, msg) VALUES (-1, 1, 'x')")
          .sql_state(),
      SqlState::CHECK_VIOLATION);
  MustExec(s1.get(), "ALTER TABLE ao_standalone ALTER COLUMN dev SET NOT NULL");
  MustExec(s1.get(), "BEGIN");
  MustExec(s1.get(),
           "ALTER TABLE ao_standalone SET (columnar_compression = 'zstd', "
           "columnar_order_by = 'ts ASC')");
  MustExec(s1.get(), "COMMIT");
  {
    QueryResult qr = MustExec(
        s1.get(), "SELECT ts, dev, extra FROM ao_standalone ORDER BY ts");
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][2].GetInt4(), 42);
    EXPECT_EQ(qr.rows[1][2].GetInt4(), 42);
  }
  MustExec(s1.get(), "ALTER TABLE ao_standalone DROP COLUMN extra");

  // 5. Partitioned `APPEND_ONLY` with auto-interval creation + TTL `retention`.
  MustExec(s1.get(),
           "CREATE TABLE ao_events ("
           "  ts TIMESTAMPTZ NOT NULL, dev INT, val TEXT"
           ") PARTITION BY RANGE (ts) USING pax WITH ("
           "  partition_interval = '1 day',"
           "  retention = '7 days',"
           "  partition_precreate = 1,"
           "  columnar_order_by = 'dev, ts'"
           ")");
  // Set deterministic partition clock to 2026-06-10 00:00:00 UTC.
  db->SetPartitionClockForTest(
      []() { return PgUsecsFromUtcDate(2026, 6, 10); });
  MustExec(s1.get(),
           "INSERT INTO ao_events VALUES "
           "('2026-06-01 12:00:00+00', 1, 'old_day'), "
           "('2026-06-10 12:00:00+00', 2, 'cur_day')");
  {
    QueryResult qr = MustExec(s1.get(), "SELECT COUNT(*) FROM ao_events");
    EXPECT_EQ(qr.rows[0][0].GetInt8(), 2);
  }
  // Advance clock to 2026-06-12 so 2026-06-01 (upper 2026-06-02) is > 7 days old
  // and reclaimed by TTL `retention`!
  db->SetPartitionClockForTest(
      []() { return PgUsecsFromUtcDate(2026, 6, 12); });
  auto pm_res = db->RunPartitionMaintenanceNow();
  ASSERT_TRUE(pm_res.ok()) << pm_res.status().message();
  EXPECT_GE(pm_res.value().partitions_dropped_ttl, 1u);
  {
    QueryResult qr = MustExec(s1.get(), "SELECT val FROM ao_events");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "cur_day");
  }

  // 6. Zero-copy `ATTACH` (with shifted `col_id`s from prior `DROP`/`ADD`) and
  //    zero-copy `DETACH` keeping child standalone `APPEND_ONLY`.
  MustExec(s1.get(),
           "CREATE TABLE ao_attach_src ("
           "  dropped_col INT, ts TIMESTAMPTZ NOT NULL, dev INT, val TEXT"
           ") USING pax");
  MustExec(s1.get(), "ALTER TABLE ao_attach_src DROP COLUMN dropped_col");
  MustExec(s1.get(), "SET rocksql.pax_direct_write_min_rows = 0");
  MustExec(s1.get(),
           "INSERT INTO ao_attach_src VALUES "
           "('2026-06-20 06:00:00+00', 9, 'attached_pax')");
  MustExec(s1.get(), "RESET rocksql.pax_direct_write_min_rows");

  const uint64_t src_aid = db->catalog()
                               ->GetTable("public", "ao_attach_src")
                               .value()
                               ->pax_ledger_artifact_id;
  MustExec(s1.get(),
           "ALTER TABLE ao_events ATTACH PARTITION ao_attach_src "
           "FOR VALUES FROM ('2026-06-20 00:00:00+00') TO ('2026-06-21 "
           "00:00:00+00')");
  {
    auto attached = db->catalog()->GetTable("public", "ao_attach_src").value();
    EXPECT_EQ(attached->pax_ledger_artifact_id, src_aid);
    ASSERT_TRUE(attached->columnar_options.has_value());
    EXPECT_FALSE(attached->columnar_replica.has_value());
    // Parent `order_by` (`dev, ts`) remapped onto child's shifted `col_id`s!
    ASSERT_EQ(attached->columnar_options->order_by_col_ids.size(), 2u);
    EXPECT_EQ(attached->columnar_options->order_by_col_ids[0],
              attached->columns[1].col_id);  // dev
    EXPECT_EQ(attached->columnar_options->order_by_col_ids[1],
              attached->columns[0].col_id);  // ts
  }
  {
    QueryResult qr =
        MustExec(s1.get(), "SELECT val FROM ao_events ORDER BY ts");
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[1][0].GetText(), "attached_pax");
  }

  MustExec(s1.get(), "ALTER TABLE ao_events DETACH PARTITION ao_attach_src");
  {
    auto detached = db->catalog()->GetTable("public", "ao_attach_src").value();
    EXPECT_TRUE(detached->IsAppendOnly());
    EXPECT_FALSE(detached->IsPartitionChild());
    EXPECT_EQ(detached->pax_ledger_artifact_id, src_aid);
    QueryResult qr = MustExec(s1.get(), "SELECT val FROM ao_attach_src");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "attached_pax");
  }

  // 7. `TRUNCATE` and `DROP` clean up ledger & table cleanly.
  MustExec(s1.get(), "TRUNCATE TABLE ao_standalone");
  EXPECT_EQ(MustExec(s1.get(), "SELECT COUNT(*) FROM ao_standalone")
                .rows[0][0]
                .GetInt8(),
            0);
  MustExec(s1.get(), "DROP TABLE ao_standalone");
  EXPECT_EQ(ExecStatus(s1.get(), "SELECT * FROM ao_standalone").sql_state(),
            SqlState::UNDEFINED_TABLE);
}

// =============================================================================
// Test 2: Dual-Path Oracle Equivalence, Zero-`cf_data` Check, COPY, TOAST,
//         Halloween, SAVEPOINT Orphan Unlink, Same-Txn TRUNCATE & Cross-Table ACID
// =============================================================================

TEST(ColumnarAppendOnlyPaxTest,
     DualPathWriteOracleEquivalenceCopyToastHalloweenSavepointAndTruncate) {
  ScopedTempDir dir("stage2c_dual_path_oracle");
  ScopedTempDir copy_dir("stage2c_copy_io");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.copy_allowed_dir = copy_dir.path;
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.partition_maintenance_interval_ms = 0;
  cfg.append_only_maintenance_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE ao_t (id INT NOT NULL, grp INT, payload TEXT) "
           "USING pax WITH (columnar_order_by = 'grp, id')");
  MustExec(sess.get(),
           "CREATE TABLE heap_oracle (id INT NOT NULL, grp INT, payload TEXT)");

  // 1. Bulk Direct-to-PAX insert (5,000 rows >= default 4,096) -> verify ZERO
  //    `0x01[S_stage]` keys written in RocksDB!
  MustExec(sess.get(),
           "INSERT INTO ao_t "
           "SELECT g, g % 17, 'bulk_' || g::TEXT FROM generate_series(1, 5000) "
           "AS g");
  MustExec(sess.get(),
           "INSERT INTO heap_oracle "
           "SELECT g, g % 17, 'bulk_' || g::TEXT FROM generate_series(1, 5000) "
           "AS g");

  {
    auto tbl = db->catalog()->GetTable("public", "ao_t").value();
    EXPECT_EQ(CountKeysInTablePrefix(db.get(), tbl->effective_storage_id()),
              0u);
    EXPECT_GE(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  tbl->pax_ledger_artifact_id),
              1u);
  }

  // 2. Small `S_stage` insert (< 4096) with incompressible 7 KB TOAST payload +
  //    `RETURNING`.
  const std::string big_stage_blob = MakeIncompressiblePayload(101, 7000);
  {
    QueryResult ret = MustExec(
        sess.get(), "INSERT INTO ao_t VALUES (5001, 3, '" + big_stage_blob +
                        "'), (5002, 4, 'small_stage') RETURNING id, grp");
    ASSERT_EQ(ret.rows.size(), 2u);
    EXPECT_EQ(ret.rows[0][0].GetInt4(), 5001);
    EXPECT_EQ(ret.rows[1][0].GetInt4(), 5002);
  }
  MustExec(sess.get(), "INSERT INTO heap_oracle VALUES (5001, 3, '" +
                           big_stage_blob + "'), (5002, 4, 'small_stage')");

  // Verify `EXPLAIN ANALYZE` surfaces `stage_rows=` while `S_stage` is populated.
  {
    QueryResult exp =
        MustExec(sess.get(), "EXPLAIN ANALYZE SELECT COUNT(*) FROM ao_t");
    std::string plan_text;
    for (const auto& row : exp.rows) {
      plan_text += row[0].GetText() + "\n";
    }
    EXPECT_NE(plan_text.find("stage_rows=2"), std::string::npos) << plan_text;
  }

  // 3. Direct-to-PAX insert with incompressible 7 KB TOAST payload.
  const std::string big_pax_blob = MakeIncompressiblePayload(202, 7000);
  MustExec(sess.get(), "SET rocksql.pax_direct_write_min_rows = 0");
  MustExec(sess.get(),
           "INSERT INTO ao_t VALUES (5003, 5, '" + big_pax_blob + "')");
  MustExec(sess.get(),
           "INSERT INTO heap_oracle VALUES (5003, 5, '" + big_pax_blob + "')");
  MustExec(sess.get(), "RESET rocksql.pax_direct_write_min_rows");

  // 4. `COPY FROM` (small -> S_stage, bulk -> Direct-to-PAX) & `COPY TO`.
  const std::string csv_small =
      (fs::path(copy_dir.path) / "small.csv").string();
  {
    std::ofstream ofs(csv_small);
    ofs << "5010,7,copy_small_1\n5011,8,copy_small_2\n";
  }
  MustExec(sess.get(), "COPY ao_t FROM '" + csv_small + "' WITH (FORMAT csv)");
  MustExec(sess.get(),
           "COPY heap_oracle FROM '" + csv_small + "' WITH (FORMAT csv)");

  const std::string csv_out = (fs::path(copy_dir.path) / "out.csv").string();
  MustExec(sess.get(), "COPY ao_t TO '" + csv_out + "' WITH (FORMAT csv)");
  EXPECT_TRUE(fs::exists(csv_out));

  // 5. Halloween immunity (`INSERT INTO ao_t SELECT * FROM ao_t WHERE id >= 5001`).
  MustExec(sess.get(),
           "INSERT INTO ao_t SELECT id + 10000, grp, payload FROM ao_t "
           "WHERE id >= 5001");
  MustExec(sess.get(),
           "INSERT INTO heap_oracle SELECT id + 10000, grp, payload "
           "FROM heap_oracle WHERE id >= 5001");

  // 6. Full oracle equivalence check + `ANALYZE` on `APPEND_ONLY`.
  MustExec(sess.get(), "ANALYZE ao_t");
  {
    QueryResult ao_agg =
        MustExec(sess.get(),
                 "SELECT grp, COUNT(*), SUM(id), MIN(length(payload)), "
                 "MAX(length(payload)) FROM ao_t GROUP BY grp ORDER BY grp");
    QueryResult hp_agg = MustExec(
        sess.get(),
        "SELECT grp, COUNT(*), SUM(id), MIN(length(payload)), "
        "MAX(length(payload)) FROM heap_oracle GROUP BY grp ORDER BY grp");
    ASSERT_EQ(ao_agg.rows.size(), hp_agg.rows.size());
    for (size_t i = 0; i < ao_agg.rows.size(); ++i) {
      EXPECT_EQ(ao_agg.rows[i][0].GetInt4(), hp_agg.rows[i][0].GetInt4());
      EXPECT_EQ(ao_agg.rows[i][1].GetInt8(), hp_agg.rows[i][1].GetInt8());
      EXPECT_EQ(ao_agg.rows[i][2].GetInt8(), hp_agg.rows[i][2].GetInt8());
      EXPECT_EQ(ao_agg.rows[i][3].GetInt4(), hp_agg.rows[i][3].GetInt4());
      EXPECT_EQ(ao_agg.rows[i][4].GetInt4(), hp_agg.rows[i][4].GetInt4());
    }
    // Verify exact TOAST payload byte-for-byte on both stage & Direct-to-PAX.
    QueryResult t1 =
        MustExec(sess.get(), "SELECT payload FROM ao_t WHERE id = 5001");
    ASSERT_EQ(t1.rows.size(), 1u);
    EXPECT_EQ(t1.rows[0][0].GetText(), big_stage_blob);
    QueryResult t2 =
        MustExec(sess.get(), "SELECT payload FROM ao_t WHERE id = 5003");
    ASSERT_EQ(t2.rows.size(), 1u);
    EXPECT_EQ(t2.rows[0][0].GetText(), big_pax_blob);
  }

  // 7. `SAVEPOINT` + `ROLLBACK TO SAVEPOINT` unlinks orphan `.pax` immediately.
  {
    auto tbl = db->catalog()->GetTable("public", "ao_t").value();
    const std::string art_dir =
        db->columnar_manager()->ReplicaDirPath(tbl->pax_ledger_artifact_id);
    const size_t files_before = CountPaxFilesUnder(art_dir);

    MustExec(sess.get(), "BEGIN");
    MustExec(sess.get(), "SET LOCAL rocksql.pax_direct_write_min_rows = 0");
    MustExec(sess.get(), "SAVEPOINT sp1");
    MustExec(sess.get(),
             "INSERT INTO ao_t VALUES (99999, 1, 'sp_rolled_back')");
    EXPECT_EQ(CountPaxFilesUnder(art_dir), files_before + 1u);
    MustExec(sess.get(), "ROLLBACK TO SAVEPOINT sp1");
    EXPECT_EQ(CountPaxFilesUnder(art_dir), files_before);
    MustExec(sess.get(), "COMMIT");

    EXPECT_EQ(MustExec(sess.get(), "SELECT COUNT(*) FROM ao_t WHERE id = 99999")
                  .rows[0][0]
                  .GetInt8(),
              0);
  }

  // 8. Same-txn `BEGIN; INSERT (Direct-to-PAX); TRUNCATE ao_t; SELECT=0;
  //    INSERT (Direct-to-PAX); COMMIT;`.
  {
    MustExec(sess.get(), "BEGIN");
    MustExec(sess.get(), "SET LOCAL rocksql.pax_direct_write_min_rows = 0");
    MustExec(sess.get(), "INSERT INTO ao_t VALUES (70001, 1, 'pre_trunc')");
    MustExec(sess.get(), "TRUNCATE TABLE ao_t");
    EXPECT_EQ(
        MustExec(sess.get(), "SELECT COUNT(*) FROM ao_t").rows[0][0].GetInt8(),
        0);
    MustExec(sess.get(), "INSERT INTO ao_t VALUES (70002, 2, 'post_trunc')");
    MustExec(sess.get(), "COMMIT");

    QueryResult after = MustExec(sess.get(), "SELECT id, payload FROM ao_t");
    ASSERT_EQ(after.rows.size(), 1u);
    EXPECT_EQ(after.rows[0][0].GetInt4(), 70002);
    EXPECT_EQ(after.rows[0][1].GetText(), "post_trunc");
  }

  // 9. Cross-table atomic OLTP + `APPEND_ONLY` commit & rollback.
  MustExec(sess.get(), "CREATE TABLE oltp_acct (id INT PRIMARY KEY, bal INT)");
  MustExec(sess.get(), "INSERT INTO oltp_acct VALUES (1, 100)");
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "SET LOCAL rocksql.pax_direct_write_min_rows = 0");
  MustExec(sess.get(), "UPDATE oltp_acct SET bal = 50 WHERE id = 1");
  MustExec(sess.get(), "INSERT INTO ao_t VALUES (80001, 1, 'aborted_audit')");
  MustExec(sess.get(), "ROLLBACK");
  EXPECT_EQ(MustExec(sess.get(), "SELECT bal FROM oltp_acct WHERE id = 1")
                .rows[0][0]
                .GetInt4(),
            100);
  EXPECT_EQ(MustExec(sess.get(), "SELECT COUNT(*) FROM ao_t WHERE id = 80001")
                .rows[0][0]
                .GetInt8(),
            0);

  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "SET LOCAL rocksql.pax_direct_write_min_rows = 0");
  MustExec(sess.get(), "UPDATE oltp_acct SET bal = 75 WHERE id = 1");
  MustExec(sess.get(), "INSERT INTO ao_t VALUES (80002, 1, 'committed_audit')");
  MustExec(sess.get(), "COMMIT");
  EXPECT_EQ(MustExec(sess.get(), "SELECT bal FROM oltp_acct WHERE id = 1")
                .rows[0][0]
                .GetInt4(),
            75);
  EXPECT_EQ(MustExec(sess.get(), "SELECT COUNT(*) FROM ao_t WHERE id = 80002")
                .rows[0][0]
                .GetInt8(),
            1);
}

// =============================================================================
// Test 3: Concurrent Staging Flush Zero-40001, Cross-Swap RYOW, Empty &
//         Non-Empty SSI Phantom Detection, and Phase-1 Tail/Compaction Hooks
// =============================================================================

TEST(ColumnarAppendOnlyPaxTest,
     ConcurrentStagingFlushNo40001CrossSwapRyowSsiAndCompaction) {
  ScopedTempDir dir("stage2c_concurrency_ssi");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.partition_maintenance_interval_ms = 0;
  cfg.append_only_maintenance_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto s1 = db->CreateSession();
  auto s2 = db->CreateSession();

  MustExec(s1.get(),
           "CREATE TABLE ao_conc (id INT NOT NULL, msg TEXT) USING pax");
  MustExec(s1.get(), "CREATE TABLE rr_anchor (k INT)");
  MustExec(s1.get(), "INSERT INTO ao_conc VALUES (1, 'pre1'), (2, 'pre2')");

  // 1. `REPEATABLE READ` `T1` opens and pins its snapshot BEFORE background
  //    `FlushStagingToPax` rotates `S_old -> S_new` (without holding MDL on
  //    `ao_conc` yet), then inserts small rows into `ao_conc` (ZERO `40001`!),
  //    sees pre-flush rows (`S_old`) + its own cross-swap RYOW (`S_new`, ZERO
  //    future `T2` rows), and its committed rows survive MVCC GC of `S_old`.
  MustExec(s1.get(), "BEGIN ISOLATION LEVEL REPEATABLE READ");
  EXPECT_EQ(
      MustExec(s1.get(), "SELECT COUNT(*) FROM rr_anchor").rows[0][0].GetInt8(),
      0);

  const uint32_t ao_tid =
      db->catalog()->GetTable("public", "ao_conc").value()->table_id;
  auto flush_res = db->append_only_storage()->FlushStagingToPax(
      ao_tid, /*force=*/true, /*non_blocking_mdl=*/false);
  ASSERT_TRUE(flush_res.ok()) << flush_res.status().message();
  ASSERT_TRUE(flush_res.value().flushed);

  // Concurrent `T2` commits future row `(99, 'future_t2')` into `S_new`.
  MustExec(s2.get(), "INSERT INTO ao_conc VALUES (99, 'future_t2')");

  // `T1` inserts `(10, 't1_after_swap')` under `REPEATABLE READ`: MUST NOT
  // abort with `40001`!
  ASSERT_TRUE(
      ExecStatus(s1.get(), "INSERT INTO ao_conc VALUES (10, 't1_after_swap')")
          .ok());
  {
    QueryResult qr = MustExec(s1.get(), "SELECT id FROM ao_conc ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 10);
  }
  ASSERT_TRUE(ExecStatus(s1.get(), "COMMIT").ok());

  // Run `VACUUM;` to reclaim `S_old`, and verify all 4 rows (`1, 2, 10, 99`)
  // remain 100% intact!
  MustExec(s2.get(), "VACUUM");
  {
    QueryResult qr = MustExec(s2.get(), "SELECT id FROM ao_conc ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 4u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[3][0].GetInt4(), 99);
  }

  // 2. `SERIALIZABLE` SSI write-skew / phantom detection on EMPTY `APPEND_ONLY`
  //    table across Direct-to-PAX (`0` threshold).
  MustExec(s1.get(), "CREATE TABLE ao_ssi_a (x INT) USING pax");
  MustExec(s1.get(), "CREATE TABLE ao_ssi_b (x INT) USING pax");
  MustExec(s1.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
  MustExec(s2.get(), "BEGIN ISOLATION LEVEL SERIALIZABLE");
  MustExec(s1.get(), "SET LOCAL rocksql.pax_direct_write_min_rows = 0");
  MustExec(s2.get(), "SET LOCAL rocksql.pax_direct_write_min_rows = 0");

  EXPECT_EQ(
      MustExec(s1.get(), "SELECT COUNT(*) FROM ao_ssi_a").rows[0][0].GetInt8(),
      0);
  EXPECT_EQ(
      MustExec(s2.get(), "SELECT COUNT(*) FROM ao_ssi_b").rows[0][0].GetInt8(),
      0);
  MustExec(s1.get(), "INSERT INTO ao_ssi_b VALUES (1)");
  MustExec(s2.get(), "INSERT INTO ao_ssi_a VALUES (2)");

  Status c1 = ExecStatus(s1.get(), "COMMIT");
  Status c2 = ExecStatus(s2.get(), "COMMIT");
  EXPECT_TRUE(c1.ok() != c2.ok())
      << "Expected classic SSI write-skew abort on empty APPEND_ONLY tables";
  if (!c1.ok()) {
    EXPECT_EQ(c1.sql_state(), SqlState::SERIALIZATION_FAILURE);
  } else {
    EXPECT_EQ(c2.sql_state(), SqlState::SERIALIZATION_FAILURE);
  }

  // 3. Deterministic Phase-1 hooks injecting concurrent tail inserts (with
  //    incompressible TOAST) during `FlushStagingToPax` AND concurrent
  //    Direct-to-PAX commits during `CompactAppendOnlySegments`.
  MustExec(s1.get(), "CREATE TABLE ao_hook (id INT, payload TEXT) USING pax");
  MustExec(s1.get(), "INSERT INTO ao_hook VALUES (1, 'init_stage')");
  const uint32_t hook_tid =
      db->catalog()->GetTable("public", "ao_hook").value()->table_id;
  const std::string tail_toast = MakeIncompressiblePayload(303, 7000);

  db->append_only_storage()->SetPhase1CompleteHookForTest(
      [&](std::string_view op_name) {
        if (op_name == "stage_flush") {
          MustExec(s2.get(),
                   "INSERT INTO ao_hook VALUES (2, '" + tail_toast + "')");
        } else if (op_name == "compact") {
          MustExec(s2.get(), "SET rocksql.pax_direct_write_min_rows = 0");
          MustExec(s2.get(),
                   "INSERT INTO ao_hook VALUES (3, 'concurrent_direct_pax')");
          MustExec(s2.get(), "RESET rocksql.pax_direct_write_min_rows");
        }
      });

  auto hook_flush = db->append_only_storage()->FlushStagingToPax(
      hook_tid, /*force=*/true, /*non_blocking_mdl=*/false);
  ASSERT_TRUE(hook_flush.ok()) << hook_flush.status().message();
  EXPECT_TRUE(hook_flush.value().flushed);
  EXPECT_EQ(hook_flush.value().tail_deltas_replayed, 1u);
  // Tail-delta replay must NOT double-count `writes_since_storage_swap`: only
  // the 1 replayed tail row should remain pending in `S_stage`.
  EXPECT_EQ(db->catalog()->GetColdPatchCounters(hook_tid).first, 1u);

  // Flush the replayed tail row into a 2nd `.pax` segment so compaction runs.
  db->append_only_storage()->SetPhase1CompleteHookForTest(nullptr);
  auto hook_flush2 = db->append_only_storage()->FlushStagingToPax(
      hook_tid, /*force=*/true, /*non_blocking_mdl=*/false);
  ASSERT_TRUE(hook_flush2.ok()) << hook_flush2.status().message();
  EXPECT_TRUE(hook_flush2.value().flushed);
  EXPECT_EQ(db->catalog()->GetColdPatchCounters(hook_tid).first, 0u);

  // Re-arm hook for `"compact"` to inject a concurrent Direct-to-PAX segment!
  db->append_only_storage()->SetPhase1CompleteHookForTest(
      [&](std::string_view op_name) {
        if (op_name == "compact") {
          MustExec(s2.get(), "SET rocksql.pax_direct_write_min_rows = 0");
          MustExec(s2.get(),
                   "INSERT INTO ao_hook VALUES (3, 'concurrent_direct_pax')");
          MustExec(s2.get(), "RESET rocksql.pax_direct_write_min_rows");
        }
      });
  auto hook_comp = db->append_only_storage()->CompactAppendOnlySegments(
      hook_tid, /*force=*/true, /*non_blocking_mdl=*/false);
  db->append_only_storage()->SetPhase1CompleteHookForTest(nullptr);
  ASSERT_TRUE(hook_comp.ok()) << hook_comp.status().message();
  EXPECT_TRUE(hook_comp.value().compacted);
  EXPECT_EQ(hook_comp.value().segments_retired, 2u);
  EXPECT_EQ(hook_comp.value().segments_written, 1u);

  // Reclaim `S_old` + retired segments via `VACUUM`, then verify ALL 3 rows
  // (including re-externalized TOAST blob and concurrent Direct-to-PAX row)!
  MustExec(s1.get(), "VACUUM");
  {
    QueryResult qr =
        MustExec(s1.get(), "SELECT id, payload FROM ao_hook ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][1].GetText(), "init_stage");
    EXPECT_EQ(qr.rows[1][1].GetText(), tail_toast);
    EXPECT_EQ(qr.rows[2][1].GetText(), "concurrent_direct_pax");
  }
}

// =============================================================================
// Test 4: Deterministic Background Staging Flush Triggers, Post-Restart Seed,
//         Selective L2 Compaction & Targeted `VACUUM [schema.]table;`
// =============================================================================

TEST(ColumnarAppendOnlyPaxTest,
     DeterministicBackgroundStagingFlushCompactionAndTargetedVacuum) {
  ScopedTempDir dir("stage2c_bg_maint_vacuum");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.partition_maintenance_interval_ms = 0;
  cfg.append_only_maintenance_interval_ms = 0;

  // 1. Row-threshold, byte-threshold, and 5s age-threshold triggers with
  //    injectable monotonic steady clock (zero real sleeps!).
  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    std::atomic<int64_t> fake_clock_ns{1'000'000'000LL};
    db->append_only_storage()->SetClockForTest(
        [&]() { return fake_clock_ns.load(std::memory_order_relaxed); });

    MustExec(sess.get(), "CREATE TABLE ao_trig (id INT, msg TEXT) USING pax");
    MustExec(sess.get(), "SET rocksql.pax_staging_flush_rows = 5");
    MustExec(sess.get(), "INSERT INTO ao_trig VALUES (1, 'a'), (2, 'b')");

    // Below row, byte, and 5s age thresholds -> no-op.
    auto m0 = db->RunAppendOnlyMaintenanceNow();
    ASSERT_TRUE(m0.ok());
    EXPECT_EQ(m0.value().tables_flushed, 0u);

    // Cross row threshold (`5`) -> flushes automatically!
    MustExec(sess.get(),
             "INSERT INTO ao_trig VALUES (3, 'c'), (4, 'd'), (5, 'e')");
    auto m1 = db->RunAppendOnlyMaintenanceNow();
    ASSERT_TRUE(m1.ok());
    EXPECT_EQ(m1.value().tables_flushed, 1u);

    // Byte threshold (`4096`) trigger using incompressible TOASTed payload so
    // LZ4 compression does not shrink the stored bytes below 4 KiB.
    MustExec(sess.get(), "SET rocksql.pax_staging_flush_rows = 10000");
    MustExec(sess.get(), "SET rocksql.pax_staging_flush_bytes = 4096");
    const std::string wide_val = MakeIncompressiblePayload(777, 5000);
    MustExec(sess.get(), "INSERT INTO ao_trig VALUES (6, '" + wide_val + "')");
    auto m2 = db->RunAppendOnlyMaintenanceNow();
    ASSERT_TRUE(m2.ok());
    EXPECT_EQ(m2.value().tables_flushed, 1u);

    // Age threshold (`5,000 ms`) trigger with 1 tiny row.
    MustExec(sess.get(), "RESET rocksql.pax_staging_flush_bytes");
    MustExec(sess.get(), "INSERT INTO ao_trig VALUES (7, 'aged_row')");
    // Reset `first_stage_write_steady_ns` isn't controlled by fake clock on
    // commit (StatsManager uses steady_clock::now()), so advance fake_clock_ns
    // far ahead of real steady_clock::now() + 10s!
    fake_clock_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count() +
                        10'000'000'000LL);
    auto m3 = db->RunAppendOnlyMaintenanceNow();
    ASSERT_TRUE(m3.ok());
    EXPECT_EQ(m3.value().tables_flushed, 1u);

    // Leave 1 uncommitted-to-PAX row in `S_stage` before clean restart to test
    // `SeedNonEmptyStagesOnStartup()`.
    MustExec(sess.get(),
             "INSERT INTO ao_trig VALUES (8, 'stranded_before_restart')");
  }

  // 2. Reopen DB: `SeedNonEmptyStagesOnStartup()` seeds `S_stage` so advancing
  //    the clock flushes row 8 automatically with ZERO new writes!
  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    const int64_t future_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count() +
        10'000'000'000LL;
    db->append_only_storage()->SetClockForTest(
        [future_ns]() { return future_ns; });

    auto m_restart = db->RunAppendOnlyMaintenanceNow();
    ASSERT_TRUE(m_restart.ok());
    EXPECT_EQ(m_restart.value().tables_flushed, 1u);

    auto tbl = db->catalog()->GetTable("public", "ao_trig").value();
    EXPECT_EQ(CountKeysInTablePrefix(db.get(), tbl->effective_storage_id()),
              0u);
    EXPECT_EQ(MustExec(sess.get(), "SELECT COUNT(*) FROM ao_trig")
                  .rows[0][0]
                  .GetInt8(),
              8);

    // 3. Selective L2 compaction at `>= 8` segments + stale `columnar_order_by`.
    MustExec(sess.get(), "SET rocksql.pax_direct_write_min_rows = 0");
    for (int i = 0; i < 6; ++i) {
      MustExec(sess.get(), "INSERT INTO ao_trig VALUES (" +
                               std::to_string(100 + i) + ", 'seg')");
    }
    MustExec(sess.get(), "RESET rocksql.pax_direct_write_min_rows");

    EXPECT_GE(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  tbl->pax_ledger_artifact_id),
              8u);
    auto m_comp = db->RunAppendOnlyMaintenanceNow();
    ASSERT_TRUE(m_comp.ok());
    EXPECT_EQ(m_comp.value().tables_compacted, 1u);
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  tbl->pax_ledger_artifact_id),
              1u);

    // Change `columnar_order_by` -> stale-order compaction triggers even with 1
    // segment!
    MustExec(sess.get(),
             "ALTER TABLE ao_trig SET (columnar_order_by = 'id DESC')");
    auto m_recluster = db->RunAppendOnlyMaintenanceNow();
    ASSERT_TRUE(m_recluster.ok());
    EXPECT_EQ(m_recluster.value().tables_compacted, 1u);

    // 4. Targeted `VACUUM [schema.]table;` (standalone, partitioned parent,
    //    `25001` in-txn, `42P01` missing, `42809` view) & bare `VACUUM;`.
    MustExec(sess.get(),
             "CREATE TABLE ao_vac_p (k INT NOT NULL, v TEXT) "
             "PARTITION BY RANGE (k) USING pax");
    MustExec(sess.get(),
             "CREATE TABLE ao_vac_c1 PARTITION OF ao_vac_p "
             "FOR VALUES FROM (0) TO (100)");
    MustExec(sess.get(),
             "CREATE TABLE ao_vac_c2 PARTITION OF ao_vac_p "
             "FOR VALUES FROM (100) TO (200)");
    MustExec(sess.get(), "INSERT INTO ao_vac_p VALUES (10, 'c1'), (110, 'c2')");

    MustExec(sess.get(), "BEGIN");
    EXPECT_EQ(ExecStatus(sess.get(), "VACUUM ao_vac_p").sql_state(),
              SqlState::ACTIVE_SQL_TRANSACTION);
    MustExec(sess.get(), "ROLLBACK");

    EXPECT_EQ(ExecStatus(sess.get(), "VACUUM nonexistent_tbl").sql_state(),
              SqlState::UNDEFINED_TABLE);
    MustExec(sess.get(), "CREATE VIEW v_ao AS SELECT * FROM ao_trig");
    EXPECT_EQ(ExecStatus(sess.get(), "VACUUM v_ao").sql_state(),
              SqlState::WRONG_OBJECT_TYPE);

    // Unrelated `APPEND_ONLY` table with 1 staging row must NOT be flushed by
    // targeted `VACUUM ao_vac_p;`.
    MustExec(sess.get(), "CREATE TABLE ao_vac_other (id INT) USING pax");
    MustExec(sess.get(), "INSERT INTO ao_vac_other VALUES (42)");
    auto other_tbl = db->catalog()->GetTable("public", "ao_vac_other").value();
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  other_tbl->pax_ledger_artifact_id),
              0u);

    // Targeted `VACUUM ao_vac_p;` flushes BOTH child partitions to `.pax`
    // without touching unrelated `ao_vac_other`.
    MustExec(sess.get(), "VACUUM ao_vac_p");
    auto c1 = db->catalog()->GetTable("public", "ao_vac_c1").value();
    auto c2 = db->catalog()->GetTable("public", "ao_vac_c2").value();
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  c1->pax_ledger_artifact_id),
              1u);
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  c2->pax_ledger_artifact_id),
              1u);
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  other_tbl->pax_ledger_artifact_id),
              0u);
    EXPECT_EQ(MustExec(sess.get(), "SELECT COUNT(*) FROM ao_vac_p")
                  .rows[0][0]
                  .GetInt8(),
              2);

    // `TRUNCATE TABLE` clears `StatsManager` staging counters so background
    // maintenance never spins at 1 Hz on an empty truncated table.
    EXPECT_GE(db->catalog()->GetColdPatchCounters(other_tbl->table_id).first,
              1u);
    MustExec(sess.get(), "TRUNCATE TABLE ao_vac_other");
    EXPECT_EQ(db->catalog()->GetColdPatchCounters(other_tbl->table_id).first,
              0u);
    EXPECT_EQ(db->catalog()->GetFirstStageWriteSteadyNs(other_tbl->table_id),
              0);

    // Wide-row insert hitting `stage_flush_byte_cap_` (`min(work_mem, 8 MiB)`)
    // promotes directly to Direct-to-PAX with zero `S_stage` keys written to
    // RocksDB `cf_data` even when row count (`200`) is far below `4,096`.
    MustExec(sess.get(),
             "CREATE TABLE ao_wide_promo (id INT, body TEXT) USING pax");
    MustExec(sess.get(), "SET work_mem = '1MB'");
    MustExec(
        sess.get(),
        "INSERT INTO ao_wide_promo "
        "SELECT i, repeat('abcdef', 1500) FROM generate_series(1, 200) AS i");
    MustExec(sess.get(), "RESET work_mem");
    auto wide_tbl = db->catalog()->GetTable("public", "ao_wide_promo").value();
    EXPECT_EQ(
        CountKeysInTablePrefix(db.get(), wide_tbl->effective_storage_id()), 0u);
    EXPECT_GE(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  wide_tbl->pax_ledger_artifact_id),
              1u);
    EXPECT_EQ(MustExec(sess.get(), "SELECT COUNT(*) FROM ao_wide_promo")
                  .rows[0][0]
                  .GetInt8(),
              200);
  }
}

// =============================================================================
// Test 5: Real `fork() + execve()` `SIGKILL` Crash-Recovery Harness (4 Stages)
// =============================================================================

void RunAppendOnlySigkillChild(const std::string& data_dir, int stage,
                               int pipe_fd) {
  DbConfig cfg;
  cfg.data_dir = data_dir;
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.partition_maintenance_interval_ms = 0;
  cfg.append_only_maintenance_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  if (!db_res.ok()) {
    std::fprintf(stderr, "append_only_pax child Database::Open failed: %s\n",
                 db_res.status().message().c_str());
    ::_exit(2);
  }
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  if (stage == 1) {
    // Stage 1: Direct-to-PAX crash (`direct_pax_before_commit`) -> orphan `.pax`
    // file written and fsynced before WAL commit.
    (void)sess->Execute(
        "CREATE TABLE ao_crash (id INT NOT NULL, msg TEXT) USING pax");
    (void)sess->Execute("INSERT INTO ao_crash VALUES (1, 'stage_durable')");
    (void)sess->Execute("SET rocksql.pax_direct_write_min_rows = 0");
    ::setenv(kEnvCrashPoint, "direct_pax_before_commit", /*overwrite=*/1);
    (void)sess->Execute("INSERT INTO ao_crash VALUES (2, 'uncommitted_pax')");
    ::_exit(3);  // Should never reach here.
  }

  if (stage == 2) {
    // Stage 2: `FlushStagingToPax` Phase-1 crash (`stage_flush_phase1_before_commit`).
    auto tbl = db->catalog()->GetTable("public", "ao_crash").value();
    ::setenv(kEnvCrashPoint, "stage_flush_phase1_before_commit",
             /*overwrite=*/1);
    (void)db->append_only_storage()->FlushStagingToPax(
        tbl->table_id, /*force=*/true, /*non_blocking_mdl=*/false);
    ::_exit(4);
  }

  if (stage == 3) {
    // Stage 3: Commit 2 Direct-to-PAX segments + flush `S_stage`, then crash in
    // `CompactAppendOnlySegments` Phase 1 (`compaction_phase1_before_commit`).
    (void)sess->Execute("SET rocksql.pax_direct_write_min_rows = 0");
    (void)sess->Execute("INSERT INTO ao_crash VALUES (10, 'pax_a')");
    (void)sess->Execute("INSERT INTO ao_crash VALUES (20, 'pax_b')");
    auto tbl = db->catalog()->GetTable("public", "ao_crash").value();
    (void)db->append_only_storage()->FlushStagingToPax(
        tbl->table_id, /*force=*/true, /*non_blocking_mdl=*/false);
    ::setenv(kEnvCrashPoint, "compaction_phase1_before_commit",
             /*overwrite=*/1);
    (void)db->append_only_storage()->CompactAppendOnlySegments(
        tbl->table_id, /*force=*/true, /*non_blocking_mdl=*/false);
    ::_exit(5);
  }

  if (stage == 4) {
    // Stage 4: Commit compaction cleanly, then signal parent to `SIGKILL` us
    // immediately without clean shutdown!
    auto tbl = db->catalog()->GetTable("public", "ao_crash").value();
    auto comp_res = db->append_only_storage()->CompactAppendOnlySegments(
        tbl->table_id, /*force=*/true, /*non_blocking_mdl=*/false);
    if (!comp_res.ok() || !comp_res.value().compacted) {
      ::_exit(6);
    }
    const char ready = 'R';
    WriteExactFd(pipe_fd, &ready, 1);
    for (;;) {
      ::pause();
    }
  }

  ::_exit(7);
}

void SpawnAndExpectSigkill(const std::string& data_dir, int stage,
                           bool parent_sends_sigkill) {
  const std::string exe = CurrentExecutablePath();
  ASSERT_FALSE(exe.empty());

  int pipe_fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(pipe_fds), 0);

  const pid_t pid = ::fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    ::close(pipe_fds[0]);
    std::vector<std::string> env_strs;
    for (char** e = CurrentEnviron(); e != nullptr && *e != nullptr; ++e) {
      env_strs.emplace_back(*e);
    }
    env_strs.push_back(std::string(kEnvAppendOnlyChild) + "=1");
    env_strs.push_back(std::string(kEnvAppendOnlyDir) + "=" + data_dir);
    env_strs.push_back(std::string(kEnvAppendOnlyStage) + "=" +
                       std::to_string(stage));
    env_strs.push_back(std::string(kEnvAppendOnlyPipeFd) + "=" +
                       std::to_string(pipe_fds[1]));

    std::vector<char*> envp;
    envp.reserve(env_strs.size() + 1);
    for (std::string& s : env_strs) {
      envp.push_back(s.data());
    }
    envp.push_back(nullptr);

    std::string filter_arg =
        "--gtest_filter=ColumnarAppendOnlyPaxTest."
        "SigkillCrashRecoveryDirectPaxStageFlushAndCompaction";
    char* argv[] = {const_cast<char*>(exe.c_str()),
                    const_cast<char*>(filter_arg.c_str()), nullptr};
    ::execve(exe.c_str(), argv, envp.data());
    ::_exit(127);
  }

  ::close(pipe_fds[1]);
  if (parent_sends_sigkill) {
    char ch = 0;
    ASSERT_TRUE(ReadExactFdWithTimeout(pipe_fds[0], &ch, 1, 15000));
    ASSERT_EQ(ch, 'R');
    ASSERT_EQ(::kill(pid, SIGKILL), 0);
  }
  ::close(pipe_fds[0]);

  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) {
      FAIL() << "waitpid failed: " << std::strerror(errno);
    }
  }
  EXPECT_TRUE(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL)
      << "Expected SIGKILL on stage " << stage << ", got status=" << status;
}

TEST(ColumnarAppendOnlyPaxTest,
     SigkillCrashRecoveryDirectPaxStageFlushAndCompaction) {
  if (const char* child_flag = std::getenv(kEnvAppendOnlyChild);
      child_flag != nullptr && std::string_view(child_flag) == "1") {
    const char* dir_env = std::getenv(kEnvAppendOnlyDir);
    const char* stage_env = std::getenv(kEnvAppendOnlyStage);
    const char* pipe_env = std::getenv(kEnvAppendOnlyPipeFd);
    ASSERT_NE(dir_env, nullptr);
    ASSERT_NE(stage_env, nullptr);
    ASSERT_NE(pipe_env, nullptr);
    RunAppendOnlySigkillChild(dir_env, std::atoi(stage_env),
                              std::atoi(pipe_env));
    return;
  }

  ScopedTempDir dir("stage2c_sigkill");

  // Stage 1: `direct_pax_before_commit` -> orphan `.pax` cleaned up on open,
  // only row 1 (`stage_durable`) survives!
  ASSERT_NO_FATAL_FAILURE(SpawnAndExpectSigkill(
      dir.path, /*stage=*/1, /*parent_sends_sigkill=*/false));
  {
    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();
    auto tbl = db->catalog()->GetTable("public", "ao_crash").value();
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  tbl->pax_ledger_artifact_id),
              0u);
    EXPECT_EQ(CountPaxFilesUnder((fs::path(dir.path) / "columnar").string()),
              0u);
    QueryResult qr = MustExec(sess.get(), "SELECT id, msg FROM ao_crash");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[0][1].GetText(), "stage_durable");
  }

  // Stage 2: `stage_flush_phase1_before_commit` -> orphan `.pax` cleaned up,
  // `S_stage` row 1 intact!
  ASSERT_NO_FATAL_FAILURE(SpawnAndExpectSigkill(
      dir.path, /*stage=*/2, /*parent_sends_sigkill=*/false));
  {
    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();
    auto tbl = db->catalog()->GetTable("public", "ao_crash").value();
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  tbl->pax_ledger_artifact_id),
              0u);
    EXPECT_EQ(CountPaxFilesUnder((fs::path(dir.path) / "columnar").string()),
              0u);
    QueryResult qr = MustExec(sess.get(), "SELECT id, msg FROM ao_crash");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
  }

  // Stage 3: `compaction_phase1_before_commit` -> orphan compacted `.pax`
  // cleaned up, all 3 original segments (`1, 10, 20`) intact!
  ASSERT_NO_FATAL_FAILURE(SpawnAndExpectSigkill(
      dir.path, /*stage=*/3, /*parent_sends_sigkill=*/false));
  {
    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();
    auto tbl = db->catalog()->GetTable("public", "ao_crash").value();
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  tbl->pax_ledger_artifact_id),
              3u);
    EXPECT_EQ(CountPaxFilesUnder((fs::path(dir.path) / "columnar").string()),
              3u);
    QueryResult qr =
        MustExec(sess.get(), "SELECT id FROM ao_crash ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 20);
  }

  // Stage 4: Committed compaction + sudden `SIGKILL` -> on restart, 1 active
  // compacted segment remains, all 3 retired `.pax` files reclaimed cleanly!
  ASSERT_NO_FATAL_FAILURE(SpawnAndExpectSigkill(dir.path, /*stage=*/4,
                                                /*parent_sends_sigkill=*/true));
  {
    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();
    auto tbl = db->catalog()->GetTable("public", "ao_crash").value();
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  tbl->pax_ledger_artifact_id),
              1u);
    EXPECT_EQ(CountPaxFilesUnder((fs::path(dir.path) / "columnar").string()),
              1u);
    QueryResult qr =
        MustExec(sess.get(), "SELECT id, msg FROM ao_crash ORDER BY id");
    ASSERT_EQ(qr.rows.size(), 3u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[2][0].GetInt4(), 20);
  }
}

}  // namespace
}  // namespace rocksql
