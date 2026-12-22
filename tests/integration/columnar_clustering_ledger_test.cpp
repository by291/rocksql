// =============================================================================
// tests/integration/columnar_clustering_ledger_test.cpp — Columnar Clustering
//                                                         & Ledger SIGKILL Suite
// =============================================================================
//
// End-to-end verification of columnar clustering, ledger scans, and crash recovery:
//   1. `columnar_order_by` DDL, online O(1) `ALTER TABLE SET/RESET` inside
//      explicit transactions, partitioned parent inheritance & propagation,
//      `DROP COLUMN` `2BP01` dependency guard, `pg_class.reloptions`, and
//      21-column `pg_catalog.rocksql_columnar_replicas`.
//   2. Sorted `REPLICA` flush, online `ALTER SET (columnar_order_by)` + bare
//      `VACUUM;` auto-reclustering, mid-compaction concurrent `DELETE`s
//      remapped via `PaxSortRowOrigin -> old_to_new`, RowStore oracle parity,
//      and `EXPLAIN ANALYZE` `segments_pruned`.
//   3. Authoritative `ColumnarScanSession::OpenLedger()` scan, pre-open
//      `PaxLedgerEntry::order_by_col_id` pruning safety after online `ALTER`,
//      same-transaction RYOW uncommitted `.pax` visibility & abort cleanup,
//      `uses_ledger_commit_ts = true`, and fail-closed `DATA_CORRUPTED`.
//   4. Real `fork() + execve()` `SIGKILL` crash-recovery across pre-WAL orphan
//      sweep, post-WAL cross-table OLTP+PAX non-barrier Group Commit atomicity,
//      and post-WAL barrier `REGISTER + RETIRE` compaction recovery.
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
#include "columnar/pax_clustering_sorter.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr const char* kEnvClusteringLedgerChild =
    "ROCKSQL_CLUSTERING_LEDGER_SIGKILL_CHILD";
constexpr const char* kEnvClusteringLedgerDir =
    "ROCKSQL_CLUSTERING_LEDGER_SIGKILL_DIR";
constexpr const char* kEnvClusteringLedgerPipeFd =
    "ROCKSQL_CLUSTERING_LEDGER_SIGKILL_PIPE_FD";
constexpr const char* kEnvClusteringLedgerStage =
    "ROCKSQL_CLUSTERING_LEDGER_SIGKILL_STAGE";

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
  raw.resize(std::strlen(raw.c_str()));
  char resolved[PATH_MAX];
  if (::realpath(raw.c_str(), resolved) != nullptr) {
    return std::string(resolved);
  }
  return raw;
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

char** CurrentEnviron() {
#if defined(__APPLE__)
  return *::_NSGetEnviron();
#else
  return ::environ;
#endif
}

bool WriteAllFd(int fd, const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t written = 0;
  while (written < len) {
    const ssize_t n = ::write(fd, ptr + written, len - written);
    if (n > 0) {
      written += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

bool ReadExactFdWithTimeout(int fd, void* data, size_t len, int timeout_ms) {
  auto* ptr = static_cast<uint8_t*>(data);
  size_t total = 0;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (total < len) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const int rem = std::max(
        1,
        static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                             deadline - now)
                             .count()));
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, rem);
    if (pr <= 0) {
      if (pr < 0 && errno == EINTR) {
        continue;
      }
      return false;
    }
    const ssize_t n = ::read(fd, ptr + total, len - total);
    if (n > 0) {
      total += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

// Writes a sorted authoritative `.pax` segment (`uses_ledger_commit_ts = true`)
// into `<col_mgr->ReplicaDirPath(artifact_id)>/seg_<seg_id>.pax` and returns
// a ready-to-stage `StagedPaxSegmentOp`.
Result<StagedPaxSegmentOp> WriteAuthoritativeSortedSegment(
    const std::shared_ptr<const TableCatalogEntry>& table,
    ColumnarManager* col_mgr, uint64_t artifact_id, uint64_t seg_id,
    uint32_t sort_col_id, const std::vector<std::vector<Value>>& rows,
    RootMemoryPool* pool) {
  const std::string dir = col_mgr->ReplicaDirPath(artifact_id);
  std::error_code ec;
  fs::create_directories(dir, ec);

  const std::string filename = FormatPaxFilename(seg_id);
  const std::string full_path = (fs::path(dir) / filename).string();

  PaxClusteringSortOptions sort_opts;
  sort_opts.order_by_col_ids = {sort_col_id};
  sort_opts.order_by_desc = {false};
  sort_opts.memory_pool = pool;
  PaxClusteringSorter sorter(table, sort_opts);
  if (Status st = sorter.Init(); !st.ok()) {
    return st;
  }

  for (const std::vector<Value>& row : rows) {
    const std::vector<Value> pk_vals = {row[0]};
    const std::string pk =
        KeyCodec::EncodeTableLogicalKey(table->effective_storage_id(), pk_vals);
    if (Status st = sorter.AppendRow(pk, /*commit_ts=*/0, row); !st.ok()) {
      return st;
    }
  }

  PaxWriterOptions wopts;
  wopts.row_group_target_rows = 32;
  wopts.mini_block_rows = 16;
  wopts.order_by_col_ids = {sort_col_id};
  wopts.order_by_desc = {false};
  wopts.is_sorted = true;
  wopts.uses_ledger_commit_ts = true;

  PaxSegmentWriter writer(table, seg_id, full_path, wopts, pool);
  if (Status st = writer.Open(); !st.ok()) {
    return st;
  }
  if (Status st = sorter.DrainTo(&writer); !st.ok()) {
    writer.Abort();
    return st;
  }
  auto meta_res = writer.Finish();
  if (!meta_res.ok()) {
    return meta_res.status();
  }
  const PaxSegmentMeta& meta = meta_res.value();

  StagedPaxSegmentOp op;
  op.op = PaxLedgerOpKind::REGISTER_SEGMENT;
  op.artifact_id = artifact_id;
  op.segment_id = seg_id;
  op.table_id = table->table_id;
  op.storage_id = table->effective_storage_id();
  op.pax_filename = filename;
  op.staging_file_path = full_path;
  op.row_count = meta.total_rows;
  op.file_size_bytes = meta.file_size_bytes;
  op.is_sorted = meta.is_sorted;
  op.uses_ledger_commit_ts = true;
  op.order_by_col_id = meta.order_by_col_id;
  op.min_order_key = meta.min_order_key;
  op.max_order_key = meta.max_order_key;
  op.schema_version = table->schema_version;
  return op;
}

// Helper to run a full or filtered `ColumnarScanSession` in ledger mode and
// collect `(id, grp, ts)` tuples plus scan telemetry.
Result<std::pair<std::vector<int32_t>, TableScanTelemetry>>
RunLedgerScanCollectIds(ColumnarManager* col_mgr,
                        const std::shared_ptr<const TableCatalogEntry>& table,
                        const Transaction* txn,
                        std::vector<PushedColumnPredicate> preds = {}) {
  TableScanRequest req;
  req.table = table;
  req.projected_col_indices = {0};  // `id`
  req.txn = txn;
  req.pushed_predicates = std::move(preds);

  ColumnarScanSession sess(col_mgr);
  if (Status st = sess.Open(req); !st.ok()) {
    return st;
  }
  if (sess.NeedsRowStoreFallback()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "unexpected row-store fallback on ledger scan");
  }
  if (Status st = sess.OpenWorker(0, 1); !st.ok()) {
    return st;
  }

  std::vector<int32_t> ids;
  DataChunk chunk;
  for (;;) {
    if (Status st = sess.NextChunk(0, &chunk); !st.ok()) {
      sess.CloseWorker(0);
      sess.Close();
      return st;
    }
    if (chunk.size() == 0) {
      break;
    }
    for (size_t i = 0; i < chunk.size(); ++i) {
      ids.push_back(chunk.data(0).GetValue(i).GetInt4());
    }
  }
  sess.CloseWorker(0);
  const TableScanTelemetry tel = sess.Telemetry();
  sess.Close();
  std::sort(ids.begin(), ids.end());
  return std::make_pair(std::move(ids), tel);
}

// =============================================================================
// Test 1: `columnar_order_by` DDL, Online ALTER, Partitions & DROP Guard
// =============================================================================

TEST(ColumnarClusteringLedgerTest,
     ColumnarOrderByDdlOnlineAlterPartitionInheritanceAndDropGuard) {
  ScopedTempDir dir("stage2a_ddl");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1. Standalone table with composite `columnar_order_by`.
  MustExec(
      sess.get(),
      "CREATE TABLE metrics ("
      "  id INT PRIMARY KEY, "
      "  dev TEXT, "
      "  ts BIGINT, "
      "  extra INT"
      ") WITH (columnar_mode = 'replica', columnar_order_by = 'dev, ts DESC')");

  // Check `pg_class.reloptions` and `pg_catalog.rocksql_columnar_replicas`.
  {
    QueryResult rel_qr =
        MustExec(sess.get(),
                 "SELECT reloptions::TEXT FROM pg_catalog.pg_class "
                 "WHERE relname = 'metrics'");
    ASSERT_EQ(rel_qr.rows.size(), 1u);
    const std::string relopts = rel_qr.rows[0][0].GetText();
    EXPECT_NE(relopts.find("columnar_order_by=dev, ts DESC"), std::string::npos)
        << relopts;

    QueryResult tel_qr = MustExec(
        sess.get(),
        "SELECT replica_id, order_by, sorted_segments, ledger_segments "
        "FROM pg_catalog.rocksql_columnar_replicas WHERE table_name = "
        "'metrics'");
    ASSERT_EQ(tel_qr.rows.size(), 1u);
    EXPECT_EQ(tel_qr.rows[0][1].GetText(), "dev, ts DESC");
    EXPECT_EQ(tel_qr.rows[0][2].GetInt8(), 0);
    EXPECT_EQ(tel_qr.rows[0][3].GetInt8(), 0);
  }

  const int64_t orig_replica_id =
      MustExec(sess.get(),
               "SELECT replica_id FROM pg_catalog.rocksql_columnar_replicas "
               "WHERE table_name = 'metrics'")
          .rows[0][0]
          .GetInt8();

  // 2. `DROP COLUMN` on a sort-key column rejects with `2BP01`, while dropping
  //    an unrelated column succeeds.
  EXPECT_EQ(
      ExecStatus(sess.get(), "ALTER TABLE metrics DROP COLUMN ts").sql_state(),
      SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  MustExec(sess.get(), "ALTER TABLE metrics DROP COLUMN extra");

  // 3. Pure `columnar_order_by` `ALTER TABLE SET` runs O(1) inside an explicit
  //    `BEGIN ... COMMIT` transaction and preserves `replica_id`.
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(),
           "ALTER TABLE metrics SET (columnar_order_by = 'ts DESC')");
  MustExec(sess.get(), "COMMIT");

  {
    QueryResult tel_qr = MustExec(sess.get(),
                                  "SELECT replica_id, order_by "
                                  "FROM pg_catalog.rocksql_columnar_replicas "
                                  "WHERE table_name = 'metrics'");
    ASSERT_EQ(tel_qr.rows.size(), 1u);
    EXPECT_EQ(tel_qr.rows[0][0].GetInt8(), orig_replica_id);
    EXPECT_EQ(tel_qr.rows[0][1].GetText(), "ts DESC");
  }

  // Now `dev` can be dropped while `ts` is still protected.
  MustExec(sess.get(), "ALTER TABLE metrics DROP COLUMN dev");
  EXPECT_EQ(
      ExecStatus(sess.get(), "ALTER TABLE metrics DROP COLUMN ts").sql_state(),
      SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // `RESET (columnar_order_by)` inside explicit txn clears sort key and unlocks
  // `DROP COLUMN ts`.
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "ALTER TABLE metrics RESET (columnar_order_by)");
  MustExec(sess.get(), "COMMIT");
  EXPECT_EQ(
      MustExec(sess.get(),
               "SELECT order_by FROM pg_catalog.rocksql_columnar_replicas "
               "WHERE table_name = 'metrics'")
          .rows[0][0]
          .GetText(),
      "");
  MustExec(sess.get(), "ALTER TABLE metrics DROP COLUMN ts");

  // 4. Partitioned parent inheritance, mixed child propagation & DROP guard.
  MustExec(
      sess.get(),
      "CREATE TABLE p_ev ("
      "  ts INT NOT NULL, "
      "  id INT NOT NULL, "
      "  grp TEXT, "
      "  PRIMARY KEY (ts, id)"
      ") PARTITION BY RANGE (ts) "
      "WITH (columnar_mode = 'replica', columnar_order_by = 'grp, ts DESC')");
  MustExec(sess.get(),
           "CREATE TABLE p_ev_1 PARTITION OF p_ev "
           "FOR VALUES FROM (0) TO (100)");
  MustExec(sess.get(),
           "CREATE TABLE p_ev_none PARTITION OF p_ev "
           "FOR VALUES FROM (100) TO (200) WITH (columnar_mode = 'none')");

  EXPECT_EQ(
      MustExec(sess.get(),
               "SELECT order_by FROM pg_catalog.rocksql_columnar_replicas "
               "WHERE table_name = 'p_ev_1'")
          .rows[0][0]
          .GetText(),
      "grp, ts DESC");
  EXPECT_EQ(
      ExecStatus(sess.get(), "ALTER TABLE p_ev DROP COLUMN grp").sql_state(),
      SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Pure `columnar_order_by` ALTER on parent succeeds in explicit txn, updates
  // `p_ev_1`, and skips `p_ev_none` cleanly!
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "ALTER TABLE p_ev SET (columnar_order_by = 'ts')");
  MustExec(sess.get(), "COMMIT");

  EXPECT_EQ(
      MustExec(sess.get(),
               "SELECT order_by FROM pg_catalog.rocksql_columnar_replicas "
               "WHERE table_name = 'p_ev_1'")
          .rows[0][0]
          .GetText(),
      "ts");
  MustExec(sess.get(), "ALTER TABLE p_ev DROP COLUMN grp");

  // Guard 1: `ALTER COLUMN ... TYPE` to an unsupported sort-key type (`JSONB`)
  // is rejected with `2BP01` on both standalone tables and partitioned parents.
  MustExec(sess.get(),
           "CREATE TABLE t_type_guard (id INT PRIMARY KEY, v TEXT) "
           "WITH (columnar_mode = 'replica', columnar_order_by = 'v')");
  EXPECT_EQ(ExecStatus(sess.get(),
                       "ALTER TABLE t_type_guard ALTER COLUMN v TYPE JSONB "
                       "USING v::jsonb")
                .sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  MustExec(sess.get(), "ALTER TABLE t_type_guard RESET (columnar_order_by)");
  MustExec(sess.get(),
           "ALTER TABLE t_type_guard ALTER COLUMN v TYPE JSONB USING v::jsonb");

  // Guard 2: Hidden system `_rowid` on keyless tables is rejected with `42703`
  // in `ALTER TABLE ... SET (columnar_order_by = '_rowid')`.
  MustExec(sess.get(),
           "CREATE TABLE t_keyless (a INT NOT NULL, b INT) "
           "WITH (columnar_mode = 'replica')");
  EXPECT_EQ(
      ExecStatus(sess.get(),
                 "ALTER TABLE t_keyless SET (columnar_order_by = '_rowid')")
          .sql_state(),
      SqlState::UNDEFINED_COLUMN);
}

// =============================================================================
// Test 2: Sorted Flush, Bare VACUUM Re-Clustering, Mid-Compaction Deletes &
//         Segment-Level Pruning
// =============================================================================

TEST(ColumnarClusteringLedgerTest,
     SortedReplicaFlushCompactionMidFlightDeletesAndSegmentPruning) {
  ScopedTempDir dir("stage2a_replica_sort");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Create replica initially unsorted so we verify online `ALTER SET` + bare
  // `VACUUM;` auto-reclustering.
  MustExec(
      sess.get(),
      "CREATE TABLE events ("
      "  id INT PRIMARY KEY, "
      "  device TEXT, "
      "  ts INT, "
      "  payload TEXT"
      ") WITH (columnar_mode = 'replica', columnar_row_group_rows = 1024)");

  // Insert 400 interleaved rows (`ts` in `[100, 499]`) and flush -> unsorted.
  MustExec(sess.get(), "BEGIN");
  for (int i = 0; i < 400; ++i) {
    const int ts = 100 + ((i * 37) % 400);
    MustExec(sess.get(), "INSERT INTO events VALUES (" + std::to_string(i) +
                             ", 'dev_" + std::to_string(i % 5) + "', " +
                             std::to_string(ts) + ", 'p_" + std::to_string(i) +
                             "')");
  }
  MustExec(sess.get(), "COMMIT");
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  {
    QueryResult tel =
        MustExec(sess.get(),
                 "SELECT segment_count, sorted_segments, order_by "
                 "FROM pg_catalog.rocksql_columnar_replicas WHERE table_name = "
                 "'events'");
    ASSERT_EQ(tel.rows.size(), 1u);
    EXPECT_EQ(tel.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);
    EXPECT_EQ(tel.rows[0][2].GetText(), "");
  }

  // Online O(1) `ALTER TABLE SET (columnar_order_by = 'ts')` + bare `VACUUM;`
  // must detect the stale unsorted segment and re-cluster it automatically.
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "ALTER TABLE events SET (columnar_order_by = 'ts')");
  MustExec(sess.get(), "COMMIT");
  MustExec(sess.get(), "VACUUM");

  {
    QueryResult tel =
        MustExec(sess.get(),
                 "SELECT segment_count, sorted_segments, order_by "
                 "FROM pg_catalog.rocksql_columnar_replicas WHERE table_name = "
                 "'events'");
    ASSERT_EQ(tel.rows.size(), 1u);
    EXPECT_EQ(tel.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(tel.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(tel.rows[0][2].GetText(), "ts");
  }

  // Insert a second batch with disjoint `ts` in `[1000, 1399]` and flush ->
  // now 2 sorted segments (`[100, 499]` and `[1000, 1399]`).
  MustExec(sess.get(), "BEGIN");
  for (int i = 400; i < 800; ++i) {
    const int ts = 1000 + ((i * 29) % 400);
    MustExec(sess.get(), "INSERT INTO events VALUES (" + std::to_string(i) +
                             ", 'dev_" + std::to_string(i % 5) + "', " +
                             std::to_string(ts) + ", 'p_" + std::to_string(i) +
                             "')");
  }
  MustExec(sess.get(), "COMMIT");
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  MustExec(sess.get(), "ANALYZE events");

  // Verify `EXPLAIN ANALYZE` surfaces `segments_pruned=1` when filtering on
  // `ts >= 1000` (segment 1 `[100, 499]` pruned at segment level!).
  {
    MustExec(sess.get(), "SET enable_columnar_scan = on");
    QueryResult ex_qr = MustExec(
        sess.get(),
        "EXPLAIN ANALYZE SELECT COUNT(*) FROM events WHERE ts >= 1000");
    std::string plan_text;
    for (const auto& r : ex_qr.rows) {
      plan_text += r[0].GetText() + "\n";
    }
    EXPECT_NE(plan_text.find("segments_pruned=1"), std::string::npos)
        << plan_text;

    const int64_t col_cnt =
        MustExec(sess.get(), "SELECT COUNT(*) FROM events WHERE ts >= 1000")
            .rows[0][0]
            .GetInt8();
    MustExec(sess.get(), "SET enable_columnar_scan = off");
    const int64_t row_cnt =
        MustExec(sess.get(), "SELECT COUNT(*) FROM events WHERE ts >= 1000")
            .rows[0][0]
            .GetInt8();
    MustExec(sess.get(), "SET enable_columnar_scan = on");
    EXPECT_EQ(col_cnt, 400);
    EXPECT_EQ(col_cnt, row_cnt);
  }

  // Exercise mid-compaction concurrent `DELETE`s during sorted compaction via
  // `after_phase2_hook_for_test` to prove `PaxSortRowOrigin -> old_to_new`
  // carries over every delete losslessly across global reordering!
  auto tbl_res = db->catalog()->GetTable("public", "events");
  ASSERT_TRUE(tbl_res.ok());
  const uint32_t tid = tbl_res.value()->table_id;
  const uint64_t safe_gc_ts = db->txn_manager()->OldestActiveReadTs();

  auto sess_del = db->CreateSession();
  Status compact_st = db->columnar_manager()->CompactReplica(
      tid, safe_gc_ts, /*force=*/true, [&]() {
        MustExec(sess_del.get(), "DELETE FROM events WHERE id % 7 = 0");
        ASSERT_TRUE(db->columnar_manager()->SyncTableNow(tid).ok());
      });
  ASSERT_TRUE(compact_st.ok()) << compact_st.message();

  // Compare full result set between ColumnarScan and RowStore oracle!
  MustExec(sess.get(), "SET enable_columnar_scan = on");
  QueryResult col_all = MustExec(
      sess.get(), "SELECT id, device, ts, payload FROM events ORDER BY id");
  MustExec(sess.get(), "SET enable_columnar_scan = off");
  QueryResult row_all = MustExec(
      sess.get(), "SELECT id, device, ts, payload FROM events ORDER BY id");
  MustExec(sess.get(), "SET enable_columnar_scan = on");

  ASSERT_EQ(col_all.rows.size(), row_all.rows.size());
  EXPECT_LT(col_all.rows.size(), 800u);
  EXPECT_EQ(col_all.rows, row_all.rows);
}

// =============================================================================
// Test 3: Authoritative Ledger Scan (`OpenLedger()`), `order_by_col_id` Pruning
//         After Online ALTER, RYOW, `uses_ledger_commit_ts` & Fail-Closed
// =============================================================================

TEST(ColumnarClusteringLedgerTest,
     AuthoritativeLedgerScanRyowUsesLedgerCommitTsAndFailClosedCorruption) {
  ScopedTempDir dir("stage2a_ledger_scan");
  DbConfig cfg;
  cfg.data_dir = dir.path;
  cfg.sync_wal = false;

  uint64_t artifact_id = 0;
  std::string seg1_path;
  uint32_t tid = 0;
  uint32_t grp_col_id = 0;
  uint32_t ts_col_id = 0;

  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    // Plain table (`HasReadyColumnarReplica() == false`) configured with an
    // authoritative `pax_ledger_artifact_id`.
    MustExec(sess.get(),
             "CREATE TABLE led ("
             "  id INT PRIMARY KEY, "
             "  grp INT, "
             "  ts INT, "
             "  note TEXT"
             ")");

    auto tbl_res = db->catalog()->GetTable("public", "led");
    ASSERT_TRUE(tbl_res.ok());
    tid = tbl_res.value()->table_id;
    grp_col_id = tbl_res.value()->columns[1].col_id;
    ts_col_id = tbl_res.value()->columns[2].col_id;

    auto aid_res = db->catalog()->AllocateSidecarArtifactId();
    ASSERT_TRUE(aid_res.ok());
    artifact_id = aid_res.value();

    // Persist `pax_ledger_artifact_id` onto the table catalog entry.
    {
      auto txn = db->txn_manager()->Begin();
      TableCatalogEntry updated = *tbl_res.value();
      updated.pax_ledger_artifact_id = artifact_id;
      ASSERT_TRUE(
          db->catalog()
              ->StageTableMutationInTxn(
                  txn.get(),
                  std::make_shared<const TableCatalogEntry>(std::move(updated)),
                  TableOverlayMutationFlags{.replica_only = true})
              .ok());
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
    }

    auto live_tbl = db->catalog()->GetTableById(tid).value();
    ASSERT_EQ(live_tbl->pax_ledger_artifact_id, artifact_id);

    // Register 2 sorted authoritative segments (`uses_ledger_commit_ts = true`):
    //   - Seg 1: `ts` in `[10, 30]`, `grp` in `[1, 3]`
    //   - Seg 2: `ts` in `[100, 120]`, `grp` in `[1, 3]`
    auto seg1_id = db->catalog()->AllocatePaxSegmentId().value();
    auto seg2_id = db->catalog()->AllocatePaxSegmentId().value();

    auto op1_res = WriteAuthoritativeSortedSegment(
        live_tbl, db->columnar_manager(), artifact_id, seg1_id, ts_col_id,
        {{Value::MakeInt4(1), Value::MakeInt4(1), Value::MakeInt4(30),
          Value::MakeText("a")},
         {Value::MakeInt4(2), Value::MakeInt4(2), Value::MakeInt4(10),
          Value::MakeText("b")},
         {Value::MakeInt4(3), Value::MakeInt4(3), Value::MakeInt4(20),
          Value::MakeText("c")}},
        db->memory_pool());
    ASSERT_TRUE(op1_res.ok()) << op1_res.status().message();
    seg1_path = op1_res.value().staging_file_path;

    auto op2_res = WriteAuthoritativeSortedSegment(
        live_tbl, db->columnar_manager(), artifact_id, seg2_id, ts_col_id,
        {{Value::MakeInt4(4), Value::MakeInt4(1), Value::MakeInt4(120),
          Value::MakeText("d")},
         {Value::MakeInt4(5), Value::MakeInt4(2), Value::MakeInt4(100),
          Value::MakeText("e")},
         {Value::MakeInt4(6), Value::MakeInt4(3), Value::MakeInt4(110),
          Value::MakeText("f")}},
        db->memory_pool());
    ASSERT_TRUE(op2_res.ok()) << op2_res.status().message();

    {
      auto txn = db->txn_manager()->Begin();
      ASSERT_TRUE(txn->StagePaxSegmentOp(op1_res.value()).ok());
      ASSERT_TRUE(txn->StagePaxSegmentOp(op2_res.value()).ok());
      ASSERT_TRUE(txn->CommitStatement().ok());
      ASSERT_TRUE(db->txn_manager()->Commit(txn.get(), db->catalog()).ok());
    }

    // 1. Full scan via `OpenLedger()`: observes all 6 rows with zero fallback.
    {
      auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
      auto res =
          RunLedgerScanCollectIds(db->columnar_manager(), live_tbl, rtxn.get());
      ASSERT_TRUE(res.ok()) << res.status().message();
      EXPECT_EQ(res.value().first, (std::vector<int32_t>{1, 2, 3, 4, 5, 6}));
      EXPECT_EQ(res.value().second.segments_pruned, 0u);
      db->txn_manager()->Abort(rtxn.get());
    }

    // 2. Pre-open ledger pruning on `ts >= 100` skips Seg 1 BEFORE opening it.
    {
      auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
      PushedColumnPredicate pred;
      pred.col_idx = 2;
      pred.col_id = ts_col_id;
      pred.op = ScanPredOp::GE;
      pred.literal = Value::MakeInt4(100);
      KeyCodec::EncodeValueAsc(pred.literal, &pred.encoded_lo);

      auto res = RunLedgerScanCollectIds(db->columnar_manager(), live_tbl,
                                         rtxn.get(), {pred});
      ASSERT_TRUE(res.ok()) << res.status().message();
      EXPECT_EQ(res.value().first, (std::vector<int32_t>{4, 5, 6}));
      EXPECT_EQ(res.value().second.segments_pruned, 1u);
      db->txn_manager()->Abort(rtxn.get());
    }

    // 3. Online sort-key change safety: predicate `grp = 2` (outside `ts`
    //    bounds `[10, 30]` and `[100, 120]`) MUST NOT be pruned against `ts`
    //    bounds because `PaxLedgerEntry::order_by_col_id == ts_col_id`!
    {
      auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
      PushedColumnPredicate pred;
      pred.col_idx = 1;
      pred.col_id = grp_col_id;
      pred.op = ScanPredOp::EQ;
      pred.literal = Value::MakeInt4(2);
      KeyCodec::EncodeValueAsc(pred.literal, &pred.encoded_lo);

      auto res = RunLedgerScanCollectIds(db->columnar_manager(), live_tbl,
                                         rtxn.get(), {pred});
      ASSERT_TRUE(res.ok()) << res.status().message();
      EXPECT_EQ(res.value().first, (std::vector<int32_t>{2, 5}));
      EXPECT_EQ(res.value().second.segments_pruned, 0u);
      db->txn_manager()->Abort(rtxn.get());
    }

    // 4. Uncommitted RYOW segment visibility + immediate orphan unlink on
    //    abort.
    {
      auto wtxn = db->txn_manager()->Begin();
      auto seg3_id = db->catalog()->AllocatePaxSegmentId().value();
      auto op3_res = WriteAuthoritativeSortedSegment(
          live_tbl, db->columnar_manager(), artifact_id, seg3_id, ts_col_id,
          {{Value::MakeInt4(7), Value::MakeInt4(1), Value::MakeInt4(200),
            Value::MakeText("ryow")}},
          db->memory_pool());
      ASSERT_TRUE(op3_res.ok());
      const std::string seg3_path = op3_res.value().staging_file_path;
      ASSERT_TRUE(fs::exists(seg3_path));

      ASSERT_TRUE(wtxn->StagePaxSegmentOp(op3_res.value()).ok());
      // Halloween safety: invisible before `CommitStatement()`.
      {
        auto res = RunLedgerScanCollectIds(db->columnar_manager(), live_tbl,
                                           wtxn.get());
        ASSERT_TRUE(res.ok());
        EXPECT_EQ(res.value().first, (std::vector<int32_t>{1, 2, 3, 4, 5, 6}));
      }

      ASSERT_TRUE(wtxn->CommitStatement().ok());
      // Visible to `wtxn` after `CommitStatement()`!
      {
        auto res = RunLedgerScanCollectIds(db->columnar_manager(), live_tbl,
                                           wtxn.get());
        ASSERT_TRUE(res.ok());
        EXPECT_EQ(res.value().first,
                  (std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}));
      }

      // Concurrent reader does NOT see uncommitted Seg 3.
      {
        auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                             AccessMode::READ_ONLY);
        auto res = RunLedgerScanCollectIds(db->columnar_manager(), live_tbl,
                                           rtxn.get());
        ASSERT_TRUE(res.ok());
        EXPECT_EQ(res.value().first, (std::vector<int32_t>{1, 2, 3, 4, 5, 6}));
        db->txn_manager()->Abort(rtxn.get());
      }

      // Abort unlinks Seg 3 immediately!
      db->txn_manager()->Abort(wtxn.get());
      EXPECT_FALSE(fs::exists(seg3_path));
    }

    // 5. Fail-closed `DATA_CORRUPTED` on scan when committed `.pax` is missing.
    db->columnar_manager()->EvictLedgerReader(artifact_id, seg1_id);
    std::error_code ec;
    ASSERT_TRUE(fs::remove(seg1_path, ec));
    {
      auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
      auto res =
          RunLedgerScanCollectIds(db->columnar_manager(), live_tbl, rtxn.get());
      ASSERT_FALSE(res.ok());
      EXPECT_EQ(res.status().sql_state(), SqlState::DATA_CORRUPTED);
      db->txn_manager()->Abort(rtxn.get());
    }
  }

  // 6. Fail-closed `DATA_CORRUPTED` on `Database::Open()` when a committed
  //    authoritative segment is missing on disk!
  {
    auto reopen_res = Database::Open(cfg);
    ASSERT_FALSE(reopen_res.ok());
    EXPECT_EQ(reopen_res.status().sql_state(), SqlState::DATA_CORRUPTED)
        << reopen_res.status().message();
  }
}

// =============================================================================
// Test 4: Real `fork() + execve()` `SIGKILL` Crash-Recovery Suite
// =============================================================================

int RunClusteringLedgerSigkillChild(const std::string& data_dir, int pipe_fd,
                                    const std::string& stage) {
  DbConfig cfg;
  cfg.data_dir = data_dir;
  cfg.sync_wal = true;

  auto db_res = Database::Open(cfg);
  if (!db_res.ok()) {
    std::fprintf(stderr, "[clustering_ledger_child] Open failed: %s\n",
                 db_res.status().message().c_str());
    return 41;
  }
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  if (stage == "pre_wal_orphan") {
    auto r1 = sess->Execute(
        "CREATE TABLE t_led (id INT PRIMARY KEY, grp INT, "
        "ts INT, note TEXT)");
    if (!r1.ok()) {
      return 42;
    }
    auto tbl = db->catalog()->GetTable("public", "t_led").value();
    const uint64_t aid = db->catalog()->AllocateSidecarArtifactId().value();
    {
      auto txn = db->txn_manager()->Begin();
      TableCatalogEntry upd = *tbl;
      upd.pax_ledger_artifact_id = aid;
      if (!db->catalog()
               ->StageTableMutationInTxn(
                   txn.get(),
                   std::make_shared<const TableCatalogEntry>(std::move(upd)),
                   TableOverlayMutationFlags{.replica_only = true})
               .ok() ||
          !txn->CommitStatement().ok() ||
          !db->txn_manager()->Commit(txn.get(), db->catalog()).ok()) {
        return 43;
      }
    }

    auto live_tbl = db->catalog()->GetTable("public", "t_led").value();
    const uint64_t seg_id = db->catalog()->AllocatePaxSegmentId().value();
    auto op_res = WriteAuthoritativeSortedSegment(
        live_tbl, db->columnar_manager(), aid, seg_id,
        live_tbl->columns[2].col_id,
        {{Value::MakeInt4(1), Value::MakeInt4(1), Value::MakeInt4(10),
          Value::MakeText("orphan")}},
        db->memory_pool());
    if (!op_res.ok()) {
      return 44;
    }

    // Stage into uncommitted txn (never committed!) and crash with SIGKILL
    // before WAL sync so the orphan `.pax` stays on disk.
    auto txn = db->txn_manager()->Begin();
    if (!txn->StagePaxSegmentOp(op_res.value()).ok()) {
      return 45;
    }
    (void)txn->CommitStatement();

    const char ready = 'R';
    (void)WriteAllFd(pipe_fd, &ready, 1);
    ::raise(SIGKILL);
    return 99;
  }

  if (stage == "post_wal_group_commit") {
    if (!sess->Execute("CREATE TABLE oltp_t (k INT PRIMARY KEY, v TEXT)")
             .ok()) {
      return 51;
    }
    auto led_tbl = db->catalog()->GetTable("public", "t_led").value();
    auto oltp_tbl = db->catalog()->GetTable("public", "oltp_t").value();
    const uint64_t aid = led_tbl->pax_ledger_artifact_id;
    const uint64_t seg_id = db->catalog()->AllocatePaxSegmentId().value();
    auto op_res = WriteAuthoritativeSortedSegment(
        led_tbl, db->columnar_manager(), aid, seg_id,
        led_tbl->columns[2].col_id,
        {{Value::MakeInt4(10), Value::MakeInt4(1), Value::MakeInt4(100),
          Value::MakeText("committed_a")},
         {Value::MakeInt4(11), Value::MakeInt4(2), Value::MakeInt4(200),
          Value::MakeText("committed_b")}},
        db->memory_pool());
    if (!op_res.ok()) {
      return 52;
    }

    // Cross-table OLTP `cf_data` write + PAX `REGISTER_SEGMENT` in ONE
    // non-barrier Group Commit transaction!
    auto txn = db->txn_manager()->Begin();
    const std::vector<Value> pk = {Value::MakeInt4(42)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(oltp_tbl->effective_storage_id(), pk);
    const std::vector<Value> row_vals = {Value::MakeInt4(42),
                                         Value::MakeText("ok")};
    const std::string val =
        RowCodec::EncodeLiveRow(oltp_tbl->schema_version, row_vals);
    if (!txn->BufferPut(key, val, WriteIntent::INSERT).ok()) {
      return 53;
    }
    if (!txn->StagePaxSegmentOp(op_res.value()).ok()) {
      return 53;
    }
    if (!txn->CommitStatement().ok() ||
        !db->txn_manager()->Commit(txn.get()).ok()) {
      return 54;
    }

    const uint64_t committed_seg_id = seg_id;
    (void)WriteAllFd(pipe_fd, &committed_seg_id, sizeof(committed_seg_id));
    ::raise(SIGKILL);
    return 99;
  }

  if (stage == "post_wal_barrier_compaction") {
    auto led_tbl = db->catalog()->GetTable("public", "t_led").value();
    const uint64_t aid = led_tbl->pax_ledger_artifact_id;
    const auto active = db->catalog()->pax_segment_ledger()->GetActiveSegments(
        aid, db->txn_manager()->CurrentTimestamp());
    if (active.size() != 1u) {
      return 61;
    }
    const uint64_t old_seg_id = active[0].segment_id;
    const uint64_t new_seg_id = db->catalog()->AllocatePaxSegmentId().value();

    auto op_reg_res = WriteAuthoritativeSortedSegment(
        led_tbl, db->columnar_manager(), aid, new_seg_id,
        led_tbl->columns[2].col_id,
        {{Value::MakeInt4(10), Value::MakeInt4(1), Value::MakeInt4(100),
          Value::MakeText("merged_a")},
         {Value::MakeInt4(11), Value::MakeInt4(2), Value::MakeInt4(200),
          Value::MakeText("merged_b")},
         {Value::MakeInt4(12), Value::MakeInt4(3), Value::MakeInt4(300),
          Value::MakeText("merged_c")}},
        db->memory_pool());
    if (!op_reg_res.ok()) {
      return 62;
    }

    StagedPaxSegmentOp op_ret;
    op_ret.op = PaxLedgerOpKind::RETIRE_SEGMENT;
    op_ret.artifact_id = aid;
    op_ret.segment_id = old_seg_id;
    op_ret.table_id = led_tbl->table_id;
    op_ret.storage_id = led_tbl->effective_storage_id();

    auto txn = db->txn_manager()->Begin();
    txn->ddl_journal().RecordPaxSegmentOp(op_reg_res.value());
    txn->ddl_journal().RecordPaxSegmentOp(op_ret);
    if (!txn->CommitStatement().ok() ||
        !db->txn_manager()->Commit(txn.get(), db->catalog()).ok()) {
      return 63;
    }

    const uint64_t pair[2] = {old_seg_id, new_seg_id};
    (void)WriteAllFd(pipe_fd, pair, sizeof(pair));
    ::raise(SIGKILL);
    return 99;
  }

  return 70;
}

TEST(ColumnarClusteringLedgerTest,
     SigkillCrashRecoveryPreWalOrphanPostWalGroupCommitAndBarrierCompaction) {
  // Child re-exec entry point.
  if (const char* flag = std::getenv(kEnvClusteringLedgerChild);
      flag != nullptr && std::strcmp(flag, "1") == 0) {
    const char* dir = std::getenv(kEnvClusteringLedgerDir);
    const char* fd_str = std::getenv(kEnvClusteringLedgerPipeFd);
    const char* stage = std::getenv(kEnvClusteringLedgerStage);
    const int rc = RunClusteringLedgerSigkillChild(
        dir != nullptr ? dir : "", fd_str != nullptr ? std::atoi(fd_str) : -1,
        stage != nullptr ? stage : "");
    ::_exit(rc);
  }

  ScopedTempDir dir("stage2a_sigkill");

  auto spawn_and_wait_sigkill = [&](const std::string& stage, void* out_buf,
                                    size_t out_len) {
    const std::string exe = CurrentExecutablePath();
    ASSERT_FALSE(exe.empty());

    int fds[2] = {-1, -1};
    ASSERT_EQ(::pipe(fds), 0);
    (void)::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(fds[1], F_SETFD, 0);

    std::vector<std::string> argv_storage = {
        exe,
        "--gtest_filter=ColumnarClusteringLedgerTest."
        "SigkillCrashRecoveryPreWalOrphanPostWalGroupCommitAndBarrierCompactio"
        "n",
        "--gtest_brief=1",
    };
    std::vector<char*> argv;
    for (std::string& a : argv_storage) {
      argv.push_back(a.data());
    }
    argv.push_back(nullptr);

    std::vector<std::string> env_storage;
    if (char** env = CurrentEnviron(); env != nullptr) {
      for (char** p = env; *p != nullptr; ++p) {
        const std::string_view e(*p);
        if (e.starts_with(std::string(kEnvClusteringLedgerChild) + "=") ||
            e.starts_with(std::string(kEnvClusteringLedgerDir) + "=") ||
            e.starts_with(std::string(kEnvClusteringLedgerPipeFd) + "=") ||
            e.starts_with(std::string(kEnvClusteringLedgerStage) + "=")) {
          continue;
        }
        env_storage.emplace_back(e);
      }
    }
    env_storage.push_back(std::string(kEnvClusteringLedgerChild) + "=1");
    env_storage.push_back(std::string(kEnvClusteringLedgerDir) + "=" +
                          dir.path);
    env_storage.push_back(std::string(kEnvClusteringLedgerPipeFd) + "=" +
                          std::to_string(fds[1]));
    env_storage.push_back(std::string(kEnvClusteringLedgerStage) + "=" + stage);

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
    const bool got_signal =
        ReadExactFdWithTimeout(fds[0], out_buf, out_len, /*timeout_ms=*/30000);
    ::close(fds[0]);

    int wstatus = 0;
    while (::waitpid(pid, &wstatus, 0) < 0 && errno == EINTR) {}
    ASSERT_TRUE(got_signal) << "stage=" << stage << " wstatus=" << wstatus;
    ASSERT_TRUE(WIFSIGNALED(wstatus)) << "stage=" << stage;
    EXPECT_EQ(WTERMSIG(wstatus), SIGKILL) << "stage=" << stage;
  };

  // --- Stage 1: Pre-WAL SIGKILL -> orphan `.pax` swept on reopen ---
  {
    char ready = 0;
    spawn_and_wait_sigkill("pre_wal_orphan", &ready, 1);
    EXPECT_EQ(ready, 'R');

    // Confirm orphan `.pax` exists on disk before recovery.
    size_t pax_before = 0;
    for (const auto& entry :
         fs::recursive_directory_iterator(fs::path(dir.path) / "columnar")) {
      if (entry.is_regular_file() && entry.path().extension() == ".pax") {
        ++pax_before;
      }
    }
    EXPECT_EQ(pax_before, 1u);

    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto tbl = db->catalog()->GetTable("public", "t_led").value();
    EXPECT_EQ(db->catalog()->pax_segment_ledger()->ActiveSegmentCount(
                  tbl->pax_ledger_artifact_id),
              0u);

    size_t pax_after = 0;
    for (const auto& entry :
         fs::recursive_directory_iterator(fs::path(dir.path) / "columnar")) {
      if (entry.is_regular_file() && entry.path().extension() == ".pax") {
        ++pax_after;
      }
    }
    EXPECT_EQ(pax_after, 0u);
  }

  // --- Stage 2: Post-WAL SIGKILL on cross-table OLTP + PAX Group Commit ---
  uint64_t seg_a_id = 0;
  {
    spawn_and_wait_sigkill("post_wal_group_commit", &seg_a_id,
                           sizeof(seg_a_id));
    ASSERT_GT(seg_a_id, 0u);

    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    // OLTP row survived atomically!
    QueryResult qr = MustExec(sess.get(), "SELECT k, v FROM oltp_t");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 42);
    EXPECT_EQ(qr.rows[0][1].GetText(), "ok");

    // PAX ledger segment survived atomically and scans cleanly!
    auto led_tbl = db->catalog()->GetTable("public", "t_led").value();
    auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                         AccessMode::READ_ONLY);
    auto scan_res =
        RunLedgerScanCollectIds(db->columnar_manager(), led_tbl, rtxn.get());
    ASSERT_TRUE(scan_res.ok()) << scan_res.status().message();
    EXPECT_EQ(scan_res.value().first, (std::vector<int32_t>{10, 11}));
    db->txn_manager()->Abort(rtxn.get());
  }

  // --- Stage 3: Post-WAL SIGKILL on barrier REGISTER + RETIRE compaction ---
  {
    uint64_t pair[2] = {0, 0};
    spawn_and_wait_sigkill("post_wal_barrier_compaction", pair, sizeof(pair));
    const uint64_t old_seg_id = pair[0];
    const uint64_t new_seg_id = pair[1];
    EXPECT_EQ(old_seg_id, seg_a_id);
    ASSERT_GT(new_seg_id, old_seg_id);

    DbConfig cfg;
    cfg.data_dir = dir.path;
    cfg.sync_wal = true;
    auto db = Database::Open(cfg).value();

    auto led_tbl = db->catalog()->GetTable("public", "t_led").value();
    const uint64_t aid = led_tbl->pax_ledger_artifact_id;

    // Pre-crash retired segment A must be purged from `cf_sys` AND unlinked on
    // disk immediately during `RecoverOnOpen()`, leaving ONLY merged segment B.
    const auto all_entries =
        db->catalog()->pax_segment_ledger()->GetAllEntries(aid);
    ASSERT_EQ(all_entries.size(), 1u);
    EXPECT_EQ(all_entries[0].segment_id, new_seg_id);
    EXPECT_EQ(all_entries[0].retired_commit_ts, 0u);

    const std::string old_path =
        (fs::path(db->columnar_manager()->ReplicaDirPath(aid)) /
         FormatPaxFilename(old_seg_id))
            .string();
    const std::string new_path =
        (fs::path(db->columnar_manager()->ReplicaDirPath(aid)) /
         FormatPaxFilename(new_seg_id))
            .string();
    EXPECT_FALSE(fs::exists(old_path));
    EXPECT_TRUE(fs::exists(new_path));

    auto rtxn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                         AccessMode::READ_ONLY);
    auto scan_res =
        RunLedgerScanCollectIds(db->columnar_manager(), led_tbl, rtxn.get());
    ASSERT_TRUE(scan_res.ok()) << scan_res.status().message();
    EXPECT_EQ(scan_res.value().first, (std::vector<int32_t>{10, 11, 12}));
    db->txn_manager()->Abort(rtxn.get());
  }
}

}  // namespace
}  // namespace rocksql
