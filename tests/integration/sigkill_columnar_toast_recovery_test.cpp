// =============================================================================
// tests/integration/sigkill_columnar_toast_recovery_test.cpp — PAX/TOAST/CAGG
// =============================================================================
//
// End-to-end `SIGKILL` crash-recovery tests for columnar PAX replicas, TOAST
// out-of-line blobs, and continuous aggregates (all in GTest suite
// `SigkillCrashRecoveryTest`):
//   1. SigkillMidColumnarWritesAndFlushZeroWalRecovery
//   2. SigkillMidToastedWritesAndBlobIdMonotonicity
//   3. SigkillCaggDirtyMarkersSurviveBeforeRefresh
//   4. SigkillCaggMidMultiChunkRefreshRecoversCleanly
//   5. SigkillCaggMidCreateWithDataRecoversCleanly
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "columnar/columnar_manager.hpp"
#include "columnar/columnar_manifest.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/integration/sigkill_crash_recovery_test_helpers.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

using namespace rocksql::sigkill_test;

struct CommittedColumnarOp {
  // 0 = batch-1 flushed & ready, 1 = INSERT, 2 = UPDATE, 3 = DELETE
  int32_t kind = 0;
  int32_t target_id = 0;
  int64_t val = 0;
};

void ExpectColVsRowParity(Session* sess, std::string_view sql) {
  MustExecOne(sess, "SET enable_columnar_scan = on");
  QueryResult col_qr = MustExecOne(sess, sql);

  MustExecOne(sess, "SET enable_columnar_scan = off");
  QueryResult row_qr = MustExecOne(sess, sql);

  MustExecOne(sess, "SET enable_columnar_scan = on");

  ASSERT_EQ(col_qr.rows.size(), row_qr.rows.size()) << sql;
  for (size_t r = 0; r < col_qr.rows.size(); ++r) {
    ASSERT_EQ(col_qr.rows[r].size(), row_qr.rows[r].size()) << sql;
    for (size_t c = 0; c < col_qr.rows[r].size(); ++c) {
      EXPECT_EQ(col_qr.rows[r][c], row_qr.rows[r][c])
          << sql << " row=" << r << " col=" << c;
    }
  }
}

std::string MakeDeterministicIncompressibleToastPayload(int32_t id, int32_t ver,
                                                        size_t len = 6144) {
  static constexpr char kAlphabet[] =
      "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-";
  std::string out;
  out.reserve(len);
  out += "id=" + std::to_string(id) + ";v=" + std::to_string(ver) + ";";

  uint64_t s = (static_cast<uint64_t>(static_cast<uint32_t>(id)) *
                0x9E3779B97F4A7C15ULL) ^
               (static_cast<uint64_t>(static_cast<uint32_t>(ver)) *
                0xBF58476D1CE4E5B9ULL) ^
               0x94D049BB133111EBULL;
  if (s == 0) {
    s = 0xCAFEBABEDEADBEEFULL;
  }

  while (out.size() < len) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    out.push_back(kAlphabet[s & 63u]);
  }
  return out;
}

struct CommittedToastOp {
  int32_t kind;  // 0 = seed ready, 1 = insert, 2 = payload update,
                 // 3 = meta update, 4 = delete
  int32_t id;
  int32_t ver;
};

uint64_t DecodeBigEndianU64(std::string_view bytes) {
  uint64_t v = 0;
  for (size_t i = 0; i < 8; ++i) {
    v = (v << 8) | static_cast<uint8_t>(bytes[i]);
  }
  return v;
}

}  // namespace

// =============================================================================
// Scenario 7: Mid-OLTP-Write + Active Columnar Flush `SIGKILL` & Zero-WAL
//             Tail Replay Recovery (`manifest.pb` + RocksDB UDT Delta Replay)
// =============================================================================

TEST(SigkillCrashRecoveryTest,
     SigkillMidColumnarWritesAndFlushZeroWalRecovery) {
  constexpr int kBatch1Rows = 1200;

  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S7 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();

    {
      auto admin = db->CreateSession();
      ChildMustExec(
          admin.get(),
          "CREATE TABLE col_crash ("
          "  id INT PRIMARY KEY,"
          "  grp INT NOT NULL,"
          "  val BIGINT NOT NULL,"
          "  p1 TEXT NOT NULL, p2 TEXT NOT NULL, p3 TEXT NOT NULL,"
          "  p4 TEXT NOT NULL, p5 TEXT NOT NULL, p6 TEXT NOT NULL"
          ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
          "        columnar_row_group_rows = 1024)");

      // Seed Batch 1 (`id = 1..1200`, `val = id * 10`) and flush to immutable
      // `.pax` + `manifest.pb` via `VACUUM` to establish a durable checkpoint.
      ChildMustExec(admin.get(),
                    "INSERT INTO col_crash "
                    "SELECT g, g % 16, CAST(g AS BIGINT) * 10, "
                    "  repeat('a', 80), repeat('b', 80), repeat('c', 80), "
                    "  repeat('d', 80), repeat('e', 80), repeat('f', 80) "
                    "FROM generate_series(1, " +
                        std::to_string(kBatch1Rows) + ") AS g");
      ChildMustExec(admin.get(), "ANALYZE col_crash");
      auto vac_st = db->RunVacuum();
      if (!vac_st.ok()) {
        ChildFail("S7 Batch1 RunVacuum", vac_st.status().message());
      }

      // Plant a stray `.tmp` artifact inside the replica directory so reopen
      // deterministically exercises crash-time `.tmp` cleanup in addition to
      // any live mid-flush temp files.
      auto tbl_res = db->catalog()->GetTable("public", "col_crash");
      if (!tbl_res.ok() || !tbl_res.value()->columnar_replica.has_value()) {
        ChildFail("S7 catalog lookup", "col_crash replica missing");
      }
      const std::filesystem::path stray_tmp =
          std::filesystem::path(db->columnar_manager()->ReplicaDirPath(
              tbl_res.value()->columnar_replica->replica_id)) /
          "interrupted_flush.tmp";
      {
        std::ofstream ofs(stray_tmp, std::ios::binary | std::ios::trunc);
        ofs << "partial-uncommitted-flush";
      }
    }

    // Notify parent that Batch 1 + initial `VACUUM` checkpoint is on disk.
    const CommittedColumnarOp ready_marker{0, kBatch1Rows, 0};
    if (!WriteAll(child_ctx.pipe_fd, &ready_marker, sizeof(ready_marker))) {
      ChildFail("S7 ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;

    // Writer 0: Disjoint committed `INSERT`s (`id >= 2001`).
    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int id = 2001; !pipe_broken.load(std::memory_order_acquire); ++id) {
        const int64_t val = static_cast<int64_t>(id) * 100;
        auto res = sess->Execute(
            "INSERT INTO col_crash VALUES (" + std::to_string(id) + ", " +
            std::to_string(id % 16) + ", " + std::to_string(val) +
            ", repeat('i', 80), repeat('i', 80), repeat('i', 80), "
            "repeat('i', 80), repeat('i', 80), repeat('i', 80))");
        if (!res.ok()) {
          ChildFail("S7 INSERT", res.status().message());
        }
        const CommittedColumnarOp op{1, id, val};
        std::lock_guard<std::mutex> lk(pipe_mu);
        if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
          pipe_broken.store(true, std::memory_order_release);
          return;
        }
      }
    });

    // Writer 1: Disjoint monotonic `UPDATE`s (`id` in `[1, 200]`, adding `+10`
    // each commit so durability is strictly monotonic per PK).
    std::thread updater([&]() {
      auto sess = db->CreateSession();
      std::vector<int64_t> cur_vals(201, 0);
      for (int id = 1; id <= 200; ++id) {
        cur_vals[id] = static_cast<int64_t>(id) * 10;
      }
      for (int step = 0; !pipe_broken.load(std::memory_order_acquire); ++step) {
        const int id = 1 + (step % 200);
        const int64_t next_val = cur_vals[id] + 10;
        auto res = sess->Execute(
            "UPDATE col_crash SET val = " + std::to_string(next_val) +
            " WHERE id = " + std::to_string(id));
        if (!res.ok()) {
          ChildFail("S7 UPDATE", res.status().message());
        }
        cur_vals[id] = next_val;
        const CommittedColumnarOp op{2, id, next_val};
        std::lock_guard<std::mutex> lk(pipe_mu);
        if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
          pipe_broken.store(true, std::memory_order_release);
          return;
        }
      }
    });

    // Writer 2: Disjoint `DELETE`s (`id` in `[501, 900]`).
    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int id = 501;
           id <= 900 && !pipe_broken.load(std::memory_order_acquire); ++id) {
        auto res = sess->Execute("DELETE FROM col_crash WHERE id = " +
                                 std::to_string(id));
        if (!res.ok()) {
          ChildFail("S7 DELETE", res.status().message());
        }
        const CommittedColumnarOp op{3, id, 0};
        std::lock_guard<std::mutex> lk(pipe_mu);
        if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
          pipe_broken.store(true, std::memory_order_release);
          return;
        }
      }
      while (!pipe_broken.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });

    // Background `VACUUM` / columnar flush & compaction thread running
    // concurrently so `SIGKILL` hits active flush / manifest swap traffic.
    std::thread vacuum_flusher([&]() {
      while (!pipe_broken.load(std::memory_order_acquire)) {
        (void)db->RunVacuum();
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
    });

    inserter.join();
    updater.join();
    deleter.join();
    vacuum_flusher.join();
    ::_exit(0);
  }

  // --- Parent Process --------------------------------------------------------
  ScopedTempDir tmp("rocksql_sigkill_s7_columnar_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidColumnarWritesAndFlushZeroWalRecovery",
                          tmp.path(), "run"));

  // Wait for Batch 1 + initial `VACUUM` flush ready marker.
  CommittedColumnarOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.target_id, kBatch1Rows);

  // Stream committed OLTP ops until all 3 DML kinds (`INSERT`, `UPDATE`,
  // `DELETE`) have logged meaningful committed traffic, then deliver `SIGKILL`
  // mid-flight!
  std::map<int32_t, int64_t> acked_inserts;
  std::map<int32_t, int64_t> acked_updates;
  std::set<int32_t> acked_deletes;
  size_t total_inserts = 0;
  size_t total_updates = 0;
  size_t total_deletes = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (total_inserts < 15u || total_updates < 15u || total_deletes < 15u) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent columnar OLTP ops: ins="
        << total_inserts << " upd=" << total_updates
        << " del=" << total_deletes;

    CommittedColumnarOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts[op.target_id] = op.val;
      ++total_inserts;
    } else if (op.kind == 2) {
      acked_updates[op.target_id] =
          std::max(acked_updates[op.target_id], op.val);
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
      ++total_deletes;
    }
  }

  // Deliver real `SIGKILL` mid-flight while writers + `VACUUM` flusher are live!
  child.SendSigkill();

  // Drain any remaining already-written records from the kernel pipe buffer.
  for (;;) {
    CommittedColumnarOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts[op.target_id] = op.val;
    } else if (op.kind == 2) {
      acked_updates[op.target_id] =
          std::max(acked_updates[op.target_id], op.val);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }

  child.ExpectDiedFromSigkill();

  // Verify `.tmp` file exists on disk right after `SIGKILL` (proving unclean
  // crash without destructors), and confirm durable `manifest.pb` survived
  // intact across `SIGKILL`.
  const std::filesystem::path columnar_dir = tmp.path() / "columnar";
  ASSERT_GE(CountTmpFilesRecursive(columnar_dir), 1u);

  ColumnarManifest pre_open_manifest;
  const Status pre_load_st = ColumnarManifest::Load(
      (columnar_dir / "r_1").string(), &pre_open_manifest);
  ASSERT_TRUE(pre_load_st.ok()) << pre_load_st.message();
  ASSERT_GT(pre_open_manifest.applied_ts, 0u);
  ASSERT_FALSE(pre_open_manifest.segments.empty());

  // --- Restart Database on Same `data_dir` (Zero-WAL Recovery) ---------------
  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // Verify RocksDB's `full_history_ts_low` stayed <= `pre_open_manifest.applied_ts + 1`
  // so `RecoverOnOpen()` took the Zero-WAL `(applied_ts, recovered_ts]` tail
  // replay path rather than discarding durable segments!
  EXPECT_GE(pre_open_manifest.applied_ts + 1, db->engine()->FullHistoryTsLow());

  // 1. Zero leftover `.tmp` files after `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(columnar_dir), 0u);

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_columnar_replicas` reports `READY` with
  //    `lag_ts == 0` immediately after Zero-WAL recovery!
  const int64_t row_count_rowstore = [&]() {
    MustExecOne(sess.get(), "SET enable_columnar_scan = off");
    const int64_t n =
        QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM col_crash");
    MustExecOne(sess.get(), "SET enable_columnar_scan = on");
    return n;
  }();

  QueryResult tel = MustExecOne(
      sess.get(),
      "SELECT state, applied_ts, visible_ts, lag_ts, live_rows, delta_rows "
      "FROM pg_catalog.rocksql_columnar_replicas "
      "WHERE table_name = 'col_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_GT(tel.rows[0][1].GetInt8(), 0);
  EXPECT_EQ(tel.rows[0][1].GetInt8(), tel.rows[0][2].GetInt8());
  EXPECT_EQ(tel.rows[0][3].GetInt8(), 0);  // lag_ts == 0
  EXPECT_EQ(tel.rows[0][4].GetInt8(), row_count_rowstore);
  EXPECT_EQ(tel.rows[0][5].GetInt8(),
            0);  // delta_rows == 0 after recovery flush

  // 3. Verify `EXPLAIN` selects `ColumnarScan` and bit-for-bit identical SQL
  //    results between `enable_columnar_scan = on` and `off`!
  QueryResult ex_qr =
      MustExecOne(sess.get(),
                  "EXPLAIN SELECT grp, COUNT(*), SUM(val) FROM col_crash "
                  "WHERE grp BETWEEN 2 AND 10 GROUP BY grp ORDER BY grp");
  std::string ex_text;
  for (const auto& row : ex_qr.rows) {
    ex_text += row[0].ToPgText() + "\n";
  }
  EXPECT_NE(ex_text.find("ColumnarScan on col_crash [columnar_replica]"),
            std::string::npos)
      << ex_text;

  ExpectColVsRowParity(sess.get(),
                       "SELECT id, grp, val FROM col_crash ORDER BY id");
  ExpectColVsRowParity(
      sess.get(),
      "SELECT COUNT(*), SUM(val), MIN(val), MAX(val) FROM col_crash");
  ExpectColVsRowParity(sess.get(),
                       "SELECT grp, COUNT(*), SUM(val) FROM col_crash "
                       "WHERE grp BETWEEN 2 AND 10 GROUP BY grp ORDER BY grp");

  // 4. Verify zero committed data loss across every acknowledged INSERT,
  //    UPDATE, DELETE, and untouched Batch-1 row!
  QueryResult all_rows =
      MustExecOne(sess.get(), "SELECT id, val FROM col_crash ORDER BY id");
  std::map<int32_t, int64_t> recovered_map;
  for (const auto& r : all_rows.rows) {
    recovered_map[r[0].GetInt4()] = r[1].GetInt8();
  }

  for (const auto& [id, val] : acked_inserts) {
    auto it = recovered_map.find(id);
    ASSERT_NE(it, recovered_map.end()) << "Lost acknowledged INSERT id=" << id;
    EXPECT_EQ(it->second, val) << "Value mismatch for INSERT id=" << id;
  }

  for (const auto& [id, min_val] : acked_updates) {
    auto it = recovered_map.find(id);
    ASSERT_NE(it, recovered_map.end()) << "Missing updated id=" << id;
    EXPECT_GE(it->second, min_val)
        << "Lost acknowledged UPDATE for id=" << id << " expected>=" << min_val
        << " actual=" << it->second;
  }

  for (int32_t id : acked_deletes) {
    EXPECT_EQ(recovered_map.find(id), recovered_map.end())
        << "Resurrected acknowledged DELETE id=" << id;
  }

  // Untouched Batch-1 rows (`201..500` and `1001..1200`) must stay intact.
  for (int32_t id = 201; id <= 500; ++id) {
    auto it = recovered_map.find(id);
    ASSERT_NE(it, recovered_map.end()) << "Missing Batch-1 id=" << id;
    EXPECT_EQ(it->second, static_cast<int64_t>(id) * 10);
  }
  for (int32_t id = 1001; id <= 1200; ++id) {
    auto it = recovered_map.find(id);
    ASSERT_NE(it, recovered_map.end()) << "Missing Batch-1 id=" << id;
    EXPECT_EQ(it->second, static_cast<int64_t>(id) * 10);
  }

  // 5. Verify post-recovery live DML continues syncing with exact parity!
  MustExecOne(sess.get(),
              "INSERT INTO col_crash VALUES (999999, 5, 424242, "
              "repeat('p', 80), repeat('p', 80), repeat('p', 80), "
              "repeat('p', 80), repeat('p', 80), repeat('p', 80))");
  MustExecOne(sess.get(), "UPDATE col_crash SET val = val + 7 WHERE id = 201");
  MustExecOne(sess.get(), "DELETE FROM col_crash WHERE id = 202");
  ExpectColVsRowParity(sess.get(),
                       "SELECT grp, COUNT(*), SUM(val) FROM col_crash GROUP BY "
                       "grp ORDER BY grp");
  ExpectColVsRowParity(sess.get(),
                       "SELECT id, val FROM col_crash "
                       "WHERE id IN (201, 202, 999999) ORDER BY id");
}

// =============================================================================
// Scenario 9: Mid-TOAST-Write `SIGKILL` Durability & Monotonic `blob_id` Lease
// =============================================================================

TEST(SigkillCrashRecoveryTest, SigkillMidToastedWritesAndBlobIdMonotonicity) {
  constexpr int32_t kSeedRows = 24;
  const ChildContext child_ctx = GetChildContext();

  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S9 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();

    {
      auto init_sess = db->CreateSession();
      ChildMustExec(
          init_sess.get(),
          "CREATE TABLE toast_crash ("
          "id INT PRIMARY KEY, "
          "ver INT NOT NULL, "
          "hits INT NOT NULL, "
          "payload TEXT NOT NULL"
          ") WITH (toast_threshold = 2048, toast_compression = 'lz4')");

      for (int32_t id = 1; id <= kSeedRows; ++id) {
        const std::string p =
            MakeDeterministicIncompressibleToastPayload(id, 0);
        ChildMustExec(init_sess.get(), "INSERT INTO toast_crash VALUES (" +
                                           std::to_string(id) + ", 0, 0, '" +
                                           p + "')");
      }

      const CommittedToastOp ready{0, kSeedRows, 0};
      if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
        ::_exit(0);
      }
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedToastOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Thread 1: streams fresh toasted INSERTs allocating monotonic `blob_id`s.
    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 100;
           !pipe_broken.load(std::memory_order_acquire) && id < 2000; ++id) {
        const std::string p =
            MakeDeterministicIncompressibleToastPayload(id, 1);
        auto r = sess->Execute("INSERT INTO toast_crash VALUES (" +
                               std::to_string(id) + ", 1, 0, '" + p + "')");
        if (r.ok()) {
          emit(CommittedToastOp{1, id, 1});
        }
      }
    });

    // Thread 2: alternates payload-replacing UPDATEs (new blob_id + old blob
    // tombstone) on ids 1..8 and zero-amplification metadata-only UPDATEs
    // (preserving existing external pointer verbatim) on ids 9..16.
    std::thread updater([&]() {
      auto sess = db->CreateSession();
      std::vector<int32_t> versions(9, 0);
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 1000;
           ++iter) {
        if ((iter & 1) == 0) {
          const int32_t id = 1 + (iter / 2) % 8;
          const int32_t next_ver = versions[static_cast<size_t>(id)] + 1;
          const std::string p =
              MakeDeterministicIncompressibleToastPayload(id, next_ver);
          auto r = sess->Execute(
              "UPDATE toast_crash SET ver = " + std::to_string(next_ver) +
              ", payload = '" + p + "' WHERE id = " + std::to_string(id));
          if (r.ok()) {
            versions[static_cast<size_t>(id)] = next_ver;
            emit(CommittedToastOp{2, id, next_ver});
          }
        } else {
          const int32_t id = 9 + (iter / 2) % 8;
          auto r = sess->Execute(
              "UPDATE toast_crash SET hits = hits + 1 WHERE id = " +
              std::to_string(id));
          if (r.ok()) {
            emit(CommittedToastOp{3, id, 0});
          }
        }
      }
    });

    // Thread 3: deletes toasted rows 17..24 (tombstoning old external blobs).
    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 17;
           !pipe_broken.load(std::memory_order_acquire) && id <= 24; ++id) {
        auto r = sess->Execute("DELETE FROM toast_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedToastOp{4, id, 0});
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });

    inserter.join();
    updater.join();
    deleter.join();
    ::_exit(0);
  }

  // --- Parent Process --------------------------------------------------------
  ScopedTempDir tmp("rocksql_sigkill_s9_toast_blob_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidToastedWritesAndBlobIdMonotonicity",
                          tmp.path(), "run"));

  CommittedToastOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.id, kSeedRows);

  std::set<int32_t> acked_inserts;
  std::map<int32_t, int32_t> acked_payload_ver;
  std::set<int32_t> acked_deletes;
  size_t acked_meta_updates = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 20u || acked_payload_ver.size() < 8u ||
         acked_meta_updates < 10u || acked_deletes.size() < 4u) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent TOAST writes: ins="
        << acked_inserts.size() << " upd=" << acked_payload_ver.size()
        << " meta_upd=" << acked_meta_updates
        << " del=" << acked_deletes.size();

    CommittedToastOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.id);
    } else if (op.kind == 2) {
      acked_payload_ver[op.id] = std::max(acked_payload_ver[op.id], op.ver);
    } else if (op.kind == 3) {
      ++acked_meta_updates;
    } else if (op.kind == 4) {
      acked_deletes.insert(op.id);
    }
  }

  // Deliver real `SIGKILL` mid-flight while TOAST writes are active!
  child.SendSigkill();

  for (;;) {
    CommittedToastOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.id);
    } else if (op.kind == 2) {
      acked_payload_ver[op.id] = std::max(acked_payload_ver[op.id], op.ver);
    } else if (op.kind == 4) {
      acked_deletes.insert(op.id);
    }
  }
  child.ExpectDiedFromSigkill();

  // --- Restart Database on Same `data_dir` -----------------------------------
  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // 1. Scan EVERY live row and verify bit-for-bit detoasting and exact
  //    deterministic payload parity (catches any dangling or torn blob writes).
  QueryResult all_rows = MustExecOne(
      sess.get(), "SELECT id, ver, hits, payload FROM toast_crash ORDER BY id");
  ASSERT_FALSE(all_rows.rows.empty());

  std::map<int32_t, int32_t> recovered_ver;
  for (const auto& row : all_rows.rows) {
    const int32_t id = row[0].GetInt4();
    const int32_t ver = row[1].GetInt4();
    const std::string& payload = row[3].GetText();
    recovered_ver[id] = ver;

    const std::string expected =
        MakeDeterministicIncompressibleToastPayload(id, ver);
    EXPECT_EQ(payload, expected)
        << "Detoasted payload mismatch after SIGKILL for id=" << id
        << " ver=" << ver;
  }

  // 2. Verify 100% durability of acknowledged INSERTs, UPDATEs, and DELETEs.
  for (int32_t id : acked_inserts) {
    ASSERT_TRUE(recovered_ver.contains(id))
        << "Lost acknowledged toasted INSERT id=" << id;
    EXPECT_EQ(recovered_ver[id], 1);
  }
  for (const auto& [id, min_ver] : acked_payload_ver) {
    ASSERT_TRUE(recovered_ver.contains(id))
        << "Missing updated toasted row id=" << id;
    EXPECT_GE(recovered_ver[id], min_ver)
        << "Lost acknowledged toasted UPDATE for id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(recovered_ver.contains(id))
        << "Resurrected acknowledged toasted DELETE id=" << id;
  }

  // 3. Scan `cf_blob` for the table to find the maximum pre-crash `blob_id`,
  //    then verify post-crash `AllocateBlobId()` and new toasted INSERTs
  //    strictly exceed every pre-crash `blob_id` without overwriting anything.
  auto tbl_res = db->catalog()->GetTable("public", "toast_crash");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  const uint32_t storage_id = tbl_res.value()->effective_storage_id();
  const std::string blob_prefix = KeyCodec::EncodeBlobTablePrefix(storage_id);
  const std::string blob_upper = KeyCodec::PrefixUpperBound(blob_prefix);

  uint64_t max_pre_crash_blob_id = 0;
  size_t pre_crash_blob_count = 0;
  {
    auto it = db->engine()->NewStorageIterator(
        blob_prefix, db->txn_manager()->CurrentTimestamp(), blob_prefix,
        blob_upper);
    for (it->Seek(blob_prefix); it->Valid(); it->Next()) {
      const std::string_view k = it->Key();
      ASSERT_EQ(k.size(), 17u);
      const uint64_t bid = DecodeBigEndianU64(k.substr(9, 8));
      max_pre_crash_blob_id = std::max(max_pre_crash_blob_id, bid);
      ++pre_crash_blob_count;
    }
    ASSERT_TRUE(it->status().ok()) << it->status().message();
  }
  ASSERT_GT(pre_crash_blob_count, 0u);
  ASSERT_GT(max_pre_crash_blob_id, 0u);

  auto next_bid_res = db->engine()->AllocateBlobId();
  ASSERT_TRUE(next_bid_res.ok()) << next_bid_res.status().message();
  EXPECT_GT(next_bid_res.value(), max_pre_crash_blob_id)
      << "Post-crash AllocateBlobId() collided with pre-crash cf_blob keys!";

  // Insert post-crash toasted rows and verify both new and pre-crash rows read
  // back cleanly.
  for (int32_t id = 9000; id < 9005; ++id) {
    const std::string p = MakeDeterministicIncompressibleToastPayload(id, 7);
    MustExecOne(sess.get(), "INSERT INTO toast_crash VALUES (" +
                                std::to_string(id) + ", 7, 1, '" + p + "')");
  }
  for (int32_t id = 9000; id < 9005; ++id) {
    EXPECT_EQ(QueryTextScalar(sess.get(),
                              "SELECT payload FROM toast_crash WHERE id = " +
                                  std::to_string(id)),
              MakeDeterministicIncompressibleToastPayload(id, 7));
  }
  EXPECT_EQ(QueryTextScalar(sess.get(),
                            "SELECT payload FROM toast_crash WHERE id = 9"),
            MakeDeterministicIncompressibleToastPayload(9, 0));

  // 4. Verify post-crash `VACUUM` completes cleanly across all 4 UDT CFs.
  ASSERT_TRUE(db->RunVacuum().ok());
}

// =============================================================================
// Stage 3C Scenario A: `SIGKILL` After Source DML Commit Before CAGG Refresh
// =============================================================================
//
// Proves that `cf_sys["cagg_dirty:<cagg_id>:<commit_ts>"]` commits atomically
// in the exact same WAL WriteBatch as source DML (`sync_wal=true`), survives
// abrupt `SIGKILL` before any refresh runs, and drives exact incremental
// reconciliation on restart.
TEST(SigkillCrashRecoveryTest, SigkillCaggDirtyMarkersSurviveBeforeRefresh) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("CAGG-A Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(),
                  "CREATE TABLE cagg_src ("
                  "  id INT PRIMARY KEY,"
                  "  ts TIMESTAMP NOT NULL,"
                  "  dev INT NOT NULL,"
                  "  v INT NOT NULL"
                  ")");
    ChildMustExec(sess.get(),
                  "INSERT INTO cagg_src VALUES "
                  "  (1, '2025-01-01 00:10:00', 1, 10),"
                  "  (2, '2025-01-01 01:10:00', 1, 20)");
    ChildMustExec(sess.get(),
                  "CREATE MATERIALIZED VIEW mv_cagg_a WITH ("
                  "  continuous = on, realtime = off, refresh_lag = '0 seconds'"
                  ") AS SELECT time_bucket('1 hour', ts) AS b, dev, "
                  "COUNT(*) AS cnt, SUM(v) AS s FROM cagg_src GROUP BY 1, 2");

    // Mutate historical already-materialized buckets (INSERT, UPDATE, DELETE)
    // WITHOUT running REFRESH, then signal parent to `SIGKILL` immediately!
    ChildMustExec(sess.get(),
                  "INSERT INTO cagg_src VALUES "
                  "(3, '2025-01-01 00:30:00', 1, 100)");
    ChildMustExec(sess.get(), "UPDATE cagg_src SET v = 50 WHERE id = 2");
    ChildMustExec(sess.get(), "DELETE FROM cagg_src WHERE id = 1");

    const uint8_t ready = 1;
    (void)WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready));
    // Park until parent delivers `SIGKILL`.
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }

  ScopedTempDir tmp("rocksql_sigkill_cagg_dirty_before_refresh");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillCaggDirtyMarkersSurviveBeforeRefresh",
                          tmp.path(), "run"));

  uint8_t ready = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 30000),
            PipeReadStatus::OK);
  child.SendSigkill();
  child.ExpectDiedFromSigkill();

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Dirty markers MUST have survived `SIGKILL`!
  EXPECT_GE(QueryInt8Scalar(sess.get(),
                            "SELECT pending_dirty_ranges "
                            "FROM pg_catalog.rocksql_continuous_aggregates "
                            "WHERE view_name = 'mv_cagg_a'"),
            1);

  MustExecOne(sess.get(), "REFRESH MATERIALIZED VIEW mv_cagg_a");
  EXPECT_EQ(QueryInt8Scalar(sess.get(),
                            "SELECT pending_dirty_ranges "
                            "FROM pg_catalog.rocksql_continuous_aggregates "
                            "WHERE view_name = 'mv_cagg_a'"),
            0);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_a"), 150);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(cnt) FROM mv_cagg_a"), 2);
}

// =============================================================================
// Stage 3C Scenario B: `SIGKILL` Mid-Multi-Chunk `REFRESH MATERIALIZED VIEW`
// =============================================================================
//
// Seeds >120 hourly buckets (5+ chunks of 24 buckets), triggers `REFRESH`, and
// delivers `SIGKILL` mid-refresh. After restart, verifies that:
//   1. `realtime = on` immediately returns 100% exact parity (no duplicate or
//      missing buckets despite partial chunk progress).
//   2. A follow-up `REFRESH MATERIALIZED VIEW` finishes cleanly with 100%
//      parity under `realtime = off`.
TEST(SigkillCrashRecoveryTest, SigkillCaggMidMultiChunkRefreshRecoversCleanly) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("CAGG-B Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(),
                  "CREATE TABLE cagg_chunk_src ("
                  "  ts TIMESTAMP NOT NULL,"
                  "  dev INT NOT NULL,"
                  "  v INT NOT NULL"
                  ")");
    // Seed 144 hourly buckets (6 chunks of 24 buckets, 6 days).
    ChildMustExec(
        sess.get(),
        "INSERT INTO cagg_chunk_src "
        "SELECT '2025-01-01 00:15:00'::timestamp + "
        "  (g::text || ' hours')::interval, (g % 3) + 1, (g + 1) * 10 "
        "FROM generate_series(0, 143) AS g");
    ChildMustExec(sess.get(),
                  "CREATE MATERIALIZED VIEW mv_cagg_b WITH ("
                  "  continuous = on, realtime = on, refresh_lag = '0 seconds',"
                  "  partition_interval = '1 day'"
                  ") AS SELECT time_bucket('1 hour', ts) AS b, dev, "
                  "COUNT(*) AS cnt, SUM(v) AS s FROM cagg_chunk_src "
                  "GROUP BY 1, 2 WITH NO DATA");

    const uint8_t ready = 1;
    (void)WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready));

    // Loop refreshes so `SIGKILL` can interrupt an active multi-chunk refresh.
    for (;;) {
      (void)sess->Execute("REFRESH MATERIALIZED VIEW mv_cagg_b");
      (void)sess->Execute("REFRESH MATERIALIZED VIEW mv_cagg_b WITH NO DATA");
    }
  }

  ScopedTempDir tmp("rocksql_sigkill_cagg_mid_multichunk_refresh");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillCaggMidMultiChunkRefreshRecoversCleanly",
                          tmp.path(), "run"));

  uint8_t ready = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 30000),
            PipeReadStatus::OK);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  child.SendSigkill();
  child.ExpectDiedFromSigkill();

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  const int64_t expected_sum =
      QueryInt8Scalar(sess.get(), "SELECT SUM(v) FROM cagg_chunk_src");
  const int64_t expected_cnt =
      QueryInt8Scalar(sess.get(), "SELECT COUNT(*) FROM cagg_chunk_src");
  ASSERT_EQ(expected_cnt, 144);

  // Immediately after `SIGKILL` (even mid-chunk!), `realtime = on` MUST return
  // 100% exact parity with zero duplicates or gaps!
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_b"),
            expected_sum);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(cnt) FROM mv_cagg_b"),
            expected_cnt);

  // Finish refresh and confirm exact parity under `realtime = off`.
  MustExecOne(sess.get(), "REFRESH MATERIALIZED VIEW mv_cagg_b");
  MustExecOne(sess.get(),
              "ALTER MATERIALIZED VIEW mv_cagg_b SET (realtime = off)");
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_b"),
            expected_sum);
  EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(cnt) FROM mv_cagg_b"),
            expected_cnt);
}

// =============================================================================
// Stage 3C Scenario C: `SIGKILL` Mid `CREATE MATERIALIZED VIEW ... WITH DATA`
// =============================================================================
//
// Proves crash-safe recovery when `SIGKILL` lands during initial `WITH DATA`
// population after metadata commit: on reopen, the database opens cleanly and
// `mv_cagg_c` (if committed) either serves exact `realtime = on` results and
// finishes cleanly via `REFRESH MATERIALIZED VIEW`, or was not yet committed.
TEST(SigkillCrashRecoveryTest, SigkillCaggMidCreateWithDataRecoversCleanly) {
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("CAGG-C Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ChildMustExec(sess.get(),
                  "CREATE TABLE cagg_init_src ("
                  "  ts TIMESTAMP NOT NULL,"
                  "  v INT NOT NULL"
                  ")");
    ChildMustExec(sess.get(),
                  "INSERT INTO cagg_init_src "
                  "SELECT '2025-02-01 00:05:00'::timestamp + "
                  "  (g::text || ' hours')::interval, g + 1 "
                  "FROM generate_series(0, 119) AS g");

    const uint8_t ready = 1;
    (void)WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready));

    (void)sess->Execute(
        "CREATE MATERIALIZED VIEW mv_cagg_c WITH ("
        "  continuous = on, realtime = on, refresh_lag = '0 seconds'"
        ") AS SELECT time_bucket('1 hour', ts) AS b, COUNT(*) AS cnt, "
        "SUM(v) AS s FROM cagg_init_src GROUP BY 1");
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }

  ScopedTempDir tmp("rocksql_sigkill_cagg_mid_create_with_data");
  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillCaggMidCreateWithDataRecoversCleanly",
                          tmp.path(), "run"));

  uint8_t ready = 0;
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 30000),
            PipeReadStatus::OK);
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  child.SendSigkill();
  child.ExpectDiedFromSigkill();

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  const int64_t expected_sum =
      QueryInt8Scalar(sess.get(), "SELECT SUM(v) FROM cagg_init_src");
  ASSERT_EQ(expected_sum, 120 * 121 / 2);

  // If `CREATE` committed metadata before `SIGKILL`, `realtime = on` and
  // follow-up `REFRESH` must recover 100% cleanly; otherwise creating it now
  // must succeed cleanly with zero orphaned internal state.
  if (db->catalog()->GetMaterializedView("public", "mv_cagg_c").ok()) {
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_c"),
              expected_sum);
    MustExecOne(sess.get(), "REFRESH MATERIALIZED VIEW mv_cagg_c");
    MustExecOne(sess.get(),
                "ALTER MATERIALIZED VIEW mv_cagg_c SET (realtime = off)");
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_c"),
              expected_sum);
  } else {
    MustExecOne(sess.get(),
                "CREATE MATERIALIZED VIEW mv_cagg_c WITH ("
                "  continuous = on, realtime = off, refresh_lag = '0 seconds'"
                ") AS SELECT time_bucket('1 hour', ts) AS b, COUNT(*) AS cnt, "
                "SUM(v) AS s FROM cagg_init_src GROUP BY 1");
    EXPECT_EQ(QueryInt8Scalar(sess.get(), "SELECT SUM(s) FROM mv_cagg_c"),
              expected_sum);
  }
}
