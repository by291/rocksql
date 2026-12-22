// =============================================================================
// tests/integration/sigkill_sidecar_recovery_test.cpp — Sidecar SIGKILL Suite
// =============================================================================
//
// End-to-end `SIGKILL` crash-recovery tests for all 4 index sidecar engines
// (all in GTest suite `SigkillCrashRecoveryTest`):
//   1. SigkillMidHnswVectorWritesAndFlushZeroWalRecovery
//   2. SigkillMidBm25TextWritesAndFlushZeroWalRecovery
//   3. SigkillMidGraphWritesAndFlushZeroWalRecovery
//   4. SigkillMidSpatialWritesAndFlushZeroWalRecovery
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
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "graph_index/graph_format.hpp"
#include "graph_index/graph_index.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "spatial_index/spatial_segment.hpp"
#include "tests/integration/sigkill_crash_recovery_test_helpers.hpp"
#include "text_index/bm25_format.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/hnsw_format.hpp"
#include "vector_index/vector_index_manager.hpp"

using namespace rocksql;

namespace {

using namespace rocksql::sigkill_test;

}  // namespace

// =============================================================================
// Scenario 8: Mid-flight SIGKILL during live HNSW vector DML + compaction ->
// Zero-WAL recovery (manifest.bin + graph_<gen>.hnsw + delta tail replay).
// =============================================================================
TEST(SigkillCrashRecoveryTest,
     SigkillMidVectorHnswWritesAndCompactionZeroWalRecovery) {
  struct CommittedVecOp {
    int32_t kind = 0;       // 0 = READY, 1 = INSERT, 2 = UPDATE, 3 = DELETE
    int32_t target_id = 0;  // Primary key id
  };

  auto format_vec = [](int32_t seed) -> std::string {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::array<float, 8> v{};
    float norm_sq = 0.0f;
    for (float& x : v) {
      x = dist(rng);
      norm_sq += x * x;
    }
    const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-6f));
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
      if (i > 0) {
        s.push_back(',');
      }
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.5f", static_cast<double>(v[i] * inv));
      s += buf;
    }
    s.push_back(']');
    return s;
  };

  constexpr int32_t kInitialRows = 240;
  constexpr int32_t kExactTargetId = 5000;

  // --- Child Process ---------------------------------------------------------
  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S8 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();

    auto init_sess = db->CreateSession();
    ChildMustExec(init_sess.get(),
                  "CREATE TABLE vec_crash ("
                  "  id INT PRIMARY KEY,"
                  "  emb VECTOR(8) NOT NULL"
                  ")");

    std::string batch = "INSERT INTO vec_crash VALUES ";
    for (int32_t id = 1; id <= kInitialRows; ++id) {
      if (id > 1) {
        batch += ",";
      }
      batch +=
          "(" + std::to_string(id) + ", '" + format_vec(id * 17 + 3) + "')";
    }
    ChildMustExec(init_sess.get(), batch);

    ChildMustExec(
        init_sess.get(),
        "CREATE INDEX idx_vec_crash ON vec_crash USING hnsw "
        "(emb vector_cosine_ops) WITH (m = 12, ef_construction = 48)");
    ChildMustExec(init_sess.get(), "ANALYZE vec_crash");

    // Stage a synthetic stray `.tmp` file under `vector_index/` to verify
    // `RecoverOnOpen()` cleans up interrupted staging files after `SIGKILL`.
    {
      std::filesystem::path stray =
          child_ctx.data_dir / "vector_index" / "v_1" / "graph_999.hnsw.tmp";
      std::ofstream out(stray, std::ios::binary | std::ios::trunc);
      out << "partial_hnsw_staging_bytes";
      out.flush();
    }

    CommittedVecOp ready{0, kInitialRows};
    if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
      ChildFail("S8 ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedVecOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Commit exact-match target row `kExactTargetId` post-checkpoint!
    {
      ChildMustExec(init_sess.get(), "INSERT INTO vec_crash VALUES (" +
                                         std::to_string(kExactTargetId) +
                                         ", '[1,0,0,0,0,0,0,0]')");
      emit(CommittedVecOp{1, kExactTargetId});
    }

    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = kExactTargetId + 1;
           !pipe_broken.load(std::memory_order_acquire) && id < 8000; ++id) {
        auto r = sess->Execute("INSERT INTO vec_crash VALUES (" +
                               std::to_string(id) + ", '" +
                               format_vec(id * 31 + 7) + "')");
        if (r.ok()) {
          emit(CommittedVecOp{1, id});
        }
      }
    });

    std::thread updater([&]() {
      auto sess = db->CreateSession();
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 500; ++iter) {
        const int32_t id = 1 + (iter % 60);
        auto r = sess->Execute("UPDATE vec_crash SET emb = '" +
                               format_vec(90000 + iter * 13) +
                               "' WHERE id = " + std::to_string(id));
        if (r.ok()) {
          emit(CommittedVecOp{2, id});
        }
      }
    });

    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 150;
           !pipe_broken.load(std::memory_order_acquire) && id <= 220; ++id) {
        auto r = sess->Execute("DELETE FROM vec_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedVecOp{3, id});
        }
      }
    });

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
  ScopedTempDir tmp("rocksql_sigkill_s8_vector_hnsw_recovery");

  SpawnedChild child;
  ASSERT_TRUE(
      child.Spawn("SigkillMidVectorHnswWritesAndCompactionZeroWalRecovery",
                  tmp.path(), "run"));

  CommittedVecOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.target_id, kInitialRows);

  std::set<int32_t> acked_inserts;
  std::set<int32_t> acked_deletes;
  size_t total_updates = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 12u || total_updates < 12u ||
         acked_deletes.size() < 12u ||
         !acked_inserts.contains(kExactTargetId)) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent vector DML ops: ins="
        << acked_inserts.size() << " upd=" << total_updates
        << " del=" << acked_deletes.size();

    CommittedVecOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.target_id);
    } else if (op.kind == 2) {
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }

  // Deliver real `SIGKILL` mid-flight!
  child.SendSigkill();

  for (;;) {
    CommittedVecOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.target_id);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }
  child.ExpectDiedFromSigkill();

  // Verify `.tmp` file exists immediately post-crash and `manifest.bin`
  // survived intact.
  const std::filesystem::path vec_dir = tmp.path() / "vector_index";
  ASSERT_GE(CountTmpFilesRecursive(vec_dir), 1u);

  auto pre_manifest_res = hnsw_format::LoadManifest(vec_dir / "v_1");
  ASSERT_TRUE(pre_manifest_res.ok()) << pre_manifest_res.status().message();
  ASSERT_GT(pre_manifest_res.value().applied_ts, 0u);

  // --- Restart Database on Same `data_dir` (Zero-WAL Vector Recovery) --------
  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Zero `.tmp` leftovers after `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(vec_dir), 0u);

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_vector_indexes` reports `READY` with
  //    `lag_ts == 0`.
  QueryResult tel =
      MustExecOne(sess.get(),
                  "SELECT state, lag_ts FROM pg_catalog.rocksql_vector_indexes "
                  "WHERE index_name = 'idx_vec_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);

  // 3. Verify `EXPLAIN` uses `VectorIndexScan` and exact-match row
  //    `kExactTargetId` (inserted post-checkpoint before `SIGKILL`) is Top-1!
  QueryResult ex_qr =
      MustExecOne(sess.get(),
                  "EXPLAIN SELECT id FROM vec_crash "
                  "ORDER BY emb <=> '[1,0,0,0,0,0,0,0]' LIMIT 5");
  std::string ex_text;
  for (const auto& row : ex_qr.rows) {
    ex_text += row[0].ToPgText() + "\n";
  }
  EXPECT_NE(ex_text.find("VectorIndexScan on vec_crash using idx_vec_crash"),
            std::string::npos)
      << ex_text;

  QueryResult top1 = MustExecOne(
      sess.get(),
      "SELECT id FROM vec_crash ORDER BY emb <=> '[1,0,0,0,0,0,0,0]' LIMIT 1");
  ASSERT_EQ(top1.rows.size(), 1u);
  EXPECT_EQ(top1.rows[0][0].GetInt4(), kExactTargetId);

  // 4. Verify zero lost INSERTs and zero resurrected DELETEs in base table.
  QueryResult all_ids_qr = MustExecOne(sess.get(), "SELECT id FROM vec_crash");
  std::set<int32_t> live_ids;
  for (const auto& r : all_ids_qr.rows) {
    live_ids.insert(r[0].GetInt4());
  }
  for (int32_t id : acked_inserts) {
    EXPECT_TRUE(live_ids.contains(id)) << "Lost acknowledged INSERT id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(live_ids.contains(id))
        << "Resurrected acknowledged DELETE id=" << id;
  }

  // 5. Verify Recall@10 >= 0.95 after recovery across 10 random queries.
  MustExecOne(sess.get(), "SET hnsw.ef_search = 64");
  int hits = 0;
  constexpr int kQueries = 10;
  constexpr int kTopK = 10;
  for (int q = 0; q < kQueries; ++q) {
    const std::string qv = format_vec(77777 + q * 19);
    const std::string sql =
        "SELECT id FROM vec_crash ORDER BY emb <=> '" + qv + "' LIMIT 10";

    MustExecOne(sess.get(), "SET enable_indexscan = on");
    QueryResult hnsw_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = off");
    QueryResult exact_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = on");

    std::set<int32_t> exact_set;
    for (const auto& r : exact_qr.rows) {
      exact_set.insert(r[0].GetInt4());
    }
    for (const auto& r : hnsw_qr.rows) {
      const int32_t id = r[0].GetInt4();
      EXPECT_FALSE(acked_deletes.contains(id));
      if (exact_set.contains(id)) {
        ++hits;
      }
    }
  }
  const double recall =
      static_cast<double>(hits) / static_cast<double>(kQueries * kTopK);
  EXPECT_GE(recall, 0.95) << "Post-SIGKILL Recall@10 too low: " << recall;

  // 6. Verify live post-recovery DML continues syncing cleanly into HNSW!
  MustExecOne(sess.get(),
              "INSERT INTO vec_crash VALUES (99999, '[0,1,0,0,0,0,0,0]')");
  QueryResult post_top1 = MustExecOne(
      sess.get(),
      "SELECT id FROM vec_crash ORDER BY emb <=> '[0,1,0,0,0,0,0,0]' LIMIT 1");
  ASSERT_EQ(post_top1.rows.size(), 1u);
  EXPECT_EQ(post_top1.rows[0][0].GetInt4(), 99999);
}

// =============================================================================
// Scenario 9: Mid-flight SIGKILL during live BM25 full-text DML + checkpoint ->
// Zero-WAL recovery (manifest.bin + seg_<gen>.bm25 + ChangeStream tail replay).
// =============================================================================
TEST(SigkillCrashRecoveryTest,
     SigkillMidBm25WritesAndCheckpointZeroWalRecovery) {
  struct CommittedTextOp {
    int32_t kind = 0;       // 0 = READY, 1 = INSERT, 2 = UPDATE, 3 = DELETE
    int32_t target_id = 0;  // Primary key id
  };

  constexpr int32_t kInitialRows = 220;
  constexpr int32_t kExactTargetId = 6000;

  // --- Child Process ---------------------------------------------------------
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

    auto init_sess = db->CreateSession();
    ChildMustExec(init_sess.get(),
                  "CREATE TABLE txt_crash ("
                  "  id INT PRIMARY KEY,"
                  "  title TEXT NOT NULL,"
                  "  body TEXT NOT NULL"
                  ")");

    std::string batch = "INSERT INTO txt_crash VALUES ";
    for (int32_t id = 1; id <= kInitialRows; ++id) {
      if (id > 1) {
        batch += ",";
      }
      const std::string extra =
          (id % 10 == 0) ? " distributed consensus raft" : " telemetry log";
      batch += "(" + std::to_string(id) + ", 'Doc " + std::to_string(id) +
               "', 'rocksql baseline record " + std::to_string(id) + extra +
               "')";
    }
    ChildMustExec(init_sess.get(), batch);

    ChildMustExec(
        init_sess.get(),
        "CREATE INDEX idx_txt_crash ON txt_crash USING bm25 (title, body) "
        "WITH (tokenizer = 'standard', weights = '2.0,1.0')");
    ChildMustExec(init_sess.get(), "ANALYZE txt_crash");

    // Stage a synthetic stray `.tmp` file under `text_index/` to verify
    // `RecoverOnOpen()` cleans up interrupted staging files after `SIGKILL`.
    {
      std::filesystem::path stray =
          child_ctx.data_dir / "text_index" / "t_1" / "seg_999.bm25.tmp";
      std::ofstream out(stray, std::ios::binary | std::ios::trunc);
      out << "partial_bm25_staging_bytes";
      out.flush();
    }

    CommittedTextOp ready{0, kInitialRows};
    if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
      ChildFail("S9 ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedTextOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Commit exact-match anchor row `kExactTargetId` post-checkpoint!
    {
      ChildMustExec(init_sess.get(),
                    "INSERT INTO txt_crash VALUES (" +
                        std::to_string(kExactTargetId) +
                        ", 'ZeroWal CrashBeacon Anchor', "
                        "'crashbeacon bm25 zero wal recovery exact hit')");
      emit(CommittedTextOp{1, kExactTargetId});
    }

    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = kExactTargetId + 1;
           !pipe_broken.load(std::memory_order_acquire) && id < 9000; ++id) {
        auto r = sess->Execute(
            "INSERT INTO txt_crash VALUES (" + std::to_string(id) +
            ", 'Stream " + std::to_string(id) + "', 'livewave distributed " +
            std::to_string(id) + "')");
        if (r.ok()) {
          emit(CommittedTextOp{1, id});
        }
      }
    });

    std::thread updater([&]() {
      auto sess = db->CreateSession();
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 500; ++iter) {
        const int32_t id = 1 + (iter % 50);
        auto r = sess->Execute("UPDATE txt_crash SET body = 'updated term " +
                               std::to_string(iter) +
                               " consensus' WHERE id = " + std::to_string(id));
        if (r.ok()) {
          emit(CommittedTextOp{2, id});
        }
      }
    });

    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 140;
           !pipe_broken.load(std::memory_order_acquire) && id <= 200; ++id) {
        auto r = sess->Execute("DELETE FROM txt_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedTextOp{3, id});
        }
      }
    });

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
  ScopedTempDir tmp("rocksql_sigkill_s9_bm25_zero_wal_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidBm25WritesAndCheckpointZeroWalRecovery",
                          tmp.path(), "run"));

  CommittedTextOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.target_id, kInitialRows);

  std::set<int32_t> acked_inserts;
  std::set<int32_t> acked_deletes;
  size_t total_updates = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 12u || total_updates < 12u ||
         acked_deletes.size() < 12u ||
         !acked_inserts.contains(kExactTargetId)) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent BM25 DML ops: ins="
        << acked_inserts.size() << " upd=" << total_updates
        << " del=" << acked_deletes.size();

    CommittedTextOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.target_id);
    } else if (op.kind == 2) {
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }

  // Deliver real `SIGKILL` mid-flight!
  child.SendSigkill();

  for (;;) {
    CommittedTextOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.target_id);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.target_id);
    }
  }
  child.ExpectDiedFromSigkill();

  // Verify `.tmp` file exists immediately post-crash and `manifest.bin`
  // survived intact.
  const std::filesystem::path text_dir = tmp.path() / "text_index";
  ASSERT_GE(CountTmpFilesRecursive(text_dir), 1u);

  auto pre_manifest_res = bm25_format::LoadManifest(text_dir / "t_1");
  ASSERT_TRUE(pre_manifest_res.ok()) << pre_manifest_res.status().message();
  ASSERT_GT(pre_manifest_res.value().applied_ts, 0u);

  // --- Restart Database on Same `data_dir` (Zero-WAL BM25 Recovery) ----------
  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Zero `.tmp` leftovers after `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(text_dir), 0u);

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_text_indexes` reports `READY` with
  //    `lag_ts == 0`.
  QueryResult tel =
      MustExecOne(sess.get(),
                  "SELECT state, lag_ts FROM pg_catalog.rocksql_text_indexes "
                  "WHERE index_name = 'idx_txt_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);

  // 3. Verify `EXPLAIN` uses `Bm25IndexScan` and post-checkpoint exact-match
  //    row `kExactTargetId` is Top-1!
  QueryResult ex_qr = MustExecOne(
      sess.get(),
      "EXPLAIN SELECT id FROM txt_crash "
      "WHERE bm25_match(title, body, 'crashbeacon') "
      "ORDER BY bm25_score(title, body, 'crashbeacon') DESC LIMIT 5");
  std::string ex_text;
  for (const auto& row : ex_qr.rows) {
    ex_text += row[0].ToPgText() + "\n";
  }
  EXPECT_NE(ex_text.find("Bm25IndexScan on txt_crash using idx_txt_crash"),
            std::string::npos)
      << ex_text;

  QueryResult top1 = MustExecOne(
      sess.get(),
      "SELECT id FROM txt_crash "
      "WHERE bm25_match(title, body, 'crashbeacon') "
      "ORDER BY bm25_score(title, body, 'crashbeacon') DESC LIMIT 5");
  ASSERT_EQ(top1.rows.size(), 1u);
  EXPECT_EQ(top1.rows[0][0].GetInt4(), kExactTargetId);

  // 4. Verify zero lost INSERTs and zero resurrected DELETEs in BOTH base table
  //    AND BM25 index (`Bm25IndexScan` vs `enable_indexscan = off` parity)!
  QueryResult all_ids_qr = MustExecOne(sess.get(), "SELECT id FROM txt_crash");
  std::set<int32_t> live_ids;
  for (const auto& r : all_ids_qr.rows) {
    live_ids.insert(r[0].GetInt4());
  }
  for (int32_t id : acked_inserts) {
    EXPECT_TRUE(live_ids.contains(id)) << "Lost acknowledged INSERT id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(live_ids.contains(id))
        << "Resurrected acknowledged DELETE id=" << id;
  }

  for (const std::string& q :
       {"distributed", "consensus", "livewave", "baseline"}) {
    const std::string sql =
        "SELECT id FROM txt_crash WHERE bm25_match(title, body, '" + q +
        "') ORDER BY id";
    MustExecOne(sess.get(), "SET enable_indexscan = on");
    QueryResult idx_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = off");
    QueryResult seq_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = on");

    ASSERT_EQ(idx_qr.rows.size(), seq_qr.rows.size()) << "query=" << q;
    for (size_t i = 0; i < idx_qr.rows.size(); ++i) {
      const int32_t id = idx_qr.rows[i][0].GetInt4();
      EXPECT_EQ(id, seq_qr.rows[i][0].GetInt4()) << "query=" << q;
      EXPECT_FALSE(acked_deletes.contains(id));
    }
  }

  // 5. Verify live post-recovery DML continues syncing cleanly into BM25!
  MustExecOne(sess.get(),
              "INSERT INTO txt_crash VALUES "
              "(99999, 'PostRecovery Title', 'postrecoveryfreshbm25hit')");
  QueryResult post_hit = MustExecOne(
      sess.get(),
      "SELECT id FROM txt_crash "
      "WHERE bm25_match(title, body, 'postrecoveryfreshbm25hit') "
      "ORDER BY bm25_score(title, body, 'postrecoveryfreshbm25hit') DESC "
      "LIMIT 1");
  ASSERT_EQ(post_hit.rows.size(), 1u);
  EXPECT_EQ(post_hit.rows[0][0].GetInt4(), 99999);
}

// =============================================================================
// Scenario 8: Mid-Graph-Index Writes & VACUUM Flush `SIGKILL` Zero-WAL Recovery
// =============================================================================

TEST(SigkillCrashRecoveryTest, SigkillMidGraphWritesAndFlushZeroWalRecovery) {
  struct CommittedGraphOp {
    int32_t kind = 0;  // 0=ready, 1=insert, 2=update, 3=delete
    int32_t edge_id = 0;
  };

  constexpr int32_t kInitialEdges = 150;
  constexpr int32_t kAnchorEdgeId = 5000;

  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S8 Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto init_sess = db->CreateSession();

    ChildMustExec(init_sess.get(),
                  "CREATE TABLE graph_crash ("
                  "  id INT PRIMARY KEY,"
                  "  src BIGINT,"
                  "  dst BIGINT,"
                  "  w FLOAT8,"
                  "  lbl TEXT)");

    for (int32_t i = 1; i <= kInitialEdges; ++i) {
      ChildMustExec(init_sess.get(), "INSERT INTO graph_crash VALUES (" +
                                         std::to_string(i) + ", " +
                                         std::to_string(i) + ", " +
                                         std::to_string((i % 40) + 1) + ", " +
                                         std::to_string(i) + ".5, 'base')");
    }

    ChildMustExec(
        init_sess.get(),
        "CREATE INDEX idx_graph_crash ON graph_crash USING graph (src, dst) "
        "WITH (directed = true, weight_col = 'w', label_col = 'lbl')");
    if (Status vac_st = db->RunVacuum().status(); !vac_st.ok()) {
      ChildFail("S8 initial VACUUM", vac_st.message());
    }

    // Plant a stray `.tmp` file AND an orphan `g_999999` directory simulating
    // a crashed mid-build artifact that `RecoverOnOpen()` must sweep cleanly.
    {
      const std::filesystem::path g_root = child_ctx.data_dir / "graph_index";
      std::error_code ec;
      std::filesystem::create_directories(g_root / "g_999999", ec);
      std::ofstream out(g_root / "g_1" / "seg_999.graph.tmp.crash",
                        std::ios::binary);
      out << "partial_graph_staging_bytes";
      out.flush();
    }

    CommittedGraphOp ready{0, kInitialEdges};
    if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
      ChildFail("S8 ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedGraphOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Commit a deterministic post-checkpoint anchor edge!
    {
      ChildMustExec(init_sess.get(), "INSERT INTO graph_crash VALUES (" +
                                         std::to_string(kAnchorEdgeId) +
                                         ", 7777, 8888, 42.25, 'anchor')");
      emit(CommittedGraphOp{1, kAnchorEdgeId});
    }

    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = kAnchorEdgeId + 1;
           !pipe_broken.load(std::memory_order_acquire) && id < 9000; ++id) {
        auto r = sess->Execute(
            "INSERT INTO graph_crash VALUES (" + std::to_string(id) + ", " +
            std::to_string((id % 60) + 1) + ", " +
            std::to_string(((id * 7) % 60) + 1) + ", 2.5, 'stream')");
        if (r.ok()) {
          emit(CommittedGraphOp{1, id});
        }
      }
    });

    std::thread updater([&]() {
      auto sess = db->CreateSession();
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 500; ++iter) {
        const int32_t id = 1 + (iter % 40);
        auto r =
            sess->Execute("UPDATE graph_crash SET dst = " +
                          std::to_string(((iter * 3) % 50) + 1) +
                          ", w = " + std::to_string((iter % 10) + 1) +
                          ".75, lbl = 'upd' WHERE id = " + std::to_string(id));
        if (r.ok()) {
          emit(CommittedGraphOp{2, id});
        }
      }
    });

    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 100;
           !pipe_broken.load(std::memory_order_acquire) && id <= 150; ++id) {
        auto r = sess->Execute("DELETE FROM graph_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedGraphOp{3, id});
        }
      }
    });

    std::thread vacuum_flusher([&]() {
      int32_t flush_seq = 0;
      while (!pipe_broken.load(std::memory_order_acquire)) {
        if (db->RunVacuum().ok()) {
          emit(CommittedGraphOp{4, ++flush_seq});
        }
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
  ScopedTempDir tmp("rocksql_sigkill_s8_graph_zero_wal_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidGraphWritesAndFlushZeroWalRecovery",
                          tmp.path(), "run"));

  CommittedGraphOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_EQ(ready.edge_id, kInitialEdges);

  std::set<int32_t> acked_inserts;
  std::set<int32_t> acked_deletes;
  size_t total_updates = 0;
  size_t total_flushes = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 12u || total_updates < 12u ||
         acked_deletes.size() < 12u || total_flushes < 1u ||
         !acked_inserts.contains(kAnchorEdgeId)) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent graph DML/flush ops: ins="
        << acked_inserts.size() << " upd=" << total_updates
        << " del=" << acked_deletes.size() << " flushes=" << total_flushes;

    CommittedGraphOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.edge_id);
    } else if (op.kind == 2) {
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.edge_id);
    } else if (op.kind == 4) {
      ++total_flushes;
    }
  }

  // Deliver real `SIGKILL` mid-flight!
  child.SendSigkill();

  for (;;) {
    CommittedGraphOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.edge_id);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.edge_id);
    }
  }
  child.ExpectDiedFromSigkill();

  // Verify `.tmp` and orphan `g_999999` exist immediately post-crash and
  // `manifest.bin` survived intact.
  const std::filesystem::path graph_dir = tmp.path() / "graph_index";
  ASSERT_GE(CountTmpFilesRecursive(graph_dir), 1u);
  ASSERT_TRUE(std::filesystem::exists(graph_dir / "g_999999"));

  auto pre_manifest_res = graph_format::LoadManifest(graph_dir / "g_1");
  ASSERT_TRUE(pre_manifest_res.ok()) << pre_manifest_res.status().message();
  ASSERT_GT(pre_manifest_res.value().durable_applied_ts, 0u);

  // --- Restart Database on Same `data_dir` (Zero-WAL Graph Recovery) ---------
  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Zero `.tmp` leftovers and zero orphan `g_999999` after `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(graph_dir), 0u);
  EXPECT_FALSE(std::filesystem::exists(graph_dir / "g_999999"));

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_graph_indexes` reports `READY` with
  //    `lag_ts == 0`.
  QueryResult tel =
      MustExecOne(sess.get(),
                  "SELECT state, lag_ts FROM pg_catalog.rocksql_graph_indexes "
                  "WHERE index_name = 'idx_graph_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);

  // 3. Verify zero lost INSERTs and zero resurrected DELETEs in RowStore.
  QueryResult all_rows = MustExecOne(
      sess.get(), "SELECT id, src, dst, w, lbl FROM graph_crash ORDER BY id");
  std::set<int32_t> live_ids;
  std::map<std::tuple<int64_t, int64_t, int64_t, std::string>, int>
      rowstore_edges;
  for (const auto& r : all_rows.rows) {
    live_ids.insert(r[0].GetInt4());
    const int64_t src = r[1].GetInt8();
    const int64_t dst = r[2].GetInt8();
    const auto w_c =
        static_cast<int64_t>(std::llround(r[3].GetFloat8() * 100.0));
    const std::string lbl = r[4].IsNull() ? "<NULL>" : r[4].GetText();
    ++rowstore_edges[std::make_tuple(src, dst, w_c, lbl)];
  }
  for (int32_t id : acked_inserts) {
    EXPECT_TRUE(live_ids.contains(id)) << "Lost acknowledged INSERT id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(live_ids.contains(id))
        << "Resurrected acknowledged DELETE id=" << id;
  }

  // 4. Verify bit-for-bit `GraphReadView` vs RowStore parity across all edges!
  auto tbl = db->catalog()->GetTable("public", "graph_crash").value();
  uint32_t graph_idx_id = 0;
  for (const IndexCatalogEntry& idx : tbl->indexes) {
    if (idx.index_name == "idx_graph_crash") {
      graph_idx_id = idx.index_id;
      break;
    }
  }
  ASSERT_NE(graph_idx_id, 0u);
  auto gidx = db->graph_index_manager()->GetIndex(graph_idx_id);
  ASSERT_NE(gidx, nullptr);

  auto view = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
  ASSERT_TRUE(view.has_value());
  std::map<std::tuple<int64_t, int64_t, int64_t, std::string>, int> graph_edges;
  (void)view->ForEachLiveEdge([&](const GraphLogicalEdge& e) {
    const int64_t src = view->ResolveNode(e.src).as_int64();
    const int64_t dst = view->ResolveNode(e.dst).as_int64();
    const auto w_c = static_cast<int64_t>(std::llround(e.weight * 100.0));
    const auto lbl = view->ResolveEdgeLabel(e.raw_label_tag);
    const std::string lbl_s = lbl.has_value() ? std::string(*lbl) : "<NULL>";
    ++graph_edges[std::make_tuple(src, dst, w_c, lbl_s)];
    return true;
  });
  EXPECT_EQ(graph_edges, rowstore_edges);

  // 5. Verify post-recovery live DML continues syncing cleanly into GraphIndex.
  MustExecOne(
      sess.get(),
      "INSERT INTO graph_crash VALUES (99999, 12345, 54321, 9.5, 'post')");
  ASSERT_TRUE(db->graph_index_manager()->SyncAllNow().ok());
  auto view_post = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
  ASSERT_TRUE(view_post.has_value());
  auto u = view_post->LookupNode(GraphNodeKeyView::Int64(12345));
  ASSERT_TRUE(u.has_value());
  EXPECT_EQ(view_post->Degree(*u, GraphDirection::OUT, GraphLabelFilter{}), 1u);
}

// =============================================================================
// Scenario 8b: Mid-Spatial-Index Writes & Flush `SIGKILL` Zero-WAL Recovery
// =============================================================================
//
// Exercises concurrent OLTP `INSERT`/`UPDATE`/`DELETE` DML and `VACUUM`
// checkpoints on a `USING gist` STR-Tree spatial index with `sync_wal = true`,
// plants a stray `.tmp` file inside the live `si_<aid>` directory plus an
// orphan `si_999999` directory under `<data_dir>/spatial_index/`, delivers a
// real `SIGKILL` mid-flight, and verifies on reopen:
//   1. Zero `.tmp` leftovers and complete `si_999999` orphan directory cleanup.
//   2. `pg_catalog.rocksql_spatial_indexes` reports `READY` with `lag_ts == 0`.
//   3. Zero lost acknowledged `INSERT`s and zero resurrected `DELETE`s.
//   4. Exact `ST_DWithin` and `<->` KNN SQL parity between `SpatialIndexScan`
//      and `SET enable_indexscan = off` (`SeqScan`).
//   5. Live post-recovery DML continues syncing cleanly into the spatial index.
// =============================================================================

TEST(SigkillCrashRecoveryTest, SigkillMidSpatialWritesAndFlushZeroWalRecovery) {
  struct CommittedSpatialOp {
    int32_t kind = 0;  // 0=ready(id=aid), 1=insert, 2=update, 3=delete, 4=flush
    int32_t id = 0;
  };

  constexpr int32_t kInitialPointRows = 180;
  constexpr int32_t kAnchorRowId = 5000;

  const ChildContext child_ctx = GetChildContext();
  if (child_ctx.is_child) {
    DbConfig cfg;
    cfg.data_dir = child_ctx.data_dir.string();
    cfg.sync_wal = true;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      ChildFail("S8b Database::Open", db_res.status().message());
    }
    auto db = std::move(db_res).value();
    auto init_sess = db->CreateSession();

    ChildMustExec(init_sess.get(),
                  "CREATE TABLE spatial_crash ("
                  "  id INT PRIMARY KEY,"
                  "  tag TEXT,"
                  "  geom GEOMETRY)");

    for (int32_t i = 1; i <= kInitialPointRows; ++i) {
      const double x = static_cast<double>(i % 15) * 2.0;
      const double y = static_cast<double>(i / 15) * 2.0;
      ChildMustExec(init_sess.get(),
                    "INSERT INTO spatial_crash VALUES (" + std::to_string(i) +
                        ", 'base', 'SRID=4326;POINT(" + std::to_string(x) +
                        " " + std::to_string(y) + ")')");
    }
    ChildMustExec(init_sess.get(),
                  "INSERT INTO spatial_crash VALUES "
                  "(181, 'empty', 'SRID=4326;POINT EMPTY'), "
                  "(182, 'null', NULL)");

    ChildMustExec(
        init_sess.get(),
        "CREATE INDEX idx_spatial_crash ON spatial_crash USING gist (geom)");
    ChildMustExec(init_sess.get(), "ANALYZE spatial_crash");
    if (Status vac_st = db->RunVacuum().status(); !vac_st.ok()) {
      ChildFail("S8b initial VACUUM", vac_st.message());
    }

    // Look up the live `si_<artifact_id>` directory dynamically so the stray
    // staging file is planted directly inside the active artifact directory.
    auto tbl_res = db->catalog()->GetTable("public", "spatial_crash");
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      ChildFail("S8b GetTable", "failed locating spatial_crash catalog entry");
    }
    uint64_t artifact_id = 0;
    for (const IndexCatalogEntry& idx : tbl_res.value()->indexes) {
      if (idx.index_name == "idx_spatial_crash" && idx.IsGist()) {
        artifact_id = idx.sidecar_artifact_id;
        break;
      }
    }
    if (artifact_id == 0 ||
        artifact_id >
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      ChildFail("S8b artifact_id", "invalid spatial sidecar_artifact_id");
    }

    // Plant a stray `.tmp` file inside `si_<aid>` AND an orphan `si_999999`
    // directory simulating interrupted staging/build files that
    // `RecoverOnOpen()` must sweep cleanly on restart.
    {
      const std::filesystem::path s_root = child_ctx.data_dir / "spatial_index";
      const std::filesystem::path live_dir =
          s_root / ("si_" + std::to_string(artifact_id));
      std::error_code ec;
      std::filesystem::create_directories(s_root / "si_999999", ec);
      {
        std::ofstream orphan_out(s_root / "si_999999" / "tree_1.rtree",
                                 std::ios::binary);
        orphan_out << "orphan_spatial_segment_bytes";
        orphan_out.flush();
      }
      {
        std::ofstream tmp_out(live_dir / "tree_999.rtree.tmp.crash",
                              std::ios::binary);
        tmp_out << "partial_spatial_staging_bytes";
        tmp_out.flush();
      }
    }

    CommittedSpatialOp ready{0, static_cast<int32_t>(artifact_id)};
    if (!WriteAll(child_ctx.pipe_fd, &ready, sizeof(ready))) {
      ChildFail("S8b ready pipe write", "failed sending ready marker");
    }

    std::atomic<bool> pipe_broken{false};
    std::mutex pipe_mu;
    auto emit = [&](const CommittedSpatialOp& op) {
      std::lock_guard<std::mutex> lk(pipe_mu);
      if (!WriteAll(child_ctx.pipe_fd, &op, sizeof(op))) {
        pipe_broken.store(true, std::memory_order_release);
      }
    };

    // Commit a deterministic post-checkpoint anchor point so recovery queries
    // assert an exact post-checkpoint row as KNN Top-1 and ST_DWithin hit.
    {
      ChildMustExec(init_sess.get(),
                    "INSERT INTO spatial_crash VALUES (" +
                        std::to_string(kAnchorRowId) +
                        ", 'anchor', 'SRID=4326;POINT(10.25 10.25)')");
      emit(CommittedSpatialOp{1, kAnchorRowId});
    }

    std::thread inserter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = kAnchorRowId + 1;
           !pipe_broken.load(std::memory_order_acquire) && id < 9000; ++id) {
        const double x = static_cast<double>((id * 37) % 300) / 10.0;
        const double y = static_cast<double>((id * 53) % 240) / 10.0;
        auto r =
            sess->Execute("INSERT INTO spatial_crash VALUES (" +
                          std::to_string(id) + ", 'stream', 'SRID=4326;POINT(" +
                          std::to_string(x) + " " + std::to_string(y) + ")')");
        if (r.ok()) {
          emit(CommittedSpatialOp{1, id});
        }
      }
    });

    std::thread updater([&]() {
      auto sess = db->CreateSession();
      for (int32_t iter = 0;
           !pipe_broken.load(std::memory_order_acquire) && iter < 500; ++iter) {
        const int32_t id = 1 + (iter % 40);
        const double x = 5.0 + static_cast<double>((iter * 13) % 200) / 10.0;
        const double y = 4.0 + static_cast<double>((iter * 17) % 180) / 10.0;
        auto r = sess->Execute(
            "UPDATE spatial_crash SET tag = 'upd', geom = 'SRID=4326;POINT(" +
            std::to_string(x) + " " + std::to_string(y) +
            ")' WHERE id = " + std::to_string(id));
        if (r.ok()) {
          emit(CommittedSpatialOp{2, id});
        }
      }
    });

    std::thread deleter([&]() {
      auto sess = db->CreateSession();
      for (int32_t id = 100;
           !pipe_broken.load(std::memory_order_acquire) && id <= 150; ++id) {
        auto r = sess->Execute("DELETE FROM spatial_crash WHERE id = " +
                               std::to_string(id));
        if (r.ok()) {
          emit(CommittedSpatialOp{3, id});
        }
      }
    });

    std::thread vacuum_flusher([&]() {
      int32_t flush_seq = 0;
      while (!pipe_broken.load(std::memory_order_acquire)) {
        if (db->RunVacuum().ok()) {
          emit(CommittedSpatialOp{4, ++flush_seq});
        }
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
  ScopedTempDir tmp("rocksql_sigkill_s8b_spatial_zero_wal_recovery");

  SpawnedChild child;
  ASSERT_TRUE(child.Spawn("SigkillMidSpatialWritesAndFlushZeroWalRecovery",
                          tmp.path(), "run"));

  CommittedSpatialOp ready{};
  ASSERT_EQ(ReadExactWithTimeout(child.read_fd(), &ready, sizeof(ready), 60000),
            PipeReadStatus::OK);
  ASSERT_EQ(ready.kind, 0);
  ASSERT_GT(ready.id, 0);
  const int32_t artifact_id = ready.id;

  std::set<int32_t> acked_inserts;
  std::set<int32_t> acked_deletes;
  size_t total_updates = 0;
  size_t total_flushes = 0;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (acked_inserts.size() < 12u || total_updates < 12u ||
         acked_deletes.size() < 12u || total_flushes < 1u ||
         !acked_inserts.contains(kAnchorRowId)) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline)
        << "Timed out waiting for concurrent spatial DML/flush ops: ins="
        << acked_inserts.size() << " upd=" << total_updates
        << " del=" << acked_deletes.size() << " flushes=" << total_flushes;

    CommittedSpatialOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 5000);
    ASSERT_EQ(st, PipeReadStatus::OK);
    if (op.kind == 1) {
      acked_inserts.insert(op.id);
    } else if (op.kind == 2) {
      ++total_updates;
    } else if (op.kind == 3) {
      acked_deletes.insert(op.id);
    } else if (op.kind == 4) {
      ++total_flushes;
    }
  }

  // Deliver real `SIGKILL` mid-flight!
  child.SendSigkill();

  for (;;) {
    CommittedSpatialOp op{};
    const PipeReadStatus st =
        ReadExactWithTimeout(child.read_fd(), &op, sizeof(op), 2000);
    if (st != PipeReadStatus::OK) {
      break;
    }
    if (op.kind == 1) {
      acked_inserts.insert(op.id);
    } else if (op.kind == 3) {
      acked_deletes.insert(op.id);
    }
  }
  child.ExpectDiedFromSigkill();

  // Verify `.tmp` and orphan `si_999999` exist immediately post-crash and
  // `manifest.bin` survived intact inside `si_<aid>`.
  const std::filesystem::path spatial_dir = tmp.path() / "spatial_index";
  const std::filesystem::path live_art_dir =
      spatial_dir / ("si_" + std::to_string(artifact_id));
  ASSERT_GE(CountTmpFilesRecursive(spatial_dir), 1u);
  ASSERT_TRUE(std::filesystem::exists(spatial_dir / "si_999999"));

  auto pre_manifest_res = LoadSpatialManifest(live_art_dir);
  ASSERT_TRUE(pre_manifest_res.ok()) << pre_manifest_res.status().message();
  ASSERT_GT(pre_manifest_res.value().applied_ts, 0u);

  // --- Restart Database on Same `data_dir` (Zero-WAL Spatial Recovery) -------
  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // 1. Zero `.tmp` leftovers and zero orphan `si_999999` after
  //    `RecoverOnOpen()`.
  EXPECT_EQ(CountTmpFilesRecursive(spatial_dir), 0u);
  EXPECT_FALSE(std::filesystem::exists(spatial_dir / "si_999999"));

  auto sess = db->CreateSession();

  // 2. Verify `pg_catalog.rocksql_spatial_indexes` reports `READY` with
  //    `lag_ts == 0`.
  QueryResult tel = MustExecOne(
      sess.get(),
      "SELECT state, lag_ts FROM pg_catalog.rocksql_spatial_indexes "
      "WHERE index_name = 'idx_spatial_crash'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][1].GetInt8(), 0);

  // 3. Verify zero lost INSERTs and zero resurrected DELETEs in RowStore.
  QueryResult all_ids_qr =
      MustExecOne(sess.get(), "SELECT id FROM spatial_crash ORDER BY id");
  std::set<int32_t> live_ids;
  for (const auto& r : all_ids_qr.rows) {
    live_ids.insert(r[0].GetInt4());
  }
  for (int32_t id : acked_inserts) {
    EXPECT_TRUE(live_ids.contains(id)) << "Lost acknowledged INSERT id=" << id;
  }
  for (int32_t id : acked_deletes) {
    EXPECT_FALSE(live_ids.contains(id))
        << "Resurrected acknowledged DELETE id=" << id;
  }

  // 4. Verify `EXPLAIN` uses `SpatialIndexScan` when `enable_indexscan = on`
  //    and exact `ST_DWithin` parity against `SET enable_indexscan = off`.
  auto explain_text = [&](const std::string& sql) {
    QueryResult ex_qr = MustExecOne(sess.get(), "EXPLAIN " + sql);
    std::string text;
    for (const auto& row : ex_qr.rows) {
      text += row[0].ToPgText() + "\n";
    }
    return text;
  };

  const std::string dwithin_queries[] = {
      "SELECT id FROM spatial_crash "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(10.0 10.0)', 4.5) "
      "ORDER BY id",
      "SELECT id FROM spatial_crash "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(20.0 16.0)', 6.0) "
      "ORDER BY id",
  };
  for (size_t qi = 0; qi < std::size(dwithin_queries); ++qi) {
    const std::string& sql = dwithin_queries[qi];
    MustExecOne(sess.get(), "SET enable_indexscan = on");
    const std::string plan_on = explain_text(sql);
    EXPECT_NE(plan_on.find("SpatialIndexScan"), std::string::npos)
        << "sql=" << sql << "\n"
        << plan_on;
    QueryResult idx_qr = MustExecOne(sess.get(), sql);

    MustExecOne(sess.get(), "SET enable_indexscan = off");
    const std::string plan_off = explain_text(sql);
    EXPECT_EQ(plan_off.find("SpatialIndexScan"), std::string::npos)
        << "sql=" << sql << "\n"
        << plan_off;
    QueryResult seq_qr = MustExecOne(sess.get(), sql);
    MustExecOne(sess.get(), "SET enable_indexscan = on");

    ASSERT_EQ(idx_qr.rows.size(), seq_qr.rows.size()) << "sql=" << sql;
    bool saw_anchor = false;
    for (size_t i = 0; i < idx_qr.rows.size(); ++i) {
      const int32_t id = idx_qr.rows[i][0].GetInt4();
      EXPECT_EQ(id, seq_qr.rows[i][0].GetInt4()) << "sql=" << sql;
      EXPECT_FALSE(acked_deletes.contains(id));
      if (id == kAnchorRowId) {
        saw_anchor = true;
      }
    }
    if (qi == 0) {
      EXPECT_TRUE(saw_anchor)
          << "Post-checkpoint anchor row missing from ST_DWithin results";
    }
  }

  // 5. Verify exact `<->` KNN parity (Top-1 anchor + Top-15 distance parity)
  //    against `SET enable_indexscan = off`.
  {
    const std::string top1_sql =
        "SELECT id, geom <-> 'SRID=4326;POINT(10.25 10.25)' AS dist "
        "FROM spatial_crash "
        "ORDER BY geom <-> 'SRID=4326;POINT(10.25 10.25)' LIMIT 1";
    MustExecOne(sess.get(), "SET enable_indexscan = on");
    const std::string top1_plan = explain_text(top1_sql);
    EXPECT_NE(top1_plan.find("SpatialIndexScan"), std::string::npos)
        << top1_plan;
    QueryResult top1_idx = MustExecOne(sess.get(), top1_sql);
    ASSERT_EQ(top1_idx.rows.size(), 1u);
    EXPECT_EQ(top1_idx.rows[0][0].GetInt4(), kAnchorRowId);
    EXPECT_NEAR(top1_idx.rows[0][1].GetFloat8(), 0.0, 1e-9);

    const std::string knn_sql =
        "SELECT id, geom <-> 'SRID=4326;POINT(10.13 10.37)' AS dist "
        "FROM spatial_crash "
        "ORDER BY geom <-> 'SRID=4326;POINT(10.13 10.37)' LIMIT 15";
    const std::string knn_plan_on = explain_text(knn_sql);
    EXPECT_NE(knn_plan_on.find("SpatialIndexScan"), std::string::npos)
        << knn_plan_on;
    EXPECT_NE(knn_plan_on.find("mode=knn"), std::string::npos) << knn_plan_on;
    QueryResult knn_idx = MustExecOne(sess.get(), knn_sql);

    MustExecOne(sess.get(), "SET enable_indexscan = off");
    const std::string knn_plan_off = explain_text(knn_sql);
    EXPECT_EQ(knn_plan_off.find("SpatialIndexScan"), std::string::npos)
        << knn_plan_off;
    QueryResult knn_seq = MustExecOne(sess.get(), knn_sql);

    // Full oracle handles arbitrary tie-breaking among equal-distance points.
    QueryResult knn_oracle = MustExecOne(
        sess.get(),
        "SELECT id, geom <-> 'SRID=4326;POINT(10.13 10.37)' AS dist "
        "FROM spatial_crash WHERE geom IS NOT NULL "
        "ORDER BY dist, id");
    MustExecOne(sess.get(), "SET enable_indexscan = on");

    ASSERT_EQ(knn_idx.rows.size(), knn_seq.rows.size());
    ASSERT_EQ(knn_idx.rows.size(), 15u);
    std::map<int32_t, double> oracle_dist;
    for (const auto& r : knn_oracle.rows) {
      if (!r[1].IsNull()) {
        oracle_dist.emplace(r[0].GetInt4(), r[1].GetFloat8());
      }
    }
    double prev_dist = -1.0;
    std::unordered_set<int32_t> seen_ids;
    for (size_t i = 0; i < knn_idx.rows.size(); ++i) {
      const int32_t idx_id = knn_idx.rows[i][0].GetInt4();
      ASSERT_TRUE(seen_ids.insert(idx_id).second)
          << "Duplicate KNN row id=" << idx_id;
      const double idx_d = knn_idx.rows[i][1].GetFloat8();
      const double seq_d = knn_seq.rows[i][1].GetFloat8();
      EXPECT_FALSE(acked_deletes.contains(idx_id));
      EXPECT_GE(idx_d + 1e-12, prev_dist);
      prev_dist = idx_d;
      EXPECT_NEAR(idx_d, seq_d, 1e-9);
      auto it = oracle_dist.find(idx_id);
      ASSERT_NE(it, oracle_dist.end()) << "Unknown KNN row id=" << idx_id;
      EXPECT_NEAR(it->second, idx_d, 1e-9);
    }
  }

  // 6. Verify live post-recovery DML continues syncing cleanly into spatial
  //    index!
  MustExecOne(sess.get(),
              "INSERT INTO spatial_crash VALUES "
              "(99999, 'post', 'SRID=4326;POINT(500.0 500.0)')");
  const std::string post_sql =
      "SELECT id FROM spatial_crash "
      "WHERE ST_DWithin(geom, 'SRID=4326;POINT(500.0 500.0)', 1.0)";
  const std::string post_plan = explain_text(post_sql);
  ASSERT_NE(post_plan.find("SpatialIndexScan"), std::string::npos) << post_plan;
  QueryResult post_hit = MustExecOne(sess.get(), post_sql);
  ASSERT_EQ(post_hit.rows.size(), 1u);
  EXPECT_EQ(post_hit.rows[0][0].GetInt4(), 99999);
}
