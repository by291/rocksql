// =============================================================================
// tests/integration/graph_index_lifecycle_integration_test.cpp
// =============================================================================
//
// End-to-end integration tests for RockSQL Native CSR/CSC Graph Indexes:
//   1. Online `CREATE INDEX ... USING graph` with concurrent OLTP DML,
//      explicit-transaction `25001` rejection, `pg_am` / `pg_get_indexdef` /
//      `pg_class.reloptions` / `rocksql_graph_indexes` views, and `graph.*` GUCs
//   2. `ALTER TABLE` evolution (O(1) `RENAME COLUMN`, `DROP COLUMN`
//      `RESTRICT`/`CASCADE`, O(1) unrelated leading-column `DROP` slot shift,
//      `ALTER COLUMN TYPE` compatible vs incompatible), O(1) `TRUNCATE TABLE`,
//      and transactional `DROP INDEX` (`ROLLBACK` vs `COMMIT` + `VACUUM`)
//   3. MVCC compaction (`PinReadView` + `BuildEphemeralSegmentAtSnapshot`
//      historical fallback with exact `OperatorMemoryPool` accounting)
//   4. Tight `graph_index_memory_budget_bytes` LRU eviction, concurrent
//      single-flight cold reload (`EVICTED -> RELOADING -> READY`), and zero
//      memory leaks across drops
//   5. Corrupt `manifest.bin` and corrupt `seg_<gen>.graph` automatic
//      live-snapshot recovery on `Database::Open()`
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "common/base/config.hpp"
#include "graph_index/graph_format.hpp"
#include "graph_index/graph_index.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct ScopedTempDir {
  fs::path path;
  explicit ScopedTempDir(const std::string& name)
      : path(fs::temp_directory_path() / name) {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

QueryResult MustExec(Session* sess, const std::string& sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  err: "
                        << (res.ok() ? "" : res.status().message());
  if (!res.ok() || res.value().empty()) {
    return {};
  }
  return std::move(res.value().back());
}

using EdgeMultiset =
    std::map<std::tuple<int64_t, int64_t, int64_t, std::string>, int>;

EdgeMultiset CollectEdgesFromView(const GraphReadView& view) {
  EdgeMultiset edges;
  (void)view.ForEachLiveEdge([&](const GraphLogicalEdge& e) {
    const int64_t src = view.ResolveNode(e.src).as_int64();
    const int64_t dst = view.ResolveNode(e.dst).as_int64();
    const auto w_centis = static_cast<int64_t>(std::llround(e.weight * 100.0));
    const auto lbl = view.ResolveEdgeLabel(e.raw_label_tag);
    const std::string lbl_str = lbl.has_value() ? std::string(*lbl) : "<NULL>";
    ++edges[std::make_tuple(src, dst, w_centis, lbl_str)];
    return true;
  });
  return edges;
}

EdgeMultiset CollectEdgesFromSql(Session* sess, const std::string& table_name,
                                 const std::string& src_col = "src",
                                 const std::string& dst_col = "dst",
                                 const std::string& w_col = "w",
                                 const std::string& lbl_col = "lbl") {
  EdgeMultiset edges;
  const std::string sql = "SELECT " + src_col + ", " + dst_col + ", " + w_col +
                          ", " + lbl_col + " FROM " + table_name;
  QueryResult qr = MustExec(sess, sql);
  for (const auto& row : qr.rows) {
    if (row[0].IsNull() || row[1].IsNull()) {
      continue;
    }
    const int64_t src = (row[0].Type().id == TypeId::INT4)
                            ? static_cast<int64_t>(row[0].GetInt4())
                            : row[0].GetInt8();
    const int64_t dst = (row[1].Type().id == TypeId::INT4)
                            ? static_cast<int64_t>(row[1].GetInt4())
                            : row[1].GetInt8();
    double w = 1.0;
    if (!row[2].IsNull()) {
      if (row[2].Type().id == TypeId::INT4) {
        w = static_cast<double>(row[2].GetInt4());
      } else if (row[2].Type().id == TypeId::INT8) {
        w = static_cast<double>(row[2].GetInt8());
      } else if (row[2].Type().id == TypeId::FLOAT8) {
        w = row[2].GetFloat8();
      } else if (row[2].Type().id == TypeId::NUMERIC) {
        w = scalar_cast::NumericToFloat8(row[2].GetNumeric(),
                                         row[2].Type().scale)
                .value();
      }
    }
    const auto w_centis = static_cast<int64_t>(std::llround(w * 100.0));
    const std::string lbl = row[3].IsNull() ? "<NULL>" : row[3].GetText();
    ++edges[std::make_tuple(src, dst, w_centis, lbl)];
  }
  return edges;
}

const IndexCatalogEntry* FindGraphIndexMeta(const TableCatalogEntry& tbl,
                                            std::string_view idx_name) {
  for (const IndexCatalogEntry& idx : tbl.indexes) {
    if (idx.index_name == idx_name && idx.IsGraph()) {
      return &idx;
    }
  }
  return nullptr;
}

// =============================================================================
// 1. Online CREATE INDEX + Concurrent DML + 25001 Guard + Catalog Views + GUCs
// =============================================================================

TEST(GraphIndexLifecycleIntegrationTest,
     OnlineCreateIndexConcurrentDmlTxnGuardAndCatalogViews) {
  ScopedTempDir tmp("rocksql_graph_online_create_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE edges ("
           "  id INT PRIMARY KEY,"
           "  src INT,"
           "  dst BIGINT,"
           "  w NUMERIC(10, 2),"
           "  lbl TEXT)");

  for (int i = 1; i <= 120; ++i) {
    MustExec(sess.get(), "INSERT INTO edges VALUES (" + std::to_string(i) +
                             ", " + std::to_string(i) + ", " +
                             std::to_string((i % 50) + 1) + ", " +
                             std::to_string(i) + ".50, 'follows')");
  }
  // Include a row with NULL endpoint (must be ignored by graph index).
  MustExec(sess.get(),
           "INSERT INTO edges VALUES (9999, NULL, 1, 2.00, 'skip')");

  // Explicit transaction block must reject online `USING graph` with 25001.
  MustExec(sess.get(), "BEGIN");
  auto in_txn_res =
      sess->Execute("CREATE INDEX idx_bad_txn ON edges USING graph (src, dst)");
  ASSERT_FALSE(in_txn_res.ok());
  EXPECT_EQ(in_txn_res.status().sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
  MustExec(sess.get(), "ROLLBACK");

  // Run concurrent OLTP DML while online `CREATE INDEX ... USING graph` runs.
  std::atomic<bool> stop_writer{false};
  std::atomic<int> writer_ops{0};
  std::thread writer([&]() {
    auto wsess = db->CreateSession();
    int next_id = 200;
    while (!stop_writer.load(std::memory_order_acquire) && next_id < 260) {
      auto r1 = wsess->Execute(
          "INSERT INTO edges VALUES (" + std::to_string(next_id) + ", " +
          std::to_string(next_id % 30 + 1) + ", " +
          std::to_string((next_id + 7) % 30 + 1) + ", 1.25, 'live')");
      if (r1.ok()) {
        ++writer_ops;
      }
      if (next_id % 3 == 0) {
        (void)wsess->Execute(
            "UPDATE edges SET w = 9.75, lbl = 'upd' WHERE id = " +
            std::to_string((next_id % 40) + 1));
      }
      if (next_id % 5 == 0) {
        (void)wsess->Execute("DELETE FROM edges WHERE id = " +
                             std::to_string(60 + (next_id % 40)));
      }
      ++next_id;
    }
  });

  MustExec(sess.get(),
           "CREATE INDEX idx_edges_g ON edges USING graph (src, dst) "
           "WITH (directed = true, weight_col = 'w', label_col = 'lbl')");
  stop_writer.store(true, std::memory_order_release);
  writer.join();

  // Wait for sidecar sync and verify 100% parity with RowStore.
  ASSERT_TRUE(db->graph_index_manager()->SyncAllNow().ok());

  auto tbl = db->catalog()->GetTable("public", "edges").value();
  const IndexCatalogEntry* idx_meta = FindGraphIndexMeta(*tbl, "idx_edges_g");
  ASSERT_NE(idx_meta, nullptr);

  const uint64_t cur_ts = db->txn_manager()->CurrentTimestamp();
  auto caught_up = db->graph_index_manager()->WaitForVisibleTs(
      idx_meta->index_id, idx_meta->sidecar_artifact_id, cur_ts, 5000);
  ASSERT_TRUE(caught_up.ok());
  EXPECT_TRUE(caught_up.value());

  auto gidx = db->graph_index_manager()->GetIndex(idx_meta->index_id);
  ASSERT_NE(gidx, nullptr);
  auto view = gidx->PinReadView(cur_ts);
  ASSERT_TRUE(view.has_value());
  EXPECT_EQ(CollectEdgesFromView(*view),
            CollectEdgesFromSql(sess.get(), "edges"));

  // Check `pg_am`, `pg_get_indexdef`, `pg_class.reloptions`, and
  // `pg_catalog.rocksql_graph_indexes`.
  QueryResult am_qr = MustExec(
      sess.get(),
      "SELECT oid, amname FROM pg_catalog.pg_am WHERE amname = 'graph'");
  ASSERT_EQ(am_qr.rows.size(), 1u);
  EXPECT_EQ(am_qr.rows[0][0].GetInt8(), 603);
  EXPECT_EQ(am_qr.rows[0][1].GetText(), "graph");

  QueryResult def_qr =
      MustExec(sess.get(),
               "SELECT pg_get_indexdef(oid) FROM pg_catalog.pg_class "
               "WHERE relname = 'idx_edges_g'");
  ASSERT_EQ(def_qr.rows.size(), 1u);
  const std::string idxdef = def_qr.rows[0][0].GetText();
  EXPECT_NE(idxdef.find("USING graph (src, dst)"), std::string::npos) << idxdef;
  EXPECT_NE(idxdef.find("directed=true, weight_col='w', label_col='lbl'"),
            std::string::npos)
      << idxdef;

  QueryResult tel_qr = MustExec(
      sess.get(),
      "SELECT index_name, state, key_type, directed, has_weights, has_labels, "
      "       node_count, live_edge_count, resident_bytes, lag_ts "
      "FROM pg_catalog.rocksql_graph_indexes WHERE index_name = 'idx_edges_g'");
  ASSERT_EQ(tel_qr.rows.size(), 1u);
  EXPECT_EQ(tel_qr.rows[0][0].GetText(), "idx_edges_g");
  EXPECT_EQ(tel_qr.rows[0][1].GetText(), "READY");
  EXPECT_EQ(tel_qr.rows[0][2].GetText(), "bigint");
  EXPECT_TRUE(tel_qr.rows[0][3].GetBool());
  EXPECT_TRUE(tel_qr.rows[0][4].GetBool());
  EXPECT_TRUE(tel_qr.rows[0][5].GetBool());
  EXPECT_GT(tel_qr.rows[0][6].GetInt8(), 0);
  EXPECT_GT(tel_qr.rows[0][7].GetInt8(), 0);
  EXPECT_GT(tel_qr.rows[0][8].GetInt8(), 0);
  EXPECT_EQ(tel_qr.rows[0][9].GetInt8(), 0);

  // Transactional `SET LOCAL graph.*` GUC isolation.
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "SET LOCAL graph.sync_wait_timeout_ms = 1234");
  MustExec(sess.get(), "SET LOCAL graph.max_hops = 12");
  MustExec(sess.get(), "SET LOCAL graph.max_visited_nodes = 20000");
  EXPECT_EQ(MustExec(sess.get(), "SHOW graph.sync_wait_timeout_ms")
                .rows[0][0]
                .GetText(),
            "1234");
  EXPECT_EQ(MustExec(sess.get(), "SHOW graph.max_hops").rows[0][0].GetText(),
            "12");
  EXPECT_EQ(
      MustExec(sess.get(), "SHOW graph.max_visited_nodes").rows[0][0].GetText(),
      "20000");
  MustExec(sess.get(), "ROLLBACK");
  EXPECT_EQ(MustExec(sess.get(), "SHOW graph.sync_wait_timeout_ms")
                .rows[0][0]
                .GetText(),
            "5000");
  EXPECT_EQ(MustExec(sess.get(), "SHOW graph.max_hops").rows[0][0].GetText(),
            "32");
  EXPECT_EQ(
      MustExec(sess.get(), "SHOW graph.max_visited_nodes").rows[0][0].GetText(),
      "1000000");
}

// =============================================================================
// 2. ALTER TABLE Evolution, O(1) TRUNCATE & Transactional DROP INDEX
// =============================================================================

TEST(GraphIndexLifecycleIntegrationTest,
     AlterTableEvolutionTruncateAndTransactionalDrop) {
  ScopedTempDir tmp("rocksql_graph_alter_truncate_drop_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE e ("
           "  id INT PRIMARY KEY,"
           "  lead_pad INT DEFAULT 0,"
           "  src INT,"
           "  dst INT,"
           "  w FLOAT8,"
           "  lbl TEXT)");
  MustExec(sess.get(),
           "INSERT INTO e VALUES "
           "(1, 9, 10, 20, 1.5, 'a'), "
           "(2, 9, 20, 30, 2.5, 'b')");
  MustExec(sess.get(),
           "CREATE INDEX idx_e_g ON e USING graph (src, dst) "
           "WITH (directed = true, weight_col = 'w', label_col = 'lbl')");

  auto get_meta = [&]() {
    auto t = db->catalog()->GetTable("public", "e").value();
    const IndexCatalogEntry* m = FindGraphIndexMeta(*t, "idx_e_g");
    return std::make_pair(
        t, m ? std::optional<IndexCatalogEntry>(*m) : std::nullopt);
  };
  const uint64_t orig_aid = get_meta().second->sidecar_artifact_id;

  // 2a. O(1) `RENAME COLUMN` on weight_col & label_col preserves artifact_id.
  MustExec(sess.get(), "ALTER TABLE e RENAME COLUMN w TO weight_val");
  MustExec(sess.get(), "ALTER TABLE e RENAME COLUMN lbl TO edge_label");
  EXPECT_EQ(get_meta().second->sidecar_artifact_id, orig_aid);

  QueryResult def_qr =
      MustExec(sess.get(),
               "SELECT pg_get_indexdef(oid) FROM pg_catalog.pg_class "
               "WHERE relname = 'idx_e_g'");
  EXPECT_NE(def_qr.rows[0][0].GetText().find(
                "weight_col='weight_val', label_col='edge_label'"),
            std::string::npos);

  // 2b. `DROP COLUMN` RESTRICT rejects src, dst, weight_val, and edge_label.
  for (const char* col : {"src", "dst", "weight_val", "edge_label"}) {
    auto r = sess->Execute(std::string("ALTER TABLE e DROP COLUMN ") + col);
    ASSERT_FALSE(r.ok()) << col;
    EXPECT_EQ(r.status().sql_state(), SqlState::DEPENDENT_OBJECTS_STILL_EXIST)
        << col;
  }

  // 2c. O(1) `DROP COLUMN lead_pad` shifts src/dst/weight/label slot indices
  //     without rotating `artifact_id`!
  MustExec(sess.get(), "ALTER TABLE e DROP COLUMN lead_pad");
  EXPECT_EQ(get_meta().second->sidecar_artifact_id, orig_aid);

  MustExec(sess.get(), "INSERT INTO e VALUES (3, 30, 40, 3.75, 'c')");
  ASSERT_TRUE(db->graph_index_manager()->SyncAllNow().ok());
  {
    auto meta = get_meta().second;
    ASSERT_TRUE(meta.has_value());
    auto gidx = db->graph_index_manager()->GetIndex(meta->index_id);
    ASSERT_NE(gidx, nullptr);
    auto view = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
    ASSERT_TRUE(view.has_value());
    EXPECT_EQ(CollectEdgesFromView(*view),
              CollectEdgesFromSql(sess.get(), "e", "src", "dst", "weight_val",
                                  "edge_label"));
  }

  // 2d. `ALTER COLUMN TYPE`: incompatible rejected (`0A000`), compatible
  //     widening (`INT4 -> BIGINT`) succeeds and rotates artifact cleanly.
  {
    auto bad = sess->Execute("ALTER TABLE e ALTER COLUMN src TYPE TEXT");
    ASSERT_FALSE(bad.ok());
    EXPECT_EQ(bad.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }
  MustExec(sess.get(), "ALTER TABLE e ALTER COLUMN src TYPE BIGINT");
  const uint64_t post_alter_aid = get_meta().second->sidecar_artifact_id;
  EXPECT_NE(post_alter_aid, orig_aid);
  ASSERT_TRUE(db->graph_index_manager()->SyncAllNow().ok());
  {
    auto meta = get_meta().second;
    auto gidx = db->graph_index_manager()->GetIndex(meta->index_id);
    ASSERT_NE(gidx, nullptr);
    auto view = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
    ASSERT_TRUE(view.has_value());
    EXPECT_EQ(CollectEdgesFromView(*view),
              CollectEdgesFromSql(sess.get(), "e", "src", "dst", "weight_val",
                                  "edge_label"));
  }

  // 2e. O(1) `TRUNCATE TABLE` rotates artifact and resets graph to empty.
  MustExec(sess.get(), "TRUNCATE TABLE e");
  const uint64_t post_trunc_aid = get_meta().second->sidecar_artifact_id;
  EXPECT_NE(post_trunc_aid, post_alter_aid);
  MustExec(sess.get(), "INSERT INTO e VALUES (10, 100, 200, 4.25, 'fresh')");
  ASSERT_TRUE(db->graph_index_manager()->SyncAllNow().ok());
  {
    auto meta = get_meta().second;
    auto gidx = db->graph_index_manager()->GetIndex(meta->index_id);
    ASSERT_NE(gidx, nullptr);
    auto view = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
    ASSERT_TRUE(view.has_value());
    EXPECT_EQ(CollectEdgesFromView(*view),
              CollectEdgesFromSql(sess.get(), "e", "src", "dst", "weight_val",
                                  "edge_label"));
  }
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(
      fs::exists(db->graph_index_manager()->ArtifactDirPath(post_alter_aid)));

  // 2f. Transactional `DROP INDEX`: `ROLLBACK` preserves live index, `COMMIT`
  //     detaches & `VACUUM` reclaims directory.
  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "DROP INDEX idx_e_g");
  MustExec(sess.get(), "ROLLBACK");
  ASSERT_TRUE(get_meta().second.has_value());
  EXPECT_EQ(db->graph_index_manager()->ActiveCount(), 1u);

  const fs::path active_dir =
      db->graph_index_manager()->ArtifactDirPath(post_trunc_aid);
  EXPECT_TRUE(fs::exists(active_dir));

  MustExec(sess.get(), "BEGIN");
  MustExec(sess.get(), "DROP INDEX idx_e_g");
  MustExec(sess.get(), "COMMIT");
  EXPECT_FALSE(get_meta().second.has_value());
  EXPECT_EQ(db->graph_index_manager()->ActiveCount(), 0u);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(active_dir));

  // 2g. `DROP COLUMN weight_val CASCADE` drops dependent graph index &
  //     reclaims its artifact directory on `VACUUM`.
  MustExec(sess.get(),
           "CREATE INDEX idx_e_g ON e USING graph (src, dst) "
           "WITH (weight_col = 'weight_val')");
  const uint64_t cascade_aid = get_meta().second->sidecar_artifact_id;
  const fs::path cascade_dir =
      db->graph_index_manager()->ArtifactDirPath(cascade_aid);
  EXPECT_TRUE(fs::exists(cascade_dir));

  MustExec(sess.get(), "ALTER TABLE e DROP COLUMN weight_val CASCADE");
  EXPECT_FALSE(get_meta().second.has_value());
  EXPECT_EQ(db->graph_index_manager()->ActiveCount(), 0u);
  ASSERT_TRUE(db->RunVacuum().ok());
  EXPECT_FALSE(fs::exists(cascade_dir));
  EXPECT_EQ(db->memory_pool()->GraphIndexBytes(), 0u);
}

// =============================================================================
// 3. MVCC Compaction & Ephemeral Historical Snapshot Fallback
// =============================================================================

TEST(GraphIndexLifecycleIntegrationTest,
     MvccCompactionEphemeralFallbackAndZeroLeaks) {
  ScopedTempDir tmp("rocksql_graph_mvcc_ephemeral_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();
  auto s_rr = db->CreateSession();

  MustExec(sess.get(),
           "CREATE TABLE g (id INT PRIMARY KEY, src INT, dst INT, w FLOAT8, "
           "lbl TEXT)");
  MustExec(sess.get(),
           "INSERT INTO g VALUES (1, 1, 2, 1.0, 'v1'), (2, 2, 3, 2.0, 'v1')");
  MustExec(sess.get(),
           "CREATE INDEX idx_g ON g USING graph (src, dst) "
           "WITH (weight_col = 'w', label_col = 'lbl')");
  ASSERT_TRUE(db->graph_index_manager()->SyncAllNow().ok());

  // Open an older REPEATABLE READ snapshot at `T1`.
  MustExec(s_rr.get(), "BEGIN ISOLATION LEVEL REPEATABLE READ");
  const EdgeMultiset t1_sql = CollectEdgesFromSql(s_rr.get(), "g");
  const uint64_t t1 = db->txn_manager()->CurrentTimestamp();

  // Mutate rows at `T2` and compact while `s_rr` is still open.
  MustExec(sess.get(), "DELETE FROM g WHERE id = 1");
  MustExec(sess.get(), "INSERT INTO g VALUES (3, 3, 4, 5.0, 'v2')");
  ASSERT_TRUE(db->graph_index_manager()->SyncAllNow().ok());
  const uint64_t t2 = db->txn_manager()->CurrentTimestamp();

  auto tbl = db->catalog()->GetTable("public", "g").value();
  const IndexCatalogEntry* idx_meta = FindGraphIndexMeta(*tbl, "idx_g");
  ASSERT_NE(idx_meta, nullptr);

  // Compact with `safe_gc_ts = t1 - 1` (preserving `T1`'s history): `PinReadView(t1)`
  // still sees `T1` accurately!
  ASSERT_TRUE(db->graph_index_manager()
                  ->CompactIndex(idx_meta->index_id, t1 > 0 ? t1 - 1 : 0,
                                 /*force=*/true)
                  .ok());
  auto gidx = db->graph_index_manager()->GetIndex(idx_meta->index_id);
  ASSERT_NE(gidx, nullptr);
  {
    auto v1 = gidx->PinReadView(t1);
    ASSERT_TRUE(v1.has_value());
    EXPECT_EQ(CollectEdgesFromView(*v1), t1_sql);

    auto v2 = gidx->PinReadView(t2);
    ASSERT_TRUE(v2.has_value());
    EXPECT_EQ(CollectEdgesFromView(*v2), CollectEdgesFromSql(sess.get(), "g"));
  }

  // Now force compaction at `safe_gc_ts = t2` (purging `id = 1` tombstone):
  // `min_visible_snapshot_ts` advances to `t2`, so `PinReadView(t1)` returns
  // `std::nullopt` and `BuildEphemeralSegmentAtSnapshot` reconstructs `T1`
  // bit-exactly while accounting & releasing query `OperatorMemoryPool` bytes.
  ASSERT_TRUE(db->graph_index_manager()
                  ->CompactIndex(idx_meta->index_id, t2, /*force=*/true)
                  .ok());
  EXPECT_FALSE(gidx->PinReadView(t1).has_value());

  OperatorMemoryPool op_pool(db->memory_pool(), /*work_mem_bytes=*/0,
                             /*is_spillable=*/false);
  {
    auto eph = db->graph_index_manager()->BuildEphemeralSegmentAtSnapshot(
        *tbl, *idx_meta, t1, &op_pool);
    ASSERT_TRUE(eph.ok()) << eph.status().message();
    EXPECT_GT(op_pool.UsedBytes(), 0u);
    GraphReadView eph_view(eph.value(), nullptr, nullptr, nullptr, t1);
    EXPECT_EQ(CollectEdgesFromView(eph_view), t1_sql);
  }
  EXPECT_EQ(op_pool.UsedBytes(), 0u);

  MustExec(s_rr.get(), "COMMIT");
}

// =============================================================================
// 4. Memory Sub-Cap LRU Eviction, Single-Flight Reload & Concurrent Drop
// =============================================================================

TEST(GraphIndexLifecycleIntegrationTest,
     MemorySubCapLruEvictionSingleFlightReloadAndConcurrentDrop) {
  ScopedTempDir tmp("rocksql_graph_lru_reload_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  // Enough for 1 small graph index (~18 KiB), too tight for 2 simultaneously.
  cfg.graph_index_memory_budget_bytes = 32ULL * 1024ULL;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  auto seed_graph = [&](const std::string& tname, const std::string& iname) {
    MustExec(sess.get(),
             "CREATE TABLE " + tname +
                 " (id INT PRIMARY KEY, src INT, dst INT, w FLOAT8, lbl TEXT)");
    std::string sql = "INSERT INTO " + tname + " VALUES ";
    for (int i = 1; i <= 160; ++i) {
      if (i > 1) {
        sql += ", ";
      }
      sql += "(" + std::to_string(i) + ", " + std::to_string(i) + ", " +
             std::to_string((i % 80) + 1) + ", 1.5, 'e')";
    }
    MustExec(sess.get(), sql);
    MustExec(sess.get(), "CREATE INDEX " + iname + " ON " + tname +
                             " USING graph (src, dst) "
                             "WITH (weight_col = 'w', label_col = 'lbl')");
  };

  seed_graph("g1_tbl", "idx_g1");
  auto tbl1 = db->catalog()->GetTable("public", "g1_tbl").value();
  const IndexCatalogEntry* meta1 = FindGraphIndexMeta(*tbl1, "idx_g1");
  ASSERT_NE(meta1, nullptr);
  auto idx1 = db->graph_index_manager()->GetIndex(meta1->index_id);
  ASSERT_NE(idx1, nullptr);
  EXPECT_EQ(idx1->state(), SidecarResidencyState::READY);
  const uint64_t idx1_bytes = idx1->tracked_bytes();
  ASSERT_GT(idx1_bytes, 0u);
  // Tighten budget dynamically so 1 index fits cleanly (`idx1_bytes * 1.4`) but
  // 2 identical indexes MUST trigger LRU eviction of `idx_g1`.
  db->memory_pool()->SetGraphIndexMemoryBudget(idx1_bytes + idx1_bytes / 2u);

  seed_graph("g2_tbl", "idx_g2");
  auto tbl2 = db->catalog()->GetTable("public", "g2_tbl").value();
  const IndexCatalogEntry* meta2 = FindGraphIndexMeta(*tbl2, "idx_g2");
  ASSERT_NE(meta2, nullptr);
  auto idx2 = db->graph_index_manager()->GetIndex(meta2->index_id);
  ASSERT_NE(idx2, nullptr);

  EXPECT_EQ(idx2->state(), SidecarResidencyState::READY);
  EXPECT_EQ(idx1->state(), SidecarResidencyState::EVICTED);
  EXPECT_GE(idx1->evict_count(), 1u);
  EXPECT_EQ(idx1->tracked_bytes(), 0u);
  EXPECT_LE(db->memory_pool()->GraphIndexBytes(),
            db->memory_pool()->GraphIndexLimitBytes());

  // Concurrent single-flight cold reload of `idx_g1` from 4 threads.
  const uint64_t target_ts = db->txn_manager()->CurrentTimestamp();
  std::atomic<int> successes{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&]() {
      auto res = db->graph_index_manager()->WaitForVisibleTs(
          meta1->index_id, meta1->sidecar_artifact_id, target_ts, 5000);
      if (res.ok() && res.value()) {
        ++successes;
      }
    });
  }
  for (auto& th : readers) {
    th.join();
  }
  EXPECT_EQ(successes.load(), 4);
  EXPECT_EQ(idx1->state(), SidecarResidencyState::READY);
  EXPECT_EQ(idx1->reload_count(), 1u);
  EXPECT_EQ(idx2->state(), SidecarResidencyState::EVICTED);

  auto view1 = idx1->PinReadView(target_ts);
  ASSERT_TRUE(view1.has_value());
  EXPECT_EQ(CollectEdgesFromView(*view1),
            CollectEdgesFromSql(sess.get(), "g1_tbl"));

  // Drop both indexes and confirm zero leaked `GRAPH_INDEX` bytes.
  MustExec(sess.get(), "DROP INDEX idx_g1");
  MustExec(sess.get(), "DROP INDEX idx_g2");
  EXPECT_EQ(db->memory_pool()->GraphIndexBytes(), 0u);
}

// =============================================================================
// 5. Corrupt `manifest.bin` & Corrupt `seg_<gen>.graph` Recovery on Reopen
// =============================================================================

TEST(GraphIndexLifecycleIntegrationTest,
     CorruptManifestAndSegmentRecoverCleanlyOnReopen) {
  ScopedTempDir tmp("rocksql_graph_corrupt_recover_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;

  EdgeMultiset expected_edges;
  uint64_t aid = 0;
  uint64_t gen = 0;
  fs::path artifact_dir;

  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();
    MustExec(sess.get(),
             "CREATE TABLE c_edges (id INT PRIMARY KEY, src INT, dst INT, "
             "w FLOAT8, lbl TEXT)");
    MustExec(sess.get(),
             "INSERT INTO c_edges VALUES "
             "(1, 1, 2, 1.5, 'x'), (2, 2, 3, 2.5, 'y'), (3, 3, 1, 3.5, 'z')");
    MustExec(sess.get(),
             "CREATE INDEX idx_c_g ON c_edges USING graph (src, dst) "
             "WITH (weight_col = 'w', label_col = 'lbl')");
    ASSERT_TRUE(db->RunVacuum().ok());
    expected_edges = CollectEdgesFromSql(sess.get(), "c_edges");

    auto tbl = db->catalog()->GetTable("public", "c_edges").value();
    const IndexCatalogEntry* meta = FindGraphIndexMeta(*tbl, "idx_c_g");
    ASSERT_NE(meta, nullptr);
    aid = meta->sidecar_artifact_id;
    auto gidx = db->graph_index_manager()->GetIndex(meta->index_id);
    ASSERT_NE(gidx, nullptr);
    gen = gidx->active_gen();
    artifact_dir = db->graph_index_manager()->ArtifactDirPath(aid);
  }

  // Case A: Corrupt `manifest.bin` on disk -> clean rebuild on reopen.
  {
    std::ofstream ofs(graph_format::ManifestFilePath(artifact_dir),
                      std::ios::binary | std::ios::trunc);
    ofs << "corrupt_manifest_garbage";
    ofs.flush();
  }
  {
    auto db = Database::Open(cfg).value();
    auto tbl = db->catalog()->GetTable("public", "c_edges").value();
    const IndexCatalogEntry* meta = FindGraphIndexMeta(*tbl, "idx_c_g");
    ASSERT_NE(meta, nullptr);
    auto gidx = db->graph_index_manager()->GetIndex(meta->index_id);
    ASSERT_NE(gidx, nullptr);
    EXPECT_EQ(gidx->state(), SidecarResidencyState::READY);
    gen = gidx->active_gen();

    auto view = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
    ASSERT_TRUE(view.has_value());
    EXPECT_EQ(CollectEdgesFromView(*view), expected_edges);
  }

  // Case B: Corrupt `seg_<gen>.graph` payload bytes -> checksum mismatch
  // triggers clean live-snapshot rebuild on reopen.
  {
    auto man = graph_format::LoadManifest(artifact_dir);
    ASSERT_TRUE(man.ok()) << man.status().message();
    gen = man.value().active_gen;
    const fs::path seg_path = graph_format::SegmentFilePath(artifact_dir, gen);
    ASSERT_TRUE(fs::exists(seg_path));
    std::fstream fs_io(seg_path,
                       std::ios::in | std::ios::out | std::ios::binary);
    fs_io.seekp(40);
    const char flipped = static_cast<char>(0xFF);
    fs_io.write(&flipped, 1);
    fs_io.flush();
  }
  {
    auto db = Database::Open(cfg).value();
    auto tbl = db->catalog()->GetTable("public", "c_edges").value();
    const IndexCatalogEntry* meta = FindGraphIndexMeta(*tbl, "idx_c_g");
    ASSERT_NE(meta, nullptr);
    auto gidx = db->graph_index_manager()->GetIndex(meta->index_id);
    ASSERT_NE(gidx, nullptr);
    EXPECT_EQ(gidx->state(), SidecarResidencyState::READY);
    EXPECT_GT(gidx->active_gen(), gen);

    auto view = gidx->PinReadView(db->txn_manager()->CurrentTimestamp());
    ASSERT_TRUE(view.has_value());
    EXPECT_EQ(CollectEdgesFromView(*view), expected_edges);
  }
}

}  // namespace
}  // namespace rocksql
