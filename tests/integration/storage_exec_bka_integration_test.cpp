// =============================================================================
// tests/integration/storage_exec_bka_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end embedded SQL integration tests for MVCC MultiGet, BKA-INLJ, and late materialization:
//   1. Batched `PhysicalIndexScan` (PK `IN (...)` ASC/DESC, non-covering
//      secondary index range `ASC`/`DESC` with `ORDER BY` sort elimination),
//      `PhysicalMultiIndexScan` (`BITMAP_OR` / `BITMAP_AND`), and chunk-level
//      `BKA-INLJ` (`INNER`/`LEFT`/`SEMI`/`ANTI` + `AdaptiveInljProbeOp`) with
//      duplicate/NULL outer keys, RYOW writes/deletes, `SERIALIZABLE` SSI
//      `40001` conflict detection, and zero `RootMemoryPool` leaks.
//   2. `PhysicalSeqScan` two-stage late materialization on wide `TEXT`/`JSONB`/
//      `BYTEA` tables (both EXPLAIN-preserving fused `WHERE` and HashJoin RF,
//      sequential & parallel `max_parallel_workers_per_gather = 4`, `ORDER BY`
//      `preserve_order` guard, streaming portal `ExecutePortal` + early
//      `ClosePortal`, zero-column `WHERE 1 = 0`, and exact `EXPLAIN ANALYZE`
//      `actual rows`, `workers=`, and `rf_filtered=` parity).
//   3. PK-prefix Min/Max Runtime Filter range narrowing across flushed
//      multi-SST tables (composite `(pk0, pk1)`, `TEXT`, and `INTERVAL` PKs,
//      sequential + parallel) verifying exact parity with
//      `enable_runtime_filter = off` and disjoint empty-range short-circuit.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <rocksdb/options.h>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/rocks_engine_test_access.hpp"

namespace rocksql {
namespace {

class ScopedDbDir {
 public:
  explicit ScopedDbDir(std::string_view name) {
    path_ = std::filesystem::temp_directory_path() / std::string(name);
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ~ScopedDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string str() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

std::unique_ptr<Database> OpenDb(const std::string& dir,
                                 uint32_t max_parallel_workers = 4) {
  DbConfig cfg;
  cfg.data_dir = dir;
  cfg.max_parallel_workers_per_gather = max_parallel_workers;
  auto res = Database::Open(cfg);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainAnalyzeText(Session& sess, std::string_view sql) {
  std::string cmd = "EXPLAIN ANALYZE ";
  cmd += sql;
  QueryResult qr = ExecQuery(sess, cmd);
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty()) {
      out += row[0].ToPgText();
      out += '\n';
    }
  }
  return out;
}

std::vector<std::vector<std::string>> RowsToText(
    const std::vector<std::vector<Value>>& rows, bool sort_rows) {
  std::vector<std::vector<std::string>> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    std::vector<std::string> line;
    line.reserve(r.size());
    for (const auto& v : r) {
      line.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    out.push_back(std::move(line));
  }
  if (sort_rows) {
    std::sort(out.begin(), out.end());
  }
  return out;
}

// =============================================================================
// 1. Batched IndexScan, MultiIndexScan & BKA-INLJ Parity, RYOW, SSI & Leaks
// =============================================================================

TEST(StorageExecBkaIntegrationTest,
     BatchedIndexMultiIndexAndBkaInljParityRyowSsiAndZeroLeaks) {
  ScopedDbDir dir("rocksql_p5_1b_int_index_bka");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE inner_t ("
         "  id INT PRIMARY KEY,"
         "  code INT UNIQUE,"
         "  grp INT NOT NULL,"
         "  tag INT NOT NULL,"
         "  body TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_inner_grp ON inner_t (grp)");
  ExecOk(sess, "CREATE INDEX idx_inner_tag ON inner_t (tag)");
  ExecOk(sess,
         "INSERT INTO inner_t "
         "SELECT g, g * 10, g % 20, g % 17, 'body_' || g::TEXT "
         "FROM generate_series(1, 2000) AS g");

  // Small driving table with duplicate keys, NULL keys, and unmatched keys.
  ExecOk(sess,
         "CREATE TABLE outer_t ("
         "  oid INT PRIMARY KEY,"
         "  fk_id INT,"
         "  fk_code INT,"
         "  min_grp INT NOT NULL"
         ")");
  ExecOk(sess,
         "INSERT INTO outer_t VALUES "
         "(1, 10, 100, 0), (2, NULL, NULL, 0), (3, 10, 100, 15), "
         "(4, 9999, 99990, 0), (5, 25, 250, 0), (6, 42, 420, 0), "
         "(7, 42, 420, 5), (8, 500, 5000, 0), (9, 1500, 15000, 0), "
         "(10, 1999, 19990, 0)");

  ExecOk(sess, "ANALYZE inner_t");
  ExecOk(sess, "ANALYZE outer_t");

  // 1a. PK `IN (...)` multi-point lookup (`ASC` & `DESC`) with sort elimination.
  {
    const std::string asc_sql =
        "SELECT id, body FROM inner_t WHERE id IN (1500, 10, 42, 10, 9999, 25) "
        "ORDER BY id ASC";
    const std::string desc_sql =
        "SELECT id, body FROM inner_t WHERE id IN (1500, 10, 42, 10, 9999, 25) "
        "ORDER BY id DESC";

    QueryResult asc = ExecQuery(sess, asc_sql);
    QueryResult desc = ExecQuery(sess, desc_sql);
    ASSERT_EQ(asc.rows.size(), 4u);
    ASSERT_EQ(desc.rows.size(), 4u);
    EXPECT_EQ(asc.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(asc.rows[1][0].GetInt4(), 25);
    EXPECT_EQ(asc.rows[2][0].GetInt4(), 42);
    EXPECT_EQ(asc.rows[3][0].GetInt4(), 1500);
    EXPECT_EQ(desc.rows[0][0].GetInt4(), 1500);
    EXPECT_EQ(desc.rows[3][0].GetInt4(), 10);
  }

  // 1b. Non-covering secondary index range scan (`ASC` & `DESC` sort elim).
  {
    const std::string asc_sql =
        "SELECT id, grp, body FROM inner_t WHERE grp >= 2 AND grp <= 4 "
        "ORDER BY grp ASC, id ASC";
    const std::string desc_sql =
        "SELECT id, grp, body FROM inner_t WHERE grp >= 2 AND grp <= 4 "
        "ORDER BY grp DESC, id DESC";

    QueryResult asc_idx = ExecQuery(sess, asc_sql);
    QueryResult desc_idx = ExecQuery(sess, desc_sql);

    ExecOk(sess, "SET enable_indexscan = off");
    QueryResult asc_seq = ExecQuery(sess, asc_sql);
    QueryResult desc_seq = ExecQuery(sess, desc_sql);
    ExecOk(sess, "RESET enable_indexscan");

    EXPECT_EQ(RowsToText(asc_idx.rows, false), RowsToText(asc_seq.rows, false));
    EXPECT_EQ(RowsToText(desc_idx.rows, false),
              RowsToText(desc_seq.rows, false));
  }

  // 1c. `PhysicalMultiIndexScan` (`BITMAP_OR` and `BITMAP_AND`) parity.
  {
    const std::string or_sql =
        "SELECT id, body FROM inner_t WHERE grp = 3 OR tag = 5 ORDER BY id";
    const std::string and_sql =
        "SELECT id, body FROM inner_t WHERE grp = 3 AND tag = 5 ORDER BY id";

    QueryResult or_multi = ExecQuery(sess, or_sql);
    QueryResult and_multi = ExecQuery(sess, and_sql);

    ExecOk(sess, "SET enable_multi_index_scan = off");
    QueryResult or_base = ExecQuery(sess, or_sql);
    QueryResult and_base = ExecQuery(sess, and_sql);
    ExecOk(sess, "RESET enable_multi_index_scan");

    EXPECT_EQ(RowsToText(or_multi.rows, false),
              RowsToText(or_base.rows, false));
    EXPECT_EQ(RowsToText(and_multi.rows, false),
              RowsToText(and_base.rows, false));
  }

  // 1d. BKA-INLJ across `INNER`, `LEFT`, `SEMI`, `ANTI` (PK & unique secondary
  //     index + residual predicates) verified bit-for-bit against HashJoin.
  const std::vector<std::string> bka_queries = {
      "SELECT o.oid, i.id, i.body FROM outer_t o INNER JOIN inner_t i "
      "ON o.fk_id = i.id AND o.min_grp <= i.grp",
      "SELECT o.oid, i.id, i.body FROM outer_t o LEFT JOIN inner_t i "
      "ON o.fk_code = i.code",
      "SELECT o.oid FROM outer_t o WHERE EXISTS ("
      "  SELECT 1 FROM inner_t i WHERE i.id = o.fk_id AND i.grp < 12)",
      "SELECT o.oid FROM outer_t o WHERE NOT EXISTS ("
      "  SELECT 1 FROM inner_t i WHERE i.code = o.fk_code)",
  };

  for (const std::string& q : bka_queries) {
    ExecOk(sess, "SET enable_hashjoin = off");
    ExecOk(sess, "SET enable_mergejoin = off");
    ExecOk(sess, "SET enable_inlj = on");
    std::string plan = ExplainAnalyzeText(sess, q);
    EXPECT_NE(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;
    QueryResult bka_res = ExecQuery(sess, q);

    ExecOk(sess, "RESET enable_hashjoin");
    ExecOk(sess, "RESET enable_mergejoin");
    ExecOk(sess, "SET enable_inlj = off");
    QueryResult ref_res = ExecQuery(sess, q);
    ExecOk(sess, "RESET enable_inlj");

    EXPECT_EQ(RowsToText(bka_res.rows, true), RowsToText(ref_res.rows, true))
        << "BKA-INLJ parity mismatch for query: " << q;
  }

  // 1e. RYOW visibility through BKA-INLJ (uncommitted UPDATE + DELETE visible
  //     inside same transaction, invisible after ROLLBACK).
  {
    ExecOk(sess, "SET enable_hashjoin = off");
    ExecOk(sess, "SET enable_mergejoin = off");
    ExecOk(sess, "BEGIN");
    ExecOk(sess, "UPDATE inner_t SET body = 'ryow_42' WHERE id = 42");
    ExecOk(sess, "DELETE FROM inner_t WHERE id = 25");

    QueryResult ryow_res =
        ExecQuery(sess,
                  "SELECT o.oid, i.body FROM outer_t o LEFT JOIN inner_t i "
                  "ON o.fk_id = i.id WHERE o.oid IN (5, 6, 7) ORDER BY o.oid");
    ASSERT_EQ(ryow_res.rows.size(), 3u);
    EXPECT_TRUE(ryow_res.rows[0][1].IsNull());            // oid=5 -> id=25 del
    EXPECT_EQ(ryow_res.rows[1][1].GetText(), "ryow_42");  // oid=6 -> id=42 upd
    EXPECT_EQ(ryow_res.rows[2][1].GetText(), "ryow_42");  // oid=7 -> dup key

    ExecOk(sess, "ROLLBACK");
    ExecOk(sess, "RESET enable_hashjoin");
    ExecOk(sess, "RESET enable_mergejoin");
  }

  // 1f. `SERIALIZABLE` SSI write-skew detection through batched `MultiGet`
  //     point lookups (`40001`).
  {
    Session s1(db.get());
    Session s2(db.get());
    ExecOk(s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
    ExecOk(s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");

    QueryResult r1 =
        ExecQuery(s1, "SELECT id, body FROM inner_t WHERE id IN (10, 20)");
    QueryResult r2 =
        ExecQuery(s2, "SELECT id, body FROM inner_t WHERE id IN (30, 40)");
    ASSERT_EQ(r1.rows.size(), 2u);
    ASSERT_EQ(r2.rows.size(), 2u);

    ExecOk(s1, "UPDATE inner_t SET body = 'ssi_s1' WHERE id = 30");
    ExecOk(s2, "UPDATE inner_t SET body = 'ssi_s2' WHERE id = 10");

    ExecOk(s1, "COMMIT");
    auto s2_commit = s2.Execute("COMMIT");
    EXPECT_FALSE(s2_commit.ok());
    EXPECT_EQ(s2_commit.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 2. Wide-Table Two-Stage Late Materialization, Parallel, Portal & EXPLAIN
// =============================================================================

TEST(StorageExecBkaIntegrationTest,
     WideTableTwoStageLateMaterializationSequentialParallelPortalAndExplain) {
  ScopedDbDir dir("rocksql_p5_1b_int_late_mat");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE wide_docs ("
         "  id INT PRIMARY KEY,"
         "  bucket INT NOT NULL,"
         "  big_text TEXT NOT NULL,"
         "  meta JSONB NOT NULL,"
         "  raw_blob BYTEA NOT NULL"
         ")");
  ExecOk(
      sess,
      "INSERT INTO wide_docs "
      "SELECT g, g % 50, "
      "  'doc_' || g::TEXT || '_' || repeat('x', 120), "
      "  ('{\"id\":' || g::TEXT || ',\"b\":' || (g % 50)::TEXT || '}')::JSONB, "
      "  ('blob_' || g::TEXT)::BYTEA "
      "FROM generate_series(1, 4500) AS g");

  ExecOk(sess, "CREATE TABLE small_buckets (b INT PRIMARY KEY, label TEXT)");
  ExecOk(sess,
         "INSERT INTO small_buckets VALUES "
         "(7, 'seven'), (19, 'nineteen'), (42, 'forty_two')");

  ExecOk(sess, "ANALYZE wide_docs");
  ExecOk(sess, "ANALYZE small_buckets");

  // 2a. EXPLAIN-preserving fused `WHERE` late materialization: sequential &
  //     parallel DOP=4 verify exact parity AND `EXPLAIN ANALYZE` still displays
  //     BOTH `Filter` (actual rows=60) and `Seq Scan` (actual rows=3000) +
  //     `workers=` on parallel execution.
  const std::string filter_sql =
      "SELECT id, bucket, big_text, meta, raw_blob "
      "FROM wide_docs WHERE bucket = 19";

  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  std::string seq_explain = ExplainAnalyzeText(sess, filter_sql);
  EXPECT_NE(seq_explain.find("Filter"), std::string::npos) << seq_explain;
  EXPECT_NE(seq_explain.find("SeqScan"), std::string::npos) << seq_explain;
  EXPECT_NE(seq_explain.find("actual rows=4500"), std::string::npos)
      << seq_explain;
  EXPECT_NE(seq_explain.find("actual rows=90"), std::string::npos)
      << seq_explain;
  QueryResult seq_filter_res = ExecQuery(sess, filter_sql);
  ASSERT_EQ(seq_filter_res.rows.size(), 90u);

  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  std::string par_explain = ExplainAnalyzeText(sess, filter_sql);
  EXPECT_NE(par_explain.find("Filter"), std::string::npos) << par_explain;
  EXPECT_NE(par_explain.find("SeqScan"), std::string::npos) << par_explain;
  EXPECT_NE(par_explain.find("workers="), std::string::npos) << par_explain;
  EXPECT_NE(par_explain.find("actual rows=4500"), std::string::npos)
      << par_explain;
  EXPECT_NE(par_explain.find("actual rows=90"), std::string::npos)
      << par_explain;
  QueryResult par_filter_res = ExecQuery(sess, filter_sql);
  EXPECT_EQ(RowsToText(par_filter_res.rows, true),
            RowsToText(seq_filter_res.rows, true));

  // 2b. `ORDER BY id` sort-elimination sets `preserve_order = true` on
  //     `SeqScan`; even with fused `WHERE`, parallelization MUST stay disabled
  //     so output stays strictly sorted by `id`!
  {
    QueryResult ordered = ExecQuery(
        sess,
        "SELECT id, big_text FROM wide_docs WHERE bucket = 19 ORDER BY id");
    ASSERT_EQ(ordered.rows.size(), 90u);
    for (size_t i = 1; i < ordered.rows.size(); ++i) {
      EXPECT_LT(ordered.rows[i - 1][0].GetInt4(), ordered.rows[i][0].GetInt4());
    }
  }

  // 2c. Zero-column fused filter (`WHERE 1 = 0`, `early_targets.empty()`).
  {
    QueryResult empty =
        ExecQuery(sess, "SELECT id, big_text, meta FROM wide_docs WHERE 1 = 0");
    EXPECT_TRUE(empty.rows.empty());
  }

  // 2d. HashJoin Runtime Filter two-stage late materialization (sequential &
  //     parallel) + `rf_filtered=` telemetry & parity with RF off.
  {
    ExecOk(sess, "SET enable_inlj = off");
    ExecOk(sess, "SET enable_mergejoin = off");
    ExecOk(sess, "SET enable_nestloop = off");

    const std::string join_sql =
        "SELECT w.id, s.label, w.big_text, w.meta "
        "FROM wide_docs w INNER JOIN small_buckets s ON w.bucket = s.b";

    ExecOk(sess, "SET enable_runtime_filter = on");
    ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
    std::string rf_explain = ExplainAnalyzeText(sess, join_sql);
    EXPECT_NE(rf_explain.find("rf_filtered="), std::string::npos) << rf_explain;
    QueryResult par_rf_res = ExecQuery(sess, join_sql);

    ExecOk(sess, "SET enable_runtime_filter = off");
    ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
    QueryResult ref_res = ExecQuery(sess, join_sql);

    EXPECT_EQ(RowsToText(par_rf_res.rows, true),
              RowsToText(ref_res.rows, true));

    ExecOk(sess, "RESET enable_runtime_filter");
    ExecOk(sess, "RESET enable_inlj");
    ExecOk(sess, "RESET enable_mergejoin");
    ExecOk(sess, "RESET enable_nestloop");
  }

  // 2e. Streaming portal (`ExecutePortal` with `max_rows = 15`) + early close
  //     over fused `WHERE` late-materialized `SeqScan`.
  {
    ASSERT_TRUE(sess.Parse("p_wide", filter_sql, {}).ok());
    ASSERT_TRUE(sess.BindText("port_wide", "p_wide", {}).ok());

    auto page1 = sess.ExecutePortal("port_wide", /*max_rows=*/15);
    ASSERT_TRUE(page1.ok()) << page1.status().message();
    EXPECT_TRUE(page1.value().suspended);
    EXPECT_EQ(page1.value().rows.size(), 15u);

    auto page2 = sess.ExecutePortal("port_wide", /*max_rows=*/15);
    ASSERT_TRUE(page2.ok()) << page2.status().message();
    EXPECT_TRUE(page2.value().suspended);
    EXPECT_EQ(page2.value().rows.size(), 15u);

    // Early close before draining remaining 30 rows releases iterator &
    // `raw_batch_` cleanly with zero leaks.
    ASSERT_TRUE(sess.ClosePortal("port_wide").ok());
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 3. PK-Prefix Min/Max RF Range Narrowing Across Flushed Multi-SST Tables
// =============================================================================

TEST(StorageExecBkaIntegrationTest,
     PkPrefixRuntimeFilterRangeNarrowingAcrossFlushedSsts) {
  ScopedDbDir dir("rocksql_p5_1b_int_pk_rf_narrow");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // Composite PK `(pk0 INT, pk1 INT)`, `TEXT` PK, and `INTERVAL` PK tables.
  ExecOk(sess,
         "CREATE TABLE comp_fact ("
         "  pk0 INT NOT NULL,"
         "  pk1 INT NOT NULL,"
         "  payload TEXT NOT NULL,"
         "  PRIMARY KEY (pk0, pk1)"
         ")");
  ExecOk(sess, "CREATE TABLE comp_dim (k INT PRIMARY KEY, name TEXT NOT NULL)");

  // Flush 4 separate SSTs so parallel Mode A split-key clipping is exercised.
  for (int batch = 0; batch < 4; ++batch) {
    const int lo = batch * 200 + 1;
    const int hi = (batch + 1) * 200;
    ExecOk(sess,
           "INSERT INTO comp_fact "
           "SELECT g, s, 'f_' || g::TEXT || '_' || s::TEXT "
           "FROM generate_series(" +
               std::to_string(lo) + ", " + std::to_string(hi) +
               ") AS g, generate_series(1, 3) AS s");
    ASSERT_TRUE(RocksEngineTestAccess::Db(db->engine())
                    ->Flush(rocksdb::FlushOptions(),
                            RocksEngineTestAccess::CfData(db->engine()))
                    .ok());
  }

  ExecOk(sess,
         "INSERT INTO comp_dim "
         "SELECT g, 'd_' || g::TEXT FROM generate_series(350, 420) AS g");

  // `INTERVAL` PK table verifying INTERVAL Min/Max byte-order equivalence.
  ExecOk(sess,
         "CREATE TABLE iv_fact (dur INTERVAL PRIMARY KEY, info TEXT NOT NULL)");
  ExecOk(sess, "CREATE TABLE iv_dim (dur INTERVAL PRIMARY KEY)");
  ExecOk(sess,
         "INSERT INTO iv_fact VALUES "
         "('1 hour'::INTERVAL, 'a'), ('2 hours'::INTERVAL, 'b'), "
         "('1 day'::INTERVAL, 'c'), ('2 days'::INTERVAL, 'd'), "
         "('30 days'::INTERVAL, 'e'), ('2 months'::INTERVAL, 'f')");
  ExecOk(sess,
         "INSERT INTO iv_dim VALUES ('1 day'::INTERVAL), ('2 days'::INTERVAL)");

  ExecOk(sess, "ANALYZE comp_fact");
  ExecOk(sess, "ANALYZE comp_dim");
  ExecOk(sess, "ANALYZE iv_fact");
  ExecOk(sess, "ANALYZE iv_dim");

  ExecOk(sess, "SET enable_inlj = off");
  ExecOk(sess, "SET enable_mergejoin = off");
  ExecOk(sess, "SET enable_nestloop = off");

  // 3a. Composite PK `(pk0, pk1)` HashJoin RF narrowing (sequential & parallel)
  //     vs `enable_runtime_filter = off`: MUST include all 3 `pk1` suffixes for
  //     `pk0 = 420` (`71 * 3 = 213` rows)!
  const std::string comp_sql =
      "SELECT f.pk0, f.pk1, f.payload, d.name "
      "FROM comp_fact f INNER JOIN comp_dim d ON f.pk0 = d.k";

  ExecOk(sess, "SET enable_runtime_filter = off");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  QueryResult comp_ref = ExecQuery(sess, comp_sql);
  ASSERT_EQ(comp_ref.rows.size(), 213u);

  ExecOk(sess, "SET enable_runtime_filter = on");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  QueryResult comp_seq_rf = ExecQuery(sess, comp_sql);
  EXPECT_EQ(RowsToText(comp_seq_rf.rows, true),
            RowsToText(comp_ref.rows, true));

  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  QueryResult comp_par_rf = ExecQuery(sess, comp_sql);
  EXPECT_EQ(RowsToText(comp_par_rf.rows, true),
            RowsToText(comp_ref.rows, true));

  // 3b. `INTERVAL` PK-prefix RF narrowing exact parity.
  const std::string iv_sql =
      "SELECT f.dur, f.info FROM iv_fact f INNER JOIN iv_dim d "
      "ON f.dur = d.dur ORDER BY f.dur";
  ExecOk(sess, "SET enable_runtime_filter = on");
  QueryResult iv_rf = ExecQuery(sess, iv_sql);
  ExecOk(sess, "SET enable_runtime_filter = off");
  QueryResult iv_ref = ExecQuery(sess, iv_sql);
  ASSERT_EQ(iv_rf.rows.size(), 2u);
  EXPECT_EQ(RowsToText(iv_rf.rows, false), RowsToText(iv_ref.rows, false));

  // 3c. Disjoint multi-RF on leading PK (`comp_fact` joined to two disjoint
  //     build tables -> `min > max` empty short-circuit in both seq & par).
  ExecOk(sess, "CREATE TABLE comp_dim2 (k INT PRIMARY KEY)");
  ExecOk(sess, "INSERT INTO comp_dim2 VALUES (10), (20)");
  ExecOk(sess, "ANALYZE comp_dim2");

  const std::string disjoint_sql =
      "SELECT f.pk0, f.pk1 FROM comp_fact f "
      "INNER JOIN comp_dim d1 ON f.pk0 = d1.k "
      "INNER JOIN comp_dim2 d2 ON f.pk0 = d2.k";
  ExecOk(sess, "SET enable_runtime_filter = on");
  ExecOk(sess, "SET max_parallel_workers_per_gather = 1");
  EXPECT_TRUE(ExecQuery(sess, disjoint_sql).rows.empty());
  ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
  EXPECT_TRUE(ExecQuery(sess, disjoint_sql).rows.empty());

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
