// =============================================================================
// tests/integration/graph_sql_query_integration_test.cpp
// =============================================================================
//
// End-to-end integration test suite for RockSQL Native CSR/CSC Graph SQL
// queries and single-snapshot ACID GraphRAG:
//   1. Polymorphic INT64 / UUID / TEXT traversal across all 6 core SQL graph
//      built-ins (`graph_neighbors`, `graph_bfs`, `graph_shortest_path`,
//      `graph_dijkstra`, `graph_degree`, `graph_reachable`), edge cases
//      (directed/undirected, self-loops, parallel edges, NULL endpoints,
//      missing nodes, `src == dst`, label filtering, negative weights), and
//      `graph.max_hops` / `graph.max_visited_nodes` GUC enforcement.
//   2. MVCC, RYOW (`INSERT`/`UPDATE`/`DELETE`/`SET NULL`), `SAVEPOINT` /
//      `ROLLBACK TO SAVEPOINT`, `REPEATABLE READ` historical ephemeral fallback
//      across `VACUUM` compaction and O(1) `TRUNCATE TABLE`
//      (`fallback=ephemeral_mvcc` in `EXPLAIN (ANALYZE, BUFFERS)`), and tight
//      `graph_index_memory_budget_bytes` EVICTED `53200 OUT_OF_MEMORY` fail-fast.
//   3. `SERIALIZABLE` SSI write-skew conflict detection (`40001`) across graph
//      TVFs and scalar functions via `PrepareSidecarScanPrefix` SIRead locks.
//   4. Single-snapshot ACID GraphRAG combining HNSW vector KNN, `LATERAL
//      graph_bfs`, relational joins, and BM25 lexical scoring, plus
//      `projected_columns` path pruning, `LATERAL` RYOW visibility, and
//      `EXPLAIN (ANALYZE, BUFFERS)` telemetry counters.
//   5. Prepared statement `$1`/`$2` parameter inference and `PlanCacheManager`
//      invalidation across `ALTER TABLE` / `TRUNCATE` / `DROP INDEX`, `CREATE
//      VIEW` dependency tracking and post-drop `42704`, and `LEFT JOIN`
//      `is_strict == false` semantics when `label IS NULL`.
//   6. Concurrent `DROP INDEX` cleanly serialized by an active transaction's
//      `ACCESS_SHARE` MDL acquired during graph query execution.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "graph_index/graph_index.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class GraphSqlQueryIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = fs::temp_directory_path() /
              ("rocksql_graph_sql_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(db_dir_, ec);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    fs::remove_all(db_dir_, ec);
  }

  void OpenDb(const DbConfig* custom_cfg = nullptr) {
    db_.reset();
    DbConfig cfg;
    if (custom_cfg != nullptr) {
      cfg = *custom_cfg;
    }
    cfg.data_dir = db_dir_.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  void ExpectSqlState(Session& sess, std::string_view sql, SqlState expected) {
    auto res = sess.Execute(sql);
    ASSERT_FALSE(res.ok()) << "Expected SQL error but succeeded: " << sql;
    EXPECT_EQ(res.status().sql_state(), expected)
        << "SQL: " << sql << "\n  got: " << res.status().message();
  }

  std::string JoinExplain(const QueryResult& qr) {
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  PortalExecuteResult RunPreparedOk(
      Session& sess, const std::string& stmt_name,
      const std::vector<std::optional<std::string>>& params = {},
      uint32_t max_rows = 0, const std::string& portal_name = "") {
    Status bind_st = sess.BindText(portal_name, stmt_name, params);
    EXPECT_TRUE(bind_st.ok())
        << "BindText failed for " << stmt_name << ": " << bind_st.message();
    if (!bind_st.ok()) {
      return PortalExecuteResult{};
    }

    auto exec_res = sess.ExecutePortal(portal_name, max_rows);
    EXPECT_TRUE(exec_res.ok()) << "ExecutePortal failed for " << stmt_name
                               << ": " << exec_res.status().message();
    if (!exec_res.ok()) {
      return PortalExecuteResult{};
    }
    return std::move(exec_res).value();
  }

  fs::path db_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. Polymorphic INT64 / UUID / TEXT Traversal, Edge Cases & GUC Ceilings
// =============================================================================

TEST_F(GraphSqlQueryIntegrationTest,
       PolymorphicIntUuidTextTraversalAndEdgeCases) {
  auto sess = MakeSession();

  // --- Part A: Directed INT64 graph with weights, labels, parallel edges,
  //             self-loop, cycle, shortcut, and NULL endpoints ---
  ExecOk(*sess,
         "CREATE TABLE edges_i64 ("
         "  id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8, lbl TEXT)");
  ExecOk(*sess,
         "INSERT INTO edges_i64 VALUES "
         "  (1, 1, 2, 5.0, 'slow'),"
         "  (2, 1, 2, 1.5, 'fast'),"
         "  (3, 2, 2, 0.5, 'loop'),"
         "  (4, 2, 3, 2.0, 'fast'),"
         "  (5, 3, 4, 3.0, 'fast'),"
         "  (6, 1, 4, 10.0, 'direct'),"
         "  (7, 3, 1, 2.5, 'back'),"
         "  (8, NULL, 2, 1.0, 'null_src'),"
         "  (9, 2, NULL, 1.0, 'null_dst')");
  ExecOk(*sess,
         "CREATE INDEX idx_i64 ON edges_i64 USING graph (src, dst) "
         "WITH (weight_col = 'w', label_col = 'lbl')");

  // `graph_neighbors`: parallel edges preserved on 'out'; label filter works;
  // self-loop counted once on 'both'; missing and NULL endpoints yield 0 rows.
  {
    auto out_r = ExecOk(*sess,
                        "SELECT node_id, label, weight "
                        "FROM graph_neighbors('idx_i64', 1, 'out') "
                        "ORDER BY node_id, weight");
    ASSERT_EQ(out_r.rows.size(), 3u);
    EXPECT_EQ(out_r.rows[0][0].GetInt8(), 2);
    EXPECT_EQ(out_r.rows[0][1].GetText(), "fast");
    EXPECT_DOUBLE_EQ(out_r.rows[0][2].GetFloat8(), 1.5);
    EXPECT_EQ(out_r.rows[1][0].GetInt8(), 2);
    EXPECT_EQ(out_r.rows[1][1].GetText(), "slow");
    EXPECT_DOUBLE_EQ(out_r.rows[1][2].GetFloat8(), 5.0);
    EXPECT_EQ(out_r.rows[2][0].GetInt8(), 4);
    EXPECT_EQ(out_r.rows[2][1].GetText(), "direct");
    EXPECT_DOUBLE_EQ(out_r.rows[2][2].GetFloat8(), 10.0);

    auto lbl_r = ExecOk(*sess,
                        "SELECT node_id, weight "
                        "FROM graph_neighbors('idx_i64', 1, 'out', 'fast')");
    ASSERT_EQ(lbl_r.rows.size(), 1u);
    EXPECT_EQ(lbl_r.rows[0][0].GetInt8(), 2);
    EXPECT_DOUBLE_EQ(lbl_r.rows[0][1].GetFloat8(), 1.5);

    // Node 2 has: in=(1,fast), in=(1,slow), self=(2,loop), out=(3,fast).
    // Self-loop must appear ONCE under 'both' (total 4 edges, not 5).
    auto both_r = ExecOk(*sess,
                         "SELECT node_id, label "
                         "FROM graph_neighbors('idx_i64', 2, 'both') "
                         "ORDER BY node_id, label");
    ASSERT_EQ(both_r.rows.size(), 4u);
    EXPECT_EQ(both_r.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(both_r.rows[1][0].GetInt8(), 1);
    EXPECT_EQ(both_r.rows[2][0].GetInt8(), 2);
    EXPECT_EQ(both_r.rows[2][1].GetText(), "loop");
    EXPECT_EQ(both_r.rows[3][0].GetInt8(), 3);

    auto missing_r =
        ExecOk(*sess, "SELECT * FROM graph_neighbors('idx_i64', 999, 'out')");
    EXPECT_TRUE(missing_r.rows.empty());

    auto null_r =
        ExecOk(*sess, "SELECT * FROM graph_neighbors('idx_i64', NULL, 'out')");
    EXPECT_TRUE(null_r.rows.empty());
  }

  // `graph_bfs`: hop ordering, min-weight across parallel edges, exact `path`,
  // label filtering, and NULL start.
  {
    auto bfs_r = ExecOk(*sess,
                        "SELECT node_id, hop, parent_id, path, path_weight "
                        "FROM graph_bfs('idx_i64', 1, 3, 'out', 'fast') "
                        "ORDER BY hop, node_id");
    ASSERT_EQ(bfs_r.rows.size(), 4u);
    EXPECT_EQ(bfs_r.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(bfs_r.rows[0][1].GetInt4(), 0);
    EXPECT_TRUE(bfs_r.rows[0][2].IsNull());
    EXPECT_EQ(bfs_r.rows[0][3].GetArray().size(), 1u);
    EXPECT_DOUBLE_EQ(bfs_r.rows[0][4].GetFloat8(), 0.0);

    EXPECT_EQ(bfs_r.rows[1][0].GetInt8(), 2);
    EXPECT_EQ(bfs_r.rows[1][1].GetInt4(), 1);
    EXPECT_EQ(bfs_r.rows[1][2].GetInt8(), 1);
    EXPECT_DOUBLE_EQ(bfs_r.rows[1][4].GetFloat8(), 1.5);

    EXPECT_EQ(bfs_r.rows[2][0].GetInt8(), 3);
    EXPECT_EQ(bfs_r.rows[2][1].GetInt4(), 2);
    EXPECT_EQ(bfs_r.rows[2][2].GetInt8(), 2);
    EXPECT_DOUBLE_EQ(bfs_r.rows[2][4].GetFloat8(), 3.5);

    EXPECT_EQ(bfs_r.rows[3][0].GetInt8(), 4);
    EXPECT_EQ(bfs_r.rows[3][1].GetInt4(), 3);
    EXPECT_EQ(bfs_r.rows[3][2].GetInt8(), 3);
    const auto& path4 = bfs_r.rows[3][3].GetArray();
    ASSERT_EQ(path4.size(), 4u);
    EXPECT_EQ(path4[0].GetInt8(), 1);
    EXPECT_EQ(path4[1].GetInt8(), 2);
    EXPECT_EQ(path4[2].GetInt8(), 3);
    EXPECT_EQ(path4[3].GetInt8(), 4);
    EXPECT_DOUBLE_EQ(bfs_r.rows[3][4].GetFloat8(), 6.5);

    auto bfs_null =
        ExecOk(*sess, "SELECT * FROM graph_bfs('idx_i64', NULL, 2, 'out')");
    EXPECT_TRUE(bfs_null.rows.empty());
  }

  // `graph_shortest_path`: fewest hops (`1 -> 4` in 1 hop beats `1->2->3->4`),
  // `src == dst`, max_hops cutoff, unreachable, and NULL endpoints.
  {
    auto sp_r = ExecOk(*sess,
                       "SELECT step, node_id, label, weight "
                       "FROM graph_shortest_path('idx_i64', 1, 4, 4, 'out') "
                       "ORDER BY step");
    ASSERT_EQ(sp_r.rows.size(), 2u);
    EXPECT_EQ(sp_r.rows[0][0].GetInt4(), 0);
    EXPECT_EQ(sp_r.rows[0][1].GetInt8(), 1);
    EXPECT_TRUE(sp_r.rows[0][2].IsNull());
    EXPECT_DOUBLE_EQ(sp_r.rows[0][3].GetFloat8(), 0.0);
    EXPECT_EQ(sp_r.rows[1][0].GetInt4(), 1);
    EXPECT_EQ(sp_r.rows[1][1].GetInt8(), 4);
    EXPECT_EQ(sp_r.rows[1][2].GetText(), "direct");
    EXPECT_DOUBLE_EQ(sp_r.rows[1][3].GetFloat8(), 10.0);

    // With label='fast', `1->4` takes 3 hops (`1->2->3->4`), so `max_hops=2`
    // must return 0 rows while `max_hops=3` succeeds.
    auto sp_cut = ExecOk(
        *sess,
        "SELECT * FROM graph_shortest_path('idx_i64', 1, 4, 2, 'out', 'fast')");
    EXPECT_TRUE(sp_cut.rows.empty());

    auto sp_fast = ExecOk(*sess,
                          "SELECT step, node_id, weight "
                          "FROM graph_shortest_path('idx_i64', 1, 4, 3, 'out', "
                          "'fast') ORDER BY step");
    ASSERT_EQ(sp_fast.rows.size(), 4u);
    EXPECT_EQ(sp_fast.rows[3][1].GetInt8(), 4);
    EXPECT_DOUBLE_EQ(sp_fast.rows[3][2].GetFloat8(), 3.0);

    auto sp_self =
        ExecOk(*sess,
               "SELECT step, node_id, label, weight "
               "FROM graph_shortest_path('idx_i64', 1, 1, 4, 'out')");
    ASSERT_EQ(sp_self.rows.size(), 1u);
    EXPECT_EQ(sp_self.rows[0][0].GetInt4(), 0);
    EXPECT_EQ(sp_self.rows[0][1].GetInt8(), 1);
    EXPECT_TRUE(sp_self.rows[0][2].IsNull());
    EXPECT_DOUBLE_EQ(sp_self.rows[0][3].GetFloat8(), 0.0);

    auto sp_null = ExecOk(
        *sess, "SELECT * FROM graph_shortest_path('idx_i64', 1, NULL, 4)");
    EXPECT_TRUE(sp_null.rows.empty());
  }

  // `graph_dijkstra`: lowest cumulative weight (`1->2->3->4` = 6.5 beats
  // direct `1->4` = 10.0), `max_weight` bound, `src == dst`.
  {
    auto dk_r = ExecOk(*sess,
                       "SELECT step, node_id, label, edge_weight, cum_weight "
                       "FROM graph_dijkstra('idx_i64', 1, 4, NULL, 'out') "
                       "ORDER BY step");
    ASSERT_EQ(dk_r.rows.size(), 4u);
    EXPECT_EQ(dk_r.rows[0][1].GetInt8(), 1);
    EXPECT_DOUBLE_EQ(dk_r.rows[0][4].GetFloat8(), 0.0);
    EXPECT_EQ(dk_r.rows[1][1].GetInt8(), 2);
    EXPECT_EQ(dk_r.rows[1][2].GetText(), "fast");
    EXPECT_DOUBLE_EQ(dk_r.rows[1][3].GetFloat8(), 1.5);
    EXPECT_DOUBLE_EQ(dk_r.rows[1][4].GetFloat8(), 1.5);
    EXPECT_EQ(dk_r.rows[2][1].GetInt8(), 3);
    EXPECT_DOUBLE_EQ(dk_r.rows[2][4].GetFloat8(), 3.5);
    EXPECT_EQ(dk_r.rows[3][1].GetInt8(), 4);
    EXPECT_DOUBLE_EQ(dk_r.rows[3][4].GetFloat8(), 6.5);

    auto dk_cut = ExecOk(
        *sess, "SELECT * FROM graph_dijkstra('idx_i64', 1, 4, 5.0, 'out')");
    EXPECT_TRUE(dk_cut.rows.empty());

    auto dk_self = ExecOk(*sess,
                          "SELECT step, node_id, edge_weight, cum_weight "
                          "FROM graph_dijkstra('idx_i64', 2, 2, NULL, 'out')");
    ASSERT_EQ(dk_self.rows.size(), 1u);
    EXPECT_EQ(dk_self.rows[0][0].GetInt4(), 0);
    EXPECT_EQ(dk_self.rows[0][1].GetInt8(), 2);
    EXPECT_DOUBLE_EQ(dk_self.rows[0][2].GetFloat8(), 0.0);
    EXPECT_DOUBLE_EQ(dk_self.rows[0][3].GetFloat8(), 0.0);
  }

  // `graph_degree` & `graph_reachable`: scalar NULL / missing / self-loop.
  {
    auto deg_r = ExecOk(*sess,
                        "SELECT graph_degree('idx_i64', 2, 'out'), "
                        "       graph_degree('idx_i64', 2, 'in'), "
                        "       graph_degree('idx_i64', 2, 'both'), "
                        "       graph_degree('idx_i64', 2, 'both', 'fast'), "
                        "       graph_degree('idx_i64', 999, 'out'), "
                        "       graph_degree('idx_i64', NULL, 'out')");
    ASSERT_EQ(deg_r.rows.size(), 1u);
    EXPECT_EQ(deg_r.rows[0][0].GetInt8(), 2);  // 2->2, 2->3
    EXPECT_EQ(deg_r.rows[0][1].GetInt8(), 3);  // 1->2 (x2), 2->2
    EXPECT_EQ(deg_r.rows[0][2].GetInt8(), 4);  // self-loop counted once
    EXPECT_EQ(deg_r.rows[0][3].GetInt8(), 2);  // 1->2(fast), 2->3(fast)
    EXPECT_EQ(deg_r.rows[0][4].GetInt8(), 0);
    EXPECT_TRUE(deg_r.rows[0][5].IsNull());

    auto rch_r =
        ExecOk(*sess,
               "SELECT graph_reachable('idx_i64', 1, 4, 2, 'out', 'fast'), "
               "       graph_reachable('idx_i64', 1, 4, 3, 'out', 'fast'), "
               "       graph_reachable('idx_i64', 4, 1, 5, 'out'), "
               "       graph_reachable('idx_i64', 1, 1, 0, 'out'), "
               "       graph_reachable('idx_i64', 1, NULL, 5, 'out')");
    ASSERT_EQ(rch_r.rows.size(), 1u);
    EXPECT_FALSE(rch_r.rows[0][0].GetBool());
    EXPECT_TRUE(rch_r.rows[0][1].GetBool());
    EXPECT_FALSE(rch_r.rows[0][2].GetBool());
    EXPECT_TRUE(rch_r.rows[0][3].GetBool());
    EXPECT_TRUE(rch_r.rows[0][4].IsNull());
  }

  // Negative weight in `graph_dijkstra` must raise `22023`.
  ExecOk(*sess, "INSERT INTO edges_i64 VALUES (10, 4, 5, -1.0, 'neg')");
  ExpectSqlState(*sess,
                 "SELECT * FROM graph_dijkstra('idx_i64', 1, 5, NULL, 'out')",
                 SqlState::INVALID_PARAMETER_VALUE);

  // `graph.max_hops` and `graph.max_visited_nodes` GUC ceilings.
  ExecOk(*sess, "SET graph.max_hops = 2");
  ExpectSqlState(*sess, "SELECT * FROM graph_bfs('idx_i64', 1, 3, 'out')",
                 SqlState::INVALID_PARAMETER_VALUE);
  auto ok_hop =
      ExecOk(*sess, "SELECT * FROM graph_bfs('idx_i64', 1, 2, 'out')");
  EXPECT_GE(ok_hop.rows.size(), 3u);
  ExecOk(*sess, "SET graph.max_hops = 16");

  // `graph.max_visited_nodes` minimum GUC bound is 1000; seed a star of 1,050
  // outgoing neighbors from node 0 and verify `graph.max_visited_nodes = 1000`
  // aborts cleanly with `53200 OUT_OF_MEMORY`.
  ExecOk(*sess,
         "CREATE TABLE edges_cap (id INT PRIMARY KEY, src BIGINT, dst BIGINT)");
  {
    std::string sql = "INSERT INTO edges_cap VALUES ";
    for (int i = 1; i <= 1050; ++i) {
      if (i > 1) {
        sql += ", ";
      }
      sql += "(" + std::to_string(i) + ", 0, " + std::to_string(i) + ")";
    }
    ExecOk(*sess, sql);
  }
  ExecOk(*sess, "CREATE INDEX idx_cap ON edges_cap USING graph (src, dst)");
  ExecOk(*sess, "SET graph.max_visited_nodes = 1000");
  ExpectSqlState(*sess, "SELECT * FROM graph_bfs('idx_cap', 0, 1, 'out')",
                 SqlState::OUT_OF_MEMORY);
  ExecOk(*sess, "SET graph.max_visited_nodes = 1000000");

  // --- Part B: Unlabeled undirected graph (`label` filter raises `22023`) ---
  ExecOk(*sess,
         "CREATE TABLE edges_undir ("
         "  id INT PRIMARY KEY, u BIGINT, v BIGINT)");
  ExecOk(*sess, "INSERT INTO edges_undir VALUES (1, 10, 20), (2, 20, 30)");
  ExecOk(*sess,
         "CREATE INDEX idx_undir ON edges_undir USING graph (u, v) "
         "WITH (directed = false)");

  {
    auto u_nbr = ExecOk(*sess,
                        "SELECT node_id, label, weight "
                        "FROM graph_neighbors('idx_undir', 20, 'out') "
                        "ORDER BY node_id");
    ASSERT_EQ(u_nbr.rows.size(), 2u);
    EXPECT_EQ(u_nbr.rows[0][0].GetInt8(), 10);
    EXPECT_TRUE(u_nbr.rows[0][1].IsNull());
    EXPECT_DOUBLE_EQ(u_nbr.rows[0][2].GetFloat8(), 1.0);
    EXPECT_EQ(u_nbr.rows[1][0].GetInt8(), 30);

    ExpectSqlState(
        *sess,
        "SELECT * FROM graph_neighbors('idx_undir', 20, 'out', 'any_lbl')",
        SqlState::INVALID_PARAMETER_VALUE);
  }

  // --- Part C: UUID polymorphic graph ---
  ExecOk(*sess,
         "CREATE TABLE edges_uuid ("
         "  id INT PRIMARY KEY, src UUID, dst UUID, w FLOAT8, lbl TEXT)");
  constexpr const char* kU1 = "11111111-1111-1111-1111-111111111111";
  constexpr const char* kU2 = "22222222-2222-2222-2222-222222222222";
  constexpr const char* kU3 = "33333333-3333-3333-3333-333333333333";
  ExecOk(*sess, std::string("INSERT INTO edges_uuid VALUES ") + "(1, '" + kU1 +
                    "'::uuid, '" + kU2 + "'::uuid, 1.25, 'knows'), (2, '" +
                    kU2 + "'::uuid, '" + kU3 + "'::uuid, 2.75, 'knows')");
  ExecOk(*sess,
         "CREATE INDEX idx_uuid ON edges_uuid USING graph (src, dst) "
         "WITH (weight_col = 'w', label_col = 'lbl')");

  {
    auto ub = ExecOk(*sess,
                     std::string("SELECT node_id::text, hop, path, path_weight "
                                 "FROM graph_bfs('idx_uuid', '") +
                         kU1 + "'::uuid, 2, 'out') ORDER BY hop");
    ASSERT_EQ(ub.rows.size(), 3u);
    EXPECT_EQ(ub.rows[2][0].GetText(), kU3);
    EXPECT_EQ(ub.rows[2][1].GetInt4(), 2);
    EXPECT_EQ(ub.rows[2][2].GetArray().size(), 3u);
    EXPECT_DOUBLE_EQ(ub.rows[2][3].GetFloat8(), 4.0);

    auto ur =
        ExecOk(*sess, std::string("SELECT graph_reachable('idx_uuid', '") +
                          kU1 + "'::uuid, '" + kU3 +
                          "'::uuid, 2), graph_degree('idx_uuid', '" + kU2 +
                          "'::uuid, 'both')");
    ASSERT_EQ(ur.rows.size(), 1u);
    EXPECT_TRUE(ur.rows[0][0].GetBool());
    EXPECT_EQ(ur.rows[0][1].GetInt8(), 2);
  }

  // --- Part D: TEXT polymorphic graph (including >12B arena strings) ---
  ExecOk(*sess,
         "CREATE TABLE edges_txt ("
         "  id INT PRIMARY KEY, src TEXT, dst TEXT, w FLOAT8, lbl TEXT)");
  ExecOk(
      *sess,
      "INSERT INTO edges_txt VALUES "
      "  (1, 'service_gateway_alpha', 'service_auth_provider', 0.4, 'rpc'),"
      "  (2, 'service_auth_provider', 'service_ledger_backend', 1.6, 'rpc')");
  ExecOk(*sess,
         "CREATE INDEX idx_txt ON edges_txt USING graph (src, dst) "
         "WITH (weight_col = 'w', label_col = 'lbl')");

  {
    auto td = ExecOk(*sess,
                     "SELECT step, node_id, cum_weight "
                     "FROM graph_dijkstra('idx_txt', 'service_gateway_alpha', "
                     "  'service_ledger_backend', NULL, 'out', 'rpc') "
                     "ORDER BY step");
    ASSERT_EQ(td.rows.size(), 3u);
    EXPECT_EQ(td.rows[0][1].GetText(), "service_gateway_alpha");
    EXPECT_EQ(td.rows[1][1].GetText(), "service_auth_provider");
    EXPECT_EQ(td.rows[2][1].GetText(), "service_ledger_backend");
    EXPECT_DOUBLE_EQ(td.rows[2][2].GetFloat8(), 2.0);

    auto tb = ExecOk(*sess,
                     "SELECT node_id, path FROM graph_bfs('idx_txt', "
                     "'service_gateway_alpha', 2) WHERE hop = 2");
    ASSERT_EQ(tb.rows.size(), 1u);
    EXPECT_EQ(tb.rows[0][0].GetText(), "service_ledger_backend");
    const auto& tpath = tb.rows[0][1].GetArray();
    ASSERT_EQ(tpath.size(), 3u);
    EXPECT_EQ(tpath[0].GetText(), "service_gateway_alpha");
    EXPECT_EQ(tpath[2].GetText(), "service_ledger_backend");
  }
}

// =============================================================================
// 2. MVCC, RYOW, SAVEPOINT, Ephemeral Fallback (Compaction & TRUNCATE) & OOM
// =============================================================================

TEST_F(GraphSqlQueryIntegrationTest,
       MvccRyowSavepointAndEphemeralFallbackParity) {
  auto s1 = MakeSession();
  auto s2 = MakeSession();

  ExecOk(*s1, "CREATE TABLE dummy_snap (k INT PRIMARY KEY)");
  ExecOk(*s1, "INSERT INTO dummy_snap VALUES (1)");

  ExecOk(*s1,
         "CREATE TABLE mvcc_edges ("
         "  id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8, lbl TEXT)");
  ExecOk(*s1,
         "INSERT INTO mvcc_edges VALUES "
         "  (1, 1, 2, 1.0, 'a'),"
         "  (2, 2, 3, 2.0, 'b'),"
         "  (3, 4, 5, 3.0, 'c')");
  ExecOk(*s1,
         "CREATE INDEX idx_mvcc ON mvcc_edges USING graph (src, dst) "
         "WITH (weight_col = 'w', label_col = 'lbl')");

  // --- Part A: RYOW (INSERT, UPDATE, DELETE, SET NULL) + SAVEPOINT + ISOLATION
  ExecOk(*s1, "BEGIN");
  ExecOk(*s1, "INSERT INTO mvcc_edges VALUES (4, 3, 6, 4.0, 'd')");
  ExecOk(*s1, "UPDATE mvcc_edges SET w = 9.5, lbl = 'a_upd' WHERE id = 1");
  ExecOk(*s1, "DELETE FROM mvcc_edges WHERE id = 2");
  ExecOk(*s1, "UPDATE mvcc_edges SET dst = NULL WHERE id = 3");

  // s1 sees its own uncommitted edits; s2 still sees the committed baseline.
  {
    auto n1 = ExecOk(*s1,
                     "SELECT node_id, label, weight "
                     "FROM graph_neighbors('idx_mvcc', 1, 'out')");
    ASSERT_EQ(n1.rows.size(), 1u);
    EXPECT_EQ(n1.rows[0][0].GetInt8(), 2);
    EXPECT_EQ(n1.rows[0][1].GetText(), "a_upd");
    EXPECT_DOUBLE_EQ(n1.rows[0][2].GetFloat8(), 9.5);

    auto r1 = ExecOk(*s1,
                     "SELECT graph_reachable('idx_mvcc', 1, 3, 4), "
                     "       graph_reachable('idx_mvcc', 3, 6, 4), "
                     "       graph_degree('idx_mvcc', 4, 'out')");
    ASSERT_EQ(r1.rows.size(), 1u);
    EXPECT_FALSE(r1.rows[0][0].GetBool());  // 2->3 deleted
    EXPECT_TRUE(r1.rows[0][1].GetBool());   // 3->6 inserted
    EXPECT_EQ(r1.rows[0][2].GetInt8(), 0);  // 4->NULL hidden

    auto n2 = ExecOk(*s2,
                     "SELECT node_id, label, weight "
                     "FROM graph_neighbors('idx_mvcc', 1, 'out')");
    ASSERT_EQ(n2.rows.size(), 1u);
    EXPECT_EQ(n2.rows[0][1].GetText(), "a");
    EXPECT_DOUBLE_EQ(n2.rows[0][2].GetFloat8(), 1.0);

    auto r2 = ExecOk(*s2,
                     "SELECT graph_reachable('idx_mvcc', 1, 3, 4), "
                     "       graph_reachable('idx_mvcc', 3, 6, 4), "
                     "       graph_degree('idx_mvcc', 4, 'out')");
    EXPECT_TRUE(r2.rows[0][0].GetBool());
    EXPECT_FALSE(r2.rows[0][1].GetBool());
    EXPECT_EQ(r2.rows[0][2].GetInt8(), 1);
  }

  // SAVEPOINT + ROLLBACK TO SAVEPOINT unwinds only post-savepoint RYOW edits.
  ExecOk(*s1, "SAVEPOINT sp1");
  ExecOk(*s1, "INSERT INTO mvcc_edges VALUES (5, 1, 99, 0.5, 'temp')");
  {
    auto sp_deg = ExecOk(*s1, "SELECT graph_degree('idx_mvcc', 1, 'out')");
    EXPECT_EQ(sp_deg.rows[0][0].GetInt8(), 2);
  }
  ExecOk(*s1, "ROLLBACK TO SAVEPOINT sp1");
  {
    auto after_sp = ExecOk(*s1,
                           "SELECT graph_degree('idx_mvcc', 1, 'out'), "
                           "       graph_reachable('idx_mvcc', 1, 99, 2), "
                           "       graph_reachable('idx_mvcc', 3, 6, 2)");
    EXPECT_EQ(after_sp.rows[0][0].GetInt8(), 1);
    EXPECT_FALSE(after_sp.rows[0][1].GetBool());
    EXPECT_TRUE(after_sp.rows[0][2].GetBool());
  }

  // Full ROLLBACK restores original committed graph cleanly.
  ExecOk(*s1, "ROLLBACK");
  {
    auto rev = ExecOk(*s1,
                      "SELECT graph_reachable('idx_mvcc', 1, 3, 4), "
                      "       graph_degree('idx_mvcc', 4, 'out')");
    EXPECT_TRUE(rev.rows[0][0].GetBool());
    EXPECT_EQ(rev.rows[0][1].GetInt8(), 1);
  }

  // --- Part B: REPEATABLE READ across VACUUM compaction -> ephemeral MVCC ---
  auto s_rr = MakeSession();
  ExecOk(*s_rr, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  // Pin REPEATABLE READ snapshot on `dummy_snap` (no MDL on `mvcc_edges` yet).
  ExecOk(*s_rr, "SELECT count(*) FROM dummy_snap");

  // Mutate and force-compact `mvcc_edges` at `t_after` so
  // `min_visible_snapshot_ts` advances strictly past `s_rr`'s read timestamp
  // (exercising the exact `read_ts < min_visible_snapshot_ts` ephemeral MVCC
  // fallback path).
  ExecOk(*s2, "DELETE FROM mvcc_edges WHERE id = 2");
  ExecOk(*s2, "INSERT INTO mvcc_edges VALUES (10, 1, 88, 7.0, 'new_after')");
  ASSERT_TRUE(db_->graph_index_manager()->SyncAllNow().ok());
  const uint64_t t_after = db_->txn_manager()->CurrentTimestamp();
  {
    auto tbl_mvcc = db_->catalog()->GetTable("public", "mvcc_edges").value();
    uint32_t mvcc_idx_id = 0;
    for (const auto& idx : tbl_mvcc->indexes) {
      if (idx.index_name == "idx_mvcc") {
        mvcc_idx_id = idx.index_id;
      }
    }
    ASSERT_NE(mvcc_idx_id, 0u);
    ASSERT_TRUE(db_->graph_index_manager()
                    ->CompactIndex(mvcc_idx_id, t_after, /*force=*/true)
                    .ok());
  }

  // `s_rr` must still see edge `2->3` (and NOT `1->88`) via ephemeral fallback,
  // and `EXPLAIN (ANALYZE, BUFFERS)` must surface `fallback=ephemeral_mvcc`.
  {
    auto hist_bfs = ExecOk(*s_rr,
                           "SELECT node_id FROM graph_bfs('idx_mvcc', 1, 3) "
                           "ORDER BY node_id");
    ASSERT_EQ(hist_bfs.rows.size(), 3u);
    EXPECT_EQ(hist_bfs.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(hist_bfs.rows[1][0].GetInt8(), 2);
    EXPECT_EQ(hist_bfs.rows[2][0].GetInt8(), 3);

    auto exp_qr = ExecOk(*s_rr,
                         "EXPLAIN (ANALYZE, BUFFERS) "
                         "SELECT * FROM graph_neighbors('idx_mvcc', 1, 'out')");
    const std::string exp = JoinExplain(exp_qr);
    EXPECT_NE(exp.find("fallback=ephemeral_mvcc"), std::string::npos) << exp;
  }
  ExecOk(*s_rr, "COMMIT");

  // --- Part C: REPEATABLE READ across O(1) TRUNCATE TABLE -> ephemeral MVCC ---
  auto s_rr_trunc = MakeSession();
  ExecOk(*s_rr_trunc, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  ExecOk(*s_rr_trunc, "SELECT count(*) FROM dummy_snap");

  // O(1) TRUNCATE bumps table generation while holding zero MDL conflict with
  // `s_rr_trunc` (which has not yet touched `mvcc_edges`).
  ExecOk(*s2, "TRUNCATE TABLE mvcc_edges");

  // Writer sees an empty graph; historical `s_rr_trunc` still sees `(1->2)` and
  // `(1->88)` via `is_historical_generation` ephemeral fallback.
  {
    auto empty_deg = ExecOk(*s2, "SELECT graph_degree('idx_mvcc', 1, 'out')");
    EXPECT_EQ(empty_deg.rows[0][0].GetInt8(), 0);

    auto hist_nbr = ExecOk(*s_rr_trunc,
                           "SELECT node_id FROM graph_neighbors('idx_mvcc', 1) "
                           "ORDER BY node_id");
    ASSERT_EQ(hist_nbr.rows.size(), 2u);
    EXPECT_EQ(hist_nbr.rows[0][0].GetInt8(), 2);
    EXPECT_EQ(hist_nbr.rows[1][0].GetInt8(), 88);

    auto exp_qr = ExecOk(*s_rr_trunc,
                         "EXPLAIN (ANALYZE, BUFFERS) "
                         "SELECT * FROM graph_neighbors('idx_mvcc', 1, 'out')");
    const std::string exp = JoinExplain(exp_qr);
    EXPECT_NE(exp.find("fallback=ephemeral_mvcc"), std::string::npos) << exp;
  }
  ExecOk(*s_rr_trunc, "COMMIT");

  // --- Part D: Tight `graph_index_memory_budget_bytes` EVICTED -> 53200 OOM ---
  auto seed_oom_graph = [&](const std::string& tname,
                            const std::string& iname) {
    ExecOk(*s1, "CREATE TABLE " + tname +
                    " (id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8)");
    std::string sql = "INSERT INTO " + tname + " VALUES ";
    for (int i = 1; i <= 120; ++i) {
      if (i > 1) {
        sql += ", ";
      }
      sql += "(" + std::to_string(i) + ", " + std::to_string(i) + ", " +
             std::to_string((i % 60) + 1) + ", 1.0)";
    }
    ExecOk(*s1, sql);
    ExecOk(*s1, "CREATE INDEX " + iname + " ON " + tname +
                    " USING graph (src, dst) WITH (weight_col = 'w')");
  };

  seed_oom_graph("oom_g1", "idx_oom_g1");
  auto tbl_g1 = db_->catalog()->GetTable("public", "oom_g1").value();
  uint32_t idx_g1_id = 0;
  for (const auto& idx : tbl_g1->indexes) {
    if (idx.index_name == "idx_oom_g1") {
      idx_g1_id = idx.index_id;
    }
  }
  ASSERT_NE(idx_g1_id, 0u);
  auto gidx1 = db_->graph_index_manager()->GetIndex(idx_g1_id);
  ASSERT_NE(gidx1, nullptr);
  const uint64_t g1_bytes = gidx1->tracked_bytes();
  ASSERT_GT(g1_bytes, 0u);

  // Set budget to fit 1 index so creating `idx_oom_g2` evicts `idx_oom_g1`.
  db_->memory_pool()->SetGraphIndexMemoryBudget(g1_bytes + g1_bytes / 2u);
  seed_oom_graph("oom_g2", "idx_oom_g2");
  ASSERT_EQ(gidx1->state(), SidecarResidencyState::EVICTED);

  // Tighten budget below a single index's memory footprint so reloading
  // `idx_oom_g1` is impossible -> must fail fast with `53200 OUT_OF_MEMORY`
  // rather than amplifying memory via an unbudgeted ephemeral fallback.
  db_->memory_pool()->SetGraphIndexMemoryBudget(256u);
  ExpectSqlState(*s1, "SELECT * FROM graph_neighbors('idx_oom_g1', 1, 'out')",
                 SqlState::OUT_OF_MEMORY);
  ExpectSqlState(*s1, "SELECT graph_degree('idx_oom_g1', 1, 'out')",
                 SqlState::OUT_OF_MEMORY);
}

// =============================================================================
// 3. SERIALIZABLE SSI Write-Skew Conflict Detection on Graph Queries
// =============================================================================

TEST_F(GraphSqlQueryIntegrationTest,
       SerializableSsiConflictDetectionOnGraphQueries) {
  auto s_init = MakeSession();
  ExecOk(*s_init,
         "CREATE TABLE ssi_edges ("
         "  id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8)");
  ExecOk(*s_init,
         "INSERT INTO ssi_edges VALUES (1, 10, 20, 1.0), (2, 20, 30, 1.0)");
  ExecOk(*s_init,
         "CREATE INDEX idx_ssi ON ssi_edges USING graph (src, dst) "
         "WITH (weight_col = 'w')");

  // Write-skew cycle:
  //   T1 reads `idx_ssi` via `graph_reachable` + `graph_neighbors` (recording
  //   table SIRead prefix lock via `PrepareSidecarScanPrefix`) and inserts row 3.
  //   T2 reads `idx_ssi` via `graph_degree` + `graph_bfs` (recording the same
  //   table SIRead prefix lock) and inserts row 4.
  //   Both read before either commits -> mutual rw-antidependency cycle ->
  //   one commits and the second MUST abort with `40001 SERIALIZATION_FAILURE`.
  auto t1 = MakeSession();
  auto t2 = MakeSession();

  ExecOk(*t1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
  ExecOk(*t2, "BEGIN ISOLATION LEVEL SERIALIZABLE");

  auto r1 = ExecOk(*t1, "SELECT graph_reachable('idx_ssi', 10, 40, 4)");
  ASSERT_EQ(r1.rows.size(), 1u);
  EXPECT_FALSE(r1.rows[0][0].GetBool());
  (void)ExecOk(*t1, "SELECT * FROM graph_neighbors('idx_ssi', 10, 'out')");

  auto r2 = ExecOk(*t2, "SELECT graph_degree('idx_ssi', 20, 'out')");
  ASSERT_EQ(r2.rows.size(), 1u);
  EXPECT_EQ(r2.rows[0][0].GetInt8(), 1);
  (void)ExecOk(*t2, "SELECT * FROM graph_bfs('idx_ssi', 20, 2, 'out')");

  ExecOk(*t1, "INSERT INTO ssi_edges VALUES (3, 30, 40, 1.0)");
  ExecOk(*t2, "INSERT INTO ssi_edges VALUES (4, 20, 50, 1.0)");

  auto c1 = t1->Execute("COMMIT");
  auto c2 = t2->Execute("COMMIT");

  const bool t1_ok = c1.ok();
  const bool t2_ok = c2.ok();
  EXPECT_TRUE(t1_ok ^ t2_ok)
      << "Exactly one SERIALIZABLE txn must commit and the other must abort "
         "with 40001. t1="
      << (t1_ok ? "OK" : c1.status().message())
      << ", t2=" << (t2_ok ? "OK" : c2.status().message());
  if (!t1_ok) {
    EXPECT_EQ(c1.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  }
  if (!t2_ok) {
    EXPECT_EQ(c2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  }
}

// =============================================================================
// 4. Single-Snapshot ACID GraphRAG: HNSW + LATERAL graph_bfs + BM25 + Pruning
// =============================================================================

TEST_F(GraphSqlQueryIntegrationTest,
       LateralGraphRagHnswBfsBm25SingleSnapshotAndPruning) {
  auto sess = MakeSession();

  ExecOk(*sess,
         "CREATE TABLE entities ("
         "  id BIGINT PRIMARY KEY, title TEXT, body TEXT, emb VECTOR(4))");
  ExecOk(*sess,
         "CREATE TABLE entity_edges ("
         "  id INT PRIMARY KEY, src_id BIGINT, dst_id BIGINT, "
         "  w FLOAT8, rel TEXT)");

  // Seed 6 knowledge-graph entities:
  //   - Nodes 1, 2, 3 are closest to query vector `[1, 0, 0, 0]`.
  //   - Nodes 4, 5, 6 are orthogonal in vector space but reachable via 1-2 hops
  //     and contain rich BM25 terms ("graph rag").
  ExecOk(
      *sess,
      "INSERT INTO entities VALUES "
      "  (1, 'Seed One',   'vector seed node alpha', '[1.0, 0.0, 0.0, 0.0]'),"
      "  (2, 'Seed Two',   'vector seed node beta',  '[0.95, 0.1, 0.0, 0.0]'),"
      "  (3, 'Seed Three', 'vector seed node gamma', '[0.9, 0.2, 0.0, 0.0]'),"
      "  (4, 'Hop1 Doc',   'graph rag traversal engine', '[0.0, 1.0, 0.0, "
      "0.0]'),"
      "  (5, 'Hop2 Doc',   'graph rag graph rag ranking', '[0.0, 0.0, 1.0, "
      "0.0]'),"
      "  (6, 'Isolated',   'graph rag unreachable',  '[0.0, 0.0, 0.0, 1.0]')");
  ExecOk(*sess,
         "INSERT INTO entity_edges VALUES "
         "  (1, 1, 4, 1.0, 'cites'),"
         "  (2, 4, 5, 1.5, 'cites'),"
         "  (3, 2, 4, 2.0, 'related')");

  ExecOk(
      *sess,
      "CREATE INDEX idx_ent_hnsw ON entities "
      "USING hnsw (emb vector_cosine_ops) WITH (m = 12, ef_construction = 48)");
  ExecOk(*sess,
         "CREATE INDEX idx_ent_bm25 ON entities USING bm25 (title, body)");
  ExecOk(*sess,
         "CREATE INDEX idx_entity_graph ON entity_edges "
         "USING graph (src_id, dst_id) "
         "WITH (weight_col = 'w', label_col = 'rel')");

  // Single-snapshot ACID GraphRAG query (omits `g.path` -> exercises
  // `projected_columns` path-pruning inside `graph_bfs`).
  const std::string graphrag_sql =
      "WITH seeds AS ("
      "  SELECT id, title FROM entities "
      "  ORDER BY emb <=> '[1,0,0,0]'::vector LIMIT 3"
      ") "
      "SELECT s.id AS seed_id, g.node_id, g.hop, e.title, "
      "       bm25_score(e.title, e.body, 'graph rag') AS lex_score "
      "FROM seeds s, "
      "     LATERAL graph_bfs('idx_entity_graph', s.id, 2, 'both') AS g "
      "JOIN entities e ON e.id = g.node_id "
      "WHERE g.hop > 0 "
      "ORDER BY g.hop, lex_score DESC, s.id, g.node_id";

  auto rag_r = ExecOk(*sess, graphrag_sql);
  // Reachable pairs with hop > 0:
  //   seed 1 -> (node 4 hop 1), (node 2 hop 2 via 1-4-2), (node 5 hop 2 via 1-4-5)
  //   seed 2 -> (node 4 hop 1), (node 1 hop 2 via 2-4-1), (node 5 hop 2 via 2-4-5)
  //   seed 3 -> no edges
  //   node 6 -> isolated, never reached
  ASSERT_EQ(rag_r.rows.size(), 6u);
  // First 2 rows are hop 1 (node 4 from seed 1 and seed 2), both with >0 BM25.
  EXPECT_EQ(rag_r.rows[0][1].GetInt8(), 4);
  EXPECT_EQ(rag_r.rows[0][2].GetInt4(), 1);
  EXPECT_GT(rag_r.rows[0][4].GetFloat8(), 0.0);
  EXPECT_EQ(rag_r.rows[1][1].GetInt8(), 4);
  EXPECT_EQ(rag_r.rows[1][2].GetInt4(), 1);

  // Among hop=2 rows, node 5 has the highest BM25 score ("graph rag" x2) and
  // appears before nodes 1 & 2 (which don't mention "graph rag").
  EXPECT_EQ(rag_r.rows[2][1].GetInt8(), 5);
  EXPECT_EQ(rag_r.rows[2][2].GetInt4(), 2);
  EXPECT_GT(rag_r.rows[2][4].GetFloat8(), 0.0);
  EXPECT_EQ(rag_r.rows[3][1].GetInt8(), 5);
  EXPECT_EQ(rag_r.rows[3][2].GetInt4(), 2);

  // Verify full-path projection matches the pruned query identically and
  // populates exact `BIGINT[]` path arrays.
  auto with_path = ExecOk(
      *sess,
      "WITH seeds AS ("
      "  SELECT id FROM entities ORDER BY emb <=> '[1,0,0,0]'::vector LIMIT 1"
      ") "
      "SELECT g.node_id, g.hop, g.path "
      "FROM seeds s, LATERAL graph_bfs('idx_entity_graph', s.id, 2, 'out') AS "
      "g "
      "WHERE g.hop = 2");
  ASSERT_EQ(with_path.rows.size(), 1u);
  EXPECT_EQ(with_path.rows[0][0].GetInt8(), 5);
  const auto& p = with_path.rows[0][2].GetArray();
  ASSERT_EQ(p.size(), 3u);
  EXPECT_EQ(p[0].GetInt8(), 1);
  EXPECT_EQ(p[1].GetInt8(), 4);
  EXPECT_EQ(p[2].GetInt8(), 5);

  // Verify `LATERAL` RYOW visibility inside an uncommitted transaction AND
  // `EXPLAIN (ANALYZE, BUFFERS)` telemetry counters (`visited_nodes=`,
  // `expanded_edges=`, `csr_hits=`, `ryow_edges=`).
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "INSERT INTO entity_edges VALUES (4, 3, 6, 0.5, 'fresh_ryow')");

  auto ryow_rag = ExecOk(*sess, graphrag_sql);
  bool found_node6 = false;
  for (const auto& row : ryow_rag.rows) {
    if (row[0].GetInt8() == 3 && row[1].GetInt8() == 6 &&
        row[2].GetInt4() == 1) {
      found_node6 = true;
      EXPECT_GT(row[4].GetFloat8(), 0.0);
    }
  }
  EXPECT_TRUE(found_node6)
      << "Uncommitted edge 3->6 must be visible in LATERAL GraphRAG";

  auto exp_qr = ExecOk(
      *sess,
      "EXPLAIN (ANALYZE, BUFFERS) "
      "SELECT node_id, hop FROM graph_bfs('idx_entity_graph', 3, 2, 'out')");
  const std::string exp = JoinExplain(exp_qr);
  EXPECT_NE(exp.find("visited_nodes="), std::string::npos) << exp;
  EXPECT_NE(exp.find("expanded_edges="), std::string::npos) << exp;
  EXPECT_NE(exp.find("csr_hits="), std::string::npos) << exp;
  EXPECT_NE(exp.find("ryow_edges="), std::string::npos) << exp;

  ExecOk(*sess, "ROLLBACK");
}

// =============================================================================
// 5. Prepared Statements, PlanCache Invalidation, Views & Outer Join Strictness
// =============================================================================

TEST_F(GraphSqlQueryIntegrationTest,
       PreparedStatementsPlanCacheInvalidationViewsAndOuterJoinStrictness) {
  auto sess = MakeSession();

  ExecOk(*sess,
         "CREATE TABLE prep_edges ("
         "  id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8, lbl TEXT)");
  ExecOk(*sess,
         "INSERT INTO prep_edges VALUES "
         "  (1, 1, 2, 1.0, 'k'), (2, 2, 3, 2.0, 'k'), (3, 1, 4, 3.0, 'm')");
  ExecOk(*sess,
         "CREATE INDEX idx_prep ON prep_edges USING graph (src, dst) "
         "WITH (weight_col = 'w', label_col = 'lbl')");

  // --- Part A: Prepared statements `$1`/`$2` inference + generic plan cache ---
  ASSERT_TRUE(
      sess->Parse("q_bfs",
                  "SELECT node_id, hop FROM graph_bfs('idx_prep', $1, $2) "
                  "ORDER BY hop, node_id",
                  {})
          .ok());
  auto desc_bfs = sess->DescribeStatement("q_bfs");
  ASSERT_TRUE(desc_bfs.ok()) << desc_bfs.status().message();
  ASSERT_EQ(desc_bfs.value().param_types.size(), 2u);
  EXPECT_EQ(desc_bfs.value().param_types[0].id, TypeId::INT8);
  EXPECT_EQ(desc_bfs.value().param_types[1].id, TypeId::INT4);

  ASSERT_TRUE(sess->Parse("q_deg",
                          "SELECT graph_degree('idx_prep', $1, 'out', NULL)",
                          {})
                  .ok());
  auto desc_deg = sess->DescribeStatement("q_deg");
  ASSERT_TRUE(desc_deg.ok()) << desc_deg.status().message();
  ASSERT_EQ(desc_deg.value().param_types.size(), 1u);
  EXPECT_EQ(desc_deg.value().param_types[0].id, TypeId::INT8);

  // Execute enough times to exercise both custom and cached generic plans.
  for (int i = 0; i < 7; ++i) {
    auto r_bfs = RunPreparedOk(*sess, "q_bfs", {"1", "2"});
    ASSERT_EQ(r_bfs.rows.size(), 4u);
    EXPECT_EQ(r_bfs.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(r_bfs.rows[3][0].GetInt8(), 3);

    auto r_deg = RunPreparedOk(*sess, "q_deg", {"1"});
    ASSERT_EQ(r_deg.rows.size(), 1u);
    EXPECT_EQ(r_deg.rows[0][0].GetInt8(), 2);
  }

  // `ALTER TABLE ADD COLUMN` invalidates cached plans cleanly.
  ExecOk(*sess, "ALTER TABLE prep_edges ADD COLUMN note TEXT DEFAULT 'ok'");
  ExecOk(*sess, "INSERT INTO prep_edges VALUES (4, 1, 5, 1.0, 'k', 'extra')");
  {
    auto r_deg = RunPreparedOk(*sess, "q_deg", {"1"});
    ASSERT_EQ(r_deg.rows.size(), 1u);
    EXPECT_EQ(r_deg.rows[0][0].GetInt8(), 3);
  }

  // `TRUNCATE TABLE` invalidates cached plans / generations cleanly.
  ExecOk(*sess, "TRUNCATE TABLE prep_edges");
  {
    auto r_bfs = RunPreparedOk(*sess, "q_bfs", {"1", "2"});
    ASSERT_EQ(r_bfs.rows.size(), 1u);  // only hop-0 start node
    EXPECT_EQ(r_bfs.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(r_bfs.rows[0][1].GetInt4(), 0);

    auto r_deg = RunPreparedOk(*sess, "q_deg", {"1"});
    ASSERT_EQ(r_deg.rows.size(), 1u);
    EXPECT_EQ(r_deg.rows[0][0].GetInt8(), 0);
  }

  // `DROP INDEX` causes subsequent prepared execution to fail cleanly with
  // `42704 UNDEFINED_OBJECT`.
  ExecOk(*sess, "DROP INDEX idx_prep");
  {
    ASSERT_TRUE(sess->BindText("", "q_bfs", {"1", "2"}).ok());
    auto ex = sess->ExecutePortal("", 0);
    ASSERT_FALSE(ex.ok());
    EXPECT_EQ(ex.status().sql_state(), SqlState::UNDEFINED_OBJECT);

    ASSERT_TRUE(sess->BindText("", "q_deg", {"1"}).ok());
    auto ex_deg = sess->ExecutePortal("", 0);
    ASSERT_FALSE(ex_deg.ok());
    EXPECT_EQ(ex_deg.status().sql_state(), SqlState::UNDEFINED_OBJECT);
  }

  // --- Part B: `CREATE VIEW` referencing `graph_*` + `dep_table_ids` + drop ---
  ExecOk(*sess,
         "INSERT INTO prep_edges VALUES "
         "  (1, 1, 2, 1.0, 'k', 'n'), (2, 1, 3, 2.0, 'm', 'n')");
  ExecOk(*sess,
         "CREATE INDEX idx_prep2 ON prep_edges USING graph (src, dst) "
         "WITH (weight_col = 'w', label_col = 'lbl')");
  ExecOk(*sess,
         "CREATE VIEW v_prep_nbrs AS "
         "SELECT node_id, label, weight "
         "FROM graph_neighbors('idx_prep2', 1, 'out')");

  {
    auto tbl_opt = db_->catalog()->GetTable("public", "prep_edges");
    ASSERT_TRUE(tbl_opt.ok());
    auto view_opt = db_->catalog()->GetView("public", "v_prep_nbrs");
    ASSERT_TRUE(view_opt.ok());
    const auto& deps = view_opt.value()->dep_table_ids;
    EXPECT_NE(std::find(deps.begin(), deps.end(), tbl_opt.value()->table_id),
              deps.end());

    auto vr = ExecOk(*sess,
                     "SELECT node_id, label FROM v_prep_nbrs ORDER BY node_id");
    ASSERT_EQ(vr.rows.size(), 2u);
    EXPECT_EQ(vr.rows[0][0].GetInt8(), 2);
    EXPECT_EQ(vr.rows[1][0].GetInt8(), 3);
  }

  // After dropping `idx_prep2`, querying the view returns clean `42704`.
  ExecOk(*sess, "DROP INDEX idx_prep2");
  ExpectSqlState(*sess, "SELECT * FROM v_prep_nbrs",
                 SqlState::UNDEFINED_OBJECT);

  // --- Part C: `LEFT JOIN` with `label = NULL` (`is_strict == false`) ---
  ExecOk(*sess, "CREATE TABLE lj_nodes (id BIGINT PRIMARY KEY)");
  ExecOk(*sess, "CREATE TABLE lj_matches (node_id BIGINT PRIMARY KEY)");
  ExecOk(*sess, "INSERT INTO lj_nodes VALUES (1), (2), (3)");
  ExecOk(*sess, "INSERT INTO lj_matches VALUES (1), (2)");
  ExecOk(*sess,
         "CREATE INDEX idx_outer ON prep_edges USING graph (src, dst) "
         "WITH (weight_col = 'w', label_col = 'lbl')");

  {
    // Non-NULL `m.node_id` with `label = NULL` MUST evaluate to degree (`2`,
    // `0`) rather than SQL `NULL`; unmatched row 3 (`m.node_id IS NULL`) MUST
    // evaluate to SQL `NULL`.
    auto lj_all = ExecOk(
        *sess,
        "SELECT n.id, graph_degree('idx_outer', m.node_id, 'out', NULL) AS deg "
        "FROM lj_nodes n "
        "LEFT JOIN lj_matches m ON n.id = m.node_id "
        "ORDER BY n.id");
    ASSERT_EQ(lj_all.rows.size(), 3u);
    EXPECT_EQ(lj_all.rows[0][0].GetInt8(), 1);
    EXPECT_EQ(lj_all.rows[0][1].GetInt8(), 2);
    EXPECT_EQ(lj_all.rows[1][0].GetInt8(), 2);
    EXPECT_EQ(lj_all.rows[1][1].GetInt8(), 0);
    EXPECT_EQ(lj_all.rows[2][0].GetInt8(), 3);
    EXPECT_TRUE(lj_all.rows[2][1].IsNull());

    auto lj_null = ExecOk(
        *sess,
        "SELECT n.id FROM lj_nodes n "
        "LEFT JOIN lj_matches m ON n.id = m.node_id "
        "WHERE graph_degree('idx_outer', m.node_id, 'out', NULL) IS NULL");
    ASSERT_EQ(lj_null.rows.size(), 1u);
    EXPECT_EQ(lj_null.rows[0][0].GetInt8(), 3);
  }
}

// =============================================================================
// 6. Concurrent DROP INDEX Serialized by Graph Query ACCESS_SHARE MDL
// =============================================================================

TEST_F(GraphSqlQueryIntegrationTest,
       ConcurrentDropIndexBlockedByGraphQueryMdl) {
  auto s_reader = MakeSession();
  auto s_ddl = MakeSession();

  ExecOk(*s_reader,
         "CREATE TABLE mdl_edges ("
         "  id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8)");
  ExecOk(*s_reader,
         "INSERT INTO mdl_edges VALUES (1, 1, 2, 1.0), (2, 2, 3, 2.0)");
  ExecOk(*s_reader,
         "CREATE INDEX idx_mdl ON mdl_edges USING graph (src, dst) "
         "WITH (weight_col = 'w')");

  // Reader acquires `ACCESS_SHARE` MDL on schema, table, and index inside an
  // explicit transaction.
  ExecOk(*s_reader, "BEGIN");
  auto r1 =
      ExecOk(*s_reader, "SELECT node_id FROM graph_neighbors('idx_mdl', 1)");
  ASSERT_EQ(r1.rows.size(), 1u);
  EXPECT_EQ(r1.rows[0][0].GetInt8(), 2);

  std::atomic<bool> ddl_started{false};
  std::atomic<bool> ddl_finished{false};
  Status ddl_status = Status::Ok();

  std::thread ddl_thread([&]() {
    ddl_started.store(true, std::memory_order_release);
    auto res = s_ddl->Execute("DROP INDEX idx_mdl");
    if (!res.ok()) {
      ddl_status = res.status();
    }
    ddl_finished.store(true, std::memory_order_release);
  });

  while (!ddl_started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(80));

  // While reader holds `ACCESS_SHARE` MDL, `DROP INDEX` MUST remain blocked
  // and reader can still run additional graph queries safely.
  EXPECT_FALSE(ddl_finished.load(std::memory_order_acquire));
  auto r2 = ExecOk(*s_reader, "SELECT graph_degree('idx_mdl', 1, 'out')");
  ASSERT_EQ(r2.rows.size(), 1u);
  EXPECT_EQ(r2.rows[0][0].GetInt8(), 1);

  // Committing releases `ACCESS_SHARE` MDL, unblocking `DROP INDEX`.
  ExecOk(*s_reader, "COMMIT");
  ddl_thread.join();

  EXPECT_TRUE(ddl_finished.load(std::memory_order_acquire));
  EXPECT_TRUE(ddl_status.ok()) << ddl_status.message();

  // Subsequent queries against the dropped index fail cleanly with `42704`.
  ExpectSqlState(*s_reader, "SELECT * FROM graph_neighbors('idx_mdl', 1)",
                 SqlState::UNDEFINED_OBJECT);
}

// =============================================================================
// 7. Review Hardening: Autocommit MDL, PointPlan Scalar Queries, Mid-Traversal
//    Cancellation, Cross-search_path Scalar Views, PlanCache Shadowing & +Inf
// =============================================================================

TEST_F(GraphSqlQueryIntegrationTest,
       AutocommitMdlPointPlanCancellationViewSearchPathAndPlanCacheShadowing) {
  auto s1 = MakeSession();
  auto s2 = MakeSession();

  ExecOk(*s1, "CREATE TABLE rev_nodes (id BIGINT PRIMARY KEY, name TEXT)");
  ExecOk(*s1,
         "CREATE TABLE rev_edges ("
         "  id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8)");
  ExecOk(*s1, "INSERT INTO rev_nodes VALUES (1, 'n1'), (2, 'n2'), (3, 'n3')");
  ExecOk(*s1,
         "INSERT INTO rev_edges VALUES "
         "  (1, 1, 2, 1.5), (2, 2, 3, 2.5), (3, 1, 3, 10.0)");
  ExecOk(*s1,
         "CREATE INDEX idx_rev ON rev_edges USING graph (src, dst) "
         "WITH (weight_col = 'w')");

  // --- C1: Standalone autocommit (IDLE) `graph_*` MUST acquire MDL ---
  // Hold an uncommitted `DROP INDEX idx_rev` (`ACCESS_EXCLUSIVE` MDL) in `s1`,
  // then run standalone autocommit `graph_neighbors` and `graph_degree` on `s2`
  // (no `BEGIN`). Both MUST block until `s1` rolls back rather than taking the
  // lock-free admin fast path.
  {
    ExecOk(*s1, "BEGIN");
    ExecOk(*s1, "DROP INDEX idx_rev");

    std::atomic<bool> reader_started{false};
    std::atomic<bool> reader_finished{false};
    int64_t deg_val = -1;
    std::thread reader_th([&]() {
      reader_started.store(true, std::memory_order_release);
      auto r = ExecOk(*s2, "SELECT graph_degree('idx_rev', 1, 'out')");
      if (!r.rows.empty()) {
        deg_val = r.rows[0][0].GetInt8();
      }
      reader_finished.store(true, std::memory_order_release);
    });

    while (!reader_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_FALSE(reader_finished.load(std::memory_order_acquire))
        << "Standalone autocommit graph_degree bypassed ACCESS_SHARE MDL";

    ExecOk(*s1, "ROLLBACK");
    reader_th.join();
    EXPECT_TRUE(reader_finished.load(std::memory_order_acquire));
    EXPECT_EQ(deg_val, 2);

    // Also verify standalone autocommit TVF (`graph_neighbors`) blocks on MDL.
    ExecOk(*s1, "BEGIN");
    ExecOk(*s1, "DROP INDEX idx_rev");

    std::atomic<bool> tvf_started{false};
    std::atomic<bool> tvf_finished{false};
    size_t tvf_rows = 0;
    std::thread tvf_th([&]() {
      tvf_started.store(true, std::memory_order_release);
      auto r = ExecOk(*s2, "SELECT node_id FROM graph_neighbors('idx_rev', 1)");
      tvf_rows = r.rows.size();
      tvf_finished.store(true, std::memory_order_release);
    });

    while (!tvf_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_FALSE(tvf_finished.load(std::memory_order_acquire))
        << "Standalone autocommit graph_neighbors bypassed ACCESS_SHARE MDL";

    ExecOk(*s1, "ROLLBACK");
    tvf_th.join();
    EXPECT_TRUE(tvf_finished.load(std::memory_order_acquire));
    EXPECT_EQ(tvf_rows, 2u);
  }

  // --- C2: PointPlan-eligible single-row PK lookups with graph scalars ---
  {
    auto p1 = ExecOk(
        *s1, "SELECT graph_degree('idx_rev', id) FROM rev_nodes WHERE id = 1");
    ASSERT_EQ(p1.rows.size(), 1u);
    EXPECT_EQ(p1.rows[0][0].GetInt8(), 2);

    auto p2 = ExecOk(*s1,
                     "SELECT id FROM rev_nodes "
                     "WHERE id = 1 AND graph_reachable('idx_rev', id, 3, 2)");
    ASSERT_EQ(p2.rows.size(), 1u);
    EXPECT_EQ(p2.rows[0][0].GetInt8(), 1);

    auto p3 = ExecOk(
        *s1, "SELECT id FROM rev_nodes WHERE id = graph_degree('idx_rev', 1)");
    ASSERT_EQ(p3.rows.size(), 1u);
    EXPECT_EQ(p3.rows[0][0].GetInt8(), 2);
  }

  // --- C3: Mid-traversal `statement_timeout` cancellation (`57014`) ---
  {
    // Build a dense 600-node graph (~12,000 directed edges) so Dijkstra / BFS
    // crosses `kCoopCheckStride` (4096) steps and must observe deadline expiry.
    ExecOk(*s1,
           "CREATE TABLE dense_g ("
           "  id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8)");
    int eid = 1;
    for (int batch = 0; batch < 12; ++batch) {
      std::string sql = "INSERT INTO dense_g VALUES ";
      bool first = true;
      for (int u = batch * 50; u < (batch + 1) * 50; ++u) {
        for (int off = 1; off <= 20; ++off) {
          if (!first) {
            sql += ", ";
          }
          first = false;
          const int v = (u + off) % 600;
          sql += "(" + std::to_string(eid++) + ", " + std::to_string(u) + ", " +
                 std::to_string(v) + ", 1.0)";
        }
      }
      ExecOk(*s1, sql);
    }
    ExecOk(*s1,
           "CREATE INDEX idx_dense ON dense_g USING graph (src, dst) "
           "WITH (weight_col = 'w')");

    // Trigger explicit backend cancellation via `SessionActivity` from a
    // peer thread / immediate deadline by setting `statement_timeout = 1`
    // (1ms) and running a heavy cross-join of `graph_bfs` calls.
    ExecOk(*s1, "SET statement_timeout = 1");
    auto timeout_res = s1->Execute(
        "SELECT count(*) FROM dense_g d, "
        "LATERAL graph_bfs('idx_dense', d.src, 4, 'out') AS g");
    ASSERT_FALSE(timeout_res.ok())
        << "Expected statement_timeout to cancel heavy graph traversal";
    EXPECT_EQ(timeout_res.status().sql_state(), SqlState::QUERY_CANCELED);
    ExecOk(*s1, "SET statement_timeout = 0");
  }

  // --- C4: Scalar `graph_degree` / `graph_reachable` inside VIEW across
  //         different caller `search_path` (even with shadowing in `public`) ---
  {
    ExecOk(*s1, "CREATE SCHEMA g_view_sch");
    ExecOk(*s1, "SET search_path = g_view_sch");
    ExecOk(*s1, "CREATE TABLE ve (id INT PRIMARY KEY, src BIGINT, dst BIGINT)");
    ExecOk(*s1, "INSERT INTO ve VALUES (1, 10, 20), (2, 10, 30), (3, 20, 40)");
    ExecOk(*s1, "CREATE INDEX v_idx ON ve USING graph (src, dst)");
    ExecOk(*s1,
           "CREATE VIEW g_view_sch.v_scalar AS "
           "SELECT 10::bigint AS nid, "
           "       graph_degree('v_idx', 10, 'out') AS deg, "
           "       graph_reachable('v_idx', 10, 40, 3) AS rch");

    // Create a shadowing `public.v_idx` with completely different edges.
    ExecOk(*s1, "SET search_path = public");
    ExecOk(*s1,
           "CREATE TABLE pub_ve (id INT PRIMARY KEY, src BIGINT, dst BIGINT)");
    ExecOk(*s1, "INSERT INTO pub_ve VALUES (1, 10, 99)");
    ExecOk(*s1, "CREATE INDEX v_idx ON pub_ve USING graph (src, dst)");

    // Querying `g_view_sch.v_scalar` under `search_path = public` MUST still
    // resolve `g_view_sch.v_idx` (`deg = 2`, `rch = true`), NOT `public.v_idx`!
    auto vr = ExecOk(*s1, "SELECT nid, deg, rch FROM g_view_sch.v_scalar");
    ASSERT_EQ(vr.rows.size(), 1u);
    EXPECT_EQ(vr.rows[0][1].GetInt8(), 2);
    EXPECT_TRUE(vr.rows[0][2].GetBool());
  }

  // --- I2: `PlanCacheManager` invalidates unqualified graph index shadowing ---
  {
    ExecOk(*s1, "CREATE SCHEMA s_shadow");
    ExecOk(*s1,
           "CREATE TABLE public.sh_e1 (id INT PRIMARY KEY, src BIGINT, dst "
           "BIGINT)");
    ExecOk(*s1, "INSERT INTO public.sh_e1 VALUES (1, 1, 100)");
    ExecOk(*s1,
           "CREATE INDEX idx_shadow ON public.sh_e1 USING graph (src, dst)");
    ExecOk(*s1,
           "CREATE TABLE s_shadow.sh_e2 (id INT PRIMARY KEY, src BIGINT, dst "
           "BIGINT)");
    ExecOk(*s1, "INSERT INTO s_shadow.sh_e2 VALUES (1, 1, 200)");

    ExecOk(*s1, "SET search_path = s_shadow, public");
    ASSERT_TRUE(
        s1->Parse("q_shadow",
                  "SELECT node_id FROM graph_neighbors('idx_shadow', $1)", {})
            .ok());

    // Warm up generic plan cache (7 executions resolving to `public.idx_shadow`).
    for (int i = 0; i < 7; ++i) {
      auto r = RunPreparedOk(*s1, "q_shadow", {"1"});
      ASSERT_EQ(r.rows.size(), 1u);
      EXPECT_EQ(r.rows[0][0].GetInt8(), 100);
    }

    // Create a shadowing graph index earlier on `search_path` (`s_shadow`).
    ExecOk(*s1,
           "CREATE INDEX idx_shadow ON s_shadow.sh_e2 USING graph (src, dst)");

    // Next prepared execution MUST invalidate the stale cached plan and return
    // `200` from `s_shadow.idx_shadow`!
    auto r_after = RunPreparedOk(*s1, "q_shadow", {"1"});
    ASSERT_EQ(r_after.rows.size(), 1u);
    EXPECT_EQ(r_after.rows[0][0].GetInt8(), 200);
    ExecOk(*s1, "SET search_path = public");
  }

  // --- I4: `+Infinity` `max_weight` treated as unbounded; `NULL` idx -> 22023
  {
    auto inf_r = ExecOk(
        *s1,
        "SELECT step, node_id, cum_weight "
        "FROM graph_dijkstra('idx_rev', 1, 3, 'Infinity'::float8, 'out') "
        "ORDER BY step");
    ASSERT_EQ(inf_r.rows.size(), 3u);
    EXPECT_DOUBLE_EQ(inf_r.rows[2][2].GetFloat8(), 4.0);

    ExpectSqlState(*s1,
                   "SELECT * FROM graph_dijkstra('idx_rev', 1, 3, "
                   "'-Infinity'::float8, 'out')",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*s1, "SELECT * FROM graph_neighbors(NULL, 1)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*s1, "SELECT graph_degree(NULL, 1)",
                   SqlState::INVALID_PARAMETER_VALUE);
  }
}

// =============================================================================
// 8. Graph Analytics SQL Built-ins: PageRank, WCC, Common Neighbors & Jaccard
// =============================================================================

TEST_F(GraphSqlQueryIntegrationTest,
       GraphAnalyticsPageRankWccCommonNeighborsAndJaccard) {
  auto sess = MakeSession();

  // --- Part A: Directed INT64 graph with two components, dangling sink,
  //             parallel edges, and varied weights ---
  ExecOk(*sess, "CREATE TABLE an_nodes (id BIGINT PRIMARY KEY, tag TEXT)");
  ExecOk(*sess,
         "INSERT INTO an_nodes VALUES (1, 'a'), (2, 'b'), (3, 'c'), "
         "  (4, 'd'), (10, 'x'), (20, 'y'), (99, 'missing')");

  ExecOk(*sess,
         "CREATE TABLE an_edges ("
         "  id INT PRIMARY KEY, src BIGINT, dst BIGINT, w FLOAT8, lbl TEXT)");
  ExecOk(*sess,
         "INSERT INTO an_edges VALUES "
         // Component 1: {1, 2, 3, 4} where 3 is a high-weight hub and 4 is a
         // dangling sink; parallel edges (1->3) test deduplication.
         "  (1, 1, 2, 1.0, 'knows'),"
         "  (2, 1, 3, 9.0, 'knows'),"
         "  (3, 1, 3, 2.0, 'work'),"
         "  (4, 2, 3, 1.0, 'knows'),"
         "  (5, 2, 4, 1.0, 'knows'),"
         "  (6, 3, 1, 1.0, 'knows'),"
         // Component 2: {10, 20} disconnected from Component 1.
         "  (7, 10, 20, 3.0, 'knows')");
  ExecOk(*sess,
         "CREATE INDEX idx_an ON an_edges USING graph (src, dst) "
         "WITH (weight_col = 'w', label_col = 'lbl')");

  // 1. `graph_pagerank`: unweighted vs weighted, dangling mass conservation,
  //    `NUMERIC`/`INT4` argument coercion, and parameter validation (`22023`).
  {
    auto pr_u = ExecOk(*sess,
                       "SELECT node_id, score "
                       "FROM graph_pagerank('idx_an', 0.85, 50, 0, false) "
                       "ORDER BY score DESC, node_id ASC");
    ASSERT_EQ(pr_u.rows.size(), 6u);
    double sum_u = 0.0;
    double score3_u = 0.0;
    double score2_u = 0.0;
    for (const auto& r : pr_u.rows) {
      const int64_t nid = r[0].GetInt8();
      const double sc = r[1].GetFloat8();
      sum_u += sc;
      if (nid == 3) {
        score3_u = sc;
      } else if (nid == 2) {
        score2_u = sc;
      }
    }
    EXPECT_NEAR(sum_u, 1.0, 1e-4);
    EXPECT_GT(score3_u, score2_u);

    auto pr_w = ExecOk(*sess,
                       "SELECT node_id, score "
                       "FROM graph_pagerank('idx_an', 0.85, 50, 1e-8, true) "
                       "ORDER BY node_id");
    ASSERT_EQ(pr_w.rows.size(), 6u);
    double sum_w = 0.0;
    double score3_w = 0.0;
    for (const auto& r : pr_w.rows) {
      sum_w += r[1].GetFloat8();
      if (r[0].GetInt8() == 3) {
        score3_w = r[1].GetFloat8();
      }
    }
    EXPECT_NEAR(sum_w, 1.0, 1e-4);
    // Weighted mode sends 11/12 of node 1's mass to node 3 (vs 2/3 unweighted),
    // boosting node 3's PageRank strictly above unweighted mode.
    EXPECT_GT(score3_w, score3_u);

    // Invalid parameters -> `22023`.
    ExpectSqlState(*sess, "SELECT * FROM graph_pagerank('idx_an', 0.0)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*sess, "SELECT * FROM graph_pagerank('idx_an', 1.0)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*sess, "SELECT * FROM graph_pagerank('idx_an', 0.85, 0)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*sess, "SELECT * FROM graph_pagerank('idx_an', 0.85, 1001)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*sess,
                   "SELECT * FROM graph_pagerank('idx_an', 0.85, 20, -1e-6)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*sess, "SELECT * FROM graph_pagerank('idx_an', NULL)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(
        *sess, "SELECT * FROM graph_pagerank('idx_an', 0.85, 20, 1e-6, NULL)",
        SqlState::INVALID_PARAMETER_VALUE);

    // Non-positive edge weight in weighted PageRank -> `22023` (unweighted OK).
    ExecOk(*sess, "BEGIN");
    ExecOk(*sess, "INSERT INTO an_edges VALUES (8, 4, 1, 0.0, 'zero')");
    auto ok_unw =
        ExecOk(*sess, "SELECT count(*) FROM graph_pagerank('idx_an')");
    EXPECT_EQ(ok_unw.rows[0][0].GetInt8(), 6);
    ExpectSqlState(
        *sess, "SELECT * FROM graph_pagerank('idx_an', 0.85, 20, 1e-6, true)",
        SqlState::INVALID_PARAMETER_VALUE);
    ExecOk(*sess, "ROLLBACK");
  }

  // 2. `graph_wcc`: canonical min external key + RYOW bridge merging components
  //    and ROLLBACK splitting them cleanly.
  {
    auto wcc = ExecOk(*sess,
                      "SELECT node_id, component_id "
                      "FROM graph_wcc('idx_an') ORDER BY node_id");
    ASSERT_EQ(wcc.rows.size(), 6u);
    for (size_t i = 0; i < 4u; ++i) {
      EXPECT_EQ(wcc.rows[i][1].GetInt8(), 1);
    }
    EXPECT_EQ(wcc.rows[4][0].GetInt8(), 10);
    EXPECT_EQ(wcc.rows[4][1].GetInt8(), 10);
    EXPECT_EQ(wcc.rows[5][0].GetInt8(), 20);
    EXPECT_EQ(wcc.rows[5][1].GetInt8(), 10);

    // RYOW bridge `4 -> 10` merges both components into component `1`, and
    // deleting all edges of node `20` excludes orphaned `20` from both WCC and
    // PageRank.
    ExecOk(*sess, "BEGIN");
    ExecOk(*sess, "INSERT INTO an_edges VALUES (9, 4, 10, 1.0, 'bridge')");
    ExecOk(*sess, "DELETE FROM an_edges WHERE id = 7");
    auto wcc_ryow = ExecOk(*sess,
                           "SELECT node_id, component_id "
                           "FROM graph_wcc('idx_an') ORDER BY node_id");
    ASSERT_EQ(wcc_ryow.rows.size(), 5u);  // node 20 orphaned & excluded
    for (const auto& r : wcc_ryow.rows) {
      EXPECT_EQ(r[1].GetInt8(), 1);
    }
    auto pr_ryow =
        ExecOk(*sess, "SELECT count(*) FROM graph_pagerank('idx_an')");
    EXPECT_EQ(pr_ryow.rows[0][0].GetInt8(), 5);
    ExecOk(*sess, "ROLLBACK");
  }

  // 3. `graph_common_neighbors` & `graph_jaccard`: parallel edge dedup,
  //    direction, label filter, NULL/missing, LEFT JOIN `is_strict == false`,
  //    `PointPlan`-eligible lookup, and cross-`search_path` `VIEW`.
  {
    // Out-neighbors of 1 = {2, 3} (parallel 1->3 deduped);
    // Out-neighbors of 2 = {3, 4};
    // Intersection = {3}, Union = {2, 3, 4} -> Jaccard = 1/3.
    auto cn = ExecOk(
        *sess,
        "SELECT node_id FROM graph_common_neighbors('idx_an', 1, 2, 'out')");
    ASSERT_EQ(cn.rows.size(), 1u);
    EXPECT_EQ(cn.rows[0][0].GetInt8(), 3);

    auto cn_work = ExecOk(
        *sess,
        "SELECT node_id FROM graph_common_neighbors('idx_an', 1, 2, 'out', "
        "'work')");
    EXPECT_TRUE(cn_work.rows.empty());

    auto cn_null = ExecOk(
        *sess,
        "SELECT node_id FROM graph_common_neighbors('idx_an', 1, NULL, 'out')");
    EXPECT_TRUE(cn_null.rows.empty());

    auto jac = ExecOk(*sess,
                      "SELECT graph_jaccard('idx_an', 1, 2, 'out'), "
                      "       graph_jaccard('idx_an', 1, 2, 'out', NULL), "
                      "       graph_jaccard('idx_an', 1, 999, 'out'), "
                      "       graph_jaccard('idx_an', 1, NULL, 'out')");
    ASSERT_EQ(jac.rows.size(), 1u);
    EXPECT_NEAR(jac.rows[0][0].GetFloat8(), 1.0 / 3.0, 1e-12);
    EXPECT_NEAR(jac.rows[0][1].GetFloat8(), 1.0 / 3.0, 1e-12);
    EXPECT_DOUBLE_EQ(jac.rows[0][2].GetFloat8(), 0.0);
    EXPECT_TRUE(jac.rows[0][3].IsNull());

    // `PointPlan`-eligible PK query must route cleanly through PipelineBuilder.
    auto pk_jac =
        ExecOk(*sess,
               "SELECT graph_jaccard('idx_an', id, 2, 'out') FROM an_nodes "
               "WHERE id = 1");
    ASSERT_EQ(pk_jac.rows.size(), 1u);
    EXPECT_NEAR(pk_jac.rows[0][0].GetFloat8(), 1.0 / 3.0, 1e-12);

    // `LEFT JOIN` with `label = NULL` preserves `is_strict == false`.
    ExecOk(*sess, "CREATE TABLE an_match (nid BIGINT PRIMARY KEY)");
    ExecOk(*sess, "INSERT INTO an_match VALUES (1)");
    auto lj = ExecOk(
        *sess,
        "SELECT n.id, graph_jaccard('idx_an', m.nid, 2, 'out', NULL) AS j "
        "FROM an_nodes n LEFT JOIN an_match m ON n.id = m.nid "
        "WHERE n.id IN (1, 2) ORDER BY n.id");
    ASSERT_EQ(lj.rows.size(), 2u);
    EXPECT_NEAR(lj.rows[0][1].GetFloat8(), 1.0 / 3.0, 1e-12);
    EXPECT_TRUE(lj.rows[1][1].IsNull());

    // Cross-`search_path` `VIEW` calling `graph_jaccard`.
    ExecOk(*sess, "CREATE SCHEMA an_vsch");
    ExecOk(*sess,
           "CREATE VIEW an_vsch.v_jac AS "
           "SELECT graph_jaccard('idx_an', 1, 2, 'out') AS j");
    ExecOk(*sess, "SET search_path = an_vsch");
    auto vj = ExecOk(*sess, "SELECT j FROM an_vsch.v_jac");
    ASSERT_EQ(vj.rows.size(), 1u);
    EXPECT_NEAR(vj.rows[0][0].GetFloat8(), 1.0 / 3.0, 1e-12);
    ExecOk(*sess, "SET search_path = public");
  }

  // --- Part B: Polymorphic TEXT WCC & empty post-TRUNCATE analytics ---
  {
    ExecOk(*sess, "CREATE TABLE an_txt (id INT PRIMARY KEY, s TEXT, d TEXT)");
    ExecOk(*sess,
           "INSERT INTO an_txt VALUES "
           "  (1, 'zeta', 'alpha'), (2, 'beta', 'zeta'), "
           "  (3, 'omega', 'mu')");
    ExecOk(*sess, "CREATE INDEX idx_an_txt ON an_txt USING graph (s, d)");

    auto wcc_t = ExecOk(*sess,
                        "SELECT node_id, component_id "
                        "FROM graph_wcc('idx_an_txt') ORDER BY node_id");
    ASSERT_EQ(wcc_t.rows.size(), 5u);
    // Component {'alpha', 'beta', 'zeta'} -> canonical min = 'alpha'.
    EXPECT_EQ(wcc_t.rows[0][0].GetText(), "alpha");
    EXPECT_EQ(wcc_t.rows[0][1].GetText(), "alpha");
    EXPECT_EQ(wcc_t.rows[1][0].GetText(), "beta");
    EXPECT_EQ(wcc_t.rows[1][1].GetText(), "alpha");
    EXPECT_EQ(wcc_t.rows[4][0].GetText(), "zeta");
    EXPECT_EQ(wcc_t.rows[4][1].GetText(), "alpha");
    // Component {'mu', 'omega'} -> canonical min = 'mu'.
    EXPECT_EQ(wcc_t.rows[2][0].GetText(), "mu");
    EXPECT_EQ(wcc_t.rows[2][1].GetText(), "mu");
    EXPECT_EQ(wcc_t.rows[3][0].GetText(), "omega");
    EXPECT_EQ(wcc_t.rows[3][1].GetText(), "mu");

    // Empty graph after `TRUNCATE` returns 0 rows cleanly (no NaN/div-by-zero).
    ExecOk(*sess, "TRUNCATE TABLE an_txt");
    EXPECT_TRUE(ExecOk(*sess, "SELECT * FROM graph_pagerank('idx_an_txt')")
                    .rows.empty());
    EXPECT_TRUE(
        ExecOk(*sess, "SELECT * FROM graph_wcc('idx_an_txt')").rows.empty());
  }

  // --- Part C: Vectorized batch scalar scans (filtered DICTIONARY chunks,
  //     dynamic dir/label/max_hops columns, empty input table, TEXT/UUID keys)
  {
    ExecOk(*sess,
           "CREATE TABLE vec_edges ("
           "  id INT PRIMARY KEY, s TEXT NOT NULL, d TEXT NOT NULL, lbl TEXT)");
    ExecOk(*sess,
           "INSERT INTO vec_edges VALUES "
           "  (1, 'a', 'b', 'k'), (2, 'a', 'c', 'm'), "
           "  (3, 'b', 'c', 'k'), (4, 'c', 'd', 'k')");
    ExecOk(*sess,
           "CREATE INDEX idx_vec_txt ON vec_edges USING graph (s, d) "
           "WITH (label_col = 'lbl')");

    ExecOk(*sess,
           "CREATE TABLE vec_probes ("
           "  id INT PRIMARY KEY, src TEXT, dst TEXT, hops INT, dir TEXT, "
           "  lbl TEXT)");
    ExecOk(*sess,
           "INSERT INTO vec_probes VALUES "
           "  (1, 'a', 'c', 1, 'out', 'k'), "
           "  (2, 'a', 'c', 2, 'out', 'k'), "
           "  (3, 'b', 'a', 1, 'in',  NULL), "
           "  (4, NULL, 'c', 2, 'out', NULL), "
           "  (5, 'c', 'd', 1, 'both', 'missing_lbl')");

    // Filtered `WHERE id >= 2` exercises `DICTIONARY`-sliced input vectors
    // alongside dynamic per-row `dir`, `lbl`, and `hops` columns.
    auto res = ExecOk(
        *sess,
        "SELECT id, "
        "       graph_degree('idx_vec_txt', src, dir, lbl) AS deg, "
        "       graph_reachable('idx_vec_txt', src, dst, hops, dir, lbl) AS r, "
        "       graph_jaccard('idx_vec_txt', src, dst, dir, lbl) AS j "
        "FROM vec_probes WHERE id >= 2 ORDER BY id");
    ASSERT_EQ(res.rows.size(), 4u);

    // id=2: 'a'->'c' via 'k' (a->b->c): deg('a','out','k')=1, reach(2)=true,
    //       jaccard('a','c','out','k') = |{b}∩{d}|/|{b,d}| = 0.0
    EXPECT_EQ(res.rows[0][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[0][1].GetInt8(), 1);
    EXPECT_TRUE(res.rows[0][2].GetBool());
    EXPECT_DOUBLE_EQ(res.rows[0][3].GetFloat8(), 0.0);

    // id=3: 'b'<-'a' via NULL: deg('b','in')=1, reach('b','a',1,'in')=true,
    //       jaccard('b','a','in') = |{a}∩{}|/|{a}| = 0.0
    EXPECT_EQ(res.rows[1][0].GetInt4(), 3);
    EXPECT_EQ(res.rows[1][1].GetInt8(), 1);
    EXPECT_TRUE(res.rows[1][2].GetBool());
    EXPECT_DOUBLE_EQ(res.rows[1][3].GetFloat8(), 0.0);

    // id=4: NULL endpoint -> NULL across all 3 scalar functions.
    EXPECT_EQ(res.rows[2][0].GetInt4(), 4);
    EXPECT_TRUE(res.rows[2][1].IsNull());
    EXPECT_TRUE(res.rows[2][2].IsNull());
    EXPECT_TRUE(res.rows[2][3].IsNull());

    // id=5: unmatched label `'missing_lbl'` -> deg=0, reach=false, jac=0.0.
    EXPECT_EQ(res.rows[3][0].GetInt4(), 5);
    EXPECT_EQ(res.rows[3][1].GetInt8(), 0);
    EXPECT_FALSE(res.rows[3][2].GetBool());
    EXPECT_DOUBLE_EQ(res.rows[3][3].GetFloat8(), 0.0);

    // Empty filtered scan (`WHERE id < 0`) cleanly produces 0 rows.
    auto empty_res = ExecOk(
        *sess,
        "SELECT graph_degree('idx_vec_txt', src) FROM vec_probes WHERE id < 0");
    EXPECT_TRUE(empty_res.rows.empty());
  }

  // --- Part D: Multi-chunk (> 1,024 rows) flat-buffer TVF cursors +
  //     per-index `ephemeral_bytes=` isolation across two graph indexes ---
  {
    ExecOk(*sess,
           "CREATE TABLE mc_edges ("
           "  id INT PRIMARY KEY, s BIGINT NOT NULL, d BIGINT NOT NULL)");
    // Insert 1,200 edges forming a 1,201-node chain (spans 2 chunks of 1,024).
    for (int base = 1; base <= 1200; base += 200) {
      std::string sql = "INSERT INTO mc_edges VALUES ";
      for (int i = base; i < base + 200; ++i) {
        if (i > base) {
          sql += ',';
        }
        sql += "(" + std::to_string(i) + "," + std::to_string(i) + "," +
               std::to_string(i + 1) + ")";
      }
      ExecOk(*sess, sql);
    }
    ExecOk(*sess, "CREATE INDEX idx_mc_g ON mc_edges USING graph (s, d)");

    auto pr_mc = ExecOk(*sess,
                        "SELECT COUNT(*), MIN(node_id), MAX(node_id), "
                        "       SUM(score) "
                        "FROM graph_pagerank('idx_mc_g', 0.85, 10, 1e-6, "
                        "false)");
    ASSERT_EQ(pr_mc.rows.size(), 1u);
    EXPECT_EQ(pr_mc.rows[0][0].GetInt8(), 1201);
    EXPECT_EQ(pr_mc.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(pr_mc.rows[0][2].GetInt8(), 1201);
    EXPECT_NEAR(pr_mc.rows[0][3].GetFloat8(), 1.0, 1e-6);

    auto wcc_mc = ExecOk(*sess,
                         "SELECT COUNT(*), COUNT(DISTINCT component_id), "
                         "       MIN(component_id) "
                         "FROM graph_wcc('idx_mc_g')");
    ASSERT_EQ(wcc_mc.rows.size(), 1u);
    EXPECT_EQ(wcc_mc.rows[0][0].GetInt8(), 1201);
    EXPECT_EQ(wcc_mc.rows[0][1].GetInt8(), 1);
    EXPECT_EQ(wcc_mc.rows[0][2].GetInt8(), 1);

    // Multi-chunk `graph_bfs` (1,025 rows = 1,024 + 1 across 2 chunks) with
    // NULL `parent_id` on hop 0 and non-NULL `parent_id` on hops 1..1024.
    ExecOk(*sess, "SET graph.max_hops = 1024");
    auto bfs_mc = ExecOk(*sess,
                         "SELECT COUNT(*), COUNT(parent_id), MAX(hop) "
                         "FROM graph_bfs('idx_mc_g', 1, 1024, 'out')");
    ASSERT_EQ(bfs_mc.rows.size(), 1u);
    EXPECT_EQ(bfs_mc.rows[0][0].GetInt8(), 1025);
    EXPECT_EQ(bfs_mc.rows[0][1].GetInt8(), 1024);
    EXPECT_EQ(bfs_mc.rows[0][2].GetInt4(), 1024);
    ExecOk(*sess, "SET graph.max_hops = 32");

    // Per-index `ephemeral_bytes=` isolation: inside one transaction, write an
    // uncommitted RYOW edge to `mc_edges` while leaving `vec_edges` clean, then
    // inspect `EXPLAIN ANALYZE` on a query referencing BOTH indexes.
    ExecOk(*sess, "BEGIN");
    ExecOk(*sess, "INSERT INTO mc_edges VALUES (9999, 1201, 1202)");
    auto exp = ExecOk(
        *sess,
        "EXPLAIN ANALYZE "
        "SELECT (SELECT COUNT(*) FROM graph_neighbors('idx_mc_g', 1201)) AS a, "
        "       (SELECT COUNT(*) FROM graph_neighbors('idx_vec_txt', 'a')) AS "
        "b");
    std::string plan_text;
    for (const auto& row : exp.rows) {
      plan_text += row[0].GetText();
      plan_text += '\n';
    }
    // `idx_mc_g` carries RYOW overlay (`ephemeral_bytes=`), whereas the clean
    // `idx_vec_txt` cursor in the same statement must NOT inherit it.
    const size_t pos_mc = plan_text.find("index=idx_mc_g");
    const size_t pos_vec = plan_text.find("index=idx_vec_txt");
    ASSERT_NE(pos_mc, std::string::npos) << plan_text;
    ASSERT_NE(pos_vec, std::string::npos) << plan_text;
    const size_t mc_line_end = plan_text.find('\n', pos_mc);
    const size_t vec_line_end = plan_text.find('\n', pos_vec);
    const std::string mc_line = plan_text.substr(pos_mc, mc_line_end - pos_mc);
    const std::string vec_line =
        plan_text.substr(pos_vec, vec_line_end - pos_vec);
    EXPECT_NE(mc_line.find("ephemeral_bytes="), std::string::npos) << mc_line;
    EXPECT_EQ(vec_line.find("ephemeral_bytes="), std::string::npos) << vec_line;
    ExecOk(*sess, "ROLLBACK");

    // Out-of-range `INT8` literals and dynamic `BIGINT` columns for `max_hops`
    // and `max_iters` must consistently report `22023 INVALID_PARAMETER_VALUE`
    // (never `22003 NUMERIC_VALUE_OUT_OF_RANGE` from implicit `INT4` casting).
    ExpectSqlState(*sess,
                   "SELECT * FROM graph_bfs('idx_mc_g', 1, 999999999999)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(
        *sess,
        "SELECT * FROM graph_shortest_path('idx_mc_g', 1, 2, 999999999999)",
        SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*sess,
                   "SELECT graph_reachable('idx_mc_g', 1, 2, 999999999999)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(
        *sess, "SELECT * FROM graph_pagerank('idx_mc_g', 0.85, 999999999999)",
        SqlState::INVALID_PARAMETER_VALUE);

    ExecOk(*sess,
           "CREATE TABLE big_hops (id INT PRIMARY KEY, h BIGINT NOT NULL)");
    ExecOk(*sess, "INSERT INTO big_hops VALUES (1, 999999999999)");
    ExpectSqlState(*sess,
                   "SELECT graph_reachable('idx_mc_g', 1, 2, h) FROM big_hops",
                   SqlState::INVALID_PARAMETER_VALUE);

    // Cast-wrapped non-integer / non-text constants (where binder's
    // `const_value` retains the pre-cast `Value` type) must never abort at
    // bind time and must evaluate/validate cleanly at runtime.
    auto cast_bfs = ExecOk(
        *sess, "SELECT COUNT(*) FROM graph_bfs('idx_mc_g', 1, '2'::bigint)");
    ASSERT_EQ(cast_bfs.rows.size(), 1u);
    EXPECT_EQ(cast_bfs.rows[0][0].GetInt8(), 3);

    auto cast_reach =
        ExecOk(*sess, "SELECT graph_reachable('idx_mc_g', 1, 3, 2.0::bigint)");
    ASSERT_EQ(cast_reach.rows.size(), 1u);
    EXPECT_TRUE(cast_reach.rows[0][0].GetBool());

    auto cast_pr = ExecOk(
        *sess,
        "SELECT COUNT(*) FROM graph_pagerank('idx_mc_g', 0.85, '5'::bigint)");
    ASSERT_EQ(cast_pr.rows.size(), 1u);
    EXPECT_EQ(cast_pr.rows[0][0].GetInt8(), 1201);

    ExpectSqlState(
        *sess, "SELECT * FROM graph_bfs('idx_mc_g', 1, '999999999999'::bigint)",
        SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*sess,
                   "SELECT * FROM graph_pagerank('idx_mc_g', 0.85, "
                   "'999999999999'::bigint)",
                   SqlState::INVALID_PARAMETER_VALUE);
    ExpectSqlState(*sess, "SELECT graph_degree('idx_mc_g', 1, 123::text)",
                   SqlState::INVALID_PARAMETER_VALUE);
  }
}

}  // namespace
}  // namespace rocksql
