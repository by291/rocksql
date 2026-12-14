// =============================================================================
// tests/integration/expr_state_integration_test.cpp — Integration
// =============================================================================
//
// End-to-end embedded SQL integration tests for stateful expression evaluation:
//   1. All 14 migrated hot-path execution operators (`PhysicalSeqScan` fused
//      filter, `PhysicalFilter`, `PhysicalProjection`, `PhysicalMultiIndexScan`,
//      `HashJoin`, `NestedLoopJoin`, `IndexNestedLoopJoin`, `MergeJoin`,
//      `DependentJoin`, `HashAgg`, `PhysicalStreamAgg`, `Sort`, `TopN`,
//      `PartitionedTopN`, and `PhysicalWindowOperator` in-memory + spilled)
//      exercising `LIKE`/`ILIKE`/RE2 `~`/`!~`/`~*`/`!~*`, `substring(... FROM)`,
//      `regexp_replace`, `CASE`/`COALESCE` short-circuiting, NULL-before-regex
//      validation, and zero `RootMemoryPool` leaks.
//   2. Prepared statement `$1` pattern re-binding (`Parse` + `Bind` +
//      `ExecutePortal`), sequential vs parallel (`DOP=4`) parity, and
//      streaming portal pagination + early `ClosePortal`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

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

std::vector<std::string> RowsToText(const std::vector<std::vector<Value>>& rows,
                                    bool sort_rows = false) {
  std::vector<std::string> out;
  out.reserve(rows.size());
  for (const auto& r : rows) {
    std::string line;
    for (size_t i = 0; i < r.size(); ++i) {
      if (i > 0) {
        line += "|";
      }
      line += r[i].IsNull() ? "NULL" : r[i].ToPgText();
    }
    out.push_back(std::move(line));
  }
  if (sort_rows) {
    std::sort(out.begin(), out.end());
  }
  return out;
}

TEST(ExprStateIntegrationTest,
     AllMigratedOperatorsPatternEnginesNullSafetyAndNoMemoryLeaks) {
  ScopedDbDir dir("rocksql_p52a_all_ops");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/0);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // Populate multi-batch (> 1024 rows) primary and dimension tables with NULLs,
  // UTF-8, mixed case, and repeated keys so every stateful operator processes
  // multiple chunks.
  ExecOk(sess,
         "CREATE TABLE items ("
         "  id INT PRIMARY KEY,"
         "  grp INT NOT NULL,"
         "  tag INT NOT NULL,"
         "  name TEXT,"
         "  val INT"
         ")");
  ExecOk(sess, "CREATE INDEX idx_items_grp ON items (grp)");
  ExecOk(sess, "CREATE INDEX idx_items_tag ON items (tag)");
  ExecOk(sess,
         "INSERT INTO items "
         "SELECT g, g % 12, g % 9, "
         "  CASE WHEN g % 17 = 0 THEN NULL "
         "       WHEN g % 3 = 0 THEN 'Alpha_' || g::TEXT || '_αβ' "
         "       WHEN g % 3 = 1 THEN 'beta_' || g::TEXT || '_end' "
         "       ELSE 'Gamma_' || g::TEXT || '_MID' END, "
         "  CASE WHEN g % 11 = 0 THEN 0 ELSE (g % 50) + 1 END "
         "FROM generate_series(1, 1400) AS g");

  ExecOk(sess,
         "CREATE TABLE dims ("
         "  did INT PRIMARY KEY,"
         "  label TEXT"
         ")");
  ExecOk(sess,
         "INSERT INTO dims VALUES "
         "(0, 'Alpha'), (1, 'beta'), (2, 'Gamma'), (3, 'Alpha'), "
         "(4, 'beta'), (5, NULL), (6, 'Gamma')");

  ExecOk(sess, "ANALYZE items");
  ExecOk(sess, "ANALYZE dims");

  // 1. SeqScan fused filter + Filter + Projection + CASE/COALESCE short-circuit
  //    + substring(... FROM ...) + regexp_replace (global & case-insensitive).
  {
    auto r = ExecQuery(
        sess,
        "SELECT id, "
        "       CASE WHEN val = 0 THEN -1 ELSE 100 / val END AS safe_div, "
        "       COALESCE(name, 'MISSING') AS non_null_name, "
        "       substring(name FROM '([0-9]+)') AS num_part, "
        "       regexp_replace(name, 'alpha|gamma', 'X', 'gi') AS norm "
        "FROM items "
        "WHERE (name LIKE 'Alpha_%' OR name ILIKE '%_mid') "
        "  AND name ~ '_[0-9]+_' "
        "  AND name !~ 'beta' "
        "ORDER BY id LIMIT 10");
    ASSERT_EQ(r.rows.size(), 10u);
    for (const auto& row : r.rows) {
      ASSERT_FALSE(row[3].IsNull());
      ASSERT_FALSE(row[4].IsNull());
      EXPECT_EQ(row[4].GetText().substr(0, 2), "X_");
    }
  }

  // 2. HashJoin with residual LIKE/RE2 predicate (`INNER`, `LEFT`, `SEMI`,
  //    `ANTI`, `MARK`).
  {
    auto inner_r =
        ExecQuery(sess,
                  "SELECT COUNT(*) FROM items i JOIN dims d "
                  "  ON i.grp = d.did AND i.name ILIKE d.label || '_%'");
    ASSERT_EQ(inner_r.rows.size(), 1u);
    EXPECT_GT(inner_r.rows[0][0].GetInt8(), 0);

    auto left_r = ExecQuery(sess,
                            "SELECT COUNT(*) FROM dims d LEFT JOIN items i "
                            "  ON d.did = i.grp AND i.name ~ '^Alpha_[0-9]+'");
    ASSERT_EQ(left_r.rows.size(), 1u);
    EXPECT_GT(left_r.rows[0][0].GetInt8(), 0);

    auto semi_r = ExecQuery(
        sess,
        "SELECT COUNT(*) FROM dims d WHERE EXISTS ("
        "  SELECT 1 FROM items i WHERE i.grp = d.did AND i.name ~* '^alpha'"
        ")");
    ASSERT_EQ(semi_r.rows.size(), 1u);
    EXPECT_GT(semi_r.rows[0][0].GetInt8(), 0);

    auto anti_r = ExecQuery(
        sess,
        "SELECT COUNT(*) FROM dims d WHERE NOT EXISTS ("
        "  SELECT 1 FROM items i WHERE i.grp = d.did AND i.name ~ '^NoSuchPat$'"
        ")");
    ASSERT_EQ(anti_r.rows.size(), 1u);
    EXPECT_EQ(anti_r.rows[0][0].GetInt8(), 7);
  }

  // 3. NestedLoopJoin (non-equi LIKE/RE2 predicate).
  {
    ExecOk(sess, "SET enable_hashjoin = off");
    ExecOk(sess, "SET enable_mergejoin = off");
    ExecOk(sess, "SET enable_inlj = off");
    auto r = ExecQuery(sess,
                       "SELECT COUNT(*) FROM dims d JOIN items i "
                       "  ON i.id <= 120 AND i.name ILIKE d.label || '_%'");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_GT(r.rows[0][0].GetInt8(), 0);
    ExecOk(sess, "RESET enable_hashjoin");
    ExecOk(sess, "RESET enable_mergejoin");
    ExecOk(sess, "RESET enable_inlj");
  }

  // 4. IndexNestedLoopJoin (indexed probe + inner LIKE filter + join RE2
  //    residual).
  {
    ExecOk(sess, "SET enable_hashjoin = off");
    ExecOk(sess, "SET enable_mergejoin = off");
    auto r =
        ExecQuery(sess,
                  "SELECT COUNT(*) FROM dims d JOIN items i "
                  "  ON i.grp = d.did "
                  "WHERE i.name LIKE 'Alpha_%' AND i.name ~ '_[02468]_αβ$'");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_GT(r.rows[0][0].GetInt8(), 0);
    ExecOk(sess, "RESET enable_hashjoin");
    ExecOk(sess, "RESET enable_mergejoin");
  }

  // 5. MergeJoin (with residual ILIKE predicate) vs HashJoin exact parity.
  {
    const std::string mj_sql =
        "SELECT d.did, COUNT(i.id) "
        "FROM dims d LEFT JOIN items i "
        "  ON d.did = i.grp AND i.name ILIKE '%_mid' "
        "GROUP BY d.did ORDER BY d.did";
    auto hj = ExecQuery(sess, mj_sql);

    ExecOk(sess, "SET enable_hashjoin = off");
    ExecOk(sess, "SET enable_nestloop = off");
    ExecOk(sess, "SET enable_inlj = off");
    auto mj = ExecQuery(sess, mj_sql);
    ExecOk(sess, "RESET enable_hashjoin");
    ExecOk(sess, "RESET enable_nestloop");
    ExecOk(sess, "RESET enable_inlj");

    EXPECT_EQ(RowsToText(mj.rows), RowsToText(hj.rows));
  }

  // 6. DependentJoin (`LATERAL` subquery with regex filter).
  {
    auto r = ExecQuery(sess,
                       "SELECT d.did, lat.cnt "
                       "FROM dims d, LATERAL ("
                       "  SELECT COUNT(*) AS cnt FROM items i "
                       "  WHERE i.grp = d.did AND i.name ~* '^gamma_' LIMIT 1"
                       ") AS lat "
                       "ORDER BY d.did");
    ASSERT_EQ(r.rows.size(), 7u);
  }

  // 7. HashAgg + StreamAgg + FILTER (WHERE ... LIKE/RE2) + DISTINCT.
  {
    auto ha = ExecQuery(
        sess,
        "SELECT grp, "
        "       COUNT(*) FILTER (WHERE name LIKE 'Alpha_%') AS c_alpha, "
        "       COUNT(DISTINCT val) FILTER (WHERE name ~* '^beta_') AS d_beta "
        "FROM items GROUP BY grp ORDER BY grp");
    ASSERT_EQ(ha.rows.size(), 12u);

    // Ordered PK grouping exercising `PhysicalStreamAgg`.
    auto sa = ExecQuery(
        sess,
        "SELECT id, COUNT(*) FILTER (WHERE name ~ '^Alpha_') "
        "FROM items WHERE id <= 300 GROUP BY id ORDER BY id LIMIT 10");
    ASSERT_EQ(sa.rows.size(), 10u);
  }

  // 8. Sort + TopN + PartitionedTopN (`ROW_NUMBER <= 2`) + Window (both
  //    in-memory and tight `work_mem` spilled Pass 1 / Pass 2).
  {
    auto topn_r = ExecQuery(
        sess,
        "SELECT id, name FROM items WHERE name IS NOT NULL "
        "ORDER BY regexp_replace(name, '[0-9]+', '0', 'g'), id LIMIT 15");
    ASSERT_EQ(topn_r.rows.size(), 15u);

    auto ptopn_r = ExecQuery(sess,
                             "SELECT grp, id, rn FROM ("
                             "  SELECT grp, id, ROW_NUMBER() OVER (PARTITION "
                             "BY grp ORDER BY id) AS rn "
                             "  FROM items WHERE name ~ '^[ABab]'"
                             ") t WHERE rn <= 2 ORDER BY grp, rn");
    // `grp = g % 12` and `name ~ '^[ABab]'` matches `g % 3 in {0, 1}` (8 of 12
    // groups), yielding exactly `8 * 2 = 16` rows.
    EXPECT_EQ(ptopn_r.rows.size(), 16u);

    const std::string win_sql =
        "SELECT id, grp, "
        "       SUM(val) OVER (PARTITION BY grp ORDER BY id "
        "                      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT "
        "ROW), "
        "       FIRST_VALUE(name) OVER (PARTITION BY grp ORDER BY id) "
        "FROM items WHERE id <= 400 ORDER BY id";
    auto win_mem = ExecQuery(sess, win_sql);

    // Force tight `work_mem` spill inside `PhysicalWindowOperator` to exercise
    // spilled Pass 1 & Pass 2 stateful executors too!
    ExecOk(sess, "SET work_mem = '64kB'");
    auto win_spill = ExecQuery(sess, win_sql);
    ExecOk(sess, "RESET work_mem");
    EXPECT_EQ(RowsToText(win_spill.rows), RowsToText(win_mem.rows));
  }

  // 9. MultiIndexScan fallback SeqScan under tight `work_mem`.
  {
    const std::string mi_sql =
        "SELECT COUNT(*) FROM items WHERE grp = 2 OR tag = 3";
    auto ref = ExecQuery(sess, mi_sql);
    ExecOk(sess, "SET work_mem = '64kB'");
    auto fb = ExecQuery(sess, mi_sql);
    ExecOk(sess, "RESET work_mem");
    EXPECT_EQ(RowsToText(fb.rows), RowsToText(ref.rows));
  }

  // 10. NULL-before-regex safety & non-poisoning invalid regex error recovery.
  {
    auto null_res = ExecQuery(sess, "SELECT NULL::TEXT ~ '['");
    ASSERT_EQ(null_res.rows.size(), 1u);
    EXPECT_TRUE(null_res.rows[0][0].IsNull());

    auto bad_res = sess.Execute("SELECT 'abc' ~ '['");
    ASSERT_FALSE(bad_res.ok());
    EXPECT_EQ(bad_res.status().sql_state(),
              SqlState::INVALID_REGULAR_EXPRESSION);

    // Session remains completely healthy after 2201B error.
    auto ok_res = ExecQuery(sess, "SELECT 'abc' ~ '^a.*c$'");
    ASSERT_EQ(ok_res.rows.size(), 1u);
    EXPECT_TRUE(ok_res.rows[0][0].GetBool());
  }

  // Zero memory leaked across all operators.
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

TEST(ExprStateIntegrationTest,
     PreparedParamPatternRebindParallelParityAndStreamingPortal) {
  ScopedDbDir dir("rocksql_p52a_param_parallel_portal");
  auto db = OpenDb(dir.str(), /*max_parallel_workers=*/4);
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  cat INT NOT NULL,"
         "  body TEXT"
         ")");
  ExecOk(sess,
         "INSERT INTO docs "
         "SELECT g, g % 8, "
         "  CASE WHEN g % 25 = 0 THEN NULL "
         "       WHEN g % 4 = 0 THEN 'ERROR_code_' || g::TEXT "
         "       WHEN g % 4 = 1 THEN 'WARN_msg_' || g::TEXT "
         "       WHEN g % 4 = 2 THEN 'info_log_' || g::TEXT "
         "       ELSE 'DEBUG_trace_' || g::TEXT END "
         "FROM generate_series(1, 2200) AS g");
  ExecOk(sess, "ANALYZE docs");

  // 1. Prepared statement `$1` pattern re-binding across `LIKE`, `ILIKE`, `~`,
  //    and `!~*` verifies 1-slot pattern caches invalidate cleanly on `$1` change.
  {
    ASSERT_TRUE(sess.Parse("p_like",
                           "SELECT COUNT(*) FROM docs WHERE body ILIKE $1", {})
                    .ok());

    auto run_like_param = [&](const std::string& pat) -> int64_t {
      EXPECT_TRUE(sess.BindText("port_like", "p_like", {pat}).ok());
      auto res = sess.ExecutePortal("port_like", 0);
      EXPECT_TRUE(res.ok()) << res.status().message();
      EXPECT_TRUE(sess.ClosePortal("port_like").ok());
      return (res.ok() && !res.value().rows.empty())
                 ? res.value().rows[0][0].GetInt8()
                 : -1;
    };

    const int64_t err_cnt = run_like_param("error_%");
    const int64_t warn_cnt = run_like_param("%_msg_%");
    const int64_t suffix_cnt = run_like_param("%\\_104");
    EXPECT_GT(err_cnt, 400);
    EXPECT_GT(warn_cnt, 400);
    EXPECT_GT(suffix_cnt, 0);
    EXPECT_NE(err_cnt, suffix_cnt);

    ASSERT_TRUE(
        sess.Parse("p_rx", "SELECT COUNT(*) FROM docs WHERE body ~ $1", {})
            .ok());

    auto run_rx_param = [&](const std::string& pat) -> int64_t {
      EXPECT_TRUE(sess.BindText("port_rx", "p_rx", {pat}).ok());
      auto res = sess.ExecutePortal("port_rx", 0);
      EXPECT_TRUE(res.ok()) << res.status().message();
      EXPECT_TRUE(sess.ClosePortal("port_rx").ok());
      return (res.ok() && !res.value().rows.empty())
                 ? res.value().rows[0][0].GetInt8()
                 : -1;
    };

    const int64_t r1 = run_rx_param("^ERROR_code_[0-9]+$");
    const int64_t r2 = run_rx_param("^DEBUG_trace_[0-9]*3$");
    EXPECT_EQ(r1, err_cnt);
    EXPECT_GT(r2, 0);
    EXPECT_LT(r2, r1);
  }

  // 2. Parallel (`DOP=4`) vs Sequential (`DOP=0`) exact parity across fused
  //    `SeqScan` `LIKE`/`RE2` filter, `HashAgg` `FILTER`, and `Projection`.
  {
    const std::string par_sql =
        "SELECT cat, "
        "       COUNT(*) FILTER (WHERE body LIKE 'ERROR_%'), "
        "       COUNT(*) FILTER (WHERE body ~* '^(warn|info)_'), "
        "       COUNT(*) "
        "FROM docs "
        "WHERE body IS NOT NULL AND body !~ '^DEBUG_trace_[13579]$' "
        "GROUP BY cat ORDER BY cat";

    ExecOk(sess, "SET max_parallel_workers_per_gather = 0");
    auto seq_res = ExecQuery(sess, par_sql);

    ExecOk(sess, "SET max_parallel_workers_per_gather = 4");
    auto par_res = ExecQuery(sess, par_sql);

    EXPECT_EQ(RowsToText(par_res.rows), RowsToText(seq_res.rows));
  }

  // 3. Streaming portal (`ExecutePortal` with `max_rows = 25`) + early
  //    `ClosePortal` over stateful `LIKE` + `RE2` filter & projection.
  {
    const std::string stream_sql =
        "SELECT id, regexp_replace(body, '_[0-9]+$', '_#') "
        "FROM docs WHERE body LIKE 'ERROR_%' AND body ~ '[02468]$' "
        "ORDER BY id";
    ASSERT_TRUE(sess.Parse("p_stream", stream_sql, {}).ok());
    ASSERT_TRUE(sess.BindText("port_stream", "p_stream", {}).ok());

    auto p1 = sess.ExecutePortal("port_stream", /*max_rows=*/25);
    ASSERT_TRUE(p1.ok()) << p1.status().message();
    EXPECT_TRUE(p1.value().suspended);
    EXPECT_EQ(p1.value().rows.size(), 25u);

    auto p2 = sess.ExecutePortal("port_stream", /*max_rows=*/25);
    ASSERT_TRUE(p2.ok()) << p2.status().message();
    EXPECT_TRUE(p2.value().suspended);
    EXPECT_EQ(p2.value().rows.size(), 25u);

    // Early close before draining remaining rows releases all operator states
    // cleanly with zero memory leaks.
    ASSERT_TRUE(sess.ClosePortal("port_stream").ok());
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
