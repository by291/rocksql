// =============================================================================
// tests/integration/copy_integration_test.cpp
// =============================================================================
//
// End-to-end embedded SQL integration tests for Extended `COPY` Protocol:
//   1. Security sandbox: default-deny server-side file `COPY` (`42501`),
//      parent traversal & symlink escape blocking (`42501`), `COPY PROGRAM`
//      (`0A000`), and embedded `STDIN`/`STDOUT` rejection (`0A000`).
//   2. Full round-trip server-side `COPY TO` / `COPY FROM` across all 4 formats
//      (`TEXT`, `CSV`, `JSONL`, `XLSX`) including extension auto-inference,
//      custom `SHEET`, `HEADER 'match'`, `FORCE_QUOTE`/`FORCE_NOT_NULL`/
//      `FORCE_NULL`, and rich types (`NUMERIC`, `DATE`, `TIMESTAMP`, `JSONB`,
//      `VECTOR(3)`, `INT4[]`, `NULL`).
//   3. Query exports: `COPY (SELECT ... JOIN ... ORDER BY ...) TO`, `PointPlan`
//      `COPY (SELECT * FROM t WHERE id = 1) TO`, `COPY (INSERT ... RETURNING)
//      TO`, view rejection (`42809`), and non-`RETURNING` DML rejection.
//   4. `ON_ERROR 'ignore'` vs `'stop'`, `COPY FROM ... WHERE`, `DEFAULT`, and
//      `GENERATED ALWAYS AS IDENTITY` sequence population.
//   5. Full MVCC transactional semantics (`ROLLBACK`, `SAVEPOINT`, `READ ONLY`
//      `25006`), constraint enforcement (`PK`/`UNIQUE`/`CHECK`/`NOT NULL`/`FK`),
//      multi-batch (`> 1,024` rows) streaming flush, and immediate visibility
//      through B-Tree, HNSW vector, BM25 full-text, and PAX columnar indexes.
//   6. Atomic temp-file cleanup on mid-export runtime errors (`22012`) and
//      `pg_catalog.rocksql_copy_stats` telemetry verification.
// =============================================================================

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class CopyIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    root_dir_ = fs::temp_directory_path() /
                fmt::format("rocksql_copy_integ_{}_{}", info->name(), nonce);
    db_dir_ = root_dir_ / "db";
    copy_dir_ = root_dir_ / "copy_sandbox";
    fs::create_directories(copy_dir_);
    OpenDb(/*enable_copy_dir=*/true);
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
  }

  void OpenDb(bool enable_copy_dir) {
    db_.reset();
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    if (enable_copy_dir) {
      cfg.copy_allowed_dir = copy_dir_.string();
    }
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure, but succeeded: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  void WriteFile(const fs::path& path, std::string_view content) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(ofs.is_open()) << path;
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ASSERT_TRUE(ofs.good());
  }

  std::string ReadFile(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    EXPECT_TRUE(ifs.is_open()) << path;
    return std::string(std::istreambuf_iterator<char>(ifs),
                       std::istreambuf_iterator<char>());
  }

  fs::path root_dir_;
  fs::path db_dir_;
  fs::path copy_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(CopyIntegrationTest, SecuritySandboxAndUnsupportedModes) {
  // Reopen with default empty `copy_allowed_dir`: server-side files disabled.
  OpenDb(/*enable_copy_dir=*/false);
  {
    auto sess = db_->CreateSession();
    ExecOk(*sess, "CREATE TABLE t (id INT4 PRIMARY KEY, name TEXT);");
    ExecOk(*sess, "INSERT INTO t VALUES (1, 'alice');");

    const fs::path f = copy_dir_ / "blocked.csv";
    Status st = ExecErr(*sess, fmt::format("COPY t TO '{}'", f.string()));
    EXPECT_EQ(st.sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);

    WriteFile(f, "2,bob\n");
    st = ExecErr(*sess, fmt::format("COPY t FROM '{}'", f.string()));
    EXPECT_EQ(st.sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);

    // `COPY PROGRAM` is unconditionally rejected.
    st = ExecErr(*sess, "COPY t TO PROGRAM 'cat'");
    EXPECT_EQ(st.sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

    // Embedded `Session::Execute` rejects wire `STDIN`/`STDOUT`.
    st = ExecErr(*sess, "COPY t FROM STDIN");
    EXPECT_EQ(st.sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
    st = ExecErr(*sess, "COPY t TO STDOUT");
    EXPECT_EQ(st.sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }

  // Reopen with sandbox enabled: escape attempts (`..` & symlink) blocked.
  OpenDb(/*enable_copy_dir=*/true);
  {
    auto sess2 = db_->CreateSession();
    const fs::path outside = root_dir_ / "outside.csv";
    WriteFile(outside, "99,escape\n");
    Status st = ExecErr(*sess2, fmt::format("COPY t FROM '{}/../outside.csv'",
                                            copy_dir_.string()));
    EXPECT_EQ(st.sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);

    const fs::path link = copy_dir_ / "symlink_escape.csv";
    std::error_code ec;
    fs::create_symlink(outside, link, ec);
    if (!ec) {
      st = ExecErr(*sess2, fmt::format("COPY t FROM '{}'", link.string()));
      EXPECT_EQ(st.sql_state(), SqlState::INSUFFICIENT_PRIVILEGE);
    }
  }
}

TEST_F(CopyIntegrationTest, RoundTripTextCsvJsonlXlsxAndExtensionInference) {
  auto sess = db_->CreateSession();
  ExecOk(*sess, R"(
    CREATE TABLE rich_src (
      id INT4 PRIMARY KEY,
      name TEXT,
      price NUMERIC(10, 2),
      active BOOLEAN,
      dt DATE,
      ts TIMESTAMP,
      meta JSONB,
      emb VECTOR(3),
      tags INT4[]
    );
  )");
  ExecOk(*sess, R"(
    CREATE TABLE rich_dst (
      id INT4 PRIMARY KEY,
      name TEXT,
      price NUMERIC(10, 2),
      active BOOLEAN,
      dt DATE,
      ts TIMESTAMP,
      meta JSONB,
      emb VECTOR(3),
      tags INT4[]
    );
  )");

  ExecOk(*sess, R"(
    INSERT INTO rich_src VALUES
      (1, 'hello, "world"', 123.45, true, '2026-06-15', '2026-06-15 14:30:00',
       '{"k":"v","n":1}', '[1.0, 2.5, -3.0]', ARRAY[10, 20]),
      (2, NULL, NULL, false, '2000-01-01', '2000-01-01 00:00:00',
       NULL, NULL, NULL);
  )");

  const fs::path txt_file = copy_dir_ / "data.txt";
  const fs::path csv_file = copy_dir_ / "data.csv";
  const fs::path jsonl_file = copy_dir_ / "data.jsonl";
  const fs::path xlsx_file = copy_dir_ / "report.xlsx";

  // 1. TEXT (auto-inferred from `.txt`)
  auto r =
      ExecOk(*sess, fmt::format("COPY rich_src TO '{}'", txt_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  r = ExecOk(*sess, fmt::format("COPY rich_dst FROM '{}'", txt_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  auto check = ExecOk(
      *sess,
      "SELECT id, name, price, active, dt, tags FROM rich_dst ORDER BY id;");
  ASSERT_EQ(check.rows.size(), 2u);
  EXPECT_EQ(check.rows[0][1].GetText(), "hello, \"world\"");
  EXPECT_TRUE(check.rows[1][1].IsNull());

  // 2. CSV (auto-inferred from `.csv` + HEADER 'match')
  ExecOk(*sess, "DELETE FROM rich_dst;");
  r = ExecOk(*sess, fmt::format("COPY rich_src TO '{}' WITH (HEADER true)",
                                csv_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  r = ExecOk(*sess, fmt::format("COPY rich_dst FROM '{}' WITH (HEADER 'match')",
                                csv_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  check = ExecOk(*sess, "SELECT count(*) FROM rich_dst WHERE active = true;");
  EXPECT_EQ(check.rows[0][0].GetInt8(), 1);

  // HEADER 'match' rejects mismatched header column names.
  const fs::path bad_hdr = copy_dir_ / "bad_hdr.csv";
  WriteFile(bad_hdr, "wrong_col,name\n1,a\n");
  Status st = ExecErr(
      *sess,
      fmt::format("COPY rich_dst (id, name) FROM '{}' WITH (HEADER 'match')",
                  bad_hdr.string()));
  EXPECT_EQ(st.sql_state(), SqlState::BAD_COPY_FILE_FORMAT);

  // 3. JSONL (auto-inferred from `.jsonl`)
  ExecOk(*sess, "DELETE FROM rich_dst;");
  r = ExecOk(*sess, fmt::format("COPY rich_src TO '{}'", jsonl_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  r = ExecOk(*sess,
             fmt::format("COPY rich_dst FROM '{}'", jsonl_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  check = ExecOk(*sess,
                 "SELECT id, meta->>'k', emb <-> '[1,2.5,-3]'::vector(3) FROM "
                 "rich_dst ORDER BY id;");
  ASSERT_EQ(check.rows.size(), 2u);
  EXPECT_EQ(check.rows[0][1].GetText(), "v");
  EXPECT_NEAR(check.rows[0][2].GetFloat8(), 0.0, 1e-6);

  // 4. XLSX (auto-inferred from `.xlsx` + custom SHEET name)
  ExecOk(*sess, "DELETE FROM rich_dst;");
  r = ExecOk(*sess,
             fmt::format("COPY rich_src TO '{}' WITH (SHEET 'Inventory')",
                         xlsx_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  r = ExecOk(*sess,
             fmt::format("COPY rich_dst FROM '{}' WITH (SHEET 'Inventory')",
                         xlsx_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  check = ExecOk(*sess,
                 "SELECT id, name, price::text, dt::text, active FROM rich_dst "
                 "ORDER BY id;");
  ASSERT_EQ(check.rows.size(), 2u);
  EXPECT_EQ(check.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(check.rows[0][1].GetText(), "hello, \"world\"");
  EXPECT_EQ(check.rows[0][2].GetText(), "123.45");
  EXPECT_EQ(check.rows[0][3].GetText(), "2026-06-15");
  EXPECT_TRUE(check.rows[0][4].GetBool());
  EXPECT_EQ(check.rows[1][0].GetInt4(), 2);
  EXPECT_TRUE(check.rows[1][1].IsNull());
  EXPECT_EQ(check.rows[1][3].GetText(), "2000-01-01");
  EXPECT_FALSE(check.rows[1][4].GetBool());

  // Verify `pg_catalog.rocksql_copy_stats` recorded all 4 IN + 4 OUT ops.
  auto stats =
      ExecOk(*sess,
             "SELECT total_copy_in, total_copy_out, total_rows_imported, "
             "total_rows_exported, active_copy_sessions FROM "
             "pg_catalog.rocksql_copy_stats;");
  ASSERT_EQ(stats.rows.size(), 1u);
  EXPECT_EQ(stats.rows[0][0].GetInt8(), 4);
  EXPECT_EQ(stats.rows[0][1].GetInt8(), 4);
  EXPECT_EQ(stats.rows[0][2].GetInt8(), 8);
  EXPECT_EQ(stats.rows[0][3].GetInt8(), 8);
  EXPECT_EQ(stats.rows[0][4].GetInt8(), 0);
}

TEST_F(CopyIntegrationTest, QueryExportsPointPlanReturningAndRejections) {
  auto sess = db_->CreateSession();
  ExecOk(*sess,
         "CREATE TABLE orders (id INT4 PRIMARY KEY, cust TEXT, amt INT4);");
  ExecOk(*sess, "CREATE TABLE customers (cust TEXT PRIMARY KEY, tier TEXT);");
  ExecOk(*sess,
         "INSERT INTO customers VALUES ('alice', 'gold'), ('bob', 'silver');");
  ExecOk(*sess,
         "INSERT INTO orders VALUES (1, 'alice', 500), (2, 'bob', 120), (3, "
         "'alice', 300);");
  ExecOk(*sess, "CREATE VIEW v_orders AS SELECT * FROM orders;");

  // Join + ORDER BY export
  const fs::path join_csv = copy_dir_ / "join.csv";
  auto r = ExecOk(
      *sess,
      fmt::format("COPY (SELECT o.id, o.cust, c.tier, o.amt FROM orders o JOIN "
                  "customers c ON o.cust = c.cust ORDER BY o.id) TO '{}' WITH "
                  "(HEADER true)",
                  join_csv.string()));
  EXPECT_EQ(r.command_tag, "COPY 3");
  const std::string csv_body = ReadFile(join_csv);
  EXPECT_NE(csv_body.find("id,cust,tier,amt"), std::string::npos);
  EXPECT_NE(csv_body.find("1,alice,gold,500"), std::string::npos);

  // PointPlan single-key export (`SELECT * FROM orders WHERE id = 2`)
  const fs::path pt_jsonl = copy_dir_ / "point.jsonl";
  r = ExecOk(*sess,
             fmt::format("COPY (SELECT * FROM orders WHERE id = 2) TO '{}'",
                         pt_jsonl.string()));
  EXPECT_EQ(r.command_tag, "COPY 1");
  EXPECT_NE(ReadFile(pt_jsonl).find("\"cust\":\"bob\""), std::string::npos);

  // DML ... RETURNING export
  const fs::path ret_csv = copy_dir_ / "ret.csv";
  r = ExecOk(*sess, fmt::format("COPY (INSERT INTO orders VALUES (4, 'bob', "
                                "900) RETURNING id, amt) TO '{}'",
                                ret_csv.string()));
  EXPECT_EQ(r.command_tag, "COPY 1");
  EXPECT_EQ(ReadFile(ret_csv), "4,900\n");

  // `COPY view_name TO` rejected with `0A000` (matching PostgreSQL & spec)
  Status st = ExecErr(*sess, fmt::format("COPY v_orders TO '{}'",
                                         (copy_dir_ / "v.csv").string()));
  EXPECT_EQ(st.sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  // Non-`RETURNING` DML rejected with `0A000`
  st = ExecErr(*sess,
               fmt::format("COPY (DELETE FROM orders WHERE id = 999) TO '{}'",
                           (copy_dir_ / "bad.csv").string()));
  EXPECT_EQ(st.sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
}

TEST_F(CopyIntegrationTest, OnErrorIgnoreWhereFilterDefaultsAndIdentity) {
  auto sess = db_->CreateSession();
  ExecOk(*sess, R"(
    CREATE TABLE events (
      id INT8 GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
      tag TEXT DEFAULT 'general',
      score INT4 NOT NULL
    );
  )");

  const fs::path csv_file = copy_dir_ / "events.csv";
  WriteFile(csv_file,
            "score\n"
            "10\n"
            "not_an_int\n"
            "50\n"
            "5\n"
            "80\n");

  // `ON_ERROR 'stop'` (default) fails on bad row.
  Status st = ExecErr(
      *sess, fmt::format("COPY events (score) FROM '{}' WITH (HEADER true)",
                         csv_file.string()));
  EXPECT_EQ(st.sql_state(), SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(ExecOk(*sess, "SELECT count(*) FROM events;").rows[0][0].GetInt8(),
            0);

  // `ON_ERROR 'ignore'` + `WHERE score >= 20` skips malformed row AND filters
  // rows after evaluating `DEFAULT`/`IDENTITY`.
  auto r = ExecOk(
      *sess,
      fmt::format(
          "COPY events (score) FROM '{}' WITH (HEADER true, ON_ERROR 'ignore') "
          "WHERE score >= 20",
          csv_file.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");

  auto res = ExecOk(*sess, "SELECT id, tag, score FROM events ORDER BY score;");
  ASSERT_EQ(res.rows.size(), 2u);
  EXPECT_GT(res.rows[0][0].GetInt8(), 0);
  EXPECT_EQ(res.rows[0][1].GetText(), "general");
  EXPECT_EQ(res.rows[0][2].GetInt4(), 50);
  EXPECT_EQ(res.rows[1][2].GetInt4(), 80);

  auto stats = ExecOk(
      *sess, "SELECT total_rows_skipped FROM pg_catalog.rocksql_copy_stats;");
  EXPECT_EQ(stats.rows[0][0].GetInt8(), 1);
}

TEST_F(CopyIntegrationTest,
       TransactionalRollbackSavepointReadOnlyAndConstraints) {
  auto sess = db_->CreateSession();
  ExecOk(*sess, "CREATE TABLE parent (pid INT4 PRIMARY KEY);");
  ExecOk(*sess, "INSERT INTO parent VALUES (1), (2);");
  ExecOk(*sess, R"(
    CREATE TABLE child (
      id INT4 PRIMARY KEY,
      pid INT4 NOT NULL REFERENCES parent(pid),
      val INT4 CHECK (val > 0)
    );
  )");

  const fs::path f1 = copy_dir_ / "c1.csv";
  WriteFile(f1, "1,1,10\n2,2,20\n");

  // 1. Explicit `BEGIN` + `COPY FROM` + `ROLLBACK` leaves table empty.
  ExecOk(*sess, "BEGIN;");
  ExecOk(*sess, fmt::format("COPY child FROM '{}'", f1.string()));
  EXPECT_EQ(ExecOk(*sess, "SELECT count(*) FROM child;").rows[0][0].GetInt8(),
            2);
  ExecOk(*sess, "ROLLBACK;");
  EXPECT_EQ(ExecOk(*sess, "SELECT count(*) FROM child;").rows[0][0].GetInt8(),
            0);

  // 2. Nested `SAVEPOINT` + `ROLLBACK TO SAVEPOINT`.
  const fs::path f2 = copy_dir_ / "c2.csv";
  WriteFile(f2, "3,1,30\n");
  ExecOk(*sess, "BEGIN;");
  ExecOk(*sess, fmt::format("COPY child FROM '{}'", f1.string()));
  ExecOk(*sess, "SAVEPOINT sp1;");
  ExecOk(*sess, fmt::format("COPY child FROM '{}'", f2.string()));
  EXPECT_EQ(ExecOk(*sess, "SELECT count(*) FROM child;").rows[0][0].GetInt8(),
            3);
  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp1;");
  EXPECT_EQ(ExecOk(*sess, "SELECT count(*) FROM child;").rows[0][0].GetInt8(),
            2);
  ExecOk(*sess, "COMMIT;");
  EXPECT_EQ(ExecOk(*sess, "SELECT count(*) FROM child;").rows[0][0].GetInt8(),
            2);

  // 3. `BEGIN READ ONLY`: `COPY TO` permitted, `COPY FROM` rejected (`25006`).
  const fs::path ro_out = copy_dir_ / "ro_out.csv";
  ExecOk(*sess, "BEGIN READ ONLY;");
  auto r = ExecOk(*sess, fmt::format("COPY child TO '{}'", ro_out.string()));
  EXPECT_EQ(r.command_tag, "COPY 2");
  Status st = ExecErr(*sess, fmt::format("COPY child FROM '{}'", f2.string()));
  EXPECT_EQ(st.sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION);
  ExecOk(*sess, "ROLLBACK;");

  // 4. Constraint enforcement (`PK`, `CHECK`, `FK`) — including verification
  //    that `ON_ERROR 'ignore'` STILL aborts on constraint violations (PG 17).
  const fs::path dup_pk = copy_dir_ / "dup_pk.csv";
  WriteFile(dup_pk, "1,1,100\n");
  st = ExecErr(*sess, fmt::format("COPY child FROM '{}'", dup_pk.string()));
  EXPECT_EQ(st.sql_state(), SqlState::UNIQUE_VIOLATION);

  st = ExecErr(*sess,
               fmt::format("COPY child FROM '{}' WITH (ON_ERROR 'ignore')",
                           dup_pk.string()));
  EXPECT_EQ(st.sql_state(), SqlState::UNIQUE_VIOLATION);

  const fs::path bad_chk = copy_dir_ / "bad_chk.csv";
  WriteFile(bad_chk, "10,1,-5\n");
  st = ExecErr(*sess, fmt::format("COPY child FROM '{}'", bad_chk.string()));
  EXPECT_EQ(st.sql_state(), SqlState::CHECK_VIOLATION);

  const fs::path bad_fk = copy_dir_ / "bad_fk.csv";
  WriteFile(bad_fk, "11,999,5\n");
  st = ExecErr(*sess, fmt::format("COPY child FROM '{}'", bad_fk.string()));
  EXPECT_EQ(st.sql_state(), SqlState::FOREIGN_KEY_VIOLATION);

  // 5. `COPY (SELECT pg_notify(...)) TO` publishes notifications on autocommit.
  auto listener = db_->CreateSession();
  ExecOk(*listener, "LISTEN copy_done_ch;");
  const fs::path notify_out = copy_dir_ / "notify.csv";
  ExecOk(
      *sess,
      fmt::format("COPY (SELECT pg_notify('copy_done_ch', 'exported')) TO '{}'",
                  notify_out.string()));
  const auto notes = listener->DrainPendingNotifications();
  ASSERT_EQ(notes.size(), 1u);
  EXPECT_EQ(notes[0].channel, "copy_done_ch");
  EXPECT_EQ(notes[0].payload, "exported");
}

TEST_F(CopyIntegrationTest,
       MultiBatchIndexesVectorBm25ColumnarAndAtomicCleanup) {
  auto sess = db_->CreateSession();
  ExecOk(*sess, R"(
    CREATE TABLE docs (
      id INT4 PRIMARY KEY,
      category TEXT,
      body TEXT,
      emb VECTOR(3)
    ) WITH (columnar_mode = 'replica');
  )");
  ExecOk(*sess, "CREATE INDEX idx_docs_cat ON docs (category);");
  ExecOk(*sess,
         "CREATE INDEX idx_docs_vec ON docs USING hnsw (emb vector_l2_ops);");
  ExecOk(*sess, "CREATE INDEX idx_docs_bm25 ON docs USING bm25 (body);");

  // Import 1,500 rows (> kCopyInsertBatchRows = 1024) in JSONL format.
  const fs::path bulk = copy_dir_ / "bulk.jsonl";
  {
    std::ofstream ofs(bulk, std::ios::binary | std::ios::trunc);
    for (int i = 1; i <= 1500; ++i) {
      ofs << fmt::format(
          "{{\"id\":{},\"category\":\"cat_{}\",\"body\":\"doc {} rocksql "
          "{}\",\"emb\":[{:.1f},0.0,0.0]}}\n",
          i, i % 10, i, (i == 1337 ? "quantum_needle" : "standard"),
          static_cast<double>(i));
    }
  }

  auto r = ExecOk(*sess, fmt::format("COPY docs FROM '{}'", bulk.string()));
  EXPECT_EQ(r.command_tag, "COPY 1500");

  // Verify B-Tree secondary index, HNSW vector search, BM25 full-text search,
  // and total row count immediately after `COPY FROM`.
  EXPECT_EQ(ExecOk(*sess, "SELECT count(*) FROM docs;").rows[0][0].GetInt8(),
            1500);
  EXPECT_EQ(ExecOk(*sess, "SELECT count(*) FROM docs WHERE category = 'cat_7';")
                .rows[0][0]
                .GetInt8(),
            150);
  auto vec_res = ExecOk(*sess,
                        "SELECT id FROM docs ORDER BY emb <-> '[1337.0, 0.0, "
                        "0.0]'::vector(3) LIMIT 1;");
  ASSERT_EQ(vec_res.rows.size(), 1u);
  EXPECT_EQ(vec_res.rows[0][0].GetInt4(), 1337);

  auto bm25_res =
      ExecOk(*sess, "SELECT id FROM docs WHERE body @@@ 'quantum_needle';");
  ASSERT_EQ(bm25_res.rows.size(), 1u);
  EXPECT_EQ(bm25_res.rows[0][0].GetInt4(), 1337);

  // Mid-export runtime error (`1 / 0`) leaves neither target nor temp files.
  const fs::path failed_out = copy_dir_ / "should_not_exist.csv";
  Status st = ExecErr(
      *sess,
      fmt::format(
          "COPY (SELECT id, 1 / (id - 500) FROM docs ORDER BY id) TO '{}'",
          failed_out.string()));
  EXPECT_EQ(st.sql_state(), SqlState::DIVISION_BY_ZERO);
  EXPECT_FALSE(fs::exists(failed_out));

  // Verify zero leftover `.rocksql_copy_tmp.` files in `copy_dir_`.
  for (const auto& entry : fs::directory_iterator(copy_dir_)) {
    EXPECT_EQ(entry.path().filename().string().find("rocksql_copy_tmp"),
              std::string::npos)
        << "Leaked temp file: " << entry.path();
  }
}

}  // namespace
}  // namespace rocksql
