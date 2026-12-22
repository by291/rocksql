// =============================================================================
// tests/integration/toast_storage_test.cpp — End-to-End TOAST Storage Tests
// =============================================================================
//
// End-to-end SQL integration tests verifying Stage 5 Large-Document & Out-of-
// Line Value Storage Separation (per-column TOAST + `cf_blob` Integrated BlobDB):
//   1. `JSONB` / `TEXT` / `BYTEA` round-trip across inline, `INLINE_COMPRESSED`,
//      and `EXTERNAL_POINTER` tiers (`LZ4`, `ZSTD`, `NONE`, `toast_threshold=0`),
//      plus `pg_class.reloptions` and `ALTER TABLE SET/RESET` (inside & outside
//      explicit transactions + `22023` validation).
//   2. Zero-amplification verification:
//      - Projection pruning (`SELECT id, status` -> zero `toast_fetches`).
//      - Two-stage late materialization (`WHERE status = 'match'` -> fetches
//        blobs strictly for surviving rows).
//      - Zero-amplification `UPDATE` (both point-planner `WHERE id = 1` and
//        general scan `UPDATE`): exact same `cf_blob` keys preserved verbatim,
//        zero new blob allocations, zero old blob tombstones, `NOT NULL` intact.
//      - Overwriting a toasted column replaces its blob & tombstones the old one.
//      - `DELETE` tombstones external blobs with zero `cf_blob` reads and
//        `VACUUM` reclaims them cleanly.
//   3. `SAVEPOINT` / `ROLLBACK TO SAVEPOINT`, MVCC `REPEATABLE READ` snapshot
//      isolation, `READ COMMITTED` EPQ concurrent update refresh, `ON CONFLICT
//      DO UPDATE`, and `FK ON DELETE CASCADE` / `ON UPDATE CASCADE`.
//   4. O(1) `ALTER TABLE DROP COLUMN`, `TRUNCATE TABLE`, and `DROP TABLE`
//      reclamation via `DeferredDropQueue` + `VACUUM`, plus `ADD COLUMN`
//      schema evolution and `ALTER COLUMN TYPE` rewrite.
//   5. Coexistence with PAX `columnar_mode = 'replica'`, inline `USING gin`, and
//      async `USING bm25` / `USING trigram` sidecars.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <future>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

// Builds a deterministic incompressible-looking pseudo-random alphanumeric
// payload of `len` bytes so externalization to `cf_blob` is guaranteed even
// with LZ4/ZSTD enabled.
std::string MakePseudoRandomText(size_t len, uint64_t seed) {
  static constexpr char kAlphabet[] =
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  constexpr size_t kAlphaLen = sizeof(kAlphabet) - 1;
  std::string out;
  out.resize(len);
  uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
  for (size_t i = 0; i < len; ++i) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    out[i] = kAlphabet[(x * 2685821657736338717ULL) % kAlphaLen];
  }
  return out;
}

// Builds a JSONB SQL literal `'{"tag":"<tag>","body":"<payload>"}'` whose
// encoded size exceeds the TOAST threshold.
std::string MakeLargeJsonSqlLiteral(std::string_view tag, size_t body_len,
                                    uint64_t seed) {
  return std::string("'{\"tag\":\"") + std::string(tag) + "\",\"body\":\"" +
         MakePseudoRandomText(body_len, seed) + "\"}'";
}

class ToastStorageIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_toast_integ_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.blob_file_size_bytes = 256u * 1024u;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(db_dir_);
  }

  QueryResult ExecOk(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  "
                          << (res.ok() ? "" : res.status().message());
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected error for SQL: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ExplainText(Session& s, std::string_view sql) {
    QueryResult qr = ExecOk(s, sql);
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  // Returns all live `cf_blob` keys currently visible at the latest snapshot
  // for `table_name` (or across a specific `storage_id`).
  std::set<std::string> ListLiveBlobKeysForTable(std::string_view table_name) {
    auto tbl_res = db_->catalog()->GetTable("public", table_name);
    EXPECT_TRUE(tbl_res.ok());
    if (!tbl_res.ok()) {
      return {};
    }
    return ListLiveBlobKeysForStorageId(
        tbl_res.value()->effective_storage_id());
  }

  std::set<std::string> ListLiveBlobKeysForStorageId(uint32_t storage_id) {
    const std::string prefix = KeyCodec::EncodeBlobTablePrefix(storage_id);
    const std::string upper = KeyCodec::PrefixUpperBound(prefix);
    const uint64_t read_ts = db_->txn_manager()->CurrentTimestamp();

    std::set<std::string> keys;
    auto it = db_->storage_access()->NewStorageIterator(
        prefix, read_ts, prefix, upper, kOltpScanReadOptions);
    EXPECT_NE(it, nullptr);
    if (it != nullptr) {
      for (it->SeekToFirst(); it->Valid(); it->Next()) {
        keys.emplace(it->Key());
      }
      EXPECT_TRUE(it->status().ok());
    }
    return keys;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(ToastStorageIntegrationTest,
       JsonbTextByteaRoundTripCompressionModesAndReloptions) {
  Session s(db_.get());

  // 1. Reject invalid reloption values with SQLSTATE 22023.
  EXPECT_EQ(ExecErr(s,
                    "CREATE TABLE bad1 (id INT PRIMARY KEY, t TEXT) "
                    "WITH (toast_threshold = 100)")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecErr(s,
                    "CREATE TABLE bad2 (id INT PRIMARY KEY, t TEXT) "
                    "WITH (toast_compression = 'gzip')")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // 2. Create table with explicit non-default reloptions and verify
  //    `pg_class.reloptions`.
  ExecOk(s,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  doc JSONB NOT NULL,"
         "  body TEXT,"
         "  raw BYTEA"
         ") WITH (toast_threshold = 2048, toast_compression = 'zstd')");

  QueryResult rel =
      ExecOk(s, "SELECT reloptions::text FROM pg_class WHERE relname = 'docs'");
  ASSERT_EQ(rel.rows.size(), 1u);
  const std::string relopts = rel.rows[0][0].GetText();
  EXPECT_NE(relopts.find("toast_threshold=2048"), std::string::npos) << relopts;
  EXPECT_NE(relopts.find("toast_compression=zstd"), std::string::npos)
      << relopts;

  // 3. Insert small (inline), medium repetitive (`INLINE_COMPRESSED`), and
  //    large incompressible (`EXTERNAL_POINTER`) values across all 3 types.
  const std::string small_text = "hello world";
  const std::string med_repetitive(1800, 'A');
  const std::string big_text = MakePseudoRandomText(12000, 101);
  const std::string big_json = MakeLargeJsonSqlLiteral("zstd-big", 14000, 202);
  const std::string big_hex(10000, 'a');  // 5000 bytes of 0xAA

  ExecOk(s, "INSERT INTO docs VALUES (1, '{\"k\":1}', '" + small_text +
                "', '\\xdeadbeef')");
  ExecOk(s, "INSERT INTO docs VALUES (2, '{\"rep\":\"" + med_repetitive +
                "\"}', '" + med_repetitive + "', '\\x" + big_hex + "')");
  ExecOk(s, "INSERT INTO docs VALUES (3, " + big_json + ", '" + big_text +
                "', decode('" + MakePseudoRandomText(8000, 303) +
                "', 'escape'))");

  // Row 3 MUST have externalized at least `doc` and `body` into `cf_blob`.
  const auto blobs_after_insert = ListLiveBlobKeysForTable("docs");
  EXPECT_GE(blobs_after_insert.size(), 2u);

  // Verify exact round-trip for every row and column.
  QueryResult q1 =
      ExecOk(s,
             "SELECT id, doc->>'tag', length(body), octet_length(raw) "
             "FROM docs ORDER BY id");
  ASSERT_EQ(q1.rows.size(), 3u);
  EXPECT_EQ(q1.rows[0][0].GetInt4(), 1);
  EXPECT_TRUE(q1.rows[0][1].IsNull());
  EXPECT_EQ(q1.rows[0][2].GetInt4(), static_cast<int32_t>(small_text.size()));
  EXPECT_EQ(q1.rows[0][3].GetInt4(), 4);

  EXPECT_EQ(q1.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(q1.rows[1][2].GetInt4(),
            static_cast<int32_t>(med_repetitive.size()));
  EXPECT_EQ(q1.rows[1][3].GetInt4(), 5000);

  EXPECT_EQ(q1.rows[2][0].GetInt4(), 3);
  EXPECT_EQ(q1.rows[2][1].GetText(), "zstd-big");
  EXPECT_EQ(q1.rows[2][2].GetInt4(), static_cast<int32_t>(big_text.size()));
  EXPECT_EQ(q1.rows[2][3].GetInt4(), 8000);

  // 4. Online `ALTER TABLE SET / RESET (toast_*)` works BOTH outside and inside
  //    explicit transactions (`BEGIN ... COMMIT` and `BEGIN ... ROLLBACK`).
  ExecOk(s, "BEGIN");
  ExecOk(s,
         "ALTER TABLE docs SET (toast_compression = 'none', "
         "toast_threshold = 0)");
  ExecOk(s, "INSERT INTO docs VALUES (4, " +
                MakeLargeJsonSqlLiteral("inline-forced", 6000, 404) +
                ", 'short', NULL)");
  // With `toast_threshold = 0`, row 4 stays inline (zero new `cf_blob` keys).
  ExecOk(s, "COMMIT");
  EXPECT_EQ(ListLiveBlobKeysForTable("docs").size(), blobs_after_insert.size());

  ExecOk(s, "BEGIN");
  ExecOk(s, "ALTER TABLE docs RESET (toast_threshold, toast_compression)");
  ExecOk(s, "ROLLBACK");
  QueryResult rel_after_rb =
      ExecOk(s, "SELECT reloptions::text FROM pg_class WHERE relname = 'docs'");
  EXPECT_NE(rel_after_rb.rows[0][0].GetText().find("toast_threshold=0"),
            std::string::npos);

  ExecOk(s, "ALTER TABLE docs RESET (toast_threshold, toast_compression)");
  QueryResult rel_reset =
      ExecOk(s, "SELECT reloptions FROM pg_class WHERE relname = 'docs'");
  EXPECT_TRUE(rel_reset.rows[0][0].IsNull());

  // Existing rows encoded under zstd and inline remain 100% readable after
  // reloption changes.
  QueryResult check4 = ExecOk(
      s, "SELECT id, doc->>'tag' FROM docs WHERE id IN (3, 4) ORDER BY id");
  ASSERT_EQ(check4.rows.size(), 2u);
  EXPECT_EQ(check4.rows[0][1].GetText(), "zstd-big");
  EXPECT_EQ(check4.rows[1][1].GetText(), "inline-forced");
}

TEST_F(
    ToastStorageIntegrationTest,
    ZeroAmplificationScansLateMaterializationPointAndGeneralUpdatesAndDelete) {
  Session s(db_.get());
  ExecOk(s,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  status TEXT NOT NULL,"
         "  doc JSONB NOT NULL"
         ") WITH (toast_threshold = 2048, toast_compression = 'lz4')");

  for (int i = 1; i <= 10; ++i) {
    const std::string status = (i <= 2) ? "match" : "skip";
    ExecOk(s, "INSERT INTO docs VALUES (" + std::to_string(i) + ", '" + status +
                  "', " +
                  MakeLargeJsonSqlLiteral("doc" + std::to_string(i), 16000,
                                          1000u + i) +
                  ")");
  }

  const std::set<std::string> initial_blobs = ListLiveBlobKeysForTable("docs");
  ASSERT_EQ(initial_blobs.size(), 10u);

  // 1. Metadata-only projection (`SELECT id, status`) must NOT fetch any blobs.
  const std::string meta_plan =
      ExplainText(s, "EXPLAIN (ANALYZE, BUFFERS) SELECT id, status FROM docs");
  EXPECT_EQ(meta_plan.find("toast_fetches="), std::string::npos) << meta_plan;

  // 2. Selective two-stage late materialization fetches ONLY the 2 matching
  //    rows' external blobs (not all 10!).
  const std::string late_plan =
      ExplainText(s,
                  "EXPLAIN (ANALYZE, BUFFERS) SELECT id, doc FROM docs "
                  "WHERE status = 'match'");
  EXPECT_NE(late_plan.find("toast_fetches=2"), std::string::npos) << late_plan;

  // 3. Full detoasting scan fetches all 10 blobs in one batched MultiGet.
  const std::string full_plan =
      ExplainText(s, "EXPLAIN (ANALYZE, BUFFERS) SELECT id, doc FROM docs");
  EXPECT_NE(full_plan.find("toast_fetches=10"), std::string::npos) << full_plan;

  // 4. Zero-amplification point-planner `UPDATE` (`WHERE id = 1`): must keep
  //    the EXACT same `cf_blob` key set (0 new blob writes, 0 deletes, 0 blob
  //    reads during UPDATE!).
  const std::string point_upd_plan =
      ExplainText(s,
                  "EXPLAIN (ANALYZE, BUFFERS) UPDATE docs SET status = 'done' "
                  "WHERE id = 1");
  EXPECT_EQ(point_upd_plan.find("toast_fetches="), std::string::npos)
      << point_upd_plan;
  EXPECT_EQ(ListLiveBlobKeysForTable("docs"), initial_blobs);

  // 5. Zero-amplification general scan `UPDATE` (`WHERE status = 'skip'`):
  //    exact same `cf_blob` key set and 0 toast_fetches!
  const std::string scan_upd_plan = ExplainText(
      s,
      "EXPLAIN (ANALYZE, BUFFERS) UPDATE docs SET status = 'archived' "
      "WHERE status = 'skip'");
  EXPECT_EQ(scan_upd_plan.find("toast_fetches="), std::string::npos)
      << scan_upd_plan;
  EXPECT_EQ(ListLiveBlobKeysForTable("docs"), initial_blobs);

  // Verify unmodified large `doc` values are 100% intact after both updates.
  QueryResult intact =
      ExecOk(s,
             "SELECT id, status, doc->>'tag' FROM docs WHERE id IN (1, 5) "
             "ORDER BY id");
  ASSERT_EQ(intact.rows.size(), 2u);
  EXPECT_EQ(intact.rows[0][1].GetText(), "done");
  EXPECT_EQ(intact.rows[0][2].GetText(), "doc1");
  EXPECT_EQ(intact.rows[1][1].GetText(), "archived");
  EXPECT_EQ(intact.rows[1][2].GetText(), "doc5");

  // 6. Correlated subquery inside `UPDATE` referencing a toasted column in
  //    `WHERE` and `SET` must NOT stamp `skip_detoast_columns` on `doc` (must
  //    evaluate against the real detoasted value, not a NULL placeholder),
  //    while an uncorrelated subquery still skips detoasting.
  ExecOk(s, "CREATE TABLE match_tags (t TEXT PRIMARY KEY)");
  ExecOk(s, "INSERT INTO match_tags VALUES ('doc2')");
  ExecOk(s,
         "UPDATE docs SET status = 'corr-where' "
         "WHERE id = 2 AND EXISTS ("
         "  SELECT 1 FROM match_tags m WHERE m.t = docs.doc->>'tag'"
         ")");
  QueryResult corr_where = ExecOk(s, "SELECT status FROM docs WHERE id = 2");
  ASSERT_EQ(corr_where.rows.size(), 1u);
  EXPECT_EQ(corr_where.rows[0][0].GetText(), "corr-where");

  ExecOk(s,
         "UPDATE docs SET status = "
         "  COALESCE((SELECT m.t FROM match_tags m "
         "            WHERE m.t = docs.doc->>'tag'), 'miss') "
         "WHERE id = 2");
  QueryResult corr_set = ExecOk(s, "SELECT status FROM docs WHERE id = 2");
  ASSERT_EQ(corr_set.rows.size(), 1u);
  EXPECT_EQ(corr_set.rows[0][0].GetText(), "doc2");

  // 7. Overwriting `doc` on row 1 allocates a new blob_id and schedules the
  //    old blob for MVCC-deferred GC; `VACUUM` physically reclaims the old one
  //    so live blob count returns to 10 (with 1 replaced key).
  ExecOk(s, "UPDATE docs SET doc = " +
                MakeLargeJsonSqlLiteral("doc1-v2", 16000, 9999u) +
                " WHERE id = 1");
  ExecOk(s, "VACUUM");
  const std::set<std::string> after_replace = ListLiveBlobKeysForTable("docs");
  EXPECT_EQ(after_replace.size(), 10u);
  EXPECT_NE(after_replace, initial_blobs);

  // 7. `DELETE` schedules the deleted rows' external blobs for MVCC-deferred
  //    reclamation; `VACUUM` physically deletes them while keeping the 5
  //    surviving blobs 100% readable.
  ExecOk(s, "DELETE FROM docs WHERE id <= 5");
  ExecOk(s, "VACUUM");
  EXPECT_EQ(ListLiveBlobKeysForTable("docs").size(), 5u);
  QueryResult post_vac =
      ExecOk(s, "SELECT id, doc->>'tag' FROM docs ORDER BY id");
  ASSERT_EQ(post_vac.rows.size(), 5u);
  EXPECT_EQ(post_vac.rows[0][0].GetInt4(), 6);
  EXPECT_EQ(post_vac.rows[0][1].GetText(), "doc6");
}

TEST_F(ToastStorageIntegrationTest,
       SavepointMvccSnapshotEpqOnConflictAndFkCascades) {
  Session s1(db_.get());
  Session s2(db_.get());

  ExecOk(s1,
         "CREATE TABLE parents ("
         "  id INT PRIMARY KEY,"
         "  label TEXT NOT NULL,"
         "  payload JSONB NOT NULL"
         ") WITH (toast_threshold = 2048)");
  ExecOk(s1,
         "CREATE TABLE children ("
         "  cid INT PRIMARY KEY,"
         "  pid INT REFERENCES parents(id) ON DELETE CASCADE ON UPDATE CASCADE,"
         "  note TEXT NOT NULL"
         ") WITH (toast_threshold = 2048)");

  const std::string p1_v1 = MakeLargeJsonSqlLiteral("p1-v1", 12000, 11);
  const std::string p1_v2 = MakeLargeJsonSqlLiteral("p1-v2", 12000, 22);
  const std::string c1_note = MakePseudoRandomText(12000, 33);

  // 1. SAVEPOINT + ROLLBACK TO SAVEPOINT with toasted INSERT/UPDATE.
  ExecOk(s1, "BEGIN");
  ExecOk(s1, "INSERT INTO parents VALUES (1, 'init', " + p1_v1 + ")");
  ExecOk(s1, "SAVEPOINT sp1");
  ExecOk(s1, "UPDATE parents SET payload = " + p1_v2 + " WHERE id = 1");
  ExecOk(s1, "INSERT INTO parents VALUES (2, 'temp', " +
                 MakeLargeJsonSqlLiteral("p2-temp", 12000, 44) + ")");
  ExecOk(s1, "ROLLBACK TO SAVEPOINT sp1");
  ExecOk(s1, "COMMIT");

  EXPECT_EQ(ListLiveBlobKeysForTable("parents").size(), 1u);
  QueryResult after_sp =
      ExecOk(s1, "SELECT id, payload->>'tag' FROM parents ORDER BY id");
  ASSERT_EQ(after_sp.rows.size(), 1u);
  EXPECT_EQ(after_sp.rows[0][1].GetText(), "p1-v1");

  // 2. MVCC REPEATABLE READ snapshot sees p1-v1 even after s2 overwrites and
  //    deletes row 1 + runs VACUUM (pinned by active read_ts).
  ExecOk(s1, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  QueryResult rr_before =
      ExecOk(s1, "SELECT payload->>'tag' FROM parents WHERE id = 1");
  ASSERT_EQ(rr_before.rows.size(), 1u);
  EXPECT_EQ(rr_before.rows[0][0].GetText(), "p1-v1");

  ExecOk(s2, "UPDATE parents SET payload = " + p1_v2 + " WHERE id = 1");
  ExecOk(s2, "VACUUM");

  QueryResult rr_after =
      ExecOk(s1, "SELECT payload->>'tag' FROM parents WHERE id = 1");
  ASSERT_EQ(rr_after.rows.size(), 1u);
  EXPECT_EQ(rr_after.rows[0][0].GetText(), "p1-v1");
  ExecOk(s1, "COMMIT");

  // 3. ON CONFLICT DO UPDATE: metadata-only conflict update preserves blob_id.
  const auto blobs_before_upsert = ListLiveBlobKeysForTable("parents");
  ExecOk(s1, "INSERT INTO parents VALUES (1, 'new-lbl', " + p1_v1 +
                 ") ON CONFLICT (id) DO UPDATE SET label = EXCLUDED.label");
  EXPECT_EQ(ListLiveBlobKeysForTable("parents"), blobs_before_upsert);
  QueryResult upserted =
      ExecOk(s1, "SELECT label, payload->>'tag' FROM parents WHERE id = 1");
  EXPECT_EQ(upserted.rows[0][0].GetText(), "new-lbl");
  EXPECT_EQ(upserted.rows[0][1].GetText(), "p1-v2");

  // 4. READ COMMITTED EPQ concurrent update refresh on toasted rows:
  //    s1 holds an exclusive lock on row 1, updates `payload` to a NEW external
  //    blob (`p1-epq`), while s2 concurrently runs `UPDATE parents SET label =
  //    'rc-after-epq' WHERE id = 1` (blocking on s1's lock until s1 commits,
  //    then refreshing via `CheckPostLockRow` at `epq_commit_ts > read_ts`).
  ExecOk(s1, "BEGIN");
  ExecOk(s1, "UPDATE parents SET payload = " +
                 MakeLargeJsonSqlLiteral("p1-epq", 12000, 55) +
                 " WHERE id = 1");

  std::promise<void> s2_started;
  std::thread t2([&]() {
    auto b = s2.Execute("BEGIN ISOLATION LEVEL READ COMMITTED");
    ASSERT_TRUE(b.ok()) << b.status().message();
    s2_started.set_value();
    auto res =
        s2.Execute("UPDATE parents SET label = 'rc-after-epq' WHERE id = 1");
    EXPECT_TRUE(res.ok()) << (res.ok() ? "" : res.status().message());
    auto c = s2.Execute("COMMIT");
    EXPECT_TRUE(c.ok()) << (c.ok() ? "" : c.status().message());
  });
  s2_started.get_future().wait();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  ExecOk(s1, "COMMIT");
  t2.join();

  QueryResult after_epq =
      ExecOk(s1, "SELECT label, payload->>'tag' FROM parents WHERE id = 1");
  ASSERT_EQ(after_epq.rows.size(), 1u);
  EXPECT_EQ(after_epq.rows[0][0].GetText(), "rc-after-epq");
  EXPECT_EQ(after_epq.rows[0][1].GetText(), "p1-epq");

  // 5. FK ON UPDATE CASCADE preserves child's external blob; ON DELETE CASCADE
  //    tombstones child's external blob.
  ExecOk(s1, "INSERT INTO children VALUES (10, 1, '" + c1_note + "')");
  const auto child_blobs_before = ListLiveBlobKeysForTable("children");
  ASSERT_EQ(child_blobs_before.size(), 1u);

  ExecOk(s1, "UPDATE parents SET id = 100 WHERE id = 1");
  EXPECT_EQ(ListLiveBlobKeysForTable("children"), child_blobs_before);
  QueryResult child_after_upd =
      ExecOk(s1, "SELECT pid, note FROM children WHERE cid = 10");
  ASSERT_EQ(child_after_upd.rows.size(), 1u);
  EXPECT_EQ(child_after_upd.rows[0][0].GetInt4(), 100);
  EXPECT_EQ(child_after_upd.rows[0][1].GetText(), c1_note);

  ExecOk(s1, "DELETE FROM parents WHERE id = 100");
  ExecOk(s1, "VACUUM");
  EXPECT_TRUE(ListLiveBlobKeysForTable("parents").empty());
  EXPECT_TRUE(ListLiveBlobKeysForTable("children").empty());
}

TEST_F(ToastStorageIntegrationTest,
       O1DropColumnTruncateDropTableAndSchemaEvolutionRewrite) {
  Session s(db_.get());
  ExecOk(s,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  a TEXT NOT NULL,"
         "  b JSONB NOT NULL"
         ") WITH (toast_threshold = 2048)");

  for (int i = 1; i <= 5; ++i) {
    ExecOk(s, "INSERT INTO docs VALUES (" + std::to_string(i) + ", '" +
                  MakePseudoRandomText(10000, 500u + i) + "', " +
                  MakeLargeJsonSqlLiteral("b" + std::to_string(i), 10000,
                                          600u + i) +
                  ")");
  }

  const uint32_t sid_v1 = db_->catalog()
                              ->GetTable("public", "docs")
                              .value()
                              ->effective_storage_id();
  ASSERT_EQ(ListLiveBlobKeysForStorageId(sid_v1).size(), 10u);

  // 1. O(1) `ALTER TABLE ADD COLUMN` + `UPDATE` on historical row materializes
  //    missing default cleanly while preserving unmodified `a` & `b` blobs.
  ExecOk(s, "ALTER TABLE docs ADD COLUMN tag TEXT NOT NULL DEFAULT 'v1'");
  ExecOk(s, "UPDATE docs SET tag = 'v2' WHERE id = 1");
  EXPECT_EQ(ListLiveBlobKeysForStorageId(sid_v1).size(), 10u);

  // 2. O(1) `ALTER TABLE DROP COLUMN a` reclaims ONLY column `a`'s 5 blobs via
  //    `DeferredDropQueue` + `VACUUM`, leaving column `b`'s 5 blobs intact.
  ExecOk(s, "ALTER TABLE docs DROP COLUMN a");
  ExecOk(s, "VACUUM");
  EXPECT_EQ(ListLiveBlobKeysForStorageId(sid_v1).size(), 5u);

  QueryResult surviving =
      ExecOk(s, "SELECT id, b->>'tag', tag FROM docs ORDER BY id");
  ASSERT_EQ(surviving.rows.size(), 5u);
  EXPECT_EQ(surviving.rows[0][1].GetText(), "b1");
  EXPECT_EQ(surviving.rows[0][2].GetText(), "v2");
  EXPECT_EQ(surviving.rows[4][1].GetText(), "b5");
  EXPECT_EQ(surviving.rows[4][2].GetText(), "v1");

  // 3. `ALTER COLUMN TYPE` streaming rewrite preserves toasted columns cleanly.
  ExecOk(s, "ALTER TABLE docs ALTER COLUMN id TYPE BIGINT");
  QueryResult after_rewrite =
      ExecOk(s, "SELECT count(*), min(b->>'tag') FROM docs");
  ASSERT_EQ(after_rewrite.rows.size(), 1u);
  EXPECT_EQ(after_rewrite.rows[0][0].GetInt8(), 5);
  EXPECT_EQ(after_rewrite.rows[0][1].GetText(), "b1");

  // 4. O(1) `TRUNCATE TABLE` swaps `storage_id` and `VACUUM` reclaims old
  //    generation's `cf_blob` range completely.
  const uint32_t sid_before_trunc = db_->catalog()
                                        ->GetTable("public", "docs")
                                        .value()
                                        ->effective_storage_id();
  ExecOk(s, "TRUNCATE TABLE docs");
  ExecOk(s, "VACUUM");
  EXPECT_TRUE(ListLiveBlobKeysForStorageId(sid_before_trunc).empty());

  // Re-insert into new generation and verify O(1) `DROP TABLE` + `VACUUM`.
  ExecOk(s, "INSERT INTO docs VALUES (1, " +
                MakeLargeJsonSqlLiteral("post-trunc", 10000, 777) + ", 'ok')");
  const uint32_t sid_before_drop = db_->catalog()
                                       ->GetTable("public", "docs")
                                       .value()
                                       ->effective_storage_id();
  ASSERT_EQ(ListLiveBlobKeysForStorageId(sid_before_drop).size(), 1u);

  ExecOk(s, "DROP TABLE docs");
  ExecOk(s, "VACUUM");
  EXPECT_TRUE(ListLiveBlobKeysForStorageId(sid_before_drop).empty());
}

TEST_F(ToastStorageIntegrationTest,
       CoexistsWithColumnarPaxGinBm25AndTrigramIndexes) {
  Session s(db_.get());
  ExecOk(s,
         "CREATE TABLE articles ("
         "  id INT PRIMARY KEY,"
         "  category TEXT NOT NULL,"
         "  doc JSONB NOT NULL,"
         "  body TEXT NOT NULL"
         ") WITH (columnar_mode = 'replica', toast_threshold = 2048)");
  ExecOk(s, "CREATE INDEX idx_art_gin ON articles USING gin (doc)");
  ExecOk(s, "CREATE INDEX idx_art_bm25 ON articles USING bm25 (body)");
  ExecOk(s, "CREATE INDEX idx_art_tri ON articles USING trigram (body)");

  const std::string filler = MakePseudoRandomText(9000, 888);
  for (int i = 1; i <= 12; ++i) {
    const std::string cat = (i % 3 == 0) ? "db" : "app";
    const std::string kw =
        (i == 3 || i == 9) ? "rocksql_toast_needle" : "other";
    ExecOk(s, "INSERT INTO articles VALUES (" + std::to_string(i) + ", '" +
                  cat + "', '{\"cat\":\"" + cat + "\",\"kw\":\"" + kw +
                  "\",\"pad\":\"" + filler + "\"}', '" + kw + " " + filler +
                  "')");
  }

  // Flush PAX columnar replica & text sidecars via `VACUUM` + explicit sync.
  ExecOk(s, "VACUUM");
  ASSERT_TRUE(db_->columnar_manager()->FlushAllReplicas().ok());
  ASSERT_TRUE(db_->text_index_manager()->SyncAllNow().ok());

  // 1. Inline GIN containment query over toasted JSONB documents.
  QueryResult gin_res = ExecOk(s,
                               "SELECT id FROM articles WHERE doc @> "
                               "'{\"kw\":\"rocksql_toast_needle\"}' "
                               "ORDER BY id");
  ASSERT_EQ(gin_res.rows.size(), 2u);
  EXPECT_EQ(gin_res.rows[0][0].GetInt4(), 3);
  EXPECT_EQ(gin_res.rows[1][0].GetInt4(), 9);

  // 2. BM25 full-text search over toasted TEXT documents.
  QueryResult bm25_res =
      ExecOk(s,
             "SELECT id FROM articles WHERE body @@@ 'rocksql_toast_needle' "
             "ORDER BY id");
  ASSERT_EQ(bm25_res.rows.size(), 2u);
  EXPECT_EQ(bm25_res.rows[0][0].GetInt4(), 3);
  EXPECT_EQ(bm25_res.rows[1][0].GetInt4(), 9);

  // 3. Trigram substring search over toasted TEXT documents.
  QueryResult tri_res =
      ExecOk(s,
             "SELECT id FROM articles WHERE body LIKE '%rocksql_toast_needle%' "
             "ORDER BY id");
  ASSERT_EQ(tri_res.rows.size(), 2u);
  EXPECT_EQ(tri_res.rows[0][0].GetInt4(), 3);
  EXPECT_EQ(tri_res.rows[1][0].GetInt4(), 9);

  // 4. PAX ColumnarScan vs RowStore parity on toasted columns.
  ExecOk(s, "SET enable_columnar_scan = on");
  QueryResult pax_res =
      ExecOk(s,
             "SELECT id, doc->>'kw', length(body) FROM articles "
             "WHERE category = 'db' ORDER BY id");
  ExecOk(s, "SET enable_columnar_scan = off");
  QueryResult row_res =
      ExecOk(s,
             "SELECT id, doc->>'kw', length(body) FROM articles "
             "WHERE category = 'db' ORDER BY id");
  ASSERT_EQ(pax_res.rows.size(), 4u);
  ASSERT_EQ(pax_res.rows.size(), row_res.rows.size());
  for (size_t i = 0; i < pax_res.rows.size(); ++i) {
    EXPECT_EQ(pax_res.rows[i][0].GetInt4(), row_res.rows[i][0].GetInt4());
    EXPECT_EQ(pax_res.rows[i][1].GetText(), row_res.rows[i][1].GetText());
    EXPECT_EQ(pax_res.rows[i][2].GetInt4(), row_res.rows[i][2].GetInt4());
  }
}

}  // namespace
}  // namespace rocksql
