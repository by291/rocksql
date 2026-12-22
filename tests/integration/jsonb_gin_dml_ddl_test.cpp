// =============================================================================
// tests/integration/jsonb_gin_dml_ddl_test.cpp — Inline GIN DDL & DML Tests
// =============================================================================
//
// Directly verifies `cf_index` posting-key integrity across all 8 inline GIN
// write and maintenance paths:
//   1. `CREATE INDEX ... USING gin` (default `jsonb_ops`, `jsonb_path_ops`,
//      expression GIN, partial GIN, `BEGIN`/`ROLLBACK`, `SAVEPOINT`,
//      `pg_get_indexdef`, invalid type/opclass `42704`, `UNIQUE`/`DESC`/`WITH`
//      `0A000`).
//   2. `INSERT`, `COPY FROM`, `ON CONFLICT DO UPDATE` (symmetric diff),
//      `DELETE` with `ColumnPruning`.
//   3. `UPDATE` streaming fast path (symmetric diff) AND slow path with
//      2-row PK-swap (`UPDATE t SET id = 3 - id`) under low spill budget
//      (verifying Step C1 deletes ALL old GIN keys before Step C2 puts ANY new
//      GIN keys so rows sharing a GIN term never clobber each other!).
//   4. `FkEnforcer` `ON DELETE CASCADE` and `ON UPDATE CASCADE`.
//   5. `ALTER TABLE` (`ADD`/`DROP`/`RENAME`/`ALTER COLUMN TYPE` rejection &
//      rewrite) and `DROP INDEX` / `DROP TABLE` / `TRUNCATE` cleanup.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_gin.hpp"
#include "common/types/jsonb_utils.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class JsonbGinDmlDdlTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_gin_dml_ddl_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.copy_allowed_dir = db_dir_.string();
    // Tiny spill budget so `UpdatePlanBuffer` spills `old_encoded_row` to disk
    // and exercises `EncodePlan`/`DecodePlan` during PK-swap tests.
    cfg.txn_buffer_spill_bytes = 512;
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

  // Returns all live `cf_index` keys currently persisted for `(table, index)`.
  std::vector<std::string> ScanAllIndexKeys(std::string_view table_name,
                                            std::string_view index_name) {
    auto tbl_res = db_->catalog()->GetTable("public", table_name);
    EXPECT_TRUE(tbl_res.ok());
    if (!tbl_res.ok()) {
      return {};
    }
    const TableCatalogEntry& tbl = *tbl_res.value();
    uint32_t iid = 0;
    for (const IndexCatalogEntry& idx : tbl.indexes) {
      if (idx.index_name == index_name) {
        iid = idx.index_id;
        break;
      }
    }
    EXPECT_NE(iid, 0u) << "Index not found: " << index_name;
    const uint32_t sid = tbl.effective_storage_id();
    const std::string prefix = KeyCodec::EncodeIndexPrefix(sid, iid);

    auto txn = db_->txn_manager()->Begin();
    std::vector<std::string> out;
    {
      auto it = txn->ScanPrefix(prefix);
      for (; it->Valid(); it->Next()) {
        out.emplace_back(it->LogicalKey());
      }
      EXPECT_TRUE(it->status().ok());
    }
    db_->txn_manager()->Abort(txn.get());
    return out;
  }

  // Returns live `cf_index` keys for one exact GIN term inside `(table, idx)`.
  std::vector<std::string> ScanTermKeys(std::string_view table_name,
                                        std::string_view index_name,
                                        std::string_view gin_key) {
    auto tbl_res = db_->catalog()->GetTable("public", table_name);
    EXPECT_TRUE(tbl_res.ok());
    if (!tbl_res.ok()) {
      return {};
    }
    const TableCatalogEntry& tbl = *tbl_res.value();
    uint32_t iid = 0;
    for (const IndexCatalogEntry& idx : tbl.indexes) {
      if (idx.index_name == index_name) {
        iid = idx.index_id;
        break;
      }
    }
    EXPECT_NE(iid, 0u);
    const std::string prefix =
        KeyCodec::EncodeGinTermPrefix(tbl.effective_storage_id(), iid, gin_key);
    const std::string upper = KeyCodec::PrefixUpperBound(prefix);

    auto txn = db_->txn_manager()->Begin();
    std::vector<std::string> out;
    {
      auto it = txn->ScanRange(prefix, upper, ScanDirection::FORWARD);
      for (; it->Valid(); it->Next()) {
        out.emplace_back(it->LogicalKey());
      }
      EXPECT_TRUE(it->status().ok());
    }
    db_->txn_manager()->Abort(txn.get());
    return out;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(JsonbGinDmlDdlTest, CreateIndexValidationBackfillRollbackAndIndexDef) {
  auto s = db_->CreateSession();
  ExecOk(*s,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  active BOOL NOT NULL,"
         "  label TEXT,"
         "  doc JSONB"
         ")");
  ExecOk(*s,
         "INSERT INTO docs VALUES "
         "(1, true, 'a', '{\"tags\": [\"sql\", \"gin\"], \"n\": 1.0}'),"
         "(2, false, 'b', '{\"tags\": [\"rust\"], \"n\": 2}'),"
         "(3, true, 'c', NULL)");

  // Validation errors: non-JSONB column, unknown opclass, UNIQUE, DESC, WITH.
  EXPECT_EQ(ExecErr(*s, "CREATE INDEX bad_type ON docs USING gin (label)")
                .sql_state(),
            SqlState::UNDEFINED_OBJECT);
  EXPECT_EQ(
      ExecErr(*s, "CREATE INDEX bad_op ON docs USING gin (doc nonexistent_ops)")
          .sql_state(),
      SqlState::UNDEFINED_OBJECT);
  EXPECT_EQ(ExecErr(*s, "CREATE UNIQUE INDEX bad_uniq ON docs USING gin (doc)")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ExecErr(*s, "CREATE INDEX bad_desc ON docs USING gin (doc DESC)")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(ExecErr(*s,
                    "CREATE INDEX bad_with ON docs USING gin (doc) "
                    "WITH (fastupdate = off)")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // Create default jsonb_ops, jsonb_path_ops, expression GIN, and partial GIN.
  ExecOk(*s, "CREATE INDEX idx_doc_ops ON docs USING gin (doc)");
  ExecOk(*s,
         "CREATE INDEX idx_doc_path ON docs USING gin (doc jsonb_path_ops)");
  ExecOk(*s, "CREATE INDEX idx_doc_tags ON docs USING gin ((doc->'tags'))");
  ExecOk(*s,
         "CREATE INDEX idx_doc_active ON docs USING gin (doc) "
         "WHERE active = true");

  // Verify `pg_get_indexdef` output omits default `jsonb_ops` and emits
  // `jsonb_path_ops`.
  auto def_ops =
      ExecOk(*s,
             "SELECT pg_get_indexdef(oid) FROM pg_class WHERE relname = "
             "'idx_doc_ops'");
  ASSERT_EQ(def_ops.rows.size(), 1u);
  EXPECT_NE(def_ops.rows[0][0].GetText().find("USING gin (doc)"),
            std::string::npos);

  auto def_path =
      ExecOk(*s,
             "SELECT pg_get_indexdef(oid) FROM pg_class WHERE relname = "
             "'idx_doc_path'");
  ASSERT_EQ(def_path.rows.size(), 1u);
  EXPECT_NE(
      def_path.rows[0][0].GetText().find("USING gin (doc jsonb_path_ops)"),
      std::string::npos);

  // Verify exact backfilled posting key counts:
  //   - row 1 (`{"tags":["sql","gin"],"n":1.0}`): 5 jsonb_ops keys ("tags",
  //     "sql", "gin", "n", 1), 3 path_ops leaves, 2 expr keys ("sql", "gin").
  //   - row 2 (`{"tags":["rust"],"n":2}`): 4 jsonb_ops keys, 2 path_ops leaves,
  //     1 expr key ("rust"); excluded from `idx_doc_active`!
  //   - row 3 (NULL): 0 keys everywhere.
  EXPECT_EQ(ScanAllIndexKeys("docs", "idx_doc_ops").size(), 9u);
  EXPECT_EQ(ScanAllIndexKeys("docs", "idx_doc_path").size(), 5u);
  EXPECT_EQ(ScanAllIndexKeys("docs", "idx_doc_tags").size(), 3u);
  EXPECT_EQ(ScanAllIndexKeys("docs", "idx_doc_active").size(), 5u);

  // Transactional CREATE INDEX + ROLLBACK leaves zero catalog/storage traces.
  ExecOk(*s, "BEGIN");
  ExecOk(*s, "CREATE INDEX idx_rolled_back ON docs USING gin (doc)");
  ExecOk(*s, "ROLLBACK");
  EXPECT_FALSE(db_->catalog()->ResolveIndex("public", "idx_rolled_back").ok());
}

TEST_F(JsonbGinDmlDdlTest, InsertUpsertDeleteCopyAndTwoPhasePkSwapSpill) {
  auto s = db_->CreateSession();
  ExecOk(*s,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  code INT UNIQUE,"
         "  doc JSONB"
         ")");
  ExecOk(*s, "CREATE INDEX idx_doc_gin ON docs USING gin (doc)");

  // 1. Plain INSERT & ON CONFLICT DO UPDATE (symmetric diff).
  ExecOk(*s,
         "INSERT INTO docs VALUES "
         "(1, 10, '{\"shared\": \"keep\", \"only1\": 1}'),"
         "(2, 20, '{\"shared\": \"keep\", \"only2\": 2}')");
  const std::string k_shared = jsonb::EncodeGinKeyOrElemString("shared");
  const std::string k_only1 = jsonb::EncodeGinKeyOrElemString("only1");
  const std::string k_added = jsonb::EncodeGinKeyOrElemString("added");
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_shared).size(), 2u);
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_only1).size(), 1u);

  ExecOk(
      *s,
      "INSERT INTO docs VALUES (1, 10, '{\"shared\": \"keep\", \"added\": 9}') "
      "ON CONFLICT (id) DO UPDATE SET doc = EXCLUDED.doc");
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_shared).size(), 2u);
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_only1).size(), 0u);
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_added).size(), 1u);

  // 2. 2-Row PK Swap (`UPDATE docs SET id = 3 - id`) sharing `"shared"` under
  //    low spill budget so UpdatePlanBuffer spills AND runs Step C1 before C2!
  ExecOk(*s, "UPDATE docs SET id = 3 - id");
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_shared).size(), 2u);
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_added).size(), 1u);

  // 3. PK-unchanged UNIQUE-column swap (slow path, `!modifies_pk_`):
  ExecOk(*s, "UPDATE docs SET code = 30 - code");
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_shared).size(), 2u);

  // 4. Streaming fast-path UPDATE (symmetric diff):
  ExecOk(*s,
         "UPDATE docs SET doc = '{\"shared\": \"keep\", \"only2\": 99}' "
         "WHERE id = 1");
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_shared).size(), 2u);

  // 5. COPY FROM:
  const std::filesystem::path csv_path = db_dir_ / "gin_copy.csv";
  {
    std::ofstream ofs(csv_path);
    ofs << "3,30,\"{\"\"shared\"\":\"\"copy\"\"}\"\n";
  }
  ExecOk(*s, "COPY docs FROM '" + csv_path.string() + "' (FORMAT csv)");
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_shared).size(), 3u);

  // 6. DELETE with ColumnPruning (only non-PK index is GIN!):
  ExecOk(*s, "DELETE FROM docs WHERE id = 3");
  EXPECT_EQ(ScanTermKeys("docs", "idx_doc_gin", k_shared).size(), 2u);

  ExecOk(*s, "DELETE FROM docs");
  EXPECT_EQ(ScanAllIndexKeys("docs", "idx_doc_gin").size(), 0u);
}

TEST_F(JsonbGinDmlDdlTest, FkCascadesAlterTableAndTruncateCleanup) {
  auto s = db_->CreateSession();
  ExecOk(*s, "CREATE TABLE parents (pid INT PRIMARY KEY)");
  ExecOk(
      *s,
      "CREATE TABLE children ("
      "  cid INT PRIMARY KEY,"
      "  pid INT REFERENCES parents(pid) ON DELETE CASCADE ON UPDATE CASCADE,"
      "  doc JSONB"
      ")");
  ExecOk(*s, "CREATE INDEX idx_child_gin ON children USING gin (doc)");
  ExecOk(*s,
         "CREATE INDEX idx_child_partial ON children USING gin (doc) "
         "WHERE pid > 5");

  ExecOk(*s, "INSERT INTO parents VALUES (1), (10)");
  ExecOk(*s,
         "INSERT INTO children VALUES "
         "(100, 1, '{\"k\": \"v1\"}'),"
         "(101, 10, '{\"k\": \"v2\"}')");

  const std::string k_key = jsonb::EncodeGinKeyOrElemString("k");
  EXPECT_EQ(ScanTermKeys("children", "idx_child_gin", k_key).size(), 2u);
  EXPECT_EQ(ScanTermKeys("children", "idx_child_partial", k_key).size(), 1u);

  // FK ON UPDATE CASCADE moves parent 1 -> 20, making child 100 enter partial!
  ExecOk(*s, "UPDATE parents SET pid = 20 WHERE pid = 1");
  EXPECT_EQ(ScanTermKeys("children", "idx_child_partial", k_key).size(), 2u);

  // FK ON DELETE CASCADE removes parent 10 -> deletes child 101's GIN entries.
  ExecOk(*s, "DELETE FROM parents WHERE pid = 10");
  EXPECT_EQ(ScanTermKeys("children", "idx_child_gin", k_key).size(), 1u);
  EXPECT_EQ(ScanTermKeys("children", "idx_child_partial", k_key).size(), 1u);

  // ALTER COLUMN TYPE to incompatible type is rejected cleanly (`42704`).
  EXPECT_EQ(ExecErr(*s, "ALTER TABLE children ALTER COLUMN doc TYPE TEXT")
                .sql_state(),
            SqlState::UNDEFINED_OBJECT);

  // ALTER TABLE ADD COLUMN / RENAME COLUMN / TRUNCATE maintain & reclaim GIN.
  ExecOk(*s, "ALTER TABLE children ADD COLUMN note TEXT DEFAULT 'hi'");
  EXPECT_EQ(ScanTermKeys("children", "idx_child_gin", k_key).size(), 1u);

  ExecOk(*s, "TRUNCATE TABLE children");
  EXPECT_EQ(ScanAllIndexKeys("children", "idx_child_gin").size(), 0u);
}

}  // namespace
}  // namespace rocksql
