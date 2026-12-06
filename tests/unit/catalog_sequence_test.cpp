// =============================================================================
// tests/unit/catalog_sequence_test.cpp — Catalog Unit Tests
// =============================================================================
//
// Exercises Catalog's metadata & persistence layer directly:
//   - SequenceCatalogEntry CRUD (`CreateSequence`, `AlterSequence`,
//     `DropSequence`), bounds validation (`22023`), `__int128` overflow-safe
//     INT4/INT8 min/max stepping, `CYCLE` vs `2200H`, `SetVal`, and chunked
//     `cf_meta` persistence / restart recovery (`Catalog::Load`).
//   - Transactional DDL overlay (`CreateSequenceInTxn`, `AlterSequenceInTxn`
//     with `RESTART` + `MAXVALUE` rollback & savepoints, `DropSequenceInTxn`).
//   - Atomic `CreateTable[InTxn]` attaching `UNIQUE` (`is_constraint=true`),
//     `CHECK`, `DEFAULT`, and `SERIAL`/`IDENTITY` owned sequences; `DropTable`
//     cascading owned sequences; `2BP01` guards on `DropSequence`,
//     `DropIndex(is_constraint=true)`, and `AlterSequence OWNED BY` on an
//     identity sequence.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog_test_helpers.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

struct TempCatalogEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<Catalog> catalog;
  std::unique_ptr<TxnManager> txn_mgr;

  explicit TempCatalogEnv(std::string_view suffix) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_p2_2a_cat_" + std::string(suffix));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    Reopen();
  }

  void Reopen() {
    txn_mgr.reset();
    catalog.reset();
    engine.reset();
    engine = RocksEngine::Open(dir.string()).value();
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false);
  }

  ~TempCatalogEnv() {
    txn_mgr.reset();
    catalog.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

TEST(CatalogSequenceTest, SequenceCrudBoundsOverflowCycleAndRestart) {
  TempCatalogEnv env("crud_restart");

  // 1. Bounds validation errors (`22023`).
  CreateSequenceRequest bad_inc;
  bad_inc.seq_name = "bad_inc";
  bad_inc.increment = 0;
  auto r_bad_inc = test_helpers::TestCreateSequence(
      env.catalog.get(), env.txn_mgr.get(), bad_inc);
  EXPECT_FALSE(r_bad_inc.ok());
  EXPECT_EQ(r_bad_inc.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  CreateSequenceRequest bad_bounds;
  bad_bounds.seq_name = "bad_bounds";
  bad_bounds.min_value = 10;
  bad_bounds.max_value = 5;
  auto r_bad_bounds = test_helpers::TestCreateSequence(
      env.catalog.get(), env.txn_mgr.get(), bad_bounds);
  EXPECT_FALSE(r_bad_bounds.ok());
  EXPECT_EQ(r_bad_bounds.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  CreateSequenceRequest bad_int4;
  bad_int4.seq_name = "bad_int4";
  bad_int4.data_type = LogicalType{TypeId::INT4};
  bad_int4.max_value =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
  auto r_bad_int4 = test_helpers::TestCreateSequence(
      env.catalog.get(), env.txn_mgr.get(), bad_int4);
  EXPECT_FALSE(r_bad_int4.ok());
  EXPECT_EQ(r_bad_int4.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 2. INT8 max boundary stepping (`__int128` overflow-safe) + `2200H` vs
  //    `CYCLE`.
  CreateSequenceRequest max_req;
  max_req.seq_name = "edge_max";
  max_req.data_type = LogicalType{TypeId::INT8};
  max_req.increment = 5;
  max_req.min_value = std::numeric_limits<int64_t>::max() - 10;
  max_req.max_value = std::numeric_limits<int64_t>::max();
  max_req.start_value = std::numeric_limits<int64_t>::max() - 3;
  max_req.cycle = false;
  auto s_max = test_helpers::TestCreateSequence(
      env.catalog.get(), env.txn_mgr.get(), max_req);
  ASSERT_TRUE(s_max.ok()) << s_max.status().message();

  auto v1 = env.catalog->NextVal(s_max.value().seq_id);
  ASSERT_TRUE(v1.ok());
  EXPECT_EQ(v1.value(), std::numeric_limits<int64_t>::max() - 3);

  auto v2 = env.catalog->NextVal(s_max.value().seq_id);
  EXPECT_FALSE(v2.ok());
  EXPECT_EQ(v2.status().sql_state(),
            SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED);

  // Descending INT8 MIN boundary with CYCLE wrapping back to max_value.
  CreateSequenceRequest min_req;
  min_req.seq_name = "edge_min_cycle";
  min_req.data_type = LogicalType{TypeId::INT8};
  min_req.increment = -5;
  min_req.min_value = std::numeric_limits<int64_t>::min();
  min_req.max_value = std::numeric_limits<int64_t>::min() + 10;
  min_req.start_value = std::numeric_limits<int64_t>::min() + 2;
  min_req.cycle = true;
  auto s_min = test_helpers::TestCreateSequence(
      env.catalog.get(), env.txn_mgr.get(), min_req);
  ASSERT_TRUE(s_min.ok()) << s_min.status().message();

  EXPECT_EQ(env.catalog->NextVal(s_min.value().seq_id).value(),
            std::numeric_limits<int64_t>::min() + 2);
  EXPECT_EQ(env.catalog->NextVal(s_min.value().seq_id).value(),
            std::numeric_limits<int64_t>::min() + 10);

  // 3. `SetVal(..., false)` vs `SetVal(..., true)` and restart durability.
  CreateSequenceRequest std_req;
  std_req.seq_name = "s_persist";
  auto s_per = test_helpers::TestCreateSequence(
      env.catalog.get(), env.txn_mgr.get(), std_req);
  ASSERT_TRUE(s_per.ok());
  const uint32_t per_id = s_per.value().seq_id;

  EXPECT_EQ(env.catalog->NextVal(per_id).value(), 1);
  EXPECT_EQ(env.catalog->NextVal(per_id).value(), 2);

  // After crash/restart, chunked HWM must never issue <= 2.
  env.Reopen();
  auto reloaded = env.catalog->GetSequence("public", "s_persist");
  ASSERT_TRUE(reloaded.ok());
  const int64_t after_restart = env.catalog->NextVal(per_id).value();
  EXPECT_GT(after_restart, 2);

  // Explicit `SetVal(..., false)` flushes immediately and returns exact value
  // on next `NextVal`, even across restart.
  ASSERT_TRUE(env.catalog->SetVal(per_id, 500, /*is_called=*/false).ok());
  env.Reopen();
  EXPECT_EQ(env.catalog->NextVal(per_id).value(), 500);
  EXPECT_EQ(env.catalog->NextVal(per_id).value(), 501);
}

TEST(CatalogSequenceTest, TransactionalOverlayAlterRestartAndTableOwnership) {
  TempCatalogEnv env("overlay_owned");

  // 1. Committed sequence with `MAXVALUE 100`.
  CreateSequenceRequest sreq;
  sreq.seq_name = "s_tx";
  sreq.max_value = 100;
  auto s_res = test_helpers::TestCreateSequence(
      env.catalog.get(), env.txn_mgr.get(), sreq);
  ASSERT_TRUE(s_res.ok());
  const uint32_t sid = s_res.value().seq_id;
  EXPECT_EQ(env.catalog->NextVal(sid).value(), 1);

  // 2. Transactional `ALTER SEQUENCE s_tx MAXVALUE 1000 RESTART WITH 500`
  //    followed by `ROLLBACK` must roll back BOTH `MAXVALUE` and `RESTART`!
  {
    auto txn = env.txn_mgr->Begin();
    ScopedCatalogTxnView view(txn.get());

    AlterSequenceRequest areq;
    areq.seq_name = "s_tx";
    areq.max_value = 1000;
    areq.has_restart = true;
    areq.restart_value = 500;
    ASSERT_TRUE(env.catalog->AlterSequenceInTxn(areq, txn.get()).ok());

    // Inside Tx1, NextVal observes the staged RESTART + MAXVALUE.
    EXPECT_EQ(env.catalog->NextVal(sid).value(), 500);

    // Tightening max_value below cur_val without RESTART must fail `22023`.
    AlterSequenceRequest bad_tighten;
    bad_tighten.seq_name = "s_tx";
    bad_tighten.max_value = 50;
    auto tight_st = env.catalog->AlterSequenceInTxn(bad_tighten, txn.get());
    EXPECT_FALSE(tight_st.ok());
    EXPECT_EQ(tight_st.sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    env.txn_mgr->Abort(txn.get());
  }

  // After abort, committed max_value is still 100 and counter is still 1 -> 2!
  auto after_abort = env.catalog->GetSequence("public", "s_tx");
  ASSERT_TRUE(after_abort.ok());
  EXPECT_EQ(after_abort.value().max_value, 100);
  EXPECT_EQ(env.catalog->NextVal(sid).value(), 2);

  // 3. Atomic `CreateTable` with `DEFAULT`, `CHECK`, `UNIQUE` (`is_constraint`),
  //    and `IDENTITY` + `SERIAL` auto-sequences.
  CreateTableRequest treq;
  treq.table_name = "orders";
  treq.columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, false, std::nullopt,
                IdentityKind::ALWAYS, 0},
      ColumnDef{1, "seq_no", LogicalType{TypeId::INT8}, false, std::nullopt,
                IdentityKind::NONE, 0},
      ColumnDef{2, "code", LogicalType{TypeId::TEXT}, false, "'NEW'",
                IdentityKind::NONE, 0},
      ColumnDef{3, "qty", LogicalType{TypeId::INT4}, false, "1",
                IdentityKind::NONE, 0},
  };
  treq.pk_column_names = {"id"};
  treq.check_constraints = {CheckConstraintDef{"orders_qty_check", "(qty > 0)"}};
  treq.unique_constraints = {CreateTableUniqueSpec{"", {"code"}}};
  treq.auto_sequences = {
      CreateTableAutoSeqSpec{0, /*is_identity=*/true,
                             CreateSequenceRequest{}},
      CreateTableAutoSeqSpec{1, /*is_identity=*/false,
                             CreateSequenceRequest{}},
  };

  auto tbl_res = test_helpers::TestCreateTable(
      env.catalog.get(), env.txn_mgr.get(), treq);
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  const auto& tbl = *tbl_res.value();

  ASSERT_EQ(tbl.indexes.size(), 1u);
  EXPECT_TRUE(tbl.indexes[0].is_unique);
  EXPECT_TRUE(tbl.indexes[0].is_constraint);
  EXPECT_EQ(tbl.indexes[0].index_name, "orders_code_key");

  ASSERT_EQ(tbl.check_constraints.size(), 1u);
  EXPECT_EQ(tbl.check_constraints[0].name, "orders_qty_check");
  EXPECT_GT(tbl.columns[0].identity_seq_id, 0u);
  ASSERT_TRUE(tbl.columns[1].default_expr_sql.has_value());
  EXPECT_NE(tbl.columns[1].default_expr_sql->find("orders_seq_no_seq"),
            std::string::npos);

  // 4. `2BP01` dependency guards on `DropIndex`, `DropSequence`, and
  //    `AlterSequence OWNED BY` on an identity sequence.
  Status drop_uq_st = test_helpers::TestDropIndex(
      env.catalog.get(), env.txn_mgr.get(), "public", "orders_code_key", false);
  EXPECT_FALSE(drop_uq_st.ok());
  EXPECT_EQ(drop_uq_st.sql_state(), SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  Status drop_id_seq = test_helpers::TestDropSequence(
      env.catalog.get(), env.txn_mgr.get(), "public", "orders_id_seq", false);
  EXPECT_FALSE(drop_id_seq.ok());
  EXPECT_EQ(drop_id_seq.sql_state(), SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  Status drop_ser_seq = test_helpers::TestDropSequence(
      env.catalog.get(), env.txn_mgr.get(), "public", "orders_seq_no_seq",
      false);
  EXPECT_FALSE(drop_ser_seq.ok());
  EXPECT_EQ(drop_ser_seq.sql_state(), SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  AlterSequenceRequest bad_own;
  bad_own.seq_name = "orders_id_seq";
  bad_own.has_owned_by = true;
  bad_own.owned_by_none = true;
  Status own_st = test_helpers::TestAlterSequence(
      env.catalog.get(), env.txn_mgr.get(), bad_own);
  EXPECT_FALSE(own_st.ok());
  EXPECT_EQ(own_st.sql_state(), SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // 5. Persistence round-trip across restart preserves defaults, identity,
  //    checks, constraint flag, and owned sequences.
  env.Reopen();
  auto tbl_reloaded = env.catalog->GetTable("public", "orders");
  ASSERT_TRUE(tbl_reloaded.ok());
  EXPECT_EQ(tbl_reloaded.value()->columns[0].identity, IdentityKind::ALWAYS);
  EXPECT_GT(tbl_reloaded.value()->columns[0].identity_seq_id, 0u);
  EXPECT_EQ(tbl_reloaded.value()->columns[2].default_expr_sql, "'NEW'");
  ASSERT_EQ(tbl_reloaded.value()->check_constraints.size(), 1u);
  ASSERT_EQ(tbl_reloaded.value()->indexes.size(), 1u);
  EXPECT_TRUE(tbl_reloaded.value()->indexes[0].is_constraint);
  EXPECT_EQ(env.catalog->ListOwnedSequences(tbl_reloaded.value()->table_id).size(),
            2u);

  // 6. `DropTable` cascades owned sequences cleanly.
  ASSERT_TRUE(test_helpers::TestDropTable(env.catalog.get(), env.txn_mgr.get(),
                                          "public", "orders", false)
                  .ok());
  EXPECT_FALSE(env.catalog->GetSequence("public", "orders_id_seq").ok());
  EXPECT_FALSE(env.catalog->GetSequence("public", "orders_seq_no_seq").ok());
}

}  // namespace
}  // namespace rocksql
