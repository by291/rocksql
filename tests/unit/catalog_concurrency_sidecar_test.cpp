// =============================================================================
// tests/unit/catalog_concurrency_sidecar_test.cpp — Concurrency & Sidecar Tests
// =============================================================================
//
// Exercises:
//   - Incremental derived-index delta maintenance parity vs full rebuild
//   - RYOW cache abort eviction, history-ring GC & TRUNCATE schema history
//   - REPEATABLE READ cross-object and schema referential guards
//   - Historical snapshot isolation of post-DDL TableStats
//   - Persistent sidecar artifact IDs, table epoch pairs (replica_only vs DDL),
//     columnar/multi-kind sidecar deferred drop & post-commit callbacks
//   - Striped snapshot lock concurrency across readers and DDL writers
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "tests/common/test_temp_dir.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

void ExpectDerivedIndexesMatchRebuild(const CatalogSnapshot& snap) {
  CatalogSnapshot rebuilt;
  rebuilt.tables_by_id = snap.tables_by_id;
  rebuilt.schemas_by_id = snap.schemas_by_id;
  rebuilt.views_by_id = snap.views_by_id;
  rebuilt.types_by_id = snap.types_by_id;
  rebuilt.sequences_by_id = snap.sequences_by_id;
  ASSERT_TRUE(rebuilt.RebuildDerivedIndexes().ok());

  EXPECT_EQ(snap.schema_id_by_name, rebuilt.schema_id_by_name);
  EXPECT_EQ(snap.table_id_by_name, rebuilt.table_id_by_name);
  EXPECT_EQ(snap.pk_table_id_by_name, rebuilt.pk_table_id_by_name);
  EXPECT_EQ(snap.view_id_by_name, rebuilt.view_id_by_name);
  EXPECT_EQ(snap.type_id_by_name, rebuilt.type_id_by_name);
  EXPECT_EQ(snap.seq_id_by_name, rebuilt.seq_id_by_name);

  ASSERT_EQ(snap.index_loc_by_name.size(), rebuilt.index_loc_by_name.size());
  for (const auto& [k, loc] : rebuilt.index_loc_by_name) {
    const auto it = snap.index_loc_by_name.find(k);
    ASSERT_NE(it, snap.index_loc_by_name.end()) << k.schema << "." << k.name;
    EXPECT_EQ(it->second.table_id, loc.table_id);
    EXPECT_EQ(it->second.index_id, loc.index_id);
  }

  ASSERT_EQ(snap.ext_stat_loc_by_name.size(),
            rebuilt.ext_stat_loc_by_name.size());
  for (const auto& [k, loc] : rebuilt.ext_stat_loc_by_name) {
    const auto it = snap.ext_stat_loc_by_name.find(k);
    ASSERT_NE(it, snap.ext_stat_loc_by_name.end()) << k.schema << "." << k.name;
    EXPECT_EQ(it->second.table_id, loc.table_id);
    EXPECT_EQ(it->second.stat_id, loc.stat_id);
  }

  ASSERT_EQ(snap.referencing_fks_by_target_id.size(),
            rebuilt.referencing_fks_by_target_id.size());
  for (const auto& [parent_tid, vec] : rebuilt.referencing_fks_by_target_id) {
    const auto it = snap.referencing_fks_by_target_id.find(parent_tid);
    ASSERT_NE(it, snap.referencing_fks_by_target_id.end());
    ASSERT_EQ(it->second.size(), vec.size());
    for (size_t i = 0; i < vec.size(); ++i) {
      EXPECT_EQ(it->second[i].child_table_id, vec[i].child_table_id);
      EXPECT_EQ(it->second[i].fk, vec[i].fk);
    }
  }
}

}  // namespace

TEST(CatalogTest, IncrementalDerivedIndexDeltaMatchesFullRebuildParity) {
  test::ScopedTempDir tmp("rocksql_catalog_incremental_delta_parity_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();
    cat->SetOldestActiveReadTsCallback([&mgr](uint64_t exclude_tid) {
      return mgr.OldestActiveReadTsExcluding(exclude_tid);
    });

    // 1. Create schema, parent + child tables (with PK, index, FK, extended
    //    stat), view, sequence, and composite type, asserting exact derived
    //    index parity against `RebuildDerivedIndexes()` after every commit.
    {
      auto txn = mgr.Begin();
      ASSERT_TRUE(cat->CreateSchemaInTxn("app", false, txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    uint32_t parent_tid = 0;
    uint32_t child_tid = 0;
    {
      auto txn = mgr.Begin();
      CreateTableRequest preq;
      preq.schema_name = "app";
      preq.table_name = "parent_t";
      preq.columns = {{0, "id", {TypeId::INT4}, false}};
      preq.pk_column_names = {"id"};
      auto pres = cat->CreateTableInTxn(preq, txn.get());
      ASSERT_TRUE(pres.ok()) << pres.status().message();
      parent_tid = pres.value()->table_id;

      CreateTableRequest creq;
      creq.schema_name = "app";
      creq.table_name = "child_t";
      creq.columns = {{0, "id", {TypeId::INT4}, false},
                      {1, "pid", {TypeId::INT4}, true},
                      {2, "tag", {TypeId::INT4}, true}};
      creq.pk_column_names = {"id"};
      creq.foreign_keys.push_back(
          CreateTableForeignKeySpec{"fk_child_parent",
                                    {"pid"},
                                    "app",
                                    "parent_t",
                                    {"id"},
                                    ForeignKeyAction::NO_ACTION,
                                    ForeignKeyAction::NO_ACTION});
      auto cres = cat->CreateTableInTxn(creq, txn.get());
      ASSERT_TRUE(cres.ok()) << cres.status().message();
      child_tid = cres.value()->table_id;

      CreateIndexRequest ireq{.schema_name = "app",
                              .index_name = "idx_child_tag",
                              .table_name = "child_t",
                              .is_unique = false,
                              .if_not_exists = false,
                              .key_columns = {{2, false}}};
      ASSERT_TRUE(cat->CreateIndexInTxn(ireq, txn.get()).ok());

      CreateExtendedStatRequest esreq;
      esreq.schema_name = "app";
      esreq.stat_name = "st_child_pid_tag";
      esreq.table_id = child_tid;
      esreq.col_ids = {cres.value()->columns[1].col_id,
                       cres.value()->columns[2].col_id};
      esreq.kinds = kExtStatAll;
      ASSERT_TRUE(cat->CreateExtendedStatInTxn(esreq, txn.get()).ok());

      CreateViewRequest vreq;
      vreq.schema_name = "app";
      vreq.view_name = "child_v";
      vreq.query_sql = "SELECT id FROM app.child_t";
      vreq.columns = {{"id", {TypeId::INT4}}};
      vreq.dep_table_ids = {child_tid};
      ASSERT_TRUE(cat->CreateViewInTxn(vreq, txn.get()).ok());

      CreateSequenceRequest sreq;
      sreq.schema_name = "app";
      sreq.seq_name = "app_seq";
      ASSERT_TRUE(cat->CreateSequenceInTxn(sreq, txn.get()).ok());

      CreateCompositeTypeRequest treq;
      treq.schema_name = "app";
      treq.type_name = "pair_t";
      treq.fields = {{"a", {TypeId::INT4}}, {"b", {TypeId::TEXT}}};
      ASSERT_TRUE(cat->CreateCompositeTypeInTxn(treq, txn.get()).ok());

      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 2. Rename view (`child_v -> child_v2`), drop view, rename schema
    //    (`app -> app2`, migrating tables, indexes, extended stats, sequences,
    //    and composite types in one multi-object delta), and drop every object,
    //    verifying exact parity against `RebuildDerivedIndexes()` at each step.
    {
      auto txn = mgr.Begin();
      ASSERT_TRUE(
          cat->RenameViewInTxn("app", "child_v", "child_v2", txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    {
      auto txn = mgr.Begin();
      ASSERT_TRUE(cat->DropViewInTxn("app", "child_v2", false, txn.get()).ok());
      ASSERT_TRUE(cat->RenameSchemaInTxn("app", "app2", txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    {
      auto txn = mgr.Begin();
      ASSERT_TRUE(cat->DropExtendedStatInTxn("app2", "st_child_pid_tag", false,
                                             txn.get())
                      .ok());
      ASSERT_TRUE(
          cat->DropIndexInTxn("app2", "idx_child_tag", false, txn.get()).ok());
      ASSERT_TRUE(
          cat->DropTableInTxn("app2", "child_t", false, txn.get()).ok());
      ASSERT_TRUE(
          cat->DropTableInTxn("app2", "parent_t", false, txn.get()).ok());
      ASSERT_TRUE(
          cat->DropSequenceInTxn("app2", "app_seq", false, txn.get()).ok());
      ASSERT_TRUE(
          cat->DropCompositeTypeInTxn("app2", "pair_t", false, false, txn.get())
              .ok());
      ASSERT_TRUE(cat->DropSchemaInTxn("app2", false, txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
      EXPECT_FALSE(cat->GetTableById(parent_tid).ok());
      EXPECT_FALSE(cat->GetTableById(child_tid).ok());
    }

    // 3. Concurrent duplicate `CREATE TABLE`/`VIEW`/`INDEX`/`SCHEMA` under
    //    `REPEATABLE READ` (bypassing MDL) must be caught at commit time by
    //    `ApplyIncrementalMetaDelta` with exact SQLSTATE parity, and
    //    concurrent conflicting `REPEATABLE READ` mutations on the same table
    //    must raise `40001 SERIALIZATION_FAILURE`.
    {
      auto t1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateTableRequest req;
      req.table_name = "dup_tbl";
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      ASSERT_TRUE(cat->CreateTableInTxn(req, t1.get()).ok());
      ASSERT_TRUE(cat->CreateTableInTxn(req, t2.get()).ok());
      ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
      Status c2 = mgr.Commit(t2.get(), cat.get());
      EXPECT_FALSE(c2.ok());
      EXPECT_EQ(c2.sql_state(), SqlState::DUPLICATE_TABLE);
      mgr.Abort(t2.get());
    }

    {
      auto t1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateViewRequest vreq;
      vreq.view_name = "dup_view";
      vreq.query_sql = "SELECT 1";
      vreq.columns = {{"c", {TypeId::INT4}}};
      ASSERT_TRUE(cat->CreateViewInTxn(vreq, t1.get()).ok());
      ASSERT_TRUE(cat->CreateViewInTxn(vreq, t2.get()).ok());
      ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
      Status c2 = mgr.Commit(t2.get(), cat.get());
      EXPECT_FALSE(c2.ok());
      EXPECT_EQ(c2.sql_state(), SqlState::DUPLICATE_TABLE);
      mgr.Abort(t2.get());
    }

    {
      auto t1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(cat->CreateSchemaInTxn("dup_sch", false, t1.get()).ok());
      ASSERT_TRUE(cat->CreateSchemaInTxn("dup_sch", false, t2.get()).ok());
      ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
      Status c2 = mgr.Commit(t2.get(), cat.get());
      EXPECT_FALSE(c2.ok());
      EXPECT_EQ(c2.sql_state(), SqlState::DUPLICATE_SCHEMA);
      mgr.Abort(t2.get());
    }

    {
      CreateTableRequest req;
      req.table_name = "idx_race_tbl";
      req.columns = {{0, "id", {TypeId::INT4}, false},
                     {1, "v", {TypeId::INT4}, true}};
      req.pk_column_names = {"id"};
      auto tbl = test_helpers::TestCreateTable(cat.get(), &mgr, req).value();

      // Concurrent conflicting `REPEATABLE READ` DDL mutating the same table
      // must fail at commit time with `40001 SERIALIZATION_FAILURE`.
      auto t1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateIndexRequest ireq1{.schema_name = "public",
                               .index_name = "idx_race_1",
                               .table_name = "idx_race_tbl",
                               .is_unique = false,
                               .if_not_exists = false,
                               .key_columns = {{1, false}}};
      CreateIndexRequest ireq2{.schema_name = "public",
                               .index_name = "idx_race_2",
                               .table_name = "idx_race_tbl",
                               .is_unique = false,
                               .if_not_exists = false,
                               .key_columns = {{1, false}}};
      ASSERT_TRUE(cat->CreateIndexInTxn(ireq1, t1.get()).ok());
      ASSERT_TRUE(cat->CreateIndexInTxn(ireq2, t2.get()).ok());
      ASSERT_TRUE(mgr.Commit(t1.get(), cat.get()).ok());
      Status c2 = mgr.Commit(t2.get(), cat.get());
      EXPECT_FALSE(c2.ok());
      EXPECT_EQ(c2.sql_state(), SqlState::SERIALIZATION_FAILURE);
      mgr.Abort(t2.get());

      // Concurrent duplicate index name across different tables under RR raises
      // `42710 DUPLICATE_OBJECT` via `ApplyIncrementalMetaDelta`.
      CreateTableRequest req_other;
      req_other.table_name = "idx_race_tbl2";
      req_other.columns = {{0, "id", {TypeId::INT4}, false},
                           {1, "v", {TypeId::INT4}, true}};
      req_other.pk_column_names = {"id"};
      ASSERT_TRUE(
          test_helpers::TestCreateTable(cat.get(), &mgr, req_other).ok());

      auto ti1 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto ti2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateIndexRequest idup1{.schema_name = "public",
                               .index_name = "shared_idx_name",
                               .table_name = "idx_race_tbl",
                               .is_unique = false,
                               .if_not_exists = false,
                               .key_columns = {{1, false}}};
      CreateIndexRequest idup2{.schema_name = "public",
                               .index_name = "shared_idx_name",
                               .table_name = "idx_race_tbl2",
                               .is_unique = false,
                               .if_not_exists = false,
                               .key_columns = {{1, false}}};
      ASSERT_TRUE(cat->CreateIndexInTxn(idup1, ti1.get()).ok());
      ASSERT_TRUE(cat->CreateIndexInTxn(idup2, ti2.get()).ok());
      ASSERT_TRUE(mgr.Commit(ti1.get(), cat.get()).ok());
      Status ci2 = mgr.Commit(ti2.get(), cat.get());
      EXPECT_FALSE(ci2.ok());
      EXPECT_EQ(ci2.sql_state(), SqlState::DUPLICATE_OBJECT);
      mgr.Abort(ti2.get());
      (void)tbl;
    }

    ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
}

TEST(CatalogTest, RyowCacheAbortEvictionHistoryRingGcAndTruncateSchemaHistory) {
  test::ScopedTempDir tmp("rocksql_catalog_mvcc_ring_hygiene_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();

    cat->SetOldestActiveReadTsCallback([&mgr](uint64_t exclude_tid) {
      return mgr.OldestActiveReadTsExcluding(exclude_tid);
    });
    mgr.SetPostAbortCallback(
        [&cat](uint64_t txn_id) { cat->OnTxnAborted(txn_id); });

    // 1. Aborted DDL transactions (both explicit `Abort()` and RAII
    //    `~Transaction()` auto-abort) evict `ryow_cache_` immediately with zero
    //    leaks.
    EXPECT_EQ(cat->RyowCacheSize(), 0u);
    for (int i = 0; i < 8; ++i) {
      auto txn = mgr.Begin();
      CreateTableRequest req;
      req.table_name = "aborted_t_" + std::to_string(i);
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      ASSERT_TRUE(cat->CreateTableInTxn(req, txn.get()).ok());
      ASSERT_TRUE(cat->View(txn.get()).GetTable("public", req.table_name).ok());
      EXPECT_EQ(cat->RyowCacheSize(), 1u);
      if (i % 2 == 0) {
        mgr.Abort(txn.get());
      } else {
        txn.reset();  // RAII auto-abort path.
      }
      EXPECT_EQ(cat->RyowCacheSize(), 0u);
    }

    // 2. `committed_history_` retains historical snapshots strictly while an
    //    older `REPEATABLE READ` reader pins `read_ts`, serves the exact
    //    historical catalog to that reader, and reclaims down to `1` snapshot
    //    via `PruneSnapshotHistory()` once the reader finishes (even without a
    //    subsequent DDL commit!).
    EXPECT_EQ(cat->SnapshotHistorySize(), 1u);

    auto long_reader = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    EXPECT_FALSE(cat->IsHistoricalSnapshot(long_reader.get()));

    uint32_t evo_tid = 0;
    for (int i = 0; i < 3; ++i) {
      CreateTableRequest req;
      req.table_name = "hist_t_" + std::to_string(i);
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      auto tbl = test_helpers::TestCreateTable(cat.get(), &mgr, req).value();
      if (i == 0) {
        evo_tid = tbl->table_id;
      }
    }

    EXPECT_GT(cat->SnapshotHistorySize(), 1u);
    EXPECT_TRUE(cat->IsHistoricalSnapshot(long_reader.get()));
    EXPECT_FALSE(
        cat->View(long_reader.get()).GetTable("public", "hist_t_0").ok());
    EXPECT_TRUE(cat->GetTable("public", "hist_t_0").ok());

    // Releasing `long_reader` and invoking `PruneSnapshotHistory(safe_gc_ts)`
    // immediately collapses `committed_history_` back to 1 snapshot.
    mgr.Abort(long_reader.get());
    long_reader.reset();
    cat->PruneSnapshotHistory(mgr.OldestActiveReadTs());
    EXPECT_EQ(cat->SnapshotHistorySize(), 1u);

    // 3. `RefreshEvolutionLayouts()` builds exact physical-to-logical mappings
    //    across multiple historical versions, and `TruncateTableInTxn()` clears
    //    `schema_history` cleanly.
    {
      auto base_tbl = cat->GetTableById(evo_tid).value();
      TableCatalogEntry evolved = *base_tbl;
      evolved.schema_history.push_back(
          SchemaVersionEntry{1, {base_tbl->columns[0].col_id}});
      ColumnDef added_col;
      added_col.col_id = evolved.next_col_id++;
      added_col.name = "extra";
      added_col.type = LogicalType{TypeId::INT4};
      added_col.nullable = true;
      added_col.missing_default_value = Value::MakeInt4(7);
      evolved.columns.push_back(added_col);
      evolved.schema_version = 2;
      evolved.RefreshEvolutionLayouts();

      const auto* layout_v1 = evolved.FindEvolutionLayout(1);
      ASSERT_NE(layout_v1, nullptr);
      ASSERT_EQ(layout_v1->logical_to_physical.size(), 2u);
      EXPECT_EQ(layout_v1->logical_to_physical[0].physical_slot, 0u);
      EXPECT_EQ(layout_v1->logical_to_physical[1].physical_slot,
                EvolvedColumnBinding::kAbsentSlot);
      EXPECT_EQ(layout_v1->logical_to_physical[1].default_value.GetInt4(), 7);

      auto txn = mgr.Begin();
      TableOverlayMutationFlags flags;
      ASSERT_TRUE(cat->StageTableMutationInTxn(
                         txn.get(),
                         std::make_shared<const TableCatalogEntry>(evolved),
                         flags)
                      .ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      EXPECT_EQ(cat->GetTableById(evo_tid).value()->schema_history.size(), 1u);

      auto trunc_txn = mgr.Begin();
      ASSERT_TRUE(cat->TruncateTableInTxn(evo_tid, trunc_txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(trunc_txn.get(), cat.get()).ok());

      auto post_trunc = cat->GetTableById(evo_tid).value();
      EXPECT_TRUE(post_trunc->schema_history.empty());
      EXPECT_FALSE(post_trunc->columns[1].missing_default_value.has_value());
    }

    mgr.SetPostAbortCallback(nullptr);
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
}

TEST(CatalogTest, RepeatableReadCrossObjectAndSchemaReferentialGuards) {
  test::ScopedTempDir tmp("rocksql_catalog_rr_referential_guards_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), /*sync_wal=*/false);
    auto cat = Catalog::Load(eng.get(), /*sync_wal=*/false).value();
    cat->SetOldestActiveReadTsCallback([&mgr](uint64_t exclude_tid) {
      return mgr.OldestActiveReadTsExcluding(exclude_tid);
    });

    // Seed shared base table `public.base_t` for extended-stats tests.
    CreateTableRequest base_req;
    base_req.table_name = "base_t";
    base_req.columns = {{0, "id", {TypeId::INT4}, false},
                        {1, "a", {TypeId::INT4}, true},
                        {2, "b", {TypeId::INT4}, true}};
    base_req.pk_column_names = {"id"};
    auto base_tbl =
        test_helpers::TestCreateTable(cat.get(), &mgr, base_req).value();
    const uint32_t base_tid = base_tbl->table_id;
    const uint32_t col_a_id = base_tbl->columns[1].col_id;
    const uint32_t col_b_id = base_tbl->columns[2].col_id;

    // 1. Concurrent RR `DROP SCHEMA` vs `CREATE STATISTICS` in BOTH commit
    //    orders -> second committer raises `40001 SERIALIZATION_FAILURE` with
    //    zero orphaned extended stats.
    for (int order = 0; order < 2; ++order) {
      const std::string sch = "st_sch_" + std::to_string(order);
      const std::string stat_name = "st_obj_" + std::to_string(order);
      {
        auto t = mgr.Begin();
        ASSERT_TRUE(cat->CreateSchemaInTxn(sch, false, t.get()).ok());
        ASSERT_TRUE(mgr.Commit(t.get(), cat.get()).ok());
      }

      auto t_drop = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t_stat = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(cat->DropSchemaInTxn(sch, false, t_drop.get()).ok());
      CreateExtendedStatRequest esreq;
      esreq.schema_name = sch;
      esreq.stat_name = stat_name;
      esreq.table_id = base_tid;
      esreq.col_ids = {col_a_id, col_b_id};
      ASSERT_TRUE(cat->CreateExtendedStatInTxn(esreq, t_stat.get()).ok());

      if (order == 0) {
        ASSERT_TRUE(mgr.Commit(t_drop.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_stat.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_stat.get());
        EXPECT_FALSE(cat->SchemaExists(sch));
        EXPECT_FALSE(cat->GetExtendedStat(sch, stat_name).ok());
      } else {
        ASSERT_TRUE(mgr.Commit(t_stat.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_drop.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_drop.get());
        EXPECT_TRUE(cat->SchemaExists(sch));
        EXPECT_TRUE(cat->GetExtendedStat(sch, stat_name).ok());
      }
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 2. Concurrent RR `ALTER SCHEMA RENAME` vs `CREATE TABLE` in BOTH commit
    //    orders -> second committer raises `40001 SERIALIZATION_FAILURE` with
    //    zero objects orphaned under the old schema name.
    for (int order = 0; order < 2; ++order) {
      const std::string old_s = "ren_old_" + std::to_string(order);
      const std::string new_s = "ren_new_" + std::to_string(order);
      const std::string tbl_name = "t_in_ren_" + std::to_string(order);
      {
        auto t = mgr.Begin();
        ASSERT_TRUE(cat->CreateSchemaInTxn(old_s, false, t.get()).ok());
        ASSERT_TRUE(mgr.Commit(t.get(), cat.get()).ok());
      }

      auto t_ren = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t_ct = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(cat->RenameSchemaInTxn(old_s, new_s, t_ren.get()).ok());
      CreateTableRequest req;
      req.schema_name = old_s;
      req.table_name = tbl_name;
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      ASSERT_TRUE(cat->CreateTableInTxn(req, t_ct.get()).ok());

      if (order == 0) {
        ASSERT_TRUE(mgr.Commit(t_ren.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_ct.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_ct.get());
        EXPECT_FALSE(cat->SchemaExists(old_s));
        EXPECT_TRUE(cat->SchemaExists(new_s));
        EXPECT_FALSE(cat->GetTable(old_s, tbl_name).ok());
      } else {
        ASSERT_TRUE(mgr.Commit(t_ct.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_ren.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_ren.get());
        EXPECT_TRUE(cat->SchemaExists(old_s));
        EXPECT_FALSE(cat->SchemaExists(new_s));
        EXPECT_TRUE(cat->GetTable(old_s, tbl_name).ok());
      }
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 3. Concurrent RR `DROP TABLE` vs `CREATE VIEW` in BOTH commit orders ->
    //    second committer raises `40001 SERIALIZATION_FAILURE` with zero
    //    dangling view dependencies.
    for (int order = 0; order < 2; ++order) {
      const std::string tname = "view_base_" + std::to_string(order);
      const std::string vname = "view_dep_" + std::to_string(order);
      CreateTableRequest req;
      req.table_name = tname;
      req.columns = {{0, "id", {TypeId::INT4}, false}};
      req.pk_column_names = {"id"};
      const uint32_t tid =
          test_helpers::TestCreateTable(cat.get(), &mgr, req).value()->table_id;

      auto t_drop = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t_view = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(
          cat->DropTableInTxn("public", tname, false, t_drop.get()).ok());
      CreateViewRequest vreq;
      vreq.view_name = vname;
      vreq.query_sql = "SELECT id FROM public." + tname;
      vreq.columns = {{"id", {TypeId::INT4}}};
      vreq.dep_table_ids = {tid};
      ASSERT_TRUE(cat->CreateViewInTxn(vreq, t_view.get()).ok());

      if (order == 0) {
        ASSERT_TRUE(mgr.Commit(t_drop.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_view.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_view.get());
        EXPECT_FALSE(cat->GetTable("public", tname).ok());
        EXPECT_FALSE(cat->GetView("public", vname).ok());
      } else {
        ASSERT_TRUE(mgr.Commit(t_view.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_drop.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_drop.get());
        EXPECT_TRUE(cat->GetTable("public", tname).ok());
        EXPECT_TRUE(cat->GetView("public", vname).ok());
      }
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 4. Concurrent RR `CREATE TABLE child REFERENCES parent(id)` vs `DROP
    //    TABLE parent` in BOTH commit orders -> second committer raises `40001
    //    SERIALIZATION_FAILURE` with zero dangling FK references.
    for (int order = 0; order < 2; ++order) {
      const std::string pname = "fk_par_" + std::to_string(order);
      const std::string cname = "fk_chd_" + std::to_string(order);
      CreateTableRequest preq;
      preq.table_name = pname;
      preq.columns = {{0, "id", {TypeId::INT4}, false}};
      preq.pk_column_names = {"id"};
      ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, preq).ok());

      auto t_drop = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      auto t_chd = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      ASSERT_TRUE(
          cat->DropTableInTxn("public", pname, false, t_drop.get()).ok());
      CreateTableRequest creq;
      creq.table_name = cname;
      creq.columns = {{0, "id", {TypeId::INT4}, false},
                      {1, "pid", {TypeId::INT4}, true}};
      creq.pk_column_names = {"id"};
      creq.foreign_keys.push_back(
          CreateTableForeignKeySpec{"fk_" + cname,
                                    {"pid"},
                                    "public",
                                    pname,
                                    {"id"},
                                    ForeignKeyAction::NO_ACTION,
                                    ForeignKeyAction::NO_ACTION});
      ASSERT_TRUE(cat->CreateTableInTxn(creq, t_chd.get()).ok());

      if (order == 0) {
        ASSERT_TRUE(mgr.Commit(t_drop.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_chd.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_chd.get());
        EXPECT_FALSE(cat->GetTable("public", pname).ok());
        EXPECT_FALSE(cat->GetTable("public", cname).ok());
      } else {
        ASSERT_TRUE(mgr.Commit(t_chd.get(), cat.get()).ok());
        Status st2 = mgr.Commit(t_drop.get(), cat.get());
        EXPECT_FALSE(st2.ok());
        EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE);
        mgr.Abort(t_drop.get());
        EXPECT_TRUE(cat->GetTable("public", pname).ok());
        EXPECT_TRUE(cat->GetTable("public", cname).ok());
      }
      ExpectDerivedIndexesMatchRebuild(*cat->store()->CommittedSnapshot());
    }

    // 5. Upfront `CheckTableWriteCompatible` in `CreateExtendedStatInTxn` and
    //    `DropExtendedStatInTxn` rejects stale RR snapshots immediately (`40001`).
    {
      CreateTableRequest st_tbl_req;
      st_tbl_req.table_name = "st_compat_t";
      st_tbl_req.columns = {{0, "id", {TypeId::INT4}, false},
                            {1, "x", {TypeId::INT4}, true},
                            {2, "y", {TypeId::INT4}, true}};
      st_tbl_req.pk_column_names = {"id"};
      auto tbl =
          test_helpers::TestCreateTable(cat.get(), &mgr, st_tbl_req).value();
      {
        auto t = mgr.Begin();
        CreateExtendedStatRequest init_st;
        init_st.stat_name = "st_compat_existing";
        init_st.table_id = tbl->table_id;
        init_st.col_ids = {tbl->columns[1].col_id, tbl->columns[2].col_id};
        ASSERT_TRUE(cat->CreateExtendedStatInTxn(init_st, t.get()).ok());
        ASSERT_TRUE(mgr.Commit(t.get(), cat.get()).ok());
      }

      auto rr_stale = mgr.Begin(IsolationLevel::REPEATABLE_READ);
      CreateIndexRequest ireq{.schema_name = "public",
                              .index_name = "idx_st_compat_x",
                              .table_name = "st_compat_t",
                              .is_unique = false,
                              .if_not_exists = false,
                              .key_columns = {{1, false}}};
      ASSERT_TRUE(test_helpers::TestCreateIndex(cat.get(), &mgr, ireq).ok());

      CreateExtendedStatRequest new_st;
      new_st.stat_name = "st_compat_new";
      new_st.table_id = tbl->table_id;
      new_st.col_ids = {tbl->columns[1].col_id, tbl->columns[2].col_id};
      auto c_res = cat->CreateExtendedStatInTxn(new_st, rr_stale.get());
      EXPECT_FALSE(c_res.ok());
      EXPECT_EQ(c_res.status().sql_state(), SqlState::SERIALIZATION_FAILURE);

      Status d_res = cat->DropExtendedStatInTxn("public", "st_compat_existing",
                                                false, rr_stale.get());
      EXPECT_FALSE(d_res.ok());
      EXPECT_EQ(d_res.sql_state(), SqlState::SERIALIZATION_FAILURE);
      mgr.Abort(rr_stale.get());
    }

    cat->SetOldestActiveReadTsCallback(nullptr);
  }
}

TEST(CatalogTest, HistoricalSnapshotIsolatesPostDdlTableStats) {
  test::ScopedTempDir tmp("rocksql_catalog_hist_stats_isolation_test");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get(), false).value();
    TxnManager mgr(eng.get(), false);
    cat->SetOldestActiveReadTsCallback([&mgr](uint64_t exclude_txn_id) {
      return mgr.OldestActiveReadTsExcluding(exclude_txn_id);
    });

    auto create_simple = [&](const std::string& name) {
      CreateTableRequest req;
      req.table_name = name;
      req.columns = {{0, "id", {TypeId::INT4}, false},
                     {1, "v", {TypeId::INT4}, true}};
      req.pk_column_names = {"id"};
      return test_helpers::TestCreateTable(cat.get(), &mgr, req).value();
    };

    auto tbl_trunc = create_simple("hist_trunc");
    auto tbl_alter = create_simple("hist_alter");
    auto tbl_other = create_simple("hist_other");

    auto publish_rows = [&](uint32_t tid, uint64_t rows) {
      TableStats st;
      st.table_id = tid;
      st.row_count = rows;
      ASSERT_TRUE(cat->UpdateTableStats(st).ok());
    };
    publish_rows(tbl_trunc->table_id, 500);
    publish_rows(tbl_alter->table_id, 400);
    publish_rows(tbl_other->table_id, 300);

    // Open a historical `REPEATABLE READ` snapshot before any DDL.
    auto rr_txn = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(cat->GetTableStats(tbl_trunc->table_id, rr_txn.get()), nullptr);
    ASSERT_NE(cat->GetLiveTableStats(tbl_trunc->table_id, rr_txn.get()).base,
              nullptr);

    // 1. Commit `TRUNCATE` on `hist_trunc` and publish new post-`TRUNCATE`
    //    stats (`row_count = 1`).
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      ASSERT_TRUE(
          cat->TruncateTableInTxn(tbl_trunc->table_id, ddl_txn.get()).ok());
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }
    publish_rows(tbl_trunc->table_id, 1);

    // Latest snapshot observes `row_count == 1`, while pre-DDL `rr_txn` sees
    // null/empty stats (never leaking post-`TRUNCATE` row count).
    ASSERT_NE(cat->GetTableStats(tbl_trunc->table_id), nullptr);
    EXPECT_EQ(cat->GetTableStats(tbl_trunc->table_id)->row_count, 1u);
    EXPECT_EQ(cat->GetTableStats(tbl_trunc->table_id, rr_txn.get()), nullptr);
    EXPECT_EQ(cat->GetLiveTableStats(tbl_trunc->table_id, rr_txn.get()).base,
              nullptr);

    // Unaffected table `hist_other` still serves stats to `rr_txn`.
    ASSERT_NE(cat->GetTableStats(tbl_other->table_id, rr_txn.get()), nullptr);
    EXPECT_EQ(cat->GetTableStats(tbl_other->table_id, rr_txn.get())->row_count,
              300u);
    ASSERT_NE(cat->GetLiveTableStats(tbl_other->table_id, rr_txn.get()).base,
              nullptr);

    // 2. Commit schema-changing `ALTER COLUMN TYPE` (INT4 -> TEXT) on
    //    `hist_alter` and publish fresh post-`ALTER` stats.
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur =
          cat->GetTableById(tbl_alter->table_id, {ddl_txn.get()}).value();
      auto altered = std::make_shared<TableCatalogEntry>(*cur);
      altered->columns[1].type = LogicalType{TypeId::TEXT};
      altered->schema_version += 1;
      TableOverlayMutationFlags flags;
      flags.clear_stats = true;
      flags.row_layout_rewritten = true;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), altered, flags).ok());
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }
    publish_rows(tbl_alter->table_id, 400);

    ASSERT_NE(cat->GetTableStats(tbl_alter->table_id), nullptr);
    EXPECT_EQ(cat->GetTableStats(tbl_alter->table_id, rr_txn.get()), nullptr);
    EXPECT_EQ(cat->GetLiveTableStats(tbl_alter->table_id, rr_txn.get()).base,
              nullptr);

    // 3. A fresh post-DDL `REPEATABLE READ` transaction sees the updated stats.
    auto fresh_rr = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(cat->GetTableStats(tbl_trunc->table_id, fresh_rr.get()), nullptr);
    EXPECT_EQ(
        cat->GetTableStats(tbl_trunc->table_id, fresh_rr.get())->row_count, 1u);
    ASSERT_NE(cat->GetTableStats(tbl_alter->table_id, fresh_rr.get()), nullptr);
    EXPECT_EQ(
        cat->GetTableStats(tbl_alter->table_id, fresh_rr.get())->row_count,
        400u);

    mgr.Abort(fresh_rr.get());
    mgr.Abort(rr_txn.get());
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
}

TEST(CatalogTest, AllocateSidecarArtifactIdPersistsAcrossRestart) {
  const test::ScopedTempDir tmp("catalog_alloc_sidecar_id");
  uint64_t r1 = 0;
  uint64_t r2 = 0;

  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get()).value();

    auto res1 = cat->AllocateSidecarArtifactId();
    ASSERT_TRUE(res1.ok()) << res1.status().message();
    r1 = res1.value();
    EXPECT_GE(r1, 1u);

    auto res2 = cat->AllocateSidecarArtifactId();
    ASSERT_TRUE(res2.ok()) << res2.status().message();
    r2 = res2.value();
    EXPECT_EQ(r2, r1 + 1);

    auto persisted = eng->GetSys(Catalog::kNextSidecarArtifactIdKey);
    ASSERT_TRUE(persisted.ok());
    ASSERT_TRUE(persisted.value().has_value());
    EXPECT_EQ(*persisted.value(), std::to_string(r2 + 1));
    EXPECT_STREQ(Catalog::kNextSidecarArtifactIdKey,
                 "seq:next_sidecar_artifact_id");
  }

  // Reopen fresh from disk: the next allocated ID must remain strictly greater
  // than all previously allocated IDs even though no table committed them.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get()).value();

    auto res3 = cat->AllocateSidecarArtifactId();
    ASSERT_TRUE(res3.ok()) << res3.status().message();
    EXPECT_GT(res3.value(), r2);
  }
}

TEST(CatalogTest, TableEpochPairReplicaOnlyIsolationAndMixedAlter) {
  const test::ScopedTempDir tmp("catalog_table_epoch_pair");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get());
    auto cat = Catalog::Load(eng.get()).value();
    cat->SetOldestActiveReadTsCallback([&](uint64_t exclude_id) {
      return mgr.OldestActiveReadTsExcluding(exclude_id);
    });

    std::shared_ptr<const TableCatalogEntry> tbl;
    {
      auto create_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto res = cat->CreateTableInTxn(
          CreateTableRequest{
              "public",
              "t_rep",
              {
                  ColumnDef{0, "id", LogicalType{TypeId::INT4}, false},
                  ColumnDef{1, "v", LogicalType{TypeId::INT4}, true},
              },
              {"id"},
          },
          create_txn.get());
      ASSERT_TRUE(res.ok()) << res.status().message();
      tbl = std::move(res).value();
      ASSERT_TRUE(mgr.Commit(create_txn.get(), cat.get()).ok());
    }
    ASSERT_NE(tbl, nullptr);
    const uint32_t tid = tbl->table_id;

    // Publish initial stats so we can verify `replica_only` keeps them visible
    // to pre-existing `REPEATABLE READ` snapshots.
    TableStats stats;
    stats.table_id = tid;
    stats.row_count = 500;
    stats.column_stats = {
        ColumnStats{.col_id = 0,
                    .null_frac = 0.0,
                    .ndv = 500,
                    .min_val = Value::MakeInt4(1),
                    .max_val = Value::MakeInt4(500)},
        ColumnStats{.col_id = 1,
                    .null_frac = 0.0,
                    .ndv = 500,
                    .min_val = Value::MakeInt4(1),
                    .max_val = Value::MakeInt4(500)},
    };
    ASSERT_TRUE(cat->UpdateTableStats(stats).ok());

    EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 1u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 1u);

    // Start a concurrent `REPEATABLE READ` OLTP writer before enabling the
    // columnar replica.
    auto rr_writer = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(rr_writer, nullptr);

    // 1. Pure `replica_only` mutation: bumps ONLY `replica_epoch` (`1 -> 2`)
    //    and leaves `schema_epoch` unchanged (`1`).
    const uint64_t rid1 = cat->AllocateSidecarArtifactId().value();
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tid, {ddl_txn.get()}).value();
      auto updated = std::make_shared<TableCatalogEntry>(*cur);
      updated->columnar_mode = ColumnarStorageMode::REPLICA;
      updated->columnar_options = ColumnarStorageOptions{
          .row_group_target_rows = 65536,
          .compression = ColumnarCompression::ZSTD,
      };
      updated->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = rid1,
          .state = ColumnarReplicaState::READY,
      };
      TableOverlayMutationFlags flags;
      flags.replica_only = true;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), updated, flags).ok());
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }

    EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 1u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 2u);
    EXPECT_EQ(cat->GetTableSchemaEpoch(tid, rr_writer.get()), 1u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid, rr_writer.get()), 1u);

    // Concurrent `REPEATABLE READ` writer remains write-compatible (no `40001`)
    // and continues observing table statistics!
    EXPECT_TRUE(cat->CheckTableWriteCompatible(tid, *rr_writer).ok());
    ASSERT_NE(cat->GetTableStats(tid, rr_writer.get()), nullptr);
    EXPECT_EQ(cat->GetTableStats(tid, rr_writer.get())->row_count, 500u);

    // 2. Multi-action transaction combining schema DDL + `replica_only` update
    //    MUST bump BOTH `schema_epoch` (`1 -> 2`) and `replica_epoch` (`2 -> 3`).
    const uint64_t rid2 = cat->AllocateSidecarArtifactId().value();
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tid, {ddl_txn.get()}).value();
      auto added_col = std::make_shared<TableCatalogEntry>(*cur);
      added_col->columns.push_back(
          ColumnDef{2, "extra", LogicalType{TypeId::INT4}, true});
      added_col->next_col_id = 3;
      TableOverlayMutationFlags schema_flags;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), added_col, schema_flags)
              .ok());

      auto cur2 = cat->GetTableById(tid, {ddl_txn.get()}).value();
      auto rep_upd = std::make_shared<TableCatalogEntry>(*cur2);
      rep_upd->columnar_mode = ColumnarStorageMode::REPLICA;
      rep_upd->columnar_options = ColumnarStorageOptions{
          .row_group_target_rows = 32768,
          .compression = ColumnarCompression::LZ4,
      };
      rep_upd->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = rid2,
          .state = ColumnarReplicaState::READY,
      };
      TableOverlayMutationFlags rep_flags;
      rep_flags.replica_only = true;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), rep_upd, rep_flags).ok());
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }

    EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 2u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 3u);

    // Now the pre-schema-DDL `REPEATABLE READ` writer fails compatibility with
    // `40001 SERIALIZATION_FAILURE` and hides post-schema stats.
    Status compat = cat->CheckTableWriteCompatible(tid, *rr_writer);
    EXPECT_FALSE(compat.ok());
    EXPECT_EQ(compat.sql_state(), SqlState::SERIALIZATION_FAILURE);
    EXPECT_EQ(cat->GetTableStats(tid, rr_writer.get()), nullptr);

    mgr.Abort(rr_writer.get());

    // 3. Combining a `replica_only` `StageTableMutationInTxn` with a direct
    //    table-mutating DDL (`CreateIndexInTxn`) in the same transaction MUST
    //    still bump `schema_epoch` (`2 -> 3`) and `replica_epoch` (`3 -> 4`),
    //    and reject concurrent `REPEATABLE READ` writers with `40001`.
    auto rr_writer2 = mgr.Begin(IsolationLevel::REPEATABLE_READ);
    ASSERT_NE(rr_writer2, nullptr);

    const uint64_t rid3 = cat->AllocateSidecarArtifactId().value();
    {
      auto ddl_txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tid, {ddl_txn.get()}).value();
      auto rep_upd = std::make_shared<TableCatalogEntry>(*cur);
      rep_upd->columnar_mode = ColumnarStorageMode::REPLICA;
      rep_upd->columnar_options = ColumnarStorageOptions{
          .row_group_target_rows = 16384,
          .compression = ColumnarCompression::NONE,
      };
      rep_upd->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = rid3,
          .state = ColumnarReplicaState::READY,
      };
      TableOverlayMutationFlags rep_flags;
      rep_flags.replica_only = true;
      ASSERT_TRUE(
          cat->StageTableMutationInTxn(ddl_txn.get(), rep_upd, rep_flags).ok());

      CreateIndexRequest idx_req;
      idx_req.schema_name = "public";
      idx_req.index_name = "idx_t_rep_v";
      idx_req.table_name = "t_rep";
      idx_req.is_unique = false;
      idx_req.key_columns = {IndexColumnDef{1, false}};
      auto idx_res = cat->CreateIndexInTxn(idx_req, ddl_txn.get());
      ASSERT_TRUE(idx_res.ok()) << idx_res.status().message();
      ASSERT_TRUE(mgr.Commit(ddl_txn.get(), cat.get()).ok());
    }

    EXPECT_EQ(cat->GetTableSchemaEpoch(tid), 3u);
    EXPECT_EQ(cat->GetTableReplicaEpoch(tid), 4u);
    Status compat2 = cat->CheckTableWriteCompatible(tid, *rr_writer2);
    EXPECT_FALSE(compat2.ok());
    EXPECT_EQ(compat2.sql_state(), SqlState::SERIALIZATION_FAILURE);

    mgr.Abort(rr_writer2.get());
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
}

TEST(CatalogTest, DeferredDropColumnarOnlyPersistenceAndPostCommitCallback) {
  const test::ScopedTempDir tmp("catalog_deferred_drop_columnar_only");
  uint64_t retired_rid = 0;
  uint64_t disable_commit_ts = 0;
  uint64_t dropped_drop_id = 0;

  // 1. Create a table with a READY columnar replica, then disable it via
  //    `StageTableMutationInTxn` (`replica_only = true`, empty KV ranges,
  //    non-empty `retired_sidecars`). Verify it persists to
  //    `cf_sys["gc_drop:<id>"]` without reclaiming before `disable_commit_ts`.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get());
    auto cat = Catalog::Load(eng.get()).value();

    std::shared_ptr<const TableCatalogEntry> tbl;
    {
      auto txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto res = cat->CreateTableInTxn(
          CreateTableRequest{
              "public",
              "t_col_drop",
              {ColumnDef{0, "id", LogicalType{TypeId::INT4}, false}},
              {"id"},
          },
          txn.get());
      ASSERT_TRUE(res.ok()) << res.status().message();
      tbl = std::move(res).value();
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
    }

    retired_rid = cat->AllocateSidecarArtifactId().value();
    {
      auto txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tbl->table_id, {txn.get()}).value();
      auto upd = std::make_shared<TableCatalogEntry>(*cur);
      upd->columnar_mode = ColumnarStorageMode::REPLICA;
      upd->columnar_options = ColumnarStorageOptions{};
      upd->columnar_replica = ColumnarReplicaRuntime{
          .replica_id = retired_rid,
          .state = ColumnarReplicaState::READY,
      };
      TableOverlayMutationFlags flags;
      flags.replica_only = true;
      ASSERT_TRUE(cat->StageTableMutationInTxn(txn.get(), upd, flags).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
    }

    // Disable columnar replica -> columnar-only deferred drop (0 KV ranges).
    {
      auto txn = mgr.Begin(IsolationLevel::READ_COMMITTED);
      auto cur = cat->GetTableById(tbl->table_id, {txn.get()}).value();
      auto upd = std::make_shared<TableCatalogEntry>(*cur);
      upd->columnar_mode = ColumnarStorageMode::NONE;
      upd->columnar_options.reset();
      upd->columnar_replica.reset();
      TableOverlayMutationFlags flags;
      flags.replica_only = true;
      flags.retired_sidecars = {
          RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, retired_rid}};
      ASSERT_TRUE(cat->StageTableMutationInTxn(txn.get(), upd, flags).ok());
      ASSERT_TRUE(mgr.Commit(txn.get(), cat.get()).ok());
      disable_commit_ts = mgr.CurrentTimestamp();
    }

    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_FALSE(cat->HasReclaimableDeferredDrops(disable_commit_ts - 1));
    EXPECT_TRUE(cat->HasReclaimableDeferredDrops(disable_commit_ts));

    // Confirm persisted `gc_drop:*` record exists in `cf_sys` and capture its
    // `drop_id` for crash-order verification after restart.
    auto sys_it = eng->NewSysPrefixIterator(Catalog::kGcDropKeyPrefix);
    sys_it->Seek(Catalog::kGcDropKeyPrefix);
    ASSERT_TRUE(sys_it->Valid());
    auto decoded =
        catalog_detail::DeserializeDeferredDropProto(sys_it->Value());
    ASSERT_TRUE(decoded.ok()) << decoded.status().message();
    EXPECT_TRUE(decoded.value().data_delete_ranges.empty());
    EXPECT_EQ(decoded.value().retired_sidecars,
              (std::vector<RetiredSidecarArtifact>{RetiredSidecarArtifact{
                  SidecarKind::COLUMNAR_REPLICA, retired_rid}}));
    dropped_drop_id = decoded.value().drop_id;
  }

  // 2. Reopen across simulated restart:
  //    - Pending columnar-only drop survives restart.
  //    - `AllocateSidecarArtifactId()` stays strictly above `retired_rid`.
  //    - `ReclaimDeferredDrops` deletes `cf_sys["gc_drop:<id>"]` BEFORE
  //      invoking `columnar_drop_cb_`, and does NOT bump `ddl_delete_gen()`.
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    auto cat = Catalog::Load(eng.get()).value();

    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);
    EXPECT_EQ(eng->ddl_delete_gen(), 0u);

    const uint64_t next_rid = cat->AllocateSidecarArtifactId().value();
    EXPECT_GT(next_rid, retired_rid);

    std::vector<RetiredSidecarArtifact> callback_artifacts;
    bool sys_deleted_before_cb = false;
    cat->SetSidecarDropCallback([&](SidecarKind kind, uint64_t aid) {
      callback_artifacts.push_back(RetiredSidecarArtifact{kind, aid});
      auto check = eng->GetSys(Catalog::GcDropMetaKey(dropped_drop_id));
      ASSERT_TRUE(check.ok());
      sys_deleted_before_cb = !check.value().has_value();
    });

    // Watermark below `disable_commit_ts`: must not reclaim yet.
    auto early = cat->ReclaimDeferredDrops(disable_commit_ts - 1);
    ASSERT_TRUE(early.ok());
    EXPECT_EQ(early.value().reclaimed_entries, 0u);
    EXPECT_TRUE(callback_artifacts.empty());
    EXPECT_EQ(cat->PendingDeferredDropCount(), 1u);

    // Watermark at `disable_commit_ts`: reclaims atomically, invokes callback
    // strictly after `cf_sys` deletion, and leaves `ddl_delete_gen()` at 0.
    auto reclaimed = cat->ReclaimDeferredDrops(disable_commit_ts);
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_TRUE(reclaimed.value().ranges.empty());
    const std::vector<RetiredSidecarArtifact> expected_retired{
        RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, retired_rid}};
    EXPECT_EQ(reclaimed.value().retired_sidecars, expected_retired);
    EXPECT_EQ(callback_artifacts, expected_retired);
    EXPECT_TRUE(sys_deleted_before_cb);
    EXPECT_EQ(eng->ddl_delete_gen(), 0u);
    EXPECT_EQ(cat->PendingDeferredDropCount(), 0u);
  }
}

TEST(CatalogTest, DeferredDropMultiKindSidecarProtoRoundTripAndReclaim) {
  // Verify Protobuf round-trip across all five `SidecarKind` values and
  // unified `SetSidecarDropCallback` dispatch.
  DeferredDropEntry entry;
  entry.drop_id = 7;
  entry.drop_ts = 100;
  entry.retired_sidecars = {
      RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, 11},
      RetiredSidecarArtifact{SidecarKind::VECTOR_INDEX, 22},
      RetiredSidecarArtifact{SidecarKind::TEXT_INDEX, 33},
      RetiredSidecarArtifact{SidecarKind::GRAPH_INDEX, 44},
      RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, 55},
  };

  auto raw = catalog_detail::SerializeDeferredDropProto(entry);
  ASSERT_TRUE(raw.ok()) << raw.status().message();
  auto decoded =
      catalog_detail::DeserializeDeferredDropProto(raw.value(), entry.drop_id);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  EXPECT_EQ(decoded.value().drop_id, 7u);
  EXPECT_EQ(decoded.value().drop_ts, 100u);
  EXPECT_EQ(decoded.value().retired_sidecars, entry.retired_sidecars);

  const test::ScopedTempDir tmp("catalog_deferred_drop_multikind");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    DeferredDropQueue queue(eng.get());
    StorageWriteBatch batch = eng->NewWriteBatch();
    DeferredDropEntry staged;
    ASSERT_TRUE(queue
                    .StageDeferredDrop(/*drop_ts=*/50, /*ranges=*/{}, &batch,
                                       &staged, entry.retired_sidecars)
                    .ok());
    ASSERT_TRUE(eng->WriteBatch(&batch, /*sync_wal=*/false).ok());
    queue.OnCommitted(std::move(staged));

    EXPECT_EQ(queue.MaxRetiredArtifactId(), 55u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::COLUMNAR_REPLICA), 11u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::VECTOR_INDEX), 22u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::TEXT_INDEX), 33u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::GRAPH_INDEX), 44u);
    EXPECT_EQ(queue.MaxRetiredArtifactId(SidecarKind::SPATIAL_INDEX), 55u);

    std::vector<RetiredSidecarArtifact> dispatched;
    queue.SetSidecarDropCallback([&](SidecarKind kind, uint64_t aid) {
      dispatched.push_back(RetiredSidecarArtifact{kind, aid});
    });

    auto reclaimed = queue.Reclaim(50);
    ASSERT_TRUE(reclaimed.ok()) << reclaimed.status().message();
    EXPECT_EQ(reclaimed.value().reclaimed_entries, 1u);
    EXPECT_EQ(reclaimed.value().retired_sidecars, entry.retired_sidecars);
    EXPECT_EQ(dispatched, entry.retired_sidecars);
  }
}

TEST(CatalogTest, StripedSnapshotLockConcurrentReadersAndDdlWriters) {
  static_assert(alignof(CatalogStore::StripedSnapshotLock) == 128);
  static_assert(sizeof(CatalogStore::StripedSnapshotLock) ==
                CatalogStore::StripedSnapshotLock::kNumStripes * 128);

  const test::ScopedTempDir tmp("catalog_striped_snapshot_lock");
  {
    auto eng = RocksEngine::Open(tmp.string()).value();
    TxnManager mgr(eng.get(), false);
    auto cat = Catalog::Load(eng.get(), false).value();
    cat->SetOldestActiveReadTsCallback([&](uint64_t exclude_id) {
      return mgr.OldestActiveReadTsExcluding(exclude_id);
    });

    CreateTableRequest seed_req;
    seed_req.table_name = "seed_tbl";
    seed_req.columns = {{0, "id", {TypeId::INT4}, false},
                        {1, "v", {TypeId::INT4}, true}};
    seed_req.pk_column_names = {"id"};
    auto seed_tbl = test_helpers::TestCreateTable(cat.get(), &mgr, seed_req);
    ASSERT_TRUE(seed_tbl.ok()) << seed_tbl.status().message();
    const uint32_t seed_tid = seed_tbl.value()->table_id;

    const uint64_t initial_ddl_epoch = cat->ddl_epoch(nullptr);
    const uint64_t initial_schema_epoch = cat->schema_ddl_epoch(nullptr);

    constexpr int kReaderThreads = 8;
    constexpr int kDdlCommits = 40;
    std::atomic<bool> writer_done{false};
    std::atomic<int> start_barrier{0};

    std::vector<std::thread> readers;
    readers.reserve(kReaderThreads);
    for (int t = 0; t < kReaderThreads; ++t) {
      readers.emplace_back([&, t]() {
        start_barrier.fetch_add(1, std::memory_order_acq_rel);
        while (start_barrier.load(std::memory_order_acquire) <
               kReaderThreads + 1) {
          std::this_thread::yield();
        }

        uint64_t prev_latest_ddl_epoch = initial_ddl_epoch;
        uint64_t prev_latest_schema_epoch = initial_schema_epoch;
        uint64_t iter = 0;

        // Run at least 64 iterations so every thread exercises >= 64 distinct
        // `txn_id` hints across all 64 stripes even if the writer finishes fast.
        while (!writer_done.load(std::memory_order_acquire) || iter < 64) {
          const IsolationLevel iso = (iter % 2 == 0)
                                         ? IsolationLevel::READ_COMMITTED
                                         : IsolationLevel::REPEATABLE_READ;
          auto txn = mgr.Begin(iso);
          ASSERT_NE(txn, nullptr);

          auto [vis, committed] =
              cat->store()->VisibleAndCommittedSnapshots(txn.get());
          ASSERT_NE(vis, nullptr);
          ASSERT_NE(committed, nullptr);
          EXPECT_GE(committed->ddl_epoch, vis->ddl_epoch);
          EXPECT_GE(committed->schema_ddl_epoch, vis->schema_ddl_epoch);
          EXPECT_TRUE(vis->tables_by_id.contains(seed_tid));
          EXPECT_TRUE(committed->tables_by_id.contains(seed_tid));

          auto latest_ryow = cat->store()->LatestSnapshotWithRyow(txn.get());
          ASSERT_NE(latest_ryow, nullptr);
          EXPECT_TRUE(latest_ryow->tables_by_id.contains(seed_tid));
          EXPECT_GE(latest_ryow->ddl_epoch, prev_latest_ddl_epoch);
          EXPECT_GE(latest_ryow->schema_ddl_epoch, prev_latest_schema_epoch);
          prev_latest_ddl_epoch = latest_ryow->ddl_epoch;
          prev_latest_schema_epoch = latest_ryow->schema_ddl_epoch;

          const uint64_t txn_ddl_ep = cat->store()->ddl_epoch(txn.get());
          const uint64_t txn_schema_ep =
              cat->store()->schema_ddl_epoch(txn.get());
          const uint64_t null_ddl_ep = cat->store()->ddl_epoch(nullptr);
          const uint64_t null_schema_ep =
              cat->store()->schema_ddl_epoch(nullptr);
          EXPECT_GE(null_ddl_ep, prev_latest_ddl_epoch);
          EXPECT_GE(null_schema_ep, prev_latest_schema_epoch);
          EXPECT_GE(null_ddl_ep, txn_ddl_ep);
          EXPECT_GE(null_schema_ep, txn_schema_ep);
          EXPECT_EQ(cat->store()->GetTableSchemaEpoch(seed_tid, txn.get()), 1u);
          EXPECT_EQ(cat->store()->GetTableReplicaEpoch(seed_tid, txn.get()),
                    1u);

          auto committed_only = cat->store()->CommittedSnapshot();
          ASSERT_NE(committed_only, nullptr);
          EXPECT_GE(committed_only->ddl_epoch, prev_latest_ddl_epoch);

          // Periodically exercise uncommitted RYOW overlay (`ryow_cache_mu_`)
          // alongside concurrent `StripedSnapshotLock` readers/writers.
          if ((iter % 16) == 0) {
            CreateTableRequest ryow_req;
            ryow_req.table_name =
                "ryow_tmp_" + std::to_string(t) + "_" + std::to_string(iter);
            ryow_req.columns = {{0, "id", {TypeId::INT4}, false}};
            ryow_req.pk_column_names = {"id"};
            auto ryow_tbl = cat->CreateTableInTxn(ryow_req, txn.get());
            ASSERT_TRUE(ryow_tbl.ok()) << ryow_tbl.status().message();
            auto ryow_snap = cat->store()->LatestSnapshotWithRyow(txn.get());
            ASSERT_NE(ryow_snap, nullptr);
            EXPECT_TRUE(
                ryow_snap->tables_by_id.contains(ryow_tbl.value()->table_id));
            EXPECT_FALSE(
                cat->store()->CommittedSnapshot()->tables_by_id.contains(
                    ryow_tbl.value()->table_id));
          }

          mgr.Abort(txn.get());
          ++iter;
        }
      });
    }

    std::thread writer([&]() {
      start_barrier.fetch_add(1, std::memory_order_acq_rel);
      while (start_barrier.load(std::memory_order_acquire) <
             kReaderThreads + 1) {
        std::this_thread::yield();
      }

      for (int i = 0; i < kDdlCommits; ++i) {
        auto wtxn = mgr.Begin(IsolationLevel::READ_COMMITTED);
        ASSERT_NE(wtxn, nullptr);
        if (i % 2 == 0) {
          auto sres = cat->CreateSchemaInTxn("conc_schema_" + std::to_string(i),
                                             false, wtxn.get());
          ASSERT_TRUE(sres.ok()) << sres.status().message();
        } else {
          CreateTableRequest treq;
          treq.table_name = "conc_tbl_" + std::to_string(i);
          treq.columns = {{0, "id", {TypeId::INT4}, false}};
          treq.pk_column_names = {"id"};
          auto tres = cat->CreateTableInTxn(treq, wtxn.get());
          ASSERT_TRUE(tres.ok()) << tres.status().message();
        }
        ASSERT_TRUE(mgr.Commit(wtxn.get(), cat.get()).ok());

        if (i % 5 == 0) {
          cat->PruneSnapshotHistory(mgr.OldestActiveReadTsExcluding(0));
        }
      }
      writer_done.store(true, std::memory_order_release);
    });

    writer.join();
    for (auto& r : readers) {
      r.join();
    }

    EXPECT_EQ(cat->ddl_epoch(nullptr), initial_ddl_epoch + kDdlCommits);
    EXPECT_EQ(cat->schema_ddl_epoch(nullptr),
              initial_schema_epoch + (kDdlCommits / 2));

    auto final_snap = cat->store()->LatestSnapshotWithRyow(nullptr);
    ASSERT_NE(final_snap, nullptr);
    EXPECT_EQ(final_snap->ddl_epoch, initial_ddl_epoch + kDdlCommits);
    EXPECT_EQ(final_snap->schema_ddl_epoch,
              initial_schema_epoch + (kDdlCommits / 2));
    for (int i = 0; i < kDdlCommits; ++i) {
      if (i % 2 == 0) {
        EXPECT_TRUE(final_snap->schema_id_by_name.contains("conc_schema_" +
                                                           std::to_string(i)));
      } else {
        EXPECT_TRUE(
            final_snap->table_id_by_name.contains(CatalogSchemaObjectView{
                "public", "conc_tbl_" + std::to_string(i)}));
      }
    }

    cat->PruneSnapshotHistory(mgr.CurrentTimestamp());
    EXPECT_EQ(cat->SnapshotHistorySize(), 1u);
    cat->SetOldestActiveReadTsCallback(nullptr);
  }
}
