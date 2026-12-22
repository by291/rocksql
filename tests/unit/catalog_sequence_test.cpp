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

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/sequence_manager.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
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
  auto r_bad_inc = test_helpers::TestCreateSequence(env.catalog.get(),
                                                    env.txn_mgr.get(), bad_inc);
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
  auto s_max = test_helpers::TestCreateSequence(env.catalog.get(),
                                                env.txn_mgr.get(), max_req);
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
  auto s_min = test_helpers::TestCreateSequence(env.catalog.get(),
                                                env.txn_mgr.get(), min_req);
  ASSERT_TRUE(s_min.ok()) << s_min.status().message();

  EXPECT_EQ(env.catalog->NextVal(s_min.value().seq_id).value(),
            std::numeric_limits<int64_t>::min() + 2);
  EXPECT_EQ(env.catalog->NextVal(s_min.value().seq_id).value(),
            std::numeric_limits<int64_t>::min() + 10);

  // 3. `SetVal(..., false)` vs `SetVal(..., true)` and restart durability.
  CreateSequenceRequest std_req;
  std_req.seq_name = "s_persist";
  auto s_per = test_helpers::TestCreateSequence(env.catalog.get(),
                                                env.txn_mgr.get(), std_req);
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
  auto s_res = test_helpers::TestCreateSequence(env.catalog.get(),
                                                env.txn_mgr.get(), sreq);
  ASSERT_TRUE(s_res.ok());
  const uint32_t sid = s_res.value().seq_id;
  EXPECT_EQ(env.catalog->NextVal(sid).value(), 1);

  // 2. Transactional `ALTER SEQUENCE s_tx MAXVALUE 1000 RESTART WITH 500`
  //    followed by `ROLLBACK` must roll back BOTH `MAXVALUE` and `RESTART`!
  {
    auto txn = env.txn_mgr->Begin();

    AlterSequenceRequest areq;
    areq.seq_name = "s_tx";
    areq.max_value = 1000;
    areq.has_restart = true;
    areq.restart_value = 500;
    ASSERT_TRUE(env.catalog->AlterSequenceInTxn(areq, txn.get()).ok());

    // Inside Tx1, NextVal observes the staged RESTART + MAXVALUE.
    EXPECT_EQ(env.catalog->NextVal(sid, txn.get()).value(), 500);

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
  treq.check_constraints = {
      CheckConstraintDef{"orders_qty_check", "(qty > 0)"}};
  treq.unique_constraints = {CreateTableUniqueSpec{"", {"code"}}};
  treq.auto_sequences = {
      CreateTableAutoSeqSpec{0, /*is_identity=*/true, CreateSequenceRequest{}},
      CreateTableAutoSeqSpec{1, /*is_identity=*/false, CreateSequenceRequest{}},
  };

  auto tbl_res =
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), treq);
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

  Status drop_ser_seq =
      test_helpers::TestDropSequence(env.catalog.get(), env.txn_mgr.get(),
                                     "public", "orders_seq_no_seq", false);
  EXPECT_FALSE(drop_ser_seq.ok());
  EXPECT_EQ(drop_ser_seq.sql_state(), SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  AlterSequenceRequest bad_own;
  bad_own.seq_name = "orders_id_seq";
  bad_own.has_owned_by = true;
  bad_own.owned_by_none = true;
  Status own_st = test_helpers::TestAlterSequence(env.catalog.get(),
                                                  env.txn_mgr.get(), bad_own);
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
  EXPECT_EQ(
      env.catalog->ListOwnedSequences(tbl_reloaded.value()->table_id).size(),
      2u);

  // 6. `DropTable` cascades owned sequences cleanly.
  ASSERT_TRUE(test_helpers::TestDropTable(env.catalog.get(), env.txn_mgr.get(),
                                          "public", "orders", false)
                  .ok());
  EXPECT_FALSE(env.catalog->GetSequence("public", "orders_id_seq").ok());
  EXPECT_FALSE(env.catalog->GetSequence("public", "orders_seq_no_seq").ok());
}

TEST(CatalogSequenceTest,
     ConcurrentLockFreeNextValAndAllocateRowIdExactCoverageAndRuntimeState) {
  TempCatalogEnv env("concurrent_lockfree_leases");

  CreateSequenceRequest sreq;
  sreq.seq_name = "s_hot";
  auto s_res = test_helpers::TestCreateSequence(env.catalog.get(),
                                                env.txn_mgr.get(), sreq);
  ASSERT_TRUE(s_res.ok()) << s_res.status().message();
  const uint32_t sid = s_res.value().seq_id;

  CreateTableRequest treq;
  treq.table_name = "keyless_hot";
  treq.columns = {{0, "v", LogicalType{TypeId::INT4}, true}};
  auto t_res =
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), treq);
  ASSERT_TRUE(t_res.ok()) << t_res.status().message();
  const uint32_t tid = t_res.value()->table_id;

  // Prime first `_rowid` slot so all worker threads hit the lock-free fast path
  // directly (exercising `TryAllocateRowIdFast` without `snapshot_mu_`).
  constexpr int kThreads = 8;
  constexpr int kPerThread = 500;
  constexpr int kTotal = kThreads * kPerThread;

  std::vector<std::vector<int64_t>> seq_vals(kThreads);
  std::vector<std::vector<int64_t>> rowid_vals(kThreads);

  // Use an active read-only transaction (zero meta writes) on half the threads
  // and `nullptr` on the other half to exercise both fast-path entry forms.
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      seq_vals[t].reserve(kPerThread);
      rowid_vals[t].reserve(kPerThread);
      auto txn = (t % 2 == 0) ? env.txn_mgr->Begin() : nullptr;
      for (int i = 0; i < kPerThread; ++i) {
        auto sv = env.catalog->NextVal(sid, txn.get());
        ASSERT_TRUE(sv.ok()) << sv.status().message();
        seq_vals[t].push_back(sv.value());

        auto rv = env.catalog->AllocateRowId(tid, txn.get());
        ASSERT_TRUE(rv.ok()) << rv.status().message();
        rowid_vals[t].push_back(rv.value());
      }
      if (txn) {
        env.txn_mgr->Abort(txn.get());
      }
    });
  }
  for (std::thread& th : workers) {
    th.join();
  }

  // Merge and verify exact contiguous coverage `[1..kTotal]` with zero gaps
  // and zero duplicates across multiple durable lease refills (`256` / `1024`).
  std::vector<int64_t> all_seqs;
  std::vector<int64_t> all_rowids;
  all_seqs.reserve(kTotal);
  all_rowids.reserve(kTotal);
  for (int t = 0; t < kThreads; ++t) {
    all_seqs.insert(all_seqs.end(), seq_vals[t].begin(), seq_vals[t].end());
    all_rowids.insert(all_rowids.end(), rowid_vals[t].begin(),
                      rowid_vals[t].end());
  }
  std::sort(all_seqs.begin(), all_seqs.end());
  std::sort(all_rowids.begin(), all_rowids.end());

  ASSERT_EQ(all_seqs.size(), static_cast<size_t>(kTotal));
  ASSERT_EQ(all_rowids.size(), static_cast<size_t>(kTotal));
  for (int i = 0; i < kTotal; ++i) {
    EXPECT_EQ(all_seqs[i], static_cast<int64_t>(i + 1));
    EXPECT_EQ(all_rowids[i], static_cast<int64_t>(i + 1));
  }

  // Mid-lease `InspectSequenceRuntime` MUST accurately reflect the exact last
  // allocated value (`kTotal`, even though the active 256-value lease still
  // has unconsumed entries remaining).
  const auto def = env.catalog->GetSequenceById(sid).value();
  const auto [live_val, live_called] =
      env.catalog->sequence_manager()->InspectSequenceRuntime(sid, def,
                                                              nullptr);
  EXPECT_EQ(live_val, static_cast<int64_t>(kTotal));
  EXPECT_TRUE(live_called);

  // Subsequent allocation continues seamlessly from `kTotal + 1`.
  EXPECT_EQ(env.catalog->NextVal(sid).value(),
            static_cast<int64_t>(kTotal + 1));
  EXPECT_EQ(env.catalog->AllocateRowId(tid).value(),
            static_cast<int64_t>(kTotal + 1));

  // After restart, persisted lease HWMs guarantee strict monotonicity (zero
  // duplicate IDs ever).
  env.Reopen();
  EXPECT_GT(env.catalog->NextVal(sid).value(),
            static_cast<int64_t>(kTotal + 1));
  EXPECT_GT(env.catalog->AllocateRowId(tid).value(),
            static_cast<int64_t>(kTotal + 1));
}

TEST(CatalogSequenceTest,
     ConcurrentNextValRacesWithSetValAlterCycleAndDropLinearizable) {
  TempCatalogEnv env("concurrent_races");

  // 1. Concurrent `NextVal` racing with `CYCLE` wrap and `SetVal`.
  {
    CreateSequenceRequest cyc_req;
    cyc_req.seq_name = "s_cyc";
    cyc_req.min_value = 1;
    cyc_req.max_value = 10;
    cyc_req.start_value = 1;
    cyc_req.cycle = true;
    const uint32_t sid = test_helpers::TestCreateSequence(
                             env.catalog.get(), env.txn_mgr.get(), cyc_req)
                             .value()
                             .seq_id;

    std::atomic<bool> stop{false};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
      readers.emplace_back([&]() {
        while (!stop.load(std::memory_order_acquire)) {
          auto res = env.catalog->NextVal(sid);
          ASSERT_TRUE(res.ok()) << res.status().message();
          EXPECT_GE(res.value(), 1);
          EXPECT_LE(res.value(), 10);
        }
      });
    }

    for (int i = 0; i < 40; ++i) {
      ASSERT_TRUE(env.catalog->SetVal(sid, 1, /*is_called=*/false).ok());
      ASSERT_TRUE(env.catalog->SetVal(sid, 10, /*is_called=*/true).ok());
    }
    stop.store(true, std::memory_order_release);
    for (std::thread& th : readers) {
      th.join();
    }
  }

  // 2. Concurrent `NextVal` racing with `AlterSequence` (`INCREMENT` &
  //    `RESTART WITH 100000`).
  {
    CreateSequenceRequest alt_req;
    alt_req.seq_name = "s_alt";
    const uint32_t sid = test_helpers::TestCreateSequence(
                             env.catalog.get(), env.txn_mgr.get(), alt_req)
                             .value()
                             .seq_id;

    std::atomic<bool> stop{false};
    std::atomic<bool> restart_committed{false};
    std::vector<std::vector<int64_t>> post_restart_vals(4);
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
        while (!stop.load(std::memory_order_acquire)) {
          const bool after = restart_committed.load(std::memory_order_acquire);
          auto res = env.catalog->NextVal(sid);
          ASSERT_TRUE(res.ok()) << res.status().message();
          if (after) {
            EXPECT_GE(res.value(), 100000);
            post_restart_vals[t].push_back(res.value());
          }
        }
      });
    }

    // Alter increment from 1 -> 5 while workers hammer the lock-free lease.
    AlterSequenceRequest inc_req;
    inc_req.seq_name = "s_alt";
    inc_req.increment = 5;
    ASSERT_TRUE(test_helpers::TestAlterSequence(env.catalog.get(),
                                                env.txn_mgr.get(), inc_req)
                    .ok());

    // Restart at 100000: once committed, every subsequent NextVal must observe
    // `>= 100000` with zero stale pre-restart lease values leaking!
    AlterSequenceRequest rst_req;
    rst_req.seq_name = "s_alt";
    rst_req.has_restart = true;
    rst_req.restart_value = 100000;
    ASSERT_TRUE(test_helpers::TestAlterSequence(env.catalog.get(),
                                                env.txn_mgr.get(), rst_req)
                    .ok());
    restart_committed.store(true, std::memory_order_release);

    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    stop.store(true, std::memory_order_release);
    for (std::thread& th : workers) {
      th.join();
    }

    std::vector<int64_t> merged;
    for (const auto& v : post_restart_vals) {
      merged.insert(merged.end(), v.begin(), v.end());
    }
    std::sort(merged.begin(), merged.end());
    EXPECT_EQ(std::adjacent_find(merged.begin(), merged.end()), merged.end());
  }

  // 3. Concurrent `NextVal` racing with `DropSequence` and `AllocateRowId`
  //    racing with `DropTable`: zero dropped-object values ever returned after
  //    drop commits (`42P01` guaranteed).
  {
    CreateSequenceRequest dreq;
    dreq.seq_name = "s_drop";
    const uint32_t drop_sid = test_helpers::TestCreateSequence(
                                  env.catalog.get(), env.txn_mgr.get(), dreq)
                                  .value()
                                  .seq_id;

    CreateTableRequest dtreq;
    dtreq.table_name = "t_drop_kl";
    dtreq.columns = {{0, "v", LogicalType{TypeId::INT4}, true}};
    const uint32_t drop_tid = test_helpers::TestCreateTable(
                                  env.catalog.get(), env.txn_mgr.get(), dtreq)
                                  .value()
                                  ->table_id;
    ASSERT_TRUE(env.catalog->AllocateRowId(drop_tid).ok());

    std::atomic<bool> stop{false};
    std::atomic<bool> dropped{false};
    std::vector<std::vector<int64_t>> seen_seq(4);
    std::vector<std::vector<int64_t>> seen_rid(4);
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
        while (!stop.load(std::memory_order_acquire)) {
          const bool after_drop = dropped.load(std::memory_order_acquire);

          auto sr = env.catalog->NextVal(drop_sid);
          if (after_drop) {
            EXPECT_FALSE(sr.ok());
            EXPECT_EQ(sr.status().sql_state(), SqlState::UNDEFINED_TABLE);
          } else if (sr.ok()) {
            seen_seq[t].push_back(sr.value());
          } else {
            EXPECT_EQ(sr.status().sql_state(), SqlState::UNDEFINED_TABLE);
          }

          auto rr = env.catalog->AllocateRowId(drop_tid);
          if (after_drop) {
            EXPECT_FALSE(rr.ok());
            EXPECT_EQ(rr.status().sql_state(), SqlState::UNDEFINED_TABLE);
          } else if (rr.ok()) {
            seen_rid[t].push_back(rr.value());
          } else {
            EXPECT_EQ(rr.status().sql_state(), SqlState::UNDEFINED_TABLE);
          }
        }
      });
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(test_helpers::TestDropSequence(env.catalog.get(),
                                               env.txn_mgr.get(), "public",
                                               "s_drop", false)
                    .ok());
    ASSERT_TRUE(test_helpers::TestDropTable(env.catalog.get(),
                                            env.txn_mgr.get(), "public",
                                            "t_drop_kl", false)
                    .ok());
    dropped.store(true, std::memory_order_release);

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    stop.store(true, std::memory_order_release);
    for (std::thread& th : workers) {
      th.join();
    }

    // All pre-drop values returned across threads must be strictly unique.
    std::vector<int64_t> all_seq;
    std::vector<int64_t> all_rid;
    for (int t = 0; t < 4; ++t) {
      all_seq.insert(all_seq.end(), seen_seq[t].begin(), seen_seq[t].end());
      all_rid.insert(all_rid.end(), seen_rid[t].begin(), seen_rid[t].end());
    }
    std::sort(all_seq.begin(), all_seq.end());
    std::sort(all_rid.begin(), all_rid.end());
    EXPECT_EQ(std::adjacent_find(all_seq.begin(), all_seq.end()),
              all_seq.end());
    EXPECT_EQ(std::adjacent_find(all_rid.begin(), all_rid.end()),
              all_rid.end());
  }
}

TEST(CatalogSequenceTest,
     ConcurrentAllocateRowIdVsDropTableNeverResurrectsSlotOrSysKey) {
  TempCatalogEnv env("rowid_drop_race");

  // Repeat across 12 tables (some never allocated before DROP, some actively
  // hammered mid-DROP) to stress the exact window between
  // `seq_guard.ApplyCommitted()` erasing `rowid_shards_` and
  // `committed_snapshot_ = next_snap` publication.
  for (int iter = 0; iter < 12; ++iter) {
    const std::string tname = "t_race_" + std::to_string(iter);
    CreateTableRequest req;
    req.table_name = tname;
    req.columns = {{0, "v", LogicalType{TypeId::INT4}, true}};
    auto tbl_res = test_helpers::TestCreateTable(env.catalog.get(),
                                                 env.txn_mgr.get(), req);
    ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
    const uint32_t tid = tbl_res.value()->table_id;

    // On odd iterations, do NOT prime AllocateRowId before racing DROP TABLE so
    // the eager slot registration path is exercised directly under contention.
    if ((iter % 2) == 0) {
      ASSERT_TRUE(env.catalog->AllocateRowId(tid).ok());
    }

    std::atomic<bool> start{false};
    std::atomic<bool> stop{false};
    std::atomic<bool> drop_committed{false};
    std::vector<std::vector<int64_t>> seen(4);
    std::vector<std::thread> workers;
    workers.reserve(4);
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
        while (!start.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        while (!stop.load(std::memory_order_acquire)) {
          const bool after_drop =
              drop_committed.load(std::memory_order_acquire);
          auto rr = env.catalog->AllocateRowId(tid);
          if (after_drop) {
            EXPECT_FALSE(rr.ok());
            EXPECT_EQ(rr.status().sql_state(), SqlState::UNDEFINED_TABLE);
          } else if (rr.ok()) {
            seen[t].push_back(rr.value());
          } else {
            EXPECT_EQ(rr.status().sql_state(), SqlState::UNDEFINED_TABLE);
          }
        }
      });
    }

    start.store(true, std::memory_order_release);
    ASSERT_TRUE(test_helpers::TestDropTable(env.catalog.get(),
                                            env.txn_mgr.get(), "public", tname,
                                            false)
                    .ok());
    drop_committed.store(true, std::memory_order_release);

    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    stop.store(true, std::memory_order_release);
    for (std::thread& th : workers) {
      th.join();
    }

    // Post-DROP: `AllocateRowId` MUST return `UNDEFINED_TABLE` (zero slot
    // resurrection) and `cf_sys["seq:rowid:<tid>"]` MUST NOT exist!
    auto post_drop = env.catalog->AllocateRowId(tid);
    EXPECT_FALSE(post_drop.ok());
    EXPECT_EQ(post_drop.status().sql_state(), SqlState::UNDEFINED_TABLE);

    auto sys_key = env.engine->GetSys(SequenceManager::RowIdKey(tid));
    ASSERT_TRUE(sys_key.ok());
    EXPECT_FALSE(sys_key.value().has_value())
        << "Orphaned cf_sys rowid key resurrected for dropped table " << tid;

    // All pre-drop IDs returned across threads must be strictly unique.
    std::vector<int64_t> all_ids;
    for (int t = 0; t < 4; ++t) {
      all_ids.insert(all_ids.end(), seen[t].begin(), seen[t].end());
    }
    std::sort(all_ids.begin(), all_ids.end());
    EXPECT_EQ(std::adjacent_find(all_ids.begin(), all_ids.end()),
              all_ids.end());
  }

  // Also verify overflow-safe `INT64_MAX` boundary on `_rowid` recovery &
  // allocation (zero signed int64 overflow UB).
  {
    CreateTableRequest max_req;
    max_req.table_name = "t_rowid_max";
    max_req.columns = {{0, "v", LogicalType{TypeId::INT4}, true}};
    const uint32_t max_tid = test_helpers::TestCreateTable(
                                 env.catalog.get(), env.txn_mgr.get(), max_req)
                                 .value()
                                 ->table_id;

    // Seed persisted HWM at `INT64_MAX - 1`, reload, allocate `INT64_MAX`, then
    // verify the next call returns `2200H` cleanly without overflow!
    const int64_t near_max = std::numeric_limits<int64_t>::max() - 1;
    ASSERT_TRUE(env.engine
                    ->PutSys(SequenceManager::RowIdKey(max_tid),
                             std::to_string(near_max), /*sync_wal=*/false)
                    .ok());
    env.Reopen();

    auto last_ok = env.catalog->AllocateRowId(max_tid);
    ASSERT_TRUE(last_ok.ok()) << last_ok.status().message();
    EXPECT_EQ(last_ok.value(), std::numeric_limits<int64_t>::max());

    auto over = env.catalog->AllocateRowId(max_tid);
    EXPECT_FALSE(over.ok());
    EXPECT_EQ(over.status().sql_state(),
              SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED);

    // Reopen again with `hwm == INT64_MAX` on disk: must load as exhausted and
    // return `2200H` cleanly without `hwm + 1` signed overflow!
    env.Reopen();
    auto after_reload = env.catalog->AllocateRowId(max_tid);
    EXPECT_FALSE(after_reload.ok());
    EXPECT_EQ(after_reload.status().sql_state(),
              SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED);
  }
}

}  // namespace
}  // namespace rocksql
