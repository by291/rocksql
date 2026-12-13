// =============================================================================
// tests/unit/memory_governance_test.cpp — Unified Memory Governance & OLTP
//                                Shielded Cooperative Arbitration Unit Tests
// =============================================================================
//
// Exercises all pillars with deterministic assertions:
//   - H7.1: `alignas(64)` disjoint tier counters in `RootMemoryPool`, 3x3
//           `TransferTo` accounting, race-free `SpillableStageGroup`
//           single-slot parallel registration + `stage_budget / members` cap.
//   - H7.2: `MemoryClass::OLTP_SHIELDED` reserved headroom, protected floor
//           (up to 512 KiB), `TryReserve` bypass under OLAP saturation, and
//           runtime `QueryMemoryPool::ReparentToOlap()` demotion.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/memory_pool.hpp"
#include "common/spill_engine.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/tuple_data_collection.hpp"
#include "execution/exec_context.hpp"
#include "execution/fk_enforcer.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/dml_target_pk_set.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/pipeline.hpp"
#include "execution/stats/stats_analyzer.hpp"
#include "execution/tuple_utils.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"
#include "server/cli_config.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

class ScopedUnitTempDir {
 public:
  explicit ScopedUnitTempDir(std::string_view tag) {
    static std::atomic<uint64_t> seq{1};
    path_ = std::filesystem::temp_directory_path() /
            ("rocksql_mem_unit_" + std::string(tag) + "_" +
             std::to_string(seq.fetch_add(1, std::memory_order_relaxed)));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }

  ~ScopedUnitTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string Path() const { return path_.string(); }

  [[nodiscard]] size_t CountSpillFiles() const {
    size_t n = 0;
    std::error_code ec;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(path_, ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  }

 private:
  std::filesystem::path path_;
};

TEST(MemoryGovernanceTest,
     H7MemoryManagerAlignmentDisjointBucketsAndStageGroup) {
  // 1. Verify cache-line alignment of `RootMemoryPool` and `SpillableStageGroup`.
  static_assert(alignof(RootMemoryPool) >= 64,
                "RootMemoryPool must be 64-byte cache-line aligned");
  static_assert(alignof(SpillableStageGroup) >= 64,
                "SpillableStageGroup must be 64-byte cache-line aligned");

  // 2. Verify memory-governance SQLSTATE codes.
  EXPECT_EQ(SqlStateCode(SqlState::OUT_OF_MEMORY), "53200");
  EXPECT_EQ(SqlStateCode(SqlState::CANT_CHANGE_RUNTIME_PARAM), "55P02");

  // 3. Verify 3x3 disjoint tier transfers preserve exact `QueryCurrentBytes()`
  //    and never inflate `QueryPeakBytes()`.
  RootMemoryPool mgr(/*max_query_memory_bytes=*/4 * kMiB,
                     /*oltp_shield_bytes=*/1 * kMiB);
  {
    OperatorMemoryPool olap(&mgr, 2 * kMiB, /*is_spillable=*/true,
                            MemoryClass::STANDARD);
    OperatorMemoryPool oltp(&mgr, 1 * kMiB, /*is_spillable=*/true,
                            MemoryClass::OLTP_SHIELDED);
    OperatorMemoryPool non_spill(&mgr, 0, /*is_spillable=*/false,
                                 MemoryClass::STANDARD);

    olap.Reserve(200 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 0u);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.QueryPeakBytes(), 200 * kKiB);

    // OLAP_SPILLABLE -> OLTP_SHIELDED
    olap.TransferTo(oltp, 80 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 120 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 80 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes() + mgr.OltpShieldedBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.QueryPeakBytes(), 200 * kKiB);

    // OLTP_SHIELDED -> NON_SPILLABLE
    oltp.TransferTo(non_spill, 50 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 30 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 50 * kKiB);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.QueryPeakBytes(), 200 * kKiB);

    // NON_SPILLABLE -> OLAP_SPILLABLE
    non_spill.TransferTo(olap, 50 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 170 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 30 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.QueryPeakBytes(), 200 * kKiB);
  }
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);

  // 4. Verify `SpillableStageGroup` collapses 8 parallel workers into ONE
  //    global arbitration slot AND divides stage budget across active members
  //    to prevent `W * pool` overshoot.
  {
    auto stage_group = std::make_shared<SpillableStageGroup>(&mgr);
    std::vector<std::unique_ptr<OperatorMemoryPool>> workers;
    workers.reserve(8);
    for (int i = 0; i < 8; ++i) {
      workers.push_back(std::make_unique<OperatorMemoryPool>(
          &mgr, 4 * kMiB, /*is_spillable=*/true, MemoryClass::STANDARD,
          stage_group));
      workers.back()->Reserve(64 * kKiB);
    }

    EXPECT_EQ(stage_group->ActiveMemberCount(), 8u);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 1u);

    // `olap_cap = 4 MiB - 1 MiB = 3 MiB` with an 85% soft spill cushion for
    // `STANDARD`; divided across 8 active stage members (NOT 8x full stage!),
    // while `StageWorkMemBytes()` returns the full un-divided 85% stage
    // budget for coordinator-side post-parallel finalization.
    constexpr uint64_t kOlapCap = 3 * kMiB;
    constexpr uint64_t kExpectedSoftCap =
        (kOlapCap / RootMemoryPool::kOlapSpillSoftRatioDen) *
            RootMemoryPool::kOlapSpillSoftRatioNum +
        ((kOlapCap % RootMemoryPool::kOlapSpillSoftRatioDen) *
         RootMemoryPool::kOlapSpillSoftRatioNum) /
            RootMemoryPool::kOlapSpillSoftRatioDen;
    EXPECT_EQ(workers[0]->EffectiveWorkMemBytes(), kExpectedSoftCap / 8u);
    EXPECT_EQ(workers[0]->StageWorkMemBytes(), kExpectedSoftCap);

    // Standalone pool migrating into the group must never transiently dip
    // `ActiveSpillableGroups()` or leak slots.
    OperatorMemoryPool coord(&mgr, 4 * kMiB, /*is_spillable=*/true,
                             MemoryClass::STANDARD);
    coord.Reserve(32 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 2u);
    coord.AttachStageGroup(stage_group);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 1u);
    EXPECT_EQ(stage_group->ActiveMemberCount(), 9u);

    // Transfer worker bytes into coordinator cleanly.
    for (auto& w : workers) {
      w->TransferTo(coord, w->UsedBytes());
    }
    EXPECT_EQ(stage_group->ActiveMemberCount(), 1u);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 1u);
    EXPECT_EQ(coord.UsedBytes(), (8 * 64 + 32) * kKiB);
  }
  EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);

  // 5. Stress `SpillableStageGroup` concurrent `0 <-> 1` boundary transitions
  //    across 8 threads to prove zero leaked slots.
  {
    auto stress_group = std::make_shared<SpillableStageGroup>(&mgr);
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([&]() {
        OperatorMemoryPool tr(&mgr, 1 * kMiB, /*is_spillable=*/true,
                              MemoryClass::STANDARD, stress_group);
        for (int i = 0; i < 500; ++i) {
          tr.Reserve(4 * kKiB);
          tr.Release(4 * kKiB);
        }
      });
    }
    for (auto& th : threads) {
      th.join();
    }
    EXPECT_EQ(stress_group->ActiveMemberCount(), 0u);
    EXPECT_EQ(mgr.ActiveSpillableGroups(), 0u);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
  }
}

TEST(MemoryGovernanceTest,
     H7OltpShieldedFloorAndTryReserveUnderOlapSaturation) {
  // 4 MiB global cap with 1 MiB reserved OLTP shield -> OLAP cap is 3 MiB,
  // per-operator OLTP protected floor is 512 KiB.
  RootMemoryPool mgr(/*max_query_memory_bytes=*/4 * kMiB,
                     /*oltp_shield_bytes=*/1 * kMiB);

  // Saturate the OLAP slice completely (`3 MiB`), plus even a transient OLAP
  // overshoot (`3.5 MiB`) simulating an incumbent before its next spill check.
  OperatorMemoryPool olap_heavy(&mgr, 4 * kMiB, /*is_spillable=*/true,
                                MemoryClass::STANDARD);
  olap_heavy.Reserve(3584 * kKiB);  // 3.5 MiB
  EXPECT_TRUE(olap_heavy.ShouldSpill(64 * kKiB));

  // An OLTP mini-breaker (`TopN LIMIT 50` or `MultiIndexScan`) stays shielded
  // up to `512 KiB`: `ShouldSpill` returns false and `TryReserve` succeeds!
  OperatorMemoryPool oltp_topn(&mgr, 4 * kMiB, /*is_spillable=*/true,
                               MemoryClass::OLTP_SHIELDED);
  EXPECT_FALSE(oltp_topn.ShouldSpill(300 * kKiB));
  EXPECT_TRUE(oltp_topn.TryReserve(300 * kKiB));
  EXPECT_EQ(mgr.OltpShieldedBytes(), 300 * kKiB);
  EXPECT_FALSE(oltp_topn.ShouldSpill(200 * kKiB));
  EXPECT_TRUE(oltp_topn.TryReserve(200 * kKiB));  // total 500 KiB <= 512 KiB

  // If that non-OLAP query unexpectedly grows past `512 KiB`, it transitions
  // cleanly into cooperative spilling rather than OOMing the server.
  EXPECT_TRUE(oltp_topn.ShouldSpill(64 * kKiB));

  // Verify `TXN_WRITE` pressure tightens OLAP arbitration while
  // keeping `QueryCurrentBytes()` strictly scoped to query memory.
  mgr.ForceReserve(2 * kMiB, MemoryPoolKind::TXN_WRITE);
  EXPECT_EQ(mgr.TxnWriteBytes(), 2 * kMiB);
  EXPECT_EQ(mgr.QueryCurrentBytes(), 4084 * kKiB);
  EXPECT_EQ(mgr.TotalTrackedBytes(), 4084 * kKiB + 2 * kMiB);
  EXPECT_TRUE(mgr.WouldExceedLimit(0, MemoryClass::STANDARD));
  mgr.Release(2 * kMiB, MemoryPoolKind::TXN_WRITE);
  EXPECT_EQ(mgr.TxnWriteBytes(), 0u);

  // Verify runtime `QueryExecutionBudget` demotion reparents an
  // `OLTP_SHIELDED` query into `STANDARD` (`OLAP_SPILLABLE`) once scanned
  // rows cross `kL0ToL1ScanRows`.
  auto qpool =
      std::make_shared<QueryMemoryPool>(&mgr, MemoryClass::OLTP_SHIELDED);
  OperatorMemoryPool demotable_op(qpool, 4 * kMiB, /*is_spillable=*/true);
  EXPECT_TRUE(demotable_op.TryReserve(128 * kKiB));
  EXPECT_EQ(qpool->mem_class(), MemoryClass::OLTP_SHIELDED);

  QueryExecutionBudget budget(/*scheduler=*/nullptr, qpool,
                              /*activity=*/nullptr, WorkloadTier::L0_OLTP);
  int64_t last_clock = 0;
  uint32_t chunk_cnt = 0;
  budget.OnBatchCheckpoint(WorkloadDemotionThresholds::kL0ToL1ScanRows,
                           /*spilled_now=*/false, &last_clock, &chunk_cnt);
  EXPECT_EQ(budget.tier(), WorkloadTier::L1_INTERACTIVE);
  EXPECT_EQ(qpool->mem_class(), MemoryClass::STANDARD);
}

namespace {

class TempDirGuard63 {
 public:
  explicit TempDirGuard63(std::string_view tag) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("rocksql_p63_" + std::string(tag) + "_" + std::to_string(ts));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }
  ~TempDirGuard63() noexcept {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  [[nodiscard]] std::string Path() const { return path_.string(); }

  [[nodiscard]] size_t CountSpillFiles() const {
    size_t n = 0;
    const auto tmp = path_ / "tmp";
    std::error_code ec;
    if (!std::filesystem::exists(tmp, ec)) {
      return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(tmp, ec)) {
      if (entry.path().extension() == ".spill") {
        ++n;
      }
    }
    return n;
  }

 private:
  std::filesystem::path path_;
};

}  // namespace

TEST(MemoryGovernanceTest, H7PortalTransferNonSpillableCapAndExplainDiscard) {
  // 1. `QueryResultSink` zero-spike handoff via `TakeChunks(&dst_pool)` and
  //    strict `53200 out_of_memory` enforcement on non-spillable overflow.
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/128 * kKiB);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;

    QueryResultSink sink(&ctx);
    const std::vector<LogicalType> text_col = {LogicalType{TypeId::TEXT}};
    DataChunk ch;
    ch.Initialize(text_col, 64);
    for (size_t r = 0; r < 64; ++r) {
      ch.data(0).SetValue(r, Value::MakeText(std::string(512, 'A')));
    }
    ch.SetCardinality(64);

    // First 32 KiB chunk fits cleanly.
    ASSERT_TRUE(sink.Consume(ch).ok());
    const uint64_t tracked = mgr.NonSpillableBytes();
    EXPECT_GT(tracked, 30 * kKiB);
    const uint64_t peak_before_handoff = mgr.QueryPeakBytes();

    // Transfer chunks to an external portal pool: ZERO peak spike, ZERO gap!
    OperatorMemoryPool portal_pool(&mgr, /*work_mem_bytes=*/0,
                                   /*is_spillable=*/false);
    std::vector<DataChunk> taken = sink.TakeChunks(&portal_pool);
    EXPECT_EQ(taken.size(), 1u);
    EXPECT_EQ(portal_pool.UsedBytes(), tracked);
    EXPECT_EQ(mgr.NonSpillableBytes(), tracked);
    EXPECT_EQ(mgr.QueryPeakBytes(), peak_before_handoff);

    // Pumping additional chunks beyond 128 KiB must fail with `53200`.
    QueryResultSink overflow_sink(&ctx);
    bool hit_oom = false;
    for (int i = 0; i < 8; ++i) {
      auto st = overflow_sink.Consume(ch);
      if (!st.ok()) {
        EXPECT_EQ(st.status().sql_state(), SqlState::OUT_OF_MEMORY);
        hit_oom = true;
        break;
      }
    }
    EXPECT_TRUE(hit_oom);

    // Coalescing `ARRAY` rows into a pre-allocated chunk must check
    // `TryReserveNonSpillable` BEFORE mutating `chunks_.back()`, preserving
    // chunk cardinality and `ARRAY` `list_child_size` on `53200`.
    QueryResultSink arr_sink(&ctx);
    const std::vector<LogicalType> arr_col = {
        LogicalType::Array(LogicalType{TypeId::TEXT})};
    DataChunk big_arr;
    big_arr.Initialize(arr_col, 16);
    std::vector<Value> elems;
    elems.reserve(16);
    for (int e = 0; e < 16; ++e) {
      elems.push_back(Value::MakeText(std::string(256, 'A')));
    }
    for (size_t r = 0; r < 16; ++r) {
      big_arr.data(0).SetArray(r, elems);
    }
    big_arr.SetCardinality(16);

    // First batch of 512 rows (mostly NULLs) allocates a 1024-slot chunk so
    // subsequent 16-row batches take the coalescing path.
    DataChunk seed_arr;
    seed_arr.Initialize(arr_col, 512);
    for (size_t r = 0; r < 512; ++r) {
      seed_arr.data(0).SetNull(r);
    }
    seed_arr.SetCardinality(512);
    ASSERT_TRUE(arr_sink.Consume(seed_arr).ok());
    const uint64_t tracked_before_arr_oom = mgr.NonSpillableBytes();
    auto arr_oom = arr_sink.Consume(big_arr);
    ASSERT_FALSE(arr_oom.ok());
    EXPECT_EQ(arr_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(arr_sink.total_rows(), 512u);
    EXPECT_EQ(mgr.NonSpillableBytes(), tracked_before_arr_oom);
  }

  // 2. `QueryResultSink` discard mode (`EXPLAIN ANALYZE`) tracks 0 bytes while
  //    counting all emitted rows accurately.
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/64 * kKiB);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;

    QueryResultSink discard_sink(&ctx, /*discard_results=*/true);
    const std::vector<LogicalType> text_col = {LogicalType{TypeId::TEXT}};
    DataChunk ch;
    ch.Initialize(text_col, 128);
    for (size_t r = 0; r < 128; ++r) {
      ch.data(0).SetValue(r, Value::MakeText(std::string(2048, 'X')));
    }
    ch.SetCardinality(128);

    for (int i = 0; i < 4; ++i) {
      ASSERT_TRUE(discard_sink.Consume(ch).ok());
    }
    EXPECT_EQ(discard_sink.total_rows(), 512u);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
    EXPECT_EQ(mgr.QueryPeakBytes(), 0u);
  }

  // 3. End-to-end `SubqueryExecCache` `53200 out_of_memory` enforcement and
  //    `MaterializePortalStream` `53200` + non-streaming `Portal` tracking.
  TempDirGuard63 dir("h7_3_non_spill");
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 256 * kKiB;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE big_sub (id INT PRIMARY KEY, pad TEXT)")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO big_sub "
                            "SELECT g, repeat('S', 2000) || g::TEXT "
                            "FROM generate_series(1, 250) AS g")
                  .ok());

  // Uncorrelated `ARRAY(SELECT ...)` subquery (~500 KiB > 256 KiB cap) must
  // fail cleanly with `53200 OUT_OF_MEMORY` and leak 0 bytes.
  auto sub_res = sess->Execute(
      "SELECT 1 WHERE (SELECT ARRAY(SELECT pad FROM big_sub)) IS NOT NULL");
  ASSERT_FALSE(sub_res.ok());
  EXPECT_EQ(sub_res.status().sql_state(), SqlState::OUT_OF_MEMORY)
      << sub_res.status().message();
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // `EXPLAIN ANALYZE` on a 500 KiB result set must SUCCEED under 256 KiB cap
  // because `QueryResultSink` discards rows on the fly (`discard_results=true`).
  auto exp_res = sess->Execute("EXPLAIN ANALYZE SELECT id, pad FROM big_sub");
  ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // Suspended non-streaming multi-line OLTP `EXPLAIN` portal tracks resident
  // bytes in `OltpShieldedBytes()` while suspended and drops to 0 upon EOF.
  ASSERT_TRUE(sess->Parse("st_exp",
                          "EXPLAIN SELECT id, pad FROM big_sub ORDER BY pad",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_exp", "st_exp", {}).ok());
  auto p1 = sess->ExecutePortal("p_exp", /*max_rows=*/1);
  ASSERT_TRUE(p1.ok()) << p1.status().message();
  EXPECT_TRUE(p1.value().suspended);
  EXPECT_GT(db->memory_pool()->OltpShieldedBytes(), 0u);
  EXPECT_GT(db->memory_pool()->QueryCurrentBytes(), 0u);
  auto p2 = sess->ExecutePortal("p_exp", /*max_rows=*/0);
  ASSERT_TRUE(p2.ok()) << p2.status().message();
  EXPECT_FALSE(p2.value().suspended);
  EXPECT_EQ(db->memory_pool()->OltpShieldedBytes(), 0u);
  ASSERT_TRUE(sess->ClosePortal("p_exp").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // `MaterializePortalStream` `53200 OUT_OF_MEMORY` inside an explicit `BEGIN`
  // transaction must abort the transaction (`25P02` on next command), release
  // all buffers on `ROLLBACK`, and leave the session healthy.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Parse("st_big", "SELECT id, pad FROM big_sub", {}).ok());
  ASSERT_TRUE(sess->BindText("p_big", "st_big", {}).ok());
  auto p_big1 = sess->ExecutePortal("p_big", /*max_rows=*/1);
  ASSERT_TRUE(p_big1.ok()) << p_big1.status().message();
  EXPECT_TRUE(p_big1.value().suspended);

  // Interleaved query triggers `MaterializeSuspendedInTxnPortals()` -> `53200`.
  auto mat_oom = sess->Execute("SELECT 1");
  ASSERT_FALSE(mat_oom.ok());
  EXPECT_EQ(mat_oom.status().sql_state(), SqlState::OUT_OF_MEMORY)
      << mat_oom.status().message();

  // Transaction must now be in `FAILED_TXN` (`25P02`).
  auto aborted = sess->Execute("SELECT 1");
  ASSERT_FALSE(aborted.ok());
  EXPECT_EQ(aborted.status().sql_state(), SqlState::IN_FAILED_SQL_TRANSACTION);

  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  auto recovered = sess->Execute("SELECT 42");
  ASSERT_TRUE(recovered.ok()) << recovered.status().message();
  EXPECT_EQ(recovered.value().back().rows[0][0].GetInt4(), 42);
}

TEST(MemoryGovernanceTest, H7DmlTargetPkSetSpillAndExactParity) {
  TempDirGuard63 dir("h7_3_dml_pk_set");

  // 1. Direct unit stress of `DmlTargetPkSet` spilling across multiple runs +
  //    compaction (`RunCount >= 8`) with exact duplicate detection.
  {
    RootMemoryPool mgr(/*max_query_memory_bytes=*/512 * kKiB);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 64 * kKiB;
    ctx.config.spill_dir = dir.Path() + "/tmp";
    std::filesystem::create_directories(ctx.config.spill_dir);

    {
      DmlTargetPkSet pk_set(&ctx, /*txn=*/nullptr);
      // Insert 4,000 keys (~400 KiB > 64 KiB work_mem), forcing multiple spills
      // and automatic `CompactRuns`.
      for (int i = 0; i < 4000; ++i) {
        const std::string key =
            "pk_" + std::string(64, 'k') + std::to_string(i);
        auto first = pk_set.MarkAndCheckFirstSeen(key);
        ASSERT_TRUE(first.ok()) << first.status().message();
        EXPECT_TRUE(first.value());
      }
      EXPECT_GT(pk_set.spill_count(), 0u);

      // Re-probing both spilled early keys and in-memory tail keys must return
      // `false` (already seen).
      for (int i = 0; i < 4000; i += 17) {
        const std::string key =
            "pk_" + std::string(64, 'k') + std::to_string(i);
        auto dup = pk_set.MarkAndCheckFirstSeen(key);
        ASSERT_TRUE(dup.ok()) << dup.status().message();
        EXPECT_FALSE(dup.value());
      }
    }
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0u);
    EXPECT_EQ(dir.CountSpillFiles(), 0u);
  }

  // 2. End-to-end SQL `UPDATE ... FROM` and `DELETE ... USING` with multi-match
  //    joins under tight `work_mem = '64KB'`, verifying at-most-once target row
  //    updates/deletes and zero leaked spill files.
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.work_mem_bytes = 64 * kKiB;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  std::unique_ptr<Database> db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE tgt (id TEXT PRIMARY KEY, val INT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE src (k TEXT, delta INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO tgt "
                            "SELECT repeat('P', 64) || g::TEXT, 10 "
                            "FROM generate_series(1, 1200) AS g")
                  .ok());
  // 2 matching rows per target key in `src` (2,400 joined rows).
  ASSERT_TRUE(
      sess->Execute("INSERT INTO src "
                    "SELECT repeat('P', 64) || ((g - 1) % 1200 + 1)::TEXT, "
                    "CASE WHEN g <= 1200 THEN 1 ELSE 100 END "
                    "FROM generate_series(1, 2400) AS g")
          .ok());

  auto upd = sess->Execute(
      "UPDATE tgt SET val = tgt.val + src.delta "
      "FROM src WHERE tgt.id = src.k");
  ASSERT_TRUE(upd.ok()) << upd.status().message();
  EXPECT_EQ(upd.value().back().rows_affected, 1200u);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);

  auto del = sess->Execute("DELETE FROM tgt USING src WHERE tgt.id = src.k");
  ASSERT_TRUE(del.ok()) << del.status().message();
  EXPECT_EQ(del.value().back().rows_affected, 1200u);
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);

  auto rem = sess->Execute("SELECT COUNT(*) FROM tgt");
  ASSERT_TRUE(rem.ok());
  EXPECT_EQ(rem.value().back().rows[0][0].GetInt8(), 0);
}

TEST(MemoryGovernanceTest, H7TxnWriteBufferGlobalAccountingZeroDrift) {
  TempDirGuard63 dir("h7_4_txn_mem");
  const std::string spill_dir = dir.Path() + "/tmp";
  std::filesystem::create_directories(spill_dir);

  RootMemoryPool root_pool(/*max_query_memory_bytes=*/256 * kKiB);
  SpillEngine spill_engine(spill_dir);

  TxnBufferConfig cfg;
  cfg.spill_bytes = 32 * kKiB;
  cfg.max_write_bytes = 16 * kMiB;
  cfg.spill_dir = spill_dir;

  {
    TxnWriteBuffer buf1(/*txn_id=*/101, cfg, &root_pool, &spill_engine);
    for (int i = 0; i < 60; ++i) {
      ASSERT_TRUE(buf1.BufferPut("k_" + std::to_string(i),
                                 std::string(200, 'V'), WriteIntent::INSERT)
                      .ok());
    }
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf1.GetStats().resident_mem_bytes);
    EXPECT_GT(root_pool.TxnWriteBytes(), 0u);

    // Overwrite + delete + conflict_ts override + statement commit + savepoint
    // + spill + rollback-to-savepoint + release-savepoint.
    ASSERT_TRUE(buf1.BufferPut("k_0", std::string(400, 'W'),
                               WriteIntent::UPDATE_OR_DELETE)
                    .ok());
    ASSERT_TRUE(buf1.BufferDelete("k_1").ok());
    ASSERT_TRUE(buf1.RecordReadCommittedConflictTs("k_2", 42).ok());
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf1.GetStats().resident_mem_bytes);

    ASSERT_TRUE(
        buf1.CommitStatement(/*stmt_read_ts=*/1, IsolationLevel::READ_COMMITTED)
            .ok());
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf1.GetStats().resident_mem_bytes);

    buf1.Savepoint("sp1");
    for (int i = 0; i < 200; ++i) {
      ASSERT_TRUE(buf1.BufferPut("sp_" + std::to_string(i),
                                 std::string(512, 'Z'), WriteIntent::INSERT)
                      .ok());
    }
    ASSERT_TRUE(
        buf1.CommitStatement(/*stmt_read_ts=*/2, IsolationLevel::READ_COMMITTED)
            .ok());
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf1.GetStats().resident_mem_bytes);
    EXPECT_TRUE(buf1.HasSpilledData());

    ASSERT_TRUE(buf1.RollbackToSavepoint("sp1").ok());
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf1.GetStats().resident_mem_bytes);

    ASSERT_TRUE(buf1.ReleaseSavepoint("sp1").ok());
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf1.GetStats().resident_mem_bytes);

    // Move constructor, move assignment, and self-move-assignment must never
    // double-add or leak `RootMemoryPool` `TXN_WRITE` bytes.
    TxnWriteBuffer buf2(std::move(buf1));
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf2.GetStats().resident_mem_bytes);

    TxnWriteBuffer buf3(/*txn_id=*/102, cfg, &root_pool, &spill_engine);
    ASSERT_TRUE(
        buf3.BufferPut("other", std::string(100, 'O'), WriteIntent::INSERT)
            .ok());
    const uint64_t combined =
        buf2.GetStats().resident_mem_bytes + buf3.GetStats().resident_mem_bytes;
    EXPECT_EQ(root_pool.TxnWriteBytes(), combined);

    buf3 = std::move(buf2);
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf3.GetStats().resident_mem_bytes);

    TxnWriteBuffer* alias = &buf3;
    buf3 = std::move(*alias);
    EXPECT_EQ(root_pool.TxnWriteBytes(), buf3.GetStats().resident_mem_bytes);
  }

  // Destruction of all buffers must bring global counter back to exact 0.
  EXPECT_EQ(root_pool.TxnWriteBytes(), 0u);
  EXPECT_EQ(root_pool.TotalTrackedBytes(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);

  // Cooperative 50%-cap tightening: when unified `RootMemoryPool` resident
  // bytes exceed 50% of `MaxQueryMemoryBytes()`, a new buffer tightens its
  // effective spill threshold to `max(256 KiB, spill_bytes / 4)` and spills
  // well before reaching its configured `spill_bytes`.
  {
    RootMemoryPool coop_root(/*max_query_memory_bytes=*/2 * kMiB);
    SpillEngine coop_spill(spill_dir);

    TxnBufferConfig coop_cfg;
    coop_cfg.spill_bytes = 2 * kMiB;
    coop_cfg.max_write_bytes = 16 * kMiB;
    coop_cfg.spill_dir = spill_dir;

    // Below 50% (< 1 MiB): ~400 KiB stays completely in RAM without spilling.
    TxnWriteBuffer buf_loose(/*txn_id=*/201, coop_cfg, &coop_root, &coop_spill);
    for (int i = 0; i < 400; ++i) {
      ASSERT_TRUE(buf_loose
                      .BufferPut("loose_" + std::to_string(i),
                                 std::string(1024, 'L'), WriteIntent::INSERT)
                      .ok());
    }
    EXPECT_FALSE(buf_loose.HasSpilledData());

    // Push unified total past 50% (`>= 1 MiB`) via concurrent query pressure:
    // tightened threshold drops to `2 MiB / 4 = 512 KiB`, so ~700 KiB spills
    // despite `spill_bytes = 2 MiB`.
    coop_root.ForceReserve(1 * kMiB, MemoryPoolKind::OLAP_SPILLABLE);
    TxnWriteBuffer buf_tight(/*txn_id=*/202, coop_cfg, &coop_root, &coop_spill);
    for (int i = 0; i < 700; ++i) {
      ASSERT_TRUE(buf_tight
                      .BufferPut("tight_" + std::to_string(i),
                                 std::string(1024, 'T'), WriteIntent::INSERT)
                      .ok());
    }
    EXPECT_TRUE(buf_tight.HasSpilledData());
    coop_root.Release(1 * kMiB, MemoryPoolKind::OLAP_SPILLABLE);
  }
  EXPECT_EQ(dir.CountSpillFiles(), 0u);

  // Verify live `Database` integration: open explicit `BEGIN` transaction keeps
  // `QueryCurrentBytes() == 0` while tracking resident bytes in `TxnWriteBytes()`,
  // and returns to `0` on `COMMIT`.
  DbConfig db_cfg;
  db_cfg.data_dir = dir.Path();
  db_cfg.sync_wal = false;
  db_cfg.gc_interval_ms = 0;
  auto db_res = Database::Open(db_cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE tx_mem (id INT PRIMARY KEY, body TEXT)")
          .ok());
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO tx_mem "
                    "SELECT g, repeat('T', 200) FROM generate_series(1, 50) g")
          .ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_GT(db->memory_pool()->TxnWriteBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->TotalTrackedBytes(),
            db->memory_pool()->TxnWriteBytes());

  ASSERT_TRUE(sess->Execute("COMMIT").ok());
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(db->memory_pool()->TxnWriteBytes(), 0u);
}

TEST(MemoryGovernanceTest, H7UnifiedTotalMemoryBudgetSnapshotShowAndCli) {
  TempDirGuard63 dir("h7_5_unified_budget");

  // 1. CLI + environment variable (`ROCKSQL_TOTAL_MEMORY_BUDGET`) parsing and
  //    lower-bound validation for `--total-memory-budget`.
  {
    DbConfig parsed;
    const char* bad_argv[] = {"rocksql-server",
                              "--total-memory-budget=1048576"};
    auto bad_res = ParseServerConfig(2, bad_argv, &parsed);
    EXPECT_EQ(bad_res.status, CliParseStatus::ERROR);

    const char* ok_argv[] = {"rocksql-server",
                             "--total-memory-budget=104857600"};  // 100 MiB
    auto ok_res = ParseServerConfig(2, ok_argv, &parsed);
    ASSERT_EQ(ok_res.status, CliParseStatus::OK) << ok_res.message;
    EXPECT_EQ(parsed.total_memory_budget_bytes, 100ULL * kMiB);
    EXPECT_FALSE(parsed.block_cache_bytes_explicit);
    EXPECT_FALSE(parsed.rocksdb_write_buffer_bytes_explicit);

    struct EnvGuard {
      const char* name;
      ~EnvGuard() noexcept { ::unsetenv(name); }
    } env_guard{"ROCKSQL_TOTAL_MEMORY_BUDGET"};
    ASSERT_EQ(::setenv("ROCKSQL_TOTAL_MEMORY_BUDGET", "67108864", 1), 0);
    DbConfig env_parsed;
    const char* empty_argv[] = {"rocksql-server"};
    auto env_res = ParseServerConfig(1, empty_argv, &env_parsed);
    ASSERT_EQ(env_res.status, CliParseStatus::OK) << env_res.message;
    EXPECT_EQ(env_parsed.total_memory_budget_bytes, 64ULL * kMiB);
  }

  // 2. Elastic unified partitioning (10% headroom / 15% write buffer / 75%
  //    shared elastic pool: BlockCache starts at 50% max and scales down to
  //    25% min as queries consume up to 50%, with 25% of query memory up to 16
  //    MiB as OLTP shield).
  {
    DbConfig cfg;
    cfg.data_dir = dir.Path() + "/db1";
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.total_memory_budget_bytes = 100ULL * kMiB;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    const DatabaseMemorySnapshot snap = db->GetMemorySnapshot();
    EXPECT_EQ(snap.total_memory_budget_bytes, 100ULL * kMiB);
    EXPECT_EQ(snap.block_cache_capacity_bytes, 50ULL * kMiB);
    EXPECT_EQ(snap.block_cache_min_bytes, 25ULL * kMiB);
    EXPECT_EQ(snap.block_cache_max_bytes, 50ULL * kMiB);
    EXPECT_EQ(snap.rocksdb_write_buffer_capacity_bytes, 15ULL * kMiB);
    EXPECT_EQ(snap.max_query_memory_bytes, 50ULL * kMiB);
    EXPECT_EQ(snap.oltp_shield_bytes, (50ULL * kMiB) / 4u);

    // Verify read-only `SHOW` observability and `55P02` `SET` rejection, while
    // existing `IsReadOnlyGuc()` (`server_version`) retains `0A000`.
    auto sess = db->CreateSession();
    auto show_tot = sess->Execute("SHOW total_memory_budget");
    ASSERT_TRUE(show_tot.ok()) << show_tot.status().message();
    EXPECT_EQ(show_tot.value().back().rows[0][0].GetText(), "100MB");

    auto show_qm = sess->Execute("SHOW max_query_memory");
    ASSERT_TRUE(show_qm.ok()) << show_qm.status().message();
    EXPECT_EQ(show_qm.value().back().rows[0][0].GetText(), "50MB");

    auto show_bc = sess->Execute("SHOW block_cache_bytes");
    ASSERT_TRUE(show_bc.ok()) << show_bc.status().message();
    EXPECT_EQ(show_bc.value().back().rows[0][0].GetText(), "50MB");

    auto set_qm = sess->Execute("SET max_query_memory = '16MB'");
    ASSERT_FALSE(set_qm.ok());
    EXPECT_EQ(set_qm.status().sql_state(), SqlState::CANT_CHANGE_RUNTIME_PARAM);

    auto set_tot = sess->Execute("RESET total_memory_budget");
    ASSERT_FALSE(set_tot.ok());
    EXPECT_EQ(set_tot.status().sql_state(),
              SqlState::CANT_CHANGE_RUNTIME_PARAM);

    auto set_sv = sess->Execute("SET server_version = '17.0'");
    ASSERT_FALSE(set_sv.ok());
    EXPECT_EQ(set_sv.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

    // Exercise live elastic BlockCache shrink and expansion on `Database`.
    db->memory_pool()->SetElasticCacheThrottleForTest(
        std::chrono::nanoseconds(0));
    OperatorMemoryPool probe(db->memory_pool(), 0, /*is_spillable=*/false,
                             MemoryClass::STANDARD);
    ASSERT_TRUE(probe.TryReserveNonSpillable(35ULL * kMiB));
    // shared = 75 MiB, used = 35 MiB => target = 40 MiB (diff 10 MiB >= 4 MiB).
    EXPECT_EQ(db->GetMemorySnapshot().block_cache_capacity_bytes, 40ULL * kMiB);
    EXPECT_EQ(db->memory_pool()->CurrentElasticCacheBytes(), 40ULL * kMiB);

    probe.Release(35ULL * kMiB);
    EXPECT_EQ(db->GetMemorySnapshot().block_cache_capacity_bytes, 50ULL * kMiB);
    EXPECT_EQ(db->memory_pool()->CurrentElasticCacheBytes(), 50ULL * kMiB);
  }

  // 2b. Explicit `block_cache_bytes` alongside `total_memory_budget_bytes`
  //     disables elasticity and sizes `max_query_memory_bytes` to
  //     `90% B - explicit_cache - eff_wbm`.
  {
    DbConfig cfg;
    cfg.data_dir = dir.Path() + "/db1b";
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.total_memory_budget_bytes = 100ULL * kMiB;
    cfg.block_cache_bytes = 30ULL * kMiB;
    cfg.block_cache_bytes_explicit = true;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    const DatabaseMemorySnapshot snap = db->GetMemorySnapshot();
    EXPECT_EQ(snap.block_cache_capacity_bytes, 30ULL * kMiB);
    EXPECT_EQ(snap.block_cache_min_bytes, 30ULL * kMiB);
    EXPECT_EQ(snap.block_cache_max_bytes, 30ULL * kMiB);
    EXPECT_EQ(snap.rocksdb_write_buffer_capacity_bytes, 15ULL * kMiB);
    EXPECT_EQ(snap.max_query_memory_bytes, 45ULL * kMiB);  // 90 - 30 - 15
    EXPECT_EQ(db->memory_pool()->CurrentElasticCacheBytes(), 0u);
  }

  // 3. Reject explicit budgets whose sum exceeds `90%` of
  //    `total_memory_budget_bytes` (preserving 10% static headroom):
  //    both `block_cache + write_buffer >= 90% total` and
  //    `min_block_cache + write_buffer + max_query_memory > 90% total`.
  {
    DbConfig bad_cfg;
    bad_cfg.data_dir = dir.Path() + "/db2";
    bad_cfg.sync_wal = false;
    bad_cfg.gc_interval_ms = 0;
    bad_cfg.total_memory_budget_bytes = 32ULL * kMiB;
    bad_cfg.block_cache_bytes = 24ULL * kMiB;
    bad_cfg.block_cache_bytes_explicit = true;
    bad_cfg.rocksdb_write_buffer_bytes = 12ULL * kMiB;
    bad_cfg.rocksdb_write_buffer_bytes_explicit = true;

    auto bad_db = Database::Open(bad_cfg);
    ASSERT_FALSE(bad_db.ok());
    EXPECT_EQ(bad_db.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    DbConfig bad_qm_cfg;
    bad_qm_cfg.data_dir = dir.Path() + "/db3";
    bad_qm_cfg.sync_wal = false;
    bad_qm_cfg.gc_interval_ms = 0;
    bad_qm_cfg.total_memory_budget_bytes = 64ULL * kMiB;
    bad_qm_cfg.max_query_memory_bytes = 40ULL * kMiB;  // 16 + 9.6 + 40 > 57.6

    auto bad_qm_db = Database::Open(bad_qm_cfg);
    ASSERT_FALSE(bad_qm_db.ok());
    EXPECT_EQ(bad_qm_db.status().sql_state(),
              SqlState::INVALID_PARAMETER_VALUE);

    // Also reject when explicit sub-budgets fit inside 100% B (95 MiB) but
    // violate the 10% static headroom ceiling (90% of 100 MiB = 90 MiB).
    DbConfig bad_headroom_cfg;
    bad_headroom_cfg.data_dir = dir.Path() + "/db3b";
    bad_headroom_cfg.sync_wal = false;
    bad_headroom_cfg.gc_interval_ms = 0;
    bad_headroom_cfg.total_memory_budget_bytes = 100ULL * kMiB;
    bad_headroom_cfg.block_cache_bytes = 35ULL * kMiB;
    bad_headroom_cfg.block_cache_bytes_explicit = true;
    bad_headroom_cfg.rocksdb_write_buffer_bytes = 15ULL * kMiB;
    bad_headroom_cfg.rocksdb_write_buffer_bytes_explicit = true;
    bad_headroom_cfg.max_query_memory_bytes = 45ULL * kMiB;  // 95 > 90

    auto bad_headroom_db = Database::Open(bad_headroom_cfg);
    ASSERT_FALSE(bad_headroom_db.ok());
    EXPECT_EQ(bad_headroom_db.status().sql_state(),
              SqlState::INVALID_PARAMETER_VALUE);
  }

  // 4. Verify `NestedLoopJoin` (`work_mem=0`) does not inflate
  //    `ActiveSpillableGroups()` and `UpdatePlanBuffer` PK-update tracks &
  //    releases memory cleanly (including after `UNIQUE_VIOLATION` rollback).
  {
    DbConfig nlj_cfg;
    nlj_cfg.data_dir = dir.Path() + "/db4";
    nlj_cfg.sync_wal = false;
    nlj_cfg.gc_interval_ms = 0;
    auto db_res = Database::Open(nlj_cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ASSERT_TRUE(
        sess->Execute("CREATE TABLE nlj_a (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE nlj_b (id INT PRIMARY KEY, v INT)").ok());
    ASSERT_TRUE(
        sess->Execute(
                "INSERT INTO nlj_a SELECT g, g FROM generate_series(1, 20) g")
            .ok());
    ASSERT_TRUE(
        sess->Execute(
                "INSERT INTO nlj_b SELECT g, g FROM generate_series(1, 20) g")
            .ok());

    // Open a suspended non-equi `NestedLoopJoin` portal (`ActiveSpillableGroups`
    // must remain 0 because `NestedLoopJoinState` uses `work_mem_bytes = 0`).
    ASSERT_TRUE(
        sess->Parse("st_nlj",
                    "SELECT a.id, b.id FROM nlj_a a JOIN nlj_b b ON a.v < b.v",
                    {})
            .ok());
    ASSERT_TRUE(sess->BindText("p_nlj", "st_nlj", {}).ok());
    auto nlj_p = sess->ExecutePortal("p_nlj", /*max_rows=*/1);
    ASSERT_TRUE(nlj_p.ok()) << nlj_p.status().message();
    EXPECT_TRUE(nlj_p.value().suspended);
    EXPECT_EQ(db->memory_pool()->ActiveSpillableGroups(), 0u);
    ASSERT_TRUE(sess->ClosePortal("p_nlj").ok());
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    // PK-modifying `UPDATE` exercises `UpdatePlanBuffer` (both normal path and
    // intra-statement `UNIQUE_VIOLATION` early-return path) with zero drift.
    auto upd_ok = sess->Execute("UPDATE nlj_a SET id = id + 100");
    ASSERT_TRUE(upd_ok.ok()) << upd_ok.status().message();
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

    auto upd_dup = sess->Execute("UPDATE nlj_a SET id = 999");
    ASSERT_FALSE(upd_dup.ok());
    EXPECT_EQ(upd_dup.status().sql_state(), SqlState::UNIQUE_VIOLATION);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }
}

TEST(MemoryGovernanceTest, RamAwareWorkMemAutoSizingAndExplicitOverrides) {
  TempDirGuard63 dir("ram_aware_work_mem");
  constexpr uint64_t kGiB = 1024ULL * kMiB;

  auto open_and_check = [&](const std::string& subdir, const DbConfig& base_cfg,
                            uint64_t expected_work_mem_bytes,
                            const std::string& expected_show_work_mem) {
    DbConfig cfg = base_cfg;
    cfg.data_dir = dir.Path() + "/" + subdir;
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    EXPECT_EQ(db->config().work_mem_bytes, expected_work_mem_bytes);

    auto sess = db->CreateSession();
    auto show_res = sess->Execute("SHOW work_mem");
    ASSERT_TRUE(show_res.ok()) << show_res.status().message();
    EXPECT_EQ(show_res.value().back().rows[0][0].GetText(),
              expected_show_work_mem);

    // `SET` + `RESET work_mem` preserves the instance baseline.
    ASSERT_TRUE(sess->Execute("SET work_mem = '128kB'").ok());
    ASSERT_TRUE(sess->Execute("RESET work_mem").ok());
    auto reset_res = sess->Execute("SHOW work_mem");
    ASSERT_TRUE(reset_res.ok()) << reset_res.status().message();
    EXPECT_EQ(reset_res.value().back().rows[0][0].GetText(),
              expected_show_work_mem);
  };

  // 1. Embedded `total_memory_budget_bytes == 0` stays at 4 MiB.
  {
    DbConfig cfg;
    open_and_check("zero_budget", cfg, 4ULL * kMiB, "4MB");
  }

  // 2. `total_memory_budget_bytes = 128 MiB` -> `max_query_memory = 64 MiB`
  //    -> `auto work_mem = 4 MiB`.
  {
    DbConfig cfg;
    cfg.total_memory_budget_bytes = 128ULL * kMiB;
    open_and_check("128m_budget", cfg, 4ULL * kMiB, "4MB");
  }

  // 3. `total_memory_budget_bytes = 1 GiB` -> `max_query_memory = 512 MiB`
  //    -> `auto work_mem = 32 MiB`.
  {
    DbConfig cfg;
    cfg.total_memory_budget_bytes = 1ULL * kGiB;
    open_and_check("1g_budget", cfg, 32ULL * kMiB, "32MB");
  }

  // 4. `total_memory_budget_bytes = 8 GiB` -> `max_query_memory = 4 GiB`
  //    -> `auto work_mem = 64 MiB` (capped at `kMaxAutoWorkMemBytes`).
  {
    DbConfig cfg;
    cfg.total_memory_budget_bytes = 8ULL * kGiB;
    open_and_check("8g_budget", cfg, kMaxAutoWorkMemBytes, "64MB");
  }

  // 5. Non-multiple-of-16MiB budget (`200 MiB` -> `100 MiB` query budget
  //    -> `100 MiB / 16 = 6.25 MiB` rounded down to whole `6 MiB`).
  {
    DbConfig cfg;
    cfg.total_memory_budget_bytes = 200ULL * kMiB;
    open_and_check("200m_budget", cfg, 6ULL * kMiB, "6MB");
  }

  // 6. Tight explicit `max_query_memory = 2 MiB` under `total_memory_budget =
  //    64 MiB` clamps `auto_work_mem <= max_query_memory`.
  {
    DbConfig cfg;
    cfg.total_memory_budget_bytes = 64ULL * kMiB;
    cfg.max_query_memory_bytes = 2ULL * kMiB;
    open_and_check("tight_qm", cfg, 2ULL * kMiB, "2MB");
  }

  // 7. Explicit CLI `--work-mem 4194304` sets `work_mem_bytes_explicit = true`,
  //    keeping `work_mem = 4 MiB` even with an 8 GiB total budget.
  {
    DbConfig cli_cfg;
    const char* argv[] = {"rocksql-server", "--total-memory-budget=8589934592",
                          "--work-mem", "4194304"};
    auto parse_res = ParseServerConfig(4, argv, &cli_cfg);
    ASSERT_EQ(parse_res.status, CliParseStatus::OK) << parse_res.message;
    EXPECT_TRUE(cli_cfg.work_mem_bytes_explicit);
    EXPECT_EQ(cli_cfg.work_mem_bytes, 4ULL * kMiB);
    open_and_check("cli_explicit_4m", cli_cfg, 4ULL * kMiB, "4MB");
  }

  // 8. Explicit programmatic `work_mem_bytes = 2 MiB` (without setting
  //    `work_mem_bytes_explicit`) is honored even with an 8 GiB total budget.
  {
    DbConfig cfg;
    cfg.total_memory_budget_bytes = 8ULL * kGiB;
    cfg.work_mem_bytes = 2ULL * kMiB;
    EXPECT_FALSE(cfg.work_mem_bytes_explicit);
    open_and_check("prog_custom_2m", cfg, 2ULL * kMiB, "2MB");
  }
}

TEST(MemoryBlindSpotsUnit, SpillStreamScratchBuffersTrackedAndZeroLeak) {
  ScopedUnitTempDir dir("spill_stream_scratch");
  RootMemoryPool root(/*max_query_memory_bytes=*/512 * kKiB,
                      /*oltp_shield_bytes=*/0);
  {
    // 512 KiB pool: 85% OLAP spillable soft cushion is ~435 KiB. Filling 400 KiB
    // via `TryAdd` leaves `SpillStream`'s 64 KiB `write_buf_` (`force = true`)
    // able to make forward progress past the soft cushion without self-OOMing.
    OperatorMemoryPool pool(&root, /*work_mem_bytes=*/512 * kKiB,
                            /*is_spillable=*/true);
    SpillEngine engine(dir.Path());

    TrackedReservation ballast(&pool);
    ASSERT_TRUE(ballast.TryAdd(400 * kKiB).ok());

    SpillStream stream(dir.Path(), "unit_stream", SpillCompressionCodec::LZ4,
                       &engine, &pool);
    const std::string small_rec(16 * kKiB, 'A');
    const std::string big_rec(192 * kKiB, 'B');

    ASSERT_TRUE(stream.AppendRecord(small_rec).ok());
    // Buffered in `write_buf_` (`kIoBufferBytes` = 64 KiB) backed by `pool`.
    EXPECT_GE(pool.UsedBytes(), 400 * kKiB + SpillStream::kIoBufferBytes);
    EXPECT_GT(root.QueryPeakBytes(), 400 * kKiB);

    ASSERT_TRUE(stream.AppendRecord(big_rec).ok());
    ASSERT_TRUE(stream.Flush().ok());
    EXPECT_GT(stream.SpilledBytesDisk(), 0u);

    ballast.Reset();

    SpillStream::Reader reader = stream.NewReader();
    ASSERT_TRUE(reader.status().ok());
    ASSERT_TRUE(reader.Valid());
    EXPECT_EQ(reader.Payload(), small_rec);
    // Reader read-ahead + frame buffers are tracked on `pool`.
    EXPECT_GT(pool.UsedBytes(), SpillStream::kIoBufferBytes);
    reader.Next();
    ASSERT_TRUE(reader.Valid());
    EXPECT_EQ(reader.Payload(), big_rec);
    reader.Next();
    EXPECT_FALSE(reader.Valid());
    EXPECT_TRUE(reader.status().ok());

    reader.Reset();
    stream.Reset();
    EXPECT_EQ(pool.UsedBytes(), 0u);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  }
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  EXPECT_EQ(dir.CountSpillFiles(), 0u);
}

TEST(MemoryBlindSpotsUnit,
     SpillingSortHashJoinAndHashAggTrackSpillScratchAndZeroLeak) {
  ScopedUnitTempDir dir("op_spill_scratch_pools");
  const std::vector<LogicalType> kv_types = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
  };

  auto make_kv_chunk = [&](int32_t start_id, size_t count, char fill_ch) {
    DataChunk chunk;
    chunk.Initialize(kv_types, count);
    const std::string pad(120, fill_ch);
    for (size_t i = 0; i < count; ++i) {
      chunk.data(0).SetInt4(i, start_id + static_cast<int32_t>(i));
      chunk.data(1).SetText(i, pad + "_" + std::to_string(start_id + i));
    }
    chunk.SetCardinality(count);
    return chunk;
  };

  // 1. Spilling `Sort`: `SortState::spill_scratch_pool` tracks `SpillStream`
  //    buffers in `RootMemoryPool` while open without inflating `tracker`, and
  //    drains cleanly to 0 on completion/cleanup.
  {
    RootMemoryPool root(/*max_query_memory_bytes=*/16 * kMiB,
                        /*oltp_shield_bytes=*/0);
    SpillEngine engine(dir.Path());
    {
      ExecContext ctx;
      ctx.services.memory_pool = &root;
      ctx.services.spill_engine = &engine;
      ctx.config.work_mem_bytes = kMinWorkMemBytes;
      ctx.config.spill_dir = dir.Path();
      ctx.state.query_memory_pool =
          std::make_shared<QueryMemoryPool>(&root, MemoryClass::STANDARD);

      auto state = std::make_shared<SortState>(&ctx);
      std::vector<PhysicalOrderByItem> order_by;
      order_by.push_back(
          PhysicalOrderByItem{std::make_unique<PhysicalColumnRefExpr>(
                                  0u, LogicalType{TypeId::INT4}),
                              /*is_desc=*/false,
                              /*nulls_first=*/false});
      auto sink = std::make_unique<SortSink>(state, std::move(order_by),
                                             kv_types, &ctx);

      for (int32_t base = 2000; base >= 0; base -= 500) {
        DataChunk in = make_kv_chunk(base, 500, 'S');
        ASSERT_TRUE(sink->Consume(in).ok());
      }
      ASSERT_TRUE(sink->Finalize().ok());
      ASSERT_FALSE(state->runs.empty());
      EXPECT_GE(state->spill_scratch_pool.UsedBytes(),
                SpillStream::kIoBufferBytes);
      EXPECT_GE(root.NonSpillableBytes(),
                state->spill_scratch_pool.UsedBytes());
      EXPECT_GT(root.QueryCurrentBytes(), 0u);

      auto source = std::make_unique<SortSource>(state, kv_types);
      DataChunk out;
      out.Initialize(kv_types, kStandardVectorSize);
      uint64_t emitted = 0;
      int32_t prev_k = -1;
      while (true) {
        auto res = source->GetData(&out);
        ASSERT_TRUE(res.ok()) << res.status().message();
        if (res.value() == SourceResult::FINISHED) {
          break;
        }
        for (size_t r = 0; r < out.size(); ++r) {
          const int32_t k = out.data(0).GetInt4(r);
          EXPECT_GT(k, prev_k);
          prev_k = k;
        }
        emitted += out.size();
      }
      EXPECT_EQ(emitted, 2500u);
      source->Close();
      sink.reset();
      state.reset();
    }
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  }

  // 2. Spilling `HashJoin`: `HashJoinState::spill_scratch_pool` tracks the 16
  //    partition `SpillStream` buffers independently of `tracker` (preventing
  //    false `ShouldSpill()` self-triggering under tight `work_mem`), and
  //    drains cleanly to 0 on completion/cleanup.
  {
    RootMemoryPool root(/*max_query_memory_bytes=*/16 * kMiB,
                        /*oltp_shield_bytes=*/0);
    SpillEngine engine(dir.Path());
    {
      ExecContext ctx;
      ctx.services.memory_pool = &root;
      ctx.services.spill_engine = &engine;
      ctx.config.work_mem_bytes = kMinWorkMemBytes;
      ctx.config.spill_dir = dir.Path();
      ctx.state.query_memory_pool =
          std::make_shared<QueryMemoryPool>(&root, MemoryClass::STANDARD);

      auto state = std::make_shared<HashJoinState>(&ctx);
      state->join_type = JoinType::INNER;
      state->output_build_first = true;
      state->build_types = kv_types;
      state->probe_types = kv_types;
      state->output_types = {
          LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT},
          LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}};

      std::vector<std::unique_ptr<PhysicalExpr>> b_keys;
      b_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
          0u, LogicalType{TypeId::INT4}));
      auto b_sink =
          std::make_unique<HashJoinBuildSink>(state, std::move(b_keys), &ctx);

      for (int32_t base = 0; base < 2048; base += 512) {
        DataChunk in = make_kv_chunk(base, 512, 'B');
        ASSERT_TRUE(b_sink->Consume(in).ok());
      }
      // Before `Finalize()`, open spill partition `SpillStream`s hold active
      // `write_buf_` scratch tracked in `spill_scratch_pool` (separate from
      // `state->tracker` so `ShouldSpill()` is never self-triggered).
      ASSERT_TRUE(state->spilled);
      EXPECT_GE(state->spill_scratch_pool.UsedBytes(),
                SpillStream::kIoBufferBytes);
      EXPECT_GE(root.NonSpillableBytes(),
                state->spill_scratch_pool.UsedBytes());
      EXPECT_GT(root.QueryCurrentBytes(), 0u);

      ASSERT_TRUE(b_sink->Finalize().ok());
      EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);
      EXPECT_GE(state->spill_scratch_pool.PeakBytes(),
                SpillStream::kIoBufferBytes);
      EXPECT_EQ(state->tracker.UsedBytes(), 0u);

      std::vector<std::unique_ptr<PhysicalExpr>> p_keys;
      p_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
          0u, LogicalType{TypeId::INT4}));
      auto probe_op = std::make_unique<HashJoinProbeOp>(
          state, std::move(p_keys), /*residual=*/nullptr, &ctx);

      DataChunk out;
      out.Initialize(state->output_types, kStandardVectorSize);
      uint64_t joined_rows = 0;
      for (int32_t base = 0; base < 2048; base += 512) {
        DataChunk probe_in = make_kv_chunk(base, 512, 'P');
        while (true) {
          auto res = probe_op->Execute(probe_in, &out);
          ASSERT_TRUE(res.ok()) << res.status().message();
          joined_rows += out.size();
          if (res.value() == OperatorResult::NEED_MORE_INPUT) {
            break;
          }
        }
      }
      while (true) {
        auto res = probe_op->Drain(&out);
        ASSERT_TRUE(res.ok()) << res.status().message();
        joined_rows += out.size();
        if (res.value() == OperatorResult::FINISHED) {
          break;
        }
      }
      EXPECT_EQ(joined_rows, 2048u);
      probe_op->Close();
      b_sink.reset();
      state.reset();
    }
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  }

  // 3. Spilling `HashAgg`: `HashAggState::spill_scratch_pool` tracks
  //    `SpillStream` partition scratch buffers in `RootMemoryPool` while
  //    spilled & open and drains cleanly to 0 on completion/cleanup.
  {
    RootMemoryPool root(/*max_query_memory_bytes=*/16 * kMiB,
                        /*oltp_shield_bytes=*/0);
    SpillEngine engine(dir.Path());
    const AggregateFunction* count_fn =
        FunctionRegistry::Instance().LookupAggregate("count");
    ASSERT_NE(count_fn, nullptr);
    {
      ExecContext ctx;
      ctx.services.memory_pool = &root;
      ctx.services.spill_engine = &engine;
      ctx.config.work_mem_bytes = kMinWorkMemBytes;
      ctx.config.spill_dir = dir.Path();
      ctx.state.query_memory_pool =
          std::make_shared<QueryMemoryPool>(&root, MemoryClass::STANDARD);

      auto state = std::make_shared<HashAggState>(&ctx);
      state->output_types = {
          LogicalType{TypeId::INT4},
          LogicalType{TypeId::TEXT},
          LogicalType{TypeId::INT8},
      };

      std::vector<std::unique_ptr<PhysicalExpr>> group_by;
      group_by.push_back(std::make_unique<PhysicalColumnRefExpr>(
          0u, LogicalType{TypeId::INT4}));
      group_by.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::TEXT}));
      std::vector<PhysicalAggSpec> aggs;
      PhysicalAggSpec cnt_spec;
      cnt_spec.func = count_fn;
      cnt_spec.return_type = LogicalType{TypeId::INT8};
      cnt_spec.is_star = true;
      aggs.push_back(std::move(cnt_spec));

      auto sink = std::make_unique<HashAggSink>(state, std::move(group_by),
                                                std::move(aggs), &ctx);
      for (int32_t base = 0; base < 2048; base += 512) {
        DataChunk in = make_kv_chunk(base, 512, 'A');
        ASSERT_TRUE(sink->Consume(in).ok());
      }
      // During spilled partitioning (`Consume`), active `SpillStream`s bill
      // their `write_buf_` scratch into `spill_scratch_pool` / `RootMemoryPool`.
      ASSERT_TRUE(state->spilled);
      EXPECT_GE(state->spill_scratch_pool.UsedBytes(),
                SpillStream::kIoBufferBytes);
      EXPECT_GE(root.NonSpillableBytes(),
                state->spill_scratch_pool.UsedBytes());
      EXPECT_GT(root.QueryCurrentBytes(), 0u);

      // `Finalize()` flushes and drops idle partition `write_buf_`s to 0.
      ASSERT_TRUE(sink->Finalize().ok());
      EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);
      EXPECT_GE(state->spill_scratch_pool.PeakBytes(),
                SpillStream::kIoBufferBytes);

      auto source = std::make_unique<HashAggSource>(state, state->output_types);
      DataChunk out;
      out.Initialize(state->output_types, kStandardVectorSize);
      uint64_t group_rows = 0;
      while (true) {
        auto res = source->GetData(&out);
        ASSERT_TRUE(res.ok()) << res.status().message();
        if (res.value() == SourceResult::FINISHED) {
          break;
        }
        group_rows += out.size();
      }
      EXPECT_EQ(group_rows, 2048u);
      source->Close();
      sink.reset();
      state.reset();
    }
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
  }
  EXPECT_EQ(dir.CountSpillFiles(), 0u);
}

TEST(MemoryBlindSpotsUnit, SeqScanRawRowArenaTrackedAndShrinks) {
  RootMemoryPool root(/*max_query_memory_bytes=*/512 * kKiB,
                      /*oltp_shield_bytes=*/0);
  {
    OperatorMemoryPool pool(&root, /*work_mem_bytes=*/0,
                            /*is_spillable=*/false, MemoryClass::STANDARD);
    PhysicalSeqScan::RawRowArena arena(&pool);

    const std::string r1(512, 'x');
    const std::string r_huge(384 * kKiB, 'y');
    const std::string r_oom(200 * kKiB, 'z');

    ASSERT_TRUE(arena.Append(r1).ok());
    const uint64_t after_small = pool.UsedBytes();
    EXPECT_GT(after_small, 0u);

    ASSERT_TRUE(arena.Append(r_huge).ok());
    EXPECT_GT(arena.bytes.capacity(),
              PhysicalSeqScan::RawRowArena::kMaxRetainedBytes);
    EXPECT_GE(pool.UsedBytes(), 384 * kKiB);
    EXPECT_EQ(arena.size(), 2u);
    EXPECT_EQ(arena.Row(0), r1);
    EXPECT_EQ(arena.Row(1), r_huge);

    // Next oversized row pushes NON_SPILLABLE above 512 KiB -> clean `53200`.
    const Status oom = arena.Append(r_oom);
    ASSERT_FALSE(oom.ok());
    EXPECT_EQ(oom.sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(arena.size(), 2u);
    EXPECT_EQ(arena.Row(0), r1);
    EXPECT_EQ(arena.Row(1), r_huge);

    // `Clear()` shrinks retained arena bytes back down to `<= 256 KiB`.
    arena.Clear();
    EXPECT_TRUE(arena.empty());
    EXPECT_LE(arena.bytes.capacity(),
              PhysicalSeqScan::RawRowArena::kMaxRetainedBytes);
    EXPECT_LT(pool.UsedBytes(), 300 * kKiB);

    arena.Release();
    EXPECT_EQ(pool.UsedBytes(), 0u);
  }
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
}

TEST(MemoryBlindSpotsUnit, FkEnforcerEnforcesNonSpillableCapAndZeroLeak) {
  ScopedUnitTempDir dir("fk_unit");
  DbConfig seed_cfg;
  seed_cfg.data_dir = dir.Path() + "/db";
  seed_cfg.sync_wal = false;
  seed_cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(seed_cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  {
    auto s = db->CreateSession();
    ASSERT_TRUE(s->Execute("CREATE TABLE fk_u_p (id INT PRIMARY KEY)").ok());
    ASSERT_TRUE(s->Execute("CREATE TABLE fk_u_c ("
                           "  id INT PRIMARY KEY,"
                           "  pid INT REFERENCES fk_u_p(id) ON DELETE CASCADE,"
                           "  pad TEXT NOT NULL)")
                    .ok());
  }

  auto parent_tbl = db->catalog()->GetTable("public", "fk_u_p").value();
  auto child_tbl = db->catalog()->GetTable("public", "fk_u_c").value();

  RootMemoryPool tight_pool(/*max_query_memory_bytes=*/64 * kKiB,
                            /*oltp_shield_bytes=*/0);
  auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                      AccessMode::READ_WRITE);
  ASSERT_NE(txn, nullptr);

  ExecContext ctx;
  ctx.services.catalog = db->catalog();
  ctx.services.memory_pool = &tight_pool;
  ctx.config.txn = txn.get();

  {
    FkEnforcer enforcer(txn.get(), db->catalog(), &ctx);
    const std::string wide_pad(16 * kKiB, 'F');
    Status last_st = Status::Ok();
    for (int i = 1; i <= 16; ++i) {
      last_st = enforcer.RecordChildRow(
          child_tbl,
          {Value::MakeInt4(i), Value::MakeInt4(1), Value::MakeText(wide_pad)});
      if (!last_st.ok()) {
        break;
      }
    }
    ASSERT_FALSE(last_st.ok());
    EXPECT_EQ(last_st.sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_GT(tight_pool.QueryCurrentBytes(), 0u);
    EXPECT_EQ(tight_pool.NonSpillableBytes(), tight_pool.QueryCurrentBytes());

    // Parent delete events also enforce the NON_SPILLABLE cap cleanly.
    Status del_st =
        enforcer.RecordParentDelete(parent_tbl, {Value::MakeInt4(1)});
    if (del_st.ok()) {
      del_st = enforcer.RecordParentDelete(
          child_tbl, {Value::MakeInt4(99), Value::MakeInt4(1),
                      Value::MakeText(std::string(64 * kKiB, 'D'))});
      EXPECT_FALSE(del_st.ok());
      EXPECT_EQ(del_st.sql_state(), SqlState::OUT_OF_MEMORY);
    } else {
      EXPECT_EQ(del_st.sql_state(), SqlState::OUT_OF_MEMORY);
    }
  }
  // Destruction without `FinalizeAndVerify()` unwinds all tracked reservations.
  EXPECT_EQ(tight_pool.QueryCurrentBytes(), 0u);
  EXPECT_EQ(tight_pool.NonSpillableBytes(), 0u);
  db->txn_manager()->Abort(txn.get());
}

TEST(MemoryBlindSpotsUnit,
     StatsAnalyzerDistinctKeyHashesBoundedAndClearedOnCap) {
  ScopedUnitTempDir dir("stats_ndv_hash_cap");
  DbConfig cfg;
  cfg.data_dir = dir.Path() + "/db";
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 8 * kMiB;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  {
    auto s = db->CreateSession();
    ASSERT_TRUE(
        s->Execute("CREATE TABLE ndv_hash_t (id INT PRIMARY KEY, body TEXT NOT "
                   "NULL)")
            .ok());
    ASSERT_TRUE(s->Execute("INSERT INTO ndv_hash_t "
                           "SELECT g, g::TEXT || '_' || repeat('N', 120) "
                           "FROM generate_series(1, 66000) AS g")
                    .ok());
  }

  auto tbl_res = db->catalog()->GetTable("public", "ndv_hash_t");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  auto tbl = tbl_res.value();

  db->memory_pool()->ResetQueryPeakBytes();
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);
    ExecContext ctx;
    ctx.services.catalog = db->catalog();
    ctx.services.memory_pool = db->memory_pool();
    ctx.config.txn = txn.get();
    // Force full-scan mode so all 66,000 rows are scanned and exercise the
    // 65,536 `distinct_capped` memory bound deterministically.
    ctx.config.analyze_sampling_threshold_bytes =
        std::numeric_limits<uint64_t>::max();

    auto sample_res = ScanAndSampleTable(*txn, *tbl, &ctx);
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
    ASSERT_TRUE(sample_res.ok()) << sample_res.status().message();

    TableAnalyzeSample sample = std::move(sample_res).value();
    ASSERT_EQ(sample.accs.size(), 2u);

    // 66,000 > 65,536 trips `distinct_capped` and immediately clears + shrinks
    // `distinct_keys` while keeping `tracked_distinct_bytes == 0`.
    EXPECT_TRUE(sample.accs[0].distinct_capped);
    EXPECT_TRUE(sample.accs[1].distinct_capped);
    EXPECT_EQ(sample.accs[1].distinct_at_cap, 65536u);
    EXPECT_TRUE(sample.accs[1].distinct_keys.empty());
    EXPECT_EQ(sample.accs[1].distinct_keys.bucket_count(), 0u);
    EXPECT_EQ(sample.accs[1].tracked_distinct_bytes, 0u);

    // Live reservoir buffers remain explicitly accounted via `tracker`.
    EXPECT_GT(db->memory_pool()->QueryCurrentBytes(), 0u);

    auto stats_res = BuildTableStatsFromSample(*tbl, std::move(sample), &ctx);
    ASSERT_TRUE(stats_res.ok()) << stats_res.status().message();
    EXPECT_EQ(stats_res.value().row_count, 66000u);
    EXPECT_GE(stats_res.value().column_stats[1].ndv, 65536u);
    EXPECT_LE(stats_res.value().column_stats[1].ndv, 66000u);
  }
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_LT(db->memory_pool()->QueryPeakBytes(), 8 * kMiB);
}

TEST(MemoryBlindSpotsUnit, HashJoinSingleKeySkewAllJoinTypesBounded) {
  ScopedUnitTempDir dir("hj_skew_all_types");
  {
    DbConfig seed_cfg;
    seed_cfg.data_dir = dir.Path() + "/db";
    seed_cfg.sync_wal = false;
    seed_cfg.gc_interval_ms = 0;
    auto seed_db = Database::Open(seed_cfg);
    ASSERT_TRUE(seed_db.ok()) << seed_db.status().message();
    auto s = seed_db.value()->CreateSession();
    ASSERT_TRUE(
        s->Execute("CREATE TABLE skew_b (id INT PRIMARY KEY, k INT NOT NULL, "
                   "pad TEXT NOT NULL)")
            .ok());
    ASSERT_TRUE(
        s->Execute("CREATE TABLE skew_p (id INT PRIMARY KEY, k INT NOT NULL, "
                   "pad TEXT NOT NULL)")
            .ok());
    // 400 rows x 200B pad (~88 KiB > 32 KiB work_mem), all sharing `k = 42`
    // so the spilled partition hits `build_ht.Size() == 1` and splits across
    // bounded BNL build slices.
    ASSERT_TRUE(s->Execute("INSERT INTO skew_b "
                           "SELECT g, 42, repeat('B', 200) "
                           "FROM generate_series(1, 400) AS g")
                    .ok());
    ASSERT_TRUE(s->Execute("INSERT INTO skew_p "
                           "SELECT g, 42, repeat('P', 32) "
                           "FROM generate_series(391, 400) AS g")
                    .ok());
  }

  DbConfig cfg;
  cfg.data_dir = dir.Path() + "/db";
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.work_mem_bytes = 32 * kKiB;
  cfg.max_query_memory_bytes = 512 * kKiB;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto b_tbl = db->catalog()->GetTable("public", "skew_b").value();
  auto p_tbl = db->catalog()->GetTable("public", "skew_p").value();

  struct SkewCase {
    JoinType join_type;
    bool build_outer;
    bool probe_outer;
    bool output_build_first;
    uint64_t expected_rows;
  };
  const std::vector<SkewCase> cases = {
      {JoinType::INNER, false, false, true, 6u},
      {JoinType::LEFT, true, false, true, 400u},
      {JoinType::RIGHT, false, true, true, 10u},
      {JoinType::FULL, true, true, true, 404u},
      {JoinType::SEMI, false, false, false, 6u},
      {JoinType::SEMI, false, false, true, 6u},
      {JoinType::ANTI, false, false, false, 4u},
      {JoinType::ANTI, false, false, true, 394u},
      {JoinType::MARK, false, false, false, 10u},
      {JoinType::SINGLE, false, false, false, 10u},
  };

  for (const SkewCase& tc : cases) {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);
    db->memory_pool()->ResetQueryPeakBytes();

    ExecContext ctx;
    ctx.services.catalog = db->catalog();
    ctx.services.memory_pool = db->memory_pool();
    ctx.services.spill_engine = db->spill_engine();
    ctx.config.txn = txn.get();
    ctx.config.work_mem_bytes = 32 * kKiB;
    ctx.config.spill_dir = db->spill_dir();
    ctx.state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        db->memory_pool(), MemoryClass::STANDARD);

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = tc.join_type;
    state->build_outer = tc.build_outer;
    state->probe_outer = tc.probe_outer;
    state->output_build_first = tc.output_build_first;
    state->build_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::TEXT}};
    state->probe_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::TEXT}};
    if (tc.join_type == JoinType::SEMI || tc.join_type == JoinType::ANTI) {
      state->output_types = state->probe_types;
    } else if (tc.join_type == JoinType::MARK) {
      state->output_types = state->probe_types;
      state->output_types.push_back(LogicalType{TypeId::BOOLEAN});
    } else if (!tc.output_build_first) {
      state->output_types = state->probe_types;
      state->output_types.insert(state->output_types.end(),
                                 state->build_types.begin(),
                                 state->build_types.end());
    } else {
      state->output_types = state->build_types;
      state->output_types.insert(state->output_types.end(),
                                 state->probe_types.begin(),
                                 state->probe_types.end());
    }

    // Residual: `(col[0] == col[3]) AND (col[0] >= 395)`. Symmetric on slots
    // `{0, 3}` regardless of `output_build_first`; matches sit at the tail
    // build slice (`395..400`), forcing all preceding slices to be scanned.
    auto eq_ids = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4},
                                                "id_a"),
        std::make_unique<PhysicalColumnRefExpr>(3u, LogicalType{TypeId::INT4},
                                                "id_b"));
    auto ge_tail = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4},
                                                "id_a"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(395)));
    state->residual_condition = std::make_unique<PhysicalBoolExpr>(
        BoolOp::AND, std::move(eq_ids), std::move(ge_tail));

    std::vector<std::unique_ptr<PhysicalExpr>> b_keys;
    b_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        1u, LogicalType{TypeId::INT4}, "k"));
    std::vector<std::unique_ptr<PhysicalExpr>> p_keys;
    p_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        1u, LogicalType{TypeId::INT4}, "k"));

    {
      auto b_scan = std::make_unique<PhysicalSeqScan>(
          b_tbl, std::vector<uint32_t>{0u, 1u, 2u}, txn.get(),
          std::vector<RuntimeFilterProbeSpec>{}, &ctx);
      auto b_sink =
          std::make_unique<HashJoinBuildSink>(state, std::move(b_keys), &ctx);
      Pipeline b_pipe(std::move(b_scan), {}, std::move(b_sink), nullptr, {},
                      nullptr, nullptr, &ctx);
      ASSERT_TRUE(b_pipe.Execute().ok());
    }
    ASSERT_TRUE(state->spilled);

    uint64_t rows = 0;
    uint64_t mark_true = 0;
    uint64_t mark_false = 0;
    {
      auto p_scan = std::make_unique<PhysicalSeqScan>(
          p_tbl, std::vector<uint32_t>{0u, 1u, 2u}, txn.get(),
          std::vector<RuntimeFilterProbeSpec>{}, &ctx);
      std::vector<std::unique_ptr<PhysicalOperator>> ops;
      ops.push_back(std::make_unique<HashJoinProbeOp>(
          state, std::move(p_keys), /*residual=*/nullptr, &ctx));
      Pipeline p_pipe(std::move(p_scan), std::move(ops), nullptr, nullptr, {},
                      nullptr, nullptr, &ctx);

      DataChunk out;
      out.Initialize(state->output_types, kStandardVectorSize);
      while (true) {
        auto pull = p_pipe.PullNextChunk(&out);
        ASSERT_TRUE(pull.ok()) << pull.status().message();
        if (pull.value() == SourceResult::FINISHED) {
          break;
        }
        rows += out.size();
        if (tc.join_type == JoinType::MARK) {
          for (size_t r = 0; r < out.size(); ++r) {
            EXPECT_FALSE(out.data(3).IsNull(r));
            if (out.data(3).GetBool(r)) {
              ++mark_true;
            } else {
              ++mark_false;
            }
          }
        }
      }
      p_pipe.CloseStream();
    }
    EXPECT_EQ(rows, tc.expected_rows)
        << "join_type=" << static_cast<int>(tc.join_type);
    if (tc.join_type == JoinType::MARK) {
      EXPECT_EQ(mark_true, 6u);
      EXPECT_EQ(mark_false, 4u);
    }

    EXPECT_GT(state->skew_slice_count, 0u);
    EXPECT_GT(state->skew_max_build_rows, 10u);

    state.reset();
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
    EXPECT_LE(db->memory_pool()->QueryPeakBytes(), 512 * kKiB);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(dir.CountSpillFiles(), 0u);
  }

  // Also verify `SINGLE` cardinality violation (`21000`) when >1 build match
  // spans skewed slices without a narrowing residual predicate.
  {
    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);
    ExecContext ctx;
    ctx.services.catalog = db->catalog();
    ctx.services.memory_pool = db->memory_pool();
    ctx.services.spill_engine = db->spill_engine();
    ctx.config.txn = txn.get();
    ctx.config.work_mem_bytes = 32 * kKiB;
    ctx.config.spill_dir = db->spill_dir();
    ctx.state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        db->memory_pool(), MemoryClass::STANDARD);

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = JoinType::SINGLE;
    state->output_build_first = false;
    state->build_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::TEXT}};
    state->probe_types = {LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
                          LogicalType{TypeId::TEXT}};
    state->output_types = state->probe_types;
    state->output_types.insert(state->output_types.end(),
                               state->build_types.begin(),
                               state->build_types.end());

    std::vector<std::unique_ptr<PhysicalExpr>> b_keys;
    b_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        1u, LogicalType{TypeId::INT4}, "k"));
    std::vector<std::unique_ptr<PhysicalExpr>> p_keys;
    p_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        1u, LogicalType{TypeId::INT4}, "k"));

    auto b_scan = std::make_unique<PhysicalSeqScan>(
        b_tbl, std::vector<uint32_t>{0u, 1u, 2u}, txn.get(),
        std::vector<RuntimeFilterProbeSpec>{}, &ctx);
    auto b_sink =
        std::make_unique<HashJoinBuildSink>(state, std::move(b_keys), &ctx);
    Pipeline b_pipe(std::move(b_scan), {}, std::move(b_sink), nullptr, {},
                    nullptr, nullptr, &ctx);
    ASSERT_TRUE(b_pipe.Execute().ok());

    auto p_scan = std::make_unique<PhysicalSeqScan>(
        p_tbl, std::vector<uint32_t>{0u, 1u, 2u}, txn.get(),
        std::vector<RuntimeFilterProbeSpec>{}, &ctx);
    std::vector<std::unique_ptr<PhysicalOperator>> ops;
    ops.push_back(std::make_unique<HashJoinProbeOp>(
        state, std::move(p_keys), /*residual=*/nullptr, &ctx));
    Pipeline p_pipe(std::move(p_scan), std::move(ops), nullptr, nullptr, {},
                    nullptr, nullptr, &ctx);

    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    Status err = Status::Ok();
    while (true) {
      auto pull = p_pipe.PullNextChunk(&out);
      if (!pull.ok()) {
        err = pull.status();
        break;
      }
      if (pull.value() == SourceResult::FINISHED) {
        break;
      }
    }
    p_pipe.CloseStream();
    ASSERT_FALSE(err.ok());
    EXPECT_EQ(err.sql_state(), SqlState::CARDINALITY_VIOLATION);

    state.reset();
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
    EXPECT_EQ(dir.CountSpillFiles(), 0u);
  }
}

TEST(MemoryBlindSpotsUnit, StatsAnalyzerReservoirFallbackAndEmptyOom) {
  ScopedUnitTempDir dir("stats_reservoir_oom");
  DbConfig cfg;
  cfg.data_dir = dir.Path() + "/db";
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 64 * kKiB;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  {
    auto s = db->CreateSession();
    ASSERT_TRUE(s->Execute("CREATE TABLE st_int (id INT PRIMARY KEY)").ok());
    ASSERT_TRUE(s->Execute("INSERT INTO st_int "
                           "SELECT g FROM generate_series(1, 200) AS g")
                    .ok());
  }

  auto tbl_res = db->catalog()->GetTable("public", "st_int");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  auto tbl = tbl_res.value();

  const uint64_t olap_cap = db->memory_pool()->OlapCapBytes();
  const uint64_t sso_pair =
      static_cast<uint64_t>(std::string().capacity()) * 2u;

  // 1. Empty fixed-width sample (`val_heap == 0`) must fail cleanly with
  //    `53200 OUT_OF_MEMORY` rather than silently skipping when even a 1-slot
  //    reservoir allocation exceeds remaining headroom.
  {
    const uint64_t leave_bytes =
        sizeof(ColumnStatsAccumulator) + sso_pair + (sizeof(Value) - 1u);
    ASSERT_GT(olap_cap, leave_bytes);
    const uint64_t ballast_bytes = olap_cap - leave_bytes;
    db->memory_pool()->ForceReserve(ballast_bytes,
                                    MemoryPoolKind::NON_SPILLABLE);

    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);
    ExecContext ctx;
    ctx.services.catalog = db->catalog();
    ctx.services.memory_pool = db->memory_pool();
    ctx.config.txn = txn.get();

    auto sample_res = ScanAndSampleTable(*txn, *tbl, &ctx);
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
    db->memory_pool()->Release(ballast_bytes, MemoryPoolKind::NON_SPILLABLE);

    ASSERT_FALSE(sample_res.ok());
    EXPECT_EQ(sample_res.status().sql_state(), SqlState::OUT_OF_MEMORY)
        << sample_res.status().message();
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }

  // 2. When `next_cap = 16` exceeds remaining headroom, fallback shrinks
  //    strictly smaller (`fallback_cap = 4 < 16`) instead of jumping 4x larger,
  //    caps cleanly once exhausted, and leaks zero bytes.
  {
    const uint64_t leave_bytes =
        sizeof(ColumnStatsAccumulator) + sso_pair + 6u * sizeof(Value);
    ASSERT_GT(olap_cap, leave_bytes);
    const uint64_t ballast_bytes = olap_cap - leave_bytes;
    db->memory_pool()->ForceReserve(ballast_bytes,
                                    MemoryPoolKind::NON_SPILLABLE);

    auto txn = db->txn_manager()->Begin(IsolationLevel::REPEATABLE_READ,
                                        AccessMode::READ_ONLY);
    ASSERT_NE(txn, nullptr);
    ExecContext ctx;
    ctx.services.catalog = db->catalog();
    ctx.services.memory_pool = db->memory_pool();
    ctx.config.txn = txn.get();

    auto sample_res = ScanAndSampleTable(*txn, *tbl, &ctx);
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());

    ASSERT_TRUE(sample_res.ok()) << sample_res.status().message();
    EXPECT_EQ(sample_res.value().row_count, 200u);
    ASSERT_EQ(sample_res.value().accs.size(), 1u);
    EXPECT_TRUE(sample_res.value().accs[0].sample_capped);
    EXPECT_GE(sample_res.value().accs[0].sample.size(), 4u);
    EXPECT_LE(sample_res.value().accs[0].sample.capacity(), 8u);

    sample_res.value() = TableAnalyzeSample{};
    db->memory_pool()->Release(ballast_bytes, MemoryPoolKind::NON_SPILLABLE);
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }
}

TEST(MemoryBlindSpotsUnit,
     TupleDataCollectionEstimateSerializedRowAdditionalBytes) {
  RootMemoryPool root(/*max_query_memory_bytes=*/0);
  OperatorMemoryPool pool(&root, /*work_mem_bytes=*/0, /*is_spillable=*/false);
  const std::vector<LogicalType> types = {
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::TEXT},
  };
  RowLayout layout(types);
  TupleDataCollection tdc(layout, &pool);

  DataChunk chunk;
  chunk.Initialize(types, /*capacity=*/2);
  chunk.SetCardinality(2);
  chunk.data(0).SetInt4(0, 1);
  chunk.data(1).SetText(0, std::string(32, 'A'));
  chunk.data(0).SetInt4(1, 2);
  chunk.data(1).SetText(1, std::string(32, 'B'));

  std::string rec0;
  std::string rec1;
  ASSERT_TRUE(layout.SerializeChunkRow(chunk, 0, &rec0).ok());
  ASSERT_TRUE(layout.SerializeChunkRow(chunk, 1, &rec1).ok());

  // First varlen > 12 B row allocates both initial data block and heap block.
  // `block_bytes()` is shrunk to `bit_floor(kDataBlockBytes / row_width) *
  // row_width` for power-of-2 shift/mask `RowPtr` addressing.
  const uint64_t est0 = tdc.EstimateSerializedRowAdditionalBytes(rec0);
  EXPECT_EQ(est0, tdc.block_bytes() + tdc.heap_block_bytes());
  const uint64_t before0 = tdc.ResidentBytes();
  ASSERT_TRUE(tdc.AppendSerializedRow(rec0).ok());
  EXPECT_EQ(tdc.ResidentBytes() - before0, est0);

  // Subsequent rows fitting inside active blocks predict 0 additional bytes.
  const uint64_t est1 = tdc.EstimateSerializedRowAdditionalBytes(rec1);
  EXPECT_EQ(est1, 0u);
  const uint64_t before1 = tdc.ResidentBytes();
  ASSERT_TRUE(tdc.AppendSerializedRow(rec1).ok());
  EXPECT_EQ(tdc.ResidentBytes() - before1, 0u);

  // Keep appending until the first data block or heap block fills and verify
  // every transition matches actual `ResidentBytes()` growth bit-for-bit.
  for (size_t i = 0; i < 3000; ++i) {
    const uint64_t est = tdc.EstimateSerializedRowAdditionalBytes(rec1);
    const uint64_t before = tdc.ResidentBytes();
    ASSERT_TRUE(tdc.AppendSerializedRow(rec1).ok());
    EXPECT_EQ(tdc.ResidentBytes() - before, est) << "iteration=" << i;
  }

  tdc.Reset();
  EXPECT_EQ(pool.UsedBytes(), 0u);
}

TEST(MemoryGovernanceTest, PrecomputedOlapSoftCapAndShouldSpillFastPathParity) {
  // 1. Verify `RootMemoryPool::OlapSoftCapBytes()` matches the exact
  //    overflow-safe `85%` formula across zero, normal, non-divisible, and
  //    near-`UINT64_MAX` limits.
  auto expected_soft_cap = [](uint64_t olap_cap) -> uint64_t {
    return (olap_cap / RootMemoryPool::kOlapSpillSoftRatioDen) *
               RootMemoryPool::kOlapSpillSoftRatioNum +
           ((olap_cap % RootMemoryPool::kOlapSpillSoftRatioDen) *
            RootMemoryPool::kOlapSpillSoftRatioNum) /
               RootMemoryPool::kOlapSpillSoftRatioDen;
  };

  {
    RootMemoryPool unlimited(/*max_query_memory_bytes=*/0,
                             /*oltp_shield_bytes=*/1 * kMiB);
    EXPECT_EQ(unlimited.OlapCapBytes(), 0u);
    EXPECT_EQ(unlimited.OlapSoftCapBytes(), 0u);
  }

  struct CapCase {
    uint64_t global_limit;
    uint64_t oltp_shield;
  };
  const CapCase kCases[] = {
      {4 * kMiB, 1 * kMiB},
      {3 * kMiB + 99u, 0u},
      {10 * kMiB + 73u, 2 * kMiB + 17u},
      {1ULL << 62, 16 * kMiB},
      {std::numeric_limits<uint64_t>::max(), 16 * kMiB},
      {std::numeric_limits<uint64_t>::max() - 17u, 0u},
  };
  for (const CapCase& tc : kCases) {
    RootMemoryPool root(tc.global_limit, tc.oltp_shield);
    const uint64_t olap_cap = root.OlapCapBytes();
    const uint64_t want_soft = expected_soft_cap(olap_cap);
    EXPECT_EQ(root.OlapSoftCapBytes(), want_soft);

    // For normal limits, `ComputeArbitratedBudget` with `work_mem >= soft_cap`
    // returns `OlapSoftCapBytes()` directly under zero pressure.
    if (tc.global_limit <= (16 * kMiB)) {
      EXPECT_EQ(root.ComputeArbitratedBudget(tc.global_limit, /*self_used=*/0,
                                             MemoryClass::STANDARD),
                want_soft);
    } else {
      // Large limits near `UINT64_MAX` must never overflow in arbitration.
      const uint64_t work_mem = 64 * kMiB;
      EXPECT_EQ(root.ComputeArbitratedBudget(work_mem, /*self_used=*/0,
                                             MemoryClass::STANDARD),
                work_mem);
    }
  }

  // 2. Early-exit and un-arbitrated `ShouldSpill` fast paths.
  {
    OperatorMemoryPool unguarded(nullptr, /*work_mem_bytes=*/0,
                                 /*is_spillable=*/true);
    EXPECT_FALSE(unguarded.ShouldSpill(0u));
    EXPECT_FALSE(unguarded.ShouldSpill(128 * kMiB));

    OperatorMemoryPool local_wm(nullptr, /*work_mem_bytes=*/256 * kKiB,
                                /*is_spillable=*/true);
    local_wm.Reserve(200 * kKiB);
    EXPECT_FALSE(local_wm.ShouldSpill(56 * kKiB));
    EXPECT_TRUE(local_wm.ShouldSpill(56 * kKiB + 1u));

    RootMemoryPool unlimited_root(/*max_query_memory_bytes=*/0);
    OperatorMemoryPool unlimited_op(&unlimited_root,
                                    /*work_mem_bytes=*/256 * kKiB,
                                    /*is_spillable=*/true);
    unlimited_op.Reserve(200 * kKiB);
    EXPECT_FALSE(unlimited_op.ShouldSpill(56 * kKiB));
    EXPECT_TRUE(unlimited_op.ShouldSpill(56 * kKiB + 1u));
  }

  // 3. `STANDARD` with `SpillableStageGroup` (`1` vs `4` active members) and
  //    protected `base_floor` shortcut under external `TXN_WRITE` pressure.
  {
    RootMemoryPool root(/*max_query_memory_bytes=*/4 * kMiB,
                        /*oltp_shield_bytes=*/1 * kMiB);
    auto group = std::make_shared<SpillableStageGroup>(&root);
    OperatorMemoryPool w0(&root, 2 * kMiB, /*is_spillable=*/true,
                          MemoryClass::STANDARD, group);
    w0.Reserve(32 * kKiB);
    const uint64_t soft_cap = root.OlapSoftCapBytes();
    const uint64_t single_budget = std::min<uint64_t>(2 * kMiB, soft_cap);
    EXPECT_EQ(w0.EffectiveWorkMemBytes(), single_budget);
    EXPECT_FALSE(w0.ShouldSpill(single_budget - 32 * kKiB));
    EXPECT_TRUE(w0.ShouldSpill(single_budget - 32 * kKiB + 1u));

    OperatorMemoryPool w1(&root, 2 * kMiB, /*is_spillable=*/true,
                          MemoryClass::STANDARD, group);
    OperatorMemoryPool w2(&root, 2 * kMiB, /*is_spillable=*/true,
                          MemoryClass::STANDARD, group);
    OperatorMemoryPool w3(&root, 2 * kMiB, /*is_spillable=*/true,
                          MemoryClass::STANDARD, group);
    w1.Reserve(32 * kKiB);
    w2.Reserve(32 * kKiB);
    w3.Reserve(32 * kKiB);
    ASSERT_EQ(group->ActiveMemberCount(), 4u);

    const uint64_t member_budget = single_budget / 4u;
    EXPECT_EQ(w0.EffectiveWorkMemBytes(), member_budget);
    EXPECT_FALSE(w0.ShouldSpill(member_budget - 32 * kKiB));
    EXPECT_TRUE(w0.ShouldSpill(member_budget - 32 * kKiB + 1u));

    // Saturate `TXN_WRITE` so `WouldExceedLimit` is true and `eff_budget`
    // collapses to `base_floor = 64 KiB`: within `64 KiB`, protected floor
    // keeps `ShouldSpill == false`; beyond `64 KiB`, `ShouldSpill == true`.
    root.ForceReserve(4 * kMiB, MemoryPoolKind::TXN_WRITE);
    EXPECT_EQ(w0.EffectiveWorkMemBytes(),
              RootMemoryPool::kMinArbitratedWorkMemBytes);
    EXPECT_FALSE(w0.ShouldSpill(32 * kKiB));
    EXPECT_TRUE(w0.ShouldSpill(32 * kKiB + 1u));
    root.Release(4 * kMiB, MemoryPoolKind::TXN_WRITE);
  }

  // 4. `OLTP_SHIELDED` parity across `SpillableStageGroup` (`1` vs `2` active
  //    members) AND the subtle boundary
  //    `cur_oltp <= OltpShieldBytes() < cur_oltp + additional_bytes`, where
  //    `member_floor_0` clamps `stage_budget / members` using `oltp_floor`
  //    (`256 KiB`), while `shortcut_floor` falls back to `base_floor` (`64 KiB`).
  {
    RootMemoryPool root(/*max_query_memory_bytes=*/4 * kMiB,
                        /*oltp_shield_bytes=*/1 * kMiB);
    auto group = std::make_shared<SpillableStageGroup>(&root);
    OperatorMemoryPool w0(&root, 2 * kMiB, /*is_spillable=*/true,
                          MemoryClass::OLTP_SHIELDED, group);
    OperatorMemoryPool w1(&root, 2 * kMiB, /*is_spillable=*/true,
                          MemoryClass::OLTP_SHIELDED, group);

    // Reserve `100 KiB` on `w0` and `860 KiB` on `w1`:
    //   - `cur_oltp = 960 KiB <= 1024 KiB (shield)` -> `64 KiB` shield left.
    //   - `members = 2`, `OltpProtectedFloor(2 MiB) = 512 KiB`, so
    //     `member_floor_0 = 512 KiB / 2 = 256 KiB`.
    w0.Reserve(100 * kKiB);
    w1.Reserve(860 * kKiB);
    ASSERT_EQ(group->ActiveMemberCount(), 2u);
    ASSERT_EQ(root.OltpShieldedBytes(), 960 * kKiB);

    // Push `TXN_WRITE` to `4 MiB` so `WouldExceedLimit` is true and
    // `stage_budget` collapses to `OltpProtectedFloor(2 MiB) = 512 KiB`
    // (`eff_budget = 256 KiB`).
    root.ForceReserve(4 * kMiB, MemoryPoolKind::TXN_WRITE);
    EXPECT_EQ(w0.EffectiveWorkMemBytes(), 256 * kKiB);

    // Case A (`cur_oltp + add <= shield`): `add = 64 KiB` -> `960 + 64 = 1024
    // KiB <= shield`, so `shortcut_floor = member_floor_0 = 256 KiB`, and
    // `used + add = 164 KiB <= 256 KiB` => `ShouldSpill == false`.
    EXPECT_FALSE(w0.ShouldSpill(64 * kKiB));

    // Case B (`cur_oltp <= shield < cur_oltp + add`): `add = 64 KiB + 1` ->
    // `used + add = 164 KiB + 1 <= eff_budget (256 KiB)`, BUT
    // `cur_oltp + add > shield`, so `shortcut_floor` drops to `base_floor`
    // (`64 KiB`). Since `used (100 KiB) > 64 KiB`, the shortcut does not fire
    // and `root.WouldExceedLimit` returns `true` => `ShouldSpill == true`.
    EXPECT_TRUE(w0.ShouldSpill(64 * kKiB + 1u));

    // Case C (`WouldExceedLimit == false` at the same boundary): release
    // `TXN_WRITE` so `total = 960 KiB < 4 MiB`. Now `used + add = 200 KiB <=
    // eff_budget (256 KiB)` still passes `eff_budget` (clamped by
    // `member_floor_0`), skips `shortcut_floor`, and `WouldExceedLimit` is
    // `false` => `ShouldSpill(100 KiB) == false`.
    root.Release(4 * kMiB, MemoryPoolKind::TXN_WRITE);
    EXPECT_FALSE(w0.ShouldSpill(100 * kKiB));

    // Case D (`cur_oltp > shield`): once `cur_oltp` exceeds `1 MiB`,
    // `eff_floor` and `member_floor_0` drop back to `base_floor = 64 KiB`.
    w1.Reserve(100 * kKiB);  // cur_oltp = 1060 KiB > 1024 KiB
    root.ForceReserve(4 * kMiB, MemoryPoolKind::TXN_WRITE);
    EXPECT_EQ(w0.EffectiveWorkMemBytes(),
              RootMemoryPool::kMinArbitratedWorkMemBytes);
    EXPECT_TRUE(w0.ShouldSpill(0u));
    root.Release(4 * kMiB, MemoryPoolKind::TXN_WRITE);
  }
}

}  // namespace
}  // namespace rocksql
