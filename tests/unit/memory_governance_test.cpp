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
//           monotonic `inside_olap_query` propagation.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/config.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "common/io/spill_engine.hpp"
#include "common/memory_pool.hpp"
#include "execution/olap_admission_gate.hpp"
#include "execution/olap_plan_classifier.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/dml_target_pk_set.hpp"
#include "execution/tuple_utils.hpp"
#include "planner/physical_plan.hpp"
#include "server/cli_config.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

TEST(MemoryGovernanceTest, H7MemoryManagerAlignmentDisjointBucketsAndStageGroup) {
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

TEST(MemoryGovernanceTest, H7OltpShieldedFloorAndTryReserveUnderOlapSaturation) {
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

  // Verify `InspectPlanForOlap` classifies heavy DISTINCT and SET_OP as OLAP.
  auto make_scan = [](double rows) {
    auto scan = std::make_unique<PhysicalPlanNode>(PhysicalPlanKind::SEQ_SCAN,
                                                   std::vector<ColumnSchema>{});
    scan->estimated_rows = rows;
    return scan;
  };

  PhysicalPlanNode distinct_plan(PhysicalPlanKind::DISTINCT, {});
  distinct_plan.estimated_rows = 5000.0;
  distinct_plan.children.push_back(make_scan(5000.0));
  EXPECT_TRUE(IsHeavyOlapPlan(distinct_plan, 4096.0));

  PhysicalPlanNode setop_plan(PhysicalPlanKind::SET_OP, {});
  setop_plan.estimated_rows = 5000.0;
  setop_plan.children.push_back(make_scan(5000.0));
  EXPECT_TRUE(IsHeavyOlapPlan(setop_plan, 4096.0));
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
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO big_sub "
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
  ASSERT_TRUE(
      sess->Parse("st_exp",
                  "EXPLAIN SELECT id, pad FROM big_sub ORDER BY pad", {})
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
  ASSERT_TRUE(
      sess->Parse("st_big", "SELECT id, pad FROM big_sub", {}).ok());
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
        const std::string key = "pk_" + std::string(64, 'k') + std::to_string(i);
        auto first = pk_set.MarkAndCheckFirstSeen(key);
        ASSERT_TRUE(first.ok()) << first.status().message();
        EXPECT_TRUE(first.value());
      }
      EXPECT_GT(pk_set.spill_count(), 0u);

      // Re-probing both spilled early keys and in-memory tail keys must return
      // `false` (already seen).
      for (int i = 0; i < 4000; i += 17) {
        const std::string key = "pk_" + std::string(64, 'k') + std::to_string(i);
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
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE src (k TEXT, delta INT)").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO tgt "
                      "SELECT repeat('P', 64) || g::TEXT, 10 "
                      "FROM generate_series(1, 1200) AS g")
                  .ok());
  // 2 matching rows per target key in `src` (2,400 joined rows).
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO src "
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

  auto del = sess->Execute(
      "DELETE FROM tgt USING src WHERE tgt.id = src.k");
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
                                 std::string(200, 'V'),
                                 WriteIntent::INSERT)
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
      sess->Execute("CREATE TABLE tx_mem (id INT PRIMARY KEY, body TEXT)").ok());
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute(
                      "INSERT INTO tx_mem "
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
    const char* bad_argv[] = {"rocksql-server", "--total-memory-budget=1048576"};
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

  // 2. Proportional derivation (35% block cache / 15% write buffer / 50% query
  //    memory, with 25% of query memory up to 16 MiB as OLTP shield).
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
    EXPECT_EQ(snap.block_cache_capacity_bytes, 35ULL * kMiB);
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
  }

  // 3. Reject explicit budgets whose sum exceeds `total_memory_budget_bytes`:
  //    both `block_cache + write_buffer >= total` and
  //    `block_cache + write_buffer + max_query_memory > total`.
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
    bad_qm_cfg.max_query_memory_bytes = 40ULL * kMiB;  // 22 + 10 + 40 = 72 > 64

    auto bad_qm_db = Database::Open(bad_qm_cfg);
    ASSERT_FALSE(bad_qm_db.ok());
    EXPECT_EQ(bad_qm_db.status().sql_state(),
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
    ASSERT_TRUE(sess->Execute(
                        "INSERT INTO nlj_a SELECT g, g FROM generate_series(1, 20) g")
                    .ok());
    ASSERT_TRUE(sess->Execute(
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

}  // namespace
}  // namespace rocksql
