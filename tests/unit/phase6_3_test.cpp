// =============================================================================
// tests/unit/phase6_3_test.cpp — Phase 6.3 Unified Memory Governance & OLTP
//                                Shielded Cooperative Arbitration Unit Tests
// =============================================================================
//
// Exercises all Phase 6.3 (H7) pillars with deterministic assertions:
//   - H7.1: `alignas(64)` disjoint buckets in `MemoryManager`, 3x3
//           `TransferCategoryBytes` accounting, race-free `SpillableStageGroup`
//           single-slot parallel registration + `stage_budget / members` cap.
//   - H7.2: `MemoryClass::OLTP_SHIELDED` reserved headroom, protected floor
//           (up to 512 KiB), `TryReserve` bypass under OLAP saturation, and
//           monotonic `inside_olap_query` propagation.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/memory_manager.hpp"
#include "execution/olap_admission_gate.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

TEST(Phase6_3Test, H7MemoryManagerAlignmentDisjointBucketsAndStageGroup) {
  // 1. Verify cache-line alignment of `MemoryManager` and `TxnWriteMemoryCounter`.
  static_assert(alignof(MemoryManager) >= 64,
                "MemoryManager must be 64-byte cache-line aligned");
  static_assert(alignof(TxnWriteMemoryCounter) >= 64,
                "TxnWriteMemoryCounter must be 64-byte cache-line aligned");
  static_assert(alignof(SpillableStageGroup) >= 64,
                "SpillableStageGroup must be 64-byte cache-line aligned");

  // 2. Verify SQLSTATE codes added in Phase 6.3.
  EXPECT_EQ(SqlStateCode(SqlState::OUT_OF_MEMORY), "53200");
  EXPECT_EQ(SqlStateCode(SqlState::CANT_CHANGE_RUNTIME_PARAM), "55P02");

  // 3. Verify 3x3 disjoint bucket transfers preserve exact `CurrentBytes()` and
  //    never inflate `PeakBytes()`.
  MemoryManager mgr(/*max_query_memory_bytes=*/4 * kMiB,
                    /*oltp_shield_bytes=*/1 * kMiB);
  {
    MemoryTracker olap(&mgr, 2 * kMiB, MemoryClass::STANDARD);
    MemoryTracker oltp(&mgr, 1 * kMiB, MemoryClass::OLTP_SHIELDED);
    MemoryTracker non_spill(&mgr, 0, MemoryClass::STANDARD);

    olap.Reserve(200 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 0u);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 200 * kKiB);

    // OLAP_SPILLABLE -> OLTP_SHIELDED
    olap.TransferBytesTo(&oltp, 80 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 120 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 80 * kKiB);
    EXPECT_EQ(mgr.SpillableBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.CurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 200 * kKiB);

    // OLTP_SHIELDED -> NON_SPILLABLE
    oltp.TransferBytesTo(&non_spill, 50 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 30 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 50 * kKiB);
    EXPECT_EQ(mgr.CurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 200 * kKiB);

    // NON_SPILLABLE -> OLAP_SPILLABLE
    non_spill.TransferBytesTo(&olap, 50 * kKiB);
    EXPECT_EQ(mgr.OlapSpillableBytes(), 170 * kKiB);
    EXPECT_EQ(mgr.OltpShieldedBytes(), 30 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 200 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 200 * kKiB);
  }
  EXPECT_EQ(mgr.CurrentBytes(), 0u);
  EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);

  // 4. Verify `SpillableStageGroup` collapses 8 parallel workers into ONE
  //    global arbitration slot AND divides stage budget across active members
  //    to prevent `W * pool` overshoot.
  {
    auto stage_group = std::make_shared<SpillableStageGroup>(&mgr);
    std::vector<std::unique_ptr<MemoryTracker>> workers;
    workers.reserve(8);
    for (int i = 0; i < 8; ++i) {
      workers.push_back(std::make_unique<MemoryTracker>(
          &mgr, 4 * kMiB, MemoryClass::STANDARD, stage_group));
      workers.back()->Reserve(64 * kKiB);
    }

    EXPECT_EQ(stage_group->ActiveMemberCount(), 8u);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);

    // `olap_cap = 4 MiB - 1 MiB = 3 MiB`; divided across 8 active stage
    // members => `3 MiB / 8 = 384 KiB` per worker (NOT `3 MiB` each!).
    EXPECT_EQ(workers[0]->EffectiveWorkMemBytes(), 384 * kKiB);

    // Standalone tracker migrating into the group must never transiently dip
    // `ActiveSpillableTrackers()` or leak slots.
    MemoryTracker coord(&mgr, 4 * kMiB, MemoryClass::STANDARD);
    coord.Reserve(32 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 2u);
    coord.AttachStageGroup(stage_group);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);
    EXPECT_EQ(stage_group->ActiveMemberCount(), 9u);

    // Transfer worker bytes into coordinator cleanly.
    for (auto& w : workers) {
      w->TransferBytesTo(&coord, w->used_bytes());
    }
    EXPECT_EQ(stage_group->ActiveMemberCount(), 1u);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);
    EXPECT_EQ(coord.used_bytes(), (8 * 64 + 32) * kKiB);
  }
  EXPECT_EQ(mgr.CurrentBytes(), 0u);
  EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);

  // 5. Stress `SpillableStageGroup` concurrent `0 <-> 1` boundary transitions
  //    across 8 threads to prove zero leaked slots.
  {
    auto stress_group = std::make_shared<SpillableStageGroup>(&mgr);
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([&]() {
        MemoryTracker tr(&mgr, 1 * kMiB, MemoryClass::STANDARD, stress_group);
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
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 0u);
  }
}

TEST(Phase6_3Test, H7OltpShieldedFloorAndTryReserveUnderOlapSaturation) {
  // 4 MiB global cap with 1 MiB reserved OLTP shield -> OLAP cap is 3 MiB,
  // per-operator OLTP protected floor is 512 KiB.
  MemoryManager mgr(/*max_query_memory_bytes=*/4 * kMiB,
                    /*oltp_shield_bytes=*/1 * kMiB);

  // Saturate the OLAP slice completely (`3 MiB`), plus even a transient OLAP
  // overshoot (`3.5 MiB`) simulating an incumbent before its next spill check.
  MemoryTracker olap_heavy(&mgr, 4 * kMiB, MemoryClass::STANDARD);
  olap_heavy.Reserve(3584 * kKiB);  // 3.5 MiB
  EXPECT_TRUE(olap_heavy.ShouldSpill(64 * kKiB));

  // An OLTP mini-breaker (`TopN LIMIT 50` or `MultiIndexScan`) stays shielded
  // up to `512 KiB`: `ShouldSpill` returns false and `TryReserve` succeeds!
  MemoryTracker oltp_topn(&mgr, 4 * kMiB, MemoryClass::OLTP_SHIELDED);
  EXPECT_FALSE(oltp_topn.ShouldSpill(300 * kKiB));
  EXPECT_TRUE(oltp_topn.TryReserve(300 * kKiB));
  EXPECT_EQ(mgr.OltpShieldedBytes(), 300 * kKiB);
  EXPECT_FALSE(oltp_topn.ShouldSpill(200 * kKiB));
  EXPECT_TRUE(oltp_topn.TryReserve(200 * kKiB));  // total 500 KiB <= 512 KiB

  // If that non-OLAP query unexpectedly grows past `512 KiB`, it transitions
  // cleanly into cooperative spilling rather than OOMing the server.
  EXPECT_TRUE(oltp_topn.ShouldSpill(64 * kKiB));

  // Verify `TxnWriteMemoryCounter` pressure tightens OLAP arbitration while
  // keeping `CurrentBytes()` strictly scoped to query memory.
  mgr.txn_write_counter()->Add(2 * kMiB);
  EXPECT_EQ(mgr.TxnWriteBytes(), 2 * kMiB);
  EXPECT_EQ(mgr.CurrentBytes(), 4084 * kKiB);
  EXPECT_EQ(mgr.TotalTrackedBytes(), 4084 * kKiB + 2 * kMiB);
  EXPECT_TRUE(mgr.WouldExceedLimit(0, MemoryClass::STANDARD));
  mgr.txn_write_counter()->Sub(2 * kMiB);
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

}  // namespace
}  // namespace rocksql
