// =============================================================================
// tests/unit/phase5_5a_test.cpp — Phase 5.5a Unit Tests
// =============================================================================
//
// Exercises all Phase 5.5a subsystems (Bottleneck E5-b):
//   - Task 1: Wait-free cooperative `MemoryManager` dynamic arbitration
//             (`EffectiveWorkMemBytes`, non-zero floor guard, split spillable /
//             non-spillable counters, `MemoryTracker::TransferBytesTo`).
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "execution/memory_manager.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Task 1: Cooperative Wait-Free MemoryManager Arbitration & TransferBytesTo
// -----------------------------------------------------------------------------

TEST(Phase55aTest, MemoryManagerCooperativeArbitrationFloorTransferAndStress) {
  constexpr uint64_t kKiB = 1024ULL;

  // 1. Unlimited fast path (`max_query_memory_bytes == 0`): zero registration
  //    overhead and `EffectiveWorkMemBytes() == work_mem_bytes()`.
  {
    MemoryManager unlimited_mgr(/*max_query_memory_bytes=*/0);
    MemoryTracker t(&unlimited_mgr, 256 * kKiB);

    EXPECT_EQ(t.EffectiveWorkMemBytes(), 256 * kKiB);
    EXPECT_EQ(unlimited_mgr.ActiveSpillableTrackers(), 0u);

    t.Reserve(128 * kKiB);
    EXPECT_EQ(unlimited_mgr.ActiveSpillableTrackers(), 0u);
    EXPECT_EQ(unlimited_mgr.CurrentBytes(), 128 * kKiB);
    EXPECT_EQ(t.EffectiveWorkMemBytes(), 256 * kKiB);
    EXPECT_FALSE(t.ShouldSpill(64 * kKiB));
    EXPECT_TRUE(t.ShouldSpill(200 * kKiB));

    t.Release(128 * kKiB);
    EXPECT_EQ(unlimited_mgr.CurrentBytes(), 0u);
  }

  // 2. Cooperative multi-operator arbitration (`M = 512 KiB`, `W = 512 KiB`):
  //    lone operator gets full 512 KiB; arriving peers tighten `EffectiveWorkMem`
  //    fairly to `pool / N`, causing over-budget incumbents to spill proactively.
  {
    MemoryManager mgr(/*max_query_memory_bytes=*/512 * kKiB);
    MemoryTracker t1(&mgr, 512 * kKiB);
    MemoryTracker t2(&mgr, 512 * kKiB);
    MemoryTracker t3(&mgr, 512 * kKiB);
    MemoryTracker t4(&mgr, 512 * kKiB);

    // Unused trackers do not register until their `0 -> >0` transition.
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);
    EXPECT_EQ(t1.EffectiveWorkMemBytes(), 512 * kKiB);

    t1.Reserve(300 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);
    EXPECT_EQ(mgr.SpillableBytes(), 300 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(t1.EffectiveWorkMemBytes(), 512 * kKiB);
    EXPECT_FALSE(t1.ShouldSpill(64 * kKiB));

    // Three concurrent peers arrive (`N = 4`, `total_used > M / 2`): fair share
    // tightens to `512 KiB / 4 = 128 KiB`, so `t1` (holding 300 KiB) sees
    // `ShouldSpill() == true` immediately while `t2..t4` still have headroom.
    t2.Reserve(32 * kKiB);
    t3.Reserve(32 * kKiB);
    t4.Reserve(32 * kKiB);

    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 4u);
    EXPECT_EQ(t1.EffectiveWorkMemBytes(), 128 * kKiB);
    EXPECT_EQ(t2.EffectiveWorkMemBytes(), 128 * kKiB);
    EXPECT_TRUE(t1.ShouldSpill(0));
    EXPECT_FALSE(t2.ShouldSpill(32 * kKiB));

    // Releasing `t1` down to 0 unregisters it (`N = 3`) and immediately frees
    // headroom back to remaining active trackers.
    t1.Release(300 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 3u);
    EXPECT_GE(t2.EffectiveWorkMemBytes(), 512 * kKiB / 3);

    t2.Release(32 * kKiB);
    t3.Release(32 * kKiB);
    t4.Release(32 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 0u);
  }

  // 3. Review Focus #1 — Non-zero floor guard & no 1-row spill thrash when
  //    non-spillable RAM (`QueryResultSink`) temporarily exceeds `M`.
  {
    MemoryManager mgr(/*max_query_memory_bytes=*/512 * kKiB);
    MemoryTracker non_spill(&mgr, /*work_mem_bytes=*/0);
    MemoryTracker spill_op(&mgr, /*work_mem_bytes=*/512 * kKiB);

    non_spill.Reserve(600 * kKiB);
    EXPECT_EQ(mgr.NonSpillableBytes(), 600 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);

    // Must NEVER return 0 (`UNLIMITED` sentinel) or drop below `64 KiB` floor!
    EXPECT_EQ(mgr.ComputeArbitratedBudget(512 * kKiB, 0),
              MemoryManager::kMinArbitratedWorkMemBytes);
    EXPECT_EQ(spill_op.EffectiveWorkMemBytes(), 64 * kKiB);

    // Must NOT trigger 1-row thrash while `used + add <= min_floor (64 KiB)`,
    // yet MUST spill once `used + add > 64 KiB`.
    EXPECT_FALSE(spill_op.ShouldSpill(32 * kKiB));
    spill_op.Reserve(48 * kKiB);
    EXPECT_FALSE(spill_op.ShouldSpill(16 * kKiB));
    EXPECT_TRUE(spill_op.ShouldSpill(17 * kKiB));

    // Tiny explicit `work_mem < 64 KiB` is still strictly respected.
    MemoryTracker tiny_op(&mgr, /*work_mem_bytes=*/16 * kKiB);
    EXPECT_EQ(tiny_op.EffectiveWorkMemBytes(), 16 * kKiB);
    EXPECT_FALSE(tiny_op.ShouldSpill(16 * kKiB));
    EXPECT_TRUE(tiny_op.ShouldSpill(17 * kKiB));

    spill_op.Release(48 * kKiB);
    non_spill.Release(600 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 0u);
  }

  // 4. Failed `TryReserve()` must NOT leak `ActiveSpillableTrackers()`.
  {
    MemoryManager mgr(/*max_query_memory_bytes=*/128 * kKiB);
    MemoryTracker holder(&mgr, 128 * kKiB);
    MemoryTracker probe(&mgr, 128 * kKiB);

    ASSERT_TRUE(holder.TryReserve(100 * kKiB));
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);

    EXPECT_FALSE(probe.TryReserve(64 * kKiB));
    EXPECT_EQ(probe.used_bytes(), 0u);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);

    holder.Release(100 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);
    EXPECT_EQ(mgr.CurrentBytes(), 0u);
  }

  // 5. `TransferBytesTo()` moves bytes across trackers on the same
  //    `MemoryManager` with ZERO `PeakBytes()` doubling.
  {
    MemoryManager mgr(/*max_query_memory_bytes=*/512 * kKiB);
    MemoryTracker src(&mgr, 256 * kKiB);
    MemoryTracker dst(&mgr, 256 * kKiB);

    src.Reserve(100 * kKiB);
    EXPECT_EQ(mgr.CurrentBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);

    src.TransferBytesTo(&dst, 100 * kKiB);
    EXPECT_EQ(src.used_bytes(), 0u);
    EXPECT_EQ(dst.used_bytes(), 100 * kKiB);
    EXPECT_EQ(dst.peak_bytes(), 100 * kKiB);
    EXPECT_EQ(mgr.CurrentBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.PeakBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 1u);

    // Cross-category transfer (spillable -> non-spillable) also preserves
    // `CurrentBytes()` and `PeakBytes()` while updating split counters.
    MemoryTracker non_spill_dst(&mgr, 0);
    dst.TransferBytesTo(&non_spill_dst, 100 * kKiB);
    EXPECT_EQ(dst.used_bytes(), 0u);
    EXPECT_EQ(non_spill_dst.used_bytes(), 100 * kKiB);
    EXPECT_EQ(mgr.SpillableBytes(), 0u);
    EXPECT_EQ(mgr.NonSpillableBytes(), 100 * kKiB);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);
    EXPECT_EQ(mgr.PeakBytes(), 100 * kKiB);
  }

  // 6. 8-thread concurrent reserve/release/transfer stress test.
  {
    MemoryManager mgr(/*max_query_memory_bytes=*/1024 * kKiB);
    std::vector<std::thread> threads;
    threads.reserve(8);

    for (int tid = 0; tid < 8; ++tid) {
      threads.emplace_back([&mgr, tid]() {
        MemoryTracker a(&mgr, 256 * kKiB);
        MemoryTracker b(&mgr, (tid % 2 == 0) ? 256 * kKiB : 0);

        for (int iter = 0; iter < 500; ++iter) {
          a.Reserve(4 * kKiB);
          (void)a.EffectiveWorkMemBytes();
          (void)a.ShouldSpill(8 * kKiB);
          a.TransferBytesTo(&b, 2 * kKiB);
          a.Release(2 * kKiB);
          b.Release(2 * kKiB);
        }
      });
    }

    for (std::thread& th : threads) {
      th.join();
    }

    EXPECT_EQ(mgr.CurrentBytes(), 0u);
    EXPECT_EQ(mgr.SpillableBytes(), 0u);
    EXPECT_EQ(mgr.NonSpillableBytes(), 0u);
    EXPECT_EQ(mgr.ActiveSpillableTrackers(), 0u);
  }
}

}  // namespace
}  // namespace rocksql
