// =============================================================================
// tests/unit/memory_pool_test.cpp — Hierarchical MemoryPool Unit Tests
// =============================================================================
//
// Exercises `RootMemoryPool`, `QueryMemoryPool`, `SpillableStageGroup`,
// `OperatorMemoryPool`, `TrackedByteBuffer`, and `TrackedReservation`:
//   - Unified atomic global cap across spillable and non-spillable OLAP tiers
//   - Full OLTP shield reserve under OLAP saturation and concurrent access
//   - 85% OLAP spill soft cushion leaving 15% headroom for non-spillable buffers
//   - Thread-safe `QueryMemoryPool::ReparentToOlap()` under concurrent workers
//   - Throttled elastic BlockCache hook with hysteresis and bounds clamping
//   - RAII `TrackedByteBuffer` and `TrackedReservation` OOM rollback & cleanup
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "common/base/status.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

TEST(MemoryPoolTest, UnifiedCeilingPreventsNonSpillableOvershoot) {
  static_assert(alignof(RootMemoryPool) >= 64,
                "RootMemoryPool must be 64-byte cache-line aligned");
  static_assert(alignof(SpillableStageGroup) >= 64,
                "SpillableStageGroup must be 64-byte cache-line aligned");

  RootMemoryPool root(/*max_query_memory_bytes=*/4 * kMiB,
                      /*oltp_shield_bytes=*/1 * kMiB);
  EXPECT_EQ(root.MaxQueryMemoryBytes(), 4 * kMiB);
  EXPECT_EQ(root.OltpShieldBytes(), 1 * kMiB);

  {
    OperatorMemoryPool olap_spill(&root, /*work_mem_bytes=*/4 * kMiB,
                                  /*is_spillable=*/true, MemoryClass::STANDARD);
    OperatorMemoryPool olap_non_spill(&root, /*work_mem_bytes=*/0,
                                      /*is_spillable=*/false,
                                      MemoryClass::STANDARD);

    // `olap_cap = 4 MiB - 1 MiB = 3 MiB`.
    ASSERT_TRUE(olap_spill.TryReserve(2 * kMiB));
    EXPECT_EQ(root.OlapSpillableBytes(), 2 * kMiB);
    EXPECT_EQ(root.TotalTrackedBytes(), 2 * kMiB);
    EXPECT_EQ(root.ActiveSpillableGroups(), 1u);

    // 2 MiB + 1.5 MiB = 3.5 MiB > 3 MiB `olap_cap` -> MUST fail with zero drift.
    EXPECT_FALSE(olap_non_spill.TryReserveNonSpillable(1536 * kKiB));
    EXPECT_LE(root.TotalTrackedBytes(), 3 * kMiB);
    EXPECT_EQ(root.NonSpillableBytes(), 0u);

    // 2 MiB + 512 KiB = 2.5 MiB <= 3 MiB `olap_cap` -> succeeds.
    EXPECT_TRUE(olap_non_spill.TryReserveNonSpillable(512 * kKiB));
    EXPECT_EQ(root.NonSpillableBytes(), 512 * kKiB);
    EXPECT_EQ(root.TotalTrackedBytes(), 2560 * kKiB);
    EXPECT_EQ(root.QueryCurrentBytes(), 2560 * kKiB);
    EXPECT_EQ(root.QueryPeakBytes(), 2560 * kKiB);

    // Transfer between spillable and non-spillable preserves total bytes.
    olap_spill.TransferTo(olap_non_spill, 256 * kKiB);
    EXPECT_EQ(root.OlapSpillableBytes(), 1792 * kKiB);
    EXPECT_EQ(root.NonSpillableBytes(), 768 * kKiB);
    EXPECT_EQ(root.TotalTrackedBytes(), 2560 * kKiB);

    // SnapshotTiers reflects all tier pools accurately.
    const auto tiers = root.SnapshotTiers();
    EXPECT_GE(tiers.size(), 6u);
  }

  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  EXPECT_EQ(root.OlapSpillableBytes(), 0u);
  EXPECT_EQ(root.NonSpillableBytes(), 0u);
  EXPECT_EQ(root.ActiveSpillableGroups(), 0u);
}

TEST(MemoryPoolTest, OltpShieldedGetsFullShieldReserve) {
  RootMemoryPool root(/*max_query_memory_bytes=*/4 * kMiB,
                      /*oltp_shield_bytes=*/1 * kMiB);

  {
    // Fill OLAP to full `olap_cap` (3 MiB).
    OperatorMemoryPool olap(&root, 4 * kMiB, /*is_spillable=*/true,
                            MemoryClass::STANDARD);
    ASSERT_TRUE(olap.TryReserve(2500 * kKiB));
    olap.Reserve(572 * kKiB);  // Exactly 3 MiB total.
    EXPECT_EQ(root.OlapSpillableBytes(), 3 * kMiB);
    EXPECT_FALSE(olap.TryReserve(64 * kKiB));

    // Two concurrent OLTP_SHIELDED non-spillable pools reserve 400 KiB each
    // (total 800 KiB <= 1 MiB shield) -> BOTH MUST succeed.
    OperatorMemoryPool oltp_a(&root, 0, /*is_spillable=*/false,
                              MemoryClass::OLTP_SHIELDED);
    OperatorMemoryPool oltp_b(&root, 0, /*is_spillable=*/false,
                              MemoryClass::OLTP_SHIELDED);
    OperatorMemoryPool oltp_c(&root, 0, /*is_spillable=*/false,
                              MemoryClass::OLTP_SHIELDED);

    EXPECT_TRUE(oltp_a.TryReserveNonSpillable(400 * kKiB));
    EXPECT_TRUE(oltp_b.TryReserveNonSpillable(400 * kKiB));
    EXPECT_EQ(root.OltpShieldedBytes(), 800 * kKiB);
    EXPECT_EQ(root.NonSpillableBytes(), 0u);

    // Third 400 KiB OLTP reservation exceeds the 1 MiB shield -> fails cleanly.
    EXPECT_FALSE(oltp_c.TryReserveNonSpillable(400 * kKiB));
    EXPECT_EQ(root.OltpShieldedBytes(), 800 * kKiB);

    // Even if `TXN_WRITE` briefly pushes `TotalTrackedBytes()` above
    // `global_limit_`, shield bypass allows the remaining 200 KiB OLTP slice.
    root.ForceReserve(512 * kKiB, MemoryPoolKind::TXN_WRITE);
    EXPECT_EQ(root.TxnWriteBytes(), 512 * kKiB);
    EXPECT_TRUE(oltp_c.TryReserveNonSpillable(200 * kKiB));
    EXPECT_EQ(root.OltpShieldedBytes(), 1000 * kKiB);
    EXPECT_FALSE(oltp_c.TryReserveNonSpillable(64 * kKiB));
    root.Release(512 * kKiB, MemoryPoolKind::TXN_WRITE);
  }

  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
  EXPECT_EQ(root.OltpShieldedBytes(), 0u);
  EXPECT_EQ(root.OlapSpillableBytes(), 0u);
  EXPECT_EQ(root.TxnWriteBytes(), 0u);
}

TEST(MemoryPoolTest, OlapSpillSoftCushion85Percent) {
  // With `olap_cap = 2 MiB`, 85% soft cap is 1,782,579 bytes (~1740 KiB).
  RootMemoryPool root(/*max_query_memory_bytes=*/2 * kMiB,
                      /*oltp_shield_bytes=*/0);
  const uint64_t olap_cap = 2 * kMiB;
  const uint64_t expected_soft_cap = (olap_cap * 85ULL) / 100ULL;

  const uint64_t arbitrated =
      root.ComputeArbitratedBudget(4 * kMiB, 0, MemoryClass::STANDARD);
  EXPECT_LE(arbitrated, expected_soft_cap);
  EXPECT_GE(arbitrated, RootMemoryPool::kMinArbitratedWorkMemBytes);

  {
    OperatorMemoryPool olap_op(&root, /*work_mem_bytes=*/4 * kMiB,
                               /*is_spillable=*/true, MemoryClass::STANDARD);
    EXPECT_EQ(olap_op.EffectiveWorkMemBytes(), arbitrated);
    EXPECT_FALSE(olap_op.ShouldSpill(1024 * kKiB));
    EXPECT_TRUE(olap_op.ShouldSpill(1800 * kKiB));

    // Verify the 15% cushion remains available for small OLAP non-spillable
    // allocations even when spillable usage reaches the soft cap.
    ASSERT_TRUE(olap_op.TryReserve(arbitrated));
    OperatorMemoryPool olap_sink(&root, 0, /*is_spillable=*/false,
                                 MemoryClass::STANDARD);
    EXPECT_TRUE(olap_sink.TryReserveNonSpillable(256 * kKiB));
    EXPECT_LE(root.TotalTrackedBytes(), olap_cap);
  }

  // Verify `SpillableStageGroup` collapses parallel workers into one slot.
  auto group = std::make_shared<SpillableStageGroup>(&root);
  OperatorMemoryPool w1(&root, 4 * kMiB, true, MemoryClass::STANDARD, group);
  OperatorMemoryPool w2(&root, 4 * kMiB, true, MemoryClass::STANDARD, group);
  ASSERT_TRUE(w1.TryReserve(64 * kKiB));
  ASSERT_TRUE(w2.TryReserve(64 * kKiB));
  EXPECT_EQ(group->ActiveMemberCount(), 2u);
  EXPECT_EQ(root.ActiveSpillableGroups(), 1u);
  EXPECT_LE(w1.EffectiveWorkMemBytes(), w1.StageWorkMemBytes());
}

TEST(MemoryPoolTest, ConcurrentReparentToOlapZeroDrift) {
  RootMemoryPool root(/*max_query_memory_bytes=*/32 * kMiB,
                      /*oltp_shield_bytes=*/8 * kMiB);

  // Deterministic tier migration check before concurrent stress.
  {
    auto qp =
        std::make_shared<QueryMemoryPool>(&root, MemoryClass::OLTP_SHIELDED);
    OperatorMemoryPool spill_op(qp, 4 * kMiB, /*is_spillable=*/true);
    OperatorMemoryPool non_spill_op(qp, 0, /*is_spillable=*/false);

    ASSERT_TRUE(spill_op.TryReserve(512 * kKiB));
    ASSERT_TRUE(non_spill_op.TryReserveNonSpillable(256 * kKiB));
    EXPECT_EQ(root.OltpShieldedBytes(), 768 * kKiB);
    EXPECT_EQ(root.OlapSpillableBytes(), 0u);
    EXPECT_EQ(root.NonSpillableBytes(), 0u);

    qp->ReparentToOlap();
    qp->ReparentToOlap();  // Idempotent on already-STANDARD pool.
    EXPECT_EQ(qp->mem_class(), MemoryClass::STANDARD);
    EXPECT_EQ(root.OltpShieldedBytes(), 0u);
    EXPECT_EQ(root.OlapSpillableBytes(), 512 * kKiB);
    EXPECT_EQ(root.NonSpillableBytes(), 256 * kKiB);
    EXPECT_EQ(root.TotalTrackedBytes(), 768 * kKiB);
  }
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);

  // Concurrent stress: 4 worker threads rapidly reserve/release both spillable
  // and non-spillable pools while main thread calls `ReparentToOlap()`.
  {
    auto qp =
        std::make_shared<QueryMemoryPool>(&root, MemoryClass::OLTP_SHIELDED);
    std::atomic<bool> start{false};
    std::vector<std::thread> workers;
    workers.reserve(4);

    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
        OperatorMemoryPool spill_pool(qp, 2 * kMiB, /*is_spillable=*/true);
        OperatorMemoryPool non_spill_pool(qp, 0, /*is_spillable=*/false);
        while (!start.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        for (int i = 0; i < 400; ++i) {
          const uint64_t sz =
              static_cast<uint64_t>(((t + i) % 8) + 1) * 4 * kKiB;
          if (spill_pool.TryReserve(sz)) {
            if ((i % 3) == 0) {
              spill_pool.Release(sz / 2);
            }
          }
          if (non_spill_pool.TryReserveNonSpillable(sz)) {
            if ((i % 2) == 0) {
              non_spill_pool.Release(sz);
            }
          }
          if ((i % 17) == 0) {
            spill_pool.Release(spill_pool.UsedBytes());
            non_spill_pool.Release(non_spill_pool.UsedBytes());
          }
        }
      });
    }

    start.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    qp->ReparentToOlap();
    for (auto& w : workers) {
      w.join();
    }
    EXPECT_EQ(qp->mem_class(), MemoryClass::STANDARD);
  }

  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
  EXPECT_EQ(root.OltpShieldedBytes(), 0u);
  EXPECT_EQ(root.OlapSpillableBytes(), 0u);
  EXPECT_EQ(root.NonSpillableBytes(), 0u);
  EXPECT_EQ(root.ActiveSpillableGroups(), 0u);
}

TEST(MemoryPoolTest, ElasticCacheHookHysteresisAndBounds) {
  RootMemoryPool root(/*max_query_memory_bytes=*/64 * kMiB,
                      /*oltp_shield_bytes=*/8 * kMiB);

  std::vector<size_t> resize_events;
  root.SetElasticCacheHook(ElasticCacheConfig{
      /*min_cache_bytes=*/16 * kMiB,
      /*max_cache_bytes=*/32 * kMiB,
      /*shared_budget_bytes=*/48 * kMiB,
      /*resize_fn=*/[&](size_t new_cap) { resize_events.push_back(new_cap); },
  });
  EXPECT_EQ(root.CurrentElasticCacheBytes(), 32 * kMiB);

  OperatorMemoryPool op(&root, 0, /*is_spillable=*/false,
                        MemoryClass::STANDARD);

  // Small < 4 MiB reservation must not thrash callback.
  ASSERT_TRUE(op.TryReserveNonSpillable(2 * kMiB));
  EXPECT_TRUE(resize_events.empty());

  // Wait past default 100ms throttle, then push used to 20 MiB -> target 28 MiB.
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  ASSERT_TRUE(op.TryReserveNonSpillable(18 * kMiB));
  ASSERT_EQ(resize_events.size(), 1u);
  EXPECT_EQ(resize_events.back(), 28 * kMiB);
  EXPECT_EQ(root.CurrentElasticCacheBytes(), 28 * kMiB);

  // Immediate reservation within 100ms is throttled without callback thrash.
  ASSERT_TRUE(op.TryReserveNonSpillable(4 * kMiB));
  EXPECT_EQ(resize_events.size(), 1u);

  // Wait past 100ms throttle and push total to 32 MiB -> clamped to min 16 MiB.
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  ASSERT_TRUE(op.TryReserveNonSpillable(8 * kMiB));
  ASSERT_EQ(resize_events.size(), 2u);
  EXPECT_EQ(resize_events.back(), 16 * kMiB);
  EXPECT_EQ(root.CurrentElasticCacheBytes(), 16 * kMiB);

  // Wait past 100ms throttle and release all 32 MiB -> expands back to 32 MiB.
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  op.Release(32 * kMiB);
  ASSERT_EQ(resize_events.size(), 3u);
  EXPECT_EQ(resize_events.back(), 32 * kMiB);
  EXPECT_EQ(root.CurrentElasticCacheBytes(), 32 * kMiB);

  root.ClearElasticCacheHook();
  EXPECT_EQ(root.CurrentElasticCacheBytes(), 0u);
}

TEST(MemoryPoolTest, TrackedByteBufferAndReservationRaii) {
  RootMemoryPool root(/*max_query_memory_bytes=*/1 * kMiB,
                      /*oltp_shield_bytes=*/0);
  OperatorMemoryPool op(&root, 0, /*is_spillable=*/false,
                        MemoryClass::STANDARD);

  {
    TrackedByteBuffer buf(&op);
    ASSERT_TRUE(buf.Resize(256 * kKiB).ok());
    EXPECT_EQ(buf.size(), 256 * kKiB);
    EXPECT_EQ(buf.capacity(), 256 * kKiB);
    EXPECT_EQ(op.UsedBytes(), 256 * kKiB);

    // Fill sentinel prefix to verify content preservation across ShrinkToFit.
    std::memset(buf.data(), 0xAB, 64);

    // Oversized resize returns 53200 without leaking prior reservation or
    // clobbering existing contents.
    const Status oom = buf.Resize(2 * kMiB);
    EXPECT_FALSE(oom.ok());
    EXPECT_EQ(oom.sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(SqlStateCode(oom.sql_state()), "53200");
    EXPECT_EQ(buf.size(), 256 * kKiB);
    EXPECT_EQ(buf.capacity(), 256 * kKiB);
    EXPECT_EQ(op.UsedBytes(), 256 * kKiB);
    EXPECT_EQ(buf.data()[0], 0xAB);
    EXPECT_EQ(buf.data()[63], 0xAB);

    // Shrink logical size and capacity, releasing exact delta.
    ASSERT_TRUE(buf.Resize(64 * kKiB).ok());
    buf.ShrinkToFit(/*max_keep=*/64 * kKiB);
    EXPECT_EQ(buf.size(), 64 * kKiB);
    EXPECT_EQ(buf.capacity(), 64 * kKiB);
    EXPECT_EQ(op.UsedBytes(), 64 * kKiB);
    EXPECT_EQ(buf.data()[0], 0xAB);
    EXPECT_EQ(buf.data()[63], 0xAB);
  }
  // Destructor releases remaining bytes cleanly to 0.
  EXPECT_EQ(op.UsedBytes(), 0u);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);

  {
    TrackedReservation guard(&op);
    ASSERT_TRUE(guard.TryAdd(512 * kKiB).ok());
    EXPECT_EQ(op.UsedBytes(), 512 * kKiB);

    const Status oom = guard.TryAdd(600 * kKiB);
    EXPECT_FALSE(oom.ok());
    EXPECT_EQ(oom.sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(op.UsedBytes(), 512 * kKiB);

    TrackedReservation moved_guard = std::move(guard);
    EXPECT_EQ(guard.reserved_bytes(), 0u);
    EXPECT_EQ(moved_guard.reserved_bytes(), 512 * kKiB);

    moved_guard.Release(128 * kKiB);
    EXPECT_EQ(op.UsedBytes(), 384 * kKiB);
  }
  EXPECT_EQ(op.UsedBytes(), 0u);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
}

TEST(MemoryPoolTest,
     ComputeArbitratedBudgetRespectsOltpUsedAndClampsWithoutUnderflow) {
  // `global_limit = 200 MiB`, `oltp_shield = 100 MiB` -> `OlapCapBytes = 100
  // MiB`, and `STANDARD` 85% soft spillable ceiling `eff_cap = 85 MiB`.
  RootMemoryPool root(/*max_query_memory_bytes=*/200 * kMiB,
                      /*oltp_shield_bytes=*/100 * kMiB);
  ASSERT_EQ(root.OltpShieldBytes(), 100 * kMiB);
  ASSERT_EQ(root.OlapCapBytes(), 100 * kMiB);

  constexpr uint64_t kWorkMem = 64 * kMiB;
  constexpr uint64_t kTinyWorkMem = 32 * kKiB;

  // Baseline (`OltpShieldedBytes() == 0`): full `work_mem` fits inside `85 MiB`.
  EXPECT_EQ(root.ComputeArbitratedBudget(kWorkMem, 0, MemoryClass::STANDARD),
            kWorkMem);

  OperatorMemoryPool oltp_op(&root, /*work_mem_bytes=*/0,
                             /*is_spillable=*/false,
                             MemoryClass::OLTP_SHIELDED);

  // Moderate `OltpShieldedBytes() == 50 MiB`: `pool = 85 MiB - 50 MiB = 35 MiB`.
  ASSERT_TRUE(oltp_op.TryReserveNonSpillable(50 * kMiB));
  EXPECT_EQ(root.OltpShieldedBytes(), 50 * kMiB);
  EXPECT_EQ(root.ComputeArbitratedBudget(kWorkMem, 0, MemoryClass::STANDARD),
            35 * kMiB);

  // Boundary `OltpShieldedBytes() == 90 MiB > eff_cap (85 MiB)`: MUST clamp
  // `pool` to `0` (zero unsigned underflow) and return `kMinArbitratedWorkMemBytes`
  // (or `work_mem` when `work_mem < kMinArbitratedWorkMemBytes`).
  ASSERT_TRUE(oltp_op.TryReserveNonSpillable(40 * kMiB));
  EXPECT_EQ(root.OltpShieldedBytes(), 90 * kMiB);
  EXPECT_EQ(root.ComputeArbitratedBudget(kWorkMem, 0, MemoryClass::STANDARD),
            RootMemoryPool::kMinArbitratedWorkMemBytes);
  EXPECT_EQ(
      root.ComputeArbitratedBudget(kTinyWorkMem, 0, MemoryClass::STANDARD),
      kTinyWorkMem);

  // Meanwhile an `OLTP_SHIELDED` caller within `oltp_shield_bytes_` (`90 <=
  // 100 MiB`) keeps its full `work_mem` against `global_limit = 200 MiB`.
  EXPECT_EQ(
      root.ComputeArbitratedBudget(kWorkMem, 0, MemoryClass::OLTP_SHIELDED),
      kWorkMem);

  oltp_op.Release(90 * kMiB);
  EXPECT_EQ(root.OltpShieldedBytes(), 0u);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
}

TEST(MemoryPoolTest, VectorIndexSubCapAndReleaseAccounting) {
  RootMemoryPool root(/*max_query_memory_bytes=*/20 * kMiB,
                      /*oltp_shield_bytes=*/4 * kMiB);
  // Default vector and text index sub-caps are each 25% of OlapCapBytes
  // (16 MiB / 4 = 4 MiB each, 50% combined sidecar ceiling).
  EXPECT_EQ(root.OlapCapBytes(), 16 * kMiB);
  EXPECT_EQ(root.VectorIndexLimitBytes(), 4 * kMiB);
  EXPECT_EQ(root.TextIndexLimitBytes(), 4 * kMiB);

  ASSERT_TRUE(root.ReserveVectorIndex(3 * kMiB));
  EXPECT_EQ(root.VectorIndexBytes(), 3 * kMiB);
  EXPECT_EQ(root.TotalTrackedBytes(), 3 * kMiB);
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);

  // Exceeding the 4 MiB vector sub-cap fails even though global budget has room.
  EXPECT_FALSE(root.ReserveVectorIndex(2 * kMiB));
  EXPECT_EQ(root.VectorIndexBytes(), 3 * kMiB);

  // Explicit sub-cap override raises the limit (bounded by OlapCapBytes).
  root.SetVectorIndexMemoryBudget(12 * kMiB);
  EXPECT_EQ(root.VectorIndexLimitBytes(), 12 * kMiB);
  ASSERT_TRUE(root.ReserveVectorIndex(4 * kMiB));
  EXPECT_EQ(root.VectorIndexBytes(), 7 * kMiB);

  // Reserve and enforce the dedicated `TEXT_INDEX` sub-cap independently.
  ASSERT_TRUE(root.ReserveTextIndex(3 * kMiB));
  EXPECT_EQ(root.TextIndexBytes(), 3 * kMiB);
  EXPECT_FALSE(root.ReserveTextIndex(2 * kMiB));
  root.SetTextIndexMemoryBudget(8 * kMiB);
  EXPECT_EQ(root.TextIndexLimitBytes(), 8 * kMiB);
  ASSERT_TRUE(root.ReserveTextIndex(2 * kMiB));
  EXPECT_EQ(root.TextIndexBytes(), 5 * kMiB);
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);

  // SnapshotTiers exposes both `vector_index` and `text_index` tiers.
  bool found_vec_tier = false;
  bool found_text_tier = false;
  for (const auto& t : root.SnapshotTiers()) {
    if (t.kind == MemoryPoolKind::VECTOR_INDEX) {
      found_vec_tier = true;
      EXPECT_STREQ(t.name, "vector_index");
      EXPECT_EQ(t.used_bytes, 7 * kMiB);
      EXPECT_EQ(t.limit_bytes, 12 * kMiB);
    }
    if (t.kind == MemoryPoolKind::TEXT_INDEX) {
      found_text_tier = true;
      EXPECT_STREQ(t.name, "text_index");
      EXPECT_EQ(t.used_bytes, 5 * kMiB);
      EXPECT_EQ(t.limit_bytes, 8 * kMiB);
    }
  }
  EXPECT_TRUE(found_vec_tier);
  EXPECT_TRUE(found_text_tier);

  root.ReleaseVectorIndex(7 * kMiB);
  root.ReleaseTextIndex(5 * kMiB);
  EXPECT_EQ(root.VectorIndexBytes(), 0u);
  EXPECT_EQ(root.TextIndexBytes(), 0u);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
}

TEST(MemoryPoolTest, StandardReserveDoesNotDoubleCountActiveOltpShieldBytes) {
  // 12 MiB global limit, 3 MiB OLTP shield -> 9 MiB non-OLTP cap.
  RootMemoryPool root(/*max_query_memory_bytes=*/12 * kMiB,
                      /*oltp_shield_bytes=*/3 * kMiB);
  ASSERT_EQ(root.OlapCapBytes(), 9 * kMiB);
  EXPECT_EQ(root.EffectiveStandardTotalCapBytes(), 9 * kMiB);

  OperatorMemoryPool oltp(&root, /*work_mem_bytes=*/0, /*is_spillable=*/false,
                          MemoryClass::OLTP_SHIELDED);
  OperatorMemoryPool std_spill(&root, /*work_mem_bytes=*/9 * kMiB,
                               /*is_spillable=*/true, MemoryClass::STANDARD);
  OperatorMemoryPool std_non_spill(&root, /*work_mem_bytes=*/0,
                                   /*is_spillable=*/false,
                                   MemoryClass::STANDARD);

  // Case 1: OLTP uses 2 MiB of its 3 MiB shield -> 1 MiB unclaimed shield
  // remains reserved, so STANDARD can still use its full 9 MiB (total 11 MiB):
  // 5 MiB spillable (inside soft cap) + 4 MiB non-spillable = 9 MiB.
  ASSERT_TRUE(oltp.TryReserveNonSpillable(2 * kMiB));
  EXPECT_EQ(root.EffectiveStandardTotalCapBytes(), 11 * kMiB);

  ASSERT_TRUE(std_spill.TryReserve(5 * kMiB));
  EXPECT_FALSE(root.WouldExceedLimit(4 * kMiB, MemoryClass::STANDARD));
  ASSERT_TRUE(std_non_spill.TryReserveNonSpillable(4 * kMiB));
  EXPECT_EQ(root.TotalTrackedBytes(), 11 * kMiB);

  // Non-OLTP is now at its exact 9 MiB cap; further STANDARD allocation MUST
  // fail so the remaining 1 MiB of OLTP shield stays untouched.
  EXPECT_TRUE(root.WouldExceedLimit(1, MemoryClass::STANDARD));
  EXPECT_FALSE(std_non_spill.TryReserveNonSpillable(1));

  // OLTP can still claim its remaining 1 MiB shield up to 12 MiB global cap.
  ASSERT_TRUE(oltp.TryReserveNonSpillable(1 * kMiB));
  EXPECT_EQ(root.TotalTrackedBytes(), 12 * kMiB);

  // Case 2: OLTP bursts to 5 MiB (> 3 MiB shield) while STANDARD holds 4.5 MiB
  // (total 9.5 MiB > 9 MiB `OlapCapBytes`, < 12 MiB `global_limit`). STANDARD
  // non-spillable reservations MUST succeed up to `global_limit_` (12 MiB).
  std_spill.Release(5 * kMiB);
  std_non_spill.Release(4 * kMiB);
  ASSERT_TRUE(oltp.TryReserveNonSpillable(2 * kMiB));  // OLTP = 5 MiB
  EXPECT_EQ(root.EffectiveStandardTotalCapBytes(), 12 * kMiB);

  ASSERT_TRUE(std_non_spill.TryReserveNonSpillable(4500 * kKiB));
  EXPECT_TRUE(std_non_spill.TryReserveNonSpillable(512 * kKiB));
  EXPECT_FALSE(std_non_spill.TryReserveNonSpillable(3 * kMiB));
  EXPECT_LE(root.TotalTrackedBytes(), 12 * kMiB);

  std_spill.Release(std_spill.UsedBytes());
  std_non_spill.Release(std_non_spill.UsedBytes());
  oltp.Release(oltp.UsedBytes());
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
}

TEST(MemoryPoolTest, GraphIndexTierBudgetClampingAndReserveRelease) {
  // Global 100 MiB, OLTP shield 20 MiB => OlapCap = 80 MiB.
  // Default auto cap for GRAPH_INDEX = 25% of OlapCap = 20 MiB.
  RootMemoryPool root(/*max_query_memory_bytes=*/100 * kMiB,
                      /*oltp_shield_bytes=*/20 * kMiB);
  EXPECT_EQ(root.GraphIndexLimitBytes(), 20 * kMiB);
  EXPECT_EQ(root.SidecarIndexLimitBytes(MemoryPoolKind::GRAPH_INDEX),
            20 * kMiB);

  ASSERT_TRUE(root.ReserveGraphIndex(12 * kMiB));
  EXPECT_EQ(root.GraphIndexBytes(), 12 * kMiB);
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  EXPECT_FALSE(root.ReserveGraphIndex(10 * kMiB));

  // Explicit budget larger than OlapCap clamps to OlapCap (80 MiB).
  root.SetGraphIndexMemoryBudget(200 * kMiB);
  EXPECT_EQ(root.GraphIndexLimitBytes(), 80 * kMiB);

  // Generic SidecarIndex API matches GraphIndex wrappers identically.
  ASSERT_TRUE(root.ReserveSidecarIndex(MemoryPoolKind::GRAPH_INDEX, 8 * kMiB));
  EXPECT_EQ(root.SidecarIndexBytes(MemoryPoolKind::GRAPH_INDEX), 20 * kMiB);
  root.ReleaseGraphIndex(20 * kMiB);
  EXPECT_EQ(root.GraphIndexBytes(), 0u);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);

  // SnapshotTiers exposes graph_index alongside vector_index and text_index.
  bool saw_graph = false;
  for (const auto& t : root.SnapshotTiers()) {
    if (t.kind == MemoryPoolKind::GRAPH_INDEX) {
      saw_graph = true;
      EXPECT_STREQ(t.name, "graph_index");
      EXPECT_EQ(t.peak_bytes, 20 * kMiB);
      EXPECT_EQ(t.limit_bytes, 80 * kMiB);
    }
  }
  EXPECT_TRUE(saw_graph);
}

TEST(MemoryPoolTest, GraphIndexTierUnboundedGlobalAndExplicitCap) {
  // Global_limit == 0 defaults to unlimited (0), while an explicit
  // SetGraphIndexMemoryBudget(N) enforces N.
  RootMemoryPool root(/*max_query_memory_bytes=*/0);
  EXPECT_EQ(root.GraphIndexLimitBytes(), 0u);
  ASSERT_TRUE(root.ReserveGraphIndex(64 * kMiB));
  EXPECT_EQ(root.GraphIndexBytes(), 64 * kMiB);
  root.ReleaseGraphIndex(64 * kMiB);

  root.SetGraphIndexMemoryBudget(16 * kMiB);
  EXPECT_EQ(root.GraphIndexLimitBytes(), 16 * kMiB);
  ASSERT_TRUE(root.ReserveGraphIndex(16 * kMiB));
  EXPECT_FALSE(root.ReserveGraphIndex(1u));
  root.ReleaseGraphIndex(16 * kMiB);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
}

TEST(MemoryPoolTest, SpatialIndexTierBudgetClampingAndReserveRelease) {
  // Global 100 MiB, OLTP shield 20 MiB => OlapCap = 80 MiB.
  // Default auto cap for SPATIAL_INDEX = 25% of OlapCap = 20 MiB.
  RootMemoryPool root(/*max_query_memory_bytes=*/100 * kMiB,
                      /*oltp_shield_bytes=*/20 * kMiB);
  EXPECT_EQ(root.SpatialIndexLimitBytes(), 20 * kMiB);
  EXPECT_EQ(root.SidecarIndexLimitBytes(MemoryPoolKind::SPATIAL_INDEX),
            20 * kMiB);

  ASSERT_TRUE(root.ReserveSpatialIndex(12 * kMiB));
  EXPECT_EQ(root.SpatialIndexBytes(), 12 * kMiB);
  EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  EXPECT_FALSE(root.ReserveSpatialIndex(10 * kMiB));

  // Explicit budget larger than OlapCap clamps to OlapCap (80 MiB).
  root.SetSpatialIndexMemoryBudget(200 * kMiB);
  EXPECT_EQ(root.SpatialIndexLimitBytes(), 80 * kMiB);

  // Generic SidecarIndex API matches SpatialIndex wrappers identically.
  ASSERT_TRUE(
      root.ReserveSidecarIndex(MemoryPoolKind::SPATIAL_INDEX, 8 * kMiB));
  EXPECT_EQ(root.SidecarIndexBytes(MemoryPoolKind::SPATIAL_INDEX), 20 * kMiB);
  root.ReleaseSpatialIndex(20 * kMiB);
  EXPECT_EQ(root.SpatialIndexBytes(), 0u);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);

  // SnapshotTiers exposes 10 rows including `spatial_index`.
  const auto tiers = root.SnapshotTiers();
  EXPECT_EQ(tiers.size(), 10u);
  bool saw_spatial = false;
  for (const auto& t : tiers) {
    if (t.kind == MemoryPoolKind::SPATIAL_INDEX) {
      saw_spatial = true;
      EXPECT_STREQ(t.name, "spatial_index");
      EXPECT_EQ(t.peak_bytes, 20 * kMiB);
      EXPECT_EQ(t.limit_bytes, 80 * kMiB);
    }
  }
  EXPECT_TRUE(saw_spatial);
}

TEST(MemoryPoolTest, SpatialIndexTierUnboundedGlobalAndExplicitCap) {
  RootMemoryPool root(/*max_query_memory_bytes=*/0);
  EXPECT_EQ(root.SpatialIndexLimitBytes(), 0u);
  ASSERT_TRUE(root.ReserveSpatialIndex(64 * kMiB));
  EXPECT_EQ(root.SpatialIndexBytes(), 64 * kMiB);
  root.ReleaseSpatialIndex(64 * kMiB);

  root.SetSpatialIndexMemoryBudget(16 * kMiB);
  EXPECT_EQ(root.SpatialIndexLimitBytes(), 16 * kMiB);
  ASSERT_TRUE(root.ReserveSpatialIndex(16 * kMiB));
  EXPECT_FALSE(root.ReserveSpatialIndex(1u));
  root.ReleaseSpatialIndex(16 * kMiB);
  EXPECT_EQ(root.TotalTrackedBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
