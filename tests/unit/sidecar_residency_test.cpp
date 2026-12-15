// =============================================================================
// tests/unit/sidecar_residency_test.cpp — SidecarResidencyGate & LRU Unit Tests
// =============================================================================

#include "runtime/sidecar_residency.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace rocksql {
namespace {

TEST(SidecarResidencyTest, SingleFlightReloadAndAntiThrashBackoff) {
  SidecarResidencyGate gate;
  EXPECT_EQ(gate.state(), SidecarResidencyState::READY);
  EXPECT_EQ(SidecarResidencyStateName(gate.state()), "READY");
  EXPECT_EQ(gate.evict_count(), 0u);
  EXPECT_EQ(gate.reload_count(), 0u);

  const uint64_t initial_epoch = gate.current_epoch();
  uint64_t evicted_epoch = 0;
  ASSERT_TRUE(gate.TryMarkEvicted(initial_epoch, &evicted_epoch));
  EXPECT_EQ(gate.state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(gate.evict_count(), 1u);
  EXPECT_GT(evicted_epoch, initial_epoch);

  // Already evicted -> cannot evict again.
  EXPECT_FALSE(gate.TryMarkEvicted(evicted_epoch));

  // Single-flight reload: first caller claims RELOADING, second fails.
  uint64_t reload_epoch = 0;
  ASSERT_TRUE(gate.TryBeginReload(/*now_ns=*/1000u, &reload_epoch));
  EXPECT_EQ(gate.state(), SidecarResidencyState::RELOADING);
  EXPECT_FALSE(gate.TryBeginReload(/*now_ns=*/1000u));

  // Aborting reload records backoff window and error message.
  gate.AbortReloadToEvicted(reload_epoch, /*now_ns=*/1000u,
                            /*backoff_ns=*/500u, "graph_index_oom");
  EXPECT_EQ(gate.state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(gate.last_error(), "graph_index_oom");

  // Inside anti-thrash backoff window -> rejected.
  EXPECT_FALSE(gate.TryBeginReload(/*now_ns=*/1200u));

  // Once backoff expires -> allowed and completes cleanly to READY.
  uint64_t retry_epoch = 0;
  ASSERT_TRUE(gate.TryBeginReload(/*now_ns=*/1500u, &retry_epoch));
  EXPECT_EQ(gate.state(), SidecarResidencyState::RELOADING);
  ASSERT_TRUE(gate.CompleteReload(retry_epoch));
  EXPECT_EQ(gate.state(), SidecarResidencyState::READY);
  EXPECT_EQ(gate.evict_count(), 1u);
  EXPECT_EQ(gate.reload_count(), 1u);
  EXPECT_TRUE(gate.last_error().empty());
}

TEST(SidecarResidencyTest, ConcurrentEvictCannotClobberFreshReload) {
  SidecarResidencyGate gate;
  const uint64_t stale_epoch = gate.current_epoch();
  ASSERT_TRUE(gate.TryMarkEvicted(stale_epoch));

  uint64_t reload_epoch = 0;
  ASSERT_TRUE(gate.TryBeginReload(/*now_ns=*/100u, &reload_epoch));

  // Spawn 4 waiters blocked on RELOADING while reload completes concurrently.
  std::atomic<int> started{0};
  std::atomic<int> ok_count{0};
  std::vector<std::thread> waiters;
  waiters.reserve(4);
  for (int i = 0; i < 4; ++i) {
    waiters.emplace_back([&]() {
      started.fetch_add(1, std::memory_order_release);
      const Status st = gate.WaitWhileReloading(
          /*timeout_ms=*/2000u, []() { return Status::Ok(); });
      if (st.ok()) {
        ok_count.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  while (started.load(std::memory_order_acquire) < 4) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(15));

  ASSERT_TRUE(gate.CompleteReload(reload_epoch));
  for (auto& t : waiters) {
    t.join();
  }

  EXPECT_EQ(ok_count.load(), 4);
  EXPECT_EQ(gate.state(), SidecarResidencyState::READY);

  // Stale epoch from prior READY generation MUST NOT evict the fresh reload.
  EXPECT_FALSE(gate.TryMarkEvicted(stale_epoch));
  EXPECT_EQ(gate.state(), SidecarResidencyState::READY);

  // Resync and failure transitions behave deterministically.
  uint64_t resync_epoch = 0;
  ASSERT_TRUE(gate.TryBeginResync(&resync_epoch));
  EXPECT_EQ(gate.state(), SidecarResidencyState::RESYNCING);
  gate.AbortResyncToEvicted(resync_epoch);
  EXPECT_EQ(gate.state(), SidecarResidencyState::EVICTED);

  gate.MarkFailed("corrupted_manifest");
  EXPECT_EQ(gate.state(), SidecarResidencyState::FAILED);
  EXPECT_EQ(gate.last_error(), "corrupted_manifest");
}

TEST(SidecarResidencyTest, WaitWhileReloadingHonorsTimeoutAndCancel) {
  SidecarResidencyGate gate;
  ASSERT_TRUE(gate.TryMarkEvicted(gate.current_epoch()));
  uint64_t reload_epoch = 0;
  ASSERT_TRUE(gate.TryBeginReload(/*now_ns=*/100u, &reload_epoch));

  // Short timeout fails with QUERY_CANCELED.
  const Status timeout_st = gate.WaitWhileReloading(
      /*timeout_ms=*/25u, []() { return Status::Ok(); });
  EXPECT_FALSE(timeout_st.ok());
  EXPECT_EQ(timeout_st.sql_state(), SqlState::QUERY_CANCELED);

  // Cancel callback aborts wait promptly.
  std::atomic<int> polls{0};
  const Status cancel_st = gate.WaitWhileReloading(
      /*timeout_ms=*/5000u, [&]() -> Status {
        if (polls.fetch_add(1, std::memory_order_relaxed) >= 1) {
          return Status::Error(SqlState::QUERY_CANCELED, "user cancelled");
        }
        return Status::Ok();
      });
  EXPECT_FALSE(cancel_st.ok());
  EXPECT_EQ(cancel_st.sql_state(), SqlState::QUERY_CANCELED);

  gate.AbortReloadToEvicted(reload_epoch, /*now_ns=*/200u, /*backoff_ns=*/0u);
}

TEST(SidecarResidencyTest, SelectLruEvictionVictimsOrderingAndExclusion) {
  const std::vector<LruEvictionCandidate> candidates = {
      {.id = 1,
       .resident_bytes = 500,
       .last_access_ns = 300,
       .evictable = true},
      {.id = 2,
       .resident_bytes = 400,
       .last_access_ns = 100,
       .evictable = false},
      {.id = 3,
       .resident_bytes = 300,
       .last_access_ns = 200,
       .evictable = true},
      {.id = 4,
       .resident_bytes = 300,
       .last_access_ns = 200,
       .evictable = true},
      {.id = 5,
       .resident_bytes = 600,
       .last_access_ns = 150,
       .evictable = true},
      {.id = 6, .resident_bytes = 0, .last_access_ns = 50, .evictable = true},
  };

  // Exclude id=5 (oldest evictable); need 500 bytes -> picks id=3 (300) +
  // id=4 (300) = 600 >= 500, stopping before id=1 (500).
  const std::vector<uint64_t> victims =
      SelectLruEvictionVictims(candidates, /*bytes_needed=*/500u,
                               /*exclude_id=*/5u);
  ASSERT_EQ(victims.size(), 2u);
  EXPECT_EQ(victims[0], 3u);
  EXPECT_EQ(victims[1], 4u);

  // Requesting 0 bytes selects no victims.
  EXPECT_TRUE(SelectLruEvictionVictims(candidates, 0u).empty());

  // TouchLru updates monotonic access timestamp.
  SidecarResidencyGate gate;
  gate.TouchLru(4200u);
  EXPECT_EQ(gate.last_access_ns(), 4200u);
}

}  // namespace
}  // namespace rocksql
