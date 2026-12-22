// =============================================================================
// tests/unit/sidecar_primitives_test.cpp — Shared Sidecar Primitives Unit Tests
// =============================================================================
//
// Directly exercises the shared `src/sidecar/` primitives:
//   1. `ArtifactIoGate`: blocks `MarkRetiredAndWait` until active
//      `ScopedWriteGuard`s release, signals `ScopedBlockingWait` hooks while
//      sleeping, rejects post-retire writers without affecting sibling IDs,
//      supports move-only guards, and resets cleanly via `Clear()`.
//   2. `MvccPkDeltaMap`: maintains descending `commit_ts` chains on out-of-order
//      inserts, deduplicates matching `commit_ts` with exact dynamic heap byte
//      delta accounting, resolves visibility at arbitrary `read_ts`, prunes
//      expired versions/keys with exact recomputation, and zeroes counters on
//      `Clear()`.
//   3. `sidecar_frame`: round-trips both `WriteFramedFile` and zero-extra-copy
//      `BeginFramedBuffer` + `FinalizeAndWriteFramedFile`, and rejects
//      truncation plus single-byte corruption across magic, version,
//      `payload_bytes`, payload, and the XXH3-64 trailer.
// =============================================================================

#include "sidecar/artifact_io_gate.hpp"
#include "sidecar/mvcc_pk_delta_map.hpp"
#include "sidecar/sidecar_binary_frame.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/base/atomic_file.hpp"
#include "common/obs/blocking_wait_scope.hpp"

namespace rocksql {
namespace {

struct TestDeltaVersion {
  uint64_t commit_ts = 0;
  std::string payload;
};

struct TestDeltaExtraBytes {
  [[nodiscard]] uint64_t operator()(const TestDeltaVersion& v) const noexcept {
    return static_cast<uint64_t>(v.payload.capacity());
  }
};

struct BlockingWaitCounter {
  std::atomic<int> enters{0};
  std::atomic<int> exits{0};

  static void OnEnter(void* ctx) noexcept {
    static_cast<BlockingWaitCounter*>(ctx)->enters.fetch_add(
        1, std::memory_order_relaxed);
  }

  static void OnExit(void* ctx) noexcept {
    static_cast<BlockingWaitCounter*>(ctx)->exits.fetch_add(
        1, std::memory_order_relaxed);
  }
};

class SidecarBinaryFrameTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_sidecar_frame_test_" + std::string(info->name()));
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_, ec);
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  [[nodiscard]] std::string FilePath(std::string_view name) const {
    return (dir_ / name).string();
  }

  static void WriteRawBytes(const std::string& path,
                            const std::vector<uint8_t>& bytes) {
    const Status st = atomic_file::WriteFileAtomically(
        path, std::string_view(reinterpret_cast<const char*>(bytes.data()),
                               bytes.size()));
    ASSERT_TRUE(st.ok()) << st.message();
  }

  static std::vector<uint8_t> ReadRawBytes(const std::string& path) {
    std::string raw;
    const Status st = atomic_file::ReadEntireFile(path, &raw);
    EXPECT_TRUE(st.ok()) << st.message();
    return std::vector<uint8_t>(raw.begin(), raw.end());
  }

  std::filesystem::path dir_;
};

// -----------------------------------------------------------------------------
// ArtifactIoGate
// -----------------------------------------------------------------------------

TEST(ArtifactIoGateTest,
     BlocksReclaimUntilActiveWritesReleaseAndRejectsLateWriters) {
  ArtifactIoGate gate;

  // Acquire two concurrent write guards for artifact 42 (plus a moved guard).
  ArtifactIoGate::ScopedWriteGuard guard1 = gate.TryBeginWrite(42);
  ASSERT_TRUE(static_cast<bool>(guard1));

  ArtifactIoGate::ScopedWriteGuard guard2 = gate.TryBeginWrite(42);
  ASSERT_TRUE(static_cast<bool>(guard2));

  ArtifactIoGate::ScopedWriteGuard moved_guard = std::move(guard2);
  EXPECT_FALSE(static_cast<bool>(guard2));
  ASSERT_TRUE(static_cast<bool>(moved_guard));

  // Unrelated artifact 99 must stay unaffected both before and after retire.
  ArtifactIoGate::ScopedWriteGuard sibling_before = gate.TryBeginWrite(99);
  ASSERT_TRUE(static_cast<bool>(sibling_before));
  sibling_before.Release();
  EXPECT_FALSE(static_cast<bool>(sibling_before));

  std::atomic<bool> waiter_started{false};
  std::atomic<bool> waiter_finished{false};
  BlockingWaitCounter wait_counter;

  std::thread waiter([&]() {
    ScopedBlockingWaitHooks hooks(BlockingWaitHooks{
        .on_enter = &BlockingWaitCounter::OnEnter,
        .on_exit = &BlockingWaitCounter::OnExit,
        .ctx = &wait_counter,
    });
    waiter_started.store(true, std::memory_order_release);
    gate.MarkRetiredAndWait(42);
    waiter_finished.store(true, std::memory_order_release);
  });

  while (!waiter_started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  // Give the waiter thread time to acquire `mu_`, mark 42 retired, and park.
  std::this_thread::sleep_for(std::chrono::milliseconds(40));

  EXPECT_TRUE(gate.IsRetired(42));
  EXPECT_FALSE(gate.IsRetired(99));
  EXPECT_FALSE(waiter_finished.load(std::memory_order_acquire));

  // Late writers for retired artifact 42 must be rejected immediately.
  ArtifactIoGate::ScopedWriteGuard late_guard = gate.TryBeginWrite(42);
  EXPECT_FALSE(static_cast<bool>(late_guard));

  // Releasing only one of the two active guards must keep waiter blocked.
  guard1.Release();
  EXPECT_FALSE(static_cast<bool>(guard1));
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  EXPECT_FALSE(waiter_finished.load(std::memory_order_acquire));

  // Sibling artifact 99 remains writable while 42 is retired and draining.
  ArtifactIoGate::ScopedWriteGuard sibling_during = gate.TryBeginWrite(99);
  EXPECT_TRUE(static_cast<bool>(sibling_during));
  sibling_during.Release();

  // Releasing the final active guard wakes the blocked reclaimer.
  moved_guard.Release();
  waiter.join();

  EXPECT_TRUE(waiter_finished.load(std::memory_order_acquire));
  EXPECT_GE(wait_counter.enters.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(wait_counter.enters.load(std::memory_order_relaxed),
            wait_counter.exits.load(std::memory_order_relaxed));

  // Post-drain writers for 42 remain rejected until `Clear()`.
  EXPECT_FALSE(static_cast<bool>(gate.TryBeginWrite(42)));

  // `MarkRetired` without blocking marks artifact 77 retired cleanly.
  gate.MarkRetired(77);
  EXPECT_TRUE(gate.IsRetired(77));
  EXPECT_FALSE(static_cast<bool>(gate.TryBeginWrite(77)));

  // `Clear()` resets all retired and active tracking state.
  gate.Clear();
  EXPECT_FALSE(gate.IsRetired(42));
  EXPECT_FALSE(gate.IsRetired(77));
  ArtifactIoGate::ScopedWriteGuard post_clear = gate.TryBeginWrite(42);
  EXPECT_TRUE(static_cast<bool>(post_clear));
}

// -----------------------------------------------------------------------------
// MvccPkDeltaMap
// -----------------------------------------------------------------------------

TEST(MvccPkDeltaMapTest,
     DescendingChainsDedupVisibilityAndPruneByteAccounting) {
  using DeltaMap = MvccPkDeltaMap<TestDeltaVersion, TestDeltaExtraBytes>;
  DeltaMap map;

  EXPECT_TRUE(map.Empty());
  EXPECT_EQ(map.KeyCount(), 0u);
  EXPECT_EQ(map.VersionCount(), 0u);
  EXPECT_EQ(map.EstimatedBytes(), 0u);

  const std::string pk_a = "pk_alpha_long_key_exceeding_sso_buffer";
  const std::string pk_b = "pk_beta_long_key_exceeding_sso_buffer";

  TestDeltaVersion v10{.commit_ts = 10, .payload = "v10"};
  const uint64_t v10_cap = v10.payload.capacity();
  map.InsertVersion(pk_a, std::move(v10));

  TestDeltaVersion v30{.commit_ts = 30, .payload = "v30"};
  const uint64_t v30_cap = v30.payload.capacity();
  map.InsertVersion(pk_a, std::move(v30));

  TestDeltaVersion v20{.commit_ts = 20, .payload = "v20_init"};
  const uint64_t v20_init_cap = v20.payload.capacity();
  map.InsertVersion(pk_a, std::move(v20));

  EXPECT_FALSE(map.Empty());
  EXPECT_EQ(map.KeyCount(), 1u);
  EXPECT_EQ(map.VersionCount(), 3u);

  // Verify strict descending `commit_ts` order inside the chain map.
  const auto chain_it = map.chains().find(pk_a);
  ASSERT_NE(chain_it, map.chains().end());
  ASSERT_EQ(chain_it->second.size(), 3u);
  EXPECT_EQ(chain_it->second[0].commit_ts, 30u);
  EXPECT_EQ(chain_it->second[1].commit_ts, 20u);
  EXPECT_EQ(chain_it->second[2].commit_ts, 10u);

  // Exact byte accounting after out-of-order inserts.
  const uint64_t stored_pk_a_cap = chain_it->first.capacity();
  EXPECT_GE(stored_pk_a_cap, pk_a.size());
  uint64_t expected_bytes =
      stored_pk_a_cap + DeltaMap::kPerKeyMapOverheadBytes +
      3u * sizeof(TestDeltaVersion) + v10_cap + v20_init_cap + v30_cap;
  EXPECT_EQ(map.EstimatedBytes(), expected_bytes);

  // MVCC visibility checks across boundaries.
  EXPECT_EQ(map.ResolveVisible(pk_a, 9), nullptr);
  ASSERT_NE(map.ResolveVisible(pk_a, 10), nullptr);
  EXPECT_EQ(map.ResolveVisible(pk_a, 10)->commit_ts, 10u);
  ASSERT_NE(map.ResolveVisible(pk_a, 25), nullptr);
  EXPECT_EQ(map.ResolveVisible(pk_a, 25)->commit_ts, 20u);
  EXPECT_EQ(map.ResolveVisible(pk_a, 25)->payload, "v20_init");
  ASSERT_NE(map.ResolveVisible(pk_a, 30), nullptr);
  EXPECT_EQ(map.ResolveVisible(pk_a, 30)->commit_ts, 30u);
  EXPECT_EQ(map.ResolveVisible("missing_pk", 100), nullptr);

  // Overwrite `commit_ts = 20` with a larger payload and verify exact delta.
  TestDeltaVersion v20_large{.commit_ts = 20, .payload = std::string(128, 'L')};
  const uint64_t v20_large_cap = v20_large.payload.capacity();
  ASSERT_GT(v20_large_cap, v20_init_cap);
  map.InsertVersion(pk_a, std::move(v20_large));

  expected_bytes += (v20_large_cap - v20_init_cap);
  EXPECT_EQ(map.VersionCount(), 3u);
  EXPECT_EQ(map.EstimatedBytes(), expected_bytes);
  ASSERT_NE(map.ResolveVisible(pk_a, 25), nullptr);
  EXPECT_EQ(map.ResolveVisible(pk_a, 25)->payload.size(), 128u);

  // Overwrite `commit_ts = 20` with a smaller payload and verify exact delta.
  TestDeltaVersion v20_small{.commit_ts = 20, .payload = "s"};
  const uint64_t v20_small_cap = v20_small.payload.capacity();
  ASSERT_LT(v20_small_cap, v20_large_cap);
  map.InsertVersion(pk_a, std::move(v20_small));

  expected_bytes -= (v20_large_cap - v20_small_cap);
  EXPECT_EQ(map.VersionCount(), 3u);
  EXPECT_EQ(map.EstimatedBytes(), expected_bytes);
  ASSERT_NE(map.ResolveVisible(pk_a, 25), nullptr);
  EXPECT_EQ(map.ResolveVisible(pk_a, 25)->payload, "s");

  // Second key whose entire history is `<= 20` must be completely erased.
  TestDeltaVersion b5{.commit_ts = 5, .payload = "b5"};
  TestDeltaVersion b20{.commit_ts = 20, .payload = "b20"};
  const uint64_t b5_cap = b5.payload.capacity();
  const uint64_t b20_cap = b20.payload.capacity();
  map.InsertVersion(pk_b, std::move(b5));
  map.InsertVersion(pk_b, std::move(b20));
  const uint64_t stored_pk_b_cap = map.chains().find(pk_b)->first.capacity();
  EXPECT_GE(stored_pk_b_cap, pk_b.size());
  EXPECT_EQ(map.KeyCount(), 2u);
  EXPECT_EQ(map.VersionCount(), 5u);
  EXPECT_EQ(map.EstimatedBytes(), expected_bytes + stored_pk_b_cap +
                                      DeltaMap::kPerKeyMapOverheadBytes +
                                      2u * sizeof(TestDeltaVersion) + b5_cap +
                                      b20_cap);

  // `PruneAtOrBelow(20)` leaves only `pk_a@30` and removes `pk_b` completely.
  map.PruneAtOrBelow(20);
  EXPECT_EQ(map.KeyCount(), 1u);
  EXPECT_EQ(map.VersionCount(), 1u);
  EXPECT_EQ(map.ResolveVisible(pk_b, 100), nullptr);
  EXPECT_EQ(map.ResolveVisible(pk_a, 29), nullptr);
  ASSERT_NE(map.ResolveVisible(pk_a, 30), nullptr);
  EXPECT_EQ(map.ResolveVisible(pk_a, 30)->payload, "v30");

  const uint64_t after_prune_expected =
      map.chains().find(pk_a)->first.capacity() +
      DeltaMap::kPerKeyMapOverheadBytes + sizeof(TestDeltaVersion) + v30_cap;
  EXPECT_EQ(map.EstimatedBytes(), after_prune_expected);

  // `Clear()` resets all counts and byte accounting to zero.
  map.Clear();
  EXPECT_TRUE(map.Empty());
  EXPECT_EQ(map.KeyCount(), 0u);
  EXPECT_EQ(map.VersionCount(), 0u);
  EXPECT_EQ(map.EstimatedBytes(), 0u);
}

// -----------------------------------------------------------------------------
// sidecar_frame
// -----------------------------------------------------------------------------

TEST_F(SidecarBinaryFrameTest, RoundTripAndCorruptionRejection) {
  constexpr std::string_view kMagic = "RSQLTEST";
  constexpr uint32_t kVersion = 3u;
  constexpr uint32_t kFlags = 0x5Au;

  const std::vector<uint8_t> payload = {0x01, 0x02, 0x7F, 0x80, 0xFE, 0xFF};

  // 1. Round-trip via `WriteFramedFile`.
  const std::string path_copy = FilePath("copy.bin");
  ASSERT_TRUE(sidecar_frame::WriteFramedFile(path_copy, kMagic, kVersion,
                                             kFlags, payload)
                  .ok());

  const auto read_copy =
      sidecar_frame::ReadFramedFile(path_copy, kMagic, kVersion);
  ASSERT_TRUE(read_copy.ok()) << read_copy.status().message();
  EXPECT_EQ(read_copy.value().version, kVersion);
  EXPECT_EQ(read_copy.value().flags, kFlags);
  EXPECT_EQ(std::vector<uint8_t>(read_copy.value().payload().begin(),
                                 read_copy.value().payload().end()),
            payload);

  // 2. Round-trip via zero-extra-copy `BeginFramedBuffer` +
  //    `FinalizeAndWriteFramedFile`.
  const std::string path_inplace = FilePath("inplace.bin");
  std::vector<uint8_t> buf = sidecar_frame::BeginFramedBuffer(payload.size());
  ASSERT_EQ(buf.size(), sidecar_frame::kFrameHeaderBytes);
  EXPECT_GE(buf.capacity(),
            sidecar_frame::kFrameOverheadBytes + payload.size());
  buf.insert(buf.end(), payload.begin(), payload.end());
  ASSERT_TRUE(sidecar_frame::FinalizeAndWriteFramedFile(path_inplace, kMagic,
                                                        kVersion, kFlags, &buf)
                  .ok());
  EXPECT_EQ(buf.size(), sidecar_frame::kFrameOverheadBytes + payload.size());

  const auto read_inplace =
      sidecar_frame::ReadFramedFile(path_inplace, kMagic, kVersion);
  ASSERT_TRUE(read_inplace.ok()) << read_inplace.status().message();
  EXPECT_EQ(read_inplace.value().version, kVersion);
  EXPECT_EQ(read_inplace.value().flags, kFlags);
  EXPECT_EQ(std::vector<uint8_t>(read_inplace.value().payload().begin(),
                                 read_inplace.value().payload().end()),
            payload);

  // Empty payload round-trip.
  const std::string path_empty = FilePath("empty.bin");
  ASSERT_TRUE(
      sidecar_frame::WriteFramedFile(path_empty, kMagic, kVersion, 0u, {})
          .ok());
  const auto read_empty =
      sidecar_frame::ReadFramedFile(path_empty, kMagic, kVersion);
  ASSERT_TRUE(read_empty.ok()) << read_empty.status().message();
  EXPECT_TRUE(read_empty.value().payload().empty());

  // 3. Corruption rejection suite.
  const std::vector<uint8_t> good_bytes = ReadRawBytes(path_copy);
  ASSERT_EQ(good_bytes.size(),
            sidecar_frame::kFrameOverheadBytes + payload.size());

  // Truncated file (< 32 bytes).
  const std::string path_trunc = FilePath("truncated.bin");
  WriteRawBytes(path_trunc, std::vector<uint8_t>(good_bytes.begin(),
                                                 good_bytes.begin() + 31));
  EXPECT_FALSE(
      sidecar_frame::ReadFramedFile(path_trunc, kMagic, kVersion).ok());

  auto expect_flip_rejected = [&](std::string_view label, size_t byte_offset) {
    ASSERT_LT(byte_offset, good_bytes.size());
    std::vector<uint8_t> corrupted = good_bytes;
    corrupted[byte_offset] ^= 0x01u;
    const std::string p =
        FilePath(std::string("corrupt_") + std::string(label) + ".bin");
    WriteRawBytes(p, corrupted);
    const auto res = sidecar_frame::ReadFramedFile(p, kMagic, kVersion);
    EXPECT_FALSE(res.ok()) << "expected corruption failure for " << label
                           << " at byte " << byte_offset;
  };

  expect_flip_rejected("magic", 0u);
  expect_flip_rejected("version", 8u);
  expect_flip_rejected("payload_bytes", 16u);
  expect_flip_rejected("payload", sidecar_frame::kFrameHeaderBytes);
  expect_flip_rejected("trailer", good_bytes.size() - 1u);
}

}  // namespace
}  // namespace rocksql
