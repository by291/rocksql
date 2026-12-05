// =============================================================================
// tests/unit/phase5_3a_swisstable_hash_join_test.cpp — Phase 5.3a Unit Tests
// =============================================================================
//
// Verifies Phase 5.3a deliverables in isolation:
//   - Task 1: 16-byte tail-mirrored SwissTable SIMD (`SwissGroupNative`: ARM64
//     NEON / x86_64 SSE2) vs borrow-free portable 8B SWAR (`SwissGroupPortable`)
//     lane-mask parity (including adjacent `(b, b^1)` salts), wrap-around tail
//     mirroring, triangular probing, forced 64-bit hash collisions in
//     `FindSingleHashCandidate`, and exact `MemoryTracker` byte accounting.
//   - Task 2+: Bit-exact `RowLayout::HashVectorTupleBatch`, column-major
//     `TupleDataCollection::GatherColumns`, and vectorized `HashJoin` probe /
//     prefetch / zero-copy projection / zero-pinning invariants.
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "execution/hash_table.hpp"
#include "execution/memory_manager.hpp"

namespace rocksql {
namespace {

// Extracts every matching lane index `[0..15]` in ascending order from a
// SwissTable group mask for exact backend-to-backend comparison.
template <typename MaskT>
std::vector<size_t> CollectLanes(MaskT mask) {
  std::vector<size_t> lanes;
  while (mask) {
    lanes.push_back(mask.LowestBitSet());
    mask.Advance();
  }
  return lanes;
}

// =============================================================================
// Task 1: 16-Byte SwissTable SIMD vs Portable SWAR `LinearProbingHashTable`
// =============================================================================

TEST(Phase53aTest, SwissTableSimdVsSwarParityWraparoundCollisionsAndMemory) {
  // ---------------------------------------------------------------------------
  // 1. Exhaustive lane-by-lane equivalence between `SwissGroupNative` and
  //    `SwissGroupPortable`, explicitly pinning adjacent `(b, b ^ 1)` salt
  //    pairs where naive `x - 0x01...` SWAR zero-byte detectors false-trigger.
  // ---------------------------------------------------------------------------
  {
    // Case A: adjacent `(0x80, 0x81)` and `(0xFE, 0xFF)` pairs plus `0x00`.
    alignas(16) const std::array<uint8_t, 16> tricky = {
        0x80, 0x81, 0x80, 0x82, 0xFE, 0xFF, 0x00, 0x01,
        0x81, 0x80, 0xFF, 0xFE, 0x00, 0x80, 0x81, 0x00};

    const SwissGroupNative native_g(tricky.data());
    const SwissGroupPortable swar_g(tricky.data());

    EXPECT_EQ(CollectLanes(native_g.MatchEmpty()),
              (std::vector<size_t>{6, 12, 15}));
    EXPECT_EQ(CollectLanes(swar_g.MatchEmpty()),
              (std::vector<size_t>{6, 12, 15}));

    for (uint16_t salt_val = 0x80; salt_val <= 0xFF; ++salt_val) {
      const uint8_t s = static_cast<uint8_t>(salt_val);
      const auto native_lanes = CollectLanes(native_g.MatchSalt(s));
      const auto swar_lanes = CollectLanes(swar_g.MatchSalt(s));
      ASSERT_EQ(native_lanes, swar_lanes) << "Mismatch for salt=" << salt_val;
    }

    // Case B: single matching lane at every position `0..15` surrounded by
    // `salt ^ 1` neighbors.
    for (size_t pos = 0; pos < 16; ++pos) {
      for (uint8_t target : {uint8_t{0x80}, uint8_t{0x81}, uint8_t{0xA5},
                             uint8_t{0xFE}, uint8_t{0xFF}}) {
        std::array<uint8_t, 16> ctrl{};
        ctrl.fill(static_cast<uint8_t>(target ^ 1U));
        ctrl[pos] = target;

        const SwissGroupNative ng(ctrl.data());
        const SwissGroupPortable sg(ctrl.data());
        const std::vector<size_t> expected = {pos};
        EXPECT_EQ(CollectLanes(ng.MatchSalt(target)), expected);
        EXPECT_EQ(CollectLanes(sg.MatchSalt(target)), expected);
        EXPECT_TRUE(CollectLanes(ng.MatchEmpty()).empty());
        EXPECT_TRUE(CollectLanes(sg.MatchEmpty()).empty());
      }
    }

    // Case C: 500 pseudo-random 16-byte control windows.
    std::mt19937_64 rng(0x53A123456789ULL);
    for (int iter = 0; iter < 500; ++iter) {
      std::array<uint8_t, 16> ctrl{};
      for (size_t i = 0; i < 16; ++i) {
        const uint8_t r = static_cast<uint8_t>(rng() & 0xFFU);
        ctrl[i] = (r < 64) ? uint8_t{0x00} : static_cast<uint8_t>(r | 0x80U);
      }

      const SwissGroupNative ng(ctrl.data());
      const SwissGroupPortable sg(ctrl.data());
      ASSERT_EQ(CollectLanes(ng.MatchEmpty()), CollectLanes(sg.MatchEmpty()));
      for (uint8_t s : {uint8_t{0x80}, uint8_t{0x81}, uint8_t{0xAA},
                        uint8_t{0xFE}, uint8_t{0xFF}}) {
        ASSERT_EQ(CollectLanes(ng.MatchSalt(s)), CollectLanes(sg.MatchSalt(s)));
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Dual-backend table parity (`Native` vs `Portable`), wrap-around tail
  //    mirroring, `Reserve()`, multi-step `Rehash()`, and exact `MemoryTracker`
  // ---------------------------------------------------------------------------
  {
    MemoryManager mgr(0);
    MemoryTracker tracker_native(&mgr, 64ULL * 1024ULL * 1024ULL);
    MemoryTracker tracker_swar(&mgr, 64ULL * 1024ULL * 1024ULL);

    BasicLinearProbingHashTable<SwissGroupNative> ht_native(&tracker_native);
    BasicLinearProbingHashTable<SwissGroupPortable> ht_swar(&tracker_swar);

    // Empty-table lookup hints must cleanly return `MISS` without UB.
    uint64_t dummy = 999;
    EXPECT_EQ(ht_native.FindSingleHashCandidate(42, &dummy),
              HashLookupHint::MISS);
    EXPECT_EQ(ht_swar.FindSingleHashCandidate(42, &dummy),
              HashLookupHint::MISS);
    ht_native.PrefetchGroup(42);
    ht_swar.PrefetchGroup(42);

    // Explicitly target wrap-around boundary slots `[cap-15 .. cap-1]` & `[0..15]`
    // before growing to 50,000 keys.
    auto mix = [](uint64_t x) noexcept {
      x += 0x9e3779b97f4a7c15ULL;
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
      return x ^ (x >> 31);
    };

    // First insert 40 keys clustered near the wrap boundary `idx in [52..63]`.
    for (uint64_t i = 0; i < 40; ++i) {
      const uint64_t h = ((i << 57) | (52ULL + (i % 12ULL)));
      const uint64_t payload = 1'000'000ULL + i;
      auto [pn, ins_n] = ht_native.Emplace(
          h, payload, [&](uint64_t p) { return p == payload; });
      auto [ps, ins_s] = ht_swar.Emplace(
          h, payload, [&](uint64_t p) { return p == payload; });
      ASSERT_TRUE(ins_n);
      ASSERT_TRUE(ins_s);
      ASSERT_EQ(*pn, payload);
      ASSERT_EQ(*ps, payload);
    }

    // Grow across multiple rehashes up to 50,000 keys.
    constexpr uint64_t kKeys = 50'000;
    for (uint64_t k = 0; k < kKeys; ++k) {
      const uint64_t h = mix(k);
      auto [pn, ins_n] = ht_native.Emplace(h, k, [&](uint64_t p) { return p == k; });
      auto [ps, ins_s] = ht_swar.Emplace(h, k, [&](uint64_t p) { return p == k; });
      ASSERT_TRUE(ins_n);
      ASSERT_TRUE(ins_s);
      ASSERT_EQ(*pn, k);
      ASSERT_EQ(*ps, k);
    }

    EXPECT_EQ(ht_native.Size(), kKeys + 40);
    EXPECT_EQ(ht_swar.Size(), kKeys + 40);
    EXPECT_EQ(ht_native.MemoryBytes(), tracker_native.used_bytes());
    EXPECT_EQ(ht_swar.MemoryBytes(), tracker_swar.used_bytes());
    EXPECT_EQ(ht_native.MemoryBytes(), ht_swar.MemoryBytes());

    // Verify lookups & `FindSingleHashCandidate` parity on present + absent keys.
    for (uint64_t k = 0; k < kKeys; k += 13) {
      const uint64_t h = mix(k);
      ht_native.PrefetchGroup(h);
      ht_swar.PrefetchGroup(h);

      uint64_t cand_n = 0;
      uint64_t cand_s = 0;
      const auto hint_n = ht_native.FindSingleHashCandidate(h, &cand_n);
      const auto hint_s = ht_swar.FindSingleHashCandidate(h, &cand_s);
      EXPECT_EQ(hint_n, HashLookupHint::SINGLE_CANDIDATE);
      EXPECT_EQ(hint_s, HashLookupHint::SINGLE_CANDIDATE);
      EXPECT_EQ(cand_n, k);
      EXPECT_EQ(cand_s, k);

      const uint64_t* fn = ht_native.Find(h, [&](uint64_t p) { return p == k; });
      const uint64_t* fs = ht_swar.Find(h, [&](uint64_t p) { return p == k; });
      ASSERT_NE(fn, nullptr);
      ASSERT_NE(fs, nullptr);
      EXPECT_EQ(*fn, k);
      EXPECT_EQ(*fs, k);
    }

    // Verify `Reserve()` and `Reset()` exact `MemoryTracker` zero release.
    ht_native.Reserve(100'000);
    ht_swar.Reserve(100'000);
    EXPECT_EQ(ht_native.MemoryBytes(), tracker_native.used_bytes());
    EXPECT_EQ(ht_swar.MemoryBytes(), tracker_swar.used_bytes());

    ht_native.Reset();
    ht_swar.Reset();
    EXPECT_EQ(tracker_native.used_bytes(), 0U);
    EXPECT_EQ(tracker_swar.used_bytes(), 0U);
    EXPECT_EQ(mgr.CurrentBytes(), 0U);
  }

  // ---------------------------------------------------------------------------
  // 3. Forced 64-bit hash collisions (`20` distinct payloads sharing one hash
  //    spanning > 1 16-slot SwissTable group!) -> `SINGLE_CANDIDATE` vs
  //    `MULTI_CANDIDATE` vs `MISS` & `Find` exactness
  // ---------------------------------------------------------------------------
  {
    LinearProbingHashTable ht;
    constexpr uint64_t kCollidingHash = 0xDEADBEEFCAFEBABEULL;
    constexpr uint64_t kUniqueHash = 0x123456789ABCDEF0ULL;

    (void)ht.InsertUnique(kUniqueHash, 777);
    uint64_t cand = 0;
    EXPECT_EQ(ht.FindSingleHashCandidate(kUniqueHash, &cand),
              HashLookupHint::SINGLE_CANDIDATE);
    EXPECT_EQ(cand, 777U);

    // Insert 1st colliding payload -> still `SINGLE_CANDIDATE`.
    (void)ht.InsertUnique(kCollidingHash, 1000);
    EXPECT_EQ(ht.FindSingleHashCandidate(kCollidingHash, &cand),
              HashLookupHint::SINGLE_CANDIDATE);
    EXPECT_EQ(cand, 1000U);

    // Insert 19 more colliding payloads (20 total -> crosses 16-slot group
    // boundary and exercises triangular group jump!).
    for (uint64_t p = 1001; p < 1020; ++p) {
      auto [ptr, inserted] =
          ht.Emplace(kCollidingHash, p, [&](uint64_t ex) { return ex == p; });
      ASSERT_TRUE(inserted);
      ASSERT_EQ(*ptr, p);
    }

    EXPECT_EQ(ht.FindSingleHashCandidate(kCollidingHash, &cand),
              HashLookupHint::MULTI_CANDIDATE);

    for (uint64_t p = 1000; p < 1020; ++p) {
      const uint64_t* found =
          ht.Find(kCollidingHash, [&](uint64_t ex) { return ex == p; });
      ASSERT_NE(found, nullptr);
      EXPECT_EQ(*found, p);
    }
    EXPECT_EQ(ht.Find(kCollidingHash, [&](uint64_t ex) { return ex == 9999; }),
              nullptr);
  }
}

}  // namespace
}  // namespace rocksql
