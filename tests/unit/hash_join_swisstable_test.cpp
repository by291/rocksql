// =============================================================================
// tests/unit/hash_join_swisstable_test.cpp — SwissTable HashJoin Unit Tests
// =============================================================================
//
// Verifies SwissTable & vectorized HashJoin components in isolation:
//   - Task 1: 16-byte tail-mirrored SwissTable SIMD (`SwissGroupNative`: ARM64
//     NEON / x86_64 SSE2) vs borrow-free portable 8B SWAR (`SwissGroupPortable`)
//     lane-mask parity (including adjacent `(b, b^1)` salts), wrap-around tail
//     mirroring, triangular probing, forced 64-bit hash collisions in
//     `FindSingleHashCandidate`, and exact `OperatorMemoryPool` byte accounting.
//   - Task 2+: Bit-exact `RowLayout::HashVectorTupleBatch`, column-major
//     `TupleDataCollection::GatherColumns`, and vectorized `HashJoin` probe /
//     prefetch / zero-copy projection / zero-pinning invariants.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "common/cooperative_scheduler.hpp"
#include "common/memory_pool.hpp"
#include "common/spill_engine.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/hash_table.hpp"
#include "common/vector/tuple_data_collection.hpp"
#include "execution/operators/join_operators.hpp"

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

TEST(HashJoinSwissTableTest,
     SwissTableSimdVsSwarParityWraparoundCollisionsAndMemory) {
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
  //    mirroring, `Reserve()`, multi-step `Rehash()`, and exact
  //    `OperatorMemoryPool` byte accounting
  // ---------------------------------------------------------------------------
  {
    RootMemoryPool mgr(0);
    OperatorMemoryPool tracker_native(&mgr, 64ULL * 1024ULL * 1024ULL,
                                      /*is_spillable=*/true);
    OperatorMemoryPool tracker_swar(&mgr, 64ULL * 1024ULL * 1024ULL,
                                    /*is_spillable=*/true);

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

    // First insert 40 keys clustered near the wrap boundary `idx in [52..63]`
    // (staying at `cap == 64`, load 40/64 <= 0.70) and verify wrap-around
    // lookup BEFORE any rehash occurs.
    EXPECT_EQ(ht_native.NextGrowthBytes(),
              (64U + 16U) + 64U * sizeof(uint64_t) * 2U);
    for (uint64_t i = 0; i < 40; ++i) {
      const uint64_t h = ((i << 57) | (52ULL + (i % 12ULL)));
      const uint64_t payload = 1'000'000ULL + i;
      auto [pn, ins_n] = ht_native.Emplace(
          h, payload, [&](uint64_t p) { return p == payload; });
      auto [ps, ins_s] =
          ht_swar.Emplace(h, payload, [&](uint64_t p) { return p == payload; });
      ASSERT_TRUE(ins_n);
      ASSERT_TRUE(ins_s);
      ASSERT_EQ(*pn, payload);
      ASSERT_EQ(*ps, payload);
    }
    EXPECT_EQ(ht_native.Capacity(), 64U);
    EXPECT_EQ(ht_swar.Capacity(), 64U);
    // At 40/64 entries, next insert (41/64 <= 0.70) does NOT grow the table.
    EXPECT_EQ(ht_native.NextGrowthBytes(), 0U);

    // Probe all 40 wrap-around keys at `cap == 64` (exercising tail-mirror
    // loads across `[52..63]` + `[64..79]`) plus an absent wrap-around key.
    for (uint64_t i = 0; i < 40; ++i) {
      const uint64_t h = ((i << 57) | (52ULL + (i % 12ULL)));
      const uint64_t payload = 1'000'000ULL + i;
      uint64_t cn = 0;
      uint64_t cs = 0;
      EXPECT_EQ(ht_native.FindSingleHashCandidate(h, &cn),
                HashLookupHint::SINGLE_CANDIDATE);
      EXPECT_EQ(ht_swar.FindSingleHashCandidate(h, &cs),
                HashLookupHint::SINGLE_CANDIDATE);
      EXPECT_EQ(cn, payload);
      EXPECT_EQ(cs, payload);
    }
    {
      const uint64_t absent_wrap_h = ((63ULL << 57) | 60ULL);
      uint64_t dummy_cand = 0;
      EXPECT_EQ(ht_native.FindSingleHashCandidate(absent_wrap_h, &dummy_cand),
                HashLookupHint::MISS);
      EXPECT_EQ(ht_swar.FindSingleHashCandidate(absent_wrap_h, &dummy_cand),
                HashLookupHint::MISS);
    }

    // Grow across multiple rehashes up to 50,000 keys (verifying exact
    // `NextGrowthBytes()` right at the 44/64 -> 128 rehash boundary).
    constexpr uint64_t kKeys = 50'000;
    for (uint64_t k = 0; k < kKeys; ++k) {
      if (ht_native.Size() == 44U && ht_native.Capacity() == 64U) {
        // `NextGrowthBytes()` reports the full transient allocation required
        // for the new `cap=128` table while the old `cap=64` table is still
        // resident during `Rehash()`.
        const uint64_t cap128 = (128U + 16U) + 128U * sizeof(uint64_t) * 2U;
        EXPECT_EQ(ht_native.NextGrowthBytes(), cap128);
      }
      const uint64_t h = mix(k);
      auto [pn, ins_n] =
          ht_native.Emplace(h, k, [&](uint64_t p) { return p == k; });
      auto [ps, ins_s] =
          ht_swar.Emplace(h, k, [&](uint64_t p) { return p == k; });
      ASSERT_TRUE(ins_n);
      ASSERT_TRUE(ins_s);
      ASSERT_EQ(*pn, k);
      ASSERT_EQ(*ps, k);
    }

    EXPECT_EQ(ht_native.Size(), kKeys + 40);
    EXPECT_EQ(ht_swar.Size(), kKeys + 40);
    EXPECT_EQ(ht_native.MemoryBytes(), tracker_native.UsedBytes());
    EXPECT_EQ(ht_swar.MemoryBytes(), tracker_swar.UsedBytes());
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

      const uint64_t* fn =
          ht_native.Find(h, [&](uint64_t p) { return p == k; });
      const uint64_t* fs = ht_swar.Find(h, [&](uint64_t p) { return p == k; });
      ASSERT_NE(fn, nullptr);
      ASSERT_NE(fs, nullptr);
      EXPECT_EQ(*fn, k);
      EXPECT_EQ(*fs, k);

      // Absent key check (`k + 100'000` was never inserted).
      const uint64_t miss_h = mix(k + 100'000ULL);
      EXPECT_EQ(ht_native.FindSingleHashCandidate(miss_h, &cand_n),
                HashLookupHint::MISS);
      EXPECT_EQ(ht_swar.FindSingleHashCandidate(miss_h, &cand_s),
                HashLookupHint::MISS);
      EXPECT_EQ(ht_native.Find(miss_h, [&](uint64_t) { return true; }),
                nullptr);
      EXPECT_EQ(ht_swar.Find(miss_h, [&](uint64_t) { return true; }), nullptr);
    }

    // Verify move construction, move assignment, and `SetTracker()` exact
    // `OperatorMemoryPool` byte accounting.
    {
      BasicLinearProbingHashTable<SwissGroupNative> moved_ctor(
          std::move(ht_native));
      EXPECT_EQ(moved_ctor.Size(), kKeys + 40);
      EXPECT_EQ(moved_ctor.MemoryBytes(), tracker_native.UsedBytes());

      OperatorMemoryPool tracker_moved(&mgr, 64ULL * 1024ULL * 1024ULL,
                                       /*is_spillable=*/true);
      BasicLinearProbingHashTable<SwissGroupNative> moved_assign(
          &tracker_moved);
      moved_assign = std::move(moved_ctor);
      EXPECT_EQ(moved_assign.Size(), kKeys + 40);
      EXPECT_EQ(moved_assign.MemoryBytes(), tracker_native.UsedBytes());

      moved_assign.SetTracker(&tracker_moved);
      EXPECT_EQ(tracker_native.UsedBytes(), 0U);
      EXPECT_EQ(moved_assign.MemoryBytes(), tracker_moved.UsedBytes());

      ht_native = std::move(moved_assign);
      ht_native.SetTracker(&tracker_native);
      EXPECT_EQ(tracker_moved.UsedBytes(), 0U);
      EXPECT_EQ(ht_native.MemoryBytes(), tracker_native.UsedBytes());
    }

    // Verify `Reserve()` and `Reset()` exact `OperatorMemoryPool` zero release.
    ht_native.Reserve(100'000);
    ht_swar.Reserve(100'000);
    EXPECT_EQ(ht_native.MemoryBytes(), tracker_native.UsedBytes());
    EXPECT_EQ(ht_swar.MemoryBytes(), tracker_swar.UsedBytes());

    ht_native.Reset();
    ht_swar.Reset();
    EXPECT_EQ(tracker_native.UsedBytes(), 0U);
    EXPECT_EQ(tracker_swar.UsedBytes(), 0U);
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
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

// =============================================================================
// Task 2: Bit-Exact `RowLayout::HashVectorTupleBatch` & `GatherColumns`
// =============================================================================

TEST(HashJoinSwissTableTest,
     HashVectorTupleBatchBitExactAndGatherColumnsParity) {
  const LogicalType arr_type = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_type = LogicalType::Struct({
      {"a", LogicalType{TypeId::INT4}},
      {"b", LogicalType{TypeId::TEXT}},
  });

  // Cover all 16 TypeIds in one schema so every switch branch in both
  // `HashVectorTupleBatch` and `GatherColumns` is exercised.
  const std::vector<LogicalType> all_types = {
      LogicalType{TypeId::BOOLEAN},
      LogicalType{TypeId::INT4},
      LogicalType{TypeId::INT8},
      LogicalType{TypeId::FLOAT8},
      LogicalType::Numeric(18, 4),
      LogicalType{TypeId::DATE},
      LogicalType{TypeId::TIMESTAMP},
      LogicalType{TypeId::TIMESTAMPTZ},
      LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::UUID},
      LogicalType{TypeId::TEXT},
      LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},
      arr_type,
      struct_type,
      LogicalType{TypeId::SQL_NULL},
  };

  RowLayout layout(all_types);

  // Build an oversized 1500-row FLAT chunk exercising edge cases across every
  // type: negative INT4/DATE (zero-extension check), -0.0/+0.0/NaN/±Inf,
  // equivalent INTERVAL ('1 mon' vs '30 days'), JSONB ('1' vs '1.0'), TEXT
  // with embedded NUL + inline (<= 12B) + out-of-line (> 12B), ARRAY/STRUCT
  // with NULL elements, and periodic column NULLs.
  constexpr size_t kRows = 1500;
  DataChunk chunk;
  chunk.Initialize(all_types, kRows);

  for (size_t r = 0; r < kRows; ++r) {
    const bool make_null = (r % 17 == 0);

    // 0: BOOLEAN
    if (make_null) {
      chunk.data(0).SetNull(r);
    } else {
      chunk.data(0).SetBool(r, (r % 2) == 0);
    }

    // 1: INT4 (explicit negative values to catch accidental sign-extension)
    if (r % 19 == 0) {
      chunk.data(1).SetNull(r);
    } else {
      chunk.data(1).SetInt4(r, static_cast<int32_t>(r) - 750);
    }

    // 2: INT8
    if (make_null) {
      chunk.data(2).SetNull(r);
    } else {
      chunk.data(2).SetInt8(
          r, static_cast<int64_t>(r) * -1'000'000'007LL + 12345LL);
    }

    // 3: FLOAT8 (-0.0, +0.0, NaN, +Inf, -Inf, normal)
    if (r % 23 == 0) {
      chunk.data(3).SetNull(r);
    } else {
      double fv = static_cast<double>(r) * 0.125 - 50.0;
      if (r % 11 == 1)
        fv = -0.0;
      if (r % 11 == 2)
        fv = +0.0;
      if (r % 11 == 3)
        fv = std::numeric_limits<double>::quiet_NaN();
      if (r % 11 == 4)
        fv = std::numeric_limits<double>::infinity();
      if (r % 11 == 5)
        fv = -std::numeric_limits<double>::infinity();
      chunk.data(3).SetFloat8(r, fv);
    }

    // 4: NUMERIC(18, 4)
    if (make_null) {
      chunk.data(4).SetNull(r);
    } else {
      chunk.data(4).SetNumeric(r, static_cast<Int128>(r) * -10000 + 42);
    }

    // 5: DATE (negative pre-2000-01-01 days)
    if (r % 29 == 0) {
      chunk.data(5).SetNull(r);
    } else {
      chunk.data(5).SetDate(r, static_cast<int32_t>(r) - 1000);
    }

    // 6: TIMESTAMP & 7: TIMESTAMPTZ
    if (make_null) {
      chunk.data(6).SetNull(r);
      chunk.data(7).SetNull(r);
    } else {
      chunk.data(6).SetTimestamp(r, static_cast<int64_t>(r) * 86'400'000'000LL);
      chunk.data(7).SetTimestampTz(
          r, static_cast<int64_t>(r) * -1'000'000LL + 777LL);
    }

    // 8: INTERVAL ('1 mon' vs '30 days')
    if (r % 31 == 0) {
      chunk.data(8).SetNull(r);
    } else {
      PgInterval iv{};
      if (r % 2 == 0) {
        iv.months = 1;
        iv.days = 0;
        iv.usecs = static_cast<int64_t>(r);
      } else {
        iv.months = 0;
        iv.days = 30;
        iv.usecs = static_cast<int64_t>(r);
      }
      chunk.data(8).SetInterval(r, iv);
    }

    // 9: UUID
    if (make_null) {
      chunk.data(9).SetNull(r);
    } else {
      PgUuid u{};
      for (size_t b = 0; b < 16; ++b) {
        u.bytes[b] = static_cast<uint8_t>((r * 31 + b * 17) & 0xFFU);
      }
      chunk.data(9).SetUuid(r, u);
    }

    // 10: TEXT (inline <= 12B, out-of-line > 12B, and embedded NUL byte)
    if (r % 13 == 0) {
      chunk.data(10).SetNull(r);
    } else if (r % 3 == 0) {
      std::string s = "ab";
      s.push_back('\0');
      s += std::to_string(r % 100);
      chunk.data(10).SetText(r, s);
    } else if (r % 3 == 1) {
      chunk.data(10).SetText(r, "short_" + std::to_string(r % 10));
    } else {
      chunk.data(10).SetText(
          r, "long_out_of_line_payload_for_row_" + std::to_string(r));
    }

    // 11: BYTEA
    if (make_null) {
      chunk.data(11).SetNull(r);
    } else {
      std::string bytes(static_cast<size_t>((r % 24) + 1),
                        static_cast<char>((r * 13) & 0xFF));
      bytes[0] = '\0';
      chunk.data(11).SetBytea(r, bytes);
    }

    // 12: JSONB ('1' vs '1.0' equivalence)
    if (r % 37 == 0) {
      chunk.data(12).SetNull(r);
    } else {
      chunk.data(12).SetJsonb(
          r, (r % 2 == 0)
                 ? Value::ParseFromText(TypeId::JSONB, R"({"k":1,"v":"x"})")
                       .value()
                       .GetJsonb()
                 : Value::ParseFromText(TypeId::JSONB, R"({"v":"x","k":1.0})")
                       .value()
                       .GetJsonb());
    }

    // 13: ARRAY<INT4>
    if (r % 41 == 0) {
      chunk.data(13).SetNull(r);
    } else {
      std::vector<Value> elems = {
          Value::MakeInt4(static_cast<int32_t>(r)),
          (r % 3 == 0) ? Value::Null(LogicalType{TypeId::INT4})
                       : Value::MakeInt4(-static_cast<int32_t>(r)),
      };
      chunk.data(13).SetArray(r, elems);
    }

    // 14: STRUCT(a INT4, b TEXT)
    if (r % 43 == 0) {
      chunk.data(14).SetNull(r);
    } else {
      std::vector<Value> fields = {
          Value::MakeInt4(static_cast<int32_t>(r) - 500),
          (r % 5 == 0) ? Value::Null(LogicalType{TypeId::TEXT})
                       : Value::MakeText("sf_" + std::to_string(r)),
      };
      chunk.data(14).SetStruct(r, fields);
    }

    // 15: SQL_NULL
    chunk.data(15).SetNull(r);
  }
  chunk.SetCardinality(kRows);

  // ---------------------------------------------------------------------------
  // 1. `HashVectorTupleBatch` bit-exact parity across all 16 types, multiple
  //    seeds, `count == 0`, `FLAT`, `CONSTANT` (valid + NULL), and `DICTIONARY`
  // ---------------------------------------------------------------------------
  std::string jsonb_scratch;
  UnifiedVectorFormat fmt_scratch;
  std::vector<uint64_t> batch_hashes(kRows, 0);

  // `count == 0` no-op safety check.
  layout.HashVectorTupleBatch(chunk.columns(), 0, 0, batch_hashes.data(),
                              &jsonb_scratch, &fmt_scratch);

  for (uint64_t seed : {uint64_t{0}, uint64_t{0x9E3779B97F4A7C15ULL}}) {
    layout.HashVectorTupleBatch(chunk.columns(), kRows, seed,
                                batch_hashes.data(), &jsonb_scratch,
                                &fmt_scratch);
    for (size_t r = 0; r < kRows; ++r) {
      const uint64_t scalar =
          layout.HashVectorTuple(chunk.columns(), r, seed, &jsonb_scratch);
      ASSERT_EQ(batch_hashes[r], scalar)
          << "FLAT mismatch at row=" << r << " seed=" << seed;
    }
  }

  // Test `DICTIONARY` (sliced) and `CONSTANT` (both valid and NULL) key inputs.
  {
    constexpr size_t kSliceCount = 257;
    SelectionVector sel;
    sel.indices.resize(kSliceCount);
    for (size_t i = 0; i < kSliceCount; ++i) {
      sel.indices[i] = static_cast<uint32_t>((i * 7 + 3) % kRows);
    }

    std::vector<Vector> mixed_vecs;
    mixed_vecs.reserve(all_types.size());
    for (size_t c = 0; c < all_types.size(); ++c) {
      Vector v(all_types[c], 1);
      if (c == 1) {
        // CONSTANT non-null negative INT4
        v.SetConstant(Value::MakeInt4(-42));
      } else if (c == 10) {
        // CONSTANT NULL TEXT
        v.SetConstant(Value::Null(LogicalType{TypeId::TEXT}));
      } else {
        // DICTIONARY-sliced column (including ARRAY & STRUCT!)
        v.ReferenceAndSlice(chunk.data(c), sel, kSliceCount);
      }
      mixed_vecs.push_back(std::move(v));
    }

    std::vector<uint64_t> mixed_hashes(kSliceCount, 0);
    layout.HashVectorTupleBatch(mixed_vecs, kSliceCount, 0xCAFEBABEULL,
                                mixed_hashes.data(), &jsonb_scratch,
                                &fmt_scratch);

    for (size_t r = 0; r < kSliceCount; ++r) {
      const uint64_t scalar =
          layout.HashVectorTuple(mixed_vecs, r, 0xCAFEBABEULL, &jsonb_scratch);
      ASSERT_EQ(mixed_hashes[r], scalar)
          << "CONSTANT/DICTIONARY mismatch at row=" << r;
    }
  }

  // Verify canonical cross-value hash equivalence: -0.0 == +0.0, '1 mon' ==
  // '30 days', JSONB '1' == '1.0'.
  {
    RowLayout eq_layout({LogicalType{TypeId::FLOAT8},
                         LogicalType{TypeId::INTERVAL},
                         LogicalType{TypeId::JSONB}});
    DataChunk eq_chunk;
    eq_chunk.Initialize(eq_layout.types(), 2);

    eq_chunk.data(0).SetFloat8(0, -0.0);
    eq_chunk.data(0).SetFloat8(1, +0.0);

    PgInterval iv_a{};
    iv_a.months = 1;
    PgInterval iv_b{};
    iv_b.days = 30;
    eq_chunk.data(1).SetInterval(0, iv_a);
    eq_chunk.data(1).SetInterval(1, iv_b);

    eq_chunk.data(2).SetJsonb(
        0, Value::ParseFromText(TypeId::JSONB, "1").value().GetJsonb());
    eq_chunk.data(2).SetJsonb(
        1, Value::ParseFromText(TypeId::JSONB, "1.0").value().GetJsonb());
    eq_chunk.SetCardinality(2);

    uint64_t h[2] = {0, 0};
    eq_layout.HashVectorTupleBatch(eq_chunk.columns(), 2, 0, h, &jsonb_scratch,
                                   &fmt_scratch);
    EXPECT_EQ(h[0], h[1]);
  }

  // ---------------------------------------------------------------------------
  // 2. `TupleDataCollection::GatherColumns` exact parity vs
  //    `WriteCompactRowToChunkAt`, `kNullRowId`, non-zero `dst_row_offset`
  //    overwriting prior NULLs (`SetValid`), `col_count == 0`, and oversized
  //    1500-row gather with `ptr_scratch == nullptr`
  // ---------------------------------------------------------------------------
  TupleDataCollection tdc(all_types);
  tdc.AppendChunk(chunk);
  ASSERT_EQ(tdc.RowCount(), kRows);

  // Oversized 1500-row out-of-order gather with `kNullRowId` mixed in and
  // `ptr_scratch == nullptr` (verifies heap fallback for n > 1024).
  std::vector<uint64_t> gather_ids(kRows);
  for (size_t i = 0; i < kRows; ++i) {
    if (i % 15 == 0) {
      gather_ids[i] = TupleDataCollection::kNullRowId;
    } else {
      gather_ids[i] = static_cast<uint64_t>((i * 97 + 11) % kRows);
    }
  }

  DataChunk actual;
  actual.Initialize(all_types, kRows);
  DataChunk expected;
  expected.Initialize(all_types, kRows);

  // No-op checks: `row_ids.empty()` and `col_count == 0`.
  tdc.GatherColumns({}, 0, all_types.size(), &actual, 0, 0, nullptr);
  tdc.GatherColumns(gather_ids, 0, 0, &actual, 0, 0, nullptr);

  // Actual column-major gather (`ptr_scratch == nullptr`).
  tdc.GatherColumns(gather_ids, 0, all_types.size(), &actual, 0, 0, nullptr);
  actual.SetCardinality(kRows);

  // Reference row-major materialization.
  for (size_t i = 0; i < kRows; ++i) {
    if (gather_ids[i] == TupleDataCollection::kNullRowId) {
      for (size_t c = 0; c < all_types.size(); ++c) {
        expected.data(c).SetNull(i);
      }
    } else {
      layout.WriteCompactRowToChunkAt(tdc.RowPtr(gather_ids[i]), 0,
                                      all_types.size(), &expected, i, 0);
    }
  }
  expected.SetCardinality(kRows);

  for (size_t r = 0; r < kRows; ++r) {
    for (size_t c = 0; c < all_types.size(); ++c) {
      const Value va = actual.data(c).GetValue(r);
      const Value ve = expected.data(c).GetValue(r);
      ASSERT_EQ(va.IsNull(), ve.IsNull())
          << "NULL mismatch at row=" << r << " col=" << c;
      if (!va.IsNull()) {
        if (all_types[c].id == TypeId::FLOAT8 && std::isnan(ve.GetFloat8())) {
          ASSERT_TRUE(std::isnan(va.GetFloat8()));
        } else {
          ASSERT_EQ(va, ve) << "Value mismatch at row=" << r << " col=" << c;
        }
      }
    }
  }

  // Non-zero `dst_row_offset` & `dst_col_offset` overwriting prior NULLs
  // (verifies `SetValid(dst_row_offset + i)` restores validity bits).
  {
    std::vector<LogicalType> wide_types = {LogicalType{TypeId::INT4}};
    wide_types.insert(wide_types.end(), all_types.begin(), all_types.end());

    DataChunk multi_part;
    multi_part.Initialize(wide_types, 64);

    // Pre-poison every row with NULL so any missing `SetValid` is caught!
    for (size_t r = 0; r < 64; ++r) {
      for (size_t c = 0; c < wide_types.size(); ++c) {
        multi_part.data(c).SetNull(r);
      }
    }

    std::vector<const uint8_t*> ptr_scratch;
    const std::vector<uint64_t> part1 = {TupleDataCollection::kNullRowId, 1, 2,
                                         TupleDataCollection::kNullRowId};
    const std::vector<uint64_t> part2 = {3, 4, 5, 6};

    tdc.GatherColumns(part1, 0, all_types.size(), &multi_part, 0, 1,
                      &ptr_scratch);
    tdc.GatherColumns(part2, 0, all_types.size(), &multi_part, 4, 1,
                      &ptr_scratch);
    multi_part.SetCardinality(8);

    for (size_t r = 0; r < 8; ++r) {
      const uint64_t rid = (r < 4) ? part1[r] : part2[r - 4];
      for (size_t c = 0; c < all_types.size(); ++c) {
        const Value va = multi_part.data(c + 1).GetValue(r);
        if (rid == TupleDataCollection::kNullRowId) {
          ASSERT_TRUE(va.IsNull()) << "Expected NULL at r=" << r << " c=" << c;
        } else {
          const Value ve = chunk.data(c).GetValue(static_cast<size_t>(rid));
          ASSERT_EQ(va.IsNull(), ve.IsNull())
              << "Offset NULL mismatch at r=" << r << " c=" << c;
          if (!va.IsNull()) {
            if (all_types[c].id == TypeId::FLOAT8 &&
                std::isnan(ve.GetFloat8())) {
              ASSERT_TRUE(std::isnan(va.GetFloat8()));
            } else {
              ASSERT_EQ(va, ve)
                  << "Offset value mismatch at r=" << r << " c=" << c;
            }
          }
        }
      }
    }
  }
}

// =============================================================================
// Task 3: Vectorized `HashJoin` Probe, Two-Stage Prefetch, Zero-Copy Projection
//         & Zero-Pinning Invariants (All 8 Join Types)
// =============================================================================

TEST(HashJoinSwissTableTest,
     VectorizedHashJoinAllTypesPrefetchZeroCopyAndZeroPinning) {
  auto make_col = [](uint32_t idx,
                     LogicalType t) -> std::unique_ptr<PhysicalExpr> {
    return std::make_unique<PhysicalColumnRefExpr>(idx, t);
  };

  // Helper to run an in-memory `HashJoinBuildSink` + `HashJoinProbeOp` and
  // verify both zero `RootMemoryPool` leaks and zero upstream `input` pinning
  // after `output.Reset()`.
  auto run_join =
      [&](JoinType jtype, bool build_outer, bool probe_outer,
          bool output_build_first, bool mark_uncorr, bool mark_null_aware,
          std::vector<bool> null_safe_keys, const DataChunk& build_chunk,
          const DataChunk& probe_chunk, std::vector<LogicalType> probe_schema,
          std::unique_ptr<PhysicalExpr> residual,
          std::unique_ptr<PhysicalExpr> mark_test,
          std::vector<std::vector<Value>>* out_rows,
          Status* out_status = nullptr) {
        RootMemoryPool mgr(0);
        ExecContext ctx;
        ctx.services.memory_pool = &mgr;
        ctx.config.work_mem_bytes = 32ULL * 1024ULL * 1024ULL;

        auto state = std::make_shared<HashJoinState>(&ctx);
        state->join_type = jtype;
        state->build_outer = build_outer;
        state->probe_outer = probe_outer;
        state->output_build_first = output_build_first;
        state->has_residual_condition = (residual != nullptr);
        state->null_safe_keys = std::move(null_safe_keys);
        state->mark_uncorrelated_equi = mark_uncorr;
        state->mark_null_aware = mark_null_aware;
        state->mark_test_expr = std::move(mark_test);
        state->build_types = build_chunk.types();
        state->probe_types = std::move(probe_schema);

        if (jtype == JoinType::SEMI || jtype == JoinType::ANTI) {
          state->output_types = state->probe_types;
        } else if (jtype == JoinType::MARK) {
          state->output_types = state->probe_types;
          state->output_types.push_back(LogicalType{TypeId::BOOLEAN});
        } else if (jtype == JoinType::SINGLE) {
          state->output_types = state->probe_types;
          state->output_types.insert(state->output_types.end(),
                                     state->build_types.begin(),
                                     state->build_types.end());
        } else if (output_build_first) {
          state->output_types = state->build_types;
          state->output_types.insert(state->output_types.end(),
                                     state->probe_types.begin(),
                                     state->probe_types.end());
        } else {
          state->output_types = state->probe_types;
          state->output_types.insert(state->output_types.end(),
                                     state->build_types.begin(),
                                     state->build_types.end());
        }

        std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
        bkeys.push_back(make_col(0, state->build_types[0]));
        HashJoinBuildSink sink(state, std::move(bkeys), &ctx);
        if (build_chunk.size() > 0) {
          auto cres = sink.Consume(build_chunk);
          ASSERT_TRUE(cres.ok()) << cres.status().message();
        }
        ASSERT_TRUE(sink.Finalize().ok());

        std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
        pkeys.push_back(make_col(0, state->probe_types[0]));
        HashJoinProbeOp probe_op(state, std::move(pkeys), std::move(residual),
                                 &ctx);

        DataChunk out;
        out.Initialize(state->output_types, kStandardVectorSize);
        out_rows->clear();

        auto collect = [&]() {
          for (size_t r = 0; r < out.size(); ++r) {
            std::vector<Value> row;
            row.reserve(out.column_count());
            for (size_t c = 0; c < out.column_count(); ++c) {
              row.push_back(out.data(c).GetValue(r));
            }
            out_rows->push_back(std::move(row));
          }
        };

        // Execute probe (handling multi-round `HAVE_MORE_OUTPUT` fan-out).
        while (true) {
          auto pres = probe_op.Execute(probe_chunk, &out);
          if (!pres.ok()) {
            if (out_status != nullptr) {
              *out_status = pres.status();
            } else {
              FAIL() << "Unexpected probe error: " << pres.status().message();
            }
            out.Reset();
            probe_op.Close();
            // Verify zero upstream buffer pinning even on error exit (C1).
            for (size_t c = 0; c < probe_chunk.column_count(); ++c) {
              EXPECT_FALSE(probe_chunk.data(c).HasSharedBuffer())
                  << "Upstream probe column " << c << " pinned after error";
            }
            EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
            return;
          }

          collect();
          const OperatorResult op_res = pres.value();
          out.Reset();

          if (op_res != OperatorResult::HAVE_MORE_OUTPUT) {
            break;
          }
        }

        // Strict zero-pinning invariant (C1): once `Execute` finishes an input
        // chunk and downstream resets `out`, NO persistent probe operator state
        // (`active_key_vecs_`, `cand_chunk`, `mark_test_vec`) may retain a shared
        // reference to `probe_chunk`'s buffers.
        for (size_t c = 0; c < probe_chunk.column_count(); ++c) {
          EXPECT_FALSE(probe_chunk.data(c).HasSharedBuffer())
              << "Upstream probe column " << c << " still pinned after Execute";
        }

        // Drain unmatched build rows (for LEFT/FULL joins).
        while (true) {
          auto dres = probe_op.Drain(&out);
          ASSERT_TRUE(dres.ok()) << dres.status().message();
          collect();
          out.Reset();
          if (dres.value() == OperatorResult::FINISHED) {
            break;
          }
        }

        probe_op.Close();
        if (out_status != nullptr) {
          *out_status = Status::Ok();
        }
        EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
      };

  // ---------------------------------------------------------------------------
  // 1. `INNER` / `LEFT` / `RIGHT` / `FULL` across both `output_build_first`
  //    orientations, residual filter (`b_val < p_val`), `SQL_NULL` probe column
  //    preservation, and `HAVE_MORE_OUTPUT` multi-round fan-out (> 1024 rows)
  // ---------------------------------------------------------------------------
  {
    const std::vector<LogicalType> btypes = {LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4}};
    const std::vector<LogicalType> ptypes = {LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::TEXT}};
    // Build: key=1 (val=10, val=50), key=2 (val=20), key=NULL (val=99)
    DataChunk build;
    build.Initialize(btypes, 4);
    build.data(0).SetInt4(0, 1);
    build.data(1).SetInt4(0, 10);
    build.data(0).SetInt4(1, 1);
    build.data(1).SetInt4(1, 50);
    build.data(0).SetInt4(2, 2);
    build.data(1).SetInt4(2, 20);
    build.data(0).SetNull(3);
    build.data(1).SetInt4(3, 99);
    build.SetCardinality(4);

    // Probe: key=1 (val=30), key=3 (val=40), key=NULL (val=60)
    // Make col 2 a `SQL_NULL` vector while declared schema is `TEXT` to verify
    // `ProjectProbeColumns` never mutates `output->data(c).type()` to SQL_NULL.
    const std::vector<LogicalType> probe_sql_null_types = {
        LogicalType{TypeId::INT4}, LogicalType{TypeId::INT4},
        LogicalType{TypeId::SQL_NULL}};
    DataChunk probe;
    probe.Initialize(probe_sql_null_types, 3);
    probe.data(0).SetInt4(0, 1);
    probe.data(1).SetInt4(0, 30);
    probe.data(2).SetNull(0);
    probe.data(0).SetInt4(1, 3);
    probe.data(1).SetInt4(1, 40);
    probe.data(2).SetNull(1);
    probe.data(0).SetNull(2);
    probe.data(1).SetInt4(2, 60);
    probe.data(2).SetNull(2);
    probe.SetCardinality(3);

    // FULL outer with `output_build_first = true` and residual `b_val < p_val`
    // (col 1 < col 3 in `[b_key, b_val, p_key, p_val, p_txt]`).
    auto res_expr = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
        make_col(1, LogicalType{TypeId::INT4}),
        make_col(3, LogicalType{TypeId::INT4}));

    std::vector<std::vector<Value>> rows;
    run_join(JoinType::FULL, /*build_outer=*/true, /*probe_outer=*/true,
             /*output_build_first=*/true, /*mark_uncorr=*/false,
             /*mark_null_aware=*/false, /*null_safe_keys=*/{}, build, probe,
             ptypes, std::move(res_expr), nullptr, &rows);

    // Expect:
    //  - Matched: (1, 10, 1, 30, NULL::TEXT)
    //  - Unmatched probe: (NULL, NULL, 3, 40, NULL::TEXT),
    //                     (NULL, NULL, NULL, 60, NULL::TEXT)
    //  - Unmatched build (drained): (1, 50, NULL, NULL, NULL::TEXT),
    //                               (2, 20, NULL, NULL, NULL::TEXT),
    //                               (NULL, 99, NULL, NULL, NULL::TEXT)
    ASSERT_EQ(rows.size(), 6U);
    for (const auto& r : rows) {
      ASSERT_EQ(r.size(), 5U);
      EXPECT_TRUE(r[4].IsNull());
      EXPECT_EQ(r[4].Type().id, TypeId::TEXT);
    }

    // Also test `output_build_first = false` with `LEFT` (`probe_outer=true`,
    // `build_outer=false`) + `null_safe_keys = {true}` so NULL == NULL matches!
    DataChunk probe_typed;
    probe_typed.Initialize(ptypes, 3);
    probe_typed.data(0).SetInt4(0, 1);
    probe_typed.data(1).SetInt4(0, 30);
    probe_typed.data(2).SetText(0, "p0_wide_zero_copy_payload_string");
    probe_typed.data(0).SetInt4(1, 3);
    probe_typed.data(1).SetInt4(1, 40);
    probe_typed.data(2).SetText(1, "p1_wide_zero_copy_payload_string");
    probe_typed.data(0).SetNull(2);
    probe_typed.data(1).SetInt4(2, 60);
    probe_typed.data(2).SetText(2, "p2_null_safe_match");
    probe_typed.SetCardinality(3);

    run_join(JoinType::LEFT, /*build_outer=*/false, /*probe_outer=*/true,
             /*output_build_first=*/false, /*mark_uncorr=*/false,
             /*mark_null_aware=*/false, /*null_safe_keys=*/{true}, build,
             probe_typed, ptypes, nullptr, nullptr, &rows);
    // p0 matches 2 build rows (1,10) & (1,50); p1 unmatched (1 row);
    // p2 (NULL) matches build row (NULL, 99) via null_safe_keys! Total = 4.
    ASSERT_EQ(rows.size(), 4U);

    // High duplicate fan-out (`HAVE_MORE_OUTPUT`): 300 build rows x 5 probe
    // rows all with key=7 -> 1500 output rows spanning 2 rounds.
    const std::vector<LogicalType> fan_btypes = {LogicalType{TypeId::INT4}};
    DataChunk fan_build;
    fan_build.Initialize(fan_btypes, 300);
    for (size_t i = 0; i < 300; ++i) {
      fan_build.data(0).SetInt4(i, 7);
    }
    fan_build.SetCardinality(300);

    const std::vector<LogicalType> fan_ptypes = {LogicalType{TypeId::INT4},
                                                 LogicalType{TypeId::TEXT}};
    DataChunk fan_probe;
    fan_probe.Initialize(fan_ptypes, 5);
    for (size_t i = 0; i < 5; ++i) {
      fan_probe.data(0).SetInt4(i, 7);
      fan_probe.data(1).SetText(i, "fanout_probe_" + std::to_string(i));
    }
    fan_probe.SetCardinality(5);

    run_join(JoinType::INNER, false, false, true, false, false, {}, fan_build,
             fan_probe, fan_probe.types(), nullptr, nullptr, &rows);
    EXPECT_EQ(rows.size(), 1500U);
  }

  // ---------------------------------------------------------------------------
  // 2. `SEMI` & `ANTI` (fast path + residual filter)
  // ---------------------------------------------------------------------------
  {
    const std::vector<LogicalType> btypes = {LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4}};
    const std::vector<LogicalType> ptypes = {LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4}};
    DataChunk build;
    build.Initialize(btypes, 2);
    build.data(0).SetInt4(0, 1);
    build.data(1).SetInt4(0, 100);
    build.data(0).SetInt4(1, 2);
    build.data(1).SetInt4(1, 5);
    build.SetCardinality(2);

    DataChunk probe;
    probe.Initialize(ptypes, 3);
    probe.data(0).SetInt4(0, 1);
    probe.data(1).SetInt4(0, 50);
    probe.data(0).SetInt4(1, 2);
    probe.data(1).SetInt4(1, 50);
    probe.data(0).SetInt4(2, 3);
    probe.data(1).SetInt4(2, 50);
    probe.SetCardinality(3);

    // Residual on `probe || build`: `p_val < b_val` (col 1 < col 3).
    // Only key=1 (50 < 100) satisfies; key=2 (50 < 5) fails; key=3 misses.
    std::vector<std::vector<Value>> rows;
    auto semi_res = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
        make_col(1, LogicalType{TypeId::INT4}),
        make_col(3, LogicalType{TypeId::INT4}));
    run_join(JoinType::SEMI, false, false, false, false, false, {}, build,
             probe, ptypes, std::move(semi_res), nullptr, &rows);
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);

    auto anti_res = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
        make_col(1, LogicalType{TypeId::INT4}),
        make_col(3, LogicalType{TypeId::INT4}));
    run_join(JoinType::ANTI, false, false, false, false, false, {}, build,
             probe, ptypes, std::move(anti_res), nullptr, &rows);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0][0].GetInt4(), 2);
    EXPECT_EQ(rows[1][0].GetInt4(), 3);
  }

  // ---------------------------------------------------------------------------
  // 3. `MARK` 3VL (`mark_uncorrelated_equi` across non-NULL build, all-NULL
  //    build, empty build, NULL probe keys + correlated `MARK`)
  // ---------------------------------------------------------------------------
  {
    const std::vector<LogicalType> types = {LogicalType{TypeId::INT4}};
    DataChunk probe;
    probe.Initialize(types, 3);
    probe.data(0).SetInt4(0, 1);
    probe.data(0).SetInt4(1, 2);
    probe.data(0).SetNull(2);
    probe.SetCardinality(3);

    // Case A: Non-empty build `{1}` (NO NULLs in build):
    //   probe 1 -> TRUE, probe 2 -> FALSE, probe NULL -> NULL!
    DataChunk build_no_null;
    build_no_null.Initialize(types, 1);
    build_no_null.data(0).SetInt4(0, 1);
    build_no_null.SetCardinality(1);

    std::vector<std::vector<Value>> rows;
    run_join(JoinType::MARK, false, false, false, /*mark_uncorr=*/true, false,
             {}, build_no_null, probe, types, nullptr, nullptr, &rows);
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows[0][1], Value::MakeBool(true));
    EXPECT_EQ(rows[1][1], Value::MakeBool(false));
    EXPECT_TRUE(rows[2][1].IsNull());

    // Case B: Non-empty build `{NULL}` (all build rows NULL -> build_ht empty):
    //   probe 1 -> NULL, probe 2 -> NULL, probe NULL -> NULL!
    DataChunk build_only_null;
    build_only_null.Initialize(types, 1);
    build_only_null.data(0).SetNull(0);
    build_only_null.SetCardinality(1);

    run_join(JoinType::MARK, false, false, false, /*mark_uncorr=*/true, false,
             {}, build_only_null, probe, types, nullptr, nullptr, &rows);
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_TRUE(rows[0][1].IsNull());
    EXPECT_TRUE(rows[1][1].IsNull());
    EXPECT_TRUE(rows[2][1].IsNull());

    // Case C: Empty build `{}`:
    //   probe 1 -> FALSE, probe 2 -> FALSE, probe NULL -> FALSE!
    DataChunk build_empty;
    build_empty.Initialize(types, 0);
    build_empty.SetCardinality(0);

    run_join(JoinType::MARK, false, false, false, /*mark_uncorr=*/true, false,
             {}, build_empty, probe, types, nullptr, nullptr, &rows);
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows[0][1], Value::MakeBool(false));
    EXPECT_EQ(rows[1][1], Value::MakeBool(false));
    EXPECT_EQ(rows[2][1], Value::MakeBool(false));

    // Case D: Correlated `MARK` with `mark_null_aware = true` (`p.val = b.val`)
    const std::vector<LogicalType> corr_types = {LogicalType{TypeId::INT4},
                                                 LogicalType{TypeId::INT4}};
    DataChunk corr_build;
    corr_build.Initialize(corr_types, 3);
    corr_build.data(0).SetInt4(0, 1);
    corr_build.data(1).SetInt4(0, 10);
    corr_build.data(0).SetInt4(1, 2);
    corr_build.data(1).SetNull(1);
    corr_build.data(0).SetInt4(2, 3);
    corr_build.data(1).SetInt4(2, 99);
    corr_build.SetCardinality(3);

    DataChunk corr_probe;
    corr_probe.Initialize(corr_types, 3);
    corr_probe.data(0).SetInt4(0, 1);
    corr_probe.data(1).SetInt4(0, 10);
    corr_probe.data(0).SetInt4(1, 2);
    corr_probe.data(1).SetInt4(1, 20);
    corr_probe.data(0).SetInt4(2, 3);
    corr_probe.data(1).SetInt4(2, 30);
    corr_probe.SetCardinality(3);

    auto mark_test = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        make_col(1, LogicalType{TypeId::INT4}),
        make_col(3, LogicalType{TypeId::INT4}));
    run_join(JoinType::MARK, false, false, false, /*mark_uncorr=*/false,
             /*mark_null_aware=*/true, {}, corr_build, corr_probe,
             corr_probe.types(), nullptr, std::move(mark_test), &rows);
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows[0][2], Value::MakeBool(true));
    EXPECT_TRUE(rows[1][2].IsNull());
    EXPECT_EQ(rows[2][2], Value::MakeBool(false));
  }

  // ---------------------------------------------------------------------------
  // 4. `SINGLE` (match + NULL-padded miss + `21000` cardinality violation)
  // ---------------------------------------------------------------------------
  {
    const std::vector<LogicalType> types = {LogicalType{TypeId::INT4},
                                            LogicalType{TypeId::TEXT}};
    DataChunk build;
    build.Initialize(types, 2);
    build.data(0).SetInt4(0, 1);
    build.data(1).SetText(0, "single_val");
    build.data(0).SetInt4(1, 2);
    build.data(1).SetText(1, "other");
    build.SetCardinality(2);

    const std::vector<LogicalType> single_ptypes = {LogicalType{TypeId::INT4}};
    DataChunk probe;
    probe.Initialize(single_ptypes, 2);
    probe.data(0).SetInt4(0, 1);
    probe.data(0).SetInt4(1, 99);
    probe.SetCardinality(2);

    std::vector<std::vector<Value>> rows;
    run_join(JoinType::SINGLE, false, false, false, false, false, {}, build,
             probe, probe.types(), nullptr, nullptr, &rows);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rows[0][2].GetText(), "single_val");
    EXPECT_EQ(rows[1][0].GetInt4(), 99);
    EXPECT_TRUE(rows[1][1].IsNull());
    EXPECT_TRUE(rows[1][2].IsNull());

    // Duplicate build key -> `21000` cardinality violation.
    DataChunk dup_build;
    dup_build.Initialize(types, 2);
    dup_build.data(0).SetInt4(0, 1);
    dup_build.data(1).SetText(0, "a");
    dup_build.data(0).SetInt4(1, 1);
    dup_build.data(1).SetText(1, "b");
    dup_build.SetCardinality(2);

    Status err_st;
    run_join(JoinType::SINGLE, false, false, false, false, false, {}, dup_build,
             probe, probe.types(), nullptr, nullptr, &rows, &err_st);
    EXPECT_FALSE(err_st.ok());
    EXPECT_EQ(err_st.sql_state(), SqlState::CARDINALITY_VIOLATION);
  }

  // ---------------------------------------------------------------------------
  // 5. `DICTIONARY`-sliced probe chunk + `NUMERIC` scale coercion safety in
  //    `ProjectProbeColumns` & `ProjectProbeColumnsIdentity` (I1 hardening)
  // ---------------------------------------------------------------------------
  {
    const std::vector<LogicalType> btypes = {LogicalType{TypeId::INT4}};
    DataChunk build;
    build.Initialize(btypes, 2);
    build.data(0).SetInt4(0, 10);
    build.data(0).SetInt4(1, 20);
    build.SetCardinality(2);

    // Source probe chunk has `NUMERIC(10, 2)` (`12.34`), while declared output
    // probe schema expects `NUMERIC(18, 4)` (`12.3400`).
    const std::vector<LogicalType> src_ptypes = {LogicalType{TypeId::INT4},
                                                 LogicalType::Numeric(10, 2)};
    const std::vector<LogicalType> dst_ptypes = {LogicalType{TypeId::INT4},
                                                 LogicalType::Numeric(18, 4)};
    DataChunk base_probe;
    base_probe.Initialize(src_ptypes, 4);
    base_probe.data(0).SetInt4(0, 99);
    base_probe.data(1).SetNumeric(0, 111);  // 1.11
    base_probe.data(0).SetInt4(1, 10);
    base_probe.data(1).SetNumeric(1, 1234);  // 12.34
    base_probe.data(0).SetInt4(2, 20);
    base_probe.data(1).SetNull(2);
    base_probe.data(0).SetInt4(3, 30);
    base_probe.data(1).SetNumeric(3, 5678);  // 56.78
    base_probe.SetCardinality(4);

    // Slice to rows `[1, 2]` (`DICTIONARY` layout) and release `base_probe` so
    // `sliced_probe` is the sole buffer owner for strict zero-pinning checks.
    DataChunk sliced_probe;
    sliced_probe.Reference(base_probe);
    SelectionVector slice_sel;
    slice_sel.indices = {1, 2};
    sliced_probe.Slice(slice_sel, 2);
    base_probe.Clear();

    // Check `INNER` (`ProjectProbeColumns`) rescaling `12.34` -> `12.3400`
    // (mantissa `123400`, NOT raw `1234`)!
    std::vector<std::vector<Value>> rows;
    run_join(JoinType::INNER, false, false, true, false, false, {}, build,
             sliced_probe, dst_ptypes, nullptr, nullptr, &rows);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0][1].GetInt4(), 10);
    EXPECT_EQ(rows[0][2].Type().scale, 4);
    EXPECT_EQ(rows[0][2].GetNumeric(), static_cast<Int128>(123400));
    EXPECT_EQ(rows[1][1].GetInt4(), 20);
    EXPECT_TRUE(rows[1][2].IsNull());

    // Check `MARK` (`ProjectProbeColumnsIdentity`) rescaling on the same
    // `DICTIONARY`-sliced probe chunk.
    run_join(JoinType::MARK, false, false, false, /*mark_uncorr=*/true, false,
             {}, build, sliced_probe, dst_ptypes, nullptr, nullptr, &rows);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0][1].GetNumeric(), static_cast<Int128>(123400));
    EXPECT_EQ(rows[0][2], Value::MakeBool(true));
    EXPECT_TRUE(rows[1][1].IsNull());
    EXPECT_EQ(rows[1][2], Value::MakeBool(true));
  }
}

// Verifies build-side key deduplication for right-build `SEMI` and `ANTI` joins
// across serial `Consume()`, null-safe `IS NOT DISTINCT FROM`, residual-condition
// opt-out (`has_residual_condition`), parallel worker merge (`CombineWorkerSinks`
// & `CombineAndFinalizeParallel`), and spilled Grace-Hash `LOAD_NEXT_BUILD_SLICE`.
TEST(HashJoinSwissTableTest,
     SemiAntiBuildKeyDeduplicationSerialParallelAndSpill) {
  auto make_col = [](uint32_t idx,
                     LogicalType t) -> std::unique_ptr<PhysicalExpr> {
    return std::make_unique<PhysicalColumnRefExpr>(idx, t);
  };

  auto probe_all = [&](const std::shared_ptr<HashJoinState>& state,
                       const DataChunk& probe_chunk,
                       std::unique_ptr<PhysicalExpr> residual,
                       ExecContext* ctx) {
    std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
    pkeys.push_back(make_col(0, state->probe_types[0]));
    HashJoinProbeOp probe_op(state, std::move(pkeys), std::move(residual), ctx);

    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    std::vector<int32_t> out_keys;

    while (true) {
      auto pres = probe_op.Execute(probe_chunk, &out);
      EXPECT_TRUE(pres.ok()) << pres.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        out_keys.push_back(out.data(0).IsNull(r) ? -999
                                                 : out.data(0).GetInt4(r));
      }
      out.Reset();
      if (!pres.ok() || pres.value() != OperatorResult::HAVE_MORE_OUTPUT) {
        break;
      }
    }
    while (true) {
      auto dres = probe_op.Drain(&out);
      EXPECT_TRUE(dres.ok()) << dres.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        out_keys.push_back(out.data(0).IsNull(r) ? -999
                                                 : out.data(0).GetInt4(r));
      }
      out.Reset();
      if (!dres.ok() || dres.value() == OperatorResult::FINISHED) {
        break;
      }
    }
    probe_op.Close();
    std::sort(out_keys.begin(), out_keys.end());
    return out_keys;
  };

  const std::vector<LogicalType> row_types = {LogicalType{TypeId::INT4},
                                              LogicalType{TypeId::TEXT}};

  // Prepare probe chunk with keys `NULL, 1, 2, ..., 15`.
  DataChunk probe_chunk;
  probe_chunk.Initialize(row_types, 16);
  probe_chunk.data(0).SetNull(0);
  probe_chunk.data(1).SetText(0, "p_null");
  for (int32_t i = 1; i <= 15; ++i) {
    probe_chunk.data(0).SetInt4(static_cast<size_t>(i), i);
    probe_chunk.data(1).SetText(static_cast<size_t>(i), "p");
  }
  probe_chunk.SetCardinality(16);

  // Helper building `total` rows over keys `[1..distinct_keys]` (with NULL on
  // every `null_stride`th row when `null_stride > 0`).
  auto make_dup_build_chunk = [&](int32_t total, int32_t distinct_keys,
                                  int32_t null_stride, size_t payload_len) {
    DataChunk chunk;
    chunk.Initialize(row_types, static_cast<size_t>(total));
    const std::string pad(payload_len, 'X');
    for (int32_t r = 0; r < total; ++r) {
      const size_t ur = static_cast<size_t>(r);
      if (null_stride > 0 && (r % null_stride) == 0) {
        chunk.data(0).SetNull(ur);
      } else {
        chunk.data(0).SetInt4(ur, (r % distinct_keys) + 1);
      }
      chunk.data(1).SetText(ur, pad + "_" + std::to_string(r));
    }
    chunk.SetCardinality(static_cast<size_t>(total));
    return chunk;
  };

  // 1. Serial `SEMI` & `ANTI`: 2,000 build rows over 10 distinct keys + NULLs
  //    deduplicates to 10 resident build rows while preserving
  //    `total_build_rows == 2000`.
  for (JoinType jt : {JoinType::SEMI, JoinType::ANTI}) {
    RootMemoryPool mgr(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 32ULL * 1024ULL * 1024ULL;

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = jt;
    state->output_build_first = false;
    state->build_types = row_types;
    state->probe_types = row_types;
    state->output_types = row_types;
    state->null_safe_keys = {false};
    ASSERT_TRUE(state->CanDeduplicateBuildKeys());

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(make_col(0, row_types[0]));
    HashJoinBuildSink sink(state, std::move(bkeys), &ctx);
    DataChunk build = make_dup_build_chunk(2000, 10, /*null_stride=*/25, 16);
    ASSERT_TRUE(sink.Consume(build).ok());
    ASSERT_TRUE(sink.Finalize().ok());

    EXPECT_EQ(state->total_build_rows, 2000U);
    EXPECT_TRUE(state->build_has_null_key);
    EXPECT_EQ(state->build_tuples->RowCount(), 10U);
    EXPECT_EQ(state->key_buckets.size(), 10U);
    for (uint64_t nxt : state->next_in_chain) {
      EXPECT_EQ(nxt, HashJoinState::kNoNext);
    }

    auto out_keys = probe_all(state, probe_chunk, nullptr, &ctx);
    if (jt == JoinType::SEMI) {
      EXPECT_EQ(out_keys,
                (std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}));
    } else {
      EXPECT_EQ(out_keys, (std::vector<int32_t>{-999, 11, 12, 13, 14, 15}));
    }
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
  }

  // 2. Null-safe `IS NOT DISTINCT FROM` deduplicates repeat NULL build keys to
  //    a single NULL key entry (`10 + 1 = 11` resident rows) and matches NULL
  //    probes cleanly.
  {
    RootMemoryPool mgr(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 32ULL * 1024ULL * 1024ULL;

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = JoinType::SEMI;
    state->output_build_first = false;
    state->build_types = row_types;
    state->probe_types = row_types;
    state->output_types = row_types;
    state->null_safe_keys = {true};
    ASSERT_TRUE(state->CanDeduplicateBuildKeys());

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(make_col(0, row_types[0]));
    HashJoinBuildSink sink(state, std::move(bkeys), &ctx);
    DataChunk build = make_dup_build_chunk(1000, 10, /*null_stride=*/25, 16);
    ASSERT_TRUE(sink.Consume(build).ok());
    ASSERT_TRUE(sink.Finalize().ok());

    EXPECT_EQ(state->build_tuples->RowCount(), 11U);
    EXPECT_EQ(state->key_buckets.size(), 11U);
    auto out_keys = probe_all(state, probe_chunk, nullptr, &ctx);
    EXPECT_EQ(out_keys,
              (std::vector<int32_t>{-999, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}));
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
  }

  // 3. Residual condition guard (`has_residual_condition = true`): build keys
  //    MUST NOT be deduplicated because later build duplicates may satisfy the
  //    residual predicate even if earlier ones fail it. Also `output_build_first`
  //    disables deduplication.
  {
    RootMemoryPool mgr(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 32ULL * 1024ULL * 1024ULL;

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = JoinType::SEMI;
    state->output_build_first = true;
    EXPECT_FALSE(state->CanDeduplicateBuildKeys());

    state->output_build_first = false;
    state->has_residual_condition = true;
    EXPECT_FALSE(state->CanDeduplicateBuildKeys());
    state->build_types = row_types;
    state->probe_types = row_types;
    state->output_types = row_types;
    state->null_safe_keys = {false};

    // Only the last build row for key=1 (`payload == pad + "_10"`) matches!
    DataChunk build = make_dup_build_chunk(20, 10, /*null_stride=*/0, 4);
    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(make_col(0, row_types[0]));
    HashJoinBuildSink sink(state, std::move(bkeys), &ctx);
    ASSERT_TRUE(sink.Consume(build).ok());
    ASSERT_TRUE(sink.Finalize().ok());
    EXPECT_EQ(state->build_tuples->RowCount(), 20U);

    // Combined cand_chunk schema for `!output_build_first` `SEMI`:
    // `[probe(0,1), build(2,3)]`, so `col[3]` is build TEXT payload.
    auto residual = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        make_col(3, LogicalType{TypeId::TEXT}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("XXXX_10")));
    auto out_keys = probe_all(state, probe_chunk, std::move(residual), &ctx);
    EXPECT_EQ(out_keys, (std::vector<int32_t>{1}));
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
  }

  // 4. Parallel worker build (`CombineAndFinalizeParallel` & serial fallback
  //    `CombineWorkerSinks`): cross-worker duplicates deduplicate cleanly.
  {
    RootMemoryPool mgr(64ULL * 1024ULL * 1024ULL);
    CooperativeScheduler pool(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

    // 4a. Small distinct set across 4 workers -> G1 serial `CombineWorkerSinks`
    //     deduplicates down to exact 10 keys.
    {
      ExecContext ctx;
      ctx.services.memory_pool = &mgr;
      ctx.config.work_mem_bytes = 8ULL * 1024ULL * 1024ULL;
      ctx.services.scheduler = &pool;
      ctx.config.max_parallel_workers = 4;

      auto state = std::make_shared<HashJoinState>(&ctx);
      state->join_type = JoinType::ANTI;
      state->output_build_first = false;
      state->build_types = row_types;
      state->probe_types = row_types;
      state->output_types = row_types;
      state->null_safe_keys = {false};

      std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
      bkeys.push_back(make_col(0, row_types[0]));
      HashJoinBuildSink sink(state, std::move(bkeys), &ctx);

      std::vector<std::unique_ptr<PhysicalSink>> workers(4);
      DataChunk w_chunk = make_dup_build_chunk(500, 10, /*null_stride=*/0, 16);
      for (size_t w = 0; w < 4; ++w) {
        workers[w] = sink.CreateWorkerSink();
        ASSERT_TRUE(workers[w]->Consume(w_chunk).ok());
      }
      auto handled = sink.CombineAndFinalizeParallel(&workers, 4);
      ASSERT_TRUE(handled.ok());
      EXPECT_FALSE(handled.value());
      ASSERT_TRUE(sink.CombineWorkerSinks(&workers).ok());
      workers.clear();
      ASSERT_TRUE(sink.Finalize().ok());
      EXPECT_EQ(state->total_build_rows, 2000U);
      EXPECT_EQ(state->build_tuples->RowCount(), 10U);
      EXPECT_EQ(probe_all(state, probe_chunk, nullptr, &ctx),
                (std::vector<int32_t>{-999, 11, 12, 13, 14, 15}));
    }

    // 4b. Large parallel radix finalize (4 workers x 2000 resident keys across
    //     1500 shared keys + RF): Phase 2 deduplicates cross-worker duplicates
    //     down to exact 1500 rows across `in_mem_partitions` without spilling.
    {
      const auto spill_dir = std::filesystem::temp_directory_path() /
                             "rocksql_ut_hj_dedup_parallel";
      std::error_code ec;
      std::filesystem::remove_all(spill_dir, ec);
      std::filesystem::create_directories(spill_dir, ec);

      auto rf_reg = std::make_shared<RuntimeFilterRegistry>();
      ExecContext ctx;
      ctx.services.memory_pool = &mgr;
      ctx.config.work_mem_bytes = 8ULL * 1024ULL * 1024ULL;
      ctx.config.spill_dir = spill_dir.string();
      ctx.services.scheduler = &pool;
      ctx.config.max_parallel_workers = 4;
      ctx.config.enable_runtime_filter = true;
      ctx.state.runtime_filters = rf_reg;

      auto state = std::make_shared<HashJoinState>(&ctx);
      state->join_type = JoinType::SEMI;
      state->output_build_first = false;
      state->build_types = row_types;
      state->probe_types = row_types;
      state->output_types = row_types;
      state->null_safe_keys = {false};
      state->rf_builds.push_back(RuntimeFilterBuildSpec{/*filter_id=*/7,
                                                        /*build_key_idx=*/0});

      std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
      bkeys.push_back(make_col(0, row_types[0]));
      HashJoinBuildSink sink(state, std::move(bkeys), &ctx);

      std::vector<std::unique_ptr<PhysicalSink>> workers(4);
      DataChunk w_chunk =
          make_dup_build_chunk(3000, 1500, /*null_stride=*/0, 16);
      for (size_t w = 0; w < 4; ++w) {
        workers[w] = sink.CreateWorkerSink();
        ASSERT_TRUE(workers[w]->Consume(w_chunk).ok());
      }
      auto handled = sink.CombineAndFinalizeParallel(&workers, 4);
      ASSERT_TRUE(handled.ok()) << handled.status().message();
      EXPECT_TRUE(handled.value());
      EXPECT_TRUE(state->use_partitioned_build);
      EXPECT_FALSE(state->spilled);

      uint64_t total_resident = 0;
      for (const auto& part : state->in_mem_partitions) {
        ASSERT_NE(part, nullptr);
        total_resident += part->build_tuples->RowCount();
        for (uint64_t nxt : part->next_in_chain) {
          EXPECT_EQ(nxt, HashJoinState::kNoNext);
        }
      }
      EXPECT_EQ(total_resident, 1500U);
      EXPECT_EQ(state->total_build_rows, 12000U);

      auto rf = rf_reg->Find(7);
      ASSERT_NE(rf, nullptr);
      EXPECT_TRUE(rf->published);
      EXPECT_EQ(rf->total_build_rows, 12000U);

      EXPECT_EQ(probe_all(state, probe_chunk, nullptr, &ctx),
                (std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                                      14, 15}));
      workers.clear();
      std::filesystem::remove_all(spill_dir, ec);
    }
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
  }

  // 5. Spilled Grace-Hash `LOAD_NEXT_BUILD_SLICE`: force build spill on wide
  //    rows, then feed heavy duplicate batches while spilled and verify exact
  //    `SEMI` output and zero leaks.
  {
    const auto spill_dir =
        std::filesystem::temp_directory_path() / "rocksql_ut_hj_dedup_spill";
    std::error_code ec;
    std::filesystem::remove_all(spill_dir, ec);
    std::filesystem::create_directories(spill_dir, ec);

    SpillEngine spill_engine(spill_dir.string());
    RootMemoryPool mgr(64ULL * 1024ULL * 1024ULL);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.services.spill_engine = &spill_engine;
    ctx.config.spill_dir = spill_dir.string();
    ctx.config.work_mem_bytes = 64ULL * 1024ULL;

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = JoinType::SEMI;
    state->output_build_first = false;
    state->build_types = row_types;
    state->probe_types = row_types;
    state->output_types = row_types;
    state->null_safe_keys = {false};

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(make_col(0, row_types[0]));
    HashJoinBuildSink sink(state, std::move(bkeys), &ctx);

    // Chunk 1: 400 distinct wide rows (~110 KB > 64 KB `work_mem`) forces spill.
    DataChunk wide_distinct =
        make_dup_build_chunk(400, 400, /*null_stride=*/0, 260);
    // Offset keys by +100 by using [1..400]; keys 1..15 will match `probe_chunk`.
    ASSERT_TRUE(sink.Consume(wide_distinct).ok());
    ASSERT_TRUE(state->spilled);

    // Chunks 2..5: 4,000 duplicate rows over `[1..15]` consumed AFTER spill.
    DataChunk dup_after_spill =
        make_dup_build_chunk(1000, 15, /*null_stride=*/50, 260);
    for (int round = 0; round < 4; ++round) {
      ASSERT_TRUE(sink.Consume(dup_after_spill).ok());
    }
    ASSERT_TRUE(sink.Finalize().ok());
    EXPECT_TRUE(state->spilled);

    auto out_keys = probe_all(state, probe_chunk, nullptr, &ctx);
    EXPECT_EQ(out_keys, (std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                              12, 13, 14, 15}));
    state.reset();
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
    std::filesystem::remove_all(spill_dir, ec);
  }
}

TEST(HashJoinSwissTableTest,
     RightSemiAndRightAntiExecutionMatrixSerialParallelAndSpill) {
  auto make_col = [](uint32_t idx,
                     LogicalType t) -> std::unique_ptr<PhysicalExpr> {
    return std::make_unique<PhysicalColumnRefExpr>(idx, t);
  };

  auto run_right_semi_anti = [&](JoinType jt, bool is_null_safe,
                                 const DataChunk& build_chunk,
                                 const std::vector<DataChunk>& probe_chunks,
                                 std::unique_ptr<PhysicalExpr> residual,
                                 ExecContext* ctx) {
    auto state = std::make_shared<HashJoinState>(ctx);
    state->join_type = jt;
    state->output_build_first = true;
    state->has_residual_condition = (residual != nullptr);
    state->build_types = build_chunk.types();
    state->probe_types = probe_chunks.front().types();
    state->output_types = state->build_types;
    state->null_safe_keys = {is_null_safe};

    EXPECT_FALSE(state->CanDeduplicateBuildKeys());
    EXPECT_TRUE(state->NeedsBuildMatchedBitmap());
    EXPECT_EQ(state->PreservesUnmatchedBuild(), jt == JoinType::ANTI);

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(make_col(0, state->build_types[0]));
    HashJoinBuildSink sink(state, std::move(bkeys), ctx);
    if (build_chunk.size() > 0) {
      EXPECT_TRUE(sink.Consume(build_chunk).ok());
    }
    EXPECT_TRUE(sink.Finalize().ok());

    std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
    pkeys.push_back(make_col(0, state->probe_types[0]));
    HashJoinProbeOp probe_op(state, std::move(pkeys), std::move(residual), ctx);

    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    std::vector<std::pair<int32_t, int32_t>> rows;

    for (const DataChunk& pchunk : probe_chunks) {
      while (true) {
        auto pres = probe_op.Execute(pchunk, &out);
        EXPECT_TRUE(pres.ok()) << pres.status().message();
        // Flipped SEMI/ANTI (`RIGHT_SEMI`/`RIGHT_ANTI`) emits 0 rows
        // directly from in-memory Probe (`Drain()` emits outer rows).
        if (!state->spilled) {
          EXPECT_EQ(out.size(), 0U);
        } else {
          for (size_t r = 0; r < out.size(); ++r) {
            rows.emplace_back(
                out.data(0).IsNull(r) ? -999 : out.data(0).GetInt4(r),
                out.data(1).GetInt4(r));
          }
        }
        out.Reset();
        if (!pres.ok() || pres.value() != OperatorResult::HAVE_MORE_OUTPUT) {
          break;
        }
      }
    }

    while (true) {
      auto dres = probe_op.Drain(&out);
      EXPECT_TRUE(dres.ok()) << dres.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        rows.emplace_back(out.data(0).IsNull(r) ? -999 : out.data(0).GetInt4(r),
                          out.data(1).GetInt4(r));
      }
      out.Reset();
      if (!dres.ok() || dres.value() == OperatorResult::FINISHED) {
        break;
      }
    }
    probe_op.Close();
    std::sort(rows.begin(), rows.end());
    return rows;
  };

  const std::vector<LogicalType> row_types = {LogicalType{TypeId::INT4},
                                              LogicalType{TypeId::INT4}};

  // Build (outer): duplicate keys (10,1),(10,2),(20,3),(20,4),(NULL,5),(NULL,6),(30,7).
  DataChunk outer_chunk;
  outer_chunk.Initialize(row_types, 7);
  const std::vector<std::pair<int32_t, int32_t>> outer_data = {
      {10, 1}, {10, 2}, {20, 3}, {20, 4}, {-999, 5}, {-999, 6}, {30, 7}};
  for (size_t i = 0; i < outer_data.size(); ++i) {
    if (outer_data[i].first == -999) {
      outer_chunk.data(0).SetNull(i);
    } else {
      outer_chunk.data(0).SetInt4(i, outer_data[i].first);
    }
    outer_chunk.data(1).SetInt4(i, outer_data[i].second);
  }
  outer_chunk.SetCardinality(7);

  // Probe (inner): duplicates on 10, NULL, plus non-matching 99.
  DataChunk inner_chunk;
  inner_chunk.Initialize(row_types, 4);
  inner_chunk.data(0).SetInt4(0, 10);
  inner_chunk.data(1).SetInt4(0, 100);
  inner_chunk.data(0).SetInt4(1, 10);
  inner_chunk.data(1).SetInt4(1, 200);
  inner_chunk.data(0).SetNull(2);
  inner_chunk.data(1).SetInt4(2, 300);
  inner_chunk.data(0).SetInt4(3, 99);
  inner_chunk.data(1).SetInt4(3, 400);
  inner_chunk.SetCardinality(4);

  // Empty chunk preserving schema.
  DataChunk empty_chunk;
  empty_chunk.Initialize(row_types, 1);
  empty_chunk.SetCardinality(0);

  // 1. Standard equality `RIGHT_SEMI` and `RIGHT_ANTI`: preserves outer
  //    multiplicity, drops outer NULLs in `RIGHT_SEMI`, retains outer NULLs in
  //    `RIGHT_ANTI`.
  {
    RootMemoryPool mgr(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 32ULL * 1024ULL * 1024ULL;

    EXPECT_EQ(run_right_semi_anti(JoinType::SEMI, false, outer_chunk,
                                  {inner_chunk}, nullptr, &ctx),
              (std::vector<std::pair<int32_t, int32_t>>{{10, 1}, {10, 2}}));
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);

    EXPECT_EQ(run_right_semi_anti(JoinType::ANTI, false, outer_chunk,
                                  {inner_chunk}, nullptr, &ctx),
              (std::vector<std::pair<int32_t, int32_t>>{
                  {-999, 5}, {-999, 6}, {20, 3}, {20, 4}, {30, 7}}));
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);

    // Null-safe `IS NOT DISTINCT FROM`: NULLs match inner NULL!
    EXPECT_EQ(run_right_semi_anti(JoinType::SEMI, true, outer_chunk,
                                  {inner_chunk}, nullptr, &ctx),
              (std::vector<std::pair<int32_t, int32_t>>{
                  {-999, 5}, {-999, 6}, {10, 1}, {10, 2}}));
    EXPECT_EQ(
        run_right_semi_anti(JoinType::ANTI, true, outer_chunk, {inner_chunk},
                            nullptr, &ctx),
        (std::vector<std::pair<int32_t, int32_t>>{{20, 3}, {20, 4}, {30, 7}}));

    // Empty outer & empty inner edge cases.
    EXPECT_TRUE(run_right_semi_anti(JoinType::SEMI, false, empty_chunk,
                                    {inner_chunk}, nullptr, &ctx)
                    .empty());
    EXPECT_TRUE(run_right_semi_anti(JoinType::ANTI, false, empty_chunk,
                                    {inner_chunk}, nullptr, &ctx)
                    .empty());
    EXPECT_TRUE(run_right_semi_anti(JoinType::SEMI, false, outer_chunk,
                                    {empty_chunk}, nullptr, &ctx)
                    .empty());
    EXPECT_EQ(run_right_semi_anti(JoinType::ANTI, false, outer_chunk,
                                  {empty_chunk}, nullptr, &ctx),
              (std::vector<std::pair<int32_t, int32_t>>{{-999, 5},
                                                        {-999, 6},
                                                        {10, 1},
                                                        {10, 2},
                                                        {20, 3},
                                                        {20, 4},
                                                        {30, 7}}));
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
  }

  // 2. Residual condition on shared-key chain (`[build_cols(0,1), probe_cols(2,3)]`):
  //    Multiple outer rows share key `10`: `(10, 1), (10, 5), (10, 10)` vs
  //    inner `(10, 6)`. Must NOT short-circuit after matching `(10, 1)`!
  {
    RootMemoryPool mgr(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 32ULL * 1024ULL * 1024ULL;

    DataChunk chain_outer;
    chain_outer.Initialize(row_types, 3);
    chain_outer.data(0).SetInt4(0, 10);
    chain_outer.data(1).SetInt4(0, 1);
    chain_outer.data(0).SetInt4(1, 10);
    chain_outer.data(1).SetInt4(1, 5);
    chain_outer.data(0).SetInt4(2, 10);
    chain_outer.data(1).SetInt4(2, 10);
    chain_outer.SetCardinality(3);

    DataChunk chain_inner;
    chain_inner.Initialize(row_types, 1);
    chain_inner.data(0).SetInt4(0, 10);
    chain_inner.data(1).SetInt4(0, 6);
    chain_inner.SetCardinality(1);

    auto make_res = [&]() {
      return std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
          make_col(1, LogicalType{TypeId::INT4}),
          make_col(3, LogicalType{TypeId::INT4}));
    };

    EXPECT_EQ(run_right_semi_anti(JoinType::SEMI, false, chain_outer,
                                  {chain_inner}, make_res(), &ctx),
              (std::vector<std::pair<int32_t, int32_t>>{{10, 1}, {10, 5}}));
    EXPECT_EQ(run_right_semi_anti(JoinType::ANTI, false, chain_outer,
                                  {chain_inner}, make_res(), &ctx),
              (std::vector<std::pair<int32_t, int32_t>>{{10, 10}}));
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
  }

  // 3. Parallel 16-partition radix build (`>= 4096` outer rows) + concurrent
  //    parallel probe workers marking `build_matched` atomically, then Drain().
  {
    RootMemoryPool mgr(64ULL * 1024ULL * 1024ULL);
    CooperativeScheduler pool(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
    ExecContext ctx;
    ctx.services.memory_pool = &mgr;
    ctx.config.work_mem_bytes = 8ULL * 1024ULL * 1024ULL;
    ctx.services.scheduler = &pool;
    ctx.config.max_parallel_workers = 4;

    for (JoinType jt : {JoinType::SEMI, JoinType::ANTI}) {
      auto state = std::make_shared<HashJoinState>(&ctx);
      state->join_type = jt;
      state->output_build_first = true;
      state->build_types = row_types;
      state->probe_types = row_types;
      state->output_types = row_types;
      state->null_safe_keys = {false};

      std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
      bkeys.push_back(make_col(0, row_types[0]));
      HashJoinBuildSink sink(state, std::move(bkeys), &ctx);

      // 4 workers x 1250 = 5000 outer rows: keys `(r % 50) + 1`, with NULLs
      // every 100 rows. Duplicate multiplicity retained!
      std::vector<std::unique_ptr<PhysicalSink>> workers(4);
      for (size_t w = 0; w < 4; ++w) {
        workers[w] = sink.CreateWorkerSink();
        DataChunk bc;
        bc.Initialize(row_types, 1250);
        for (size_t r = 0; r < 1250; ++r) {
          const int32_t id = static_cast<int32_t>(w * 1250 + r);
          if ((id % 100) == 0) {
            bc.data(0).SetNull(r);
          } else {
            bc.data(0).SetInt4(r, (id % 50) + 1);
          }
          bc.data(1).SetInt4(r, id);
        }
        bc.SetCardinality(1250);
        ASSERT_TRUE(workers[w]->Consume(bc).ok());
      }

      auto handled = sink.CombineAndFinalizeParallel(&workers, 4);
      ASSERT_TRUE(handled.ok()) << handled.status().message();
      EXPECT_TRUE(handled.value());
      EXPECT_TRUE(state->use_partitioned_build);
      workers.clear();

      // Probe concurrently across 4 worker clones matching keys [1..25].
      std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
      pkeys.push_back(make_col(0, row_types[0]));
      HashJoinProbeOp coord_probe(state, std::move(pkeys), nullptr, &ctx);
      EXPECT_TRUE(coord_probe.NeedsParallelDrain());

      std::vector<std::unique_ptr<PhysicalOperator>> probe_workers;
      for (size_t w = 0; w < 4; ++w) {
        probe_workers.push_back(coord_probe.CloneForWorker());
      }

      Status par_st = pool.RunParallel(
          4, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
          [&](uint32_t wid) -> Status {
            DataChunk pc;
            pc.Initialize(row_types, 100);
            for (size_t r = 0; r < 100; ++r) {
              // Each worker probes keys [1..25] repeatedly + key 999.
              const int32_t k =
                  (r < 50) ? static_cast<int32_t>((r % 25) + 1) : 999;
              pc.data(0).SetInt4(r, k);
              pc.data(1).SetInt4(r, static_cast<int32_t>(wid * 100 + r));
            }
            pc.SetCardinality(100);
            DataChunk out;
            out.Initialize(row_types, kStandardVectorSize);
            auto res = probe_workers[wid]->Execute(pc, &out);
            if (!res.ok()) {
              return res.status();
            }
            EXPECT_EQ(out.size(), 0U);
            probe_workers[wid]->Close();
            return Status::Ok();
          });
      ASSERT_TRUE(par_st.ok()) << par_st.message();
      probe_workers.clear();

      uint64_t drained = 0;
      DataChunk out;
      out.Initialize(row_types, kStandardVectorSize);
      while (true) {
        auto dres = coord_probe.Drain(&out);
        ASSERT_TRUE(dres.ok()) << dres.status().message();
        drained += out.size();
        out.Reset();
        if (dres.value() == OperatorResult::FINISHED) {
          break;
        }
      }
      coord_probe.Close();

      // Out of 5000 rows: 50 NULLs (`id % 100 == 0` -> id%50 == 0, key not 1..50).
      // Remaining 4950 rows distribute uniformly across k=2..50 (100 rows each)
      // + 50 rows for k=1 -> keys in [1..25] = 24*100 + 50 = 2450 rows.
      const uint64_t expected_cnt =
          (jt == JoinType::SEMI) ? 2450ULL : (5000ULL - 2450ULL);
      EXPECT_EQ(drained, expected_cnt);
      state.reset();
      EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
    }
  }

  // 4. Spilled Grace-Hash `RIGHT_SEMI` and `RIGHT_ANTI` (`work_mem = 64KB`),
  //    including NULL outer keys + residual predicate + wide rows.
  {
    const auto spill_dir =
        std::filesystem::temp_directory_path() / "rocksql_ut_right_semi_spill";
    std::error_code ec;
    std::filesystem::remove_all(spill_dir, ec);
    std::filesystem::create_directories(spill_dir, ec);

    SpillEngine spill_engine(spill_dir.string());
    RootMemoryPool mgr(64ULL * 1024ULL * 1024ULL);
    const std::vector<LogicalType> wide_types = {LogicalType{TypeId::INT4},
                                                 LogicalType{TypeId::INT4},
                                                 LogicalType{TypeId::TEXT}};

    auto run_wide = [&](JoinType jt, uint64_t wm_bytes) {
      ExecContext ctx;
      ctx.services.memory_pool = &mgr;
      ctx.services.spill_engine = &spill_engine;
      ctx.config.spill_dir = spill_dir.string();
      ctx.config.work_mem_bytes = wm_bytes;

      auto state = std::make_shared<HashJoinState>(&ctx);
      state->join_type = jt;
      state->output_build_first = true;
      state->has_residual_condition = true;
      state->build_types = wide_types;
      state->probe_types = wide_types;
      state->output_types = wide_types;
      state->null_safe_keys = {false};

      DataChunk build;
      build.Initialize(wide_types, 600);
      const std::string pad(160, 'W');
      for (size_t r = 0; r < 600; ++r) {
        if ((r % 30) == 0) {
          build.data(0).SetNull(r);
        } else {
          build.data(0).SetInt4(r, static_cast<int32_t>(r % 40));
        }
        build.data(1).SetInt4(r, static_cast<int32_t>(r % 10));
        build.data(2).SetText(r, pad);
      }
      build.SetCardinality(600);

      DataChunk probe;
      probe.Initialize(wide_types, 200);
      for (size_t r = 0; r < 200; ++r) {
        if ((r % 25) == 0) {
          probe.data(0).SetNull(r);
        } else {
          probe.data(0).SetInt4(r, static_cast<int32_t>(r % 20));
        }
        probe.data(1).SetInt4(r, static_cast<int32_t>(r % 7));
        probe.data(2).SetText(r, pad);
      }
      probe.SetCardinality(200);

      std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
      bkeys.push_back(make_col(0, LogicalType{TypeId::INT4}));
      HashJoinBuildSink sink(state, std::move(bkeys), &ctx);
      EXPECT_TRUE(sink.Consume(build).ok());
      EXPECT_TRUE(sink.Finalize().ok());
      if (wm_bytes <= 64ULL * 1024ULL) {
        EXPECT_TRUE(state->spilled);
      } else {
        EXPECT_FALSE(state->spilled);
      }

      // Residual: build.col1 (1) <= probe.col1 (4) AND build.col1 >= 2
      auto res_expr = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND,
          std::make_unique<PhysicalBinaryExpr>(
              BinaryOp::LTE, LogicalType{TypeId::BOOLEAN},
              make_col(1, LogicalType{TypeId::INT4}),
              make_col(4, LogicalType{TypeId::INT4})),
          std::make_unique<PhysicalBinaryExpr>(
              BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
              make_col(1, LogicalType{TypeId::INT4}),
              std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(2))));

      std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
      pkeys.push_back(make_col(0, LogicalType{TypeId::INT4}));
      HashJoinProbeOp probe_op(state, std::move(pkeys), std::move(res_expr),
                               &ctx);

      DataChunk out;
      out.Initialize(wide_types, kStandardVectorSize);
      std::vector<std::pair<int32_t, int32_t>> rows;
      while (true) {
        auto pres = probe_op.Execute(probe, &out);
        EXPECT_TRUE(pres.ok()) << pres.status().message();
        for (size_t r = 0; r < out.size(); ++r) {
          rows.emplace_back(
              out.data(0).IsNull(r) ? -999 : out.data(0).GetInt4(r),
              out.data(1).GetInt4(r));
        }
        out.Reset();
        if (!pres.ok() || pres.value() != OperatorResult::HAVE_MORE_OUTPUT) {
          break;
        }
      }
      while (true) {
        auto dres = probe_op.Drain(&out);
        EXPECT_TRUE(dres.ok()) << dres.status().message();
        for (size_t r = 0; r < out.size(); ++r) {
          rows.emplace_back(
              out.data(0).IsNull(r) ? -999 : out.data(0).GetInt4(r),
              out.data(1).GetInt4(r));
        }
        out.Reset();
        if (!dres.ok() || dres.value() == OperatorResult::FINISHED) {
          break;
        }
      }
      probe_op.Close();
      std::sort(rows.begin(), rows.end());
      return rows;
    };

    for (JoinType jt : {JoinType::SEMI, JoinType::ANTI}) {
      auto mem_rows = run_wide(jt, 32ULL * 1024ULL * 1024ULL);
      auto spill_rows = run_wide(jt, 64ULL * 1024ULL);
      EXPECT_EQ(spill_rows, mem_rows);
      if (jt == JoinType::ANTI) {
        EXPECT_GT(mem_rows.size(), 300U);
      } else {
        EXPECT_GT(mem_rows.size(), 50U);
      }
    }
    EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
    std::filesystem::remove_all(spill_dir, ec);
  }

  // 5. Skewed duplicate hot-key short-circuit (`RIGHT_SEMI` / `RIGHT_ANTI`,
  //    parallel probe with 1,000 duplicate hot-key outer build rows matched
  //    against 16,384 identical hot-key probe rows + unmatched & NULL keys).
  {
    RootMemoryPool mgr(0);
    CooperativeScheduler pool(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
    for (JoinType jt : {JoinType::SEMI, JoinType::ANTI}) {
      ExecContext ctx;
      ctx.services.memory_pool = &mgr;
      ctx.services.scheduler = &pool;
      ctx.config.work_mem_bytes = 32ULL * 1024ULL * 1024ULL;
      ctx.config.max_parallel_workers = 4;

      auto state = std::make_shared<HashJoinState>(&ctx);
      state->join_type = jt;
      state->output_build_first = true;
      state->build_types = row_types;
      state->probe_types = row_types;
      state->output_types = row_types;
      state->null_safe_keys = {false};

      DataChunk build;
      build.Initialize(row_types, 1024);
      for (size_t r = 0; r < 1000; ++r) {
        build.data(0).SetInt4(r, 42);
        build.data(1).SetInt4(r, static_cast<int32_t>(r));
      }
      for (size_t r = 1000; r < 1010; ++r) {
        build.data(0).SetInt4(r, 99);
        build.data(1).SetInt4(r, static_cast<int32_t>(r));
      }
      for (size_t r = 1010; r < 1015; ++r) {
        build.data(0).SetNull(r);
        build.data(1).SetInt4(r, static_cast<int32_t>(r));
      }
      build.SetCardinality(1015);

      std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
      bkeys.push_back(make_col(0, row_types[0]));
      HashJoinBuildSink sink(state, std::move(bkeys), &ctx);
      ASSERT_TRUE(sink.Consume(build).ok());
      ASSERT_TRUE(sink.Finalize().ok());
      EXPECT_EQ(state->build_tuples->RowCount(),
                (jt == JoinType::SEMI) ? 1010U : 1015U);

      std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
      pkeys.push_back(make_col(0, row_types[0]));
      HashJoinProbeOp coord_probe(state, std::move(pkeys), nullptr, &ctx);

      std::vector<std::unique_ptr<PhysicalOperator>> probe_workers;
      for (size_t w = 0; w < 4; ++w) {
        probe_workers.push_back(coord_probe.CloneForWorker());
      }

      Status par_st = pool.RunParallel(
          4, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
          [&](uint32_t wid) -> Status {
            DataChunk pc;
            pc.Initialize(row_types, kStandardVectorSize);
            for (size_t r = 0; r < kStandardVectorSize; ++r) {
              pc.data(0).SetInt4(r, 42);
              pc.data(1).SetInt4(r, static_cast<int32_t>(r));
            }
            pc.SetCardinality(kStandardVectorSize);
            DataChunk out;
            out.Initialize(row_types, kStandardVectorSize);
            for (int iter = 0; iter < 2; ++iter) {
              auto res = probe_workers[wid]->Execute(pc, &out);
              if (!res.ok()) {
                return res.status();
              }
              EXPECT_EQ(out.size(), 0U);
              out.Reset();
            }
            probe_workers[wid]->Close();
            return Status::Ok();
          });
      ASSERT_TRUE(par_st.ok()) << par_st.message();
      probe_workers.clear();

      std::vector<int32_t> payloads;
      DataChunk out;
      out.Initialize(row_types, kStandardVectorSize);
      while (true) {
        auto dres = coord_probe.Drain(&out);
        ASSERT_TRUE(dres.ok()) << dres.status().message();
        for (size_t r = 0; r < out.size(); ++r) {
          payloads.push_back(out.data(1).GetInt4(r));
        }
        out.Reset();
        if (dres.value() == OperatorResult::FINISHED) {
          break;
        }
      }
      coord_probe.Close();

      std::sort(payloads.begin(), payloads.end());
      if (jt == JoinType::SEMI) {
        ASSERT_EQ(payloads.size(), 1000U);
        EXPECT_EQ(payloads.front(), 0);
        EXPECT_EQ(payloads.back(), 999);
      } else {
        ASSERT_EQ(payloads.size(), 15U);
        EXPECT_EQ(payloads.front(), 1000);
        EXPECT_EQ(payloads.back(), 1014);
      }
      state.reset();
      EXPECT_EQ(mgr.QueryCurrentBytes(), 0U);
    }
  }
}

}  // namespace
}  // namespace rocksql
