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
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/hash_table.hpp"
#include "execution/memory_manager.hpp"
#include "execution/tuple_data_collection.hpp"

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

// =============================================================================
// Task 2: Bit-Exact `RowLayout::HashVectorTupleBatch` & `GatherColumns`
// =============================================================================

TEST(Phase53aTest, HashVectorTupleBatchBitExactAndGatherColumnsParity) {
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
      if (r % 11 == 1) fv = -0.0;
      if (r % 11 == 2) fv = +0.0;
      if (r % 11 == 3) fv = std::numeric_limits<double>::quiet_NaN();
      if (r % 11 == 4) fv = std::numeric_limits<double>::infinity();
      if (r % 11 == 5) fv = -std::numeric_limits<double>::infinity();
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
          r, (r % 2 == 0) ? R"({"k":1,"v":"x"})" : R"({"v":"x","k":1.0})");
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

    eq_chunk.data(2).SetJsonb(0, "1");
    eq_chunk.data(2).SetJsonb(1, "1.0");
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
    const std::vector<uint64_t> part1 = {
        TupleDataCollection::kNullRowId, 1, 2, TupleDataCollection::kNullRowId};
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

}  // namespace
}  // namespace rocksql
