// =============================================================================
// tests/unit/agg_numeric_bounded_spill_test.cpp — Bounded & Numeric Agg Tests
// =============================================================================
//
// Verifies `ANY_VALUE` batch kernels across all 15 types, `MIN`/`MAX` dynamic
// byte delta tracking, tight-`work_mem` `BOUNDED_PER_GROUP` spill reclamation,
// and branchless two's-complement `SUM(NUMERIC)` / `AVG(NUMERIC)` kernels,
// combine parity, and spill round-trips.
//
// Sibling suites: `agg_radix_sort_test.cpp` and
// `agg_partitioned_spill_test.cpp`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/cte_subquery_operators.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/operators/stream_agg_distinct_operators.hpp"
#include "execution/operators/window_setop_operators.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "plan/physical_plan.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/tuple_data_collection.hpp"
#include "tests/common/test_temp_dir.hpp"
#include "tests/unit/agg_radix_sort_test_helpers.hpp"

namespace rocksql {
namespace {

using test_helpers::ExpectValuesEqual;
using test_helpers::ScopedAggSlot;

// =============================================================================
// Task 2: `ANY_VALUE` Batch Kernels (All 15 Types), `MIN`/`MAX` Delta
//         Tracking & Tight-`work_mem` `BOUNDED_PER_GROUP` Spill Reclamation
// =============================================================================

TEST(AggRadixSortTest,
     AnyValueBatchAndCombineParityAll15TypesAndDeltaTracking) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* any_fn = reg.LookupAggregate("any_value");
  ASSERT_NE(any_fn, nullptr);
  ASSERT_NE(any_fn->update_batch, nullptr);
  ASSERT_NE(any_fn->combine_batch, nullptr);
  ASSERT_NE(any_fn->dynamic_bytes, nullptr);
  EXPECT_EQ(any_fn->dynamic_growth, AggDynamicGrowthKind::BOUNDED_PER_GROUP);

  auto verify_any_type = [&](const LogicalType& type, const Vector& vec,
                             size_t n, const std::vector<uint32_t>& sparse,
                             bool expect_dynamic_bytes) {
    AggregateExecSpec spec;
    spec.func = any_fn;
    spec.arg_types = {type};
    spec.return_type = type;
    const std::vector<const Vector*> arg_ptrs = {&vec};
    const bool check_float_sign = (type.id == TypeId::FLOAT8);

    // 1. `count == 0` no-op safety and delta accumulation preservation.
    {
      ScopedAggSlot empty_slot(spec);
      int64_t delta = 17;
      ASSERT_TRUE(any_fn
                      ->update_batch(spec, arg_ptrs, n, nullptr, 0, nullptr,
                                     empty_slot.ptr, 0, &delta)
                      .ok());
      ASSERT_TRUE(
          any_fn->combine_batch(spec, nullptr, nullptr, 0, 0, &delta).ok());
      EXPECT_EQ(delta, 17);
      EXPECT_EQ(any_fn->dynamic_bytes(spec, empty_slot.ptr), 0u);
    }

    // 2. Single-target full batch (`row_indices == nullptr`).
    {
      ScopedAggSlot scalar_st(spec);
      ScopedAggSlot batch_st(spec);
      for (size_t r = 0; r < n; ++r) {
        ASSERT_TRUE(any_fn->update(spec, arg_ptrs, r, scalar_st.ptr).ok());
      }
      int64_t delta = 0;
      ASSERT_TRUE(any_fn
                      ->update_batch(spec, arg_ptrs, n, nullptr, n, nullptr,
                                     batch_st.ptr, 0, &delta)
                      .ok());
      auto sv = any_fn->finalize(spec, scalar_st.ptr);
      auto bv = any_fn->finalize(spec, batch_st.ptr);
      ASSERT_TRUE(sv.ok() && bv.ok());
      ExpectValuesEqual(bv.value(), sv.value(), check_float_sign);
      const uint64_t dyn = any_fn->dynamic_bytes(spec, batch_st.ptr);
      EXPECT_EQ(delta, static_cast<int64_t>(dyn));
      if (!expect_dynamic_bytes) {
        EXPECT_EQ(delta, 0);
      }

      // Calling `update_batch` again on an already-populated single-target
      // slot must O(1) short-circuit with zero delta and preserve prior value.
      int64_t second_delta = 0;
      ASSERT_TRUE(any_fn
                      ->update_batch(spec, arg_ptrs, n, nullptr, n, nullptr,
                                     batch_st.ptr, 0, &second_delta)
                      .ok());
      EXPECT_EQ(second_delta, 0);
      auto bv2 = any_fn->finalize(spec, batch_st.ptr);
      ASSERT_TRUE(bv2.ok());
      ExpectValuesEqual(bv2.value(), sv.value(), check_float_sign);
    }

    // 3. Single-target sparse `row_indices`.
    {
      ScopedAggSlot scalar_st(spec);
      ScopedAggSlot batch_st(spec);
      for (uint32_t r : sparse) {
        ASSERT_TRUE(any_fn->update(spec, arg_ptrs, r, scalar_st.ptr).ok());
      }
      int64_t delta = 0;
      ASSERT_TRUE(any_fn
                      ->update_batch(spec, arg_ptrs, n, sparse.data(),
                                     sparse.size(), nullptr, batch_st.ptr, 0,
                                     &delta)
                      .ok());
      auto sv = any_fn->finalize(spec, scalar_st.ptr);
      auto bv = any_fn->finalize(spec, batch_st.ptr);
      ASSERT_TRUE(sv.ok() && bv.ok());
      ExpectValuesEqual(bv.value(), sv.value(), check_float_sign);
      EXPECT_EQ(delta, static_cast<int64_t>(
                           any_fn->dynamic_bytes(spec, batch_st.ptr)));
    }

    // 4. 5-group scatter `update_batch` + `combine_batch` with offset slot and
    //    exact `out_dynamic_bytes_delta` reconciliation (including pre-populated
    //    and empty destination groups).
    {
      constexpr size_t kGroups = 5;
      constexpr size_t kOffset = 32;
      const size_t align = std::max<size_t>(
          {any_fn->state_align, alignof(std::max_align_t), 32});
      const size_t padded_size =
          ((kOffset + any_fn->state_size + align - 1) / align) * align;

      std::vector<uint8_t*> scalar_bases(kGroups);
      std::vector<uint8_t*> batch_bases(kGroups);
      std::vector<uint8_t*> combine_dst_bases(kGroups);
      std::vector<uint8_t*> scalar_dst_bases(kGroups);

      auto alloc_init = [&]() {
        auto* p = static_cast<uint8_t*>(
            ::operator new(padded_size, std::align_val_t{align}));
        std::memset(p, 0, padded_size);
        any_fn->init(spec, p + kOffset);
        return p;
      };
      auto free_destroy = [&](uint8_t* p) {
        any_fn->destroy(spec, p + kOffset);
        ::operator delete(p, std::align_val_t{align});
      };

      for (size_t g = 0; g < kGroups; ++g) {
        scalar_bases[g] = alloc_init();
        batch_bases[g] = alloc_init();
        combine_dst_bases[g] = alloc_init();
        scalar_dst_bases[g] = alloc_init();
      }

      std::vector<uint8_t*> row_states(sparse.size());
      for (size_t i = 0; i < sparse.size(); ++i) {
        const size_t g = i % kGroups;
        row_states[i] = batch_bases[g];
        ASSERT_TRUE(
            any_fn->update(spec, arg_ptrs, sparse[i], scalar_bases[g] + kOffset)
                .ok());
      }

      int64_t update_delta = 0;
      ASSERT_TRUE(any_fn
                      ->update_batch(spec, arg_ptrs, n, sparse.data(),
                                     sparse.size(), row_states.data(), nullptr,
                                     kOffset, &update_delta)
                      .ok());

      int64_t expected_update_dyn = 0;
      for (size_t g = 0; g < kGroups; ++g) {
        expected_update_dyn += static_cast<int64_t>(
            any_fn->dynamic_bytes(spec, batch_bases[g] + kOffset));
      }
      EXPECT_EQ(update_delta, expected_update_dyn);

      // Pre-seed even destination groups with 1 row (leaving odd groups empty
      // to cover both `dst->has_value` and `!dst->has_value` in combine).
      int64_t dst_before = 0;
      for (size_t g = 0; g < kGroups; ++g) {
        if ((g % 2) == 0 && g < n) {
          ASSERT_TRUE(
              any_fn->update(spec, arg_ptrs, g, scalar_dst_bases[g] + kOffset)
                  .ok());
          ASSERT_TRUE(
              any_fn->update(spec, arg_ptrs, g, combine_dst_bases[g] + kOffset)
                  .ok());
        }
        dst_before += static_cast<int64_t>(
            any_fn->dynamic_bytes(spec, combine_dst_bases[g] + kOffset));
        ASSERT_TRUE(any_fn
                        ->combine(spec, scalar_bases[g] + kOffset,
                                  scalar_dst_bases[g] + kOffset)
                        .ok());
      }

      std::vector<const uint8_t*> src_const(batch_bases.begin(),
                                            batch_bases.end());
      int64_t combine_delta = 0;
      ASSERT_TRUE(any_fn
                      ->combine_batch(spec, src_const.data(),
                                      combine_dst_bases.data(), kGroups,
                                      kOffset, &combine_delta)
                      .ok());

      int64_t dst_after = 0;
      for (size_t g = 0; g < kGroups; ++g) {
        auto sv = any_fn->finalize(spec, scalar_dst_bases[g] + kOffset);
        auto bv = any_fn->finalize(spec, combine_dst_bases[g] + kOffset);
        ASSERT_TRUE(sv.ok() && bv.ok());
        ExpectValuesEqual(bv.value(), sv.value(), check_float_sign);
        dst_after += static_cast<int64_t>(
            any_fn->dynamic_bytes(spec, combine_dst_bases[g] + kOffset));

        free_destroy(scalar_bases[g]);
        free_destroy(batch_bases[g]);
        free_destroy(combine_dst_bases[g]);
        free_destroy(scalar_dst_bases[g]);
      }
      EXPECT_EQ(combine_delta, dst_after - dst_before);
      if (!expect_dynamic_bytes) {
        EXPECT_EQ(update_delta, 0);
        EXPECT_EQ(combine_delta, 0);
      }
    }
  };

  constexpr size_t kN = 32;
  const std::vector<uint32_t> sparse = {0, 1, 4, 7, 10, 13, 15, 19, 22, 25, 31};

  // All 10 fixed-width PG types (+ unparameterized NUMERIC(0,0)).
  {
    Vector v(LogicalType{TypeId::BOOLEAN}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i < 3 || i % 7 == 0) {
        v.SetNull(i);
      } else {
        v.SetBool(i, (i % 2) == 0);
      }
    }
    verify_any_type(LogicalType{TypeId::BOOLEAN}, v, kN, sparse, false);
  }
  {
    Vector v(LogicalType{TypeId::INT4}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i < 2 || i % 6 == 0) {
        v.SetNull(i);
      } else {
        v.SetInt4(i, static_cast<int32_t>(i) * 17 - 100);
      }
    }
    verify_any_type(LogicalType{TypeId::INT4}, v, kN, sparse, false);

    // DICTIONARY layout over INT4
    SelectionVector dict_sel;
    dict_sel.indices.resize(kN);
    for (size_t i = 0; i < kN; ++i) {
      dict_sel.indices[i] = static_cast<uint32_t>((i * 5 + 1) % kN);
    }
    Vector dict_i4(LogicalType{TypeId::INT4}, 1);
    dict_i4.ReferenceAndSlice(v, dict_sel, kN);
    verify_any_type(LogicalType{TypeId::INT4}, dict_i4, kN, sparse, false);
  }
  {
    Vector v(LogicalType{TypeId::DATE}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i == 0 || i % 5 == 0) {
        v.SetNull(i);
      } else {
        v.SetDate(i, 9000 + static_cast<int32_t>(i));
      }
    }
    verify_any_type(LogicalType{TypeId::DATE}, v, kN, sparse, false);
  }
  {
    Vector v(LogicalType{TypeId::INT8}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i < 2 || i % 9 == 0) {
        v.SetNull(i);
      } else {
        v.SetInt8(i, static_cast<int64_t>(i) * 1000000LL - 500);
      }
    }
    verify_any_type(LogicalType{TypeId::INT8}, v, kN, sparse, false);
  }
  {
    Vector v(LogicalType{TypeId::TIMESTAMP}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 4 == 0) {
        v.SetNull(i);
      } else {
        v.SetTimestamp(i, static_cast<int64_t>(i) * 123456789LL);
      }
    }
    verify_any_type(LogicalType{TypeId::TIMESTAMP}, v, kN, sparse, false);
  }
  {
    Vector v(LogicalType{TypeId::TIMESTAMPTZ}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 4 == 0) {
        v.SetNull(i);
      } else {
        v.SetTimestampTz(i, -1000000LL + static_cast<int64_t>(i) * 987654321LL);
      }
    }
    verify_any_type(LogicalType{TypeId::TIMESTAMPTZ}, v, kN, sparse, false);
  }
  {
    Vector v(LogicalType{TypeId::FLOAT8}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i == 0 || i % 8 == 0) {
        v.SetNull(i);
      } else if (i == 1) {
        v.SetFloat8(i, -0.0);
      } else if (i == 4) {
        v.SetFloat8(i, std::numeric_limits<double>::quiet_NaN());
      } else {
        v.SetFloat8(i, static_cast<double>(i) * 1.5 - 12.25);
      }
    }
    verify_any_type(LogicalType{TypeId::FLOAT8}, v, kN, sparse, false);
  }
  {
    const LogicalType num_t = LogicalType::Numeric(18, 4);
    Vector v(num_t, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 5 == 0) {
        v.SetNull(i);
      } else {
        v.SetNumeric(i, static_cast<Int128>(i) * 12345 - 777);
      }
    }
    verify_any_type(num_t, v, kN, sparse, false);

    // Unparameterized NUMERIC(0, 0)
    const LogicalType raw_num{TypeId::NUMERIC};
    Vector v_raw(raw_num, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i == 0 || i == 7) {
        v_raw.SetNull(i);
      } else {
        v_raw.SetNumeric(i, static_cast<Int128>(i) * -999 + 42);
      }
    }
    verify_any_type(raw_num, v_raw, kN, sparse, false);
  }
  {
    Vector v(LogicalType{TypeId::INTERVAL}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 6 == 0) {
        v.SetNull(i);
      } else {
        v.SetInterval(i, PgInterval{static_cast<int32_t>(i % 4),
                                    static_cast<int32_t>(i % 9),
                                    static_cast<int64_t>(i) * 5000LL});
      }
    }
    verify_any_type(LogicalType{TypeId::INTERVAL}, v, kN, sparse, false);
  }
  {
    Vector v(LogicalType{TypeId::UUID}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 5 == 0) {
        v.SetNull(i);
      } else {
        PgUuid u{};
        u.bytes.fill(static_cast<uint8_t>(i));
        u.bytes[15] = static_cast<uint8_t>(255 - i);
        v.SetUuid(i, u);
      }
    }
    verify_any_type(LogicalType{TypeId::UUID}, v, kN, sparse, false);
  }

  // Varlen types: TEXT (with empty + embedded '\0' + DICTIONARY), BYTEA, JSONB.
  {
    Vector v(LogicalType{TypeId::TEXT}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i == 0 || i % 7 == 0) {
        v.SetNull(i);
      } else if (i == 1) {
        v.SetText(i, "");
      } else if (i == 4) {
        std::string s = "nul";
        s.push_back('\0');
        s += "tail";
        v.SetText(i, s);
      } else {
        v.SetText(i, "any_text_payload_" + std::to_string(i * 19));
      }
    }
    verify_any_type(LogicalType{TypeId::TEXT}, v, kN, sparse, true);

    SelectionVector dict_sel;
    dict_sel.indices.resize(kN);
    for (size_t i = 0; i < kN; ++i) {
      dict_sel.indices[i] = static_cast<uint32_t>((i * 7 + 4) % kN);
    }
    Vector dict_txt(LogicalType{TypeId::TEXT}, 1);
    dict_txt.ReferenceAndSlice(v, dict_sel, kN);
    verify_any_type(LogicalType{TypeId::TEXT}, dict_txt, kN, sparse, true);
  }
  {
    Vector v(LogicalType{TypeId::BYTEA}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 5 == 0) {
        v.SetNull(i);
      } else {
        std::string b(i + 1, static_cast<char>(0xA0 + (i % 16)));
        b[0] = '\0';
        v.SetBytea(i, b);
      }
    }
    verify_any_type(LogicalType{TypeId::BYTEA}, v, kN, sparse, true);
  }
  {
    Vector v(LogicalType{TypeId::JSONB}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 4 == 0) {
        v.SetNull(i);
      } else {
        const std::string json = "{\"k\":" + std::to_string(i) +
                                 ",\"s\":\"val_" + std::to_string(i) + "\"}";
        v.SetJsonb(
            i, Value::ParseFromText(TypeId::JSONB, json).value().GetJsonb());
      }
    }
    verify_any_type(LogicalType{TypeId::JSONB}, v, kN, sparse, true);
  }

  // Composite types: ARRAY<TEXT> (FLAT + DICTIONARY) and STRUCT<id: INT4, name: TEXT>.
  {
    const LogicalType arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});
    Vector v(arr_t, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 5 == 0) {
        v.SetNull(i);
      } else {
        v.SetArray(i, {Value::MakeText("elem_" + std::to_string(i)),
                       Value::MakeText("extra_" + std::string(i, 'x'))});
      }
    }
    verify_any_type(arr_t, v, kN, sparse, true);

    SelectionVector dict_sel;
    dict_sel.indices.resize(kN);
    for (size_t i = 0; i < kN; ++i) {
      dict_sel.indices[i] = static_cast<uint32_t>((kN - 1 - i));
    }
    Vector dict_arr(arr_t, 1);
    dict_arr.ReferenceAndSlice(v, dict_sel, kN);
    verify_any_type(arr_t, dict_arr, kN, sparse, true);
  }
  {
    const LogicalType st_t =
        LogicalType::Struct({{"id", LogicalType{TypeId::INT4}},
                             {"name", LogicalType{TypeId::TEXT}}});
    Vector v(st_t, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 6 == 0) {
        v.SetNull(i);
      } else {
        v.SetStruct(i, {Value::MakeInt4(static_cast<int32_t>(i)),
                        Value::MakeText("struct_name_" + std::to_string(i))});
      }
    }
    verify_any_type(st_t, v, kN, sparse, true);
  }

  // All-NULL (CONSTANT NULL, FLAT all-NULL, SQL_NULL).
  {
    Vector const_null(Value::Null(LogicalType{TypeId::TEXT}));
    verify_any_type(LogicalType{TypeId::TEXT}, const_null, kN, sparse, true);

    Vector flat_null(LogicalType{TypeId::TEXT}, kN);
    for (size_t i = 0; i < kN; ++i) {
      flat_null.SetNull(i);
    }
    verify_any_type(LogicalType{TypeId::TEXT}, flat_null, kN, sparse, true);

    Vector sql_null_vec(LogicalType{TypeId::SQL_NULL}, kN);
    verify_any_type(LogicalType{TypeId::SQL_NULL}, sql_null_vec, kN, sparse,
                    false);
  }
}

TEST(AggRadixSortTest, MinMaxBatchDeltaTrackingMatchesDynamicBytes) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* min_fn = reg.LookupAggregate("min");
  const AggregateFunction* max_fn = reg.LookupAggregate("max");
  ASSERT_NE(min_fn, nullptr);
  ASSERT_NE(max_fn, nullptr);

  // 1. Single-target TEXT replacements (`new_bytes < old_bytes` and
  //    `new_bytes > old_bytes`) + accumulation offset check.
  {
    AggregateExecSpec min_txt{
        min_fn, false, {LogicalType{TypeId::TEXT}}, LogicalType{TypeId::TEXT}};
    ScopedAggSlot slot(min_txt);

    // Chunk 1: insert 20-byte minimum `"zzzzzzzzzzzzzzzzzzzz"`.
    Vector v1(LogicalType{TypeId::TEXT}, 2);
    v1.SetText(0, "zzzzzzzzzzzzzzzzzzzz");
    v1.SetNull(1);
    int64_t delta = 100;  // Must accumulate onto caller's value.
    ASSERT_TRUE(min_fn
                    ->update_batch(min_txt, {&v1}, 2, nullptr, 2, nullptr,
                                   slot.ptr, 0, &delta)
                    .ok());
    EXPECT_EQ(delta, 120);
    EXPECT_EQ(min_fn->dynamic_bytes(min_txt, slot.ptr), 20u);

    // Chunk 2: replace with smaller-length minimum `"bbbbb"` (delta = -15).
    Vector v2(LogicalType{TypeId::TEXT}, 2);
    v2.SetText(0, "zzzzzzzzzzzzzzzzzzzzzzzzz");  // non-improving
    v2.SetText(1, "bbbbb");                      // improving (5B < 20B)
    delta = 0;
    ASSERT_TRUE(min_fn
                    ->update_batch(min_txt, {&v2}, 2, nullptr, 2, nullptr,
                                   slot.ptr, 0, &delta)
                    .ok());
    EXPECT_EQ(delta, -15);
    EXPECT_EQ(min_fn->dynamic_bytes(min_txt, slot.ptr), 5u);

    // Chunk 3: replace with larger-length minimum `"aaa..."` (30B, 'a' < 'b',
    // delta = +25).
    Vector v3(LogicalType{TypeId::TEXT}, 1);
    v3.SetText(0, std::string(30, 'a'));
    delta = 0;
    ASSERT_TRUE(min_fn
                    ->update_batch(min_txt, {&v3}, 1, nullptr, 1, nullptr,
                                   slot.ptr, 0, &delta)
                    .ok());
    EXPECT_EQ(delta, 25);
    EXPECT_EQ(min_fn->dynamic_bytes(min_txt, slot.ptr), 30u);
  }

  // 2. Grouped scatter `UpdateMinMaxBatch` + `CombineMinMaxBatch` across TEXT
  //    and ARRAY<TEXT> (covering multiple in-batch replacements & negative deltas).
  auto verify_grouped_minmax = [&](const AggregateFunction* fn,
                                   const LogicalType& type, const Vector& v_b1,
                                   const Vector& v_b2, size_t n) {
    AggregateExecSpec spec{fn, false, {type}, type};
    constexpr size_t kGroups = 3;
    std::vector<std::unique_ptr<ScopedAggSlot>> src_slots;
    std::vector<std::unique_ptr<ScopedAggSlot>> dst_slots;
    std::vector<uint8_t*> src_ptrs(kGroups);
    std::vector<uint8_t*> dst_ptrs(kGroups);
    for (size_t g = 0; g < kGroups; ++g) {
      src_slots.push_back(std::make_unique<ScopedAggSlot>(spec));
      dst_slots.push_back(std::make_unique<ScopedAggSlot>(spec));
      src_ptrs[g] = src_slots.back()->ptr;
      dst_ptrs[g] = dst_slots.back()->ptr;
    }

    std::vector<uint8_t*> row_states(n);
    for (size_t i = 0; i < n; ++i) {
      row_states[i] = src_ptrs[i % kGroups];
    }

    int64_t d1 = 0;
    ASSERT_TRUE(fn->update_batch(spec, {&v_b1}, n, nullptr, n,
                                 row_states.data(), nullptr, 0, &d1)
                    .ok());
    uint64_t sum_src_1 = 0;
    for (size_t g = 0; g < kGroups; ++g) {
      sum_src_1 += fn->dynamic_bytes(spec, src_ptrs[g]);
    }
    EXPECT_EQ(d1, static_cast<int64_t>(sum_src_1));

    int64_t d2 = 0;
    ASSERT_TRUE(fn->update_batch(spec, {&v_b2}, n, nullptr, n,
                                 row_states.data(), nullptr, 0, &d2)
                    .ok());
    uint64_t sum_src_2 = 0;
    for (size_t g = 0; g < kGroups; ++g) {
      sum_src_2 += fn->dynamic_bytes(spec, src_ptrs[g]);
    }
    EXPECT_EQ(
        d2, static_cast<int64_t>(sum_src_2) - static_cast<int64_t>(sum_src_1));

    // Seed dst_slots[0] with a huge value and dst_slots[1] with a tiny value;
    // leave dst_slots[2] empty.
    Vector seed_vec(type, 2);
    seed_vec.SetValue(0, v_b1.GetValue(0));
    seed_vec.SetValue(1, v_b2.GetValue(1));
    ASSERT_TRUE(fn->update(spec, {&seed_vec}, 0, dst_ptrs[0]).ok());
    ASSERT_TRUE(fn->update(spec, {&seed_vec}, 1, dst_ptrs[1]).ok());

    uint64_t dst_before = 0;
    for (size_t g = 0; g < kGroups; ++g) {
      dst_before += fn->dynamic_bytes(spec, dst_ptrs[g]);
    }

    std::vector<const uint8_t*> src_const(src_ptrs.begin(), src_ptrs.end());
    int64_t comb_delta = 0;
    ASSERT_TRUE(fn->combine_batch(spec, src_const.data(), dst_ptrs.data(),
                                  kGroups, 0, &comb_delta)
                    .ok());

    uint64_t dst_after = 0;
    for (size_t g = 0; g < kGroups; ++g) {
      dst_after += fn->dynamic_bytes(spec, dst_ptrs[g]);
    }
    EXPECT_EQ(comb_delta, static_cast<int64_t>(dst_after) -
                              static_cast<int64_t>(dst_before));
  };

  {
    Vector t1(LogicalType{TypeId::TEXT}, 6);
    t1.SetText(0, std::string(40, 'm'));
    t1.SetText(1, "k_medium_123");
    t1.SetText(2, std::string(50, 'z'));
    t1.SetText(3, "c_shorter");
    t1.SetText(4, "b_even_shorter");
    t1.SetText(5, "a");  // 1 byte replaces 50 bytes -> strong negative delta!

    Vector t2(LogicalType{TypeId::TEXT}, 6);
    t2.SetText(0, "a_" + std::string(60, 'x'));    // min improves & grows
    t2.SetText(1, "aa");                           // min improves & shrinks
    t2.SetText(2, "zzz_" + std::string(70, 'y'));  // max improves & grows
    t2.SetText(3, "z");                            // max improves & shrinks
    t2.SetText(4, "m");
    t2.SetText(5, "b");

    verify_grouped_minmax(min_fn, LogicalType{TypeId::TEXT}, t1, t2, 6);
    verify_grouped_minmax(max_fn, LogicalType{TypeId::TEXT}, t1, t2, 6);
  }

  {
    const LogicalType arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});
    Vector a1(arr_t, 6);
    a1.SetArray(0, {Value::MakeText("m_long_" + std::string(30, 'a'))});
    a1.SetArray(1, {Value::MakeText("k_mid")});
    a1.SetArray(2, {Value::MakeText("z_long_" + std::string(40, 'z'))});
    a1.SetArray(3, {Value::MakeText("c_short")});
    a1.SetArray(4, {Value::MakeText("b_s")});
    a1.SetArray(5, {Value::MakeText("a")});

    Vector a2(arr_t, 6);
    a2.SetArray(0, {Value::MakeText("a_" + std::string(50, 'x'))});
    a2.SetArray(1, {Value::MakeText("aa")});
    a2.SetArray(2, {Value::MakeText("zzz_" + std::string(60, 'y'))});
    a2.SetArray(3, {Value::MakeText("z")});
    a2.SetArray(4, {Value::MakeText("m")});
    a2.SetArray(5, {Value::MakeText("b")});

    verify_grouped_minmax(min_fn, arr_t, a1, a2, 6);
    verify_grouped_minmax(max_fn, arr_t, a1, a2, 6);
  }

  // 3. Fixed-width INT8 leaves delta untouched (`0`).
  {
    AggregateExecSpec min_i8{
        min_fn, false, {LogicalType{TypeId::INT8}}, LogicalType{TypeId::INT8}};
    ScopedAggSlot s1(min_i8);
    ScopedAggSlot s2(min_i8);
    Vector v(LogicalType{TypeId::INT8}, 2);
    v.SetInt8(0, 100);
    v.SetInt8(1, 5);
    int64_t delta = 0;
    ASSERT_TRUE(min_fn
                    ->update_batch(min_i8, {&v}, 2, nullptr, 2, nullptr, s1.ptr,
                                   0, &delta)
                    .ok());
    const uint8_t* srcs[1] = {s1.ptr};
    uint8_t* dsts[1] = {s2.ptr};
    ASSERT_TRUE(min_fn->combine_batch(min_i8, srcs, dsts, 1, 0, &delta).ok());
    EXPECT_EQ(delta, 0);
  }
}

TEST(AggRadixSortTest, HashAggBoundedPerGroupMixedSpillAndMemoryReclamation) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  const AggregateFunction* any_fn = reg.LookupAggregate("any_value");
  const AggregateFunction* min_fn = reg.LookupAggregate("min");
  const AggregateFunction* max_fn = reg.LookupAggregate("max");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(any_fn, nullptr);
  ASSERT_NE(min_fn, nullptr);
  ASSERT_NE(max_fn, nullptr);

  test::ScopedTempDir spill_root("rocksql_bounded_per_group_spill_test");
  ASSERT_TRUE(spill_root.CreateDir());

  auto count_spill_files = [&]() -> size_t {
    size_t count = 0;
    for (const auto& entry :
         std::filesystem::directory_iterator(spill_root.path())) {
      if (entry.is_regular_file()) {
        ++count;
      }
    }
    return count;
  };

  // Input schema: `(INT4 k, INT8 v_i8, TEXT s)`
  const std::vector<LogicalType> kInTypes = {LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT8},
                                             LogicalType{TypeId::TEXT}};
  const std::vector<LogicalType> kOutTypes = {
      LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8},
      LogicalType{TypeId::TEXT}, LogicalType{TypeId::TEXT},
      LogicalType{TypeId::INT8}};

  auto make_mixed_sink = [&](std::shared_ptr<HashAggState> state,
                             const ExecContext* ctx) {
    state->output_types = kOutTypes;
    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));

    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::INT8}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = any_fn;
      s.return_type = LogicalType{TypeId::TEXT};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          2u, LogicalType{TypeId::TEXT}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = min_fn;
      s.return_type = LogicalType{TypeId::TEXT};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          2u, LogicalType{TypeId::TEXT}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = max_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::INT8}));
      aggs.push_back(std::move(s));
    }

    return std::make_unique<HashAggSink>(std::move(state), std::move(gb),
                                         std::move(aggs), ctx);
  };

  struct GroupTruth {
    int64_t sum = 0;
    int64_t max = std::numeric_limits<int64_t>::min();
    std::string min;
    bool has_min = false;
    std::vector<std::string> observed_strs;
  };

  auto record_truth = [](std::map<int32_t, GroupTruth>* truth, int32_t k,
                         int64_t v, const std::string& s, bool s_is_null) {
    GroupTruth& gt = (*truth)[k];
    gt.sum += v;
    if (v > gt.max) {
      gt.max = v;
    }
    if (!s_is_null) {
      if (!gt.has_min || s < gt.min) {
        gt.min = s;
        gt.has_min = true;
      }
      gt.observed_strs.push_back(s);
    }
  };

  auto verify_source_results = [&](std::shared_ptr<HashAggState> state,
                                   const std::map<int32_t, GroupTruth>& truth) {
    EXPECT_GT(state->tracker.SpillCount(), 0u);
    HashAggSource src(state, state->output_types);
    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    std::map<int32_t, bool> seen;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        const int32_t k = out.data(0).GetInt4(r);
        ASSERT_TRUE(truth.contains(k)) << "Unexpected group key " << k;
        EXPECT_FALSE(seen[k]) << "Duplicate group key " << k;
        seen[k] = true;

        const GroupTruth& gt = truth.at(k);
        EXPECT_EQ(out.data(1).GetInt8(r), gt.sum);
        EXPECT_EQ(out.data(4).GetInt8(r), gt.max);
        if (!gt.has_min) {
          EXPECT_TRUE(out.data(2).IsNull(r));
          EXPECT_TRUE(out.data(3).IsNull(r));
        } else {
          ASSERT_FALSE(out.data(2).IsNull(r));
          ASSERT_FALSE(out.data(3).IsNull(r));
          EXPECT_EQ(out.data(3).GetText(r), gt.min);
          const std::string got_any(out.data(2).GetText(r));
          EXPECT_NE(std::find(gt.observed_strs.begin(), gt.observed_strs.end(),
                              got_any),
                    gt.observed_strs.end());
        }
      }
    }
    EXPECT_EQ(seen.size(), truth.size());
    src.Close();
  };

  // 1. Serial Partition-Freeze path (high cardinality, short strings under 64 KiB).
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = 64 * 1024;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    auto sink = make_mixed_sink(state, &ctx);
    std::map<int32_t, GroupTruth> truth;

    constexpr size_t kTotalRows = 4000;
    for (size_t start = 0; start < kTotalRows; start += 512) {
      const size_t n = std::min<size_t>(512, kTotalRows - start);
      DataChunk chunk;
      chunk.Initialize(kInTypes, n);
      for (size_t i = 0; i < n; ++i) {
        const size_t idx = start + i;
        const int32_t k = static_cast<int32_t>(idx % 2400);
        const int64_t v = static_cast<int64_t>(idx * 3 - 500);
        const std::string s = "short_" + std::to_string((idx * 13) % 997);
        chunk.data(0).SetInt4(i, k);
        chunk.data(1).SetInt8(i, v);
        chunk.data(2).SetText(i, s);
        record_truth(&truth, k, v, s, false);
      }
      chunk.SetCardinality(n);
      ASSERT_TRUE(sink->Consume(chunk).ok());
    }
    EXPECT_TRUE(state->spilled);
    EXPECT_FALSE(state->resident_flushed_to_partial);
    ASSERT_TRUE(sink->Finalize().ok());
    verify_source_results(state, truth);
    sink.reset();
    state.reset();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
    EXPECT_EQ(count_spill_files(), 0u);
  }

  // 2. Serial partial-agg flush path: large 32 KiB strings arriving for
  //    already-resident groups push `tracked_agg_dynamic_bytes >= work_mem / 2`
  //    in Stage 3 and reclaim RAM cleanly via `SpillResidentGroupsToPartialPartitions`.
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = 64 * 1024;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    auto sink = make_mixed_sink(state, &ctx);
    std::map<int32_t, GroupTruth> truth;

    // Chunk 1: seed 10 groups with short strings (stays well below 64 KiB).
    {
      DataChunk chunk;
      chunk.Initialize(kInTypes, 10);
      for (size_t i = 0; i < 10; ++i) {
        const int32_t k = static_cast<int32_t>(i);
        const int64_t v = static_cast<int64_t>(i + 1);
        const std::string s = "zzzz_seed_" + std::to_string(i);
        chunk.data(0).SetInt4(i, k);
        chunk.data(1).SetInt8(i, v);
        chunk.data(2).SetText(i, s);
        record_truth(&truth, k, v, s, false);
      }
      chunk.SetCardinality(10);
      ASSERT_TRUE(sink->Consume(chunk).ok());
      EXPECT_FALSE(state->spilled);
    }

    // Chunk 2: large 32 KiB strings arrive for existing groups `[0..3]`.
    {
      DataChunk chunk;
      chunk.Initialize(kInTypes, 4);
      for (size_t i = 0; i < 4; ++i) {
        const int32_t k = static_cast<int32_t>(i);
        const int64_t v = static_cast<int64_t>(100 + i);
        const std::string s =
            "aaaa_" + std::to_string(i) + "_" +
            std::string(32 * 1024, static_cast<char>('a' + i));
        chunk.data(0).SetInt4(i, k);
        chunk.data(1).SetInt8(i, v);
        chunk.data(2).SetText(i, s);
        record_truth(&truth, k, v, s, false);
      }
      chunk.SetCardinality(4);
      ASSERT_TRUE(sink->Consume(chunk).ok());
      EXPECT_TRUE(state->spilled);
      EXPECT_TRUE(state->resident_flushed_to_partial);
      EXPECT_EQ(state->tracked_agg_dynamic_bytes, 0u);
    }

    // Chunk 3: follow-up updates to flushed & brand-new groups (also with a
    // 32 KiB string and NULL string).
    {
      DataChunk chunk;
      chunk.Initialize(kInTypes, 15);
      for (size_t i = 0; i < 15; ++i) {
        const int32_t k = static_cast<int32_t>(i);
        const int64_t v = static_cast<int64_t>(200 + i);
        chunk.data(0).SetInt4(i, k);
        chunk.data(1).SetInt8(i, v);
        if (i == 12) {
          chunk.data(2).SetNull(i);
          record_truth(&truth, k, v, "", true);
        } else {
          const std::string s = (i == 7) ? ("aa_" + std::string(32 * 1024, 'q'))
                                         : ("mid_" + std::to_string(i));
          chunk.data(2).SetText(i, s);
          record_truth(&truth, k, v, s, false);
        }
      }
      chunk.SetCardinality(15);
      ASSERT_TRUE(sink->Consume(chunk).ok());
    }

    ASSERT_TRUE(sink->Finalize().ok());
    verify_source_results(state, truth);
    sink.reset();
    state.reset();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
    EXPECT_EQ(count_spill_files(), 0u);
  }

  // 3. Parallel DOP=4 (`CombineAndFinalizeParallel` with mixed short + 32 KiB
  //    strings under `work_mem = 64 KiB`, plus Case 2b `CombineWorkerSinks`).
  {
    CooperativeScheduler pool(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.scheduler = &pool;
    ctx.config.work_mem_bytes = 64 * 1024;
    ctx.config.spill_dir = spill_root.string();
    ctx.config.max_parallel_workers = 4;

    // 3a. Parallel Radix Finalize with 2,400 groups + sporadic 32 KiB strings.
    {
      auto par_state = std::make_shared<HashAggState>(&ctx);
      auto par_sink = make_mixed_sink(par_state, &ctx);
      std::vector<std::unique_ptr<PhysicalSink>> workers(4);
      std::map<int32_t, GroupTruth> truth;

      for (size_t w = 0; w < 4; ++w) {
        workers[w] = par_sink->CreateWorkerSink();
        constexpr size_t kRowsPerWorker = 1200;
        DataChunk chunk;
        chunk.Initialize(kInTypes, kRowsPerWorker);
        for (size_t i = 0; i < kRowsPerWorker; ++i) {
          const size_t seq = w * kRowsPerWorker + i;
          const int32_t k = static_cast<int32_t>(seq % 2400);
          const int64_t v = static_cast<int64_t>(seq * 5 - 1000);
          std::string s;
          if (seq % 401 == 0) {
            s = "aa_big_" + std::to_string(seq) + "_" +
                std::string(32 * 1024, static_cast<char>('a' + w));
          } else {
            s = "p_" + std::to_string(w) + "_" + std::to_string(seq % 100);
          }
          chunk.data(0).SetInt4(i, k);
          chunk.data(1).SetInt8(i, v);
          chunk.data(2).SetText(i, s);
          record_truth(&truth, k, v, s, false);
        }
        chunk.SetCardinality(kRowsPerWorker);
        ASSERT_TRUE(workers[w]->Consume(chunk).ok());
      }

      auto handled = par_sink->CombineAndFinalizeParallel(&workers, 4);
      ASSERT_TRUE(handled.ok()) << handled.status().message();
      if (!handled.value()) {
        ASSERT_TRUE(par_sink->CombineWorkerSinks(&workers).ok());
        workers.clear();
        ASSERT_TRUE(par_sink->Finalize().ok());
      } else {
        workers.clear();
      }

      verify_source_results(par_state, truth);
      par_sink.reset();
      par_state.reset();
      EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
      EXPECT_EQ(count_spill_files(), 0u);
    }

    // 3b. Serial `CombineWorkerSinks` Case 2b with large `ANY_VALUE`/`MIN`
    //     strings triggering post-`RunBatchCombines` spill guard.
    {
      auto global_state = std::make_shared<HashAggState>(&ctx);
      auto global_sink = make_mixed_sink(global_state, &ctx);
      std::vector<std::unique_ptr<PhysicalSink>> workers(4);
      std::map<int32_t, GroupTruth> truth;

      for (size_t w = 0; w < 4; ++w) {
        workers[w] = global_sink->CreateWorkerSink();
        // Each worker holds just 1 group with a 32 KiB string (< 64 KiB per
        // worker, so workers stay unspilled), while combining all 4 workers
        // pushes coordinator over 64 KiB via `RunBatchCombines`.
        DataChunk chunk;
        chunk.Initialize(kInTypes, 1);
        const int32_t k = static_cast<int32_t>(w);
        const int64_t v = static_cast<int64_t>(w + 10);
        const std::string s =
            "w" + std::to_string(w) + "_" +
            std::string(32 * 1024, static_cast<char>('b' + w));
        chunk.data(0).SetInt4(0, k);
        chunk.data(1).SetInt8(0, v);
        chunk.data(2).SetText(0, s);
        chunk.SetCardinality(1);
        ASSERT_TRUE(workers[w]->Consume(chunk).ok());
        record_truth(&truth, k, v, s, false);
      }

      ASSERT_TRUE(global_sink->CombineWorkerSinks(&workers).ok());
      workers.clear();
      EXPECT_TRUE(global_state->spilled);
      ASSERT_TRUE(global_sink->Finalize().ok());
      verify_source_results(global_state, truth);
      global_sink.reset();
      global_state.reset();
      EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
      EXPECT_EQ(count_spill_files(), 0u);
    }
  }

  // 4. Ungrouped global path with large 40 KiB `ANY_VALUE(text)` / `MIN(text)`
  //    under tight `work_mem = 64 KiB` triggering `SpillUngroupedGlobalToPartial`.
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = 64 * 1024;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {LogicalType{TypeId::INT8}, LogicalType{TypeId::TEXT},
                           LogicalType{TypeId::TEXT}};
    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::INT8}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = any_fn;
      s.return_type = LogicalType{TypeId::TEXT};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          2u, LogicalType{TypeId::TEXT}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = min_fn;
      s.return_type = LogicalType{TypeId::TEXT};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          2u, LogicalType{TypeId::TEXT}));
      aggs.push_back(std::move(s));
    }

    HashAggSink sink(state, std::move(gb), std::move(aggs), &ctx);
    const std::string s1 = "zzzz_" + std::string(40 * 1024, 'z');
    const std::string s2 = "aaaa_" + std::string(40 * 1024, 'a');
    for (int step = 0; step < 2; ++step) {
      DataChunk chunk;
      chunk.Initialize(kInTypes, 1);
      chunk.data(0).SetInt4(0, 0);
      chunk.data(1).SetInt8(0, step + 1);
      chunk.data(2).SetText(0, step == 0 ? s1 : s2);
      chunk.SetCardinality(1);
      ASSERT_TRUE(sink.Consume(chunk).ok());
    }
    EXPECT_TRUE(state->spilled);
    EXPECT_TRUE(state->resident_flushed_to_partial);
    ASSERT_TRUE(sink.Finalize().ok());
    EXPECT_GT(state->tracker.SpillCount(), 0u);

    HashAggSource src(state, state->output_types);
    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    auto sr = src.GetData(&out);
    ASSERT_TRUE(sr.ok()) << sr.status().message();
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out.data(0).GetInt8(0), 3);
    EXPECT_EQ(out.data(1).GetText(0), s1);
    EXPECT_EQ(out.data(2).GetText(0), s2);
    src.Close();
    state.reset();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
    EXPECT_EQ(count_spill_files(), 0u);
  }
}

// =============================================================================
// E2: Branchless Two's-Complement `SUM(NUMERIC)` & `AVG(NUMERIC)` Kernels
// =============================================================================

TEST(AggRadixSortTest,
     NumericSumAndAvgTwosComplementBoundariesCombineAndSpill) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  const AggregateFunction* avg_fn = reg.LookupAggregate("avg");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(avg_fn, nullptr);
  EXPECT_EQ(sum_fn->state_align, 16u);
  EXPECT_EQ(avg_fn->state_align, 16u);

  auto pow10_u128 = [](uint8_t exp) {
    UInt128 p = 1;
    for (uint8_t i = 0; i < exp; ++i) {
      p *= UInt128{10};
    }
    return p;
  };
  const Int128 kMaxAbs38 = static_cast<Int128>(pow10_u128(38) - UInt128{1});
  // `2^126 < 10^38 - 1`, so 4 copies of `-2^126` fit in `NUMERIC(38, 0)` and
  // sum to exact `-2^128` (`num_sum_hi = -1, num_sum_lo = 0`), exercising carry
  // propagation during 256-bit two's-complement negation in `FinalizeNumericAvg`.
  const Int128 kTwoPow126 = static_cast<Int128>(UInt128{1} << 126);
  ASSERT_LT(kTwoPow126, kMaxAbs38);

  const LogicalType num38_0 = LogicalType::Numeric(38, 0);
  const LogicalType num38_6 = LogicalType::Numeric(38, 6);
  const LogicalType num18_2 = LogicalType::Numeric(18, 2);
  const LogicalType num38_2 = LogicalType::Numeric(38, 2);

  AggregateExecSpec sum_s0{sum_fn, false, {num38_0}, num38_0};
  AggregateExecSpec sum_s2{sum_fn, false, {num18_2}, num38_2};
  AggregateExecSpec avg_s0{avg_fn, false, {num38_0}, num38_6};
  AggregateExecSpec avg_s6{avg_fn, false, {num38_6}, num38_6};
  AggregateExecSpec avg_s0_exact{avg_fn, false, {num38_0}, num38_0};

  // 1. Sign crossings, cancellation to exact 0, and layout coverage (FLAT
  //    all-valid, FLAT nullable, FLAT all-NULL, sliced `row_indices`,
  //    DICTIONARY all-valid & nullable, CONSTANT non-null & NULL, and
  //    unparameterized `NUMERIC(0, 0)` return spec).
  {
    // `+5 + (-8) = -3`, `-5 + 8 = +3`, canceling to exact `0`.
    auto run_ungrouped_sum = [&](const std::vector<Int128>& vals,
                                 const AggregateExecSpec& spec) -> Value {
      Vector v(spec.arg_types[0], vals.size());
      for (size_t i = 0; i < vals.size(); ++i) {
        v.SetNumeric(i, vals[i]);
      }
      ScopedAggSlot st_batch(spec);
      ScopedAggSlot st_scalar(spec);
      const std::vector<const Vector*> args{&v};
      EXPECT_TRUE(spec.func
                      ->update_batch(spec, args, vals.size(), nullptr,
                                     vals.size(), nullptr, st_batch.ptr, 0,
                                     nullptr)
                      .ok());
      for (size_t i = 0; i < vals.size(); ++i) {
        EXPECT_TRUE(spec.func->update(spec, args, i, st_scalar.ptr).ok());
      }
      auto bv = spec.func->finalize(spec, st_batch.ptr);
      auto sv = spec.func->finalize(spec, st_scalar.ptr);
      EXPECT_TRUE(bv.ok() && sv.ok());
      ExpectValuesEqual(bv.value(), sv.value());
      return bv.value();
    };

    EXPECT_EQ(run_ungrouped_sum({5, -8}, sum_s2).GetNumeric(), Int128{-3});
    EXPECT_EQ(run_ungrouped_sum({-5, 8}, sum_s2).GetNumeric(), Int128{3});
    EXPECT_EQ(run_ungrouped_sum({12345, -12345}, sum_s2).GetNumeric(),
              Int128{0});
    EXPECT_EQ(run_ungrouped_sum({-kMaxAbs38, kMaxAbs38}, sum_s0).GetNumeric(),
              Int128{0});
    EXPECT_EQ(run_ungrouped_sum({kMaxAbs38}, sum_s0).GetNumeric(), kMaxAbs38);
    EXPECT_EQ(run_ungrouped_sum({-kMaxAbs38}, sum_s0).GetNumeric(), -kMaxAbs38);

    // Unparameterized `NUMERIC(0, 0)` must normalize to `NUMERIC(18, 6)` in
    // `FinalizeSumState` and `FinalizeNumericAvg`.
    const LogicalType raw_num{TypeId::NUMERIC};
    AggregateExecSpec raw_sum{sum_fn, false, {raw_num}, raw_num};
    AggregateExecSpec raw_avg{avg_fn, false, {raw_num}, raw_num};
    Vector v_raw(raw_num, 3);
    v_raw.SetNumeric(0, Int128{1000000});
    v_raw.SetNumeric(1, Int128{-3000000});
    v_raw.SetNumeric(2, Int128{5000000});
    {
      ScopedAggSlot st_sum(raw_sum);
      ScopedAggSlot st_avg(raw_avg);
      ASSERT_TRUE(sum_fn
                      ->update_batch(raw_sum, {&v_raw}, 3, nullptr, 3, nullptr,
                                     st_sum.ptr, 0, nullptr)
                      .ok());
      ASSERT_TRUE(avg_fn
                      ->update_batch(raw_avg, {&v_raw}, 3, nullptr, 3, nullptr,
                                     st_avg.ptr, 0, nullptr)
                      .ok());
      auto fs = sum_fn->finalize(raw_sum, st_sum.ptr);
      auto fa = avg_fn->finalize(raw_avg, st_avg.ptr);
      ASSERT_TRUE(fs.ok() && fa.ok());
      EXPECT_EQ(fs.value().Type(), LogicalType::Numeric(18, 6));
      EXPECT_EQ(fs.value().GetNumeric(), Int128{3000000});
      EXPECT_EQ(fa.value().Type(), LogicalType::Numeric(18, 6));
      EXPECT_EQ(fa.value().GetNumeric(), Int128{1000000});
    }

    // All-NULL FLAT and CONSTANT vectors must yield SQL NULL.
    Vector v_all_null(num18_2, 8);
    for (size_t i = 0; i < 8; ++i) {
      v_all_null.SetNull(i);
    }
    Vector v_const_null(Value::Null(num18_2));
    for (const Vector* nv : {&v_all_null, &v_const_null}) {
      ScopedAggSlot st_sum(sum_s2);
      ScopedAggSlot st_avg(avg_s0);
      ASSERT_TRUE(sum_fn
                      ->update_batch(sum_s2, {nv}, 8, nullptr, 8, nullptr,
                                     st_sum.ptr, 0, nullptr)
                      .ok());
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s0, {nv}, 8, nullptr, 8, nullptr,
                                     st_avg.ptr, 0, nullptr)
                      .ok());
      auto fs = sum_fn->finalize(sum_s2, st_sum.ptr);
      auto fa = avg_fn->finalize(avg_s0, st_avg.ptr);
      ASSERT_TRUE(fs.ok() && fa.ok());
      EXPECT_TRUE(fs.value().IsNull());
      EXPECT_TRUE(fa.value().IsNull());
    }

    // Grouped all-valid FLAT fast path (`row_indices == nullptr`, `all_valid`)
    // AND DICTIONARY all-valid + nullable parity vs scalar `update`.
    constexpr size_t kRows = 64;
    constexpr size_t kGroups = 4;
    Vector v_flat(num18_2, kRows);
    Vector v_nullable(num18_2, kRows);
    for (size_t i = 0; i < kRows; ++i) {
      const Int128 val = (i % 2 == 0) ? static_cast<Int128>(i * 101)
                                      : -static_cast<Int128>(i * 97 + 5);
      v_flat.SetNumeric(i, val);
      if (i % 5 == 0) {
        v_nullable.SetNull(i);
      } else {
        v_nullable.SetNumeric(i, val);
      }
    }
    SelectionVector dict_sel;
    dict_sel.indices.resize(kRows);
    for (size_t i = 0; i < kRows; ++i) {
      dict_sel.indices[i] = static_cast<uint32_t>((i * 7 + 1) % kRows);
    }
    Vector v_dict_valid(num18_2, 1);
    v_dict_valid.ReferenceAndSlice(v_flat, dict_sel, kRows);
    Vector v_dict_null(num18_2, 1);
    v_dict_null.ReferenceAndSlice(v_nullable, dict_sel, kRows);
    Vector v_const_val(Value::MakeNumeric(Int128{-4250}, 18, 2));

    AggregateExecSpec avg_s2{avg_fn, false, {num18_2}, num38_6};
    for (const AggregateExecSpec* spec : {&sum_s2, &avg_s2}) {
      for (const Vector* vec :
           {&v_flat, &v_nullable, &v_dict_valid, &v_dict_null, &v_const_val}) {
        // Grouped full-batch (`row_indices == nullptr`, hits FLAT fast path on
        // `v_flat`).
        std::vector<std::unique_ptr<ScopedAggSlot>> sc_slots;
        std::vector<std::unique_ptr<ScopedAggSlot>> ba_slots;
        for (size_t g = 0; g < kGroups; ++g) {
          sc_slots.push_back(std::make_unique<ScopedAggSlot>(*spec));
          ba_slots.push_back(std::make_unique<ScopedAggSlot>(*spec));
        }
        std::vector<uint8_t*> row_states(kRows);
        for (size_t i = 0; i < kRows; ++i) {
          const size_t g = i % kGroups;
          row_states[i] = ba_slots[g]->ptr;
          ASSERT_TRUE(
              spec->func->update(*spec, {vec}, i, sc_slots[g]->ptr).ok());
        }
        ASSERT_TRUE(spec->func
                        ->update_batch(*spec, {vec}, kRows, nullptr, kRows,
                                       row_states.data(), nullptr, 0, nullptr)
                        .ok());
        for (size_t g = 0; g < kGroups; ++g) {
          auto sv = spec->func->finalize(*spec, sc_slots[g]->ptr);
          auto bv = spec->func->finalize(*spec, ba_slots[g]->ptr);
          ASSERT_TRUE(sv.ok() && bv.ok());
          ExpectValuesEqual(bv.value(), sv.value());
        }
      }
    }
  }

  // 2. `SUM(NUMERIC)` overflow boundaries (`±10^38`), left-to-right
  //    non-associative overflow, signed `Int128` overflow (`2*(10^38-1)`), and
  //    non-mutation guarantee on ungrouped batch overflow.
  {
    // 2a. Ungrouped FLAT all-valid fast path: seed `+(10^38 - 1)`, then
    //     feed `[+1, -1]` -> MUST return `22003` AND preserve state at
    //     `+(10^38 - 1)`.
    ScopedAggSlot st_pos(sum_s0);
    Vector seed_pos(num38_0, 1);
    seed_pos.SetNumeric(0, kMaxAbs38);
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_s0, {&seed_pos}, 1, nullptr, 1, nullptr,
                                   st_pos.ptr, 0, nullptr)
                    .ok());

    Vector ov_pos(num38_0, 2);
    ov_pos.SetNumeric(0, Int128{1});
    ov_pos.SetNumeric(1, Int128{-1});
    Status s_ov = sum_fn->update_batch(sum_s0, {&ov_pos}, 2, nullptr, 2,
                                       nullptr, st_pos.ptr, 0, nullptr);
    EXPECT_FALSE(s_ov.ok());
    EXPECT_EQ(s_ov.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
    auto unchanged = sum_fn->finalize(sum_s0, st_pos.ptr);
    ASSERT_TRUE(unchanged.ok());
    EXPECT_EQ(unchanged.value().GetNumeric(), kMaxAbs38);

    // 2b. Ungrouped general nullable/sliced path: `-(10^38 - 1) + [NULL, -1]`
    //     -> MUST return `22003` AND leave state unchanged at `-(10^38 - 1)`.
    ScopedAggSlot st_neg(sum_s0);
    Vector seed_neg(num38_0, 1);
    seed_neg.SetNumeric(0, -kMaxAbs38);
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_s0, {&seed_neg}, 1, nullptr, 1, nullptr,
                                   st_neg.ptr, 0, nullptr)
                    .ok());

    Vector ov_neg_null(num38_0, 3);
    ov_neg_null.SetNull(0);
    ov_neg_null.SetNumeric(1, Int128{-1});
    ov_neg_null.SetNumeric(2, Int128{1});
    const uint32_t sel_idx[2] = {0, 1};
    Status s_neg_ov = sum_fn->update_batch(sum_s0, {&ov_neg_null}, 3, sel_idx,
                                           2, nullptr, st_neg.ptr, 0, nullptr);
    EXPECT_FALSE(s_neg_ov.ok());
    EXPECT_EQ(s_neg_ov.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
    auto unchanged_neg = sum_fn->finalize(sum_s0, st_neg.ptr);
    ASSERT_TRUE(unchanged_neg.ok());
    EXPECT_EQ(unchanged_neg.value().GetNumeric(), -kMaxAbs38);

    // 2c. Signed `Int128` overflow (`(10^38 - 1) + (10^38 - 1)` and negative
    //     counterpart) on both ungrouped and grouped FLAT fast paths.
    for (Int128 v : {kMaxAbs38, -kMaxAbs38}) {
      Vector pair_vec(num38_0, 2);
      pair_vec.SetNumeric(0, v);
      pair_vec.SetNumeric(1, v);

      ScopedAggSlot st_u(sum_s0);
      Status su = sum_fn->update_batch(sum_s0, {&pair_vec}, 2, nullptr, 2,
                                       nullptr, st_u.ptr, 0, nullptr);
      EXPECT_FALSE(su.ok());
      EXPECT_EQ(su.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
      // State was initially empty; on overflow it must remain empty (NULL).
      auto fu = sum_fn->finalize(sum_s0, st_u.ptr);
      ASSERT_TRUE(fu.ok());
      EXPECT_TRUE(fu.value().IsNull());

      ScopedAggSlot st_g(sum_s0);
      uint8_t* g_ptrs[2] = {st_g.ptr, st_g.ptr};
      Status sg = sum_fn->update_batch(sum_s0, {&pair_vec}, 2, nullptr, 2,
                                       g_ptrs, nullptr, 0, nullptr);
      EXPECT_FALSE(sg.ok());
      EXPECT_EQ(sg.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
    }

    // 2d. Opposite direction (no false overflow): seed `-1`, then
    //     `[+(10^38 - 1), +1]` -> exact `+(10^38 - 1)`.
    ScopedAggSlot st_ok(sum_s0);
    Vector n1(num38_0, 1);
    n1.SetNumeric(0, Int128{-1});
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_s0, {&n1}, 1, nullptr, 1, nullptr,
                                   st_ok.ptr, 0, nullptr)
                    .ok());
    Vector n2(num38_0, 2);
    n2.SetNumeric(0, kMaxAbs38);
    n2.SetNumeric(1, Int128{1});
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_s0, {&n2}, 2, nullptr, 2, nullptr,
                                   st_ok.ptr, 0, nullptr)
                    .ok());
    auto ok_fin = sum_fn->finalize(sum_s0, st_ok.ptr);
    ASSERT_TRUE(ok_fin.ok());
    EXPECT_EQ(ok_fin.value().GetNumeric(), kMaxAbs38);
  }

  // 3. `AVG(NUMERIC)` 256-bit two's-complement sums exceeding `±10^38` and
  //    crossing `±2^128`, exact `-2^128` carry boundary, and half-away-from-
  //    zero rounding (positive, negative, and `-0` canonicalization).
  {
    // 3a. 8 rows of `+(10^38 - 1)` and 8 rows of `-(10^38 - 1)` (intermediate
    //     magnitude > 2 * 2^128) with `scale = 0 -> out_scale = 0` exact avg.
    for (Int128 v : {kMaxAbs38, -kMaxAbs38}) {
      Vector v8(num38_0, 8);
      for (size_t i = 0; i < 8; ++i) {
        v8.SetNumeric(i, v);
      }
      ScopedAggSlot st_u(avg_s0_exact);
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s0_exact, {&v8}, 8, nullptr, 8,
                                     nullptr, st_u.ptr, 0, nullptr)
                      .ok());
      auto fu = avg_fn->finalize(avg_s0_exact, st_u.ptr);
      ASSERT_TRUE(fu.ok()) << fu.status().message();
      EXPECT_EQ(fu.value().GetNumeric(), v);
    }

    // 3b. Exact `-2^128` and `+2^128` 256-bit sums (`4 * ±2^126`), plus
    //     `-2^128 - 1` (`4 * (-2^126)` + `-1` -> avg with 5 rows) and
    //     cancellation back to `0` across `-2^128`.
    {
      Vector v_neg_2_128(num38_0, 4);
      Vector v_pos_2_128(num38_0, 4);
      for (size_t i = 0; i < 4; ++i) {
        v_neg_2_128.SetNumeric(i, -kTwoPow126);
        v_pos_2_128.SetNumeric(i, kTwoPow126);
      }
      ScopedAggSlot st_n(avg_s0_exact);
      ScopedAggSlot st_p(avg_s0_exact);
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s0_exact, {&v_neg_2_128}, 4, nullptr,
                                     4, nullptr, st_n.ptr, 0, nullptr)
                      .ok());
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s0_exact, {&v_pos_2_128}, 4, nullptr,
                                     4, nullptr, st_p.ptr, 0, nullptr)
                      .ok());
      auto fn = avg_fn->finalize(avg_s0_exact, st_n.ptr);
      auto fp = avg_fn->finalize(avg_s0_exact, st_p.ptr);
      ASSERT_TRUE(fn.ok() && fp.ok());
      EXPECT_EQ(fn.value().GetNumeric(), -kTwoPow126);
      EXPECT_EQ(fp.value().GetNumeric(), kTwoPow126);

      // Add `+2^128` onto `-2^128` state -> exact `0` over 8 rows.
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s0_exact, {&v_pos_2_128}, 4, nullptr,
                                     4, nullptr, st_n.ptr, 0, nullptr)
                      .ok());
      auto fz = avg_fn->finalize(avg_s0_exact, st_n.ptr);
      ASSERT_TRUE(fz.ok());
      EXPECT_EQ(fz.value().GetNumeric(), Int128{0});
    }

    // 3c. Half-away-from-zero rounding on positive/negative `NUMERIC(38, 6)`
    //     and `-0` canonicalization (`-1 / 10` rounds to `0`).
    {
      Vector v_pos_half(num38_6, 2);
      v_pos_half.SetNumeric(0, Int128{1});
      v_pos_half.SetNumeric(1, Int128{2});  // mean = 1.5 -> rounds to +2
      ScopedAggSlot st_ph(avg_s6);
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s6, {&v_pos_half}, 2, nullptr, 2,
                                     nullptr, st_ph.ptr, 0, nullptr)
                      .ok());
      auto fph = avg_fn->finalize(avg_s6, st_ph.ptr);
      ASSERT_TRUE(fph.ok());
      EXPECT_EQ(fph.value().GetNumeric(), Int128{2});

      Vector v_neg_half(num38_6, 2);
      v_neg_half.SetNumeric(0, Int128{-1});
      v_neg_half.SetNumeric(1, Int128{-2});  // mean = -1.5 -> rounds to -2
      ScopedAggSlot st_nh(avg_s6);
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s6, {&v_neg_half}, 2, nullptr, 2,
                                     nullptr, st_nh.ptr, 0, nullptr)
                      .ok());
      auto fnh = avg_fn->finalize(avg_s6, st_nh.ptr);
      ASSERT_TRUE(fnh.ok());
      EXPECT_EQ(fnh.value().GetNumeric(), Int128{-2});

      // `(-1 + 0*9) / 10 = -0.1` -> rounds to `0` (canonical non-negative zero).
      Vector v_tiny_neg(num38_6, 10);
      v_tiny_neg.SetNumeric(0, Int128{-1});
      for (size_t i = 1; i < 10; ++i) {
        v_tiny_neg.SetNumeric(i, Int128{0});
      }
      ScopedAggSlot st_tn(avg_s6);
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s6, {&v_tiny_neg}, 10, nullptr, 10,
                                     nullptr, st_tn.ptr, 0, nullptr)
                      .ok());
      auto ftn = avg_fn->finalize(avg_s6, st_tn.ptr);
      ASSERT_TRUE(ftn.ok());
      EXPECT_EQ(ftn.value().GetNumeric(), Int128{0});
    }

    // 3d. Large scale-up `NUMERIC(38, 0) -> NUMERIC(38, 6)` with sum > 10^38
    //     whose average fits in 32 integer digits (`sum = 10 * 10^31`? Use
    //     `8 * (10^31 - 1)`? Even better: `1000 * 10^30 + 500`? Use
    //     `100 * 10^31 = 10^33` -> `avg = 10^31.000000` fits in `NUMERIC(38,6)`
    //     and tests multi-digit decimal shift).
    {
      const Int128 kBig31 = static_cast<Int128>(pow10_u128(31));
      Vector v_shift(num38_0, 4);
      v_shift.SetNumeric(0, -kBig31);
      v_shift.SetNumeric(1, -kBig31);
      v_shift.SetNumeric(2, -kBig31);
      v_shift.SetNumeric(3, -kBig31 - Int128{2});  // mean = -(10^31 + 0.5)
      ScopedAggSlot st_sh(avg_s0);
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s0, {&v_shift}, 4, nullptr, 4, nullptr,
                                     st_sh.ptr, 0, nullptr)
                      .ok());
      auto fsh = avg_fn->finalize(avg_s0, st_sh.ptr);
      ASSERT_TRUE(fsh.ok()) << fsh.status().message();
      EXPECT_EQ(fsh.value().GetNumeric(),
                -(kBig31 * Int128{1000000} + Int128{500000}));
    }
  }

  // 4. Parallel `CombineSumBatch` & `CombineAvgBatch` (positive, negative,
  //    sign crossing, empty src/dst, `SUM` overflow, and `AVG` 256-bit
  //    combining across `-2^128`).
  {
    // 4a. `CombineSumBatch`: 5 groups covering empty src, empty dst, pos+neg
    //     sign crossing, exact cancellation to 0, and neg+neg.
    ScopedAggSlot s0(sum_s0), s1(sum_s0), s2(sum_s0), s3(sum_s0), s4(sum_s0);
    ScopedAggSlot d0(sum_s0), d1(sum_s0), d2(sum_s0), d3(sum_s0), d4(sum_s0);
    auto seed_sum = [&](ScopedAggSlot& slot, Int128 v) {
      Vector vec(num38_0, 1);
      vec.SetNumeric(0, v);
      ASSERT_TRUE(sum_fn->update(sum_s0, {&vec}, 0, slot.ptr).ok());
    };
    // g0: empty src + dst(77) -> 77
    seed_sum(d0, Int128{77});
    // g1: src(-55) + empty dst -> -55
    seed_sum(s1, Int128{-55});
    // g2: src(-80) + dst(+50) -> -30
    seed_sum(s2, Int128{-80});
    seed_sum(d2, Int128{50});
    // g3: src(+kMaxAbs38) + dst(-kMaxAbs38) -> 0
    seed_sum(s3, kMaxAbs38);
    seed_sum(d3, -kMaxAbs38);
    // g4: src(-100) + dst(-250) -> -350
    seed_sum(s4, Int128{-100});
    seed_sum(d4, Int128{-250});

    const uint8_t* srcs[5] = {s0.ptr, s1.ptr, s2.ptr, s3.ptr, s4.ptr};
    uint8_t* dsts[5] = {d0.ptr, d1.ptr, d2.ptr, d3.ptr, d4.ptr};
    ASSERT_TRUE(sum_fn->combine_batch(sum_s0, srcs, dsts, 5, 0, nullptr).ok());

    const Int128 expected_sums[5] = {77, -55, -30, 0, -350};
    for (size_t g = 0; g < 5; ++g) {
      auto fin = sum_fn->finalize(sum_s0, dsts[g]);
      ASSERT_TRUE(fin.ok());
      EXPECT_EQ(fin.value().GetNumeric(), expected_sums[g]) << "group " << g;
    }

    // `CombineSumBatch` overflow (`kMaxAbs38 + 1` -> `22003`).
    ScopedAggSlot ov_s(sum_s0), ov_d(sum_s0);
    seed_sum(ov_s, Int128{1});
    seed_sum(ov_d, kMaxAbs38);
    const uint8_t* ov_srcs[1] = {ov_s.ptr};
    uint8_t* ov_dsts[1] = {ov_d.ptr};
    Status comb_ov =
        sum_fn->combine_batch(sum_s0, ov_srcs, ov_dsts, 1, 0, nullptr);
    EXPECT_FALSE(comb_ov.ok());
    EXPECT_EQ(comb_ov.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    // 4b. `CombineAvgBatch`: combining partial 256-bit sums across `-2^128`
    //     and `±8*(10^38-1)`, plus empty src/dst.
    ScopedAggSlot as0(avg_s0_exact), as1(avg_s0_exact), as2(avg_s0_exact),
        as3(avg_s0_exact);
    ScopedAggSlot ad0(avg_s0_exact), ad1(avg_s0_exact), ad2(avg_s0_exact),
        ad3(avg_s0_exact);
    auto seed_avg_n = [&](ScopedAggSlot& slot, Int128 v, size_t n) {
      Vector vec(num38_0, n);
      for (size_t i = 0; i < n; ++i) {
        vec.SetNumeric(i, v);
      }
      ASSERT_TRUE(avg_fn
                      ->update_batch(avg_s0_exact, {&vec}, n, nullptr, n,
                                     nullptr, slot.ptr, 0, nullptr)
                      .ok());
    };
    // g0: empty src + dst(-99 x 1) -> -99
    seed_avg_n(ad0, Int128{-99}, 1);
    // g1: src(+42 x 2) + empty dst -> +42
    seed_avg_n(as1, Int128{42}, 2);
    // g2: src(-2^126 x 2) + dst(-2^126 x 2) -> sum == exact `-2^128`, avg == -2^126
    seed_avg_n(as2, -kTwoPow126, 2);
    seed_avg_n(ad2, -kTwoPow126, 2);
    // g3: src(-kMaxAbs38 x 6) + dst(+kMaxAbs38 x 2) -> sum == -4*kMaxAbs38,
    //     count == 8, avg == -kMaxAbs38 / 2 (rounds half-away-from-zero:
    //     `(10^38 - 1) / 2 = 4999...999.5` -> `5 * 10^37`).
    seed_avg_n(as3, -kMaxAbs38, 6);
    seed_avg_n(ad3, kMaxAbs38, 2);

    const uint8_t* asrcs[4] = {as0.ptr, as1.ptr, as2.ptr, as3.ptr};
    uint8_t* adsts[4] = {ad0.ptr, ad1.ptr, ad2.ptr, ad3.ptr};
    ASSERT_TRUE(
        avg_fn->combine_batch(avg_s0_exact, asrcs, adsts, 4, 0, nullptr).ok());

    const Int128 expected_avgs[4] = {
        Int128{-99},
        Int128{42},
        -kTwoPow126,
        -static_cast<Int128>(UInt128{5} * pow10_u128(37)),
    };
    for (size_t g = 0; g < 4; ++g) {
      auto fin = avg_fn->finalize(avg_s0_exact, adsts[g]);
      ASSERT_TRUE(fin.ok()) << fin.status().message();
      EXPECT_EQ(fin.value().GetNumeric(), expected_avgs[g]) << "group " << g;
    }
  }

  // 5. Spill `Serialize` / `Deserialize` round-trip parity for negative &
  //    >128-bit `AVG(NUMERIC)` states and negative/empty/boundary `SUM(NUMERIC)`.
  {
    // SUM round-trips: empty, negative, +kMaxAbs38, -kMaxAbs38.
    for (const std::optional<Int128>& val :
         {std::optional<Int128>{}, std::optional<Int128>{Int128{-987654321}},
          std::optional<Int128>{kMaxAbs38},
          std::optional<Int128>{-kMaxAbs38}}) {
      ScopedAggSlot orig(sum_s0);
      if (val.has_value()) {
        Vector v(num38_0, 1);
        v.SetNumeric(0, *val);
        ASSERT_TRUE(sum_fn->update(sum_s0, {&v}, 0, orig.ptr).ok());
      }
      std::string payload;
      ASSERT_TRUE(sum_fn->serialize(sum_s0, orig.ptr, &payload).ok());

      ScopedAggSlot restored(sum_s0);
      ASSERT_TRUE(sum_fn->deserialize(sum_s0, payload, restored.ptr).ok());
      auto f_orig = sum_fn->finalize(sum_s0, orig.ptr);
      auto f_rest = sum_fn->finalize(sum_s0, restored.ptr);
      ASSERT_TRUE(f_orig.ok() && f_rest.ok());
      ExpectValuesEqual(f_rest.value(), f_orig.value());

      // Truncated payload must fail cleanly.
      ScopedAggSlot bad(sum_s0);
      EXPECT_FALSE(sum_fn
                       ->deserialize(
                           sum_s0, std::string_view(payload.data(), 4), bad.ptr)
                       .ok());
    }

    // AVG round-trips: empty, exact `-2^128` sum, `-8 * (10^38 - 1)` sum,
    // `+8 * (10^38 - 1)` sum, plus further combining after deserialization.
    struct AvgCase {
      Int128 elem;
      size_t repeat;
    };
    for (const AvgCase& tc : {AvgCase{0, 0}, AvgCase{-kTwoPow126, 4},
                              AvgCase{-kMaxAbs38, 8}, AvgCase{kMaxAbs38, 8}}) {
      ScopedAggSlot orig(avg_s0_exact);
      if (tc.repeat > 0) {
        Vector v(num38_0, tc.repeat);
        for (size_t i = 0; i < tc.repeat; ++i) {
          v.SetNumeric(i, tc.elem);
        }
        ASSERT_TRUE(avg_fn
                        ->update_batch(avg_s0_exact, {&v}, tc.repeat, nullptr,
                                       tc.repeat, nullptr, orig.ptr, 0, nullptr)
                        .ok());
      }
      std::string payload;
      ASSERT_TRUE(avg_fn->serialize(avg_s0_exact, orig.ptr, &payload).ok());

      ScopedAggSlot restored(avg_s0_exact);
      ASSERT_TRUE(
          avg_fn->deserialize(avg_s0_exact, payload, restored.ptr).ok());
      auto f_orig = avg_fn->finalize(avg_s0_exact, orig.ptr);
      auto f_rest = avg_fn->finalize(avg_s0_exact, restored.ptr);
      ASSERT_TRUE(f_orig.ok() && f_rest.ok());
      ExpectValuesEqual(f_rest.value(), f_orig.value());

      // Combining a deserialized >128-bit negative state with itself must
      // preserve the exact average.
      if (tc.repeat > 0) {
        ScopedAggSlot doubled(avg_s0_exact);
        ASSERT_TRUE(
            avg_fn->deserialize(avg_s0_exact, payload, doubled.ptr).ok());
        ASSERT_TRUE(
            avg_fn->combine(avg_s0_exact, restored.ptr, doubled.ptr).ok());
        auto f_dbl = avg_fn->finalize(avg_s0_exact, doubled.ptr);
        ASSERT_TRUE(f_dbl.ok());
        ExpectValuesEqual(f_dbl.value(), f_orig.value());
      }

      // Truncated payload must fail cleanly.
      ScopedAggSlot bad(avg_s0_exact);
      EXPECT_FALSE(avg_fn
                       ->deserialize(avg_s0_exact,
                                     std::string_view(payload.data(), 8),
                                     bad.ptr)
                       .ok());
    }
  }
}

}  // namespace
}  // namespace rocksql
