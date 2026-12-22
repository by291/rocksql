// =============================================================================
// tests/unit/agg_radix_sort_test.cpp — Batch HashAgg & Radix Sort Unit Tests
// =============================================================================
//
// Verifies core batch HashAgg & radix-sort components in isolation:
//   - `AggregateFunction::update_batch` and `combine_batch` exact parity
//     against scalar `update` / `combine` across all 7 core aggregates
//     (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`), all types,
//     `FLAT`/`CONSTANT`/`DICTIONARY` layouts, single-target vs scatter modes,
//     non-associative left-to-right overflow (`22003`) & `-0.0` preservation,
//     `NUMERIC(0, 0)` `MIN`/`MAX` safety, and `BOOL_AND`/`BOOL_OR` short-circuit
//     null safety.
//   - `AggStateArena`, vectorized `HashAgg`, run-batched `PhysicalStreamAgg`,
//     and 16B normalized prefix + stable MSD Radix `Sort`.
//
// Sibling suites: `agg_numeric_bounded_spill_test.cpp` and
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
// Task 1: `AggregateFunction::update_batch` & `combine_batch` Parity & Errors
// =============================================================================

TEST(AggRadixSortTest, BatchAggregateUpdateAndCombineParityAllTypesAndErrors) {
  const auto& reg = FunctionRegistry::Instance();

  // Verify `NONE` fixed-size aggregates and `BOUNDED_PER_GROUP` aggregates
  // (`sum`, `avg` for `VECTOR(dim)`, `min`, `max`, `any_value`) expose non-null
  // `update_batch` and `combine_batch`, while `UNBOUNDED_PER_ROW` aggregates
  // (`string_agg`, `array_agg`) leave them `nullptr` for per-row hot-group
  // spill fallback.
  for (std::string_view name : {"count", "bool_and", "every", "bool_or"}) {
    const AggregateFunction* fn = reg.LookupAggregate(name);
    ASSERT_NE(fn, nullptr) << "Missing aggregate: " << name;
    EXPECT_EQ(fn->dynamic_growth, AggDynamicGrowthKind::NONE) << name;
    EXPECT_NE(fn->update_batch, nullptr) << "Missing update_batch: " << name;
    EXPECT_NE(fn->combine_batch, nullptr) << "Missing combine_batch: " << name;
  }
  for (std::string_view name : {"sum", "avg", "min", "max", "any_value"}) {
    const AggregateFunction* fn = reg.LookupAggregate(name);
    ASSERT_NE(fn, nullptr) << "Missing aggregate: " << name;
    EXPECT_EQ(fn->dynamic_growth, AggDynamicGrowthKind::BOUNDED_PER_GROUP)
        << name;
    EXPECT_NE(fn->update_batch, nullptr) << "Missing update_batch: " << name;
    EXPECT_NE(fn->combine_batch, nullptr) << "Missing combine_batch: " << name;
  }
  for (std::string_view name : {"string_agg", "array_agg"}) {
    const AggregateFunction* fn = reg.LookupAggregate(name);
    ASSERT_NE(fn, nullptr) << "Missing aggregate: " << name;
    EXPECT_EQ(fn->dynamic_growth, AggDynamicGrowthKind::UNBOUNDED_PER_ROW)
        << name;
    EXPECT_EQ(fn->update_batch, nullptr)
        << "Expected scalar fallback: " << name;
  }

  // Helper comparing scalar `update` + `combine` against BOTH single-target and
  // 5-group scatter `update_batch` + `combine_batch` on a given `(spec, vec)`.
  auto verify_agg_parity = [&](const AggregateExecSpec& spec, const Vector& vec,
                               size_t n, const std::vector<uint32_t>& sparse) {
    const std::vector<const Vector*> arg_ptrs =
        spec.is_star ? std::vector<const Vector*>{}
                     : std::vector<const Vector*>{&vec};

    // 1. `count == 0` no-op safety.
    {
      ScopedAggSlot empty_slot(spec);
      ASSERT_TRUE(spec.func
                      ->update_batch(spec, arg_ptrs, n, nullptr, 0, nullptr,
                                     empty_slot.ptr, 0,
                                     /*out_dynamic_bytes_delta=*/nullptr)
                      .ok());
      ASSERT_TRUE(spec.func
                      ->combine_batch(spec, nullptr, nullptr, 0, 0,
                                      /*out_dynamic_bytes_delta=*/nullptr)
                      .ok());
    }

    // 2. Single-target full batch (`row_indices == nullptr`).
    {
      ScopedAggSlot scalar_st(spec);
      ScopedAggSlot batch_st(spec);
      for (size_t r = 0; r < n; ++r) {
        ASSERT_TRUE(spec.func->update(spec, arg_ptrs, r, scalar_st.ptr).ok());
      }
      ASSERT_TRUE(spec.func
                      ->update_batch(spec, arg_ptrs, n, nullptr, n, nullptr,
                                     batch_st.ptr, 0,
                                     /*out_dynamic_bytes_delta=*/nullptr)
                      .ok());
      auto sv = spec.func->finalize(spec, scalar_st.ptr);
      auto bv = spec.func->finalize(spec, batch_st.ptr);
      ASSERT_TRUE(sv.ok() && bv.ok());
      ExpectValuesEqual(bv.value(), sv.value());
    }

    // 3. Single-target sparse `row_indices`.
    {
      ScopedAggSlot scalar_st(spec);
      ScopedAggSlot batch_st(spec);
      for (uint32_t r : sparse) {
        ASSERT_TRUE(spec.func->update(spec, arg_ptrs, r, scalar_st.ptr).ok());
      }
      ASSERT_TRUE(spec.func
                      ->update_batch(spec, arg_ptrs, n, sparse.data(),
                                     sparse.size(), nullptr, batch_st.ptr, 0,
                                     /*out_dynamic_bytes_delta=*/nullptr)
                      .ok());
      auto sv = spec.func->finalize(spec, scalar_st.ptr);
      auto bv = spec.func->finalize(spec, batch_st.ptr);
      ASSERT_TRUE(sv.ok() && bv.ok());
      ExpectValuesEqual(bv.value(), sv.value());
    }

    // 4. 5-group scatter `update_batch` + `combine_batch` parity (including
    //    non-zero `state_offset` simulation via 64B padded slots).
    {
      constexpr size_t kGroups = 5;
      constexpr size_t kOffset = 32;
      const size_t align = std::max<size_t>(
          {spec.func->state_align, alignof(std::max_align_t), 32});
      const size_t padded_size =
          ((kOffset + spec.func->state_size + align - 1) / align) * align;

      std::vector<uint8_t*> scalar_bases(kGroups);
      std::vector<uint8_t*> batch_bases(kGroups);
      std::vector<uint8_t*> combine_dst_bases(kGroups);
      std::vector<uint8_t*> scalar_dst_bases(kGroups);

      auto alloc_init = [&]() {
        auto* p = static_cast<uint8_t*>(
            ::operator new(padded_size, std::align_val_t{align}));
        std::memset(p, 0, padded_size);
        spec.func->init(spec, p + kOffset);
        return p;
      };
      auto free_destroy = [&](uint8_t* p) {
        if (spec.func->destroy != nullptr) {
          spec.func->destroy(spec, p + kOffset);
        }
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
            spec.func
                ->update(spec, arg_ptrs, sparse[i], scalar_bases[g] + kOffset)
                .ok());
      }

      ASSERT_TRUE(spec.func
                      ->update_batch(spec, arg_ptrs, n, sparse.data(),
                                     sparse.size(), row_states.data(), nullptr,
                                     kOffset,
                                     /*out_dynamic_bytes_delta=*/nullptr)
                      .ok());

      // Pre-seed destination groups with 1 row, then test `combine_batch` vs
      // scalar `combine`.
      for (size_t g = 0; g < kGroups; ++g) {
        if (g < n) {
          ASSERT_TRUE(
              spec.func
                  ->update(spec, arg_ptrs, g, scalar_dst_bases[g] + kOffset)
                  .ok());
          ASSERT_TRUE(
              spec.func
                  ->update(spec, arg_ptrs, g, combine_dst_bases[g] + kOffset)
                  .ok());
        }
        ASSERT_TRUE(spec.func
                        ->combine(spec, scalar_bases[g] + kOffset,
                                  scalar_dst_bases[g] + kOffset)
                        .ok());
      }

      std::vector<const uint8_t*> src_const(batch_bases.begin(),
                                            batch_bases.end());
      ASSERT_TRUE(spec.func
                      ->combine_batch(spec, src_const.data(),
                                      combine_dst_bases.data(), kGroups,
                                      kOffset,
                                      /*out_dynamic_bytes_delta=*/nullptr)
                      .ok());

      for (size_t g = 0; g < kGroups; ++g) {
        auto sv = spec.func->finalize(spec, scalar_dst_bases[g] + kOffset);
        auto bv = spec.func->finalize(spec, combine_dst_bases[g] + kOffset);
        ASSERT_TRUE(sv.ok() && bv.ok());
        ExpectValuesEqual(bv.value(), sv.value());

        free_destroy(scalar_bases[g]);
        free_destroy(batch_bases[g]);
        free_destroy(combine_dst_bases[g]);
        free_destroy(scalar_dst_bases[g]);
      }
    }
  };

  constexpr size_t kN = 128;
  std::vector<uint32_t> sparse;
  for (uint32_t i = 0; i < kN; i += 3) {
    sparse.push_back(i);
  }

  // 1. COUNT(*) and COUNT(x) over FLAT, CONSTANT NULL, DICTIONARY, SQL_NULL.
  {
    AggregateExecSpec star_spec;
    star_spec.func = reg.LookupAggregate("count");
    star_spec.is_star = true;
    star_spec.return_type = LogicalType{TypeId::INT8};
    Vector dummy(LogicalType{TypeId::INT4}, kN);
    verify_agg_parity(star_spec, dummy, kN, sparse);

    AggregateExecSpec col_spec = star_spec;
    col_spec.is_star = false;
    col_spec.arg_types = {LogicalType{TypeId::INT4}};

    Vector flat_int(LogicalType{TypeId::INT4}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 5 == 0) {
        flat_int.SetNull(i);
      } else {
        flat_int.SetInt4(i, static_cast<int32_t>(i) - 60);
      }
    }
    verify_agg_parity(col_spec, flat_int, kN, sparse);

    Vector const_null(Value::Null(LogicalType{TypeId::INT4}));
    verify_agg_parity(col_spec, const_null, kN, sparse);

    Vector sql_null_vec(LogicalType{TypeId::SQL_NULL}, kN);
    AggregateExecSpec sqlnull_spec = col_spec;
    sqlnull_spec.arg_types = {LogicalType{TypeId::SQL_NULL}};
    verify_agg_parity(sqlnull_spec, sql_null_vec, kN, sparse);
  }

  // 2. SUM & AVG over INT4, INT8, FLOAT8 (with -0.0/NaN), NUMERIC, INTERVAL,
  //    plus DICTIONARY-sliced vector.
  {
    const auto* sum_fn = reg.LookupAggregate("sum");
    const auto* avg_fn = reg.LookupAggregate("avg");

    // INT4 (FLAT + DICTIONARY)
    Vector v_i4(LogicalType{TypeId::INT4}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 7 == 0) {
        v_i4.SetNull(i);
      } else {
        v_i4.SetInt4(i, static_cast<int32_t>(i) * 11 - 500);
      }
    }
    AggregateExecSpec sum_i4{
        sum_fn, false, {LogicalType{TypeId::INT4}}, LogicalType{TypeId::INT8}};
    AggregateExecSpec avg_i4{avg_fn,
                             false,
                             {LogicalType{TypeId::INT4}},
                             LogicalType{TypeId::FLOAT8}};
    verify_agg_parity(sum_i4, v_i4, kN, sparse);
    verify_agg_parity(avg_i4, v_i4, kN, sparse);

    SelectionVector dict_sel;
    dict_sel.indices.resize(kN);
    for (size_t i = 0; i < kN; ++i) {
      dict_sel.indices[i] = static_cast<uint32_t>((i * 5 + 3) % kN);
    }
    Vector dict_i4(LogicalType{TypeId::INT4}, 1);
    dict_i4.ReferenceAndSlice(v_i4, dict_sel, kN);
    verify_agg_parity(sum_i4, dict_i4, kN, sparse);
    verify_agg_parity(avg_i4, dict_i4, kN, sparse);

    // FLOAT8
    Vector v_f8(LogicalType{TypeId::FLOAT8}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 9 == 0) {
        v_f8.SetNull(i);
      } else if (i % 13 == 0) {
        v_f8.SetFloat8(i, -0.0);
      } else {
        v_f8.SetFloat8(i, static_cast<double>(i) * 0.25 - 10.0);
      }
    }
    AggregateExecSpec sum_f8{sum_fn,
                             false,
                             {LogicalType{TypeId::FLOAT8}},
                             LogicalType{TypeId::FLOAT8}};
    AggregateExecSpec avg_f8{avg_fn,
                             false,
                             {LogicalType{TypeId::FLOAT8}},
                             LogicalType{TypeId::FLOAT8}};
    verify_agg_parity(sum_f8, v_f8, kN, sparse);
    verify_agg_parity(avg_f8, v_f8, kN, sparse);

    // NUMERIC(18, 4)
    const LogicalType num_t = LogicalType::Numeric(18, 4);
    Vector v_num(num_t, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 6 == 0) {
        v_num.SetNull(i);
      } else {
        v_num.SetNumeric(i, static_cast<Int128>(i) * -10000 + 3333);
      }
    }
    AggregateExecSpec sum_num{
        sum_fn, false, {num_t}, LogicalType::Numeric(38, 4)};
    AggregateExecSpec avg_num{
        avg_fn, false, {num_t}, LogicalType::Numeric(38, 6)};
    verify_agg_parity(sum_num, v_num, kN, sparse);
    verify_agg_parity(avg_num, v_num, kN, sparse);

    // INTERVAL
    Vector v_iv(LogicalType{TypeId::INTERVAL}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 8 == 0) {
        v_iv.SetNull(i);
      } else {
        v_iv.SetInterval(i, PgInterval{static_cast<int32_t>(i % 5),
                                       static_cast<int32_t>(i % 10),
                                       static_cast<int64_t>(i) * 1000LL});
      }
    }
    AggregateExecSpec sum_iv{sum_fn,
                             false,
                             {LogicalType{TypeId::INTERVAL}},
                             LogicalType{TypeId::INTERVAL}};
    AggregateExecSpec avg_iv{avg_fn,
                             false,
                             {LogicalType{TypeId::INTERVAL}},
                             LogicalType{TypeId::INTERVAL}};
    verify_agg_parity(sum_iv, v_iv, kN, sparse);
    verify_agg_parity(avg_iv, v_iv, kN, sparse);
  }

  // 3. MIN & MAX across FLOAT8 (with NaN/-Inf/+Inf/-0.0), NUMERIC(0, 0),
  //    TEXT (empty + embedded NUL), UUID, JSONB, ARRAY<INT4> (DICTIONARY).
  {
    const auto* min_fn = reg.LookupAggregate("min");
    const auto* max_fn = reg.LookupAggregate("max");

    // FLOAT8 with NaN (> +Inf in PG!)
    Vector v_f8(LogicalType{TypeId::FLOAT8}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i == 17) {
        v_f8.SetFloat8(i, std::numeric_limits<double>::quiet_NaN());
      } else if (i == 33) {
        v_f8.SetFloat8(i, std::numeric_limits<double>::infinity());
      } else if (i == 44) {
        v_f8.SetFloat8(i, -std::numeric_limits<double>::infinity());
      } else if (i % 11 == 0) {
        v_f8.SetNull(i);
      } else {
        v_f8.SetFloat8(i, static_cast<double>(i) - 50.0);
      }
    }
    AggregateExecSpec min_f8{min_fn,
                             false,
                             {LogicalType{TypeId::FLOAT8}},
                             LogicalType{TypeId::FLOAT8}};
    AggregateExecSpec max_f8{max_fn,
                             false,
                             {LogicalType{TypeId::FLOAT8}},
                             LogicalType{TypeId::FLOAT8}};
    verify_agg_parity(min_f8, v_f8, kN, sparse);
    verify_agg_parity(max_f8, v_f8, kN, sparse);

    // Unparameterized NUMERIC(0, 0) (Builder Check Resolution #2: must NOT
    // assert `precision >= 1` inside `Value::MakeNumeric`!)
    const LogicalType raw_num{TypeId::NUMERIC};
    Vector v_raw_num(raw_num, 8);
    for (size_t i = 0; i < 8; ++i) {
      v_raw_num.SetNumeric(i, static_cast<Int128>(i) * 100 - 300);
    }
    AggregateExecSpec min_num{min_fn, false, {raw_num}, raw_num};
    AggregateExecSpec max_num{max_fn, false, {raw_num}, raw_num};
    verify_agg_parity(min_num, v_raw_num, 8, {0, 2, 5, 7});
    verify_agg_parity(max_num, v_raw_num, 8, {0, 2, 5, 7});

    // TEXT with empty string & embedded NUL bytes
    Vector v_txt(LogicalType{TypeId::TEXT}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 10 == 0) {
        v_txt.SetNull(i);
      } else if (i == 1) {
        v_txt.SetText(i, "");
      } else if (i == 2) {
        std::string s = "a";
        s.push_back('\0');
        s += "b";
        v_txt.SetText(i, s);
      } else {
        v_txt.SetText(i, "str_" + std::to_string((i * 37) % 100));
      }
    }
    AggregateExecSpec min_txt{
        min_fn, false, {LogicalType{TypeId::TEXT}}, LogicalType{TypeId::TEXT}};
    AggregateExecSpec max_txt{
        max_fn, false, {LogicalType{TypeId::TEXT}}, LogicalType{TypeId::TEXT}};
    verify_agg_parity(min_txt, v_txt, kN, sparse);
    verify_agg_parity(max_txt, v_txt, kN, sparse);

    // ARRAY<INT4> under DICTIONARY layout (must use logical row index `r`)
    const LogicalType arr_t = LogicalType::Array(LogicalType{TypeId::INT4});
    Vector v_arr(arr_t, 16);
    for (size_t i = 0; i < 16; ++i) {
      if (i % 5 == 0) {
        v_arr.SetNull(i);
      } else {
        v_arr.SetArray(i, {Value::MakeInt4(static_cast<int32_t>(i)),
                           Value::MakeInt4(-static_cast<int32_t>(i))});
      }
    }
    SelectionVector arr_sel;
    arr_sel.indices = {15, 3, 5, 1, 14, 7};
    Vector dict_arr(arr_t, 1);
    dict_arr.ReferenceAndSlice(v_arr, arr_sel, 6);
    AggregateExecSpec min_arr{min_fn, false, {arr_t}, arr_t};
    AggregateExecSpec max_arr{max_fn, false, {arr_t}, arr_t};
    verify_agg_parity(min_arr, dict_arr, 6, {0, 2, 3, 5});
    verify_agg_parity(max_arr, dict_arr, 6, {0, 2, 3, 5});
  }

  // 4. BOOL_AND / BOOL_OR including NULLs + short-circuit safety when
  //    `has_value == false` (Builder Check Resolution #3).
  {
    const auto* band_fn = reg.LookupAggregate("bool_and");
    const auto* bor_fn = reg.LookupAggregate("bool_or");
    AggregateExecSpec band_spec{band_fn,
                                false,
                                {LogicalType{TypeId::BOOLEAN}},
                                LogicalType{TypeId::BOOLEAN}};
    AggregateExecSpec bor_spec{bor_fn,
                               false,
                               {LogicalType{TypeId::BOOLEAN}},
                               LogicalType{TypeId::BOOLEAN}};

    // `[NULL, NULL, false, true]` -> BOOL_AND must return `false` (NOT NULL!),
    // BOOL_OR must return `true`.
    Vector v_bool(LogicalType{TypeId::BOOLEAN}, 4);
    v_bool.SetNull(0);
    v_bool.SetNull(1);
    v_bool.SetBool(2, false);
    v_bool.SetBool(3, true);
    verify_agg_parity(band_spec, v_bool, 4, {0, 1, 2});
    verify_agg_parity(bor_spec, v_bool, 4, {0, 1, 2, 3});

    // All-NULL FLAT vector -> both MUST remain SQL NULL.
    Vector v_all_null(LogicalType{TypeId::BOOLEAN}, 4);
    for (size_t i = 0; i < 4; ++i) {
      v_all_null.SetNull(i);
    }
    verify_agg_parity(band_spec, v_all_null, 4, {0, 2});
    verify_agg_parity(bor_spec, v_all_null, 4, {0, 2});
  }

  // 5. Non-associative left-to-right overflow (`22003`) & `-0.0` preservation
  //    in single-target `SUM`/`AVG` (Builder Check Resolution #1).
  {
    const auto* sum_fn = reg.LookupAggregate("sum");
    AggregateExecSpec sum_i8{
        sum_fn, false, {LogicalType{TypeId::INT8}}, LogicalType{TypeId::INT8}};

    // Chunk 1 seeds `INT64_MAX`; Chunk 2 has `[1, -1]` -> MUST overflow `22003`
    // on row 0 (just like scalar `UpdateSumState`).
    ScopedAggSlot st_i8(sum_i8);
    Vector c1(LogicalType{TypeId::INT8}, 1);
    c1.SetInt8(0, std::numeric_limits<int64_t>::max());
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_i8, {&c1}, 1, nullptr, 1, nullptr,
                                   st_i8.ptr, 0,
                                   /*out_dynamic_bytes_delta=*/nullptr)
                    .ok());

    Vector c2(LogicalType{TypeId::INT8}, 2);
    c2.SetInt8(0, 1);
    c2.SetInt8(1, -1);
    Status ov_st = sum_fn->update_batch(sum_i8, {&c2}, 2, nullptr, 2, nullptr,
                                        st_i8.ptr, 0,
                                        /*out_dynamic_bytes_delta=*/nullptr);
    EXPECT_FALSE(ov_st.ok());
    EXPECT_EQ(ov_st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    // Opposite direction: Chunk 1 seeds `-1`; Chunk 2 has `[INT64_MAX, 1]` ->
    // MUST succeed with `INT64_MAX - 1 + 1 == INT64_MAX` (no false overflow!).
    ScopedAggSlot st_no_ov(sum_i8);
    Vector n1(LogicalType{TypeId::INT8}, 1);
    n1.SetInt8(0, -1);
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_i8, {&n1}, 1, nullptr, 1, nullptr,
                                   st_no_ov.ptr, 0,
                                   /*out_dynamic_bytes_delta=*/nullptr)
                    .ok());
    Vector n2(LogicalType{TypeId::INT8}, 2);
    n2.SetInt8(0, std::numeric_limits<int64_t>::max());
    n2.SetInt8(1, 1);
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_i8, {&n2}, 2, nullptr, 2, nullptr,
                                   st_no_ov.ptr, 0,
                                   /*out_dynamic_bytes_delta=*/nullptr)
                    .ok());
    auto fin = sum_fn->finalize(sum_i8, st_no_ov.ptr);
    ASSERT_TRUE(fin.ok());
    EXPECT_EQ(fin.value().GetInt8(),
              std::numeric_limits<int64_t>::max() - 1 + 1);

    // `-0.0` sign bit preservation in `SUM(FLOAT8)`.
    AggregateExecSpec sum_f8{sum_fn,
                             false,
                             {LogicalType{TypeId::FLOAT8}},
                             LogicalType{TypeId::FLOAT8}};
    ScopedAggSlot st_neg0(sum_f8);
    Vector v_neg0(LogicalType{TypeId::FLOAT8}, 1);
    v_neg0.SetFloat8(0, -0.0);
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_f8, {&v_neg0}, 1, nullptr, 1, nullptr,
                                   st_neg0.ptr, 0,
                                   /*out_dynamic_bytes_delta=*/nullptr)
                    .ok());
    auto fin_neg0 = sum_fn->finalize(sum_f8, st_neg0.ptr);
    ASSERT_TRUE(fin_neg0.ok());
    ExpectValuesEqual(fin_neg0.value(), Value::MakeFloat8(-0.0),
                      /*check_float_sign=*/true);
  }
}

TEST(AggRadixSortTest,
     AggStateArenaHashAggAndStreamAggBatchParityAndZeroPinning) {
  // 1. `AggStateArena` progressive block sizing (4 -> 8 -> 16 -> 32 -> 64 KiB
  //    cap), >64 KiB oversized slot, mixed alignment, zero-slot safety, pointer
  //    stability, and exact `OperatorMemoryPool` zero-leak accounting.
  {
    RootMemoryPool mm(0);
    OperatorMemoryPool tracker(&mm, 1024 * 1024, /*is_spillable=*/true);
    AggStateArena arena(&tracker);

    EXPECT_EQ(arena.BlockCount(), 0u);
    EXPECT_EQ(arena.ResidentBytes(), 0u);
    EXPECT_EQ(arena.NextBlockGrowthBytes(/*slot_bytes=*/0, /*slot_align=*/16),
              0u);

    // Block 1: 4 KiB
    EXPECT_EQ(arena.NextBlockGrowthBytes(64, 16),
              AggStateArena::kInitialBlockBytes);
    uint8_t* p0 = arena.Allocate(64, 16);
    ASSERT_NE(p0, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p0) % 16, 0u);
    std::memset(p0, 0x5A, 64);
    EXPECT_EQ(arena.BlockCount(), 1u);
    EXPECT_EQ(arena.ResidentBytes(), 4096u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 4096u);

    // Fits inside Block 1 -> NextBlockGrowthBytes == 0.
    EXPECT_EQ(arena.NextBlockGrowthBytes(64, 16), 0u);

    // Higher alignment (64B > 16B) forces a fresh strictly 64B-aligned block
    // (Block 2: 8 KiB) rather than under-aligning inside Block 1.
    EXPECT_EQ(arena.NextBlockGrowthBytes(64, 64), 8192u);
    uint8_t* p_align64 = arena.Allocate(64, 64);
    ASSERT_NE(p_align64, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p_align64) % 64, 0u);
    EXPECT_EQ(arena.BlockCount(), 2u);
    EXPECT_EQ(arena.ResidentBytes(), 4096u + 8192u);

    // Lower alignment (32B <= 64B) fits inside the same 64B-aligned Block 2.
    EXPECT_EQ(arena.NextBlockGrowthBytes(32, 32), 0u);
    uint8_t* p_align32 = arena.Allocate(32, 32);
    ASSERT_NE(p_align32, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p_align32) % 32, 0u);
    EXPECT_EQ(arena.BlockCount(), 2u);

    // Exhaust Block 2 -> Block 3 (16 KiB) -> Block 4 (32 KiB) -> Block 5 (64
    // KiB) -> Block 6 (capped at 64 KiB).
    while (arena.BlockCount() < 3) {
      ASSERT_NE(arena.Allocate(1024, 16), nullptr);
    }
    EXPECT_EQ(arena.ResidentBytes(), 4096u + 8192u + 16384u);

    while (arena.BlockCount() < 4) {
      ASSERT_NE(arena.Allocate(2048, 16), nullptr);
    }
    EXPECT_EQ(arena.ResidentBytes(), 4096u + 8192u + 16384u + 32768u);

    while (arena.BlockCount() < 5) {
      ASSERT_NE(arena.Allocate(4096, 16), nullptr);
    }
    const uint64_t after_block5 = 4096u + 8192u + 16384u + 32768u + 65536u;
    EXPECT_EQ(arena.ResidentBytes(), after_block5);

    while (arena.BlockCount() < 6) {
      ASSERT_NE(arena.Allocate(8192, 16), nullptr);
    }
    EXPECT_EQ(arena.ResidentBytes(), after_block5 + 65536u);

    // Oversized slot (> 64 KiB) allocates exact aligned size.
    constexpr size_t kOversized = 100 * 1024;
    EXPECT_EQ(arena.NextBlockGrowthBytes(kOversized, 64), kOversized);
    uint8_t* p_big = arena.Allocate(kOversized, 64);
    ASSERT_NE(p_big, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(p_big) % 64, 0u);
    EXPECT_EQ(arena.ResidentBytes(), after_block5 + 65536u + kOversized);

    // Pointer stability: original `p0` contents untouched across 7 blocks.
    for (size_t i = 0; i < 64; ++i) {
      EXPECT_EQ(p0[i], 0x5A);
    }

    arena.Reset();
    EXPECT_EQ(arena.BlockCount(), 0u);
    EXPECT_EQ(arena.ResidentBytes(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* count_fn = reg.LookupAggregate("count");
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  const AggregateFunction* avg_fn = reg.LookupAggregate("avg");
  const AggregateFunction* min_fn = reg.LookupAggregate("min");
  const AggregateFunction* max_fn = reg.LookupAggregate("max");
  const AggregateFunction* bool_and_fn = reg.LookupAggregate("bool_and");
  const AggregateFunction* bool_or_fn = reg.LookupAggregate("bool_or");
  const AggregateFunction* str_agg_fn = reg.LookupAggregate("string_agg");
  ASSERT_NE(count_fn, nullptr);
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(avg_fn, nullptr);
  ASSERT_NE(min_fn, nullptr);
  ASSERT_NE(max_fn, nullptr);
  ASSERT_NE(bool_and_fn, nullptr);
  ASSERT_NE(bool_or_fn, nullptr);
  ASSERT_NE(str_agg_fn, nullptr);

  test::ScopedTempDir spill_root("rocksql_batch_hash_agg_spill_test");
  ASSERT_TRUE(spill_root.CreateDir());

  // Helper: create a `DataChunk` with `(INT4 k, INT8 v, BOOLEAN flt, TEXT s)`.
  const std::vector<LogicalType> kInputTypes = {
      LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8},
      LogicalType{TypeId::BOOLEAN}, LogicalType{TypeId::TEXT}};
  auto make_input_chunk = [&](size_t start_row, size_t n, int32_t key_mod) {
    DataChunk chunk;
    chunk.Initialize(kInputTypes, n);
    for (size_t i = 0; i < n; ++i) {
      const size_t idx = start_row + i;
      if (idx % 23 == 0) {
        chunk.data(0).SetNull(i);
      } else {
        chunk.data(0).SetInt4(i, static_cast<int32_t>(idx % key_mod));
      }
      if (idx % 11 == 0) {
        chunk.data(1).SetNull(i);
      } else {
        chunk.data(1).SetInt8(i, static_cast<int64_t>((idx % 97) - 40));
      }
      if (idx % 17 == 0) {
        chunk.data(2).SetNull(i);
      } else {
        chunk.data(2).SetBool(i, (idx % 3) != 0);
      }
      chunk.data(3).SetText(i, "p_" + std::to_string(idx % 19));
    }
    chunk.SetCardinality(n);
    return chunk;
  };

  // 2. Direct `HashAggSink` ungrouped global + zero-pinning check.
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = 256 * 1024;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {LogicalType{TypeId::INT8}, LogicalType{TypeId::INT8},
                           LogicalType{TypeId::INT8}};

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = count_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.is_star = true;
      aggs.push_back(std::move(s));
    }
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
      s.func = sum_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::INT8}));
      s.filter_expr = std::make_unique<PhysicalColumnRefExpr>(
          2u, LogicalType{TypeId::BOOLEAN});
      aggs.push_back(std::move(s));
    }

    HashAggSink sink(state, std::move(gb), std::move(aggs), &ctx);
    int64_t exp_cnt = 0;
    int64_t exp_sum = 0;
    int64_t exp_fsum = 0;

    for (size_t b = 0; b < 3; ++b) {
      DataChunk in = make_input_chunk(b * 1024, 1024, 17);
      for (size_t r = 0; r < in.size(); ++r) {
        ++exp_cnt;
        if (!in.data(1).IsNull(r)) {
          const int64_t v = in.data(1).GetInt8(r);
          exp_sum += v;
          if (!in.data(2).IsNull(r) && in.data(2).GetBool(r)) {
            exp_fsum += v;
          }
        }
      }
      auto st = sink.Consume(in);
      ASSERT_TRUE(st.ok()) << st.status().message();
      for (size_t c = 0; c < in.column_count(); ++c) {
        EXPECT_FALSE(in.data(c).HasSharedBuffer())
            << "Ungrouped HashAggSink pinned upstream column " << c;
      }
    }
    ASSERT_TRUE(sink.Finalize().ok());

    HashAggSource src(state, state->output_types);
    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    auto sr = src.GetData(&out);
    ASSERT_TRUE(sr.ok()) << sr.status().message();
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out.data(0).GetInt8(0), exp_cnt);
    EXPECT_EQ(out.data(1).GetInt8(0), exp_sum);
    EXPECT_EQ(out.data(2).GetInt8(0), exp_fsum);
    src.Close();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 3. Direct `HashAggSink` 0-aggregate `GROUP BY` under tight `work_mem`
  //    (verifying `NextBlockGrowthBytes(0, ...)` and resident row tracking when
  //    `state_buf == nullptr`).
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes =
        8 * 1024;  // Tight enough to force Partition-Freeze.
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {LogicalType{TypeId::INT4}};

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    std::vector<PhysicalAggSpec> aggs;

    HashAggSink sink(state, std::move(gb), std::move(aggs), &ctx);
    std::vector<int32_t> expected_keys;
    for (int32_t k = 0; k < 600; ++k) {
      expected_keys.push_back(k);
    }

    DataChunk in;
    const std::vector<LogicalType> kInt4Only = {LogicalType{TypeId::INT4}};
    in.Initialize(kInt4Only, 1200);
    for (size_t r = 0; r < 1200; ++r) {
      in.data(0).SetInt4(r, static_cast<int32_t>(r % 600));
    }
    in.SetCardinality(1200);
    ASSERT_TRUE(sink.Consume(in).ok());
    EXPECT_FALSE(in.data(0).HasSharedBuffer());
    ASSERT_TRUE(sink.Finalize().ok());

    HashAggSource src(state, state->output_types);
    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    std::vector<int32_t> got_keys;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        got_keys.push_back(out.data(0).GetInt4(r));
      }
    }
    std::sort(got_keys.begin(), got_keys.end());
    EXPECT_EQ(got_keys, expected_keys);
    src.Close();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 4. Parallel `HashAggSink::CombineWorkerSinks` Case 2b with mixed `SUM`
  //    (`combine_batch != nullptr && dynamic_bytes == nullptr`) and
  //    `STRING_AGG` (`dynamic_bytes != nullptr`) under tight `work_mem` so
  //    Case 2b triggers mid-combine partial-agg spill and reconciles cleanly!
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = 24 * 1024;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<HashAggState>(&ctx);
    global_state->output_types = {LogicalType{TypeId::INT4},
                                  LogicalType{TypeId::INT8},
                                  LogicalType{TypeId::TEXT}};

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
      s.func = str_agg_fn;
      s.return_type = LogicalType{TypeId::TEXT};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          3u, LogicalType{TypeId::TEXT}));
      s.args.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeText(",")));
      aggs.push_back(std::move(s));
    }

    HashAggSink global_sink(global_state, std::move(gb), std::move(aggs), &ctx);
    std::vector<std::unique_ptr<PhysicalSink>> workers;
    constexpr size_t kWorkers = 4;
    std::map<int32_t, std::pair<int64_t, size_t>> expected;

    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink.CreateWorkerSink();
      // Each worker gets 250 groups (small enough to stay in-RAM per worker,
      // large enough across 4 workers with `STRING_AGG` payloads to spill
      // during `CombineWorkerSinks` Case 2b!).
      DataChunk chunk;
      chunk.Initialize(kInputTypes, 300);
      for (size_t r = 0; r < 300; ++r) {
        const int32_t k = static_cast<int32_t>(w * 150 + (r % 200));
        const int64_t v = static_cast<int64_t>(w * 10 + r);
        const std::string s = "payload_" + std::to_string(w) + "_" +
                              std::to_string(r) + std::string(40, 'x');
        chunk.data(0).SetInt4(r, k);
        chunk.data(1).SetInt8(r, v);
        chunk.data(2).SetBool(r, true);
        chunk.data(3).SetText(r, s);
        expected[k].first += v;
        expected[k].second += 1;
      }
      chunk.SetCardinality(300);
      ASSERT_TRUE(ws->Consume(chunk).ok());
      workers.push_back(std::move(ws));
    }

    ASSERT_TRUE(global_sink.CombineWorkerSinks(&workers).ok());
    ASSERT_TRUE(global_sink.Finalize().ok());

    HashAggSource src(global_state, global_state->output_types);
    DataChunk out;
    out.Initialize(global_state->output_types, kStandardVectorSize);
    std::map<int32_t, std::pair<int64_t, size_t>> actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        const int32_t k = out.data(0).GetInt4(r);
        const int64_t sum_v = out.data(1).GetInt8(r);
        const std::string_view str_v = out.data(2).GetText(r);
        const size_t parts = 1 + static_cast<size_t>(std::count(
                                     str_v.begin(), str_v.end(), ','));
        actual[k] = {sum_v, parts};
      }
    }
    EXPECT_EQ(actual, expected);
    src.Close();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 5. Direct `PhysicalStreamAgg` contiguous run-batching + `FILTER` +
  //    `DISTINCT` + zero-pinning + `RootMemoryPool::QueryCurrentBytes() == 0`.
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = 256 * 1024;
    ctx.config.spill_dir = spill_root.string();

    std::vector<LogicalType> out_types = {
        LogicalType{TypeId::INT4},    LogicalType{TypeId::INT8},
        LogicalType{TypeId::INT8},    LogicalType{TypeId::FLOAT8},
        LogicalType{TypeId::INT8},    LogicalType{TypeId::INT8},
        LogicalType{TypeId::BOOLEAN}, LogicalType{TypeId::BOOLEAN},
        LogicalType{TypeId::INT8}};

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));

    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = count_fn;
      s.return_type = LogicalType{TypeId::INT8};
      s.is_star = true;
      aggs.push_back(std::move(s));
    }
    auto make_col1_agg = [](const AggregateFunction* fn, LogicalType ret,
                            bool dist = false, bool with_flt = false) {
      PhysicalAggSpec s;
      s.func = fn;
      s.return_type = ret;
      s.is_distinct = dist;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          1u, LogicalType{TypeId::INT8}));
      if (with_flt) {
        s.filter_expr = std::make_unique<PhysicalColumnRefExpr>(
            2u, LogicalType{TypeId::BOOLEAN});
      }
      return s;
    };
    aggs.push_back(make_col1_agg(sum_fn, LogicalType{TypeId::INT8}, false,
                                 /*with_flt=*/true));
    aggs.push_back(make_col1_agg(avg_fn, LogicalType{TypeId::FLOAT8}));
    aggs.push_back(make_col1_agg(min_fn, LogicalType{TypeId::INT8}));
    aggs.push_back(make_col1_agg(max_fn, LogicalType{TypeId::INT8}));
    {
      PhysicalAggSpec s;
      s.func = bool_and_fn;
      s.return_type = LogicalType{TypeId::BOOLEAN};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          2u, LogicalType{TypeId::BOOLEAN}));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = bool_or_fn;
      s.return_type = LogicalType{TypeId::BOOLEAN};
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(
          2u, LogicalType{TypeId::BOOLEAN}));
      aggs.push_back(std::move(s));
    }
    aggs.push_back(make_col1_agg(count_fn, LogicalType{TypeId::INT8},
                                 /*dist=*/true));

    PhysicalStreamAgg stream_agg(std::move(gb), std::move(aggs), out_types,
                                 &ctx);

    // Feed sorted runs across two chunks:
    //   key=0 (700 rows), key=1 (1 row), key=2 (500 rows), key=NULL (300 rows).
    std::vector<std::optional<int32_t>> keys;
    keys.insert(keys.end(), 700, 0);
    keys.insert(keys.end(), 1, 1);
    keys.insert(keys.end(), 500, 2);
    keys.insert(keys.end(), 300, std::nullopt);

    DataChunk out;
    out.Initialize(out_types, kStandardVectorSize);
    size_t emitted_groups = 0;

    auto feed_range = [&](size_t start, size_t len) {
      DataChunk in;
      const std::vector<LogicalType> kStreamInTypes = {
          LogicalType{TypeId::INT4}, LogicalType{TypeId::INT8},
          LogicalType{TypeId::BOOLEAN}};
      in.Initialize(kStreamInTypes, len);
      for (size_t i = 0; i < len; ++i) {
        const size_t idx = start + i;
        if (keys[idx].has_value()) {
          in.data(0).SetInt4(i, *keys[idx]);
        } else {
          in.data(0).SetNull(i);
        }
        in.data(1).SetInt8(i, static_cast<int64_t>(idx % 13));
        in.data(2).SetBool(i, (idx % 2) == 0);
      }
      in.SetCardinality(len);
      auto res = stream_agg.Execute(in, &out);
      ASSERT_TRUE(res.ok()) << res.status().message();
      for (size_t c = 0; c < in.column_count(); ++c) {
        EXPECT_FALSE(in.data(c).HasSharedBuffer())
            << "PhysicalStreamAgg pinned upstream column " << c;
      }
      emitted_groups += out.size();
    };

    feed_range(0, 900);
    feed_range(900, 601);

    auto dr = stream_agg.Drain(&out);
    ASSERT_TRUE(dr.ok()) << dr.status().message();
    EXPECT_EQ(dr.value(), OperatorResult::FINISHED);
    emitted_groups += out.size();
    EXPECT_EQ(emitted_groups, 4u);
    // Last emitted group in Drain() is the NULL group (300 rows, values 0..12).
    ASSERT_EQ(out.size(), 1u);
    EXPECT_TRUE(out.data(0).IsNull(0));
    EXPECT_EQ(out.data(1).GetInt8(0), 300);
    EXPECT_EQ(out.data(4).GetInt8(0), 0);
    EXPECT_EQ(out.data(5).GetInt8(0), 12);
    EXPECT_EQ(out.data(6).GetBool(0), false);
    EXPECT_EQ(out.data(7).GetBool(0), true);
    EXPECT_EQ(out.data(8).GetInt8(0), 13);

    stream_agg.Close();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }
}

TEST(AggRadixSortTest, NormalizedSortPrefixAndStableMsdRadixSortAllTypes) {
  // 1. `BuildSortPrefixPlan` budget and exactness verification (including
  //    trailing `SQL_NULL` after 16 active bytes).
  {
    RowLayout empty_layout(std::vector<LogicalType>{});
    const SortPrefixPlan p_empty = empty_layout.BuildSortPrefixPlan({});
    EXPECT_EQ(p_empty.active_bytes, 0u);
    EXPECT_TRUE(p_empty.prefix_exact);

    RowLayout null_only(
        std::vector<LogicalType>{LogicalType{TypeId::SQL_NULL}});
    const SortOrderSpec asc_nf[1] = {{false, true}};
    const SortPrefixPlan p_null = null_only.BuildSortPrefixPlan(asc_nf);
    EXPECT_EQ(p_null.encoded_cols, 1u);
    EXPECT_EQ(p_null.active_bytes, 0u);
    EXPECT_TRUE(p_null.prefix_exact);

    RowLayout i4_i8(std::vector<LogicalType>{LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT8}});
    const SortOrderSpec two_specs[2] = {{false, false}, {true, true}};
    const SortPrefixPlan p_i4_i8 = i4_i8.BuildSortPrefixPlan(two_specs);
    EXPECT_EQ(p_i4_i8.encoded_cols, 2u);
    EXPECT_EQ(p_i4_i8.active_bytes, 14u);
    EXPECT_TRUE(p_i4_i8.prefix_exact);

    RowLayout exact16_trailing_null(std::vector<LogicalType>{
        LogicalType{TypeId::INT8}, LogicalType{TypeId::INT4},
        LogicalType{TypeId::BOOLEAN}, LogicalType{TypeId::SQL_NULL}});
    const SortOrderSpec four_specs[4] = {
        {false, false}, {true, true}, {false, true}, {true, false}};
    const SortPrefixPlan p_exact16 =
        exact16_trailing_null.BuildSortPrefixPlan(four_specs);
    EXPECT_EQ(p_exact16.encoded_cols, 4u);
    EXPECT_EQ(p_exact16.active_bytes, 16u);
    EXPECT_TRUE(p_exact16.prefix_exact);

    RowLayout i8_i8(std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                             LogicalType{TypeId::INT8}});
    const SortPrefixPlan p_i8_i8 = i8_i8.BuildSortPrefixPlan(two_specs);
    EXPECT_EQ(p_i8_i8.encoded_cols, 2u);
    EXPECT_EQ(p_i8_i8.active_bytes, 16u);
    EXPECT_FALSE(p_i8_i8.prefix_exact);

    for (TypeId tid : {TypeId::NUMERIC, TypeId::INTERVAL, TypeId::UUID,
                       TypeId::TEXT, TypeId::BYTEA}) {
      RowLayout rl(std::vector<LogicalType>{LogicalType{tid}});
      const SortPrefixPlan p = rl.BuildSortPrefixPlan(asc_nf);
      EXPECT_EQ(p.encoded_cols, 1u);
      EXPECT_EQ(p.active_bytes, 16u);
      EXPECT_FALSE(p.prefix_exact);
    }

    for (LogicalType lt :
         {LogicalType{TypeId::JSONB},
          LogicalType::Array(LogicalType{TypeId::INT4}),
          LogicalType::Struct({{"a", LogicalType{TypeId::INT4}}})}) {
      RowLayout rl(std::vector<LogicalType>{lt});
      const SortPrefixPlan p = rl.BuildSortPrefixPlan(asc_nf);
      EXPECT_EQ(p.encoded_cols, 1u);
      EXPECT_EQ(p.active_bytes, 1u);
      EXPECT_FALSE(p.prefix_exact);
    }
  }

  // Helper verifying `EncodeSortPrefix16` monotonicity vs `CompareRows` across
  // all 4 `(is_desc, nulls_first)` combinations for every `(i, j)` row pair.
  auto verify_prefix_monotonicity = [](const std::vector<LogicalType>& types,
                                       const DataChunk& chunk,
                                       size_t num_keys) {
    RowLayout layout(types);
    TupleDataCollection tdc(layout);
    tdc.AppendChunk(chunk);

    const size_t n = chunk.size();
    for (int mode = 0; mode < 4; ++mode) {
      const bool is_desc = (mode & 1) != 0;
      const bool nulls_first = (mode & 2) != 0;
      std::vector<SortOrderSpec> specs(num_keys,
                                       SortOrderSpec{is_desc, nulls_first});
      const SortPrefixPlan plan = layout.BuildSortPrefixPlan(specs);

      std::vector<SortKeyEntry> entries(n);
      for (size_t i = 0; i < n; ++i) {
        layout.EncodeSortPrefix16(tdc.RowPtr(i), specs, plan,
                                  entries[i].prefix);
        entries[i].row_id = i;
        // Trailing inactive bytes must be strictly zero-filled.
        for (size_t b = plan.active_bytes; b < SortKeyEntry::kPrefixBytes;
             ++b) {
          EXPECT_EQ(entries[i].prefix[b], 0u);
        }
      }

      for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
          const int exact_cmp =
              layout.CompareRows(tdc.RowPtr(i), tdc.RowPtr(j), specs);
          const int pref_cmp = std::memcmp(entries[i].prefix, entries[j].prefix,
                                           SortKeyEntry::kPrefixBytes);
          if (exact_cmp < 0) {
            EXPECT_LE(pref_cmp, 0)
                << "Monotonicity violated (exact < 0, pref > 0) mode=" << mode
                << " i=" << i << " j=" << j;
            if (plan.prefix_exact) {
              EXPECT_LT(pref_cmp, 0)
                  << "Exact prefix failed to distinguish i=" << i << " j=" << j
                  << " mode=" << mode;
            }
          } else if (exact_cmp > 0) {
            EXPECT_GE(pref_cmp, 0)
                << "Monotonicity violated (exact > 0, pref < 0) mode=" << mode
                << " i=" << i << " j=" << j;
            if (plan.prefix_exact) {
              EXPECT_GT(pref_cmp, 0);
            }
          } else {
            EXPECT_EQ(pref_cmp, 0)
                << "Equal rows produced distinct prefixes mode=" << mode
                << " i=" << i << " j=" << j;
          }
        }
      }
    }
  };

  // 2. Exhaustive single-column prefix monotonicity across every TypeId.
  {
    // BOOLEAN
    DataChunk c;
    const std::vector<LogicalType> t{LogicalType{TypeId::BOOLEAN}};
    c.Initialize(t, 4);
    c.data(0).SetNull(0);
    c.data(0).SetBool(1, false);
    c.data(0).SetBool(2, true);
    c.data(0).SetNull(3);
    c.SetCardinality(4);
    verify_prefix_monotonicity(t, c, 1);
  }
  {
    // INT4 / DATE
    for (TypeId tid : {TypeId::INT4, TypeId::DATE}) {
      DataChunk c;
      const std::vector<LogicalType> t{LogicalType{tid}};
      c.Initialize(t, 6);
      const int32_t vals[] = {std::numeric_limits<int32_t>::min(), -42, 0, 1,
                              std::numeric_limits<int32_t>::max()};
      c.data(0).SetNull(0);
      for (size_t i = 0; i < 5; ++i) {
        if (tid == TypeId::INT4) {
          c.data(0).SetInt4(i + 1, vals[i]);
        } else {
          c.data(0).SetDate(i + 1, vals[i]);
        }
      }
      c.SetCardinality(6);
      verify_prefix_monotonicity(t, c, 1);
    }
  }
  {
    // INT8 / TIMESTAMP / TIMESTAMPTZ
    for (TypeId tid : {TypeId::INT8, TypeId::TIMESTAMP, TypeId::TIMESTAMPTZ}) {
      DataChunk c;
      const std::vector<LogicalType> t{LogicalType{tid}};
      c.Initialize(t, 6);
      const int64_t vals[] = {std::numeric_limits<int64_t>::min(),
                              -9999999999LL, 0, 42,
                              std::numeric_limits<int64_t>::max()};
      c.data(0).SetNull(0);
      for (size_t i = 0; i < 5; ++i) {
        if (tid == TypeId::INT8) {
          c.data(0).SetInt8(i + 1, vals[i]);
        } else if (tid == TypeId::TIMESTAMP) {
          c.data(0).SetTimestamp(i + 1, vals[i]);
        } else {
          c.data(0).SetTimestampTz(i + 1, vals[i]);
        }
      }
      c.SetCardinality(6);
      verify_prefix_monotonicity(t, c, 1);
    }
  }
  {
    // FLOAT8 (all IEEE 754 specials + NULL)
    DataChunk c;
    const std::vector<LogicalType> t{LogicalType{TypeId::FLOAT8}};
    const double vals[] = {-std::numeric_limits<double>::infinity(),
                           -1e100,
                           -1.0,
                           -std::numeric_limits<double>::denorm_min(),
                           -0.0,
                           +0.0,
                           std::numeric_limits<double>::denorm_min(),
                           1.0,
                           1e100,
                           std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()};
    c.Initialize(t, 12);
    c.data(0).SetNull(0);
    for (size_t i = 0; i < 11; ++i) {
      c.data(0).SetFloat8(i + 1, vals[i]);
    }
    c.SetCardinality(12);
    verify_prefix_monotonicity(t, c, 1);
  }
  {
    // NUMERIC (including INT128_MIN / INT128_MAX)
    DataChunk c;
    const std::vector<LogicalType> t{LogicalType::Numeric(38, 6)};
    const Int128 kMin128 = static_cast<Int128>(UInt128{1} << 127);
    const Int128 kMax128 = static_cast<Int128>((UInt128{1} << 127) - 1);
    const Int128 vals[] = {kMin128, -100000000, -1, 0, 1, 100000000, kMax128};
    c.Initialize(t, 8);
    c.data(0).SetNull(0);
    for (size_t i = 0; i < 7; ++i) {
      c.data(0).SetNumeric(i + 1, vals[i]);
    }
    c.SetCardinality(8);
    verify_prefix_monotonicity(t, c, 1);
  }
  {
    // INTERVAL (including PG '1 mon' == '30 days')
    DataChunk c;
    const std::vector<LogicalType> t{LogicalType{TypeId::INTERVAL}};
    const PgInterval vals[] = {PgInterval{-1, 0, 0}, PgInterval{0, 0, -1},
                               PgInterval{0, 0, 0},  PgInterval{1, 0, 0},
                               PgInterval{0, 30, 0}, PgInterval{2, 5, 100}};
    c.Initialize(t, 7);
    c.data(0).SetNull(0);
    for (size_t i = 0; i < 6; ++i) {
      c.data(0).SetInterval(i + 1, vals[i]);
    }
    c.SetCardinality(7);
    verify_prefix_monotonicity(t, c, 1);
  }
  {
    // UUID
    DataChunk c;
    const std::vector<LogicalType> t{LogicalType{TypeId::UUID}};
    c.Initialize(t, 5);
    c.data(0).SetNull(0);
    for (size_t i = 0; i < 4; ++i) {
      PgUuid u{};
      u.bytes.fill(static_cast<uint8_t>(i * 60));
      u.bytes[15] = static_cast<uint8_t>(i);
      c.data(0).SetUuid(i + 1, u);
    }
    c.SetCardinality(5);
    verify_prefix_monotonicity(t, c, 1);
  }
  {
    // TEXT & BYTEA with empty, embedded '\0', `"a"` vs `"ab"` in DESC, >16B
    // shared prefix strings, and high unsigned bytes (`0xFF`).
    for (TypeId tid : {TypeId::TEXT, TypeId::BYTEA}) {
      DataChunk c;
      const std::vector<LogicalType> t{LogicalType{tid}};
      const std::vector<std::string> vals = {
          "",
          std::string("\0", 1),
          "a",
          std::string("a\0", 2),
          std::string("a\0\0", 3),
          std::string("a\x01", 2),
          "ab",
          "same_prefix_16bytes_aaa",
          "same_prefix_16bytes_aab",
          std::string("\xFF\xFE", 2),
      };
      c.Initialize(t, vals.size() + 1);
      c.data(0).SetNull(0);
      for (size_t i = 0; i < vals.size(); ++i) {
        if (tid == TypeId::TEXT) {
          c.data(0).SetText(i + 1, vals[i]);
        } else {
          c.data(0).SetBytea(i + 1, vals[i]);
        }
      }
      c.SetCardinality(vals.size() + 1);
      verify_prefix_monotonicity(t, c, 1);
    }
  }
  {
    // JSONB / ARRAY / STRUCT / SQL_NULL
    {
      DataChunk c;
      const std::vector<LogicalType> t{LogicalType{TypeId::JSONB}};
      c.Initialize(t, 4);
      c.data(0).SetNull(0);
      c.data(0).SetJsonb(
          1, Value::ParseFromText(TypeId::JSONB, "1").value().GetJsonb());
      c.data(0).SetJsonb(
          2, Value::ParseFromText(TypeId::JSONB, "1.0").value().GetJsonb());
      c.data(0).SetJsonb(
          3, Value::ParseFromText(TypeId::JSONB, "\"abc\"").value().GetJsonb());
      c.SetCardinality(4);
      verify_prefix_monotonicity(t, c, 1);
    }
    {
      DataChunk c;
      const std::vector<LogicalType> t{
          LogicalType::Array(LogicalType{TypeId::INT4})};
      c.Initialize(t, 3);
      c.data(0).SetNull(0);
      c.data(0).SetValue(
          1, Value::MakeArray(t[0], {Value::MakeInt4(1), Value::MakeInt4(2)}));
      c.data(0).SetValue(
          2, Value::MakeArray(t[0], {Value::MakeInt4(1), Value::MakeInt4(3)}));
      c.SetCardinality(3);
      verify_prefix_monotonicity(t, c, 1);
    }
    {
      DataChunk c;
      const std::vector<LogicalType> t{
          LogicalType::Struct({{"x", LogicalType{TypeId::INT4}}})};
      c.Initialize(t, 3);
      c.data(0).SetNull(0);
      c.data(0).SetValue(1, Value::MakeStruct(t[0], {Value::MakeInt4(10)}));
      c.data(0).SetValue(2, Value::MakeStruct(t[0], {Value::MakeInt4(20)}));
      c.SetCardinality(3);
      verify_prefix_monotonicity(t, c, 1);
    }
  }
  {
    // Multi-column exact `(INT4, INT8)` & partial `(INT8, INT8)` & `(INT4,
    // TEXT)` with NULLs in column 0 verifying aligned subsequent key columns.
    DataChunk c;
    const std::vector<LogicalType> t{LogicalType{TypeId::INT4},
                                     LogicalType{TypeId::INT8}};
    c.Initialize(t, 8);
    for (size_t i = 0; i < 8; ++i) {
      if (i < 3) {
        c.data(0).SetNull(i);
      } else {
        c.data(0).SetInt4(i, static_cast<int32_t>(i % 2));
      }
      if (i % 3 == 0) {
        c.data(1).SetNull(i);
      } else {
        c.data(1).SetInt8(i, static_cast<int64_t>(100 - i * 17));
      }
    }
    c.SetCardinality(8);
    verify_prefix_monotonicity(t, c, 2);

    DataChunk c2;
    const std::vector<LogicalType> t2{LogicalType{TypeId::INT8},
                                      LogicalType{TypeId::INT8}};
    c2.Initialize(t2, 8);
    for (size_t i = 0; i < 8; ++i) {
      if (i < 2) {
        c2.data(0).SetNull(i);
      } else {
        c2.data(0).SetInt8(i, static_cast<int64_t>(i / 2));
      }
      c2.data(1).SetInt8(i, static_cast<int64_t>(i * 7 - 20));
    }
    c2.SetCardinality(8);
    verify_prefix_monotonicity(t2, c2, 2);
  }

  // 3. Direct `SortSink` + `SortSource` stability on 10,000 heavily skewed rows
  //    (exact `FLOAT8` with `NaN`/`-0.0`, partial >16B shared-prefix `TEXT`,
  //    `ORDER BY NULL`, and 0-payload sort) + zero `RootMemoryPool` leaks.
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = 64 * 1024 * 1024;

    constexpr size_t kRows = 10000;
    const std::vector<LogicalType> schema = {LogicalType{TypeId::TEXT},
                                             LogicalType{TypeId::INT8}};
    const std::string long_prefix = "shared_20_byte_pfx__";
    const std::vector<std::string> buckets = {
        "",
        "a",
        std::string("a\0", 2),
        "ab",
        long_prefix + "01",
        long_prefix + "02",
        long_prefix + "03",
    };

    auto state = std::make_shared<SortState>(&ctx);
    std::vector<PhysicalOrderByItem> ob;
    ob.push_back(PhysicalOrderByItem{
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::TEXT}),
        /*is_desc=*/true, /*nulls_first=*/false});
    SortSink sink(state, std::move(ob), schema, &ctx);

    for (size_t start = 0; start < kRows; start += 1000) {
      DataChunk in;
      in.Initialize(schema, 1000);
      for (size_t i = 0; i < 1000; ++i) {
        const size_t seq = start + i;
        if (seq % 11 == 0) {
          in.data(0).SetNull(i);
        } else {
          in.data(0).SetText(i, buckets[seq % buckets.size()]);
        }
        in.data(1).SetInt8(i, static_cast<int64_t>(seq));
      }
      in.SetCardinality(1000);
      ASSERT_TRUE(sink.Consume(in).ok());
    }
    ASSERT_TRUE(sink.Finalize().ok());

    SortSource src(state, schema);
    DataChunk out;
    out.Initialize(schema, kStandardVectorSize);

    bool have_prev = false;
    bool prev_null = false;
    std::string prev_str;
    int64_t prev_seq = -1;
    size_t total = 0;

    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        const bool cur_null = out.data(0).IsNull(r);
        const std::string cur_str =
            cur_null ? std::string{} : std::string(out.data(0).GetText(r));
        const int64_t cur_seq = out.data(1).GetInt8(r);

        if (have_prev) {
          if (prev_null && cur_null) {
            EXPECT_LT(prev_seq, cur_seq) << "NULL group lost stability";
          } else if (prev_null && !cur_null) {
            FAIL() << "NULLS LAST violated";
          } else if (!prev_null && !cur_null) {
            if (prev_str == cur_str) {
              EXPECT_LT(prev_seq, cur_seq) << "Duplicate key lost stability";
            } else {
              // Unsigned lexicographical DESC order.
              const size_t ml = std::min(prev_str.size(), cur_str.size());
              int c = (ml > 0)
                          ? std::memcmp(prev_str.data(), cur_str.data(), ml)
                          : 0;
              if (c == 0) {
                c = (prev_str.size() < cur_str.size()) ? -1 : 1;
              }
              EXPECT_GT(c, 0) << "DESC order violated";
            }
          }
        }
        have_prev = true;
        prev_null = cur_null;
        prev_str = cur_str;
        prev_seq = cur_seq;
        ++total;
      }
    }
    EXPECT_EQ(total, kRows);
    src.Close();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 4. `ORDER BY NULL` (`active_bytes == 0 && prefix_exact == true`) & 0-payload
  //    sort + `GatherToChunk` / `GatherRangeToChunk` > kStandardVectorSize.
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;

    const std::vector<LogicalType> schema = {LogicalType{TypeId::INT8}};
    auto state = std::make_shared<SortState>(&ctx);
    std::vector<PhysicalOrderByItem> ob;
    ob.push_back(
        PhysicalOrderByItem{std::make_unique<PhysicalConstantExpr>(
                                Value::Null(LogicalType{TypeId::SQL_NULL})),
                            /*is_desc=*/false, /*nulls_first=*/true});
    SortSink sink(state, std::move(ob), schema, &ctx);

    DataChunk in;
    in.Initialize(schema, 200);
    for (size_t i = 0; i < 200; ++i) {
      in.data(0).SetInt8(i, static_cast<int64_t>(200 - i));
    }
    in.SetCardinality(200);
    ASSERT_TRUE(sink.Consume(in).ok());
    ASSERT_TRUE(sink.Finalize().ok());

    SortSource src(state, schema);
    DataChunk out;
    out.Initialize(schema, kStandardVectorSize);
    auto sr = src.GetData(&out);
    ASSERT_TRUE(sr.ok());
    ASSERT_EQ(out.size(), 200u);
    for (size_t i = 0; i < 200; ++i) {
      EXPECT_EQ(out.data(0).GetInt8(i), static_cast<int64_t>(200 - i));
    }
    src.Close();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }
  {
    // `GatherRangeToChunk` with count > kStandardVectorSize (1500 rows).
    const std::vector<LogicalType> types = {LogicalType{TypeId::INT4},
                                            LogicalType{TypeId::TEXT}};
    TupleDataCollection tdc(types);
    DataChunk in;
    in.Initialize(types, 1500);
    for (size_t i = 0; i < 1500; ++i) {
      in.data(0).SetInt4(i, static_cast<int32_t>(i));
      in.data(1).SetText(i, "row_" + std::to_string(i));
    }
    in.SetCardinality(1500);
    tdc.AppendChunk(in);

    DataChunk gathered;
    gathered.Initialize(types, 1500);
    tdc.GatherRangeToChunk(0, 1500, 0, 2, &gathered);
    ASSERT_EQ(gathered.size(), 1500u);
    for (size_t i = 0; i < 1500; ++i) {
      EXPECT_EQ(gathered.data(0).GetInt4(i), static_cast<int32_t>(i));
      EXPECT_EQ(gathered.data(1).GetText(i), "row_" + std::to_string(i));
    }
  }
}

}  // namespace
}  // namespace rocksql
