// =============================================================================
// tests/unit/agg_radix_sort_test.cpp — Batch HashAgg & Radix Sort Unit Tests
// =============================================================================
//
// Verifies batch HashAgg & radix-sort components in isolation:
//   - Task 1: `AggregateFunction::update_batch` and `combine_batch` exact
//     parity against scalar `update` / `combine` across all 7 core aggregates
//     (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR`), all types,
//     `FLAT`/`CONSTANT`/`DICTIONARY` layouts, single-target vs scatter modes,
//     non-associative left-to-right overflow (`22003`) & `-0.0` preservation,
//     `NUMERIC(0, 0)` `MIN`/`MAX` safety, and `BOOL_AND`/`BOOL_OR` short-circuit
//     null safety.
//   - Task 2+: `AggStateArena`, vectorized `HashAgg`, run-batched
//     `PhysicalStreamAgg`, and 16B normalized prefix + stable MSD Radix `Sort`.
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
#include "common/cooperative_scheduler.hpp"
#include "common/memory_pool.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/tuple_data_collection.hpp"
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

namespace rocksql {
namespace {

// RAII aligned buffer holding one initialized aggregate state for parity tests.
struct ScopedAggSlot {
  const AggregateExecSpec* spec = nullptr;
  uint8_t* ptr = nullptr;
  size_t align = alignof(std::max_align_t);

  explicit ScopedAggSlot(const AggregateExecSpec& s) : spec(&s) {
    align = std::max(s.func->state_align, alignof(std::max_align_t));
    ptr = static_cast<uint8_t*>(
        ::operator new(s.func->state_size, std::align_val_t{align}));
    s.func->init(s, ptr);
  }

  ~ScopedAggSlot() noexcept {
    if (ptr != nullptr) {
      if (spec != nullptr && spec->func != nullptr &&
          spec->func->destroy != nullptr) {
        spec->func->destroy(*spec, ptr);
      }
      ::operator delete(ptr, std::align_val_t{align});
    }
  }

  ScopedAggSlot(const ScopedAggSlot&) = delete;
  ScopedAggSlot& operator=(const ScopedAggSlot&) = delete;
};

// Compares two finalized SQL `Value`s with PG NaN == NaN and `-0.0` sign bit
// awareness when `check_float_sign` is requested.
void ExpectValuesEqual(const Value& actual, const Value& expected,
                       bool check_float_sign = false) {
  ASSERT_EQ(actual.IsNull(), expected.IsNull());
  if (actual.IsNull()) {
    EXPECT_EQ(actual.Type().id, expected.Type().id);
    return;
  }
  if (expected.Type().id == TypeId::FLOAT8) {
    const double a = actual.GetFloat8();
    const double e = expected.GetFloat8();
    if (std::isnan(e)) {
      EXPECT_TRUE(std::isnan(a));
    } else {
      EXPECT_DOUBLE_EQ(a, e);
      if (check_float_sign) {
        EXPECT_EQ(std::signbit(a), std::signbit(e));
      }
    }
    return;
  }
  EXPECT_EQ(actual, expected);
}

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

  const std::filesystem::path spill_root =
      std::filesystem::temp_directory_path() / "rocksql_phase5_3b_task2_test";
  std::error_code ec;
  std::filesystem::remove_all(spill_root, ec);
  std::filesystem::create_directories(spill_root, ec);
  struct SpillDirGuard {
    std::filesystem::path dir;
    ~SpillDirGuard() noexcept {
      std::error_code rm_ec;
      std::filesystem::remove_all(dir, rm_ec);
    }
  } spill_guard{spill_root};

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

  const std::filesystem::path spill_root =
      std::filesystem::temp_directory_path() /
      "rocksql_bounded_per_group_spill_test";
  std::error_code ec;
  std::filesystem::remove_all(spill_root, ec);
  std::filesystem::create_directories(spill_root, ec);
  struct SpillDirGuard {
    std::filesystem::path dir;
    ~SpillDirGuard() noexcept {
      std::error_code rm_ec;
      std::filesystem::remove_all(dir, rm_ec);
    }
  } spill_guard{spill_root};

  auto count_spill_files = [&]() -> size_t {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(spill_root)) {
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

// =============================================================================
// Task 4 (F3b): Unified `HashAggSink` `key_fmts_`, Zero-Rehash Combine, &
// Bounded Pre-Sizing Under Tight `work_mem`
// =============================================================================

TEST(AggRadixSortTest,
     HashAggUnifiedKeyFmtsGroupingSetsDictionaryAndComposites) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  const AggregateFunction* count_fn = reg.LookupAggregate("count");
  const AggregateFunction* str_agg_fn = reg.LookupAggregate("string_agg");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(count_fn, nullptr);
  ASSERT_NE(str_agg_fn, nullptr);

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const LogicalType text_t{TypeId::TEXT};
  const LogicalType arr_t = LogicalType::Array(int4_t);
  const LogicalType struct_t =
      LogicalType::Struct({StructField{"a", int4_t}, StructField{"b", text_t}});

  // Build an input chunk with DICTIONARY-sliced INT4, ARRAY[INT4], and
  // STRUCT(a INT4, b TEXT) group keys (including NULLs and repeated keys) so
  // `HashAggSink::Consume`'s unified `key_fmts_` path exercises CONSTANT
  // set_id, CONSTANT NULL masked keys, DICTIONARY indirection, and composite
  // logical-row extraction simultaneously.
  const std::vector<LogicalType> input_types = {int4_t, arr_t, struct_t, int8_t,
                                                text_t};
  DataChunk base_chunk;
  constexpr size_t kBaseRows = 6;
  base_chunk.Initialize(input_types, kBaseRows);
  for (size_t i = 0; i < kBaseRows; ++i) {
    if (i == 2) {
      base_chunk.data(0).SetNull(i);
    } else {
      base_chunk.data(0).SetInt4(i, static_cast<int32_t>(i % 2));
    }

    if (i == 3) {
      base_chunk.data(1).SetNull(i);
    } else {
      std::vector<Value> elems = {Value::MakeInt4(static_cast<int32_t>(i % 3)),
                                  Value::MakeInt4(10)};
      base_chunk.data(1).SetValue(i, Value::MakeArray(arr_t, std::move(elems)));
    }

    if (i == 4) {
      base_chunk.data(2).SetNull(i);
    } else {
      std::vector<Value> fields = {
          Value::MakeInt4(static_cast<int32_t>(i % 2)),
          Value::MakeText(i % 2 == 0 ? "even" : "odd")};
      base_chunk.data(2).SetValue(
          i, Value::MakeStruct(struct_t, std::move(fields)));
    }

    base_chunk.data(3).SetInt8(i, static_cast<int64_t>((i + 1) * 10));
    base_chunk.data(4).SetText(i, "v" + std::to_string(i));
  }
  base_chunk.SetCardinality(kBaseRows);

  // Slice into 18 rows via a non-identity `SelectionVector` (DICTIONARY layout).
  SelectionVector sel;
  constexpr size_t kSlicedRows = 18;
  sel.indices.reserve(kSlicedRows);
  for (size_t r = 0; r < kSlicedRows; ++r) {
    sel.indices.push_back(static_cast<uint32_t>((r * 5 + 1) % kBaseRows));
  }
  DataChunk sliced_chunk;
  sliced_chunk.Reference(base_chunk);
  sliced_chunk.Slice(sel, kSlicedRows);

  // ROLLUP(0, 1, 2) -> grouping sets {0, 1, 2}, {0, 1}, {0}, {}.
  const std::vector<std::vector<size_t>> grouping_sets = {
      {0, 1, 2}, {0, 1}, {0}, {}};
  const std::vector<std::vector<size_t>> grouping_func_args = {{0, 1, 2}};

  // Ground-truth key formatting: `(mask, k0, k1, k2) -> (sum, count)`.
  auto fmt_val = [](const Value& v) -> std::string {
    return v.IsNull() ? std::string("<NULL>") : v.ToPgText();
  };
  auto fmt_key = [&](int32_t mask, const Value& v0, const Value& v1,
                     const Value& v2) -> std::string {
    return std::to_string(mask) + "|" + fmt_val(v0) + "|" + fmt_val(v1) + "|" +
           fmt_val(v2);
  };

  std::map<std::string, std::pair<int64_t, int64_t>> expected;
  const int32_t expected_masks[4] = {0, 1, 3, 7};
  for (size_t s = 0; s < grouping_sets.size(); ++s) {
    const auto& active = grouping_sets[s];
    for (size_t r = 0; r < kSlicedRows; ++r) {
      Value v0 = std::binary_search(active.begin(), active.end(), size_t{0})
                     ? sliced_chunk.data(0).GetValue(r)
                     : Value::Null(int4_t);
      Value v1 = std::binary_search(active.begin(), active.end(), size_t{1})
                     ? sliced_chunk.data(1).GetValue(r)
                     : Value::Null(arr_t);
      Value v2 = std::binary_search(active.begin(), active.end(), size_t{2})
                     ? sliced_chunk.data(2).GetValue(r)
                     : Value::Null(struct_t);
      auto& acc = expected[fmt_key(expected_masks[s], v0, v1, v2)];
      acc.first += sliced_chunk.data(3).GetInt8(r);
      acc.second += 1;
    }
  }

  // Test both Stage 2 standard batch path (`use_unbounded_dynamic = false`) and
  // per-row `has_unbounded_dynamic_agg` path (`use_unbounded_dynamic = true`).
  for (bool use_unbounded_dynamic : {false, true}) {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {int4_t, arr_t, struct_t, int8_t, int8_t};
    if (use_unbounded_dynamic) {
      state->output_types.push_back(text_t);
    }
    state->output_types.push_back(int4_t);  // GROUPING(0, 1, 2)

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, arr_t));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(2u, struct_t));

    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(3u, int8_t));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = count_fn;
      s.is_star = true;
      s.return_type = int8_t;
      aggs.push_back(std::move(s));
    }
    if (use_unbounded_dynamic) {
      PhysicalAggSpec s;
      s.func = str_agg_fn;
      s.return_type = text_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(4u, text_t));
      s.args.push_back(
          std::make_unique<PhysicalConstantExpr>(Value::MakeText(",")));
      aggs.push_back(std::move(s));
    }

    HashAggSink sink(state, std::move(gb), std::move(aggs), &ctx, grouping_sets,
                     grouping_func_args, /*estimated_groups=*/64);
    ASSERT_TRUE(sink.Consume(sliced_chunk).ok());
    ASSERT_TRUE(sink.Finalize().ok());

    HashAggSource src(state, state->output_types);
    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    std::map<std::string, std::pair<int64_t, int64_t>> actual;
    const size_t mask_col = state->output_types.size() - 1;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        const std::string key =
            fmt_key(out.data(mask_col).GetInt4(r), out.data(0).GetValue(r),
                    out.data(1).GetValue(r), out.data(2).GetValue(r));
        const int64_t sum_v = out.data(3).GetInt8(r);
        const int64_t cnt_v = out.data(4).GetInt8(r);
        if (use_unbounded_dynamic) {
          const std::string_view agg_str = out.data(5).GetText(r);
          const int64_t pieces = 1 + static_cast<int64_t>(std::count(
                                         agg_str.begin(), agg_str.end(), ','));
          EXPECT_EQ(pieces, cnt_v);
        }
        EXPECT_TRUE(actual.emplace(key, std::make_pair(sum_v, cnt_v)).second)
            << "Duplicate group emitted: " << key;
      }
    }
    src.Close();

    EXPECT_EQ(actual, expected)
        << "use_unbounded_dynamic=" << use_unbounded_dynamic;
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }
}

TEST(AggRadixSortTest,
     HashAggParallelZeroRehashCombineAndPartitionReserveBounded) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  const AggregateFunction* count_fn = reg.LookupAggregate("count");
  const AggregateFunction* min_fn = reg.LookupAggregate("min");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(count_fn, nullptr);
  ASSERT_NE(min_fn, nullptr);

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const LogicalType text_t{TypeId::TEXT};
  const std::vector<LogicalType> in_types = {int4_t, text_t, int8_t};
  const std::vector<LogicalType> out_types = {int4_t, text_t, int8_t, int8_t,
                                              text_t};

  CooperativeScheduler scheduler(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  auto run_combine_case = [&](bool parallel_radix, size_t groups_per_worker) {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.scheduler = &scheduler;
    ctx.config.max_parallel_workers = 4;
    ctx.config.work_mem_bytes = 64ULL * 1024ULL * 1024ULL;

    auto global_state = std::make_shared<HashAggState>(&ctx);
    global_state->output_types = out_types;

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, text_t));

    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(2u, int8_t));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = count_fn;
      s.is_star = true;
      s.return_type = int8_t;
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = min_fn;
      s.return_type = text_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, text_t));
      aggs.push_back(std::move(s));
    }

    HashAggSink global_sink(global_state, std::move(gb), std::move(aggs), &ctx,
                            {}, {}, /*estimated_groups=*/groups_per_worker * 2);

    struct ExpectedAcc {
      int64_t sum = 0;
      int64_t count = 0;
      std::optional<std::string> min_text;
      bool operator==(const ExpectedAcc&) const = default;
    };
    std::map<std::pair<std::optional<int32_t>, std::optional<std::string>>,
             ExpectedAcc>
        expected;

    constexpr size_t kWorkers = 4;
    std::vector<std::unique_ptr<PhysicalSink>> workers;
    workers.reserve(kWorkers);

    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink.CreateWorkerSink();
      ASSERT_NE(ws, nullptr);

      // Mix overlapping keys `[0 .. groups_per_worker/2)`, disjoint worker-own
      // keys, and NULL keys across all 4 workers.
      const size_t n_rows = groups_per_worker * 2;
      for (size_t offset = 0; offset < n_rows; offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, n_rows - offset);
        DataChunk chunk;
        chunk.Initialize(in_types, batch);
        for (size_t r = 0; r < batch; ++r) {
          const size_t idx = offset + r;
          std::optional<int32_t> k0;
          std::optional<std::string> k1;
          if (idx == 0) {
            chunk.data(0).SetNull(r);
            chunk.data(1).SetNull(r);
          } else {
            const size_t overlap_cap = groups_per_worker / 2;
            const size_t raw_g = idx % groups_per_worker;
            const int32_t key_id =
                (raw_g < overlap_cap)
                    ? static_cast<int32_t>(raw_g)
                    : static_cast<int32_t>(overlap_cap + w * groups_per_worker +
                                           raw_g);
            k0 = key_id;
            k1 = "grp_" + std::to_string(key_id);
            chunk.data(0).SetInt4(r, *k0);
            chunk.data(1).SetText(r, *k1);
          }
          const int64_t val = static_cast<int64_t>((w + 1) * 100 + (idx % 37));
          chunk.data(2).SetInt8(r, val);

          auto& acc = expected[{k0, k1}];
          acc.sum += val;
          acc.count += 1;
          if (k1.has_value() &&
              (!acc.min_text.has_value() || *k1 < *acc.min_text)) {
            acc.min_text = *k1;
          }
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    if (parallel_radix) {
      auto par_res = global_sink.CombineAndFinalizeParallel(&workers, 4);
      ASSERT_TRUE(par_res.ok()) << par_res.status().message();
      EXPECT_TRUE(par_res.value());
      EXPECT_FALSE(global_state->partitioned_results.empty());
    } else {
      ASSERT_TRUE(global_sink.CombineWorkerSinks(&workers).ok());
      ASSERT_TRUE(global_sink.Finalize().ok());
    }

    HashAggSource src(global_state, out_types);
    DataChunk out;
    out.Initialize(out_types, kStandardVectorSize);
    std::map<std::pair<std::optional<int32_t>, std::optional<std::string>>,
             ExpectedAcc>
        actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        std::optional<int32_t> k0;
        if (!out.data(0).IsNull(r)) {
          k0 = out.data(0).GetInt4(r);
        }
        std::optional<std::string> k1;
        if (!out.data(1).IsNull(r)) {
          k1 = std::string(out.data(1).GetText(r));
        }
        ExpectedAcc acc;
        acc.sum = out.data(2).GetInt8(r);
        acc.count = out.data(3).GetInt8(r);
        if (!out.data(4).IsNull(r)) {
          acc.min_text = std::string(out.data(4).GetText(r));
        }
        EXPECT_TRUE(actual.emplace(std::make_pair(k0, k1), acc).second);
      }
    }
    src.Close();

    EXPECT_EQ(actual.size(), expected.size());
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  };

  // 1. Parallel 16-way radix combine (`>= 2048` total worker groups) exercising
  //    Phase 1 `ForEachEntry` zero-rehash + Phase 2 `ReserveBounded`.
  run_combine_case(/*parallel_radix=*/true, /*groups_per_worker=*/1200);

  // 2. Serial `CombineTypedWorkers` (`ForEachEntry` zero-rehash path).
  run_combine_case(/*parallel_radix=*/false, /*groups_per_worker=*/200);
}

TEST(AggRadixSortTest, HashAggAndHashJoinBoundedPreSizingUnderTightWorkMem) {
  const auto& reg = FunctionRegistry::Instance();
  const AggregateFunction* sum_fn = reg.LookupAggregate("sum");
  ASSERT_NE(sum_fn, nullptr);

  const std::filesystem::path spill_root =
      std::filesystem::temp_directory_path() /
      "rocksql_task4_presize_tight_wm_test";
  std::error_code ec;
  std::filesystem::remove_all(spill_root, ec);
  std::filesystem::create_directories(spill_root, ec);

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const std::vector<LogicalType> kInt8Only = {int8_t};
  const std::vector<LogicalType> kInt4Int8 = {int4_t, int8_t};
  constexpr uint64_t kTightWorkMem = 64ULL * 1024ULL;
  constexpr uint64_t kHugeEstimate = 10'000'000ULL;

  // 1. Ungrouped global `HashAggSink` must NEVER allocate `group_ht`, even
  //    when given a huge `estimated_groups`.
  {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {int8_t};
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int8_t));
      aggs.push_back(std::move(s));
    }

    HashAggSink sink(state, {}, std::move(aggs), &ctx, {}, {}, kHugeEstimate);
    DataChunk chunk;
    chunk.Initialize(kInt8Only, 16);
    for (size_t r = 0; r < 16; ++r) {
      chunk.data(0).SetInt8(r, static_cast<int64_t>(r + 1));
    }
    chunk.SetCardinality(16);
    ASSERT_TRUE(sink.Consume(chunk).ok());
    EXPECT_EQ(state->group_ht.Capacity(), 0u);
    EXPECT_FALSE(state->spilled);
    ASSERT_TRUE(sink.Finalize().ok());
    state->Cleanup();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 2. Grouped `HashAggSink` with `estimated_groups = 10'000'000` and
  //    `work_mem = 64 KiB`:
  //    - Small actual input (16 groups): pre-sizes within `work_mem / 4` and
  //      does NOT trigger a false premature spill.
  //    - Large actual input (4000 groups): still spills cleanly and produces
  //      exact results.
  auto run_agg_presize = [&](size_t actual_groups, bool expect_spill) {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    state->output_types = {int4_t, int8_t};

    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, int8_t));
      aggs.push_back(std::move(s));
    }

    HashAggSink sink(state, std::move(gb), std::move(aggs), &ctx, {}, {},
                     kHugeEstimate);
    std::map<int32_t, int64_t> expected;
    for (size_t offset = 0; offset < actual_groups;
         offset += kStandardVectorSize) {
      const size_t batch =
          std::min<size_t>(kStandardVectorSize, actual_groups - offset);
      DataChunk chunk;
      chunk.Initialize(kInt4Int8, batch);
      for (size_t r = 0; r < batch; ++r) {
        const int32_t k = static_cast<int32_t>(offset + r);
        const int64_t v = static_cast<int64_t>(k) * 3 + 7;
        chunk.data(0).SetInt4(r, k);
        chunk.data(1).SetInt8(r, v);
        expected[k] += v;
      }
      chunk.SetCardinality(batch);
      ASSERT_TRUE(sink.Consume(chunk).ok());
      if (offset == 0 && !expect_spill) {
        EXPECT_GT(state->group_ht.Capacity(), 0u);
        EXPECT_LE(state->group_ht.MemoryBytes(), kTightWorkMem / 4u);
      }
    }

    EXPECT_EQ(state->spilled, expect_spill);
    ASSERT_TRUE(sink.Finalize().ok());

    HashAggSource src(state, state->output_types);
    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    std::map<int32_t, int64_t> actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        actual[out.data(0).GetInt4(r)] = out.data(1).GetInt8(r);
      }
    }
    src.Close();
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  };

  run_agg_presize(/*actual_groups=*/16, /*expect_spill=*/false);
  run_agg_presize(/*actual_groups=*/4000, /*expect_spill=*/true);

  // 3. `HashJoinBuildSink` with `build_estimated_rows = 10'000'000` and
  //    `work_mem = 64 KiB`:
  //    - Small actual input (16 rows): pre-sizes within `work_mem / 4` and
  //      does NOT trigger a false premature spill.
  //    - Large actual input (4000 rows): still spills cleanly.
  auto run_join_presize = [&](size_t actual_rows, bool expect_spill) {
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashJoinState>(&ctx);
    state->join_type = JoinType::INNER;
    state->build_types = {int4_t, int8_t};
    state->probe_types = {int4_t};
    state->output_types = {int4_t, int8_t, int4_t};

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));

    HashJoinBuildSink sink(state, std::move(bkeys), &ctx, kHugeEstimate);
    for (size_t offset = 0; offset < actual_rows;
         offset += kStandardVectorSize) {
      const size_t batch =
          std::min<size_t>(kStandardVectorSize, actual_rows - offset);
      DataChunk chunk;
      chunk.Initialize(kInt4Int8, batch);
      for (size_t r = 0; r < batch; ++r) {
        const int32_t k = static_cast<int32_t>(offset + r);
        chunk.data(0).SetInt4(r, k);
        chunk.data(1).SetInt8(r, static_cast<int64_t>(k) * 5);
      }
      chunk.SetCardinality(batch);
      ASSERT_TRUE(sink.Consume(chunk).ok());
      if (offset == 0 && !expect_spill) {
        EXPECT_GT(state->build_ht.Capacity(), 0u);
        EXPECT_LE(state->build_ht.MemoryBytes(), kTightWorkMem / 4u);
      }
    }

    EXPECT_EQ(state->spilled, expect_spill);
    EXPECT_EQ(state->total_build_rows, actual_rows);
    ASSERT_TRUE(sink.Finalize().ok());
    state->Cleanup();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  };

  run_join_presize(/*actual_rows=*/16, /*expect_spill=*/false);
  run_join_presize(/*actual_rows=*/4000, /*expect_spill=*/true);

  // 4. Parallel `HashJoinBuildSink::CombineAndFinalizeParallel` Phase 2
  //    partition `ReserveBounded` with 4 worker sinks and 6000 build rows.
  {
    CooperativeScheduler scheduler(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
    RootMemoryPool mm(0);
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.scheduler = &scheduler;
    ctx.config.max_parallel_workers = 4;
    ctx.config.work_mem_bytes = 64ULL * 1024ULL * 1024ULL;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<HashJoinState>(&ctx);
    global_state->join_type = JoinType::INNER;
    global_state->build_types = {int4_t, int8_t};
    global_state->probe_types = {int4_t};
    global_state->output_types = {int4_t, int8_t, int4_t};

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));

    HashJoinBuildSink global_sink(global_state, std::move(bkeys), &ctx,
                                  /*build_estimated_rows=*/6000);
    std::vector<std::unique_ptr<PhysicalSink>> workers;
    constexpr size_t kWorkers = 4;
    constexpr size_t kRowsPerWorker = 1500;
    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink.CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      for (size_t offset = 0; offset < kRowsPerWorker;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kRowsPerWorker - offset);
        DataChunk chunk;
        chunk.Initialize(kInt4Int8, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k =
              static_cast<int32_t>(w * kRowsPerWorker + offset + r);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetInt8(r, static_cast<int64_t>(k) * 2);
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    auto par_res = global_sink.CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(par_res.ok()) << par_res.status().message();
    EXPECT_TRUE(par_res.value());
    EXPECT_TRUE(global_state->use_partitioned_build);
    EXPECT_FALSE(global_state->spilled);
    uint64_t total_part_rows = 0;
    for (const auto& part : global_state->in_mem_partitions) {
      ASSERT_NE(part, nullptr);
      total_part_rows += part->build_tuples->RowCount();
      if (part->build_tuples->RowCount() > 0) {
        EXPECT_GT(part->build_ht.Capacity(), 0u);
      }
    }
    EXPECT_EQ(total_part_rows, kWorkers * kRowsPerWorker);
    global_state->Cleanup();
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  std::filesystem::remove_all(spill_root, ec);
}

TEST(AggRadixSortTest, HashAggSingleFdPartitionedSpillAndZeroCopyCombine) {
  const AggregateFunction* sum_fn =
      FunctionRegistry::Instance().LookupAggregate("sum");
  const AggregateFunction* count_fn =
      FunctionRegistry::Instance().LookupAggregate("count");
  ASSERT_NE(sum_fn, nullptr);
  ASSERT_NE(count_fn, nullptr);

  const std::filesystem::path spill_root =
      std::filesystem::temp_directory_path() /
      "rocksql_hashagg_single_fd_zero_copy_test";
  std::error_code ec;
  std::filesystem::remove_all(spill_root, ec);
  std::filesystem::create_directories(spill_root, ec);

  auto count_spill_files = [&]() -> size_t {
    size_t n = 0;
    std::error_code it_ec;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(spill_root, it_ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  };

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const std::vector<LogicalType> kInputTypes{int4_t, int8_t};
  const std::vector<LogicalType> kOutputTypes{int4_t, int8_t, int8_t};
  constexpr uint64_t kTightWorkMem = kMinWorkMemBytes;

  auto make_agg_sink = [&](std::shared_ptr<HashAggState> state,
                           const ExecContext* ctx) {
    state->output_types = kOutputTypes;
    std::vector<std::unique_ptr<PhysicalExpr>> gb;
    gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
    std::vector<PhysicalAggSpec> aggs;
    {
      PhysicalAggSpec s;
      s.func = sum_fn;
      s.return_type = int8_t;
      s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, int8_t));
      aggs.push_back(std::move(s));
    }
    {
      PhysicalAggSpec s;
      s.func = count_fn;
      s.return_type = int8_t;
      s.is_star = true;
      aggs.push_back(std::move(s));
    }
    return std::make_unique<HashAggSink>(std::move(state), std::move(gb),
                                         std::move(aggs), ctx);
  };

  // 1. Serial spilled `HashAgg`: strictly 1 OS backing file after `Finalize()`,
  //    0 scratch bytes retained, exact results, and 0 active files on finish.
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto state = std::make_shared<HashAggState>(&ctx);
    auto sink = make_agg_sink(state, &ctx);

    std::map<int32_t, std::pair<int64_t, int64_t>> expected;
    constexpr size_t kRows = 5000;
    for (size_t offset = 0; offset < kRows; offset += kStandardVectorSize) {
      const size_t batch =
          std::min<size_t>(kStandardVectorSize, kRows - offset);
      DataChunk chunk;
      chunk.Initialize(kInputTypes, batch);
      for (size_t r = 0; r < batch; ++r) {
        const int32_t k = static_cast<int32_t>((offset + r) % 4000);
        const int64_t v = static_cast<int64_t>(offset + r + 1);
        chunk.data(0).SetInt4(r, k);
        chunk.data(1).SetInt8(r, v);
        expected[k].first += v;
        expected[k].second += 1;
      }
      chunk.SetCardinality(batch);
      ASSERT_TRUE(sink->Consume(chunk).ok());
    }

    ASSERT_TRUE(state->spilled);
    ASSERT_TRUE(sink->Finalize().ok());
    EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
    EXPECT_LE(state->pending_partitions.size(), HashAggState::kNumPartitions);
    EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);

    HashAggSource src(state, kOutputTypes);
    DataChunk out;
    out.Initialize(kOutputTypes, kStandardVectorSize);
    std::map<int32_t, std::pair<int64_t, int64_t>> actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        actual[out.data(0).GetInt4(r)] = {out.data(1).GetInt8(r),
                                          out.data(2).GetInt8(r)};
      }
    }
    src.Close();
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 2. Parallel spilled `HashAgg` (`CombineAndFinalizeParallel` Path A):
  //    4 spilled workers share 1 OS fd each (0 coordinator files), zero
  //    duplicate `pending_partitions`, exact results, and 0 files on finish.
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    CooperativeScheduler scheduler(CooperativeSchedulerConfig{
        .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.services.scheduler = &scheduler;
    ctx.config.max_parallel_workers = 4;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<HashAggState>(&ctx);
    auto global_sink = make_agg_sink(global_state, &ctx);

    constexpr size_t kWorkers = 4;
    constexpr size_t kRowsPerWorker = 4000;
    std::vector<std::unique_ptr<PhysicalSink>> workers;
    workers.reserve(kWorkers);
    std::map<int32_t, std::pair<int64_t, int64_t>> expected;

    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink->CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      for (size_t offset = 0; offset < kRowsPerWorker;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kRowsPerWorker - offset);
        DataChunk chunk;
        chunk.Initialize(kInputTypes, batch);
        for (size_t r = 0; r < batch; ++r) {
          // Overlap keys across workers so partial + raw partitions merge
          // across every worker segment.
          const int32_t k = static_cast<int32_t>((offset + r + w * 250) % 3500);
          const int64_t v = static_cast<int64_t>(w + 1) * 10 +
                            static_cast<int64_t>(offset + r);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetInt8(r, v);
          expected[k].first += v;
          expected[k].second += 1;
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    auto par_res = global_sink->CombineAndFinalizeParallel(&workers, 4);
    ASSERT_TRUE(par_res.ok()) << par_res.status().message();
    EXPECT_TRUE(par_res.value());
    workers.clear();

    // Strictly 1 backing file per spilled worker, 0 coordinator files!
    EXPECT_TRUE(global_state->spilled);
    EXPECT_EQ(engine.GetStats().active_stream_files, kWorkers);
    EXPECT_LE(global_state->pending_partitions.size(),
              HashAggState::kNumPartitions);
    EXPECT_EQ(global_state->spill_scratch_pool.UsedBytes(), 0u);

    HashAggSource src(global_state, kOutputTypes);
    DataChunk out;
    out.Initialize(kOutputTypes, kStandardVectorSize);
    std::map<int32_t, std::pair<int64_t, int64_t>> actual;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        actual[out.data(0).GetInt4(r)] = {out.data(1).GetInt8(r),
                                          out.data(2).GetInt8(r)};
      }
    }
    src.Close();
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 3. Serial `CombineWorkers` Case 2a with mixed spilled + unspilled workers
  //    and early `Close()` cancellation cleanup (`active_stream_files == 0`).
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<HashAggState>(&ctx);
    auto global_sink = make_agg_sink(global_state, &ctx);

    std::vector<std::unique_ptr<PhysicalSink>> workers;
    // Worker 0: spills heavily; Worker 1: stays resident (unspilled).
    for (size_t w = 0; w < 2; ++w) {
      auto ws = global_sink->CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      const size_t nrows = (w == 0) ? 4000u : 64u;
      for (size_t offset = 0; offset < nrows; offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, nrows - offset);
        DataChunk chunk;
        chunk.Initialize(kInputTypes, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k = static_cast<int32_t>(offset + r);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetInt8(r, static_cast<int64_t>(k));
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    ASSERT_TRUE(global_sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(global_sink->Finalize().ok());
    // Worker 0 (1 fd) + coordinator file for unspilled Worker 1 (1 fd) <= 2.
    EXPECT_LE(engine.GetStats().active_stream_files, 2u);
    EXPECT_LE(global_state->pending_partitions.size(),
              HashAggState::kNumPartitions);
    EXPECT_EQ(global_state->spill_scratch_pool.UsedBytes(), 0u);

    // Early close before draining must unlink every backing file cleanly.
    HashAggSource src(global_state, kOutputTypes);
    src.Close();
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  std::filesystem::remove_all(spill_root, ec);
}

TEST(AggRadixSortTest, DistinctSingleFdPartitionedSpillAndZeroCopyCombine) {
  const std::filesystem::path spill_root =
      std::filesystem::temp_directory_path() /
      "rocksql_distinct_single_fd_zero_copy_test";
  std::error_code ec;
  std::filesystem::remove_all(spill_root, ec);
  std::filesystem::create_directories(spill_root, ec);

  auto count_spill_files = [&]() -> size_t {
    size_t n = 0;
    std::error_code it_ec;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(spill_root, it_ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  };

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType text_t{TypeId::TEXT};
  const std::vector<LogicalType> kSchema{int4_t, text_t};
  constexpr uint64_t kTightWorkMem = kMinWorkMemBytes;

  // 1. Parallel spilled `Distinct` (`W = 4` spilled workers): zero-copy combine
  //    keeps strictly `<= W` OS backing files (0 coordinator files, 0 copies),
  //    at most `kNumPartitions` compacted pending partitions, exact dedup, and
  //    0 active files on completion.
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<DistinctState>(&ctx);
    auto global_sink =
        std::make_unique<DistinctSink>(global_state, kSchema, &ctx);

    constexpr size_t kWorkers = 4;
    constexpr size_t kRowsPerWorker = 1500;
    const std::string pad(80, 'd');

    std::vector<std::unique_ptr<PhysicalSink>> workers;
    workers.reserve(kWorkers);
    std::set<std::pair<std::optional<int32_t>, std::optional<std::string>>>
        expected;

    for (size_t w = 0; w < kWorkers; ++w) {
      auto ws = global_sink->CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      for (size_t offset = 0; offset < kRowsPerWorker;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kRowsPerWorker - offset);
        DataChunk chunk;
        chunk.Initialize(kSchema, batch);
        for (size_t r = 0; r < batch; ++r) {
          const size_t seq = offset + r;
          if ((seq % 250) == 0) {
            chunk.data(0).SetNull(r);
            chunk.data(1).SetNull(r);
            expected.insert({std::nullopt, std::nullopt});
          } else {
            const int32_t k = static_cast<int32_t>((seq + w * 200) % 1800);
            const std::string txt = pad + std::to_string(k);
            chunk.data(0).SetInt4(r, k);
            chunk.data(1).SetText(r, txt);
            expected.insert({k, txt});
          }
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    ASSERT_TRUE(global_sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(global_sink->Finalize().ok());

    EXPECT_TRUE(global_state->spilled);
    // Strictly <= W OS files (all 4 workers spilled -> 4 fds, 0 coordinator fds).
    EXPECT_LE(engine.GetStats().active_stream_files, kWorkers);
    EXPECT_GE(engine.GetStats().active_stream_files, 1u);
    EXPECT_LE(global_state->pending_partitions.size(),
              DistinctState::kNumPartitions);
    EXPECT_EQ(global_state->spill_scratch_pool.UsedBytes(), 0u);
    EXPECT_GT(global_state->tracker.SpilledBytesDisk(), 0u);

    DistinctSource src(global_state, kSchema);
    DataChunk out;
    out.Initialize(kSchema, kStandardVectorSize);
    std::set<std::pair<std::optional<int32_t>, std::optional<std::string>>>
        actual;
    size_t total_rows = 0;
    while (true) {
      auto sr = src.GetData(&out);
      ASSERT_TRUE(sr.ok()) << sr.status().message();
      if (sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        std::optional<int32_t> c0 =
            out.data(0).IsNull(r)
                ? std::nullopt
                : std::optional<int32_t>(out.data(0).GetInt4(r));
        std::optional<std::string> c1 =
            out.data(1).IsNull(r)
                ? std::nullopt
                : std::optional<std::string>(out.data(1).GetText(r));
        actual.insert({std::move(c0), std::move(c1)});
        ++total_rows;
      }
    }
    src.Close();

    EXPECT_EQ(total_rows, expected.size());
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  // 2. Mixed spilled + unspilled workers + early `Close()` cleanup.
  {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.config.work_mem_bytes = kTightWorkMem;
    ctx.config.spill_dir = spill_root.string();

    auto global_state = std::make_shared<DistinctState>(&ctx);
    auto global_sink =
        std::make_unique<DistinctSink>(global_state, kSchema, &ctx);
    const std::string pad(80, 'm');

    std::vector<std::unique_ptr<PhysicalSink>> workers;
    for (size_t w = 0; w < 2; ++w) {
      auto ws = global_sink->CreateWorkerSink();
      ASSERT_NE(ws, nullptr);
      const size_t nrows = (w == 0) ? 1500u : 24u;
      for (size_t offset = 0; offset < nrows; offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, nrows - offset);
        DataChunk chunk;
        chunk.Initialize(kSchema, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k = static_cast<int32_t>(offset + r + w * 5000);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetText(r, pad + std::to_string(k));
        }
        chunk.SetCardinality(batch);
        ASSERT_TRUE(ws->Consume(chunk).ok());
      }
      workers.push_back(std::move(ws));
    }

    ASSERT_TRUE(global_sink->CombineWorkerSinks(&workers).ok());
    workers.clear();
    ASSERT_TRUE(global_sink->Finalize().ok());
    EXPECT_LE(engine.GetStats().active_stream_files, 2u);
    EXPECT_LE(global_state->pending_partitions.size(),
              DistinctState::kNumPartitions);
    EXPECT_EQ(global_state->spill_scratch_pool.UsedBytes(), 0u);

    DistinctSource src(global_state, kSchema);
    src.Close();
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
  }

  std::filesystem::remove_all(spill_root, ec);
}

TEST(AggRadixSortTest, SetOpAndStreamAggSingleFdPartitionedSpill) {
  const std::filesystem::path spill_root =
      std::filesystem::temp_directory_path() /
      "rocksql_setop_streamagg_single_fd_test";
  std::error_code ec;
  std::filesystem::remove_all(spill_root, ec);
  std::filesystem::create_directories(spill_root, ec);

  auto count_spill_files = [&]() -> size_t {
    size_t n = 0;
    std::error_code it_ec;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(spill_root, it_ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  };

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType int8_t{TypeId::INT8};
  const LogicalType text_t{TypeId::TEXT};
  constexpr uint64_t kTightWorkMem = kMinWorkMemBytes;

  // 1. `SetOp` (`INTERSECT ALL` and `EXCEPT ALL`): depth-0 left + right share
  //    strictly 1 OS backing file (`active_stream_files == 1`), exact parity
  //    against in-memory execution, 0 scratch retained, and 0 files on finish.
  {
    const std::vector<LogicalType> kSetOpSchema{int4_t, text_t};
    const std::string pad(90, 's');

    auto run_setop = [&](SetOpKind kind, uint64_t work_mem,
                         bool check_single_fd) {
      RootMemoryPool mm(0);
      SpillEngine engine(spill_root.string());
      ExecContext ctx;
      ctx.services.memory_pool = &mm;
      ctx.services.spill_engine = &engine;
      ctx.config.work_mem_bytes = work_mem;
      ctx.config.spill_dir = spill_root.string();

      auto state = std::make_shared<SetOpState>(kind, kSetOpSchema, &ctx);
      SetOpSink left_sink(state, /*is_right=*/false, &ctx);
      SetOpSink right_sink(state, /*is_right=*/true, &ctx);

      // Left: keys 0..1199 (keys 0..399 appear twice).
      constexpr size_t kLeftRows = 1600;
      for (size_t offset = 0; offset < kLeftRows;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kLeftRows - offset);
        DataChunk chunk;
        chunk.Initialize(kSetOpSchema, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k = static_cast<int32_t>((offset + r) % 1200);
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetText(r, pad + std::to_string(k));
        }
        chunk.SetCardinality(batch);
        EXPECT_TRUE(left_sink.Consume(chunk).ok());
      }
      EXPECT_TRUE(left_sink.Finalize().ok());
      if (check_single_fd) {
        EXPECT_TRUE(state->spilled);
        EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
        EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);
      }

      // Right: keys 200..1399 (overlap 200..1199; 200..599 appear twice).
      constexpr size_t kRightRows = 1600;
      for (size_t offset = 0; offset < kRightRows;
           offset += kStandardVectorSize) {
        const size_t batch =
            std::min<size_t>(kStandardVectorSize, kRightRows - offset);
        DataChunk chunk;
        chunk.Initialize(kSetOpSchema, batch);
        for (size_t r = 0; r < batch; ++r) {
          const int32_t k = static_cast<int32_t>(200 + ((offset + r) % 1200));
          chunk.data(0).SetInt4(r, k);
          chunk.data(1).SetText(r, pad + std::to_string(k));
        }
        chunk.SetCardinality(batch);
        EXPECT_TRUE(right_sink.Consume(chunk).ok());
      }
      EXPECT_TRUE(right_sink.Finalize().ok());
      if (check_single_fd) {
        // Left + right depth-0 writers share ONE backing file (1 fd total).
        EXPECT_EQ(engine.GetStats().active_stream_files, 1u);
        EXPECT_EQ(state->spill_scratch_pool.UsedBytes(), 0u);
      }

      SetOpSource src(state, kSetOpSchema);
      DataChunk out;
      out.Initialize(kSetOpSchema, kStandardVectorSize);
      std::map<int32_t, int64_t> counts;
      while (true) {
        auto sr = src.GetData(&out);
        EXPECT_TRUE(sr.ok()) << sr.status().message();
        if (!sr.ok() || sr.value() == SourceResult::FINISHED) {
          break;
        }
        for (size_t r = 0; r < out.size(); ++r) {
          counts[out.data(0).GetInt4(r)] += 1;
        }
      }
      src.Close();

      EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
      EXPECT_EQ(count_spill_files(), 0u);
      EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
      return counts;
    };

    for (SetOpKind kind : {SetOpKind::INTERSECT, SetOpKind::INTERSECT_ALL,
                           SetOpKind::EXCEPT, SetOpKind::EXCEPT_ALL}) {
      auto expected = run_setop(kind, /*work_mem=*/64 * 1024 * 1024,
                                /*check_single_fd=*/false);
      auto spilled =
          run_setop(kind, /*work_mem=*/kTightWorkMem, /*check_single_fd=*/true);
      EXPECT_EQ(spilled, expected);
    }
  }

  // 2. `PhysicalStreamAgg` with spilled `COUNT(DISTINCT payload)`: parity
  //    against in-memory execution and `active_stream_files == 0` on finish.
  {
    const AggregateFunction* count_fn =
        FunctionRegistry::Instance().LookupAggregate("count");
    ASSERT_NE(count_fn, nullptr);
    const std::vector<LogicalType> kInSchema{int4_t, text_t};
    const std::vector<LogicalType> kOutSchema{int4_t, int8_t};
    const std::string pad(100, 'a');

    auto run_stream_agg = [&](uint64_t work_mem) {
      RootMemoryPool mm(0);
      SpillEngine engine(spill_root.string());
      ExecContext ctx;
      ctx.services.memory_pool = &mm;
      ctx.services.spill_engine = &engine;
      ctx.config.work_mem_bytes = work_mem;
      ctx.config.spill_dir = spill_root.string();

      std::vector<std::unique_ptr<PhysicalExpr>> gb;
      gb.push_back(std::make_unique<PhysicalColumnRefExpr>(0u, int4_t));
      std::vector<PhysicalAggSpec> aggs;
      {
        PhysicalAggSpec s;
        s.func = count_fn;
        s.return_type = int8_t;
        s.is_distinct = true;
        s.args.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, text_t));
        aggs.push_back(std::move(s));
      }

      PhysicalStreamAgg op(std::move(gb), std::move(aggs), kOutSchema, &ctx);
      std::map<int32_t, int64_t> out_map;
      DataChunk out;

      for (int32_t grp = 0; grp < 3; ++grp) {
        constexpr size_t kRowsPerGroup = 1600;
        for (size_t offset = 0; offset < kRowsPerGroup;
             offset += kStandardVectorSize) {
          const size_t batch =
              std::min<size_t>(kStandardVectorSize, kRowsPerGroup - offset);
          DataChunk in;
          in.Initialize(kInSchema, batch);
          for (size_t r = 0; r < batch; ++r) {
            const size_t uniq = (offset + r) % (900 + grp * 100);
            in.data(0).SetInt4(r, grp);
            in.data(1).SetText(r, pad + std::to_string(uniq));
          }
          in.SetCardinality(batch);
          auto er = op.Execute(in, &out);
          EXPECT_TRUE(er.ok()) << er.status().message();
          for (size_t r = 0; r < out.size(); ++r) {
            out_map[out.data(0).GetInt4(r)] = out.data(1).GetInt8(r);
          }
        }
      }

      auto dr = op.Drain(&out);
      EXPECT_TRUE(dr.ok()) << dr.status().message();
      for (size_t r = 0; r < out.size(); ++r) {
        out_map[out.data(0).GetInt4(r)] = out.data(1).GetInt8(r);
      }
      op.Close();

      EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
      EXPECT_EQ(count_spill_files(), 0u);
      EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
      return out_map;
    };

    auto expected = run_stream_agg(64 * 1024 * 1024);
    auto spilled = run_stream_agg(kTightWorkMem);
    EXPECT_EQ(spilled, expected);
    ASSERT_EQ(spilled.size(), 3u);
    EXPECT_EQ(spilled[0], 900);
    EXPECT_EQ(spilled[1], 1000);
    EXPECT_EQ(spilled[2], 1100);
  }

  std::filesystem::remove_all(spill_root, ec);
}

TEST(AggRadixSortTest,
     RecursiveUnionSingleFdMultiIterationCandUnlinkAndParity) {
  const std::filesystem::path spill_root =
      std::filesystem::temp_directory_path() /
      "rocksql_recursive_union_single_fd_test";
  std::error_code ec;
  std::filesystem::remove_all(spill_root, ec);
  std::filesystem::create_directories(spill_root, ec);

  auto count_spill_files = [&]() -> size_t {
    size_t n = 0;
    std::error_code it_ec;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(spill_root, it_ec)) {
      if (entry.is_regular_file() &&
          entry.path().filename().string().ends_with(".spill")) {
        ++n;
      }
    }
    return n;
  };

  const LogicalType int4_t{TypeId::INT4};
  const LogicalType text_t{TypeId::TEXT};
  const std::vector<LogicalType> kOutTypes{int4_t, text_t};
  const std::vector<ColumnSchema> kOutSchema{{"id", int4_t}, {"pad", text_t}};
  constexpr uint64_t kCteId = 42;
  const std::string pad(120, 'r');

  // Anchor: 700 rows `(0..699, pad)` — exceeds `work_mem = 64 KiB` immediately.
  std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> anchor_rows;
  anchor_rows.reserve(700);
  for (int32_t i = 0; i < 700; ++i) {
    std::vector<std::unique_ptr<PhysicalExpr>> row;
    row.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(i)));
    row.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeText(pad)));
    anchor_rows.push_back(std::move(row));
  }
  PhysicalValuesNode anchor_plan(kOutSchema, std::move(anchor_rows));

  // Recursive term: `SELECT (id + 350) % 2100, pad FROM worktable(42)`.
  // Runs 5 spilled fixpoint iterations discovering 350 novel rows per step
  // (`0..2099`) plus overlapping duplicates that MUST unlink every iteration.
  std::vector<std::unique_ptr<PhysicalExpr>> proj_exprs;
  proj_exprs.push_back(std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::MOD, int4_t,
      std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::ADD, int4_t,
          std::make_unique<PhysicalColumnRefExpr>(0u, int4_t),
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(350))),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(2100))));
  proj_exprs.push_back(std::make_unique<PhysicalColumnRefExpr>(1u, text_t));

  PhysicalProjectionNode recursive_plan(
      std::move(proj_exprs), kOutSchema,
      std::make_unique<PhysicalWorkTableScanNode>(kCteId, "rec", "rec",
                                                  kOutSchema));

  auto run_recursive = [&](uint64_t work_mem, uint64_t* out_peak_active_files) {
    RootMemoryPool mm(0);
    SpillEngine engine(spill_root.string());
    ExecContext ctx;
    ctx.services.memory_pool = &mm;
    ctx.services.spill_engine = &engine;
    ctx.state.work_table_registry = std::make_shared<
        std::unordered_map<uint64_t, std::shared_ptr<WorkingTableState>>>();
    ctx.config.work_mem_bytes = work_mem;
    ctx.config.spill_dir = spill_root.string();

    RecursiveUnionSource src(kCteId, /*union_all=*/false, kOutTypes,
                             &anchor_plan, &recursive_plan,
                             /*plan_node=*/nullptr, /*txn=*/nullptr,
                             /*catalog=*/nullptr, /*tel=*/nullptr, &ctx);

    DataChunk out;
    std::set<int32_t> seen_ids;
    size_t total_rows = 0;
    uint64_t peak_active_files = 0;
    while (true) {
      auto sr = src.GetData(&out);
      EXPECT_TRUE(sr.ok()) << sr.status().message();
      peak_active_files =
          std::max(peak_active_files, engine.GetStats().active_stream_files);
      if (!sr.ok() || sr.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < out.size(); ++r) {
        seen_ids.insert(out.data(0).GetInt4(r));
        ++total_rows;
      }
    }
    src.Close();

    if (out_peak_active_files != nullptr) {
      *out_peak_active_files = peak_active_files;
    }
    EXPECT_EQ(total_rows, seen_ids.size());
    EXPECT_EQ(engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(count_spill_files(), 0u);
    EXPECT_EQ(mm.QueryCurrentBytes(), 0u);
    return seen_ids;
  };

  uint64_t in_mem_peak_files = 0;
  auto expected = run_recursive(64 * 1024 * 1024, &in_mem_peak_files);
  EXPECT_EQ(in_mem_peak_files, 0u);
  ASSERT_EQ(expected.size(), 2100u);

  uint64_t spilled_peak_files = 0;
  auto spilled = run_recursive(kMinWorkMemBytes, &spilled_peak_files);
  EXPECT_EQ(spilled, expected);
  // Across 5 spilled iterations: `seen_partitions_` (1 fd) + unlinked-per-iter
  // `cand_partitions_` (<= 1 fd, never retained across iterations) stays
  // strictly bounded (`<= 2` active stream files, vs 32+ previously).
  EXPECT_GE(spilled_peak_files, 1u);
  EXPECT_LE(spilled_peak_files, 2u);

  std::filesystem::remove_all(spill_root, ec);
}

}  // namespace
}  // namespace rocksql
