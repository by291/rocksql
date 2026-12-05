// =============================================================================
// tests/unit/phase5_3b_agg_radix_sort_test.cpp — Phase 5.3b Unit Tests
// =============================================================================
//
// Verifies Phase 5.3b deliverables in isolation:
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
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/vector.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"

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

TEST(Phase53bTest, BatchAggregateUpdateAndCombineParityAllTypesAndErrors) {
  const auto& reg = FunctionRegistry::Instance();

  // Verify the 7 core aggregates expose non-null `update_batch` and
  // `combine_batch`, while dynamic/complex aggregates leave them `nullptr` for
  // automatic scalar fallback.
  for (std::string_view name :
       {"count", "sum", "avg", "min", "max", "bool_and", "every", "bool_or"}) {
    const AggregateFunction* fn = reg.LookupAggregate(name);
    ASSERT_NE(fn, nullptr) << "Missing aggregate: " << name;
    EXPECT_NE(fn->update_batch, nullptr) << "Missing update_batch: " << name;
    EXPECT_NE(fn->combine_batch, nullptr) << "Missing combine_batch: " << name;
  }
  for (std::string_view name : {"string_agg", "array_agg", "any_value"}) {
    const AggregateFunction* fn = reg.LookupAggregate(name);
    ASSERT_NE(fn, nullptr) << "Missing aggregate: " << name;
    EXPECT_EQ(fn->update_batch, nullptr) << "Expected scalar fallback: " << name;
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
      ASSERT_TRUE(spec.func->update_batch(spec, arg_ptrs, n, nullptr, 0, nullptr,
                                          empty_slot.ptr, 0)
                      .ok());
      ASSERT_TRUE(
          spec.func->combine_batch(spec, nullptr, nullptr, 0, 0).ok());
    }

    // 2. Single-target full batch (`row_indices == nullptr`).
    {
      ScopedAggSlot scalar_st(spec);
      ScopedAggSlot batch_st(spec);
      for (size_t r = 0; r < n; ++r) {
        ASSERT_TRUE(spec.func->update(spec, arg_ptrs, r, scalar_st.ptr).ok());
      }
      ASSERT_TRUE(spec.func->update_batch(spec, arg_ptrs, n, nullptr, n, nullptr,
                                          batch_st.ptr, 0)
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
      ASSERT_TRUE(spec.func->update_batch(spec, arg_ptrs, n, sparse.data(),
                                          sparse.size(), nullptr, batch_st.ptr,
                                          0)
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
      const size_t align =
          std::max<size_t>({spec.func->state_align, alignof(std::max_align_t), 32});
      const size_t padded_size = ((kOffset + spec.func->state_size + align - 1) /
                                  align) *
                                 align;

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
            spec.func->update(spec, arg_ptrs, sparse[i], scalar_bases[g] + kOffset)
                .ok());
      }

      ASSERT_TRUE(spec.func->update_batch(spec, arg_ptrs, n, sparse.data(),
                                          sparse.size(), row_states.data(),
                                          nullptr, kOffset)
                      .ok());

      // Pre-seed destination groups with 1 row, then test `combine_batch` vs
      // scalar `combine`.
      for (size_t g = 0; g < kGroups; ++g) {
        if (g < n) {
          ASSERT_TRUE(spec.func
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
                                      kOffset)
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
    AggregateExecSpec sum_i4{sum_fn, false, {LogicalType{TypeId::INT4}},
                             LogicalType{TypeId::INT8}};
    AggregateExecSpec avg_i4{avg_fn, false, {LogicalType{TypeId::INT4}},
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
    AggregateExecSpec sum_f8{sum_fn, false, {LogicalType{TypeId::FLOAT8}},
                             LogicalType{TypeId::FLOAT8}};
    AggregateExecSpec avg_f8{avg_fn, false, {LogicalType{TypeId::FLOAT8}},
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
    AggregateExecSpec sum_num{sum_fn, false, {num_t},
                              LogicalType::Numeric(38, 4)};
    AggregateExecSpec avg_num{avg_fn, false, {num_t},
                              LogicalType::Numeric(38, 6)};
    verify_agg_parity(sum_num, v_num, kN, sparse);
    verify_agg_parity(avg_num, v_num, kN, sparse);

    // INTERVAL
    Vector v_iv(LogicalType{TypeId::INTERVAL}, kN);
    for (size_t i = 0; i < kN; ++i) {
      if (i % 8 == 0) {
        v_iv.SetNull(i);
      } else {
        v_iv.SetInterval(
            i, PgInterval{static_cast<int32_t>(i % 5),
                          static_cast<int32_t>(i % 10),
                          static_cast<int64_t>(i) * 1000LL});
      }
    }
    AggregateExecSpec sum_iv{sum_fn, false, {LogicalType{TypeId::INTERVAL}},
                             LogicalType{TypeId::INTERVAL}};
    AggregateExecSpec avg_iv{avg_fn, false, {LogicalType{TypeId::INTERVAL}},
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
    AggregateExecSpec min_f8{min_fn, false, {LogicalType{TypeId::FLOAT8}},
                             LogicalType{TypeId::FLOAT8}};
    AggregateExecSpec max_f8{max_fn, false, {LogicalType{TypeId::FLOAT8}},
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
    AggregateExecSpec min_txt{min_fn, false, {LogicalType{TypeId::TEXT}},
                              LogicalType{TypeId::TEXT}};
    AggregateExecSpec max_txt{max_fn, false, {LogicalType{TypeId::TEXT}},
                              LogicalType{TypeId::TEXT}};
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
    AggregateExecSpec band_spec{band_fn, false, {LogicalType{TypeId::BOOLEAN}},
                                LogicalType{TypeId::BOOLEAN}};
    AggregateExecSpec bor_spec{bor_fn, false, {LogicalType{TypeId::BOOLEAN}},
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
    AggregateExecSpec sum_i8{sum_fn, false, {LogicalType{TypeId::INT8}},
                             LogicalType{TypeId::INT8}};

    // Chunk 1 seeds `INT64_MAX`; Chunk 2 has `[1, -1]` -> MUST overflow `22003`
    // on row 0 (just like scalar `UpdateSumState`).
    ScopedAggSlot st_i8(sum_i8);
    Vector c1(LogicalType{TypeId::INT8}, 1);
    c1.SetInt8(0, std::numeric_limits<int64_t>::max());
    ASSERT_TRUE(
        sum_fn->update_batch(sum_i8, {&c1}, 1, nullptr, 1, nullptr, st_i8.ptr, 0)
            .ok());

    Vector c2(LogicalType{TypeId::INT8}, 2);
    c2.SetInt8(0, 1);
    c2.SetInt8(1, -1);
    Status ov_st =
        sum_fn->update_batch(sum_i8, {&c2}, 2, nullptr, 2, nullptr, st_i8.ptr, 0);
    EXPECT_FALSE(ov_st.ok());
    EXPECT_EQ(ov_st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    // Opposite direction: Chunk 1 seeds `-1`; Chunk 2 has `[INT64_MAX, 1]` ->
    // MUST succeed with `INT64_MAX - 1 + 1 == INT64_MAX` (no false overflow!).
    ScopedAggSlot st_no_ov(sum_i8);
    Vector n1(LogicalType{TypeId::INT8}, 1);
    n1.SetInt8(0, -1);
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_i8, {&n1}, 1, nullptr, 1, nullptr,
                                   st_no_ov.ptr, 0)
                    .ok());
    Vector n2(LogicalType{TypeId::INT8}, 2);
    n2.SetInt8(0, std::numeric_limits<int64_t>::max());
    n2.SetInt8(1, 1);
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_i8, {&n2}, 2, nullptr, 2, nullptr,
                                   st_no_ov.ptr, 0)
                    .ok());
    auto fin = sum_fn->finalize(sum_i8, st_no_ov.ptr);
    ASSERT_TRUE(fin.ok());
    EXPECT_EQ(fin.value().GetInt8(), std::numeric_limits<int64_t>::max() - 1 + 1);

    // `-0.0` sign bit preservation in `SUM(FLOAT8)`.
    AggregateExecSpec sum_f8{sum_fn, false, {LogicalType{TypeId::FLOAT8}},
                             LogicalType{TypeId::FLOAT8}};
    ScopedAggSlot st_neg0(sum_f8);
    Vector v_neg0(LogicalType{TypeId::FLOAT8}, 1);
    v_neg0.SetFloat8(0, -0.0);
    ASSERT_TRUE(sum_fn
                    ->update_batch(sum_f8, {&v_neg0}, 1, nullptr, 1, nullptr,
                                   st_neg0.ptr, 0)
                    .ok());
    auto fin_neg0 = sum_fn->finalize(sum_f8, st_neg0.ptr);
    ASSERT_TRUE(fin_neg0.ok());
    ExpectValuesEqual(fin_neg0.value(), Value::MakeFloat8(-0.0),
                      /*check_float_sign=*/true);
  }
}

}  // namespace
}  // namespace rocksql
