#pragma once

// =============================================================================
// tests/unit/agg_radix_sort_test_helpers.hpp — Shared Agg/Radix Test Helpers
// =============================================================================
//
// Provides the RAII aligned aggregate state slot and SQL value equality helper
// shared across the split `AggRadixSortTest` translation units
// (`agg_radix_sort_test.cpp` and `agg_numeric_bounded_spill_test.cpp`).
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>

#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "function/aggregate_function.hpp"

namespace rocksql::test_helpers {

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
inline void ExpectValuesEqual(const Value& actual, const Value& expected,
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

}  // namespace rocksql::test_helpers
