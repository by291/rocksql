#pragma once

// =============================================================================
// tests/unit/columnar_pax_test_helpers.hpp — Shared PAX Unit Test Helpers
// =============================================================================
//
// Provides temp-dir lifecycle, pushed-predicate construction, and JSONB parsing
// helpers shared across the split `ColumnarPaxTest` translation units
// (`columnar_pax_test.cpp`, `columnar_pax_codec_integrity_test.cpp`, and
// `columnar_pax_scan_zonemap_test.cpp`).
//
// Strictly free of `parser/`, `binder/`, `optimizer/`, `ddl/`, and `server/`
// includes to satisfy `rocksql_execution_tests` layer isolation.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "storage/scan_predicate.hpp"
#include "tests/common/test_temp_dir.hpp"

namespace rocksql::test_helpers {

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) : dir_(prefix) {
    EXPECT_TRUE(dir_.CreateDir());
  }

  [[nodiscard]] std::string File(const std::string& name) const {
    return (dir_.path() / name).string();
  }

 private:
  test::ScopedTempDir dir_;
};

// Helper creating a `PushedColumnPredicate` and populating its MemComparable
// encodings with strict type/scale validation.
inline PushedColumnPredicate MakePred(uint32_t col_idx, uint32_t col_id,
                                      const LogicalType& col_type,
                                      ScanPredOp op, Value lo = Value::Null(),
                                      Value hi = Value::Null(),
                                      std::vector<Value> in_vals = {}) {
  PushedColumnPredicate pred;
  pred.col_idx = col_idx;
  pred.col_id = col_id;
  pred.op = op;
  pred.literal = std::move(lo);
  pred.literal_hi = std::move(hi);
  pred.in_values = std::move(in_vals);
  const Status st = PopulatePushedPredicateEncodings(col_type, &pred);
  EXPECT_TRUE(st.ok()) << st.message();
  return pred;
}

inline Value MakeJsonbValue(std::string_view json_text) {
  auto res = Value::ParseFromText(TypeId::JSONB, json_text);
  EXPECT_TRUE(res.ok()) << res.status().message();
  return std::move(res).value();
}

}  // namespace rocksql::test_helpers
