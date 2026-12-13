#pragma once

// =============================================================================
// optimizer/psp_dispatcher.hpp — Parameter-Sensitive Plan Cache (PSP) Analysis
// =============================================================================
//
// Detects prepared statements whose optimal physical plan depends on runtime
// bound parameter selectivity (skewed MCV equality predicates, histogram-backed
// range predicates, and paired `BETWEEN $1 AND $2` ranges over indexed or
// joined columns) and classifies incoming bound parameter vectors into compact
// 2-bit-per-parameter selectivity buckets in O(log N) with zero allocations.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/types/value.hpp"

namespace rocksql {

// Selectivity bucket assigned per tracked sensitive parameter (2 bits each).
enum class PspSelectivityBucket : uint8_t {
  NULL_VAL = 0,  // SQL NULL or uncastable parameter
  LOW = 1,       // sel < 0.01  (highly selective -> IndexScan / INLJ)
  MEDIUM = 2,    // 0.01 <= sel < 0.15
  HIGH = 3,      // sel >= 0.15 (broad match -> SeqScan / HashJoin)
};

// Discriminator for single-predicate, paired two-sided range, and `= ANY($p)`
// array-parameter PSP specs.
enum class PspSpecKind : uint8_t {
  SINGLE = 0,  // `col <op> $p` (`EQ`, `LT`, `LTE`, `GT`, `GTE`) or `IN` item
  RANGE_PAIR = 1,  // `col >/>= $p_low AND col </<= $p_high` (`BETWEEN`)
  ANY_ARRAY = 2,   // `col = ANY($p)` where `$p` is a bound `ARRAY` parameter
};

// One sensitive parameterized predicate tracked by `PspStatementProfile`.
// All `param_idx` fields are 1-based, matching `BoundParamExpr::param_idx`.
struct PspTrackedSpec {
  PspSpecKind kind = PspSpecKind::SINGLE;
  uint32_t table_id = 0;
  uint32_t col_id = 0;
  LogicalType col_type{TypeId::INVALID};
  LogicalType cmp_type{TypeId::INVALID};
  LogicalType high_cmp_type{TypeId::INVALID};
  uint32_t param_idx = 0;       // 1-based (`low_param_idx` for RANGE_PAIR)
  BinaryOp op = BinaryOp::EQ;   // Valid for SINGLE
  uint32_t high_param_idx = 0;  // 1-based (valid for RANGE_PAIR)
  bool low_inclusive = true;
  bool high_inclusive = true;
  bool is_leading_pk = false;
};

// Cached sensitivity profile attached to a `PreparedStatement`'s
// `PlanCacheState` and invalidated alongside catalog/stats/GUC epochs.
struct PspStatementProfile {
  static constexpr size_t kMaxTrackedParams = 3;
  static constexpr uint64_t kMinTableRows = 100;
  static constexpr double kMinMcvFreq = 0.05;
  static constexpr double kMinMcvSkewRatio = 5.0;
  static constexpr double kLowSelectivityThreshold = 0.01;
  static constexpr double kHighSelectivityThreshold = 0.15;

  bool is_sensitive = false;
  std::vector<PspTrackedSpec> specs;
};

// Analyzes `stmt` against MVCC-visible indexes (`created_commit_ts <=
// snapshot_read_ts`) and catalog `TableStats`/`ColumnStats`, returning a
// deterministic `PspStatementProfile`. Non-sensitive queries return
// `is_sensitive == false` with empty `specs`.
[[nodiscard]] PspStatementProfile AnalyzePspSensitivity(
    const BoundStatement& stmt, const CatalogView& catalog,
    uint64_t snapshot_read_ts);

// Classifies `bound_params` against `profile` into a packed 2-bit-per-spec
// `uint32_t` bucket key using `CostModel::EstimateColumnParamSelectivity` and
// `CostModel::EstimateColumnRangeSelectivity`.
[[nodiscard]] uint32_t ClassifyPspBucket(const PspStatementProfile& profile,
                                         const std::vector<Value>& bound_params,
                                         const CatalogView& catalog);

}  // namespace rocksql
