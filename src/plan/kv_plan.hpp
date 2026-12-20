#pragma once

// =============================================================================
// plan/kv_plan.hpp — Zero-Txn, Zero-Pipeline Direct KV Execution Plan IR
// =============================================================================
//
// Binder-free physical IR compiled from a verified `libpg_query` `SelectStmt`
// AST (`TryCompileKvDirectPlan`) and cached permanently on
// `ExtendedQueryRegistry::PreparedStatement` (and reused post-parse on Simple
// Query). Executes directly against `KvStore` without `TxnManager::Begin`,
// `Catalog` snapshot acquisition, `MetadataLockPlanner`, `PlanCacheManager`,
// `PipelineBuilder`, `QueryMemoryPool`, or `DataChunk`.
//
// Layer Isolation:
//   - Lives in `rocksql_plan` (`src/plan/`).
//   - Strictly FREE of `binder/`, `parser/`, `optimizer/`, `execution/`,
//     `storage/`, and `server/` includes.
// =============================================================================

#include <cstdint>
#include <vector>

#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "plan/plan_types.hpp"

namespace rocksql {

// Supported direct-execution scalar KV operations (`rocksql_kv_*`).
enum class KvDirectOp : uint8_t {
  GET = 0,
  GET_BYTES = 1,
  PUT = 2,
  PUT_BYTES = 3,
  DEL = 4,
  DEL_PREFIX = 5,
  EXISTS = 6,
  TTL = 7,
  EXPIRE = 8,
  INCR = 9,
  CAS = 10,
  CAS_BYTES = 11,
  MGET = 12,
  MGET_BYTES = 13,
  MPUT = 14,
  MPUT_BYTES = 15,
};

// Single argument binding for `KvDirectPlan`: either a positional `$N`
// parameter (`param_index >= 1`) or a pre-coerced constant `Value` literal
// (`param_index == 0`).
struct KvArgSource {
  uint32_t param_index = 0;
  Value literal_value;
  LogicalType expected_type;
};

// Immutable compiled plan for a top-level single-expression `SELECT
// rocksql_kv_<op>(...)` query. Touches zero catalog objects, so it never
// invalidates on table, view, or schema DDL.
struct KvDirectPlan {
  KvDirectOp op = KvDirectOp::GET;
  bool is_mutating = false;
  std::vector<KvArgSource> args;
  ColumnSchema output_column;
  std::vector<LogicalType> param_types;
};

}  // namespace rocksql
