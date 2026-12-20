#pragma once

// =============================================================================
// function/cagg_refresh_provider.hpp — Abstract CAGG Window-Refresh Provider
// =============================================================================
//
// Decouples `src/function/builtins/pg_catalog.cpp`'s built-in SQL function
// `rocksql_refresh_continuous_aggregate(mv_name, start, finish)` from
// `src/server/continuous_agg_manager.hpp`, preserving strict acyclic layering
// (`src/function/` has zero `server/`, `execution/`, or `txn/txn.hpp` deps).
// =============================================================================

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "common/types/value.hpp"

namespace rocksql {

// Non-owning abstract interface implemented by `ContinuousAggManager` and
// threaded into `FunctionContext::cagg_refresh_provider`.
class CaggRefreshProvider {
 public:
  virtual ~CaggRefreshProvider() = default;

  // Synchronously recomputes all buckets of Continuous Aggregate `mv_name`
  // (unqualified or `schema.name`, resolved via `search_path`) overlapping
  // `[window_start, window_end)` (`std::nullopt` = open-ended bound), clamped
  // against persisted raw-TTL retention cutoff.
  //
  // Returns the number of materialized buckets refreshed (`INT8`).
  //
  // Transaction & concurrency safety guards enforced by the implementation:
  //   - `is_read_only_txn` -> `25006` (`READ_ONLY_SQL_TRANSACTION`)
  //   - `in_explicit_txn` or any held lock on `outer_txn_id` -> `25001`
  //     (`ACTIVE_SQL_TRANSACTION`)
  //   - `is_parallel_worker` -> `0A000` (`FEATURE_NOT_SUPPORTED`)
  [[nodiscard]] virtual Result<int64_t> RefreshWindow(
      std::string_view mv_name, std::span<const std::string> search_path,
      const std::optional<Value>& window_start,
      const std::optional<Value>& window_end, bool in_explicit_txn,
      bool is_read_only_txn, bool is_parallel_worker,
      uint64_t outer_txn_id) = 0;
};

}  // namespace rocksql
