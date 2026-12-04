#pragma once

// =============================================================================
// execution/operators/analytics_operators.hpp — Analytical & Join Operators Umbrella
// =============================================================================
//
// Backwards-compatible umbrella re-exporting all split analytical operator
// family headers:
//   - `execution/operators/sort_topn_operators.hpp`:         Sort & bounded TopN
//   - `execution/operators/hash_agg_distinct_operators.hpp`: Distinct & HashAgg
//   - `execution/operators/join_operators.hpp`:              Hash, NLJ, INLJ & Merge Join
//   - `execution/operators/window_setop_operators.hpp`:      SetOp & Window
//   - `execution/operators/cte_subquery_operators.hpp`:      CTE, RecursiveUnion & Apply
//
// Individual operator implementations under `src/execution/operators/` include
// only their own family header to keep incremental rebuild fan-out minimal.
// =============================================================================

#include "execution/operators/cte_subquery_operators.hpp"
#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/operators/sort_topn_operators.hpp"
#include "execution/operators/stream_agg_distinct_operators.hpp"
#include "execution/operators/window_setop_operators.hpp"
