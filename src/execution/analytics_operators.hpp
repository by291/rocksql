#pragma once

// =============================================================================
// execution/analytics_operators.hpp — Analytical & Join Operators Umbrella
// =============================================================================
//
// Backwards-compatible umbrella re-exporting all split analytical operator
// family headers:
//   - `execution/sort_topn_operators.hpp`:         Sort & bounded TopN
//   - `execution/hash_agg_distinct_operators.hpp`: Distinct & HashAgg
//   - `execution/join_operators.hpp`:              Hash, NLJ, INLJ & Merge Join
//   - `execution/window_setop_operators.hpp`:      SetOp & Window
//   - `execution/cte_subquery_operators.hpp`:      CTE, RecursiveUnion & Apply
//
// Individual operator implementations under `src/execution/operators/` include
// only their own family header to keep incremental rebuild fan-out minimal.
// =============================================================================

#include "execution/cte_subquery_operators.hpp"
#include "execution/hash_agg_distinct_operators.hpp"
#include "execution/join_operators.hpp"
#include "execution/sort_topn_operators.hpp"
#include "execution/window_setop_operators.hpp"
