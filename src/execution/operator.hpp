#pragma once

// =============================================================================
// execution/operator.hpp — Push-Based Vectorized Physical Operator Umbrella
// =============================================================================
//
// Backwards-compatible umbrella header re-exporting all split operator headers:
//   - `execution/operator_base.hpp`:       Base interfaces & `QueryResultSink`
//   - `execution/operators/scan_operators.hpp`:      Scan, streaming, lock & union ops
//   - `execution/operators/dml_operators.hpp`:       DML sinks (`Insert`/`Update`/`Delete`)
//   - `execution/operators/analytics_operators.hpp`: Blocking sort/distinct/agg & joins
//
// Individual operator implementations under `src/execution/operators/` include
// only their specific category header to keep incremental rebuild fanout small.
// =============================================================================

#include "execution/operators/analytics_operators.hpp"
#include "execution/operators/dml_operators.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/scan_operators.hpp"
