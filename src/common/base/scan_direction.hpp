#pragma once

// =============================================================================
// common/base/scan_direction.hpp — Shared Logical Key Scan Direction
// =============================================================================
//
// Defines `ScanDirection` in `common/base/` so both
// `runtime/resource/sorted_spill_file.hpp` and `storage/scan_options.hpp`
// (plus upper txn, planner, optimizer, and execution layers) share one
// canonical definition without violating acyclic `common -> storage` layering
// rules.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

#include <cstdint>

namespace rocksql {

// Logical key scan direction shared across spilled runs, `TxnWriteBuffer`,
// `TxnIterator`, `Transaction::ScanRange`, and `IndexScanSpec`.
enum class ScanDirection : uint8_t {
  FORWARD = 0,
  BACKWARD = 1,
};

}  // namespace rocksql
