#pragma once

// =============================================================================
// txn/lock_mode.hpp — Row Lock & PostgreSQL 6-Mode MDL Conflict Algebra
// =============================================================================
//
// Lightweight leaf header defining lock strength enums, wait policies,
// resource categories, and the constexpr PostgreSQL 6-mode conflict/dominance/
// lattice-join matrix so upstream layers (`parser`, `binder`, `planner`,
// `server/mdl`) never pull in `txn/lock_manager.hpp` (mutexes, CVs, hash maps).
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

#include <array>
#include <cstdint>

namespace rocksql {

// Row-level and PostgreSQL-compatible 6-mode metadata lock strength.
//
// `TUPLE` row locks restrict themselves to `SHARE` (`ACCESS_SHARE`) and
// `EXCLUSIVE` (`ACCESS_EXCLUSIVE`), whose conflict bitmasks reproduce the exact
// 2-mode row-lock compatibility matrix.
enum class RowLockMode : uint8_t {
  ACCESS_SHARE = 1,            // PG AccessShareLock       (TUPLE: ShareLock)
  ROW_EXCLUSIVE = 2,           // PG RowExclusiveLock      (DML target/FK child)
  SHARE_UPDATE_EXCLUSIVE = 3,  // PG ShareUpdateExclusiveLock (ANALYZE/STATS)
  SHARE_LOCK = 4,              // PG ShareLock             (self-compatible)
  SHARE_ROW_EXCLUSIVE = 5,     // PG ShareRowExclusiveLock (CREATE INDEX/FK)
  ACCESS_EXCLUSIVE = 6,        // PG AccessExclusiveLock   (TUPLE: ExclusiveLock)

  // Backward-compatible aliases for TUPLE row locks and 2-mode callers.
  SHARE = ACCESS_SHARE,
  EXCLUSIVE = ACCESS_EXCLUSIVE,
};

// Returns the canonical PostgreSQL lock mode name for structured diagnostics.
[[nodiscard]] constexpr const char* RowLockModeName(RowLockMode mode) noexcept {
  switch (mode) {
    case RowLockMode::ACCESS_SHARE:
      return "AccessShareLock";
    case RowLockMode::ROW_EXCLUSIVE:
      return "RowExclusiveLock";
    case RowLockMode::SHARE_UPDATE_EXCLUSIVE:
      return "ShareUpdateExclusiveLock";
    case RowLockMode::SHARE_LOCK:
      return "ShareLock";
    case RowLockMode::SHARE_ROW_EXCLUSIVE:
      return "ShareRowExclusiveLock";
    case RowLockMode::ACCESS_EXCLUSIVE:
      return "AccessExclusiveLock";
  }
  return "UnknownLock";
}

// Returns the single bitmask bit representing `mode` (bits 1..6 fit in uint8_t).
[[nodiscard]] constexpr uint8_t LockModeBit(RowLockMode mode) noexcept {
  return static_cast<uint8_t>(1u << static_cast<uint8_t>(mode));
}

// Symmetric conflict bitmask for `mode` across all 6 lock strengths:
//   - ACCESS_SHARE (1)           conflicts with {6}
//   - ROW_EXCLUSIVE (2)          conflicts with {4, 5, 6}
//   - SHARE_UPDATE_EXCLUSIVE (3) conflicts with {3, 4, 5, 6}
//   - SHARE_LOCK (4)             conflicts with {2, 3, 5, 6}
//   - SHARE_ROW_EXCLUSIVE (5)    conflicts with {2, 3, 4, 5, 6}
//   - ACCESS_EXCLUSIVE (6)       conflicts with {1, 2, 3, 4, 5, 6}
[[nodiscard]] constexpr uint8_t LockConflictMask(RowLockMode mode) noexcept {
  constexpr uint8_t kB1 = LockModeBit(RowLockMode::ACCESS_SHARE);
  constexpr uint8_t kB2 = LockModeBit(RowLockMode::ROW_EXCLUSIVE);
  constexpr uint8_t kB3 = LockModeBit(RowLockMode::SHARE_UPDATE_EXCLUSIVE);
  constexpr uint8_t kB4 = LockModeBit(RowLockMode::SHARE_LOCK);
  constexpr uint8_t kB5 = LockModeBit(RowLockMode::SHARE_ROW_EXCLUSIVE);
  constexpr uint8_t kB6 = LockModeBit(RowLockMode::ACCESS_EXCLUSIVE);

  constexpr std::array<uint8_t, 7> kTable = {
      0u,
      kB6,
      static_cast<uint8_t>(kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB3 | kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB2 | kB3 | kB5 | kB6),
      static_cast<uint8_t>(kB2 | kB3 | kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB1 | kB2 | kB3 | kB4 | kB5 | kB6),
  };

  const uint8_t idx = static_cast<uint8_t>(mode);
  return (idx < kTable.size()) ? kTable[idx] : kTable[6];
}

// Bitmask of held modes that dominate `mode` for re-entrancy checks (i.e., if
// `(held_mask & LockDominatedByMask(mode)) != 0`, the transaction already holds
// `mode` or a strictly stronger mode covering all its conflicts).
[[nodiscard]] constexpr uint8_t LockDominatedByMask(RowLockMode mode) noexcept {
  constexpr uint8_t kB1 = LockModeBit(RowLockMode::ACCESS_SHARE);
  constexpr uint8_t kB2 = LockModeBit(RowLockMode::ROW_EXCLUSIVE);
  constexpr uint8_t kB3 = LockModeBit(RowLockMode::SHARE_UPDATE_EXCLUSIVE);
  constexpr uint8_t kB4 = LockModeBit(RowLockMode::SHARE_LOCK);
  constexpr uint8_t kB5 = LockModeBit(RowLockMode::SHARE_ROW_EXCLUSIVE);
  constexpr uint8_t kB6 = LockModeBit(RowLockMode::ACCESS_EXCLUSIVE);

  constexpr std::array<uint8_t, 7> kTable = {
      0u,
      static_cast<uint8_t>(kB1 | kB2 | kB3 | kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB2 | kB3 | kB5 | kB6),
      static_cast<uint8_t>(kB3 | kB5 | kB6),
      static_cast<uint8_t>(kB4 | kB5 | kB6),
      static_cast<uint8_t>(kB5 | kB6),
      kB6,
  };

  const uint8_t idx = static_cast<uint8_t>(mode);
  return (idx < kTable.size()) ? kTable[idx] : kTable[6];
}

// Returns true iff lock modes `a` and `b` conflict with each other.
[[nodiscard]] constexpr bool LockModesConflict(RowLockMode a,
                                               RowLockMode b) noexcept {
  return (LockConflictMask(a) & LockModeBit(b)) != 0;
}

// Lattice join (`lub(a, b)`) for merging two MDL requests targeting the same
// object within a single statement (`CanonicalizeMdlTargets`):
//   - `(ROW_EXCLUSIVE, SHARE_LOCK)` and `(SHARE_UPDATE_EXCLUSIVE, SHARE_LOCK)`
//     are incomparable in the PostgreSQL lock lattice and promote cleanly to
//     `SHARE_ROW_EXCLUSIVE` (their exact conflict-set union).
//   - All other pairs are totally ordered and return `std::max(a, b)`.
[[nodiscard]] constexpr RowLockMode MergeLockMode(RowLockMode a,
                                                  RowLockMode b) noexcept {
  if ((a == RowLockMode::SHARE_LOCK &&
       (b == RowLockMode::ROW_EXCLUSIVE ||
        b == RowLockMode::SHARE_UPDATE_EXCLUSIVE)) ||
      (b == RowLockMode::SHARE_LOCK &&
       (a == RowLockMode::ROW_EXCLUSIVE ||
        a == RowLockMode::SHARE_UPDATE_EXCLUSIVE))) {
    return RowLockMode::SHARE_ROW_EXCLUSIVE;
  }

  return static_cast<uint8_t>(a) >= static_cast<uint8_t>(b) ? a : b;
}

// Resource granularity / category managed by `LockManager` and projected into
// `pg_catalog.pg_locks.locktype`. Ordered canonically for `Snapshot()` sorting.
enum class LockResourceKind : uint8_t {
  TUPLE = 0,
  RELATION = 1,
  OBJECT = 2,
};

// PostgreSQL lock wait conflict policy for row-level lock acquisition.
enum class LockWaitPolicy : uint8_t {
  BLOCK = 0,
  NOWAIT = 1,
  SKIP_LOCKED = 2,
};

// Outcome returned by `LockManager::Acquire` and `Transaction::AcquireRowLock`.
enum class LockAcquireOutcome : uint8_t {
  ACQUIRED = 0,
  SKIPPED = 1,
};

}  // namespace rocksql
