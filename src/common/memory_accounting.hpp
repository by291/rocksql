#pragma once

// =============================================================================
// common/memory_accounting.hpp — Layer-Neutral Lock-Free Memory Counters
// =============================================================================
//
// Shared header living in `src/common/` so the transaction layer
// (`TxnWriteBuffer` / `TxnManager`) and the execution layer (`MemoryManager`)
// can coordinate global resident write-buffer memory WITHOUT introducing any
// `src/txn/ -> src/execution/` include dependency.
//
// Each hot atomic sits on its own 64-byte cache line (`alignas(64)`) to avoid
// cross-core false sharing under concurrent OLTP writes and OLAP queries.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <limits>

namespace rocksql {

// Instance-wide lock-free resident byte counter shared between `MemoryManager`
// and every active `TxnWriteBuffer`.
struct TxnWriteMemoryCounter {
  // Optional read-only global memory ceiling hint mirrored from
  // `MemoryManager::max_query_memory_bytes_` (`0` = unlimited). When non-zero
  // and `resident_bytes` reaches 50% of this cap, `TxnWriteBuffer`
  // cooperatively tightens per-transaction spill thresholds.
  uint64_t global_memory_cap_bytes = 0;

  alignas(64) std::atomic<uint64_t> resident_bytes{0};
  alignas(64) std::atomic<uint64_t> peak_bytes{0};

  void Add(uint64_t bytes) noexcept {
    if (bytes == 0) {
      return;
    }

    // Saturating atomic addition so pathological inputs can never wrap around.
    uint64_t cur = resident_bytes.load(std::memory_order_relaxed);
    uint64_t next = 0;
    for (;;) {
      next = (bytes > std::numeric_limits<uint64_t>::max() - cur)
                 ? std::numeric_limits<uint64_t>::max()
                 : (cur + bytes);
      if (resident_bytes.compare_exchange_weak(
              cur, next, std::memory_order_relaxed,
              std::memory_order_relaxed)) {
        break;
      }
    }

    uint64_t observed = peak_bytes.load(std::memory_order_relaxed);
    while (next > observed &&
           !peak_bytes.compare_exchange_weak(
               observed, next, std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
  }

  void Sub(uint64_t bytes) noexcept {
    if (bytes == 0) {
      return;
    }

    uint64_t cur = resident_bytes.load(std::memory_order_relaxed);
    for (;;) {
      const uint64_t next = (bytes >= cur) ? 0 : (cur - bytes);
      if (resident_bytes.compare_exchange_weak(
              cur, next, std::memory_order_relaxed,
              std::memory_order_relaxed)) {
        return;
      }
    }
  }

  [[nodiscard]] uint64_t Load() const noexcept {
    return resident_bytes.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t Peak() const noexcept {
    return peak_bytes.load(std::memory_order_relaxed);
  }

  void ResetPeak() noexcept {
    peak_bytes.store(Load(), std::memory_order_relaxed);
  }
};

}  // namespace rocksql
