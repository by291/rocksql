#pragma once

// =============================================================================
// runtime/sidecar_residency.hpp — Shared Sidecar Residency & LRU Eviction Gate
// =============================================================================
//
// Encapsulates the memory-residency lifecycle state machine and deterministic
// LRU victim selection shared by secondary-index sidecar managers (such as
// `GraphIndexManager` and future sidecar engines):
//
//   1. `SidecarResidencyGate`: Thread-safe epoch-guarded state machine
//      (`READY`, `EVICTED`, `RELOADING`, `RESYNCING`, `FAILED`) with:
//        - Epoch-checked `TryMarkEvicted(expected_epoch)` so a stale eviction
//          attempt can NEVER clobber a freshly completed reload.
//        - Single-flight `TryBeginReload(now_ns)` with anti-thrash backoff
//          window enforced after failed reloads.
//        - Cooperative `WaitWhileReloading(timeout_ms, cancel_check)` using
//          `ScopedBlockingWait` so blocked scheduler workers are compensated
//          without holding `mu_` across `cancel_check`.
//   2. `SelectLruEvictionVictims`: Deterministic oldest-access-first victim
//      selector (tie-broken by `id`) that excludes un-evictable entries and the
//      caller's own index ID, stopping as soon as `bytes_needed` is covered.
//
// Concurrency & Layering Invariants:
//   - `SidecarResidencyGate::mu_` is a strict leaf mutex: never invokes user
//     callbacks (`cancel_check`) or performs disk I/O while held, and releases
//     `mu_` before `cv_.notify_all()`.
//   - Lives strictly inside `src/runtime/` (`rocksql_common`): depends ONLY on
//     `common/base/status.hpp`, `common/obs/blocking_wait_scope.hpp` (in .cpp),
//     and C++20 standard library headers.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"

namespace rocksql {

// Lifecycle residency state for a single memory-governed sidecar index.
enum class SidecarResidencyState : uint8_t {
  READY = 0,
  EVICTED = 1,
  RELOADING = 2,
  RESYNCING = 3,
  FAILED = 4,
};

// Returns the canonical uppercase telemetry state name surfaced in
// `pg_catalog.rocksql_*_indexes`.
[[nodiscard]] inline constexpr std::string_view SidecarResidencyStateName(
    SidecarResidencyState state) noexcept {
  switch (state) {
    case SidecarResidencyState::READY:
      return "READY";
    case SidecarResidencyState::EVICTED:
      return "EVICTED";
    case SidecarResidencyState::RELOADING:
      return "RELOADING";
    case SidecarResidencyState::RESYNCING:
      return "RESYNCING";
    case SidecarResidencyState::FAILED:
      return "FAILED";
  }

  return "FAILED";
}

// Thread-safe epoch-guarded residency state machine with single-flight reload,
// anti-thrash backoff, and cooperative wait support.
class SidecarResidencyGate {
 public:
  SidecarResidencyGate() = default;

  SidecarResidencyGate(const SidecarResidencyGate&) = delete;
  SidecarResidencyGate& operator=(const SidecarResidencyGate&) = delete;
  SidecarResidencyGate(SidecarResidencyGate&&) = delete;
  SidecarResidencyGate& operator=(SidecarResidencyGate&&) = delete;

  // --- Lock-Free / Lightweight Observers -----------------------------------

  [[nodiscard]] SidecarResidencyState state() const noexcept {
    return state_atomic_.load(std::memory_order_acquire);
  }

  [[nodiscard]] uint64_t current_epoch() const noexcept;
  [[nodiscard]] uint64_t evict_count() const noexcept;
  [[nodiscard]] uint64_t reload_count() const noexcept;
  [[nodiscard]] uint64_t last_access_ns() const noexcept {
    return last_access_ns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::string last_error() const;

  // Updates the monotonic LRU last-access timestamp (`now_ns`).
  void TouchLru(uint64_t now_ns) noexcept;

  // --- Epoch-Guarded State Transitions -------------------------------------

  // Initializes the gate directly in `EVICTED` state without incrementing
  // `evict_count_` (used when a cold index cannot reserve initial memory at
  // startup / activation and starts evicted rather than being evicted later).
  void InitializeEvicted() noexcept;

  // Transitions `READY -> EVICTED` ONLY when `epoch_ == expected_epoch`,
  // incrementing `epoch_` and `evict_count_`. Returns `false` if the state is
  // not `READY` or a concurrent reload/resync already advanced `epoch_`.
  [[nodiscard]] bool TryMarkEvicted(uint64_t expected_epoch,
                                    uint64_t* new_epoch = nullptr) noexcept;

  // Claims single-flight reload ownership (`EVICTED -> RELOADING`) iff state
  // is `EVICTED` and `now_ns >= reload_backoff_until_ns_`. Advances `epoch_`
  // and stores the claimed token in `*reload_epoch_out` when non-null.
  [[nodiscard]] bool TryBeginReload(
      uint64_t now_ns, uint64_t* reload_epoch_out = nullptr) noexcept;

  // Completes a claimed reload (`RELOADING -> READY`) iff
  // `epoch_ == reload_epoch`. Increments `reload_count_`, clears any prior
  // backoff/error, and wakes all threads blocked in `WaitWhileReloading()`.
  [[nodiscard]] bool CompleteReload(uint64_t reload_epoch) noexcept;

  // Aborts a claimed reload (`RELOADING -> EVICTED`) iff
  // `epoch_ == reload_epoch`, installs an anti-thrash backoff window until
  // `now_ns + backoff_ns`, records `err`, and wakes all reload waiters.
  void AbortReloadToEvicted(uint64_t reload_epoch, uint64_t now_ns,
                            uint64_t backoff_ns, std::string err = {}) noexcept;

  // Claims resync ownership (`READY | EVICTED -> RESYNCING`), returning the
  // new epoch token in `*resync_epoch_out` when non-null.
  [[nodiscard]] bool TryBeginResync(
      uint64_t* resync_epoch_out = nullptr) noexcept;

  // Completes a claimed resync (`RESYNCING -> READY`) iff
  // `epoch_ == resync_epoch`, clearing `last_error_` and waking waiters.
  // Returns `true` iff the state transition actually occurred.
  [[nodiscard]] bool CompleteResync(uint64_t resync_epoch) noexcept;

  // Aborts a claimed resync back to `EVICTED` iff `epoch_ == resync_epoch`
  // (used when post-resync memory reservation fails) and wakes waiters.
  void AbortResyncToEvicted(uint64_t resync_epoch) noexcept;

  // Marks the index permanently `FAILED` until recovery/rebuild, storing `err`
  // and waking any reload waiters.
  void MarkFailed(std::string err) noexcept;

  // Blocks cooperatively (via `ScopedBlockingWait`) while state is `RELOADING`,
  // polling `cancel_check` in <=10ms slices strictly outside `mu_`.
  // Returns `Status::Ok()` once state leaves `RELOADING`, or
  // `SqlState::QUERY_CANCELED` on timeout or cancellation.
  [[nodiscard]] Status WaitWhileReloading(
      uint64_t timeout_ms, const std::function<Status()>& cancel_check) const;

 private:
  mutable std::mutex mu_;
  mutable std::condition_variable cv_;

  SidecarResidencyState state_ = SidecarResidencyState::READY;
  std::atomic<SidecarResidencyState> state_atomic_{
      SidecarResidencyState::READY};

  uint64_t epoch_ = 1;
  uint64_t evict_count_ = 0;
  uint64_t reload_count_ = 0;
  uint64_t reload_backoff_until_ns_ = 0;
  std::string last_error_;

  std::atomic<uint64_t> last_access_ns_{0};
};

// Snapshot of one sidecar index considered during LRU memory eviction.
struct LruEvictionCandidate {
  uint64_t id = 0;
  uint64_t resident_bytes = 0;
  uint64_t last_access_ns = 0;
  bool evictable = false;
};

// Selects clean evictable candidates in deterministic LRU order
// (`last_access_ns` ascending, tie-broken by `id` ascending), skipping
// `exclude_id`, non-evictable entries, and zero-byte entries, until cumulative
// `resident_bytes >= bytes_needed` (or all eligible victims are returned).
[[nodiscard]] std::vector<uint64_t> SelectLruEvictionVictims(
    std::span<const LruEvictionCandidate> candidates, uint64_t bytes_needed,
    uint64_t exclude_id = 0);

}  // namespace rocksql
