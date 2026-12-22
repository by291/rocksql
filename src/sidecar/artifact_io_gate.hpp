#pragma once

// =============================================================================
// sidecar/artifact_io_gate.hpp — Per-Artifact Writer vs. Reclaim Coordinator
// =============================================================================
//
// Coordinates concurrent on-disk sidecar writers (compaction, checkpoint,
// manifest flush, reload/rebuild) against deferred directory reclamation after
// `DROP` / `TRUNCATE` / index replacement.
//
// Lifecycle Invariants:
//   - Callers writing under an artifact directory acquire a `ScopedWriteGuard`
//     via `TryBeginWrite(artifact_id)`. If the guard evaluates falsy, the
//     artifact has already been retired and the caller MUST skip all disk I/O
//     so it cannot resurrect a deleted artifact directory.
//   - Drop/replace paths call `MarkRetired(artifact_id)` synchronously while
//     publishing removal, then later invoke `MarkRetiredAndWait(artifact_id)`
//     before calling `std::filesystem::remove_all`.
//   - Sentinel `artifact_id == 0` denotes "no persistent artifact" and is
//     ignored by `MarkRetired` / `MarkRetiredAndWait`.
//
// Lock-Ordering Contract:
//   - `mu_` is a strict LEAF mutex: it is never held across filesystem I/O,
//     user callbacks, or any other mutex acquisition.
//   - `cv_.notify_all()` is always invoked strictly OUTSIDE `mu_` to avoid
//     waking a blocked reclaimer directly into a contended mutex.
//   - `MarkRetiredAndWait` enters `ScopedBlockingWait` only when it actually
//     sleeps on in-flight writers, keeping `CooperativeScheduler` capacity
//     accounting exact without touching hooks on uncontended fast paths.
// =============================================================================

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <utility>

#include <ankerl/unordered_dense.h>

#include "common/obs/blocking_wait_scope.hpp"

namespace rocksql {

class ArtifactIoGate {
 public:
  // Move-only RAII token representing one active on-disk writer for
  // `artifact_id`. Releasing the final active token for a retired artifact
  // wakes threads waiting in `MarkRetiredAndWait`.
  class ScopedWriteGuard {
   public:
    ScopedWriteGuard() noexcept = default;
    ScopedWriteGuard(ArtifactIoGate* gate, uint64_t artifact_id) noexcept
        : gate_(gate), artifact_id_(artifact_id) {}
    ~ScopedWriteGuard() noexcept { Release(); }

    ScopedWriteGuard(const ScopedWriteGuard&) = delete;
    ScopedWriteGuard& operator=(const ScopedWriteGuard&) = delete;

    ScopedWriteGuard(ScopedWriteGuard&& other) noexcept
        : gate_(std::exchange(other.gate_, nullptr)),
          artifact_id_(std::exchange(other.artifact_id_, 0u)) {}

    ScopedWriteGuard& operator=(ScopedWriteGuard&& other) noexcept {
      if (this != &other) {
        Release();
        gate_ = std::exchange(other.gate_, nullptr);
        artifact_id_ = std::exchange(other.artifact_id_, 0u);
      }
      return *this;
    }

    [[nodiscard]] explicit operator bool() const noexcept {
      return gate_ != nullptr;
    }

    // Explicitly ends the guarded write window early (idempotent).
    void Release() noexcept {
      if (gate_ != nullptr) {
        ArtifactIoGate* gate = std::exchange(gate_, nullptr);
        const uint64_t artifact_id = std::exchange(artifact_id_, 0u);
        gate->EndWrite(artifact_id);
      }
    }

   private:
    ArtifactIoGate* gate_ = nullptr;
    uint64_t artifact_id_ = 0u;
  };

  ArtifactIoGate() = default;
  ~ArtifactIoGate() = default;

  ArtifactIoGate(const ArtifactIoGate&) = delete;
  ArtifactIoGate& operator=(const ArtifactIoGate&) = delete;
  ArtifactIoGate(ArtifactIoGate&&) = delete;
  ArtifactIoGate& operator=(ArtifactIoGate&&) = delete;

  // Attempts to admit a writer for `artifact_id`. Returns a falsy guard if
  // `artifact_id` has already been retired; otherwise increments its active
  // writer count until the returned guard releases.
  [[nodiscard]] ScopedWriteGuard TryBeginWrite(uint64_t artifact_id) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (retired_.contains(artifact_id)) {
      return ScopedWriteGuard{};
    }
    ++active_writes_[artifact_id];
    return ScopedWriteGuard(this, artifact_id);
  }

  // Permanently rejects future writers for `artifact_id` without waiting for
  // currently active writers to finish.
  void MarkRetired(uint64_t artifact_id) noexcept {
    if (artifact_id == 0u) {
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    retired_.insert(artifact_id);
  }

  // Permanently rejects future writers for `artifact_id` and blocks until all
  // currently active writers for `artifact_id` have released their guards.
  void MarkRetiredAndWait(uint64_t artifact_id) noexcept {
    if (artifact_id == 0u) {
      return;
    }
    std::unique_lock<std::mutex> lk(mu_);
    retired_.insert(artifact_id);

    const auto check_drained = [&]() noexcept {
      const auto it = active_writes_.find(artifact_id);
      return it == active_writes_.end() || it->second == 0u;
    };
    if (check_drained()) {
      return;
    }

    // Only notify CooperativeScheduler when actually parking on active I/O.
    ScopedBlockingWait blocking_wait;
    cv_.wait(lk, check_drained);
  }

  // Returns true iff `artifact_id` has been retired via `MarkRetired*`.
  [[nodiscard]] bool IsRetired(uint64_t artifact_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return retired_.contains(artifact_id);
  }

  // Clears all retired and active-writer tracking state (used on reset/tests).
  // Wakes any blocked waiter outside `mu_` if active counts were non-empty.
  void Clear() noexcept {
    bool notify = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      notify = !active_writes_.empty();
      retired_.clear();
      active_writes_.clear();
    }
    if (notify) {
      cv_.notify_all();
    }
  }

 private:
  void EndWrite(uint64_t artifact_id) noexcept {
    bool notify = false;
    {
      std::lock_guard<std::mutex> lk(mu_);
      const auto it = active_writes_.find(artifact_id);
      if (it != active_writes_.end()) {
        if (it->second <= 1u) {
          active_writes_.erase(it);
          notify = true;
        } else {
          --it->second;
        }
      }
    }
    // Always notify outside `mu_` so woken reclaimers do not immediately block.
    if (notify) {
      cv_.notify_all();
    }
  }

  mutable std::mutex mu_;
  std::condition_variable cv_;
  ankerl::unordered_dense::set<uint64_t> retired_;
  ankerl::unordered_dense::map<uint64_t, uint64_t> active_writes_;
};

}  // namespace rocksql
