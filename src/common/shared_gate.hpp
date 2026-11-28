#pragma once

// =============================================================================
// common/shared_gate.hpp — Thread-Agnostic Writer-Fair Reader-Writer Lock
// =============================================================================
//
// Implements lock/unlock and shared lock/unlock operations (`lock`, `unlock`,
// `lock_shared`, `unlock_shared`) compatible with `std::unique_lock` and
// `std::shared_lock` using only `std::mutex` + `std::condition_variable` +
// integer counters so that ownership has ZERO OS-thread affinity.
//
// Why This Matters for Coroutine + Worker Pool Execution:
//   In PostgreSQL explicit transactions (`BEGIN ... COMMIT`), a `Session`
//   acquires a shared schema lock (`Catalog::AcquireSchemaSharedLock()`) on one
//   worker-pool thread and may release it on a different worker-pool thread (or
//   on the I/O reactor thread upon abrupt client disconnect). POSIX
//   `pthread_rwlock_t` (used by `libstdc++`'s `std::shared_mutex` on Linux)
//   treats cross-thread unlock as undefined behavior; `SharedGate` only ever
//   locks its internal `std::mutex` momentarily around counter updates, making
//   cross-thread handoff 100% standard-compliant and writer-starvation-free.
// =============================================================================

#include <condition_variable>
#include <cstddef>
#include <mutex>

namespace rocksql {

class SharedGate {
 public:
  SharedGate() = default;
  ~SharedGate() = default;

  SharedGate(const SharedGate&) = delete;
  SharedGate& operator=(const SharedGate&) = delete;
  SharedGate(SharedGate&&) = delete;
  SharedGate& operator=(SharedGate&&) = delete;

  // Acquires shared (reader) access. Blocks while a writer holds the gate or
  // is waiting (preventing DDL writer starvation under continuous reads).
  void lock_shared() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this]() { return !writer_active_ && waiting_writers_ == 0; });
    ++active_readers_;
  }

  // Releases shared (reader) access. Safe to call from any thread.
  void unlock_shared() {
    bool notify_writers = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      --active_readers_;
      notify_writers = (active_readers_ == 0 && waiting_writers_ > 0);
    }
    if (notify_writers) {
      cv_.notify_all();
    }
  }

  // Acquires exclusive (writer) access once all active readers and any active
  // writer have exited.
  void lock() {
    std::unique_lock<std::mutex> lk(mu_);
    ++waiting_writers_;
    cv_.wait(lk, [this]() { return !writer_active_ && active_readers_ == 0; });
    --waiting_writers_;
    writer_active_ = true;
  }

  // Releases exclusive (writer) access. Safe to call from any thread.
  void unlock() {
    {
      std::unique_lock<std::mutex> lk(mu_);
      writer_active_ = false;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  size_t active_readers_ = 0;
  size_t waiting_writers_ = 0;
  bool writer_active_ = false;
};

}  // namespace rocksql
