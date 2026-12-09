#pragma once

// =============================================================================
// txn/change_stream.hpp — Async Post-Commit Bounded Change Stream
// =============================================================================
//
// Provides a zero-overhead, bounded-memory post-commit change feed owned by
// `TxnManager` and exposed via `TxnManager::change_stream()` /
// `Database::change_stream()`.
//
// Design Properties:
//   1. Zero-Overhead Disabled Fast Path:
//        - `HasAnySubscriber()` performs a single relaxed atomic load. When
//          no subscribers are attached, `TxnManager` Stage 1 allocates zero
//          `ChangeEvent`s and acquires zero `ChangeStream` locks.
//        - `IsTableSubscribed(table_id)` checks `all_table_subscribers_` and a
//          64-bit bloom mask (`1ULL << (table_id & 63)`) using relaxed atomic
//          loads so unsubscribed tables incur zero event materialization.
//   2. Bounded Ring Buffer & Slow-Consumer Resync:
//        - `Publish(ChangeBatch)` assigns a strictly monotonic `seq_no`,
//          appends into a bounded deque capped by `max_ring_bytes` (default
//          64 MiB) and `max_ring_batches` (default 65536), and evicts oldest
//          front batches whenever either cap is exceeded.
//        - Slow consumers whose `next_seq_no <= evicted_through_seq_no_`
//          receive `ChangePollStatus::RESYNC_REQUIRED` together with
//          `latest_published_ts_` so they can catch up directly from RocksDB
//          UDT `cf_data` and call `ResetCursorToLatest(sub)` to resume live
//          streaming.
//        - `PublishOversized(min_ts, max_ts)` signals commits whose subscribed
//          payload exceeds `max_ring_bytes` without materializing unbounded
//          RAM, forcing consumers cleanly through the resync path.
//   3. Strict Leaf Lock Hierarchy:
//        - `ChangeStream::State::mu` is a strict leaf mutex (acquired below
//          `TxnManager::publish_mu_` during Stage 3 publication; never acquires
//          any upstream engine lock).
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace rocksql {

enum class ChangeOp : uint8_t {
  PUT = 0,
  DELETE = 1,
  TRUNCATE = 2,
};

struct ChangeEvent {
  uint32_t table_id = 0;
  uint64_t commit_ts = 0;
  ChangeOp op = ChangeOp::PUT;
  std::string logical_pk;
  std::string row_payload;
};

struct ChangeBatch {
  uint64_t seq_no = 0;
  uint64_t min_commit_ts = 0;
  uint64_t max_commit_ts = 0;
  std::vector<ChangeEvent> events;
  size_t approx_bytes = 0;
};

enum class ChangePollStatus : uint8_t {
  OK = 0,
  TIMEOUT = 1,
  RESYNC_REQUIRED = 2,
  CLOSED = 3,
};

struct ChangeStreamConfig {
  size_t max_ring_bytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB
  size_t max_ring_batches = 65536;
};

// Thread-safe post-commit change stream with lock-free subscriber filtering,
// bounded ring eviction, oversized-commit resync signaling, and RAII
// `Subscription` handles.
class ChangeStream {
 public:
  struct State;

  // RAII subscriber handle returned by `ChangeStream::Subscribe()`.
  // Automatically unsubscribes on destruction or explicit `Close()`. Movable
  // and non-copyable; safe even if destroyed after its parent `ChangeStream`.
  class Subscription {
   public:
    Subscription() = default;
    ~Subscription();

    Subscription(const Subscription&) = delete;
    Subscription& operator=(const Subscription&) = delete;
    Subscription(Subscription&& other) noexcept;
    Subscription& operator=(Subscription&& other) noexcept;

    // Explicit idempotent unsubscribe.
    void Close();

    [[nodiscard]] bool is_open() const noexcept { return open_; }
    [[nodiscard]] uint64_t id() const noexcept { return id_; }
    [[nodiscard]] uint64_t next_seq_no() const noexcept { return next_seq_no_; }
    [[nodiscard]] uint64_t attached_visible_ts() const noexcept {
      return attached_visible_ts_;
    }
    [[nodiscard]] const std::vector<uint32_t>& table_ids() const noexcept {
      return table_ids_;
    }

   private:
    friend class ChangeStream;

    Subscription(std::weak_ptr<State> state, uint64_t id, uint64_t next_seq_no,
                 uint64_t attached_visible_ts, std::vector<uint32_t> table_ids,
                 std::unordered_set<uint32_t> table_filter);

    std::weak_ptr<State> state_;
    uint64_t id_ = 0;
    uint64_t next_seq_no_ = 1;
    uint64_t attached_visible_ts_ = 0;
    std::vector<uint32_t> table_ids_;
    std::unordered_set<uint32_t> table_filter_;
    bool open_ = false;
  };

  explicit ChangeStream(ChangeStreamConfig config = {},
                        std::function<uint64_t()> visible_ts_sampler = nullptr);
  ~ChangeStream();

  ChangeStream(const ChangeStream&) = delete;
  ChangeStream& operator=(const ChangeStream&) = delete;
  ChangeStream(ChangeStream&&) = delete;
  ChangeStream& operator=(ChangeStream&&) = delete;

  // Returns the normalized bounded ring configuration.
  [[nodiscard]] const ChangeStreamConfig& config() const noexcept {
    return config_;
  }

  // Approximate heap footprint of a single `ChangeEvent`, used consistently by
  // both `TxnManager` capture budgeting and ring-buffer accounting.
  [[nodiscard]] static size_t EstimateEventBytes(
      const ChangeEvent& event) noexcept {
    return sizeof(ChangeEvent) + event.logical_pk.size() +
           event.row_payload.size();
  }

  // Single acquire atomic load checking whether at least one subscriber is
  // currently attached. Zero-overhead hot-path gate for `TxnManager` Stage 1.
  [[nodiscard]] bool HasAnySubscriber() const noexcept;

  // Lock-free bloom filter check for whether `table_id` may be observed by at
  // least one active subscriber (`all_table_subscribers_ > 0` or matching bit
  // in `subscribed_table_mask_`).
  [[nodiscard]] bool IsTableSubscribed(uint32_t table_id) const noexcept;

  // Monotonic `seq_cst` subscription-change epoch incremented by `Subscribe()`
  // strictly AFTER updating subscriber masks and BEFORE sampling
  // `visible_ts_sampler`. Paired with `CommitWatermarkTracker::VisibleTs()`
  // (`seq_cst`) so `TxnManager` Stage 3 detects subscribers that attached
  // between Stage 1 capture and Stage 3 publication with zero silent gaps.
  [[nodiscard]] uint64_t SubscriptionEpoch() const noexcept;

  // Registers a new RAII subscription starting at the current stream tail
  // (`next_seq_no_`). An empty `table_ids` vector subscribes to ALL tables.
  [[nodiscard]] Subscription Subscribe(std::vector<uint32_t> table_ids = {});

  // Publishes a committed `ChangeBatch` into the bounded ring buffer,
  // assigning a monotonic `seq_no`, evicting oldest front batches when ring
  // ceilings are exceeded, and waking waiting subscribers. If a single batch's
  // `approx_bytes` exceeds `max_ring_bytes`, automatically degrades to
  // `PublishOversized(batch.min_commit_ts, batch.max_commit_ts)`.
  void Publish(ChangeBatch batch);

  // Records an oversized committed delta (`approx_bytes > max_ring_bytes`)
  // without materializing its payload in RAM: clears the ring, advances
  // `evicted_through_seq_no_` / `latest_published_ts_`, and wakes all
  // subscribers so they receive `ChangePollStatus::RESYNC_REQUIRED`.
  void PublishOversized(uint64_t min_commit_ts, uint64_t max_commit_ts);

  // Waits up to `timeout_ms` (0 = non-blocking) for matching batches with
  // `seq_no >= sub->next_seq_no()`.
  //   - Returns `OK` with >= 1 matching batches in `*out` and advances
  //     `sub->next_seq_no()`.
  //   - Returns `RESYNC_REQUIRED` (writing `latest_published_ts_` to
  //     `*resync_through_ts_out` when non-null) if `sub` fell behind the
  //     evicted ring horizon or encountered an oversized commit.
  //   - Returns `CLOSED` if `Close()` was called and no unread batches remain
  //     (or `sub` is closed).
  //   - Returns `TIMEOUT` if the deadline elapsed with no matching batches.
  [[nodiscard]] ChangePollStatus Poll(
      Subscription* sub, uint64_t timeout_ms, std::vector<ChangeBatch>* out,
      uint64_t* resync_through_ts_out = nullptr);

  // Advances `sub`'s cursor to the current stream tail (`next_seq_no_`) and
  // returns the current visible timestamp ceiling (sampled via
  // `visible_ts_sampler`, or `latest_published_ts_` when unset).
  //
  // Catch-Up Ordering Contract:
  //   Consumers recovering from `RESYNC_REQUIRED` MUST call
  //   `ResetCursorToLatest(sub)` BEFORE scanning RocksDB UDT `cf_data` up to
  //   the returned catch-up ceiling, then apply subsequent `Poll()` batches
  //   idempotently. Resetting the cursor strictly before sampling `VisibleTs()`
  //   guarantees zero missed deltas across the snapshot-to-stream handoff.
  uint64_t ResetCursorToLatest(Subscription* sub);

  // Marks the stream closed and wakes all blocked `Poll()` callers cleanly.
  // Idempotent; called during `Database::~Database()` before `TxnManager`
  // destruction.
  void Close();

 private:
  ChangeStreamConfig config_;
  std::shared_ptr<State> state_;
};

}  // namespace rocksql
