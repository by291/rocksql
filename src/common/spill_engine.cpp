// =============================================================================
// common/spill_engine.cpp — MemoryPool-Governed Spill Block Manager
// =============================================================================
//
// Implements `PinnedBlockGuard`, `SpillBlockHandle`, and `SpillEngine`:
//   - Per-pool O(1) intrusive doubly-linked LRU lists protected by `block_mu_`.
//   - Zero-copy `RESIDENT -> EVICTING -> EVICTED` eviction releasing
//     `block_mu_` across compression / quota / rate-limiting / `pwrite()`.
//   - Unified atomic `live_disk_bytes_` quota (`53100 DISK_FULL`) and
//     token-bucket write throttling (`<= 10ms` cancellation slices).
// =============================================================================

#include "common/spill_engine.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "common/flight_recorder.hpp"
#include "common/logging.hpp"
#include "common/spill_internal.hpp"

namespace rocksql {

// =============================================================================
// PinnedBlockGuard
// =============================================================================

PinnedBlockGuard::~PinnedBlockGuard() noexcept { Reset(); }

PinnedBlockGuard::PinnedBlockGuard(PinnedBlockGuard&& other) noexcept
    : engine_(std::exchange(other.engine_, nullptr)),
      id_(std::exchange(other.id_, kInvalidSpillBlockId)),
      ptr_(std::exchange(other.ptr_, nullptr)),
      len_(std::exchange(other.len_, 0)) {}

PinnedBlockGuard& PinnedBlockGuard::operator=(
    PinnedBlockGuard&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  engine_ = std::exchange(other.engine_, nullptr);
  id_ = std::exchange(other.id_, kInvalidSpillBlockId);
  ptr_ = std::exchange(other.ptr_, nullptr);
  len_ = std::exchange(other.len_, 0);
  return *this;
}

void PinnedBlockGuard::Reset() noexcept {
  if (engine_ != nullptr && id_ != kInvalidSpillBlockId) {
    engine_->UnpinBlock(id_);
  }
  engine_ = nullptr;
  id_ = kInvalidSpillBlockId;
  ptr_ = nullptr;
  len_ = 0;
}

// =============================================================================
// SpillBlockHandle
// =============================================================================

SpillBlockHandle::SpillBlockHandle(SpillBlockHandle&& other) noexcept
    : engine_(std::exchange(other.engine_, nullptr)),
      id_(std::exchange(other.id_, kInvalidSpillBlockId)) {}

SpillBlockHandle& SpillBlockHandle::operator=(
    SpillBlockHandle&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  engine_ = std::exchange(other.engine_, nullptr);
  id_ = std::exchange(other.id_, kInvalidSpillBlockId);
  return *this;
}

void SpillBlockHandle::Reset() noexcept {
  if (engine_ != nullptr && id_ != kInvalidSpillBlockId) {
    engine_->DestroyBlock(id_);
  }
  engine_ = nullptr;
  id_ = kInvalidSpillBlockId;
}

// =============================================================================
// SpillEngine
// =============================================================================

struct SpillEngine::BlockEntry {
  SpillBlockId id = kInvalidSpillBlockId;
  OperatorMemoryPool* pool = nullptr;
  SpillCompressionCodec codec = SpillCompressionCodec::LZ4;

  // Logical uncompressed payload byte length (constant for block lifetime).
  size_t raw_len = 0;

  // State machine guarded by `block_mu_`. While `pin_count > 0` or
  // `state == EVICTING`/`LOADING`, the block is unlinked from LRU so eviction
  // and live `PinnedBlockGuard::data()` views never race.
  BlockState state = BlockState::RESIDENT;
  uint32_t pin_count = 0;
  uint64_t tracked_bytes = 0;
  std::vector<uint8_t> raw_data;

  // Intrusive doubly-linked LRU node inside `unpinned_lru_by_pool_[pool]`.
  BlockEntry* lru_prev = nullptr;
  BlockEntry* lru_next = nullptr;
  bool in_lru = false;

  // Backing spill file populated lazily on first eviction (reused across
  // subsequent evictions of the same immutable block).
  std::string disk_path;
  uint8_t stored_flag = SpillStream::kFrameFlagRaw;
  uint64_t disk_bytes = 0;
  bool has_disk_reservation = false;
};

struct SpillEngine::IntrusiveLruList {
  BlockEntry* head = nullptr;  // Oldest unpinned resident block
  BlockEntry* tail = nullptr;  // Most recently unpinned/created resident block
  size_t count = 0;

  void PushBack(BlockEntry* entry) noexcept {
    assert(!entry->in_lru);
    entry->lru_prev = tail;
    entry->lru_next = nullptr;
    if (tail != nullptr) {
      tail->lru_next = entry;
    } else {
      head = entry;
    }
    tail = entry;
    entry->in_lru = true;
    ++count;
  }

  void Unlink(BlockEntry* entry) noexcept {
    if (!entry->in_lru) {
      return;
    }
    if (entry->lru_prev != nullptr) {
      entry->lru_prev->lru_next = entry->lru_next;
    } else {
      head = entry->lru_next;
    }
    if (entry->lru_next != nullptr) {
      entry->lru_next->lru_prev = entry->lru_prev;
    } else {
      tail = entry->lru_prev;
    }
    entry->lru_prev = nullptr;
    entry->lru_next = nullptr;
    entry->in_lru = false;
    --count;
  }

  [[nodiscard]] BlockEntry* PopFront() noexcept {
    if (head == nullptr) {
      return nullptr;
    }
    BlockEntry* front = head;
    Unlink(front);
    return front;
  }

  [[nodiscard]] bool Empty() const noexcept { return head == nullptr; }
};

SpillEngine::SpillEngine(SpillEngineConfig cfg) : cfg_(std::move(cfg)) {}

SpillEngine::SpillEngine(std::string spill_dir)
    : cfg_{.spill_dir = std::move(spill_dir)} {}

SpillEngine::~SpillEngine() noexcept {
  std::vector<std::unique_ptr<BlockEntry>> leftover;
  {
    std::lock_guard<std::mutex> lk(block_mu_);
    leftover.reserve(blocks_.size());
    for (auto& [_, entry] : blocks_) {
      leftover.push_back(std::move(entry));
    }
    blocks_.clear();
    unpinned_lru_by_pool_.clear();
    active_blocks_ = 0;
    resident_blocks_ = 0;
    pinned_blocks_ = 0;
    resident_bytes_ = 0;
  }

  for (auto& entry : leftover) {
    assert(entry->pin_count == 0 &&
           "SpillEngine destroyed while blocks are still pinned");
    if (!entry->disk_path.empty()) {
      io_detail::UnlinkSpillPath(entry->disk_path);
    }
    if (entry->has_disk_reservation && entry->disk_bytes > 0) {
      ReleaseDiskBytes(entry->disk_bytes);
    }
  }
}

void SpillEngine::LruPushBackLocked(BlockEntry& entry) {
  if (entry.pool == nullptr || entry.tracked_bytes == 0u ||
      entry.pin_count > 0u || entry.state != BlockState::RESIDENT ||
      entry.in_lru) {
    return;
  }
  unpinned_lru_by_pool_[entry.pool].PushBack(&entry);
}

void SpillEngine::LruUnlinkLocked(BlockEntry& entry) noexcept {
  if (!entry.in_lru) {
    return;
  }
  auto it = unpinned_lru_by_pool_.find(entry.pool);
  if (it == unpinned_lru_by_pool_.end()) {
    entry.lru_prev = nullptr;
    entry.lru_next = nullptr;
    entry.in_lru = false;
    return;
  }
  it->second.Unlink(&entry);
  if (it->second.Empty()) {
    // Erase empty pool lists immediately so destroyed `OperatorMemoryPool*`
    // pointers never linger in `unpinned_lru_by_pool_`.
    unpinned_lru_by_pool_.erase(it);
  }
}

Status SpillEngine::TryReserveDiskBytes(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return Status::Ok();
  }

  uint64_t cur = live_disk_bytes_.load(std::memory_order_relaxed);
  for (;;) {
    if (cfg_.max_disk_bytes > 0u) {
      if (bytes > cfg_.max_disk_bytes ||
          cur > cfg_.max_disk_bytes - bytes) {
        RecordFlightEvent(LogComp::STORAGE, FlightEvent::SPILL_QUOTA_EXCEEDED,
                          static_cast<int64_t>(bytes), static_cast<int64_t>(cur),
                          static_cast<int64_t>(cfg_.max_disk_bytes));
        RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_quota_exceeded",
                            KV("requested_bytes", bytes),
                            KV("live_disk_bytes", cur),
                            KV("max_disk_bytes", cfg_.max_disk_bytes));
        return Status::Errorf(
            SqlState::DISK_FULL,
            "temporary spill file limit exceeded (requested {} bytes, live {} "
            "/ limit {} bytes)",
            bytes, cur, cfg_.max_disk_bytes);
      }
    }
    const uint64_t headroom = std::numeric_limits<uint64_t>::max() - cur;
    const uint64_t next = cur + std::min(bytes, headroom);
    if (live_disk_bytes_.compare_exchange_weak(cur, next,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
      return Status::Ok();
    }
  }
}

void SpillEngine::ReleaseDiskBytes(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return;
  }

  uint64_t cur = live_disk_bytes_.load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t sub = std::min(cur, bytes);
    if (sub == 0u) {
      return;
    }
    if (live_disk_bytes_.compare_exchange_weak(cur, cur - sub,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
      return;
    }
  }
}

void SpillEngine::ThrottleWrite(
    uint64_t bytes, const std::atomic<bool>* cancel_flag) noexcept {
  if (bytes == 0u || cfg_.max_write_bytes_per_sec == 0u) {
    return;
  }
  if (cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed)) {
    return;
  }

  double wait_sec = 0.0;
  std::chrono::steady_clock::time_point ref_time;
  {
    std::lock_guard<std::mutex> lk(rate_mu_);
    ref_time = std::chrono::steady_clock::now();
    const double rate = static_cast<double>(cfg_.max_write_bytes_per_sec);
    if (!rate_initialized_) {
      rate_last_refill_ = ref_time;
      rate_tokens_ = 0.0;
      rate_initialized_ = true;
    } else {
      const double elapsed_sec =
          std::chrono::duration<double>(ref_time - rate_last_refill_).count();
      if (elapsed_sec > 0.0) {
        // Cap idle burst accumulation to `max(64 KiB, 100ms of rate)` so a
        // quiet engine stays responsive to small writes without bypassing the
        // configured rate limiter on bursts.
        const double max_burst = std::max<double>(65536.0, rate * 0.1);
        rate_tokens_ =
            std::min(max_burst, rate_tokens_ + elapsed_sec * rate);
        rate_last_refill_ = ref_time;
      }
    }

    rate_tokens_ -= static_cast<double>(bytes);
    if (rate_tokens_ >= 0.0) {
      return;
    }
    wait_sec = (-rate_tokens_) / rate;
  }

  if (wait_sec <= 0.0) {
    return;
  }

  // Sleep outside `rate_mu_` in `<= 10ms` slices checking `cancel_flag`.
  const double clamped_sec = std::min(wait_sec, 3600.0);
  const auto wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(clamped_sec));
  const auto deadline = ref_time + wait_ns;

  for (;;) {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_relaxed)) {
      break;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      break;
    }
    const auto remaining = deadline - now;
    const auto slice =
        std::min(remaining, std::chrono::nanoseconds(10'000'000));
    std::this_thread::sleep_for(slice);
  }

  const double waited_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - ref_time)
          .count();
  if (waited_ms >= 50.0) {
    RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_io_throttled",
                        KV("bytes", bytes), KV("wait_ms", LogFixed2{waited_ms}),
                        KV("rate_limit_bps", cfg_.max_write_bytes_per_sec));
  }
}

Status SpillEngine::SpillBufferToDisk(const uint8_t* raw_data, size_t raw_len,
                                      SpillCompressionCodec codec,
                                      std::string* out_path,
                                      uint8_t* out_stored_flag,
                                      uint64_t* out_disk_bytes) {
  if (raw_len > SpillStream::kMaxFrameRawBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpillEngine block exceeds maximum frame size");
  }

  uint8_t stored_flag = SpillStream::kFrameFlagRaw;
  const uint8_t* payload_ptr = raw_data;
  size_t stored_len = raw_len;
  TrackedByteBuffer comp_buf(nullptr);
  if (raw_len > 0) {
    if (Status st = spill_detail::CompressBlockBestEffort(
            raw_data, raw_len, codec, &comp_buf, /*force_mem=*/true,
            &stored_flag, &payload_ptr, &stored_len);
        !st.ok()) {
      return st;
    }
  }

  const uint64_t disk_bytes =
      static_cast<uint64_t>(SpillStream::kFrameHeaderBytes + stored_len);
  if (Status qst = TryReserveDiskBytes(disk_bytes); !qst.ok()) {
    return qst;
  }

  ThrottleWrite(disk_bytes);

  int fd = -1;
  std::string path;
  if (Status st =
          io_detail::OpenUniqueSpillFile(cfg_.spill_dir, "se_blk", &fd, &path);
      !st.ok()) {
    ReleaseDiskBytes(disk_bytes);
    return st;
  }

  uint8_t hdr[SpillStream::kFrameHeaderBytes];
  hdr[0] = stored_flag;
  binary_codec::EncodeU32Le(static_cast<uint32_t>(raw_len), hdr + 1);
  binary_codec::EncodeU32Le(static_cast<uint32_t>(stored_len), hdr + 5);

  Status write_st = io_detail::PwriteAll(fd, hdr, sizeof(hdr), 0);
  if (write_st.ok() && stored_len > 0) {
    write_st = io_detail::PwriteAll(fd, payload_ptr, stored_len, sizeof(hdr));
  }

  if (!write_st.ok()) {
    io_detail::CloseAndUnlink(&fd, &path);
    ReleaseDiskBytes(disk_bytes);
    return write_st;
  }

  ::close(fd);
  fd = -1;

  *out_path = std::move(path);
  *out_stored_flag = stored_flag;
  *out_disk_bytes = disk_bytes;
  return Status::Ok();
}

Status SpillEngine::EvictUnlinkedEntryLocked(std::unique_lock<std::mutex>& lk,
                                             BlockEntry& entry) {
  assert(lk.owns_lock());
  assert(entry.state == BlockState::RESIDENT);
  assert(entry.pin_count == 0u);
  assert(!entry.in_lru);

  OperatorMemoryPool* pool = entry.pool;
  const SpillBlockId id = entry.id;
  const size_t raw_len = entry.raw_len;
  const uint64_t release_bytes = entry.tracked_bytes;

  // Fast path: immutable block was reloaded from an existing `.spill` file and
  // already has its disk copy + disk quota reservation intact.
  if (!entry.disk_path.empty()) {
    if (pool == nullptr || release_bytes == 0u) {
      std::vector<uint8_t> dropped = std::move(entry.raw_data);
      entry.tracked_bytes = 0u;
      entry.state = BlockState::EVICTED;
      if (resident_blocks_ > 0u) {
        --resident_blocks_;
      }
      resident_bytes_ -= static_cast<uint64_t>(raw_len);
      ++eviction_count_;
      state_cv_.notify_all();
      lk.unlock();
      return Status::Ok();
    }

    // Hold `BlockState::EVICTING` across `pool->Release()` outside `block_mu_`
    // so concurrent `DestroyBlock()` / `PinBlock()` waiters cannot destroy
    // `pool` or retry `TryReserve()` before the release completes.
    entry.state = BlockState::EVICTING;
    std::vector<uint8_t> dropped = std::move(entry.raw_data);
    entry.tracked_bytes = 0u;
    lk.unlock();

    dropped.clear();
    dropped.shrink_to_fit();
    pool->Release(release_bytes);

    lk.lock();
    auto it = blocks_.find(id);
    assert(it != blocks_.end() &&
           "BlockEntry vanished while in BlockState::EVICTING");
    BlockEntry& settled = *it->second;
    settled.state = BlockState::EVICTED;
    if (resident_blocks_ > 0u) {
      --resident_blocks_;
    }
    resident_bytes_ -= static_cast<uint64_t>(raw_len);
    ++eviction_count_;
    state_cv_.notify_all();
    lk.unlock();
    return Status::Ok();
  }

  // Zero-copy out-of-lock eviction: move `raw_data` into stack-local `payload`
  // before releasing `block_mu_`, and move it straight back on failure.
  const SpillCompressionCodec codec = entry.codec;
  entry.state = BlockState::EVICTING;
  std::vector<uint8_t> payload = std::move(entry.raw_data);
  lk.unlock();

  std::string new_disk_path;
  uint8_t stored_flag = SpillStream::kFrameFlagRaw;
  uint64_t disk_bytes = 0;
  const Status spill_st =
      SpillBufferToDisk(payload.data(), raw_len, codec, &new_disk_path,
                        &stored_flag, &disk_bytes);

  if (!spill_st.ok()) {
    lk.lock();
    auto it = blocks_.find(id);
    assert(it != blocks_.end() &&
           "BlockEntry vanished while in BlockState::EVICTING");
    BlockEntry& settled = *it->second;
    settled.raw_data = std::move(payload);
    settled.state = BlockState::RESIDENT;
    LruPushBackLocked(settled);
    state_cv_.notify_all();
    lk.unlock();

    RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_evict_failed",
                        KV("block_id", id), KV("raw_len", raw_len),
                        KV("sqlstate", spill_st.sql_state()),
                        KV("msg", spill_st.message()));
    return spill_st;
  }

  // Drop `payload` and finish `pool->RecordSpill()` + `pool->Release()` BEFORE
  // transitioning out of `BlockState::EVICTING` so `DestroyBlock()` cannot
  // return to a caller destroying `pool` and waking `PinBlock()` callers see
  // freed budget immediately.
  payload.clear();
  payload.shrink_to_fit();
  total_spilled_bytes_disk_.fetch_add(disk_bytes, std::memory_order_relaxed);
  total_spilled_bytes_raw_.fetch_add(static_cast<uint64_t>(raw_len),
                                     std::memory_order_relaxed);
  if (pool != nullptr) {
    pool->RecordSpill(static_cast<uint64_t>(raw_len), disk_bytes, /*runs=*/1);
    if (const auto& qpool = pool->QueryPool(); qpool != nullptr) {
      qpool->MarkSpilled();
    }
    if (release_bytes > 0u) {
      pool->Release(release_bytes);
    }
  }

  lk.lock();
  auto it = blocks_.find(id);
  assert(it != blocks_.end() &&
         "BlockEntry vanished while in BlockState::EVICTING");
  BlockEntry& settled = *it->second;
  settled.disk_path = std::move(new_disk_path);
  settled.stored_flag = stored_flag;
  settled.disk_bytes = disk_bytes;
  settled.has_disk_reservation = true;
  settled.tracked_bytes = 0u;
  settled.state = BlockState::EVICTED;
  if (resident_blocks_ > 0u) {
    --resident_blocks_;
  }
  resident_bytes_ -= static_cast<uint64_t>(raw_len);
  ++eviction_count_;
  state_cv_.notify_all();
  lk.unlock();
  return Status::Ok();
}

Result<bool> SpillEngine::EvictOldestUnpinnedForPool(OperatorMemoryPool* pool) {
  if (pool == nullptr) {
    return false;
  }

  std::unique_lock<std::mutex> lk(block_mu_);
  auto lru_it = unpinned_lru_by_pool_.find(pool);
  if (lru_it == unpinned_lru_by_pool_.end() || lru_it->second.Empty()) {
    return false;
  }

  BlockEntry* victim = lru_it->second.PopFront();
  if (lru_it->second.Empty()) {
    unpinned_lru_by_pool_.erase(lru_it);
  }
  if (victim == nullptr) {
    return false;
  }

  if (Status st = EvictUnlinkedEntryLocked(lk, *victim); !st.ok()) {
    return st;
  }
  return true;
}

Result<SpillBlockId> SpillEngine::CreateBlock(std::vector<uint8_t> raw_bytes,
                                              OperatorMemoryPool* pool,
                                              SpillCompressionCodec codec) {
  const size_t raw_len = raw_bytes.size();
  if (raw_len > SpillStream::kMaxFrameRawBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpillEngine::CreateBlock exceeds max block size");
  }

  bool keep_resident = true;
  uint64_t reserved_bytes = 0;

  if (pool != nullptr && raw_len > 0) {
    while (!pool->TryReserve(raw_len)) {
      auto evicted_res = EvictOldestUnpinnedForPool(pool);
      if (!evicted_res.ok()) {
        return evicted_res.status();
      }
      if (!evicted_res.value()) {
        keep_resident = false;
        break;
      }
    }
    if (keep_resident) {
      reserved_bytes = static_cast<uint64_t>(raw_len);
    }
  }

  std::string disk_path;
  uint8_t stored_flag = SpillStream::kFrameFlagRaw;
  uint64_t disk_bytes = 0;

  if (!keep_resident) {
    if (Status st =
            SpillBufferToDisk(raw_bytes.data(), raw_len, codec, &disk_path,
                              &stored_flag, &disk_bytes);
        !st.ok()) {
      return st;
    }

    total_spilled_bytes_disk_.fetch_add(disk_bytes, std::memory_order_relaxed);
    total_spilled_bytes_raw_.fetch_add(static_cast<uint64_t>(raw_len),
                                       std::memory_order_relaxed);
    if (pool != nullptr) {
      pool->RecordSpill(static_cast<uint64_t>(raw_len), disk_bytes, /*runs=*/1);
      if (const auto& qpool = pool->QueryPool(); qpool != nullptr) {
        qpool->MarkSpilled();
      }
    }
    raw_bytes.clear();
    raw_bytes.shrink_to_fit();
  }

  auto entry = std::make_unique<BlockEntry>();
  entry->pool = pool;
  entry->codec = codec;
  entry->raw_len = raw_len;
  entry->state = keep_resident ? BlockState::RESIDENT : BlockState::EVICTED;
  entry->tracked_bytes = reserved_bytes;
  entry->raw_data = std::move(raw_bytes);
  entry->disk_path = std::move(disk_path);
  entry->stored_flag = stored_flag;
  entry->disk_bytes = disk_bytes;
  entry->has_disk_reservation = !keep_resident;

  SpillBlockId assigned_id = kInvalidSpillBlockId;
  {
    std::lock_guard<std::mutex> lk(block_mu_);
    assigned_id = next_block_id_++;
    entry->id = assigned_id;

    ++active_blocks_;
    if (keep_resident) {
      ++resident_blocks_;
      resident_bytes_ += static_cast<uint64_t>(raw_len);
    } else {
      ++eviction_count_;
    }

    BlockEntry* raw_ptr = entry.get();
    blocks_.emplace(assigned_id, std::move(entry));
    LruPushBackLocked(*raw_ptr);
  }

  return assigned_id;
}

Result<PinnedBlockGuard> SpillEngine::PinBlock(SpillBlockId id) {
  OperatorMemoryPool* bound_pool = nullptr;
  size_t raw_len = 0;
  std::string disk_path;

  {
    std::unique_lock<std::mutex> lk(block_mu_);
    for (;;) {
      auto it = blocks_.find(id);
      if (it == blocks_.end()) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "SpillEngine::PinBlock unknown block id {}", id);
      }

      BlockEntry& entry = *it->second;
      if (entry.state == BlockState::EVICTING ||
          entry.state == BlockState::LOADING) {
        state_cv_.wait(lk);
        continue;
      }

      if (entry.state == BlockState::RESIDENT) {
        if (entry.pin_count == 0u) {
          LruUnlinkLocked(entry);
          ++pinned_blocks_;
        }
        ++entry.pin_count;
        return PinnedBlockGuard(this, id, entry.raw_data.data(),
                                entry.raw_data.size());
      }

      // Transition `EVICTED -> LOADING` so concurrent `PinBlock(id)` callers
      // wait on `state_cv_` instead of issuing duplicate disk reads.
      entry.state = BlockState::LOADING;
      bound_pool = entry.pool;
      raw_len = entry.raw_len;
      disk_path = entry.disk_path;
      break;
    }
  }

  auto abort_loading = [&](uint64_t reserved_bytes, const Status& err) {
    // Release any reserved RAM while still in `BlockState::LOADING` before
    // waking `DestroyBlock()` or `PinBlock()` waiters.
    if (bound_pool != nullptr && reserved_bytes > 0u) {
      bound_pool->Release(reserved_bytes);
    }
    {
      std::lock_guard<std::mutex> lk(block_mu_);
      auto it = blocks_.find(id);
      if (it != blocks_.end() && it->second->state == BlockState::LOADING) {
        it->second->state = BlockState::EVICTED;
        state_cv_.notify_all();
      }
    }
    return err;
  };

  uint64_t reserved_bytes = 0;
  if (bound_pool != nullptr && raw_len > 0) {
    bool reserved = false;
    while (!(reserved = bound_pool->TryReserve(raw_len))) {
      auto evicted_res = EvictOldestUnpinnedForPool(bound_pool);
      if (!evicted_res.ok()) {
        return abort_loading(0u, evicted_res.status());
      }
      if (!evicted_res.value()) {
        break;
      }
    }
    if (!reserved) {
      // Forward-progress contract for `<= 2` simultaneous pinned blocks when
      // all unpinned blocks for `bound_pool` have already been evicted.
      bound_pool->Reserve(raw_len);
    }
    reserved_bytes = static_cast<uint64_t>(raw_len);
  }

  std::vector<uint8_t> loaded;
  Status load_st = Status::Ok();

  if (raw_len > 0) {
    int fd = -1;
    do {
      fd = ::open(disk_path.c_str(), O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);

    if (fd < 0) {
      load_st = Status::Errorf(SqlState::INTERNAL_ERROR,
                               "SpillEngine failed to reopen '{}': {}",
                               disk_path, std::strerror(errno));
    } else {
      uint8_t hdr[SpillStream::kFrameHeaderBytes];
      load_st = io_detail::PreadAll(fd, hdr, sizeof(hdr), 0);

      if (load_st.ok()) {
        const uint8_t flags = hdr[0];
        const uint32_t hdr_raw_len = binary_codec::DecodeU32Le(hdr + 1);
        const uint32_t stored_len = binary_codec::DecodeU32Le(hdr + 5);

        const bool valid_flags = (flags == SpillStream::kFrameFlagRaw ||
                                  flags == SpillStream::kFrameFlagLz4 ||
                                  flags == SpillStream::kFrameFlagZstd);
        const bool valid_stored_len =
            (flags == SpillStream::kFrameFlagRaw)
                ? (static_cast<size_t>(stored_len) == raw_len)
                : (stored_len > 0 && static_cast<size_t>(stored_len) < raw_len);

        if (static_cast<size_t>(hdr_raw_len) != raw_len) {
          load_st = Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "SpillEngine block {} header raw_len {} != expected {}", id,
              hdr_raw_len, raw_len);
        } else if (!valid_flags) {
          load_st = Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "SpillEngine block {} unknown compression flag {}", id, flags);
        } else if (!valid_stored_len) {
          load_st = Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "SpillEngine block {} invalid stored_len {} for raw_len {}", id,
              stored_len, raw_len);
        } else {
          std::vector<uint8_t> stored_buf(stored_len);
          load_st =
              io_detail::PreadAll(fd, stored_buf.data(), stored_len, sizeof(hdr));
          if (load_st.ok()) {
            loaded.resize(raw_len);
            load_st = spill_detail::DecompressBlockPayload(flags, stored_buf.data(),
                                             stored_len, loaded.data(),
                                             raw_len);
          }
        }
      }
      ::close(fd);
    }
  }

  if (!load_st.ok()) {
    return abort_loading(reserved_bytes, load_st);
  }

  const uint8_t* pinned_ptr = nullptr;
  size_t pinned_len = 0;
  {
    std::lock_guard<std::mutex> lk(block_mu_);
    auto it = blocks_.find(id);
    assert(it != blocks_.end() &&
           "BlockEntry vanished while in BlockState::LOADING");
    BlockEntry& entry = *it->second;
    assert(entry.state == BlockState::LOADING);

    entry.raw_data = std::move(loaded);
    entry.tracked_bytes = reserved_bytes;
    entry.state = BlockState::RESIDENT;
    if (entry.pin_count == 0u) {
      ++pinned_blocks_;
    }
    ++entry.pin_count;
    ++resident_blocks_;
    resident_bytes_ += static_cast<uint64_t>(raw_len);
    ++reload_count_;
    pinned_ptr = entry.raw_data.data();
    pinned_len = entry.raw_data.size();
    state_cv_.notify_all();
  }

  return PinnedBlockGuard(this, id, pinned_ptr, pinned_len);
}

Status SpillEngine::EvictBlock(SpillBlockId id) {
  std::unique_lock<std::mutex> lk(block_mu_);
  for (;;) {
    auto it = blocks_.find(id);
    if (it == blocks_.end()) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "SpillEngine::EvictBlock unknown block id {}", id);
    }

    BlockEntry& entry = *it->second;
    if (entry.state == BlockState::EVICTING ||
        entry.state == BlockState::LOADING) {
      state_cv_.wait(lk);
      continue;
    }
    if (entry.pin_count > 0u) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "SpillEngine::EvictBlock cannot evict pinned "
                            "block {}",
                            id);
    }
    if (entry.state == BlockState::EVICTED) {
      return Status::Ok();
    }

    LruUnlinkLocked(entry);
    return EvictUnlinkedEntryLocked(lk, entry);
  }
}

void SpillEngine::UnpinBlock(SpillBlockId id) noexcept {
  std::lock_guard<std::mutex> lk(block_mu_);
  auto it = blocks_.find(id);
  if (it == blocks_.end()) {
    return;
  }

  BlockEntry& entry = *it->second;
  if (entry.pin_count > 0u) {
    --entry.pin_count;
    if (entry.pin_count == 0u) {
      if (pinned_blocks_ > 0u) {
        --pinned_blocks_;
      }
      LruPushBackLocked(entry);
      state_cv_.notify_all();
    }
  }
}

void SpillEngine::DestroyBlock(SpillBlockId id) noexcept {
  std::unique_ptr<BlockEntry> victim;
  {
    std::unique_lock<std::mutex> lk(block_mu_);
    for (;;) {
      auto it = blocks_.find(id);
      if (it == blocks_.end()) {
        return;
      }

      BlockEntry& entry = *it->second;
      if (entry.state == BlockState::EVICTING ||
          entry.state == BlockState::LOADING) {
        state_cv_.wait(lk);
        continue;
      }

      assert(entry.pin_count == 0u &&
             "SpillEngine::DestroyBlock called on a pinned block");
      LruUnlinkLocked(entry);
      victim = std::move(it->second);
      blocks_.erase(it);

      if (active_blocks_ > 0u) {
        --active_blocks_;
      }
      if (victim->state == BlockState::RESIDENT) {
        if (resident_blocks_ > 0u) {
          --resident_blocks_;
        }
        resident_bytes_ -= static_cast<uint64_t>(victim->raw_len);
      }
      break;
    }
  }

  if (victim->pool != nullptr && victim->tracked_bytes > 0u) {
    victim->pool->Release(victim->tracked_bytes);
  }
  if (!victim->disk_path.empty()) {
    io_detail::UnlinkSpillPath(victim->disk_path);
  }
  if (victim->has_disk_reservation && victim->disk_bytes > 0u) {
    ReleaseDiskBytes(victim->disk_bytes);
  }
}

SpillEngineStats SpillEngine::GetStats() const noexcept {
  SpillEngineStats s;
  {
    std::lock_guard<std::mutex> lk(block_mu_);
    s.active_blocks = active_blocks_;
    s.resident_blocks = resident_blocks_;
    s.pinned_blocks = pinned_blocks_;
    s.resident_bytes = resident_bytes_;
    s.eviction_count = eviction_count_;
    s.reload_count = reload_count_;
  }
  s.live_disk_bytes = live_disk_bytes_.load(std::memory_order_relaxed);
  s.max_disk_bytes = cfg_.max_disk_bytes;
  s.total_spilled_bytes_disk =
      total_spilled_bytes_disk_.load(std::memory_order_relaxed);
  s.total_spilled_bytes_raw =
      total_spilled_bytes_raw_.load(std::memory_order_relaxed);
  s.active_stream_files = active_stream_files_.load(std::memory_order_relaxed);
  s.active_sorted_files = active_sorted_files_.load(std::memory_order_relaxed);
  s.write_rate_limit_bps = cfg_.max_write_bytes_per_sec;
  return s;
}

void SpillEngine::OnStreamFileOpened() noexcept {
  active_stream_files_.fetch_add(1u, std::memory_order_relaxed);
}

void SpillEngine::OnStreamFileClosed() noexcept {
  uint64_t cur = active_stream_files_.load(std::memory_order_relaxed);
  while (cur > 0u && !active_stream_files_.compare_exchange_weak(
                         cur, cur - 1u, std::memory_order_relaxed,
                         std::memory_order_relaxed)) {
  }
}

void SpillEngine::OnSortedFileOpened() noexcept {
  active_sorted_files_.fetch_add(1u, std::memory_order_relaxed);
}

void SpillEngine::OnSortedFileClosed() noexcept {
  uint64_t cur = active_sorted_files_.load(std::memory_order_relaxed);
  while (cur > 0u && !active_sorted_files_.compare_exchange_weak(
                         cur, cur - 1u, std::memory_order_relaxed,
                         std::memory_order_relaxed)) {
  }
}

void SpillEngine::RecordSpillWrite(uint64_t disk_bytes,
                                   uint64_t raw_bytes) noexcept {
  total_spilled_bytes_disk_.fetch_add(disk_bytes, std::memory_order_relaxed);
  total_spilled_bytes_raw_.fetch_add(raw_bytes, std::memory_order_relaxed);
}

}  // namespace rocksql
