#pragma once

// =============================================================================
// common/io/spill_engine.hpp — Unified MemoryPool-Governed Spill Engine
// =============================================================================
//
// Provides RockSQL's unified spill subsystem inside `rocksql_common` (keeping
// `<lz4.h>` and `<zstd.h>` strictly `PRIVATE` to `spill_engine.cpp`):
//
//   1. `SpillCompressionCodec` (`NONE`, `LZ4`, `ZSTD`) + `CleanupStaleSpillFiles`
//
//   2. `SpillEngine` (Pin/Unpin Block Store + Disk Quota + Write Rate Limiter):
//        - Enforces a unified atomic `max_disk_bytes` (`temp_file_limit`,
//          returning `SqlState::DISK_FULL` / `53100`) and a token-bucket
//          `max_write_bytes_per_sec` write rate limiter shared across pin/unpin
//          blocks, `SpillStream`s, `SortedSpillFile`s, and `UndoSpillLog`s.
//        - Maintains per-`OperatorMemoryPool*` O(1) intrusive doubly-linked LRU
//          lists of unpinned resident blocks so eviction never performs O(N)
//          global scans or touches another pool's budget.
//        - Uses a zero-copy `BlockState` (`RESIDENT`, `EVICTING`, `EVICTED`,
//          `LOADING`) machine coordinated via `state_cv_`: `EvictBlock()` moves
//          `raw_data` out under `block_mu_`, performs compression + quota +
//          throttle + `pwrite()` outside the lock, and cleanly rolls back
//          `payload` into `entry->raw_data` on failure (including `53100`).
//
//   3. `SpillStream` (Framed Sequential / Range-Readable Record Stream):
//        - 9-byte framed block format:
//            [codec_flag: uint8 (0=raw, 1=lz4, 2=zstd)]
//            [raw_len:    uint32 LE]
//            [stored_len: uint32 LE]
//            [payload:    stored_len bytes]
//        - Backs its 64 KiB write, compression, and read scratch buffers with
//          `TrackedByteBuffer` (`force = true`) so spilling at exact memory
//          saturation never self-OOMs while staying fully accounted in
//          `OperatorMemoryPool`.
// =============================================================================

#include <ankerl/unordered_dense.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/memory_pool.hpp"
#include "common/status.hpp"

namespace rocksql {

// Isolated inline namespace prevents duplicate linker symbols and ODR clashes
// while legacy spill headers remain linked before caller migration completes.
inline namespace spill_engine_types {

// Compression codec applied to spilled blocks and framed spill streams.
enum class SpillCompressionCodec : uint8_t {
  NONE = 0,
  LZ4 = 1,
  ZSTD = 2,
};

// Returns the canonical lowercase GUC name (`"none"`, `"lz4"`, `"zstd"`).
[[nodiscard]] constexpr std::string_view SpillCompressionCodecName(
    SpillCompressionCodec codec) noexcept {
  switch (codec) {
    case SpillCompressionCodec::NONE:
      return "none";
    case SpillCompressionCodec::LZ4:
      return "lz4";
    case SpillCompressionCodec::ZSTD:
      return "zstd";
  }
  return "lz4";
}

// Parses a case-insensitive GUC value (`"none"`, `"off"`, `"lz4"`, `"zstd"`).
[[nodiscard]] Result<SpillCompressionCodec> ParseSpillCompressionCodec(
    std::string_view text);

// Removes all stale `*.spill` files in `spill_dir` left behind by a prior
// crash. Safe to invoke on a non-existent or empty directory (returns 0).
[[nodiscard]] Result<size_t> CleanupStaleSpillFiles(
    const std::string& spill_dir);

namespace io_detail {

// Caller-local buffered positional reader state backed by POSIX `pread()`.
// Holding the read-ahead buffer per cursor avoids sharing or mutating the
// kernel file descriptor's seek offset across concurrent readers.
struct PreadBuffer {
  explicit PreadBuffer(OperatorMemoryPool* pool = nullptr) noexcept
      : buf(pool) {}

  int fd = -1;
  uint64_t next_file_offset = 0;
  uint64_t end_offset = 0;
  TrackedByteBuffer buf;
  size_t buf_pos = 0;
  size_t buf_len = 0;
};

void CloseAndUnlink(int* fd, std::string* file_path) noexcept;

[[nodiscard]] Status OpenUniqueSpillFile(const std::string& spill_dir,
                                         std::string_view prefix, int* out_fd,
                                         std::string* out_path);

[[nodiscard]] Status PwriteAll(int fd, const void* data, size_t len,
                               uint64_t offset);

[[nodiscard]] Status PreadAll(int fd, void* data, size_t len, uint64_t offset);

[[nodiscard]] Status FtruncateAll(int fd, uint64_t length);

void PreadBufInit(PreadBuffer* pb, int fd, uint64_t start_offset,
                  uint64_t end_offset) noexcept;

[[nodiscard]] uint64_t PreadBufRemaining(const PreadBuffer& pb) noexcept;

[[nodiscard]] bool PreadBufAtEof(const PreadBuffer& pb) noexcept;

[[nodiscard]] Status PreadBufReadExact(PreadBuffer* pb, void* dst, size_t n,
                                       size_t io_buf_bytes,
                                       bool force_mem = false);

[[nodiscard]] Status PreadBufSkip(PreadBuffer* pb, size_t n);

}  // namespace io_detail

}  // namespace spill_engine_types

// Opaque handle identifying a managed block inside `SpillEngine`.
using SpillBlockId = uint64_t;
inline constexpr SpillBlockId kInvalidSpillBlockId = 0;

// Runtime configuration for `SpillEngine`. Zero limits mean unlimited.
struct SpillEngineConfig {
  std::string spill_dir;
  uint64_t max_disk_bytes = 0;
  uint64_t max_write_bytes_per_sec = 0;
};

// Live observability snapshot across all managed blocks and attached files.
struct SpillEngineStats {
  uint64_t active_blocks = 0;
  uint64_t resident_blocks = 0;
  uint64_t pinned_blocks = 0;
  uint64_t resident_bytes = 0;
  uint64_t live_disk_bytes = 0;
  uint64_t max_disk_bytes = 0;
  uint64_t total_spilled_bytes_disk = 0;
  uint64_t total_spilled_bytes_raw = 0;
  uint64_t eviction_count = 0;
  uint64_t reload_count = 0;
  uint64_t active_stream_files = 0;
  uint64_t active_sorted_files = 0;
  uint64_t write_rate_limit_bps = 0;
};

class SpillEngine;

inline namespace spill_engine_types {

// RAII pin guard keeping a managed block resident in RAM until released.
// While pinned, `data()` remains valid and immutable with zero lock contention.
class PinnedBlockGuard {
 public:
  PinnedBlockGuard() = default;
  ~PinnedBlockGuard() noexcept;

  PinnedBlockGuard(const PinnedBlockGuard&) = delete;
  PinnedBlockGuard& operator=(const PinnedBlockGuard&) = delete;
  PinnedBlockGuard(PinnedBlockGuard&& other) noexcept;
  PinnedBlockGuard& operator=(PinnedBlockGuard&& other) noexcept;

  [[nodiscard]] std::span<const uint8_t> data() const noexcept {
    return (ptr_ != nullptr) ? std::span<const uint8_t>(ptr_, len_)
                             : std::span<const uint8_t>{};
  }
  [[nodiscard]] SpillBlockId id() const noexcept { return id_; }
  [[nodiscard]] explicit operator bool() const noexcept {
    return engine_ != nullptr && id_ != kInvalidSpillBlockId;
  }

  void Reset() noexcept;

 private:
  friend class ::rocksql::SpillEngine;

  PinnedBlockGuard(SpillEngine* engine, SpillBlockId id, const uint8_t* ptr,
                   size_t len) noexcept
      : engine_(engine), id_(id), ptr_(ptr), len_(len) {}

  SpillEngine* engine_ = nullptr;
  SpillBlockId id_ = kInvalidSpillBlockId;
  const uint8_t* ptr_ = nullptr;
  size_t len_ = 0;
};

}  // namespace spill_engine_types

// Optional RAII owner for a `SpillBlockId` guaranteeing `DestroyBlock()` runs
// deterministically on scope exit (strictly before `~OperatorMemoryPool()`).
class SpillBlockHandle {
 public:
  SpillBlockHandle() = default;
  SpillBlockHandle(SpillEngine* engine, SpillBlockId id) noexcept
      : engine_(engine), id_(id) {}
  ~SpillBlockHandle() noexcept { Reset(); }

  SpillBlockHandle(const SpillBlockHandle&) = delete;
  SpillBlockHandle& operator=(const SpillBlockHandle&) = delete;
  SpillBlockHandle(SpillBlockHandle&& other) noexcept;
  SpillBlockHandle& operator=(SpillBlockHandle&& other) noexcept;

  [[nodiscard]] SpillBlockId id() const noexcept { return id_; }
  [[nodiscard]] explicit operator bool() const noexcept {
    return engine_ != nullptr && id_ != kInvalidSpillBlockId;
  }

  void Reset() noexcept;

 private:
  SpillEngine* engine_ = nullptr;
  SpillBlockId id_ = kInvalidSpillBlockId;
};

// Unified pin/unpin spill block manager, disk quota coordinator, and write
// I/O rate limiter shared across all RockSQL spill consumers.
class SpillEngine {
 public:
  explicit SpillEngine(SpillEngineConfig cfg);
  explicit SpillEngine(std::string spill_dir);
  ~SpillEngine() noexcept;

  SpillEngine(const SpillEngine&) = delete;
  SpillEngine& operator=(const SpillEngine&) = delete;
  SpillEngine(SpillEngine&&) = delete;
  SpillEngine& operator=(SpillEngine&&) = delete;

  // Stores `raw_bytes` as a managed block bound to `pool` (`pool == nullptr`
  // keeps the block resident untracked unless evicted via `EvictBlock`). When
  // `pool->TryReserve(raw_bytes.size())` fails, evicts oldest unpinned blocks
  // from `pool` in O(1) until space fits, or spills this block directly.
  [[nodiscard]] Result<SpillBlockId> CreateBlock(
      std::vector<uint8_t> raw_bytes, OperatorMemoryPool* pool = nullptr,
      SpillCompressionCodec codec = SpillCompressionCodec::LZ4);

  // Pins `id` in RAM and returns a `PinnedBlockGuard`. Waits cleanly on
  // `state_cv_` if another thread is concurrently evicting or reloading `id`.
  [[nodiscard]] Result<PinnedBlockGuard> PinBlock(SpillBlockId id);

  // Explicitly evicts an unpinned resident block to disk (releasing its bound
  // `OperatorMemoryPool` reservation). On quota (`53100`) or I/O error,
  // restores the moved-out payload back into the entry and re-links LRU.
  [[nodiscard]] Status EvictBlock(SpillBlockId id);

  // Destroys a block (waiting for any active `EVICTING`/`LOADING` transition
  // to settle; caller must ensure `pin_count == 0`), releasing resident RAM,
  // unlinking any backing `.spill` file, and returning `disk_bytes` to quota.
  void DestroyBlock(SpillBlockId id) noexcept;

  // Atomically reserves `bytes` against `max_disk_bytes_` (`0` = unlimited,
  // still updating `live_disk_bytes_`). Returns `SqlState::DISK_FULL` (`53100`)
  // if `live_disk_bytes_ + bytes > max_disk_bytes_`.
  [[nodiscard]] Status TryReserveDiskBytes(uint64_t bytes) noexcept;

  // Returns `bytes` (saturating at 0) back to the live disk quota counter.
  void ReleaseDiskBytes(uint64_t bytes) noexcept;

  // Token-bucket write throttle (`0` = disabled). Sleeps outside `rate_mu_` in
  // `<= 10ms` slices checking `cancel_flag`.
  void ThrottleWrite(
      uint64_t bytes,
      const std::atomic<bool>* cancel_flag = nullptr) noexcept;

  void OnStreamFileOpened() noexcept;
  void OnStreamFileClosed() noexcept;
  void OnSortedFileOpened() noexcept;
  void OnSortedFileClosed() noexcept;
  void RecordSpillWrite(uint64_t disk_bytes, uint64_t raw_bytes) noexcept;

  [[nodiscard]] SpillEngineStats GetStats() const noexcept;
  [[nodiscard]] const std::string& spill_dir() const noexcept {
    return cfg_.spill_dir;
  }
  [[nodiscard]] uint64_t max_disk_bytes() const noexcept {
    return cfg_.max_disk_bytes;
  }
  [[nodiscard]] uint64_t max_write_bytes_per_sec() const noexcept {
    return cfg_.max_write_bytes_per_sec;
  }

 private:
  friend class PinnedBlockGuard;

  enum class BlockState : uint8_t {
    RESIDENT = 0,
    EVICTING = 1,
    EVICTED = 2,
    LOADING = 3,
  };

  struct BlockEntry;
  struct IntrusiveLruList;

  void LruPushBackLocked(BlockEntry& entry);
  void LruUnlinkLocked(BlockEntry& entry) noexcept;
  void UnpinBlock(SpillBlockId id) noexcept;

  // Evicts the oldest unpinned resident block belonging strictly to `pool` in
  // O(1) time. Returns `true` iff a victim was transitioned and evicted.
  [[nodiscard]] Result<bool> EvictOldestUnpinnedForPool(
      OperatorMemoryPool* pool);

  // Completes eviction of an unpinned `RESIDENT` entry already unlinked from
  // LRU. Caller passes an owned locked `std::unique_lock` on `block_mu_`; this
  // method always unlocks `lk` before returning.
  [[nodiscard]] Status EvictUnlinkedEntryLocked(
      std::unique_lock<std::mutex>& lk, BlockEntry& entry);

  // Compresses (if helpful), checks disk quota, throttles, and persists
  // `[raw_data, raw_data + raw_len)` into a fresh `.spill` file outside
  // `block_mu_`. Automatically rolls back disk quota & partial file on error.
  [[nodiscard]] Status SpillBufferToDisk(const uint8_t* raw_data,
                                         size_t raw_len,
                                         SpillCompressionCodec codec,
                                         std::string* out_path,
                                         uint8_t* out_stored_flag,
                                         uint64_t* out_disk_bytes);

  SpillEngineConfig cfg_;

  // Lock hierarchy: `block_mu_` and `rate_mu_` are NEVER nested with each
  // other, and `OperatorMemoryPool` methods are always invoked outside
  // `block_mu_`.
  mutable std::mutex block_mu_;
  std::condition_variable state_cv_;
  uint64_t next_block_id_ = 1;
  ankerl::unordered_dense::map<SpillBlockId, std::unique_ptr<BlockEntry>>
      blocks_;
  ankerl::unordered_dense::map<OperatorMemoryPool*, IntrusiveLruList>
      unpinned_lru_by_pool_;

  uint64_t active_blocks_ = 0;
  uint64_t resident_blocks_ = 0;
  uint64_t pinned_blocks_ = 0;
  uint64_t resident_bytes_ = 0;
  uint64_t eviction_count_ = 0;
  uint64_t reload_count_ = 0;

  // Dedicated token-bucket rate limiter state (never nested with `block_mu_`).
  mutable std::mutex rate_mu_;
  std::chrono::steady_clock::time_point rate_last_refill_{};
  double rate_tokens_ = 0.0;
  bool rate_initialized_ = false;

  // Cache-line-aligned atomic quota and telemetry counters.
  alignas(64) std::atomic<uint64_t> live_disk_bytes_{0};
  alignas(64) std::atomic<uint64_t> total_spilled_bytes_disk_{0};
  alignas(64) std::atomic<uint64_t> total_spilled_bytes_raw_{0};
  alignas(64) std::atomic<uint64_t> active_stream_files_{0};
  alignas(64) std::atomic<uint64_t> active_sorted_files_{0};
};

// =============================================================================
// SpillStream — Framed Append-Only & Range-Readable Spill Record Stream
// =============================================================================
class SpillStream {
 public:
  static constexpr size_t kIoBufferBytes = 64 * 1024;
  static constexpr size_t kFrameHeaderBytes = 9;
  static constexpr uint8_t kFrameFlagRaw = 0x00;
  static constexpr uint8_t kFrameFlagLz4 = 0x01;
  static constexpr uint8_t kFrameFlagZstd = 0x02;
  static constexpr size_t kMaxFrameRawBytes = 256ULL * 1024ULL * 1024ULL;

  // Forward-only positional-`pread()` reader iterating over all flushed framed
  // blocks in `[start_offset, end_offset)` and yielding decoded records.
  // Backs its scratch buffers with `TrackedByteBuffer` (`force = true`).
  class Reader {
   public:
    explicit Reader(OperatorMemoryPool* mem_pool = nullptr) noexcept
        : reader_(mem_pool),
          compressed_buf_(mem_pool),
          frame_buf_(mem_pool) {}
    ~Reader() noexcept = default;

    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    Reader(Reader&&) noexcept = default;
    Reader& operator=(Reader&&) noexcept = default;

    [[nodiscard]] bool Valid() const noexcept {
      return valid_ && status_.ok();
    }

    void Next();

    [[nodiscard]] std::string_view Payload() const noexcept {
      return cur_payload_;
    }

    [[nodiscard]] const Status& status() const noexcept { return status_; }

    void Reset() noexcept;

   private:
    friend class SpillStream;

    void Advance();
    [[nodiscard]] bool LoadNextFrame();

    io_detail::PreadBuffer reader_;
    TrackedByteBuffer compressed_buf_;
    TrackedByteBuffer frame_buf_;
    size_t frame_pos_ = 0;
    size_t frame_len_ = 0;
    std::string cur_payload_;
    Status status_;
    bool valid_ = false;
  };

  SpillStream() = default;
  SpillStream(std::string spill_dir, std::string file_prefix,
              SpillCompressionCodec codec = SpillCompressionCodec::LZ4,
              SpillEngine* engine = nullptr,
              OperatorMemoryPool* mem_pool = nullptr);
  SpillStream(std::string spill_dir, std::string file_prefix,
              bool enable_compression, SpillEngine* engine = nullptr,
              OperatorMemoryPool* mem_pool = nullptr);
  ~SpillStream() noexcept;

  SpillStream(const SpillStream&) = delete;
  SpillStream& operator=(const SpillStream&) = delete;
  SpillStream(SpillStream&& other) noexcept;
  SpillStream& operator=(SpillStream&& other) noexcept;

  void Configure(std::string spill_dir, std::string file_prefix,
                 SpillCompressionCodec codec = SpillCompressionCodec::LZ4,
                 SpillEngine* engine = nullptr,
                 OperatorMemoryPool* mem_pool = nullptr) noexcept;
  void Configure(std::string spill_dir, std::string file_prefix,
                 bool enable_compression, SpillEngine* engine = nullptr,
                 OperatorMemoryPool* mem_pool = nullptr) noexcept;

  [[nodiscard]] Status AppendRecord(std::string_view payload);
  [[nodiscard]] Status Flush();

  [[nodiscard]] size_t RecordCount() const noexcept { return record_count_; }

  // Actual on-disk bytes written across all flushed frames (compressed + 9B
  // frame headers).
  [[nodiscard]] uint64_t SpilledBytesDisk() const noexcept {
    return flushed_disk_bytes_;
  }
  [[nodiscard]] uint64_t TotalDiskBytes() const noexcept {
    return flushed_disk_bytes_;
  }

  // Logical pre-compression bytes across all flushed frames (sum of `raw_len`).
  [[nodiscard]] uint64_t SpilledBytesRaw() const noexcept {
    return logical_uncompressed_bytes_;
  }
  [[nodiscard]] uint64_t TotalUncompressedBytes() const noexcept {
    return logical_uncompressed_bytes_;
  }

  [[nodiscard]] SpillCompressionCodec codec() const noexcept { return codec_; }
  [[nodiscard]] bool compression_enabled() const noexcept {
    return codec_ != SpillCompressionCodec::NONE;
  }

  // Exact frame-aligned on-disk byte offset of all flushed frames.
  [[nodiscard]] uint64_t CurrentWriteOffset() const noexcept {
    return flushed_disk_bytes_;
  }

  [[nodiscard]] const std::string& file_path() const noexcept {
    return file_path_;
  }

  [[nodiscard]] Reader NewReader();
  [[nodiscard]] Reader NewRangeReader(uint64_t start_offset,
                                      uint64_t end_offset);

  void Reset() noexcept;

 private:
  [[nodiscard]] Status WriteFramedBlock(const uint8_t* raw_data,
                                        size_t raw_len);

  std::string spill_dir_;
  std::string file_prefix_;
  std::string file_path_;
  int fd_ = -1;
  SpillCompressionCodec codec_ = SpillCompressionCodec::LZ4;
  SpillEngine* engine_ = nullptr;
  OperatorMemoryPool* mem_pool_ = nullptr;
  uint64_t flushed_disk_bytes_ = 0;
  uint64_t logical_uncompressed_bytes_ = 0;
  size_t record_count_ = 0;
  TrackedByteBuffer write_buf_;
  size_t write_buf_len_ = 0;
  TrackedByteBuffer compress_scratch_;
};

}  // namespace rocksql
