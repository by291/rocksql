#pragma once

// =============================================================================
// runtime/resource/spill_engine.hpp — Unified MemoryPool-Governed Spill Engine
// =============================================================================
//
// Provides RockSQL's unified spill subsystem inside `rocksql_runtime_res`
// (keeping `<lz4.h>` and `<zstd.h>` strictly `PRIVATE` to `spill_engine.cpp`):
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
//        - Pre-reserves the leading 9-byte frame header inside `write_buf_` and
//          persistent `comp_buf_` so both raw and compressed blocks flush in a
//          single `pwrite()` syscall, trimming oversized `comp_buf_` capacity
//          immediately after writing.
//        - Backs its 64 KiB write, compression, and read scratch buffers with
//          `TrackedByteBuffer` (`force = true`) so spilling at exact memory
//          saturation never self-OOMs while staying fully accounted in
//          `OperatorMemoryPool`.
//
//   4. Single-FD Partitioned Spill Primitives:
//        - `SpillBlockExtent`: immutable `{offset, disk_bytes, raw_bytes}`
//          descriptor for one framed block inside a backing file.
//        - `SpillBackingFile`: ref-counted (`std::shared_ptr`) single lazy OS
//          spill file shared across partitions/writers with thread-safe
//          single-`pwrite()` append and lock-free positional `pread()`.
//        - `SpillPartitionHandle`: lightweight move-only multi-segment handle
//          supporting O(1) zero-copy `Append(SpillPartitionHandle&&)` and
//          single-`pread()` extent scanning via `Reader`.
//        - `PartitionedSpillWriter`: multiplexes `P` logical partitions onto
//          a shared `SpillBackingFile` using bounded per-partition staging and
//          compression buffers tracked in `OperatorMemoryPool`.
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

#include "common/base/config.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "common/base/status.hpp"

namespace rocksql {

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
  friend class SpillEngine;

  PinnedBlockGuard(SpillEngine* engine, SpillBlockId id, const uint8_t* ptr,
                   size_t len) noexcept
      : engine_(engine), id_(id), ptr_(ptr), len_(len) {}

  SpillEngine* engine_ = nullptr;
  SpillBlockId id_ = kInvalidSpillBlockId;
  const uint8_t* ptr_ = nullptr;
  size_t len_ = 0;
};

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

  // Releases `write_buf_` and `comp_buf_` if no buffered bytes remain
  // (`write_buf_len_ == 0`), dropping idle write scratch on streams
  // transitioning to read-only.
  void ReleaseWriteBuffer() noexcept;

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

  // Rebinds this stream and its scratch buffers to `new_pool`, transferring
  // any live scratch buffer capacity via `TrackedByteBuffer::RebindPool()`.
  void RebindMemPool(OperatorMemoryPool* new_pool) noexcept;

  void Reset() noexcept;

 private:
  [[nodiscard]] Status FlushBufferedBlock();
  [[nodiscard]] Status WritePreframedBlock(uint8_t* raw_with_9b_prefix,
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
  TrackedByteBuffer comp_buf_;
  size_t write_buf_len_ = 0;
};

// =============================================================================
// Single-FD Partitioned Spill Primitives
// =============================================================================

// Immutable byte range of a single framed spill block inside a
// `SpillBackingFile`. `disk_bytes` includes the 9-byte frame header plus the
// stored payload; `raw_bytes` is the exact uncompressed payload byte length.
struct SpillBlockExtent {
  uint64_t offset = 0;
  uint32_t disk_bytes = 0;
  uint32_t raw_bytes = 0;
};

// Ref-counted single OS spill file shared across logical partitions and/or
// multiple `PartitionedSpillWriter`s (e.g., raw + partial partitions in
// `HashAgg` or build + null-key partitions in `HashJoin`).
//
// Concurrency & Lifetime Invariants:
//   - Lazily opens a single `.spill` file on the first `AppendPreframedBlock()`
//     call (0 OS fds opened if no data is ever flushed).
//   - Compression and 9-byte frame encoding happen lock-free in callers BEFORE
//     calling `AppendPreframedBlock()`; `write_mu_` serializes only the lazy
//     open and positional `pwrite()`.
//   - `Reader`s hold a `std::shared_ptr<SpillBackingFile>` and issue lock-free
//     positional `pread()` calls via `fd()` (`std::memory_order_acquire`),
//     never contending with writers or sibling readers.
//   - Destructor (triggered when the last writer AND last handle/reader drop)
//     closes and unlinks the `.spill` file, symmetrically invokes
//     `SpillEngine::OnStreamFileClosed()` strictly when `opened_` is true, and
//     releases all reserved `total_disk_bytes_` from `SpillEngine`.
class SpillBackingFile {
 public:
  SpillBackingFile(std::string spill_dir, std::string file_prefix,
                   SpillEngine* engine = nullptr);
  ~SpillBackingFile() noexcept;

  SpillBackingFile(const SpillBackingFile&) = delete;
  SpillBackingFile& operator=(const SpillBackingFile&) = delete;
  SpillBackingFile(SpillBackingFile&&) = delete;
  SpillBackingFile& operator=(SpillBackingFile&&) = delete;

  // Appends one already-framed block (`[9-byte header][stored_payload]`) in a
  // single positional `pwrite()`, enforcing `SpillEngine` disk quota (`53100
  // DISK_FULL`) and write throttling, and outputs its `SpillBlockExtent`.
  [[nodiscard]] Status AppendPreframedBlock(const uint8_t* framed_data,
                                            uint32_t frame_disk_bytes,
                                            uint32_t raw_bytes,
                                            OperatorMemoryPool* mem_pool,
                                            SpillBlockExtent* out_extent);

  // Thread-safe OS file descriptor accessor (`-1` if never opened).
  [[nodiscard]] int fd() const noexcept {
    return fd_.load(std::memory_order_acquire);
  }

  // Returns the backing `.spill` file path (empty until opened).
  [[nodiscard]] std::string file_path() const;

  [[nodiscard]] bool is_open() const noexcept {
    return fd_.load(std::memory_order_acquire) >= 0;
  }

  [[nodiscard]] uint64_t total_disk_bytes() const noexcept {
    return total_disk_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] SpillEngine* engine() const noexcept { return engine_; }

 private:
  std::string spill_dir_;
  std::string file_prefix_;
  SpillEngine* engine_ = nullptr;

  mutable std::mutex write_mu_;
  std::string file_path_;
  std::atomic<int> fd_{-1};
  bool opened_ = false;
  uint64_t next_offset_ = 0;
  std::atomic<uint64_t> total_disk_bytes_{0};
};

class PartitionedSpillWriter;

// Lightweight, move-only handle representing one logical spill partition
// across zero or more `SpillBackingFile` segments. Supports O(1) zero-copy
// multi-worker merge via `Append(SpillPartitionHandle&&)` and lock-free
// positional-`pread()` scanning via `NewReader()`.
class SpillPartitionHandle {
 public:
  struct Segment {
    std::shared_ptr<SpillBackingFile> file;
    std::vector<SpillBlockExtent> extents;
  };

  // Forward-only positional-`pread()` reader over a snapshot of `Segment`s.
  // Retains `std::shared_ptr<SpillBackingFile>` ownership for every segment so
  // underlying spill files remain alive even after the originating handle or
  // writer is destroyed.
  class Reader {
   public:
    explicit Reader(OperatorMemoryPool* mem_pool = nullptr) noexcept
        : compressed_buf_(mem_pool), frame_buf_(mem_pool) {}
    ~Reader() noexcept = default;

    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    Reader(Reader&& other) noexcept;
    Reader& operator=(Reader&& other) noexcept;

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
    friend class SpillPartitionHandle;
    friend class PartitionedSpillWriter;

    void Start(std::vector<Segment> segments);
    void Advance();
    [[nodiscard]] bool LoadNextExtent();

    std::vector<Segment> segments_;
    size_t seg_idx_ = 0;
    size_t ext_idx_ = 0;
    TrackedByteBuffer compressed_buf_;
    TrackedByteBuffer frame_buf_;
    bool using_raw_buf_ = false;
    size_t frame_pos_ = 0;
    size_t frame_len_ = 0;
    std::string cur_payload_;
    Status status_;
    bool valid_ = false;
  };

  SpillPartitionHandle() = default;
  SpillPartitionHandle(std::shared_ptr<SpillBackingFile> file,
                       std::vector<SpillBlockExtent> extents,
                       size_t record_count, uint64_t total_disk_bytes,
                       uint64_t total_uncompressed_bytes) noexcept;
  ~SpillPartitionHandle() noexcept = default;

  SpillPartitionHandle(const SpillPartitionHandle&) = delete;
  SpillPartitionHandle& operator=(const SpillPartitionHandle&) = delete;
  SpillPartitionHandle(SpillPartitionHandle&& other) noexcept;
  SpillPartitionHandle& operator=(SpillPartitionHandle&& other) noexcept;

  // Appends all segments from `other` without copying disk data, coalescing
  // adjacent segments that share the exact same `SpillBackingFile`.
  void Append(SpillPartitionHandle&& other) noexcept;

  [[nodiscard]] Reader NewReader(
      OperatorMemoryPool* mem_pool = nullptr) const;

  [[nodiscard]] bool Empty() const noexcept { return record_count_ == 0u; }
  [[nodiscard]] size_t RecordCount() const noexcept { return record_count_; }
  [[nodiscard]] uint64_t TotalDiskBytes() const noexcept {
    return total_disk_bytes_;
  }
  [[nodiscard]] uint64_t TotalUncompressedBytes() const noexcept {
    return total_uncompressed_bytes_;
  }
  [[nodiscard]] size_t SegmentCount() const noexcept {
    return segments_.size();
  }
  [[nodiscard]] const std::vector<Segment>& segments() const noexcept {
    return segments_;
  }

  void Reset() noexcept;

 private:
  std::vector<Segment> segments_;
  size_t record_count_ = 0;
  uint64_t total_disk_bytes_ = 0;
  uint64_t total_uncompressed_bytes_ = 0;
};

// Multiplexes `P` logical Grace-Hash spill partitions onto a single shared
// `SpillBackingFile` using bounded per-partition staging and compression
// buffers tracked in `OperatorMemoryPool`.
//
// Concurrency Contract:
//   - Concurrent `AppendRecord(p1, ...)` and `AppendRecord(p2, ...)` calls on
//     distinct `part_idx` values (`p1 != p2`) are thread-safe when callers hold
//     per-partition locks: each slot owns disjoint buffers/metadata and flushes
//     through thread-safe `SpillBackingFile::AppendPreframedBlock()`.
class PartitionedSpillWriter {
 public:
  static constexpr size_t kDefaultPartitionBufferBytes = 16 * 1024;

  PartitionedSpillWriter() = default;
  ~PartitionedSpillWriter() noexcept { Reset(); }

  PartitionedSpillWriter(const PartitionedSpillWriter&) = delete;
  PartitionedSpillWriter& operator=(const PartitionedSpillWriter&) = delete;
  PartitionedSpillWriter(PartitionedSpillWriter&& other) noexcept;
  PartitionedSpillWriter& operator=(PartitionedSpillWriter&& other) noexcept;

  // Initializes `num_partitions` logical partition slots backed either by
  // `shared_file` (when non-null) or a fresh lazy `SpillBackingFile`. Any
  // previous state is reset first.
  void Init(size_t num_partitions, std::string spill_dir,
            std::string file_prefix,
            SpillCompressionCodec codec = SpillCompressionCodec::LZ4,
            SpillEngine* engine = nullptr,
            OperatorMemoryPool* mem_pool = nullptr,
            std::shared_ptr<SpillBackingFile> shared_file = nullptr,
            size_t part_buf_bytes = kDefaultPartitionBufferBytes);

  [[nodiscard]] Status AppendRecord(size_t part_idx, std::string_view payload);
  [[nodiscard]] Status FlushPartition(size_t part_idx);
  [[nodiscard]] Status FlushAll();

  // Flushes `part_idx` and idempotently records only the newly flushed byte
  // delta on `tracker` (`runs = 1` on the first recorded delta for `part_idx`,
  // `0` on subsequent deltas). Safe across multi-phase lifecycles and partial
  // `53100 DISK_FULL` failures.
  [[nodiscard]] Status FlushPartitionAndRecord(size_t part_idx,
                                               OperatorMemoryPool* tracker);
  [[nodiscard]] Status FlushAllAndRecord(OperatorMemoryPool* tracker);

  // Releases `write_buf` and `comp_buf` strictly on slots with
  // `write_buf_len == 0` so unflushed bytes are never discarded.
  void ReleaseWriteBuffers() noexcept;

  // Transfers all flushed extents of `part_idx` into a `SpillPartitionHandle`
  // and clears the slot (requires `write_buf_len == 0`).
  [[nodiscard]] SpillPartitionHandle TakePartition(size_t part_idx) noexcept;

  // Snapshots `{file_, parts_[part_idx].extents}` into a `Reader` WITHOUT
  // consuming slot `part_idx` (supporting iterative append-flush-read loops
  // such as `RecursiveUnionSource`).
  [[nodiscard]] SpillPartitionHandle::Reader NewPartitionReader(
      size_t part_idx, OperatorMemoryPool* mem_pool = nullptr) const;

  [[nodiscard]] size_t NumPartitions() const noexcept { return parts_.size(); }
  [[nodiscard]] size_t RecordCount(size_t part_idx) const noexcept;
  [[nodiscard]] uint64_t TotalDiskBytes(size_t part_idx) const noexcept;
  [[nodiscard]] uint64_t TotalUncompressedBytes(size_t part_idx) const noexcept;
  [[nodiscard]] uint64_t TotalDiskBytes() const noexcept;
  [[nodiscard]] uint64_t TotalUncompressedBytes() const noexcept;
  [[nodiscard]] bool HasAnyRecords() const noexcept;
  [[nodiscard]] const std::shared_ptr<SpillBackingFile>& BackingFile()
      const noexcept {
    return file_;
  }
  [[nodiscard]] SpillCompressionCodec codec() const noexcept { return codec_; }

  void RebindMemPool(OperatorMemoryPool* new_pool) noexcept;
  void Reset() noexcept;

 private:
  struct PartitionSlot {
    explicit PartitionSlot(OperatorMemoryPool* pool = nullptr) noexcept
        : write_buf(pool), comp_buf(pool) {}

    TrackedByteBuffer write_buf;
    TrackedByteBuffer comp_buf;
    size_t write_buf_len = 0;
    std::vector<SpillBlockExtent> extents;
    size_t record_count = 0;
    uint64_t total_disk_bytes = 0;
    uint64_t total_uncompressed_bytes = 0;
    uint64_t recorded_disk_bytes = 0;
    uint64_t recorded_uncompressed_bytes = 0;
  };

  [[nodiscard]] Status FlushPreframedSlot(PartitionSlot& slot,
                                          uint8_t* raw_with_9b_prefix,
                                          size_t raw_len);

  std::shared_ptr<SpillBackingFile> file_;
  SpillCompressionCodec codec_ = SpillCompressionCodec::LZ4;
  SpillEngine* engine_ = nullptr;
  OperatorMemoryPool* mem_pool_ = nullptr;
  size_t part_buf_bytes_ = kDefaultPartitionBufferBytes;
  std::vector<PartitionSlot> parts_;
};

}  // namespace rocksql
