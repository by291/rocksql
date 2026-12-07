#pragma once

// =============================================================================
// common/io/temp_block_manager.hpp — Unified Pin/Unpin & Framed Spill Engine
// =============================================================================
//
// Provides RockSQL's single, `MemoryManager`-governed temporary spill engine
// inside `rocksql_common` (keeping `<lz4.h>` and `<zstd.h>` strictly `PRIVATE`
// to `temp_block_manager.cpp`):
//
//   1. `SpillCompressionCodec`:
//        - `NONE (0)`: raw uncompressed frames
//        - `LZ4  (1)`: default low-CPU compression for concurrent HTAP load
//        - `ZSTD (2)`: Zstd level 1 higher-ratio compression under disk/I/O
//                      pressure (GUC-selectable via `SET spill_compression`)
//
//   2. `TempBlockManager` (Pin/Unpin Block Store):
//        - Stores opaque binary blocks permanently bound to the caller's
//          single-owner `MemoryTracker*` (or untracked when `nullptr`).
//        - Automatically evicts unpinned LRU blocks belonging strictly to the
//          caller's `MemoryTracker*` when `TryReserve` fails (never touching
//          another session's non-atomic `MemoryTracker`).
//        - Guarantees forward progress on `PinBlock()` for callers holding
//          `<= 2` simultaneous pins by falling back to unconditional
//          `MemoryTracker::Reserve()` after evicting all unpinned blocks of
//          that tracker (matching `WindowPageCache::PinPage`).
//        - Lifetime contract: callers MUST destroy all blocks bound to a
//          `MemoryTracker*` (e.g. via `TempBlockHandle` or `DestroyBlock`)
//          strictly before `~MemoryTracker()` runs.
//
//   3. `TempBlockStream` (Framed Sequential / Range-Readable Record Stream):
//        - Unified 9-byte framed block format:
//            [codec_flag: uint8 (0=raw, 1=lz4, 2=zstd)]
//            [raw_len:    uint32 LE]
//            [stored_len: uint32 LE]
//            [payload:    stored_len bytes]
//        - Automatic raw fallback when compressed output >= `raw_len`.
//        - Exact frame-aligned `CurrentWriteOffset()` + positional-`pread()`
//          `NewReader()` and `NewRangeReader(start_offset, end_offset)`.
//        - Backs all spillable execution operators (`HashJoin`, `HashAgg`,
//          `Sort`, `Distinct`, `SetOp`, `StreamAgg`, `Cte`, `RangeJoin`,
//          `Union`, `DmlReturning`) and `AlterTableExecutor`'s
//          `SpillableRowStream`.
//
//   4. `CleanupStaleSpillFiles(spill_dir)`:
//        - Removes orphaned `*.spill` files left by a prior crash on startup.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/memory_manager.hpp"
#include "common/status.hpp"

namespace rocksql {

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

// Opaque handle identifying a managed block inside `TempBlockManager`.
using TempBlockId = uint64_t;
inline constexpr TempBlockId kInvalidTempBlockId = 0;

// Removes all stale `*.spill` files in `spill_dir` left behind by a prior
// crash. Safe to invoke on a non-existent or empty directory (returns 0).
[[nodiscard]] Result<size_t> CleanupStaleSpillFiles(
    const std::string& spill_dir);

// Live observability snapshot across all managed blocks and attached streams.
struct TempBlockStats {
  uint64_t active_blocks = 0;
  uint64_t resident_blocks = 0;
  uint64_t pinned_blocks = 0;
  uint64_t resident_bytes = 0;
  uint64_t total_spilled_bytes_disk = 0;
  uint64_t total_spilled_bytes_raw = 0;
  uint64_t eviction_count = 0;
  uint64_t reload_count = 0;
  uint64_t active_stream_files = 0;
};

class TempBlockManager;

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
  [[nodiscard]] TempBlockId id() const noexcept { return id_; }
  [[nodiscard]] explicit operator bool() const noexcept {
    return manager_ != nullptr && id_ != kInvalidTempBlockId;
  }

  void Reset() noexcept;

 private:
  friend class TempBlockManager;

  PinnedBlockGuard(TempBlockManager* manager, TempBlockId id,
                   const uint8_t* ptr, size_t len) noexcept
      : manager_(manager), id_(id), ptr_(ptr), len_(len) {}

  TempBlockManager* manager_ = nullptr;
  TempBlockId id_ = kInvalidTempBlockId;
  const uint8_t* ptr_ = nullptr;
  size_t len_ = 0;
};

// Optional RAII owner for a `TempBlockId` guaranteeing `DestroyBlock()` runs
// deterministically on scope exit (strictly before `~MemoryTracker()`).
class TempBlockHandle {
 public:
  TempBlockHandle() = default;
  TempBlockHandle(TempBlockManager* manager, TempBlockId id) noexcept
      : manager_(manager), id_(id) {}
  ~TempBlockHandle() noexcept { Reset(); }

  TempBlockHandle(const TempBlockHandle&) = delete;
  TempBlockHandle& operator=(const TempBlockHandle&) = delete;
  TempBlockHandle(TempBlockHandle&& other) noexcept;
  TempBlockHandle& operator=(TempBlockHandle&& other) noexcept;

  [[nodiscard]] TempBlockId id() const noexcept { return id_; }
  [[nodiscard]] explicit operator bool() const noexcept {
    return manager_ != nullptr && id_ != kInvalidTempBlockId;
  }

  void Reset() noexcept;

 private:
  TempBlockManager* manager_ = nullptr;
  TempBlockId id_ = kInvalidTempBlockId;
};

// Database-wide (or standalone) pin/unpin spill block manager and stream
// accounting coordinator.
class TempBlockManager {
 public:
  explicit TempBlockManager(std::string spill_dir);
  ~TempBlockManager() noexcept;

  TempBlockManager(const TempBlockManager&) = delete;
  TempBlockManager& operator=(const TempBlockManager&) = delete;
  TempBlockManager(TempBlockManager&&) = delete;
  TempBlockManager& operator=(TempBlockManager&&) = delete;

  // Stores `raw_bytes` as a managed block permanently bound to `tracker`
  // (`tracker == nullptr` keeps the block resident untracked unless explicitly
  // evicted via `EvictBlock`). If `tracker != nullptr` and
  // `tracker->TryReserve(raw_bytes.size())` fails, evicts unpinned LRU blocks
  // belonging strictly to `tracker` first; if still unable to stay resident,
  // spills this block directly to disk compressed with `codec`.
  [[nodiscard]] Result<TempBlockId> CreateBlock(
      std::vector<uint8_t> raw_bytes, MemoryTracker* tracker = nullptr,
      SpillCompressionCodec codec = SpillCompressionCodec::LZ4);

  // Pins `id` in RAM and returns a `PinnedBlockGuard` (billing resident bytes
  // against the block's bound `tracker`). If evicted, reloads and decompresses
  // from disk, first evicting unpinned LRU blocks owned by that same `tracker`
  // until `TryReserve(raw_len)` succeeds. Never evicts any block with
  // `pin_count > 0`; if `TryReserve` still fails after all unpinned blocks of
  // `tracker` are evicted, falls back to unconditional `tracker->Reserve()` to
  // guarantee forward progress for `<= 2` simultaneous pins.
  [[nodiscard]] Result<PinnedBlockGuard> PinBlock(TempBlockId id);

  // Explicitly evicts an unpinned resident block to disk (releasing its bound
  // `MemoryTracker` reservation immediately).
  [[nodiscard]] Status EvictBlock(TempBlockId id);

  // Destroys a block (must have `pin_count == 0`), releasing resident RAM on
  // its bound `MemoryTracker` and unlinking its backing spill file if spilled.
  void DestroyBlock(TempBlockId id) noexcept;

  [[nodiscard]] TempBlockStats GetStats() const noexcept;
  [[nodiscard]] const std::string& spill_dir() const noexcept {
    return spill_dir_;
  }

  // Stream telemetry hooks invoked by `TempBlockStream`.
  void OnStreamFileOpened() noexcept;
  void OnStreamFileClosed() noexcept;
  void OnStreamFrameWritten(uint64_t disk_bytes, uint64_t raw_bytes) noexcept;

 private:
  friend class PinnedBlockGuard;

  struct BlockEntry;

  void UnpinBlock(TempBlockId id) noexcept;

  // Attempts to evict one oldest unpinned resident block belonging strictly to
  // `tracker` (skipping `exclude_id`). Returns `true` if a victim was evicted.
  [[nodiscard]] Result<bool> EvictOldestUnpinnedForTracker(
      MemoryTracker* tracker, TempBlockId exclude_id);

  // Writes a compressed/raw block payload to a unique `.spill` file in
  // `spill_dir_` without holding `mu_`.
  [[nodiscard]] Status SpillBufferToDisk(const uint8_t* raw_data,
                                         size_t raw_len,
                                         SpillCompressionCodec codec,
                                         std::string* out_path,
                                         uint8_t* out_stored_flag,
                                         uint64_t* out_disk_bytes);

  std::string spill_dir_;

  mutable std::mutex mu_;
  uint64_t next_block_id_ = 1;
  uint64_t lru_clock_ = 0;
  std::unordered_map<TempBlockId, std::unique_ptr<BlockEntry>> blocks_;

  // Live block counters protected by `mu_`.
  uint64_t active_blocks_ = 0;
  uint64_t resident_blocks_ = 0;
  uint64_t pinned_blocks_ = 0;
  uint64_t resident_bytes_ = 0;
  uint64_t eviction_count_ = 0;
  uint64_t reload_count_ = 0;

  // Lock-free monotonic spill byte and active stream file counters shared
  // between pin/unpin blocks and attached `TempBlockStream`s.
  std::atomic<uint64_t> total_spilled_bytes_disk_{0};
  std::atomic<uint64_t> total_spilled_bytes_raw_{0};
  std::atomic<uint64_t> active_stream_files_{0};
};

// =============================================================================
// TempBlockStream — Framed Append-Only & Range-Readable Spill Record Stream
// =============================================================================
class TempBlockStream {
 public:
  static constexpr size_t kIoBufferBytes = 64 * 1024;
  static constexpr size_t kFrameHeaderBytes = 9;
  static constexpr uint8_t kFrameFlagRaw = 0x00;
  static constexpr uint8_t kFrameFlagLz4 = 0x01;
  static constexpr uint8_t kFrameFlagZstd = 0x02;
  static constexpr size_t kMaxFrameRawBytes = 256ULL * 1024ULL * 1024ULL;

  // Forward-only positional-`pread()` reader iterating over all flushed framed
  // blocks in `[start_offset, end_offset)` and yielding decoded records.
  class Reader {
   public:
    Reader() = default;
    ~Reader() = default;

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

   private:
    friend class TempBlockStream;

    struct PreadState {
      int fd = -1;
      uint64_t next_file_offset = 0;
      uint64_t end_offset = 0;
      std::vector<uint8_t> buf;
      size_t buf_pos = 0;
      size_t buf_len = 0;
    };

    [[nodiscard]] uint64_t PreadRemaining() const noexcept;
    [[nodiscard]] Status PreadExact(void* dst, size_t n);
    void Advance();
    [[nodiscard]] bool LoadNextFrame();

    PreadState reader_;
    std::vector<uint8_t> compressed_buf_;
    std::vector<uint8_t> frame_buf_;
    size_t frame_pos_ = 0;
    size_t frame_len_ = 0;
    std::string cur_payload_;
    Status status_;
    bool valid_ = false;
  };

  TempBlockStream() = default;
  TempBlockStream(std::string spill_dir, std::string file_prefix,
                  SpillCompressionCodec codec = SpillCompressionCodec::LZ4,
                  TempBlockManager* manager = nullptr);
  TempBlockStream(std::string spill_dir, std::string file_prefix,
                  bool enable_compression, TempBlockManager* manager = nullptr);
  ~TempBlockStream() noexcept;

  TempBlockStream(const TempBlockStream&) = delete;
  TempBlockStream& operator=(const TempBlockStream&) = delete;
  TempBlockStream(TempBlockStream&& other) noexcept;
  TempBlockStream& operator=(TempBlockStream&& other) noexcept;

  void Configure(std::string spill_dir, std::string file_prefix,
                 SpillCompressionCodec codec = SpillCompressionCodec::LZ4,
                 TempBlockManager* manager = nullptr) noexcept;
  void Configure(std::string spill_dir, std::string file_prefix,
                 bool enable_compression,
                 TempBlockManager* manager = nullptr) noexcept;

  [[nodiscard]] Status AppendRecord(std::string_view payload);
  [[nodiscard]] Status Flush();

  [[nodiscard]] size_t RecordCount() const noexcept { return record_count_; }

  // Actual on-disk bytes written across all flushed frames (compressed + 9B
  // frame headers).
  [[nodiscard]] uint64_t TotalDiskBytes() const noexcept {
    return flushed_disk_bytes_;
  }

  // Logical pre-compression bytes across all flushed frames (sum of `raw_len`).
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
  TempBlockManager* manager_ = nullptr;
  uint64_t flushed_disk_bytes_ = 0;
  uint64_t logical_uncompressed_bytes_ = 0;
  size_t record_count_ = 0;
  std::vector<uint8_t> write_buf_;
  std::vector<uint8_t> compress_scratch_;
};

}  // namespace rocksql
