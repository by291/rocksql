#pragma once

// =============================================================================
// txn/spill_store.hpp — POSIX Spill-to-Disk Primitives
// =============================================================================
//
// Self-contained, lock-free temporary-file storage primitives backing spillable
// large-transaction memory governance and spillable `PhysicalUpdate` slow paths:
//
//   1. `CleanupStaleSpillFiles`: startup sweep removing orphaned `.spill` files
//      from `<data_dir>/tmp` after an unclean server crash.
//   2. `SortedSpillStore`: appends immutable ascending-key sorted runs into a
//      single transaction-private `.spill` file, maintains a 64 KiB sparse
//      anchor index + min/max fence keys per run, supports zero-seek positional
//      `pread()` point lookups (`FindNewest` / `Contains`) and concurrent
//      `RunCursor` range scans, and supports K-Way `CompactRuns` to a fresh
//      replacement file with atomic fd swap and old-file `unlink()`.
//   3. `SpillMergeCursor`: reusable lock-free K-Way min-heap merge cursor
//      across all overlapping `SortedSpillStore::RunCursor`s and an optional
//      in-memory sorted `MemorySource` over `[start_key, end_key)` with
//      configurable `MergeOrder` (`OLDEST_FIRST` or `NEWEST_FIRST`).
//   4. `UndoSpillLog`: chunked LIFO spill log for savepoint undo records using
//      positional `pwrite()`/`pread()` + `ftruncate()` on `PopChunk()` so
//      partial rollbacks reclaim disk space immediately.
//   5. `SequentialSpillFile`: buffered append-only record stream with
//      multi-pass positional `pread()` `Reader` used by `PhysicalUpdate`'s
//      PK/UNIQUE-shifting slow path.
//
// Concurrency & Lifecycle Invariants:
//   - Zero mutexes: `SortedSpillStore` and `SequentialSpillFile` are owned by a
//     single transaction or operator. All read paths (`FindNewest`, `Contains`,
//     `RunCursor`, `SequentialSpillFile::Reader`) use positional `pread()` with
//     caller-local read-ahead buffers and never mutate the shared kernel fd
//     seek offset, making concurrent readers on immutable runs race-free.
//   - Lazy file creation: no `.spill` file or parent directory is created until
//     the first actual spill write (`AppendSortedRun`, `PushChunk`, or
//     `AppendRecord`).
//   - Move-only RAII ownership: move construction/assignment cleanly transfers
//     `fd_` and `file_path_` and clears the moved-from object so neither
//     double-close nor premature `unlink()` can occur. `Reset()` and
//     destructors immediately close `fd_` and `unlink()` the backing file.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/status.hpp"

namespace rocksql {

// Logical key scan direction shared across spilled runs, `TxnWriteBuffer`,
// `TxnIterator`, `Transaction::ScanRange`, and `IndexScanSpec`.
enum class ScanDirection : uint8_t {
  FORWARD = 0,
  BACKWARD = 1,
};

// RocksDB scan I/O hint propagated through `Transaction::Scan*` and
// `TxnIterator` so cold full-table OLAP scans, `ANALYZE`, `AUTO-ANALYZE`, and
// index backfills bypass the shared LRU Block Cache while engaging adaptive
// sequential readahead, leaving hot OLTP working sets cache-resident.
struct ScanReadOptions {
  bool fill_cache = true;
  bool auto_readahead = false;
  size_t readahead_size = 0;  // 0 = default (or adaptive when auto_readahead)
};

inline constexpr ScanReadOptions kOltpScanReadOptions{
    /*fill_cache=*/true, /*auto_readahead=*/false, /*readahead_size=*/0};

inline constexpr ScanReadOptions kOlapScanReadOptions{
    /*fill_cache=*/false, /*auto_readahead=*/true, /*readahead_size=*/0};

namespace detail {

// Caller-local buffered positional reader state backed by POSIX `pread()`.
// Holding buffer state per reader/lookup avoids sharing or mutating the
// kernel file descriptor's seek offset across concurrent cursors.
struct PreadBuffer {
  int fd = -1;
  uint64_t next_file_offset = 0;
  uint64_t end_offset = 0;
  std::vector<uint8_t> buf;
  size_t buf_pos = 0;
  size_t buf_len = 0;
};

}  // namespace detail

// Removes any stale regular files ending in `.spill` inside `spill_dir`
// (typically `<data_dir>/tmp` after `RocksEngine::Open()` acquires its exclusive
// directory lock). Missing directories are a silent no-op returning 0.
[[nodiscard]] Result<size_t> CleanupStaleSpillFiles(
    const std::string& spill_dir);

// =============================================================================
// SortedSpillStore — Immutable Sorted Runs + Sparse Index + K-Way Merge
// =============================================================================
//
// On-disk record encoding per run:
//   [key_len: uint32 LE][val_len: uint32 LE][key_bytes][val_bytes]
//
// Each run stores in-memory `min_key` / `max_key` fence bounds and one
// `SparseIndexEntry` per ~64 KiB of run bytes so point lookups and range scans
// skip non-overlapping runs with zero disk I/O and seek directly to the target
// 64 KiB block via `pread()`.
class SortedSpillStore {
  struct RunMeta;

 public:
  static constexpr size_t kSparseIndexStrideBytes = 64 * 1024;
  static constexpr size_t kIoBufferBytes = 64 * 1024;
  static constexpr size_t kMaxRunsBeforeCompaction = 16;

  // Buffered `pread()` cursor over a single immutable run restricted to
  // `[start_key, end_key)` (empty `end_key` = unbounded) in either `FORWARD`
  // or `BACKWARD` logical-key order.
  class RunCursor {
   public:
    RunCursor() = default;
    ~RunCursor() = default;

    RunCursor(const RunCursor&) = delete;
    RunCursor& operator=(const RunCursor&) = delete;
    RunCursor(RunCursor&&) noexcept = default;
    RunCursor& operator=(RunCursor&&) noexcept = default;

    [[nodiscard]] bool Valid() const noexcept {
      return valid_ && status_.ok();
    }

    void Next();

    // Returns the current record's key. Precondition: `Valid()` is true.
    [[nodiscard]] std::string_view Key() const noexcept { return cur_key_; }

    // Returns the current record's value. Precondition: `Valid()` is true.
    [[nodiscard]] std::string_view Value() const noexcept { return cur_val_; }

    [[nodiscard]] const Status& status() const noexcept { return status_; }

   private:
    friend class SortedSpillStore;

    // Parsed byte offsets for one record inside `back_block_buf_` during a
    // `ScanDirection::BACKWARD` sparse-block scan.
    struct BackwardRecordSlice {
      size_t key_offset = 0;
      uint32_t key_len = 0;
      size_t val_offset = 0;
      uint32_t val_len = 0;
    };

    void Advance();
    void AdvanceBackward();
    bool LoadBackwardBlock(size_t block_idx);
    void ReleaseBackwardBuffer() noexcept;

    ScanDirection dir_ = ScanDirection::FORWARD;
    detail::PreadBuffer reader_;
    std::string start_key_;
    std::string end_key_;
    std::string cur_key_;
    std::string cur_val_;

    // Backward sparse-block traversal state (unused in `FORWARD` mode).
    const RunMeta* back_run_ = nullptr;
    int back_fd_ = -1;
    size_t back_block_idx_ = 0;
    size_t back_rec_idx_ = 0;
    std::vector<uint8_t> back_block_buf_;
    std::vector<BackwardRecordSlice> back_records_;

    Status status_;
    bool valid_ = false;
  };

  SortedSpillStore() = default;
  SortedSpillStore(std::string spill_dir, std::string file_prefix);
  ~SortedSpillStore() noexcept;

  SortedSpillStore(const SortedSpillStore&) = delete;
  SortedSpillStore& operator=(const SortedSpillStore&) = delete;
  SortedSpillStore(SortedSpillStore&& other) noexcept;
  SortedSpillStore& operator=(SortedSpillStore&& other) noexcept;

  // Resets any existing spill file and configures future lazy opens to use
  // `<spill_dir>/<file_prefix>_<seq>.spill`.
  void Configure(std::string spill_dir, std::string file_prefix) noexcept;

  // Writes a new ascending-key sorted run produced by `next_fn`.
  // Empty runs (0 records produced) are a no-op and never open a temp file.
  [[nodiscard]] Status AppendSortedRun(
      const std::function<bool(std::string_view* key, std::string_view* val)>&
          next_fn);

  // Searches runs newest-to-oldest for `key`. Returns `std::nullopt` if absent.
  [[nodiscard]] Result<std::optional<std::string>> FindNewest(
      std::string_view key) const;

  // Returns true iff any run contains `key`, skipping payload reads/copies.
  [[nodiscard]] Result<bool> Contains(std::string_view key) const;

  [[nodiscard]] bool HasRuns() const noexcept { return !runs_.empty(); }
  [[nodiscard]] size_t RunCount() const noexcept { return runs_.size(); }
  [[nodiscard]] uint64_t TotalDiskBytes() const noexcept {
    return total_disk_bytes_;
  }
  [[nodiscard]] const std::string& file_path() const noexcept {
    return file_path_;
  }

  // K-Way merges all runs oldest-to-newest into a single run inside a fresh
  // temp file, folding duplicate keys via `merge_fn(existing_val, newer_val)`
  // (or keeping `newer_val` if `merge_fn` is null) and dropping entries where
  // `drop_fn(final_val)` returns true. Atomically swaps the backing file
  // descriptor and unlinks the old file on success; leaves existing state
  // intact and unlinks the failed temp file on error.
  [[nodiscard]] Status CompactRuns(
      const std::function<std::string(std::string_view existing_val,
                                      std::string_view newer_val)>& merge_fn,
      const std::function<bool(std::string_view val)>& drop_fn = nullptr);

  // Opens an independent positional-`pread()` cursor over `runs_[run_idx]`
  // restricted to `[start_key, end_key)` (empty `end_key` = unbounded) in
  // either `FORWARD` or `BACKWARD` key order.
  // Precondition: no mutating operation (`AppendSortedRun`, `CompactRuns`,
  // `Reset`, move) occurs on this store while the cursor is active.
  [[nodiscard]] RunCursor NewRunCursor(
      size_t run_idx, std::string_view start_key = {},
      std::string_view end_key = {},
      ScanDirection dir = ScanDirection::FORWARD) const;

  // Closes `fd_`, unlinks `file_path_`, and clears run metadata. Idempotent.
  void Reset() noexcept;

 private:
  struct SparseIndexEntry {
    std::string first_key;
    uint64_t file_offset = 0;
  };

  struct RunMeta {
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
    size_t entry_count = 0;
    std::string min_key;
    std::string max_key;
    std::vector<SparseIndexEntry> index;
  };

  [[nodiscard]] Result<bool> LookupNewest(std::string_view key,
                                          std::string* out_val) const;

  std::string spill_dir_;
  std::string file_prefix_;
  std::string file_path_;
  int fd_ = -1;
  uint64_t total_disk_bytes_ = 0;
  std::vector<RunMeta> runs_;
};

// =============================================================================
// SpillMergeCursor — Lock-Free K-Way Min-Heap Merge Cursor
// =============================================================================

// Generation tie-breaking order when multiple runs (or a run and an in-memory
// source) hold identical keys during a `SpillMergeCursor` scan.
enum class MergeOrder {
  OLDEST_FIRST,  // Ascending generation: run 0, run 1, ..., memory source
  NEWEST_FIRST,  // Descending generation: memory source, run N-1, ..., run 0
};

// Reusable K-Way min-heap cursor merging all overlapping runs of a
// `SortedSpillStore` restricted to `[start_key, end_key)` (empty `end_key` =
// unbounded) with an optional in-memory sorted `MemorySource` (assigned
// generation `store.RunCount()`).
//
// Invariants:
//   - Lock-free: uses independent caller-local `RunCursor` `pread()` buffers.
//   - Zero-copy current view: keeps the winning source positioned at its
//     current entry until `Next()` is called, allowing `Key()`, `Value()`, and
//     caller inspection of `*mem_source` when `IsMemory()` is true without
//     intermediate buffer copies or serialization.
//   - Index-based heap: `heap_` stores source generation indices rather than
//     `std::string_view`s into `RunCursor::cur_key_`, preventing SSO pointer
//     invalidation if `SpillMergeCursor` is moved.
//   - Error latching: if any `RunCursor` fails at construction or during
//     `Next()`, `status()` latches the error and `Valid()` becomes false.
class SpillMergeCursor {
 public:
  // Optional caller-owned sorted cursor over an in-memory tier (such as a
  // `std::map` or `std::set`) merged alongside disk runs as generation
  // `store.RunCount()`. Must outlive the `SpillMergeCursor` when non-null.
  class MemorySource {
   public:
    virtual ~MemorySource() = default;

    [[nodiscard]] virtual bool Valid() const noexcept = 0;
    [[nodiscard]] virtual std::string_view Key() const noexcept = 0;
    [[nodiscard]] virtual std::string_view Value() const noexcept { return {}; }
    virtual void Next() = 0;
  };

  SpillMergeCursor() noexcept = default;
  SpillMergeCursor(const SortedSpillStore& store, MergeOrder order,
                   std::string_view start_key = {},
                   std::string_view end_key = {},
                   MemorySource* mem_source = nullptr,
                   ScanDirection dir = ScanDirection::FORWARD);
  ~SpillMergeCursor() = default;

  SpillMergeCursor(const SpillMergeCursor&) = delete;
  SpillMergeCursor& operator=(const SpillMergeCursor&) = delete;
  SpillMergeCursor(SpillMergeCursor&& other) noexcept;
  SpillMergeCursor& operator=(SpillMergeCursor&& other) noexcept;

  [[nodiscard]] bool Valid() const noexcept {
    return status_.ok() && !heap_.empty();
  }

  void Next();

  // Returns the current record's key. Precondition: `Valid()` is true.
  [[nodiscard]] std::string_view Key() const noexcept;

  // Returns the current record's value (or `mem_source->Value()` when
  // `IsMemory()` is true). Precondition: `Valid()` is true.
  [[nodiscard]] std::string_view Value() const noexcept;

  // Returns true iff the current record originates from `mem_source` rather
  // than an on-disk `RunCursor`. Precondition: `Valid()` is true.
  [[nodiscard]] bool IsMemory() const noexcept {
    return Valid() && heap_.front() == mem_gen_;
  }

  // Returns the current record's source generation (`0..RunCount()-1` for disk
  // runs, `RunCount()` for `mem_source`). Precondition: `Valid()` is true.
  [[nodiscard]] size_t Generation() const noexcept;

  [[nodiscard]] const Status& status() const noexcept { return status_; }

 private:
  struct HeapLess;

  [[nodiscard]] std::string_view SourceKey(size_t gen) const noexcept;
  [[nodiscard]] std::string_view SourceValue(size_t gen) const noexcept;

  MergeOrder order_ = MergeOrder::OLDEST_FIRST;
  ScanDirection dir_ = ScanDirection::FORWARD;
  std::string start_key_;
  std::string end_key_;
  MemorySource* mem_source_ = nullptr;
  size_t mem_gen_ = 0;
  std::vector<SortedSpillStore::RunCursor> cursors_;
  std::vector<size_t> heap_;
  Status status_ = Status::Ok();
};

// =============================================================================
// UndoSpillLog — Chunked LIFO Spill Log for Savepoint Unwinding
// =============================================================================
//
// Stores serialized undo chunks via positional `pwrite()` and pops them in
// strict LIFO order via `pread()` + `ftruncate()`, reclaiming disk space
// immediately during nested `ROLLBACK TO SAVEPOINT`.
class UndoSpillLog {
 public:
  UndoSpillLog() = default;
  UndoSpillLog(std::string spill_dir, std::string file_prefix);
  ~UndoSpillLog() noexcept;

  UndoSpillLog(const UndoSpillLog&) = delete;
  UndoSpillLog& operator=(const UndoSpillLog&) = delete;
  UndoSpillLog(UndoSpillLog&& other) noexcept;
  UndoSpillLog& operator=(UndoSpillLog&& other) noexcept;

  void Configure(std::string spill_dir, std::string file_prefix) noexcept;

  // Appends a serialized chunk to the spill file via positional `pwrite()`.
  [[nodiscard]] Status PushChunk(std::string_view serialized_chunk,
                                 size_t record_count);

  // Pops the most recently pushed chunk via `pread()`, truncates the file tail
  // via `ftruncate()`, and outputs the chunk payload and record count.
  [[nodiscard]] Status PopChunk(std::string* out_chunk,
                                size_t* out_record_count);

  [[nodiscard]] bool Empty() const noexcept { return chunks_.empty(); }
  [[nodiscard]] size_t ChunkCount() const noexcept { return chunks_.size(); }
  [[nodiscard]] size_t TotalRecordCount() const noexcept {
    return total_record_count_;
  }
  [[nodiscard]] uint64_t TotalDiskBytes() const noexcept {
    return total_disk_bytes_;
  }
  [[nodiscard]] const std::string& file_path() const noexcept {
    return file_path_;
  }

  void Reset() noexcept;

 private:
  struct ChunkMeta {
    uint64_t offset = 0;
    uint64_t byte_len = 0;
    size_t record_count = 0;
  };

  std::string spill_dir_;
  std::string file_prefix_;
  std::string file_path_;
  int fd_ = -1;
  uint64_t total_disk_bytes_ = 0;
  size_t total_record_count_ = 0;
  std::vector<ChunkMeta> chunks_;
};

// =============================================================================
// SequentialSpillFile — Framed LZ4-Compressed Append-Only Stream + Reader
// =============================================================================
//
// On-disk framed block encoding (one frame per `Flush()` or oversized record):
//   [frame_flags: uint8 (0 = raw, 1 = lz4)]
//   [raw_len:     uint32 LE]
//   [stored_len:  uint32 LE]
//   [payload:     stored_len bytes]
//
// Inside each uncompressed frame buffer (`raw_len` bytes), records are packed
// sequentially as:
//   [payload_len: uint32 LE][payload_bytes]
//
// Invariants:
//   - Automatic raw fallback: whenever compression is disabled or LZ4 output is
//     not strictly smaller than `raw_len`, the block is written verbatim with
//     `frame_flags = kFrameFlagRaw` (`stored_len == raw_len`), bounding worst-
//     case overhead on incompressible data to 9 bytes per 64 KiB frame.
//   - Exact range-reader boundaries: `Flush()` always completes the current
//     frame on disk, so `CurrentWriteOffset()` returns exact frame-aligned file
//     offsets for multi-run `NewRangeReader(start_offset, end_offset)` cursors
//     (used by external K-way merge `Sort`).
// =============================================================================
class SequentialSpillFile {
 public:
  static constexpr size_t kIoBufferBytes = 64 * 1024;
  static constexpr size_t kFrameHeaderBytes = 9;
  static constexpr uint8_t kFrameFlagRaw = 0x00;
  static constexpr uint8_t kFrameFlagLz4 = 0x01;
  static constexpr size_t kMaxFrameRawBytes = 256ULL * 1024ULL * 1024ULL;

  // Forward-only buffered `pread()` reader iterating over all flushed framed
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
    friend class SequentialSpillFile;

    void Advance();
    [[nodiscard]] bool LoadNextFrame();

    detail::PreadBuffer reader_;
    std::vector<uint8_t> compressed_buf_;
    std::vector<uint8_t> frame_buf_;
    size_t frame_pos_ = 0;
    size_t frame_len_ = 0;
    std::string cur_payload_;
    Status status_;
    bool valid_ = false;
  };

  SequentialSpillFile() = default;
  SequentialSpillFile(std::string spill_dir, std::string file_prefix,
                      bool enable_compression = true);
  ~SequentialSpillFile() noexcept;

  SequentialSpillFile(const SequentialSpillFile&) = delete;
  SequentialSpillFile& operator=(const SequentialSpillFile&) = delete;
  SequentialSpillFile(SequentialSpillFile&& other) noexcept;
  SequentialSpillFile& operator=(SequentialSpillFile&& other) noexcept;

  void Configure(std::string spill_dir, std::string file_prefix,
                 bool enable_compression = true) noexcept;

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

  [[nodiscard]] bool compression_enabled() const noexcept {
    return enable_compression_;
  }

  // Returns the exact frame-aligned on-disk byte offset of all flushed frames.
  // Callers delimiting multi-run ranges for `NewRangeReader()` (such as
  // external `Sort`) must call `Flush()` before capturing `end_offset`.
  [[nodiscard]] uint64_t CurrentWriteOffset() const noexcept {
    return flushed_disk_bytes_;
  }

  [[nodiscard]] const std::string& file_path() const noexcept {
    return file_path_;
  }

  // Flushes any buffered tail bytes into a final frame and returns a
  // positional-`pread()` reader starting at offset 0. Multiple readers may
  // coexist safely.
  [[nodiscard]] Reader NewReader();

  // Flushes any buffered tail bytes and returns a positional-`pread()` reader
  // bounded strictly to the frame-aligned range `[start_offset, end_offset)`.
  // Returns a clean exhausted reader (`!Valid()`, `status().ok()`) when
  // `start_offset == end_offset`, or an error-latched reader when invalid.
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
  bool enable_compression_ = true;
  uint64_t flushed_disk_bytes_ = 0;
  uint64_t logical_uncompressed_bytes_ = 0;
  size_t record_count_ = 0;
  std::vector<uint8_t> write_buf_;
  std::vector<uint8_t> compress_scratch_;
};

}  // namespace rocksql
