#pragma once

// =============================================================================
// runtime/sorted_spill_file.hpp — Quota-Tracked Sorted Runs & Undo Spill Log
// =============================================================================
//
// Self-contained, lock-free temporary-file storage primitives integrated with
// `SpillEngine` disk quotas (`53100 DISK_FULL`) and write throttling:
//
//   1. `SortedSpillFile`: appends immutable ascending-key sorted runs into a
//      single `.spill` file, maintains a 64 KiB sparse anchor index + min/max
//      fence keys per run, supports zero-seek positional `pread()` point
//      lookups (`FindNewest` / `Contains`) and concurrent `RunCursor` range
//      scans (`FORWARD` / `BACKWARD`), and supports K-Way `CompactRuns` to a
//      fresh replacement file with atomic fd swap and old-file `unlink()`.
//   2. `SpillMergeCursor`: reusable lock-free K-Way min-heap merge cursor
//      across all overlapping `SortedSpillFile::RunCursor`s and an optional
//      in-memory sorted `MemorySource` over `[start_key, end_key)` with
//      configurable `MergeOrder` (`OLDEST_FIRST` or `NEWEST_FIRST`).
//   3. `UndoSpillLog`: chunked LIFO spill log for savepoint undo records using
//      positional `pwrite()`/`pread()` + `ftruncate()` on `PopChunk()` so
//      partial rollbacks reclaim disk space and quota immediately.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/scan_direction.hpp"
#include "common/base/status.hpp"
#include "runtime/spill_engine.hpp"

namespace rocksql {

// =============================================================================
// SortedSpillFile — Immutable Sorted Runs + Sparse Index + K-Way Merge
// =============================================================================
//
// On-disk record encoding per run:
//   [key_len: uint32 LE][val_len: uint32 LE][key_bytes][val_bytes]
//
// Each run stores in-memory `min_key` / `max_key` fence bounds and one
// `SparseIndexEntry` per ~64 KiB of run bytes so point lookups and range scans
// skip non-overlapping runs with zero disk I/O and seek directly to the target
// 64 KiB block via `pread()`.
class SortedSpillFile {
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

    [[nodiscard]] bool Valid() const noexcept { return valid_ && status_.ok(); }

    void Next();

    // Forward-only monotonic seek to the first key `>= target_key` within
    // `[start_key_, end_key_)`. No-op if `!Valid()` or `target_key <= cur_key_`.
    // Uses the 64 KiB sparse block index to skip skipped blocks in O(log B).
    void Seek(std::string_view target_key);

    // Returns the current record's key. Precondition: `Valid()` is true.
    [[nodiscard]] std::string_view Key() const noexcept { return cur_key_; }

    // Returns the current record's value. Precondition: `Valid()` is true.
    [[nodiscard]] std::string_view Value() const noexcept { return cur_val_; }

    [[nodiscard]] const Status& status() const noexcept { return status_; }

   private:
    friend class SortedSpillFile;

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
    io_detail::PreadBuffer reader_;
    std::string start_key_;
    std::string end_key_;
    std::string cur_key_;
    std::string cur_val_;

    // Forward sparse-index seek metadata (unused in `BACKWARD` mode).
    const RunMeta* fwd_run_ = nullptr;
    int fwd_fd_ = -1;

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

  SortedSpillFile() = default;
  SortedSpillFile(std::string spill_dir, std::string file_prefix,
                  SpillEngine* engine = nullptr,
                  OperatorMemoryPool* mem_pool = nullptr);
  ~SortedSpillFile() noexcept;

  SortedSpillFile(const SortedSpillFile&) = delete;
  SortedSpillFile& operator=(const SortedSpillFile&) = delete;
  SortedSpillFile(SortedSpillFile&& other) noexcept;
  SortedSpillFile& operator=(SortedSpillFile&& other) noexcept;

  // Resets any existing spill file and configures future lazy opens to use
  // `<spill_dir>/<file_prefix>_<seq>.spill`, optionally governed by `engine`
  // and reporting first spill onto `mem_pool->QueryPool()`.
  void Configure(std::string spill_dir, std::string file_prefix,
                 SpillEngine* engine = nullptr,
                 OperatorMemoryPool* mem_pool = nullptr) noexcept;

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
  // descriptor and unlinks the old file (releasing its `SpillEngine` disk
  // reservation) on success; leaves existing state intact on error.
  [[nodiscard]] Status CompactRuns(
      const std::function<std::string(std::string_view existing_val,
                                      std::string_view newer_val)>& merge_fn,
      const std::function<bool(std::string_view val)>& drop_fn = nullptr);

  // Opens an independent positional-`pread()` cursor over `runs_[run_idx]`
  // restricted to `[start_key, end_key)` (empty `end_key` = unbounded) in
  // either `FORWARD` or `BACKWARD` key order.
  // Precondition: no mutating operation (`AppendSortedRun`, `CompactRuns`,
  // `Reset`, move) occurs on this file while the cursor is active.
  [[nodiscard]] RunCursor NewRunCursor(
      size_t run_idx, std::string_view start_key = {},
      std::string_view end_key = {},
      ScanDirection dir = ScanDirection::FORWARD) const;

  // Closes `fd_`, unlinks `file_path_`, releases disk quota on `engine_`, and
  // clears run metadata. Idempotent.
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
  SpillEngine* engine_ = nullptr;
  OperatorMemoryPool* mem_pool_ = nullptr;
  uint64_t total_disk_bytes_ = 0;
  std::vector<RunMeta> runs_;
};

// =============================================================================
// SpillMergeCursor & UndoSpillLog
// =============================================================================

// Generation tie-breaking order when multiple runs (or a run and an in-memory
// source) hold identical keys during a `SpillMergeCursor` scan.
enum class MergeOrder {
  OLDEST_FIRST,  // Ascending generation: run 0, run 1, ..., memory source
  NEWEST_FIRST,  // Descending generation: memory source, run N-1, ..., run 0
};

// Reusable K-Way min-heap cursor merging all overlapping runs of a
// `SortedSpillFile` restricted to `[start_key, end_key)` (empty `end_key` =
// unbounded) with an optional in-memory sorted `MemorySource` (assigned
// generation `file.RunCount()`).
class SpillMergeCursor {
 public:
  class MemorySource {
   public:
    virtual ~MemorySource() = default;

    [[nodiscard]] virtual bool Valid() const noexcept = 0;
    [[nodiscard]] virtual std::string_view Key() const noexcept = 0;
    [[nodiscard]] virtual std::string_view Value() const noexcept { return {}; }
    virtual void Next() = 0;

    // Forward-only monotonic seek to the first key `>= target_key`. Subclasses
    // backed by an ordered container (`CommittedMemSource`) override this with
    // O(log K) `lower_bound`; default linearly advances while `Key() < target`.
    virtual void Seek(std::string_view target_key) {
      while (Valid() && Key() < target_key) {
        Next();
      }
    }
  };

  SpillMergeCursor() noexcept = default;
  SpillMergeCursor(const SortedSpillFile& file, MergeOrder order,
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

  // Forward-only monotonic seek to the first entry with `Key() >= target_key`.
  // Precondition: `dir_ == ScanDirection::FORWARD`.
  void Seek(std::string_view target_key);

  [[nodiscard]] std::string_view Key() const noexcept;
  [[nodiscard]] std::string_view Value() const noexcept;

  [[nodiscard]] bool IsMemory() const noexcept {
    return Valid() && heap_.front() == mem_gen_;
  }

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
  std::vector<SortedSpillFile::RunCursor> cursors_;
  std::vector<size_t> heap_;
  Status status_ = Status::Ok();
};

// =============================================================================
// UndoSpillLog — Chunked LIFO Spill Log for Savepoint Unwinding
// =============================================================================
//
// Stores serialized undo chunks via positional `pwrite()` and pops them in
// strict LIFO order via `pread()` + `ftruncate()`, reclaiming disk space and
// `SpillEngine` disk quota immediately during nested `ROLLBACK TO SAVEPOINT`.
class UndoSpillLog {
 public:
  UndoSpillLog() = default;
  UndoSpillLog(std::string spill_dir, std::string file_prefix,
               SpillEngine* engine = nullptr);
  ~UndoSpillLog() noexcept;

  UndoSpillLog(const UndoSpillLog&) = delete;
  UndoSpillLog& operator=(const UndoSpillLog&) = delete;
  UndoSpillLog(UndoSpillLog&& other) noexcept;
  UndoSpillLog& operator=(UndoSpillLog&& other) noexcept;

  void Configure(std::string spill_dir, std::string file_prefix,
                 SpillEngine* engine = nullptr) noexcept;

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
  SpillEngine* engine_ = nullptr;
  uint64_t total_disk_bytes_ = 0;
  size_t total_record_count_ = 0;
  std::vector<ChunkMeta> chunks_;
};

}  // namespace rocksql
