// =============================================================================
// txn/spill_store.cpp — POSIX Spill-to-Disk Primitives
// =============================================================================

#include "txn/spill_store.hpp"

#include <fcntl.h>
#include <fmt/format.h>
#include <lz4.h>
#include <spdlog/spdlog.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <system_error>
#include <utility>

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Process-wide monotonic sequence guaranteeing unique `<prefix>_<seq>.spill`
// filenames across concurrent transactions and compaction cycles without locks.
std::atomic<uint64_t> g_spill_file_seq{1};

void EncodeU32Le(uint32_t value, uint8_t* dst) noexcept {
  dst[0] = static_cast<uint8_t>(value & 0xFFU);
  dst[1] = static_cast<uint8_t>((value >> 8) & 0xFFU);
  dst[2] = static_cast<uint8_t>((value >> 16) & 0xFFU);
  dst[3] = static_cast<uint8_t>((value >> 24) & 0xFFU);
}

uint32_t DecodeU32Le(const uint8_t* src) noexcept {
  return static_cast<uint32_t>(src[0]) |
         (static_cast<uint32_t>(src[1]) << 8) |
         (static_cast<uint32_t>(src[2]) << 16) |
         (static_cast<uint32_t>(src[3]) << 24);
}

// Closes `fd` (never retrying close() on EINTR per POSIX fd lifecycle rules)
// and immediately unlinks `file_path` so OS page cache / disk space is freed.
void CloseAndUnlink(int* fd, std::string* file_path) noexcept {
  if (*fd >= 0) {
    ::close(*fd);
    *fd = -1;
  }
  if (!file_path->empty()) {
    ::unlink(file_path->c_str());
    file_path->clear();
  }
}

Status OpenUniqueSpillFile(const std::string& spill_dir,
                           std::string_view prefix, int* out_fd,
                           std::string* out_path) {
  if (spill_dir.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "spill directory is empty; cannot create spill file");
  }

  std::error_code ec;
  fs::create_directories(spill_dir, ec);
  if (ec) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to create spill directory '{}': {}",
                          spill_dir, ec.message());
  }

  const uint64_t seq = g_spill_file_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string_view effective_prefix = prefix.empty() ? "spill" : prefix;
  const fs::path path =
      fs::path(spill_dir) / fmt::format("{}_{}.spill", effective_prefix, seq);

  int fd = -1;
  do {
    fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  } while (fd < 0 && errno == EINTR);

  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to open spill file '{}': {}", path.string(),
                          std::strerror(errno));
  }

  *out_fd = fd;
  *out_path = path.string();
  return Status::Ok();
}

Status WriteAll(int fd, const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t remaining = len;

  while (remaining > 0) {
    const ssize_t written = ::write(fd, ptr, remaining);
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "spill write failed: {}", std::strerror(errno));
    }
    if (written == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "spill write returned 0 bytes");
    }
    ptr += written;
    remaining -= static_cast<size_t>(written);
  }
  return Status::Ok();
}

Status PwriteAll(int fd, const void* data, size_t len, uint64_t offset) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t remaining = len;
  uint64_t cur_offset = offset;

  while (remaining > 0) {
    const ssize_t written =
        ::pwrite(fd, ptr, remaining, static_cast<off_t>(cur_offset));
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "spill pwrite failed: {}", std::strerror(errno));
    }
    if (written == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "spill pwrite returned 0 bytes");
    }
    ptr += written;
    remaining -= static_cast<size_t>(written);
    cur_offset += static_cast<uint64_t>(written);
  }
  return Status::Ok();
}

Status PreadAll(int fd, void* data, size_t len, uint64_t offset) {
  auto* ptr = static_cast<uint8_t*>(data);
  size_t remaining = len;
  uint64_t cur_offset = offset;

  while (remaining > 0) {
    const ssize_t nread =
        ::pread(fd, ptr, remaining, static_cast<off_t>(cur_offset));
    if (nread < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "spill pread failed: {}", std::strerror(errno));
    }
    if (nread == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "unexpected EOF during spill pread");
    }
    ptr += nread;
    remaining -= static_cast<size_t>(nread);
    cur_offset += static_cast<uint64_t>(nread);
  }
  return Status::Ok();
}

Status FtruncateAll(int fd, uint64_t length) {
  int rc = 0;
  do {
    rc = ::ftruncate(fd, static_cast<off_t>(length));
  } while (rc < 0 && errno == EINTR);

  if (rc < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "spill ftruncate failed: {}", std::strerror(errno));
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Buffered Positional Reader Helpers (`detail::PreadBuffer`)
// -----------------------------------------------------------------------------

void PreadBufInit(detail::PreadBuffer* pb, int fd, uint64_t start_offset,
                  uint64_t end_offset) noexcept {
  pb->fd = fd;
  pb->next_file_offset = start_offset;
  pb->end_offset = end_offset;
  pb->buf_pos = 0;
  pb->buf_len = 0;
}

uint64_t PreadBufRemaining(const detail::PreadBuffer& pb) noexcept {
  return (pb.end_offset - pb.next_file_offset) + (pb.buf_len - pb.buf_pos);
}

bool PreadBufAtEof(const detail::PreadBuffer& pb) noexcept {
  return PreadBufRemaining(pb) == 0;
}

Status PreadBufReadExact(detail::PreadBuffer* pb, void* dst, size_t n,
                         size_t io_buf_bytes) {
  if (n == 0) {
    return Status::Ok();
  }
  if (n > PreadBufRemaining(*pb)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "truncated spill record: read past run/file boundary");
  }

  auto* out = static_cast<uint8_t*>(dst);
  size_t remaining = n;

  // Drain any bytes already staged in the caller-local read-ahead buffer.
  const size_t buffered = pb->buf_len - pb->buf_pos;
  if (buffered > 0) {
    const size_t take = std::min(remaining, buffered);
    std::memcpy(out, pb->buf.data() + pb->buf_pos, take);
    pb->buf_pos += take;
    out += take;
    remaining -= take;
  }

  if (remaining == 0) {
    return Status::Ok();
  }

  // Bypass the 64 KiB read-ahead buffer for oversized keys/values so large
  // payloads transfer directly into `dst` in one `PreadAll` without extra
  // copies or buffer-size truncation.
  if (remaining >= io_buf_bytes) {
    const Status st =
        PreadAll(pb->fd, out, remaining, pb->next_file_offset);
    if (!st.ok()) {
      return st;
    }
    pb->next_file_offset += remaining;
    return Status::Ok();
  }

  // Refill the caller-local read-ahead buffer up to `io_buf_bytes` bounded by
  // `pb->end_offset`.
  if (pb->buf.size() < io_buf_bytes) {
    pb->buf.resize(io_buf_bytes);
  }
  const size_t to_fetch = static_cast<size_t>(
      std::min<uint64_t>(io_buf_bytes, pb->end_offset - pb->next_file_offset));
  const Status st =
      PreadAll(pb->fd, pb->buf.data(), to_fetch, pb->next_file_offset);
  if (!st.ok()) {
    return st;
  }

  pb->next_file_offset += to_fetch;
  pb->buf_pos = remaining;
  pb->buf_len = to_fetch;
  std::memcpy(out, pb->buf.data(), remaining);
  return Status::Ok();
}

Status PreadBufSkip(detail::PreadBuffer* pb, size_t n) {
  if (n == 0) {
    return Status::Ok();
  }
  if (n > PreadBufRemaining(*pb)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "truncated spill record: skip past run/file boundary");
  }

  const size_t buffered = pb->buf_len - pb->buf_pos;
  if (n <= buffered) {
    pb->buf_pos += n;
    return Status::Ok();
  }

  // Exhaust the local buffer and advance the file offset directly so skipping
  // oversized values during point lookups or range seeks incurs zero disk I/O.
  const size_t rem = n - buffered;
  pb->buf_pos = 0;
  pb->buf_len = 0;
  pb->next_file_offset += rem;
  return Status::Ok();
}

}  // namespace

// =============================================================================
// CleanupStaleSpillFiles
// =============================================================================

Result<size_t> CleanupStaleSpillFiles(const std::string& spill_dir) {
  if (spill_dir.empty()) {
    return size_t{0};
  }

  std::error_code ec;
  const bool exists = fs::exists(spill_dir, ec);
  if (ec) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to inspect spill directory '{}': {}",
                          spill_dir, ec.message());
  }
  if (!exists) {
    return size_t{0};
  }

  const bool is_dir = fs::is_directory(spill_dir, ec);
  if (ec) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to stat spill directory '{}': {}", spill_dir,
                          ec.message());
  }
  if (!is_dir) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "spill path '{}' exists but is not a directory",
                          spill_dir);
  }

  size_t removed_count = 0;
  fs::directory_iterator it(spill_dir, ec);
  if (ec) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to iterate spill directory '{}': {}",
                          spill_dir, ec.message());
  }

  const fs::directory_iterator end;
  while (it != end) {
    std::error_code entry_ec;
    const bool is_reg = it->is_regular_file(entry_ec);
    if (entry_ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "failed to stat spill candidate '{}': {}",
                            it->path().string(), entry_ec.message());
    }

    if (is_reg && it->path().filename().string().ends_with(".spill")) {
      std::error_code rm_ec;
      if (fs::remove(it->path(), rm_ec)) {
        ++removed_count;
      } else if (rm_ec) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "failed to remove stale spill file '{}': {}",
                              it->path().string(), rm_ec.message());
      }
    }

    it.increment(ec);
    if (ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "failed while advancing spill directory '{}': {}",
                            spill_dir, ec.message());
    }
  }

  if (removed_count > 0) {
    spdlog::info("spill_cleanup_complete dir=\"{}\" removed_files={}",
                 spill_dir, removed_count);
  }

  return removed_count;
}

// =============================================================================
// SortedSpillStore
// =============================================================================

SortedSpillStore::SortedSpillStore(std::string spill_dir,
                                   std::string file_prefix)
    : spill_dir_(std::move(spill_dir)),
      file_prefix_(std::move(file_prefix)) {}

SortedSpillStore::~SortedSpillStore() noexcept { Reset(); }

SortedSpillStore::SortedSpillStore(SortedSpillStore&& other) noexcept
    : spill_dir_(std::move(other.spill_dir_)),
      file_prefix_(std::move(other.file_prefix_)),
      file_path_(std::move(other.file_path_)),
      fd_(std::exchange(other.fd_, -1)),
      total_disk_bytes_(std::exchange(other.total_disk_bytes_, 0)),
      runs_(std::move(other.runs_)) {}

SortedSpillStore& SortedSpillStore::operator=(
    SortedSpillStore&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  Reset();
  spill_dir_ = std::move(other.spill_dir_);
  file_prefix_ = std::move(other.file_prefix_);
  file_path_ = std::move(other.file_path_);
  fd_ = std::exchange(other.fd_, -1);
  total_disk_bytes_ = std::exchange(other.total_disk_bytes_, 0);
  runs_ = std::move(other.runs_);
  return *this;
}

void SortedSpillStore::Configure(std::string spill_dir,
                                 std::string file_prefix) noexcept {
  Reset();
  spill_dir_ = std::move(spill_dir);
  file_prefix_ = std::move(file_prefix);
}

Status SortedSpillStore::AppendSortedRun(
    const std::function<bool(std::string_view* key, std::string_view* val)>&
        next_fn) {
  std::string_view key;
  std::string_view val;
  if (!next_fn(&key, &val)) {
    // Skip empty runs completely so zero-spill paths never touch the filesystem.
    return Status::Ok();
  }

  const bool opened_here = (fd_ < 0);
  if (opened_here) {
    const Status open_st =
        OpenUniqueSpillFile(spill_dir_, file_prefix_, &fd_, &file_path_);
    if (!open_st.ok()) {
      return open_st;
    }
  }

  RunMeta run;
  run.start_offset = total_disk_bytes_;
  uint64_t cur_offset = run.start_offset;
  // Initialize stride counter at the threshold so the very first record in
  // the run always establishes sparse anchor 0 at `run.start_offset`.
  uint64_t bytes_since_anchor = kSparseIndexStrideBytes;
  std::string prev_key;

  std::vector<uint8_t> write_buf;
  write_buf.reserve(kIoBufferBytes);

  auto rollback_partial_run = [&]() noexcept {
    if (opened_here) {
      Reset();
    } else {
      (void)FtruncateAll(fd_, run.start_offset);
      (void)::lseek(fd_, static_cast<off_t>(run.start_offset), SEEK_SET);
    }
  };

  auto flush_write_buf = [&]() -> Status {
    if (write_buf.empty()) {
      return Status::Ok();
    }
    const Status st = WriteAll(fd_, write_buf.data(), write_buf.size());
    write_buf.clear();
    return st;
  };

  do {
    if (key.size() > std::numeric_limits<uint32_t>::max() ||
        val.size() > std::numeric_limits<uint32_t>::max()) {
      rollback_partial_run();
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SortedSpillStore record exceeds uint32 length limit");
    }

    if (run.entry_count > 0 && key < prev_key) {
      rollback_partial_run();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "SortedSpillStore::AppendSortedRun received out-of-order key");
    }

    if (run.entry_count == 0) {
      run.min_key.assign(key);
    }
    prev_key.assign(key);

    if (bytes_since_anchor >= kSparseIndexStrideBytes) {
      run.index.push_back(SparseIndexEntry{std::string(key), cur_offset});
      bytes_since_anchor = 0;
    }

    uint8_t header[8];
    EncodeU32Le(static_cast<uint32_t>(key.size()), header);
    EncodeU32Le(static_cast<uint32_t>(val.size()), header + 4);

    const size_t rec_size = 8 + key.size() + val.size();
    if (rec_size > kIoBufferBytes) {
      // Flush small buffered records first, then stream oversized records
      // directly so we avoid copying large payloads into `write_buf`.
      if (const Status st = flush_write_buf(); !st.ok()) {
        rollback_partial_run();
        return st;
      }
      if (const Status st = WriteAll(fd_, header, sizeof(header)); !st.ok()) {
        rollback_partial_run();
        return st;
      }
      if (!key.empty()) {
        if (const Status st = WriteAll(fd_, key.data(), key.size()); !st.ok()) {
          rollback_partial_run();
          return st;
        }
      }
      if (!val.empty()) {
        if (const Status st = WriteAll(fd_, val.data(), val.size()); !st.ok()) {
          rollback_partial_run();
          return st;
        }
      }
    } else {
      if (write_buf.size() + rec_size > kIoBufferBytes) {
        if (const Status st = flush_write_buf(); !st.ok()) {
          rollback_partial_run();
          return st;
        }
      }
      write_buf.insert(write_buf.end(), header, header + sizeof(header));
      if (!key.empty()) {
        const auto* kbytes = reinterpret_cast<const uint8_t*>(key.data());
        write_buf.insert(write_buf.end(), kbytes, kbytes + key.size());
      }
      if (!val.empty()) {
        const auto* vbytes = reinterpret_cast<const uint8_t*>(val.data());
        write_buf.insert(write_buf.end(), vbytes, vbytes + val.size());
      }
    }

    bytes_since_anchor += rec_size;
    cur_offset += rec_size;
    ++run.entry_count;
  } while (next_fn(&key, &val));

  if (const Status st = flush_write_buf(); !st.ok()) {
    rollback_partial_run();
    return st;
  }

  run.max_key = std::move(prev_key);
  run.end_offset = cur_offset;
  total_disk_bytes_ = cur_offset;
  runs_.push_back(std::move(run));
  return Status::Ok();
}

Result<bool> SortedSpillStore::LookupNewest(std::string_view key,
                                            std::string* out_val) const {
  if (runs_.empty()) {
    return false;
  }

  detail::PreadBuffer pb;
  std::string rec_key;

  // Scan runs from newest to oldest so the first exact match is guaranteed to
  // be the latest version.
  for (size_t i = runs_.size(); i > 0; --i) {
    const RunMeta& run = runs_[i - 1];
    if (key < run.min_key || key > run.max_key) {
      continue;
    }

    // Binary search `run.index` for the last anchor with `first_key <= key`.
    // Because `run.index[0].first_key == run.min_key <= key`, `it` is
    // strictly past `run.index.begin()`.
    const auto it = std::upper_bound(
        run.index.begin(), run.index.end(), key,
        [](std::string_view target, const SparseIndexEntry& anchor) {
          return target < anchor.first_key;
        });
    const size_t anchor_idx =
        static_cast<size_t>(std::distance(run.index.begin(), it)) - 1;
    const uint64_t block_start = run.index[anchor_idx].file_offset;
    const uint64_t block_end = (anchor_idx + 1 < run.index.size())
                                   ? run.index[anchor_idx + 1].file_offset
                                   : run.end_offset;

    PreadBufInit(&pb, fd_, block_start, block_end);
    while (!PreadBufAtEof(pb)) {
      uint8_t header[8];
      if (const Status st = PreadBufReadExact(&pb, header, sizeof(header),
                                              kIoBufferBytes);
          !st.ok()) {
        return st;
      }

      const uint32_t key_len = DecodeU32Le(header);
      const uint32_t val_len = DecodeU32Le(header + 4);

      rec_key.resize(key_len);
      if (const Status st = PreadBufReadExact(&pb, rec_key.data(), key_len,
                                              kIoBufferBytes);
          !st.ok()) {
        return st;
      }

      if (rec_key < key) {
        if (const Status st = PreadBufSkip(&pb, val_len); !st.ok()) {
          return st;
        }
        continue;
      }

      if (rec_key == key) {
        if (out_val != nullptr) {
          out_val->resize(val_len);
          if (const Status st = PreadBufReadExact(&pb, out_val->data(), val_len,
                                                  kIoBufferBytes);
              !st.ok()) {
            return st;
          }
        }
        return true;
      }

      // Run records are ascending, so once `rec_key > key` this run cannot
      // contain `key`.
      break;
    }
  }

  return false;
}

Result<std::optional<std::string>> SortedSpillStore::FindNewest(
    std::string_view key) const {
  std::string value;
  const Result<bool> found = LookupNewest(key, &value);
  if (!found.ok()) {
    return found.status();
  }
  if (!found.value()) {
    return std::optional<std::string>{std::nullopt};
  }
  return std::optional<std::string>{std::move(value)};
}

Result<bool> SortedSpillStore::Contains(std::string_view key) const {
  return LookupNewest(key, nullptr);
}

Status SortedSpillStore::CompactRuns(
    const std::function<std::string(std::string_view existing_val,
                                    std::string_view newer_val)>& merge_fn,
    const std::function<bool(std::string_view val)>& drop_fn) {
  if (runs_.empty() || (runs_.size() == 1 && !drop_fn)) {
    return Status::Ok();
  }

  SpillMergeCursor cursor(*this, MergeOrder::OLDEST_FIRST);
  if (!cursor.status().ok()) {
    return cursor.status();
  }

  SortedSpillStore compacted(spill_dir_, file_prefix_);
  std::string merged_key;
  std::string merged_val;

  const Status append_st = compacted.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        while (cursor.Valid()) {
          // Copy the oldest key+value BEFORE calling `cursor.Next()` because
          // `RunCursor::Next()` overwrites `cur_key_` / `cur_val_` in place.
          merged_key.assign(cursor.Key());
          merged_val.assign(cursor.Value());
          cursor.Next();

          // Fold duplicate keys across newer runs in strictly oldest-to-newest
          // order so `merge_fn` sees exact MVCC intent/state progression.
          while (cursor.Valid() && cursor.Key() == merged_key) {
            if (merge_fn) {
              merged_val = merge_fn(merged_val, cursor.Value());
            } else {
              merged_val.assign(cursor.Value());
            }
            cursor.Next();
          }

          if (!cursor.status().ok()) {
            return false;
          }

          if (drop_fn && drop_fn(merged_val)) {
            continue;
          }

          *out_key = merged_key;
          *out_val = merged_val;
          return true;
        }
        return false;
      });

  if (!cursor.status().ok()) {
    compacted.Reset();
    return cursor.status();
  }
  if (!append_st.ok()) {
    compacted.Reset();
    return append_st;
  }

  // Atomically replace `*this` with `compacted`; move assignment closes and
  // unlinks the old temp file cleanly after the new file is complete.
  *this = std::move(compacted);
  return Status::Ok();
}

SortedSpillStore::RunCursor SortedSpillStore::NewRunCursor(
    size_t run_idx, std::string_view start_key, std::string_view end_key,
    ScanDirection dir) const {
  RunCursor cur;
  cur.dir_ = dir;
  if (run_idx >= runs_.size()) {
    cur.status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SortedSpillStore::NewRunCursor run_idx={} out of range (runs={})",
        run_idx, runs_.size());
    return cur;
  }

  const RunMeta& run = runs_[run_idx];
  if (!end_key.empty() && start_key >= end_key) {
    return cur;
  }
  if (start_key > run.max_key) {
    return cur;
  }
  if (!end_key.empty() && end_key <= run.min_key) {
    return cur;
  }

  cur.start_key_ = std::string(start_key);
  cur.end_key_ = std::string(end_key);

  if (dir == ScanDirection::BACKWARD) {
    if (run.index.empty()) {
      return cur;
    }

    // Locate the last sparse anchor block whose `first_key` can still hold a
    // key `< end_key` (or the final block when `end_key` is unbounded).
    size_t block_idx = run.index.size() - 1;
    if (!cur.end_key_.empty()) {
      const auto it = std::lower_bound(
          run.index.begin(), run.index.end(), std::string_view(cur.end_key_),
          [](const SparseIndexEntry& anchor, std::string_view target) {
            return anchor.first_key < target;
          });
      if (it == run.index.begin()) {
        return cur;
      }
      block_idx = static_cast<size_t>(std::distance(run.index.begin(), it)) - 1;
    }

    cur.back_run_ = &run;
    cur.back_fd_ = fd_;
    cur.back_block_idx_ = block_idx;

    // Load blocks backward until we find a block containing at least one key
    // inside `[start_key_, end_key_)` or pass `start_key_`.
    while (true) {
      if (!cur.LoadBackwardBlock(cur.back_block_idx_)) {
        cur.ReleaseBackwardBuffer();
        return cur;
      }
      if (!cur.back_records_.empty()) {
        cur.back_rec_idx_ = cur.back_records_.size() - 1;
        const auto& rec = cur.back_records_[cur.back_rec_idx_];
        cur.cur_key_.assign(
            reinterpret_cast<const char*>(cur.back_block_buf_.data() +
                                          rec.key_offset),
            rec.key_len);
        cur.cur_val_.assign(
            reinterpret_cast<const char*>(cur.back_block_buf_.data() +
                                          rec.val_offset),
            rec.val_len);
        cur.valid_ = true;
        return cur;
      }

      // If this block's first key is already `< start_key_`, no earlier block
      // can possibly contain a key `>= start_key_`.
      if (cur.back_block_idx_ == 0 ||
          (!cur.start_key_.empty() &&
           run.index[cur.back_block_idx_].first_key < cur.start_key_)) {
        cur.ReleaseBackwardBuffer();
        return cur;
      }
      --cur.back_block_idx_;
    }
  }

  uint64_t seek_offset = run.start_offset;
  if (start_key > run.min_key) {
    const auto it = std::upper_bound(
        run.index.begin(), run.index.end(), start_key,
        [](std::string_view target, const SparseIndexEntry& anchor) {
          return target < anchor.first_key;
        });
    const size_t anchor_idx =
        static_cast<size_t>(std::distance(run.index.begin(), it)) - 1;
    seek_offset = run.index[anchor_idx].file_offset;
  }

  PreadBufInit(&cur.reader_, fd_, seek_offset, run.end_offset);

  // Seek forward inside the initial sparse block skipping records `< start_key`
  // without reading/copying discarded values.
  while (!PreadBufAtEof(cur.reader_)) {
    uint8_t header[8];
    const Status hdr_st = PreadBufReadExact(&cur.reader_, header,
                                            sizeof(header), kIoBufferBytes);
    if (!hdr_st.ok()) {
      cur.status_ = hdr_st;
      return cur;
    }

    const uint32_t key_len = DecodeU32Le(header);
    const uint32_t val_len = DecodeU32Le(header + 4);

    cur.cur_key_.resize(key_len);
    const Status key_st = PreadBufReadExact(
        &cur.reader_, cur.cur_key_.data(), key_len, kIoBufferBytes);
    if (!key_st.ok()) {
      cur.status_ = key_st;
      return cur;
    }

    if (cur.cur_key_ < start_key) {
      const Status skip_st = PreadBufSkip(&cur.reader_, val_len);
      if (!skip_st.ok()) {
        cur.status_ = skip_st;
        return cur;
      }
      continue;
    }

    if (!cur.end_key_.empty() && cur.cur_key_ >= cur.end_key_) {
      cur.valid_ = false;
      return cur;
    }

    cur.cur_val_.resize(val_len);
    const Status val_st = PreadBufReadExact(
        &cur.reader_, cur.cur_val_.data(), val_len, kIoBufferBytes);
    if (!val_st.ok()) {
      cur.status_ = val_st;
      return cur;
    }
    cur.valid_ = true;
    return cur;
  }

  return cur;
}

void SortedSpillStore::RunCursor::ReleaseBackwardBuffer() noexcept {
  back_records_.clear();
  back_records_.shrink_to_fit();
  back_block_buf_.clear();
  back_block_buf_.shrink_to_fit();
}

bool SortedSpillStore::RunCursor::LoadBackwardBlock(size_t block_idx) {
  back_records_.clear();
  if (back_run_ == nullptr || block_idx >= back_run_->index.size()) {
    return false;
  }

  const uint64_t block_start = back_run_->index[block_idx].file_offset;
  const uint64_t block_end =
      (block_idx + 1 < back_run_->index.size())
          ? back_run_->index[block_idx + 1].file_offset
          : back_run_->end_offset;
  if (block_end < block_start) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "SortedSpillStore: invalid sparse block offset range");
    return false;
  }

  const size_t block_bytes = static_cast<size_t>(block_end - block_start);
  back_block_buf_.resize(block_bytes);
  if (block_bytes > 0) {
    const Status read_st =
        PreadAll(back_fd_, back_block_buf_.data(), block_bytes, block_start);
    if (!read_st.ok()) {
      status_ = read_st;
      return false;
    }
  }

  // Parse all records inside this single sparse block and retain slices whose
  // key lies within `[start_key_, end_key_)`.
  size_t pos = 0;
  while (pos < block_bytes) {
    if (block_bytes - pos < 8) {
      status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "SortedSpillStore: truncated record header in backward block");
      return false;
    }
    const uint32_t key_len = DecodeU32Le(back_block_buf_.data() + pos);
    const uint32_t val_len = DecodeU32Le(back_block_buf_.data() + pos + 4);
    pos += 8;

    const size_t payload_total =
        static_cast<size_t>(key_len) + static_cast<size_t>(val_len);
    if (payload_total > block_bytes - pos) {
      status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "SortedSpillStore: truncated record payload in backward block");
      return false;
    }

    const std::string_view key_view(
        reinterpret_cast<const char*>(back_block_buf_.data() + pos), key_len);
    const size_t key_off = pos;
    const size_t val_off = pos + key_len;
    pos += payload_total;

    if (!end_key_.empty() && key_view >= end_key_) {
      break;
    }
    if (!start_key_.empty() && key_view < start_key_) {
      continue;
    }
    back_records_.push_back(
        BackwardRecordSlice{key_off, key_len, val_off, val_len});
  }

  return true;
}

void SortedSpillStore::RunCursor::AdvanceBackward() {
  if (back_rec_idx_ > 0) {
    --back_rec_idx_;
    const auto& rec = back_records_[back_rec_idx_];
    cur_key_.assign(
        reinterpret_cast<const char*>(back_block_buf_.data() + rec.key_offset),
        rec.key_len);
    cur_val_.assign(
        reinterpret_cast<const char*>(back_block_buf_.data() + rec.val_offset),
        rec.val_len);
    valid_ = true;
    return;
  }

  // Current block exhausted: step to earlier sparse blocks until we hit
  // block 0 or a block whose anchor `first_key` is already `< start_key_`.
  while (true) {
    if (back_run_ == nullptr || back_block_idx_ == 0 ||
        (!start_key_.empty() &&
         back_run_->index[back_block_idx_].first_key < start_key_)) {
      valid_ = false;
      ReleaseBackwardBuffer();
      return;
    }

    --back_block_idx_;
    if (!LoadBackwardBlock(back_block_idx_)) {
      valid_ = false;
      ReleaseBackwardBuffer();
      return;
    }

    if (!back_records_.empty()) {
      back_rec_idx_ = back_records_.size() - 1;
      const auto& rec = back_records_[back_rec_idx_];
      cur_key_.assign(
          reinterpret_cast<const char*>(back_block_buf_.data() +
                                        rec.key_offset),
          rec.key_len);
      cur_val_.assign(
          reinterpret_cast<const char*>(back_block_buf_.data() +
                                        rec.val_offset),
          rec.val_len);
      valid_ = true;
      return;
    }
  }
}

void SortedSpillStore::RunCursor::Next() {
  if (!Valid()) {
    return;
  }
  if (dir_ == ScanDirection::BACKWARD) {
    AdvanceBackward();
    return;
  }
  Advance();
}

void SortedSpillStore::RunCursor::Advance() {
  if (PreadBufAtEof(reader_)) {
    valid_ = false;
    return;
  }

  uint8_t header[8];
  const Status hdr_st =
      PreadBufReadExact(&reader_, header, sizeof(header), kIoBufferBytes);
  if (!hdr_st.ok()) {
    status_ = hdr_st;
    valid_ = false;
    return;
  }

  const uint32_t key_len = DecodeU32Le(header);
  const uint32_t val_len = DecodeU32Le(header + 4);

  cur_key_.resize(key_len);
  const Status key_st =
      PreadBufReadExact(&reader_, cur_key_.data(), key_len, kIoBufferBytes);
  if (!key_st.ok()) {
    status_ = key_st;
    valid_ = false;
    return;
  }

  if (!end_key_.empty() && cur_key_ >= end_key_) {
    valid_ = false;
    return;
  }

  cur_val_.resize(val_len);
  const Status val_st =
      PreadBufReadExact(&reader_, cur_val_.data(), val_len, kIoBufferBytes);
  if (!val_st.ok()) {
    status_ = val_st;
    valid_ = false;
    return;
  }

  valid_ = true;
}

void SortedSpillStore::Reset() noexcept {
  CloseAndUnlink(&fd_, &file_path_);
  total_disk_bytes_ = 0;
  runs_.clear();
}

// =============================================================================
// SpillMergeCursor
// =============================================================================

struct SpillMergeCursor::HeapLess {
  const SpillMergeCursor* cursor = nullptr;

  // `std::make_heap` / `push_heap` / `pop_heap` place the element that is
  // greatest under `HeapLess` at `heap_.front()`. Returning `true` when `lhs`
  // has LOWER priority ensures `heap_.front()` always holds the next key in
  // `cursor->dir_` order (`FORWARD`: smallest key; `BACKWARD`: largest key)
  // and, on ties, the requested generation direction (`OLDEST_FIRST` vs
  // `NEWEST_FIRST`).
  bool operator()(size_t lhs, size_t rhs) const noexcept {
    const std::string_view lk = cursor->SourceKey(lhs);
    const std::string_view rk = cursor->SourceKey(rhs);
    if (lk != rk) {
      return (cursor->dir_ == ScanDirection::FORWARD) ? (lk > rk) : (lk < rk);
    }
    return (cursor->order_ == MergeOrder::OLDEST_FIRST) ? (lhs > rhs)
                                                        : (lhs < rhs);
  }
};

SpillMergeCursor::SpillMergeCursor(const SortedSpillStore& store,
                                   MergeOrder order, std::string_view start_key,
                                   std::string_view end_key,
                                   MemorySource* mem_source, ScanDirection dir)
    : order_(order),
      dir_(dir),
      start_key_(start_key),
      end_key_(end_key),
      mem_source_(mem_source),
      mem_gen_(store.RunCount()) {
  if (!end_key_.empty() && start_key_ >= end_key_) {
    return;
  }

  const size_t run_count = store.RunCount();
  cursors_.reserve(run_count);
  for (size_t r = 0; r < run_count; ++r) {
    SortedSpillStore::RunCursor rc =
        store.NewRunCursor(r, start_key_, end_key_, dir_);
    if (!rc.status().ok()) {
      status_ = rc.status();
      cursors_.clear();
      return;
    }
    cursors_.push_back(std::move(rc));
  }

  heap_.reserve(run_count + (mem_source_ != nullptr ? 1 : 0));
  for (size_t r = 0; r < run_count; ++r) {
    if (cursors_[r].Valid()) {
      heap_.push_back(r);
    }
  }

  if (mem_source_ != nullptr) {
    if (dir_ == ScanDirection::FORWARD) {
      if (!start_key_.empty()) {
        while (mem_source_->Valid() && mem_source_->Key() < start_key_) {
          mem_source_->Next();
        }
      }
      if (mem_source_->Valid() &&
          (end_key_.empty() || mem_source_->Key() < end_key_)) {
        heap_.push_back(mem_gen_);
      }
    } else {
      if (!end_key_.empty()) {
        while (mem_source_->Valid() && mem_source_->Key() >= end_key_) {
          mem_source_->Next();
        }
      }
      if (mem_source_->Valid() &&
          (start_key_.empty() || mem_source_->Key() >= start_key_)) {
        heap_.push_back(mem_gen_);
      }
    }
  }

  if (heap_.size() > 1) {
    std::make_heap(heap_.begin(), heap_.end(), HeapLess{this});
  }
}

SpillMergeCursor::SpillMergeCursor(SpillMergeCursor&& other) noexcept
    : order_(other.order_),
      dir_(other.dir_),
      start_key_(std::move(other.start_key_)),
      end_key_(std::move(other.end_key_)),
      mem_source_(std::exchange(other.mem_source_, nullptr)),
      mem_gen_(std::exchange(other.mem_gen_, 0)),
      cursors_(std::move(other.cursors_)),
      heap_(std::move(other.heap_)),
      status_(std::move(other.status_)) {}

SpillMergeCursor& SpillMergeCursor::operator=(
    SpillMergeCursor&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  order_ = other.order_;
  dir_ = other.dir_;
  start_key_ = std::move(other.start_key_);
  end_key_ = std::move(other.end_key_);
  mem_source_ = std::exchange(other.mem_source_, nullptr);
  mem_gen_ = std::exchange(other.mem_gen_, 0);
  cursors_ = std::move(other.cursors_);
  heap_ = std::move(other.heap_);
  status_ = std::move(other.status_);
  return *this;
}

std::string_view SpillMergeCursor::SourceKey(size_t gen) const noexcept {
  return (gen == mem_gen_) ? mem_source_->Key() : cursors_[gen].Key();
}

std::string_view SpillMergeCursor::SourceValue(size_t gen) const noexcept {
  return (gen == mem_gen_) ? mem_source_->Value() : cursors_[gen].Value();
}

std::string_view SpillMergeCursor::Key() const noexcept {
  assert(Valid() && "SpillMergeCursor::Key() called on invalid cursor");
  if (!Valid()) {
    return {};
  }
  return SourceKey(heap_.front());
}

std::string_view SpillMergeCursor::Value() const noexcept {
  assert(Valid() && "SpillMergeCursor::Value() called on invalid cursor");
  if (!Valid()) {
    return {};
  }
  return SourceValue(heap_.front());
}

size_t SpillMergeCursor::Generation() const noexcept {
  assert(Valid() && "SpillMergeCursor::Generation() called on invalid cursor");
  if (!Valid()) {
    return 0;
  }
  return heap_.front();
}

void SpillMergeCursor::Next() {
  if (!Valid()) {
    return;
  }

  const size_t top = heap_.front();
  std::pop_heap(heap_.begin(), heap_.end(), HeapLess{this});
  heap_.pop_back();

  if (top == mem_gen_) {
    mem_source_->Next();
    const bool in_bounds =
        mem_source_->Valid() &&
        ((dir_ == ScanDirection::FORWARD)
             ? (end_key_.empty() || mem_source_->Key() < end_key_)
             : (start_key_.empty() || mem_source_->Key() >= start_key_));
    if (in_bounds) {
      heap_.push_back(mem_gen_);
      std::push_heap(heap_.begin(), heap_.end(), HeapLess{this});
    }
    return;
  }

  SortedSpillStore::RunCursor& rc = cursors_[top];
  rc.Next();
  if (!rc.status().ok()) {
    status_ = rc.status();
    heap_.clear();
    return;
  }
  if (rc.Valid()) {
    heap_.push_back(top);
    std::push_heap(heap_.begin(), heap_.end(), HeapLess{this});
  }
}

// =============================================================================
// UndoSpillLog
// =============================================================================

UndoSpillLog::UndoSpillLog(std::string spill_dir, std::string file_prefix)
    : spill_dir_(std::move(spill_dir)),
      file_prefix_(std::move(file_prefix)) {}

UndoSpillLog::~UndoSpillLog() noexcept { Reset(); }

UndoSpillLog::UndoSpillLog(UndoSpillLog&& other) noexcept
    : spill_dir_(std::move(other.spill_dir_)),
      file_prefix_(std::move(other.file_prefix_)),
      file_path_(std::move(other.file_path_)),
      fd_(std::exchange(other.fd_, -1)),
      total_disk_bytes_(std::exchange(other.total_disk_bytes_, 0)),
      total_record_count_(std::exchange(other.total_record_count_, 0)),
      chunks_(std::move(other.chunks_)) {}

UndoSpillLog& UndoSpillLog::operator=(UndoSpillLog&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  Reset();
  spill_dir_ = std::move(other.spill_dir_);
  file_prefix_ = std::move(other.file_prefix_);
  file_path_ = std::move(other.file_path_);
  fd_ = std::exchange(other.fd_, -1);
  total_disk_bytes_ = std::exchange(other.total_disk_bytes_, 0);
  total_record_count_ = std::exchange(other.total_record_count_, 0);
  chunks_ = std::move(other.chunks_);
  return *this;
}

void UndoSpillLog::Configure(std::string spill_dir,
                             std::string file_prefix) noexcept {
  Reset();
  spill_dir_ = std::move(spill_dir);
  file_prefix_ = std::move(file_prefix);
}

Status UndoSpillLog::PushChunk(std::string_view serialized_chunk,
                               size_t record_count) {
  if (serialized_chunk.empty() && record_count == 0) {
    return Status::Ok();
  }

  const bool opened_here = (fd_ < 0);
  if (opened_here) {
    const Status open_st =
        OpenUniqueSpillFile(spill_dir_, file_prefix_, &fd_, &file_path_);
    if (!open_st.ok()) {
      return open_st;
    }
  }

  // Always write via positional `pwrite()` at `total_disk_bytes_` because
  // `PopChunk()` shrinks the file via `ftruncate()`, which on POSIX leaves the
  // kernel file-descriptor offset unchanged.
  if (!serialized_chunk.empty()) {
    const Status write_st = PwriteAll(fd_, serialized_chunk.data(),
                                      serialized_chunk.size(), total_disk_bytes_);
    if (!write_st.ok()) {
      if (opened_here) {
        Reset();
      } else {
        (void)FtruncateAll(fd_, total_disk_bytes_);
      }
      return write_st;
    }
  }

  chunks_.push_back(ChunkMeta{
      .offset = total_disk_bytes_,
      .byte_len = serialized_chunk.size(),
      .record_count = record_count,
  });
  total_disk_bytes_ += serialized_chunk.size();
  total_record_count_ += record_count;
  return Status::Ok();
}

Status UndoSpillLog::PopChunk(std::string* out_chunk,
                              size_t* out_record_count) {
  if (out_chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UndoSpillLog::PopChunk called with null out_chunk");
  }
  if (chunks_.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "UndoSpillLog::PopChunk called on empty log");
  }

  const ChunkMeta meta = chunks_.back();
  out_chunk->resize(meta.byte_len);
  if (meta.byte_len > 0) {
    const Status read_st =
        PreadAll(fd_, out_chunk->data(), meta.byte_len, meta.offset);
    if (!read_st.ok()) {
      return read_st;
    }
  }

  const Status trunc_st = FtruncateAll(fd_, meta.offset);
  if (!trunc_st.ok()) {
    return trunc_st;
  }

  chunks_.pop_back();
  total_disk_bytes_ = meta.offset;
  total_record_count_ -= meta.record_count;
  if (out_record_count != nullptr) {
    *out_record_count = meta.record_count;
  }
  return Status::Ok();
}

void UndoSpillLog::Reset() noexcept {
  CloseAndUnlink(&fd_, &file_path_);
  total_disk_bytes_ = 0;
  total_record_count_ = 0;
  chunks_.clear();
}

// =============================================================================
// SequentialSpillFile
// =============================================================================

SequentialSpillFile::SequentialSpillFile(std::string spill_dir,
                                         std::string file_prefix,
                                         bool enable_compression)
    : spill_dir_(std::move(spill_dir)),
      file_prefix_(std::move(file_prefix)),
      enable_compression_(enable_compression) {}

SequentialSpillFile::~SequentialSpillFile() noexcept { Reset(); }

SequentialSpillFile::SequentialSpillFile(SequentialSpillFile&& other) noexcept
    : spill_dir_(std::move(other.spill_dir_)),
      file_prefix_(std::move(other.file_prefix_)),
      file_path_(std::move(other.file_path_)),
      fd_(std::exchange(other.fd_, -1)),
      enable_compression_(other.enable_compression_),
      flushed_disk_bytes_(std::exchange(other.flushed_disk_bytes_, 0)),
      logical_uncompressed_bytes_(
          std::exchange(other.logical_uncompressed_bytes_, 0)),
      record_count_(std::exchange(other.record_count_, 0)),
      write_buf_(std::move(other.write_buf_)),
      compress_scratch_(std::move(other.compress_scratch_)) {}

SequentialSpillFile& SequentialSpillFile::operator=(
    SequentialSpillFile&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  spill_dir_ = std::move(other.spill_dir_);
  file_prefix_ = std::move(other.file_prefix_);
  file_path_ = std::move(other.file_path_);
  fd_ = std::exchange(other.fd_, -1);
  enable_compression_ = other.enable_compression_;
  flushed_disk_bytes_ = std::exchange(other.flushed_disk_bytes_, 0);
  logical_uncompressed_bytes_ =
      std::exchange(other.logical_uncompressed_bytes_, 0);
  record_count_ = std::exchange(other.record_count_, 0);
  write_buf_ = std::move(other.write_buf_);
  compress_scratch_ = std::move(other.compress_scratch_);
  return *this;
}

void SequentialSpillFile::Configure(std::string spill_dir,
                                    std::string file_prefix,
                                    bool enable_compression) noexcept {
  Reset();
  spill_dir_ = std::move(spill_dir);
  file_prefix_ = std::move(file_prefix);
  enable_compression_ = enable_compression;
}

Status SequentialSpillFile::WriteFramedBlock(const uint8_t* raw_data,
                                             size_t raw_len) {
  if (raw_len == 0) {
    return Status::Ok();
  }

  if (fd_ < 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SequentialSpillFile::WriteFramedBlock called without open fd");
  }

  if (raw_len > kMaxFrameRawBytes) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SequentialSpillFile frame exceeds maximum raw block size");
  }

  // Attempt LZ4 block compression with destination capacity capped at
  // `raw_len - 1`: if the block is incompressible, LZ4 aborts early and we
  // emit an exact raw frame with zero space bloat beyond the 9B frame header.
  // Keep `compress_scratch_` bounded to `<= kIoBufferBytes` by using a
  // stack-scoped buffer for oversized frames (`raw_len > kIoBufferBytes`).
  uint8_t flags = kFrameFlagRaw;
  const uint8_t* payload_ptr = raw_data;
  size_t stored_len = raw_len;
  std::vector<uint8_t> oversized_comp_buf;

  if (enable_compression_ && raw_len > 1 &&
      raw_len <= static_cast<size_t>(LZ4_MAX_INPUT_SIZE)) {
    const size_t max_useful_comp = raw_len - 1;
    std::vector<uint8_t>* comp_buf = &compress_scratch_;
    if (raw_len > kIoBufferBytes) {
      oversized_comp_buf.resize(max_useful_comp);
      comp_buf = &oversized_comp_buf;
    } else if (compress_scratch_.size() < max_useful_comp) {
      compress_scratch_.resize(max_useful_comp);
    }

    const int comp_bytes = LZ4_compress_default(
        reinterpret_cast<const char*>(raw_data),
        reinterpret_cast<char*>(comp_buf->data()), static_cast<int>(raw_len),
        static_cast<int>(max_useful_comp));
    if (comp_bytes > 0 && static_cast<size_t>(comp_bytes) < raw_len) {
      flags = kFrameFlagLz4;
      payload_ptr = comp_buf->data();
      stored_len = static_cast<size_t>(comp_bytes);
    }
  }

  uint8_t frame_hdr[kFrameHeaderBytes];
  frame_hdr[0] = flags;
  EncodeU32Le(static_cast<uint32_t>(raw_len), frame_hdr + 1);
  EncodeU32Le(static_cast<uint32_t>(stored_len), frame_hdr + 5);

  // Advance `flushed_disk_bytes_` and `logical_uncompressed_bytes_` strictly
  // after both positional writes succeed so a partial write (e.g. ENOSPC)
  // truncates cleanly back to `start_offset`.
  const uint64_t start_offset = flushed_disk_bytes_;
  if (const Status st = PwriteAll(fd_, frame_hdr, kFrameHeaderBytes,
                                  start_offset);
      !st.ok()) {
    (void)FtruncateAll(fd_, start_offset);
    return st;
  }

  if (const Status st = PwriteAll(fd_, payload_ptr, stored_len,
                                  start_offset + kFrameHeaderBytes);
      !st.ok()) {
    (void)FtruncateAll(fd_, start_offset);
    return st;
  }

  flushed_disk_bytes_ =
      start_offset + static_cast<uint64_t>(kFrameHeaderBytes + stored_len);
  logical_uncompressed_bytes_ += static_cast<uint64_t>(raw_len);
  return Status::Ok();
}

Status SequentialSpillFile::AppendRecord(std::string_view payload) {
  // Reserve 4 bytes for the inner `[payload_len: uint32 LE]` record header so
  // `rec_size = 4 + payload.size()` can never overflow `uint32_t` or exceed
  // `kMaxFrameRawBytes` (and therefore always stays well under
  // `LZ4_MAX_INPUT_SIZE`).
  if (payload.size() > kMaxFrameRawBytes - 4u) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SequentialSpillFile record exceeds maximum frame raw byte limit");
  }

  if (fd_ < 0) {
    const Status open_st =
        OpenUniqueSpillFile(spill_dir_, file_prefix_, &fd_, &file_path_);
    if (!open_st.ok()) {
      return open_st;
    }
    write_buf_.reserve(kIoBufferBytes);
  }

  uint8_t header[4];
  EncodeU32Le(static_cast<uint32_t>(payload.size()), header);

  const size_t rec_size = sizeof(header) + payload.size();
  if (rec_size > kIoBufferBytes) {
    // Flush any pending 64 KiB batch into its own frame first, then write the
    // oversized single record as one self-contained frame.
    if (const Status st = Flush(); !st.ok()) {
      return st;
    }

    std::vector<uint8_t> oversized_raw;
    oversized_raw.reserve(rec_size);
    oversized_raw.insert(oversized_raw.end(), header, header + sizeof(header));
    if (!payload.empty()) {
      const auto* bytes = reinterpret_cast<const uint8_t*>(payload.data());
      oversized_raw.insert(oversized_raw.end(), bytes, bytes + payload.size());
    }

    if (const Status st =
            WriteFramedBlock(oversized_raw.data(), oversized_raw.size());
        !st.ok()) {
      return st;
    }

    ++record_count_;
    return Status::Ok();
  }

  if (write_buf_.size() + rec_size > kIoBufferBytes) {
    if (const Status st = Flush(); !st.ok()) {
      return st;
    }
  }

  write_buf_.insert(write_buf_.end(), header, header + sizeof(header));
  if (!payload.empty()) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(payload.data());
    write_buf_.insert(write_buf_.end(), bytes, bytes + payload.size());
  }
  ++record_count_;
  return Status::Ok();
}

Status SequentialSpillFile::Flush() {
  if (write_buf_.empty()) {
    return Status::Ok();
  }

  if (const Status st = WriteFramedBlock(write_buf_.data(), write_buf_.size());
      !st.ok()) {
    return st;
  }

  write_buf_.clear();
  return Status::Ok();
}

SequentialSpillFile::Reader SequentialSpillFile::NewReader() {
  Reader reader;
  if (const Status flush_st = Flush(); !flush_st.ok()) {
    reader.status_ = flush_st;
    return reader;
  }

  if (flushed_disk_bytes_ == 0 || fd_ < 0) {
    return reader;
  }

  PreadBufInit(&reader.reader_, fd_, 0, flushed_disk_bytes_);
  reader.Advance();
  return reader;
}

SequentialSpillFile::Reader SequentialSpillFile::NewRangeReader(
    uint64_t start_offset, uint64_t end_offset) {
  Reader reader;
  if (const Status flush_st = Flush(); !flush_st.ok()) {
    reader.status_ = flush_st;
    return reader;
  }

  if (start_offset > end_offset || end_offset > flushed_disk_bytes_) {
    reader.status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SequentialSpillFile::NewRangeReader invalid range [{}, {}) for "
        "file size {}",
        start_offset, end_offset, flushed_disk_bytes_);
    return reader;
  }

  if (start_offset == end_offset) {
    return reader;
  }

  if (fd_ < 0) {
    reader.status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "SequentialSpillFile::NewRangeReader called without open fd");
    return reader;
  }

  PreadBufInit(&reader.reader_, fd_, start_offset, end_offset);
  reader.Advance();
  return reader;
}

void SequentialSpillFile::Reader::Next() {
  if (!Valid()) {
    return;
  }
  Advance();
}

bool SequentialSpillFile::Reader::LoadNextFrame() {
  if (PreadBufAtEof(reader_)) {
    valid_ = false;
    return false;
  }

  uint8_t frame_hdr[kFrameHeaderBytes];
  const Status hdr_st =
      PreadBufReadExact(&reader_, frame_hdr, kFrameHeaderBytes, kIoBufferBytes);
  if (!hdr_st.ok()) {
    status_ = hdr_st;
    valid_ = false;
    return false;
  }

  const uint8_t flags = frame_hdr[0];
  const uint32_t raw_len = DecodeU32Le(frame_hdr + 1);
  const uint32_t stored_len = DecodeU32Le(frame_hdr + 5);

  // Validate frame header fields strictly BEFORE any buffer allocation so a
  // corrupted or truncated spill file cannot trigger multi-GiB `resize()` OOM.
  if (flags != kFrameFlagRaw && flags != kFrameFlagLz4) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill frame: unknown compression flag {}", flags);
    valid_ = false;
    return false;
  }

  if (raw_len == 0 || static_cast<size_t>(raw_len) > kMaxFrameRawBytes) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill frame: invalid raw length {}", raw_len);
    valid_ = false;
    return false;
  }

  const uint64_t remaining = PreadBufRemaining(reader_);
  if (static_cast<uint64_t>(stored_len) > remaining) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "truncated spill frame: stored length {} exceeds remaining {} bytes",
        stored_len, remaining);
    valid_ = false;
    return false;
  }

  if (flags == kFrameFlagRaw) {
    if (stored_len != raw_len) {
      status_ = Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted raw spill frame: stored_len {} != raw_len {}", stored_len,
          raw_len);
      valid_ = false;
      return false;
    }

    frame_buf_.resize(raw_len);
    const Status body_st = PreadBufReadExact(&reader_, frame_buf_.data(),
                                             raw_len, kIoBufferBytes);
    if (!body_st.ok()) {
      status_ = body_st;
      valid_ = false;
      return false;
    }
  } else {
    if (stored_len == 0 || stored_len >= raw_len) {
      status_ = Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted lz4 spill frame: invalid stored_len {} for raw_len {}",
          stored_len, raw_len);
      valid_ = false;
      return false;
    }

    compressed_buf_.resize(stored_len);
    const Status body_st = PreadBufReadExact(&reader_, compressed_buf_.data(),
                                             stored_len, kIoBufferBytes);
    if (!body_st.ok()) {
      status_ = body_st;
      valid_ = false;
      return false;
    }

    frame_buf_.resize(raw_len);
    const int decoded = LZ4_decompress_safe(
        reinterpret_cast<const char*>(compressed_buf_.data()),
        reinterpret_cast<char*>(frame_buf_.data()),
        static_cast<int>(stored_len), static_cast<int>(raw_len));
    if (decoded != static_cast<int>(raw_len)) {
      status_ = Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted lz4 spill frame: decompression failed (got {}, expected "
          "{})",
          decoded, raw_len);
      valid_ = false;
      return false;
    }
  }

  frame_pos_ = 0;
  frame_len_ = raw_len;
  return true;
}

void SequentialSpillFile::Reader::Advance() {
  if (frame_pos_ == frame_len_) {
    if (!LoadNextFrame()) {
      return;
    }
  }

  if (frame_len_ - frame_pos_ < 4u) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "truncated spill record header inside decompressed frame");
    valid_ = false;
    return;
  }

  const uint32_t payload_len = DecodeU32Le(frame_buf_.data() + frame_pos_);
  frame_pos_ += 4u;

  if (static_cast<size_t>(payload_len) > frame_len_ - frame_pos_) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "truncated spill record payload inside decompressed frame");
    valid_ = false;
    return;
  }

  cur_payload_.assign(
      reinterpret_cast<const char*>(frame_buf_.data() + frame_pos_),
      payload_len);
  frame_pos_ += payload_len;
  valid_ = true;
}

void SequentialSpillFile::Reset() noexcept {
  CloseAndUnlink(&fd_, &file_path_);
  flushed_disk_bytes_ = 0;
  logical_uncompressed_bytes_ = 0;
  record_count_ = 0;
  write_buf_.clear();
  compress_scratch_.clear();
}

}  // namespace rocksql
