// =============================================================================
// runtime/sorted_spill_file.cpp — Quota-Tracked Sorted Runs & Undo Spill Log
// =============================================================================
//
// Implements `SortedSpillFile`, `SpillMergeCursor`, and `UndoSpillLog` wired
// into `SpillEngine` disk quota (`53100 DISK_FULL`), token-bucket write rate
// limiter, and open-file telemetry.
// =============================================================================

#include "runtime/sorted_spill_file.hpp"

#include <algorithm>
#include <cassert>
#include <iterator>
#include <limits>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "common/obs/logging.hpp"

namespace rocksql {

// =============================================================================
// SortedSpillFile
// =============================================================================

SortedSpillFile::SortedSpillFile(std::string spill_dir, std::string file_prefix,
                                 SpillEngine* engine,
                                 OperatorMemoryPool* mem_pool)
    : spill_dir_(std::move(spill_dir)),
      file_prefix_(std::move(file_prefix)),
      engine_(engine),
      mem_pool_(mem_pool) {}

SortedSpillFile::~SortedSpillFile() noexcept {
  Reset();
}

SortedSpillFile::SortedSpillFile(SortedSpillFile&& other) noexcept
    : spill_dir_(std::move(other.spill_dir_)),
      file_prefix_(std::move(other.file_prefix_)),
      file_path_(std::move(other.file_path_)),
      fd_(std::exchange(other.fd_, -1)),
      engine_(std::exchange(other.engine_, nullptr)),
      mem_pool_(std::exchange(other.mem_pool_, nullptr)),
      total_disk_bytes_(std::exchange(other.total_disk_bytes_, 0)),
      runs_(std::move(other.runs_)) {}

SortedSpillFile& SortedSpillFile::operator=(SortedSpillFile&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  spill_dir_ = std::move(other.spill_dir_);
  file_prefix_ = std::move(other.file_prefix_);
  file_path_ = std::move(other.file_path_);
  fd_ = std::exchange(other.fd_, -1);
  engine_ = std::exchange(other.engine_, nullptr);
  mem_pool_ = std::exchange(other.mem_pool_, nullptr);
  total_disk_bytes_ = std::exchange(other.total_disk_bytes_, 0);
  runs_ = std::move(other.runs_);
  return *this;
}

void SortedSpillFile::Configure(std::string spill_dir, std::string file_prefix,
                                SpillEngine* engine,
                                OperatorMemoryPool* mem_pool) noexcept {
  Reset();
  spill_dir_ = std::move(spill_dir);
  file_prefix_ = std::move(file_prefix);
  engine_ = engine;
  mem_pool_ = mem_pool;
}

Status SortedSpillFile::AppendSortedRun(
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
    const std::string& effective_dir =
        (!spill_dir_.empty() || engine_ == nullptr) ? spill_dir_
                                                    : engine_->spill_dir();
    const Status open_st = io_detail::OpenUniqueSpillFile(
        effective_dir, file_prefix_, &fd_, &file_path_);
    if (!open_st.ok()) {
      return open_st;
    }
    if (engine_ != nullptr) {
      engine_->OnSortedFileOpened();
    }
  }

  RunMeta run;
  run.start_offset = total_disk_bytes_;
  uint64_t cur_offset = run.start_offset;
  uint64_t flushed_offset = run.start_offset;
  uint64_t reserved_for_run = 0;

  // Initialize stride counter at the threshold so the very first record in
  // the run always establishes sparse anchor 0 at `run.start_offset`.
  uint64_t bytes_since_anchor = kSparseIndexStrideBytes;
  std::string prev_key;

  std::vector<uint8_t> write_buf;
  write_buf.reserve(kIoBufferBytes);

  auto rollback_partial_run = [&]() noexcept {
    if (reserved_for_run > 0u && engine_ != nullptr) {
      engine_->ReleaseDiskBytes(reserved_for_run);
      reserved_for_run = 0u;
    }
    if (opened_here) {
      Reset();
    } else {
      try {
        LogIfError(LogComp::STORAGE, LogLevel::WARN,
                   "spill_rollback_truncate_failed",
                   io_detail::FtruncateAll(fd_, run.start_offset),
                   KV("offset", run.start_offset));
      } catch (...) {}
    }
  };

  auto reserve_and_throttle = [&](uint64_t bytes) -> Status {
    if (bytes == 0u || engine_ == nullptr) {
      return Status::Ok();
    }
    if (Status qst = engine_->TryReserveDiskBytes(bytes); !qst.ok()) {
      return qst;
    }
    reserved_for_run += bytes;
    engine_->ThrottleWrite(bytes);
    return Status::Ok();
  };

  auto flush_write_buf = [&]() -> Status {
    if (write_buf.empty()) {
      return Status::Ok();
    }
    if (const Status qst = reserve_and_throttle(write_buf.size()); !qst.ok()) {
      return qst;
    }
    const Status st = io_detail::PwriteAll(fd_, write_buf.data(),
                                           write_buf.size(), flushed_offset);
    if (st.ok()) {
      flushed_offset += write_buf.size();
      write_buf.clear();
    }
    return st;
  };

  do {
    if (key.size() > std::numeric_limits<uint32_t>::max() ||
        val.size() > std::numeric_limits<uint32_t>::max()) {
      rollback_partial_run();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "SortedSpillFile record exceeds uint32 length limit");
    }

    if (run.entry_count > 0 && key < prev_key) {
      rollback_partial_run();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "SortedSpillFile::AppendSortedRun received out-of-order key");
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
    binary_codec::EncodeU32Le(static_cast<uint32_t>(key.size()), header);
    binary_codec::EncodeU32Le(static_cast<uint32_t>(val.size()), header + 4);

    const size_t rec_size = sizeof(header) + key.size() + val.size();
    if (rec_size > kIoBufferBytes) {
      if (const Status st = flush_write_buf(); !st.ok()) {
        rollback_partial_run();
        return st;
      }
      if (const Status qst = reserve_and_throttle(rec_size); !qst.ok()) {
        rollback_partial_run();
        return qst;
      }
      if (const Status st =
              io_detail::PwriteAll(fd_, header, sizeof(header), flushed_offset);
          !st.ok()) {
        rollback_partial_run();
        return st;
      }
      flushed_offset += sizeof(header);
      if (!key.empty()) {
        if (const Status st = io_detail::PwriteAll(fd_, key.data(), key.size(),
                                                   flushed_offset);
            !st.ok()) {
          rollback_partial_run();
          return st;
        }
        flushed_offset += key.size();
      }
      if (!val.empty()) {
        if (const Status st = io_detail::PwriteAll(fd_, val.data(), val.size(),
                                                   flushed_offset);
            !st.ok()) {
          rollback_partial_run();
          return st;
        }
        flushed_offset += val.size();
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

  const uint64_t run_start_offset = run.start_offset;
  run.max_key = std::move(prev_key);
  run.end_offset = cur_offset;
  total_disk_bytes_ = cur_offset;
  runs_.push_back(std::move(run));

  if (engine_ != nullptr && cur_offset > run_start_offset) {
    const uint64_t written = cur_offset - run_start_offset;
    engine_->RecordSpillWrite(written, written);
  }
  if (mem_pool_ != nullptr && cur_offset > run_start_offset) {
    if (const auto& qpool = mem_pool_->QueryPool(); qpool != nullptr) {
      qpool->MarkSpilled();
    }
  }
  return Status::Ok();
}

Result<bool> SortedSpillFile::LookupNewest(std::string_view key,
                                           std::string* out_val) const {
  if (runs_.empty()) {
    return false;
  }

  io_detail::PreadBuffer pb(nullptr);
  std::string rec_key;

  for (size_t i = runs_.size(); i > 0; --i) {
    const RunMeta& run = runs_[i - 1];
    if (key < run.min_key || key > run.max_key) {
      continue;
    }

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

    io_detail::PreadBufInit(&pb, fd_, block_start, block_end);
    while (!io_detail::PreadBufAtEof(pb)) {
      uint8_t header[8];
      if (const Status st = io_detail::PreadBufReadExact(
              &pb, header, sizeof(header), kIoBufferBytes);
          !st.ok()) {
        return st;
      }

      const uint32_t key_len = binary_codec::DecodeU32Le(header);
      const uint32_t val_len = binary_codec::DecodeU32Le(header + 4);

      rec_key.resize(key_len);
      if (const Status st = io_detail::PreadBufReadExact(
              &pb, rec_key.data(), key_len, kIoBufferBytes);
          !st.ok()) {
        return st;
      }

      if (rec_key < key) {
        if (const Status st = io_detail::PreadBufSkip(&pb, val_len); !st.ok()) {
          return st;
        }
        continue;
      }

      if (rec_key == key) {
        if (out_val != nullptr) {
          out_val->resize(val_len);
          if (const Status st = io_detail::PreadBufReadExact(
                  &pb, out_val->data(), val_len, kIoBufferBytes);
              !st.ok()) {
            return st;
          }
        }
        return true;
      }

      break;
    }
  }

  return false;
}

Result<std::optional<std::string>> SortedSpillFile::FindNewest(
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

Result<bool> SortedSpillFile::Contains(std::string_view key) const {
  return LookupNewest(key, nullptr);
}

Status SortedSpillFile::CompactRuns(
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

  SortedSpillFile compacted(spill_dir_, file_prefix_, engine_, mem_pool_);
  std::string merged_key;
  std::string merged_val;

  Status append_st = compacted.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        while (cursor.Valid()) {
          merged_key.assign(cursor.Key());
          merged_val.assign(cursor.Value());
          cursor.Next();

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

  // Move assignment calls `Reset()` on `*this` first, closing & unlinking the
  // old file and releasing its `SpillEngine` disk bytes after `compacted` is
  // complete.
  *this = std::move(compacted);
  return Status::Ok();
}

SortedSpillFile::RunCursor SortedSpillFile::NewRunCursor(
    size_t run_idx, std::string_view start_key, std::string_view end_key,
    ScanDirection dir) const {
  RunCursor cur;
  cur.dir_ = dir;
  if (run_idx >= runs_.size()) {
    cur.status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SortedSpillFile::NewRunCursor run_idx={} out of range (runs={})",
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

    while (true) {
      if (!cur.LoadBackwardBlock(cur.back_block_idx_)) {
        cur.ReleaseBackwardBuffer();
        return cur;
      }
      if (!cur.back_records_.empty()) {
        cur.back_rec_idx_ = cur.back_records_.size() - 1;
        const auto& rec = cur.back_records_[cur.back_rec_idx_];
        cur.cur_key_.assign(reinterpret_cast<const char*>(
                                cur.back_block_buf_.data() + rec.key_offset),
                            rec.key_len);
        cur.cur_val_.assign(reinterpret_cast<const char*>(
                                cur.back_block_buf_.data() + rec.val_offset),
                            rec.val_len);
        cur.valid_ = true;
        return cur;
      }

      if (cur.back_block_idx_ == 0 ||
          (!cur.start_key_.empty() &&
           run.index[cur.back_block_idx_].first_key < cur.start_key_)) {
        cur.ReleaseBackwardBuffer();
        return cur;
      }
      --cur.back_block_idx_;
    }
  }

  cur.fwd_run_ = &run;
  cur.fwd_fd_ = fd_;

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

  io_detail::PreadBufInit(&cur.reader_, fd_, seek_offset, run.end_offset);

  while (!io_detail::PreadBufAtEof(cur.reader_)) {
    uint8_t header[8];
    const Status hdr_st = io_detail::PreadBufReadExact(
        &cur.reader_, header, sizeof(header), kIoBufferBytes);
    if (!hdr_st.ok()) {
      cur.status_ = hdr_st;
      return cur;
    }

    const uint32_t key_len = binary_codec::DecodeU32Le(header);
    const uint32_t val_len = binary_codec::DecodeU32Le(header + 4);

    cur.cur_key_.resize(key_len);
    const Status key_st = io_detail::PreadBufReadExact(
        &cur.reader_, cur.cur_key_.data(), key_len, kIoBufferBytes);
    if (!key_st.ok()) {
      cur.status_ = key_st;
      return cur;
    }

    if (cur.cur_key_ < start_key) {
      const Status skip_st = io_detail::PreadBufSkip(&cur.reader_, val_len);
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
    const Status val_st = io_detail::PreadBufReadExact(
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

void SortedSpillFile::RunCursor::ReleaseBackwardBuffer() noexcept {
  back_records_.clear();
  back_records_.shrink_to_fit();
  back_block_buf_.clear();
  back_block_buf_.shrink_to_fit();
}

bool SortedSpillFile::RunCursor::LoadBackwardBlock(size_t block_idx) {
  back_records_.clear();
  if (back_run_ == nullptr || block_idx >= back_run_->index.size()) {
    return false;
  }

  const uint64_t block_start = back_run_->index[block_idx].file_offset;
  const uint64_t block_end = (block_idx + 1 < back_run_->index.size())
                                 ? back_run_->index[block_idx + 1].file_offset
                                 : back_run_->end_offset;
  if (block_end < block_start) {
    status_ =
        Status::Error(SqlState::INTERNAL_ERROR,
                      "SortedSpillFile: invalid sparse block offset range");
    return false;
  }

  const size_t block_bytes = static_cast<size_t>(block_end - block_start);
  back_block_buf_.resize(block_bytes);
  if (block_bytes > 0) {
    const Status read_st = io_detail::PreadAll(back_fd_, back_block_buf_.data(),
                                               block_bytes, block_start);
    if (!read_st.ok()) {
      status_ = read_st;
      return false;
    }
  }

  size_t pos = 0;
  while (pos < block_bytes) {
    if (block_bytes - pos < 8) {
      status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "SortedSpillFile: truncated record header in backward block");
      return false;
    }
    const uint32_t key_len =
        binary_codec::DecodeU32Le(back_block_buf_.data() + pos);
    const uint32_t val_len =
        binary_codec::DecodeU32Le(back_block_buf_.data() + pos + 4);
    pos += 8;

    const size_t payload_total =
        static_cast<size_t>(key_len) + static_cast<size_t>(val_len);
    if (payload_total > block_bytes - pos) {
      status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "SortedSpillFile: truncated record payload in backward block");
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

void SortedSpillFile::RunCursor::AdvanceBackward() {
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
      cur_key_.assign(reinterpret_cast<const char*>(back_block_buf_.data() +
                                                    rec.key_offset),
                      rec.key_len);
      cur_val_.assign(reinterpret_cast<const char*>(back_block_buf_.data() +
                                                    rec.val_offset),
                      rec.val_len);
      valid_ = true;
      return;
    }
  }
}

void SortedSpillFile::RunCursor::Next() {
  if (!Valid()) {
    return;
  }
  if (dir_ == ScanDirection::BACKWARD) {
    AdvanceBackward();
    return;
  }
  Advance();
}

void SortedSpillFile::RunCursor::Advance() {
  if (io_detail::PreadBufAtEof(reader_)) {
    valid_ = false;
    return;
  }

  uint8_t header[8];
  const Status hdr_st = io_detail::PreadBufReadExact(
      &reader_, header, sizeof(header), kIoBufferBytes);
  if (!hdr_st.ok()) {
    status_ = hdr_st;
    valid_ = false;
    return;
  }

  const uint32_t key_len = binary_codec::DecodeU32Le(header);
  const uint32_t val_len = binary_codec::DecodeU32Le(header + 4);

  cur_key_.resize(key_len);
  const Status key_st = io_detail::PreadBufReadExact(&reader_, cur_key_.data(),
                                                     key_len, kIoBufferBytes);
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
  const Status val_st = io_detail::PreadBufReadExact(&reader_, cur_val_.data(),
                                                     val_len, kIoBufferBytes);
  if (!val_st.ok()) {
    status_ = val_st;
    valid_ = false;
    return;
  }

  valid_ = true;
}

void SortedSpillFile::RunCursor::Seek(std::string_view target_key) {
  assert(dir_ == ScanDirection::FORWARD &&
         "RunCursor::Seek is only supported for FORWARD scans");
  if (!Valid() || dir_ != ScanDirection::FORWARD) {
    return;
  }
  if (target_key <= cur_key_) {
    return;  // Monotonic no-op
  }
  if (!end_key_.empty() && target_key >= end_key_) {
    valid_ = false;
    return;
  }
  if (fwd_run_ == nullptr || target_key > fwd_run_->max_key) {
    valid_ = false;
    return;  // O(1) fence skip
  }

  // Binary-search 64 KiB sparse block anchors for the last anchor whose
  // `first_key <= target_key`. Jump forward only when the anchor lies strictly
  // ahead of our current logical stream offset.
  if (!fwd_run_->index.empty()) {
    const auto it = std::upper_bound(
        fwd_run_->index.begin(), fwd_run_->index.end(), target_key,
        [](std::string_view target, const SparseIndexEntry& anchor) {
          return target < anchor.first_key;
        });
    if (it != fwd_run_->index.begin()) {
      const size_t anchor_idx =
          static_cast<size_t>(std::distance(fwd_run_->index.begin(), it)) - 1;
      const uint64_t anchor_offset = fwd_run_->index[anchor_idx].file_offset;
      const uint64_t buffered_unread =
          static_cast<uint64_t>(reader_.buf_len - reader_.buf_pos);
      const uint64_t stream_pos = reader_.next_file_offset - buffered_unread;

      if (anchor_offset > stream_pos) {
        if (anchor_offset < reader_.next_file_offset) {
          // Anchor already lives inside the buffered RAM window: zero syscalls.
          reader_.buf_pos += static_cast<size_t>(anchor_offset - stream_pos);
        } else {
          io_detail::PreadBufInit(&reader_, fwd_fd_, anchor_offset,
                                  fwd_run_->end_offset);
        }
      }
    }
  }

  valid_ = false;
  while (!io_detail::PreadBufAtEof(reader_)) {
    uint8_t header[8];
    const Status hdr_st = io_detail::PreadBufReadExact(
        &reader_, header, sizeof(header), kIoBufferBytes);
    if (!hdr_st.ok()) {
      status_ = hdr_st;
      return;
    }

    const uint32_t key_len = binary_codec::DecodeU32Le(header);
    const uint32_t val_len = binary_codec::DecodeU32Le(header + 4);

    cur_key_.resize(key_len);
    const Status key_st = io_detail::PreadBufReadExact(
        &reader_, cur_key_.data(), key_len, kIoBufferBytes);
    if (!key_st.ok()) {
      status_ = key_st;
      return;
    }

    if (cur_key_ < target_key) {
      const Status skip_st = io_detail::PreadBufSkip(&reader_, val_len);
      if (!skip_st.ok()) {
        status_ = skip_st;
        return;
      }
      continue;
    }

    if (!end_key_.empty() && cur_key_ >= end_key_) {
      valid_ = false;
      return;
    }

    cur_val_.resize(val_len);
    const Status val_st = io_detail::PreadBufReadExact(
        &reader_, cur_val_.data(), val_len, kIoBufferBytes);
    if (!val_st.ok()) {
      status_ = val_st;
      return;
    }

    valid_ = true;
    return;
  }
}

void SortedSpillFile::Reset() noexcept {
  const bool was_open = (fd_ >= 0);
  const uint64_t disk_bytes = total_disk_bytes_;
  io_detail::CloseAndUnlink(&fd_, &file_path_);
  if (was_open && engine_ != nullptr) {
    engine_->OnSortedFileClosed();
  }
  if (disk_bytes > 0u && engine_ != nullptr) {
    engine_->ReleaseDiskBytes(disk_bytes);
  }
  total_disk_bytes_ = 0;
  runs_.clear();
}

// =============================================================================
// SpillMergeCursor & UndoSpillLog
// =============================================================================

struct SpillMergeCursor::HeapLess {
  const SpillMergeCursor* cursor = nullptr;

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

SpillMergeCursor::SpillMergeCursor(const SortedSpillFile& file,
                                   MergeOrder order, std::string_view start_key,
                                   std::string_view end_key,
                                   MemorySource* mem_source, ScanDirection dir)
    : order_(order),
      dir_(dir),
      start_key_(start_key),
      end_key_(end_key),
      mem_source_(mem_source),
      mem_gen_(file.RunCount()) {
  if (!end_key_.empty() && start_key_ >= end_key_) {
    return;
  }

  const size_t run_count = file.RunCount();
  cursors_.reserve(run_count);
  for (size_t r = 0; r < run_count; ++r) {
    SortedSpillFile::RunCursor rc =
        file.NewRunCursor(r, start_key_, end_key_, dir_);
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

void SpillMergeCursor::Seek(std::string_view target_key) {
  assert(dir_ == ScanDirection::FORWARD &&
         "SpillMergeCursor::Seek is only supported for FORWARD scans");
  if (!Valid() || dir_ != ScanDirection::FORWARD) {
    return;
  }
  if (target_key <= Key()) {
    return;  // Monotonic no-op
  }
  if (!end_key_.empty() && target_key >= end_key_) {
    heap_.clear();
    return;
  }

  heap_.clear();
  for (size_t r = 0; r < cursors_.size(); ++r) {
    if (cursors_[r].Valid() && cursors_[r].Key() < target_key) {
      cursors_[r].Seek(target_key);
    }
    if (!cursors_[r].status().ok()) {
      status_ = cursors_[r].status();
      heap_.clear();
      return;
    }
    if (cursors_[r].Valid()) {
      heap_.push_back(r);
    }
  }

  if (mem_source_ != nullptr && mem_source_->Valid()) {
    if (mem_source_->Key() < target_key) {
      mem_source_->Seek(target_key);
    }
    if (mem_source_->Valid() &&
        (end_key_.empty() || mem_source_->Key() < end_key_)) {
      heap_.push_back(mem_gen_);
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

  SortedSpillFile::RunCursor& rc = cursors_[top];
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

UndoSpillLog::UndoSpillLog(std::string spill_dir, std::string file_prefix,
                           SpillEngine* engine)
    : spill_dir_(std::move(spill_dir)),
      file_prefix_(std::move(file_prefix)),
      engine_(engine) {}

UndoSpillLog::~UndoSpillLog() noexcept {
  Reset();
}

UndoSpillLog::UndoSpillLog(UndoSpillLog&& other) noexcept
    : spill_dir_(std::move(other.spill_dir_)),
      file_prefix_(std::move(other.file_prefix_)),
      file_path_(std::move(other.file_path_)),
      fd_(std::exchange(other.fd_, -1)),
      engine_(std::exchange(other.engine_, nullptr)),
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
  engine_ = std::exchange(other.engine_, nullptr);
  total_disk_bytes_ = std::exchange(other.total_disk_bytes_, 0);
  total_record_count_ = std::exchange(other.total_record_count_, 0);
  chunks_ = std::move(other.chunks_);
  return *this;
}

void UndoSpillLog::Configure(std::string spill_dir, std::string file_prefix,
                             SpillEngine* engine) noexcept {
  Reset();
  spill_dir_ = std::move(spill_dir);
  file_prefix_ = std::move(file_prefix);
  engine_ = engine;
}

Status UndoSpillLog::PushChunk(std::string_view serialized_chunk,
                               size_t record_count) {
  if (serialized_chunk.empty() && record_count == 0) {
    return Status::Ok();
  }

  if (!serialized_chunk.empty() && engine_ != nullptr) {
    if (Status qst = engine_->TryReserveDiskBytes(serialized_chunk.size());
        !qst.ok()) {
      return qst;
    }
    engine_->ThrottleWrite(serialized_chunk.size());
  }

  const bool opened_here = (fd_ < 0);
  if (opened_here) {
    const std::string& effective_dir =
        (!spill_dir_.empty() || engine_ == nullptr) ? spill_dir_
                                                    : engine_->spill_dir();
    const Status open_st = io_detail::OpenUniqueSpillFile(
        effective_dir, file_prefix_, &fd_, &file_path_);
    if (!open_st.ok()) {
      if (!serialized_chunk.empty() && engine_ != nullptr) {
        engine_->ReleaseDiskBytes(serialized_chunk.size());
      }
      return open_st;
    }
  }

  // Always write via positional `pwrite()` at `total_disk_bytes_` because
  // `PopChunk()` shrinks the file via `ftruncate()`, which on POSIX leaves the
  // kernel file-descriptor offset unchanged.
  if (!serialized_chunk.empty()) {
    const Status write_st =
        io_detail::PwriteAll(fd_, serialized_chunk.data(),
                             serialized_chunk.size(), total_disk_bytes_);
    if (!write_st.ok()) {
      if (engine_ != nullptr) {
        engine_->ReleaseDiskBytes(serialized_chunk.size());
      }
      if (opened_here) {
        Reset();
      } else {
        LogIfError(LogComp::STORAGE, LogLevel::WARN,
                   "spill_rollback_truncate_failed",
                   io_detail::FtruncateAll(fd_, total_disk_bytes_),
                   KV("offset", total_disk_bytes_));
      }
      return write_st;
    }
    if (engine_ != nullptr) {
      engine_->RecordSpillWrite(serialized_chunk.size(),
                                serialized_chunk.size());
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
        io_detail::PreadAll(fd_, out_chunk->data(), meta.byte_len, meta.offset);
    if (!read_st.ok()) {
      return read_st;
    }
  }

  Status trunc_st = io_detail::FtruncateAll(fd_, meta.offset);
  if (!trunc_st.ok()) {
    return trunc_st;
  }

  if (meta.byte_len > 0 && engine_ != nullptr) {
    engine_->ReleaseDiskBytes(meta.byte_len);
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
  const uint64_t disk_bytes = total_disk_bytes_;
  io_detail::CloseAndUnlink(&fd_, &file_path_);
  if (disk_bytes > 0u && engine_ != nullptr) {
    engine_->ReleaseDiskBytes(disk_bytes);
  }
  total_disk_bytes_ = 0;
  total_record_count_ = 0;
  chunks_.clear();
}

}  // namespace rocksql
