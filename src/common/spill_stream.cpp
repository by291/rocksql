// =============================================================================
// common/spill_stream.cpp — Framed Spill Streams & Partitioned Spill Writers
// =============================================================================
//
// Implements:
//   - `SpillStream` & `SpillStream::Reader`: 64 KiB `TrackedByteBuffer`-backed
//     framed sequential spill streams with multi-pass & range readers.
//   - `SpillBackingFile`: shared lazily opened backing file for parallel
//     partitioned spills.
//   - `SpillPartitionHandle` & `PartitionedSpillWriter`: multi-partition hash/
//     sort spill writers with bounded scratch buffers and frame compression.
// =============================================================================

#include "common/spill_engine.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/logging.hpp"
#include "common/spill_internal.hpp"

namespace rocksql {

// =============================================================================
// SpillStream
// =============================================================================

SpillStream::SpillStream(std::string spill_dir, std::string file_prefix,
                         SpillCompressionCodec codec, SpillEngine* engine,
                         OperatorMemoryPool* mem_pool)
    : spill_dir_(std::move(spill_dir)),
      file_prefix_(std::move(file_prefix)),
      codec_(codec),
      engine_(engine),
      mem_pool_(mem_pool),
      write_buf_(mem_pool),
      comp_buf_(mem_pool) {}

SpillStream::SpillStream(std::string spill_dir, std::string file_prefix,
                         bool enable_compression, SpillEngine* engine,
                         OperatorMemoryPool* mem_pool)
    : SpillStream(std::move(spill_dir), std::move(file_prefix),
                  enable_compression ? SpillCompressionCodec::LZ4
                                     : SpillCompressionCodec::NONE,
                  engine, mem_pool) {}

SpillStream::~SpillStream() noexcept { Reset(); }

SpillStream::SpillStream(SpillStream&& other) noexcept
    : spill_dir_(std::move(other.spill_dir_)),
      file_prefix_(std::move(other.file_prefix_)),
      file_path_(std::move(other.file_path_)),
      fd_(std::exchange(other.fd_, -1)),
      codec_(other.codec_),
      engine_(std::exchange(other.engine_, nullptr)),
      mem_pool_(std::exchange(other.mem_pool_, nullptr)),
      flushed_disk_bytes_(std::exchange(other.flushed_disk_bytes_, 0)),
      logical_uncompressed_bytes_(
          std::exchange(other.logical_uncompressed_bytes_, 0)),
      record_count_(std::exchange(other.record_count_, 0)),
      write_buf_(std::move(other.write_buf_)),
      comp_buf_(std::move(other.comp_buf_)),
      write_buf_len_(std::exchange(other.write_buf_len_, 0)) {}

SpillStream& SpillStream::operator=(SpillStream&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  spill_dir_ = std::move(other.spill_dir_);
  file_prefix_ = std::move(other.file_prefix_);
  file_path_ = std::move(other.file_path_);
  fd_ = std::exchange(other.fd_, -1);
  codec_ = other.codec_;
  engine_ = std::exchange(other.engine_, nullptr);
  mem_pool_ = std::exchange(other.mem_pool_, nullptr);
  flushed_disk_bytes_ = std::exchange(other.flushed_disk_bytes_, 0);
  logical_uncompressed_bytes_ =
      std::exchange(other.logical_uncompressed_bytes_, 0);
  record_count_ = std::exchange(other.record_count_, 0);
  write_buf_ = std::move(other.write_buf_);
  comp_buf_ = std::move(other.comp_buf_);
  write_buf_len_ = std::exchange(other.write_buf_len_, 0);
  return *this;
}

void SpillStream::Configure(std::string spill_dir, std::string file_prefix,
                            SpillCompressionCodec codec, SpillEngine* engine,
                            OperatorMemoryPool* mem_pool) noexcept {
  Reset();
  spill_dir_ = std::move(spill_dir);
  file_prefix_ = std::move(file_prefix);
  codec_ = codec;
  engine_ = engine;
  mem_pool_ = mem_pool;
  write_buf_ = TrackedByteBuffer(mem_pool_);
  comp_buf_ = TrackedByteBuffer(mem_pool_);
}

void SpillStream::Configure(std::string spill_dir, std::string file_prefix,
                            bool enable_compression, SpillEngine* engine,
                            OperatorMemoryPool* mem_pool) noexcept {
  Configure(std::move(spill_dir), std::move(file_prefix),
            enable_compression ? SpillCompressionCodec::LZ4
                               : SpillCompressionCodec::NONE,
            engine, mem_pool);
}

Status SpillStream::WritePreframedBlock(uint8_t* raw_with_9b_prefix,
                                        size_t raw_len) {
  if (raw_len == 0u) {
    return Status::Ok();
  }

  if (fd_ < 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpillStream::WritePreframedBlock called without open fd");
  }

  if (raw_len > kMaxFrameRawBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpillStream frame exceeds maximum raw block size");
  }

  // Ensure any oversized `comp_buf_` expansion is trimmed immediately after
  // writing (or on error) so one large record cannot pin huge scratch memory.
  constexpr size_t kCompNormalCap = kFrameHeaderBytes + kIoBufferBytes;
  struct CompBufTrimGuard {
    TrackedByteBuffer* buf;
    size_t normal_cap;
    ~CompBufTrimGuard() noexcept { spill_detail::TrimOversizedCompBuffer(buf, normal_cap); }
  } trim_guard{&comp_buf_, kCompNormalCap};

  const uint8_t* framed_ptr = nullptr;
  uint32_t frame_disk_bytes = 0;
  if (Status enc_st = spill_detail::EncodePreframedBlock(raw_with_9b_prefix, raw_len, codec_,
                                           &comp_buf_, &framed_ptr,
                                           &frame_disk_bytes);
      !enc_st.ok()) {
    return enc_st;
  }

  if (engine_ != nullptr) {
    if (Status qst = engine_->TryReserveDiskBytes(frame_disk_bytes);
        !qst.ok()) {
      return qst;
    }
    engine_->ThrottleWrite(frame_disk_bytes);
  }

  // Emit the 9-byte header + payload in ONE positional `pwrite()`. Roll back
  // file length and quota reservation cleanly on I/O failure.
  const uint64_t start_offset = flushed_disk_bytes_;
  if (const Status st =
          io_detail::PwriteAll(fd_, framed_ptr, frame_disk_bytes, start_offset);
      !st.ok()) {
    LogIfError(LogComp::STORAGE, LogLevel::WARN, "spill_rollback_truncate_failed",
               io_detail::FtruncateAll(fd_, start_offset),
               KV("offset", start_offset));
    if (engine_ != nullptr) {
      engine_->ReleaseDiskBytes(frame_disk_bytes);
    }
    return st;
  }

  flushed_disk_bytes_ = start_offset + frame_disk_bytes;
  logical_uncompressed_bytes_ += static_cast<uint64_t>(raw_len);
  if (engine_ != nullptr) {
    engine_->RecordSpillWrite(frame_disk_bytes,
                              static_cast<uint64_t>(raw_len));
  }
  if (mem_pool_ != nullptr) {
    if (const auto& qpool = mem_pool_->QueryPool(); qpool != nullptr) {
      qpool->MarkSpilled();
    }
  }
  return Status::Ok();
}

Status SpillStream::AppendRecord(std::string_view payload) {
  if (payload.size() > kMaxFrameRawBytes - 4u) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpillStream record exceeds maximum frame raw byte limit");
  }

  // Keep eager file creation on the first `AppendRecord()` call so
  // `file_path()` is populated immediately after appending.
  if (fd_ < 0) {
    const std::string& effective_dir =
        (!spill_dir_.empty() || engine_ == nullptr) ? spill_dir_
                                                    : engine_->spill_dir();
    if (Status open_st = io_detail::OpenUniqueSpillFile(
            effective_dir, file_prefix_, &fd_, &file_path_);
        !open_st.ok()) {
      return open_st;
    }
    if (engine_ != nullptr) {
      engine_->OnStreamFileOpened();
    }
  }

  uint8_t header[4];
  binary_codec::EncodeU32Le(static_cast<uint32_t>(payload.size()), header);

  const size_t rec_size = sizeof(header) + payload.size();
  if (rec_size > kIoBufferBytes) {
    if (Status st = FlushBufferedBlock(); !st.ok()) {
      return st;
    }

    TrackedByteBuffer oversized_raw(mem_pool_);
    if (Status res_st = oversized_raw.Reserve(kFrameHeaderBytes + rec_size,
                                              /*force=*/true);
        !res_st.ok()) {
      return res_st;
    }
    uint8_t* dst = oversized_raw.data() + kFrameHeaderBytes;
    std::memcpy(dst, header, sizeof(header));
    if (!payload.empty()) {
      std::memcpy(dst + sizeof(header), payload.data(), payload.size());
    }

    if (Status st = WritePreframedBlock(oversized_raw.data(), rec_size);
        !st.ok()) {
      return st;
    }

    ++record_count_;
    return Status::Ok();
  }

  constexpr size_t kWriteBufCap = kFrameHeaderBytes + kIoBufferBytes;
  if (write_buf_.capacity() < kWriteBufCap) {
    if (Status res_st = write_buf_.Reserve(kWriteBufCap, /*force=*/true);
        !res_st.ok()) {
      return res_st;
    }
  }

  if (write_buf_len_ + rec_size > kIoBufferBytes) {
    if (Status st = FlushBufferedBlock(); !st.ok()) {
      return st;
    }
  }

  uint8_t* dst = write_buf_.data() + kFrameHeaderBytes + write_buf_len_;
  std::memcpy(dst, header, sizeof(header));
  write_buf_len_ += sizeof(header);
  if (!payload.empty()) {
    std::memcpy(dst + sizeof(header), payload.data(), payload.size());
    write_buf_len_ += payload.size();
  }
  ++record_count_;
  return Status::Ok();
}

Status SpillStream::FlushBufferedBlock() {
  if (write_buf_len_ == 0u) {
    return Status::Ok();
  }

  if (Status st = WritePreframedBlock(write_buf_.data(), write_buf_len_);
      !st.ok()) {
    return st;
  }

  write_buf_len_ = 0;
  return Status::Ok();
}

Status SpillStream::Flush() { return FlushBufferedBlock(); }

void SpillStream::ReleaseWriteBuffer() noexcept {
  if (write_buf_len_ == 0u) {
    write_buf_.Reset();
    comp_buf_.Reset();
  }
}

SpillStream::Reader SpillStream::NewReader() {
  Reader reader(mem_pool_);
  if (Status flush_st = Flush(); !flush_st.ok()) {
    reader.status_ = flush_st;
    return reader;
  }

  if (flushed_disk_bytes_ == 0 || fd_ < 0) {
    return reader;
  }

  io_detail::PreadBufInit(&reader.reader_, fd_, 0, flushed_disk_bytes_);
  reader.Advance();
  return reader;
}

SpillStream::Reader SpillStream::NewRangeReader(uint64_t start_offset,
                                                uint64_t end_offset) {
  Reader reader(mem_pool_);
  if (Status flush_st = Flush(); !flush_st.ok()) {
    reader.status_ = flush_st;
    return reader;
  }

  if (start_offset > end_offset || end_offset > flushed_disk_bytes_) {
    reader.status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpillStream::NewRangeReader invalid range [{}, {}) for file size {}",
        start_offset, end_offset, flushed_disk_bytes_);
    return reader;
  }

  if (start_offset == end_offset) {
    return reader;
  }

  if (fd_ < 0) {
    reader.status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpillStream::NewRangeReader called without open fd");
    return reader;
  }

  io_detail::PreadBufInit(&reader.reader_, fd_, start_offset, end_offset);
  reader.Advance();
  return reader;
}

void SpillStream::RebindMemPool(OperatorMemoryPool* new_pool) noexcept {
  mem_pool_ = new_pool;
  write_buf_.RebindPool(new_pool);
  comp_buf_.RebindPool(new_pool);
}

void SpillStream::Reader::Reset() noexcept {
  reader_.buf.Reset();
  compressed_buf_.Reset();
  frame_buf_.Reset();
  frame_pos_ = 0;
  frame_len_ = 0;
  cur_payload_.clear();
  valid_ = false;
}

void SpillStream::Reader::Next() {
  if (!Valid()) {
    return;
  }
  Advance();
}

bool SpillStream::Reader::LoadNextFrame() {
  if (io_detail::PreadBufAtEof(reader_)) {
    valid_ = false;
    return false;
  }

  uint8_t frame_hdr[kFrameHeaderBytes];
  if (Status hdr_st = io_detail::PreadBufReadExact(
          &reader_, frame_hdr, kFrameHeaderBytes, kIoBufferBytes,
          /*force_mem=*/true);
      !hdr_st.ok()) {
    status_ = hdr_st;
    valid_ = false;
    return false;
  }

  const uint8_t flags = frame_hdr[0];
  const uint32_t raw_len = binary_codec::DecodeU32Le(frame_hdr + 1);
  const uint32_t stored_len = binary_codec::DecodeU32Le(frame_hdr + 5);

  if (flags != kFrameFlagRaw && flags != kFrameFlagLz4 &&
      flags != kFrameFlagZstd) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill frame: unknown compression flag {}", flags);
    valid_ = false;
    return false;
  }

  if (raw_len == 0 || static_cast<size_t>(raw_len) > kMaxFrameRawBytes) {
    status_ = Status::Errorf(SqlState::INTERNAL_ERROR,
                             "corrupted spill frame: invalid raw length {}",
                             raw_len);
    valid_ = false;
    return false;
  }

  const uint64_t remaining = io_detail::PreadBufRemaining(reader_);
  if (static_cast<uint64_t>(stored_len) > remaining) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "truncated spill frame: stored length {} exceeds remaining {} bytes",
        stored_len, remaining);
    valid_ = false;
    return false;
  }

  if (Status res_st = frame_buf_.Reserve(raw_len, /*force=*/true);
      !res_st.ok()) {
    status_ = res_st;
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

    if (Status body_st = io_detail::PreadBufReadExact(
            &reader_, frame_buf_.data(), raw_len, kIoBufferBytes,
            /*force_mem=*/true);
        !body_st.ok()) {
      status_ = body_st;
      valid_ = false;
      return false;
    }
  } else {
    if (stored_len == 0 || stored_len >= raw_len) {
      status_ = Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted compressed spill frame: invalid stored_len {} for "
          "raw_len {}",
          stored_len, raw_len);
      valid_ = false;
      return false;
    }

    if (Status c_st = compressed_buf_.Reserve(stored_len, /*force=*/true);
        !c_st.ok()) {
      status_ = c_st;
      valid_ = false;
      return false;
    }
    if (Status body_st = io_detail::PreadBufReadExact(
            &reader_, compressed_buf_.data(), stored_len, kIoBufferBytes,
            /*force_mem=*/true);
        !body_st.ok()) {
      status_ = body_st;
      valid_ = false;
      return false;
    }

    if (Status dec_st = spill_detail::DecompressBlockPayload(flags, compressed_buf_.data(),
                                               stored_len, frame_buf_.data(),
                                               raw_len);
        !dec_st.ok()) {
      status_ = dec_st;
      valid_ = false;
      return false;
    }
  }

  frame_pos_ = 0;
  frame_len_ = raw_len;
  return true;
}

void SpillStream::Reader::Advance() {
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

  const uint32_t payload_len =
      binary_codec::DecodeU32Le(frame_buf_.data() + frame_pos_);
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

void SpillStream::Reset() noexcept {
  const bool was_open = (fd_ >= 0);
  const uint64_t disk_bytes = flushed_disk_bytes_;
  io_detail::CloseAndUnlink(&fd_, &file_path_);
  if (was_open && engine_ != nullptr) {
    engine_->OnStreamFileClosed();
  }
  if (disk_bytes > 0 && engine_ != nullptr) {
    engine_->ReleaseDiskBytes(disk_bytes);
  }
  flushed_disk_bytes_ = 0;
  logical_uncompressed_bytes_ = 0;
  record_count_ = 0;
  write_buf_.Reset();
  comp_buf_.Reset();
  write_buf_len_ = 0;
}

// =============================================================================
// SpillBackingFile
// =============================================================================

SpillBackingFile::SpillBackingFile(std::string spill_dir,
                                   std::string file_prefix, SpillEngine* engine)
    : spill_dir_(std::move(spill_dir)),
      file_prefix_(std::move(file_prefix)),
      engine_(engine) {}

SpillBackingFile::~SpillBackingFile() noexcept {
  int fd = fd_.exchange(-1, std::memory_order_acq_rel);
  io_detail::CloseAndUnlink(&fd, &file_path_);
  if (engine_ != nullptr) {
    if (opened_) {
      engine_->OnStreamFileClosed();
    }
    const uint64_t bytes = total_disk_bytes_.load(std::memory_order_relaxed);
    if (bytes > 0u) {
      engine_->ReleaseDiskBytes(bytes);
    }
  }
}

Status SpillBackingFile::AppendPreframedBlock(const uint8_t* framed_data,
                                              uint32_t frame_disk_bytes,
                                              uint32_t raw_bytes,
                                              OperatorMemoryPool* mem_pool,
                                              SpillBlockExtent* out_extent) {
  if (framed_data == nullptr || out_extent == nullptr ||
      frame_disk_bytes < SpillStream::kFrameHeaderBytes || raw_bytes == 0u ||
      static_cast<size_t>(raw_bytes) > SpillStream::kMaxFrameRawBytes) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpillBackingFile::AppendPreframedBlock received invalid arguments");
  }

  // Reserve disk quota and apply write throttling BEFORE acquiring `write_mu_`
  // so sibling partition threads never stall behind another thread's sleep.
  if (engine_ != nullptr) {
    if (Status qst = engine_->TryReserveDiskBytes(frame_disk_bytes);
        !qst.ok()) {
      return qst;
    }
    engine_->ThrottleWrite(frame_disk_bytes);
  }

  uint64_t start_offset = 0;
  {
    std::lock_guard<std::mutex> lk(write_mu_);
    if (!opened_) {
      const std::string& effective_dir =
          (!spill_dir_.empty() || engine_ == nullptr) ? spill_dir_
                                                      : engine_->spill_dir();
      int opened_fd = -1;
      std::string opened_path;
      if (Status open_st = io_detail::OpenUniqueSpillFile(
              effective_dir, file_prefix_, &opened_fd, &opened_path);
          !open_st.ok()) {
        if (engine_ != nullptr) {
          engine_->ReleaseDiskBytes(frame_disk_bytes);
        }
        return open_st;
      }

      file_path_ = std::move(opened_path);
      fd_.store(opened_fd, std::memory_order_release);
      opened_ = true;
      if (engine_ != nullptr) {
        engine_->OnStreamFileOpened();
      }
    }

    const int local_fd = fd_.load(std::memory_order_relaxed);
    start_offset = next_offset_;
    if (Status write_st = io_detail::PwriteAll(local_fd, framed_data,
                                               frame_disk_bytes, start_offset);
        !write_st.ok()) {
      LogIfError(LogComp::STORAGE, LogLevel::WARN,
                 "spill_rollback_truncate_failed",
                 io_detail::FtruncateAll(local_fd, start_offset),
                 KV("offset", start_offset));
      if (engine_ != nullptr) {
        engine_->ReleaseDiskBytes(frame_disk_bytes);
      }
      // Note: `opened_` intentionally stays `true` so `~SpillBackingFile()`
      // closes/unlinks `fd_` and calls `OnStreamFileClosed()` symmetrically.
      return write_st;
    }

    next_offset_ = start_offset + frame_disk_bytes;
    total_disk_bytes_.fetch_add(frame_disk_bytes, std::memory_order_relaxed);
  }

  if (engine_ != nullptr) {
    engine_->RecordSpillWrite(frame_disk_bytes, raw_bytes);
  }
  if (mem_pool != nullptr) {
    if (const auto& qpool = mem_pool->QueryPool(); qpool != nullptr) {
      qpool->MarkSpilled();
    }
  }

  *out_extent = SpillBlockExtent{
      .offset = start_offset,
      .disk_bytes = frame_disk_bytes,
      .raw_bytes = raw_bytes,
  };
  return Status::Ok();
}

std::string SpillBackingFile::file_path() const {
  std::lock_guard<std::mutex> lk(write_mu_);
  return file_path_;
}

// =============================================================================
// SpillPartitionHandle & SpillPartitionHandle::Reader
// =============================================================================

SpillPartitionHandle::Reader::Reader(Reader&& other) noexcept
    : segments_(std::move(other.segments_)),
      seg_idx_(std::exchange(other.seg_idx_, 0)),
      ext_idx_(std::exchange(other.ext_idx_, 0)),
      compressed_buf_(std::move(other.compressed_buf_)),
      frame_buf_(std::move(other.frame_buf_)),
      using_raw_buf_(std::exchange(other.using_raw_buf_, false)),
      frame_pos_(std::exchange(other.frame_pos_, 0)),
      frame_len_(std::exchange(other.frame_len_, 0)),
      cur_payload_(std::move(other.cur_payload_)),
      status_(std::move(other.status_)),
      valid_(std::exchange(other.valid_, false)) {}

SpillPartitionHandle::Reader& SpillPartitionHandle::Reader::operator=(
    Reader&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  segments_ = std::move(other.segments_);
  seg_idx_ = std::exchange(other.seg_idx_, 0);
  ext_idx_ = std::exchange(other.ext_idx_, 0);
  compressed_buf_ = std::move(other.compressed_buf_);
  frame_buf_ = std::move(other.frame_buf_);
  using_raw_buf_ = std::exchange(other.using_raw_buf_, false);
  frame_pos_ = std::exchange(other.frame_pos_, 0);
  frame_len_ = std::exchange(other.frame_len_, 0);
  cur_payload_ = std::move(other.cur_payload_);
  status_ = std::move(other.status_);
  valid_ = std::exchange(other.valid_, false);
  return *this;
}

void SpillPartitionHandle::Reader::Start(std::vector<Segment> segments) {
  segments_ = std::move(segments);
  seg_idx_ = 0;
  ext_idx_ = 0;
  using_raw_buf_ = false;
  frame_pos_ = 0;
  frame_len_ = 0;
  cur_payload_.clear();
  status_ = Status::Ok();
  valid_ = false;
  if (!segments_.empty()) {
    Advance();
  }
}

void SpillPartitionHandle::Reader::Reset() noexcept {
  segments_.clear();
  seg_idx_ = 0;
  ext_idx_ = 0;
  compressed_buf_.Reset();
  frame_buf_.Reset();
  using_raw_buf_ = false;
  frame_pos_ = 0;
  frame_len_ = 0;
  cur_payload_.clear();
  valid_ = false;
}

void SpillPartitionHandle::Reader::Next() {
  if (!Valid()) {
    return;
  }
  Advance();
}

bool SpillPartitionHandle::Reader::LoadNextExtent() {
  while (seg_idx_ < segments_.size() &&
         ext_idx_ >= segments_[seg_idx_].extents.size()) {
    ++seg_idx_;
    ext_idx_ = 0;
  }

  if (seg_idx_ >= segments_.size()) {
    valid_ = false;
    return false;
  }

  const Segment& seg = segments_[seg_idx_];
  const SpillBlockExtent& ext = seg.extents[ext_idx_++];

  if (seg.file == nullptr) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpillPartitionHandle::Reader missing backing file");
    valid_ = false;
    return false;
  }

  const int fd = seg.file->fd();
  if (fd < 0) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpillPartitionHandle::Reader backing file is not open");
    valid_ = false;
    return false;
  }

  // Validate extent header bounds BEFORE allocating `compressed_buf_` so a
  // corrupted extent cannot trigger an unbounded buffer reservation.
  if (ext.disk_bytes < SpillStream::kFrameHeaderBytes) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill extent: disk_bytes {} < frame header size {}",
        ext.disk_bytes, SpillStream::kFrameHeaderBytes);
    valid_ = false;
    return false;
  }

  if (ext.raw_bytes == 0u ||
      static_cast<size_t>(ext.raw_bytes) > SpillStream::kMaxFrameRawBytes) {
    status_ = Status::Errorf(SqlState::INTERNAL_ERROR,
                             "corrupted spill extent: invalid raw_bytes {}",
                             ext.raw_bytes);
    valid_ = false;
    return false;
  }

  if (static_cast<size_t>(ext.disk_bytes) >
      SpillStream::kFrameHeaderBytes + static_cast<size_t>(ext.raw_bytes)) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill extent: disk_bytes {} exceeds header + raw_bytes {}",
        ext.disk_bytes,
        SpillStream::kFrameHeaderBytes + static_cast<size_t>(ext.raw_bytes));
    valid_ = false;
    return false;
  }

  if (Status c_st = compressed_buf_.Reserve(ext.disk_bytes, /*force=*/true);
      !c_st.ok()) {
    status_ = c_st;
    valid_ = false;
    return false;
  }

  // Read the full framed extent (9-byte header + stored payload) in ONE
  // positional `pread()` without touching sibling partitions' extents.
  if (Status read_st = io_detail::PreadAll(fd, compressed_buf_.data(),
                                           ext.disk_bytes, ext.offset);
      !read_st.ok()) {
    status_ = read_st;
    valid_ = false;
    return false;
  }

  const uint8_t* hdr = compressed_buf_.data();
  const uint8_t flags = hdr[0];
  const uint32_t raw_len = binary_codec::DecodeU32Le(hdr + 1);
  const uint32_t stored_len = binary_codec::DecodeU32Le(hdr + 5);

  if (flags != SpillStream::kFrameFlagRaw &&
      flags != SpillStream::kFrameFlagLz4 &&
      flags != SpillStream::kFrameFlagZstd) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill frame: unknown compression flag {}", flags);
    valid_ = false;
    return false;
  }

  if (raw_len == 0u ||
      static_cast<size_t>(raw_len) > SpillStream::kMaxFrameRawBytes ||
      raw_len != ext.raw_bytes) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill frame: header raw_len {} != extent raw_bytes {}",
        raw_len, ext.raw_bytes);
    valid_ = false;
    return false;
  }

  const uint32_t expected_stored_len =
      ext.disk_bytes - static_cast<uint32_t>(SpillStream::kFrameHeaderBytes);
  if (stored_len != expected_stored_len) {
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill frame: header stored_len {} != extent payload {}",
        stored_len, expected_stored_len);
    valid_ = false;
    return false;
  }

  if (flags == SpillStream::kFrameFlagRaw) {
    if (stored_len != raw_len) {
      status_ = Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted raw spill frame: stored_len {} != raw_len {}", stored_len,
          raw_len);
      valid_ = false;
      return false;
    }
    // Zero-copy raw path: `Advance()` reads directly out of `compressed_buf_`
    // starting at offset `kFrameHeaderBytes`.
    using_raw_buf_ = true;
  } else {
    if (stored_len == 0u || stored_len >= raw_len) {
      status_ = Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted compressed spill frame: invalid stored_len {} for "
          "raw_len {}",
          stored_len, raw_len);
      valid_ = false;
      return false;
    }

    if (Status f_st = frame_buf_.Reserve(raw_len, /*force=*/true);
        !f_st.ok()) {
      status_ = f_st;
      valid_ = false;
      return false;
    }

    if (Status dec_st = spill_detail::DecompressBlockPayload(
            flags, compressed_buf_.data() + SpillStream::kFrameHeaderBytes,
            stored_len, frame_buf_.data(), raw_len);
        !dec_st.ok()) {
      status_ = dec_st;
      valid_ = false;
      return false;
    }
    using_raw_buf_ = false;
  }

  frame_pos_ = 0;
  frame_len_ = raw_len;
  return true;
}

void SpillPartitionHandle::Reader::Advance() {
  if (frame_pos_ == frame_len_) {
    if (!LoadNextExtent()) {
      return;
    }
  }

  // Compute active payload base dynamically so move construction and move
  // assignment never invalidate cached interior pointers.
  const uint8_t* frame_base =
      using_raw_buf_
          ? (compressed_buf_.data() + SpillStream::kFrameHeaderBytes)
          : frame_buf_.data();

  if (frame_len_ - frame_pos_ < 4u) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "truncated spill record header inside decompressed frame");
    valid_ = false;
    return;
  }

  const uint32_t payload_len =
      binary_codec::DecodeU32Le(frame_base + frame_pos_);
  frame_pos_ += 4u;

  if (static_cast<size_t>(payload_len) > frame_len_ - frame_pos_) {
    status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "truncated spill record payload inside decompressed frame");
    valid_ = false;
    return;
  }

  cur_payload_.assign(reinterpret_cast<const char*>(frame_base + frame_pos_),
                      payload_len);
  frame_pos_ += payload_len;
  valid_ = true;
}

SpillPartitionHandle::SpillPartitionHandle(
    std::shared_ptr<SpillBackingFile> file,
    std::vector<SpillBlockExtent> extents, size_t record_count,
    uint64_t total_disk_bytes, uint64_t total_uncompressed_bytes) noexcept
    : record_count_(record_count),
      total_disk_bytes_(total_disk_bytes),
      total_uncompressed_bytes_(total_uncompressed_bytes) {
  if (file != nullptr && !extents.empty()) {
    segments_.push_back(Segment{std::move(file), std::move(extents)});
  }
}

SpillPartitionHandle::SpillPartitionHandle(
    SpillPartitionHandle&& other) noexcept
    : segments_(std::move(other.segments_)),
      record_count_(std::exchange(other.record_count_, 0)),
      total_disk_bytes_(std::exchange(other.total_disk_bytes_, 0)),
      total_uncompressed_bytes_(
          std::exchange(other.total_uncompressed_bytes_, 0)) {}

SpillPartitionHandle& SpillPartitionHandle::operator=(
    SpillPartitionHandle&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  segments_ = std::move(other.segments_);
  record_count_ = std::exchange(other.record_count_, 0);
  total_disk_bytes_ = std::exchange(other.total_disk_bytes_, 0);
  total_uncompressed_bytes_ =
      std::exchange(other.total_uncompressed_bytes_, 0);
  return *this;
}

void SpillPartitionHandle::Append(SpillPartitionHandle&& other) noexcept {
  if (this == &other) {
    return;
  }
  if (other.record_count_ == 0u) {
    other.Reset();
    return;
  }

  for (Segment& seg : other.segments_) {
    if (seg.file == nullptr || seg.extents.empty()) {
      continue;
    }
    if (!segments_.empty() && segments_.back().file == seg.file) {
      auto& dst = segments_.back().extents;
      dst.reserve(dst.size() + seg.extents.size());
      dst.insert(dst.end(), seg.extents.begin(), seg.extents.end());
    } else {
      segments_.push_back(std::move(seg));
    }
  }

  record_count_ += other.record_count_;
  total_disk_bytes_ += other.total_disk_bytes_;
  total_uncompressed_bytes_ += other.total_uncompressed_bytes_;
  other.Reset();
}

SpillPartitionHandle::Reader SpillPartitionHandle::NewReader(
    OperatorMemoryPool* mem_pool) const {
  Reader reader(mem_pool);
  if (segments_.empty()) {
    return reader;
  }
  reader.Start(segments_);
  return reader;
}

void SpillPartitionHandle::Reset() noexcept {
  segments_.clear();
  record_count_ = 0;
  total_disk_bytes_ = 0;
  total_uncompressed_bytes_ = 0;
}

// =============================================================================
// PartitionedSpillWriter
// =============================================================================

PartitionedSpillWriter::PartitionedSpillWriter(
    PartitionedSpillWriter&& other) noexcept
    : file_(std::move(other.file_)),
      codec_(other.codec_),
      engine_(std::exchange(other.engine_, nullptr)),
      mem_pool_(std::exchange(other.mem_pool_, nullptr)),
      part_buf_bytes_(
          std::exchange(other.part_buf_bytes_, kDefaultPartitionBufferBytes)),
      parts_(std::move(other.parts_)) {}

PartitionedSpillWriter& PartitionedSpillWriter::operator=(
    PartitionedSpillWriter&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  file_ = std::move(other.file_);
  codec_ = other.codec_;
  engine_ = std::exchange(other.engine_, nullptr);
  mem_pool_ = std::exchange(other.mem_pool_, nullptr);
  part_buf_bytes_ =
      std::exchange(other.part_buf_bytes_, kDefaultPartitionBufferBytes);
  parts_ = std::move(other.parts_);
  return *this;
}

void PartitionedSpillWriter::Init(size_t num_partitions, std::string spill_dir,
                                  std::string file_prefix,
                                  SpillCompressionCodec codec,
                                  SpillEngine* engine,
                                  OperatorMemoryPool* mem_pool,
                                  std::shared_ptr<SpillBackingFile> shared_file,
                                  size_t part_buf_bytes) {
  Reset();

  codec_ = codec;
  mem_pool_ = mem_pool;
  part_buf_bytes_ = (part_buf_bytes == 0u)
                        ? kDefaultPartitionBufferBytes
                        : std::min(part_buf_bytes,
                                   SpillStream::kMaxFrameRawBytes);

  if (shared_file != nullptr) {
    file_ = std::move(shared_file);
  } else if (num_partitions > 0u) {
    file_ = std::make_shared<SpillBackingFile>(std::move(spill_dir),
                                               std::move(file_prefix), engine);
  }
  engine_ = (engine != nullptr) ? engine
                                : (file_ != nullptr ? file_->engine() : nullptr);

  parts_.reserve(num_partitions);
  for (size_t i = 0; i < num_partitions; ++i) {
    parts_.emplace_back(mem_pool_);
  }
}

Status PartitionedSpillWriter::FlushPreframedSlot(PartitionSlot& slot,
                                                  uint8_t* raw_with_9b_prefix,
                                                  size_t raw_len) {
  if (raw_len == 0u) {
    return Status::Ok();
  }
  if (file_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PartitionedSpillWriter missing backing file");
  }

  const size_t comp_normal_cap =
      SpillStream::kFrameHeaderBytes + part_buf_bytes_;
  struct CompBufTrimGuard {
    TrackedByteBuffer* buf;
    size_t normal_cap;
    ~CompBufTrimGuard() noexcept { spill_detail::TrimOversizedCompBuffer(buf, normal_cap); }
  } trim_guard{&slot.comp_buf, comp_normal_cap};

  const uint8_t* framed_ptr = nullptr;
  uint32_t frame_disk_bytes = 0;
  if (Status enc_st = spill_detail::EncodePreframedBlock(raw_with_9b_prefix, raw_len, codec_,
                                           &slot.comp_buf, &framed_ptr,
                                           &frame_disk_bytes);
      !enc_st.ok()) {
    return enc_st;
  }

  SpillBlockExtent extent;
  if (Status app_st = file_->AppendPreframedBlock(
          framed_ptr, frame_disk_bytes, static_cast<uint32_t>(raw_len),
          mem_pool_, &extent);
      !app_st.ok()) {
    return app_st;
  }

  slot.extents.push_back(extent);
  slot.total_disk_bytes += extent.disk_bytes;
  slot.total_uncompressed_bytes += extent.raw_bytes;
  return Status::Ok();
}

Status PartitionedSpillWriter::AppendRecord(size_t part_idx,
                                            std::string_view payload) {
  if (part_idx >= parts_.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PartitionedSpillWriter partition index {} out of range "
        "(num_partitions={})",
        part_idx, parts_.size());
  }
  if (payload.size() > SpillStream::kMaxFrameRawBytes - 4u) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionedSpillWriter record exceeds maximum frame raw byte limit");
  }
  if (file_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PartitionedSpillWriter is not initialized");
  }

  uint8_t header[4];
  binary_codec::EncodeU32Le(static_cast<uint32_t>(payload.size()), header);

  const size_t rec_size = sizeof(header) + payload.size();
  PartitionSlot& slot = parts_[part_idx];

  if (rec_size > part_buf_bytes_) {
    if (Status st = FlushPartition(part_idx); !st.ok()) {
      return st;
    }

    TrackedByteBuffer oversized_raw(mem_pool_);
    if (Status res_st = oversized_raw.Reserve(
            SpillStream::kFrameHeaderBytes + rec_size, /*force=*/true);
        !res_st.ok()) {
      return res_st;
    }
    uint8_t* dst = oversized_raw.data() + SpillStream::kFrameHeaderBytes;
    std::memcpy(dst, header, sizeof(header));
    if (!payload.empty()) {
      std::memcpy(dst + sizeof(header), payload.data(), payload.size());
    }

    if (Status st = FlushPreframedSlot(slot, oversized_raw.data(), rec_size);
        !st.ok()) {
      return st;
    }

    ++slot.record_count;
    return Status::Ok();
  }

  const size_t write_buf_cap = SpillStream::kFrameHeaderBytes + part_buf_bytes_;
  if (slot.write_buf.capacity() < write_buf_cap) {
    if (Status res_st = slot.write_buf.Reserve(write_buf_cap, /*force=*/true);
        !res_st.ok()) {
      return res_st;
    }
  }

  if (slot.write_buf_len + rec_size > part_buf_bytes_) {
    if (Status st = FlushPartition(part_idx); !st.ok()) {
      return st;
    }
  }

  uint8_t* dst = slot.write_buf.data() + SpillStream::kFrameHeaderBytes +
                 slot.write_buf_len;
  std::memcpy(dst, header, sizeof(header));
  slot.write_buf_len += sizeof(header);
  if (!payload.empty()) {
    std::memcpy(dst + sizeof(header), payload.data(), payload.size());
    slot.write_buf_len += payload.size();
  }
  ++slot.record_count;
  return Status::Ok();
}

Status PartitionedSpillWriter::FlushPartition(size_t part_idx) {
  if (part_idx >= parts_.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PartitionedSpillWriter partition index {} out of range "
        "(num_partitions={})",
        part_idx, parts_.size());
  }

  PartitionSlot& slot = parts_[part_idx];
  if (slot.write_buf_len == 0u) {
    return Status::Ok();
  }

  if (Status st = FlushPreframedSlot(slot, slot.write_buf.data(),
                                     slot.write_buf_len);
      !st.ok()) {
    return st;
  }

  slot.write_buf_len = 0;
  return Status::Ok();
}

Status PartitionedSpillWriter::FlushAll() {
  for (size_t p = 0; p < parts_.size(); ++p) {
    if (Status st = FlushPartition(p); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status PartitionedSpillWriter::FlushPartitionAndRecord(
    size_t part_idx, OperatorMemoryPool* tracker) {
  if (Status st = FlushPartition(part_idx); !st.ok()) {
    return st;
  }

  PartitionSlot& slot = parts_[part_idx];
  const uint64_t delta_disk = slot.total_disk_bytes - slot.recorded_disk_bytes;
  const uint64_t delta_raw =
      slot.total_uncompressed_bytes - slot.recorded_uncompressed_bytes;
  if (tracker != nullptr && (delta_disk > 0u || delta_raw > 0u)) {
    const uint32_t runs = (slot.recorded_disk_bytes == 0u) ? 1u : 0u;
    tracker->RecordSpill(delta_raw, delta_disk, runs);
    slot.recorded_disk_bytes = slot.total_disk_bytes;
    slot.recorded_uncompressed_bytes = slot.total_uncompressed_bytes;
  }
  return Status::Ok();
}

Status PartitionedSpillWriter::FlushAllAndRecord(OperatorMemoryPool* tracker) {
  for (size_t p = 0; p < parts_.size(); ++p) {
    if (Status st = FlushPartitionAndRecord(p, tracker); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

void PartitionedSpillWriter::ReleaseWriteBuffers() noexcept {
  for (PartitionSlot& slot : parts_) {
    if (slot.write_buf_len == 0u) {
      slot.write_buf.Reset();
      slot.comp_buf.Reset();
    }
  }
}

SpillPartitionHandle PartitionedSpillWriter::TakePartition(
    size_t part_idx) noexcept {
  assert(part_idx < parts_.size());
  PartitionSlot& slot = parts_[part_idx];
  assert(slot.write_buf_len == 0u &&
         "PartitionedSpillWriter::TakePartition called with unflushed bytes");

  SpillPartitionHandle handle;
  if (slot.record_count > 0u && !slot.extents.empty() && file_ != nullptr) {
    handle = SpillPartitionHandle(file_, std::move(slot.extents),
                                  slot.record_count, slot.total_disk_bytes,
                                  slot.total_uncompressed_bytes);
  }

  slot.extents.clear();
  slot.record_count = 0;
  slot.total_disk_bytes = 0;
  slot.total_uncompressed_bytes = 0;
  slot.recorded_disk_bytes = 0;
  slot.recorded_uncompressed_bytes = 0;
  slot.write_buf.Reset();
  slot.comp_buf.Reset();
  return handle;
}

SpillPartitionHandle::Reader PartitionedSpillWriter::NewPartitionReader(
    size_t part_idx, OperatorMemoryPool* mem_pool) const {
  OperatorMemoryPool* effective_pool =
      (mem_pool != nullptr) ? mem_pool : mem_pool_;
  SpillPartitionHandle::Reader reader(effective_pool);

  if (part_idx >= parts_.size()) {
    reader.status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PartitionedSpillWriter::NewPartitionReader partition index {} out of "
        "range (num_partitions={})",
        part_idx, parts_.size());
    return reader;
  }

  const PartitionSlot& slot = parts_[part_idx];
  assert(slot.write_buf_len == 0u &&
         "PartitionedSpillWriter::NewPartitionReader requires flushed "
         "partition");
  if (slot.write_buf_len != 0u) {
    reader.status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionedSpillWriter::NewPartitionReader called with unflushed "
        "partition buffer");
    return reader;
  }

  if (slot.extents.empty() || file_ == nullptr) {
    return reader;
  }

  std::vector<SpillPartitionHandle::Segment> segments;
  segments.push_back(SpillPartitionHandle::Segment{file_, slot.extents});
  reader.Start(std::move(segments));
  return reader;
}

size_t PartitionedSpillWriter::RecordCount(size_t part_idx) const noexcept {
  return (part_idx < parts_.size()) ? parts_[part_idx].record_count : 0u;
}

uint64_t PartitionedSpillWriter::TotalDiskBytes(
    size_t part_idx) const noexcept {
  return (part_idx < parts_.size()) ? parts_[part_idx].total_disk_bytes : 0u;
}

uint64_t PartitionedSpillWriter::TotalUncompressedBytes(
    size_t part_idx) const noexcept {
  return (part_idx < parts_.size()) ? parts_[part_idx].total_uncompressed_bytes
                                    : 0u;
}

uint64_t PartitionedSpillWriter::TotalDiskBytes() const noexcept {
  uint64_t sum = 0;
  for (const PartitionSlot& slot : parts_) {
    sum += slot.total_disk_bytes;
  }
  return sum;
}

uint64_t PartitionedSpillWriter::TotalUncompressedBytes() const noexcept {
  uint64_t sum = 0;
  for (const PartitionSlot& slot : parts_) {
    sum += slot.total_uncompressed_bytes;
  }
  return sum;
}

bool PartitionedSpillWriter::HasAnyRecords() const noexcept {
  for (const PartitionSlot& slot : parts_) {
    if (slot.record_count > 0u) {
      return true;
    }
  }
  return false;
}

void PartitionedSpillWriter::RebindMemPool(
    OperatorMemoryPool* new_pool) noexcept {
  mem_pool_ = new_pool;
  for (PartitionSlot& slot : parts_) {
    slot.write_buf.RebindPool(new_pool);
    slot.comp_buf.RebindPool(new_pool);
  }
}

void PartitionedSpillWriter::Reset() noexcept {
  for (PartitionSlot& slot : parts_) {
    slot.write_buf.Reset();
    slot.comp_buf.Reset();
    slot.write_buf_len = 0;
    slot.extents.clear();
    slot.record_count = 0;
    slot.total_disk_bytes = 0;
    slot.total_uncompressed_bytes = 0;
    slot.recorded_disk_bytes = 0;
    slot.recorded_uncompressed_bytes = 0;
  }
  parts_.clear();
  file_.reset();
  engine_ = nullptr;
  mem_pool_ = nullptr;
  codec_ = SpillCompressionCodec::LZ4;
  part_buf_bytes_ = kDefaultPartitionBufferBytes;
}

}  // namespace rocksql
