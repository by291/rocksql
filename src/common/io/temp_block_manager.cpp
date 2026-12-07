// =============================================================================
// common/io/temp_block_manager.cpp — Unified Pin/Unpin & Framed Spill Engine
// =============================================================================

#include "common/io/temp_block_manager.hpp"

#include <fcntl.h>
#include <fmt/format.h>
#include <lz4.h>
#include <spdlog/spdlog.h>
#include <unistd.h>
#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <system_error>
#include <utility>

#include "common/binary_codec.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Process-wide monotonic sequence guaranteeing collision-free `.spill` file
// names across concurrent sessions, operators, and `TempBlockManager` instances
// with zero lock contention.
std::atomic<uint64_t> g_temp_spill_seq{1};

// Zstd level 1 offers materially higher compression ratios than LZ4 on
// repetitive analytical payloads while keeping CPU overhead low for HTAP.
constexpr int kZstdSpillLevel = 1;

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

  const uint64_t seq = g_temp_spill_seq.fetch_add(1, std::memory_order_relaxed);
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

// Compresses `[raw_data, raw_data + raw_len)` with `codec` into `comp_buf`
// whenever the compressed output is strictly smaller than `raw_len`. Otherwise
// falls back automatically to raw storage so incompressible payloads incur at
// most the 9-byte frame header overhead.
void CompressBlockBestEffort(const uint8_t* raw_data, size_t raw_len,
                             SpillCompressionCodec codec,
                             std::vector<uint8_t>* comp_buf, uint8_t* out_flag,
                             const uint8_t** out_payload,
                             size_t* out_stored_len) {
  *out_flag = TempBlockStream::kFrameFlagRaw;
  *out_payload = raw_data;
  *out_stored_len = raw_len;

  if (codec == SpillCompressionCodec::NONE || raw_len <= 1) {
    return;
  }

  const size_t max_useful_comp = raw_len - 1;
  if (comp_buf->size() < max_useful_comp) {
    comp_buf->resize(max_useful_comp);
  }

  if (codec == SpillCompressionCodec::LZ4) {
    if (raw_len > static_cast<size_t>(LZ4_MAX_INPUT_SIZE)) {
      return;
    }

    const int comp_bytes = LZ4_compress_default(
        reinterpret_cast<const char*>(raw_data),
        reinterpret_cast<char*>(comp_buf->data()), static_cast<int>(raw_len),
        static_cast<int>(max_useful_comp));
    if (comp_bytes > 0 && static_cast<size_t>(comp_bytes) < raw_len) {
      *out_flag = TempBlockStream::kFrameFlagLz4;
      *out_payload = comp_buf->data();
      *out_stored_len = static_cast<size_t>(comp_bytes);
    }
    return;
  }

  if (codec == SpillCompressionCodec::ZSTD) {
    const size_t comp_bytes = ZSTD_compress(comp_buf->data(), max_useful_comp,
                                            raw_data, raw_len, kZstdSpillLevel);
    if (!ZSTD_isError(comp_bytes) && comp_bytes > 0 && comp_bytes < raw_len) {
      *out_flag = TempBlockStream::kFrameFlagZstd;
      *out_payload = comp_buf->data();
      *out_stored_len = comp_bytes;
    }
  }
}

Status DecompressBlockPayload(uint8_t flags, const uint8_t* stored_data,
                              size_t stored_len, uint8_t* out_raw,
                              size_t raw_len) {
  if (flags == TempBlockStream::kFrameFlagRaw) {
    if (stored_len != raw_len) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted raw spill frame: stored_len {} != raw_len {}", stored_len,
          raw_len);
    }
    if (raw_len > 0) {
      std::memcpy(out_raw, stored_data, raw_len);
    }
    return Status::Ok();
  }

  if (stored_len == 0 || stored_len >= raw_len) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted compressed spill frame: invalid stored_len {} for raw_len "
        "{}",
        stored_len, raw_len);
  }

  if (flags == TempBlockStream::kFrameFlagLz4) {
    const int decoded = LZ4_decompress_safe(
        reinterpret_cast<const char*>(stored_data),
        reinterpret_cast<char*>(out_raw), static_cast<int>(stored_len),
        static_cast<int>(raw_len));
    if (decoded != static_cast<int>(raw_len)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted lz4 spill frame: decompression failed (got {}, expected "
          "{})",
          decoded, raw_len);
    }
    return Status::Ok();
  }

  if (flags == TempBlockStream::kFrameFlagZstd) {
    const size_t decoded =
        ZSTD_decompress(out_raw, raw_len, stored_data, stored_len);
    if (ZSTD_isError(decoded) || decoded != raw_len) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted zstd spill frame: decompression failed ({})",
          ZSTD_isError(decoded) ? ZSTD_getErrorName(decoded)
                                : "decoded length mismatch");
    }
    return Status::Ok();
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "corrupted spill frame: unknown compression flag {}",
                        flags);
}

}  // namespace

// =============================================================================
// SpillCompressionCodec Helpers
// =============================================================================

Result<SpillCompressionCodec> ParseSpillCompressionCodec(
    std::string_view text) {
  // Trim leading/trailing ASCII whitespace and lowercase for PG GUC parity.
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }

  std::string lower;
  lower.reserve(text.size());
  for (char c : text) {
    lower.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }

  if (lower == "lz4") {
    return SpillCompressionCodec::LZ4;
  }
  if (lower == "zstd") {
    return SpillCompressionCodec::ZSTD;
  }
  if (lower == "none" || lower == "off") {
    return SpillCompressionCodec::NONE;
  }

  return Status::Errorf(
      SqlState::INVALID_PARAMETER_VALUE,
      "invalid value for parameter \"spill_compression\": \"{}\" (expected "
      "'lz4', 'zstd', or 'none')",
      text);
}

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
// PinnedBlockGuard & TempBlockHandle
// =============================================================================

PinnedBlockGuard::~PinnedBlockGuard() noexcept { Reset(); }

PinnedBlockGuard::PinnedBlockGuard(PinnedBlockGuard&& other) noexcept
    : manager_(std::exchange(other.manager_, nullptr)),
      id_(std::exchange(other.id_, kInvalidTempBlockId)),
      ptr_(std::exchange(other.ptr_, nullptr)),
      len_(std::exchange(other.len_, 0)) {}

PinnedBlockGuard& PinnedBlockGuard::operator=(
    PinnedBlockGuard&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  manager_ = std::exchange(other.manager_, nullptr);
  id_ = std::exchange(other.id_, kInvalidTempBlockId);
  ptr_ = std::exchange(other.ptr_, nullptr);
  len_ = std::exchange(other.len_, 0);
  return *this;
}

void PinnedBlockGuard::Reset() noexcept {
  if (manager_ != nullptr && id_ != kInvalidTempBlockId) {
    manager_->UnpinBlock(id_);
  }
  manager_ = nullptr;
  id_ = kInvalidTempBlockId;
  ptr_ = nullptr;
  len_ = 0;
}

TempBlockHandle::TempBlockHandle(TempBlockHandle&& other) noexcept
    : manager_(std::exchange(other.manager_, nullptr)),
      id_(std::exchange(other.id_, kInvalidTempBlockId)) {}

TempBlockHandle& TempBlockHandle::operator=(TempBlockHandle&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  manager_ = std::exchange(other.manager_, nullptr);
  id_ = std::exchange(other.id_, kInvalidTempBlockId);
  return *this;
}

void TempBlockHandle::Reset() noexcept {
  if (manager_ != nullptr && id_ != kInvalidTempBlockId) {
    manager_->DestroyBlock(id_);
  }
  manager_ = nullptr;
  id_ = kInvalidTempBlockId;
}

// =============================================================================
// TempBlockManager
// =============================================================================

struct TempBlockManager::BlockEntry {
  TempBlockId id = kInvalidTempBlockId;
  MemoryTracker* tracker = nullptr;
  SpillCompressionCodec codec = SpillCompressionCodec::LZ4;

  // Logical uncompressed payload byte length (constant for the block's life).
  size_t raw_len = 0;

  // Resident memory state. While `pin_count > 0`, `raw_data` is immutable and
  // exempt from eviction so `PinnedBlockGuard::data()` requires zero locking.
  bool resident = false;
  uint32_t pin_count = 0;
  uint64_t lru_tick = 0;
  uint64_t tracked_bytes = 0;
  std::vector<uint8_t> raw_data;

  // Backing spill file populated lazily on first eviction (reused across
  // subsequent evictions of the same immutable block with zero extra disk I/O).
  std::string disk_path;
  uint8_t stored_flag = TempBlockStream::kFrameFlagRaw;
  uint64_t disk_bytes = 0;
};

TempBlockManager::TempBlockManager(std::string spill_dir)
    : spill_dir_(std::move(spill_dir)) {}

TempBlockManager::~TempBlockManager() noexcept {
  // Release any remaining blocks cleanly and unlink their spill files.
  // Callers are expected to destroy blocks before `~MemoryTracker()`, so
  // `blocks_` is normally empty at database shutdown.
  std::vector<std::unique_ptr<BlockEntry>> leftover;
  {
    std::lock_guard<std::mutex> lk(mu_);
    leftover.reserve(blocks_.size());
    for (auto& [_, entry] : blocks_) {
      leftover.push_back(std::move(entry));
    }
    blocks_.clear();
    active_blocks_ = 0;
    resident_blocks_ = 0;
    pinned_blocks_ = 0;
    resident_bytes_ = 0;
  }

  for (auto& entry : leftover) {
    assert(entry->pin_count == 0 &&
           "TempBlockManager destroyed while blocks are still pinned");
    if (!entry->disk_path.empty()) {
      ::unlink(entry->disk_path.c_str());
    }
  }
}

Status TempBlockManager::SpillBufferToDisk(const uint8_t* raw_data,
                                           size_t raw_len,
                                           SpillCompressionCodec codec,
                                           std::string* out_path,
                                           uint8_t* out_stored_flag,
                                           uint64_t* out_disk_bytes) {
  if (raw_len > TempBlockStream::kMaxFrameRawBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TempBlockManager block exceeds maximum frame size");
  }

  int fd = -1;
  std::string path;
  if (Status st = OpenUniqueSpillFile(spill_dir_, "tbm_blk", &fd, &path);
      !st.ok()) {
    return st;
  }

  // Compress outside `mu_` so concurrent sessions do not serialize on CPU/I/O.
  uint8_t stored_flag = TempBlockStream::kFrameFlagRaw;
  const uint8_t* payload_ptr = raw_data;
  size_t stored_len = raw_len;
  std::vector<uint8_t> comp_buf;
  if (raw_len > 0) {
    CompressBlockBestEffort(raw_data, raw_len, codec, &comp_buf, &stored_flag,
                            &payload_ptr, &stored_len);
  }

  uint8_t hdr[TempBlockStream::kFrameHeaderBytes];
  hdr[0] = stored_flag;
  binary_codec::EncodeU32Le(static_cast<uint32_t>(raw_len), hdr + 1);
  binary_codec::EncodeU32Le(static_cast<uint32_t>(stored_len), hdr + 5);

  Status write_st = PwriteAll(fd, hdr, sizeof(hdr), 0);
  if (write_st.ok() && stored_len > 0) {
    write_st = PwriteAll(fd, payload_ptr, stored_len, sizeof(hdr));
  }

  if (!write_st.ok()) {
    CloseAndUnlink(&fd, &path);
    return write_st;
  }

  // Close the write FD immediately after persisting the immutable block so large
  // numbers of evicted blocks never exhaust the process FD limit.
  ::close(fd);
  fd = -1;

  const uint64_t disk_bytes =
      static_cast<uint64_t>(TempBlockStream::kFrameHeaderBytes + stored_len);

  *out_path = std::move(path);
  *out_stored_flag = stored_flag;
  *out_disk_bytes = disk_bytes;
  return Status::Ok();
}

Result<bool> TempBlockManager::EvictOldestUnpinnedForTracker(
    MemoryTracker* tracker, TempBlockId exclude_id) {
  if (tracker == nullptr) {
    return false;
  }

  TempBlockId victim_id = kInvalidTempBlockId;
  uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();

  {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& [id, entry] : blocks_) {
      if (id == exclude_id || entry->tracker != tracker || !entry->resident ||
          entry->pin_count > 0 || entry->tracked_bytes == 0) {
        continue;
      }
      if (entry->lru_tick < oldest_tick) {
        oldest_tick = entry->lru_tick;
        victim_id = id;
      }
    }
  }

  if (victim_id == kInvalidTempBlockId) {
    return false;
  }

  if (Status st = EvictBlock(victim_id); !st.ok()) {
    return st;
  }
  return true;
}

Result<TempBlockId> TempBlockManager::CreateBlock(
    std::vector<uint8_t> raw_bytes, MemoryTracker* tracker,
    SpillCompressionCodec codec) {
  const size_t raw_len = raw_bytes.size();
  if (raw_len > TempBlockStream::kMaxFrameRawBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TempBlockManager::CreateBlock exceeds max block size");
  }

  // Attempt to reserve resident RAM under `tracker`, evicting unpinned LRU
  // blocks owned strictly by `tracker` before spilling the incoming block.
  bool keep_resident = true;
  uint64_t reserved_bytes = 0;

  if (tracker != nullptr && raw_len > 0) {
    while (!tracker->TryReserve(raw_len)) {
      auto evicted_res =
          EvictOldestUnpinnedForTracker(tracker, kInvalidTempBlockId);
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
  uint8_t stored_flag = TempBlockStream::kFrameFlagRaw;
  uint64_t disk_bytes = 0;

  if (!keep_resident) {
    if (Status st = SpillBufferToDisk(raw_bytes.data(), raw_len, codec,
                                      &disk_path, &stored_flag, &disk_bytes);
        !st.ok()) {
      return st;
    }

    total_spilled_bytes_disk_.fetch_add(disk_bytes, std::memory_order_relaxed);
    total_spilled_bytes_raw_.fetch_add(static_cast<uint64_t>(raw_len),
                                       std::memory_order_relaxed);
    if (tracker != nullptr) {
      tracker->RecordSpill(disk_bytes, /*runs=*/1,
                           static_cast<uint64_t>(raw_len));
    }
    raw_bytes.clear();
    raw_bytes.shrink_to_fit();
  }

  auto entry = std::make_unique<BlockEntry>();
  entry->tracker = tracker;
  entry->codec = codec;
  entry->raw_len = raw_len;
  entry->resident = keep_resident;
  entry->tracked_bytes = reserved_bytes;
  entry->raw_data = std::move(raw_bytes);
  entry->disk_path = std::move(disk_path);
  entry->stored_flag = stored_flag;
  entry->disk_bytes = disk_bytes;

  TempBlockId assigned_id = kInvalidTempBlockId;
  {
    std::lock_guard<std::mutex> lk(mu_);
    assigned_id = next_block_id_++;
    entry->id = assigned_id;
    entry->lru_tick = ++lru_clock_;

    ++active_blocks_;
    if (keep_resident) {
      ++resident_blocks_;
      resident_bytes_ += static_cast<uint64_t>(raw_len);
    } else {
      ++eviction_count_;
    }

    blocks_.emplace(assigned_id, std::move(entry));
  }

  return assigned_id;
}

Result<PinnedBlockGuard> TempBlockManager::PinBlock(TempBlockId id) {
  // Fast path: block is already resident in RAM.
  MemoryTracker* bound_tracker = nullptr;
  size_t raw_len = 0;
  std::string disk_path;

  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = blocks_.find(id);
    if (it == blocks_.end()) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "TempBlockManager::PinBlock unknown block id {}",
                            id);
    }

    BlockEntry& entry = *it->second;
    if (entry.resident) {
      if (entry.pin_count == 0) {
        ++pinned_blocks_;
      }
      ++entry.pin_count;
      entry.lru_tick = ++lru_clock_;
      return PinnedBlockGuard(this, id, entry.raw_data.data(),
                              entry.raw_data.size());
    }

    bound_tracker = entry.tracker;
    raw_len = entry.raw_len;
    disk_path = entry.disk_path;
  }

  // Slow path: reload evicted block from disk. First evict unpinned LRU blocks
  // belonging strictly to `bound_tracker` until `TryReserve` succeeds; if all
  // unpinned blocks are gone and `TryReserve` still fails, fall back to
  // unconditional `Reserve()` so `<= 2` simultaneous pins always make progress.
  uint64_t reserved_bytes = 0;
  if (bound_tracker != nullptr && raw_len > 0) {
    bool reserved = false;
    while (!(reserved = bound_tracker->TryReserve(raw_len))) {
      auto evicted_res = EvictOldestUnpinnedForTracker(bound_tracker, id);
      if (!evicted_res.ok()) {
        return evicted_res.status();
      }
      if (!evicted_res.value()) {
        break;
      }
    }
    if (!reserved) {
      bound_tracker->Reserve(raw_len);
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
                               "TempBlockManager failed to reopen '{}': {}",
                               disk_path, std::strerror(errno));
    } else {
      uint8_t hdr[TempBlockStream::kFrameHeaderBytes];
      load_st = PreadAll(fd, hdr, sizeof(hdr), 0);

      if (load_st.ok()) {
        const uint8_t flags = hdr[0];
        const uint32_t hdr_raw_len = binary_codec::DecodeU32Le(hdr + 1);
        const uint32_t stored_len = binary_codec::DecodeU32Le(hdr + 5);

        const bool valid_flags = (flags == TempBlockStream::kFrameFlagRaw ||
                                  flags == TempBlockStream::kFrameFlagLz4 ||
                                  flags == TempBlockStream::kFrameFlagZstd);
        const bool valid_stored_len =
            (flags == TempBlockStream::kFrameFlagRaw)
                ? (static_cast<size_t>(stored_len) == raw_len)
                : (stored_len > 0 && static_cast<size_t>(stored_len) < raw_len);

        if (static_cast<size_t>(hdr_raw_len) != raw_len) {
          load_st = Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "TempBlockManager block {} header raw_len {} != expected {}", id,
              hdr_raw_len, raw_len);
        } else if (!valid_flags) {
          load_st = Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "TempBlockManager block {} unknown compression flag {}", id,
              flags);
        } else if (!valid_stored_len) {
          load_st = Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "TempBlockManager block {} invalid stored_len {} for raw_len {}",
              id, stored_len, raw_len);
        } else {
          std::vector<uint8_t> stored_buf(stored_len);
          load_st = PreadAll(fd, stored_buf.data(), stored_len, sizeof(hdr));
          if (load_st.ok()) {
            loaded.resize(raw_len);
            load_st = DecompressBlockPayload(flags, stored_buf.data(),
                                             stored_len, loaded.data(),
                                             raw_len);
          }
        }
      }
      ::close(fd);
    }
  }

  if (!load_st.ok()) {
    if (bound_tracker != nullptr && reserved_bytes > 0) {
      bound_tracker->Release(reserved_bytes);
    }
    return load_st;
  }

  const uint8_t* pinned_ptr = nullptr;
  size_t pinned_len = 0;
  bool block_vanished = false;
  uint64_t redundant_reserved_bytes = 0;

  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = blocks_.find(id);
    if (it == blocks_.end()) {
      block_vanished = true;
      redundant_reserved_bytes = reserved_bytes;
    } else {
      BlockEntry& entry = *it->second;

      // Another thread may have concurrently finished reloading this block
      // while we performed disk I/O outside `mu_`. Never overwrite an already-
      // resident buffer (which could invalidate another thread's live
      // `PinnedBlockGuard::data()` pointer or double-count stats); instead pin
      // the existing resident buffer and release our speculative reservation.
      if (entry.resident) {
        if (entry.pin_count == 0) {
          ++pinned_blocks_;
        }
        ++entry.pin_count;
        entry.lru_tick = ++lru_clock_;
        pinned_ptr = entry.raw_data.data();
        pinned_len = entry.raw_data.size();
        redundant_reserved_bytes = reserved_bytes;
      } else {
        entry.raw_data = std::move(loaded);
        entry.tracked_bytes = reserved_bytes;
        entry.resident = true;
        if (entry.pin_count == 0) {
          ++pinned_blocks_;
        }
        ++entry.pin_count;
        entry.lru_tick = ++lru_clock_;
        ++resident_blocks_;
        resident_bytes_ += static_cast<uint64_t>(raw_len);
        ++reload_count_;
        pinned_ptr = entry.raw_data.data();
        pinned_len = entry.raw_data.size();
      }
    }
  }

  if (bound_tracker != nullptr && redundant_reserved_bytes > 0) {
    bound_tracker->Release(redundant_reserved_bytes);
  }

  if (block_vanished) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "TempBlockManager::PinBlock block {} vanished", id);
  }

  return PinnedBlockGuard(this, id, pinned_ptr, pinned_len);
}

Status TempBlockManager::EvictBlock(TempBlockId id) {
  // Snapshot immutable block bytes outside `mu_` if a backing file has not yet
  // been written; immutable blocks that were reloaded from disk already have a
  // valid `disk_path` and need zero redundant disk writes on re-eviction!
  std::vector<uint8_t> bytes_to_spill;
  SpillCompressionCodec codec = SpillCompressionCodec::LZ4;
  MemoryTracker* bound_tracker = nullptr;
  size_t raw_len = 0;
  bool needs_disk_write = false;

  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = blocks_.find(id);
    if (it == blocks_.end()) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "TempBlockManager::EvictBlock unknown block id {}",
                            id);
    }

    BlockEntry& entry = *it->second;
    if (entry.pin_count > 0) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "TempBlockManager::EvictBlock cannot evict pinned "
                            "block {}",
                            id);
    }
    if (!entry.resident) {
      return Status::Ok();
    }

    bound_tracker = entry.tracker;
    raw_len = entry.raw_len;
    codec = entry.codec;
    needs_disk_write = entry.disk_path.empty();

    if (needs_disk_write) {
      bytes_to_spill = entry.raw_data;
    }
  }

  std::string new_disk_path;
  uint8_t stored_flag = TempBlockStream::kFrameFlagRaw;
  uint64_t disk_bytes = 0;

  if (needs_disk_write) {
    if (Status st = SpillBufferToDisk(bytes_to_spill.data(), raw_len, codec,
                                      &new_disk_path, &stored_flag,
                                      &disk_bytes);
        !st.ok()) {
      return st;
    }
  }

  bool committed_new_disk_write = false;
  uint64_t bytes_to_release = 0;
  std::string discard_disk_path;

  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = blocks_.find(id);
    if (it == blocks_.end()) {
      discard_disk_path = std::move(new_disk_path);
    } else {
      BlockEntry& entry = *it->second;
      if (entry.pin_count > 0 || !entry.resident) {
        discard_disk_path = std::move(new_disk_path);
      } else {
        // Only adopt `new_disk_path` if no concurrent eviction already
        // persisted a backing file for this immutable block; otherwise unlink
        // our duplicate file outside `mu_` so zero orphan `.spill` files leak.
        if (needs_disk_write) {
          if (entry.disk_path.empty()) {
            entry.disk_path = std::move(new_disk_path);
            entry.stored_flag = stored_flag;
            entry.disk_bytes = disk_bytes;
            committed_new_disk_write = true;
          } else {
            discard_disk_path = std::move(new_disk_path);
          }
        }

        bytes_to_release = entry.tracked_bytes;
        entry.resident = false;
        entry.tracked_bytes = 0;
        entry.raw_data.clear();
        entry.raw_data.shrink_to_fit();

        --resident_blocks_;
        resident_bytes_ -= static_cast<uint64_t>(raw_len);
        ++eviction_count_;
      }
    }
  }

  if (!discard_disk_path.empty()) {
    ::unlink(discard_disk_path.c_str());
  }

  if (committed_new_disk_write) {
    total_spilled_bytes_disk_.fetch_add(disk_bytes, std::memory_order_relaxed);
    total_spilled_bytes_raw_.fetch_add(static_cast<uint64_t>(raw_len),
                                       std::memory_order_relaxed);
    if (bound_tracker != nullptr) {
      bound_tracker->RecordSpill(disk_bytes, /*runs=*/1,
                                 static_cast<uint64_t>(raw_len));
    }
  }

  if (bound_tracker != nullptr && bytes_to_release > 0) {
    bound_tracker->Release(bytes_to_release);
  }

  return Status::Ok();
}

void TempBlockManager::UnpinBlock(TempBlockId id) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = blocks_.find(id);
  if (it == blocks_.end()) {
    return;
  }

  BlockEntry& entry = *it->second;
  if (entry.pin_count > 0) {
    --entry.pin_count;
    entry.lru_tick = ++lru_clock_;
    if (entry.pin_count == 0 && pinned_blocks_ > 0) {
      --pinned_blocks_;
    }
  }
}

void TempBlockManager::DestroyBlock(TempBlockId id) noexcept {
  std::unique_ptr<BlockEntry> victim;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = blocks_.find(id);
    if (it == blocks_.end()) {
      return;
    }

    victim = std::move(it->second);
    blocks_.erase(it);

    assert(victim->pin_count == 0 &&
           "TempBlockManager::DestroyBlock called on a pinned block");
    if (active_blocks_ > 0) {
      --active_blocks_;
    }
    if (victim->resident) {
      if (resident_blocks_ > 0) {
        --resident_blocks_;
      }
      resident_bytes_ -= static_cast<uint64_t>(victim->raw_len);
    }
  }

  if (victim->tracker != nullptr && victim->tracked_bytes > 0) {
    victim->tracker->Release(victim->tracked_bytes);
  }
  if (!victim->disk_path.empty()) {
    ::unlink(victim->disk_path.c_str());
  }
}

TempBlockStats TempBlockManager::GetStats() const noexcept {
  TempBlockStats s;
  {
    std::lock_guard<std::mutex> lk(mu_);
    s.active_blocks = active_blocks_;
    s.resident_blocks = resident_blocks_;
    s.pinned_blocks = pinned_blocks_;
    s.resident_bytes = resident_bytes_;
    s.eviction_count = eviction_count_;
    s.reload_count = reload_count_;
  }
  s.total_spilled_bytes_disk =
      total_spilled_bytes_disk_.load(std::memory_order_relaxed);
  s.total_spilled_bytes_raw =
      total_spilled_bytes_raw_.load(std::memory_order_relaxed);
  s.active_stream_files = active_stream_files_.load(std::memory_order_relaxed);
  return s;
}

void TempBlockManager::OnStreamFileOpened() noexcept {
  active_stream_files_.fetch_add(1, std::memory_order_relaxed);
}

void TempBlockManager::OnStreamFileClosed() noexcept {
  active_stream_files_.fetch_sub(1, std::memory_order_relaxed);
}

void TempBlockManager::OnStreamFrameWritten(uint64_t disk_bytes,
                                            uint64_t raw_bytes) noexcept {
  total_spilled_bytes_disk_.fetch_add(disk_bytes, std::memory_order_relaxed);
  total_spilled_bytes_raw_.fetch_add(raw_bytes, std::memory_order_relaxed);
}

// =============================================================================
// TempBlockStream — Framed Sequential & Range-Readable Spill Stream
// =============================================================================

uint64_t TempBlockStream::Reader::PreadRemaining() const noexcept {
  return (reader_.end_offset - reader_.next_file_offset) +
         (reader_.buf_len - reader_.buf_pos);
}

Status TempBlockStream::Reader::PreadExact(void* dst, size_t n) {
  if (n == 0) {
    return Status::Ok();
  }
  if (n > PreadRemaining()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "truncated spill record: read past run/file boundary");
  }

  auto* out = static_cast<uint8_t*>(dst);
  size_t remaining = n;

  const size_t buffered = reader_.buf_len - reader_.buf_pos;
  if (buffered > 0) {
    const size_t take = std::min(remaining, buffered);
    std::memcpy(out, reader_.buf.data() + reader_.buf_pos, take);
    reader_.buf_pos += take;
    out += take;
    remaining -= take;
  }

  if (remaining == 0) {
    return Status::Ok();
  }

  if (remaining >= kIoBufferBytes) {
    if (Status st =
            PreadAll(reader_.fd, out, remaining, reader_.next_file_offset);
        !st.ok()) {
      return st;
    }
    reader_.next_file_offset += remaining;
    return Status::Ok();
  }

  if (reader_.buf.size() < kIoBufferBytes) {
    reader_.buf.resize(kIoBufferBytes);
  }
  const size_t to_fetch = static_cast<size_t>(std::min<uint64_t>(
      kIoBufferBytes, reader_.end_offset - reader_.next_file_offset));
  if (Status st = PreadAll(reader_.fd, reader_.buf.data(), to_fetch,
                           reader_.next_file_offset);
      !st.ok()) {
    return st;
  }

  reader_.next_file_offset += to_fetch;
  reader_.buf_pos = remaining;
  reader_.buf_len = to_fetch;
  std::memcpy(out, reader_.buf.data(), remaining);
  return Status::Ok();
}

TempBlockStream::TempBlockStream(std::string spill_dir, std::string file_prefix,
                                 SpillCompressionCodec codec,
                                 TempBlockManager* manager)
    : spill_dir_(std::move(spill_dir)),
      file_prefix_(std::move(file_prefix)),
      codec_(codec),
      manager_(manager) {}

TempBlockStream::TempBlockStream(std::string spill_dir, std::string file_prefix,
                                 bool enable_compression,
                                 TempBlockManager* manager)
    : TempBlockStream(std::move(spill_dir), std::move(file_prefix),
                      enable_compression ? SpillCompressionCodec::LZ4
                                         : SpillCompressionCodec::NONE,
                      manager) {}

TempBlockStream::~TempBlockStream() noexcept { Reset(); }

TempBlockStream::TempBlockStream(TempBlockStream&& other) noexcept
    : spill_dir_(std::move(other.spill_dir_)),
      file_prefix_(std::move(other.file_prefix_)),
      file_path_(std::move(other.file_path_)),
      fd_(std::exchange(other.fd_, -1)),
      codec_(other.codec_),
      manager_(std::exchange(other.manager_, nullptr)),
      flushed_disk_bytes_(std::exchange(other.flushed_disk_bytes_, 0)),
      logical_uncompressed_bytes_(
          std::exchange(other.logical_uncompressed_bytes_, 0)),
      record_count_(std::exchange(other.record_count_, 0)),
      write_buf_(std::move(other.write_buf_)),
      compress_scratch_(std::move(other.compress_scratch_)) {}

TempBlockStream& TempBlockStream::operator=(TempBlockStream&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  spill_dir_ = std::move(other.spill_dir_);
  file_prefix_ = std::move(other.file_prefix_);
  file_path_ = std::move(other.file_path_);
  fd_ = std::exchange(other.fd_, -1);
  codec_ = other.codec_;
  manager_ = std::exchange(other.manager_, nullptr);
  flushed_disk_bytes_ = std::exchange(other.flushed_disk_bytes_, 0);
  logical_uncompressed_bytes_ =
      std::exchange(other.logical_uncompressed_bytes_, 0);
  record_count_ = std::exchange(other.record_count_, 0);
  write_buf_ = std::move(other.write_buf_);
  compress_scratch_ = std::move(other.compress_scratch_);
  return *this;
}

void TempBlockStream::Configure(std::string spill_dir, std::string file_prefix,
                                SpillCompressionCodec codec,
                                TempBlockManager* manager) noexcept {
  Reset();
  spill_dir_ = std::move(spill_dir);
  file_prefix_ = std::move(file_prefix);
  codec_ = codec;
  manager_ = manager;
}

void TempBlockStream::Configure(std::string spill_dir, std::string file_prefix,
                                bool enable_compression,
                                TempBlockManager* manager) noexcept {
  Configure(std::move(spill_dir), std::move(file_prefix),
            enable_compression ? SpillCompressionCodec::LZ4
                               : SpillCompressionCodec::NONE,
            manager);
}

Status TempBlockStream::WriteFramedBlock(const uint8_t* raw_data,
                                         size_t raw_len) {
  if (raw_len == 0) {
    return Status::Ok();
  }

  if (fd_ < 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TempBlockStream::WriteFramedBlock called without open fd");
  }

  if (raw_len > kMaxFrameRawBytes) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TempBlockStream frame exceeds maximum raw block size");
  }

  uint8_t flags = kFrameFlagRaw;
  const uint8_t* payload_ptr = raw_data;
  size_t stored_len = raw_len;

  // Keep `compress_scratch_` bounded to `<= kIoBufferBytes` by using a local
  // stack-scoped buffer for oversized frames.
  std::vector<uint8_t> oversized_comp_buf;
  std::vector<uint8_t>* comp_buf =
      (raw_len > kIoBufferBytes) ? &oversized_comp_buf : &compress_scratch_;
  CompressBlockBestEffort(raw_data, raw_len, codec_, comp_buf, &flags,
                          &payload_ptr, &stored_len);

  uint8_t frame_hdr[kFrameHeaderBytes];
  frame_hdr[0] = flags;
  binary_codec::EncodeU32Le(static_cast<uint32_t>(raw_len), frame_hdr + 1);
  binary_codec::EncodeU32Le(static_cast<uint32_t>(stored_len), frame_hdr + 5);

  // Advance offsets strictly after both writes succeed; truncate back on error.
  const uint64_t start_offset = flushed_disk_bytes_;
  if (const Status st =
          PwriteAll(fd_, frame_hdr, kFrameHeaderBytes, start_offset);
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

  const uint64_t frame_disk_bytes =
      static_cast<uint64_t>(kFrameHeaderBytes + stored_len);
  flushed_disk_bytes_ = start_offset + frame_disk_bytes;
  logical_uncompressed_bytes_ += static_cast<uint64_t>(raw_len);
  if (manager_ != nullptr) {
    manager_->OnStreamFrameWritten(frame_disk_bytes,
                                   static_cast<uint64_t>(raw_len));
  }
  return Status::Ok();
}

Status TempBlockStream::AppendRecord(std::string_view payload) {
  if (payload.size() > kMaxFrameRawBytes - 4u) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TempBlockStream record exceeds maximum frame raw byte limit");
  }

  if (fd_ < 0) {
    if (Status open_st =
            OpenUniqueSpillFile(spill_dir_, file_prefix_, &fd_, &file_path_);
        !open_st.ok()) {
      return open_st;
    }
    if (manager_ != nullptr) {
      manager_->OnStreamFileOpened();
    }
    write_buf_.reserve(kIoBufferBytes);
  }

  uint8_t header[4];
  binary_codec::EncodeU32Le(static_cast<uint32_t>(payload.size()), header);

  const size_t rec_size = sizeof(header) + payload.size();
  if (rec_size > kIoBufferBytes) {
    if (Status st = Flush(); !st.ok()) {
      return st;
    }

    std::vector<uint8_t> oversized_raw;
    oversized_raw.reserve(rec_size);
    oversized_raw.insert(oversized_raw.end(), header, header + sizeof(header));
    if (!payload.empty()) {
      const auto* bytes = reinterpret_cast<const uint8_t*>(payload.data());
      oversized_raw.insert(oversized_raw.end(), bytes, bytes + payload.size());
    }

    if (Status st =
            WriteFramedBlock(oversized_raw.data(), oversized_raw.size());
        !st.ok()) {
      return st;
    }

    ++record_count_;
    return Status::Ok();
  }

  if (write_buf_.size() + rec_size > kIoBufferBytes) {
    if (Status st = Flush(); !st.ok()) {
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

Status TempBlockStream::Flush() {
  if (write_buf_.empty()) {
    return Status::Ok();
  }

  if (Status st = WriteFramedBlock(write_buf_.data(), write_buf_.size());
      !st.ok()) {
    return st;
  }

  write_buf_.clear();
  return Status::Ok();
}

TempBlockStream::Reader TempBlockStream::NewReader() {
  Reader reader;
  if (Status flush_st = Flush(); !flush_st.ok()) {
    reader.status_ = flush_st;
    return reader;
  }

  if (flushed_disk_bytes_ == 0 || fd_ < 0) {
    return reader;
  }

  reader.reader_.fd = fd_;
  reader.reader_.next_file_offset = 0;
  reader.reader_.end_offset = flushed_disk_bytes_;
  reader.Advance();
  return reader;
}

TempBlockStream::Reader TempBlockStream::NewRangeReader(uint64_t start_offset,
                                                        uint64_t end_offset) {
  Reader reader;
  if (Status flush_st = Flush(); !flush_st.ok()) {
    reader.status_ = flush_st;
    return reader;
  }

  if (start_offset > end_offset || end_offset > flushed_disk_bytes_) {
    reader.status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "TempBlockStream::NewRangeReader invalid range [{}, {}) for file "
        "size {}",
        start_offset, end_offset, flushed_disk_bytes_);
    return reader;
  }

  if (start_offset == end_offset) {
    return reader;
  }

  if (fd_ < 0) {
    reader.status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "TempBlockStream::NewRangeReader called without open fd");
    return reader;
  }

  reader.reader_.fd = fd_;
  reader.reader_.next_file_offset = start_offset;
  reader.reader_.end_offset = end_offset;
  reader.Advance();
  return reader;
}

void TempBlockStream::Reader::Next() {
  if (!Valid()) {
    return;
  }
  Advance();
}

bool TempBlockStream::Reader::LoadNextFrame() {
  if (PreadRemaining() == 0) {
    valid_ = false;
    return false;
  }

  uint8_t frame_hdr[kFrameHeaderBytes];
  if (Status hdr_st = PreadExact(frame_hdr, kFrameHeaderBytes); !hdr_st.ok()) {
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
    status_ = Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "corrupted spill frame: invalid raw length {}", raw_len);
    valid_ = false;
    return false;
  }

  const uint64_t remaining = PreadRemaining();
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
    if (Status body_st = PreadExact(frame_buf_.data(), raw_len); !body_st.ok()) {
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

    compressed_buf_.resize(stored_len);
    if (Status body_st = PreadExact(compressed_buf_.data(), stored_len);
        !body_st.ok()) {
      status_ = body_st;
      valid_ = false;
      return false;
    }

    frame_buf_.resize(raw_len);
    if (Status dec_st =
            DecompressBlockPayload(flags, compressed_buf_.data(), stored_len,
                                   frame_buf_.data(), raw_len);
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

void TempBlockStream::Reader::Advance() {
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

void TempBlockStream::Reset() noexcept {
  const bool was_open = (fd_ >= 0);
  CloseAndUnlink(&fd_, &file_path_);
  if (was_open && manager_ != nullptr) {
    manager_->OnStreamFileClosed();
  }
  flushed_disk_bytes_ = 0;
  logical_uncompressed_bytes_ = 0;
  record_count_ = 0;
  write_buf_.clear();
  compress_scratch_.clear();
}

}  // namespace rocksql
