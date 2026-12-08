// =============================================================================
// common/io/spill_engine.cpp — Unified MemoryPool-Governed Spill Engine
// =============================================================================
//
// Implements `SpillEngine`, `SpillStream`, `PinnedBlockGuard`,
// `SpillBlockHandle`, `CleanupStaleSpillFiles`, and shared POSIX spill I/O
// utilities:
//   - Per-pool O(1) intrusive doubly-linked LRU lists protected by `block_mu_`.
//   - Zero-copy `RESIDENT -> EVICTING -> EVICTED` eviction moving `raw_data`
//     out of `BlockEntry`, releasing `block_mu_` across compression / quota /
//     rate-limiting / `pwrite()`, and restoring `payload` on failure.
//   - Unified atomic `live_disk_bytes_` quota (`53100 DISK_FULL`) and dedicated
//     `rate_mu_` token-bucket write throttle (`<= 10ms` cancellation slices).
//   - `SpillStream` 64 KiB scratch buffers backed by `TrackedByteBuffer` with
//     `force = true` so spill-time allocation never self-OOMs.
// =============================================================================

#include "common/io/spill_engine.hpp"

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
#include <thread>
#include <utility>

#include "common/binary_codec.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Process-wide monotonic sequence guaranteeing collision-free `.spill` file
// names across concurrent sessions, operators, and `SpillEngine` instances.
std::atomic<uint64_t> g_spill_engine_file_seq{1};

// Zstd level 1 offers materially higher compression ratios than LZ4 on
// repetitive analytical payloads while keeping CPU overhead low for HTAP.
constexpr int kZstdSpillLevel = 1;

// Compresses `[raw_data, raw_data + raw_len)` into `comp_buf` (backed by
// `TrackedByteBuffer` when `raw_len <= kIoBufferBytes` or a caller-provided
// buffer) whenever compressed output is strictly smaller than `raw_len`.
// Otherwise falls back automatically to raw storage.
Status CompressBlockBestEffort(const uint8_t* raw_data, size_t raw_len,
                               SpillCompressionCodec codec,
                               TrackedByteBuffer* comp_buf, bool force_mem,
                               uint8_t* out_flag, const uint8_t** out_payload,
                               size_t* out_stored_len) {
  *out_flag = SpillStream::kFrameFlagRaw;
  *out_payload = raw_data;
  *out_stored_len = raw_len;

  if (codec == SpillCompressionCodec::NONE || raw_len <= 1u) {
    return Status::Ok();
  }

  const size_t max_useful_comp = raw_len - 1u;
  if (Status st = comp_buf->Reserve(max_useful_comp, force_mem); !st.ok()) {
    return st;
  }

  if (codec == SpillCompressionCodec::LZ4) {
    if (raw_len > static_cast<size_t>(LZ4_MAX_INPUT_SIZE)) {
      return Status::Ok();
    }

    const int comp_bytes = LZ4_compress_default(
        reinterpret_cast<const char*>(raw_data),
        reinterpret_cast<char*>(comp_buf->data()), static_cast<int>(raw_len),
        static_cast<int>(max_useful_comp));
    if (comp_bytes > 0 && static_cast<size_t>(comp_bytes) < raw_len) {
      *out_flag = SpillStream::kFrameFlagLz4;
      *out_payload = comp_buf->data();
      *out_stored_len = static_cast<size_t>(comp_bytes);
    }
    return Status::Ok();
  }

  if (codec == SpillCompressionCodec::ZSTD) {
    const size_t comp_bytes = ZSTD_compress(comp_buf->data(), max_useful_comp,
                                            raw_data, raw_len, kZstdSpillLevel);
    if (!ZSTD_isError(comp_bytes) && comp_bytes > 0 && comp_bytes < raw_len) {
      *out_flag = SpillStream::kFrameFlagZstd;
      *out_payload = comp_buf->data();
      *out_stored_len = comp_bytes;
    }
  }
  return Status::Ok();
}

Status DecompressBlockPayload(uint8_t flags, const uint8_t* stored_data,
                              size_t stored_len, uint8_t* out_raw,
                              size_t raw_len) {
  if (flags == SpillStream::kFrameFlagRaw) {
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

  if (flags == SpillStream::kFrameFlagLz4) {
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

  if (flags == SpillStream::kFrameFlagZstd) {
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
// Shared POSIX Spill I/O Helpers & Codecs
// =============================================================================

namespace io_detail {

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

  const uint64_t seq =
      g_spill_engine_file_seq.fetch_add(1, std::memory_order_relaxed);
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

void PreadBufInit(PreadBuffer* pb, int fd, uint64_t start_offset,
                  uint64_t end_offset) noexcept {
  pb->fd = fd;
  pb->next_file_offset = start_offset;
  pb->end_offset = end_offset;
  pb->buf_pos = 0;
  pb->buf_len = 0;
}

uint64_t PreadBufRemaining(const PreadBuffer& pb) noexcept {
  return (pb.end_offset - pb.next_file_offset) + (pb.buf_len - pb.buf_pos);
}

bool PreadBufAtEof(const PreadBuffer& pb) noexcept {
  return PreadBufRemaining(pb) == 0;
}

Status PreadBufReadExact(PreadBuffer* pb, void* dst, size_t n,
                         size_t io_buf_bytes, bool force_mem) {
  if (n == 0) {
    return Status::Ok();
  }
  if (n > PreadBufRemaining(*pb)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "truncated spill record: read past run/file boundary");
  }

  auto* out = static_cast<uint8_t*>(dst);
  size_t remaining = n;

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

  // Bypass the 64 KiB read-ahead buffer for oversized reads so large payloads
  // transfer directly into `dst` in a single `PreadAll`.
  if (remaining >= io_buf_bytes) {
    if (Status st = PreadAll(pb->fd, out, remaining, pb->next_file_offset);
        !st.ok()) {
      return st;
    }
    pb->next_file_offset += remaining;
    return Status::Ok();
  }

  if (pb->buf.capacity() < io_buf_bytes) {
    if (Status st = pb->buf.Reserve(io_buf_bytes, force_mem); !st.ok()) {
      return st;
    }
  }
  const size_t to_fetch = static_cast<size_t>(
      std::min<uint64_t>(io_buf_bytes, pb->end_offset - pb->next_file_offset));
  if (Status st = PreadAll(pb->fd, pb->buf.data(), to_fetch,
                           pb->next_file_offset);
      !st.ok()) {
    return st;
  }

  pb->next_file_offset += to_fetch;
  pb->buf_pos = remaining;
  pb->buf_len = to_fetch;
  std::memcpy(out, pb->buf.data(), remaining);
  return Status::Ok();
}

Status PreadBufSkip(PreadBuffer* pb, size_t n) {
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

  const size_t rem = n - buffered;
  pb->buf_pos = 0;
  pb->buf_len = 0;
  pb->next_file_offset += rem;
  return Status::Ok();
}

}  // namespace io_detail

Result<SpillCompressionCodec> ParseSpillCompressionCodec(
    std::string_view text) {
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
      ::unlink(entry->disk_path.c_str());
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
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return;
    }
    const auto remaining = deadline - now;
    const auto slice =
        std::min(remaining, std::chrono::nanoseconds(10'000'000));
    std::this_thread::sleep_for(slice);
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
    if (Status st = CompressBlockBestEffort(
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
    ::unlink(victim->disk_path.c_str());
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
      write_buf_(mem_pool) {}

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
}

void SpillStream::Configure(std::string spill_dir, std::string file_prefix,
                            bool enable_compression, SpillEngine* engine,
                            OperatorMemoryPool* mem_pool) noexcept {
  Configure(std::move(spill_dir), std::move(file_prefix),
            enable_compression ? SpillCompressionCodec::LZ4
                               : SpillCompressionCodec::NONE,
            engine, mem_pool);
}

Status SpillStream::WriteFramedBlock(const uint8_t* raw_data, size_t raw_len) {
  if (raw_len == 0) {
    return Status::Ok();
  }

  if (fd_ < 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpillStream::WriteFramedBlock called without open fd");
  }

  if (raw_len > kMaxFrameRawBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpillStream frame exceeds maximum raw block size");
  }

  uint8_t flags = kFrameFlagRaw;
  const uint8_t* payload_ptr = raw_data;
  size_t stored_len = raw_len;

  // Use a scoped `TrackedByteBuffer` (`force = true`) so idle `SpillStream`s
  // retain zero compression scratch between framed writes.
  TrackedByteBuffer comp_buf(mem_pool_);
  if (Status comp_st = CompressBlockBestEffort(
          raw_data, raw_len, codec_, &comp_buf, /*force_mem=*/true, &flags,
          &payload_ptr, &stored_len);
      !comp_st.ok()) {
    return comp_st;
  }

  const uint64_t frame_disk_bytes =
      static_cast<uint64_t>(kFrameHeaderBytes + stored_len);
  if (engine_ != nullptr) {
    if (Status qst = engine_->TryReserveDiskBytes(frame_disk_bytes);
        !qst.ok()) {
      return qst;
    }
    engine_->ThrottleWrite(frame_disk_bytes);
  }

  uint8_t frame_hdr[kFrameHeaderBytes];
  frame_hdr[0] = flags;
  binary_codec::EncodeU32Le(static_cast<uint32_t>(raw_len), frame_hdr + 1);
  binary_codec::EncodeU32Le(static_cast<uint32_t>(stored_len), frame_hdr + 5);

  // Advance offsets strictly after both writes succeed; rollback quota and
  // truncate back on error.
  const uint64_t start_offset = flushed_disk_bytes_;
  if (const Status st = io_detail::PwriteAll(fd_, frame_hdr, kFrameHeaderBytes,
                                             start_offset);
      !st.ok()) {
    (void)io_detail::FtruncateAll(fd_, start_offset);
    if (engine_ != nullptr) {
      engine_->ReleaseDiskBytes(frame_disk_bytes);
    }
    return st;
  }

  if (const Status st = io_detail::PwriteAll(fd_, payload_ptr, stored_len,
                                             start_offset + kFrameHeaderBytes);
      !st.ok()) {
    (void)io_detail::FtruncateAll(fd_, start_offset);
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
    if (Status res_st = oversized_raw.Reserve(rec_size, /*force=*/true);
        !res_st.ok()) {
      return res_st;
    }
    std::memcpy(oversized_raw.data(), header, sizeof(header));
    if (!payload.empty()) {
      std::memcpy(oversized_raw.data() + sizeof(header), payload.data(),
                  payload.size());
    }

    if (Status st = WriteFramedBlock(oversized_raw.data(), rec_size);
        !st.ok()) {
      return st;
    }

    ++record_count_;
    return Status::Ok();
  }

  if (write_buf_.capacity() < kIoBufferBytes) {
    if (Status res_st = write_buf_.Reserve(kIoBufferBytes, /*force=*/true);
        !res_st.ok()) {
      return res_st;
    }
  }

  if (write_buf_len_ + rec_size > kIoBufferBytes) {
    if (Status st = FlushBufferedBlock(); !st.ok()) {
      return st;
    }
  }

  std::memcpy(write_buf_.data() + write_buf_len_, header, sizeof(header));
  write_buf_len_ += sizeof(header);
  if (!payload.empty()) {
    std::memcpy(write_buf_.data() + write_buf_len_, payload.data(),
                payload.size());
    write_buf_len_ += payload.size();
  }
  ++record_count_;
  return Status::Ok();
}

Status SpillStream::FlushBufferedBlock() {
  if (write_buf_len_ == 0) {
    return Status::Ok();
  }

  if (Status st = WriteFramedBlock(write_buf_.data(), write_buf_len_);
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

    if (Status dec_st = DecompressBlockPayload(flags, compressed_buf_.data(),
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
  write_buf_len_ = 0;
}

}  // namespace rocksql
