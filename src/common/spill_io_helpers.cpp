// =============================================================================
// common/spill_io_helpers.cpp — Spill Compression Codecs & POSIX I/O Helpers
// =============================================================================
//
// Confines `<lz4.h>` and `<zstd.h>` strictly to this translation unit inside
// `rocksql_common` (enforced by `scripts/check_layer_deps.py` Rule 2ab).
// Implements LZ4/ZSTD frame compression & decompression (`spill_detail::*`),
// shared POSIX spill file helpers (`io_detail::*`), codec name parsing, and
// startup stale `.spill` file cleanup.
// =============================================================================

#include "common/spill_engine.hpp"

#include <fcntl.h>
#include <fmt/format.h>
#include <lz4.h>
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
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "common/logging.hpp"
#include "common/spill_internal.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Process-wide monotonic sequence guaranteeing collision-free `.spill` file
// names across concurrent sessions, operators, and `SpillEngine` instances.
std::atomic<uint64_t> g_spill_engine_file_seq{1};

// Zstd level 1 offers materially higher compression ratios than LZ4 on
// repetitive analytical payloads while keeping CPU overhead low for HTAP.
constexpr int kZstdSpillLevel = 1;

}  // namespace

namespace spill_detail {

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
    } else if (ZSTD_isError(comp_bytes)) {
      const std::string_view err_name(ZSTD_getErrorName(comp_bytes));
      if (err_name.find("Destination buffer is too small") ==
          std::string_view::npos) {
        RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_zstd_compress_fallback",
                            KV("raw_len", raw_len), KV("msg", err_name));
      }
    }
  }
  return Status::Ok();
}

// Encodes a 9-byte framed spill block in place using a caller buffer that
// reserves `kFrameHeaderBytes` (9) leading bytes before `raw_len` payload
// bytes (`raw_with_9b_prefix + 9 .. + 9 + raw_len`).
//
// When compression produces strictly fewer than `raw_len` bytes, writes the
// 9-byte header at `comp_buf->data()` and returns `*out_framed_ptr =
// comp_buf->data()`. Otherwise writes the raw header at `raw_with_9b_prefix`
// (never mutating `[9 .. 9 + raw_len)`, so buffered records remain intact on
// write failure) and returns `*out_framed_ptr = raw_with_9b_prefix`.
//
// NOTE: `*out_framed_ptr` may alias `comp_buf->data()`; callers must finish
// `PwriteAll` before invoking `TrimOversizedCompBuffer()`.
Status EncodePreframedBlock(uint8_t* raw_with_9b_prefix, size_t raw_len,
                            SpillCompressionCodec codec,
                            TrackedByteBuffer* comp_buf,
                            const uint8_t** out_framed_ptr,
                            uint32_t* out_frame_disk_bytes) {
  assert(raw_with_9b_prefix != nullptr);
  assert(raw_len > 0u && raw_len <= SpillStream::kMaxFrameRawBytes);

  const uint8_t* raw_payload =
      raw_with_9b_prefix + SpillStream::kFrameHeaderBytes;

  uint8_t flag = SpillStream::kFrameFlagRaw;
  size_t stored_len = raw_len;
  uint8_t* frame_base = raw_with_9b_prefix;

  if (codec != SpillCompressionCodec::NONE && raw_len > 1u &&
      comp_buf != nullptr) {
    const size_t max_useful_comp = raw_len - 1u;
    const size_t needed_cap = SpillStream::kFrameHeaderBytes + max_useful_comp;
    if (Status res_st = comp_buf->Reserve(needed_cap, /*force=*/true);
        !res_st.ok()) {
      return res_st;
    }

    uint8_t* comp_dst = comp_buf->data() + SpillStream::kFrameHeaderBytes;
    if (codec == SpillCompressionCodec::LZ4) {
      if (raw_len <= static_cast<size_t>(LZ4_MAX_INPUT_SIZE)) {
        const int comp_bytes = LZ4_compress_default(
            reinterpret_cast<const char*>(raw_payload),
            reinterpret_cast<char*>(comp_dst), static_cast<int>(raw_len),
            static_cast<int>(max_useful_comp));
        if (comp_bytes > 0 && static_cast<size_t>(comp_bytes) < raw_len) {
          flag = SpillStream::kFrameFlagLz4;
          stored_len = static_cast<size_t>(comp_bytes);
          frame_base = comp_buf->data();
        }
      }
    } else if (codec == SpillCompressionCodec::ZSTD) {
      const size_t comp_bytes = ZSTD_compress(comp_dst, max_useful_comp,
                                              raw_payload, raw_len,
                                              kZstdSpillLevel);
      if (!ZSTD_isError(comp_bytes) && comp_bytes > 0 && comp_bytes < raw_len) {
        flag = SpillStream::kFrameFlagZstd;
        stored_len = comp_bytes;
        frame_base = comp_buf->data();
      } else if (ZSTD_isError(comp_bytes)) {
        const std::string_view err_name(ZSTD_getErrorName(comp_bytes));
        if (err_name.find("Destination buffer is too small") ==
            std::string_view::npos) {
          RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000,
                              "spill_zstd_compress_fallback",
                              KV("raw_len", raw_len), KV("msg", err_name));
        }
      }
    }
  }

  frame_base[0] = flag;
  binary_codec::EncodeU32Le(static_cast<uint32_t>(raw_len), frame_base + 1);
  binary_codec::EncodeU32Le(static_cast<uint32_t>(stored_len), frame_base + 5);

  *out_framed_ptr = frame_base;
  *out_frame_disk_bytes =
      static_cast<uint32_t>(SpillStream::kFrameHeaderBytes + stored_len);
  return Status::Ok();
}

// Shrinks a persistent compression buffer back to `normal_cap` after an
// oversized frame attempt so one multi-MB record cannot pin oversized
// `NON_SPILLABLE` capacity across subsequent small frames.
void TrimOversizedCompBuffer(TrackedByteBuffer* comp_buf,
                             size_t normal_cap) noexcept {
  if (comp_buf == nullptr || comp_buf->capacity() <= normal_cap) {
    return;
  }
  if (normal_cap == 0u) {
    comp_buf->Reset();
  } else {
    comp_buf->ShrinkToFit(normal_cap);
  }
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
      RSQL_LOG(STORAGE, ERROR, "spill_decompress_failed", KV("codec", "lz4"),
               KV("stored_len", stored_len), KV("expected_raw_len", raw_len),
               KV("decoded", decoded));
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
      const char* err_msg = ZSTD_isError(decoded) ? ZSTD_getErrorName(decoded)
                                                  : "decoded length mismatch";
      RSQL_LOG(STORAGE, ERROR, "spill_decompress_failed", KV("codec", "zstd"),
               KV("stored_len", stored_len), KV("expected_raw_len", raw_len),
               KV("msg", err_msg));
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "corrupted zstd spill frame: decompression failed ({})", err_msg);
    }
    return Status::Ok();
  }

  return Status::Errorf(SqlState::INTERNAL_ERROR,
                        "corrupted spill frame: unknown compression flag {}",
                        flags);
}

}  // namespace spill_detail

// =============================================================================
// Shared POSIX Spill I/O Helpers & Codecs
// =============================================================================

namespace io_detail {

// Best-effort POSIX unlink helper for spill cleanup: ignores benign `ENOENT`
// (idempotent cleanup of already-deleted files) while emitting a rate-limited
// `WARN` on real filesystem errors (`EACCES`, `EBUSY`, `EIO`, etc.).
void UnlinkSpillPath(const std::string& path) noexcept {
  if (::unlink(path.c_str()) != 0) {
    const int err = errno;
    if (err != ENOENT) {
      RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_unlink_failed",
                          KV("path", path), KV("errno", err),
                          KV("msg", std::strerror(err)));
    }
  }
}

void CloseAndUnlink(int* fd, std::string* file_path) noexcept {
  if (*fd >= 0) {
    ::close(*fd);
    *fd = -1;
  }
  if (!file_path->empty()) {
    UnlinkSpillPath(*file_path);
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

  // Normalize trailing `/` on a local copy so POSIX `//` paths are never
  // emitted while preserving root `"/"` safely.
  std::string dir = spill_dir;
  while (dir.size() > 1u && dir.back() == '/') {
    dir.pop_back();
  }

  const uint64_t seq =
      g_spill_engine_file_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string_view effective_prefix = prefix.empty() ? "spill" : prefix;
  std::string path =
      (dir == "/") ? fmt::format("/{}_{}.spill", effective_prefix, seq)
                   : fmt::format("{}/{}_{}.spill", dir, effective_prefix, seq);

  auto open_once = [&]() noexcept -> int {
    int opened = -1;
    do {
      opened =
          ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    } while (opened < 0 && errno == EINTR);
    return opened;
  };

  // Fast path: attempt `::open()` directly without `fs::create_directories()`
  // so steady-state spill opens emit zero `stat()` syscalls. Only create
  // missing parent directories and retry once on `ENOENT`.
  int fd = open_once();
  if (fd < 0 && errno == ENOENT) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "failed to create spill directory '{}': {}", dir,
                            ec.message());
    }
    fd = open_once();
  }

  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to open spill file '{}': {}", path,
                          std::strerror(errno));
  }

  *out_fd = fd;
  *out_path = std::move(path);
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
    RSQL_LOG(STORAGE, INFO, "spill_cleanup_complete", KV("dir", spill_dir),
             KV("removed_files", removed_count));
  }

  return removed_count;
}

}  // namespace rocksql
