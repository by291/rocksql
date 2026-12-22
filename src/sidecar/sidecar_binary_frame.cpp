// =============================================================================
// sidecar/sidecar_binary_frame.cpp — Checksummed Sidecar Binary File Framing
// =============================================================================

#include "sidecar/sidecar_binary_frame.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/atomic_file.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"

namespace rocksql::sidecar_frame {
namespace {

inline constexpr size_t kMagicBytes = 8u;
inline constexpr size_t kVersionOffset = 8u;
inline constexpr size_t kFlagsOffset = 12u;
inline constexpr size_t kPayloadBytesOffset = 16u;

}  // namespace

std::vector<uint8_t> BeginFramedBuffer(size_t reserve_payload_bytes) {
  std::vector<uint8_t> buf;
  if (reserve_payload_bytes <=
      std::numeric_limits<size_t>::max() - kFrameOverheadBytes) {
    buf.reserve(kFrameOverheadBytes + reserve_payload_bytes);
  }
  // Reserve the 24-byte header slot in place so callers append payload bytes
  // directly at offset `kFrameHeaderBytes` with zero extra copy.
  buf.resize(kFrameHeaderBytes, 0u);
  return buf;
}

Status FinalizeAndWriteFramedFile(const std::string& path,
                                  std::string_view magic8, uint32_t version,
                                  uint32_t flags, std::vector<uint8_t>* buf) {
  if (buf == nullptr) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "sidecar_frame::FinalizeAndWriteFramedFile: null buffer pointer");
  }
  if (magic8.size() != kMagicBytes) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "sidecar_frame::FinalizeAndWriteFramedFile: magic must be 8 bytes, "
        "got {}",
        magic8.size());
  }
  if (buf->size() < kFrameHeaderBytes) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "sidecar_frame::FinalizeAndWriteFramedFile: buffer size {} is smaller "
        "than 24-byte frame header",
        buf->size());
  }

  const uint64_t payload_bytes =
      static_cast<uint64_t>(buf->size() - kFrameHeaderBytes);

  // Stamp the 24-byte LE header: [8B magic | u32 version | u32 flags | u64 len].
  std::memcpy(buf->data(), magic8.data(), kMagicBytes);
  binary_codec::EncodeU32Le(version, buf->data() + kVersionOffset);
  binary_codec::EncodeU32Le(flags, buf->data() + kFlagsOffset);
  binary_codec::EncodeU64Le(payload_bytes, buf->data() + kPayloadBytesOffset);

  // Hash header + payload in one contiguous pass before appending the trailer.
  const size_t trailer_off = buf->size();
  const uint64_t checksum = HashRawBytes64(buf->data(), trailer_off);
  buf->resize(trailer_off + kFrameTrailerBytes);
  binary_codec::EncodeU64Le(checksum, buf->data() + trailer_off);

  return atomic_file::WriteFileAtomically(
      path, std::string_view(reinterpret_cast<const char*>(buf->data()),
                             buf->size()));
}

Status WriteFramedFile(const std::string& path, std::string_view magic8,
                       uint32_t version, uint32_t flags,
                       std::span<const uint8_t> payload) {
  if (magic8.size() != kMagicBytes) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "sidecar_frame::WriteFramedFile: magic must be 8 bytes, got {}",
        magic8.size());
  }

  std::vector<uint8_t> buf = BeginFramedBuffer(payload.size());
  if (!payload.empty()) {
    buf.insert(buf.end(), payload.begin(), payload.end());
  }
  return FinalizeAndWriteFramedFile(path, magic8, version, flags, &buf);
}

Result<FramedFileView> ReadFramedFile(const std::string& path,
                                      std::string_view expected_magic8,
                                      uint32_t expected_version) {
  if (expected_magic8.size() != kMagicBytes) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "sidecar_frame::ReadFramedFile: expected magic must be 8 bytes, got {}",
        expected_magic8.size());
  }

  std::string file_bytes;
  Status st = atomic_file::ReadEntireFile(path, &file_bytes);
  if (!st.ok()) {
    return st;
  }

  std::vector<uint8_t> raw(file_bytes.size());
  if (!file_bytes.empty()) {
    std::memcpy(raw.data(), file_bytes.data(), file_bytes.size());
  }

  if (raw.size() < kFrameOverheadBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "sidecar_frame: truncated frame in {} ({} bytes, minimum {})", path,
        raw.size(), kFrameOverheadBytes);
  }

  if (std::memcmp(raw.data(), expected_magic8.data(), kMagicBytes) != 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "sidecar_frame: invalid magic header in {}", path);
  }

  const uint32_t version =
      binary_codec::DecodeU32Le(raw.data() + kVersionOffset);
  if (version != expected_version) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "sidecar_frame: unsupported format version {} in {} (expected {})",
        version, path, expected_version);
  }

  const uint32_t flags = binary_codec::DecodeU32Le(raw.data() + kFlagsOffset);
  const uint64_t declared_payload_bytes =
      binary_codec::DecodeU64Le(raw.data() + kPayloadBytesOffset);
  const uint64_t actual_payload_bytes =
      static_cast<uint64_t>(raw.size() - kFrameOverheadBytes);
  if (declared_payload_bytes != actual_payload_bytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "sidecar_frame: payload length mismatch in {} (header={}, actual={})",
        path, declared_payload_bytes, actual_payload_bytes);
  }

  const size_t trailer_off = raw.size() - kFrameTrailerBytes;
  const uint64_t expected_checksum =
      binary_codec::DecodeU64Le(raw.data() + trailer_off);
  const uint64_t actual_checksum = HashRawBytes64(raw.data(), trailer_off);
  if (actual_checksum != expected_checksum) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "sidecar_frame: XXH3-64 checksum mismatch in {} (expected=0x{:016x}, "
        "actual=0x{:016x})",
        path, expected_checksum, actual_checksum);
  }

  return FramedFileView{
      .raw = std::move(raw),
      .version = version,
      .flags = flags,
  };
}

}  // namespace rocksql::sidecar_frame
