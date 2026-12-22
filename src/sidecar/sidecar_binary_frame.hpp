#pragma once

// =============================================================================
// sidecar/sidecar_binary_frame.hpp — Checksummed Sidecar Binary File Framing
// =============================================================================
//
// Shared crash-safe framing envelope for sidecar disk artifacts (manifests and
// index segments) written via `atomic_file::WriteFileAtomically`:
//
// Wire Layout (all multi-byte integers are little-endian):
//   [0..8)                  : 8-byte ASCII format magic
//   [8..12)                 : uint32_t version
//   [12..16)                : uint32_t flags
//   [16..24)                : uint64_t payload_bytes
//   [24..24+payload_bytes)  : payload bytes
//   [24+payload_bytes..end) : uint64_t XXH3-64 checksum over [0..24+payload_bytes)
//
// Single-Pass Zero-Extra-Copy Write Path:
//   Callers building serialized payloads incrementally can start with
//   `BeginFramedBuffer(expected_payload_bytes)`, append payload bytes directly
//   after the reserved 24-byte header, and call `FinalizeAndWriteFramedFile`,
//   which stamps the header in place, computes XXH3-64 over one contiguous
//   span, appends the 8-byte trailer, and writes atomically.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"

namespace rocksql::sidecar_frame {

inline constexpr size_t kFrameHeaderBytes = 24u;
inline constexpr size_t kFrameTrailerBytes = 8u;
inline constexpr size_t kFrameOverheadBytes =
    kFrameHeaderBytes + kFrameTrailerBytes;

// Owning buffer plus decoded header metadata returned by `ReadFramedFile`.
struct FramedFileView {
  std::vector<uint8_t> raw;
  uint32_t version = 0u;
  uint32_t flags = 0u;

  // Returns a non-owning slice over the verified payload bytes.
  [[nodiscard]] std::span<const uint8_t> payload() const noexcept {
    if (raw.size() < kFrameOverheadBytes) {
      return {};
    }
    return std::span<const uint8_t>(raw.data() + kFrameHeaderBytes,
                                    raw.size() - kFrameOverheadBytes);
  }
};

// Allocates a write buffer sized to `kFrameHeaderBytes` (zero-filled placeholder
// header) and pre-reserved to `kFrameOverheadBytes + reserve_payload_bytes` so
// subsequent payload appends plus trailer finalization avoid reallocations.
[[nodiscard]] std::vector<uint8_t> BeginFramedBuffer(
    size_t reserve_payload_bytes = 0u);

// Stamps the 24-byte LE header into `(*buf)[0..24)`, appends the 8-byte LE
// XXH3-64 checksum computed over `[0..header+payload)`, and persists `*buf`
// atomically to `path`.
//
// Mutates `*buf` in place by appending the 8-byte trailer, so this function is
// NOT idempotent if called twice on the same buffer.
//
// Requires `buf != nullptr`, `magic8.size() == 8`, and
// `buf->size() >= kFrameHeaderBytes`.
[[nodiscard]] Status FinalizeAndWriteFramedFile(const std::string& path,
                                                std::string_view magic8,
                                                uint32_t version,
                                                uint32_t flags,
                                                std::vector<uint8_t>* buf);

// Convenience wrapper that frames `payload` and writes it atomically to `path`.
// Requires `magic8.size() == 8`.
[[nodiscard]] Status WriteFramedFile(const std::string& path,
                                     std::string_view magic8, uint32_t version,
                                     uint32_t flags,
                                     std::span<const uint8_t> payload);

// Reads and verifies a framed file from `path`, checking minimum size, 8-byte
// magic, exact `version`, `payload_bytes` length, and the trailing XXH3-64
// checksum.
[[nodiscard]] Result<FramedFileView> ReadFramedFile(
    const std::string& path, std::string_view expected_magic8,
    uint32_t expected_version);

}  // namespace rocksql::sidecar_frame
