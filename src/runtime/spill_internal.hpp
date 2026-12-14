// =============================================================================
// runtime/spill_internal.hpp — Private Compression Helpers for SpillEngine
// =============================================================================
//
// Strictly private to `src/runtime/spill_{io_helpers,engine,stream}.cpp`
// (enforced by `scripts/check_layer_deps.py` Rules 2d & 2ac). Never included
// by `spill_engine.hpp`, upper layers, or tests.
//
// Isolates `<lz4.h>` and `<zstd.h>` strictly inside `spill_io_helpers.cpp`
// while sharing frame-compression and decompression entrypoints with
// `spill_engine.cpp` and `spill_stream.cpp`.
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "runtime/spill_engine.hpp"

namespace rocksql::io_detail {

// Best-effort POSIX unlink helper for spill cleanup (defined in
// `spill_io_helpers.cpp`).
void UnlinkSpillPath(const std::string& path) noexcept;

}  // namespace rocksql::io_detail

namespace rocksql::spill_detail {

// Compresses `[raw_data, raw_data + raw_len)` into `comp_buf` whenever the
// compressed output is strictly smaller than `raw_len`; otherwise falls back
// automatically to raw storage.
[[nodiscard]] Status CompressBlockBestEffort(
    const uint8_t* raw_data, size_t raw_len, SpillCompressionCodec codec,
    TrackedByteBuffer* comp_buf, bool force_mem, uint8_t* out_flag,
    const uint8_t** out_payload, size_t* out_stored_len);

// Encodes a 9-byte framed spill block in place using a caller buffer that
// reserves `SpillStream::kFrameHeaderBytes` leading bytes before `raw_len`
// payload bytes.
[[nodiscard]] Status EncodePreframedBlock(uint8_t* raw_with_9b_prefix,
                                          size_t raw_len,
                                          SpillCompressionCodec codec,
                                          TrackedByteBuffer* comp_buf,
                                          const uint8_t** out_framed_ptr,
                                          uint32_t* out_frame_disk_bytes);

// Shrinks a persistent compression buffer back to `normal_cap` after an
// oversized frame attempt so one multi-MB record cannot pin oversized
// `NON_SPILLABLE` capacity across subsequent small frames.
void TrimOversizedCompBuffer(TrackedByteBuffer* comp_buf,
                             size_t normal_cap) noexcept;

// Verifies and decompresses a stored spill frame (`RAW`, `LZ4`, or `ZSTD`)
// into `out_raw[0..raw_len)`.
[[nodiscard]] Status DecompressBlockPayload(uint8_t flags,
                                            const uint8_t* stored_data,
                                            size_t stored_len, uint8_t* out_raw,
                                            size_t raw_len);

}  // namespace rocksql::spill_detail
