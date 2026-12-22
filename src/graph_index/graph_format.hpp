#pragma once

// =============================================================================
// graph_index/graph_format.hpp — Checksummed Binary `.graph` & Manifest Codec
// =============================================================================
//
// Defines the versioned, XXH3-64 checksum-verified little-endian binary disk
// layout for persistent CSR/CSC graph index artifacts under
// `<data_dir>/graph_index/g_<artifact_id>/`. Both files are wrapped in the
// canonical 32-byte `SidecarBinaryFrame` v2 envelope (`[0..8) magic8 |
// [8..12) version=2 | [12..16) flags | [16..24) payload_bytes | payload |
// 8B XXH3-64 trailer`):
//
//   - `seg_<gen>.graph` (magic `"RSQGRPH2"`, version `2`):
//       * Frame `flags`: directed (bit 0) | has_weights (bit 1) |
//         has_labels (bit 2) | omit_create_ts (bit 3) | omit_delete_ts (bit 4).
//       * Payload [0..88) metadata (little-endian):
//           [0] key_kind (u8), [1..8) reserved (7 zero bytes),
//           [8..16) artifact_id (u64), [16..24) applied_ts (u64),
//           [24..28) num_nodes (u32), [28..32) num_labels (u32),
//           [32..40) num_edges (u64), [40..48) num_fwd_entries (u64),
//           [48..88) section_offsets[0..4] (5 x u64, payload-relative;
//           `section_offsets[0] == 88`).
//       * Section 1: Strictly ascending Node Dictionary (`INT64`/`UUID`/`TEXT`)
//       * Section 2: Strictly ascending Label Dictionary (`TEXT` offsets + arena)
//       * Section 3: Forward CSR (`out_offsets`, `out_dst_vids`, `out_edge_ids`,
//         optional `out_weights`, optional `out_label_ids`)
//       * Section 4: Reverse CSC (`in_*`, present only when `directed == true`)
//       * Section 5: Compact Logical Edge MVCC (`uniform_create_ts` 8B when
//         `omit_create_ts`, else `edge_create_ts[E]`; 0B when `omit_delete_ts`,
//         else `edge_delete_ts[E]`) + ascending `logical_pk` offsets & byte arena
//
//   - `manifest.bin` (magic `"RSQGMAN2"`, version `2`):
//       * Frame `flags`: schema bits only (bits 0..2); bits 3..4 forbidden.
//       * 72-byte payload inside the 32-byte `SidecarBinaryFrame` envelope
//         (104 bytes total on disk):
//           [0] key_kind (u8), [1..8) reserved (7 zero bytes),
//           [8..16) artifact_id (u64), [16..24) active_gen (u64),
//           [24..32) applied_ts (u64), [32..40) durable_applied_ts (u64),
//           [40..48) min_visible_snapshot_ts (u64), [48..56) node_count (u64),
//           [56..64) live_edge_count (u64), [64..72) deleted_edge_count (u64).
//
// All writes route through `sidecar_frame::FinalizeAndWriteFramedFile`
// (`tmp -> fsync -> rename -> dir fsync`). Zero Protobuf or raw POSIX I/O.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/`, `sidecar/sidecar_binary_frame.hpp`, and
//   `graph_index/graph_segment.hpp`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <filesystem>

#include "common/base/status.hpp"
#include "graph_index/graph_segment.hpp"
#include "sidecar/sidecar_binary_frame.hpp"

namespace rocksql {

// Persisted manifest state stored in `<artifact_dir>/manifest.bin`.
struct GraphIndexManifest {
  uint64_t artifact_id = 0;
  uint64_t active_gen = 0;
  uint64_t applied_ts = 0;
  uint64_t durable_applied_ts = 0;
  // Minimum MVCC snapshot `read_ts` that may safely use this segment. Advanced
  // on compaction/resync so older `REPEATABLE READ` / `SERIALIZABLE` snapshots
  // transparently fall back to an ephemeral MVCC graph build.
  uint64_t min_visible_snapshot_ts = 0;
  uint64_t node_count = 0;
  uint64_t live_edge_count = 0;
  uint64_t deleted_edge_count = 0;
  GraphSchemaConfig schema{};

  [[nodiscard]] bool operator==(const GraphIndexManifest&) const noexcept =
      default;
};

// Decoded result of loading one `seg_<gen>.graph` file.
struct LoadedGraphSnapshot {
  GraphSegment segment;
  uint64_t artifact_id = 0;
  uint64_t applied_ts = 0;
};

namespace graph_format {

inline constexpr size_t kSegmentMetaBytes = 88u;
inline constexpr size_t kSegmentHeaderBytes =
    sidecar_frame::kFrameHeaderBytes + kSegmentMetaBytes;
inline constexpr size_t kSegmentFooterBytes = sidecar_frame::kFrameTrailerBytes;
inline constexpr size_t kManifestPayloadBytes = 72u;
inline constexpr size_t kManifestBytes =
    sidecar_frame::kFrameOverheadBytes + kManifestPayloadBytes;
inline constexpr uint32_t kSegmentFormatVersion = 2u;
inline constexpr uint32_t kManifestFormatVersion = 2u;

// Returns `<artifact_dir>/seg_<gen>.graph`.
[[nodiscard]] std::filesystem::path SegmentFilePath(
    const std::filesystem::path& artifact_dir, uint64_t gen);

// Returns `<artifact_dir>/manifest.bin`.
[[nodiscard]] std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir);

// Atomically persists `segment` to `dest_path` with an XXH3-64 trailer.
[[nodiscard]] Status SaveSegmentToFile(const std::filesystem::path& dest_path,
                                       const GraphSegment& segment,
                                       uint64_t artifact_id,
                                       uint64_t applied_ts);

// Reads, checksum-verifies, bounds-validates, and decodes a `.graph` segment.
[[nodiscard]] Result<LoadedGraphSnapshot> LoadSegmentFromFile(
    const std::filesystem::path& path);

// Atomically persists `manifest` to `<artifact_dir>/manifest.bin`.
[[nodiscard]] Status SaveManifest(const std::filesystem::path& artifact_dir,
                                  const GraphIndexManifest& manifest);

// Reads and checksum-verifies `<artifact_dir>/manifest.bin`.
[[nodiscard]] Result<GraphIndexManifest> LoadManifest(
    const std::filesystem::path& artifact_dir);

}  // namespace graph_format
}  // namespace rocksql
