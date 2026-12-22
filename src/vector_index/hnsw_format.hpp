#pragma once

// =============================================================================
// vector_index/hnsw_format.hpp — Persistent `.hnsw` Graph & Manifest Format
// =============================================================================
//
// Defines the versioned, checksum-verified binary disk layout for persistent
// HNSW vector index artifacts under `<data_dir>/vector_index/v_<artifact_id>/`.
// Both files are wrapped in the canonical 32-byte `SidecarBinaryFrame` v2
// envelope (`[0..8) magic8 | [8..12) version=2 | [12..16) flags=0 |
// [16..24) payload_bytes | payload | 8B XXH3-64 trailer`):
//
//   - `graph_<gen>.hnsw` (magic `"RSQHNSW2"`, version `2`, flags `0`):
//       * Payload [0..56) metadata (little-endian):
//           [0] metric (u8), [1] encoding (u8), [2..4) dim (u16),
//           [4..6) m (u16), [6..8) ef_construction (u16),
//           [8..12) max_level (i32), [12..16) entry_point (u32),
//           [16..24) reserved (u64 = 0), [24..32) num_nodes (u64),
//           [32..40) live_nodes (u64), [40..48) applied_ts (u64),
//           [48..56) artifact_id (u64).
//       * Payload [56..end) sections: `vectors` (encoding-specific),
//         `is_zero_norm`, `level0_links`, `node_levels`, `upper_links`,
//         `node_mvcc`, `pk_keys`.
//
//   - `manifest.bin` (magic `"RSQVMAN2"`, version `2`, flags `0`):
//       * 44-byte payload inside the 32-byte `SidecarBinaryFrame` envelope
//         (76 bytes total on disk):
//           [0] metric (u8), [1] encoding (u8), [2..4) reserved (u16 = 0),
//           [4..6) dim (u16), [6..8) m (u16), [8..10) ef_construction (u16),
//           [10..12) reserved (u16 = 0), [12..20) artifact_id (u64),
//           [20..28) active_gen (u64), [28..36) applied_ts (u64),
//           [36..44) min_visible_snapshot_ts (u64).
//       * Committed atomically via `sidecar_frame::FinalizeAndWriteFramedFile`.
// =============================================================================

#include <cstdint>
#include <filesystem>
#include <string>

#include "common/base/status.hpp"
#include "sidecar/sidecar_binary_frame.hpp"
#include "vector_index/hnsw_graph.hpp"

namespace rocksql {

// Persisted manifest state stored in `<artifact_dir>/manifest.bin`.
struct VectorIndexManifest {
  uint64_t artifact_id = 0;
  uint64_t active_gen = 0;
  uint64_t applied_ts = 0;
  // Minimum MVCC snapshot `read_ts` that may safely use this index. Advanced
  // to `snap_ts` on full snapshot rebuilds (`RESYNC_REQUIRED` or history-pruned
  // recovery) so older `REPEATABLE READ` / `SERIALIZABLE` snapshots fall back
  // transparently to exact scan instead of missing rows deleted/updated after
  // their snapshot.
  uint64_t min_visible_snapshot_ts = 0;
  uint16_t dim = 0;
  uint16_t m = 16;
  uint16_t ef_construction = 64;
  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  HnswVectorEncoding encoding = HnswVectorEncoding::FLOAT32_RAW;

  bool operator==(const VectorIndexManifest&) const = default;
};

// Decoded result of loading a `.hnsw` snapshot file.
struct LoadedHnswSnapshot {
  HnswGraph graph;
  uint64_t applied_ts = 0;
  uint64_t artifact_id = 0;
};

namespace hnsw_format {

inline constexpr size_t kGraphMetaBytes = 56u;
inline constexpr size_t kGraphHeaderBytes =
    sidecar_frame::kFrameHeaderBytes + kGraphMetaBytes;
inline constexpr size_t kManifestPayloadBytes = 44u;
inline constexpr size_t kManifestBytes =
    sidecar_frame::kFrameOverheadBytes + kManifestPayloadBytes;
inline constexpr uint32_t kGraphFormatVersion = 2u;
inline constexpr uint32_t kManifestFormatVersion = 2u;

// Returns `<artifact_dir>/graph_<gen>.hnsw`.
[[nodiscard]] std::filesystem::path GraphFilePath(
    const std::filesystem::path& artifact_dir, uint64_t gen);

// Returns `<artifact_dir>/manifest.bin`.
[[nodiscard]] std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir);

// Durably writes `graph` to `dest_path` via
// `sidecar_frame::FinalizeAndWriteFramedFile`, embedding
// `artifact_id`, `applied_ts`, and an end-to-end XXH3-64 payload checksum.
[[nodiscard]] Status SaveGraphToFile(const std::filesystem::path& dest_path,
                                     const HnswGraph& graph,
                                     uint64_t artifact_id, uint64_t applied_ts);

// Reads and validates a `.hnsw` file (magic, format version, encoding, payload
// length, XXH3-64 checksum, and graph adjacency invariants).
[[nodiscard]] Result<LoadedHnswSnapshot> LoadGraphFromFile(
    const std::filesystem::path& path);

// Atomically persists `manifest` to `<artifact_dir>/manifest.bin`.
[[nodiscard]] Status SaveManifest(const std::filesystem::path& artifact_dir,
                                  const VectorIndexManifest& manifest);

// Reads and verifies `<artifact_dir>/manifest.bin`.
[[nodiscard]] Result<VectorIndexManifest> LoadManifest(
    const std::filesystem::path& artifact_dir);

}  // namespace hnsw_format
}  // namespace rocksql
