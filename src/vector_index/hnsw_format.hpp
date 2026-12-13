#pragma once

// =============================================================================
// vector_index/hnsw_format.hpp — Persistent `.hnsw` Graph & Manifest Format
// =============================================================================
//
// Defines the versioned, checksum-verified binary disk layout for persistent
// HNSW vector index artifacts under `<data_dir>/vector_index/v_<artifact_id>/`:
//   - `graph_<gen>.hnsw`: fixed 80-byte little-endian header (with reserved
//     `encoding` byte for future quantization formats) followed by contiguous
//     sections (`vectors`, `is_zero_norm`, `level0_links`, `node_levels`,
//     `upper_links`, `node_mvcc`, `pk_keys`) verified end-to-end by an XXH3-64
//     payload checksum.
//   - `manifest.bin`: fixed 56-byte little-endian metadata descriptor recording
//     the active generation (`active_gen`), durable `applied_ts`, `artifact_id`,
//     `dim`, and XXH3-64 checksum, committed atomically via
//     `atomic_file::WriteFileAtomically`.
// =============================================================================

#include <cstdint>
#include <filesystem>
#include <string>

#include "common/base/status.hpp"
#include "vector_index/hnsw_graph.hpp"

namespace rocksql {

// Vector payload encoding tag inside `.hnsw` headers (reserved for future
// quantization such as FP16/SQ8/PQ without breaking existing files).
enum class HnswVectorEncoding : uint8_t {
  FLOAT32_RAW = 0,
};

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

  bool operator==(const VectorIndexManifest&) const = default;
};

// Decoded result of loading a `.hnsw` snapshot file.
struct LoadedHnswSnapshot {
  HnswGraph graph;
  uint64_t applied_ts = 0;
  uint64_t artifact_id = 0;
};

namespace hnsw_format {

inline constexpr size_t kGraphHeaderBytes = 80;
inline constexpr size_t kManifestBytes = 64;
inline constexpr uint32_t kGraphFormatVersion = 1;
inline constexpr uint32_t kManifestFormatVersion = 1;

// Returns `<artifact_dir>/graph_<gen>.hnsw`.
[[nodiscard]] std::filesystem::path GraphFilePath(
    const std::filesystem::path& artifact_dir, uint64_t gen);

// Returns `<artifact_dir>/manifest.bin`.
[[nodiscard]] std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir);

// Durably writes `graph` to `dest_path` using `WriteFileAtomically`, embedding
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
