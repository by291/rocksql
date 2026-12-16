#pragma once

// =============================================================================
// graph_index/graph_format.hpp — Checksummed Binary `.graph` & Manifest Codec
// =============================================================================
//
// Defines the versioned, XXH3-64 checksum-verified little-endian binary disk
// layout for persistent CSR/CSC graph index artifacts under
// `<data_dir>/graph_index/g_<artifact_id>/`:
//   - `seg_<gen>.graph` (Format v2):
//       * Fixed 104-byte header (`magic = "RSQLGRPH"`, `version = 2`, flags:
//         directed / has_weights / has_labels / omit_create_ts / omit_delete_ts,
//         `key_kind`, `artifact_id`, `applied_ts`, counts, 5 section offsets)
//       * Section 1: Strictly ascending Node Dictionary (`INT64`/`UUID`/`TEXT`)
//       * Section 2: Strictly ascending Label Dictionary (`TEXT` offsets + arena)
//       * Section 3: Forward CSR (`out_offsets`, `out_dst_vids`, `out_edge_ids`,
//         optional `out_weights`, optional `out_label_ids`)
//       * Section 4: Reverse CSC (`in_*`, present only when `directed == true`)
//       * Section 5: Compact Logical Edge MVCC (`uniform_create_ts` 8B when
//         `omit_create_ts`, else `edge_create_ts[E]`; 0B when `omit_delete_ts`,
//         else `edge_delete_ts[E]`) + ascending `logical_pk` offsets & byte arena
//       * Fixed 8-byte trailer: `XXH3-64` checksum over `[0 .. file_size - 8)`
//   - `manifest.bin`:
//       * Fixed 96-byte descriptor (`magic = "RSQLGMNF"`, `version = 1`,
//         schema flags, `artifact_id`, `active_gen`, `applied_ts`,
//         `durable_applied_ts`, `min_visible_snapshot_ts`, `node_count`,
//         `live_edge_count`, `deleted_edge_count`, `XXH3-64` checksum)
//
// All writes use `atomic_file::WriteFileAtomically` (`tmp -> fsync -> rename ->
// dir fsync`). Zero Protobuf or raw POSIX I/O dependencies.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/` and `graph_index/graph_segment.hpp`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <filesystem>

#include "common/base/status.hpp"
#include "graph_index/graph_segment.hpp"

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

inline constexpr size_t kSegmentHeaderBytes = 104;
inline constexpr size_t kSegmentFooterBytes = 8;
inline constexpr size_t kManifestBytes = 96;
inline constexpr uint32_t kSegmentFormatVersion = 2;
inline constexpr uint32_t kManifestFormatVersion = 1;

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
