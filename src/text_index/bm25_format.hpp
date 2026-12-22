#pragma once

// =============================================================================
// text_index/bm25_format.hpp — Persistent `.bm25` Inverted Segment & Manifest
// =============================================================================
//
// Defines the versioned, XXH3-64 checksum-verified binary disk layout for
// persistent BM25/BM25F and trigram full-text index artifacts under
// `<data_dir>/text_index/t_<artifact_id>/`. Both files are wrapped in the
// canonical 32-byte `SidecarBinaryFrame` v2 envelope (`[0..8) magic8 |
// [8..12) version=2 | [12..16) flags=0 | [16..24) payload_bytes | payload |
// 8B XXH3-64 trailer`):
//
//   - `seg_<gen>.bm25` (magic `"RSQBM252"`, version `2`, flags `0`):
//       * Payload [0..56) metadata (little-endian):
//           [0] tokenizer (u8), [1] num_fields (u8), [2] index_mode (u8),
//           [3] mode_flags (u8), [4..8) k1 (f32), [8..12) b (f32),
//           [12..16) reserved (u32 = 0), [16..24) num_docs (u64),
//           [24..32) live_docs (u64), [32..40) total_weighted_len (f64),
//           [40..48) applied_ts (u64), [48..56) artifact_id (u64).
//       * Payload [56..end) sections: `field_weights`, `doc_table`,
//         `term_dict`, `posting_blocks`, and flat postings/positions blobs.
//
//   - `manifest.bin` (magic `"RSQTMAN2"`, version `2`, flags `0`):
//       * 48-byte payload inside the 32-byte `SidecarBinaryFrame` envelope
//         (80 bytes total on disk):
//           [0] tokenizer (u8), [1] num_fields (u8), [2] index_mode (u8),
//           [3] mode_flags (u8), [4..8) k1 (f32), [8..12) b (f32),
//           [12..16) reserved (u32 = 0), [16..24) artifact_id (u64),
//           [24..32) active_gen (u64), [32..40) applied_ts (u64),
//           [40..48) min_visible_snapshot_ts (u64).
//       * Committed atomically via `sidecar_frame::FinalizeAndWriteFramedFile`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <filesystem>

#include "common/base/status.hpp"
#include "sidecar/sidecar_binary_frame.hpp"
#include "text_index/bm25_segment.hpp"

namespace rocksql {

// Persisted manifest state stored in `<artifact_dir>/manifest.bin`.
struct TextIndexManifest {
  uint64_t artifact_id = 0;
  uint64_t active_gen = 0;
  uint64_t applied_ts = 0;
  // Minimum MVCC snapshot `read_ts` that may safely use this index. Advanced
  // to `snap_ts` on full snapshot rebuilds (`RESYNC_REQUIRED` or history-pruned
  // recovery) so older `REPEATABLE READ` / `SERIALIZABLE` snapshots fall back
  // transparently to exact scan instead of missing rows deleted/updated after
  // their snapshot.
  uint64_t min_visible_snapshot_ts = 0;
  TextTokenizerKind tokenizer = TextTokenizerKind::STANDARD;
  uint8_t num_fields = 1;
  float k1 = 1.2f;
  float b = 0.75f;
  TextIndexMode index_mode = TextIndexMode::BM25;
  uint8_t gram_size = 3;
  bool cjk_bigram = true;

  bool operator==(const TextIndexManifest&) const = default;
};

// Decoded result of loading a `.bm25` segment file.
struct LoadedBm25Snapshot {
  Bm25Segment segment;
  uint64_t applied_ts = 0;
  uint64_t artifact_id = 0;
};

namespace bm25_format {

inline constexpr size_t kSegmentMetaBytes = 56u;
inline constexpr size_t kSegmentHeaderBytes =
    sidecar_frame::kFrameHeaderBytes + kSegmentMetaBytes;
inline constexpr size_t kManifestPayloadBytes = 48u;
inline constexpr size_t kManifestBytes =
    sidecar_frame::kFrameOverheadBytes + kManifestPayloadBytes;
inline constexpr uint32_t kSegmentFormatVersion = 2u;
inline constexpr uint32_t kManifestFormatVersion = 2u;

// Returns `<artifact_dir>/seg_<gen>.bm25`.
[[nodiscard]] std::filesystem::path SegmentFilePath(
    const std::filesystem::path& artifact_dir, uint64_t gen);

// Returns `<artifact_dir>/manifest.bin`.
[[nodiscard]] std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir);

// Durably writes `segment` to `dest_path` via
// `sidecar_frame::FinalizeAndWriteFramedFile`,
// embedding `artifact_id`, `applied_ts`, and an XXH3-64 payload checksum.
[[nodiscard]] Status SaveSegmentToFile(const std::filesystem::path& dest_path,
                                       const Bm25Segment& segment,
                                       uint64_t artifact_id,
                                       uint64_t applied_ts);

// Reads and validates a `.bm25` file (magic, format version, parameters,
// payload length, XXH3-64 checksum, and block/doc/term invariants).
[[nodiscard]] Result<LoadedBm25Snapshot> LoadSegmentFromFile(
    const std::filesystem::path& path);

// Atomically persists `manifest` to `<artifact_dir>/manifest.bin`.
[[nodiscard]] Status SaveManifest(const std::filesystem::path& artifact_dir,
                                  const TextIndexManifest& manifest);

// Reads and verifies `<artifact_dir>/manifest.bin`.
[[nodiscard]] Result<TextIndexManifest> LoadManifest(
    const std::filesystem::path& artifact_dir);

}  // namespace bm25_format
}  // namespace rocksql
