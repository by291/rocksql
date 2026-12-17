#pragma once

// =============================================================================
// spatial_index/spatial_segment.hpp — Persistent `.rtree` Segment & Manifest
// =============================================================================
//
// Defines the versioned, XXH3-64-checksummed immutable binary disk format and
// in-memory representation for RockSQL's persistent STR-Tree spatial indexes
// under `<data_dir>/spatial_index/si_<artifact_id>/`:
//   - `tree_<gen>.rtree` (all fields Little-Endian):
//       * 80-byte header: magic `"RSRT"`, version `1`, `node_capacity`,
//         `node_count`, `item_count`, `empty_count`, `uniform_srid`, `flags=0`,
//         `extent_bbox` (32B), `pk_blob_bytes`, `reserved=0`.
//       * Body: `StrTreeNode[node_count]`, `StrTreeItem[item_count]`,
//         `pk_offsets[item_count + 1]` (`uint32_t LE`), `pk_bytes[pk_blob_bytes]`.
//       * 16-byte trailer: `xxh3_64` over Header + Body, magic `"RSRT"`, `pad=0`.
//   - `manifest.bin`:
//       * `[magic "RSMF"(4B) | version=1(u32) | applied_ts(u64) |
//          min_visible_snapshot_ts(u64) | active_gen(u64) | item_count(u64) |
//          empty_count(u64) | filename_len(u32) | filename | xxh3_64(u64)]`,
//         written atomically via `atomic_file::WriteFileAtomically`.
//
// Dependency Invariant (Rule 3k):
//   Depends ONLY on C++20 standard headers and `common/{base,types}/`.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/str_tree.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Spatial Summary Helpers (`uniform_srid` & `extent_bbox`)
// -----------------------------------------------------------------------------

// Combines an accumulated SRID summary (`0` = none/unspecified-only, `> 0` =
// single non-zero SRID, `-1` = mixed non-zero SRIDs) with `incoming`.
[[nodiscard]] constexpr int32_t CombineSridSummary(int32_t current,
                                                   int32_t incoming) noexcept {
  if (incoming == 0) {
    return current;
  }
  if (current == 0) {
    return incoming;
  }
  if (current == incoming) {
    return current;
  }
  return -1;
}

// Returns the empty sentinel bounding box `{+inf, +inf, -inf, -inf}` which acts
// as the identity element under `UnionBBox`.
[[nodiscard]] constexpr BBox2D EmptySpatialBBox() noexcept {
  const double inf = std::numeric_limits<double>::infinity();
  return BBox2D{inf, inf, -inf, -inf};
}

// Computes the tightest axis-aligned bounding box enclosing both `a` and `b`.
[[nodiscard]] inline BBox2D UnionBBox(const BBox2D& a,
                                      const BBox2D& b) noexcept {
  return BBox2D{
      std::min(a.min_x, b.min_x),
      std::min(a.min_y, b.min_y),
      std::max(a.max_x, b.max_x),
      std::max(a.max_y, b.max_y),
  };
}

// -----------------------------------------------------------------------------
// Spatial Format Constants, Paths & Atomic Manifest
// -----------------------------------------------------------------------------

namespace spatial_format {

inline constexpr size_t kRtreeHeaderBytes = 80;
inline constexpr size_t kRtreeTrailerBytes = 16;
inline constexpr uint16_t kRtreeFormatVersion = 1;
inline constexpr uint32_t kManifestFormatVersion = 1;

// Returns `"tree_<gen>.rtree"`.
[[nodiscard]] std::string TreeFileName(uint64_t gen);

// Returns `<artifact_dir>/tree_<gen>.rtree`.
[[nodiscard]] std::filesystem::path TreeFilePath(
    const std::filesystem::path& artifact_dir, uint64_t gen);

// Returns `<artifact_dir>/manifest.bin`.
[[nodiscard]] std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir);

}  // namespace spatial_format

// Persisted checkpoint metadata stored in `<artifact_dir>/manifest.bin`.
struct SpatialManifest {
  uint64_t applied_ts = 0;
  uint64_t min_visible_snapshot_ts = 0;
  uint64_t active_gen = 0;
  uint64_t item_count = 0;
  uint64_t empty_count = 0;
  std::string tree_filename;

  bool operator==(const SpatialManifest&) const = default;
};

// Atomically persists `manifest` to `<dir>/manifest.bin` with an end-to-end
// XXH3-64 checksum via `WriteFileAtomically`.
[[nodiscard]] Status WriteSpatialManifestAtomic(
    const std::filesystem::path& dir, const SpatialManifest& manifest);

// Reads and verifies `<dir>/manifest.bin` (magic, format version, filename
// safety, exact length, and XXH3-64 checksum).
[[nodiscard]] Result<SpatialManifest> LoadSpatialManifest(
    const std::filesystem::path& dir);

// -----------------------------------------------------------------------------
// Immutable `.rtree` Segment
// -----------------------------------------------------------------------------

// Input pair used to bulk-pack a `SpatialSegment` via `BuildFromEntries`.
struct SpatialSegmentEntry {
  std::string logical_pk;
  BBox2D bbox{};
};

// Immutable spatial STR-Tree segment pairing a packed `StrTree` with a dense,
// zero-copy primary-key arena indexed by `StrTreeItem::payload_id`.
class SpatialSegment {
 public:
  // Packs `entries` into a flat `StrTree` with `node_capacity` and attaches
  // exact checkpoint parity metadata (`empty_count`, `uniform_srid`).
  [[nodiscard]] static Result<std::shared_ptr<SpatialSegment>> BuildFromEntries(
      uint16_t node_capacity, std::vector<SpatialSegmentEntry> entries,
      uint64_t empty_count, int32_t uniform_srid);

  // Durably writes this segment in `.rtree` format (80B header + flat STR-Tree
  // + `pk_offsets` + `pk_bytes` + 16B XXH3-64 trailer) via `WriteFileAtomically`.
  [[nodiscard]] Status SaveToFile(const std::filesystem::path& path) const;

  // Reads and validates a `.rtree` file (magic, version, XXH3-64 checksum,
  // structural `StrTree::FromRawBuffers` bounds, header `extent_bbox`, and
  // monotonic `pk_offsets`).
  [[nodiscard]] static Result<std::shared_ptr<SpatialSegment>> LoadFromFile(
      const std::filesystem::path& path);

  [[nodiscard]] const StrTree& tree() const noexcept { return tree_; }

  // Returns the encoded `logical_pk` slice for `payload_id`, or an empty view
  // if `payload_id >= item_count()`.
  [[nodiscard]] std::string_view GetPk(uint64_t payload_id) const noexcept;

  [[nodiscard]] uint64_t item_count() const noexcept {
    return tree_.item_count();
  }
  [[nodiscard]] uint64_t empty_count() const noexcept { return empty_count_; }
  [[nodiscard]] int32_t uniform_srid() const noexcept { return uniform_srid_; }
  [[nodiscard]] const BBox2D& extent_bbox() const noexcept {
    return tree_.extent_bbox();
  }
  [[nodiscard]] uint16_t node_capacity() const noexcept {
    return tree_.node_capacity();
  }
  [[nodiscard]] uint64_t pk_blob_bytes() const noexcept {
    return pk_bytes_.size();
  }
  [[nodiscard]] bool empty() const noexcept { return tree_.empty(); }

  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept;

 private:
  SpatialSegment(StrTree tree, std::vector<uint32_t> pk_offsets,
                 std::string pk_bytes, uint64_t empty_count,
                 int32_t uniform_srid) noexcept
      : tree_(std::move(tree)),
        pk_offsets_(std::move(pk_offsets)),
        pk_bytes_(std::move(pk_bytes)),
        empty_count_(empty_count),
        uniform_srid_(uniform_srid) {}

  StrTree tree_;
  std::vector<uint32_t> pk_offsets_;
  std::string pk_bytes_;
  uint64_t empty_count_ = 0;
  int32_t uniform_srid_ = 0;
};

}  // namespace rocksql
