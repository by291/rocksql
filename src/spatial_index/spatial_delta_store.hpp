#pragma once

// =============================================================================
// spatial_index/spatial_delta_store.hpp — Multi-Version Post-Checkpoint Delta
// =============================================================================
//
// Stores post-checkpoint committed geometry mutations (`PUT`, `EMPTY_VAL`,
// `NULL_VAL`, `DELETE_ROW`) as per-PK version chains sorted by descending
// `commit_ts`.
//
// Design Invariants:
//   - Zero polygon bloat: stores ONLY 32-byte `BBox2D` + 4-byte `srid` +
//     `commit_ts` + 1-byte op per mutation, never full WKB geometry payloads.
//   - Exact MVCC visibility: concurrent `REPEATABLE READ` / `SERIALIZABLE`
//     readers at `read_ts` observe each PK's newest version with
//     `commit_ts <= read_ts`, keeping `has_empty`, `uniform_srid`, and
//     `extent_bbox` consistent at every point in time.
//   - Non-destructive compaction pruning: `PruneAtOrBelow(cutoff_ts)` removes
//     only versions `<= cutoff_ts`, preserving concurrent newer deltas
//     (`> cutoff_ts`) arriving while off-lock compaction runs.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/types/geometry_types.hpp"
#include "spatial_index/spatial_segment.hpp"

namespace rocksql {

struct SpatialDeltaPkHash {
  using is_transparent = void;
  using is_avalanching = void;
  [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
    return ankerl::unordered_dense::hash<std::string_view>{}(sv);
  }
};

using SpatialDeltaPkSet =
    ankerl::unordered_dense::set<std::string, SpatialDeltaPkHash,
                                 std::equal_to<>>;

// Mutation kind recorded in `SpatialDeltaStore`.
enum class SpatialDeltaOp : uint8_t {
  PUT = 0,         // Non-NULL, non-EMPTY geometry (valid bbox + srid)
  EMPTY_VAL = 1,   // Non-NULL EMPTY geometry (srid tracked; not in tree)
  NULL_VAL = 2,    // SQL NULL geometry (supersedes prior base item)
  DELETE_ROW = 3,  // Row deleted (supersedes prior base item)
};

// Single committed MVCC version of a geometry cell (zero WKB payload).
struct SpatialDeltaVersion {
  uint64_t commit_ts = 0;
  SpatialDeltaOp op = SpatialDeltaOp::PUT;
  int32_t srid = 0;
  BBox2D bbox{};
};

// Live searchable delta entry returned by `CollectVisibleSnapshot`.
struct SpatialDeltaLiveEntry {
  std::string logical_pk;
  int32_t srid = 0;
  BBox2D bbox{};
};

// Latest visible state of one PK at or below a compaction cutoff timestamp.
struct SpatialDeltaKeyState {
  std::string logical_pk;
  SpatialDeltaVersion latest;
};

// Full point-in-time delta snapshot assembled for `SpatialIndex::SnapshotForSearch`.
struct SpatialDeltaVisibleSnapshot {
  std::vector<SpatialDeltaLiveEntry> live_entries;
  SpatialDeltaPkSet superseded_pks;
  bool has_empty = false;
  int32_t uniform_srid = 0;
  BBox2D extent_bbox = EmptySpatialBBox();
};

// Multi-version per-PK delta store holding post-checkpoint geometry header
// mutations prior to `.rtree` compaction. Externally synchronized by
// `SpatialIndex`.
class SpatialDeltaStore {
 public:
  SpatialDeltaStore() = default;
  SpatialDeltaStore(const SpatialDeltaStore&) = default;
  SpatialDeltaStore& operator=(const SpatialDeltaStore&) = default;

  SpatialDeltaStore(SpatialDeltaStore&& other) noexcept
      : chains_(std::move(other.chains_)),
        version_count_(std::exchange(other.version_count_, 0u)),
        estimated_bytes_(std::exchange(other.estimated_bytes_, 0u)) {}

  SpatialDeltaStore& operator=(SpatialDeltaStore&& other) noexcept {
    if (this != &other) {
      chains_ = std::move(other.chains_);
      version_count_ = std::exchange(other.version_count_, 0u);
      estimated_bytes_ = std::exchange(other.estimated_bytes_, 0u);
    }
    return *this;
  }

  ~SpatialDeltaStore() = default;

  // Appends a committed non-NULL, non-EMPTY geometry mutation.
  void ApplyPut(std::string_view logical_pk, uint64_t commit_ts, int32_t srid,
                const BBox2D& bbox);

  // Appends a committed non-NULL EMPTY geometry mutation (tracks `srid` and
  // `has_empty` without creating a searchable bounding box entry).
  void ApplyEmpty(std::string_view logical_pk, uint64_t commit_ts,
                  int32_t srid);

  // Appends a committed SQL `NULL` geometry mutation (supersedes base item).
  void ApplyNull(std::string_view logical_pk, uint64_t commit_ts);

  // Appends a committed `DELETE` tombstone (supersedes base item).
  void ApplyDelete(std::string_view logical_pk, uint64_t commit_ts);

  // Returns the newest version of `logical_pk` with `commit_ts <= read_ts`,
  // or `nullptr` if no delta version exists at or before `read_ts`.
  [[nodiscard]] const SpatialDeltaVersion* ResolveVisible(
      std::string_view logical_pk, uint64_t read_ts) const noexcept;

  // Returns true iff `logical_pk` has ANY delta version `<= read_ts`.
  [[nodiscard]] bool IsSupersededAt(std::string_view logical_pk,
                                    uint64_t read_ts) const noexcept {
    return ResolveVisible(logical_pk, read_ts) != nullptr;
  }

  // Collects every live `PUT` entry, all `superseded_pks`, `has_empty`,
  // `uniform_srid`, and `extent_bbox` visible at `read_ts`.
  void CollectVisibleSnapshot(uint64_t read_ts,
                              SpatialDeltaVisibleSnapshot* out) const;

  void CollectVisibleSnapshot(
      uint64_t read_ts, std::vector<SpatialDeltaLiveEntry>* live_entries_out,
      SpatialDeltaPkSet* superseded_pks_out, bool* has_empty_out,
      int32_t* uniform_srid_out, BBox2D* extent_bbox_out) const;

  // Returns the newest visible version with `commit_ts <= max_ts` for each PK
  // that has at least one mutation at or below `max_ts`.
  [[nodiscard]] std::vector<SpatialDeltaKeyState> SnapshotLatestUpTo(
      uint64_t max_ts) const;

  // Returns true iff any PK has at least one mutation with `commit_ts <= max_ts`.
  [[nodiscard]] bool HasMutationUpTo(uint64_t max_ts) const noexcept;

  // Removes all versions with `commit_ts <= cutoff_ts`, preserving any newer
  // concurrent versions (`> cutoff_ts`).
  void PruneAtOrBelow(uint64_t cutoff_ts) noexcept;

  // Clears all stored delta versions and resets byte accounting.
  void Clear() noexcept;

  [[nodiscard]] size_t KeyCount() const noexcept { return chains_.size(); }
  [[nodiscard]] size_t VersionCount() const noexcept { return version_count_; }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept {
    return estimated_bytes_;
  }
  [[nodiscard]] bool Empty() const noexcept { return chains_.empty(); }

 private:
  void InsertVersion(std::string_view logical_pk, SpatialDeltaVersion ver);

  ankerl::unordered_dense::map<std::string, std::vector<SpatialDeltaVersion>,
                               SpatialDeltaPkHash, std::equal_to<>>
      chains_;
  size_t version_count_ = 0;
  uint64_t estimated_bytes_ = 0;
};

}  // namespace rocksql
