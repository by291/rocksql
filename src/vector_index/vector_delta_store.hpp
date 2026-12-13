#pragma once

// =============================================================================
// vector_index/vector_delta_store.hpp — Multi-Version Post-Checkpoint Delta
// =============================================================================
//
// Mirrors `columnar/delta_store.hpp` for HNSW vector indexes: stores recent
// post-checkpoint committed vector mutations (`PUT`, `NULL`-vector `PUT`, and
// `DELETE`) as per-PK version chains ordered by descending `commit_ts`.
//
// Why Multi-Version Chains Matter:
//   - Concurrent `REPEATABLE READ` / `SERIALIZABLE` queries reading at an older
//     `read_ts` observe the exact version with largest `commit_ts <= read_ts`
//     (never seeing newer post-snapshot updates/deletes).
//   - Any PK with a visible delta version at `read_ts` supersedes older
//     base-graph nodes for that same PK, guaranteeing zero duplicate or stale
//     candidates when merging base HNSW hits with delta candidates.
// =============================================================================

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"

namespace rocksql {

struct VectorDeltaPkHash {
  using is_transparent = void;
  using is_avalanching = void;
  [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
    return ankerl::unordered_dense::hash<std::string_view>{}(sv);
  }
};

using VectorDeltaPkSet =
    ankerl::unordered_dense::set<std::string, VectorDeltaPkHash,
                                 std::equal_to<>>;

struct VectorDeltaVersion {
  uint64_t commit_ts = 0;
  bool is_delete = false;
  bool is_null_vec = false;
  std::vector<float> vec;
};

struct VectorDeltaCandidate {
  std::string logical_pk;
  float graph_distance = 0.0f;
};

// Multi-version per-PK delta store holding post-checkpoint vector mutations
// prior to graph merge/compaction. Externally synchronized by `VectorIndex`.
class VectorDeltaStore {
 public:
  // Appends a committed `PUT` mutation for `logical_pk` at `commit_ts`.
  // Passing `std::nullopt` records a `NULL` vector value (which supersedes any
  // prior non-NULL vector at `read_ts >= commit_ts` without being searchable).
  void ApplyPut(std::string_view logical_pk, uint64_t commit_ts,
                std::optional<std::span<const float>> vec);

  // Appends a committed `DELETE` tombstone for `logical_pk` at `commit_ts`.
  void ApplyDelete(std::string_view logical_pk, uint64_t commit_ts);

  // Resolves the newest version of `logical_pk` with `commit_ts <= read_ts`,
  // or `nullptr` if no delta version exists at or before `read_ts`.
  [[nodiscard]] const VectorDeltaVersion* ResolveVisible(
      std::string_view logical_pk, uint64_t read_ts) const noexcept;

  // Returns true iff `logical_pk` has ANY delta version with `commit_ts <=
  // read_ts` (so a base-graph node for `logical_pk` is superseded).
  [[nodiscard]] bool IsSupersededAt(std::string_view logical_pk,
                                    uint64_t read_ts) const noexcept {
    return ResolveVisible(logical_pk, read_ts) != nullptr;
  }

  // Evaluates exact SIMD graph distance against `query` for every PK whose
  // newest visible version at `read_ts` is a live, non-NULL vector, appending
  // matching candidates into `out` sorted by ascending `graph_distance`.
  // When `superseded_pks_out != nullptr`, also populates every PK that has ANY
  // delta version with `commit_ts <= read_ts` (live, NULL, or deleted) so
  // base-graph nodes for those PKs are suppressed.
  void CollectVisibleCandidates(
      uint64_t read_ts, std::span<const float> query,
      VectorDistanceMetric metric, uint16_t dim,
      std::vector<VectorDeltaCandidate>* out,
      VectorDeltaPkSet* superseded_pks_out = nullptr) const;

  // Returns every `(logical_pk, version)` pair with `commit_ts <= max_ts`
  // sorted chronologically by ascending `commit_ts` for graph compaction.
  [[nodiscard]] std::vector<std::pair<std::string, VectorDeltaVersion>>
  SnapshotChronologicalUpTo(uint64_t max_ts) const;

  // Removes all delta versions with `commit_ts <= cutoff_ts`, preserving any
  // newer concurrent versions that arrived while compaction ran off-lock.
  void PruneAtOrBelow(uint64_t cutoff_ts) noexcept;

  // Clears all stored delta versions (invoked after merging into a compacted
  // checkpointed `HnswGraph`).
  void Clear() noexcept;

  [[nodiscard]] size_t KeyCount() const noexcept { return chains_.size(); }
  [[nodiscard]] size_t VersionCount() const noexcept { return version_count_; }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept {
    return estimated_bytes_;
  }
  [[nodiscard]] bool Empty() const noexcept { return chains_.empty(); }

 private:
  struct TransparentStringHash {
    using is_transparent = void;
    using is_avalanching = void;
    [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
      return ankerl::unordered_dense::hash<std::string_view>{}(sv);
    }
  };

  void InsertVersion(std::string_view logical_pk, VectorDeltaVersion ver);

  ankerl::unordered_dense::map<std::string, std::vector<VectorDeltaVersion>,
                               TransparentStringHash, std::equal_to<>>
      chains_;
  size_t version_count_ = 0;
  uint64_t estimated_bytes_ = 0;
};

}  // namespace rocksql
