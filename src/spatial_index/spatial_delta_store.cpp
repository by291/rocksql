// =============================================================================
// spatial_index/spatial_delta_store.cpp — Multi-Version Post-Checkpoint Delta
// =============================================================================

#include "spatial_index/spatial_delta_store.hpp"

#include <algorithm>

namespace rocksql {

void SpatialDeltaStore::ApplyPut(std::string_view logical_pk,
                                 uint64_t commit_ts, int32_t srid,
                                 const BBox2D& bbox) {
  map_.InsertVersion(logical_pk, SpatialDeltaVersion{
                                     .commit_ts = commit_ts,
                                     .op = SpatialDeltaOp::PUT,
                                     .srid = srid,
                                     .bbox = bbox,
                                 });
}

void SpatialDeltaStore::ApplyEmpty(std::string_view logical_pk,
                                   uint64_t commit_ts, int32_t srid) {
  map_.InsertVersion(logical_pk, SpatialDeltaVersion{
                                     .commit_ts = commit_ts,
                                     .op = SpatialDeltaOp::EMPTY_VAL,
                                     .srid = srid,
                                     .bbox = EmptySpatialBBox(),
                                 });
}

void SpatialDeltaStore::ApplyNull(std::string_view logical_pk,
                                  uint64_t commit_ts) {
  map_.InsertVersion(logical_pk, SpatialDeltaVersion{
                                     .commit_ts = commit_ts,
                                     .op = SpatialDeltaOp::NULL_VAL,
                                     .srid = 0,
                                     .bbox = EmptySpatialBBox(),
                                 });
}

void SpatialDeltaStore::ApplyDelete(std::string_view logical_pk,
                                    uint64_t commit_ts) {
  map_.InsertVersion(logical_pk, SpatialDeltaVersion{
                                     .commit_ts = commit_ts,
                                     .op = SpatialDeltaOp::DELETE_ROW,
                                     .srid = 0,
                                     .bbox = EmptySpatialBBox(),
                                 });
}

const SpatialDeltaVersion* SpatialDeltaStore::ResolveVisible(
    std::string_view logical_pk, uint64_t read_ts) const noexcept {
  return map_.ResolveVisible(logical_pk, read_ts);
}

void SpatialDeltaStore::CollectVisibleSnapshot(
    uint64_t read_ts, SpatialDeltaVisibleSnapshot* out) const {
  if (out == nullptr) {
    return;
  }
  CollectVisibleSnapshot(read_ts, &out->live_entries, &out->superseded_pks,
                         &out->has_empty, &out->uniform_srid,
                         &out->extent_bbox);
}

void SpatialDeltaStore::CollectVisibleSnapshot(
    uint64_t read_ts, std::vector<SpatialDeltaLiveEntry>* live_entries_out,
    SpatialDeltaPkSet* superseded_pks_out, bool* has_empty_out,
    int32_t* uniform_srid_out, BBox2D* extent_bbox_out) const {
  if (live_entries_out != nullptr) {
    live_entries_out->clear();
  }
  if (superseded_pks_out != nullptr) {
    superseded_pks_out->clear();
  }
  if (has_empty_out != nullptr) {
    *has_empty_out = false;
  }
  if (uniform_srid_out != nullptr) {
    *uniform_srid_out = 0;
  }
  if (extent_bbox_out != nullptr) {
    *extent_bbox_out = EmptySpatialBBox();
  }

  if (map_.Empty()) {
    return;
  }

  bool any_empty = false;
  int32_t srid_summary = 0;
  BBox2D extent = EmptySpatialBBox();

  for (const auto& [pk, chain] : map_.chains()) {
    const SpatialDeltaVersion* visible = nullptr;
    for (const SpatialDeltaVersion& v : chain) {
      if (v.commit_ts <= read_ts) {
        visible = &v;
        break;
      }
    }
    if (visible == nullptr) {
      continue;
    }

    if (superseded_pks_out != nullptr) {
      superseded_pks_out->insert(pk);
    }

    switch (visible->op) {
      case SpatialDeltaOp::PUT:
        if (live_entries_out != nullptr) {
          live_entries_out->push_back(SpatialDeltaLiveEntry{
              .logical_pk = pk,
              .srid = visible->srid,
              .bbox = visible->bbox,
          });
        }
        srid_summary = CombineSridSummary(srid_summary, visible->srid);
        extent = UnionBBox(extent, visible->bbox);
        break;

      case SpatialDeltaOp::EMPTY_VAL:
        any_empty = true;
        srid_summary = CombineSridSummary(srid_summary, visible->srid);
        break;

      case SpatialDeltaOp::NULL_VAL:
      case SpatialDeltaOp::DELETE_ROW:
        break;
    }
  }

  if (live_entries_out != nullptr) {
    std::sort(live_entries_out->begin(), live_entries_out->end(),
              [](const SpatialDeltaLiveEntry& a,
                 const SpatialDeltaLiveEntry& b) {
                return a.logical_pk < b.logical_pk;
              });
  }
  if (has_empty_out != nullptr) {
    *has_empty_out = any_empty;
  }
  if (uniform_srid_out != nullptr) {
    *uniform_srid_out = srid_summary;
  }
  if (extent_bbox_out != nullptr) {
    *extent_bbox_out = extent;
  }
}

std::vector<SpatialDeltaKeyState> SpatialDeltaStore::SnapshotLatestUpTo(
    uint64_t max_ts) const {
  std::vector<SpatialDeltaKeyState> out;
  out.reserve(map_.KeyCount());

  for (const auto& [pk, chain] : map_.chains()) {
    for (const SpatialDeltaVersion& v : chain) {
      if (v.commit_ts <= max_ts) {
        out.push_back(SpatialDeltaKeyState{
            .logical_pk = pk,
            .latest = v,
        });
        break;
      }
    }
  }

  std::sort(out.begin(), out.end(),
            [](const SpatialDeltaKeyState& a, const SpatialDeltaKeyState& b) {
              return a.logical_pk < b.logical_pk;
            });
  return out;
}

bool SpatialDeltaStore::HasMutationUpTo(uint64_t max_ts) const noexcept {
  for (const auto& [pk, chain] : map_.chains()) {
    (void)pk;
    // Chains are ordered descending by `commit_ts`; check oldest at back.
    if (!chain.empty() && chain.back().commit_ts <= max_ts) {
      return true;
    }
  }
  return false;
}

void SpatialDeltaStore::PruneAtOrBelow(uint64_t cutoff_ts) noexcept {
  map_.PruneAtOrBelow(cutoff_ts);
}

void SpatialDeltaStore::Clear() noexcept { map_.Clear(); }

}  // namespace rocksql
