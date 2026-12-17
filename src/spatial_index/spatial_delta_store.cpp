// =============================================================================
// spatial_index/spatial_delta_store.cpp — Multi-Version Post-Checkpoint Delta
// =============================================================================

#include "spatial_index/spatial_delta_store.hpp"

#include <algorithm>
#include <utility>

namespace rocksql {
namespace {

constexpr uint64_t kPerKeyMapOverheadBytes = 64u;

}  // namespace

void SpatialDeltaStore::InsertVersion(std::string_view logical_pk,
                                      SpatialDeltaVersion ver) {
  auto it = chains_.find(logical_pk);
  if (it == chains_.end()) {
    std::string key_copy(logical_pk);
    const uint64_t entry_bytes = key_copy.capacity() +
                                 kPerKeyMapOverheadBytes +
                                 sizeof(SpatialDeltaVersion);
    std::vector<SpatialDeltaVersion> chain;
    chain.push_back(ver);
    chains_.emplace(std::move(key_copy), std::move(chain));
    ++version_count_;
    estimated_bytes_ += entry_bytes;
    return;
  }

  auto& chain = it->second;
  // Deduplicate identical `commit_ts` retries (idempotent tail replay).
  for (SpatialDeltaVersion& existing : chain) {
    if (existing.commit_ts == ver.commit_ts) {
      existing = ver;
      return;
    }
  }

  // Keep per-PK version chain ordered by descending `commit_ts`.
  auto pos = std::find_if(chain.begin(), chain.end(),
                          [ts = ver.commit_ts](const SpatialDeltaVersion& v) {
                            return v.commit_ts < ts;
                          });
  chain.insert(pos, ver);
  ++version_count_;
  estimated_bytes_ += sizeof(SpatialDeltaVersion);
}

void SpatialDeltaStore::ApplyPut(std::string_view logical_pk,
                                 uint64_t commit_ts, int32_t srid,
                                 const BBox2D& bbox) {
  InsertVersion(logical_pk, SpatialDeltaVersion{
                                .commit_ts = commit_ts,
                                .op = SpatialDeltaOp::PUT,
                                .srid = srid,
                                .bbox = bbox,
                            });
}

void SpatialDeltaStore::ApplyEmpty(std::string_view logical_pk,
                                   uint64_t commit_ts, int32_t srid) {
  InsertVersion(logical_pk, SpatialDeltaVersion{
                                .commit_ts = commit_ts,
                                .op = SpatialDeltaOp::EMPTY_VAL,
                                .srid = srid,
                                .bbox = EmptySpatialBBox(),
                            });
}

void SpatialDeltaStore::ApplyNull(std::string_view logical_pk,
                                  uint64_t commit_ts) {
  InsertVersion(logical_pk, SpatialDeltaVersion{
                                .commit_ts = commit_ts,
                                .op = SpatialDeltaOp::NULL_VAL,
                                .srid = 0,
                                .bbox = EmptySpatialBBox(),
                            });
}

void SpatialDeltaStore::ApplyDelete(std::string_view logical_pk,
                                    uint64_t commit_ts) {
  InsertVersion(logical_pk, SpatialDeltaVersion{
                                .commit_ts = commit_ts,
                                .op = SpatialDeltaOp::DELETE_ROW,
                                .srid = 0,
                                .bbox = EmptySpatialBBox(),
                            });
}

const SpatialDeltaVersion* SpatialDeltaStore::ResolveVisible(
    std::string_view logical_pk, uint64_t read_ts) const noexcept {
  const auto it = chains_.find(logical_pk);
  if (it == chains_.end()) {
    return nullptr;
  }
  for (const SpatialDeltaVersion& v : it->second) {
    if (v.commit_ts <= read_ts) {
      return &v;
    }
  }
  return nullptr;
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

  if (chains_.empty()) {
    return;
  }

  bool any_empty = false;
  int32_t srid_summary = 0;
  BBox2D extent = EmptySpatialBBox();

  for (const auto& [pk, chain] : chains_) {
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
  out.reserve(chains_.size());

  for (const auto& [pk, chain] : chains_) {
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
  for (const auto& [pk, chain] : chains_) {
    (void)pk;
    // Chains are ordered descending by `commit_ts`; check oldest at back.
    if (!chain.empty() && chain.back().commit_ts <= max_ts) {
      return true;
    }
  }
  return false;
}

bool SpatialDeltaStore::HasNonPutMutationUpTo(
    uint64_t max_ts) const noexcept {
  for (const auto& [pk, chain] : chains_) {
    (void)pk;
    for (const SpatialDeltaVersion& v : chain) {
      if (v.commit_ts <= max_ts && v.op != SpatialDeltaOp::PUT) {
        return true;
      }
    }
  }
  return false;
}

void SpatialDeltaStore::PruneAtOrBelow(uint64_t cutoff_ts) noexcept {
  for (auto it = chains_.begin(); it != chains_.end();) {
    auto& chain = it->second;
    std::erase_if(chain, [cutoff_ts](const SpatialDeltaVersion& v) noexcept {
      return v.commit_ts <= cutoff_ts;
    });
    if (chain.empty()) {
      it = chains_.erase(it);
    } else {
      ++it;
    }
  }

  version_count_ = 0;
  estimated_bytes_ = 0;
  for (const auto& [pk, chain] : chains_) {
    estimated_bytes_ += pk.capacity() + kPerKeyMapOverheadBytes;
    version_count_ += chain.size();
    estimated_bytes_ += chain.size() * sizeof(SpatialDeltaVersion);
  }
}

void SpatialDeltaStore::Clear() noexcept {
  chains_.clear();
  version_count_ = 0;
  estimated_bytes_ = 0;
}

}  // namespace rocksql
