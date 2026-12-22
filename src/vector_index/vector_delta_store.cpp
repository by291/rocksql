// =============================================================================
// vector_index/vector_delta_store.cpp — Multi-Version Post-Checkpoint Delta
// =============================================================================

#include "vector_index/vector_delta_store.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "common/types/vector_ops.hpp"

namespace rocksql {
namespace {

constexpr float kPosInf = std::numeric_limits<float>::infinity();

[[nodiscard]] float ComputeDeltaDistance(std::span<const float> query,
                                         std::span<const float> cand,
                                         VectorDistanceMetric metric,
                                         uint16_t dim) noexcept {
  if (query.size() != dim || cand.size() != dim) {
    return kPosInf;
  }
  switch (metric) {
    case VectorDistanceMetric::L2:
      return static_cast<float>(
          vector_ops::L2DistanceSq(query.data(), cand.data(), dim));
    case VectorDistanceMetric::COSINE: {
      const double d =
          vector_ops::CosineDistance(query.data(), cand.data(), dim);
      return std::isfinite(d) ? static_cast<float>(d) : kPosInf;
    }
    case VectorDistanceMetric::IP:
      return static_cast<float>(
          -vector_ops::InnerProduct(query.data(), cand.data(), dim));
  }
  return kPosInf;
}

}  // namespace

void VectorDeltaStore::ApplyPut(std::string_view logical_pk, uint64_t commit_ts,
                                std::optional<std::span<const float>> vec) {
  VectorDeltaVersion ver;
  ver.commit_ts = commit_ts;
  ver.is_delete = false;
  if (vec.has_value()) {
    ver.is_null_vec = false;
    ver.vec.assign(vec->begin(), vec->end());
  } else {
    ver.is_null_vec = true;
  }
  map_.InsertVersion(logical_pk, std::move(ver));
}

void VectorDeltaStore::ApplyDelete(std::string_view logical_pk,
                                   uint64_t commit_ts) {
  VectorDeltaVersion ver;
  ver.commit_ts = commit_ts;
  ver.is_delete = true;
  ver.is_null_vec = true;
  map_.InsertVersion(logical_pk, std::move(ver));
}

const VectorDeltaVersion* VectorDeltaStore::ResolveVisible(
    std::string_view logical_pk, uint64_t read_ts) const noexcept {
  return map_.ResolveVisible(logical_pk, read_ts);
}

void VectorDeltaStore::CollectVisibleCandidates(
    uint64_t read_ts, std::span<const float> query, VectorDistanceMetric metric,
    uint16_t dim, std::vector<VectorDeltaCandidate>* out,
    VectorDeltaPkSet* superseded_pks_out) const {
  out->clear();
  if (superseded_pks_out != nullptr) {
    superseded_pks_out->clear();
  }
  if (map_.Empty()) {
    return;
  }

  for (const auto& [pk, chain] : map_.chains()) {
    const VectorDeltaVersion* visible = nullptr;
    for (const VectorDeltaVersion& v : chain) {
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
    if (visible->is_delete || visible->is_null_vec) {
      continue;
    }
    const float dist = ComputeDeltaDistance(query, visible->vec, metric, dim);
    out->push_back(VectorDeltaCandidate{
        .logical_pk = pk,
        .graph_distance = dist,
    });
  }

  std::sort(out->begin(), out->end(),
            [](const VectorDeltaCandidate& a, const VectorDeltaCandidate& b) {
              if (a.graph_distance != b.graph_distance) {
                return a.graph_distance < b.graph_distance;
              }
              return a.logical_pk < b.logical_pk;
            });
}

std::vector<std::pair<std::string, VectorDeltaVersion>>
VectorDeltaStore::SnapshotChronologicalUpTo(uint64_t max_ts) const {
  std::vector<std::pair<std::string, VectorDeltaVersion>> out;
  out.reserve(map_.VersionCount());
  for (const auto& [pk, chain] : map_.chains()) {
    for (const VectorDeltaVersion& ver : chain) {
      if (ver.commit_ts <= max_ts) {
        out.emplace_back(pk, ver);
      }
    }
  }
  std::stable_sort(out.begin(), out.end(),
                   [](const auto& a, const auto& b) noexcept {
                     return a.second.commit_ts < b.second.commit_ts;
                   });
  return out;
}

void VectorDeltaStore::PruneAtOrBelow(uint64_t cutoff_ts) noexcept {
  map_.PruneAtOrBelow(cutoff_ts);
}

void VectorDeltaStore::Clear() noexcept {
  map_.Clear();
}

}  // namespace rocksql
