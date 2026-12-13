// =============================================================================
// vector_index/vector_delta_store.cpp — Multi-Version Post-Checkpoint Delta
// =============================================================================

#include "vector_index/vector_delta_store.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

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

void VectorDeltaStore::InsertVersion(std::string_view logical_pk,
                                     VectorDeltaVersion ver) {
  auto it = chains_.find(logical_pk);
  if (it == chains_.end()) {
    std::string key_copy(logical_pk);
    const uint64_t entry_bytes = key_copy.capacity() +
                                 sizeof(VectorDeltaVersion) +
                                 ver.vec.capacity() * sizeof(float) + 64u;
    std::vector<VectorDeltaVersion> chain;
    chain.push_back(std::move(ver));
    chains_.emplace(std::move(key_copy), std::move(chain));
    ++version_count_;
    estimated_bytes_ += entry_bytes;
    return;
  }

  auto& chain = it->second;
  // Deduplicate identical `commit_ts` retries (e.g. idempotent tail replay).
  for (VectorDeltaVersion& existing : chain) {
    if (existing.commit_ts == ver.commit_ts) {
      const uint64_t old_vec_bytes = existing.vec.capacity() * sizeof(float);
      const uint64_t new_vec_bytes = ver.vec.capacity() * sizeof(float);
      existing = std::move(ver);
      if (new_vec_bytes >= old_vec_bytes) {
        estimated_bytes_ += (new_vec_bytes - old_vec_bytes);
      } else {
        estimated_bytes_ -= (old_vec_bytes - new_vec_bytes);
      }
      return;
    }
  }

  const uint64_t added_bytes =
      sizeof(VectorDeltaVersion) + ver.vec.capacity() * sizeof(float);
  // Keep chain sorted by descending `commit_ts` (newest version at front).
  auto pos = std::find_if(chain.begin(), chain.end(),
                          [ts = ver.commit_ts](const VectorDeltaVersion& v) {
                            return v.commit_ts < ts;
                          });
  chain.insert(pos, std::move(ver));
  ++version_count_;
  estimated_bytes_ += added_bytes;
}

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
  InsertVersion(logical_pk, std::move(ver));
}

void VectorDeltaStore::ApplyDelete(std::string_view logical_pk,
                                   uint64_t commit_ts) {
  VectorDeltaVersion ver;
  ver.commit_ts = commit_ts;
  ver.is_delete = true;
  ver.is_null_vec = true;
  InsertVersion(logical_pk, std::move(ver));
}

const VectorDeltaVersion* VectorDeltaStore::ResolveVisible(
    std::string_view logical_pk, uint64_t read_ts) const noexcept {
  const auto it = chains_.find(logical_pk);
  if (it == chains_.end()) {
    return nullptr;
  }
  for (const VectorDeltaVersion& v : it->second) {
    if (v.commit_ts <= read_ts) {
      return &v;
    }
  }
  return nullptr;
}

void VectorDeltaStore::CollectVisibleCandidates(
    uint64_t read_ts, std::span<const float> query, VectorDistanceMetric metric,
    uint16_t dim, std::vector<VectorDeltaCandidate>* out,
    VectorDeltaPkSet* superseded_pks_out) const {
  out->clear();
  if (superseded_pks_out != nullptr) {
    superseded_pks_out->clear();
  }
  if (chains_.empty()) {
    return;
  }

  for (const auto& [pk, chain] : chains_) {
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
  out.reserve(version_count_);
  for (const auto& [pk, chain] : chains_) {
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
  for (auto it = chains_.begin(); it != chains_.end();) {
    auto& chain = it->second;
    std::erase_if(chain, [cutoff_ts](const VectorDeltaVersion& v) noexcept {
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
    estimated_bytes_ += pk.capacity() + 64u;
    for (const VectorDeltaVersion& ver : chain) {
      ++version_count_;
      estimated_bytes_ +=
          sizeof(VectorDeltaVersion) + ver.vec.capacity() * sizeof(float);
    }
  }
}

void VectorDeltaStore::Clear() noexcept {
  chains_.clear();
  version_count_ = 0;
  estimated_bytes_ = 0;
}

}  // namespace rocksql
