#pragma once

// =============================================================================
// sidecar/mvcc_pk_delta_map.hpp — Generic Per-PK MVCC Delta Version Chain Map
// =============================================================================
//
// Shared container backing post-checkpoint sidecar delta stores (`vector_index`,
// `text_index`, and `spatial_index`). Maps each logical primary key to a
// version chain ordered strictly descending by `commit_ts` (newest at index 0).
//
// Core Invariants:
//   - Strict descending `commit_ts`: out-of-order inserts are placed in sorted
//     position, and matching `commit_ts` overwrites in place (idempotent replay)
//     while adjusting `estimated_bytes_` by the exact heap-byte delta.
//   - Exact memory accounting: tracks
//       sum_keys(pk.capacity() + kPerKeyMapOverheadBytes +
//                sum_versions(sizeof(VersionT) + extra_bytes_fn_(ver)))
//     both incrementally on `InsertVersion` and via full recomputation on
//     `PruneAtOrBelow`.
//   - Zero-allocation lookups: uses `ankerl::unordered_dense::map` with
//     `TransparentStringHash` + `std::equal_to<>` so `std::string_view` probes
//     never construct temporary `std::string` keys.
//
// Concurrency:
//   - Not internally synchronized; callers guard access under their owning
//     sidecar mutex/lock.
// =============================================================================

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/hash_utils.hpp"

namespace rocksql {

// Default heap-size estimator for fixed-size `VersionT` payloads with zero
// external allocations (e.g., `SpatialDeltaVersion`).
struct DefaultZeroExtraBytes {
  template <typename T>
  [[nodiscard]] constexpr uint64_t operator()(const T&) const noexcept {
    return 0u;
  }
};

template <typename VersionT, typename ExtraBytesFn = DefaultZeroExtraBytes>
  requires std::same_as<
      std::remove_cvref_t<decltype(std::declval<const VersionT&>().commit_ts)>,
      uint64_t>
class MvccPkDeltaMap {
 public:
  using ChainMap =
      ankerl::unordered_dense::map<std::string, std::vector<VersionT>,
                                   TransparentStringHash, std::equal_to<>>;

  // Approximate per-key hash-table slot + `std::vector` header overhead.
  static constexpr uint64_t kPerKeyMapOverheadBytes = 64u;

  MvccPkDeltaMap() = default;
  explicit MvccPkDeltaMap(ExtraBytesFn extra_bytes_fn) noexcept(
      std::is_nothrow_move_constructible_v<ExtraBytesFn>)
      : extra_bytes_fn_(std::move(extra_bytes_fn)) {}

  MvccPkDeltaMap(const MvccPkDeltaMap&) = default;
  MvccPkDeltaMap& operator=(const MvccPkDeltaMap&) = default;

  MvccPkDeltaMap(MvccPkDeltaMap&& other) noexcept(
      std::is_nothrow_move_constructible_v<ExtraBytesFn> &&
      std::is_nothrow_move_constructible_v<ChainMap>)
      : chains_(std::move(other.chains_)),
        version_count_(std::exchange(other.version_count_, 0u)),
        estimated_bytes_(std::exchange(other.estimated_bytes_, 0u)),
        extra_bytes_fn_(std::move(other.extra_bytes_fn_)) {}

  MvccPkDeltaMap& operator=(MvccPkDeltaMap&& other) noexcept(
      std::is_nothrow_move_assignable_v<ExtraBytesFn> &&
      std::is_nothrow_move_assignable_v<ChainMap>) {
    if (this != &other) {
      chains_ = std::move(other.chains_);
      version_count_ = std::exchange(other.version_count_, 0u);
      estimated_bytes_ = std::exchange(other.estimated_bytes_, 0u);
      extra_bytes_fn_ = std::move(other.extra_bytes_fn_);
    }
    return *this;
  }

  ~MvccPkDeltaMap() = default;

  // Inserts `ver` into `logical_pk`'s descending `commit_ts` chain. If an entry
  // with identical `commit_ts` already exists, replaces it in place and updates
  // `estimated_bytes_` by the exact difference in `extra_bytes_fn_`.
  void InsertVersion(std::string_view logical_pk, VersionT ver) {
    auto it = chains_.find(logical_pk);
    if (it == chains_.end()) {
      std::string key_copy(logical_pk);
      const uint64_t entry_bytes = static_cast<uint64_t>(key_copy.capacity()) +
                                   kPerKeyMapOverheadBytes + sizeof(VersionT) +
                                   static_cast<uint64_t>(extra_bytes_fn_(ver));
      std::vector<VersionT> chain;
      chain.push_back(std::move(ver));
      chains_.emplace(std::move(key_copy), std::move(chain));
      ++version_count_;
      estimated_bytes_ += entry_bytes;
      return;
    }

    auto& chain = it->second;
    auto insert_pos = chain.end();

    // Chain is strictly descending in `commit_ts`: the first element `< ver`
    // also guarantees no matching `commit_ts` appears later in the vector.
    for (auto vec_it = chain.begin(); vec_it != chain.end(); ++vec_it) {
      if (vec_it->commit_ts == ver.commit_ts) {
        const uint64_t old_extra =
            static_cast<uint64_t>(extra_bytes_fn_(*vec_it));
        const uint64_t new_extra = static_cast<uint64_t>(extra_bytes_fn_(ver));
        *vec_it = std::move(ver);
        if (new_extra >= old_extra) {
          estimated_bytes_ += (new_extra - old_extra);
        } else {
          estimated_bytes_ -= (old_extra - new_extra);
        }
        return;
      }
      if (vec_it->commit_ts < ver.commit_ts) {
        insert_pos = vec_it;
        break;
      }
    }

    const uint64_t added_bytes =
        sizeof(VersionT) + static_cast<uint64_t>(extra_bytes_fn_(ver));
    chain.insert(insert_pos, std::move(ver));
    ++version_count_;
    estimated_bytes_ += added_bytes;
  }

  // Returns the newest version for `logical_pk` with `commit_ts <= read_ts`,
  // or `nullptr` if no delta version is visible at `read_ts`.
  [[nodiscard]] const VersionT* ResolveVisible(
      std::string_view logical_pk, uint64_t read_ts) const noexcept {
    const auto it = chains_.find(logical_pk);
    if (it == chains_.end()) {
      return nullptr;
    }
    for (const VersionT& v : it->second) {
      if (v.commit_ts <= read_ts) {
        return &v;
      }
    }
    return nullptr;
  }

  // Removes all versions with `commit_ts <= cutoff_ts`, erases keys whose
  // chains become empty, and recomputes `version_count_` and `estimated_bytes_`
  // so accounting remains exact across pruning and compaction.
  void PruneAtOrBelow(uint64_t cutoff_ts) noexcept {
    for (auto it = chains_.begin(); it != chains_.end();) {
      auto& chain = it->second;
      std::erase_if(chain, [cutoff_ts](const VersionT& v) noexcept {
        return v.commit_ts <= cutoff_ts;
      });
      if (chain.empty()) {
        it = chains_.erase(it);
      } else {
        ++it;
      }
    }

    version_count_ = 0u;
    estimated_bytes_ = 0u;
    for (const auto& [pk, chain] : chains_) {
      estimated_bytes_ +=
          static_cast<uint64_t>(pk.capacity()) + kPerKeyMapOverheadBytes;
      for (const VersionT& ver : chain) {
        ++version_count_;
        estimated_bytes_ +=
            sizeof(VersionT) + static_cast<uint64_t>(extra_bytes_fn_(ver));
      }
    }
  }

  // Clears all stored keys, versions, and byte counters.
  void Clear() noexcept {
    chains_.clear();
    version_count_ = 0u;
    estimated_bytes_ = 0u;
  }

  [[nodiscard]] bool Empty() const noexcept { return chains_.empty(); }
  [[nodiscard]] size_t KeyCount() const noexcept { return chains_.size(); }
  [[nodiscard]] size_t VersionCount() const noexcept { return version_count_; }
  [[nodiscard]] uint64_t EstimatedBytes() const noexcept {
    return estimated_bytes_;
  }
  [[nodiscard]] const ChainMap& chains() const noexcept { return chains_; }

 private:
  ChainMap chains_;
  size_t version_count_ = 0u;
  uint64_t estimated_bytes_ = 0u;
  [[no_unique_address]] ExtraBytesFn extra_bytes_fn_{};
};

}  // namespace rocksql
