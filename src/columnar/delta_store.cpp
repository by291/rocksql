// =============================================================================
// columnar/delta_store.cpp — Bounded In-Memory MVCC DeltaStore Implementation
// =============================================================================

#include "columnar/delta_store.hpp"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <utility>

#include "catalog/table_row_codec.hpp"
#include "columnar/pax_clustering_sorter.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "columnar/segment_delete_map.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kChainEntryOverheadBytes =
    sizeof(std::string) + sizeof(std::vector<DeltaVersion>) + 16u;

[[nodiscard]] uint64_t VersionBytes(std::string_view payload) noexcept {
  return static_cast<uint64_t>(sizeof(DeltaVersion) + payload.size());
}

}  // namespace

DeltaStore::DeltaStore(RootMemoryPool* memory_pool) noexcept
    : memory_pool_(memory_pool) {}

DeltaStore::~DeltaStore() noexcept {
  ReleaseTrackedMemory();
}

void DeltaStore::AppendPut(std::string_view logical_pk, uint64_t commit_ts,
                           std::string_view raw_row_payload) {
  std::unique_lock<std::shared_mutex> lock(mu_);
  AppendVersionLocked(logical_pk, commit_ts, /*is_delete=*/false,
                      raw_row_payload);
}

void DeltaStore::AppendDelete(std::string_view logical_pk, uint64_t commit_ts) {
  std::unique_lock<std::shared_mutex> lock(mu_);
  AppendVersionLocked(logical_pk, commit_ts, /*is_delete=*/true,
                      std::string_view{});
}

void DeltaStore::Clear() noexcept {
  std::unique_lock<std::shared_mutex> lock(mu_);
  chains_.clear();
  estimated_bytes_ = 0;
  row_count_.store(0, std::memory_order_release);
  distinct_pk_count_.store(0, std::memory_order_release);
  approx_bytes_.store(0, std::memory_order_release);
  SyncTrackedMemoryLocked();
}

DeltaSnapshot DeltaStore::BuildSnapshotAt(uint64_t read_ts) const {
  DeltaSnapshot snap;

  std::shared_lock<std::shared_mutex> lock(mu_);
  if (chains_.empty()) {
    return snap;
  }

  snap.override_pks.reserve(chains_.size());
  snap.visible_rows.reserve(chains_.size());

  for (const auto& [pk, chain] : chains_) {
    if (chain.empty() || chain.front().commit_ts > read_ts) {
      continue;
    }

    // Chains are strictly ascending by `commit_ts`. Locate the newest version
    // with `commit_ts <= read_ts`.
    auto it = std::upper_bound(chain.begin(), chain.end(), read_ts,
                               [](uint64_t target, const DeltaVersion& v) {
                                 return target < v.commit_ts;
                               });
    if (it == chain.begin()) {
      continue;
    }
    --it;

    // Any version at `commit_ts <= read_ts` (PUT or DELETE) overrides older
    // `.pax` physical rows for this PK.
    snap.override_pks.insert(pk);

    if (!it->is_delete) {
      snap.visible_rows.push_back(DeltaVisibleRow{
          .logical_pk = pk,
          .commit_ts = it->commit_ts,
          .raw_row_payload = it->raw_row_payload,
      });
    }
  }

  return snap;
}

std::vector<DeltaPkChain> DeltaStore::SnapshotAllChains() const {
  std::vector<DeltaPkChain> out;

  {
    std::shared_lock<std::shared_mutex> lock(mu_);
    out.reserve(chains_.size());
    for (const auto& [pk, chain] : chains_) {
      out.push_back(DeltaPkChain{pk, chain});
    }
  }

  // Sort by `logical_pk` so flushed `.pax` segments enjoy strong ZoneMap
  // locality on primary key columns and deterministic row layout.
  std::sort(out.begin(), out.end(),
            [](const DeltaPkChain& a, const DeltaPkChain& b) {
              return a.logical_pk < b.logical_pk;
            });

  return out;
}

Result<std::optional<PaxSegmentMeta>> DeltaStore::FlushToPaxSegment(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t segment_id,
    const std::string& pax_path, const PaxWriterOptions& writer_opts,
    RootMemoryPool* memory_pool, SegmentDeleteMap* out_del_map,
    const StorageAccess* storage) const {
  if (table == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DeltaStore::FlushToPaxSegment: null table");
  }

  const std::vector<DeltaPkChain> chains = SnapshotAllChains();
  if (chains.empty()) {
    return std::optional<PaxSegmentMeta>{std::nullopt};
  }

  // Verify at least one PUT version exists before opening a `.pax` file.
  bool has_any_put = false;
  for (const DeltaPkChain& chain : chains) {
    for (const DeltaVersion& ver : chain.versions) {
      if (!ver.is_delete) {
        has_any_put = true;
        break;
      }
    }
    if (has_any_put) {
      break;
    }
  }
  if (!has_any_put) {
    return std::optional<PaxSegmentMeta>{std::nullopt};
  }

  const bool do_sort =
      writer_opts.is_sorted && !writer_opts.order_by_col_ids.empty();

  std::unique_ptr<PaxClusteringSorter> sorter;
  if (do_sort) {
    PaxClusteringSortOptions sort_opts;
    sort_opts.order_by_col_ids = writer_opts.order_by_col_ids;
    sort_opts.order_by_desc = writer_opts.order_by_desc;
    sort_opts.spill_dir =
        std::filesystem::path(pax_path).parent_path().string();
    sort_opts.memory_pool = memory_pool;
    sorter = std::make_unique<PaxClusteringSorter>(table, std::move(sort_opts));
    if (Status st = sorter->Init(); !st.ok()) {
      return st;
    }
  }

  // Pre-build `full_schema` and `all_indices` once so evolution-aware
  // `DecodeTableRow` avoids per-row metadata setup.
  const size_t ncols = table->columns.size();
  std::vector<LogicalType> full_schema;
  std::vector<uint32_t> all_indices;
  full_schema.reserve(ncols);
  all_indices.reserve(ncols);
  for (size_t i = 0; i < ncols; ++i) {
    full_schema.push_back(table->columns[i].type);
    all_indices.push_back(static_cast<uint32_t>(i));
  }

  std::vector<std::pair<uint32_t, uint64_t>> intra_segment_deletes;
  ankerl::unordered_dense::map<uint64_t, uint64_t> pre_sort_deletes;
  uint64_t next_global_row_id = 0;
  const uint64_t ts_low =
      (storage != nullptr) ? storage->FullHistoryTsLow() : 0u;

  std::unique_ptr<PaxSegmentWriter> writer;
  auto ensure_writer_open = [&]() -> Status {
    if (writer != nullptr) {
      return Status::Ok();
    }
    writer = std::make_unique<PaxSegmentWriter>(table, segment_id, pax_path,
                                                writer_opts, memory_pool);
    return writer->Open();
  };

  for (const DeltaPkChain& chain : chains) {
    for (size_t i = 0; i < chain.versions.size(); ++i) {
      const DeltaVersion& ver = chain.versions[i];
      if (ver.is_delete) {
        continue;
      }

      // Skip historical superseded versions strictly below `full_history_ts_low`
      // whose external TOAST blobs may already have been reclaimed by MVCC GC
      // (no live snapshot can observe `ts < full_history_ts_low`).
      if (storage != nullptr && ver.commit_ts < ts_low &&
          i + 1 < chain.versions.size() &&
          chain.versions[i + 1].commit_ts <= ts_low) {
        continue;
      }

      std::optional<SnapshotToastResolver> snap_resolver;
      const ToastResolver* resolver_ptr = nullptr;
      if (storage != nullptr) {
        snap_resolver.emplace(storage, std::max(ver.commit_ts, ts_low),
                              kOlapScanReadOptions);
        resolver_ptr = &(*snap_resolver);
      }

      auto decoded_res = DecodeTableRow(*table, ver.raw_row_payload,
                                        full_schema, all_indices, resolver_ptr);
      if (!decoded_res.ok()) {
        if (writer != nullptr) {
          writer->Abort();
        }
        return decoded_res.status();
      }

      if (next_global_row_id > std::numeric_limits<uint32_t>::max()) {
        if (writer != nullptr) {
          writer->Abort();
        }
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "DeltaStore::FlushToPaxSegment: row_id exceeds uint32_t");
      }

      if (do_sort) {
        if (i + 1 < chain.versions.size()) {
          pre_sort_deletes.emplace(next_global_row_id,
                                   chain.versions[i + 1].commit_ts);
        }
        if (Status st = sorter->AppendRow(
                chain.logical_pk, ver.commit_ts, decoded_res.value(),
                PaxSortRowOrigin{0u, next_global_row_id});
            !st.ok()) {
          return st;
        }
      } else {
        if (Status st = ensure_writer_open(); !st.ok()) {
          return st;
        }
        if (Status st = writer->AppendRow(chain.logical_pk, ver.commit_ts,
                                          decoded_res.value());
            !st.ok()) {
          writer->Abort();
          return st;
        }

        // If another version (PUT or DELETE) supersedes this PUT later in the
        // same PK chain, mark this physical row deleted at the successor's
        // `commit_ts` so historical snapshots keep seeing this version while
        // newer snapshots see the successor.
        if (i + 1 < chain.versions.size()) {
          intra_segment_deletes.emplace_back(
              static_cast<uint32_t>(next_global_row_id),
              chain.versions[i + 1].commit_ts);
        }
      }

      ++next_global_row_id;
    }
  }

  if (next_global_row_id == 0) {
    if (writer != nullptr) {
      writer->Abort();
    }
    return std::optional<PaxSegmentMeta>{std::nullopt};
  }

  if (do_sort) {
    if (Status st = ensure_writer_open(); !st.ok()) {
      return st;
    }
    Status drain_st = sorter->DrainTo(
        writer.get(), [&](PaxSortRowOrigin origin, uint64_t new_gid) {
          const auto it = pre_sort_deletes.find(origin.src_gid);
          if (it != pre_sort_deletes.end()) {
            intra_segment_deletes.emplace_back(static_cast<uint32_t>(new_gid),
                                               it->second);
          }
        });
    if (!drain_st.ok()) {
      writer->Abort();
      return drain_st;
    }
  }

  auto meta_res = writer->Finish();
  if (!meta_res.ok()) {
    writer->Abort();
    return meta_res.status();
  }

  if (out_del_map != nullptr) {
    for (const auto& [row_id, del_ts] : intra_segment_deletes) {
      out_del_map->MarkRowDeleted(row_id, del_ts);
    }
  }

  return std::optional<PaxSegmentMeta>{std::move(meta_res).value()};
}

void DeltaStore::AppendVersionLocked(std::string_view logical_pk,
                                     uint64_t commit_ts, bool is_delete,
                                     std::string_view raw_row_payload) {
  auto it = chains_.find(logical_pk);
  if (it == chains_.end()) {
    std::vector<DeltaVersion> chain;
    chain.push_back(DeltaVersion{
        .commit_ts = commit_ts,
        .is_delete = is_delete,
        .raw_row_payload =
            is_delete ? std::string{} : std::string(raw_row_payload),
    });

    const uint64_t added =
        kChainEntryOverheadBytes + logical_pk.size() +
        VersionBytes(is_delete ? std::string_view{} : raw_row_payload);
    chains_.emplace(std::string(logical_pk), std::move(chain));

    estimated_bytes_ += added;
    row_count_.fetch_add(1, std::memory_order_release);
    distinct_pk_count_.store(chains_.size(), std::memory_order_release);
    approx_bytes_.store(estimated_bytes_, std::memory_order_release);
    SyncTrackedMemoryLocked();
    return;
  }

  std::vector<DeltaVersion>& chain = it->second;

  // Common fast path: monotonically increasing `commit_ts` appends to back.
  if (!chain.empty() && chain.back().commit_ts < commit_ts) {
    chain.push_back(DeltaVersion{
        .commit_ts = commit_ts,
        .is_delete = is_delete,
        .raw_row_payload =
            is_delete ? std::string{} : std::string(raw_row_payload),
    });

    estimated_bytes_ +=
        VersionBytes(is_delete ? std::string_view{} : raw_row_payload);
    row_count_.fetch_add(1, std::memory_order_release);
    approx_bytes_.store(estimated_bytes_, std::memory_order_release);
    SyncTrackedMemoryLocked();
    return;
  }

  // Binary search for exact match (idempotent update) or sorted insertion slot.
  auto pos = std::lower_bound(chain.begin(), chain.end(), commit_ts,
                              [](const DeltaVersion& v, uint64_t target) {
                                return v.commit_ts < target;
                              });
  if (pos != chain.end() && pos->commit_ts == commit_ts) {
    const uint64_t old_bytes = VersionBytes(pos->raw_row_payload);
    pos->is_delete = is_delete;
    if (is_delete) {
      pos->raw_row_payload.clear();
    } else {
      pos->raw_row_payload.assign(raw_row_payload);
    }
    const uint64_t new_bytes = VersionBytes(pos->raw_row_payload);
    if (new_bytes >= old_bytes) {
      estimated_bytes_ += (new_bytes - old_bytes);
    } else if (estimated_bytes_ >= (old_bytes - new_bytes)) {
      estimated_bytes_ -= (old_bytes - new_bytes);
    } else {
      estimated_bytes_ = 0;
    }

    approx_bytes_.store(estimated_bytes_, std::memory_order_release);
    SyncTrackedMemoryLocked();
    return;
  }

  chain.insert(pos,
               DeltaVersion{
                   .commit_ts = commit_ts,
                   .is_delete = is_delete,
                   .raw_row_payload =
                       is_delete ? std::string{} : std::string(raw_row_payload),
               });

  estimated_bytes_ +=
      VersionBytes(is_delete ? std::string_view{} : raw_row_payload);
  row_count_.fetch_add(1, std::memory_order_release);
  approx_bytes_.store(estimated_bytes_, std::memory_order_release);
  SyncTrackedMemoryLocked();
}

void DeltaStore::SyncTrackedMemoryLocked() noexcept {
  if (memory_pool_ == nullptr) {
    return;
  }

  if (estimated_bytes_ > tracked_bytes_) {
    memory_pool_->ForceReserve(estimated_bytes_ - tracked_bytes_,
                               MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = estimated_bytes_;
  } else if (estimated_bytes_ < tracked_bytes_) {
    memory_pool_->Release(tracked_bytes_ - estimated_bytes_,
                          MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = estimated_bytes_;
  }
}

void DeltaStore::ReleaseTrackedMemory() noexcept {
  if (memory_pool_ != nullptr && tracked_bytes_ > 0) {
    memory_pool_->Release(tracked_bytes_, MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = 0;
  }
}

}  // namespace rocksql
