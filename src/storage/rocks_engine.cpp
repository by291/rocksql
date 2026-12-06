// =============================================================================
// storage/rocks_engine.cpp — RocksDB Column Family Storage Wrapper
// =============================================================================

#include "storage/rocks_engine.hpp"

#include <algorithm>
#include <filesystem>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <rocksdb/cache.h>
#include <rocksdb/convenience.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/metadata.h>
#include <rocksdb/slice_transform.h>
#include <rocksdb/table.h>
#include <rocksdb/write_buffer_manager.h>

#include "common/config.hpp"
#include "storage/key_codec.hpp"
#include "txn/mvcc_gc.hpp"

namespace rocksql {
namespace {

// Extracts the logical key prefix (`key[0 .. size - 8)`) from every MVCC
// physical key `[logical_key][~commit_ts BE]` stored in `cf_data`.
//
// Enables RocksDB SST Prefix Bloom Filters to skip non-matching SSTs in O(1)
// during MVCC point lookups (`NewPointDataIterator`) while leaving full-range
// and backward scans (`NewDataIterator` with `total_order_seek = true`) and
// pre-existing filterless legacy SSTs 100% compatible.
class MvccLogicalKeyPrefixTransform final : public rocksdb::SliceTransform {
 public:
  const char* Name() const override { return "rocksql.MvccLogicalKeyPrefix.v1"; }

  bool InDomain(const rocksdb::Slice& src) const override {
    // Require strictly `> 8` bytes so the stripped logical key is non-empty.
    return src.size() > KeyCodec::kMvccTimestampBytes;
  }

  rocksdb::Slice Transform(const rocksdb::Slice& src) const override {
    return rocksdb::Slice(src.data(),
                          src.size() - KeyCodec::kMvccTimestampBytes);
  }

  bool SameResultWhenAppended(const rocksdb::Slice& /*prefix*/) const override {
    // Appending bytes shifts the `size - 8` split boundary, so prefix
    // extraction is NOT invariant under arbitrary key extensions.
    return false;
  }
};

}  // namespace

RocksEngine::RocksEngine(
    std::string data_dir, std::shared_ptr<GcState> gc_state,
    std::shared_ptr<rocksdb::Cache> block_cache,
    std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager,
    std::unique_ptr<rocksdb::DB> db, rocksdb::ColumnFamilyHandle* cf_default,
    rocksdb::ColumnFamilyHandle* cf_meta,
    rocksdb::ColumnFamilyHandle* cf_data) noexcept
    : data_dir_(std::move(data_dir)),
      gc_state_(std::move(gc_state)),
      block_cache_(std::move(block_cache)),
      write_buffer_manager_(std::move(write_buffer_manager)),
      db_(std::move(db)),
      cf_default_(cf_default),
      cf_meta_(cf_meta),
      cf_data_(cf_data) {}

RocksEngine::~RocksEngine() {
  if (!db_) {
    return;
  }

  // RocksDB mandates destroying every ColumnFamilyHandle opened via DB::Open
  // BEFORE closing or deleting the DB object; otherwise RocksDB leaks handles
  // and trips internal debug assertions on teardown.
  if (cf_data_ != nullptr) {
    db_->DestroyColumnFamilyHandle(cf_data_);
    cf_data_ = nullptr;
  }
  if (cf_meta_ != nullptr) {
    db_->DestroyColumnFamilyHandle(cf_meta_);
    cf_meta_ = nullptr;
  }
  if (cf_default_ != nullptr) {
    db_->DestroyColumnFamilyHandle(cf_default_);
    cf_default_ = nullptr;
  }

  // Explicitly close files/background threads before releasing the DB pointer.
  (void)db_->Close();
  db_.reset();
}

Result<std::unique_ptr<RocksEngine>> RocksEngine::Open(
    const std::string& data_dir, const RocksEngineOptions& opts) {
  std::error_code ec;
  std::filesystem::create_directories(data_dir, ec);
  if (ec) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Failed to create RocksDB data directory '" + data_dir +
            "': " + ec.message());
  }

  // Normalize HTAP storage budgets so standalone callers and tests using
  // zero-initialized `RocksEngineOptions` inherit safe bounded defaults.
  const uint64_t eff_block_cache_bytes =
      (opts.block_cache_bytes == 0)
          ? kDefaultBlockCacheBytes
          : std::clamp(opts.block_cache_bytes, kMinBlockCacheBytes,
                       kMaxBlockCacheBytes);

  const uint64_t eff_write_buffer_bytes =
      (opts.write_buffer_bytes == 0)
          ? kDefaultRocksDbWriteBufferBytes
          : std::clamp(opts.write_buffer_bytes, kMinRocksDbWriteBufferBytes,
                       kMaxRocksDbWriteBufferBytes);

  uint32_t eff_bg_jobs = opts.max_background_jobs;
  if (eff_bg_jobs == 0) {
    const unsigned int hw = std::thread::hardware_concurrency();
    eff_bg_jobs = std::clamp<uint32_t>(hw / 2u, 2u, 4u);
  } else {
    eff_bg_jobs = std::clamp<uint32_t>(eff_bg_jobs, 1u,
                                       kMaxRocksDbBackgroundJobs);
  }

  auto gc_state = std::make_shared<GcState>();

  // Create one explicit shared LRU Block Cache across all column families and
  // one independent `WriteBufferManager` (`cache = nullptr`) so OLTP write
  // memtables are bounded without silently evicting hot OLTP read blocks from
  // the LRU cache.
  std::shared_ptr<rocksdb::Cache> block_cache =
      rocksdb::NewLRUCache(static_cast<size_t>(eff_block_cache_bytes));
  auto write_buffer_manager = std::make_shared<rocksdb::WriteBufferManager>(
      static_cast<size_t>(eff_write_buffer_bytes), /*cache=*/nullptr);

  rocksdb::DBOptions db_options;
  db_options.create_if_missing = true;
  db_options.create_missing_column_families = true;
  db_options.write_buffer_manager = write_buffer_manager;
  db_options.max_background_jobs = static_cast<int>(eff_bg_jobs);

  // Invariant: Keep `max_subcompactions = 1` across the entire DB so RocksDB
  // never splits a compaction key range across parallel threads. Parallel
  // subcompactions could slice one `[logical_key][~commit_ts BE]` version run
  // across separate `MvccCompactionFilter` instances, preventing the lower
  // slice from observing the newest live/tombstone baseline above it.
  db_options.max_subcompactions = 1;

  // Attach the shared LRU block cache to `default` and `cf_meta` while keeping
  // them free of MVCC compaction filtering and prefix extraction. Use fast
  // `kLZ4Compression` so small catalog/metadata SSTs stay CPU-light.
  rocksdb::ColumnFamilyOptions cf_default_options;
  cf_default_options.compression = rocksdb::kLZ4Compression;

  rocksdb::BlockBasedTableOptions cf_default_table_opts;
  cf_default_table_opts.block_cache = block_cache;
  cf_default_options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(cf_default_table_opts));

  // Verify that the linked RocksDB library was compiled with both LZ4 and ZSTD
  // support before configuring our tiered compression policy.
  const auto& supported_compressions = rocksdb::GetSupportedCompressions();
  const bool has_lz4 =
      std::find(supported_compressions.begin(), supported_compressions.end(),
                rocksdb::kLZ4Compression) != supported_compressions.end();
  const bool has_zstd =
      std::find(supported_compressions.begin(), supported_compressions.end(),
                rocksdb::kZSTD) != supported_compressions.end();
  if (!has_lz4 || !has_zstd) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::Open: RocksDB build lacks required LZ4/ZSTD compression "
        "support");
  }

  // Only `cf_data` carries MVCC-encoded keys (`[logical_key][~commit_ts BE]`)
  // and receives both `MvccCompactionFilterFactory` and the logical-key Prefix
  // Bloom Filter (`whole_key_filtering = false`, since MVCC point lookups seek
  // `(logical_key || ~read_ts)` rather than exact `commit_ts` bytes).
  //
  // HTAP Tiered Compression Policy (`rocksdb[lz4,zstd]`):
  //   - L0 / L1 (`kLZ4Compression`): minimizes flush & shallow compaction CPU
  //     overhead so high-throughput OLTP writes and hot point reads stay fast.
  //   - L2+ & Bottommost (`kZSTD`): maximizes disk & block-cache density for
  //     cold/historical data and wide analytical scans where I/O dominates.
  rocksdb::ColumnFamilyOptions cf_data_options;
  cf_data_options.num_levels = 7;
  cf_data_options.compression = rocksdb::kLZ4Compression;
  cf_data_options.compression_per_level = {
      rocksdb::kLZ4Compression,  // L0: memtable flush
      rocksdb::kLZ4Compression,  // L1: hot OLTP compaction tier
      rocksdb::kZSTD,            // L2: warm/cold HTAP tier
      rocksdb::kZSTD,            // L3
      rocksdb::kZSTD,            // L4
      rocksdb::kZSTD,            // L5
      rocksdb::kZSTD,            // L6
  };
  cf_data_options.bottommost_compression = rocksdb::kZSTD;
  cf_data_options.compaction_filter_factory =
      CreateMvccCompactionFilterFactory(gc_state);
  cf_data_options.prefix_extractor =
      std::make_shared<MvccLogicalKeyPrefixTransform>();

  rocksdb::BlockBasedTableOptions cf_data_table_opts;
  cf_data_table_opts.filter_policy.reset(
      rocksdb::NewBloomFilterPolicy(10, /*use_block_based_builder=*/false));
  cf_data_table_opts.whole_key_filtering = false;
  cf_data_table_opts.block_cache = block_cache;
  cf_data_table_opts.cache_index_and_filter_blocks = true;
  cf_data_table_opts.pin_l0_filter_and_index_blocks_in_cache = true;
  cf_data_options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(cf_data_table_opts));

  const std::vector<rocksdb::ColumnFamilyDescriptor> descriptors = {
      {rocksdb::kDefaultColumnFamilyName, cf_default_options},
      {kCfMetaName, cf_default_options},
      {kCfDataName, cf_data_options},
  };

  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  std::unique_ptr<rocksdb::DB> db;
  const rocksdb::Status status =
      rocksdb::DB::Open(db_options, data_dir, descriptors, &handles, &db);

  if (!status.ok() || handles.size() != descriptors.size() || !db) {
    // Clean up any partially returned handles before releasing `db`.
    if (db) {
      for (rocksdb::ColumnFamilyHandle* handle : handles) {
        if (handle != nullptr) {
          db->DestroyColumnFamilyHandle(handle);
        }
      }
    }
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Failed to open RocksDB at '" + data_dir + "': " + status.ToString());
  }

  return std::unique_ptr<RocksEngine>(new RocksEngine(
      data_dir, std::move(gc_state), std::move(block_cache),
      std::move(write_buffer_manager), std::move(db), handles[0], handles[1],
      handles[2]));
}

void RocksEngine::NotifyDataRangeDeleted() noexcept {
  if (gc_state_) {
    // Release store pairs with `acquire` loads in `Database::RunVacuumInternal`
    // so background GC wakes cleanly after DDL `DeleteRange` commits.
    gc_state_->ddl_delete_gen.fetch_add(1, std::memory_order_release);
  }
}

Status RocksEngine::CompactData(std::atomic<bool>* canceled) {
  if (canceled != nullptr && canceled->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "RocksDB CompactData canceled");
  }

  const uint64_t before_full =
      gc_state_
          ? gc_state_->manual_full_compactions.load(std::memory_order_acquire)
          : 0;

  rocksdb::CompactRangeOptions compact_opts;
  // Serialize against background compactions and flush active memtables
  // inside RocksDB's exclusive manual-compaction gate so RocksDB guarantees
  // `is_full_compaction == true` and `MvccCompactionFilter` deterministically
  // purges top-level tombstones without leaking them across partial passes.
  compact_opts.exclusive_manual_compaction = true;
  // Re-run existing bottommost SSTs through `MvccCompactionFilter` whenever
  // snapshots close, while avoiding double-compacting SSTs created in this
  // same `CompactRange()` pass.
  compact_opts.bottommost_level_compaction =
      rocksdb::BottommostLevelCompaction::kForceOptimized;
  // Enforce single-threaded contiguous key scanning per compaction job.
  compact_opts.max_subcompactions = 1;
  // Wire cooperative cancellation so `~Database()` aborts in-flight background
  // compactions promptly instead of blocking shutdown.
  compact_opts.canceled = canceled;

  const rocksdb::Status status =
      db_->CompactRange(compact_opts, cf_data_, nullptr, nullptr);
  if (!status.ok()) {
    if (canceled != nullptr && canceled->load(std::memory_order_acquire) &&
        status.IsIncomplete()) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "RocksDB CompactData canceled");
    }
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksDB CompactData failed: " + status.ToString());
  }

  if (canceled != nullptr && canceled->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "RocksDB CompactData canceled");
  }

  // Why a bounded bottommost consolidation pass can be needed:
  //   Because `KeyCodec` encodes MVCC keys as `[logical_key][~commit_ts BE]`,
  //   newer versions (`~ts_new`) sort strictly BEFORE older versions
  //   (`~ts_old`). When an upper-level SST or flushed MemTable ends at
  //   `k||~ts_new` and an existing bottommost SST starts at `k||~ts_old`,
  //   RocksDB treats their key ranges as disjoint: pass 1 cascades the upper
  //   SST into the bottommost level with `is_full_compaction == false` (so
  //   top tombstones are kept), and `kForceOptimized` intentionally skips
  //   re-compacting files newly written into the bottommost level during the
  //   same `CompactRange()` call. Similarly, if pass 1 chunked a previously
  //   large bottommost level and shrunk it back below `max_compaction_bytes`,
  //   no single job saw `is_full_compaction == true`.
  //
  //   In normal single-pass bottommost compactions, pass 1 already increments
  //   `manual_full_compactions` so `after_full != before_full` and we return
  //   immediately with zero extra work. Otherwise, when multiple SSTs sit
  //   within `max_compaction_bytes`, run ONE bounded bottommost consolidation
  //   pass so adjacent SSTs merge in a single full compaction.
  if (gc_state_) {
    const uint64_t after_full =
        gc_state_->manual_full_compactions.load(std::memory_order_acquire);
    if (after_full == before_full) {
      rocksdb::ColumnFamilyMetaData after_meta;
      db_->GetColumnFamilyMetaData(cf_data_, &after_meta);
      const uint64_t max_compaction_bytes =
          db_->GetOptions(cf_data_).max_compaction_bytes;
      if (after_meta.file_count > 1 &&
          after_meta.size <= max_compaction_bytes) {
        const rocksdb::Status consolidation_status =
            db_->CompactRange(compact_opts, cf_data_, nullptr, nullptr);
        if (!consolidation_status.ok()) {
          if (canceled != nullptr &&
              canceled->load(std::memory_order_acquire) &&
              consolidation_status.IsIncomplete()) {
            return Status::Error(SqlState::QUERY_CANCELED,
                                 "RocksDB CompactData canceled");
          }
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "RocksDB CompactData consolidation failed: " +
                  consolidation_status.ToString());
        }
      }
    }
  }

  return Status::Ok();
}

Result<std::optional<std::string>> RocksEngine::GetMeta(
    std::string_view key) const {
  std::string value;
  const rocksdb::Status status = db_->Get(
      rocksdb::ReadOptions(), cf_meta_,
      rocksdb::Slice(key.data(), key.size()), &value);

  if (status.IsNotFound()) {
    return std::optional<std::string>{std::nullopt};
  }

  if (!status.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksDB GetMeta failed: " + status.ToString());
  }

  return std::optional<std::string>{std::move(value)};
}

Status RocksEngine::WriteBatch(rocksdb::WriteBatch* batch, bool sync_wal) {
  if (batch == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngine::WriteBatch called with null batch");
  }

  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status = db_->Write(write_opts, batch);
  if (!status.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksDB WriteBatch failed: " + status.ToString());
  }

  return Status::Ok();
}

std::unique_ptr<rocksdb::Iterator> RocksEngine::NewDataIterator(
    const rocksdb::ReadOptions& opts) const {
  // Always enforce total-order iteration so range scans, backward `SeekToLast`
  // scans, catalog overlays, and commit-time conflict scans never get clipped
  // by `cf_data`'s `MvccLogicalKeyPrefixTransform`.
  rocksdb::ReadOptions effective_opts = opts;
  effective_opts.total_order_seek = true;
  effective_opts.prefix_same_as_start = false;
  return std::unique_ptr<rocksdb::Iterator>(
      db_->NewIterator(effective_opts, cf_data_));
}

std::unique_ptr<rocksdb::Iterator> RocksEngine::NewPointDataIterator(
    const rocksdb::ReadOptions& opts) const {
  // Engage `cf_data`'s MVCC logical-key Prefix Bloom Filter (`total_order_seek
  // = false`, `prefix_same_as_start = true`). Clear `iterate_upper_bound` so
  // RocksDB never observes a cross-prefix upper bound (which is UB when
  // `total_order_seek = false` and `auto_prefix_mode = false`).
  rocksdb::ReadOptions effective_opts = opts;
  effective_opts.total_order_seek = false;
  effective_opts.prefix_same_as_start = true;
  effective_opts.iterate_upper_bound = nullptr;
  return std::unique_ptr<rocksdb::Iterator>(
      db_->NewIterator(effective_opts, cf_data_));
}

std::vector<std::string> RocksEngine::CollectTableSplitKeys(
    uint32_t table_id, size_t max_splits) const {
  if (db_ == nullptr || cf_data_ == nullptr || max_splits <= 1) {
    return {};
  }

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(table_id);
  rocksdb::ColumnFamilyMetaData meta;
  db_->GetColumnFamilyMetaData(cf_data_, &meta);

  std::vector<std::string> endpoints;
  for (const rocksdb::LevelMetaData& level : meta.levels) {
    for (const rocksdb::SstFileMetaData& sst : level.files) {
      auto consider = [&](const std::string& raw_key) {
        std::string_view lk;
        uint64_t ts = 0;
        if (!KeyCodec::DecodeMvccKey(raw_key, &lk, &ts)) {
          return;
        }
        // Strictly verify table prefix membership and non-empty PK suffix so
        // adjacent-table keys or bare prefixes never leak into split points.
        if (lk.size() > table_prefix.size() && lk.starts_with(table_prefix)) {
          endpoints.emplace_back(lk.data(), lk.size());
        }
      };
      consider(sst.smallestkey);
      consider(sst.largestkey);
    }
  }

  if (endpoints.size() < 3) {
    // At most one SST covers this table (<= 2 endpoints): no interior split.
    return {};
  }

  std::sort(endpoints.begin(), endpoints.end());
  endpoints.erase(std::unique(endpoints.begin(), endpoints.end()),
                  endpoints.end());
  if (endpoints.size() < 3) {
    return {};
  }

  // Emit ONLY interior split keys strictly inside `(global_min, global_max)`
  // so single-SST tables produce 0 splits and cleanly use batched morsels.
  const std::string global_min = endpoints.front();
  const std::string global_max = endpoints.back();
  std::vector<std::string> interior;
  interior.reserve(endpoints.size() - 2);
  for (size_t i = 1; i + 1 < endpoints.size(); ++i) {
    if (endpoints[i] > global_min && endpoints[i] < global_max) {
      interior.push_back(std::move(endpoints[i]));
    }
  }

  const size_t max_keys = max_splits - 1;
  if (interior.size() <= max_keys) {
    return interior;
  }

  // Evenly downsample interior split keys to `max_splits - 1`.
  std::vector<std::string> sampled;
  sampled.reserve(max_keys);
  for (size_t i = 0; i < max_keys; ++i) {
    const size_t idx = ((i + 1) * interior.size()) / (max_keys + 1);
    sampled.push_back(interior[std::min(idx, interior.size() - 1)]);
  }
  sampled.erase(std::unique(sampled.begin(), sampled.end()), sampled.end());
  return sampled;
}

std::vector<std::string> RocksEngine::CollectRangeSplitKeys(
    std::string_view start_key, std::string_view end_key,
    size_t max_splits) const {
  if (db_ == nullptr || cf_data_ == nullptr || max_splits <= 1) {
    return {};
  }
  if (!end_key.empty() && start_key >= end_key) {
    return {};
  }

  rocksdb::ColumnFamilyMetaData meta;
  db_->GetColumnFamilyMetaData(cf_data_, &meta);

  // Collect every SST boundary logical key strictly inside `(start_key,
  // end_key)` BEFORE downsampling so narrow sub-ranges never lose interior
  // splits to unrelated keyspaces.
  std::vector<std::string> interior;
  for (const rocksdb::LevelMetaData& level : meta.levels) {
    for (const rocksdb::SstFileMetaData& sst : level.files) {
      auto consider = [&](const std::string& raw_key) {
        std::string_view lk;
        uint64_t ts = 0;
        if (!KeyCodec::DecodeMvccKey(raw_key, &lk, &ts)) {
          return;
        }
        if (lk <= start_key) {
          return;
        }
        if (!end_key.empty() && lk >= end_key) {
          return;
        }
        interior.emplace_back(lk.data(), lk.size());
      };
      consider(sst.smallestkey);
      consider(sst.largestkey);
    }
  }

  if (interior.empty()) {
    return {};
  }

  std::sort(interior.begin(), interior.end());
  interior.erase(std::unique(interior.begin(), interior.end()), interior.end());

  const size_t max_keys = max_splits - 1;
  if (interior.size() <= max_keys) {
    return interior;
  }

  // Evenly downsample interior split keys to at most `max_splits - 1`.
  std::vector<std::string> sampled;
  sampled.reserve(max_keys);
  for (size_t i = 0; i < max_keys; ++i) {
    const size_t idx = ((i + 1) * interior.size()) / (max_keys + 1);
    sampled.push_back(interior[std::min(idx, interior.size() - 1)]);
  }
  sampled.erase(std::unique(sampled.begin(), sampled.end()), sampled.end());
  return sampled;
}

}  // namespace rocksql
