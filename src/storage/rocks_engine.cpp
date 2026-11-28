// =============================================================================
// storage/rocks_engine.cpp — RocksDB Column Family Storage Wrapper
// =============================================================================

#include "storage/rocks_engine.hpp"

#include <filesystem>
#include <system_error>
#include <utility>
#include <vector>

#include <rocksdb/metadata.h>

#include "txn/mvcc_gc.hpp"

namespace rocksql {
namespace {

// Returns true when `cf` currently holds MemTable entries or SST files above
// the bottommost level (`0 .. levels.size() - 2`).
[[nodiscard]] bool HasUpperLevelOrMemtableData(
    rocksdb::DB* db, rocksdb::ColumnFamilyHandle* cf) {
  uint64_t active_mem_entries = 0;
  if (db->GetIntProperty(cf, rocksdb::DB::Properties::kNumEntriesActiveMemTable,
                         &active_mem_entries) &&
      active_mem_entries > 0) {
    return true;
  }

  uint64_t imm_mem_entries = 0;
  if (db->GetIntProperty(cf, rocksdb::DB::Properties::kNumEntriesImmMemTables,
                         &imm_mem_entries) &&
      imm_mem_entries > 0) {
    return true;
  }

  rocksdb::ColumnFamilyMetaData meta;
  db->GetColumnFamilyMetaData(cf, &meta);
  if (meta.levels.size() <= 1) {
    return false;
  }
  for (size_t i = 0; i + 1 < meta.levels.size(); ++i) {
    if (!meta.levels[i].files.empty()) {
      return true;
    }
  }
  return false;
}

}  // namespace

RocksEngine::RocksEngine(std::shared_ptr<GcState> gc_state,
                         std::unique_ptr<rocksdb::DB> db,
                         rocksdb::ColumnFamilyHandle* cf_default,
                         rocksdb::ColumnFamilyHandle* cf_meta,
                         rocksdb::ColumnFamilyHandle* cf_data) noexcept
    : gc_state_(std::move(gc_state)),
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
    const std::string& data_dir) {
  std::error_code ec;
  std::filesystem::create_directories(data_dir, ec);
  if (ec) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Failed to create RocksDB data directory '" + data_dir +
            "': " + ec.message());
  }

  auto gc_state = std::make_shared<GcState>();

  rocksdb::DBOptions db_options;
  db_options.create_if_missing = true;
  db_options.create_missing_column_families = true;

  // Invariant: Keep `max_subcompactions = 1` across the entire DB so RocksDB
  // never splits a compaction key range across parallel threads. Parallel
  // subcompactions could slice one `[logical_key][~commit_ts BE]` version run
  // across separate `MvccCompactionFilter` instances, preventing the lower
  // slice from observing the newest live/tombstone baseline above it.
  db_options.max_subcompactions = 1;

  // Only `cf_data` carries MVCC-encoded keys (`[logical_key][~commit_ts BE]`)
  // and receives `MvccCompactionFilterFactory`. Keep `default` and `cf_meta`
  // unfiltered so non-MVCC metadata keys are never inspected by MVCC GC.
  const rocksdb::ColumnFamilyOptions cf_default_options;
  rocksdb::ColumnFamilyOptions cf_data_options;
  cf_data_options.compaction_filter_factory =
      CreateMvccCompactionFilterFactory(gc_state);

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

  return std::unique_ptr<RocksEngine>(
      new RocksEngine(std::move(gc_state), std::move(db), handles[0],
                      handles[1], handles[2]));
}

void RocksEngine::NotifyDataRangeDeleted() noexcept {
  if (gc_state_) {
    // Release store pairs with `acquire` loads in `Database::RunVacuumInternal`
    // so background GC wakes cleanly after DDL `DeleteRange` commits.
    gc_state_->ddl_delete_gen.fetch_add(1, std::memory_order_release);
  }
}

Status RocksEngine::CompactData() {
  const bool before_had_upper_data =
      HasUpperLevelOrMemtableData(db_.get(), cf_data_);
  const uint64_t before_full =
      gc_state_
          ? gc_state_->manual_full_compactions.load(std::memory_order_acquire)
          : 0;

  rocksdb::CompactRangeOptions compact_opts;
  // Serialize against background compactions and flush active memtables
  // inside RocksDB's exclusive manual-compaction gate so no background
  // compaction can race between an external `Flush()` and `CompactRange()`.
  compact_opts.exclusive_manual_compaction = true;
  // Re-run existing bottommost SSTs through `MvccCompactionFilter` whenever
  // snapshots close, while avoiding double-compacting SSTs created in this
  // same `CompactRange()` pass.
  compact_opts.bottommost_level_compaction =
      rocksdb::BottommostLevelCompaction::kForceOptimized;
  // Enforce single-threaded contiguous key scanning per compaction job.
  compact_opts.max_subcompactions = 1;

  const rocksdb::Status status =
      db_->CompactRange(compact_opts, cf_data_, nullptr, nullptr);
  if (!status.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksDB CompactData failed: " + status.ToString());
  }

  // Why a bounded consolidation pass can be needed:
  //   Because `KeyCodec` encodes MVCC keys as `[logical_key][~commit_ts BE]`,
  //   newer versions (`~ts_new`) sort strictly BEFORE older versions
  //   (`~ts_old`). When an upper-level SST or flushed MemTable ends at
  //   `k||~ts_new` and an existing bottommost SST starts at `k||~ts_old`,
  //   RocksDB treats their key ranges as disjoint: pass 1 cascades the upper
  //   SST into the bottommost level with `is_full_compaction == false` (so
  //   top tombstones are kept), and `kForceOptimized` intentionally skips
  //   re-compacting files newly written into the bottommost level during the
  //   same `CompactRange()` call.
  //
  //   When upper/MemTable data existed before pass 1, no job during pass 1
  //   observed `is_full_compaction == true`, and multiple SSTs now sit within
  //   `max_compaction_bytes`, run ONE bottommost consolidation pass so those
  //   adjacent bottommost SSTs merge in a single full compaction.
  if (before_had_upper_data && gc_state_) {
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
  return std::unique_ptr<rocksdb::Iterator>(db_->NewIterator(opts, cf_data_));
}

}  // namespace rocksql
