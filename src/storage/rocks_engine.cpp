// =============================================================================
// storage/rocks_engine.cpp — 4-CF RocksDB User-Defined Timestamp Storage Engine
// =============================================================================
//
// Owns all direct `<rocksdb/...>` calls behind `RocksEngine::Impl` and
// `StorageWriteBatch::Impl` so `RocksDB::rocksdb` stays strictly `PRIVATE`
// inside `rocksql_storage`.
// =============================================================================

#include "storage/rocks_engine.hpp"

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <rocksdb/advanced_cache.h>
#include <rocksdb/cache.h>
#include <rocksdb/comparator.h>
#include <rocksdb/convenience.h>
#include <rocksdb/db.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/iterator.h>
#include <rocksdb/metadata.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/table.h>
#include <rocksdb/write_batch.h>
#include <rocksdb/write_buffer_manager.h>

#include "common/config.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine_test_access.hpp"

namespace rocksql {

// =============================================================================
// RocksEngine::Impl — Owned RocksDB Instance & Column Family Handles
// =============================================================================

struct RocksEngine::Impl {
  // Declared BEFORE `db` so C++ reverse member destruction destroys `db`
  // before `block_cache` and `write_buffer_manager`.
  std::shared_ptr<rocksdb::Cache> block_cache;
  std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager;

  std::unique_ptr<rocksdb::DB> db;
  rocksdb::ColumnFamilyHandle* cf_default = nullptr;
  rocksdb::ColumnFamilyHandle* cf_meta = nullptr;
  rocksdb::ColumnFamilyHandle* cf_data = nullptr;
  rocksdb::ColumnFamilyHandle* cf_index = nullptr;
  rocksdb::ColumnFamilyHandle* cf_sys = nullptr;

  ~Impl() {
    if (!db) {
      return;
    }

    // RocksDB mandates destroying every ColumnFamilyHandle opened via DB::Open
    // BEFORE closing or deleting the DB object; otherwise RocksDB leaks handles
    // and trips internal debug assertions on teardown.
    if (cf_sys != nullptr) {
      db->DestroyColumnFamilyHandle(cf_sys);
      cf_sys = nullptr;
    }
    if (cf_index != nullptr) {
      db->DestroyColumnFamilyHandle(cf_index);
      cf_index = nullptr;
    }
    if (cf_data != nullptr) {
      db->DestroyColumnFamilyHandle(cf_data);
      cf_data = nullptr;
    }
    if (cf_meta != nullptr) {
      db->DestroyColumnFamilyHandle(cf_meta);
      cf_meta = nullptr;
    }
    if (cf_default != nullptr) {
      db->DestroyColumnFamilyHandle(cf_default);
      cf_default = nullptr;
    }

    (void)db->Close();
    db.reset();
  }

  // Routes a logical key (or keyspace prefix) to its owning UDT Column Family:
  //   - `KeyCodec::kMetaPrefix  (0x03)` -> `cf_meta`
  //   - `KeyCodec::kIndexPrefix (0x02)` -> `cf_index`
  //   - otherwise (`0x01`)              -> `cf_data`
  [[nodiscard]] rocksdb::ColumnFamilyHandle* DataCfForKey(
      std::string_view logical_key) const noexcept {
    if (!logical_key.empty()) {
      const uint8_t tag = static_cast<uint8_t>(logical_key[0]);
      if (tag == KeyCodec::kMetaPrefix) {
        return cf_meta;
      }
      if (tag == KeyCodec::kIndexPrefix) {
        return cf_index;
      }
    }
    return cf_data;
  }
};

// =============================================================================
// StorageWriteBatch::Impl — Opaque RocksDB WriteBatch Wrapper
// =============================================================================

struct StorageWriteBatch::Impl {
  const RocksEngine* engine = nullptr;
  rocksdb::WriteBatch batch;
};

StorageWriteBatch::StorageWriteBatch(const RocksEngine* engine)
    : impl_(std::make_unique<Impl>()) {
  impl_->engine = engine;
}

StorageWriteBatch::~StorageWriteBatch() = default;
StorageWriteBatch::StorageWriteBatch(StorageWriteBatch&& other) noexcept =
    default;
StorageWriteBatch& StorageWriteBatch::operator=(
    StorageWriteBatch&& other) noexcept = default;

void StorageWriteBatch::PutUdt(std::string_view logical_key, uint64_t ts,
                               std::string_view value) {
  assert(impl_ != nullptr && impl_->engine != nullptr &&
         impl_->engine->impl_ != nullptr);
  std::string ts_buf;
  rocksdb::EncodeU64Ts(ts, &ts_buf);
  rocksdb::ColumnFamilyHandle* cf =
      impl_->engine->impl_->DataCfForKey(logical_key);
  impl_->batch.Put(cf, rocksdb::Slice(logical_key.data(), logical_key.size()),
                   rocksdb::Slice(ts_buf),
                   rocksdb::Slice(value.data(), value.size()));
}

void StorageWriteBatch::DeleteUdt(std::string_view logical_key, uint64_t ts) {
  assert(impl_ != nullptr && impl_->engine != nullptr &&
         impl_->engine->impl_ != nullptr);
  std::string ts_buf;
  rocksdb::EncodeU64Ts(ts, &ts_buf);
  rocksdb::ColumnFamilyHandle* cf =
      impl_->engine->impl_->DataCfForKey(logical_key);
  impl_->batch.Delete(cf,
                      rocksdb::Slice(logical_key.data(), logical_key.size()),
                      rocksdb::Slice(ts_buf));
}

void StorageWriteBatch::DeleteRangeUdt(std::string_view start_key,
                                       std::string_view end_key, uint64_t ts) {
  assert(impl_ != nullptr && impl_->engine != nullptr &&
         impl_->engine->impl_ != nullptr);
  std::string ts_buf;
  rocksdb::EncodeU64Ts(ts, &ts_buf);
  rocksdb::ColumnFamilyHandle* cf =
      impl_->engine->impl_->DataCfForKey(start_key);
  impl_->batch.DeleteRange(cf,
                           rocksdb::Slice(start_key.data(), start_key.size()),
                           rocksdb::Slice(end_key.data(), end_key.size()),
                           rocksdb::Slice(ts_buf));
}

void StorageWriteBatch::PutSys(std::string_view key, std::string_view value) {
  assert(impl_ != nullptr && impl_->engine != nullptr &&
         impl_->engine->impl_ != nullptr);
  impl_->batch.Put(impl_->engine->impl_->cf_sys,
                   rocksdb::Slice(key.data(), key.size()),
                   rocksdb::Slice(value.data(), value.size()));
}

void StorageWriteBatch::DeleteSys(std::string_view key) {
  assert(impl_ != nullptr && impl_->engine != nullptr &&
         impl_->engine->impl_ != nullptr);
  impl_->batch.Delete(impl_->engine->impl_->cf_sys,
                      rocksdb::Slice(key.data(), key.size()));
}

void StorageWriteBatch::SetSavePoint() {
  assert(impl_ != nullptr);
  impl_->batch.SetSavePoint();
}

Status StorageWriteBatch::RollbackToSavePoint() {
  assert(impl_ != nullptr);
  const rocksdb::Status st = impl_->batch.RollbackToSavePoint();
  if (!st.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StorageWriteBatch::RollbackToSavePoint failed: " + st.ToString());
  }
  return Status::Ok();
}

Status StorageWriteBatch::PopSavePoint() {
  assert(impl_ != nullptr);
  const rocksdb::Status st = impl_->batch.PopSavePoint();
  if (!st.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StorageWriteBatch::PopSavePoint failed: " + st.ToString());
  }
  return Status::Ok();
}

void StorageWriteBatch::Clear() {
  assert(impl_ != nullptr);
  impl_->batch.Clear();
}

uint32_t StorageWriteBatch::Count() const noexcept {
  return impl_ != nullptr ? impl_->batch.Count() : 0u;
}

size_t StorageWriteBatch::ApproximateDataSize() const noexcept {
  return impl_ != nullptr ? impl_->batch.GetDataSize() : 0u;
}

namespace {

constexpr size_t kUdtTimestampBytes = sizeof(uint64_t);
constexpr size_t kCfDataBlockSizeBytes = 16u * 1024u;
constexpr size_t kCfIndexBlockSizeBytes = 4u * 1024u;

// Strips the trailing 8-byte User-Defined Timestamp appended by RocksDB's
// `BytewiseComparatorWithU64Ts` from `SstFileMetaData::smallestkey` /
// `largestkey`. Returns false if `raw_key` has no non-empty logical prefix.
bool StripUdtTimestamp(std::string_view raw_key,
                       std::string_view* logical_key_out) noexcept {
  if (raw_key.size() <= kUdtTimestampBytes) {
    return false;
  }
  *logical_key_out = raw_key.substr(0, raw_key.size() - kUdtTimestampBytes);
  return true;
}

// Decodes a RocksDB `GetFullHistoryTsLow` buffer (empty means watermark 0).
Result<uint64_t> DecodeTsLowBuffer(const std::string& buf) {
  if (buf.empty()) {
    return uint64_t{0};
  }
  uint64_t ts = 0;
  if (!rocksdb::DecodeU64Ts(rocksdb::Slice(buf), &ts).ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::Open: corrupted full_history_ts_low timestamp");
  }
  return ts;
}

// RocksDB-backed concrete implementation of `StorageIterator` for UDT column
// families (`cf_data` and `cf_index`).
//
// Member Lifetime Invariant:
//   `ts_buf_`, `lower_bound_buf_`, `upper_bound_buf_`, and their corresponding
//   `rocksdb::Slice` descriptors are declared STRICTLY BEFORE `iter_` so C++
//   reverse-order destruction destroys `iter_` before any buffer referenced by
//   `ReadOptions` is freed.
class RocksStorageIterator final : public StorageIterator {
 public:
  RocksStorageIterator(rocksdb::DB* db, rocksdb::ColumnFamilyHandle* cf,
                       uint64_t read_ts, std::string_view start_key,
                       std::string_view end_key, ScanReadOptions scan_opts)
      : lower_bound_buf_(start_key), upper_bound_buf_(end_key) {
    rocksdb::EncodeU64Ts(read_ts, &ts_buf_);
    ts_slice_ = rocksdb::Slice(ts_buf_);

    rocksdb::ReadOptions read_opts;
    read_opts.timestamp = &ts_slice_;
    read_opts.iter_start_ts = nullptr;
    read_opts.fill_cache = scan_opts.fill_cache;
    read_opts.auto_readahead_size = scan_opts.auto_readahead;
    if (scan_opts.readahead_size > 0) {
      read_opts.readahead_size = scan_opts.readahead_size;
    }

    if (!lower_bound_buf_.empty()) {
      lower_bound_slice_ = rocksdb::Slice(lower_bound_buf_);
      read_opts.iterate_lower_bound = &lower_bound_slice_;
    }
    if (!upper_bound_buf_.empty()) {
      upper_bound_slice_ = rocksdb::Slice(upper_bound_buf_);
      read_opts.iterate_upper_bound = &upper_bound_slice_;
    }

    iter_.reset(db->NewIterator(read_opts, cf));
  }

  ~RocksStorageIterator() override = default;

  bool Valid() const noexcept override {
    return iter_ != nullptr && iter_->Valid();
  }

  void Seek(std::string_view key) override {
    if (iter_ != nullptr) {
      iter_->Seek(rocksdb::Slice(key.data(), key.size()));
    }
  }

  void SeekForPrev(std::string_view key) override {
    if (iter_ != nullptr) {
      iter_->SeekForPrev(rocksdb::Slice(key.data(), key.size()));
    }
  }

  void SeekToFirst() override {
    if (iter_ != nullptr) {
      iter_->SeekToFirst();
    }
  }

  void SeekToLast() override {
    if (iter_ != nullptr) {
      iter_->SeekToLast();
    }
  }

  void Next() override {
    if (iter_ != nullptr) {
      iter_->Next();
    }
  }

  void Prev() override {
    if (iter_ != nullptr) {
      iter_->Prev();
    }
  }

  std::string_view Key() const noexcept override {
    const rocksdb::Slice k = iter_->key();
    return std::string_view(k.data(), k.size());
  }

  std::string_view Value() const noexcept override {
    const rocksdb::Slice v = iter_->value();
    return std::string_view(v.data(), v.size());
  }

  uint64_t Timestamp() const noexcept override {
    uint64_t ts = 0;
    const rocksdb::Slice raw_ts = iter_->timestamp();
    if (!rocksdb::DecodeU64Ts(raw_ts, &ts).ok()) {
      return 0;
    }
    return ts;
  }

  Status status() const override {
    if (iter_ == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksStorageIterator failed to allocate underlying RocksDB iterator");
    }
    const rocksdb::Status st = iter_->status();
    if (!st.ok()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RocksDB scan failed: " + st.ToString());
    }
    return Status::Ok();
  }

 private:
  std::string ts_buf_;
  std::string lower_bound_buf_;
  std::string upper_bound_buf_;
  rocksdb::Slice ts_slice_;
  rocksdb::Slice lower_bound_slice_;
  rocksdb::Slice upper_bound_slice_;

  // Destroyed FIRST before any owned Slice backing buffer above.
  std::unique_ptr<rocksdb::Iterator> iter_;
};

// RocksDB-backed concrete implementation of `StorageIterator` for non-UDT
// column families (`cf_sys` and transitional non-UDT `cf_meta`).
class RocksPlainStorageIterator final : public StorageIterator {
 public:
  RocksPlainStorageIterator(rocksdb::DB* db, rocksdb::ColumnFamilyHandle* cf,
                            std::string_view lower_bound,
                            std::string_view upper_bound)
      : lower_bound_buf_(lower_bound), upper_bound_buf_(upper_bound) {
    rocksdb::ReadOptions read_opts;
    if (!lower_bound_buf_.empty()) {
      lower_bound_slice_ = rocksdb::Slice(lower_bound_buf_);
      read_opts.iterate_lower_bound = &lower_bound_slice_;
    }
    if (!upper_bound_buf_.empty()) {
      upper_bound_slice_ = rocksdb::Slice(upper_bound_buf_);
      read_opts.iterate_upper_bound = &upper_bound_slice_;
    }
    iter_.reset(db->NewIterator(read_opts, cf));
  }

  ~RocksPlainStorageIterator() override = default;

  bool Valid() const noexcept override {
    return iter_ != nullptr && iter_->Valid();
  }

  void Seek(std::string_view key) override {
    if (iter_ != nullptr) {
      iter_->Seek(rocksdb::Slice(key.data(), key.size()));
    }
  }

  void SeekForPrev(std::string_view key) override {
    if (iter_ != nullptr) {
      iter_->SeekForPrev(rocksdb::Slice(key.data(), key.size()));
    }
  }

  void SeekToFirst() override {
    if (iter_ != nullptr) {
      iter_->SeekToFirst();
    }
  }

  void SeekToLast() override {
    if (iter_ != nullptr) {
      iter_->SeekToLast();
    }
  }

  void Next() override {
    if (iter_ != nullptr) {
      iter_->Next();
    }
  }

  void Prev() override {
    if (iter_ != nullptr) {
      iter_->Prev();
    }
  }

  std::string_view Key() const noexcept override {
    const rocksdb::Slice k = iter_->key();
    return std::string_view(k.data(), k.size());
  }

  std::string_view Value() const noexcept override {
    const rocksdb::Slice v = iter_->value();
    return std::string_view(v.data(), v.size());
  }

  uint64_t Timestamp() const noexcept override { return 0; }

  Status status() const override {
    if (iter_ == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RocksPlainStorageIterator failed to allocate "
                           "underlying RocksDB iterator");
    }
    const rocksdb::Status st = iter_->status();
    if (!st.ok()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RocksDB plain scan failed: " + st.ToString());
    }
    return Status::Ok();
  }

 private:
  std::string lower_bound_buf_;
  std::string upper_bound_buf_;
  rocksdb::Slice lower_bound_slice_;
  rocksdb::Slice upper_bound_slice_;

  // Destroyed FIRST before any owned Slice backing buffer above.
  std::unique_ptr<rocksdb::Iterator> iter_;
};

}  // namespace

// =============================================================================
// RocksEngineTestAccess — White-Box Test-Only Handle Inspector
// =============================================================================

rocksdb::DB* RocksEngineTestAccess::Db(const RocksEngine* engine) noexcept {
  return (engine != nullptr && engine->impl_ != nullptr)
             ? engine->impl_->db.get()
             : nullptr;
}

rocksdb::ColumnFamilyHandle* RocksEngineTestAccess::CfMeta(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr && engine->impl_ != nullptr)
             ? engine->impl_->cf_meta
             : nullptr;
}

rocksdb::ColumnFamilyHandle* RocksEngineTestAccess::CfData(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr && engine->impl_ != nullptr)
             ? engine->impl_->cf_data
             : nullptr;
}

rocksdb::ColumnFamilyHandle* RocksEngineTestAccess::CfIndex(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr && engine->impl_ != nullptr)
             ? engine->impl_->cf_index
             : nullptr;
}

rocksdb::ColumnFamilyHandle* RocksEngineTestAccess::CfSys(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr && engine->impl_ != nullptr)
             ? engine->impl_->cf_sys
             : nullptr;
}

std::shared_ptr<rocksdb::Cache> RocksEngineTestAccess::BlockCache(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr && engine->impl_ != nullptr)
             ? engine->impl_->block_cache
             : nullptr;
}

std::shared_ptr<rocksdb::WriteBufferManager>
RocksEngineTestAccess::WriteBufferManager(const RocksEngine* engine) noexcept {
  return (engine != nullptr && engine->impl_ != nullptr)
             ? engine->impl_->write_buffer_manager
             : nullptr;
}

// =============================================================================
// RocksEngine Lifecycle
// =============================================================================

RocksEngine::RocksEngine(std::string data_dir, std::unique_ptr<Impl> impl,
                         uint64_t initial_ts_low) noexcept
    : data_dir_(std::move(data_dir)),
      impl_(std::move(impl)),
      last_ts_low_(initial_ts_low),
      data_ts_low_(initial_ts_low),
      index_ts_low_(initial_ts_low),
      meta_ts_low_(initial_ts_low) {}

RocksEngine::~RocksEngine() = default;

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

  // Create one explicit shared LRU Block Cache across all column families and
  // one independent `WriteBufferManager` (`cache = nullptr`) so OLTP write
  // memtables are bounded without silently evicting hot OLTP read blocks.
  std::shared_ptr<rocksdb::Cache> block_cache =
      rocksdb::NewLRUCache(static_cast<size_t>(eff_block_cache_bytes));
  auto write_buffer_manager = std::make_shared<rocksdb::WriteBufferManager>(
      static_cast<size_t>(eff_write_buffer_bytes), /*cache=*/nullptr);

  rocksdb::DBOptions db_options;
  db_options.create_if_missing = true;
  db_options.create_missing_column_families = true;
  db_options.write_buffer_manager = write_buffer_manager;
  db_options.max_background_jobs = static_cast<int>(eff_bg_jobs);

  // Native RocksDB UDT handles version ordering and `full_history_ts_low`
  // pruning internally without a stateful single-threaded CompactionFilter,
  // unlocking parallel subcompactions across large LSM ranges.
  db_options.max_subcompactions = 4;

  // Non-UDT options for the unused `default` RocksDB sentinel CF.
  rocksdb::ColumnFamilyOptions cf_default_options;
  cf_default_options.compression = rocksdb::kLZ4Compression;

  rocksdb::BlockBasedTableOptions cf_default_table_opts;
  cf_default_table_opts.block_cache = block_cache;
  cf_default_options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(cf_default_table_opts));

  // `cf_sys` (non-UDT runtime watermarks, sequence counters, stats, gc_drop):
  //   - LZ4 compression + 10-bit Whole-Key Full Bloom Filter for fast point
  //     reads of `meta:last_commit_ts`, `seq_val:<sid>`, and `stats:<tid>`.
  rocksdb::ColumnFamilyOptions cf_sys_options;
  cf_sys_options.compression = rocksdb::kLZ4Compression;

  rocksdb::BlockBasedTableOptions cf_sys_table_opts;
  cf_sys_table_opts.block_size = kCfIndexBlockSizeBytes;
  cf_sys_table_opts.filter_policy.reset(
      rocksdb::NewBloomFilterPolicy(10, /*use_block_based_builder=*/false));
  cf_sys_table_opts.whole_key_filtering = true;
  cf_sys_table_opts.block_cache = block_cache;
  cf_sys_table_opts.cache_index_and_filter_blocks = true;
  cf_sys_table_opts.pin_l0_filter_and_index_blocks_in_cache = true;
  cf_sys_options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(cf_sys_table_opts));

  // `cf_meta` (MVCC-versioned catalog definitions, `0x03` prefix):
  //   - Native 64-bit User-Defined Timestamps (`BytewiseComparatorWithU64Ts`).
  //   - 4 KiB data blocks + 10-bit Whole-Key Full Bloom Filter + all-level LZ4.
  rocksdb::ColumnFamilyOptions cf_meta_options;
  cf_meta_options.comparator = rocksdb::BytewiseComparatorWithU64Ts();
  cf_meta_options.persist_user_defined_timestamps = true;
  cf_meta_options.num_levels = 7;
  cf_meta_options.compression = rocksdb::kLZ4Compression;
  cf_meta_options.bottommost_compression = rocksdb::kLZ4Compression;

  rocksdb::BlockBasedTableOptions cf_meta_table_opts;
  cf_meta_table_opts.block_size = kCfIndexBlockSizeBytes;
  cf_meta_table_opts.filter_policy.reset(
      rocksdb::NewBloomFilterPolicy(10, /*use_block_based_builder=*/false));
  cf_meta_table_opts.whole_key_filtering = true;
  cf_meta_table_opts.block_cache = block_cache;
  cf_meta_table_opts.cache_index_and_filter_blocks = true;
  cf_meta_table_opts.pin_l0_filter_and_index_blocks_in_cache = true;
  cf_meta_options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(cf_meta_table_opts));

  // `cf_data` (table rows, `0x01` prefix):
  //   - Native 64-bit User-Defined Timestamps (`BytewiseComparatorWithU64Ts`).
  //   - 16 KiB data blocks for HTAP sequential scan density.
  //   - 10-bit Whole-Key Full Bloom Filter (`whole_key_filtering = true`)
  //     accelerated directly by `DB::Get` and `DB::MultiGet`.
  //   - Tiered compression: L0/L1 LZ4 (hot OLTP) + L2..L6/bottommost ZSTD
  //     (warm/cold HTAP storage density).
  rocksdb::ColumnFamilyOptions cf_data_options;
  cf_data_options.comparator = rocksdb::BytewiseComparatorWithU64Ts();
  cf_data_options.persist_user_defined_timestamps = true;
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

  rocksdb::BlockBasedTableOptions cf_data_table_opts;
  cf_data_table_opts.block_size = kCfDataBlockSizeBytes;
  cf_data_table_opts.filter_policy.reset(
      rocksdb::NewBloomFilterPolicy(10, /*use_block_based_builder=*/false));
  cf_data_table_opts.whole_key_filtering = true;
  cf_data_table_opts.block_cache = block_cache;
  cf_data_table_opts.cache_index_and_filter_blocks = true;
  cf_data_table_opts.pin_l0_filter_and_index_blocks_in_cache = true;
  cf_data_options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(cf_data_table_opts));

  // `cf_index` (secondary & unique index entries, `0x02` prefix):
  //   - Native 64-bit User-Defined Timestamps (`BytewiseComparatorWithU64Ts`).
  //   - 4 KiB data blocks + 14-bit Whole-Key Full Bloom Filter tuned for
  //     high-selectivity OLTP index point probes and short range lookups.
  //   - All-level LZ4 to keep index decompression latency minimal.
  rocksdb::ColumnFamilyOptions cf_index_options;
  cf_index_options.comparator = rocksdb::BytewiseComparatorWithU64Ts();
  cf_index_options.persist_user_defined_timestamps = true;
  cf_index_options.num_levels = 7;
  cf_index_options.compression = rocksdb::kLZ4Compression;
  cf_index_options.bottommost_compression = rocksdb::kLZ4Compression;

  rocksdb::BlockBasedTableOptions cf_index_table_opts;
  cf_index_table_opts.block_size = kCfIndexBlockSizeBytes;
  cf_index_table_opts.filter_policy.reset(
      rocksdb::NewBloomFilterPolicy(14, /*use_block_based_builder=*/false));
  cf_index_table_opts.whole_key_filtering = true;
  cf_index_table_opts.block_cache = block_cache;
  cf_index_table_opts.cache_index_and_filter_blocks = true;
  cf_index_table_opts.pin_l0_filter_and_index_blocks_in_cache = true;
  cf_index_options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(cf_index_table_opts));

  const std::vector<rocksdb::ColumnFamilyDescriptor> descriptors = {
      {rocksdb::kDefaultColumnFamilyName, cf_default_options},
      {kCfMetaName, cf_meta_options},
      {kCfDataName, cf_data_options},
      {kCfIndexName, cf_index_options},
      {kCfSysName, cf_sys_options},
  };

  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  std::unique_ptr<rocksdb::DB> db;
  const rocksdb::Status status =
      rocksdb::DB::Open(db_options, data_dir, descriptors, &handles, &db);

  auto cleanup_handles = [&]() {
    if (db) {
      for (rocksdb::ColumnFamilyHandle* handle : handles) {
        if (handle != nullptr) {
          db->DestroyColumnFamilyHandle(handle);
        }
      }
      (void)db->Close();
    }
  };

  if (!status.ok() || handles.size() != descriptors.size() || !db) {
    cleanup_handles();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Failed to open RocksDB at '" + data_dir + "': " + status.ToString());
  }

  rocksdb::ColumnFamilyHandle* cf_default = handles[0];
  rocksdb::ColumnFamilyHandle* cf_meta = handles[1];
  rocksdb::ColumnFamilyHandle* cf_data = handles[2];
  rocksdb::ColumnFamilyHandle* cf_index = handles[3];
  rocksdb::ColumnFamilyHandle* cf_sys = handles[4];

  // Recover MANIFEST-persisted `full_history_ts_low` across all three UDT
  // column families (`cf_data`, `cf_index`, `cf_meta`) and harmonize any
  // lagging CF if a prior crash occurred mid-advancement.
  std::string data_ts_low_buf;
  std::string index_ts_low_buf;
  std::string meta_ts_low_buf;
  const rocksdb::Status s_data =
      db->GetFullHistoryTsLow(cf_data, &data_ts_low_buf);
  const rocksdb::Status s_index =
      db->GetFullHistoryTsLow(cf_index, &index_ts_low_buf);
  const rocksdb::Status s_meta =
      db->GetFullHistoryTsLow(cf_meta, &meta_ts_low_buf);
  if (!s_data.ok() || !s_index.ok() || !s_meta.ok()) {
    cleanup_handles();
    const rocksdb::Status& first_err =
        !s_data.ok() ? s_data : (!s_index.ok() ? s_index : s_meta);
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::Open: GetFullHistoryTsLow failed: " +
            first_err.ToString());
  }

  auto data_ts_res = DecodeTsLowBuffer(data_ts_low_buf);
  auto index_ts_res = DecodeTsLowBuffer(index_ts_low_buf);
  auto meta_ts_res = DecodeTsLowBuffer(meta_ts_low_buf);
  if (!data_ts_res.ok() || !index_ts_res.ok() || !meta_ts_res.ok()) {
    cleanup_handles();
    if (!data_ts_res.ok()) {
      return data_ts_res.status();
    }
    if (!index_ts_res.ok()) {
      return index_ts_res.status();
    }
    return meta_ts_res.status();
  }

  const uint64_t data_ts_low = data_ts_res.value();
  const uint64_t index_ts_low = index_ts_res.value();
  const uint64_t meta_ts_low = meta_ts_res.value();
  const uint64_t recovered_ts_low =
      std::max({data_ts_low, index_ts_low, meta_ts_low});

  auto harmonize_cf = [&](rocksdb::ColumnFamilyHandle* cf, uint64_t cur_low,
                          const char* cf_name) -> Status {
    if (recovered_ts_low <= cur_low) {
      return Status::Ok();
    }
    std::string ts_buf;
    rocksdb::EncodeU64Ts(recovered_ts_low, &ts_buf);
    if (const rocksdb::Status st = db->IncreaseFullHistoryTsLow(cf, ts_buf);
        !st.ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          std::string("RocksEngine::Open: failed to harmonize ") + cf_name +
              " ts_low: " + st.ToString());
    }
    return Status::Ok();
  };

  if (Status st = harmonize_cf(cf_data, data_ts_low, kCfDataName); !st.ok()) {
    cleanup_handles();
    return st;
  }
  if (Status st = harmonize_cf(cf_index, index_ts_low, kCfIndexName);
      !st.ok()) {
    cleanup_handles();
    return st;
  }
  if (Status st = harmonize_cf(cf_meta, meta_ts_low, kCfMetaName); !st.ok()) {
    cleanup_handles();
    return st;
  }

  auto impl = std::make_unique<Impl>();
  impl->block_cache = std::move(block_cache);
  impl->write_buffer_manager = std::move(write_buffer_manager);
  impl->db = std::move(db);
  impl->cf_default = cf_default;
  impl->cf_meta = cf_meta;
  impl->cf_data = cf_data;
  impl->cf_index = cf_index;
  impl->cf_sys = cf_sys;

  return std::unique_ptr<RocksEngine>(
      new RocksEngine(data_dir, std::move(impl), recovered_ts_low));
}

// =============================================================================
// Cache / WriteBuffer Telemetry, Watermark Advancement & Compaction
// =============================================================================

uint64_t RocksEngine::BlockCacheCapacityBytes() const noexcept {
  return (impl_ != nullptr && impl_->block_cache != nullptr)
             ? impl_->block_cache->GetCapacity()
             : 0u;
}

uint64_t RocksEngine::BlockCacheUsageBytes() const noexcept {
  return (impl_ != nullptr && impl_->block_cache != nullptr)
             ? impl_->block_cache->GetUsage()
             : 0u;
}

uint64_t RocksEngine::WriteBufferCapacityBytes() const noexcept {
  return (impl_ != nullptr && impl_->write_buffer_manager != nullptr)
             ? impl_->write_buffer_manager->buffer_size()
             : 0u;
}

uint64_t RocksEngine::WriteBufferUsageBytes() const noexcept {
  return (impl_ != nullptr && impl_->write_buffer_manager != nullptr)
             ? impl_->write_buffer_manager->memory_usage()
             : 0u;
}

void RocksEngine::NotifyDataRangeDeleted() noexcept {
  // Release increment pairs with `acquire` loads in `Database::RunVacuumInternal`
  // so background GC wakes cleanly after DDL / deferred-drop `DeleteRange`.
  ddl_delete_gen_.fetch_add(1, std::memory_order_release);
}

Status RocksEngine::AdvanceFullHistoryTsLow(uint64_t ts_low) {
  if (ts_low == 0) {
    return Status::Ok();
  }

  // Lock-free fast path when `ts_low` is already at or below the applied floor.
  if (ts_low <= last_ts_low_.load(std::memory_order_acquire)) {
    return Status::Ok();
  }

  std::lock_guard<std::mutex> lock(ts_low_mu_);
  const uint64_t cur = last_ts_low_.load(std::memory_order_relaxed);
  if (ts_low <= cur) {
    return Status::Ok();
  }

  std::string ts_buf;
  rocksdb::EncodeU64Ts(ts_low, &ts_buf);

  // Advance each UDT column family only if its applied watermark is strictly
  // below `ts_low`, so a transient failure on a later CF cannot cause a retry
  // with a smaller `ts_low` to trip RocksDB's monotonicity check.
  if (ts_low > data_ts_low_) {
    const rocksdb::Status s_data =
        impl_->db->IncreaseFullHistoryTsLow(impl_->cf_data, ts_buf);
    if (!s_data.ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::AdvanceFullHistoryTsLow(cf_data) failed: " +
              s_data.ToString());
    }
    data_ts_low_ = ts_low;
  }

  if (ts_low > index_ts_low_) {
    const rocksdb::Status s_index =
        impl_->db->IncreaseFullHistoryTsLow(impl_->cf_index, ts_buf);
    if (!s_index.ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::AdvanceFullHistoryTsLow(cf_index) failed: " +
              s_index.ToString());
    }
    index_ts_low_ = ts_low;
  }

  if (ts_low > meta_ts_low_) {
    const rocksdb::Status s_meta =
        impl_->db->IncreaseFullHistoryTsLow(impl_->cf_meta, ts_buf);
    if (!s_meta.ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::AdvanceFullHistoryTsLow(cf_meta) failed: " +
              s_meta.ToString());
    }
    meta_ts_low_ = ts_low;
  }

  last_ts_low_.store(ts_low, std::memory_order_release);
  return Status::Ok();
}

Status RocksEngine::CompactData(std::atomic<bool>* canceled) {
  std::lock_guard<std::mutex> lock(compact_mu_);

  auto check_canceled = [&]() -> bool {
    return canceled != nullptr && canceled->load(std::memory_order_acquire);
  };
  if (check_canceled()) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "RocksDB CompactData canceled");
  }

  rocksdb::CompactRangeOptions compact_opts;
  compact_opts.exclusive_manual_compaction = true;
  compact_opts.bottommost_level_compaction =
      rocksdb::BottommostLevelCompaction::kForceOptimized;
  compact_opts.max_subcompactions = 4;
  compact_opts.canceled = canceled;

  auto compact_cf = [&](rocksdb::ColumnFamilyHandle* cf,
                        const char* cf_name) -> Status {
    if (check_canceled()) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "RocksDB CompactData canceled");
    }

    const rocksdb::Status st =
        impl_->db->CompactRange(compact_opts, cf, nullptr, nullptr);
    if (!st.ok()) {
      if (check_canceled() && st.IsIncomplete()) {
        return Status::Error(SqlState::QUERY_CANCELED,
                             "RocksDB CompactData canceled");
      }
      return Status::Error(SqlState::INTERNAL_ERROR,
                           std::string("RocksDB CompactData(") + cf_name +
                               ") failed: " + st.ToString());
    }
    return Status::Ok();
  };

  if (Status st = compact_cf(impl_->cf_data, kCfDataName); !st.ok()) {
    return st;
  }
  if (Status st = compact_cf(impl_->cf_index, kCfIndexName); !st.ok()) {
    return st;
  }
  if (Status st = compact_cf(impl_->cf_meta, kCfMetaName); !st.ok()) {
    return st;
  }

  return Status::Ok();
}

// =============================================================================
// Plain CF (`cf_sys`) Reads/Writes & Atomic WriteBatch Persistence
// =============================================================================

Result<std::optional<std::string>> RocksEngine::GetSys(
    std::string_view key) const {
  std::string value;
  const rocksdb::Status status = impl_->db->Get(
      rocksdb::ReadOptions(), impl_->cf_sys,
      rocksdb::Slice(key.data(), key.size()), &value);

  if (status.IsNotFound()) {
    return std::optional<std::string>{std::nullopt};
  }

  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB GetSys failed: " + status.ToString());
  }

  return std::optional<std::string>{std::move(value)};
}

Status RocksEngine::PutSys(std::string_view key, std::string_view value,
                           bool sync_wal) {
  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status = impl_->db->Put(
      write_opts, impl_->cf_sys, rocksdb::Slice(key.data(), key.size()),
      rocksdb::Slice(value.data(), value.size()));
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB PutSys failed: " + status.ToString());
  }

  return Status::Ok();
}

Status RocksEngine::DeleteSys(std::string_view key, bool sync_wal) {
  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status = impl_->db->Delete(
      write_opts, impl_->cf_sys, rocksdb::Slice(key.data(), key.size()));
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB DeleteSys failed: " + status.ToString());
  }

  return Status::Ok();
}

std::unique_ptr<StorageIterator> RocksEngine::NewSysPrefixIterator(
    std::string_view prefix) const {
  const std::string upper = KeyCodec::PrefixUpperBound(prefix);
  return std::make_unique<RocksPlainStorageIterator>(
      impl_->db.get(), impl_->cf_sys, prefix, upper);
}

Status RocksEngine::WriteBatch(StorageWriteBatch* batch, bool sync_wal) {
  if (batch == nullptr || batch->impl_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngine::WriteBatch called with null batch");
  }

  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status = impl_->db->Write(write_opts,
                                                  &batch->impl_->batch);
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB WriteBatch failed: " + status.ToString());
  }

  return Status::Ok();
}

// =============================================================================
// Native RocksDB UDT Point, Batch & Range Reads
// =============================================================================

Result<bool> RocksEngine::GetAtTimestamp(std::string_view logical_key,
                                         uint64_t read_ts,
                                         std::string* value_out,
                                         uint64_t* commit_ts_out) const {
  std::string ts_buf;
  rocksdb::EncodeU64Ts(read_ts, &ts_buf);
  const rocksdb::Slice ts_slice(ts_buf);

  rocksdb::ReadOptions read_opts;
  read_opts.timestamp = &ts_slice;

  rocksdb::PinnableSlice pinnable_val;
  std::string out_ts_buf;
  const rocksdb::Status st = impl_->db->Get(
      read_opts, impl_->DataCfForKey(logical_key),
      rocksdb::Slice(logical_key.data(), logical_key.size()), &pinnable_val,
      commit_ts_out != nullptr ? &out_ts_buf : nullptr);

  if (st.IsNotFound()) {
    return false;
  }
  if (!st.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB GetAtTimestamp failed: " + st.ToString());
  }

  if (value_out != nullptr) {
    value_out->assign(pinnable_val.data(), pinnable_val.size());
  }

  if (commit_ts_out != nullptr) {
    uint64_t decoded_ts = 0;
    if (!rocksdb::DecodeU64Ts(rocksdb::Slice(out_ts_buf), &decoded_ts).ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksDB GetAtTimestamp failed to decode commit timestamp");
    }
    *commit_ts_out = decoded_ts;
  }

  return true;
}

Status RocksEngine::MultiGetAtTimestamp(
    std::span<const std::string_view> sorted_keys, uint64_t read_ts,
    std::vector<std::optional<std::string>>* values_out,
    std::vector<uint64_t>* commit_ts_out, std::vector<bool>* found_out) const {
  const size_t n = sorted_keys.size();
  if (values_out != nullptr) {
    values_out->assign(n, std::nullopt);
  }
  if (commit_ts_out != nullptr) {
    commit_ts_out->assign(n, 0u);
  }
  if (found_out != nullptr) {
    found_out->assign(n, false);
  }
  if (n == 0) {
    return Status::Ok();
  }

  std::string ts_buf;
  rocksdb::EncodeU64Ts(read_ts, &ts_buf);
  const rocksdb::Slice ts_slice(ts_buf);

  rocksdb::ReadOptions read_opts;
  read_opts.timestamp = &ts_slice;

  // Partition `sorted_keys` into contiguous same-CF runs. Because `0x01`
  // (`cf_data`) sorts before `0x02` (`cf_index`) and `0x03` (`cf_meta`),
  // homogeneous lookups issue 1 native batched `DB::MultiGet` call and mixed
  // batches issue at most 3, all preserving `sorted_input = true`.
  std::vector<rocksdb::Slice> key_slices;
  std::vector<rocksdb::PinnableSlice> pinnable_vals;
  std::vector<std::string> ts_outs;
  std::vector<rocksdb::Status> statuses;

  size_t run_start = 0;
  while (run_start < n) {
    rocksdb::ColumnFamilyHandle* cf =
        impl_->DataCfForKey(sorted_keys[run_start]);
    size_t run_end = run_start + 1;
    while (run_end < n && impl_->DataCfForKey(sorted_keys[run_end]) == cf) {
      ++run_end;
    }

    const size_t run_len = run_end - run_start;
    key_slices.clear();
    key_slices.reserve(run_len);
    for (size_t i = run_start; i < run_end; ++i) {
      key_slices.emplace_back(sorted_keys[i].data(), sorted_keys[i].size());
    }

    pinnable_vals.clear();
    pinnable_vals.resize(run_len);
    statuses.assign(run_len, rocksdb::Status::OK());
    std::string* ts_ptr = nullptr;
    if (commit_ts_out != nullptr) {
      ts_outs.clear();
      ts_outs.resize(run_len);
      ts_ptr = ts_outs.data();
    }

    impl_->db->MultiGet(read_opts, cf, run_len, key_slices.data(),
                        pinnable_vals.data(), ts_ptr, statuses.data(),
                        /*sorted_input=*/true);

    for (size_t j = 0; j < run_len; ++j) {
      const rocksdb::Status& st = statuses[j];
      if (st.IsNotFound()) {
        continue;
      }
      if (!st.ok()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RocksDB MultiGetAtTimestamp failed: " + st.ToString());
      }

      const size_t out_idx = run_start + j;
      if (found_out != nullptr) {
        (*found_out)[out_idx] = true;
      }
      if (values_out != nullptr) {
        (*values_out)[out_idx].emplace(pinnable_vals[j].data(),
                                       pinnable_vals[j].size());
      }
      if (commit_ts_out != nullptr) {
        uint64_t decoded_ts = 0;
        if (!rocksdb::DecodeU64Ts(rocksdb::Slice(ts_outs[j]), &decoded_ts)
                 .ok()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "RocksDB MultiGetAtTimestamp failed to decode commit timestamp");
        }
        (*commit_ts_out)[out_idx] = decoded_ts;
      }
    }

    run_start = run_end;
  }

  return Status::Ok();
}

Result<bool> RocksEngine::HasPutInTimestampRange(std::string_view logical_key,
                                                 uint64_t start_ts,
                                                 uint64_t end_ts) const {
  if (start_ts > end_ts) {
    return false;
  }

  // Never pass `iter_start_ts < full_history_ts_low`, which RocksDB rejects
  // with `InvalidArgument`. Callers holding an active snapshot (`read_ts >=
  // full_history_ts_low`) already satisfy `start_ts > read_ts >= ts_low`, and
  // clamping protects direct callers after manual GC.
  const uint64_t eff_start_ts = std::max(start_ts, FullHistoryTsLow());
  if (eff_start_ts > end_ts) {
    return false;
  }

  std::string start_ts_buf;
  std::string end_ts_buf;
  rocksdb::EncodeU64Ts(eff_start_ts, &start_ts_buf);
  rocksdb::EncodeU64Ts(end_ts, &end_ts_buf);

  const rocksdb::Slice start_ts_slice(start_ts_buf);
  const rocksdb::Slice end_ts_slice(end_ts_buf);

  rocksdb::ReadOptions read_opts;
  read_opts.iter_start_ts = &start_ts_slice;
  read_opts.timestamp = &end_ts_slice;

  std::unique_ptr<rocksdb::Iterator> iter(
      impl_->db->NewIterator(read_opts, impl_->DataCfForKey(logical_key)));
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::HasPutInTimestampRange failed to allocate iterator");
  }

  iter->Seek(rocksdb::Slice(logical_key.data(), logical_key.size()));
  if (!iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::HasPutInTimestampRange seek failed: " +
            iter->status().ToString());
  }

  if (!iter->Valid()) {
    return false;
  }

  // When `ReadOptions::iter_start_ts` is set (UDT timestamp range scan),
  // RocksDB's `DBIter` exposes full `InternalKey` bytes via `iter->key()`:
  //   `[logical_key][8-byte UDT timestamp][8-byte (seqno << 8 | value_type)]`.
  // Strip the 8-byte internal-key trailer + 8-byte UDT timestamp (16 bytes
  // total) to recover the exact `logical_key` without false-positive prefix
  // matches. Also accept stripped `logical_key` directly for forward compat.
  constexpr size_t kInternalKeyTrailerBytes = 8u;
  constexpr size_t kInternalUdtSuffixBytes =
      kUdtTimestampBytes + kInternalKeyTrailerBytes;
  const rocksdb::Slice found_slice = iter->key();
  const std::string_view found_key(found_slice.data(), found_slice.size());
  if (found_key == logical_key) {
    return true;
  }
  if (found_key.size() == logical_key.size() + kInternalUdtSuffixBytes &&
      found_key.substr(0, logical_key.size()) == logical_key) {
    return true;
  }
  return false;
}

std::unique_ptr<StorageIterator> RocksEngine::NewStorageIterator(
    std::string_view cf_key_hint, uint64_t read_ts, std::string_view start_key,
    std::string_view end_key, ScanReadOptions scan_opts) const {
  return std::make_unique<RocksStorageIterator>(
      impl_->db.get(), impl_->DataCfForKey(cf_key_hint), read_ts, start_key,
      end_key, scan_opts);
}

// =============================================================================
// SST Split-Key Discovery (Parallel Range Morsels)
// =============================================================================

std::vector<std::string> RocksEngine::CollectTableSplitKeys(
    uint32_t table_id, size_t max_splits) const {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_data == nullptr ||
      max_splits <= 1) {
    return {};
  }

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(table_id);
  rocksdb::ColumnFamilyMetaData meta;
  impl_->db->GetColumnFamilyMetaData(impl_->cf_data, &meta);

  std::vector<std::string> endpoints;
  for (const rocksdb::LevelMetaData& level : meta.levels) {
    for (const rocksdb::SstFileMetaData& sst : level.files) {
      auto consider = [&](const std::string& raw_key) {
        std::string_view lk;
        if (!StripUdtTimestamp(raw_key, &lk)) {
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
  if (impl_ == nullptr || impl_->db == nullptr || max_splits <= 1) {
    return {};
  }

  rocksdb::ColumnFamilyHandle* target_cf =
      impl_->DataCfForKey(!start_key.empty() ? start_key : end_key);
  if (target_cf == nullptr) {
    return {};
  }
  if (!end_key.empty() && start_key >= end_key) {
    return {};
  }

  rocksdb::ColumnFamilyMetaData meta;
  impl_->db->GetColumnFamilyMetaData(target_cf, &meta);

  // Collect every SST boundary logical key strictly inside `(start_key,
  // end_key)` BEFORE downsampling so narrow sub-ranges never lose interior
  // splits to unrelated keyspaces.
  std::vector<std::string> interior;
  for (const rocksdb::LevelMetaData& level : meta.levels) {
    for (const rocksdb::SstFileMetaData& sst : level.files) {
      auto consider = [&](const std::string& raw_key) {
        std::string_view lk;
        if (!StripUdtTimestamp(raw_key, &lk)) {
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
