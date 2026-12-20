// =============================================================================
// storage/rocks_engine_io.cpp — WriteBatch, Plain CF & UDT Point/Range I/O
// =============================================================================
//
// Implements:
//   - `StorageWriteBatch` UDT and `cf_sys` mutation / savepoint APIs.
//   - `RocksStorageIterator` and `RocksPlainStorageIterator` adapters.
//   - `cf_sys` point/range I/O, atomic `WriteBatch`/`SyncWAL`, and native
//     RocksDB UDT `GetAtTimestamp`, `MultiGetAtTimestamp`, timestamp-range
//     conflict probes, raw delta scans, and range iterators.
// =============================================================================

#include "storage/rocks_engine.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rocksdb/db.h>
#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/utilities/types_util.h>
#include <rocksdb/write_batch.h>

#include "common/base/binary_codec.hpp"
#include "common/obs/logging.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine_internal.hpp"

namespace rocksql {

// =============================================================================
// StorageWriteBatch Methods
// =============================================================================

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
  if (KeyCodec::IsBlobKey(logical_key)) {
    // `cf_blob` is non-UDT (immutable monotonic `blob_id`s); store directly in
    // the same atomic `WriteBatch` as `cf_data`.
    impl_->batch.Put(impl_->engine->impl_->cf_blob,
                     rocksdb::Slice(logical_key.data(), logical_key.size()),
                     rocksdb::Slice(value.data(), value.size()));
    return;
  }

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
  if (KeyCodec::IsBlobKey(logical_key)) {
    // Defer physical `cf_blob` deletion until `safe_gc_ts >= ts` via an atomic
    // `cf_sys` marker in the exact same `WriteBatch` so concurrent MVCC
    // snapshots with `read_ts < ts` continue reading the immutable blob safely.
    const std::string gc_key = RocksEngine::EncodeBlobGcKey(ts, logical_key);
    impl_->batch.Put(impl_->engine->impl_->cf_sys,
                     rocksdb::Slice(gc_key.data(), gc_key.size()),
                     rocksdb::Slice());
    return;
  }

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
  if (KeyCodec::IsBlobKey(start_key)) {
    // Callers (`DeferredDropQueue::Reclaim`) only issue `cf_blob` range deletes
    // after `drop_ts <= oldest_active_read_ts`, when no older snapshot remains.
    impl_->batch.DeleteRange(
        impl_->engine->impl_->cf_blob,
        rocksdb::Slice(start_key.data(), start_key.size()),
        rocksdb::Slice(end_key.data(), end_key.size()));
    return;
  }

  std::string ts_buf;
  rocksdb::EncodeU64Ts(ts, &ts_buf);
  rocksdb::ColumnFamilyHandle* cf =
      impl_->engine->impl_->DataCfForKey(start_key);
  impl_->batch.DeleteRange(
      cf, rocksdb::Slice(start_key.data(), start_key.size()),
      rocksdb::Slice(end_key.data(), end_key.size()), rocksdb::Slice(ts_buf));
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

void StorageWriteBatch::PutKv(std::string_view encoded_key,
                              std::string_view encoded_value) {
  assert(impl_ != nullptr && impl_->engine != nullptr &&
         impl_->engine->impl_ != nullptr &&
         impl_->engine->impl_->cf_kv != nullptr);
  impl_->batch.Put(
      impl_->engine->impl_->cf_kv,
      rocksdb::Slice(encoded_key.data(), encoded_key.size()),
      rocksdb::Slice(encoded_value.data(), encoded_value.size()));
}

void StorageWriteBatch::DeleteKv(std::string_view encoded_key) {
  assert(impl_ != nullptr && impl_->engine != nullptr &&
         impl_->engine->impl_ != nullptr &&
         impl_->engine->impl_->cf_kv != nullptr);
  impl_->batch.Delete(
      impl_->engine->impl_->cf_kv,
      rocksdb::Slice(encoded_key.data(), encoded_key.size()));
}

void StorageWriteBatch::DeleteBlobImmediate(std::string_view blob_key) {
  assert(impl_ != nullptr && impl_->engine != nullptr &&
         impl_->engine->impl_ != nullptr);
  assert(KeyCodec::IsBlobKey(blob_key));
  impl_->batch.Delete(impl_->engine->impl_->cf_blob,
                      rocksdb::Slice(blob_key.data(), blob_key.size()));
}

Status StorageWriteBatch::AppendFrom(const StorageWriteBatch& other) {
  if (this == &other) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StorageWriteBatch::AppendFrom cannot append a batch into itself");
  }
  if (impl_ == nullptr || other.impl_ == nullptr || impl_->engine == nullptr ||
      impl_->engine != other.impl_->engine || impl_->engine->impl_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StorageWriteBatch::AppendFrom requires batches on the same engine");
  }
  if (other.impl_->batch.Count() == 0) {
    return Status::Ok();
  }

  class ReplayHandler final : public rocksdb::WriteBatch::Handler {
   public:
    ReplayHandler(const RocksEngine::Impl* engine_impl,
                  rocksdb::WriteBatch* dest)
        : engine_impl_(engine_impl), dest_(dest) {}

    rocksdb::Status PutCF(uint32_t cf_id, const rocksdb::Slice& key,
                          const rocksdb::Slice& value) override {
      rocksdb::ColumnFamilyHandle* cf = engine_impl_->CfHandleById(cf_id);
      if (cf == nullptr) {
        return rocksdb::Status::InvalidArgument("unknown column family id");
      }
      if (IsUdtCf(cf)) {
        if (key.size() < sizeof(uint64_t)) {
          return rocksdb::Status::InvalidArgument(
              "UDT PutCF key shorter than 8-byte timestamp");
        }
        const size_t logical_len = key.size() - sizeof(uint64_t);
        const rocksdb::Slice logical_key(key.data(), logical_len);
        const rocksdb::Slice ts(key.data() + logical_len, sizeof(uint64_t));
        return dest_->Put(cf, logical_key, ts, value);
      }
      return dest_->Put(cf, key, value);
    }

    rocksdb::Status DeleteCF(uint32_t cf_id,
                             const rocksdb::Slice& key) override {
      rocksdb::ColumnFamilyHandle* cf = engine_impl_->CfHandleById(cf_id);
      if (cf == nullptr) {
        return rocksdb::Status::InvalidArgument("unknown column family id");
      }
      if (IsUdtCf(cf)) {
        if (key.size() < sizeof(uint64_t)) {
          return rocksdb::Status::InvalidArgument(
              "UDT DeleteCF key shorter than 8-byte timestamp");
        }
        const size_t logical_len = key.size() - sizeof(uint64_t);
        const rocksdb::Slice logical_key(key.data(), logical_len);
        const rocksdb::Slice ts(key.data() + logical_len, sizeof(uint64_t));
        return dest_->Delete(cf, logical_key, ts);
      }
      return dest_->Delete(cf, key);
    }

    rocksdb::Status DeleteRangeCF(uint32_t cf_id,
                                  const rocksdb::Slice& begin_key,
                                  const rocksdb::Slice& end_key) override {
      rocksdb::ColumnFamilyHandle* cf = engine_impl_->CfHandleById(cf_id);
      if (cf == nullptr) {
        return rocksdb::Status::InvalidArgument("unknown column family id");
      }
      if (IsUdtCf(cf)) {
        if (begin_key.size() < sizeof(uint64_t) ||
            end_key.size() < sizeof(uint64_t)) {
          return rocksdb::Status::InvalidArgument(
              "UDT DeleteRangeCF key shorter than 8-byte timestamp");
        }
        const size_t begin_len = begin_key.size() - sizeof(uint64_t);
        const size_t end_len = end_key.size() - sizeof(uint64_t);
        const rocksdb::Slice begin_logical(begin_key.data(), begin_len);
        const rocksdb::Slice end_logical(end_key.data(), end_len);
        const rocksdb::Slice ts(begin_key.data() + begin_len, sizeof(uint64_t));
        return dest_->DeleteRange(cf, begin_logical, end_logical, ts);
      }
      return dest_->DeleteRange(cf, begin_key, end_key);
    }

   private:
    [[nodiscard]] bool IsUdtCf(
        const rocksdb::ColumnFamilyHandle* cf) const noexcept {
      return cf == engine_impl_->cf_data || cf == engine_impl_->cf_index ||
             cf == engine_impl_->cf_meta;
    }

    const RocksEngine::Impl* engine_impl_;
    rocksdb::WriteBatch* dest_;
  };

  ReplayHandler handler(impl_->engine->impl_.get(), &impl_->batch);
  const rocksdb::Status st = other.impl_->batch.Iterate(&handler);
  if (!st.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StorageWriteBatch::AppendFrom failed: " + st.ToString());
  }
  return Status::Ok();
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

constexpr size_t kUdtTimestampBytes = storage_detail::kUdtTimestampBytes;

// Enables RocksDB prefix-bloom seeks (`prefix_same_as_start = true`,
// `total_order_seek = false`) strictly when iterating FORWARD inside a single
// table or index prefix; backward scans (`SeekToLast()` / `Prev()`), short
// keys, unbounded ranges, and cross-prefix spans always use total-order seek.
bool ShouldUsePrefixSeek(size_t prefix_len, ScanDirection direction,
                         std::string_view lower_bound,
                         std::string_view upper_bound) noexcept {
  if (prefix_len == 0u || direction != ScanDirection::FORWARD) {
    return false;
  }
  if (lower_bound.size() < prefix_len || upper_bound.empty()) {
    return false;
  }

  const std::string_view lower_prefix = lower_bound.substr(0, prefix_len);
  if (upper_bound.starts_with(lower_prefix)) {
    return true;
  }
  return upper_bound == KeyCodec::PrefixUpperBound(lower_prefix);
}

// RocksDB-backed concrete implementation of `StorageIterator` for UDT column
// families (`cf_data`, `cf_index`, and `cf_meta`).
//
// Member Lifetime Invariant:
//   `ts_buf_`, `lower_bound_buf_`, `upper_bound_buf_`, and their corresponding
//   `rocksdb::Slice` descriptors are declared STRICTLY BEFORE `iter_` so C++
//   reverse-order destruction destroys `iter_` before any buffer referenced by
//   `ReadOptions` is freed.
class RocksStorageIterator final : public StorageIterator {
 public:
  RocksStorageIterator(rocksdb::DB* db, rocksdb::ColumnFamilyHandle* cf,
                       size_t prefix_len, uint64_t read_ts,
                       std::string_view start_key, std::string_view end_key,
                       ScanReadOptions scan_opts, ScanDirection direction)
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

    if (ShouldUsePrefixSeek(prefix_len, direction, start_key, end_key)) {
      read_opts.prefix_same_as_start = true;
      read_opts.total_order_seek = false;
    } else {
      read_opts.prefix_same_as_start = false;
      read_opts.total_order_seek = true;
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
      // Rate-limit corruption diagnostics so a damaged SST block cannot flood
      // the emergency log sink during a large range scan.
      RSQL_LOG_EVERY_N_MS(STORAGE, ERROR, 5000, "rocksdb_udt_decode_failed",
                          KV("raw_len", raw_ts.size()));
      return 0;
    }
    return ts;
  }

  Status status() const override {
    if (iter_ == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RocksStorageIterator failed to allocate underlying "
                           "RocksDB iterator");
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
// column families (`cf_sys`, `cf_blob`, and `cf_kv`).
class RocksPlainStorageIterator final : public StorageIterator {
 public:
  RocksPlainStorageIterator(rocksdb::DB* db, rocksdb::ColumnFamilyHandle* cf,
                            std::string_view lower_bound,
                            std::string_view upper_bound,
                            bool total_order_seek = false,
                            ScanReadOptions scan_opts = kOltpScanReadOptions,
                            bool prefix_same_as_start = false)
      : lower_bound_buf_(lower_bound), upper_bound_buf_(upper_bound) {
    rocksdb::ReadOptions read_opts;
    read_opts.fill_cache = scan_opts.fill_cache;
    read_opts.readahead_size = scan_opts.readahead_size;
    read_opts.total_order_seek = total_order_seek;
    read_opts.prefix_same_as_start = prefix_same_as_start;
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
// Plain CF (`cf_sys`) Reads/Writes & Atomic WriteBatch Persistence
// =============================================================================

Result<std::optional<std::string>> RocksEngine::GetSys(
    std::string_view key) const {
  std::string value;
  const rocksdb::Status status =
      impl_->db->Get(rocksdb::ReadOptions(), impl_->cf_sys,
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

// =============================================================================
// Dedicated Non-UDT Low-Latency KV (`cf_kv`) Point & Range I/O
// =============================================================================

Result<std::optional<std::string>> RocksEngine::GetKv(
    std::string_view encoded_key) const {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_kv == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngine::GetKv called on uninitialized engine");
  }

  std::string value;
  const rocksdb::Status status =
      impl_->db->Get(rocksdb::ReadOptions(), impl_->cf_kv,
                     rocksdb::Slice(encoded_key.data(), encoded_key.size()),
                     &value);

  if (status.IsNotFound()) {
    return std::optional<std::string>{std::nullopt};
  }
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB GetKv failed: " + status.ToString());
  }

  return std::optional<std::string>{std::move(value)};
}

Result<std::vector<std::optional<std::string>>> RocksEngine::MultiGetKv(
    std::span<const std::string_view> sorted_encoded_keys) const {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_kv == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::MultiGetKv called on uninitialized engine");
  }

  const size_t n = sorted_encoded_keys.size();
  std::vector<std::optional<std::string>> out(n);
  if (n == 0u) {
    return out;
  }

  std::vector<rocksdb::Slice> slices;
  slices.reserve(n);
  for (std::string_view k : sorted_encoded_keys) {
    slices.emplace_back(k.data(), k.size());
  }

  std::vector<rocksdb::PinnableSlice> values(n);
  std::vector<rocksdb::Status> statuses(n);
  impl_->db->MultiGet(rocksdb::ReadOptions(), impl_->cf_kv, n, slices.data(),
                      values.data(), statuses.data(), /*sorted_input=*/true);

  for (size_t i = 0; i < n; ++i) {
    if (statuses[i].ok()) {
      out[i].emplace(values[i].data(), values[i].size());
    } else if (!statuses[i].IsNotFound()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "RocksDB MultiGetKv failed: " +
                               statuses[i].ToString());
    }
  }

  return out;
}

Status RocksEngine::PutKv(std::string_view encoded_key,
                          std::string_view encoded_value, bool sync_wal) {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_kv == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngine::PutKv called on uninitialized engine");
  }

  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status = impl_->db->Put(
      write_opts, impl_->cf_kv,
      rocksdb::Slice(encoded_key.data(), encoded_key.size()),
      rocksdb::Slice(encoded_value.data(), encoded_value.size()));
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB PutKv failed: " + status.ToString());
  }

  return Status::Ok();
}

Status RocksEngine::DeleteKv(std::string_view encoded_key, bool sync_wal) {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_kv == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::DeleteKv called on uninitialized engine");
  }

  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status = impl_->db->Delete(
      write_opts, impl_->cf_kv,
      rocksdb::Slice(encoded_key.data(), encoded_key.size()));
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB DeleteKv failed: " + status.ToString());
  }

  return Status::Ok();
}

Status RocksEngine::DeleteRangeKv(std::string_view start_key,
                                  std::string_view end_key, bool sync_wal) {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_kv == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::DeleteRangeKv called on uninitialized engine");
  }

  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status = impl_->db->DeleteRange(
      write_opts, impl_->cf_kv,
      rocksdb::Slice(start_key.data(), start_key.size()),
      rocksdb::Slice(end_key.data(), end_key.size()));
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB DeleteRangeKv failed: " + status.ToString());
  }

  return Status::Ok();
}

std::unique_ptr<StorageIterator> RocksEngine::NewKvRangeIterator(
    std::string_view lower_bound, std::string_view upper_bound) const {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_kv == nullptr) {
    return nullptr;
  }
  return std::make_unique<RocksPlainStorageIterator>(
      impl_->db.get(), impl_->cf_kv, lower_bound, upper_bound,
      /*total_order_seek=*/false, kOltpScanReadOptions,
      /*prefix_same_as_start=*/true);
}

Status RocksEngine::WriteBatch(StorageWriteBatch* batch, bool sync_wal) {
  if (batch == nullptr || batch->impl_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngine::WriteBatch called with null batch");
  }

  rocksdb::WriteOptions write_opts;
  write_opts.sync = sync_wal;
  write_opts.disableWAL = false;

  const rocksdb::Status status =
      impl_->db->Write(write_opts, &batch->impl_->batch);
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB WriteBatch failed: " + status.ToString());
  }

  return Status::Ok();
}

Status RocksEngine::SyncWAL() {
  if (impl_ == nullptr || impl_->db == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngine::SyncWAL called on uninitialized engine");
  }

  const rocksdb::Status status = impl_->db->SyncWAL();
  if (!status.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB SyncWAL failed: " + status.ToString());
  }

  return Status::Ok();
}

// =============================================================================
// Native RocksDB UDT Point, Batch & Range Reads
// =============================================================================

Result<bool> RocksEngine::GetAtTimestamp(std::string_view logical_key,
                                         uint64_t read_ts,
                                         std::string* value_out,
                                         uint64_t* commit_ts_out,
                                         ScanReadOptions read_opts) const {
  std::string ts_buf;
  rocksdb::EncodeU64Ts(read_ts, &ts_buf);
  const rocksdb::Slice ts_slice(ts_buf);

  rocksdb::ReadOptions rocks_opts;
  rocks_opts.timestamp = &ts_slice;
  rocks_opts.fill_cache = read_opts.fill_cache;
  total_get_at_ts_calls_.fetch_add(1u, std::memory_order_relaxed);
  if (!read_opts.fill_cache) {
    cache_bypass_get_calls_.fetch_add(1u, std::memory_order_relaxed);
  }

  rocksdb::PinnableSlice pinnable_val;
  std::string out_ts_buf;
  const rocksdb::Status st = impl_->db->Get(
      rocks_opts, impl_->DataCfForKey(logical_key),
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
    std::vector<uint64_t>* commit_ts_out, std::vector<bool>* found_out,
    ScanReadOptions read_opts) const {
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

  rocksdb::ReadOptions rocks_opts;
  rocks_opts.timestamp = &ts_slice;
  rocks_opts.fill_cache = read_opts.fill_cache;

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

    if (!read_opts.fill_cache) {
      cache_bypass_multiget_calls_.fetch_add(1u, std::memory_order_relaxed);
    }
    impl_->db->MultiGet(rocks_opts, cf, run_len, key_slices.data(),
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

  rocksdb::ColumnFamilyHandle* cf = impl_->DataCfForKey(logical_key);
  const size_t prefix_len = impl_->PrefixLenForCf(cf);

  rocksdb::ReadOptions read_opts;
  read_opts.iter_start_ts = &start_ts_slice;
  read_opts.timestamp = &end_ts_slice;
  if (prefix_len > 0u && logical_key.size() >= prefix_len) {
    read_opts.prefix_same_as_start = true;
    read_opts.total_order_seek = false;
  } else {
    read_opts.prefix_same_as_start = false;
    read_opts.total_order_seek = true;
  }

  std::unique_ptr<rocksdb::Iterator> iter(
      impl_->db->NewIterator(read_opts, cf));
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::HasPutInTimestampRange failed to allocate iterator");
  }

  iter->Seek(rocksdb::Slice(logical_key.data(), logical_key.size()));
  if (!iter->status().ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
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

Status RocksEngine::BatchHasPutInTimestampRange(
    std::span<const std::string_view> sorted_keys,
    std::span<const uint64_t> start_ts_per_key, uint64_t end_ts,
    std::vector<bool>* has_put_out) const {
  if (has_put_out == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::BatchHasPutInTimestampRange called with null output");
  }
  if (sorted_keys.size() != start_ts_per_key.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::BatchHasPutInTimestampRange key/timestamp size mismatch");
  }

  const size_t n = sorted_keys.size();
  has_put_out->assign(n, false);
  if (n == 0) {
    return Status::Ok();
  }

  constexpr size_t kInternalKeyTrailerBytes = 8u;
  constexpr size_t kInternalUdtSuffixBytes =
      kUdtTimestampBytes + kInternalKeyTrailerBytes;

  const uint64_t ts_low = FullHistoryTsLow();

  // Partition `sorted_keys` into contiguous same-CF runs (`cf_data` ->
  // `cf_index` -> `cf_meta`) so we allocate at most ONE `rocksdb::Iterator`
  // per touched UDT column family.
  size_t run_start = 0;
  while (run_start < n) {
    rocksdb::ColumnFamilyHandle* cf =
        impl_->DataCfForKey(sorted_keys[run_start]);
    size_t run_end = run_start + 1;
    while (run_end < n && impl_->DataCfForKey(sorted_keys[run_end]) == cf) {
      ++run_end;
    }

    const size_t prefix_len = impl_->PrefixLenForCf(cf);
    bool has_eligible = false;
    uint64_t min_start_ts = std::numeric_limits<uint64_t>::max();
    bool all_have_prefix = (prefix_len > 0u);

    for (size_t i = run_start; i < run_end; ++i) {
      if (start_ts_per_key[i] > end_ts) {
        continue;
      }
      has_eligible = true;
      min_start_ts = std::min(min_start_ts, start_ts_per_key[i]);
      if (sorted_keys[i].size() < prefix_len) {
        all_have_prefix = false;
      }
    }

    if (!has_eligible) {
      run_start = run_end;
      continue;
    }

    // Clamp `iter_start_ts` against `FullHistoryTsLow()` so RocksDB never
    // rejects the iterator with `InvalidArgument`.
    const uint64_t eff_start_ts = std::max(min_start_ts, ts_low);
    if (eff_start_ts > end_ts) {
      run_start = run_end;
      continue;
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
    if (all_have_prefix) {
      read_opts.prefix_same_as_start = true;
      read_opts.total_order_seek = false;
    } else {
      read_opts.prefix_same_as_start = false;
      read_opts.total_order_seek = true;
    }

    std::unique_ptr<rocksdb::Iterator> iter(
        impl_->db->NewIterator(read_opts, cf));
    if (!iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::BatchHasPutInTimestampRange failed to allocate "
          "iterator");
    }

    for (size_t i = run_start; i < run_end; ++i) {
      const uint64_t key_start_ts = start_ts_per_key[i];
      if (key_start_ts > end_ts || std::max(key_start_ts, ts_low) > end_ts) {
        continue;
      }

      const std::string_view logical_key = sorted_keys[i];
      iter->Seek(rocksdb::Slice(logical_key.data(), logical_key.size()));
      if (!iter->status().ok()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RocksEngine::BatchHasPutInTimestampRange seek failed: " +
                iter->status().ToString());
      }
      if (!iter->Valid()) {
        continue;
      }

      // RocksDB's `BytewiseComparatorWithU64Ts` sorts versions of the same
      // `logical_key` by DESCENDING timestamp, so `Seek(logical_key)` lands on
      // the highest-timestamp entry in `[eff_start_ts, end_ts]` for that key.
      // Thus checking `entry_ts >= key_start_ts` on the first match is exact.
      const rocksdb::Slice found_slice = iter->key();
      const std::string_view found_key(found_slice.data(), found_slice.size());
      uint64_t entry_ts = 0;
      bool matched = false;

      if (found_key.size() == logical_key.size() + kInternalUdtSuffixBytes &&
          found_key.substr(0, logical_key.size()) == logical_key) {
        const rocksdb::Slice raw_ts(found_key.data() + logical_key.size(),
                                    kUdtTimestampBytes);
        if (!rocksdb::DecodeU64Ts(raw_ts, &entry_ts).ok()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "RocksEngine::BatchHasPutInTimestampRange failed to decode "
              "internal key timestamp");
        }
        matched = true;
      } else if (found_key == logical_key) {
        if (!rocksdb::DecodeU64Ts(iter->timestamp(), &entry_ts).ok()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "RocksEngine::BatchHasPutInTimestampRange failed to decode "
              "iterator timestamp");
        }
        matched = true;
      }

      if (matched && entry_ts >= key_start_ts) {
        (*has_put_out)[i] = true;
      }
    }

    run_start = run_end;
  }

  return Status::Ok();
}

Status RocksEngine::ForEachRawDataDeltaInRange(
    std::string_view start_key, std::string_view end_key, uint64_t min_ts,
    uint64_t max_ts,
    const std::function<Status(std::string_view logical_key, uint64_t commit_ts,
                               bool is_delete, std::string_view value)>& cb)
    const {
  if (!cb) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::ForEachRawDataDeltaInRange called with null callback");
  }
  if (min_ts > max_ts) {
    return Status::Ok();
  }
  if (!end_key.empty() && start_key >= end_key) {
    return Status::Ok();
  }

  // Reject windows predating `full_history_ts_low` cleanly rather than
  // silently skipping GC-purged delta versions.
  const uint64_t ts_low = FullHistoryTsLow();
  if (min_ts < ts_low) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::ForEachRawDataDeltaInRange min_ts ({}) predates "
        "full_history_ts_low ({})",
        min_ts, ts_low);
  }

  std::string min_ts_buf;
  std::string max_ts_buf;
  rocksdb::EncodeU64Ts(min_ts, &min_ts_buf);
  rocksdb::EncodeU64Ts(max_ts, &max_ts_buf);
  const rocksdb::Slice min_ts_slice(min_ts_buf);
  const rocksdb::Slice max_ts_slice(max_ts_buf);

  std::string upper_bound_buf;
  rocksdb::Slice upper_bound_slice;

  rocksdb::ReadOptions read_opts;
  read_opts.timestamp = &max_ts_slice;
  read_opts.iter_start_ts = &min_ts_slice;
  read_opts.fill_cache = false;
  read_opts.total_order_seek = true;
  if (!end_key.empty()) {
    upper_bound_buf.assign(end_key.data(), end_key.size());
    upper_bound_slice = rocksdb::Slice(upper_bound_buf);
    read_opts.iterate_upper_bound = &upper_bound_slice;
  }

  std::unique_ptr<rocksdb::Iterator> iter(
      impl_->db->NewIterator(read_opts, impl_->cf_data));
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::ForEachRawDataDeltaInRange failed to allocate iterator");
  }

  const rocksdb::Comparator* cmp = impl_->cf_data->GetComparator();
  if (start_key.empty()) {
    iter->SeekToFirst();
  } else {
    iter->Seek(rocksdb::Slice(start_key.data(), start_key.size()));
  }

  std::string last_logical_key;
  bool has_last_key = false;

  for (; iter->Valid(); iter->Next()) {
    rocksdb::ParsedEntryInfo parsed;
    const rocksdb::Status parse_st =
        rocksdb::ParseEntry(iter->key(), cmp, &parsed);
    if (!parse_st.ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::ForEachRawDataDeltaInRange ParseEntry failed: " +
              parse_st.ToString());
    }

    const std::string_view logical_key(parsed.user_key.data(),
                                       parsed.user_key.size());
    if (!end_key.empty() && logical_key >= end_key) {
      break;
    }

    const bool is_put = (parsed.type == rocksdb::EntryType::kEntryPut);
    const bool is_delete =
        (parsed.type == rocksdb::EntryType::kEntryDeleteWithTimestamp);
    if (!is_put && !is_delete) {
      continue;
    }

    uint64_t commit_ts = 0;
    if (!rocksdb::DecodeU64Ts(parsed.timestamp, &commit_ts).ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::ForEachRawDataDeltaInRange failed to decode UDT "
          "timestamp");
    }
    if (commit_ts < min_ts || commit_ts > max_ts) {
      continue;
    }

    // `BytewiseComparatorWithU64Ts` returns versions of each `logical_key` in
    // strictly descending timestamp order; emit strictly the FIRST (newest)
    // entry per distinct `logical_key` and skip older shadowed versions.
    if (has_last_key && logical_key == last_logical_key) {
      continue;
    }
    last_logical_key.assign(logical_key.data(), logical_key.size());
    has_last_key = true;

    std::string_view val_view;
    if (!is_delete) {
      const rocksdb::Slice val_slice = iter->value();
      val_view = std::string_view(val_slice.data(), val_slice.size());
    }

    if (Status cb_st = cb(logical_key, commit_ts, is_delete, val_view);
        !cb_st.ok()) {
      return cb_st;
    }
  }

  if (!iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::ForEachRawDataDeltaInRange iteration failed: " +
            iter->status().ToString());
  }

  return Status::Ok();
}

std::unique_ptr<StorageIterator> RocksEngine::NewStorageIterator(
    std::string_view cf_key_hint, uint64_t read_ts, std::string_view start_key,
    std::string_view end_key, ScanReadOptions scan_opts,
    ScanDirection direction) const {
  if (!scan_opts.fill_cache) {
    cache_bypass_iterator_calls_.fetch_add(1u, std::memory_order_relaxed);
  }
  rocksdb::ColumnFamilyHandle* cf = impl_->DataCfForKey(cf_key_hint);
  if (cf == impl_->cf_blob) {
    // `cf_blob` is a non-UDT Integrated BlobDB column family with a 9-byte
    // prefix extractor; enable `total_order_seek` so both 5-byte table prefixes
    // and 9-byte column prefixes iterate cleanly.
    return std::make_unique<RocksPlainStorageIterator>(
        impl_->db.get(), cf, start_key, end_key, /*total_order_seek=*/true,
        scan_opts);
  }
  return std::make_unique<RocksStorageIterator>(
      impl_->db.get(), cf, impl_->PrefixLenForCf(cf), read_ts, start_key,
      end_key, scan_opts, direction);
}

// =============================================================================
// Out-of-Line TOAST Blob ID Lease Allocator & Snapshot Reads (`cf_blob`)
// =============================================================================

Result<uint64_t> RocksEngine::AllocateBlobId() {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_sys == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::AllocateBlobId called on uninitialized engine");
  }

  for (;;) {
    uint64_t cur = impl_->next_blob_id.load(std::memory_order_relaxed);
    uint64_t end = impl_->leased_blob_id_end.load(std::memory_order_acquire);
    while (cur < end) {
      if (impl_->next_blob_id.compare_exchange_weak(
              cur, cur + 1u, std::memory_order_relaxed,
              std::memory_order_relaxed)) {
        return cur;
      }
    }

    // Slow path (once per `kBlobIdLeaseStride` allocations): durably extend the
    // lease ceiling in `cf_sys`, publish it with release ordering, then retry
    // the outer CAS loop so concurrent fast/slow threads never collide on IDs.
    std::lock_guard<std::mutex> lock(impl_->blob_id_lease_mu);
    end = impl_->leased_blob_id_end.load(std::memory_order_relaxed);
    if (impl_->next_blob_id.load(std::memory_order_relaxed) < end) {
      continue;
    }

    const uint64_t new_end = end + Impl::kBlobIdLeaseStride;
    char lease_buf[sizeof(uint64_t)];
    binary_codec::EncodeU64Le(new_end, lease_buf);

    rocksdb::WriteOptions write_opts;
    write_opts.sync = impl_->sync_wal;
    write_opts.disableWAL = false;
    const rocksdb::Status st = impl_->db->Put(
        write_opts, impl_->cf_sys,
        rocksdb::Slice(Impl::kSysBlobIdLeaseKey.data(),
                       Impl::kSysBlobIdLeaseKey.size()),
        rocksdb::Slice(lease_buf, sizeof(lease_buf)));
    if (!st.ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::AllocateBlobId: failed to persist blob lease: " +
              st.ToString());
    }

    impl_->leased_blob_id_end.store(new_end, std::memory_order_release);
  }
}

Result<std::optional<std::string>> RocksEngine::GetBlobAtTimestamp(
    std::string_view blob_key, uint64_t /*read_ts*/,
    ScanReadOptions scan_opts) const {
  if (!KeyCodec::IsBlobKey(blob_key)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::GetBlobAtTimestamp: key does not have 0x04 blob prefix");
  }

  rocksdb::ReadOptions ropts;
  ropts.fill_cache = scan_opts.fill_cache;
  if (!scan_opts.fill_cache) {
    cache_bypass_get_calls_.fetch_add(1u, std::memory_order_relaxed);
  }

  std::string val;
  const rocksdb::Status st = impl_->db->Get(
      ropts, impl_->cf_blob, rocksdb::Slice(blob_key.data(), blob_key.size()),
      &val);
  if (st.IsNotFound()) {
    return std::optional<std::string>{std::nullopt};
  }
  if (!st.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksDB GetBlob failed: " + st.ToString());
  }
  return std::optional<std::string>{std::move(val)};
}

Result<std::vector<std::optional<std::string>>>
RocksEngine::MultiGetBlobsAtTimestamp(
    std::span<const std::string_view> blob_keys, uint64_t /*read_ts*/,
    ScanReadOptions scan_opts) const {
  const size_t n = blob_keys.size();
  std::vector<std::optional<std::string>> result(n);
  if (n == 0) {
    return result;
  }

  struct IndexedKey {
    std::string_view key;
    size_t orig_idx = 0;
  };
  std::vector<IndexedKey> sorted;
  sorted.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (!KeyCodec::IsBlobKey(blob_keys[i])) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::MultiGetBlobsAtTimestamp: key does not have 0x04 blob "
          "prefix");
    }
    sorted.push_back(IndexedKey{blob_keys[i], i});
  }

  std::sort(sorted.begin(), sorted.end(),
            [](const IndexedKey& a, const IndexedKey& b) {
              return a.key < b.key;
            });

  // Deduplicate sorted keys before invoking native `DB::MultiGet(...,
  // sorted_input=true)` on non-UDT `cf_blob` so repeated references to the
  // same blob issue a single storage read.
  std::vector<rocksdb::Slice> unique_slices;
  unique_slices.reserve(n);
  std::vector<size_t> unique_idx_for_sorted(n, 0u);
  for (size_t i = 0; i < n; ++i) {
    if (i == 0 || sorted[i].key != sorted[i - 1].key) {
      unique_slices.emplace_back(sorted[i].key.data(), sorted[i].key.size());
    }
    unique_idx_for_sorted[i] = unique_slices.size() - 1u;
  }

  const size_t unique_n = unique_slices.size();
  rocksdb::ReadOptions ropts;
  ropts.fill_cache = scan_opts.fill_cache;
  if (!scan_opts.fill_cache) {
    cache_bypass_multiget_calls_.fetch_add(1u, std::memory_order_relaxed);
  }

  std::vector<rocksdb::PinnableSlice> pinnable_vals(unique_n);
  std::vector<rocksdb::Status> statuses(unique_n);
  impl_->db->MultiGet(ropts, impl_->cf_blob, unique_n, unique_slices.data(),
                      pinnable_vals.data(), statuses.data(),
                      /*sorted_input=*/true);

  std::vector<std::optional<std::string>> unique_vals(unique_n);
  for (size_t u = 0; u < unique_n; ++u) {
    if (statuses[u].IsNotFound()) {
      continue;
    }
    if (!statuses[u].ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksDB MultiGetBlobs failed: " + statuses[u].ToString());
    }
    unique_vals[u].emplace(pinnable_vals[u].data(), pinnable_vals[u].size());
  }

  for (size_t i = 0; i < n; ++i) {
    const size_t u_idx = unique_idx_for_sorted[i];
    if (!unique_vals[u_idx].has_value()) {
      continue;
    }

    // Move when this is the last consumer of `unique_vals[u_idx]`; copy when
    // another duplicate slot still references the same deduplicated entry.
    const bool is_last_consumer =
        (i + 1u == n) || (unique_idx_for_sorted[i + 1u] != u_idx);
    if (is_last_consumer) {
      result[sorted[i].orig_idx] = std::move(unique_vals[u_idx]);
    } else {
      result[sorted[i].orig_idx] = unique_vals[u_idx];
    }
  }

  return result;
}

namespace {

inline void EncodeU64BeBytes(uint64_t v, char* dst) noexcept {
  for (int i = 7; i >= 0; --i) {
    dst[i] = static_cast<char>(v & 0xFFu);
    v >>= 8u;
  }
}

inline uint64_t DecodeU64BeBytes(const char* src) noexcept {
  uint64_t v = 0;
  for (size_t i = 0; i < sizeof(uint64_t); ++i) {
    v = (v << 8u) | static_cast<uint8_t>(src[i]);
  }
  return v;
}

}  // namespace

std::string RocksEngine::EncodeBlobGcKey(uint64_t retire_ts,
                                         std::string_view blob_key) {
  std::string out;
  out.reserve(Impl::kSysBlobGcPrefix.size() + sizeof(uint64_t) +
              blob_key.size());
  out.append(Impl::kSysBlobGcPrefix);
  char ts_be[sizeof(uint64_t)];
  EncodeU64BeBytes(retire_ts, ts_be);
  out.append(ts_be, sizeof(ts_be));
  out.append(blob_key.data(), blob_key.size());
  return out;
}

bool RocksEngine::HasReclaimableRetiredBlobs(uint64_t safe_gc_ts) const {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_sys == nullptr) {
    return false;
  }

  auto it = NewSysPrefixIterator(Impl::kSysBlobGcPrefix);
  it->Seek(Impl::kSysBlobGcPrefix);
  if (!it->Valid()) {
    return false;
  }

  const std::string_view key = it->Key();
  if (!key.starts_with(Impl::kSysBlobGcPrefix) ||
      key.size() < Impl::kSysBlobGcPrefix.size() + sizeof(uint64_t) + 1u) {
    return false;
  }
  const uint64_t retire_ts =
      DecodeU64BeBytes(key.data() + Impl::kSysBlobGcPrefix.size());
  return retire_ts <= safe_gc_ts;
}

Result<size_t> RocksEngine::ReclaimRetiredBlobs(uint64_t safe_gc_ts) {
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_sys == nullptr ||
      impl_->cf_blob == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::ReclaimRetiredBlobs called on uninitialized engine");
  }

  constexpr size_t kDeleteBatchCap = 4096u;
  constexpr size_t kPrefixLen = Impl::kSysBlobGcPrefix.size();
  constexpr size_t kMinKeyLen = kPrefixLen + sizeof(uint64_t) + 1u;

  size_t total_reclaimed = 0;
  size_t pending_in_batch = 0;
  rocksdb::WriteBatch batch;

  auto flush_batch = [&]() -> Status {
    if (pending_in_batch == 0) {
      return Status::Ok();
    }
    rocksdb::WriteOptions wopts;
    wopts.sync = false;
    wopts.disableWAL = false;
    const rocksdb::Status st = impl_->db->Write(wopts, &batch);
    if (!st.ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::ReclaimRetiredBlobs batch write failed: " +
              st.ToString());
    }
    batch.Clear();
    pending_in_batch = 0;
    return Status::Ok();
  };

  auto it = NewSysPrefixIterator(Impl::kSysBlobGcPrefix);
  for (it->Seek(Impl::kSysBlobGcPrefix); it->Valid(); it->Next()) {
    const std::string_view gc_key = it->Key();
    if (!gc_key.starts_with(Impl::kSysBlobGcPrefix)) {
      break;
    }
    if (gc_key.size() < kMinKeyLen) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::ReclaimRetiredBlobs encountered malformed blob_gc key");
    }

    const uint64_t retire_ts = DecodeU64BeBytes(gc_key.data() + kPrefixLen);
    if (retire_ts > safe_gc_ts) {
      // Keys are sorted in ascending big-endian `retire_ts` order, so every
      // subsequent entry is still pinned by a newer/active MVCC snapshot.
      break;
    }

    const std::string_view blob_key =
        gc_key.substr(kPrefixLen + sizeof(uint64_t));
    if (KeyCodec::IsBlobKey(blob_key)) {
      batch.Delete(impl_->cf_blob,
                   rocksdb::Slice(blob_key.data(), blob_key.size()));
    }
    batch.Delete(impl_->cf_sys, rocksdb::Slice(gc_key.data(), gc_key.size()));
    ++total_reclaimed;
    ++pending_in_batch;

    if (pending_in_batch >= kDeleteBatchCap) {
      if (Status st = flush_batch(); !st.ok()) {
        return st;
      }
    }
  }

  if (!it->status().ok()) {
    return it->status();
  }
  if (Status st = flush_batch(); !st.ok()) {
    return st;
  }
  return total_reclaimed;
}

}  // namespace rocksql
