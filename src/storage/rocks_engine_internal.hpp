// =============================================================================
// storage/rocks_engine_internal.hpp — Private RocksDB Pimpl Definitions
// =============================================================================
//
// Strictly private to `src/storage/rocks_engine{,_io,_range}.cpp` (enforced by
// `scripts/check_layer_deps.py` Rules 2e & 2ac). Never included by
// `rocks_engine.hpp`, upper layers, or tests.
//
// Isolates `<rocksdb/...>` Pimpl internals (`RocksEngine::Impl` and
// `StorageWriteBatch::Impl`) while keeping `<rocksdb/...>` fan-in <= 2.5% of
// all translation units.
// =============================================================================

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#include <rocksdb/cache.h>
#include <rocksdb/db.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/statistics.h>
#include <rocksdb/write_batch.h>
#include <rocksdb/write_buffer_manager.h>

#include "common/obs/logging.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {

namespace storage_detail {

// Fixed width of RocksDB's `BytewiseComparatorWithU64Ts` trailing timestamp.
inline constexpr size_t kUdtTimestampBytes = sizeof(uint64_t);

}  // namespace storage_detail

// Thread-safe injectable UTC Unix-microsecond clock shared by `RocksEngine`,
// `KvStore`, and RocksDB's background `KvTtlCompactionFilter`.
//
// Fast path: when no test clock is installed (`has_custom_clock == false`),
// `NowUnixUs()` avoids locking entirely and reads `std::chrono::system_clock`
// directly.
struct KvClockHolder {
  std::atomic<bool> has_custom_clock{false};
  mutable std::mutex mu;
  std::function<int64_t()> custom_clock;

  [[nodiscard]] int64_t NowUnixUs() const noexcept {
    if (!has_custom_clock.load(std::memory_order_acquire)) {
      const auto now = std::chrono::system_clock::now().time_since_epoch();
      return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
    }
    std::lock_guard<std::mutex> lock(mu);
    if (custom_clock) {
      return custom_clock();
    }
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
  }

  void SetCustomClock(std::function<int64_t()> fn) {
    std::lock_guard<std::mutex> lock(mu);
    custom_clock = std::move(fn);
    has_custom_clock.store(static_cast<bool>(custom_clock),
                           std::memory_order_release);
  }
};

// =============================================================================
// RocksEngine::Impl — Owned RocksDB Instance & Column Family Handles
// =============================================================================

struct RocksEngine::Impl {
  static constexpr size_t kDataPrefixBytes = 6u;
  static constexpr size_t kIndexPrefixBytes = 9u;
  static constexpr size_t kBlobPrefixBytes = KeyCodec::kBlobColumnPrefixBytes;
  static constexpr uint64_t kBlobIdLeaseStride = 65536u;
  static constexpr std::string_view kSysBlobIdLeaseKey = "blob_id:next_lease";
  static constexpr std::string_view kSysBlobGcPrefix = "blob_gc:";

  // Declared BEFORE `db` so C++ reverse member destruction destroys `db`
  // before `block_cache`, `write_buffer_manager`, `statistics`, and the
  // compaction-filter clock/counter holders.
  std::shared_ptr<rocksdb::Cache> block_cache;
  std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager;
  std::shared_ptr<rocksdb::Statistics> statistics;
  std::shared_ptr<KvClockHolder> kv_clock;
  std::shared_ptr<std::atomic<uint64_t>> kv_ttl_compacted_keys;

  std::unique_ptr<rocksdb::DB> db;
  rocksdb::ColumnFamilyHandle* cf_default = nullptr;
  rocksdb::ColumnFamilyHandle* cf_meta = nullptr;
  rocksdb::ColumnFamilyHandle* cf_data = nullptr;
  rocksdb::ColumnFamilyHandle* cf_index = nullptr;
  rocksdb::ColumnFamilyHandle* cf_sys = nullptr;
  rocksdb::ColumnFamilyHandle* cf_blob = nullptr;
  rocksdb::ColumnFamilyHandle* cf_kv = nullptr;

  bool sync_wal = true;
  std::atomic<uint64_t> next_blob_id{1};
  std::atomic<uint64_t> leased_blob_id_end{1};
  std::mutex blob_id_lease_mu;

  ~Impl() {
    if (!db) {
      return;
    }

    // RocksDB mandates destroying every ColumnFamilyHandle opened via DB::Open
    // BEFORE closing or deleting the DB object; otherwise RocksDB leaks handles
    // and trips internal debug assertions on teardown.
    if (cf_kv != nullptr) {
      db->DestroyColumnFamilyHandle(cf_kv);
      cf_kv = nullptr;
    }
    if (cf_blob != nullptr) {
      db->DestroyColumnFamilyHandle(cf_blob);
      cf_blob = nullptr;
    }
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

    const rocksdb::Status close_st = db->Close();
    if (!close_st.ok()) {
      RSQL_LOG(STORAGE, ERROR, "rocksdb_close_failed",
               KV("msg", close_st.ToString()));
    }
    db.reset();
  }

  // Routes a logical key (or keyspace prefix) to its owning UDT Column Family
  // and canonical CF name:
  //   - `KeyCodec::kBlobPrefix  (0x04)` -> `cf_blob`
  //   - `KeyCodec::kMetaPrefix  (0x03)` -> `cf_meta`
  //   - `KeyCodec::kIndexPrefix (0x02)` -> `cf_index`
  //   - otherwise (`0x01`)              -> `cf_data`
  [[nodiscard]] std::pair<rocksdb::ColumnFamilyHandle*, const char*>
  DataCfAndNameForKey(std::string_view logical_key) const noexcept {
    if (!logical_key.empty()) {
      const uint8_t tag = static_cast<uint8_t>(logical_key[0]);
      if (tag == KeyCodec::kBlobPrefix) {
        return {cf_blob, kCfBlobName};
      }
      if (tag == KeyCodec::kMetaPrefix) {
        return {cf_meta, kCfMetaName};
      }
      if (tag == KeyCodec::kIndexPrefix) {
        return {cf_index, kCfIndexName};
      }
    }
    return {cf_data, kCfDataName};
  }

  [[nodiscard]] rocksdb::ColumnFamilyHandle* DataCfForKey(
      std::string_view logical_key) const noexcept {
    return DataCfAndNameForKey(logical_key).first;
  }

  // Resolves a RocksDB column-family numeric ID back to its owned handle
  // (used when replaying records across `StorageWriteBatch::AppendFrom`).
  [[nodiscard]] rocksdb::ColumnFamilyHandle* CfHandleById(
      uint32_t cf_id) const noexcept {
    if (cf_data != nullptr && cf_data->GetID() == cf_id) {
      return cf_data;
    }
    if (cf_index != nullptr && cf_index->GetID() == cf_id) {
      return cf_index;
    }
    if (cf_meta != nullptr && cf_meta->GetID() == cf_id) {
      return cf_meta;
    }
    if (cf_blob != nullptr && cf_blob->GetID() == cf_id) {
      return cf_blob;
    }
    if (cf_sys != nullptr && cf_sys->GetID() == cf_id) {
      return cf_sys;
    }
    if (cf_kv != nullptr && cf_kv->GetID() == cf_id) {
      return cf_kv;
    }
    if (cf_default != nullptr && cf_default->GetID() == cf_id) {
      return cf_default;
    }
    return nullptr;
  }

  // Issues a single `DB::CompactRange` call with cooperative cancellation and
  // standardized `QUERY_CANCELED` / `INTERNAL_ERROR` mapping.
  [[nodiscard]] Status CompactCfRange(
      const rocksdb::CompactRangeOptions& compact_opts,
      rocksdb::ColumnFamilyHandle* cf, const char* cf_name,
      const rocksdb::Slice* begin, const rocksdb::Slice* end,
      const char* op_name, std::atomic<bool>* canceled) const {
    auto is_canceled = [&]() -> bool {
      return canceled != nullptr && canceled->load(std::memory_order_acquire);
    };
    if (is_canceled()) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           std::string("RocksDB ") + op_name + " canceled");
    }

    const rocksdb::Status st = db->CompactRange(compact_opts, cf, begin, end);
    if (!st.ok()) {
      if (is_canceled() && st.IsIncomplete()) {
        return Status::Error(SqlState::QUERY_CANCELED,
                             std::string("RocksDB ") + op_name + " canceled");
      }
      return Status::Error(SqlState::INTERNAL_ERROR,
                           std::string("RocksDB ") + op_name + "(" + cf_name +
                               ") failed: " + st.ToString());
    }
    return Status::Ok();
  }

  // Returns the fixed prefix length for prefix-bloom-enabled CFs (`cf_data`
  // uses 6-byte `[0x01][table_id:4B][0x00]`; `cf_index` uses 9-byte
  // `[0x02][table_id:4B][index_id:4B]`; `cf_blob` uses 9-byte
  // `[0x04][storage_id:4B][col_id:4B]`), or `0` for CFs without a prefix
  // extractor (`cf_meta`, `cf_sys`).
  [[nodiscard]] size_t PrefixLenForCf(
      const rocksdb::ColumnFamilyHandle* cf) const noexcept {
    if (cf == cf_data) {
      return kDataPrefixBytes;
    }
    if (cf == cf_index) {
      return kIndexPrefixBytes;
    }
    if (cf == cf_blob) {
      return kBlobPrefixBytes;
    }
    return 0u;
  }
};

// =============================================================================
// StorageWriteBatch::Impl — Opaque RocksDB WriteBatch Wrapper
// =============================================================================

struct StorageWriteBatch::Impl {
  const RocksEngine* engine = nullptr;
  rocksdb::WriteBatch batch;
};

}  // namespace rocksql
