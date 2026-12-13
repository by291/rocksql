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
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <limits>
#include <random>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <rocksdb/advanced_cache.h>
#include <rocksdb/cache.h>
#include <rocksdb/comparator.h>
#include <rocksdb/convenience.h>
#include <rocksdb/db.h>
#include <rocksdb/env.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/iterator.h>
#include <rocksdb/listener.h>
#include <rocksdb/metadata.h>
#include <rocksdb/options.h>
#include <rocksdb/rate_limiter.h>
#include <rocksdb/slice.h>
#include <rocksdb/slice_transform.h>
#include <rocksdb/statistics.h>
#include <rocksdb/table.h>
#include <rocksdb/utilities/types_util.h>
#include <rocksdb/write_batch.h>
#include <rocksdb/write_buffer_manager.h>

#include "common/base/config.hpp"
#include "runtime/observability/flight_recorder.hpp"
#include "runtime/observability/logging.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine_test_access.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// RocksDB Diagnostics Bridge: TeeRocksLogger & RocksEventListener
// -----------------------------------------------------------------------------
//
// Strictly confined to `src/storage/rocks_engine.cpp` so zero `<rocksdb/...>`
// symbols leak across the storage compile firewall.

// Tee wrapper around RocksDB's native rotating `<data_dir>/LOG` file logger.
// Preserves full native RocksDB diagnostics on disk (bounded to 10 MiB x 5
// files) while mirroring `WARN_LEVEL`, `ERROR_LEVEL`, and `FATAL_LEVEL` entries
// into RockSQL's structured `STORAGE` log pipeline.
//
// Critical detail: in RocksDB, `InfoLogLevel::HEADER_LEVEL` has numeric value
// `5` (> `FATAL_LEVEL == 4`). We MUST match `WARN_LEVEL` / `ERROR_LEVEL` /
// `FATAL_LEVEL` explicitly rather than using `>= WARN_LEVEL`, otherwise every
// RocksDB startup options banner would be misclassified as `CRITICAL`.
class TeeRocksLogger final : public rocksdb::Logger {
 public:
  explicit TeeRocksLogger(std::shared_ptr<rocksdb::Logger> inner) noexcept
      : rocksdb::Logger(inner != nullptr ? inner->GetInfoLogLevel()
                                         : rocksdb::InfoLogLevel::INFO_LEVEL),
        inner_(std::move(inner)) {}

  rocksdb::Status Close() override {
    closed_ = true;
    return inner_ != nullptr ? inner_->Close() : rocksdb::Status::OK();
  }

  void LogHeader(const char* format, va_list ap) override {
    if (inner_ != nullptr) {
      inner_->LogHeader(format, ap);
    }
  }

  void Logv(const char* format, va_list ap) override {
    if (inner_ != nullptr) {
      inner_->Logv(format, ap);
    }
  }

  void Logv(const rocksdb::InfoLogLevel log_level, const char* format,
            va_list ap) override {
    // Mirror strictly WARN / ERROR / FATAL into RockSQL's structured log
    // pipeline before consuming `ap` in the native rotating logger.
    LogLevel mapped = LogLevel::OFF;
    bool mirror = false;
    switch (log_level) {
      case rocksdb::InfoLogLevel::WARN_LEVEL:
        mapped = LogLevel::WARN;
        mirror = true;
        break;
      case rocksdb::InfoLogLevel::ERROR_LEVEL:
        mapped = LogLevel::ERROR;
        mirror = true;
        break;
      case rocksdb::InfoLogLevel::FATAL_LEVEL:
        mapped = LogLevel::CRITICAL;
        mirror = true;
        break;
      case rocksdb::InfoLogLevel::DEBUG_LEVEL:
      case rocksdb::InfoLogLevel::INFO_LEVEL:
      case rocksdb::InfoLogLevel::HEADER_LEVEL:
      case rocksdb::InfoLogLevel::NUM_INFO_LOG_LEVELS:
      default:
        break;
    }

    if (mirror && format != nullptr && ShouldLog(LogComp::STORAGE, mapped)) {
      // Never allow exceptions to escape into RocksDB internals.
      try {
        char stack_buf[1024];
        va_list ap_copy;
        va_copy(ap_copy, ap);
        const int written =
            std::vsnprintf(stack_buf, sizeof(stack_buf), format, ap_copy);
        va_end(ap_copy);

        if (written > 0) {
          size_t len = std::min<size_t>(static_cast<size_t>(written),
                                        sizeof(stack_buf) - 1u);
          while (len > 0 &&
                 (stack_buf[len - 1] == '\n' || stack_buf[len - 1] == '\r')) {
            --len;
          }
          RSQL_LOG_LEVEL(STORAGE, mapped, "rocksdb_log",
                         KV("msg", std::string_view(stack_buf, len)));
        }
      } catch (...) {
      }
    }

    if (inner_ != nullptr) {
      inner_->Logv(log_level, format, ap);
    }
  }

  size_t GetLogFileSize() const override {
    return inner_ != nullptr ? inner_->GetLogFileSize()
                             : rocksdb::Logger::kDoNotSupportGetLogFileSize;
  }

  void Flush() override {
    if (inner_ != nullptr) {
      inner_->Flush();
    }
  }

  rocksdb::InfoLogLevel GetInfoLogLevel() const override {
    return inner_ != nullptr ? inner_->GetInfoLogLevel()
                             : rocksdb::Logger::GetInfoLogLevel();
  }

  void SetInfoLogLevel(const rocksdb::InfoLogLevel log_level) override {
    rocksdb::Logger::SetInfoLogLevel(log_level);
    if (inner_ != nullptr) {
      inner_->SetInfoLogLevel(log_level);
    }
  }

 protected:
  rocksdb::Status CloseImpl() override {
    return inner_ != nullptr ? inner_->Close() : rocksdb::Status::OK();
  }

 private:
  std::shared_ptr<rocksdb::Logger> inner_;
};

[[nodiscard]] const char* WriteStallConditionName(
    rocksdb::WriteStallCondition cond) noexcept {
  switch (cond) {
    case rocksdb::WriteStallCondition::kNormal:
      return "normal";
    case rocksdb::WriteStallCondition::kDelayed:
      return "delayed";
    case rocksdb::WriteStallCondition::kStopped:
      return "stopped";
  }
  return "unknown";
}

[[nodiscard]] const char* BackgroundErrorReasonName(
    rocksdb::BackgroundErrorReason reason) noexcept {
  switch (reason) {
    case rocksdb::BackgroundErrorReason::kFlush:
      return "flush";
    case rocksdb::BackgroundErrorReason::kCompaction:
      return "compaction";
    case rocksdb::BackgroundErrorReason::kWriteCallback:
      return "write_callback";
    case rocksdb::BackgroundErrorReason::kMemTable:
      return "memtable";
    case rocksdb::BackgroundErrorReason::kManifestWrite:
      return "manifest_write";
    case rocksdb::BackgroundErrorReason::kFlushNoWAL:
      return "flush_no_wal";
    case rocksdb::BackgroundErrorReason::kManifestWriteNoWAL:
      return "manifest_write_no_wal";
    case rocksdb::BackgroundErrorReason::kAsyncFileOpen:
      return "async_file_open";
  }
  return "unknown";
}

// Bridges RocksDB LSM lifecycle, write-stall, and background-error callbacks
// into RockSQL's structured `STORAGE` log channel. Callbacks acquire zero
// RockSQL engine mutexes so they never risk lock inversion on RocksDB threads.
class RocksEventListener final : public rocksdb::EventListener {
 public:
  const char* Name() const override { return "RockSqlEventListener"; }

  void OnStallConditionsChanged(
      const rocksdb::WriteStallInfo& info) override {
    const char* prev_str = WriteStallConditionName(info.condition.prev);
    const char* cur_str = WriteStallConditionName(info.condition.cur);

    if (info.condition.cur == rocksdb::WriteStallCondition::kNormal) {
      RSQL_LOG(STORAGE, INFO, "rocksdb_write_stall_cleared",
               KV("cf", info.cf_name), KV("prev", prev_str));
    } else {
      RecordFlightEvent(LogComp::STORAGE, FlightEvent::ROCKSDB_STALL,
                        static_cast<int64_t>(info.condition.prev),
                        static_cast<int64_t>(info.condition.cur));
      RSQL_LOG(STORAGE, WARN, "rocksdb_write_stall", KV("cf", info.cf_name),
               KV("prev", prev_str), KV("cur", cur_str));
    }
  }

  void OnBackgroundError(rocksdb::BackgroundErrorReason reason,
                         rocksdb::Status* bg_error) override {
    const std::string err_str =
        bg_error != nullptr ? bg_error->ToString() : std::string{};
    RecordFlightEvent(LogComp::STORAGE, FlightEvent::ROCKSDB_BG_ERROR,
                      static_cast<int64_t>(reason));
    RSQL_LOG(STORAGE, ERROR, "rocksdb_background_error",
             KV("reason", BackgroundErrorReasonName(reason)),
             KV("msg", err_str));
  }

  void OnErrorRecoveryEnd(
      const rocksdb::BackgroundErrorRecoveryInfo& info) override {
    if (info.new_bg_error.ok()) {
      RSQL_LOG(STORAGE, INFO, "rocksdb_error_recovered",
               KV("old_err", info.old_bg_error.ToString()));
    } else {
      RSQL_LOG(STORAGE, ERROR, "rocksdb_error_recovery_failed",
               KV("old_err", info.old_bg_error.ToString()),
               KV("new_err", info.new_bg_error.ToString()));
    }
  }

  void OnFlushCompleted(rocksdb::DB* /*db*/,
                        const rocksdb::FlushJobInfo& info) override {
    RSQL_LOG(STORAGE, DEBUG, "rocksdb_flush_completed", KV("cf", info.cf_name),
             KV("file_number", info.file_number),
             KV("triggered_slowdown", info.triggered_writes_slowdown),
             KV("triggered_stop", info.triggered_writes_stop));
  }

  void OnCompactionCompleted(rocksdb::DB* /*db*/,
                             const rocksdb::CompactionJobInfo& info) override {
    if (!info.status.ok()) {
      RSQL_LOG(STORAGE, WARN, "rocksdb_compaction_failed",
               KV("cf", info.cf_name), KV("base_level", info.base_input_level),
               KV("output_level", info.output_level),
               KV("msg", info.status.ToString()));
      return;
    }

    const double elapsed_ms =
        static_cast<double>(info.stats.elapsed_micros) / 1000.0;
    RSQL_LOG(STORAGE, DEBUG, "rocksdb_compaction_completed",
             KV("cf", info.cf_name), KV("base_level", info.base_input_level),
             KV("output_level", info.output_level),
             KV("input_bytes", info.stats.total_input_bytes),
             KV("output_bytes", info.stats.total_output_bytes),
             KV("elapsed_ms", LogFixed2{elapsed_ms}));
  }
};

}  // namespace

// =============================================================================
// RocksEngine::Impl — Owned RocksDB Instance & Column Family Handles
// =============================================================================

struct RocksEngine::Impl {
  static constexpr size_t kDataPrefixBytes = 6u;
  static constexpr size_t kIndexPrefixBytes = 9u;

  // Declared BEFORE `db` so C++ reverse member destruction destroys `db`
  // before `block_cache`, `write_buffer_manager`, and `statistics`.
  std::shared_ptr<rocksdb::Cache> block_cache;
  std::shared_ptr<rocksdb::WriteBufferManager> write_buffer_manager;
  std::shared_ptr<rocksdb::Statistics> statistics;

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

    const rocksdb::Status close_st = db->Close();
    if (!close_st.ok()) {
      RSQL_LOG(STORAGE, ERROR, "rocksdb_close_failed",
               KV("msg", close_st.ToString()));
    }
    db.reset();
  }

  // Routes a logical key (or keyspace prefix) to its owning UDT Column Family
  // and canonical CF name:
  //   - `KeyCodec::kMetaPrefix  (0x03)` -> `cf_meta`
  //   - `KeyCodec::kIndexPrefix (0x02)` -> `cf_index`
  //   - otherwise (`0x01`)              -> `cf_data`
  [[nodiscard]] std::pair<rocksdb::ColumnFamilyHandle*, const char*>
  DataCfAndNameForKey(std::string_view logical_key) const noexcept {
    if (!logical_key.empty()) {
      const uint8_t tag = static_cast<uint8_t>(logical_key[0]);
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
    if (cf_sys != nullptr && cf_sys->GetID() == cf_id) {
      return cf_sys;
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
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          std::string("RocksDB ") + op_name + "(" + cf_name +
              ") failed: " + st.ToString());
    }
    return Status::Ok();
  }

  // Returns the fixed prefix length for prefix-bloom-enabled CFs (`cf_data`
  // uses 6-byte `[0x01][table_id:4B][0x00]`; `cf_index` uses 9-byte
  // `[0x02][table_id:4B][index_id:4B]`), or `0` for CFs without a prefix
  // extractor (`cf_meta`, `cf_sys`).
  [[nodiscard]] size_t PrefixLenForCf(
      const rocksdb::ColumnFamilyHandle* cf) const noexcept {
    if (cf == cf_data) {
      return kDataPrefixBytes;
    }
    if (cf == cf_index) {
      return kIndexPrefixBytes;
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

Status StorageWriteBatch::AppendFrom(const StorageWriteBatch& other) {
  if (this == &other) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StorageWriteBatch::AppendFrom cannot append a batch into itself");
  }
  if (impl_ == nullptr || other.impl_ == nullptr ||
      impl_->engine == nullptr || impl_->engine != other.impl_->engine ||
      impl_->engine->impl_ == nullptr) {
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

uint64_t RocksEngineTestAccess::BypassCacheGetCalls(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr)
             ? engine->cache_bypass_get_calls_.load(std::memory_order_relaxed)
             : 0u;
}

uint64_t RocksEngineTestAccess::BypassCacheMultiGetCalls(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr)
             ? engine->cache_bypass_multiget_calls_.load(
                   std::memory_order_relaxed)
             : 0u;
}

uint64_t RocksEngineTestAccess::BypassCacheIteratorCalls(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr)
             ? engine->cache_bypass_iterator_calls_.load(
                   std::memory_order_relaxed)
             : 0u;
}

uint64_t RocksEngineTestAccess::GetAtTimestampCalls(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr)
             ? engine->total_get_at_ts_calls_.load(std::memory_order_relaxed)
             : 0u;
}

Status RocksEngineTestAccess::IncreaseSingleCfFullHistoryTsLow(
    RocksEngine* engine, std::string_view cf_name, uint64_t ts_low) {
  if (engine == nullptr || engine->impl_ == nullptr ||
      engine->impl_->db == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngineTestAccess::IncreaseSingleCfFullHistoryTsLow: null engine");
  }

  rocksdb::ColumnFamilyHandle* cf = nullptr;
  uint64_t* tracked_cf_low = nullptr;
  if (cf_name == RocksEngine::kCfDataName) {
    cf = engine->impl_->cf_data;
    tracked_cf_low = &engine->data_ts_low_;
  } else if (cf_name == RocksEngine::kCfIndexName) {
    cf = engine->impl_->cf_index;
    tracked_cf_low = &engine->index_ts_low_;
  } else if (cf_name == RocksEngine::kCfMetaName) {
    cf = engine->impl_->cf_meta;
    tracked_cf_low = &engine->meta_ts_low_;
  } else {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "RocksEngineTestAccess::IncreaseSingleCfFullHistoryTsLow: unknown UDT "
        "column family '" +
            std::string(cf_name) + "'");
  }

  std::lock_guard<std::mutex> lock(engine->ts_low_mu_);
  std::string ts_buf;
  rocksdb::EncodeU64Ts(ts_low, &ts_buf);

  const rocksdb::Status st =
      engine->impl_->db->IncreaseFullHistoryTsLow(cf, ts_buf);
  if (!st.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngineTestAccess::IncreaseSingleCfFullHistoryTsLow(" +
            std::string(cf_name) + ") failed: " + st.ToString());
  }

  *tracked_cf_low = std::max(*tracked_cf_low, ts_low);
  return Status::Ok();
}

Result<uint64_t> RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(
    const RocksEngine* engine, std::string_view cf_name) {
  if (engine == nullptr || engine->impl_ == nullptr ||
      engine->impl_->db == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngineTestAccess::GetSingleCfFullHistoryTsLow: null engine");
  }

  rocksdb::ColumnFamilyHandle* cf = nullptr;
  if (cf_name == RocksEngine::kCfDataName) {
    cf = engine->impl_->cf_data;
  } else if (cf_name == RocksEngine::kCfIndexName) {
    cf = engine->impl_->cf_index;
  } else if (cf_name == RocksEngine::kCfMetaName) {
    cf = engine->impl_->cf_meta;
  } else {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "RocksEngineTestAccess::GetSingleCfFullHistoryTsLow: unknown UDT "
        "column family '" +
            std::string(cf_name) + "'");
  }

  std::string ts_buf;
  const rocksdb::Status st = engine->impl_->db->GetFullHistoryTsLow(cf, &ts_buf);
  if (!st.ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(" +
            std::string(cf_name) + ") failed: " + st.ToString());
  }

  return DecodeTsLowBuffer(ts_buf);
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
  const auto open_start = std::chrono::steady_clock::now();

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
    eff_bg_jobs = std::clamp<uint32_t>(hw, 4u, 8u);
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

  // Create one explicit shared LRU Block Cache reserving 25% for high-priority
  // index/filter blocks and 75% for hot OLTP data blocks, plus one independent
  // stalling `WriteBufferManager` (`cache = nullptr`, `allow_stall = true`) so
  // OLTP write bursts stay strictly bounded without evicting hot read blocks.
  rocksdb::LRUCacheOptions cache_opts;
  cache_opts.capacity = static_cast<size_t>(eff_block_cache_bytes);
  cache_opts.high_pri_pool_ratio = 0.25;
  std::shared_ptr<rocksdb::Cache> block_cache =
      rocksdb::NewLRUCache(cache_opts);

  auto write_buffer_manager = std::make_shared<rocksdb::WriteBufferManager>(
      static_cast<size_t>(eff_write_buffer_bytes), /*cache=*/nullptr,
      /*allow_stall=*/true);

  auto statistics = rocksdb::CreateDBStatistics();
  if (statistics != nullptr) {
    statistics->set_stats_level(rocksdb::StatsLevel::kExceptDetailedTimers);
  }

  rocksdb::DBOptions db_options;
  db_options.create_if_missing = true;
  db_options.create_missing_column_families = true;
  db_options.write_buffer_manager = write_buffer_manager;
  db_options.statistics = statistics;
  db_options.max_background_jobs = static_cast<int>(eff_bg_jobs);

  // Bound native `<data_dir>/LOG` rotation (10 MiB x 5 files) and wrap it in
  // `TeeRocksLogger` so RocksDB WARN/ERROR/FATAL messages also appear in
  // RockSQL's structured `STORAGE` log stream. Ensure `data_dir` exists first
  // because `CreateLoggerFromOptions` expects an existing directory on fresh
  // openings.
  db_options.max_log_file_size = 10u * 1024u * 1024u;
  db_options.keep_log_file_num = 5u;
  {
    std::error_code mkdir_ec;
    std::filesystem::create_directories(data_dir, mkdir_ec);

    std::shared_ptr<rocksdb::Logger> native_logger;
    const rocksdb::Status logger_st =
        rocksdb::CreateLoggerFromOptions(data_dir, db_options, &native_logger);
    if (logger_st.ok() && native_logger != nullptr) {
      db_options.info_log =
          std::make_shared<TeeRocksLogger>(std::move(native_logger));
    } else {
      RSQL_LOG(STORAGE, WARN, "rocksdb_logger_create_failed",
               KV("data_dir", data_dir), KV("msg", logger_st.ToString()));
    }
  }
  db_options.listeners.push_back(std::make_shared<RocksEventListener>());

  // Native RocksDB UDT handles version ordering and `full_history_ts_low`
  // pruning internally without a stateful single-threaded CompactionFilter,
  // unlocking parallel subcompactions across large LSM ranges.
  db_options.max_subcompactions =
      std::clamp<uint32_t>(eff_bg_jobs / 2u, 1u, 4u);

  // Smooth OS page-cache writeback to prevent latency spikes during large
  // compaction or WAL flushes.
  constexpr uint64_t kSyncChunkBytes = 1ULL << 20;  // 1 MiB
  db_options.bytes_per_sync = kSyncChunkBytes;
  db_options.wal_bytes_per_sync = kSyncChunkBytes;

  const uint64_t eff_rate_limit =
      std::min(opts.rate_limit_bytes_per_sec, kMaxRocksDbRateLimitBytesPerSec);
  if (eff_rate_limit > 0) {
    db_options.rate_limiter.reset(rocksdb::NewGenericRateLimiter(
        static_cast<int64_t>(eff_rate_limit),
        /*refill_period_us=*/100'000,
        /*fairness=*/10,
        rocksdb::RateLimiter::Mode::kWritesOnly,
        /*auto_tuned=*/true));
  }

  constexpr uint64_t kOneMiB = 1ULL << 20;
  constexpr uint64_t kFourMiB = 4ULL << 20;
  constexpr uint64_t kSixtyFourMiB = 64ULL << 20;
  const size_t sys_meta_wbs = static_cast<size_t>(
      std::clamp<uint64_t>(eff_write_buffer_bytes / 16u, kOneMiB, kFourMiB));
  const size_t data_index_wbs = static_cast<size_t>(
      std::clamp<uint64_t>(eff_write_buffer_bytes / 4u, kFourMiB, kSixtyFourMiB));

  auto configure_active_table_factory =
      [&](rocksdb::ColumnFamilyOptions* cf_opts, size_t block_size_bytes,
          int bloom_bits_per_key) {
        rocksdb::BlockBasedTableOptions table_opts;
        table_opts.block_size = block_size_bytes;
        table_opts.filter_policy.reset(rocksdb::NewBloomFilterPolicy(
            bloom_bits_per_key, /*use_block_based_builder=*/false));
        table_opts.whole_key_filtering = true;
        table_opts.block_cache = block_cache;
        table_opts.cache_index_and_filter_blocks = true;
        table_opts.cache_index_and_filter_blocks_with_high_priority = true;
        table_opts.pin_l0_filter_and_index_blocks_in_cache = true;
        cf_opts->table_factory.reset(
            rocksdb::NewBlockBasedTableFactory(table_opts));
      };

  // Non-UDT options for the unused `default` RocksDB sentinel CF.
  rocksdb::ColumnFamilyOptions cf_default_options;
  cf_default_options.compression = rocksdb::kLZ4Compression;
  cf_default_options.write_buffer_size = static_cast<size_t>(kOneMiB);
  cf_default_options.max_write_buffer_number = 2;

  rocksdb::BlockBasedTableOptions cf_default_table_opts;
  cf_default_table_opts.block_cache = block_cache;
  cf_default_options.table_factory.reset(
      rocksdb::NewBlockBasedTableFactory(cf_default_table_opts));

  // `cf_sys` (non-UDT runtime watermarks, sequence counters, stats, gc_drop):
  //   - LZ4 compression + 10-bit Whole-Key Full Bloom Filter for fast point
  //     reads of `meta:last_commit_ts`, `seq_val:<sid>`, and `stats:<tid>`.
  rocksdb::ColumnFamilyOptions cf_sys_options;
  cf_sys_options.compression = rocksdb::kLZ4Compression;
  cf_sys_options.write_buffer_size = sys_meta_wbs;
  cf_sys_options.max_write_buffer_number = 2;
  configure_active_table_factory(&cf_sys_options, kCfIndexBlockSizeBytes, 10);

  // `cf_meta` (MVCC-versioned catalog definitions, `0x03` prefix):
  //   - Native 64-bit User-Defined Timestamps (`BytewiseComparatorWithU64Ts`).
  //   - 4 KiB data blocks + 10-bit Whole-Key Full Bloom Filter + all-level LZ4.
  rocksdb::ColumnFamilyOptions cf_meta_options;
  cf_meta_options.comparator = rocksdb::BytewiseComparatorWithU64Ts();
  cf_meta_options.persist_user_defined_timestamps = true;
  cf_meta_options.num_levels = 7;
  cf_meta_options.compression = rocksdb::kLZ4Compression;
  cf_meta_options.bottommost_compression = rocksdb::kLZ4Compression;
  cf_meta_options.write_buffer_size = sys_meta_wbs;
  cf_meta_options.max_write_buffer_number = 2;
  configure_active_table_factory(&cf_meta_options, kCfIndexBlockSizeBytes, 10);

  // `cf_data` (table rows, `0x01` prefix):
  //   - Native 64-bit User-Defined Timestamps (`BytewiseComparatorWithU64Ts`).
  //   - 6-byte fixed prefix extractor (`[0x01][table_id: 4B BE][0x00]`) +
  //     10-bit Whole-Key Full Bloom Filter (`whole_key_filtering = true`).
  //   - 16 KiB data blocks for HTAP sequential scan density.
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
  cf_data_options.write_buffer_size = data_index_wbs;
  cf_data_options.max_write_buffer_number = 4;
  cf_data_options.prefix_extractor.reset(
      rocksdb::NewFixedPrefixTransform(Impl::kDataPrefixBytes));
  configure_active_table_factory(&cf_data_options, kCfDataBlockSizeBytes, 10);

  // `cf_index` (secondary & unique index entries, `0x02` prefix):
  //   - Native 64-bit User-Defined Timestamps (`BytewiseComparatorWithU64Ts`).
  //   - 9-byte fixed prefix extractor (`[0x02][table_id:4B][index_id:4B]`) +
  //     14-bit Whole-Key Full Bloom Filter tuned for high-selectivity probes.
  //   - 4 KiB data blocks + all-level LZ4 to keep index decompression minimal.
  rocksdb::ColumnFamilyOptions cf_index_options;
  cf_index_options.comparator = rocksdb::BytewiseComparatorWithU64Ts();
  cf_index_options.persist_user_defined_timestamps = true;
  cf_index_options.num_levels = 7;
  cf_index_options.compression = rocksdb::kLZ4Compression;
  cf_index_options.bottommost_compression = rocksdb::kLZ4Compression;
  cf_index_options.write_buffer_size = data_index_wbs;
  cf_index_options.max_write_buffer_number = 4;
  cf_index_options.prefix_extractor.reset(
      rocksdb::NewFixedPrefixTransform(Impl::kIndexPrefixBytes));
  configure_active_table_factory(&cf_index_options, kCfIndexBlockSizeBytes, 14);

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
      const rocksdb::Status close_st = db->Close();
      if (!close_st.ok()) {
        RSQL_LOG(STORAGE, ERROR, "rocksdb_close_failed",
                 KV("msg", close_st.ToString()));
      }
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

    RSQL_LOG(STORAGE, WARN, "rocksdb_udt_ts_low_harmonized", KV("cf", cf_name),
             KV("old_ts_low", cur_low), KV("new_ts_low", recovered_ts_low));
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
  impl->statistics = std::move(statistics);
  impl->db = std::move(db);
  impl->cf_default = cf_default;
  impl->cf_meta = cf_meta;
  impl->cf_data = cf_data;
  impl->cf_index = cf_index;
  impl->cf_sys = cf_sys;

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - open_start)
          .count();
  RSQL_LOG(STORAGE, INFO, "rocksdb_opened", KV("data_dir", data_dir),
           KV("full_history_ts_low", recovered_ts_low),
           KV("block_cache_bytes", eff_block_cache_bytes),
           KV("write_buffer_bytes", eff_write_buffer_bytes),
           KV("bg_jobs", eff_bg_jobs), KV("elapsed_ms", LogFixed2{elapsed_ms}));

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

void RocksEngine::SetBlockCacheCapacity(size_t new_capacity_bytes) noexcept {
  if (impl_ != nullptr && impl_->block_cache != nullptr) {
    impl_->block_cache->SetCapacity(new_capacity_bytes);
  }
}

RocksStorageStats RocksEngine::GetStorageStats() const noexcept {
  RocksStorageStats stats;
  stats.block_cache_capacity_bytes = BlockCacheCapacityBytes();
  stats.block_cache_usage_bytes = BlockCacheUsageBytes();
  stats.write_buffer_capacity_bytes = WriteBufferCapacityBytes();
  stats.write_buffer_usage_bytes = WriteBufferUsageBytes();

  if (impl_ == nullptr) {
    return stats;
  }

  if (impl_->statistics != nullptr) {
    stats.block_cache_hits =
        impl_->statistics->getTickerCount(rocksdb::BLOCK_CACHE_HIT);
    stats.block_cache_misses =
        impl_->statistics->getTickerCount(rocksdb::BLOCK_CACHE_MISS);
  }

  if (impl_->db == nullptr) {
    return stats;
  }

  const std::string l0_prop =
      rocksdb::DB::Properties::kNumFilesAtLevelPrefix + "0";
  std::string prop_str;
  for (rocksdb::ColumnFamilyHandle* cf :
       {impl_->cf_data, impl_->cf_index, impl_->cf_meta, impl_->cf_sys}) {
    if (cf == nullptr) {
      continue;
    }
    if (impl_->db->GetProperty(cf, l0_prop, &prop_str)) {
      uint64_t l0_val = 0;
      const char* begin = prop_str.data();
      const char* end = begin + prop_str.size();
      const auto [ptr, ec] = std::from_chars(begin, end, l0_val);
      if (ec == std::errc{} && ptr == end) {
        stats.l0_file_count += l0_val;
      }
    }
    uint64_t val = 0;
    if (impl_->db->GetIntProperty(
            cf, rocksdb::DB::Properties::kEstimatePendingCompactionBytes,
            &val)) {
      stats.pending_compaction_bytes += val;
    }
    if (impl_->db->GetIntProperty(
            cf, rocksdb::DB::Properties::kIsWriteStopped, &val) &&
        val != 0) {
      stats.is_write_stopped = true;
    }
    if (impl_->db->GetIntProperty(
            cf, rocksdb::DB::Properties::kActualDelayedWriteRate, &val)) {
      stats.delayed_write_rate_bps =
          std::max(stats.delayed_write_rate_bps, val);
    }
    if (impl_->db->GetIntProperty(
            cf, rocksdb::DB::Properties::kTotalSstFilesSize, &val)) {
      stats.total_sst_bytes += val;
    }
    if (impl_->db->GetIntProperty(
            cf, rocksdb::DB::Properties::kCurSizeAllMemTables, &val)) {
      stats.cur_size_all_mem_tables += val;
    }
  }

  return stats;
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

  if (canceled != nullptr && canceled->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "RocksDB CompactData canceled");
  }

  rocksdb::CompactRangeOptions compact_opts;
  compact_opts.exclusive_manual_compaction = false;
  compact_opts.bottommost_level_compaction =
      rocksdb::BottommostLevelCompaction::kForceOptimized;
  compact_opts.max_subcompactions = 4;
  compact_opts.canceled = canceled;

  const std::pair<rocksdb::ColumnFamilyHandle*, const char*> cfs[] = {
      {impl_->cf_data, kCfDataName},
      {impl_->cf_index, kCfIndexName},
      {impl_->cf_meta, kCfMetaName},
  };
  for (const auto& [cf, cf_name] : cfs) {
    if (Status st = impl_->CompactCfRange(compact_opts, cf, cf_name, nullptr,
                                          nullptr, "CompactData", canceled);
        !st.ok()) {
      return st;
    }
  }

  manual_full_compactions_.fetch_add(1, std::memory_order_acq_rel);
  return Status::Ok();
}

Status RocksEngine::CompactKeyRanges(
    std::span<const std::pair<std::string, std::string>> ranges,
    std::atomic<bool>* canceled) {
  if (canceled != nullptr && canceled->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "RocksDB CompactKeyRanges canceled");
  }
  if (ranges.empty()) {
    return Status::Ok();
  }

  std::lock_guard<std::mutex> lock(compact_mu_);

  rocksdb::CompactRangeOptions compact_opts;
  compact_opts.exclusive_manual_compaction = false;
  compact_opts.bottommost_level_compaction =
      rocksdb::BottommostLevelCompaction::kForceOptimized;
  compact_opts.canceled = canceled;

  for (const auto& [start, end] : ranges) {
    if (start.empty() && end.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::CompactKeyRanges received unbounded empty range");
    }
    if (!end.empty() && start >= end) {
      continue;
    }

    const std::string_view cf_hint = !start.empty() ? start : end;
    const auto [cf, cf_name] = impl_->DataCfAndNameForKey(cf_hint);
    const rocksdb::Slice start_slice(start.data(), start.size());
    const rocksdb::Slice end_slice(end.data(), end.size());
    const rocksdb::Slice* begin_ptr = start.empty() ? nullptr : &start_slice;
    const rocksdb::Slice* end_ptr = end.empty() ? nullptr : &end_slice;

    if (Status st = impl_->CompactCfRange(compact_opts, cf, cf_name, begin_ptr,
                                          end_ptr, "CompactKeyRanges", canceled);
        !st.ok()) {
      return st;
    }
    targeted_range_compactions_.fetch_add(1, std::memory_order_acq_rel);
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

  std::unique_ptr<rocksdb::Iterator> iter(impl_->db->NewIterator(read_opts, cf));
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
  return std::make_unique<RocksStorageIterator>(
      impl_->db.get(), cf, impl_->PrefixLenForCf(cf), read_ts, start_key,
      end_key, scan_opts, direction);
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

  // Weight elementary disjoint intervals `[table_prefix, interior[0]), ...,
  // [interior.back(), next_table_prefix)` by RocksDB approximate bytes
  // (`INCLUDE_FILES | INCLUDE_MEMTABLES`) so downsampled interior splits
  // partition data evenly by byte volume rather than unweighted L0 file count.
  const std::string next_table_prefix = KeyCodec::PrefixUpperBound(table_prefix);
  const size_t elem_count = interior.size() + 1;
  std::vector<KeyRangeSpec> elem_specs;
  elem_specs.reserve(elem_count);
  elem_specs.push_back(
      KeyRangeSpec{table_prefix, interior.front(), /*inclusive_end=*/false});
  for (size_t i = 0; i + 1 < interior.size(); ++i) {
    elem_specs.push_back(
        KeyRangeSpec{interior[i], interior[i + 1], /*inclusive_end=*/false});
  }
  elem_specs.push_back(
      KeyRangeSpec{interior.back(), next_table_prefix, /*inclusive_end=*/false});

  std::vector<uint64_t> elem_bytes;
  EstimateRangesApproximateBytesPerRange(elem_specs, &elem_bytes);

  std::vector<uint64_t> cum_bytes(elem_count, 0u);
  uint64_t total_bytes = 0;
  for (size_t i = 0; i < elem_count; ++i) {
    total_bytes += elem_bytes[i];
    cum_bytes[i] = total_bytes;
  }

  std::vector<std::string> sampled;
  sampled.reserve(max_keys);
  if (total_bytes > 0) {
    const size_t buckets = max_keys + 1;
    // `cum_bytes[j]` equals total bytes strictly before `interior[j]`. Pick
    // the earliest `interior[j]` whose preceding cumulative volume reaches each
    // equal-byte quantile `target = total_bytes * (i + 1) / buckets`.
    const auto interior_end =
        cum_bytes.begin() + static_cast<std::ptrdiff_t>(interior.size());
    for (size_t i = 0; i < max_keys; ++i) {
      const uint64_t target = static_cast<uint64_t>(
          (static_cast<unsigned __int128>(total_bytes) * (i + 1)) / buckets);
      auto it = std::lower_bound(cum_bytes.begin(), interior_end, target);
      const size_t idx =
          (it == interior_end)
              ? (interior.size() - 1)
              : static_cast<size_t>(it - cum_bytes.begin());
      sampled.push_back(interior[idx]);
    }
  } else {
    // Sub-block fallback when RocksDB reports 0 approximate bytes across every
    // interval: evenly downsample by interior endpoint index.
    for (size_t i = 0; i < max_keys; ++i) {
      const size_t idx = ((i + 1) * interior.size()) / (max_keys + 1);
      sampled.push_back(interior[std::min(idx, interior.size() - 1)]);
    }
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

// =============================================================================
// Table-Scoped Approximate Range Sizing & Random SST/MemTable Sampling
// =============================================================================

void RocksEngine::EstimateRangesApproximateBytesPerRange(
    std::span<const KeyRangeSpec> ranges,
    std::vector<uint64_t>* out_sizes) const {
  assert(out_sizes != nullptr);
  out_sizes->assign(ranges.size(), 0u);

  if (impl_ == nullptr || impl_->db == nullptr || ranges.empty()) {
    return;
  }

  // RocksDB's `DBImpl::GetApproximateSizes` calls `MaybeAddTimestampsToRange`
  // internally on UDT column families (`BytewiseComparatorWithU64Ts`),
  // appending `kMaxU64Ts` to both `range.start` and `range.limit` to form a
  // half-open `[start, limit)` interval over logical keys. Pass raw logical
  // keys WITHOUT UDT timestamp suffixes:
  //   - Half-open `[start, end)` (`inclusive_end == false`): pass `(start, end)`.
  //   - Closed `[start, end]` (`inclusive_end == true`): pass `(start, end + '\0')`,
  //     which is strictly greater than every version of `end` and strictly less
  //     than every distinct logical key `k > end` in our prefix-free keyspace.
  struct CfBatch {
    rocksdb::ColumnFamilyHandle* cf = nullptr;
    std::vector<size_t> orig_indices;
    std::vector<std::pair<std::string, std::string>> logical_bounds;
  };

  std::vector<CfBatch> cf_batches;
  cf_batches.reserve(3);

  auto find_or_add_batch = [&](rocksdb::ColumnFamilyHandle* cf) -> CfBatch& {
    for (CfBatch& batch : cf_batches) {
      if (batch.cf == cf) {
        return batch;
      }
    }
    cf_batches.push_back(CfBatch{cf, {}, {}});
    return cf_batches.back();
  };

  for (size_t i = 0; i < ranges.size(); ++i) {
    const KeyRangeSpec& spec = ranges[i];
    if (spec.start.empty() || spec.end.empty()) {
      continue;
    }
    if (spec.inclusive_end ? (spec.start > spec.end)
                           : (spec.start >= spec.end)) {
      continue;
    }

    rocksdb::ColumnFamilyHandle* cf = impl_->DataCfForKey(spec.start);
    if (cf == nullptr) {
      continue;
    }

    std::string end_key = spec.end;
    if (spec.inclusive_end) {
      end_key.push_back('\0');
    }

    CfBatch& batch = find_or_add_batch(cf);
    batch.orig_indices.push_back(i);
    batch.logical_bounds.emplace_back(spec.start, std::move(end_key));
  }

  rocksdb::SizeApproximationOptions approx_opts;
  approx_opts.include_files = true;
  approx_opts.include_memtables = true;

  for (const CfBatch& batch : cf_batches) {
    const size_t n = batch.logical_bounds.size();
    if (n == 0) {
      continue;
    }

    // Build `rocksdb::Range` slices strictly after `batch.logical_bounds` has
    // finished growing so every slice remains valid across the RocksDB call.
    std::vector<rocksdb::Range> rocks_ranges;
    rocks_ranges.reserve(n);
    for (const auto& [lo_key, hi_key] : batch.logical_bounds) {
      rocks_ranges.emplace_back(rocksdb::Slice(lo_key), rocksdb::Slice(hi_key));
    }

    std::vector<uint64_t> cf_sizes(n, 0u);
    const rocksdb::Status st = impl_->db->GetApproximateSizes(
        approx_opts, batch.cf, rocks_ranges.data(), static_cast<int>(n),
        cf_sizes.data());
    if (!st.ok()) {
      continue;
    }

    for (size_t k = 0; k < n; ++k) {
      (*out_sizes)[batch.orig_indices[k]] = cf_sizes[k];
    }
  }
}

uint64_t RocksEngine::EstimateRangesApproximateBytes(
    std::span<const std::pair<std::string, std::string>> ranges,
    bool inclusive_end) const {
  if (ranges.empty()) {
    return 0u;
  }

  std::vector<KeyRangeSpec> specs;
  specs.reserve(ranges.size());
  for (const auto& [lo, hi] : ranges) {
    specs.push_back(KeyRangeSpec{lo, hi, inclusive_end});
  }
  return EstimateRangesApproximateBytes(specs);
}

uint64_t RocksEngine::EstimateRangesApproximateBytes(
    std::span<const KeyRangeSpec> ranges) const {
  if (ranges.empty()) {
    return 0u;
  }

  std::vector<uint64_t> sizes;
  EstimateRangesApproximateBytesPerRange(ranges, &sizes);

  uint64_t total = 0u;
  for (uint64_t sz : sizes) {
    total += sz;
  }
  return total;
}

TableSamplePlan RocksEngine::PlanTableSampleRanges(
    uint32_t storage_id, size_t target_buckets,
    uint64_t min_bytes_for_sampling) const {
  const std::string table_prefix = KeyCodec::EncodeTablePrefix(storage_id);
  const std::string next_table_prefix = KeyCodec::PrefixUpperBound(table_prefix);

  TableSamplePlan exact_plan;
  exact_plan.is_sampled = false;
  exact_plan.estimated_sampling_fraction = 1.0;
  exact_plan.ranges.emplace_back(table_prefix, next_table_prefix);

  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_data == nullptr ||
      next_table_prefix.empty()) {
    return exact_plan;
  }

  // 1. Compute table-scoped approximate byte footprint (SST files + unflushed
  //    MemTables) strictly inside `[table_prefix, next_table_prefix)` so
  //    adjacent tables sharing SSTs never contaminate the estimate.
  const KeyRangeSpec full_spec{table_prefix, next_table_prefix,
                               /*inclusive_end=*/false};
  std::vector<uint64_t> total_sizes;
  EstimateRangesApproximateBytesPerRange(std::span{&full_spec, 1},
                                         &total_sizes);
  const uint64_t estimated_total_bytes = total_sizes.empty() ? 0u : total_sizes[0];
  exact_plan.estimated_total_bytes = estimated_total_bytes;

  // Estimate table-scoped MemTable entry count via `GetApproximateMemTableStats`
  // (like `GetApproximateSizes`, RocksDB applies `MaybeAddTimestampsToRange`
  // internally on UDT column families, so pass raw logical bounds).
  uint64_t estimated_total_entries = 0u;
  {
    uint64_t mem_count = 0u;
    uint64_t mem_size = 0u;
    impl_->db->GetApproximateMemTableStats(
        impl_->cf_data,
        rocksdb::Range(rocksdb::Slice(table_prefix),
                       rocksdb::Slice(next_table_prefix)),
        &mem_count, &mem_size);
    estimated_total_entries += mem_count;
  }

  // 2. Small tables or single-bucket requests stay on the exact 1-range path.
  if (estimated_total_bytes == 0u ||
      estimated_total_bytes < min_bytes_for_sampling || target_buckets <= 1u) {
    exact_plan.estimated_total_entries = estimated_total_entries;
    return exact_plan;
  }

  // 3. Collect SST endpoints strictly inside `(table_prefix, next_table_prefix)`
  //    from `cf_data` metadata, while accumulating exact entry counts from SSTs
  //    fully contained in this table. Strip the global min/max endpoints so
  //    `interior_keys` contains ONLY true interior SST boundaries strictly
  //    inside `(global_min, global_max)` (so a single-SST table with 2
  //    endpoints produces 0 interior keys and triggers midpoint bisection).
  rocksdb::ColumnFamilyMetaData meta;
  impl_->db->GetColumnFamilyMetaData(impl_->cf_data, &meta);

  std::vector<std::string> sst_endpoints;
  for (const rocksdb::LevelMetaData& level : meta.levels) {
    for (const rocksdb::SstFileMetaData& sst : level.files) {
      std::string_view sm_lk;
      std::string_view lg_lk;
      const bool has_sm = StripUdtTimestamp(sst.smallestkey, &sm_lk);
      const bool has_lg = StripUdtTimestamp(sst.largestkey, &lg_lk);

      if (has_sm && has_lg && sm_lk >= table_prefix &&
          lg_lk < next_table_prefix) {
        estimated_total_entries += sst.num_entries;
      }

      auto consider = [&](bool valid, std::string_view lk) {
        if (valid && lk > table_prefix && lk < next_table_prefix) {
          sst_endpoints.emplace_back(lk.data(), lk.size());
        }
      };
      consider(has_sm, sm_lk);
      consider(has_lg, lg_lk);
    }
  }
  exact_plan.estimated_total_entries = estimated_total_entries;

  std::sort(sst_endpoints.begin(), sst_endpoints.end());
  sst_endpoints.erase(std::unique(sst_endpoints.begin(), sst_endpoints.end()),
                      sst_endpoints.end());

  std::vector<std::string> interior_keys;
  if (sst_endpoints.size() >= 3u) {
    interior_keys.reserve(sst_endpoints.size() - 2u);
    for (size_t i = 1; i + 1 < sst_endpoints.size(); ++i) {
      interior_keys.push_back(std::move(sst_endpoints[i]));
    }
  }

  // 4. L0 / Single-SST / MemTable interior boundary fallback: when fewer than
  //    2 distinct interior SST boundaries exist (e.g. a large table living in
  //    1-2 overlapping L0 SSTs or an unflushed MemTable), probe `first_key`
  //    and `last_key` in O(log N) and breadth-first bisect `[first_key,
  //    last_key]` using `KeyCodec::ComputeMidpointKey` up to `target_buckets`
  //    disjoint sub-intervals.
  if (interior_keys.size() < 2u) {
    auto probe_iter = NewStorageIterator(
        table_prefix, std::numeric_limits<uint64_t>::max(), table_prefix,
        next_table_prefix, kOlapScanReadOptions, ScanDirection::BACKWARD);
    if (probe_iter != nullptr) {
      std::string first_key;
      std::string last_key;

      probe_iter->Seek(table_prefix);
      if (probe_iter->Valid() && probe_iter->status().ok()) {
        const std::string_view k = probe_iter->Key();
        if (k > table_prefix && k < next_table_prefix) {
          first_key.assign(k.data(), k.size());
        }
      }

      probe_iter->SeekToLast();
      if (probe_iter->Valid() && probe_iter->status().ok()) {
        const std::string_view k = probe_iter->Key();
        if (k > table_prefix && k < next_table_prefix) {
          last_key.assign(k.data(), k.size());
        }
      }

      if (!first_key.empty() && !last_key.empty() && first_key < last_key) {
        std::deque<std::pair<std::string, std::string>> bisect_q;
        bisect_q.emplace_back(std::move(first_key), std::move(last_key));

        constexpr size_t kMaxBisectRounds = 12;
        for (size_t round = 0;
             round < kMaxBisectRounds && bisect_q.size() < target_buckets;
             ++round) {
          const size_t round_n = bisect_q.size();
          bool any_split = false;

          for (size_t i = 0; i < round_n; ++i) {
            auto cur = std::move(bisect_q.front());
            bisect_q.pop_front();

            if (bisect_q.size() + 1 < target_buckets) {
              auto mid = KeyCodec::ComputeMidpointKey(cur.first, cur.second);
              if (mid.has_value() && *mid > table_prefix &&
                  *mid < next_table_prefix) {
                interior_keys.push_back(*mid);
                bisect_q.emplace_back(std::move(cur.first), *mid);
                bisect_q.emplace_back(std::move(*mid), std::move(cur.second));
                any_split = true;
                continue;
              }
            }

            bisect_q.push_back(std::move(cur));
          }

          if (!any_split) {
            break;
          }
        }

        std::sort(interior_keys.begin(), interior_keys.end());
        interior_keys.erase(
            std::unique(interior_keys.begin(), interior_keys.end()),
            interior_keys.end());
      }
    }
  }

  // Unsplittable keyspace (< 2 distinct keys or adjacent fixed-width keys):
  // fall back cleanly to an exact single-range scan.
  if (interior_keys.empty()) {
    return exact_plan;
  }

  // 5. Form elementary disjoint intervals `[bounds[i], bounds[i + 1])` and
  //    weight every interval in ONE batched `GetApproximateSizes` call.
  std::vector<KeyRangeSpec> elem_specs;
  elem_specs.reserve(interior_keys.size() + 1);
  elem_specs.push_back(
      KeyRangeSpec{table_prefix, interior_keys.front(), /*inclusive_end=*/false});
  for (size_t i = 0; i + 1 < interior_keys.size(); ++i) {
    elem_specs.push_back(KeyRangeSpec{interior_keys[i], interior_keys[i + 1],
                                      /*inclusive_end=*/false});
  }
  elem_specs.push_back(
      KeyRangeSpec{interior_keys.back(), next_table_prefix,
                   /*inclusive_end=*/false});

  std::vector<uint64_t> elem_sizes;
  EstimateRangesApproximateBytesPerRange(elem_specs, &elem_sizes);

  struct WeightedInterval {
    std::string start;
    std::string end;
    uint64_t bytes = 0;
  };

  // Coalesce adjacent zero-byte sub-block slices with the following interval
  // that crossed the 16 KiB SST block offset boundary so no block's byte weight
  // is credited to only a narrow sub-slice of its rows.
  std::vector<WeightedInterval> weighted;
  weighted.reserve(elem_specs.size());
  size_t pending_start_idx = 0;
  uint64_t pending_bytes = 0u;
  for (size_t i = 0; i < elem_specs.size(); ++i) {
    pending_bytes += elem_sizes[i];
    if (pending_bytes > 0u) {
      weighted.push_back(WeightedInterval{elem_specs[pending_start_idx].start,
                                          elem_specs[i].end, pending_bytes});
      pending_start_idx = i + 1;
      pending_bytes = 0u;
    }
  }
  if (!weighted.empty() && pending_start_idx < elem_specs.size()) {
    weighted.back().end = elem_specs.back().end;
  }

  // If every elementary interval fell below SST block granularity (all 0 bytes)
  // despite `estimated_total_bytes >= min_bytes_for_sampling`, assign uniform
  // weight `1` across the bisected/SST intervals so sampling still spreads
  // across the keyspace (and `StatsAnalyzer`'s zero-size defense handles scaling).
  bool using_uniform_weights = false;
  if (weighted.empty()) {
    using_uniform_weights = true;
    weighted.reserve(elem_specs.size());
    for (const KeyRangeSpec& spec : elem_specs) {
      weighted.push_back(WeightedInterval{spec.start, spec.end, 1u});
    }
  }

  if (weighted.size() <= 1u) {
    return exact_plan;
  }

  const size_t k = std::min(target_buckets, weighted.size());
  std::vector<size_t> selected_indices;
  selected_indices.reserve(k);

  if (weighted.size() <= target_buckets) {
    for (size_t i = 0; i < weighted.size(); ++i) {
      selected_indices.push_back(i);
    }
  } else {
    // Deterministic byte-weighted sampling without replacement using
    // Efraimidis-Spirakis (`score_i = log(u_i) / weight_i`), seeded strictly
    // by `(storage_id, estimated_total_bytes)`.
    std::mt19937_64 rng(0x517cc1b727220a95ULL ^
                        (static_cast<uint64_t>(storage_id) << 32) ^
                        estimated_total_bytes);
    std::uniform_real_distribution<double> unit_dist(1e-15, 1.0 - 1e-15);

    std::vector<std::pair<double, size_t>> scored;
    scored.reserve(weighted.size());
    for (size_t i = 0; i < weighted.size(); ++i) {
      const double u = unit_dist(rng);
      const double w = static_cast<double>(std::max<uint64_t>(1u, weighted[i].bytes));
      scored.emplace_back(std::log(u) / w, i);
    }

    std::partial_sort(
        scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k),
        scored.end(), [](const auto& lhs, const auto& rhs) {
          if (lhs.first != rhs.first) {
            return lhs.first > rhs.first;
          }
          return lhs.second < rhs.second;
        });

    for (size_t i = 0; i < k; ++i) {
      selected_indices.push_back(scored[i].second);
    }
    std::sort(selected_indices.begin(), selected_indices.end());
  }

  TableSamplePlan sampled_plan;
  sampled_plan.is_sampled = true;
  sampled_plan.estimated_total_bytes = estimated_total_bytes;
  sampled_plan.estimated_total_entries = estimated_total_entries;
  sampled_plan.ranges.reserve(selected_indices.size());

  uint64_t selected_bytes = 0u;
  for (size_t idx : selected_indices) {
    sampled_plan.ranges.emplace_back(std::move(weighted[idx].start),
                                     std::move(weighted[idx].end));
    selected_bytes += weighted[idx].bytes;
  }

  if (using_uniform_weights) {
    sampled_plan.estimated_sampling_fraction = std::clamp(
        static_cast<double>(selected_indices.size()) /
            static_cast<double>(weighted.size()),
        0.0, 1.0);
  } else {
    sampled_plan.estimated_sampling_fraction = std::clamp(
        static_cast<double>(selected_bytes) /
            static_cast<double>(std::max<uint64_t>(1u, estimated_total_bytes)),
        0.0, 1.0);
  }

  return sampled_plan;
}

}  // namespace rocksql
