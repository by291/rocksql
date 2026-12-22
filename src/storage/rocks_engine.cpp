// =============================================================================
// storage/rocks_engine.cpp — RocksDB Engine Lifecycle, Telemetry & Compaction
// =============================================================================
//
// Implements:
//   - RocksDB diagnostics bridge (`TeeRocksLogger`, `RocksEventListener`).
//   - White-box test handle inspector (`RocksEngineTestAccess`).
//   - 4-CF UDT `RocksEngine::Open` initialization, cache/WriteBuffer telemetry,
//     watermark advancement (`AdvanceFullHistoryTsLow`), and compaction.
// =============================================================================

#include "storage/rocks_engine.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <rocksdb/advanced_cache.h>
#include <rocksdb/cache.h>
#include <rocksdb/compaction_filter.h>
#include <rocksdb/comparator.h>
#include <rocksdb/convenience.h>
#include <rocksdb/db.h>
#include <rocksdb/env.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/listener.h>
#include <rocksdb/options.h>
#include <rocksdb/rate_limiter.h>
#include <rocksdb/slice.h>
#include <rocksdb/slice_transform.h>
#include <rocksdb/statistics.h>
#include <rocksdb/table.h>
#include <rocksdb/write_buffer_manager.h>

#include "common/base/binary_codec.hpp"
#include "common/base/config.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "storage/key_codec.hpp"
#include "storage/kv_codec.hpp"
#include "storage/rocks_engine_internal.hpp"
#include "storage/rocks_engine_test_access.hpp"

namespace rocksql {
namespace {

constexpr size_t kCfDataBlockSizeBytes = 16u * 1024u;
constexpr size_t kCfIndexBlockSizeBytes = 4u * 1024u;

// -----------------------------------------------------------------------------
// `cf_kv` Prefix Extractor & Native TTL CompactionFilter
// -----------------------------------------------------------------------------

// Variable-length RocksDB SliceTransform extracting `[4B ns_len_be][ns][0x00]`
// from every `cf_kv` key so prefix blooms accelerate namespace scans while
// whole-key blooms accelerate `Get`/`MultiGet`.
class KvNamespacePrefixTransform final : public rocksdb::SliceTransform {
 public:
  const char* Name() const override {
    return "rocksql.KvNamespacePrefixTransform";
  }

  rocksdb::Slice Transform(const rocksdb::Slice& key) const override {
    const size_t prefix_len = kv_codec::ExtractKvNamespacePrefixLen(
        std::string_view(key.data(), key.size()));
    return (prefix_len > 0u) ? rocksdb::Slice(key.data(), prefix_len) : key;
  }

  bool InDomain(const rocksdb::Slice& key) const override {
    return kv_codec::ExtractKvNamespacePrefixLen(
               std::string_view(key.data(), key.size())) > 0u;
  }

  bool SameResultWhenAppended(const rocksdb::Slice& prefix) const override {
    return InDomain(prefix);
  }
};

// Per-compaction-job TTL filter that drops expired `cf_kv` records (`expire_at_us
// > 0 && compaction_now_us >= expire_at_us`) with zero per-key clock syscalls.
class KvTtlCompactionFilter final : public rocksdb::CompactionFilter {
 public:
  KvTtlCompactionFilter(
      int64_t compaction_now_us,
      std::shared_ptr<std::atomic<uint64_t>> compacted_counter) noexcept
      : compaction_now_us_(compaction_now_us),
        compacted_counter_(std::move(compacted_counter)) {}

  const char* Name() const override { return "rocksql.KvTtlCompactionFilter"; }

  Decision FilterV2(int /*level*/, const rocksdb::Slice& /*key*/,
                    ValueType value_type, const rocksdb::Slice& existing_value,
                    std::string* /*new_value*/,
                    std::string* /*skip_until*/) const override {
    if (value_type != ValueType::kValue) {
      return Decision::kKeep;
    }
    if (kv_codec::IsKvValueExpired(
            std::string_view(existing_value.data(), existing_value.size()),
            compaction_now_us_)) {
      if (compacted_counter_ != nullptr) {
        compacted_counter_->fetch_add(1u, std::memory_order_relaxed);
      }
      return Decision::kRemove;
    }
    return Decision::kKeep;
  }

 private:
  int64_t compaction_now_us_ = 0;
  std::shared_ptr<std::atomic<uint64_t>> compacted_counter_;
};

// Factory attached to `cf_kv_options.compaction_filter_factory`. Snapshots the
// clock once per compaction job; holds shared ownership of `KvClockHolder` and
// the compaction counter so background RocksDB threads never dangle on close.
class KvTtlCompactionFilterFactory final
    : public rocksdb::CompactionFilterFactory {
 public:
  KvTtlCompactionFilterFactory(
      std::shared_ptr<KvClockHolder> clock,
      std::shared_ptr<std::atomic<uint64_t>> compacted_counter) noexcept
      : clock_(std::move(clock)),
        compacted_counter_(std::move(compacted_counter)) {}

  const char* Name() const override {
    return "rocksql.KvTtlCompactionFilterFactory";
  }

  std::unique_ptr<rocksdb::CompactionFilter> CreateCompactionFilter(
      const rocksdb::CompactionFilter::Context& /*context*/) override {
    const int64_t now_us = (clock_ != nullptr) ? clock_->NowUnixUs() : 0;
    return std::make_unique<KvTtlCompactionFilter>(now_us, compacted_counter_);
  }

 private:
  std::shared_ptr<KvClockHolder> clock_;
  std::shared_ptr<std::atomic<uint64_t>> compacted_counter_;
};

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
      } catch (...) {}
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

  void OnStallConditionsChanged(const rocksdb::WriteStallInfo& info) override {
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
  return (engine != nullptr && engine->impl_ != nullptr) ? engine->impl_->cf_sys
                                                         : nullptr;
}

rocksdb::ColumnFamilyHandle* RocksEngineTestAccess::CfBlob(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr && engine->impl_ != nullptr)
             ? engine->impl_->cf_blob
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
  return (engine != nullptr) ? engine->cache_bypass_multiget_calls_.load(
                                   std::memory_order_relaxed)
                             : 0u;
}

uint64_t RocksEngineTestAccess::BypassCacheIteratorCalls(
    const RocksEngine* engine) noexcept {
  return (engine != nullptr) ? engine->cache_bypass_iterator_calls_.load(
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
  const rocksdb::Status st =
      engine->impl_->db->GetFullHistoryTsLow(cf, &ts_buf);
  if (!st.ok()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngineTestAccess::GetSingleCfFullHistoryTsLow(" +
                             std::string(cf_name) +
                             ") failed: " + st.ToString());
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
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Failed to create RocksDB data directory '" +
                             data_dir + "': " + ec.message());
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
    eff_bg_jobs =
        std::clamp<uint32_t>(eff_bg_jobs, 1u, kMaxRocksDbBackgroundJobs);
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

  // Distinguish fresh directories from existing RocksDB databases strictly via
  // the `CURRENT` manifest pointer BEFORE `create_directories` / `DB::Open`.
  // Existing directories disable `create_missing_column_families` so pre-0.2.0
  // layouts missing `cf_blob` or `cf_kv` fail fast without silent auto-creation.
  std::error_code exists_ec;
  const bool db_existed_before_open = std::filesystem::exists(
      std::filesystem::path(data_dir) / "CURRENT", exists_ec);
  if (exists_ec) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RocksEngine::Open: failed to inspect '" + data_dir +
                             "/CURRENT': " + exists_ec.message());
  }

  rocksdb::DBOptions db_options;
  db_options.create_if_missing = true;
  db_options.create_missing_column_families = !db_existed_before_open;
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
        /*fairness=*/10, rocksdb::RateLimiter::Mode::kWritesOnly,
        /*auto_tuned=*/true));
  }

  constexpr uint64_t kOneMiB = 1ULL << 20;
  constexpr uint64_t kFourMiB = 4ULL << 20;
  constexpr uint64_t kSixtyFourMiB = 64ULL << 20;
  const size_t sys_meta_wbs = static_cast<size_t>(
      std::clamp<uint64_t>(eff_write_buffer_bytes / 16u, kOneMiB, kFourMiB));
  const size_t data_index_wbs = static_cast<size_t>(std::clamp<uint64_t>(
      eff_write_buffer_bytes / 4u, kFourMiB, kSixtyFourMiB));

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

  // `cf_blob` (out-of-line TOAST values, `0x04` prefix, Integrated BlobDB):
  //   - Standard non-UDT `BytewiseComparator()`: every `blob_id` is globally
  //     unique and immutable (never overwritten), and MVCC snapshot retention
  //     for replaced/deleted blobs is enforced atomically via `cf_sys`
  //     `"blob_gc:<retire_ts_BE><blob_key>"` deferral reclaimed strictly after
  //     `retire_ts <= safe_gc_ts`. Keeping `cf_blob` non-UDT guarantees full
  //     compatibility with RocksDB Integrated BlobDB (where UDT bottommost
  //     timestamp-zeroing on `IncreaseFullHistoryTsLow` otherwise triggers
  //     `Key mismatch when reading blob` against immutable `.blob` records).
  //   - 9-byte fixed prefix extractor (`[0x04][storage_id:4B][col_id:4B]`) +
  //     10-bit Whole-Key Full Bloom Filter + 4 KiB index SST blocks (all-level
  //     LZ4 for compact BlobDB pointer SSTs).
  //   - RocksDB Integrated BlobDB (`enable_blob_files = true`,
  //     `min_blob_size = 1024`, `blob_compression_type = kNoCompression` so
  //     per-table `ToastCodec` LZ4/ZSTD never double-compresses,
  //     `blob_cache = nullptr` to keep hot `cf_data` blocks in shared LRU).
  const uint64_t eff_blob_file_size =
      (opts.blob_file_size_bytes == 0)
          ? kDefaultBlobFileSizeBytes
          : std::clamp(opts.blob_file_size_bytes, kMinBlobFileSizeBytes,
                       kMaxBlobFileSizeBytes);

  rocksdb::ColumnFamilyOptions cf_blob_options;
  cf_blob_options.num_levels = 7;
  cf_blob_options.compression = rocksdb::kLZ4Compression;
  cf_blob_options.bottommost_compression = rocksdb::kLZ4Compression;
  cf_blob_options.write_buffer_size = data_index_wbs;
  cf_blob_options.max_write_buffer_number = 4;
  cf_blob_options.prefix_extractor.reset(
      rocksdb::NewFixedPrefixTransform(Impl::kBlobPrefixBytes));
  configure_active_table_factory(&cf_blob_options, kCfIndexBlockSizeBytes, 10);
  cf_blob_options.enable_blob_files = true;
  cf_blob_options.min_blob_size = 1024u;
  cf_blob_options.blob_file_size = eff_blob_file_size;
  cf_blob_options.blob_compression_type = rocksdb::kNoCompression;
  cf_blob_options.blob_cache = nullptr;
  cf_blob_options.enable_blob_garbage_collection = true;
  cf_blob_options.blob_garbage_collection_age_cutoff = 0.25;
  cf_blob_options.blob_garbage_collection_force_threshold = 0.50;
  cf_blob_options.enable_blob_direct_write = false;

  // `cf_kv` (non-UDT low-latency KV column family):
  //   - 4 KiB blocks + 14-bit Whole-Key Full Bloom Filter
  //     (`optimize_filters_for_hits = false` so bottommost negative lookups
  //     still enjoy ~99.9% Bloom filtering).
  //   - Variable-length namespace prefix extractor (`KvNamespacePrefixTransform`)
  //     for prefix-bloom-accelerated namespace scans.
  //   - All-level LZ4 compression + `KvTtlCompactionFilterFactory` for zero-cost
  //     background expiration reclamation.
  auto kv_clock = std::make_shared<KvClockHolder>();
  auto kv_ttl_compacted_keys = std::make_shared<std::atomic<uint64_t>>(0u);

  rocksdb::ColumnFamilyOptions cf_kv_options;
  cf_kv_options.num_levels = 7;
  cf_kv_options.compression = rocksdb::kLZ4Compression;
  cf_kv_options.bottommost_compression = rocksdb::kLZ4Compression;
  cf_kv_options.write_buffer_size = data_index_wbs;
  cf_kv_options.max_write_buffer_number = 4;
  cf_kv_options.prefix_extractor =
      std::make_shared<KvNamespacePrefixTransform>();
  cf_kv_options.compaction_filter_factory =
      std::make_shared<KvTtlCompactionFilterFactory>(kv_clock,
                                                     kv_ttl_compacted_keys);
  configure_active_table_factory(&cf_kv_options, kCfIndexBlockSizeBytes, 14);

  const std::vector<rocksdb::ColumnFamilyDescriptor> descriptors = {
      {rocksdb::kDefaultColumnFamilyName, cf_default_options},
      {kCfMetaName, cf_meta_options},
      {kCfDataName, cf_data_options},
      {kCfIndexName, cf_index_options},
      {kCfSysName, cf_sys_options},
      {kCfBlobName, cf_blob_options},
      {kCfKvName, cf_kv_options},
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
  rocksdb::ColumnFamilyHandle* cf_blob = handles[5];
  rocksdb::ColumnFamilyHandle* cf_kv = handles[6];

  // Reject pre-0.2.0 or mismatched on-disk formats before any metadata or
  // `full_history_ts_low` mutation runs against an existing database.
  if (db_existed_before_open) {
    std::string format_version;
    const rocksdb::Status ver_st =
        db->Get(rocksdb::ReadOptions(), cf_sys,
                rocksdb::Slice(kSysFormatVersionKey.data(),
                               kSysFormatVersionKey.size()),
                &format_version);
    if (!ver_st.ok() && !ver_st.IsNotFound()) {
      cleanup_handles();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::Open: failed to read meta:format_version: " +
              ver_st.ToString());
    }
    if (ver_st.IsNotFound()) {
      cleanup_handles();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Incompatible pre-0.2.0 on-disk format: RockSQL 0.2.0 requires "
          "format version 2 (fresh data directory)");
    }
    if (format_version != kCurrentOnDiskFormatVersion) {
      cleanup_handles();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Incompatible on-disk format version '" + format_version +
              "': RockSQL 0.2.0 requires format version 2 (fresh data "
              "directory)");
    }
  }

  // Recover MANIFEST-persisted `full_history_ts_low` across all three UDT
  // column families (`cf_data`, `cf_index`, `cf_meta`) and harmonize any
  // lagging CF after a mid-advancement crash.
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
    return Status::Error(SqlState::INTERNAL_ERROR,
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

  // Initialize the crash-safe monotonic `BlobId` lease allocator from `cf_sys`
  // and durably advance the lease ceiling before returning so any subsequent
  // `SIGKILL` can never reuse a previously issued `blob_id`.
  //
  // On a fresh database, `meta:format_version = "2"` and the initial
  // `blob_id:next_lease` are written together in a single `WriteBatch` so a
  // crash can never leave `CURRENT` on disk without its format marker.
  uint64_t blob_lease_base = 1u;
  {
    if (db_existed_before_open) {
      std::string lease_val;
      const rocksdb::Status lease_get_st =
          db->Get(rocksdb::ReadOptions(), cf_sys,
                  rocksdb::Slice(Impl::kSysBlobIdLeaseKey.data(),
                                 Impl::kSysBlobIdLeaseKey.size()),
                  &lease_val);
      if (lease_get_st.ok()) {
        if (lease_val.size() != sizeof(uint64_t)) {
          cleanup_handles();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "RocksEngine::Open: corrupt blob_id:next_lease payload length");
        }
        blob_lease_base =
            std::max<uint64_t>(1u, binary_codec::DecodeU64Le(lease_val.data()));
      } else if (!lease_get_st.IsNotFound()) {
        cleanup_handles();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "RocksEngine::Open: failed to read blob_id:next_lease: " +
                lease_get_st.ToString());
      }
    }

    const uint64_t new_lease_end = blob_lease_base + Impl::kBlobIdLeaseStride;
    char lease_buf[sizeof(uint64_t)];
    binary_codec::EncodeU64Le(new_lease_end, lease_buf);
    rocksdb::WriteOptions lease_wopts;
    lease_wopts.sync = opts.sync_wal;
    lease_wopts.disableWAL = false;

    rocksdb::WriteBatch init_batch;
    if (!db_existed_before_open) {
      init_batch.Put(cf_sys,
                     rocksdb::Slice(kSysFormatVersionKey.data(),
                                    kSysFormatVersionKey.size()),
                     rocksdb::Slice(kCurrentOnDiskFormatVersion.data(),
                                    kCurrentOnDiskFormatVersion.size()));
    }
    init_batch.Put(cf_sys,
                   rocksdb::Slice(Impl::kSysBlobIdLeaseKey.data(),
                                  Impl::kSysBlobIdLeaseKey.size()),
                   rocksdb::Slice(lease_buf, sizeof(lease_buf)));
    const rocksdb::Status init_st = db->Write(lease_wopts, &init_batch);
    if (!init_st.ok()) {
      cleanup_handles();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::Open: failed to persist initial sys metadata: " +
              init_st.ToString());
    }
  }

  auto impl = std::make_unique<Impl>();
  impl->block_cache = std::move(block_cache);
  impl->write_buffer_manager = std::move(write_buffer_manager);
  impl->statistics = std::move(statistics);
  impl->kv_clock = std::move(kv_clock);
  impl->kv_ttl_compacted_keys = std::move(kv_ttl_compacted_keys);
  impl->db = std::move(db);
  impl->cf_default = cf_default;
  impl->cf_meta = cf_meta;
  impl->cf_data = cf_data;
  impl->cf_index = cf_index;
  impl->cf_sys = cf_sys;
  impl->cf_blob = cf_blob;
  impl->cf_kv = cf_kv;
  impl->sync_wal = opts.sync_wal;
  impl->next_blob_id.store(blob_lease_base, std::memory_order_relaxed);
  impl->leased_blob_id_end.store(blob_lease_base + Impl::kBlobIdLeaseStride,
                                 std::memory_order_release);

  const double elapsed_ms = std::chrono::duration<double, std::milli>(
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
       {impl_->cf_data, impl_->cf_index, impl_->cf_meta, impl_->cf_blob,
        impl_->cf_sys, impl_->cf_kv}) {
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
    if (impl_->db->GetIntProperty(cf, rocksdb::DB::Properties::kIsWriteStopped,
                                  &val) &&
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

  // Force BlobDB GC across all blob files during manual `CompactData` so
  // `VACUUM` reliably reclaims dead `.blob` files even when a DB has < 4 files.
  rocksdb::CompactRangeOptions blob_compact_opts = compact_opts;
  blob_compact_opts.blob_garbage_collection_policy =
      rocksdb::BlobGarbageCollectionPolicy::kForce;
  blob_compact_opts.blob_garbage_collection_age_cutoff = 1.0;

  const std::pair<rocksdb::ColumnFamilyHandle*, const char*> cfs[] = {
      {impl_->cf_data, kCfDataName},
      {impl_->cf_index, kCfIndexName},
      {impl_->cf_meta, kCfMetaName},
      {impl_->cf_blob, kCfBlobName},
  };
  for (const auto& [cf, cf_name] : cfs) {
    const rocksdb::CompactRangeOptions& eff_opts =
        (cf == impl_->cf_blob) ? blob_compact_opts : compact_opts;
    if (Status st = impl_->CompactCfRange(eff_opts, cf, cf_name, nullptr,
                                          nullptr, "CompactData", canceled);
        !st.ok()) {
      return st;
    }
  }

  manual_full_compactions_.fetch_add(1, std::memory_order_acq_rel);
  return Status::Ok();
}

Status RocksEngine::CompactKv(std::atomic<bool>* canceled) {
  std::lock_guard<std::mutex> lock(compact_mu_);

  if (canceled != nullptr && canceled->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "RocksDB CompactKv canceled");
  }
  if (impl_ == nullptr || impl_->db == nullptr || impl_->cf_kv == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "RocksEngine::CompactKv called on uninitialized engine");
  }

  // Force bottommost compaction so `KvTtlCompactionFilter` runs even on
  // Put-only bottommost SSTs and physically reclaims expired TTL keys as well
  // as `DeleteRange` tombstones.
  rocksdb::CompactRangeOptions compact_opts;
  compact_opts.exclusive_manual_compaction = false;
  compact_opts.bottommost_level_compaction =
      rocksdb::BottommostLevelCompaction::kForce;
  compact_opts.max_subcompactions = 4;
  compact_opts.canceled = canceled;

  return impl_->CompactCfRange(compact_opts, impl_->cf_kv, kCfKvName, nullptr,
                               nullptr, "CompactKv", canceled);
}

void RocksEngine::SetKvClockForTest(std::function<int64_t()> clock_fn) {
  if (impl_ != nullptr && impl_->kv_clock != nullptr) {
    impl_->kv_clock->SetCustomClock(std::move(clock_fn));
  }
}

int64_t RocksEngine::NowKvUnixUs() const noexcept {
  if (impl_ != nullptr && impl_->kv_clock != nullptr) {
    return impl_->kv_clock->NowUnixUs();
  }
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
}

KvCfStorageStats RocksEngine::GetKvCfStats() const noexcept {
  KvCfStorageStats out;
  if (impl_ == nullptr) {
    return out;
  }
  if (impl_->kv_ttl_compacted_keys != nullptr) {
    out.ttl_compacted_keys =
        impl_->kv_ttl_compacted_keys->load(std::memory_order_relaxed);
  }
  if (impl_->db == nullptr || impl_->cf_kv == nullptr) {
    return out;
  }

  uint64_t val = 0;
  if (impl_->db->GetIntProperty(
          impl_->cf_kv, rocksdb::DB::Properties::kEstimateNumKeys, &val)) {
    out.estimated_keys = val;
  }
  if (impl_->db->GetIntProperty(
          impl_->cf_kv, rocksdb::DB::Properties::kTotalSstFilesSize, &val)) {
    out.sst_bytes = val;
  }
  if (impl_->db->GetIntProperty(
          impl_->cf_kv, rocksdb::DB::Properties::kCurSizeAllMemTables, &val)) {
    out.memtable_bytes = val;
  }
  return out;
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

  rocksdb::CompactRangeOptions blob_compact_opts = compact_opts;
  blob_compact_opts.blob_garbage_collection_policy =
      rocksdb::BlobGarbageCollectionPolicy::kForce;
  blob_compact_opts.blob_garbage_collection_age_cutoff = 1.0;

  for (const auto& [start, end] : ranges) {
    if (start.empty() && end.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "RocksEngine::CompactKeyRanges received unbounded empty range");
    }
    if (!end.empty() && start >= end) {
      continue;
    }

    // Route strictly via `start` when non-empty so `EncodeMetaPrefixUpperBound`
    // (`"\x04"`) passed as an exclusive `end` bound can never misroute a
    // `cf_meta` range onto `cf_blob`.
    std::pair<rocksdb::ColumnFamilyHandle*, const char*> cf_and_name;
    if (!start.empty()) {
      cf_and_name = impl_->DataCfAndNameForKey(start);
    } else if (end == KeyCodec::EncodeMetaPrefixUpperBound()) {
      cf_and_name = {impl_->cf_meta, kCfMetaName};
    } else {
      cf_and_name = impl_->DataCfAndNameForKey(end);
    }
    const auto [cf, cf_name] = cf_and_name;

    const rocksdb::Slice start_slice(start.data(), start.size());
    const rocksdb::Slice end_slice(end.data(), end.size());
    const rocksdb::Slice* begin_ptr = start.empty() ? nullptr : &start_slice;
    const rocksdb::Slice* end_ptr = end.empty() ? nullptr : &end_slice;
    const rocksdb::CompactRangeOptions& eff_opts =
        (cf == impl_->cf_blob) ? blob_compact_opts : compact_opts;

    if (Status st =
            impl_->CompactCfRange(eff_opts, cf, cf_name, begin_ptr, end_ptr,
                                  "CompactKeyRanges", canceled);
        !st.ok()) {
      return st;
    }
    targeted_range_compactions_.fetch_add(1, std::memory_order_acq_rel);
  }

  return Status::Ok();
}

}  // namespace rocksql
