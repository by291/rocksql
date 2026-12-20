#pragma once

// =============================================================================
// server/session_config.hpp — Transactional Session GUC & Txn-Char State
// =============================================================================
//
// Owns all mutable per-session configuration parameters (`SessionGucs`) and
// session-default transaction characteristics (`TxnCharacteristics`) together
// with their transactional savepoint/rollback snapshots:
//   - `gucs_.session`: persistent `SET` values surviving `COMMIT`.
//   - `gucs_.effective`: active values (`SET LOCAL` overrides ONLY `effective`;
//     `COMMIT` promotes `effective = session` while `ROLLBACK` restores the
//     pre-`BEGIN` `GucFrame` reverting BOTH `SET` and `SET LOCAL`).
//   - `savepoint_gucs_` / `savepoint_session_chars_`: stacks kept in lockstep
//     with `Transaction`'s savepoint stack so `ROLLBACK TO SAVEPOINT` unwinds
//     post-savepoint `SET` / `SET LOCAL` / `SET SESSION CHARACTERISTICS` while
//     `RELEASE SAVEPOINT` preserves them.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/sql_enums.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/timezone.hpp"
#include "optimizer/optimizer_context.hpp"
#include "runtime/spill_engine.hpp"

namespace rocksql {

// Plan caching policy controlling PostgreSQL-style Generic vs Custom plan
// selection for prepared statements (`SET plan_cache_mode = ...`).
enum class PlanCacheMode : uint8_t {
  AUTO = 0,
  FORCE_GENERIC_PLAN = 1,
  FORCE_CUSTOM_PLAN = 2,
};

// Mutable session GUC parameters managed transactionally across `BEGIN`,
// `SAVEPOINT`, `ROLLBACK TO SAVEPOINT`, `COMMIT`, and `ROLLBACK`.
// `optimizer` is the single source of truth for `work_mem`,
// `max_parallel_workers_per_gather`, `enable_*` toggles, and `CostParameters`.
struct SessionGucs {
  uint64_t statement_timeout_ms = 0;
  uint64_t idle_in_txn_timeout_ms = 0;
  uint64_t lock_timeout_ms = 0;
  // PostgreSQL-compatible slow-statement threshold in milliseconds (`-1` =
  // disabled, `0` = log every statement, `> 0` = log statements >= N ms).
  int64_t log_min_duration_statement_ms = -1;
  OptimizerConfig optimizer;
  std::string application_name;
  std::vector<std::string> search_path = {"$user", "public"};
  // Immutable snapshot kept in lockstep with `search_path` so
  // `Session::BuildExecContext` shares it into `QueryConfig::search_path` with
  // zero per-query vector allocation.
  std::shared_ptr<const std::vector<std::string>> search_path_snapshot =
      std::make_shared<const std::vector<std::string>>(
          std::vector<std::string>{"$user", "public"});
  PlanCacheMode plan_cache_mode = PlanCacheMode::AUTO;
  bool enable_aqe = true;
  bool enable_psp_cache = true;
  SpillCompressionCodec spill_compression = SpillCompressionCodec::LZ4;
  std::string timezone = "UTC";
  std::shared_ptr<const TimeZoneSpec> timezone_spec = UtcTimeZone();

  // Runtime HNSW vector search GUCs (`hnsw.*`). Intentionally kept outside
  // `OptimizerConfig` so `SET LOCAL hnsw.ef_search = ...` tunes execution
  // recall per query without invalidating compiled Generic Plans.
  uint32_t hnsw_ef_search = kDefaultHnswEfSearch;
  HnswIterativeScanMode hnsw_iterative_scan =
      HnswIterativeScanMode::RELAXED_ORDER;
  uint32_t hnsw_max_scan_tuples = kDefaultHnswMaxScanTuples;
  uint64_t hnsw_catchup_timeout_ms = kDefaultHnswCatchupTimeoutMs;
  uint32_t hnsw_rerank_factor = kDefaultHnswRerankFactor;

  // Runtime BM25 full-text & Trigram search GUCs (`bm25.catchup_timeout_ms`,
  // `trigram.catchup_timeout_ms`), kept outside `OptimizerConfig` so tuning
  // catch-up wait never invalidates plans.
  uint64_t bm25_catchup_timeout_ms = kDefaultBm25CatchupTimeoutMs;
  uint64_t trigram_catchup_timeout_ms = kDefaultTrigramCatchupTimeoutMs;

  // Runtime native CSR/CSC graph traversal & synchronization GUCs (`graph.*`).
  uint64_t graph_sync_wait_timeout_ms = kDefaultGraphSyncWaitTimeoutMs;
  uint32_t graph_max_hops = kDefaultGraphMaxHops;
  uint64_t graph_max_visited_nodes = kDefaultGraphMaxVisitedNodes;

  // Runtime native STR-Tree spatial index GUCs (`spatial.*`). Intentionally
  // kept outside `OptimizerConfig` so tuning catch-up / KNN batch size never
  // invalidates compiled Generic Plans.
  uint64_t spatial_catchup_timeout_ms = kDefaultSpatialCatchupTimeoutMs;
  uint32_t spatial_knn_batch_size = kDefaultSpatialKnnBatchSize;

  // Tiered cold-partition `S_patch` automatic re-compaction GUCs
  // (`rocksql.tiered_patch_compact_rows`,
  // `rocksql.tiered_patch_compact_bytes`).
  uint64_t tiered_patch_compact_rows = kDefaultTieredPatchCompactRows;
  uint64_t tiered_patch_compact_bytes = kDefaultTieredPatchCompactBytes;

  // Stage 2C `APPEND_ONLY` (`USING pax`) dual-path write, background `S_stage`
  // flush, and `L2_OLAP` compaction GUCs (`rocksql.pax_*`).
  uint64_t pax_direct_write_min_rows = kDefaultPaxDirectWriteMinRows;
  uint64_t pax_staging_flush_rows = kDefaultPaxStagingFlushRows;
  uint64_t pax_staging_flush_bytes = kDefaultPaxStagingFlushBytes;
  uint64_t pax_staging_flush_interval_ms = kDefaultPaxStagingFlushIntervalMs;
  uint64_t pax_compaction_min_segments = kDefaultPaxCompactionMinSegments;
  bool pax_enable_ts_codecs = kDefaultPaxEnableTsCodecs;

  // Guardrail capping synthetic bucket generation in `time_bucket_gapfill`
  // (`rocksql.max_gapfill_buckets`, `USERSET`).
  uint64_t max_gapfill_buckets = kDefaultMaxGapfillBuckets;

  // Stage 3C Continuous Aggregate background refresh cadence
  // (`rocksql.cagg_refresh_interval_ms`, `GLOBAL_ADMIN`).
  int64_t cagg_refresh_interval_ms = 0;

  // Low-latency KV WAL fsync durability override (`rocksql.kv_sync_wal`,
  // `USERSET`). Defaults to `DbConfig::kv_sync_wal.value_or(DbConfig::sync_wal)`.
  bool kv_sync_wal = true;

  [[nodiscard]] bool operator==(const SessionGucs& o) const {
    return statement_timeout_ms == o.statement_timeout_ms &&
           idle_in_txn_timeout_ms == o.idle_in_txn_timeout_ms &&
           lock_timeout_ms == o.lock_timeout_ms &&
           log_min_duration_statement_ms == o.log_min_duration_statement_ms &&
           optimizer == o.optimizer && application_name == o.application_name &&
           search_path == o.search_path &&
           plan_cache_mode == o.plan_cache_mode && enable_aqe == o.enable_aqe &&
           enable_psp_cache == o.enable_psp_cache &&
           spill_compression == o.spill_compression && timezone == o.timezone &&
           hnsw_ef_search == o.hnsw_ef_search &&
           hnsw_iterative_scan == o.hnsw_iterative_scan &&
           hnsw_max_scan_tuples == o.hnsw_max_scan_tuples &&
           hnsw_catchup_timeout_ms == o.hnsw_catchup_timeout_ms &&
           hnsw_rerank_factor == o.hnsw_rerank_factor &&
           bm25_catchup_timeout_ms == o.bm25_catchup_timeout_ms &&
           trigram_catchup_timeout_ms == o.trigram_catchup_timeout_ms &&
           graph_sync_wait_timeout_ms == o.graph_sync_wait_timeout_ms &&
           graph_max_hops == o.graph_max_hops &&
           graph_max_visited_nodes == o.graph_max_visited_nodes &&
           spatial_catchup_timeout_ms == o.spatial_catchup_timeout_ms &&
           spatial_knn_batch_size == o.spatial_knn_batch_size &&
           tiered_patch_compact_rows == o.tiered_patch_compact_rows &&
           tiered_patch_compact_bytes == o.tiered_patch_compact_bytes &&
           pax_direct_write_min_rows == o.pax_direct_write_min_rows &&
           pax_staging_flush_rows == o.pax_staging_flush_rows &&
           pax_staging_flush_bytes == o.pax_staging_flush_bytes &&
           pax_staging_flush_interval_ms == o.pax_staging_flush_interval_ms &&
           pax_compaction_min_segments == o.pax_compaction_min_segments &&
           pax_enable_ts_codecs == o.pax_enable_ts_codecs &&
           max_gapfill_buckets == o.max_gapfill_buckets &&
           cagg_refresh_interval_ms == o.cagg_refresh_interval_ms &&
           kv_sync_wal == o.kv_sync_wal;
  }
};

// Paired session-persistent and transaction-effective GUC snapshot.
struct GucFrame {
  SessionGucs session;
  SessionGucs effective;
};

// Transactional container for a session's GUCs and default transaction
// characteristics.
class SessionConfig {
 public:
  SessionConfig() = default;

  // Initializes the startup baseline (`reset_gucs_`) and active `gucs_` from
  // server-wide `DbConfig` defaults and connection startup parameters.
  void Initialize(const DbConfig* db_cfg, std::string startup_app_name,
                  std::string_view startup_timezone = {}) {
    SessionGucs base;
    base.application_name = std::move(startup_app_name);

    if (db_cfg != nullptr) {
      base.statement_timeout_ms = db_cfg->statement_timeout_ms;
      base.idle_in_txn_timeout_ms = db_cfg->idle_in_transaction_timeout_ms;
      base.lock_timeout_ms = db_cfg->lock_timeout_ms;
      base.log_min_duration_statement_ms =
          (db_cfg->slow_query_ms > 0)
              ? static_cast<int64_t>(
                    std::min<uint64_t>(db_cfg->slow_query_ms, kMaxPgTimeoutMs))
              : -1;
      base.optimizer.work_mem_bytes = db_cfg->work_mem_bytes;
      base.optimizer.max_parallel_workers =
          db_cfg->max_parallel_workers_per_gather;
      base.optimizer.toggles.enable_runtime_filter =
          db_cfg->enable_runtime_filter;
      base.spill_compression = db_cfg->default_spill_compression;
      base.tiered_patch_compact_rows = db_cfg->tiered_patch_compact_rows;
      base.tiered_patch_compact_bytes = db_cfg->tiered_patch_compact_bytes;
      base.pax_direct_write_min_rows = db_cfg->pax_direct_write_min_rows;
      base.pax_staging_flush_rows = db_cfg->pax_staging_flush_rows;
      base.pax_staging_flush_bytes = db_cfg->pax_staging_flush_bytes;
      base.pax_staging_flush_interval_ms =
          db_cfg->pax_staging_flush_interval_ms;
      base.pax_compaction_min_segments = db_cfg->pax_compaction_min_segments;
      base.pax_enable_ts_codecs = db_cfg->pax_enable_ts_codecs;
      base.max_gapfill_buckets = db_cfg->max_gapfill_buckets;
      base.cagg_refresh_interval_ms = db_cfg->cagg_refresh_interval_ms;
      base.kv_sync_wal = db_cfg->kv_sync_wal.value_or(db_cfg->sync_wal);
    }

    if (!startup_timezone.empty()) {
      if (auto tz_res = ResolveTimeZone(startup_timezone); tz_res.ok()) {
        base.timezone_spec = std::move(tz_res).value();
        base.timezone = base.timezone_spec->name();
      }
    }

    reset_gucs_ = base;
    gucs_.session = base;
    gucs_.effective = std::move(base);
  }

  // --- Accessors -----------------------------------------------------------

  [[nodiscard]] const SessionGucs& effective() const noexcept {
    return gucs_.effective;
  }
  [[nodiscard]] SessionGucs& mutable_effective() noexcept {
    return gucs_.effective;
  }

  [[nodiscard]] const SessionGucs& session() const noexcept {
    return gucs_.session;
  }
  [[nodiscard]] SessionGucs& mutable_session() noexcept {
    return gucs_.session;
  }

  [[nodiscard]] const SessionGucs& reset_baseline() const noexcept {
    return reset_gucs_;
  }

  [[nodiscard]] const TxnCharacteristics& default_txn_chars() const noexcept {
    return session_default_txn_chars_;
  }
  [[nodiscard]] TxnCharacteristics& mutable_default_txn_chars() noexcept {
    return session_default_txn_chars_;
  }

  // --- Transactional & Savepoint Lifecycle Hooks ---------------------------

  void OnBegin() {
    txn_saved_session_chars_ = session_default_txn_chars_;
    savepoint_session_chars_.clear();
    txn_saved_gucs_ = gucs_;
    savepoint_gucs_.clear();
  }

  void OnSavepoint() {
    savepoint_session_chars_.push_back(session_default_txn_chars_);
    savepoint_gucs_.push_back(gucs_);
  }

  void OnRollbackToSavepoint(size_t target_idx) {
    if (target_idx < savepoint_session_chars_.size()) {
      session_default_txn_chars_ = savepoint_session_chars_[target_idx];
      savepoint_session_chars_.resize(target_idx + 1);
    }
    if (target_idx < savepoint_gucs_.size()) {
      gucs_ = savepoint_gucs_[target_idx];
      savepoint_gucs_.resize(target_idx + 1);
    }
  }

  void OnReleaseSavepoint(size_t target_idx) {
    if (target_idx < savepoint_session_chars_.size()) {
      savepoint_session_chars_.resize(target_idx);
    }
    if (target_idx < savepoint_gucs_.size()) {
      savepoint_gucs_.resize(target_idx);
    }
  }

  void OnCommit() {
    gucs_.effective = gucs_.session;
    txn_saved_session_chars_.reset();
    savepoint_session_chars_.clear();
    txn_saved_gucs_.reset();
    savepoint_gucs_.clear();
  }

  void OnRollback() {
    if (txn_saved_session_chars_.has_value()) {
      session_default_txn_chars_ = *txn_saved_session_chars_;
      txn_saved_session_chars_.reset();
    }
    savepoint_session_chars_.clear();
    if (txn_saved_gucs_.has_value()) {
      gucs_ = *txn_saved_gucs_;
      txn_saved_gucs_.reset();
    }
    savepoint_gucs_.clear();
  }

  [[nodiscard]] size_t savepoint_depth() const noexcept {
    return savepoint_gucs_.size();
  }

  // Resets all session/effective GUCs to startup baseline and default txn
  // characteristics to `(REPEATABLE_READ, READ_WRITE, false)` (`RESET ALL`).
  void ResetAll() {
    gucs_.session = reset_gucs_;
    gucs_.effective = reset_gucs_;
    session_default_txn_chars_ = TxnCharacteristics{
        IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE,
        /*deferrable=*/false};
  }

 private:
  SessionGucs reset_gucs_;
  TxnCharacteristics session_default_txn_chars_;
  GucFrame gucs_;

  std::optional<TxnCharacteristics> txn_saved_session_chars_;
  std::vector<TxnCharacteristics> savepoint_session_chars_;
  std::optional<GucFrame> txn_saved_gucs_;
  std::vector<GucFrame> savepoint_gucs_;
};

// Shared log/display formatters for transaction characteristics.
namespace session_detail {

[[nodiscard]] inline std::string_view IsolationLevelName(
    IsolationLevel iso) noexcept {
  switch (iso) {
    case IsolationLevel::REPEATABLE_READ:
      return "repeatable_read";
    case IsolationLevel::READ_COMMITTED:
      return "read_committed";
    case IsolationLevel::SERIALIZABLE:
      return "serializable";
  }
  return "unknown";
}

[[nodiscard]] inline std::string_view AccessModeName(AccessMode mode) noexcept {
  switch (mode) {
    case AccessMode::READ_WRITE:
      return "read_write";
    case AccessMode::READ_ONLY:
      return "read_only";
  }
  return "unknown";
}

}  // namespace session_detail

}  // namespace rocksql
