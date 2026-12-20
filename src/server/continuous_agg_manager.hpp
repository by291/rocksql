#pragma once

// =============================================================================
// server/continuous_agg_manager.hpp — Incremental Continuous Aggregate Engine
// =============================================================================
//
// Owns all runtime refresh, backfill, background polling, and telemetry logic
// for Stage 3C Incremental Continuous Aggregates (`CREATE MATERIALIZED VIEW ...
// WITH (continuous = on, ...)`):
//   - `RefreshIncremental`: chunked `REPEATABLE READ` dirty-bucket + forward
//     watermark refresh driven by `cf_sys["cagg_dirty:<mv_id>:<commit_ts>"]`
//     and clamped against persisted raw-TTL (`cf_sys["ttl_dropped_upper:*"]`)
//     and backing-table retention cutoffs.
//   - `RefreshWithNoData`: atomic truncation of `pg_rocksql_internal.__cagg_*`
//     backing partitions, watermark reset, and dirty-marker cleanup.
//   - `RefreshWindow`: `CaggRefreshProvider` implementation backing the SQL
//     built-in `rocksql_refresh_continuous_aggregate(mv, start, finish)`.
//   - `RunBackgroundRefreshPass`: periodic background refresh tick scheduled
//     by `ResourceScheduler` at `WorkloadTier::L2_OLAP`.
//   - `GetContinuousAggStats`: footer-only + `cf_sys` prefix-count telemetry
//     backing `pg_catalog.rocksql_continuous_aggregates` (zero data-page I/O).
//
// Header Fan-In Hygiene:
//   Forward-declares `Database`, `SessionActivity`, and `Transaction` (never
//   includes `txn/txn.hpp` or `rocks_engine.hpp`) so including this header
//   from `database.hpp` or `session.cpp` keeps header fan-in strictly bounded.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/base/status.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "common/types/value.hpp"
#include "function/cagg_refresh_provider.hpp"

namespace rocksql {

class Database;
class SessionActivity;
class Transaction;

// Cumulative per-pass counters returned by `RunBackgroundRefreshPass` and
// `Database::RunCaggRefreshNow`.
struct CaggRefreshStats {
  uint64_t matviews_checked = 0;
  uint64_t matviews_refreshed = 0;
  uint64_t matviews_skipped_busy = 0;
  uint64_t matviews_skipped_interval = 0;
  uint64_t chunks_executed = 0;
  uint64_t buckets_refreshed = 0;
  uint64_t errors = 0;
};

class ContinuousAggManager final : public CaggRefreshProvider {
 public:
  explicit ContinuousAggManager(Database* db) noexcept;
  ~ContinuousAggManager() override = default;

  ContinuousAggManager(const ContinuousAggManager&) = delete;
  ContinuousAggManager& operator=(const ContinuousAggManager&) = delete;
  ContinuousAggManager(ContinuousAggManager&&) = delete;
  ContinuousAggManager& operator=(ContinuousAggManager&&) = delete;

  // Executes an incremental dirty-bucket + watermark-advancing refresh for
  // Continuous Aggregate `schema.mv_name`.
  //
  // When `is_manual_refresh == true` (explicit `REFRESH MATERIALIZED VIEW` or
  // initial `CREATE MATERIALIZED VIEW ... WITH DATA`), respects `refresh_lag`
  // relative to `max(now, source_max_ts)` (and includes the latest bucket when
  // `refresh_lag == 0`). When `is_manual_refresh == false` (background tick),
  // skips immediately if another refresh is active on the same MV.
  //
  // Returns the number of materialized buckets refreshed (`INT8`).
  [[nodiscard]] Result<int64_t> RefreshIncremental(
      std::string_view schema, std::string_view mv_name,
      bool is_manual_refresh = true, SessionActivity* activity = nullptr,
      uint64_t lock_timeout_ms = 0, uint32_t session_pid = 0,
      const std::atomic<bool>* stop_flag = nullptr);

  // Executes `REFRESH MATERIALIZED VIEW mv WITH NO DATA`: atomically wipes
  // all backing child partitions, resets `is_populated = false` and
  // `has_materialized_watermark = false`, and clears covered `cagg_dirty:*`
  // keys.
  [[nodiscard]] Status RefreshWithNoData(std::string_view schema,
                                         std::string_view mv_name,
                                         SessionActivity* activity = nullptr,
                                         uint64_t lock_timeout_ms = 0,
                                         uint32_t session_pid = 0);

  // `CaggRefreshProvider` override implementing
  // `rocksql_refresh_continuous_aggregate(mv_name, start, finish)`.
  [[nodiscard]] Result<int64_t> RefreshWindow(
      std::string_view mv_name, std::span<const std::string> search_path,
      const std::optional<Value>& window_start,
      const std::optional<Value>& window_end, bool in_explicit_txn,
      bool is_read_only_txn, bool is_parallel_worker,
      uint64_t outer_txn_id) override;

  // Executes one periodic background refresh sweep across all Continuous
  // Aggregates whose `refresh_interval_ms > 0` and whose elapsed time since
  // `last_refresh_wall_us` meets or exceeds `refresh_interval_ms`.
  // When `ignore_interval == true` (manual `Database::RunCaggRefreshNow()`),
  // forces a refresh check on every Continuous Aggregate with
  // `refresh_interval_ms > 0` regardless of wall-clock cadence.
  [[nodiscard]] CaggRefreshStats RunBackgroundRefreshPass(
      const std::atomic<bool>* stop_flag = nullptr,
      bool ignore_interval = false);

  // Produces live footer-only + `cf_sys` prefix-count telemetry rows for
  // `pg_catalog.rocksql_continuous_aggregates`.
  [[nodiscard]] std::vector<ContinuousAggTelemetryRow> GetContinuousAggStats()
      const;

 private:
  [[nodiscard]] std::shared_ptr<std::mutex> GetPerMvMutex(uint32_t matview_id);

  Database* db_ = nullptr;
  mutable std::mutex mv_locks_mu_;
  std::unordered_map<uint32_t, std::shared_ptr<std::mutex>> mv_locks_;
};

}  // namespace rocksql
