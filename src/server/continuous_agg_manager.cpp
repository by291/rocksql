// =============================================================================
// server/continuous_agg_manager.cpp — Incremental Continuous Aggregate Engine
// =============================================================================
//
// Implements `ContinuousAggManager`:
//   - Bucket-grid alignment & stepping via `time_bucket_math` (supporting
//     `TIMESTAMP`, `TIMESTAMPTZ` with IANA/DST timezones, calendar months,
//     custom `origin`/`offset`, and `INT8` buckets).
//   - Crash-safe dirty-bucket scanning over `cf_sys["cagg_dirty:<mv_id>:*"]`
//     combined with persisted raw-TTL clamping (`cf_sys["ttl_dropped_upper:*"]`)
//     and backing-table retention cutoffs.
//   - Chunked `REPEATABLE READ` refresh execution (`<= 24` buckets per chunk
//     with sparse empty-gap skipping), acquiring canonical MDL strictly BEFORE
//     `TxnManager::Begin()` so OLTP DML on `source_table` never stalls and
//     `SIGKILL` mid-refresh always recovers cleanly.
//   - `RefreshWithNoData`, `RefreshWindow` (`CaggRefreshProvider`),
//     `RunBackgroundRefreshPass`, and `GetContinuousAggStats`.
// =============================================================================

#include "server/continuous_agg_manager.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "common/base/sql_ident.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/time_bucket_math.hpp"
#include "common/types/timezone.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/metadata_lock_planner.hpp"
#include "server/partition_lifecycle_manager.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

constexpr int64_t kMaxBucketsPerChunk = 24;
constexpr int64_t kDstPadUsecs = 26LL * 3600LL * 1'000'000LL;

struct ScopedAutoTxnAbort {
  TxnManager* mgr = nullptr;
  std::unique_ptr<Transaction> txn;

  ~ScopedAutoTxnAbort() noexcept {
    if (mgr != nullptr && txn != nullptr) {
      mgr->Abort(txn.get());
    }
  }
};

struct DirtyMarkerRecord {
  std::string sys_key;
  uint64_t commit_ts = 0;
  int64_t min_ts = 0;
  int64_t max_ts = 0;
  bool full_resync = false;

  // Aligned half-open bucket interval `[bucket_lo, bucket_hi)` when
  // `!full_resync`.
  int64_t bucket_lo = 0;
  int64_t bucket_hi = 0;
  bool fully_within_target = false;
  bool below_cutoff_only = false;
};

struct BucketInterval {
  int64_t lo = 0;  // Inclusive bucket start.
  int64_t hi = 0;  // Exclusive bucket end (start of next bucket).
};

int64_t SaturatedSub(int64_t a, int64_t b) noexcept {
  if (b > 0 && a < std::numeric_limits<int64_t>::min() + b) {
    return std::numeric_limits<int64_t>::min();
  }
  if (b < 0 && a > std::numeric_limits<int64_t>::max() + b) {
    return std::numeric_limits<int64_t>::max();
  }
  return a - b;
}

int64_t SaturatedAdd(int64_t a, int64_t b) noexcept {
  if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
    return std::numeric_limits<int64_t>::max();
  }
  if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
    return std::numeric_limits<int64_t>::min();
  }
  return a + b;
}

std::optional<int64_t> ExtractTypedBucketInt64(const Value& v,
                                               TypeId expected) noexcept {
  if (v.IsNull() || v.Type().id != expected) {
    return std::nullopt;
  }
  switch (expected) {
    case TypeId::TIMESTAMP:
      return v.GetTimestamp();
    case TypeId::TIMESTAMPTZ:
      return v.GetTimestampTz();
    case TypeId::INT8:
      return v.GetInt8();
    default:
      return std::nullopt;
  }
}

Value MakeTypedBucketValue(int64_t raw, TypeId type_id) noexcept {
  switch (type_id) {
    case TypeId::TIMESTAMP:
      return Value::MakeTimestamp(raw);
    case TypeId::TIMESTAMPTZ:
      return Value::MakeTimestampTz(raw);
    case TypeId::INT8:
      return Value::MakeInt8(raw);
    default:
      return Value::Null();
  }
}

uint8_t TypeIdToTtlTag(TypeId type_id) noexcept {
  switch (type_id) {
    case TypeId::TIMESTAMP:
      return 0;
    case TypeId::TIMESTAMPTZ:
      return 1;
    case TypeId::INT8:
      return 2;
    default:
      return 255;
  }
}

// Unified bucket-grid arithmetic wrapper around `time_bucket_math` handling
// `TIMESTAMP`, `TIMESTAMPTZ` (including DST IANA timezones), calendar months,
// custom `origin`/`offset`, and `INT8` buckets.
struct BucketGridHelper {
  bool is_integer = false;
  TypeId ts_type_id = TypeId::INVALID;
  int64_t int_stride = 0;
  int64_t int_offset = 0;
  std::shared_ptr<const TimeZoneSpec> tz;
  time_bucket_math::BucketGridSpec temporal_grid;
  bool has_dst_pad = false;

  [[nodiscard]] static Result<BucketGridHelper> FromSpec(
      const CaggBucketSpec& spec) {
    BucketGridHelper h;
    h.ts_type_id = spec.ts_type_id;
    h.is_integer = !spec.IsTemporal();

    if (h.is_integer) {
      if (spec.int_stride <= 0) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "continuous aggregate integer stride must be > 0");
      }
      h.int_stride = spec.int_stride;
      h.int_offset = spec.has_offset ? spec.offset_micros : 0;
      return h;
    }

    if (!spec.timezone_name.empty()) {
      auto tz_res = ResolveTimeZone(spec.timezone_name);
      if (!tz_res.ok()) {
        return tz_res.status();
      }
      h.tz = std::move(tz_res).value();
      h.has_dst_pad = (h.tz != nullptr && !h.tz->is_fixed());
    }

    const PgInterval width{spec.stride_months, spec.stride_days,
                           spec.stride_micros};
    auto stride_res = time_bucket_math::ValidateBucketInterval(
        width, /*allow_months=*/true, /*has_timezone=*/h.tz != nullptr);
    if (!stride_res.ok()) {
      return stride_res.status();
    }

    h.temporal_grid.stride = stride_res.value();
    h.temporal_grid.origin_usecs =
        spec.has_origin
            ? spec.origin_value
            : time_bucket_math::DefaultBucketOrigin(h.temporal_grid.stride);
    h.temporal_grid.offset_usecs = spec.has_offset ? spec.offset_micros : 0;
    h.temporal_grid.tz = h.tz.get();
    return h;
  }

  [[nodiscard]] Result<time_bucket_math::BucketPosition> Locate(
      int64_t ts) const {
    if (is_integer) {
      return time_bucket_math::LocateIntBucket(ts, int_stride, int_offset);
    }
    return time_bucket_math::LocateBucket(ts, temporal_grid);
  }

  [[nodiscard]] Result<int64_t> Floor(int64_t ts) const {
    auto pos = Locate(ts);
    if (!pos.ok()) {
      return pos.status();
    }
    return pos.value().bucket_start;
  }

  [[nodiscard]] Result<int64_t> StartAt(int64_t bucket_index) const {
    if (is_integer) {
      return time_bucket_math::IntBucketStartAtIndex(bucket_index, int_stride,
                                                     int_offset);
    }
    return time_bucket_math::BucketStartAtIndex(bucket_index, temporal_grid);
  }

  [[nodiscard]] Result<int64_t> NextStart(int64_t ts) const {
    auto pos = Locate(ts);
    if (!pos.ok()) {
      return pos.status();
    }
    return StartAt(SaturatedAdd(pos.value().bucket_index, 1));
  }

  [[nodiscard]] Result<int64_t> Ceil(int64_t ts) const {
    auto pos = Locate(ts);
    if (!pos.ok()) {
      return pos.status();
    }
    if (pos.value().bucket_start == ts) {
      return ts;
    }
    return StartAt(SaturatedAdd(pos.value().bucket_index, 1));
  }

  [[nodiscard]] Result<int64_t> AdvanceFrom(int64_t bucket_start,
                                            int64_t delta) const {
    auto pos = Locate(bucket_start);
    if (!pos.ok()) {
      return pos.status();
    }
    return StartAt(SaturatedAdd(pos.value().bucket_index, delta));
  }

  [[nodiscard]] Result<int64_t> BucketCount(int64_t lo, int64_t hi) const {
    if (lo >= hi) {
      return int64_t{0};
    }
    auto lo_pos = Locate(lo);
    if (!lo_pos.ok()) {
      return lo_pos.status();
    }
    auto hi_pos = Locate(hi);
    if (!hi_pos.ok()) {
      return hi_pos.status();
    }
    int64_t diff = hi_pos.value().bucket_index - lo_pos.value().bucket_index;
    if (hi_pos.value().bucket_start < hi) {
      ++diff;
    }
    return std::max<int64_t>(diff, 0);
  }
};

// Scans all `cf_sys["cagg_dirty:<mv_id>:*"]` entries with `commit_ts <=
// max_commit_ts` in ascending `commit_ts` order.
Result<std::vector<DirtyMarkerRecord>> ScanDirtyMarkers(
    const RocksEngine& engine, uint32_t matview_id, uint64_t max_commit_ts) {
  std::vector<DirtyMarkerRecord> out;
  const std::string prefix = KeyCodec::EncodeCaggDirtyPrefix(matview_id);
  auto it = engine.NewSysPrefixIterator(prefix);
  if (it == nullptr) {
    return out;
  }

  for (it->Seek(prefix); it->Valid(); it->Next()) {
    const std::string_view key = it->Key();
    if (!key.starts_with(prefix)) {
      break;
    }

    uint32_t decoded_id = 0;
    uint64_t commit_ts = 0;
    if (!KeyCodec::DecodeCaggDirtyKey(key, &decoded_id, &commit_ts) ||
        decoded_id != matview_id) {
      continue;
    }
    if (commit_ts > max_commit_ts) {
      // Keys are ordered strictly ascending by big-endian `commit_ts`.
      break;
    }

    int64_t min_ts = 0;
    int64_t max_ts = 0;
    bool full_resync = false;
    if (!KeyCodec::DecodeCaggDirtyValue(it->Value(), &min_ts, &max_ts,
                                        &full_resync)) {
      continue;
    }

    out.push_back(DirtyMarkerRecord{
        .sys_key = std::string(key),
        .commit_ts = commit_ts,
        .min_ts = min_ts,
        .max_ts = max_ts,
        .full_resync = full_resync,
    });
  }

  if (Status st = it->status(); !st.ok()) {
    return st;
  }
  return out;
}

// Reads the monotonic persisted raw-TTL cutoff (`ttl_dropped_upper:<tid>`) and
// combines it with any live temporal `retention` policies on `source_table` and
// `mv` so historical rollups over dropped raw data are never wiped by stray
// late writes.
Result<std::optional<int64_t>> ComputeEffectiveCutoff(
    const RocksEngine& engine, const MaterializedViewCatalogEntry& mv,
    const TableCatalogEntry* source_table, const BucketGridHelper& grid,
    int64_t now_usecs) {
  std::optional<int64_t> cutoff;
  auto raise_cutoff = [&](int64_t candidate) -> Status {
    auto aligned = grid.Ceil(candidate);
    if (!aligned.ok()) {
      return aligned.status();
    }
    if (!cutoff.has_value() || aligned.value() > *cutoff) {
      cutoff = aligned.value();
    }
    return Status::Ok();
  };

  // 1. Persisted raw-TTL dropped partition upper bound (`cf_sys`).
  const std::string ttl_key =
      KeyCodec::EncodeTtlDroppedUpperKey(mv.source_table_id);
  if (auto sys_res = engine.GetSys(ttl_key);
      sys_res.ok() && sys_res.value().has_value()) {
    uint8_t tag = 255;
    int64_t upper = 0;
    if (KeyCodec::DecodeTtlDroppedUpperValue(*sys_res.value(), &tag, &upper) &&
        tag == TypeIdToTtlTag(mv.bucket_spec.ts_type_id)) {
      if (Status st = raise_cutoff(upper); !st.ok()) {
        return st;
      }
    }
  }

  // 2. Backing table's own temporal `retention` cutoff (buckets already past
  //    rollup retention do not need to be re-materialized). Note: we strictly
  //    rely on persisted `ttl_dropped_upper:<source_tid>` (step 1) for raw-TTL
  //    clamping rather than `source_table->partition_policy->retention` so
  //    still-live raw partitions that have not been TTL-dropped yet remain
  //    eligible for initial materialization.
  (void)source_table;
  if (mv.bucket_spec.IsTemporal() && mv.policy.has_retention) {
    const PgInterval neg_ret{-mv.policy.retention_months,
                             -mv.policy.retention_days,
                             -mv.policy.retention_micros};
    if (auto cut_res =
            datetime_utils::AddIntervalToTimestamp(now_usecs, neg_ret);
        cut_res.ok()) {
      if (Status st = raise_cutoff(cut_res.value()); !st.ok()) {
        return st;
      }
    }
  }

  return cutoff;
}

std::vector<BucketInterval> CoalesceIntervals(
    std::vector<BucketInterval> intervals) {
  std::erase_if(intervals,
                [](const BucketInterval& iv) { return iv.lo >= iv.hi; });
  if (intervals.empty()) {
    return intervals;
  }

  std::sort(intervals.begin(), intervals.end(),
            [](const BucketInterval& a, const BucketInterval& b) noexcept {
              return (a.lo != b.lo) ? (a.lo < b.lo) : (a.hi < b.hi);
            });

  std::vector<BucketInterval> merged;
  merged.reserve(intervals.size());
  merged.push_back(intervals.front());
  for (size_t i = 1; i < intervals.size(); ++i) {
    if (intervals[i].lo <= merged.back().hi) {
      merged.back().hi = std::max(merged.back().hi, intervals[i].hi);
    } else {
      merged.push_back(intervals[i]);
    }
  }
  return merged;
}

std::unique_ptr<ast::Expr> MakeAndExprAst(std::unique_ptr<ast::Expr> lhs,
                                          std::unique_ptr<ast::Expr> rhs) {
  std::vector<std::unique_ptr<ast::Expr>> args;
  args.reserve(2);
  args.push_back(std::move(lhs));
  args.push_back(std::move(rhs));
  return std::make_unique<ast::BoolOpExpr>(ast::BoolOp::AND, std::move(args));
}

std::unique_ptr<ast::Expr> MakeRangePredicateAst(std::string_view col_name,
                                                 int64_t lo, int64_t hi,
                                                 TypeId type_id) {
  auto ge = std::make_unique<ast::BinaryOpExpr>(
      ast::BinaryOp::GE,
      std::make_unique<ast::ColumnRefExpr>(std::string(col_name)),
      std::make_unique<ast::LiteralExpr>(MakeTypedBucketValue(lo, type_id)));
  auto lt = std::make_unique<ast::BinaryOpExpr>(
      ast::BinaryOp::LT,
      std::make_unique<ast::ColumnRefExpr>(std::string(col_name)),
      std::make_unique<ast::LiteralExpr>(MakeTypedBucketValue(hi, type_id)));
  return MakeAndExprAst(std::move(ge), std::move(lt));
}

std::unique_ptr<ast::Expr> MakeGtePredicateAst(std::string_view col_name,
                                               int64_t lo, TypeId type_id) {
  return std::make_unique<ast::BinaryOpExpr>(
      ast::BinaryOp::GE,
      std::make_unique<ast::ColumnRefExpr>(std::string(col_name)),
      std::make_unique<ast::LiteralExpr>(MakeTypedBucketValue(lo, type_id)));
}

// Rewrites the single base-table `TableRef` in a Continuous Aggregate defining
// `SelectStmt` to the resolved `(schema_name, table_name)` so background and
// cross-session refreshes never depend on caller `search_path`.
void RewriteDefiningSourceTableRef(ast::SelectStmt* sel,
                                   std::string_view schema_name,
                                   std::string_view table_name) {
  if (sel == nullptr) {
    return;
  }
  if (sel->from_expr != nullptr &&
      sel->from_expr->kind == ast::TableExprKind::TABLE_REF) {
    auto& ref = static_cast<ast::TableRefExpr&>(*sel->from_expr).ref;
    ref.schema_name = std::string(schema_name);
    ref.table_name = std::string(table_name);
  } else if (sel->from_table.has_value()) {
    sel->from_table->schema_name = std::string(schema_name);
    sel->from_table->table_name = std::string(table_name);
  }
}

ExecContext BuildInternalExecContext(Database* db, Transaction* txn,
                                     SessionActivity* activity,
                                     uint64_t lock_timeout_ms,
                                     uint32_t session_pid) {
  ExecContext ctx;
  ctx.services.catalog = db->catalog();
  ctx.services.columnar_manager = db->columnar_manager();
  ctx.services.vector_index_manager = db->vector_index_manager();
  ctx.services.text_index_manager = db->text_index_manager();
  ctx.services.graph_index_manager = db->graph_index_manager();
  ctx.services.spatial_index_manager = db->spatial_index_manager();
  ctx.services.memory_pool = db->memory_pool();
  ctx.services.spill_engine = db->spill_engine();
  ctx.services.scheduler = db->scheduler();
  ctx.services.session_registry = db->session_registry();
  ctx.services.activity = activity;

  ctx.config.txn = txn;
  ctx.config.timezone = UtcTimeZone();
  ctx.config.work_mem_bytes = db->config().work_mem_bytes;
  ctx.config.spill_dir = db->spill_dir();
  ctx.config.lock_timeout_ms = lock_timeout_ms;
  ctx.config.max_parallel_workers = 0;

  // Wire autonomous Stage 1C auto-interval partition creation so chunk inserts
  // automatically materialize new `pg_rocksql_internal.__cagg_<mv_id>_p_*`
  // `TIERED` child partitions seamlessly inside the chunk transaction.
  if (db->partition_lifecycle_manager() != nullptr) {
    ctx.callbacks.ensure_auto_partition_fn =
        [](void* cb_ctx, uint32_t parent_tid, std::span<const Value> key_vals,
           Transaction* caller_txn, uint32_t cb_pid, uint64_t cb_timeout_ms,
           SessionActivity* cb_activity) -> Result<uint32_t> {
      return static_cast<PartitionLifecycleManager*>(cb_ctx)
          ->EnsureAutoPartitionForRow(parent_tid, key_vals, caller_txn, cb_pid,
                                      cb_timeout_ms, cb_activity);
    };
    ctx.callbacks.ensure_auto_partition_ctx = db->partition_lifecycle_manager();
    ctx.callbacks.ensure_auto_partition_session_pid = session_pid;
  }
  return ctx;
}

// Executes a single DML or SELECT statement inside an open `txn` with
// `allow_internal_backing = true`, returning its materialized rows.
Result<std::vector<std::vector<Value>>> ExecuteInternalStmtInTxn(
    Database* db, Transaction* txn, const ast::Statement& stmt,
    SessionActivity* activity, uint64_t lock_timeout_ms, uint32_t session_pid) {
  Catalog* catalog = db->catalog();
  TxnManager* txn_mgr = db->txn_manager();
  txn_mgr->BeginStatement(txn);

  const CatalogView cat_view = catalog->View(txn);
  auto bound_res =
      Binder::Bind(stmt, cat_view, /*allow_internal_backing=*/true);
  if (!bound_res.ok()) {
    txn->RollbackStatement();
    return bound_res.status();
  }

  auto logical_res = Planner::CreateLogicalPlan(*bound_res.value());
  if (!logical_res.ok()) {
    txn->RollbackStatement();
    return logical_res.status();
  }

  OptimizerContext opt_ctx;
  opt_ctx.catalog = cat_view;
  opt_ctx.snapshot_read_ts = txn->read_ts();

  std::unique_ptr<LogicalPlanNode> optimized =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value(), opt_ctx);
  auto physical_res = Planner::CreatePhysicalPlan(*optimized, opt_ctx);
  if (!physical_res.ok()) {
    txn->RollbackStatement();
    return physical_res.status();
  }

  ExecContext exec_ctx =
      BuildInternalExecContext(db, txn, activity, lock_timeout_ms, session_pid);
  auto exec_res =
      PipelineBuilder::BuildExecutor(*physical_res.value(), txn, catalog,
                                     /*collect_telemetry=*/false, &exec_ctx);
  if (!exec_res.ok()) {
    txn->RollbackStatement();
    return exec_res.status();
  }

  if (Status exec_st = exec_res.value()->Execute(); !exec_st.ok()) {
    txn->RollbackStatement();
    return exec_st;
  }

  std::vector<std::vector<Value>> rows = exec_res.value()->TakeResultRows();
  if (Status commit_stmt_st = txn->CommitStatement(); !commit_stmt_st.ok()) {
    return commit_stmt_st;
  }
  return rows;
}

// Queries `SELECT MIN(col), MAX(col) FROM schema.table [WHERE col >= lo AND col < hi]`
// inside `txn`, returning `(min_val, max_val)` (each `std::nullopt` when empty).
Result<std::pair<std::optional<int64_t>, std::optional<int64_t>>>
QueryMinMaxInTxn(Database* db, Transaction* txn, std::string_view schema_name,
                 std::string_view table_name, std::string_view col_name,
                 TypeId col_type, std::optional<int64_t> filter_lo,
                 std::optional<int64_t> filter_hi, SessionActivity* activity,
                 uint64_t lock_timeout_ms, uint32_t session_pid) {
  ast::SelectStmt sel;
  sel.from_table =
      ast::TableRef{std::string(schema_name), std::string(table_name), ""};

  {
    std::vector<std::unique_ptr<ast::Expr>> min_args;
    min_args.push_back(
        std::make_unique<ast::ColumnRefExpr>(std::string(col_name)));
    sel.targets.push_back(ast::TargetEntry{
        std::make_unique<ast::FuncCallExpr>("min", std::move(min_args)),
        "min_ts"});
  }
  {
    std::vector<std::unique_ptr<ast::Expr>> max_args;
    max_args.push_back(
        std::make_unique<ast::ColumnRefExpr>(std::string(col_name)));
    sel.targets.push_back(ast::TargetEntry{
        std::make_unique<ast::FuncCallExpr>("max", std::move(max_args)),
        "max_ts"});
  }

  if (filter_lo.has_value() && filter_hi.has_value()) {
    sel.where_clause =
        MakeRangePredicateAst(col_name, *filter_lo, *filter_hi, col_type);
  } else if (filter_lo.has_value()) {
    sel.where_clause = MakeGtePredicateAst(col_name, *filter_lo, col_type);
  } else if (filter_hi.has_value()) {
    sel.where_clause = std::make_unique<ast::BinaryOpExpr>(
        ast::BinaryOp::LT,
        std::make_unique<ast::ColumnRefExpr>(std::string(col_name)),
        std::make_unique<ast::LiteralExpr>(
            MakeTypedBucketValue(*filter_hi, col_type)));
  }

  auto rows_res = ExecuteInternalStmtInTxn(db, txn, sel, activity,
                                           lock_timeout_ms, session_pid);
  if (!rows_res.ok()) {
    return rows_res.status();
  }
  if (rows_res.value().empty() || rows_res.value()[0].size() < 2u) {
    return std::pair<std::optional<int64_t>, std::optional<int64_t>>{
        std::nullopt, std::nullopt};
  }
  return std::pair<std::optional<int64_t>, std::optional<int64_t>>{
      ExtractTypedBucketInt64(rows_res.value()[0][0], col_type),
      ExtractTypedBucketInt64(rows_res.value()[0][1], col_type)};
}

// Acquires canonical refresh MDL strictly BEFORE `TxnManager::Begin()`:
//   - `SCHEMA(SHARE)` on MV schema, source schema, and `pg_rocksql_internal`
//   - `TABLE(mv, mv_mode)` (`SHARE_UPDATE_EXCLUSIVE` for incremental refresh,
//     `EXCLUSIVE` for `WITH NO DATA`)
//   - `TABLE(source + children, ACCESS_SHARE)` (never stalls OLTP DML)
//   - `TABLE(backing parent, backing_parent_mode)` (kept `ROW_EXCLUSIVE` during
//     DML chunks so `EnsureAutoPartitionForRow`'s autonomous
//     `SHARE_UPDATE_EXCLUSIVE` lock on the backing parent never self-deadlocks)
//   - `TABLE(backing children, backing_child_mode)` (`ROW_EXCLUSIVE` for chunk
//     DELETE/INSERT, `ACCESS_EXCLUSIVE` when truncating existing backing
//     partitions on full resync / `WITH NO DATA`)
Status AcquireRefreshMdl(Database* db, uint64_t owner_id, uint32_t matview_id,
                         RowLockMode mv_mode, RowLockMode backing_parent_mode,
                         RowLockMode backing_child_mode,
                         SessionActivity* activity, uint64_t lock_timeout_ms,
                         uint32_t session_pid, std::string_view op_name) {
  Catalog* catalog = db->catalog();
  LockManager* lock_mgr = db->txn_manager()->lock_manager();
  MetadataLockPlanner planner(catalog, lock_mgr);

  MdlExecContext mdl_ctx;
  mdl_ctx.activity = activity;
  mdl_ctx.lock_timeout_ms = lock_timeout_ms;
  mdl_ctx.session_pid = session_pid;

  return planner.AcquireClosureMdl(
      owner_id,
      [&](const CatalogView& cat) -> std::vector<MdlLockTarget> {
        std::vector<MdlLockTarget> targets;
        auto mv_res = cat.GetMaterializedViewById(matview_id);
        if (!mv_res.ok() || mv_res.value() == nullptr) {
          return targets;
        }
        const MaterializedViewCatalogEntry& mv = *mv_res.value();

        targets.emplace_back(LockResourceKind::OBJECT, mv.schema_name, "",
                             RowLockMode::SHARE, MdlObjectDomain::SCHEMA);
        targets.emplace_back(LockResourceKind::OBJECT,
                             std::string(Catalog::kInternalSchemaName), "",
                             RowLockMode::SHARE, MdlObjectDomain::SCHEMA);
        targets.emplace_back(LockResourceKind::RELATION, mv.schema_name,
                             mv.view_name, mv_mode, MdlObjectDomain::TABLE);

        if (auto src_res = cat.GetTableById(mv.source_table_id);
            src_res.ok() && src_res.value() != nullptr) {
          const TableCatalogEntry& src = *src_res.value();
          targets.emplace_back(LockResourceKind::OBJECT, src.schema_name, "",
                               RowLockMode::SHARE, MdlObjectDomain::SCHEMA);
          targets.emplace_back(LockResourceKind::RELATION, src.schema_name,
                               src.table_name, RowLockMode::ACCESS_SHARE,
                               MdlObjectDomain::TABLE);
          if (src.IsPartitionedParent()) {
            for (uint32_t cid : cat.GetChildPartitionIds(src.table_id)) {
              if (auto c_res = cat.GetTableById(cid);
                  c_res.ok() && c_res.value() != nullptr) {
                targets.emplace_back(
                    LockResourceKind::RELATION, c_res.value()->schema_name,
                    c_res.value()->table_name, RowLockMode::ACCESS_SHARE,
                    MdlObjectDomain::TABLE);
              }
            }
          }
        }

        if (auto back_res = cat.GetTableById(mv.backing_table_id);
            back_res.ok() && back_res.value() != nullptr) {
          const TableCatalogEntry& back = *back_res.value();
          targets.emplace_back(LockResourceKind::RELATION, back.schema_name,
                               back.table_name, backing_parent_mode,
                               MdlObjectDomain::TABLE);
          if (back.IsPartitionedParent()) {
            for (uint32_t cid : cat.GetChildPartitionIds(back.table_id)) {
              if (auto c_res = cat.GetTableById(cid);
                  c_res.ok() && c_res.value() != nullptr) {
                targets.emplace_back(
                    LockResourceKind::RELATION, c_res.value()->schema_name,
                    c_res.value()->table_name, backing_child_mode,
                    MdlObjectDomain::TABLE);
              }
            }
          }
        }
        return targets;
      },
      op_name, mdl_ctx);
}

// Executes one chunk's `DELETE` + `INSERT` inside `txn` for bucket range
// `[c_lo, c_hi)` (when `run_dml == true`) and optionally wipes backing rows on
// Chunk 0 of a `full_resync`.
Status ExecuteChunkDmlInTxn(Database* db, Transaction* txn,
                            const MaterializedViewCatalogEntry& mv,
                            const TableCatalogEntry& src_tbl,
                            const BucketGridHelper& grid, bool wipe_full_resync,
                            std::optional<int64_t> cutoff, bool run_dml,
                            int64_t c_lo, int64_t c_hi,
                            SessionActivity* activity, uint64_t lock_timeout_ms,
                            uint32_t session_pid) {
  if (mv.bucket_spec.bucket_col_idx >= mv.columns.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "continuous aggregate bucket column index out of range");
  }
  const std::string& bucket_col_name =
      mv.columns[mv.bucket_spec.bucket_col_idx].name;
  const TypeId ts_type = mv.bucket_spec.ts_type_id;

  // 1. Optional Chunk-0 full-resync wipe (`TRUNCATE` when no TTL cutoff exists;
  //    scoped `DELETE WHERE bucket >= cutoff` when TTL rollups must survive).
  if (wipe_full_resync) {
    if (!cutoff.has_value()) {
      const CatalogView cat_view = db->catalog()->View(txn);
      for (uint32_t cid : cat_view.GetChildPartitionIds(mv.backing_table_id)) {
        if (Status st = db->catalog()->TruncateTableInTxn(cid, txn); !st.ok()) {
          return st;
        }
      }
    } else {
      ast::DeleteStmt wipe_del;
      wipe_del.target = ast::TableRef{std::string(Catalog::kInternalSchemaName),
                                      mv.backing_table_name, ""};
      wipe_del.where_clause =
          MakeGtePredicateAst(bucket_col_name, *cutoff, ts_type);
      auto del_res = ExecuteInternalStmtInTxn(db, txn, wipe_del, activity,
                                              lock_timeout_ms, session_pid);
      if (!del_res.ok()) {
        return del_res.status();
      }
    }
  }

  if (!run_dml || c_lo >= c_hi) {
    return Status::Ok();
  }

  // 2. Delete existing materialized rows for `[c_lo, c_hi)` unless Chunk 0 just
  //    wiped the entire backing range.
  if (!wipe_full_resync) {
    ast::DeleteStmt del;
    del.target = ast::TableRef{std::string(Catalog::kInternalSchemaName),
                               mv.backing_table_name, ""};
    del.where_clause =
        MakeRangePredicateAst(bucket_col_name, c_lo, c_hi, ts_type);
    auto del_res = ExecuteInternalStmtInTxn(db, txn, del, activity,
                                            lock_timeout_ms, session_pid);
    if (!del_res.ok()) {
      return del_res.status();
    }
  }

  // 3. Recompute defining query filtered to `[c_lo, c_hi)` (with `±26h` source
  //    padding on DST timezones + exact outer bucket filter) and insert into
  //    the hidden `TIERED` backing table.
  auto parsed_res = Parser::Parse(mv.query_sql);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }
  if (parsed_res.value().size() != 1u || parsed_res.value()[0] == nullptr ||
      parsed_res.value()[0]->kind != ast::StmtKind::SELECT) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "continuous aggregate defining query is not SELECT");
  }
  std::unique_ptr<ast::SelectStmt> inner(
      static_cast<ast::SelectStmt*>(parsed_res.value()[0].release()));
  RewriteDefiningSourceTableRef(inner.get(), src_tbl.schema_name,
                                src_tbl.table_name);

  // Assign canonical MV column aliases onto the defining query's target list so
  // the outer bucket-range wrapper always references `bucket_col_name` and
  // projects columns in exact backing-table order.
  for (size_t i = 0; i < inner->targets.size() && i < mv.columns.size(); ++i) {
    inner->targets[i].alias = mv.columns[i].name;
  }

  const int64_t src_lo =
      grid.has_dst_pad ? SaturatedSub(c_lo, kDstPadUsecs) : c_lo;
  const int64_t src_hi =
      grid.has_dst_pad ? SaturatedAdd(c_hi, kDstPadUsecs) : c_hi;
  auto src_pred = MakeRangePredicateAst(mv.bucket_spec.ts_col_name, src_lo,
                                        src_hi, ts_type);
  if (inner->where_clause != nullptr) {
    inner->where_clause =
        MakeAndExprAst(std::move(inner->where_clause), std::move(src_pred));
  } else {
    inner->where_clause = std::move(src_pred);
  }

  auto outer = std::make_unique<ast::SelectStmt>();
  outer->from_expr =
      std::make_unique<ast::SubqueryTableExpr>(std::move(inner), "__cagg_src");
  for (const ViewColumnDef& col : mv.columns) {
    outer->targets.push_back(ast::TargetEntry{
        std::make_unique<ast::ColumnRefExpr>(col.name, "__cagg_src"),
        col.name});
  }
  outer->where_clause =
      MakeRangePredicateAst(bucket_col_name, c_lo, c_hi, ts_type);

  ast::InsertStmt ins;
  ins.schema_name = std::string(Catalog::kInternalSchemaName);
  ins.table_name = mv.backing_table_name;
  ins.query = std::move(outer);

  auto ins_res = ExecuteInternalStmtInTxn(db, txn, ins, activity,
                                          lock_timeout_ms, session_pid);
  if (!ins_res.ok()) {
    return ins_res.status();
  }
  return Status::Ok();
}

// Formats a bucket stride or watermark into human-readable text for
// `pg_catalog.rocksql_continuous_aggregates`.
std::string FormatBucketWidth(const CaggBucketSpec& spec) {
  if (!spec.IsTemporal()) {
    return std::to_string(spec.int_stride);
  }
  return Value::MakeInterval(PgInterval{spec.stride_months, spec.stride_days,
                                        spec.stride_micros})
      .ToPgText();
}

std::string FormatWatermark(const MaterializedViewCatalogEntry& mv) {
  if (!mv.has_materialized_watermark) {
    return "";
  }
  return MakeTypedBucketValue(mv.materialized_watermark,
                              mv.bucket_spec.ts_type_id)
      .ToPgText();
}

}  // namespace

ContinuousAggManager::ContinuousAggManager(Database* db) noexcept : db_(db) {}

std::shared_ptr<std::mutex> ContinuousAggManager::GetPerMvMutex(
    uint32_t matview_id) {
  std::lock_guard<std::mutex> lk(mv_locks_mu_);
  auto& slot = mv_locks_[matview_id];
  if (slot == nullptr) {
    slot = std::make_shared<std::mutex>();
  }
  return slot;
}

Result<int64_t> ContinuousAggManager::RefreshIncremental(
    std::string_view schema, std::string_view mv_name, bool is_manual_refresh,
    SessionActivity* activity, uint64_t lock_timeout_ms, uint32_t session_pid,
    const std::atomic<bool>* stop_flag) {
  if (db_ == nullptr || db_->catalog() == nullptr || db_->engine() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ContinuousAggManager is not attached to a Database");
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  LockManager* lock_mgr = txn_mgr->lock_manager();
  RocksEngine* engine = db_->engine();

  auto mv_init_res = catalog->GetMaterializedView(schema, mv_name);
  if (!mv_init_res.ok() || mv_init_res.value() == nullptr) {
    return mv_init_res.status();
  }
  const uint32_t matview_id = mv_init_res.value()->matview_id;

  // Serialize refreshes on the same MV; background ticks skip immediately when
  // another refresh is already active.
  std::shared_ptr<std::mutex> mv_mu = GetPerMvMutex(matview_id);
  std::unique_lock<std::mutex> mv_lock(*mv_mu, std::defer_lock);
  if (is_manual_refresh) {
    mv_lock.lock();
  } else if (!mv_lock.try_lock()) {
    return int64_t{0};
  }

  if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
    return int64_t{0};
  }
  if (activity != nullptr) {
    if (Status st = activity->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  // --- Step 1: Plan Refresh Window Under a Short Read Snapshot -------------
  auto mv_plan_res = catalog->GetMaterializedViewById(matview_id);
  if (!mv_plan_res.ok() || mv_plan_res.value() == nullptr) {
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "materialized view \"{}\" does not exist", mv_name);
  }
  const MaterializedViewCatalogEntry mv_plan = *mv_plan_res.value();
  auto grid_res = BucketGridHelper::FromSpec(mv_plan.bucket_spec);
  if (!grid_res.ok()) {
    return grid_res.status();
  }
  const BucketGridHelper grid = std::move(grid_res).value();

  auto src_plan_res = catalog->GetTableById(mv_plan.source_table_id);
  if (!src_plan_res.ok() || src_plan_res.value() == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "continuous aggregate source table no longer exists");
  }
  const TableCatalogEntry* src_plan = src_plan_res.value().get();

  const int64_t now_us =
      (db_->partition_lifecycle_manager() != nullptr)
          ? db_->partition_lifecycle_manager()->NowUtcPgUsecs()
          : datetime_utils::CurrentUtcPgUsecs();

  // Open a brief `READ_ONLY` `REPEATABLE READ` planning snapshot to capture
  // `t_plan`, scan `cf_sys["cagg_dirty:<mv_id>:*"] <= t_plan`, and probe source
  // `[min_ts, max_ts]`.
  uint64_t t_plan = 0;
  std::vector<DirtyMarkerRecord> markers;
  std::optional<int64_t> source_min_ts;
  std::optional<int64_t> source_max_ts;
  {
    const uint64_t plan_owner = txn_mgr->AllocateLockOwnerId();
    ScopedLockOwnerGuard owner_guard(lock_mgr, plan_owner);
    if (Status mdl_st = AcquireRefreshMdl(
            db_, plan_owner, matview_id, RowLockMode::ACCESS_SHARE,
            RowLockMode::ACCESS_SHARE, RowLockMode::ACCESS_SHARE, activity,
            lock_timeout_ms, session_pid, "REFRESH MATERIALIZED VIEW (plan)");
        !mdl_st.ok()) {
      return mdl_st;
    }

    ScopedAutoTxnAbort plan_txn{
        txn_mgr,
        txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
                       /*deferrable=*/false, session_pid, plan_owner)};
    if (plan_txn.txn == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "failed to begin CAGG planning transaction");
    }
    t_plan = plan_txn.txn->read_ts();

    auto markers_res = ScanDirtyMarkers(*engine, matview_id, t_plan);
    if (!markers_res.ok()) {
      return markers_res.status();
    }
    markers = std::move(markers_res).value();

    const bool any_full_resync = std::any_of(
        markers.begin(), markers.end(),
        [](const DirtyMarkerRecord& m) noexcept { return m.full_resync; });
    const bool need_source_bounds = !mv_plan.is_populated || any_full_resync ||
                                    is_manual_refresh ||
                                    !mv_plan.bucket_spec.IsTemporal();
    if (need_source_bounds) {
      auto mm_res = QueryMinMaxInTxn(
          db_, plan_txn.txn.get(), src_plan->schema_name, src_plan->table_name,
          mv_plan.bucket_spec.ts_col_name, mv_plan.bucket_spec.ts_type_id,
          std::nullopt, std::nullopt, activity, lock_timeout_ms, session_pid);
      if (!mm_res.ok()) {
        return mm_res.status();
      }
      source_min_ts = mm_res.value().first;
      source_max_ts = mm_res.value().second;
    }
  }

  auto cutoff_res =
      ComputeEffectiveCutoff(*engine, mv_plan, src_plan, grid, now_us);
  if (!cutoff_res.ok()) {
    return cutoff_res.status();
  }
  const std::optional<int64_t> cutoff = cutoff_res.value();

  bool has_full_resync_marker = false;
  for (const DirtyMarkerRecord& m : markers) {
    if (m.full_resync) {
      has_full_resync_marker = true;
      break;
    }
  }

  // Compute target watermark `W_target` (strictly bucket-aligned, never moves
  // backward except during an empty `full_resync`).
  std::optional<int64_t> w_target;
  const int64_t lag = mv_plan.policy.refresh_lag_units;
  if (mv_plan.bucket_spec.IsTemporal()) {
    if (is_manual_refresh) {
      int64_t base_ts = now_us;
      if (source_max_ts.has_value() && *source_max_ts > base_ts) {
        base_ts = *source_max_ts;
      }
      if (lag == 0) {
        auto next_res = grid.NextStart(base_ts);
        if (!next_res.ok()) {
          return next_res.status();
        }
        w_target = next_res.value();
      } else {
        auto fl_res = grid.Floor(SaturatedSub(base_ts, lag));
        if (!fl_res.ok()) {
          return fl_res.status();
        }
        w_target = fl_res.value();
      }
    } else {
      auto fl_res = grid.Floor(SaturatedSub(now_us, lag));
      if (!fl_res.ok()) {
        return fl_res.status();
      }
      w_target = fl_res.value();
    }
  } else {
    // Integer (`INT8`) bucket domain derives target watermark from `max(ts)`.
    if (source_max_ts.has_value()) {
      if (lag == 0) {
        auto next_res = grid.NextStart(*source_max_ts);
        if (!next_res.ok()) {
          return next_res.status();
        }
        w_target = next_res.value();
      } else {
        auto fl_res = grid.Floor(SaturatedSub(*source_max_ts, lag));
        if (!fl_res.ok()) {
          return fl_res.status();
        }
        w_target = fl_res.value();
      }
    }
  }

  if (mv_plan.has_materialized_watermark && !has_full_resync_marker) {
    if (!w_target.has_value() || *w_target < mv_plan.materialized_watermark) {
      w_target = mv_plan.materialized_watermark;
    }
  }

  // Build candidate dirty bucket intervals `[lo, hi)` and classify which
  // scanned `cagg_dirty` markers will be completely covered once `w_target` is
  // reached.
  std::vector<BucketInterval> raw_windows;
  const bool need_full_rebuild =
      !mv_plan.is_populated || has_full_resync_marker;
  if (need_full_rebuild) {
    if (source_min_ts.has_value() && w_target.has_value()) {
      auto min_b = grid.Floor(*source_min_ts);
      if (!min_b.ok()) {
        return min_b.status();
      }
      if (min_b.value() < *w_target) {
        raw_windows.push_back(BucketInterval{min_b.value(), *w_target});
      }
    }
    for (DirtyMarkerRecord& m : markers) {
      if (m.full_resync) {
        m.fully_within_target = true;
      } else {
        auto m_lo = grid.Floor(m.min_ts);
        auto m_hi = grid.NextStart(m.max_ts);
        if (!m_lo.ok()) {
          return m_lo.status();
        }
        if (!m_hi.ok()) {
          return m_hi.status();
        }
        m.bucket_lo = m_lo.value();
        m.bucket_hi = m_hi.value();
        m.below_cutoff_only = cutoff.has_value() && m.bucket_hi <= *cutoff;
        m.fully_within_target =
            m.below_cutoff_only ||
            (w_target.has_value() && m.bucket_hi <= *w_target);
      }
    }
  } else {
    for (DirtyMarkerRecord& m : markers) {
      auto m_lo = grid.Floor(m.min_ts);
      auto m_hi = grid.NextStart(m.max_ts);
      if (!m_lo.ok()) {
        return m_lo.status();
      }
      if (!m_hi.ok()) {
        return m_hi.status();
      }
      m.bucket_lo = m_lo.value();
      m.bucket_hi = m_hi.value();
      m.below_cutoff_only = cutoff.has_value() && m.bucket_hi <= *cutoff;
      m.fully_within_target = m.below_cutoff_only || (w_target.has_value() &&
                                                      m.bucket_hi <= *w_target);
      if (!m.below_cutoff_only) {
        raw_windows.push_back(BucketInterval{m.bucket_lo, m.bucket_hi});
      }
    }

    if (w_target.has_value()) {
      if (mv_plan.has_materialized_watermark &&
          *w_target > mv_plan.materialized_watermark) {
        raw_windows.push_back(
            BucketInterval{mv_plan.materialized_watermark, *w_target});
      } else if (!mv_plan.has_materialized_watermark &&
                 source_min_ts.has_value()) {
        auto min_b = grid.Floor(*source_min_ts);
        if (!min_b.ok()) {
          return min_b.status();
        }
        if (min_b.value() < *w_target) {
          raw_windows.push_back(BucketInterval{min_b.value(), *w_target});
        }
      }
    }
  }

  // Clip every window to `[cutoff, w_target)` and coalesce overlaps.
  for (BucketInterval& iv : raw_windows) {
    if (cutoff.has_value() && iv.lo < *cutoff) {
      iv.lo = *cutoff;
    }
    if (w_target.has_value() && iv.hi > *w_target) {
      iv.hi = *w_target;
    }
  }
  std::vector<BucketInterval> windows =
      CoalesceIntervals(std::move(raw_windows));

  const bool has_deletable_markers = std::any_of(
      markers.begin(), markers.end(), [](const DirtyMarkerRecord& m) noexcept {
        return m.fully_within_target;
      });
  const bool watermark_advances =
      w_target.has_value() && (!mv_plan.has_materialized_watermark ||
                               *w_target > mv_plan.materialized_watermark);
  const bool need_state_commit = !mv_plan.is_populated ||
                                 has_full_resync_marker || watermark_advances ||
                                 has_deletable_markers;

  if (windows.empty() && !need_state_commit) {
    return int64_t{0};
  }

  // --- Step 2: Execute Bounded Chunks Atomically (`<= 24` Buckets / Chunk) -
  int64_t total_buckets_refreshed = 0;
  std::vector<bool> marker_deleted(markers.size(), false);
  bool chunk0_wipe_done = !has_full_resync_marker;

  // Helper committing a single chunk `[c_lo, c_hi)` (or a metadata-only/wipe
  // commit when `run_dml == false`).
  auto run_one_chunk = [&](bool run_dml, int64_t c_lo, int64_t c_hi,
                           std::optional<int64_t> next_watermark,
                           bool is_final_chunk) -> Result<int64_t> {
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      return int64_t{0};
    }
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const bool wipe_now = !chunk0_wipe_done;
    // Keep the backing parent in `ROW_EXCLUSIVE` during DML chunks so
    // `EnsureAutoPartitionForRow` (which acquires an autonomous
    // `SHARE_UPDATE_EXCLUSIVE` on the backing parent when inserting into a new
    // bucket partition) never self-deadlocks against this thread's MDL owner.
    // Existing child partitions still take `ACCESS_EXCLUSIVE` when truncating.
    const RowLockMode backing_parent_mode = RowLockMode::ROW_EXCLUSIVE;
    const RowLockMode backing_child_mode = (wipe_now && !cutoff.has_value())
                                               ? RowLockMode::ACCESS_EXCLUSIVE
                                               : RowLockMode::ROW_EXCLUSIVE;

    const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
    ScopedLockOwnerGuard owner_guard(lock_mgr, owner_id);
    if (Status mdl_st = AcquireRefreshMdl(
            db_, owner_id, matview_id, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
            backing_parent_mode, backing_child_mode, activity, lock_timeout_ms,
            session_pid, "REFRESH MATERIALIZED VIEW");
        !mdl_st.ok()) {
      return mdl_st;
    }

    ScopedAutoTxnAbort chunk_txn{
        txn_mgr,
        txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE,
                       /*deferrable=*/false, session_pid, owner_id)};
    if (chunk_txn.txn == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "failed to begin CAGG refresh chunk transaction");
    }

    // TOCTOU re-verify MV and source table under MDL.
    const CatalogView cat_view = catalog->View(chunk_txn.txn.get());
    auto mv_cur_res = cat_view.GetMaterializedViewById(matview_id);
    if (!mv_cur_res.ok() || mv_cur_res.value() == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_TABLE,
                            "materialized view \"{}\" was dropped during "
                            "refresh",
                            mv_name);
    }
    const MaterializedViewCatalogEntry mv_cur = *mv_cur_res.value();
    auto src_cur_res = cat_view.GetTableById(mv_cur.source_table_id);
    if (!src_cur_res.ok() || src_cur_res.value() == nullptr) {
      return Status::Error(SqlState::UNDEFINED_TABLE,
                           "continuous aggregate source table was dropped");
    }

    if (Status dml_st = ExecuteChunkDmlInTxn(
            db_, chunk_txn.txn.get(), mv_cur, *src_cur_res.value(), grid,
            wipe_now, cutoff, run_dml, c_lo, c_hi, activity, lock_timeout_ms,
            session_pid);
        !dml_st.ok()) {
      return dml_st;
    }

    // Update MV materialization state atomically inside the chunk transaction.
    MaterializedViewCatalogEntry updated = mv_cur;
    updated.is_populated = true;
    if (wipe_now) {
      if (next_watermark.has_value()) {
        updated.has_materialized_watermark = true;
        updated.materialized_watermark = *next_watermark;
      } else if (cutoff.has_value()) {
        updated.has_materialized_watermark = true;
        updated.materialized_watermark = *cutoff;
      } else {
        updated.has_materialized_watermark = false;
        updated.materialized_watermark = 0;
      }
    } else if (next_watermark.has_value()) {
      if (!updated.has_materialized_watermark ||
          *next_watermark > updated.materialized_watermark) {
        updated.has_materialized_watermark = true;
        updated.materialized_watermark = *next_watermark;
      }
    }
    updated.last_refresh_commit_ts = chunk_txn.txn->read_ts();
    updated.last_refresh_wall_us =
        (db_->partition_lifecycle_manager() != nullptr)
            ? db_->partition_lifecycle_manager()->NowUtcPgUsecs()
            : datetime_utils::CurrentUtcPgUsecs();

    if (Status st = catalog->UpdateMaterializedViewStateInTxn(
            updated, chunk_txn.txn.get());
        !st.ok()) {
      return st;
    }

    // Delete every covered `cagg_dirty` marker strictly with
    // `commit_ts <= chunk_txn->read_ts()` whose buckets are now completely
    // refreshed (never deleting markers for future tail buckets `>= w_target`).
    std::vector<size_t> deleting_indices;
    for (size_t i = 0; i < markers.size(); ++i) {
      if (marker_deleted[i] || !markers[i].fully_within_target) {
        continue;
      }
      if (markers[i].commit_ts > chunk_txn.txn->read_ts()) {
        continue;
      }
      const bool covered_now = (markers[i].full_resync && wipe_now) ||
                               markers[i].below_cutoff_only || is_final_chunk ||
                               (run_dml && markers[i].bucket_hi <= c_hi);
      if (covered_now) {
        chunk_txn.txn->ddl_journal().RecordSysDelete(markers[i].sys_key);
        deleting_indices.push_back(i);
      }
    }

    if (Status commit_st = txn_mgr->Commit(chunk_txn.txn.get(), catalog);
        !commit_st.ok()) {
      return commit_st;
    }
    chunk_txn.txn.reset();

    if (wipe_now) {
      chunk0_wipe_done = true;
    }
    for (size_t idx : deleting_indices) {
      marker_deleted[idx] = true;
    }

    if (run_dml && c_lo < c_hi) {
      auto cnt_res = grid.BucketCount(c_lo, c_hi);
      return cnt_res.ok() ? cnt_res.value() : int64_t{0};
    }
    return int64_t{0};
  };

  // Iterate every coalesced window, splitting into bounded chunks of at most
  // `kMaxBucketsPerChunk` buckets and jumping cleanly across sparse empty gaps
  // so historical datasets never spin on empty years.
  for (size_t wi = 0; wi < windows.size(); ++wi) {
    const BucketInterval& win = windows[wi];
    const bool is_last_window = (wi + 1u == windows.size());
    int64_t cursor = win.lo;

    while (cursor < win.hi) {
      if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
        return total_buckets_refreshed;
      }
      if (activity != nullptr) {
        if (Status st = activity->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      auto step_res = grid.AdvanceFrom(cursor, kMaxBucketsPerChunk);
      if (!step_res.ok()) {
        return step_res.status();
      }
      int64_t c_hi = std::min(step_res.value(), win.hi);

      // If this window spans more than one chunk, probe for the next non-empty
      // bucket in `source` or `backing` when `cursor` starts a long sparse gap.
      // Any probe error MUST abort the refresh rather than treating the range
      // as empty (otherwise `cursor = win.hi` would advance watermark / drop
      // dirty markers and silently lose data).
      if (c_hi < win.hi) {
        const uint64_t probe_owner = txn_mgr->AllocateLockOwnerId();
        ScopedLockOwnerGuard probe_guard(lock_mgr, probe_owner);
        if (Status probe_mdl_st = AcquireRefreshMdl(
                db_, probe_owner, matview_id, RowLockMode::ACCESS_SHARE,
                RowLockMode::ACCESS_SHARE, RowLockMode::ACCESS_SHARE, activity,
                lock_timeout_ms, session_pid,
                "REFRESH MATERIALIZED VIEW (probe)");
            !probe_mdl_st.ok()) {
          return probe_mdl_st;
        }

        ScopedAutoTxnAbort probe_txn{
            txn_mgr, txn_mgr->Begin(
                         IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
                         /*deferrable=*/false, session_pid, probe_owner)};
        if (probe_txn.txn == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "failed to begin CAGG sparse-gap probe transaction");
        }

        const CatalogView pcat = catalog->View(probe_txn.txn.get());
        auto src_r = pcat.GetTableById(mv_plan.source_table_id);
        if (!src_r.ok() || src_r.value() == nullptr) {
          return Status::Error(SqlState::UNDEFINED_TABLE,
                               "continuous aggregate source table was dropped");
        }
        auto back_r = pcat.GetTableById(mv_plan.backing_table_id);
        if (!back_r.ok() || back_r.value() == nullptr) {
          return Status::Error(
              SqlState::UNDEFINED_TABLE,
              "continuous aggregate backing table was dropped");
        }

        std::optional<int64_t> next_non_empty;
        const int64_t p_lo =
            grid.has_dst_pad ? SaturatedSub(cursor, kDstPadUsecs) : cursor;
        const int64_t p_hi =
            grid.has_dst_pad ? SaturatedAdd(win.hi, kDstPadUsecs) : win.hi;
        auto s_mm = QueryMinMaxInTxn(
            db_, probe_txn.txn.get(), src_r.value()->schema_name,
            src_r.value()->table_name, mv_plan.bucket_spec.ts_col_name,
            mv_plan.bucket_spec.ts_type_id, p_lo, p_hi, activity,
            lock_timeout_ms, session_pid);
        if (!s_mm.ok()) {
          return s_mm.status();
        }
        if (s_mm.value().first.has_value()) {
          auto fl = grid.Floor(*s_mm.value().first);
          if (!fl.ok()) {
            return fl.status();
          }
          next_non_empty = std::max(fl.value(), cursor);
        }

        if (mv_plan.bucket_spec.bucket_col_idx < mv_plan.columns.size()) {
          const std::string& bcol =
              mv_plan.columns[mv_plan.bucket_spec.bucket_col_idx].name;
          auto b_mm = QueryMinMaxInTxn(
              db_, probe_txn.txn.get(), back_r.value()->schema_name,
              back_r.value()->table_name, bcol, mv_plan.bucket_spec.ts_type_id,
              cursor, win.hi, activity, lock_timeout_ms, session_pid);
          if (!b_mm.ok()) {
            return b_mm.status();
          }
          if (b_mm.value().first.has_value()) {
            const int64_t b_lo = std::max(*b_mm.value().first, cursor);
            if (!next_non_empty.has_value() || b_lo < *next_non_empty) {
              next_non_empty = b_lo;
            }
          }
        }

        if (!next_non_empty.has_value()) {
          // Entire remaining `[cursor, win.hi)` verified empty in both source
          // and backing: jump directly to `win.hi`!
          cursor = win.hi;
          break;
        }
        if (*next_non_empty > cursor) {
          cursor = *next_non_empty;
          auto next_step = grid.AdvanceFrom(cursor, kMaxBucketsPerChunk);
          if (!next_step.ok()) {
            return next_step.status();
          }
          c_hi = std::min(next_step.value(), win.hi);
        }
      }

      const bool is_final = is_last_window && (c_hi >= win.hi);
      std::optional<int64_t> chunk_wm;
      if (is_final && w_target.has_value()) {
        chunk_wm = *w_target;
      } else if (!chunk0_wipe_done || !mv_plan.has_materialized_watermark ||
                 c_hi > mv_plan.materialized_watermark) {
        chunk_wm = c_hi;
      }

      auto chunk_res =
          run_one_chunk(/*run_dml=*/true, cursor, c_hi, chunk_wm, is_final);
      if (!chunk_res.ok()) {
        return chunk_res.status();
      }
      total_buckets_refreshed += chunk_res.value();
      cursor = c_hi;
    }
  }

  // If all windows were empty or skipped via sparse-gap jump, still commit the
  // final metadata state (`is_populated`, `w_target`, full-resync wipe, and
  // covered/clamped dirty marker deletion) in one atomic commit.
  const bool any_remaining_deletable = [&]() {
    for (size_t i = 0; i < markers.size(); ++i) {
      if (!marker_deleted[i] && markers[i].fully_within_target) {
        return true;
      }
    }
    return false;
  }();
  auto mv_post_res = catalog->GetMaterializedViewById(matview_id);
  const bool post_needs_wm =
      mv_post_res.ok() && mv_post_res.value() != nullptr &&
      (!mv_post_res.value()->is_populated ||
       (w_target.has_value() &&
        (!mv_post_res.value()->has_materialized_watermark ||
         *w_target > mv_post_res.value()->materialized_watermark)));
  if (!chunk0_wipe_done || any_remaining_deletable || post_needs_wm) {
    auto meta_res = run_one_chunk(/*run_dml=*/false, 0, 0, w_target,
                                  /*is_final_chunk=*/true);
    if (!meta_res.ok()) {
      return meta_res.status();
    }
  }

  return total_buckets_refreshed;
}

Status ContinuousAggManager::RefreshWithNoData(std::string_view schema,
                                               std::string_view mv_name,
                                               SessionActivity* activity,
                                               uint64_t lock_timeout_ms,
                                               uint32_t session_pid) {
  if (db_ == nullptr || db_->catalog() == nullptr || db_->engine() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ContinuousAggManager is not attached to a Database");
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  LockManager* lock_mgr = txn_mgr->lock_manager();
  RocksEngine* engine = db_->engine();

  auto mv_init_res = catalog->GetMaterializedView(schema, mv_name);
  if (!mv_init_res.ok() || mv_init_res.value() == nullptr) {
    return mv_init_res.status();
  }
  const uint32_t matview_id = mv_init_res.value()->matview_id;

  std::shared_ptr<std::mutex> mv_mu = GetPerMvMutex(matview_id);
  std::lock_guard<std::mutex> mv_lock(*mv_mu);

  const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
  ScopedLockOwnerGuard owner_guard(lock_mgr, owner_id);
  if (Status mdl_st = AcquireRefreshMdl(
          db_, owner_id, matview_id, RowLockMode::EXCLUSIVE,
          RowLockMode::ACCESS_EXCLUSIVE, RowLockMode::ACCESS_EXCLUSIVE,
          activity, lock_timeout_ms, session_pid,
          "REFRESH MATERIALIZED VIEW WITH NO DATA");
      !mdl_st.ok()) {
    return mdl_st;
  }

  ScopedAutoTxnAbort txn_guard{
      txn_mgr,
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE,
                     /*deferrable=*/false, session_pid, owner_id)};
  if (txn_guard.txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "failed to begin REFRESH WITH NO DATA transaction");
  }

  const CatalogView cat_view = catalog->View(txn_guard.txn.get());
  auto mv_cur_res = cat_view.GetMaterializedViewById(matview_id);
  if (!mv_cur_res.ok() || mv_cur_res.value() == nullptr) {
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "materialized view \"{}\" does not exist", mv_name);
  }

  // Truncate every existing backing child partition in O(1).
  for (uint32_t cid :
       cat_view.GetChildPartitionIds(mv_cur_res.value()->backing_table_id)) {
    if (Status st = catalog->TruncateTableInTxn(cid, txn_guard.txn.get());
        !st.ok()) {
      return st;
    }
  }

  MaterializedViewCatalogEntry updated = *mv_cur_res.value();
  updated.is_populated = false;
  updated.has_materialized_watermark = false;
  updated.materialized_watermark = 0;
  updated.last_refresh_commit_ts = 0;
  updated.last_refresh_wall_us =
      (db_->partition_lifecycle_manager() != nullptr)
          ? db_->partition_lifecycle_manager()->NowUtcPgUsecs()
          : datetime_utils::CurrentUtcPgUsecs();
  if (Status st = catalog->UpdateMaterializedViewStateInTxn(
          updated, txn_guard.txn.get());
      !st.ok()) {
    return st;
  }

  // Clear all dirty markers up to this snapshot atomically.
  auto markers_res =
      ScanDirtyMarkers(*engine, matview_id, txn_guard.txn->read_ts());
  if (!markers_res.ok()) {
    return markers_res.status();
  }
  for (const DirtyMarkerRecord& m : markers_res.value()) {
    txn_guard.txn->ddl_journal().RecordSysDelete(m.sys_key);
  }

  if (Status commit_st = txn_mgr->Commit(txn_guard.txn.get(), catalog);
      !commit_st.ok()) {
    return commit_st;
  }
  txn_guard.txn.reset();
  return Status::Ok();
}

Result<int64_t> ContinuousAggManager::RefreshWindow(
    std::string_view mv_name, std::span<const std::string> search_path,
    const std::optional<Value>& window_start,
    const std::optional<Value>& window_end, bool in_explicit_txn,
    bool is_read_only_txn, bool is_parallel_worker, uint64_t outer_txn_id) {
  if (db_ == nullptr || db_->catalog() == nullptr || db_->engine() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ContinuousAggManager is not attached to a Database");
  }

  // Enforce strict transaction & concurrency safety guards per spec.
  if (is_read_only_txn) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute rocksql_refresh_continuous_aggregate() in a read-only "
        "transaction");
  }
  if (is_parallel_worker) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "rocksql_refresh_continuous_aggregate() cannot execute inside a "
        "parallel worker");
  }
  LockManager* lock_mgr = db_->txn_manager()->lock_manager();
  if (in_explicit_txn || (outer_txn_id != 0 && lock_mgr != nullptr &&
                          lock_mgr->CaptureUndoMark(outer_txn_id) > 0)) {
    return Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "rocksql_refresh_continuous_aggregate() cannot run inside a "
        "transaction block or alongside locked relations");
  }

  std::string target_schema;
  std::string target_name;
  if (!ParseQualifiedIdentifier(mv_name, &target_schema, &target_name) ||
      target_name.empty()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid materialized view name \"{}\"", mv_name);
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  RocksEngine* engine = db_->engine();

  const CatalogView lookup_view = catalog->View(/*txn=*/nullptr, search_path);
  std::shared_ptr<const MaterializedViewCatalogEntry> mv_ptr;
  if (!target_schema.empty()) {
    auto mv_res = lookup_view.GetMaterializedView(target_schema, target_name);
    if (!mv_res.ok() || mv_res.value() == nullptr) {
      return mv_res.status();
    }
    mv_ptr = mv_res.value();
  } else {
    auto rel_res = lookup_view.ResolveRelation("", target_name);
    if (!rel_res.ok()) {
      return rel_res.status();
    }
    if (rel_res.value().kind != ResolvedRelationKind::MATVIEW ||
        rel_res.value().matview == nullptr) {
      return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                            "\"{}\" is not a materialized view", target_name);
    }
    mv_ptr = rel_res.value().matview;
  }

  const uint32_t matview_id = mv_ptr->matview_id;
  std::shared_ptr<std::mutex> mv_mu = GetPerMvMutex(matview_id);
  std::lock_guard<std::mutex> mv_lock(*mv_mu);

  // Re-fetch under per-MV mutex.
  auto mv_cur_res = catalog->GetMaterializedViewById(matview_id);
  if (!mv_cur_res.ok() || mv_cur_res.value() == nullptr) {
    return Status::Errorf(SqlState::UNDEFINED_TABLE,
                          "materialized view \"{}\" does not exist", mv_name);
  }
  const MaterializedViewCatalogEntry mv_plan = *mv_cur_res.value();
  auto grid_res = BucketGridHelper::FromSpec(mv_plan.bucket_spec);
  if (!grid_res.ok()) {
    return grid_res.status();
  }
  const BucketGridHelper grid = std::move(grid_res).value();

  // Validate explicit start/end argument types against `ts_type_id`.
  std::optional<int64_t> req_start;
  std::optional<int64_t> req_end;
  if (window_start.has_value() && !window_start->IsNull()) {
    req_start =
        ExtractTypedBucketInt64(*window_start, mv_plan.bucket_spec.ts_type_id);
    if (!req_start.has_value()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "window_start type does not match continuous aggregate bucket type");
    }
  }
  if (window_end.has_value() && !window_end->IsNull()) {
    req_end =
        ExtractTypedBucketInt64(*window_end, mv_plan.bucket_spec.ts_type_id);
    if (!req_end.has_value()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "window_end type does not match continuous aggregate bucket type");
    }
  }
  if (req_start.has_value() && req_end.has_value() && *req_start >= *req_end) {
    return int64_t{0};
  }

  // Probe source `[min_ts, max_ts]` when either bound is open-ended or MV is
  // unpopulated (to enforce the partial-unpopulated guard).
  std::optional<int64_t> src_min;
  std::optional<int64_t> src_max;
  uint64_t t_plan = 0;
  std::shared_ptr<const TableCatalogEntry> src_plan;
  {
    const uint64_t plan_owner = txn_mgr->AllocateLockOwnerId();
    ScopedLockOwnerGuard owner_guard(lock_mgr, plan_owner);
    if (Status mdl_st = AcquireRefreshMdl(
            db_, plan_owner, matview_id, RowLockMode::ACCESS_SHARE,
            RowLockMode::ACCESS_SHARE, RowLockMode::ACCESS_SHARE,
            /*activity=*/nullptr, /*lock_timeout_ms=*/0, /*session_pid=*/0,
            "rocksql_refresh_continuous_aggregate (plan)");
        !mdl_st.ok()) {
      return mdl_st;
    }

    ScopedAutoTxnAbort plan_txn{
        txn_mgr, txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                AccessMode::READ_ONLY, /*deferrable=*/false,
                                /*session_pid=*/0, plan_owner)};
    if (plan_txn.txn == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "failed to begin CAGG window-refresh plan txn");
    }
    t_plan = plan_txn.txn->read_ts();

    auto src_r =
        catalog->View(plan_txn.txn.get()).GetTableById(mv_plan.source_table_id);
    if (!src_r.ok() || src_r.value() == nullptr) {
      return Status::Error(SqlState::UNDEFINED_TABLE,
                           "continuous aggregate source table does not exist");
    }
    src_plan = src_r.value();

    if (!req_start.has_value() || !req_end.has_value() ||
        !mv_plan.is_populated) {
      auto mm_res = QueryMinMaxInTxn(
          db_, plan_txn.txn.get(), src_plan->schema_name, src_plan->table_name,
          mv_plan.bucket_spec.ts_col_name, mv_plan.bucket_spec.ts_type_id,
          std::nullopt, std::nullopt, /*activity=*/nullptr,
          /*lock_timeout_ms=*/0, /*session_pid=*/0);
      if (!mm_res.ok()) {
        return mm_res.status();
      }
      src_min = mm_res.value().first;
      src_max = mm_res.value().second;
    }
  }

  // Reject partial start windows on an unpopulated materialized view (`55000`)
  // so `realtime = on` can never silently skip unmaterialized older buckets.
  if (!mv_plan.is_populated && req_start.has_value() && src_min.has_value() &&
      *req_start > *src_min) {
    return Status::Errorf(
        SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE,
        "cannot partially refresh unpopulated continuous aggregate \"{}\" "
        "starting after existing source data; pass NULL for window_start or "
        "run REFRESH MATERIALIZED VIEW first",
        mv_plan.view_name);
  }

  std::optional<int64_t> eff_lo;
  std::optional<int64_t> eff_hi;
  if (req_start.has_value()) {
    auto fl = grid.Floor(*req_start);
    if (!fl.ok()) {
      return fl.status();
    }
    eff_lo = fl.value();
  } else if (src_min.has_value()) {
    auto fl = grid.Floor(*src_min);
    if (!fl.ok()) {
      return fl.status();
    }
    eff_lo = fl.value();
  }

  if (req_end.has_value()) {
    auto cl = grid.Ceil(*req_end);
    if (!cl.ok()) {
      return cl.status();
    }
    eff_hi = cl.value();
  } else if (src_max.has_value()) {
    auto nx = grid.NextStart(*src_max);
    if (!nx.ok()) {
      return nx.status();
    }
    eff_hi = nx.value();
  }

  const int64_t now_us =
      (db_->partition_lifecycle_manager() != nullptr)
          ? db_->partition_lifecycle_manager()->NowUtcPgUsecs()
          : datetime_utils::CurrentUtcPgUsecs();
  auto cutoff_res =
      ComputeEffectiveCutoff(*engine, mv_plan, src_plan.get(), grid, now_us);
  if (!cutoff_res.ok()) {
    return cutoff_res.status();
  }
  const std::optional<int64_t> cutoff = cutoff_res.value();

  if (!eff_lo.has_value() || !eff_hi.has_value()) {
    // Source table is empty and bounds are open-ended: mark populated cleanly.
    if (!mv_plan.is_populated) {
      const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
      ScopedLockOwnerGuard owner_guard(lock_mgr, owner_id);
      if (Status mdl_st = AcquireRefreshMdl(
              db_, owner_id, matview_id, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
              RowLockMode::ROW_EXCLUSIVE, RowLockMode::ROW_EXCLUSIVE, nullptr,
              0, 0, "rocksql_refresh_continuous_aggregate");
          !mdl_st.ok()) {
        return mdl_st;
      }
      ScopedAutoTxnAbort txn_guard{
          txn_mgr, txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                  AccessMode::READ_WRITE, false, 0, owner_id)};
      if (txn_guard.txn == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "failed to begin empty-source window-refresh transaction");
      }

      // Re-fetch live MV entry under MDL to prevent TOCTOU reversion of a
      // concurrent `ALTER MATERIALIZED VIEW` or `RENAME`.
      auto mv_live_res = catalog->View(txn_guard.txn.get())
                             .GetMaterializedViewById(matview_id);
      if (!mv_live_res.ok() || mv_live_res.value() == nullptr) {
        return Status::Errorf(SqlState::UNDEFINED_TABLE,
                              "materialized view \"{}\" was dropped during "
                              "refresh",
                              mv_name);
      }
      if (!mv_live_res.value()->is_populated) {
        MaterializedViewCatalogEntry updated = *mv_live_res.value();
        updated.is_populated = true;
        updated.last_refresh_commit_ts = txn_guard.txn->read_ts();
        updated.last_refresh_wall_us = now_us;
        if (Status st = catalog->UpdateMaterializedViewStateInTxn(
                updated, txn_guard.txn.get());
            !st.ok()) {
          return st;
        }
        if (Status st = txn_mgr->Commit(txn_guard.txn.get(), catalog);
            !st.ok()) {
          return st;
        }
        txn_guard.txn.reset();
      }
    }
    return int64_t{0};
  }

  int64_t lo = *eff_lo;
  int64_t hi = *eff_hi;
  if (cutoff.has_value() && lo < *cutoff) {
    lo = *cutoff;
  }
  if (lo >= hi) {
    return int64_t{0};
  }

  // Scan pending dirty markers <= `t_plan` so any marker completely covered by
  // `[lo, hi)` is cleaned up atomically with the final chunk.
  auto markers_res = ScanDirtyMarkers(*engine, matview_id, t_plan);
  if (!markers_res.ok()) {
    return markers_res.status();
  }
  std::vector<DirtyMarkerRecord> markers = std::move(markers_res).value();
  for (DirtyMarkerRecord& m : markers) {
    if (!m.full_resync) {
      auto m_lo = grid.Floor(m.min_ts);
      auto m_hi = grid.NextStart(m.max_ts);
      if (m_lo.ok() && m_hi.ok()) {
        m.bucket_lo = m_lo.value();
        m.bucket_hi = m_hi.value();
        m.fully_within_target = (m.bucket_lo >= lo && m.bucket_hi <= hi);
      }
    }
  }

  int64_t total_buckets = 0;
  int64_t cursor = lo;
  // Advance the watermark only when this explicit window seamlessly continues
  // from (or overlaps) the current materialized watermark (or initializes an
  // unpopulated MV), preserving the single-watermark invariant (`bucket < W`
  // completely materialized with zero holes!).
  const bool can_advance_watermark = !mv_plan.has_materialized_watermark ||
                                     lo <= mv_plan.materialized_watermark;

  while (cursor < hi) {
    auto step_res = grid.AdvanceFrom(cursor, kMaxBucketsPerChunk);
    if (!step_res.ok()) {
      return step_res.status();
    }
    const int64_t c_hi = std::min(step_res.value(), hi);
    const bool is_final = (c_hi >= hi);

    const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
    ScopedLockOwnerGuard owner_guard(lock_mgr, owner_id);
    if (Status mdl_st = AcquireRefreshMdl(
            db_, owner_id, matview_id, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
            RowLockMode::ROW_EXCLUSIVE, RowLockMode::ROW_EXCLUSIVE, nullptr, 0,
            0, "rocksql_refresh_continuous_aggregate");
        !mdl_st.ok()) {
      return mdl_st;
    }

    ScopedAutoTxnAbort chunk_txn{
        txn_mgr, txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                AccessMode::READ_WRITE, /*deferrable=*/false,
                                /*session_pid=*/0, owner_id)};
    if (chunk_txn.txn == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "failed to begin window-refresh chunk transaction");
    }

    const CatalogView cat_view = catalog->View(chunk_txn.txn.get());
    auto mv_live_res = cat_view.GetMaterializedViewById(matview_id);
    if (!mv_live_res.ok() || mv_live_res.value() == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_TABLE,
                            "materialized view \"{}\" was dropped during "
                            "refresh",
                            mv_name);
    }
    auto src_live_res =
        cat_view.GetTableById(mv_live_res.value()->source_table_id);
    if (!src_live_res.ok() || src_live_res.value() == nullptr) {
      return Status::Error(SqlState::UNDEFINED_TABLE,
                           "continuous aggregate source table was dropped");
    }

    if (Status dml_st = ExecuteChunkDmlInTxn(
            db_, chunk_txn.txn.get(), *mv_live_res.value(),
            *src_live_res.value(), grid, /*wipe_full_resync=*/false, cutoff,
            /*run_dml=*/true, cursor, c_hi, nullptr, 0, 0);
        !dml_st.ok()) {
      return dml_st;
    }

    MaterializedViewCatalogEntry updated = *mv_live_res.value();
    updated.is_populated = true;
    if (can_advance_watermark && (!updated.has_materialized_watermark ||
                                  c_hi > updated.materialized_watermark)) {
      updated.has_materialized_watermark = true;
      updated.materialized_watermark = c_hi;
    }
    updated.last_refresh_commit_ts = chunk_txn.txn->read_ts();
    updated.last_refresh_wall_us =
        (db_->partition_lifecycle_manager() != nullptr)
            ? db_->partition_lifecycle_manager()->NowUtcPgUsecs()
            : datetime_utils::CurrentUtcPgUsecs();

    if (Status st = catalog->UpdateMaterializedViewStateInTxn(
            updated, chunk_txn.txn.get());
        !st.ok()) {
      return st;
    }

    if (is_final) {
      for (const DirtyMarkerRecord& m : markers) {
        if (m.fully_within_target && m.commit_ts <= chunk_txn.txn->read_ts()) {
          chunk_txn.txn->ddl_journal().RecordSysDelete(m.sys_key);
        }
      }
    }

    if (Status commit_st = txn_mgr->Commit(chunk_txn.txn.get(), catalog);
        !commit_st.ok()) {
      return commit_st;
    }
    chunk_txn.txn.reset();

    if (auto cnt_res = grid.BucketCount(cursor, c_hi); cnt_res.ok()) {
      total_buckets += cnt_res.value();
    }
    cursor = c_hi;
  }

  return total_buckets;
}

CaggRefreshStats ContinuousAggManager::RunBackgroundRefreshPass(
    const std::atomic<bool>* stop_flag, bool ignore_interval) {
  CaggRefreshStats stats;
  if (db_ == nullptr || db_->catalog() == nullptr) {
    return stats;
  }

  const int64_t now_us =
      (db_->partition_lifecycle_manager() != nullptr)
          ? db_->partition_lifecycle_manager()->NowUtcPgUsecs()
          : datetime_utils::CurrentUtcPgUsecs();

  const auto matviews = db_->catalog()->ListMaterializedViews();
  for (const auto& mv : matviews) {
    if (stop_flag != nullptr && stop_flag->load(std::memory_order_acquire)) {
      break;
    }
    if (mv == nullptr || !mv->policy.continuous ||
        mv->policy.refresh_interval_ms <= 0) {
      continue;
    }
    ++stats.matviews_checked;

    if (!ignore_interval && mv->last_refresh_wall_us > 0) {
      const int64_t elapsed_us = now_us - mv->last_refresh_wall_us;
      if (elapsed_us >= 0 &&
          elapsed_us < mv->policy.refresh_interval_ms * 1000LL) {
        ++stats.matviews_skipped_interval;
        continue;
      }
    }

    auto res = RefreshIncremental(mv->schema_name, mv->view_name,
                                  /*is_manual_refresh=*/false,
                                  /*activity=*/nullptr, /*lock_timeout_ms=*/0,
                                  /*session_pid=*/0, stop_flag);
    if (!res.ok()) {
      ++stats.errors;
      RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 30000, "cagg_bg_refresh_failed",
                          KV("schema", mv->schema_name),
                          KV("matview", mv->view_name),
                          KV("sqlstate", res.status().sql_state()),
                          KV("msg", res.status().message()));
      continue;
    }
    if (res.value() > 0) {
      ++stats.matviews_refreshed;
      stats.buckets_refreshed += static_cast<uint64_t>(res.value());
    }
  }

  return stats;
}

std::vector<ContinuousAggTelemetryRow>
ContinuousAggManager::GetContinuousAggStats() const {
  std::vector<ContinuousAggTelemetryRow> out;
  if (db_ == nullptr || db_->catalog() == nullptr || db_->engine() == nullptr ||
      db_->txn_manager() == nullptr) {
    return out;
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  RocksEngine* engine = db_->engine();

  // Pin a brief `READ_ONLY` `REPEATABLE READ` snapshot so catalog matview
  // entries and PAX segment ledger footers align at one consistent `read_ts`.
  ScopedAutoTxnAbort pin_guard{
      txn_mgr,
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY)};
  if (pin_guard.txn == nullptr) {
    return out;
  }

  const uint64_t visible_ts = pin_guard.txn->read_ts();
  const CatalogView cat_view = catalog->View(pin_guard.txn.get());
  const PaxSegmentLedger* ledger = catalog->pax_segment_ledger();

  const auto matviews = cat_view.ListMaterializedViews();
  out.reserve(matviews.size());
  for (const auto& mv : matviews) {
    if (mv == nullptr) {
      continue;
    }

    ContinuousAggTelemetryRow row;
    row.schema_name = mv->schema_name;
    row.view_name = mv->view_name;
    row.source_table = mv->source_schema_name + "." + mv->source_table_name;
    row.bucket_width = FormatBucketWidth(mv->bucket_spec);
    row.realtime = mv->policy.realtime;
    row.is_populated = mv->is_populated;
    row.has_watermark = mv->has_materialized_watermark;
    row.materialized_watermark = FormatWatermark(*mv);
    row.refresh_interval_ms = mv->policy.refresh_interval_ms;
    row.refresh_lag_ms = mv->bucket_spec.IsTemporal()
                             ? (mv->policy.refresh_lag_units / 1000LL)
                             : mv->policy.refresh_lag_units;
    row.last_refresh_commit_ts =
        static_cast<int64_t>(mv->last_refresh_commit_ts);

    // Count pending `cf_sys["cagg_dirty:<mv_id>:*"]` records (prefix scan only,
    // zero data-page I/O).
    const std::string prefix = KeyCodec::EncodeCaggDirtyPrefix(mv->matview_id);
    if (auto it = engine->NewSysPrefixIterator(prefix); it != nullptr) {
      for (it->Seek(prefix); it->Valid(); it->Next()) {
        if (!it->Key().starts_with(prefix)) {
          break;
        }
        ++row.pending_dirty_ranges;
      }
    }

    // Aggregate backing partition count and PAX segment/byte totals strictly
    // from catalog + `PaxSegmentLedger` footers (zero data-page I/O).
    const std::vector<uint32_t> child_ids =
        cat_view.GetChildPartitionIds(mv->backing_table_id);
    row.backing_partitions = static_cast<int64_t>(child_ids.size());
    if (ledger != nullptr) {
      for (uint32_t cid : child_ids) {
        auto c_res = cat_view.GetTableById(cid);
        if (!c_res.ok() || c_res.value() == nullptr) {
          continue;
        }
        if (c_res.value()->pax_ledger_artifact_id != 0) {
          const auto segs = ledger->GetActiveSegments(
              c_res.value()->pax_ledger_artifact_id, visible_ts);
          row.backing_pax_segments += static_cast<int64_t>(segs.size());
          for (const PaxLedgerEntry& seg : segs) {
            row.backing_pax_bytes += static_cast<int64_t>(seg.file_size_bytes);
          }
        }
      }
    }

    out.push_back(std::move(row));
  }

  std::sort(out.begin(), out.end(),
            [](const ContinuousAggTelemetryRow& a,
               const ContinuousAggTelemetryRow& b) {
              if (a.schema_name != b.schema_name) {
                return a.schema_name < b.schema_name;
              }
              return a.view_name < b.view_name;
            });
  return out;
}

}  // namespace rocksql
