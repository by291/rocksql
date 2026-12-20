// =============================================================================
// execution/operators/adaptive_join.cpp — Stage-Boundary Adaptive INLJ
// =============================================================================
//
// Implements:
//   - AQE-2 (`AdaptiveInljProbeOp`): switches materialized-outer `INLJ` to an
//     in-place streaming `HashJoin` built on the inner table when actual outer
//     rows explode (`>= 256`, `>= 4x` underestimate, `hj_cost < inlj_cost *
//     0.80`), with exact schema alignment, zero-copy output projection/reorder,
//     `work_mem` spill awareness, and full `RootMemoryPool` cleanup.
// =============================================================================

#include "execution/operators/join_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "execution/pipeline.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql {

namespace {

constexpr uint64_t kAqeInljMinRows = 256;
constexpr double kAqeInljUnderestimateRatio = 4.0;
constexpr double kAqeInljCostSavingsRatio = 0.80;

std::vector<std::unique_ptr<PhysicalExpr>> CloneExprVec(
    const std::vector<std::unique_ptr<PhysicalExpr>>& exprs) {
  std::vector<std::unique_ptr<PhysicalExpr>> out;
  out.reserve(exprs.size());
  for (const auto& e : exprs) {
    out.push_back(e ? e->Clone() : nullptr);
  }
  return out;
}

}  // namespace

// =============================================================================
// AQE-2: AdaptiveInljProbeOp
// =============================================================================

AdaptiveInljProbeOp::AdaptiveInljProbeOp(
    JoinType join_type, bool output_outer_first,
    std::vector<LogicalType> outer_types, std::vector<LogicalType> inner_types,
    std::vector<LogicalType> output_types,
    std::shared_ptr<const TableCatalogEntry> inner_table,
    PhysicalIndexScanSpec inner_spec,
    std::vector<uint32_t> inner_projected_cols,
    std::unique_ptr<PhysicalExpr> inner_residual_filter,
    std::unique_ptr<PhysicalExpr> residual_condition,
    double estimated_outer_rows, MaterializedRowCountFn outer_row_count_fn,
    Transaction* txn, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* inlj_plan_node,
    const PhysicalPlanNode* inner_plan_node, AdaptiveJoinCostSpec cost_spec,
    std::vector<RuntimeFilterProbeSpec> inner_rf_probes)
    : join_type_(join_type),
      output_outer_first_(output_outer_first),
      outer_types_(std::move(outer_types)),
      inner_types_(std::move(inner_types)),
      output_types_(std::move(output_types)),
      inner_table_(std::move(inner_table)),
      inner_spec_(std::move(inner_spec)),
      inner_projected_cols_(std::move(inner_projected_cols)),
      inner_residual_filter_(std::move(inner_residual_filter)),
      residual_condition_(std::move(residual_condition)),
      estimated_outer_rows_(estimated_outer_rows),
      outer_row_count_fn_(std::move(outer_row_count_fn)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      inlj_plan_node_(inlj_plan_node),
      inner_plan_node_(inner_plan_node),
      cost_spec_(cost_spec),
      inner_rf_probes_(std::move(inner_rf_probes)) {}

AdaptiveInljProbeOp::~AdaptiveInljProbeOp() {
  Close();
}

void AdaptiveInljProbeOp::Close() noexcept {
  if (closed_) {
    return;
  }
  closed_ = true;
  if (inlj_op_ != nullptr) {
    inlj_op_->Close();
    inlj_op_.reset();
  }
  if (hj_probe_op_ != nullptr) {
    hj_probe_op_->Close();
    hj_probe_op_.reset();
  }
  if (hj_state_ != nullptr) {
    hj_state_->Cleanup();
    hj_state_.reset();
  }
}

Status AdaptiveInljProbeOp::EnsureModeDecided() {
  if (decided_) {
    return Status::Ok();
  }
  decided_ = true;

  bool should_switch = false;
  const bool aqe_allowed =
      exec_ctx_ == nullptr ||
      (exec_ctx_->config.enable_aqe && exec_ctx_->config.enable_hashjoin &&
       exec_ctx_->config.enable_seqscan);

  if (aqe_allowed && outer_row_count_fn_ && inner_table_ != nullptr &&
      inner_spec_.ranges.size() == 1 &&
      !inner_spec_.ranges[0].eq_prefix_exprs.empty()) {
    const std::optional<uint64_t> actual_outer_opt = outer_row_count_fn_();
    if (actual_outer_opt.has_value() && *actual_outer_opt >= kAqeInljMinRows) {
      const double actual_outer = static_cast<double>(*actual_outer_opt);
      const double est_outer = std::max(1.0, estimated_outer_rows_);
      if (actual_outer >= est_outer * kAqeInljUnderestimateRatio) {
        LiveTableStatsView inner_live;
        if (exec_ctx_ != nullptr && exec_ctx_->services.catalog != nullptr) {
          inner_live = exec_ctx_->CatalogView().GetLiveTableStats(
              inner_table_->table_id);
        }
        const double inner_rows =
            (inner_live.base != nullptr)
                ? std::max(1.0,
                           static_cast<double>(inner_live.EffectiveRowCount()))
                : cost_spec_.default_table_rows;
        const double inner_row_width = ::rocksql::EstimateTableRowWidthBytes(
            *inner_table_, inner_live.base);

        const AdaptiveJoinCostSpec& cp = cost_spec_;
        const PhysicalIndexScanRange& rng = inner_spec_.ranges[0];
        const bool is_unique_point =
            rng.is_point_lookup && !rng.range_low.has_value() &&
            !rng.range_high.has_value() &&
            (!inner_spec_.index.has_value()
                 ? (!inner_table_->has_hidden_rowid &&
                    !inner_table_->pk_col_indices.empty() &&
                    rng.eq_prefix_exprs.size() ==
                        inner_table_->pk_col_indices.size())
                 : (inner_spec_.index->IsPlainBtree() &&
                    inner_spec_.index->is_unique &&
                    !inner_spec_.index->key_columns.empty() &&
                    rng.eq_prefix_exprs.size() ==
                        inner_spec_.index->key_columns.size()));
        const bool no_extra_lookup =
            !inner_spec_.index.has_value() || inner_spec_.is_covering;
        const double est_matches_per_probe =
            is_unique_point ? 1.0 : std::max(1.0, inner_rows * 0.01);

        // Mirror `CostModel::EstimateInljCost` 3-regime probe pricing:
        //   1. Non-covering secondary index lookup: random PK lookup per row.
        //   2. Full-key BKA point lookup: batched MultiGet + Bloom filter.
        //   3. Non-BKA prefix/range seek: random SST block cost on first row
        //      plus covering row cost on subsequent contiguous rows, and
        //      `inlj_range_probe_setup_cost` setup overhead.
        double inner_rows_cost = 0.0;
        if (!no_extra_lookup) {
          inner_rows_cost = est_matches_per_probe * cp.random_page_cost;
        } else if (is_unique_point) {
          inner_rows_cost = est_matches_per_probe * cp.index_covering_row_cost;
        } else {
          const double first_rows = std::min(est_matches_per_probe, 1.0);
          const double cont_rows =
              std::max(0.0, est_matches_per_probe - first_rows);
          inner_rows_cost = first_rows * cp.random_page_cost +
                            cont_rows * cp.index_covering_row_cost;
        }
        const double setup_cost = is_unique_point
                                      ? cp.inlj_probe_setup_cost
                                      : cp.inlj_range_probe_setup_cost;
        const double inlj_cost = actual_outer * (setup_cost + inner_rows_cost);

        const uint64_t work_mem_bytes = (exec_ctx_ != nullptr)
                                            ? exec_ctx_->config.work_mem_bytes
                                            : kDefaultWorkMemBytes;
        const double est_build_bytes = inner_rows * inner_row_width;
        const double spill_extra =
            (est_build_bytes > static_cast<double>(work_mem_bytes))
                ? (inner_rows * cp.spill_io_penalty)
                : 0.0;
        const double hj_cost = inner_rows * cp.seq_page_cost +
                               inner_rows * cp.hash_build_row_cost +
                               actual_outer * cp.hash_probe_row_cost +
                               spill_extra;

        if (hj_cost < inlj_cost * kAqeInljCostSavingsRatio) {
          should_switch = true;
          RSQL_LOG(
              EXEC, INFO, "aqe_inlj_to_hashjoin",
              KV("table_id", inner_table_->table_id),
              KV("table", inner_table_->table_name),
              KV("actual_outer", *actual_outer_opt),
              KV("est_outer", LogFixed2{estimated_outer_rows_}),
              KV("inner_rows", LogFixed2{inner_rows}),
              KV("inlj_cost", LogFixed2{inlj_cost}),
              KV("hj_cost", LogFixed2{hj_cost}),
              KV("est_build_bytes", static_cast<uint64_t>(est_build_bytes)),
              KV("work_mem_bytes", work_mem_bytes));
          RecordFlightEvent(LogComp::EXEC, FlightEvent::AQE_INLJ_TO_HJ,
                            static_cast<int64_t>(inner_table_->table_id),
                            static_cast<int64_t>(*actual_outer_opt),
                            static_cast<int64_t>(inner_rows));
        }
      }
    }
  }

  if (!should_switch) {
    const std::optional<uint64_t> actual_outer_opt =
        outer_row_count_fn_ ? outer_row_count_fn_() : std::nullopt;
    const bool cold_inner_read =
        inlj_plan_node_ == nullptr ||
        inlj_plan_node_->estimated_rows >=
            scan_detail::kColdScanCacheBypassRows ||
        estimated_outer_rows_ >= scan_detail::kColdScanCacheBypassRows ||
        (actual_outer_opt.has_value() &&
         static_cast<double>(*actual_outer_opt) >=
             scan_detail::kColdScanCacheBypassRows) ||
        (inner_plan_node_ != nullptr &&
         inner_plan_node_->estimated_rows >=
             scan_detail::kColdScanCacheBypassRows) ||
        (exec_ctx_ != nullptr && exec_ctx_->IsWorkloadDemoted());
    inlj_op_ = std::make_unique<IndexNestedLoopProbeOp>(
        join_type_, output_outer_first_, outer_types_, inner_types_,
        output_types_, inner_table_, inner_spec_.Clone(), inner_projected_cols_,
        inner_residual_filter_ ? inner_residual_filter_->Clone() : nullptr,
        residual_condition_ ? residual_condition_->Clone() : nullptr, txn_,
        exec_ctx_, telemetry_, inner_plan_node_,
        cold_inner_read ? std::optional<ScanReadOptions>(kOlapScanReadOptions)
                        : std::nullopt,
        inner_rf_probes_);
    return Status::Ok();
  }

  // Switch to streaming HashJoin (Build = inner table via SeqScan, Probe =
  // outer driver). Resolve inner key columns from PK or secondary index.
  std::vector<uint32_t> inner_key_cols;
  const size_t num_keys = inner_spec_.ranges[0].eq_prefix_exprs.size();
  inner_key_cols.reserve(num_keys);
  if (inner_spec_.index.has_value()) {
    for (size_t i = 0; i < num_keys; ++i) {
      inner_key_cols.push_back(inner_spec_.index->key_columns[i].col_idx);
    }
  } else {
    for (size_t i = 0; i < num_keys; ++i) {
      inner_key_cols.push_back(inner_table_->pk_col_indices[i]);
    }
  }

  // Build `inner_scan_cols`: keep `inner_projected_cols_` as exact prefix so
  // `inner_residual_filter_` and `residual_condition_` slot indices stay 100%
  // invariant, appending any deduplicated pruned key columns at the tail.
  std::vector<uint32_t> inner_scan_cols = inner_projected_cols_;
  std::vector<uint32_t> build_key_slots;
  build_key_slots.reserve(num_keys);
  for (uint32_t kcol : inner_key_cols) {
    uint32_t found_slot = UINT32_MAX;
    for (size_t s = 0; s < inner_scan_cols.size(); ++s) {
      if (inner_scan_cols[s] == kcol) {
        found_slot = static_cast<uint32_t>(s);
        break;
      }
    }
    if (found_slot == UINT32_MAX) {
      found_slot = static_cast<uint32_t>(inner_scan_cols.size());
      inner_scan_cols.push_back(kcol);
    }
    build_key_slots.push_back(found_slot);
  }

  std::vector<LogicalType> inner_scan_types;
  inner_scan_types.reserve(inner_scan_cols.size());
  for (uint32_t col_idx : inner_scan_cols) {
    inner_scan_types.push_back(
        ResolveProjectedColumnType(*inner_table_, col_idx));
  }

  std::vector<std::unique_ptr<PhysicalExpr>> build_keys;
  build_keys.reserve(num_keys);
  for (size_t i = 0; i < num_keys; ++i) {
    const uint32_t tbl_col = inner_key_cols[i];
    const uint32_t slot = build_key_slots[i];
    build_keys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        slot, inner_table_->columns[tbl_col].type,
        inner_table_->columns[tbl_col].name));
  }
  std::vector<std::unique_ptr<PhysicalExpr>> probe_keys =
      CloneExprVec(inner_spec_.ranges[0].eq_prefix_exprs);

  hj_state_ =
      std::make_shared<HashJoinState>(exec_ctx_, telemetry_, inlj_plan_node_);
  hj_state_->join_type =
      (join_type_ == JoinType::LEFT) ? JoinType::RIGHT : join_type_;
  hj_state_->build_outer = false;
  hj_state_->probe_outer = (join_type_ == JoinType::LEFT);
  hj_state_->output_build_first = false;
  hj_state_->has_residual_condition = (residual_condition_ != nullptr);
  hj_state_->null_safe_keys.assign(num_keys, false);
  hj_state_->build_types = inner_scan_types;
  hj_state_->probe_types = outer_types_;
  if (join_type_ == JoinType::SEMI || join_type_ == JoinType::ANTI) {
    hj_state_->output_types = outer_types_;
  } else {
    hj_state_->output_types = outer_types_;
    hj_state_->output_types.insert(hj_state_->output_types.end(),
                                   inner_scan_types.begin(),
                                   inner_scan_types.end());
  }

  // Execute one-shot internal Build pipeline over `inner_table_`.
  // Disable parallelism when `inner_residual_filter_` is attached because it
  // has no backing `PhysicalFilterNode` in `op_plan_nodes_`. Keep `hj_state_`
  // pinned to caller-owned `exec_ctx_` after `build_pipe.Execute()` so a
  // stack-local `build_ctx` can never dangle when `exec_ctx_ == nullptr` (I1).
  ExecContext build_ctx;
  const ExecContext* active_build_ctx = exec_ctx_;
  if (inner_residual_filter_ != nullptr) {
    if (exec_ctx_ != nullptr) {
      build_ctx = *exec_ctx_;
    }
    build_ctx.config.max_parallel_workers = 0;
    active_build_ctx = &build_ctx;
  }

  std::unique_ptr<PhysicalSource> build_src = std::make_unique<PhysicalSeqScan>(
      inner_table_, inner_scan_cols, txn_, inner_rf_probes_, active_build_ctx,
      telemetry_, inlj_plan_node_, /*pushed_filter=*/nullptr,
      /*filter_plan_node=*/nullptr, /*preserve_order=*/false,
      /*max_batch_rows=*/0, kOlapScanReadOptions);
  std::vector<std::unique_ptr<PhysicalOperator>> build_ops;
  std::vector<const PhysicalPlanNode*> build_op_plans;
  if (inner_residual_filter_ != nullptr) {
    build_ops.push_back(std::make_unique<PhysicalFilter>(
        inner_residual_filter_->Clone(), inner_scan_types, active_build_ctx));
    build_op_plans.push_back(nullptr);
  }
  auto build_sink = std::make_unique<HashJoinBuildSink>(
      hj_state_, std::move(build_keys), active_build_ctx);

  Pipeline build_pipe(std::move(build_src), std::move(build_ops),
                      std::move(build_sink), nullptr, std::move(build_op_plans),
                      nullptr, nullptr, active_build_ctx);
  if (Status st = build_pipe.Execute(); !st.ok()) {
    RSQL_LOG(EXEC, WARN, "aqe_inlj_to_hashjoin_build_failed",
             KV("table_id", inner_table_->table_id),
             KV("table", inner_table_->table_name),
             KV("sqlstate", st.sql_state()), KV("msg", st.message()));
    hj_state_->exec_ctx = exec_ctx_;
    hj_state_->Cleanup();
    hj_state_.reset();
    return st;
  }
  hj_state_->exec_ctx = exec_ctx_;

  hj_probe_op_ = std::make_unique<HashJoinProbeOp>(
      hj_state_, std::move(probe_keys),
      residual_condition_ ? residual_condition_->Clone() : nullptr, exec_ctx_);

  const bool is_inner_or_left =
      (join_type_ == JoinType::INNER || join_type_ == JoinType::LEFT);
  needs_output_remap_ =
      is_inner_or_left &&
      (inner_scan_cols.size() > inner_types_.size() || !output_outer_first_);
  if (needs_output_remap_) {
    hj_out_chunk_.Initialize(hj_state_->output_types, kStandardVectorSize);
  }

  switched_to_hash_join_ = true;
  if (telemetry_ != nullptr && inlj_plan_node_ != nullptr) {
    telemetry_->RecordAqeAction(
        inlj_plan_node_,
        static_cast<uint8_t>(AqeActionFlags::INLJ_TO_HASHJOIN));
  }
  return Status::Ok();
}

void AdaptiveInljProbeOp::RemapHashJoinOutput(const DataChunk& hj_chunk,
                                              DataChunk* output) const {
  const size_t n = hj_chunk.size();
  if (n == 0) {
    output->SetCardinality(0);
    return;
  }
  const size_t outer_n = outer_types_.size();
  const size_t inner_orig_n = inner_types_.size();
  if (output_outer_first_) {
    for (size_t c = 0; c < outer_n; ++c) {
      output->data(c).Reference(hj_chunk.data(c));
    }
    for (size_t c = 0; c < inner_orig_n; ++c) {
      output->data(outer_n + c).Reference(hj_chunk.data(outer_n + c));
    }
  } else {
    for (size_t c = 0; c < inner_orig_n; ++c) {
      output->data(c).Reference(hj_chunk.data(outer_n + c));
    }
    for (size_t c = 0; c < outer_n; ++c) {
      output->data(inner_orig_n + c).Reference(hj_chunk.data(c));
    }
  }
  output->SetCardinality(n);
}

Result<OperatorResult> AdaptiveInljProbeOp::Execute(const DataChunk& input,
                                                    DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AdaptiveInljProbeOp::Execute called with null output");
  }
  if (!decided_) {
    if (Status st = EnsureModeDecided(); !st.ok()) {
      Close();
      return st;
    }
  }

  if (!switched_to_hash_join_) {
    return inlj_op_->Execute(input, output);
  }

  if (!needs_output_remap_) {
    return hj_probe_op_->Execute(input, output);
  }

  hj_out_chunk_.Reset();
  auto res = hj_probe_op_->Execute(input, &hj_out_chunk_);
  if (!res.ok()) {
    return res.status();
  }
  RemapHashJoinOutput(hj_out_chunk_, output);
  return res.value();
}

Result<OperatorResult> AdaptiveInljProbeOp::Drain(DataChunk* output) {
  if (!decided_ || !switched_to_hash_join_ || hj_probe_op_ == nullptr) {
    return OperatorResult::FINISHED;
  }
  if (!needs_output_remap_) {
    return hj_probe_op_->Drain(output);
  }

  hj_out_chunk_.Reset();
  auto res = hj_probe_op_->Drain(&hj_out_chunk_);
  if (!res.ok()) {
    return res.status();
  }
  RemapHashJoinOutput(hj_out_chunk_, output);
  return res.value();
}

}  // namespace rocksql
