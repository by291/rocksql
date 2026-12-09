// =============================================================================
// execution/operators/adaptive_join.cpp — Stage-Boundary AQE Joins
// =============================================================================
//
// Implements:
//   - AQE-2 (`AdaptiveInljProbeOp`): switches materialized-outer `INLJ` to an
//     in-place streaming `HashJoin` built on the inner table when actual outer
//     rows explode (`>= 256`, `>= 4x` underestimate, `hj_cost < inlj_cost *
//     0.80`), with exact schema alignment, zero-copy output projection/reorder,
//     `work_mem` spill awareness, and full `RootMemoryPool` cleanup.
//   - AQE-3 (`AdaptiveHashJoinSource`): inspects materialized Build (and
//     optional Probe) row counts at the stage boundary and flips Build/Probe
//     orientation before building the hash table when `actual_build_rows >= 256`
//     and `actual_build_rows > probe_rows * 4.0`, preserving exact output schema
//     and `residual_condition` slot layout.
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
#include "execution/pipeline.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

namespace {

constexpr uint64_t kAqeInljMinRows = 256;
constexpr double kAqeInljUnderestimateRatio = 4.0;
constexpr double kAqeInljCostSavingsRatio = 0.80;

constexpr uint64_t kAqeSwapMinRows = 256;
constexpr double kAqeSwapRatio = 4.0;

std::vector<std::unique_ptr<PhysicalExpr>> CloneExprVec(
    const std::vector<std::unique_ptr<PhysicalExpr>>& exprs) {
  std::vector<std::unique_ptr<PhysicalExpr>> out;
  out.reserve(exprs.size());
  for (const auto& e : exprs) {
    out.push_back(e ? e->Clone() : nullptr);
  }
  return out;
}

JoinType FlipOuterJoinType(JoinType jt) noexcept {
  switch (jt) {
    case JoinType::LEFT:
      return JoinType::RIGHT;
    case JoinType::RIGHT:
      return JoinType::LEFT;
    case JoinType::INNER:
    case JoinType::CROSS:
    case JoinType::FULL:
    case JoinType::SEMI:
    case JoinType::ANTI:
    case JoinType::MARK:
    case JoinType::SINGLE:
      return jt;
  }
  return jt;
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
    PhysicalIndexScanSpec inner_spec, std::vector<uint32_t> inner_projected_cols,
    std::unique_ptr<PhysicalExpr> inner_residual_filter,
    std::unique_ptr<PhysicalExpr> residual_condition, double estimated_outer_rows,
    MaterializedRowCountFn outer_row_count_fn, Transaction* txn,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* inlj_plan_node,
    const PhysicalPlanNode* inner_plan_node,
    AdaptiveJoinCostSpec cost_spec)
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
      cost_spec_(cost_spec) {}

AdaptiveInljProbeOp::~AdaptiveInljProbeOp() { Close(); }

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
        const double inner_row_width =
            ::rocksql::EstimateTableRowWidthBytes(*inner_table_,
                                                  inner_live.base);

        const AdaptiveJoinCostSpec& cp = cost_spec_;
        const bool is_unique_point =
            !inner_spec_.index.has_value() ||
            (inner_spec_.index->is_unique &&
             inner_spec_.ranges[0].eq_prefix_exprs.size() ==
                 inner_spec_.index->key_columns.size());
        const double est_matches_per_probe =
            is_unique_point ? 1.0 : std::max(1.0, inner_rows * 0.01);
        const double inner_row_cost = inner_spec_.is_covering
                                          ? cp.index_covering_row_cost
                                          : cp.random_page_cost;
        const double inlj_cost =
            actual_outer *
            (cp.inlj_probe_setup_cost + est_matches_per_probe * inner_row_cost);

        const uint64_t work_mem_bytes =
            (exec_ctx_ != nullptr) ? exec_ctx_->config.work_mem_bytes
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
                        : std::nullopt);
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
    inner_scan_types.push_back(inner_table_->columns[col_idx].type);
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
      inner_table_, inner_scan_cols, txn_, std::vector<RuntimeFilterProbeSpec>{},
      active_build_ctx, telemetry_, inlj_plan_node_,
      /*pushed_filter=*/nullptr, /*filter_plan_node=*/nullptr,
      /*preserve_order=*/false, /*max_batch_rows=*/0, kOlapScanReadOptions);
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
    return Status::Error(SqlState::INTERNAL_ERROR,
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

// =============================================================================
// AQE-3: AdaptiveHashJoinSource
// =============================================================================

AdaptiveHashJoinSource::AdaptiveHashJoinSource(
    const PhysicalHashJoinNode* hj_node, PreLoweredSide left_side,
    std::optional<PreLoweredSide> right_side, bool empty_build_skip_safe,
    Transaction* txn, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry)
    : hj_node_(hj_node),
      output_types_(hj_node != nullptr ? ExtractSchemaTypes(hj_node->schema)
                                       : std::vector<LogicalType>{}),
      left_side_(std::move(left_side)),
      right_side_(std::move(right_side)),
      empty_build_skip_safe_(empty_build_skip_safe),
      txn_(txn),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry) {}

AdaptiveHashJoinSource::~AdaptiveHashJoinSource() { Close(); }

void AdaptiveHashJoinSource::Close() noexcept {
  if (closed_) {
    return;
  }
  closed_ = true;
  if (probe_pipeline_ != nullptr) {
    probe_pipeline_->CloseStream();
    probe_pipeline_.reset();
  }
  if (hj_state_ != nullptr) {
    hj_state_->Cleanup();
    hj_state_.reset();
  }
  for (auto& op : left_side_.ops) {
    if (op != nullptr) {
      op->Close();
    }
  }
  if (left_side_.source != nullptr) {
    left_side_.source->Close();
  }
  if (right_side_.has_value()) {
    for (auto& op : right_side_->ops) {
      if (op != nullptr) {
        op->Close();
      }
    }
    if (right_side_->source != nullptr) {
      right_side_->source->Close();
    }
  }
}

Status AdaptiveHashJoinSource::EnsureInitialized() {
  if (initialized_) {
    return Status::Ok();
  }
  initialized_ = true;

  if (hj_node_ == nullptr || hj_node_->children.size() != 2 ||
      hj_node_->children[0] == nullptr || hj_node_->children[1] == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "AdaptiveHashJoinSource: invalid HashJoin node");
  }

  const std::optional<uint64_t> actual_build_opt =
      left_side_.row_count_fn ? left_side_.row_count_fn() : std::nullopt;
  const std::optional<uint64_t> actual_probe_opt =
      (right_side_.has_value() && right_side_->row_count_fn)
          ? right_side_->row_count_fn()
          : std::nullopt;

  // Empty-build short-circuit for INNER joins when probe side passed AQE-1
  // safety gate (non-SERIALIZABLE, snapshot-compatible, pure & fault-free).
  if ((exec_ctx_ == nullptr || exec_ctx_->config.enable_aqe) &&
      actual_build_opt.has_value() && *actual_build_opt == 0 &&
      empty_build_skip_safe_) {
    if (telemetry_ != nullptr) {
      telemetry_->RecordAqeAction(
          hj_node_, static_cast<uint8_t>(AqeActionFlags::EMPTY_BUILD_SKIP));
    }
    finished_ = true;
    Close();
    return Status::Ok();
  }

  const double probe_rows =
      actual_probe_opt.has_value()
          ? static_cast<double>(*actual_probe_opt)
          : std::max(1.0, hj_node_->children[1]->estimated_rows);

  const bool right_count_known_or_unmaterialized =
      !right_side_.has_value() || !right_side_->row_count_fn ||
      actual_probe_opt.has_value();

  const bool do_swap =
      (exec_ctx_ == nullptr || exec_ctx_->config.enable_aqe) &&
      actual_build_opt.has_value() && right_count_known_or_unmaterialized &&
      *actual_build_opt >= kAqeSwapMinRows &&
      static_cast<double>(*actual_build_opt) >
          std::max(1.0, probe_rows) * kAqeSwapRatio;

  // Lower `hj_node_->children[1]` via `PipelineBuilder::BuildSubplanChain`
  // when it was not pre-lowered as a materialized breaker. When `!do_swap`,
  // we defer lowering/executing `right_deps` until AFTER `build_pipe` finishes
  // so any `rf_builds` published by the build stage are visible to probe-side
  // runtime-filter scans!
  auto lower_and_run_right_deps =
      [&](PreLoweredSide* out_right,
          std::vector<Pipeline::EmptyBuildGuard>* out_guards) -> Status {
    if (right_side_.has_value()) {
      *out_right = std::move(*right_side_);
      right_side_.reset();
      return Status::Ok();
    }
    std::vector<std::unique_ptr<Pipeline>> right_deps;
    if (Status st = PipelineBuilder::BuildSubplanChain(
            *hj_node_->children[1], txn_, exec_ctx_, telemetry_, &right_deps,
            &out_right->source, &out_right->source_plan, &out_right->ops,
            &out_right->op_plans, out_guards);
        !st.ok()) {
      return st;
    }
    for (auto& dp : right_deps) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      if (Status st = dp->Execute(); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  };

  hj_state_ = std::make_shared<HashJoinState>(exec_ctx_, telemetry_, hj_node_);
  hj_state_->null_safe_keys = hj_node_->null_safe_keys;
  hj_state_->mark_test_expr =
      hj_node_->mark_test_expr ? hj_node_->mark_test_expr->Clone() : nullptr;
  hj_state_->mark_null_aware = hj_node_->mark_null_aware;
  hj_state_->mark_uncorrelated_equi = hj_node_->mark_uncorrelated_equi;
  hj_state_->output_types = output_types_;

  PreLoweredSide build_side;
  PreLoweredSide probe_side;
  std::vector<Pipeline::EmptyBuildGuard> build_guards;
  std::vector<Pipeline::EmptyBuildGuard> probe_guards;
  std::vector<std::unique_ptr<PhysicalExpr>> build_keys;
  std::vector<std::unique_ptr<PhysicalExpr>> probe_keys;

  if (!do_swap) {
    hj_state_->join_type = hj_node_->join_type;
    hj_state_->output_build_first = hj_node_->output_build_first;
    hj_state_->build_types = ExtractSchemaTypes(hj_node_->children[0]->schema);
    hj_state_->probe_types = ExtractSchemaTypes(hj_node_->children[1]->schema);
    hj_state_->rf_builds = hj_node_->rf_builds;
    build_side = std::move(left_side_);
    build_keys = CloneExprVec(hj_node_->build_keys);
    probe_keys = CloneExprVec(hj_node_->probe_keys);
  } else {
    PreLoweredSide right_lowered;
    if (Status st = lower_and_run_right_deps(&right_lowered, &build_guards);
        !st.ok()) {
      return st;
    }
    hj_state_->join_type = FlipOuterJoinType(hj_node_->join_type);
    hj_state_->output_build_first = !hj_node_->output_build_first;
    hj_state_->build_types = ExtractSchemaTypes(hj_node_->children[1]->schema);
    hj_state_->probe_types = ExtractSchemaTypes(hj_node_->children[0]->schema);
    hj_state_->rf_builds.clear();
    build_side = std::move(right_lowered);
    probe_side = std::move(left_side_);
    build_keys = CloneExprVec(hj_node_->probe_keys);
    probe_keys = CloneExprVec(hj_node_->build_keys);
    if (telemetry_ != nullptr) {
      telemetry_->RecordAqeAction(
          hj_node_, static_cast<uint8_t>(AqeActionFlags::BUILD_PROBE_SWAP));
    }
  }

  hj_state_->build_outer = (hj_state_->join_type == JoinType::LEFT ||
                            hj_state_->join_type == JoinType::FULL);
  hj_state_->probe_outer = (hj_state_->join_type == JoinType::RIGHT ||
                            hj_state_->join_type == JoinType::FULL);

  // 1. Run Build pipeline to completion. Pass `nullptr` for `sink_plan_node`
  //    because the outer pipeline already attributes the full wall-clock time
  //    of `AdaptiveHashJoinSource::GetData()` (including `EnsureInitialized()`)
  //    to `hj_node_` (I2 — avoids double-counting build-sink elapsed_ms).
  Pipeline build_pipe(
      std::move(build_side.source), std::move(build_side.ops),
      std::make_unique<HashJoinBuildSink>(hj_state_, std::move(build_keys),
                                          exec_ctx_),
      build_side.source_plan, std::move(build_side.op_plans),
      /*sink_plan_node=*/nullptr, telemetry_, exec_ctx_);
  for (auto& g : build_guards) {
    build_pipe.AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                  g.guarded_op_idx);
  }
  if (Status st = build_pipe.Execute(); !st.ok()) {
    return st;
  }

  // Empty-build short-circuit after build finalization (I4): catches builds
  // whose rows were all NULL on non-null-safe join keys (checking both legacy
  // `build_ht` and 16-partition `in_mem_partitions` via
  // `HasAnyInMemoryBuildKeys()`) before lowering or executing unmaterialized
  // probe dependency pipelines.
  if (!do_swap && (exec_ctx_ == nullptr || exec_ctx_->config.enable_aqe) &&
      empty_build_skip_safe_ && hj_state_->build_finalized &&
      !hj_state_->spilled &&
      (hj_state_->total_build_rows == 0 ||
       !hj_state_->HasAnyInMemoryBuildKeys())) {
    if (telemetry_ != nullptr) {
      telemetry_->RecordAqeAction(
          hj_node_, static_cast<uint8_t>(AqeActionFlags::EMPTY_BUILD_SKIP));
    }
    finished_ = true;
    Close();
    return Status::Ok();
  }

  if (!do_swap) {
    if (Status st = lower_and_run_right_deps(&probe_side, &probe_guards);
        !st.ok()) {
      return st;
    }
  }

  std::unique_ptr<PhysicalExpr> residual =
      hj_node_->residual_condition ? hj_node_->residual_condition->Clone()
                                   : nullptr;

  // 2. Wire unified streaming Probe stage for ALL join types (including `LEFT`
  //    and `FULL`, which stream unmatched build rows via `HashJoinProbeOp::Drain`).
  //    Pass `nullptr` for `HashJoinProbeOp`'s plan-node tag so the outer
  //    pipeline's `source_plan_node_ = hj_node_` records exact output
  //    `actual_rows` & `elapsed_ms` ONCE without double counting!
  probe_side.ops.push_back(std::make_unique<HashJoinProbeOp>(
      hj_state_, std::move(probe_keys), std::move(residual), exec_ctx_));
  probe_side.op_plans.push_back(nullptr);

  probe_pipeline_ = std::make_unique<Pipeline>(
      std::move(probe_side.source), std::move(probe_side.ops),
      /*sink=*/nullptr, probe_side.source_plan, std::move(probe_side.op_plans),
      /*sink_plan_node=*/nullptr, telemetry_, exec_ctx_);
  for (auto& g : probe_guards) {
    probe_pipeline_->AddEmptyBuildGuard(std::move(g.state), g.plan_node,
                                        g.guarded_op_idx);
  }
  return Status::Ok();
}

Result<SourceResult> AdaptiveHashJoinSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AdaptiveHashJoinSource::GetData called with null chunk");
  }
  chunk->Reset();
  if (finished_ || closed_) {
    return SourceResult::FINISHED;
  }

  if (!initialized_) {
    if (Status st = EnsureInitialized(); !st.ok()) {
      Close();
      return st;
    }
    if (finished_) {
      return SourceResult::FINISHED;
    }
  }

  if (probe_pipeline_ != nullptr) {
    auto res = probe_pipeline_->PullNextChunk(chunk);
    if (!res.ok() || res.value() == SourceResult::FINISHED) {
      finished_ = true;
      Close();
    }
    return res;
  }

  finished_ = true;
  return SourceResult::FINISHED;
}

}  // namespace rocksql
