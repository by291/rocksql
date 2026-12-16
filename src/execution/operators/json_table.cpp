// =============================================================================
// execution/operators/json_table.cpp — Streaming JSON_TABLE Execution Operator
// =============================================================================
//
// Implements `PhysicalJsonTableSource`: O(depth) streaming expansion of
// PostgreSQL 17/18 `JSON_TABLE` with arbitrary `NESTED [PATH]` trees, sibling
// `UNION`, parent `LEFT OUTER` preservation, top-level vs column-level
// `ON ERROR` isolation, lazy `DEFAULT <expr>`, and `OperatorMemoryPool`
// accounting.
// =============================================================================

#include "execution/operators/json_table_operator.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/sql_json_convert.hpp"
#include "common/types/timezone.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kCancelCheckStride = 64u;

bool IsExecContextCancelled(const void* p) noexcept {
  const auto* ctx = static_cast<const ExecContext*>(p);
  return ctx != nullptr && !ctx->CheckCancelled().ok();
}

bool IsHardInterruptError(const Status& st) noexcept {
  return st.sql_state() == SqlState::QUERY_CANCELED ||
         st.sql_state() == SqlState::ADMIN_SHUTDOWN ||
         st.sql_state() == SqlState::OUT_OF_MEMORY;
}

uint64_t ComputeItemsByteSize(const std::vector<std::string>& items) noexcept {
  uint64_t bytes = items.capacity() * sizeof(std::string);
  for (const std::string& s : items) {
    bytes += s.size();
  }
  return bytes;
}

}  // namespace

PhysicalJsonTableSource::PhysicalJsonTableSource(
    const PhysicalJsonTableNode* jt_node,
    std::vector<LogicalType> output_types, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry)
    : tracker_(MakeOperatorPool(
          exec_ctx,
          (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes : 0u,
          /*is_spillable=*/false)),
      jt_node_(jt_node),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry) {
  one_row_dummy_.Initialize(std::vector<LogicalType>{}, 1);
  one_row_dummy_.SetCardinality(1);
  row_scratch_.resize(output_types_.size());
  if (jt_node_ != nullptr && jt_node_->root_plan != nullptr) {
    InitCursorTree(&root_cursor_, jt_node_->root_plan.get());
  }
}

PhysicalJsonTableSource::~PhysicalJsonTableSource() noexcept {
  Close();
}

void PhysicalJsonTableSource::InitCursorTree(
    PlanCursor* cur, const PhysicalJsonTablePlanNode* plan) {
  cur->plan = plan;
  cur->cached_vals.resize(plan->columns.size());
  cur->children.resize(plan->nested_children.size());
  for (size_t i = 0; i < plan->nested_children.size(); ++i) {
    if (plan->nested_children[i] != nullptr) {
      InitCursorTree(&cur->children[i], plan->nested_children[i].get());
    }
  }
}

void PhysicalJsonTableSource::ReleaseCursorMemory(PlanCursor* cur) noexcept {
  if (cur->tracked_item_bytes > 0u) {
    tracker_.Release(cur->tracked_item_bytes);
    cur->tracked_item_bytes = 0u;
  }
  cur->items.clear();
  cur->items.shrink_to_fit();
}

void PhysicalJsonTableSource::ReleaseAllCursorMemory(PlanCursor* cur) noexcept {
  ReleaseCursorMemory(cur);
  cur->cached_vals.clear();
  for (PlanCursor& child : cur->children) {
    ReleaseAllCursorMemory(&child);
  }
}

void PhysicalJsonTableSource::FlushTelemetryOnce() noexcept {
  if (telemetry_flushed_) {
    return;
  }
  telemetry_flushed_ = true;

  if (telemetry_ == nullptr || jt_node_ == nullptr) {
    return;
  }

  const uint64_t peak = tracker_.PeakBytes();
  if (peak > 0u) {
    telemetry_->RecordMemoryStats(jt_node_, peak, /*spilled_bytes_delta=*/0,
                                  /*spill_runs_delta=*/0);
  }
}

void PhysicalJsonTableSource::Close() noexcept {
  FlushTelemetryOnce();
  ReleaseAllCursorMemory(&root_cursor_);
  root_context_jsonb_.clear();
  root_context_jsonb_.shrink_to_fit();
  vars_jsonb_.clear();
  vars_jsonb_.shrink_to_fit();
}

Status PhysicalJsonTableSource::InitializeSource() {
  if (jt_node_ == nullptr || jt_node_->context_expr == nullptr ||
      jt_node_->root_plan == nullptr ||
      jt_node_->root_plan->compiled_path == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalJsonTableSource: missing plan, context_expr, or root path");
  }

  const TimeZoneSpec* tz =
      (exec_ctx_ != nullptr) ? exec_ctx_->TimeZone() : UtcTimeZone().get();

  // 1. Evaluate `context_expr` against the 1-row dummy chunk (resolving any
  //    `LATERAL` outer references from `exec_ctx_->state.outer_rows`).
  Vector ctx_vec(jt_node_->context_expr->return_type, 1);
  if (Status st = ExpressionExecutor::Evaluate(
          *jt_node_->context_expr, one_row_dummy_, &ctx_vec, exec_ctx_);
      !st.ok()) {
    return st;
  }

  // Per SQL:2016 and PG 17/18, a SQL `NULL` context item yields 0 rows without
  // error (even when `ERROR ON ERROR` is specified).
  if (ctx_vec.IsNull(0)) {
    finished_ = true;
    return Status::Ok();
  }

  const Value ctx_val = ctx_vec.GetValue(0);
  if (ctx_val.Type().id == TypeId::JSONB) {
    root_context_jsonb_.assign(ctx_val.GetJsonb());
  } else {
    auto bin_res = sql_json::CoerceJsonInputToBinary(
        ctx_val, jt_node_->context_format, /*check_unique_keys=*/false,
        /*is_context_item=*/true, tz);
    if (!bin_res.ok()) {
      if (IsHardInterruptError(bin_res.status()) ||
          jt_node_->on_error == JsonBehaviorKind::ERROR_VAL) {
        return bin_res.status();
      }
      finished_ = true;
      return Status::Ok();
    }
    root_context_jsonb_ = std::move(bin_res).value();
  }

  // 2. Evaluate all `PASSING` expressions once and assemble `vars_jsonb_`.
  if (!jt_node_->passing.empty()) {
    std::vector<std::string> owned_vals;
    owned_vals.reserve(jt_node_->passing.size());

    for (const PhysicalJsonPassingArg& p : jt_node_->passing) {
      if (p.expr == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalJsonTableSource: null PASSING expression");
      }
      Vector pv(p.expr->return_type, 1);
      if (Status st = ExpressionExecutor::Evaluate(*p.expr, one_row_dummy_, &pv,
                                                   exec_ctx_);
          !st.ok()) {
        return st;
      }

      if (pv.IsNull(0)) {
        auto null_bin = jsonb::ValueToJsonbBinary(Value::Null(), tz);
        if (!null_bin.ok()) {
          return null_bin.status();
        }
        owned_vals.push_back(std::move(null_bin).value());
        continue;
      }

      auto bin_res = sql_json::CoerceJsonInputToBinary(
          pv.GetValue(0), p.format, /*check_unique_keys=*/false,
          /*is_context_item=*/false, tz);
      if (!bin_res.ok()) {
        if (IsHardInterruptError(bin_res.status()) ||
            jt_node_->on_error == JsonBehaviorKind::ERROR_VAL) {
          return bin_res.status();
        }
        finished_ = true;
        return Status::Ok();
      }
      owned_vals.push_back(std::move(bin_res).value());
    }

    std::vector<std::pair<std::string_view, std::string_view>> views;
    views.reserve(jt_node_->passing.size());
    for (size_t i = 0; i < jt_node_->passing.size(); ++i) {
      views.emplace_back(jt_node_->passing[i].name, owned_vals[i]);
    }
    auto vars_res =
        jsonb::BuildBinaryJsonbObject(views, /*check_unique_keys=*/false);
    if (!vars_res.ok()) {
      return vars_res.status();
    }
    vars_jsonb_ = std::move(vars_res).value();
  }

  // 3. Evaluate root scan path against `root_context_jsonb_`.
  jsonpath::JsonPathEvalOptions opts;
  opts.vars_jsonb = vars_jsonb_;
  opts.silent = false;
  opts.use_tz = true;
  opts.tz = tz;
  if (exec_ctx_ != nullptr) {
    opts.is_cancelled = &IsExecContextCancelled;
    opts.cancel_ctx = exec_ctx_;
  }

  jsonpath::JsonPathQueryResult qres = jsonpath::EvalJsonPathQueryCore(
      root_context_jsonb_, *jt_node_->root_plan->compiled_path, opts);
  if (qres.outcome == jsonpath::JsonPathOutcome::ERROR) {
    if (IsHardInterruptError(qres.error_status) ||
        jt_node_->on_error == JsonBehaviorKind::ERROR_VAL) {
      return qres.error_status;
    }
    finished_ = true;
    return Status::Ok();
  }

  if (qres.items_jsonb.empty()) {
    finished_ = true;
    return Status::Ok();
  }

  const uint64_t bytes = ComputeItemsByteSize(qres.items_jsonb);
  if (bytes > 0u && !tracker_.TryReserveNonSpillable(bytes)) {
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "out of memory while materializing JSON_TABLE root path items");
  }
  root_cursor_.tracked_item_bytes = bytes;
  root_cursor_.items = std::move(qres.items_jsonb);
  root_cursor_.item_idx = 0;
  root_cursor_.ordinal = 0;
  root_cursor_.item_loaded = false;
  return Status::Ok();
}

Status PhysicalJsonTableSource::OpenChildCursor(PlanCursor* child,
                                                std::string_view parent_item) {
  ReleaseCursorMemory(child);
  child->item_idx = 0;
  child->ordinal = 0;
  child->item_loaded = false;
  child->leaf_emitted = false;
  child->active_child = 0;
  child->child_opened = false;
  child->any_child_emitted = false;

  if (child->plan == nullptr || child->plan->compiled_path == nullptr) {
    return Status::Ok();
  }

  const TimeZoneSpec* tz =
      (exec_ctx_ != nullptr) ? exec_ctx_->TimeZone() : UtcTimeZone().get();
  jsonpath::JsonPathEvalOptions opts;
  opts.vars_jsonb = vars_jsonb_;
  opts.silent = false;
  opts.use_tz = true;
  opts.tz = tz;
  if (exec_ctx_ != nullptr) {
    opts.is_cancelled = &IsExecContextCancelled;
    opts.cancel_ctx = exec_ctx_;
  }

  jsonpath::JsonPathQueryResult qres = jsonpath::EvalJsonPathQueryCore(
      parent_item, *child->plan->compiled_path, opts);
  if (qres.outcome == jsonpath::JsonPathOutcome::ERROR) {
    if (IsHardInterruptError(qres.error_status) ||
        jt_node_->on_error == JsonBehaviorKind::ERROR_VAL) {
      return qres.error_status;
    }
    // Top-level `EMPTY [ARRAY] ON ERROR`: treat failed nested path as empty
    // sequence so the parent row is preserved via `LEFT OUTER` semantics.
    return Status::Ok();
  }

  if (qres.items_jsonb.empty()) {
    return Status::Ok();
  }

  const uint64_t bytes = ComputeItemsByteSize(qres.items_jsonb);
  if (bytes > 0u && !tracker_.TryReserveNonSpillable(bytes)) {
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "out of memory while materializing JSON_TABLE nested path items");
  }
  child->tracked_item_bytes = bytes;
  child->items = std::move(qres.items_jsonb);
  return Status::Ok();
}

Result<Value> PhysicalJsonTableSource::EvalColumnValue(
    const PhysicalJsonTableColumn& col, const PlanCursor& cur,
    std::string_view item_jsonb) {
  if (!jt_node_->projected_columns.empty() &&
      col.output_col_idx < jt_node_->projected_columns.size() &&
      jt_node_->projected_columns[col.output_col_idx] == 0u) {
    return Value::Null(col.type);
  }

  if (col.kind == JsonTableColKind::ORDINALITY) {
    return Value::MakeInt4(cur.ordinal);
  }

  const TimeZoneSpec* tz =
      (exec_ctx_ != nullptr) ? exec_ctx_->TimeZone() : UtcTimeZone().get();
  jsonpath::JsonPathEvalOptions opts;
  opts.vars_jsonb = vars_jsonb_;
  opts.silent = false;
  opts.use_tz = true;
  opts.tz = tz;
  if (exec_ctx_ != nullptr) {
    opts.is_cancelled = &IsExecContextCancelled;
    opts.cancel_ctx = exec_ctx_;
  }

  if (col.kind == JsonTableColKind::EXISTS) {
    auto ex_res =
        jsonpath::EvalJsonPathExists(item_jsonb, *col.compiled_path, opts);
    std::optional<bool> bool_val;
    if (ex_res.ok()) {
      bool_val = ex_res.value();
    } else if (IsHardInterruptError(ex_res.status())) {
      return ex_res.status();
    } else {
      switch (col.on_error) {
        case JsonBehaviorKind::FALSE_VAL:
          bool_val = false;
          break;
        case JsonBehaviorKind::TRUE_VAL:
          bool_val = true;
          break;
        case JsonBehaviorKind::UNKNOWN_VAL:
        case JsonBehaviorKind::NULL_VAL:
        case JsonBehaviorKind::UNSPEC:
          bool_val = std::nullopt;
          break;
        case JsonBehaviorKind::ERROR_VAL:
        default:
          return ex_res.status();
      }
    }

    if (!bool_val.has_value()) {
      return Value::Null(col.type);
    }
    Value v = Value::MakeBool(*bool_val);
    if (col.type.id == TypeId::BOOLEAN) {
      return v;
    }
    return v.CastTo(col.type);
  }

  // `REGULAR` (`JSON_VALUE` semantics) or `FORMATTED` (`JSON_QUERY` semantics).
  const jsonpath::JsonPathQueryResult qres =
      jsonpath::EvalJsonPathQueryCore(item_jsonb, *col.compiled_path, opts);
  const sql_json::SqlJsonEvalStep step =
      (col.kind == JsonTableColKind::REGULAR)
          ? sql_json::ConvertJsonValueResult(qres, col.type, tz)
          : sql_json::ConvertJsonQueryResult(qres, col.type, col.wrapper,
                                             col.quotes, tz);

  if (step.outcome == sql_json::SqlJsonStepOutcome::VALUE) {
    return step.value.IsNull() ? Value::Null(col.type) : step.value;
  }

  const bool is_empty = (step.outcome == sql_json::SqlJsonStepOutcome::EMPTY);
  if (!is_empty && IsHardInterruptError(step.error)) {
    return step.error;
  }

  const JsonBehaviorKind beh = is_empty ? col.on_empty : col.on_error;
  const PhysicalExpr* def_expr =
      is_empty ? col.on_empty_expr.get() : col.on_error_expr.get();

  switch (beh) {
    case JsonBehaviorKind::UNSPEC:
    case JsonBehaviorKind::NULL_VAL:
      return Value::Null(col.type);
    case JsonBehaviorKind::ERROR_VAL:
      if (is_empty) {
        return Status::Error(SqlState::NO_SQL_JSON_ITEM, "no SQL/JSON item");
      }
      return step.error;
    case JsonBehaviorKind::EMPTY_ARRAY:
    case JsonBehaviorKind::EMPTY_OBJECT:
      return sql_json::MakeEmptyContainerValue(beh, col.type, tz);
    case JsonBehaviorKind::DEFAULT_EXPR: {
      if (def_expr == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalJsonTableSource: missing DEFAULT expression");
      }
      Vector def_vec(def_expr->return_type, 1);
      if (Status st = ExpressionExecutor::Evaluate(*def_expr, one_row_dummy_,
                                                   &def_vec, exec_ctx_);
          !st.ok()) {
        return st;
      }
      return def_vec.IsNull(0) ? Value::Null(col.type) : def_vec.GetValue(0);
    }
    default:
      return Value::Null(col.type);
  }
}

Status PhysicalJsonTableSource::PopulateLevelColumns(
    PlanCursor* cur, std::vector<Value>* row_out) {
  const std::string_view item_jsonb = cur->items[cur->item_idx];
  const bool is_parent_level = !cur->children.empty();

  for (size_t k = 0; k < cur->plan->columns.size(); ++k) {
    const PhysicalJsonTableColumn& col = cur->plan->columns[k];
    const bool cacheable =
        is_parent_level && !col.on_empty_volatile && !col.on_error_volatile;

    if (cacheable && cur->cached_vals[k].has_value()) {
      (*row_out)[col.output_col_idx] = *cur->cached_vals[k];
      continue;
    }

    auto val_res = EvalColumnValue(col, *cur, item_jsonb);
    if (!val_res.ok()) {
      return val_res.status();
    }
    if (cacheable) {
      cur->cached_vals[k] = val_res.value();
    }
    (*row_out)[col.output_col_idx] = std::move(val_res).value();
  }
  return Status::Ok();
}

Result<bool> PhysicalJsonTableSource::AdvanceOneRow(
    PlanCursor* cur, std::vector<Value>* row_out) {
  while (cur->item_idx < cur->items.size()) {
    if (exec_ctx_ != nullptr && (rows_emitted_ % kCancelCheckStride) == 0u) {
      if (Status cst = exec_ctx_->CheckCancelled(); !cst.ok()) {
        return cst;
      }
    }

    if (!cur->item_loaded) {
      if (cur->ordinal == std::numeric_limits<int32_t>::max()) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "integer out of range");
      }
      ++cur->ordinal;
      for (auto& slot : cur->cached_vals) {
        slot.reset();
      }
      cur->leaf_emitted = false;
      cur->active_child = 0;
      cur->child_opened = false;
      cur->any_child_emitted = false;
      cur->item_loaded = true;
    }

    // Leaf scan level (no `NESTED` child branches).
    if (cur->children.empty()) {
      if (!cur->leaf_emitted) {
        cur->leaf_emitted = true;
        if (Status st = PopulateLevelColumns(cur, row_out); !st.ok()) {
          return st;
        }
        return true;
      }
      ++cur->item_idx;
      cur->item_loaded = false;
      continue;
    }

    // Internal scan level: stream sibling `NESTED` branches sequentially
    // (`UNION` semantics) and fall back to a single NULL-padded parent row
    // when no sibling produced any output (`LEFT OUTER` semantics).
    while (cur->active_child < cur->children.size()) {
      PlanCursor& child = cur->children[cur->active_child];
      if (!cur->child_opened) {
        if (Status st = OpenChildCursor(&child, cur->items[cur->item_idx]);
            !st.ok()) {
          return st;
        }
        cur->child_opened = true;
      }

      auto child_row = AdvanceOneRow(&child, row_out);
      if (!child_row.ok()) {
        return child_row.status();
      }
      if (child_row.value()) {
        cur->any_child_emitted = true;
        if (Status st = PopulateLevelColumns(cur, row_out); !st.ok()) {
          return st;
        }
        return true;
      }

      ReleaseCursorMemory(&child);
      ++cur->active_child;
      cur->child_opened = false;
    }

    if (!cur->any_child_emitted) {
      if (Status st = PopulateLevelColumns(cur, row_out); !st.ok()) {
        return st;
      }
      ++cur->item_idx;
      cur->item_loaded = false;
      return true;
    }

    ++cur->item_idx;
    cur->item_loaded = false;
  }

  ReleaseCursorMemory(cur);
  return false;
}

Result<SourceResult> PhysicalJsonTableSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalJsonTableSource::GetData called with null chunk");
  }
  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalJsonTableSource::GetData: column count mismatch");
  }

  chunk->Reset();

  if (init_error_.has_value()) {
    return *init_error_;
  }
  if (finished_) {
    FlushTelemetryOnce();
    return SourceResult::FINISHED;
  }

  if (!initialized_) {
    if (Status st = InitializeSource(); !st.ok()) {
      init_error_ = std::move(st);
      FlushTelemetryOnce();
      return *init_error_;
    }
    initialized_ = true;
    if (finished_) {
      FlushTelemetryOnce();
      return SourceResult::FINISHED;
    }
  }

  const size_t max_rows = chunk->capacity();
  size_t out_row = 0;

  while (out_row < max_rows) {
    // Pre-fill `row_scratch_` with typed `NULL`s so inactive sibling `NESTED`
    // branches and NULL-padded parent rows always yield clean typed NULLs.
    for (size_t c = 0; c < output_types_.size(); ++c) {
      row_scratch_[c] = Value::Null(output_types_[c]);
    }

    auto has_row = AdvanceOneRow(&root_cursor_, &row_scratch_);
    if (!has_row.ok()) {
      init_error_ = has_row.status();
      FlushTelemetryOnce();
      return *init_error_;
    }
    if (!has_row.value()) {
      finished_ = true;
      break;
    }

    for (size_t c = 0; c < output_types_.size(); ++c) {
      if (row_scratch_[c].IsNull()) {
        chunk->data(c).SetNull(out_row);
      } else {
        chunk->data(c).SetValue(out_row, row_scratch_[c]);
      }
    }
    ++out_row;
    ++rows_emitted_;
  }

  chunk->SetCardinality(out_row);
  if (out_row == 0u) {
    FlushTelemetryOnce();
    return SourceResult::FINISHED;
  }
  if (finished_) {
    FlushTelemetryOnce();
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
