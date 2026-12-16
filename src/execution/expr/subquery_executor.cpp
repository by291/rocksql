// =============================================================================
// execution/expr/subquery_executor.cpp — Outer Column Refs & Subquery Eval
// =============================================================================
//
// Executes correlated outer-scope column references (`PhysicalOuterColRefExpr`)
// and expression subqueries (`PhysicalSubqueryExpr` for `EXISTS`, `IN_SUBQUERY`,
// `SCALAR`, and `ARRAY`):
//   - Consumes immutable `PhysicalSubqueryExpr::compiled_plan` pre-planned
//     eagerly by `Planner::CreatePhysicalPlan` (never invoking `Planner` at
//     runtime).
//   - Evaluates globally uncorrelated subqueries (`!sub.is_correlated`) once
//     per query and caches their reduced `CachedSubqueryResult` in
//     `ctx->state.subquery_cache->uncorrelated_results`.
//   - Evaluates correlated subqueries row-by-row over `chunk`, pushing the
//     current outer row onto `ExecContext::outer_rows` while preserving
//     statement-wide `uncorrelated_results` caches and cooperative cancellation.
// =============================================================================

#include "execution/expr/expr_internal.hpp"
#include "execution/expression_executor.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/base/text_utils.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/sql_json_convert.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"

namespace rocksql::expr_detail {
namespace {

// -----------------------------------------------------------------------------
// Precompiled Subquery Plan Execution & Result Materialization
// -----------------------------------------------------------------------------

// Executes a precompiled subquery physical plan under `ctx` and collects its
// materialized result rows. When `ctx->state.telemetry != nullptr` (`EXPLAIN
// ANALYZE`), `PipelineBuilder::BuildExecutor` borrows `ctx->state.telemetry` to
// accumulate this subplan's `actual_rows`, `elapsed_ms`, and `loops`.
Result<std::vector<std::vector<Value>>> RunSubqueryPlan(
    const PhysicalPlanNode& plan, const ExecContext* ctx) {
  const bool collect_telemetry =
      (ctx != nullptr && ctx->state.telemetry != nullptr);
  auto exec_res = PipelineBuilder::BuildExecutor(
      plan, ctx->config.txn, ctx->services.catalog, collect_telemetry, ctx);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  if (Status st = exec_res.value()->Execute(); !st.ok()) {
    return st;
  }
  return exec_res.value()->TakeResultRows();
}

// Reduces raw subquery result rows into `EXISTS` / `SCALAR` / `IN_SUBQUERY` /
// `ARRAY` form, enforcing PostgreSQL's `21000` cardinality check on multi-row
// scalar queries and canonicalizing `IN` RHS keys via `KeyCodec::EncodeValueAsc`.
Result<CachedSubqueryResult> MaterializeSubqueryResult(
    SubqueryKind kind, const LogicalType& expected_scalar_type,
    const std::vector<std::vector<Value>>& rows, const TimeZoneSpec* tz,
    bool json_absent_on_null = true,
    JsonFormatKind json_elem_format = JsonFormatKind::DEFAULT) {
  CachedSubqueryResult res;
  switch (kind) {
    case SubqueryKind::EXISTS:
      res.exists = !rows.empty();
      return res;

    case SubqueryKind::SCALAR: {
      if (rows.empty()) {
        res.scalar_value = (expected_scalar_type.id == TypeId::SQL_NULL)
                               ? Value::Null()
                               : Value::Null(expected_scalar_type);
        return res;
      }
      if (rows.size() > 1) {
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "more than one row returned by a subquery used as an expression");
      }
      if (rows[0].size() != 1) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "ExpressionExecutor: scalar subquery returned wrong column count");
      }

      res.scalar_value = rows[0][0];
      if (!res.scalar_value.IsNull() &&
          expected_scalar_type.id == TypeId::NUMERIC &&
          res.scalar_value.Type().id == TypeId::NUMERIC &&
          res.scalar_value.Type() != expected_scalar_type) {
        auto cast_res = res.scalar_value.CastTo(expected_scalar_type, tz);
        if (!cast_res.ok()) {
          return cast_res.status();
        }
        res.scalar_value = std::move(cast_res).value();
      }
      return res;
    }

    case SubqueryKind::IN_SUBQUERY: {
      res.is_empty = rows.empty();
      std::string key;
      for (const auto& row : rows) {
        if (row.size() != 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: IN subquery returned wrong column count");
        }
        if (row[0].IsNull()) {
          res.has_null = true;
        } else {
          const Value* val_ptr = &row[0];
          Value cast_storage;
          if (expected_scalar_type.id != TypeId::SQL_NULL &&
              expected_scalar_type.id != TypeId::INVALID &&
              row[0].Type() != expected_scalar_type) {
            auto cast_res = row[0].CastTo(expected_scalar_type, tz);
            if (!cast_res.ok()) {
              return cast_res.status();
            }
            cast_storage = std::move(cast_res).value();
            val_ptr = &cast_storage;
          }
          key.clear();
          KeyCodec::EncodeValueAsc(*val_ptr, &key);
          res.encoded_keys.insert(key);
        }
      }
      return res;
    }

    case SubqueryKind::ANY_SUBQUERY:
    case SubqueryKind::ALL_SUBQUERY: {
      res.is_empty = rows.empty();
      res.rhs_values.reserve(rows.size());
      for (const auto& row : rows) {
        if (row.size() != 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: quantified subquery returned wrong column "
              "count");
        }
        if (row[0].IsNull()) {
          res.has_null = true;
        } else if (expected_scalar_type.id != TypeId::SQL_NULL &&
                   expected_scalar_type.id != TypeId::INVALID &&
                   row[0].Type() != expected_scalar_type) {
          auto cast_res = row[0].CastTo(expected_scalar_type, tz);
          if (!cast_res.ok()) {
            return cast_res.status();
          }
          res.rhs_values.push_back(std::move(cast_res).value());
        } else {
          res.rhs_values.push_back(row[0]);
        }
      }
      return res;
    }

    case SubqueryKind::ARRAY: {
      const LogicalType arr_type =
          (expected_scalar_type.id == TypeId::ARRAY)
              ? expected_scalar_type
              : LogicalType::Array(LogicalType{TypeId::TEXT});
      const LogicalType& elem_type = arr_type.ArrayElemType();

      std::vector<Value> elems;
      elems.reserve(rows.size());
      for (const auto& row : rows) {
        if (row.size() != 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: ARRAY subquery returned wrong column count");
        }
        if (row[0].IsNull()) {
          elems.push_back(Value::Null(elem_type));
          continue;
        }
        if (elem_type.id != TypeId::SQL_NULL &&
            elem_type.id != TypeId::INVALID && row[0].Type() != elem_type) {
          auto cast_res = row[0].CastTo(elem_type, tz);
          if (!cast_res.ok()) {
            return cast_res.status();
          }
          elems.push_back(std::move(cast_res).value());
        } else {
          elems.push_back(row[0]);
        }
      }
      res.scalar_value = Value::MakeArray(arr_type, std::move(elems));
      return res;
    }

    case SubqueryKind::JSON_ARRAY: {
      std::vector<std::string> owned_elems;
      owned_elems.reserve(rows.size());
      for (const auto& row : rows) {
        if (row.size() != 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: JSON_ARRAY subquery returned wrong column "
              "count");
        }
        if (row[0].IsNull()) {
          if (json_absent_on_null) {
            continue;
          }
          auto null_bin = jsonb::ValueToJsonbBinary(Value::Null(), tz);
          if (!null_bin.ok()) {
            return null_bin.status();
          }
          owned_elems.push_back(std::move(null_bin).value());
          continue;
        }
        auto bin_res = sql_json::CoerceJsonInputToBinary(
            row[0], json_elem_format, /*check_unique_keys=*/false,
            /*is_context_item=*/false, tz);
        if (!bin_res.ok()) {
          return bin_res.status();
        }
        owned_elems.push_back(std::move(bin_res).value());
      }

      std::vector<std::string_view> elem_views;
      elem_views.reserve(owned_elems.size());
      for (const auto& s : owned_elems) {
        elem_views.emplace_back(s);
      }

      auto arr_res = jsonb::BuildBinaryJsonbArray(elem_views);
      if (!arr_res.ok()) {
        return arr_res.status();
      }
      auto out_res = sql_json::ConvertBinaryJsonbToReturning(
          arr_res.value(), expected_scalar_type);
      if (!out_res.ok()) {
        return out_res.status();
      }
      res.scalar_value = std::move(out_res).value();
      return res;
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ExpressionExecutor: unknown SubqueryKind");
}

// Evaluates a single non-NULL SQL comparison `lhs <op> rhs` using PostgreSQL
// total ordering (`CompareNonNullPgValues`).
bool EvalQuantifiedComparison(BinaryOp op, const Value& lhs,
                              const Value& rhs) noexcept {
  const int cmp = CompareNonNullPgValues(lhs, rhs);
  switch (op) {
    case BinaryOp::EQ:
      return cmp == 0;
    case BinaryOp::NEQ:
      return cmp != 0;
    case BinaryOp::LT:
      return cmp < 0;
    case BinaryOp::LTE:
      return cmp <= 0;
    case BinaryOp::GT:
      return cmp > 0;
    case BinaryOp::GTE:
      return cmp >= 0;
    default:
      return false;
  }
}

// Evaluates SQL 3-valued `test_val <op> ANY|ALL (rhs)`:
//   - `ANY`: empty -> FALSE; NULL test -> NULL; any TRUE -> TRUE; else
//     `has_null ? NULL : FALSE`.
//   - `ALL`: empty -> TRUE; NULL test -> NULL; any FALSE -> FALSE; else
//     `has_null ? NULL : TRUE`.
void WriteQuantifiedResultAtRow(SubqueryKind kind, BinaryOp op,
                                const CachedSubqueryResult& rhs,
                                const Vector& test_vec, size_t test_row,
                                Vector* out, size_t out_row) {
  const bool is_all = (kind == SubqueryKind::ALL_SUBQUERY);
  if (rhs.is_empty) {
    out->SetBool(out_row, is_all);
    return;
  }
  if (test_vec.IsNull(test_row)) {
    out->SetNull(out_row);
    return;
  }

  const Value lhs = test_vec.GetValue(test_row);
  for (const Value& v : rhs.rhs_values) {
    const bool matched = EvalQuantifiedComparison(op, lhs, v);
    if (!is_all && matched) {
      out->SetBool(out_row, true);
      return;
    }
    if (is_all && !matched) {
      out->SetBool(out_row, false);
      return;
    }
  }

  if (rhs.has_null) {
    out->SetNull(out_row);
  } else {
    out->SetBool(out_row, is_all);
  }
}

// Evaluates SQL 3-valued `test_val IN rhs`:
//   - empty RHS             -> FALSE (even when `test_val` is NULL)
//   - non-empty & test NULL -> NULL
//   - canonical key match   -> TRUE
//   - otherwise             -> `rhs.has_null ? NULL : FALSE`
void WriteInResultAtRow(const CachedSubqueryResult& rhs, const Vector& test_vec,
                        size_t test_row, Vector* out, size_t out_row,
                        std::string* scratch_key) {
  if (rhs.is_empty) {
    out->SetBool(out_row, false);
    return;
  }
  if (test_vec.IsNull(test_row)) {
    out->SetNull(out_row);
    return;
  }

  scratch_key->clear();
  AppendCanonicalVectorKey(test_vec, test_row, scratch_key);
  if (rhs.encoded_keys.contains(*scratch_key)) {
    out->SetBool(out_row, true);
    return;
  }

  if (rhs.has_null) {
    out->SetNull(out_row);
  } else {
    out->SetBool(out_row, false);
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// Cross-TU Entry Points
// -----------------------------------------------------------------------------

Status EvalOuterColumnRef(const PhysicalOuterColRefExpr& outer,
                          const DataChunk& chunk, Vector* out,
                          const ExecContext* ctx) {
  if (ctx == nullptr || ctx->state.outer_rows == nullptr ||
      outer.outer_depth == 0 ||
      outer.outer_depth > ctx->state.outer_rows->size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: missing/out-of-range outer_rows for outer "
        "column '" +
            outer.col_name + "'");
  }

  const std::vector<Value>& frame =
      (*ctx->state
            .outer_rows)[ctx->state.outer_rows->size() - outer.outer_depth];
  if (outer.outer_col_idx >= frame.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: PhysicalOuterColRefExpr outer_col_idx out of "
        "bounds for '" +
            outer.col_name + "'");
  }

  const Value& val = frame[outer.outer_col_idx];
  if (!val.IsNull() && val.Type() != outer.return_type) {
    if (val.Type().id == TypeId::NUMERIC &&
        outer.return_type.id == TypeId::NUMERIC) {
      auto rescaled = val.CastTo(outer.return_type,
                                 ctx != nullptr ? ctx->TimeZone() : nullptr);
      if (!rescaled.ok()) {
        return rescaled.status();
      }
      if (chunk.size() == 0) {
        out->Reset(0);
        return Status::Ok();
      }
      out->SetConstant(rescaled.value());
      return Status::Ok();
    }
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: PhysicalOuterColRefExpr type mismatch for '" +
            outer.col_name + "'");
  }

  if (chunk.size() == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  SetConstantPreservingType(out, val);
  return Status::Ok();
}

// Estimates total resident RAM owned by a `CachedSubqueryResult` (scalar/array
// payload, `rhs_values`, and `encoded_keys` hash-set strings + node overhead)
// for `SubqueryExecCache::tracker` accounting and `53200` OOM backpressure.
uint64_t EstimateCachedSubqueryResultBytes(
    const CachedSubqueryResult& res) noexcept {
  uint64_t bytes = static_cast<uint64_t>(sizeof(CachedSubqueryResult)) +
                   EstimateValueMemoryBytes(res.scalar_value);

  bytes += static_cast<uint64_t>(res.rhs_values.capacity()) * sizeof(Value);
  for (const Value& v : res.rhs_values) {
    bytes += EstimateValueMemoryBytes(v);
  }

  for (const std::string& k : res.encoded_keys) {
    bytes += static_cast<uint64_t>(sizeof(std::string) + k.size() + 48u);
  }
  return bytes;
}

Status EvalSubquery(const PhysicalSubqueryExpr& sub, const DataChunk& chunk,
                    Vector* out, const ExecContext* ctx,
                    const Vector* pre_eval_test_vec) {
  // Always enforce the precompiled-plan invariant up front, even on an empty
  // `DataChunk`, so an unlowered `PhysicalSubqueryExpr` never slips silently past.
  if (sub.compiled_plan == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: PhysicalSubqueryExpr missing precompiled "
        "PhysicalPlanNode (must be lowered by Planner::CreatePhysicalPlan)");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->config.txn == nullptr ||
      ctx->services.catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: ExecContext missing txn/catalog for subquery");
  }
  const PhysicalPlanNode& sub_plan = *sub.compiled_plan;

  std::optional<Vector> owned_test_vec;
  const Vector* test_vec_ptr = pre_eval_test_vec;
  const bool needs_test_expr = (sub.sub_kind == SubqueryKind::IN_SUBQUERY ||
                                sub.sub_kind == SubqueryKind::ANY_SUBQUERY ||
                                sub.sub_kind == SubqueryKind::ALL_SUBQUERY);
  if (needs_test_expr && test_vec_ptr == nullptr) {
    if (sub.test_expr == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSubqueryExpr(quantified) missing test_expr");
    }
    owned_test_vec.emplace(sub.test_expr->return_type, count);
    if (Status st = ExpressionExecutor::Evaluate(*sub.test_expr, chunk,
                                                 &*owned_test_vec, ctx);
        !st.ok()) {
      return st;
    }
    test_vec_ptr = &*owned_test_vec;
  }

  // Fast path: globally uncorrelated subqueries execute at most once per
  // query and cache their reduced outcome in `ctx->state.subquery_cache` (keyed by
  // `subquery_id`, gated strictly on `!sub.is_correlated` so subqueries that
  // skip an immediate parent to reference a grandparent are never mis-cached).
  if (!sub.is_correlated) {
    CachedSubqueryResult local_computed;
    std::shared_ptr<const CachedSubqueryResult> cached_owner;
    const CachedSubqueryResult* rhs = nullptr;

    if (ctx->state.subquery_cache != nullptr && sub.subquery_id != 0) {
      std::lock_guard<std::mutex> lk(ctx->state.subquery_cache->mu);
      auto it =
          ctx->state.subquery_cache->uncorrelated_results.find(sub.subquery_id);
      if (it != ctx->state.subquery_cache->uncorrelated_results.end()) {
        cached_owner = it->second;
        rhs = cached_owner.get();
      }
    }

    if (rhs == nullptr) {
      // Copy `*ctx` in full so shared `ExecContext` handles (`scheduler`,
      // `workload_budget`, `query_memory_pool`, etc.) propagate
      // automatically, clearing only `outer_rows` (uncorrelated) and
      // `runtime_filters` (fresh per plan).
      ExecContext uncorr_ctx = *ctx;
      uncorr_ctx.state.outer_rows = nullptr;
      uncorr_ctx.state.runtime_filters.reset();

      auto rows_res = RunSubqueryPlan(sub_plan, &uncorr_ctx);
      if (!rows_res.ok()) {
        return rows_res.status();
      }
      const LogicalType expected_rhs_type = (sub.test_expr != nullptr)
                                                ? sub.test_expr->return_type
                                                : sub.return_type;
      auto mat_res = MaterializeSubqueryResult(
          sub.sub_kind, expected_rhs_type, rows_res.value(),
          ctx != nullptr ? ctx->TimeZone() : nullptr, sub.json_absent_on_null,
          sub.json_elem_format);
      if (!mat_res.ok()) {
        return mat_res.status();
      }
      local_computed = std::move(mat_res).value();

      if (ctx->state.subquery_cache != nullptr && sub.subquery_id != 0) {
        const uint64_t est_bytes =
            EstimateCachedSubqueryResultBytes(local_computed);
        std::lock_guard<std::mutex> lk(ctx->state.subquery_cache->mu);

        // Double-check under `mu` BEFORE reserving so racing threads never
        // double-charge `SubqueryExecCache::tracker` or spuriously trip `53200`.
        auto it = ctx->state.subquery_cache->uncorrelated_results.find(
            sub.subquery_id);
        if (it != ctx->state.subquery_cache->uncorrelated_results.end()) {
          cached_owner = it->second;
          rhs = cached_owner.get();
        } else {
          if (!ctx->state.subquery_cache->tracker.TryReserveNonSpillable(
                  est_bytes)) {
            return Status::Error(
                SqlState::OUT_OF_MEMORY,
                "uncorrelated subquery cache exceeded max_query_memory_bytes");
          }
          cached_owner =
              std::make_shared<CachedSubqueryResult>(std::move(local_computed));
          ctx->state.subquery_cache->uncorrelated_results.emplace(
              sub.subquery_id, cached_owner);
          rhs = cached_owner.get();
        }
      } else {
        rhs = &local_computed;
      }
    }

    if (sub.sub_kind == SubqueryKind::EXISTS) {
      out->SetConstant(Value::MakeBool(rhs->exists));
      return Status::Ok();
    }
    if (sub.sub_kind == SubqueryKind::SCALAR ||
        sub.sub_kind == SubqueryKind::ARRAY ||
        sub.sub_kind == SubqueryKind::JSON_ARRAY) {
      SetConstantPreservingType(out, rhs->scalar_value);
      return Status::Ok();
    }

    if (rhs->is_empty) {
      out->SetConstant(
          Value::MakeBool(sub.sub_kind == SubqueryKind::ALL_SUBQUERY));
      return Status::Ok();
    }

    std::string scratch_key;
    auto write_row = [&](size_t test_row, Vector* dst, size_t dst_row) {
      if (sub.sub_kind == SubqueryKind::IN_SUBQUERY) {
        WriteInResultAtRow(*rhs, *test_vec_ptr, test_row, dst, dst_row,
                           &scratch_key);
      } else {
        WriteQuantifiedResultAtRow(sub.sub_kind, sub.compare_op, *rhs,
                                   *test_vec_ptr, test_row, dst, dst_row);
      }
    };

    if (test_vec_ptr->vector_type() == VectorType::CONSTANT) {
      Vector tmp(LogicalType{TypeId::BOOLEAN}, 1);
      write_row(0, &tmp, 0);
      out->SetConstant(tmp.GetValue(0));
      return Status::Ok();
    }

    out->Reset(count);
    for (size_t i = 0; i < count; ++i) {
      write_row(i, out, i);
    }
    return Status::Ok();
  }

  // Correlated path: append the current chunk's row onto the outer-row scope
  // stack and run the precompiled plan per outer row.
  std::vector<std::vector<Value>> outer_stack;
  if (ctx->state.outer_rows != nullptr) {
    outer_stack.reserve(ctx->state.outer_rows->size() + 1);
    outer_stack.insert(outer_stack.end(), ctx->state.outer_rows->begin(),
                       ctx->state.outer_rows->end());
  }
  outer_stack.emplace_back();

  const std::vector<LogicalType> chunk_types = chunk.types();

  // Copy `*ctx` in full so `scheduler`, `workload_budget`, `query_memory_pool`,
  // and all session pointers propagate into correlated inner plans; override
  // only `outer_rows`, `max_parallel_workers = 0` (avoiding per-row dispatch
  // churn), and fresh `runtime_filters`.
  ExecContext row_ctx = *ctx;
  row_ctx.state.outer_rows = &outer_stack;
  row_ctx.config.max_parallel_workers = 0;
  row_ctx.state.runtime_filters.reset();

  out->Reset(count);
  std::string scratch_key;

  for (size_t r = 0; r < count; ++r) {
    // Check cooperative cancellation once per outer row so correlated
    // subquery loops abort promptly without launching further inner pipelines.
    if (Status st = ctx->CheckCancelled(); !st.ok()) {
      return st;
    }

    outer_stack.back() = ExtractChunkRow(chunk, r, chunk_types);

    auto rows_res = RunSubqueryPlan(sub_plan, &row_ctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }
    const LogicalType expected_rhs_type = (sub.test_expr != nullptr)
                                              ? sub.test_expr->return_type
                                              : sub.return_type;
    auto mat_res = MaterializeSubqueryResult(
        sub.sub_kind, expected_rhs_type, rows_res.value(),
        ctx != nullptr ? ctx->TimeZone() : nullptr, sub.json_absent_on_null,
        sub.json_elem_format);
    if (!mat_res.ok()) {
      return mat_res.status();
    }

    const CachedSubqueryResult& row_res = mat_res.value();
    switch (sub.sub_kind) {
      case SubqueryKind::EXISTS:
        out->SetBool(r, row_res.exists);
        break;
      case SubqueryKind::SCALAR:
      case SubqueryKind::ARRAY:
      case SubqueryKind::JSON_ARRAY:
        out->SetValue(r, row_res.scalar_value);
        break;
      case SubqueryKind::IN_SUBQUERY:
        WriteInResultAtRow(row_res, *test_vec_ptr, r, out, r, &scratch_key);
        break;
      case SubqueryKind::ANY_SUBQUERY:
      case SubqueryKind::ALL_SUBQUERY:
        WriteQuantifiedResultAtRow(sub.sub_kind, sub.compare_op, row_res,
                                   *test_vec_ptr, r, out, r);
        break;
    }
  }

  return Status::Ok();
}

}  // namespace rocksql::expr_detail
