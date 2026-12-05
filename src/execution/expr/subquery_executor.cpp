// =============================================================================
// execution/expr/subquery_executor.cpp — Outer Column Refs & Subquery Eval
// =============================================================================
//
// Executes correlated outer-scope column references (`BoundOuterColRefExpr`)
// and expression subqueries (`BoundSubqueryExpr` for `EXISTS`, `IN_SUBQUERY`,
// `SCALAR`, and `ARRAY`):
//   - Consumes immutable `BoundSubqueryExpr::compiled_plan` pre-planned eagerly
//     by `Planner::CreatePhysicalPlan` (never invoking `Planner` at runtime).
//   - Evaluates globally uncorrelated subqueries (`!sub.is_correlated`) once
//     per query and caches their reduced `CachedSubqueryResult` in
//     `ctx->subquery_cache->uncorrelated_results`.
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

#include "common/text_utils.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"

namespace rocksql::expr_detail {
namespace {

// -----------------------------------------------------------------------------
// Precompiled Subquery Plan Execution & Result Materialization
// -----------------------------------------------------------------------------

// Executes a precompiled subquery physical plan under `ctx` and collects its
// materialized result rows. When `ctx->telemetry != nullptr` (`EXPLAIN
// ANALYZE`), `PipelineBuilder::BuildExecutor` borrows `ctx->telemetry` to
// accumulate this subplan's `actual_rows`, `elapsed_ms`, and `loops`.
Result<std::vector<std::vector<Value>>> RunSubqueryPlan(
    const PhysicalPlanNode& plan, const ExecContext* ctx) {
  const bool collect_telemetry = (ctx != nullptr && ctx->telemetry != nullptr);
  auto exec_res = PipelineBuilder::BuildExecutor(plan, ctx->txn, ctx->catalog,
                                                 collect_telemetry, ctx);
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
    SubqueryKind kind, LogicalType expected_scalar_type,
    const std::vector<std::vector<Value>>& rows) {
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
        auto cast_res = res.scalar_value.CastTo(expected_scalar_type);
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
            auto cast_res = row[0].CastTo(expected_scalar_type);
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
          auto cast_res = row[0].CastTo(expected_scalar_type);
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
      const LogicalType elem_type = arr_type.ArrayElemType();

      std::vector<Value> elems;
      elems.reserve(rows.size());
      for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].size() != 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ExpressionExecutor: ARRAY subquery returned wrong column count");
        }
        if (rows[i][0].IsNull()) {
          elems.push_back(Value::Null(elem_type));
          continue;
        }
        if (elem_type.id != TypeId::SQL_NULL &&
            elem_type.id != TypeId::INVALID && rows[i][0].Type() != elem_type) {
          auto cast_res = rows[i][0].CastTo(elem_type);
          if (!cast_res.ok()) {
            return cast_res.status();
          }
          elems.push_back(std::move(cast_res).value());
        } else {
          elems.push_back(rows[i][0]);
        }
      }
      res.scalar_value = Value::MakeArray(arr_type, std::move(elems));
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
  KeyCodec::EncodeValueAsc(test_vec.GetValue(test_row), scratch_key);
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

Status EvalOuterColumnRef(const BoundOuterColRefExpr& outer,
                          const DataChunk& chunk, Vector* out,
                          const ExecContext* ctx) {
  if (ctx == nullptr || ctx->outer_rows == nullptr || outer.outer_depth == 0 ||
      outer.outer_depth > ctx->outer_rows->size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: missing/out-of-range outer_rows for outer "
        "column '" +
            outer.col_name + "'");
  }

  const std::vector<Value>& frame =
      (*ctx->outer_rows)[ctx->outer_rows->size() - outer.outer_depth];
  if (outer.outer_col_idx >= frame.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: BoundOuterColRefExpr outer_col_idx out of "
        "bounds for '" +
            outer.col_name + "'");
  }

  const Value& val = frame[outer.outer_col_idx];
  if (!val.IsNull() && val.Type() != outer.return_type) {
    if (val.Type().id == TypeId::NUMERIC &&
        outer.return_type.id == TypeId::NUMERIC) {
      auto rescaled = val.CastTo(outer.return_type);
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
        "ExpressionExecutor: BoundOuterColRefExpr type mismatch for '" +
            outer.col_name + "'");
  }

  if (chunk.size() == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  SetConstantPreservingType(out, val);
  return Status::Ok();
}

Status EvalSubquery(const BoundSubqueryExpr& sub, const DataChunk& chunk,
                    Vector* out, const ExecContext* ctx,
                    const Vector* pre_eval_test_vec) {
  // Always enforce the precompiled-plan invariant up front, even on an empty
  // `DataChunk`, so an unlowered `BoundSubqueryExpr` never slips silently past.
  if (sub.compiled_plan == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: BoundSubqueryExpr missing precompiled "
        "PhysicalPlanNode (must be lowered by Planner::CreatePhysicalPlan)");
  }

  const size_t count = chunk.size();
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  if (ctx == nullptr || ctx->txn == nullptr || ctx->catalog == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ExpressionExecutor: ExecContext missing txn/catalog for subquery");
  }
  const PhysicalPlanNode& sub_plan = *sub.compiled_plan;

  std::optional<Vector> owned_test_vec;
  const Vector* test_vec_ptr = pre_eval_test_vec;
  const bool needs_test_expr =
      (sub.sub_kind == SubqueryKind::IN_SUBQUERY ||
       sub.sub_kind == SubqueryKind::ANY_SUBQUERY ||
       sub.sub_kind == SubqueryKind::ALL_SUBQUERY);
  if (needs_test_expr && test_vec_ptr == nullptr) {
    if (sub.test_expr == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "BoundSubqueryExpr(quantified) missing test_expr");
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
  // query and cache their reduced outcome in `ctx->subquery_cache` (keyed by
  // `subquery_id`, gated strictly on `!sub.is_correlated` so subqueries that
  // skip an immediate parent to reference a grandparent are never mis-cached).
  if (!sub.is_correlated) {
    CachedSubqueryResult computed;
    const CachedSubqueryResult* rhs = nullptr;

    if (ctx->subquery_cache != nullptr && sub.subquery_id != 0) {
      auto it =
          ctx->subquery_cache->uncorrelated_results.find(sub.subquery_id);
      if (it != ctx->subquery_cache->uncorrelated_results.end()) {
        rhs = &it->second;
      }
    }

    if (rhs == nullptr) {
      ExecContext uncorr_ctx;
      uncorr_ctx.params = ctx->params;
      uncorr_ctx.txn = ctx->txn;
      uncorr_ctx.catalog = ctx->catalog;
      // Preserve `subquery_cache`, cancellation/registry pointers, and
      // `lock_timeout_ms` across nested uncorrelated subqueries, while clearing
      // `outer_rows` since `!sub.is_correlated` binds zero outer refs.
      uncorr_ctx.subquery_cache = ctx->subquery_cache;
      uncorr_ctx.activity = ctx->activity;
      uncorr_ctx.session_registry = ctx->session_registry;
      uncorr_ctx.lock_timeout_ms = ctx->lock_timeout_ms;
      uncorr_ctx.telemetry = ctx->telemetry;
      uncorr_ctx.seq_state = ctx->seq_state;
      uncorr_ctx.txn_start_pg_usecs = ctx->txn_start_pg_usecs;
      uncorr_ctx.stmt_start_pg_usecs = ctx->stmt_start_pg_usecs;
      uncorr_ctx.memory_manager = ctx->memory_manager;
      uncorr_ctx.work_mem_bytes = ctx->work_mem_bytes;
      uncorr_ctx.spill_dir = ctx->spill_dir;
      uncorr_ctx.cte_registry = ctx->cte_registry;
      uncorr_ctx.work_table_registry = ctx->work_table_registry;
      uncorr_ctx.parallel_executor = ctx->parallel_executor;
      uncorr_ctx.max_parallel_workers = ctx->max_parallel_workers;
      uncorr_ctx.enable_runtime_filter = ctx->enable_runtime_filter;
      uncorr_ctx.enable_aqe = ctx->enable_aqe;
      uncorr_ctx.enable_spill_compression = ctx->enable_spill_compression;
      uncorr_ctx.min_parallel_rows = ctx->min_parallel_rows;
      uncorr_ctx.enable_hashjoin = ctx->enable_hashjoin;
      uncorr_ctx.enable_seqscan = ctx->enable_seqscan;

      auto rows_res = RunSubqueryPlan(sub_plan, &uncorr_ctx);
      if (!rows_res.ok()) {
        return rows_res.status();
      }
      const LogicalType expected_rhs_type =
          (sub.test_expr != nullptr) ? sub.test_expr->return_type
                                     : sub.return_type;
      auto mat_res = MaterializeSubqueryResult(sub.sub_kind, expected_rhs_type,
                                               rows_res.value());
      if (!mat_res.ok()) {
        return mat_res.status();
      }
      computed = std::move(mat_res).value();

      if (ctx->subquery_cache != nullptr && sub.subquery_id != 0) {
        auto [ins_it, inserted] =
            ctx->subquery_cache->uncorrelated_results.emplace(
                sub.subquery_id, std::move(computed));
        (void)inserted;
        rhs = &ins_it->second;
      } else {
        rhs = &computed;
      }
    }

    if (sub.sub_kind == SubqueryKind::EXISTS) {
      out->SetConstant(Value::MakeBool(rhs->exists));
      return Status::Ok();
    }
    if (sub.sub_kind == SubqueryKind::SCALAR ||
        sub.sub_kind == SubqueryKind::ARRAY) {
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
  if (ctx->outer_rows != nullptr) {
    outer_stack.reserve(ctx->outer_rows->size() + 1);
    outer_stack.insert(outer_stack.end(), ctx->outer_rows->begin(),
                       ctx->outer_rows->end());
  }
  outer_stack.emplace_back();

  const std::vector<LogicalType> chunk_types = chunk.types();

  ExecContext row_ctx;
  row_ctx.params = ctx->params;
  row_ctx.txn = ctx->txn;
  row_ctx.catalog = ctx->catalog;
  row_ctx.outer_rows = &outer_stack;
  row_ctx.subquery_cache = ctx->subquery_cache;
  row_ctx.activity = ctx->activity;
  row_ctx.session_registry = ctx->session_registry;
  row_ctx.lock_timeout_ms = ctx->lock_timeout_ms;
  row_ctx.telemetry = ctx->telemetry;
  row_ctx.seq_state = ctx->seq_state;
  row_ctx.txn_start_pg_usecs = ctx->txn_start_pg_usecs;
  row_ctx.stmt_start_pg_usecs = ctx->stmt_start_pg_usecs;
  row_ctx.memory_manager = ctx->memory_manager;
  row_ctx.work_mem_bytes = ctx->work_mem_bytes;
  row_ctx.spill_dir = ctx->spill_dir;
  row_ctx.cte_registry = ctx->cte_registry;
  row_ctx.work_table_registry = ctx->work_table_registry;
  row_ctx.parallel_executor = ctx->parallel_executor;
  // Disable inner parallelism inside per-row correlated loops to prevent
  // thread-dispatch churn on tiny inner subplans.
  row_ctx.max_parallel_workers = 0;
  row_ctx.enable_runtime_filter = ctx->enable_runtime_filter;
  row_ctx.enable_aqe = ctx->enable_aqe;
  row_ctx.enable_spill_compression = ctx->enable_spill_compression;
  row_ctx.min_parallel_rows = ctx->min_parallel_rows;
  row_ctx.enable_hashjoin = ctx->enable_hashjoin;
  row_ctx.enable_seqscan = ctx->enable_seqscan;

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
    const LogicalType expected_rhs_type =
        (sub.test_expr != nullptr) ? sub.test_expr->return_type
                                   : sub.return_type;
    auto mat_res = MaterializeSubqueryResult(sub.sub_kind, expected_rhs_type,
                                             rows_res.value());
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
