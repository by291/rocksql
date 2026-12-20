// =============================================================================
// optimizer/point_planner.cpp — Unified Point Key Matcher & Fast-Path Lowering
// =============================================================================
//
// Implements `PointPlanner::TryBuildPointSelectPlan` and
// `PointPlanner::TryBuildPointDmlPhysicalPlan` on top of a single shared
// `MatchUniquePointKey()` helper that matches top-level `AND` conjuncts against
// either the explicit primary key or any snapshot-visible unique secondary
// index (`idx.created_commit_ts <= opt_ctx.snapshot_read_ts`).
// =============================================================================

#include "optimizer/point_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "catalog/index_am.hpp"
#include "catalog/partition_directory.hpp"
#include "function/graph_query_provider.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/optimizer_internal.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

using optimizer_detail::AreColumnsCoveredBySecondaryIndex;
using optimizer_detail::ComputeExprProperties;
using optimizer_detail::IsHiddenRowIdColumn;
using optimizer_detail::kExprPropAggregate;
using optimizer_detail::kExprPropMayFaultCore;
using optimizer_detail::kExprPropOuterRef;
using optimizer_detail::kExprPropSubquery;
using optimizer_detail::kExprPropVolatile;
using optimizer_detail::kExprPropWindow;
using planner_detail::LowerContext;
using planner_detail::SlotMap;

// Returns true iff `expr` contains any disallowed structural construct
// (`SUBQUERY`, `OUTER_COLUMN_REF`, `AGGREGATE`, `GROUPING_FUNC`, `WINDOW`)
// that requires the full logical/physical planner.
[[nodiscard]] bool HasDisallowedPointExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  bool disallowed = false;
  VisitBoundExpr(*expr, [&disallowed](const BoundExpr& node) -> VisitControl {
    switch (node.kind) {
      case BoundExprKind::SUBQUERY:
      case BoundExprKind::OUTER_COLUMN_REF:
      case BoundExprKind::AGGREGATE:
      case BoundExprKind::GROUPING_FUNC:
      case BoundExprKind::GAPFILL_FUNC:
      case BoundExprKind::WINDOW:
        disallowed = true;
        return VisitControl::STOP;
      case BoundExprKind::SCALAR_FUNC: {
        const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
        // Native graph scalar built-ins require statement-scoped
        // `ExecGraphQueryAdapter` wiring from `PipelineBuilder` (not present on
        // the zero-pipeline `PointExecutor` fast path).
        if (sf.func != nullptr && IsGraphQueryBuiltinName(sf.func->name)) {
          disallowed = true;
          return VisitControl::STOP;
        }
        return VisitControl::CONTINUE;
      }
      default:
        return VisitControl::CONTINUE;
    }
  });
  return disallowed;
}

// Returns true iff `expr` is a valid scan-invariant point lookup key bound:
// contains zero local/outer column references, zero subqueries/aggregates/
// windows, and zero `VOLATILE` scalar functions.
[[nodiscard]] bool IsInvariantPointKeyExpr(const BoundExpr& expr) noexcept {
  bool valid = true;
  VisitBoundExpr(expr, [&valid](const BoundExpr& node) -> VisitControl {
    switch (node.kind) {
      case BoundExprKind::COLUMN_REF:
      case BoundExprKind::OUTER_COLUMN_REF:
      case BoundExprKind::SUBQUERY:
      case BoundExprKind::AGGREGATE:
      case BoundExprKind::GROUPING_FUNC:
      case BoundExprKind::GAPFILL_FUNC:
      case BoundExprKind::WINDOW:
        valid = false;
        return VisitControl::STOP;

      case BoundExprKind::SCALAR_FUNC: {
        const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
        if (sf.func == nullptr ||
            sf.func->volatility == FunctionVolatility::VOLATILE ||
            IsGraphQueryBuiltinName(sf.func->name)) {
          valid = false;
          return VisitControl::STOP;
        }
        return VisitControl::CONTINUE;
      }

      case BoundExprKind::CONSTANT:
      case BoundExprKind::PARAM:
      case BoundExprKind::UNARY:
      case BoundExprKind::BINARY:
      case BoundExprKind::BOOL:
      case BoundExprKind::NULL_TEST:
      case BoundExprKind::CAST:
      case BoundExprKind::CASE:
      case BoundExprKind::COALESCE:
      case BoundExprKind::JSON_EXPR:
        return VisitControl::CONTINUE;
    }

    valid = false;
    return VisitControl::STOP;
  });
  return valid;
}

// Flattens top-level `BoolOp::AND` conjuncts into non-owning leaf pointers in
// deterministic left-to-right order.
void FlattenAndConjuncts(const BoundExpr* expr,
                         std::vector<const BoundExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        FlattenAndConjuncts(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// Single extracted equality `table_col_idx = rhs_expr` bound to `table_index`.
struct MatchedColEq {
  uint32_t col_idx = 0;
  const BoundExpr* rhs_expr = nullptr;
  size_t conjunct_idx = 0;
};

// Inspects `conjunct` for `col = rhs` or `rhs = col` targeting `table_index`
// with exact type alignment (`KeyCodec` safety) and scan-invariant `rhs`.
[[nodiscard]] std::optional<MatchedColEq> TryExtractPointColEq(
    const BoundExpr& conjunct, const TableCatalogEntry& table,
    uint64_t table_index, size_t conjunct_idx) {
  if (conjunct.kind != BoundExprKind::BINARY) {
    return std::nullopt;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(conjunct);
  if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  auto try_side =
      [&](const BoundExpr& col_side,
          const BoundExpr& val_side) -> std::optional<MatchedColEq> {
    if (col_side.kind != BoundExprKind::COLUMN_REF) {
      return std::nullopt;
    }

    const auto& col_ref = static_cast<const BoundColumnRefExpr&>(col_side);
    if (!col_ref.binding.IsValid() ||
        col_ref.binding.table_index != table_index) {
      return std::nullopt;
    }

    const uint32_t col_idx = col_ref.binding.column_index;
    if (col_idx >= table.columns.size() ||
        IsHiddenRowIdColumn(table, col_idx)) {
      return std::nullopt;
    }

    const LogicalType& col_type = table.columns[col_idx].type;
    if (col_ref.return_type != col_type || val_side.return_type != col_type) {
      return std::nullopt;
    }

    if (!IsInvariantPointKeyExpr(val_side)) {
      return std::nullopt;
    }

    return MatchedColEq{col_idx, &val_side, conjunct_idx};
  };

  if (auto lhs_match = try_side(*bin.left, *bin.right); lhs_match.has_value()) {
    return lhs_match;
  }
  return try_side(*bin.right, *bin.left);
}

// Unified key-matching result shared between `TryBuildPointSelectPlan` and
// `TryBuildPointDmlPhysicalPlan` (`UPDATE` / `DELETE`).
struct UniquePointMatch {
  std::optional<IndexCatalogEntry> unique_index;
  std::vector<const BoundExpr*> key_bound_exprs;
  std::vector<const BoundExpr*> residual_conjuncts;
  bool is_covering = false;
};

// Collects every distinct base-table column index referenced under `table_index`
// within `expr` into `out_cols`. Returns false if any unexpected binding
// (`table_index` mismatch or out-of-range column index) is encountered.
[[nodiscard]] bool CollectReferencedTableCols(const BoundExpr* expr,
                                              uint64_t table_index,
                                              size_t max_cols,
                                              std::vector<uint32_t>* out_cols) {
  if (expr == nullptr) {
    return true;
  }

  bool ok = true;
  VisitBoundExpr(*expr, [&](const BoundExpr& node) -> VisitControl {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(node);
      if (!ref.binding.IsValid() || ref.binding.table_index != table_index ||
          ref.binding.column_index >= max_cols) {
        ok = false;
        return VisitControl::STOP;
      }
      out_cols->push_back(ref.binding.column_index);
    }
    return VisitControl::CONTINUE;
  });
  return ok;
}

// Unified PK + MVCC-visible unique secondary index matcher used by BOTH
// `TryBuildPointSelectPlan` and `TryBuildPointDmlPhysicalPlan`.
//
// Matching priority:
//   1. Explicit Primary Key (`!table.has_hidden_rowid && !pk_col_indices.empty()`)
//      when every PK column is equality-matched.
//   2. Snapshot-visible `UNIQUE` secondary indexes
//      (`idx.is_unique && idx.created_commit_ts <= snapshot_read_ts`) when every
//      key column is equality-matched. When `check_covering` is true and
//      multiple unique indexes match, prefers a covering unique index over a
//      non-covering one.
//
// Any extra conjuncts (including duplicate equalities on the same key column,
// such as `id = 1 AND id = 2`) are retained verbatim in `residual_conjuncts` so
// semantics stay 100% identical to `PhysicalFilter(PhysicalIndexScan)`.
[[nodiscard]] std::optional<UniquePointMatch> MatchUniquePointKey(
    const TableCatalogEntry& table, uint64_t table_index,
    const BoundExpr* where_expr, uint64_t snapshot_read_ts,
    bool check_covering = false,
    const std::vector<uint32_t>* base_needed_cols = nullptr) {
  if (where_expr == nullptr) {
    return std::nullopt;
  }

  std::vector<const BoundExpr*> conjuncts;
  FlattenAndConjuncts(where_expr, &conjuncts);
  if (conjuncts.empty()) {
    return std::nullopt;
  }

  // Record the first matched equality conjunct per base-table column index.
  ankerl::unordered_dense::map<uint32_t, MatchedColEq> col_to_eq;
  col_to_eq.reserve(conjuncts.size());

  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (conjuncts[i] == nullptr) {
      continue;
    }
    auto eq_opt = TryExtractPointColEq(*conjuncts[i], table, table_index, i);
    if (eq_opt.has_value() && !col_to_eq.contains(eq_opt->col_idx)) {
      col_to_eq.emplace(eq_opt->col_idx, *eq_opt);
    }
  }

  if (col_to_eq.empty()) {
    return std::nullopt;
  }

  auto build_match = [&](std::optional<IndexCatalogEntry> idx_opt,
                         std::span<const uint32_t> key_cols)
      -> std::optional<UniquePointMatch> {
    if (key_cols.empty()) {
      return std::nullopt;
    }

    std::vector<const BoundExpr*> key_exprs;
    key_exprs.reserve(key_cols.size());
    std::vector<uint8_t> consumed(conjuncts.size(), 0u);

    for (uint32_t kcol : key_cols) {
      const auto it = col_to_eq.find(kcol);
      if (it == col_to_eq.end()) {
        return std::nullopt;
      }
      key_exprs.push_back(it->second.rhs_expr);
      consumed[it->second.conjunct_idx] = 1u;
    }

    UniquePointMatch match;
    match.unique_index = std::move(idx_opt);
    match.key_bound_exprs = std::move(key_exprs);
    match.residual_conjuncts.reserve(conjuncts.size());
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (consumed[i] == 0u && conjuncts[i] != nullptr) {
        match.residual_conjuncts.push_back(conjuncts[i]);
      }
    }

    if (check_covering && match.unique_index.has_value() &&
        base_needed_cols != nullptr) {
      std::vector<uint32_t> all_needed = *base_needed_cols;
      for (const BoundExpr* res_c : match.residual_conjuncts) {
        if (!CollectReferencedTableCols(res_c, table_index,
                                        table.columns.size(), &all_needed)) {
          return std::nullopt;
        }
      }
      std::sort(all_needed.begin(), all_needed.end());
      all_needed.erase(std::unique(all_needed.begin(), all_needed.end()),
                       all_needed.end());
      match.is_covering = AreColumnsCoveredBySecondaryIndex(
          table, *match.unique_index, all_needed);
    }

    return match;
  };

  // Priority 1: Explicit Primary Key (clustered storage, single `txn->Get()`).
  if (!table.has_hidden_rowid && !table.pk_col_indices.empty()) {
    if (auto pk_match = build_match(std::nullopt, table.pk_col_indices);
        pk_match.has_value()) {
      return pk_match;
    }
  }

  // Priority 2: Snapshot-visible unique secondary indexes.
  std::optional<UniquePointMatch> best_unique;
  std::vector<uint32_t> idx_cols;
  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsPlainBtree() || !idx.is_unique || idx.key_columns.empty()) {
      continue;
    }
    // MVCC index visibility invariant: never scan an index whose backfill
    // committed after this statement's snapshot timestamp.
    if (idx.created_commit_ts > snapshot_read_ts) {
      continue;
    }

    idx_cols.clear();
    idx_cols.reserve(idx.key_columns.size());
    for (const IndexColumnDef& kc : idx.key_columns) {
      idx_cols.push_back(kc.col_idx);
    }

    auto cand = build_match(idx, idx_cols);
    if (!cand.has_value()) {
      continue;
    }

    if (!best_unique.has_value() ||
        (!best_unique->is_covering && cand->is_covering)) {
      best_unique = std::move(cand);
      if (!check_covering || best_unique->is_covering) {
        break;
      }
    }
  }

  return best_unique;
}

[[nodiscard]] uint32_t UserColumnCount(
    const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  return static_cast<uint32_t>(
      (table.has_hidden_rowid && total > 0) ? (total - 1) : total);
}

[[nodiscard]] std::vector<ColumnSchema> BuildDmlReturningSchema(
    const TableCatalogEntry& table, bool has_returning) {
  if (!has_returning) {
    return {};
  }
  const uint32_t user_cols = UserColumnCount(table);
  std::vector<ColumnSchema> out;
  out.reserve(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    out.push_back(ColumnSchema{table.columns[c].name, table.columns[c].type});
  }
  return out;
}

// Wraps a DML `PhysicalPlanNode` in a `PhysicalProjectionNode` when a
// `RETURNING` list is present (lowering against target user columns `0..U-1`).
[[nodiscard]] Result<std::unique_ptr<PhysicalPlanNode>>
WrapPhysicalDmlReturning(std::unique_ptr<PhysicalPlanNode> dml_node,
                         const TableCatalogEntry& table, uint64_t table_index,
                         const std::vector<BoundSelectItem>& returning_list,
                         const LowerContext& lctx) {
  if (returning_list.empty()) {
    return dml_node;
  }

  const uint32_t user_cols = UserColumnCount(table);
  SlotMap ret_slots;
  ret_slots.reserve(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    ret_slots.emplace(ColumnBinding{table_index, c}, c);
  }

  std::vector<std::unique_ptr<PhysicalExpr>> proj_exprs;
  std::vector<ColumnSchema> proj_schema;
  proj_exprs.reserve(returning_list.size());
  proj_schema.reserve(returning_list.size());

  for (const BoundSelectItem& item : returning_list) {
    if (item.expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "PointPlanner: null RETURNING expression");
    }
    auto lowered = LowerBoundExprToPhysical(item.expr.get(), ret_slots, lctx);
    if (!lowered.ok()) {
      return lowered.status();
    }
    proj_schema.push_back(ColumnSchema{item.name, item.expr->return_type});
    proj_exprs.push_back(std::move(lowered).value());
  }

  const double rows = dml_node->estimated_rows;
  const double cost = dml_node->estimated_cost;
  auto proj = std::make_unique<PhysicalProjectionNode>(
      std::move(proj_exprs), std::move(proj_schema), std::move(dml_node));
  proj->estimated_rows = rows;
  proj->estimated_cost = cost;
  return proj;
}

// Resolves a partitioned parent table to its unique matching concrete child
// partition when every partition key column is equality-bound to a non-param
// `BoundConstantExpr` (or `IS NULL`) in `where_expr`. Returns `nullptr` if any
// partition key depends on an unbound `BoundParamExpr`, is unconstrained, or
// routes to no partition (so generic cached plans are never poisoned with one
// child and unroutable queries fall back cleanly to empty `PhysicalValues`).
[[nodiscard]] std::shared_ptr<const TableCatalogEntry>
ResolveSinglePointPartitionChildFromWhere(const TableCatalogEntry& parent,
                                          uint64_t table_index,
                                          const BoundExpr* where_expr,
                                          const CatalogView& catalog) {
  if (!parent.IsPartitionedParent() || !parent.partition_spec.has_value() ||
      !catalog || where_expr == nullptr) {
    return nullptr;
  }
  auto dir = catalog.GetPartitionDirectory(parent.table_id);
  if (dir == nullptr || dir->PartitionCount() == 0) {
    return nullptr;
  }

  const PartitionSpec& spec = *parent.partition_spec;
  const size_t arity = spec.key_col_ids.size();
  std::vector<uint32_t> key_col_indices;
  key_col_indices.reserve(arity);
  for (uint32_t cid : spec.key_col_ids) {
    auto idx = parent.FindColumnIndexById(cid);
    if (!idx.has_value()) {
      return nullptr;
    }
    key_col_indices.push_back(*idx);
  }

  std::vector<const BoundExpr*> conjuncts;
  std::function<void(const BoundExpr*)> flatten = [&](const BoundExpr* e) {
    if (e == nullptr) {
      return;
    }
    if (e->kind == BoundExprKind::BOOL) {
      const auto& b = static_cast<const BoundBoolExpr&>(*e);
      if (b.op == BoolOp::AND) {
        for (const auto& a : b.args) {
          flatten(a.get());
        }
        return;
      }
    }
    conjuncts.push_back(e);
  };
  flatten(where_expr);

  std::vector<bool> bound_key(arity, false);
  std::vector<std::optional<Value>> key_vals(arity);

  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }
    if (c->kind == BoundExprKind::NULL_TEST) {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*c);
      if (nt.op == NullTestOp::IS_NULL && nt.arg != nullptr &&
          nt.arg->kind == BoundExprKind::COLUMN_REF) {
        const auto& ref = static_cast<const BoundColumnRefExpr&>(*nt.arg);
        if (ref.binding.table_index == table_index) {
          for (size_t k = 0; k < arity; ++k) {
            if (ref.binding.column_index == key_col_indices[k]) {
              bound_key[k] = true;
              key_vals[k] = std::nullopt;
              break;
            }
          }
        }
      }
      continue;
    }
    if (c->kind != BoundExprKind::BINARY) {
      continue;
    }
    const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
    if (bin.op != BinaryOp::EQ && bin.op != BinaryOp::IS_NOT_DISTINCT_FROM) {
      continue;
    }
    const BoundColumnRefExpr* ref = nullptr;
    const BoundExpr* rhs = nullptr;
    if (bin.left != nullptr && bin.left->kind == BoundExprKind::COLUMN_REF) {
      ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
      rhs = bin.right.get();
    } else if (bin.right != nullptr &&
               bin.right->kind == BoundExprKind::COLUMN_REF) {
      ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
      rhs = bin.left.get();
    }
    if (ref == nullptr || ref->binding.table_index != table_index ||
        rhs == nullptr || rhs->kind != BoundExprKind::CONSTANT) {
      continue;
    }
    for (size_t k = 0; k < arity; ++k) {
      if (ref->binding.column_index == key_col_indices[k]) {
        const Value& raw = static_cast<const BoundConstantExpr&>(*rhs).value;
        if (raw.IsNull()) {
          if (bin.op == BinaryOp::IS_NOT_DISTINCT_FROM) {
            if (bound_key[k] && key_vals[k].has_value()) {
              return nullptr;  // Contradiction (`k IS NOT DISTINCT FROM NULL` vs non-NULL).
            }
            bound_key[k] = true;
            key_vals[k] = std::nullopt;
          }
          break;
        }
        const LogicalType& target_t = parent.columns[key_col_indices[k]].type;
        std::optional<Value> coerced;
        if (raw.Type() == target_t) {
          coerced = raw;
        } else if (auto cast_r = raw.CastTo(target_t); cast_r.ok()) {
          coerced = std::move(cast_r).value();
        }
        if (coerced.has_value()) {
          if (bound_key[k]) {
            if (!key_vals[k].has_value() || *key_vals[k] != *coerced) {
              return nullptr;  // Contradiction (`k = a AND k = b`).
            }
          } else {
            bound_key[k] = true;
            key_vals[k] = std::move(*coerced);
          }
        }
        break;
      }
    }
  }

  for (size_t k = 0; k < arity; ++k) {
    if (!bound_key[k]) {
      return nullptr;
    }
  }

  std::vector<std::string> enc_bufs(arity);
  std::vector<std::optional<std::string_view>> enc_views(arity);
  for (size_t k = 0; k < arity; ++k) {
    if (key_vals[k].has_value() && !key_vals[k]->IsNull()) {
      KeyCodec::EncodeValueAsc(*key_vals[k], &enc_bufs[k]);
      enc_views[k] = enc_bufs[k];
    }
  }

  const uint32_t child_tid = dir->RouteRow(enc_views);
  if (child_tid == 0) {
    return nullptr;
  }
  auto child_res = catalog.GetTableById(child_tid);
  if (!child_res.ok() || child_res.value() == nullptr) {
    return nullptr;
  }
  return child_res.value();
}

// Returns true iff `child` carries extra child-local constraints, FKs, or
// expression/partial/GIN inline indexes not represented in `parent`'s bound
// DML lists — in which case DML `PointPlanner` falls back cleanly to the
// partition-aware DML sink that compiles child-local artifacts explicitly.
[[nodiscard]] bool ChildHasExtraUncompiledDmlArtifacts(
    const TableCatalogEntry& parent, const TableCatalogEntry& child) noexcept {
  if (child.check_constraints.size() != parent.check_constraints.size() ||
      child.foreign_keys.size() != parent.foreign_keys.size()) {
    return true;
  }
  for (const IndexCatalogEntry& idx : child.indexes) {
    if (!idx.IsInlineIndex()) {
      continue;
    }
    if (idx.IsGin() || idx.HasPredicate()) {
      return true;
    }
    for (const IndexColumnDef& kc : idx.key_columns) {
      if (kc.is_expression) {
        return true;
      }
    }
  }
  return false;
}

[[nodiscard]] Result<std::unique_ptr<PhysicalPlanNode>>
BuildPointInsertPhysicalPlan(const BoundInsert& ins,
                             const OptimizerContext& opt_ctx) {
  if (!ins.ctes.empty() || ins.source_query != nullptr ||
      ins.on_conflict.has_value() || ins.table == nullptr) {
    return std::unique_ptr<PhysicalPlanNode>{nullptr};
  }

  // For a partitioned parent, route a single-row literal `INSERT` directly to
  // its concrete child partition iff every partition key expression is a
  // constant `BoundConstantExpr`, no `GENERATED STORED` column is part of the
  // partition key, and the child has no extra uncompiled child-local
  // constraints or expression/partial/GIN indexes.
  std::shared_ptr<const TableCatalogEntry> target_table = ins.table;
  if (ins.table->IsPartitionedParent()) {
    if (ins.rows.size() != 1 || !ins.table->partition_spec.has_value() ||
        !opt_ctx.catalog) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
    auto dir = opt_ctx.catalog.GetPartitionDirectory(ins.table->table_id);
    if (dir == nullptr || dir->PartitionCount() == 0) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
    const PartitionSpec& spec = *ins.table->partition_spec;
    const size_t arity = spec.key_col_ids.size();
    std::vector<std::string> enc_bufs(arity);
    std::vector<std::optional<std::string_view>> enc_views(arity);
    for (size_t k = 0; k < arity; ++k) {
      auto col_idx = ins.table->FindColumnIndexById(spec.key_col_ids[k]);
      if (!col_idx.has_value() || *col_idx >= ins.rows[0].size() ||
          ins.table->columns[*col_idx].IsGenerated()) {
        return std::unique_ptr<PhysicalPlanNode>{nullptr};
      }
      const BoundExpr* cell = ins.rows[0][*col_idx].get();
      if (cell == nullptr || cell->kind != BoundExprKind::CONSTANT) {
        return std::unique_ptr<PhysicalPlanNode>{nullptr};
      }
      const Value& raw = static_cast<const BoundConstantExpr&>(*cell).value;
      if (!raw.IsNull()) {
        const LogicalType& target_t = ins.table->columns[*col_idx].type;
        if (raw.Type() == target_t) {
          KeyCodec::EncodeValueAsc(raw, &enc_bufs[k]);
        } else if (auto cast_r = raw.CastTo(target_t); cast_r.ok()) {
          KeyCodec::EncodeValueAsc(cast_r.value(), &enc_bufs[k]);
        } else {
          return std::unique_ptr<PhysicalPlanNode>{nullptr};
        }
        enc_views[k] = enc_bufs[k];
      }
    }
    const uint32_t child_tid = dir->RouteRow(enc_views);
    if (child_tid == 0) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
    auto child_res = opt_ctx.catalog.GetTableById(child_tid);
    if (!child_res.ok() || child_res.value() == nullptr ||
        ChildHasExtraUncompiledDmlArtifacts(*ins.table, *child_res.value())) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
    target_table = child_res.value();
  }

  const uint32_t user_cols = UserColumnCount(*ins.table);
  for (const auto& row : ins.rows) {
    if (row.size() != user_cols) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
    for (const auto& cell : row) {
      if (cell == nullptr || HasDisallowedPointExpr(cell.get())) {
        return std::unique_ptr<PhysicalPlanNode>{nullptr};
      }
    }
  }
  for (const BoundCheckConstraint& chk : ins.check_constraints) {
    if (HasDisallowedPointExpr(chk.expr.get())) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
  }
  for (const BoundSelectItem& item : ins.returning_list) {
    if (item.expr == nullptr || HasDisallowedPointExpr(item.expr.get())) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
  }

  LowerContext lctx;
  lctx.opt_ctx = opt_ctx;
  const SlotMap empty_slots;

  std::vector<ColumnSchema> values_schema;
  values_schema.reserve(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    values_schema.push_back(
        ColumnSchema{ins.table->columns[c].name, ins.table->columns[c].type});
  }

  std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> phys_rows;
  phys_rows.reserve(ins.rows.size());
  for (const auto& row : ins.rows) {
    std::vector<std::unique_ptr<PhysicalExpr>> phys_row;
    phys_row.reserve(row.size());
    for (const auto& cell : row) {
      auto lowered = LowerBoundExprToPhysical(cell.get(), empty_slots, lctx);
      if (!lowered.ok()) {
        return lowered.status();
      }
      phys_row.push_back(std::move(lowered).value());
    }
    phys_rows.push_back(std::move(phys_row));
  }

  const double est_rows = static_cast<double>(ins.rows.size());
  const double est_cost = std::max(1.0, est_rows);

  auto values_node = std::make_unique<PhysicalValuesNode>(
      std::move(values_schema), std::move(phys_rows));
  values_node->estimated_rows = est_rows;
  values_node->estimated_cost = est_cost;

  std::vector<PhysicalCheckConstraint> phys_checks;
  std::vector<CompiledGeneratedCol> phys_gen_cols;
  std::vector<CompiledInlineIndex> phys_inline_idxs;
  if (!ins.check_constraints.empty() || !ins.generated_cols.empty() ||
      !ins.inline_indexes.empty()) {
    SlotMap row_slots;
    row_slots.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      row_slots.emplace(ColumnBinding{ins.table_index, c}, c);
    }
    if (!ins.check_constraints.empty()) {
      auto checks_res =
          LowerCheckConstraints(ins.check_constraints, row_slots, lctx);
      if (!checks_res.ok()) {
        return checks_res.status();
      }
      phys_checks = std::move(checks_res).value();
    }
    if (!ins.generated_cols.empty()) {
      auto gen_res = LowerGeneratedCols(ins.generated_cols, row_slots, lctx);
      if (!gen_res.ok()) {
        return gen_res.status();
      }
      phys_gen_cols = std::move(gen_res).value();
    }
    if (!ins.inline_indexes.empty()) {
      auto idx_res = LowerInlineIndexes(ins.inline_indexes, row_slots, lctx);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      phys_inline_idxs = std::move(idx_res).value();
    }
  }

  std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
  if (ins.fk_cascade_exprs != nullptr) {
    auto fk_res = LowerFkCascadeExprMap(*ins.fk_cascade_exprs);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
        std::move(fk_res).value());
  }

  const bool has_returning = !ins.returning_list.empty();
  auto insert_node = std::make_unique<PhysicalInsertNode>(
      target_table, ins.column_indices, std::move(values_node), has_returning,
      BuildDmlReturningSchema(*target_table, has_returning), std::nullopt,
      std::move(phys_checks), std::move(phys_fk_exprs),
      std::move(phys_gen_cols), std::move(phys_inline_idxs));
  insert_node->estimated_rows = est_rows;
  insert_node->estimated_cost = est_cost;

  return WrapPhysicalDmlReturning(std::move(insert_node), *target_table,
                                  ins.table_index, ins.returning_list, lctx);
}

// Builds a non-covering full-table-width `PhysicalIndexScanNode` (plus
// optional residual `PhysicalFilterNode`) for point `UPDATE` / `DELETE`.
[[nodiscard]] Result<std::unique_ptr<PhysicalPlanNode>> BuildPointDmlScanChild(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const UniquePointMatch& match, const SlotMap& full_slots,
    const LowerContext& lctx) {
  const size_t total_cols = table->columns.size();
  std::vector<uint32_t> full_proj_cols;
  std::vector<ColumnSchema> full_schema;
  full_proj_cols.reserve(total_cols);
  full_schema.reserve(total_cols);
  for (uint32_t c = 0; c < static_cast<uint32_t>(total_cols); ++c) {
    full_proj_cols.push_back(c);
    full_schema.push_back(
        ColumnSchema{table->columns[c].name, table->columns[c].type});
  }

  const SlotMap empty_slots;
  PhysicalIndexScanSpec spec;
  spec.index = match.unique_index;
  spec.is_covering = false;
  spec.scan_direction = ScanDirection::FORWARD;

  PhysicalIndexScanRange rng;
  rng.is_point_lookup = true;
  rng.eq_prefix_exprs.reserve(match.key_bound_exprs.size());
  for (const BoundExpr* key_expr : match.key_bound_exprs) {
    auto lowered = LowerBoundExprToPhysical(key_expr, empty_slots, lctx);
    if (!lowered.ok()) {
      return lowered.status();
    }
    rng.eq_prefix_exprs.push_back(std::move(lowered).value());
  }
  spec.ranges.push_back(std::move(rng));

  const double scan_cost = match.unique_index.has_value()
                               ? (lctx.opt_ctx.config.cost.point_get_cost +
                                  lctx.opt_ctx.config.cost.random_page_cost)
                               : lctx.opt_ctx.config.cost.point_get_cost;

  std::unique_ptr<PhysicalPlanNode> cur =
      std::make_unique<PhysicalIndexScanNode>(
          table, std::move(spec), std::move(full_proj_cols), full_schema);
  cur->estimated_rows = 1.0;
  cur->estimated_cost = scan_cost;

  if (!match.residual_conjuncts.empty()) {
    std::vector<std::unique_ptr<PhysicalExpr>> phys_res;
    phys_res.reserve(match.residual_conjuncts.size());
    for (const BoundExpr* c : match.residual_conjuncts) {
      auto lowered = LowerBoundExprToPhysical(c, full_slots, lctx);
      if (!lowered.ok()) {
        return lowered.status();
      }
      phys_res.push_back(std::move(lowered).value());
    }
    auto res_pred = CombinePhysicalAndConjuncts(std::move(phys_res));
    auto filter_node = std::make_unique<PhysicalFilterNode>(
        std::move(res_pred), std::move(full_schema), std::move(cur));
    filter_node->estimated_rows = 1.0;
    filter_node->estimated_cost = scan_cost;
    cur = std::move(filter_node);
  }

  return cur;
}

[[nodiscard]] Result<std::unique_ptr<PhysicalPlanNode>>
BuildPointUpdatePhysicalPlan(const BoundUpdate& upd,
                             const OptimizerContext& opt_ctx) {
  if (!opt_ctx.config.toggles.enable_indexscan || !upd.ctes.empty() ||
      upd.from_ref != nullptr || upd.table == nullptr ||
      upd.where_expr == nullptr) {
    return std::unique_ptr<PhysicalPlanNode>{nullptr};
  }

  if (HasDisallowedPointExpr(upd.where_expr.get())) {
    return std::unique_ptr<PhysicalPlanNode>{nullptr};
  }
  for (const BoundUpdateAssignment& a : upd.assignments) {
    if (a.value == nullptr || HasDisallowedPointExpr(a.value.get())) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
  }
  for (const BoundCheckConstraint& chk : upd.check_constraints) {
    if (HasDisallowedPointExpr(chk.expr.get())) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
  }
  for (const BoundSelectItem& item : upd.returning_list) {
    if (item.expr == nullptr || HasDisallowedPointExpr(item.expr.get())) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
  }

  // For a partitioned parent, route directly to the single matching child iff
  // `SET` does NOT modify any partition key column (nor a generated partition
  // key), `where_expr` binds all partition keys to constants, and the child
  // has no extra uncompiled child-local constraints/indexes.
  std::shared_ptr<const TableCatalogEntry> target_table = upd.table;
  if (upd.table->IsPartitionedParent()) {
    if (!upd.table->partition_spec.has_value()) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
    const PartitionSpec& spec = *upd.table->partition_spec;
    for (uint32_t kcid : spec.key_col_ids) {
      auto kidx = upd.table->FindColumnIndexById(kcid);
      if (!kidx.has_value() || upd.table->columns[*kidx].IsGenerated()) {
        return std::unique_ptr<PhysicalPlanNode>{nullptr};
      }
      for (const BoundUpdateAssignment& a : upd.assignments) {
        if (a.col_idx == *kidx) {
          return std::unique_ptr<PhysicalPlanNode>{nullptr};
        }
      }
    }
    auto child = ResolveSinglePointPartitionChildFromWhere(
        *upd.table, upd.table_index, upd.where_expr.get(), opt_ctx.catalog);
    if (child == nullptr ||
        ChildHasExtraUncompiledDmlArtifacts(*upd.table, *child)) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
    target_table = std::move(child);
  }

  auto match_opt =
      MatchUniquePointKey(*target_table, upd.table_index, upd.where_expr.get(),
                          opt_ctx.snapshot_read_ts);
  if (!match_opt.has_value()) {
    return std::unique_ptr<PhysicalPlanNode>{nullptr};
  }

  LowerContext lctx;
  lctx.opt_ctx = opt_ctx;

  const size_t total_cols = target_table->columns.size();
  SlotMap full_slots;
  full_slots.reserve(total_cols);
  for (uint32_t c = 0; c < static_cast<uint32_t>(total_cols); ++c) {
    full_slots.emplace(ColumnBinding{upd.table_index, c}, c);
  }

  auto scan_res =
      BuildPointDmlScanChild(target_table, *match_opt, full_slots, lctx);
  if (!scan_res.ok()) {
    return scan_res.status();
  }
  std::unique_ptr<PhysicalPlanNode> child = std::move(scan_res).value();

  auto assigns_res = LowerUpdateAssignments(upd.assignments, full_slots, lctx);
  if (!assigns_res.ok()) {
    return assigns_res.status();
  }

  // EPQ invariant: retain the FULL `WHERE` predicate (not just residual) so
  // `READ COMMITTED` `CheckPostLockRow` re-checks key-column concurrent edits.
  auto epq_where_res =
      LowerBoundExprToPhysical(upd.where_expr.get(), full_slots, lctx);
  if (!epq_where_res.ok()) {
    return epq_where_res.status();
  }

  std::vector<PhysicalCheckConstraint> phys_checks;
  std::vector<CompiledGeneratedCol> phys_gen_cols;
  std::vector<CompiledInlineIndex> phys_inline_idxs;
  if (!upd.check_constraints.empty() || !upd.generated_cols.empty() ||
      !upd.inline_indexes.empty()) {
    const uint32_t user_cols = UserColumnCount(*upd.table);
    SlotMap row_slots;
    row_slots.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      row_slots.emplace(ColumnBinding{upd.table_index, c}, c);
    }
    if (!upd.check_constraints.empty()) {
      auto checks_res =
          LowerCheckConstraints(upd.check_constraints, row_slots, lctx);
      if (!checks_res.ok()) {
        return checks_res.status();
      }
      phys_checks = std::move(checks_res).value();
    }
    if (!upd.generated_cols.empty()) {
      auto gen_res = LowerGeneratedCols(upd.generated_cols, row_slots, lctx);
      if (!gen_res.ok()) {
        return gen_res.status();
      }
      phys_gen_cols = std::move(gen_res).value();
    }
    if (!upd.inline_indexes.empty()) {
      auto idx_res = LowerInlineIndexes(upd.inline_indexes, row_slots, lctx);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      phys_inline_idxs = std::move(idx_res).value();
    }
  }

  std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
  if (upd.fk_cascade_exprs != nullptr) {
    auto fk_res = LowerFkCascadeExprMap(*upd.fk_cascade_exprs);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
        std::move(fk_res).value());
  }

  const double child_cost = child->estimated_cost;
  const bool has_returning = !upd.returning_list.empty();
  auto update_node = std::make_unique<PhysicalUpdateNode>(
      target_table, std::move(assigns_res).value(), std::move(child),
      std::move(epq_where_res).value(), has_returning,
      BuildDmlReturningSchema(*target_table, has_returning),
      /*from_clause_flag=*/false, /*target_slots=*/std::vector<uint32_t>{},
      /*extra_ret_slots=*/std::vector<uint32_t>{}, std::move(phys_checks),
      std::move(phys_fk_exprs), std::move(phys_gen_cols),
      std::move(phys_inline_idxs));
  planner_detail::StampUpdateSkipDetoastColumns(update_node.get());
  update_node->estimated_rows = 1.0;
  update_node->estimated_cost = child_cost;

  return WrapPhysicalDmlReturning(std::move(update_node), *target_table,
                                  upd.table_index, upd.returning_list, lctx);
}

[[nodiscard]] Result<std::unique_ptr<PhysicalPlanNode>>
BuildPointDeletePhysicalPlan(const BoundDelete& del,
                             const OptimizerContext& opt_ctx) {
  if (!opt_ctx.config.toggles.enable_indexscan || !del.ctes.empty() ||
      del.using_ref != nullptr || del.table == nullptr ||
      del.where_expr == nullptr) {
    return std::unique_ptr<PhysicalPlanNode>{nullptr};
  }

  if (HasDisallowedPointExpr(del.where_expr.get())) {
    return std::unique_ptr<PhysicalPlanNode>{nullptr};
  }
  for (const BoundSelectItem& item : del.returning_list) {
    if (item.expr == nullptr || HasDisallowedPointExpr(item.expr.get())) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
  }

  std::shared_ptr<const TableCatalogEntry> target_table = del.table;
  if (del.table->IsPartitionedParent()) {
    auto child = ResolveSinglePointPartitionChildFromWhere(
        *del.table, del.table_index, del.where_expr.get(), opt_ctx.catalog);
    if (child == nullptr ||
        ChildHasExtraUncompiledDmlArtifacts(*del.table, *child)) {
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
    }
    target_table = std::move(child);
  }

  auto match_opt =
      MatchUniquePointKey(*target_table, del.table_index, del.where_expr.get(),
                          opt_ctx.snapshot_read_ts);
  if (!match_opt.has_value()) {
    return std::unique_ptr<PhysicalPlanNode>{nullptr};
  }

  LowerContext lctx;
  lctx.opt_ctx = opt_ctx;

  const size_t total_cols = target_table->columns.size();
  SlotMap full_slots;
  std::vector<uint32_t> target_col_slots;
  full_slots.reserve(total_cols);
  target_col_slots.reserve(total_cols);
  for (uint32_t c = 0; c < static_cast<uint32_t>(total_cols); ++c) {
    full_slots.emplace(ColumnBinding{del.table_index, c}, c);
    target_col_slots.push_back(c);
  }

  auto scan_res =
      BuildPointDmlScanChild(target_table, *match_opt, full_slots, lctx);
  if (!scan_res.ok()) {
    return scan_res.status();
  }
  std::unique_ptr<PhysicalPlanNode> child = std::move(scan_res).value();

  // EPQ invariant: retain the FULL `WHERE` predicate lowered against full
  // base-table slots `[0 .. total_cols - 1]`.
  auto epq_where_res =
      LowerBoundExprToPhysical(del.where_expr.get(), full_slots, lctx);
  if (!epq_where_res.ok()) {
    return epq_where_res.status();
  }

  std::vector<CompiledInlineIndex> phys_inline_idxs;
  if (!del.inline_indexes.empty()) {
    const uint32_t user_cols = UserColumnCount(*del.table);
    SlotMap row_slots;
    row_slots.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      row_slots.emplace(ColumnBinding{del.table_index, c}, c);
    }
    auto idx_res = LowerInlineIndexes(del.inline_indexes, row_slots, lctx);
    if (!idx_res.ok()) {
      return idx_res.status();
    }
    phys_inline_idxs = std::move(idx_res).value();
  }

  std::shared_ptr<const PhysicalFkCascadeExprMap> phys_fk_exprs;
  if (del.fk_cascade_exprs != nullptr) {
    auto fk_res = LowerFkCascadeExprMap(*del.fk_cascade_exprs);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    phys_fk_exprs = std::make_shared<const PhysicalFkCascadeExprMap>(
        std::move(fk_res).value());
  }

  const double child_cost = child->estimated_cost;
  const bool has_returning = !del.returning_list.empty();
  auto delete_node = std::make_unique<PhysicalDeleteNode>(
      target_table, std::move(child), std::move(epq_where_res).value(),
      has_returning, BuildDmlReturningSchema(*target_table, has_returning),
      /*from_clause_flag=*/false, std::move(target_col_slots),
      /*extra_ret_slots=*/std::vector<uint32_t>{}, std::move(phys_fk_exprs),
      std::move(phys_inline_idxs));
  delete_node->estimated_rows = 1.0;
  delete_node->estimated_cost = child_cost;

  return WrapPhysicalDmlReturning(std::move(delete_node), *target_table,
                                  del.table_index, del.returning_list, lctx);
}

}  // namespace

Result<std::unique_ptr<PointPlan>> PointPlanner::TryBuildPointSelectPlan(
    const BoundStatement& bound, const OptimizerContext& opt_ctx) {
  if (bound.kind != BoundStmtKind::SELECT ||
      !opt_ctx.config.toggles.enable_indexscan) {
    return std::unique_ptr<PointPlan>{nullptr};
  }

  const auto& sel = static_cast<const BoundSelect&>(bound);
  if (!sel.ctes.empty() || sel.set_op != ast::SetOpKind::NONE ||
      !sel.values_rows.empty() || sel.is_distinct || !sel.group_by.empty() ||
      !sel.grouping_sets.empty() || !sel.aggregates.empty() ||
      !sel.grouping_funcs.empty() || sel.gapfill_spec.has_value() ||
      !sel.gapfill_exprs.empty() || sel.having_expr != nullptr ||
      !sel.windows.empty() || !sel.row_locks.empty() ||
      sel.select_list.empty() || sel.where_expr == nullptr ||
      sel.from_ref == nullptr ||
      sel.from_ref->kind != BoundTableRefKind::BASE_TABLE) {
    return std::unique_ptr<PointPlan>{nullptr};
  }

  const auto& base_ref = static_cast<const BoundBaseTableRef&>(*sel.from_ref);
  if (base_ref.table == nullptr) {
    return std::unique_ptr<PointPlan>{nullptr};
  }

  // For a partitioned parent `SELECT`, resolve the unique concrete child
  // partition strictly from non-param `BoundConstantExpr` partition key
  // equalities so generic cached plans with `$1` partition keys never pin a
  // single child, while literal or custom-substituted point lookups stay on
  // the sub-millisecond `PointPlan` fast path!
  std::shared_ptr<const TableCatalogEntry> target_table = base_ref.table;
  if (base_ref.table->IsPartitionedParent()) {
    target_table = ResolveSinglePointPartitionChildFromWhere(
        *base_ref.table, base_ref.table_index, sel.where_expr.get(),
        opt_ctx.catalog);
    if (target_table == nullptr) {
      return std::unique_ptr<PointPlan>{nullptr};
    }
  }

  // Reject any expression containing subqueries, outer refs, aggregates, or
  // windows across WHERE, SELECT, LIMIT, and OFFSET.
  if (HasDisallowedPointExpr(sel.where_expr.get()) ||
      HasDisallowedPointExpr(sel.limit.get()) ||
      HasDisallowedPointExpr(sel.offset.get())) {
    return std::unique_ptr<PointPlan>{nullptr};
  }

  // `ORDER BY` over <= 1 row is trivially satisfied and can be elided ONLY
  // when every sort-key expression is pure and cannot raise a runtime fault or
  // invoke volatile functions.
  for (const BoundOrderByItem& ob : sel.order_by) {
    if (ob.expr == nullptr) {
      return std::unique_ptr<PointPlan>{nullptr};
    }
    const uint32_t props = ComputeExprProperties(ob.expr.get());
    if ((props &
         (kExprPropSubquery | kExprPropOuterRef | kExprPropAggregate |
          kExprPropWindow | kExprPropVolatile | kExprPropMayFaultCore)) != 0u) {
      return std::unique_ptr<PointPlan>{nullptr};
    }
  }

  // Collect all base-table column indices referenced by `select_list` up front
  // so `MatchUniquePointKey` can prefer covering unique secondary indexes.
  bool has_non_standard_bm25 = false;
  for (const IndexCatalogEntry& idx : target_table->indexes) {
    const Bm25IndexSpec* bm25 = idx.SpecAs<Bm25IndexSpec>();
    if (bm25 != nullptr && idx.created_commit_ts <= opt_ctx.snapshot_read_ts &&
        bm25->tokenizer != TextTokenizerKind::STANDARD) {
      has_non_standard_bm25 = true;
      break;
    }
  }
  auto contains_bm25_call = [](const BoundExpr* expr) -> bool {
    if (expr == nullptr) {
      return false;
    }
    bool found = false;
    VisitBoundExpr(*expr, [&](const BoundExpr& e) {
      if (found || e.kind != BoundExprKind::SCALAR_FUNC) {
        return;
      }
      const auto& fn = static_cast<const BoundScalarFuncExpr&>(e);
      if (fn.func != nullptr &&
          (fn.func->name == "bm25_match" || fn.func->name == "bm25_score")) {
        found = true;
      }
    });
    return found;
  };
  if (has_non_standard_bm25 && contains_bm25_call(sel.where_expr.get())) {
    return std::unique_ptr<PointPlan>{nullptr};
  }

  std::vector<uint32_t> select_needed_cols;
  for (const BoundSelectItem& item : sel.select_list) {
    if (item.expr == nullptr || HasDisallowedPointExpr(item.expr.get())) {
      return std::unique_ptr<PointPlan>{nullptr};
    }
    if (has_non_standard_bm25 && contains_bm25_call(item.expr.get())) {
      return std::unique_ptr<PointPlan>{nullptr};
    }
    if (!CollectReferencedTableCols(item.expr.get(), base_ref.table_index,
                                    base_ref.table->columns.size(),
                                    &select_needed_cols)) {
      return std::unique_ptr<PointPlan>{nullptr};
    }
  }

  auto match_opt = MatchUniquePointKey(
      *target_table, base_ref.table_index, sel.where_expr.get(),
      opt_ctx.snapshot_read_ts, /*check_covering=*/true, &select_needed_cols);
  if (!match_opt.has_value()) {
    return std::unique_ptr<PointPlan>{nullptr};
  }
  const UniquePointMatch& match = *match_opt;

  // Combine columns required by both `select_list` and `residual_conjuncts`
  // into deduplicated ascending `needed_col_indices`.
  std::vector<uint32_t> needed_cols = std::move(select_needed_cols);
  for (const BoundExpr* res_c : match.residual_conjuncts) {
    if (!CollectReferencedTableCols(res_c, base_ref.table_index,
                                    target_table->columns.size(),
                                    &needed_cols)) {
      return std::unique_ptr<PointPlan>{nullptr};
    }
  }
  std::sort(needed_cols.begin(), needed_cols.end());
  needed_cols.erase(std::unique(needed_cols.begin(), needed_cols.end()),
                    needed_cols.end());

  SlotMap needed_slots;
  needed_slots.reserve(needed_cols.size());
  for (uint32_t slot = 0; slot < static_cast<uint32_t>(needed_cols.size());
       ++slot) {
    needed_slots.emplace(ColumnBinding{base_ref.table_index, needed_cols[slot]},
                         slot);
  }

  LowerContext lctx;
  lctx.opt_ctx = opt_ctx;
  const SlotMap empty_slots;

  auto plan = std::make_unique<PointPlan>();
  plan->table = target_table;
  plan->unique_index = match.unique_index;
  plan->is_covering = match.is_covering;
  plan->needed_col_indices = std::move(needed_cols);

  plan->needed_col_types.reserve(plan->needed_col_indices.size());
  for (uint32_t col_idx : plan->needed_col_indices) {
    plan->needed_col_types.push_back(plan->table->columns[col_idx].type);
  }

  plan->full_table_types.reserve(plan->table->columns.size());
  for (const ColumnDef& col : plan->table->columns) {
    plan->full_table_types.push_back(col.type);
  }

  // Precompute secondary-index key metadata and covering slots once at plan
  // time so `ExecutePointSelect` performs zero per-query schema lookups.
  if (plan->unique_index.has_value()) {
    const IndexCatalogEntry& idx = *plan->unique_index;
    plan->max_index_created_commit_ts = idx.created_commit_ts;

    plan->idx_types.reserve(idx.key_columns.size());
    plan->idx_is_desc.reserve(idx.key_columns.size());
    for (const IndexColumnDef& kc : idx.key_columns) {
      plan->idx_types.push_back(plan->table->columns[kc.col_idx].type);
      plan->idx_is_desc.push_back(kc.is_desc);
    }

    plan->pk_types.reserve(plan->table->pk_col_indices.size());
    for (uint32_t pk_col : plan->table->pk_col_indices) {
      plan->pk_types.push_back(plan->table->columns[pk_col].type);
    }

    if (plan->is_covering) {
      plan->covering_slots.reserve(plan->needed_col_indices.size());
      for (uint32_t col_idx : plan->needed_col_indices) {
        bool found = false;
        for (uint32_t i = 0; i < static_cast<uint32_t>(idx.key_columns.size());
             ++i) {
          if (idx.key_columns[i].col_idx == col_idx) {
            plan->covering_slots.push_back(PointPlan::CoveringSlot{true, i});
            found = true;
            break;
          }
        }
        if (!found) {
          for (uint32_t p = 0;
               p < static_cast<uint32_t>(plan->table->pk_col_indices.size());
               ++p) {
            if (plan->table->pk_col_indices[p] == col_idx) {
              plan->covering_slots.push_back(PointPlan::CoveringSlot{false, p});
              found = true;
              break;
            }
          }
        }
        if (!found) {
          // Defensive fallback: should never happen when
          // `AreColumnsCoveredBySecondaryIndex` returned true.
          plan->is_covering = false;
          plan->covering_slots.clear();
          break;
        }
      }
    }
  }

  // Lower lookup key expressions (zero column references).
  plan->key_exprs.reserve(match.key_bound_exprs.size());
  for (const BoundExpr* key_expr : match.key_bound_exprs) {
    auto lowered = LowerBoundExprToPhysical(key_expr, empty_slots, lctx);
    if (!lowered.ok()) {
      return lowered.status();
    }
    plan->key_exprs.push_back(std::move(lowered).value());
  }

  // Lower optional residual `WHERE` conjuncts against `needed_slots`.
  if (!match.residual_conjuncts.empty()) {
    std::vector<std::unique_ptr<PhysicalExpr>> phys_res;
    phys_res.reserve(match.residual_conjuncts.size());
    for (const BoundExpr* c : match.residual_conjuncts) {
      auto lowered = LowerBoundExprToPhysical(c, needed_slots, lctx);
      if (!lowered.ok()) {
        return lowered.status();
      }
      phys_res.push_back(std::move(lowered).value());
    }
    plan->residual_filter = CombinePhysicalAndConjuncts(std::move(phys_res));
  }

  // Lower `SELECT` output expressions against `needed_slots`.
  plan->select_exprs.reserve(sel.select_list.size());
  plan->output_schema.reserve(sel.select_list.size());
  for (const BoundSelectItem& item : sel.select_list) {
    auto lowered =
        LowerBoundExprToPhysical(item.expr.get(), needed_slots, lctx);
    if (!lowered.ok()) {
      return lowered.status();
    }
    plan->select_exprs.push_back(std::move(lowered).value());
    plan->output_schema.push_back(
        ColumnSchema{item.name, item.expr->return_type});
  }

  // Lower optional `LIMIT` and `OFFSET` expressions (zero column references).
  if (sel.limit != nullptr) {
    auto lowered = LowerBoundExprToPhysical(sel.limit.get(), empty_slots, lctx);
    if (!lowered.ok()) {
      return lowered.status();
    }
    plan->limit_expr = std::move(lowered).value();
  }
  if (sel.offset != nullptr) {
    auto lowered =
        LowerBoundExprToPhysical(sel.offset.get(), empty_slots, lctx);
    if (!lowered.ok()) {
      return lowered.status();
    }
    plan->offset_expr = std::move(lowered).value();
  }

  plan->estimated_cost_micros =
      (plan->unique_index.has_value() && !plan->is_covering) ? 2u : 1u;

  return plan;
}

Result<std::unique_ptr<PhysicalPlanNode>>
PointPlanner::TryBuildPointDmlPhysicalPlan(const BoundStatement& bound,
                                           const OptimizerContext& opt_ctx) {
  switch (bound.kind) {
    case BoundStmtKind::INSERT:
      return BuildPointInsertPhysicalPlan(
          static_cast<const BoundInsert&>(bound), opt_ctx);

    case BoundStmtKind::UPDATE:
      return BuildPointUpdatePhysicalPlan(
          static_cast<const BoundUpdate&>(bound), opt_ctx);

    case BoundStmtKind::DELETE:
      return BuildPointDeletePhysicalPlan(
          static_cast<const BoundDelete&>(bound), opt_ctx);

    default:
      return std::unique_ptr<PhysicalPlanNode>{nullptr};
  }
}

}  // namespace rocksql
