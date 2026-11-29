// =============================================================================
// optimizer/index_selection.cpp — Stats-Aware Access-Path Costing & Selection
// =============================================================================
//
// Implements Pass 5 (`SelectIndexesInPlan` / `SelectIndexesInSubtree`) plus the
// covering-index detection helpers (`AreColumnsCoveredBySecondaryIndex`,
// `ComputeIsCovering`) shared with Pass 6 (`column_pruning.cpp`):
//
//   - Extracts single-column `=`, `<`, `<=`, `>`, `>=` predicates against
//     non-NULL typed constants over `LogicalGet` outputs (`col <op> const` or
//     flipped `const <op> col`).
//   - Evaluates Primary Key and every secondary/unique index candidate by
//     greedily matching leading equality key columns (`eq_prefix_values`), then
//     tightening optional `[range_low, range_high]` bounds on the next key
//     column.
//   - When `TableStats` are present in `Catalog`, compares candidates (and
//     `SeqScan` cutoff) using `CostModel::EstimateAndConjunctsSelectivity` and
//     `CostModel::EstimateIndexScanCost`, while always preferring single-row
//     PK point lookups (`est_rows <= 1`). Without stats, falls back
//     deterministically to M2 RBO priority rules.
//   - Tracks `parent_needed_positions` top-down so covering-index detection
//     (`no_extra_lookup`) sees only columns actually needed above the scan plus
//     any unconsumed residual filter columns.
// =============================================================================

#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <unordered_set>
#include <utility>
#include <vector>

#include "optimizer/cost_model.hpp"

namespace rocksql {

// =============================================================================
// Shared Secondary-Index Covering Helpers
// =============================================================================

namespace optimizer_detail {

bool AreColumnsCoveredBySecondaryIndex(
    const TableCatalogEntry& table, const IndexCatalogEntry& index,
    const std::vector<uint32_t>& table_col_indices) {
  std::unordered_set<uint32_t> covered_cols;
  covered_cols.reserve(index.key_columns.size() + table.pk_col_indices.size());

  for (const IndexColumnDef& kc : index.key_columns) {
    covered_cols.insert(kc.col_idx);
  }
  for (uint32_t pk_col : table.pk_col_indices) {
    covered_cols.insert(pk_col);
  }

  for (uint32_t col_idx : table_col_indices) {
    if (!covered_cols.contains(col_idx)) {
      return false;
    }
  }
  return true;
}

bool ComputeIsCovering(const TableCatalogEntry& table, const IndexScanSpec& spec,
                       const std::vector<uint32_t>& projected_col_indices) {
  if (!spec.index.has_value()) {
    return false;
  }
  return AreColumnsCoveredBySecondaryIndex(table, *spec.index,
                                           projected_col_indices);
}

}  // namespace optimizer_detail

// =============================================================================
// Pass 5: Predicate Extraction, Candidate Scoring & Access-Path Rewriting
// =============================================================================

namespace {

bool IsHiddenRowIdColumn(const TableCatalogEntry& table,
                         uint32_t col_idx) noexcept {
  return table.has_hidden_rowid && !table.columns.empty() &&
         col_idx == static_cast<uint32_t>(table.columns.size() - 1);
}

BinaryOp FlipComparison(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::LT:
      return BinaryOp::GT;
    case BinaryOp::LTE:
      return BinaryOp::GTE;
    case BinaryOp::GT:
      return BinaryOp::LT;
    case BinaryOp::GTE:
      return BinaryOp::LTE;
    default:
      return op;
  }
}

bool IsRangeOrEqOp(BinaryOp op) noexcept {
  return op == BinaryOp::EQ || op == BinaryOp::LT || op == BinaryOp::LTE ||
         op == BinaryOp::GT || op == BinaryOp::GTE;
}

struct ExtractedComparison {
  uint32_t table_col_idx = 0;
  BinaryOp op = BinaryOp::EQ;
  Value value;
};

std::optional<ExtractedComparison> TryExtractColComparison(
    const BoundExpr& expr, const LogicalGet& get) {
  if (expr.kind != BoundExprKind::BINARY || get.table == nullptr) {
    return std::nullopt;
  }

  const auto& bin = static_cast<const BoundBinaryExpr&>(expr);
  if (!IsRangeOrEqOp(bin.op) || bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const BoundColumnRefExpr* col_ref = nullptr;
  const BoundConstantExpr* const_expr = nullptr;
  BinaryOp norm_op = bin.op;

  if (bin.left->kind == BoundExprKind::COLUMN_REF &&
      bin.right->kind == BoundExprKind::CONSTANT) {
    col_ref = static_cast<const BoundColumnRefExpr*>(bin.left.get());
    const_expr = static_cast<const BoundConstantExpr*>(bin.right.get());
  } else if (bin.left->kind == BoundExprKind::CONSTANT &&
             bin.right->kind == BoundExprKind::COLUMN_REF) {
    const_expr = static_cast<const BoundConstantExpr*>(bin.left.get());
    col_ref = static_cast<const BoundColumnRefExpr*>(bin.right.get());
    norm_op = FlipComparison(bin.op);
  } else {
    return std::nullopt;
  }

  if (const_expr->value.IsNull() ||
      const_expr->value.Type().id == TypeId::SQL_NULL ||
      const_expr->value.Type().id == TypeId::INVALID) {
    return std::nullopt;
  }

  if (col_ref->return_type != const_expr->value.Type()) {
    return std::nullopt;
  }

  if (col_ref->col_idx >= get.projected_col_indices.size()) {
    return std::nullopt;
  }

  const uint32_t table_col_idx = get.projected_col_indices[col_ref->col_idx];
  if (table_col_idx >= get.table->columns.size() ||
      IsHiddenRowIdColumn(*get.table, table_col_idx)) {
    return std::nullopt;
  }

  if (get.table->columns[table_col_idx].type != col_ref->return_type) {
    return std::nullopt;
  }

  return ExtractedComparison{table_col_idx, norm_op, const_expr->value};
}

void TightenLowerBound(std::optional<IndexKeyBound>* low, const Value& val,
                       bool inclusive) {
  if (!low->has_value()) {
    *low = IndexKeyBound{val, inclusive};
    return;
  }

  const int cmp = CompareNonNullSqlValues(val, (*low)->value);
  if (cmp > 0 || (cmp == 0 && !inclusive && (*low)->inclusive)) {
    *low = IndexKeyBound{val, inclusive};
  }
}

void TightenUpperBound(std::optional<IndexKeyBound>* high, const Value& val,
                       bool inclusive) {
  if (!high->has_value()) {
    *high = IndexKeyBound{val, inclusive};
    return;
  }

  const int cmp = CompareNonNullSqlValues(val, (*high)->value);
  if (cmp < 0 || (cmp == 0 && !inclusive && (*high)->inclusive)) {
    *high = IndexKeyBound{val, inclusive};
  }
}

struct IndexCandidateEval {
  IndexScanSpec spec;
  std::vector<bool> consumed;
  size_t matched_prefix = 0;
  bool is_pk = false;
  bool is_pk_point = false;
  bool is_unique_point = false;
  bool no_extra_lookup = false;
  uint32_t tie_index_id = 0;
  double est_scan_rows = 0.0;
  double est_cost = 0.0;
};

std::optional<IndexCandidateEval> EvaluateIndexCandidate(
    const TableCatalogEntry& table,
    const std::optional<IndexCatalogEntry>& index,
    const std::vector<std::unique_ptr<BoundExpr>>& conjuncts,
    const std::vector<std::optional<ExtractedComparison>>& extracted,
    const LogicalGet& get,
    const std::set<uint32_t>& parent_needed_table_cols,
    const std::vector<ColumnStatSource>& get_col_sources,
    const std::optional<TableStats>& tbl_stats) {
  std::vector<uint32_t> key_cols;
  if (!index.has_value()) {
    if (table.has_hidden_rowid || table.pk_col_indices.empty()) {
      return std::nullopt;
    }
    key_cols = table.pk_col_indices;
  } else {
    if (index->key_columns.empty()) {
      return std::nullopt;
    }
    key_cols.reserve(index->key_columns.size());
    for (const IndexColumnDef& kc : index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  }

  IndexCandidateEval eval;
  eval.spec.index = index;
  eval.consumed.assign(conjuncts.size(), false);
  eval.is_pk = !index.has_value();
  eval.tie_index_id = eval.is_pk ? 0u : index->index_id;

  for (uint32_t key_col : key_cols) {
    std::optional<Value> eq_val;
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() || extracted[i]->table_col_idx != key_col ||
          extracted[i]->op != BinaryOp::EQ) {
        continue;
      }

      if (!eq_val.has_value()) {
        eq_val = extracted[i]->value;
        eval.spec.eq_prefix_values.push_back(*eq_val);
        eval.consumed[i] = true;
      } else if (CompareNonNullSqlValues(extracted[i]->value, *eq_val) == 0) {
        eval.consumed[i] = true;
      }
    }

    if (eq_val.has_value()) {
      continue;
    }

    // Once the equality prefix ends, consume any range bounds on this column
    // and stop matching deeper index key columns.
    for (size_t i = 0; i < extracted.size(); ++i) {
      if (!extracted[i].has_value() || extracted[i]->table_col_idx != key_col) {
        continue;
      }

      const BinaryOp op = extracted[i]->op;
      if (op == BinaryOp::GT || op == BinaryOp::GTE) {
        TightenLowerBound(&eval.spec.range_low, extracted[i]->value,
                          op == BinaryOp::GTE);
        eval.consumed[i] = true;
      } else if (op == BinaryOp::LT || op == BinaryOp::LTE) {
        TightenUpperBound(&eval.spec.range_high, extracted[i]->value,
                          op == BinaryOp::LTE);
        eval.consumed[i] = true;
      }
    }

    break;
  }

  const bool has_range =
      eval.spec.range_low.has_value() || eval.spec.range_high.has_value();
  eval.matched_prefix =
      eval.spec.eq_prefix_values.size() + (has_range ? 1u : 0u);
  if (eval.matched_prefix == 0) {
    return std::nullopt;
  }

  const bool unique_candidate = eval.is_pk || index->is_unique;
  eval.spec.is_point_lookup =
      !has_range &&
      eval.spec.eq_prefix_values.size() == key_cols.size() &&
      unique_candidate;

  eval.is_pk_point = eval.is_pk && eval.spec.is_point_lookup;
  eval.is_unique_point =
      !eval.is_pk && index->is_unique && eval.spec.is_point_lookup;

  if (eval.is_pk) {
    eval.no_extra_lookup = true;
  } else {
    std::set<uint32_t> needed_cols = parent_needed_table_cols;
    std::set<uint32_t> residual_positions;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (!eval.consumed[i]) {
        CollectReferencedColumns(conjuncts[i].get(), &residual_positions);
      }
    }
    for (uint32_t pos : residual_positions) {
      if (pos < get.projected_col_indices.size()) {
        needed_cols.insert(get.projected_col_indices[pos]);
      }
    }
    std::vector<uint32_t> needed_vec(needed_cols.begin(), needed_cols.end());
    eval.no_extra_lookup =
        optimizer_detail::AreColumnsCoveredBySecondaryIndex(table, *index,
                                                            needed_vec);
  }

  // Stats-aware cost calculation over the conjuncts enforced by this index.
  if (tbl_stats.has_value()) {
    std::vector<const BoundExpr*> consumed_exprs;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      if (eval.consumed[i]) {
        consumed_exprs.push_back(conjuncts[i].get());
      }
    }
    const double sel = CostModel::EstimateAndConjunctsSelectivity(
        consumed_exprs, get_col_sources);
    double est_rows = static_cast<double>(tbl_stats->row_count) * sel;
    if (eval.spec.is_point_lookup) {
      est_rows = std::min(est_rows, 1.0);
    }
    eval.est_scan_rows = est_rows;
    eval.est_cost =
        CostModel::EstimateIndexScanCost(est_rows, eval.no_extra_lookup);
  }

  return eval;
}

bool IsBetterM2RboCandidate(const IndexCandidateEval& a,
                            const IndexCandidateEval& b) noexcept {
  if (a.is_pk_point != b.is_pk_point) return a.is_pk_point;
  if (a.is_unique_point != b.is_unique_point) return a.is_unique_point;
  if (a.matched_prefix != b.matched_prefix) {
    return a.matched_prefix > b.matched_prefix;
  }
  if (a.no_extra_lookup != b.no_extra_lookup) return a.no_extra_lookup;
  const size_t a_eq = a.spec.eq_prefix_values.size();
  const size_t b_eq = b.spec.eq_prefix_values.size();
  if (a_eq != b_eq) return a_eq > b_eq;
  if (a.is_pk != b.is_pk) return a.is_pk;
  return a.tie_index_id < b.tie_index_id;
}

bool IsBetterCostedCandidate(const IndexCandidateEval& a,
                             const IndexCandidateEval& b,
                             bool has_stats) noexcept {
  if (!has_stats) {
    return IsBetterM2RboCandidate(a, b);
  }
  const bool a_pk1 = a.is_pk_point && a.est_scan_rows <= 1.0;
  const bool b_pk1 = b.is_pk_point && b.est_scan_rows <= 1.0;
  if (a_pk1 != b_pk1) {
    return a_pk1;
  }
  if (std::abs(a.est_cost - b.est_cost) > 1e-6) {
    return a.est_cost < b.est_cost;
  }
  return IsBetterM2RboCandidate(a, b);
}

std::set<uint32_t> MapPositionsToTableCols(
    const std::set<uint32_t>& positions, const LogicalGet& get) {
  std::set<uint32_t> out;
  for (uint32_t pos : positions) {
    if (pos < get.projected_col_indices.size()) {
      out.insert(get.projected_col_indices[pos]);
    }
  }
  return out;
}

std::unique_ptr<LogicalPlanNode> SelectBestIndexForGetFilter(
    std::unique_ptr<LogicalFilter> filter_owner,
    const std::set<uint32_t>* parent_needed_positions,
    bool preserve_all_columns, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  auto& get = static_cast<LogicalGet&>(*filter_owner->children[0]);
  if (get.table == nullptr || filter_owner->predicate == nullptr) {
    return filter_owner;
  }

  std::set<uint32_t> parent_needed_table_cols;
  if (preserve_all_columns) {
    for (uint32_t col_idx : get.projected_col_indices) {
      parent_needed_table_cols.insert(col_idx);
    }
  } else if (parent_needed_positions != nullptr) {
    parent_needed_table_cols =
        MapPositionsToTableCols(*parent_needed_positions, get);
  } else {
    for (uint32_t col_idx : get.projected_col_indices) {
      parent_needed_table_cols.insert(col_idx);
    }
  }

  std::vector<std::unique_ptr<BoundExpr>> conjuncts;
  FlattenAndConjuncts(filter_owner->predicate->Clone(), &conjuncts);

  std::vector<std::optional<ExtractedComparison>> extracted;
  extracted.reserve(conjuncts.size());
  for (const auto& c : conjuncts) {
    extracted.push_back(TryExtractColComparison(*c, get));
  }

  std::optional<TableStats> tbl_stats;
  if (catalog != nullptr) {
    tbl_stats = catalog->GetTableStats(get.table->table_id);
  }
  const bool has_stats = tbl_stats.has_value();
  const auto get_col_sources =
      CostModel::ResolveLogicalColumnSources(get, catalog);

  std::optional<IndexCandidateEval> best;
  auto consider = [&](const std::optional<IndexCatalogEntry>& idx_opt) {
    auto cand = EvaluateIndexCandidate(
        *get.table, idx_opt, conjuncts, extracted, get,
        parent_needed_table_cols, get_col_sources, tbl_stats);
    if (cand.has_value() &&
        (!best.has_value() ||
         IsBetterCostedCandidate(*cand, *best, has_stats))) {
      best = std::move(cand);
    }
  };

  consider(std::nullopt);
  for (const IndexCatalogEntry& idx : get.table->indexes) {
    // MVCC index snapshot safety (`created_commit_ts`): skip any secondary
    // index backfilled strictly after the caller's snapshot (`idx.created_commit_ts
    // > snapshot_read_ts`), falling back to `SeqScan` (or older indexes).
    // Uncommitted indexes in the creating transaction's own overlay carry
    // `created_commit_ts == 0` so RYOW scans succeed immediately.
    if (idx.created_commit_ts > snapshot_read_ts) {
      continue;
    }
    consider(idx);
  }

  if (!best.has_value()) {
    return filter_owner;
  }

  // Cost-based SeqScan vs IndexScan cutoff when TableStats is available:
  // compare `SeqScan (N * 1.0)` vs `IndexScan (est_rows * factor + 2.0)`,
  // while always keeping PK point lookups (`est_rows <= 1`).
  if (has_stats) {
    const double seq_cost =
        CostModel::EstimateSeqScanCost(static_cast<double>(tbl_stats->row_count));
    const bool always_prefer_pk =
        best->is_pk_point && best->est_scan_rows <= 1.0;
    if (!always_prefer_pk && best->est_cost > seq_cost) {
      return filter_owner;
    }
  }

  auto index_scan = std::make_unique<LogicalIndexScan>(
      get.table, std::move(best->spec), get.projected_col_indices, get.schema);

  std::vector<std::unique_ptr<BoundExpr>> residual;
  for (size_t i = 0; i < conjuncts.size(); ++i) {
    if (!best->consumed[i]) {
      residual.push_back(std::move(conjuncts[i]));
    }
  }

  if (residual.empty()) {
    return index_scan;
  }

  filter_owner->predicate = CombineAndConjuncts(std::move(residual));
  filter_owner->children[0] = std::move(index_scan);
  return filter_owner;
}

// Recursively selects the cheapest access path (`LogicalIndexScan` vs
// `LogicalGet`) for `Filter(Get)` subtrees while propagating `parent_needed`
// column positions down to accurately evaluate covering-index eligibility.
std::unique_ptr<LogicalPlanNode> SelectIndexesInSubtree(
    std::unique_ptr<LogicalPlanNode> node,
    const std::set<uint32_t>* parent_needed_positions,
    bool preserve_all_columns, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  if (node == nullptr) {
    return nullptr;
  }

  switch (node->kind) {
    case LogicalPlanKind::PROJECTION: {
      auto& proj = static_cast<LogicalProjection&>(*node);
      std::set<uint32_t> needed;
      for (const auto& expr : proj.expressions) {
        CollectReferencedColumns(expr.get(), &needed);
      }
      if (!proj.children.empty()) {
        proj.children[0] = SelectIndexesInSubtree(
            std::move(proj.children[0]), &needed, false, catalog,
            snapshot_read_ts);
      }
      return node;
    }

    case LogicalPlanKind::SUBQUERY: {
      auto& sub = static_cast<LogicalSubquery&>(*node);
      if (!sub.children.empty() && sub.children[0] != nullptr) {
        sub.children[0] = SelectIndexesInSubtree(
            std::move(sub.children[0]), parent_needed_positions,
            preserve_all_columns, catalog, snapshot_read_ts);
      }
      return node;
    }

    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(*node);
      std::set<uint32_t> needed;
      for (const auto& gb : agg.group_by) {
        CollectReferencedColumns(gb.get(), &needed);
      }
      for (const auto& a : agg.aggregates) {
        CollectReferencedColumns(a.get(), &needed);
      }
      if (!agg.children.empty()) {
        agg.children[0] = SelectIndexesInSubtree(
            std::move(agg.children[0]), &needed, false, catalog,
            snapshot_read_ts);
      }
      return node;
    }

    case LogicalPlanKind::SORT: {
      auto& sort = static_cast<LogicalSort&>(*node);
      std::set<uint32_t> needed;
      if (parent_needed_positions != nullptr) {
        needed = *parent_needed_positions;
      }
      for (const auto& ob : sort.order_by) {
        CollectReferencedColumns(ob.expr.get(), &needed);
      }
      if (!sort.children.empty()) {
        sort.children[0] = SelectIndexesInSubtree(
            std::move(sort.children[0]), &needed, preserve_all_columns, catalog,
            snapshot_read_ts);
      }
      return node;
    }

    case LogicalPlanKind::LIMIT: {
      if (!node->children.empty()) {
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), parent_needed_positions,
            preserve_all_columns, catalog, snapshot_read_ts);
      }
      return node;
    }

    case LogicalPlanKind::DISTINCT: {
      if (!node->children.empty() && node->children[0] != nullptr) {
        std::set<uint32_t> all_cols;
        for (uint32_t i = 0;
             i < static_cast<uint32_t>(node->children[0]->schema.size()); ++i) {
          all_cols.insert(i);
        }
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), &all_cols, preserve_all_columns,
            catalog, snapshot_read_ts);
      }
      return node;
    }

    case LogicalPlanKind::LOCK_ROWS: {
      auto& lr = static_cast<LogicalLockRows&>(*node);
      std::set<uint32_t> needed;
      if (parent_needed_positions != nullptr) {
        needed = *parent_needed_positions;
      }
      for (const RowLockPlanTarget& target : lr.targets) {
        for (uint32_t pk_pos : target.pk_col_positions) {
          needed.insert(pk_pos);
        }
      }
      if (!lr.children.empty() && lr.children[0] != nullptr) {
        lr.children[0] = SelectIndexesInSubtree(
            std::move(lr.children[0]),
            parent_needed_positions != nullptr ? &needed : nullptr,
            preserve_all_columns, catalog, snapshot_read_ts);
      }
      return node;
    }

    case LogicalPlanKind::JOIN: {
      auto& join = static_cast<LogicalJoin&>(*node);
      if (join.children.size() < 2 || join.children[0] == nullptr ||
          join.children[1] == nullptr) {
        return node;
      }
      const size_t left_w = join.children[0]->schema.size();
      const bool is_semi_anti =
          (join.join_type == JoinType::SEMI ||
           join.join_type == JoinType::ANTI);
      std::set<uint32_t> left_needed;
      std::set<uint32_t> right_needed;

      auto split_refs = [&](const std::set<uint32_t>& refs) {
        for (uint32_t pos : refs) {
          if (pos < left_w) {
            left_needed.insert(pos);
          } else {
            right_needed.insert(pos - static_cast<uint32_t>(left_w));
          }
        }
      };

      if (parent_needed_positions != nullptr) {
        split_refs(*parent_needed_positions);
      }
      std::set<uint32_t> cond_refs;
      CollectReferencedColumns(join.condition.get(), &cond_refs);
      split_refs(cond_refs);

      const bool left_preserve_all = is_semi_anti && preserve_all_columns;
      join.children[0] = SelectIndexesInSubtree(
          std::move(join.children[0]),
          left_preserve_all && parent_needed_positions == nullptr
              ? nullptr
              : &left_needed,
          left_preserve_all, catalog, snapshot_read_ts);
      join.children[1] = SelectIndexesInSubtree(
          std::move(join.children[1]), &right_needed, false, catalog,
          snapshot_read_ts);
      return node;
    }

    case LogicalPlanKind::UPDATE:
    case LogicalPlanKind::DELETE: {
      if (!node->children.empty()) {
        node->children[0] = SelectIndexesInSubtree(
            std::move(node->children[0]), nullptr, /*preserve_all=*/true,
            catalog, snapshot_read_ts);
      }
      return node;
    }

    case LogicalPlanKind::FILTER: {
      auto filter_owner = std::unique_ptr<LogicalFilter>(
          static_cast<LogicalFilter*>(node.release()));
      if (filter_owner->children.empty() ||
          filter_owner->children[0] == nullptr) {
        return filter_owner;
      }

      if (filter_owner->children[0]->kind != LogicalPlanKind::GET) {
        std::set<uint32_t> child_needed;
        if (parent_needed_positions != nullptr) {
          child_needed = *parent_needed_positions;
        }
        CollectReferencedColumns(filter_owner->predicate.get(), &child_needed);
        filter_owner->children[0] = SelectIndexesInSubtree(
            std::move(filter_owner->children[0]),
            parent_needed_positions != nullptr ? &child_needed : nullptr,
            preserve_all_columns, catalog, snapshot_read_ts);
        return filter_owner;
      }

      return SelectBestIndexForGetFilter(std::move(filter_owner),
                                         parent_needed_positions,
                                         preserve_all_columns, catalog,
                                         snapshot_read_ts);
    }

    case LogicalPlanKind::GET:
    case LogicalPlanKind::VIRTUAL_SCAN:
    case LogicalPlanKind::INDEX_SCAN:
    case LogicalPlanKind::TABLE_FUNC:
    case LogicalPlanKind::VALUES:
    case LogicalPlanKind::INSERT:
      return node;

    case LogicalPlanKind::UNION: {
      for (auto& ch : node->children) {
        if (ch != nullptr) {
          std::set<uint32_t> all_cols;
          for (uint32_t i = 0; i < static_cast<uint32_t>(ch->schema.size());
               ++i) {
            all_cols.insert(i);
          }
          ch = SelectIndexesInSubtree(std::move(ch), &all_cols, false, catalog,
                                      snapshot_read_ts);
        }
      }
      return node;
    }
  }

  return node;
}

}  // namespace

std::unique_ptr<LogicalPlanNode> SelectIndexesInPlan(
    std::unique_ptr<LogicalPlanNode> plan, const Catalog* catalog,
    uint64_t snapshot_read_ts) {
  return SelectIndexesInSubtree(std::move(plan), nullptr, false, catalog,
                                snapshot_read_ts);
}

}  // namespace rocksql
