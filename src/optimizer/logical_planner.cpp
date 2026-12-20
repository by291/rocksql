// =============================================================================
// optimizer/logical_planner.cpp — BoundStatement to LogicalPlanNode Builder
// =============================================================================
//
// Implements `LogicalPlanner::CreateLogicalPlan`, translating validated bound
// DML and query IR (`BoundInsert`, `BoundUpdate`, `BoundDelete`, `BoundSelect`)
// into an initial unoptimized `LogicalPlanNode` tree before RBO/CBO.
//
// Reading Order:
//   1. Leaf relation builders (`MakeFullTableGet`, `MakeUserTableGet`,
//      `MakeVirtualTableScan`, `BuildFromPlan`).
//   2. Aggregate / `ORDER BY` expression-rebinding helpers
//      (`RewriteAggOutputRefs`, `RewriteExprOnProjection`).
//   3. Focused statement & `SELECT` sub-builders (`BuildUnionPlan`,
//      `BuildValuesPlan`, `BuildAggregateAndHaving`,
//      `ResolveOrderByOnProjection`, `BuildSelectPlan`, `BuildInsertPlan`,
//      `BuildUpdatePlan`, `BuildDeletePlan`).
//   4. Public `LogicalPlanner::CreateLogicalPlan` dispatch entry point.
// =============================================================================

#include "optimizer/logical_planner.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/logical_planner_gapfill.hpp"
#include "optimizer/planner_internal.hpp"
#include "plan/plan_types.hpp"

namespace rocksql {
namespace {

using planner_detail::CloneAggList;
using planner_detail::CloneExprList;
using planner_detail::CloneOrderByItems;
using planner_detail::CloneUpdateAssignments;

// -----------------------------------------------------------------------------
// 0. CTE DAG Materialization Policy & Producer Builders
// -----------------------------------------------------------------------------

struct PlannerCteEntry {
  const BoundCteDef* def = nullptr;
  bool materialize = false;
};

using PlannerCteMap = ankerl::unordered_dense::map<uint64_t, PlannerCteEntry>;

// Live reachability statistics computed strictly from the active query/DML
// consumer in reverse topological CTE order so dead CTE chains (`c2` unused ->
// `c1` only referenced by `c2`) are never materialized or executed and never
// disable single-reference inlining for live CTEs.
struct LiveCteUsage {
  uint32_t ref_count = 0;
  bool referenced_in_subquery = false;
};

using LiveCteUsageMap = ankerl::unordered_dense::map<uint64_t, LiveCteUsage>;

Result<std::unique_ptr<LogicalPlanNode>> BuildSelectPlan(
    const BoundSelect& sel, const PlannerCteMap* cte_map);

void CountCteRefsInSelect(const BoundSelect& sel, bool in_subquery,
                          LiveCteUsageMap* out);
void CountCteRefsInSelectBody(const BoundSelect& sel, bool in_subquery,
                              LiveCteUsageMap* out);

void CountCteRefsInExpr(const BoundExpr* expr, bool /*in_subquery*/,
                        LiveCteUsageMap* out) {
  if (expr == nullptr) {
    return;
  }
  VisitBoundExpr(*expr, [&](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        // Crossing an expression subquery boundary (`EXISTS`/`IN`/scalar/
        // `ARRAY`) requires any referenced outer CTE to be materialized.
        CountCteRefsInSelect(*sub.subquery, /*in_subquery=*/true, out);
      }
    }
  });
}

void CountCteRefsInTableRef(const BoundTableRef* ref, bool in_subquery,
                            LiveCteUsageMap* out) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::CTE_SCAN: {
      const auto& cs = static_cast<const BoundCteScanRef&>(*ref);
      LiveCteUsage& u = (*out)[cs.cte_id];
      ++u.ref_count;
      if (in_subquery) {
        u.referenced_in_subquery = true;
      }
      return;
    }
    case BoundTableRefKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryTableRef&>(*ref);
      if (sub.subquery != nullptr) {
        CountCteRefsInSelect(*sub.subquery, in_subquery, out);
      }
      return;
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      CountCteRefsInTableRef(j.left.get(), in_subquery, out);
      CountCteRefsInTableRef(j.right.get(), in_subquery, out);
      CountCteRefsInExpr(j.condition.get(), in_subquery, out);
      return;
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      for (const auto& arg : tf.args) {
        CountCteRefsInExpr(arg.get(), in_subquery, out);
      }
      return;
    }
    case BoundTableRefKind::JSON_TABLE: {
      const auto& jt = static_cast<const BoundJsonTableRef&>(*ref);
      CountCteRefsInExpr(jt.context_expr.get(), in_subquery, out);
      for (const BoundJsonPassingArg& p : jt.passing) {
        CountCteRefsInExpr(p.expr.get(), in_subquery, out);
      }
      auto walk_plan = [&](auto& self,
                           const BoundJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (const BoundJsonTableColumn& col : plan->columns) {
          CountCteRefsInExpr(col.on_empty_expr.get(), in_subquery, out);
          CountCteRefsInExpr(col.on_error_expr.get(), in_subquery, out);
        }
        for (const auto& child : plan->nested_children) {
          self(self, child.get());
        }
      };
      walk_plan(walk_plan, jt.root_plan.get());
      return;
    }
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
    case BoundTableRefKind::WORK_TABLE:
      return;
  }
}

void PropagateLiveCteRefs(const std::vector<std::unique_ptr<BoundCteDef>>& ctes,
                          bool in_subquery, LiveCteUsageMap* out) {
  for (const auto& it : std::views::reverse(ctes)) {
    const BoundCteDef* cte = it.get();
    if (cte == nullptr) {
      continue;
    }
    const auto u_it = out->find(cte->cte_id);
    if (u_it == out->end() || u_it->second.ref_count == 0) {
      // Unreachable dead CTE: do not walk its body so upstream CTEs referenced
      // solely by dead CTEs stay at `ref_count == 0`.
      continue;
    }

    if (cte->query != nullptr) {
      CountCteRefsInSelect(*cte->query, in_subquery, out);
    }
    if (cte->anchor_query != nullptr) {
      CountCteRefsInSelect(*cte->anchor_query, in_subquery, out);
    }
    if (cte->recursive_query != nullptr) {
      CountCteRefsInSelect(*cte->recursive_query, in_subquery, out);
    }
    for (const BoundOrderByItem& ob : cte->recursive_order_by) {
      CountCteRefsInExpr(ob.expr.get(), in_subquery, out);
    }
    CountCteRefsInExpr(cte->recursive_limit.get(), in_subquery, out);
    CountCteRefsInExpr(cte->recursive_offset.get(), in_subquery, out);
  }
}

void CountCteRefsInSelectBody(const BoundSelect& sel, bool in_subquery,
                              LiveCteUsageMap* out) {
  if (sel.set_left != nullptr) {
    CountCteRefsInSelect(*sel.set_left, in_subquery, out);
  }
  if (sel.set_right != nullptr) {
    CountCteRefsInSelect(*sel.set_right, in_subquery, out);
  }
  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      CountCteRefsInExpr(cell.get(), in_subquery, out);
    }
  }
  CountCteRefsInTableRef(sel.from_ref.get(), in_subquery, out);
  CountCteRefsInExpr(sel.where_expr.get(), in_subquery, out);
  for (const BoundSelectItem& item : sel.select_list) {
    CountCteRefsInExpr(item.expr.get(), in_subquery, out);
  }
  for (const auto& gb : sel.group_by) {
    CountCteRefsInExpr(gb.get(), in_subquery, out);
  }
  for (const auto& agg : sel.aggregates) {
    CountCteRefsInExpr(agg.get(), in_subquery, out);
  }
  for (const auto& gf : sel.grouping_funcs) {
    CountCteRefsInExpr(gf.get(), in_subquery, out);
  }
  CountCteRefsInExpr(sel.having_expr.get(), in_subquery, out);
  for (const auto& w : sel.windows) {
    CountCteRefsInExpr(w.get(), in_subquery, out);
  }
  for (const BoundOrderByItem& ob : sel.order_by) {
    CountCteRefsInExpr(ob.expr.get(), in_subquery, out);
  }
  CountCteRefsInExpr(sel.limit.get(), in_subquery, out);
  CountCteRefsInExpr(sel.offset.get(), in_subquery, out);
}

void CountCteRefsInSelect(const BoundSelect& sel, bool in_subquery,
                          LiveCteUsageMap* out) {
  CountCteRefsInSelectBody(sel, in_subquery, out);
  if (!sel.ctes.empty()) {
    PropagateLiveCteRefs(sel.ctes, in_subquery, out);
  }
}

// PostgreSQL 12+ CTE materialization policy using live reachability counts:
//   - Dead CTE (`usage.ref_count == 0`): never materialize or execute.
//   - Explicit `NOT MATERIALIZED` (non-recursive): inline (already handled in
//     Binder, never reaches here as `BoundCteScanRef`).
//   - Explicit `MATERIALIZED`: always materialize once into a `LogicalCteAnchor`.
//   - Recursive CTE: inline as `LogicalRecursiveUnion` when referenced once
//     from the outer query without `AS MATERIALIZED` and without crossing an
//     expression subquery (so outer `LIMIT` terminates infinite recursion
//     immediately via lazy streaming); otherwise materialize once so multi-ref
//     and subquery consumers share the fixpoint result.
//   - Non-recursive `DEFAULT`: materialize iff `ref_count >= 2`, contains a
//     `VOLATILE` function (`nextval`, `random`, etc.), or is referenced inside
//     an expression subquery (`EXISTS` / `IN` / scalar / `ARRAY`).
[[nodiscard]] bool ShouldMaterializeCte(const BoundCteDef& cte,
                                        const LiveCteUsage& usage) noexcept {
  if (usage.ref_count == 0) {
    return false;
  }
  if (cte.is_recursive) {
    return cte.materialize == ast::CteMaterialize::MATERIALIZED ||
           usage.ref_count >= 2 || usage.referenced_in_subquery;
  }
  if (cte.materialize == ast::CteMaterialize::NOT_MATERIALIZED) {
    return false;
  }
  if (cte.materialize == ast::CteMaterialize::MATERIALIZED) {
    return true;
  }
  return usage.ref_count >= 2 || cte.contains_volatile ||
         usage.referenced_in_subquery;
}

// Aligns a set-operation or recursive-union branch plan to `target_schema`
// types by wrapping a `LogicalProjection` with explicit `BoundCastExpr`s only
// when any column type differs.
std::unique_ptr<LogicalPlanNode> AlignBranchToSchema(
    std::unique_ptr<LogicalPlanNode> branch,
    const std::vector<ColumnSchema>& target_schema) {
  if (branch->schema.size() != target_schema.size()) {
    return branch;
  }

  bool needs_cast = false;
  for (size_t i = 0; i < target_schema.size(); ++i) {
    if (branch->schema[i].type != target_schema[i].type) {
      needs_cast = true;
      break;
    }
  }
  if (!needs_cast) {
    return branch;
  }

  std::vector<std::unique_ptr<BoundExpr>> cast_exprs;
  cast_exprs.reserve(target_schema.size());
  for (size_t i = 0; i < target_schema.size(); ++i) {
    const ColumnBinding branch_binding =
        (i < branch->bindings.size()) ? branch->bindings[i] : ColumnBinding{};
    auto ref = std::make_unique<BoundColumnRefExpr>(
        branch_binding, branch->schema[i].type, branch->schema[i].name);
    if (branch->schema[i].type != target_schema[i].type) {
      cast_exprs.push_back(std::make_unique<BoundCastExpr>(
          std::move(ref), target_schema[i].type));
    } else {
      cast_exprs.push_back(std::move(ref));
    }
  }
  return std::make_unique<LogicalProjection>(std::move(cast_exprs),
                                             target_schema, std::move(branch),
                                             AllocateTableIndex());
}

// Builds the producer logical plan for `cte` (either a non-recursive
// `BoundSelect` or a `LogicalRecursiveUnion` with optional `ORDER BY` /
// `LIMIT` / `OFFSET`), using `cte_map` for references to preceding/outer CTEs.
Result<std::unique_ptr<LogicalPlanNode>> BuildCteProducerPlan(
    const BoundCteDef& cte, const PlannerCteMap* cte_map) {
  std::vector<ColumnSchema> cte_schema;
  cte_schema.reserve(cte.col_names.size());
  for (size_t i = 0; i < cte.col_names.size(); ++i) {
    const LogicalType t = (i < cte.col_types.size())
                              ? cte.col_types[i]
                              : LogicalType{TypeId::SQL_NULL};
    cte_schema.push_back(ColumnSchema{cte.col_names[i], t});
  }

  if (!cte.is_recursive) {
    if (cte.query == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Planner: non-recursive BoundCteDef missing query");
    }
    auto plan_res = BuildSelectPlan(*cte.query, cte_map);
    if (!plan_res.ok()) {
      return plan_res.status();
    }
    std::unique_ptr<LogicalPlanNode> prod = std::move(plan_res.value());
    for (size_t i = 0; i < prod->schema.size() && i < cte.col_names.size();
         ++i) {
      prod->schema[i].name = cte.col_names[i];
    }
    return prod;
  }

  if (cte.anchor_query == nullptr || cte.recursive_query == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner: recursive BoundCteDef missing anchor or recursive query");
  }

  auto anchor_res = BuildSelectPlan(*cte.anchor_query, cte_map);
  if (!anchor_res.ok()) {
    return anchor_res.status();
  }
  auto rec_res = BuildSelectPlan(*cte.recursive_query, cte_map);
  if (!rec_res.ok()) {
    return rec_res.status();
  }

  const uint64_t rec_tbl_idx =
      (cte.recursive_output_table_index != ColumnBinding::kInvalidTableIndex)
          ? cte.recursive_output_table_index
          : AllocateTableIndex();

  std::unique_ptr<LogicalPlanNode> cur =
      std::make_unique<LogicalRecursiveUnion>(
          cte.cte_id, cte.name, cte.union_all, cte_schema,
          AlignBranchToSchema(std::move(anchor_res.value()), cte_schema),
          AlignBranchToSchema(std::move(rec_res.value()), cte_schema),
          rec_tbl_idx);

  if (!cte.recursive_order_by.empty()) {
    cur = std::make_unique<LogicalSort>(
        CloneOrderByItems(cte.recursive_order_by), std::move(cur));
  }
  if (cte.recursive_limit != nullptr || cte.recursive_offset != nullptr) {
    cur = std::make_unique<LogicalLimit>(
        cte.recursive_limit ? cte.recursive_limit->Clone() : nullptr,
        cte.recursive_offset ? cte.recursive_offset->Clone() : nullptr,
        std::move(cur));
  }
  return cur;
}

// Registers `ctes` into `local_map` (inheriting any `outer_map`) using exact
// live reachability `live_usage`, and wraps `consumer` with `LogicalCteAnchor`
// nodes for every live materialized CTE in reverse topological order.
PlannerCteMap BuildScopedCteMap(
    const std::vector<std::unique_ptr<BoundCteDef>>& ctes,
    const LiveCteUsageMap& live_usage, const PlannerCteMap* outer_map) {
  PlannerCteMap local_map;
  if (outer_map != nullptr) {
    local_map = *outer_map;
  }
  for (const auto& cte : ctes) {
    if (cte == nullptr) {
      continue;
    }
    LiveCteUsage u;
    if (const auto it = live_usage.find(cte->cte_id); it != live_usage.end()) {
      u = it->second;
    }
    local_map[cte->cte_id] =
        PlannerCteEntry{cte.get(), ShouldMaterializeCte(*cte, u)};
  }
  return local_map;
}

Result<std::unique_ptr<LogicalPlanNode>> WrapWithCteAnchors(
    const std::vector<std::unique_ptr<BoundCteDef>>& ctes,
    const PlannerCteMap& local_map, std::unique_ptr<LogicalPlanNode> consumer) {
  for (const auto& it : std::views::reverse(ctes)) {
    const BoundCteDef* cte = it.get();
    if (cte == nullptr) {
      continue;
    }
    const auto map_it = local_map.find(cte->cte_id);
    if (map_it == local_map.end() || !map_it->second.materialize) {
      continue;
    }
    auto prod_res = BuildCteProducerPlan(*cte, &local_map);
    if (!prod_res.ok()) {
      return prod_res.status();
    }
    const bool is_explicit_mat =
        (cte->materialize == ast::CteMaterialize::MATERIALIZED);
    consumer = std::make_unique<LogicalCteAnchor>(
        cte->cte_id, cte->name, cte->is_recursive, std::move(prod_res.value()),
        std::move(consumer), is_explicit_mat);
  }
  return consumer;
}

// -----------------------------------------------------------------------------
// 1. Leaf Relation & FROM-Tree Builders
// -----------------------------------------------------------------------------

uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

// Builds an unpruned `LogicalGet` emitting ALL `table->columns.size()` columns
// (including hidden `_rowid` when `table->has_hidden_rowid` is true) for
// `UPDATE` / `DELETE` pipelines.
std::vector<BoundCheckConstraint> CloneTableCheckConstraints(
    const std::vector<BoundCheckConstraint>& src) {
  std::vector<BoundCheckConstraint> out;
  out.reserve(src.size());
  for (const BoundCheckConstraint& chk : src) {
    out.push_back(chk.Clone());
  }
  return out;
}

std::unique_ptr<LogicalGet> MakeFullTableGet(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t table_index,
    const std::vector<BoundCheckConstraint>* checks = nullptr,
    bool include_partition_id = false) {
  const uint32_t total_cols = static_cast<uint32_t>(table->columns.size());
  const bool emit_part_id =
      include_partition_id && table->IsPartitionedParent();
  std::vector<uint32_t> col_indices;
  std::vector<ColumnSchema> scan_schema;
  col_indices.reserve(total_cols + (emit_part_id ? 1u : 0u));
  scan_schema.reserve(total_cols + (emit_part_id ? 1u : 0u));

  for (uint32_t i = 0; i < total_cols; ++i) {
    const ColumnDef& col = table->columns[i];
    col_indices.push_back(i);
    scan_schema.push_back(ColumnSchema{col.name, col.type});
  }

  if (emit_part_id) {
    // Virtual column carrying each concrete child partition's `table_id`
    // (`INT4`) for partitioned `UPDATE` / `DELETE` / `SELECT ... FOR UPDATE`.
    col_indices.push_back(kPartitionTableIdColIdx);
    scan_schema.push_back(
        ColumnSchema{"__part_table_id", LogicalType{TypeId::INT4}});
  }

  return std::make_unique<LogicalGet>(
      table, std::move(col_indices), std::move(scan_schema), table_index,
      checks != nullptr ? CloneTableCheckConstraints(*checks)
                        : std::vector<BoundCheckConstraint>{});
}

// Builds an unpruned `LogicalGet` emitting all user-visible columns `[0 ..
// UserColumnCount - 1]` bound under `table_index`.
std::unique_ptr<LogicalGet> MakeUserTableGet(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t table_index,
    const std::vector<BoundCheckConstraint>* checks = nullptr,
    bool include_partition_id = false) {
  const uint32_t user_col_count = UserColumnCount(*table);
  const bool emit_part_id =
      include_partition_id && table->IsPartitionedParent();
  std::vector<uint32_t> col_indices;
  std::vector<ColumnSchema> scan_schema;
  col_indices.reserve(user_col_count + (emit_part_id ? 1u : 0u));
  scan_schema.reserve(user_col_count + (emit_part_id ? 1u : 0u));

  for (uint32_t i = 0; i < user_col_count; ++i) {
    const ColumnDef& col = table->columns[i];
    col_indices.push_back(i);
    scan_schema.push_back(ColumnSchema{col.name, col.type});
  }

  if (emit_part_id) {
    col_indices.push_back(kPartitionTableIdColIdx);
    scan_schema.push_back(
        ColumnSchema{"__part_table_id", LogicalType{TypeId::INT4}});
  }

  return std::make_unique<LogicalGet>(
      table, std::move(col_indices), std::move(scan_schema), table_index,
      checks != nullptr ? CloneTableCheckConstraints(*checks)
                        : std::vector<BoundCheckConstraint>{});
}

std::unique_ptr<LogicalVirtualScan> MakeVirtualTableScan(
    const VirtualTable* table, uint64_t table_index) {
  std::vector<uint32_t> col_indices;
  std::vector<ColumnSchema> scan_schema;
  if (table == nullptr) {
    return std::make_unique<LogicalVirtualScan>(
        nullptr, std::string{}, std::move(col_indices), std::move(scan_schema),
        table_index);
  }

  col_indices.reserve(table->columns.size());
  scan_schema.reserve(table->columns.size());

  for (uint32_t i = 0; i < static_cast<uint32_t>(table->columns.size()); ++i) {
    col_indices.push_back(i);
    scan_schema.push_back(ColumnSchema{std::string(table->columns[i].name),
                                       table->columns[i].type});
  }

  return std::make_unique<LogicalVirtualScan>(
      table, std::string(table->name), std::move(col_indices),
      std::move(scan_schema), table_index);
}

Result<std::unique_ptr<LogicalPlanNode>> BuildJoinFromRef(
    const BoundJoinRef& jref, const PlannerCteMap* cte_map,
    const ankerl::unordered_dense::set<uint64_t>* locked_table_indices);

// Lowers a `BoundTableRef` tree into logical scans, subqueries, table
// functions, and joins. When `locked_table_indices` contains a keyless base
// table's `table_index`, emits `MakeFullTableGet` so hidden `_rowid` is
// produced under `{table_index, rowid_col_idx}` without perturbing any other
// `ColumnBinding` in the query.
Result<std::unique_ptr<LogicalPlanNode>> BuildFromPlan(
    const BoundTableRef& ref, const PlannerCteMap* cte_map = nullptr,
    const ankerl::unordered_dense::set<uint64_t>* locked_table_indices =
        nullptr) {
  if (ref.kind == BoundTableRefKind::BASE_TABLE) {
    const auto& bref = static_cast<const BoundBaseTableRef&>(ref);
    const uint64_t tbl_idx =
        (bref.table_index != ColumnBinding::kInvalidTableIndex)
            ? bref.table_index
            : AllocateTableIndex();
    const bool is_locked =
        locked_table_indices != nullptr &&
        locked_table_indices->contains(tbl_idx);
    const bool need_part_id =
        is_locked && bref.table != nullptr && bref.table->IsPartitionedParent();
    if (is_locked && bref.table->has_hidden_rowid) {
      return MakeFullTableGet(bref.table, tbl_idx, &bref.check_constraints,
                              need_part_id);
    }
    return MakeUserTableGet(bref.table, tbl_idx, &bref.check_constraints,
                            need_part_id);
  }

  if (ref.kind == BoundTableRefKind::VIRTUAL_TABLE) {
    const auto& vref = static_cast<const BoundVirtualTableRef&>(ref);
    const uint64_t tbl_idx =
        (vref.table_index != ColumnBinding::kInvalidTableIndex)
            ? vref.table_index
            : AllocateTableIndex();
    return MakeVirtualTableScan(vref.virtual_table, tbl_idx);
  }

  if (ref.kind == BoundTableRefKind::SUBQUERY) {
    const auto& sref = static_cast<const BoundSubqueryTableRef&>(ref);
    if (sref.subquery == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Planner: BoundSubqueryTableRef missing subquery");
    }

    auto child_res = BuildSelectPlan(*sref.subquery, cte_map);
    if (!child_res.ok()) {
      return child_res.status();
    }

    std::unique_ptr<LogicalPlanNode> child = std::move(child_res.value());
    std::vector<ColumnSchema> out_schema = child->schema;
    for (size_t i = 0; i < out_schema.size() && i < sref.col_names.size();
         ++i) {
      out_schema[i].name = sref.col_names[i];
    }

    const uint64_t tbl_idx =
        (sref.table_index != ColumnBinding::kInvalidTableIndex)
            ? sref.table_index
            : AllocateTableIndex();
    return std::make_unique<LogicalSubquery>(sref.alias, std::move(out_schema),
                                             std::move(child), tbl_idx);
  }

  if (ref.kind == BoundTableRefKind::CTE_SCAN) {
    const auto& cref = static_cast<const BoundCteScanRef&>(ref);
    const uint64_t tbl_idx =
        (cref.table_index != ColumnBinding::kInvalidTableIndex)
            ? cref.table_index
            : AllocateTableIndex();

    std::vector<ColumnSchema> out_schema;
    out_schema.reserve(cref.col_names.size());
    for (size_t i = 0; i < cref.col_names.size(); ++i) {
      const LogicalType t = (i < cref.col_types.size())
                                ? cref.col_types[i]
                                : LogicalType{TypeId::SQL_NULL};
      out_schema.push_back(ColumnSchema{cref.col_names[i], t});
    }

    // If the CTE is present in the enclosing `cte_map` and marked non-
    // materialized (e.g. single-ref non-volatile `DEFAULT` or single-ref
    // recursive CTE), inline its producer inside a `LogicalSubquery` so
    // predicates, column pruning, and streaming `LIMIT` flow straight through.
    // Otherwise (materialized CTE OR standalone expression subquery where the
    // outer `cte_map` is absent), emit `LogicalCteScan` reading the enclosing
    // `LogicalCteAnchor`'s materialized buffer.
    if (cte_map != nullptr) {
      const auto it = cte_map->find(cref.cte_id);
      if (it != cte_map->end() && !it->second.materialize &&
          it->second.def != nullptr) {
        auto prod_res = BuildCteProducerPlan(*it->second.def, cte_map);
        if (!prod_res.ok()) {
          return prod_res.status();
        }
        return std::make_unique<LogicalSubquery>(
            cref.alias, std::move(out_schema), std::move(prod_res.value()),
            tbl_idx);
      }
    }

    return std::make_unique<LogicalCteScan>(
        cref.cte_id, cref.cte_name, cref.alias, std::move(out_schema), tbl_idx);
  }

  if (ref.kind == BoundTableRefKind::WORK_TABLE) {
    const auto& wref = static_cast<const BoundWorkTableRef&>(ref);
    const uint64_t tbl_idx =
        (wref.table_index != ColumnBinding::kInvalidTableIndex)
            ? wref.table_index
            : AllocateTableIndex();

    std::vector<ColumnSchema> out_schema;
    out_schema.reserve(wref.col_names.size());
    for (size_t i = 0; i < wref.col_names.size(); ++i) {
      const LogicalType t = (i < wref.col_types.size())
                                ? wref.col_types[i]
                                : LogicalType{TypeId::SQL_NULL};
      out_schema.push_back(ColumnSchema{wref.col_names[i], t});
    }

    return std::make_unique<LogicalWorkTableScan>(
        wref.cte_id, wref.cte_name, wref.alias, std::move(out_schema), tbl_idx);
  }

  if (ref.kind == BoundTableRefKind::TABLE_FUNC) {
    const auto& tf = static_cast<const BoundTableFuncRef&>(ref);
    if (tf.func == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner: BoundTableFuncRef missing TableFunction descriptor");
    }

    // Materialize the full multi-column output schema produced by the
    // function's bind hook (already incorporating any `AS alias(c1, ...)`
    // column renames applied during binding).
    std::vector<ColumnSchema> out_schema;
    out_schema.reserve(tf.columns.size());
    for (const TableFuncColumn& col : tf.columns) {
      out_schema.push_back(ColumnSchema{col.name, col.type});
    }

    const uint64_t tbl_idx =
        (tf.table_index != ColumnBinding::kInvalidTableIndex)
            ? tf.table_index
            : AllocateTableIndex();
    return std::make_unique<LogicalTableFunc>(tf.func, CloneExprList(tf.args),
                                              tf.bind_data,
                                              std::move(out_schema), tbl_idx,
                                              std::vector<uint8_t>{},
                                              tf.with_ordinality);
  }

  if (ref.kind == BoundTableRefKind::JSON_TABLE) {
    const auto& jt = static_cast<const BoundJsonTableRef&>(ref);
    std::vector<ColumnSchema> out_schema;
    out_schema.reserve(jt.columns.size());
    for (const TableFuncColumn& col : jt.columns) {
      out_schema.push_back(ColumnSchema{col.name, col.type});
    }

    std::vector<BoundJsonPassingArg> cloned_passing;
    cloned_passing.reserve(jt.passing.size());
    for (const BoundJsonPassingArg& p : jt.passing) {
      cloned_passing.push_back(BoundJsonPassingArg{
          .name = p.name,
          .expr = p.expr ? p.expr->Clone() : nullptr,
          .format = p.format,
      });
    }

    const uint64_t tbl_idx =
        (jt.table_index != ColumnBinding::kInvalidTableIndex)
            ? jt.table_index
            : AllocateTableIndex();
    return std::make_unique<LogicalJsonTable>(
        jt.context_expr ? jt.context_expr->Clone() : nullptr, jt.context_format,
        std::move(cloned_passing), jt.root_plan ? jt.root_plan->Clone() : nullptr,
        jt.on_error, jt.alias, std::move(out_schema), tbl_idx);
  }

  return BuildJoinFromRef(static_cast<const BoundJoinRef&>(ref), cte_map,
                          locked_table_indices);
}

// Collects `BoundOuterColRefExpr::binding` values at `target_depth` across a
// `LogicalPlanNode` subtree (incrementing `target_depth` when descending into
// `DEPENDENT_JOIN::children[1]` or nested `BoundSubqueryExpr::subquery`).
void CollectLogicalPlanOuterBindings(const LogicalPlanNode& node,
                                     uint32_t target_depth,
                                     std::set<ColumnBinding>* out_bindings);

void CollectExprOuterBindingsForLogicalPlan(
    const BoundExpr* expr, uint32_t target_depth,
    std::set<ColumnBinding>* out_bindings) {
  if (expr == nullptr) {
    return;
  }

  VisitBoundExpr(*expr, [target_depth, out_bindings](const BoundExpr& e) {
    if (e.kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(e);
      if (oref.outer_depth == target_depth && oref.binding.IsValid()) {
        out_bindings->insert(oref.binding);
      }
    } else if (e.kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(e);
      if (sub.subquery != nullptr) {
        bool ignored = false;
        CollectSelectOuterBindings(*sub.subquery, target_depth + 1,
                                   out_bindings, &ignored);
      }
    }
  });
}

void CollectLogicalPlanOuterBindings(const LogicalPlanNode& node,
                                     uint32_t target_depth,
                                     std::set<ColumnBinding>* out_bindings) {
  auto visit_e = [&](const BoundExpr* e) {
    CollectExprOuterBindingsForLogicalPlan(e, target_depth, out_bindings);
  };

  switch (node.kind) {
    case LogicalPlanKind::FILTER:
      visit_e(static_cast<const LogicalFilter&>(node).predicate.get());
      break;
    case LogicalPlanKind::PROJECTION:
      for (const auto& e :
           static_cast<const LogicalProjection&>(node).expressions) {
        visit_e(e.get());
      }
      break;
    case LogicalPlanKind::JOIN: {
      const auto& j = static_cast<const LogicalJoin&>(node);
      visit_e(j.condition.get());
      visit_e(j.mark_test_expr.get());
      break;
    }
    case LogicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const LogicalDependentJoin&>(node);
      visit_e(dj.condition.get());
      visit_e(dj.mark_test_expr.get());
      break;
    }
    case LogicalPlanKind::TABLE_FUNC:
      for (const auto& a : static_cast<const LogicalTableFunc&>(node).args) {
        visit_e(a.get());
      }
      break;
    case LogicalPlanKind::JSON_TABLE: {
      const auto& jt = static_cast<const LogicalJsonTable&>(node);
      visit_e(jt.context_expr.get());
      for (const BoundJsonPassingArg& p : jt.passing) {
        visit_e(p.expr.get());
      }
      auto walk_plan = [&](auto& self,
                           const BoundJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (const BoundJsonTableColumn& col : plan->columns) {
          visit_e(col.on_empty_expr.get());
          visit_e(col.on_error_expr.get());
        }
        for (const auto& child : plan->nested_children) {
          self(self, child.get());
        }
      };
      walk_plan(walk_plan, jt.root_plan.get());
      break;
    }
    case LogicalPlanKind::VALUES:
      for (const auto& row : static_cast<const LogicalValues&>(node).rows) {
        for (const auto& cell : row) {
          visit_e(cell.get());
        }
      }
      break;
    case LogicalPlanKind::AGGREGATE: {
      const auto& agg = static_cast<const LogicalAggregate&>(node);
      for (const auto& g : agg.group_by) {
        visit_e(g.get());
      }
      for (const auto& a : agg.aggregates) {
        visit_e(a.get());
      }
      break;
    }
    case LogicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const LogicalGapfill&>(node);
      visit_e(gf.width_expr.get());
      visit_e(gf.start_expr.get());
      visit_e(gf.finish_expr.get());
      visit_e(gf.origin_expr.get());
      visit_e(gf.offset_expr.get());
      visit_e(gf.timezone_expr.get());
      for (const LogicalGapfillFillSpec& fs : gf.fill_specs) {
        visit_e(fs.input_expr.get());
      }
      break;
    }
    case LogicalPlanKind::WINDOW: {
      const auto& win = static_cast<const LogicalWindow&>(node);
      for (const auto& p : win.partition_by) {
        visit_e(p.get());
      }
      for (const auto& ob : win.order_by) {
        visit_e(ob.expr.get());
      }
      for (const auto& w : win.windows) {
        visit_e(w.get());
      }
      break;
    }
    case LogicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const LogicalPartitionedTopN&>(node);
      for (const auto& p : ptn.partition_by) {
        visit_e(p.get());
      }
      for (const auto& ob : ptn.order_by) {
        visit_e(ob.expr.get());
      }
      break;
    }
    case LogicalPlanKind::SORT:
      for (const auto& ob : static_cast<const LogicalSort&>(node).order_by) {
        visit_e(ob.expr.get());
      }
      break;
    case LogicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const LogicalLimit&>(node);
      visit_e(lim.limit.get());
      visit_e(lim.offset.get());
      break;
    }
    default:
      break;
  }

  for (size_t ci = 0; ci < node.children.size(); ++ci) {
    if (node.children[ci] == nullptr) {
      continue;
    }
    const uint32_t child_depth =
        (node.kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (target_depth + 1)
            : target_depth;
    CollectLogicalPlanOuterBindings(*node.children[ci], child_depth,
                                    out_bindings);
  }
}

// Increments `BoundOuterColRefExpr::outer_depth` by `+1` for all references
// inside `node` that are NOT satisfied by `bound_at_depth` (i.e. refs at
// `outer_depth > target_depth`, or at `outer_depth == target_depth` whose
// binding is not in `bound_at_depth`). Used when splitting a flat lateral
// sibling scope across nested parenthesized `LogicalDependentJoin` frames.
void ShiftRemainingOuterDepthsInSelect(
    BoundSelect* sel, uint32_t target_depth,
    const ankerl::unordered_dense::set<ColumnBinding>& bound_at_depth);

void ShiftRemainingOuterDepthsInExpr(
    BoundExpr* expr, uint32_t target_depth,
    const ankerl::unordered_dense::set<ColumnBinding>& bound_at_depth) {
  if (expr == nullptr) {
    return;
  }

  VisitBoundExprMut(*expr, [target_depth, &bound_at_depth](BoundExpr& node) {
    if (node.kind == BoundExprKind::OUTER_COLUMN_REF) {
      auto& oref = static_cast<BoundOuterColRefExpr&>(node);
      if (oref.outer_depth > target_depth ||
          (oref.outer_depth == target_depth &&
           !bound_at_depth.contains(oref.binding))) {
        ++oref.outer_depth;
      }
    } else if (node.kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(node);
      if (sub.subquery != nullptr) {
        ShiftRemainingOuterDepthsInSelect(sub.subquery.get(), target_depth + 1,
                                          bound_at_depth);
      }
    }
  });
}

void ShiftRemainingOuterDepthsInSelect(
    BoundSelect* sel, uint32_t target_depth,
    const ankerl::unordered_dense::set<ColumnBinding>& bound_at_depth) {
  if (sel == nullptr) {
    return;
  }

  VisitBoundSelectAtDepthMut(
      *sel, target_depth,
      [&bound_at_depth](std::unique_ptr<BoundExpr>& expr, uint32_t cur_depth) {
        ShiftRemainingOuterDepthsInExpr(expr.get(), cur_depth, bound_at_depth);
      });
}

void ShiftRemainingOuterDepthsInPlan(
    LogicalPlanNode& node, uint32_t target_depth,
    const ankerl::unordered_dense::set<ColumnBinding>& bound_at_depth) {
  auto shift_e = [&](BoundExpr* e) {
    ShiftRemainingOuterDepthsInExpr(e, target_depth, bound_at_depth);
  };

  switch (node.kind) {
    case LogicalPlanKind::FILTER:
      shift_e(static_cast<LogicalFilter&>(node).predicate.get());
      break;
    case LogicalPlanKind::PROJECTION:
      for (auto& e : static_cast<LogicalProjection&>(node).expressions) {
        shift_e(e.get());
      }
      break;
    case LogicalPlanKind::JOIN: {
      auto& j = static_cast<LogicalJoin&>(node);
      shift_e(j.condition.get());
      shift_e(j.mark_test_expr.get());
      break;
    }
    case LogicalPlanKind::DEPENDENT_JOIN: {
      auto& dj = static_cast<LogicalDependentJoin&>(node);
      shift_e(dj.condition.get());
      shift_e(dj.mark_test_expr.get());
      break;
    }
    case LogicalPlanKind::TABLE_FUNC:
      for (auto& a : static_cast<LogicalTableFunc&>(node).args) {
        shift_e(a.get());
      }
      break;
    case LogicalPlanKind::JSON_TABLE: {
      auto& jt = static_cast<LogicalJsonTable&>(node);
      shift_e(jt.context_expr.get());
      for (BoundJsonPassingArg& p : jt.passing) {
        shift_e(p.expr.get());
      }
      auto walk_plan = [&](auto& self, BoundJsonTablePlanNode* plan) -> void {
        if (plan == nullptr) {
          return;
        }
        for (BoundJsonTableColumn& col : plan->columns) {
          shift_e(col.on_empty_expr.get());
          shift_e(col.on_error_expr.get());
        }
        for (auto& child : plan->nested_children) {
          self(self, child.get());
        }
      };
      walk_plan(walk_plan, jt.root_plan.get());
      break;
    }
    case LogicalPlanKind::VALUES:
      for (auto& row : static_cast<LogicalValues&>(node).rows) {
        for (auto& cell : row) {
          shift_e(cell.get());
        }
      }
      break;
    case LogicalPlanKind::AGGREGATE: {
      auto& agg = static_cast<LogicalAggregate&>(node);
      for (auto& g : agg.group_by) {
        shift_e(g.get());
      }
      for (auto& a : agg.aggregates) {
        shift_e(a.get());
      }
      break;
    }
    case LogicalPlanKind::GAPFILL: {
      auto& gf = static_cast<LogicalGapfill&>(node);
      shift_e(gf.width_expr.get());
      shift_e(gf.start_expr.get());
      shift_e(gf.finish_expr.get());
      shift_e(gf.origin_expr.get());
      shift_e(gf.offset_expr.get());
      shift_e(gf.timezone_expr.get());
      for (LogicalGapfillFillSpec& fs : gf.fill_specs) {
        shift_e(fs.input_expr.get());
      }
      break;
    }
    case LogicalPlanKind::WINDOW: {
      auto& win = static_cast<LogicalWindow&>(node);
      for (auto& p : win.partition_by) {
        shift_e(p.get());
      }
      for (auto& ob : win.order_by) {
        shift_e(ob.expr.get());
      }
      for (auto& w : win.windows) {
        shift_e(w.get());
      }
      break;
    }
    case LogicalPlanKind::PARTITIONED_TOP_N: {
      auto& ptn = static_cast<LogicalPartitionedTopN&>(node);
      for (auto& p : ptn.partition_by) {
        shift_e(p.get());
      }
      for (auto& ob : ptn.order_by) {
        shift_e(ob.expr.get());
      }
      break;
    }
    case LogicalPlanKind::SORT:
      for (auto& ob : static_cast<LogicalSort&>(node).order_by) {
        shift_e(ob.expr.get());
      }
      break;
    case LogicalPlanKind::LIMIT: {
      auto& lim = static_cast<LogicalLimit&>(node);
      shift_e(lim.limit.get());
      shift_e(lim.offset.get());
      break;
    }
    default:
      break;
  }

  for (size_t ci = 0; ci < node.children.size(); ++ci) {
    if (node.children[ci] == nullptr) {
      continue;
    }
    const uint32_t child_depth =
        (node.kind == LogicalPlanKind::DEPENDENT_JOIN && ci == 1)
            ? (target_depth + 1)
            : target_depth;
    ShiftRemainingOuterDepthsInPlan(*node.children[ci], child_depth,
                                    bound_at_depth);
  }
}

// Binary join node: recurse on both children and attach `ON` condition
// directly. If `right` contains any `LATERAL` depth-1 outer references
// pointing to `left->bindings`, lower to `LogicalDependentJoin` (shifting any
// still-outer lateral sibling refs by `+1` so parenthesized multi-level
// `LATERAL` joins maintain exact `outer_depth` frames).
Result<std::unique_ptr<LogicalPlanNode>> BuildJoinFromRef(
    const BoundJoinRef& jref, const PlannerCteMap* cte_map,
    const ankerl::unordered_dense::set<uint64_t>* locked_table_indices) {
  auto left_res = BuildFromPlan(*jref.left, cte_map, locked_table_indices);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res = BuildFromPlan(*jref.right, cte_map, locked_table_indices);
  if (!right_res.ok()) {
    return right_res.status();
  }

  std::unique_ptr<LogicalPlanNode> left_plan = std::move(left_res.value());
  std::unique_ptr<LogicalPlanNode> right_plan = std::move(right_res.value());
  std::unique_ptr<BoundExpr> cond =
      jref.condition ? jref.condition->Clone() : nullptr;

  ankerl::unordered_dense::set<ColumnBinding> left_binding_set(
      left_plan->bindings.begin(), left_plan->bindings.end());
  std::set<ColumnBinding> right_depth1_refs;
  CollectLogicalPlanOuterBindings(*right_plan, /*target_depth=*/1,
                                  &right_depth1_refs);

  std::vector<ColumnBinding> matched_left_corr;
  bool has_remaining_sibling_refs = false;
  for (const ColumnBinding& b : right_depth1_refs) {
    if (left_binding_set.contains(b)) {
      matched_left_corr.push_back(b);
    } else {
      has_remaining_sibling_refs = true;
    }
  }

  if (!matched_left_corr.empty()) {
    if (has_remaining_sibling_refs) {
      ShiftRemainingOuterDepthsInPlan(*right_plan, /*target_depth=*/1,
                                      left_binding_set);
    }
    const JoinType dep_jt =
        (jref.join_type == JoinType::CROSS) ? JoinType::INNER : jref.join_type;
    return std::make_unique<LogicalDependentJoin>(
        dep_jt, std::move(matched_left_corr), std::move(cond),
        std::move(left_plan), std::move(right_plan));
  }

  return std::make_unique<LogicalJoin>(jref.join_type, std::move(cond),
                                       std::move(left_plan),
                                       std::move(right_plan));
}

// -----------------------------------------------------------------------------
// 2. Aggregate & Projection Expression Rebinding Helpers
// -----------------------------------------------------------------------------

std::string InferAggLabel(const BoundAggExpr& agg,
                          const LogicalPlanNode& child) {
  const std::string_view label =
      (agg.func != nullptr) ? agg.func->explain_name : std::string_view{"AGG"};

  if (agg.is_star) {
    return std::string(label) + "(*)";
  }

  if (!agg.args.empty() && agg.args[0] != nullptr &&
      agg.args[0]->kind == BoundExprKind::COLUMN_REF) {
    const auto& ref = static_cast<const BoundColumnRefExpr&>(*agg.args[0]);
    std::string col = ref.col_name;
    if (col.empty() && ref.binding.IsValid()) {
      for (size_t i = 0; i < child.bindings.size() && i < child.schema.size();
           ++i) {
        if (child.bindings[i] == ref.binding) {
          col = child.schema[i].name;
          break;
        }
      }
    }
    return std::string(label) + "(" + col + ")";
  }

  return std::string(label) + "(expr)";
}

void RewriteAggSubquerySelect(
    BoundSelect* sel, uint32_t target_depth, uint64_t agg_table_index,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema);

// Rewrites correlated outer references inside subqueries located above a
// `LogicalAggregate` (`SELECT` / `HAVING` / `ORDER BY`) so outer refs targeting
// the grouped scope map onto `group_by[i]` bindings under `agg_table_index`.
void RewriteAggSubqueryExprInPlace(
    std::unique_ptr<BoundExpr>& slot, uint32_t target_depth,
    uint64_t agg_table_index,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema) {
  TransformBoundExpr(slot, [&](std::unique_ptr<BoundExpr>& node) {
    if (node->kind == BoundExprKind::OUTER_COLUMN_REF) {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*node);
      if (oref.outer_depth == target_depth) {
        const BoundColumnRefExpr as_local(oref.binding, oref.return_type,
                                          oref.col_name);
        for (size_t i = 0; i < group_by.size(); ++i) {
          if (group_by[i] != nullptr &&
              BoundExprEquals(as_local, *group_by[i])) {
            const uint32_t idx = static_cast<uint32_t>(i);
            node = std::make_unique<BoundOuterColRefExpr>(
                target_depth, ColumnBinding{agg_table_index, idx},
                agg_schema[idx].type, agg_schema[idx].name);
            break;
          }
        }
      }
      return VisitControl::SKIP_CHILDREN;
    }

    if (node->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*node);
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteAggSubquerySelect(sub.subquery.get(), target_depth + 1,
                                 agg_table_index, group_by, agg_schema);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
    }

    return VisitControl::CONTINUE;
  });
}

void RewriteAggSubquerySelect(
    BoundSelect* sel, uint32_t target_depth, uint64_t agg_table_index,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<ColumnSchema>& agg_schema) {
  if (sel == nullptr) {
    return;
  }

  VisitBoundSelectAtDepthMut(
      *sel, target_depth,
      [&](std::unique_ptr<BoundExpr>& expr, uint32_t cur_depth) {
        RewriteAggSubqueryExprInPlace(expr, cur_depth, agg_table_index,
                                      group_by, agg_schema);
      });
}

// Rewrites expressions above `LogicalAggregate` (`SELECT`, `HAVING`,
// `ORDER BY`) so every `BoundAggExpr` becomes
// `BoundColumnRefExpr({agg_table_index, g + j})`, every `BoundGroupingExpr`
// becomes `BoundColumnRefExpr({agg_table_index, g + a + f})`, and every
// non-constant subtree structurally matching `group_by[i]` becomes
// `BoundColumnRefExpr({agg_table_index, i})`.
std::unique_ptr<BoundExpr> RewriteAggOutputRefs(
    const BoundExpr& expr, uint64_t agg_table_index,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    const std::vector<std::unique_ptr<BoundAggExpr>>& aggregates,
    const std::vector<std::unique_ptr<BoundGroupingExpr>>& grouping_funcs,
    const std::vector<ColumnSchema>& agg_schema) {
  std::unique_ptr<BoundExpr> copy = expr.Clone();
  TransformBoundExpr(copy, [&](std::unique_ptr<BoundExpr>& node) {
    if (node->kind == BoundExprKind::AGGREGATE) {
      const size_t g = group_by.size();
      for (size_t j = 0; j < aggregates.size(); ++j) {
        if (aggregates[j] != nullptr &&
            BoundExprEquals(*node, *aggregates[j])) {
          const uint32_t slot = static_cast<uint32_t>(g + j);
          node = std::make_unique<BoundColumnRefExpr>(
              ColumnBinding{agg_table_index, slot}, agg_schema[slot].type,
              agg_schema[slot].name);
          return VisitControl::SKIP_CHILDREN;
        }
      }
      return VisitControl::SKIP_CHILDREN;
    }

    if (node->kind == BoundExprKind::GROUPING_FUNC) {
      const size_t base = group_by.size() + aggregates.size();
      for (size_t f = 0; f < grouping_funcs.size(); ++f) {
        if (grouping_funcs[f] != nullptr &&
            BoundExprEquals(*node, *grouping_funcs[f])) {
          const uint32_t slot = static_cast<uint32_t>(base + f);
          node = std::make_unique<BoundColumnRefExpr>(
              ColumnBinding{agg_table_index, slot}, agg_schema[slot].type,
              agg_schema[slot].name);
          return VisitControl::SKIP_CHILDREN;
        }
      }
      return VisitControl::SKIP_CHILDREN;
    }

    if (node->kind != BoundExprKind::CONSTANT &&
        node->kind != BoundExprKind::PARAM) {
      for (size_t i = 0; i < group_by.size(); ++i) {
        if (group_by[i] != nullptr && BoundExprEquals(*node, *group_by[i])) {
          const uint32_t slot = static_cast<uint32_t>(i);
          node = std::make_unique<BoundColumnRefExpr>(
              ColumnBinding{agg_table_index, slot}, agg_schema[slot].type,
              agg_schema[slot].name);
          return VisitControl::SKIP_CHILDREN;
        }
      }
    }

    if (node->kind == BoundExprKind::SUBQUERY) {
      auto& sub = static_cast<BoundSubqueryExpr&>(*node);
      if (sub.is_correlated && sub.subquery != nullptr) {
        RewriteAggSubquerySelect(sub.subquery.get(), /*target_depth=*/1,
                                 agg_table_index, group_by, agg_schema);
        RefreshSubqueryOuterRefs(&sub);
        sub.ReassignSubqueryId();
      }
    }

    return VisitControl::CONTINUE;
  });
  return copy;
}

// Rewrites an `ORDER BY` expression into `LogicalProjection`'s output bindings
// `{proj_table_index, 0 .. select_count - 1}` whenever all referenced
// sub-expressions appear in `proj_exprs`. Sets `*all_resolved = false` if any
// column reference cannot be satisfied by `proj_exprs`.
std::unique_ptr<BoundExpr> RewriteExprOnProjection(
    const BoundExpr& expr, uint64_t proj_table_index,
    const std::vector<std::unique_ptr<BoundExpr>>& proj_exprs,
    const std::vector<ColumnSchema>& proj_schema, size_t select_count,
    bool* all_resolved) {
  std::unique_ptr<BoundExpr> copy = expr.Clone();
  TransformBoundExpr(copy, [&](std::unique_ptr<BoundExpr>& node) {
    if (node->kind != BoundExprKind::CONSTANT &&
        node->kind != BoundExprKind::PARAM) {
      for (size_t k = 0; k < select_count; ++k) {
        if (proj_exprs[k] != nullptr &&
            BoundExprEquals(*node, *proj_exprs[k])) {
          const uint32_t slot = static_cast<uint32_t>(k);
          node = std::make_unique<BoundColumnRefExpr>(
              ColumnBinding{proj_table_index, slot}, proj_schema[k].type,
              proj_schema[k].name);
          return VisitControl::SKIP_CHILDREN;
        }
      }
    }

    if (node->kind == BoundExprKind::COLUMN_REF ||
        node->kind == BoundExprKind::AGGREGATE) {
      *all_resolved = false;
      return VisitControl::SKIP_CHILDREN;
    }

    if (node->kind == BoundExprKind::SUBQUERY) {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*node);
      if (sub.is_correlated || !sub.outer_col_bindings.empty()) {
        *all_resolved = false;
      }
    }

    return VisitControl::CONTINUE;
  });
  return copy;
}

// -----------------------------------------------------------------------------
// 3. Focused Statement & SELECT Stage Builders
// -----------------------------------------------------------------------------

// Builds `UNION` / `UNION ALL` logical plans, inserting branch-level
// `LogicalProjection` casts whenever a branch's column type differs from the
// coerced `union_schema`.
Result<std::unique_ptr<LogicalPlanNode>> BuildUnionPlan(
    const BoundSelect& sel, const PlannerCteMap* cte_map) {
  if (sel.set_left == nullptr || sel.set_right == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Planner::CreateLogicalPlan: UNION missing left or right");
  }

  auto left_res = BuildSelectPlan(*sel.set_left, cte_map);
  if (!left_res.ok()) {
    return left_res.status();
  }
  auto right_res = BuildSelectPlan(*sel.set_right, cte_map);
  if (!right_res.ok()) {
    return right_res.status();
  }

  std::vector<ColumnSchema> union_schema;
  union_schema.reserve(sel.select_list.size());
  for (const BoundSelectItem& item : sel.select_list) {
    union_schema.push_back(ColumnSchema{item.name, item.expr->return_type});
  }

  const uint64_t union_table_index =
      (sel.output_table_index != ColumnBinding::kInvalidTableIndex)
          ? sel.output_table_index
          : AllocateTableIndex();
  std::unique_ptr<LogicalPlanNode> cur;
  if (sel.set_op == ast::SetOpKind::UNION ||
      sel.set_op == ast::SetOpKind::UNION_ALL) {
    cur = std::make_unique<LogicalUnion>(
        union_schema,
        AlignBranchToSchema(std::move(left_res.value()), union_schema),
        AlignBranchToSchema(std::move(right_res.value()), union_schema),
        union_table_index);
    if (sel.set_op == ast::SetOpKind::UNION) {
      cur = std::make_unique<LogicalDistinct>(std::move(cur));
    }
  } else {
    cur = std::make_unique<LogicalSetOp>(
        sel.set_op, union_schema,
        AlignBranchToSchema(std::move(left_res.value()), union_schema),
        AlignBranchToSchema(std::move(right_res.value()), union_schema),
        union_table_index);
  }
  if (!sel.order_by.empty()) {
    cur = std::make_unique<LogicalSort>(CloneOrderByItems(sel.order_by),
                                        std::move(cur));
  }
  if (sel.limit != nullptr || sel.offset != nullptr) {
    cur = std::make_unique<LogicalLimit>(
        sel.limit ? sel.limit->Clone() : nullptr,
        sel.offset ? sel.offset->Clone() : nullptr, std::move(cur));
  }
  return cur;
}

// Builds standalone `VALUES (...), (...) [ORDER BY ...] [LIMIT ...]` plans.
std::unique_ptr<LogicalPlanNode> BuildValuesPlan(const BoundSelect& sel) {
  std::vector<ColumnSchema> values_schema;
  values_schema.reserve(sel.select_list.size());
  for (const BoundSelectItem& item : sel.select_list) {
    values_schema.push_back(ColumnSchema{item.name, item.expr->return_type});
  }

  std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned_rows;
  cloned_rows.reserve(sel.values_rows.size());
  for (const auto& row : sel.values_rows) {
    cloned_rows.push_back(CloneExprList(row));
  }

  const uint64_t values_table_index =
      (sel.output_table_index != ColumnBinding::kInvalidTableIndex)
          ? sel.output_table_index
          : AllocateTableIndex();
  std::unique_ptr<LogicalPlanNode> cur = std::make_unique<LogicalValues>(
      std::move(values_schema), std::move(cloned_rows), values_table_index);
  if (!sel.order_by.empty()) {
    cur = std::make_unique<LogicalSort>(CloneOrderByItems(sel.order_by),
                                        std::move(cur));
  }
  if (sel.limit != nullptr || sel.offset != nullptr) {
    cur = std::make_unique<LogicalLimit>(
        sel.limit ? sel.limit->Clone() : nullptr,
        sel.offset ? sel.offset->Clone() : nullptr, std::move(cur));
  }
  return cur;
}

// Intermediate projection/sort expressions produced after the optional
// `GROUP BY` / `Aggregate` / `HAVING` stage of `BuildSelectPlan`.
struct PostAggStageResult {
  std::unique_ptr<LogicalPlanNode> plan;
  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  std::vector<ColumnSchema> proj_schema;
  std::vector<BoundOrderByItem> order_items;
  std::vector<std::unique_ptr<BoundWindowExpr>> windows;
};

// Wraps `cur` with `LogicalAggregate` (and optional `HAVING` `LogicalFilter`)
// when `sel` is an aggregate query, rebinding `SELECT` and `ORDER BY`
// expressions onto the flat `[group_by..., aggregates...]` aggregate output.
PostAggStageResult BuildAggregateAndHaving(
    const BoundSelect& sel, std::unique_ptr<LogicalPlanNode> cur) {
  PostAggStageResult stage;
  stage.proj_exprs.reserve(sel.select_list.size());
  stage.proj_schema.reserve(sel.select_list.size());
  stage.order_items.reserve(sel.order_by.size());
  stage.windows.reserve(sel.windows.size());

  const bool is_agg_query =
      !sel.group_by.empty() || !sel.grouping_sets.empty() ||
      !sel.aggregates.empty() || !sel.grouping_funcs.empty() ||
      sel.having_expr != nullptr;
  if (!is_agg_query) {
    for (const BoundSelectItem& item : sel.select_list) {
      stage.proj_schema.push_back(
          ColumnSchema{item.name, item.expr->return_type});
      stage.proj_exprs.push_back(item.expr->Clone());
    }
    stage.order_items = CloneOrderByItems(sel.order_by);
    for (const auto& w : sel.windows) {
      if (w != nullptr) {
        stage.windows.push_back(w->CloneWindow());
      }
    }
    stage.plan = std::move(cur);
    return stage;
  }

  // Construct flat aggregate output schema:
  // `[group_by[0..g-1], agg[0..a-1], grouping[0..f-1]]`.
  std::vector<ColumnSchema> agg_schema;
  agg_schema.reserve(sel.group_by.size() + sel.aggregates.size() +
                     sel.grouping_funcs.size());

  for (size_t i = 0; i < sel.group_by.size(); ++i) {
    std::string name = "group_" + std::to_string(i);
    if (sel.group_by[i] != nullptr &&
        sel.group_by[i]->kind == BoundExprKind::COLUMN_REF) {
      const auto& ref =
          static_cast<const BoundColumnRefExpr&>(*sel.group_by[i]);
      if (!ref.col_name.empty()) {
        name = ref.col_name;
      } else if (ref.binding.IsValid()) {
        for (size_t k = 0; k < cur->bindings.size() && k < cur->schema.size();
             ++k) {
          if (cur->bindings[k] == ref.binding) {
            name = cur->schema[k].name;
            break;
          }
        }
      }
    }
    agg_schema.push_back(ColumnSchema{name, sel.group_by[i]->return_type});
  }

  for (const auto& aggregate : sel.aggregates) {
    agg_schema.push_back(ColumnSchema{
        InferAggLabel(*aggregate, *cur),
        aggregate->return_type,
    });
  }

  std::vector<std::vector<size_t>> grouping_func_args;
  grouping_func_args.reserve(sel.grouping_funcs.size());
  for (size_t f = 0; f < sel.grouping_funcs.size(); ++f) {
    agg_schema.push_back(ColumnSchema{"grouping_" + std::to_string(f),
                                      LogicalType{TypeId::INT4}});
    grouping_func_args.push_back(sel.grouping_funcs[f]->group_by_indices);
  }

  // Allocate a dedicated `table_index` for this `LogicalAggregate` and rebind
  // downstream `SELECT`, `HAVING`, and `ORDER BY` expressions onto
  // `{agg_table_index, i}` so no `BoundAggExpr` or `BoundGroupingExpr` escapes.
  const uint64_t agg_table_index = AllocateTableIndex();

  for (const BoundSelectItem& item : sel.select_list) {
    stage.proj_schema.push_back(
        ColumnSchema{item.name, item.expr->return_type});
    stage.proj_exprs.push_back(
        RewriteAggOutputRefs(*item.expr, agg_table_index, sel.group_by,
                             sel.aggregates, sel.grouping_funcs, agg_schema));
  }

  std::unique_ptr<BoundExpr> rewritten_having;
  if (sel.having_expr != nullptr) {
    rewritten_having =
        RewriteAggOutputRefs(*sel.having_expr, agg_table_index, sel.group_by,
                             sel.aggregates, sel.grouping_funcs, agg_schema);
  }

  for (const BoundOrderByItem& ob : sel.order_by) {
    stage.order_items.push_back(BoundOrderByItem{
        RewriteAggOutputRefs(*ob.expr, agg_table_index, sel.group_by,
                             sel.aggregates, sel.grouping_funcs, agg_schema),
        ob.is_desc,
        ob.nulls_first,
    });
  }

  // Rewrite any `GROUP BY`, aggregate, or `GROUPING(...)` references embedded
  // inside window expressions (e.g. `RANK() OVER (PARTITION BY GROUPING(a)
  // ORDER BY SUM(b) DESC)`) onto `{agg_table_index, slot}`.
  for (const auto& w : sel.windows) {
    if (w == nullptr) {
      continue;
    }
    std::unique_ptr<BoundExpr> rewritten =
        RewriteAggOutputRefs(*w, agg_table_index, sel.group_by, sel.aggregates,
                             sel.grouping_funcs, agg_schema);
    if (rewritten != nullptr && rewritten->kind == BoundExprKind::WINDOW) {
      stage.windows.emplace_back(
          static_cast<BoundWindowExpr*>(rewritten.release()));
    }
  }

  cur = std::make_unique<LogicalAggregate>(
      CloneExprList(sel.group_by), CloneAggList(sel.aggregates),
      std::move(agg_schema), std::move(cur), agg_table_index, sel.grouping_sets,
      std::move(grouping_func_args));

  // Wrap `LogicalAggregate` with `LogicalGapfill` strictly BELOW `HAVING`
  // when the query uses `time_bucket_gapfill(...)`.
  if (sel.gapfill_spec.has_value()) {
    optimizer_detail::BuildGapfillStage(sel, &cur, &stage.proj_exprs,
                                        &rewritten_having, &stage.order_items,
                                        &stage.windows);
  }

  if (rewritten_having != nullptr) {
    cur = std::make_unique<LogicalFilter>(std::move(rewritten_having),
                                          std::move(cur));
  }

  stage.plan = std::move(cur);
  return stage;
}

// Compares two window `(partition_by, order_by)` specifications for exact
// structural equality so compatible windows share a single `LogicalWindow`.
bool WindowSpecMatches(const BoundWindowExpr& a, const BoundWindowExpr& b) {
  if (a.partition_by.size() != b.partition_by.size() ||
      a.order_by.size() != b.order_by.size()) {
    return false;
  }
  for (size_t i = 0; i < a.partition_by.size(); ++i) {
    if (!BoundExprEquals(*a.partition_by[i], *b.partition_by[i])) {
      return false;
    }
  }
  for (size_t i = 0; i < a.order_by.size(); ++i) {
    if (a.order_by[i].is_desc != b.order_by[i].is_desc ||
        a.order_by[i].nulls_first != b.order_by[i].nulls_first ||
        !BoundExprEquals(*a.order_by[i].expr, *b.order_by[i].expr)) {
      return false;
    }
  }
  return true;
}

// Wraps `stage->plan` with one or more chained `LogicalWindow` operators when
// `stage->windows` is non-empty, grouping functions by identical
// `(partition_by, order_by)` and ordering groups to maximize Sort
// elimination:
//   - Empty `OVER ()` groups run first (requiring 0 sorts and preserving any
//     incoming index order).
//   - Non-empty groups are scheduled longest-key-list first (breaking ties by
//     more `ORDER BY` keys first), so e.g. `(PARTITION BY a ORDER BY b DESC)`
//     runs before `(PARTITION BY a, b)` and `(PARTITION BY a)` — enabling the
//     downstream windows to reuse the single upstream Sort with 0 extra Sorts.
//
// After stacking all `LogicalWindow` nodes, rewrites every `BoundWindowExpr`
// in `stage->proj_exprs` and `stage->order_items` onto `{win_table_index, slot}`
// so zero `BoundWindowExpr` nodes ever escape into `Projection` or `Sort`.
void BuildWindowStage(PostAggStageResult* stage) {
  if (stage == nullptr || stage->windows.empty()) {
    return;
  }

  struct WindowGroup {
    std::vector<std::unique_ptr<BoundWindowExpr>> windows;
    size_t part_size = 0;
    size_t order_size = 0;
  };

  std::vector<WindowGroup> groups;
  for (auto& w : stage->windows) {
    if (w == nullptr) {
      continue;
    }
    WindowGroup* matched = nullptr;
    for (WindowGroup& g : groups) {
      if (WindowSpecMatches(*g.windows[0], *w)) {
        matched = &g;
        break;
      }
    }
    if (matched != nullptr) {
      matched->windows.push_back(std::move(w));
    } else {
      WindowGroup g;
      g.part_size = w->partition_by.size();
      g.order_size = w->order_by.size();
      g.windows.push_back(std::move(w));
      groups.push_back(std::move(g));
    }
  }
  stage->windows.clear();

  // Order groups for maximal prefix Sort reuse (stable sort preserves query
  // order among ties).
  std::stable_sort(groups.begin(), groups.end(),
                   [](const WindowGroup& a, const WindowGroup& b) {
                     const size_t a_tot = a.part_size + a.order_size;
                     const size_t b_tot = b.part_size + b.order_size;
                     if ((a_tot == 0) != (b_tot == 0)) {
                       return a_tot == 0;
                     }
                     if (a_tot != b_tot) {
                       return a_tot > b_tot;
                     }
                     return a.order_size > b.order_size;
                   });

  struct WindowOutputBinding {
    std::unique_ptr<BoundWindowExpr> key_expr;
    ColumnBinding binding;
    LogicalType type;
    std::string label;
  };
  std::vector<WindowOutputBinding> win_bindings;

  for (WindowGroup& g : groups) {
    const uint64_t win_table_index = AllocateTableIndex();
    std::vector<std::unique_ptr<BoundExpr>> part_by =
        CloneExprList(g.windows[0]->partition_by);
    std::vector<BoundOrderByItem> ord_by =
        CloneOrderByItems(g.windows[0]->order_by);

    std::vector<ColumnSchema> win_schemas;
    win_schemas.reserve(g.windows.size());
    for (size_t i = 0; i < g.windows.size(); ++i) {
      const BoundWindowExpr& w = *g.windows[i];
      const std::string_view base_label =
          (w.win_kind == WindowFuncKind::AGGREGATE && w.agg_func != nullptr)
              ? w.agg_func->explain_name
              : WindowFuncExplainName(w.win_kind);
      std::string label = std::string(base_label) + "_" + std::to_string(i);
      win_schemas.push_back(ColumnSchema{label, w.return_type});
      win_bindings.push_back(WindowOutputBinding{
          w.CloneWindow(),
          ColumnBinding{win_table_index, static_cast<uint32_t>(i)},
          w.return_type,
          label,
      });
    }

    stage->plan = std::make_unique<LogicalWindow>(
        std::move(part_by), std::move(ord_by), std::move(g.windows),
        std::move(win_schemas), std::move(stage->plan), win_table_index);
  }

  auto rewrite_windows = [&](std::unique_ptr<BoundExpr>& root) {
    if (root == nullptr) {
      return;
    }
    TransformBoundExpr(root, [&](std::unique_ptr<BoundExpr>& node) {
      if (node->kind != BoundExprKind::WINDOW) {
        return VisitControl::CONTINUE;
      }
      for (const WindowOutputBinding& wb : win_bindings) {
        if (BoundExprEquals(*node, *wb.key_expr)) {
          node = std::make_unique<BoundColumnRefExpr>(wb.binding, wb.type,
                                                      wb.label);
          return VisitControl::SKIP_CHILDREN;
        }
      }
      return VisitControl::SKIP_CHILDREN;
    });
  };

  for (auto& expr : stage->proj_exprs) {
    rewrite_windows(expr);
  }
  for (BoundOrderByItem& ob : stage->order_items) {
    rewrite_windows(ob.expr);
  }
}

// Rewrites `ORDER BY` items onto `proj_exprs` `[0 .. select_count - 1]`. For
// non-`DISTINCT` queries ordering by expressions outside `select_list`, appends
// hidden trailing `__sort_k` columns to `proj_exprs`/`proj_schema` and reports
// how many hidden columns must be stripped after `LogicalSort`.
Result<std::vector<BoundOrderByItem>> ResolveOrderByOnProjection(
    bool is_distinct, uint64_t proj_table_index, size_t select_count,
    std::vector<BoundOrderByItem>& order_items,
    std::vector<std::unique_ptr<BoundExpr>>* proj_exprs,
    std::vector<ColumnSchema>* proj_schema, size_t* out_hidden_sort_cols) {
  std::vector<BoundOrderByItem> final_order_by;
  final_order_by.reserve(order_items.size());
  size_t hidden_sort_cols = 0;

  for (BoundOrderByItem& ob : order_items) {
    bool all_resolved = true;
    auto rewritten_ob =
        RewriteExprOnProjection(*ob.expr, proj_table_index, *proj_exprs,
                                *proj_schema, select_count, &all_resolved);
    if (all_resolved) {
      final_order_by.push_back(BoundOrderByItem{
          std::move(rewritten_ob),
          ob.is_desc,
          ob.nulls_first,
      });
      continue;
    }

    if (is_distinct) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "for SELECT DISTINCT, ORDER BY expressions must appear in select "
          "list");
    }

    const uint32_t hidden_slot = static_cast<uint32_t>(proj_exprs->size());
    const std::string hidden_name =
        "__sort_" + std::to_string(hidden_sort_cols++);
    const LogicalType ob_type = ob.expr->return_type;

    proj_schema->push_back(ColumnSchema{hidden_name, ob_type});
    proj_exprs->push_back(std::move(ob.expr));
    final_order_by.push_back(BoundOrderByItem{
        std::make_unique<BoundColumnRefExpr>(
            ColumnBinding{proj_table_index, hidden_slot}, ob_type, hidden_name),
        ob.is_desc,
        ob.nulls_first,
    });
  }

  *out_hidden_sort_cols = hidden_sort_cols;
  return final_order_by;
}

Result<std::unique_ptr<LogicalPlanNode>> BuildLockRowsSelectPlan(
    const BoundSelect& sel, const PlannerCteMap* cte_map) {
  if (sel.from_ref == nullptr) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "FOR UPDATE/SHARE is not allowed without a FROM clause");
  }

  // Track locked `table_index` scopes so any keyless (`has_hidden_rowid`)
  // target projects its hidden `_rowid` column under `{table_index, rowid_col}`
  // while leaving all other `ColumnBinding`s untouched (zero remapping).
  ankerl::unordered_dense::set<uint64_t> locked_table_indices;
  locked_table_indices.reserve(sel.row_locks.size());
  for (const BoundRowLockTarget& rt : sel.row_locks) {
    locked_table_indices.insert(rt.table_index);
  }

  auto from_res = BuildFromPlan(*sel.from_ref, cte_map, &locked_table_indices);
  if (!from_res.ok()) {
    return from_res.status();
  }
  std::unique_ptr<LogicalPlanNode> cur = std::move(from_res.value());

  if (sel.where_expr != nullptr) {
    cur = std::make_unique<LogicalFilter>(sel.where_expr->Clone(),
                                          std::move(cur));
  }

  // Place `LogicalSort` BEFORE `LogicalLockRows` and `LogicalProjection` AFTER
  // `LogicalLockRows`:
  //   1. `ORDER BY ... LIMIT N FOR UPDATE` sorts candidate rows before locking,
  //      locking rows in deterministic `ORDER BY` order and stopping at `N`.
  //   2. `LogicalLockRows` operates on raw `FROM` columns rather than computed
  //      projection outputs, so under single-table `READ COMMITTED` EPQ it
  //      refreshes base columns first and downstream `LogicalProjection`
  //      evaluates all target expressions on the fresh committed values.
  if (!sel.order_by.empty()) {
    cur = std::make_unique<LogicalSort>(CloneOrderByItems(sel.order_by),
                                        std::move(cur));
  }

  std::vector<LogicalRowLockTarget> logical_lock_targets;
  logical_lock_targets.reserve(sel.row_locks.size());
  for (const BoundRowLockTarget& rt : sel.row_locks) {
    std::vector<ColumnBinding> pk_bindings;
    pk_bindings.reserve(rt.table->pk_col_indices.size());
    for (uint32_t pk_col_idx : rt.table->pk_col_indices) {
      pk_bindings.push_back(ColumnBinding{rt.table_index, pk_col_idx});
    }
    std::optional<ColumnBinding> part_id_binding;
    if (rt.table != nullptr && rt.table->IsPartitionedParent()) {
      part_id_binding = ColumnBinding{rt.table_index, kPartitionTableIdColIdx};
    }
    logical_lock_targets.push_back(LogicalRowLockTarget{
        rt.table,
        std::move(pk_bindings),
        rt.mode,
        rt.wait_policy,
        part_id_binding,
    });
  }

  // Enable `READ COMMITTED` EPQ re-read/re-evaluation STRICTLY for a single
  // base table (`from_ref->kind == BASE_TABLE`), never on joins even when
  // `OF <single_table>` is specified.
  const bool single_base_table_epq =
      (sel.from_ref->kind == BoundTableRefKind::BASE_TABLE);
  uint64_t epq_base_table_index = ColumnBinding::kInvalidTableIndex;
  std::unique_ptr<BoundExpr> epq_filter_predicate;
  if (single_base_table_epq) {
    epq_base_table_index =
        static_cast<const BoundBaseTableRef&>(*sel.from_ref).table_index;
    if (sel.where_expr != nullptr) {
      // `sel.where_expr` carries `{epq_base_table_index, col_idx}` bindings
      // lowered against the full base-table schema during `CreatePhysicalPlan`.
      epq_filter_predicate = sel.where_expr->Clone();
    }
  }

  // Stream 1 locked row per `Execute()` call whenever `LIMIT` or `OFFSET` sits
  // above `LockRows` so `LIMIT 1 FOR UPDATE SKIP LOCKED` never over-locks rows.
  const bool single_row_streaming =
      sel.limit != nullptr || sel.offset != nullptr;

  cur = std::make_unique<LogicalLockRows>(
      std::move(logical_lock_targets), single_base_table_epq,
      epq_base_table_index, std::move(epq_filter_predicate),
      single_row_streaming, std::move(cur));

  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  std::vector<ColumnSchema> proj_schema;
  proj_exprs.reserve(sel.select_list.size());
  proj_schema.reserve(sel.select_list.size());
  for (const BoundSelectItem& item : sel.select_list) {
    std::unique_ptr<BoundExpr> expr_copy = item.expr->Clone();
    proj_schema.push_back(ColumnSchema{item.name, expr_copy->return_type});
    proj_exprs.push_back(std::move(expr_copy));
  }

  cur = std::make_unique<LogicalProjection>(
      std::move(proj_exprs), std::move(proj_schema), std::move(cur));

  if (single_row_streaming) {
    cur = std::make_unique<LogicalLimit>(
        sel.limit ? sel.limit->Clone() : nullptr,
        sel.offset ? sel.offset->Clone() : nullptr, std::move(cur));
  }

  return cur;
}

Result<std::unique_ptr<LogicalPlanNode>> BuildSelectPlan(
    const BoundSelect& sel, const PlannerCteMap* outer_cte_map) {
  PlannerCteMap local_cte_map;
  const PlannerCteMap* cte_map = outer_cte_map;
  if (!sel.ctes.empty()) {
    LiveCteUsageMap live_usage;
    CountCteRefsInSelectBody(sel, /*in_subquery=*/false, &live_usage);
    PropagateLiveCteRefs(sel.ctes, /*in_subquery=*/false, &live_usage);
    local_cte_map = BuildScopedCteMap(sel.ctes, live_usage, outer_cte_map);
    cte_map = &local_cte_map;
  }

  std::unique_ptr<LogicalPlanNode> cur;
  if (sel.set_op != ast::SetOpKind::NONE) {
    auto res = BuildUnionPlan(sel, cte_map);
    if (!res.ok()) {
      return res.status();
    }
    cur = std::move(res.value());
    return sel.ctes.empty()
               ? Result<std::unique_ptr<LogicalPlanNode>>(std::move(cur))
               : WrapWithCteAnchors(sel.ctes, local_cte_map, std::move(cur));
  }
  if (!sel.values_rows.empty()) {
    cur = BuildValuesPlan(sel);
    return sel.ctes.empty()
               ? Result<std::unique_ptr<LogicalPlanNode>>(std::move(cur))
               : WrapWithCteAnchors(sel.ctes, local_cte_map, std::move(cur));
  }
  if (!sel.row_locks.empty()) {
    auto res = BuildLockRowsSelectPlan(sel, cte_map);
    if (!res.ok()) {
      return res.status();
    }
    cur = std::move(res.value());
    return sel.ctes.empty()
               ? Result<std::unique_ptr<LogicalPlanNode>>(std::move(cur))
               : WrapWithCteAnchors(sel.ctes, local_cte_map, std::move(cur));
  }

  // 1. Build `FROM` tree (table scan, virtual scan, subquery, join tree, or
  //    table-less 1-row empty `LogicalValues`).
  if (sel.from_ref != nullptr) {
    auto from_res = BuildFromPlan(*sel.from_ref, cte_map);
    if (!from_res.ok()) {
      return from_res.status();
    }
    cur = std::move(from_res.value());
  } else if (sel.table != nullptr) {
    cur = MakeUserTableGet(sel.table, AllocateTableIndex());
  } else {
    std::vector<std::vector<std::unique_ptr<BoundExpr>>> one_empty_row(1);
    cur = std::make_unique<LogicalValues>(std::vector<ColumnSchema>{},
                                          std::move(one_empty_row),
                                          AllocateTableIndex());
  }

  // 2. Apply `WHERE` filter.
  if (sel.where_expr != nullptr) {
    cur = std::make_unique<LogicalFilter>(sel.where_expr->Clone(),
                                          std::move(cur));
  }

  // 3. Apply optional `GROUP BY` / `Aggregate` + `HAVING` stage.
  PostAggStageResult stage = BuildAggregateAndHaving(sel, std::move(cur));

  // 3b. Apply optional `WINDOW` stage(s) strictly after `HAVING` and before
  //     final `Projection` / `DISTINCT` / `ORDER BY` / `LIMIT`.
  BuildWindowStage(&stage);
  cur = std::move(stage.plan);

  // 4. Resolve `ORDER BY` onto projection output (appending hidden sort
  //    columns when needed for non-`DISTINCT` queries).
  const uint64_t proj_table_index = AllocateTableIndex();
  const size_t select_count = stage.proj_exprs.size();
  size_t hidden_sort_cols = 0;
  auto order_res = ResolveOrderByOnProjection(
      sel.is_distinct, proj_table_index, select_count, stage.order_items,
      &stage.proj_exprs, &stage.proj_schema, &hidden_sort_cols);
  if (!order_res.ok()) {
    return order_res.status();
  }
  std::vector<BoundOrderByItem> final_order_by = std::move(order_res.value());

  // 5. Stack `Projection -> [Distinct] -> [Sort] -> [Strip Projection] -> [Limit]`.
  cur = std::make_unique<LogicalProjection>(std::move(stage.proj_exprs),
                                            stage.proj_schema, std::move(cur),
                                            proj_table_index);

  if (sel.is_distinct) {
    cur = std::make_unique<LogicalDistinct>(std::move(cur));
  }

  if (!final_order_by.empty()) {
    cur = std::make_unique<LogicalSort>(std::move(final_order_by),
                                        std::move(cur));
  }

  if (hidden_sort_cols > 0) {
    std::vector<std::unique_ptr<BoundExpr>> strip_exprs;
    std::vector<ColumnSchema> strip_schema;
    strip_exprs.reserve(select_count);
    strip_schema.reserve(select_count);
    for (size_t i = 0; i < select_count; ++i) {
      const uint32_t slot = static_cast<uint32_t>(i);
      strip_schema.push_back(stage.proj_schema[i]);
      strip_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
          ColumnBinding{proj_table_index, slot}, stage.proj_schema[i].type,
          stage.proj_schema[i].name));
    }
    cur = std::make_unique<LogicalProjection>(
        std::move(strip_exprs), std::move(strip_schema), std::move(cur),
        AllocateTableIndex());
  }

  if (sel.limit != nullptr || sel.offset != nullptr) {
    cur = std::make_unique<LogicalLimit>(
        sel.limit ? sel.limit->Clone() : nullptr,
        sel.offset ? sel.offset->Clone() : nullptr, std::move(cur));
  }

  if (!sel.ctes.empty()) {
    return WrapWithCteAnchors(sel.ctes, local_cte_map, std::move(cur));
  }
  return cur;
}

// Wraps a DML node (`LogicalInsert`, `LogicalUpdate`, or `LogicalDelete`) in a
// standard `LogicalProjection` when a `RETURNING` clause is present.
//
// Because the DML node exposes its affected user-visible columns under the
// target `table_index`, every `RETURNING` expression (including `*`, `alias.*`,
// arithmetic, casts, and scalar/correlated subqueries) lowers through the
// standard `LogicalProjection -> PhysicalProjection` and planner-time subquery
// pre-planning pipeline with zero bespoke DML expression code.
std::unique_ptr<LogicalPlanNode> WrapDmlReturning(
    std::unique_ptr<LogicalPlanNode> dml,
    const std::vector<BoundSelectItem>& returning_list) {
  if (returning_list.empty()) {
    return dml;
  }

  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  std::vector<ColumnSchema> proj_schema;
  proj_exprs.reserve(returning_list.size());
  proj_schema.reserve(returning_list.size());

  for (const BoundSelectItem& item : returning_list) {
    proj_schema.push_back(ColumnSchema{item.name, item.expr->return_type});
    proj_exprs.push_back(item.expr->Clone());
  }

  return std::make_unique<LogicalProjection>(
      std::move(proj_exprs), std::move(proj_schema), std::move(dml),
      AllocateTableIndex());
}

std::vector<BoundCheckConstraint> CloneCheckConstraints(
    const std::vector<BoundCheckConstraint>& checks) {
  std::vector<BoundCheckConstraint> out;
  out.reserve(checks.size());
  for (const BoundCheckConstraint& chk : checks) {
    out.push_back(chk.Clone());
  }
  return out;
}

std::vector<BoundGeneratedCol> CloneGeneratedCols(
    const std::vector<BoundGeneratedCol>& src) {
  std::vector<BoundGeneratedCol> out;
  out.reserve(src.size());
  for (const BoundGeneratedCol& gc : src) {
    out.push_back(gc.Clone());
  }
  return out;
}

std::vector<BoundInlineIndex> CloneInlineIndexes(
    const std::vector<BoundInlineIndex>& src) {
  std::vector<BoundInlineIndex> out;
  out.reserve(src.size());
  for (const BoundInlineIndex& idx : src) {
    out.push_back(idx.Clone());
  }
  return out;
}

Result<std::unique_ptr<LogicalPlanNode>> BuildInsertPlan(
    const BoundInsert& ins) {
  PlannerCteMap local_cte_map;
  const PlannerCteMap* cte_map = nullptr;
  if (!ins.ctes.empty()) {
    LiveCteUsageMap live_usage;
    for (const auto& row : ins.rows) {
      for (const auto& cell : row) {
        CountCteRefsInExpr(cell.get(), /*in_subquery=*/false, &live_usage);
      }
    }
    if (ins.source_query != nullptr) {
      CountCteRefsInSelect(*ins.source_query, /*in_subquery=*/false,
                           &live_usage);
    }
    for (const auto& expr : ins.select_col_exprs) {
      CountCteRefsInExpr(expr.get(), /*in_subquery=*/false, &live_usage);
    }
    if (ins.on_conflict.has_value()) {
      for (const BoundUpdateAssignment& a : ins.on_conflict->assignments) {
        CountCteRefsInExpr(a.value.get(), /*in_subquery=*/false, &live_usage);
      }
      CountCteRefsInExpr(ins.on_conflict->where_expr.get(),
                         /*in_subquery=*/false, &live_usage);
    }
    for (const BoundSelectItem& item : ins.returning_list) {
      CountCteRefsInExpr(item.expr.get(), /*in_subquery=*/false, &live_usage);
    }
    PropagateLiveCteRefs(ins.ctes, /*in_subquery=*/false, &live_usage);
    local_cte_map = BuildScopedCteMap(ins.ctes, live_usage, nullptr);
    cte_map = &local_cte_map;
  }

  const uint32_t user_col_count = UserColumnCount(*ins.table);
  const bool has_returning = !ins.returning_list.empty();
  const uint64_t tbl_idx =
      (ins.table_index != ColumnBinding::kInvalidTableIndex)
          ? ins.table_index
          : AllocateTableIndex();

  std::vector<ColumnSchema> target_schema;
  target_schema.reserve(user_col_count);
  for (uint32_t i = 0; i < user_col_count; ++i) {
    const ColumnDef& col = ins.table->columns[i];
    target_schema.push_back(ColumnSchema{col.name, col.type});
  }

  std::optional<BoundOnConflict> cloned_conflict;
  if (ins.on_conflict.has_value()) {
    cloned_conflict = ins.on_conflict->Clone();
  }

  std::unique_ptr<LogicalPlanNode> dml_node;
  if (ins.source_query != nullptr) {
    auto src_res = BuildSelectPlan(*ins.source_query, cte_map);
    if (!src_res.ok()) {
      return src_res.status();
    }
    std::unique_ptr<LogicalPlanNode> child = std::move(src_res.value());
    if (child->bindings.size() != ins.column_indices.size() ||
        child->schema.size() != ins.column_indices.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner: INSERT ... SELECT source width does not match target "
          "columns");
    }

    // Align source columns to all user-visible target positions
    // `[0 .. user_col_count - 1]`, inserting assignment casts where types
    // differ and substituting `select_col_exprs[c]` (identity/default
    // expressions or typed NULLs) for omitted or `OVERRIDING USER VALUE`
    // columns so `PhysicalInsert` receives uniform full-user-width chunks.
    std::vector<std::unique_ptr<BoundExpr>> aligned_exprs(user_col_count);
    for (size_t i = 0; i < ins.column_indices.size(); ++i) {
      const uint32_t target_col_idx = ins.column_indices[i];
      if (target_col_idx < ins.select_col_exprs.size() &&
          ins.select_col_exprs[target_col_idx] != nullptr) {
        aligned_exprs[target_col_idx] =
            ins.select_col_exprs[target_col_idx]->Clone();
        continue;
      }

      const LogicalType target_type = ins.table->columns[target_col_idx].type;
      std::unique_ptr<BoundExpr> col_ref = std::make_unique<BoundColumnRefExpr>(
          child->bindings[i], child->schema[i].type, child->schema[i].name);

      if (col_ref->return_type != target_type) {
        col_ref =
            std::make_unique<BoundCastExpr>(std::move(col_ref), target_type);
      }
      aligned_exprs[target_col_idx] = std::move(col_ref);
    }

    for (uint32_t c = 0; c < user_col_count; ++c) {
      if (aligned_exprs[c] == nullptr) {
        if (c < ins.select_col_exprs.size() &&
            ins.select_col_exprs[c] != nullptr) {
          aligned_exprs[c] = ins.select_col_exprs[c]->Clone();
        } else {
          aligned_exprs[c] = std::make_unique<BoundConstantExpr>(
              Value::Null(ins.table->columns[c].type));
        }
      }
    }

    auto aligned_proj = std::make_unique<LogicalProjection>(
        std::move(aligned_exprs), std::move(target_schema), std::move(child),
        AllocateTableIndex());
    dml_node = std::make_unique<LogicalInsert>(
        ins.table, ins.column_indices, std::move(aligned_proj), has_returning,
        tbl_idx, std::move(cloned_conflict),
        CloneCheckConstraints(ins.check_constraints), ins.fk_cascade_exprs,
        CloneGeneratedCols(ins.generated_cols),
        CloneInlineIndexes(ins.inline_indexes));
  } else {
    std::vector<std::vector<std::unique_ptr<BoundExpr>>> values_rows;
    values_rows.reserve(ins.rows.size());
    for (const auto& row : ins.rows) {
      values_rows.push_back(CloneExprList(row));
    }

    auto values_node = std::make_unique<LogicalValues>(
        std::move(target_schema), std::move(values_rows), AllocateTableIndex());
    dml_node = std::make_unique<LogicalInsert>(
        ins.table, ins.column_indices, std::move(values_node), has_returning,
        tbl_idx, std::move(cloned_conflict),
        CloneCheckConstraints(ins.check_constraints), ins.fk_cascade_exprs,
        CloneGeneratedCols(ins.generated_cols),
        CloneInlineIndexes(ins.inline_indexes));
  }

  std::unique_ptr<LogicalPlanNode> root =
      WrapDmlReturning(std::move(dml_node), ins.returning_list);
  if (!ins.ctes.empty()) {
    return WrapWithCteAnchors(ins.ctes, local_cte_map, std::move(root));
  }
  return root;
}

Result<std::unique_ptr<LogicalPlanNode>> BuildUpdatePlan(
    const BoundUpdate& upd) {
  PlannerCteMap local_cte_map;
  const PlannerCteMap* cte_map = nullptr;
  if (!upd.ctes.empty()) {
    LiveCteUsageMap live_usage;
    CountCteRefsInTableRef(upd.from_ref.get(), /*in_subquery=*/false,
                           &live_usage);
    for (const BoundUpdateAssignment& a : upd.assignments) {
      CountCteRefsInExpr(a.value.get(), /*in_subquery=*/false, &live_usage);
    }
    CountCteRefsInExpr(upd.where_expr.get(), /*in_subquery=*/false,
                       &live_usage);
    for (const BoundSelectItem& item : upd.returning_list) {
      CountCteRefsInExpr(item.expr.get(), /*in_subquery=*/false, &live_usage);
    }
    PropagateLiveCteRefs(upd.ctes, /*in_subquery=*/false, &live_usage);
    local_cte_map = BuildScopedCteMap(upd.ctes, live_usage, nullptr);
    cte_map = &local_cte_map;
  }

  const bool has_returning = !upd.returning_list.empty();
  const bool has_from = (upd.from_ref != nullptr);
  const uint64_t tbl_idx =
      (upd.table_index != ColumnBinding::kInvalidTableIndex)
          ? upd.table_index
          : AllocateTableIndex();

  const bool is_part_parent =
      upd.table != nullptr && upd.table->IsPartitionedParent();
  std::unique_ptr<LogicalPlanNode> cur = MakeFullTableGet(
      upd.table, tbl_idx, &upd.check_constraints, is_part_parent);
  std::vector<ColumnSchema> extra_returning_schema;
  std::vector<ColumnBinding> extra_returning_bindings;

  if (has_from) {
    auto from_res = BuildFromPlan(*upd.from_ref, cte_map);
    if (!from_res.ok()) {
      return from_res.status();
    }
    std::unique_ptr<LogicalPlanNode> from_plan = std::move(from_res.value());
    if (has_returning) {
      extra_returning_schema = from_plan->schema;
      extra_returning_bindings = from_plan->bindings;
    }
    cur = std::make_unique<LogicalJoin>(ast::JoinType::CROSS, nullptr,
                                        std::move(cur), std::move(from_plan));
  }

  if (upd.where_expr != nullptr) {
    cur = std::make_unique<LogicalFilter>(upd.where_expr->Clone(),
                                          std::move(cur));
  }

  // Multi-table `UPDATE ... FROM` does not perform single-table EPQ; only
  // single-table updates retain the shadow `where_predicate`.
  std::unique_ptr<BoundExpr> epq_where =
      (!has_from && upd.where_expr != nullptr) ? upd.where_expr->Clone()
                                               : nullptr;

  auto dml_node = std::make_unique<LogicalUpdate>(
      upd.table, CloneUpdateAssignments(upd.assignments), std::move(cur),
      std::move(epq_where), has_returning, tbl_idx, has_from,
      std::move(extra_returning_schema), std::move(extra_returning_bindings),
      CloneCheckConstraints(upd.check_constraints), upd.fk_cascade_exprs,
      CloneGeneratedCols(upd.generated_cols),
      CloneInlineIndexes(upd.inline_indexes));
  if (is_part_parent) {
    dml_node->partition_id_binding =
        ColumnBinding{tbl_idx, kPartitionTableIdColIdx};
  }
  std::unique_ptr<LogicalPlanNode> root =
      WrapDmlReturning(std::move(dml_node), upd.returning_list);
  if (!upd.ctes.empty()) {
    return WrapWithCteAnchors(upd.ctes, local_cte_map, std::move(root));
  }
  return root;
}

Result<std::unique_ptr<LogicalPlanNode>> BuildDeletePlan(
    const BoundDelete& del) {
  PlannerCteMap local_cte_map;
  const PlannerCteMap* cte_map = nullptr;
  if (!del.ctes.empty()) {
    LiveCteUsageMap live_usage;
    CountCteRefsInTableRef(del.using_ref.get(), /*in_subquery=*/false,
                           &live_usage);
    CountCteRefsInExpr(del.where_expr.get(), /*in_subquery=*/false,
                       &live_usage);
    for (const BoundSelectItem& item : del.returning_list) {
      CountCteRefsInExpr(item.expr.get(), /*in_subquery=*/false, &live_usage);
    }
    PropagateLiveCteRefs(del.ctes, /*in_subquery=*/false, &live_usage);
    local_cte_map = BuildScopedCteMap(del.ctes, live_usage, nullptr);
    cte_map = &local_cte_map;
  }

  const bool has_returning = !del.returning_list.empty();
  const bool has_using = (del.using_ref != nullptr);
  const uint64_t tbl_idx =
      (del.table_index != ColumnBinding::kInvalidTableIndex)
          ? del.table_index
          : AllocateTableIndex();

  const bool is_part_parent =
      del.table != nullptr && del.table->IsPartitionedParent();
  std::unique_ptr<LogicalPlanNode> cur = MakeFullTableGet(
      del.table, tbl_idx, &del.check_constraints, is_part_parent);
  std::vector<ColumnSchema> extra_returning_schema;
  std::vector<ColumnBinding> extra_returning_bindings;

  if (has_using) {
    auto using_res = BuildFromPlan(*del.using_ref, cte_map);
    if (!using_res.ok()) {
      return using_res.status();
    }
    std::unique_ptr<LogicalPlanNode> using_plan = std::move(using_res.value());
    if (has_returning) {
      extra_returning_schema = using_plan->schema;
      extra_returning_bindings = using_plan->bindings;
    }
    cur = std::make_unique<LogicalJoin>(ast::JoinType::CROSS, nullptr,
                                        std::move(cur), std::move(using_plan));
  }

  if (del.where_expr != nullptr) {
    cur = std::make_unique<LogicalFilter>(del.where_expr->Clone(),
                                          std::move(cur));
  }

  std::unique_ptr<BoundExpr> epq_where =
      (!has_using && del.where_expr != nullptr) ? del.where_expr->Clone()
                                                : nullptr;

  auto dml_node = std::make_unique<LogicalDelete>(
      del.table, std::move(cur), std::move(epq_where), has_returning, tbl_idx,
      has_using, std::move(extra_returning_schema),
      std::move(extra_returning_bindings), del.fk_cascade_exprs,
      CloneInlineIndexes(del.inline_indexes));
  if (is_part_parent) {
    dml_node->partition_id_binding =
        ColumnBinding{tbl_idx, kPartitionTableIdColIdx};
  }
  std::unique_ptr<LogicalPlanNode> root =
      WrapDmlReturning(std::move(dml_node), del.returning_list);
  if (!del.ctes.empty()) {
    return WrapWithCteAnchors(del.ctes, local_cte_map, std::move(root));
  }
  return root;
}

}  // namespace

// -----------------------------------------------------------------------------
// 4. Public Logical Plan Builder Entry Point
// -----------------------------------------------------------------------------

Result<std::unique_ptr<LogicalPlanNode>> LogicalPlanner::CreateLogicalPlan(
    const BoundStatement& stmt) {
  switch (stmt.kind) {
    case BoundStmtKind::CREATE_SCHEMA:
    case BoundStmtKind::DROP_SCHEMA:
    case BoundStmtKind::ALTER_SCHEMA:
    case BoundStmtKind::CREATE_TYPE:
    case BoundStmtKind::DROP_TYPE:
    case BoundStmtKind::CREATE_VIEW:
    case BoundStmtKind::DROP_VIEW:
    case BoundStmtKind::ALTER_VIEW:
    case BoundStmtKind::CREATE_MATERIALIZED_VIEW:
    case BoundStmtKind::REFRESH_MATERIALIZED_VIEW:
    case BoundStmtKind::ALTER_MATERIALIZED_VIEW:
    case BoundStmtKind::RENAME_MATERIALIZED_VIEW:
    case BoundStmtKind::DROP_MATERIALIZED_VIEW:
    case BoundStmtKind::CREATE_STATISTICS:
    case BoundStmtKind::DROP_STATISTICS:
    case BoundStmtKind::CREATE_TABLE:
    case BoundStmtKind::CREATE_TABLE_AS:
    case BoundStmtKind::DROP_TABLE:
    case BoundStmtKind::TRUNCATE:
    case BoundStmtKind::CREATE_INDEX:
    case BoundStmtKind::DROP_INDEX:
    case BoundStmtKind::CREATE_SEQUENCE:
    case BoundStmtKind::ALTER_SEQUENCE:
    case BoundStmtKind::DROP_SEQUENCE:
    case BoundStmtKind::BEGIN:
    case BoundStmtKind::COMMIT:
    case BoundStmtKind::ROLLBACK:
    case BoundStmtKind::SAVEPOINT:
    case BoundStmtKind::ROLLBACK_TO_SAVEPOINT:
    case BoundStmtKind::RELEASE_SAVEPOINT:
    case BoundStmtKind::SET_TRANSACTION:
    case BoundStmtKind::SET_SESSION_CHARACTERISTICS:
    case BoundStmtKind::EXPLAIN:
    case BoundStmtKind::VACUUM:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Planner::CreateLogicalPlan: DDL/control statements have no query "
          "plan");

    case BoundStmtKind::ANALYZE:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "feature not supported: ANALYZE executes directly in Session");

    case BoundStmtKind::INSERT:
      return BuildInsertPlan(static_cast<const BoundInsert&>(stmt));

    case BoundStmtKind::UPDATE:
      return BuildUpdatePlan(static_cast<const BoundUpdate&>(stmt));

    case BoundStmtKind::DELETE:
      return BuildDeletePlan(static_cast<const BoundDelete&>(stmt));

    case BoundStmtKind::SELECT:
      return BuildSelectPlan(static_cast<const BoundSelect&>(stmt), nullptr);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Planner::CreateLogicalPlan: unknown BoundStmtKind");
}

}  // namespace rocksql
