// =============================================================================
// binder/bind_json_table.cpp — Standard SQL/JSON JSON_TABLE Binder
// =============================================================================
//
// Binds PostgreSQL 17/18 `FROM [LATERAL] JSON_TABLE(...)` table expressions
// into `BoundJsonTableRef`:
//   - Implicit/explicit `LATERAL` scoping mirroring `BindTableFuncExpr`
//     (including `RIGHT`/`FULL` join `42P01` re-probing and depth-frame
//     collapsing when no sibling column is referenced).
//   - Shared `context_expr`, `PASSING`, and lazy `DEFAULT` expression binding
//     reused from `bind_json.cpp`.
//   - Recursive `COLUMNS (...)` + `NESTED [PATH]` schema flattening with strict
//     duplicate column (`42701`), duplicate path name (`42601`), nesting depth
//     (`<= 64`, `54000`), JSONPath canonicalization (`42601`), and column-kind
//     type/behavior validation (`ORDINALITY`, `REGULAR`, `FORMATTED`, `EXISTS`).
// =============================================================================

#include "binder/binder_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/sql_json_convert.hpp"
#include "common/types/value.hpp"

namespace rocksql::binder_detail {
namespace {

constexpr size_t kMaxJsonTableNestingDepth = 64u;

struct BoundJsonTablePayload {
  std::unique_ptr<BoundExpr> context_expr;
  std::vector<BoundJsonPassingArg> passing;
  std::unique_ptr<BoundJsonTablePlanNode> root_plan;
  std::vector<TableFuncColumn> flat_columns;
};

// Validates that `beh` is permitted on a `REGULAR` (`JSON_VALUE`) column.
Status ValidateRegularColumnBehavior(JsonBehaviorKind beh,
                                     std::string_view clause_label) {
  switch (beh) {
    case JsonBehaviorKind::UNSPEC:
    case JsonBehaviorKind::NULL_VAL:
    case JsonBehaviorKind::ERROR_VAL:
    case JsonBehaviorKind::DEFAULT_EXPR:
      return Status::Ok();
    default:
      return Status::Errorf(
          SqlState::SYNTAX_ERROR,
          "invalid {} behavior for regular JSON_TABLE column", clause_label);
  }
}

// Validates that `beh` is permitted on a `FORMATTED` (`JSON_QUERY`) column.
Status ValidateFormattedColumnBehavior(JsonBehaviorKind beh,
                                       const LogicalType& col_type,
                                       std::string_view clause_label) {
  switch (beh) {
    case JsonBehaviorKind::UNSPEC:
    case JsonBehaviorKind::NULL_VAL:
    case JsonBehaviorKind::ERROR_VAL:
    case JsonBehaviorKind::DEFAULT_EXPR:
      return Status::Ok();
    case JsonBehaviorKind::EMPTY_ARRAY:
    case JsonBehaviorKind::EMPTY_OBJECT:
      return ValidateJsonQueryEmptyBehavior(beh, col_type);
    default:
      return Status::Errorf(
          SqlState::SYNTAX_ERROR,
          "invalid {} behavior for FORMAT JSON JSON_TABLE column",
          clause_label);
  }
}

// Validates that `beh` is permitted on an `EXISTS` (`JSON_EXISTS`) column.
Status ValidateExistsColumnErrorBehavior(JsonBehaviorKind beh) {
  switch (beh) {
    case JsonBehaviorKind::UNSPEC:
    case JsonBehaviorKind::FALSE_VAL:
    case JsonBehaviorKind::TRUE_VAL:
    case JsonBehaviorKind::UNKNOWN_VAL:
    case JsonBehaviorKind::ERROR_VAL:
      return Status::Ok();
    default:
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "invalid ON ERROR behavior for JSON_TABLE EXISTS column");
  }
}

// Recursively binds one `JSON_TABLE` scan level (`root_plan` or a `NESTED`
// branch) in left-to-right declaration order so `output_col_idx` matches exact
// SQL relation column order.
Result<std::unique_ptr<BoundJsonTablePlanNode>> BindJsonTablePlanLevel(
    std::string_view raw_path, std::string_view path_name,
    const std::vector<ast::JsonTableColumnDef>& ast_cols, size_t depth,
    const BindContext& arg_ctx, std::unordered_set<std::string>* seen_col_names,
    std::unordered_set<std::string>* seen_path_names,
    std::vector<TableFuncColumn>* flat_columns) {
  if (depth > kMaxJsonTableNestingDepth) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "JSON_TABLE nesting depth exceeds maximum of 64");
  }

  auto canon_scan_path = jsonpath::ParseAndCanonicalizeJsonPath(raw_path);
  if (!canon_scan_path.ok()) {
    return canon_scan_path.status();
  }

  if (!path_name.empty()) {
    if (!seen_path_names->insert(std::string(path_name)).second) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "duplicate JSON_TABLE path name \"{}\"", path_name);
    }
  }

  auto plan_node = std::make_unique<BoundJsonTablePlanNode>();
  plan_node->path_canonical = std::move(canon_scan_path).value();
  plan_node->path_name = std::string(path_name);

  for (const ast::JsonTableColumnDef& col : ast_cols) {
    if (col.kind == JsonTableColKind::NESTED) {
      if (!col.path_str.has_value()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "JSON_TABLE NESTED clause requires a path");
      }

      auto child_res = BindJsonTablePlanLevel(
          *col.path_str, col.path_name, col.nested_columns, depth + 1, arg_ctx,
          seen_col_names, seen_path_names, flat_columns);
      if (!child_res.ok()) {
        return child_res.status();
      }
      plan_node->nested_children.push_back(std::move(child_res).value());
      continue;
    }

    if (col.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "JSON_TABLE column must have a name");
    }
    if (!seen_col_names->insert(col.name).second) {
      return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                            "column name \"{}\" specified more than once",
                            col.name);
    }

    BoundJsonTableColumn bound_col;
    bound_col.kind = col.kind;
    bound_col.name = col.name;
    bound_col.output_col_idx = flat_columns->size();
    bound_col.format = col.format;

    if (col.kind == JsonTableColKind::ORDINALITY) {
      bound_col.type = LogicalType{TypeId::INT4};
      bound_col.on_empty = JsonBehaviorKind::UNSPEC;
      bound_col.on_error = JsonBehaviorKind::UNSPEC;
      flat_columns->push_back(TableFuncColumn{bound_col.name, bound_col.type});
      plan_node->columns.push_back(std::move(bound_col));
      continue;
    }

    if (!col.type_ref.has_value()) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "JSON_TABLE column \"{}\" requires a data type",
                            col.name);
    }

    auto type_res = Binder::ResolveTypeRef(*col.type_ref, arg_ctx.catalog);
    if (!type_res.ok()) {
      return type_res.status();
    }
    bound_col.type = std::move(type_res).value();

    // Resolve explicit `PATH '...'` or default PG 17/18 `$."<col_name>"`.
    const std::string raw_col_path =
        col.path_str.has_value()
            ? *col.path_str
            : sql_json::FormatDefaultJsonTableColumnPath(col.name);
    auto canon_col_path = jsonpath::ParseAndCanonicalizeJsonPath(raw_col_path);
    if (!canon_col_path.ok()) {
      return canon_col_path.status();
    }
    bound_col.path_canonical = std::move(canon_col_path).value();

    if (col.kind == JsonTableColKind::REGULAR) {
      if (bound_col.type.id == TypeId::ARRAY ||
          bound_col.type.id == TypeId::STRUCT) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "cannot return non-scalar type {} from JSON_TABLE column \"{}\"",
            bound_col.type.Name(), col.name);
      }

      if (Status st = ValidateRegularColumnBehavior(col.on_empty.kind,
                                                    "ON EMPTY");
          !st.ok()) {
        return st;
      }
      if (Status st = ValidateRegularColumnBehavior(col.on_error.kind,
                                                    "ON ERROR");
          !st.ok()) {
        return st;
      }

      bound_col.on_empty = (col.on_empty.kind == JsonBehaviorKind::UNSPEC)
                               ? JsonBehaviorKind::NULL_VAL
                               : col.on_empty.kind;
      bound_col.on_error = (col.on_error.kind == JsonBehaviorKind::UNSPEC)
                               ? JsonBehaviorKind::NULL_VAL
                               : col.on_error.kind;

      auto empty_def = BindJsonDefaultExpr(col.on_empty, bound_col.type,
                                           arg_ctx);
      if (!empty_def.ok()) {
        return empty_def.status();
      }
      auto error_def = BindJsonDefaultExpr(col.on_error, bound_col.type,
                                           arg_ctx);
      if (!error_def.ok()) {
        return error_def.status();
      }
      bound_col.on_empty_expr = std::move(empty_def).value();
      bound_col.on_error_expr = std::move(error_def).value();
    } else if (col.kind == JsonTableColKind::FORMATTED) {
      bound_col.wrapper = (col.wrapper == JsonWrapperKind::UNSPEC)
                              ? JsonWrapperKind::NONE
                              : col.wrapper;
      bound_col.quotes = (col.quotes == JsonQuotesKind::UNSPEC)
                             ? JsonQuotesKind::KEEP
                             : col.quotes;

      if ((col.quotes == JsonQuotesKind::KEEP ||
           col.quotes == JsonQuotesKind::OMIT) &&
          bound_col.type.id == TypeId::JSONB) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "cannot specify QUOTES behavior for RETURNING jsonb");
      }
      if ((bound_col.wrapper == JsonWrapperKind::CONDITIONAL ||
           bound_col.wrapper == JsonWrapperKind::UNCONDITIONAL) &&
          (col.quotes == JsonQuotesKind::KEEP ||
           col.quotes == JsonQuotesKind::OMIT)) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "SQL/JSON QUOTES behavior must not be specified when WITH WRAPPER "
            "is used");
      }

      if (Status st = ValidateFormattedColumnBehavior(
              col.on_empty.kind, bound_col.type, "ON EMPTY");
          !st.ok()) {
        return st;
      }
      if (Status st = ValidateFormattedColumnBehavior(
              col.on_error.kind, bound_col.type, "ON ERROR");
          !st.ok()) {
        return st;
      }

      bound_col.on_empty = (col.on_empty.kind == JsonBehaviorKind::UNSPEC)
                               ? JsonBehaviorKind::NULL_VAL
                               : col.on_empty.kind;
      bound_col.on_error = (col.on_error.kind == JsonBehaviorKind::UNSPEC)
                               ? JsonBehaviorKind::NULL_VAL
                               : col.on_error.kind;

      auto empty_def = BindJsonDefaultExpr(col.on_empty, bound_col.type,
                                           arg_ctx);
      if (!empty_def.ok()) {
        return empty_def.status();
      }
      auto error_def = BindJsonDefaultExpr(col.on_error, bound_col.type,
                                           arg_ctx);
      if (!error_def.ok()) {
        return error_def.status();
      }
      bound_col.on_empty_expr = std::move(empty_def).value();
      bound_col.on_error_expr = std::move(error_def).value();
    } else if (col.kind == JsonTableColKind::EXISTS) {
      // PG 17/18 allows `EXISTS` columns of any type to which `BOOLEAN` can be
      // cast (`BOOLEAN`, `INT4`, `INT8`, `TEXT`, etc.) and rejects non-castable
      // types such as `JSONB` with `42804`.
      const bool bool_castable =
          (bound_col.type.id == TypeId::BOOLEAN) ||
          (bound_col.type.id != TypeId::INVALID &&
           bound_col.type.id != TypeId::SQL_NULL &&
           Value::MakeBool(true).CastTo(bound_col.type).ok());
      if (!bool_castable) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "cannot cast type boolean to {} for JSON_TABLE EXISTS column "
            "\"{}\"",
            bound_col.type.Name(), col.name);
      }

      if (col.on_empty.kind != JsonBehaviorKind::UNSPEC) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "ON EMPTY is not allowed for JSON_TABLE EXISTS column");
      }
      if (Status st = ValidateExistsColumnErrorBehavior(col.on_error.kind);
          !st.ok()) {
        return st;
      }

      bound_col.on_empty = JsonBehaviorKind::UNSPEC;
      bound_col.on_error = (col.on_error.kind == JsonBehaviorKind::UNSPEC)
                               ? JsonBehaviorKind::FALSE_VAL
                               : col.on_error.kind;
    }

    flat_columns->push_back(TableFuncColumn{bound_col.name, bound_col.type});
    plan_node->columns.push_back(std::move(bound_col));
  }

  return plan_node;
}

// Visits every bound expression inside `plan` (`on_empty_expr`, `on_error_expr`)
// to collect depth-1 lateral outer bindings.
void CollectPlanOuterBindingsAtDepth(const BoundJsonTablePlanNode* plan,
                                     uint32_t target_depth,
                                     std::set<ColumnBinding>* out_bindings) {
  if (plan == nullptr) {
    return;
  }
  for (const BoundJsonTableColumn& col : plan->columns) {
    CollectExprOuterBindingsAtDepth(col.on_empty_expr.get(), target_depth,
                                    out_bindings);
    CollectExprOuterBindingsAtDepth(col.on_error_expr.get(), target_depth,
                                    out_bindings);
  }
  for (const auto& child : plan->nested_children) {
    CollectPlanOuterBindingsAtDepth(child.get(), target_depth, out_bindings);
  }
}

// Collapses the unused depth-1 sibling frame across all column default
// expressions when `JSON_TABLE` did not actually reference any lateral column.
void DecrementOuterDepthsInPlan(BoundJsonTablePlanNode* plan,
                                uint32_t min_depth) {
  if (plan == nullptr) {
    return;
  }
  for (BoundJsonTableColumn& col : plan->columns) {
    DecrementOuterDepthsInExpr(col.on_empty_expr.get(), min_depth);
    DecrementOuterDepthsInExpr(col.on_error_expr.get(), min_depth);
  }
  for (auto& child : plan->nested_children) {
    DecrementOuterDepthsInPlan(child.get(), min_depth);
  }
}

}  // namespace

Result<std::unique_ptr<BoundTableRef>> BindJsonTableExpr(
    const ast::JsonTableExpr& jt, const CatalogView& catalog,
    ParamBindState* params, const CteScope* cte_scope,
    const BindContext* parent_ctx, BindContext* out_ctx,
    const BindContext* lateral_ctx, const BindContext* forbidden_lateral_ctx,
    ViewExpandState* view_state) {
  if (jt.context_expr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: JsonTableExpr missing context expression");
  }
  if (jt.on_error != JsonBehaviorKind::EMPTY_ARRAY &&
      jt.on_error != JsonBehaviorKind::ERROR_VAL) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "invalid top-level ON ERROR behavior for JSON_TABLE");
  }

  auto bind_payload =
      [&](const BindContext& target_ctx) -> Result<BoundJsonTablePayload> {
    auto ctx_res = BindJsonContextExpr(*jt.context_expr, jt.context_format,
                                       "JSON_TABLE", target_ctx);
    if (!ctx_res.ok()) {
      return ctx_res.status();
    }

    auto passing_res = BindJsonPassingArgs(jt.passing, "JSON_TABLE",
                                           target_ctx);
    if (!passing_res.ok()) {
      return passing_res.status();
    }

    std::unordered_set<std::string> seen_col_names;
    std::unordered_set<std::string> seen_path_names;
    std::vector<TableFuncColumn> flat_columns;

    auto plan_res = BindJsonTablePlanLevel(
        jt.root_path_str, jt.root_path_name, jt.columns, /*depth=*/0,
        target_ctx, &seen_col_names, &seen_path_names, &flat_columns);
    if (!plan_res.ok()) {
      return plan_res.status();
    }

    if (flat_columns.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "JSON_TABLE must define at least one column");
    }

    return BoundJsonTablePayload{
        .context_expr = std::move(ctx_res).value(),
        .passing = std::move(passing_res).value(),
        .root_plan = std::move(plan_res).value(),
        .flat_columns = std::move(flat_columns),
    };
  };

  // `JSON_TABLE` in `FROM` is implicitly `LATERAL` per SQL:2016 and PostgreSQL
  // 17/18 whenever preceding sibling `FROM` relations are in scope.
  const bool has_lateral_scope =
      (lateral_ctx != nullptr && !lateral_ctx->tables.empty());
  BindContext arg_ctx;
  arg_ctx.params = params;
  arg_ctx.parent = has_lateral_scope ? lateral_ctx : parent_ctx;
  arg_ctx.cte_scope = cte_scope;
  arg_ctx.catalog = catalog;
  arg_ctx.view_expand_state = view_state;

  auto bind_res = bind_payload(arg_ctx);
  if (!bind_res.ok()) {
    if (forbidden_lateral_ctx != nullptr &&
        !forbidden_lateral_ctx->tables.empty() &&
        IsLateralScopeMissingError(bind_res.status())) {
      // Probe against `forbidden_lateral_ctx` using a scratch copy of
      // `ParamBindState` so a failed probe never mutates caller parameter
      // inference state.
      ParamBindState probe_params;
      ParamBindState* probe_params_ptr = nullptr;
      if (params != nullptr) {
        probe_params = *params;
        probe_params_ptr = &probe_params;
      }

      BindContext probe_ctx;
      probe_ctx.params = probe_params_ptr;
      probe_ctx.parent = parent_ctx;
      probe_ctx.cte_scope = cte_scope;
      probe_ctx.catalog = catalog;
      probe_ctx.view_expand_state = view_state;
      if (has_lateral_scope) {
        AppendLateralScopeBindings(*lateral_ctx, &probe_ctx);
      }
      AppendLateralScopeBindings(*forbidden_lateral_ctx, &probe_ctx);

      BindContext probe_arg_ctx;
      probe_arg_ctx.params = probe_params_ptr;
      probe_arg_ctx.parent = &probe_ctx;
      probe_arg_ctx.cte_scope = cte_scope;
      probe_arg_ctx.catalog = catalog;
      probe_arg_ctx.view_expand_state = view_state;
      if (bind_payload(probe_arg_ctx).ok()) {
        return MakeForbiddenLateralJoinError();
      }
    }
    return bind_res.status();
  }

  BoundJsonTablePayload payload = std::move(bind_res).value();

  // Inspect whether any bound expression (`context_expr`, `passing`, or column
  // `DEFAULT` expressions) actually referenced a depth-1 sibling relation. If
  // not, collapse the unused depth frame so enclosing query outer refs remain
  // at exact `outer_depth`.
  bool eff_is_lateral = false;
  std::vector<ColumnBinding> lateral_outer_bindings;
  if (has_lateral_scope) {
    std::set<ColumnBinding> lat_set;
    CollectExprOuterBindingsAtDepth(payload.context_expr.get(),
                                    /*target_depth=*/1, &lat_set);
    for (const BoundJsonPassingArg& p : payload.passing) {
      CollectExprOuterBindingsAtDepth(p.expr.get(), /*target_depth=*/1,
                                      &lat_set);
    }
    CollectPlanOuterBindingsAtDepth(payload.root_plan.get(), /*target_depth=*/1,
                                    &lat_set);

    if (!lat_set.empty()) {
      eff_is_lateral = true;
      lateral_outer_bindings.assign(lat_set.begin(), lat_set.end());
    } else {
      DecrementOuterDepthsInExpr(payload.context_expr.get(), /*min_depth=*/2);
      for (BoundJsonPassingArg& p : payload.passing) {
        DecrementOuterDepthsInExpr(p.expr.get(), /*min_depth=*/2);
      }
      DecrementOuterDepthsInPlan(payload.root_plan.get(), /*min_depth=*/2);
    }
  }

  const std::string eff_alias =
      !jt.alias.empty() ? jt.alias : std::string("json_table");

  if (jt.col_aliases.size() > payload.flat_columns.size()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "table \"" + eff_alias + "\" has " +
            std::to_string(payload.flat_columns.size()) +
            " columns available but " + std::to_string(jt.col_aliases.size()) +
            " columns specified");
  }

  // Apply explicit `AS alias(c1, c2, ...)` column renames and ensure the final
  // exposed column list remains free of duplicate names. Unlike single-column
  // table functions without coldefs, `JSON_TABLE` columns always have explicit
  // names in `COLUMNS (...)`, so a bare table alias `AS jt` preserves them.
  if (!jt.col_aliases.empty()) {
    for (size_t i = 0; i < jt.col_aliases.size(); ++i) {
      payload.flat_columns[i].name = jt.col_aliases[i];
    }
    std::unordered_set<std::string_view> final_names;
    final_names.reserve(payload.flat_columns.size());
    for (const TableFuncColumn& col : payload.flat_columns) {
      if (!final_names.insert(col.name).second) {
        return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                              "column name \"{}\" specified more than once",
                              col.name);
      }
    }
  }

  std::vector<BoundRelationColumn> rel_cols;
  rel_cols.reserve(payload.flat_columns.size());
  for (const TableFuncColumn& col : payload.flat_columns) {
    rel_cols.push_back(BoundRelationColumn{col.name, col.type});
  }

  const uint64_t table_index = AllocateTableIndex();
  TableBinding binding{
      "",
      "json_table",
      eff_alias,
      std::move(rel_cols),
      table_index,
  };
  if (Status st = AddRelationBinding(out_ctx, std::move(binding)); !st.ok()) {
    return st;
  }

  return std::make_unique<BoundJsonTableRef>(
      std::move(payload.context_expr), jt.context_format,
      std::move(payload.passing), std::move(payload.root_plan), jt.on_error,
      eff_alias, std::move(payload.flat_columns), table_index, eff_is_lateral,
      std::move(lateral_outer_bindings));
}

}  // namespace rocksql::binder_detail
