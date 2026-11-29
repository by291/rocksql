// =============================================================================
// planner/explain.cpp — Physical Plan EXPLAIN & EXPLAIN ANALYZE Tree Formatter
// =============================================================================

#include "planner/explain.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {
namespace {

std::string EscapeSqlStringLiteral(std::string_view sv) {
  std::string out;
  out.reserve(sv.size() + 2);
  out.push_back('\'');
  for (char ch : sv) {
    if (ch == '\'') {
      out.push_back('\'');
    }
    out.push_back(ch);
  }
  out.push_back('\'');
  return out;
}

std::string FormatValue(const Value& val) {
  if (val.IsNull()) {
    return "NULL";
  }

  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      return val.GetBool() ? "true" : "false";
    case TypeId::TEXT:
      return EscapeSqlStringLiteral(val.GetText());
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return val.ToPgText();
  }

  return val.ToPgText();
}

const char* BinaryOpSymbol(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::ADD:
      return "+";
    case BinaryOp::SUB:
      return "-";
    case BinaryOp::MUL:
      return "*";
    case BinaryOp::DIV:
      return "/";
    case BinaryOp::MOD:
      return "%";
    case BinaryOp::EQ:
      return "=";
    case BinaryOp::NEQ:
      return "!=";
    case BinaryOp::LT:
      return "<";
    case BinaryOp::LTE:
      return "<=";
    case BinaryOp::GT:
      return ">";
    case BinaryOp::GTE:
      return ">=";
    case BinaryOp::CONCAT:
      return "||";
    case BinaryOp::LIKE:
      return "LIKE";
    case BinaryOp::ILIKE:
      return "ILIKE";
    case BinaryOp::REGEX_MATCH:
      return "~";
    case BinaryOp::REGEX_NOT_MATCH:
      return "!~";
    case BinaryOp::REGEX_IMATCH:
      return "~*";
    case BinaryOp::REGEX_NOT_IMATCH:
      return "!~*";
    case BinaryOp::IS_DISTINCT_FROM:
      return "IS DISTINCT FROM";
    case BinaryOp::IS_NOT_DISTINCT_FROM:
      return "IS NOT DISTINCT FROM";
  }
  return "?";
}

const char* AggFuncName(AggFuncKind fn) noexcept {
  switch (fn) {
    case AggFuncKind::COUNT_STAR:
    case AggFuncKind::COUNT:
      return "COUNT";
    case AggFuncKind::SUM:
      return "SUM";
    case AggFuncKind::AVG:
      return "AVG";
    case AggFuncKind::MIN:
      return "MIN";
    case AggFuncKind::MAX:
      return "MAX";
    case AggFuncKind::STRING_AGG:
      return "STRING_AGG";
  }
  return "UNKNOWN";
}

const char* JoinTypeLabel(JoinType jt) noexcept {
  switch (jt) {
    case JoinType::INNER:
      return "INNER";
    case JoinType::LEFT:
      return "LEFT";
    case JoinType::RIGHT:
      return "RIGHT";
    case JoinType::FULL:
      return "FULL";
    case JoinType::CROSS:
      return "CROSS";
    case JoinType::SEMI:
      return "SEMI";
    case JoinType::ANTI:
      return "ANTI";
  }
  return "UNKNOWN";
}

// Formats a bound expression tree into readable SQL-like syntax. When
// `BoundColumnRefExpr::col_name` is empty (e.g., programmatically constructed
// expressions), falls back to `input_schema[col_idx].name`.
std::string FormatBoundExpr(const BoundExpr* expr,
                            const std::vector<ColumnSchema>* input_schema,
                            bool parenthesize_compound = false);

std::string FormatBoundTableRefSummary(const BoundTableRef* ref) {
  if (ref == nullptr) {
    return "<none>";
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& b = static_cast<const BoundBaseTableRef&>(*ref);
      const std::string_view tbl =
          b.table ? std::string_view(b.table->table_name)
                  : std::string_view("<unknown>");
      return b.alias.empty() ? std::string(tbl)
                             : fmt::format("{} {}", tbl, b.alias);
    }
    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& v = static_cast<const BoundVirtualTableRef&>(*ref);
      return v.alias.empty()
                 ? fmt::format("pg_catalog.{}", v.table_name)
                 : fmt::format("pg_catalog.{} {}", v.table_name, v.alias);
    }
    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(*ref);
      return fmt::format("({}) {}", s.subquery ? "SELECT ..." : "?", s.alias);
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      return fmt::format("{} {} JOIN {}",
                         FormatBoundTableRefSummary(j.left.get()),
                         JoinTypeLabel(j.join_type),
                         FormatBoundTableRefSummary(j.right.get()));
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      return tf.alias.empty()
                 ? fmt::format("{}(...)", tf.func_name)
                 : fmt::format("{}(...) {}", tf.func_name, tf.alias);
    }
  }
  return "<unknown>";
}

std::string FormatBoundSelectSummary(const BoundSelect* sel) {
  if (sel == nullptr) {
    return "<null>";
  }

  fmt::memory_buffer buf;
  auto out = std::back_inserter(buf);
  fmt::format_to(out, "SELECT {}", sel->is_distinct ? "DISTINCT " : "");

  std::vector<std::string> items;
  items.reserve(sel->select_list.size());
  for (const BoundSelectItem& item : sel->select_list) {
    items.push_back(FormatBoundExpr(item.expr.get(), nullptr));
  }
  fmt::format_to(out, "{}", fmt::join(items, ", "));

  if (sel->from_ref != nullptr) {
    fmt::format_to(out, " FROM {}",
                   FormatBoundTableRefSummary(sel->from_ref.get()));
  } else if (sel->table != nullptr) {
    fmt::format_to(out, " FROM {}", sel->table->table_name);
  }
  if (sel->where_expr != nullptr) {
    fmt::format_to(out, " WHERE {}",
                   FormatBoundExpr(sel->where_expr.get(), nullptr));
  }
  if (!sel->group_by.empty()) {
    fmt::format_to(out, " GROUP BY ...");
  }
  if (sel->having_expr != nullptr) {
    fmt::format_to(out, " HAVING {}",
                   FormatBoundExpr(sel->having_expr.get(), nullptr));
  }
  if (sel->limit != nullptr) {
    fmt::format_to(out, " LIMIT {}", FormatBoundExpr(sel->limit.get(), nullptr));
  }

  return fmt::to_string(buf);
}

std::string FormatBoundExpr(const BoundExpr* expr,
                            const std::vector<ColumnSchema>* input_schema,
                            bool parenthesize_compound) {
  if (expr == nullptr) {
    return "<null>";
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
      return FormatValue(static_cast<const BoundConstantExpr&>(*expr).value);

    case BoundExprKind::PARAM:
      return fmt::format("${}",
                         static_cast<const BoundParamExpr&>(*expr).param_idx);

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      if (!ref.col_name.empty()) {
        return ref.col_name;
      }
      if (input_schema != nullptr && ref.col_idx < input_schema->size()) {
        return (*input_schema)[ref.col_idx].name;
      }
      return fmt::format("${}", ref.col_idx);
    }

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
      if (!oref.col_name.empty()) {
        return fmt::format("outer#{}", oref.col_name);
      }
      return fmt::format("outer#${}.{}", oref.outer_depth, oref.outer_col_idx);
    }

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(*expr);
      const char* prefix = (u.op == UnaryOp::MINUS) ? "-" : "+";
      return fmt::format(
          "{}{}", prefix,
          FormatBoundExpr(u.arg.get(), input_schema, /*parenthesize=*/true));
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      std::string out = fmt::format(
          "{} {} {}",
          FormatBoundExpr(b.left.get(), input_schema, /*parenthesize=*/true),
          BinaryOpSymbol(b.op),
          FormatBoundExpr(b.right.get(), input_schema, /*parenthesize=*/true));
      return parenthesize_compound ? fmt::format("({})", out) : out;
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*expr);
      if (b.op == BoolOp::NOT) {
        std::string arg_str =
            b.args.empty()
                ? "<null>"
                : FormatBoundExpr(b.args[0].get(), input_schema, true);
        std::string out = fmt::format("NOT {}", arg_str);
        return parenthesize_compound ? fmt::format("({})", out) : out;
      }

      const char* sep = (b.op == BoolOp::AND) ? " AND " : " OR ";
      std::vector<std::string> parts;
      parts.reserve(b.args.size());
      for (const auto& arg : b.args) {
        parts.push_back(FormatBoundExpr(arg.get(), input_schema, true));
      }
      std::string out = fmt::format("{}", fmt::join(parts, sep));
      return (parenthesize_compound && b.args.size() > 1)
                 ? fmt::format("({})", out)
                 : out;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      const char* suffix =
          (nt.op == NullTestOp::IS_NULL) ? " IS NULL" : " IS NOT NULL";
      return fmt::format("{}{}", FormatBoundExpr(nt.arg.get(), input_schema,
                                                 true),
                         suffix);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(*expr);
      return fmt::format("CAST({} AS {})",
                         FormatBoundExpr(c.arg.get(), input_schema, false),
                         c.return_type.Name());
    }

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "CASE");
      for (const auto& w : cs.whens) {
        fmt::format_to(out, " WHEN {} THEN {}",
                       FormatBoundExpr(w.cond.get(), input_schema, false),
                       FormatBoundExpr(w.result.get(), input_schema, false));
      }
      if (cs.else_expr != nullptr) {
        fmt::format_to(
            out, " ELSE {}",
            FormatBoundExpr(cs.else_expr.get(), input_schema, false));
      }
      fmt::format_to(out, " END");
      std::string text = fmt::to_string(buf);
      return parenthesize_compound ? fmt::format("({})", text) : text;
    }

    case BoundExprKind::COALESCE: {
      const auto& co = static_cast<const BoundCoalesceExpr&>(*expr);
      std::vector<std::string> args;
      args.reserve(co.args.size());
      for (const auto& arg : co.args) {
        args.push_back(FormatBoundExpr(arg.get(), input_schema, false));
      }
      return fmt::format("COALESCE({})", fmt::join(args, ", "));
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(*expr);
      const std::string_view label =
          (sf.func != nullptr) ? sf.func->explain_name
                               : std::string_view{"UNKNOWN"};
      std::vector<std::string> args;
      args.reserve(sf.args.size());
      for (const auto& arg : sf.args) {
        args.push_back(FormatBoundExpr(arg.get(), input_schema, false));
      }
      return fmt::format("{}({})", label, fmt::join(args, ", "));
    }

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      if (agg.func == AggFuncKind::COUNT_STAR) {
        return "COUNT(*)";
      }
      if (agg.func == AggFuncKind::STRING_AGG && agg.delim != nullptr) {
        return fmt::format(
            "{}({}, {})", AggFuncName(agg.func),
            FormatBoundExpr(agg.arg.get(), input_schema, false),
            FormatBoundExpr(agg.delim.get(), input_schema, false));
      }
      return fmt::format("{}({})", AggFuncName(agg.func),
                         FormatBoundExpr(agg.arg.get(), input_schema, false));
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      const std::string sub_str = FormatBoundSelectSummary(sub.subquery.get());
      switch (sub.sub_kind) {
        case SubqueryKind::EXISTS:
          return fmt::format("EXISTS({})", sub_str);
        case SubqueryKind::IN_SUBQUERY:
          return fmt::format(
              "{} IN({})",
              FormatBoundExpr(sub.test_expr.get(), input_schema, true),
              sub_str);
        case SubqueryKind::SCALAR:
          return fmt::format("SCALAR({})", sub_str);
        case SubqueryKind::ARRAY:
          return fmt::format("ARRAY({})", sub_str);
      }
      return "<unknown-subquery>";
    }
  }

  return "<unknown>";
}

std::string FormatColumnList(const TableCatalogEntry* table,
                             const std::vector<uint32_t>& col_indices,
                             const std::vector<ColumnSchema>& schema) {
  std::vector<std::string> cols;
  cols.reserve(col_indices.size());
  for (size_t i = 0; i < col_indices.size(); ++i) {
    const uint32_t col_idx = col_indices[i];
    if (table != nullptr && col_idx < table->columns.size()) {
      cols.push_back(table->columns[col_idx].name);
    } else if (i < schema.size()) {
      cols.push_back(schema[i].name);
    } else {
      cols.push_back(fmt::format("${}", col_idx));
    }
  }
  return fmt::format("[{}]", fmt::join(cols, ", "));
}

std::string FormatIndexConditions(const TableCatalogEntry* table,
                                  const IndexScanSpec& spec) {
  std::vector<uint32_t> key_col_indices;
  if (spec.index.has_value()) {
    key_col_indices.reserve(spec.index->key_columns.size());
    for (const IndexColumnDef& kc : spec.index->key_columns) {
      key_col_indices.push_back(kc.col_idx);
    }
  } else if (table != nullptr) {
    key_col_indices = table->pk_col_indices;
  }

  auto col_name_for = [&](size_t key_pos) -> std::string {
    if (key_pos < key_col_indices.size()) {
      const uint32_t idx = key_col_indices[key_pos];
      if (table != nullptr && idx < table->columns.size()) {
        return table->columns[idx].name;
      }
      return fmt::format("${}", idx);
    }
    return fmt::format("key{}", key_pos);
  };

  std::vector<std::string> parts;
  parts.reserve(spec.eq_prefix_exprs.size() + 2);
  for (size_t i = 0; i < spec.eq_prefix_exprs.size(); ++i) {
    parts.push_back(fmt::format(
        "{} = {}", col_name_for(i),
        FormatBoundExpr(spec.eq_prefix_exprs[i].get(), nullptr)));
  }

  const size_t range_pos = spec.eq_prefix_exprs.size();
  if (spec.range_low.has_value()) {
    const char* op = spec.range_low->inclusive ? ">=" : ">";
    parts.push_back(fmt::format(
        "{} {} {}", col_name_for(range_pos), op,
        FormatBoundExpr(spec.range_low->expr.get(), nullptr)));
  }
  if (spec.range_high.has_value()) {
    const char* op = spec.range_high->inclusive ? "<=" : "<";
    parts.push_back(fmt::format(
        "{} {} {}", col_name_for(range_pos), op,
        FormatBoundExpr(spec.range_high->expr.get(), nullptr)));
  }

  return fmt::format("[{}]", fmt::join(parts, ", "));
}

// Concatenates `[lhs || rhs]` column schemas for formatting `SEMI`/`ANTI`
// join predicates whose coordinates span both children even though output
// `schema` exposes the left/probe side only.
std::vector<ColumnSchema> CombineSchemasForExplain(
    const std::vector<ColumnSchema>* lhs,
    const std::vector<ColumnSchema>* rhs) {
  std::vector<ColumnSchema> combined;
  if (lhs != nullptr) {
    combined.insert(combined.end(), lhs->begin(), lhs->end());
  }
  if (rhs != nullptr) {
    combined.insert(combined.end(), rhs->begin(), rhs->end());
  }
  return combined;
}

std::string FormatNodeLine(const PhysicalPlanNode& node) {
  const std::vector<ColumnSchema>* child_schema =
      (!node.children.empty() && node.children[0] != nullptr)
          ? &node.children[0]->schema
          : nullptr;

  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      const std::string_view tbl =
          scan.table ? std::string_view(scan.table->table_name)
                     : std::string_view("<unknown>");
      return fmt::format(
          "SeqScan on {} (cols={})", tbl,
          FormatColumnList(scan.table.get(), scan.projected_col_indices,
                           scan.schema));
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& scan = static_cast<const PhysicalVirtualScanNode&>(node);
      const std::span<const VirtualColumnDef> table_cols =
          (scan.virtual_table != nullptr) ? scan.virtual_table->columns
                                          : std::span<const VirtualColumnDef>{};
      std::vector<std::string_view> cols;
      cols.reserve(scan.projected_col_indices.size());
      for (size_t i = 0; i < scan.projected_col_indices.size(); ++i) {
        const uint32_t col_idx = scan.projected_col_indices[i];
        if (col_idx < table_cols.size()) {
          cols.push_back(table_cols[col_idx].name);
        } else if (i < scan.schema.size()) {
          cols.push_back(scan.schema[i].name);
        } else {
          cols.push_back("?");
        }
      }
      return fmt::format("VirtualScan on pg_catalog.{} (cols=[{}])",
                         scan.table_name, fmt::join(cols, ", "));
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      const std::string_view tbl =
          scan.table ? std::string_view(scan.table->table_name)
                     : std::string_view("<unknown>");
      const std::string_view idx_name =
          scan.spec.index.has_value()
              ? std::string_view(scan.spec.index->index_name)
              : std::string_view("PRIMARY");
      const std::string_view mode =
          scan.spec.is_point_lookup ? "point" : "range";
      const std::string_view covering = scan.spec.is_covering ? "true" : "false";

      return fmt::format(
          "IndexScan on {} using {} ({}, covering={}, cond={}, cols={})", tbl,
          idx_name, mode, covering,
          FormatIndexConditions(scan.table.get(), scan.spec),
          FormatColumnList(scan.table.get(), scan.projected_col_indices,
                           scan.schema));
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      return fmt::format("Filter (cond={})",
                         FormatBoundExpr(filter.predicate.get(), child_schema));
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      std::vector<std::string> items;
      items.reserve(proj.expressions.size());
      for (size_t i = 0; i < proj.expressions.size(); ++i) {
        std::string expr_str =
            FormatBoundExpr(proj.expressions[i].get(), child_schema);
        if (i < proj.schema.size() && !proj.schema[i].name.empty() &&
            proj.schema[i].name != expr_str) {
          items.push_back(
              fmt::format("{} AS {}", expr_str, proj.schema[i].name));
        } else {
          items.push_back(std::move(expr_str));
        }
      }
      return fmt::format("Projection ({})", fmt::join(items, ", "));
    }

    case PhysicalPlanKind::HASH_JOIN: {
      const auto& hj = static_cast<const PhysicalHashJoinNode&>(node);
      const std::vector<ColumnSchema>* build_schema =
          (hj.children.size() > 0 && hj.children[0] != nullptr)
              ? &hj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* probe_schema =
          (hj.children.size() > 1 && hj.children[1] != nullptr)
              ? &hj.children[1]->schema
              : nullptr;

      std::vector<std::string> keys;
      for (size_t i = 0;
           i < hj.build_keys.size() && i < hj.probe_keys.size(); ++i) {
        keys.push_back(
            fmt::format("{} = {}",
                        FormatBoundExpr(hj.build_keys[i].get(), build_schema),
                        FormatBoundExpr(hj.probe_keys[i].get(), probe_schema)));
      }

      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "HashJoin [{}] (keys=[{}]",
                     JoinTypeLabel(hj.join_type), fmt::join(keys, ", "));

      if (hj.residual_condition != nullptr) {
        if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
          const std::vector<ColumnSchema> cond_schema =
              CombineSchemasForExplain(probe_schema, build_schema);
          fmt::format_to(
              out, ", cond={}",
              FormatBoundExpr(hj.residual_condition.get(), &cond_schema));
        } else {
          fmt::format_to(
              out, ", cond={}",
              FormatBoundExpr(hj.residual_condition.get(), &hj.schema));
        }
      }

      fmt::format_to(out, ", build_first={})",
                     hj.output_build_first ? "true" : "false");
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      if (nlj.condition == nullptr) {
        return fmt::format("NestedLoopJoin [{}]", JoinTypeLabel(nlj.join_type));
      }

      std::string cond_str;
      if (nlj.join_type == JoinType::SEMI || nlj.join_type == JoinType::ANTI) {
        const std::vector<ColumnSchema>* left_schema =
            (nlj.children.size() > 0 && nlj.children[0] != nullptr)
                ? &nlj.children[0]->schema
                : nullptr;
        const std::vector<ColumnSchema>* right_schema =
            (nlj.children.size() > 1 && nlj.children[1] != nullptr)
                ? &nlj.children[1]->schema
                : nullptr;
        const std::vector<ColumnSchema> cond_schema =
            CombineSchemasForExplain(left_schema, right_schema);
        cond_str = FormatBoundExpr(nlj.condition.get(), &cond_schema);
      } else {
        cond_str = FormatBoundExpr(nlj.condition.get(), &nlj.schema);
      }
      return fmt::format("NestedLoopJoin [{}] (cond={})",
                         JoinTypeLabel(nlj.join_type), cond_str);
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      std::vector<std::string> group_keys;
      group_keys.reserve(agg.group_by.size());
      for (const auto& g : agg.group_by) {
        group_keys.push_back(FormatBoundExpr(g.get(), child_schema));
      }

      std::vector<std::string> aggs;
      aggs.reserve(agg.aggregates.size());
      for (const auto& a : agg.aggregates) {
        aggs.push_back(FormatBoundExpr(a.get(), child_schema));
      }

      return fmt::format("HashAgg (group_by=[{}], aggs=[{}])",
                         fmt::join(group_keys, ", "), fmt::join(aggs, ", "));
    }

    case PhysicalPlanKind::SORT: {
      const auto& sort = static_cast<const PhysicalSortNode&>(node);
      std::vector<std::string> keys;
      keys.reserve(sort.order_by.size());
      for (const auto& ob : sort.order_by) {
        keys.push_back(fmt::format(
            "{} {} {}", FormatBoundExpr(ob.expr.get(), child_schema),
            ob.is_desc ? "DESC" : "ASC",
            ob.nulls_first ? "NULLS FIRST" : "NULLS LAST"));
      }
      return fmt::format("Sort (keys=[{}])", fmt::join(keys, ", "));
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      std::vector<std::string> parts;
      if (lim.limit != nullptr) {
        parts.push_back(
            fmt::format("limit={}", FormatBoundExpr(lim.limit.get(), nullptr)));
      }
      if (lim.offset != nullptr) {
        parts.push_back(fmt::format(
            "offset={}", FormatBoundExpr(lim.offset.get(), nullptr)));
      }
      return fmt::format("Limit ({})", fmt::join(parts, ", "));
    }

    case PhysicalPlanKind::DISTINCT:
      return "Distinct";

    case PhysicalPlanKind::LOCK_ROWS: {
      const auto& lr = static_cast<const PhysicalLockRowsNode&>(node);
      auto format_clause = [](RowLockMode m, LockWaitPolicy p) -> std::string {
        std::string s =
            (m == RowLockMode::EXCLUSIVE) ? "FOR UPDATE" : "FOR SHARE";
        if (p == LockWaitPolicy::NOWAIT) {
          s += " NOWAIT";
        } else if (p == LockWaitPolicy::SKIP_LOCKED) {
          s += " SKIP LOCKED";
        }
        return s;
      };
      if (lr.targets.empty()) {
        return "LockRows";
      }
      bool uniform = true;
      for (size_t i = 1; i < lr.targets.size(); ++i) {
        if (lr.targets[i].mode != lr.targets[0].mode ||
            lr.targets[i].wait_policy != lr.targets[0].wait_policy) {
          uniform = false;
          break;
        }
      }
      if (uniform) {
        return fmt::format(
            "LockRows (mode={})",
            format_clause(lr.targets[0].mode, lr.targets[0].wait_policy));
      }
      std::vector<std::string> parts;
      parts.reserve(lr.targets.size());
      for (const RowLockPlanTarget& t : lr.targets) {
        const std::string_view tbl =
            t.table ? std::string_view(t.table->table_name)
                    : std::string_view("<unknown>");
        parts.push_back(fmt::format(
            "{}: {}", tbl, format_clause(t.mode, t.wait_policy)));
      }
      return fmt::format("LockRows (targets=[{}])", fmt::join(parts, ", "));
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      return fmt::format("Values (rows={})", vals.rows.size());
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      return fmt::format("FunctionScan on {}", tf.func_name);
    }

    case PhysicalPlanKind::UNION:
      return "Append";

    case PhysicalPlanKind::INSERT: {
      const auto& ins = static_cast<const PhysicalInsertNode&>(node);
      const std::string_view tbl =
          ins.table ? std::string_view(ins.table->table_name)
                    : std::string_view("<unknown>");
      return fmt::format("Insert into {}", tbl);
    }

    case PhysicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const PhysicalUpdateNode&>(node);
      const std::string_view tbl =
          upd.table ? std::string_view(upd.table->table_name)
                    : std::string_view("<unknown>");
      std::vector<std::string> sets;
      sets.reserve(upd.assignments.size());
      for (const auto& a : upd.assignments) {
        std::string col_name =
            (upd.table != nullptr && a.col_idx < upd.table->columns.size())
                ? upd.table->columns[a.col_idx].name
                : fmt::format("${}", a.col_idx);
        sets.push_back(fmt::format(
            "{} = {}", col_name, FormatBoundExpr(a.value.get(), child_schema)));
      }
      return fmt::format("Update {} (set=[{}])", tbl, fmt::join(sets, ", "));
    }

    case PhysicalPlanKind::DELETE: {
      const auto& del = static_cast<const PhysicalDeleteNode&>(node);
      const std::string_view tbl =
          del.table ? std::string_view(del.table->table_name)
                    : std::string_view("<unknown>");
      return fmt::format("Delete from {}", tbl);
    }
  }

  return "<unknown>";
}

const OperatorTelemetry* FindTelemetry(
    const PhysicalPlanNode* node,
    const std::vector<OperatorTelemetry>* actual_stats) noexcept {
  if (actual_stats == nullptr || node == nullptr) {
    return nullptr;
  }
  for (const OperatorTelemetry& t : *actual_stats) {
    if (t.plan_node == node) {
      return &t;
    }
  }
  return nullptr;
}

void AppendPlanLines(const PhysicalPlanNode& node, size_t depth,
                     const std::vector<OperatorTelemetry>* actual_stats,
                     fmt::memory_buffer* buf) {
  auto out = std::back_inserter(*buf);
  if (depth > 0) {
    fmt::format_to(out, "\n{}-> ", std::string(depth * 2, ' '));
  }

  const uint64_t est_rows = static_cast<uint64_t>(
      std::llround(node.estimated_rows < 0.0 ? 0.0 : node.estimated_rows));
  fmt::format_to(out, "{} (cost={:.2f} rows={})", FormatNodeLine(node),
                 node.estimated_cost, est_rows);

  if (const OperatorTelemetry* tel = FindTelemetry(&node, actual_stats)) {
    fmt::format_to(out, " (actual rows={} time={:.2f}ms)", tel->actual_rows,
                   tel->elapsed_ms);
  }

  for (const auto& child : node.children) {
    if (child != nullptr) {
      AppendPlanLines(*child, depth + 1, actual_stats, buf);
    }
  }
}

}  // namespace

std::string FormatExplainTree(
    const PhysicalPlanNode& plan,
    const std::vector<OperatorTelemetry>* actual_stats,
    double total_elapsed_ms) {
  fmt::memory_buffer buf;
  AppendPlanLines(plan, 0, actual_stats, &buf);

  if (actual_stats != nullptr && total_elapsed_ms >= 0.0) {
    fmt::format_to(std::back_inserter(buf), "\nExecution Time: {:.2f} ms",
                   total_elapsed_ms);
  }

  return fmt::to_string(buf);
}

std::string Planner::FormatExplain(
    const PhysicalPlanNode& plan,
    const std::vector<OperatorTelemetry>* actual_stats,
    double total_elapsed_ms) {
  return FormatExplainTree(plan, actual_stats, total_elapsed_ms);
}

}  // namespace rocksql
