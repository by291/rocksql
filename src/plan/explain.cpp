// =============================================================================
// plan/explain.cpp — Physical Plan EXPLAIN & EXPLAIN ANALYZE Tree Formatter
// =============================================================================

#include "plan/explain.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "catalog/index_am.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "plan/physical_expr_visitor.hpp"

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
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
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
    case BinaryOp::JSON_GET:
      return "->";
    case BinaryOp::JSON_GET_TEXT:
      return "->>";
    case BinaryOp::JSON_PATH:
      return "#>";
    case BinaryOp::JSON_PATH_TEXT:
      return "#>>";
    case BinaryOp::JSON_CONTAINS:
      return "@>";
    case BinaryOp::JSON_CONTAINED_BY:
      return "<@";
    case BinaryOp::JSON_EXISTS:
      return "?";
    case BinaryOp::JSON_EXISTS_ANY:
      return "?|";
    case BinaryOp::JSON_EXISTS_ALL:
      return "?&";
    case BinaryOp::JSON_DELETE_PATH:
      return "#-";
    case BinaryOp::JSON_PATH_EXISTS:
      return "@?";
    case BinaryOp::JSON_PATH_MATCH:
      return "@@";
  }
  return "?";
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
    case JoinType::MARK:
      return "MARK";
    case JoinType::SINGLE:
      return "SINGLE";
  }
  return "UNKNOWN";
}

// Maps each precompiled `PhysicalSubqueryExpr*` attached to the current
// physical operator onto its assigned PostgreSQL-style display label
// (`"InitPlan N"` for uncorrelated subqueries, `"SubPlan N"` for correlated
// subqueries).
using SubplanLabelMap =
    std::unordered_map<const PhysicalSubqueryExpr*, std::string>;

// Formats a physical expression tree into readable SQL-like syntax. When
// `PhysicalColumnRefExpr::col_name` is empty (e.g., programmatically
// constructed expressions), falls back to `input_schema[col_idx].name`. When
// `subplan_labels` contains an entry for a precompiled `PhysicalSubqueryExpr`,
// emits `EXISTS(SubPlan N)` / `x IN(InitPlan N)` / `SCALAR(SubPlan N)` /
// `ARRAY(SubPlan N)`.
std::string FormatPhysicalExpr(const PhysicalExpr* expr,
                               const std::vector<ColumnSchema>* input_schema,
                               bool parenthesize_compound = false,
                               const SubplanLabelMap* subplan_labels = nullptr);

std::string FormatPhysicalExpr(const PhysicalExpr* expr,
                               const std::vector<ColumnSchema>* input_schema,
                               bool parenthesize_compound,
                               const SubplanLabelMap* subplan_labels) {
  if (expr == nullptr) {
    return "<null>";
  }

  switch (expr->kind) {
    case PhysicalExprKind::CONSTANT:
      return FormatValue(static_cast<const PhysicalConstantExpr&>(*expr).value);

    case PhysicalExprKind::PARAM:
      return fmt::format(
          "${}", static_cast<const PhysicalParamExpr&>(*expr).param_idx);

    case PhysicalExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const PhysicalColumnRefExpr&>(*expr);
      if (!ref.col_name.empty()) {
        return ref.col_name;
      }
      if (input_schema != nullptr && ref.col_idx < input_schema->size()) {
        return (*input_schema)[ref.col_idx].name;
      }
      return fmt::format("${}", ref.col_idx);
    }

    case PhysicalExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const PhysicalOuterColRefExpr&>(*expr);
      if (!oref.col_name.empty()) {
        return fmt::format("outer#{}", oref.col_name);
      }
      return fmt::format("outer#${}.{}", oref.outer_depth, oref.outer_col_idx);
    }

    case PhysicalExprKind::UNARY: {
      const auto& u = static_cast<const PhysicalUnaryExpr&>(*expr);
      const char* prefix = (u.op == UnaryOp::MINUS) ? "-" : "+";
      return fmt::format(
          "{}{}", prefix,
          FormatPhysicalExpr(u.arg.get(), input_schema,
                             /*parenthesize_compound=*/true, subplan_labels));
    }

    case PhysicalExprKind::BINARY: {
      const auto& b = static_cast<const PhysicalBinaryExpr&>(*expr);
      std::string out = fmt::format(
          "{} {} {}",
          FormatPhysicalExpr(b.left.get(), input_schema,
                             /*parenthesize_compound=*/true, subplan_labels),
          BinaryOpSymbol(b.op),
          FormatPhysicalExpr(b.right.get(), input_schema,
                             /*parenthesize_compound=*/true, subplan_labels));
      return parenthesize_compound ? fmt::format("({})", out) : out;
    }

    case PhysicalExprKind::BOOL: {
      const auto& b = static_cast<const PhysicalBoolExpr&>(*expr);
      if (b.op == BoolOp::NOT) {
        std::string arg_str =
            b.args.empty() ? "<null>"
                           : FormatPhysicalExpr(b.args[0].get(), input_schema,
                                                true, subplan_labels);
        std::string out = fmt::format("NOT {}", arg_str);
        return parenthesize_compound ? fmt::format("({})", out) : out;
      }

      const char* sep = (b.op == BoolOp::AND) ? " AND " : " OR ";
      std::vector<std::string> parts;
      parts.reserve(b.args.size());
      for (const auto& arg : b.args) {
        parts.push_back(
            FormatPhysicalExpr(arg.get(), input_schema, true, subplan_labels));
      }
      std::string out = fmt::format("{}", fmt::join(parts, sep));
      return (parenthesize_compound && b.args.size() > 1)
                 ? fmt::format("({})", out)
                 : out;
    }

    case PhysicalExprKind::NULL_TEST: {
      const auto& nt = static_cast<const PhysicalNullTestExpr&>(*expr);
      const char* suffix =
          (nt.op == NullTestOp::IS_NULL) ? " IS NULL" : " IS NOT NULL";
      return fmt::format(
          "{}{}",
          FormatPhysicalExpr(nt.arg.get(), input_schema, true, subplan_labels),
          suffix);
    }

    case PhysicalExprKind::CAST: {
      const auto& c = static_cast<const PhysicalCastExpr&>(*expr);
      return fmt::format(
          "CAST({} AS {})",
          FormatPhysicalExpr(c.arg.get(), input_schema, false, subplan_labels),
          c.return_type.Name());
    }

    case PhysicalExprKind::CASE: {
      const auto& cs = static_cast<const PhysicalCaseExpr&>(*expr);
      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "CASE");
      for (const auto& w : cs.whens) {
        fmt::format_to(out, " WHEN {} THEN {}",
                       FormatPhysicalExpr(w.cond.get(), input_schema, false,
                                          subplan_labels),
                       FormatPhysicalExpr(w.result.get(), input_schema, false,
                                          subplan_labels));
      }
      if (cs.else_expr != nullptr) {
        fmt::format_to(out, " ELSE {}",
                       FormatPhysicalExpr(cs.else_expr.get(), input_schema,
                                          false, subplan_labels));
      }
      fmt::format_to(out, " END");
      std::string text = fmt::to_string(buf);
      return parenthesize_compound ? fmt::format("({})", text) : text;
    }

    case PhysicalExprKind::COALESCE: {
      const auto& co = static_cast<const PhysicalCoalesceExpr&>(*expr);
      std::vector<std::string> args;
      args.reserve(co.args.size());
      for (const auto& arg : co.args) {
        args.push_back(
            FormatPhysicalExpr(arg.get(), input_schema, false, subplan_labels));
      }
      return fmt::format("COALESCE({})", fmt::join(args, ", "));
    }

    case PhysicalExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(*expr);
      const std::string_view label = (sf.func != nullptr)
                                         ? sf.func->explain_name
                                         : std::string_view{"UNKNOWN"};
      std::vector<std::string> args;
      args.reserve(sf.args.size());
      for (const auto& arg : sf.args) {
        args.push_back(
            FormatPhysicalExpr(arg.get(), input_schema, false, subplan_labels));
      }
      return fmt::format("{}({})", label, fmt::join(args, ", "));
    }

    case PhysicalExprKind::SUBQUERY: {
      const auto& sub = static_cast<const PhysicalSubqueryExpr&>(*expr);
      std::string sub_str;
      if (subplan_labels != nullptr) {
        if (auto it = subplan_labels->find(&sub); it != subplan_labels->end()) {
          sub_str = it->second;
        }
      }
      if (sub_str.empty()) {
        sub_str = "<subplan>";
      }

      switch (sub.sub_kind) {
        case SubqueryKind::EXISTS:
          return fmt::format("EXISTS({})", sub_str);
        case SubqueryKind::IN_SUBQUERY:
          return fmt::format(
              "{} IN({})",
              FormatPhysicalExpr(sub.test_expr.get(), input_schema, true,
                                 subplan_labels),
              sub_str);
        case SubqueryKind::ANY_SUBQUERY:
          return fmt::format(
              "{} {} ANY({})",
              FormatPhysicalExpr(sub.test_expr.get(), input_schema, true,
                                 subplan_labels),
              BinaryOpSymbol(sub.compare_op), sub_str);
        case SubqueryKind::ALL_SUBQUERY:
          return fmt::format(
              "{} {} ALL({})",
              FormatPhysicalExpr(sub.test_expr.get(), input_schema, true,
                                 subplan_labels),
              BinaryOpSymbol(sub.compare_op), sub_str);
        case SubqueryKind::SCALAR:
          return fmt::format("SCALAR({})", sub_str);
        case SubqueryKind::ARRAY:
          return fmt::format("ARRAY({})", sub_str);
        case SubqueryKind::JSON_ARRAY:
          return fmt::format("JSON_ARRAY({})", sub_str);
      }
      return "<unknown-subquery>";
    }

    case PhysicalExprKind::JSON_EXPR: {
      const auto& je = static_cast<const PhysicalJsonExpr&>(*expr);
      const char* name =
          (je.op == JsonQueryOp::EXISTS)
              ? "JSON_EXISTS"
              : ((je.op == JsonQueryOp::VALUE) ? "JSON_VALUE" : "JSON_QUERY");
      std::string out = fmt::format(
          "{}({}, {}", name,
          FormatPhysicalExpr(je.context_expr.get(), input_schema, false,
                             subplan_labels),
          FormatPhysicalExpr(je.path_expr.get(), input_schema, false,
                             subplan_labels));
      if (!je.passing.empty()) {
        out += " PASSING ";
        for (size_t i = 0; i < je.passing.size(); ++i) {
          if (i > 0) {
            out += ", ";
          }
          out += FormatPhysicalExpr(je.passing[i].expr.get(), input_schema,
                                    false, subplan_labels);
          out += " AS " + je.passing[i].name;
        }
      }
      out += ')';
      return out;
    }
  }

  return "<unknown>";
}

std::string FormatPhysicalAggSpec(const PhysicalAggSpec& agg,
                                  const std::vector<ColumnSchema>* input_schema,
                                  const SubplanLabelMap* subplan_labels) {
  const std::string_view label = (agg.func != nullptr)
                                     ? agg.func->explain_name
                                     : std::string_view{"UNKNOWN"};

  std::string out;
  if (agg.is_star) {
    out = fmt::format("{}(*)", label);
  } else {
    std::vector<std::string> args;
    args.reserve(agg.args.size());
    for (const auto& arg : agg.args) {
      args.push_back(
          FormatPhysicalExpr(arg.get(), input_schema, false, subplan_labels));
    }
    std::string order_suffix;
    if (!agg.order_by.empty()) {
      std::vector<std::string> obs;
      obs.reserve(agg.order_by.size());
      for (const PhysicalOrderByItem& ob : agg.order_by) {
        obs.push_back(fmt::format(
            "{} {} NULLS {}",
            FormatPhysicalExpr(ob.expr.get(), input_schema, false,
                               subplan_labels),
            ob.is_desc ? "DESC" : "ASC",
            ob.nulls_first ? "FIRST" : "LAST"));
      }
      order_suffix = fmt::format(" ORDER BY {}", fmt::join(obs, ", "));
    }
    out = fmt::format("{}({}{}{})", label, agg.is_distinct ? "DISTINCT " : "",
                      fmt::join(args, ", "), order_suffix);
  }

  if (agg.filter_expr != nullptr) {
    out += fmt::format(" FILTER (WHERE {})",
                       FormatPhysicalExpr(agg.filter_expr.get(), input_schema,
                                          false, subplan_labels));
  }
  return out;
}

std::string FormatPhysicalWindowSpec(
    const PhysicalWindowSpec& w, const std::vector<ColumnSchema>* input_schema,
    const SubplanLabelMap* subplan_labels) {
  const std::string name(
      (w.win_kind == WindowFuncKind::AGGREGATE && w.agg_func != nullptr)
          ? w.agg_func->explain_name
          : WindowFuncExplainName(w.win_kind));

  std::string call;
  if (w.is_star) {
    call = fmt::format("{}(*)", name);
  } else {
    std::vector<std::string> args;
    args.reserve(w.args.size());
    for (const auto& a : w.args) {
      args.push_back(
          FormatPhysicalExpr(a.get(), input_schema, false, subplan_labels));
    }
    call = fmt::format("{}({})", name, fmt::join(args, ", "));
  }

  if (w.filter_expr != nullptr) {
    call += fmt::format(" FILTER (WHERE {})",
                        FormatPhysicalExpr(w.filter_expr.get(), input_schema,
                                           false, subplan_labels));
  }
  return call;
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

std::string FormatIndexConditions(
    const TableCatalogEntry* table, const PhysicalIndexScanSpec& spec,
    const SubplanLabelMap* subplan_labels,
    const std::vector<ColumnSchema>* bound_expr_schema = nullptr) {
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
    if (spec.index.has_value() && key_pos < spec.index->key_columns.size() &&
        spec.index->key_columns[key_pos].is_expression) {
      const std::string& expr_sql = spec.index->key_columns[key_pos].expr_sql;
      if (!expr_sql.empty()) {
        return expr_sql;
      }
      return fmt::format("expr{}", key_pos);
    }
    if (key_pos < key_col_indices.size()) {
      const uint32_t idx = key_col_indices[key_pos];
      if (table != nullptr && idx < table->columns.size()) {
        return table->columns[idx].name;
      }
      return fmt::format("${}", idx);
    }
    return fmt::format("key{}", key_pos);
  };

  auto format_single_range = [&](const PhysicalIndexScanRange& rng,
                                 bool parenthesize_multi) -> std::string {
    std::vector<std::string> parts;
    parts.reserve(rng.eq_prefix_exprs.size() + 2);
    for (size_t i = 0; i < rng.eq_prefix_exprs.size(); ++i) {
      parts.push_back(fmt::format(
          "{} = {}", col_name_for(i),
          FormatPhysicalExpr(rng.eq_prefix_exprs[i].get(), bound_expr_schema,
                             false, subplan_labels)));
    }

    const size_t range_pos = rng.eq_prefix_exprs.size();
    if (rng.range_low.has_value()) {
      const char* op = rng.range_low->inclusive ? ">=" : ">";
      parts.push_back(fmt::format(
          "{} {} {}", col_name_for(range_pos), op,
          FormatPhysicalExpr(rng.range_low->expr.get(), bound_expr_schema,
                             false, subplan_labels)));
    }
    if (rng.range_high.has_value()) {
      const char* op = rng.range_high->inclusive ? "<=" : "<";
      parts.push_back(fmt::format(
          "{} {} {}", col_name_for(range_pos), op,
          FormatPhysicalExpr(rng.range_high->expr.get(), bound_expr_schema,
                             false, subplan_labels)));
    }
    if (!rng.range_low.has_value() && !rng.range_high.has_value() &&
        rng.exclude_range_col_nulls && range_pos < key_col_indices.size()) {
      parts.push_back(fmt::format("{} IS NOT NULL", col_name_for(range_pos)));
    }

    if (parenthesize_multi && parts.size() > 1) {
      return fmt::format("({})", fmt::join(parts, ", "));
    }
    return fmt::format("{}", fmt::join(parts, ", "));
  };

  if (spec.ranges.empty()) {
    return "[]";
  }

  if (spec.ranges.size() == 1) {
    return fmt::format("[{}]", format_single_range(spec.ranges[0], false));
  }

  // Cap multi-range EXPLAIN display at 4 intervals so large IN (...) lists stay
  // concise and readable.
  constexpr size_t kMaxDisplayedRanges = 4;
  const size_t display_count =
      std::min(spec.ranges.size(), kMaxDisplayedRanges);
  std::vector<std::string> range_strs;
  range_strs.reserve(display_count);
  for (size_t i = 0; i < display_count; ++i) {
    range_strs.push_back(format_single_range(spec.ranges[i], true));
  }

  if (spec.ranges.size() > kMaxDisplayedRanges) {
    return fmt::format("[{} ... (+{} more)]", fmt::join(range_strs, " OR "),
                       spec.ranges.size() - kMaxDisplayedRanges);
  }
  return fmt::format("[{}]", fmt::join(range_strs, " OR "));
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

// Formats a single or multi-column composite `RuntimeFilterProbeSpec` label
// (e.g., `rf#0(k)` or `rf#1(k1, k2)`).
std::string FormatRfProbeLabel(const RuntimeFilterProbeSpec& rf,
                               const std::vector<ColumnSchema>& scan_schema,
                               const TableCatalogEntry* table) {
  auto col_name_for = [&](uint32_t pcol, uint32_t tcol) -> std::string_view {
    if (pcol < scan_schema.size() && !scan_schema[pcol].name.empty()) {
      return scan_schema[pcol].name;
    }
    if (table != nullptr && tcol < table->columns.size()) {
      return table->columns[tcol].name;
    }
    return "?";
  };

  if (rf.IsComposite()) {
    std::vector<std::string_view> names;
    names.reserve(rf.probe_col_indices.size());
    for (size_t i = 0; i < rf.probe_col_indices.size(); ++i) {
      const uint32_t tcol =
          (i < rf.table_col_indices.size()) ? rf.table_col_indices[i] : 0u;
      names.push_back(col_name_for(rf.probe_col_indices[i], tcol));
    }
    return fmt::format("rf#{}({})", rf.filter_id, fmt::join(names, ", "));
  }
  return fmt::format("rf#{}({})", rf.filter_id,
                     col_name_for(rf.probe_col_idx, rf.table_col_idx));
}

std::string_view SpatialPredKindName(SpatialPredKind kind) noexcept {
  switch (kind) {
    case SpatialPredKind::BBOX_OVERLAPS:
      return "bbox_overlaps";
    case SpatialPredKind::INTERSECTS:
      return "intersects";
    case SpatialPredKind::CONTAINS:
      return "contains";
    case SpatialPredKind::WITHIN:
      return "within";
    case SpatialPredKind::COVERS:
      return "covers";
    case SpatialPredKind::COVERED_BY:
      return "covered_by";
    case SpatialPredKind::TOUCHES:
      return "touches";
    case SpatialPredKind::CROSSES:
      return "crosses";
    case SpatialPredKind::OVERLAPS:
      return "overlaps";
    case SpatialPredKind::EQUALS:
      return "equals";
    case SpatialPredKind::DWITHIN:
      return "dwithin";
    case SpatialPredKind::DWITHIN_SPHERE:
      return "dwithin_sphere";
  }
  return "unknown";
}

std::string FormatSpatialPredSummary(
    const std::vector<std::vector<SpatialPredicateAtom>>& dnf) {
  if (dnf.empty()) {
    return "none";
  }
  if (dnf.size() == 1) {
    if (dnf[0].empty()) {
      return "none";
    }
    if (dnf[0].size() == 1) {
      return std::string(SpatialPredKindName(dnf[0][0].kind));
    }
    return fmt::format("and({})", dnf[0].size());
  }
  return fmt::format("dnf({})", dnf.size());
}

std::string FormatNodeLine(
    const PhysicalPlanNode& node, const SubplanLabelMap* subplan_labels,
    const std::vector<ColumnSchema>* override_input_schema = nullptr) {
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
      const bool is_columnar =
          (scan.scan_format == StorageFormat::COLUMNAR_PAX);
      const std::string_view scan_name = is_columnar
                                             ? std::string_view("ColumnarScan")
                                             : std::string_view("SeqScan");
      const std::string_view format_tag =
          is_columnar ? std::string_view(" [columnar_replica]")
                      : std::string_view("");
      if (scan.rf_probes.empty()) {
        return fmt::format(
            "{} on {}{} (cols={})", scan_name, tbl, format_tag,
            FormatColumnList(scan.table.get(), scan.projected_col_indices,
                             scan.schema));
      }
      std::vector<std::string> rf_items;
      rf_items.reserve(scan.rf_probes.size());
      for (const RuntimeFilterProbeSpec& rf : scan.rf_probes) {
        rf_items.push_back(
            FormatRfProbeLabel(rf, scan.schema, scan.table.get()));
      }
      return fmt::format(
          "{} on {}{} (cols={}, rf=[{}])", scan_name, tbl, format_tag,
          FormatColumnList(scan.table.get(), scan.projected_col_indices,
                           scan.schema),
          fmt::join(rf_items, ", "));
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
          cols.emplace_back("?");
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
          scan.spec.AllPointLookups()
              ? (scan.spec.ranges.size() > 1 ? "multi-point" : "point")
              : (scan.spec.IsFullIndexScan()
                     ? "full"
                     : (scan.spec.ranges.size() > 1 ? "multi-range" : "range"));
      const std::string_view covering =
          scan.spec.is_covering ? "true" : "false";
      const std::string_view dir_suffix =
          (scan.spec.scan_direction == ScanDirection::BACKWARD) ? ", backward"
                                                                : "";

      if (scan.rf_probes.empty()) {
        return fmt::format(
            "IndexScan on {} using {} ({}, covering={}{}, cond={}, cols={})",
            tbl, idx_name, mode, covering, dir_suffix,
            FormatIndexConditions(scan.table.get(), scan.spec, subplan_labels,
                                  override_input_schema),
            FormatColumnList(scan.table.get(), scan.projected_col_indices,
                             scan.schema));
      }
      std::vector<std::string> rf_items;
      rf_items.reserve(scan.rf_probes.size());
      for (const RuntimeFilterProbeSpec& rf : scan.rf_probes) {
        rf_items.push_back(
            FormatRfProbeLabel(rf, scan.schema, scan.table.get()));
      }
      return fmt::format(
          "IndexScan on {} using {} ({}, covering={}{}, cond={}, cols={}, "
          "rf=[{}])",
          tbl, idx_name, mode, covering, dir_suffix,
          FormatIndexConditions(scan.table.get(), scan.spec, subplan_labels,
                                override_input_schema),
          FormatColumnList(scan.table.get(), scan.projected_col_indices,
                           scan.schema),
          fmt::join(rf_items, ", "));
    }

    case PhysicalPlanKind::MULTI_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalMultiIndexScanNode&>(node);
      const std::string_view tbl =
          scan.table ? std::string_view(scan.table->table_name)
                     : std::string_view("<unknown>");
      const std::string_view op_name =
          (scan.combine_op == MultiIndexCombineOp::BITMAP_OR) ? "BitmapOr"
                                                              : "BitmapAnd";
      std::vector<std::string> idx_names;
      idx_names.reserve(scan.branches.size());
      for (const PhysicalIndexScanSpec& br : scan.branches) {
        idx_names.emplace_back(br.index.has_value()
                                   ? std::string_view(br.index->index_name)
                                   : std::string_view("PRIMARY"));
      }
      if (scan.rf_probes.empty()) {
        return fmt::format(
            "MultiIndexScan [{}] on {} using [{}] (cols={})", op_name, tbl,
            fmt::join(idx_names, ", "),
            FormatColumnList(scan.table.get(), scan.projected_col_indices,
                             scan.schema));
      }
      std::vector<std::string> rf_items;
      rf_items.reserve(scan.rf_probes.size());
      for (const RuntimeFilterProbeSpec& rf : scan.rf_probes) {
        rf_items.push_back(
            FormatRfProbeLabel(rf, scan.schema, scan.table.get()));
      }
      return fmt::format(
          "MultiIndexScan [{}] on {} using [{}] (cols={}, rf=[{}])", op_name,
          tbl, fmt::join(idx_names, ", "),
          FormatColumnList(scan.table.get(), scan.projected_col_indices,
                           scan.schema),
          fmt::join(rf_items, ", "));
    }

    case PhysicalPlanKind::VECTOR_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalVectorIndexScanNode&>(node);
      const std::string_view tbl =
          scan.table ? std::string_view(scan.table->table_name)
                     : std::string_view("<unknown>");
      const std::string_view idx_name =
          scan.index.index_name.empty()
              ? std::string_view("<unknown>")
              : std::string_view(scan.index.index_name);
      const std::string_view metric_name = [&]() -> std::string_view {
        switch (scan.metric) {
          case VectorDistanceMetric::L2:
            return "l2";
          case VectorDistanceMetric::COSINE:
            return "cosine";
          case VectorDistanceMetric::IP:
            return "ip";
        }
        return "unknown";
      }();

      std::string out = fmt::format(
          "VectorIndexScan on {} using {} (metric={}, dim={}, limit={}", tbl,
          idx_name, metric_name, scan.dim, scan.limit);
      if (const HnswIndexSpec* hnsw_spec = scan.index.SpecAs<HnswIndexSpec>();
          hnsw_spec != nullptr &&
          hnsw_spec->quantization != VectorQuantization::NONE) {
        fmt::format_to(std::back_inserter(out), ", quant={}",
                       VectorQuantizationName(hnsw_spec->quantization));
      }
      if (scan.offset > 0) {
        fmt::format_to(std::back_inserter(out), ", offset={}", scan.offset);
      }
      fmt::format_to(std::back_inserter(out), ", cols={}",
                     FormatColumnList(scan.table.get(),
                                      scan.projected_col_indices, scan.schema));
      if (scan.emit_distance_col) {
        out += ", emit_dist=true";
      }
      if (scan.residual_filter != nullptr && scan.table != nullptr) {
        std::vector<ColumnSchema> base_schema;
        base_schema.reserve(scan.table->columns.size());
        for (const ColumnDef& col : scan.table->columns) {
          base_schema.push_back(ColumnSchema{col.name, col.type});
        }
        fmt::format_to(std::back_inserter(out), ", filter={}",
                       FormatPhysicalExpr(scan.residual_filter.get(),
                                          &base_schema, false, subplan_labels));
      }
      out.push_back(')');
      return out;
    }

    case PhysicalPlanKind::BM25_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalBm25IndexScanNode&>(node);
      const std::string_view tbl =
          scan.table ? std::string_view(scan.table->table_name)
                     : std::string_view("<unknown>");
      const std::string_view idx_name =
          scan.index.index_name.empty()
              ? std::string_view("<unknown>")
              : std::string_view(scan.index.index_name);
      const Bm25IndexSpec* bm25_spec = scan.index.SpecAs<Bm25IndexSpec>();
      const std::string_view tok_name =
          (bm25_spec != nullptr) ? TextTokenizerName(bm25_spec->tokenizer)
                                 : std::string_view("standard");

      std::string out = fmt::format(
          "Bm25IndexScan on {} using {} (mode={}, tokenizer={}", tbl, idx_name,
          scan.ordered_by_score ? "topk" : "filter", tok_name);
      if (scan.ordered_by_score) {
        fmt::format_to(std::back_inserter(out), ", limit={}", scan.limit);
        if (scan.offset > 0) {
          fmt::format_to(std::back_inserter(out), ", offset={}", scan.offset);
        }
      }
      fmt::format_to(std::back_inserter(out), ", cols={}",
                     FormatColumnList(scan.table.get(),
                                      scan.projected_col_indices, scan.schema));
      if (scan.emit_score_col) {
        out += ", emit_score=true";
      }
      if (scan.residual_filter != nullptr && scan.table != nullptr) {
        std::vector<ColumnSchema> base_schema;
        base_schema.reserve(scan.table->columns.size());
        for (const ColumnDef& col : scan.table->columns) {
          base_schema.push_back(ColumnSchema{col.name, col.type});
        }
        fmt::format_to(std::back_inserter(out), ", filter={}",
                       FormatPhysicalExpr(scan.residual_filter.get(),
                                          &base_schema, false, subplan_labels));
      }
      out.push_back(')');
      return out;
    }

    case PhysicalPlanKind::TRIGRAM_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalTrigramIndexScanNode&>(node);
      const std::string_view tbl =
          scan.table ? std::string_view(scan.table->table_name)
                     : std::string_view("<unknown>");
      const std::string_view idx_name =
          scan.index.index_name.empty()
              ? std::string_view("<unknown>")
              : std::string_view(scan.index.index_name);
      const std::string_view mode_str = [&]() noexcept -> std::string_view {
        switch (scan.mode) {
          case TrigramScanMode::PATTERN_FILTER:
            return "pattern";
          case TrigramScanMode::SIMILARITY_FILTER:
            return "similarity_filter";
          case TrigramScanMode::SIMILARITY_TOPK:
            return "similarity_topk";
        }
        return "pattern";
      }();
      const TrigramIndexSpec* trigram_spec =
          scan.index.SpecAs<TrigramIndexSpec>();
      const uint8_t gram_sz =
          (trigram_spec != nullptr) ? trigram_spec->gram_size : 3u;
      const bool cjk_bi = (trigram_spec != nullptr) && trigram_spec->cjk_bigram;

      std::string out = fmt::format(
          "TrigramIndexScan on {} using {} (mode={}, gram_size={}, "
          "cjk_bigram={}",
          tbl, idx_name, mode_str, gram_sz, cjk_bi ? "true" : "false");
      if (scan.mode == TrigramScanMode::SIMILARITY_TOPK) {
        fmt::format_to(std::back_inserter(out), ", limit={}", scan.limit);
        if (scan.offset > 0) {
          fmt::format_to(std::back_inserter(out), ", offset={}", scan.offset);
        }
      }
      fmt::format_to(std::back_inserter(out), ", cols={}",
                     FormatColumnList(scan.table.get(),
                                      scan.projected_col_indices, scan.schema));
      if (scan.emit_similarity_col) {
        out += ", emit_similarity=true";
      }
      if (scan.residual_filter != nullptr && scan.table != nullptr) {
        std::vector<ColumnSchema> base_schema;
        base_schema.reserve(scan.table->columns.size());
        for (const ColumnDef& col : scan.table->columns) {
          base_schema.push_back(ColumnSchema{col.name, col.type});
        }
        fmt::format_to(std::back_inserter(out), ", filter={}",
                       FormatPhysicalExpr(scan.residual_filter.get(),
                                          &base_schema, false, subplan_labels));
      }
      out.push_back(')');
      return out;
    }

    case PhysicalPlanKind::GIN_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalGinIndexScanNode&>(node);
      const std::string_view tbl =
          scan.table ? std::string_view(scan.table->table_name)
                     : std::string_view("<unknown>");
      const std::string_view idx_name =
          scan.index.index_name.empty()
              ? std::string_view("<unknown>")
              : std::string_view(scan.index.index_name);
      const GinIndexSpec* gin_spec = scan.index.SpecAs<GinIndexSpec>();
      const GinOpClassKind opclass = (gin_spec != nullptr)
                                         ? gin_spec->opclass
                                         : GinOpClassKind::JSONB_OPS;

      std::string out = fmt::format(
          "GinIndexScan on {} using {} (opclass={}, terms={}, cols={}", tbl,
          idx_name, GinOpClassName(opclass), scan.estimated_term_count,
          FormatColumnList(scan.table.get(), scan.projected_col_indices,
                           scan.schema));
      if (scan.residual_filter != nullptr && scan.table != nullptr) {
        std::vector<ColumnSchema> base_schema;
        base_schema.reserve(scan.table->columns.size());
        for (const ColumnDef& col : scan.table->columns) {
          base_schema.push_back(ColumnSchema{col.name, col.type});
        }
        fmt::format_to(std::back_inserter(out), ", recheck={}",
                       FormatPhysicalExpr(scan.residual_filter.get(),
                                          &base_schema, false, subplan_labels));
      }
      out.push_back(')');
      return out;
    }

    case PhysicalPlanKind::SPATIAL_INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalSpatialIndexScanNode&>(node);
      const std::string_view tbl =
          scan.table ? std::string_view(scan.table->table_name)
                     : std::string_view("<unknown>");
      const std::string_view idx_name =
          scan.index.index_name.empty()
              ? std::string_view("<unknown>")
              : std::string_view(scan.index.index_name);

      std::string out;
      if (scan.mode == SpatialScanMode::KNN_TOPK) {
        const std::string_view metric_name =
            (scan.knn_metric == SpatialKnnMetric::SPHERICAL) ? "spherical"
                                                             : "euclidean";
        out = fmt::format(
            "SpatialIndexScan on {} using {} (mode=knn, metric={}, limit={}",
            tbl, idx_name, metric_name, scan.limit);
        if (scan.offset > 0) {
          fmt::format_to(std::back_inserter(out), ", offset={}", scan.offset);
        }
      } else {
        out = fmt::format(
            "SpatialIndexScan on {} using {} (mode=filter, pred={}", tbl,
            idx_name, FormatSpatialPredSummary(scan.predicate_dnf));
      }

      fmt::format_to(std::back_inserter(out), ", cols={}",
                     FormatColumnList(scan.table.get(),
                                      scan.projected_col_indices, scan.schema));
      if (scan.mode == SpatialScanMode::KNN_TOPK && scan.emit_distance_col) {
        out += ", emit_dist=true";
      }
      if (scan.residual_filter != nullptr && scan.table != nullptr) {
        std::vector<ColumnSchema> base_schema;
        base_schema.reserve(scan.table->columns.size());
        for (const ColumnDef& col : scan.table->columns) {
          base_schema.push_back(ColumnSchema{col.name, col.type});
        }
        fmt::format_to(std::back_inserter(out), ", filter={}",
                       FormatPhysicalExpr(scan.residual_filter.get(),
                                          &base_schema, false, subplan_labels));
      }
      out.push_back(')');
      return out;
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      return fmt::format(
          "Filter (cond={})",
          FormatPhysicalExpr(filter.predicate.get(), child_schema, false,
                             subplan_labels));
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      std::vector<std::string> items;
      items.reserve(proj.expressions.size());
      for (size_t i = 0; i < proj.expressions.size(); ++i) {
        std::string expr_str = FormatPhysicalExpr(
            proj.expressions[i].get(), child_schema, false, subplan_labels);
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
          (!hj.children.empty() && hj.children[0] != nullptr)
              ? &hj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* probe_schema =
          (hj.children.size() > 1 && hj.children[1] != nullptr)
              ? &hj.children[1]->schema
              : nullptr;

      std::vector<std::string> keys;
      for (size_t i = 0; i < hj.build_keys.size() && i < hj.probe_keys.size();
           ++i) {
        const bool is_ndf =
            (i < hj.null_safe_keys.size() && hj.null_safe_keys[i]);
        keys.push_back(
            fmt::format("{} {} {}",
                        FormatPhysicalExpr(hj.build_keys[i].get(), build_schema,
                                           false, subplan_labels),
                        is_ndf ? "IS NOT DISTINCT FROM" : "=",
                        FormatPhysicalExpr(hj.probe_keys[i].get(), probe_schema,
                                           false, subplan_labels)));
      }

      const char* hj_label = JoinTypeLabel(hj.join_type);
      if (hj.output_build_first && hj.join_type == JoinType::SEMI) {
        hj_label = "RIGHT_SEMI";
      } else if (hj.output_build_first && hj.join_type == JoinType::ANTI) {
        hj_label = "RIGHT_ANTI";
      }

      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "HashJoin [{}] (keys=[{}]", hj_label,
                     fmt::join(keys, ", "));

      if (hj.residual_condition != nullptr) {
        if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI ||
            hj.join_type == JoinType::MARK) {
          const std::vector<ColumnSchema> cond_schema =
              hj.output_build_first
                  ? CombineSchemasForExplain(build_schema, probe_schema)
                  : CombineSchemasForExplain(probe_schema, build_schema);
          fmt::format_to(
              out, ", cond={}",
              FormatPhysicalExpr(hj.residual_condition.get(), &cond_schema,
                                 false, subplan_labels));
        } else {
          fmt::format_to(out, ", cond={}",
                         FormatPhysicalExpr(hj.residual_condition.get(),
                                            &hj.schema, false, subplan_labels));
        }
      }
      if (hj.mark_test_expr != nullptr) {
        const std::vector<ColumnSchema> cond_schema =
            CombineSchemasForExplain(probe_schema, build_schema);
        fmt::format_to(out, ", mark_test={}",
                       FormatPhysicalExpr(hj.mark_test_expr.get(), &cond_schema,
                                          false, subplan_labels));
      }

      fmt::format_to(out, ", build_first={}",
                     hj.output_build_first ? "true" : "false");
      if (!hj.rf_builds.empty()) {
        std::vector<std::string> rf_ids;
        rf_ids.reserve(hj.rf_builds.size());
        for (const RuntimeFilterBuildSpec& rf : hj.rf_builds) {
          rf_ids.push_back(fmt::format("rf#{}", rf.filter_id));
        }
        fmt::format_to(out, ", rf_build=[{}]", fmt::join(rf_ids, ", "));
      }
      fmt::format_to(out, ")");
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      const std::vector<ColumnSchema>* left_schema =
          (!mj.children.empty() && mj.children[0] != nullptr)
              ? &mj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* right_schema =
          (mj.children.size() > 1 && mj.children[1] != nullptr)
              ? &mj.children[1]->schema
              : nullptr;

      std::vector<std::string> key_pairs;
      const size_t n_keys = std::min(mj.left_keys.size(), mj.right_keys.size());
      key_pairs.reserve(n_keys);
      for (size_t i = 0; i < n_keys; ++i) {
        key_pairs.push_back(
            fmt::format("{} = {}",
                        FormatPhysicalExpr(mj.left_keys[i].get(), left_schema,
                                           false, subplan_labels),
                        FormatPhysicalExpr(mj.right_keys[i].get(), right_schema,
                                           false, subplan_labels)));
      }

      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "MergeJoin [{}] (keys=[{}]",
                     JoinTypeLabel(mj.join_type), fmt::join(key_pairs, ", "));
      if (mj.residual_condition != nullptr) {
        const std::vector<ColumnSchema> cond_schema =
            CombineSchemasForExplain(left_schema, right_schema);
        fmt::format_to(out, ", residual={}",
                       FormatPhysicalExpr(mj.residual_condition.get(),
                                          &cond_schema, false, subplan_labels));
      }
      fmt::format_to(out, ")");
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::RANGE_JOIN: {
      const auto& rj = static_cast<const PhysicalRangeJoinNode&>(node);
      const std::vector<ColumnSchema>* build_schema =
          (!rj.children.empty() && rj.children[0] != nullptr)
              ? &rj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* probe_schema =
          (rj.children.size() > 1 && rj.children[1] != nullptr)
              ? &rj.children[1]->schema
              : nullptr;

      auto op_str = [](BinaryOp op) noexcept -> std::string_view {
        switch (op) {
          case BinaryOp::LT:
            return "<";
          case BinaryOp::LTE:
            return "<=";
          case BinaryOp::GT:
            return ">";
          case BinaryOp::GTE:
            return ">=";
          default:
            return "?";
        }
      };

      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "RangeJoin [{}] (", JoinTypeLabel(rj.join_type));

      bool has_field = false;
      if (!rj.build_equi_keys.empty() && !rj.probe_equi_keys.empty()) {
        std::vector<std::string> equi_pairs;
        const size_t n_equi =
            std::min(rj.build_equi_keys.size(), rj.probe_equi_keys.size());
        equi_pairs.reserve(n_equi);
        for (size_t i = 0; i < n_equi; ++i) {
          equi_pairs.push_back(fmt::format(
              "{} = {}",
              FormatPhysicalExpr(rj.build_equi_keys[i].get(), build_schema,
                                 false, subplan_labels),
              FormatPhysicalExpr(rj.probe_equi_keys[i].get(), probe_schema,
                                 false, subplan_labels)));
        }
        fmt::format_to(out, "equi=[{}]", fmt::join(equi_pairs, ", "));
        has_field = true;
      }

      const std::string probe_str = FormatPhysicalExpr(
          rj.probe_range_key.get(), probe_schema, false, subplan_labels);
      const std::string lo_str = FormatPhysicalExpr(
          rj.build_lo_key.get(), build_schema, false, subplan_labels);
      if (has_field) {
        fmt::format_to(out, ", ");
      }
      if (rj.mode == RangeJoinMode::INTERVAL) {
        const std::string hi_str = FormatPhysicalExpr(
            rj.build_hi_key.get(), build_schema, false, subplan_labels);
        fmt::format_to(out, "range=({} {} {} AND {} {} {})", probe_str,
                       op_str(rj.lo_op), lo_str, probe_str, op_str(rj.hi_op),
                       hi_str);
      } else {
        fmt::format_to(out, "range=({} {} {})", probe_str, op_str(rj.lo_op),
                       lo_str);
      }

      if (rj.residual_condition != nullptr) {
        const std::vector<ColumnSchema> cond_schema =
            rj.output_build_first
                ? CombineSchemasForExplain(build_schema, probe_schema)
                : CombineSchemasForExplain(probe_schema, build_schema);
        fmt::format_to(out, ", cond={}",
                       FormatPhysicalExpr(rj.residual_condition.get(),
                                          &cond_schema, false, subplan_labels));
      }

      fmt::format_to(out, ", build_first={})",
                     rj.output_build_first ? "true" : "false");
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::SPATIAL_JOIN: {
      const auto& sj = static_cast<const PhysicalSpatialJoinNode&>(node);
      const std::vector<ColumnSchema>* build_schema =
          (!sj.children.empty() && sj.children[0] != nullptr)
              ? &sj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* probe_schema =
          (sj.children.size() > 1 && sj.children[1] != nullptr)
              ? &sj.children[1]->schema
              : nullptr;

      const std::string build_str = FormatPhysicalExpr(
          sj.build_geom_expr.get(), build_schema, false, subplan_labels);
      const std::string probe_str = FormatPhysicalExpr(
          sj.probe_geom_expr.get(), probe_schema, false, subplan_labels);

      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "SpatialJoin [{}] (", JoinTypeLabel(sj.join_type));
      if (sj.pred_kind == SpatialPredKind::BBOX_OVERLAPS) {
        fmt::format_to(out, "{} && {}", build_str, probe_str);
      } else if (sj.probe_radius_expr != nullptr) {
        const std::string radius_str = FormatPhysicalExpr(
            sj.probe_radius_expr.get(), probe_schema, false, subplan_labels);
        fmt::format_to(out, "{}({}, {}, {})", SpatialPredSqlName(sj.pred_kind),
                       build_str, probe_str, radius_str);
      } else {
        fmt::format_to(out, "{}({}, {})", SpatialPredSqlName(sj.pred_kind),
                       build_str, probe_str);
      }

      if (sj.residual_condition != nullptr) {
        const std::vector<ColumnSchema> cond_schema =
            sj.output_build_first
                ? CombineSchemasForExplain(build_schema, probe_schema)
                : CombineSchemasForExplain(probe_schema, build_schema);
        fmt::format_to(out, ", residual={}",
                       FormatPhysicalExpr(sj.residual_condition.get(),
                                          &cond_schema, false, subplan_labels));
      }

      fmt::format_to(out, ")");
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::ASOF_JOIN: {
      const auto& aj = static_cast<const PhysicalAsOfJoinNode&>(node);
      const std::vector<ColumnSchema>* left_schema =
          (!aj.children.empty() && aj.children[0] != nullptr)
              ? &aj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* right_schema =
          (aj.children.size() > 1 && aj.children[1] != nullptr)
              ? &aj.children[1]->schema
              : nullptr;

      auto op_str = [](BinaryOp op) noexcept -> std::string_view {
        switch (op) {
          case BinaryOp::LT:
            return "<";
          case BinaryOp::LTE:
            return "<=";
          case BinaryOp::GT:
            return ">";
          case BinaryOp::GTE:
            return ">=";
          default:
            return "?";
        }
      };

      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "AsOfJoin [{}] (", JoinTypeLabel(aj.join_type));

      if (!aj.left_equi_keys.empty() && !aj.right_equi_keys.empty()) {
        std::vector<std::string> equi_pairs;
        const size_t n_equi =
            std::min(aj.left_equi_keys.size(), aj.right_equi_keys.size());
        equi_pairs.reserve(n_equi);
        for (size_t i = 0; i < n_equi; ++i) {
          equi_pairs.push_back(fmt::format(
              "{} = {}",
              FormatPhysicalExpr(aj.left_equi_keys[i].get(), left_schema, false,
                                 subplan_labels),
              FormatPhysicalExpr(aj.right_equi_keys[i].get(), right_schema,
                                 false, subplan_labels)));
        }
        fmt::format_to(out, "equi=[{}], ", fmt::join(equi_pairs, ", "));
      }

      fmt::format_to(out, "asof=({} {} {}))",
                     FormatPhysicalExpr(aj.right_asof_key.get(), right_schema,
                                        false, subplan_labels),
                     op_str(aj.asof_op),
                     FormatPhysicalExpr(aj.left_asof_key.get(), left_schema,
                                        false, subplan_labels));
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      const std::vector<ColumnSchema>* left_schema =
          (!nlj.children.empty() && nlj.children[0] != nullptr)
              ? &nlj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* right_schema =
          (nlj.children.size() > 1 && nlj.children[1] != nullptr)
              ? &nlj.children[1]->schema
              : nullptr;
      const std::vector<ColumnSchema> cond_schema =
          CombineSchemasForExplain(left_schema, right_schema);

      if (nlj.condition == nullptr && nlj.mark_test_expr == nullptr) {
        return fmt::format("NestedLoopJoin [{}]", JoinTypeLabel(nlj.join_type));
      }

      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "NestedLoopJoin [{}] (",
                     JoinTypeLabel(nlj.join_type));
      bool first = true;
      if (nlj.condition != nullptr) {
        fmt::format_to(out, "cond={}",
                       FormatPhysicalExpr(nlj.condition.get(), &cond_schema,
                                          false, subplan_labels));
        first = false;
      }
      if (nlj.mark_test_expr != nullptr) {
        fmt::format_to(out, "{}mark_test={}", first ? "" : ", ",
                       FormatPhysicalExpr(nlj.mark_test_expr.get(),
                                          &cond_schema, false, subplan_labels));
      }
      fmt::format_to(out, ")");
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::DEPENDENT_JOIN: {
      const auto& dj = static_cast<const PhysicalDependentJoinNode&>(node);
      const std::vector<ColumnSchema>* left_schema =
          (!dj.children.empty() && dj.children[0] != nullptr)
              ? &dj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* right_schema =
          (dj.children.size() > 1 && dj.children[1] != nullptr)
              ? &dj.children[1]->schema
              : nullptr;
      const std::vector<ColumnSchema> cond_schema =
          CombineSchemasForExplain(left_schema, right_schema);

      if (dj.condition == nullptr && dj.mark_test_expr == nullptr) {
        return fmt::format("DependentJoin [{}]", JoinTypeLabel(dj.join_type));
      }
      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "DependentJoin [{}] (", JoinTypeLabel(dj.join_type));
      bool first = true;
      if (dj.condition != nullptr) {
        fmt::format_to(out, "cond={}",
                       FormatPhysicalExpr(dj.condition.get(), &cond_schema,
                                          false, subplan_labels));
        first = false;
      }
      if (dj.mark_test_expr != nullptr) {
        fmt::format_to(out, "{}mark_test={}", first ? "" : ", ",
                       FormatPhysicalExpr(dj.mark_test_expr.get(), &cond_schema,
                                          false, subplan_labels));
      }
      fmt::format_to(out, ")");
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN: {
      const auto& inlj =
          static_cast<const PhysicalIndexNestedLoopJoinNode&>(node);
      const std::vector<ColumnSchema>* outer_schema =
          (!inlj.children.empty() && inlj.children[0] != nullptr)
              ? &inlj.children[0]->schema
              : nullptr;
      const std::vector<ColumnSchema>* inner_schema =
          (inlj.children.size() > 1 && inlj.children[1] != nullptr)
              ? &inlj.children[1]->schema
              : nullptr;

      fmt::memory_buffer buf;
      auto out = std::back_inserter(buf);
      fmt::format_to(out, "IndexNestedLoopJoin [{}]",
                     JoinTypeLabel(inlj.join_type));

      std::vector<std::string> attrs;
      if (inlj.inner_residual_filter != nullptr) {
        attrs.push_back(fmt::format(
            "inner_filter={}",
            FormatPhysicalExpr(inlj.inner_residual_filter.get(), inner_schema,
                               false, subplan_labels)));
      }
      if (inlj.residual_condition != nullptr) {
        // `residual_condition` always evaluates over `outer || inner`
        // uniformly across `INNER`/`LEFT`/`SEMI`/`ANTI` regardless of
        // `output_outer_first`.
        const std::vector<ColumnSchema> cond_schema =
            CombineSchemasForExplain(outer_schema, inner_schema);
        attrs.push_back(fmt::format(
            "join_filter={}",
            FormatPhysicalExpr(inlj.residual_condition.get(), &cond_schema,
                               false, subplan_labels)));
      }
      if (!inlj.output_outer_first) {
        attrs.emplace_back("outer_first=false");
      }

      if (!attrs.empty()) {
        fmt::format_to(out, " ({})", fmt::join(attrs, ", "));
      }
      return fmt::to_string(buf);
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      std::vector<std::string> group_keys;
      group_keys.reserve(agg.group_by.size());
      for (const auto& g : agg.group_by) {
        group_keys.push_back(
            FormatPhysicalExpr(g.get(), child_schema, false, subplan_labels));
      }

      std::vector<std::string> aggs;
      aggs.reserve(agg.aggregates.size());
      for (const PhysicalAggSpec& a : agg.aggregates) {
        aggs.push_back(FormatPhysicalAggSpec(a, child_schema, subplan_labels));
      }

      if (!agg.grouping_sets.empty()) {
        return fmt::format(
            "HashAgg (Grouping Sets: {}, group_by=[{}], aggs=[{}])",
            agg.grouping_sets.size(), fmt::join(group_keys, ", "),
            fmt::join(aggs, ", "));
      }
      return fmt::format("HashAgg (group_by=[{}], aggs=[{}])",
                         fmt::join(group_keys, ", "), fmt::join(aggs, ", "));
    }

    case PhysicalPlanKind::STREAM_AGG: {
      const auto& agg = static_cast<const PhysicalStreamAggNode&>(node);
      std::vector<std::string> group_keys;
      group_keys.reserve(agg.group_by.size());
      for (const auto& g : agg.group_by) {
        group_keys.push_back(
            FormatPhysicalExpr(g.get(), child_schema, false, subplan_labels));
      }

      std::vector<std::string> aggs;
      aggs.reserve(agg.aggregates.size());
      for (const PhysicalAggSpec& a : agg.aggregates) {
        aggs.push_back(FormatPhysicalAggSpec(a, child_schema, subplan_labels));
      }

      return fmt::format("StreamAgg (group_by=[{}], aggs=[{}])",
                         fmt::join(group_keys, ", "), fmt::join(aggs, ", "));
    }

    case PhysicalPlanKind::SORT: {
      const auto& sort = static_cast<const PhysicalSortNode&>(node);
      std::vector<std::string> keys;
      keys.reserve(sort.order_by.size());
      for (const auto& ob : sort.order_by) {
        keys.push_back(
            fmt::format("{} {} {}",
                        FormatPhysicalExpr(ob.expr.get(), child_schema, false,
                                           subplan_labels),
                        ob.is_desc ? "DESC" : "ASC",
                        ob.nulls_first ? "NULLS FIRST" : "NULLS LAST"));
      }
      return fmt::format("Sort (keys=[{}])", fmt::join(keys, ", "));
    }

    case PhysicalPlanKind::TOP_N: {
      const auto& topn = static_cast<const PhysicalTopNNode&>(node);
      std::vector<std::string> keys;
      keys.reserve(topn.order_by.size());
      for (const auto& ob : topn.order_by) {
        keys.push_back(
            fmt::format("{} {} {}",
                        FormatPhysicalExpr(ob.expr.get(), child_schema, false,
                                           subplan_labels),
                        ob.is_desc ? "DESC" : "ASC",
                        ob.nulls_first ? "NULLS FIRST" : "NULLS LAST"));
      }

      std::vector<std::string> attrs;
      attrs.push_back(fmt::format("keys=[{}]", fmt::join(keys, ", ")));
      if (topn.limit != nullptr) {
        attrs.push_back(fmt::format(
            "limit={}", FormatPhysicalExpr(topn.limit.get(), nullptr, false,
                                           subplan_labels)));
      }
      if (topn.offset != nullptr) {
        attrs.push_back(fmt::format(
            "offset={}", FormatPhysicalExpr(topn.offset.get(), nullptr, false,
                                            subplan_labels)));
      }
      return fmt::format("TopN ({})", fmt::join(attrs, ", "));
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      std::vector<std::string> parts;
      if (lim.limit != nullptr) {
        parts.push_back(
            fmt::format("limit={}", FormatPhysicalExpr(lim.limit.get(), nullptr,
                                                       false, subplan_labels)));
      }
      if (lim.offset != nullptr) {
        parts.push_back(fmt::format(
            "offset={}", FormatPhysicalExpr(lim.offset.get(), nullptr, false,
                                            subplan_labels)));
      }
      return fmt::format("Limit ({})", fmt::join(parts, ", "));
    }

    case PhysicalPlanKind::DISTINCT:
      return "Distinct";

    case PhysicalPlanKind::SORTED_DISTINCT:
      return "SortedDistinct";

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
        const std::string_view tbl = t.table
                                         ? std::string_view(t.table->table_name)
                                         : std::string_view("<unknown>");
        parts.push_back(
            fmt::format("{}: {}", tbl, format_clause(t.mode, t.wait_policy)));
      }
      return fmt::format("LockRows (targets=[{}])", fmt::join(parts, ", "));
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      if (subplan_labels != nullptr && !subplan_labels->empty()) {
        std::vector<std::string> row_strs;
        row_strs.reserve(vals.rows.size());
        for (const auto& row : vals.rows) {
          std::vector<std::string> cells;
          cells.reserve(row.size());
          for (const auto& cell : row) {
            cells.push_back(
                FormatPhysicalExpr(cell.get(), nullptr, false, subplan_labels));
          }
          row_strs.push_back(fmt::format("({})", fmt::join(cells, ", ")));
        }
        return fmt::format("Values (rows={}, exprs=[{}])", vals.rows.size(),
                           fmt::join(row_strs, ", "));
      }
      return fmt::format("Values (rows={})", vals.rows.size());
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      const std::string_view fn_name =
          (tf.func != nullptr) ? tf.func->name : std::string_view{"<unknown>"};
      const std::string_view ord_suffix =
          tf.with_ordinality ? " WITH ORDINALITY" : "";
      if (subplan_labels != nullptr && !subplan_labels->empty() &&
          !tf.args.empty()) {
        std::vector<std::string> arg_strs;
        arg_strs.reserve(tf.args.size());
        for (const auto& arg : tf.args) {
          arg_strs.push_back(
              FormatPhysicalExpr(arg.get(), nullptr, false, subplan_labels));
        }
        return fmt::format("FunctionScan on {}{} (args=[{}])", fn_name,
                           ord_suffix, fmt::join(arg_strs, ", "));
      }
      return fmt::format("FunctionScan on {}{}", fn_name, ord_suffix);
    }

    case PhysicalPlanKind::JSON_TABLE: {
      const auto& jt = static_cast<const PhysicalJsonTableNode&>(node);
      if (!jt.alias.empty() && jt.alias != "json_table") {
        return fmt::format("JsonTableScan on {}", jt.alias);
      }
      return "JsonTableScan";
    }

    case PhysicalPlanKind::UNION:
      return "Append";

    case PhysicalPlanKind::PARTITION_APPEND: {
      const auto& pa = static_cast<const PhysicalPartitionAppendNode&>(node);
      const std::string_view tbl =
          pa.parent_table ? std::string_view(pa.parent_table->table_name)
                          : std::string_view("<unknown>");
      std::string out = fmt::format(
          "PartitionAppend on {} (partitions={}/{}, pruned_static={}", tbl,
          pa.children.size(), pa.total_partition_count,
          pa.statically_pruned_count);
      if (pa.preserve_order) {
        out += ", ordered=true";
      }
      if (!pa.dynamic_prune_clauses.empty()) {
        fmt::format_to(std::back_inserter(out), ", dynamic_prune_clauses={}",
                       pa.dynamic_prune_clauses.size());
      }
      if (!pa.rf_probes.empty()) {
        std::vector<std::string> rf_items;
        rf_items.reserve(pa.rf_probes.size());
        for (const RuntimeFilterProbeSpec& rf : pa.rf_probes) {
          rf_items.push_back(fmt::format("#{}", rf.filter_id));
        }
        fmt::format_to(std::back_inserter(out), ", rf=[{}]",
                       fmt::join(rf_items, ", "));
      }
      out.push_back(')');
      return out;
    }

    case PhysicalPlanKind::SET_OP: {
      const auto& s = static_cast<const PhysicalSetOpNode&>(node);
      switch (s.op) {
        case SetOpKind::INTERSECT:
          return "HashSetOp [INTERSECT]";
        case SetOpKind::INTERSECT_ALL:
          return "HashSetOp [INTERSECT ALL]";
        case SetOpKind::EXCEPT:
          return "HashSetOp [EXCEPT]";
        case SetOpKind::EXCEPT_ALL:
          return "HashSetOp [EXCEPT ALL]";
        default:
          return "HashSetOp";
      }
    }

    case PhysicalPlanKind::CTE_ANCHOR: {
      const auto& anc = static_cast<const PhysicalCteAnchorNode&>(node);
      return anc.is_recursive
                 ? fmt::format("CTEAnchor ({} [RECURSIVE])", anc.cte_name)
                 : fmt::format("CTEAnchor ({})", anc.cte_name);
    }

    case PhysicalPlanKind::CTE_SCAN: {
      const auto& cs = static_cast<const PhysicalCteScanNode&>(node);
      return (cs.alias.empty() || cs.alias == cs.cte_name)
                 ? fmt::format("CTEScan on {}", cs.cte_name)
                 : fmt::format("CTEScan on {} {}", cs.cte_name, cs.alias);
    }

    case PhysicalPlanKind::RECURSIVE_UNION: {
      const auto& ru = static_cast<const PhysicalRecursiveUnionNode&>(node);
      return fmt::format("RecursiveUnion ({} [{}])", ru.cte_name,
                         ru.union_all ? "UNION ALL" : "UNION");
    }

    case PhysicalPlanKind::WORK_TABLE_SCAN: {
      const auto& wt = static_cast<const PhysicalWorkTableScanNode&>(node);
      return (wt.alias.empty() || wt.alias == wt.cte_name)
                 ? fmt::format("WorkTableScan on {}", wt.cte_name)
                 : fmt::format("WorkTableScan on {} {}", wt.cte_name, wt.alias);
    }

    case PhysicalPlanKind::GAPFILL: {
      const auto& gf = static_cast<const PhysicalGapfillNode&>(node);
      const std::vector<ColumnSchema>* child_schema =
          (!gf.children.empty() && gf.children[0] != nullptr)
              ? &gf.children[0]->schema
              : nullptr;

      std::string bucket_name =
          (child_schema != nullptr && gf.bucket_col_idx < child_schema->size())
              ? (*child_schema)[gf.bucket_col_idx].name
              : fmt::format("col_{}", gf.bucket_col_idx);

      std::vector<std::string> parts;
      parts.push_back(fmt::format("bucket={}", bucket_name));
      if (gf.width_expr != nullptr) {
        parts.push_back(fmt::format(
            "width={}", FormatPhysicalExpr(gf.width_expr.get(), child_schema,
                                           false, subplan_labels)));
      }
      if (!gf.group_key_col_indices.empty()) {
        std::vector<std::string> grp_names;
        grp_names.reserve(gf.group_key_col_indices.size());
        for (uint32_t slot : gf.group_key_col_indices) {
          grp_names.push_back(
              (child_schema != nullptr && slot < child_schema->size())
                  ? (*child_schema)[slot].name
                  : fmt::format("col_{}", slot));
        }
        parts.push_back(fmt::format("groups=[{}]", fmt::join(grp_names, ", ")));
      }

      std::vector<std::string> locf_names;
      std::vector<std::string> interp_names;
      for (const PhysicalGapfillFillSpec& fs : gf.fill_specs) {
        const std::string expr_str =
            FormatPhysicalExpr(fs.input_expr.get(), child_schema, false,
                               subplan_labels);
        if (fs.func_kind == PhysicalGapfillFuncKind::LOCF) {
          locf_names.push_back(expr_str);
        } else {
          interp_names.push_back(expr_str);
        }
      }
      if (!locf_names.empty()) {
        parts.push_back(fmt::format("locf=[{}]", fmt::join(locf_names, ", ")));
      }
      if (!interp_names.empty()) {
        parts.push_back(
            fmt::format("interpolate=[{}]", fmt::join(interp_names, ", ")));
      }

      return fmt::format("Gapfill ({})", fmt::join(parts, ", "));
    }

    case PhysicalPlanKind::WINDOW: {
      const auto& win = static_cast<const PhysicalWindowNode&>(node);
      const std::vector<ColumnSchema>* child_schema =
          (!win.children.empty() && win.children[0] != nullptr)
              ? &win.children[0]->schema
              : nullptr;

      std::vector<std::string> fn_strs;
      fn_strs.reserve(win.windows.size());
      for (const PhysicalWindowSpec& w : win.windows) {
        fn_strs.push_back(
            FormatPhysicalWindowSpec(w, child_schema, subplan_labels));
      }

      std::vector<std::string> clauses;
      if (!win.partition_by.empty()) {
        std::vector<std::string> p_strs;
        p_strs.reserve(win.partition_by.size());
        for (const auto& p : win.partition_by) {
          p_strs.push_back(
              FormatPhysicalExpr(p.get(), child_schema, false, subplan_labels));
        }
        clauses.push_back(
            fmt::format("PARTITION BY {}", fmt::join(p_strs, ", ")));
      }
      if (!win.order_by.empty()) {
        std::vector<std::string> o_strs;
        o_strs.reserve(win.order_by.size());
        for (const PhysicalOrderByItem& ob : win.order_by) {
          o_strs.push_back(
              fmt::format("{} {} {}",
                          FormatPhysicalExpr(ob.expr.get(), child_schema, false,
                                             subplan_labels),
                          ob.is_desc ? "DESC" : "ASC",
                          ob.nulls_first ? "NULLS FIRST" : "NULLS LAST"));
        }
        clauses.push_back(fmt::format("ORDER BY {}", fmt::join(o_strs, ", ")));
      }

      if (clauses.empty()) {
        return fmt::format("Window [{}]", fmt::join(fn_strs, ", "));
      }
      return fmt::format("Window [{}] ({})", fmt::join(fn_strs, ", "),
                         fmt::join(clauses, " "));
    }

    case PhysicalPlanKind::PARTITIONED_TOP_N: {
      const auto& ptn = static_cast<const PhysicalPartitionedTopNNode&>(node);
      const std::vector<ColumnSchema>* child_schema =
          (!ptn.children.empty() && ptn.children[0] != nullptr)
              ? &ptn.children[0]->schema
              : nullptr;

      std::string_view fn_name = "ROW_NUMBER";
      if (ptn.func_kind == PartitionedTopNFunc::RANK) {
        fn_name = "RANK";
      } else if (ptn.func_kind == PartitionedTopNFunc::DENSE_RANK) {
        fn_name = "DENSE_RANK";
      }

      std::vector<std::string> clauses;
      if (!ptn.partition_by.empty()) {
        std::vector<std::string> p_strs;
        p_strs.reserve(ptn.partition_by.size());
        for (const auto& p : ptn.partition_by) {
          p_strs.push_back(
              FormatPhysicalExpr(p.get(), child_schema, false, subplan_labels));
        }
        clauses.push_back(
            fmt::format("PARTITION BY {}", fmt::join(p_strs, ", ")));
      }
      if (!ptn.order_by.empty()) {
        std::vector<std::string> o_strs;
        o_strs.reserve(ptn.order_by.size());
        for (const PhysicalOrderByItem& ob : ptn.order_by) {
          o_strs.push_back(
              fmt::format("{} {} {}",
                          FormatPhysicalExpr(ob.expr.get(), child_schema, false,
                                             subplan_labels),
                          ob.is_desc ? "DESC" : "ASC",
                          ob.nulls_first ? "NULLS FIRST" : "NULLS LAST"));
        }
        clauses.push_back(fmt::format("ORDER BY {}", fmt::join(o_strs, ", ")));
      }

      if (ptn.input_presorted) {
        clauses.emplace_back("presorted=true");
      }

      if (clauses.empty()) {
        return fmt::format("PartitionedTopN [{}, k={}]", fn_name, ptn.limit_k);
      }
      return fmt::format("PartitionedTopN [{}, k={}, {}]", fn_name, ptn.limit_k,
                         fmt::join(clauses, " "));
    }

    case PhysicalPlanKind::INSERT: {
      const auto& ins = static_cast<const PhysicalInsertNode&>(node);
      const std::string_view tbl = ins.table
                                       ? std::string_view(ins.table->table_name)
                                       : std::string_view("<unknown>");

      std::vector<std::string> meta;
      if (ins.on_conflict.has_value()) {
        const std::string_view action_str =
            (ins.on_conflict->action == OnConflictAction::DO_UPDATE)
                ? std::string_view("DO UPDATE")
                : std::string_view("DO NOTHING");
        meta.push_back(fmt::format("on_conflict={}", action_str));
      }
      if (!ins.check_constraints.empty()) {
        meta.push_back(fmt::format("checks={}", ins.check_constraints.size()));
      }
      if (ins.has_returning) {
        meta.emplace_back("returning=true");
      }

      if (!meta.empty()) {
        return fmt::format("Insert into {} ({})", tbl, fmt::join(meta, ", "));
      }
      return fmt::format("Insert into {}", tbl);
    }

    case PhysicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const PhysicalUpdateNode&>(node);
      const std::string_view tbl = upd.table
                                       ? std::string_view(upd.table->table_name)
                                       : std::string_view("<unknown>");
      std::vector<std::string> sets;
      sets.reserve(upd.assignments.size());
      for (const auto& a : upd.assignments) {
        std::string col_name =
            (upd.table != nullptr && a.col_idx < upd.table->columns.size())
                ? upd.table->columns[a.col_idx].name
                : fmt::format("${}", a.col_idx);
        sets.push_back(
            fmt::format("{} = {}", col_name,
                        FormatPhysicalExpr(a.value.get(), child_schema, false,
                                           subplan_labels)));
      }
      std::vector<std::string> extras;
      if (!upd.check_constraints.empty()) {
        extras.push_back(
            fmt::format("checks={}", upd.check_constraints.size()));
      }
      if (upd.has_returning) {
        extras.emplace_back("returning=true");
      }
      if (!extras.empty()) {
        return fmt::format("Update {} (set=[{}], {})", tbl,
                           fmt::join(sets, ", "), fmt::join(extras, ", "));
      }
      return fmt::format("Update {} (set=[{}])", tbl, fmt::join(sets, ", "));
    }

    case PhysicalPlanKind::DELETE: {
      const auto& del = static_cast<const PhysicalDeleteNode&>(node);
      const std::string_view tbl = del.table
                                       ? std::string_view(del.table->table_name)
                                       : std::string_view("<unknown>");
      if (del.has_returning) {
        return fmt::format("Delete from {} (returning=true)", tbl);
      }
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

// Formats a memory or spill byte count concisely for `EXPLAIN ANALYZE`
// (exact integer when cleanly divisible by GiB/MiB/KiB, otherwise 1 decimal).
std::string FormatTelemetryBytes(uint64_t bytes) {
  constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kMiB = 1024ULL * 1024ULL;
  constexpr uint64_t kKiB = 1024ULL;

  if (bytes >= kGiB) {
    if ((bytes % kGiB) == 0) {
      return fmt::format("{}GB", bytes / kGiB);
    }
    return fmt::format("{:.1f}GB",
                       static_cast<double>(bytes) / static_cast<double>(kGiB));
  }
  if (bytes >= kMiB) {
    if ((bytes % kMiB) == 0) {
      return fmt::format("{}MB", bytes / kMiB);
    }
    return fmt::format("{:.1f}MB",
                       static_cast<double>(bytes) / static_cast<double>(kMiB));
  }
  if (bytes >= kKiB) {
    if ((bytes % kKiB) == 0) {
      return fmt::format("{}kB", bytes / kKiB);
    }
    return fmt::format("{:.1f}kB",
                       static_cast<double>(bytes) / static_cast<double>(kKiB));
  }
  return fmt::format("{}B", bytes);
}

void AppendPlanLines(
    const PhysicalPlanNode& node, size_t depth, bool is_subplan,
    const std::vector<OperatorTelemetry>* actual_stats, bool show_buffers,
    size_t* next_subplan_id, fmt::memory_buffer* buf,
    const std::vector<ColumnSchema>* override_input_schema = nullptr) {
  // Collect all visible precompiled expression subqueries attached to `node`
  // (excluding hidden EPQ shadow predicates so `EXPLAIN UPDATE/DELETE/FOR
  // UPDATE` never duplicates subplan blocks already attached to child Filters).
  SubplanLabelMap subplan_labels;
  std::vector<std::pair<std::string, const PhysicalPlanNode*>> attached_plans;

  ForEachPhysicalNodeExpr(
      node,
      [&](const PhysicalExpr& expr) {
        VisitPhysicalExpr(expr, [&](const PhysicalExpr& e) {
          if (e.kind == PhysicalExprKind::SUBQUERY) {
            const auto& sub = static_cast<const PhysicalSubqueryExpr&>(e);
            if (sub.compiled_plan != nullptr) {
              const size_t id = (*next_subplan_id)++;
              std::string label = fmt::format(
                  "{} {}", sub.is_correlated ? "SubPlan" : "InitPlan", id);
              subplan_labels.emplace(&sub, label);
              attached_plans.emplace_back(std::move(label),
                                          sub.compiled_plan.get());
            }
          }
        });
      },
      /*include_epq_predicates=*/false);

  auto out = std::back_inserter(*buf);
  if (depth > 0) {
    fmt::format_to(out, "\n{}-> ", std::string(depth * 2, ' '));
  }

  const uint64_t est_rows = static_cast<uint64_t>(
      std::llround(node.estimated_rows < 0.0 ? 0.0 : node.estimated_rows));
  fmt::format_to(out, "{} (cost={:.2f} rows={})",
                 FormatNodeLine(node, &subplan_labels, override_input_schema),
                 node.estimated_cost, est_rows);

  if (const OperatorTelemetry* tel = FindTelemetry(&node, actual_stats)) {
    const bool never_executed = is_subplan && tel->loops == 0;
    if (never_executed) {
      fmt::format_to(out, " (never executed)");
    } else if (is_subplan) {
      fmt::format_to(out, " (actual rows={} time={:.2f}ms loops={})",
                     tel->actual_rows, tel->elapsed_ms, tel->loops);
    } else {
      fmt::format_to(out, " (actual rows={} time={:.2f}ms)", tel->actual_rows,
                     tel->elapsed_ms);
    }

    // Append memory & spill telemetry strictly for executed operators that
    // recorded non-zero memory or spill activity, leaving existing
    // `(actual rows=... time=...ms)` assertions intact.
    if (!never_executed &&
        (tel->peak_memory_bytes > 0 || tel->spilled_bytes > 0)) {
      if (tel->spilled_bytes > 0) {
        if (tel->spilled_uncompressed_bytes > tel->spilled_bytes) {
          const double ratio =
              static_cast<double>(tel->spilled_uncompressed_bytes) /
              static_cast<double>(tel->spilled_bytes);
          // Preserve exact `(memory=... spill=... runs=... raw=...)` token for
          // backward compatibility and emit ` (ratio=X.Xx)` immediately after.
          fmt::format_to(
              out, " (memory={} spill={} runs={} raw={}) (ratio={:.2f}x)",
              FormatTelemetryBytes(tel->peak_memory_bytes),
              FormatTelemetryBytes(tel->spilled_bytes), tel->spill_runs,
              FormatTelemetryBytes(tel->spilled_uncompressed_bytes), ratio);
        } else {
          fmt::format_to(out, " (memory={} spill={} runs={})",
                         FormatTelemetryBytes(tel->peak_memory_bytes),
                         FormatTelemetryBytes(tel->spilled_bytes),
                         tel->spill_runs);
        }
      } else {
        fmt::format_to(out, " (memory={})",
                       FormatTelemetryBytes(tel->peak_memory_bytes));
      }
    }

    // Append parallel worker count and Runtime Filter pruning count strictly
    // when active so existing sequential EXPLAIN ANALYZE output stays unchanged.
    if (!never_executed && tel->workers_used > 1) {
      fmt::format_to(out, " (workers={})", tel->workers_used);
    }
    if (!never_executed && tel->rf_filtered_rows > 0) {
      fmt::format_to(out, " (rf_filtered={})", tel->rf_filtered_rows);
    }
    if (!never_executed && node.kind == PhysicalPlanKind::PARTITION_APPEND &&
        tel->partitions_total > 0) {
      fmt::format_to(
          out, " (partitions: total={} pruned_static={} pruned_dynamic={})",
          tel->partitions_total, tel->partitions_pruned_static,
          tel->partitions_pruned_dynamic);
    }
    if (!never_executed && tel->aqe_flags != 0) {
      std::vector<std::string_view> actions;
      if ((tel->aqe_flags &
           static_cast<uint8_t>(AqeActionFlags::EMPTY_BUILD_SKIP)) != 0) {
        actions.emplace_back("empty-build-skip");
      }
      if ((tel->aqe_flags &
           static_cast<uint8_t>(AqeActionFlags::INLJ_TO_HASHJOIN)) != 0) {
        actions.emplace_back("inlj-to-hashjoin");
      }
      if ((tel->aqe_flags &
           static_cast<uint8_t>(AqeActionFlags::DOP_ADJUSTED)) != 0) {
        actions.emplace_back("dop-adjusted");
      }
      if (!actions.empty()) {
        fmt::format_to(out, " (aqe=[{}])", fmt::join(actions, ", "));
      }
    }

    // Fine-grained execution profiling annotations appended strictly
    // after `(aqe=[...])` for executed operators so all existing EXPLAIN
    // ANALYZE substring assertions remain intact.
    if (!never_executed) {
      if (show_buffers || tel->io_wait_ms > 0.0 || tel->lock_wait_ms > 0.0) {
        const double cpu_ms = std::max(
            0.0, tel->elapsed_ms - tel->io_wait_ms - tel->lock_wait_ms);
        fmt::format_to(out, " (cpu={:.2f}ms io={:.2f}ms lock={:.2f}ms)", cpu_ms,
                       tel->io_wait_ms, tel->lock_wait_ms);
      }

      const bool is_storage_op =
          (node.kind == PhysicalPlanKind::SEQ_SCAN ||
           node.kind == PhysicalPlanKind::INDEX_SCAN ||
           node.kind == PhysicalPlanKind::MULTI_INDEX_SCAN ||
           node.kind == PhysicalPlanKind::VECTOR_INDEX_SCAN ||
           node.kind == PhysicalPlanKind::BM25_INDEX_SCAN ||
           node.kind == PhysicalPlanKind::TRIGRAM_INDEX_SCAN ||
           node.kind == PhysicalPlanKind::GIN_INDEX_SCAN ||
           node.kind == PhysicalPlanKind::SPATIAL_INDEX_SCAN);
      const bool has_storage_stats =
          (tel->multiget_calls > 0 || tel->block_cache_hits > 0 ||
           tel->block_cache_misses > 0 || tel->storage_bytes_read > 0 ||
           tel->toast_fetches > 0);
      if ((show_buffers && is_storage_op) || has_storage_stats) {
        fmt::format_to(out, " (storage: cache_hit={} cache_miss={} read={}",
                       tel->block_cache_hits, tel->block_cache_misses,
                       FormatTelemetryBytes(tel->storage_bytes_read));
        if (tel->multiget_calls > 0) {
          fmt::format_to(out, " multiget={}/{}", tel->multiget_calls,
                         tel->multiget_keys);
        }
        if (tel->toast_fetches > 0) {
          fmt::format_to(out, " toast_fetches={} toast_bytes={}",
                         tel->toast_fetches,
                         FormatTelemetryBytes(tel->toast_bytes_read));
        }
        fmt::format_to(out, ")");
      }

      const bool is_columnar_scan =
          (node.kind == PhysicalPlanKind::SEQ_SCAN &&
           static_cast<const PhysicalSeqScanNode&>(node).scan_format ==
               StorageFormat::COLUMNAR_PAX);
      const bool has_columnar_stats =
          (tel->segments_pruned > 0 || tel->row_groups_total > 0 ||
           tel->row_groups_pruned_zonemap > 0 || tel->row_groups_pruned_rf > 0 ||
           tel->mini_blocks_skipped_late_mat > 0 ||
           tel->delta_rows_merged > 0 || tel->patch_rows_merged > 0 ||
           tel->stage_rows_scanned > 0 || tel->cold_tombstones_applied > 0 ||
           tel->pax_bytes_read > 0 || tel->fell_back_to_row_store);
      if (is_columnar_scan || has_columnar_stats) {
        fmt::format_to(
            out,
            " (columnar: row_groups={}/{}/{} mini_blocks_skipped={} "
            "pax_bytes={} delta_rows={} segments_pruned={}",
            tel->row_groups_total, tel->row_groups_pruned_zonemap,
            tel->row_groups_pruned_rf, tel->mini_blocks_skipped_late_mat,
            tel->pax_bytes_read, tel->delta_rows_merged, tel->segments_pruned);
        if (tel->patch_rows_merged > 0 || tel->cold_tombstones_applied > 0) {
          fmt::format_to(out, " patch_rows={} cold_tombstones={}",
                         tel->patch_rows_merged, tel->cold_tombstones_applied);
        }
        if (tel->stage_rows_scanned > 0) {
          fmt::format_to(out, " stage_rows={}", tel->stage_rows_scanned);
        }
        if (tel->fell_back_to_row_store) {
          fmt::format_to(out, " fallback=row_store)");
        } else {
          fmt::format_to(out, ")");
        }
      }

      const bool is_vector_scan =
          (node.kind == PhysicalPlanKind::VECTOR_INDEX_SCAN);
      const bool has_vector_stats =
          (tel->vector_hnsw_visited > 0 || tel->vector_delta_scanned > 0 ||
           tel->vector_mvcc_filtered > 0 || tel->vector_filter_rejected > 0 ||
           tel->vector_fallback_exact);
      if (is_vector_scan || has_vector_stats) {
        if (tel->vector_fallback_exact) {
          fmt::format_to(
              out,
              " (vector: hnsw_visited={} delta_scanned={} mvcc_filtered={} "
              "filter_rejected={} fallback=exact)",
              tel->vector_hnsw_visited, tel->vector_delta_scanned,
              tel->vector_mvcc_filtered, tel->vector_filter_rejected);
        } else {
          fmt::format_to(
              out,
              " (vector: hnsw_visited={} delta_scanned={} mvcc_filtered={} "
              "filter_rejected={})",
              tel->vector_hnsw_visited, tel->vector_delta_scanned,
              tel->vector_mvcc_filtered, tel->vector_filter_rejected);
        }
      }

      const bool is_bm25_scan =
          (node.kind == PhysicalPlanKind::BM25_INDEX_SCAN ||
           node.kind == PhysicalPlanKind::TRIGRAM_INDEX_SCAN);
      const std::string_view inv_label =
          (node.kind == PhysicalPlanKind::TRIGRAM_INDEX_SCAN) ? "trigram"
                                                              : "bm25";
      const bool has_bm25_stats =
          (tel->bm25_blocks_visited > 0 || tel->bm25_blocks_skipped > 0 ||
           tel->bm25_docs_scored > 0 || tel->bm25_delta_scanned > 0 ||
           tel->bm25_mvcc_filtered > 0 || tel->bm25_filter_rejected > 0 ||
           tel->bm25_fallback_exact);
      if (is_bm25_scan || has_bm25_stats) {
        if (tel->bm25_fallback_exact) {
          fmt::format_to(
              out,
              " ({}: blocks_visited={} blocks_skipped={} docs_scored={} "
              "delta_scanned={} mvcc_filtered={} filter_rejected={} "
              "fallback=exact)",
              inv_label, tel->bm25_blocks_visited, tel->bm25_blocks_skipped,
              tel->bm25_docs_scored, tel->bm25_delta_scanned,
              tel->bm25_mvcc_filtered, tel->bm25_filter_rejected);
        } else {
          fmt::format_to(
              out,
              " ({}: blocks_visited={} blocks_skipped={} docs_scored={} "
              "delta_scanned={} mvcc_filtered={} filter_rejected={})",
              inv_label, tel->bm25_blocks_visited, tel->bm25_blocks_skipped,
              tel->bm25_docs_scored, tel->bm25_delta_scanned,
              tel->bm25_mvcc_filtered, tel->bm25_filter_rejected);
        }
      }

      const bool is_gin_scan =
          (node.kind == PhysicalPlanKind::GIN_INDEX_SCAN);
      const bool has_gin_stats =
          (tel->gin_seeks > 0 || tel->gin_postings > 0 ||
           tel->gin_candidates > 0 || tel->gin_recheck_filtered > 0 ||
           tel->gin_fallback_exact);
      if (is_gin_scan || has_gin_stats) {
        if (tel->gin_fallback_exact) {
          fmt::format_to(
              out,
              " (gin: seeks={} postings={} candidates={} recheck_filtered={} "
              "fallback=exact)",
              tel->gin_seeks, tel->gin_postings, tel->gin_candidates,
              tel->gin_recheck_filtered);
        } else {
          fmt::format_to(
              out,
              " (gin: seeks={} postings={} candidates={} recheck_filtered={})",
              tel->gin_seeks, tel->gin_postings, tel->gin_candidates,
              tel->gin_recheck_filtered);
        }
      }

      const bool is_spatial_scan =
          (node.kind == PhysicalPlanKind::SPATIAL_INDEX_SCAN);
      const bool is_spatial_join =
          (node.kind == PhysicalPlanKind::SPATIAL_JOIN);
      const bool has_spatial_stats =
          (tel->spatial_rtree_nodes_visited > 0 ||
           tel->spatial_bbox_candidates > 0 ||
           tel->spatial_delta_scanned > 0 ||
           tel->spatial_mvcc_filtered > 0 ||
           tel->spatial_refine_rejected > 0 ||
           tel->spatial_prepared_hits > 0 ||
           tel->spatial_fallback_exact);
      if (is_spatial_join) {
        fmt::format_to(
            out,
            " (spatial: rtree_nodes={} bbox_candidates={} refine_rejected={} "
            "prepared_hits={})",
            tel->spatial_rtree_nodes_visited, tel->spatial_bbox_candidates,
            tel->spatial_refine_rejected, tel->spatial_prepared_hits);
      } else if (is_spatial_scan || has_spatial_stats) {
        if (tel->spatial_fallback_exact) {
          fmt::format_to(
              out,
              " (spatial: rtree_nodes={} bbox_candidates={} delta_scanned={} "
              "mvcc_filtered={} refine_rejected={} fallback=exact)",
              tel->spatial_rtree_nodes_visited, tel->spatial_bbox_candidates,
              tel->spatial_delta_scanned, tel->spatial_mvcc_filtered,
              tel->spatial_refine_rejected);
        } else {
          fmt::format_to(
              out,
              " (spatial: rtree_nodes={} bbox_candidates={} delta_scanned={} "
              "mvcc_filtered={} refine_rejected={})",
              tel->spatial_rtree_nodes_visited, tel->spatial_bbox_candidates,
              tel->spatial_delta_scanned, tel->spatial_mvcc_filtered,
              tel->spatial_refine_rejected);
        }
      }

      if (!tel->custom_note.empty()) {
        fmt::format_to(out, " ({})", tel->custom_note);
      }
    }
  }

  // Emit each attached `InitPlan N` / `SubPlan N` tree directly beneath its
  // owning operator before continuing to relational children.
  for (const auto& [label, sub_root] : attached_plans) {
    fmt::format_to(out, "\n{}{}", std::string((depth + 1) * 2, ' '), label);
    AppendPlanLines(*sub_root, depth + 2, /*is_subplan=*/true, actual_stats,
                    show_buffers, next_subplan_id, buf);
  }

  for (size_t ci = 0; ci < node.children.size(); ++ci) {
    const auto& child = node.children[ci];
    if (child == nullptr) {
      continue;
    }

    // For `IndexNestedLoopJoin`, `children[1]` is the probed inner `IndexScan`
    // executed once per outer row (`loops=N` / `(never executed)`), and its
    // `IndexScanSpec` lookup expressions reference `children[0]->schema`.
    // For `RecursiveUnion`, `children[1]` is the recursive term executed `K >= 0`
    // times (`loops=K` or `(never executed)` when anchor returns 0 rows).
    const bool is_inlj_inner =
        (node.kind == PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN && ci == 1);
    const bool is_rec_term =
        (node.kind == PhysicalPlanKind::RECURSIVE_UNION && ci == 1);
    const bool is_dep_inner =
        (node.kind == PhysicalPlanKind::DEPENDENT_JOIN && ci == 1);
    const bool is_part_child =
        (node.kind == PhysicalPlanKind::PARTITION_APPEND);
    const std::vector<ColumnSchema>* child_override_schema =
        (is_inlj_inner && node.children[0] != nullptr)
            ? &node.children[0]->schema
            : nullptr;

    AppendPlanLines(*child, depth + 1,
                    is_subplan || is_inlj_inner || is_rec_term ||
                        is_dep_inner || is_part_child,
                    actual_stats, show_buffers, next_subplan_id, buf,
                    child_override_schema);
  }
}

}  // namespace

std::string FormatExplainTree(
    const PhysicalPlanNode& plan,
    const std::vector<OperatorTelemetry>* actual_stats, double total_elapsed_ms,
    bool show_buffers) {
  fmt::memory_buffer buf;
  size_t next_subplan_id = 1;
  AppendPlanLines(plan, /*depth=*/0, /*is_subplan=*/false, actual_stats,
                  show_buffers, &next_subplan_id, &buf);

  if (actual_stats != nullptr && total_elapsed_ms >= 0.0) {
    fmt::format_to(std::back_inserter(buf), "\nExecution Time: {:.2f} ms",
                   total_elapsed_ms);
  }

  return fmt::to_string(buf);
}

}  // namespace rocksql
