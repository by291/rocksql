// =============================================================================
// planner/explain.cpp — Physical Plan EXPLAIN & EXPLAIN ANALYZE Tree Formatter
// =============================================================================

#include "planner/explain.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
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

const char* ScalarFuncName(ScalarFuncKind fn) noexcept {
  switch (fn) {
    case ScalarFuncKind::ABS:
      return "ABS";
    case ScalarFuncKind::LOWER:
      return "LOWER";
    case ScalarFuncKind::UPPER:
      return "UPPER";
    case ScalarFuncKind::LENGTH:
      return "LENGTH";
    case ScalarFuncKind::PG_GET_USERBYID:
      return "pg_get_userbyid";
    case ScalarFuncKind::PG_TABLE_IS_VISIBLE:
      return "pg_table_is_visible";
    case ScalarFuncKind::FORMAT_TYPE:
      return "format_type";
    case ScalarFuncKind::PG_GET_EXPR:
      return "pg_get_expr";
    case ScalarFuncKind::PG_GET_INDEXDEF:
      return "pg_get_indexdef";
    case ScalarFuncKind::PG_GET_CONSTRAINTDEF:
      return "pg_get_constraintdef";
    case ScalarFuncKind::PG_PARTITION_ANCESTORS:
      return "pg_partition_ancestors";
    case ScalarFuncKind::PG_GET_STATISTICSOBJDEF_COLUMNS:
      return "pg_get_statisticsobjdef_columns";
    case ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE:
      return "pg_relation_is_publishable";
    case ScalarFuncKind::ARRAY_UPPER:
      return "array_upper";
    case ScalarFuncKind::ARRAY_SUBSCRIPT:
      return "array_subscript";
    case ScalarFuncKind::ARRAY_OP_ANY:
      return "array_op_any";
    case ScalarFuncKind::ARRAY_OP_ALL:
      return "array_op_all";
    case ScalarFuncKind::CURRENT_SCHEMA:
      return "current_schema";
    case ScalarFuncKind::CURRENT_DATABASE:
      return "current_database";
    case ScalarFuncKind::VERSION:
      return "version";
    case ScalarFuncKind::ARRAY_TO_STRING:
      return "array_to_string";
    case ScalarFuncKind::kCount:
      break;
  }
  return "UNKNOWN";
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
      const std::string tbl = b.table ? b.table->table_name : "<unknown>";
      return b.alias.empty() ? tbl : (tbl + " " + b.alias);
    }
    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& v = static_cast<const BoundVirtualTableRef&>(*ref);
      const std::string tbl = "pg_catalog." + v.table_name;
      return v.alias.empty() ? tbl : (tbl + " " + v.alias);
    }
    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(*ref);
      return "(" + (s.subquery ? std::string("SELECT ...") : std::string("?")) +
             ") " + s.alias;
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      return FormatBoundTableRefSummary(j.left.get()) + " " +
             JoinTypeLabel(j.join_type) + " JOIN " +
             FormatBoundTableRefSummary(j.right.get());
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      return tf.func_name + "(...)" +
             (tf.alias.empty() ? "" : (" " + tf.alias));
    }
  }
  return "<unknown>";
}

std::string FormatBoundSelectSummary(const BoundSelect* sel) {
  if (sel == nullptr) {
    return "<null>";
  }
  std::string out = "SELECT ";
  if (sel->is_distinct) {
    out += "DISTINCT ";
  }
  for (size_t i = 0; i < sel->select_list.size(); ++i) {
    if (i > 0) out += ", ";
    out += FormatBoundExpr(sel->select_list[i].expr.get(), nullptr);
  }
  if (sel->from_ref != nullptr) {
    out += " FROM " + FormatBoundTableRefSummary(sel->from_ref.get());
  } else if (sel->table != nullptr) {
    out += " FROM " + sel->table->table_name;
  }
  if (sel->where_expr != nullptr) {
    out += " WHERE " + FormatBoundExpr(sel->where_expr.get(), nullptr);
  }
  if (!sel->group_by.empty()) {
    out += " GROUP BY ...";
  }
  if (sel->having_expr != nullptr) {
    out += " HAVING " + FormatBoundExpr(sel->having_expr.get(), nullptr);
  }
  if (sel->limit.has_value()) {
    out += " LIMIT " + std::to_string(*sel->limit);
  }
  return out;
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
      return "$" +
             std::to_string(
                 static_cast<const BoundParamExpr&>(*expr).param_idx);

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      if (!ref.col_name.empty()) {
        return ref.col_name;
      }
      if (input_schema != nullptr && ref.col_idx < input_schema->size()) {
        return (*input_schema)[ref.col_idx].name;
      }
      return "$" + std::to_string(ref.col_idx);
    }

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
      if (!oref.col_name.empty()) {
        return "outer#" + oref.col_name;
      }
      return "outer#$" + std::to_string(oref.outer_depth) + "." +
             std::to_string(oref.outer_col_idx);
    }

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(*expr);
      const char* prefix = (u.op == UnaryOp::MINUS) ? "-" : "+";
      return std::string(prefix) +
             FormatBoundExpr(u.arg.get(), input_schema, /*parenthesize=*/true);
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      std::string out =
          FormatBoundExpr(b.left.get(), input_schema, /*parenthesize=*/true) +
          " " + BinaryOpSymbol(b.op) + " " +
          FormatBoundExpr(b.right.get(), input_schema, /*parenthesize=*/true);
      if (parenthesize_compound) {
        return "(" + out + ")";
      }
      return out;
    }

    case BoundExprKind::BOOL: {
      const auto& b = static_cast<const BoundBoolExpr&>(*expr);
      if (b.op == BoolOp::NOT) {
        std::string arg_str = b.args.empty()
                                  ? "<null>"
                                  : FormatBoundExpr(b.args[0].get(),
                                                    input_schema, true);
        std::string out = "NOT " + arg_str;
        return parenthesize_compound ? "(" + out + ")" : out;
      }

      const char* sep = (b.op == BoolOp::AND) ? " AND " : " OR ";
      std::string out;
      for (size_t i = 0; i < b.args.size(); ++i) {
        if (i > 0) {
          out += sep;
        }
        out += FormatBoundExpr(b.args[i].get(), input_schema, true);
      }
      if (parenthesize_compound && b.args.size() > 1) {
        return "(" + out + ")";
      }
      return out;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& nt = static_cast<const BoundNullTestExpr&>(*expr);
      const char* suffix =
          (nt.op == NullTestOp::IS_NULL) ? " IS NULL" : " IS NOT NULL";
      return FormatBoundExpr(nt.arg.get(), input_schema, true) + suffix;
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(*expr);
      return "CAST(" + FormatBoundExpr(c.arg.get(), input_schema, false) +
             " AS " + c.return_type.Name() + ")";
    }

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      std::string out = "CASE";
      for (const auto& w : cs.whens) {
        out += " WHEN " + FormatBoundExpr(w.cond.get(), input_schema, false) +
               " THEN " + FormatBoundExpr(w.result.get(), input_schema, false);
      }
      if (cs.else_expr != nullptr) {
        out += " ELSE " +
               FormatBoundExpr(cs.else_expr.get(), input_schema, false);
      }
      out += " END";
      return parenthesize_compound ? ("(" + out + ")") : out;
    }

    case BoundExprKind::COALESCE: {
      const auto& co = static_cast<const BoundCoalesceExpr&>(*expr);
      std::string out = "COALESCE(";
      for (size_t i = 0; i < co.args.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        out += FormatBoundExpr(co.args[i].get(), input_schema, false);
      }
      out.push_back(')');
      return out;
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(*expr);
      std::string out = std::string(ScalarFuncName(sf.func)) + "(";
      for (size_t i = 0; i < sf.args.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        out += FormatBoundExpr(sf.args[i].get(), input_schema, false);
      }
      out.push_back(')');
      return out;
    }

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      if (agg.func == AggFuncKind::COUNT_STAR) {
        return "COUNT(*)";
      }
      if (agg.func == AggFuncKind::STRING_AGG && agg.delim != nullptr) {
        return std::string(AggFuncName(agg.func)) + "(" +
               FormatBoundExpr(agg.arg.get(), input_schema, false) + ", " +
               FormatBoundExpr(agg.delim.get(), input_schema, false) + ")";
      }
      return std::string(AggFuncName(agg.func)) + "(" +
             FormatBoundExpr(agg.arg.get(), input_schema, false) + ")";
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      const std::string sub_str = FormatBoundSelectSummary(sub.subquery.get());
      switch (sub.sub_kind) {
        case SubqueryKind::EXISTS:
          return "EXISTS(" + sub_str + ")";
        case SubqueryKind::IN_SUBQUERY:
          return FormatBoundExpr(sub.test_expr.get(), input_schema, true) +
                 " IN(" + sub_str + ")";
        case SubqueryKind::SCALAR:
          return "SCALAR(" + sub_str + ")";
        case SubqueryKind::ARRAY:
          return "ARRAY(" + sub_str + ")";
      }
      return "<unknown-subquery>";
    }
  }

  return "<unknown>";
}

std::string FormatColumnList(const TableCatalogEntry* table,
                             const std::vector<uint32_t>& col_indices,
                             const std::vector<ColumnSchema>& schema) {
  std::string out = "[";
  for (size_t i = 0; i < col_indices.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    const uint32_t col_idx = col_indices[i];
    if (table != nullptr && col_idx < table->columns.size()) {
      out += table->columns[col_idx].name;
    } else if (i < schema.size()) {
      out += schema[i].name;
    } else {
      out += "$" + std::to_string(col_idx);
    }
  }
  out.push_back(']');
  return out;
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
      return "$" + std::to_string(idx);
    }
    return "key" + std::to_string(key_pos);
  };

  std::vector<std::string> parts;
  for (size_t i = 0; i < spec.eq_prefix_values.size(); ++i) {
    parts.push_back(col_name_for(i) + " = " +
                    FormatValue(spec.eq_prefix_values[i]));
  }

  const size_t range_pos = spec.eq_prefix_values.size();
  if (spec.range_low.has_value()) {
    const char* op = spec.range_low->inclusive ? " >= " : " > ";
    parts.push_back(col_name_for(range_pos) + op +
                    FormatValue(spec.range_low->value));
  }
  if (spec.range_high.has_value()) {
    const char* op = spec.range_high->inclusive ? " <= " : " < ";
    parts.push_back(col_name_for(range_pos) + op +
                    FormatValue(spec.range_high->value));
  }

  std::string out = "[";
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += parts[i];
  }
  out.push_back(']');
  return out;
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
      const std::string tbl =
          scan.table ? scan.table->table_name : "<unknown>";
      return "SeqScan on " + tbl + " (cols=" +
             FormatColumnList(scan.table.get(), scan.projected_col_indices,
                              scan.schema) +
             ")";
    }

    case PhysicalPlanKind::VIRTUAL_SCAN: {
      const auto& scan = static_cast<const PhysicalVirtualScanNode&>(node);
      const VirtualTableInfo& info = GetVirtualTableInfo(scan.virtual_kind);
      std::string cols = "[";
      for (size_t i = 0; i < scan.projected_col_indices.size(); ++i) {
        if (i > 0) {
          cols += ", ";
        }
        const uint32_t col_idx = scan.projected_col_indices[i];
        if (col_idx < info.columns.size()) {
          cols += std::string(info.columns[col_idx].name);
        } else if (i < scan.schema.size()) {
          cols += scan.schema[i].name;
        } else {
          cols += "?";
        }
      }
      cols.push_back(']');
      return "VirtualScan on pg_catalog." + scan.table_name +
             " (cols=" + cols + ")";
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      const std::string tbl =
          scan.table ? scan.table->table_name : "<unknown>";
      const std::string idx_name =
          scan.spec.index.has_value() ? scan.spec.index->index_name : "PRIMARY";
      const std::string mode = scan.spec.is_point_lookup ? "point" : "range";
      const std::string covering =
          scan.spec.is_covering ? "true" : "false";

      return "IndexScan on " + tbl + " using " + idx_name + " (" + mode +
             ", covering=" + covering + ", cond=" +
             FormatIndexConditions(scan.table.get(), scan.spec) + ", cols=" +
             FormatColumnList(scan.table.get(), scan.projected_col_indices,
                              scan.schema) +
             ")";
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      return "Filter (cond=" +
             FormatBoundExpr(filter.predicate.get(), child_schema) + ")";
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      std::string out = "Projection (";
      for (size_t i = 0; i < proj.expressions.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        std::string expr_str =
            FormatBoundExpr(proj.expressions[i].get(), child_schema);
        if (i < proj.schema.size() && !proj.schema[i].name.empty() &&
            proj.schema[i].name != expr_str) {
          out += expr_str + " AS " + proj.schema[i].name;
        } else {
          out += expr_str;
        }
      }
      out.push_back(')');
      return out;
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
      std::string out =
          std::string("HashJoin [") + JoinTypeLabel(hj.join_type) + "] (keys=[";
      for (size_t i = 0;
           i < hj.build_keys.size() && i < hj.probe_keys.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        out += FormatBoundExpr(hj.build_keys[i].get(), build_schema) + " = " +
               FormatBoundExpr(hj.probe_keys[i].get(), probe_schema);
      }
      out += "]";
      if (hj.residual_condition != nullptr) {
        if (hj.join_type == JoinType::SEMI || hj.join_type == JoinType::ANTI) {
          const std::vector<ColumnSchema> cond_schema =
              CombineSchemasForExplain(probe_schema, build_schema);
          out += ", cond=" +
                 FormatBoundExpr(hj.residual_condition.get(), &cond_schema);
        } else {
          out += ", cond=" +
                 FormatBoundExpr(hj.residual_condition.get(), &hj.schema);
        }
      }
      out += hj.output_build_first ? ", build_first=true)"
                                   : ", build_first=false)";
      return out;
    }

    case PhysicalPlanKind::NESTED_LOOP_JOIN: {
      const auto& nlj = static_cast<const PhysicalNestedLoopJoinNode&>(node);
      std::string out = std::string("NestedLoopJoin [") +
                        JoinTypeLabel(nlj.join_type) + "]";
      if (nlj.condition != nullptr) {
        if (nlj.join_type == JoinType::SEMI ||
            nlj.join_type == JoinType::ANTI) {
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
          out += " (cond=" + FormatBoundExpr(nlj.condition.get(), &cond_schema) +
                 ")";
        } else {
          out += " (cond=" + FormatBoundExpr(nlj.condition.get(), &nlj.schema) +
                 ")";
        }
      }
      return out;
    }

    case PhysicalPlanKind::HASH_AGG: {
      const auto& agg = static_cast<const PhysicalHashAggNode&>(node);
      std::string out = "HashAgg (group_by=[";
      for (size_t i = 0; i < agg.group_by.size(); ++i) {
        if (i > 0) out += ", ";
        out += FormatBoundExpr(agg.group_by[i].get(), child_schema);
      }
      out += "], aggs=[";
      for (size_t i = 0; i < agg.aggregates.size(); ++i) {
        if (i > 0) out += ", ";
        out += FormatBoundExpr(agg.aggregates[i].get(), child_schema);
      }
      out += "])";
      return out;
    }

    case PhysicalPlanKind::SORT: {
      const auto& sort = static_cast<const PhysicalSortNode&>(node);
      std::string out = "Sort (keys=[";
      for (size_t i = 0; i < sort.order_by.size(); ++i) {
        if (i > 0) out += ", ";
        const auto& ob = sort.order_by[i];
        out += FormatBoundExpr(ob.expr.get(), child_schema);
        out += ob.is_desc ? " DESC" : " ASC";
        out += ob.nulls_first ? " NULLS FIRST" : " NULLS LAST";
      }
      out += "])";
      return out;
    }

    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      std::string out = "Limit (";
      bool need_comma = false;
      if (lim.limit.has_value()) {
        out += "limit=" + std::to_string(*lim.limit);
        need_comma = true;
      }
      if (lim.offset.has_value()) {
        if (need_comma) out += ", ";
        out += "offset=" + std::to_string(*lim.offset);
      }
      out.push_back(')');
      return out;
    }

    case PhysicalPlanKind::DISTINCT:
      return "Distinct";

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      return "Values (rows=" + std::to_string(vals.rows.size()) + ")";
    }

    case PhysicalPlanKind::TABLE_FUNC: {
      const auto& tf = static_cast<const PhysicalTableFuncNode&>(node);
      return "FunctionScan on " + tf.func_name;
    }

    case PhysicalPlanKind::UNION:
      return "Append";

    case PhysicalPlanKind::INSERT: {
      const auto& ins = static_cast<const PhysicalInsertNode&>(node);
      const std::string tbl =
          ins.table ? ins.table->table_name : "<unknown>";
      return "Insert into " + tbl;
    }

    case PhysicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const PhysicalUpdateNode&>(node);
      const std::string tbl =
          upd.table ? upd.table->table_name : "<unknown>";
      std::string sets = "[";
      for (size_t i = 0; i < upd.assignments.size(); ++i) {
        if (i > 0) {
          sets += ", ";
        }
        const auto& a = upd.assignments[i];
        std::string col_name = "$" + std::to_string(a.col_idx);
        if (upd.table != nullptr && a.col_idx < upd.table->columns.size()) {
          col_name = upd.table->columns[a.col_idx].name;
        }
        sets += col_name + " = " +
                FormatBoundExpr(a.value.get(), child_schema);
      }
      sets.push_back(']');
      return "Update " + tbl + " (set=" + sets + ")";
    }

    case PhysicalPlanKind::DELETE: {
      const auto& del = static_cast<const PhysicalDeleteNode&>(node);
      const std::string tbl =
          del.table ? del.table->table_name : "<unknown>";
      return "Delete from " + tbl;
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
                     std::ostringstream* out) {
  if (depth > 0) {
    *out << '\n' << std::string(depth * 2, ' ') << "-> ";
  }

  const uint64_t est_rows = static_cast<uint64_t>(
      std::llround(node.estimated_rows < 0.0 ? 0.0 : node.estimated_rows));
  *out << FormatNodeLine(node) << " (cost=" << std::fixed
       << std::setprecision(2) << node.estimated_cost << " rows=" << est_rows
       << ")";

  if (const OperatorTelemetry* tel = FindTelemetry(&node, actual_stats)) {
    *out << " (actual rows=" << tel->actual_rows << " time=" << std::fixed
         << std::setprecision(2) << tel->elapsed_ms << "ms)";
  }

  for (const auto& child : node.children) {
    if (child != nullptr) {
      AppendPlanLines(*child, depth + 1, actual_stats, out);
    }
  }
}

}  // namespace

std::string FormatExplainTree(
    const PhysicalPlanNode& plan,
    const std::vector<OperatorTelemetry>* actual_stats,
    double total_elapsed_ms) {
  std::ostringstream out;
  AppendPlanLines(plan, 0, actual_stats, &out);

  if (actual_stats != nullptr && total_elapsed_ms >= 0.0) {
    out << "\nExecution Time: " << std::fixed << std::setprecision(2)
        << total_elapsed_ms << " ms";
  }

  return out.str();
}

std::string Planner::FormatExplain(
    const PhysicalPlanNode& plan,
    const std::vector<OperatorTelemetry>* actual_stats,
    double total_elapsed_ms) {
  return FormatExplainTree(plan, actual_stats, total_elapsed_ms);
}

}  // namespace rocksql
