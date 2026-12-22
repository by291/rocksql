// =============================================================================
// parser/parse_ddl_partition.cpp — Declarative Partitioning DDL AST Converters
// =============================================================================
//
// Sibling translation unit of `parse_ddl.cpp` converting `libpg-query`
// PostgreSQL partitioning parse nodes into RockSQL's pure `ast::*` IR:
//   - `PARTITION BY RANGE | LIST | HASH (col1, ...)` (`ParsePartitionSpec`)
//   - `FOR VALUES FROM (...) TO (...)` / `IN (...)` / `WITH (MODULUS m,
//     REMAINDER r)` / `DEFAULT` (`ParsePartitionBoundSpec`)
//   - `ALTER TABLE ... ATTACH | DETACH PARTITION` (`ParseAttachDetachPartitionAction`)
//
// Keeping partitioning converters in a focused sibling TU keeps `parse_ddl.cpp`
// comfortably below the 2,500-LOC TU ceiling while confining `<pg_query.h>`
// strictly inside `src/parser/`.
// =============================================================================

#include "parser/parser_internal.hpp"

#include <string>
#include <string_view>
#include <utility>

namespace rocksql::parser_detail {
namespace {

// Converts one `lowerdatums` / `upperdatums` entry from `libpg-query` into
// `ast::PartitionBoundDatumAst`. PostgreSQL encodes `MINVALUE`/`MAXVALUE` (and
// optionally `VALUE`) as `PartitionRangeDatum`, while literal expressions may
// appear directly as `A_Const` / expression nodes.
Result<ast::PartitionBoundDatumAst> ParseRangeDatumNode(
    const PgQuery__Node* node) {
  if (node == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null node in RANGE partition bound");
  }

  ast::PartitionBoundDatumAst out;

  if (node->node_case == PG_QUERY__NODE__NODE_PARTITION_RANGE_DATUM &&
      node->partition_range_datum != nullptr) {
    const PgQuery__PartitionRangeDatum& rd = *node->partition_range_datum;
    switch (rd.kind) {
      case PG_QUERY__PARTITION_RANGE_DATUM_KIND__PARTITION_RANGE_DATUM_MINVALUE:
        out.kind = PartitionBoundKind::MINVALUE;
        return out;

      case PG_QUERY__PARTITION_RANGE_DATUM_KIND__PARTITION_RANGE_DATUM_MAXVALUE:
        out.kind = PartitionBoundKind::MAXVALUE;
        return out;

      case PG_QUERY__PARTITION_RANGE_DATUM_KIND__PARTITION_RANGE_DATUM_VALUE: {
        if (rd.value == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Parser: PartitionRangeDatum VALUE missing expression");
        }
        auto expr_res = ParseExpr(rd.value);
        if (!expr_res.ok()) {
          return expr_res.status();
        }
        out.kind = PartitionBoundKind::VALUE;
        out.value_expr = std::move(expr_res).value();
        return out;
      }

      default:
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: unknown PartitionRangeDatumKind");
    }
  }

  // In PostgreSQL 12+'s grammar, `FOR VALUES FROM (...) TO (...)` parses
  // `MINVALUE` and `MAXVALUE` as single-segment `ColumnRef` nodes
  // (`"minvalue"` / `"maxvalue"`, already lowercased by PG's lexer) and
  // resolves them during parse analysis (`transformPartitionRangeBounds`).
  if (node->node_case == PG_QUERY__NODE__NODE_COLUMN_REF &&
      node->column_ref != nullptr && node->column_ref->n_fields == 1u &&
      node->column_ref->fields != nullptr &&
      node->column_ref->fields[0] != nullptr &&
      node->column_ref->fields[0]->node_case == PG_QUERY__NODE__NODE_STRING &&
      node->column_ref->fields[0]->string != nullptr) {
    const std::string_view ident =
        PbStr(node->column_ref->fields[0]->string->sval);
    if (ident == "minvalue") {
      out.kind = PartitionBoundKind::MINVALUE;
      return out;
    }
    if (ident == "maxvalue") {
      out.kind = PartitionBoundKind::MAXVALUE;
      return out;
    }
  }

  auto expr_res = ParseExpr(node);
  if (!expr_res.ok()) {
    return expr_res.status();
  }
  out.kind = PartitionBoundKind::VALUE;
  out.value_expr = std::move(expr_res).value();
  return out;
}

}  // namespace

Result<ast::PartitionSpecAst> ParsePartitionSpec(
    const PgQuery__PartitionSpec& spec) {
  ast::PartitionSpecAst out;

  switch (spec.strategy) {
    case PG_QUERY__PARTITION_STRATEGY__PARTITION_STRATEGY_RANGE:
      out.strategy = PartitionStrategy::RANGE;
      break;
    case PG_QUERY__PARTITION_STRATEGY__PARTITION_STRATEGY_LIST:
      out.strategy = PartitionStrategy::LIST;
      break;
    case PG_QUERY__PARTITION_STRATEGY__PARTITION_STRATEGY_HASH:
      out.strategy = PartitionStrategy::HASH;
      break;
    default:
      return Unsupported("unknown PARTITION BY strategy");
  }

  const auto params = PbNodes(spec.part_params, spec.n_part_params);
  if (params.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "PARTITION BY requires at least one key column");
  }

  out.key_columns.reserve(params.size());
  for (const PgQuery__Node* p_node : params) {
    if (p_node == nullptr ||
        p_node->node_case != PG_QUERY__NODE__NODE_PARTITION_ELEM ||
        p_node->partition_elem == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: expected PartitionElem in PARTITION BY");
    }

    const PgQuery__PartitionElem& elem = *p_node->partition_elem;
    if (elem.expr != nullptr) {
      return Unsupported(
          "expression partition keys (use a GENERATED STORED column instead)");
    }
    if (elem.n_collation > 0) {
      return Unsupported("COLLATE on PARTITION BY key column");
    }
    if (elem.n_opclass > 0) {
      return Unsupported("custom operator class on PARTITION BY key column");
    }

    const std::string_view col_name = PbStr(elem.name);
    if (col_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "PARTITION BY key column name cannot be empty");
    }
    out.key_columns.emplace_back(col_name);
  }

  return out;
}

Result<ast::PartitionBoundAst> ParsePartitionBoundSpec(
    const PgQuery__PartitionBoundSpec& bound) {
  ast::PartitionBoundAst out;

  if (bound.is_default != 0) {
    out.is_default = true;
    return out;
  }

  const std::string_view strat = PbStr(bound.strategy);
  if (strat == "r") {
    out.strategy = PartitionStrategy::RANGE;

    const auto lowers = PbNodes(bound.lowerdatums, bound.n_lowerdatums);
    const auto uppers = PbNodes(bound.upperdatums, bound.n_upperdatums);
    if (lowers.empty() || uppers.empty()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "RANGE partition bound requires non-empty FROM and TO lists");
    }

    out.range_lower.reserve(lowers.size());
    for (const PgQuery__Node* node : lowers) {
      auto d = ParseRangeDatumNode(node);
      if (!d.ok()) {
        return d.status();
      }
      out.range_lower.push_back(std::move(d).value());
    }

    out.range_upper.reserve(uppers.size());
    for (const PgQuery__Node* node : uppers) {
      auto d = ParseRangeDatumNode(node);
      if (!d.ok()) {
        return d.status();
      }
      out.range_upper.push_back(std::move(d).value());
    }
    return out;
  }

  if (strat == "l") {
    out.strategy = PartitionStrategy::LIST;

    const auto items = PbNodes(bound.listdatums, bound.n_listdatums);
    if (items.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "LIST partition bound requires at least one value");
    }

    out.list_values.reserve(items.size());
    for (const PgQuery__Node* node : items) {
      auto expr_res = ParseExpr(node);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      ast::PartitionBoundDatumAst datum;
      datum.kind = PartitionBoundKind::VALUE;
      datum.value_expr = std::move(expr_res).value();
      out.list_values.push_back(std::move(datum));
    }
    return out;
  }

  if (strat == "h") {
    out.strategy = PartitionStrategy::HASH;
    out.hash_modulus = static_cast<int64_t>(bound.modulus);
    out.hash_remainder = static_cast<int64_t>(bound.remainder);
    return out;
  }

  return Unsupported("unknown partition bound strategy");
}

Status ParseAttachDetachPartitionAction(const PgQuery__AlterTableCmd& cmd,
                                        bool is_attach,
                                        ast::AlterTableAction* out_action) {
  if (cmd.def == nullptr ||
      cmd.def->node_case != PG_QUERY__NODE__NODE_PARTITION_CMD ||
      cmd.def->partition_cmd == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: ATTACH/DETACH PARTITION missing PartitionCmd payload");
  }

  const PgQuery__PartitionCmd& pcmd = *cmd.def->partition_cmd;
  if (pcmd.concurrent != 0) {
    return Unsupported("ALTER TABLE ... DETACH PARTITION ... CONCURRENTLY");
  }
  if (pcmd.name == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Parser: ATTACH/DETACH PARTITION missing target child relation");
  }

  auto child_ref = ParseRangeVar(*pcmd.name, /*allow_alias=*/false);
  if (!child_ref.ok()) {
    return child_ref.status();
  }

  out_action->kind = is_attach ? ast::AlterTableActionKind::ATTACH_PARTITION
                               : ast::AlterTableActionKind::DETACH_PARTITION;
  out_action->partition_target = std::move(child_ref).value();

  if (is_attach) {
    if (pcmd.bound == nullptr) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "ATTACH PARTITION requires FOR VALUES or DEFAULT clause");
    }
    auto bound_res = ParsePartitionBoundSpec(*pcmd.bound);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    out_action->partition_bound = std::move(bound_res).value();
  }

  return Status::Ok();
}

}  // namespace rocksql::parser_detail
