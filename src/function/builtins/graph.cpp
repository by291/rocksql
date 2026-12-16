// =============================================================================
// function/builtins/graph.cpp — Built-In SQL Graph Table & Scalar Functions
// =============================================================================
//
// Self-contained metadata, catalog-aware polymorphic schema resolution, and
// execution hooks for RockSQL's 6 core native CSR/CSC graph traversal built-ins:
//
//   Table-Valued Functions (4):
//     1. `graph_neighbors(idx, node_id [, dir [, label]])`
//          -> `(node_id <NodeT>, label TEXT, weight FLOAT8)`
//     2. `graph_bfs(idx, start_id, max_hops [, dir [, label]])`
//          -> `(node_id <NodeT>, hop INT4, parent_id <NodeT>,
//               path <NodeT>[], path_weight FLOAT8)`
//     3. `graph_shortest_path(idx, src_id, dst_id [, max_hops [, dir [, label]]])`
//          -> `(step INT4, node_id <NodeT>, label TEXT, weight FLOAT8)`
//     4. `graph_dijkstra(idx, src_id, dst_id [, max_weight [, dir [, label]]])`
//          -> `(step INT4, node_id <NodeT>, label TEXT,
//               edge_weight FLOAT8, cum_weight FLOAT8)`
//
//   Scalar Functions (2, `FunctionVolatility::STABLE`, `is_strict = false`):
//     5. `graph_degree(idx, node_id [, dir [, label]]) -> BIGINT`
//     6. `graph_reachable(idx, src_id, dst_id [, max_hops [, dir [, label]]])
//          -> BOOLEAN`
//
// Layer Isolation (Rule 2u):
//   - Depends ONLY on `common/`, `catalog/`, and `function/`.
//   - Zero `graph_index/`, `execution/`, `optimizer/`, `parser/`, `binder/`,
//     `ddl/`, `server/`, or `txn/txn.hpp` includes — runtime execution routes
//     exclusively through `FunctionContext::graph_provider`.
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/index_enums.hpp"
#include "common/base/sql_ident.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/graph_query_provider.hpp"
#include "function/scalar_function.hpp"
#include "function/table_function.hpp"

namespace rocksql::function_detail {
namespace {

constexpr int32_t kDefaultGraphMaxHopsArg = 16;
constexpr double kDefaultPageRankDamping = 0.85;
constexpr int32_t kDefaultPageRankMaxIters = 20;
constexpr double kDefaultPageRankTolerance = 1e-6;

// Maps `GraphNodeKeyKind` to its canonical SQL output `LogicalType`.
[[nodiscard]] LogicalType NodeKeySqlType(GraphNodeKeyKind kind) noexcept {
  switch (kind) {
    case GraphNodeKeyKind::INT64:
      return LogicalType{TypeId::INT8};
    case GraphNodeKeyKind::UUID:
      return LogicalType{TypeId::UUID};
    case GraphNodeKeyKind::TEXT:
      return LogicalType{TypeId::TEXT};
  }
  return LogicalType{TypeId::INT8};
}

// -----------------------------------------------------------------------------
// Shared Bind-Time Resolution & Validation Helpers
// -----------------------------------------------------------------------------

// Resolves argument 0 (`idx`) as a static string literal `'[schema.]index_name'`
// Formats a resolved `(schema_name, index_name)` pair as a canonical doubly-
// quoted `"schema"."index"` literal that round-trips losslessly through
// `ParseQualifiedIdentifier`. Pinning scalar arg 0 to this canonical form
// guarantees that views and `search_path`-spanning prepared statements resolve
// the exact bind-time graph index regardless of caller `search_path`.
[[nodiscard]] std::string FormatQualifiedGraphIndexName(
    std::string_view schema_name, std::string_view index_name) {
  auto quote = [](std::string_view ident, std::string* out) {
    out->push_back('"');
    for (char ch : ident) {
      if (ch == '"') {
        out->push_back('"');
      }
      out->push_back(ch);
    }
    out->push_back('"');
  };

  std::string out;
  out.reserve(schema_name.size() + index_name.size() + 6u);
  if (!schema_name.empty()) {
    quote(schema_name, &out);
    out.push_back('.');
  }
  quote(index_name, &out);
  return out;
}

// Validates and resolves the static graph index name argument (arg 0)
// against `input.catalog` (honoring `search_path`), verifying that it exists
// and is a `USING graph` index.
[[nodiscard]] Result<std::shared_ptr<GraphTableFuncBindData>>
ResolveGraphIndexArg(const FunctionBindInput& input) {
  if (input.args.empty()) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} requires a graph index name argument",
                          input.func_name);
  }

  const BoundArgInfo& idx_arg = input.args[0];
  // Check explicit SQL `NULL` literal BEFORE `!const_value.has_value()` so
  // `graph_*(NULL, ...)` reports `22023` (`INVALID_PARAMETER_VALUE`) instead of
  // `0A000` (`FEATURE_NOT_SUPPORTED`) since `BuildBoundArgInfo` omits
  // `const_value` for untyped `SQL_NULL` literals.
  if (idx_arg.type.id == TypeId::SQL_NULL) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "{}: graph index name argument must be a non-NULL string literal",
        input.func_name);
  }
  if (!idx_arg.const_value.has_value()) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "{}: graph index name argument must be a static string literal",
        input.func_name);
  }
  if (idx_arg.const_value->IsNull() ||
      idx_arg.const_value->Type().id != TypeId::TEXT) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "{}: graph index name argument must be a non-NULL string literal",
        input.func_name);
  }

  const std::string_view raw_name = idx_arg.const_value->GetText();
  std::string schema_name;
  std::string index_name;
  if (!ParseQualifiedIdentifier(raw_name, &schema_name, &index_name)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: invalid graph index name \"{}\"",
                          input.func_name, raw_name);
  }

  if (input.catalog == nullptr || !static_cast<bool>(*input.catalog)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "graph function resolution requires an active CatalogView");
  }

  auto resolved_res = input.catalog->ResolveIndex(schema_name, index_name);
  if (!resolved_res.ok()) {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "graph index \"{}\" does not exist", raw_name);
  }

  auto tbl_res = input.catalog->GetTableById(resolved_res.value().table_id);
  if (!tbl_res.ok() || tbl_res.value() == nullptr) {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "graph index \"{}\" does not exist", raw_name);
  }
  const auto& table = tbl_res.value();

  const IndexCatalogEntry* entry = nullptr;
  for (const IndexCatalogEntry& idx : table->indexes) {
    if (idx.index_id == resolved_res.value().index_id) {
      entry = &idx;
      break;
    }
  }
  if (entry == nullptr) {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "graph index \"{}\" does not exist", raw_name);
  }

  const GraphIndexSpec* spec = entry->SpecAs<GraphIndexSpec>();
  if (!entry->IsGraph() || spec == nullptr) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "index \"{}\" is not a graph index",
                          entry->index_name);
  }

  auto bind_data = std::make_shared<GraphTableFuncBindData>();
  bind_data->table_id = table->table_id;
  bind_data->index_id = entry->index_id;
  bind_data->artifact_id = entry->sidecar_artifact_id;
  bind_data->schema_name = entry->schema_name;
  bind_data->index_name = entry->index_name;
  bind_data->key_kind = spec->key_kind;
  bind_data->directed = spec->directed;
  bind_data->has_weights = spec->weight_col_id.has_value();
  bind_data->has_labels = spec->label_col_id.has_value();
  return bind_data;
}

// Validates a node-key argument (`node_id`, `start_id`, `src_id`, `dst_id`)
// against `key_kind`, propagating `<NodeT>` into unresolved `$n` parameters.
[[nodiscard]] Result<BoundArgAction> ResolveNodeKeyArgAction(
    std::string_view fn_name, const BoundArgInfo& arg,
    GraphNodeKeyKind key_kind) {
  const LogicalType target = NodeKeySqlType(key_kind);
  if (arg.has_unresolved_param) {
    return BoundArgAction::CastAndPropagate(target);
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::Cast(target);
  }

  switch (key_kind) {
    case GraphNodeKeyKind::INT64:
      if (arg.type.id == TypeId::INT4 || arg.type.id == TypeId::INT8) {
        return BoundArgAction::Cast(target);
      }
      break;

    case GraphNodeKeyKind::UUID:
      if (arg.type.id == TypeId::UUID || arg.is_string_literal) {
        return BoundArgAction::Cast(target);
      }
      break;

    case GraphNodeKeyKind::TEXT:
      if (arg.type.id == TypeId::TEXT) {
        return BoundArgAction::Cast(target);
      }
      break;
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "{}: node key argument type {} is incompatible with "
                        "graph index key type {}",
                        fn_name, arg.type.Name(),
                        GraphNodeKeyKindName(key_kind));
}

[[nodiscard]] Result<BoundArgAction> ResolveMaxHopsArgAction(
    std::string_view fn_name, const BoundArgInfo& arg) {
  const LogicalType target{TypeId::INT4};
  if (arg.has_unresolved_param) {
    return BoundArgAction::CastAndPropagate(target);
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_hops must not be NULL", fn_name);
  }
  if (arg.type.id == TypeId::INT4 || arg.type.id == TypeId::INT8) {
    // Guard `const_value->Type().id`: binder unwraps `BoundCastExpr` without
    // evaluating it, so cast-wrapped constants like `'2'::bigint` or
    // `2.0::int` still carry their pre-cast `Value` type and must defer
    // bounds validation to runtime evaluation.
    if (arg.const_value.has_value() && !arg.const_value->IsNull() &&
        (arg.const_value->Type().id == TypeId::INT4 ||
         arg.const_value->Type().id == TypeId::INT8)) {
      const int64_t v = (arg.const_value->Type().id == TypeId::INT8)
                            ? arg.const_value->GetInt8()
                            : static_cast<int64_t>(arg.const_value->GetInt4());
      if (v < 0 ||
          v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "{}: max_hops {} is out of range", fn_name, v);
      }
    }
    // Keep `INT8` uncast so out-of-range runtime `BIGINT` values reach
    // `ExtractMaxHopsValue` / `ExtractMaxHopsFromUnified` and report `22023`
    // rather than failing earlier with `22003` (`integer out of range`).
    return (arg.type.id == TypeId::INT8) ? BoundArgAction::Keep()
                                         : BoundArgAction::Cast(target);
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "{}: max_hops expects integer type, got {}", fn_name,
                        arg.type.Name());
}

[[nodiscard]] Result<BoundArgAction> ResolveOptionalMaxWeightArgAction(
    std::string_view fn_name, const BoundArgInfo& arg) {
  const LogicalType target{TypeId::FLOAT8};
  if (arg.has_unresolved_param) {
    return BoundArgAction::CastAndPropagate(target);
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::Cast(target);
  }
  switch (arg.type.id) {
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
      return BoundArgAction::Cast(target);
    default:
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "{}: max_weight expects numeric type, got {}",
                            fn_name, arg.type.Name());
  }
}

[[nodiscard]] Result<BoundArgAction> ResolveRequiredFloat8ArgAction(
    std::string_view fn_name, std::string_view param_name,
    const BoundArgInfo& arg) {
  const LogicalType target{TypeId::FLOAT8};
  if (arg.has_unresolved_param) {
    return BoundArgAction::CastAndPropagate(target);
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: {} must not be NULL", fn_name, param_name);
  }
  switch (arg.type.id) {
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
      return BoundArgAction::Cast(target);
    default:
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "{}: {} expects numeric type, got {}", fn_name,
                            param_name, arg.type.Name());
  }
}

[[nodiscard]] Result<BoundArgAction> ResolveRequiredInt4ArgAction(
    std::string_view fn_name, std::string_view param_name,
    const BoundArgInfo& arg) {
  const LogicalType target{TypeId::INT4};
  if (arg.has_unresolved_param) {
    return BoundArgAction::CastAndPropagate(target);
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: {} must not be NULL", fn_name, param_name);
  }
  if (arg.type.id == TypeId::INT4 || arg.type.id == TypeId::INT8) {
    // Guard `const_value->Type().id` for cast-wrapped non-integer constants
    // (e.g., `'20'::bigint`), deferring runtime bounds enforcement to init.
    if (arg.const_value.has_value() && !arg.const_value->IsNull() &&
        (arg.const_value->Type().id == TypeId::INT4 ||
         arg.const_value->Type().id == TypeId::INT8)) {
      const int64_t v = (arg.const_value->Type().id == TypeId::INT8)
                            ? arg.const_value->GetInt8()
                            : static_cast<int64_t>(arg.const_value->GetInt4());
      if (v < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
          v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "{}: {} {} is out of range", fn_name, param_name,
                              v);
      }
    }
    // Keep `INT8` uncast so runtime `BIGINT` bounds violations report `22023`
    // instead of `22003` cast overflow.
    return (arg.type.id == TypeId::INT8) ? BoundArgAction::Keep()
                                         : BoundArgAction::Cast(target);
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "{}: {} expects integer type, got {}", fn_name,
                        param_name, arg.type.Name());
}

[[nodiscard]] Result<BoundArgAction> ResolveRequiredBoolArgAction(
    std::string_view fn_name, std::string_view param_name,
    const BoundArgInfo& arg) {
  const LogicalType target{TypeId::BOOLEAN};
  if (arg.has_unresolved_param) {
    return BoundArgAction::CastAndPropagate(target);
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: {} must not be NULL", fn_name, param_name);
  }
  if (arg.type.id == TypeId::BOOLEAN) {
    return BoundArgAction::Cast(target);
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "{}: {} expects BOOLEAN, got {}", fn_name, param_name,
                        arg.type.Name());
}

[[nodiscard]] Result<BoundArgAction> ResolveDirectionArgAction(
    std::string_view fn_name, const BoundArgInfo& arg) {
  const LogicalType target{TypeId::TEXT};
  if (arg.has_unresolved_param) {
    return BoundArgAction::CastAndPropagate(target);
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: direction must not be NULL", fn_name);
  }
  if (arg.type.id != TypeId::TEXT) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "{}: direction expects TEXT, got {}", fn_name,
                          arg.type.Name());
  }
  if (arg.const_value.has_value()) {
    if (arg.const_value->IsNull()) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "{}: direction must not be NULL", fn_name);
    }
    // Guard `const_value->Type().id == TypeId::TEXT` so cast-wrapped non-text
    // constants like `123::text` defer cleanly to runtime validation.
    if (arg.const_value->Type().id == TypeId::TEXT) {
      GraphDirection parsed = GraphDirection::OUT;
      if (!ParseGraphDirection(arg.const_value->GetText(), &parsed)) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "{}: invalid graph direction \"{}\"; expected "
                              "'out', 'in', or 'both'",
                              fn_name, arg.const_value->GetText());
      }
    }
  }
  return BoundArgAction::Cast(target);
}

[[nodiscard]] Result<BoundArgAction> ResolveLabelArgAction(
    std::string_view fn_name, const BoundArgInfo& arg,
    const GraphTableFuncBindData& bind) {
  const LogicalType target{TypeId::TEXT};
  if (arg.has_unresolved_param) {
    return BoundArgAction::CastAndPropagate(target);
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::Cast(target);
  }
  if (arg.type.id != TypeId::TEXT) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "{}: label filter expects TEXT, got {}", fn_name,
                          arg.type.Name());
  }
  if (arg.const_value.has_value() && !arg.const_value->IsNull() &&
      !bind.has_labels) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "graph index \"{}\" does not have a label_col configured",
        bind.index_name);
  }
  return BoundArgAction::Cast(target);
}

// -----------------------------------------------------------------------------
// Shared Runtime Argument Extractors
// -----------------------------------------------------------------------------

[[nodiscard]] Status ExtractDirectionValue(std::string_view fn_name,
                                           const Value& val,
                                           GraphDirection* out) {
  if (val.IsNull() || val.Type().id != TypeId::TEXT) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: direction must be 'out', 'in', or 'both'",
                          fn_name);
  }
  if (!ParseGraphDirection(val.GetText(), out)) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "{}: invalid graph direction \"{}\"; expected 'out', 'in', or 'both'",
        fn_name, val.GetText());
  }
  return Status::Ok();
}

[[nodiscard]] std::optional<std::string_view> ExtractOptionalLabelValue(
    const Value& val) noexcept {
  if (val.IsNull() || val.Type().id != TypeId::TEXT) {
    return std::nullopt;
  }
  return val.GetText();
}

[[nodiscard]] Result<int32_t> ExtractMaxHopsValue(std::string_view fn_name,
                                                  const Value& val) {
  if (val.IsNull()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_hops must not be NULL", fn_name);
  }
  int64_t raw = 0;
  if (val.Type().id == TypeId::INT4) {
    raw = static_cast<int64_t>(val.GetInt4());
  } else if (val.Type().id == TypeId::INT8) {
    raw = val.GetInt8();
  } else {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_hops must be an integer", fn_name);
  }
  if (raw < 0 ||
      raw > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_hops {} is out of range", fn_name, raw);
  }
  return static_cast<int32_t>(raw);
}

[[nodiscard]] Result<std::optional<double>> ExtractOptionalMaxWeightValue(
    std::string_view fn_name, const Value& val) {
  if (val.IsNull()) {
    return std::optional<double>{std::nullopt};
  }
  const double w = val.GetFloat8();
  if (std::isnan(w) || w < 0.0) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "{}: max_weight must be >= 0 and non-NaN", fn_name);
  }
  // Treat `+Infinity` identically to `NULL` (unbounded cumulative weight cap).
  if (std::isinf(w)) {
    return std::optional<double>{std::nullopt};
  }
  return std::optional<double>{w};
}

// Single shared `TableFuncScanFn` thunk used by ALL graph table-valued
// functions, forwarding to `GraphTableFuncState::NextChunk(DataChunk*)`.
Result<bool> ScanGraphTableFunc(TableFuncState* state, DataChunk* chunk) {
  if (state == nullptr || chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ScanGraphTableFunc called with null state or chunk");
  }
  return static_cast<GraphTableFuncState*>(state)->NextChunk(chunk);
}

[[nodiscard]] Result<const GraphTableFuncBindData*> RequireGraphBindData(
    std::string_view fn_name, const TableFuncBindData* bind_data,
    const FunctionContext* ctx) {
  if (bind_data == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "{}: missing GraphTableFuncBindData", fn_name);
  }
  if (ctx == nullptr || ctx->graph_provider == nullptr) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "{}: missing GraphQueryProvider in FunctionContext",
                          fn_name);
  }
  return static_cast<const GraphTableFuncBindData*>(bind_data);
}

// -----------------------------------------------------------------------------
// 1. graph_neighbors(idx, node_id [, dir [, label]])
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveGraphNeighbors(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  TableFuncResolveResult out;
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::Keep());

  auto k_act =
      ResolveNodeKeyArgAction(input.func_name, input.args[1], bind->key_kind);
  if (!k_act.ok()) {
    return k_act.status();
  }
  out.arg_actions.push_back(std::move(k_act).value());

  if (input.args.size() >= 3) {
    auto d_act = ResolveDirectionArgAction(input.func_name, input.args[2]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 4) {
    auto l_act = ResolveLabelArgAction(input.func_name, input.args[3], *bind);
    if (!l_act.ok()) {
      return l_act.status();
    }
    out.arg_actions.push_back(std::move(l_act).value());
  }

  const LogicalType node_t = NodeKeySqlType(bind->key_kind);
  out.columns = {
      TableFuncColumn{"node_id", node_t},
      TableFuncColumn{"label", LogicalType{TypeId::TEXT}},
      TableFuncColumn{"weight", LogicalType{TypeId::FLOAT8}},
  };
  out.referenced_table_ids = {bind->table_id};
  out.bind_data = std::move(bind);
  return out;
}

Result<std::unique_ptr<TableFuncState>> InitGraphNeighbors(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto bd_res = RequireGraphBindData(self.name, bind_data, ctx);
  if (!bd_res.ok()) {
    return bd_res.status();
  }

  GraphDirection dir = GraphDirection::OUT;
  if (evaluated_args.size() >= 3) {
    if (Status st = ExtractDirectionValue(self.name, evaluated_args[2], &dir);
        !st.ok()) {
      return st;
    }
  }
  std::optional<std::string_view> label;
  if (evaluated_args.size() >= 4) {
    label = ExtractOptionalLabelValue(evaluated_args[3]);
  }

  auto cur_res = ctx->graph_provider->OpenNeighbors(
      *bd_res.value(), evaluated_args[1], dir, label, *ctx);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  return std::unique_ptr<TableFuncState>(std::move(cur_res).value());
}

// -----------------------------------------------------------------------------
// 2. graph_bfs(idx, start_id, max_hops [, dir [, label]])
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveGraphBfs(const TableFunction& /*self*/,
                                               const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  TableFuncResolveResult out;
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::Keep());

  auto k_act =
      ResolveNodeKeyArgAction(input.func_name, input.args[1], bind->key_kind);
  if (!k_act.ok()) {
    return k_act.status();
  }
  out.arg_actions.push_back(std::move(k_act).value());

  auto h_act = ResolveMaxHopsArgAction(input.func_name, input.args[2]);
  if (!h_act.ok()) {
    return h_act.status();
  }
  out.arg_actions.push_back(std::move(h_act).value());

  if (input.args.size() >= 4) {
    auto d_act = ResolveDirectionArgAction(input.func_name, input.args[3]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 5) {
    auto l_act = ResolveLabelArgAction(input.func_name, input.args[4], *bind);
    if (!l_act.ok()) {
      return l_act.status();
    }
    out.arg_actions.push_back(std::move(l_act).value());
  }

  const LogicalType node_t = NodeKeySqlType(bind->key_kind);
  out.columns = {
      TableFuncColumn{"node_id", node_t},
      TableFuncColumn{"hop", LogicalType{TypeId::INT4}},
      TableFuncColumn{"parent_id", node_t},
      TableFuncColumn{"path", LogicalType::Array(node_t)},
      TableFuncColumn{"path_weight", LogicalType{TypeId::FLOAT8}},
  };
  out.referenced_table_ids = {bind->table_id};
  out.bind_data = std::move(bind);
  return out;
}

Result<std::unique_ptr<TableFuncState>> InitGraphBfs(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto bd_res = RequireGraphBindData(self.name, bind_data, ctx);
  if (!bd_res.ok()) {
    return bd_res.status();
  }

  auto hops_res = ExtractMaxHopsValue(self.name, evaluated_args[2]);
  if (!hops_res.ok()) {
    return hops_res.status();
  }

  GraphDirection dir = GraphDirection::OUT;
  if (evaluated_args.size() >= 4) {
    if (Status st = ExtractDirectionValue(self.name, evaluated_args[3], &dir);
        !st.ok()) {
      return st;
    }
  }
  std::optional<std::string_view> label;
  if (evaluated_args.size() >= 5) {
    label = ExtractOptionalLabelValue(evaluated_args[4]);
  }

  auto cur_res = ctx->graph_provider->OpenBfs(
      *bd_res.value(), evaluated_args[1], hops_res.value(), dir, label, *ctx);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  return std::unique_ptr<TableFuncState>(std::move(cur_res).value());
}

// -----------------------------------------------------------------------------
// 3. graph_shortest_path(idx, src_id, dst_id [, max_hops [, dir [, label]]])
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveGraphShortestPath(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  TableFuncResolveResult out;
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::Keep());

  for (size_t idx : {size_t{1}, size_t{2}}) {
    auto k_act = ResolveNodeKeyArgAction(input.func_name, input.args[idx],
                                         bind->key_kind);
    if (!k_act.ok()) {
      return k_act.status();
    }
    out.arg_actions.push_back(std::move(k_act).value());
  }

  if (input.args.size() >= 4) {
    auto h_act = ResolveMaxHopsArgAction(input.func_name, input.args[3]);
    if (!h_act.ok()) {
      return h_act.status();
    }
    out.arg_actions.push_back(std::move(h_act).value());
  }
  if (input.args.size() >= 5) {
    auto d_act = ResolveDirectionArgAction(input.func_name, input.args[4]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 6) {
    auto l_act = ResolveLabelArgAction(input.func_name, input.args[5], *bind);
    if (!l_act.ok()) {
      return l_act.status();
    }
    out.arg_actions.push_back(std::move(l_act).value());
  }

  const LogicalType node_t = NodeKeySqlType(bind->key_kind);
  out.columns = {
      TableFuncColumn{"step", LogicalType{TypeId::INT4}},
      TableFuncColumn{"node_id", node_t},
      TableFuncColumn{"label", LogicalType{TypeId::TEXT}},
      TableFuncColumn{"weight", LogicalType{TypeId::FLOAT8}},
  };
  out.referenced_table_ids = {bind->table_id};
  out.bind_data = std::move(bind);
  return out;
}

Result<std::unique_ptr<TableFuncState>> InitGraphShortestPath(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto bd_res = RequireGraphBindData(self.name, bind_data, ctx);
  if (!bd_res.ok()) {
    return bd_res.status();
  }

  int32_t max_hops = kDefaultGraphMaxHopsArg;
  if (evaluated_args.size() >= 4) {
    auto hops_res = ExtractMaxHopsValue(self.name, evaluated_args[3]);
    if (!hops_res.ok()) {
      return hops_res.status();
    }
    max_hops = hops_res.value();
  }

  GraphDirection dir = GraphDirection::OUT;
  if (evaluated_args.size() >= 5) {
    if (Status st = ExtractDirectionValue(self.name, evaluated_args[4], &dir);
        !st.ok()) {
      return st;
    }
  }
  std::optional<std::string_view> label;
  if (evaluated_args.size() >= 6) {
    label = ExtractOptionalLabelValue(evaluated_args[5]);
  }

  auto cur_res = ctx->graph_provider->OpenShortestPath(
      *bd_res.value(), evaluated_args[1], evaluated_args[2], max_hops, dir,
      label, *ctx);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  return std::unique_ptr<TableFuncState>(std::move(cur_res).value());
}

// -----------------------------------------------------------------------------
// 4. graph_dijkstra(idx, src_id, dst_id [, max_weight [, dir [, label]]])
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveGraphDijkstra(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  TableFuncResolveResult out;
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::Keep());

  for (size_t idx : {size_t{1}, size_t{2}}) {
    auto k_act = ResolveNodeKeyArgAction(input.func_name, input.args[idx],
                                         bind->key_kind);
    if (!k_act.ok()) {
      return k_act.status();
    }
    out.arg_actions.push_back(std::move(k_act).value());
  }

  if (input.args.size() >= 4) {
    auto w_act =
        ResolveOptionalMaxWeightArgAction(input.func_name, input.args[3]);
    if (!w_act.ok()) {
      return w_act.status();
    }
    out.arg_actions.push_back(std::move(w_act).value());
  }
  if (input.args.size() >= 5) {
    auto d_act = ResolveDirectionArgAction(input.func_name, input.args[4]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 6) {
    auto l_act = ResolveLabelArgAction(input.func_name, input.args[5], *bind);
    if (!l_act.ok()) {
      return l_act.status();
    }
    out.arg_actions.push_back(std::move(l_act).value());
  }

  const LogicalType node_t = NodeKeySqlType(bind->key_kind);
  out.columns = {
      TableFuncColumn{"step", LogicalType{TypeId::INT4}},
      TableFuncColumn{"node_id", node_t},
      TableFuncColumn{"label", LogicalType{TypeId::TEXT}},
      TableFuncColumn{"edge_weight", LogicalType{TypeId::FLOAT8}},
      TableFuncColumn{"cum_weight", LogicalType{TypeId::FLOAT8}},
  };
  out.referenced_table_ids = {bind->table_id};
  out.bind_data = std::move(bind);
  return out;
}

Result<std::unique_ptr<TableFuncState>> InitGraphDijkstra(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto bd_res = RequireGraphBindData(self.name, bind_data, ctx);
  if (!bd_res.ok()) {
    return bd_res.status();
  }

  std::optional<double> max_weight;
  if (evaluated_args.size() >= 4) {
    auto w_res = ExtractOptionalMaxWeightValue(self.name, evaluated_args[3]);
    if (!w_res.ok()) {
      return w_res.status();
    }
    max_weight = w_res.value();
  }

  GraphDirection dir = GraphDirection::OUT;
  if (evaluated_args.size() >= 5) {
    if (Status st = ExtractDirectionValue(self.name, evaluated_args[4], &dir);
        !st.ok()) {
      return st;
    }
  }
  std::optional<std::string_view> label;
  if (evaluated_args.size() >= 6) {
    label = ExtractOptionalLabelValue(evaluated_args[5]);
  }

  auto cur_res = ctx->graph_provider->OpenDijkstra(
      *bd_res.value(), evaluated_args[1], evaluated_args[2], max_weight, dir,
      label, *ctx);
  if (!cur_res.ok()) {
    return cur_res.status();
  }
  return std::unique_ptr<TableFuncState>(std::move(cur_res).value());
}

// -----------------------------------------------------------------------------
// 5. graph_degree(idx, node_id [, dir [, label]]) -> BIGINT
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveGraphDegree(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  FunctionBindResult out;
  out.return_type = LogicalType{TypeId::INT8};
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::ReplaceConst(Value::MakeText(
      FormatQualifiedGraphIndexName(bind->schema_name, bind->index_name))));

  auto k_act =
      ResolveNodeKeyArgAction(input.func_name, input.args[1], bind->key_kind);
  if (!k_act.ok()) {
    return k_act.status();
  }
  out.arg_actions.push_back(std::move(k_act).value());

  if (input.args.size() >= 3) {
    auto d_act = ResolveDirectionArgAction(input.func_name, input.args[2]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 4) {
    auto l_act = ResolveLabelArgAction(input.func_name, input.args[3], *bind);
    if (!l_act.ok()) {
      return l_act.status();
    }
    out.arg_actions.push_back(std::move(l_act).value());
  }

  out.referenced_table_ids = {bind->table_id};
  return out;
}

Status EvalGraphDegreeRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->graph_provider == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_degree: missing GraphQueryProvider");
  }

  const Value idx_val = arg_vecs[0].GetValue(in_idx);
  if (idx_val.IsNull() || idx_val.Type().id != TypeId::TEXT) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph_degree: invalid graph index name");
  }

  GraphDirection dir = GraphDirection::OUT;
  if (arg_vecs.size() >= 3) {
    if (Status st = ExtractDirectionValue("graph_degree",
                                          arg_vecs[2].GetValue(in_idx), &dir);
        !st.ok()) {
      return st;
    }
  }
  std::optional<std::string_view> label;
  Value lbl_val;
  if (arg_vecs.size() >= 4) {
    lbl_val = arg_vecs[3].GetValue(in_idx);
    label = ExtractOptionalLabelValue(lbl_val);
  }

  auto deg_res = ctx->graph_provider->EvalDegree(
      idx_val.GetText(), arg_vecs[1].GetValue(in_idx), dir, label, *ctx);
  if (!deg_res.ok()) {
    return deg_res.status();
  }
  dst->SetValue(out_idx, deg_res.value().has_value()
                             ? Value::MakeInt8(*deg_res.value())
                             : Value::Null(TypeId::INT8));
  return Status::Ok();
}

// Vectorized chunk evaluator for `graph_degree`: delegates constant-index
// batches (the universal SQL case after `ReplaceConst`) to
// `GraphQueryProvider::EvalDegreeChunk` so index pinning, direction/label
// preparation, and output writing run once per chunk with zero `Value` boxing.
Status EvalGraphDegreeChunk(const LogicalType& return_type,
                            const std::vector<Vector>& arg_vecs, bool all_const,
                            size_t count, Vector* out,
                            const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->graph_provider == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_degree: missing GraphQueryProvider");
  }

  const Vector* dir_vec = (arg_vecs.size() >= 3) ? &arg_vecs[2] : nullptr;
  const Vector* label_vec = (arg_vecs.size() >= 4) ? &arg_vecs[3] : nullptr;

  if (all_const) {
    if (arg_vecs[0].IsNull(0) || arg_vecs[0].type().id != TypeId::TEXT) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_degree: invalid graph index name");
    }
    Vector tmp(out->type(), 1);
    Status st = ctx->graph_provider->EvalDegreeChunk(
        arg_vecs[0].GetText(0), arg_vecs[1], dir_vec, label_vec, /*count=*/1u,
        &tmp, *ctx);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  if (count == 0u) {
    out->Reset(0);
    return Status::Ok();
  }

  if (arg_vecs[0].vector_type() == VectorType::CONSTANT) {
    if (arg_vecs[0].IsNull(0) || arg_vecs[0].type().id != TypeId::TEXT) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_degree: invalid graph index name");
    }
    return ctx->graph_provider->EvalDegreeChunk(arg_vecs[0].GetText(0),
                                                arg_vecs[1], dir_vec, label_vec,
                                                count, out, *ctx);
  }

  return RunScalarRowLoop<&EvalGraphDegreeRow>(return_type, arg_vecs, all_const,
                                               count, out, ctx);
}

// -----------------------------------------------------------------------------
// 6. graph_reachable(idx, src_id, dst_id [, max_hops [, dir [, label]]])
//      -> BOOLEAN
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveGraphReachable(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  FunctionBindResult out;
  out.return_type = LogicalType{TypeId::BOOLEAN};
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::ReplaceConst(Value::MakeText(
      FormatQualifiedGraphIndexName(bind->schema_name, bind->index_name))));

  for (size_t idx : {size_t{1}, size_t{2}}) {
    auto k_act = ResolveNodeKeyArgAction(input.func_name, input.args[idx],
                                         bind->key_kind);
    if (!k_act.ok()) {
      return k_act.status();
    }
    out.arg_actions.push_back(std::move(k_act).value());
  }

  if (input.args.size() >= 4) {
    auto h_act = ResolveMaxHopsArgAction(input.func_name, input.args[3]);
    if (!h_act.ok()) {
      return h_act.status();
    }
    out.arg_actions.push_back(std::move(h_act).value());
  }
  if (input.args.size() >= 5) {
    auto d_act = ResolveDirectionArgAction(input.func_name, input.args[4]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 6) {
    auto l_act = ResolveLabelArgAction(input.func_name, input.args[5], *bind);
    if (!l_act.ok()) {
      return l_act.status();
    }
    out.arg_actions.push_back(std::move(l_act).value());
  }

  out.referenced_table_ids = {bind->table_id};
  return out;
}

Status EvalGraphReachableRow(const LogicalType& /*return_type*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->graph_provider == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_reachable: missing GraphQueryProvider");
  }

  const Value idx_val = arg_vecs[0].GetValue(in_idx);
  if (idx_val.IsNull() || idx_val.Type().id != TypeId::TEXT) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph_reachable: invalid graph index name");
  }

  int32_t max_hops = kDefaultGraphMaxHopsArg;
  if (arg_vecs.size() >= 4) {
    auto hops_res =
        ExtractMaxHopsValue("graph_reachable", arg_vecs[3].GetValue(in_idx));
    if (!hops_res.ok()) {
      return hops_res.status();
    }
    max_hops = hops_res.value();
  }

  GraphDirection dir = GraphDirection::OUT;
  if (arg_vecs.size() >= 5) {
    if (Status st = ExtractDirectionValue("graph_reachable",
                                          arg_vecs[4].GetValue(in_idx), &dir);
        !st.ok()) {
      return st;
    }
  }
  std::optional<std::string_view> label;
  Value lbl_val;
  if (arg_vecs.size() >= 6) {
    lbl_val = arg_vecs[5].GetValue(in_idx);
    label = ExtractOptionalLabelValue(lbl_val);
  }

  auto reach_res = ctx->graph_provider->EvalReachable(
      idx_val.GetText(), arg_vecs[1].GetValue(in_idx),
      arg_vecs[2].GetValue(in_idx), max_hops, dir, label, *ctx);
  if (!reach_res.ok()) {
    return reach_res.status();
  }
  dst->SetValue(out_idx, reach_res.value().has_value()
                             ? Value::MakeBool(*reach_res.value())
                             : Value::Null(TypeId::BOOLEAN));
  return Status::Ok();
}

// Vectorized chunk evaluator for `graph_reachable`: hoists statement-scoped
// index pinning, `OperatorMemoryPool` setup, and constant `max_hops`/`dir`/
// `label` validation once per chunk via `GraphQueryProvider::EvalReachableChunk`.
Status EvalGraphReachableChunk(const LogicalType& return_type,
                               const std::vector<Vector>& arg_vecs,
                               bool all_const, size_t count, Vector* out,
                               const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->graph_provider == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_reachable: missing GraphQueryProvider");
  }

  const Vector* max_hops_vec = (arg_vecs.size() >= 4) ? &arg_vecs[3] : nullptr;
  const Vector* dir_vec = (arg_vecs.size() >= 5) ? &arg_vecs[4] : nullptr;
  const Vector* label_vec = (arg_vecs.size() >= 6) ? &arg_vecs[5] : nullptr;

  if (all_const) {
    if (arg_vecs[0].IsNull(0) || arg_vecs[0].type().id != TypeId::TEXT) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_reachable: invalid graph index name");
    }
    Vector tmp(out->type(), 1);
    Status st = ctx->graph_provider->EvalReachableChunk(
        arg_vecs[0].GetText(0), arg_vecs[1], arg_vecs[2], max_hops_vec, dir_vec,
        label_vec, /*count=*/1u, &tmp, *ctx);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  if (count == 0u) {
    out->Reset(0);
    return Status::Ok();
  }

  if (arg_vecs[0].vector_type() == VectorType::CONSTANT) {
    if (arg_vecs[0].IsNull(0) || arg_vecs[0].type().id != TypeId::TEXT) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_reachable: invalid graph index name");
    }
    return ctx->graph_provider->EvalReachableChunk(
        arg_vecs[0].GetText(0), arg_vecs[1], arg_vecs[2], max_hops_vec, dir_vec,
        label_vec, count, out, *ctx);
  }

  return RunScalarRowLoop<&EvalGraphReachableRow>(return_type, arg_vecs,
                                                  all_const, count, out, ctx);
}

// -----------------------------------------------------------------------------
// 7. graph_pagerank(idx [, damping [, max_iters [, tolerance [, weighted]]]])
//      -> (node_id <NodeT>, score FLOAT8)
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveGraphPageRank(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  TableFuncResolveResult out;
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::Keep());

  if (input.args.size() >= 2) {
    auto d_act = ResolveRequiredFloat8ArgAction(input.func_name, "damping",
                                                input.args[1]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 3) {
    auto it_act = ResolveRequiredInt4ArgAction(input.func_name, "max_iters",
                                               input.args[2]);
    if (!it_act.ok()) {
      return it_act.status();
    }
    out.arg_actions.push_back(std::move(it_act).value());
  }
  if (input.args.size() >= 4) {
    auto tol_act = ResolveRequiredFloat8ArgAction(input.func_name, "tolerance",
                                                  input.args[3]);
    if (!tol_act.ok()) {
      return tol_act.status();
    }
    out.arg_actions.push_back(std::move(tol_act).value());
  }
  if (input.args.size() >= 5) {
    auto w_act = ResolveRequiredBoolArgAction(input.func_name, "weighted",
                                              input.args[4]);
    if (!w_act.ok()) {
      return w_act.status();
    }
    out.arg_actions.push_back(std::move(w_act).value());
  }

  const LogicalType node_t = NodeKeySqlType(bind->key_kind);
  out.columns = {
      TableFuncColumn{"node_id", node_t},
      TableFuncColumn{"score", LogicalType{TypeId::FLOAT8}},
  };
  out.referenced_table_ids = {bind->table_id};
  out.bind_data = std::move(bind);
  return out;
}

Result<std::unique_ptr<TableFuncState>> InitGraphPageRank(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto bres = RequireGraphBindData(self.name, bind_data, ctx);
  if (!bres.ok()) {
    return bres.status();
  }

  double damping = kDefaultPageRankDamping;
  if (evaluated_args.size() >= 2) {
    if (evaluated_args[1].IsNull()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_pagerank: damping must not be NULL");
    }
    damping = evaluated_args[1].GetFloat8();
  }

  int32_t max_iters = kDefaultPageRankMaxIters;
  if (evaluated_args.size() >= 3) {
    if (evaluated_args[2].IsNull()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_pagerank: max_iters must not be NULL");
    }
    int64_t raw = 0;
    if (evaluated_args[2].Type().id == TypeId::INT4) {
      raw = static_cast<int64_t>(evaluated_args[2].GetInt4());
    } else if (evaluated_args[2].Type().id == TypeId::INT8) {
      raw = evaluated_args[2].GetInt8();
    } else {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_pagerank: max_iters must be an integer");
    }
    if (raw < 1 ||
        raw > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "graph_pagerank: max_iters {} is out of range",
                            raw);
    }
    max_iters = static_cast<int32_t>(raw);
  }

  double tolerance = kDefaultPageRankTolerance;
  if (evaluated_args.size() >= 4) {
    if (evaluated_args[3].IsNull()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_pagerank: tolerance must not be NULL");
    }
    tolerance = evaluated_args[3].GetFloat8();
  }

  bool weighted = false;
  if (evaluated_args.size() >= 5) {
    if (evaluated_args[4].IsNull()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_pagerank: weighted must not be NULL");
    }
    weighted = evaluated_args[4].GetBool();
  }

  auto st_res = ctx->graph_provider->OpenPageRank(
      *bres.value(), damping, max_iters, tolerance, weighted, *ctx);
  if (!st_res.ok()) {
    return st_res.status();
  }
  return std::unique_ptr<TableFuncState>(std::move(st_res).value());
}

// -----------------------------------------------------------------------------
// 8. graph_wcc(idx) -> (node_id <NodeT>, component_id <NodeT>)
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveGraphWcc(const TableFunction& /*self*/,
                                               const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  TableFuncResolveResult out;
  out.arg_actions = {BoundArgAction::Keep()};

  const LogicalType node_t = NodeKeySqlType(bind->key_kind);
  out.columns = {
      TableFuncColumn{"node_id", node_t},
      TableFuncColumn{"component_id", node_t},
  };
  out.referenced_table_ids = {bind->table_id};
  out.bind_data = std::move(bind);
  return out;
}

Result<std::unique_ptr<TableFuncState>> InitGraphWcc(
    const TableFunction& self, const std::vector<Value>& /*evaluated_args*/,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto bres = RequireGraphBindData(self.name, bind_data, ctx);
  if (!bres.ok()) {
    return bres.status();
  }

  auto st_res = ctx->graph_provider->OpenWcc(*bres.value(), *ctx);
  if (!st_res.ok()) {
    return st_res.status();
  }
  return std::unique_ptr<TableFuncState>(std::move(st_res).value());
}

// -----------------------------------------------------------------------------
// 9. graph_common_neighbors(idx, node_a, node_b [, dir [, label]])
//      -> (node_id <NodeT>)
// -----------------------------------------------------------------------------

Result<TableFuncResolveResult> ResolveGraphCommonNeighbors(
    const TableFunction& /*self*/, const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  TableFuncResolveResult out;
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::Keep());

  for (size_t idx : {size_t{1}, size_t{2}}) {
    auto k_act = ResolveNodeKeyArgAction(input.func_name, input.args[idx],
                                         bind->key_kind);
    if (!k_act.ok()) {
      return k_act.status();
    }
    out.arg_actions.push_back(std::move(k_act).value());
  }

  if (input.args.size() >= 4) {
    auto d_act = ResolveDirectionArgAction(input.func_name, input.args[3]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 5) {
    auto l_act = ResolveLabelArgAction(input.func_name, input.args[4], *bind);
    if (!l_act.ok()) {
      return l_act.status();
    }
    out.arg_actions.push_back(std::move(l_act).value());
  }

  const LogicalType node_t = NodeKeySqlType(bind->key_kind);
  out.columns = {
      TableFuncColumn{"node_id", node_t},
  };
  out.referenced_table_ids = {bind->table_id};
  out.bind_data = std::move(bind);
  return out;
}

Result<std::unique_ptr<TableFuncState>> InitGraphCommonNeighbors(
    const TableFunction& self, const std::vector<Value>& evaluated_args,
    const TableFuncBindData* bind_data,
    const std::vector<LogicalType>& /*output_types*/,
    const FunctionContext* ctx) {
  auto bres = RequireGraphBindData(self.name, bind_data, ctx);
  if (!bres.ok()) {
    return bres.status();
  }

  GraphDirection dir = GraphDirection::OUT;
  if (evaluated_args.size() >= 4) {
    if (Status st = ExtractDirectionValue(self.name, evaluated_args[3], &dir);
        !st.ok()) {
      return st;
    }
  }
  std::optional<std::string_view> label;
  if (evaluated_args.size() >= 5) {
    label = ExtractOptionalLabelValue(evaluated_args[4]);
  }

  auto st_res = ctx->graph_provider->OpenCommonNeighbors(
      *bres.value(), evaluated_args[1], evaluated_args[2], dir, label, *ctx);
  if (!st_res.ok()) {
    return st_res.status();
  }
  return std::unique_ptr<TableFuncState>(std::move(st_res).value());
}

// -----------------------------------------------------------------------------
// 10. graph_jaccard(idx, node_a, node_b [, dir [, label]]) -> FLOAT8
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveGraphJaccard(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  auto bind_res = ResolveGraphIndexArg(input);
  if (!bind_res.ok()) {
    return bind_res.status();
  }
  auto bind = std::move(bind_res).value();

  FunctionBindResult out;
  out.return_type = LogicalType{TypeId::FLOAT8};
  out.arg_actions.reserve(input.args.size());
  out.arg_actions.push_back(BoundArgAction::ReplaceConst(Value::MakeText(
      FormatQualifiedGraphIndexName(bind->schema_name, bind->index_name))));

  for (size_t idx : {size_t{1}, size_t{2}}) {
    auto k_act = ResolveNodeKeyArgAction(input.func_name, input.args[idx],
                                         bind->key_kind);
    if (!k_act.ok()) {
      return k_act.status();
    }
    out.arg_actions.push_back(std::move(k_act).value());
  }

  if (input.args.size() >= 4) {
    auto d_act = ResolveDirectionArgAction(input.func_name, input.args[3]);
    if (!d_act.ok()) {
      return d_act.status();
    }
    out.arg_actions.push_back(std::move(d_act).value());
  }
  if (input.args.size() >= 5) {
    auto l_act = ResolveLabelArgAction(input.func_name, input.args[4], *bind);
    if (!l_act.ok()) {
      return l_act.status();
    }
    out.arg_actions.push_back(std::move(l_act).value());
  }

  out.referenced_table_ids = {bind->table_id};
  return out;
}

Status EvalGraphJaccardRow(const LogicalType& /*return_type*/,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->graph_provider == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_jaccard: missing GraphQueryProvider");
  }

  const Value idx_val = arg_vecs[0].GetValue(in_idx);
  if (idx_val.IsNull() || idx_val.Type().id != TypeId::TEXT) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph_jaccard: invalid graph index name");
  }

  GraphDirection dir = GraphDirection::OUT;
  if (arg_vecs.size() >= 4) {
    if (Status st = ExtractDirectionValue("graph_jaccard",
                                          arg_vecs[3].GetValue(in_idx), &dir);
        !st.ok()) {
      return st;
    }
  }
  std::optional<std::string_view> label;
  Value lbl_val;
  if (arg_vecs.size() >= 5) {
    lbl_val = arg_vecs[4].GetValue(in_idx);
    label = ExtractOptionalLabelValue(lbl_val);
  }

  auto jacc_res = ctx->graph_provider->EvalJaccard(
      idx_val.GetText(), arg_vecs[1].GetValue(in_idx),
      arg_vecs[2].GetValue(in_idx), dir, label, *ctx);
  if (!jacc_res.ok()) {
    return jacc_res.status();
  }
  dst->SetValue(out_idx, jacc_res.value().has_value()
                             ? Value::MakeFloat8(*jacc_res.value())
                             : Value::Null(TypeId::FLOAT8));
  return Status::Ok();
}

// Vectorized chunk evaluator for `graph_jaccard`: hoists statement-scoped
// index pinning, `OperatorMemoryPool` setup, and constant `dir`/`label`
// validation once per chunk via `GraphQueryProvider::EvalJaccardChunk`.
Status EvalGraphJaccardChunk(const LogicalType& return_type,
                             const std::vector<Vector>& arg_vecs,
                             bool all_const, size_t count, Vector* out,
                             const FunctionContext* ctx) {
  if (ctx == nullptr || ctx->graph_provider == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_jaccard: missing GraphQueryProvider");
  }

  const Vector* dir_vec = (arg_vecs.size() >= 4) ? &arg_vecs[3] : nullptr;
  const Vector* label_vec = (arg_vecs.size() >= 5) ? &arg_vecs[4] : nullptr;

  if (all_const) {
    if (arg_vecs[0].IsNull(0) || arg_vecs[0].type().id != TypeId::TEXT) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_jaccard: invalid graph index name");
    }
    Vector tmp(out->type(), 1);
    Status st = ctx->graph_provider->EvalJaccardChunk(
        arg_vecs[0].GetText(0), arg_vecs[1], arg_vecs[2], dir_vec, label_vec,
        /*count=*/1u, &tmp, *ctx);
    if (!st.ok()) {
      return st;
    }
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  if (count == 0u) {
    out->Reset(0);
    return Status::Ok();
  }

  if (arg_vecs[0].vector_type() == VectorType::CONSTANT) {
    if (arg_vecs[0].IsNull(0) || arg_vecs[0].type().id != TypeId::TEXT) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_jaccard: invalid graph index name");
    }
    return ctx->graph_provider->EvalJaccardChunk(
        arg_vecs[0].GetText(0), arg_vecs[1], arg_vecs[2], dir_vec, label_vec,
        count, out, *ctx);
  }

  return RunScalarRowLoop<&EvalGraphJaccardRow>(return_type, arg_vecs,
                                                all_const, count, out, ctx);
}

}  // namespace

void RegisterGraphBuiltins(FunctionRegistry& registry) {
  // --- Table-Valued Traversal Functions (4) ----------------------------------

  registry.RegisterTable(TableFunction{
      .name = "graph_neighbors",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphNeighbors,
      .init = &InitGraphNeighbors,
      .scan = &ScanGraphTableFunc,
  });

  registry.RegisterTable(TableFunction{
      .name = "graph_bfs",
      .aliases = {},
      .min_args = 3,
      .max_args = 5,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphBfs,
      .init = &InitGraphBfs,
      .scan = &ScanGraphTableFunc,
  });

  registry.RegisterTable(TableFunction{
      .name = "graph_shortest_path",
      .aliases = {},
      .min_args = 3,
      .max_args = 6,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphShortestPath,
      .init = &InitGraphShortestPath,
      .scan = &ScanGraphTableFunc,
  });

  registry.RegisterTable(TableFunction{
      .name = "graph_dijkstra",
      .aliases = {},
      .min_args = 3,
      .max_args = 6,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphDijkstra,
      .init = &InitGraphDijkstra,
      .scan = &ScanGraphTableFunc,
  });

  // --- Table-Valued Analytics Functions (3) ----------------------------------

  registry.RegisterTable(TableFunction{
      .name = "graph_pagerank",
      .aliases = {},
      .min_args = 1,
      .max_args = 5,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphPageRank,
      .init = &InitGraphPageRank,
      .scan = &ScanGraphTableFunc,
  });

  registry.RegisterTable(TableFunction{
      .name = "graph_wcc",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphWcc,
      .init = &InitGraphWcc,
      .scan = &ScanGraphTableFunc,
  });

  registry.RegisterTable(TableFunction{
      .name = "graph_common_neighbors",
      .aliases = {},
      .min_args = 3,
      .max_args = 5,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphCommonNeighbors,
      .init = &InitGraphCommonNeighbors,
      .scan = &ScanGraphTableFunc,
  });

  // --- Scalar Traversal & Analytics Functions (3) ----------------------------
  // Marked `STABLE` (never constant-folded in stateless RBO, safe to evaluate
  // once for `all_const` chunks within a fixed MVCC statement) and
  // `is_strict = false` (`label = NULL` matches all edges rather than forcing
  // SQL `NULL`, preserving outer-join null-rejection semantics).

  registry.RegisterScalar(ScalarFunction{
      .name = "graph_degree",
      .explain_name = "graph_degree",
      .aliases = {},
      .min_args = 2,
      .max_args = 4,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphDegree,
      .eval = &EvalGraphDegreeChunk,
      .bind_args_reverse = false,
      .is_internal = false,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "graph_reachable",
      .explain_name = "graph_reachable",
      .aliases = {},
      .min_args = 3,
      .max_args = 6,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphReachable,
      .eval = &EvalGraphReachableChunk,
      .bind_args_reverse = false,
      .is_internal = false,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "graph_jaccard",
      .explain_name = "graph_jaccard",
      .aliases = {},
      .min_args = 3,
      .max_args = 5,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = nullptr,
      .resolve = &ResolveGraphJaccard,
      .eval = &EvalGraphJaccardChunk,
      .bind_args_reverse = false,
      .is_internal = false,
      .is_strict = false,
  });
}

}  // namespace rocksql::function_detail
