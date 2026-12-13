// =============================================================================
// function/builtin_function_metadata.cpp — Transitional Aggregate Metadata
// =============================================================================
//
// Transitional metadata-only registrar for built-in SQL aggregates until the
// aggregate builtins are unified into `src/function/builtins/agg_*.cpp`.
// =============================================================================

#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

void RegisterAggregateMetadata(FunctionRegistry& registry) {
  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "count",
      .explain_name = "COUNT",
      .aliases = {},
      .min_args = 0,
      .max_args = 1,
      .allow_star = true,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "sum",
      .explain_name = "SUM",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "avg",
      .explain_name = "AVG",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "min",
      .explain_name = "MIN",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "max",
      .explain_name = "MAX",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "string_agg",
      .explain_name = "STRING_AGG",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .allow_star = false,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "bool_and",
      .explain_name = "BOOL_AND",
      .aliases = {"every"},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "bool_or",
      .explain_name = "BOOL_OR",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "array_agg",
      .explain_name = "ARRAY_AGG",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
  });

  registry.RegisterAggregateMetadata(AggregateFunction{
      .name = "any_value",
      .explain_name = "ANY_VALUE",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
  });
}

}  // namespace

void RegisterBuiltinFunctionMetadata(FunctionRegistry& registry) {
  RegisterAggregateMetadata(registry);
}

}  // namespace rocksql::function_detail
