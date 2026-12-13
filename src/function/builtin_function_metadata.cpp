// =============================================================================
// function/builtin_function_metadata.cpp — Pure Built-In Function Metadata
// =============================================================================
//
// Registers the complete metadata table for all built-in SQL scalar (120),
// aggregate (10), and table-valued (2) functions inside `rocksql_function`.
//
// Layer Isolation:
//   - Depends ONLY on `rocksql_common` and `src/function/` headers.
//   - Contains zero `parser/`, `binder/`, `catalog/`, or `execution/` includes.
//   - Binder callbacks are attached once via `src/binder/functions/`.
//   - Execution kernels are attached once via `src/execution/functions/`.
// =============================================================================

#include <cstddef>
#include <limits>

#include "function/function_registry.hpp"

namespace rocksql::function_detail {

namespace {

constexpr size_t kUnlimitedArgs = std::numeric_limits<size_t>::max();

void RegisterArrayMetadata(FunctionRegistry& registry) {
  // --- Internal constructors & accessors (`is_internal = true`) ---
  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__make_array",
      .explain_name = "ARRAY",
      .aliases = {},
      .min_args = 0,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__row_expr",
      .explain_name = "ROW",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__make_struct",
      .explain_name = "STRUCT",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__struct_field_by_name",
      .explain_name = "struct_field",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__struct_field",
      .explain_name = "struct_field",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__array_subscript",
      .explain_name = "array_subscript",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__array_slice",
      .explain_name = "array_slice",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
      .is_strict = false,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__array_op_any",
      .explain_name = "array_op_any",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "__array_op_all",
      .explain_name = "array_op_all",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_internal = true,
  });

  // --- Public SQL array & struct functions (`is_internal = false`) ---
  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "struct_pack",
      .explain_name = "struct_pack",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_length",
      .explain_name = "array_length",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_upper",
      .explain_name = "array_upper",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_lower",
      .explain_name = "array_lower",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "cardinality",
      .explain_name = "cardinality",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_ndims",
      .explain_name = "array_ndims",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_dims",
      .explain_name = "array_dims",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_to_string",
      .explain_name = "array_to_string",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "string_to_array",
      .explain_name = "string_to_array",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_append",
      .explain_name = "array_append",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_prepend",
      .explain_name = "array_prepend",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_cat",
      .explain_name = "array_cat",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_position",
      .explain_name = "array_position",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_positions",
      .explain_name = "array_positions",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_remove",
      .explain_name = "array_remove",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_replace",
      .explain_name = "array_replace",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_fill",
      .explain_name = "array_fill",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "trim_array",
      .explain_name = "trim_array",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_contains",
      .explain_name = "array_contains",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_contained_by",
      .explain_name = "array_contained_by",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "array_overlap",
      .explain_name = "array_overlap",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });
}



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
  RegisterArrayMetadata(registry);
  RegisterAggregateMetadata(registry);
}

}  // namespace rocksql::function_detail
