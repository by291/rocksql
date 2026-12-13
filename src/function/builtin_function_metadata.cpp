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

void RegisterMathMetadata(FunctionRegistry& registry) {
  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "abs",
      .explain_name = "ABS",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "round",
      .explain_name = "round",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "trunc",
      .explain_name = "trunc",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "ceil",
      .explain_name = "ceil",
      .aliases = {"ceiling"},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "floor",
      .explain_name = "floor",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "sign",
      .explain_name = "sign",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "mod",
      .explain_name = "mod",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "power",
      .explain_name = "power",
      .aliases = {"pow"},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "sqrt",
      .explain_name = "sqrt",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "exp",
      .explain_name = "exp",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "ln",
      .explain_name = "ln",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "log10",
      .explain_name = "log10",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "log",
      .explain_name = "log",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "greatest",
      .explain_name = "GREATEST",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "least",
      .explain_name = "LEAST",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "random",
      .explain_name = "random",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
  });
}

void RegisterStringMetadata(FunctionRegistry& registry) {
  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "lower",
      .explain_name = "LOWER",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "upper",
      .explain_name = "UPPER",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "initcap",
      .explain_name = "initcap",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "length",
      .explain_name = "LENGTH",
      .aliases = {"char_length", "character_length"},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "octet_length",
      .explain_name = "octet_length",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "substr",
      .explain_name = "substr",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "substring",
      .explain_name = "substring",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "btrim",
      .explain_name = "btrim",
      .aliases = {"trim"},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "ltrim",
      .explain_name = "ltrim",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "rtrim",
      .explain_name = "rtrim",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "replace",
      .explain_name = "replace",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "split_part",
      .explain_name = "split_part",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "left",
      .explain_name = "left",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "right",
      .explain_name = "right",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "lpad",
      .explain_name = "lpad",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "rpad",
      .explain_name = "rpad",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "repeat",
      .explain_name = "repeat",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "reverse",
      .explain_name = "reverse",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "strpos",
      .explain_name = "strpos",
      .aliases = {"position"},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "concat",
      .explain_name = "concat",
      .aliases = {},
      .min_args = 0,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::STABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "concat_ws",
      .explain_name = "concat_ws",
      .aliases = {},
      .min_args = 1,
      .max_args = kUnlimitedArgs,
      .volatility = FunctionVolatility::STABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "regexp_replace",
      .explain_name = "regexp_replace",
      .aliases = {},
      .min_args = 3,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "get_byte",
      .explain_name = "get_byte",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "set_byte",
      .explain_name = "set_byte",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "encode",
      .explain_name = "encode",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "decode",
      .explain_name = "decode",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "gen_random_uuid",
      .explain_name = "gen_random_uuid",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
  });
}

void RegisterDateTimeMetadata(FunctionRegistry& registry) {
  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "now",
      .explain_name = "now",
      .aliases = {"transaction_timestamp", "current_timestamp"},
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::STABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "statement_timestamp",
      .explain_name = "statement_timestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::STABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "clock_timestamp",
      .explain_name = "clock_timestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "current_date",
      .explain_name = "current_date",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::STABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "localtimestamp",
      .explain_name = "localtimestamp",
      .aliases = {},
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::STABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "timezone",
      .explain_name = "timezone",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "extract",
      .explain_name = "extract",
      .aliases = {"date_part"},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "date_trunc",
      .explain_name = "date_trunc",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::STABLE,
      .is_strict = true,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "age",
      .explain_name = "age",
      .aliases = {},
      .min_args = 1,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "make_date",
      .explain_name = "make_date",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "make_timestamp",
      .explain_name = "make_timestamp",
      .aliases = {},
      .min_args = 6,
      .max_args = 6,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "make_timestamptz",
      .explain_name = "make_timestamptz",
      .aliases = {},
      .min_args = 6,
      .max_args = 7,
      .volatility = FunctionVolatility::STABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "make_interval",
      .explain_name = "make_interval",
      .aliases = {},
      .min_args = 0,
      .max_args = 7,
      .volatility = FunctionVolatility::IMMUTABLE,
  });

  registry.RegisterScalarMetadata(ScalarFunction{
      .name = "to_char",
      .explain_name = "to_char",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::STABLE,
  });
}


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
  RegisterMathMetadata(registry);
  RegisterStringMetadata(registry);
  RegisterDateTimeMetadata(registry);
  RegisterArrayMetadata(registry);
  RegisterAggregateMetadata(registry);
}

}  // namespace rocksql::function_detail
