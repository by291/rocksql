#pragma once

// =============================================================================
// function/builtins/builtin_registration.hpp — Built-In Category Registrars
// =============================================================================
//
// Private header invoked strictly by `src/function/function_registry.cpp`
// during single-shot `FunctionRegistry::Instance()` construction to register
// every self-contained built-in SQL function module (metadata + type
// resolution + vectorized evaluator).
// =============================================================================

namespace rocksql {

class FunctionRegistry;

namespace function_detail {

void RegisterAggCollectionBuiltins(FunctionRegistry& registry);
void RegisterAggGeometryBuiltins(FunctionRegistry& registry);
void RegisterAggJsonbBuiltins(FunctionRegistry& registry);
void RegisterAggNumericBuiltins(FunctionRegistry& registry);
void RegisterAggOrderedBuiltins(FunctionRegistry& registry);
void RegisterAggSqlJsonBuiltins(FunctionRegistry& registry);
void RegisterAggTimeSeriesBuiltins(FunctionRegistry& registry);
void RegisterArrayFuncsBuiltins(FunctionRegistry& registry);
void RegisterArrayOpsBuiltins(FunctionRegistry& registry);
void RegisterByteaUuidBuiltins(FunctionRegistry& registry);
void RegisterDateTimeBuiltins(FunctionRegistry& registry);
void RegisterDateTimeConstructBuiltins(FunctionRegistry& registry);
void RegisterFullTextBuiltins(FunctionRegistry& registry);
void RegisterGeometryBuiltins(FunctionRegistry& registry);
void RegisterGeometryOpsBuiltins(FunctionRegistry& registry);
void RegisterGraphBuiltins(FunctionRegistry& registry);
void RegisterJsonbBuiltins(FunctionRegistry& registry);
void RegisterJsonbTableBuiltins(FunctionRegistry& registry);
void RegisterJsonPathBuiltins(FunctionRegistry& registry);
void RegisterKvBuiltins(FunctionRegistry& registry);
void RegisterMathBuiltins(FunctionRegistry& registry);
void RegisterPgCatalogBuiltins(FunctionRegistry& registry);
void RegisterSequenceBuiltins(FunctionRegistry& registry);
void RegisterSqlJsonBuiltins(FunctionRegistry& registry);
void RegisterStringBuiltins(FunctionRegistry& registry);
void RegisterStructBuiltins(FunctionRegistry& registry);
void RegisterTableBuiltins(FunctionRegistry& registry);
void RegisterVectorBuiltins(FunctionRegistry& registry);

}  // namespace function_detail
}  // namespace rocksql
