#pragma once

// =============================================================================
// execution/functions/builtin_kernels.hpp — Built-In Execution Kernel Bootstrap
// =============================================================================
//
// Attaches all built-in scalar, aggregate, and table-valued execution kernels
// to `FunctionRegistry::MutableInstance()` and installs the `ExpressionExecutor`
// constant-folding callback (`SetDefaultConstEvalFn`) exactly once under a
// thread-safe `std::call_once` barrier.
// =============================================================================

namespace rocksql {

class FunctionRegistry;

namespace execution {

// Idempotent, thread-safe entry point invoked by `Database::Open`,
// `ExpressionExecutor`, aggregate/table/window execution operators, and the
// shared test environment to guarantee every built-in function has its
// execution kernel attached and `DefaultConstEvalFn()` is installed.
void EnsureBuiltinFunctionKernelsRegistered();

}  // namespace execution

namespace exec_function_detail {

void AttachMathKernels(FunctionRegistry& registry);
void AttachStringKernels(FunctionRegistry& registry);
void AttachDateTimeKernels(FunctionRegistry& registry);
void AttachJsonbKernels(FunctionRegistry& registry);
void AttachArrayKernels(FunctionRegistry& registry);
void AttachPgCatalogKernels(FunctionRegistry& registry);
void AttachSequenceKernels(FunctionRegistry& registry);
void AttachAggregateKernels(FunctionRegistry& registry);
void AttachTableKernels(FunctionRegistry& registry);

}  // namespace exec_function_detail

}  // namespace rocksql
