// =============================================================================
// tests/unit/execution_test_env_init.cpp — Execution-Only GTest Environment
// =============================================================================
//
// Registers a lightweight process-wide `::testing::Environment` for the
// `rocksql_execution_tests` binary, which links strictly `rocksql_execution`
// (zero `rocksql_binder`, `rocksql_optimizer`, or `rocksql_server` linkage).
//
// Calling `EnsureBuiltinFunctionKernelsRegistered()` once before
// `RUN_ALL_TESTS()` guarantees that standalone `ctest -R <SingleTest>` runs
// looking up built-in aggregate/table/scalar kernels or `DefaultConstEvalFn()`
// succeed without pulling any `binder/` symbols into the execution test binary.
// =============================================================================

#include <gtest/gtest.h>

#include "execution/functions/builtin_kernels.hpp"

namespace {

class RockSqlExecutionTestEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override {
    rocksql::execution::EnsureBuiltinFunctionKernelsRegistered();
  }
};

// Registered via GoogleTest's global environment hook before `RUN_ALL_TESTS()`.
const ::testing::Environment* const kRockSqlExecutionEnv =
    ::testing::AddGlobalTestEnvironment(
        new RockSqlExecutionTestEnvironment());

}  // namespace
