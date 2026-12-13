// =============================================================================
// tests/unit/execution_test_env_init.cpp — Execution-Only GTest Environment
// =============================================================================
//
// Registers a lightweight process-wide `::testing::Environment` for the
// `rocksql_execution_tests` binary, which links strictly `rocksql_execution`
// (zero `rocksql_binder`, `rocksql_optimizer`, or `rocksql_server` linkage).
//
// Calling `EnsureConstEvalRegistered()` once before `RUN_ALL_TESTS()` ensures
// `DefaultConstEvalFn()` is installed without pulling any `binder/` symbols
// into the execution test binary.
// =============================================================================

#include <gtest/gtest.h>

#include "execution/expression_executor.hpp"

namespace {

class RockSqlExecutionTestEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override { rocksql::execution::EnsureConstEvalRegistered(); }
};

// Registered via GoogleTest's global environment hook before `RUN_ALL_TESTS()`.
const ::testing::Environment* const kRockSqlExecutionEnv =
    ::testing::AddGlobalTestEnvironment(
        new RockSqlExecutionTestEnvironment());

}  // namespace
