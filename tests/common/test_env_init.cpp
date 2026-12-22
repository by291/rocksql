// =============================================================================
// tests/common/test_env_init.cpp — Shared GTest Constant-Eval Environment
// =============================================================================
//
// Registers a lightweight process-wide `::testing::Environment` in the unit
// and integration test binaries so standalone `ctest -R <SingleTest>` runs
// invoking `Optimizer` directly always have `DefaultConstEvalFn()` installed
// before test execution begins (`FunctionRegistry::Instance()` itself is
// single-shot self-initializing and immutable).
// =============================================================================

#include <gtest/gtest.h>

#include "execution/expression_executor.hpp"

namespace {

class RockSqlFunctionTestEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override { rocksql::execution::EnsureConstEvalRegistered(); }
};

// Registered via GoogleTest's global environment hook before `RUN_ALL_TESTS()`.
const ::testing::Environment* const kRockSqlFunctionEnv =
    ::testing::AddGlobalTestEnvironment(new RockSqlFunctionTestEnvironment());

}  // namespace
