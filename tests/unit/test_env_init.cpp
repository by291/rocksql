// =============================================================================
// tests/unit/test_env_init.cpp — Shared GTest Function Registry Environment
// =============================================================================
//
// Registers a lightweight process-wide `::testing::Environment` in the unit
// and integration test binaries so standalone `ctest -R <SingleTest>` runs
// inspecting `FunctionRegistry::Instance()` or invoking `Optimizer` directly
// always have built-in binders, execution kernels, and `DefaultConstEvalFn()`
// attached before test execution begins.
// =============================================================================

#include <gtest/gtest.h>

#include "binder/functions/builtin_binders.hpp"
#include "execution/functions/builtin_kernels.hpp"

namespace {

class RockSqlFunctionTestEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override {
    rocksql::binder::EnsureBuiltinFunctionBindersRegistered();
    rocksql::execution::EnsureBuiltinFunctionKernelsRegistered();
  }
};

// Registered via GoogleTest's global environment hook before `RUN_ALL_TESTS()`.
const ::testing::Environment* const kRockSqlFunctionEnv =
    ::testing::AddGlobalTestEnvironment(new RockSqlFunctionTestEnvironment());

}  // namespace
