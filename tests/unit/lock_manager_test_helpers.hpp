#pragma once

// =============================================================================
// tests/unit/lock_manager_test_helpers.hpp — Shared LockManager Test Helpers
// =============================================================================
//
// Provides the minimal row-key encoding helper shared across the split
// `LockManagerTest` translation units (`lock_manager_test.cpp` and
// `lock_manager_fastpath_escalation_test.cpp`).
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "storage/key_codec.hpp"

namespace rocksql::test_helpers {

inline std::string MakeRowKey(uint32_t table_id, int32_t pk) {
  return KeyCodec::EncodeTableLogicalKey(
      table_id, std::vector<Value>{Value::MakeInt4(pk)});
}

}  // namespace rocksql::test_helpers
