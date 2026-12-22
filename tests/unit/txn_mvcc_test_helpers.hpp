#pragma once

// =============================================================================
// tests/unit/txn_mvcc_test_helpers.hpp — Shared Helpers for MVCC Unit Tests
// =============================================================================
//
// Provides minimal row-key and row-value encoding helpers shared across the
// split `TxnMvccTest` translation units (`txn_mvcc_test.cpp`,
// `txn_mvcc_group_commit_test.cpp`, and `txn_mvcc_pipeline_wal_test.cpp`).
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql::test_helpers {

inline std::string MakeRowKey(uint32_t table_id, int32_t pk) {
  return KeyCodec::EncodeTableLogicalKey(
      table_id, std::vector<Value>{Value::MakeInt4(pk)});
}

inline std::string MakeRowValue(int32_t val) {
  return RowCodec::EncodeLiveRow(1, std::vector<Value>{Value::MakeInt4(val)});
}

}  // namespace rocksql::test_helpers
