#pragma once

// =============================================================================
// tests/unit/columnar_manager_test_helpers.hpp — Shared Columnar Manager Helpers
// =============================================================================
//
// Provides temp-dir lifecycle, catalog/replica setup, MVCC row mutation, and
// `ColumnarScanSession` draining helpers shared across the split
// `ColumnarManagerTest` translation units (`columnar_manager_test.cpp`,
// `columnar_replica_residency_test.cpp`, and `columnar_scan_session_test.cpp`).
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "columnar/columnar_replica.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/scan_predicate.hpp"
#include "tests/common/test_temp_dir.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql::test_helpers {

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::string& prefix) : dir_(prefix) {
    EXPECT_TRUE(dir_.CreateDir());
  }

  [[nodiscard]] std::string Dir() const { return dir_.string(); }

  [[nodiscard]] std::string File(const std::string& name) const {
    return (dir_.path() / name).string();
  }

 private:
  test::ScopedTempDir dir_;
};

// Helper creating a `PushedColumnPredicate` with validated MemComparable bounds.
inline PushedColumnPredicate MakePred(uint32_t col_idx, uint32_t col_id,
                                      const LogicalType& col_type,
                                      ScanPredOp op, Value lo = Value::Null(),
                                      Value hi = Value::Null(),
                                      std::vector<Value> in_vals = {}) {
  PushedColumnPredicate pred;
  pred.col_idx = col_idx;
  pred.col_id = col_id;
  pred.op = op;
  pred.literal = std::move(lo);
  pred.literal_hi = std::move(hi);
  pred.in_values = std::move(in_vals);
  const Status st = PopulatePushedPredicateEncodings(col_type, &pred);
  EXPECT_TRUE(st.ok()) << st.message();
  return pred;
}

// Helper constructing a `ColumnDef` cleanly (non-aggregate struct).
inline ColumnDef MakeCol(uint32_t col_id, std::string name, LogicalType type,
                         bool nullable = true,
                         std::optional<Value> missing_default = std::nullopt) {
  ColumnDef c;
  c.col_id = col_id;
  c.name = std::move(name);
  c.type = std::move(type);
  c.nullable = nullable;
  c.missing_default_value = std::move(missing_default);
  return c;
}

// Helper creating a table in `Catalog` with a `READY` columnar replica
// committed through `TxnManager::Commit`.
inline std::shared_ptr<const TableCatalogEntry> CreateTableWithReplicaInCatalog(
    Catalog* catalog, TxnManager* txn_mgr, const std::string& table_name,
    std::vector<ColumnDef> cols, std::vector<std::string> pk_col_names,
    uint32_t rg_rows = 65536,
    ColumnarCompression compression = ColumnarCompression::ZSTD) {
  auto txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
  CreateTableRequest req;
  req.schema_name = "public";
  req.table_name = table_name;
  req.columns = std::move(cols);
  req.pk_column_names = std::move(pk_col_names);
  auto tbl_res = catalog->CreateTableInTxn(req, txn.get());
  EXPECT_TRUE(tbl_res.ok()) << tbl_res.status().message();

  auto rid_res = catalog->AllocateSidecarArtifactId();
  EXPECT_TRUE(rid_res.ok()) << rid_res.status().message();

  auto updated = std::make_shared<TableCatalogEntry>(*tbl_res.value());
  updated->columnar_mode = ColumnarStorageMode::REPLICA;
  updated->columnar_options = ColumnarStorageOptions{
      .row_group_target_rows = rg_rows,
      .compression = compression,
  };
  updated->columnar_replica = ColumnarReplicaRuntime{
      .replica_id = rid_res.value(),
      .state = ColumnarReplicaState::READY,
  };
  TableOverlayMutationFlags flags;
  flags.replica_only = true;
  // Unit tests calling this helper explicitly exercise `OnReplicaCommitted()`
  // or `ActivatePrebuiltReplica()` directly at deterministic points after
  // staging initial data.
  flags.prebuilt_columnar_replica_activated = true;
  EXPECT_TRUE(catalog->StageTableMutationInTxn(txn.get(), updated, flags).ok());
  EXPECT_TRUE(txn_mgr->Commit(txn.get(), catalog).ok());

  auto loaded = catalog->GetTableById(updated->table_id);
  EXPECT_TRUE(loaded.ok());
  return loaded.value();
}

// Helper inserting/updating a single row via `TxnManager` into `cf_data`.
inline uint64_t CommitRowPut(TxnManager* txn_mgr,
                             const TableCatalogEntry& table,
                             const std::vector<Value>& pk_vals,
                             const std::vector<Value>& row_vals) {
  auto txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
  const std::string key =
      KeyCodec::EncodeTableLogicalKey(table.effective_storage_id(), pk_vals);
  const std::string val =
      RowCodec::EncodeLiveRow(table.schema_version, row_vals);
  EXPECT_TRUE(txn->BufferPut(key, val, WriteIntent::UPDATE_OR_DELETE).ok());
  EXPECT_TRUE(txn->CommitStatement().ok());
  EXPECT_TRUE(txn_mgr->Commit(txn.get()).ok());
  return txn_mgr->CurrentTimestamp();
}

// Helper deleting a single row via `TxnManager` from `cf_data`.
inline uint64_t CommitRowDelete(TxnManager* txn_mgr,
                                const TableCatalogEntry& table,
                                const std::vector<Value>& pk_vals) {
  auto txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE);
  const std::string key =
      KeyCodec::EncodeTableLogicalKey(table.effective_storage_id(), pk_vals);
  EXPECT_TRUE(txn->BufferDelete(key).ok());
  EXPECT_TRUE(txn->CommitStatement().ok());
  EXPECT_TRUE(txn_mgr->Commit(txn.get()).ok());
  return txn_mgr->CurrentTimestamp();
}

// Drains a `ColumnarScanSession` completely on worker 0 and collects rows.
inline std::vector<std::vector<Value>> DrainColumnarSession(
    ColumnarScanSession* session) {
  EXPECT_TRUE(session->OpenWorker(0, 1).ok());
  std::vector<std::vector<Value>> rows;
  DataChunk chunk;
  for (;;) {
    const Status st = session->NextChunk(0, &chunk);
    EXPECT_TRUE(st.ok()) << st.message();
    if (chunk.size() == 0) {
      break;
    }
    for (size_t r = 0; r < chunk.size(); ++r) {
      std::vector<Value> row;
      row.reserve(chunk.column_count());
      for (size_t c = 0; c < chunk.column_count(); ++c) {
        row.push_back(chunk.data(c).GetValue(r));
      }
      rows.push_back(std::move(row));
    }
  }
  session->CloseWorker(0);
  return rows;
}

}  // namespace rocksql::test_helpers
