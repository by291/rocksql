#pragma once

// =============================================================================
// tests/common/catalog_test_helpers.hpp — Transactional DDL Helpers for Tests
// =============================================================================
//
// Provides thin RAII transactional DDL wrappers around `Catalog::*InTxn(...)`
// + `TxnManager::Commit(txn, catalog)` for unit and integration tests after
// deleted legacy non-transactional `Catalog::Create*/Drop*/Alter*`
// entry points.
//
// Two overload families are provided:
//   1. `(Catalog*, TxnManager*, ...)` — for tests that own a `TxnManager`.
//   2. `(Catalog*, RocksEngine*, ...)` — convenience overload for pure
//      binder/planner/optimizer/stats unit tests that do not instantiate a
//      long-lived `TxnManager`; creates a short-lived `TxnManager` around
//      each DDL call. Never mix both overloads on the same `RocksEngine`.
// =============================================================================

#include <memory>
#include <string_view>
#include <utility>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql::test_helpers {

// Executes `fn(Transaction*)` inside a `READ_COMMITTED` `READ_WRITE`
// transaction, committing via `TxnManager::Commit(txn.get(), catalog)` (or
// aborting on any failure).
template <typename Fn>
auto RunDdlTxn(Catalog* catalog, TxnManager* txn_mgr, Fn&& fn)
    -> decltype(fn(static_cast<Transaction*>(nullptr))) {
  using Ret = decltype(fn(static_cast<Transaction*>(nullptr)));

  if (catalog == nullptr || txn_mgr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "test_helpers::RunDdlTxn null catalog or txn_mgr");
  }

  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "test_helpers::RunDdlTxn failed to begin transaction");
  }

  Ret res = fn(txn.get());

  if (!res.ok()) {
    txn_mgr->Abort(txn.get());
    return res;
  }

  if (Status stmt_st = txn->CommitStatement(); !stmt_st.ok()) {
    txn_mgr->Abort(txn.get());
    return stmt_st;
  }

  if (Status commit_st = txn_mgr->Commit(txn.get(), catalog); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

  return res;
}

template <typename Fn>
auto RunDdlTxn(Catalog* catalog, RocksEngine* engine, Fn&& fn)
    -> decltype(fn(static_cast<Transaction*>(nullptr))) {
  if (engine == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "test_helpers::RunDdlTxn null engine");
  }
  TxnManager tmp_mgr(engine, /*sync_wal=*/false);
  return RunDdlTxn(catalog, &tmp_mgr, std::forward<Fn>(fn));
}

// --- Table DDL ---------------------------------------------------------------

inline Result<std::shared_ptr<const TableCatalogEntry>> TestCreateTable(
    Catalog* catalog, TxnManager* txn_mgr, const CreateTableRequest& req) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->CreateTableInTxn(req, txn);
  });
}

inline Result<std::shared_ptr<const TableCatalogEntry>> TestCreateTable(
    Catalog* catalog, RocksEngine* engine, const CreateTableRequest& req) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->CreateTableInTxn(req, txn);
  });
}

inline Status TestDropTable(Catalog* catalog, TxnManager* txn_mgr,
                            std::string_view schema, std::string_view name,
                            bool if_exists = false) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->DropTableInTxn(schema, name, if_exists, txn);
  });
}

inline Status TestDropTable(Catalog* catalog, RocksEngine* engine,
                            std::string_view schema, std::string_view name,
                            bool if_exists = false) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->DropTableInTxn(schema, name, if_exists, txn);
  });
}

// --- Index DDL ---------------------------------------------------------------

inline Result<IndexCatalogEntry> TestCreateIndex(
    Catalog* catalog, TxnManager* txn_mgr, const CreateIndexRequest& req,
    SessionActivity* activity = nullptr) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->CreateIndexInTxn(req, txn, activity);
  });
}

inline Result<IndexCatalogEntry> TestCreateIndex(
    Catalog* catalog, RocksEngine* engine, const CreateIndexRequest& req,
    SessionActivity* activity = nullptr) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->CreateIndexInTxn(req, txn, activity);
  });
}

inline Status TestDropIndex(Catalog* catalog, TxnManager* txn_mgr,
                            std::string_view schema,
                            std::string_view index_name,
                            bool if_exists = false) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->DropIndexInTxn(schema, index_name, if_exists, txn);
  });
}

inline Status TestDropIndex(Catalog* catalog, RocksEngine* engine,
                            std::string_view schema,
                            std::string_view index_name,
                            bool if_exists = false) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->DropIndexInTxn(schema, index_name, if_exists, txn);
  });
}

// --- Sequence DDL ------------------------------------------------------------

inline Result<SequenceCatalogEntry> TestCreateSequence(
    Catalog* catalog, TxnManager* txn_mgr, const CreateSequenceRequest& req) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->CreateSequenceInTxn(req, txn);
  });
}

inline Result<SequenceCatalogEntry> TestCreateSequence(
    Catalog* catalog, RocksEngine* engine, const CreateSequenceRequest& req) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->CreateSequenceInTxn(req, txn);
  });
}

inline Status TestAlterSequence(Catalog* catalog, TxnManager* txn_mgr,
                                const AlterSequenceRequest& req) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->AlterSequenceInTxn(req, txn);
  });
}

inline Status TestAlterSequence(Catalog* catalog, RocksEngine* engine,
                                const AlterSequenceRequest& req) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->AlterSequenceInTxn(req, txn);
  });
}

inline Status TestDropSequence(Catalog* catalog, TxnManager* txn_mgr,
                               std::string_view schema,
                               std::string_view seq_name,
                               bool if_exists = false) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->DropSequenceInTxn(schema, seq_name, if_exists, txn);
  });
}

inline Status TestDropSequence(Catalog* catalog, RocksEngine* engine,
                               std::string_view schema,
                               std::string_view seq_name,
                               bool if_exists = false) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->DropSequenceInTxn(schema, seq_name, if_exists, txn);
  });
}

// --- Schema / View / Type / Extended Stats DDL -------------------------------

inline Result<SchemaCatalogEntry> TestCreateSchema(Catalog* catalog,
                                                   TxnManager* txn_mgr,
                                                   std::string_view schema_name,
                                                   bool if_not_exists = false) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->CreateSchemaInTxn(schema_name, if_not_exists, txn);
  });
}

inline Result<SchemaCatalogEntry> TestCreateSchema(Catalog* catalog,
                                                   RocksEngine* engine,
                                                   std::string_view schema_name,
                                                   bool if_not_exists = false) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->CreateSchemaInTxn(schema_name, if_not_exists, txn);
  });
}

inline Status TestDropSchema(Catalog* catalog, TxnManager* txn_mgr,
                             std::string_view schema_name,
                             bool if_exists = false) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->DropSchemaInTxn(schema_name, if_exists, txn);
  });
}

inline Result<std::shared_ptr<const ViewCatalogEntry>> TestCreateView(
    Catalog* catalog, TxnManager* txn_mgr, const CreateViewRequest& req) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->CreateViewInTxn(req, txn);
  });
}

inline Result<std::shared_ptr<const ViewCatalogEntry>> TestCreateView(
    Catalog* catalog, RocksEngine* engine, const CreateViewRequest& req) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->CreateViewInTxn(req, txn);
  });
}

inline Status TestDropView(Catalog* catalog, TxnManager* txn_mgr,
                           std::string_view schema, std::string_view view_name,
                           bool if_exists = false) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->DropViewInTxn(schema, view_name, if_exists, txn);
  });
}

inline Result<std::shared_ptr<const CompositeTypeEntry>>
TestCreateCompositeType(Catalog* catalog, TxnManager* txn_mgr,
                        const CreateCompositeTypeRequest& req) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->CreateCompositeTypeInTxn(req, txn);
  });
}

inline Result<std::shared_ptr<const CompositeTypeEntry>>
TestCreateCompositeType(Catalog* catalog, RocksEngine* engine,
                        const CreateCompositeTypeRequest& req) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->CreateCompositeTypeInTxn(req, txn);
  });
}

inline Result<uint32_t> TestCreateExtendedStat(
    Catalog* catalog, TxnManager* txn_mgr,
    const CreateExtendedStatRequest& req) {
  return RunDdlTxn(catalog, txn_mgr, [&](Transaction* txn) {
    return catalog->CreateExtendedStatInTxn(req, txn);
  });
}

inline Result<uint32_t> TestCreateExtendedStat(
    Catalog* catalog, RocksEngine* engine,
    const CreateExtendedStatRequest& req) {
  return RunDdlTxn(catalog, engine, [&](Transaction* txn) {
    return catalog->CreateExtendedStatInTxn(req, txn);
  });
}

}  // namespace rocksql::test_helpers
