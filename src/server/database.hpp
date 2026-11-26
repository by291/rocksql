#pragma once

// =============================================================================
// server/database.hpp — Embedded RockSQL Database Instance
// =============================================================================
//
// Owns the storage engine (`RocksEngine`), MVCC transaction manager
// (`TxnManager`), and persistent schema catalog (`Catalog`) for a single
// RockSQL instance, and vends concurrent `Session` handles.
//
// Member Destruction Order Invariant:
//   `Catalog` and `TxnManager` store non-owning `RocksEngine*` pointers, so
//   `engine_` MUST be declared first to guarantee it is destroyed last.
// =============================================================================

#include <memory>

#include "common/config.hpp"
#include "common/status.hpp"

namespace rocksql {

class Catalog;
class RocksEngine;
class Session;
class TxnManager;

class Database {
 public:
  ~Database();

  Database(const Database&) = delete;
  Database& operator=(const Database&) = delete;
  Database(Database&&) = delete;
  Database& operator=(Database&&) = delete;

  // Opens (or initializes) a RockSQL database at `config.data_dir`, recovering
  // `TxnManager`'s `global_ts_` and loading `Catalog` from `cf_meta`.
  [[nodiscard]] static Result<std::unique_ptr<Database>> Open(
      const DbConfig& config);

  // Creates an independent SQL execution session bound to this database.
  // Safe to call concurrently from multiple threads (e.g. one per PG client).
  [[nodiscard]] std::unique_ptr<Session> CreateSession();

  [[nodiscard]] RocksEngine* engine() const noexcept { return engine_.get(); }
  [[nodiscard]] TxnManager* txn_manager() const noexcept {
    return txn_manager_.get();
  }
  [[nodiscard]] Catalog* catalog() const noexcept { return catalog_.get(); }
  [[nodiscard]] const DbConfig& config() const noexcept { return config_; }

 private:
  Database(DbConfig config, std::unique_ptr<RocksEngine> engine,
           std::unique_ptr<TxnManager> txn_manager,
           std::unique_ptr<Catalog> catalog) noexcept;

  DbConfig config_;

  // Declaration order ensures `catalog_` and `txn_manager_` are destroyed
  // before `engine_`.
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<TxnManager> txn_manager_;
  std::unique_ptr<Catalog> catalog_;
};

}  // namespace rocksql
