// =============================================================================
// server/database.cpp — Embedded RockSQL Database Lifecycle & Session Factory
// =============================================================================

#include "server/database.hpp"

#include <utility>

#include "catalog/catalog.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {

Database::Database(DbConfig config, std::unique_ptr<RocksEngine> engine,
                   std::unique_ptr<TxnManager> txn_manager,
                   std::unique_ptr<Catalog> catalog) noexcept
    : config_(std::move(config)),
      engine_(std::move(engine)),
      txn_manager_(std::move(txn_manager)),
      catalog_(std::move(catalog)) {}

Database::~Database() = default;

Result<std::unique_ptr<Database>> Database::Open(const DbConfig& config) {
  auto engine_res = RocksEngine::Open(config.data_dir);
  if (!engine_res.ok()) {
    return engine_res.status();
  }
  std::unique_ptr<RocksEngine> engine = std::move(engine_res).value();

  auto txn_manager =
      std::make_unique<TxnManager>(engine.get(), config.sync_wal);
  if (!txn_manager->init_status().ok()) {
    return txn_manager->init_status();
  }

  auto catalog_res = Catalog::Load(engine.get(), config.sync_wal);
  if (!catalog_res.ok()) {
    return catalog_res.status();
  }
  std::unique_ptr<Catalog> catalog = std::move(catalog_res).value();

  return std::unique_ptr<Database>(new Database(
      config, std::move(engine), std::move(txn_manager), std::move(catalog)));
}

std::unique_ptr<Session> Database::CreateSession() {
  return std::make_unique<Session>(this);
}

}  // namespace rocksql
