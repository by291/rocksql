#pragma once

// =============================================================================
// common/config.hpp — Engine & Server Configuration
// =============================================================================
//
// Centralizes the runtime knobs passed into `Database::Open` and `PgServer`
// (populated either programmatically in embedded tests or from `rocksql-server`
// CLI flags `--data-dir`, `--host`, `--port`, and `--sync-wal`).
// =============================================================================

#include <cstdint>
#include <string>

namespace rocksql {

struct DbConfig {
  // Filesystem directory holding the single RocksDB instance (`cf_meta` +
  // `cf_data`).
  std::string data_dir = "./rocksql_data";

  // Controls RocksDB `WriteOptions::sync` on transaction & catalog commits.
  // True enforces strict fsync durability per commit; tests/benchmarks may set
  // false for higher throughput while still keeping WAL enabled.
  bool sync_wal = true;

  // Bind address and port for the PostgreSQL v3 wire TCP listener.
  // Defaults to 15432 to avoid colliding with a local PostgreSQL on 5432.
  std::string host = "127.0.0.1";
  uint16_t port = 15432;

  // Background MVCC garbage-collection sweep interval in milliseconds.
  // Defaults to 30 seconds; set to 0 to disable the background GC thread (e.g.
  // for deterministic unit tests invoking `Database::RunVacuum()` manually).
  uint64_t gc_interval_ms = 30000;
};

}  // namespace rocksql
