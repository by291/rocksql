#pragma once

// =============================================================================
// server/guc_registry.hpp — Table-Driven PostgreSQL GUC Registry
// =============================================================================
//
// Centralizes parsing, validation, formatting, mutability checks, and alias
// dispatch for all 49 supported PostgreSQL configuration descriptors (30
// writable `USERSET`, 12 startup-read-only `POSTMASTER_RO` `55P02`, and 7
// internal-read-only `INTERNAL_RO` `0A000`, plus the `"time zone"` alias for 50
// map keys) inside a single `ankerl::unordered_dense`-indexed descriptor table.
//
// Keeping GUC metadata declarative decouples `Session` from ~700 lines of
// procedural `if/else if` branching and prepares cleanly for future
// `pg_settings` / `current_setting()` / `set_config()` introspection.
// =============================================================================

#include <functional>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "parser/ast.hpp"
#include "server/session_config.hpp"

namespace rocksql {

struct DbConfig;
class Transaction;

// Mutability tier determining PostgreSQL error behavior on `SET`/`RESET`.
enum class GucMutability : uint8_t {
  USERSET = 0,        // Mutable via `SET`, `SET LOCAL`, and `RESET`.
  POSTMASTER_RO = 1,  // Startup-only (`55P02 cant_change_runtime_param`).
  INTERNAL_RO = 2,    // Read-only (`0A000 feature_not_supported`).
  GLOBAL_ADMIN = 3,   // Process-global runtime knob (`SET`/`RESET` apply
                      // immediately across all sessions; `SET LOCAL` rejected
                      // with `55P02`; preserved across `RESET ALL`).
};

// Runtime context passed to `GucRegistry::ExecuteShow` for read-only GUCs
// whose value derives from server startup config or the active transaction.
struct GucShowContext {
  const SessionConfig* config = nullptr;
  const DbConfig* db_config = nullptr;
  const Transaction* active_txn = nullptr;
  bool in_active_txn = false;
  uint32_t resolved_worker_threads = 0;
  uint32_t resolved_olap_max_cores = 0;
  uint64_t live_tiered_patch_compact_rows = 0;
  uint64_t live_tiered_patch_compact_bytes = 0;
  uint64_t live_pax_staging_flush_rows = 0;
  uint64_t live_pax_staging_flush_bytes = 0;
  uint64_t live_pax_staging_flush_interval_ms = 0;
  uint64_t live_pax_compaction_min_segments = 0;
  std::optional<bool> live_pax_enable_ts_codecs;
  std::optional<int64_t> live_cagg_refresh_interval_ms;
};

// Runtime context passed to `GucRegistry::ExecuteSet` (`SET` / `SET LOCAL` /
// `RESET` / `RESET ALL`).
struct GucSetContext {
  SessionConfig* config = nullptr;
  const DbConfig* db_config = nullptr;
  bool in_active_txn = false;

  // Invoked whenever `application_name` changes on `effective()` (including
  // `RESET ALL`) so `SessionActivity` updates `pg_stat_activity` immediately.
  std::function<void(std::string_view)> on_application_name_changed;

  // Invoked whenever `GLOBAL_ADMIN` tiered cold-patch compaction threshold GUCs
  // change via `SET`/`RESET` so `Database` updates live background thresholds.
  std::function<void(uint64_t)> on_tiered_patch_compact_rows_changed;
  std::function<void(uint64_t)> on_tiered_patch_compact_bytes_changed;

  // Invoked whenever `GLOBAL_ADMIN` Stage 2C `APPEND_ONLY` (`USING pax`)
  // staging-flush / compaction threshold GUCs change via `SET`/`RESET`.
  std::function<void(uint64_t)> on_pax_staging_flush_rows_changed;
  std::function<void(uint64_t)> on_pax_staging_flush_bytes_changed;
  std::function<void(uint64_t)> on_pax_staging_flush_interval_ms_changed;
  std::function<void(uint64_t)> on_pax_compaction_min_segments_changed;
  std::function<void(bool)> on_pax_enable_ts_codecs_changed;

  // Invoked whenever `GLOBAL_ADMIN` Stage 3C `rocksql.cagg_refresh_interval_ms`
  // changes via `SET`/`RESET`.
  std::function<void(int64_t)> on_cagg_refresh_interval_ms_changed;
};

// Stateless singleton descriptor registry for all RockSQL GUCs.
class GucRegistry {
 public:
  [[nodiscard]] static const GucRegistry& Instance();

  // Executes `SET [SESSION|LOCAL]`, `RESET <name>`, or `RESET ALL`, returning
  // the PostgreSQL command tag (`"SET"` or `"RESET"`).
  [[nodiscard]] Result<std::string> ExecuteSet(const ast::SetGucStmt& stmt,
                                               const GucSetContext& ctx) const;

  // Executes `SHOW <name>`, returning the formatted display string.
  [[nodiscard]] Result<std::string> ExecuteShow(
      std::string_view name, const GucShowContext& ctx) const;

 private:
  struct Impl;
  GucRegistry();
  ~GucRegistry();

  GucRegistry(const GucRegistry&) = delete;
  GucRegistry& operator=(const GucRegistry&) = delete;

  std::unique_ptr<Impl> impl_;
};

}  // namespace rocksql
