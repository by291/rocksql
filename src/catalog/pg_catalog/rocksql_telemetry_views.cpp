// =============================================================================
// catalog/pg_catalog/rocksql_telemetry_views.cpp — Runtime & Telemetry Views
// =============================================================================
//
// Defines live runtime-observability, lock/session, extended-statistics, and
// `rocksql_*` engine telemetry virtual relations synthesized on demand from
// `Catalog::session_registry()`, `Catalog::lock_manager()`,
// `Catalog::ssi_manager()`, `Catalog::GetTableStats()`, and
// `Catalog::telemetry_provider()`:
//
//   - `pg_stat_activity`          — live session states, timestamps, XIDs, SQL
//   - `pg_locks`                  — live row-level locks & SSI `SIReadLock`s
//   - `pg_statistic_ext`          — extended statistics definitions
//   - `pg_stats_ext`              — formatted extended statistics summaries
//   - `rocksql_memory_pools`      — memory pool tier usage & elastic cache
//   - `rocksql_storage_stats`     — RocksDB cache, WBM, compaction, GC marks
//   - `rocksql_spill_stats`       — spill block, disk quota, rate-limit stats
//   - `rocksql_scheduler_stats`   — MLFQ scheduler cores, queues, demotions
//   - `rocksql_columnar_replicas` — per-table native PAX columnar replica stats
//   - `rocksql_vector_indexes`    — per-index HNSW vector index telemetry
//   - `rocksql_text_indexes`      — per-index BM25/Trigram text index telemetry
//   - `rocksql_notify_stats`      — LISTEN / NOTIFY pub/sub broker telemetry
//   - `rocksql_copy_stats`        — live & cumulative COPY telemetry
//   - `rocksql_log_stats`         — structured logging configuration & counters
//   - `rocksql_flight_recorder`   — lock-free in-memory Flight Recorder events
// =============================================================================

#include "catalog/pg_catalog/pg_catalog_live_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/obs/engine_telemetry.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"

namespace rocksql::pg_catalog_detail {
namespace {

// =============================================================================
// 4. pg_stat_activity
// =============================================================================

const VirtualColumnDef kPgStatActivityCols[] = {
    {"datid", LogicalType{TypeId::INT8}},
    {"datname", LogicalType{TypeId::TEXT}},
    {"pid", LogicalType{TypeId::INT4}},
    {"usename", LogicalType{TypeId::TEXT}},
    {"application_name", LogicalType{TypeId::TEXT}},
    {"client_addr", LogicalType{TypeId::TEXT}},
    {"backend_start", LogicalType{TypeId::TIMESTAMP}},
    {"xact_start", LogicalType{TypeId::TIMESTAMP}},
    {"query_start", LogicalType{TypeId::TIMESTAMP}},
    {"state_change", LogicalType{TypeId::TIMESTAMP}},
    {"state", LogicalType{TypeId::TEXT}},
    {"backend_xid", LogicalType{TypeId::INT8}},
    {"query", LogicalType{TypeId::TEXT}},
    {"wait_event_type", LogicalType{TypeId::TEXT}},
    {"wait_event", LogicalType{TypeId::TEXT}},
    {"workload_tier", LogicalType{TypeId::TEXT}},
    {"backend_xmin", LogicalType{TypeId::INT8}},
};

double EstimatePgStatActivityRows(const CatalogView& catalog) noexcept {
  if (!catalog || catalog.session_registry() == nullptr) {
    return 1.0;
  }
  return std::max(1.0,
                  static_cast<double>(catalog.session_registry()->Count()));
}

std::vector<std::vector<Value>> MaterializePgStatActivity(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.session_registry() == nullptr) {
    return rows;
  }

  // `SessionRegistry::Snapshot()` copies each `SessionActivity` outside
  // `SessionRegistry::mu_` and returns rows deterministically sorted by `pid`.
  const std::vector<SessionActivitySnapshot> snapshots =
      catalog.session_registry()->Snapshot();
  rows.reserve(snapshots.size());

  for (const SessionActivitySnapshot& snap : snapshots) {
    const std::vector<Value> full_row = {
        Value::MakeInt8(16384),
        Value::MakeText(snap.database),
        Value::MakeInt4(static_cast<int32_t>(snap.pid)),
        Value::MakeText(snap.user),
        Value::MakeText(snap.application_name),
        snap.client_addr.empty() ? Value::Null(LogicalType{TypeId::TEXT})
                                 : Value::MakeText(snap.client_addr),
        Value::MakeTimestamp(snap.backend_start_pg_usecs),
        snap.xact_start_pg_usecs.has_value()
            ? Value::MakeTimestamp(*snap.xact_start_pg_usecs)
            : Value::Null(LogicalType{TypeId::TIMESTAMP}),
        snap.query_start_pg_usecs.has_value()
            ? Value::MakeTimestamp(*snap.query_start_pg_usecs)
            : Value::Null(LogicalType{TypeId::TIMESTAMP}),
        Value::MakeTimestamp(snap.state_change_pg_usecs),
        Value::MakeText(snap.state),
        snap.backend_xid.has_value() ? Value::MakeInt8(*snap.backend_xid)
                                     : Value::Null(LogicalType{TypeId::INT8}),
        Value::MakeText(snap.query),
        snap.wait_event_type.has_value()
            ? Value::MakeText(*snap.wait_event_type)
            : Value::Null(LogicalType{TypeId::TEXT}),
        snap.wait_event.has_value() ? Value::MakeText(*snap.wait_event)
                                    : Value::Null(LogicalType{TypeId::TEXT}),
        snap.workload_tier.has_value() ? Value::MakeText(*snap.workload_tier)
                                       : Value::Null(LogicalType{TypeId::TEXT}),
        snap.backend_xmin.has_value() ? Value::MakeInt8(*snap.backend_xmin)
                                      : Value::Null(LogicalType{TypeId::INT8}),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }

  return rows;
}

// =============================================================================
// 5. pg_locks
// =============================================================================

const VirtualColumnDef kPgLocksCols[] = {
    {"locktype", LogicalType{TypeId::TEXT}},
    {"database", LogicalType{TypeId::INT8}},
    {"relation", LogicalType{TypeId::INT8}},
    {"transactionid", LogicalType{TypeId::INT8}},
    {"pid", LogicalType{TypeId::INT4}},
    {"mode", LogicalType{TypeId::TEXT}},
    {"granted", LogicalType{TypeId::BOOLEAN}},
    {"waitstart", LogicalType{TypeId::TIMESTAMP}},
};

double EstimatePgLocksRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }

  size_t total = 0;
  if (catalog.lock_manager() != nullptr) {
    total += catalog.lock_manager()->Snapshot().size();
  }
  if (catalog.ssi_manager() != nullptr) {
    total += catalog.ssi_manager()->Snapshot().size();
  }
  return std::max(1.0, static_cast<double>(total));
}

std::vector<std::vector<Value>> MaterializePgLocks(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  // Capture `LockManager` and `SsiManager` snapshots independently so neither
  // manager's internal mutex is ever nested with the other or with `Catalog`.
  std::vector<LockSnapshotEntry> lock_snapshots;
  if (catalog.lock_manager() != nullptr) {
    lock_snapshots = catalog.lock_manager()->Snapshot();
  }

  std::vector<SsiLockSnapshotEntry> ssi_snapshots;
  if (catalog.ssi_manager() != nullptr) {
    ssi_snapshots = catalog.ssi_manager()->Snapshot();
  }

  rows.reserve(lock_snapshots.size() + ssi_snapshots.size());

  for (const LockSnapshotEntry& entry : lock_snapshots) {
    // Align `relation` with `pg_class.oid` (`PgTableOid(table_id)` = 16384 +
    // table_id) and `database` with `pg_stat_activity.datid` (`16384`) so
    // `pg_locks` joins directly with `pg_class` and `pg_stat_activity`.
    //
    // Table-level (`RELATION`) and index-name (`OBJECT`) MDL entries render
    // PostgreSQL's `AccessShareLock` / `AccessExclusiveLock` mode names and
    // emit SQL `NULL` for `relation` when `table_id == 0` (e.g., an object
    // being created or dropped before/after OID lookup).
    const char* locktype = "tuple";
    switch (entry.kind) {
      case LockResourceKind::TUPLE:
        locktype = "tuple";
        break;
      case LockResourceKind::RELATION:
        locktype = "relation";
        break;
      case LockResourceKind::OBJECT:
        locktype = "object";
        break;
    }

    const bool is_mdl = (entry.kind != LockResourceKind::TUPLE);
    Value relation_val = (!is_mdl || entry.table_id != 0)
                             ? Value::MakeInt8(PgTableOid(entry.table_id))
                             : Value::Null(LogicalType{TypeId::INT8});

    const char* mode_str = "AccessShareLock";
    if (!is_mdl) {
      mode_str = (entry.mode == RowLockMode::EXCLUSIVE) ? "ExclusiveLock"
                                                        : "ShareLock";
    } else {
      switch (entry.mode) {
        case RowLockMode::ACCESS_SHARE:
          mode_str = "AccessShareLock";
          break;
        case RowLockMode::ROW_EXCLUSIVE:
          mode_str = "RowExclusiveLock";
          break;
        case RowLockMode::SHARE_UPDATE_EXCLUSIVE:
          mode_str = "ShareUpdateExclusiveLock";
          break;
        case RowLockMode::SHARE_LOCK:
          mode_str = "ShareLock";
          break;
        case RowLockMode::SHARE_ROW_EXCLUSIVE:
          mode_str = "ShareRowExclusiveLock";
          break;
        case RowLockMode::ACCESS_EXCLUSIVE:
          mode_str = "AccessExclusiveLock";
          break;
      }
    }

    const std::vector<Value> full_row = {
        Value::MakeText(locktype),
        Value::MakeInt8(16384),
        std::move(relation_val),
        Value::MakeInt8(static_cast<int64_t>(entry.txn_id)),
        entry.session_pid != 0
            ? Value::MakeInt4(static_cast<int32_t>(entry.session_pid))
            : Value::Null(LogicalType{TypeId::INT4}),
        Value::MakeText(mode_str),
        Value::MakeBool(entry.granted),
        entry.wait_start_pg_usecs.has_value()
            ? Value::MakeTimestamp(*entry.wait_start_pg_usecs)
            : Value::Null(LogicalType{TypeId::TIMESTAMP}),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }

  for (const SsiLockSnapshotEntry& entry : ssi_snapshots) {
    // Project active and post-commit-retained SSI predicate locks (`mode =
    // 'SIReadLock'`, `granted = true`). Post-commit retained records have
    // `session_pid == 0`, rendered as SQL `NULL`.
    const std::vector<Value> full_row = {
        Value::MakeText(entry.is_tuple_granularity ? "tuple" : "relation"),
        Value::MakeInt8(16384),
        Value::MakeInt8(PgTableOid(entry.table_id)),
        Value::MakeInt8(static_cast<int64_t>(entry.txn_id)),
        entry.session_pid != 0
            ? Value::MakeInt4(static_cast<int32_t>(entry.session_pid))
            : Value::Null(LogicalType{TypeId::INT4}),
        Value::MakeText("SIReadLock"),
        Value::MakeBool(true),
        Value::Null(LogicalType{TypeId::TIMESTAMP}),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }

  return rows;
}

// =============================================================================
// 9. pg_statistic_ext & pg_stats_ext (live multi-column extended statistics)
// =============================================================================

const VirtualColumnDef kPgStatisticExtCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"stxrelid", LogicalType{TypeId::INT8}},
    {"stxname", LogicalType{TypeId::TEXT}},
    {"stxnamespace", LogicalType{TypeId::INT8}},
    {"stxowner", LogicalType{TypeId::INT8}},
    {"stxstattarget", LogicalType{TypeId::INT4}},
    {"stxkind", LogicalType{TypeId::TEXT}},
    {"stxkeys", LogicalType{TypeId::TEXT}},
};

const VirtualColumnDef kPgStatsExtCols[] = {
    {"schemaname", LogicalType{TypeId::TEXT}},
    {"tablename", LogicalType{TypeId::TEXT}},
    {"statistics_schemaname", LogicalType{TypeId::TEXT}},
    {"statistics_name", LogicalType{TypeId::TEXT}},
    {"attnames", LogicalType{TypeId::TEXT}},
    {"kinds", LogicalType{TypeId::TEXT}},
    {"n_distinct", LogicalType{TypeId::TEXT}},
    {"dependencies", LogicalType{TypeId::TEXT}},
    {"most_common_vals", LogicalType{TypeId::TEXT}},
    {"most_common_freqs", LogicalType{TypeId::TEXT}},
    {"most_common_base_freqs", LogicalType{TypeId::TEXT}},
};

double EstimatePgStatisticExtRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  return std::max(1.0, static_cast<double>(catalog.ListExtendedStats().size()));
}

std::string FormatExtStatKindCodes(uint8_t kinds) {
  std::string out = "{";
  bool first = true;
  auto push = [&](char code) {
    if (!first) {
      out.push_back(',');
    }
    out.push_back(code);
    first = false;
  };
  if ((kinds & kExtStatNdistinct) != 0) {
    push('d');
  }
  if ((kinds & kExtStatDependencies) != 0) {
    push('f');
  }
  if ((kinds & kExtStatMcv) != 0) {
    push('m');
  }
  out.push_back('}');
  return out;
}

std::string FormatExtStatKindNames(uint8_t kinds) {
  std::string out = "{";
  bool first = true;
  auto push = [&](std::string_view name) {
    if (!first) {
      out.push_back(',');
    }
    out.append(name);
    first = false;
  };
  if ((kinds & kExtStatNdistinct) != 0) {
    push("ndistinct");
  }
  if ((kinds & kExtStatDependencies) != 0) {
    push("dependencies");
  }
  if ((kinds & kExtStatMcv) != 0) {
    push("mcv");
  }
  out.push_back('}');
  return out;
}

std::string FormatFloat6(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6f", v);
  return std::string(buf);
}

std::vector<std::vector<Value>> MaterializePgStatisticExt(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr || tbl->extended_stats.empty()) {
      continue;
    }
    for (const ExtendedStatDef& def : tbl->extended_stats) {
      std::vector<uint32_t> attnums;
      attnums.reserve(def.col_ids.size());
      for (uint32_t cid : def.col_ids) {
        if (auto idx = tbl->FindColumnIndexById(cid); idx.has_value()) {
          attnums.push_back(*idx + 1);
        }
      }
      std::sort(attnums.begin(), attnums.end());

      std::string keys_str;
      for (size_t i = 0; i < attnums.size(); ++i) {
        if (i > 0) {
          keys_str.push_back(' ');
        }
        keys_str += std::to_string(attnums[i]);
      }

      const std::vector<Value> row = {
          Value::MakeInt8(PgStatisticExtOid(def.stat_id)),
          Value::MakeInt8(PgTableOid(tbl->table_id)),
          Value::MakeText(def.stat_name),
          Value::MakeInt8(ResolveNamespaceOid(catalog, def.schema_name)),
          Value::MakeInt8(kDefaultOwnerOid),
          Value::MakeInt4(-1),
          Value::MakeText(FormatExtStatKindCodes(def.kinds)),
          Value::MakeText(std::move(keys_str)),
      };
      rows.push_back(ProjectVirtualRow(row, projected_col_indices));
    }
  }

  return rows;
}

std::vector<std::vector<Value>> MaterializePgStatsExt(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr || tbl->extended_stats.empty()) {
      continue;
    }
    const auto tbl_stats = catalog.GetTableStats(tbl->table_id);

    for (const ExtendedStatDef& def : tbl->extended_stats) {
      std::vector<std::pair<uint32_t, std::string>> cols;
      cols.reserve(def.col_ids.size());
      for (uint32_t cid : def.col_ids) {
        if (auto idx = tbl->FindColumnIndexById(cid); idx.has_value()) {
          cols.emplace_back(*idx + 1, tbl->columns[*idx].name);
        }
      }
      std::sort(cols.begin(), cols.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });

      std::string attnames = "{";
      for (size_t i = 0; i < cols.size(); ++i) {
        if (i > 0) {
          attnames.push_back(',');
        }
        attnames += cols[i].second;
      }
      attnames.push_back('}');

      const ExtendedStatData* ext_data = nullptr;
      if (tbl_stats != nullptr) {
        for (const ExtendedStatData& d : tbl_stats->extended_stats) {
          if (d.stat_id == def.stat_id) {
            ext_data = &d;
            break;
          }
        }
      }

      auto attnum_of = [&](uint32_t cid) -> uint32_t {
        if (auto idx = tbl->FindColumnIndexById(cid); idx.has_value()) {
          return *idx + 1;
        }
        return 0;
      };

      Value nd_val = Value::Null(LogicalType{TypeId::TEXT});
      Value dep_val = Value::Null(LogicalType{TypeId::TEXT});
      Value mcv_vals = Value::Null(LogicalType{TypeId::TEXT});
      Value mcv_freqs = Value::Null(LogicalType{TypeId::TEXT});
      Value mcv_base_freqs = Value::Null(LogicalType{TypeId::TEXT});

      if (ext_data != nullptr) {
        if (!ext_data->ndistinct.empty()) {
          std::string s = "{";
          for (size_t i = 0; i < ext_data->ndistinct.size(); ++i) {
            if (i > 0) {
              s += ", ";
            }
            s.push_back('"');
            for (size_t j = 0; j < ext_data->ndistinct[i].col_ids.size(); ++j) {
              if (j > 0) {
                s += ", ";
              }
              s += std::to_string(attnum_of(ext_data->ndistinct[i].col_ids[j]));
            }
            s += "\": ";
            s += std::to_string(ext_data->ndistinct[i].ndv);
          }
          s.push_back('}');
          nd_val = Value::MakeText(std::move(s));
        }

        if (!ext_data->dependencies.empty()) {
          std::string s = "{";
          for (size_t i = 0; i < ext_data->dependencies.size(); ++i) {
            if (i > 0) {
              s += ", ";
            }
            s.push_back('"');
            for (size_t j = 0; j < ext_data->dependencies[i].det_col_ids.size();
                 ++j) {
              if (j > 0) {
                s += ", ";
              }
              s += std::to_string(
                  attnum_of(ext_data->dependencies[i].det_col_ids[j]));
            }
            s += " => ";
            s +=
                std::to_string(attnum_of(ext_data->dependencies[i].dep_col_id));
            s += "\": ";
            s += FormatFloat6(ext_data->dependencies[i].degree);
          }
          s.push_back('}');
          dep_val = Value::MakeText(std::move(s));
        }

        if (!ext_data->mcv.empty()) {
          std::string vs = "{";
          std::string fs = "{";
          std::string bfs = "{";
          for (size_t i = 0; i < ext_data->mcv.size(); ++i) {
            if (i > 0) {
              vs.push_back(',');
              fs.push_back(',');
              bfs.push_back(',');
            }
            vs.push_back('{');
            for (size_t j = 0; j < ext_data->mcv[i].values.size(); ++j) {
              if (j > 0) {
                vs.push_back(',');
              }
              if (ext_data->mcv[i].values[j].IsNull()) {
                vs += "NULL";
              } else {
                vs += ext_data->mcv[i].values[j].ToPgText();
              }
            }
            vs.push_back('}');
            fs += FormatFloat6(ext_data->mcv[i].freq);
            bfs += FormatFloat6(ext_data->mcv[i].base_freq);
          }
          vs.push_back('}');
          fs.push_back('}');
          bfs.push_back('}');
          mcv_vals = Value::MakeText(std::move(vs));
          mcv_freqs = Value::MakeText(std::move(fs));
          mcv_base_freqs = Value::MakeText(std::move(bfs));
        }
      }

      const std::vector<Value> row = {
          Value::MakeText(tbl->schema_name),
          Value::MakeText(tbl->table_name),
          Value::MakeText(def.schema_name),
          Value::MakeText(def.stat_name),
          Value::MakeText(std::move(attnames)),
          Value::MakeText(FormatExtStatKindNames(def.kinds)),
          std::move(nd_val),
          std::move(dep_val),
          std::move(mcv_vals),
          std::move(mcv_freqs),
          std::move(mcv_base_freqs),
      };
      rows.push_back(ProjectVirtualRow(row, projected_col_indices));
    }
  }

  return rows;
}

// =============================================================================
// 11. rocksql_memory_pools / rocksql_storage_stats / rocksql_spill_stats
// =============================================================================

int64_t ClampUint64ToInt8(uint64_t value) noexcept {
  constexpr uint64_t kMaxSigned =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  return static_cast<int64_t>(std::min(value, kMaxSigned));
}

int32_t ClampUint32ToInt4(uint32_t value) noexcept {
  constexpr uint32_t kMaxSigned =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  return static_cast<int32_t>(std::min(value, kMaxSigned));
}

const VirtualColumnDef kRocksqlMemoryPoolsCols[] = {
    {"pool_name", LogicalType{TypeId::TEXT}},
    {"used_bytes", LogicalType{TypeId::INT8}},
    {"peak_bytes", LogicalType{TypeId::INT8}},
    {"limit_bytes", LogicalType{TypeId::INT8}},
    {"active_spillable_groups", LogicalType{TypeId::INT4}},
    {"elastic_block_cache_bytes", LogicalType{TypeId::INT8}},
};

double EstimateRocksqlMemoryPoolsRows(const CatalogView& /*catalog*/) noexcept {
  return 10.0;
}

std::vector<std::vector<Value>> MaterializeRocksqlMemoryPools(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<MemoryPoolSnapshotRow> snaps =
      catalog.telemetry_provider()->SnapshotMemoryPools();
  rows.reserve(snaps.size());
  for (const MemoryPoolSnapshotRow& snap : snaps) {
    const std::vector<Value> full_row = {
        Value::MakeText(snap.pool_name),
        Value::MakeInt8(ClampUint64ToInt8(snap.used_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(snap.peak_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(snap.limit_bytes)),
        Value::MakeInt4(ClampUint32ToInt4(snap.active_spillable_groups)),
        Value::MakeInt8(ClampUint64ToInt8(snap.elastic_block_cache_bytes)),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

const VirtualColumnDef kRocksqlStorageStatsCols[] = {
    {"block_cache_capacity_bytes", LogicalType{TypeId::INT8}},
    {"block_cache_min_bytes", LogicalType{TypeId::INT8}},
    {"block_cache_max_bytes", LogicalType{TypeId::INT8}},
    {"block_cache_usage_bytes", LogicalType{TypeId::INT8}},
    {"block_cache_hits", LogicalType{TypeId::INT8}},
    {"block_cache_misses", LogicalType{TypeId::INT8}},
    {"write_buffer_capacity_bytes", LogicalType{TypeId::INT8}},
    {"write_buffer_usage_bytes", LogicalType{TypeId::INT8}},
    {"l0_file_count", LogicalType{TypeId::INT8}},
    {"pending_compaction_bytes", LogicalType{TypeId::INT8}},
    {"is_write_stopped", LogicalType{TypeId::BOOLEAN}},
    {"delayed_write_rate_bps", LogicalType{TypeId::INT8}},
    {"total_sst_bytes", LogicalType{TypeId::INT8}},
    {"current_ts", LogicalType{TypeId::INT8}},
    {"oldest_active_read_ts", LogicalType{TypeId::INT8}},
    {"full_history_ts_low", LogicalType{TypeId::INT8}},
    {"pending_deferred_drops", LogicalType{TypeId::INT8}},
};

double EstimateRocksqlSingleRow(const CatalogView& /*catalog*/) noexcept {
  return 1.0;
}

std::vector<std::vector<Value>> MaterializeRocksqlStorageStats(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const StorageStatsSnapshot s =
      catalog.telemetry_provider()->SnapshotStorageStats();
  const std::vector<Value> full_row = {
      Value::MakeInt8(ClampUint64ToInt8(s.block_cache_capacity_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.block_cache_min_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.block_cache_max_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.block_cache_usage_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.block_cache_hits)),
      Value::MakeInt8(ClampUint64ToInt8(s.block_cache_misses)),
      Value::MakeInt8(ClampUint64ToInt8(s.write_buffer_capacity_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.write_buffer_usage_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.l0_file_count)),
      Value::MakeInt8(ClampUint64ToInt8(s.pending_compaction_bytes)),
      Value::MakeBool(s.is_write_stopped),
      Value::MakeInt8(ClampUint64ToInt8(s.delayed_write_rate_bps)),
      Value::MakeInt8(ClampUint64ToInt8(s.total_sst_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.current_ts)),
      Value::MakeInt8(ClampUint64ToInt8(s.oldest_active_read_ts)),
      Value::MakeInt8(ClampUint64ToInt8(s.full_history_ts_low)),
      Value::MakeInt8(ClampUint64ToInt8(s.pending_deferred_drops)),
  };
  rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  return rows;
}

const VirtualColumnDef kRocksqlSpillStatsCols[] = {
    {"active_blocks", LogicalType{TypeId::INT8}},
    {"resident_blocks", LogicalType{TypeId::INT8}},
    {"pinned_blocks", LogicalType{TypeId::INT8}},
    {"resident_bytes", LogicalType{TypeId::INT8}},
    {"live_disk_bytes", LogicalType{TypeId::INT8}},
    {"max_disk_bytes", LogicalType{TypeId::INT8}},
    {"total_spilled_bytes_disk", LogicalType{TypeId::INT8}},
    {"total_spilled_bytes_raw", LogicalType{TypeId::INT8}},
    {"eviction_count", LogicalType{TypeId::INT8}},
    {"reload_count", LogicalType{TypeId::INT8}},
    {"active_stream_files", LogicalType{TypeId::INT8}},
    {"active_sorted_files", LogicalType{TypeId::INT8}},
    {"write_rate_limit_bps", LogicalType{TypeId::INT8}},
};

std::vector<std::vector<Value>> MaterializeRocksqlSpillStats(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const SpillStatsSnapshot s =
      catalog.telemetry_provider()->SnapshotSpillStats();
  const std::vector<Value> full_row = {
      Value::MakeInt8(ClampUint64ToInt8(s.active_blocks)),
      Value::MakeInt8(ClampUint64ToInt8(s.resident_blocks)),
      Value::MakeInt8(ClampUint64ToInt8(s.pinned_blocks)),
      Value::MakeInt8(ClampUint64ToInt8(s.resident_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.live_disk_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.max_disk_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(s.total_spilled_bytes_disk)),
      Value::MakeInt8(ClampUint64ToInt8(s.total_spilled_bytes_raw)),
      Value::MakeInt8(ClampUint64ToInt8(s.eviction_count)),
      Value::MakeInt8(ClampUint64ToInt8(s.reload_count)),
      Value::MakeInt8(ClampUint64ToInt8(s.active_stream_files)),
      Value::MakeInt8(ClampUint64ToInt8(s.active_sorted_files)),
      Value::MakeInt8(ClampUint64ToInt8(s.write_rate_limit_bps)),
  };
  rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  return rows;
}

const VirtualColumnDef kRocksqlSchedulerStatsCols[] = {
    {"compute_cores", LogicalType{TypeId::INT4}},
    {"olap_max_cores", LogicalType{TypeId::INT4}},
    {"interactive_max_cores", LogicalType{TypeId::INT4}},
    {"max_threads", LogicalType{TypeId::INT4}},
    {"active_compute_threads", LogicalType{TypeId::INT4}},
    {"active_l1_threads", LogicalType{TypeId::INT4}},
    {"active_l2_threads", LogicalType{TypeId::INT4}},
    {"blocked_threads", LogicalType{TypeId::INT4}},
    {"live_os_threads", LogicalType{TypeId::INT4}},
    {"peak_os_threads", LogicalType{TypeId::INT4}},
    {"l0_control_queued", LogicalType{TypeId::INT8}},
    {"l0_oltp_queued", LogicalType{TypeId::INT8}},
    {"l1_queued", LogicalType{TypeId::INT8}},
    {"l2_queued", LogicalType{TypeId::INT8}},
    {"demotions_l0_to_l1", LogicalType{TypeId::INT8}},
    {"demotions_l1_to_l2", LogicalType{TypeId::INT8}},
    {"cooperative_yields", LogicalType{TypeId::INT8}},
    {"rejected_submissions", LogicalType{TypeId::INT8}},
    {"gc_thread_running", LogicalType{TypeId::BOOLEAN}},
    {"auto_analyze_thread_running", LogicalType{TypeId::BOOLEAN}},
};

std::vector<std::vector<Value>> MaterializeRocksqlSchedulerStats(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const SchedulerStatsSnapshot s =
      catalog.telemetry_provider()->SnapshotSchedulerStats();
  const std::vector<Value> full_row = {
      Value::MakeInt4(ClampUint32ToInt4(s.compute_cores)),
      Value::MakeInt4(ClampUint32ToInt4(s.olap_max_cores)),
      Value::MakeInt4(ClampUint32ToInt4(s.interactive_max_cores)),
      Value::MakeInt4(ClampUint32ToInt4(s.max_threads)),
      Value::MakeInt4(ClampUint32ToInt4(s.active_compute_threads)),
      Value::MakeInt4(ClampUint32ToInt4(s.active_l1_threads)),
      Value::MakeInt4(ClampUint32ToInt4(s.active_l2_threads)),
      Value::MakeInt4(ClampUint32ToInt4(s.blocked_threads)),
      Value::MakeInt4(ClampUint32ToInt4(s.live_os_threads)),
      Value::MakeInt4(ClampUint32ToInt4(s.peak_os_threads)),
      Value::MakeInt8(ClampUint64ToInt8(s.l0_control_queued)),
      Value::MakeInt8(ClampUint64ToInt8(s.l0_oltp_queued)),
      Value::MakeInt8(ClampUint64ToInt8(s.l1_queued)),
      Value::MakeInt8(ClampUint64ToInt8(s.l2_queued)),
      Value::MakeInt8(ClampUint64ToInt8(s.demotions_l0_to_l1)),
      Value::MakeInt8(ClampUint64ToInt8(s.demotions_l1_to_l2)),
      Value::MakeInt8(ClampUint64ToInt8(s.cooperative_yields)),
      Value::MakeInt8(ClampUint64ToInt8(s.rejected_submissions)),
      Value::MakeBool(s.gc_thread_running),
      Value::MakeBool(s.auto_analyze_thread_running),
  };
  rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  return rows;
}

// =============================================================================
// 15. rocksql_columnar_replicas (live per-table PAX columnar replica telemetry)
// =============================================================================

const VirtualColumnDef kRocksqlColumnarReplicasCols[] = {
    {"table_id", LogicalType{TypeId::INT4}},
    {"schema_name", LogicalType{TypeId::TEXT}},
    {"table_name", LogicalType{TypeId::TEXT}},
    {"replica_id", LogicalType{TypeId::INT8}},
    {"state", LogicalType{TypeId::TEXT}},
    {"compression", LogicalType{TypeId::TEXT}},
    {"row_group_target_rows", LogicalType{TypeId::INT4}},
    {"applied_ts", LogicalType{TypeId::INT8}},
    {"visible_ts", LogicalType{TypeId::INT8}},
    {"lag_ts", LogicalType{TypeId::INT8}},
    {"segment_count", LogicalType{TypeId::INT8}},
    {"row_group_count", LogicalType{TypeId::INT8}},
    {"live_rows", LogicalType{TypeId::INT8}},
    {"deleted_rows", LogicalType{TypeId::INT8}},
    {"delta_rows", LogicalType{TypeId::INT8}},
    {"compressed_bytes", LogicalType{TypeId::INT8}},
    {"uncompressed_bytes", LogicalType{TypeId::INT8}},
    {"compaction_count", LogicalType{TypeId::INT8}},
    {"order_by", LogicalType{TypeId::TEXT}},
    {"sorted_segments", LogicalType{TypeId::INT8}},
    {"ledger_segments", LogicalType{TypeId::INT8}},
};

double EstimateRocksqlColumnarReplicasRows(
    const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  size_t count = 0;
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl != nullptr && tbl->columnar_replica.has_value()) {
      ++count;
    }
  }
  return std::max(1.0, static_cast<double>(count));
}

std::vector<std::vector<Value>> MaterializeRocksqlColumnarReplicas(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<ColumnarReplicaTelemetryRow> stats =
      catalog.telemetry_provider()->GetColumnarReplicaStats();
  rows.reserve(stats.size());
  for (const ColumnarReplicaTelemetryRow& r : stats) {
    const std::vector<Value> full_row = {
        Value::MakeInt4(ClampUint32ToInt4(r.table_id)),
        Value::MakeText(r.schema_name),
        Value::MakeText(r.table_name),
        Value::MakeInt8(ClampUint64ToInt8(r.replica_id)),
        Value::MakeText(r.state),
        Value::MakeText(r.compression),
        Value::MakeInt4(ClampUint32ToInt4(r.row_group_target_rows)),
        Value::MakeInt8(ClampUint64ToInt8(r.applied_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.visible_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.lag_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.segment_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.row_group_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.live_rows)),
        Value::MakeInt8(ClampUint64ToInt8(r.deleted_rows)),
        Value::MakeInt8(ClampUint64ToInt8(r.delta_rows)),
        Value::MakeInt8(ClampUint64ToInt8(r.compressed_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(r.uncompressed_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(r.compaction_count)),
        Value::MakeText(r.order_by),
        Value::MakeInt8(ClampUint64ToInt8(r.sorted_segments)),
        Value::MakeInt8(ClampUint64ToInt8(r.ledger_segments)),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// =============================================================================
// 15a. rocksql_columnar_tables (unified REPLICA / TIERED / APPEND_ONLY view)
// =============================================================================

const VirtualColumnDef kRocksqlColumnarTablesCols[] = {
    {"table_id", LogicalType{TypeId::INT4}},
    {"schema_name", LogicalType{TypeId::TEXT}},
    {"table_name", LogicalType{TypeId::TEXT}},
    {"parent_table_name", LogicalType{TypeId::TEXT}},
    {"columnar_mode", LogicalType{TypeId::TEXT}},
    {"storage_tier", LogicalType{TypeId::TEXT}},
    {"ledger_segments", LogicalType{TypeId::INT8}},
    {"total_rows", LogicalType{TypeId::INT8}},
    {"pax_disk_bytes", LogicalType{TypeId::INT8}},
    {"patch_rows", LogicalType{TypeId::INT8}},
    {"order_by", LogicalType{TypeId::TEXT}},
    {"tier_after", LogicalType{TypeId::TEXT}},
    {"retention", LogicalType{TypeId::TEXT}},
};

double EstimateRocksqlColumnarTablesRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  size_t count = 0;
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl != nullptr &&
        tbl->EffectiveColumnarMode() != ColumnarStorageMode::NONE) {
      ++count;
    }
  }
  return std::max(1.0, static_cast<double>(count));
}

std::vector<std::vector<Value>> MaterializeRocksqlColumnarTables(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<ColumnarTableTelemetryRow> stats =
      catalog.telemetry_provider()->GetColumnarTableStats();
  rows.reserve(stats.size());
  for (const ColumnarTableTelemetryRow& r : stats) {
    const std::vector<Value> full_row = {
        Value::MakeInt4(ClampUint32ToInt4(r.table_id)),
        Value::MakeText(r.schema_name),
        Value::MakeText(r.table_name),
        r.parent_table_name.has_value()
            ? Value::MakeText(*r.parent_table_name)
            : Value::Null(LogicalType{TypeId::TEXT}),
        Value::MakeText(r.columnar_mode),
        r.storage_tier.has_value()
            ? Value::MakeText(*r.storage_tier)
            : Value::Null(LogicalType{TypeId::TEXT}),
        Value::MakeInt8(ClampUint64ToInt8(r.ledger_segments)),
        Value::MakeInt8(ClampUint64ToInt8(r.total_rows)),
        Value::MakeInt8(ClampUint64ToInt8(r.pax_disk_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(r.patch_rows)),
        Value::MakeText(r.order_by),
        r.tier_after.has_value()
            ? Value::MakeText(*r.tier_after)
            : Value::Null(LogicalType{TypeId::TEXT}),
        r.retention.has_value()
            ? Value::MakeText(*r.retention)
            : Value::Null(LogicalType{TypeId::TEXT}),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// =============================================================================
// 15a2. rocksql_pax_encoding_stats (per-column PAX Mini-Block encoding stats)
// =============================================================================

const VirtualColumnDef kRocksqlPaxEncodingStatsCols[] = {
    {"table_id", LogicalType{TypeId::INT4}},
    {"schema_name", LogicalType{TypeId::TEXT}},
    {"table_name", LogicalType{TypeId::TEXT}},
    {"columnar_mode", LogicalType{TypeId::TEXT}},
    {"column_name", LogicalType{TypeId::TEXT}},
    {"encoding", LogicalType{TypeId::TEXT}},
    {"mini_block_count", LogicalType{TypeId::INT8}},
    {"row_count", LogicalType{TypeId::INT8}},
    {"encoded_bytes", LogicalType{TypeId::INT8}},
    {"compressed_bytes", LogicalType{TypeId::INT8}},
    {"compression_ratio", LogicalType{TypeId::FLOAT8}},
};

double EstimateRocksqlPaxEncodingStatsRows(
    const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  size_t est = 0;
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl != nullptr && !tbl->is_partitioned &&
        tbl->EffectiveColumnarMode() != ColumnarStorageMode::NONE) {
      est += tbl->columns.size() + 2u;
    }
  }
  return std::max(1.0, static_cast<double>(est));
}

std::vector<std::vector<Value>> MaterializeRocksqlPaxEncodingStats(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<PaxEncodingTelemetryRow> stats =
      catalog.telemetry_provider()->GetPaxEncodingStats();
  rows.reserve(stats.size());
  for (const PaxEncodingTelemetryRow& r : stats) {
    const std::vector<Value> full_row = {
        Value::MakeInt4(ClampUint32ToInt4(r.table_id)),
        Value::MakeText(r.schema_name),
        Value::MakeText(r.table_name),
        Value::MakeText(r.columnar_mode),
        Value::MakeText(r.column_name),
        Value::MakeText(r.encoding),
        Value::MakeInt8(ClampUint64ToInt8(r.mini_block_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.row_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.encoded_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(r.compressed_bytes)),
        Value::MakeFloat8(r.compression_ratio),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// =============================================================================
// 15b. rocksql_vector_indexes (live per-index HNSW vector index telemetry)
// =============================================================================

const VirtualColumnDef kRocksqlVectorIndexesCols[] = {
    {"table_id", LogicalType{TypeId::INT4}},
    {"index_id", LogicalType{TypeId::INT4}},
    {"schema_name", LogicalType{TypeId::TEXT}},
    {"table_name", LogicalType{TypeId::TEXT}},
    {"index_name", LogicalType{TypeId::TEXT}},
    {"artifact_id", LogicalType{TypeId::INT8}},
    {"state", LogicalType{TypeId::TEXT}},
    {"metric", LogicalType{TypeId::TEXT}},
    {"dim", LogicalType{TypeId::INT4}},
    {"m", LogicalType{TypeId::INT4}},
    {"ef_construction", LogicalType{TypeId::INT4}},
    {"applied_ts", LogicalType{TypeId::INT8}},
    {"visible_ts", LogicalType{TypeId::INT8}},
    {"lag_ts", LogicalType{TypeId::INT8}},
    {"live_vectors", LogicalType{TypeId::INT8}},
    {"deleted_vectors", LogicalType{TypeId::INT8}},
    {"delta_vectors", LogicalType{TypeId::INT8}},
    {"graph_bytes", LogicalType{TypeId::INT8}},
    {"compaction_count", LogicalType{TypeId::INT8}},
    {"quantization", LogicalType{TypeId::TEXT}},
    {"reload_count", LogicalType{TypeId::INT8}},
};

double EstimateRocksqlVectorIndexesRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  size_t count = 0;
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (idx.IsHnsw()) {
        ++count;
      }
    }
  }
  return std::max(1.0, static_cast<double>(count));
}

std::vector<std::vector<Value>> MaterializeRocksqlVectorIndexes(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<VectorIndexTelemetryRow> stats =
      catalog.telemetry_provider()->GetVectorIndexStats();
  rows.reserve(stats.size());
  for (const VectorIndexTelemetryRow& r : stats) {
    const std::vector<Value> full_row = {
        Value::MakeInt4(ClampUint32ToInt4(r.table_id)),
        Value::MakeInt4(ClampUint32ToInt4(r.index_id)),
        Value::MakeText(r.schema_name),
        Value::MakeText(r.table_name),
        Value::MakeText(r.index_name),
        Value::MakeInt8(ClampUint64ToInt8(r.artifact_id)),
        Value::MakeText(r.state),
        Value::MakeText(r.metric),
        Value::MakeInt4(static_cast<int32_t>(r.dim)),
        Value::MakeInt4(static_cast<int32_t>(r.m)),
        Value::MakeInt4(static_cast<int32_t>(r.ef_construction)),
        Value::MakeInt8(ClampUint64ToInt8(r.applied_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.visible_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.lag_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.live_vectors)),
        Value::MakeInt8(ClampUint64ToInt8(r.deleted_vectors)),
        Value::MakeInt8(ClampUint64ToInt8(r.delta_vectors)),
        Value::MakeInt8(ClampUint64ToInt8(r.graph_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(r.compaction_count)),
        Value::MakeText(r.quantization),
        Value::MakeInt8(ClampUint64ToInt8(r.reload_count)),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// =============================================================================
// 15c. rocksql_text_indexes (live per-index BM25/BM25F full-text telemetry)
// =============================================================================

const VirtualColumnDef kRocksqlTextIndexesCols[] = {
    {"table_id", LogicalType{TypeId::INT4}},
    {"index_id", LogicalType{TypeId::INT4}},
    {"schema_name", LogicalType{TypeId::TEXT}},
    {"table_name", LogicalType{TypeId::TEXT}},
    {"index_name", LogicalType{TypeId::TEXT}},
    {"artifact_id", LogicalType{TypeId::INT8}},
    {"state", LogicalType{TypeId::TEXT}},
    {"tokenizer", LogicalType{TypeId::TEXT}},
    {"k1", LogicalType{TypeId::FLOAT8}},
    {"b", LogicalType{TypeId::FLOAT8}},
    {"weights", LogicalType{TypeId::TEXT}},
    {"applied_ts", LogicalType{TypeId::INT8}},
    {"visible_ts", LogicalType{TypeId::INT8}},
    {"lag_ts", LogicalType{TypeId::INT8}},
    {"live_docs", LogicalType{TypeId::INT8}},
    {"deleted_docs", LogicalType{TypeId::INT8}},
    {"delta_docs", LogicalType{TypeId::INT8}},
    {"num_terms", LogicalType{TypeId::INT8}},
    {"segment_bytes", LogicalType{TypeId::INT8}},
    {"compaction_count", LogicalType{TypeId::INT8}},
    {"reload_count", LogicalType{TypeId::INT8}},
    {"access_method", LogicalType{TypeId::TEXT}},
};

double EstimateRocksqlTextIndexesRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  size_t count = 0;
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (idx.IsTextInverted()) {
        ++count;
      }
    }
  }
  return std::max(1.0, static_cast<double>(count));
}

std::vector<std::vector<Value>> MaterializeRocksqlTextIndexes(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<TextIndexTelemetryRow> stats =
      catalog.telemetry_provider()->GetTextIndexStats();
  rows.reserve(stats.size());
  for (const TextIndexTelemetryRow& r : stats) {
    const std::vector<Value> full_row = {
        Value::MakeInt4(ClampUint32ToInt4(r.table_id)),
        Value::MakeInt4(ClampUint32ToInt4(r.index_id)),
        Value::MakeText(r.schema_name),
        Value::MakeText(r.table_name),
        Value::MakeText(r.index_name),
        Value::MakeInt8(ClampUint64ToInt8(r.artifact_id)),
        Value::MakeText(r.state),
        Value::MakeText(r.tokenizer),
        Value::MakeFloat8(static_cast<double>(r.k1)),
        Value::MakeFloat8(static_cast<double>(r.b)),
        Value::MakeText(r.weights),
        Value::MakeInt8(ClampUint64ToInt8(r.applied_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.visible_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.lag_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.live_docs)),
        Value::MakeInt8(ClampUint64ToInt8(r.deleted_docs)),
        Value::MakeInt8(ClampUint64ToInt8(r.delta_docs)),
        Value::MakeInt8(ClampUint64ToInt8(r.num_terms)),
        Value::MakeInt8(ClampUint64ToInt8(r.segment_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(r.compaction_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.reload_count)),
        Value::MakeText(r.access_method),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// =============================================================================
// 15c-2. rocksql_graph_indexes (live per-index native CSR/CSC graph telemetry)
// =============================================================================

const VirtualColumnDef kRocksqlGraphIndexesCols[] = {
    {"index_id", LogicalType{TypeId::INT4}},
    {"schema_name", LogicalType{TypeId::TEXT}},
    {"table_name", LogicalType{TypeId::TEXT}},
    {"index_name", LogicalType{TypeId::TEXT}},
    {"state", LogicalType{TypeId::TEXT}},
    {"key_type", LogicalType{TypeId::TEXT}},
    {"directed", LogicalType{TypeId::BOOLEAN}},
    {"has_weights", LogicalType{TypeId::BOOLEAN}},
    {"has_labels", LogicalType{TypeId::BOOLEAN}},
    {"node_count", LogicalType{TypeId::INT8}},
    {"live_edge_count", LogicalType{TypeId::INT8}},
    {"deleted_edge_count", LogicalType{TypeId::INT8}},
    {"delta_edge_count", LogicalType{TypeId::INT8}},
    {"segment_gen", LogicalType{TypeId::INT8}},
    {"resident_bytes", LogicalType{TypeId::INT8}},
    {"applied_ts", LogicalType{TypeId::INT8}},
    {"durable_applied_ts", LogicalType{TypeId::INT8}},
    {"lag_ts", LogicalType{TypeId::INT8}},
    {"evict_count", LogicalType{TypeId::INT8}},
    {"reload_count", LogicalType{TypeId::INT8}},
    {"last_error", LogicalType{TypeId::TEXT}},
};

double EstimateRocksqlGraphIndexesRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  size_t count = 0;
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (idx.IsGraph()) {
        ++count;
      }
    }
  }
  return std::max(1.0, static_cast<double>(count));
}

std::vector<std::vector<Value>> MaterializeRocksqlGraphIndexes(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<GraphIndexTelemetryRow> stats =
      catalog.telemetry_provider()->GetGraphIndexStats();
  rows.reserve(stats.size());
  for (const GraphIndexTelemetryRow& r : stats) {
    const std::vector<Value> full_row = {
        Value::MakeInt4(ClampUint32ToInt4(r.index_id)),
        Value::MakeText(r.schema_name),
        Value::MakeText(r.table_name),
        Value::MakeText(r.index_name),
        Value::MakeText(r.state),
        Value::MakeText(r.key_type),
        Value::MakeBool(r.directed),
        Value::MakeBool(r.has_weights),
        Value::MakeBool(r.has_labels),
        Value::MakeInt8(ClampUint64ToInt8(r.node_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.live_edge_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.deleted_edge_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.delta_edge_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.segment_gen)),
        Value::MakeInt8(ClampUint64ToInt8(r.resident_bytes)),
        Value::MakeInt8(ClampUint64ToInt8(r.applied_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.durable_applied_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.lag_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.evict_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.reload_count)),
        Value::MakeText(r.last_error),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// =============================================================================
// 15c-3. rocksql_spatial_indexes (live per-index STR-Tree spatial telemetry)
// =============================================================================

const VirtualColumnDef kRocksqlSpatialIndexesCols[] = {
    {"table_id", LogicalType{TypeId::INT4}},
    {"index_id", LogicalType{TypeId::INT4}},
    {"schema_name", LogicalType{TypeId::TEXT}},
    {"table_name", LogicalType{TypeId::TEXT}},
    {"index_name", LogicalType{TypeId::TEXT}},
    {"artifact_id", LogicalType{TypeId::INT8}},
    {"state", LogicalType{TypeId::TEXT}},
    {"opclass", LogicalType{TypeId::TEXT}},
    {"node_capacity", LogicalType{TypeId::INT4}},
    {"applied_ts", LogicalType{TypeId::INT8}},
    {"visible_ts", LogicalType{TypeId::INT8}},
    {"lag_ts", LogicalType{TypeId::INT8}},
    {"live_items", LogicalType{TypeId::INT8}},
    {"empty_items", LogicalType{TypeId::INT8}},
    {"delta_versions", LogicalType{TypeId::INT8}},
    {"index_bytes", LogicalType{TypeId::INT8}},
    {"uniform_srid", LogicalType{TypeId::INT4}},
    {"compaction_count", LogicalType{TypeId::INT8}},
    {"reload_count", LogicalType{TypeId::INT8}},
};

double EstimateRocksqlSpatialIndexesRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  size_t count = 0;
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (idx.IsGist()) {
        ++count;
      }
    }
  }
  return std::max(1.0, static_cast<double>(count));
}

std::vector<std::vector<Value>> MaterializeRocksqlSpatialIndexes(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<SpatialIndexTelemetryRow> stats =
      catalog.telemetry_provider()->GetSpatialIndexStats();
  rows.reserve(stats.size());
  for (const SpatialIndexTelemetryRow& r : stats) {
    const std::vector<Value> full_row = {
        Value::MakeInt4(ClampUint32ToInt4(r.table_id)),
        Value::MakeInt4(ClampUint32ToInt4(r.index_id)),
        Value::MakeText(r.schema_name),
        Value::MakeText(r.table_name),
        Value::MakeText(r.index_name),
        Value::MakeInt8(ClampUint64ToInt8(r.artifact_id)),
        Value::MakeText(r.state),
        Value::MakeText(r.opclass),
        Value::MakeInt4(static_cast<int32_t>(r.node_capacity)),
        Value::MakeInt8(ClampUint64ToInt8(r.applied_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.visible_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.lag_ts)),
        Value::MakeInt8(ClampUint64ToInt8(r.live_items)),
        Value::MakeInt8(ClampUint64ToInt8(r.empty_items)),
        Value::MakeInt8(ClampUint64ToInt8(r.delta_versions)),
        Value::MakeInt8(ClampUint64ToInt8(r.index_bytes)),
        Value::MakeInt4(r.uniform_srid),
        Value::MakeInt8(ClampUint64ToInt8(r.compaction_count)),
        Value::MakeInt8(ClampUint64ToInt8(r.reload_count)),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// =============================================================================
// 15d. rocksql_notify_stats (live LISTEN / NOTIFY pub/sub broker telemetry)
// =============================================================================

const VirtualColumnDef kRocksqlNotifyStatsCols[] = {
    {"active_listeners", LogicalType{TypeId::INT8}},
    {"active_channels", LogicalType{TypeId::INT8}},
    {"total_subscriptions", LogicalType{TypeId::INT8}},
    {"pending_notifications", LogicalType{TypeId::INT8}},
    {"pending_bytes", LogicalType{TypeId::INT8}},
    {"total_published", LogicalType{TypeId::INT8}},
    {"total_delivered", LogicalType{TypeId::INT8}},
    {"total_dropped", LogicalType{TypeId::INT8}},
};

std::vector<std::vector<Value>> MaterializeRocksqlNotifyStats(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const NotifyStatsSnapshot stats =
      catalog.telemetry_provider()->GetNotifyStats();
  const std::vector<Value> full_row = {
      Value::MakeInt8(ClampUint64ToInt8(stats.active_listeners)),
      Value::MakeInt8(ClampUint64ToInt8(stats.active_channels)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_subscriptions)),
      Value::MakeInt8(ClampUint64ToInt8(stats.pending_notifications)),
      Value::MakeInt8(ClampUint64ToInt8(stats.pending_bytes)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_published)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_delivered)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_dropped)),
  };
  rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  return rows;
}

// =============================================================================
// 15e. rocksql_copy_stats (live & cumulative COPY import/export telemetry)
// =============================================================================

const VirtualColumnDef kRocksqlCopyStatsCols[] = {
    {"active_copy_sessions", LogicalType{TypeId::INT8}},
    {"total_copy_in", LogicalType{TypeId::INT8}},
    {"total_copy_out", LogicalType{TypeId::INT8}},
    {"total_rows_imported", LogicalType{TypeId::INT8}},
    {"total_rows_exported", LogicalType{TypeId::INT8}},
    {"total_rows_skipped", LogicalType{TypeId::INT8}},
    {"total_bytes_in", LogicalType{TypeId::INT8}},
    {"total_bytes_out", LogicalType{TypeId::INT8}},
};

std::vector<std::vector<Value>> MaterializeRocksqlCopyStats(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const CopyStatsSnapshot stats = catalog.telemetry_provider()->GetCopyStats();
  const std::vector<Value> full_row = {
      Value::MakeInt8(ClampUint64ToInt8(stats.active_copy_sessions)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_copy_in)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_copy_out)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_rows_imported)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_rows_exported)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_rows_skipped)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_bytes_in)),
      Value::MakeInt8(ClampUint64ToInt8(stats.total_bytes_out)),
  };
  rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  return rows;
}

// =============================================================================
// 16. rocksql_log_stats
// =============================================================================

const VirtualColumnDef kRocksqlLogStatsCols[] = {
    {"global_level", LogicalType{TypeId::TEXT}},
    {"format", LogicalType{TypeId::TEXT}},
    {"component_levels", LogicalType{TypeId::TEXT}},
    {"async_mode", LogicalType{TypeId::BOOLEAN}},
    {"async_queue_size", LogicalType{TypeId::INT8}},
    {"dropped_messages", LogicalType{TypeId::INT8}},
    {"emitted_trace", LogicalType{TypeId::INT8}},
    {"emitted_debug", LogicalType{TypeId::INT8}},
    {"emitted_info", LogicalType{TypeId::INT8}},
    {"emitted_warn", LogicalType{TypeId::INT8}},
    {"emitted_error", LogicalType{TypeId::INT8}},
    {"emitted_critical", LogicalType{TypeId::INT8}},
};

std::vector<std::vector<Value>> MaterializeRocksqlLogStats(
    const CatalogView& /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
  const LogStatsSnapshot stats = GetLogStats();
  const std::vector<Value> full_row = {
      Value::MakeText(LogLevelName(GetGlobalLogLevel())),
      Value::MakeText(LogFormatName(GetLogFormat())),
      Value::MakeText(FormatComponentLogLevels()),
      Value::MakeBool(stats.async_mode),
      Value::MakeInt8(ClampUint64ToInt8(stats.async_queue_size)),
      Value::MakeInt8(ClampUint64ToInt8(stats.dropped_async_messages)),
      Value::MakeInt8(ClampUint64ToInt8(
          stats.emitted_by_level[static_cast<size_t>(LogLevel::TRACE)])),
      Value::MakeInt8(ClampUint64ToInt8(
          stats.emitted_by_level[static_cast<size_t>(LogLevel::DEBUG)])),
      Value::MakeInt8(ClampUint64ToInt8(
          stats.emitted_by_level[static_cast<size_t>(LogLevel::INFO)])),
      Value::MakeInt8(ClampUint64ToInt8(
          stats.emitted_by_level[static_cast<size_t>(LogLevel::WARN)])),
      Value::MakeInt8(ClampUint64ToInt8(
          stats.emitted_by_level[static_cast<size_t>(LogLevel::ERROR)])),
      Value::MakeInt8(ClampUint64ToInt8(
          stats.emitted_by_level[static_cast<size_t>(LogLevel::CRITICAL)])),
  };

  return {ProjectVirtualRow(full_row, projected_col_indices)};
}

// =============================================================================
// 17. rocksql_flight_recorder
// =============================================================================

const VirtualColumnDef kRocksqlFlightRecorderCols[] = {
    {"seq", LogicalType{TypeId::INT8}},
    {"ts", LogicalType{TypeId::TIMESTAMP}},
    {"tid", LogicalType{TypeId::INT8}},
    {"comp", LogicalType{TypeId::TEXT}},
    {"event", LogicalType{TypeId::TEXT}},
    {"conn_id", LogicalType{TypeId::INT4}},
    {"txn_id", LogicalType{TypeId::INT8}},
    {"query_id", LogicalType{TypeId::INT8}},
    {"arg0", LogicalType{TypeId::INT8}},
    {"arg1", LogicalType{TypeId::INT8}},
    {"arg2", LogicalType{TypeId::INT8}},
};

double EstimateRocksqlFlightRecorderRows(
    const CatalogView& /*catalog*/) noexcept {
  return 64.0;
}

std::vector<std::vector<Value>> MaterializeRocksqlFlightRecorder(
    const CatalogView& /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
  constexpr size_t kViewLimit = 4096;
  const std::vector<FlightRecord> records = SnapshotFlightRecorder(kViewLimit);

  std::vector<std::vector<Value>> rows;
  rows.reserve(records.size());
  for (const FlightRecord& r : records) {
    const int64_t pg_usecs =
        static_cast<int64_t>(r.ts_ns / 1000ULL) - kPgUnixEpochOffsetUsecs;
    const std::vector<Value> full_row = {
        Value::MakeInt8(ClampUint64ToInt8(r.seq)),
        Value::MakeTimestamp(pg_usecs),
        Value::MakeInt8(static_cast<int64_t>(r.tid)),
        Value::MakeText(LogCompName(r.comp)),
        Value::MakeText(FlightEventName(r.event)),
        Value::MakeInt4(static_cast<int32_t>(r.conn_id)),
        Value::MakeInt8(ClampUint64ToInt8(r.txn_id)),
        Value::MakeInt8(ClampUint64ToInt8(r.query_id)),
        Value::MakeInt8(r.arg0),
        Value::MakeInt8(r.arg1),
        Value::MakeInt8(r.arg2),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// =============================================================================
// 20. rocksql_continuous_aggregates
// =============================================================================

const VirtualColumnDef kRocksqlContinuousAggregatesCols[] = {
    {"schema_name", LogicalType{TypeId::TEXT}},
    {"view_name", LogicalType{TypeId::TEXT}},
    {"source_table", LogicalType{TypeId::TEXT}},
    {"bucket_width", LogicalType{TypeId::TEXT}},
    {"realtime", LogicalType{TypeId::BOOLEAN}},
    {"is_populated", LogicalType{TypeId::BOOLEAN}},
    {"materialized_watermark", LogicalType{TypeId::TEXT}},
    {"pending_dirty_ranges", LogicalType{TypeId::INT8}},
    {"refresh_interval_ms", LogicalType{TypeId::INT8}},
    {"refresh_lag_ms", LogicalType{TypeId::INT8}},
    {"last_refresh_commit_ts", LogicalType{TypeId::INT8}},
    {"backing_partitions", LogicalType{TypeId::INT8}},
    {"backing_pax_segments", LogicalType{TypeId::INT8}},
    {"backing_pax_bytes", LogicalType{TypeId::INT8}},
};

double EstimateRocksqlContinuousAggregatesRows(
    const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  return std::max(1.0,
                  static_cast<double>(catalog.ListMaterializedViews().size()));
}

std::vector<std::vector<Value>> MaterializeRocksqlContinuousAggregates(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog || catalog.telemetry_provider() == nullptr) {
    return rows;
  }

  const std::vector<ContinuousAggTelemetryRow> stats =
      catalog.telemetry_provider()->GetContinuousAggStats();
  rows.reserve(stats.size());

  for (const ContinuousAggTelemetryRow& r : stats) {
    const std::vector<Value> full_row = {
        Value::MakeText(r.schema_name),
        Value::MakeText(r.view_name),
        Value::MakeText(r.source_table),
        Value::MakeText(r.bucket_width),
        Value::MakeBool(r.realtime),
        Value::MakeBool(r.is_populated),
        r.has_watermark ? Value::MakeText(r.materialized_watermark)
                        : Value::Null(LogicalType{TypeId::TEXT}),
        Value::MakeInt8(r.pending_dirty_ranges),
        Value::MakeInt8(r.refresh_interval_ms),
        Value::MakeInt8(r.refresh_lag_ms),
        Value::MakeInt8(r.last_refresh_commit_ts),
        Value::MakeInt8(r.backing_partitions),
        Value::MakeInt8(r.backing_pax_segments),
        Value::MakeInt8(r.backing_pax_bytes),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

// -----------------------------------------------------------------------------
// 21. rocksql_kv_stats
// -----------------------------------------------------------------------------

const std::vector<VirtualColumnDef> kRocksqlKvStatsCols = {
    {"gets", LogicalType{TypeId::INT8}},
    {"get_hits", LogicalType{TypeId::INT8}},
    {"get_misses", LogicalType{TypeId::INT8}},
    {"puts", LogicalType{TypeId::INT8}},
    {"deletes", LogicalType{TypeId::INT8}},
    {"prefix_deletes", LogicalType{TypeId::INT8}},
    {"incrs", LogicalType{TypeId::INT8}},
    {"cas_successes", LogicalType{TypeId::INT8}},
    {"cas_failures", LogicalType{TypeId::INT8}},
    {"scans", LogicalType{TypeId::INT8}},
    {"ttl_expired_reads", LogicalType{TypeId::INT8}},
    {"ttl_compacted_keys", LogicalType{TypeId::INT8}},
    {"direct_plan_hits", LogicalType{TypeId::INT8}},
    {"estimated_keys", LogicalType{TypeId::INT8}},
    {"sst_bytes", LogicalType{TypeId::INT8}},
    {"memtable_bytes", LogicalType{TypeId::INT8}},
};

std::vector<std::vector<Value>> MaterializeRocksqlKvStats(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  const EngineTelemetryProvider* provider = catalog.telemetry_provider();
  const KvTelemetrySnapshot snap =
      (provider != nullptr) ? provider->SnapshotKvStats()
                            : KvTelemetrySnapshot{};

  std::vector<Value> full_row = {
      Value::MakeInt8(static_cast<int64_t>(snap.gets)),
      Value::MakeInt8(static_cast<int64_t>(snap.get_hits)),
      Value::MakeInt8(static_cast<int64_t>(snap.get_misses)),
      Value::MakeInt8(static_cast<int64_t>(snap.puts)),
      Value::MakeInt8(static_cast<int64_t>(snap.deletes)),
      Value::MakeInt8(static_cast<int64_t>(snap.prefix_deletes)),
      Value::MakeInt8(static_cast<int64_t>(snap.incrs)),
      Value::MakeInt8(static_cast<int64_t>(snap.cas_successes)),
      Value::MakeInt8(static_cast<int64_t>(snap.cas_failures)),
      Value::MakeInt8(static_cast<int64_t>(snap.scans)),
      Value::MakeInt8(static_cast<int64_t>(snap.ttl_expired_reads)),
      Value::MakeInt8(static_cast<int64_t>(snap.ttl_compacted_keys)),
      Value::MakeInt8(static_cast<int64_t>(snap.direct_plan_hits)),
      Value::MakeInt8(static_cast<int64_t>(snap.estimated_keys)),
      Value::MakeInt8(static_cast<int64_t>(snap.sst_bytes)),
      Value::MakeInt8(static_cast<int64_t>(snap.memtable_bytes)),
  };
  return {ProjectVirtualRow(full_row, projected_col_indices)};
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration (Live Runtime Stats & RockSQL Telemetry Views)
// -----------------------------------------------------------------------------

void RegisterRocksqlTelemetryViews(VirtualCatalogRegistry& registry) {
  registry.RegisterTable(VirtualTable{
      .name = "pg_stat_activity",
      .columns = kPgStatActivityCols,
      .estimate_rows = &EstimatePgStatActivityRows,
      .materialize = &MaterializePgStatActivity,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_locks",
      .columns = kPgLocksCols,
      .estimate_rows = &EstimatePgLocksRows,
      .materialize = &MaterializePgLocks,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_statistic_ext",
      .columns = kPgStatisticExtCols,
      .estimate_rows = &EstimatePgStatisticExtRows,
      .materialize = &MaterializePgStatisticExt,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_stats_ext",
      .columns = kPgStatsExtCols,
      .estimate_rows = &EstimatePgStatisticExtRows,
      .materialize = &MaterializePgStatsExt,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_memory_pools",
      .columns = kRocksqlMemoryPoolsCols,
      .estimate_rows = &EstimateRocksqlMemoryPoolsRows,
      .materialize = &MaterializeRocksqlMemoryPools,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_storage_stats",
      .columns = kRocksqlStorageStatsCols,
      .estimate_rows = &EstimateRocksqlSingleRow,
      .materialize = &MaterializeRocksqlStorageStats,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_spill_stats",
      .columns = kRocksqlSpillStatsCols,
      .estimate_rows = &EstimateRocksqlSingleRow,
      .materialize = &MaterializeRocksqlSpillStats,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_scheduler_stats",
      .columns = kRocksqlSchedulerStatsCols,
      .estimate_rows = &EstimateRocksqlSingleRow,
      .materialize = &MaterializeRocksqlSchedulerStats,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_columnar_replicas",
      .columns = kRocksqlColumnarReplicasCols,
      .estimate_rows = &EstimateRocksqlColumnarReplicasRows,
      .materialize = &MaterializeRocksqlColumnarReplicas,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_columnar_tables",
      .columns = kRocksqlColumnarTablesCols,
      .estimate_rows = &EstimateRocksqlColumnarTablesRows,
      .materialize = &MaterializeRocksqlColumnarTables,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_pax_encoding_stats",
      .columns = kRocksqlPaxEncodingStatsCols,
      .estimate_rows = &EstimateRocksqlPaxEncodingStatsRows,
      .materialize = &MaterializeRocksqlPaxEncodingStats,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_continuous_aggregates",
      .columns = kRocksqlContinuousAggregatesCols,
      .estimate_rows = &EstimateRocksqlContinuousAggregatesRows,
      .materialize = &MaterializeRocksqlContinuousAggregates,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_kv_stats",
      .columns = kRocksqlKvStatsCols,
      .estimate_rows = &EstimateRocksqlSingleRow,
      .materialize = &MaterializeRocksqlKvStats,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_vector_indexes",
      .columns = kRocksqlVectorIndexesCols,
      .estimate_rows = &EstimateRocksqlVectorIndexesRows,
      .materialize = &MaterializeRocksqlVectorIndexes,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_text_indexes",
      .columns = kRocksqlTextIndexesCols,
      .estimate_rows = &EstimateRocksqlTextIndexesRows,
      .materialize = &MaterializeRocksqlTextIndexes,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_graph_indexes",
      .columns = kRocksqlGraphIndexesCols,
      .estimate_rows = &EstimateRocksqlGraphIndexesRows,
      .materialize = &MaterializeRocksqlGraphIndexes,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_spatial_indexes",
      .columns = kRocksqlSpatialIndexesCols,
      .estimate_rows = &EstimateRocksqlSpatialIndexesRows,
      .materialize = &MaterializeRocksqlSpatialIndexes,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_notify_stats",
      .columns = kRocksqlNotifyStatsCols,
      .estimate_rows = &EstimateRocksqlSingleRow,
      .materialize = &MaterializeRocksqlNotifyStats,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_copy_stats",
      .columns = kRocksqlCopyStatsCols,
      .estimate_rows = &EstimateRocksqlSingleRow,
      .materialize = &MaterializeRocksqlCopyStats,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_log_stats",
      .columns = kRocksqlLogStatsCols,
      .estimate_rows = &EstimateRocksqlSingleRow,
      .materialize = &MaterializeRocksqlLogStats,
  });

  registry.RegisterTable(VirtualTable{
      .name = "rocksql_flight_recorder",
      .columns = kRocksqlFlightRecorderCols,
      .estimate_rows = &EstimateRocksqlFlightRecorderRows,
      .materialize = &MaterializeRocksqlFlightRecorder,
  });
}

}  // namespace rocksql::pg_catalog_detail
