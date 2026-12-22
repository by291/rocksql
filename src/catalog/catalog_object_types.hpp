#pragma once

// =============================================================================
// catalog/catalog_object_types.hpp — Non-Table Catalog Object Types
// =============================================================================
//
// Zero-cycle leaf header defining persistent records and DDL requests for
// non-table catalog objects:
//   - Sequences (`SequenceCatalogEntry`, `Create/AlterSequenceRequest`)
//   - Deferred physical drops (`DeferredDropEntry`, `ReclaimedDropResult`)
//   - Schemas (`SchemaCatalogEntry`)
//   - Views (`ViewColumnDef`, `ViewCatalogEntry`, `CreateViewRequest`)
//   - Materialized Views / CAGGs (`kInternalSchemaName`,
//     `MaterializedViewCatalogEntry`, `Create/AlterMaterializedViewRequest`,
//     `MatviewEpochState`)
//   - User-defined composite types (`CompositeTypeEntry`,
//     `CreateCompositeTypeRequest`)
//
// Included by `catalog/catalog_types.hpp` for backward compatibility; focused
// callers may include this header directly.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/types/cagg_types.hpp"
#include "common/types/type.hpp"

namespace rocksql {

// Persistent catalog metadata for a first-class PostgreSQL-compatible SEQUENCE
// object (standalone, `SERIAL`-backed, or `GENERATED AS IDENTITY`-backed).
struct SequenceCatalogEntry {
  uint32_t seq_id = 0;
  std::string schema_name = "public";
  std::string seq_name;
  LogicalType data_type{TypeId::INT8};  // INT4 or INT8
  int64_t increment = 1;
  int64_t min_value = 1;
  int64_t max_value = 9223372036854775807LL;
  int64_t start_value = 1;
  int64_t cache_size = 1;
  bool cycle = false;

  // Ownership link to `(table_id, col_id)` when owned by a table column
  // (`SERIAL`, `IDENTITY`, or `OWNED BY tbl.col`); both `0` when standalone.
  uint32_t owned_by_table_id = 0;
  uint32_t owned_by_col_id = 0;

  bool operator==(const SequenceCatalogEntry&) const = default;
};

// Input parameters for `Catalog::CreateSequence` / `CreateSequenceInTxn`.
struct CreateSequenceRequest {
  std::string schema_name = "public";
  std::string seq_name;
  bool if_not_exists = false;
  LogicalType data_type{TypeId::INT8};  // INT4 or INT8
  int64_t increment = 1;
  std::optional<int64_t> min_value;
  std::optional<int64_t> max_value;
  std::optional<int64_t> start_value;
  int64_t cache_size = 1;
  bool cycle = false;

  // Optional `OWNED BY tbl.col` target (resolved during `CreateSequence`).
  std::string owned_by_schema;
  std::string owned_by_table;
  std::string owned_by_col;

  // When true (set by SQL `Binder`), standalone `Catalog::CreateSequence`
  // strictly enforces that `schema_name` exists under `cache_mu_` (`3F000`).
  bool require_schema_exists = false;
};

// Input parameters for `Catalog::AlterSequence` / `AlterSequenceInTxn`.
struct AlterSequenceRequest {
  std::string schema_name = "public";
  std::string seq_name;
  bool if_exists = false;
  std::optional<LogicalType> data_type;
  std::optional<int64_t> increment;
  std::optional<int64_t> min_value;
  bool no_min_value = false;
  std::optional<int64_t> max_value;
  bool no_max_value = false;
  std::optional<int64_t> start_value;
  bool has_restart = false;
  std::optional<int64_t> restart_value;
  std::optional<int64_t> cache_size;
  std::optional<bool> cycle;
  bool has_owned_by = false;
  bool owned_by_none = false;
  std::string owned_by_schema;
  std::string owned_by_table;
  std::string owned_by_col;
};

// Persistent deferred physical drop record (`cf_sys["gc_drop:<20-digit-id>"]`).
//
// Why deferred physical drops exist:
//   Logical `DropTable` / `DropIndex` removes catalog metadata atomically and
//   persists the half-open `cf_data` / `cf_index` key ranges here together with
//   a monotonic `drop_ts` (advancing `global_ts` when a `TxnManager` is
//   attached). Physical `WriteBatch::DeleteRange` + targeted compaction are
//   deferred until `OldestActiveReadTs() >= drop_ts`, ensuring older active
//   snapshots never read across deleted ranges beneath their read timestamp
//   while still surviving crashes cleanly via `Catalog::Load()`.
struct DeferredDropEntry {
  uint64_t drop_id = 0;
  uint64_t drop_ts = 0;
  std::vector<std::pair<std::string, std::string>> data_delete_ranges;
  std::vector<RetiredSidecarArtifact> retired_sidecars;

  bool operator==(const DeferredDropEntry&) const = default;
};

// Result returned by `DeferredDropQueue::Reclaim` and
// `Catalog::ReclaimDeferredDrops`, capturing the count of reclaimed
// deferred-drop records, all half-open `[start, end)` key ranges committed
// via `DeleteRangeUdt`, and all reclaimed sidecar artifacts whose directory
// cleanup callbacks ran post-commit.
struct ReclaimedDropResult {
  size_t reclaimed_entries = 0;
  std::vector<std::pair<std::string, std::string>> ranges;
  std::vector<RetiredSidecarArtifact> retired_sidecars;

  bool operator==(const ReclaimedDropResult&) const = default;
};

// Persistent catalog metadata for a user-visible SQL schema (`cf_meta["schema:<id>"]`).
// Built-in `"public"` uses fixed `schema_id = 1` (PG OID `2200`); user-created
// schemas allocate monotonic IDs starting at `2` (PG OID `300'000'000 + id`).
struct SchemaCatalogEntry {
  uint32_t schema_id = 0;
  std::string schema_name;

  bool operator==(const SchemaCatalogEntry&) const = default;
};

// Resolved output column descriptor persisted on a `ViewCatalogEntry`.
struct ViewColumnDef {
  std::string name;
  LogicalType type;

  bool operator==(const ViewColumnDef&) const = default;
};

// Persistent catalog metadata for a read-only SQL `VIEW` (`cf_meta["view:<id>"]`).
//
// Stores the canonically deparsed SELECT SQL text (`query_sql`), the session
// `search_path` captured at creation/replacement time (`created_search_path`),
// and direct dependency IDs (`dep_table_ids`, `dep_view_ids`, `dep_table_cols`)
// so `DROP` / `ALTER TABLE` enforce PostgreSQL `RESTRICT` / `CASCADE` semantics
// and callers switching `search_path` never silently re-bind a view onto
// different tables.
struct ViewCatalogEntry {
  uint32_t view_id = 0;
  std::string schema_name = "public";
  std::string view_name;
  std::string query_sql;
  std::vector<ViewColumnDef> columns;
  std::vector<std::string> created_search_path;
  std::vector<uint32_t> dep_table_ids;
  std::vector<uint32_t> dep_view_ids;
  std::vector<std::pair<uint32_t, uint32_t>> dep_table_cols;
  std::vector<uint32_t> dep_type_ids;
  std::vector<uint32_t> dep_matview_ids;

  bool operator==(const ViewCatalogEntry&) const = default;
};

// Validated input passed to `Catalog::CreateViewInTxn` after binding and
// dependency extraction in `Binder::BindCreateView`.
struct CreateViewRequest {
  std::string schema_name;
  std::string view_name;
  bool or_replace = false;
  std::string query_sql;
  std::vector<ViewColumnDef> columns;
  std::vector<std::string> created_search_path;
  std::vector<uint32_t> dep_table_ids;
  std::vector<uint32_t> dep_view_ids;
  std::vector<std::pair<uint32_t, uint32_t>> dep_table_cols;
  std::vector<uint32_t> dep_type_ids;
  std::vector<uint32_t> dep_matview_ids;
};

// Reserved internal schema name hosting hidden Continuous Aggregate backing
// `TIERED` partitioned tables (`__cagg_<matview_id>`). Created lazily inside
// the first `CREATE MATERIALIZED VIEW` transaction via `AllocateSchemaId()`.
inline constexpr std::string_view kInternalSchemaName = "pg_rocksql_internal";

// Persistent catalog metadata for an Incremental Continuous Aggregate
// (`CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...)`, `pg_class`
// `relkind = 'm'`), stored in `cf_meta` under `KeyCodec::kMetaMatviewKind`.
struct MaterializedViewCatalogEntry {
  uint32_t matview_id = 0;
  uint32_t schema_id = 0;
  std::string schema_name = "public";
  std::string view_name;

  // Canonically deparsed defining `SELECT` query and resolved base source
  // relation (standalone or partitioned parent table).
  std::string query_sql;
  uint32_t source_table_id = 0;
  std::string source_schema_name;
  std::string source_table_name;
  std::vector<uint32_t> dep_source_col_ids;

  // Hidden internal keyless `TIERED` range-partitioned backing table in
  // `pg_rocksql_internal` (`__cagg_<matview_id>`).
  uint32_t backing_table_id = 0;
  std::string backing_table_name;

  // Output column definitions (matching the backing table's user columns).
  std::vector<ViewColumnDef> columns;
  CaggBucketSpec bucket_spec;
  ContinuousAggPolicy policy;

  // Incremental materialization state (`bucket < materialized_watermark` is
  // durably materialized in `backing_table`).
  bool is_populated = false;
  bool has_materialized_watermark = false;
  int64_t materialized_watermark = 0;
  uint64_t last_refresh_commit_ts = 0;
  int64_t last_refresh_wall_us = 0;

  // 0-based ordinals of non-bucket `GROUP BY` columns used to build the
  // backing table's `columnar_order_by = 'bucket[, group_keys...]'`.
  std::vector<uint32_t> group_key_col_indices;

  bool operator==(const MaterializedViewCatalogEntry&) const = default;
};

// Validated input passed to `Catalog::CreateMaterializedViewInTxn`.
struct CreateMaterializedViewRequest {
  std::string schema_name;
  std::string view_name;
  bool if_not_exists = false;
  std::string query_sql;
  uint32_t source_table_id = 0;
  std::string source_schema_name;
  std::string source_table_name;
  std::vector<uint32_t> dep_source_col_ids;
  std::vector<ViewColumnDef> columns;
  CaggBucketSpec bucket_spec;
  ContinuousAggPolicy policy;
  std::vector<uint32_t> group_key_col_indices;
};

// Per-materialized-view 2-epoch state separating structural/reloption changes
// (`schema_epoch`) from periodic incremental watermark advances
// (`watermark_epoch`).
struct MatviewEpochState {
  uint64_t schema_epoch = 1;
  uint64_t watermark_epoch = 1;

  bool operator==(const MatviewEpochState&) const = default;
};

// Online reloption patch passed to `Catalog::AlterMaterializedViewInTxn`.
struct AlterMaterializedViewRequest {
  std::string schema_name;
  std::string view_name;
  bool if_exists = false;
  std::optional<bool> set_realtime;
  std::optional<int64_t> set_refresh_interval_ms;
  std::optional<int64_t> set_refresh_lag_units;
  bool update_columnar_tier_after = false;
  bool has_columnar_tier_after = false;
  int32_t tier_after_months = 0;
  int32_t tier_after_days = 0;
  int64_t tier_after_micros = 0;
  bool update_retention = false;
  bool has_retention = false;
  int32_t retention_months = 0;
  int32_t retention_days = 0;
  int64_t retention_micros = 0;
};

// Persistent catalog metadata for a user-defined composite (`STRUCT`) type
// created via `CREATE TYPE [schema.]name AS (field1 type1, ...)` and stored
// under `cf_meta["type:<type_id>"]`.
//
// `type_id` is allocated monotonically starting at `Catalog::kFirstUserTypeId`
// (`20000`) so user composite OIDs never collide with built-in PostgreSQL
// `pg_type.oid` entries (`<= 10000`).
struct CompositeTypeEntry {
  uint32_t type_id = 0;
  std::string schema_name = "public";
  std::string type_name;
  std::vector<StructField> fields;

  // Returns the canonical `LogicalType::Struct(...)` corresponding to this
  // persisted composite type.
  [[nodiscard]] LogicalType ToLogicalType() const {
    return LogicalType::Struct(fields, type_name, type_id);
  }

  bool operator==(const CompositeTypeEntry&) const = default;
};

// Validated input passed to `Catalog::CreateCompositeTypeInTxn`.
struct CreateCompositeTypeRequest {
  std::string schema_name;
  std::string type_name;
  std::vector<StructField> fields;
};

}  // namespace rocksql
