// =============================================================================
// catalog/pg_catalog/live_tables.cpp — Live Catalog-Backed Virtual Relations
// =============================================================================
//
// Defines the live `pg_catalog` relations synthesized on demand from
// `Catalog::ListTables()`, `Catalog::ListCompositeTypes()`,
// `Catalog::GetTableStats()`, `Catalog::session_registry()`,
// `Catalog::lock_manager()`, and `Catalog::ssi_manager()`:
//
//   0. `pg_namespace`     — live schemas
//   0b.`pg_type`          — built-in scalar/array/record + user composite types
//   1. `pg_class`         — user tables, primary-key indexes, secondary indexes
//   2. `pg_attribute`     — user-visible columns and PostgreSQL type flags
//   3. `pg_index`         — primary-key and secondary index key metadata
//   4. `pg_stat_activity` — live session states, timestamps, XIDs, and queries
//   5. `pg_locks`         — live row-level locks & SSI `SIReadLock` predicates
//   6. `pg_attrdef`            — column default expressions
//   7. `pg_constraint`         — PK, UNIQUE, CHECK, FK constraints
//   8. `pg_views`              — user views
//   8b.`pg_sequence`           — sequence metadata (`\d` / `\d+` on sequences)
//   8c.`pg_depend`             — owned-sequence dependency links (`SERIAL`/identity)
//   9. `pg_statistic_ext`      — extended statistics definitions
//  10. `pg_stats_ext`          — formatted extended statistics summaries
//  11. `rocksql_memory_pools`    — live memory pool tier usage & elastic cache
//  12. `rocksql_storage_stats`   — live RocksDB cache, WBM, compaction, & GC watermarks
//  13. `rocksql_spill_stats`        — live spill block, disk quota, & rate-limit telemetry
//  14. `rocksql_scheduler_stats`    — live MLFQ scheduler cores, queues, demotions & yields
//  15. `rocksql_columnar_replicas`  — live per-table native PAX columnar replica stats
//  16. `rocksql_log_stats`          — live structured logging configuration & counters
//  17. `rocksql_flight_recorder`    — live lock-free in-memory Flight Recorder events
//
// Each relation keeps its column schema, row-count estimator, and row
// synthesizer immediately adjacent so column alignment can be verified at a
// single glance.
// =============================================================================

#include "catalog/pg_catalog_virtual.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/engine_telemetry.hpp"
#include "common/flight_recorder.hpp"
#include "common/logging.hpp"
#include "common/session_activity.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"

namespace rocksql::pg_catalog_detail {
namespace {

// Shared cardinality estimate for live catalog-proportional relations
// (`pg_class`, `pg_attribute`, `pg_index`).
double EstimateLiveCatalogRows(const CatalogView& catalog) noexcept {
  const size_t rel_count =
      (static_cast<bool>(catalog))
          ? (catalog.ListTables().size() + catalog.ListViews().size())
          : 4u;
  return std::max(1.0, static_cast<double>(rel_count * 4u));
}

// Resolves a schema name to its live PostgreSQL `pg_namespace.oid` (`11` for
// `pg_catalog`, `2200` for `public`, `300'000'000 + schema_id` for user
// schemas, falling back to `kPublicNsOid` if absent).
int64_t ResolveNamespaceOid(const CatalogView& catalog,
                            std::string_view schema_name) {
  if (const auto oid = catalog.GetSchemaOid(schema_name); oid.has_value()) {
    return *oid;
  }
  return (schema_name == Catalog::kPgCatalogSchema) ? kPgCatalogNsOid
                                                    : kPublicNsOid;
}

// =============================================================================
// 0. pg_namespace (live catalog-backed schemas)
// =============================================================================

const VirtualColumnDef kPgNamespaceCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"nspname", LogicalType{TypeId::TEXT}},
    {"nspowner", LogicalType{TypeId::INT8}},
    {"nspacl", LogicalType::Array(LogicalType{TypeId::TEXT})},
};

double EstimatePgNamespaceRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 2.0;
  }
  return 1.0 + static_cast<double>(catalog.ListSchemas().size());
}

std::vector<std::vector<Value>> MaterializePgNamespace(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  const LogicalType text_arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});

  // Always emit built-in `pg_catalog` (OID 11).
  const std::vector<Value> pg_cat = {
      Value::MakeInt8(kPgCatalogNsOid), Value::MakeText("pg_catalog"),
      Value::MakeInt8(kDefaultOwnerOid), Value::Null(text_arr_t)};
  rows.push_back(ProjectVirtualRow(pg_cat, projected_col_indices));

  if (!catalog) {
    const std::vector<Value> pub = {
        Value::MakeInt8(kPublicNsOid), Value::MakeText("public"),
        Value::MakeInt8(kDefaultOwnerOid), Value::Null(text_arr_t)};
    rows.push_back(ProjectVirtualRow(pub, projected_col_indices));
    return rows;
  }

  for (const SchemaCatalogEntry& sch : catalog.ListSchemas()) {
    const std::vector<Value> row = {
        Value::MakeInt8(PgSchemaOid(sch.schema_id)),
        Value::MakeText(sch.schema_name),
        Value::MakeInt8(kDefaultOwnerOid),
        Value::Null(text_arr_t),
    };
    rows.push_back(ProjectVirtualRow(row, projected_col_indices));
  }

  return rows;
}

// =============================================================================
// 0b. pg_type (built-in scalar/array/record + live user composite types)
// =============================================================================

const VirtualColumnDef kPgTypeCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"typname", LogicalType{TypeId::TEXT}},
    {"typnamespace", LogicalType{TypeId::INT8}},
    {"typowner", LogicalType{TypeId::INT8}},
    {"typlen", LogicalType{TypeId::INT4}},
    {"typbyval", LogicalType{TypeId::BOOLEAN}},
    {"typtype", LogicalType{TypeId::TEXT}},
    {"typcategory", LogicalType{TypeId::TEXT}},
    {"typispreferred", LogicalType{TypeId::BOOLEAN}},
    {"typisdefined", LogicalType{TypeId::BOOLEAN}},
    {"typdelim", LogicalType{TypeId::TEXT}},
    {"typrelid", LogicalType{TypeId::INT8}},
    {"typelem", LogicalType{TypeId::INT8}},
    {"typarray", LogicalType{TypeId::INT8}},
    {"typcollation", LogicalType{TypeId::INT8}},
};

struct PgTypeSeed {
  int64_t oid;
  const char* name;
  int32_t len;
  bool byval;
  const char* typtype;
  const char* category;
  bool preferred;
  int64_t typelem;
  int64_t typarray;
  int64_t collation;
};

constexpr PgTypeSeed kBuiltinPgTypes[] = {
    // 16 built-in scalar types.
    {16, "bool", 1, true, "b", "B", true, 0, 1000, 0},
    {17, "bytea", -1, false, "b", "U", false, 0, 1001, 0},
    {18, "char", 1, true, "b", "Z", false, 0, 0, 0},
    {19, "name", 64, false, "b", "S", false, 0, 0, kDefaultCollationOid},
    {20, "int8", 8, true, "b", "N", false, 0, 1016, 0},
    {23, "int4", 4, true, "b", "N", false, 0, 1007, 0},
    {25, "text", -1, false, "b", "S", true, 0, 1009, kDefaultCollationOid},
    {26, "oid", 4, true, "b", "N", true, 0, 0, 0},
    {701, "float8", 8, true, "b", "N", true, 0, 1022, 0},
    {1082, "date", 4, true, "b", "D", false, 0, 1182, 0},
    {1114, "timestamp", 8, true, "b", "D", false, 0, 1115, 0},
    {1184, "timestamptz", 8, true, "b", "D", true, 0, 1185, 0},
    {1186, "interval", 16, false, "b", "T", true, 0, 1187, 0},
    {1700, "numeric", -1, false, "b", "N", false, 0, 1231, 0},
    {2950, "uuid", 16, false, "b", "U", false, 0, 2951, 0},
    {3802, "jsonb", -1, false, "b", "U", false, 0, 3807, 0},
    {LogicalType::kVectorPgOid, "vector", -1, false, "b", "U", false, 0,
     LogicalType::kVectorArrayPgOid, 0},
    // 14 built-in array types.
    {1000, "_bool", -1, false, "b", "A", false, 16, 0, 0},
    {1001, "_bytea", -1, false, "b", "A", false, 17, 0, 0},
    {1007, "_int4", -1, false, "b", "A", false, 23, 0, 0},
    {1009, "_text", -1, false, "b", "A", false, 25, 0, kDefaultCollationOid},
    {1016, "_int8", -1, false, "b", "A", false, 20, 0, 0},
    {1022, "_float8", -1, false, "b", "A", false, 701, 0, 0},
    {1115, "_timestamp", -1, false, "b", "A", false, 1114, 0, 0},
    {1182, "_date", -1, false, "b", "A", false, 1082, 0, 0},
    {1185, "_timestamptz", -1, false, "b", "A", false, 1184, 0, 0},
    {1187, "_interval", -1, false, "b", "A", false, 1186, 0, 0},
    {1231, "_numeric", -1, false, "b", "A", false, 1700, 0, 0},
    {2951, "_uuid", -1, false, "b", "A", false, 2950, 0, 0},
    {3807, "_jsonb", -1, false, "b", "A", false, 3802, 0, 0},
    {LogicalType::kVectorArrayPgOid, "_vector", -1, false, "b", "A", false,
     LogicalType::kVectorPgOid, 0, 0},
    // 2 built-in record pseudo-types.
    {2249, "record", -1, false, "p", "P", false, 0, 2287, 0},
    {2287, "_record", -1, false, "p", "P", false, 2249, 0, 0},
};

double EstimatePgTypeRows(const CatalogView& catalog) noexcept {
  const size_t base = std::size(kBuiltinPgTypes);
  if (!catalog) {
    return static_cast<double>(base);
  }
  return static_cast<double>(base + catalog.ListCompositeTypes().size());
}

std::vector<std::vector<Value>> MaterializePgType(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  rows.reserve(std::size(kBuiltinPgTypes));

  for (const PgTypeSeed& t : kBuiltinPgTypes) {
    const std::vector<Value> full_row = {
        Value::MakeInt8(t.oid),
        Value::MakeText(t.name),
        Value::MakeInt8(kPgCatalogNsOid),
        Value::MakeInt8(kDefaultOwnerOid),
        Value::MakeInt4(t.len),
        Value::MakeBool(t.byval),
        Value::MakeText(t.typtype),
        Value::MakeText(t.category),
        Value::MakeBool(t.preferred),
        Value::MakeBool(true),
        Value::MakeText(","),
        Value::MakeInt8(0),
        Value::MakeInt8(t.typelem),
        Value::MakeInt8(t.typarray),
        Value::MakeInt8(t.collation),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }

  if (static_cast<bool>(catalog)) {
    for (const auto& entry : catalog.ListCompositeTypes()) {
      if (entry == nullptr) {
        continue;
      }
      const int64_t ns_oid = ResolveNamespaceOid(catalog, entry->schema_name);
      const std::vector<Value> full_row = {
          Value::MakeInt8(static_cast<int64_t>(entry->type_id)),
          Value::MakeText(entry->type_name),
          Value::MakeInt8(ns_oid),
          Value::MakeInt8(kDefaultOwnerOid),
          Value::MakeInt4(-1),
          Value::MakeBool(false),
          Value::MakeText("c"),
          Value::MakeText("C"),
          Value::MakeBool(false),
          Value::MakeBool(true),
          Value::MakeText(","),
          Value::MakeInt8(0),
          Value::MakeInt8(0),
          Value::MakeInt8(0),
          Value::MakeInt8(0),
      };
      rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
    }
  }

  return rows;
}

// =============================================================================
// 1. pg_class
// =============================================================================

const VirtualColumnDef kPgClassCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"relname", LogicalType{TypeId::TEXT}},
    {"relnamespace", LogicalType{TypeId::INT8}},
    {"reltype", LogicalType{TypeId::INT8}},
    {"reloftype", LogicalType{TypeId::INT8}},
    {"relowner", LogicalType{TypeId::INT8}},
    {"relam", LogicalType{TypeId::INT8}},
    {"relfilenode", LogicalType{TypeId::INT8}},
    {"reltablespace", LogicalType{TypeId::INT8}},
    {"relpages", LogicalType{TypeId::INT4}},
    {"reltuples", LogicalType{TypeId::FLOAT8}},
    {"relallvisible", LogicalType{TypeId::INT4}},
    {"reltoastrelid", LogicalType{TypeId::INT8}},
    {"relhasindex", LogicalType{TypeId::BOOLEAN}},
    {"relisshared", LogicalType{TypeId::BOOLEAN}},
    {"relpersistence", LogicalType{TypeId::TEXT}},
    {"relkind", LogicalType{TypeId::TEXT}},
    {"relnatts", LogicalType{TypeId::INT4}},
    {"relchecks", LogicalType{TypeId::INT4}},
    {"relhasrules", LogicalType{TypeId::BOOLEAN}},
    {"relhastriggers", LogicalType{TypeId::BOOLEAN}},
    {"relhassubclass", LogicalType{TypeId::BOOLEAN}},
    {"relrowsecurity", LogicalType{TypeId::BOOLEAN}},
    {"relforcerowsecurity", LogicalType{TypeId::BOOLEAN}},
    {"relispopulated", LogicalType{TypeId::BOOLEAN}},
    {"relreplident", LogicalType{TypeId::TEXT}},
    {"relispartition", LogicalType{TypeId::BOOLEAN}},
    {"relrewrite", LogicalType{TypeId::INT8}},
    {"relfrozenxid", LogicalType{TypeId::INT8}},
    {"relminmxid", LogicalType{TypeId::INT8}},
    {"reloptions", LogicalType::Array(LogicalType{TypeId::TEXT})},
    {"relpartbound", LogicalType{TypeId::TEXT}},
};

Value MakeTableRelOptionsArray(const TableCatalogEntry& tbl) {
  const LogicalType text_arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});
  if (!tbl.columnar_replica.has_value()) {
    return Value::Null(text_arr_t);
  }
  const ColumnarReplicaSpec& spec = *tbl.columnar_replica;
  const char* comp_name = "zstd";
  switch (spec.compression) {
    case ColumnarCompression::ZSTD:
      comp_name = "zstd";
      break;
    case ColumnarCompression::LZ4:
      comp_name = "lz4";
      break;
    case ColumnarCompression::NONE:
      comp_name = "none";
      break;
  }
  std::vector<Value> elems;
  elems.reserve(3);
  elems.push_back(Value::MakeText("columnar_replica=on"));
  elems.push_back(
      Value::MakeText(std::string("columnar_compression=") + comp_name));
  elems.push_back(Value::MakeText("columnar_row_group_rows=" +
                                  std::to_string(spec.row_group_target_rows)));
  return Value::MakeArray(text_arr_t, std::move(elems));
}

std::vector<Value> MakePgClassRow(
    int64_t oid, const std::string& relname, int64_t relnamespace,
    int64_t relam, bool relhasindex, std::string relkind, int32_t relnatts,
    int32_t relchecks, double reltuples, std::string relreplident,
    std::optional<Value> reloptions = std::nullopt) {
  const LogicalType text_arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});
  return {
      Value::MakeInt8(oid),
      Value::MakeText(relname),
      Value::MakeInt8(relnamespace),
      Value::MakeInt8(0),  // reltype
      Value::MakeInt8(0),  // reloftype
      Value::MakeInt8(kDefaultOwnerOid),
      Value::MakeInt8(relam),
      Value::MakeInt8(oid),  // relfilenode
      Value::MakeInt8(0),    // reltablespace
      Value::MakeInt4(0),    // relpages
      Value::MakeFloat8(reltuples),
      Value::MakeInt4(0),  // relallvisible
      Value::MakeInt8(0),  // reltoastrelid
      Value::MakeBool(relhasindex),
      Value::MakeBool(false),  // relisshared
      Value::MakeText("p"),    // relpersistence
      Value::MakeText(std::move(relkind)),
      Value::MakeInt4(relnatts),
      Value::MakeInt4(relchecks),
      Value::MakeBool(false),  // relhasrules
      Value::MakeBool(false),  // relhastriggers
      Value::MakeBool(false),  // relhassubclass
      Value::MakeBool(false),  // relrowsecurity
      Value::MakeBool(false),  // relforcerowsecurity
      Value::MakeBool(true),   // relispopulated
      Value::MakeText(std::move(relreplident)),
      Value::MakeBool(false),  // relispartition
      Value::MakeInt8(0),      // relrewrite
      Value::MakeInt8(0),      // relfrozenxid
      Value::MakeInt8(0),      // relminmxid
      reloptions.has_value() ? std::move(*reloptions)
                             : Value::Null(text_arr_t),  // reloptions
      Value::Null(LogicalType{TypeId::TEXT}),            // relpartbound
  };
}

std::vector<std::vector<Value>> MaterializePgClass(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }

    const int64_t ns_oid = ResolveNamespaceOid(catalog, tbl->schema_name);
    const bool has_pk = HasExplicitPrimaryKey(*tbl);
    const bool has_index = has_pk || !tbl->indexes.empty();
    const int32_t natts = static_cast<int32_t>(VirtualUserColumnCount(*tbl));
    const int32_t nchecks = static_cast<int32_t>(tbl->check_constraints.size());

    double reltuples = 0.0;
    if (const auto stats = catalog.GetTableStats(tbl->table_id);
        stats != nullptr) {
      reltuples = static_cast<double>(stats->row_count);
    }

    // Emit the table relation itself (`relkind = 'r'`).
    const std::vector<Value> tbl_row =
        MakePgClassRow(PgTableOid(tbl->table_id), tbl->table_name, ns_oid,
                       kHeapAmOid, has_index, "r", natts, nchecks, reltuples,
                       "d", MakeTableRelOptionsArray(*tbl));
    rows.push_back(ProjectVirtualRow(tbl_row, projected_col_indices));

    // Emit the explicit primary-key index (`relkind = 'i'`) when present,
    // using `EffectivePkName()` so custom and rename-frozen PK names match PG.
    if (has_pk) {
      const std::vector<Value> pk_row = MakePgClassRow(
          PgPkIndexOid(tbl->table_id), tbl->EffectivePkName(), ns_oid,
          kBtreeAmOid, false, "i",
          static_cast<int32_t>(tbl->pk_col_indices.size()), 0, reltuples, "n");
      rows.push_back(ProjectVirtualRow(pk_row, projected_col_indices));
    }

    // Emit each secondary index (`relkind = 'i'`).
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      const int64_t am_oid =
          idx.IsHnsw()
              ? kHnswAmOid
              : (idx.IsBm25()
                     ? kBm25AmOid
                     : (idx.IsTrigram() ? kTrigramAmOid : kBtreeAmOid));
      std::optional<Value> idx_reloptions;
      if (idx.IsHnsw()) {
        std::vector<Value> opts;
        opts.push_back(
            Value::MakeText("m=" + std::to_string(idx.hnsw_spec->m)));
        opts.push_back(
            Value::MakeText("ef_construction=" +
                            std::to_string(idx.hnsw_spec->ef_construction)));
        if (idx.hnsw_spec->quantization != VectorQuantization::NONE) {
          opts.push_back(Value::MakeText("quantization=" +
                                         std::string(VectorQuantizationName(
                                             idx.hnsw_spec->quantization))));
        }
        idx_reloptions = Value::MakeArray(
            LogicalType::Array(LogicalType{TypeId::TEXT}), std::move(opts));
      } else if (idx.IsTrigram()) {
        std::vector<Value> opts;
        opts.push_back(Value::MakeText(
            fmt::format("gram_size={}", idx.trigram_spec->gram_size)));
        opts.push_back(Value::MakeText(idx.trigram_spec->cjk_bigram
                                           ? "cjk_bigram=true"
                                           : "cjk_bigram=false"));
        idx_reloptions = Value::MakeArray(
            LogicalType::Array(LogicalType{TypeId::TEXT}), std::move(opts));
      } else if (idx.IsBm25()) {
        std::vector<Value> opts;
        opts.push_back(Value::MakeText(
            "tokenizer=" +
            std::string(TextTokenizerName(idx.bm25_spec->tokenizer))));
        opts.push_back(
            Value::MakeText(fmt::format("k1={:g}", idx.bm25_spec->k1)));
        opts.push_back(
            Value::MakeText(fmt::format("b={:g}", idx.bm25_spec->b)));
        std::string weights_str = "weights=";
        for (size_t wi = 0; wi < idx.bm25_spec->field_weights.size(); ++wi) {
          if (wi > 0) {
            weights_str.push_back(',');
          }
          weights_str += fmt::format("{:g}", idx.bm25_spec->field_weights[wi]);
        }
        opts.push_back(Value::MakeText(std::move(weights_str)));
        idx_reloptions = Value::MakeArray(
            LogicalType::Array(LogicalType{TypeId::TEXT}), std::move(opts));
      } else if (idx.IsTrigram()) {
        std::vector<Value> opts;
        opts.push_back(Value::MakeText(
            fmt::format("gram_size={}", idx.trigram_spec->gram_size)));
        opts.push_back(Value::MakeText(idx.trigram_spec->cjk_bigram
                                           ? "cjk_bigram=true"
                                           : "cjk_bigram=false"));
        idx_reloptions = Value::MakeArray(
            LogicalType::Array(LogicalType{TypeId::TEXT}), std::move(opts));
      }
      const std::vector<Value> idx_row = MakePgClassRow(
          PgIndexOid(idx.index_id), idx.index_name, ns_oid, am_oid, false, "i",
          static_cast<int32_t>(idx.key_columns.size()), 0, reltuples, "n",
          std::move(idx_reloptions));
      rows.push_back(ProjectVirtualRow(idx_row, projected_col_indices));
    }
  }

  // Emit every sequence (`relkind = 'S'`) with its deterministic
  // `PgSequenceOid(seq_id)`.
  for (const SequenceCatalogEntry& seq : catalog.ListSequences()) {
    const int64_t ns_oid = ResolveNamespaceOid(catalog, seq.schema_name);
    const std::vector<Value> seq_row =
        MakePgClassRow(PgSequenceOid(seq.seq_id), seq.seq_name, ns_oid, 0,
                       false, "S", 3, 0, 1.0, "n");
    rows.push_back(ProjectVirtualRow(seq_row, projected_col_indices));
  }

  // Emit every read-only view (`relkind = 'v'`) with `PgViewOid(view_id)`.
  for (const auto& view : catalog.ListViews()) {
    if (view == nullptr) {
      continue;
    }
    const int64_t ns_oid = ResolveNamespaceOid(catalog, view->schema_name);
    const std::vector<Value> view_row = MakePgClassRow(
        PgViewOid(view->view_id), view->view_name, ns_oid, /*relam=*/0,
        /*relhasindex=*/false, "v", static_cast<int32_t>(view->columns.size()),
        /*relchecks=*/0, /*reltuples=*/0.0, "n");
    rows.push_back(ProjectVirtualRow(view_row, projected_col_indices));
  }

  return rows;
}

// =============================================================================
// 2. pg_attribute
// =============================================================================

const VirtualColumnDef kPgAttributeCols[] = {
    {"attrelid", LogicalType{TypeId::INT8}},
    {"attname", LogicalType{TypeId::TEXT}},
    {"atttypid", LogicalType{TypeId::INT8}},
    {"attstattarget", LogicalType{TypeId::INT4}},
    {"attlen", LogicalType{TypeId::INT4}},
    {"attnum", LogicalType{TypeId::INT4}},
    {"attndims", LogicalType{TypeId::INT4}},
    {"attcacheoff", LogicalType{TypeId::INT4}},
    {"atttypmod", LogicalType{TypeId::INT4}},
    {"attbyval", LogicalType{TypeId::BOOLEAN}},
    {"attalign", LogicalType{TypeId::TEXT}},
    {"attstorage", LogicalType{TypeId::TEXT}},
    {"attcompression", LogicalType{TypeId::TEXT}},
    {"attnotnull", LogicalType{TypeId::BOOLEAN}},
    {"atthasdef", LogicalType{TypeId::BOOLEAN}},
    {"atthasmissing", LogicalType{TypeId::BOOLEAN}},
    {"attidentity", LogicalType{TypeId::TEXT}},
    {"attgenerated", LogicalType{TypeId::TEXT}},
    {"attisdropped", LogicalType{TypeId::BOOLEAN}},
    {"attislocal", LogicalType{TypeId::BOOLEAN}},
    {"attinhcount", LogicalType{TypeId::INT4}},
    {"attcollation", LogicalType{TypeId::INT8}},
};

struct PgAttributeMeta {
  int32_t attlen = -1;
  int32_t atttypmod = -1;
  bool attbyval = false;
  const char* attalign = "i";
  const char* attstorage = "p";
  int64_t attcollation = 0;
};

PgAttributeMeta BuildPgAttributeMeta(const LogicalType& type) noexcept {
  PgAttributeMeta meta;
  switch (type.id) {
    case TypeId::BOOLEAN:
      meta.attlen = 1;
      meta.attbyval = true;
      meta.attalign = "c";
      break;
    case TypeId::INT4:
    case TypeId::DATE:
      meta.attlen = 4;
      meta.attbyval = true;
      meta.attalign = "i";
      break;
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      meta.attlen = 8;
      meta.attbyval = true;
      meta.attalign = "d";
      break;
    case TypeId::INTERVAL:
      meta.attlen = 16;
      meta.attbyval = false;
      meta.attalign = "d";
      break;
    case TypeId::UUID:
      meta.attlen = 16;
      meta.attbyval = false;
      meta.attalign = "c";
      break;
    case TypeId::BYTEA:
    case TypeId::JSONB:
      meta.attlen = -1;
      meta.attbyval = false;
      meta.attalign = "i";
      meta.attstorage = "x";
      break;
    case TypeId::VECTOR:
      meta.attlen = -1;
      meta.attbyval = false;
      meta.attalign = "i";
      meta.attstorage = "x";
      meta.atttypmod =
          (type.vector_dim > 0) ? static_cast<int32_t>(type.vector_dim) : -1;
      break;
    case TypeId::TEXT:
      meta.attlen = -1;
      meta.attbyval = false;
      meta.attalign = "i";
      meta.attstorage = "x";
      meta.attcollation = kDefaultCollationOid;
      break;
    case TypeId::NUMERIC: {
      meta.attlen = -1;
      meta.attbyval = false;
      meta.attalign = "i";
      meta.attstorage = "m";
      const uint8_t p = (type.precision > 0)
                            ? type.precision
                            : LogicalType::kDefaultNumericPrecision;
      const uint8_t s =
          (type.precision > 0) ? type.scale : LogicalType::kDefaultNumericScale;
      meta.atttypmod = EncodeNumericTypmod(p, s);
      break;
    }
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      meta.attlen = -1;
      meta.attbyval = false;
      meta.attalign = "d";
      meta.attstorage = "x";
      break;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      break;
  }
  return meta;
}

int32_t ComputeArrayDims(const LogicalType& type) noexcept {
  int32_t dims = 0;
  const LogicalType* cur = &type;
  while (cur->id == TypeId::ARRAY) {
    ++dims;
    cur = &cur->ArrayElemType();
  }
  return dims;
}

std::vector<std::vector<Value>> MaterializePgAttribute(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }

    const int64_t rel_oid = PgTableOid(tbl->table_id);
    const uint32_t user_cols = VirtualUserColumnCount(*tbl);

    for (uint32_t i = 0; i < user_cols; ++i) {
      const ColumnDef& col = tbl->columns[i];
      const PgAttributeMeta meta = BuildPgAttributeMeta(col.type);

      const bool has_def = col.default_expr_sql.has_value();
      const char* attidentity_str = "";
      if (col.identity == IdentityKind::ALWAYS) {
        attidentity_str = "a";
      } else if (col.identity == IdentityKind::BY_DEFAULT) {
        attidentity_str = "d";
      }

      const std::vector<Value> full_row = {
          Value::MakeInt8(rel_oid),
          Value::MakeText(col.name),
          Value::MakeInt8(static_cast<int64_t>(col.type.PgOid())),
          Value::MakeInt4(-1),  // attstattarget
          Value::MakeInt4(meta.attlen),
          Value::MakeInt4(static_cast<int32_t>(i + 1)),  // 1-based attnum
          Value::MakeInt4(ComputeArrayDims(col.type)),   // attndims
          Value::MakeInt4(-1),                           // attcacheoff
          Value::MakeInt4(meta.atttypmod),
          Value::MakeBool(meta.attbyval),
          Value::MakeText(meta.attalign),
          Value::MakeText(meta.attstorage),
          Value::MakeText(""),  // attcompression
          Value::MakeBool(!col.nullable),
          Value::MakeBool(has_def),          // atthasdef
          Value::MakeBool(false),            // atthasmissing
          Value::MakeText(attidentity_str),  // attidentity
          Value::MakeText(""),               // attgenerated
          Value::MakeBool(false),            // attisdropped
          Value::MakeBool(true),             // attislocal
          Value::MakeInt4(0),                // attinhcount
          Value::MakeInt8(meta.attcollation),
      };
      rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
    }
  }

  // Emit output columns for every view (`attrelid = PgViewOid(view_id)`).
  for (const auto& view : catalog.ListViews()) {
    if (view == nullptr) {
      continue;
    }
    const int64_t rel_oid = PgViewOid(view->view_id);
    for (size_t i = 0; i < view->columns.size(); ++i) {
      const ViewColumnDef& col = view->columns[i];
      const PgAttributeMeta meta = BuildPgAttributeMeta(col.type);

      const std::vector<Value> full_row = {
          Value::MakeInt8(rel_oid),
          Value::MakeText(col.name),
          Value::MakeInt8(static_cast<int64_t>(col.type.PgOid())),
          Value::MakeInt4(-1),  // attstattarget
          Value::MakeInt4(meta.attlen),
          Value::MakeInt4(static_cast<int32_t>(i + 1)),  // 1-based attnum
          Value::MakeInt4(ComputeArrayDims(col.type)),   // attndims
          Value::MakeInt4(-1),                           // attcacheoff
          Value::MakeInt4(meta.atttypmod),
          Value::MakeBool(meta.attbyval),
          Value::MakeText(meta.attalign),
          Value::MakeText(meta.attstorage),
          Value::MakeText(""),     // attcompression
          Value::MakeBool(false),  // attnotnull
          Value::MakeBool(false),  // atthasdef
          Value::MakeBool(false),  // atthasmissing
          Value::MakeText(""),     // attidentity
          Value::MakeText(""),     // attgenerated
          Value::MakeBool(false),  // attisdropped
          Value::MakeBool(true),   // attislocal
          Value::MakeInt4(0),      // attinhcount
          Value::MakeInt8(meta.attcollation),
      };
      rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
    }
  }

  return rows;
}

// =============================================================================
// 3. pg_index
// =============================================================================

const VirtualColumnDef kPgIndexCols[] = {
    {"indexrelid", LogicalType{TypeId::INT8}},
    {"indrelid", LogicalType{TypeId::INT8}},
    {"indnatts", LogicalType{TypeId::INT4}},
    {"indnkeyatts", LogicalType{TypeId::INT4}},
    {"indisunique", LogicalType{TypeId::BOOLEAN}},
    {"indnullsnotdistinct", LogicalType{TypeId::BOOLEAN}},
    {"indisprimary", LogicalType{TypeId::BOOLEAN}},
    {"indisexclusion", LogicalType{TypeId::BOOLEAN}},
    {"indimmediate", LogicalType{TypeId::BOOLEAN}},
    {"indisclustered", LogicalType{TypeId::BOOLEAN}},
    {"indisvalid", LogicalType{TypeId::BOOLEAN}},
    {"indcheckxmin", LogicalType{TypeId::BOOLEAN}},
    {"indisready", LogicalType{TypeId::BOOLEAN}},
    {"indislive", LogicalType{TypeId::BOOLEAN}},
    {"indisreplident", LogicalType{TypeId::BOOLEAN}},
    {"indkey", LogicalType{TypeId::TEXT}},
    {"indcollation", LogicalType{TypeId::TEXT}},
    {"indclass", LogicalType{TypeId::TEXT}},
    {"indoption", LogicalType{TypeId::TEXT}},
    {"indexprs", LogicalType{TypeId::TEXT}},
    {"indpred", LogicalType{TypeId::TEXT}},
};

std::vector<std::vector<Value>> MaterializePgIndex(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }

    const int64_t indrelid = PgTableOid(tbl->table_id);

    auto emit_index_row = [&](std::span<const uint32_t> col_indices,
                              std::span<const uint8_t> is_descs, bool is_pk,
                              bool is_unique, int64_t indexrelid) {
      std::string indkey;
      std::string indcoll;
      std::string indclass;
      std::string indoption;

      for (size_t i = 0; i < col_indices.size(); ++i) {
        if (i > 0) {
          indkey.push_back(' ');
          indcoll.push_back(' ');
          indclass.push_back(' ');
          indoption.push_back(' ');
        }

        const uint32_t ci = col_indices[i];
        indkey += std::to_string(ci + 1);
        const bool is_text = (ci < tbl->columns.size() &&
                              tbl->columns[ci].type.id == TypeId::TEXT);
        indcoll += std::to_string(is_text ? kDefaultCollationOid : int64_t{0});
        indclass += '0';
        const bool desc = (i < is_descs.size()) ? (is_descs[i] != 0) : false;
        indoption += (desc ? "1" : "0");
      }

      const int32_t natts = static_cast<int32_t>(col_indices.size());
      const std::vector<Value> full_row = {
          Value::MakeInt8(indexrelid),
          Value::MakeInt8(indrelid),
          Value::MakeInt4(natts),
          Value::MakeInt4(natts),
          Value::MakeBool(is_unique),
          Value::MakeBool(false),  // indnullsnotdistinct
          Value::MakeBool(is_pk),
          Value::MakeBool(false),  // indisexclusion
          Value::MakeBool(true),   // indimmediate
          Value::MakeBool(false),  // indisclustered
          Value::MakeBool(true),   // indisvalid
          Value::MakeBool(false),  // indcheckxmin
          Value::MakeBool(true),   // indisready
          Value::MakeBool(true),   // indislive
          Value::MakeBool(false),  // indisreplident
          Value::MakeText(std::move(indkey)),
          Value::MakeText(std::move(indcoll)),
          Value::MakeText(std::move(indclass)),
          Value::MakeText(std::move(indoption)),
          Value::Null(LogicalType{TypeId::TEXT}),  // indexprs
          Value::Null(LogicalType{TypeId::TEXT}),  // indpred
      };
      rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
    };

    if (HasExplicitPrimaryKey(*tbl)) {
      std::vector<uint8_t> pk_descs(tbl->pk_col_indices.size(), 0);
      emit_index_row(tbl->pk_col_indices, pk_descs, /*is_pk=*/true,
                     /*is_unique=*/true, PgPkIndexOid(tbl->table_id));
    }

    for (const IndexCatalogEntry& idx : tbl->indexes) {
      std::vector<uint32_t> cols;
      std::vector<uint8_t> descs;
      cols.reserve(idx.key_columns.size());
      descs.reserve(idx.key_columns.size());
      for (const IndexColumnDef& kc : idx.key_columns) {
        cols.push_back(kc.col_idx);
        descs.push_back(kc.is_desc ? 1 : 0);
      }
      emit_index_row(cols, descs, /*is_pk=*/false, idx.is_unique,
                     PgIndexOid(idx.index_id));
    }
  }

  return rows;
}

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
// 6. pg_attrdef
// =============================================================================

const VirtualColumnDef kPgAttrdefCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"adrelid", LogicalType{TypeId::INT8}},
    {"adnum", LogicalType{TypeId::INT4}},
    {"adbin", LogicalType{TypeId::TEXT}},
};

std::vector<std::vector<Value>> MaterializePgAttrdef(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }

    const int64_t rel_oid = PgTableOid(tbl->table_id);
    const uint32_t user_cols = VirtualUserColumnCount(*tbl);

    for (uint32_t i = 0; i < user_cols; ++i) {
      const ColumnDef& col = tbl->columns[i];
      if (!col.default_expr_sql.has_value()) {
        continue;
      }

      const uint32_t attnum = i + 1;
      const std::vector<Value> full_row = {
          Value::MakeInt8(PgAttrdefOid(tbl->table_id, attnum)),
          Value::MakeInt8(rel_oid),
          Value::MakeInt4(static_cast<int32_t>(attnum)),
          Value::MakeText(*col.default_expr_sql),
      };
      rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
    }
  }

  return rows;
}

// =============================================================================
// 7. pg_constraint
// =============================================================================

const VirtualColumnDef kPgConstraintCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"conname", LogicalType{TypeId::TEXT}},
    {"connamespace", LogicalType{TypeId::INT8}},
    {"contype", LogicalType{TypeId::TEXT}},
    {"condeferrable", LogicalType{TypeId::BOOLEAN}},
    {"condeferred", LogicalType{TypeId::BOOLEAN}},
    {"convalidated", LogicalType{TypeId::BOOLEAN}},
    {"conrelid", LogicalType{TypeId::INT8}},
    {"contypid", LogicalType{TypeId::INT8}},
    {"conindid", LogicalType{TypeId::INT8}},
    {"conparentid", LogicalType{TypeId::INT8}},
    {"confrelid", LogicalType{TypeId::INT8}},
    {"confupdtype", LogicalType{TypeId::TEXT}},
    {"confdeltype", LogicalType{TypeId::TEXT}},
    {"confmatchtype", LogicalType{TypeId::TEXT}},
    {"conislocal", LogicalType{TypeId::BOOLEAN}},
    {"coninhcount", LogicalType{TypeId::INT4}},
    {"connoinherit", LogicalType{TypeId::BOOLEAN}},
    {"conperiod", LogicalType{TypeId::BOOLEAN}},
    {"conkey", LogicalType::Array(LogicalType{TypeId::INT4})},
    {"confkey", LogicalType::Array(LogicalType{TypeId::INT4})},
};

// Materializes a 1-based column attnum array (`INT4[]`, PG OID `1007`) for
// `pg_constraint.conkey` / `confkey`.
Value MakeConKeyArrayValue(std::span<const uint32_t> col_indices) {
  std::vector<Value> elems;
  elems.reserve(col_indices.size());
  for (uint32_t col_idx : col_indices) {
    elems.push_back(Value::MakeInt4(static_cast<int32_t>(col_idx + 1)));
  }
  return Value::MakeArray(LogicalType::Array(LogicalType{TypeId::INT4}),
                          std::move(elems));
}

std::string PgFkActionCode(ForeignKeyAction act) {
  switch (act) {
    case ForeignKeyAction::NO_ACTION:
      return "a";
    case ForeignKeyAction::RESTRICT:
      return "r";
    case ForeignKeyAction::CASCADE:
      return "c";
    case ForeignKeyAction::SET_NULL:
      return "n";
    case ForeignKeyAction::SET_DEFAULT:
      return "d";
  }
  return "a";
}

// Finds the parent table's covering PK or UNIQUE index OID backing `fk` for
// `pg_constraint.conindid` (returns `0` if parent metadata is unavailable).
int64_t ResolveParentConstraintIndexOid(const TableCatalogEntry& parent,
                                        const ForeignKeyConstraintDef& fk) {
  const size_t n = fk.ref_col_ids.size();

  if (HasExplicitPrimaryKey(parent) && parent.pk_col_indices.size() == n) {
    bool pk_covers = true;
    for (uint32_t pk_idx : parent.pk_col_indices) {
      const uint32_t cid = parent.columns[pk_idx].col_id;
      if (std::find(fk.ref_col_ids.begin(), fk.ref_col_ids.end(), cid) ==
          fk.ref_col_ids.end()) {
        pk_covers = false;
        break;
      }
    }
    if (pk_covers) {
      return PgPkIndexOid(parent.table_id);
    }
  }

  for (const IndexCatalogEntry& idx : parent.indexes) {
    if (!idx.is_unique || idx.key_columns.size() != n) {
      continue;
    }
    bool idx_covers = true;
    for (const IndexColumnDef& kc : idx.key_columns) {
      const uint32_t cid = parent.columns[kc.col_idx].col_id;
      if (std::find(fk.ref_col_ids.begin(), fk.ref_col_ids.end(), cid) ==
          fk.ref_col_ids.end()) {
        idx_covers = false;
        break;
      }
    }
    if (idx_covers) {
      return PgIndexOid(idx.index_id);
    }
  }

  return 0;
}

std::vector<Value> MakePgConstraintRow(
    int64_t oid, std::string conname, int64_t ns_oid, std::string contype,
    int64_t conrelid, int64_t conindid, std::optional<Value> conkey,
    int64_t confrelid = 0, std::string confupdtype = " ",
    std::string confdeltype = " ", std::string confmatchtype = " ",
    std::optional<Value> confkey = std::nullopt) {
  const LogicalType int4_arr_t = LogicalType::Array(LogicalType{TypeId::INT4});
  return {
      Value::MakeInt8(oid),
      Value::MakeText(std::move(conname)),
      Value::MakeInt8(ns_oid),
      Value::MakeText(std::move(contype)),
      Value::MakeBool(false),  // condeferrable
      Value::MakeBool(false),  // condeferred
      Value::MakeBool(true),   // convalidated
      Value::MakeInt8(conrelid),
      Value::MakeInt8(0),  // contypid
      Value::MakeInt8(conindid),
      Value::MakeInt8(0),  // conparentid
      Value::MakeInt8(confrelid),
      Value::MakeText(std::move(confupdtype)),
      Value::MakeText(std::move(confdeltype)),
      Value::MakeText(std::move(confmatchtype)),
      Value::MakeBool(true),   // conislocal
      Value::MakeInt4(0),      // coninhcount
      Value::MakeBool(false),  // connoinherit
      Value::MakeBool(false),  // conperiod
      conkey.has_value() ? std::move(*conkey) : Value::Null(int4_arr_t),
      confkey.has_value() ? std::move(*confkey) : Value::Null(int4_arr_t),
  };
}

std::vector<std::vector<Value>> MaterializePgConstraint(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }

    const int64_t rel_oid = PgTableOid(tbl->table_id);
    const int64_t ns_oid = ResolveNamespaceOid(catalog, tbl->schema_name);

    // 1. Primary key constraint (`contype = 'p'`).
    if (HasExplicitPrimaryKey(*tbl)) {
      const std::vector<Value> pk_row = MakePgConstraintRow(
          PgPkConstraintOid(tbl->table_id), tbl->EffectivePkName(), ns_oid, "p",
          rel_oid, PgPkIndexOid(tbl->table_id),
          MakeConKeyArrayValue(tbl->pk_col_indices));
      rows.push_back(ProjectVirtualRow(pk_row, projected_col_indices));
    }

    // 2. Constraint-backed UNIQUE indexes (`contype = 'u'`, `is_constraint ==
    //    true`). Standalone `CREATE UNIQUE INDEX` rows are intentionally
    //    excluded here, matching PostgreSQL.
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (!idx.is_unique || !idx.is_constraint) {
        continue;
      }
      std::vector<uint32_t> cols;
      cols.reserve(idx.key_columns.size());
      for (const IndexColumnDef& kc : idx.key_columns) {
        cols.push_back(kc.col_idx);
      }
      const std::vector<Value> uq_row = MakePgConstraintRow(
          PgUniqueConstraintOid(idx.index_id), idx.index_name, ns_oid, "u",
          rel_oid, PgIndexOid(idx.index_id), MakeConKeyArrayValue(cols));
      rows.push_back(ProjectVirtualRow(uq_row, projected_col_indices));
    }

    // 3. Table & column CHECK constraints (`contype = 'c'`).
    for (size_t ci = 0; ci < tbl->check_constraints.size(); ++ci) {
      const std::vector<Value> chk_row = MakePgConstraintRow(
          PgCheckConstraintOid(tbl->table_id, static_cast<uint32_t>(ci)),
          tbl->check_constraints[ci].name, ns_oid, "c", rel_oid, 0,
          std::nullopt);
      rows.push_back(ProjectVirtualRow(chk_row, projected_col_indices));
    }

    // 4. Foreign key constraints (`contype = 'f'`).
    for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
      std::vector<uint32_t> child_col_indices;
      child_col_indices.reserve(fk.col_ids.size());
      for (uint32_t cid : fk.col_ids) {
        if (const auto cidx = tbl->FindColumnIndexById(cid); cidx.has_value()) {
          child_col_indices.push_back(*cidx);
        }
      }

      int64_t conindid = 0;
      std::optional<Value> confkey;
      auto parent_res = catalog.GetTableById(fk.ref_table_id);
      if (parent_res.ok() && parent_res.value() != nullptr) {
        const TableCatalogEntry& parent = *parent_res.value();
        conindid = ResolveParentConstraintIndexOid(parent, fk);
        std::vector<uint32_t> parent_col_indices;
        parent_col_indices.reserve(fk.ref_col_ids.size());
        for (uint32_t rcid : fk.ref_col_ids) {
          if (const auto pidx = parent.FindColumnIndexById(rcid);
              pidx.has_value()) {
            parent_col_indices.push_back(*pidx);
          }
        }
        confkey = MakeConKeyArrayValue(parent_col_indices);
      }

      const std::vector<Value> fk_row = MakePgConstraintRow(
          PgFkConstraintOid(tbl->table_id, fk.fk_id), fk.name, ns_oid, "f",
          rel_oid, conindid, MakeConKeyArrayValue(child_col_indices),
          PgTableOid(fk.ref_table_id), PgFkActionCode(fk.on_update),
          PgFkActionCode(fk.on_delete), "s", std::move(confkey));
      rows.push_back(ProjectVirtualRow(fk_row, projected_col_indices));
    }
  }

  return rows;
}

// =============================================================================
// 8. pg_views
// =============================================================================

const VirtualColumnDef kPgViewsCols[] = {
    {"schemaname", LogicalType{TypeId::TEXT}},
    {"viewname", LogicalType{TypeId::TEXT}},
    {"viewowner", LogicalType{TypeId::TEXT}},
    {"definition", LogicalType{TypeId::TEXT}},
};

double EstimatePgViewsRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  return std::max(1.0, static_cast<double>(catalog.ListViews().size()));
}

std::vector<std::vector<Value>> MaterializePgViews(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& view : catalog.ListViews()) {
    if (view == nullptr) {
      continue;
    }
    std::string def = view->query_sql;
    if (!def.empty() && def.back() != ';') {
      def.push_back(';');
    }
    const std::vector<Value> full_row = {
        Value::MakeText(view->schema_name),
        Value::MakeText(view->view_name),
        Value::MakeText("rocksql"),
        Value::MakeText(std::move(def)),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }

  return rows;
}

// =============================================================================
// 8b. pg_sequence (live sequence definitions for `psql \d` / `\d+`)
// =============================================================================

const VirtualColumnDef kPgSequenceCols[] = {
    {"seqrelid", LogicalType{TypeId::INT8}},
    {"seqtypid", LogicalType{TypeId::INT8}},
    {"seqstart", LogicalType{TypeId::INT8}},
    {"seqincrement", LogicalType{TypeId::INT8}},
    {"seqmax", LogicalType{TypeId::INT8}},
    {"seqmin", LogicalType{TypeId::INT8}},
    {"seqcache", LogicalType{TypeId::INT8}},
    {"seqcycle", LogicalType{TypeId::BOOLEAN}},
};

double EstimatePgSequenceRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 1.0;
  }
  return std::max(1.0, static_cast<double>(catalog.ListSequences().size()));
}

std::vector<std::vector<Value>> MaterializePgSequence(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const SequenceCatalogEntry& seq : catalog.ListSequences()) {
    const std::vector<Value> full_row = {
        Value::MakeInt8(PgSequenceOid(seq.seq_id)),
        Value::MakeInt8(static_cast<int64_t>(seq.data_type.PgOid())),
        Value::MakeInt8(seq.start_value),
        Value::MakeInt8(seq.increment),
        Value::MakeInt8(seq.max_value),
        Value::MakeInt8(seq.min_value),
        Value::MakeInt8(seq.cache_size),
        Value::MakeBool(seq.cycle),
    };
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }

  return rows;
}

// =============================================================================
// 8c. pg_depend (live sequence-ownership dependencies for `psql \d` / `\d+`)
// =============================================================================

const VirtualColumnDef kPgDependCols[] = {
    {"classid", LogicalType{TypeId::INT8}},
    {"objid", LogicalType{TypeId::INT8}},
    {"objsubid", LogicalType{TypeId::INT4}},
    {"refclassid", LogicalType{TypeId::INT8}},
    {"refobjid", LogicalType{TypeId::INT8}},
    {"refobjsubid", LogicalType{TypeId::INT4}},
    {"deptype", LogicalType{TypeId::TEXT}},
};

double EstimatePgDependRows(const CatalogView& catalog) noexcept {
  if (!catalog) {
    return 0.0;
  }
  return static_cast<double>(catalog.ListSequences().size());
}

std::vector<std::vector<Value>> MaterializePgDepend(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const SequenceCatalogEntry& seq : catalog.ListSequences()) {
    if (seq.owned_by_table_id == 0) {
      continue;
    }

    auto tbl_res = catalog.GetTableById(seq.owned_by_table_id);
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      continue;
    }

    const TableCatalogEntry& tbl = *tbl_res.value();
    const uint32_t user_cols = VirtualUserColumnCount(tbl);
    int32_t attnum = 0;
    const char* deptype = "a";
    for (uint32_t i = 0; i < user_cols; ++i) {
      if (tbl.columns[i].col_id == seq.owned_by_col_id) {
        attnum = static_cast<int32_t>(i + 1);
        deptype = (tbl.columns[i].identity != IdentityKind::NONE) ? "i" : "a";
        break;
      }
    }
    if (attnum == 0) {
      continue;
    }

    const std::vector<Value> full_row = {
        Value::MakeInt8(kPgClassRelOid),
        Value::MakeInt8(PgSequenceOid(seq.seq_id)),
        Value::MakeInt4(0),
        Value::MakeInt8(kPgClassRelOid),
        Value::MakeInt8(PgTableOid(seq.owned_by_table_id)),
        Value::MakeInt4(attnum),
        Value::MakeText(deptype),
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
  return 6.0;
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

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterLivePgCatalogTables(VirtualCatalogRegistry& registry) {
  registry.RegisterTable(VirtualTable{
      .name = "pg_namespace",
      .columns = kPgNamespaceCols,
      .estimate_rows = &EstimatePgNamespaceRows,
      .materialize = &MaterializePgNamespace,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_type",
      .columns = kPgTypeCols,
      .estimate_rows = &EstimatePgTypeRows,
      .materialize = &MaterializePgType,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_class",
      .columns = kPgClassCols,
      .estimate_rows = &EstimateLiveCatalogRows,
      .materialize = &MaterializePgClass,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_attribute",
      .columns = kPgAttributeCols,
      .estimate_rows = &EstimateLiveCatalogRows,
      .materialize = &MaterializePgAttribute,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_index",
      .columns = kPgIndexCols,
      .estimate_rows = &EstimateLiveCatalogRows,
      .materialize = &MaterializePgIndex,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_attrdef",
      .columns = kPgAttrdefCols,
      .estimate_rows = &EstimateLiveCatalogRows,
      .materialize = &MaterializePgAttrdef,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_constraint",
      .columns = kPgConstraintCols,
      .estimate_rows = &EstimateLiveCatalogRows,
      .materialize = &MaterializePgConstraint,
  });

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
      .name = "pg_views",
      .columns = kPgViewsCols,
      .estimate_rows = &EstimatePgViewsRows,
      .materialize = &MaterializePgViews,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_sequence",
      .columns = kPgSequenceCols,
      .estimate_rows = &EstimatePgSequenceRows,
      .materialize = &MaterializePgSequence,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_depend",
      .columns = kPgDependCols,
      .estimate_rows = &EstimatePgDependRows,
      .materialize = &MaterializePgDepend,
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
