// =============================================================================
// catalog/pg_catalog/pg_live_catalog_tables.cpp — Live PG Schema Metadata Views
// =============================================================================
//
// Defines the live schema/DDL-backed `pg_catalog` virtual relations synthesized
// on demand from `Catalog::ListTables()`, `Catalog::ListViews()`,
// `Catalog::ListSequences()`, `Catalog::ListSchemas()`, and
// `Catalog::ListCompositeTypes()`:
//
//   0. `pg_namespace`  — live schemas
//   0b.`pg_type`       — built-in scalar/array/record + user composite types
//   1. `pg_class`      — user tables, primary-key indexes, secondary indexes
//   2. `pg_attribute`  — user-visible columns and PostgreSQL type flags
//   3. `pg_index`      — primary-key and secondary index key metadata
//   4. `pg_attrdef`    — column default expressions
//   5. `pg_constraint` — PK, UNIQUE, CHECK, FK constraints
//   6. `pg_views`      — user views
//   7. `pg_sequence`   — sequence metadata (`\d` / `\d+` on sequences)
//   8. `pg_depend`     — owned-sequence dependency links (`SERIAL`/identity)
//
// Runtime activity, lock, extended-stats, and `rocksql_*` telemetry views live
// in `src/catalog/pg_catalog/rocksql_telemetry_views.cpp`, keeping this TU
// strictly free of `txn/lock_manager.hpp`, `txn/ssi_manager.hpp`, and runtime
// observability headers.
// =============================================================================

#include "catalog/pg_catalog/pg_catalog_live_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "catalog/partition_directory.hpp"
#include "catalog/partition_interval_math.hpp"

namespace rocksql::pg_catalog_detail {

// Shared cardinality estimate for live catalog-proportional relations
// (`pg_class`, `pg_attribute`, `pg_index`).
double EstimateLiveCatalogRows(const CatalogView& catalog) noexcept {
  const size_t rel_count =
      (static_cast<bool>(catalog))
          ? (catalog.ListTables().size() + catalog.ListViews().size() +
             catalog.ListMaterializedViews().size())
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

namespace {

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
  size_t visible = 0;
  for (const SchemaCatalogEntry& sch : catalog.ListSchemas()) {
    if (sch.schema_name != Catalog::kInternalSchemaName) {
      ++visible;
    }
  }
  return 1.0 + static_cast<double>(visible);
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
    // Keep the reserved Continuous Aggregate internal schema hidden from
    // user-facing `pg_namespace` queries so default namespace lists stay clean.
    if (sch.schema_name == Catalog::kInternalSchemaName) {
      continue;
    }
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
    {LogicalType::kJsonPathPgOid, "jsonpath", -1, false, "b", "U", false, 0,
     LogicalType::kJsonPathArrayPgOid, 0},
    {LogicalType::kVectorPgOid, "vector", -1, false, "b", "U", false, 0,
     LogicalType::kVectorArrayPgOid, 0},
    {LogicalType::kGeometryPgOid, "geometry", -1, false, "b", "U", false, 0,
     LogicalType::kGeometryArrayPgOid, 0},
    // Built-in array types.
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
    {LogicalType::kJsonPathArrayPgOid, "_jsonpath", -1, false, "b", "A", false,
     LogicalType::kJsonPathPgOid, 0, 0},
    {LogicalType::kVectorArrayPgOid, "_vector", -1, false, "b", "A", false,
     LogicalType::kVectorPgOid, 0, 0},
    {LogicalType::kGeometryArrayPgOid, "_geometry", -1, false, "b", "A", false,
     LogicalType::kGeometryPgOid, 0, 0},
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
  std::vector<Value> elems;

  const ColumnarStorageMode mode = tbl.columnar_mode;
  if (mode == ColumnarStorageMode::TIERED) {
    elems.push_back(Value::MakeText("columnar_mode=tiered"));
    if (!tbl.is_partitioned) {
      elems.push_back(Value::MakeText(
          std::string("columnar_tier=") +
          std::string(PartitionStorageTierName(tbl.storage_tier))));
    }
    if (tbl.columnar_options.has_value() && tbl.columnar_options->hot_replica) {
      elems.push_back(Value::MakeText("columnar_hot_replica=on"));
    }
  } else if (mode == ColumnarStorageMode::APPEND_ONLY) {
    elems.push_back(Value::MakeText("columnar_mode=append_only"));
  } else if (mode == ColumnarStorageMode::REPLICA) {
    elems.push_back(Value::MakeText("columnar_mode=replica"));
  }

  if (tbl.columnar_options.has_value()) {
    const ColumnarStorageOptions& opts = *tbl.columnar_options;
    const char* comp_name = "zstd";
    switch (opts.compression) {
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
    elems.push_back(
        Value::MakeText(std::string("columnar_compression=") + comp_name));
    elems.push_back(
        Value::MakeText("columnar_row_group_rows=" +
                        std::to_string(opts.row_group_target_rows)));
    if (!opts.order_by_col_ids.empty() &&
        opts.order_by_col_ids.size() == opts.order_by_desc.size()) {
      std::string ob = "columnar_order_by=";
      for (size_t i = 0; i < opts.order_by_col_ids.size(); ++i) {
        if (i > 0) {
          ob += ", ";
        }
        const uint32_t cid = opts.order_by_col_ids[i];
        std::string col_name = "col#" + std::to_string(cid);
        for (const ColumnDef& col : tbl.columns) {
          if (col.col_id == cid) {
            bool needs_quote = col.name.empty();
            for (size_t k = 0; !needs_quote && k < col.name.size(); ++k) {
              const unsigned char ch = static_cast<unsigned char>(col.name[k]);
              const bool ok_first = (ch >= 'a' && ch <= 'z') || ch == '_';
              const bool ok_rest = ok_first || (ch >= '0' && ch <= '9');
              if ((k == 0 && !ok_first) || (k > 0 && !ok_rest)) {
                needs_quote = true;
              }
            }
            if (!needs_quote) {
              col_name = col.name;
            } else {
              col_name.clear();
              col_name.push_back('"');
              for (char ch : col.name) {
                if (ch == '"') {
                  col_name.push_back('"');
                }
                col_name.push_back(ch);
              }
              col_name.push_back('"');
            }
            break;
          }
        }
        ob += col_name;
        if (opts.order_by_desc[i]) {
          ob += " DESC";
        }
      }
      elems.push_back(Value::MakeText(std::move(ob)));
    }
  }

  if (tbl.toast_options.toast_threshold !=
      ToastStorageOptions::kDefaultToastThreshold) {
    elems.push_back(
        Value::MakeText("toast_threshold=" +
                        std::to_string(tbl.toast_options.toast_threshold)));
  }
  if (tbl.toast_options.compression != ToastCompression::LZ4) {
    elems.push_back(Value::MakeText(std::string("toast_compression=") +
                                    std::string(ToastCodec::CompressionName(
                                        tbl.toast_options.compression))));
  }

  if (tbl.partition_policy.has_value()) {
    const PartitionLifecyclePolicy& pol = *tbl.partition_policy;
    if (pol.partition_interval.is_set) {
      elems.push_back(Value::MakeText(
          "partition_interval=" +
          FormatPartitionIntervalValue(pol.partition_interval)));
    }
    if (pol.retention.is_set) {
      elems.push_back(Value::MakeText(
          "retention=" + FormatPartitionIntervalValue(pol.retention)));
    }
    if (pol.tier_after.is_set) {
      elems.push_back(
          Value::MakeText("columnar_tier_after=" +
                          FormatPartitionIntervalValue(pol.tier_after)));
    }
    if ((pol.partition_interval.is_set &&
         pol.partition_interval.is_time_interval) ||
        pol.auto_create_lookahead != 2u) {
      elems.push_back(Value::MakeText(
          "partition_precreate=" + std::to_string(pol.auto_create_lookahead)));
    }
  }

  if (elems.empty()) {
    return Value::Null(text_arr_t);
  }
  return Value::MakeArray(text_arr_t, std::move(elems));
}

// Formats a human-readable PostgreSQL-style `relpartbound` string for one
// child partition (`DEFAULT`, `FOR VALUES FROM (...) TO (...)`, `FOR VALUES IN
// (...)`, or `FOR VALUES WITH (modulus m, remainder r)`).
std::string FormatPartitionBoundExpr(PartitionStrategy strategy,
                                     const PartitionBoundSpec& bound) {
  if (bound.is_default) {
    return "DEFAULT";
  }

  auto format_datum = [](const PartitionBoundDatum& d) -> std::string {
    if (d.kind == PartitionBoundKind::MINVALUE) {
      return "MINVALUE";
    }
    if (d.kind == PartitionBoundKind::MAXVALUE) {
      return "MAXVALUE";
    }
    if (!d.typed_value.has_value() || d.typed_value->IsNull()) {
      return "NULL";
    }
    auto txt_res = d.typed_value->CastTo(LogicalType{TypeId::TEXT});
    const std::string rendered =
        txt_res.ok() ? txt_res.value().GetText() : std::string("?");
    const TypeId tid = d.typed_value->Type().id;
    if (tid == TypeId::TEXT || tid == TypeId::DATE ||
        tid == TypeId::TIMESTAMP || tid == TypeId::TIMESTAMPTZ ||
        tid == TypeId::INTERVAL || tid == TypeId::UUID ||
        tid == TypeId::BYTEA) {
      std::string quoted;
      quoted.reserve(rendered.size() + 2);
      quoted.push_back('\'');
      for (char ch : rendered) {
        if (ch == '\'') {
          quoted.push_back('\'');
        }
        quoted.push_back(ch);
      }
      quoted.push_back('\'');
      return quoted;
    }
    return rendered;
  };

  if (strategy == PartitionStrategy::RANGE) {
    std::string out = "FOR VALUES FROM (";
    for (size_t i = 0; i < bound.range_lower.size(); ++i) {
      if (i > 0) {
        out += ", ";
      }
      out += format_datum(bound.range_lower[i]);
    }
    out += ") TO (";
    for (size_t i = 0; i < bound.range_upper.size(); ++i) {
      if (i > 0) {
        out += ", ";
      }
      out += format_datum(bound.range_upper[i]);
    }
    out += ")";
    return out;
  }

  if (strategy == PartitionStrategy::LIST) {
    std::string out = "FOR VALUES IN (";
    bool first = true;
    for (const PartitionBoundDatum& d : bound.list_values) {
      if (!first) {
        out += ", ";
      }
      first = false;
      out += format_datum(d);
    }
    if (bound.list_has_null) {
      if (!first) {
        out += ", ";
      }
      out += "NULL";
    }
    out += ")";
    return out;
  }

  if (strategy == PartitionStrategy::HASH) {
    return "FOR VALUES WITH (modulus " + std::to_string(bound.hash_modulus) +
           ", remainder " + std::to_string(bound.hash_remainder) + ")";
  }

  return "";
}

std::vector<Value> MakePgClassRow(
    int64_t oid, const std::string& relname, int64_t relnamespace,
    int64_t relam, bool relhasindex, std::string relkind, int32_t relnatts,
    int32_t relchecks, double reltuples, std::string relreplident,
    std::optional<Value> reloptions = std::nullopt, bool relispartition = false,
    bool relhassubclass = false,
    std::optional<std::string> relpartbound = std::nullopt,
    bool relispopulated = true) {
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
      Value::MakeBool(relhassubclass),
      Value::MakeBool(false),  // relrowsecurity
      Value::MakeBool(false),  // relforcerowsecurity
      Value::MakeBool(relispopulated),
      Value::MakeText(std::move(relreplident)),
      Value::MakeBool(relispartition),
      Value::MakeInt8(0),  // relrewrite
      Value::MakeInt8(0),  // relfrozenxid
      Value::MakeInt8(0),  // relminmxid
      reloptions.has_value() ? std::move(*reloptions)
                             : Value::Null(text_arr_t),  // reloptions
      relpartbound.has_value()
          ? Value::MakeText(std::move(*relpartbound))
          : Value::Null(LogicalType{TypeId::TEXT}),  // relpartbound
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
    if (tbl == nullptr || tbl->is_internal_backing) {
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

    // Emit the table relation itself (`relkind = 'p'` for partitioned parent,
    // `'r'` for concrete table or child partition; `relam = 0` on logical
    // partitioned parents).
    const bool is_part_parent = tbl->IsPartitionedParent();
    const bool is_part_child = tbl->IsPartitionChild();
    const int64_t tbl_relam =
        is_part_parent ? 0
                       : (tbl->columnar_mode == ColumnarStorageMode::APPEND_ONLY
                              ? kPgPaxTableAmOid
                              : kPgHeapTableAmOid);
    const bool has_subclass =
        is_part_parent && !catalog.GetChildPartitionIds(tbl->table_id).empty();
    std::optional<std::string> part_bound_str;
    if (is_part_child && tbl->partition_bound.has_value()) {
      part_bound_str = FormatPartitionBoundExpr(tbl->self_partition_strategy,
                                                *tbl->partition_bound);
    }

    const std::vector<Value> tbl_row =
        MakePgClassRow(PgTableOid(tbl->table_id), tbl->table_name, ns_oid,
                       tbl_relam, has_index, is_part_parent ? "p" : "r", natts,
                       nchecks, reltuples, "d", MakeTableRelOptionsArray(*tbl),
                       is_part_child, has_subclass, std::move(part_bound_str));
    rows.push_back(ProjectVirtualRow(tbl_row, projected_col_indices));

    // Emit the explicit primary-key index (`relkind = 'I'` on partitioned
    // parents, `'i'` on concrete tables) when present, using `EffectivePkName()`
    // so custom and rename-frozen PK names match PostgreSQL.
    if (has_pk) {
      const std::vector<Value> pk_row =
          MakePgClassRow(PgPkIndexOid(tbl->table_id), tbl->EffectivePkName(),
                         ns_oid, kBtreeAmOid, false, is_part_parent ? "I" : "i",
                         static_cast<int32_t>(tbl->pk_col_indices.size()), 0,
                         reltuples, "n", std::nullopt, is_part_child);
      rows.push_back(ProjectVirtualRow(pk_row, projected_col_indices));
    }

    // Emit each secondary index (`relkind = 'I'` on partitioned parents, `'i'`
    // on concrete tables), sourcing both `relam` and `reloptions` from the
    // AM's static `IndexAmDescriptor`.
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      const IndexAmDescriptor& am = GetIndexAmDescriptor(idx.access_method);
      std::optional<Value> idx_reloptions;
      if (am.format_reloptions != nullptr) {
        std::vector<std::string> raw_opts = am.format_reloptions(idx);
        if (!raw_opts.empty()) {
          std::vector<Value> opts;
          opts.reserve(raw_opts.size());
          for (std::string& entry : raw_opts) {
            opts.push_back(Value::MakeText(std::move(entry)));
          }
          idx_reloptions = Value::MakeArray(
              LogicalType::Array(LogicalType{TypeId::TEXT}), std::move(opts));
        }
      }

      const std::vector<Value> idx_row = MakePgClassRow(
          PgIndexOid(idx.index_id), idx.index_name, ns_oid, am.pg_am_oid, false,
          is_part_parent ? "I" : "i",
          static_cast<int32_t>(idx.key_columns.size()), 0, reltuples, "n",
          std::move(idx_reloptions), idx.parent_index_id != 0);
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

  // Emit every Continuous Aggregate materialized view (`relkind = 'm'`) with
  // `PgMatviewOid(matview_id)`.
  for (const auto& mv : catalog.ListMaterializedViews()) {
    if (mv == nullptr) {
      continue;
    }
    const int64_t ns_oid = ResolveNamespaceOid(catalog, mv->schema_name);
    std::vector<Value> mv_opts;
    mv_opts.push_back(Value::MakeText("continuous=on"));
    mv_opts.push_back(
        Value::MakeText(mv->policy.realtime ? "realtime=on" : "realtime=off"));
    if (mv->policy.refresh_interval_ms > 0) {
      mv_opts.push_back(
          Value::MakeText("refresh_interval_ms=" +
                          std::to_string(mv->policy.refresh_interval_ms)));
    }
    const Value relopts = Value::MakeArray(
        LogicalType::Array(LogicalType{TypeId::TEXT}), std::move(mv_opts));
    const std::vector<Value> mv_row = MakePgClassRow(
        PgMatviewOid(mv->matview_id), mv->view_name, ns_oid,
        /*relam=*/kPgHeapTableAmOid, /*relhasindex=*/false, "m",
        static_cast<int32_t>(mv->columns.size()), /*relchecks=*/0,
        /*reltuples=*/0.0, "n", relopts, /*relispartition=*/false,
        /*relhassubclass=*/false, /*relpartbound=*/std::nullopt,
        /*relispopulated=*/mv->is_populated);
    rows.push_back(ProjectVirtualRow(mv_row, projected_col_indices));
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
    case TypeId::JSONPATH:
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
    case TypeId::GEOMETRY:
      meta.attlen = -1;
      meta.attbyval = false;
      meta.attalign = "i";
      meta.attstorage = "x";
      meta.atttypmod =
          EncodeGeometryTypmod(type.GeomSubtype(), type.GeomSrid());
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
    if (tbl == nullptr || tbl->is_internal_backing) {
      continue;
    }

    const int64_t rel_oid = PgTableOid(tbl->table_id);
    const uint32_t user_cols = VirtualUserColumnCount(*tbl);

    for (uint32_t i = 0; i < user_cols; ++i) {
      const ColumnDef& col = tbl->columns[i];
      const PgAttributeMeta meta = BuildPgAttributeMeta(col.type);

      const bool has_def =
          col.default_expr_sql.has_value() || col.IsGenerated();
      const char* attidentity_str = "";
      if (col.identity == IdentityKind::ALWAYS) {
        attidentity_str = "a";
      } else if (col.identity == IdentityKind::BY_DEFAULT) {
        attidentity_str = "d";
      }
      const char* attgenerated_str = "";
      if (col.generated_kind == GeneratedKind::STORED) {
        attgenerated_str = "s";
      } else if (col.generated_kind == GeneratedKind::VIRTUAL) {
        attgenerated_str = "v";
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
          Value::MakeBool(has_def),           // atthasdef
          Value::MakeBool(false),             // atthasmissing
          Value::MakeText(attidentity_str),   // attidentity
          Value::MakeText(attgenerated_str),  // attgenerated
          Value::MakeBool(false),             // attisdropped
          Value::MakeBool(true),              // attislocal
          Value::MakeInt4(0),                 // attinhcount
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

  // Emit output columns for every materialized view (`attrelid =
  // PgMatviewOid(matview_id)`).
  for (const auto& mv : catalog.ListMaterializedViews()) {
    if (mv == nullptr) {
      continue;
    }
    const int64_t rel_oid = PgMatviewOid(mv->matview_id);
    for (size_t i = 0; i < mv->columns.size(); ++i) {
      const ViewColumnDef& col = mv->columns[i];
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
    if (tbl == nullptr || tbl->is_internal_backing) {
      continue;
    }

    const int64_t indrelid = PgTableOid(tbl->table_id);

    auto emit_index_row = [&](std::span<const uint32_t> col_indices,
                              std::span<const uint8_t> is_descs,
                              std::span<const uint8_t> is_exprs,
                              const std::optional<std::string>& indexprs_val,
                              const std::optional<std::string>& indpred_val,
                              bool is_pk, bool is_unique, int64_t indexrelid) {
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

        const bool is_expr = (i < is_exprs.size()) && (is_exprs[i] != 0);
        if (is_expr) {
          // PostgreSQL convention: `0` in `indkey` marks an expression key.
          indkey += '0';
          indcoll += '0';
        } else {
          const uint32_t ci = col_indices[i];
          indkey += std::to_string(ci + 1);
          const bool is_text = (ci < tbl->columns.size() &&
                                tbl->columns[ci].type.id == TypeId::TEXT);
          indcoll +=
              std::to_string(is_text ? kDefaultCollationOid : int64_t{0});
        }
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
          indexprs_val.has_value() ? Value::MakeText(*indexprs_val)
                                   : Value::Null(LogicalType{TypeId::TEXT}),
          indpred_val.has_value() ? Value::MakeText(*indpred_val)
                                  : Value::Null(LogicalType{TypeId::TEXT}),
      };
      rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
    };

    if (HasExplicitPrimaryKey(*tbl)) {
      std::vector<uint8_t> pk_descs(tbl->pk_col_indices.size(), 0);
      std::vector<uint8_t> pk_exprs(tbl->pk_col_indices.size(), 0);
      emit_index_row(tbl->pk_col_indices, pk_descs, pk_exprs, std::nullopt,
                     std::nullopt, /*is_pk=*/true, /*is_unique=*/true,
                     PgPkIndexOid(tbl->table_id));
    }

    for (const IndexCatalogEntry& idx : tbl->indexes) {
      std::vector<uint32_t> cols;
      std::vector<uint8_t> descs;
      std::vector<uint8_t> exprs;
      std::string expr_list;
      cols.reserve(idx.key_columns.size());
      descs.reserve(idx.key_columns.size());
      exprs.reserve(idx.key_columns.size());
      for (const IndexColumnDef& kc : idx.key_columns) {
        cols.push_back(kc.col_idx);
        descs.push_back(kc.is_desc ? 1 : 0);
        exprs.push_back(kc.is_expression ? 1 : 0);
        if (kc.is_expression) {
          if (!expr_list.empty()) {
            expr_list += ", ";
          }
          expr_list += kc.expr_sql;
        }
      }
      const std::optional<std::string> indexprs_opt =
          expr_list.empty() ? std::nullopt
                            : std::optional<std::string>(std::move(expr_list));
      emit_index_row(cols, descs, exprs, indexprs_opt, idx.predicate_sql,
                     /*is_pk=*/false, idx.is_unique, PgIndexOid(idx.index_id));
    }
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
    if (tbl == nullptr || tbl->is_internal_backing) {
      continue;
    }

    const int64_t rel_oid = PgTableOid(tbl->table_id);
    const uint32_t user_cols = VirtualUserColumnCount(*tbl);

    for (uint32_t i = 0; i < user_cols; ++i) {
      const ColumnDef& col = tbl->columns[i];
      const std::optional<std::string>& def_sql =
          col.IsGenerated() ? col.generated_expr_sql : col.default_expr_sql;
      if (!def_sql.has_value()) {
        continue;
      }

      const uint32_t attnum = i + 1;
      const std::vector<Value> full_row = {
          Value::MakeInt8(PgAttrdefOid(tbl->table_id, attnum)),
          Value::MakeInt8(rel_oid),
          Value::MakeInt4(static_cast<int32_t>(attnum)),
          Value::MakeText(*def_sql),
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
    if (!idx.IsPlainBtree() || !idx.is_unique || idx.key_columns.size() != n) {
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
    if (tbl == nullptr || tbl->is_internal_backing) {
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
    if (!tbl_res.ok() || tbl_res.value() == nullptr ||
        tbl_res.value()->is_internal_backing) {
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
// 9. pg_inherits (live declarative partition table & index inheritance links)
// =============================================================================

const VirtualColumnDef kPgInheritsCols[] = {
    {"inhrelid", LogicalType{TypeId::INT8}},
    {"inhparent", LogicalType{TypeId::INT8}},
    {"inhseqno", LogicalType{TypeId::INT4}},
    {"inhdetachpending", LogicalType{TypeId::BOOLEAN}},
};

std::vector<std::vector<Value>> MaterializePgInherits(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr || tbl->is_internal_backing) {
      continue;
    }

    if (tbl->IsPartitionChild()) {
      const std::vector<Value> tbl_inh = {
          Value::MakeInt8(PgTableOid(tbl->table_id)),
          Value::MakeInt8(PgTableOid(tbl->parent_table_id)),
          Value::MakeInt4(1),
          Value::MakeBool(false),
      };
      rows.push_back(ProjectVirtualRow(tbl_inh, projected_col_indices));

      if (HasExplicitPrimaryKey(*tbl)) {
        const std::vector<Value> pk_inh = {
            Value::MakeInt8(PgPkIndexOid(tbl->table_id)),
            Value::MakeInt8(PgPkIndexOid(tbl->parent_table_id)),
            Value::MakeInt4(1),
            Value::MakeBool(false),
        };
        rows.push_back(ProjectVirtualRow(pk_inh, projected_col_indices));
      }
    }

    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (idx.parent_index_id == 0) {
        continue;
      }
      const std::vector<Value> idx_inh = {
          Value::MakeInt8(PgIndexOid(idx.index_id)),
          Value::MakeInt8(PgIndexOid(idx.parent_index_id)),
          Value::MakeInt4(1),
          Value::MakeBool(false),
      };
      rows.push_back(ProjectVirtualRow(idx_inh, projected_col_indices));
    }
  }

  return rows;
}

// =============================================================================
// 10. pg_partitioned_table (live partitioned parent strategy & key columns)
// =============================================================================

const VirtualColumnDef kPgPartitionedTableCols[] = {
    {"partrelid", LogicalType{TypeId::INT8}},
    {"partstrat", LogicalType{TypeId::TEXT}},
    {"partnatts", LogicalType{TypeId::INT4}},
    {"partdefid", LogicalType{TypeId::INT8}},
    {"partattrs", LogicalType{TypeId::TEXT}},
};

std::vector<std::vector<Value>> MaterializePgPartitionedTable(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (!catalog) {
    return rows;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr || tbl->is_internal_backing ||
        !tbl->IsPartitionedParent() || !tbl->partition_spec.has_value()) {
      continue;
    }

    const PartitionSpec& spec = *tbl->partition_spec;
    int64_t partdefid = 0;
    if (auto dir = catalog.GetPartitionDirectory(tbl->table_id);
        dir != nullptr && dir->default_partition_id() != 0) {
      partdefid = PgTableOid(dir->default_partition_id());
    }

    // Space-separated 1-based column numbers matching PostgreSQL `int2vector`
    // text representation (consistent with `pg_index.indkey`).
    std::string partattrs;
    for (size_t i = 0; i < spec.key_col_ids.size(); ++i) {
      if (i > 0) {
        partattrs.push_back(' ');
      }
      const auto col_idx = tbl->FindColumnIndexById(spec.key_col_ids[i]);
      const int32_t attnum =
          col_idx.has_value() ? static_cast<int32_t>(*col_idx + 1u) : 0;
      partattrs += std::to_string(attnum);
    }

    const std::vector<Value> row = {
        Value::MakeInt8(PgTableOid(tbl->table_id)),
        Value::MakeText(std::string(PartitionStrategyPgCode(spec.strategy))),
        Value::MakeInt4(static_cast<int32_t>(spec.key_col_ids.size())),
        Value::MakeInt8(partdefid),
        Value::MakeText(std::move(partattrs)),
    };
    rows.push_back(ProjectVirtualRow(row, projected_col_indices));
  }

  return rows;
}

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration (Live PG Schema Metadata Tables)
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
      .name = "pg_inherits",
      .columns = kPgInheritsCols,
      .estimate_rows = &EstimateLiveCatalogRows,
      .materialize = &MaterializePgInherits,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_partitioned_table",
      .columns = kPgPartitionedTableCols,
      .estimate_rows = &EstimateLiveCatalogRows,
      .materialize = &MaterializePgPartitionedTable,
  });
}

}  // namespace rocksql::pg_catalog_detail
