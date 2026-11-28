// =============================================================================
// catalog/pg_catalog/pg_formatters.cpp — PostgreSQL Type & Index Formatters
// =============================================================================
//
// Implements PostgreSQL metadata formatting and lookup utilities consumed by
// `pg_catalog` built-in scalar functions and `regtype` casts:
//   - `FormatPgTypeName`        (`format_type(oid, typmod)`)
//   - `LookupPgTypeOidByName`   (`'int4'::regtype`, `'pg_catalog.text'::regtype`)
//   - `FormatPgIndexDef`        (`pg_get_indexdef(indexrelid, colno, ...)`)
//   - `IsPgRelationPublishable` (`pg_relation_is_publishable(rel_oid)`)
// =============================================================================

#include "catalog/pg_catalog_virtual.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "catalog/catalog.hpp"
#include "common/text_utils.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Type OID <-> SQL Type Name Conversions
// -----------------------------------------------------------------------------

std::string FormatPgTypeName(int64_t type_oid, int32_t typmod) {
  switch (type_oid) {
    case 16:
      return "boolean";
    case 18:
      return "\"char\"";
    case 19:
      return "name";
    case 20:
      return "bigint";
    case 23:
      return "integer";
    case 25:
      return "text";
    case 26:
      return "oid";
    case 701:
      return "double precision";
    case 1082:
      return "date";
    case 1114:
      return "timestamp without time zone";
    case 1700: {
      if (typmod >= 4) {
        const int32_t packed = typmod - 4;
        const int32_t precision = (packed >> 16) & 0xFFFF;
        const int32_t scale = packed & 0xFFFF;
        return "numeric(" + std::to_string(precision) + "," +
               std::to_string(scale) + ")";
      }
      return "numeric";
    }
    default:
      return "???";
  }
}

std::optional<int64_t> LookupPgTypeOidByName(std::string_view raw_name) {
  std::string lower;
  lower.reserve(raw_name.size());
  for (char ch : raw_name) {
    lower.push_back(text_utils::ToLowerAscii(ch));
  }

  constexpr std::string_view kPgCatalogPrefix = "pg_catalog.";
  if (lower.starts_with(kPgCatalogPrefix)) {
    lower.erase(0, kPgCatalogPrefix.size());
  }

  if (lower == "bool" || lower == "boolean") return int64_t{16};
  if (lower == "char" || lower == "\"char\"") return int64_t{18};
  if (lower == "name") return int64_t{19};
  if (lower == "int8" || lower == "bigint") return int64_t{20};
  if (lower == "int4" || lower == "int" || lower == "integer" ||
      lower == "int2" || lower == "smallint") {
    return int64_t{23};
  }
  if (lower == "text" || lower == "varchar" || lower == "character varying" ||
      lower == "bpchar" || lower == "character") {
    return int64_t{25};
  }
  if (lower == "oid" || lower == "regclass" || lower == "regtype") {
    return int64_t{26};
  }
  if (lower == "float8" || lower == "float" || lower == "double precision" ||
      lower == "float4" || lower == "real") {
    return int64_t{701};
  }
  if (lower == "date") return int64_t{1082};
  if (lower == "timestamp" || lower == "timestamp without time zone") {
    return int64_t{1114};
  }
  if (lower == "numeric" || lower == "decimal") return int64_t{1700};
  return std::nullopt;
}

// -----------------------------------------------------------------------------
// Live Index DDL & Publishability Inspection
// -----------------------------------------------------------------------------

std::optional<std::string> FormatPgIndexDef(const Catalog& catalog,
                                            int64_t indexrelid, int32_t colno) {
  if (colno < 0) {
    return std::nullopt;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }

    const std::string& schema = tbl->schema_name;

    // Case 1: Explicit PRIMARY KEY index (`<table>_pkey`).
    if (HasExplicitPrimaryKey(*tbl) &&
        indexrelid == PgPkIndexOid(tbl->table_id)) {
      if (colno > 0) {
        const size_t pos = static_cast<size_t>(colno - 1);
        if (pos >= tbl->pk_col_indices.size()) {
          return std::nullopt;
        }
        const uint32_t col_idx = tbl->pk_col_indices[pos];
        if (col_idx >= tbl->columns.size()) {
          return std::nullopt;
        }
        return tbl->columns[col_idx].name;
      }

      std::string out = "CREATE UNIQUE INDEX " + tbl->table_name + "_pkey ON " +
                        schema + "." + tbl->table_name + " USING btree (";
      for (size_t i = 0; i < tbl->pk_col_indices.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        const uint32_t col_idx = tbl->pk_col_indices[i];
        out +=
            (col_idx < tbl->columns.size()) ? tbl->columns[col_idx].name : "?";
      }
      out.push_back(')');
      return out;
    }

    // Case 2: Secondary indexes declared via `CREATE [UNIQUE] INDEX`.
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (indexrelid != PgIndexOid(idx.index_id)) {
        continue;
      }

      if (colno > 0) {
        const size_t pos = static_cast<size_t>(colno - 1);
        if (pos >= idx.key_columns.size()) {
          return std::nullopt;
        }
        const uint32_t col_idx = idx.key_columns[pos].col_idx;
        if (col_idx >= tbl->columns.size()) {
          return std::nullopt;
        }
        return tbl->columns[col_idx].name;
      }

      std::string out = std::string(idx.is_unique ? "CREATE UNIQUE INDEX "
                                                  : "CREATE INDEX ") +
                        idx.index_name + " ON " + schema + "." +
                        tbl->table_name + " USING btree (";
      for (size_t i = 0; i < idx.key_columns.size(); ++i) {
        if (i > 0) {
          out += ", ";
        }
        const uint32_t col_idx = idx.key_columns[i].col_idx;
        out +=
            (col_idx < tbl->columns.size()) ? tbl->columns[col_idx].name : "?";
        if (idx.key_columns[i].is_desc) {
          out += " DESC";
        }
      }
      out.push_back(')');
      return out;
    }
  }

  return std::nullopt;
}

bool IsPgRelationPublishable(const Catalog& catalog, int64_t rel_oid) {
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl != nullptr && PgTableOid(tbl->table_id) == rel_oid) {
      return tbl->schema_name != "pg_catalog";
    }
  }
  return false;
}

}  // namespace rocksql
