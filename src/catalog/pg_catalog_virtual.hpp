#pragma once

// =============================================================================
// catalog/pg_catalog_virtual.hpp — Virtual PostgreSQL System Catalog Registry
// =============================================================================
//
// Defines RockSQL's dynamic, non-persisted `pg_catalog.*` metadata relations,
// deterministic PostgreSQL OID mapping helpers, typmod encoding/decoding, and
// catalog formatting utilities consumed by `Binder`, `Planner`,
// `PhysicalVirtualScan`, and `ExpressionExecutor`.
//
// Virtual `pg_catalog` tables NEVER occupy RocksDB KV keyspace or table IDs:
//   - Table schemas and static catalog data (`pg_namespace`, `pg_type`, `pg_am`,
//     `pg_collation`, empty `pg_attrdef`, `pg_constraint`, `pg_inherits`,
//     `pg_tablespace`) are statically registered here.
//   - Live tables (`pg_class`, `pg_attribute`, `pg_index`) are synthesized on
//     demand from `Catalog::ListTables()` and `Catalog::GetTableStats()`,
//     reflecting every `CREATE/DROP TABLE` and `CREATE/DROP INDEX` immediately.
// =============================================================================

#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {

// Fixed PostgreSQL-compatible OID constants for static catalog objects.
inline constexpr int64_t kPgCatalogNsOid = 11;
inline constexpr int64_t kPublicNsOid = 2200;
inline constexpr int64_t kDefaultOwnerOid = 10;
inline constexpr int64_t kHeapAmOid = 2;
inline constexpr int64_t kBtreeAmOid = 403;
inline constexpr int64_t kDefaultCollationOid = 100;

// Maps internal RockSQL `table_id` and `index_id` sequences into widely
// separated, non-overlapping PostgreSQL user OID ranges (`>= 16384`) that avoid
// collisions even past millions of objects while fitting in 32-bit PG OIDs and
// `INT8`.
[[nodiscard]] constexpr int64_t PgTableOid(uint32_t table_id) noexcept {
  return 16384 + static_cast<int64_t>(table_id);
}

[[nodiscard]] constexpr int64_t PgPkIndexOid(uint32_t table_id) noexcept {
  return 100'000'000LL + static_cast<int64_t>(table_id);
}

[[nodiscard]] constexpr int64_t PgIndexOid(uint32_t index_id) noexcept {
  return 1'000'000'000LL + static_cast<int64_t>(index_id);
}

// Encodes `NUMERIC(precision, scale)` into PostgreSQL's `pg_attribute.atttypmod`
// packing formula: `((precision << 16) | scale) + VARHDRSZ (4)`.
[[nodiscard]] constexpr int32_t EncodeNumericTypmod(uint8_t precision,
                                                    uint8_t scale) noexcept {
  return ((static_cast<int32_t>(precision) << 16) |
          static_cast<int32_t>(scale)) +
         4;
}

// Returns true when `table` has a user-declared PRIMARY KEY (excluding internal
// auto-generated `_rowid` tables whose hidden PK should not appear in
// `pg_class` / `pg_index`).
[[nodiscard]] inline bool HasExplicitPrimaryKey(
    const TableCatalogEntry& table) noexcept {
  return !table.has_hidden_rowid && !table.pk_col_indices.empty();
}

// Returns the number of user-visible columns in `table` (excluding hidden
// trailing `_rowid` when `has_hidden_rowid` is true).
[[nodiscard]] inline uint32_t VirtualUserColumnCount(
    const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

// Supported virtual `pg_catalog` relations.
enum class VirtualTableKind {
  PG_CLASS,
  PG_NAMESPACE,
  PG_ATTRIBUTE,
  PG_TYPE,
  PG_INDEX,
  PG_AM,
  PG_ATTRDEF,
  PG_COLLATION,
  PG_CONSTRAINT,
  PG_INHERITS,
  PG_TABLESPACE,
  PG_STATISTIC_EXT,
  PG_PUBLICATION,
  PG_PUBLICATION_NAMESPACE,
  PG_PUBLICATION_REL,
  PG_POLICY,
  PG_REWRITE,
  PG_TRIGGER,
  PG_RULES,
  PG_ROLES
};

struct VirtualColumnDef {
  std::string_view name;
  LogicalType type;
};

struct VirtualTableInfo {
  VirtualTableKind kind;
  std::string_view name;
  std::vector<VirtualColumnDef> columns;
};

// Returns static schema metadata for `kind`.
[[nodiscard]] inline const VirtualTableInfo& GetVirtualTableInfo(
    VirtualTableKind kind) {
  static const VirtualTableInfo kPgClass{
      VirtualTableKind::PG_CLASS,
      "pg_class",
      {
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
          {"reloptions", LogicalType{TypeId::TEXT}},
          {"relpartbound", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgNamespace{
      VirtualTableKind::PG_NAMESPACE,
      "pg_namespace",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"nspname", LogicalType{TypeId::TEXT}},
          {"nspowner", LogicalType{TypeId::INT8}},
      }};

  static const VirtualTableInfo kPgAttribute{
      VirtualTableKind::PG_ATTRIBUTE,
      "pg_attribute",
      {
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
      }};

  static const VirtualTableInfo kPgType{
      VirtualTableKind::PG_TYPE,
      "pg_type",
      {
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
      }};

  static const VirtualTableInfo kPgIndex{
      VirtualTableKind::PG_INDEX,
      "pg_index",
      {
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
      }};

  static const VirtualTableInfo kPgAm{
      VirtualTableKind::PG_AM,
      "pg_am",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"amname", LogicalType{TypeId::TEXT}},
          {"amhandler", LogicalType{TypeId::INT8}},
          {"amtype", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgAttrdef{
      VirtualTableKind::PG_ATTRDEF,
      "pg_attrdef",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"adrelid", LogicalType{TypeId::INT8}},
          {"adnum", LogicalType{TypeId::INT4}},
          {"adbin", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgCollation{
      VirtualTableKind::PG_COLLATION,
      "pg_collation",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"collname", LogicalType{TypeId::TEXT}},
          {"collnamespace", LogicalType{TypeId::INT8}},
          {"collowner", LogicalType{TypeId::INT8}},
          {"collprovider", LogicalType{TypeId::TEXT}},
          {"collisdeterministic", LogicalType{TypeId::BOOLEAN}},
          {"collencoding", LogicalType{TypeId::INT4}},
          {"collcollate", LogicalType{TypeId::TEXT}},
          {"collctype", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgConstraint{
      VirtualTableKind::PG_CONSTRAINT,
      "pg_constraint",
      {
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
          {"conkey", LogicalType{TypeId::TEXT}},
          {"confkey", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgInherits{
      VirtualTableKind::PG_INHERITS,
      "pg_inherits",
      {
          {"inhrelid", LogicalType{TypeId::INT8}},
          {"inhparent", LogicalType{TypeId::INT8}},
          {"inhseqno", LogicalType{TypeId::INT4}},
          {"inhdetachpending", LogicalType{TypeId::BOOLEAN}},
      }};

  static const VirtualTableInfo kPgTablespace{
      VirtualTableKind::PG_TABLESPACE,
      "pg_tablespace",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"spcname", LogicalType{TypeId::TEXT}},
          {"spcowner", LogicalType{TypeId::INT8}},
      }};

  static const VirtualTableInfo kPgStatisticExt{
      VirtualTableKind::PG_STATISTIC_EXT,
      "pg_statistic_ext",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"stxrelid", LogicalType{TypeId::INT8}},
          {"stxname", LogicalType{TypeId::TEXT}},
          {"stxnamespace", LogicalType{TypeId::INT8}},
          {"stxowner", LogicalType{TypeId::INT8}},
          {"stxstattarget", LogicalType{TypeId::INT4}},
          {"stxkind", LogicalType{TypeId::TEXT}},
          {"stxkeys", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgPublication{
      VirtualTableKind::PG_PUBLICATION,
      "pg_publication",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"pubname", LogicalType{TypeId::TEXT}},
          {"pubowner", LogicalType{TypeId::INT8}},
          {"puballtables", LogicalType{TypeId::BOOLEAN}},
          {"pubinsert", LogicalType{TypeId::BOOLEAN}},
          {"pubupdate", LogicalType{TypeId::BOOLEAN}},
          {"pubdelete", LogicalType{TypeId::BOOLEAN}},
          {"pubtruncate", LogicalType{TypeId::BOOLEAN}},
          {"pubviaroot", LogicalType{TypeId::BOOLEAN}},
      }};

  static const VirtualTableInfo kPgPublicationNamespace{
      VirtualTableKind::PG_PUBLICATION_NAMESPACE,
      "pg_publication_namespace",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"pnpubid", LogicalType{TypeId::INT8}},
          {"pnnspid", LogicalType{TypeId::INT8}},
      }};

  static const VirtualTableInfo kPgPublicationRel{
      VirtualTableKind::PG_PUBLICATION_REL,
      "pg_publication_rel",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"prpubid", LogicalType{TypeId::INT8}},
          {"prrelid", LogicalType{TypeId::INT8}},
          {"prqual", LogicalType{TypeId::TEXT}},
          {"prattrs", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgPolicy{
      VirtualTableKind::PG_POLICY,
      "pg_policy",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"polname", LogicalType{TypeId::TEXT}},
          {"polrelid", LogicalType{TypeId::INT8}},
          {"polcmd", LogicalType{TypeId::TEXT}},
          {"polpermissive", LogicalType{TypeId::BOOLEAN}},
          {"polroles", LogicalType{TypeId::TEXT}},
          {"polqual", LogicalType{TypeId::TEXT}},
          {"polwithcheck", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgRewrite{
      VirtualTableKind::PG_REWRITE,
      "pg_rewrite",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"rulename", LogicalType{TypeId::TEXT}},
          {"ev_class", LogicalType{TypeId::INT8}},
          {"ev_type", LogicalType{TypeId::TEXT}},
          {"ev_enabled", LogicalType{TypeId::TEXT}},
          {"is_instead", LogicalType{TypeId::BOOLEAN}},
          {"ev_qual", LogicalType{TypeId::TEXT}},
          {"ev_action", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgTrigger{
      VirtualTableKind::PG_TRIGGER,
      "pg_trigger",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"tgrelid", LogicalType{TypeId::INT8}},
          {"tgparentid", LogicalType{TypeId::INT8}},
          {"tgname", LogicalType{TypeId::TEXT}},
          {"tgfoid", LogicalType{TypeId::INT8}},
          {"tgtype", LogicalType{TypeId::INT4}},
          {"tgenabled", LogicalType{TypeId::TEXT}},
          {"tgisinternal", LogicalType{TypeId::BOOLEAN}},
      }};

  static const VirtualTableInfo kPgRules{
      VirtualTableKind::PG_RULES,
      "pg_rules",
      {
          {"schemaname", LogicalType{TypeId::TEXT}},
          {"tablename", LogicalType{TypeId::TEXT}},
          {"rulename", LogicalType{TypeId::TEXT}},
          {"definition", LogicalType{TypeId::TEXT}},
      }};

  static const VirtualTableInfo kPgRoles{
      VirtualTableKind::PG_ROLES,
      "pg_roles",
      {
          {"oid", LogicalType{TypeId::INT8}},
          {"rolname", LogicalType{TypeId::TEXT}},
          {"rolsuper", LogicalType{TypeId::BOOLEAN}},
          {"rolinherit", LogicalType{TypeId::BOOLEAN}},
          {"rolcreaterole", LogicalType{TypeId::BOOLEAN}},
          {"rolcreatedb", LogicalType{TypeId::BOOLEAN}},
          {"rolcanlogin", LogicalType{TypeId::BOOLEAN}},
          {"rolreplication", LogicalType{TypeId::BOOLEAN}},
          {"rolbypassrls", LogicalType{TypeId::BOOLEAN}},
          {"rolconnlimit", LogicalType{TypeId::INT4}},
      }};

  switch (kind) {
    case VirtualTableKind::PG_CLASS:
      return kPgClass;
    case VirtualTableKind::PG_NAMESPACE:
      return kPgNamespace;
    case VirtualTableKind::PG_ATTRIBUTE:
      return kPgAttribute;
    case VirtualTableKind::PG_TYPE:
      return kPgType;
    case VirtualTableKind::PG_INDEX:
      return kPgIndex;
    case VirtualTableKind::PG_AM:
      return kPgAm;
    case VirtualTableKind::PG_ATTRDEF:
      return kPgAttrdef;
    case VirtualTableKind::PG_COLLATION:
      return kPgCollation;
    case VirtualTableKind::PG_CONSTRAINT:
      return kPgConstraint;
    case VirtualTableKind::PG_INHERITS:
      return kPgInherits;
    case VirtualTableKind::PG_TABLESPACE:
      return kPgTablespace;
    case VirtualTableKind::PG_STATISTIC_EXT:
      return kPgStatisticExt;
    case VirtualTableKind::PG_PUBLICATION:
      return kPgPublication;
    case VirtualTableKind::PG_PUBLICATION_NAMESPACE:
      return kPgPublicationNamespace;
    case VirtualTableKind::PG_PUBLICATION_REL:
      return kPgPublicationRel;
    case VirtualTableKind::PG_POLICY:
      return kPgPolicy;
    case VirtualTableKind::PG_REWRITE:
      return kPgRewrite;
    case VirtualTableKind::PG_TRIGGER:
      return kPgTrigger;
    case VirtualTableKind::PG_RULES:
      return kPgRules;
    case VirtualTableKind::PG_ROLES:
      return kPgRoles;
  }
  return kPgClass;
}

// Looks up a virtual `pg_catalog` relation by exact table name.
[[nodiscard]] inline std::optional<VirtualTableKind> LookupVirtualCatalogTable(
    std::string_view name) noexcept {
  if (name == "pg_class") return VirtualTableKind::PG_CLASS;
  if (name == "pg_namespace") return VirtualTableKind::PG_NAMESPACE;
  if (name == "pg_attribute") return VirtualTableKind::PG_ATTRIBUTE;
  if (name == "pg_type") return VirtualTableKind::PG_TYPE;
  if (name == "pg_index") return VirtualTableKind::PG_INDEX;
  if (name == "pg_am") return VirtualTableKind::PG_AM;
  if (name == "pg_attrdef") return VirtualTableKind::PG_ATTRDEF;
  if (name == "pg_collation") return VirtualTableKind::PG_COLLATION;
  if (name == "pg_constraint") return VirtualTableKind::PG_CONSTRAINT;
  if (name == "pg_inherits") return VirtualTableKind::PG_INHERITS;
  if (name == "pg_tablespace") return VirtualTableKind::PG_TABLESPACE;
  if (name == "pg_statistic_ext") return VirtualTableKind::PG_STATISTIC_EXT;
  if (name == "pg_publication") return VirtualTableKind::PG_PUBLICATION;
  if (name == "pg_publication_namespace") {
    return VirtualTableKind::PG_PUBLICATION_NAMESPACE;
  }
  if (name == "pg_publication_rel") return VirtualTableKind::PG_PUBLICATION_REL;
  if (name == "pg_policy") return VirtualTableKind::PG_POLICY;
  if (name == "pg_rewrite") return VirtualTableKind::PG_REWRITE;
  if (name == "pg_trigger") return VirtualTableKind::PG_TRIGGER;
  if (name == "pg_rules") return VirtualTableKind::PG_RULES;
  if (name == "pg_roles") return VirtualTableKind::PG_ROLES;
  return std::nullopt;
}

// Formats PostgreSQL's `format_type(type_oid, typmod)` string representation.
[[nodiscard]] inline std::string FormatPgTypeName(int64_t type_oid,
                                                  int32_t typmod) {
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

// Maps PostgreSQL type name strings (with optional `pg_catalog.` prefix) into
// `pg_type.oid` values for `'name'::regtype` literal casts.
[[nodiscard]] inline std::optional<int64_t> LookupPgTypeOidByName(
    std::string_view raw_name) {
  auto to_lower = [](std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
      if (ch >= 'A' && ch <= 'Z') {
        out.push_back(static_cast<char>(ch - 'A' + 'a'));
      } else {
        out.push_back(ch);
      }
    }
    return out;
  };

  std::string lower = to_lower(raw_name);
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

// Reconstructs a PostgreSQL index DDL definition (when `colno == 0`) or single
// key column expression (when `colno > 0`) for `pg_get_indexdef(oid, col, ...)`.
[[nodiscard]] inline std::optional<std::string> FormatPgIndexDef(
    const Catalog& catalog, int64_t indexrelid, int32_t colno) {
  if (colno < 0) {
    return std::nullopt;
  }

  for (const auto& tbl : catalog.ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    const std::string& schema = tbl->schema_name;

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
        out += (col_idx < tbl->columns.size()) ? tbl->columns[col_idx].name
                                               : "?";
      }
      out.push_back(')');
      return out;
    }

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
        out += (col_idx < tbl->columns.size()) ? tbl->columns[col_idx].name
                                               : "?";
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

namespace detail {

[[nodiscard]] inline std::vector<Value> ProjectVirtualRow(
    std::span<const Value> full_row,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<Value> out;
  out.reserve(projected_col_indices.size());
  for (uint32_t col_idx : projected_col_indices) {
    out.push_back(col_idx < full_row.size() ? full_row[col_idx] : Value::Null());
  }
  return out;
}

[[nodiscard]] inline std::vector<Value> MakePgClassRow(
    int64_t oid, const std::string& relname, int64_t relnamespace,
    int64_t relam, bool relhasindex, std::string relkind, int32_t relnatts,
    double reltuples, std::string relreplident) {
  return {
      Value::MakeInt8(oid),
      Value::MakeText(relname),
      Value::MakeInt8(relnamespace),
      Value::MakeInt8(0),               // reltype
      Value::MakeInt8(0),               // reloftype
      Value::MakeInt8(kDefaultOwnerOid),
      Value::MakeInt8(relam),
      Value::MakeInt8(oid),             // relfilenode
      Value::MakeInt8(0),               // reltablespace
      Value::MakeInt4(0),               // relpages
      Value::MakeFloat8(reltuples),
      Value::MakeInt4(0),               // relallvisible
      Value::MakeInt8(0),               // reltoastrelid
      Value::MakeBool(relhasindex),
      Value::MakeBool(false),           // relisshared
      Value::MakeText("p"),             // relpersistence
      Value::MakeText(std::move(relkind)),
      Value::MakeInt4(relnatts),
      Value::MakeInt4(0),               // relchecks
      Value::MakeBool(false),           // relhasrules
      Value::MakeBool(false),           // relhastriggers
      Value::MakeBool(false),           // relhassubclass
      Value::MakeBool(false),           // relrowsecurity
      Value::MakeBool(false),           // relforcerowsecurity
      Value::MakeBool(true),            // relispopulated
      Value::MakeText(std::move(relreplident)),
      Value::MakeBool(false),           // relispartition
      Value::MakeInt8(0),               // relrewrite
      Value::MakeInt8(0),               // relfrozenxid
      Value::MakeInt8(0),               // relminmxid
      Value::Null(LogicalType{TypeId::TEXT}),  // reloptions
      Value::Null(LogicalType{TypeId::TEXT}),  // relpartbound
  };
}

// Returns true when `rel_oid` corresponds to a publishable user table.
[[nodiscard]] inline bool IsPgRelationPublishable(const Catalog& catalog,
                                                    int64_t rel_oid) {
  for (const auto& tbl : catalog.ListTables()) {
    if (tbl != nullptr && PgTableOid(tbl->table_id) == rel_oid) {
      return tbl->schema_name != "pg_catalog";
    }
  }
  return false;
}

}  // namespace detail

// Materializes live rows for virtual table `kind` using `catalog`, retaining
// only the columns listed in `projected_col_indices` (which may be empty for
// 0-column pruning such as `SELECT COUNT(*) FROM pg_catalog.pg_class`).
[[nodiscard]] inline std::vector<std::vector<Value>> MaterializeVirtualTableRows(
    VirtualTableKind kind, const Catalog* catalog,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;

  switch (kind) {
    case VirtualTableKind::PG_NAMESPACE: {
      const std::vector<Value> r0 = {Value::MakeInt8(kPgCatalogNsOid),
                                     Value::MakeText("pg_catalog"),
                                     Value::MakeInt8(kDefaultOwnerOid)};
      const std::vector<Value> r1 = {Value::MakeInt8(kPublicNsOid),
                                     Value::MakeText("public"),
                                     Value::MakeInt8(kDefaultOwnerOid)};
      rows.push_back(detail::ProjectVirtualRow(r0, projected_col_indices));
      rows.push_back(detail::ProjectVirtualRow(r1, projected_col_indices));
      return rows;
    }

    case VirtualTableKind::PG_AM: {
      const std::vector<Value> r0 = {Value::MakeInt8(kHeapAmOid),
                                     Value::MakeText("heap"),
                                     Value::MakeInt8(0),
                                     Value::MakeText("t")};
      const std::vector<Value> r1 = {Value::MakeInt8(kBtreeAmOid),
                                     Value::MakeText("btree"),
                                     Value::MakeInt8(0),
                                     Value::MakeText("i")};
      rows.push_back(detail::ProjectVirtualRow(r0, projected_col_indices));
      rows.push_back(detail::ProjectVirtualRow(r1, projected_col_indices));
      return rows;
    }

    case VirtualTableKind::PG_COLLATION: {
      const std::vector<Value> r0 = {
          Value::MakeInt8(kDefaultCollationOid),
          Value::MakeText("default"),
          Value::MakeInt8(kPgCatalogNsOid),
          Value::MakeInt8(kDefaultOwnerOid),
          Value::MakeText("c"),
          Value::MakeBool(true),
          Value::MakeInt4(-1),
          Value::MakeText(""),
          Value::MakeText(""),
      };
      rows.push_back(detail::ProjectVirtualRow(r0, projected_col_indices));
      return rows;
    }

    case VirtualTableKind::PG_TYPE: {
      struct PgTypeSeed {
        int64_t oid;
        const char* name;
        int32_t len;
        bool byval;
        const char* category;
        bool preferred;
        int64_t collation;
      };
      static constexpr PgTypeSeed kTypes[] = {
          {16, "bool", 1, true, "B", true, 0},
          {18, "char", 1, true, "Z", false, 0},
          {19, "name", 64, false, "S", false, kDefaultCollationOid},
          {20, "int8", 8, true, "N", false, 0},
          {23, "int4", 4, true, "N", false, 0},
          {25, "text", -1, false, "S", true, kDefaultCollationOid},
          {26, "oid", 4, true, "N", true, 0},
          {701, "float8", 8, true, "N", true, 0},
          {1082, "date", 4, true, "D", false, 0},
          {1114, "timestamp", 8, true, "D", false, 0},
          {1700, "numeric", -1, false, "N", false, 0},
      };

      rows.reserve(std::size(kTypes));
      for (const PgTypeSeed& t : kTypes) {
        const std::vector<Value> full_row = {
            Value::MakeInt8(t.oid),
            Value::MakeText(t.name),
            Value::MakeInt8(kPgCatalogNsOid),
            Value::MakeInt8(kDefaultOwnerOid),
            Value::MakeInt4(t.len),
            Value::MakeBool(t.byval),
            Value::MakeText("b"),
            Value::MakeText(t.category),
            Value::MakeBool(t.preferred),
            Value::MakeBool(true),
            Value::MakeText(","),
            Value::MakeInt8(0),
            Value::MakeInt8(0),
            Value::MakeInt8(0),
            Value::MakeInt8(t.collation),
        };
        rows.push_back(detail::ProjectVirtualRow(full_row, projected_col_indices));
      }
      return rows;
    }

    case VirtualTableKind::PG_CLASS: {
      if (catalog == nullptr) {
        return rows;
      }
      for (const auto& tbl : catalog->ListTables()) {
        if (tbl == nullptr) {
          continue;
        }
        const int64_t ns_oid = (tbl->schema_name == "pg_catalog")
                                   ? kPgCatalogNsOid
                                   : kPublicNsOid;
        const bool has_pk = HasExplicitPrimaryKey(*tbl);
        const bool has_index = has_pk || !tbl->indexes.empty();
        const int32_t natts =
            static_cast<int32_t>(VirtualUserColumnCount(*tbl));

        double reltuples = 0.0;
        if (const auto stats = catalog->GetTableStats(tbl->table_id);
            stats.has_value()) {
          reltuples = static_cast<double>(stats->row_count);
        }

        const std::vector<Value> tbl_row = detail::MakePgClassRow(
            PgTableOid(tbl->table_id), tbl->table_name, ns_oid, kHeapAmOid,
            has_index, "r", natts, reltuples, "d");
        rows.push_back(
            detail::ProjectVirtualRow(tbl_row, projected_col_indices));

        if (has_pk) {
          const std::vector<Value> pk_row = detail::MakePgClassRow(
              PgPkIndexOid(tbl->table_id), tbl->table_name + "_pkey", ns_oid,
              kBtreeAmOid, false, "i",
              static_cast<int32_t>(tbl->pk_col_indices.size()), reltuples, "n");
          rows.push_back(
              detail::ProjectVirtualRow(pk_row, projected_col_indices));
        }

        for (const IndexCatalogEntry& idx : tbl->indexes) {
          const std::vector<Value> idx_row = detail::MakePgClassRow(
              PgIndexOid(idx.index_id), idx.index_name, ns_oid, kBtreeAmOid,
              false, "i", static_cast<int32_t>(idx.key_columns.size()),
              reltuples, "n");
          rows.push_back(
              detail::ProjectVirtualRow(idx_row, projected_col_indices));
        }
      }
      return rows;
    }

    case VirtualTableKind::PG_ATTRIBUTE: {
      if (catalog == nullptr) {
        return rows;
      }
      for (const auto& tbl : catalog->ListTables()) {
        if (tbl == nullptr) {
          continue;
        }
        const int64_t rel_oid = PgTableOid(tbl->table_id);
        const uint32_t user_cols = VirtualUserColumnCount(*tbl);

        for (uint32_t i = 0; i < user_cols; ++i) {
          const ColumnDef& col = tbl->columns[i];
          int32_t attlen = -1;
          int32_t atttypmod = -1;
          bool attbyval = false;
          const char* attalign = "i";
          const char* attstorage = "p";
          int64_t attcollation = 0;

          switch (col.type.id) {
            case TypeId::BOOLEAN:
              attlen = 1;
              attbyval = true;
              attalign = "c";
              break;
            case TypeId::INT4:
            case TypeId::DATE:
              attlen = 4;
              attbyval = true;
              attalign = "i";
              break;
            case TypeId::INT8:
            case TypeId::FLOAT8:
            case TypeId::TIMESTAMP:
              attlen = 8;
              attbyval = true;
              attalign = "d";
              break;
            case TypeId::TEXT:
              attlen = -1;
              attbyval = false;
              attalign = "i";
              attstorage = "x";
              attcollation = kDefaultCollationOid;
              break;
            case TypeId::NUMERIC: {
              attlen = -1;
              attbyval = false;
              attalign = "i";
              attstorage = "m";
              const uint8_t p =
                  (col.type.precision > 0)
                      ? col.type.precision
                      : LogicalType::kDefaultNumericPrecision;
              const uint8_t s =
                  (col.type.precision > 0)
                      ? col.type.scale
                      : LogicalType::kDefaultNumericScale;
              atttypmod = EncodeNumericTypmod(p, s);
              break;
            }
            case TypeId::SQL_NULL:
            case TypeId::INVALID:
              break;
          }

          const std::vector<Value> full_row = {
              Value::MakeInt8(rel_oid),
              Value::MakeText(col.name),
              Value::MakeInt8(static_cast<int64_t>(col.type.PgOid())),
              Value::MakeInt4(-1),  // attstattarget
              Value::MakeInt4(attlen),
              Value::MakeInt4(static_cast<int32_t>(i + 1)),  // 1-based attnum
              Value::MakeInt4(0),                            // attndims
              Value::MakeInt4(-1),                           // attcacheoff
              Value::MakeInt4(atttypmod),
              Value::MakeBool(attbyval),
              Value::MakeText(attalign),
              Value::MakeText(attstorage),
              Value::MakeText(""),  // attcompression
              Value::MakeBool(!col.nullable),
              Value::MakeBool(false),  // atthasdef
              Value::MakeBool(false),  // atthasmissing
              Value::MakeText(""),     // attidentity
              Value::MakeText(""),     // attgenerated
              Value::MakeBool(false),  // attisdropped
              Value::MakeBool(true),   // attislocal
              Value::MakeInt4(0),      // attinhcount
              Value::MakeInt8(attcollation),
          };
          rows.push_back(
              detail::ProjectVirtualRow(full_row, projected_col_indices));
        }
      }
      return rows;
    }

    case VirtualTableKind::PG_INDEX: {
      if (catalog == nullptr) {
        return rows;
      }
      for (const auto& tbl : catalog->ListTables()) {
        if (tbl == nullptr) {
          continue;
        }
        const int64_t indrelid = PgTableOid(tbl->table_id);

        auto build_vec_str = [&](std::span<const uint32_t> col_indices,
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
            const bool is_text =
                (ci < tbl->columns.size() &&
                 tbl->columns[ci].type.id == TypeId::TEXT);
            indcoll +=
                std::to_string(is_text ? kDefaultCollationOid : int64_t{0});
            indclass += "0";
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
          rows.push_back(
              detail::ProjectVirtualRow(full_row, projected_col_indices));
        };

        if (HasExplicitPrimaryKey(*tbl)) {
          std::vector<uint8_t> pk_descs(tbl->pk_col_indices.size(), 0);
          build_vec_str(tbl->pk_col_indices, pk_descs, /*is_pk=*/true,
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
          build_vec_str(cols, descs, /*is_pk=*/false, idx.is_unique,
                        PgIndexOid(idx.index_id));
        }
      }
      return rows;
    }

    case VirtualTableKind::PG_ROLES: {
      const std::vector<Value> r0 = {
          Value::MakeInt8(kDefaultOwnerOid),
          Value::MakeText("rocksql"),
          Value::MakeBool(true),
          Value::MakeBool(true),
          Value::MakeBool(true),
          Value::MakeBool(true),
          Value::MakeBool(true),
          Value::MakeBool(false),
          Value::MakeBool(true),
          Value::MakeInt4(-1),
      };
      rows.push_back(detail::ProjectVirtualRow(r0, projected_col_indices));
      return rows;
    }

    case VirtualTableKind::PG_ATTRDEF:
    case VirtualTableKind::PG_CONSTRAINT:
    case VirtualTableKind::PG_INHERITS:
    case VirtualTableKind::PG_TABLESPACE:
    case VirtualTableKind::PG_STATISTIC_EXT:
    case VirtualTableKind::PG_PUBLICATION:
    case VirtualTableKind::PG_PUBLICATION_NAMESPACE:
    case VirtualTableKind::PG_PUBLICATION_REL:
    case VirtualTableKind::PG_POLICY:
    case VirtualTableKind::PG_REWRITE:
    case VirtualTableKind::PG_TRIGGER:
    case VirtualTableKind::PG_RULES:
      return rows;
  }

  return rows;
}

}  // namespace rocksql
