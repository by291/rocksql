// =============================================================================
// catalog/pg_catalog_virtual.cpp — Virtual System Catalog Registry & Formatters
// =============================================================================
//
// Implements RockSQL's virtual `pg_catalog.*` metadata tables and PostgreSQL
// catalog formatting utilities declared in `catalog/pg_catalog_virtual.hpp`.
//
// Design:
//   All 20 `VirtualTableKind` relations are registered in a single compile-time
//   validated descriptor table (`kVirtualTableRegistry`), pairing each kind with
//   its exact relation name, static column schema function, and optional row
//   materializer (`nullptr` for empty compatibility views). This eliminates
//   duplicated `switch (VirtualTableKind)` chains across name lookup, schema
//   inspection, and row synthesis so adding a new system view requires only one
//   schema descriptor and one registry entry.
// =============================================================================

#include "catalog/pg_catalog_virtual.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Static Virtual Table Column Schemas
// -----------------------------------------------------------------------------

constexpr VirtualColumnDef kPgClassCols[] = {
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
};

constexpr VirtualColumnDef kPgNamespaceCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"nspname", LogicalType{TypeId::TEXT}},
    {"nspowner", LogicalType{TypeId::INT8}},
};

constexpr VirtualColumnDef kPgAttributeCols[] = {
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

constexpr VirtualColumnDef kPgTypeCols[] = {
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

constexpr VirtualColumnDef kPgIndexCols[] = {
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

constexpr VirtualColumnDef kPgAmCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"amname", LogicalType{TypeId::TEXT}},
    {"amhandler", LogicalType{TypeId::INT8}},
    {"amtype", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgAttrdefCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"adrelid", LogicalType{TypeId::INT8}},
    {"adnum", LogicalType{TypeId::INT4}},
    {"adbin", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgCollationCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"collname", LogicalType{TypeId::TEXT}},
    {"collnamespace", LogicalType{TypeId::INT8}},
    {"collowner", LogicalType{TypeId::INT8}},
    {"collprovider", LogicalType{TypeId::TEXT}},
    {"collisdeterministic", LogicalType{TypeId::BOOLEAN}},
    {"collencoding", LogicalType{TypeId::INT4}},
    {"collcollate", LogicalType{TypeId::TEXT}},
    {"collctype", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgConstraintCols[] = {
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
};

constexpr VirtualColumnDef kPgInheritsCols[] = {
    {"inhrelid", LogicalType{TypeId::INT8}},
    {"inhparent", LogicalType{TypeId::INT8}},
    {"inhseqno", LogicalType{TypeId::INT4}},
    {"inhdetachpending", LogicalType{TypeId::BOOLEAN}},
};

constexpr VirtualColumnDef kPgTablespaceCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"spcname", LogicalType{TypeId::TEXT}},
    {"spcowner", LogicalType{TypeId::INT8}},
};

constexpr VirtualColumnDef kPgStatisticExtCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"stxrelid", LogicalType{TypeId::INT8}},
    {"stxname", LogicalType{TypeId::TEXT}},
    {"stxnamespace", LogicalType{TypeId::INT8}},
    {"stxowner", LogicalType{TypeId::INT8}},
    {"stxstattarget", LogicalType{TypeId::INT4}},
    {"stxkind", LogicalType{TypeId::TEXT}},
    {"stxkeys", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgPublicationCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"pubname", LogicalType{TypeId::TEXT}},
    {"pubowner", LogicalType{TypeId::INT8}},
    {"puballtables", LogicalType{TypeId::BOOLEAN}},
    {"pubinsert", LogicalType{TypeId::BOOLEAN}},
    {"pubupdate", LogicalType{TypeId::BOOLEAN}},
    {"pubdelete", LogicalType{TypeId::BOOLEAN}},
    {"pubtruncate", LogicalType{TypeId::BOOLEAN}},
    {"pubviaroot", LogicalType{TypeId::BOOLEAN}},
};

constexpr VirtualColumnDef kPgPublicationNamespaceCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"pnpubid", LogicalType{TypeId::INT8}},
    {"pnnspid", LogicalType{TypeId::INT8}},
};

constexpr VirtualColumnDef kPgPublicationRelCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"prpubid", LogicalType{TypeId::INT8}},
    {"prrelid", LogicalType{TypeId::INT8}},
    {"prqual", LogicalType{TypeId::TEXT}},
    {"prattrs", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgPolicyCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"polname", LogicalType{TypeId::TEXT}},
    {"polrelid", LogicalType{TypeId::INT8}},
    {"polcmd", LogicalType{TypeId::TEXT}},
    {"polpermissive", LogicalType{TypeId::BOOLEAN}},
    {"polroles", LogicalType{TypeId::TEXT}},
    {"polqual", LogicalType{TypeId::TEXT}},
    {"polwithcheck", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgRewriteCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"rulename", LogicalType{TypeId::TEXT}},
    {"ev_class", LogicalType{TypeId::INT8}},
    {"ev_type", LogicalType{TypeId::TEXT}},
    {"ev_enabled", LogicalType{TypeId::TEXT}},
    {"is_instead", LogicalType{TypeId::BOOLEAN}},
    {"ev_qual", LogicalType{TypeId::TEXT}},
    {"ev_action", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgTriggerCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"tgrelid", LogicalType{TypeId::INT8}},
    {"tgparentid", LogicalType{TypeId::INT8}},
    {"tgname", LogicalType{TypeId::TEXT}},
    {"tgfoid", LogicalType{TypeId::INT8}},
    {"tgtype", LogicalType{TypeId::INT4}},
    {"tgenabled", LogicalType{TypeId::TEXT}},
    {"tgisinternal", LogicalType{TypeId::BOOLEAN}},
};

constexpr VirtualColumnDef kPgRulesCols[] = {
    {"schemaname", LogicalType{TypeId::TEXT}},
    {"tablename", LogicalType{TypeId::TEXT}},
    {"rulename", LogicalType{TypeId::TEXT}},
    {"definition", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kPgRolesCols[] = {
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
};

template <const auto& Cols>
constexpr std::span<const VirtualColumnDef> StaticSchema() noexcept {
  return Cols;
}

// -----------------------------------------------------------------------------
// Row Materialization Helpers & Per-Relation Synthesizers
// -----------------------------------------------------------------------------

std::vector<Value> ProjectVirtualRow(
    std::span<const Value> full_row,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<Value> out;
  out.reserve(projected_col_indices.size());
  for (uint32_t col_idx : projected_col_indices) {
    out.push_back(col_idx < full_row.size() ? full_row[col_idx] : Value::Null());
  }
  return out;
}

std::vector<Value> MakePgClassRow(int64_t oid, const std::string& relname,
                                  int64_t relnamespace, int64_t relam,
                                  bool relhasindex, std::string relkind,
                                  int32_t relnatts, double reltuples,
                                  std::string relreplident) {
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

std::vector<std::vector<Value>> MaterializePgNamespace(
    const Catalog* /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  const std::vector<Value> r0 = {Value::MakeInt8(kPgCatalogNsOid),
                                 Value::MakeText("pg_catalog"),
                                 Value::MakeInt8(kDefaultOwnerOid)};
  const std::vector<Value> r1 = {Value::MakeInt8(kPublicNsOid),
                                 Value::MakeText("public"),
                                 Value::MakeInt8(kDefaultOwnerOid)};
  rows.push_back(ProjectVirtualRow(r0, projected_col_indices));
  rows.push_back(ProjectVirtualRow(r1, projected_col_indices));
  return rows;
}

std::vector<std::vector<Value>> MaterializePgAm(
    const Catalog* /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  const std::vector<Value> r0 = {Value::MakeInt8(kHeapAmOid),
                                 Value::MakeText("heap"),
                                 Value::MakeInt8(0),
                                 Value::MakeText("t")};
  const std::vector<Value> r1 = {Value::MakeInt8(kBtreeAmOid),
                                 Value::MakeText("btree"),
                                 Value::MakeInt8(0),
                                 Value::MakeText("i")};
  rows.push_back(ProjectVirtualRow(r0, projected_col_indices));
  rows.push_back(ProjectVirtualRow(r1, projected_col_indices));
  return rows;
}

std::vector<std::vector<Value>> MaterializePgCollation(
    const Catalog* /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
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
  rows.push_back(ProjectVirtualRow(r0, projected_col_indices));
  return rows;
}

std::vector<std::vector<Value>> MaterializePgType(
    const Catalog* /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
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

  std::vector<std::vector<Value>> rows;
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
    rows.push_back(ProjectVirtualRow(full_row, projected_col_indices));
  }
  return rows;
}

std::vector<std::vector<Value>> MaterializePgClass(
    const Catalog* catalog, std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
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
    const int32_t natts = static_cast<int32_t>(VirtualUserColumnCount(*tbl));

    double reltuples = 0.0;
    if (const auto stats = catalog->GetTableStats(tbl->table_id);
        stats.has_value()) {
      reltuples = static_cast<double>(stats->row_count);
    }

    const std::vector<Value> tbl_row = MakePgClassRow(
        PgTableOid(tbl->table_id), tbl->table_name, ns_oid, kHeapAmOid,
        has_index, "r", natts, reltuples, "d");
    rows.push_back(ProjectVirtualRow(tbl_row, projected_col_indices));

    if (has_pk) {
      const std::vector<Value> pk_row = MakePgClassRow(
          PgPkIndexOid(tbl->table_id), tbl->table_name + "_pkey", ns_oid,
          kBtreeAmOid, false, "i",
          static_cast<int32_t>(tbl->pk_col_indices.size()), reltuples, "n");
      rows.push_back(ProjectVirtualRow(pk_row, projected_col_indices));
    }

    for (const IndexCatalogEntry& idx : tbl->indexes) {
      const std::vector<Value> idx_row = MakePgClassRow(
          PgIndexOid(idx.index_id), idx.index_name, ns_oid, kBtreeAmOid, false,
          "i", static_cast<int32_t>(idx.key_columns.size()), reltuples, "n");
      rows.push_back(ProjectVirtualRow(idx_row, projected_col_indices));
    }
  }
  return rows;
}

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
      meta.attlen = 8;
      meta.attbyval = true;
      meta.attalign = "d";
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
      const uint8_t s = (type.precision > 0)
                            ? type.scale
                            : LogicalType::kDefaultNumericScale;
      meta.atttypmod = EncodeNumericTypmod(p, s);
      break;
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      break;
  }
  return meta;
}

std::vector<std::vector<Value>> MaterializePgAttribute(
    const Catalog* catalog, std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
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
      const PgAttributeMeta meta = BuildPgAttributeMeta(col.type);

      const std::vector<Value> full_row = {
          Value::MakeInt8(rel_oid),
          Value::MakeText(col.name),
          Value::MakeInt8(static_cast<int64_t>(col.type.PgOid())),
          Value::MakeInt4(-1),  // attstattarget
          Value::MakeInt4(meta.attlen),
          Value::MakeInt4(static_cast<int32_t>(i + 1)),  // 1-based attnum
          Value::MakeInt4(0),                            // attndims
          Value::MakeInt4(-1),                           // attcacheoff
          Value::MakeInt4(meta.atttypmod),
          Value::MakeBool(meta.attbyval),
          Value::MakeText(meta.attalign),
          Value::MakeText(meta.attstorage),
          Value::MakeText(""),  // attcompression
          Value::MakeBool(!col.nullable),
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

std::vector<std::vector<Value>> MaterializePgIndex(
    const Catalog* catalog, std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  if (catalog == nullptr) {
    return rows;
  }

  for (const auto& tbl : catalog->ListTables()) {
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
        const bool is_text =
            (ci < tbl->columns.size() &&
             tbl->columns[ci].type.id == TypeId::TEXT);
        indcoll += std::to_string(is_text ? kDefaultCollationOid : int64_t{0});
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

std::vector<std::vector<Value>> MaterializePgRoles(
    const Catalog* /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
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
  rows.push_back(ProjectVirtualRow(r0, projected_col_indices));
  return rows;
}

// -----------------------------------------------------------------------------
// Declarative Virtual Catalog Registry
// -----------------------------------------------------------------------------

using VirtualSchemaFn = std::span<const VirtualColumnDef> (*)() noexcept;
using VirtualMaterializeFn = std::vector<std::vector<Value>> (*)(
    const Catalog* catalog, std::span<const uint32_t> projected_col_indices);

struct VirtualTableSpec {
  VirtualTableKind kind;
  std::string_view name;
  VirtualSchemaFn schema_fn;
  VirtualMaterializeFn materialize_fn;  // nullptr => empty compatibility view
};

// Registry pairing every `VirtualTableKind` with its exact relation name,
// static column schema function, and optional row materializer. Ordered
// alongside `VirtualTableIndex` below and validated at compile time.
constexpr auto kVirtualTableRegistry = std::to_array<VirtualTableSpec>({
    {VirtualTableKind::PG_CLASS, "pg_class", &StaticSchema<kPgClassCols>,
     &MaterializePgClass},
    {VirtualTableKind::PG_NAMESPACE, "pg_namespace",
     &StaticSchema<kPgNamespaceCols>, &MaterializePgNamespace},
    {VirtualTableKind::PG_ATTRIBUTE, "pg_attribute",
     &StaticSchema<kPgAttributeCols>, &MaterializePgAttribute},
    {VirtualTableKind::PG_TYPE, "pg_type", &StaticSchema<kPgTypeCols>,
     &MaterializePgType},
    {VirtualTableKind::PG_INDEX, "pg_index", &StaticSchema<kPgIndexCols>,
     &MaterializePgIndex},
    {VirtualTableKind::PG_AM, "pg_am", &StaticSchema<kPgAmCols>,
     &MaterializePgAm},
    {VirtualTableKind::PG_ATTRDEF, "pg_attrdef", &StaticSchema<kPgAttrdefCols>,
     nullptr},
    {VirtualTableKind::PG_COLLATION, "pg_collation",
     &StaticSchema<kPgCollationCols>, &MaterializePgCollation},
    {VirtualTableKind::PG_CONSTRAINT, "pg_constraint",
     &StaticSchema<kPgConstraintCols>, nullptr},
    {VirtualTableKind::PG_INHERITS, "pg_inherits",
     &StaticSchema<kPgInheritsCols>, nullptr},
    {VirtualTableKind::PG_TABLESPACE, "pg_tablespace",
     &StaticSchema<kPgTablespaceCols>, nullptr},
    {VirtualTableKind::PG_STATISTIC_EXT, "pg_statistic_ext",
     &StaticSchema<kPgStatisticExtCols>, nullptr},
    {VirtualTableKind::PG_PUBLICATION, "pg_publication",
     &StaticSchema<kPgPublicationCols>, nullptr},
    {VirtualTableKind::PG_PUBLICATION_NAMESPACE, "pg_publication_namespace",
     &StaticSchema<kPgPublicationNamespaceCols>, nullptr},
    {VirtualTableKind::PG_PUBLICATION_REL, "pg_publication_rel",
     &StaticSchema<kPgPublicationRelCols>, nullptr},
    {VirtualTableKind::PG_POLICY, "pg_policy", &StaticSchema<kPgPolicyCols>,
     nullptr},
    {VirtualTableKind::PG_REWRITE, "pg_rewrite", &StaticSchema<kPgRewriteCols>,
     nullptr},
    {VirtualTableKind::PG_TRIGGER, "pg_trigger", &StaticSchema<kPgTriggerCols>,
     nullptr},
    {VirtualTableKind::PG_RULES, "pg_rules", &StaticSchema<kPgRulesCols>,
     nullptr},
    {VirtualTableKind::PG_ROLES, "pg_roles", &StaticSchema<kPgRolesCols>,
     &MaterializePgRoles},
});

constexpr size_t kNumVirtualTables = kVirtualTableRegistry.size();
constexpr size_t kInvalidVirtualTableIndex =
    std::numeric_limits<size_t>::max();

template <VirtualTableKind Kind, size_t Index>
constexpr size_t CheckedVirtualTableIndex() noexcept {
  static_assert(
      Index < kVirtualTableRegistry.size(),
      "kVirtualTableRegistry is missing an entry for VirtualTableKind");
  static_assert(
      kVirtualTableRegistry[Index].kind == Kind,
      "kVirtualTableRegistry entry disagrees with VirtualTableIndex");
  return Index;
}

// Exhaustively maps every `VirtualTableKind` enumerator to its exact index in
// `kVirtualTableRegistry`. Intentionally omits `default:` inside the `switch`
// so `-Wswitch` (under `-Wall -Wextra -Wpedantic`) immediately flags any newly
// added `VirtualTableKind` enumerator without updating
// `pg_catalog_virtual.cpp`, while `CheckedVirtualTableIndex` rejects missing or
// colliding registry entries.
constexpr size_t VirtualTableIndex(VirtualTableKind kind) noexcept {
  switch (kind) {
    case VirtualTableKind::PG_CLASS:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_CLASS, 0>();
    case VirtualTableKind::PG_NAMESPACE:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_NAMESPACE, 1>();
    case VirtualTableKind::PG_ATTRIBUTE:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_ATTRIBUTE, 2>();
    case VirtualTableKind::PG_TYPE:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_TYPE, 3>();
    case VirtualTableKind::PG_INDEX:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_INDEX, 4>();
    case VirtualTableKind::PG_AM:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_AM, 5>();
    case VirtualTableKind::PG_ATTRDEF:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_ATTRDEF, 6>();
    case VirtualTableKind::PG_COLLATION:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_COLLATION, 7>();
    case VirtualTableKind::PG_CONSTRAINT:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_CONSTRAINT, 8>();
    case VirtualTableKind::PG_INHERITS:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_INHERITS, 9>();
    case VirtualTableKind::PG_TABLESPACE:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_TABLESPACE, 10>();
    case VirtualTableKind::PG_STATISTIC_EXT:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_STATISTIC_EXT,
                                      11>();
    case VirtualTableKind::PG_PUBLICATION:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_PUBLICATION, 12>();
    case VirtualTableKind::PG_PUBLICATION_NAMESPACE:
      return CheckedVirtualTableIndex<
          VirtualTableKind::PG_PUBLICATION_NAMESPACE, 13>();
    case VirtualTableKind::PG_PUBLICATION_REL:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_PUBLICATION_REL,
                                      14>();
    case VirtualTableKind::PG_POLICY:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_POLICY, 15>();
    case VirtualTableKind::PG_REWRITE:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_REWRITE, 16>();
    case VirtualTableKind::PG_TRIGGER:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_TRIGGER, 17>();
    case VirtualTableKind::PG_RULES:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_RULES, 18>();
    case VirtualTableKind::PG_ROLES:
      return CheckedVirtualTableIndex<VirtualTableKind::PG_ROLES, 19>();
  }
  return kInvalidVirtualTableIndex;
}

constexpr bool ValidateVirtualTableRegistry() noexcept {
  for (size_t i = 0; i < kVirtualTableRegistry.size(); ++i) {
    const VirtualTableSpec& spec = kVirtualTableRegistry[i];
    if (VirtualTableIndex(spec.kind) != i) {
      return false;
    }
    if (spec.name.empty() || spec.schema_fn == nullptr ||
        spec.schema_fn().empty()) {
      return false;
    }
    for (size_t j = i + 1; j < kVirtualTableRegistry.size(); ++j) {
      if (spec.name == kVirtualTableRegistry[j].name) {
        return false;
      }
    }
  }
  return true;
}

static_assert(
    ValidateVirtualTableRegistry(),
    "kVirtualTableRegistry must match enum VirtualTableKind with unique names");

const VirtualTableSpec* LookupVirtualTableSpec(VirtualTableKind kind) noexcept {
  const size_t idx = VirtualTableIndex(kind);
  if (idx >= kVirtualTableRegistry.size()) {
    return nullptr;
  }
  return &kVirtualTableRegistry[idx];
}

std::array<VirtualTableInfo, kNumVirtualTables> BuildVirtualTableInfos() {
  std::array<VirtualTableInfo, kNumVirtualTables> infos{};
  for (size_t i = 0; i < kNumVirtualTables; ++i) {
    const VirtualTableSpec& spec = kVirtualTableRegistry[i];
    const std::span<const VirtualColumnDef> cols = spec.schema_fn();
    infos[i] = VirtualTableInfo{
        spec.kind,
        spec.name,
        std::vector<VirtualColumnDef>(cols.begin(), cols.end()),
    };
  }
  return infos;
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Virtual Catalog & Metadata Formatter Entry Points
// -----------------------------------------------------------------------------

std::optional<VirtualTableKind> LookupVirtualCatalogTable(
    std::string_view name) noexcept {
  for (const VirtualTableSpec& spec : kVirtualTableRegistry) {
    if (spec.name == name) {
      return spec.kind;
    }
  }
  return std::nullopt;
}

std::string_view VirtualTableName(VirtualTableKind kind) noexcept {
  const VirtualTableSpec* spec = LookupVirtualTableSpec(kind);
  if (spec == nullptr) {
    assert(false && "Unknown VirtualTableKind passed to VirtualTableName");
    return {};
  }
  return spec->name;
}

std::span<const VirtualColumnDef> VirtualTableSchema(
    VirtualTableKind kind) noexcept {
  const VirtualTableSpec* spec = LookupVirtualTableSpec(kind);
  if (spec == nullptr) {
    assert(false && "Unknown VirtualTableKind passed to VirtualTableSchema");
    return {};
  }
  return spec->schema_fn();
}

const VirtualTableInfo& GetVirtualTableInfo(VirtualTableKind kind) {
  static const std::array<VirtualTableInfo, kNumVirtualTables> kInfos =
      BuildVirtualTableInfos();
  const size_t idx = VirtualTableIndex(kind);
  if (idx >= kInfos.size()) {
    assert(false && "Unknown VirtualTableKind passed to GetVirtualTableInfo");
    static const VirtualTableInfo kInvalidInfo{
        VirtualTableKind::PG_CLASS, std::string_view{}, {}};
    return kInvalidInfo;
  }
  return kInfos[idx];
}

std::vector<std::vector<Value>> MaterializeVirtualTableRows(
    VirtualTableKind kind, const Catalog* catalog,
    std::span<const uint32_t> projected_col_indices) {
  const VirtualTableSpec* spec = LookupVirtualTableSpec(kind);
  if (spec == nullptr) {
    assert(false &&
           "Unknown VirtualTableKind passed to MaterializeVirtualTableRows");
    return {};
  }
  if (spec->materialize_fn == nullptr) {
    return {};
  }
  return spec->materialize_fn(catalog, projected_col_indices);
}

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
    if (ch >= 'A' && ch <= 'Z') {
      lower.push_back(static_cast<char>(ch - 'A' + 'a'));
    } else {
      lower.push_back(ch);
    }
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
