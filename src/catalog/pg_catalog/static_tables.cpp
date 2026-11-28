// =============================================================================
// catalog/pg_catalog/static_tables.cpp — Static Built-In Virtual Relations
// =============================================================================
//
// Defines the five fixed-content `pg_catalog` relations that expose RockSQL's
// namespaces, scalar types, access methods, default collation, and built-in
// superuser role:
//
//   1. `pg_namespace` — `pg_catalog` (11), `public` (2200)
//   2. `pg_type`      — 11 built-in PostgreSQL scalar type OIDs
//   3. `pg_am`        — `heap` (2), `btree` (403)
//   4. `pg_collation` — `default` (100)
//   5. `pg_roles`     — `rocksql` (10)
//
// Each relation keeps its schema, row estimate, and static row synthesizer
// immediately adjacent for effortless reading and verification.
// =============================================================================

#include "catalog/pg_catalog_virtual.hpp"

#include <cstdint>
#include <iterator>
#include <span>
#include <vector>

namespace rocksql::pg_catalog_detail {
namespace {

template <int N>
double EstimateFixedRows(const Catalog* /*catalog*/) noexcept {
  return static_cast<double>(N);
}

// =============================================================================
// 1. pg_namespace
// =============================================================================

constexpr VirtualColumnDef kPgNamespaceCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"nspname", LogicalType{TypeId::TEXT}},
    {"nspowner", LogicalType{TypeId::INT8}},
};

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

// =============================================================================
// 2. pg_type
// =============================================================================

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

// =============================================================================
// 3. pg_am
// =============================================================================

constexpr VirtualColumnDef kPgAmCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"amname", LogicalType{TypeId::TEXT}},
    {"amhandler", LogicalType{TypeId::INT8}},
    {"amtype", LogicalType{TypeId::TEXT}},
};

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

// =============================================================================
// 4. pg_collation
// =============================================================================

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

// =============================================================================
// 5. pg_roles
// =============================================================================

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

}  // namespace

// -----------------------------------------------------------------------------
// Category Registration
// -----------------------------------------------------------------------------

void RegisterStaticPgCatalogTables(VirtualCatalogRegistry& registry) {
  registry.RegisterTable(VirtualTable{
      .name = "pg_namespace",
      .columns = kPgNamespaceCols,
      .estimate_rows = &EstimateFixedRows<2>,
      .materialize = &MaterializePgNamespace,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_type",
      .columns = kPgTypeCols,
      .estimate_rows = &EstimateFixedRows<11>,
      .materialize = &MaterializePgType,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_am",
      .columns = kPgAmCols,
      .estimate_rows = &EstimateFixedRows<2>,
      .materialize = &MaterializePgAm,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_collation",
      .columns = kPgCollationCols,
      .estimate_rows = &EstimateFixedRows<1>,
      .materialize = &MaterializePgCollation,
  });

  registry.RegisterTable(VirtualTable{
      .name = "pg_roles",
      .columns = kPgRolesCols,
      .estimate_rows = &EstimateFixedRows<1>,
      .materialize = &MaterializePgRoles,
  });
}

}  // namespace rocksql::pg_catalog_detail
