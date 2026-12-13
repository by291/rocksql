// =============================================================================
// catalog/pg_catalog/static_tables.cpp — Static Built-In Virtual Relations
// =============================================================================
//
// Defines the four fixed-content `pg_catalog` relations that expose RockSQL's
// scalar types, access methods, default collation, and built-in superuser role:
//
//   1. `pg_type`      — 11 built-in PostgreSQL scalar type OIDs
//   2. `pg_am`        — `heap` (2), `btree` (403)
//   3. `pg_collation` — `default` (100)
//   4. `pg_roles`     — `rocksql` (10)
//
// (`pg_namespace` is live-materialized in `live_tables.cpp` to reflect dynamic
// `CREATE/DROP/ALTER SCHEMA` mutations.)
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
double EstimateFixedRows(const CatalogView& /*catalog*/) noexcept {
  return static_cast<double>(N);
}

// =============================================================================
// 1. pg_am
// =============================================================================
// =============================================================================

const VirtualColumnDef kPgAmCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"amname", LogicalType{TypeId::TEXT}},
    {"amhandler", LogicalType{TypeId::INT8}},
    {"amtype", LogicalType{TypeId::TEXT}},
};

std::vector<std::vector<Value>> MaterializePgAm(
    const CatalogView& /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<std::vector<Value>> rows;
  const std::vector<Value> r0 = {Value::MakeInt8(kHeapAmOid),
                                 Value::MakeText("heap"), Value::MakeInt8(0),
                                 Value::MakeText("t")};
  const std::vector<Value> r1 = {Value::MakeInt8(kBtreeAmOid),
                                 Value::MakeText("btree"), Value::MakeInt8(0),
                                 Value::MakeText("i")};
  const std::vector<Value> r2 = {Value::MakeInt8(kHnswAmOid),
                                 Value::MakeText("hnsw"), Value::MakeInt8(0),
                                 Value::MakeText("i")};
  const std::vector<Value> r3 = {Value::MakeInt8(kBm25AmOid),
                                 Value::MakeText("bm25"), Value::MakeInt8(0),
                                 Value::MakeText("i")};
  const std::vector<Value> r4 = {Value::MakeInt8(kTrigramAmOid),
                                 Value::MakeText("trigram"), Value::MakeInt8(0),
                                 Value::MakeText("i")};
  rows.push_back(ProjectVirtualRow(r0, projected_col_indices));
  rows.push_back(ProjectVirtualRow(r1, projected_col_indices));
  rows.push_back(ProjectVirtualRow(r2, projected_col_indices));
  rows.push_back(ProjectVirtualRow(r3, projected_col_indices));
  rows.push_back(ProjectVirtualRow(r4, projected_col_indices));
  return rows;
}

// =============================================================================
// 4. pg_collation
// =============================================================================

const VirtualColumnDef kPgCollationCols[] = {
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
    const CatalogView& /*catalog*/,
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

const VirtualColumnDef kPgRolesCols[] = {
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
    const CatalogView& /*catalog*/,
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
      .name = "pg_am",
      .columns = kPgAmCols,
      .estimate_rows = &EstimateFixedRows<5>,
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
