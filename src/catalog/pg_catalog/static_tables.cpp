// =============================================================================
// catalog/pg_catalog/static_tables.cpp — Static Built-In Virtual Relations
// =============================================================================
//
// Defines the three fixed-content `pg_catalog` relations that expose RockSQL's
// access methods, default collation, and built-in superuser role:
//
//   1. `pg_am`        — `heap` (2) plus all index AMs in `AllIndexAmDescriptors`
//   2. `pg_collation` — `default` (100)
//   3. `pg_roles`     — `rocksql` (10)
//
// (`pg_namespace` and `pg_type` are live-materialized in
// `pg_live_catalog_tables.cpp` to reflect dynamic schema & composite-type DDL.)
//
// Each relation keeps its schema, row estimate, and static row synthesizer
// immediately adjacent for effortless reading and verification.
// =============================================================================

#include "catalog/pg_catalog_virtual.hpp"

#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "catalog/index_am.hpp"

namespace rocksql::pg_catalog_detail {
namespace {

static_assert(kBtreeAmOid == kIndexAmOidBtree);
static_assert(kHnswAmOid == kIndexAmOidHnsw);
static_assert(kBm25AmOid == kIndexAmOidBm25);
static_assert(kTrigramAmOid == kIndexAmOidTrigram);
static_assert(kGraphAmOid == kIndexAmOidGraph);
static_assert(kGinAmOid == kIndexAmOidGin);
static_assert(kGistAmOid == kIndexAmOidGist);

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

double EstimatePgAmRows(const CatalogView& /*catalog*/) noexcept {
  return static_cast<double>(2 + AllIndexAmDescriptors().size());
}

std::vector<std::vector<Value>> MaterializePgAm(
    const CatalogView& /*catalog*/,
    std::span<const uint32_t> projected_col_indices) {
  const auto index_ams = AllIndexAmDescriptors();
  std::vector<std::vector<Value>> rows;
  rows.reserve(2 + index_ams.size());

  // Table access methods (`amtype = 't'`): PostgreSQL built-in `heap` (OID 2)
  // and RockSQL native columnar `pax` (OID 3301).
  const std::vector<Value> heap_row = {
      Value::MakeInt8(kPgHeapTableAmOid), Value::MakeText("heap"),
      Value::MakeInt8(0), Value::MakeText("t")};
  rows.push_back(ProjectVirtualRow(heap_row, projected_col_indices));

  const std::vector<Value> pax_row = {Value::MakeInt8(kPgPaxTableAmOid),
                                      Value::MakeText("pax"),
                                      Value::MakeInt8(0), Value::MakeText("t")};
  rows.push_back(ProjectVirtualRow(pax_row, projected_col_indices));

  // Registered secondary index access methods (`amtype = 'i'`) in canonical
  // registration order (`403`, `600`, `601`, `602`, `603`, `2742`, `783`).
  for (const IndexAmDescriptor& am : index_ams) {
    const std::vector<Value> am_row = {
        Value::MakeInt8(am.pg_am_oid),
        Value::MakeText(std::string(am.sql_name)), Value::MakeInt8(0),
        Value::MakeText("i")};
    rows.push_back(ProjectVirtualRow(am_row, projected_col_indices));
  }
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
      .estimate_rows = &EstimatePgAmRows,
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
