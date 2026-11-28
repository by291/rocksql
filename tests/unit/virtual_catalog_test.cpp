// =============================================================================
// tests/unit/virtual_catalog_test.cpp — Virtual pg_catalog Registry Unit Tests
// =============================================================================
//
// Verifies the self-contained `VirtualTable` descriptor contract, central
// `VirtualCatalogRegistry` singleton invariants, always-active atomic
// `TryRegisterTable` validation (including under `-DNDEBUG`), row-count
// estimation fidelity, schema-to-row column alignment, and null-pointer safety.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <span>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "catalog/pg_catalog_virtual.hpp"

using namespace rocksql;

namespace {

constexpr VirtualColumnDef kSampleCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"name", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kDupCols[] = {
    {"oid", LogicalType{TypeId::INT8}},
    {"oid", LogicalType{TypeId::TEXT}},
};

constexpr VirtualColumnDef kEmptyNameCol[] = {
    {"", LogicalType{TypeId::INT8}},
};

}  // namespace

TEST(VirtualCatalogTest, AllBuiltinsRegisteredAndAligned) {
  const VirtualCatalogRegistry& registry = VirtualCatalogRegistry::Instance();
  const auto& all = registry.AllTables();

  // All 21 PostgreSQL compatibility virtual relations must be registered.
  EXPECT_EQ(all.size(), 21u);

  std::unordered_set<std::string_view> seen_tables;
  for (const auto& table : all) {
    ASSERT_NE(table, nullptr);
    EXPECT_FALSE(table->name.empty());
    EXPECT_FALSE(table->columns.empty()) << table->name;
    EXPECT_TRUE(seen_tables.insert(table->name).second) << table->name;
    EXPECT_EQ(registry.Lookup(table->name), table.get()) << table->name;
    EXPECT_EQ(LookupVirtualCatalogTable(table->name), table.get())
        << table->name;

    // Column names within each table must be non-empty and unique.
    std::unordered_set<std::string_view> seen_cols;
    for (const VirtualColumnDef& col : table->columns) {
      EXPECT_FALSE(col.name.empty()) << table->name;
      EXPECT_TRUE(seen_cols.insert(col.name).second)
          << table->name << "." << col.name;
    }

    // For static non-empty tables (materializable without live `Catalog*`),
    // verify full-projection rows match `columns.size()` and every column type.
    std::vector<uint32_t> full_proj(table->columns.size());
    std::iota(full_proj.begin(), full_proj.end(), 0u);
    auto rows = MaterializeVirtualTableRows(table.get(), nullptr, full_proj);
    for (const auto& row : rows) {
      ASSERT_EQ(row.size(), table->columns.size()) << table->name;
      for (size_t c = 0; c < row.size(); ++c) {
        if (!row[c].IsNull()) {
          EXPECT_EQ(row[c].Type().id, table->columns[c].type.id)
              << table->name << "." << table->columns[c].name;
        }
      }
    }
  }
}

TEST(VirtualCatalogTest, TryRegisterTableValidatesAtomically) {
  VirtualCatalogRegistry reg;

  // Empty table name.
  EXPECT_FALSE(reg.TryRegisterTable(VirtualTable{"", kSampleCols}).ok());

  // Empty column span.
  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"empty_cols", {}}).ok());

  // Empty column name.
  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"empty_col_name", kEmptyNameCol}).ok());

  // Duplicate column names inside one table.
  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"dup_cols", kDupCols}).ok());

  EXPECT_TRUE(reg.AllTables().empty());

  // Valid registration succeeds; subsequent duplicate table name fails
  // atomically without mutating the registry.
  ASSERT_TRUE(
      reg.TryRegisterTable(VirtualTable{"my_virtual", kSampleCols}).ok());
  EXPECT_EQ(reg.AllTables().size(), 1u);
  ASSERT_NE(reg.Lookup("my_virtual"), nullptr);

  EXPECT_FALSE(
      reg.TryRegisterTable(VirtualTable{"my_virtual", kSampleCols}).ok());
  EXPECT_EQ(reg.AllTables().size(), 1u);
}

TEST(VirtualCatalogTest, EstimatesAndNullSafety) {
  // Exact row estimates preserved for static, live, and empty virtual tables.
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_namespace"),
                               nullptr),
      2.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_am"), nullptr),
      2.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_collation"),
                               nullptr),
      1.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_type"), nullptr),
      11.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_roles"), nullptr),
      1.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_attrdef"),
                               nullptr),
      0.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_class"), nullptr),
      16.0);
  EXPECT_DOUBLE_EQ(
      EstimateVirtualTableRows(LookupVirtualCatalogTable("pg_stat_activity"),
                               nullptr),
      1.0);

  // Unknown lookup & nullptr table safety.
  EXPECT_EQ(LookupVirtualCatalogTable("pg_nonexistent"), nullptr);
  EXPECT_DOUBLE_EQ(EstimateVirtualTableRows(nullptr, nullptr), 0.0);
  EXPECT_TRUE(MaterializeVirtualTableRows(nullptr, nullptr, {}).empty());
}
