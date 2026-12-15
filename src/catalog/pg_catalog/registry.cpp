// =============================================================================
// catalog/pg_catalog/registry.cpp — Virtual System Catalog Registry & Helpers
// =============================================================================
//
// Populates `VirtualCatalogRegistry::Instance()` deterministically from the
// four cohesive category modules (`pg_live_catalog_tables.cpp`,
// `rocksql_telemetry_views.cpp`, `static_tables.cpp`, `empty_views.cpp`),
// enforces always-active release-safe validation on every
// registration, and implements the shared row-projection and dispatch helpers.
// =============================================================================

#include "catalog/pg_catalog_virtual.hpp"

#include "common/obs/logging.hpp"

#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocksql {

// -----------------------------------------------------------------------------
// VirtualCatalogRegistry Implementation
// -----------------------------------------------------------------------------

const VirtualCatalogRegistry& VirtualCatalogRegistry::Instance() {
  static const std::unique_ptr<VirtualCatalogRegistry> kInstance = []() {
    auto reg = std::make_unique<VirtualCatalogRegistry>();

    // Explicitly invoke each category registrar in deterministic order so
    // adding a new virtual system relation never relies on cross-TU static
    // initialization order.
    pg_catalog_detail::RegisterLivePgCatalogTables(*reg);
    pg_catalog_detail::RegisterRocksqlTelemetryViews(*reg);
    pg_catalog_detail::RegisterStaticPgCatalogTables(*reg);
    pg_catalog_detail::RegisterEmptyPgCatalogViews(*reg);
    return reg;
  }();
  return *kInstance;
}

Status VirtualCatalogRegistry::TryRegisterTable(VirtualTable table) {
  // Phase 1: Validate all invariants and uniqueness BEFORE mutating internal
  // storage so failures leave the registry strictly untouched in every build
  // mode (including `-DNDEBUG` / `RelWithDebInfo`).
  if (table.name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "VirtualTable::name must not be empty");
  }
  if (table.columns.empty()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "VirtualTable::columns must not be empty for '{}'",
                          table.name);
  }
  if (table_by_name_.find(table.name) != table_by_name_.end()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Duplicate virtual catalog table '{}'", table.name);
  }

  std::unordered_set<std::string_view> seen_cols;
  seen_cols.reserve(table.columns.size());
  for (const VirtualColumnDef& col : table.columns) {
    if (col.name.empty()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "VirtualTable column name must not be empty in '{}'", table.name);
    }
    if (!seen_cols.insert(col.name).second) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "Duplicate column '{}' in virtual catalog table '{}'", col.name,
          table.name);
    }
  }

  // Phase 2: Commit ownership and index by canonical relation name.
  auto owned = std::make_unique<VirtualTable>(table);
  const VirtualTable* ptr = owned.get();

  table_by_name_.emplace(ptr->name, ptr);
  tables_.push_back(std::move(owned));
  return Status::Ok();
}

void VirtualCatalogRegistry::RegisterTable(VirtualTable table) {
  Status st = TryRegisterTable(table);
  if (!st.ok()) {
    RSQL_LOG(OPS, CRITICAL, "virtual_catalog_registry_fatal",
             KV("msg", st.message()));
    std::abort();
  }
}

const VirtualTable* VirtualCatalogRegistry::Lookup(
    std::string_view name) const noexcept {
  const auto it = table_by_name_.find(name);
  if (it == table_by_name_.end()) {
    return nullptr;
  }
  return it->second;
}

// -----------------------------------------------------------------------------
// Public Lookup, Row Estimation, Materialization & Projection Helpers
// -----------------------------------------------------------------------------

const VirtualTable* LookupVirtualCatalogTable(std::string_view name) noexcept {
  return VirtualCatalogRegistry::Instance().Lookup(name);
}

double EstimateVirtualTableRows(const VirtualTable* table,
                                const CatalogView& catalog) noexcept {
  if (table == nullptr || table->estimate_rows == nullptr) {
    return 0.0;
  }
  return table->estimate_rows(catalog);
}

std::vector<std::vector<Value>> MaterializeVirtualTableRows(
    const VirtualTable* table, const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices) {
  if (table == nullptr || table->materialize == nullptr) {
    return {};
  }
  return table->materialize(catalog, projected_col_indices);
}

std::vector<Value> ProjectVirtualRow(
    std::span<const Value> full_row,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<Value> out;
  out.reserve(projected_col_indices.size());
  for (uint32_t col_idx : projected_col_indices) {
    out.push_back(col_idx < full_row.size() ? full_row[col_idx]
                                            : Value::Null());
  }
  return out;
}

}  // namespace rocksql
