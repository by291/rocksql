// =============================================================================
// catalog/catalog_schema_view.cpp — Multi-Schema, `search_path` & VIEW Catalog
// =============================================================================
//
// Implements:
//   - Thread-local RAII `ScopedSearchPath` selector and effective search path
//     resolution (`ResolveEffectiveSearchPath`, `ResolveCreationSchema`,
//     `ResolveRelation`, `ResolveTable`, `ResolveView`, `ResolveSequence`,
//     `ResolveIndex`).
//   - Overlay-aware schema and view metadata lookups (`GetSchema`, `GetSchemaOid`,
//     `ListSchemas`, `GetView`, `GetViewById`, `ListViews`, `List*InSchema`,
//     and `ListDependentViewsOf*`).
//   - Transactional DDL overlay mutations for schemas and views:
//     `CreateSchemaInTxn`, `DropSchemaInTxn`, `RenameSchemaInTxn` (including
//     `SERIAL` default rewriting on moved tables), `CreateViewInTxn` (including
//     `CREATE OR REPLACE VIEW` compatibility & cycle checks), `DropViewInTxn`,
//     and `RenameViewInTxn`.
//
// Lock Hierarchy (strictly obeys `catalog/catalog.hpp`):
//   - `cache_mu_` (shared or unique) -> `seq_mu_` (leaf, not needed here).
//   - `Catalog` methods NEVER acquire `LockManager` MDL locks internally.
// =============================================================================

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_internal.hpp"
#include "catalog/pg_catalog_virtual.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

// Thread-local active session `search_path` (defaults to `{"$user", "public"}`
// when no `ScopedSearchPath` is installed on the current thread).
thread_local bool tls_has_search_path = false;
thread_local std::vector<std::string> tls_search_path;

// Returns true iff `schema_name` starts with PostgreSQL's reserved `"pg_"`
// system-schema prefix.
bool IsReservedSchemaName(std::string_view schema_name) noexcept {
  return schema_name.starts_with("pg_");
}

// Validates that a `CreateViewRequest` carries non-empty fields and unique
// non-empty column names before taking catalog locks.
Status ValidateCreateViewRequest(const CreateViewRequest& req) {
  if (req.view_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }
  if (req.query_sql.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "view query definition cannot be empty");
  }
  if (req.columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "view \"" + req.view_name +
                             "\" must have at least one column");
  }

  std::unordered_set<std::string_view> seen_cols;
  seen_cols.reserve(req.columns.size());
  for (const ViewColumnDef& col : req.columns) {
    if (col.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "view column name cannot be empty");
    }
    if (col.type.id == TypeId::INVALID || col.type.id == TypeId::SQL_NULL) {
      return Status::Error(
          SqlState::INVALID_TABLE_DEFINITION,
          "view column \"" + col.name + "\" has unsupported type");
    }
    if (!seen_cols.insert(col.name).second) {
      return Status::Error(SqlState::DUPLICATE_COLUMN,
                           "column \"" + col.name +
                               "\" specified more than once");
    }
  }
  return Status::Ok();
}

// Deduplicates and sorts a dependency ID vector in place so persisted JSON and
// dependency queries remain deterministic across restarts.
template <typename T>
void DeduplicateAndSort(std::vector<T>& vec) {
  std::sort(vec.begin(), vec.end());
  vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

}  // namespace

// =============================================================================
// RAII Thread-Local `ScopedSearchPath`
// =============================================================================

const std::vector<std::string>& ScopedSearchPath::DefaultPath() noexcept {
  static const std::vector<std::string> kDefault{"$user",
                                                 Catalog::kDefaultSchema};
  return kDefault;
}

ScopedSearchPath::ScopedSearchPath(std::vector<std::string> path)
    : prev_path_(tls_search_path), had_prev_(tls_has_search_path) {
  tls_search_path = std::move(path);
  tls_has_search_path = true;
}

ScopedSearchPath::~ScopedSearchPath() {
  if (had_prev_) {
    tls_search_path = std::move(prev_path_);
    tls_has_search_path = true;
  } else {
    tls_search_path.clear();
    tls_has_search_path = false;
  }
}

const std::vector<std::string>& ScopedSearchPath::Current() noexcept {
  return tls_has_search_path ? tls_search_path : DefaultPath();
}

// =============================================================================
// Monotonic `schema_id` / `view_id` Watermarks
// =============================================================================

uint32_t Catalog::ComputeMonotonicNextSchemaIdToPersist(
    uint32_t min_val) noexcept {
  uint32_t cur = persisted_next_schema_id_.load(std::memory_order_acquire);
  while (cur < min_val &&
         !persisted_next_schema_id_.compare_exchange_weak(
             cur, min_val, std::memory_order_acq_rel,
             std::memory_order_acquire)) {
  }
  return std::max(cur, min_val);
}

uint32_t Catalog::ComputeMonotonicNextViewIdToPersist(
    uint32_t min_val) noexcept {
  uint32_t cur = persisted_next_view_id_.load(std::memory_order_acquire);
  while (cur < min_val &&
         !persisted_next_view_id_.compare_exchange_weak(
             cur, min_val, std::memory_order_acq_rel,
             std::memory_order_acquire)) {
  }
  return std::max(cur, min_val);
}

uint32_t Catalog::ComputeMonotonicNextTypeIdToPersist(
    uint32_t min_val) noexcept {
  uint32_t cur = persisted_next_type_id_.load(std::memory_order_acquire);
  while (cur < min_val &&
         !persisted_next_type_id_.compare_exchange_weak(
             cur, min_val, std::memory_order_acq_rel,
             std::memory_order_acquire)) {
  }
  return std::max(cur, min_val);
}

// =============================================================================
// Private Locked Schema & View Overlay Resolution Helpers
// =============================================================================

std::optional<SchemaCatalogEntry> Catalog::ResolveSchemaByIdLocked(
    uint32_t schema_id, const TxnCatalogOverlay* overlay) const {
  if (overlay != nullptr) {
    const auto& st = overlay->state;
    if (st.deleted_schema_ids.contains(schema_id)) {
      return std::nullopt;
    }
    if (const auto it = st.upserted_schemas.find(schema_id);
        it != st.upserted_schemas.end()) {
      return it->second;
    }
  }

  const auto it = schemas_by_id_.find(schema_id);
  if (it == schemas_by_id_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::optional<SchemaCatalogEntry> Catalog::ResolveSchemaByNameLocked(
    std::string_view schema_name, const TxnCatalogOverlay* overlay) const {
  if (overlay != nullptr) {
    const auto& overrides = overlay->state.schema_name_overrides;
    if (const auto ov_it = overrides.find(schema_name);
        ov_it != overrides.end()) {
      if (!ov_it->second.has_value()) {
        return std::nullopt;
      }
      return ResolveSchemaByIdLocked(*ov_it->second, overlay);
    }
  }

  const auto it = schemas_by_name_.find(schema_name);
  if (it == schemas_by_name_.end()) {
    return std::nullopt;
  }
  return ResolveSchemaByIdLocked(it->second, overlay);
}

std::shared_ptr<const ViewCatalogEntry> Catalog::ResolveViewByIdLocked(
    uint32_t view_id, const TxnCatalogOverlay* overlay) const {
  if (overlay != nullptr) {
    const auto& st = overlay->state;
    if (st.deleted_view_ids.contains(view_id)) {
      return nullptr;
    }
    if (const auto it = st.upserted_views.find(view_id);
        it != st.upserted_views.end()) {
      return it->second;
    }
  }

  const auto it = views_by_id_.find(view_id);
  return (it != views_by_id_.end()) ? it->second : nullptr;
}

std::shared_ptr<const ViewCatalogEntry> Catalog::ResolveViewByNameLocked(
    std::string_view norm_schema, std::string_view view_name,
    const TxnCatalogOverlay* overlay) const {
  const SchemaObjectView key{norm_schema, view_name};
  if (overlay != nullptr) {
    const auto& overrides = overlay->state.view_name_overrides;
    if (const auto ov_it = overrides.find(key); ov_it != overrides.end()) {
      if (!ov_it->second.has_value()) {
        return nullptr;
      }
      return ResolveViewByIdLocked(*ov_it->second, overlay);
    }
  }

  const auto it = views_by_name_.find(key);
  if (it == views_by_name_.end()) {
    return nullptr;
  }
  return ResolveViewByIdLocked(it->second->view_id, overlay);
}

std::vector<std::string> Catalog::ResolveEffectiveSearchPathLocked(
    bool prepend_implicit_pg_catalog, const TxnCatalogOverlay* overlay) const {
  std::vector<std::string> out;
  std::unordered_set<std::string> seen;
  bool has_pg_catalog = false;

  for (const std::string& raw : ScopedSearchPath::Current()) {
    std::string resolved =
        (raw == "$user") ? std::string(kCurrentUserSchema) : raw;
    if (resolved.empty()) {
      continue;
    }

    if (resolved == kPgCatalogSchema) {
      if (seen.insert(resolved).second) {
        out.push_back(std::move(resolved));
        has_pg_catalog = true;
      }
      continue;
    }

    // PostgreSQL silently skips search_path entries that do not exist yet.
    if (!ResolveSchemaByNameLocked(resolved, overlay).has_value()) {
      continue;
    }
    if (seen.insert(resolved).second) {
      out.push_back(std::move(resolved));
    }
  }

  if (prepend_implicit_pg_catalog && !has_pg_catalog) {
    out.insert(out.begin(), std::string(kPgCatalogSchema));
  }
  return out;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListAllViewsLocked(const TxnCatalogOverlay* overlay) const {
  std::vector<std::shared_ptr<const ViewCatalogEntry>> views;
  if (overlay == nullptr) {
    views.reserve(views_by_id_.size());
    for (const auto& [vid, entry] : views_by_id_) {
      (void)vid;
      views.push_back(entry);
    }
  } else {
    const auto& st = overlay->state;
    views.reserve(views_by_id_.size() + st.upserted_views.size());
    for (const auto& [vid, entry] : views_by_id_) {
      if (st.deleted_view_ids.contains(vid)) {
        continue;
      }
      if (const auto up_it = st.upserted_views.find(vid);
          up_it != st.upserted_views.end()) {
        views.push_back(up_it->second);
      } else {
        views.push_back(entry);
      }
    }
    for (const auto& [vid, entry] : st.upserted_views) {
      if (st.deleted_view_ids.contains(vid) || views_by_id_.contains(vid)) {
        continue;
      }
      views.push_back(entry);
    }
  }

  std::sort(views.begin(), views.end(),
            [](const std::shared_ptr<const ViewCatalogEntry>& a,
               const std::shared_ptr<const ViewCatalogEntry>& b) {
              return a->view_id < b->view_id;
            });
  return views;
}

// =============================================================================
// Public `search_path`, Schema & View Lookups
// =============================================================================

std::vector<std::string> Catalog::ResolveEffectiveSearchPath(
    bool prepend_implicit_pg_catalog) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  return ResolveEffectiveSearchPathLocked(prepend_implicit_pg_catalog,
                                          viewer_ov);
}

Result<std::string> Catalog::ResolveCreationSchema(
    std::string_view explicit_schema) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  if (!explicit_schema.empty()) {
    if (explicit_schema == kPgCatalogSchema ||
        IsReservedSchemaName(explicit_schema)) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot create object in system schema \"" +
              std::string(explicit_schema) + "\"");
    }
    if (!ResolveSchemaByNameLocked(explicit_schema, viewer_ov).has_value()) {
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(explicit_schema) + "\" does not exist");
    }
    return std::string(explicit_schema);
  }

  // Pick the first existing user schema on the active `search_path` (skipping
  // `pg_catalog`, which PostgreSQL never selects as a default creation schema).
  for (const std::string& sch :
       ResolveEffectiveSearchPathLocked(/*prepend_implicit_pg_catalog=*/false,
                                        viewer_ov)) {
    if (sch == kPgCatalogSchema) {
      continue;
    }
    return sch;
  }

  return Status::Error(SqlState::INVALID_SCHEMA_NAME,
                       "no schema has been selected to create in");
}

Result<ResolvedRelation> Catalog::ResolveRelation(
    std::string_view explicit_schema, std::string_view name) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  auto lookup_in_schema = [&](std::string_view sch) -> ResolvedRelation {
    if (sch == kPgCatalogSchema) {
      if (LookupVirtualCatalogTable(name) != nullptr) {
        return ResolvedRelation{
            .kind = ResolvedRelationKind::VIRTUAL_PG_CATALOG,
            .schema_name = std::string(kPgCatalogSchema),
        };
      }
      return ResolvedRelation{};
    }

    if (auto tbl = ResolveTableByNameLocked(sch, name, viewer_ov);
        tbl != nullptr) {
      return ResolvedRelation{
          .kind = ResolvedRelationKind::TABLE,
          .schema_name = std::string(sch),
          .table = std::move(tbl),
      };
    }
    if (auto view = ResolveViewByNameLocked(sch, name, viewer_ov);
        view != nullptr) {
      return ResolvedRelation{
          .kind = ResolvedRelationKind::VIEW,
          .schema_name = std::string(sch),
          .view = std::move(view),
      };
    }
    if (auto seq = ResolveSequenceByNameLocked(sch, name, viewer_ov);
        seq.has_value()) {
      return ResolvedRelation{
          .kind = ResolvedRelationKind::SEQUENCE,
          .schema_name = std::string(sch),
          .sequence = std::move(seq),
      };
    }
    return ResolvedRelation{};
  };

  if (!explicit_schema.empty()) {
    if (explicit_schema == kPgCatalogSchema) {
      return lookup_in_schema(kPgCatalogSchema);
    }
    if (!ResolveSchemaByNameLocked(explicit_schema, viewer_ov).has_value()) {
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(explicit_schema) + "\" does not exist");
    }
    return lookup_in_schema(explicit_schema);
  }

  // Unqualified lookup: walk active `search_path` schemas in priority order.
  // If `"pg_catalog"` was listed explicitly, it is checked at its exact
  // position; otherwise virtual `pg_catalog` acts as a fallback AFTER user
  // schemas so user tables can shadow implicit `pg_catalog` relations cleanly.
  const std::vector<std::string> path = ResolveEffectiveSearchPathLocked(
      /*prepend_implicit_pg_catalog=*/false, viewer_ov);
  bool checked_pg_catalog = false;
  for (const std::string& sch : path) {
    if (sch == kPgCatalogSchema) {
      checked_pg_catalog = true;
    }
    ResolvedRelation rel = lookup_in_schema(sch);
    if (rel.kind != ResolvedRelationKind::NONE) {
      return rel;
    }
  }

  if (!checked_pg_catalog) {
    ResolvedRelation virt = lookup_in_schema(kPgCatalogSchema);
    if (virt.kind != ResolvedRelationKind::NONE) {
      return virt;
    }
  }

  return ResolvedRelation{};
}

Result<std::shared_ptr<const TableCatalogEntry>> Catalog::ResolveTable(
    std::string_view explicit_schema, std::string_view name) const {
  auto rel_res = ResolveRelation(explicit_schema, name);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::TABLE) {
    return rel.table;
  }
  if (rel.kind == ResolvedRelationKind::VIEW ||
      rel.kind == ResolvedRelationKind::SEQUENCE) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "\"" + std::string(name) + "\" is not a table");
  }
  return Status::Error(
      SqlState::UNDEFINED_TABLE,
      "relation \"" +
          (explicit_schema.empty()
               ? std::string(name)
               : (std::string(explicit_schema) + "." + std::string(name))) +
          "\" does not exist");
}

Result<std::shared_ptr<const ViewCatalogEntry>> Catalog::ResolveView(
    std::string_view explicit_schema, std::string_view name) const {
  auto rel_res = ResolveRelation(explicit_schema, name);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::VIEW) {
    return rel.view;
  }
  if (rel.kind == ResolvedRelationKind::TABLE ||
      rel.kind == ResolvedRelationKind::SEQUENCE) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "\"" + std::string(name) + "\" is not a view");
  }
  return Status::Error(
      SqlState::UNDEFINED_TABLE,
      "view \"" +
          (explicit_schema.empty()
               ? std::string(name)
               : (std::string(explicit_schema) + "." + std::string(name))) +
          "\" does not exist");
}

Result<SequenceCatalogEntry> Catalog::ResolveSequence(
    std::string_view explicit_schema, std::string_view name) const {
  auto rel_res = ResolveRelation(explicit_schema, name);
  if (!rel_res.ok()) {
    return rel_res.status();
  }
  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::SEQUENCE && rel.sequence.has_value()) {
    return *rel.sequence;
  }
  if (rel.kind == ResolvedRelationKind::TABLE ||
      rel.kind == ResolvedRelationKind::VIEW) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "\"" + std::string(name) + "\" is not a sequence");
  }
  return Status::Error(
      SqlState::UNDEFINED_TABLE,
      "relation \"" +
          (explicit_schema.empty()
               ? std::string(name)
               : (std::string(explicit_schema) + "." + std::string(name))) +
          "\" does not exist");
}

Result<IndexCatalogEntry> Catalog::ResolveIndex(
    std::string_view explicit_schema, std::string_view index_name) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  if (!explicit_schema.empty()) {
    if (explicit_schema != kPgCatalogSchema &&
        !ResolveSchemaByNameLocked(explicit_schema, viewer_ov).has_value()) {
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(explicit_schema) + "\" does not exist");
    }
    auto resolved = ResolveIndexLocked(explicit_schema, index_name, viewer_ov);
    if (!resolved.ok()) {
      return resolved.status();
    }
    if (!resolved.value().has_value()) {
      return Status::Error(
          SqlState::UNDEFINED_OBJECT,
          "index \"" + std::string(explicit_schema) + "." +
              std::string(index_name) + "\" does not exist");
    }
    return *resolved.value();
  }

  for (const std::string& sch :
       ResolveEffectiveSearchPathLocked(/*prepend_implicit_pg_catalog=*/false,
                                        viewer_ov)) {
    if (sch == kPgCatalogSchema) {
      continue;
    }
    auto resolved = ResolveIndexLocked(sch, index_name, viewer_ov);
    if (!resolved.ok()) {
      return resolved.status();
    }
    if (resolved.value().has_value()) {
      return *resolved.value();
    }
  }

  return Status::Error(SqlState::UNDEFINED_OBJECT,
                       "index \"" + std::string(index_name) +
                           "\" does not exist");
}

Result<SchemaCatalogEntry> Catalog::GetSchema(
    std::string_view schema_name) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  auto entry = ResolveSchemaByNameLocked(schema_name, viewer_ov);
  if (!entry.has_value()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(schema_name) + "\" does not exist");
  }
  return *entry;
}

bool Catalog::SchemaExists(std::string_view schema_name) const {
  if (schema_name == kPgCatalogSchema) {
    return true;
  }
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  return ResolveSchemaByNameLocked(schema_name, viewer_ov).has_value();
}

std::optional<int64_t> Catalog::GetSchemaOid(
    std::string_view schema_name) const {
  if (schema_name == kPgCatalogSchema) {
    return kPgCatalogNsOid;
  }
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  auto entry = ResolveSchemaByNameLocked(schema_name, viewer_ov);
  if (!entry.has_value()) {
    return std::nullopt;
  }
  return PgSchemaOid(entry->schema_id);
}

std::vector<SchemaCatalogEntry> Catalog::ListSchemas() const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  std::vector<SchemaCatalogEntry> schemas;
  if (viewer_ov == nullptr) {
    schemas.reserve(schemas_by_id_.size());
    for (const auto& [sid, entry] : schemas_by_id_) {
      (void)sid;
      schemas.push_back(entry);
    }
  } else {
    const auto& st = viewer_ov->state;
    schemas.reserve(schemas_by_id_.size() + st.upserted_schemas.size());
    for (const auto& [sid, entry] : schemas_by_id_) {
      if (st.deleted_schema_ids.contains(sid)) {
        continue;
      }
      if (const auto up_it = st.upserted_schemas.find(sid);
          up_it != st.upserted_schemas.end()) {
        schemas.push_back(up_it->second);
      } else {
        schemas.push_back(entry);
      }
    }
    for (const auto& [sid, entry] : st.upserted_schemas) {
      if (st.deleted_schema_ids.contains(sid) || schemas_by_id_.contains(sid)) {
        continue;
      }
      schemas.push_back(entry);
    }
  }

  std::sort(schemas.begin(), schemas.end(),
            [](const SchemaCatalogEntry& a, const SchemaCatalogEntry& b) {
              return a.schema_id < b.schema_id;
            });
  return schemas;
}

Result<std::shared_ptr<const ViewCatalogEntry>> Catalog::GetView(
    std::string_view schema, std::string_view name) const {
  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  const std::shared_ptr<const ViewCatalogEntry> entry =
      ResolveViewByNameLocked(norm_schema, name, viewer_ov);
  if (!entry) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "view \"" + std::string(norm_schema) + "." + std::string(name) +
            "\" does not exist");
  }
  return entry;
}

Result<std::shared_ptr<const ViewCatalogEntry>> Catalog::GetViewById(
    uint32_t view_id) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  const std::shared_ptr<const ViewCatalogEntry> entry =
      ResolveViewByIdLocked(view_id, viewer_ov);
  if (!entry) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "view with id " + std::to_string(view_id) + " does not exist");
  }
  return entry;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>> Catalog::ListViews() const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  return ListAllViewsLocked(viewer_ov);
}

std::vector<std::shared_ptr<const ViewCatalogEntry>> Catalog::ListViewsInSchema(
    std::string_view schema) const {
  std::vector<std::shared_ptr<const ViewCatalogEntry>> result;
  for (const auto& view : ListViews()) {
    if (view != nullptr && view->schema_name == schema) {
      result.push_back(view);
    }
  }
  return result;
}

std::vector<std::shared_ptr<const TableCatalogEntry>>
Catalog::ListTablesInSchema(std::string_view schema) const {
  std::vector<std::shared_ptr<const TableCatalogEntry>> result;
  for (const auto& tbl : ListTables()) {
    if (tbl != nullptr && tbl->schema_name == schema) {
      result.push_back(tbl);
    }
  }
  return result;
}

std::vector<SequenceCatalogEntry> Catalog::ListSequencesInSchema(
    std::string_view schema) const {
  std::vector<SequenceCatalogEntry> result;
  for (const auto& seq : ListSequences()) {
    if (seq.schema_name == schema) {
      result.push_back(seq);
    }
  }
  return result;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListDependentViewsOfTable(uint32_t table_id) const {
  std::vector<std::shared_ptr<const ViewCatalogEntry>> result;
  for (const auto& view : ListViews()) {
    if (view == nullptr) {
      continue;
    }
    if (std::find(view->dep_table_ids.begin(), view->dep_table_ids.end(),
                  table_id) != view->dep_table_ids.end()) {
      result.push_back(view);
    }
  }
  return result;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListDependentViewsOfTableColumn(uint32_t table_id,
                                         uint32_t col_id) const {
  const std::pair<uint32_t, uint32_t> target{table_id, col_id};
  std::vector<std::shared_ptr<const ViewCatalogEntry>> result;
  for (const auto& view : ListViews()) {
    if (view == nullptr) {
      continue;
    }
    if (std::find(view->dep_table_cols.begin(), view->dep_table_cols.end(),
                  target) != view->dep_table_cols.end()) {
      result.push_back(view);
    }
  }
  return result;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListDependentViewsOfView(uint32_t view_id) const {
  std::vector<std::shared_ptr<const ViewCatalogEntry>> result;
  for (const auto& view : ListViews()) {
    if (view == nullptr) {
      continue;
    }
    if (std::find(view->dep_view_ids.begin(), view->dep_view_ids.end(),
                  view_id) != view->dep_view_ids.end()) {
      result.push_back(view);
    }
  }
  return result;
}

std::vector<std::shared_ptr<const ViewCatalogEntry>>
Catalog::ListViewsDependingOnSchema(std::string_view schema) const {
  std::unordered_set<uint32_t> schema_table_ids;
  for (const auto& tbl : ListTablesInSchema(schema)) {
    schema_table_ids.insert(tbl->table_id);
  }
  std::unordered_set<uint32_t> schema_view_ids;
  for (const auto& view : ListViewsInSchema(schema)) {
    schema_view_ids.insert(view->view_id);
  }

  std::vector<std::shared_ptr<const ViewCatalogEntry>> result;
  for (const auto& view : ListViews()) {
    if (view == nullptr) {
      continue;
    }
    bool depends = false;
    for (uint32_t dep_tid : view->dep_table_ids) {
      if (schema_table_ids.contains(dep_tid)) {
        depends = true;
        break;
      }
    }
    if (!depends) {
      for (uint32_t dep_vid : view->dep_view_ids) {
        if (schema_view_ids.contains(dep_vid)) {
          depends = true;
          break;
        }
      }
    }
    if (depends) {
      result.push_back(view);
    }
  }
  return result;
}

// =============================================================================
// Transactional Schema DDL Staging (`TxnCatalogOverlay`)
// =============================================================================

Result<SchemaCatalogEntry> Catalog::CreateSchemaInTxn(
    std::string_view schema_name, bool if_not_exists, uint64_t txn_id,
    size_t savepoint_depth) {
  if (schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "schema name cannot be empty");
  }
  if (IsReservedSchemaName(schema_name)) {
    return Status::Error(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"" + std::string(schema_name) +
            "\": The prefix \"pg_\" is reserved for system schemas.");
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  if (const auto existing =
          ResolveSchemaByNameLocked(schema_name, existing_ov);
      existing.has_value()) {
    if (if_not_exists) {
      return *existing;
    }
    return Status::Error(
        SqlState::DUPLICATE_SCHEMA,
        "schema \"" + std::string(schema_name) + "\" already exists");
  }

  if (next_schema_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateSchemaInTxn exhausted uint32_t schema IDs");
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  const uint32_t assigned_id = next_schema_id_;
  SchemaCatalogEntry entry{assigned_id, std::string(schema_name)};
  if (auto check_json = catalog_detail::SerializeSchemaProto(entry);
      !check_json.ok()) {
    return check_json.status();
  }

  next_schema_id_ = assigned_id + 1;
  ov->min_next_schema_id = std::max(ov->min_next_schema_id, next_schema_id_);

  auto& st = ov->state;
  st.upserted_schemas[assigned_id] = entry;
  st.schema_name_overrides[entry.schema_name] = assigned_id;
  st.created_schema_ids.insert(assigned_id);
  return entry;
}

Status Catalog::DropSchemaInTxn(std::string_view schema_name, bool if_exists,
                                uint64_t txn_id, size_t savepoint_depth) {
  if (schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "schema name cannot be empty");
  }
  if (schema_name == kPgCatalogSchema || IsReservedSchemaName(schema_name)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop system schema \"" + std::string(schema_name) + "\"");
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  const auto existing = ResolveSchemaByNameLocked(schema_name, existing_ov);
  if (!existing.has_value()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(schema_name) + "\" does not exist");
  }

  // Defense-in-depth `RESTRICT` check: reject dropping a schema that still
  // contains any visible table, view, sequence, type, or extended statistics
  // object (including cross-schema statistics attached to tables in other
  // schemas). Callers executing `CASCADE` drop contained objects first.
  for (const auto& [tid, tbl] : tables_by_id_) {
    (void)tbl;
    const auto resolved = ResolveTableByIdLocked(tid, existing_ov);
    if (resolved != nullptr) {
      if (resolved->schema_name == schema_name) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop schema \"{}\" because table \"{}\" depends on it",
            schema_name, resolved->table_name);
      }
      for (const ExtendedStatDef& ext : resolved->extended_stats) {
        if (ext.schema_name == schema_name) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop schema \"{}\" because statistics object \"{}\" "
              "depends on it",
              schema_name, ext.stat_name);
        }
      }
    }
  }
  if (existing_ov != nullptr) {
    for (const auto& [tid, tbl] : existing_ov->state.upserted_tables) {
      if (existing_ov->state.deleted_table_ids.contains(tid) ||
          tables_by_id_.contains(tid)) {
        continue;
      }
      if (tbl != nullptr) {
        if (tbl->schema_name == schema_name) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop schema \"{}\" because table \"{}\" depends on it",
              schema_name, tbl->table_name);
        }
        for (const ExtendedStatDef& ext : tbl->extended_stats) {
          if (ext.schema_name == schema_name) {
            return Status::Errorf(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop schema \"{}\" because statistics object \"{}\" "
                "depends on it",
                schema_name, ext.stat_name);
          }
        }
      }
    }
  }

  for (const auto& view : ListAllViewsLocked(existing_ov)) {
    if (view != nullptr && view->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because view \"{}\" depends on it",
          schema_name, view->view_name);
    }
  }

  for (const auto& [sid, seq] : sequences_by_id_) {
    (void)seq;
    const auto resolved = ResolveSequenceByIdLocked(sid, existing_ov);
    if (resolved.has_value() && resolved->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because sequence \"{}\" depends on it",
          schema_name, resolved->seq_name);
    }
  }
  if (existing_ov != nullptr) {
    for (const auto& [sid, seq] : existing_ov->state.upserted_sequences) {
      if (existing_ov->state.deleted_seq_ids.contains(sid) ||
          sequences_by_id_.contains(sid)) {
        continue;
      }
      if (seq.schema_name == schema_name) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop schema \"{}\" because sequence \"{}\" depends on it",
            schema_name, seq.seq_name);
      }
    }
  }

  for (const auto& tptr : ListAllCompositeTypesLocked(existing_ov)) {
    if (tptr != nullptr && tptr->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because type \"{}\" depends on it",
          schema_name, tptr->type_name);
    }
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  auto& st = ov->state;
  st.deleted_schema_ids.insert(existing->schema_id);
  st.upserted_schemas.erase(existing->schema_id);
  st.schema_name_overrides[existing->schema_name] = std::nullopt;
  return Status::Ok();
}

Status Catalog::RenameSchemaInTxn(std::string_view old_name,
                                  std::string_view new_name, uint64_t txn_id,
                                  size_t savepoint_depth) {
  if (old_name.empty() || new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "schema name cannot be empty");
  }
  if (old_name == kPgCatalogSchema || IsReservedSchemaName(old_name)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot rename system schema \"" + std::string(old_name) + "\"");
  }
  if (IsReservedSchemaName(new_name)) {
    return Status::Error(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"" + std::string(new_name) +
            "\": The prefix \"pg_\" is reserved for system schemas.");
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  const auto src_schema = ResolveSchemaByNameLocked(old_name, existing_ov);
  if (!src_schema.has_value()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(old_name) + "\" does not exist");
  }
  if (ResolveSchemaByNameLocked(new_name, existing_ov).has_value()) {
    return Status::Error(
        SqlState::DUPLICATE_SCHEMA,
        "schema \"" + std::string(new_name) + "\" already exists");
  }

  // Collect all visible tables, views, and sequences currently residing in
  // `old_name`.
  std::vector<std::shared_ptr<const TableCatalogEntry>> tables_to_move;
  std::unordered_set<uint32_t> old_table_ids;
  for (const auto& [tid, tbl] : tables_by_id_) {
    (void)tbl;
    const auto resolved = ResolveTableByIdLocked(tid, existing_ov);
    if (resolved != nullptr && resolved->schema_name == old_name) {
      tables_to_move.push_back(resolved);
      old_table_ids.insert(tid);
    }
  }
  if (existing_ov != nullptr) {
    for (const auto& [tid, tbl] : existing_ov->state.upserted_tables) {
      if (existing_ov->state.deleted_table_ids.contains(tid) ||
          tables_by_id_.contains(tid)) {
        continue;
      }
      if (tbl != nullptr && tbl->schema_name == old_name) {
        tables_to_move.push_back(tbl);
        old_table_ids.insert(tid);
      }
    }
  }

  std::vector<std::shared_ptr<const ViewCatalogEntry>> all_views =
      ListAllViewsLocked(existing_ov);
  std::vector<std::shared_ptr<const ViewCatalogEntry>> views_to_move;
  std::unordered_set<uint32_t> old_view_ids;
  for (const auto& view : all_views) {
    if (view != nullptr && view->schema_name == old_name) {
      views_to_move.push_back(view);
      old_view_ids.insert(view->view_id);
    }
  }

  std::unordered_set<uint32_t> old_type_ids;
  for (const auto& ct : ListAllCompositeTypesLocked(existing_ov)) {
    if (ct != nullptr && ct->schema_name == old_name) {
      old_type_ids.insert(ct->type_id);
    }
  }

  // Reject renaming `old_name` while any surviving view depends on a table,
  // view, or composite type in `old_name` so persisted `query_sql` references
  // never become silently dangling.
  for (const auto& view : all_views) {
    if (view == nullptr) {
      continue;
    }
    for (uint32_t dep_tid : view->dep_table_ids) {
      if (old_table_ids.contains(dep_tid)) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
            "objects in it",
            old_name, view->schema_name, view->view_name);
      }
    }
    for (uint32_t dep_vid : view->dep_view_ids) {
      if (old_view_ids.contains(dep_vid)) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
            "objects in it",
            old_name, view->schema_name, view->view_name);
      }
    }
    for (uint32_t dep_typid : view->dep_type_ids) {
      if (old_type_ids.contains(dep_typid)) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
            "objects in it",
            old_name, view->schema_name, view->view_name);
      }
    }
    if (!old_type_ids.empty()) {
      for (const ViewColumnDef& vc : view->columns) {
        std::function<bool(const LogicalType&)> refs_old_type =
            [&](const LogicalType& t) -> bool {
          if (t.id == TypeId::ARRAY) {
            return refs_old_type(t.ArrayElemType());
          }
          if (t.id == TypeId::STRUCT) {
            const auto* si = t.GetStructInfo();
            if (si != nullptr) {
              if (si->type_oid != 0 && old_type_ids.contains(si->type_oid)) {
                return true;
              }
              for (const StructField& f : si->fields) {
                if (refs_old_type(f.type)) {
                  return true;
                }
              }
            }
          }
          return false;
        };
        if (refs_old_type(vc.type)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
              "objects in it",
              old_name, view->schema_name, view->view_name);
        }
      }
    }
  }

  std::vector<SequenceCatalogEntry> seqs_to_move;
  for (const auto& [sid, seq] : sequences_by_id_) {
    (void)seq;
    const auto resolved = ResolveSequenceByIdLocked(sid, existing_ov);
    if (resolved.has_value() && resolved->schema_name == old_name) {
      seqs_to_move.push_back(*resolved);
    }
  }
  if (existing_ov != nullptr) {
    for (const auto& [sid, seq] : existing_ov->state.upserted_sequences) {
      if (existing_ov->state.deleted_seq_ids.contains(sid) ||
          sequences_by_id_.contains(sid)) {
        continue;
      }
      if (seq.schema_name == old_name) {
        seqs_to_move.push_back(seq);
      }
    }
  }

  // Map `(owned_by_table_id, owned_by_col_id) -> seq_name` so `SERIAL` column
  // defaults (`nextval('<old_schema>.<seq>')`) are rewritten cleanly when their
  // owning table and sequence move to `new_name`.
  std::map<std::pair<uint32_t, uint32_t>, std::string> owned_seq_by_col;
  for (const SequenceCatalogEntry& seq : seqs_to_move) {
    if (seq.owned_by_table_id != 0) {
      owned_seq_by_col[{seq.owned_by_table_id, seq.owned_by_col_id}] =
          seq.seq_name;
    }
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();
  auto& st = ov->state;

  // 1. Stage renamed `SchemaCatalogEntry`.
  SchemaCatalogEntry renamed_schema = *src_schema;
  renamed_schema.schema_name = std::string(new_name);
  st.upserted_schemas[renamed_schema.schema_id] = renamed_schema;
  st.schema_name_overrides[std::string(old_name)] = std::nullopt;
  st.schema_name_overrides[renamed_schema.schema_name] =
      renamed_schema.schema_id;

  // 2. Stage moved sequences.
  for (SequenceCatalogEntry seq : seqs_to_move) {
    st.seq_name_overrides[SchemaObjectKey{seq.schema_name, seq.seq_name}] =
        std::nullopt;
    seq.schema_name = std::string(new_name);
    st.seq_name_overrides[SchemaObjectKey{seq.schema_name, seq.seq_name}] =
        seq.seq_id;
    st.upserted_sequences[seq.seq_id] = std::move(seq);
  }

  // 3. Stage moved tables, attached indexes, and rewritten `SERIAL` defaults.
  for (const auto& tbl_ptr : tables_to_move) {
    TableCatalogEntry moved = *tbl_ptr;
    const std::string prev_schema = moved.schema_name;
    moved.schema_name = std::string(new_name);

    for (ColumnDef& col : moved.columns) {
      if (col.identity != IdentityKind::NONE ||
          !col.default_expr_sql.has_value()) {
        continue;
      }
      const auto own_it = owned_seq_by_col.find({moved.table_id, col.col_id});
      if (own_it == owned_seq_by_col.end()) {
        continue;
      }
      // Rewrite `SERIAL` synthesized `nextval('<old_schema>.<seq>')` defaults
      // in both `QuoteSqlIdent` form (`CREATE TABLE`) and unconditionally
      // double-quoted form (`ALTER TABLE ADD COLUMN ... SERIAL`, with or
      // without `::regclass`) when the owning table and sequence move.
      auto always_quote_ident = [](std::string_view ident) {
        std::string out;
        out.reserve(ident.size() + 2);
        out.push_back('"');
        for (char ch : ident) {
          if (ch == '"') {
            out.push_back('"');
          }
          out.push_back(ch);
        }
        out.push_back('"');
        return out;
      };

      const std::string old_min_esc = catalog_detail::EscapeSqlSingleQuotes(
          catalog_detail::QuoteSqlIdent(prev_schema) + "." +
          catalog_detail::QuoteSqlIdent(own_it->second));
      const std::string old_full_esc = catalog_detail::EscapeSqlSingleQuotes(
          always_quote_ident(prev_schema) + "." +
          always_quote_ident(own_it->second));

      const std::string exp_min_plain = "nextval('" + old_min_esc + "')";
      const std::string exp_min_rc =
          "nextval('" + old_min_esc + "'::regclass)";
      const std::string exp_full_plain = "nextval('" + old_full_esc + "')";
      const std::string exp_full_rc =
          "nextval('" + old_full_esc + "'::regclass)";

      const bool matched_plain = (*col.default_expr_sql == exp_min_plain ||
                                  *col.default_expr_sql == exp_full_plain);
      const bool matched_rc = (*col.default_expr_sql == exp_min_rc ||
                               *col.default_expr_sql == exp_full_rc);
      if (matched_plain || matched_rc) {
        const std::string new_esc = catalog_detail::EscapeSqlSingleQuotes(
            catalog_detail::QuoteSqlIdent(new_name) + "." +
            catalog_detail::QuoteSqlIdent(own_it->second));
        col.default_expr_sql = matched_rc
                                   ? ("nextval('" + new_esc + "'::regclass)")
                                   : ("nextval('" + new_esc + "')");
      }
    }

    st.name_overrides[SchemaObjectKey{prev_schema, moved.table_name}] =
        std::nullopt;
    st.name_overrides[SchemaObjectKey{moved.schema_name, moved.table_name}] =
        moved.table_id;

    for (IndexCatalogEntry& idx : moved.indexes) {
      st.index_name_overrides[SchemaObjectKey{idx.schema_name, idx.index_name}] =
          std::nullopt;
      idx.schema_name = std::string(new_name);
      st.index_name_overrides[SchemaObjectKey{idx.schema_name, idx.index_name}] =
          IndexLocation{moved.table_id, idx.index_id};
    }

    for (ExtendedStatDef& ext : moved.extended_stats) {
      if (ext.schema_name == old_name) {
        st.ext_stat_name_overrides[SchemaObjectKey{ext.schema_name,
                                                   ext.stat_name}] =
            std::nullopt;
        ext.schema_name = std::string(new_name);
        st.ext_stat_name_overrides[SchemaObjectKey{ext.schema_name,
                                                   ext.stat_name}] =
            ExtStatLocation{moved.table_id, ext.stat_id};
      }
    }

    st.upserted_tables[moved.table_id] =
        std::make_shared<const TableCatalogEntry>(std::move(moved));
  }

  // 3b. Rewrite cross-schema extended statistics belonging to `old_name` that
  //     live on tables outside `old_name`. Snapshot candidates first so we
  //     never mutate `st.upserted_tables` while iterating over it.
  std::unordered_set<uint32_t> already_moved_tids;
  for (const auto& tbl_ptr : tables_to_move) {
    already_moved_tids.insert(tbl_ptr->table_id);
  }
  std::vector<std::shared_ptr<const TableCatalogEntry>> external_ext_tables;
  auto collect_external_ext_table =
      [&](const std::shared_ptr<const TableCatalogEntry>& tbl_ptr) {
        if (tbl_ptr == nullptr ||
            already_moved_tids.contains(tbl_ptr->table_id)) {
          return;
        }
        for (const ExtendedStatDef& ext : tbl_ptr->extended_stats) {
          if (ext.schema_name == old_name) {
            already_moved_tids.insert(tbl_ptr->table_id);
            external_ext_tables.push_back(tbl_ptr);
            return;
          }
        }
      };

  for (const auto& [tid, tbl] : tables_by_id_) {
    (void)tbl;
    collect_external_ext_table(ResolveTableByIdLocked(tid, ov));
  }
  for (const auto& [tid, tbl] : st.upserted_tables) {
    if (!st.deleted_table_ids.contains(tid)) {
      collect_external_ext_table(tbl);
    }
  }
  for (const auto& tbl_ptr : external_ext_tables) {
    TableCatalogEntry updated = *tbl_ptr;
    for (ExtendedStatDef& ext : updated.extended_stats) {
      if (ext.schema_name == old_name) {
        st.ext_stat_name_overrides[SchemaObjectKey{ext.schema_name,
                                                   ext.stat_name}] =
            std::nullopt;
        ext.schema_name = std::string(new_name);
        st.ext_stat_name_overrides[SchemaObjectKey{ext.schema_name,
                                                   ext.stat_name}] =
            ExtStatLocation{updated.table_id, ext.stat_id};
      }
    }
    st.upserted_tables[updated.table_id] =
        std::make_shared<const TableCatalogEntry>(std::move(updated));
  }

  // 4. Stage moved views.
  for (const auto& view_ptr : views_to_move) {
    ViewCatalogEntry moved = *view_ptr;
    st.view_name_overrides[SchemaObjectKey{moved.schema_name, moved.view_name}] =
        std::nullopt;
    moved.schema_name = std::string(new_name);
    st.view_name_overrides[SchemaObjectKey{moved.schema_name, moved.view_name}] =
        moved.view_id;
    st.upserted_views[moved.view_id] =
        std::make_shared<const ViewCatalogEntry>(std::move(moved));
  }

  // 5. Stage moved composite types.
  for (const auto& type_ptr : ListAllCompositeTypesLocked(existing_ov)) {
    if (type_ptr == nullptr || type_ptr->schema_name != old_name) {
      continue;
    }
    CompositeTypeEntry moved = *type_ptr;
    st.type_name_overrides[SchemaObjectKey{moved.schema_name,
                                           moved.type_name}] = std::nullopt;
    moved.schema_name = std::string(new_name);
    st.type_name_overrides[SchemaObjectKey{moved.schema_name,
                                           moved.type_name}] = moved.type_id;
    st.upserted_types[moved.type_id] =
        std::make_shared<const CompositeTypeEntry>(std::move(moved));
  }

  return Status::Ok();
}

// =============================================================================
// Transactional View DDL Staging (`TxnCatalogOverlay`)
// =============================================================================

Result<std::shared_ptr<const ViewCatalogEntry>> Catalog::CreateViewInTxn(
    const CreateViewRequest& req, uint64_t txn_id, size_t savepoint_depth) {
  if (Status st = ValidateCreateViewRequest(req); !st.ok()) {
    return st;
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema || IsReservedSchemaName(norm_schema)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create view in system schema \"" + std::string(norm_schema) +
            "\"");
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  if (!ResolveSchemaByNameLocked(norm_schema, existing_ov).has_value()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(norm_schema) + "\" does not exist");
  }

  const std::shared_ptr<const ViewCatalogEntry> existing_view =
      ResolveViewByNameLocked(norm_schema, req.view_name, existing_ov);

  uint32_t target_view_id = 0;
  bool is_replacing = false;

  if (existing_view != nullptr) {
    if (!req.or_replace) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + req.view_name + "\" already exists");
    }

    // PostgreSQL `CREATE OR REPLACE VIEW` compatibility checks:
    //   - Cannot drop existing columns.
    //   - Existing column positions must preserve exact name and data type.
    //   - Appending new trailing columns is permitted.
    if (req.columns.size() < existing_view->columns.size()) {
      return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                           "cannot drop columns from view");
    }
    for (size_t i = 0; i < existing_view->columns.size(); ++i) {
      const ViewColumnDef& old_col = existing_view->columns[i];
      const ViewColumnDef& new_col = req.columns[i];
      if (old_col.name != new_col.name) {
        return Status::Errorf(
            SqlState::INVALID_TABLE_DEFINITION,
            "cannot change name of view column \"{}\" to \"{}\"", old_col.name,
            new_col.name);
      }
      if (old_col.type != new_col.type) {
        return Status::Errorf(
            SqlState::INVALID_TABLE_DEFINITION,
            "cannot change data type of view column \"{}\" from {} to {}",
            old_col.name, old_col.type.Name(), new_col.type.Name());
      }
    }

    // Reject self-referential or cyclic view replacement via DFS over
    // `dep_view_ids`.
    std::unordered_set<uint32_t> visited;
    std::vector<uint32_t> stack(req.dep_view_ids.begin(),
                                req.dep_view_ids.end());
    while (!stack.empty()) {
      const uint32_t cur_vid = stack.back();
      stack.pop_back();
      if (cur_vid == existing_view->view_id) {
        return Status::Error(
            SqlState::INVALID_TABLE_DEFINITION,
            "infinite recursion detected in rules for relation \"" +
                req.view_name + "\"");
      }
      if (!visited.insert(cur_vid).second) {
        continue;
      }
      if (const auto dep_v = ResolveViewByIdLocked(cur_vid, existing_ov);
          dep_v != nullptr) {
        for (uint32_t next_vid : dep_v->dep_view_ids) {
          stack.push_back(next_vid);
        }
      }
    }

    target_view_id = existing_view->view_id;
    is_replacing = true;
  } else if (RelationNameExistsLocked(norm_schema, req.view_name,
                                      existing_ov)) {
    if (req.or_replace) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + req.view_name + "\" is not a view");
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + req.view_name + "\" already exists");
  }

  if (!is_replacing && next_view_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateViewInTxn exhausted uint32_t view IDs");
  }

  ViewCatalogEntry entry;
  entry.view_id = is_replacing ? target_view_id : next_view_id_;
  entry.schema_name = std::string(norm_schema);
  entry.view_name = req.view_name;
  entry.query_sql = req.query_sql;
  entry.columns = req.columns;
  entry.created_search_path = req.created_search_path;
  entry.dep_table_ids = req.dep_table_ids;
  entry.dep_view_ids = req.dep_view_ids;
  entry.dep_table_cols = req.dep_table_cols;
  entry.dep_type_ids = req.dep_type_ids;
  DeduplicateAndSort(entry.dep_table_ids);
  DeduplicateAndSort(entry.dep_view_ids);
  DeduplicateAndSort(entry.dep_table_cols);
  DeduplicateAndSort(entry.dep_type_ids);

  if (auto check_json = catalog_detail::SerializeViewProto(entry);
      !check_json.ok()) {
    return check_json.status();
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  if (!is_replacing) {
    next_view_id_ = entry.view_id + 1;
    ov->min_next_view_id = std::max(ov->min_next_view_id, next_view_id_);
  }

  auto entry_ptr =
      std::make_shared<const ViewCatalogEntry>(std::move(entry));
  auto& st = ov->state;
  st.upserted_views[entry_ptr->view_id] = entry_ptr;
  st.view_name_overrides[SchemaObjectKey{entry_ptr->schema_name,
                                         entry_ptr->view_name}] =
      entry_ptr->view_id;
  if (!is_replacing) {
    st.created_view_ids.insert(entry_ptr->view_id);
  }
  return entry_ptr;
}

Status Catalog::DropViewInTxn(std::string_view schema, std::string_view name,
                              bool if_exists, uint64_t txn_id,
                              size_t savepoint_depth) {
  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  const std::shared_ptr<const ViewCatalogEntry> target =
      ResolveViewByNameLocked(norm_schema, name, existing_ov);
  if (!target) {
    // PostgreSQL reports `42809` even with `DROP VIEW IF EXISTS` if the named
    // relation exists as a table or sequence rather than a view.
    if (ResolveTableByNameLocked(norm_schema, name, existing_ov) != nullptr ||
        ResolveSequenceByNameLocked(norm_schema, name, existing_ov)
            .has_value()) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(name) + "\" is not a view");
    }
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "view \"" + std::string(name) + "\" does not exist");
  }

  // Defense-in-depth `RESTRICT` check: reject dropping a view while any other
  // surviving view still depends on it.
  for (const auto& other : ListAllViewsLocked(existing_ov)) {
    if (other == nullptr || other->view_id == target->view_id) {
      continue;
    }
    if (std::find(other->dep_view_ids.begin(), other->dep_view_ids.end(),
                  target->view_id) != other->dep_view_ids.end()) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop view \"{}\" because view \"{}\" depends on it",
          target->view_name, other->view_name);
    }
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  auto& st = ov->state;
  st.deleted_view_ids.insert(target->view_id);
  st.upserted_views.erase(target->view_id);
  st.view_name_overrides[SchemaObjectKey{target->schema_name,
                                         target->view_name}] = std::nullopt;
  return Status::Ok();
}

Status Catalog::RenameViewInTxn(std::string_view schema,
                                std::string_view old_name,
                                std::string_view new_name, uint64_t txn_id,
                                size_t savepoint_depth) {
  if (old_name.empty() || new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  const std::shared_ptr<const ViewCatalogEntry> target =
      ResolveViewByNameLocked(norm_schema, old_name, existing_ov);
  if (!target) {
    if (ResolveTableByNameLocked(norm_schema, old_name, existing_ov) !=
            nullptr ||
        ResolveSequenceByNameLocked(norm_schema, old_name, existing_ov)
            .has_value()) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(old_name) + "\" is not a view");
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "view \"" + std::string(old_name) + "\" does not exist");
  }

  // Reject renaming while another view depends on `target` so persisted
  // `query_sql` references never break silently.
  for (const auto& other : ListAllViewsLocked(existing_ov)) {
    if (other == nullptr || other->view_id == target->view_id) {
      continue;
    }
    if (std::find(other->dep_view_ids.begin(), other->dep_view_ids.end(),
                  target->view_id) != other->dep_view_ids.end()) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot rename view \"{}\" because view \"{}\" depends on it",
          target->view_name, other->view_name);
    }
  }

  if (RelationNameExistsLocked(norm_schema, new_name, existing_ov)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + std::string(new_name) + "\" already exists");
  }

  ViewCatalogEntry renamed = *target;
  renamed.view_name = std::string(new_name);
  if (auto check_json = catalog_detail::SerializeViewProto(renamed);
      !check_json.ok()) {
    return check_json.status();
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  auto& st = ov->state;
  st.view_name_overrides[SchemaObjectKey{target->schema_name,
                                         target->view_name}] = std::nullopt;
  st.view_name_overrides[SchemaObjectKey{renamed.schema_name,
                                         renamed.view_name}] = renamed.view_id;
  st.upserted_views[renamed.view_id] =
      std::make_shared<const ViewCatalogEntry>(std::move(renamed));
  return Status::Ok();
}

// =============================================================================
// Composite Type Lookup & Transactional DDL (`CREATE TYPE` / `DROP TYPE`)
// =============================================================================

namespace {

bool LogicalTypeReferencesOid(const LogicalType& t, uint32_t target_oid) noexcept {
  if (t.id == TypeId::ARRAY && t.extra_info != nullptr) {
    return LogicalTypeReferencesOid(t.ArrayElemType(), target_oid);
  }
  if (t.id == TypeId::STRUCT) {
    const StructTypeInfo* si = t.GetStructInfo();
    if (si == nullptr) {
      return false;
    }
    if (si->type_oid == target_oid) {
      return true;
    }
    for (const StructField& f : si->fields) {
      if (LogicalTypeReferencesOid(f.type, target_oid)) {
        return true;
      }
    }
  }
  return false;
}

// Schema- and string-literal-aware scan over persisted `DEFAULT`/`CHECK` SQL
// detecting explicit type-cast references (`::[schema.]type_name` or
// `CAST(... AS [schema.]type_name)`) to `(doomed_schema, doomed_name)`.
// Ignores string literals, bare column names (`CHECK (status > 0)`), and casts
// explicitly qualified to a different schema.
bool SqlExprCastsToCompositeType(std::string_view sql,
                                 std::string_view tbl_schema,
                                 std::string_view doomed_schema,
                                 std::string_view doomed_name) noexcept {
  if (sql.empty() || doomed_name.empty()) {
    return false;
  }

  auto is_space = [](unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
           c == '\v';
  };
  auto is_ident = [](unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
  };
  auto to_lower = [](unsigned char c) noexcept -> char {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                  : static_cast<char>(c);
  };
  auto eq_ci = [&](std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); ++k) {
      if (to_lower(static_cast<unsigned char>(a[k])) !=
          to_lower(static_cast<unsigned char>(b[k]))) {
        return false;
      }
    }
    return true;
  };

  auto skip_ws = [&](size_t& pos) noexcept {
    while (pos < sql.size() && is_space(static_cast<unsigned char>(sql[pos]))) {
      ++pos;
    }
  };

  auto read_ident = [&](size_t& pos, std::string* out) -> bool {
    skip_ws(pos);
    if (pos >= sql.size()) return false;
    out->clear();
    if (sql[pos] == '"') {
      ++pos;
      while (pos < sql.size()) {
        if (sql[pos] == '"') {
          if (pos + 1 < sql.size() && sql[pos + 1] == '"') {
            out->push_back('"');
            pos += 2;
            continue;
          }
          ++pos;
          return !out->empty();
        }
        out->push_back(sql[pos++]);
      }
      return false;
    }
    const size_t start = pos;
    while (pos < sql.size() && is_ident(static_cast<unsigned char>(sql[pos]))) {
      out->push_back(to_lower(static_cast<unsigned char>(sql[pos++])));
    }
    return pos > start;
  };

  auto check_type_target_at = [&](size_t pos) -> bool {
    std::string first;
    if (!read_ident(pos, &first)) {
      return false;
    }
    skip_ws(pos);
    if (pos < sql.size() && sql[pos] == '.') {
      ++pos;
      std::string second;
      if (!read_ident(pos, &second)) {
        return false;
      }
      return eq_ci(first, doomed_schema) && eq_ci(second, doomed_name);
    }
    if (!eq_ci(first, doomed_name)) {
      return false;
    }
    // Unqualified cast target: matches if doomed type lives in the table's
    // schema or `public` (standard search_path).
    return eq_ci(doomed_schema, tbl_schema) ||
           eq_ci(doomed_schema, Catalog::kDefaultSchema);
  };

  size_t i = 0;
  int cast_paren_depth = 0;
  std::vector<int> cast_depths;
  int paren_depth = 0;

  while (i < sql.size()) {
    const char ch = sql[i];
    if (ch == '\'') {
      // Skip single-quoted SQL string literal.
      ++i;
      while (i < sql.size()) {
        if (sql[i] == '\'') {
          if (i + 1 < sql.size() && sql[i + 1] == '\'') {
            i += 2;
            continue;
          }
          ++i;
          break;
        }
        ++i;
      }
      continue;
    }
    if (ch == '"') {
      // Skip double-quoted identifier outside cast target.
      ++i;
      while (i < sql.size()) {
        if (sql[i] == '"') {
          if (i + 1 < sql.size() && sql[i + 1] == '"') {
            i += 2;
            continue;
          }
          ++i;
          break;
        }
        ++i;
      }
      continue;
    }
    if (ch == ':' && i + 1 < sql.size() && sql[i + 1] == ':') {
      i += 2;
      if (check_type_target_at(i)) {
        return true;
      }
      continue;
    }
    if (ch == '(') {
      ++paren_depth;
      ++i;
      continue;
    }
    if (ch == ')') {
      if (!cast_depths.empty() && cast_depths.back() == paren_depth) {
        cast_depths.pop_back();
      }
      if (paren_depth > 0) --paren_depth;
      ++i;
      continue;
    }
    if (is_ident(static_cast<unsigned char>(ch))) {
      const size_t start = i;
      while (i < sql.size() && is_ident(static_cast<unsigned char>(sql[i]))) {
        ++i;
      }
      const std::string_view word = sql.substr(start, i - start);
      if (eq_ci(word, "cast")) {
        size_t look = i;
        skip_ws(look);
        if (look < sql.size() && sql[look] == '(') {
          cast_paren_depth = paren_depth + 1;
          cast_depths.push_back(cast_paren_depth);
        }
      } else if (eq_ci(word, "as") && !cast_depths.empty() &&
                 cast_depths.back() == paren_depth) {
        if (check_type_target_at(i)) {
          return true;
        }
      }
      continue;
    }
    ++i;
  }
  return false;
}

bool ValidateCompositeFieldType(const LogicalType& t) noexcept {
  if (t.NestingDepth() > LogicalType::kMaxNestingDepth) {
    return false;
  }
  switch (t.id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TEXT:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
      return true;
    case TypeId::NUMERIC:
      return LogicalType::IsValidNumericSpec(t.precision, t.scale);
    case TypeId::ARRAY:
      return t.extra_info != nullptr &&
             ValidateCompositeFieldType(t.ArrayElemType());
    case TypeId::STRUCT: {
      const StructTypeInfo* si = t.GetStructInfo();
      if (si == nullptr || si->fields.empty()) {
        return false;
      }
      for (const StructField& f : si->fields) {
        if (f.name.empty() || !ValidateCompositeFieldType(f.type)) {
          return false;
        }
      }
      return true;
    }
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return false;
  }
  return false;
}

}  // namespace

std::shared_ptr<const CompositeTypeEntry>
Catalog::ResolveCompositeTypeByIdLocked(
    uint32_t type_id, const TxnCatalogOverlay* overlay) const {
  if (overlay != nullptr) {
    const auto& st = overlay->state;
    if (st.deleted_type_ids.contains(type_id)) {
      return nullptr;
    }
    if (const auto it = st.upserted_types.find(type_id);
        it != st.upserted_types.end()) {
      return it->second;
    }
  }
  const auto it = types_by_id_.find(type_id);
  return (it != types_by_id_.end()) ? it->second : nullptr;
}

std::shared_ptr<const CompositeTypeEntry>
Catalog::ResolveCompositeTypeByNameLocked(
    std::string_view norm_schema, std::string_view type_name,
    const TxnCatalogOverlay* overlay) const {
  if (overlay != nullptr) {
    const auto& st = overlay->state;
    if (const auto ov_it = st.type_name_overrides.find(
            SchemaObjectView{norm_schema, type_name});
        ov_it != st.type_name_overrides.end()) {
      if (!ov_it->second.has_value()) {
        return nullptr;
      }
      return ResolveCompositeTypeByIdLocked(*ov_it->second, overlay);
    }
  }
  const auto it =
      types_by_name_.find(SchemaObjectView{norm_schema, type_name});
  if (it == types_by_name_.end()) {
    return nullptr;
  }
  return ResolveCompositeTypeByIdLocked(it->second->type_id, overlay);
}

std::vector<std::shared_ptr<const CompositeTypeEntry>>
Catalog::ListAllCompositeTypesLocked(const TxnCatalogOverlay* overlay) const {
  std::vector<std::shared_ptr<const CompositeTypeEntry>> result;
  if (overlay == nullptr) {
    result.reserve(types_by_id_.size());
    for (const auto& [tid, tptr] : types_by_id_) {
      (void)tid;
      result.push_back(tptr);
    }
  } else {
    const auto& st = overlay->state;
    result.reserve(types_by_id_.size() + st.upserted_types.size());
    for (const auto& [tid, tptr] : types_by_id_) {
      if (st.deleted_type_ids.contains(tid)) {
        continue;
      }
      if (const auto up_it = st.upserted_types.find(tid);
          up_it != st.upserted_types.end()) {
        result.push_back(up_it->second);
      } else {
        result.push_back(tptr);
      }
    }
    for (const auto& [tid, tptr] : st.upserted_types) {
      if (!st.deleted_type_ids.contains(tid) && !types_by_id_.contains(tid)) {
        result.push_back(tptr);
      }
    }
  }
  std::sort(result.begin(), result.end(),
            [](const std::shared_ptr<const CompositeTypeEntry>& a,
               const std::shared_ptr<const CompositeTypeEntry>& b) noexcept {
              return a->type_id < b->type_id;
            });
  return result;
}

Result<std::shared_ptr<const CompositeTypeEntry>>
Catalog::ResolveCompositeType(std::string_view explicit_schema,
                              std::string_view type_name) const {
  if (type_name.empty()) {
    return Status::Error(SqlState::UNDEFINED_OBJECT,
                         "type \"\" does not exist");
  }

  std::shared_lock<std::shared_mutex> lk(cache_mu_);
  const TxnCatalogOverlay* ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  if (!explicit_schema.empty()) {
    if (explicit_schema != kPgCatalogSchema &&
        !ResolveSchemaByNameLocked(explicit_schema, ov).has_value()) {
      return Status::Errorf(SqlState::INVALID_SCHEMA_NAME,
                            "schema \"{}\" does not exist", explicit_schema);
    }
    auto hit = ResolveCompositeTypeByNameLocked(explicit_schema, type_name, ov);
    if (hit == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                            "type \"{}.{}\" does not exist", explicit_schema,
                            type_name);
    }
    return hit;
  }

  const auto sp = ResolveEffectiveSearchPathLocked(
      /*prepend_implicit_pg_catalog=*/false, ov);
  for (const std::string& schema : sp) {
    if (schema == kPgCatalogSchema) {
      continue;
    }
    if (auto hit = ResolveCompositeTypeByNameLocked(schema, type_name, ov);
        hit != nullptr) {
      return hit;
    }
  }

  return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                        "type \"{}\" does not exist", type_name);
}

Result<std::shared_ptr<const CompositeTypeEntry>> Catalog::GetCompositeType(
    std::string_view schema, std::string_view type_name) const {
  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> lk(cache_mu_);
  const TxnCatalogOverlay* ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  auto hit = ResolveCompositeTypeByNameLocked(norm_schema, type_name, ov);
  if (hit == nullptr) {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "type \"{}.{}\" does not exist", norm_schema,
                          type_name);
  }
  return hit;
}

Result<std::shared_ptr<const CompositeTypeEntry>>
Catalog::GetCompositeTypeByOid(uint32_t type_id) const {
  std::shared_lock<std::shared_mutex> lk(cache_mu_);
  const TxnCatalogOverlay* ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  auto hit = ResolveCompositeTypeByIdLocked(type_id, ov);
  if (hit == nullptr) {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "type OID {} does not exist", type_id);
  }
  return hit;
}

std::vector<std::shared_ptr<const CompositeTypeEntry>>
Catalog::ListCompositeTypes() const {
  std::shared_lock<std::shared_mutex> lk(cache_mu_);
  const TxnCatalogOverlay* ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  return ListAllCompositeTypesLocked(ov);
}

std::vector<std::shared_ptr<const CompositeTypeEntry>>
Catalog::ListCompositeTypesInSchema(std::string_view schema) const {
  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> lk(cache_mu_);
  const TxnCatalogOverlay* ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  std::vector<std::shared_ptr<const CompositeTypeEntry>> out;
  for (const auto& tptr : ListAllCompositeTypesLocked(ov)) {
    if (tptr != nullptr && tptr->schema_name == norm_schema) {
      out.push_back(tptr);
    }
  }
  return out;
}

Result<std::shared_ptr<const CompositeTypeEntry>>
Catalog::CreateCompositeTypeInTxn(const CreateCompositeTypeRequest& req,
                                  uint64_t txn_id, size_t savepoint_depth) {
  if (req.type_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "type name cannot be empty");
  }
  if (req.fields.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "composite type \"" + req.type_name +
            "\" must specify at least one attribute");
  }

  std::unordered_set<std::string> seen_fields;
  for (const StructField& f : req.fields) {
    if (f.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "composite type attribute name cannot be empty");
    }
    if (!seen_fields.insert(f.name).second) {
      return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                            "column \"{}\" specified more than once", f.name);
    }
    if (!ValidateCompositeFieldType(f.type)) {
      return Status::Errorf(
          SqlState::INVALID_TABLE_DEFINITION,
          "invalid attribute type {} for composite type \"{}\"", f.type.Name(),
          req.type_name);
    }
    // Check total depth after wrapping in this new STRUCT (+1).
    if (static_cast<int>(f.type.NestingDepth()) + 1 >
        static_cast<int>(LogicalType::kMaxNestingDepth)) {
      return Status::Errorf(
          SqlState::PROGRAM_LIMIT_EXCEEDED,
          "composite type \"{}\" exceeds maximum nesting depth ({})",
          req.type_name, LogicalType::kMaxNestingDepth);
    }
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema || IsReservedSchemaName(norm_schema)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create type in system schema \"" + std::string(norm_schema) +
            "\"");
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  if (!ResolveSchemaByNameLocked(norm_schema, existing_ov).has_value()) {
    return Status::Errorf(SqlState::INVALID_SCHEMA_NAME,
                          "schema \"{}\" does not exist", norm_schema);
  }
  if (ResolveCompositeTypeByNameLocked(norm_schema, req.type_name,
                                       existing_ov) != nullptr) {
    return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                          "type \"{}\" already exists", req.type_name);
  }
  if (RelationNameExistsLocked(norm_schema, req.type_name, existing_ov)) {
    return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                          "type \"{}\" already exists", req.type_name);
  }
  if (next_type_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateCompositeTypeInTxn exhausted uint32_t type IDs");
  }

  CompositeTypeEntry entry;
  entry.type_id = next_type_id_;
  entry.schema_name = std::string(norm_schema);
  entry.type_name = req.type_name;
  entry.fields = req.fields;

  if (auto check_json = catalog_detail::SerializeCompositeTypeProto(entry);
      !check_json.ok()) {
    return check_json.status();
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  next_type_id_ = entry.type_id + 1;
  ov->min_next_type_id = std::max(ov->min_next_type_id, next_type_id_);

  auto entry_ptr =
      std::make_shared<const CompositeTypeEntry>(std::move(entry));
  auto& st = ov->state;
  st.upserted_types[entry_ptr->type_id] = entry_ptr;
  st.type_name_overrides[SchemaObjectKey{entry_ptr->schema_name,
                                         entry_ptr->type_name}] =
      entry_ptr->type_id;
  st.created_type_ids.insert(entry_ptr->type_id);
  return entry_ptr;
}

Status Catalog::DropCompositeTypeInTxn(std::string_view schema,
                                       std::string_view type_name,
                                       bool if_exists, bool cascade,
                                       uint64_t txn_id,
                                       size_t savepoint_depth) {
  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  if (norm_schema == kPgCatalogSchema || IsReservedSchemaName(norm_schema)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop type in system schema \"" + std::string(norm_schema) +
            "\"");
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  auto target =
      ResolveCompositeTypeByNameLocked(norm_schema, type_name, existing_ov);
  if (target == nullptr) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "type \"{}\" does not exist", type_name);
  }

  // Compute transitive closure of composite types to drop (root + any
  // dependent composite types under `CASCADE`).
  const auto all_types = ListAllCompositeTypesLocked(existing_ov);
  std::unordered_set<uint32_t> drop_type_ids{target->type_id};
  std::vector<std::shared_ptr<const CompositeTypeEntry>> drop_types{target};

  bool grew = true;
  while (grew) {
    grew = false;
    for (const auto& tptr : all_types) {
      if (tptr == nullptr || drop_type_ids.contains(tptr->type_id)) {
        continue;
      }
      bool depends = false;
      for (const StructField& f : tptr->fields) {
        for (uint32_t doomed : drop_type_ids) {
          if (LogicalTypeReferencesOid(f.type, doomed)) {
            depends = true;
            break;
          }
        }
        if (depends) {
          break;
        }
      }
      if (depends) {
        if (!cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because type \"{}.{}\" depends on it",
              type_name, tptr->schema_name, tptr->type_name);
        }
        drop_type_ids.insert(tptr->type_id);
        drop_types.push_back(tptr);
        grew = true;
      }
    }
  }

  // Check all live base tables (column types + `DEFAULT`/`CHECK` SQL).
  auto check_table_deps = [&](const TableCatalogEntry& tbl) -> Status {
    for (const ColumnDef& col : tbl.columns) {
      for (const auto& doomed : drop_types) {
        if (LogicalTypeReferencesOid(col.type, doomed->type_id)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because table \"{}.{}\" column \"{}\" "
              "depends on it",
              doomed->type_name, tbl.schema_name, tbl.table_name, col.name);
        }
        if (col.default_expr_sql.has_value() &&
            SqlExprCastsToCompositeType(*col.default_expr_sql, tbl.schema_name,
                                        doomed->schema_name,
                                        doomed->type_name)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because default for table \"{}.{}\" "
              "column \"{}\" depends on it",
              doomed->type_name, tbl.schema_name, tbl.table_name, col.name);
        }
      }
    }
    for (const CheckConstraintDef& chk : tbl.check_constraints) {
      for (const auto& doomed : drop_types) {
        if (SqlExprCastsToCompositeType(chk.expr_sql, tbl.schema_name,
                                        doomed->schema_name,
                                        doomed->type_name)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because check constraint \"{}\" on "
              "table \"{}.{}\" depends on it",
              doomed->type_name, chk.name, tbl.schema_name, tbl.table_name);
        }
      }
    }
    return Status::Ok();
  };

  for (const auto& [tid, tbl] : tables_by_id_) {
    (void)tbl;
    auto resolved = ResolveTableByIdLocked(tid, existing_ov);
    if (resolved != nullptr) {
      if (Status st = check_table_deps(*resolved); !st.ok()) {
        return st;
      }
    }
  }
  if (existing_ov != nullptr) {
    for (const auto& [tid, tbl] : existing_ov->state.upserted_tables) {
      if (existing_ov->state.deleted_table_ids.contains(tid) ||
          tables_by_id_.contains(tid) || tbl == nullptr) {
        continue;
      }
      if (Status st = check_table_deps(*tbl); !st.ok()) {
        return st;
      }
    }
  }

  // Collect dependent views (direct via `dep_type_ids` / column types, plus
  // transitive view-on-view dependents under `CASCADE`).
  const auto all_views = ListAllViewsLocked(existing_ov);
  std::unordered_set<uint32_t> drop_view_ids;
  std::vector<std::shared_ptr<const ViewCatalogEntry>> drop_views;

  for (const auto& vptr : all_views) {
    if (vptr == nullptr) {
      continue;
    }
    bool depends = false;
    for (uint32_t dep_tid : vptr->dep_type_ids) {
      if (drop_type_ids.contains(dep_tid)) {
        depends = true;
        break;
      }
    }
    if (!depends) {
      for (const ViewColumnDef& vc : vptr->columns) {
        for (uint32_t doomed : drop_type_ids) {
          if (LogicalTypeReferencesOid(vc.type, doomed)) {
            depends = true;
            break;
          }
        }
        if (depends) {
          break;
        }
      }
    }
    if (depends) {
      if (!cascade) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop type \"{}\" because view \"{}.{}\" depends on it",
            type_name, vptr->schema_name, vptr->view_name);
      }
      drop_view_ids.insert(vptr->view_id);
      drop_views.push_back(vptr);
    }
  }

  // Expand transitive view-on-view dependents when cascading.
  if (cascade && !drop_view_ids.empty()) {
    bool v_grew = true;
    while (v_grew) {
      v_grew = false;
      for (const auto& vptr : all_views) {
        if (vptr == nullptr || drop_view_ids.contains(vptr->view_id)) {
          continue;
        }
        for (uint32_t dep_vid : vptr->dep_view_ids) {
          if (drop_view_ids.contains(dep_vid)) {
            drop_view_ids.insert(vptr->view_id);
            drop_views.push_back(vptr);
            v_grew = true;
            break;
          }
        }
      }
    }
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();
  auto& st = ov->state;

  for (const auto& vptr : drop_views) {
    st.deleted_view_ids.insert(vptr->view_id);
    st.upserted_views.erase(vptr->view_id);
    st.view_name_overrides[SchemaObjectKey{vptr->schema_name,
                                           vptr->view_name}] = std::nullopt;
  }

  for (const auto& tptr : drop_types) {
    st.deleted_type_ids.insert(tptr->type_id);
    st.upserted_types.erase(tptr->type_id);
    st.type_name_overrides[SchemaObjectKey{tptr->schema_name,
                                           tptr->type_name}] = std::nullopt;
  }

  return Status::Ok();
}

}  // namespace rocksql
