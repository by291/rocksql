// =============================================================================
// catalog/catalog_ddl_schema_view_type.cpp — Schema, View & Composite Type DDL
// =============================================================================
//
// Implements transactional staging for schemas, views, and user-defined
// composite types (including dependency checks across tables and SQL defaults).
// =============================================================================

#include "catalog/catalog_store.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store_internal.hpp"
#include "catalog/sequence_manager.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

[[nodiscard]] Status ValidateCreateViewRequest(const CreateViewRequest& req) {
  if (req.view_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }
  if (req.query_sql.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "view query definition cannot be empty");
  }
  if (req.columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "view \"" + req.view_name + "\" must have at least one column");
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
      return Status::Error(
          SqlState::DUPLICATE_COLUMN,
          "column \"" + col.name + "\" specified more than once");
    }
  }
  return Status::Ok();
}

// Schema- and string-literal-aware scan over persisted `DEFAULT`/`CHECK` SQL
// detecting explicit type-cast references (`::[schema.]type_name` or
// `CAST(... AS [schema.]type_name)`) to `(doomed_schema, doomed_name)`.
[[nodiscard]] bool SqlExprCastsToCompositeType(
    std::string_view sql, std::string_view tbl_schema,
    std::string_view doomed_schema, std::string_view doomed_name) noexcept {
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
    if (a.size() != b.size()) {
      return false;
    }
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
    if (pos >= sql.size()) {
      return false;
    }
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
    return eq_ci(doomed_schema, tbl_schema) ||
           eq_ci(doomed_schema, CatalogStore::kDefaultSchema);
  };

  size_t i = 0;
  std::vector<int> cast_depths;
  int paren_depth = 0;

  while (i < sql.size()) {
    const char ch = sql[i];
    if (ch == '\'') {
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
      if (paren_depth > 0) {
        --paren_depth;
      }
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
          cast_depths.push_back(paren_depth + 1);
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

}  // namespace

// =============================================================================
// Transactional Schema, View & Composite Type DDL Staging
// =============================================================================

Result<SchemaCatalogEntry> CatalogStore::CreateSchemaInTxn(
    std::string_view schema_name, bool if_not_exists, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::CreateSchemaInTxn null Transaction");
  }
  if (schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "schema name cannot be empty");
  }
  if (catalog_detail::IsReservedSchemaName(schema_name)) {
    return Status::Error(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"" + std::string(schema_name) +
            "\": The prefix \"pg_\" is reserved for system schemas.");
  }

  auto snap = VisibleSnapshot(txn);
  if (const auto it = snap->schema_id_by_name.find(schema_name);
      it != snap->schema_id_by_name.end()) {
    if (if_not_exists) {
      return snap->schemas_by_id.at(it->second);
    }
    return Status::Error(
        SqlState::DUPLICATE_SCHEMA,
        "schema \"" + std::string(schema_name) + "\" already exists");
  }

  auto sid_res = seq_mgr_->AllocateSchemaId();
  if (!sid_res.ok()) {
    return sid_res.status();
  }
  SchemaCatalogEntry entry{sid_res.value(), std::string(schema_name)};

  auto sch_pb = catalog_detail::SerializeSchemaProto(entry);
  if (!sch_pb.ok()) {
    return sch_pb.status();
  }
  if (Status st =
          txn->ApplyMetaPut(KeyCodec::EncodeMetaSchemaKey(entry.schema_id),
                            std::move(sch_pb).value());
      !st.ok()) {
    return st;
  }

  return entry;
}

Status CatalogStore::DropSchemaInTxn(std::string_view schema_name,
                                     bool if_exists, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropSchemaInTxn null Transaction");
  }
  if (schema_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "schema name cannot be empty");
  }
  if (schema_name == kPgCatalogSchema ||
      catalog_detail::IsReservedSchemaName(schema_name)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop system schema \"" + std::string(schema_name) + "\"");
  }

  auto snap = VisibleSnapshot(txn);
  const auto it = snap->schema_id_by_name.find(schema_name);
  if (it == snap->schema_id_by_name.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(schema_name) + "\" does not exist");
  }
  const uint32_t target_sid = it->second;

  // Reject dropping a non-empty schema (`CASCADE` callers drop contained
  // objects first).
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    (void)tid;
    if (!tbl) {
      continue;
    }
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
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)vid;
    if (view != nullptr && view->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because view \"{}\" depends on it",
          schema_name, view->view_name);
    }
  }
  for (const auto& [mvid, mv] : snap->matviews_by_id) {
    (void)mvid;
    if (mv != nullptr && mv->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because materialized view \"{}\" depends "
          "on it",
          schema_name, mv->view_name);
    }
  }
  for (const auto& [sid, seq] : snap->sequences_by_id) {
    (void)sid;
    if (seq.schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because sequence \"{}\" depends on it",
          schema_name, seq.seq_name);
    }
  }
  for (const auto& [typid, ct] : snap->types_by_id) {
    (void)typid;
    if (ct != nullptr && ct->schema_name == schema_name) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop schema \"{}\" because type \"{}\" depends on it",
          schema_name, ct->type_name);
    }
  }

  return txn->ApplyMetaDelete(KeyCodec::EncodeMetaSchemaKey(target_sid));
}

Status CatalogStore::RenameSchemaInTxn(std::string_view old_name,
                                       std::string_view new_name,
                                       Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::RenameSchemaInTxn null Transaction");
  }
  if (old_name.empty() || new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "schema name cannot be empty");
  }
  if (old_name == kPgCatalogSchema ||
      catalog_detail::IsReservedSchemaName(old_name)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot rename system schema \"" + std::string(old_name) + "\"");
  }
  if (catalog_detail::IsReservedSchemaName(new_name)) {
    return Status::Error(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"" + std::string(new_name) +
            "\": The prefix \"pg_\" is reserved for system schemas.");
  }

  auto snap = VisibleSnapshot(txn);
  const auto src_it = snap->schema_id_by_name.find(old_name);
  if (src_it == snap->schema_id_by_name.end()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(old_name) + "\" does not exist");
  }
  if (snap->schema_id_by_name.contains(new_name)) {
    return Status::Error(
        SqlState::DUPLICATE_SCHEMA,
        "schema \"" + std::string(new_name) + "\" already exists");
  }

  std::unordered_set<uint32_t> old_table_ids;
  std::unordered_set<uint32_t> old_view_ids;
  std::unordered_set<uint32_t> old_matview_ids;
  std::unordered_set<uint32_t> old_type_ids;

  for (const auto& [tid, tbl] : snap->tables_by_id) {
    if (tbl != nullptr && tbl->schema_name == old_name) {
      old_table_ids.insert(tid);
    }
  }
  for (const auto& [vid, view] : snap->views_by_id) {
    if (view != nullptr && view->schema_name == old_name) {
      old_view_ids.insert(vid);
    }
  }
  for (const auto& [mvid, mv] : snap->matviews_by_id) {
    if (mv != nullptr && mv->schema_name == old_name) {
      old_matview_ids.insert(mvid);
    }
  }
  for (const auto& [typid, ct] : snap->types_by_id) {
    if (ct != nullptr && ct->schema_name == old_name) {
      old_type_ids.insert(typid);
    }
  }

  // Reject renaming `old_name` while any materialized view depends on a source
  // table in `old_name` (the persisted `query_sql` references the source schema
  // by name).
  for (const auto& [mvid, mv] : snap->matviews_by_id) {
    (void)mvid;
    if (mv != nullptr && old_table_ids.contains(mv->source_table_id)) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot rename schema \"{}\" because materialized view \"{}.{}\" "
          "depends on objects in it",
          old_name, mv->schema_name, mv->view_name);
    }
  }

  // Reject renaming `old_name` while any surviving view depends on a table,
  // view, materialized view, or composite type in `old_name`.
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)vid;
    if (!view) {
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
    for (uint32_t dep_mvid : view->dep_matview_ids) {
      if (old_matview_ids.contains(dep_mvid)) {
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
        for (uint32_t old_tid : old_type_ids) {
          if (catalog_detail::LogicalTypeReferencesOid(vc.type, old_tid)) {
            return Status::Errorf(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot rename schema \"{}\" because view \"{}.{}\" depends on "
                "objects in it",
                old_name, view->schema_name, view->view_name);
          }
        }
      }
    }
  }

  // Map `(owned_by_table_id, owned_by_col_id) -> (seq_id, seq_name)` so
  // `SERIAL` column defaults (`nextval('<old_schema>.<seq>')`) and
  // `default_seq_refs` update cleanly on moved tables.
  std::map<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, std::string>>
      owned_seq_by_col;
  std::vector<SequenceCatalogEntry> moved_seqs;
  for (const auto& [sid, seq] : snap->sequences_by_id) {
    (void)sid;
    if (seq.schema_name == old_name) {
      SequenceCatalogEntry updated = seq;
      updated.schema_name = std::string(new_name);
      if (updated.owned_by_table_id != 0) {
        owned_seq_by_col[{updated.owned_by_table_id, updated.owned_by_col_id}] =
            {updated.seq_id, updated.seq_name};
      }
      moved_seqs.push_back(std::move(updated));
    }
  }

  // 1. Update schema entry.
  SchemaCatalogEntry renamed_sch = snap->schemas_by_id.at(src_it->second);
  renamed_sch.schema_name = std::string(new_name);
  auto sch_pb = catalog_detail::SerializeSchemaProto(renamed_sch);
  if (!sch_pb.ok()) {
    return sch_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(
          KeyCodec::EncodeMetaSchemaKey(renamed_sch.schema_id),
          std::move(sch_pb).value());
      !st.ok()) {
    return st;
  }

  // 2. Update tables in `old_name` AND any tables in other schemas owning
  //    cross-schema `ExtendedStatDef`s in `old_name`.
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    if (!tbl) {
      continue;
    }
    bool modified = false;
    TableCatalogEntry updated = *tbl;
    if (updated.schema_name == old_name) {
      updated.schema_name = std::string(new_name);
      for (IndexCatalogEntry& idx : updated.indexes) {
        idx.schema_name = std::string(new_name);
      }
      for (ColumnDef& col : updated.columns) {
        if (col.identity == IdentityKind::NONE &&
            col.default_expr_sql.has_value()) {
          if (const auto sit = owned_seq_by_col.find({tid, col.col_id});
              sit != owned_seq_by_col.end()) {
            const std::string qualified_seq = QuoteSqlIdent(new_name) + "." +
                                              QuoteSqlIdent(sit->second.second);
            col.default_expr_sql =
                "nextval('" + EscapeSqlSingleQuotes(qualified_seq) + "')";
            for (DefaultSequenceRef& ref : col.default_seq_refs) {
              if (ref.seq_id == sit->second.first) {
                ref.schema_name = std::string(new_name);
              }
            }
          }
        }
      }
      modified = true;
    }

    for (ExtendedStatDef& ext : updated.extended_stats) {
      if (ext.schema_name == old_name) {
        ext.schema_name = std::string(new_name);
        modified = true;
      }
    }

    if (modified) {
      auto tpb = catalog_detail::SerializeTableProto(updated);
      if (!tpb.ok()) {
        return tpb.status();
      }
      if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(tid),
                                        std::move(tpb).value());
          !st.ok()) {
        return st;
      }
      txn->ddl_journal().RecordTableEpochMutation(tid, /*schema_mutated=*/true,
                                                  /*replica_mutated=*/false);
    }
  }

  // 3. Update moved sequences.
  for (const SequenceCatalogEntry& seq : moved_seqs) {
    auto spb = catalog_detail::SerializeSequenceProto(seq);
    if (!spb.ok()) {
      return spb.status();
    }
    if (Status st =
            txn->ApplyMetaPut(KeyCodec::EncodeMetaSequenceKey(seq.seq_id),
                              std::move(spb).value());
        !st.ok()) {
      return st;
    }
  }

  // 4. Update moved views.
  for (const auto& [vid, view] : snap->views_by_id) {
    if (view != nullptr && view->schema_name == old_name) {
      ViewCatalogEntry updated = *view;
      updated.schema_name = std::string(new_name);
      auto vpb = catalog_detail::SerializeViewProto(updated);
      if (!vpb.ok()) {
        return vpb.status();
      }
      if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaViewKey(vid),
                                        std::move(vpb).value());
          !st.ok()) {
        return st;
      }
    }
  }

  // 4b. Update moved materialized views (those whose source table lives in
  //     another schema and that have no dependent views).
  for (const auto& [mvid, mv] : snap->matviews_by_id) {
    if (mv != nullptr && mv->schema_name == old_name) {
      MaterializedViewCatalogEntry updated = *mv;
      updated.schema_name = std::string(new_name);
      auto mv_pb = catalog_detail::SerializeMatviewProto(updated);
      if (!mv_pb.ok()) {
        return mv_pb.status();
      }
      if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaMatviewKey(mvid),
                                        std::move(mv_pb).value());
          !st.ok()) {
        return st;
      }
    }
  }

  // 5. Update moved composite types.
  for (const auto& [typid, ct] : snap->types_by_id) {
    if (ct != nullptr && ct->schema_name == old_name) {
      CompositeTypeEntry updated = *ct;
      updated.schema_name = std::string(new_name);
      auto cpb = catalog_detail::SerializeCompositeTypeProto(updated);
      if (!cpb.ok()) {
        return cpb.status();
      }
      if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTypeKey(typid),
                                        std::move(cpb).value());
          !st.ok()) {
        return st;
      }
    }
  }

  return Status::Ok();
}

Result<std::shared_ptr<const ViewCatalogEntry>> CatalogStore::CreateViewInTxn(
    const CreateViewRequest& req, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::CreateViewInTxn null Transaction");
  }
  if (Status st = ValidateCreateViewRequest(req); !st.ok()) {
    return st;
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema ||
      catalog_detail::IsReservedSchemaName(norm_schema)) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot create view in system schema \"" +
                             std::string(norm_schema) + "\"");
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->schema_id_by_name.contains(norm_schema)) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(norm_schema) + "\" does not exist");
  }

  std::shared_ptr<const ViewCatalogEntry> existing_view;
  if (const auto vit = snap->view_id_by_name.find(
          CatalogSchemaObjectView{norm_schema, req.view_name});
      vit != snap->view_id_by_name.end()) {
    existing_view = snap->views_by_id.at(vit->second);
  }

  uint32_t target_view_id = 0;
  bool is_replacing = false;

  if (existing_view != nullptr) {
    if (!req.or_replace) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + req.view_name + "\" already exists");
    }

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

    // Cycle detection DFS over `dep_view_ids`.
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
      if (const auto dep_it = snap->views_by_id.find(cur_vid);
          dep_it != snap->views_by_id.end() && dep_it->second != nullptr) {
        for (uint32_t next_vid : dep_it->second->dep_view_ids) {
          stack.push_back(next_vid);
        }
      }
    }

    target_view_id = existing_view->view_id;
    is_replacing = true;
  } else if (snap->RelationNameExists(norm_schema, req.view_name)) {
    if (req.or_replace) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + req.view_name + "\" is not a view");
    }
    return Status::Error(SqlState::DUPLICATE_TABLE,
                         "relation \"" + req.view_name + "\" already exists");
  }

  if (!is_replacing) {
    auto vid_res = seq_mgr_->AllocateViewId();
    if (!vid_res.ok()) {
      return vid_res.status();
    }
    target_view_id = vid_res.value();
  }

  ViewCatalogEntry entry;
  entry.view_id = target_view_id;
  entry.schema_name = std::string(norm_schema);
  entry.view_name = req.view_name;
  entry.query_sql = req.query_sql;
  entry.columns = req.columns;
  entry.created_search_path = req.created_search_path;
  entry.dep_table_ids = req.dep_table_ids;
  entry.dep_view_ids = req.dep_view_ids;
  entry.dep_matview_ids = req.dep_matview_ids;
  entry.dep_table_cols = req.dep_table_cols;
  entry.dep_type_ids = req.dep_type_ids;
  catalog_detail::DeduplicateAndSort(entry.dep_table_ids);
  catalog_detail::DeduplicateAndSort(entry.dep_view_ids);
  catalog_detail::DeduplicateAndSort(entry.dep_matview_ids);
  catalog_detail::DeduplicateAndSort(entry.dep_table_cols);
  catalog_detail::DeduplicateAndSort(entry.dep_type_ids);

  auto view_pb = catalog_detail::SerializeViewProto(entry);
  if (!view_pb.ok()) {
    return view_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaViewKey(entry.view_id),
                                    std::move(view_pb).value());
      !st.ok()) {
    return st;
  }

  return std::make_shared<const ViewCatalogEntry>(std::move(entry));
}

Status CatalogStore::DropViewInTxn(std::string_view schema,
                                   std::string_view name, bool if_exists,
                                   Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropViewInTxn null Transaction");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  auto snap = VisibleSnapshot(txn);

  const auto vit =
      snap->view_id_by_name.find(CatalogSchemaObjectView{norm_schema, name});
  if (vit == snap->view_id_by_name.end()) {
    if (snap->table_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name}) ||
        snap->matview_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name}) ||
        snap->seq_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name})) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(name) + "\" is not a view");
    }
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "view \"" + std::string(name) + "\" does not exist");
  }

  const std::shared_ptr<const ViewCatalogEntry> target =
      snap->views_by_id.at(vit->second);

  for (const auto& [other_vid, other] : snap->views_by_id) {
    if (other == nullptr || other_vid == target->view_id) {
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

  return txn->ApplyMetaDelete(KeyCodec::EncodeMetaViewKey(target->view_id));
}

Status CatalogStore::RenameViewInTxn(std::string_view schema,
                                     std::string_view old_name,
                                     std::string_view new_name,
                                     Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::RenameViewInTxn null Transaction");
  }
  if (old_name.empty() || new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  auto snap = VisibleSnapshot(txn);

  const auto vit = snap->view_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, old_name});
  if (vit == snap->view_id_by_name.end()) {
    if (snap->table_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, old_name}) ||
        snap->matview_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, old_name}) ||
        snap->seq_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, old_name})) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(old_name) + "\" is not a view");
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "view \"" + std::string(old_name) + "\" does not exist");
  }

  const std::shared_ptr<const ViewCatalogEntry> target =
      snap->views_by_id.at(vit->second);
  if (old_name == new_name) {
    return Status::Ok();
  }

  for (const auto& [other_vid, other] : snap->views_by_id) {
    if (other == nullptr || other_vid == target->view_id) {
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

  if (snap->RelationNameExists(norm_schema, new_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + std::string(new_name) + "\" already exists");
  }

  ViewCatalogEntry renamed = *target;
  renamed.view_name = std::string(new_name);
  auto view_pb = catalog_detail::SerializeViewProto(renamed);
  if (!view_pb.ok()) {
    return view_pb.status();
  }
  return txn->ApplyMetaPut(KeyCodec::EncodeMetaViewKey(renamed.view_id),
                           std::move(view_pb).value());
}

Result<std::shared_ptr<const CompositeTypeEntry>>
CatalogStore::CreateCompositeTypeInTxn(const CreateCompositeTypeRequest& req,
                                       Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::CreateCompositeTypeInTxn null Transaction");
  }
  if (req.type_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "type name cannot be empty");
  }
  if (req.fields.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "composite type \"" + req.type_name +
                             "\" must have at least one attribute");
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  if (norm_schema == kPgCatalogSchema ||
      catalog_detail::IsReservedSchemaName(norm_schema)) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot create type in system schema \"" +
                             std::string(norm_schema) + "\"");
  }

  std::unordered_set<std::string_view> seen_fields;
  for (const StructField& f : req.fields) {
    if (f.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "composite type attribute name cannot be empty");
    }
    if (!seen_fields.insert(f.name).second) {
      return Status::Error(
          SqlState::DUPLICATE_COLUMN,
          "column \"" + f.name + "\" specified more than once");
    }
    if (!catalog_detail::IsValidColumnStorageType(f.type)) {
      return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                           "attribute \"" + f.name + "\" has unsupported type");
    }
    if (f.type.NestingDepth() + 1 > LogicalType::kMaxNestingDepth) {
      return Status::Error(
          SqlState::PROGRAM_LIMIT_EXCEEDED,
          "composite type nesting exceeds maximum supported depth");
    }
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->schema_id_by_name.contains(norm_schema)) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + std::string(norm_schema) + "\" does not exist");
  }
  if (snap->RelationNameExists(norm_schema, req.type_name)) {
    return Status::Error(SqlState::DUPLICATE_OBJECT,
                         "type \"" + req.type_name + "\" already exists");
  }

  auto typid_res = seq_mgr_->AllocateTypeId();
  if (!typid_res.ok()) {
    return typid_res.status();
  }

  CompositeTypeEntry entry;
  entry.type_id = typid_res.value();
  entry.schema_name = std::string(norm_schema);
  entry.type_name = req.type_name;
  entry.fields = req.fields;

  auto type_pb = catalog_detail::SerializeCompositeTypeProto(entry);
  if (!type_pb.ok()) {
    return type_pb.status();
  }
  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTypeKey(entry.type_id),
                                    std::move(type_pb).value());
      !st.ok()) {
    return st;
  }

  return std::make_shared<const CompositeTypeEntry>(std::move(entry));
}

Status CatalogStore::DropCompositeTypeInTxn(std::string_view schema,
                                            std::string_view type_name,
                                            bool if_exists, bool cascade,
                                            Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::DropCompositeTypeInTxn null Transaction");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  if (norm_schema == kPgCatalogSchema ||
      catalog_detail::IsReservedSchemaName(norm_schema)) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot drop type in system schema \"" +
                             std::string(norm_schema) + "\"");
  }

  auto snap = VisibleSnapshot(txn);
  const auto tit = snap->type_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, type_name});
  if (tit == snap->type_id_by_name.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "type \"{}\" does not exist", type_name);
  }

  const std::shared_ptr<const CompositeTypeEntry> target =
      snap->types_by_id.at(tit->second);

  // 1. Compute transitive closure of dependent composite types.
  std::unordered_set<uint32_t> drop_type_ids{target->type_id};
  std::vector<std::shared_ptr<const CompositeTypeEntry>> drop_types{target};

  bool grew = true;
  while (grew) {
    grew = false;
    for (const auto& [typid, tptr] : snap->types_by_id) {
      if (tptr == nullptr || drop_type_ids.contains(typid)) {
        continue;
      }
      bool depends = false;
      for (const StructField& f : tptr->fields) {
        for (uint32_t doomed : drop_type_ids) {
          if (catalog_detail::LogicalTypeReferencesOid(f.type, doomed)) {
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
        drop_type_ids.insert(typid);
        drop_types.push_back(tptr);
        grew = true;
      }
    }
  }

  // 2. Reject if any live base table column, `DEFAULT`, or `CHECK` references
  //    any doomed composite type (even under `CASCADE`).
  for (const auto& [tid, tbl] : snap->tables_by_id) {
    (void)tid;
    if (!tbl) {
      continue;
    }
    for (const ColumnDef& col : tbl->columns) {
      for (const auto& doomed : drop_types) {
        if (catalog_detail::LogicalTypeReferencesOid(col.type,
                                                     doomed->type_id)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because table \"{}.{}\" column \"{}\" "
              "depends on it",
              doomed->type_name, tbl->schema_name, tbl->table_name, col.name);
        }
        if (col.default_expr_sql.has_value() &&
            SqlExprCastsToCompositeType(*col.default_expr_sql, tbl->schema_name,
                                        doomed->schema_name,
                                        doomed->type_name)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because default for table \"{}.{}\" "
              "column \"{}\" depends on it",
              doomed->type_name, tbl->schema_name, tbl->table_name, col.name);
        }
      }
    }
    for (const CheckConstraintDef& chk : tbl->check_constraints) {
      for (const auto& doomed : drop_types) {
        if (SqlExprCastsToCompositeType(chk.expr_sql, tbl->schema_name,
                                        doomed->schema_name,
                                        doomed->type_name)) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop type \"{}\" because check constraint \"{}\" on "
              "table \"{}.{}\" depends on it",
              doomed->type_name, chk.name, tbl->schema_name, tbl->table_name);
        }
      }
    }
  }

  // 3. Collect dependent views (plus transitive view-on-view dependents under
  //    `CASCADE`).
  std::unordered_set<uint32_t> drop_view_ids;
  for (const auto& [vid, vptr] : snap->views_by_id) {
    if (!vptr) {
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
          if (catalog_detail::LogicalTypeReferencesOid(vc.type, doomed)) {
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
      drop_view_ids.insert(vid);
    }
  }

  if (cascade && !drop_view_ids.empty()) {
    bool v_grew = true;
    while (v_grew) {
      v_grew = false;
      for (const auto& [vid, vptr] : snap->views_by_id) {
        if (vptr == nullptr || drop_view_ids.contains(vid)) {
          continue;
        }
        for (uint32_t dep_vid : vptr->dep_view_ids) {
          if (drop_view_ids.contains(dep_vid)) {
            drop_view_ids.insert(vid);
            v_grew = true;
            break;
          }
        }
      }
    }
  }

  // 4. Stage deletions of dependent views and composite types.
  for (uint32_t vid : drop_view_ids) {
    if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaViewKey(vid));
        !st.ok()) {
      return st;
    }
  }
  for (uint32_t typid : drop_type_ids) {
    if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaTypeKey(typid));
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

}  // namespace rocksql
