// =============================================================================
// catalog/catalog_sequence.cpp — First-Class SEQUENCE Metadata & Runtime State
// =============================================================================
//
// Implements PostgreSQL-compatible `SEQUENCE` validation, DDL (both standalone
// and transactional `TxnCatalogOverlay`), shared relation-namespace checks,
// atomic `CREATE TABLE` extra index/sequence synthesis, and overflow-safe
// `__int128` chunked `NextVal` / `SetVal` runtime progression.
//
// Lock Hierarchy (strictly obeys `catalog/catalog.hpp`):
//   - `cache_mu_` (shared or unique) -> `seq_mu_` (leaf)
//   - `cache_mu_` (unique) -> `meta_seq_persist_mu_` (leaf)
// =============================================================================

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/blocking_wait_scope.hpp"
#include "storage/rocks_engine.hpp"

namespace rocksql {
namespace {

// Returns the inclusive `[type_min, type_max]` integer limits for a sequence's
// underlying `INT4` or `INT8` type.
std::pair<int64_t, int64_t> SequenceTypeBounds(LogicalType dt) noexcept {
  if (dt.id == TypeId::INT4) {
    return {static_cast<int64_t>(std::numeric_limits<int32_t>::min()),
            static_cast<int64_t>(std::numeric_limits<int32_t>::max())};
  }
  return {std::numeric_limits<int64_t>::min(),
          std::numeric_limits<int64_t>::max()};
}

// Advances `(cur_val, is_called)` by one step according to `entry`, using
// `__int128` arithmetic so `INT64_MIN` / `INT64_MAX` boundaries never trigger
// signed integer overflow UB.
Result<std::pair<int64_t, bool>> ComputeNextSequenceValue(
    const SequenceCatalogEntry& entry, int64_t cur_val, bool is_called) {
  if (!is_called) {
    return std::make_pair(cur_val, /*wrapped=*/false);
  }

  const __int128 candidate =
      static_cast<__int128>(cur_val) + static_cast<__int128>(entry.increment);
  if (candidate < static_cast<__int128>(entry.min_value)) {
    if (entry.cycle) {
      return std::make_pair(entry.max_value, /*wrapped=*/true);
    }
    return Status::Errorf(
        SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED,
        "nextval: reached minimum value of sequence \"{}\" ({})",
        entry.seq_name, entry.min_value);
  }
  if (candidate > static_cast<__int128>(entry.max_value)) {
    if (entry.cycle) {
      return std::make_pair(entry.min_value, /*wrapped=*/true);
    }
    return Status::Errorf(
        SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED,
        "nextval: reached maximum value of sequence \"{}\" ({})",
        entry.seq_name, entry.max_value);
  }

  return std::make_pair(static_cast<int64_t>(candidate), /*wrapped=*/false);
}

// Computes the clamped chunk high-water mark to persist in `seq_val:<seq_id>`
// starting from `next_val` without wrapping across `CYCLE` boundaries.
int64_t ComputeSequenceChunkHwm(const SequenceCatalogEntry& entry,
                                int64_t next_val) noexcept {
  const int64_t chunk_steps =
      std::max<int64_t>(entry.cache_size, Catalog::kMinSeqChunkSteps);
  const __int128 projected =
      static_cast<__int128>(next_val) +
      static_cast<__int128>(entry.increment) *
          static_cast<__int128>(chunk_steps - 1);
  if (projected < static_cast<__int128>(entry.min_value)) {
    return entry.min_value;
  }
  if (projected > static_cast<__int128>(entry.max_value)) {
    return entry.max_value;
  }
  return static_cast<int64_t>(projected);
}

}  // namespace

// =============================================================================
// Sequence Spec Validation & Option Normalization
// =============================================================================

namespace catalog_detail {

Status ValidateSequenceEntry(const SequenceCatalogEntry& entry) {
  if (entry.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }
  if (entry.data_type.id != TypeId::INT4 &&
      entry.data_type.id != TypeId::INT8) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "sequence data type must be integer or bigint");
  }
  if (entry.increment == 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "INCREMENT must not be zero");
  }
  if (entry.cache_size < 1) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "CACHE ({}) must be greater than zero",
                          entry.cache_size);
  }

  const auto [type_min, type_max] = SequenceTypeBounds(entry.data_type);
  if (entry.min_value < type_min || entry.min_value > type_max) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "MINVALUE ({}) is out of range for sequence data type {}",
        entry.min_value, entry.data_type.Name());
  }
  if (entry.max_value < type_min || entry.max_value > type_max) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "MAXVALUE ({}) is out of range for sequence data type {}",
        entry.max_value, entry.data_type.Name());
  }
  if (entry.min_value >= entry.max_value) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "MINVALUE ({}) must be less than MAXVALUE ({})",
                          entry.min_value, entry.max_value);
  }
  if (entry.start_value < entry.min_value) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "START value ({}) cannot be less than MINVALUE ({})",
                          entry.start_value, entry.min_value);
  }
  if (entry.start_value > entry.max_value) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "START value ({}) cannot be greater than MAXVALUE ({})",
        entry.start_value, entry.max_value);
  }
  return Status::Ok();
}

Status BuildValidatedSequenceEntry(const CreateSequenceRequest& req,
                                   SequenceCatalogEntry* out_entry) {
  if (req.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }
  if (req.data_type.id != TypeId::INT4 && req.data_type.id != TypeId::INT8) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "sequence data type must be integer or bigint");
  }
  if (req.increment == 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "INCREMENT must not be zero");
  }

  const auto [type_min, type_max] = SequenceTypeBounds(req.data_type);
  const bool ascending = (req.increment > 0);

  SequenceCatalogEntry entry;
  entry.seq_id = 0;
  entry.schema_name = std::string(NormalizeSchema(req.schema_name));
  entry.seq_name = req.seq_name;
  entry.data_type = req.data_type;
  entry.increment = req.increment;
  entry.min_value =
      req.min_value.value_or(ascending ? int64_t{1} : type_min);
  entry.max_value =
      req.max_value.value_or(ascending ? type_max : int64_t{-1});
  entry.start_value =
      req.start_value.value_or(ascending ? entry.min_value : entry.max_value);
  entry.cache_size = req.cache_size;
  entry.cycle = req.cycle;

  if (Status st = ValidateSequenceEntry(entry); !st.ok()) {
    return st;
  }

  *out_entry = std::move(entry);
  return Status::Ok();
}

Status ApplyAlterSequenceOptions(const SequenceCatalogEntry& base,
                                 const AlterSequenceRequest& req,
                                 int64_t cur_val, bool is_called,
                                 SequenceCatalogEntry* out_entry,
                                 int64_t* out_new_val,
                                 bool* out_new_is_called) {
  SequenceCatalogEntry updated = base;

  const auto [old_type_min, old_type_max] = SequenceTypeBounds(base.data_type);
  const bool old_ascending = (base.increment > 0);
  const bool had_default_min =
      (base.min_value == (old_ascending ? int64_t{1} : old_type_min));
  const bool had_default_max =
      (base.max_value == (old_ascending ? old_type_max : int64_t{-1}));

  if (req.data_type.has_value()) {
    updated.data_type = *req.data_type;
  }
  if (req.increment.has_value()) {
    updated.increment = *req.increment;
  }
  if (updated.increment == 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "INCREMENT must not be zero");
  }

  const auto [new_type_min, new_type_max] =
      SequenceTypeBounds(updated.data_type);
  const bool new_ascending = (updated.increment > 0);

  if (req.min_value.has_value()) {
    updated.min_value = *req.min_value;
  } else if (req.no_min_value ||
             (had_default_min && (req.data_type.has_value() ||
                                  new_ascending != old_ascending))) {
    updated.min_value = new_ascending ? int64_t{1} : new_type_min;
  }

  if (req.max_value.has_value()) {
    updated.max_value = *req.max_value;
  } else if (req.no_max_value ||
             (had_default_max && (req.data_type.has_value() ||
                                  new_ascending != old_ascending))) {
    updated.max_value = new_ascending ? new_type_max : int64_t{-1};
  }

  if (req.start_value.has_value()) {
    updated.start_value = *req.start_value;
  }
  if (req.cache_size.has_value()) {
    updated.cache_size = *req.cache_size;
  }
  if (req.cycle.has_value()) {
    updated.cycle = *req.cycle;
  }

  if (Status st = ValidateSequenceEntry(updated); !st.ok()) {
    return st;
  }

  int64_t next_cur_val = cur_val;
  bool next_is_called = is_called;
  if (req.has_restart) {
    next_cur_val = req.restart_value.value_or(updated.start_value);
    next_is_called = false;
  }

  if (next_cur_val < updated.min_value) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "RESTART value ({}) cannot be less than MINVALUE ({})", next_cur_val,
        updated.min_value);
  }
  if (next_cur_val > updated.max_value) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "RESTART value ({}) cannot be greater than MAXVALUE ({})",
        next_cur_val, updated.max_value);
  }

  *out_entry = std::move(updated);
  *out_new_val = next_cur_val;
  *out_new_is_called = next_is_called;
  return Status::Ok();
}

}  // namespace catalog_detail

// =============================================================================
// Monotonic `seq_id` Watermark & Overlay Resolution Helpers
// =============================================================================

uint32_t Catalog::ComputeMonotonicNextSeqIdToPersist(
    uint32_t min_val) noexcept {
  uint32_t cur = persisted_next_seq_id_.load(std::memory_order_acquire);
  while (cur < min_val &&
         !persisted_next_seq_id_.compare_exchange_weak(
             cur, min_val, std::memory_order_acq_rel,
             std::memory_order_acquire)) {
  }
  return std::max(cur, min_val);
}

std::optional<SequenceCatalogEntry> Catalog::ResolveSequenceByIdLocked(
    uint32_t seq_id, const TxnCatalogOverlay* overlay) const {
  if (overlay != nullptr) {
    const auto& st = overlay->state;
    if (st.deleted_seq_ids.contains(seq_id)) {
      return std::nullopt;
    }
    if (const auto it = st.upserted_sequences.find(seq_id);
        it != st.upserted_sequences.end()) {
      return it->second;
    }
  }
  const auto it = sequences_by_id_.find(seq_id);
  if (it == sequences_by_id_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::optional<SequenceCatalogEntry> Catalog::ResolveSequenceByNameLocked(
    std::string_view norm_schema, std::string_view seq_name,
    const TxnCatalogOverlay* overlay) const {
  const SchemaObjectView view{norm_schema, seq_name};
  if (overlay != nullptr) {
    const auto& st = overlay->state;
    if (const auto ov_it = st.seq_name_overrides.find(view);
        ov_it != st.seq_name_overrides.end()) {
      if (!ov_it->second.has_value()) {
        return std::nullopt;
      }
      return ResolveSequenceByIdLocked(*ov_it->second, overlay);
    }
  }

  const auto it = sequences_by_name_.find(view);
  if (it == sequences_by_name_.end()) {
    return std::nullopt;
  }
  return ResolveSequenceByIdLocked(it->second, overlay);
}

namespace catalog_detail {

// Formats a SQL identifier with PostgreSQL double-quoting (`"` -> `""`) when
// it contains uppercase characters, spaces, dots, quotes, or other non-simple
// identifier characters so re-parsing preserves the exact normalized name.
std::string QuoteSqlIdent(std::string_view ident) {
  bool simple = !ident.empty();
  if (simple) {
    const unsigned char c0 = static_cast<unsigned char>(ident[0]);
    if (!((c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
      simple = false;
    }
  }
  for (size_t i = 1; simple && i < ident.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(ident[i]);
    if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_')) {
      simple = false;
    }
  }
  if (simple) {
    return std::string(ident);
  }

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
}

// Escapes single quotes (`'` -> `''`) for embedding inside a SQL string literal.
std::string EscapeSqlSingleQuotes(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (char ch : text) {
    if (ch == '\'') {
      out.push_back('\'');
    }
    out.push_back(ch);
  }
  return out;
}

}  // namespace catalog_detail

bool Catalog::RelationNameExistsLocked(
    std::string_view norm_schema, std::string_view name,
    const TxnCatalogOverlay* overlay) const {
  if (ResolveTableByNameLocked(norm_schema, name, overlay) != nullptr) {
    return true;
  }
  if (ResolveViewByNameLocked(norm_schema, name, overlay) != nullptr) {
    return true;
  }
  if (ResolveSequenceByNameLocked(norm_schema, name, overlay).has_value()) {
    return true;
  }
  if (ResolveCompositeTypeByNameLocked(norm_schema, name, overlay) != nullptr) {
    return true;
  }
  auto idx_res = ResolveIndexLocked(norm_schema, name, overlay);
  if (idx_res.ok() && idx_res.value().has_value()) {
    return true;
  }

  // Also check explicit primary-key index names (`EffectivePkName()`, covering
  // default `<table>_pkey`, custom `CONSTRAINT my_pk PRIMARY KEY`, and PK names
  // preserved across `RENAME TO`) across all visible tables in `norm_schema`.
  for (const auto& [tid, global_tbl] : tables_by_id_) {
    const auto resolved = ResolveTableByIdLocked(tid, overlay);
    if (resolved != nullptr && resolved->schema_name == norm_schema &&
        resolved->EffectivePkName() == name) {
      return true;
    }
  }
  if (overlay != nullptr) {
    for (const auto& [tid, ov_tbl] : overlay->state.upserted_tables) {
      if (overlay->state.deleted_table_ids.contains(tid)) {
        continue;
      }
      if (ov_tbl != nullptr && ov_tbl->schema_name == norm_schema &&
          ov_tbl->EffectivePkName() == name) {
        return true;
      }
    }
  }

  return false;
}

bool Catalog::RelationNameExists(std::string_view schema,
                                 std::string_view name) const {
  const std::string norm_schema =
      schema.empty() ? std::string(kDefaultSchema) : std::string(schema);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* overlay =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());
  return RelationNameExistsLocked(norm_schema, name, overlay);
}

bool Catalog::IsIdentitySequenceLocked(const SequenceCatalogEntry& seq,
                                       const TxnCatalogOverlay* overlay) const {
  if (seq.owned_by_table_id == 0) {
    return false;
  }
  const std::shared_ptr<const TableCatalogEntry> tbl =
      ResolveTableByIdLocked(seq.owned_by_table_id, overlay);
  if (!tbl) {
    return false;
  }
  for (const ColumnDef& col : tbl->columns) {
    if (col.identity != IdentityKind::NONE &&
        col.identity_seq_id == seq.seq_id) {
      return true;
    }
  }
  return false;
}

std::string Catalog::AllocateUniqueRelationNameLocked(
    std::string_view norm_schema, std::string_view base,
    const TxnCatalogOverlay* overlay,
    const std::unordered_set<std::string>& extra_reserved) const {
  std::string candidate(base);
  if (!extra_reserved.contains(candidate) &&
      !RelationNameExistsLocked(norm_schema, candidate, overlay)) {
    return candidate;
  }
  for (uint32_t suffix = 1;; ++suffix) {
    candidate = std::string(base) + std::to_string(suffix);
    if (!extra_reserved.contains(candidate) &&
        !RelationNameExistsLocked(norm_schema, candidate, overlay)) {
      return candidate;
    }
  }
}

Status Catalog::PrepareCreateTableExtrasLocked(
    const CreateTableRequest& req, TableCatalogEntry* new_entry,
    const TxnCatalogOverlay* overlay, uint32_t* next_idx_cursor,
    uint32_t* next_seq_cursor,
    std::vector<SequenceCatalogEntry>* out_sequences) const {
  out_sequences->clear();
  std::unordered_set<std::string> reserved_names;
  reserved_names.insert(new_entry->table_name);
  const std::string pk_name = new_entry->EffectivePkName();
  if (!pk_name.empty()) {
    if (pk_name == new_entry->table_name ||
        RelationNameExistsLocked(new_entry->schema_name, pk_name, overlay)) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + pk_name + "\" already exists");
    }
    reserved_names.insert(pk_name);
  }
  for (const CheckConstraintDef& chk : req.check_constraints) {
    if (!chk.name.empty()) {
      if (!reserved_names.insert(chk.name).second) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "constraint \"" + chk.name + "\" for relation \"" +
                new_entry->table_name + "\" already exists");
      }
    }
  }

  // 1. Materialize `CREATE TABLE ... UNIQUE` constraints as `is_constraint =
  //    true` unique indexes attached directly to `new_entry`.
  for (const CreateTableUniqueSpec& uq : req.unique_constraints) {
    if (uq.col_names.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "UNIQUE constraint must specify at least one column");
    }

    std::vector<IndexColumnDef> key_cols;
    key_cols.reserve(uq.col_names.size());
    std::unordered_set<uint32_t> seen_cols;
    for (const std::string& col_name : uq.col_names) {
      const auto col_idx = new_entry->FindColumnIndex(col_name);
      if (!col_idx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(*new_entry, *col_idx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_name + "\" named in key does not exist");
      }
      if (!seen_cols.insert(*col_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + col_name +
                "\" appears twice in unique constraint");
      }
      key_cols.push_back(IndexColumnDef{*col_idx, /*is_desc=*/false});
    }

    std::string idx_name;
    if (!uq.constraint_name.empty()) {
      if (reserved_names.contains(uq.constraint_name) ||
          RelationNameExistsLocked(new_entry->schema_name, uq.constraint_name,
                                   overlay)) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "relation \"" + uq.constraint_name + "\" already exists");
      }
      idx_name = uq.constraint_name;
    } else {
      std::string base = new_entry->table_name;
      for (const std::string& col_name : uq.col_names) {
        base += "_" + col_name;
      }
      base += "_key";
      idx_name = AllocateUniqueRelationNameLocked(
          new_entry->schema_name, base, overlay, reserved_names);
    }
    reserved_names.insert(idx_name);

    if (*next_idx_cursor == std::numeric_limits<uint32_t>::max()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog::CreateTable exhausted uint32_t index IDs");
    }
    const uint32_t assigned_iid = (*next_idx_cursor)++;

    IndexCatalogEntry idx_entry{
        assigned_iid,
        new_entry->table_id,
        new_entry->schema_name,
        std::move(idx_name),
        /*is_unique=*/true,
        std::move(key_cols),
        /*created_commit_ts=*/0,
        /*is_constraint=*/true,
    };
    new_entry->indexes.push_back(std::move(idx_entry));
  }

  // 2. Materialize owned `SERIAL` and `GENERATED AS IDENTITY` sequences and
  //    wire their `seq_id` / `default_expr_sql` onto the owning columns.
  for (const CreateTableAutoSeqSpec& spec : req.auto_sequences) {
    if (spec.col_idx >= new_entry->columns.size() ||
        catalog_detail::IsHiddenRowIdColumn(*new_entry, spec.col_idx)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::CreateTable auto_sequence col_idx out of range");
    }

    ColumnDef& col = new_entry->columns[spec.col_idx];
    if (col.type.id != TypeId::INT4 && col.type.id != TypeId::INT8) {
      return Status::Error(
          SqlState::DATATYPE_MISMATCH,
          "identity or serial column \"" + col.name +
              "\" must have integer or bigint type");
    }

    CreateSequenceRequest sreq = spec.seq_options;
    sreq.schema_name = new_entry->schema_name;
    sreq.data_type = col.type;
    if (sreq.seq_name.empty()) {
      const std::string base = new_entry->table_name + "_" + col.name + "_seq";
      sreq.seq_name = AllocateUniqueRelationNameLocked(
          new_entry->schema_name, base, overlay, reserved_names);
    } else if (reserved_names.contains(sreq.seq_name) ||
               RelationNameExistsLocked(new_entry->schema_name, sreq.seq_name,
                                        overlay)) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + sreq.seq_name + "\" already exists");
    }
    reserved_names.insert(sreq.seq_name);

    SequenceCatalogEntry seq_entry;
    if (Status st = catalog_detail::BuildValidatedSequenceEntry(sreq, &seq_entry);
        !st.ok()) {
      return st;
    }

    if (*next_seq_cursor == std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog::CreateTable exhausted uint32_t sequence IDs");
    }
    seq_entry.seq_id = (*next_seq_cursor)++;
    seq_entry.owned_by_table_id = new_entry->table_id;
    seq_entry.owned_by_col_id = col.col_id;

    col.nullable = false;
    if (spec.is_identity) {
      col.identity_seq_id = seq_entry.seq_id;
      col.default_expr_sql.reset();
      col.default_seq_refs.clear();
    } else {
      // `SERIAL` / `BIGSERIAL` / `SMALLSERIAL`: synthesize canonical
      // `nextval('<quoted_schema>.<quoted_seq>')` default with proper SQL
      // identifier double-quoting and single-quote escaping so mixed-case,
      // dotted, or apostrophe table/column names round-trip cleanly.
      const std::string qualified_seq =
          catalog_detail::QuoteSqlIdent(seq_entry.schema_name) + "." +
          catalog_detail::QuoteSqlIdent(seq_entry.seq_name);
      col.default_expr_sql =
          "nextval('" + catalog_detail::EscapeSqlSingleQuotes(qualified_seq) +
          "')";
      col.default_seq_refs = {DefaultSequenceRef{
          seq_entry.seq_id,
          seq_entry.schema_name,
          seq_entry.seq_name,
      }};
    }

    out_sequences->push_back(std::move(seq_entry));
  }

  // 3. Materialize `CREATE TABLE ... FOREIGN KEY` constraints onto `new_entry`,
  //    resolving both external parent tables and self-references (`table_id`).
  for (const CreateTableForeignKeySpec& fk_spec : req.foreign_keys) {
    std::vector<uint32_t> child_col_ids;
    child_col_ids.reserve(fk_spec.col_names.size());
    for (const std::string& cn : fk_spec.col_names) {
      const auto cidx = new_entry->FindColumnIndex(cn);
      if (!cidx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(*new_entry, *cidx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + cn + "\" referenced in foreign key does not exist");
      }
      child_col_ids.push_back(new_entry->columns[*cidx].col_id);
    }

    const std::string_view ref_schema =
        catalog_detail::NormalizeSchema(fk_spec.ref_schema);
    const bool is_self = (ref_schema == new_entry->schema_name &&
                          fk_spec.ref_table == new_entry->table_name);
    const TableCatalogEntry* parent_ptr = nullptr;
    std::shared_ptr<const TableCatalogEntry> parent_holder;
    if (is_self) {
      parent_ptr = new_entry;
    } else {
      parent_holder =
          ResolveTableByNameLocked(ref_schema, fk_spec.ref_table, overlay);
      if (parent_holder == nullptr) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "relation \"" + fk_spec.ref_table + "\" does not exist");
      }
      parent_ptr = parent_holder.get();
    }

    std::vector<uint32_t> ref_col_ids;
    ref_col_ids.reserve(fk_spec.ref_col_names.size());
    for (const std::string& rcn : fk_spec.ref_col_names) {
      const auto ridx = parent_ptr->FindColumnIndex(rcn);
      if (!ridx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(*parent_ptr, *ridx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + rcn + "\" referenced in foreign key does not exist");
      }
      ref_col_ids.push_back(parent_ptr->columns[*ridx].col_id);
    }

    if (!HasCoveringUniqueKey(*parent_ptr, ref_col_ids)) {
      return Status::Error(
          SqlState::INVALID_FOREIGN_KEY,
          "there is no unique constraint matching given keys for referenced "
          "table \"" +
              parent_ptr->table_name + "\"");
    }

    std::string fk_name = fk_spec.constraint_name;
    if (fk_name.empty()) {
      std::string base = new_entry->table_name;
      for (const std::string& cn : fk_spec.col_names) {
        base += "_" + cn;
      }
      base += "_fkey";
      fk_name = base;
      for (uint32_t suffix = 1; reserved_names.contains(fk_name); ++suffix) {
        fk_name = base + std::to_string(suffix);
      }
    } else if (reserved_names.contains(fk_name)) {
      return Status::Errorf(
          SqlState::DUPLICATE_OBJECT,
          "constraint \"{}\" for relation \"{}\" already exists", fk_name,
          new_entry->table_name);
    }
    reserved_names.insert(fk_name);

    ForeignKeyConstraintDef fk_def;
    fk_def.fk_id = new_entry->next_fk_id++;
    fk_def.name = std::move(fk_name);
    fk_def.col_ids = std::move(child_col_ids);
    fk_def.ref_table_id = parent_ptr->table_id;
    fk_def.ref_col_ids = std::move(ref_col_ids);
    fk_def.on_delete = fk_spec.on_delete;
    fk_def.on_update = fk_spec.on_update;
    new_entry->foreign_keys.push_back(std::move(fk_def));
  }

  return Status::Ok();
}

// =============================================================================
// Standalone Sequence DDL (`IDLE` Auto-Commit)
// =============================================================================

Result<SequenceCatalogEntry> Catalog::CreateSequence(
    const CreateSequenceRequest& req) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateSequence called with null RocksEngine");
  }

  SequenceCatalogEntry new_entry;
  if (Status st = catalog_detail::BuildValidatedSequenceEntry(req, &new_entry);
      !st.ok()) {
    return st;
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  if (req.require_schema_exists &&
      !ResolveSchemaByNameLocked(new_entry.schema_name, /*overlay=*/nullptr)
           .has_value()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + new_entry.schema_name + "\" does not exist");
  }

  if (const auto existing = ResolveSequenceByNameLocked(
          new_entry.schema_name, new_entry.seq_name, /*overlay=*/nullptr);
      existing.has_value()) {
    if (req.if_not_exists) {
      return *existing;
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.seq_name + "\" already exists");
  }

  if (RelationNameExistsLocked(new_entry.schema_name, new_entry.seq_name,
                               /*overlay=*/nullptr)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.seq_name + "\" already exists");
  }

  // Resolve optional `OWNED BY tbl.col` target within the same schema.
  if (!req.owned_by_table.empty()) {
    const std::string_view own_schema =
        catalog_detail::NormalizeSchema(req.owned_by_schema);
    if (own_schema != new_entry.schema_name) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "sequence must have same schema as table it is linked to");
    }
    const auto tbl =
        ResolveTableByNameLocked(own_schema, req.owned_by_table, nullptr);
    if (!tbl) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "relation \"" + req.owned_by_table + "\" does not exist");
    }
    const auto col_idx = tbl->FindColumnIndex(req.owned_by_col);
    if (!col_idx.has_value() ||
        catalog_detail::IsHiddenRowIdColumn(*tbl, *col_idx)) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + req.owned_by_col + "\" of relation \"" +
              req.owned_by_table + "\" does not exist");
    }
    new_entry.owned_by_table_id = tbl->table_id;
    new_entry.owned_by_col_id = tbl->columns[*col_idx].col_id;
  }

  if (next_seq_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateSequence exhausted uint32_t sequence IDs");
  }

  const uint32_t assigned_id = next_seq_id_;
  new_entry.seq_id = assigned_id;

  auto def_json = catalog_detail::SerializeSequenceProto(new_entry);
  if (!def_json.ok()) {
    return def_json.status();
  }
  auto val_json = catalog_detail::SerializeSequenceValueProto(
      new_entry.start_value, /*is_called=*/false);
  if (!val_json.ok()) {
    return val_json.status();
  }

  {
    std::lock_guard<std::mutex> persist_lock(meta_seq_persist_mu_);
    const uint32_t next_sid_to_persist =
        ComputeMonotonicNextSeqIdToPersist(assigned_id + 1);

    StorageWriteBatch batch = engine_->NewWriteBatch();
    batch.PutMeta(catalog_detail::SeqDefMetaKey(assigned_id), def_json.value());
    batch.PutMeta(catalog_detail::SeqValMetaKey(assigned_id), val_json.value());
    batch.PutMeta(kNextSeqIdKey, std::to_string(next_sid_to_persist));

    if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
      return st;
    }
  }

  next_seq_id_ = assigned_id + 1;
  sequences_by_id_.emplace(assigned_id, new_entry);
  sequences_by_name_.emplace(
      SchemaObjectKey{new_entry.schema_name, new_entry.seq_name}, assigned_id);
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    seq_runtime_.emplace(
        assigned_id,
        std::make_shared<SequenceRuntimeSlot>(
            new_entry,
            SequenceRuntimeState{new_entry.start_value, /*is_called=*/false,
                                 new_entry.start_value,
                                 /*persisted_is_called=*/false}));
  }

  ddl_epoch_.fetch_add(1, std::memory_order_release);
  return new_entry;
}

Status Catalog::AlterSequence(const AlterSequenceRequest& req) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::AlterSequence called with null RocksEngine");
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto existing =
      ResolveSequenceByNameLocked(norm_schema, req.seq_name, nullptr);
  if (!existing.has_value()) {
    if (req.if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence \"" + req.seq_name + "\" does not exist");
  }

  SequenceCatalogEntry updated = *existing;

  if (req.has_owned_by) {
    if (IsIdentitySequenceLocked(*existing, nullptr)) {
      return Status::Error(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot change ownership of identity sequence \"" +
              existing->seq_name + "\"");
    }
    if (req.owned_by_none) {
      updated.owned_by_table_id = 0;
      updated.owned_by_col_id = 0;
    } else {
      const std::string_view own_schema =
          catalog_detail::NormalizeSchema(req.owned_by_schema);
      if (own_schema != existing->schema_name) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "sequence must have same schema as table it is linked to");
      }
      const auto tbl =
          ResolveTableByNameLocked(own_schema, req.owned_by_table, nullptr);
      if (!tbl) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "relation \"" + req.owned_by_table + "\" does not exist");
      }
      const auto col_idx = tbl->FindColumnIndex(req.owned_by_col);
      if (!col_idx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(*tbl, *col_idx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + req.owned_by_col + "\" of relation \"" +
                req.owned_by_table + "\" does not exist");
      }
      updated.owned_by_table_id = tbl->table_id;
      updated.owned_by_col_id = tbl->columns[*col_idx].col_id;
    }
  }

  // Acquire `seq_mu_` -> `slot->mu` (strict lock hierarchy:
  // `cache_mu_ -> seq_mu_ -> slot->mu`) to inspect live runtime state and
  // synchronize `cf_meta` persistence atomically against concurrent
  // lock-free-catalog `NextVal()` / `SetVal()` callers.
  std::shared_ptr<SequenceRuntimeSlot> slot;
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    auto& entry_slot = seq_runtime_[existing->seq_id];
    if (!entry_slot) {
      entry_slot = std::make_shared<SequenceRuntimeSlot>(
          *existing,
          SequenceRuntimeState{existing->start_value, /*is_called=*/false,
                               existing->start_value,
                               /*persisted_is_called=*/false});
    }
    slot = entry_slot;
  }

  std::lock_guard<std::mutex> slot_lock(slot->mu);
  SequenceRuntimeState& rt = slot->rt;

  SequenceCatalogEntry validated;
  int64_t new_val = rt.cur_val;
  bool new_is_called = rt.is_called;
  if (Status st = catalog_detail::ApplyAlterSequenceOptions(
          updated, req, rt.cur_val, rt.is_called, &validated, &new_val,
          &new_is_called);
      !st.ok()) {
    return st;
  }

  auto def_json = catalog_detail::SerializeSequenceProto(validated);
  if (!def_json.ok()) {
    return def_json.status();
  }

  StorageWriteBatch batch = engine_->NewWriteBatch();
  batch.PutMeta(catalog_detail::SeqDefMetaKey(validated.seq_id),
                def_json.value());

  const bool direction_flipped =
      (updated.increment > 0) != (validated.increment > 0);
  const bool flush_val =
      req.has_restart || direction_flipped ||
      rt.persisted_hwm < validated.min_value ||
      rt.persisted_hwm > validated.max_value;

  if (flush_val) {
    auto val_json =
        catalog_detail::SerializeSequenceValueProto(new_val, new_is_called);
    if (!val_json.ok()) {
      return val_json.status();
    }
    batch.PutMeta(catalog_detail::SeqValMetaKey(validated.seq_id),
                  val_json.value());
  }

  if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
    return st;
  }

  sequences_by_id_[validated.seq_id] = validated;
  slot->def = validated;
  if (flush_val) {
    rt.cur_val = new_val;
    rt.is_called = new_is_called;
    rt.persisted_hwm = new_val;
    rt.persisted_is_called = new_is_called;
  }

  ddl_epoch_.fetch_add(1, std::memory_order_release);
  return Status::Ok();
}

Status Catalog::DropSequence(std::string_view schema, std::string_view seq_name,
                             bool if_exists) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropSequence called with null RocksEngine");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);

  const auto existing =
      ResolveSequenceByNameLocked(norm_schema, seq_name, nullptr);
  if (!existing.has_value()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence \"" + std::string(seq_name) + "\" does not exist");
  }

  if (existing->owned_by_table_id != 0) {
    return Status::Error(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot drop sequence \"" + existing->seq_name +
            "\" because another object depends on it");
  }

  // Lock `slot->mu` across the `cf_meta` delete and mark `slot->dropped = true`
  // on success so any concurrent lock-free-catalog `NextVal()` / `SetVal()`
  // holding this `shared_ptr<SequenceRuntimeSlot>` cannot resurrect
  // `seq_val:<sid>` after `DropSequence` deletes it.
  std::shared_ptr<SequenceRuntimeSlot> slot;
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    if (const auto it = seq_runtime_.find(existing->seq_id);
        it != seq_runtime_.end()) {
      slot = it->second;
    }
  }
  std::unique_lock<std::mutex> slot_lock;
  if (slot) {
    slot_lock = std::unique_lock<std::mutex>(slot->mu);
  }

  StorageWriteBatch batch = engine_->NewWriteBatch();
  batch.DeleteMeta(catalog_detail::SeqDefMetaKey(existing->seq_id));
  batch.DeleteMeta(catalog_detail::SeqValMetaKey(existing->seq_id));
  if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
    return st;
  }

  if (slot) {
    slot->dropped = true;
    slot_lock.unlock();
  }
  sequences_by_name_.erase(
      SchemaObjectKey{existing->schema_name, existing->seq_name});
  sequences_by_id_.erase(existing->seq_id);
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    seq_runtime_.erase(existing->seq_id);
  }
  ddl_epoch_.fetch_add(1, std::memory_order_release);
  return Status::Ok();
}

// =============================================================================
// Transactional Sequence DDL (`TxnCatalogOverlay`)
// =============================================================================

Result<SequenceCatalogEntry> Catalog::CreateSequenceInTxn(
    const CreateSequenceRequest& req, uint64_t txn_id, size_t savepoint_depth) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateSequenceInTxn called with null RocksEngine");
  }

  SequenceCatalogEntry new_entry;
  if (Status st = catalog_detail::BuildValidatedSequenceEntry(req, &new_entry);
      !st.ok()) {
    return st;
  }

  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  if (!ResolveSchemaByNameLocked(new_entry.schema_name, existing_ov)
           .has_value()) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + new_entry.schema_name + "\" does not exist");
  }

  if (const auto existing = ResolveSequenceByNameLocked(
          new_entry.schema_name, new_entry.seq_name, existing_ov);
      existing.has_value()) {
    if (req.if_not_exists) {
      return *existing;
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.seq_name + "\" already exists");
  }

  if (RelationNameExistsLocked(new_entry.schema_name, new_entry.seq_name,
                               existing_ov)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.seq_name + "\" already exists");
  }

  if (!req.owned_by_table.empty()) {
    const std::string_view own_schema =
        catalog_detail::NormalizeSchema(req.owned_by_schema);
    if (own_schema != new_entry.schema_name) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "sequence must have same schema as table it is linked to");
    }
    const auto tbl =
        ResolveTableByNameLocked(own_schema, req.owned_by_table, existing_ov);
    if (!tbl) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "relation \"" + req.owned_by_table + "\" does not exist");
    }
    const auto col_idx = tbl->FindColumnIndex(req.owned_by_col);
    if (!col_idx.has_value() ||
        catalog_detail::IsHiddenRowIdColumn(*tbl, *col_idx)) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + req.owned_by_col + "\" of relation \"" +
              req.owned_by_table + "\" does not exist");
    }
    new_entry.owned_by_table_id = tbl->table_id;
    new_entry.owned_by_col_id = tbl->columns[*col_idx].col_id;
  }

  if (next_seq_id_ == std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::CreateSequenceInTxn exhausted uint32_t sequence IDs");
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  const uint32_t assigned_id = next_seq_id_;
  new_entry.seq_id = assigned_id;
  if (auto check_json = catalog_detail::SerializeSequenceProto(new_entry);
      !check_json.ok()) {
    return check_json.status();
  }

  next_seq_id_ = assigned_id + 1;
  ov->min_next_seq_id = std::max(ov->min_next_seq_id, next_seq_id_);

  auto& st = ov->state;
  st.upserted_sequences[assigned_id] = new_entry;
  st.seq_name_overrides[SchemaObjectKey{new_entry.schema_name,
                                        new_entry.seq_name}] = assigned_id;
  st.created_seq_ids.insert(assigned_id);
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    st.staged_seq_runtime[assigned_id] = SequenceRuntimeState{
        new_entry.start_value, /*is_called=*/false, new_entry.start_value,
        /*persisted_is_called=*/false};
  }

  return new_entry;
}

Status Catalog::AlterSequenceInTxn(const AlterSequenceRequest& req,
                                   uint64_t txn_id, size_t savepoint_depth) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::AlterSequenceInTxn called with null RocksEngine");
  }

  const std::string_view norm_schema =
      catalog_detail::NormalizeSchema(req.schema_name);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  const auto existing =
      ResolveSequenceByNameLocked(norm_schema, req.seq_name, existing_ov);
  if (!existing.has_value()) {
    if (req.if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence \"" + req.seq_name + "\" does not exist");
  }

  SequenceCatalogEntry updated = *existing;
  if (req.has_owned_by) {
    if (IsIdentitySequenceLocked(*existing, existing_ov)) {
      return Status::Error(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot change ownership of identity sequence \"" +
              existing->seq_name + "\"");
    }
    if (req.owned_by_none) {
      updated.owned_by_table_id = 0;
      updated.owned_by_col_id = 0;
    } else {
      const std::string_view own_schema =
          catalog_detail::NormalizeSchema(req.owned_by_schema);
      if (own_schema != existing->schema_name) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "sequence must have same schema as table it is linked to");
      }
      const auto tbl =
          ResolveTableByNameLocked(own_schema, req.owned_by_table, existing_ov);
      if (!tbl) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "relation \"" + req.owned_by_table + "\" does not exist");
      }
      const auto col_idx = tbl->FindColumnIndex(req.owned_by_col);
      if (!col_idx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(*tbl, *col_idx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + req.owned_by_col + "\" of relation \"" +
                req.owned_by_table + "\" does not exist");
      }
      updated.owned_by_table_id = tbl->table_id;
      updated.owned_by_col_id = tbl->columns[*col_idx].col_id;
    }
  }

  // Read current runtime value from overlay if already staged, else from
  // committed `seq_runtime_`. Staging BOTH metadata and any `RESTART` inside
  // `ov->state` ensures `ROLLBACK` / `ROLLBACK TO SAVEPOINT` unwinds both
  // cleanly without ever leaving out-of-bounds committed runtime state.
  int64_t base_cur_val = existing->start_value;
  bool base_is_called = false;
  {
    std::shared_ptr<SequenceRuntimeSlot> live_slot;
    bool from_overlay = false;
    {
      std::lock_guard<std::mutex> seq_lock(seq_mu_);
      if (existing_ov != nullptr) {
        if (const auto rt_it =
                existing_ov->state.staged_seq_runtime.find(existing->seq_id);
            rt_it != existing_ov->state.staged_seq_runtime.end()) {
          base_cur_val = rt_it->second.cur_val;
          base_is_called = rt_it->second.is_called;
          from_overlay = true;
        }
      }
      if (!from_overlay) {
        if (const auto git = seq_runtime_.find(existing->seq_id);
            git != seq_runtime_.end()) {
          live_slot = git->second;
        }
      }
    }
    if (!from_overlay && live_slot) {
      std::lock_guard<std::mutex> slot_lock(live_slot->mu);
      base_cur_val = live_slot->rt.cur_val;
      base_is_called = live_slot->rt.is_called;
    }
  }

  SequenceCatalogEntry validated;
  int64_t new_val = base_cur_val;
  bool new_is_called = base_is_called;
  if (Status st = catalog_detail::ApplyAlterSequenceOptions(
          updated, req, base_cur_val, base_is_called, &validated, &new_val,
          &new_is_called);
      !st.ok()) {
    return st;
  }

  if (auto check_json = catalog_detail::SerializeSequenceProto(validated);
      !check_json.ok()) {
    return check_json.status();
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  auto& st = ov->state;
  st.upserted_sequences[validated.seq_id] = validated;
  st.seq_name_overrides[SchemaObjectKey{validated.schema_name,
                                        validated.seq_name}] = validated.seq_id;
  // Stage runtime counter state ONLY when `RESTART` was requested or this
  // sequence was already created/restarted in this transaction's overlay.
  // Plain metadata `ALTER SEQUENCE` (e.g. `MAXVALUE`/`INCREMENT` without
  // `RESTART`) leaves committed `seq_runtime_` authoritative so `nextval` /
  // `setval` stay non-transactional and concurrent dynamic `nextval(col)`
  // advances are never rewound on `COMMIT`.
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    if (req.has_restart || st.staged_seq_runtime.contains(validated.seq_id)) {
      st.staged_seq_runtime[validated.seq_id] = SequenceRuntimeState{
          new_val, new_is_called, new_val, new_is_called};
    }
  }

  return Status::Ok();
}

Status Catalog::DropSequenceInTxn(std::string_view schema,
                                  std::string_view seq_name, bool if_exists,
                                  uint64_t txn_id, size_t savepoint_depth) {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog::DropSequenceInTxn called with null RocksEngine");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::unique_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* existing_ov = FindOverlayLocked(txn_id);

  const auto existing =
      ResolveSequenceByNameLocked(norm_schema, seq_name, existing_ov);
  if (!existing.has_value()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence \"" + std::string(seq_name) + "\" does not exist");
  }

  if (existing->owned_by_table_id != 0) {
    return Status::Error(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot drop sequence \"" + existing->seq_name +
            "\" because another object depends on it");
  }

  auto ov_res = EnsureTxnOverlayLocked(txn_id, savepoint_depth);
  if (!ov_res.ok()) {
    return ov_res.status();
  }
  TxnCatalogOverlay* ov = ov_res.value();

  auto& st = ov->state;
  st.deleted_seq_ids.insert(existing->seq_id);
  st.upserted_sequences.erase(existing->seq_id);
  st.seq_name_overrides[SchemaObjectKey{existing->schema_name,
                                        existing->seq_name}] = std::nullopt;
  {
    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    st.staged_seq_runtime.erase(existing->seq_id);
  }
  return Status::Ok();
}

// =============================================================================
// Sequence Lookups & Runtime `NextVal` / `SetVal`
// =============================================================================

Result<SequenceCatalogEntry> Catalog::GetSequence(
    std::string_view schema, std::string_view seq_name) const {
  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  const auto resolved =
      ResolveSequenceByNameLocked(norm_schema, seq_name, viewer_ov);
  if (!resolved.has_value()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + std::string(seq_name) + "\" does not exist");
  }
  return *resolved;
}

Result<SequenceCatalogEntry> Catalog::GetSequenceById(uint32_t seq_id) const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  const auto resolved = ResolveSequenceByIdLocked(seq_id, viewer_ov);
  if (!resolved.has_value()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence with id " + std::to_string(seq_id) + " does not exist");
  }
  return *resolved;
}

std::vector<SequenceCatalogEntry> Catalog::ListSequences() const {
  std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
  const TxnCatalogOverlay* viewer_ov =
      FindOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

  std::vector<SequenceCatalogEntry> out;
  if (viewer_ov == nullptr) {
    out.reserve(sequences_by_id_.size());
    for (const auto& [sid, entry] : sequences_by_id_) {
      (void)sid;
      out.push_back(entry);
    }
  } else {
    const auto& st = viewer_ov->state;
    out.reserve(sequences_by_id_.size() + st.upserted_sequences.size());
    for (const auto& [sid, entry] : sequences_by_id_) {
      if (st.deleted_seq_ids.contains(sid)) {
        continue;
      }
      if (const auto up_it = st.upserted_sequences.find(sid);
          up_it != st.upserted_sequences.end()) {
        out.push_back(up_it->second);
      } else {
        out.push_back(entry);
      }
    }
    for (const auto& [sid, entry] : st.upserted_sequences) {
      if (st.deleted_seq_ids.contains(sid)) {
        continue;
      }
      if (sequences_by_id_.find(sid) == sequences_by_id_.end()) {
        out.push_back(entry);
      }
    }
  }

  std::sort(out.begin(), out.end(),
            [](const SequenceCatalogEntry& a, const SequenceCatalogEntry& b) {
              return a.seq_id < b.seq_id;
            });
  return out;
}

std::vector<SequenceCatalogEntry> Catalog::ListOwnedSequences(
    uint32_t table_id) const {
  std::vector<SequenceCatalogEntry> all = ListSequences();
  std::erase_if(all, [&](const SequenceCatalogEntry& seq) {
    return seq.owned_by_table_id != table_id;
  });
  return all;
}

Result<int64_t> Catalog::NextVal(uint32_t seq_id) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::NextVal called with null RocksEngine");
  }

  // Lock order: `cache_mu_` (shared) -> `seq_mu_` (leaf).
  std::shared_ptr<SequenceRuntimeSlot> slot;
  {
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    TxnCatalogOverlay* viewer_ov =
        FindMutableOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

    const auto resolved = ResolveSequenceByIdLocked(seq_id, viewer_ov);
    if (!resolved.has_value()) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "sequence with id " + std::to_string(seq_id) + " does not exist");
    }
    const SequenceCatalogEntry& entry = *resolved;

    std::lock_guard<std::mutex> seq_lock(seq_mu_);

    // If this transaction created or altered `seq_id` inside its own
    // uncommitted overlay, advance the staged overlay runtime strictly in
    // memory (zero disk I/O until `COMMIT`).
    if (viewer_ov != nullptr) {
      auto& st = viewer_ov->state;
      if (const auto rt_it = st.staged_seq_runtime.find(seq_id);
          rt_it != st.staged_seq_runtime.end()) {
        auto step = ComputeNextSequenceValue(entry, rt_it->second.cur_val,
                                             rt_it->second.is_called);
        if (!step.ok()) {
          return step.status();
        }
        rt_it->second.cur_val = step.value().first;
        rt_it->second.is_called = true;
        rt_it->second.persisted_hwm = step.value().first;
        rt_it->second.persisted_is_called = true;
        return step.value().first;
      }
    }

    auto& entry_slot = seq_runtime_[seq_id];
    if (!entry_slot) {
      entry_slot = std::make_shared<SequenceRuntimeSlot>(
          entry, SequenceRuntimeState{entry.start_value, /*is_called=*/false,
                                      entry.start_value,
                                      /*persisted_is_called=*/false});
    }
    slot = entry_slot;
  }

  // Wait for any in-flight transactional `ALTER/DROP SEQUENCE` barrier on this
  // slot, then advance committed sequence and run chunk rollover WAL fsync
  // strictly under per-sequence `slot->mu` with ZERO lock on `cache_mu_` or
  // `seq_mu_`, using authoritative `slot->def` so concurrent DDL can never
  // produce out-of-bounds persisted values or key resurrection.
  std::unique_lock<std::mutex> slot_lock(slot->mu);
  while (slot->pending_ddl_barriers > 0) {
    slot_lock.unlock();
    {
      ScopedBlockingWait blocking_wait;
      slot_lock.lock();
      slot->ddl_cv.wait(slot_lock, [&]() {
        return slot->pending_ddl_barriers == 0;
      });
      slot_lock.unlock();
    }
    slot_lock.lock();
  }
  if (slot->dropped) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence with id " + std::to_string(seq_id) + " does not exist");
  }

  const SequenceCatalogEntry& entry = slot->def;
  SequenceRuntimeState& rt = slot->rt;

  auto step = ComputeNextSequenceValue(entry, rt.cur_val, rt.is_called);
  if (!step.ok()) {
    return step.status();
  }
  const int64_t next_val = step.value().first;
  const bool wrapped = step.value().second;

  const bool needs_flush =
      !rt.persisted_is_called || wrapped ||
      (entry.increment > 0 && next_val > rt.persisted_hwm) ||
      (entry.increment < 0 && next_val < rt.persisted_hwm);
  if (needs_flush) {
    const int64_t new_hwm = ComputeSequenceChunkHwm(entry, next_val);
    auto val_json =
        catalog_detail::SerializeSequenceValueProto(new_hwm, /*is_called=*/true);
    if (!val_json.ok()) {
      return val_json.status();
    }

    StorageWriteBatch batch = engine_->NewWriteBatch();
    batch.PutMeta(catalog_detail::SeqValMetaKey(seq_id), val_json.value());
    if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
      return st;
    }

    rt.persisted_hwm = new_hwm;
    rt.persisted_is_called = true;
  }

  rt.cur_val = next_val;
  rt.is_called = true;
  return next_val;
}

Status Catalog::SetVal(uint32_t seq_id, int64_t val, bool is_called) {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog::SetVal called with null RocksEngine");
  }

  std::shared_ptr<SequenceRuntimeSlot> slot;
  {
    std::shared_lock<std::shared_mutex> cache_lock(cache_mu_);
    TxnCatalogOverlay* viewer_ov =
        FindMutableOverlayLocked(ScopedCatalogTxnView::CurrentTxnId());

    const auto resolved = ResolveSequenceByIdLocked(seq_id, viewer_ov);
    if (!resolved.has_value()) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "sequence with id " + std::to_string(seq_id) + " does not exist");
    }
    const SequenceCatalogEntry& entry = *resolved;

    std::lock_guard<std::mutex> seq_lock(seq_mu_);
    if (viewer_ov != nullptr) {
      auto& st = viewer_ov->state;
      if (const auto rt_it = st.staged_seq_runtime.find(seq_id);
          rt_it != st.staged_seq_runtime.end()) {
        if (val < entry.min_value || val > entry.max_value) {
          return Status::Errorf(
              SqlState::NUMERIC_OUT_OF_RANGE,
              "setval: value {} is out of bounds for sequence \"{}\" ({}..{})",
              val, entry.seq_name, entry.min_value, entry.max_value);
        }
        rt_it->second = SequenceRuntimeState{val, is_called, val, is_called};
        return Status::Ok();
      }
    }

    auto& entry_slot = seq_runtime_[seq_id];
    if (!entry_slot) {
      entry_slot = std::make_shared<SequenceRuntimeSlot>(
          entry, SequenceRuntimeState{entry.start_value, /*is_called=*/false,
                                      entry.start_value,
                                      /*persisted_is_called=*/false});
    }
    slot = entry_slot;
  }

  // Wait for any in-flight transactional `ALTER/DROP SEQUENCE` barrier on this
  // slot, then validate bounds against authoritative `slot->def` and persist
  // `seq_val` strictly under per-sequence `slot->mu` outside `cache_mu_` and
  // `seq_mu_`.
  std::unique_lock<std::mutex> slot_lock(slot->mu);
  while (slot->pending_ddl_barriers > 0) {
    slot_lock.unlock();
    {
      ScopedBlockingWait blocking_wait;
      slot_lock.lock();
      slot->ddl_cv.wait(slot_lock, [&]() {
        return slot->pending_ddl_barriers == 0;
      });
      slot_lock.unlock();
    }
    slot_lock.lock();
  }
  if (slot->dropped) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "sequence with id " + std::to_string(seq_id) + " does not exist");
  }

  const SequenceCatalogEntry& entry = slot->def;
  if (val < entry.min_value || val > entry.max_value) {
    return Status::Errorf(
        SqlState::NUMERIC_OUT_OF_RANGE,
        "setval: value {} is out of bounds for sequence \"{}\" ({}..{})", val,
        entry.seq_name, entry.min_value, entry.max_value);
  }

  auto val_json = catalog_detail::SerializeSequenceValueProto(val, is_called);
  if (!val_json.ok()) {
    return val_json.status();
  }

  StorageWriteBatch batch = engine_->NewWriteBatch();
  batch.PutMeta(catalog_detail::SeqValMetaKey(seq_id), val_json.value());
  if (Status st = engine_->WriteBatch(&batch, sync_wal_); !st.ok()) {
    return st;
  }

  slot->rt = SequenceRuntimeState{val, is_called, val, is_called};
  return Status::Ok();
}

}  // namespace rocksql
