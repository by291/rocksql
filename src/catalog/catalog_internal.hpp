#pragma once

// =============================================================================
// catalog/catalog_internal.hpp — Private Catalog DDL & Validation Helpers
// =============================================================================
//
// Declares internal helpers shared strictly across the catalog implementation
// translation units in `src/catalog/`:
//   - `catalog.cpp`             (metadata loading, standalone DDL, lookups,
//                                table stats, and `_rowid` sequence allocation)
//   - `catalog_txn_overlay.cpp` (`ScopedCatalogTxnView`, deferred physical
//                                drop GC, and multi-transaction DDL overlays)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/catalog/catalog.hpp` or any
//   file outside `src/catalog/`. External modules depend solely on the public
//   API in `catalog/catalog.hpp`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"

namespace rocksql {
class TxnIterator;
}  // namespace rocksql

namespace rocksql::catalog_detail {

// -----------------------------------------------------------------------------
// Schema Normalization & `cf_meta` Key Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] inline std::string_view NormalizeSchema(
    std::string_view schema) noexcept {
  return schema.empty() ? std::string_view{Catalog::kDefaultSchema} : schema;
}

[[nodiscard]] inline std::string TableMetaKey(uint32_t table_id) {
  return std::string(Catalog::kTableKeyPrefix) + std::to_string(table_id);
}

[[nodiscard]] inline std::string RowIdSeqMetaKey(uint32_t table_id) {
  return std::string(Catalog::kRowIdSeqKeyPrefix) + std::to_string(table_id);
}

[[nodiscard]] inline std::string StatsMetaKey(uint32_t table_id) {
  return std::string(Catalog::kStatsKeyPrefix) + std::to_string(table_id);
}

[[nodiscard]] inline std::string SeqDefMetaKey(uint32_t seq_id) {
  return std::string(Catalog::kSeqDefKeyPrefix) + std::to_string(seq_id);
}

[[nodiscard]] inline std::string SeqValMetaKey(uint32_t seq_id) {
  return std::string(Catalog::kSeqValKeyPrefix) + std::to_string(seq_id);
}

[[nodiscard]] inline std::string SchemaMetaKey(uint32_t schema_id) {
  return std::string(Catalog::kSchemaKeyPrefix) + std::to_string(schema_id);
}

[[nodiscard]] inline std::string ViewMetaKey(uint32_t view_id) {
  return std::string(Catalog::kViewKeyPrefix) + std::to_string(view_id);
}

[[nodiscard]] inline std::string TypeMetaKey(uint32_t type_id) {
  return std::string(Catalog::kTypeKeyPrefix) + std::to_string(type_id);
}

// Formats a PostgreSQL SQL identifier with double-quoting when needed (`"` ->
// `""`), and escapes single quotes (`'` -> `''`) for SQL string literals.
// Shared between `catalog_sequence.cpp` (`SERIAL` default synthesis) and
// `catalog_schema_view.cpp` (`ALTER SCHEMA RENAME` `SERIAL` default rewriting).
[[nodiscard]] std::string QuoteSqlIdent(std::string_view ident);
[[nodiscard]] std::string EscapeSqlSingleQuotes(std::string_view text);

// Validates and normalizes `req` into a `SequenceCatalogEntry` (with `seq_id =
// 0` and ownership fields `0` until resolved under `cache_mu_`). Enforces
// PostgreSQL `INT4`/`INT8` default bounds, `increment != 0`, `min < max`,
// `min <= start <= max`, and `cache_size >= 1` (`22023` on violation).
[[nodiscard]] Status BuildValidatedSequenceEntry(
    const CreateSequenceRequest& req, SequenceCatalogEntry* out_entry);

// Validates an existing or altered `SequenceCatalogEntry` invariants (`22023`).
[[nodiscard]] Status ValidateSequenceEntry(const SequenceCatalogEntry& entry);

// Applies `req` onto a copy of `base` (updating bounds/type/defaults/cycle/
// cache), validates invariants, and validates the resulting `(cur_val,
// is_called)` against `[min_value, max_value]` (returning `22023` if tightening
// bounds leaves `cur_val` out of range without a valid `RESTART`).
[[nodiscard]] Status ApplyAlterSequenceOptions(
    const SequenceCatalogEntry& base, const AlterSequenceRequest& req,
    int64_t cur_val, bool is_called, SequenceCatalogEntry* out_entry,
    int64_t* out_new_val, bool* out_new_is_called);

// -----------------------------------------------------------------------------
// DDL Validation, Range Computation & Index Backfill Helpers
// -----------------------------------------------------------------------------

// Validates basic syntax preconditions shared by `CreateIndex` and
// `CreateIndexInTxn`.
[[nodiscard]] inline Status ValidateCreateIndexRequest(
    const CreateIndexRequest& req) {
  if (req.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "index name cannot be empty");
  }
  if (req.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "table name cannot be empty");
  }
  if (req.key_columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "index \"" + req.index_name + "\" must specify at least one column");
  }
  return Status::Ok();
}

// Validates index key column indices against `table` (bounds, hidden `_rowid`
// exclusion, and duplicate-column rejection).
[[nodiscard]] Status ValidateIndexKeyColumns(
    const TableCatalogEntry& table, std::string_view index_name,
    const std::vector<IndexColumnDef>& key_columns);

// Computes the exclusive upper bound for `prefix`, returning `INTERNAL_ERROR`
// if `prefix` has no finite bytewise successor.
[[nodiscard]] Result<std::string> ComputePrefixUpper(std::string_view prefix,
                                                     std::string_view context);

// Appends `[table_prefix, table_upper)` and `[index_prefix, index_upper)` for
// every attached index of `table` into `out_ranges`.
[[nodiscard]] Status AppendTableAndIndexDeleteRanges(
    uint32_t table_id, const TableCatalogEntry& table, std::string_view context,
    std::vector<std::pair<std::string, std::string>>* out_ranges);

// Iterates `iter` over live rows of `table`, enforces PostgreSQL `UNIQUE`
// non-NULL uniqueness (`23505`), encodes `(idx_key, idx_val)` pairs for
// `index_id`, and emits each entry to `emit`. Shared by `CreateIndex` and
// `CreateIndexInTxn`.
[[nodiscard]] Status CollectIndexBackfillEntries(
    const TableCatalogEntry& table, uint32_t index_id,
    const CreateIndexRequest& req, TxnIterator* iter,
    const std::function<Status(std::string, std::string)>& emit);

// Validates `req` and constructs the normalized `TableCatalogEntry` (with
// `table_id = 0` until assigned under `cache_mu_`).
[[nodiscard]] Status BuildValidatedTableEntry(const CreateTableRequest& req,
                                              TableCatalogEntry* out_entry);

}  // namespace rocksql::catalog_detail
