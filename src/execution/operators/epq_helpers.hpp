#pragma once

// =============================================================================
// execution/operators/epq_helpers.hpp — Shared Row-Lock Post-Check & EPQ Helpers
// =============================================================================
//
// Shared single-table EvalPlanQual (EPQ) re-read/re-evaluation and index key
// conflict-timestamp tracking helpers used across `PhysicalLockRows`,
// `PhysicalUpdate`, and `PhysicalDelete`.
// =============================================================================

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "plan/physical_expr.hpp"
#include "storage/toast_codec.hpp"

namespace rocksql {

class Transaction;

namespace detail {

enum class PostLockCheckAction : uint8_t {
  KEEP_ORIGINAL = 0,
  SKIP_ROW = 1,
  REFRESHED = 2,
};

struct PostLockCheckResult {
  PostLockCheckAction action = PostLockCheckAction::KEEP_ORIGINAL;
  uint64_t commit_ts = 0;
  std::vector<Value> fresh_row;
  // Raw `cf_data` encoded bytes of the refreshed row (populated strictly when
  // `action == REFRESHED`) so `PhysicalUpdate` / `PhysicalDelete` can extract
  // or preserve external TOAST pointers without an extra `cf_data` read.
  std::string fresh_raw_row;
};

struct EncodedIndexRecord {
  std::string key;
  std::string val;
  bool is_unique_non_null = false;
};

// Populates `out_types` (`table.columns[i].type`) and `out_col_indices`
// (`[0 .. table.columns.size() - 1]`) for full-row EPQ decoding.
void BuildFullTableSchemaTypes(const TableCatalogEntry& table,
                               std::vector<LogicalType>* out_types,
                               std::vector<uint32_t>* out_col_indices);

// Extracts primary-key column values from `row` into `*out_pk_vals` and
// returns `KeyCodec::EncodeTableLogicalKey(table.table_id, *out_pk_vals)`.
[[nodiscard]] std::string EncodePkFromRowValues(
    const TableCatalogEntry& table, std::span<const Value> row,
    std::vector<Value>* out_pk_vals);

// Encodes `(logical_key, encoded_val, is_unique_non_null)` for index `idx` on
// `row` given `pk_vals`.
[[nodiscard]] EncodedIndexRecord EncodeIndexRecordFromRow(
    uint32_t table_id, const IndexCatalogEntry& idx, std::span<const Value> row,
    std::span<const Value> pk_vals);

// Records `conflict_ts` via `Transaction::RecordReadCommittedConflictTs` for
// every secondary/unique index key derived from `row` so deleting or updating a
// concurrently modified index entry passes `TxnManager::Commit()` validation.
// When `inline_indexes` is non-empty, expression and partial (`WHERE`) indexes
// are evaluated via `EvalBtreeIndexRecord` against `user_schema_types`.
[[nodiscard]] Status RecordRowIndexConflictTs(
    const TableCatalogEntry& table, std::span<const Value> row,
    std::span<const Value> pk_vals, uint64_t conflict_ts, Transaction* txn,
    std::span<const CompiledInlineIndex> inline_indexes = {},
    std::span<const LogicalType> user_schema_types = {},
    const ExecContext* exec_ctx = nullptr);

// Initializes/resets `chunk` to a 1-row `DataChunk` holding `row`.
void PopulateOneRowChunk(std::span<const LogicalType> schema_types,
                         std::span<const Value> row, DataChunk* chunk);

// Evaluates all table `CHECK` constraints against `row_vals[0 .. user_cols-1]`
// following PostgreSQL SQL-standard semantics:
//   - Returns `Status::Ok()` immediately when `check_constraints` is empty.
//   - `TRUE` and SQL `NULL` (UNKNOWN) pass.
//   - Non-NULL `FALSE` returns SQLSTATE `23514` (`CHECK_VIOLATION`) naming both
//     the relation and the violated constraint.
[[nodiscard]] Status EvaluateCheckConstraints(
    const TableCatalogEntry& table,
    std::span<const PhysicalCheckConstraint> check_constraints,
    std::span<const LogicalType> user_schema_types,
    std::span<const Value> row_vals, const ExecContext* exec_ctx);

// Enforces the declarative partition bound on direct writes to a child
// partition (`table.IsPartitionChild()`), returning SQLSTATE `23514`
// (`CHECK_VIOLATION`) if the row does not match `table.partition_bound` (or
// for a `DEFAULT` partition, if any non-default sibling partition matches it).
// Returns `Status::Ok()` immediately for non-partitioned tables.
[[nodiscard]] Status EvaluatePartitionBoundConstraint(
    const TableCatalogEntry& table, std::span<const Value> row_vals,
    Catalog* catalog, Transaction* txn);

// Evaluates all `GENERATED ALWAYS AS (<expr>) STORED` columns in `gen_cols`
// against `row_vals[0 .. user_cols - 1]`, writing each computed value into
// `(*row_vals)[gc.col_idx]` strictly before `NOT NULL`, `CHECK`, PK/index
// encoding, and `RETURNING`.
[[nodiscard]] Status EvaluateGeneratedColumns(
    const TableCatalogEntry& table,
    std::span<const CompiledGeneratedCol> gen_cols,
    std::span<const LogicalType> user_schema_types,
    std::vector<Value>* row_vals, const ExecContext* exec_ctx);

// Executes the post-lock MVCC version check on `logical_key` after `txn`
// acquired its row lock:
//   - If `txn->HasLocalWrite(logical_key)` or `latest.commit_ts <= read_ts`:
//     returns `KEEP_ORIGINAL`.
//   - If `REPEATABLE_READ` and `latest.commit_ts > read_ts`: returns `40001`.
//   - If `READ_COMMITTED` and `latest.commit_ts > read_ts`:
//       * Tombstone -> `SKIP_ROW`.
//       * `!allow_single_table_epq` (join) -> `40001`.
//       * Otherwise decodes `fresh_row`, re-checks `epq_predicate` (if any) on
//         a 1-row `DataChunk`, and returns `SKIP_ROW` if false/NULL or
//         `REFRESHED` with `(commit_ts, fresh_row)` if surviving.
[[nodiscard]] Result<PostLockCheckResult> CheckPostLockRow(
    const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema_types,
    std::span<const uint32_t> all_col_indices, std::string_view logical_key,
    bool allow_single_table_epq, const PhysicalExpr* epq_predicate,
    Transaction* txn, const ExecContext* exec_ctx);

// Encodes `row_vals` for `table` with per-column TOAST decisions, staging any
// newly externalized `cf_blob` entries into `txn` via `BufferPut(..., INSERT)`
// and returning the compact `cf_data` payload. When `preserved` is non-empty,
// unmodified columns marked `use_raw == true` are copied verbatim with zero
// `cf_blob` reads or writes.
[[nodiscard]] Result<std::string> EncodeTableRowWithToastAndStageBlobs(
    const TableCatalogEntry& table, std::span<const Value> row_vals,
    Transaction* txn, std::span<const PreservedToastCell> preserved = {});

// Single-pass inspector over `old_raw_row` for zero-amplification `UPDATE` /
// `ON CONFLICT DO UPDATE` / `FK ON UPDATE CASCADE`:
//   - For each toast-eligible column `c` with `modified_mask[c] != 0`: if the
//     old cell is an `EXTERNAL_POINTER`, appends its 17-byte `cf_blob` key to
//     `*out_old_blob_keys_to_delete`.
//   - For each toast-eligible column `c` with `modified_mask[c] == 0`: if
//     present in `old_raw_row`, validates `NOT NULL` directly and populates
//     `(*out_preserved)[c]` for verbatim passthrough; if absent in a historical
//     schema-evolution row, validates `NOT NULL` against the frozen default and
//     writes it into `(*inout_row_for_missing_defaults)[c]` when non-null.
[[nodiscard]] Status AnalyzeOldRowToastCells(
    const TableCatalogEntry& table,
    std::span<const LogicalType> full_schema_types,
    std::string_view old_raw_row, std::span<const uint8_t> modified_mask,
    std::vector<PreservedToastCell>* out_preserved,
    std::vector<std::string>* out_old_blob_keys_to_delete,
    std::vector<Value>* inout_row_for_missing_defaults = nullptr);

// Extracts every `EXTERNAL_POINTER` embedded in `raw_row` without reading
// `cf_blob` and buffers a `BufferDelete` tombstone for each blob key.
[[nodiscard]] Status BufferDeleteRowExternalBlobs(
    const TableCatalogEntry& table, std::string_view raw_row, Transaction* txn);

// Buffers a logical deletion of `pk_key` on `table`:
//   - On `table.IsTieredCold()`: writes the 2-byte `{0x00, 0x00}` cold-patch
//     tombstone via `BufferPut(..., WriteIntent::COLD_DELETE)` so underlying
//     sealed `.pax` rows remain masked across MVCC snapshots.
//   - On hot / regular tables: calls `txn->BufferDelete(pk_key)`.
[[nodiscard]] Status BufferTableRowDelete(const TableCatalogEntry& table,
                                          std::string pk_key, Transaction* txn);

// Probes whether a `0x01`-prefixed `logical_pk_key` is live on a cold tiered
// partition (`table.IsTieredCold()`) across RYOW + `S_patch` + visible cold
// `.pax` segments at `txn->read_ts()`. Returns `false` immediately when
// `!table.IsTieredCold()` or when masked by `kColdPatchTombstone`.
[[nodiscard]] Result<bool> ColdPkExistsAtSnapshot(
    const TableCatalogEntry& table, const Transaction* txn,
    const ExecContext* exec_ctx, std::string_view logical_pk_key);

// Fetches a live cold-partition row (`S_patch` + RYOW or visible cold `.pax`
// segment) for `ON CONFLICT DO UPDATE` post-lock materialization. Populates
// `*out_full_row` and `*out_raw_row` (empty when row came from cold `.pax` and
// holds zero `cf_blob` pointers). Returns `true` if live, `false` if absent or
// tombstoned.
[[nodiscard]] Result<bool> FetchColdRowForPostLockUpdate(
    const TableCatalogEntry& table, const Transaction* txn,
    const ExecContext* exec_ctx, std::string_view logical_pk_key,
    std::span<const uint32_t> all_col_indices, std::vector<Value>* out_full_row,
    std::string* out_raw_row);

}  // namespace detail
}  // namespace rocksql
