// =============================================================================
// execution/operators/partition_dml.cpp — Partitioned Parent DML Sinks
// =============================================================================
//
// Implements `PhysicalPartitionInsert` and `PhysicalPartitionDelete`:
//   - Zero-copy single-child chunk fast path when an entire batch maps to one
//     partition (common for time-series `INSERT`/`COPY FROM` and
//     `PartitionAppend`-fed `DELETE`).
//   - Order-preserving contiguous-run batching whenever `ON CONFLICT` or
//     `RETURNING` is present, and grouped per-child batching otherwise.
//   - Remaps parent `ON CONFLICT` arbiter index IDs and cascaded non-plain
//     inline index IDs onto each child's concrete `index_id` via
//     `child_idx.parent_index_id`.
//   - Defers `DmlReturningState::MarkFinalized(total_rows)` strictly to the
//     parent sink's `Finalize()` so `RETURNING` emits rows across all children
//     in one unified stream.
// =============================================================================

#include "execution/operators/partition_dml.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/partition_directory.hpp"
#include "execution/operators/append_only_write_buffer.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace partition_dml_detail {

std::vector<CompiledInlineIndex> RemapInlineIndexesForChild(
    const TableCatalogEntry& child_tbl,
    std::span<const CompiledInlineIndex> parent_inline_indexes) {
  std::vector<CompiledInlineIndex> out;
  out.reserve(parent_inline_indexes.size());
  for (const CompiledInlineIndex& parent_ci : parent_inline_indexes) {
    for (const IndexCatalogEntry& child_idx : child_tbl.indexes) {
      if (child_idx.index_id == parent_ci.index_id ||
          child_idx.parent_index_id == parent_ci.index_id) {
        CompiledInlineIndex cloned = parent_ci.Clone();
        cloned.index_id = child_idx.index_id;
        out.push_back(std::move(cloned));
        break;
      }
    }
  }
  return out;
}

std::vector<PhysicalCheckConstraint> CloneCheckConstraintsForChild(
    std::span<const PhysicalCheckConstraint> src, uint32_t child_tid) {
  std::vector<PhysicalCheckConstraint> out;
  out.reserve(src.size());
  for (const PhysicalCheckConstraint& c : src) {
    if (c.target_table_id == 0 ||
        (child_tid != 0 && c.target_table_id == child_tid)) {
      out.push_back(c.Clone());
    }
  }
  return out;
}

std::vector<CompiledGeneratedCol> CloneGeneratedCols(
    std::span<const CompiledGeneratedCol> src) {
  std::vector<CompiledGeneratedCol> out;
  out.reserve(src.size());
  for (const CompiledGeneratedCol& g : src) {
    out.push_back(g.Clone());
  }
  return out;
}

std::vector<LogicalType> ExtractChunkTypes(const DataChunk& chunk) {
  std::vector<LogicalType> types;
  types.reserve(chunk.column_count());
  for (size_t c = 0; c < chunk.column_count(); ++c) {
    types.push_back(chunk.data(c).type());
  }
  return types;
}

}  // namespace partition_dml_detail

namespace {

using partition_dml_detail::CloneCheckConstraintsForChild;
using partition_dml_detail::CloneGeneratedCols;
using partition_dml_detail::ExtractChunkTypes;
using partition_dml_detail::RemapInlineIndexesForChild;

// Clones and remaps a parent `PhysicalOnConflict` spec onto `child_tbl`
// (remapping `UNIQUE_INDEX` arbiter `index_id` via `parent_index_id`).
[[nodiscard]] Result<std::optional<PhysicalOnConflict>> RemapOnConflictForChild(
    const TableCatalogEntry& child_tbl,
    const std::optional<PhysicalOnConflict>& parent_oc) {
  if (!parent_oc.has_value()) {
    return std::optional<PhysicalOnConflict>{std::nullopt};
  }
  PhysicalOnConflict child_oc = parent_oc->Clone();
  if (child_oc.arbiter_kind == OnConflictArbiterKind::UNIQUE_INDEX &&
      child_oc.arbiter_index_id != 0) {
    uint32_t mapped_id = 0;
    for (const IndexCatalogEntry& child_idx : child_tbl.indexes) {
      if (child_idx.parent_index_id == child_oc.arbiter_index_id) {
        mapped_id = child_idx.index_id;
        break;
      }
    }
    if (mapped_id == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalPartitionInsert: failed to map parent ON CONFLICT arbiter "
          "index to child partition \"" +
              child_tbl.table_name + "\"");
    }
    child_oc.arbiter_index_id = mapped_id;
  }
  return std::optional<PhysicalOnConflict>{std::move(child_oc)};
}

// Bounds aggregate in-memory buffered bytes across all active `APPEND_ONLY`
// child `PhysicalInsert` buffers so wide multi-partition inserts never
// accumulate unbounded memory: whenever the sum exceeds `min(work_mem, 8 MiB)`,
// flushes the largest buffering child to its active `S_stage` prefix.
constexpr uint64_t kMaxAggregateAppendOnlyBufferBytes =
    8ULL * 1024ULL * 1024ULL;

[[nodiscard]] Status EnforceAppendOnlyChildMemoryCap(
    const ankerl::unordered_dense::map<uint32_t,
                                       std::unique_ptr<PhysicalInsert>>&
        child_inserts,
    const ExecContext* exec_ctx) {
  const uint64_t work_mem =
      (exec_ctx != nullptr && exec_ctx->config.work_mem_bytes > 0)
          ? exec_ctx->config.work_mem_bytes
          : kDefaultWorkMemBytes;
  const uint64_t cap = std::min(work_mem, kMaxAggregateAppendOnlyBufferBytes);

  for (;;) {
    uint64_t total_bytes = 0;
    AppendOnlyWriteBuffer* largest_buf = nullptr;
    uint64_t largest_bytes = 0;

    for (const auto& [tid, child_ptr] : child_inserts) {
      if (child_ptr == nullptr) {
        continue;
      }
      AppendOnlyWriteBuffer* buf = child_ptr->append_only_buffer();
      if (buf == nullptr) {
        continue;
      }
      const uint64_t bytes = buf->buffered_bytes();
      total_bytes += bytes;
      if (bytes > largest_bytes) {
        largest_bytes = bytes;
        largest_buf = buf;
      }
    }

    if (total_bytes <= cap || largest_buf == nullptr || largest_bytes == 0) {
      return Status::Ok();
    }
    if (Status st = largest_buf->FlushToStageIfBuffering(); !st.ok()) {
      return st;
    }
  }
}

}  // namespace

// =============================================================================
// PhysicalPartitionInsert
// =============================================================================

PhysicalPartitionInsert::PhysicalPartitionInsert(
    std::shared_ptr<const TableCatalogEntry> parent_table, Transaction* txn,
    Catalog* catalog, std::shared_ptr<DmlReturningState> returning_state,
    std::optional<PhysicalOnConflict> on_conflict, const ExecContext* exec_ctx,
    std::vector<PhysicalCheckConstraint> check_constraints,
    std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs,
    std::vector<CompiledGeneratedCol> generated_cols,
    std::vector<CompiledInlineIndex> inline_indexes)
    : parent_table_(std::move(parent_table)),
      txn_(txn),
      catalog_(catalog != nullptr
                   ? catalog
                   : (exec_ctx != nullptr ? exec_ctx->services.catalog
                                          : nullptr)),
      returning_state_(std::move(returning_state)),
      on_conflict_(std::move(on_conflict)),
      exec_ctx_(exec_ctx),
      check_constraints_(std::move(check_constraints)),
      fk_cascade_exprs_(std::move(fk_cascade_exprs)),
      generated_cols_(std::move(generated_cols)),
      inline_indexes_(std::move(inline_indexes)) {
  if (parent_table_ != nullptr) {
    const size_t total = parent_table_->columns.size();
    user_col_count_ =
        (parent_table_->has_hidden_rowid && total > 0) ? (total - 1) : total;
    user_schema_types_.reserve(user_col_count_);
    for (size_t c = 0; c < user_col_count_; ++c) {
      user_schema_types_.push_back(parent_table_->columns[c].type);
    }
    if (parent_table_->partition_spec.has_value()) {
      const auto& key_ids = parent_table_->partition_spec->key_col_ids;
      key_col_indices_.reserve(key_ids.size());
      for (uint32_t cid : key_ids) {
        if (auto idx = parent_table_->FindColumnIndexById(cid);
            idx.has_value()) {
          key_col_indices_.push_back(*idx);
          if (*idx < parent_table_->columns.size() &&
              parent_table_->columns[*idx].IsGenerated()) {
            has_generated_partition_key_ = true;
          }
        }
      }
    }
  }
}

PhysicalPartitionInsert::~PhysicalPartitionInsert() = default;

Result<uint32_t> PhysicalPartitionInsert::RouteKeyValues(
    std::span<const Value> key_vals,
    std::shared_ptr<const PartitionDirectory>* cached_dir) {
  if (parent_table_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionInsert::RouteKeyValues called with null context");
  }
  if (*cached_dir == nullptr) {
    *cached_dir = catalog_->GetPartitionDirectory(parent_table_->table_id, txn_);
  }

  std::vector<std::string> enc_bufs(key_vals.size());
  std::vector<std::optional<std::string_view>> enc_views(key_vals.size());
  for (size_t k = 0; k < key_vals.size(); ++k) {
    if (key_vals[k].IsNull()) {
      enc_views[k] = std::nullopt;
    } else {
      KeyCodec::EncodeValueAsc(key_vals[k], &enc_bufs[k]);
      enc_views[k] = std::string_view(enc_bufs[k]);
    }
  }

  uint32_t dest_tid =
      (*cached_dir != nullptr) ? (*cached_dir)->RouteRow(enc_views) : 0u;

  // Stage 1C auto-partitioning hook: allow an external callback to create and
  // attach a missing partition on demand (or adopt a post-snapshot partition)
  // before raising `23514`.
  if (dest_tid == 0 && exec_ctx_ != nullptr &&
      exec_ctx_->callbacks.ensure_auto_partition) {
    auto auto_res = exec_ctx_->callbacks.ensure_auto_partition(
        parent_table_->table_id, key_vals, txn_);
    if (!auto_res.ok()) {
      return auto_res.status();
    }
    if (auto_res.value() != 0) {
      *cached_dir =
          catalog_->GetPartitionDirectory(parent_table_->table_id, txn_);
      dest_tid = auto_res.value();
    }
  }

  if (dest_tid == 0) {
    return Status::Error(
        SqlState::CHECK_VIOLATION,
        "no partition of relation \"" + parent_table_->table_name +
            "\" found for row");
  }
  return dest_tid;
}

Result<PhysicalInsert*> PhysicalPartitionInsert::GetOrCreateChildInsert(
    uint32_t child_tid) {
  auto it = child_inserts_.find(child_tid);
  if (it != child_inserts_.end()) {
    return it->second.get();
  }

  auto child_res =
      catalog_->GetTableById(child_tid, CatalogReadContext{txn_});
  if (!child_res.ok() || child_res.value() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionInsert: failed to resolve child partition table_id");
  }
  std::shared_ptr<const TableCatalogEntry> child_tbl =
      std::move(child_res).value();

  auto oc_res = RemapOnConflictForChild(*child_tbl, on_conflict_);
  if (!oc_res.ok()) {
    return oc_res.status();
  }

  auto child_ins = std::make_unique<PhysicalInsert>(
      child_tbl, txn_, catalog_, returning_state_, std::move(oc_res).value(),
      exec_ctx_, CloneCheckConstraintsForChild(check_constraints_, child_tid),
      fk_cascade_exprs_, CloneGeneratedCols(generated_cols_),
      RemapInlineIndexesForChild(*child_tbl, inline_indexes_));
  child_ins->SetDeferReturningFinalize(true);

  if (on_conflict_.has_value() &&
      on_conflict_->action == OnConflictAction::DO_UPDATE) {
    child_ins->SetCrossPartitionMoveCallback(
        [this](std::span<const Value> moved_user_row) {
          return HandleCrossPartitionMove(moved_user_row);
        });
  }

  PhysicalInsert* raw_ptr = child_ins.get();
  child_inserts_.emplace(child_tid, std::move(child_ins));
  child_order_.push_back(child_tid);
  return raw_ptr;
}

Status PhysicalPartitionInsert::HandleCrossPartitionMove(
    std::span<const Value> moved_user_row) {
  if (moved_user_row.size() != user_col_count_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionInsert::HandleCrossPartitionMove: column count "
        "mismatch");
  }

  std::vector<Value> key_vals;
  key_vals.reserve(key_col_indices_.size());
  for (uint32_t kcol : key_col_indices_) {
    if (kcol >= moved_user_row.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalPartitionInsert: partition key column out of range");
    }
    key_vals.push_back(moved_user_row[kcol]);
  }

  std::shared_ptr<const PartitionDirectory> dir;
  auto dest_res = RouteKeyValues(key_vals, &dir);
  if (!dest_res.ok()) {
    return dest_res.status();
  }

  auto child_res = GetOrCreateChildInsert(dest_res.value());
  if (!child_res.ok()) {
    return child_res.status();
  }
  return child_res.value()->InsertMovedRowNoConflict(moved_user_row);
}

Result<SinkResult> PhysicalPartitionInsert::Consume(const DataChunk& chunk) {
  if (parent_table_ == nullptr || txn_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionInsert::Consume called with null context");
  }

  const size_t n = chunk.size();
  if (n == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (chunk.column_count() != user_col_count_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionInsert::Consume: chunk column count mismatch");
  }

  // If any partition key column is `GENERATED ALWAYS AS (...) STORED`,
  // evaluate generated columns BEFORE routing so `INSERT ... VALUES` /
  // `INSERT ... SELECT` (which pass placeholder NULLs for generated columns)
  // route every row using its true computed partition key!
  const DataChunk* active_chunk = &chunk;
  DataChunk eval_chunk;
  if (has_generated_partition_key_ && !generated_cols_.empty()) {
    eval_chunk.Initialize(ExtractChunkTypes(chunk), n);
    std::vector<Value> row_vals(user_col_count_);
    for (size_t r = 0; r < n; ++r) {
      for (size_t c = 0; c < user_col_count_; ++c) {
        row_vals[c] = chunk.data(c).GetValue(r);
      }
      if (Status gen_st = detail::EvaluateGeneratedColumns(
              *parent_table_, generated_cols_, user_schema_types_, &row_vals,
              exec_ctx_);
          !gen_st.ok()) {
        return gen_st;
      }
      for (size_t c = 0; c < user_col_count_; ++c) {
        eval_chunk.data(c).SetValue(r, row_vals[c]);
      }
    }
    eval_chunk.SetCardinality(n);
    active_chunk = &eval_chunk;
  }

  // Enforce `NOT NULL` on partition key columns if any key is NOT NULL, and
  // route every row to its destination child `table_id`.
  std::shared_ptr<const PartitionDirectory> dir =
      catalog_->GetPartitionDirectory(parent_table_->table_id, txn_);

  std::vector<uint32_t> row_dest_tids;
  row_dest_tids.reserve(n);
  std::vector<Value> key_vals(key_col_indices_.size());
  bool all_same_child = true;
  uint32_t first_tid = 0;

  for (size_t r = 0; r < n; ++r) {
    for (size_t k = 0; k < key_col_indices_.size(); ++k) {
      const uint32_t col_idx = key_col_indices_[k];
      Value v = active_chunk->data(col_idx).GetValue(r);
      if (v.IsNull() && !parent_table_->columns[col_idx].nullable) {
        return Status::Error(
            SqlState::NOT_NULL_VIOLATION,
            "null value in column \"" + parent_table_->columns[col_idx].name +
                "\" of relation \"" + parent_table_->table_name +
                "\" violates not-null constraint");
      }
      key_vals[k] = std::move(v);
    }

    auto dest_res = RouteKeyValues(key_vals, &dir);
    if (!dest_res.ok()) {
      return dest_res.status();
    }
    const uint32_t tid = dest_res.value();
    if (r == 0) {
      first_tid = tid;
    } else if (tid != first_tid) {
      all_same_child = false;
    }
    row_dest_tids.push_back(tid);
  }

  // Zero-copy single-child fast path: forward `active_chunk` straight to the
  // single child `PhysicalInsert` with zero row copies!
  if (all_same_child) {
    auto child_res = GetOrCreateChildInsert(first_tid);
    if (!child_res.ok()) {
      return child_res.status();
    }
    auto consume_res = child_res.value()->Consume(*active_chunk);
    if (!consume_res.ok()) {
      return consume_res.status();
    }
    if (parent_table_->EffectiveColumnarMode() ==
        ColumnarStorageMode::APPEND_ONLY) {
      if (Status cap_st =
              EnforceAppendOnlyChildMemoryCap(child_inserts_, exec_ctx_);
          !cap_st.ok()) {
        return cap_st;
      }
    }
    return consume_res;
  }

  // Mixed-partition chunk:
  //   - When `ON CONFLICT` or `RETURNING` is active, preserve exact input row
  //     order via contiguous same-child runs so `RETURNING` order and `21000`
  //     semantics match PostgreSQL identically.
  //   - Otherwise group by `dest_tid` to maximize per-child batch sizes.
  const std::vector<LogicalType> chunk_types = ExtractChunkTypes(*active_chunk);
  const bool preserve_order =
      on_conflict_.has_value() || returning_state_ != nullptr;

  if (preserve_order) {
    DataChunk run_chunk;
    size_t run_start = 0;
    while (run_start < n) {
      const uint32_t tid = row_dest_tids[run_start];
      size_t run_end = run_start + 1;
      while (run_end < n && row_dest_tids[run_end] == tid) {
        ++run_end;
      }
      const size_t run_len = run_end - run_start;
      if (run_chunk.column_count() == 0 || run_chunk.capacity() < run_len) {
        run_chunk.Initialize(chunk_types, run_len);
      } else {
        run_chunk.Reset();
      }
      for (size_t i = 0; i < run_len; ++i) {
        CopyChunkRowToChunk(*active_chunk, run_start + i, &run_chunk, i,
                            /*dst_col_offset=*/0);
      }
      run_chunk.SetCardinality(run_len);

      auto child_res = GetOrCreateChildInsert(tid);
      if (!child_res.ok()) {
        return child_res.status();
      }
      auto consume_res = child_res.value()->Consume(run_chunk);
      if (!consume_res.ok()) {
        return consume_res.status();
      }
      run_start = run_end;
    }
    if (parent_table_->EffectiveColumnarMode() ==
        ColumnarStorageMode::APPEND_ONLY) {
      if (Status cap_st =
              EnforceAppendOnlyChildMemoryCap(child_inserts_, exec_ctx_);
          !cap_st.ok()) {
        return cap_st;
      }
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  ankerl::unordered_dense::map<uint32_t, std::vector<size_t>> grouped_rows;
  std::vector<uint32_t> group_order;
  for (size_t r = 0; r < n; ++r) {
    const uint32_t tid = row_dest_tids[r];
    auto [it, inserted] = grouped_rows.try_emplace(tid);
    if (inserted) {
      group_order.push_back(tid);
    }
    it->second.push_back(r);
  }

  DataChunk sub_chunk;
  for (uint32_t tid : group_order) {
    const auto& rows = grouped_rows[tid];
    if (sub_chunk.column_count() == 0 || sub_chunk.capacity() < rows.size()) {
      sub_chunk.Initialize(chunk_types, rows.size());
    } else {
      sub_chunk.Reset();
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      CopyChunkRowToChunk(*active_chunk, rows[i], &sub_chunk, i,
                          /*dst_col_offset=*/0);
    }
    sub_chunk.SetCardinality(rows.size());

    auto child_res = GetOrCreateChildInsert(tid);
    if (!child_res.ok()) {
      return child_res.status();
    }
    auto consume_res = child_res.value()->Consume(sub_chunk);
    if (!consume_res.ok()) {
      return consume_res.status();
    }
  }

  if (parent_table_->EffectiveColumnarMode() ==
      ColumnarStorageMode::APPEND_ONLY) {
    if (Status cap_st =
            EnforceAppendOnlyChildMemoryCap(child_inserts_, exec_ctx_);
        !cap_st.ok()) {
      return cap_st;
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalPartitionInsert::Finalize() {
  for (uint32_t tid : child_order_) {
    if (Status st = child_inserts_[tid]->Finalize(); !st.ok()) {
      return st;
    }
  }
  if (returning_state_ != nullptr) {
    if (Status st = returning_state_->MarkFinalized(RowsAffected()); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

uint64_t PhysicalPartitionInsert::RowsAffected() const noexcept {
  uint64_t total = 0;
  for (uint32_t tid : child_order_) {
    const auto it = child_inserts_.find(tid);
    if (it != child_inserts_.end() && it->second != nullptr) {
      total += it->second->rows_inserted();
    }
  }
  return total;
}

// =============================================================================
// PhysicalPartitionDelete
// =============================================================================

PhysicalPartitionDelete::PhysicalPartitionDelete(
    std::shared_ptr<const TableCatalogEntry> parent_table,
    uint32_t partition_id_col_slot, Transaction* txn,
    std::unique_ptr<PhysicalExpr> where_predicate, const ExecContext* exec_ctx,
    std::shared_ptr<DmlReturningState> returning_state, bool has_from_clause,
    std::vector<uint32_t> target_col_slots,
    std::vector<uint32_t> extra_returning_col_slots, Catalog* catalog,
    std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs,
    std::vector<CompiledInlineIndex> inline_indexes)
    : parent_table_(std::move(parent_table)),
      partition_id_col_slot_(partition_id_col_slot),
      txn_(txn),
      where_predicate_(std::move(where_predicate)),
      exec_ctx_(exec_ctx),
      returning_state_(std::move(returning_state)),
      has_from_clause_(has_from_clause),
      target_col_slots_(std::move(target_col_slots)),
      extra_returning_col_slots_(std::move(extra_returning_col_slots)),
      catalog_(catalog != nullptr
                   ? catalog
                   : (exec_ctx != nullptr ? exec_ctx->services.catalog
                                          : nullptr)),
      fk_cascade_exprs_(std::move(fk_cascade_exprs)),
      inline_indexes_(std::move(inline_indexes)) {}

PhysicalPartitionDelete::~PhysicalPartitionDelete() = default;

Result<PhysicalDelete*> PhysicalPartitionDelete::GetOrCreateChildDelete(
    uint32_t child_tid) {
  auto it = child_deletes_.find(child_tid);
  if (it != child_deletes_.end()) {
    return it->second.get();
  }

  auto child_res =
      catalog_->GetTableById(child_tid, CatalogReadContext{txn_});
  if (!child_res.ok() || child_res.value() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionDelete: failed to resolve child partition table_id");
  }
  std::shared_ptr<const TableCatalogEntry> child_tbl =
      std::move(child_res).value();

  auto child_del = std::make_unique<PhysicalDelete>(
      child_tbl, txn_, where_predicate_ ? where_predicate_->Clone() : nullptr,
      exec_ctx_, returning_state_, has_from_clause_, target_col_slots_,
      extra_returning_col_slots_, catalog_, fk_cascade_exprs_,
      RemapInlineIndexesForChild(*child_tbl, inline_indexes_));
  child_del->SetDeferReturningFinalize(true);

  PhysicalDelete* raw_ptr = child_del.get();
  child_deletes_.emplace(child_tid, std::move(child_del));
  child_order_.push_back(child_tid);
  return raw_ptr;
}

Result<SinkResult> PhysicalPartitionDelete::Consume(const DataChunk& chunk) {
  if (parent_table_ == nullptr || txn_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionDelete::Consume called with null context");
  }

  const size_t n = chunk.size();
  if (n == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (partition_id_col_slot_ == UINT32_MAX ||
      partition_id_col_slot_ >= chunk.column_count()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionDelete::Consume: invalid partition_id_col_slot");
  }

  const Vector& pid_vec = chunk.data(partition_id_col_slot_);
  std::vector<uint32_t> row_tids;
  row_tids.reserve(n);
  bool all_same = true;
  uint32_t first_tid = 0;

  for (size_t r = 0; r < n; ++r) {
    const Value v = pid_vec.GetValue(r);
    if (v.IsNull()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalPartitionDelete::Consume: null partition table_id");
    }
    const uint32_t tid = static_cast<uint32_t>(v.GetInt4());
    if (r == 0) {
      first_tid = tid;
    } else if (tid != first_tid) {
      all_same = false;
    }
    row_tids.push_back(tid);
  }

  // Zero-copy single-child fast path (the common case when fed directly by
  // `PhysicalPartitionAppendSource`).
  if (all_same) {
    auto child_res = GetOrCreateChildDelete(first_tid);
    if (!child_res.ok()) {
      return child_res.status();
    }
    return child_res.value()->Consume(chunk);
  }

  // Mixed-partition chunk (e.g. `DELETE ... USING` after a HashJoin): preserve
  // input order via contiguous same-child runs.
  const std::vector<LogicalType> chunk_types = ExtractChunkTypes(chunk);
  DataChunk run_chunk;
  size_t run_start = 0;
  while (run_start < n) {
    const uint32_t tid = row_tids[run_start];
    size_t run_end = run_start + 1;
    while (run_end < n && row_tids[run_end] == tid) {
      ++run_end;
    }
    const size_t run_len = run_end - run_start;
    if (run_chunk.column_count() == 0 || run_chunk.capacity() < run_len) {
      run_chunk.Initialize(chunk_types, run_len);
    } else {
      run_chunk.Reset();
    }
    for (size_t i = 0; i < run_len; ++i) {
      CopyChunkRowToChunk(chunk, run_start + i, &run_chunk, i,
                          /*dst_col_offset=*/0);
    }
    run_chunk.SetCardinality(run_len);

    auto child_res = GetOrCreateChildDelete(tid);
    if (!child_res.ok()) {
      return child_res.status();
    }
    auto consume_res = child_res.value()->Consume(run_chunk);
    if (!consume_res.ok()) {
      return consume_res.status();
    }
    run_start = run_end;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalPartitionDelete::Finalize() {
  for (uint32_t tid : child_order_) {
    if (Status st = child_deletes_[tid]->Finalize(); !st.ok()) {
      return st;
    }
  }
  if (returning_state_ != nullptr) {
    if (Status st = returning_state_->MarkFinalized(RowsAffected()); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

uint64_t PhysicalPartitionDelete::RowsAffected() const noexcept {
  uint64_t total = 0;
  for (uint32_t tid : child_order_) {
    const auto it = child_deletes_.find(tid);
    if (it != child_deletes_.end() && it->second != nullptr) {
      total += it->second->rows_deleted();
    }
  }
  return total;
}

}  // namespace rocksql
