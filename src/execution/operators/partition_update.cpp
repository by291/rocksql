// =============================================================================
// execution/operators/partition_update.cpp — Partitioned Parent UPDATE Sink
// =============================================================================
//
// Implements `PhysicalPartitionUpdate`:
//   - Same-partition fast path (`!modifies_partition_key_`):
//       Dispatches rows by virtual `partition_id_col_slot` to lazily created
//       per-child `PhysicalUpdate` sinks (`defer_returning_finalize = true`).
//       For plain single-table `UPDATE` (`!has_from_clause_`), strips the
//       trailing `partition_id_col_slot` via a zero-copy `DataChunk` column
//       view so `PhysicalUpdate::Consume`'s exact table-width invariant holds
//       without copying row data.
//   - Two-phase cross-partition row migration (`modifies_partition_key_`):
//       * Phase 1 (`Consume()`): acquires source `EXCLUSIVE` row locks, runs
//         `CheckPostLockRow` (preserving `READ COMMITTED` EPQ and `REPEATABLE
//         READ` `40001`), evaluates `SET` + `GENERATED STORED` expressions,
//         routes each updated row via `PartitionDirectory::RouteRow` (+ Stage
//         1C `ensure_auto_partition` hook), forwards same-partition rows to
//         `child_updates_`, and immediately tombstones cross-partition source
//         rows (PK + inline indexes + external TOAST blobs + incoming FKs)
//         while staging fully detoasted destination rows into a spillable
//         `CrossPartitionMoveBuffer`.
//       * Phase 2 (`Finalize()`): finalizes all `child_updates_` first
//         (flushing same-partition vacated keys), drains the staged moved rows
//         into `child_inserts_` via `InsertMovedRowNoConflict` (allocating
//         fresh destination TOAST blobs and fresh `_rowid` on keyless tables,
//         while `PendingWriteKind`-aware uniqueness checks let simultaneous
//         `p1 <-> p2` swaps succeed cleanly), appends moved rows + extra
//         `FROM` columns to `returning_state_`, finalizes all `child_inserts_`
//         and `src_fk_enforcer_`, and seals `DmlReturningState` once.
// =============================================================================

#include "execution/operators/partition_dml.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/partition_directory.hpp"
#include "execution/fk_enforcer.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/cagg_dirty_hook.hpp"
#include "execution/operators/dml_target_pk_set.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/tuple_utils.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

using partition_dml_detail::CloneCheckConstraintsForChild;
using partition_dml_detail::CloneGeneratedCols;
using partition_dml_detail::ExtractChunkTypes;
using partition_dml_detail::RemapInlineIndexesForChild;

void AppendU32Le(std::string* out, uint32_t v) {
  char buf[4];
  buf[0] = static_cast<char>(v & 0xFFu);
  buf[1] = static_cast<char>((v >> 8) & 0xFFu);
  buf[2] = static_cast<char>((v >> 16) & 0xFFu);
  buf[3] = static_cast<char>((v >> 24) & 0xFFu);
  out->append(buf, 4);
}

[[nodiscard]] bool ReadU32Le(std::string_view src, size_t* pos, uint32_t* out) {
  if (*pos + 4 > src.size()) {
    return false;
  }
  const auto* p = reinterpret_cast<const uint8_t*>(src.data() + *pos);
  *out = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
  *pos += 4;
  return true;
}

[[nodiscard]] size_t EstimateRowValuesBytes(std::span<const Value> vals) {
  size_t total = vals.size() * sizeof(Value);
  for (const Value& v : vals) {
    if (!v.IsNull()) {
      switch (v.Type().id) {
        case TypeId::TEXT:
        case TypeId::JSONPATH:
          total += v.GetText().size();
          break;
        case TypeId::BYTEA:
        case TypeId::JSONB:
        case TypeId::VECTOR:
        case TypeId::GEOMETRY:
          total += v.GetBytea().size();
          break;
        default:
          break;
      }
    }
  }
  return total;
}

[[nodiscard]] Status ApplyUpdateAssignmentsAndNotNull(
    const TableCatalogEntry& table,
    std::span<const PhysicalUpdateAssignment> assignments,
    std::span<const Vector> assigned_vecs, size_t vec_row,
    std::span<const Value> old_row,
    std::span<const CompiledGeneratedCol> affected_generated_cols,
    std::span<const LogicalType> user_schema_types,
    const ExecContext* exec_ctx, std::vector<Value>* out_new_row) {
  const size_t total_cols = table.columns.size();
  out_new_row->assign(old_row.begin(), old_row.end());

  for (size_t a = 0; a < assignments.size(); ++a) {
    const uint32_t col_idx = assignments[a].col_idx;
    Value val = assigned_vecs[a].GetValue(vec_row);
    if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
      val = Value::Null(table.columns[col_idx].type);
    }
    (*out_new_row)[col_idx] = std::move(val);
  }

  if (Status gen_st = detail::EvaluateGeneratedColumns(
          table, affected_generated_cols, user_schema_types, out_new_row,
          exec_ctx);
      !gen_st.ok()) {
    return gen_st;
  }

  for (size_t c = 0; c < total_cols; ++c) {
    const ColumnDef& col_def = table.columns[c];
    if (!col_def.nullable && (*out_new_row)[c].IsNull()) {
      return Status::Error(SqlState::NOT_NULL_VIOLATION,
                           "null value in column \"" + col_def.name +
                               "\" of relation \"" + table.table_name +
                               "\" violates not-null constraint");
    }
  }

  return Status::Ok();
}

}  // namespace

// =============================================================================
// PhysicalPartitionUpdate::CrossPartitionMoveBuffer
// =============================================================================
//
// Spillable FIFO buffer holding cross-partition moved rows staged during
// Phase 1 (`Consume()`) and drained in Phase 2 (`Finalize()`) after all source
// partition deletes and same-partition updates have flushed.

struct PhysicalPartitionUpdate::CrossPartitionMoveBuffer {
  struct StagedMoveRow {
    uint32_t dest_tid = 0;
    std::vector<Value> user_row;
    std::vector<Value> extra_returning;
  };

  CrossPartitionMoveBuffer(const ExecContext* exec_ctx, Transaction* txn,
                           std::span<const LogicalType> user_types,
                           std::span<const uint32_t> user_indices,
                           std::span<const LogicalType> extra_types,
                           std::span<const uint32_t> extra_indices)
      : tracker_(MakeOperatorPool(
            exec_ctx, (txn != nullptr) ? txn->spill_config().spill_bytes : 0u,
            (txn != nullptr && txn->spill_config().spill_bytes > 0u))),
        spill_scratch_pool_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                             /*is_spillable=*/false)),
        exec_ctx_(exec_ctx),
        txn_(txn),
        user_types_(user_types.begin(), user_types.end()),
        user_indices_(user_indices.begin(), user_indices.end()),
        extra_types_(extra_types.begin(), extra_types.end()),
        extra_indices_(extra_indices.begin(), extra_indices.end()) {
    if (txn_ != nullptr) {
      spill_bytes_ = txn_->spill_config().spill_bytes;
    }
    std::string spill_dir;
    SpillCompressionCodec codec = SpillCompressionCodec::LZ4;
    SpillEngine* engine =
        (exec_ctx_ != nullptr) ? exec_ctx_->services.spill_engine : nullptr;
    if (exec_ctx_ != nullptr) {
      spill_dir = (engine != nullptr && !engine->spill_dir().empty())
                      ? engine->spill_dir()
                      : exec_ctx_->config.spill_dir;
      codec = exec_ctx_->config.spill_compression;
    }
    if (spill_dir.empty() && txn_ != nullptr) {
      spill_dir = txn_->spill_config().spill_dir;
    }
    if (!spill_dir.empty()) {
      const uint64_t tid = (txn_ != nullptr) ? txn_->txn_id() : 0u;
      spill_.Configure(std::move(spill_dir),
                       "part_upd_" + std::to_string(tid), codec, engine,
                       &spill_scratch_pool_);
      can_spill_ = true;
    }
  }

  ~CrossPartitionMoveBuffer() noexcept { Reset(); }

  CrossPartitionMoveBuffer(const CrossPartitionMoveBuffer&) = delete;
  CrossPartitionMoveBuffer& operator=(const CrossPartitionMoveBuffer&) = delete;

  [[nodiscard]] Status Append(uint32_t dest_tid, std::vector<Value> user_row,
                              std::vector<Value> extra_returning) {
    const size_t approx_bytes =
        sizeof(StagedMoveRow) + EstimateRowValuesBytes(user_row) +
        EstimateRowValuesBytes(extra_returning);
    mem_rows_.push_back(StagedMoveRow{
        .dest_tid = dest_tid,
        .user_row = std::move(user_row),
        .extra_returning = std::move(extra_returning),
    });
    mem_bytes_ += approx_bytes;
    ++total_count_;
    tracker_.Reserve(approx_bytes);

    if (can_spill_ && spill_bytes_ > 0 && mem_bytes_ >= spill_bytes_) {
      return FlushToSpill();
    }
    return Status::Ok();
  }

  template <typename Fn>
  [[nodiscard]] Status ForEach(Fn&& fn) {
    if (spill_.RecordCount() > 0) {
      if (Status st = spill_.Flush(); !st.ok()) {
        return st;
      }
      SpillStream::Reader reader = spill_.NewReader();
      StagedMoveRow decoded;
      while (reader.Valid()) {
        if (Status st = DecodeRecord(reader.Payload(), &decoded); !st.ok()) {
          return st;
        }
        if (Status st = fn(decoded); !st.ok()) {
          return st;
        }
        reader.Next();
      }
      if (!reader.status().ok()) {
        return reader.status();
      }
    }

    for (StagedMoveRow& row : mem_rows_) {
      if (Status st = fn(row); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  void Reset() noexcept {
    mem_rows_.clear();
    mem_rows_.shrink_to_fit();
    if (mem_bytes_ > 0) {
      tracker_.Release(mem_bytes_);
      mem_bytes_ = 0;
    }
    spill_.Reset();
    total_count_ = 0;
  }

  [[nodiscard]] uint64_t count() const noexcept { return total_count_; }

 private:
  [[nodiscard]] Status FlushToSpill() {
    std::string payload;
    for (const StagedMoveRow& row : mem_rows_) {
      payload.clear();
      const std::string enc_user = RowCodec::EncodeLiveRow(0, row.user_row);
      const std::string enc_extra =
          row.extra_returning.empty()
              ? std::string{}
              : RowCodec::EncodeLiveRow(0, row.extra_returning);

      payload.reserve(12 + enc_user.size() + enc_extra.size());
      AppendU32Le(&payload, row.dest_tid);
      AppendU32Le(&payload, static_cast<uint32_t>(enc_user.size()));
      payload.append(enc_user);
      AppendU32Le(&payload, static_cast<uint32_t>(enc_extra.size()));
      payload.append(enc_extra);

      if (Status st = spill_.AppendRecord(payload); !st.ok()) {
        return st;
      }
    }
    if (Status st = spill_.Flush(); !st.ok()) {
      return st;
    }
    mem_rows_.clear();
    if (mem_bytes_ > 0) {
      tracker_.Release(mem_bytes_);
      mem_bytes_ = 0;
    }
    return Status::Ok();
  }

  [[nodiscard]] Status DecodeRecord(std::string_view payload,
                                    StagedMoveRow* out) const {
    size_t pos = 0;
    uint32_t dest_tid = 0;
    uint32_t user_len = 0;
    if (!ReadU32Le(payload, &pos, &dest_tid) ||
        !ReadU32Le(payload, &pos, &user_len) || pos + user_len > payload.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CrossPartitionMoveBuffer: corrupted spill record header");
    }
    const std::string_view user_bytes = payload.substr(pos, user_len);
    pos += user_len;

    uint32_t extra_len = 0;
    if (!ReadU32Le(payload, &pos, &extra_len) ||
        pos + extra_len != payload.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CrossPartitionMoveBuffer: corrupted spill record extra payload");
    }
    const std::string_view extra_bytes = payload.substr(pos, extra_len);

    auto user_res = RowCodec::DecodeRow(user_bytes, user_types_, user_indices_);
    if (!user_res.ok()) {
      return user_res.status();
    }

    std::vector<Value> extra_vals;
    if (extra_len > 0 && !extra_types_.empty()) {
      auto extra_res =
          RowCodec::DecodeRow(extra_bytes, extra_types_, extra_indices_);
      if (!extra_res.ok()) {
        return extra_res.status();
      }
      extra_vals = std::move(extra_res).value();
    }

    out->dest_tid = dest_tid;
    out->user_row = std::move(user_res).value();
    out->extra_returning = std::move(extra_vals);
    return Status::Ok();
  }

  OperatorMemoryPool tracker_;
  OperatorMemoryPool spill_scratch_pool_;
  const ExecContext* exec_ctx_ = nullptr;
  Transaction* txn_ = nullptr;
  std::vector<LogicalType> user_types_;
  std::vector<uint32_t> user_indices_;
  std::vector<LogicalType> extra_types_;
  std::vector<uint32_t> extra_indices_;

  uint64_t spill_bytes_ = 0;
  bool can_spill_ = false;
  std::vector<StagedMoveRow> mem_rows_;
  size_t mem_bytes_ = 0;
  SpillStream spill_;
  uint64_t total_count_ = 0;
};

// =============================================================================
// PhysicalPartitionUpdate
// =============================================================================

PhysicalPartitionUpdate::PhysicalPartitionUpdate(
    std::shared_ptr<const TableCatalogEntry> parent_table,
    uint32_t partition_id_col_slot,
    std::vector<PhysicalUpdateAssignment> assignments, Transaction* txn,
    std::unique_ptr<PhysicalExpr> where_predicate, const ExecContext* exec_ctx,
    std::shared_ptr<DmlReturningState> returning_state, bool has_from_clause,
    std::vector<uint32_t> target_col_slots,
    std::vector<uint32_t> extra_returning_col_slots,
    std::vector<PhysicalCheckConstraint> check_constraints, Catalog* catalog,
    std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs,
    std::vector<CompiledGeneratedCol> generated_cols,
    std::vector<CompiledInlineIndex> inline_indexes)
    : parent_table_(std::move(parent_table)),
      partition_id_col_slot_(partition_id_col_slot),
      assignments_(std::move(assignments)),
      assignment_exec_(exec_ctx),
      txn_(txn),
      where_predicate_(std::move(where_predicate)),
      exec_ctx_(exec_ctx),
      returning_state_(std::move(returning_state)),
      has_from_clause_(has_from_clause),
      target_col_slots_(std::move(target_col_slots)),
      extra_returning_col_slots_(std::move(extra_returning_col_slots)),
      check_constraints_(std::move(check_constraints)),
      catalog_(catalog != nullptr
                   ? catalog
                   : (exec_ctx != nullptr ? exec_ctx->services.catalog
                                          : nullptr)),
      fk_cascade_exprs_(std::move(fk_cascade_exprs)),
      generated_cols_(std::move(generated_cols)),
      inline_indexes_(std::move(inline_indexes)) {
  if (parent_table_ == nullptr) {
    return;
  }

  detail::BuildFullTableSchemaTypes(*parent_table_, &full_schema_types_,
                                    &all_col_indices_);

  const size_t total = parent_table_->columns.size();
  user_col_count_ =
      (parent_table_->has_hidden_rowid && total > 0) ? (total - 1) : total;
  user_schema_types_.reserve(user_col_count_);
  user_col_indices_.reserve(user_col_count_);
  for (size_t c = 0; c < user_col_count_; ++c) {
    user_schema_types_.push_back(parent_table_->columns[c].type);
    user_col_indices_.push_back(static_cast<uint32_t>(c));
  }

  if (target_col_slots_.empty()) {
    target_col_slots_.reserve(total);
    for (size_t c = 0; c < total; ++c) {
      target_col_slots_.push_back(static_cast<uint32_t>(c));
    }
  }

  if (returning_state_ != nullptr && !extra_returning_col_slots_.empty() &&
      returning_state_->output_types.size() ==
          user_col_count_ + extra_returning_col_slots_.size()) {
    extra_returning_types_.assign(
        returning_state_->output_types.begin() +
            static_cast<std::ptrdiff_t>(user_col_count_),
        returning_state_->output_types.end());
    extra_returning_indices_.reserve(extra_returning_types_.size());
    for (size_t i = 0; i < extra_returning_types_.size(); ++i) {
      extra_returning_indices_.push_back(static_cast<uint32_t>(i));
    }
  }

  std::vector<bool> assigned_col_mask(total, false);
  bool all_assigns_valid = true;
  for (const PhysicalUpdateAssignment& assign : assignments_) {
    if (assign.col_idx < assigned_col_mask.size() && assign.value != nullptr) {
      assigned_col_mask[assign.col_idx] = true;
      assignment_exec_.AddExpression(*assign.value);
      if (!has_volatile_assignment_) {
        VisitPhysicalExpr(*assign.value, [this](const PhysicalExpr& e) {
          if (has_volatile_assignment_) {
            return;
          }
          if (e.kind == PhysicalExprKind::SUBQUERY) {
            has_volatile_assignment_ = true;
            return;
          }
          if (e.kind == PhysicalExprKind::SCALAR_FUNC) {
            const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(e);
            if (sf.func != nullptr &&
                sf.func->volatility == FunctionVolatility::VOLATILE) {
              has_volatile_assignment_ = true;
            }
          }
        });
      }
    } else {
      all_assigns_valid = false;
    }
  }
  assignment_exec_ready_ = all_assigns_valid;
  parent_check_constraints_ =
      CloneCheckConstraintsForChild(check_constraints_, /*child_tid=*/0u);

  // Cascade dirty columns into dependent `GENERATED ALWAYS AS (...) STORED`
  // columns BEFORE checking `modifies_partition_key_` so updating a base
  // column referenced by a generated partition key still activates two-phase
  // cross-partition migration.
  for (const CompiledGeneratedCol& gc : generated_cols_) {
    bool gc_affected =
        (gc.col_idx < assigned_col_mask.size() && assigned_col_mask[gc.col_idx]);
    if (!gc_affected) {
      for (uint32_t ref_idx : gc.referenced_col_indices) {
        if (ref_idx < assigned_col_mask.size() && assigned_col_mask[ref_idx]) {
          gc_affected = true;
          break;
        }
      }
    }
    if (gc_affected) {
      affected_generated_cols_.push_back(gc.Clone());
      if (gc.col_idx < assigned_col_mask.size()) {
        assigned_col_mask[gc.col_idx] = true;
      }
    }
  }

  if (parent_table_->partition_spec.has_value()) {
    const auto& key_ids = parent_table_->partition_spec->key_col_ids;
    key_col_indices_.reserve(key_ids.size());
    for (uint32_t cid : key_ids) {
      if (auto idx = parent_table_->FindColumnIndexById(cid); idx.has_value()) {
        key_col_indices_.push_back(*idx);
        if (*idx < assigned_col_mask.size() && assigned_col_mask[*idx]) {
          modifies_partition_key_ = true;
        }
      }
    }
  }

  if (modifies_partition_key_) {
    move_buffer_ = std::make_unique<CrossPartitionMoveBuffer>(
        exec_ctx_, txn_, user_schema_types_, user_col_indices_,
        extra_returning_types_, extra_returning_indices_);
  }
}

PhysicalPartitionUpdate::~PhysicalPartitionUpdate() {
  if (move_buffer_ != nullptr) {
    move_buffer_->Reset();
  }
}

Result<PhysicalPartitionUpdate::CachedSourceChild*>
PhysicalPartitionUpdate::GetOrCacheSourceChild(uint32_t child_tid) {
  auto it = source_children_.find(child_tid);
  if (it != source_children_.end()) {
    return &it->second;
  }

  auto child_res =
      catalog_->GetTableById(child_tid, CatalogReadContext{txn_});
  if (!child_res.ok() || child_res.value() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionUpdate: failed to resolve child partition table_id");
  }

  CachedSourceChild entry;
  entry.table = std::move(child_res).value();
  entry.inline_indexes =
      RemapInlineIndexesForChild(*entry.table, inline_indexes_);
  entry.has_incoming_fks =
      !catalog_
           ->ListReferencingForeignKeys(entry.table->table_id,
                                        CatalogReadContext{txn_})
           .empty();

  auto [ins_it, _] = source_children_.emplace(child_tid, std::move(entry));
  return &ins_it->second;
}

Result<PhysicalUpdate*> PhysicalPartitionUpdate::GetOrCreateChildUpdate(
    uint32_t child_tid) {
  auto it = child_updates_.find(child_tid);
  if (it != child_updates_.end()) {
    return it->second.get();
  }

  auto src_res = GetOrCacheSourceChild(child_tid);
  if (!src_res.ok()) {
    return src_res.status();
  }
  const CachedSourceChild& src = *src_res.value();

  std::vector<PhysicalUpdateAssignment> child_assigns;
  child_assigns.reserve(assignments_.size());
  for (const PhysicalUpdateAssignment& a : assignments_) {
    child_assigns.push_back(PhysicalUpdateAssignment{
        a.col_idx, a.value ? a.value->Clone() : nullptr});
  }

  std::vector<uint32_t> child_target_slots =
      has_from_clause_ ? target_col_slots_ : std::vector<uint32_t>{};

  auto child_upd = std::make_unique<PhysicalUpdate>(
      src.table, std::move(child_assigns), txn_,
      where_predicate_ ? where_predicate_->Clone() : nullptr, exec_ctx_,
      returning_state_, has_from_clause_, std::move(child_target_slots),
      extra_returning_col_slots_,
      CloneCheckConstraintsForChild(check_constraints_, child_tid), catalog_,
      fk_cascade_exprs_, CloneGeneratedCols(generated_cols_),
      RemapInlineIndexesForChild(*src.table, inline_indexes_),
      /*skip_detoast_columns=*/std::vector<uint8_t>{});
  child_upd->SetDeferReturningFinalize(true);

  PhysicalUpdate* raw_ptr = child_upd.get();
  child_updates_.emplace(child_tid, std::move(child_upd));
  child_update_order_.push_back(child_tid);
  return raw_ptr;
}

Result<PhysicalInsert*> PhysicalPartitionUpdate::GetOrCreateChildInsert(
    uint32_t child_tid) {
  auto it = child_inserts_.find(child_tid);
  if (it != child_inserts_.end()) {
    return it->second.get();
  }

  auto src_res = GetOrCacheSourceChild(child_tid);
  if (!src_res.ok()) {
    return src_res.status();
  }
  const CachedSourceChild& src = *src_res.value();

  // Construct destination `PhysicalInsert` with `returning_state = nullptr`
  // so `PhysicalPartitionUpdate::Finalize()` appends `new_user_row` + any
  // `extra_returning_vals` (`UPDATE ... FROM ... RETURNING`) directly with
  // exact parent output width.
  auto child_ins = std::make_unique<PhysicalInsert>(
      src.table, txn_, catalog_, /*returning_state=*/nullptr,
      /*on_conflict=*/std::nullopt, exec_ctx_,
      CloneCheckConstraintsForChild(check_constraints_, child_tid),
      fk_cascade_exprs_, CloneGeneratedCols(generated_cols_),
      RemapInlineIndexesForChild(*src.table, inline_indexes_));
  child_ins->SetDeferReturningFinalize(true);

  PhysicalInsert* raw_ptr = child_ins.get();
  child_inserts_.emplace(child_tid, std::move(child_ins));
  child_insert_order_.push_back(child_tid);
  return raw_ptr;
}

Status PhysicalPartitionUpdate::DispatchToChildUpdate(uint32_t child_tid,
                                                      const DataChunk& chunk) {
  auto child_res = GetOrCreateChildUpdate(child_tid);
  if (!child_res.ok()) {
    return child_res.status();
  }

  if (has_from_clause_) {
    return child_res.value()->Consume(chunk).status();
  }

  // Plain single-table `UPDATE`: strip virtual `partition_id_col_slot_` via a
  // zero-copy `DataChunk` column view so `PhysicalUpdate::Consume`'s strict
  // `chunk.column_count() == total_cols` invariant holds with zero row copies.
  const size_t total_cols = parent_table_->columns.size();
  std::vector<LogicalType> view_types;
  view_types.reserve(total_cols);
  for (size_t c = 0; c < total_cols; ++c) {
    view_types.push_back(chunk.data(target_col_slots_[c]).type());
  }

  DataChunk stripped;
  stripped.Initialize(view_types, chunk.size());
  for (size_t c = 0; c < total_cols; ++c) {
    stripped.data(c).Reference(chunk.data(target_col_slots_[c]));
  }
  stripped.SetCardinality(chunk.size());
  return child_res.value()->Consume(stripped).status();
}

Status PhysicalPartitionUpdate::DispatchContiguousRunsToChildUpdates(
    const DataChunk& chunk, std::span<const uint32_t> row_tids) {
  const size_t n = chunk.size();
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

    if (Status st = DispatchToChildUpdate(tid, run_chunk); !st.ok()) {
      return st;
    }
    run_start = run_end;
  }
  return Status::Ok();
}

Result<uint32_t> PhysicalPartitionUpdate::RouteKeyValues(
    std::span<const Value> key_vals,
    std::shared_ptr<const PartitionDirectory>* cached_dir) {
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

Status PhysicalPartitionUpdate::EvaluateAssignments(
    const DataChunk& chunk, std::vector<Vector>* out_vecs) {
  if (!assignment_exec_ready_ ||
      assignment_exec_.expression_count() != assignments_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionUpdate: invalid assignment column or expression");
  }

  const size_t row_count = chunk.size();
  out_vecs->clear();
  out_vecs->reserve(assignments_.size());

  for (size_t a = 0; a < assignments_.size(); ++a) {
    const LogicalType target_type =
        parent_table_->columns[assignments_[a].col_idx].type;
    out_vecs->emplace_back(target_type, row_count);
    if (Status st =
            assignment_exec_.EvaluateExpression(a, chunk, &out_vecs->back());
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status PhysicalPartitionUpdate::DeleteMovedSourceRow(
    const CachedSourceChild& src, std::string_view old_pk_key,
    std::span<const Value> old_row, std::span<const Value> pk_vals,
    std::string_view old_raw_row, std::optional<uint64_t> epq_conflict_ts) {
  const TableCatalogEntry& src_tbl = *src.table;
  const uint32_t write_sid = src_tbl.effective_storage_id();
  txn_->RecordStorageTableMapping(write_sid, src_tbl.table_id);

  // Tombstone external TOAST blobs belonging to `src_tbl`. Moved rows always
  // carry fully detoasted `Value`s and re-encode fresh TOAST blobs under
  // `dest_tbl->effective_storage_id()` in Phase 2, so dropping `src_tbl`
  // later can never orphan or corrupt the destination row.
  if (!old_raw_row.empty()) {
    if (Status st =
            detail::BufferDeleteRowExternalBlobs(src_tbl, old_raw_row, txn_);
        !st.ok()) {
      return st;
    }
  }

  if (Status st = detail::BufferTableRowDelete(src_tbl, std::string(old_pk_key),
                                               txn_);
      !st.ok()) {
    return st;
  }
  detail::RecordCaggDirtyTableRow(txn_, catalog_, src_tbl, old_row);
  if (epq_conflict_ts.has_value()) {
    if (Status st = txn_->RecordReadCommittedConflictTs(std::string(old_pk_key),
                                                        *epq_conflict_ts);
        !st.ok()) {
      return st;
    }
  }

  DataChunk reusable_idx_chunk;
  for (const IndexCatalogEntry& idx : src_tbl.indexes) {
    if (!idx.IsInlineIndex()) {
      continue;
    }
    if (idx.IsGin()) {
      const CompiledInlineIndex* compiled =
          FindCompiledInlineIndex(src.inline_indexes, idx.index_id);
      if (compiled == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalPartitionUpdate: missing CompiledInlineIndex for GIN "
            "index");
      }
      auto keys_res = EvalGinIndexKeys(*compiled, user_schema_types_, old_row,
                                       exec_ctx_, &reusable_idx_chunk);
      if (!keys_res.ok()) {
        return keys_res.status();
      }
      for (const std::string& gk : keys_res.value()) {
        std::string del_key =
            KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk, pk_vals);
        if (Status st = txn_->BufferDelete(del_key); !st.ok()) {
          return st;
        }
        if (epq_conflict_ts.has_value()) {
          if (Status st = txn_->RecordReadCommittedConflictTs(del_key,
                                                              *epq_conflict_ts);
              !st.ok()) {
            return st;
          }
        }
      }
      continue;
    }

    std::optional<detail::EncodedIndexRecord> idx_opt;
    if (const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(src.inline_indexes, idx.index_id);
        compiled != nullptr && !compiled->IsPlainBtree()) {
      auto eval_res =
          EvalBtreeIndexRecord(*compiled, write_sid, user_schema_types_,
                               old_row, pk_vals, exec_ctx_,
                               &reusable_idx_chunk);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      idx_opt = std::move(eval_res).value();
    } else {
      idx_opt =
          detail::EncodeIndexRecordFromRow(write_sid, idx, old_row, pk_vals);
    }

    if (!idx_opt.has_value()) {
      continue;
    }
    if (Status st = txn_->BufferDelete(idx_opt->key); !st.ok()) {
      return st;
    }
    if (epq_conflict_ts.has_value()) {
      if (Status st = txn_->RecordReadCommittedConflictTs(idx_opt->key,
                                                          *epq_conflict_ts);
          !st.ok()) {
        return st;
      }
    }
  }

  if (src.has_incoming_fks) {
    if (src_fk_enforcer_ == nullptr) {
      src_fk_enforcer_ = std::make_unique<FkEnforcer>(
          txn_, catalog_, exec_ctx_, fk_cascade_exprs_);
    }
    if (Status st = src_fk_enforcer_->RecordParentDelete(
            src.table, std::vector<Value>(old_row.begin(), old_row.end()));
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

Result<SinkResult> PhysicalPartitionUpdate::Consume(const DataChunk& chunk) {
  if (parent_table_ == nullptr || txn_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionUpdate::Consume called with null context");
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
        "PhysicalPartitionUpdate::Consume: invalid partition_id_col_slot");
  }

  const size_t total_cols = parent_table_->columns.size();
  if (target_col_slots_.size() != total_cols) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionUpdate::Consume: target_col_slots size mismatch");
  }
  for (uint32_t slot : target_col_slots_) {
    if (slot >= chunk.column_count()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalPartitionUpdate::Consume: target_col_slot out of range");
    }
  }
  for (uint32_t slot : extra_returning_col_slots_) {
    if (slot >= chunk.column_count()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalPartitionUpdate::Consume: extra_returning_col_slot out of "
          "range");
    }
  }

  const Vector& pid_vec = chunk.data(partition_id_col_slot_);
  std::vector<uint32_t> row_src_tids;
  row_src_tids.reserve(n);
  bool all_same_src = true;
  uint32_t first_src_tid = 0;

  for (size_t r = 0; r < n; ++r) {
    const Value v = pid_vec.GetValue(r);
    if (v.IsNull()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalPartitionUpdate::Consume: null partition table_id");
    }
    const uint32_t tid = static_cast<uint32_t>(v.GetInt4());
    if (r == 0) {
      first_src_tid = tid;
    } else if (tid != first_src_tid) {
      all_same_src = false;
    }
    row_src_tids.push_back(tid);
  }

  // Case A: Partition key is not modified by any `SET` assignment or dependent
  // `GENERATED STORED` column — dispatch directly to per-child `PhysicalUpdate`
  // sinks (zero-copy single-child fast path when `all_same_src`).
  if (!modifies_partition_key_) {
    if (all_same_src) {
      if (Status st = DispatchToChildUpdate(first_src_tid, chunk); !st.ok()) {
        return st;
      }
      return SinkResult::NEED_MORE_INPUT;
    }
    if (Status st = DispatchContiguousRunsToChildUpdates(chunk, row_src_tids);
        !st.ok()) {
      return st;
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // Case B: Partition key MAY be modified — Phase 1 lock/EPQ, route, forward
  // same-partition rows to `child_updates_`, and delete + stage cross-partition
  // rows into `move_buffer_`.
  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  struct RowEvalPrep {
    bool skipped = false;
    bool epq_refreshed = false;
    uint64_t epq_commit_ts = 0;
    CachedSourceChild* src = nullptr;
    std::string old_pk_key;
    std::vector<Value> pk_vals;
    std::vector<Value> fresh_row;
    std::string fresh_raw_row;
  };
  std::vector<RowEvalPrep> prep(n);
  std::vector<uint32_t> unrefreshed_rows;
  unrefreshed_rows.reserve(n);
  bool any_skipped = false;
  bool any_epq_refreshed = false;

  for (size_t r = 0; r < n; ++r) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto src_res = GetOrCacheSourceChild(row_src_tids[r]);
    if (!src_res.ok()) {
      return src_res.status();
    }
    CachedSourceChild* src = src_res.value();
    prep[r].src = src;

    if (!src->compat_checked) {
      if (Status st = Catalog::CheckTableSnapshotCompatible(*src->table, *txn_);
          !st.ok()) {
        return st;
      }
      if (Status st =
              catalog_->CheckTableWriteCompatible(src->table->table_id, *txn_);
          !st.ok()) {
        return st;
      }
      src->compat_checked = true;
    }

    const TableCatalogEntry& src_tbl = *src->table;
    const uint32_t write_sid = src_tbl.effective_storage_id();
    txn_->RecordStorageTableMapping(write_sid, src_tbl.table_id);

    prep[r].pk_vals.reserve(src_tbl.pk_col_indices.size());
    for (uint32_t pk_idx : src_tbl.pk_col_indices) {
      prep[r].pk_vals.push_back(
          chunk.data(target_col_slots_[pk_idx]).GetValue(r));
    }
    const std::string old_pk_key =
        KeyCodec::EncodeTableLogicalKey(write_sid, prep[r].pk_vals);

    if (has_from_clause_) {
      if (seen_target_pks_ == nullptr) {
        seen_target_pks_ = std::make_unique<DmlTargetPkSet>(exec_ctx_, txn_);
      }
      auto first_res = seen_target_pks_->MarkAndCheckFirstSeen(old_pk_key);
      if (!first_res.ok()) {
        return first_res.status();
      }
      if (!first_res.value()) {
        prep[r].skipped = true;
        any_skipped = true;
        continue;
      }
    }

    const size_t row_lock_mark = txn_->CaptureLockUndoMark();
    auto lock_res = txn_->AcquireRowLock(
        old_pk_key, src_tbl.table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!lock_res.ok()) {
      return lock_res.status();
    }

    auto epq_res = detail::CheckPostLockRow(
        src_tbl, full_schema_types_, all_col_indices_, old_pk_key,
        /*allow_single_table_epq=*/!has_from_clause_, where_predicate_.get(),
        txn_, exec_ctx_);
    if (!epq_res.ok()) {
      return epq_res.status();
    }

    switch (epq_res.value().action) {
      case detail::PostLockCheckAction::SKIP_ROW:
        txn_->RollbackLocksToMark(row_lock_mark);
        prep[r].skipped = true;
        any_skipped = true;
        break;

      case detail::PostLockCheckAction::REFRESHED:
        prep[r].epq_refreshed = true;
        prep[r].epq_commit_ts = epq_res.value().commit_ts;
        prep[r].old_pk_key = old_pk_key;
        prep[r].fresh_row = std::move(epq_res.value().fresh_row);
        prep[r].fresh_raw_row = std::move(epq_res.value().fresh_raw_row);
        any_epq_refreshed = true;
        break;

      case detail::PostLockCheckAction::KEEP_ORIGINAL:
        prep[r].old_pk_key = old_pk_key;
        unrefreshed_rows.push_back(static_cast<uint32_t>(r));
        break;
    }
  }

  // Evaluate `SET` expressions once vectorized over all unrefreshed surviving
  // rows, and per-row on a 1-row `DataChunk` for any single-table EPQ refresh.
  std::vector<Vector> fast_assigned_vecs;
  if (!any_skipped && !any_epq_refreshed) {
    if (Status st = EvaluateAssignments(chunk, &fast_assigned_vecs); !st.ok()) {
      return st;
    }
  } else if (!unrefreshed_rows.empty()) {
    DataChunk fast_chunk;
    fast_chunk.Initialize(chunk.types(), unrefreshed_rows.size());
    SelectionVector fast_sel{unrefreshed_rows};
    for (size_t c = 0; c < chunk.column_count(); ++c) {
      fast_chunk.data(c).ReferenceAndSlice(chunk.data(c), fast_sel,
                                           unrefreshed_rows.size());
    }
    fast_chunk.SetCardinality(unrefreshed_rows.size());
    if (Status st = EvaluateAssignments(fast_chunk, &fast_assigned_vecs);
        !st.ok()) {
      return st;
    }
  }

  std::shared_ptr<const PartitionDirectory> dir =
      catalog_->GetPartitionDirectory(parent_table_->table_id, txn_);

  DataChunk epq_chunk;
  std::vector<Vector> epq_assigned_vecs;
  std::vector<Value> old_row_buf;
  std::vector<Value> new_row_buf;
  std::vector<Value> key_vals(key_col_indices_.size());
  std::vector<Value> extra_ret_buf;
  std::string old_raw_row_buf;

  old_row_buf.reserve(total_cols);
  new_row_buf.reserve(total_cols);
  extra_ret_buf.reserve(extra_returning_col_slots_.size());

  // Collect contiguous same-partition row runs so rows staying within their
  // original partition still execute in batched chunks via `child_updates_`.
  const std::vector<LogicalType> chunk_types = ExtractChunkTypes(chunk);
  std::vector<size_t> pending_same_rows;
  uint32_t pending_same_tid = 0;
  DataChunk same_chunk;

  auto flush_pending_same_rows = [&]() -> Status {
    if (pending_same_rows.empty()) {
      return Status::Ok();
    }
    const size_t cnt = pending_same_rows.size();
    if (same_chunk.column_count() == 0 || same_chunk.capacity() < cnt) {
      same_chunk.Initialize(chunk_types, cnt);
    } else {
      same_chunk.Reset();
    }
    for (size_t i = 0; i < cnt; ++i) {
      CopyChunkRowToChunk(chunk, pending_same_rows[i], &same_chunk, i,
                          /*dst_col_offset=*/0);
    }
    same_chunk.SetCardinality(cnt);
    pending_same_rows.clear();
    return DispatchToChildUpdate(pending_same_tid, same_chunk);
  };

  for (size_t r = 0, fast_idx = 0; r < n; ++r) {
    if (prep[r].skipped) {
      continue;
    }

    const TableCatalogEntry& src_tbl = *prep[r].src->table;
    old_raw_row_buf.clear();

    if (!prep[r].epq_refreshed) {
      old_row_buf.clear();
      for (size_t c = 0; c < total_cols; ++c) {
        old_row_buf.push_back(chunk.data(target_col_slots_[c]).GetValue(r));
      }
      if (Status st = ApplyUpdateAssignmentsAndNotNull(
              src_tbl, assignments_, fast_assigned_vecs, fast_idx++,
              old_row_buf, affected_generated_cols_, user_schema_types_,
              exec_ctx_, &new_row_buf);
          !st.ok()) {
        return st;
      }
    } else {
      old_row_buf = std::move(prep[r].fresh_row);
      old_raw_row_buf = std::move(prep[r].fresh_raw_row);
      detail::PopulateOneRowChunk(full_schema_types_, old_row_buf, &epq_chunk);
      if (Status st = EvaluateAssignments(epq_chunk, &epq_assigned_vecs);
          !st.ok()) {
        return st;
      }
      if (Status st = ApplyUpdateAssignmentsAndNotNull(
              src_tbl, assignments_, epq_assigned_vecs, /*vec_row=*/0,
              old_row_buf, affected_generated_cols_, user_schema_types_,
              exec_ctx_, &new_row_buf);
          !st.ok()) {
        return st;
      }
    }

    for (size_t k = 0; k < key_col_indices_.size(); ++k) {
      key_vals[k] = new_row_buf[key_col_indices_[k]];
    }

    auto dest_res = RouteKeyValues(key_vals, &dir);
    if (!dest_res.ok()) {
      return dest_res.status();
    }
    const uint32_t dest_tid = dest_res.value();

    if (dest_tid == row_src_tids[r] &&
        (!has_volatile_assignment_ || prep[r].src->has_incoming_fks)) {
      // Row stays inside its source partition and assignments are
      // deterministic (no volatile `nextval()` / `random()` that must not be
      // evaluated twice): batch contiguous rows and delegate to
      // `child_updates_[src_tid]`.
      if (!pending_same_rows.empty() && pending_same_tid != dest_tid) {
        if (Status st = flush_pending_same_rows(); !st.ok()) {
          return st;
        }
      }
      pending_same_tid = dest_tid;
      pending_same_rows.push_back(r);
      continue;
    }

    // Flush any preceding same-partition run before performing two-phase
    // delete+insert so `RETURNING` order stays deterministic and clean.
    if (Status st = flush_pending_same_rows(); !st.ok()) {
      return st;
    }

    // Two-phase row migration (cross-partition, or volatile `SET` same-
    // partition row without incoming FKs so volatile expressions execute
    // strictly once): validate parent-wide `CHECK` constraints before Phase-1
    // delete (destination child-local `CHECK` constraints are validated by
    // `dest_ins->InsertMovedRowNoConflict` in Phase 2), tombstone source PK +
    // inline indexes + TOAST blobs + incoming FKs, and stage the fully
    // detoasted destination user row for Phase 2.
    if (Status chk_st = detail::EvaluateCheckConstraints(
            *parent_table_, parent_check_constraints_, user_schema_types_,
            new_row_buf, exec_ctx_);
        !chk_st.ok()) {
      return chk_st;
    }

    if (src_tbl.HasToastEligibleColumn() && old_raw_row_buf.empty()) {
      auto raw_res = txn_->Get(prep[r].old_pk_key);
      if (!raw_res.ok()) {
        return raw_res.status();
      }
      if (raw_res.value().has_value()) {
        old_raw_row_buf = std::move(*raw_res.value());
      }
    }

    std::optional<uint64_t> epq_ts;
    if (prep[r].epq_refreshed) {
      epq_ts = prep[r].epq_commit_ts;
    }

    if (Status del_st = DeleteMovedSourceRow(*prep[r].src, prep[r].old_pk_key,
                                             old_row_buf, prep[r].pk_vals,
                                             old_raw_row_buf, epq_ts);
        !del_st.ok()) {
      return del_st;
    }

    // Strip any trailing hidden `_rowid` so destination partition allocates a
    // fresh `_rowid` in Phase 2 (`InsertMovedRowNoConflict`).
    std::vector<Value> moved_user_row;
    moved_user_row.reserve(user_col_count_);
    for (size_t c = 0; c < user_col_count_; ++c) {
      moved_user_row.push_back(std::move(new_row_buf[c]));
    }

    extra_ret_buf.clear();
    if (returning_state_ != nullptr && !extra_returning_col_slots_.empty()) {
      for (uint32_t slot : extra_returning_col_slots_) {
        extra_ret_buf.push_back(chunk.data(slot).GetValue(r));
      }
    }

    if (Status st = move_buffer_->Append(dest_tid, std::move(moved_user_row),
                                         std::move(extra_ret_buf));
        !st.ok()) {
      return st;
    }
  }

  if (Status st = flush_pending_same_rows(); !st.ok()) {
    return st;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalPartitionUpdate::Finalize() {
  struct MoveBufferResetGuard {
    CrossPartitionMoveBuffer* buf = nullptr;
    ~MoveBufferResetGuard() {
      if (buf != nullptr) {
        buf->Reset();
      }
    }
  } reset_guard{move_buffer_.get()};

  // Phase 2 Step 1: Finalize all same-partition `PhysicalUpdate` sinks first
  // so any same-partition PK/UNIQUE updates vacate their old keys before
  // cross-partition Phase-2 inserts probe destination uniqueness.
  for (uint32_t tid : child_update_order_) {
    if (Status st = child_updates_[tid]->Finalize(); !st.ok()) {
      return st;
    }
  }

  // Phase 2 Step 2: Drain all cross-partition moved rows into their
  // destination `PhysicalInsert` sinks (with fresh TOAST re-encoding, fresh
  // keyless `_rowid`, and `PendingWriteKind`-aware swap safety).
  if (move_buffer_ != nullptr && move_buffer_->count() > 0) {
    Status drain_st = move_buffer_->ForEach(
        [&](CrossPartitionMoveBuffer::StagedMoveRow& row) -> Status {
          if (exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          auto ins_res = GetOrCreateChildInsert(row.dest_tid);
          if (!ins_res.ok()) {
            return ins_res.status();
          }
          if (Status st =
                  ins_res.value()->InsertMovedRowNoConflict(row.user_row);
              !st.ok()) {
            return st;
          }

          if (returning_state_ != nullptr) {
            if (row.extra_returning.empty()) {
              if (Status st = returning_state_->AppendRow(row.user_row);
                  !st.ok()) {
                return st;
              }
            } else {
              std::vector<Value> ret_row;
              ret_row.reserve(row.user_row.size() + row.extra_returning.size());
              for (const Value& v : row.user_row) {
                ret_row.push_back(v);
              }
              for (const Value& v : row.extra_returning) {
                ret_row.push_back(v);
              }
              if (Status st = returning_state_->AppendRow(ret_row); !st.ok()) {
                return st;
              }
            }
          }

          ++moved_rows_;
          return Status::Ok();
        });
    if (!drain_st.ok()) {
      return drain_st;
    }
  }

  // Phase 2 Step 3: Finalize destination `PhysicalInsert` sinks (validating
  // outgoing FKs on moved rows) and any incoming FK deletions on source
  // partitions.
  for (uint32_t tid : child_insert_order_) {
    if (Status st = child_inserts_[tid]->Finalize(); !st.ok()) {
      return st;
    }
  }

  if (src_fk_enforcer_ != nullptr) {
    if (Status st = src_fk_enforcer_->FinalizeAndVerify(); !st.ok()) {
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

uint64_t PhysicalPartitionUpdate::RowsAffected() const noexcept {
  uint64_t total = moved_rows_;
  for (uint32_t tid : child_update_order_) {
    const auto it = child_updates_.find(tid);
    if (it != child_updates_.end() && it->second != nullptr) {
      total += it->second->rows_updated();
    }
  }
  return total;
}

}  // namespace rocksql
