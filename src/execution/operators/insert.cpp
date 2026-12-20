// =============================================================================
// execution/operators/insert.cpp — Constraint & Index-Aware MVCC Insert Sink
// =============================================================================

#include "execution/operators/cagg_dirty_hook.hpp"
#include "execution/operators/dml_operators.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "execution/expression_executor.hpp"
#include "execution/fk_enforcer.hpp"
#include "execution/inline_index_eval.hpp"
#include "execution/operators/append_only_write_buffer.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/pipeline.hpp"
#include "execution/spill_telemetry.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {

// =============================================================================
// DmlReturningState & DmlReturningSource (Tracked & Spillable RETURNING Buffer)
// =============================================================================

namespace {

[[nodiscard]] bool CanSpillContext(const ExecContext* ctx) noexcept {
  if (ctx == nullptr) {
    return false;
  }
  const SpillEngine* engine = SpillEngineForExec(ctx);
  if (engine != nullptr && !engine->spill_dir().empty()) {
    return true;
  }
  return !ctx->config.spill_dir.empty();
}

}  // namespace

DmlReturningState::DmlReturningState(std::vector<LogicalType> types,
                                     const ExecContext* ctx,
                                     detail::PipelineTelemetryTable* tel,
                                     const PhysicalPlanNode* node)
    : tracker(MakeOperatorPool(
          ctx, CanSpillContext(ctx) ? ctx->config.work_mem_bytes : 0u,
          CanSpillContext(ctx) && ctx->config.work_mem_bytes > 0u)),
      spill_scratch_pool(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                          /*is_spillable=*/false)),
      output_types(std::move(types)),
      layout(output_types),
      exec_ctx(ctx),
      telemetry(tel),
      plan_node(node) {}

DmlReturningState::~DmlReturningState() noexcept {
  Cleanup();
}

bool DmlReturningState::CanSpill() const noexcept {
  return CanSpillContext(exec_ctx);
}

void DmlReturningState::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

void DmlReturningState::Cleanup() noexcept {
  ReportTelemetry();

  chunks.clear();
  spill_staging_chunk.Clear();
  spill_file.Reset();
  ser_buf.clear();

  if (total_tracked_chunk_bytes > 0) {
    tracker.Release(total_tracked_chunk_bytes);
    total_tracked_chunk_bytes = 0;
  }
  last_chunk_tracked_bytes = 0;
  closed = true;
}

Status DmlReturningState::ReconcileActiveChunkMemory() {
  if (chunks.empty()) {
    return Status::Ok();
  }

  const uint64_t new_bytes = EstimateChunkMemoryBytes(chunks.back());
  if (new_bytes > last_chunk_tracked_bytes) {
    const uint64_t delta = new_bytes - last_chunk_tracked_bytes;
    if (!CanSpill()) {
      if (!tracker.TryReserveNonSpillable(delta)) {
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "DML RETURNING buffer exceeded max_query_memory_bytes");
      }
    } else {
      tracker.Reserve(delta);
    }
    total_tracked_chunk_bytes += delta;
    last_chunk_tracked_bytes = new_bytes;
  } else if (new_bytes < last_chunk_tracked_bytes) {
    const uint64_t delta = last_chunk_tracked_bytes - new_bytes;
    tracker.Release(delta);
    total_tracked_chunk_bytes -= delta;
    last_chunk_tracked_bytes = new_bytes;
  }

  return Status::Ok();
}

Status DmlReturningState::SpillResidentToDisk() {
  if (spilled) {
    return Status::Ok();
  }

  std::string dir;
  SpillCompressionCodec codec = SpillCompressionCodec::LZ4;
  SpillEngine* engine = SpillEngineForExec(exec_ctx);
  if (exec_ctx != nullptr) {
    dir = (engine != nullptr && !engine->spill_dir().empty())
              ? engine->spill_dir()
              : exec_ctx->config.spill_dir;
    codec = exec_ctx->config.spill_compression;
  }

  if (dir.empty()) {
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "DML RETURNING spill requested without configured spill directory");
  }

  spill_file.Configure(std::move(dir), "dml_ret", codec, engine,
                       &spill_scratch_pool);

  // Serialize every resident chunk in strict FIFO order to `SpillStream`.
  for (const DataChunk& c : chunks) {
    const size_t n = c.size();
    for (size_t r = 0; r < n; ++r) {
      if ((r % 1024) == 0 && exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          Cleanup();
          return st;
        }
      }
      if (Status st = layout.SerializeChunkRow(c, r, &ser_buf); !st.ok()) {
        Cleanup();
        return st;
      }
      if (Status st = spill_file.AppendRecord(ser_buf); !st.ok()) {
        Cleanup();
        return st;
      }
    }
  }

  chunks.clear();
  if (total_tracked_chunk_bytes > 0) {
    tracker.Release(total_tracked_chunk_bytes);
    total_tracked_chunk_bytes = 0;
  }
  last_chunk_tracked_bytes = 0;

  spill_staging_chunk.Initialize(output_types, kStandardVectorSize);
  spilled = true;
  return Status::Ok();
}

Status DmlReturningState::FlushStagingChunkToSpill() {
  const size_t n = spill_staging_chunk.size();
  if (n == 0) {
    return Status::Ok();
  }

  for (size_t r = 0; r < n; ++r) {
    if (Status st = layout.SerializeChunkRow(spill_staging_chunk, r, &ser_buf);
        !st.ok()) {
      Cleanup();
      return st;
    }
    if (Status st = spill_file.AppendRecord(ser_buf); !st.ok()) {
      Cleanup();
      return st;
    }
  }

  spill_staging_chunk.Reset();
  return Status::Ok();
}

Status DmlReturningState::AppendRow(std::span<const Value> user_row) {
  assert(user_row.size() == output_types.size());

  // Spilled path: buffer into a single reusable `spill_staging_chunk` and
  // flush to `SpillStream` whenever the chunk reaches `kStandardVectorSize`
  // rows or exceeds a 1 MiB payload ceiling (bounding transient RAM on wide
  // TEXT/BYTEA/JSONB returning rows).
  if (spilled) {
    constexpr uint64_t kMaxSpillStagingBytes = 1024ull * 1024ull;
    const size_t cur_n = spill_staging_chunk.size();
    const bool over_byte_cap = (cur_n > 0 && (cur_n & 15u) == 0u &&
                                EstimateChunkMemoryBytes(spill_staging_chunk) >=
                                    kMaxSpillStagingBytes);
    if (cur_n >= kStandardVectorSize || over_byte_cap) {
      if (Status st = FlushStagingChunkToSpill(); !st.ok()) {
        return st;
      }
    }

    const size_t row_idx = spill_staging_chunk.size();
    for (size_t c = 0; c < output_types.size(); ++c) {
      spill_staging_chunk.data(c).SetValue(row_idx, user_row[c]);
    }
    spill_staging_chunk.SetCardinality(row_idx + 1);
    ++rows_affected;
    return Status::Ok();
  }

  // In-memory fast path: allocate a fresh `DataChunk` whenever the tail fills,
  // reconciling tracked bytes and spilling cleanly if `work_mem` is crossed.
  if (chunks.empty() || chunks.back().size() >= kStandardVectorSize) {
    if (!chunks.empty()) {
      if (Status st = ReconcileActiveChunkMemory(); !st.ok()) {
        return st;
      }
      if (tracker.ShouldSpill() && CanSpill()) {
        if (Status st = SpillResidentToDisk(); !st.ok()) {
          return st;
        }
        return AppendRow(user_row);
      }
    }

    DataChunk next;
    next.Initialize(output_types, kStandardVectorSize);
    const uint64_t init_bytes = EstimateChunkMemoryBytes(next);

    if (CanSpill()) {
      if (!tracker.TryReserve(init_bytes)) {
        if (Status st = SpillResidentToDisk(); !st.ok()) {
          return st;
        }
        return AppendRow(user_row);
      }
      total_tracked_chunk_bytes += init_bytes;
      last_chunk_tracked_bytes = init_bytes;
    } else {
      if (!tracker.TryReserveNonSpillable(init_bytes)) {
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "DML RETURNING buffer exceeded max_query_memory_bytes");
      }
      total_tracked_chunk_bytes += init_bytes;
      last_chunk_tracked_bytes = init_bytes;
    }

    chunks.push_back(std::move(next));
  }

  DataChunk& cur = chunks.back();
  const size_t row_idx = cur.size();
  for (size_t c = 0; c < output_types.size(); ++c) {
    cur.data(c).SetValue(row_idx, user_row[c]);
  }
  cur.SetCardinality(row_idx + 1);
  ++rows_affected;

  // Reconcile variable-length payload growth periodically (every 64 rows) so
  // wide TEXT/BYTEA/JSONB returning rows trigger spill promptly without paying
  // per-row chunk scan overhead on narrow OLTP rows.
  if (((row_idx + 1) & 63u) == 0u) {
    if (Status st = ReconcileActiveChunkMemory(); !st.ok()) {
      return st;
    }
    if (tracker.ShouldSpill() && CanSpill()) {
      if (Status st = SpillResidentToDisk(); !st.ok()) {
        return st;
      }
    }
  }

  return Status::Ok();
}

Status DmlReturningState::MarkFinalized(uint64_t total_rows) {
  if (spilled) {
    if (Status st = FlushStagingChunkToSpill(); !st.ok()) {
      return st;
    }
    if (Status st = spill_file.Flush(); !st.ok()) {
      Cleanup();
      return st;
    }
    if (spill_file.TotalDiskBytes() > 0) {
      tracker.RecordSpill(spill_file.TotalUncompressedBytes(),
                          spill_file.TotalDiskBytes(), /*runs=*/1);
    }
  } else if (!chunks.empty()) {
    if (Status st = ReconcileActiveChunkMemory(); !st.ok()) {
      return st;
    }
  }

  ReportTelemetry();
  rows_affected = total_rows;
  finalized = true;
  return Status::Ok();
}

DmlReturningSource::DmlReturningSource(std::shared_ptr<DmlReturningState> state)
    : state_(std::move(state)),
      output_types_(state_ != nullptr ? state_->output_types
                                      : std::vector<LogicalType>{}) {}

DmlReturningSource::~DmlReturningSource() noexcept {
  Close();
}

void DmlReturningSource::Close() noexcept {
  spill_reader_.reset();
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

Result<SourceResult> DmlReturningSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr || state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DmlReturningSource::GetData called with null chunk or state");
  }
  if (!state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DmlReturningSource::GetData called before DML sink finalized");
  }
  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DmlReturningSource::GetData: chunk column count mismatch");
  }

  if (state_->exec_ctx != nullptr) {
    if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
      Close();
      return st;
    }
  }

  chunk->Reset();

  if (!state_->spilled) {
    if (DrainBufferedDataChunk(&state_->chunks, &chunk_cursor_, chunk)) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
    Close();
    return SourceResult::FINISHED;
  }

  // Spilled FIFO path: stream up to `kStandardVectorSize` deserialized rows
  // per batch directly from `SpillStream::Reader`.
  if (!spill_reader_.has_value()) {
    spill_reader_.emplace(state_->spill_file.NewReader());
    if (!spill_reader_->status().ok()) {
      Status err = spill_reader_->status();
      Close();
      return err;
    }
  }

  const size_t ncols = output_types_.size();
  const size_t batch_cap =
      std::min<size_t>(kStandardVectorSize, chunk->capacity());
  if (batch_cap == 0) {
    Close();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DmlReturningSource::GetData called with zero-capacity chunk");
  }
  size_t out_row = 0;

  while (out_row < batch_cap && spill_reader_->Valid()) {
    if (Status st = state_->layout.DeserializeRowToChunk(
            spill_reader_->Payload(), 0, ncols, chunk, out_row);
        !st.ok()) {
      Close();
      return st;
    }
    ++out_row;
    spill_reader_->Next();
  }

  if (!spill_reader_->status().ok()) {
    Status err = spill_reader_->status();
    Close();
    return err;
  }

  if (out_row == 0) {
    Close();
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(out_row);
  return SourceResult::HAVE_MORE_OUTPUT;
}

// =============================================================================
// PhysicalInsert
// =============================================================================

PhysicalInsert::PhysicalInsert(
    std::shared_ptr<const TableCatalogEntry> table, Transaction* txn,
    Catalog* catalog, std::shared_ptr<DmlReturningState> returning_state,
    std::optional<PhysicalOnConflict> on_conflict, const ExecContext* exec_ctx,
    std::vector<PhysicalCheckConstraint> check_constraints,
    std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs,
    std::vector<CompiledGeneratedCol> generated_cols,
    std::vector<CompiledInlineIndex> inline_indexes)
    : table_(std::move(table)),
      txn_(txn),
      catalog_(catalog),
      returning_state_(std::move(returning_state)),
      on_conflict_(std::move(on_conflict)),
      check_constraints_(std::move(check_constraints)),
      generated_cols_(std::move(generated_cols)),
      inline_indexes_(std::move(inline_indexes)),
      fk_cascade_exprs_(std::move(fk_cascade_exprs)),
      exec_ctx_(exec_ctx) {
  if (table_ != nullptr && (!check_constraints_.empty() ||
                            !generated_cols_.empty() ||
                            !inline_indexes_.empty())) {
    const size_t total = table_->columns.size();
    const size_t user_cols =
        (table_->has_hidden_rowid && total > 0) ? (total - 1) : total;
    user_schema_types_.reserve(user_cols);
    for (size_t c = 0; c < user_cols; ++c) {
      user_schema_types_.push_back(table_->columns[c].type);
    }
  }

  if (table_ != nullptr && on_conflict_.has_value()) {
    detail::BuildFullTableSchemaTypes(*table_, &full_schema_types_,
                                      &all_col_indices_);

    pk_types_.reserve(table_->pk_col_indices.size());
    for (uint32_t pk_idx : table_->pk_col_indices) {
      pk_types_.push_back(table_->columns[pk_idx].type);
    }

    if (on_conflict_->action == OnConflictAction::DO_UPDATE) {
      const size_t total = table_->columns.size();
      const size_t user_cols =
          (table_->has_hidden_rowid && total > 0) ? (total - 1) : total;
      conflict_schema_types_.reserve(user_cols * 2);
      for (size_t c = 0; c < user_cols; ++c) {
        conflict_schema_types_.push_back(table_->columns[c].type);
      }
      for (size_t c = 0; c < user_cols; ++c) {
        conflict_schema_types_.push_back(table_->columns[c].type);
      }
    }
  }

  // Lazily instantiate `FkEnforcer` only when this table has outgoing FKs or
  // (`ON CONFLICT DO UPDATE` + incoming FKs referencing this table).
  if (table_ != nullptr && txn_ != nullptr && catalog_ != nullptr) {
    if (on_conflict_.has_value() &&
        on_conflict_->action == OnConflictAction::DO_UPDATE) {
      has_incoming_fks_ = !catalog_
                               ->ListReferencingForeignKeys(
                                   table_->table_id, CatalogReadContext{txn_})
                               .empty();
    }
    if (!table_->foreign_keys.empty() || has_incoming_fks_) {
      fk_enforcer_ = std::make_unique<FkEnforcer>(txn_, catalog_, exec_ctx_,
                                                  fk_cascade_exprs_);
    }
    if (table_->IsAppendOnly()) {
      append_only_buf_ = std::make_unique<AppendOnlyWriteBuffer>(
          table_, txn_, catalog_, exec_ctx_);
    }
  }
}

PhysicalInsert::~PhysicalInsert() = default;

Result<bool> PhysicalInsert::KeyExistsForInsertCheck(
    const std::string& logical_key) {
  // 1. Check intra-statement write buffer first, distinguishing live `PUT`
  //    writes from keys vacated by an earlier row's `DELETE` / `DO UPDATE`
  //    PK/index shift (including Phase-1 deletes in cross-partition `UPDATE`
  //    row swaps).
  auto pending_res = txn_->GetPendingStatementWriteState(logical_key);
  if (!pending_res.ok()) {
    return pending_res.status();
  }
  if (pending_res.value() == PendingWriteKind::PUT) {
    return true;
  }
  if (pending_res.value() == PendingWriteKind::DELETE ||
      stmt_vacated_keys_.contains(logical_key)) {
    return false;
  }

  // 2. Check earlier statements in this txn + committed MVCC at `read_ts_`
  //    (also records `SsiManager::OnReadPoint` under `SERIALIZABLE`).
  auto get_res = txn_->Get(logical_key);
  if (!get_res.ok()) {
    return get_res.status();
  }
  auto local_res = txn_->HasLocalWrite(logical_key);
  if (!local_res.ok()) {
    return local_res.status();
  }
  if (local_res.value()) {
    return get_res.value().has_value() &&
           (!table_->IsTieredCold() ||
            !RowCodec::IsColdPatchTombstone(*get_res.value()));
  }

  // 3. Inspect the latest committed version across ALL isolation levels
  //    (matching `TxnManager::ValidateTxnMvccWrites`'s `WriteIntent::INSERT`
  //    rule: live committed rows raise `23505`, while committed tombstones
  //    allow a fresh insert at a newer `commit_ts`), while step 2 above
  //    already recorded `SsiManager::OnReadPoint` under `SERIALIZABLE`.
  auto latest_res = txn_->GetLatestCommittedRow(logical_key);
  if (!latest_res.ok()) {
    return latest_res.status();
  }
  if (latest_res.value().exists &&
      latest_res.value().commit_ts > txn_->read_ts()) {
    return !latest_res.value().is_tombstone &&
           (!table_->IsTieredCold() ||
            !RowCodec::IsColdPatchTombstone(latest_res.value().value));
  }

  if (table_->IsTieredCold() && logical_key.size() >= 6 &&
      static_cast<uint8_t>(logical_key[0]) == KeyCodec::kTablePrefix) {
    return detail::ColdPkExistsAtSnapshot(*table_, txn_, exec_ctx_,
                                          logical_key);
  }

  return get_res.value().has_value();
}

Status PhysicalInsert::ConsumeRowWithOnConflict(
    const std::vector<Value>& excluded_user_row, size_t user_col_count) {
  constexpr int kMaxConflictRetries = 16;

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  // Build the canonical list of ALL non-NULL unique keys this proposed row
  // could insert: non-NULL unique secondary index keys sorted by ascending
  // `index_id` FIRST, followed by `proposed_pk_key` LAST (for keyed tables).
  //
  // Each entry is tagged with `is_arbiter`:
  //   - During normal probing, we lock & probe ONLY `is_arbiter` entries so
  //     a `DO UPDATE` that conflicts on its arbiter does not take unnecessary
  //     locks on unrelated `EXCLUDED` unique index values.
  //   - Before entering Branch B (insert), we ensure EVERY entry in
  //     `all_unique_keys` is locked in canonical order (`unique idx -> pk`) so
  //     concurrent `ON CONFLICT` sessions targeting different arbiters
  //     serialize cleanly instead of racing into commit-time `23505`.
  struct UniqueKeyCandidate {
    bool is_pk = false;
    bool is_arbiter = false;
    std::string key;
    const IndexCatalogEntry* idx = nullptr;
  };

  const uint32_t write_sid = table_->effective_storage_id();
  txn_->RecordStorageTableMapping(write_sid, table_->table_id);

  std::vector<UniqueKeyCandidate> all_unique_keys;
  std::vector<Value> proposed_pk_vals;
  std::string proposed_pk_key;

  if (!table_->has_hidden_rowid) {
    proposed_pk_vals.reserve(table_->pk_col_indices.size());
    for (uint32_t pk_idx : table_->pk_col_indices) {
      proposed_pk_vals.push_back(excluded_user_row[pk_idx]);
    }
    proposed_pk_key =
        KeyCodec::EncodeTableLogicalKey(write_sid, proposed_pk_vals);
  }

  std::vector<size_t> sorted_unique_index_positions;
  for (size_t i = 0; i < table_->indexes.size(); ++i) {
    if (table_->indexes[i].IsInlineIndex() && table_->indexes[i].is_unique) {
      sorted_unique_index_positions.push_back(i);
    }
  }
  std::sort(sorted_unique_index_positions.begin(),
            sorted_unique_index_positions.end(), [this](size_t a, size_t b) {
              return table_->indexes[a].index_id < table_->indexes[b].index_id;
            });

  DataChunk reusable_idx_chunk;
  auto eval_inline_idx =
      [&](const IndexCatalogEntry& idx, std::span<const Value> row,
          std::span<const Value> pk_vals)
      -> Result<std::optional<detail::EncodedIndexRecord>> {
    if (const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(inline_indexes_, idx.index_id);
        compiled != nullptr && !compiled->IsPlainBtree()) {
      return EvalBtreeIndexRecord(*compiled, write_sid, user_schema_types_, row,
                                  pk_vals, exec_ctx_, &reusable_idx_chunk);
    }
    return std::optional<detail::EncodedIndexRecord>{
        detail::EncodeIndexRecordFromRow(write_sid, idx, row, pk_vals)};
  };

  for (size_t idx_pos : sorted_unique_index_positions) {
    const IndexCatalogEntry* idx = &table_->indexes[idx_pos];
    // For non-NULL unique index keys, PK is omitted from the key encoding, so
    // an empty `pk_vals` span is safe even on keyless tables before `_rowid`
    // allocation; if a partial index predicate evaluates to FALSE/NULL or any
    // key is NULL, no unique conflict can occur on this index.
    auto rec_res =
        eval_inline_idx(*idx, excluded_user_row, std::span<const Value>{});
    if (!rec_res.ok()) {
      return rec_res.status();
    }
    if (rec_res.value().has_value() && rec_res.value()->is_unique_non_null) {
      const bool is_arbiter =
          (on_conflict_->arbiter_kind == OnConflictArbiterKind::ANY_UNIQUE) ||
          (on_conflict_->arbiter_kind == OnConflictArbiterKind::UNIQUE_INDEX &&
           idx->index_id == on_conflict_->arbiter_index_id);
      all_unique_keys.push_back(UniqueKeyCandidate{
          false, is_arbiter, std::move(rec_res.value()->key), idx});
    }
  }

  if (!table_->has_hidden_rowid) {
    const bool is_arbiter =
        (on_conflict_->arbiter_kind == OnConflictArbiterKind::ANY_UNIQUE) ||
        (on_conflict_->arbiter_kind == OnConflictArbiterKind::PRIMARY_KEY);
    all_unique_keys.push_back(
        UniqueKeyCandidate{true, is_arbiter, proposed_pk_key, nullptr});
  }

  // Starts false so `DO UPDATE` / `DO NOTHING` conflicts lock only arbiters.
  // Flips to true if Branch B needs an unprobed non-NULL unique index key that
  // precedes an already-held lock in canonical order, triggering a clean
  // rollback-to-mark and canonical lock pass.
  bool lock_all_unique_keys = false;

  for (int attempt = 0; attempt < kMaxConflictRetries; ++attempt) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Capture a single lock undo mark BEFORE probing any arbiter key so
    // `DO NOTHING`, `WHERE`-skipped `DO UPDATE`, or a retry after concurrent
    // delete / lock-order escalation releases every lock cleanly.
    const size_t row_lock_mark = txn_->CaptureLockUndoMark();

    bool conflict_found = false;
    bool intra_stmt_conflict = false;
    const UniqueKeyCandidate* hit_arbiter = nullptr;
    std::string conflict_val;
    std::vector<bool> locked_mask(all_unique_keys.size(), false);

    for (size_t i = 0; i < all_unique_keys.size(); ++i) {
      const UniqueKeyCandidate& cand = all_unique_keys[i];
      if (!lock_all_unique_keys && !cand.is_arbiter) {
        continue;
      }

      if (cand.is_arbiter) {
        auto pending_res = txn_->HasPendingStatementWrite(cand.key);
        if (!pending_res.ok()) {
          return pending_res.status();
        }
        if (pending_res.value()) {
          if (!stmt_vacated_keys_.contains(cand.key)) {
            conflict_found = true;
            intra_stmt_conflict = true;
            hit_arbiter = &cand;
            break;
          }
          // Key was vacated by an earlier row's `DO UPDATE` in this statement;
          // still lock it if `lock_all_unique_keys` is active so Branch B holds
          // its canonical lock.
          if (!lock_all_unique_keys) {
            continue;
          }
        }
      }

      auto lock_res = txn_->AcquireRowLock(
          cand.key, table_->table_id, RowLockMode::EXCLUSIVE,
          LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
      if (!lock_res.ok()) {
        return lock_res.status();
      }
      locked_mask[i] = true;

      if (!cand.is_arbiter) {
        continue;
      }

      // Skip MVCC probe if this key was already vacated in `stmt_write_set_`
      // during this statement (the lock above is only held for Branch B).
      if (stmt_vacated_keys_.contains(cand.key)) {
        auto pending_res = txn_->HasPendingStatementWrite(cand.key);
        if (!pending_res.ok()) {
          return pending_res.status();
        }
        if (pending_res.value()) {
          continue;
        }
      }

      // Always call `txn_->Get` first to record SSI point reads under
      // `SERIALIZABLE` and observe earlier statements of this transaction.
      auto get_res = txn_->Get(cand.key);
      if (!get_res.ok()) {
        return get_res.status();
      }

      auto local_res = txn_->HasLocalWrite(cand.key);
      if (!local_res.ok()) {
        return local_res.status();
      }
      if (!local_res.value()) {
        auto latest_res = txn_->GetLatestCommittedRow(cand.key);
        if (!latest_res.ok()) {
          return latest_res.status();
        }
        const Transaction::LatestCommittedRow& latest = latest_res.value();
        if (latest.exists && latest.commit_ts > txn_->read_ts()) {
          const bool is_effective_tombstone =
              latest.is_tombstone ||
              (table_->IsTieredCold() && cand.is_pk &&
               RowCodec::IsColdPatchTombstone(latest.value));
          if (on_conflict_->action == OnConflictAction::DO_NOTHING) {
            if (!is_effective_tombstone) {
              conflict_found = true;
              hit_arbiter = &cand;
              conflict_val = latest.value;
              break;
            }
            continue;
          }

          if (txn_->isolation_level() != IsolationLevel::READ_COMMITTED) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }
          if (!is_effective_tombstone) {
            conflict_found = true;
            hit_arbiter = &cand;
            conflict_val = latest.value;
            break;
          }
          // Concurrent `DELETE` left a tombstone: no conflict on this key.
          continue;
        }
      }

      if (table_->IsTieredCold() && cand.is_pk) {
        if (get_res.value().has_value()) {
          if (RowCodec::IsColdPatchTombstone(*get_res.value())) {
            continue;
          }
          conflict_found = true;
          hit_arbiter = &cand;
          conflict_val = std::move(*get_res.value());
          break;
        }
        auto cold_hit = detail::ColdPkExistsAtSnapshot(*table_, txn_, exec_ctx_,
                                                       cand.key);
        if (!cold_hit.ok()) {
          return cold_hit.status();
        }
        if (cold_hit.value()) {
          conflict_found = true;
          hit_arbiter = &cand;
          conflict_val.clear();
          break;
        }
        continue;
      }

      if (get_res.value().has_value()) {
        conflict_found = true;
        hit_arbiter = &cand;
        conflict_val = std::move(*get_res.value());
        break;
      }
    }

    // -------------------------------------------------------------------------
    // Branch A: Arbiter Conflict Detected (`DO NOTHING` or `DO UPDATE`)
    // -------------------------------------------------------------------------
    if (conflict_found) {
      if (on_conflict_->action == OnConflictAction::DO_NOTHING) {
        if (!intra_stmt_conflict && !hit_arbiter->is_pk) {
          // A unique secondary index conflict may point to a row currently
          // locked by an uncommitted `DELETE` or `UPDATE` (which holds `PK`
          // without locking secondary index keys to avoid AB-BA deadlocks).
          // Lock `conflict_pk_key` in canonical `idx -> pk` order and confirm
          // the row is still live and still maps to `hit_arbiter->key`; if a
          // concurrent `DELETE`/`UPDATE` vacated it, release locks and retry.
          const IndexCatalogEntry& idx = *hit_arbiter->idx;
          std::vector<LogicalType> idx_types;
          std::vector<bool> idx_desc;
          idx_types.reserve(idx.key_columns.size());
          idx_desc.reserve(idx.key_columns.size());
          for (const IndexColumnDef& kc : idx.key_columns) {
            idx_types.push_back(kc.KeyType(*table_));
            idx_desc.push_back(kc.is_desc);
          }

          auto dec_idx = KeyCodec::DecodeIndexEntry(
              hit_arbiter->key, conflict_val, /*is_unique=*/true, idx_types,
              idx_desc, pk_types_);
          if (!dec_idx.ok()) {
            return dec_idx.status();
          }

          const std::string conflict_pk_key = KeyCodec::EncodeTableLogicalKey(
              write_sid, dec_idx.value().pk_vals);
          auto pk_lock = txn_->AcquireRowLock(
              conflict_pk_key, table_->table_id, RowLockMode::EXCLUSIVE,
              LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
          if (!pk_lock.ok()) {
            return pk_lock.status();
          }

          std::optional<std::string> live_row_bytes;
          bool live_from_latest = false;
          uint64_t live_commit_ts = 0;
          auto pk_local = txn_->HasLocalWrite(conflict_pk_key);
          if (!pk_local.ok()) {
            return pk_local.status();
          }
          if (pk_local.value()) {
            auto pk_get = txn_->Get(conflict_pk_key);
            if (!pk_get.ok()) {
              return pk_get.status();
            }
            live_row_bytes = std::move(pk_get.value());
          } else {
            auto pk_latest = txn_->GetLatestCommittedRow(conflict_pk_key);
            if (!pk_latest.ok()) {
              return pk_latest.status();
            }
            if (pk_latest.value().exists && !pk_latest.value().is_tombstone) {
              live_row_bytes = pk_latest.value().value;
              live_from_latest = true;
              live_commit_ts = pk_latest.value().commit_ts;
            }
          }

          if (!live_row_bytes.has_value()) {
            txn_->RollbackLocksToMark(row_lock_mark);
            continue;
          }

          Result<std::vector<Value>> dec_row = Status::Ok();
          if (live_from_latest && live_commit_ts > txn_->read_ts()) {
            SnapshotToastResolver snap_resolver(
                txn_->storage_access(),
                std::max(live_commit_ts, txn_->read_ts()));
            dec_row = DecodeTableRow(*table_, *live_row_bytes,
                                     full_schema_types_, all_col_indices_,
                                     &snap_resolver);
          } else {
            TxnToastResolver txn_resolver(txn_, /*include_statement=*/false);
            dec_row = DecodeTableRow(*table_, *live_row_bytes,
                                     full_schema_types_, all_col_indices_,
                                     &txn_resolver);
          }
          if (!dec_row.ok()) {
            return dec_row.status();
          }
          auto verify_res = eval_inline_idx(idx, dec_row.value(),
                                            dec_idx.value().pk_vals);
          if (!verify_res.ok()) {
            return verify_res.status();
          }
          if (!verify_res.value().has_value() ||
              !verify_res.value()->is_unique_non_null ||
              verify_res.value()->key != hit_arbiter->key) {
            txn_->RollbackLocksToMark(row_lock_mark);
            continue;
          }
        }

        txn_->RollbackLocksToMark(row_lock_mark);
        return Status::Ok();
      }

      if (intra_stmt_conflict) {
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "ON CONFLICT DO UPDATE command cannot affect row a second time");
      }

      // Resolve the conflicting row's clustered PK key.
      std::string conflict_pk_key;
      if (hit_arbiter->is_pk) {
        conflict_pk_key = hit_arbiter->key;
      } else {
        const IndexCatalogEntry& idx = *hit_arbiter->idx;
        std::vector<LogicalType> idx_types;
        std::vector<bool> idx_desc;
        idx_types.reserve(idx.key_columns.size());
        idx_desc.reserve(idx.key_columns.size());
        for (const IndexColumnDef& kc : idx.key_columns) {
          idx_types.push_back(kc.KeyType(*table_));
          idx_desc.push_back(kc.is_desc);
        }

        auto dec_idx = KeyCodec::DecodeIndexEntry(
            hit_arbiter->key, conflict_val, /*is_unique=*/true, idx_types,
            idx_desc, pk_types_);
        if (!dec_idx.ok()) {
          return dec_idx.status();
        }

        conflict_pk_key =
            KeyCodec::EncodeTableLogicalKey(write_sid, dec_idx.value().pk_vals);

        auto pk_lock = txn_->AcquireRowLock(
            conflict_pk_key, table_->table_id, RowLockMode::EXCLUSIVE,
            LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
        if (!pk_lock.ok()) {
          return pk_lock.status();
        }
      }

      // Guard against affecting the same existing row twice in one statement.
      auto pk_pending = txn_->HasPendingStatementWrite(conflict_pk_key);
      if (!pk_pending.ok()) {
        return pk_pending.status();
      }
      if (stmt_touched_pks_.contains(conflict_pk_key) ||
          (pk_pending.value() &&
           !stmt_vacated_keys_.contains(conflict_pk_key))) {
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "ON CONFLICT DO UPDATE command cannot affect row a second time");
      }

      // Post-lock MVCC / EPQ verification on `conflict_pk_key`.
      auto epq_res = detail::CheckPostLockRow(
          *table_, full_schema_types_, all_col_indices_, conflict_pk_key,
          /*allow_single_table_epq=*/true, /*epq_predicate=*/nullptr, txn_,
          exec_ctx_);
      if (!epq_res.ok()) {
        return epq_res.status();
      }
      if (epq_res.value().action == detail::PostLockCheckAction::SKIP_ROW) {
        // Conflicting row was concurrently deleted before we locked its PK:
        // release locks and retry so this row can insert cleanly.
        txn_->RollbackLocksToMark(row_lock_mark);
        continue;
      }

      std::vector<Value> existing_full_row;
      std::string existing_raw_row;
      std::optional<uint64_t> epq_conflict_ts;
      if (epq_res.value().action == detail::PostLockCheckAction::REFRESHED) {
        epq_conflict_ts = epq_res.value().commit_ts;
        existing_full_row = std::move(epq_res.value().fresh_row);
        existing_raw_row = std::move(epq_res.value().fresh_raw_row);
      } else if (table_->IsTieredCold()) {
        auto cold_row = detail::FetchColdRowForPostLockUpdate(
            *table_, txn_, exec_ctx_, conflict_pk_key, all_col_indices_,
            &existing_full_row, &existing_raw_row);
        if (!cold_row.ok()) {
          return cold_row.status();
        }
        if (!cold_row.value()) {
          txn_->RollbackLocksToMark(row_lock_mark);
          continue;
        }
      } else {
        auto cur_row_res = txn_->Get(conflict_pk_key);
        if (!cur_row_res.ok()) {
          return cur_row_res.status();
        }
        if (!cur_row_res.value().has_value()) {
          txn_->RollbackLocksToMark(row_lock_mark);
          continue;
        }
        existing_raw_row = std::move(*cur_row_res.value());
        TxnToastResolver txn_resolver(txn_, /*include_statement=*/false);
        auto dec_row = DecodeTableRow(*table_, existing_raw_row,
                                      full_schema_types_, all_col_indices_,
                                      &txn_resolver);
        if (!dec_row.ok()) {
          return dec_row.status();
        }
        existing_full_row = std::move(dec_row.value());
      }

      std::vector<Value> old_pk_vals;
      old_pk_vals.reserve(table_->pk_col_indices.size());
      for (uint32_t pk_idx : table_->pk_col_indices) {
        old_pk_vals.push_back(existing_full_row[pk_idx]);
      }

      // If we resolved via a unique secondary index, confirm the locked fresh
      // row STILL matches `hit_arbiter->key` (a concurrent UPDATE might have
      // moved its unique column to another value before we locked its PK).
      if (!hit_arbiter->is_pk) {
        auto verify_res = eval_inline_idx(*hit_arbiter->idx, existing_full_row,
                                          old_pk_vals);
        if (!verify_res.ok()) {
          return verify_res.status();
        }
        if (!verify_res.value().has_value() ||
            !verify_res.value()->is_unique_non_null ||
            verify_res.value()->key != hit_arbiter->key) {
          txn_->RollbackLocksToMark(row_lock_mark);
          continue;
        }
      }

      // Populate reusable 1-row `[existing_user || excluded_user]` DataChunk.
      if (!conflict_chunk_initialized_) {
        conflict_chunk_.Initialize(conflict_schema_types_, 1);
        conflict_chunk_initialized_ = true;
      }
      conflict_chunk_.Reset();
      for (size_t c = 0; c < user_col_count; ++c) {
        conflict_chunk_.data(c).SetValue(0, existing_full_row[c]);
        conflict_chunk_.data(user_col_count + c)
            .SetValue(0, excluded_user_row[c]);
      }
      conflict_chunk_.SetCardinality(1);

      // Evaluate optional `DO UPDATE ... WHERE` filter.
      if (on_conflict_->where_expr != nullptr) {
        Vector pred_vec(LogicalType{TypeId::BOOLEAN}, 1);
        if (Status st = ExpressionExecutor::Evaluate(*on_conflict_->where_expr,
                                                     conflict_chunk_, &pred_vec,
                                                     exec_ctx_);
            !st.ok()) {
          return st;
        }
        const Value pv = pred_vec.GetValue(0);
        if (pv.IsNull() || !pv.GetBool()) {
          txn_->RollbackLocksToMark(row_lock_mark);
          return Status::Ok();
        }
      }

      // Initialize `updated_full_row` from `existing_full_row` so untouched
      // columns and hidden `_rowid` (on keyless tables) are preserved intact.
      std::vector<Value> updated_full_row = existing_full_row;
      for (const PhysicalUpdateAssignment& assign : on_conflict_->assignments) {
        const LogicalType target_type = table_->columns[assign.col_idx].type;
        Vector val_vec(target_type, 1);
        if (Status st = ExpressionExecutor::Evaluate(
                *assign.value, conflict_chunk_, &val_vec, exec_ctx_);
            !st.ok()) {
          return st;
        }
        Value v = val_vec.GetValue(0);
        if (v.IsNull() && v.Type().id == TypeId::SQL_NULL) {
          v = Value::Null(target_type);
        }
        updated_full_row[assign.col_idx] = std::move(v);
      }

      // Recompute `GENERATED ALWAYS AS (...) STORED` columns from the updated
      // base columns strictly before `NOT NULL`, `CHECK`, and PK/index locking.
      if (Status gen_st = detail::EvaluateGeneratedColumns(
              *table_, generated_cols_, user_schema_types_, &updated_full_row,
              exec_ctx_);
          !gen_st.ok()) {
        return gen_st;
      }

      // Enforce `NOT NULL` (`23502`) on all updated columns.
      for (size_t c = 0; c < table_->columns.size(); ++c) {
        const ColumnDef& col_def = table_->columns[c];
        if (!col_def.nullable && updated_full_row[c].IsNull()) {
          return Status::Error(SqlState::NOT_NULL_VIOLATION,
                               "null value in column \"" + col_def.name +
                                   "\" of relation \"" + table_->table_name +
                                   "\" violates not-null constraint");
        }
      }

      // Enforce table `CHECK` constraints (`23514`) on the `DO UPDATE` result
      // row immediately after `NOT NULL` checks and before PK/index locking.
      if (Status chk_st = detail::EvaluateCheckConstraints(
              *table_, check_constraints_, user_schema_types_, updated_full_row,
              exec_ctx_);
          !chk_st.ok()) {
        return chk_st;
      }
      if (Status part_st = detail::EvaluatePartitionBoundConstraint(
              *table_, updated_full_row, catalog_, txn_);
          !part_st.ok()) {
        // When invoked via `PhysicalPartitionInsert`, a `DO UPDATE` that moves
        // the row outside this child partition's bound deletes the old row
        // (and its old indexes / TOAST blobs / incoming FKs) from this source
        // child and routes the detoasted `updated_full_row` to its destination
        // partition as a plain no-conflict insert (`23505` on dest collision).
        if (cross_partition_move_cb_ == nullptr ||
            part_st.sql_state() != SqlState::CHECK_VIOLATION) {
          return part_st;
        }

        // Delete old base row, old TOAST blobs, and all old inline index keys
        // in source child `table_`.
        if (Status blob_st = detail::BufferDeleteRowExternalBlobs(
                *table_, existing_raw_row, txn_);
            !blob_st.ok()) {
          return blob_st;
        }
        if (Status del_st =
                detail::BufferTableRowDelete(*table_, conflict_pk_key, txn_);
            !del_st.ok()) {
          return del_st;
        }
        detail::RecordCaggDirtyTableRow(txn_, catalog_, *table_,
                                        existing_full_row);
        if (epq_conflict_ts.has_value()) {
          if (Status c_st = txn_->RecordReadCommittedConflictTs(
                  conflict_pk_key, *epq_conflict_ts);
              !c_st.ok()) {
            return c_st;
          }
        }
        stmt_vacated_keys_.insert(conflict_pk_key);
        stmt_touched_pks_.insert(conflict_pk_key);

        for (const IndexCatalogEntry& idx : table_->indexes) {
          if (!idx.IsInlineIndex()) {
            continue;
          }
          if (idx.IsGin()) {
            const CompiledInlineIndex* compiled =
                FindCompiledInlineIndex(inline_indexes_, idx.index_id);
            if (compiled == nullptr) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "PhysicalInsert DO UPDATE cross-partition move: missing "
                  "CompiledInlineIndex for GIN index");
            }
            auto old_keys_res = EvalGinIndexKeys(*compiled, user_schema_types_,
                                                 existing_full_row, exec_ctx_,
                                                 &reusable_idx_chunk);
            if (!old_keys_res.ok()) {
              return old_keys_res.status();
            }
            for (const std::string& gk : old_keys_res.value()) {
              std::string old_gk = KeyCodec::EncodeGinIndexKey(
                  write_sid, idx.index_id, gk, old_pk_vals);
              if (Status d_st = txn_->BufferDelete(old_gk); !d_st.ok()) {
                return d_st;
              }
              if (epq_conflict_ts.has_value()) {
                if (Status c_st = txn_->RecordReadCommittedConflictTs(
                        old_gk, *epq_conflict_ts);
                    !c_st.ok()) {
                  return c_st;
                }
              }
              stmt_vacated_keys_.insert(std::move(old_gk));
            }
            continue;
          }
          auto old_res = eval_inline_idx(idx, existing_full_row, old_pk_vals);
          if (!old_res.ok()) {
            return old_res.status();
          }
          if (old_res.value().has_value()) {
            std::string old_k = std::move(old_res.value()->key);
            if (Status d_st = txn_->BufferDelete(old_k); !d_st.ok()) {
              return d_st;
            }
            if (epq_conflict_ts.has_value()) {
              if (Status c_st = txn_->RecordReadCommittedConflictTs(
                      old_k, *epq_conflict_ts);
                  !c_st.ok()) {
                return c_st;
              }
            }
            stmt_vacated_keys_.insert(std::move(old_k));
          }
        }

        if (fk_enforcer_ != nullptr && has_incoming_fks_) {
          if (Status fk_st =
                  fk_enforcer_->RecordParentDelete(table_, existing_full_row);
              !fk_st.ok()) {
            return fk_st;
          }
        }

        // Route the moved row to its destination child partition (which
        // increments its own `rows_inserted_` and appends `RETURNING`).
        return cross_partition_move_cb_(
            std::span<const Value>(updated_full_row.data(), user_col_count));
      }

      std::vector<Value> new_pk_vals;
      const std::string new_pk_key = detail::EncodePkFromRowValues(
          *table_, updated_full_row, &new_pk_vals);

      // Stage and validate all secondary/unique index mutations FIRST (in
      // ascending `index_id` order), acquiring `EXCLUSIVE` locks on newly
      // produced non-NULL unique index keys BEFORE locking a changed
      // `new_pk_key`, preserving canonical `unique idx -> pk` lock ordering
      // across concurrent `ON CONFLICT` sessions.
      struct StagedIndexMutation {
        bool delete_old = false;
        bool put_new = false;
        WriteIntent put_intent = WriteIntent::UPDATE_OR_DELETE;
        std::string old_key;
        std::string new_key;
        std::string new_val;
      };
      std::vector<StagedIndexMutation> idx_muts;
      idx_muts.reserve(table_->indexes.size());

      std::vector<size_t> sorted_all_index_positions;
      sorted_all_index_positions.reserve(table_->indexes.size());
      for (size_t i = 0; i < table_->indexes.size(); ++i) {
        if (table_->indexes[i].IsInlineIndex()) {
          sorted_all_index_positions.push_back(i);
        }
      }
      std::sort(sorted_all_index_positions.begin(),
                sorted_all_index_positions.end(), [this](size_t a, size_t b) {
                  return table_->indexes[a].index_id <
                         table_->indexes[b].index_id;
                });

      for (size_t idx_pos : sorted_all_index_positions) {
        const IndexCatalogEntry& idx = table_->indexes[idx_pos];
        if (idx.IsGin()) {
          const CompiledInlineIndex* compiled =
              FindCompiledInlineIndex(inline_indexes_, idx.index_id);
          if (compiled == nullptr) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "PhysicalInsert DO UPDATE: missing CompiledInlineIndex for GIN "
                "index");
          }
          auto old_keys_res =
              EvalGinIndexKeys(*compiled, user_schema_types_, existing_full_row,
                               exec_ctx_, &reusable_idx_chunk);
          if (!old_keys_res.ok()) {
            return old_keys_res.status();
          }
          auto new_keys_res =
              EvalGinIndexKeys(*compiled, user_schema_types_, updated_full_row,
                               exec_ctx_, &reusable_idx_chunk);
          if (!new_keys_res.ok()) {
            return new_keys_res.status();
          }
          const auto& old_keys = old_keys_res.value();
          const auto& new_keys = new_keys_res.value();

          if (new_pk_key == conflict_pk_key) {
            size_t i = 0;
            size_t j = 0;
            while (i < old_keys.size() && j < new_keys.size()) {
              const int cmp = old_keys[i].compare(new_keys[j]);
              if (cmp == 0) {
                ++i;
                ++j;
                continue;
              }
              if (cmp < 0) {
                idx_muts.push_back(StagedIndexMutation{
                    /*delete_old=*/true,
                    /*put_new=*/false,
                    WriteIntent::INSERT,
                    KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id,
                                                old_keys[i], old_pk_vals),
                    std::string{},
                    std::string{},
                });
                ++i;
              } else {
                idx_muts.push_back(StagedIndexMutation{
                    /*delete_old=*/false,
                    /*put_new=*/true,
                    WriteIntent::INSERT,
                    std::string{},
                    KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id,
                                                new_keys[j], new_pk_vals),
                    std::string{},
                });
                ++j;
              }
            }
            while (i < old_keys.size()) {
              idx_muts.push_back(StagedIndexMutation{
                  /*delete_old=*/true,
                  /*put_new=*/false,
                  WriteIntent::INSERT,
                  KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id,
                                              old_keys[i], old_pk_vals),
                  std::string{},
                  std::string{},
              });
              ++i;
            }
            while (j < new_keys.size()) {
              idx_muts.push_back(StagedIndexMutation{
                  /*delete_old=*/false,
                  /*put_new=*/true,
                  WriteIntent::INSERT,
                  std::string{},
                  KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id,
                                              new_keys[j], new_pk_vals),
                  std::string{},
              });
              ++j;
            }
          } else {
            for (const std::string& gk : old_keys) {
              idx_muts.push_back(StagedIndexMutation{
                  /*delete_old=*/true,
                  /*put_new=*/false,
                  WriteIntent::INSERT,
                  KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk,
                                              old_pk_vals),
                  std::string{},
                  std::string{},
              });
            }
            for (const std::string& gk : new_keys) {
              idx_muts.push_back(StagedIndexMutation{
                  /*delete_old=*/false,
                  /*put_new=*/true,
                  WriteIntent::INSERT,
                  std::string{},
                  KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk,
                                              new_pk_vals),
                  std::string{},
              });
            }
          }
          continue;
        }

        auto old_res = eval_inline_idx(idx, existing_full_row, old_pk_vals);
        if (!old_res.ok()) {
          return old_res.status();
        }
        auto new_res = eval_inline_idx(idx, updated_full_row, new_pk_vals);
        if (!new_res.ok()) {
          return new_res.status();
        }
        std::optional<detail::EncodedIndexRecord> old_opt =
            std::move(old_res).value();
        std::optional<detail::EncodedIndexRecord> new_opt =
            std::move(new_res).value();

        if (!old_opt.has_value() && !new_opt.has_value()) {
          continue;
        }

        const bool key_changed = !old_opt.has_value() || !new_opt.has_value() ||
                                 old_opt->key != new_opt->key;
        if (key_changed) {
          if (new_opt.has_value() && new_opt->is_unique_non_null) {
            auto dst_idx_lock = txn_->AcquireRowLock(
                new_opt->key, table_->table_id, RowLockMode::EXCLUSIVE,
                LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
            if (!dst_idx_lock.ok()) {
              return dst_idx_lock.status();
            }

            auto exists = KeyExistsForInsertCheck(new_opt->key);
            if (!exists.ok()) {
              return exists.status();
            }
            if (exists.value()) {
              return Status::Error(
                  SqlState::UNIQUE_VIOLATION,
                  "duplicate key value violates unique constraint \"" +
                      idx.index_name + "\"");
            }
          }
          idx_muts.push_back(StagedIndexMutation{
              /*delete_old=*/old_opt.has_value(),
              /*put_new=*/new_opt.has_value(),
              WriteIntent::INSERT,
              old_opt.has_value() ? std::move(old_opt->key) : std::string{},
              new_opt.has_value() ? std::move(new_opt->key) : std::string{},
              new_opt.has_value() ? std::move(new_opt->val) : std::string{},
          });
        } else if (old_opt->val != new_opt->val) {
          // PK changed while a non-NULL unique index's columns stayed
          // unchanged: rewrite the value so its embedded `pk_vals` points to
          // `new_pk_key` instead of the tombstoned `conflict_pk_key`.
          idx_muts.push_back(StagedIndexMutation{
              /*delete_old=*/false,
              /*put_new=*/true,
              WriteIntent::UPDATE_OR_DELETE,
              std::move(old_opt->key),
              std::move(new_opt->key),
              std::move(new_opt->val),
          });
        }
      }

      // Lock and validate changed destination PK AFTER destination unique index
      // keys (canonical `unique idx -> pk` order).
      if (new_pk_key != conflict_pk_key) {
        auto dst_pk_lock = txn_->AcquireRowLock(
            new_pk_key, table_->table_id, RowLockMode::EXCLUSIVE,
            LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
        if (!dst_pk_lock.ok()) {
          return dst_pk_lock.status();
        }

        auto exists = KeyExistsForInsertCheck(new_pk_key);
        if (!exists.ok()) {
          return exists.status();
        }
        if (exists.value()) {
          return Status::Error(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint \"" +
                  table_->table_name + "_pkey\"");
        }
      }

      // Buffer PK mutation into `stmt_write_set_`, preserving unmodified TOAST
      // pointers verbatim and tombstoning any replaced external `cf_blob` keys.
      std::vector<PreservedToastCell> preserved_toast;
      std::vector<std::string> old_blobs_to_delete;
      if (table_->HasToastEligibleColumn()) {
        std::vector<uint8_t> modified_mask(table_->columns.size(), 0u);
        for (const PhysicalUpdateAssignment& assign :
             on_conflict_->assignments) {
          if (assign.col_idx < modified_mask.size()) {
            modified_mask[assign.col_idx] = 1u;
          }
        }
        for (const CompiledGeneratedCol& gc : generated_cols_) {
          if (gc.col_idx < modified_mask.size()) {
            modified_mask[gc.col_idx] = 1u;
          }
        }
        if (Status st = detail::AnalyzeOldRowToastCells(
                *table_, full_schema_types_, existing_raw_row, modified_mask,
                &preserved_toast, &old_blobs_to_delete);
            !st.ok()) {
          return st;
        }
      }

      auto encoded_updated_res = detail::EncodeTableRowWithToastAndStageBlobs(
          *table_, updated_full_row, txn_, preserved_toast);
      if (!encoded_updated_res.ok()) {
        return encoded_updated_res.status();
      }
      std::string encoded_updated = std::move(encoded_updated_res).value();

      for (std::string& old_blob_key : old_blobs_to_delete) {
        if (Status st = txn_->BufferDelete(std::move(old_blob_key)); !st.ok()) {
          return st;
        }
      }

      if (new_pk_key != conflict_pk_key) {
        if (Status st =
                detail::BufferTableRowDelete(*table_, conflict_pk_key, txn_);
            !st.ok()) {
          return st;
        }
        if (epq_conflict_ts.has_value()) {
          if (Status st = txn_->RecordReadCommittedConflictTs(conflict_pk_key,
                                                              *epq_conflict_ts);
              !st.ok()) {
            return st;
          }
        }
        if (Status st = txn_->BufferPut(new_pk_key, std::move(encoded_updated),
                                        WriteIntent::INSERT);
            !st.ok()) {
          return st;
        }
        stmt_vacated_keys_.insert(conflict_pk_key);
        stmt_vacated_keys_.erase(new_pk_key);
      } else {
        if (Status st =
                txn_->BufferPut(conflict_pk_key, std::move(encoded_updated),
                                WriteIntent::UPDATE_OR_DELETE);
            !st.ok()) {
          return st;
        }
        if (epq_conflict_ts.has_value()) {
          if (Status st = txn_->RecordReadCommittedConflictTs(conflict_pk_key,
                                                              *epq_conflict_ts);
              !st.ok()) {
            return st;
          }
        }
        stmt_vacated_keys_.erase(conflict_pk_key);
      }
      detail::RecordCaggDirtyTableRowPair(txn_, catalog_, *table_,
                                          existing_full_row, updated_full_row);

      // Buffer all staged index mutations.
      for (StagedIndexMutation& m : idx_muts) {
        if (m.delete_old) {
          if (Status st = txn_->BufferDelete(m.old_key); !st.ok()) {
            return st;
          }
          if (epq_conflict_ts.has_value()) {
            if (Status st = txn_->RecordReadCommittedConflictTs(
                    m.old_key, *epq_conflict_ts);
                !st.ok()) {
              return st;
            }
          }
          stmt_vacated_keys_.insert(m.old_key);
        }
        if (m.put_new) {
          if (Status st = txn_->BufferPut(m.new_key, std::move(m.new_val),
                                          m.put_intent);
              !st.ok()) {
            return st;
          }
          if (!m.delete_old && epq_conflict_ts.has_value()) {
            if (Status st = txn_->RecordReadCommittedConflictTs(
                    m.new_key, *epq_conflict_ts);
                !st.ok()) {
              return st;
            }
          }
          stmt_vacated_keys_.erase(m.new_key);
        }
      }

      stmt_touched_pks_.insert(conflict_pk_key);
      stmt_touched_pks_.insert(new_pk_key);

      if (fk_enforcer_ != nullptr) {
        if (!table_->foreign_keys.empty()) {
          if (Status st =
                  fk_enforcer_->RecordChildRow(table_, updated_full_row);
              !st.ok()) {
            return st;
          }
        }
        if (has_incoming_fks_) {
          if (Status st = fk_enforcer_->RecordParentUpdate(
                  table_, existing_full_row, updated_full_row);
              !st.ok()) {
            return st;
          }
        }
      }

      if (returning_state_ != nullptr) {
        if (Status st = returning_state_->AppendRow(std::span<const Value>(
                updated_full_row.data(), user_col_count));
            !st.ok()) {
          return st;
        }
      }

      ++rows_inserted_;
      return Status::Ok();
    }

    // -------------------------------------------------------------------------
    // Branch B: No Arbiter Conflict — Normal Insert
    // -------------------------------------------------------------------------
    // Before allocating `_rowid` or buffering `WriteIntent::INSERT`, ensure
    // EVERY non-NULL unique key of the proposed row (`all_unique_keys`) holds
    // an `EXCLUSIVE` lock in canonical `unique idx (asc index_id) -> pk` order:
    //   - If an unlocked key precedes an already-locked key (e.g., we probed
    //     `PK` first and now need a non-arbiter unique secondary index key),
    //     roll back to `row_lock_mark`, enable `lock_all_unique_keys`, and
    //     retry so all locks are acquired in strict canonical order without
    //     AB-BA deadlocks.
    //   - If every unlocked key follows all already-locked keys (e.g., we
    //     probed `idx` and only `proposed_pk_key` at the tail is unlocked),
    //     acquire the remaining keys directly in canonical order.
    if (!lock_all_unique_keys) {
      size_t highest_locked = 0;
      bool any_locked = false;
      bool needs_canonical_restart = false;

      for (size_t i = 0; i < all_unique_keys.size(); ++i) {
        if (locked_mask[i]) {
          highest_locked = i;
          any_locked = true;
        }
      }
      if (any_locked) {
        for (size_t i = 0; i < highest_locked; ++i) {
          if (!locked_mask[i]) {
            needs_canonical_restart = true;
            break;
          }
        }
      }

      if (needs_canonical_restart) {
        txn_->RollbackLocksToMark(row_lock_mark);
        lock_all_unique_keys = true;
        continue;
      }

      for (size_t i = 0; i < all_unique_keys.size(); ++i) {
        if (!locked_mask[i]) {
          auto lock_res = txn_->AcquireRowLock(
              all_unique_keys[i].key, table_->table_id, RowLockMode::EXCLUSIVE,
              LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
          if (!lock_res.ok()) {
            return lock_res.status();
          }
          locked_mask[i] = true;
        }
      }
    }

    std::vector<Value> full_row_values = excluded_user_row;
    if (table_->has_hidden_rowid) {
      auto rowid_res = catalog_->AllocateRowId(table_->table_id, txn_);
      if (!rowid_res.ok()) {
        return rowid_res.status();
      }
      full_row_values.push_back(Value::MakeInt8(rowid_res.value()));
    }

    std::vector<Value> pk_vals;
    const std::string pk_key =
        detail::EncodePkFromRowValues(*table_, full_row_values, &pk_vals);

    // Check PK uniqueness (raises `23505` if a non-arbiter PK collides).
    auto pk_exists = KeyExistsForInsertCheck(pk_key);
    if (!pk_exists.ok()) {
      return pk_exists.status();
    }
    if (pk_exists.value()) {
      return Status::Error(SqlState::UNIQUE_VIOLATION,
                           "duplicate key value violates unique constraint \"" +
                               table_->table_name + "_pkey\"");
    }

    // Build and check all secondary/unique index entries (after `_rowid` is
    // allocated for keyless tables).
    struct StagedIndexPut {
      std::string key;
      std::string value;
    };
    std::vector<StagedIndexPut> staged_index_puts;
    staged_index_puts.reserve(table_->indexes.size());

    for (const IndexCatalogEntry& idx : table_->indexes) {
      if (!idx.IsInlineIndex()) {
        continue;
      }
      if (idx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(inline_indexes_, idx.index_id);
        if (compiled == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalInsert upsert: missing CompiledInlineIndex for GIN "
              "index");
        }
        auto keys_res =
            EvalGinIndexKeys(*compiled, user_schema_types_, full_row_values,
                             exec_ctx_, &reusable_idx_chunk);
        if (!keys_res.ok()) {
          return keys_res.status();
        }
        for (const std::string& gk : keys_res.value()) {
          staged_index_puts.push_back(StagedIndexPut{
              KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk, pk_vals),
              std::string{}});
        }
        continue;
      }
      auto rec_res = eval_inline_idx(idx, full_row_values, pk_vals);
      if (!rec_res.ok()) {
        return rec_res.status();
      }
      if (!rec_res.value().has_value()) {
        continue;
      }
      detail::EncodedIndexRecord rec = std::move(*rec_res.value());
      if (rec.is_unique_non_null) {
        auto idx_exists = KeyExistsForInsertCheck(rec.key);
        if (!idx_exists.ok()) {
          return idx_exists.status();
        }
        if (idx_exists.value()) {
          return Status::Error(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint \"" +
                  idx.index_name + "\"");
        }
      }
      staged_index_puts.push_back(
          StagedIndexPut{std::move(rec.key), std::move(rec.val)});
    }

    auto encoded_res = detail::EncodeTableRowWithToastAndStageBlobs(
        *table_, full_row_values, txn_);
    if (!encoded_res.ok()) {
      return encoded_res.status();
    }
    std::string encoded_row = std::move(encoded_res).value();
    if (Status st = txn_->BufferPut(pk_key, std::move(encoded_row),
                                    WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
    stmt_vacated_keys_.erase(pk_key);
    detail::RecordCaggDirtyTableRow(txn_, catalog_, *table_, full_row_values);

    for (StagedIndexPut& idx_put : staged_index_puts) {
      if (Status st = txn_->BufferPut(idx_put.key, std::move(idx_put.value),
                                      WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
      stmt_vacated_keys_.erase(idx_put.key);
    }

    stmt_touched_pks_.insert(pk_key);

    if (fk_enforcer_ != nullptr && !table_->foreign_keys.empty()) {
      if (Status st = fk_enforcer_->RecordChildRow(table_, full_row_values);
          !st.ok()) {
        return st;
      }
    }

    if (returning_state_ != nullptr) {
      if (Status st = returning_state_->AppendRow(
              std::span<const Value>(full_row_values.data(), user_col_count));
          !st.ok()) {
        return st;
      }
    }

    ++rows_inserted_;
    return Status::Ok();
  }

  return Status::Error(
      SqlState::SERIALIZATION_FAILURE,
      "could not serialize access due to repeated concurrent ON CONFLICT "
      "modifications");
}

Result<SinkResult> PhysicalInsert::Consume(const DataChunk& chunk) {
  if (table_ == nullptr || txn_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalInsert::Consume called with null table, txn, or catalog");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  // Reject DML writes under `REPEATABLE READ` / `SERIALIZABLE` if any DDL
  // (`ALTER TABLE`, `CREATE/DROP INDEX`, `ADD CHECK/FK`, `TRUNCATE`, `DROP`,
  // `RENAME`) modified or dropped `table_` strictly after `txn_->read_ts()`.
  if (Status st = catalog_->CheckTableWriteCompatible(table_->table_id, *txn_);
      !st.ok()) {
    return st;
  }

  // Reject writes under `REPEATABLE READ` / `SERIALIZABLE` if a concurrent
  // `TRUNCATE TABLE` committed strictly after `txn_->read_ts()` (swapping the
  // physical `storage_id`), preserving snapshot isolation semantics.
  if (!table_->IsAppendOnly() &&
      txn_->isolation_level() != IsolationLevel::READ_COMMITTED &&
      table_->effective_storage_id_for_read_ts(txn_->read_ts()) !=
          table_->effective_storage_id()) {
    return Status::Error(SqlState::SERIALIZATION_FAILURE,
                         "could not serialize access due to concurrent update");
  }

  const size_t total_cols = table_->columns.size();
  const size_t user_col_count = (table_->has_hidden_rowid && total_cols > 0)
                                    ? (total_cols - 1)
                                    : total_cols;

  if (chunk.column_count() != user_col_count) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalInsert::Consume: chunk width does not match user columns");
  }

  std::vector<Value> full_row_values;
  std::vector<Value> pk_values;
  std::vector<Value> idx_values;
  std::vector<bool> idx_is_desc;

  struct StagedIndexPut {
    std::string key;
    std::string value;
  };
  std::vector<StagedIndexPut> staged_index_puts;

  for (size_t r = 0; r < chunk.size(); ++r) {
    full_row_values.clear();
    full_row_values.reserve(total_cols);

    // 1. Extract user column values, evaluate `GENERATED STORED` columns, and
    //    then enforce `NOT NULL` constraints (`23502`) across all user columns.
    for (size_t c = 0; c < user_col_count; ++c) {
      const ColumnDef& col_def = table_->columns[c];
      Value val = chunk.data(c).GetValue(r);

      if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
        val = Value::Null(col_def.type);
      }

      full_row_values.push_back(std::move(val));
    }

    if (Status gen_st = detail::EvaluateGeneratedColumns(
            *table_, generated_cols_, user_schema_types_, &full_row_values,
            exec_ctx_);
        !gen_st.ok()) {
      return gen_st;
    }

    for (size_t c = 0; c < user_col_count; ++c) {
      const ColumnDef& col_def = table_->columns[c];
      if (!col_def.nullable && full_row_values[c].IsNull()) {
        return Status::Error(SqlState::NOT_NULL_VIOLATION,
                             "null value in column \"" + col_def.name +
                                 "\" of relation \"" + table_->table_name +
                                 "\" violates not-null constraint");
      }
    }

    // Enforce table `CHECK` constraints (`23514`) on the proposed row
    // immediately after `NOT NULL` checks and BEFORE `ON CONFLICT` arbiter
    // probing (matching PostgreSQL's exact validation order).
    if (Status chk_st = detail::EvaluateCheckConstraints(
            *table_, check_constraints_, user_schema_types_, full_row_values,
            exec_ctx_);
        !chk_st.ok()) {
      return chk_st;
    }
    if (Status part_st = detail::EvaluatePartitionBoundConstraint(
            *table_, full_row_values, catalog_, txn_);
        !part_st.ok()) {
      return part_st;
    }

    if (append_only_buf_ != nullptr) {
      if (Status ao_st = append_only_buf_->AppendValidatedRow(full_row_values);
          !ao_st.ok()) {
        return ao_st;
      }
      if (returning_state_ != nullptr) {
        if (Status ret_st = returning_state_->AppendRow(full_row_values);
            !ret_st.ok()) {
          return ret_st;
        }
      }
      ++rows_inserted_;
      continue;
    }

    // Route `INSERT ... ON CONFLICT` rows through lock-serialized arbiter
    // probing and `DO NOTHING` / `DO UPDATE` handling; plain `INSERT` continues
    // down the zero-overhead fast path below.
    if (on_conflict_.has_value()) {
      if (Status st = ConsumeRowWithOnConflict(full_row_values, user_col_count);
          !st.ok()) {
        return st;
      }
      continue;
    }

    // 2. Allocate persistent monotonic hidden `_rowid` when the table has no
    // user-defined PRIMARY KEY so every table maps uniformly to PK storage.
    if (table_->has_hidden_rowid) {
      auto rowid_res = catalog_->AllocateRowId(table_->table_id, txn_);
      if (!rowid_res.ok()) {
        return rowid_res.status();
      }
      full_row_values.push_back(Value::MakeInt8(rowid_res.value()));
    }

    // 3. Encode the MemComparable logical primary key and check uniqueness
    // against BOTH:
    //   (a) `txn_->HasPendingStatementWrite(pk_key)` for duplicate keys within
    //       the same multi-row `INSERT` (`stmt_write_set_` is hidden from Get),
    //   (b) `txn_->Get(pk_key)` for rows already visible in committed RocksDB
    //       state or earlier statements of this transaction.
    pk_values.clear();
    pk_values.reserve(table_->pk_col_indices.size());
    for (uint32_t pk_idx : table_->pk_col_indices) {
      pk_values.push_back(full_row_values[pk_idx]);
    }

    const uint32_t write_sid = table_->effective_storage_id();
    txn_->RecordStorageTableMapping(write_sid, table_->table_id);

    std::string pk_key = KeyCodec::EncodeTableLogicalKey(write_sid, pk_values);

    auto pending_pk = txn_->GetPendingStatementWriteState(pk_key);
    if (!pending_pk.ok()) {
      return pending_pk.status();
    }
    if (pending_pk.value() == PendingWriteKind::PUT) {
      return Status::Error(SqlState::UNIQUE_VIOLATION,
                           "duplicate key value violates unique constraint \"" +
                               table_->table_name + "_pkey\"");
    }

    // When `pending_pk == PendingWriteKind::DELETE`, an earlier phase of the
    // same statement (e.g., Phase-1 cross-partition `UPDATE` row swap) already
    // vacated `pk_key`, so the pre-statement row returned by `txn_->Get()` is
    // no longer live.
    if (pending_pk.value() == PendingWriteKind::NONE) {
      if (table_->IsTieredCold()) {
        // Keyless tables allocate fresh monotonic `_rowid`s that never collide
        // with sealed cold `.pax` segments; explicit-PK cold tables probe
        // RYOW + `S_patch` + cold `.pax` segments via `LookupColdRowByPk()`.
        if (!table_->has_hidden_rowid) {
          auto cold_exists = detail::ColdPkExistsAtSnapshot(*table_, txn_,
                                                            exec_ctx_, pk_key);
          if (!cold_exists.ok()) {
            return cold_exists.status();
          }
          if (cold_exists.value()) {
            return Status::Error(
                SqlState::UNIQUE_VIOLATION,
                "duplicate key value violates unique constraint \"" +
                    table_->table_name + "_pkey\"");
          }
        }
      } else {
        auto existing = txn_->Get(pk_key);
        if (!existing.ok()) {
          return existing.status();
        }
        if (existing.value().has_value()) {
          return Status::Error(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint \"" +
                  table_->table_name + "_pkey\"");
        }
      }
    }

    // 4. Encode and validate every secondary and unique index entry for this
    // row BEFORE buffering anything into `stmt_write_set_` for the current row.
    // Unique indexes containing any NULL column receive a `0x00` discriminator
    // with appended PK so multiple NULL rows remain distinct per PostgreSQL,
    // while all-non-NULL unique keys (`0x01`) omit PK and enforce `23505`
    // against both `stmt_write_set_` and `txn_->Get()`.
    staged_index_puts.clear();
    staged_index_puts.reserve(table_->indexes.size());

    DataChunk reusable_idx_chunk;
    for (const IndexCatalogEntry& idx : table_->indexes) {
      if (!idx.IsInlineIndex()) {
        continue;
      }
      if (idx.IsGin()) {
        const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(inline_indexes_, idx.index_id);
        if (compiled == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalInsert: missing CompiledInlineIndex for GIN index");
        }
        auto keys_res =
            EvalGinIndexKeys(*compiled, user_schema_types_, full_row_values,
                             exec_ctx_, &reusable_idx_chunk);
        if (!keys_res.ok()) {
          return keys_res.status();
        }
        for (const std::string& gk : keys_res.value()) {
          staged_index_puts.push_back(StagedIndexPut{
              KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk,
                                          pk_values),
              std::string{}});
        }
        continue;
      }
      std::optional<detail::EncodedIndexRecord> rec_opt;
      if (const CompiledInlineIndex* compiled =
              FindCompiledInlineIndex(inline_indexes_, idx.index_id);
          compiled != nullptr && !compiled->IsPlainBtree()) {
        auto eval_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                             user_schema_types_,
                                             full_row_values, pk_values,
                                             exec_ctx_, &reusable_idx_chunk);
        if (!eval_res.ok()) {
          return eval_res.status();
        }
        rec_opt = std::move(eval_res).value();
      } else {
        idx_values.clear();
        idx_is_desc.clear();
        idx_values.reserve(idx.key_columns.size());
        idx_is_desc.reserve(idx.key_columns.size());
        for (const IndexColumnDef& kc : idx.key_columns) {
          idx_values.push_back(full_row_values[kc.col_idx]);
          idx_is_desc.push_back(kc.is_desc);
        }
        detail::EncodedIndexRecord plain_rec;
        if (idx.is_unique) {
          bool has_null = false;
          plain_rec.key = KeyCodec::EncodeUniqueIndexKey(
              write_sid, idx.index_id, idx_values, idx_is_desc, pk_values,
              &has_null);
          plain_rec.is_unique_non_null = !has_null;
          plain_rec.val =
              KeyCodec::EncodeIndexValue(!has_null, pk_values);
        } else {
          plain_rec.key = KeyCodec::EncodeNonUniqueIndexKey(
              write_sid, idx.index_id, idx_values, idx_is_desc, pk_values);
          plain_rec.is_unique_non_null = false;
          plain_rec.val =
              KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false,
                                         pk_values);
        }
        rec_opt = std::move(plain_rec);
      }

      if (!rec_opt.has_value()) {
        continue;
      }

      if (rec_opt->is_unique_non_null) {
        auto pending_idx = txn_->GetPendingStatementWriteState(rec_opt->key);
        if (!pending_idx.ok()) {
          return pending_idx.status();
        }
        if (pending_idx.value() == PendingWriteKind::PUT) {
          return Status::Error(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint \"" +
                  idx.index_name + "\"");
        }

        if (pending_idx.value() == PendingWriteKind::NONE) {
          auto existing_idx = txn_->Get(rec_opt->key);
          if (!existing_idx.ok()) {
            return existing_idx.status();
          }
          if (existing_idx.value().has_value()) {
            return Status::Error(
                SqlState::UNIQUE_VIOLATION,
                "duplicate key value violates unique constraint \"" +
                    idx.index_name + "\"");
          }
        }
      }

      staged_index_puts.push_back(StagedIndexPut{std::move(rec_opt->key),
                                                 std::move(rec_opt->val)});
    }

    // 5. Encode the live row payload (with per-column TOAST externalization
    // when applicable) and buffer PK + all index entries into `stmt_write_set_`
    // with `WriteIntent::INSERT` so commit-time conflict detection enforces
    // concurrent `23505` on both PK and unique indexes.
    auto encoded_res = detail::EncodeTableRowWithToastAndStageBlobs(
        *table_, full_row_values, txn_);
    if (!encoded_res.ok()) {
      return encoded_res.status();
    }
    std::string encoded_row = std::move(encoded_res).value();
    if (Status st = txn_->BufferPut(std::move(pk_key), std::move(encoded_row),
                                    WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
    detail::RecordCaggDirtyTableRow(txn_, catalog_, *table_, full_row_values);
    for (StagedIndexPut& idx_put : staged_index_puts) {
      if (Status st =
              txn_->BufferPut(std::move(idx_put.key), std::move(idx_put.value),
                              WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    }

    if (fk_enforcer_ != nullptr && !table_->foreign_keys.empty()) {
      if (Status st = fk_enforcer_->RecordChildRow(table_, full_row_values);
          !st.ok()) {
        return st;
      }
    }

    if (returning_state_ != nullptr) {
      if (Status st = returning_state_->AppendRow(
              std::span<const Value>(full_row_values.data(), user_col_count));
          !st.ok()) {
        return st;
      }
    }

    ++rows_inserted_;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PhysicalInsert::InsertMovedRowNoConflict(
    std::span<const Value> moved_user_row) {
  if (table_ == nullptr || txn_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalInsert::InsertMovedRowNoConflict called with null context");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }
  if (Status st = catalog_->CheckTableWriteCompatible(table_->table_id, *txn_);
      !st.ok()) {
    return st;
  }

  const size_t total_cols = table_->columns.size();
  const size_t user_col_count =
      table_->has_hidden_rowid ? (total_cols - 1) : total_cols;
  if (moved_user_row.size() != user_col_count) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalInsert::InsertMovedRowNoConflict: user column count mismatch");
  }

  std::vector<Value> full_row_values(moved_user_row.begin(),
                                     moved_user_row.end());
  full_row_values.reserve(total_cols);

  for (size_t c = 0; c < user_col_count; ++c) {
    const ColumnDef& col_def = table_->columns[c];
    if (!col_def.nullable && full_row_values[c].IsNull()) {
      return Status::Error(SqlState::NOT_NULL_VIOLATION,
                           "null value in column \"" + col_def.name +
                               "\" of relation \"" + table_->table_name +
                               "\" violates not-null constraint");
    }
  }

  if (Status chk_st = detail::EvaluateCheckConstraints(
          *table_, check_constraints_, user_schema_types_, full_row_values,
          exec_ctx_);
      !chk_st.ok()) {
    return chk_st;
  }
  if (Status part_st = detail::EvaluatePartitionBoundConstraint(
          *table_, full_row_values, catalog_, txn_);
      !part_st.ok()) {
    return part_st;
  }

  if (table_->has_hidden_rowid) {
    auto rowid_res = catalog_->AllocateRowId(table_->table_id, txn_);
    if (!rowid_res.ok()) {
      return rowid_res.status();
    }
    full_row_values.push_back(Value::MakeInt8(rowid_res.value()));
  }

  std::vector<Value> pk_values;
  pk_values.reserve(table_->pk_col_indices.size());
  for (uint32_t pk_idx : table_->pk_col_indices) {
    pk_values.push_back(full_row_values[pk_idx]);
  }

  const uint32_t write_sid = table_->effective_storage_id();
  txn_->RecordStorageTableMapping(write_sid, table_->table_id);

  std::string pk_key = KeyCodec::EncodeTableLogicalKey(write_sid, pk_values);

  SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  const uint64_t lock_timeout_ms =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.lock_timeout_ms : 0;

  // Checks whether `key` currently holds a live entry after acquiring its
  // destination `EXCLUSIVE` row lock, honoring current-statement tombstones
  // (`PendingWriteKind::DELETE`) and `READ COMMITTED` post-snapshot writes.
  auto check_dest_key_collision = [&](const std::string& key,
                                      const std::string& constraint_name)
      -> Status {
    auto pending = txn_->GetPendingStatementWriteState(key);
    if (!pending.ok()) {
      return pending.status();
    }
    if (pending.value() == PendingWriteKind::PUT) {
      return Status::Error(
          SqlState::UNIQUE_VIOLATION,
          "duplicate key value violates unique constraint \"" +
              constraint_name + "\"");
    }
    if (pending.value() == PendingWriteKind::DELETE) {
      return Status::Ok();
    }

    auto existing = txn_->Get(key);
    if (!existing.ok()) {
      return existing.status();
    }
    auto has_local = txn_->HasLocalWrite(key);
    if (!has_local.ok()) {
      return has_local.status();
    }
    if (has_local.value()) {
      const bool live_local =
          existing.value().has_value() &&
          (!table_->IsTieredCold() ||
           !RowCodec::IsColdPatchTombstone(*existing.value()));
      if (live_local) {
        return Status::Error(
            SqlState::UNIQUE_VIOLATION,
            "duplicate key value violates unique constraint \"" +
                constraint_name + "\"");
      }
      return Status::Ok();
    }

    // Match `KeyExistsForInsertCheck`: check the latest committed version
    // across ALL isolation levels so concurrent post-snapshot inserts raise
    // `23505` immediately during the statement (supporting `SAVEPOINT`
    // rollback cleanly) instead of deferring until `COMMIT`.
    auto latest = txn_->GetLatestCommittedRow(key);
    if (!latest.ok()) {
      return latest.status();
    }
    bool live_exists = false;
    if (latest.value().exists && latest.value().commit_ts > txn_->read_ts()) {
      live_exists = !latest.value().is_tombstone &&
                    (!table_->IsTieredCold() ||
                     !RowCodec::IsColdPatchTombstone(latest.value().value));
    } else if (table_->IsTieredCold() && key.size() >= 6 &&
               static_cast<uint8_t>(key[0]) == KeyCodec::kTablePrefix) {
      auto cold_exists =
          detail::ColdPkExistsAtSnapshot(*table_, txn_, exec_ctx_, key);
      if (!cold_exists.ok()) {
        return cold_exists.status();
      }
      live_exists = cold_exists.value();
    } else {
      live_exists = existing.value().has_value();
    }
    if (live_exists) {
      return Status::Error(
          SqlState::UNIQUE_VIOLATION,
          "duplicate key value violates unique constraint \"" +
              constraint_name + "\"");
    }
    return Status::Ok();
  };

  struct StagedIndexPut {
    std::string key;
    std::string value;
    uint32_t index_id = 0;
    std::string index_name;
    bool is_unique_non_null = false;
  };
  std::vector<StagedIndexPut> staged_index_puts;
  staged_index_puts.reserve(table_->indexes.size());
  std::vector<Value> idx_values;
  std::vector<bool> idx_is_desc;
  DataChunk reusable_idx_chunk;

  for (const IndexCatalogEntry& idx : table_->indexes) {
    if (!idx.IsInlineIndex()) {
      continue;
    }
    if (idx.IsGin()) {
      const CompiledInlineIndex* compiled =
          FindCompiledInlineIndex(inline_indexes_, idx.index_id);
      if (compiled == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalInsert::InsertMovedRowNoConflict: missing "
            "CompiledInlineIndex for GIN index");
      }
      auto keys_res = EvalGinIndexKeys(*compiled, user_schema_types_,
                                       full_row_values, exec_ctx_,
                                       &reusable_idx_chunk);
      if (!keys_res.ok()) {
        return keys_res.status();
      }
      for (const std::string& gk : keys_res.value()) {
        staged_index_puts.push_back(StagedIndexPut{
            .key = KeyCodec::EncodeGinIndexKey(write_sid, idx.index_id, gk,
                                               pk_values),
            .value = std::string{},
            .index_id = idx.index_id,
            .index_name = idx.index_name,
            .is_unique_non_null = false,
        });
      }
      continue;
    }

    std::optional<detail::EncodedIndexRecord> rec_opt;
    if (const CompiledInlineIndex* compiled =
            FindCompiledInlineIndex(inline_indexes_, idx.index_id);
        compiled != nullptr && !compiled->IsPlainBtree()) {
      auto eval_res = EvalBtreeIndexRecord(*compiled, write_sid,
                                           user_schema_types_, full_row_values,
                                           pk_values, exec_ctx_,
                                           &reusable_idx_chunk);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      rec_opt = std::move(eval_res).value();
    } else {
      idx_values.clear();
      idx_is_desc.clear();
      for (const IndexColumnDef& kc : idx.key_columns) {
        idx_values.push_back(full_row_values[kc.col_idx]);
        idx_is_desc.push_back(kc.is_desc);
      }
      detail::EncodedIndexRecord plain_rec;
      if (idx.is_unique) {
        bool has_null = false;
        plain_rec.key = KeyCodec::EncodeUniqueIndexKey(
            write_sid, idx.index_id, idx_values, idx_is_desc, pk_values,
            &has_null);
        plain_rec.is_unique_non_null = !has_null;
        plain_rec.val = KeyCodec::EncodeIndexValue(!has_null, pk_values);
      } else {
        plain_rec.key = KeyCodec::EncodeNonUniqueIndexKey(
            write_sid, idx.index_id, idx_values, idx_is_desc, pk_values);
        plain_rec.is_unique_non_null = false;
        plain_rec.val =
            KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_values);
      }
      rec_opt = std::move(plain_rec);
    }

    if (!rec_opt.has_value()) {
      continue;
    }

    staged_index_puts.push_back(StagedIndexPut{
        .key = std::move(rec_opt->key),
        .value = std::move(rec_opt->val),
        .index_id = idx.index_id,
        .index_name = idx.index_name,
        .is_unique_non_null = rec_opt->is_unique_non_null,
    });
  }

  // Acquire destination `EXCLUSIVE` row locks in canonical order: non-NULL
  // UNIQUE secondary index keys sorted by `index_id` FIRST, then `pk_key`
  // SECOND, preventing deadlocks against concurrent `INSERT ... ON CONFLICT`
  // or `UPDATE` sessions targeting the destination partition.
  std::vector<size_t> unique_put_indices;
  for (size_t i = 0; i < staged_index_puts.size(); ++i) {
    if (staged_index_puts[i].is_unique_non_null) {
      unique_put_indices.push_back(i);
    }
  }
  std::sort(unique_put_indices.begin(), unique_put_indices.end(),
            [&](size_t a, size_t b) {
              return staged_index_puts[a].index_id <
                     staged_index_puts[b].index_id;
            });

  for (size_t i : unique_put_indices) {
    const StagedIndexPut& uq = staged_index_puts[i];
    auto idx_lock = txn_->AcquireRowLock(
        uq.key, table_->table_id, RowLockMode::EXCLUSIVE,
        LockWaitPolicy::BLOCK, activity, lock_timeout_ms);
    if (!idx_lock.ok()) {
      return idx_lock.status();
    }
    if (Status st = check_dest_key_collision(uq.key, uq.index_name); !st.ok()) {
      return st;
    }
  }

  auto pk_lock = txn_->AcquireRowLock(
      pk_key, table_->table_id, RowLockMode::EXCLUSIVE, LockWaitPolicy::BLOCK,
      activity, lock_timeout_ms);
  if (!pk_lock.ok()) {
    return pk_lock.status();
  }
  if (Status st = check_dest_key_collision(pk_key, table_->table_name + "_pkey");
      !st.ok()) {
    return st;
  }

  auto encoded_res = detail::EncodeTableRowWithToastAndStageBlobs(
      *table_, full_row_values, txn_);
  if (!encoded_res.ok()) {
    return encoded_res.status();
  }
  std::string encoded_row = std::move(encoded_res).value();

  // Track `pk_key` in `stmt_touched_pks_` so a subsequent row in the same
  // `INSERT ... ON CONFLICT DO UPDATE` statement colliding with this moved row
  // raises PostgreSQL's `21000` cardinality violation cleanly.
  stmt_touched_pks_.insert(pk_key);
  stmt_vacated_keys_.erase(pk_key);

  if (Status st = txn_->BufferPut(std::move(pk_key), std::move(encoded_row),
                                  WriteIntent::INSERT);
      !st.ok()) {
    return st;
  }
  detail::RecordCaggDirtyTableRow(txn_, catalog_, *table_, full_row_values);
  for (StagedIndexPut& idx_put : staged_index_puts) {
    stmt_vacated_keys_.erase(idx_put.key);
    if (Status st = txn_->BufferPut(std::move(idx_put.key),
                                    std::move(idx_put.value),
                                    WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
  }

  if (fk_enforcer_ != nullptr && !table_->foreign_keys.empty()) {
    if (Status st = fk_enforcer_->RecordChildRow(table_, full_row_values);
        !st.ok()) {
      return st;
    }
  }

  if (returning_state_ != nullptr) {
    if (Status st = returning_state_->AppendRow(
            std::span<const Value>(full_row_values.data(), user_col_count));
        !st.ok()) {
      return st;
    }
  }

  ++rows_inserted_;
  return Status::Ok();
}

Status PhysicalInsert::Finalize() {
  if (table_ != nullptr && txn_ != nullptr && catalog_ != nullptr) {
    if (Status st =
            catalog_->CheckTableWriteCompatible(table_->table_id, *txn_);
        !st.ok()) {
      return st;
    }
  }
  if (append_only_buf_ != nullptr) {
    if (Status ao_st = append_only_buf_->Finalize(); !ao_st.ok()) {
      return ao_st;
    }
  }
  if (fk_enforcer_ != nullptr) {
    if (Status st = fk_enforcer_->FinalizeAndVerify(); !st.ok()) {
      return st;
    }
  }
  if (returning_state_ != nullptr && !defer_returning_finalize_) {
    if (Status st = returning_state_->MarkFinalized(rows_inserted_); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

}  // namespace rocksql
