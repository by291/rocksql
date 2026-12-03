// =============================================================================
// execution/operators/seq_scan.cpp — MVCC Vectorized Sequential Table Scan
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <utility>

#include "catalog/catalog.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {

PhysicalSeqScan::PhysicalSeqScan(
    std::shared_ptr<const TableCatalogEntry> table,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn,
    std::vector<RuntimeFilterProbeSpec> rf_probes, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : table_(std::move(table)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn),
      rf_probes_(std::move(rf_probes)),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node) {
  if (table_ != nullptr) {
    full_schema_types_.reserve(table_->columns.size());
    for (const ColumnDef& col : table_->columns) {
      full_schema_types_.push_back(col.type);
    }

    output_types_.reserve(projected_col_indices_.size());
    for (uint32_t col_idx : projected_col_indices_) {
      if (col_idx < table_->columns.size()) {
        output_types_.push_back(table_->columns[col_idx].type);
      } else {
        output_types_.push_back(LogicalType{TypeId::INVALID});
      }
    }
  }
}

PhysicalSeqScan::~PhysicalSeqScan() = default;

void PhysicalSeqScan::Close() noexcept { iter_.reset(); }

void PhysicalSeqScan::ResolveRuntimeFilters() {
  active_rfs_.clear();
  rf_short_circuited_ = false;
  if (rf_probes_.empty() || exec_ctx_ == nullptr ||
      !exec_ctx_->enable_runtime_filter ||
      exec_ctx_->runtime_filters == nullptr) {
    return;
  }

  for (const RuntimeFilterProbeSpec& spec : rf_probes_) {
    if (spec.probe_col_idx >= output_types_.size()) {
      continue;
    }
    auto state = exec_ctx_->runtime_filters->Find(spec.filter_id);
    if (state == nullptr || !state->published) {
      continue;
    }
    if (state->IsAlwaysFalse()) {
      rf_short_circuited_ = true;
      active_rfs_.clear();
      return;
    }
    active_rfs_.push_back(ActiveRuntimeFilter{std::move(state),
                                              spec.probe_col_idx});
  }
}

Result<SourceResult> PhysicalSeqScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::GetData called with null chunk, table, or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::GetData: chunk column count mismatch");
  }

  if (!initialized_) {
    ResolveRuntimeFilters();
    initialized_ = true;
    if (rf_short_circuited_) {
      chunk->Reset();
      return SourceResult::FINISHED;
    }

    const std::string table_prefix =
        KeyCodec::EncodeTablePrefix(table_->table_id);
    iter_ = txn_->ScanPrefix(table_prefix);
    if (!iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan failed to open MVCC prefix iterator");
    }
  }

  if (rf_short_circuited_ || iter_ == nullptr) {
    chunk->Reset();
    return SourceResult::FINISHED;
  }

  if (!iter_->status().ok()) {
    return iter_->status();
  }

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        iter_.reset();
        return st;
      }
    }

    chunk->Reset();
    size_t row_count = 0;
    while (row_count < kStandardVectorSize && iter_->Valid()) {
      // Decode projected columns straight into `chunk` with zero intermediate
      // `std::vector<Value>` or `std::string` allocations. When
      // `projected_col_indices_` is empty (e.g. `SELECT 1 FROM t`), the row
      // header is still validated while `row_count` advances for downstream
      // ops.
      if (Status st = DecodeLiveRowToChunk(iter_->Value(), full_schema_types_,
                                           projected_col_indices_, chunk,
                                           row_count);
          !st.ok()) {
        return st;
      }

      ++row_count;
      iter_->Next();
      if (!iter_->status().ok()) {
        return iter_->status();
      }
    }

    if (row_count == 0) {
      iter_.reset();
      return SourceResult::FINISHED;
    }

    chunk->SetCardinality(row_count);

    if (active_rfs_.empty()) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    SelectionVector sel_a;
    SelectionVector sel_b;
    const SelectionVector* cur_sel = nullptr;
    size_t cur_count = row_count;
    bool use_b = false;

    for (const ActiveRuntimeFilter& rf : active_rfs_) {
      SelectionVector* dst = use_b ? &sel_b : &sel_a;
      cur_count = rf.state->FilterChunk(*chunk, rf.probe_col_idx, cur_sel,
                                        cur_count, dst, &rf_jsonb_scratch_);
      cur_sel = dst;
      use_b = !use_b;
      if (cur_count == 0) {
        break;
      }
    }

    const uint64_t filtered_out =
        static_cast<uint64_t>(row_count - cur_count);
    if (filtered_out > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
      telemetry_->AddRfFilteredRows(plan_node_, filtered_out);
    }

    if (cur_count == 0) {
      // Entire batch pruned by Runtime Filter: keep pulling from iterator so
      // `PhysicalSeqScan::GetData` never emits a 0-row `HAVE_MORE_OUTPUT`.
      continue;
    }

    if (cur_count < row_count && cur_sel != nullptr) {
      chunk->Slice(*cur_sel, cur_count);
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }
}

// =============================================================================
// Parallel Morsel-Driven SeqScan (`SeqScanGlobalState` & `SeqScanWorkerSource`)
// =============================================================================

SeqScanGlobalState::~SeqScanGlobalState() noexcept { Close(); }

void SeqScanGlobalState::Close() noexcept {
  std::lock_guard<std::mutex> lk(iter_mu);
  shared_iter.reset();
  iter_exhausted = true;
}

namespace {

class SeqScanWorkerSource final : public PhysicalSource {
 public:
  explicit SeqScanWorkerSource(std::shared_ptr<SeqScanGlobalState> global)
      : global_(std::move(global)) {}

  ~SeqScanWorkerSource() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  void Close() noexcept override {
    range_iter_.reset();
    if (local_rf_filtered_ > 0 && global_ != nullptr &&
        global_->telemetry != nullptr && global_->plan_node != nullptr) {
      global_->telemetry->AddRfFilteredRows(global_->plan_node,
                                            local_rf_filtered_);
      local_rf_filtered_ = 0;
    }
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (chunk == nullptr || global_ == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SeqScanWorkerSource::GetData null argument");
    }

    if (global_->short_circuited) {
      chunk->Reset();
      Close();
      return SourceResult::FINISHED;
    }

    while (true) {
      if (global_->exec_ctx != nullptr) {
        if (Status st = global_->exec_ctx->CheckCancelled(); !st.ok()) {
          Close();
          return st;
        }
      }

      chunk->Reset();
      size_t row_count = 0;

      if (global_->use_range_morsels) {
        // Mode A: claim disjoint key ranges `[start_key, end_key)` lock-free.
        while (row_count < kStandardVectorSize) {
          if (range_iter_ == nullptr || !range_iter_->Valid()) {
            if (range_iter_ != nullptr && !range_iter_->status().ok()) {
              Status err = range_iter_->status();
              Close();
              return err;
            }
            range_iter_.reset();
            const size_t idx =
                global_->next_range_idx.fetch_add(1, std::memory_order_acq_rel);
            if (idx >= global_->key_ranges.size()) {
              break;
            }
            const auto& rng = global_->key_ranges[idx];
            range_iter_ =
                global_->txn->ScanRangeNoSsi(rng.start_key, rng.end_key);
            if (!range_iter_) {
              Close();
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "SeqScanWorkerSource failed to open MVCC range iterator");
            }
            if (!range_iter_->status().ok()) {
              Status err = range_iter_->status();
              Close();
              return err;
            }
            continue;
          }

          if (Status st = DecodeLiveRowToChunk(
                  range_iter_->Value(), global_->full_schema_types,
                  global_->projected_col_indices, chunk, row_count);
              !st.ok()) {
            Close();
            return st;
          }
          ++row_count;
          range_iter_->Next();
          if (!range_iter_->status().ok()) {
            Status err = range_iter_->status();
            Close();
            return err;
          }
        }
      } else {
        // Mode B: claim a raw value-only batch (`<= 1024` rows) under a short
        // mutex, then decode + Runtime Filter completely in parallel.
        raw_batch_.clear();
        {
          std::lock_guard<std::mutex> lk(global_->iter_mu);
          if (!global_->iter_exhausted && global_->shared_iter != nullptr) {
            if (!global_->shared_iter->status().ok()) {
              Status err = global_->shared_iter->status();
              global_->shared_iter.reset();
              global_->iter_exhausted = true;
              return err;
            }
            raw_batch_.reserve(kStandardVectorSize);
            while (raw_batch_.size() < kStandardVectorSize &&
                   global_->shared_iter->Valid()) {
              const std::string_view val = global_->shared_iter->Value();
              raw_batch_.emplace_back(val.data(), val.size());
              global_->shared_iter->Next();
              if (!global_->shared_iter->status().ok()) {
                Status err = global_->shared_iter->status();
                global_->shared_iter.reset();
                global_->iter_exhausted = true;
                return err;
              }
            }
            if (!global_->shared_iter->Valid()) {
              global_->shared_iter.reset();
              global_->iter_exhausted = true;
            }
          }
        }

        for (size_t i = 0; i < raw_batch_.size(); ++i) {
          if (Status st = DecodeLiveRowToChunk(
                  raw_batch_[i], global_->full_schema_types,
                  global_->projected_col_indices, chunk, i);
              !st.ok()) {
            Close();
            return st;
          }
        }
        row_count = raw_batch_.size();
      }

      if (row_count == 0) {
        Close();
        return SourceResult::FINISHED;
      }

      chunk->SetCardinality(row_count);

      if (global_->active_rfs.empty()) {
        return SourceResult::HAVE_MORE_OUTPUT;
      }

      SelectionVector sel_a;
      SelectionVector sel_b;
      const SelectionVector* cur_sel = nullptr;
      size_t cur_count = row_count;
      bool use_b = false;

      for (const auto& rf : global_->active_rfs) {
        SelectionVector* dst = use_b ? &sel_b : &sel_a;
        cur_count = rf.state->FilterChunk(*chunk, rf.probe_col_idx, cur_sel,
                                          cur_count, dst, &rf_jsonb_scratch_);
        cur_sel = dst;
        use_b = !use_b;
        if (cur_count == 0) {
          break;
        }
      }

      local_rf_filtered_ += static_cast<uint64_t>(row_count - cur_count);
      if (cur_count == 0) {
        continue;
      }
      if (cur_count < row_count && cur_sel != nullptr) {
        chunk->Slice(*cur_sel, cur_count);
      }
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }

 private:
  std::shared_ptr<SeqScanGlobalState> global_;
  std::unique_ptr<TxnIterator> range_iter_;
  std::vector<std::string> raw_batch_;
  std::string rf_jsonb_scratch_;
  uint64_t local_rf_filtered_ = 0;
};

}  // namespace

Result<std::shared_ptr<SeqScanGlobalState>> PhysicalSeqScan::CreateGlobalState(
    uint32_t num_workers) const {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::CreateGlobalState called with null table or txn");
  }
  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }
  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan: projected column index out of bounds");
    }
  }

  auto global = std::make_shared<SeqScanGlobalState>();
  global->table = table_;
  global->projected_col_indices = projected_col_indices_;
  global->full_schema_types = full_schema_types_;
  global->output_types = output_types_;
  global->txn = txn_;
  global->exec_ctx = exec_ctx_;
  global->telemetry = telemetry_;
  global->plan_node = plan_node_;

  // Resolve published Runtime Filters once on coordinator.
  if (!rf_probes_.empty() && exec_ctx_ != nullptr &&
      exec_ctx_->enable_runtime_filter &&
      exec_ctx_->runtime_filters != nullptr) {
    for (const RuntimeFilterProbeSpec& spec : rf_probes_) {
      if (spec.probe_col_idx >= output_types_.size()) {
        continue;
      }
      auto state = exec_ctx_->runtime_filters->Find(spec.filter_id);
      if (state == nullptr || !state->published) {
        continue;
      }
      if (state->IsAlwaysFalse()) {
        global->short_circuited = true;
        global->active_rfs.clear();
        return global;
      }
      global->active_rfs.push_back(
          ActiveRuntimeFilter{std::move(state), spec.probe_col_idx});
    }
  }

  const std::string table_prefix =
      KeyCodec::EncodeTablePrefix(table_->table_id);
  const std::string table_end = KeyCodec::PrefixUpperBound(table_prefix);

  // Register full-table SIRead range ONCE on coordinator; workers use
  // lock-free `ScanRangeNoSsi`.
  if (Status st = txn_->RecordSsiReadRange(table_prefix, table_end); !st.ok()) {
    return st;
  }

  std::vector<std::string> split_keys;
  if (txn_->engine() != nullptr && num_workers > 1) {
    split_keys = txn_->engine()->CollectTableSplitKeys(
        table_->table_id, static_cast<size_t>(num_workers) * 4);
  }

  if (!split_keys.empty() && split_keys.size() + 1 >= num_workers) {
    // Mode A: multi-SST disjoint half-open key-range morsels.
    global->use_range_morsels = true;
    global->key_ranges.reserve(split_keys.size() + 1);
    std::string cur_start = table_prefix;
    for (std::string& sk : split_keys) {
      global->key_ranges.push_back(
          SeqScanGlobalState::KeyRange{std::move(cur_start), sk});
      cur_start = std::move(sk);
    }
    global->key_ranges.push_back(
        SeqScanGlobalState::KeyRange{std::move(cur_start), table_end});
  } else {
    // Mode B: MemTable / single-SST value-only batched morsels.
    global->use_range_morsels = false;
    global->shared_iter = txn_->ScanRangeNoSsi(table_prefix, table_end);
    if (!global->shared_iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan::CreateGlobalState failed to open MVCC iterator");
    }
    if (!global->shared_iter->status().ok()) {
      return global->shared_iter->status();
    }
  }

  return global;
}

std::unique_ptr<PhysicalSource> PhysicalSeqScan::CreateWorkerSource(
    std::shared_ptr<SeqScanGlobalState> global_state) const {
  return std::make_unique<SeqScanWorkerSource>(std::move(global_state));
}

}  // namespace rocksql
