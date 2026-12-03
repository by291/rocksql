// =============================================================================
// execution/operators/seq_scan.cpp — MVCC Vectorized Sequential Table Scan
// =============================================================================

#include "execution/scan_operators.hpp"

#include <utility>

#include "catalog/catalog.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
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

}  // namespace rocksql
