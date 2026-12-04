// =============================================================================
// execution/operators/index_scan.cpp — MVCC Multi-Range & Point Index Scan
// =============================================================================
//
// Implements `PhysicalIndexScan`:
//   - Independent per-range bound evaluation (`EnsureBoundsEvaluated`) so a
//     NULL bound in one `IN` / `OR` branch drops only that branch.
//   - Fast-path point lookups (`GetDataPointLookup`) when every surviving
//     range is a unique full-key lookup: keys are sorted and deduplicated once,
//     avoiding `TxnIterator` overhead and redundant base-table `Get()` calls.
//   - Byte-interval coalesced range scanning (`InitRangeScans` +
//     `GetDataRangeScan`) across arbitrarily overlapping `IN` / `OR` /
//     `NOT BETWEEN` / prefix-`LIKE` ranges, preserving `ASC`/`DESC` ordering
//     and composite unique index `0x00`/`0x01` partitions with zero duplicates.
//   - `ResetForResolvedRanges` for zero-setup probe reuse inside
//     `IndexNestedLoopProbeOp`.
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

using ResolvedRangeBound = PhysicalIndexScan::ResolvedRangeBound;
using ResolvedRange = PhysicalIndexScan::ResolvedRange;

void AppendOrderedKeyValue(const Value& val, bool is_desc, std::string* out) {
  if (is_desc) {
    KeyCodec::EncodeValueDesc(val, out);
  } else {
    KeyCodec::EncodeValueAsc(val, out);
  }
}

// Translates SQL-space `[range_low, range_high]` bounds on the range column
// immediately following `base_prefix` into an exact half-open byte interval
// `[start_key, end_key)` for `Transaction::ScanRange`:
//
//   - No range bounds (prefix equality only):
//       `[base_prefix, PrefixUpperBound(base_prefix))` includes every trailing
//       column value (including NULLs) and PK tie-breaker under `base_prefix`.
//
//   - `ASC` range column (`0x00 || payload` for non-NULL, `0x01` for NULL):
//       * `start_key`: from `range_low` (inclusive -> `k_low`; exclusive ->
//         `PrefixUpperBound(k_low)` to skip composite suffixes sharing `k_low`).
//         If `range_low` is absent, `base_prefix`.
//       * `end_key`: from `range_high` (inclusive -> `PrefixUpperBound(k_high)`
//         so composite suffixes sharing `k_high` stay `< end_key`; exclusive ->
//         `k_high`). If `range_high` is absent, `base_prefix + '\x01'` excludes
//         trailing `ASC` NULLs (`0x01`) while covering all non-NULL (`0x00`) keys.
//
//   - `DESC` range column (`0xFE` for NULL FIRST, `0xFF || ~payload` for non-NULL):
//       Byte order is inverted relative to SQL value order, so SQL `range_high`
//       maps to the byte lower bound `start_key` and SQL `range_low` maps to the
//       byte upper bound `end_key`:
//       * `start_key`: from `range_high` (inclusive -> `k_start`; exclusive ->
//         `PrefixUpperBound(k_start)`). If `range_high` is absent,
//         `base_prefix + '\xFF'` seeks directly past `0xFE` NULL entries!
//       * `end_key`: from `range_low` (inclusive -> `PrefixUpperBound(k_end)`;
//         exclusive -> `k_end`). If `range_low` is absent,
//         `PrefixUpperBound(base_prefix)`.
//
// Empty or inverted SQL ranges (e.g. `x >= 30 AND x <= 20` or `x > 20 AND x < 20`)
// naturally produce `start_key >= end_key` (with non-empty `end_key`) and are
// pruned prior to sorting/coalescing.
std::pair<std::string, std::string> BuildRangeForBasePrefix(
    const std::string& base_prefix,
    const std::optional<ResolvedRangeBound>& range_low,
    const std::optional<ResolvedRangeBound>& range_high, bool rcol_is_desc,
    bool exclude_range_col_nulls = false) {
  if (!range_low.has_value() && !range_high.has_value()) {
    if (exclude_range_col_nulls) {
      if (!rcol_is_desc) {
        // `ASC` column: non-NULLs start with `0x00`, NULLs start with `0x01`.
        // `[base_prefix, base_prefix + '\x01')` excludes NULLs at storage seek.
        std::string end_key = base_prefix;
        end_key.push_back(static_cast<char>(KeyCodec::kNullMarker));
        return {base_prefix, std::move(end_key)};
      }
      // `DESC` column: NULLs start with `0xFE`, non-NULLs start with `0xFF`.
      // `[base_prefix + '\xFF', PrefixUpperBound(base_prefix))` skips NULLs.
      std::string start_key = base_prefix;
      start_key.push_back(static_cast<char>(~KeyCodec::kNonNullMarker));
      return {std::move(start_key), KeyCodec::PrefixUpperBound(base_prefix)};
    }
    return {base_prefix, KeyCodec::PrefixUpperBound(base_prefix)};
  }

  if (!rcol_is_desc) {
    std::string start_key;
    if (range_low.has_value()) {
      std::string k_low = base_prefix;
      KeyCodec::EncodeValueAsc(range_low->value, &k_low);
      start_key = range_low->inclusive ? std::move(k_low)
                                       : KeyCodec::PrefixUpperBound(k_low);
    } else {
      start_key = base_prefix;
    }

    std::string end_key;
    if (range_high.has_value()) {
      std::string k_high = base_prefix;
      KeyCodec::EncodeValueAsc(range_high->value, &k_high);
      end_key = range_high->inclusive ? KeyCodec::PrefixUpperBound(k_high)
                                      : std::move(k_high);
    } else {
      // One-sided lower bound (`col >= x` or `col > x`): stop right at the
      // `0x01` ASC NULL marker so NULLs never enter the scan.
      end_key = base_prefix;
      end_key.push_back(static_cast<char>(KeyCodec::kNullMarker));
    }

    return {std::move(start_key), std::move(end_key)};
  }

  // DESC column: SQL upper bound -> byte lower bound (`start_key`);
  //              SQL lower bound -> byte upper bound (`end_key`).
  std::string start_key;
  if (range_high.has_value()) {
    std::string k_start = base_prefix;
    KeyCodec::EncodeValueDesc(range_high->value, &k_start);
    start_key = range_high->inclusive ? std::move(k_start)
                                      : KeyCodec::PrefixUpperBound(k_start);
  } else {
    // One-sided lower bound (`col >= x` or `col > x`): seek directly to the
    // `0xFF` DESC non-NULL prefix so `0xFE` NULL entries are skipped at seek.
    start_key = base_prefix;
    start_key.push_back(static_cast<char>(~KeyCodec::kNonNullMarker));
  }

  std::string end_key;
  if (range_low.has_value()) {
    std::string k_end = base_prefix;
    KeyCodec::EncodeValueDesc(range_low->value, &k_end);
    end_key = range_low->inclusive ? KeyCodec::PrefixUpperBound(k_end)
                                   : std::move(k_end);
  } else {
    end_key = KeyCodec::PrefixUpperBound(base_prefix);
  }

  return {std::move(start_key), std::move(end_key)};
}

// Compares two half-open upper bounds where an empty string denotes `+infinity`
// (end of keyspace).
bool UpperBoundLess(const std::string& a, const std::string& b) noexcept {
  if (a.empty()) {
    return false;
  }
  if (b.empty()) {
    return true;
  }
  return a < b;
}

}  // namespace

PhysicalIndexScan::PhysicalIndexScan(
    std::shared_ptr<const TableCatalogEntry> table, IndexScanSpec spec,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn,
    const ExecContext* exec_ctx, std::vector<RuntimeFilterProbeSpec> rf_probes,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node, size_t max_batch_rows)
    : table_(std::move(table)),
      spec_(std::move(spec)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      rf_probes_(std::move(rf_probes)),
      telemetry_(telemetry),
      plan_node_(plan_node),
      max_batch_rows_(max_batch_rows) {
  if (table_ == nullptr) {
    return;
  }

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

  pk_types_.reserve(table_->pk_col_indices.size());
  for (uint32_t pk_col : table_->pk_col_indices) {
    if (pk_col < table_->columns.size()) {
      pk_types_.push_back(table_->columns[pk_col].type);
    }
  }

  if (spec_.index.has_value()) {
    const IndexCatalogEntry& idx = *spec_.index;
    idx_types_.reserve(idx.key_columns.size());
    idx_is_desc_.reserve(idx.key_columns.size());

    for (const IndexColumnDef& kc : idx.key_columns) {
      if (kc.col_idx < table_->columns.size()) {
        idx_types_.push_back(table_->columns[kc.col_idx].type);
      } else {
        idx_types_.push_back(LogicalType{TypeId::INVALID});
      }
      idx_is_desc_.push_back(kc.is_desc);
    }

    // Precompute direct `(idx_vals | pk_vals)` slot mapping for covering scans
    // so `GetData` extracts projected columns without base-table lookups.
    if (spec_.is_covering) {
      covering_slots_.reserve(projected_col_indices_.size());
      for (uint32_t col_idx : projected_col_indices_) {
        bool found = false;
        for (size_t k = 0; k < idx.key_columns.size(); ++k) {
          if (idx.key_columns[k].col_idx == col_idx) {
            covering_slots_.push_back(CoveringSlot{true, k});
            found = true;
            break;
          }
        }
        if (!found) {
          for (size_t p = 0; p < table_->pk_col_indices.size(); ++p) {
            if (table_->pk_col_indices[p] == col_idx) {
              covering_slots_.push_back(CoveringSlot{false, p});
              found = true;
              break;
            }
          }
        }
        if (!found) {
          covering_slots_valid_ = false;
          break;
        }
      }
    }
  }
}

PhysicalIndexScan::~PhysicalIndexScan() = default;

void PhysicalIndexScan::Close() noexcept { iter_.reset(); }

void PhysicalIndexScan::ResetForResolvedRanges(
    std::vector<ResolvedRange> ranges) noexcept {
  iter_.reset();
  point_keys_.clear();
  point_cursor_ = 0;
  scan_ranges_.clear();
  range_cursor_ = 0;
  initialized_ = false;
  resolved_ranges_ = std::move(ranges);
  bounds_evaluated_ = true;
}

bool PhysicalIndexScan::AllResolvedPointLookups() const noexcept {
  if (resolved_ranges_.empty()) {
    return false;
  }
  for (const ResolvedRange& rng : resolved_ranges_) {
    if (!rng.is_point_lookup) {
      return false;
    }
  }
  return true;
}

Status PhysicalIndexScan::EnsureBoundsEvaluated() {
  if (bounds_evaluated_) {
    return Status::Ok();
  }

  DataChunk single_row;
  single_row.Initialize(std::vector<LogicalType>{}, 1);
  single_row.SetCardinality(1);

  auto eval_bound_expr = [&](const BoundExpr* expr) -> Result<Value> {
    if (expr == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: null BoundExpr inside IndexScanSpec");
    }

    Vector out(expr->return_type, 1);
    if (Status st =
            ExpressionExecutor::Evaluate(*expr, single_row, &out, exec_ctx_);
        !st.ok()) {
      return st;
    }
    return out.GetValue(0);
  };

  resolved_ranges_.clear();
  resolved_ranges_.reserve(spec_.ranges.size());

  // Evaluate each `IndexScanRange` independently so a NULL bound in one `IN`
  // or `OR` branch drops only that branch without suppressing sibling matches.
  for (const IndexScanRange& rng : spec_.ranges) {
    ResolvedRange resolved;
    resolved.is_point_lookup = rng.is_point_lookup;
    resolved.exclude_range_col_nulls = rng.exclude_range_col_nulls;
    resolved.eq_prefix.reserve(rng.eq_prefix_exprs.size());

    bool branch_has_null = false;
    for (const auto& eq_expr : rng.eq_prefix_exprs) {
      auto val_res = eval_bound_expr(eq_expr.get());
      if (!val_res.ok()) {
        return val_res.status();
      }
      if (val_res.value().IsNull()) {
        branch_has_null = true;
        break;
      }
      resolved.eq_prefix.push_back(std::move(val_res.value()));
    }

    if (branch_has_null) {
      continue;
    }

    if (rng.range_low.has_value()) {
      auto low_res = eval_bound_expr(rng.range_low->expr.get());
      if (!low_res.ok()) {
        return low_res.status();
      }
      if (low_res.value().IsNull()) {
        continue;
      }
      resolved.range_low = ResolvedRangeBound{
          std::move(low_res.value()),
          rng.range_low->inclusive,
      };
    }

    if (rng.range_high.has_value()) {
      auto high_res = eval_bound_expr(rng.range_high->expr.get());
      if (!high_res.ok()) {
        return high_res.status();
      }
      if (high_res.value().IsNull()) {
        continue;
      }
      resolved.range_high = ResolvedRangeBound{
          std::move(high_res.value()),
          rng.range_high->inclusive,
      };
    }

    resolved_ranges_.push_back(std::move(resolved));
  }

  ApplyRuntimeFiltersToResolvedRanges();
  bounds_evaluated_ = true;
  return Status::Ok();
}

void PhysicalIndexScan::ApplyRuntimeFiltersToResolvedRanges() {
  active_rfs_.clear();
  if (rf_probes_.empty() || exec_ctx_ == nullptr ||
      !exec_ctx_->enable_runtime_filter ||
      exec_ctx_->runtime_filters == nullptr || table_ == nullptr) {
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
      // Empty or all-NULL build side: short-circuit with 0 RocksDB seeks!
      resolved_ranges_.clear();
      active_rfs_.clear();
      return;
    }
    active_rfs_.push_back(ActiveRuntimeFilter{std::move(state),
                                              spec.probe_col_idx,
                                              spec.table_col_idx});
  }

  if (active_rfs_.empty() || resolved_ranges_.empty()) {
    return;
  }

  // Extract ordered index key column table indices (PK or secondary index).
  std::vector<uint32_t> key_cols;
  if (!spec_.index.has_value()) {
    key_cols = table_->pk_col_indices;
  } else {
    key_cols.reserve(spec_.index->key_columns.size());
    for (const IndexColumnDef& kc : spec_.index->key_columns) {
      key_cols.push_back(kc.col_idx);
    }
  }

  std::vector<ResolvedRange> surviving;
  surviving.reserve(resolved_ranges_.size());

  for (ResolvedRange& rng : resolved_ranges_) {
    bool pruned = false;

    // 1. Prune every equality-prefix column against matching Runtime Filters
    //    (Min/Max + Blocked Bloom).
    for (size_t i = 0; i < rng.eq_prefix.size() && i < key_cols.size(); ++i) {
      const uint32_t kcol = key_cols[i];
      for (const ActiveRuntimeFilter& rf : active_rfs_) {
        if (rf.table_col_idx == kcol &&
            !rf.state->MayContainValue(rng.eq_prefix[i], &rf_jsonb_scratch_)) {
          pruned = true;
          break;
        }
      }
      if (pruned) {
        break;
      }
    }
    if (pruned) {
      continue;
    }

    // 2. Tighten the leading range column's `[range_low, range_high]` bounds
    //    using exact Min/Max (strictly preserving `inclusive = false` on ties).
    if (!rng.is_point_lookup && rng.eq_prefix.size() < key_cols.size()) {
      const uint32_t rcol = key_cols[rng.eq_prefix.size()];
      for (const ActiveRuntimeFilter& rf : active_rfs_) {
        if (rf.table_col_idx != rcol || !rf.state->min_max_valid) {
          continue;
        }
        if (!rng.range_low.has_value() ||
            CompareNonNullPgValues(rf.state->min_val, rng.range_low->value) >
                0) {
          rng.range_low =
              ResolvedRangeBound{rf.state->min_val, /*inclusive=*/true};
        }
        if (!rng.range_high.has_value() ||
            CompareNonNullPgValues(rf.state->max_val, rng.range_high->value) <
                0) {
          rng.range_high =
              ResolvedRangeBound{rf.state->max_val, /*inclusive=*/true};
        }
      }

      if (rng.range_low.has_value() && rng.range_high.has_value()) {
        const int cmp = CompareNonNullPgValues(rng.range_low->value,
                                               rng.range_high->value);
        if (cmp > 0 || (cmp == 0 && (!rng.range_low->inclusive ||
                                     !rng.range_high->inclusive))) {
          continue;
        }
      }
    }

    surviving.push_back(std::move(rng));
  }

  resolved_ranges_ = std::move(surviving);
}

bool PhysicalIndexScan::FilterOutputChunkByRuntimeFilters(DataChunk* chunk) {
  if (active_rfs_.empty() || chunk->size() == 0) {
    return chunk->size() > 0;
  }

  const size_t row_count = chunk->size();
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

  const uint64_t filtered_out = static_cast<uint64_t>(row_count - cur_count);
  if (filtered_out > 0 && telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddRfFilteredRows(plan_node_, filtered_out);
  }

  if (cur_count == 0) {
    chunk->Reset();
    return false;
  }
  if (cur_count < row_count && cur_sel != nullptr) {
    chunk->Slice(*cur_sel, cur_count);
  }
  return true;
}

Result<SourceResult> PhysicalIndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::GetData called with null chunk, table, or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan::GetData: chunk column count mismatch");
  }

  if (spec_.is_covering &&
      (!spec_.index.has_value() || !covering_slots_valid_)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: invalid covering index slot mapping");
  }

  chunk->Reset();

  if (Status st = EnsureBoundsEvaluated(); !st.ok()) {
    return st;
  }

  if (resolved_ranges_.empty()) {
    return SourceResult::FINISHED;
  }

  if (AllResolvedPointLookups()) {
    while (true) {
      chunk->Reset();
      auto res = GetDataPointLookup(chunk);
      if (!res.ok() || res.value() == SourceResult::FINISHED) {
        return res;
      }
      if (FilterOutputChunkByRuntimeFilters(chunk)) {
        return SourceResult::HAVE_MORE_OUTPUT;
      }
    }
  }
  while (true) {
    chunk->Reset();
    auto res = GetDataRangeScan(chunk);
    if (!res.ok() || res.value() == SourceResult::FINISHED) {
      return res;
    }
    if (FilterOutputChunkByRuntimeFilters(chunk)) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }
}

Status PhysicalIndexScan::InitPointLookups() {
  point_keys_.clear();
  point_keys_.reserve(resolved_ranges_.size());

  for (const ResolvedRange& rng : resolved_ranges_) {
    bool has_null = false;
    for (const Value& eq_val : rng.eq_prefix) {
      if (eq_val.IsNull()) {
        has_null = true;
        break;
      }
    }
    if (has_null) {
      continue;
    }

    if (!spec_.index.has_value()) {
      if (rng.eq_prefix.size() != table_->pk_col_indices.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: PK point lookup arity mismatch");
      }
      point_keys_.push_back(
          KeyCodec::EncodeTableLogicalKey(table_->table_id, rng.eq_prefix));
    } else {
      const IndexCatalogEntry& idx = *spec_.index;
      if (!idx.is_unique || rng.eq_prefix.size() != idx.key_columns.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: secondary point lookup requires full unique "
            "key");
      }
      point_keys_.push_back(KeyCodec::EncodeIndexSearchPrefix(
          table_->table_id, idx.index_id, /*is_unique=*/true, rng.eq_prefix,
          idx_is_desc_));
    }
  }

  // Sort and deduplicate encoded keys so duplicate `IN ($1, $2)` / `OR` point
  // lookups never emit duplicate rows or issue redundant `txn_->Get()` calls.
  // Reverse the sorted unique keys when `scan_direction == BACKWARD` so point
  // multi-lookups honor descending `OrderSpec`s identically to range scans.
  if (point_keys_.size() > 1) {
    std::sort(point_keys_.begin(), point_keys_.end());
    point_keys_.erase(std::unique(point_keys_.begin(), point_keys_.end()),
                      point_keys_.end());
    if (spec_.scan_direction == ScanDirection::BACKWARD) {
      std::reverse(point_keys_.begin(), point_keys_.end());
    }
  }

  point_cursor_ = 0;
  return Status::Ok();
}

Result<SourceResult> PhysicalIndexScan::GetDataPointLookup(DataChunk* chunk) {
  if (!initialized_) {
    if (Status st = InitPointLookups(); !st.ok()) {
      return st;
    }
    initialized_ = true;
  }

  const size_t batch_cap =
      (max_batch_rows_ > 0) ? std::min(max_batch_rows_, kStandardVectorSize)
                            : kStandardVectorSize;
  size_t row_count = 0;
  while (row_count < batch_cap && point_cursor_ < point_keys_.size()) {
    const std::string& key = point_keys_[point_cursor_++];

    // Primary Key point lookup: single `txn_->Get(pk_key)` directly on `cf_data`.
    if (!spec_.index.has_value()) {
      auto row_res = txn_->Get(key);
      if (!row_res.ok()) {
        return row_res.status();
      }
      if (!row_res.value().has_value()) {
        continue;
      }

      if (Status st = DecodeLiveRowToChunk(
              *row_res.value(), full_schema_types_, projected_col_indices_,
              chunk, row_count);
          !st.ok()) {
        return st;
      }
      ++row_count;
      continue;
    }

    // Unique secondary index point lookup under `[0x02][tid][iid][0x01]`.
    auto idx_res = txn_->Get(key);
    if (!idx_res.ok()) {
      return idx_res.status();
    }
    if (!idx_res.value().has_value()) {
      continue;
    }

    // Covering fast path with zero projected columns (e.g. `SEMI`/`ANTI`
    // existence probe): existence of the index entry alone suffices.
    if (spec_.is_covering && projected_col_indices_.empty()) {
      ++row_count;
      continue;
    }

    auto decoded_idx = KeyCodec::DecodeIndexEntry(
        key, *idx_res.value(), /*is_unique=*/true, idx_types_, idx_is_desc_,
        pk_types_);
    if (!decoded_idx.ok()) {
      return decoded_idx.status();
    }

    if (spec_.is_covering) {
      const auto& idx_vals = decoded_idx.value().idx_vals;
      const auto& pk_vals = decoded_idx.value().pk_vals;
      for (size_t c = 0; c < covering_slots_.size(); ++c) {
        const CoveringSlot slot = covering_slots_[c];
        const Value& val =
            slot.from_idx ? idx_vals[slot.pos] : pk_vals[slot.pos];
        chunk->data(c).SetValue(row_count, val);
      }
      ++row_count;
      continue;
    }

    // Non-covering: follow embedded PK to clustered table row and decode.
    const std::string pk_key = KeyCodec::EncodeTableLogicalKey(
        table_->table_id, decoded_idx.value().pk_vals);
    auto row_res = txn_->Get(pk_key);
    if (!row_res.ok()) {
      return row_res.status();
    }
    if (!row_res.value().has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: secondary index entry references missing table "
          "row");
    }

    if (Status st = DecodeLiveRowToChunk(
            *row_res.value(), full_schema_types_, projected_col_indices_,
            chunk, row_count);
        !st.ok()) {
      return st;
    }
    ++row_count;
  }

  if (row_count == 0) {
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(row_count);
  return SourceResult::HAVE_MORE_OUTPUT;
}

Status PhysicalIndexScan::InitRangeScans() {
  scan_ranges_.clear();

  // Keep `0x00` (NULL partition) and `0x01` (non-NULL partition) ranges in
  // separate vectors for single-column unique indexes so `PrefixUpperBound(
  // prefix + 0x00) == prefix + 0x01` NEVER coalesces them into a single
  // interval and we can order NULLs FIRST vs NULLS LAST independently.
  const bool split_single_col_unique =
      spec_.index.has_value() && spec_.index->is_unique &&
      spec_.index->key_columns.size() == 1;

  std::vector<ScanRange> null_partition_ranges;
  std::vector<ScanRange> main_ranges;
  main_ranges.reserve(resolved_ranges_.size() * 2);

  auto push_if_non_empty = [](std::vector<ScanRange>* dst,
                              std::string start_key, std::string end_key) {
    // Drop inverted/empty intervals (`start_key >= end_key` when bounded).
    if (!end_key.empty() && start_key >= end_key) {
      return;
    }
    dst->push_back(ScanRange{std::move(start_key), std::move(end_key)});
  };

  // Helper returning true when every key column of a secondary index is
  // catalog `NOT NULL`, meaning the unique `0x00` NULL partition is provably
  // empty and can be skipped cleanly.
  auto all_index_cols_not_null = [&]() -> bool {
    if (!spec_.index.has_value()) {
      return true;
    }
    for (const IndexColumnDef& kc : spec_.index->key_columns) {
      if (kc.col_idx >= table_->columns.size() ||
          table_->columns[kc.col_idx].nullable) {
        return false;
      }
    }
    return true;
  };

  for (const ResolvedRange& rng : resolved_ranges_) {
    bool has_null = false;
    for (const Value& eq_val : rng.eq_prefix) {
      if (eq_val.IsNull()) {
        has_null = true;
        break;
      }
    }
    if (has_null ||
        (rng.range_low.has_value() && rng.range_low->value.IsNull()) ||
        (rng.range_high.has_value() && rng.range_high->value.IsNull())) {
      continue;
    }

    const bool has_range =
        rng.range_low.has_value() || rng.range_high.has_value();

    if (!spec_.index.has_value()) {
      if (rng.eq_prefix.size() > table_->pk_col_indices.size() ||
          (has_range && rng.eq_prefix.size() >= table_->pk_col_indices.size())) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalIndexScan: PK scan prefix exceeds primary key width");
      }

      const std::string base_prefix =
          rng.eq_prefix.empty()
              ? KeyCodec::EncodeTablePrefix(table_->table_id)
              : KeyCodec::EncodeTableLogicalKey(table_->table_id,
                                                rng.eq_prefix);
      auto [start_key, end_key] = BuildRangeForBasePrefix(
          base_prefix, rng.range_low, rng.range_high, /*rcol_is_desc=*/false);
      push_if_non_empty(&main_ranges, std::move(start_key), std::move(end_key));
      continue;
    }

    const IndexCatalogEntry& idx = *spec_.index;
    const size_t key_col_count = idx.key_columns.size();
    if (rng.eq_prefix.size() > key_col_count ||
        (has_range && rng.eq_prefix.size() >= key_col_count)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: index scan prefix exceeds key column count");
    }

    const size_t matched_prefix = rng.eq_prefix.size() + (has_range ? 1u : 0u);
    const bool exclude_nulls =
        rng.exclude_range_col_nulls && (rng.eq_prefix.size() < key_col_count);
    const bool rcol_is_desc =
        (has_range || exclude_nulls) ? idx_is_desc_[rng.eq_prefix.size()]
                                     : false;

    // Unique indexes partition rows into `0x00` (any key column is NULL, with
    // PK suffix) and `0x01` (all key columns non-NULL). Emit `0x00` whenever
    // at least one key column is unconstrained (`matched_prefix < key_col_count`)
    // AND at least one key column is nullable in the catalog AND NULL exclusion
    // is not explicitly requested (`!exclude_nulls`).
    if (idx.is_unique && matched_prefix < key_col_count &&
        !all_index_cols_not_null() && !exclude_nulls) {
      std::string null_part_prefix =
          KeyCodec::EncodeIndexPrefix(table_->table_id, idx.index_id);
      null_part_prefix.push_back(
          static_cast<char>(KeyCodec::kUniqueNullMarker));
      for (size_t i = 0; i < rng.eq_prefix.size(); ++i) {
        AppendOrderedKeyValue(rng.eq_prefix[i], idx_is_desc_[i],
                              &null_part_prefix);
      }
      auto [null_start, null_end] = BuildRangeForBasePrefix(
          null_part_prefix, rng.range_low, rng.range_high, rcol_is_desc);
      push_if_non_empty(
          split_single_col_unique ? &null_partition_ranges : &main_ranges,
          std::move(null_start), std::move(null_end));
    }

    const std::string main_prefix = KeyCodec::EncodeIndexSearchPrefix(
        table_->table_id, idx.index_id, idx.is_unique, rng.eq_prefix,
        idx_is_desc_);
    // For single-column unique indexes with empty prefix, `main_prefix` is
    // already the `0x01` non-NULL partition so no extra NULL marker byte is
    // needed; for all other indexes, narrow to non-NULLs on `key_cols[eq_len]`.
    const bool narrow_main_non_null =
        exclude_nulls && !(split_single_col_unique && rng.eq_prefix.empty());
    auto [main_start, main_end] = BuildRangeForBasePrefix(
        main_prefix, rng.range_low, rng.range_high, rcol_is_desc,
        narrow_main_non_null);
    push_if_non_empty(&main_ranges, std::move(main_start), std::move(main_end));
  }

  // Sort and coalesce overlapping or adjacent half-open byte intervals
  // `[start_key, end_key)` within a single partition so every distinct key in
  // RocksDB is visited at most once regardless of overlapping `OR`/`IN` bounds.
  auto sort_and_coalesce = [&](std::vector<ScanRange>* vec) {
    if (vec->size() > 1) {
      std::sort(vec->begin(), vec->end(),
                [](const ScanRange& a, const ScanRange& b) {
                  if (a.start_key != b.start_key) {
                    return a.start_key < b.start_key;
                  }
                  return UpperBoundLess(a.end_key, b.end_key);
                });

      std::vector<ScanRange> merged;
      merged.reserve(vec->size());
      for (ScanRange& rng : *vec) {
        if (merged.empty()) {
          merged.push_back(std::move(rng));
          continue;
        }

        ScanRange& cur = merged.back();
        if (cur.end_key.empty() || rng.start_key <= cur.end_key) {
          if (UpperBoundLess(cur.end_key, rng.end_key)) {
            cur.end_key = std::move(rng.end_key);
          }
        } else {
          merged.push_back(std::move(rng));
        }
      }
      *vec = std::move(merged);
    }

    if (spec_.scan_direction == ScanDirection::BACKWARD && vec->size() > 1) {
      std::reverse(vec->begin(), vec->end());
    }
  };

  sort_and_coalesce(&main_ranges);

  if (split_single_col_unique && !null_partition_ranges.empty()) {
    sort_and_coalesce(&null_partition_ranges);
    const bool default_nulls_first =
        idx_is_desc_[0] ^ (spec_.scan_direction == ScanDirection::BACKWARD);
    const bool emit_nulls_first =
        spec_.unique_nulls_first.value_or(default_nulls_first);

    scan_ranges_.reserve(null_partition_ranges.size() + main_ranges.size());
    if (emit_nulls_first) {
      for (auto& r : null_partition_ranges) {
        scan_ranges_.push_back(std::move(r));
      }
      for (auto& r : main_ranges) {
        scan_ranges_.push_back(std::move(r));
      }
    } else {
      for (auto& r : main_ranges) {
        scan_ranges_.push_back(std::move(r));
      }
      for (auto& r : null_partition_ranges) {
        scan_ranges_.push_back(std::move(r));
      }
    }
  } else {
    scan_ranges_ = std::move(main_ranges);
  }

  range_cursor_ = 0;
  return Status::Ok();
}

Status PhysicalIndexScan::AdvanceToNextValidRange() {
  iter_.reset();

  while (range_cursor_ < scan_ranges_.size()) {
    const ScanRange& rng = scan_ranges_[range_cursor_++];
    iter_ = txn_->ScanRange(rng.start_key, rng.end_key, spec_.scan_direction);
    if (!iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan failed to open MVCC range iterator");
    }
    if (!iter_->status().ok()) {
      return iter_->status();
    }
    if (iter_->Valid()) {
      return Status::Ok();
    }
  }

  iter_.reset();
  return Status::Ok();
}

Result<SourceResult> PhysicalIndexScan::GetDataRangeScan(DataChunk* chunk) {
  if (!initialized_) {
    if (Status st = InitRangeScans(); !st.ok()) {
      return st;
    }
    initialized_ = true;
    if (Status st = AdvanceToNextValidRange(); !st.ok()) {
      return st;
    }
  }

  if (iter_ != nullptr && !iter_->status().ok()) {
    return iter_->status();
  }

  const size_t batch_cap =
      (max_batch_rows_ > 0) ? std::min(max_batch_rows_, kStandardVectorSize)
                            : kStandardVectorSize;
  size_t row_count = 0;
  while (row_count < batch_cap && iter_ != nullptr && iter_->Valid()) {
    if (!spec_.index.has_value()) {
      // Primary Key range scan: rows live directly at `iter_->Value()`.
      if (Status st = DecodeLiveRowToChunk(
              iter_->Value(), full_schema_types_, projected_col_indices_,
              chunk, row_count);
          !st.ok()) {
        return st;
      }
      ++row_count;
    } else if (spec_.is_covering && projected_col_indices_.empty()) {
      // Zero-column covering secondary scan (`SEMI`/`ANTI` existence check or
      // `COUNT(*)`): no index decoding or base-table `Get()` required.
      ++row_count;
    } else {
      // Secondary or unique index range scan.
      auto decoded_idx = KeyCodec::DecodeIndexEntry(
          iter_->LogicalKey(), iter_->Value(), spec_.index->is_unique,
          idx_types_, idx_is_desc_, pk_types_);
      if (!decoded_idx.ok()) {
        return decoded_idx.status();
      }

      const auto& idx_vals = decoded_idx.value().idx_vals;
      const auto& pk_vals = decoded_idx.value().pk_vals;

      if (spec_.is_covering) {
        // Covering index scan: extract all projected columns straight from
        // `(idx_vals, pk_vals)` with zero base-table `Get()` calls.
        for (size_t c = 0; c < covering_slots_.size(); ++c) {
          const CoveringSlot slot = covering_slots_[c];
          const Value& val =
              slot.from_idx ? idx_vals[slot.pos] : pk_vals[slot.pos];
          chunk->data(c).SetValue(row_count, val);
        }
      } else {
        const std::string pk_key =
            KeyCodec::EncodeTableLogicalKey(table_->table_id, pk_vals);
        auto row_res = txn_->Get(pk_key);
        if (!row_res.ok()) {
          return row_res.status();
        }
        if (!row_res.value().has_value()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PhysicalIndexScan: secondary index entry references missing "
              "table row");
        }

        if (Status st = DecodeLiveRowToChunk(
                *row_res.value(), full_schema_types_, projected_col_indices_,
                chunk, row_count);
            !st.ok()) {
          return st;
        }
      }
      ++row_count;
    }

    iter_->Next();
    if (!iter_->status().ok()) {
      return iter_->status();
    }
    if (!iter_->Valid()) {
      if (Status st = AdvanceToNextValidRange(); !st.ok()) {
        return st;
      }
    }
  }

  if (row_count == 0) {
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(row_count);
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
