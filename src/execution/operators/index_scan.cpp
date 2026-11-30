// =============================================================================
// execution/operators/index_scan.cpp — MVCC Point & Range Index Scan Source
// =============================================================================

#include "execution/scan_operators.hpp"

#include <cmath>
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
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

using ResolvedRangeBound = PhysicalIndexScan::ResolvedRangeBound;

// Implements PostgreSQL's total ordering over IEEE-754 doubles:
//   -Inf < finite < +Inf < NaN, with -0.0 == +0.0 and NaN == NaN.
int CompareFloat8Pg(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan && b_nan) {
    return 0;
  }
  if (a_nan) {
    return 1;
  }
  if (b_nan) {
    return -1;
  }
  if (a < b) {
    return -1;
  }
  if (a > b) {
    return 1;
  }
  return 0;
}

// Compares two non-NULL SQL values of identical `LogicalType`.
int CompareNonNullSqlValues(const Value& a, const Value& b) noexcept {
  switch (a.Type().id) {
    case TypeId::BOOLEAN: {
      const int ba = a.GetBool() ? 1 : 0;
      const int bb = b.GetBool() ? 1 : 0;
      return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
    }

    case TypeId::INT4: {
      const int32_t ia = a.GetInt4();
      const int32_t ib = b.GetInt4();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }

    case TypeId::INT8: {
      const int64_t ia = a.GetInt8();
      const int64_t ib = b.GetInt8();
      return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
    }

    case TypeId::FLOAT8:
      return CompareFloat8Pg(a.GetFloat8(), b.GetFloat8());

    case TypeId::TEXT: {
      const std::string& sa = a.GetText();
      const std::string& sb = b.GetText();
      return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    }

    case TypeId::NUMERIC: {
      const Int128 na = a.GetNumeric();
      const Int128 nb = b.GetNumeric();
      return (na < nb) ? -1 : ((na > nb) ? 1 : 0);
    }

    case TypeId::DATE: {
      const int32_t da = a.GetDate();
      const int32_t db = b.GetDate();
      return (da < db) ? -1 : ((da > db) ? 1 : 0);
    }

    case TypeId::TIMESTAMP: {
      const int64_t ta = a.GetTimestamp();
      const int64_t tb = b.GetTimestamp();
      return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }

  return 0;
}

// Defensive boundary verification on the decoded range column value.
// SQL range predicates (`<`, `<=`, `>`, `>=`) never match `NULL`, so any NULL
// value on the range column is strictly rejected here as well as at seek time.
bool MatchesRangeBounds(const Value& val,
                        const std::optional<ResolvedRangeBound>& range_low,
                        const std::optional<ResolvedRangeBound>& range_high) {
  if (!range_low.has_value() && !range_high.has_value()) {
    return true;
  }

  if (val.IsNull()) {
    return false;
  }

  if (range_low.has_value()) {
    if (val.Type() != range_low->value.Type()) {
      return false;
    }
    const int cmp = CompareNonNullSqlValues(val, range_low->value);
    if (range_low->inclusive ? (cmp < 0) : (cmp <= 0)) {
      return false;
    }
  }

  if (range_high.has_value()) {
    if (val.Type() != range_high->value.Type()) {
      return false;
    }
    const int cmp = CompareNonNullSqlValues(val, range_high->value);
    if (range_high->inclusive ? (cmp > 0) : (cmp >= 0)) {
      return false;
    }
  }

  return true;
}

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
// naturally produce `start_key >= end_key`, causing `TxnIterator` to yield 0 rows.
std::pair<std::string, std::string> BuildRangeForBasePrefix(
    const std::string& base_prefix,
    const std::optional<ResolvedRangeBound>& range_low,
    const std::optional<ResolvedRangeBound>& range_high, bool rcol_is_desc) {
  if (!range_low.has_value() && !range_high.has_value()) {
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

void PopulateChunkRow(DataChunk* chunk, size_t row_idx,
                      std::span<const Value> row_vals) {
  for (size_t c = 0; c < row_vals.size(); ++c) {
    chunk->data(c).SetValue(row_idx, row_vals[c]);
  }
}

}  // namespace

PhysicalIndexScan::PhysicalIndexScan(
    std::shared_ptr<const TableCatalogEntry> table, IndexScanSpec spec,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn,
    const ExecContext* exec_ctx)
    : table_(std::move(table)),
      spec_(std::move(spec)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn),
      exec_ctx_(exec_ctx) {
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

  resolved_eq_prefix_.clear();
  resolved_eq_prefix_.reserve(spec_.eq_prefix_exprs.size());
  for (const auto& eq_expr : spec_.eq_prefix_exprs) {
    auto val_res = eval_bound_expr(eq_expr.get());
    if (!val_res.ok()) {
      return val_res.status();
    }
    if (val_res.value().IsNull()) {
      // SQL equality/range against `NULL` yields UNKNOWN (never matches any
      // row); mark evaluated and short-circuit cleanly without invoking
      // `KeyCodec`.
      has_null_bound_ = true;
      bounds_evaluated_ = true;
      return Status::Ok();
    }
    resolved_eq_prefix_.push_back(std::move(val_res.value()));
  }

  resolved_range_low_.reset();
  if (spec_.range_low.has_value()) {
    auto low_res = eval_bound_expr(spec_.range_low->expr.get());
    if (!low_res.ok()) {
      return low_res.status();
    }
    if (low_res.value().IsNull()) {
      has_null_bound_ = true;
      bounds_evaluated_ = true;
      return Status::Ok();
    }
    resolved_range_low_ = ResolvedRangeBound{
        std::move(low_res.value()),
        spec_.range_low->inclusive,
    };
  }

  resolved_range_high_.reset();
  if (spec_.range_high.has_value()) {
    auto high_res = eval_bound_expr(spec_.range_high->expr.get());
    if (!high_res.ok()) {
      return high_res.status();
    }
    if (high_res.value().IsNull()) {
      has_null_bound_ = true;
      bounds_evaluated_ = true;
      return Status::Ok();
    }
    resolved_range_high_ = ResolvedRangeBound{
        std::move(high_res.value()),
        spec_.range_high->inclusive,
    };
  }

  bounds_evaluated_ = true;
  return Status::Ok();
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
  if (has_null_bound_) {
    return SourceResult::FINISHED;
  }

  if (spec_.is_point_lookup) {
    return GetDataPointLookup(chunk);
  }
  return GetDataRangeScan(chunk);
}

Result<SourceResult> PhysicalIndexScan::GetDataPointLookup(DataChunk* chunk) {
  if (point_finished_) {
    return SourceResult::FINISHED;
  }
  point_finished_ = true;

  for (const Value& eq_val : resolved_eq_prefix_) {
    if (eq_val.IsNull()) {
      return SourceResult::FINISHED;
    }
  }

  // Primary Key point lookup: single `txn_->Get(pk_key)` directly on `cf_data`.
  if (!spec_.index.has_value()) {
    if (resolved_eq_prefix_.size() != table_->pk_col_indices.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: PK point lookup arity mismatch");
    }

    const std::string pk_key = KeyCodec::EncodeTableLogicalKey(
        table_->table_id, resolved_eq_prefix_);
    auto row_res = txn_->Get(pk_key);
    if (!row_res.ok()) {
      return row_res.status();
    }
    if (!row_res.value().has_value()) {
      return SourceResult::FINISHED;
    }

    auto decoded = RowCodec::DecodeRow(*row_res.value(), full_schema_types_,
                                       projected_col_indices_);
    if (!decoded.ok()) {
      return decoded.status();
    }

    PopulateChunkRow(chunk, 0, decoded.value());
    chunk->SetCardinality(1);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // Unique secondary index point lookup: single `txn_->Get(idx_key)` under
  // the `[0x02][tid][iid][0x01]` non-NULL partition.
  const IndexCatalogEntry& idx = *spec_.index;
  if (!idx.is_unique ||
      resolved_eq_prefix_.size() != idx.key_columns.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: secondary point lookup requires full unique key");
  }

  const std::string idx_key = KeyCodec::EncodeIndexSearchPrefix(
      table_->table_id, idx.index_id, /*is_unique=*/true,
      resolved_eq_prefix_, idx_is_desc_);

  auto idx_res = txn_->Get(idx_key);
  if (!idx_res.ok()) {
    return idx_res.status();
  }
  if (!idx_res.value().has_value()) {
    return SourceResult::FINISHED;
  }

  auto decoded_idx = KeyCodec::DecodeIndexEntry(
      idx_key, *idx_res.value(), /*is_unique=*/true, idx_types_, idx_is_desc_,
      pk_types_);
  if (!decoded_idx.ok()) {
    return decoded_idx.status();
  }

  // Covering fast-path: decode projected columns straight from index entry
  // without issuing a second `txn_->Get(pk_key)` base-table lookup.
  if (spec_.is_covering) {
    const auto& idx_vals = decoded_idx.value().idx_vals;
    const auto& pk_vals = decoded_idx.value().pk_vals;
    for (size_t c = 0; c < covering_slots_.size(); ++c) {
      const CoveringSlot slot = covering_slots_[c];
      const Value& val =
          slot.from_idx ? idx_vals[slot.pos] : pk_vals[slot.pos];
      chunk->data(c).SetValue(0, val);
    }
    chunk->SetCardinality(1);
    return SourceResult::HAVE_MORE_OUTPUT;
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
        "PhysicalIndexScan: secondary index entry references missing table row");
  }

  auto decoded_row = RowCodec::DecodeRow(*row_res.value(), full_schema_types_,
                                         projected_col_indices_);
  if (!decoded_row.ok()) {
    return decoded_row.status();
  }

  PopulateChunkRow(chunk, 0, decoded_row.value());
  chunk->SetCardinality(1);
  return SourceResult::HAVE_MORE_OUTPUT;
}

Status PhysicalIndexScan::InitRangeScans() {
  for (const Value& eq_val : resolved_eq_prefix_) {
    if (eq_val.IsNull()) {
      return Status::Ok();
    }
  }
  if (resolved_range_low_.has_value() && resolved_range_low_->value.IsNull()) {
    return Status::Ok();
  }
  if (resolved_range_high_.has_value() &&
      resolved_range_high_->value.IsNull()) {
    return Status::Ok();
  }

  const bool has_range =
      resolved_range_low_.has_value() || resolved_range_high_.has_value();

  if (!spec_.index.has_value()) {
    if (resolved_eq_prefix_.size() > table_->pk_col_indices.size() ||
        (has_range &&
         resolved_eq_prefix_.size() >= table_->pk_col_indices.size())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalIndexScan: PK scan prefix exceeds primary key width");
    }

    const std::string base_prefix = KeyCodec::EncodeTableLogicalKey(
        table_->table_id, resolved_eq_prefix_);
    auto [start_key, end_key] = BuildRangeForBasePrefix(
        base_prefix, resolved_range_low_, resolved_range_high_,
        /*rcol_is_desc=*/false);
    scan_ranges_.push_back(
        ScanRange{std::move(start_key), std::move(end_key)});
    return Status::Ok();
  }

  const IndexCatalogEntry& idx = *spec_.index;
  const size_t key_col_count = idx.key_columns.size();
  if (resolved_eq_prefix_.size() > key_col_count ||
      (has_range && resolved_eq_prefix_.size() >= key_col_count)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalIndexScan: index scan prefix exceeds key column count");
  }

  const size_t matched_prefix =
      resolved_eq_prefix_.size() + (has_range ? 1u : 0u);
  const bool rcol_is_desc =
      has_range ? idx_is_desc_[resolved_eq_prefix_.size()] : false;

  // Unique indexes partition rows into `0x00` (any key column is NULL, with PK
  // suffix) and `0x01` (all key columns non-NULL). When a composite unique
  // index has at least one unconstrained trailing column (`matched_prefix <
  // key_col_count`), matching rows may contain NULL in that trailing column and
  // reside under `0x00`, so scan BOTH `[0x00]` and `[0x01]` partitions.
  if (idx.is_unique && matched_prefix < key_col_count) {
    std::string null_part_prefix =
        KeyCodec::EncodeIndexPrefix(table_->table_id, idx.index_id);
    null_part_prefix.push_back(static_cast<char>(KeyCodec::kUniqueNullMarker));
    for (size_t i = 0; i < resolved_eq_prefix_.size(); ++i) {
      AppendOrderedKeyValue(resolved_eq_prefix_[i], idx_is_desc_[i],
                            &null_part_prefix);
    }
    auto [null_start, null_end] = BuildRangeForBasePrefix(
        null_part_prefix, resolved_range_low_, resolved_range_high_,
        rcol_is_desc);
    scan_ranges_.push_back(
        ScanRange{std::move(null_start), std::move(null_end)});
  }

  const std::string main_prefix = KeyCodec::EncodeIndexSearchPrefix(
      table_->table_id, idx.index_id, idx.is_unique, resolved_eq_prefix_,
      idx_is_desc_);
  auto [main_start, main_end] = BuildRangeForBasePrefix(
      main_prefix, resolved_range_low_, resolved_range_high_, rcol_is_desc);
  scan_ranges_.push_back(
      ScanRange{std::move(main_start), std::move(main_end)});

  return Status::Ok();
}

Status PhysicalIndexScan::AdvanceToNextValidRange() {
  iter_.reset();

  while (range_cursor_ < scan_ranges_.size()) {
    const ScanRange& rng = scan_ranges_[range_cursor_++];
    iter_ = txn_->ScanRange(rng.start_key, rng.end_key);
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

  const bool has_range =
      resolved_range_low_.has_value() || resolved_range_high_.has_value();
  const size_t rcol_pos = resolved_eq_prefix_.size();

  size_t row_count = 0;
  while (row_count < kStandardVectorSize && iter_ != nullptr &&
         iter_->Valid()) {
    if (!spec_.index.has_value()) {
      // Primary Key range scan: rows live directly at `iter_->Value()`.
      if (has_range) {
        auto pk_vals =
            KeyCodec::DecodeTablePkValues(iter_->LogicalKey(), pk_types_);
        if (!pk_vals.ok()) {
          return pk_vals.status();
        }
        if (!MatchesRangeBounds(pk_vals.value()[rcol_pos], resolved_range_low_,
                                resolved_range_high_)) {
          iter_->Next();
          if (!iter_->status().ok()) {
            return iter_->status();
          }
          if (!iter_->Valid()) {
            if (Status st = AdvanceToNextValidRange(); !st.ok()) {
              return st;
            }
          }
          continue;
        }
      }

      auto decoded = RowCodec::DecodeRow(iter_->Value(), full_schema_types_,
                                         projected_col_indices_);
      if (!decoded.ok()) {
        return decoded.status();
      }
      PopulateChunkRow(chunk, row_count, decoded.value());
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

      if (!has_range ||
          MatchesRangeBounds(idx_vals[rcol_pos], resolved_range_low_,
                             resolved_range_high_)) {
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

          auto decoded_row = RowCodec::DecodeRow(
              *row_res.value(), full_schema_types_, projected_col_indices_);
          if (!decoded_row.ok()) {
            return decoded_row.status();
          }
          PopulateChunkRow(chunk, row_count, decoded_row.value());
        }
        ++row_count;
      }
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
