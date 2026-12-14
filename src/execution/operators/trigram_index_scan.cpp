// =============================================================================
// execution/operators/trigram_index_scan.cpp — MVCC Trigram Inverted Index Scan
// =============================================================================

#include "execution/operators/trigram_index_scan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/table_row_codec.hpp"
#include "common/base/config.hpp"
#include "common/base/text_utils.hpp"
#include "common/vector/vector.hpp"
#include "execution/pipeline.hpp"
#include "storage/key_codec.hpp"
#include "text_index/bm25_segment.hpp"
#include "text_index/text_delta_store.hpp"
#include "text_index/text_index.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

constexpr size_t kTrigramCandidateBatchSize = 256;

[[nodiscard]] uint64_t SaturatingAddU64(uint64_t a, uint64_t b) noexcept {
  return (b > std::numeric_limits<uint64_t>::max() - a)
             ? std::numeric_limits<uint64_t>::max()
             : (a + b);
}

// Evaluates a column-free `PhysicalExpr` once against a 1-row empty `DataChunk`.
[[nodiscard]] Result<Value> EvalScalarOnce(const PhysicalExpr& expr,
                                           const ExecContext* exec_ctx) {
  DataChunk empty_chunk;
  empty_chunk.SetCardinality(1);
  Vector out_vec(expr.return_type, 1);
  if (Status st =
          ExpressionExecutor::Evaluate(expr, empty_chunk, &out_vec, exec_ctx);
      !st.ok()) {
    return st;
  }
  return out_vec.GetValue(0);
}

// Converts a numeric threshold `Value` (`FLOAT8`/`INT4`/`INT8`/`NUMERIC`) to
// `double`, returning `std::nullopt` for `SQL NULL`.
[[nodiscard]] Result<std::optional<double>> ValueToThresholdDouble(
    const Value& v) {
  if (v.IsNull()) {
    return std::optional<double>{std::nullopt};
  }
  switch (v.Type().id) {
    case TypeId::FLOAT8:
      return std::optional<double>{v.GetFloat8()};
    case TypeId::INT4:
      return std::optional<double>{static_cast<double>(v.GetInt4())};
    case TypeId::INT8:
      return std::optional<double>{static_cast<double>(v.GetInt8())};
    case TypeId::NUMERIC: {
      const double scale = std::pow(10.0, static_cast<double>(v.Type().scale));
      return std::optional<double>{static_cast<double>(v.GetNumeric()) / scale};
    }
    default:
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "similarity threshold must be numeric, got {}",
                            v.Type().Name());
  }
}

}  // namespace

PhysicalTrigramIndexScan::PhysicalTrigramIndexScan(
    std::shared_ptr<const TableCatalogEntry> table, IndexCatalogEntry index,
    uint32_t indexed_col_idx, TrigramScanMode mode,
    std::vector<std::vector<TrigramPatternAtom>> pattern_dnf,
    std::unique_ptr<PhysicalExpr> query_expr,
    std::unique_ptr<PhysicalExpr> threshold_expr, bool threshold_inclusive,
    bool require_match, uint64_t limit, uint64_t offset,
    std::vector<uint32_t> projected_col_indices, bool emit_similarity_col,
    std::unique_ptr<PhysicalExpr> residual_filter, const Transaction* txn,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : table_(std::move(table)),
      index_(std::move(index)),
      indexed_col_idx_(indexed_col_idx),
      mode_(mode),
      pattern_dnf_(std::move(pattern_dnf)),
      query_expr_(std::move(query_expr)),
      threshold_expr_(std::move(threshold_expr)),
      threshold_inclusive_(threshold_inclusive),
      require_match_(require_match),
      limit_(limit),
      offset_(offset),
      projected_col_indices_(std::move(projected_col_indices)),
      emit_similarity_col_(emit_similarity_col),
      residual_filter_(std::move(residual_filter)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node) {
  if (table_ != nullptr) {
    full_schema_types_.reserve(table_->columns.size());
    all_col_indices_.reserve(table_->columns.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(table_->columns.size());
         ++i) {
      full_schema_types_.push_back(table_->columns[i].type);
      all_col_indices_.push_back(i);
    }

    output_types_.reserve(projected_col_indices_.size() +
                          (emit_similarity_col_ ? 1u : 0u));
    for (uint32_t col_idx : projected_col_indices_) {
      if (col_idx < table_->columns.size()) {
        output_types_.push_back(table_->columns[col_idx].type);
      } else {
        output_types_.push_back(LogicalType{TypeId::INT4});
      }
    }
    if (emit_similarity_col_) {
      output_types_.push_back(LogicalType{TypeId::FLOAT8});
    }
  }

  if (residual_filter_ != nullptr) {
    filter_exec_ =
        std::make_unique<ExpressionExecutor>(*residual_filter_, exec_ctx_);
  }
}

size_t PhysicalTrigramIndexScan::PreferredBatchCapacity() const noexcept {
  if (mode_ == TrigramScanMode::SIMILARITY_TOPK && limit_ > 0 &&
      limit_ <= kStandardVectorSize) {
    return static_cast<size_t>(limit_);
  }
  return kStandardVectorSize;
}

bool PhysicalTrigramIndexScan::ResultRowBetter(const ResultRow& a,
                                               const ResultRow& b) noexcept {
  // DESC NULLS LAST: non-NULL beats NULL; higher finite similarity first;
  // deterministic ascending `logical_pk` tie-break.
  if (a.sim_is_null != b.sim_is_null) {
    return !a.sim_is_null;
  }
  if (!a.sim_is_null) {
    if (a.similarity != b.similarity) {
      return a.similarity > b.similarity;
    }
  }
  return a.logical_pk < b.logical_pk;
}

Status PhysicalTrigramIndexScan::VerifyCandidateBatch(
    std::string_view tbl_prefix,
    const std::vector<std::pair<std::string, double>>& batch,
    std::vector<ResultRow>* accepted) {
  if (batch.empty()) {
    return Status::Ok();
  }

  std::vector<std::string> full_keys;
  std::vector<std::string_view> key_views;
  full_keys.reserve(batch.size());
  key_views.reserve(batch.size());
  for (const auto& [pk, sim] : batch) {
    (void)sim;
    std::string k;
    k.reserve(tbl_prefix.size() + pk.size());
    k.append(tbl_prefix);
    k.append(pk);
    full_keys.push_back(std::move(k));
    key_views.emplace_back(full_keys.back());
  }

  auto mg_res = txn_->MultiGet(key_views);
  if (!mg_res.ok()) {
    return mg_res.status();
  }
  const auto& payloads = mg_res.value();

  // Zero-column `COUNT(*)` fast path for `SIMILARITY_FILTER` when no residual
  // filter remains: MVCC existence check only!
  const bool zero_col_count_only =
      (mode_ == TrigramScanMode::SIMILARITY_FILTER) &&
      projected_col_indices_.empty() && !emit_similarity_col_ &&
      filter_exec_ == nullptr;
  if (zero_col_count_only) {
    for (size_t i = 0; i < payloads.size(); ++i) {
      if (!payloads[i].has_value()) {
        ++mvcc_filtered_;
        continue;
      }
      ResultRow row;
      row.logical_pk = batch[i].first;
      accepted->push_back(std::move(row));
    }
    return Status::Ok();
  }

  std::vector<size_t> live_indices;
  std::vector<std::vector<Value>> decoded_rows;
  live_indices.reserve(payloads.size());
  decoded_rows.reserve(payloads.size());

  const std::vector<uint32_t>& decode_cols =
      (filter_exec_ != nullptr) ? all_col_indices_ : projected_col_indices_;

  for (size_t i = 0; i < payloads.size(); ++i) {
    if (!payloads[i].has_value()) {
      ++mvcc_filtered_;
      continue;
    }
    auto row_res =
        DecodeTableRow(*table_, *payloads[i], full_schema_types_, decode_cols);
    if (!row_res.ok()) {
      return row_res.status();
    }
    live_indices.push_back(i);
    decoded_rows.push_back(std::move(row_res).value());
  }

  if (live_indices.empty()) {
    return Status::Ok();
  }

  std::vector<uint8_t> keep_mask(live_indices.size(), 1u);
  if (filter_exec_ != nullptr) {
    DataChunk full_chunk;
    full_chunk.Initialize(full_schema_types_, live_indices.size());
    for (size_t r = 0; r < live_indices.size(); ++r) {
      for (size_t c = 0; c < full_schema_types_.size(); ++c) {
        full_chunk.data(c).SetValue(r, decoded_rows[r][c]);
      }
    }
    full_chunk.SetCardinality(live_indices.size());

    SelectionVector sel;
    sel.indices.resize(live_indices.size());
    auto match_res = filter_exec_->Select(full_chunk, &sel);
    if (!match_res.ok()) {
      return match_res.status();
    }
    const size_t matched = match_res.value();
    filter_rejected_ += static_cast<uint64_t>(live_indices.size() - matched);
    std::fill(keep_mask.begin(), keep_mask.end(), 0u);
    for (size_t m = 0; m < matched; ++m) {
      keep_mask[sel.indices[m]] = 1u;
    }
  }

  for (size_t r = 0; r < live_indices.size(); ++r) {
    if (keep_mask[r] == 0u) {
      continue;
    }
    const size_t batch_idx = live_indices[r];
    ResultRow out_row;
    out_row.similarity = batch[batch_idx].second;
    out_row.sim_is_null = false;
    out_row.logical_pk = batch[batch_idx].first;
    out_row.projected_vals.reserve(projected_col_indices_.size());

    if (filter_exec_ != nullptr) {
      for (uint32_t col_idx : projected_col_indices_) {
        out_row.projected_vals.push_back(decoded_rows[r][col_idx]);
      }
    } else {
      out_row.projected_vals = std::move(decoded_rows[r]);
    }
    accepted->push_back(std::move(out_row));
  }

  return Status::Ok();
}

Status PhysicalTrigramIndexScan::ExecuteExactFallbackPattern() {
  fallback_exact_ = true;
  results_.clear();

  const uint32_t eff_storage_id =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(eff_storage_id);

  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  auto iter = txn_->ScanPrefix(tbl_prefix, kOlapScanReadOptions, activity);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalTrigramIndexScan: null ScanPrefix iterator");
  }

  std::vector<std::vector<Value>> batch_rows;
  std::vector<std::string> batch_pks;
  batch_rows.reserve(kStandardVectorSize);
  batch_pks.reserve(kStandardVectorSize);

  auto flush_batch = [&]() -> Status {
    if (batch_rows.empty()) {
      return Status::Ok();
    }
    std::vector<uint8_t> keep(batch_rows.size(), 1u);
    if (filter_exec_ != nullptr) {
      DataChunk full_chunk;
      full_chunk.Initialize(full_schema_types_, batch_rows.size());
      for (size_t r = 0; r < batch_rows.size(); ++r) {
        for (size_t c = 0; c < full_schema_types_.size(); ++c) {
          full_chunk.data(c).SetValue(r, batch_rows[r][c]);
        }
      }
      full_chunk.SetCardinality(batch_rows.size());

      SelectionVector sel;
      sel.indices.resize(batch_rows.size());
      auto mres = filter_exec_->Select(full_chunk, &sel);
      if (!mres.ok()) {
        return mres.status();
      }
      const size_t matched = mres.value();
      filter_rejected_ += static_cast<uint64_t>(batch_rows.size() - matched);
      std::fill(keep.begin(), keep.end(), 0u);
      for (size_t m = 0; m < matched; ++m) {
        keep[sel.indices[m]] = 1u;
      }
    }

    for (size_t r = 0; r < batch_rows.size(); ++r) {
      if (keep[r] == 0u) {
        continue;
      }
      ResultRow out_row;
      out_row.logical_pk = std::move(batch_pks[r]);
      out_row.projected_vals.reserve(projected_col_indices_.size());
      for (uint32_t col_idx : projected_col_indices_) {
        out_row.projected_vals.push_back(batch_rows[r][col_idx]);
      }
      results_.push_back(std::move(out_row));
    }

    batch_rows.clear();
    batch_pks.clear();
    return Status::Ok();
  };

  uint64_t scanned = 0;
  for (; iter->Valid(); iter->Next()) {
    if ((++scanned & 0xFFu) == 0u && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const std::string_view key = iter->LogicalKey();
    if (!key.starts_with(tbl_prefix)) {
      break;
    }
    auto row_res = DecodeTableRow(*table_, iter->Value(), full_schema_types_,
                                  all_col_indices_);
    if (!row_res.ok()) {
      return row_res.status();
    }
    batch_pks.emplace_back(key.substr(tbl_prefix.size()));
    batch_rows.push_back(std::move(row_res).value());
    if (batch_rows.size() >= kStandardVectorSize) {
      if (Status st = flush_batch(); !st.ok()) {
        return st;
      }
    }
  }
  if (!iter->status().ok()) {
    return iter->status();
  }
  return flush_batch();
}

Status PhysicalTrigramIndexScan::ExecuteExactFallbackSimilarity(
    bool query_is_null, std::string_view query_text,
    std::optional<double> min_threshold, bool threshold_inclusive) {
  fallback_exact_ = true;
  results_.clear();

  const uint32_t eff_storage_id =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(eff_storage_id);

  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  auto iter = txn_->ScanPrefix(tbl_prefix, kOlapScanReadOptions, activity);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalTrigramIndexScan: null ScanPrefix iterator");
  }

  const bool is_topk = (mode_ == TrigramScanMode::SIMILARITY_TOPK);
  std::vector<ResultRow> accepted;

  std::vector<std::vector<Value>> batch_rows;
  std::vector<std::string> batch_pks;
  batch_rows.reserve(kStandardVectorSize);
  batch_pks.reserve(kStandardVectorSize);

  auto flush_batch = [&]() -> Status {
    if (batch_rows.empty()) {
      return Status::Ok();
    }
    std::vector<uint8_t> keep(batch_rows.size(), 1u);
    if (filter_exec_ != nullptr) {
      DataChunk full_chunk;
      full_chunk.Initialize(full_schema_types_, batch_rows.size());
      for (size_t r = 0; r < batch_rows.size(); ++r) {
        for (size_t c = 0; c < full_schema_types_.size(); ++c) {
          full_chunk.data(c).SetValue(r, batch_rows[r][c]);
        }
      }
      full_chunk.SetCardinality(batch_rows.size());

      SelectionVector sel;
      sel.indices.resize(batch_rows.size());
      auto mres = filter_exec_->Select(full_chunk, &sel);
      if (!mres.ok()) {
        return mres.status();
      }
      const size_t matched = mres.value();
      filter_rejected_ += static_cast<uint64_t>(batch_rows.size() - matched);
      std::fill(keep.begin(), keep.end(), 0u);
      for (size_t m = 0; m < matched; ++m) {
        keep[sel.indices[m]] = 1u;
      }
    }

    for (size_t r = 0; r < batch_rows.size(); ++r) {
      if (keep[r] == 0u) {
        continue;
      }
      const Value& col_val = (indexed_col_idx_ < batch_rows[r].size())
                                 ? batch_rows[r][indexed_col_idx_]
                                 : Value::Null();
      const bool row_null = query_is_null || col_val.IsNull() ||
                            col_val.Type().id != TypeId::TEXT;
      double sim = 0.0;
      if (!row_null) {
        sim = trigram_query::ComputeTrigramSimilarity(col_val.GetText(),
                                                      query_text);
      }

      if (min_threshold.has_value()) {
        if (row_null || std::isnan(*min_threshold)) {
          continue;
        }
        const bool ok = threshold_inclusive ? (sim >= *min_threshold)
                                            : (sim > *min_threshold);
        if (!ok) {
          continue;
        }
      }

      ResultRow out_row;
      out_row.sim_is_null = row_null;
      out_row.similarity = sim;
      out_row.logical_pk = std::move(batch_pks[r]);
      out_row.projected_vals.reserve(projected_col_indices_.size());
      for (uint32_t col_idx : projected_col_indices_) {
        out_row.projected_vals.push_back(batch_rows[r][col_idx]);
      }
      accepted.push_back(std::move(out_row));
    }

    batch_rows.clear();
    batch_pks.clear();
    return Status::Ok();
  };

  uint64_t scanned = 0;
  for (; iter->Valid(); iter->Next()) {
    if ((++scanned & 0xFFu) == 0u && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const std::string_view key = iter->LogicalKey();
    if (!key.starts_with(tbl_prefix)) {
      break;
    }
    auto row_res = DecodeTableRow(*table_, iter->Value(), full_schema_types_,
                                  all_col_indices_);
    if (!row_res.ok()) {
      return row_res.status();
    }
    batch_pks.emplace_back(key.substr(tbl_prefix.size()));
    batch_rows.push_back(std::move(row_res).value());
    if (batch_rows.size() >= kStandardVectorSize) {
      if (Status st = flush_batch(); !st.ok()) {
        return st;
      }
    }
  }
  if (!iter->status().ok()) {
    return iter->status();
  }
  if (Status st = flush_batch(); !st.ok()) {
    return st;
  }

  if (is_topk) {
    const uint64_t need = SaturatingAddU64(limit_, offset_);
    if (accepted.size() > need) {
      std::partial_sort(accepted.begin(),
                        accepted.begin() + static_cast<ptrdiff_t>(need),
                        accepted.end(), ResultRowBetter);
      accepted.resize(static_cast<size_t>(need));
    } else {
      std::sort(accepted.begin(), accepted.end(), ResultRowBetter);
    }

    if (offset_ >= accepted.size()) {
      accepted.clear();
    } else if (offset_ > 0) {
      accepted.erase(accepted.begin(),
                     accepted.begin() + static_cast<ptrdiff_t>(offset_));
    }
    if (accepted.size() > limit_) {
      accepted.resize(static_cast<size_t>(limit_));
    }
  }

  results_ = std::move(accepted);
  return Status::Ok();
}

Status PhysicalTrigramIndexScan::ExecutePatternSearch() {
  const TrigramIndexSpec* tri_ptr = index_.SpecAs<TrigramIndexSpec>();
  const TrigramIndexSpec spec =
      (tri_ptr != nullptr) ? *tri_ptr : TrigramIndexSpec{};
  const uint32_t eff_storage_id =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(eff_storage_id);
  const std::string tbl_upper = KeyCodec::PrefixUpperBound(tbl_prefix);

  // Under `SERIALIZABLE`, acquire a prefix SIRead lock so concurrent inserts
  // of matching rows are detected cleanly as SSI conflicts.
  if (txn_->isolation_level() == IsolationLevel::SERIALIZABLE) {
    if (Status ssi_st = txn_->RecordSsiReadRange(tbl_prefix, tbl_upper);
        !ssi_st.ok()) {
      return ssi_st;
    }
  }

  // Evaluate all runtime pattern atoms, pre-checking regex syntax via RE2
  // (falling back cleanly to exact scan on invalid regex so `2201B` preserves
  // 100% empty-table / all-NULL parity) and composing the combined DNF query.
  trigram_query::TrigramDnfQuery combined_dnf;
  combined_dnf.match_all = false;
  bool any_branch_possible = false;

  for (const auto& branch_atoms : pattern_dnf_) {
    trigram_query::TrigramDnfQuery branch_dnf;
    branch_dnf.match_all = true;
    bool branch_unsat = false;

    for (const TrigramPatternAtom& atom : branch_atoms) {
      if (atom.pattern_expr == nullptr) {
        return ExecuteExactFallbackPattern();
      }
      auto val_res = EvalScalarOnce(*atom.pattern_expr, exec_ctx_);
      if (!val_res.ok()) {
        return val_res.status();
      }
      const Value& val = val_res.value();
      if (val.IsNull()) {
        branch_unsat = true;
        continue;
      }
      if (val.Type().id != TypeId::TEXT) {
        return ExecuteExactFallbackPattern();
      }

      const std::string_view pat = val.GetText();
      // Pre-validate POSIX regex via RE2 before trusting a 0-candidate trigram
      // short-circuit: invalid regexes (e.g., backreference `\1`) must fall
      // back to exact scan so `2201B` raises iff a non-NULL row exists.
      if (atom.op == BinaryOp::REGEX_MATCH ||
          atom.op == BinaryOp::REGEX_IMATCH) {
        const bool icase = (atom.op == BinaryOp::REGEX_IMATCH);
        if (!text_utils::CompiledPosixRegex::Compile(pat, icase).ok()) {
          return ExecuteExactFallbackPattern();
        }
      }

      trigram_query::TrigramDnfQuery atom_dnf;
      if (atom.static_dnf.has_value()) {
        atom_dnf = *atom.static_dnf;
      } else if (atom.op == BinaryOp::LIKE || atom.op == BinaryOp::ILIKE) {
        atom_dnf = trigram_query::ExtractTrigramsFromLike(pat, spec.gram_size,
                                                          spec.cjk_bigram);
      } else {
        const bool icase = (atom.op == BinaryOp::REGEX_IMATCH);
        atom_dnf = trigram_query::ExtractTrigramsFromRegex(
            pat, icase, spec.gram_size, spec.cjk_bigram);
      }

      branch_dnf = trigram_query::IntersectTrigramDnf(branch_dnf, atom_dnf);
    }

    if (branch_unsat) {
      continue;
    }
    if (branch_dnf.match_all) {
      return ExecuteExactFallbackPattern();
    }
    if (!any_branch_possible) {
      combined_dnf = std::move(branch_dnf);
      any_branch_possible = true;
    } else {
      combined_dnf = trigram_query::UnionTrigramDnf(combined_dnf, branch_dnf);
      if (combined_dnf.match_all) {
        return ExecuteExactFallbackPattern();
      }
    }
  }

  // Every disjunctive branch evaluated to SQL NULL (`col LIKE NULL`): zero
  // matching rows.
  if (!any_branch_possible || combined_dnf.branches.empty()) {
    return Status::Ok();
  }

  if (eff_storage_id != table_->effective_storage_id()) {
    return ExecuteExactFallbackPattern();
  }

  TextIndexManager* tim =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.text_index_manager : nullptr;
  if (tim == nullptr) {
    return ExecuteExactFallbackPattern();
  }

  const uint64_t expected_artifact_id = index_.sidecar_artifact_id;
  const uint64_t timeout_ms = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.trigram_catchup_timeout_ms
                                  : kDefaultTrigramCatchupTimeoutMs;
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  auto caught_up_res =
      tim->WaitForVisibleTs(index_.index_id, expected_artifact_id,
                            txn_->read_ts(), timeout_ms, activity, nullptr);
  if (!caught_up_res.ok()) {
    return caught_up_res.status();
  }
  if (!caught_up_res.value()) {
    return ExecuteExactFallbackPattern();
  }

  auto tidx = tim->GetIndex(index_.index_id);
  if (tidx == nullptr || !tidx->IsTrigram() ||
      tidx->artifact_id() != expected_artifact_id) {
    return ExecuteExactFallbackPattern();
  }

  // Build O(W) Read-Your-Own-Writes overlay only when this transaction wrote
  // to the table.
  TextDeltaPkSet ryow_superseded_pks;
  std::vector<std::string> ryow_matched_pks;

  auto has_writes_res = txn_->HasWritesInPrefix(tbl_prefix);
  if (!has_writes_res.ok()) {
    return has_writes_res.status();
  }
  if (has_writes_res.value()) {
    auto wb_iter = txn_->NewCommittedDataIterator(tbl_prefix, tbl_upper);
    for (; wb_iter->Valid(); wb_iter->Next()) {
      const std::string_view key = wb_iter->Key();
      if (!key.starts_with(tbl_prefix)) {
        break;
      }
      std::string pk(key.substr(tbl_prefix.size()));
      ryow_superseded_pks.insert(pk);

      const WriteEntry& entry = wb_iter->Entry();
      if (entry.is_delete) {
        continue;
      }
      auto row_res =
          DecodeTableRow(*table_, entry.value, full_schema_types_,
                         std::span<const uint32_t>(&indexed_col_idx_, 1u));
      if (!row_res.ok()) {
        return row_res.status();
      }
      const Value& cell = row_res.value()[0];
      if (cell.IsNull() || cell.Type().id != TypeId::TEXT) {
        continue;
      }
      const auto tok_doc = trigram_query::ExtractTrigramDocument(
          cell.GetText(), spec.gram_size, spec.cjk_bigram);
      if (trigram_query::MatchesTrigramDnf(tok_doc, combined_dnf)) {
        ryow_matched_pks.push_back(std::move(pk));
      }
    }
    if (!wb_iter->status().ok()) {
      return wb_iter->status();
    }
  }

  TrigramIndexSearchSnapshot snap;
  if (!tidx->SnapshotForTrigramDnf(
          txn_->read_ts(), combined_dnf,
          ryow_superseded_pks.empty() ? nullptr : &ryow_superseded_pks,
          &snap) ||
      snap.segment == nullptr) {
    return ExecuteExactFallbackPattern();
  }

  std::vector<ResultRow> accepted;
  std::vector<std::pair<std::string, double>> verify_batch;
  verify_batch.reserve(ryow_matched_pks.size() + snap.delta_matches.size());
  for (std::string& pk : ryow_matched_pks) {
    verify_batch.emplace_back(std::move(pk), 0.0);
    ++delta_scanned_;
  }
  for (const TextDeltaCandidate& dc : snap.delta_matches) {
    verify_batch.emplace_back(dc.logical_pk, 0.0);
    ++delta_scanned_;
  }
  if (!verify_batch.empty()) {
    if (Status st = VerifyCandidateBatch(tbl_prefix, verify_batch, &accepted);
        !st.ok()) {
      return st;
    }
  }

  TrigramDnfCursor cursor;
  if (Status st =
          cursor.Init(snap.segment.get(), &combined_dnf, txn_->read_ts());
      !st.ok()) {
    return st;
  }

  std::vector<Bm25Candidate> seg_batch;
  while (cursor.NextBatch(kTrigramCandidateBatchSize, &seg_batch)) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    verify_batch.clear();
    verify_batch.reserve(seg_batch.size());
    for (const Bm25Candidate& c : seg_batch) {
      ++docs_scored_;
      if (!snap.superseded_pks.empty() &&
          snap.superseded_pks.contains(c.logical_pk)) {
        continue;
      }
      verify_batch.emplace_back(std::string(c.logical_pk), 0.0);
    }
    if (!verify_batch.empty()) {
      if (Status st = VerifyCandidateBatch(tbl_prefix, verify_batch, &accepted);
          !st.ok()) {
        return st;
      }
    }
  }

  blocks_visited_ = cursor.blocks_visited();
  blocks_skipped_ = cursor.blocks_skipped();
  results_ = std::move(accepted);
  return Status::Ok();
}

Status PhysicalTrigramIndexScan::ExecuteSimilaritySearch() {
  const TrigramIndexSpec* tri_ptr = index_.SpecAs<TrigramIndexSpec>();
  const TrigramIndexSpec spec =
      (tri_ptr != nullptr) ? *tri_ptr : TrigramIndexSpec{};
  const bool is_topk = (mode_ == TrigramScanMode::SIMILARITY_TOPK);

  if (query_expr_ == nullptr) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/true, "",
                                          std::nullopt, true);
  }

  auto q_res = EvalScalarOnce(*query_expr_, exec_ctx_);
  if (!q_res.ok()) {
    return q_res.status();
  }
  const Value& qval = q_res.value();

  std::optional<double> min_threshold;
  if (threshold_expr_ != nullptr) {
    auto t_res = EvalScalarOnce(*threshold_expr_, exec_ctx_);
    if (!t_res.ok()) {
      return t_res.status();
    }
    auto d_res = ValueToThresholdDouble(t_res.value());
    if (!d_res.ok()) {
      return d_res.status();
    }
    if (!d_res.value().has_value() || std::isnan(*d_res.value())) {
      // `similarity(col, q) >= NULL` or `NaN` evaluates to NULL/false -> 0
      // rows.
      return Status::Ok();
    }
    min_threshold = d_res.value();
  }

  if (is_topk && limit_ == 0u) {
    return Status::Ok();
  }

  if (qval.IsNull()) {
    if (require_match_ || min_threshold.has_value()) {
      return Status::Ok();
    }
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/true, "",
                                          min_threshold, threshold_inclusive_);
  }
  if (qval.Type().id != TypeId::TEXT) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "similarity query must be TEXT, got {}",
                          qval.Type().Name());
  }

  const std::string_view qtext = qval.GetText();
  if (min_threshold.has_value()) {
    if (*min_threshold > 1.0 ||
        (*min_threshold == 1.0 && !threshold_inclusive_)) {
      return Status::Ok();
    }
    if (*min_threshold < 0.0 ||
        (*min_threshold == 0.0 && threshold_inclusive_)) {
      return ExecuteExactFallbackSimilarity(
          /*query_is_null=*/false, qtext, min_threshold, threshold_inclusive_);
    }
  }

  const std::vector<std::string> q_grams =
      trigram_query::ExtractCanonicalTrigrams(qtext);
  if (q_grams.empty()) {
    if (require_match_ || min_threshold.has_value()) {
      return Status::Ok();
    }
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  const uint32_t eff_storage_id =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(eff_storage_id);
  const std::string tbl_upper = KeyCodec::PrefixUpperBound(tbl_prefix);

  if (txn_->isolation_level() == IsolationLevel::SERIALIZABLE) {
    if (Status ssi_st = txn_->RecordSsiReadRange(tbl_prefix, tbl_upper);
        !ssi_st.ok()) {
      return ssi_st;
    }
  }

  if (eff_storage_id != table_->effective_storage_id() ||
      spec.gram_size != 3u) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  TextIndexManager* tim =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.text_index_manager : nullptr;
  if (tim == nullptr) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  const uint64_t expected_artifact_id = index_.sidecar_artifact_id;
  const uint64_t timeout_ms = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.trigram_catchup_timeout_ms
                                  : kDefaultTrigramCatchupTimeoutMs;
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  auto caught_up_res =
      tim->WaitForVisibleTs(index_.index_id, expected_artifact_id,
                            txn_->read_ts(), timeout_ms, activity, nullptr);
  if (!caught_up_res.ok()) {
    return caught_up_res.status();
  }
  if (!caught_up_res.value()) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  auto tidx = tim->GetIndex(index_.index_id);
  if (tidx == nullptr || !tidx->IsTrigram() ||
      tidx->artifact_id() != expected_artifact_id) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  const double eff_min_sim = min_threshold.value_or(0.0);
  const bool eff_inclusive =
      min_threshold.has_value() ? threshold_inclusive_ : false;

  TextDeltaPkSet ryow_superseded_pks;
  std::vector<std::pair<std::string, double>> ryow_matches;

  auto has_writes_res = txn_->HasWritesInPrefix(tbl_prefix);
  if (!has_writes_res.ok()) {
    return has_writes_res.status();
  }
  if (has_writes_res.value()) {
    auto wb_iter = txn_->NewCommittedDataIterator(tbl_prefix, tbl_upper);
    for (; wb_iter->Valid(); wb_iter->Next()) {
      const std::string_view key = wb_iter->Key();
      if (!key.starts_with(tbl_prefix)) {
        break;
      }
      std::string pk(key.substr(tbl_prefix.size()));
      ryow_superseded_pks.insert(pk);

      const WriteEntry& entry = wb_iter->Entry();
      if (entry.is_delete) {
        continue;
      }
      auto row_res =
          DecodeTableRow(*table_, entry.value, full_schema_types_,
                         std::span<const uint32_t>(&indexed_col_idx_, 1u));
      if (!row_res.ok()) {
        return row_res.status();
      }
      const Value& cell = row_res.value()[0];
      if (cell.IsNull() || cell.Type().id != TypeId::TEXT) {
        continue;
      }
      const double sim =
          trigram_query::ComputeTrigramSimilarity(cell.GetText(), qtext);
      const bool ok =
          eff_inclusive ? (sim >= eff_min_sim) : (sim > eff_min_sim);
      if (ok) {
        ryow_matches.emplace_back(std::move(pk), sim);
      }
    }
    if (!wb_iter->status().ok()) {
      return wb_iter->status();
    }
  }

  TrigramIndexSearchSnapshot snap;
  if (!tidx->SnapshotForTrigramSimilarity(
          txn_->read_ts(), q_grams, eff_min_sim, eff_inclusive, is_topk,
          ryow_superseded_pks.empty() ? nullptr : &ryow_superseded_pks,
          &snap) ||
      snap.segment == nullptr) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  const uint64_t need = is_topk ? SaturatingAddU64(limit_, offset_)
                                : std::numeric_limits<uint64_t>::max();
  std::vector<ResultRow> accepted;
  if (is_topk) {
    accepted.reserve(static_cast<size_t>(std::min<uint64_t>(need, 4096u)));
  }

  std::vector<std::pair<std::string, double>> verify_batch;
  verify_batch.reserve(ryow_matches.size() + snap.delta_matches.size());
  for (auto& [pk, sim] : ryow_matches) {
    verify_batch.emplace_back(std::move(pk), sim);
    ++delta_scanned_;
  }
  for (const TextDeltaCandidate& dc : snap.delta_matches) {
    verify_batch.emplace_back(dc.logical_pk, dc.score);
    ++delta_scanned_;
  }
  if (!verify_batch.empty()) {
    if (Status st = VerifyCandidateBatch(tbl_prefix, verify_batch, &accepted);
        !st.ok()) {
      return st;
    }
  }

  TrigramSimilarityCursor cursor;
  if (Status st = cursor.Init(snap.segment.get(), q_grams, eff_min_sim,
                              eff_inclusive, txn_->read_ts());
      !st.ok()) {
    return st;
  }

  auto update_wand_threshold = [&]() {
    if (!is_topk || accepted.size() < need) {
      return;
    }
    std::nth_element(accepted.begin(),
                     accepted.begin() + static_cast<ptrdiff_t>(need - 1u),
                     accepted.end(), ResultRowBetter);
    accepted.resize(static_cast<size_t>(need));
    cursor.UpdateMinSimilarityThreshold(
        accepted[static_cast<size_t>(need - 1u)].similarity);
  };
  update_wand_threshold();

  std::vector<Bm25Candidate> seg_batch;
  while (cursor.NextBatch(kTrigramCandidateBatchSize, &seg_batch)) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    verify_batch.clear();
    verify_batch.reserve(seg_batch.size());
    for (const Bm25Candidate& c : seg_batch) {
      ++docs_scored_;
      if (!snap.superseded_pks.empty() &&
          snap.superseded_pks.contains(c.logical_pk)) {
        continue;
      }
      verify_batch.emplace_back(std::string(c.logical_pk), c.score);
    }
    if (!verify_batch.empty()) {
      if (Status st = VerifyCandidateBatch(tbl_prefix, verify_batch, &accepted);
          !st.ok()) {
        return st;
      }
      update_wand_threshold();
    }
  }

  blocks_visited_ = cursor.blocks_visited();
  blocks_skipped_ = cursor.blocks_skipped();

  // Plan invariance for bare `ORDER BY similarity(col, q) DESC NULLS LAST
  // LIMIT K` (`!require_match_`): if fewer than `limit + offset` positive-
  // similarity rows exist, fall back to exact scan so zero-similarity and NULL
  // rows pad the remaining slots identically to `SeqScan + TopN`.
  if (is_topk && !require_match_ && accepted.size() < need) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  if (is_topk) {
    if (accepted.size() > need) {
      std::partial_sort(accepted.begin(),
                        accepted.begin() + static_cast<ptrdiff_t>(need),
                        accepted.end(), ResultRowBetter);
      accepted.resize(static_cast<size_t>(need));
    } else {
      std::sort(accepted.begin(), accepted.end(), ResultRowBetter);
    }

    if (offset_ >= accepted.size()) {
      accepted.clear();
    } else if (offset_ > 0) {
      accepted.erase(accepted.begin(),
                     accepted.begin() + static_cast<ptrdiff_t>(offset_));
    }
    if (accepted.size() > limit_) {
      accepted.resize(static_cast<size_t>(limit_));
    }
  }

  results_ = std::move(accepted);
  return Status::Ok();
}

Status PhysicalTrigramIndexScan::ExecuteSearch() {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalTrigramIndexScan missing table or txn");
  }
  if (mode_ == TrigramScanMode::PATTERN_FILTER) {
    return ExecutePatternSearch();
  }
  return ExecuteSimilaritySearch();
}

Result<SourceResult> PhysicalTrigramIndexScan::GetData(DataChunk* chunk) {
  if (!executed_) {
    executed_ = true;
    Status st = ExecuteSearch();
    if (!st.ok()) {
      FlushTelemetry();
      return st;
    }
  }

  if (emit_pos_ >= results_.size()) {
    FlushTelemetry();
    chunk->Reset();
    return SourceResult::FINISHED;
  }

  const size_t remaining = results_.size() - emit_pos_;
  const size_t n = std::min(remaining, kStandardVectorSize);

  chunk->Reset();
  if (!output_types_.empty()) {
    chunk->Initialize(output_types_, n);
    for (size_t i = 0; i < n; ++i) {
      const ResultRow& r = results_[emit_pos_ + i];
      for (size_t c = 0; c < projected_col_indices_.size(); ++c) {
        chunk->data(c).SetValue(i, r.projected_vals[c]);
      }
      if (emit_similarity_col_) {
        const size_t sim_col = projected_col_indices_.size();
        if (r.sim_is_null) {
          chunk->data(sim_col).SetValue(i, Value::Null());
        } else {
          chunk->data(sim_col).SetValue(i, Value::MakeFloat8(r.similarity));
        }
      }
    }
  }
  chunk->SetCardinality(n);
  emit_pos_ += n;
  return SourceResult::HAVE_MORE_OUTPUT;
}

void PhysicalTrigramIndexScan::FlushTelemetry() noexcept {
  if (telemetry_flushed_ || telemetry_ == nullptr || plan_node_ == nullptr) {
    return;
  }
  telemetry_flushed_ = true;
  telemetry_->AddBm25IndexStats(plan_node_, blocks_visited_, blocks_skipped_,
                                docs_scored_, delta_scanned_, mvcc_filtered_,
                                filter_rejected_, fallback_exact_);
}

void PhysicalTrigramIndexScan::Close() noexcept {
  FlushTelemetry();
  results_.clear();
  results_.shrink_to_fit();
}

}  // namespace rocksql
