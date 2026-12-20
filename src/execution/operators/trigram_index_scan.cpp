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

#include "common/base/config.hpp"
#include "common/base/text_utils.hpp"
#include "execution/operators/sidecar_scan_helper.hpp"
#include "execution/pipeline.hpp"
#include "text_index/bm25_segment.hpp"
#include "text_index/text_delta_store.hpp"
#include "text_index/text_index.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

constexpr size_t kTrigramCandidateBatchSize = 256;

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
  auto schema = sidecar_scan::BuildSidecarScanSchema(
      table_.get(), projected_col_indices_, emit_similarity_col_);
  full_schema_types_ = std::move(schema.full_schema_types);
  all_col_indices_ = std::move(schema.all_col_indices);
  output_types_ = std::move(schema.output_types);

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
  if (a.metric_is_null != b.metric_is_null) {
    return !a.metric_is_null;
  }
  if (!a.metric_is_null) {
    if (a.metric != b.metric) {
      return a.metric > b.metric;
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

  std::vector<std::string_view> pk_views;
  pk_views.reserve(batch.size());
  for (const auto& [pk, sim] : batch) {
    (void)sim;
    pk_views.emplace_back(pk);
  }

  // Zero-column `COUNT(*)` fast path for `SIMILARITY_FILTER` when neither
  // projected columns nor `similarity` output remain.
  const bool allow_zero_col =
      (mode_ == TrigramScanMode::SIMILARITY_FILTER) && !emit_similarity_col_;
  sidecar_scan::VerifiedBaseRowBatch verified;
  if (Status st = sidecar_scan::VerifyAndFetchBaseRows(
          *txn_, *table_, tbl_prefix, pk_views, full_schema_types_,
          all_col_indices_, projected_col_indices_, filter_exec_.get(),
          /*require_full_row=*/false, allow_zero_col, &mvcc_filtered_,
          &filter_rejected_, &verified);
      !st.ok()) {
    return st;
  }

  if (verified.zero_col_only) {
    for (size_t batch_idx : verified.candidate_indices) {
      ResultRow row;
      row.logical_pk = batch[batch_idx].first;
      accepted->push_back(std::move(row));
    }
    return Status::Ok();
  }

  for (size_t r = 0; r < verified.candidate_indices.size(); ++r) {
    const size_t batch_idx = verified.candidate_indices[r];
    ResultRow out_row;
    out_row.metric = batch[batch_idx].second;
    out_row.metric_is_null = false;
    out_row.logical_pk = batch[batch_idx].first;
    out_row.projected_vals = sidecar_scan::ExtractProjectedValues(
        std::move(verified.rows[r]), verified.rows_are_full_schema,
        projected_col_indices_, table_->table_id);
    accepted->push_back(std::move(out_row));
  }

  return Status::Ok();
}

Status PhysicalTrigramIndexScan::ExecuteExactFallbackPattern() {
  fallback_exact_ = true;
  results_.clear();

  return sidecar_scan::RunFullTableFallbackScan(
      *txn_, *table_, exec_ctx_, full_schema_types_, all_col_indices_,
      filter_exec_.get(), /*filter_inside_helper=*/true, &filter_rejected_,
      [&](const std::vector<std::string>& batch_pks,
          const std::vector<std::vector<Value>>& batch_rows,
          const std::vector<uint32_t>& passing_pos) -> Status {
        for (uint32_t pos : passing_pos) {
          ResultRow out_row;
          out_row.logical_pk = batch_pks[pos];
          out_row.projected_vals.reserve(projected_col_indices_.size());
          for (uint32_t col_idx : projected_col_indices_) {
            out_row.projected_vals.push_back(batch_rows[pos][col_idx]);
          }
          results_.push_back(std::move(out_row));
        }
        return Status::Ok();
      });
}

Status PhysicalTrigramIndexScan::ExecuteExactFallbackSimilarity(
    bool query_is_null, std::string_view query_text,
    std::optional<double> min_threshold, bool threshold_inclusive) {
  fallback_exact_ = true;
  results_.clear();

  const bool is_topk = (mode_ == TrigramScanMode::SIMILARITY_TOPK);
  std::vector<ResultRow> accepted;

  Status scan_st = sidecar_scan::RunFullTableFallbackScan(
      *txn_, *table_, exec_ctx_, full_schema_types_, all_col_indices_,
      filter_exec_.get(), /*filter_inside_helper=*/true, &filter_rejected_,
      [&](const std::vector<std::string>& batch_pks,
          const std::vector<std::vector<Value>>& batch_rows,
          const std::vector<uint32_t>& passing_pos) -> Status {
        for (uint32_t pos : passing_pos) {
          const Value* col_val = (indexed_col_idx_ < batch_rows[pos].size())
                                     ? &batch_rows[pos][indexed_col_idx_]
                                     : nullptr;
          const bool row_null = query_is_null || col_val == nullptr ||
                                col_val->IsNull() ||
                                col_val->Type().id != TypeId::TEXT;
          double sim = 0.0;
          if (!row_null) {
            sim = trigram_query::ComputeTrigramSimilarity(col_val->GetText(),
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
          out_row.metric_is_null = row_null;
          out_row.metric = sim;
          out_row.logical_pk = batch_pks[pos];
          out_row.projected_vals.reserve(projected_col_indices_.size());
          for (uint32_t col_idx : projected_col_indices_) {
            out_row.projected_vals.push_back(batch_rows[pos][col_idx]);
          }
          accepted.push_back(std::move(out_row));
        }
        return Status::Ok();
      });
  if (!scan_st.ok()) {
    return scan_st;
  }

  if (is_topk) {
    sidecar_scan::FinalizeTopKResults(&accepted, limit_, offset_,
                                      ResultRowBetter);
  }

  results_ = std::move(accepted);
  return Status::Ok();
}

Status PhysicalTrigramIndexScan::ExecutePatternSearch() {
  const TrigramIndexSpec* tri_ptr = index_.SpecAs<TrigramIndexSpec>();
  const TrigramIndexSpec spec =
      (tri_ptr != nullptr) ? *tri_ptr : TrigramIndexSpec{};

  auto prefix_res = sidecar_scan::PrepareSidecarScanPrefix(
      *txn_, *table_, /*record_ssi_if_serializable=*/true);
  if (!prefix_res.ok()) {
    return prefix_res.status();
  }
  const auto& prefix = prefix_res.value();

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
      auto val_res =
          sidecar_scan::EvalScalarOnce(*atom.pattern_expr, exec_ctx_);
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

  if (prefix.is_historical_generation) {
    return ExecuteExactFallbackPattern();
  }

  TextIndexManager* tim =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.text_index_manager : nullptr;
  const uint64_t timeout_ms = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.trigram_catchup_timeout_ms
                                  : kDefaultTrigramCatchupTimeoutMs;
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  auto tidx_res = sidecar_scan::TryCatchUpSidecar<TextIndexManager, TextIndex>(
      tim, index_.index_id, index_.sidecar_artifact_id, txn_->read_ts(),
      timeout_ms, activity);
  if (!tidx_res.ok()) {
    return tidx_res.status();
  }
  auto tidx = std::move(tidx_res).value();
  if (tidx == nullptr || !tidx->IsTrigram()) {
    return ExecuteExactFallbackPattern();
  }

  // Build O(W) Read-Your-Own-Writes overlay only when this transaction wrote
  // to the table, decoding strictly `indexed_col_idx_`.
  TextDeltaPkSet ryow_superseded_pks;
  std::vector<std::string> ryow_matched_pks;
  const uint32_t ryow_decode_cols[1] = {indexed_col_idx_};

  if (Status ryow_st = sidecar_scan::ScanUncommittedTableRows(
          *txn_, *table_, prefix.tbl_prefix, prefix.tbl_upper,
          full_schema_types_, ryow_decode_cols, &ryow_superseded_pks,
          [&](std::string&& pk, std::vector<Value>&& row_vals) -> Status {
            const Value& cell = row_vals[0];
            if (cell.IsNull() || cell.Type().id != TypeId::TEXT) {
              return Status::Ok();
            }
            const auto tok_doc = trigram_query::ExtractTrigramDocument(
                cell.GetText(), spec.gram_size, spec.cjk_bigram);
            if (trigram_query::MatchesTrigramDnf(tok_doc, combined_dnf)) {
              ryow_matched_pks.push_back(std::move(pk));
            }
            return Status::Ok();
          });
      !ryow_st.ok()) {
    return ryow_st;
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
    if (Status st =
            VerifyCandidateBatch(prefix.tbl_prefix, verify_batch, &accepted);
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
      if (Status st =
              VerifyCandidateBatch(prefix.tbl_prefix, verify_batch, &accepted);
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

  auto q_res = sidecar_scan::EvalScalarOnce(*query_expr_, exec_ctx_);
  if (!q_res.ok()) {
    return q_res.status();
  }
  const Value& qval = q_res.value();

  std::optional<double> min_threshold;
  if (threshold_expr_ != nullptr) {
    auto t_res = sidecar_scan::EvalScalarOnce(*threshold_expr_, exec_ctx_);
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

  auto prefix_res = sidecar_scan::PrepareSidecarScanPrefix(
      *txn_, *table_, /*record_ssi_if_serializable=*/true);
  if (!prefix_res.ok()) {
    return prefix_res.status();
  }
  const auto& prefix = prefix_res.value();

  if (prefix.is_historical_generation || spec.gram_size != 3u) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  TextIndexManager* tim =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.text_index_manager : nullptr;
  const uint64_t timeout_ms = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.trigram_catchup_timeout_ms
                                  : kDefaultTrigramCatchupTimeoutMs;
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  auto tidx_res = sidecar_scan::TryCatchUpSidecar<TextIndexManager, TextIndex>(
      tim, index_.index_id, index_.sidecar_artifact_id, txn_->read_ts(),
      timeout_ms, activity);
  if (!tidx_res.ok()) {
    return tidx_res.status();
  }
  auto tidx = std::move(tidx_res).value();
  if (tidx == nullptr || !tidx->IsTrigram()) {
    return ExecuteExactFallbackSimilarity(/*query_is_null=*/false, qtext,
                                          min_threshold, threshold_inclusive_);
  }

  const double eff_min_sim = min_threshold.value_or(0.0);
  const bool eff_inclusive =
      min_threshold.has_value() ? threshold_inclusive_ : false;

  TextDeltaPkSet ryow_superseded_pks;
  std::vector<std::pair<std::string, double>> ryow_matches;
  const uint32_t ryow_decode_cols[1] = {indexed_col_idx_};

  if (Status ryow_st = sidecar_scan::ScanUncommittedTableRows(
          *txn_, *table_, prefix.tbl_prefix, prefix.tbl_upper,
          full_schema_types_, ryow_decode_cols, &ryow_superseded_pks,
          [&](std::string&& pk, std::vector<Value>&& row_vals) -> Status {
            const Value& cell = row_vals[0];
            if (cell.IsNull() || cell.Type().id != TypeId::TEXT) {
              return Status::Ok();
            }
            const double sim =
                trigram_query::ComputeTrigramSimilarity(cell.GetText(), qtext);
            const bool ok =
                eff_inclusive ? (sim >= eff_min_sim) : (sim > eff_min_sim);
            if (ok) {
              ryow_matches.emplace_back(std::move(pk), sim);
            }
            return Status::Ok();
          });
      !ryow_st.ok()) {
    return ryow_st;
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

  const uint64_t need = is_topk
                            ? sidecar_scan::SaturatingAddU64(limit_, offset_)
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
    if (Status st =
            VerifyCandidateBatch(prefix.tbl_prefix, verify_batch, &accepted);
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
        accepted[static_cast<size_t>(need - 1u)].metric);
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
      if (Status st =
              VerifyCandidateBatch(prefix.tbl_prefix, verify_batch, &accepted);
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
    sidecar_scan::FinalizeTopKResults(&accepted, limit_, offset_,
                                      ResultRowBetter);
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
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalTrigramIndexScan::GetData null chunk");
  }

  if (!executed_) {
    executed_ = true;
    Status st = ExecuteSearch();
    if (!st.ok()) {
      FlushTelemetry();
      return st;
    }
  }

  const SourceResult res = sidecar_scan::EmitSidecarResultBatch<ResultRow>(
      results_, output_types_, projected_col_indices_, emit_similarity_col_,
      &emit_pos_, chunk);
  if (res == SourceResult::FINISHED) {
    FlushTelemetry();
  }
  return res;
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
  emit_pos_ = 0;
}

}  // namespace rocksql
