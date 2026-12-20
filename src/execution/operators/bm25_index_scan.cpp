// =============================================================================
// execution/operators/bm25_index_scan.cpp — Multi-Version BM25F WAND/Filter Scan
// =============================================================================

#include "execution/operators/bm25_index_scan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#include "common/base/config.hpp"
#include "execution/operators/sidecar_scan_helper.hpp"
#include "execution/pipeline.hpp"
#include "text_index/bm25_segment.hpp"
#include "text_index/text_delta_store.hpp"
#include "text_index/text_index.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

[[nodiscard]] text_query::TokenizedDocument TokenizeRowValues(
    const std::vector<Value>& row_vals,
    const std::vector<uint32_t>& indexed_col_indices,
    const Bm25IndexSpec& spec) {
  std::vector<std::optional<std::string_view>> fields;
  fields.reserve(indexed_col_indices.size());
  for (uint32_t col_idx : indexed_col_indices) {
    if (col_idx >= row_vals.size() || row_vals[col_idx].IsNull() ||
        row_vals[col_idx].Type().id != TypeId::TEXT) {
      fields.emplace_back(std::nullopt);
    } else {
      fields.emplace_back(row_vals[col_idx].GetText());
    }
  }
  return text_query::TokenizeDocumentFields(fields, spec.field_weights,
                                            spec.tokenizer);
}

[[nodiscard]] double ScoreTokenizedDoc(const text_query::TokenizedDocument& doc,
                                       const text_query::ParsedBm25Query& query,
                                       const EffectiveBm25Stats& stats,
                                       float k1, float b) noexcept {
  double score = 0.0;
  const double dl = static_cast<double>(doc.weighted_doc_len);
  for (size_t i = 0; i < query.unique_positive_terms.size(); ++i) {
    const auto it = doc.postings.find(query.unique_positive_terms[i]);
    if (it != doc.postings.end()) {
      score += text_query::ComputeOkapiTermScore(
          static_cast<double>(it->second.weighted_tf), dl, stats.avgdl,
          stats.term_idfs[i], k1, b);
    }
  }
  return score;
}

}  // namespace

PhysicalBm25IndexScan::PhysicalBm25IndexScan(
    std::shared_ptr<const TableCatalogEntry> table, IndexCatalogEntry index,
    std::vector<uint32_t> indexed_col_indices,
    std::unique_ptr<PhysicalExpr> query_expr, bool ordered_by_score,
    bool require_match, uint64_t limit, uint64_t offset,
    std::vector<uint32_t> projected_col_indices, bool emit_score_col,
    std::unique_ptr<PhysicalExpr> residual_filter, const Transaction* txn,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : table_(std::move(table)),
      index_(std::move(index)),
      indexed_col_indices_(std::move(indexed_col_indices)),
      query_expr_(std::move(query_expr)),
      ordered_by_score_(ordered_by_score),
      require_match_(require_match),
      limit_(limit),
      offset_(offset),
      projected_col_indices_(std::move(projected_col_indices)),
      emit_score_col_(emit_score_col),
      residual_filter_(std::move(residual_filter)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node) {
  auto schema = sidecar_scan::BuildSidecarScanSchema(
      table_.get(), projected_col_indices_, emit_score_col_);
  full_schema_types_ = std::move(schema.full_schema_types);
  all_col_indices_ = std::move(schema.all_col_indices);
  output_types_ = std::move(schema.output_types);

  if (residual_filter_ != nullptr) {
    filter_exec_ =
        std::make_unique<ExpressionExecutor>(*residual_filter_, exec_ctx_);
  }
}

size_t PhysicalBm25IndexScan::PreferredBatchCapacity() const noexcept {
  if (ordered_by_score_ && limit_ > 0 && limit_ <= kStandardVectorSize) {
    return static_cast<size_t>(limit_);
  }
  return kStandardVectorSize;
}

bool PhysicalBm25IndexScan::ResultRowBetter(const ResultRow& a,
                                            const ResultRow& b) noexcept {
  // DESC NULLS LAST: non-NULL beats NULL; higher finite score first;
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

Status PhysicalBm25IndexScan::VerifyCandidateBatch(
    std::string_view tbl_prefix,
    const std::vector<std::pair<std::string, double>>& batch,
    std::vector<ResultRow>* accepted) {
  if (batch.empty()) {
    return Status::Ok();
  }

  std::vector<std::string_view> pk_views;
  pk_views.reserve(batch.size());
  for (const auto& [pk, score] : batch) {
    (void)score;
    pk_views.emplace_back(pk);
  }

  // Enable the zero-column `COUNT(*)` existence-only fast path for unordered
  // filter scans that neither project columns nor emit `bm25_score`.
  const bool allow_zero_col = !ordered_by_score_ && !emit_score_col_;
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

Status PhysicalBm25IndexScan::ExecuteExactFallback(
    bool query_is_null, const text_query::ParsedBm25Query& parsed_query) {
  fallback_exact_ = true;
  results_.clear();

  if (ordered_by_score_ && limit_ == 0u) {
    return Status::Ok();
  }

  const Bm25IndexSpec* bm25_ptr = index_.SpecAs<Bm25IndexSpec>();
  const Bm25IndexSpec spec =
      (bm25_ptr != nullptr) ? *bm25_ptr : Bm25IndexSpec{};

  // Pass 1: Scan all MVCC-visible rows in `kStandardVectorSize` batches,
  // accumulate table-wide corpus stats `(live_docs, total_weighted_len,
  // term_dfs)` from ALL live non-all-NULL rows BEFORE vectorized residual
  // filtering (`filter_inside_helper = false`), and collect matching rows
  // (plus zero-score / NULL rows when `!require_match_` so Top-K padding
  // matches `SeqScan + TopN`).
  uint64_t live_docs = 0;
  double total_weighted_len = 0.0;
  std::vector<uint64_t> term_dfs(parsed_query.unique_positive_terms.size(), 0u);

  struct PendingFallbackDoc {
    ResultRow row;
    text_query::TokenizedDocument tok_doc;
    bool matched = false;
  };
  std::vector<PendingFallbackDoc> pending;
  std::vector<text_query::TokenizedDocument> batch_docs;
  std::vector<uint32_t> passing_pos;

  Status scan_st = sidecar_scan::RunFullTableFallbackScan(
      *txn_, *table_, exec_ctx_, full_schema_types_, all_col_indices_,
      filter_exec_.get(), /*filter_inside_helper=*/false, &filter_rejected_,
      [&](const std::vector<std::string>& batch_pks,
          const std::vector<std::vector<Value>>& batch_rows,
          const std::vector<uint32_t>&) -> Status {
        batch_docs.clear();
        batch_docs.reserve(batch_rows.size());

        // Step 1a: Update table-wide corpus statistics from EVERY live
        // non-all-NULL row BEFORE residual filtering (matching BM25 index
        // corpus stats).
        for (const auto& row_vals : batch_rows) {
          text_query::TokenizedDocument tok_doc =
              TokenizeRowValues(row_vals, indexed_col_indices_, spec);
          if (!tok_doc.is_all_null) {
            ++live_docs;
            total_weighted_len += static_cast<double>(tok_doc.weighted_doc_len);
            for (size_t i = 0; i < parsed_query.unique_positive_terms.size();
                 ++i) {
              if (tok_doc.postings.contains(
                      parsed_query.unique_positive_terms[i])) {
                ++term_dfs[i];
              }
            }
          }
          batch_docs.push_back(std::move(tok_doc));
        }

        // Step 1b: Apply optional `residual_filter_` vectorized across the
        // entire batch.
        if (Status st = sidecar_scan::EvaluateResidualFilterBatch(
                filter_exec_.get(), full_schema_types_, batch_rows,
                &passing_pos, &filter_rejected_);
            !st.ok()) {
          return st;
        }

        // Step 1c: Keep matching (or `!require_match_` padding) rows.
        for (uint32_t pos : passing_pos) {
          const auto& row_vals = batch_rows[pos];
          auto& tok_doc = batch_docs[pos];
          const bool matched =
              !query_is_null && !tok_doc.is_all_null &&
              text_query::MatchesBm25Query(tok_doc, parsed_query);
          if (require_match_ && !matched) {
            continue;
          }

          ResultRow r;
          r.logical_pk = batch_pks[pos];
          // `bm25_score` is NULL strictly when the query itself is NULL; rows
          // with all-NULL text columns score `0.0` matching `EvalBm25Score`.
          r.metric_is_null = query_is_null;
          r.metric = 0.0;
          r.projected_vals.reserve(projected_col_indices_.size());
          for (uint32_t col_idx : projected_col_indices_) {
            r.projected_vals.push_back(row_vals[col_idx]);
          }

          PendingFallbackDoc pdoc;
          pdoc.row = std::move(r);
          if (ordered_by_score_ && matched) {
            pdoc.tok_doc = std::move(tok_doc);
            pdoc.matched = true;
          }
          pending.push_back(std::move(pdoc));
        }
        return Status::Ok();
      });
  if (!scan_st.ok()) {
    return scan_st;
  }

  // Pass 2: Score matched rows using exact corpus-IDF `EffectiveBm25Stats`.
  if (ordered_by_score_ && !query_is_null &&
      !parsed_query.unique_positive_terms.empty()) {
    EffectiveBm25Stats stats;
    stats.live_docs = std::max<uint64_t>(1u, live_docs);
    stats.avgdl = (live_docs > 0u && total_weighted_len > 0.0)
                      ? (total_weighted_len / static_cast<double>(live_docs))
                      : 1.0;
    stats.term_idfs.reserve(term_dfs.size());
    for (uint64_t df : term_dfs) {
      stats.term_idfs.push_back(
          text_query::ComputeOkapiIdf(stats.live_docs, df));
    }

    for (PendingFallbackDoc& pdoc : pending) {
      if (pdoc.matched) {
        pdoc.row.metric = ScoreTokenizedDoc(pdoc.tok_doc, parsed_query, stats,
                                            spec.k1, spec.b);
        ++docs_scored_;
      }
    }
  }

  results_.reserve(pending.size());
  for (PendingFallbackDoc& pdoc : pending) {
    results_.push_back(std::move(pdoc.row));
  }

  if (ordered_by_score_) {
    sidecar_scan::FinalizeTopKResults(&results_, limit_, offset_,
                                      ResultRowBetter);
  }

  return Status::Ok();
}

Status PhysicalBm25IndexScan::ExecuteSearch() {
  const Bm25IndexSpec* bm25_ptr = index_.SpecAs<Bm25IndexSpec>();
  if (table_ == nullptr || txn_ == nullptr || query_expr_ == nullptr ||
      bm25_ptr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalBm25IndexScan missing table/txn/query/spec");
  }

  const Bm25IndexSpec& spec = *bm25_ptr;

  // Evaluate constant/parameter query string once.
  auto eval_res = sidecar_scan::EvalScalarOnce(*query_expr_, exec_ctx_);
  if (!eval_res.ok()) {
    return eval_res.status();
  }

  if (ordered_by_score_ && limit_ == 0u) {
    return Status::Ok();
  }

  const Value& qval = eval_res.value();
  if (qval.IsNull()) {
    if (require_match_) {
      return Status::Ok();
    }
    return ExecuteExactFallback(/*query_is_null=*/true,
                                text_query::ParsedBm25Query{});
  }

  const text_query::ParsedBm25Query parsed =
      text_query::ParseBm25Query(qval.GetText(), spec.tokenizer);
  if (!parsed.has_positive_clause) {
    if (require_match_) {
      return Status::Ok();
    }
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  auto prefix_res = sidecar_scan::PrepareSidecarScanPrefix(
      *txn_, *table_, /*record_ssi_if_serializable=*/true);
  if (!prefix_res.ok()) {
    return prefix_res.status();
  }
  const auto& prefix = prefix_res.value();

  // If this snapshot predates a `TRUNCATE TABLE` generation rotation, fall
  // back to exact scan against that historical storage prefix.
  if (prefix.is_historical_generation) {
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  TextIndexManager* tim =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.text_index_manager : nullptr;
  const uint64_t timeout_ms = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.bm25_catchup_timeout_ms
                                  : kDefaultBm25CatchupTimeoutMs;
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  auto tidx_res = sidecar_scan::TryCatchUpSidecar<TextIndexManager, TextIndex>(
      tim, index_.index_id, index_.sidecar_artifact_id, txn_->read_ts(),
      timeout_ms, activity);
  if (!tidx_res.ok()) {
    return tidx_res.status();
  }
  auto tidx = std::move(tidx_res).value();
  if (tidx == nullptr) {
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  // Build O(W) Read-Your-Own-Writes overlay only when the active transaction
  // actually modified this table (`HasWritesInPrefix` is O(1) when clean).
  TextDeltaPkSet ryow_superseded_pks;
  uint64_t ryow_extra_live_docs = 0;
  double ryow_extra_weighted_len = 0.0;
  std::vector<uint64_t> ryow_extra_term_dfs(parsed.unique_positive_terms.size(),
                                            0u);
  std::vector<std::pair<std::string, text_query::TokenizedDocument>>
      ryow_matched_docs;

  if (Status ryow_st = sidecar_scan::ScanUncommittedTableRows(
          *txn_, *table_, prefix.tbl_prefix, prefix.tbl_upper,
          full_schema_types_, all_col_indices_, &ryow_superseded_pks,
          [&](std::string&& pk, std::vector<Value>&& row_vals) -> Status {
            text_query::TokenizedDocument doc =
                TokenizeRowValues(row_vals, indexed_col_indices_, spec);
            if (doc.is_all_null) {
              return Status::Ok();
            }

            ++ryow_extra_live_docs;
            ryow_extra_weighted_len +=
                static_cast<double>(doc.weighted_doc_len);
            for (size_t i = 0; i < parsed.unique_positive_terms.size(); ++i) {
              if (doc.postings.contains(parsed.unique_positive_terms[i])) {
                ++ryow_extra_term_dfs[i];
              }
            }
            if (text_query::MatchesBm25Query(doc, parsed)) {
              ryow_matched_docs.emplace_back(std::move(pk), std::move(doc));
            }
            return Status::Ok();
          });
      !ryow_st.ok()) {
    return ryow_st;
  }

  TextIndexSearchSnapshot snap;
  if (!tidx->SnapshotForSearch(
          txn_->read_ts(), parsed, ordered_by_score_,
          ryow_superseded_pks.empty() ? nullptr : &ryow_superseded_pks,
          ryow_extra_live_docs, ryow_extra_weighted_len, ryow_extra_term_dfs,
          &snap) ||
      snap.segment == nullptr) {
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  const uint64_t need = ordered_by_score_
                            ? sidecar_scan::SaturatingAddU64(limit_, offset_)
                            : std::numeric_limits<uint64_t>::max();
  std::vector<ResultRow> accepted;
  if (ordered_by_score_) {
    accepted.reserve(static_cast<size_t>(std::min<uint64_t>(need, 4096u)));
  }

  // Verify RYOW + committed delta matches first so WAND immediately starts
  // with a strong pruning threshold whenever delta/RYOW already holds hits.
  std::vector<std::pair<std::string, double>> verify_batch;
  verify_batch.reserve(ryow_matched_docs.size() + snap.delta_matches.size());

  for (const auto& [pk, doc] : ryow_matched_docs) {
    const double s =
        ordered_by_score_
            ? ScoreTokenizedDoc(doc, parsed, snap.stats, spec.k1, spec.b)
            : 0.0;
    verify_batch.emplace_back(pk, s);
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

  Bm25SearchCursor cursor;
  Status init_st = cursor.Init(snap.segment.get(), &parsed, &snap.stats,
                               txn_->read_ts(), ordered_by_score_);
  if (!init_st.ok()) {
    return init_st;
  }

  auto update_wand_threshold = [&]() {
    if (!ordered_by_score_ || accepted.size() < need) {
      return;
    }
    std::nth_element(accepted.begin(),
                     accepted.begin() + static_cast<ptrdiff_t>(need - 1u),
                     accepted.end(), ResultRowBetter);
    // `ResultRowBetter` defines a strict total order including the `logical_pk`
    // tie-breaker, so rows past index `need - 1` can never enter the final
    // Top-K — trim `accepted` to cap memory at O(K) and keep `nth_element` O(K).
    accepted.resize(static_cast<size_t>(need));
    cursor.UpdateMinScoreThreshold(
        accepted[static_cast<size_t>(need - 1u)].metric);
  };
  update_wand_threshold();

  std::vector<Bm25Candidate> seg_batch;
  const size_t batch_target =
      ordered_by_score_ ? static_cast<size_t>(std::clamp<uint64_t>(
                              std::min<uint64_t>(need, 128u) * 2u, 32u, 256u))
                        : 256u;

  while (cursor.NextBatch(batch_target, &seg_batch)) {
    if (exec_ctx_ != nullptr) {
      Status cancel_st = exec_ctx_->CheckCancelled();
      if (!cancel_st.ok()) {
        return cancel_st;
      }
    }

    verify_batch.clear();
    verify_batch.reserve(seg_batch.size());
    for (const Bm25Candidate& cand : seg_batch) {
      if (snap.superseded_pks.contains(cand.logical_pk)) {
        continue;
      }
      verify_batch.emplace_back(std::string(cand.logical_pk), cand.score);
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
  docs_scored_ = cursor.docs_scored();

  // Plan invariance for `!require_match_` (`ORDER BY bm25_score(...) DESC
  // LIMIT K` without a matching `WHERE` filter): if fewer than `limit + offset`
  // live rows matched, fall back to exact scan so non-matching rows are padded
  // with `0.0` / `NULL` identically to `SeqScan + TopN`.
  if (ordered_by_score_ && !require_match_ && accepted.size() < need) {
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  if (ordered_by_score_) {
    sidecar_scan::FinalizeTopKResults(&accepted, limit_, offset_,
                                      ResultRowBetter);
  }

  results_ = std::move(accepted);
  return Status::Ok();
}

Result<SourceResult> PhysicalBm25IndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalBm25IndexScan::GetData null chunk");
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
      results_, output_types_, projected_col_indices_, emit_score_col_,
      &emit_pos_, chunk);
  if (res == SourceResult::FINISHED) {
    FlushTelemetry();
  }
  return res;
}

void PhysicalBm25IndexScan::FlushTelemetry() noexcept {
  if (telemetry_flushed_ || telemetry_ == nullptr || plan_node_ == nullptr) {
    return;
  }
  telemetry_flushed_ = true;
  telemetry_->AddBm25IndexStats(plan_node_, blocks_visited_, blocks_skipped_,
                                docs_scored_, delta_scanned_, mvcc_filtered_,
                                filter_rejected_, fallback_exact_);
}

void PhysicalBm25IndexScan::Close() noexcept {
  FlushTelemetry();
  results_.clear();
  results_.shrink_to_fit();
  emit_pos_ = 0;
}

}  // namespace rocksql
