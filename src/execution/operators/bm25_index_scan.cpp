// =============================================================================
// execution/operators/bm25_index_scan.cpp — Multi-Version BM25F WAND/Filter Scan
// =============================================================================

#include "execution/operators/bm25_index_scan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#include "catalog/table_row_codec.hpp"
#include "common/base/config.hpp"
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

[[nodiscard]] uint64_t SaturatingAddU64(uint64_t a, uint64_t b) noexcept {
  return (b > std::numeric_limits<uint64_t>::max() - a)
             ? std::numeric_limits<uint64_t>::max()
             : (a + b);
}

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
  if (table_ != nullptr) {
    full_schema_types_.reserve(table_->columns.size());
    all_col_indices_.reserve(table_->columns.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(table_->columns.size());
         ++i) {
      full_schema_types_.push_back(table_->columns[i].type);
      all_col_indices_.push_back(i);
    }

    output_types_.reserve(projected_col_indices_.size() +
                          (emit_score_col_ ? 1u : 0u));
    for (uint32_t col_idx : projected_col_indices_) {
      if (col_idx < table_->columns.size()) {
        output_types_.push_back(table_->columns[col_idx].type);
      } else {
        output_types_.push_back(LogicalType{TypeId::INT4});
      }
    }
    if (emit_score_col_) {
      output_types_.push_back(LogicalType{TypeId::FLOAT8});
    }
  }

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
  if (a.score_is_null != b.score_is_null) {
    return !a.score_is_null;
  }
  if (!a.score_is_null) {
    if (a.score != b.score) {
      return a.score > b.score;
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

  std::vector<std::string> full_keys;
  std::vector<std::string_view> key_views;
  full_keys.reserve(batch.size());
  key_views.reserve(batch.size());
  for (const auto& [pk, score] : batch) {
    (void)score;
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

  // Fast path for zero-column `COUNT(*)` filter scans (`projected_col_indices_`
  // empty, no residual filter, no score column): MVCC existence check only!
  const bool zero_col_count_only = !ordered_by_score_ &&
                                   projected_col_indices_.empty() &&
                                   !emit_score_col_ && filter_exec_ == nullptr;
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

  // Decode surviving MVCC-visible payloads.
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

  // Evaluate optional `residual_filter_` vectorized across the live batch.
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
    out_row.score = batch[batch_idx].second;
    out_row.score_is_null = false;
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

Status PhysicalBm25IndexScan::ExecuteExactFallback(
    bool query_is_null, const text_query::ParsedBm25Query& parsed_query) {
  fallback_exact_ = true;
  results_.clear();

  const Bm25IndexSpec* bm25_ptr = index_.SpecAs<Bm25IndexSpec>();
  const Bm25IndexSpec spec =
      (bm25_ptr != nullptr) ? *bm25_ptr : Bm25IndexSpec{};
  const uint32_t eff_storage_id =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(eff_storage_id);

  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
  auto iter = txn_->ScanPrefix(tbl_prefix, kOlapScanReadOptions, activity);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalBm25IndexScan: null ScanPrefix iterator");
  }

  // Pass 1: Scan all MVCC-visible rows, accumulate exact corpus stats
  // `(live_docs, total_weighted_len, term_dfs)` across the table, apply
  // `residual_filter_`, and collect matching rows (plus zero-score / NULL rows
  // when `!require_match_` so Top-K padding matches `SeqScan + TopN`).
  uint64_t live_docs = 0;
  double total_weighted_len = 0.0;
  std::vector<uint64_t> term_dfs(parsed_query.unique_positive_terms.size(), 0u);

  struct PendingFallbackDoc {
    ResultRow row;
    text_query::TokenizedDocument tok_doc;
    bool matched = false;
  };
  std::vector<PendingFallbackDoc> pending;

  uint64_t scanned = 0;
  for (; iter->Valid(); iter->Next()) {
    if ((++scanned & 0xFFu) == 0u && exec_ctx_ != nullptr) {
      Status cancel_st = exec_ctx_->CheckCancelled();
      if (!cancel_st.ok()) {
        return cancel_st;
      }
    }

    const std::string_view key = iter->LogicalKey();
    if (!key.starts_with(tbl_prefix)) {
      break;
    }
    std::string pk(key.substr(tbl_prefix.size()));

    auto row_res = DecodeTableRow(*table_, iter->Value(), full_schema_types_,
                                  all_col_indices_);
    if (!row_res.ok()) {
      return row_res.status();
    }
    const auto& row_vals = row_res.value();

    // Update table-wide corpus statistics from every live non-all-NULL row
    // BEFORE residual filtering (matching BM25 index corpus stats).
    text_query::TokenizedDocument tok_doc =
        TokenizeRowValues(row_vals, indexed_col_indices_, spec);
    if (!tok_doc.is_all_null) {
      ++live_docs;
      total_weighted_len += static_cast<double>(tok_doc.weighted_doc_len);
      for (size_t i = 0; i < parsed_query.unique_positive_terms.size(); ++i) {
        if (tok_doc.postings.contains(parsed_query.unique_positive_terms[i])) {
          ++term_dfs[i];
        }
      }
    }

    // Apply optional residual filter.
    if (filter_exec_ != nullptr) {
      DataChunk one_chunk;
      one_chunk.Initialize(full_schema_types_, 1);
      for (size_t c = 0; c < full_schema_types_.size(); ++c) {
        one_chunk.data(c).SetValue(0, row_vals[c]);
      }
      one_chunk.SetCardinality(1);
      SelectionVector sel;
      sel.indices.resize(1);
      auto match_res = filter_exec_->Select(one_chunk, &sel);
      if (!match_res.ok()) {
        return match_res.status();
      }
      if (match_res.value() == 0u) {
        ++filter_rejected_;
        continue;
      }
    }

    const bool matched = !query_is_null && !tok_doc.is_all_null &&
                         text_query::MatchesBm25Query(tok_doc, parsed_query);
    if (require_match_ && !matched) {
      continue;
    }

    ResultRow r;
    r.logical_pk = std::move(pk);
    // `bm25_score` is NULL strictly when the query itself is NULL; rows with
    // all-NULL text columns score `0.0` matching `EvalBm25Score`.
    r.score_is_null = query_is_null;
    r.score = 0.0;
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

  if (!iter->status().ok()) {
    return iter->status();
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
        pdoc.row.score = ScoreTokenizedDoc(pdoc.tok_doc, parsed_query, stats,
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
    const uint64_t need = SaturatingAddU64(limit_, offset_);
    if (results_.size() > need) {
      std::partial_sort(results_.begin(),
                        results_.begin() + static_cast<ptrdiff_t>(need),
                        results_.end(), ResultRowBetter);
      results_.resize(static_cast<size_t>(need));
    } else {
      std::sort(results_.begin(), results_.end(), ResultRowBetter);
    }

    if (offset_ >= results_.size()) {
      results_.clear();
    } else if (offset_ > 0) {
      results_.erase(results_.begin(),
                     results_.begin() + static_cast<ptrdiff_t>(offset_));
    }
    if (results_.size() > limit_) {
      results_.resize(static_cast<size_t>(limit_));
    }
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
  const uint32_t eff_storage_id =
      table_->effective_storage_id_for_read_ts(txn_->read_ts());
  if (eff_storage_id != table_->table_id) {
    txn_->RecordStorageTableMapping(eff_storage_id, table_->table_id);
  }

  // Evaluate constant/parameter query string once.
  DataChunk one_row;
  one_row.SetCardinality(1);
  Vector query_val_vec(query_expr_->return_type, 1);
  Status eval_st = ExpressionExecutor::Evaluate(*query_expr_, one_row,
                                                &query_val_vec, exec_ctx_);
  if (!eval_st.ok()) {
    return eval_st;
  }

  const Value qval = query_val_vec.GetValue(0);
  if (qval.IsNull()) {
    if (require_match_) {
      return Status::Ok();
    }
    return ExecuteExactFallback(/*query_is_null=*/true,
                                text_query::ParsedBm25Query{});
  }

  if (ordered_by_score_ && limit_ == 0) {
    return Status::Ok();
  }

  const text_query::ParsedBm25Query parsed =
      text_query::ParseBm25Query(qval.GetText(), spec.tokenizer);
  if (!parsed.has_positive_clause) {
    if (require_match_) {
      return Status::Ok();
    }
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(eff_storage_id);
  const std::string tbl_upper = KeyCodec::PrefixUpperBound(tbl_prefix);

  // Under `SERIALIZABLE`, acquire a prefix SIRead lock so concurrent inserts
  // of higher-scoring documents are detected cleanly as SSI conflicts.
  if (txn_->isolation_level() == IsolationLevel::SERIALIZABLE) {
    Status ssi_st = txn_->RecordSsiReadRange(tbl_prefix, tbl_upper);
    if (!ssi_st.ok()) {
      return ssi_st;
    }
  }

  // If this snapshot predates a `TRUNCATE TABLE` generation rotation, fall
  // back to exact scan against that historical storage prefix.
  if (eff_storage_id != table_->effective_storage_id()) {
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  TextIndexManager* tim =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.text_index_manager : nullptr;
  if (tim == nullptr) {
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  const uint64_t expected_artifact_id = index_.sidecar_artifact_id;
  const uint64_t timeout_ms = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.bm25_catchup_timeout_ms
                                  : kDefaultBm25CatchupTimeoutMs;
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  auto caught_up_res =
      tim->WaitForVisibleTs(index_.index_id, expected_artifact_id,
                            txn_->read_ts(), timeout_ms, activity, nullptr);
  if (!caught_up_res.ok()) {
    return caught_up_res.status();
  }
  if (!caught_up_res.value()) {
    return ExecuteExactFallback(/*query_is_null=*/false, parsed);
  }

  auto tidx = tim->GetIndex(index_.index_id);
  if (tidx == nullptr || tidx->artifact_id() != expected_artifact_id) {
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

      auto row_res = DecodeTableRow(*table_, entry.value, full_schema_types_,
                                    all_col_indices_);
      if (!row_res.ok()) {
        return row_res.status();
      }
      text_query::TokenizedDocument doc =
          TokenizeRowValues(row_res.value(), indexed_col_indices_, spec);
      if (doc.is_all_null) {
        continue;
      }

      ++ryow_extra_live_docs;
      ryow_extra_weighted_len += static_cast<double>(doc.weighted_doc_len);
      for (size_t i = 0; i < parsed.unique_positive_terms.size(); ++i) {
        if (doc.postings.contains(parsed.unique_positive_terms[i])) {
          ++ryow_extra_term_dfs[i];
        }
      }
      if (text_query::MatchesBm25Query(doc, parsed)) {
        ryow_matched_docs.emplace_back(std::move(pk), std::move(doc));
      }
    }
    if (!wb_iter->status().ok()) {
      return wb_iter->status();
    }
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
                            ? SaturatingAddU64(limit_, offset_)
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
    if (Status st = VerifyCandidateBatch(tbl_prefix, verify_batch, &accepted);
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
        accepted[static_cast<size_t>(need - 1u)].score);
  };
  update_wand_threshold();

  std::vector<Bm25Candidate> seg_batch;
  const size_t batch_target =
      ordered_by_score_
          ? static_cast<size_t>(std::clamp<uint64_t>(need * 2u, 32u, 256u))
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
      if (Status st = VerifyCandidateBatch(tbl_prefix, verify_batch, &accepted);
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

Result<SourceResult> PhysicalBm25IndexScan::GetData(DataChunk* chunk) {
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
      if (emit_score_col_) {
        const size_t score_col = projected_col_indices_.size();
        if (r.score_is_null) {
          chunk->data(score_col).SetValue(i, Value::Null());
        } else {
          chunk->data(score_col).SetValue(i, Value::MakeFloat8(r.score));
        }
      }
    }
  }
  chunk->SetCardinality(n);
  emit_pos_ += n;
  return SourceResult::HAVE_MORE_OUTPUT;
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
}

}  // namespace rocksql
