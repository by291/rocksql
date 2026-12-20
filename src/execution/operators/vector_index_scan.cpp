// =============================================================================
// execution/operators/vector_index_scan.cpp — Multi-Version HNSW Top-K Scan
// =============================================================================
//
// Implements `PhysicalVectorIndexScan`:
//   1. Evaluates `query_vec_expr_` once and checks dimension/NULL/zero-norm.
//   2. Registers `SERIALIZABLE` SSI prefix lock and `storage_id -> table_id`
//      mapping when applicable.
//   3. Waits up to `hnsw.catchup_timeout_ms` for `VectorIndex` to catch up to
//      `txn_->read_ts()` and acquires a lock-free `VectorIndexSearchSnapshot`.
//   4. Overlays local transaction writes (`TxnWriteBuffer`) in O(W) time.
//   5. Runs stateful iterative filtered HNSW search (`off` / `relaxed_order` /
//      `strict_order`) merged with `VectorDeltaStore` and RYOW candidates,
//      verifying every candidate via batched `Transaction::MultiGet`,
//      `residual_filter_`, and exact SIMD distance reranking.
//   6. Falls back transparently to bounded-memory exact scan + TopN on timeout,
//      eviction, resyncing, NULL/zero-norm cosine query, or nullable-column
//      result exhaustion (`!col_is_not_null_ && accepted.size() < need`).
// =============================================================================

#include "execution/operators/vector_index_scan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>
#include <fmt/format.h>

#include "common/types/vector_codec.hpp"
#include "common/types/vector_ops.hpp"
#include "execution/operators/sidecar_scan_helper.hpp"
#include "execution/pipeline.hpp"
#include "txn/txn.hpp"
#include "vector_index/hnsw_graph.hpp"
#include "vector_index/vector_delta_store.hpp"
#include "vector_index/vector_index.hpp"
#include "vector_index/vector_index_manager.hpp"

namespace rocksql {
namespace {

// Validates and unpacks packed little-endian `float32` vector bytes into `out`.
[[nodiscard]] Status DecodeVectorFloats(std::string_view raw_bytes,
                                        std::vector<float>* out) {
  Status st = vector_codec::ValidateVectorBytes(raw_bytes);
  if (!st.ok()) {
    return st;
  }
  const size_t dim = vector_codec::VectorDim(raw_bytes);
  out->resize(dim);
  std::memcpy(out->data(), raw_bytes.data(), raw_bytes.size());
  return Status::Ok();
}

struct RyowCandidate {
  std::string logical_pk;
  double exact_dist = 0.0;
};

}  // namespace

PhysicalVectorIndexScan::PhysicalVectorIndexScan(
    std::shared_ptr<const TableCatalogEntry> table, IndexCatalogEntry index,
    uint32_t indexed_col_idx, VectorDistanceMetric metric, uint16_t dim,
    std::unique_ptr<PhysicalExpr> query_vec_expr, uint64_t limit,
    uint64_t offset, std::vector<uint32_t> projected_col_indices,
    bool emit_distance_col, std::unique_ptr<PhysicalExpr> residual_filter,
    bool col_is_not_null, const Transaction* txn, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : table_(std::move(table)),
      index_(std::move(index)),
      indexed_col_idx_(indexed_col_idx),
      metric_(metric),
      dim_(dim),
      query_vec_expr_(std::move(query_vec_expr)),
      limit_(limit),
      offset_(offset),
      projected_col_indices_(std::move(projected_col_indices)),
      emit_distance_col_(emit_distance_col),
      residual_filter_(std::move(residual_filter)),
      col_is_not_null_(col_is_not_null),
      txn_(txn),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node) {
  auto schema = sidecar_scan::BuildSidecarScanSchema(
      table_.get(), projected_col_indices_, emit_distance_col_);
  full_schema_types_ = std::move(schema.full_schema_types);
  all_col_indices_ = std::move(schema.all_col_indices);
  output_types_ = std::move(schema.output_types);

  if (residual_filter_ != nullptr) {
    filter_exec_ =
        std::make_unique<ExpressionExecutor>(*residual_filter_, exec_ctx_);
  }
}

size_t PhysicalVectorIndexScan::PreferredBatchCapacity() const noexcept {
  if (limit_ == 0) {
    return 1;
  }
  return static_cast<size_t>(
      std::min<uint64_t>(limit_, static_cast<uint64_t>(kStandardVectorSize)));
}

bool PhysicalVectorIndexScan::ResultRowLess(const ResultRow& a,
                                            const ResultRow& b) noexcept {
  if (a.metric_is_null != b.metric_is_null) {
    return !a.metric_is_null;
  }
  if (a.metric_is_null) {
    return a.logical_pk < b.logical_pk;
  }

  const bool a_nan = std::isnan(a.metric);
  const bool b_nan = std::isnan(b.metric);
  if (a_nan != b_nan) {
    return !a_nan;
  }
  if (a_nan) {
    return a.logical_pk < b.logical_pk;
  }

  if (a.metric != b.metric) {
    return a.metric < b.metric;
  }
  return a.logical_pk < b.logical_pk;
}

Result<double> PhysicalVectorIndexScan::ComputeExactDistance(
    std::span<const float> row_vec, std::span<const float> query_vec) const {
  if (row_vec.size() != query_vec.size()) {
    return Status::Error(SqlState::DATA_EXCEPTION,
                         fmt::format("different vector dimensions {} and {}",
                                     row_vec.size(), query_vec.size()));
  }

  const size_t dim = row_vec.size();
  switch (metric_) {
    case VectorDistanceMetric::L2:
      return vector_ops::L2Distance(row_vec.data(), query_vec.data(), dim);
    case VectorDistanceMetric::COSINE:
      return vector_ops::CosineDistance(row_vec.data(), query_vec.data(), dim);
    case VectorDistanceMetric::IP:
      return vector_ops::NegInnerProduct(row_vec.data(), query_vec.data(), dim);
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "unknown vector distance metric");
}

Status PhysicalVectorIndexScan::VerifyCandidateBatch(
    std::string_view tbl_prefix, const std::vector<std::string>& batch_pks,
    std::span<const float> query_vec, std::vector<ResultRow>* accepted) {
  if (batch_pks.empty()) {
    return Status::Ok();
  }

  std::vector<std::string_view> pk_views;
  pk_views.reserve(batch_pks.size());
  for (const std::string& pk : batch_pks) {
    pk_views.emplace_back(pk);
  }

  // Always request full-row decoding (`require_full_row = true`) so
  // `indexed_col_idx_` is available for exact SIMD distance reranking even
  // when not projected into the output.
  sidecar_scan::VerifiedBaseRowBatch verified;
  if (Status st = sidecar_scan::VerifyAndFetchBaseRows(
          *txn_, *table_, tbl_prefix, pk_views, full_schema_types_,
          all_col_indices_, projected_col_indices_, filter_exec_.get(),
          /*require_full_row=*/true, /*allow_zero_col_fast_path=*/false,
          &mvcc_filtered_, &filter_rejected_, &verified);
      !st.ok()) {
    return st;
  }

  std::vector<float> row_vec;
  for (size_t i = 0; i < verified.candidate_indices.size(); ++i) {
    auto& row = verified.rows[i];
    if (indexed_col_idx_ >= row.size() || row[indexed_col_idx_].IsNull()) {
      // A newer MVCC version cleared this vector to NULL.
      ++mvcc_filtered_;
      continue;
    }

    if (Status dec_st = DecodeVectorFloats(
            row[indexed_col_idx_].GetVectorBytes(), &row_vec);
        !dec_st.ok()) {
      return dec_st;
    }
    auto dist_res = ComputeExactDistance(row_vec, query_vec);
    if (!dist_res.ok()) {
      return dist_res.status();
    }

    ResultRow out_row;
    out_row.projected_vals = sidecar_scan::ExtractProjectedValues(
        std::move(row), verified.rows_are_full_schema, projected_col_indices_,
        table_->table_id);
    out_row.metric_is_null = false;
    out_row.metric = dist_res.value();
    out_row.logical_pk = batch_pks[verified.candidate_indices[i]];
    accepted->push_back(std::move(out_row));
  }

  return Status::Ok();
}

Status PhysicalVectorIndexScan::ExecuteExactFallback(
    bool query_is_null, std::span<const float> query_vec) {
  fallback_exact_ = true;
  results_.clear();

  if (limit_ == 0 || table_ == nullptr || txn_ == nullptr) {
    return Status::Ok();
  }

  const uint64_t need = sidecar_scan::SaturatingAddU64(limit_, offset_);

  // Max-heap retaining strictly the best `need` rows under `ResultRowLess` so
  // exact fallback uses bounded `O(limit + offset)` memory.
  auto heap_cmp = [](const ResultRow& a, const ResultRow& b) noexcept {
    return ResultRowLess(a, b);
  };
  std::vector<ResultRow> top_heap;
  top_heap.reserve(static_cast<size_t>(std::min<uint64_t>(need, 4096U)) + 1U);

  auto push_row = [&](ResultRow&& candidate) {
    if (top_heap.size() < need) {
      top_heap.push_back(std::move(candidate));
      std::push_heap(top_heap.begin(), top_heap.end(), heap_cmp);
    } else if (!top_heap.empty() &&
               ResultRowLess(candidate, top_heap.front())) {
      std::pop_heap(top_heap.begin(), top_heap.end(), heap_cmp);
      top_heap.back() = std::move(candidate);
      std::push_heap(top_heap.begin(), top_heap.end(), heap_cmp);
    }
  };

  std::vector<float> row_vec;
  Status scan_st = sidecar_scan::RunFullTableFallbackScan(
      *txn_, *table_, exec_ctx_, full_schema_types_, all_col_indices_,
      filter_exec_.get(), /*filter_inside_helper=*/true, &filter_rejected_,
      [&](const std::vector<std::string>& batch_pks,
          const std::vector<std::vector<Value>>& batch_rows,
          const std::vector<uint32_t>& passing_pos) -> Status {
        for (uint32_t pos : passing_pos) {
          const auto& row = batch_rows[pos];
          ResultRow out_row;
          out_row.projected_vals.reserve(projected_col_indices_.size());
          for (uint32_t col_idx : projected_col_indices_) {
            out_row.projected_vals.push_back(row[col_idx]);
          }
          out_row.logical_pk = batch_pks[pos];

          if (query_is_null || indexed_col_idx_ >= row.size() ||
              row[indexed_col_idx_].IsNull()) {
            out_row.metric_is_null = true;
            out_row.metric = 0.0;
          } else {
            if (Status dec_st = DecodeVectorFloats(
                    row[indexed_col_idx_].GetVectorBytes(), &row_vec);
                !dec_st.ok()) {
              return dec_st;
            }
            auto dist_res = ComputeExactDistance(row_vec, query_vec);
            if (!dist_res.ok()) {
              return dist_res.status();
            }
            out_row.metric_is_null = false;
            out_row.metric = dist_res.value();
          }

          push_row(std::move(out_row));
        }
        return Status::Ok();
      });
  if (!scan_st.ok()) {
    return scan_st;
  }

  sidecar_scan::FinalizeTopKResults(&top_heap, limit_, offset_, ResultRowLess);
  results_ = std::move(top_heap);
  return Status::Ok();
}

Status PhysicalVectorIndexScan::ExecuteSearch() {
  if (table_ == nullptr || txn_ == nullptr || query_vec_expr_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalVectorIndexScan missing table/txn/query");
  }

  // Evaluate the constant/parameter query vector expression once.
  auto eval_res = sidecar_scan::EvalScalarOnce(*query_vec_expr_, exec_ctx_);
  if (!eval_res.ok()) {
    return eval_res.status();
  }

  const Value& qval = eval_res.value();
  if (qval.IsNull()) {
    return ExecuteExactFallback(/*query_is_null=*/true, {});
  }

  std::vector<float> query_vec;
  if (Status dec_q_st = DecodeVectorFloats(qval.GetVectorBytes(), &query_vec);
      !dec_q_st.ok()) {
    return dec_q_st;
  }
  if (query_vec.size() != dim_) {
    return Status::Error(SqlState::DATA_EXCEPTION,
                         fmt::format("different vector dimensions {} and {}",
                                     dim_, query_vec.size()));
  }

  if (limit_ == 0) {
    return Status::Ok();
  }

  // Cosine distance against an all-zero query vector yields NaN for every
  // non-NULL row (`finite < NaN < NULL`); delegate directly to exact fallback
  // so SQL ordering parity is preserved identically.
  if (metric_ == VectorDistanceMetric::COSINE &&
      vector_ops::VectorNormSq(query_vec.data(), query_vec.size()) == 0.0) {
    return ExecuteExactFallback(/*query_is_null=*/false, query_vec);
  }

  auto prefix_res = sidecar_scan::PrepareSidecarScanPrefix(
      *txn_, *table_, /*record_ssi_if_serializable=*/true);
  if (!prefix_res.ok()) {
    return prefix_res.status();
  }
  const auto& prefix = prefix_res.value();

  // If this snapshot predates a `TRUNCATE TABLE` generation rotation (so
  // `eff_storage_id` points to a historical storage generation), fall back to
  // exact scan against that historical prefix.
  if (prefix.is_historical_generation) {
    return ExecuteExactFallback(/*query_is_null=*/false, query_vec);
  }

  VectorIndexManager* vim = (exec_ctx_ != nullptr)
                                ? exec_ctx_->services.vector_index_manager
                                : nullptr;
  const HnswIndexSpec* hnsw_spec = index_.SpecAs<HnswIndexSpec>();
  if (vim == nullptr || hnsw_spec == nullptr) {
    return ExecuteExactFallback(/*query_is_null=*/false, query_vec);
  }

  const uint64_t timeout_ms = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.hnsw_catchup_timeout_ms
                                  : kDefaultHnswCatchupTimeoutMs;
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  auto vidx_res =
      sidecar_scan::TryCatchUpSidecar<VectorIndexManager, VectorIndex>(
          vim, index_.index_id, index_.sidecar_artifact_id, txn_->read_ts(),
          timeout_ms, activity);
  if (!vidx_res.ok()) {
    return vidx_res.status();
  }
  auto vidx = std::move(vidx_res).value();
  if (vidx == nullptr) {
    return ExecuteExactFallback(/*query_is_null=*/false, query_vec);
  }

  VectorIndexSearchSnapshot snap;
  if (!vidx->SnapshotForSearch(txn_->read_ts(), query_vec, &snap) ||
      snap.graph == nullptr) {
    return ExecuteExactFallback(/*query_is_null=*/false, query_vec);
  }

  // Build O(W) Read-Your-Own-Writes overlay only when the active transaction
  // actually modified this table (`HasWritesInPrefix` is O(1) when clean).
  VectorDeltaPkSet ryow_superseded_pks;
  std::vector<RyowCandidate> ryow_candidates;
  const uint32_t ryow_decode_cols[1] = {indexed_col_idx_};
  std::vector<float> ryow_row_vec;

  if (Status ryow_st = sidecar_scan::ScanUncommittedTableRows(
          *txn_, *table_, prefix.tbl_prefix, prefix.tbl_upper,
          full_schema_types_, ryow_decode_cols, &ryow_superseded_pks,
          [&](std::string&& pk, std::vector<Value>&& row_vals) -> Status {
            if (!row_vals.empty() && !row_vals[0].IsNull()) {
              if (Status dec_st = DecodeVectorFloats(
                      row_vals[0].GetVectorBytes(), &ryow_row_vec);
                  !dec_st.ok()) {
                return dec_st;
              }
              auto dist_res = ComputeExactDistance(ryow_row_vec, query_vec);
              if (!dist_res.ok()) {
                return dist_res.status();
              }
              ryow_candidates.push_back(
                  RyowCandidate{std::move(pk), dist_res.value()});
            }
            return Status::Ok();
          });
      !ryow_st.ok()) {
    return ryow_st;
  }

  std::sort(ryow_candidates.begin(), ryow_candidates.end(),
            [](const RyowCandidate& a, const RyowCandidate& b) noexcept {
              const bool a_nan = std::isnan(a.exact_dist);
              const bool b_nan = std::isnan(b.exact_dist);
              if (a_nan != b_nan) {
                return !a_nan;
              }
              if (a_nan) {
                return a.logical_pk < b.logical_pk;
              }
              if (a.exact_dist != b.exact_dist) {
                return a.exact_dist < b.exact_dist;
              }
              return a.logical_pk < b.logical_pk;
            });

  const VectorQuantization quant = (hnsw_spec != nullptr)
                                       ? hnsw_spec->quantization
                                       : VectorQuantization::NONE;
  const bool quantized = (quant != VectorQuantization::NONE);
  const uint32_t guc_rerank = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.hnsw_rerank_factor
                                  : kDefaultHnswRerankFactor;
  const uint32_t eff_rerank =
      (guc_rerank > 0) ? guc_rerank : DefaultRerankFactor(quant);

  const uint64_t need = sidecar_scan::SaturatingAddU64(limit_, offset_);
  const uint64_t rerank_need =
      (eff_rerank > 1u &&
       need <= std::numeric_limits<uint64_t>::max() / eff_rerank)
          ? (need * eff_rerank)
          : ((eff_rerank > 1u) ? std::numeric_limits<uint64_t>::max() : need);

  const uint32_t guc_ef = (exec_ctx_ != nullptr)
                              ? exec_ctx_->config.hnsw_ef_search
                              : kDefaultHnswEfSearch;
  const uint32_t ef_search = std::max<uint32_t>(
      guc_ef, static_cast<uint32_t>(std::min<uint64_t>(rerank_need, 65535U)));
  const HnswIterativeScanMode iter_mode =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.hnsw_iterative_scan
                             : HnswIterativeScanMode::RELAXED_ORDER;
  const uint32_t max_scan_tuples = (exec_ctx_ != nullptr)
                                       ? exec_ctx_->config.hnsw_max_scan_tuples
                                       : kDefaultHnswMaxScanTuples;

  HnswSearchCursor cursor;
  Status init_st = cursor.Init(snap.graph.get(), query_vec, txn_->read_ts(),
                               ef_search, max_scan_tuples);
  if (!init_st.ok()) {
    return init_st;
  }

  VectorDeltaPkSet seen_pks;
  std::vector<ResultRow> accepted;
  accepted.reserve(static_cast<size_t>(std::min<uint64_t>(rerank_need, 4096U)));

  size_t ryow_idx = 0;
  size_t delta_idx = 0;
  std::vector<HnswCandidate> hnsw_batch;
  std::vector<std::string> verify_pks;
  verify_pks.reserve(static_cast<size_t>(ef_search) + 32U);

  auto enqueue_pk = [&](std::string_view pk) {
    if (!seen_pks.contains(pk)) {
      seen_pks.emplace(pk);
      verify_pks.emplace_back(pk);
    }
  };

  auto compute_kth_dist = [&]() -> double {
    if (accepted.size() < need) {
      return std::numeric_limits<double>::infinity();
    }
    std::nth_element(accepted.begin(),
                     accepted.begin() + static_cast<ptrdiff_t>(need - 1U),
                     accepted.end(), ResultRowLess);
    const ResultRow& kth = accepted[static_cast<size_t>(need - 1U)];
    if (kth.metric_is_null || std::isnan(kth.metric)) {
      return std::numeric_limits<double>::infinity();
    }
    return kth.metric;
  };

  bool first_iter = true;
  while (true) {
    if (exec_ctx_ != nullptr) {
      Status cancel_st = exec_ctx_->CheckCancelled();
      if (!cancel_st.ok()) {
        return cancel_st;
      }
    }

    verify_pks.clear();
    hnsw_batch.clear();

    const size_t batch_target =
        first_iter ? static_cast<size_t>(ef_search)
                   : std::max<size_t>(static_cast<size_t>(ef_search), 64U);
    const bool got_hnsw =
        (!cursor.done()) ? cursor.NextBatch(batch_target, &hnsw_batch) : false;

    double frontier_dist = std::numeric_limits<double>::infinity();
    if (!quantized && got_hnsw && !hnsw_batch.empty()) {
      // For exact `FLOAT32_RAW` L2, `HnswGraph` stores squared L2 distance in
      // `graph_distance` while SQL `<->` returns `sqrt(L2_sq)`. Convert
      // frontier to SQL scale so interleaving with exact `ryow_candidates` is
      // apples-to-apples.
      const float raw_back = hnsw_batch.back().graph_distance;
      frontier_dist = (metric_ == VectorDistanceMetric::L2 && raw_back >= 0.0f)
                          ? std::sqrt(static_cast<double>(raw_back))
                          : static_cast<double>(raw_back);
    }

    // Pull RYOW candidates:
    //   - Exact (`NONE`): interleave strictly at or inside `frontier_dist`.
    //   - Quantized (`FP16`/`SQ8`/`BQ`): graph distances are approximate (or
    //     Hamming bit counts for `BQ`), so never gate exact RYOW writes on the
    //     quantized frontier — drain all O(W) RYOW candidates on wave 1.
    while (ryow_idx < ryow_candidates.size() &&
           (quantized || !got_hnsw ||
            ryow_candidates[ryow_idx].exact_dist <= frontier_dist ||
            iter_mode == HnswIterativeScanMode::OFF)) {
      enqueue_pk(ryow_candidates[ryow_idx].logical_pk);
      ++delta_scanned_;
      ++ryow_idx;
    }

    // Pull `VectorDeltaStore` candidates (skipping PKs superseded by this
    // transaction's uncommitted writes):
    //   - Exact (`NONE`): interleave strictly at or inside `frontier_dist`.
    //   - Quantized: pull up to `batch_target` sorted exact-distance delta
    //     candidates per wave (or all remaining on the final wave).
    size_t quant_delta_pulled = 0;
    while (delta_idx < snap.delta_candidates.size()) {
      const auto& dc = snap.delta_candidates[delta_idx];
      if (!quantized) {
        const double dc_sql_dist =
            (metric_ == VectorDistanceMetric::L2 && dc.graph_distance >= 0.0f)
                ? std::sqrt(static_cast<double>(dc.graph_distance))
                : static_cast<double>(dc.graph_distance);
        if (got_hnsw && iter_mode != HnswIterativeScanMode::OFF &&
            dc_sql_dist > frontier_dist) {
          break;
        }
      } else if (got_hnsw && iter_mode != HnswIterativeScanMode::OFF &&
                 quant_delta_pulled >= batch_target) {
        break;
      }
      ++delta_idx;
      ++delta_scanned_;
      ++quant_delta_pulled;
      if (ryow_superseded_pks.contains(dc.logical_pk)) {
        continue;
      }
      enqueue_pk(dc.logical_pk);
    }

    // Add HNSW candidates from this batch, skipping PKs superseded by either
    // `VectorDeltaStore` (at `read_ts`) or local RYOW writes.
    for (const HnswCandidate& cand : hnsw_batch) {
      if (snap.superseded_pks.contains(cand.logical_pk) ||
          ryow_superseded_pks.contains(cand.logical_pk)) {
        continue;
      }
      enqueue_pk(cand.logical_pk);
    }

    Status verify_st = VerifyCandidateBatch(prefix.tbl_prefix, verify_pks,
                                            query_vec, &accepted);
    if (!verify_st.ok()) {
      return verify_st;
    }

    first_iter = false;

    if (iter_mode == HnswIterativeScanMode::OFF) {
      break;
    }

    const bool sources_exhausted = cursor.done() &&
                                   ryow_idx >= ryow_candidates.size() &&
                                   delta_idx >= snap.delta_candidates.size();
    if (sources_exhausted) {
      break;
    }

    if (accepted.size() >= rerank_need) {
      const double kth_dist = compute_kth_dist();
      const bool ryow_past_kth =
          (ryow_idx >= ryow_candidates.size()) ||
          std::isnan(ryow_candidates[ryow_idx].exact_dist) ||
          ryow_candidates[ryow_idx].exact_dist >= kth_dist;
      bool delta_past_kth = (delta_idx >= snap.delta_candidates.size());
      if (!delta_past_kth) {
        const float raw_d = snap.delta_candidates[delta_idx].graph_distance;
        const double sql_d =
            (metric_ == VectorDistanceMetric::L2 && raw_d >= 0.0f)
                ? std::sqrt(static_cast<double>(raw_d))
                : static_cast<double>(raw_d);
        delta_past_kth = std::isnan(sql_d) || sql_d >= kth_dist;
      }

      if (iter_mode == HnswIterativeScanMode::RELAXED_ORDER) {
        if (!quantized || (ryow_past_kth && delta_past_kth)) {
          break;
        }
      } else if (!quantized) {
        // Exact `STRICT_ORDER`: continue expanding until the HNSW frontier AND
        // remaining RYOW/delta candidates are all at or beyond `kth_dist`.
        if (frontier_dist >= kth_dist && ryow_past_kth && delta_past_kth) {
          break;
        }
      } else {
        // Quantized `STRICT_ORDER`: expand to double the oversampled rerank
        // pool (never comparing approximate/Hamming graph distances directly
        // against exact SQL `kth_dist`), ensuring RYOW and delta candidates
        // closer than `kth_dist` are completely drained.
        const uint64_t strict_target =
            (rerank_need <= std::numeric_limits<uint64_t>::max() / 2u)
                ? (rerank_need * 2u)
                : std::numeric_limits<uint64_t>::max();
        if (accepted.size() >= strict_target && ryow_past_kth &&
            delta_past_kth) {
          break;
        }
      }
    }
  }

  hnsw_visited_ = cursor.scanned_tuples();

  // Nullable-column plan-invariance guard: HNSW excludes `NULL`-vector rows.
  // If `!col_is_not_null_` and fewer than `limit + offset` non-NULL rows
  // matched, transparently run exact scan so matching `NULL`-vector rows are
  // returned (`NULLS LAST`) identically to `SeqScan + TopN`.
  if (!col_is_not_null_ && accepted.size() < need) {
    return ExecuteExactFallback(/*query_is_null=*/false, query_vec);
  }

  sidecar_scan::FinalizeTopKResults(&accepted, limit_, offset_, ResultRowLess);
  results_ = std::move(accepted);

  return Status::Ok();
}

void PhysicalVectorIndexScan::FlushTelemetry() noexcept {
  if (telemetry_flushed_ || telemetry_ == nullptr || plan_node_ == nullptr) {
    return;
  }
  telemetry_flushed_ = true;
  telemetry_->AddVectorIndexStats(plan_node_, hnsw_visited_, delta_scanned_,
                                  mvcc_filtered_, filter_rejected_,
                                  fallback_exact_);
}

Result<SourceResult> PhysicalVectorIndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalVectorIndexScan::GetData null chunk");
  }

  if (!executed_) {
    executed_ = true;
    Status st = ExecuteSearch();
    FlushTelemetry();
    if (!st.ok()) {
      return st;
    }
  }

  return sidecar_scan::EmitSidecarResultBatch<ResultRow>(
      results_, output_types_, projected_col_indices_, emit_distance_col_,
      &emit_pos_, chunk);
}

void PhysicalVectorIndexScan::Close() noexcept {
  FlushTelemetry();
  results_.clear();
  emit_pos_ = 0;
}

}  // namespace rocksql
