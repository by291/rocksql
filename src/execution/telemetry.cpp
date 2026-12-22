// =============================================================================
// execution/telemetry.cpp — Per-Node EXPLAIN ANALYZE Telemetry Table & Flush
// =============================================================================
//
// Implements `detail::PipelineTelemetryTable` (insertion-ordered per-plan-node
// runtime statistics) and `detail::FlushLocalTelemetry()` (lock-free stage-
// local batch accumulator commit).
// =============================================================================

#include "execution/pipeline.hpp"
#include "execution/pipeline_driver.hpp"

#include <algorithm>
#include <cassert>
#include <mutex>
#include <vector>

namespace rocksql::detail {

size_t PipelineTelemetryTable::RegisterLocked(const PhysicalPlanNode* node) {
  assert(node != nullptr);
  auto [it, inserted] = index_by_node.emplace(node, records.size());
  if (inserted) {
    OperatorTelemetry tel;
    tel.plan_node = node;
    records.push_back(tel);
  }
  return it->second;
}

size_t PipelineTelemetryTable::Register(const PhysicalPlanNode* node) {
  std::lock_guard<std::mutex> lk(mu);
  return RegisterLocked(node);
}

void PipelineTelemetryTable::IncrementLoops(const PhysicalPlanNode* node,
                                            uint64_t delta) {
  if (node == nullptr || delta == 0) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].loops += delta;
}

void PipelineTelemetryTable::AddStats(const PhysicalPlanNode* node,
                                      uint64_t rows, double elapsed_ms) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].actual_rows += rows;
  records[idx].elapsed_ms += elapsed_ms;
}

void PipelineTelemetryTable::AddStatsBatch(std::span<const StatDelta> deltas) {
  if (deltas.empty()) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  for (const StatDelta& d : deltas) {
    if (d.node == nullptr) {
      continue;
    }
    const size_t idx = RegisterLocked(d.node);
    records[idx].actual_rows += d.rows;
    records[idx].elapsed_ms += d.elapsed_ms;
  }
}

void PipelineTelemetryTable::RecordMemoryStats(
    const PhysicalPlanNode* node, uint64_t peak_memory_bytes,
    uint64_t spilled_bytes_delta, uint32_t spill_runs_delta,
    uint64_t spilled_uncompressed_bytes_delta) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].peak_memory_bytes =
      std::max(records[idx].peak_memory_bytes, peak_memory_bytes);
  records[idx].spilled_bytes += spilled_bytes_delta;
  records[idx].spilled_uncompressed_bytes +=
      (spilled_uncompressed_bytes_delta > 0) ? spilled_uncompressed_bytes_delta
                                             : spilled_bytes_delta;
  records[idx].spill_runs += spill_runs_delta;
}

void PipelineTelemetryTable::RecordWorkersUsed(const PhysicalPlanNode* node,
                                               uint32_t workers) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].workers_used = std::max(records[idx].workers_used, workers);
}

void PipelineTelemetryTable::AddRfFilteredRows(const PhysicalPlanNode* node,
                                               uint64_t rows) {
  if (node == nullptr || rows == 0) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].rf_filtered_rows += rows;
}

void PipelineTelemetryTable::RecordAqeAction(const PhysicalPlanNode* node,
                                             uint8_t aqe_flag) {
  if (node == nullptr || aqe_flag == 0) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].aqe_flags |= aqe_flag;
}

void PipelineTelemetryTable::AddProfileStats(
    const PhysicalPlanNode* node, double io_wait_ms, double lock_wait_ms,
    uint64_t multiget_calls, uint64_t multiget_keys, uint64_t block_cache_hits,
    uint64_t block_cache_misses, uint64_t storage_bytes_read) {
  if (node == nullptr) {
    return;
  }
  if (io_wait_ms <= 0.0 && lock_wait_ms <= 0.0 && multiget_calls == 0 &&
      multiget_keys == 0 && block_cache_hits == 0 && block_cache_misses == 0 &&
      storage_bytes_read == 0) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].io_wait_ms += io_wait_ms;
  records[idx].lock_wait_ms += lock_wait_ms;
  records[idx].multiget_calls += multiget_calls;
  records[idx].multiget_keys += multiget_keys;
  records[idx].block_cache_hits += block_cache_hits;
  records[idx].block_cache_misses += block_cache_misses;
  records[idx].storage_bytes_read += storage_bytes_read;
}

void PipelineTelemetryTable::AddToastStats(const PhysicalPlanNode* node,
                                           uint64_t toast_fetches,
                                           uint64_t toast_bytes_read) {
  if (node == nullptr || (toast_fetches == 0 && toast_bytes_read == 0)) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].toast_fetches += toast_fetches;
  records[idx].toast_bytes_read += toast_bytes_read;
}

void PipelineTelemetryTable::AddColumnarStats(
    const PhysicalPlanNode* node, uint64_t row_groups_total,
    uint64_t row_groups_pruned_zonemap, uint64_t row_groups_pruned_rf,
    uint64_t mini_blocks_skipped_late_mat, uint64_t delta_rows_merged,
    uint64_t pax_bytes_read, bool fell_back_to_row_store,
    uint64_t segments_pruned, uint64_t patch_rows_merged,
    uint64_t cold_tombstones_applied, uint64_t stage_rows_scanned) {
  if (node == nullptr) {
    return;
  }
  if (segments_pruned == 0 && row_groups_total == 0 &&
      row_groups_pruned_zonemap == 0 && row_groups_pruned_rf == 0 &&
      mini_blocks_skipped_late_mat == 0 && delta_rows_merged == 0 &&
      patch_rows_merged == 0 && cold_tombstones_applied == 0 &&
      stage_rows_scanned == 0 && pax_bytes_read == 0 &&
      !fell_back_to_row_store) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].segments_pruned += segments_pruned;
  records[idx].row_groups_total += row_groups_total;
  records[idx].row_groups_pruned_zonemap += row_groups_pruned_zonemap;
  records[idx].row_groups_pruned_rf += row_groups_pruned_rf;
  records[idx].mini_blocks_skipped_late_mat += mini_blocks_skipped_late_mat;
  records[idx].delta_rows_merged += delta_rows_merged;
  records[idx].patch_rows_merged += patch_rows_merged;
  records[idx].stage_rows_scanned += stage_rows_scanned;
  records[idx].cold_tombstones_applied += cold_tombstones_applied;
  records[idx].pax_bytes_read += pax_bytes_read;
  records[idx].fell_back_to_row_store =
      records[idx].fell_back_to_row_store || fell_back_to_row_store;
}

void PipelineTelemetryTable::AddPartitionStats(
    const PhysicalPlanNode* node, uint32_t partitions_total,
    uint32_t partitions_pruned_static, uint32_t partitions_pruned_dynamic) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].partitions_total = partitions_total;
  records[idx].partitions_pruned_static = partitions_pruned_static;
  records[idx].partitions_pruned_dynamic = partitions_pruned_dynamic;
}

void PipelineTelemetryTable::AddVectorIndexStats(
    const PhysicalPlanNode* node, uint64_t hnsw_visited, uint64_t delta_scanned,
    uint64_t mvcc_filtered, uint64_t filter_rejected, bool fallback_exact) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].vector_hnsw_visited += hnsw_visited;
  records[idx].vector_delta_scanned += delta_scanned;
  records[idx].vector_mvcc_filtered += mvcc_filtered;
  records[idx].vector_filter_rejected += filter_rejected;
  records[idx].vector_fallback_exact =
      records[idx].vector_fallback_exact || fallback_exact;
}

void PipelineTelemetryTable::AddBm25IndexStats(
    const PhysicalPlanNode* node, uint64_t blocks_visited,
    uint64_t blocks_skipped, uint64_t docs_scored, uint64_t delta_scanned,
    uint64_t mvcc_filtered, uint64_t filter_rejected, bool fallback_exact) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].bm25_blocks_visited += blocks_visited;
  records[idx].bm25_blocks_skipped += blocks_skipped;
  records[idx].bm25_docs_scored += docs_scored;
  records[idx].bm25_delta_scanned += delta_scanned;
  records[idx].bm25_mvcc_filtered += mvcc_filtered;
  records[idx].bm25_filter_rejected += filter_rejected;
  records[idx].bm25_fallback_exact =
      records[idx].bm25_fallback_exact || fallback_exact;
}

void PipelineTelemetryTable::AddGinIndexStats(const PhysicalPlanNode* node,
                                              uint64_t seeks, uint64_t postings,
                                              uint64_t candidates,
                                              uint64_t recheck_filtered,
                                              bool fallback_exact) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].gin_seeks += seeks;
  records[idx].gin_postings += postings;
  records[idx].gin_candidates += candidates;
  records[idx].gin_recheck_filtered += recheck_filtered;
  records[idx].gin_fallback_exact =
      records[idx].gin_fallback_exact || fallback_exact;
}

void PipelineTelemetryTable::AddSpatialIndexStats(
    const PhysicalPlanNode* node, uint64_t rtree_nodes_visited,
    uint64_t bbox_candidates, uint64_t delta_scanned, uint64_t mvcc_filtered,
    uint64_t refine_rejected, bool fallback_exact) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].spatial_rtree_nodes_visited += rtree_nodes_visited;
  records[idx].spatial_bbox_candidates += bbox_candidates;
  records[idx].spatial_delta_scanned += delta_scanned;
  records[idx].spatial_mvcc_filtered += mvcc_filtered;
  records[idx].spatial_refine_rejected += refine_rejected;
  records[idx].spatial_fallback_exact =
      records[idx].spatial_fallback_exact || fallback_exact;
}

void PipelineTelemetryTable::AddSpatialJoinStats(const PhysicalPlanNode* node,
                                                 uint64_t rtree_nodes_visited,
                                                 uint64_t bbox_candidates,
                                                 uint64_t refine_rejected,
                                                 uint64_t prepared_hits) {
  if (node == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].spatial_rtree_nodes_visited += rtree_nodes_visited;
  records[idx].spatial_bbox_candidates += bbox_candidates;
  records[idx].spatial_refine_rejected += refine_rejected;
  records[idx].spatial_prepared_hits += prepared_hits;
}

void PipelineTelemetryTable::SetCustomNote(const PhysicalPlanNode* node,
                                           std::string note) {
  if (node == nullptr || note.empty()) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu);
  const size_t idx = RegisterLocked(node);
  records[idx].custom_note = std::move(note);
}

void FlushLocalTelemetry(PipelineTelemetryTable* telemetry,
                         const PhysicalPlanNode* source_plan,
                         std::span<const PhysicalPlanNode* const> op_plans,
                         const PhysicalPlanNode* sink_plan,
                         LocalTelemetry* local,
                         bool record_touched_flags) noexcept {
  if (local == nullptr || local->flushed) {
    return;
  }
  local->flushed = true;

  if (telemetry == nullptr) {
    return;
  }

  std::vector<PipelineTelemetryTable::StatDelta> deltas;
  deltas.reserve(2 + local->op_rows.size());

  if (source_plan != nullptr && ((record_touched_flags && local->src_touched) ||
                                 local->src_rows > 0 || local->src_ms > 0.0)) {
    deltas.push_back({source_plan, local->src_rows, local->src_ms});
  }

  for (size_t i = 0; i < local->op_rows.size(); ++i) {
    const PhysicalPlanNode* op_node =
        (i < op_plans.size()) ? op_plans[i] : nullptr;
    const bool touched = record_touched_flags && i < local->op_touched.size() &&
                         local->op_touched[i] != 0;
    if (op_node != nullptr &&
        (touched || local->op_rows[i] > 0 || local->op_ms[i] > 0.0)) {
      deltas.push_back({op_node, local->op_rows[i], local->op_ms[i]});
    }
  }

  if (sink_plan != nullptr &&
      ((record_touched_flags && local->sink_touched) || local->sink_ms > 0.0)) {
    deltas.push_back({sink_plan, /*rows=*/0, local->sink_ms});
  }

  if (!deltas.empty()) {
    telemetry->AddStatsBatch(deltas);
  }
}

}  // namespace rocksql::detail
