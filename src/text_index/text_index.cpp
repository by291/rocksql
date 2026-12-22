// =============================================================================
// text_index/text_index.cpp — Per-Index Multi-Version BM25F/Trigram Runtime
// =============================================================================

#include "text_index/text_index.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

#include "catalog/table_row_codec.hpp"
#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "text_index/bm25_format.hpp"

namespace rocksql {
namespace {

[[nodiscard]] std::vector<LogicalType> ExtractFullSchema(
    const TableCatalogEntry& table) {
  std::vector<LogicalType> schema;
  schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    schema.push_back(col.type);
  }
  return schema;
}

[[nodiscard]] std::vector<uint32_t> ExtractKeyColIndices(
    const IndexCatalogEntry& idx) {
  std::vector<uint32_t> cols;
  cols.reserve(idx.key_columns.size());
  for (const IndexColumnDef& kc : idx.key_columns) {
    cols.push_back(kc.col_idx);
  }
  return cols;
}

[[nodiscard]] std::string FormatWeights(std::span<const float> weights) {
  std::string out;
  for (size_t i = 0; i < weights.size(); ++i) {
    if (i > 0u) {
      out.push_back(',');
    }
    out += fmt::format("{:g}", weights[i]);
  }
  return out;
}

}  // namespace

uint64_t TextIndex::SteadyNowNs() noexcept {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  return (ns > 0) ? static_cast<uint64_t>(ns) : 1u;
}

TextIndex::TextIndex(std::shared_ptr<const TableCatalogEntry> table,
                     IndexCatalogEntry index_entry,
                     std::filesystem::path artifact_dir,
                     RootMemoryPool* memory_pool,
                     std::shared_ptr<const Bm25Segment> initial_segment,
                     uint64_t initial_applied_ts, uint64_t initial_gen,
                     uint64_t initial_tracked_bytes,
                     ChangeStream::Subscription subscription,
                     uint64_t initial_min_visible_snapshot_ts,
                     bool start_evicted,
                     std::shared_ptr<ArtifactIoGate> io_gate)
    : table_id_(index_entry.table_id),
      index_id_(index_entry.index_id),
      artifact_id_(index_entry.SidecarArtifactId()),
      access_method_(index_entry.access_method),
      spec_(index_entry.SpecAs<Bm25IndexSpec>() != nullptr
                ? *index_entry.SpecAs<Bm25IndexSpec>()
                : Bm25IndexSpec{}),
      trigram_spec_(index_entry.SpecAs<TrigramIndexSpec>() != nullptr
                        ? *index_entry.SpecAs<TrigramIndexSpec>()
                        : TrigramIndexSpec{}),
      schema_name_(index_entry.schema_name),
      table_name_(table != nullptr ? table->table_name : std::string{}),
      index_name_(std::move(index_entry.index_name)),
      artifact_dir_(std::move(artifact_dir)),
      memory_pool_(memory_pool),
      io_gate_(std::move(io_gate)),
      visible_ts_(initial_applied_ts),
      durable_applied_ts_(initial_applied_ts),
      active_gen_(initial_gen),
      min_visible_snapshot_ts_(initial_min_visible_snapshot_ts),
      tracked_bytes_(start_evicted ? 0u : initial_tracked_bytes),
      table_(std::move(table)),
      col_indices_(ExtractKeyColIndices(index_entry)),
      full_schema_(table_ != nullptr ? ExtractFullSchema(*table_)
                                     : std::vector<LogicalType>{}),
      segment_(start_evicted ? nullptr : std::move(initial_segment)),
      tracked_segment_bytes_(start_evicted ? 0u : initial_tracked_bytes),
      sub_(std::move(subscription)) {
  residency_gate_.TouchLru(SteadyNowNs());
  if (start_evicted) {
    residency_gate_.InitializeEvicted();
  }
}

TextIndex::~TextIndex() noexcept {
  MarkDroppingAndClose();
}

void TextIndex::ReleaseTrackedBytesLocked(uint64_t bytes) noexcept {
  if (memory_pool_ != nullptr && bytes > 0u) {
    memory_pool_->ReleaseTextIndex(bytes);
  }
  tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                       std::memory_order_relaxed);
}

void TextIndex::EvictSelfUnderLockLocked() noexcept {
  const uint64_t epoch = residency_gate_.current_epoch();
  if (!residency_gate_.TryMarkEvicted(epoch)) {
    return;
  }

  const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
  segment_.reset();
  delta_.Clear();
  tracked_segment_bytes_ = 0u;
  tracked_delta_bytes_ = 0u;
  ReleaseTrackedBytesLocked(total);
}

void TextIndex::NotifyWaiters() noexcept {
  { std::lock_guard<std::mutex> lk(wait_mu_); }
  wait_cv_.notify_all();
}

void TextIndex::AdvanceVisibleTs(uint64_t ts) noexcept {
  uint64_t cur = visible_ts_.load(std::memory_order_acquire);
  while (ts > cur &&
         !visible_ts_.compare_exchange_weak(cur, ts, std::memory_order_release,
                                            std::memory_order_relaxed)) {}
  NotifyWaiters();
}

void TextIndex::AdvanceMinVisibleSnapshotTs(uint64_t ts) noexcept {
  uint64_t cur = min_visible_snapshot_ts_.load(std::memory_order_acquire);
  while (cur < ts &&
         !min_visible_snapshot_ts_.compare_exchange_weak(
             cur, ts, std::memory_order_release, std::memory_order_relaxed)) {}
}

void TextIndex::ClearDeltaForReplay() noexcept {
  std::unique_lock<std::shared_mutex> lk(mu_);
  delta_.Clear();
  if (tracked_delta_bytes_ > 0u) {
    const uint64_t old_delta = tracked_delta_bytes_;
    tracked_delta_bytes_ = 0u;
    ReleaseTrackedBytesLocked(old_delta);
  }
}

void TextIndex::SetTable(std::shared_ptr<const TableCatalogEntry> table) {
  if (table == nullptr) {
    return;
  }

  std::unique_lock<std::shared_mutex> lk(mu_);
  // Enforce monotonic `schema_version` upgrades so a detached cold reload
  // running against an older table snapshot can never regress a newer O(1)
  // `ALTER TABLE` schema back to an older version.
  if (table_ != nullptr && table->schema_version <= table_->schema_version) {
    return;
  }
  for (const IndexCatalogEntry& e : table->indexes) {
    if (e.index_id == index_id_ && e.IsTextInverted() &&
        e.SidecarArtifactId() == artifact_id_) {
      col_indices_ = ExtractKeyColIndices(e);
      break;
    }
  }
  table_ = std::move(table);
  full_schema_ = ExtractFullSchema(*table_);
}

bool TextIndex::SnapshotForSearch(uint64_t read_ts,
                                  const text_query::ParsedBm25Query& query,
                                  bool ordered_by_score,
                                  const TextDeltaPkSet* ryow_superseded_pks,
                                  uint64_t ryow_extra_live_docs,
                                  double ryow_extra_weighted_len,
                                  std::span<const uint64_t> ryow_extra_term_dfs,
                                  TextIndexSearchSnapshot* out) const {
  if (out == nullptr || dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      segment_ == nullptr ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  residency_gate_.TouchLru(SteadyNowNs());

  // Summarize committed delta documents not overridden by caller RYOW.
  TextDeltaStatsSummary delta_summary = delta_.SummarizeVisibleAt(
      read_ts, query.unique_positive_terms, ryow_superseded_pks);

  // Merge delta + RYOW superseded PKs so `ComputeEffectiveStats` subtracts any
  // segment document overridden by either committed delta or uncommitted RYOW.
  TextDeltaPkSet combined_superseded = std::move(delta_summary.superseded_pks);
  if (ryow_superseded_pks != nullptr) {
    for (const std::string& pk : *ryow_superseded_pks) {
      combined_superseded.insert(pk);
    }
  }

  const uint64_t extra_live_docs =
      delta_summary.live_docs + ryow_extra_live_docs;
  const double extra_weighted_len =
      delta_summary.total_weighted_len + ryow_extra_weighted_len;
  std::vector<uint64_t> extra_term_dfs = std::move(delta_summary.term_dfs);
  for (size_t i = 0;
       i < extra_term_dfs.size() && i < ryow_extra_term_dfs.size(); ++i) {
    extra_term_dfs[i] += ryow_extra_term_dfs[i];
  }

  const uint64_t seg_applied =
      durable_applied_ts_.load(std::memory_order_acquire);
  EffectiveBm25Stats stats = segment_->ComputeEffectiveStats(
      read_ts, seg_applied, query.unique_positive_terms, combined_superseded,
      extra_live_docs, extra_weighted_len, extra_term_dfs);

  out->segment = segment_;
  out->stats = std::move(stats);
  out->spec = spec_;
  out->indexed_col_indices = col_indices_;
  out->superseded_pks = std::move(combined_superseded);
  delta_.CollectVisibleMatches(read_ts, query, out->stats, spec_.k1, spec_.b,
                               ordered_by_score, &out->delta_matches,
                               ryow_superseded_pks);
  return true;
}

bool TextIndex::SnapshotForTrigramDnf(
    uint64_t read_ts, const trigram_query::TrigramDnfQuery& query,
    const TextDeltaPkSet* ryow_superseded_pks,
    TrigramIndexSearchSnapshot* out) const {
  if (out == nullptr || !IsTrigram() ||
      dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      segment_ == nullptr || col_indices_.empty() ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  residency_gate_.TouchLru(SteadyNowNs());

  out->segment = segment_;
  out->spec = trigram_spec_;
  out->indexed_col_idx = col_indices_[0];
  delta_.CollectVisibleTrigramDnfMatches(read_ts, query, &out->delta_matches,
                                         &out->superseded_pks,
                                         ryow_superseded_pks);
  if (ryow_superseded_pks != nullptr) {
    for (const std::string& pk : *ryow_superseded_pks) {
      out->superseded_pks.insert(pk);
    }
  }
  return true;
}

bool TextIndex::SnapshotForTrigramSimilarity(
    uint64_t read_ts, std::span<const std::string> query_grams, double min_sim,
    bool threshold_inclusive, bool ordered,
    const TextDeltaPkSet* ryow_superseded_pks,
    TrigramIndexSearchSnapshot* out) const {
  if (out == nullptr || !IsTrigram() ||
      dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY ||
      segment_ == nullptr || col_indices_.empty() ||
      read_ts < min_visible_snapshot_ts_.load(std::memory_order_acquire)) {
    return false;
  }

  residency_gate_.TouchLru(SteadyNowNs());

  out->segment = segment_;
  out->spec = trigram_spec_;
  out->indexed_col_idx = col_indices_[0];
  delta_.CollectVisibleTrigramSimilarityMatches(
      read_ts, query_grams, min_sim, threshold_inclusive, ordered,
      &out->delta_matches, &out->superseded_pks, ryow_superseded_pks);
  if (ryow_superseded_pks != nullptr) {
    for (const std::string& pk : *ryow_superseded_pks) {
      out->superseded_pks.insert(pk);
    }
  }
  return true;
}

Result<bool> TextIndex::WaitForVisibleTs(uint64_t target_ts,
                                         uint64_t timeout_ms,
                                         const SessionActivity* activity,
                                         const std::atomic<bool>* cancel_flag) {
  auto check_cancelled = [&]() -> Status {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to user request");
    }
    if (activity != nullptr) {
      return activity->CheckCancelled();
    }
    return Status::Ok();
  };

  if (Status st = check_cancelled(); !st.ok()) {
    return st;
  }

  auto check_ready = [&]() -> std::optional<bool> {
    if (dropping_.load(std::memory_order_acquire)) {
      return false;
    }
    const SidecarResidencyState st = residency_gate_.state();
    if (st == SidecarResidencyState::READY &&
        visible_ts_.load(std::memory_order_acquire) >= target_ts) {
      return true;
    }
    if (st != SidecarResidencyState::READY &&
        st != SidecarResidencyState::RELOADING) {
      return false;
    }
    return std::nullopt;
  };

  if (const auto immediate = check_ready(); immediate.has_value()) {
    return *immediate;
  }
  if (timeout_ms == 0u) {
    return false;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  ScopedBlockingWait blocking_guard;

  std::unique_lock<std::mutex> lk(wait_mu_);
  for (;;) {
    // Poll cancellation strictly outside `wait_mu_` so user callbacks never
    // run under leaf mutexes.
    lk.unlock();
    if (Status st = check_cancelled(); !st.ok()) {
      return st;
    }
    lk.lock();

    if (const auto done = check_ready(); done.has_value()) {
      return *done;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      return false;
    }
    const auto slice = std::min(deadline, now + std::chrono::milliseconds(10));
    wait_cv_.wait_until(lk, slice);
  }
}

Status TextIndex::ApplySingleEvent(const ChangeEvent& ev,
                                   const StorageAccess* storage) {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }

  if (ev.op == ChangeOp::TRUNCATE) {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    const uint64_t old_delta = tracked_delta_bytes_;
    delta_.Clear();
    tracked_delta_bytes_ = 0u;
    ReleaseTrackedBytesLocked(old_delta);
    return Status::Ok();
  }

  if (ev.op == ChangeOp::DELETE) {
    bool evicted = false;
    {
      std::unique_lock<std::shared_mutex> lk(mu_);
      if (dropping_.load(std::memory_order_acquire) ||
          residency_gate_.state() != SidecarResidencyState::READY) {
        return Status::Ok();
      }
      delta_.ApplyDelete(ev.logical_pk, ev.commit_ts);
      const uint64_t new_delta_bytes = delta_.EstimatedMemoryBytes();
      if (new_delta_bytes > tracked_delta_bytes_) {
        const uint64_t diff = new_delta_bytes - tracked_delta_bytes_;
        if (memory_pool_ == nullptr || memory_pool_->ReserveTextIndex(diff)) {
          tracked_delta_bytes_ = new_delta_bytes;
          tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                               std::memory_order_relaxed);
        } else {
          EvictSelfUnderLockLocked();
          evicted = true;
        }
      }
    }
    if (evicted) {
      NotifyWaiters();
    }
    return Status::Ok();
  }

  // Decode strictly the indexed TEXT columns from `ev.row_payload` (schema-
  // evolution safe via `DecodeTableRow`).
  std::shared_ptr<const TableCatalogEntry> tbl;
  std::vector<LogicalType> schema_copy;
  std::vector<uint32_t> col_indices_copy;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    tbl = table_;
    schema_copy = full_schema_;
    col_indices_copy = col_indices_;
  }
  if (tbl == nullptr || col_indices_copy.empty()) {
    return Status::Ok();
  }
  for (uint32_t cidx : col_indices_copy) {
    if (cidx >= tbl->columns.size()) {
      return Status::Ok();
    }
  }

  std::optional<SnapshotToastResolver> snap_resolver;
  const ToastResolver* resolver_ptr = nullptr;
  if (storage != nullptr) {
    snap_resolver.emplace(storage,
                          std::max(ev.commit_ts, storage->FullHistoryTsLow()),
                          kOlapScanReadOptions);
    resolver_ptr = &(*snap_resolver);
  }
  auto row_res = DecodeTableRow(*tbl, ev.row_payload, schema_copy,
                                col_indices_copy, resolver_ptr);
  if (!row_res.ok()) {
    return row_res.status();
  }

  std::vector<std::optional<std::string_view>> fields;
  fields.reserve(col_indices_copy.size());
  for (size_t i = 0; i < col_indices_copy.size(); ++i) {
    const Value& cell = row_res.value()[i];
    if (cell.IsNull() || cell.Type().id != TypeId::TEXT) {
      fields.emplace_back(std::nullopt);
    } else {
      fields.emplace_back(cell.GetText());
    }
  }

  text_query::TokenizedDocument tok_doc =
      IsTrigram() ? trigram_query::ExtractTrigramDocument(
                        fields.empty() ? std::nullopt : fields[0],
                        trigram_spec_.gram_size, trigram_spec_.cjk_bigram)
                  : text_query::TokenizeDocumentFields(
                        fields, spec_.field_weights, spec_.tokenizer);

  bool evicted = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }
    delta_.ApplyPut(ev.logical_pk, ev.commit_ts, std::move(tok_doc));

    const uint64_t new_delta_bytes = delta_.EstimatedMemoryBytes();
    if (new_delta_bytes > tracked_delta_bytes_) {
      const uint64_t diff = new_delta_bytes - tracked_delta_bytes_;
      if (memory_pool_ == nullptr || memory_pool_->ReserveTextIndex(diff)) {
        tracked_delta_bytes_ = new_delta_bytes;
        tracked_bytes_.store(tracked_segment_bytes_ + tracked_delta_bytes_,
                             std::memory_order_relaxed);
      } else {
        RSQL_LOG(OPS, WARN, "text_index_evicted_on_delta_cap",
                 KV("index_id", index_id_), KV("artifact_id", artifact_id_),
                 KV("delta_bytes", new_delta_bytes));
        EvictSelfUnderLockLocked();
        evicted = true;
      }
    }
  }
  if (evicted) {
    NotifyWaiters();
  }

  return Status::Ok();
}

bool TextIndex::NeedsCompaction(size_t delta_merge_threshold,
                                double delete_ratio_threshold) const {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return false;
  }

  std::shared_lock<std::shared_mutex> lk(mu_);
  if (segment_ == nullptr) {
    return false;
  }
  if (delta_.VersionCount() >= delta_merge_threshold) {
    return true;
  }

  const uint64_t total_docs = segment_->num_docs();
  if (total_docs > 0u) {
    const double del_ratio = static_cast<double>(segment_->deleted_docs()) /
                             static_cast<double>(total_docs);
    if (del_ratio >= delete_ratio_threshold) {
      return true;
    }
  }
  return false;
}

Status TextIndex::CompactAndCheckpoint(uint64_t safe_gc_ts, bool force) {
  if (dropping_.load(std::memory_order_acquire) ||
      residency_gate_.state() != SidecarResidencyState::READY) {
    return Status::Ok();
  }

  // Phase 1: Snapshot immutable base segment and copy delta versions up to
  // `compact_ts` under shared lock so concurrent searches and delta appends
  // never stall during compaction or disk I/O.
  std::shared_ptr<const Bm25Segment> base_seg;
  TextDeltaStore delta_snapshot;
  uint64_t compact_ts = 0;
  uint64_t old_gen = 0;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY ||
        segment_ == nullptr) {
      return Status::Ok();
    }
    compact_ts = visible_ts_.load(std::memory_order_acquire);
    const uint64_t cur_applied =
        durable_applied_ts_.load(std::memory_order_acquire);
    if (!force && delta_.Empty() && compact_ts <= cur_applied &&
        segment_->deleted_docs() == 0u) {
      return Status::Ok();
    }
    base_seg = segment_;
    old_gen = active_gen_.load(std::memory_order_acquire);
    for (const auto& [pk, chain] : delta_.chains()) {
      for (const TextDeltaVersion& ver : chain) {
        if (ver.commit_ts <= compact_ts) {
          if (ver.is_delete) {
            delta_snapshot.ApplyDelete(pk, ver.commit_ts);
          } else {
            delta_snapshot.ApplyPut(pk, ver.commit_ts, ver.doc);
          }
        }
      }
    }
  }

  // Phase 2: Off-lock zero-retokenization compaction folding `delta_snapshot`.
  auto compacted_res =
      base_seg->Compact(safe_gc_ts, &delta_snapshot, compact_ts);
  if (!compacted_res.ok()) {
    return compacted_res.status();
  }
  Bm25Segment new_seg = std::move(compacted_res).value();

  // Phase 3: Guard all disk writes and old-generation unlinks with
  // `ArtifactIoGate` so deferred reclamation can never race and leave an
  // orphaned artifact directory behind.
  ArtifactIoGate::ScopedWriteGuard io_guard;
  if (io_gate_ != nullptr) {
    io_guard = io_gate_->TryBeginWrite(artifact_id_);
    if (!io_guard || dropping_.load(std::memory_order_acquire)) {
      return Status::Ok();
    }
  }

  const uint64_t next_gen = old_gen + 1u;
  const auto new_seg_path =
      bm25_format::SegmentFilePath(artifact_dir_, next_gen);
  if (Status st = bm25_format::SaveSegmentToFile(new_seg_path, new_seg,
                                                 artifact_id_, compact_ts);
      !st.ok()) {
    return st;
  }

  TextIndexManifest manifest;
  manifest.artifact_id = artifact_id_;
  manifest.active_gen = next_gen;
  manifest.applied_ts = compact_ts;
  manifest.min_visible_snapshot_ts =
      min_visible_snapshot_ts_.load(std::memory_order_acquire);
  if (IsTrigram()) {
    manifest.index_mode = TextIndexMode::TRIGRAM;
    manifest.gram_size = trigram_spec_.gram_size;
    manifest.cjk_bigram = trigram_spec_.cjk_bigram;
    manifest.tokenizer = TextTokenizerKind::STANDARD;
    manifest.num_fields = 1u;
    manifest.k1 = 0.0f;
    manifest.b = 0.0f;
  } else {
    manifest.index_mode = TextIndexMode::BM25;
    manifest.tokenizer = spec_.tokenizer;
    manifest.num_fields = static_cast<uint8_t>(spec_.field_weights.size());
    manifest.k1 = spec_.k1;
    manifest.b = spec_.b;
  }
  if (Status st = bm25_format::SaveManifest(artifact_dir_, manifest);
      !st.ok()) {
    std::error_code ec;
    std::filesystem::remove(new_seg_path, ec);
    return st;
  }

  // Phase 4: Prune the already-checkpointed delta entries (`<= compact_ts`)
  // BEFORE checking net memory delta so compactions that fold a large delta
  // into a smaller combined total never spuriously evict under a tight budget.
  const uint64_t new_seg_bytes = new_seg.EstimatedMemoryBytes();
  auto new_seg_ptr = std::make_shared<const Bm25Segment>(std::move(new_seg));

  bool evicted_for_budget = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        residency_gate_.state() != SidecarResidencyState::READY) {
      return Status::Ok();
    }

    delta_.PruneAtOrBelow(compact_ts);
    const uint64_t remaining_delta_bytes = delta_.EstimatedMemoryBytes();
    const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
    const uint64_t new_total = new_seg_bytes + remaining_delta_bytes;

    if (new_total > old_total && memory_pool_ != nullptr) {
      if (!memory_pool_->ReserveTextIndex(new_total - old_total)) {
        evicted_for_budget = true;
      }
    } else if (new_total < old_total) {
      ReleaseTrackedBytesLocked(old_total - new_total);
    }

    durable_applied_ts_.store(compact_ts, std::memory_order_release);
    active_gen_.store(next_gen, std::memory_order_release);

    if (evicted_for_budget) {
      EvictSelfUnderLockLocked();
    } else {
      segment_ = std::move(new_seg_ptr);
      tracked_segment_bytes_ = new_seg_bytes;
      tracked_delta_bytes_ = remaining_delta_bytes;
      tracked_bytes_.store(new_total, std::memory_order_relaxed);
      compaction_count_.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  if (evicted_for_budget) {
    NotifyWaiters();
  }

  // Phase 5: Unlink superseded `seg_<old_gen>.bm25` strictly after
  // `manifest.bin` is durably fsynced and while `io_guard` remains active.
  if (old_gen > 0u) {
    std::error_code ec;
    std::filesystem::remove(
        bm25_format::SegmentFilePath(artifact_dir_, old_gen), ec);
  }
  return Status::Ok();
}

bool TextIndex::TryEvictFromMemory(uint64_t expected_epoch) noexcept {
  bool evicted = false;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire)) {
      return false;
    }
    if (!residency_gate_.TryMarkEvicted(expected_epoch)) {
      return false;
    }

    const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_.reset();
    delta_.Clear();
    tracked_segment_bytes_ = 0u;
    tracked_delta_bytes_ = 0u;
    ReleaseTrackedBytesLocked(total);
    evicted = true;
  }

  if (evicted) {
    NotifyWaiters();
  }
  return evicted;
}

void TextIndex::MarkDroppingAndClose() noexcept {
  dropping_.store(true, std::memory_order_release);
  residency_gate_.MarkFailed("index dropped");

  // Strict lock ordering: `sync_mu_` -> `mu_`, matching
  // `InstallReloadedSegment`.
  {
    std::lock_guard<std::mutex> slk(sync_mu_);
    sub_.Close();
    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_.reset();
    delta_.Clear();
    tracked_segment_bytes_ = 0u;
    tracked_delta_bytes_ = 0u;
    ReleaseTrackedBytesLocked(total);
  }
  NotifyWaiters();
}

bool TextIndex::TryBeginReload(uint64_t* reload_epoch_out) noexcept {
  if (dropping_.load(std::memory_order_acquire)) {
    return false;
  }
  return residency_gate_.TryBeginReload(SteadyNowNs(), reload_epoch_out);
}

void TextIndex::AbortReloadToEvicted(uint64_t reload_epoch, uint64_t backoff_ns,
                                     std::string err) noexcept {
  residency_gate_.AbortReloadToEvicted(reload_epoch, SteadyNowNs(), backoff_ns,
                                       std::move(err));
  NotifyWaiters();
}

bool TextIndex::TryBeginResync(uint64_t* resync_epoch_out) noexcept {
  if (dropping_.load(std::memory_order_acquire)) {
    return false;
  }
  if (!residency_gate_.TryBeginResync(resync_epoch_out)) {
    return false;
  }
  NotifyWaiters();
  return true;
}

void TextIndex::AbortResyncToEvicted(uint64_t resync_epoch) noexcept {
  // Caller holds `sync_mu_`, preserving lock ordering `sync_mu_ -> mu_`.
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    residency_gate_.AbortResyncToEvicted(resync_epoch);
    if (residency_gate_.state() == SidecarResidencyState::EVICTED) {
      sub_.Close();
      const uint64_t total = tracked_segment_bytes_ + tracked_delta_bytes_;
      segment_.reset();
      delta_.Clear();
      tracked_segment_bytes_ = 0u;
      tracked_delta_bytes_ = 0u;
      ReleaseTrackedBytesLocked(total);
    }
  }
  NotifyWaiters();
}

bool TextIndex::InstallReloadedSegment(
    uint64_t reload_epoch, std::shared_ptr<const Bm25Segment> new_segment,
    TextDeltaStore new_delta, uint64_t new_applied_ts, uint64_t new_visible_ts,
    uint64_t new_gen, uint64_t new_segment_bytes, uint64_t new_delta_bytes,
    ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts) {
  // Strict lock ordering: `sync_mu_` -> `mu_`, matching `MarkDroppingAndClose`.
  std::lock_guard<std::mutex> slk(sync_mu_);
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        !residency_gate_.CompleteReload(reload_epoch)) {
      new_sub.Close();
      const uint64_t total_new = new_segment_bytes + new_delta_bytes;
      if (memory_pool_ != nullptr && total_new > 0u) {
        memory_pool_->ReleaseTextIndex(total_new);
      }
      return false;
    }

    sub_.Close();
    sub_ = std::move(new_sub);

    const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_ = std::move(new_segment);
    delta_ = std::move(new_delta);
    tracked_segment_bytes_ = new_segment_bytes;
    tracked_delta_bytes_ = new_delta_bytes;
    ReleaseTrackedBytesLocked(old_total);

    const uint64_t eff_vis = std::max(new_applied_ts, new_visible_ts);
    durable_applied_ts_.store(new_applied_ts, std::memory_order_release);
    visible_ts_.store(eff_vis, std::memory_order_release);
    active_gen_.store(new_gen, std::memory_order_release);

    uint64_t cur_min = min_visible_snapshot_ts_.load(std::memory_order_acquire);
    while (cur_min < new_min_visible_snapshot_ts &&
           !min_visible_snapshot_ts_.compare_exchange_weak(
               cur_min, new_min_visible_snapshot_ts, std::memory_order_release,
               std::memory_order_relaxed)) {}

    residency_gate_.TouchLru(SteadyNowNs());
  }
  NotifyWaiters();
  return true;
}

bool TextIndex::InstallResyncedSegment(
    uint64_t resync_epoch, std::shared_ptr<const Bm25Segment> new_segment,
    uint64_t new_applied_ts, uint64_t new_gen, uint64_t new_tracked_bytes,
    ChangeStream::Subscription new_sub, uint64_t new_min_visible_snapshot_ts) {
  // Caller holds `sync_mu_`, preserving lock ordering `sync_mu_ -> mu_`.
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dropping_.load(std::memory_order_acquire) ||
        !residency_gate_.CompleteResync(resync_epoch)) {
      new_sub.Close();
      if (memory_pool_ != nullptr && new_tracked_bytes > 0u) {
        memory_pool_->ReleaseTextIndex(new_tracked_bytes);
      }
      return false;
    }

    sub_.Close();
    sub_ = std::move(new_sub);

    const uint64_t old_total = tracked_segment_bytes_ + tracked_delta_bytes_;
    segment_ = std::move(new_segment);
    delta_.Clear();
    tracked_segment_bytes_ = new_tracked_bytes;
    tracked_delta_bytes_ = 0u;
    ReleaseTrackedBytesLocked(old_total);

    durable_applied_ts_.store(new_applied_ts, std::memory_order_release);
    visible_ts_.store(new_applied_ts, std::memory_order_release);
    active_gen_.store(new_gen, std::memory_order_release);

    uint64_t cur_min = min_visible_snapshot_ts_.load(std::memory_order_acquire);
    while (cur_min < new_min_visible_snapshot_ts &&
           !min_visible_snapshot_ts_.compare_exchange_weak(
               cur_min, new_min_visible_snapshot_ts, std::memory_order_release,
               std::memory_order_relaxed)) {}

    residency_gate_.TouchLru(SteadyNowNs());
  }
  NotifyWaiters();
  return true;
}

TextIndexTelemetryRow TextIndex::GetTelemetryRow(
    uint64_t current_global_ts) const {
  TextIndexTelemetryRow row;
  row.table_id = table_id_;
  row.index_id = index_id_;
  row.schema_name = schema_name_;
  row.table_name = table_name_;
  row.index_name = index_name_;
  row.artifact_id = artifact_id_;
  if (IsTrigram()) {
    row.access_method = "trigram";
    row.tokenizer =
        (trigram_spec_.gram_size == 2u)
            ? "trigram(2)"
            : (trigram_spec_.cjk_bigram ? "trigram(3,cjk)" : "trigram(3)");
    row.k1 = 0.0f;
    row.b = 0.0f;
    row.weights.clear();
  } else {
    row.access_method = "bm25";
    row.tokenizer = std::string(TextTokenizerName(spec_.tokenizer));
    row.k1 = spec_.k1;
    row.b = spec_.b;
    row.weights = FormatWeights(spec_.field_weights);
  }
  row.compaction_count = compaction_count_.load(std::memory_order_relaxed);

  // Sample state, timestamps, segment counts, and tracked bytes together under
  // `mu_` (strictly following lock order `mu_ -> residency_gate_.mu_`).
  std::shared_lock<std::shared_mutex> lk(mu_);
  row.state =
      dropping_.load(std::memory_order_acquire)
          ? std::string("DROPPING")
          : std::string(SidecarResidencyStateName(residency_gate_.state()));
  row.applied_ts = durable_applied_ts_.load(std::memory_order_acquire);
  row.visible_ts = visible_ts_.load(std::memory_order_acquire);
  row.lag_ts = (current_global_ts > row.visible_ts)
                   ? (current_global_ts - row.visible_ts)
                   : 0u;
  row.reload_count = residency_gate_.reload_count();
  if (segment_ != nullptr) {
    row.live_docs = segment_->live_docs();
    row.deleted_docs = segment_->deleted_docs();
    row.num_terms = segment_->num_terms();
  }
  row.delta_docs = delta_.VersionCount();
  row.segment_bytes = tracked_segment_bytes_ + tracked_delta_bytes_;
  return row;
}

}  // namespace rocksql
