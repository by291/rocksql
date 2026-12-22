// =============================================================================
// text_index/text_index_manager.cpp — Per-Database BM25/Trigram Index Manager
// =============================================================================

#include "text_index/text_index_manager.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/table_row_codec.hpp"
#include "common/obs/logging.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sidecar_residency.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "text_index/bm25_format.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

[[nodiscard]] std::vector<uint32_t> ExtractKeyColIndices(
    const IndexCatalogEntry& idx) {
  std::vector<uint32_t> cols;
  cols.reserve(idx.key_columns.size());
  for (const IndexColumnDef& kc : idx.key_columns) {
    cols.push_back(kc.col_idx);
  }
  return cols;
}

[[nodiscard]] bool ValidateTextIndexColumns(const TableCatalogEntry& table,
                                            const IndexCatalogEntry& idx) {
  if (const Bm25IndexSpec* bm25 = idx.SpecAs<Bm25IndexSpec>();
      bm25 != nullptr) {
    if (idx.key_columns.empty() || idx.key_columns.size() > 8u ||
        bm25->field_weights.size() != idx.key_columns.size()) {
      return false;
    }
  } else if (const TrigramIndexSpec* trigram = idx.SpecAs<TrigramIndexSpec>();
             trigram != nullptr) {
    if (idx.key_columns.size() != 1u ||
        (trigram->gram_size != 2u && trigram->gram_size != 3u) ||
        (trigram->gram_size == 2u && trigram->cjk_bigram)) {
      return false;
    }
  } else {
    return false;
  }

  for (const IndexColumnDef& kc : idx.key_columns) {
    if (kc.col_idx >= table.columns.size() ||
        table.columns[kc.col_idx].type.id != TypeId::TEXT) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] TextIndexManifest MakeManifestForEntry(
    const IndexCatalogEntry& entry, uint64_t active_gen, uint64_t applied_ts,
    uint64_t min_vis_ts) {
  TextIndexManifest man;
  man.artifact_id = entry.SidecarArtifactId();
  man.active_gen = active_gen;
  man.applied_ts = applied_ts;
  man.min_visible_snapshot_ts = min_vis_ts;
  if (const TrigramIndexSpec* trigram = entry.SpecAs<TrigramIndexSpec>();
      trigram != nullptr) {
    man.index_mode = TextIndexMode::TRIGRAM;
    man.gram_size = trigram->gram_size;
    man.cjk_bigram = trigram->cjk_bigram;
    man.tokenizer = TextTokenizerKind::STANDARD;
    man.num_fields = 1u;
    man.k1 = 0.0f;
    man.b = 0.0f;
  } else {
    const Bm25IndexSpec& spec = *entry.SpecAs<Bm25IndexSpec>();
    man.index_mode = TextIndexMode::BM25;
    man.tokenizer = spec.tokenizer;
    man.num_fields = static_cast<uint8_t>(spec.field_weights.size());
    man.k1 = spec.k1;
    man.b = spec.b;
  }
  return man;
}

[[nodiscard]] bool ManifestMatchesEntry(
    const TextIndexManifest& man, const IndexCatalogEntry& entry) noexcept {
  if (man.artifact_id != entry.SidecarArtifactId() || man.active_gen == 0u) {
    return false;
  }
  if (const TrigramIndexSpec* trigram = entry.SpecAs<TrigramIndexSpec>();
      trigram != nullptr) {
    return man.index_mode == TextIndexMode::TRIGRAM && man.num_fields == 1u &&
           man.gram_size == trigram->gram_size &&
           man.cjk_bigram == trigram->cjk_bigram;
  }
  const Bm25IndexSpec& spec = *entry.SpecAs<Bm25IndexSpec>();
  return man.index_mode == TextIndexMode::BM25 &&
         man.tokenizer == spec.tokenizer &&
         man.num_fields == static_cast<uint8_t>(spec.field_weights.size()) &&
         std::fabs(man.k1 - spec.k1) < 1e-6f &&
         std::fabs(man.b - spec.b) < 1e-6f;
}

[[nodiscard]] bool SegmentMatchesEntry(
    const Bm25Segment& seg, const IndexCatalogEntry& entry) noexcept {
  if (const TrigramIndexSpec* trigram = entry.SpecAs<TrigramIndexSpec>();
      trigram != nullptr) {
    return seg.index_mode() == TextIndexMode::TRIGRAM &&
           seg.gram_size() == trigram->gram_size &&
           seg.cjk_bigram() == trigram->cjk_bigram;
  }
  const Bm25IndexSpec& spec = *entry.SpecAs<Bm25IndexSpec>();
  return seg.index_mode() == TextIndexMode::BM25 &&
         seg.field_weights() == spec.field_weights;
}

[[nodiscard]] Bm25SegmentBuilder MakeBuilderForEntry(
    const IndexCatalogEntry& entry) {
  if (const TrigramIndexSpec* trigram = entry.SpecAs<TrigramIndexSpec>();
      trigram != nullptr) {
    return Bm25SegmentBuilder(TextTokenizerKind::STANDARD, /*k1=*/0.0f,
                              /*b=*/0.0f, std::vector<float>{1.0f},
                              TextIndexMode::TRIGRAM, trigram->gram_size,
                              trigram->cjk_bigram);
  }
  const Bm25IndexSpec& spec = *entry.SpecAs<Bm25IndexSpec>();
  return Bm25SegmentBuilder(spec.tokenizer, spec.k1, spec.b,
                            spec.field_weights);
}

[[nodiscard]] text_query::TokenizedDocument TokenizeFieldsForEntry(
    std::span<const std::optional<std::string_view>> fields,
    const IndexCatalogEntry& entry) {
  if (const TrigramIndexSpec* trigram = entry.SpecAs<TrigramIndexSpec>();
      trigram != nullptr) {
    return trigram_query::ExtractTrigramDocument(
        fields.empty() ? std::nullopt : fields[0], trigram->gram_size,
        trigram->cjk_bigram);
  }
  const Bm25IndexSpec& spec = *entry.SpecAs<Bm25IndexSpec>();
  return text_query::TokenizeDocumentFields(fields, spec.field_weights,
                                            spec.tokenizer);
}

[[nodiscard]] Status SaveSegmentAndManifest(const std::filesystem::path& dir,
                                            const IndexCatalogEntry& entry,
                                            uint64_t gen, uint64_t applied_ts,
                                            uint64_t min_vis_ts,
                                            const Bm25Segment& seg) {
  const auto spath = bm25_format::SegmentFilePath(dir, gen);
  if (Status st = bm25_format::SaveSegmentToFile(
          spath, seg, entry.SidecarArtifactId(), applied_ts);
      !st.ok()) {
    return st;
  }

  const TextIndexManifest man =
      MakeManifestForEntry(entry, gen, applied_ts, min_vis_ts);
  if (Status st = bm25_format::SaveManifest(dir, man); !st.ok()) {
    std::error_code rm_ec;
    std::filesystem::remove(spath, rm_ec);
    return st;
  }
  return Status::Ok();
}

void RemoveSegmentFileQuietly(const std::filesystem::path& dir,
                              uint64_t gen) noexcept {
  if (gen > 0u) {
    std::error_code rm_ec;
    std::filesystem::remove(bm25_format::SegmentFilePath(dir, gen), rm_ec);
  }
}

}  // namespace

// =============================================================================
// Construction & Destruction
// =============================================================================

TextIndexManager::TextIndexManager(StorageAccess* storage, TxnManager* txn_mgr,
                                   Catalog* catalog,
                                   RootMemoryPool* memory_pool,
                                   CooperativeScheduler* scheduler,
                                   TextIndexManagerConfig config)
    : Base(storage, txn_mgr, catalog, memory_pool, scheduler),
      config_(config) {}

TextIndexManager::~TextIndexManager() noexcept {
  // Drain background tasks before `config_` tears down.
  Stop();
}

// =============================================================================
// CRTP Entry Validation & Simple Domain Hooks
// =============================================================================

bool TextIndexManager::MatchesIndexEntry(
    const IndexCatalogEntry& entry) const noexcept {
  return entry.IsTextInverted();
}

bool TextIndexManager::IsValidIndexEntry(
    const TableCatalogEntry& table,
    const IndexCatalogEntry& entry) const noexcept {
  return ValidateTextIndexColumns(table, entry);
}

Status TextIndexManager::DoApplyEvent(const std::shared_ptr<TextIndex>& idx,
                                      const ChangeEvent& ev) {
  return idx->ApplySingleEvent(ev, storage_);
}

void TextIndexManager::DoRefreshTableSchema(
    const std::shared_ptr<TextIndex>& idx,
    std::shared_ptr<const TableCatalogEntry> latest_table) {
  if (idx != nullptr && latest_table != nullptr) {
    idx->SetTable(std::move(latest_table));
  }
}

bool TextIndexManager::DoShouldCompactEligible(
    const std::shared_ptr<TextIndex>& idx, uint64_t /*safe_gc_ts*/) const {
  return idx->NeedsCompaction(config_.delta_merge_threshold,
                              config_.compaction_delete_ratio_threshold);
}

void TextIndexManager::DoMaybeScheduleCompaction(
    const std::shared_ptr<TextIndex>& idx) {
  if (idx->NeedsCompaction(config_.delta_merge_threshold,
                           config_.compaction_delete_ratio_threshold)) {
    const uint64_t safe_gc_ts =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    (void)CompactEligible(safe_gc_ts, /*schedule_async=*/true);
  }
}

Status TextIndexManager::DoCompactOne(const std::shared_ptr<TextIndex>& idx,
                                      uint64_t safe_gc_ts, bool force) {
  // `TextIndex::CompactAndCheckpoint` acquires `artifact_io_gate_` strictly in
  // Phase 3 around segment/manifest disk writes (not during CPU compaction).
  return idx->CompactAndCheckpoint(safe_gc_ts, force);
}

std::vector<TextIndexTelemetryRow> TextIndexManager::GetTelemetryRows() const {
  return CollectTelemetryRows<TextIndexTelemetryRow>(
      [](const TextIndex& idx, uint64_t cur_ts) {
        return idx.GetTelemetryRow(cur_ts);
      });
}

// =============================================================================
// Snapshot Building & Delta Tail Replay
// =============================================================================

Result<Bm25Segment> TextIndexManager::BuildSegmentFromSnapshot(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
    uint64_t snapshot_ts, const std::function<Status()>& cancel_check) const {
  if (storage_ == nullptr || !ValidateTextIndexColumns(table, index_entry)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TextIndexManager::BuildSegmentFromSnapshot invalid arguments");
  }

  const std::vector<uint32_t> proj = ExtractKeyColIndices(index_entry);
  const uint32_t sid = table.effective_storage_id_for_read_ts(snapshot_ts);
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  std::vector<LogicalType> full_schema;
  full_schema.reserve(table.columns.size());
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }

  Bm25SegmentBuilder builder = MakeBuilderForEntry(index_entry);
  auto iter = storage_->NewStorageIterator(prefix, snapshot_ts, prefix,
                                           prefix_end, kOlapScanReadOptions);
  if (iter == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TextIndexManager: null StorageIterator");
  }

  SnapshotToastResolver toast_resolver(storage_, snapshot_ts,
                                       kOlapScanReadOptions);
  std::vector<std::optional<std::string_view>> fields;
  fields.reserve(proj.size());
  uint64_t scanned = 0;

  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    if ((++scanned & 0xFFu) == 0u) {
      if (cancel_check) {
        if (Status st = cancel_check(); !st.ok()) {
          return st;
        }
      }
      if (scheduler_ != nullptr &&
          scheduler_->ShouldYieldFast(WorkloadTier::L2_OLAP)) {
        scheduler_->YieldIfHigherPriorityWaiting(WorkloadTier::L2_OLAP);
      }
    }

    const std::string_view logical_key = iter->Key();
    if (logical_key.size() < 6u) {
      continue;
    }

    auto row_res = DecodeTableRow(table, iter->Value(), full_schema, proj,
                                  &toast_resolver);
    if (!row_res.ok()) {
      return row_res.status();
    }

    fields.clear();
    for (size_t i = 0; i < proj.size(); ++i) {
      const Value& cell = row_res.value()[i];
      if (cell.IsNull() || cell.Type().id != TypeId::TEXT) {
        fields.emplace_back(std::nullopt);
      } else {
        fields.emplace_back(cell.GetText());
      }
    }

    text_query::TokenizedDocument doc =
        TokenizeFieldsForEntry(fields, index_entry);
    if (doc.is_all_null) {
      continue;
    }

    const std::string_view logical_pk = logical_key.substr(6u);
    builder.AddDocument(logical_pk, doc, iter->Timestamp());
  }

  if (Status st = iter->status(); !st.ok()) {
    return st;
  }
  return builder.Build();
}

Status TextIndexManager::ReplayDeltaTailIntoIndex(
    const std::shared_ptr<TextIndex>& idx,
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t min_ts,
    uint64_t max_ts) const {
  if (min_ts > max_ts || storage_ == nullptr || idx == nullptr ||
      table == nullptr) {
    return Status::Ok();
  }

  const uint32_t sid = table->effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if (logical_key.size() < 6u) {
          return Status::Ok();
        }
        ChangeEvent ev;
        ev.table_id = table->table_id;
        ev.commit_ts = commit_ts;
        ev.op = is_delete ? ChangeOp::DELETE : ChangeOp::PUT;
        ev.logical_pk.assign(logical_key.data() + 6, logical_key.size() - 6);
        if (!is_delete) {
          ev.row_payload.assign(value.data(), value.size());
        }
        return idx->ApplySingleEvent(ev, storage_);
      });
}

Status TextIndexManager::ReplayDeltaTailIntoDeltaStore(
    const std::shared_ptr<TextIndex>& idx,
    const std::shared_ptr<const TableCatalogEntry>& table,
    std::span<const uint32_t> col_indices, uint64_t min_ts, uint64_t max_ts,
    TextDeltaStore* out_delta) const {
  if (min_ts > max_ts || storage_ == nullptr || out_delta == nullptr ||
      table == nullptr || col_indices.empty()) {
    return Status::Ok();
  }

  const uint32_t sid = table->effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  std::vector<LogicalType> full_schema;
  full_schema.reserve(table->columns.size());
  for (const ColumnDef& col : table->columns) {
    full_schema.push_back(col.type);
  }
  const bool is_trigram = idx->IsTrigram();
  const Bm25IndexSpec& bm25_spec = idx->bm25_spec();
  const TrigramIndexSpec& trigram_spec = idx->trigram_spec();
  std::vector<std::optional<std::string_view>> fields;
  fields.reserve(col_indices.size());
  uint64_t scanned = 0;

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if ((++scanned & 0xFFu) == 0u) {
          if (sync_driver_.IsStopped() || idx->is_dropping() ||
              idx->state() != SidecarResidencyState::RELOADING) {
            return Status::Error(SqlState::QUERY_CANCELED,
                                 "text index reload aborted");
          }
        }
        if (logical_key.size() < 6u) {
          return Status::Ok();
        }
        const std::string_view pk = logical_key.substr(6u);
        if (is_delete) {
          out_delta->ApplyDelete(pk, commit_ts);
          return Status::Ok();
        }

        SnapshotToastResolver toast_resolver(
            storage_, std::max(commit_ts, storage_->FullHistoryTsLow()),
            kOlapScanReadOptions);
        auto row_res = DecodeTableRow(*table, value, full_schema, col_indices,
                                      &toast_resolver);
        if (!row_res.ok()) {
          return row_res.status();
        }

        fields.clear();
        for (size_t i = 0; i < col_indices.size(); ++i) {
          const Value& cell = row_res.value()[i];
          if (cell.IsNull() || cell.Type().id != TypeId::TEXT) {
            fields.emplace_back(std::nullopt);
          } else {
            fields.emplace_back(cell.GetText());
          }
        }

        text_query::TokenizedDocument tok_doc =
            is_trigram
                ? trigram_query::ExtractTrigramDocument(
                      fields.empty() ? std::nullopt : fields[0],
                      trigram_spec.gram_size, trigram_spec.cjk_bigram)
                : text_query::TokenizeDocumentFields(
                      fields, bm25_spec.field_weights, bm25_spec.tokenizer);
        out_delta->ApplyPut(pk, commit_ts, std::move(tok_doc));
        return Status::Ok();
      });
}

// =============================================================================
// Prebuild, Open / Recovery, Fresh Build & Prebuilt Activation
// =============================================================================

Status TextIndexManager::DoPrebuildSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  const uint64_t artifact_id = index_entry.SidecarArtifactId();
  const std::filesystem::path dir = ArtifactDirPath(artifact_id);

  auto cleanup_dir = [&]() noexcept {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  };

  auto built =
      BuildSegmentFromSnapshot(*table, index_entry, snapshot_ts, cancel_check);
  if (!built.ok()) {
    cleanup_dir();
    return built.status();
  }

  // Enforce `RootMemoryPool::TEXT_INDEX` sub-cap BEFORE persisting/committing
  // so `CREATE INDEX ... USING bm25 | trigram` fails cleanly with `53200`.
  const uint64_t seg_bytes = built.value().EstimatedMemoryBytes();
  if (!TryReserveWithLruEviction(seg_bytes, index_entry.index_id)) {
    cleanup_dir();
    return Status::Error(SqlState::OUT_OF_MEMORY,
                         "text index exceeds text_index_memory_budget_bytes");
  }
  ScopedSidecarReservation guard(memory_pool_, seg_bytes);

  if (Status st = SaveSegmentAndManifest(dir, index_entry, /*gen=*/1u,
                                         snapshot_ts, snapshot_ts,
                                         built.value());
      !st.ok()) {
    cleanup_dir();
    return st;
  }

  return Status::Ok();
}

Result<std::shared_ptr<TextIndex>> TextIndexManager::DoOpenOrRecoverIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
    ChangeStream::Subscription pre_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts, bool is_prebuilt_activation) {
  const std::filesystem::path dir(artifact_dir);
  if (is_prebuilt_activation) {
    return ActivatePrebuiltInternal(std::move(table), index_entry, dir,
                                    std::move(pre_sub), backfill_read_ts,
                                    commit_ts);
  }
  return RecoverSingleIndex(std::move(table), index_entry, dir,
                            std::move(pre_sub), backfill_read_ts);
}

Result<std::shared_ptr<TextIndex>> TextIndexManager::RecoverSingleIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    ChangeStream::Subscription sub, uint64_t recovered_ts) {
  if (table == nullptr || !ValidateTextIndexColumns(*table, index_entry)) {
    sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TextIndexManager::RecoverSingleIndex invalid");
  }

  const uint64_t artifact_id = index_entry.SidecarArtifactId();
  const uint64_t history_low = storage_->FullHistoryTsLow();

  bool loaded_from_disk = false;
  std::shared_ptr<const Bm25Segment> seg_ptr;
  uint64_t applied_ts = 0;
  uint64_t active_gen = 1;
  uint64_t min_vis_snap_ts = index_entry.created_commit_ts;

  auto man_res = bm25_format::LoadManifest(dir);
  if (man_res.ok()) {
    const TextIndexManifest& man = man_res.value();
    const bool meta_ok = ManifestMatchesEntry(man, index_entry);
    // Reject checkpoints ahead of the recovered RocksDB timeline
    // (`sync_wal=false`), and require full MVCC history across
    // `(applied_ts, recovered_ts]`.
    const bool history_ok =
        (man.applied_ts <= recovered_ts) &&
        ((man.applied_ts == recovered_ts) ||
         (man.applied_ts + 1u >= history_low));

    if (meta_ok && history_ok) {
      auto snap_res = bm25_format::LoadSegmentFromFile(
          bm25_format::SegmentFilePath(dir, man.active_gen));
      if (snap_res.ok() && snap_res.value().applied_ts == man.applied_ts &&
          snap_res.value().artifact_id == man.artifact_id &&
          SegmentMatchesEntry(snap_res.value().segment, index_entry)) {
        seg_ptr = std::make_shared<const Bm25Segment>(
            std::move(snap_res.value().segment));
        applied_ts = man.applied_ts;
        active_gen = man.active_gen;
        min_vis_snap_ts =
            std::max(min_vis_snap_ts, man.min_visible_snapshot_ts);
        loaded_from_disk = true;
      } else {
        RSQL_LOG(
            OPS, WARN, "text_index_recover_corrupt_snapshot_rebuild",
            KV("index_id", index_entry.index_id),
            KV("artifact_id", artifact_id),
            KV("err", snap_res.ok() ? "manifest/segment metadata mismatch"
                                    : snap_res.status().message()));
      }
    }
  }

  auto rebuild_and_persist = [&](uint64_t prev_gen, uint64_t snap_ts,
                                 bool* io_retired_out) -> Status {
    *io_retired_out = false;
    auto built =
        BuildSegmentFromSnapshot(*table, index_entry, snap_ts, nullptr);
    if (!built.ok()) {
      return built.status();
    }
    const uint64_t next_gen = (prev_gen > 0u) ? (prev_gen + 1u) : 1u;
    min_vis_snap_ts = std::max(min_vis_snap_ts, snap_ts);

    auto io_guard = artifact_io_gate_->TryBeginWrite(artifact_id);
    if (!io_guard) {
      *io_retired_out = true;
      return Status::Ok();
    }
    if (Status st = SaveSegmentAndManifest(dir, index_entry, next_gen, snap_ts,
                                           min_vis_snap_ts, built.value());
        !st.ok()) {
      return st;
    }
    if (prev_gen > 0u && prev_gen != next_gen) {
      RemoveSegmentFileQuietly(dir, prev_gen);
    }
    seg_ptr = std::make_shared<const Bm25Segment>(std::move(built).value());
    applied_ts = snap_ts;
    active_gen = next_gen;
    return Status::Ok();
  };

  if (!loaded_from_disk) {
    const uint64_t prev_gen = man_res.ok() ? man_res.value().active_gen : 0u;
    bool io_retired = false;
    if (Status st = rebuild_and_persist(prev_gen, recovered_ts, &io_retired);
        !st.ok()) {
      sub.Close();
      return st;
    }
    if (io_retired) {
      sub.Close();
      return std::shared_ptr<TextIndex>{};
    }
  } else if (applied_ts < recovered_ts) {
    // `ForEachRawDataDeltaInRange` collapses multiple versions per key in
    // `(applied_ts, recovered_ts]`.
    min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
  }

  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const bool reserved =
      TryReserveWithLruEviction(seg_bytes, index_entry.index_id);
  if (!reserved) {
    sub.Close();
  }

  auto tidx = std::make_shared<TextIndex>(
      table, index_entry, dir, memory_pool_,
      reserved ? std::move(seg_ptr) : nullptr, applied_ts, active_gen,
      reserved ? seg_bytes : 0u, std::move(sub), min_vis_snap_ts,
      /*start_evicted=*/!reserved, artifact_io_gate_);

  if (reserved && loaded_from_disk && applied_ts < recovered_ts) {
    Status st = ReplayDeltaTailIntoIndex(tidx, table, applied_ts + 1u,
                                         recovered_ts);
    if (!st.ok()) {
      if (ToastCodec::IsMissingBlobError(st)) {
        RSQL_LOG(OPS, WARN, "text_index_recovery_tail_blob_gc_rebuild",
                 KV("index_id", index_entry.index_id),
                 KV("artifact_id", artifact_id), KV("err", st.message()));
        tidx->MarkDroppingAndClose();

        ChangeStream::Subscription fresh_sub;
        const uint64_t rebuild_ts =
            SubscribeWithDekkerTs(table->table_id, &fresh_sub);
        bool io_retired = false;
        if (Status rb_st =
                rebuild_and_persist(active_gen, rebuild_ts, &io_retired);
            !rb_st.ok()) {
          fresh_sub.Close();
          return rb_st;
        }
        if (io_retired) {
          fresh_sub.Close();
          return std::shared_ptr<TextIndex>{};
        }
        const uint64_t rb_bytes = seg_ptr->EstimatedMemoryBytes();
        const bool rb_reserved =
            TryReserveWithLruEviction(rb_bytes, index_entry.index_id);
        if (!rb_reserved) {
          fresh_sub.Close();
        }
        return std::make_shared<TextIndex>(
            std::move(table), index_entry, dir, memory_pool_,
            rb_reserved ? std::move(seg_ptr) : nullptr, rebuild_ts, active_gen,
            rb_reserved ? rb_bytes : 0u, std::move(fresh_sub), min_vis_snap_ts,
            /*start_evicted=*/!rb_reserved, artifact_io_gate_);
      }
      tidx->MarkDroppingAndClose();
      return st;
    }

    if (tidx->state() == SidecarResidencyState::EVICTED) {
      std::lock_guard<std::mutex> slk(tidx->sync_mutex());
      tidx->subscription().Close();
    } else {
      tidx->AdvanceVisibleTs(recovered_ts);
    }
  }

  return tidx;
}

Result<std::shared_ptr<TextIndex>> TextIndexManager::ActivatePrebuiltInternal(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::filesystem::path& dir,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  if (table == nullptr || !ValidateTextIndexColumns(*table, index_entry)) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: invalid text index");
  }

  auto man_res = bm25_format::LoadManifest(dir);
  if (!man_res.ok()) {
    pre_backfill_sub.Close();
    return man_res.status();
  }
  const TextIndexManifest& man = man_res.value();
  if (!ManifestMatchesEntry(man, index_entry)) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: manifest metadata mismatch");
  }

  auto loaded = bm25_format::LoadSegmentFromFile(
      bm25_format::SegmentFilePath(dir, man.active_gen));
  if (!loaded.ok()) {
    pre_backfill_sub.Close();
    return loaded.status();
  }
  if (loaded.value().artifact_id != man.artifact_id ||
      loaded.value().applied_ts != man.applied_ts ||
      !SegmentMatchesEntry(loaded.value().segment, index_entry)) {
    pre_backfill_sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: segment metadata mismatch");
  }

  auto seg_ptr =
      std::make_shared<const Bm25Segment>(std::move(loaded.value().segment));
  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const uint64_t initial_min_vis =
      std::max(backfill_read_ts, man.min_visible_snapshot_ts);

  const bool reserved =
      TryReserveWithLruEviction(seg_bytes, index_entry.index_id);
  if (!reserved) {
    pre_backfill_sub.Close();
    return std::make_shared<TextIndex>(
        std::move(table), index_entry, dir, memory_pool_, nullptr,
        backfill_read_ts, man.active_gen, /*initial_tracked_bytes=*/0u,
        ChangeStream::Subscription{}, initial_min_vis, /*start_evicted=*/true,
        artifact_io_gate_);
  }

  auto tidx = std::make_shared<TextIndex>(
      table, index_entry, dir, memory_pool_, std::move(seg_ptr),
      backfill_read_ts, man.active_gen, seg_bytes, std::move(pre_backfill_sub),
      initial_min_vis, /*start_evicted=*/false, artifact_io_gate_);

  // Drain concurrent OLTP DML committed in `(backfill_read_ts, commit_ts]`
  // from `pre_backfill_sub`, falling back to Dekker-fenced RocksDB tail replay
  // on overflow or batch decode failure.
  ChangeStream* cs =
      (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
  bool need_tail_replay = false;
  if (cs != nullptr && tidx->subscription().is_open()) {
    std::lock_guard<std::mutex> slk(tidx->sync_mutex());
    (void)DrainStreamBatchesLocked(cs, tidx, backfill_read_ts,
                                   /*clear_delta_on_error=*/true,
                                   &need_tail_replay);
  } else {
    need_tail_replay = (commit_ts > backfill_read_ts);
  }

  if (need_tail_replay) {
    // Dekker fence: subscribe strictly BEFORE fetching live `TableCatalogEntry`
    // so concurrent `ALTER TABLE` + `INSERT` commits cannot outpace the
    // fetched schema version during tail replay (matching `DoResyncOne` /
    // `DoReloadOne`).
    ChangeStream::Subscription fresh_sub;
    uint64_t tail_end = commit_ts;
    if (cs != nullptr) {
      const uint64_t attached =
          SubscribeWithDekkerTs(table->table_id, &fresh_sub);
      tail_end = std::max(commit_ts, attached);
    }

    std::shared_ptr<const TableCatalogEntry> replay_tbl = table;
    const IndexCatalogEntry* live_entry = nullptr;
    if (FetchLiveTableAndEntry(table->table_id, index_entry.index_id,
                               index_entry.SidecarArtifactId(), &replay_tbl,
                               &live_entry)) {
      DoRefreshTableSchema(tidx, replay_tbl);
    } else {
      replay_tbl = table;
    }

    std::unique_lock<std::mutex> slk(tidx->sync_mutex());
    if (cs != nullptr) {
      tidx->subscription().Close();
      tidx->subscription() = std::move(fresh_sub);
    }
    if (tail_end > backfill_read_ts) {
      if (storage_ == nullptr ||
          backfill_read_ts + 1u < storage_->FullHistoryTsLow()) {
        slk.unlock();
        tidx->MarkDroppingAndClose();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "text activation tail history pruned; caller must fall back to "
            "post-commit rebuild");
      }
      if (Status st = ReplayDeltaTailIntoIndex(
              tidx, replay_tbl, backfill_read_ts + 1u, tail_end);
          !st.ok()) {
        slk.unlock();
        tidx->MarkDroppingAndClose();
        return st;
      }
    }
    if (tidx->state() == SidecarResidencyState::EVICTED) {
      tidx->subscription().Close();
    } else if (tail_end > backfill_read_ts) {
      tidx->AdvanceMinVisibleSnapshotTs(tail_end);
      tidx->AdvanceVisibleTs(tail_end);
    }
  } else if (tidx->state() == SidecarResidencyState::READY &&
             commit_ts > tidx->visible_ts() &&
             (txn_mgr_ == nullptr ||
              !txn_mgr_->HasTableWritesAfter(table->table_id,
                                             tidx->visible_ts()))) {
    tidx->AdvanceVisibleTs(commit_ts);
  }

  return tidx;
}

Result<std::shared_ptr<TextIndex>> TextIndexManager::DoBuildFreshIndex(
    std::shared_ptr<const TableCatalogEntry> table,
    const IndexCatalogEntry& index_entry, const std::string& artifact_dir,
    ChangeStream::Subscription sub, uint64_t snap_ts) {
  if (table == nullptr || !ValidateTextIndexColumns(*table, index_entry)) {
    sub.Close();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TextIndexManager::DoBuildFreshIndex invalid entry");
  }

  auto built = BuildSegmentFromSnapshot(*table, index_entry, snap_ts, nullptr);
  if (!built.ok()) {
    sub.Close();
    return built.status();
  }

  const uint64_t artifact_id = index_entry.SidecarArtifactId();
  const std::filesystem::path dir(artifact_dir);
  {
    auto io_guard = artifact_io_gate_->TryBeginWrite(artifact_id);
    if (!io_guard) {
      sub.Close();
      return std::shared_ptr<TextIndex>{};
    }
    if (Status st = SaveSegmentAndManifest(dir, index_entry, /*gen=*/1u,
                                           snap_ts, snap_ts, built.value());
        !st.ok()) {
      sub.Close();
      return st;
    }
  }

  auto seg_ptr = std::make_shared<const Bm25Segment>(std::move(built).value());
  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const bool reserved =
      TryReserveWithLruEviction(seg_bytes, index_entry.index_id);
  if (!reserved) {
    sub.Close();
  }

  return std::make_shared<TextIndex>(
      std::move(table), index_entry, dir, memory_pool_,
      reserved ? std::move(seg_ptr) : nullptr, snap_ts, /*initial_gen=*/1u,
      reserved ? seg_bytes : 0u, std::move(sub), snap_ts,
      /*start_evicted=*/!reserved, artifact_io_gate_);
}

// =============================================================================
// Resync Rebuild & Single-Flight Cold Reload
// =============================================================================

Status TextIndexManager::DoResyncOne(const std::shared_ptr<TextIndex>& idx) {
  if (idx == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr ||
      idx->is_dropping()) {
    return Status::Ok();
  }

  // Precondition: caller holds `idx->sync_mutex()` continuously from
  // `DrainStreamBatchesLocked` through `InstallResyncedSegment` /
  // `AbortResyncToEvicted`.
  uint64_t resync_epoch = 0;
  if (!idx->TryBeginResync(&resync_epoch)) {
    return Status::Ok();
  }
  struct ResyncGuard {
    std::shared_ptr<TextIndex> target;
    uint64_t epoch = 0;
    bool committed = false;
    ~ResyncGuard() noexcept {
      if (!committed && target != nullptr) {
        target->AbortResyncToEvicted(epoch);
      }
    }
  } resync_guard{idx, resync_epoch, false};

  // Dekker fence: subscribe BEFORE fetching live `TableCatalogEntry`.
  ChangeStream::Subscription new_sub;
  const uint64_t snap_ts = SubscribeWithDekkerTs(idx->table_id(), &new_sub);

  std::shared_ptr<const TableCatalogEntry> table;
  const IndexCatalogEntry* entry = nullptr;
  if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                              idx->artifact_id(), &table, &entry)) {
    new_sub.Close();
    return Status::Ok();
  }
  DoRefreshTableSchema(idx, table);

  auto built = BuildSegmentFromSnapshot(*table, *entry, snap_ts, nullptr);
  if (!built.ok()) {
    new_sub.Close();
    return built.status();
  }
  if (idx->is_dropping()) {
    new_sub.Close();
    return Status::Ok();
  }

  const uint64_t old_gen = idx->active_gen();
  const uint64_t new_gen = old_gen + 1u;
  const uint64_t new_min_vis_ts =
      std::max(idx->min_visible_snapshot_ts(), snap_ts);
  {
    auto io_guard = artifact_io_gate_->TryBeginWrite(idx->artifact_id());
    if (!io_guard || idx->is_dropping()) {
      new_sub.Close();
      return Status::Ok();
    }

    if (Status st =
            SaveSegmentAndManifest(idx->artifact_dir(), *entry, new_gen,
                                   snap_ts, new_min_vis_ts, built.value());
        !st.ok()) {
      new_sub.Close();
      return st;
    }

    auto seg_ptr =
        std::make_shared<const Bm25Segment>(std::move(built).value());
    const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
    if (!TryReserveWithLruEviction(seg_bytes, idx->index_id())) {
      new_sub.Close();
      if (old_gen != new_gen) {
        RemoveSegmentFileQuietly(idx->artifact_dir(), old_gen);
      }
      return Status::Ok();
    }

    resync_guard.committed = true;
    const bool installed = idx->InstallResyncedSegment(
        resync_epoch, std::move(seg_ptr), snap_ts, new_gen, seg_bytes,
        std::move(new_sub), new_min_vis_ts);
    if (installed && old_gen != new_gen) {
      RemoveSegmentFileQuietly(idx->artifact_dir(), old_gen);
    }
  }
  return Status::Ok();
}

Status TextIndexManager::DoReloadOne(const std::shared_ptr<TextIndex>& idx,
                                     uint64_t reload_epoch) {
  if (idx == nullptr || sync_driver_.IsStopped() || idx->is_dropping() ||
      storage_ == nullptr || txn_mgr_ == nullptr || catalog_ == nullptr) {
    if (idx != nullptr) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    }
    return Status::Ok();
  }

  // Dekker fence: subscribe strictly BEFORE fetching live `TableCatalogEntry`.
  ChangeStream::Subscription new_sub;
  const uint64_t recovered_ts =
      SubscribeWithDekkerTs(idx->table_id(), &new_sub);
  if (txn_mgr_->change_stream() != nullptr && !new_sub.is_open()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    return Status::Ok();
  }
  struct SubGuard {
    ChangeStream::Subscription* sub = nullptr;
    ~SubGuard() noexcept {
      if (sub != nullptr && sub->is_open()) {
        sub->Close();
      }
    }
  } sub_guard{&new_sub};

  std::shared_ptr<const TableCatalogEntry> table;
  const IndexCatalogEntry* entry = nullptr;
  if (!FetchLiveTableAndEntry(idx->table_id(), idx->index_id(),
                              idx->artifact_id(), &table, &entry)) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    return Status::Ok();
  }
  const std::vector<uint32_t> col_indices = ExtractKeyColIndices(*entry);
  idx->SetTable(table);

  const uint64_t history_low = storage_->FullHistoryTsLow();
  const uint64_t artifact_id = entry->SidecarArtifactId();
  const std::filesystem::path& dir = idx->artifact_dir();

  std::shared_ptr<const Bm25Segment> seg_ptr;
  uint64_t disk_applied_ts = 0;
  uint64_t disk_gen = 1;
  uint64_t min_vis_ts = idx->min_visible_snapshot_ts();
  bool loaded_from_disk = false;

  auto man_res = bm25_format::LoadManifest(dir);
  if (man_res.ok()) {
    const TextIndexManifest& man = man_res.value();
    const bool meta_ok = ManifestMatchesEntry(man, *entry);
    const bool history_ok =
        (man.applied_ts <= recovered_ts) &&
        ((man.applied_ts == recovered_ts) ||
         (man.applied_ts + 1u >= history_low));
    if (meta_ok && history_ok) {
      auto snap_res = bm25_format::LoadSegmentFromFile(
          bm25_format::SegmentFilePath(dir, man.active_gen));
      if (snap_res.ok() && snap_res.value().applied_ts == man.applied_ts &&
          snap_res.value().artifact_id == man.artifact_id &&
          SegmentMatchesEntry(snap_res.value().segment, *entry)) {
        seg_ptr = std::make_shared<const Bm25Segment>(
            std::move(snap_res.value().segment));
        disk_applied_ts = man.applied_ts;
        disk_gen = man.active_gen;
        min_vis_ts = std::max(min_vis_ts, man.min_visible_snapshot_ts);
        loaded_from_disk = true;
      } else {
        RSQL_LOG(OPS, WARN, "text_index_reload_corrupt_snapshot_rebuild",
                 KV("index_id", idx->index_id()),
                 KV("artifact_id", artifact_id),
                 KV("err", snap_res.ok() ? "manifest/segment metadata mismatch"
                                         : snap_res.status().message()));
      }
    }
  }

  auto reload_aborted = [&]() noexcept {
    return sync_driver_.IsStopped() || idx->is_dropping() ||
           idx->state() != SidecarResidencyState::RELOADING;
  };

  auto rebuild_and_persist_snapshot = [&]() -> bool {
    if (reload_aborted()) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
      return false;
    }

    auto built =
        BuildSegmentFromSnapshot(*table, *entry, recovered_ts, [&]() -> Status {
          return reload_aborted()
                     ? Status::Error(SqlState::QUERY_CANCELED,
                                     "text index reload aborted")
                     : Status::Ok();
        });
    if (!built.ok()) {
      idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                built.status().message());
      return false;
    }
    if (reload_aborted()) {
      idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
      return false;
    }

    const uint64_t prev_gen =
        std::max(idx->active_gen(),
                 man_res.ok() ? man_res.value().active_gen : uint64_t{0});
    const uint64_t next_gen = prev_gen + 1u;
    {
      auto io_guard = artifact_io_gate_->TryBeginWrite(artifact_id);
      if (!io_guard || reload_aborted()) {
        idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
        return false;
      }

      min_vis_ts = std::max(min_vis_ts, recovered_ts);
      if (Status st = SaveSegmentAndManifest(dir, *entry, next_gen,
                                             recovered_ts, min_vis_ts,
                                             built.value());
          !st.ok()) {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return false;
      }
      RemoveSegmentFileQuietly(dir, prev_gen);
    }

    seg_ptr = std::make_shared<const Bm25Segment>(std::move(built).value());
    disk_applied_ts = recovered_ts;
    disk_gen = next_gen;
    loaded_from_disk = false;
    return true;
  };

  if (!loaded_from_disk && !rebuild_and_persist_snapshot()) {
    return Status::Ok();
  }

  // Anti-thrash budget pre-check BEFORE tail replay or sibling eviction.
  uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const uint64_t budget_limit =
      (memory_pool_ != nullptr) ? memory_pool_->TextIndexLimitBytes() : 0u;
  if (budget_limit > 0u && seg_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "text_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("segment_bytes", seg_bytes),
             KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "text segment exceeds memory limit");
    return Status::Ok();
  }

  // Off-lock Zero-WAL tail replay `(disk_applied_ts, recovered_ts]` into a
  // local `TextDeltaStore` BEFORE reserving/evicting siblings.
  TextDeltaStore local_delta;
  if (disk_applied_ts < recovered_ts) {
    Status st = ReplayDeltaTailIntoDeltaStore(idx, table, col_indices,
                                              disk_applied_ts + 1u,
                                              recovered_ts, &local_delta);
    if (!st.ok()) {
      if (loaded_from_disk &&
          (ToastCodec::IsMissingBlobError(st) ||
           storage_->FullHistoryTsLow() > disk_applied_ts + 1u)) {
        RSQL_LOG(OPS, WARN, "text_index_reload_tail_pruned_rebuild",
                 KV("index_id", idx->index_id()),
                 KV("artifact_id", artifact_id),
                 KV("disk_applied_ts", disk_applied_ts),
                 KV("history_low", storage_->FullHistoryTsLow()));
        if (!rebuild_and_persist_snapshot()) {
          return Status::Ok();
        }
        seg_bytes = seg_ptr->EstimatedMemoryBytes();
        if (budget_limit > 0u && seg_bytes > budget_limit) {
          idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                    "text segment exceeds memory limit");
          return Status::Ok();
        }
        local_delta.Clear();
      } else {
        idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                                  st.message());
        return Status::Ok();
      }
    } else {
      min_vis_ts = std::max(min_vis_ts, recovered_ts);
    }
  }

  const uint64_t delta_bytes = local_delta.EstimatedMemoryBytes();
  const uint64_t total_bytes = seg_bytes + delta_bytes;
  if (budget_limit > 0u && total_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "text_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("segment_bytes", seg_bytes),
             KV("delta_bytes", delta_bytes), KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "text segment + delta exceeds memory limit");
    return Status::Ok();
  }

  if (!TryReserveWithLruEviction(total_bytes, idx->index_id())) {
    idx->AbortReloadToEvicted(reload_epoch, kReloadFailBackoffNs,
                              "text_index memory pool exhausted");
    return Status::Ok();
  }
  ScopedSidecarReservation bytes_guard(memory_pool_, total_bytes);

  if (reload_aborted()) {
    idx->AbortReloadToEvicted(reload_epoch, /*backoff_ns=*/0u);
    return Status::Ok();
  }

  // Ownership of `total_bytes` and `new_sub` transfers atomically into
  // `InstallReloadedSegment` (which releases them cleanly on concurrent DROP).
  bytes_guard.Disarm();
  sub_guard.sub = nullptr;
  const bool installed = idx->InstallReloadedSegment(
      reload_epoch, std::move(seg_ptr), std::move(local_delta), disk_applied_ts,
      recovered_ts, disk_gen, seg_bytes, delta_bytes, std::move(new_sub),
      min_vis_ts);
  if (installed) {
    RSQL_LOG(OPS, INFO, "text_index_reloaded", KV("index_id", idx->index_id()),
             KV("artifact_id", artifact_id),
             KV("loaded_from_disk", loaded_from_disk),
             KV("applied_ts", disk_applied_ts), KV("visible_ts", recovered_ts),
             KV("segment_bytes", seg_bytes), KV("delta_bytes", delta_bytes),
             KV("reload_count", idx->reload_count()));
    WakeSync();
  }
  return Status::Ok();
}

}  // namespace rocksql
