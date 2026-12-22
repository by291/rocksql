// =============================================================================
// text_index/text_index_manager.cpp — Per-Database BM25 Full-Text Index Mgr
// =============================================================================

#include "text_index/text_index_manager.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "text_index/bm25_format.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

[[nodiscard]] bool ParseArtifactDirId(std::string_view name,
                                      uint64_t* out_id) noexcept {
  if (name.size() < 3 || !name.starts_with("t_")) {
    return false;
  }
  uint64_t val = 0;
  const char* begin = name.data() + 2;
  const char* end = name.data() + name.size();
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr != end || val == 0) {
    return false;
  }
  *out_id = val;
  return true;
}

void CleanupStrayTmpFiles(const std::filesystem::path& dir) noexcept {
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec)) {
    return;
  }
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    const std::string fname = entry.path().filename().string();
    if (fname.find(".tmp") != std::string::npos) {
      std::filesystem::remove_all(entry.path(), ec);
    }
  }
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
    man.num_fields = 1;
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

}  // namespace

TextIndexManager::TextIndexManager(StorageAccess* storage, TxnManager* txn_mgr,
                                   Catalog* catalog,
                                   RootMemoryPool* memory_pool,
                                   CooperativeScheduler* scheduler,
                                   TextIndexManagerConfig config)
    : storage_(storage),
      txn_mgr_(txn_mgr),
      catalog_(catalog),
      memory_pool_(memory_pool),
      scheduler_(scheduler),
      config_(config),
      sync_driver_(
          scheduler, kSyncFairKey, kCompactFairKey,
          [this]() { (void)SyncAllNow(); },
          [this](uint64_t safe_gc_ts) {
            (void)CompactEligible(safe_gc_ts, /*schedule_async=*/false);
          }) {}

TextIndexManager::~TextIndexManager() noexcept {
  Stop();
}

std::filesystem::path TextIndexManager::TextRootDir() const {
  if (storage_ == nullptr) {
    return {};
  }
  return std::filesystem::path(storage_->data_dir()) / "text_index";
}

std::filesystem::path TextIndexManager::ArtifactDirPath(
    uint64_t artifact_id) const {
  return TextRootDir() / fmt::format("t_{}", artifact_id);
}

void TextIndexManager::Stop() noexcept {
  sync_driver_.StopAndDrain();

  std::vector<std::shared_ptr<TextIndex>> all;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    all.reserve(indexes_.size());
    for (auto& [iid, idx] : indexes_) {
      (void)iid;
      all.push_back(std::move(idx));
    }
    indexes_.clear();
    active_index_count_.store(0u, std::memory_order_release);
  }
  for (const auto& idx : all) {
    if (idx != nullptr) {
      idx->MarkDroppingAndClose();
    }
  }
}

std::shared_ptr<TextIndex> TextIndexManager::GetIndex(uint32_t index_id) const {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  const auto it = indexes_.find(index_id);
  return (it != indexes_.end()) ? it->second : nullptr;
}

std::vector<std::shared_ptr<TextIndex>> TextIndexManager::SnapshotAllIndexes()
    const {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  std::vector<std::shared_ptr<TextIndex>> out;
  out.reserve(indexes_.size());
  for (const auto& [iid, idx] : indexes_) {
    (void)iid;
    if (idx != nullptr) {
      out.push_back(idx);
    }
  }
  return out;
}

void TextIndexManager::RegisterIndex(std::shared_ptr<TextIndex> idx) {
  std::shared_ptr<TextIndex> replaced;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    auto it = indexes_.find(idx->index_id());
    if (it != indexes_.end()) {
      replaced = std::move(it->second);
      it->second = std::move(idx);
    } else {
      indexes_.emplace(idx->index_id(), std::move(idx));
    }
    active_index_count_.store(indexes_.size(), std::memory_order_release);
  }
  if (replaced != nullptr) {
    replaced->MarkDroppingAndClose();
  }
}

bool TextIndexManager::TryReserveWithLruEviction(uint64_t bytes,
                                                 uint32_t exclude_index_id) {
  if (memory_pool_ == nullptr || bytes == 0) {
    return true;
  }
  if (memory_pool_->ReserveTextIndex(bytes)) {
    return true;
  }

  // LRU-evict clean cold resident text indexes (oldest `last_access_ns()`
  // first) and retry reservation before failing with `53200 OUT_OF_MEMORY`.
  std::vector<std::shared_ptr<TextIndex>> candidates = SnapshotAllIndexes();
  std::sort(candidates.begin(), candidates.end(),
            [](const std::shared_ptr<TextIndex>& a,
               const std::shared_ptr<TextIndex>& b) noexcept {
              return a->last_access_ns() < b->last_access_ns();
            });

  for (const auto& cand : candidates) {
    if (cand == nullptr || cand->index_id() == exclude_index_id ||
        cand->state() != TextIndexState::READY || cand->tracked_bytes() == 0) {
      continue;
    }
    // Try-lock `sync_mutex()` so LRU eviction never stalls on an in-flight
    // `CompactAndCheckpoint()` and never races on `.bm25` / `manifest.bin`
    // files if a query immediately reloads the evicted index.
    std::unique_lock<std::mutex> slk(cand->sync_mutex(), std::try_to_lock);
    if (!slk.owns_lock() || cand->state() != TextIndexState::READY ||
        cand->tracked_bytes() == 0) {
      continue;
    }
    if (cand->IsDirty()) {
      const uint64_t gc_low =
          (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
      (void)cand->CompactAndCheckpoint(gc_low, /*force=*/true);
    }
    cand->EvictFromMemory();
    if (cand->state() == TextIndexState::EVICTED) {
      cand->subscription().Close();
    }
    if (memory_pool_->ReserveTextIndex(bytes)) {
      return true;
    }
  }
  return false;
}

Result<Bm25Segment> TextIndexManager::BuildSegmentFromSnapshot(
    const TableCatalogEntry& table, const IndexCatalogEntry& index_entry,
    uint64_t snapshot_ts, const std::function<Status()>& cancel_check) const {
  if (storage_ == nullptr || !ValidateTextIndexColumns(table, index_entry)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TextIndexManager::BuildSegmentFromSnapshot invalid arguments");
  }

  const std::vector<uint32_t> proj = ExtractKeyColIndices(index_entry);
  const uint32_t sid = table.effective_storage_id();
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
    if ((++scanned & 0xFFu) == 0) {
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
    if (logical_key.size() < 6) {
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

    const std::string_view logical_pk = logical_key.substr(6);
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
  if (min_ts > max_ts || storage_ == nullptr) {
    return Status::Ok();
  }

  const uint32_t sid = table->effective_storage_id();
  const std::string prefix = KeyCodec::EncodeTablePrefix(sid);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if (logical_key.size() < 6) {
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

  return storage_->ForEachRawDataDeltaInRange(
      prefix, prefix_end, min_ts, max_ts,
      [&](std::string_view logical_key, uint64_t commit_ts, bool is_delete,
          std::string_view value) -> Status {
        if (logical_key.size() < 6) {
          return Status::Ok();
        }
        const std::string_view pk = logical_key.substr(6);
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

Status TextIndexManager::RecoverOnOpen() {
  if (storage_ == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }

  const auto root_dir = TextRootDir();
  std::error_code ec;
  std::filesystem::create_directories(root_dir, ec);

  struct PendingRecover {
    std::shared_ptr<const TableCatalogEntry> table;
    IndexCatalogEntry index_entry;
  };
  std::vector<PendingRecover> to_recover;
  std::unordered_set<uint64_t> owned_artifact_ids;

  for (const auto& tbl : catalog_->ListTables()) {
    if (tbl == nullptr) {
      continue;
    }
    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (!ValidateTextIndexColumns(*tbl, idx)) {
        continue;
      }
      owned_artifact_ids.insert(idx.SidecarArtifactId());
      to_recover.push_back(PendingRecover{tbl, idx});
    }
  }

  // Sweep stray `.tmp.*` files and orphaned `t_<id>` directories from crashed
  // online builds or previously reclaimed drops.
  CleanupStrayTmpFiles(root_dir);
  for (const auto& entry : std::filesystem::directory_iterator(root_dir, ec)) {
    if (ec) {
      break;
    }
    if (!entry.is_directory(ec)) {
      continue;
    }
    uint64_t dir_aid = 0;
    if (ParseArtifactDirId(entry.path().filename().string(), &dir_aid)) {
      if (!owned_artifact_ids.contains(dir_aid)) {
        std::filesystem::remove_all(entry.path(), ec);
      } else {
        CleanupStrayTmpFiles(entry.path());
      }
    }
  }

  ChangeStream* cs = txn_mgr_->change_stream();
  const uint64_t history_low = storage_->FullHistoryTsLow();

  for (const PendingRecover& item : to_recover) {
    const uint64_t artifact_id = item.index_entry.SidecarArtifactId();
    const auto dir = ArtifactDirPath(artifact_id);

    // Dekker fence: subscribe to `ChangeStream` strictly BEFORE sampling
    // `recovered_ts` so no commit between recovery and live streaming is lost.
    ChangeStream::Subscription sub = (cs != nullptr)
                                         ? cs->Subscribe({item.table->table_id})
                                         : ChangeStream::Subscription{};
    const uint64_t recovered_ts = (cs != nullptr)
                                      ? sub.attached_visible_ts()
                                      : txn_mgr_->CurrentTimestamp();

    bool loaded_from_disk = false;
    std::shared_ptr<const Bm25Segment> seg_ptr;
    uint64_t applied_ts = 0;
    uint64_t active_gen = 1;
    uint64_t min_vis_snap_ts = item.index_entry.created_commit_ts;

    auto man_res = bm25_format::LoadManifest(dir);
    if (man_res.ok()) {
      const TextIndexManifest& man = man_res.value();
      const bool meta_ok = ManifestMatchesEntry(man, item.index_entry);
      const bool history_ok = (man.applied_ts >= recovered_ts) ||
                              (man.applied_ts + 1u >= history_low);

      if (meta_ok && history_ok) {
        auto snap_res = bm25_format::LoadSegmentFromFile(
            bm25_format::SegmentFilePath(dir, man.active_gen));
        if (snap_res.ok() && snap_res.value().applied_ts == man.applied_ts &&
            snap_res.value().artifact_id == man.artifact_id &&
            SegmentMatchesEntry(snap_res.value().segment, item.index_entry)) {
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
              KV("index_id", item.index_entry.index_id),
              KV("artifact_id", artifact_id),
              KV("err", snap_res.ok() ? "manifest/segment metadata mismatch"
                                      : snap_res.status().message()));
        }
      }
    }

    if (!loaded_from_disk) {
      auto built = BuildSegmentFromSnapshot(*item.table, item.index_entry,
                                            recovered_ts, nullptr);
      if (!built.ok()) {
        return built.status();
      }
      const uint64_t next_gen = (man_res.ok() && man_res.value().active_gen > 0)
                                    ? (man_res.value().active_gen + 1u)
                                    : 1u;
      const auto spath = bm25_format::SegmentFilePath(dir, next_gen);
      if (Status st = bm25_format::SaveSegmentToFile(spath, built.value(),
                                                     artifact_id, recovered_ts);
          !st.ok()) {
        return st;
      }
      min_vis_snap_ts = std::max(min_vis_snap_ts, recovered_ts);
      const TextIndexManifest man = MakeManifestForEntry(
          item.index_entry, next_gen, recovered_ts, min_vis_snap_ts);
      if (Status st = bm25_format::SaveManifest(dir, man); !st.ok()) {
        return st;
      }
      if (man_res.ok() && man_res.value().active_gen > 0 &&
          man_res.value().active_gen != next_gen) {
        std::error_code rm_ec;
        std::filesystem::remove(
            bm25_format::SegmentFilePath(dir, man_res.value().active_gen),
            rm_ec);
      }
      seg_ptr = std::make_shared<const Bm25Segment>(std::move(built).value());
      applied_ts = recovered_ts;
      active_gen = next_gen;
    }

    const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
    const bool reserved =
        TryReserveWithLruEviction(seg_bytes, item.index_entry.index_id);

    auto tidx = std::make_shared<TextIndex>(
        item.table, item.index_entry, dir, memory_pool_,
        reserved ? seg_ptr : nullptr, applied_ts, active_gen,
        reserved ? seg_bytes : 0u, std::move(sub), min_vis_snap_ts);

    if (!reserved) {
      tidx->subscription().Close();
      tidx->EvictFromMemory();
    } else if (loaded_from_disk && applied_ts < recovered_ts) {
      Status st = ReplayDeltaTailIntoIndex(tidx, item.table, applied_ts + 1u,
                                           recovered_ts);
      if (!st.ok()) {
        if (ToastCodec::IsMissingBlobError(st)) {
          RSQL_LOG(OPS, WARN, "text_index_recovery_tail_blob_gc_rebuild",
                   KV("index_id", item.index_entry.index_id),
                   KV("artifact_id", artifact_id), KV("err", st.message()));
          RegisterIndex(tidx);
          if (Status rb_st = RebuildIndexFromCurrentSnapshot(tidx);
              !rb_st.ok()) {
            return rb_st;
          }
          continue;
        }
        return st;
      }
      tidx->AdvanceVisibleTs(recovered_ts);
    }

    RegisterIndex(std::move(tidx));
  }

  return Status::Ok();
}

Status TextIndexManager::PrebuildIndexSnapshotToDir(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry, uint64_t snapshot_ts,
    const std::function<Status()>& cancel_check) {
  if (table == nullptr || !ValidateTextIndexColumns(*table, index_entry)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PrebuildIndexSnapshotToDir: invalid BM25 index");
  }

  const uint64_t artifact_id = index_entry.SidecarArtifactId();
  const auto dir = ArtifactDirPath(artifact_id);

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
  // so `CREATE INDEX ... USING bm25 | trigram` fails cleanly with `53200
  // OUT_OF_MEMORY` when the new segment cannot fit even after LRU-evicting
  // cold indexes.
  const uint64_t seg_bytes = built.value().EstimatedMemoryBytes();
  if (!TryReserveWithLruEviction(seg_bytes, index_entry.index_id)) {
    cleanup_dir();
    return Status::Error(SqlState::OUT_OF_MEMORY,
                         "text index exceeds text_index_memory_budget_bytes");
  }

  struct ReleaseGuard {
    RootMemoryPool* pool = nullptr;
    uint64_t bytes = 0;
    ~ReleaseGuard() noexcept {
      if (pool != nullptr && bytes > 0) {
        pool->ReleaseTextIndex(bytes);
      }
    }
  } guard{memory_pool_, seg_bytes};

  if (Status st = bm25_format::SaveSegmentToFile(
          bm25_format::SegmentFilePath(dir, 1), built.value(), artifact_id,
          snapshot_ts);
      !st.ok()) {
    cleanup_dir();
    return st;
  }

  const TextIndexManifest man = MakeManifestForEntry(
      index_entry, /*active_gen=*/1u, snapshot_ts, snapshot_ts);
  if (Status st = bm25_format::SaveManifest(dir, man); !st.ok()) {
    cleanup_dir();
    return st;
  }

  return Status::Ok();
}

Status TextIndexManager::ActivatePrebuiltIndex(
    const std::shared_ptr<const TableCatalogEntry>& table,
    const IndexCatalogEntry& index_entry,
    ChangeStream::Subscription pre_backfill_sub, uint64_t backfill_read_ts,
    uint64_t commit_ts) {
  if (table == nullptr || !ValidateTextIndexColumns(*table, index_entry)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ActivatePrebuiltIndex: invalid text index");
  }

  const auto dir = ArtifactDirPath(index_entry.SidecarArtifactId());
  auto loaded =
      bm25_format::LoadSegmentFromFile(bm25_format::SegmentFilePath(dir, 1));
  if (!loaded.ok()) {
    return loaded.status();
  }

  auto seg_ptr =
      std::make_shared<const Bm25Segment>(std::move(loaded.value().segment));
  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const bool reserved =
      TryReserveWithLruEviction(seg_bytes, index_entry.index_id);

  auto tidx = std::make_shared<TextIndex>(
      table, index_entry, dir, memory_pool_, reserved ? seg_ptr : nullptr,
      backfill_read_ts, /*initial_gen=*/1u, reserved ? seg_bytes : 0u,
      std::move(pre_backfill_sub), backfill_read_ts);

  if (!reserved) {
    tidx->subscription().Close();
    tidx->EvictFromMemory();
    RegisterIndex(std::move(tidx));
    return Status::Ok();
  }

  // Drain any concurrent OLTP DML committed in `(backfill_read_ts, commit_ts]`
  // from `pre_backfill_sub`, falling back to RocksDB tail replay on overflow.
  bool need_tail_replay = false;
  ChangeStream* cs =
      (txn_mgr_ != nullptr) ? txn_mgr_->change_stream() : nullptr;
  if (cs != nullptr && tidx->subscription().is_open()) {
    std::lock_guard<std::mutex> slk(tidx->sync_mutex());
    std::vector<ChangeBatch> batches;
    uint64_t resync_ts = 0;
    for (;;) {
      batches.clear();
      const ChangePollStatus pst = cs->Poll(
          &tidx->subscription(), /*timeout_ms=*/0, &batches, &resync_ts);
      if (pst == ChangePollStatus::TIMEOUT || pst == ChangePollStatus::CLOSED) {
        break;
      }
      if (pst == ChangePollStatus::RESYNC_REQUIRED) {
        need_tail_replay = true;
        break;
      }
      for (const ChangeBatch& batch : batches) {
        for (const ChangeEvent& ev : batch.events) {
          if (ev.table_id == table->table_id &&
              ev.commit_ts > backfill_read_ts) {
            if (Status st = tidx->ApplySingleEvent(ev, storage_); !st.ok()) {
              return st;
            }
          }
        }
        tidx->AdvanceVisibleTs(batch.max_commit_ts);
      }
    }
  } else {
    need_tail_replay = (commit_ts > backfill_read_ts);
  }

  if (need_tail_replay && commit_ts > backfill_read_ts) {
    if (cs != nullptr) {
      std::lock_guard<std::mutex> slk(tidx->sync_mutex());
      tidx->subscription().Close();
      tidx->subscription() = cs->Subscribe({table->table_id});
      const uint64_t tail_end =
          std::max(commit_ts, tidx->subscription().attached_visible_ts());
      if (Status st = ReplayDeltaTailIntoIndex(tidx, table,
                                               backfill_read_ts + 1u, tail_end);
          !st.ok()) {
        return st;
      }
      tidx->AdvanceVisibleTs(tail_end);
    } else {
      if (Status st = ReplayDeltaTailIntoIndex(
              tidx, table, backfill_read_ts + 1u, commit_ts);
          !st.ok()) {
        return st;
      }
      tidx->AdvanceVisibleTs(commit_ts);
    }
  } else if (commit_ts > tidx->visible_ts() &&
             (txn_mgr_ == nullptr ||
              !txn_mgr_->HasTableWritesAfter(table->table_id,
                                             tidx->visible_ts()))) {
    tidx->AdvanceVisibleTs(commit_ts);
  }

  RegisterIndex(std::move(tidx));
  WakeSync();
  return Status::Ok();
}

void TextIndexManager::ActivatePrebuiltBackfill(PrebuiltSidecarBackfill& pb,
                                                Catalog* catalog,
                                                TxnManager* txn_mgr) {
  if (catalog == nullptr || txn_mgr == nullptr) {
    return;
  }

  pb.DisarmCleanup();

  auto tbl_res = catalog->GetTableById(pb.table_id);
  if (!tbl_res.ok() || tbl_res.value() == nullptr) {
    return;
  }
  const std::shared_ptr<const TableCatalogEntry>& table = tbl_res.value();

  for (const IndexCatalogEntry& idx : table->indexes) {
    if (idx.index_id == pb.index_id && idx.IsTextInverted() &&
        idx.sidecar_artifact_id == pb.new_replica_id) {
      const uint64_t commit_ts = txn_mgr->CurrentTimestamp();
      Status act_st =
          ActivatePrebuiltIndex(table, idx, std::move(pb.pre_backfill_sub),
                                pb.backfill_read_ts, commit_ts);
      if (!act_st.ok()) {
        RSQL_LOG(OPS, WARN, "text_index_activate_prebuilt_failed",
                 KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                 KV("artifact_id", pb.new_replica_id),
                 KV("msg", act_st.message()),
                 KV("falling_back_to_post_commit_build", true));
        if (Status fb_st = OnTableCommitted(table, commit_ts); !fb_st.ok()) {
          RSQL_LOG(OPS, WARN, "text_index_fallback_build_failed",
                   KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                   KV("artifact_id", pb.new_replica_id),
                   KV("msg", fb_st.message()));
        }
      }
      break;
    }
  }
}

Status TextIndexManager::OnTableCommitted(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t commit_ts) {
  if (table == nullptr || storage_ == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }

  // Detach any registered BM25 indexes for `table` that were dropped or
  // rotated to a new `artifact_id` (`TRUNCATE TABLE` / rewrite / `DROP COLUMN`).
  std::unordered_set<uint32_t> live_bm25_ids;
  for (const IndexCatalogEntry& idx : table->indexes) {
    if (idx.IsTextInverted()) {
      live_bm25_ids.insert(idx.index_id);
    }
  }

  std::vector<std::shared_ptr<TextIndex>> to_drop;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    for (auto it = indexes_.begin(); it != indexes_.end();) {
      const auto& cur = it->second;
      if (cur != nullptr && cur->table_id() == table->table_id) {
        bool keep = false;
        if (live_bm25_ids.contains(cur->index_id())) {
          for (const IndexCatalogEntry& idx : table->indexes) {
            if (idx.index_id == cur->index_id() && idx.IsTextInverted() &&
                idx.SidecarArtifactId() == cur->artifact_id()) {
              keep = true;
              break;
            }
          }
        }
        if (!keep) {
          to_drop.push_back(std::move(it->second));
          it = indexes_.erase(it);
          continue;
        }
      }
      ++it;
    }
    active_index_count_.store(indexes_.size(), std::memory_order_release);
  }
  for (const auto& d : to_drop) {
    d->MarkDroppingAndClose();
  }

  // Refresh metadata on surviving indexes or initialize newly rotated ones.
  ChangeStream* cs = txn_mgr_->change_stream();
  for (const IndexCatalogEntry& idx : table->indexes) {
    if (!ValidateTextIndexColumns(*table, idx)) {
      continue;
    }
    if (auto existing = GetIndex(idx.index_id);
        existing != nullptr &&
        existing->artifact_id() == idx.SidecarArtifactId()) {
      existing->RefreshTable(table, ExtractKeyColIndices(idx));
      const Status sync_st = SyncOneIndex(existing);
      if (sync_st.ok() && commit_ts > 0 && txn_mgr_ != nullptr &&
          existing->state() == TextIndexState::READY &&
          !txn_mgr_->HasTableWritesAfter(table->table_id, commit_ts)) {
        existing->AdvanceVisibleTs(commit_ts);
      }
      continue;
    }

    ChangeStream::Subscription sub = (cs != nullptr)
                                         ? cs->Subscribe({table->table_id})
                                         : ChangeStream::Subscription{};
    const uint64_t snap_ts = (cs != nullptr) ? sub.attached_visible_ts()
                                             : txn_mgr_->CurrentTimestamp();

    auto built = BuildSegmentFromSnapshot(*table, idx, snap_ts, nullptr);
    if (!built.ok()) {
      return built.status();
    }

    const uint64_t artifact_id = idx.SidecarArtifactId();
    const auto dir = ArtifactDirPath(artifact_id);
    if (Status st =
            bm25_format::SaveSegmentToFile(bm25_format::SegmentFilePath(dir, 1),
                                           built.value(), artifact_id, snap_ts);
        !st.ok()) {
      return st;
    }

    const TextIndexManifest man =
        MakeManifestForEntry(idx, /*active_gen=*/1u, snap_ts, snap_ts);
    if (Status st = bm25_format::SaveManifest(dir, man); !st.ok()) {
      return st;
    }

    auto seg_ptr =
        std::make_shared<const Bm25Segment>(std::move(built).value());
    const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
    const bool reserved = TryReserveWithLruEviction(seg_bytes, idx.index_id);
    auto tidx = std::make_shared<TextIndex>(
        table, idx, dir, memory_pool_, reserved ? seg_ptr : nullptr, snap_ts,
        /*initial_gen=*/1u, reserved ? seg_bytes : 0u, std::move(sub), snap_ts);
    if (!reserved) {
      tidx->subscription().Close();
      tidx->EvictFromMemory();
    }
    RegisterIndex(std::move(tidx));
  }
  return Status::Ok();
}

void TextIndexManager::OnIndexDropped(uint32_t index_id) {
  std::shared_ptr<TextIndex> removed;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    const auto it = indexes_.find(index_id);
    if (it != indexes_.end()) {
      removed = std::move(it->second);
      indexes_.erase(it);
      active_index_count_.store(indexes_.size(), std::memory_order_release);
    }
  }
  if (removed != nullptr) {
    removed->MarkDroppingAndClose();
  }
}

void TextIndexManager::OnTableDropped(uint32_t table_id) {
  std::vector<std::shared_ptr<TextIndex>> removed;
  {
    std::unique_lock<std::shared_mutex> lk(registry_mu_);
    for (auto it = indexes_.begin(); it != indexes_.end();) {
      if (it->second != nullptr && it->second->table_id() == table_id) {
        removed.push_back(std::move(it->second));
        it = indexes_.erase(it);
      } else {
        ++it;
      }
    }
    active_index_count_.store(indexes_.size(), std::memory_order_release);
  }
  for (const auto& idx : removed) {
    idx->MarkDroppingAndClose();
  }
}

void TextIndexManager::OnDdlOpsCommitted(std::span<const SidecarDdlOp> ops,
                                         uint64_t commit_ts) {
  if (catalog_ == nullptr || ops.empty()) {
    return;
  }

  for (const SidecarDdlOp& op : ops) {
    if (op.kind != SidecarKind::TEXT_INDEX) {
      continue;
    }
    if (op.action == SidecarDdlAction::DROP_TABLE) {
      OnTableDropped(op.table_id);
    } else if (op.action == SidecarDdlAction::DROP_INDEX && op.index_id != 0) {
      OnIndexDropped(op.index_id);
    } else if (op.action == SidecarDdlAction::ACTIVATE_OR_REFRESH &&
               op.table_id != 0) {
      auto tbl_res = catalog_->GetTableById(op.table_id);
      if (tbl_res.ok() && tbl_res.value() != nullptr) {
        LogIfError(LogComp::OPS, LogLevel::WARN,
                   "text_index_post_commit_refresh_failed",
                   OnTableCommitted(tbl_res.value(), commit_ts),
                   KV("table_id", op.table_id));
      }
    }
  }
}

void TextIndexManager::ReclaimRetiredArtifact(uint64_t artifact_id) noexcept {
  if (artifact_id == 0 || storage_ == nullptr) {
    return;
  }
  std::error_code ec;
  std::filesystem::remove_all(ArtifactDirPath(artifact_id), ec);
}

void TextIndexManager::WakeSync() noexcept {
  sync_driver_.WakeSync(ActiveCount() > 0);
}

Status TextIndexManager::RebuildIndexFromCurrentSnapshot(
    const std::shared_ptr<TextIndex>& idx) {
  if (idx == nullptr || catalog_ == nullptr || txn_mgr_ == nullptr ||
      idx->state() == TextIndexState::DROPPING) {
    return Status::Ok();
  }

  // Single-flight `READY -> RESYNCING` claim prevents concurrent rebuild races
  // and ensures any failure path transitions `RESYNCING -> EVICTED` (never
  // wedging the index permanently in `RESYNCING`).
  if (!idx->TryBeginResync()) {
    return Status::Ok();
  }
  struct ResyncGuard {
    std::shared_ptr<TextIndex> target;
    bool committed = false;
    ~ResyncGuard() noexcept {
      if (!committed && target != nullptr) {
        target->AbortResyncToEvicted();
      }
    }
  } resync_guard{idx, false};

  auto table_res = catalog_->GetTableById(idx->table_id());
  if (!table_res.ok() || table_res.value() == nullptr) {
    return Status::Ok();
  }
  const std::shared_ptr<const TableCatalogEntry> table =
      std::move(table_res).value();

  const IndexCatalogEntry* entry = nullptr;
  for (const IndexCatalogEntry& c : table->indexes) {
    if (c.index_id == idx->index_id() && c.IsTextInverted()) {
      entry = &c;
      break;
    }
  }
  if (entry == nullptr) {
    return Status::Ok();
  }

  ChangeStream* cs = txn_mgr_->change_stream();
  ChangeStream::Subscription new_sub = (cs != nullptr)
                                           ? cs->Subscribe({table->table_id})
                                           : ChangeStream::Subscription{};
  const uint64_t snap_ts = (cs != nullptr) ? new_sub.attached_visible_ts()
                                           : txn_mgr_->CurrentTimestamp();

  auto built = BuildSegmentFromSnapshot(*table, *entry, snap_ts, nullptr);
  if (!built.ok()) {
    new_sub.Close();
    return built.status();
  }

  if (idx->state() == TextIndexState::DROPPING) {
    new_sub.Close();
    return Status::Ok();
  }

  const uint64_t old_gen = idx->active_gen();
  const uint64_t new_gen = old_gen + 1u;
  const auto new_seg_path =
      bm25_format::SegmentFilePath(idx->artifact_dir(), new_gen);
  if (Status st = bm25_format::SaveSegmentToFile(new_seg_path, built.value(),
                                                 idx->artifact_id(), snap_ts);
      !st.ok()) {
    new_sub.Close();
    return st;
  }

  const uint64_t new_min_vis_ts =
      std::max(idx->min_visible_snapshot_ts(), snap_ts);
  const TextIndexManifest man =
      MakeManifestForEntry(*entry, new_gen, snap_ts, new_min_vis_ts);
  if (Status st = bm25_format::SaveManifest(idx->artifact_dir(), man);
      !st.ok()) {
    std::error_code rm_ec;
    std::filesystem::remove(new_seg_path, rm_ec);
    new_sub.Close();
    return st;
  }

  auto seg_ptr = std::make_shared<const Bm25Segment>(std::move(built).value());
  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  if (!TryReserveWithLruEviction(seg_bytes, idx->index_id())) {
    new_sub.Close();
    // `resync_guard` transitions `RESYNCING -> EVICTED` and closes `sub_`.
    if (old_gen > 0 && old_gen != new_gen) {
      std::error_code rm_ec;
      std::filesystem::remove(
          bm25_format::SegmentFilePath(idx->artifact_dir(), old_gen), rm_ec);
    }
    return Status::Ok();
  }

  resync_guard.committed = true;
  const bool installed = idx->InstallResyncedSegment(
      std::move(seg_ptr), snap_ts, new_gen, seg_bytes, std::move(new_sub),
      new_min_vis_ts);
  if (installed && old_gen > 0 && old_gen != new_gen) {
    std::error_code rm_ec;
    std::filesystem::remove(
        bm25_format::SegmentFilePath(idx->artifact_dir(), old_gen), rm_ec);
  }
  return Status::Ok();
}

Status TextIndexManager::SyncOneIndex(const std::shared_ptr<TextIndex>& idx) {
  if (idx == nullptr || txn_mgr_ == nullptr) {
    return Status::Ok();
  }
  const TextIndexState st = idx->state();
  if (st == TextIndexState::DROPPING || st == TextIndexState::RELOADING) {
    return Status::Ok();
  }
  if (st == TextIndexState::EVICTED) {
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    // Re-check under `sync_mutex()` so we NEVER close a freshly reloaded
    // `READY` index's live `ChangeStream::Subscription`!
    if (idx->state() == TextIndexState::EVICTED) {
      idx->subscription().Close();
    }
    return Status::Ok();
  }

  ChangeStream* cs = txn_mgr_->change_stream();
  if (cs == nullptr) {
    return Status::Ok();
  }

  const uint64_t pre_poll_ts = txn_mgr_->CurrentTimestamp();
  bool needs_resync = false;
  {
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (idx->state() != TextIndexState::READY ||
        !idx->subscription().is_open()) {
      return Status::Ok();
    }

    std::vector<ChangeBatch> batches;
    uint64_t resync_ts = 0;
    for (;;) {
      batches.clear();
      const ChangePollStatus poll_st = cs->Poll(
          &idx->subscription(), /*timeout_ms=*/0, &batches, &resync_ts);
      if (poll_st == ChangePollStatus::TIMEOUT ||
          poll_st == ChangePollStatus::CLOSED) {
        break;
      }
      if (poll_st == ChangePollStatus::RESYNC_REQUIRED) {
        needs_resync = true;
        break;
      }

      for (const ChangeBatch& batch : batches) {
        for (const ChangeEvent& ev : batch.events) {
          if (ev.table_id == idx->table_id()) {
            if (Status ev_st = idx->ApplySingleEvent(ev, storage_);
                !ev_st.ok()) {
              // `ChangeStream::Poll` already advanced the cursor past `batch`
              // and earlier events in `batch` may have mutated `delta_`. Never
              // return early or advance `visible_ts` on a half-applied batch:
              // trigger an atomic snapshot resync instead.
              RSQL_LOG(OPS, WARN, "text_index_sync_batch_error_resync",
                       KV("index_id", idx->index_id()),
                       KV("artifact_id", idx->artifact_id()),
                       KV("err", ev_st.message()));
              needs_resync = true;
              break;
            }
            if (idx->state() == TextIndexState::EVICTED) {
              idx->subscription().Close();
              break;
            }
            if (idx->state() != TextIndexState::READY) {
              break;
            }
          }
        }
        if (needs_resync || idx->state() != TextIndexState::READY) {
          break;
        }
        idx->AdvanceVisibleTs(batch.max_commit_ts);
      }
      if (needs_resync || idx->state() != TextIndexState::READY) {
        break;
      }
    }
  }

  if (needs_resync) {
    return RebuildIndexFromCurrentSnapshot(idx);
  }

  if (idx->state() != TextIndexState::READY) {
    return Status::Ok();
  }

  const uint64_t cur_vis = idx->visible_ts();
  if (pre_poll_ts > cur_vis &&
      !txn_mgr_->HasTableWritesAfter(idx->table_id(), cur_vis)) {
    idx->AdvanceVisibleTs(pre_poll_ts);
  }

  if (idx->NeedsCompaction(config_.delta_merge_threshold,
                           config_.compaction_delete_ratio_threshold)) {
    const uint64_t safe_gc_ts =
        (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
    (void)CompactEligibleIndexes(safe_gc_ts, /*schedule_async=*/true);
  }
  return Status::Ok();
}

Status TextIndexManager::SyncAllNow() {
  const std::vector<std::shared_ptr<TextIndex>> all = SnapshotAllIndexes();
  Status first_err = Status::Ok();
  for (const auto& idx : all) {
    if (sync_driver_.IsStopped()) {
      break;
    }
    if (Status st = SyncOneIndex(idx); !st.ok() && first_err.ok()) {
      first_err = std::move(st);
    }
  }
  return first_err;
}

Status TextIndexManager::SyncIndexNow(uint32_t index_id) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr) {
    return Status::Ok();
  }
  return SyncOneIndex(idx);
}

void TextIndexManager::TriggerReloadIfEvicted(
    const std::shared_ptr<TextIndex>& idx) {
  if (idx == nullptr || sync_driver_.IsStopped()) {
    return;
  }
  if (!idx->TryBeginReload()) {
    return;
  }

  if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
    if (!sync_driver_.TrySubmitBackgroundTask(
            WorkloadTier::L1_INTERACTIVE,
            [this, idx]() { ReloadOneIndex(idx); }, kReloadFairKey,
            /*bypass_queue_cap=*/true)) {
      idx->AbortReloadToEvicted(/*backoff_ns=*/100'000'000ULL);
    }
    return;
  }

  if (sync_driver_.IsStopped()) {
    idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    return;
  }
  ReloadOneIndex(idx);
}

void TextIndexManager::ReloadOneIndex(const std::shared_ptr<TextIndex>& idx) {
  constexpr uint64_t kReloadFailBackoffNs = 1'000'000'000ULL;

  if (idx == nullptr || sync_driver_.IsStopped() || storage_ == nullptr ||
      txn_mgr_ == nullptr || catalog_ == nullptr) {
    if (idx != nullptr) {
      idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    }
    return;
  }

  auto table_res = catalog_->GetTableById(idx->table_id());
  const std::shared_ptr<const TableCatalogEntry> table =
      table_res.ok() ? std::move(table_res).value() : nullptr;
  const IndexCatalogEntry* entry = nullptr;
  if (table != nullptr) {
    for (const IndexCatalogEntry& e : table->indexes) {
      if (e.index_id == idx->index_id() && e.IsTextInverted() &&
          e.SidecarArtifactId() == idx->artifact_id()) {
        entry = &e;
        break;
      }
    }
  }
  if (table == nullptr || entry == nullptr ||
      !ValidateTextIndexColumns(*table, *entry)) {
    idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    return;
  }
  const std::vector<uint32_t> col_indices = ExtractKeyColIndices(*entry);
  idx->RefreshTable(table, col_indices);

  // Dekker fence: subscribe to `ChangeStream` strictly BEFORE sampling
  // `recovered_ts`.
  ChangeStream* cs = txn_mgr_->change_stream();
  ChangeStream::Subscription new_sub = (cs != nullptr)
                                           ? cs->Subscribe({table->table_id})
                                           : ChangeStream::Subscription{};
  if (cs != nullptr && !new_sub.is_open()) {
    idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    return;
  }
  struct SubGuard {
    ChangeStream::Subscription* sub = nullptr;
    ~SubGuard() noexcept {
      if (sub != nullptr && sub->is_open()) {
        sub->Close();
      }
    }
  } sub_guard{&new_sub};

  const uint64_t recovered_ts = (cs != nullptr) ? new_sub.attached_visible_ts()
                                                : txn_mgr_->CurrentTimestamp();
  const uint64_t history_low = storage_->FullHistoryTsLow();
  const uint64_t artifact_id = entry->SidecarArtifactId();
  const auto& dir = idx->artifact_dir();

  std::shared_ptr<const Bm25Segment> seg_ptr;
  uint64_t disk_applied_ts = 0;
  uint64_t disk_gen = 1;
  uint64_t min_vis_ts = idx->min_visible_snapshot_ts();
  bool loaded_from_disk = false;

  auto man_res = bm25_format::LoadManifest(dir);
  if (man_res.ok()) {
    const TextIndexManifest& man = man_res.value();
    const bool meta_ok = ManifestMatchesEntry(man, *entry);
    const bool history_ok = (man.applied_ts >= recovered_ts) ||
                            (man.applied_ts + 1u >= history_low);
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

  if (!loaded_from_disk) {
    if (sync_driver_.IsStopped() || idx->state() != TextIndexState::RELOADING) {
      idx->AbortReloadToEvicted(/*backoff_ns=*/0);
      return;
    }

    auto built = BuildSegmentFromSnapshot(
        *table, *entry, recovered_ts, [this, &idx]() -> Status {
          if (sync_driver_.IsStopped() ||
              idx->state() != TextIndexState::RELOADING) {
            return Status::Error(SqlState::QUERY_CANCELED,
                                 "text index reload aborted");
          }
          return Status::Ok();
        });
    if (!built.ok()) {
      idx->AbortReloadToEvicted(kReloadFailBackoffNs);
      return;
    }
    if (sync_driver_.IsStopped() || idx->state() != TextIndexState::RELOADING) {
      idx->AbortReloadToEvicted(/*backoff_ns=*/0);
      return;
    }

    const uint64_t prev_gen =
        std::max(idx->active_gen(),
                 man_res.ok() ? man_res.value().active_gen : uint64_t{0});
    const uint64_t next_gen = prev_gen + 1u;
    const auto spath = bm25_format::SegmentFilePath(dir, next_gen);
    if (Status st = bm25_format::SaveSegmentToFile(spath, built.value(),
                                                   artifact_id, recovered_ts);
        !st.ok()) {
      idx->AbortReloadToEvicted(kReloadFailBackoffNs);
      return;
    }

    min_vis_ts = std::max(min_vis_ts, recovered_ts);
    const TextIndexManifest man =
        MakeManifestForEntry(*entry, next_gen, recovered_ts, min_vis_ts);
    if (Status st = bm25_format::SaveManifest(dir, man); !st.ok()) {
      std::error_code rm_ec;
      std::filesystem::remove(spath, rm_ec);
      idx->AbortReloadToEvicted(kReloadFailBackoffNs);
      return;
    }
    if (prev_gen > 0) {
      std::error_code rm_ec;
      std::filesystem::remove(bm25_format::SegmentFilePath(dir, prev_gen),
                              rm_ec);
    }
    seg_ptr = std::make_shared<const Bm25Segment>(std::move(built).value());
    disk_applied_ts = recovered_ts;
    disk_gen = next_gen;
  }

  // Anti-thrash memory-cap pre-check BEFORE tail replay or sibling eviction.
  const uint64_t seg_bytes = seg_ptr->EstimatedMemoryBytes();
  const uint64_t budget_limit =
      (memory_pool_ != nullptr) ? memory_pool_->TextIndexLimitBytes() : 0u;
  if (budget_limit > 0 && seg_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "text_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("segment_bytes", seg_bytes),
             KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(kReloadFailBackoffNs);
    return;
  }

  // Off-lock Zero-WAL tail replay `(disk_applied_ts, recovered_ts]` into a
  // local `TextDeltaStore` BEFORE reserving/evicting siblings.
  TextDeltaStore local_delta;
  if (disk_applied_ts < recovered_ts) {
    if (Status st = ReplayDeltaTailIntoDeltaStore(idx, table, col_indices,
                                                  disk_applied_ts + 1u,
                                                  recovered_ts, &local_delta);
        !st.ok()) {
      idx->AbortReloadToEvicted(kReloadFailBackoffNs);
      return;
    }
  }

  const uint64_t delta_bytes = local_delta.EstimatedMemoryBytes();
  const uint64_t total_bytes = seg_bytes + delta_bytes;
  if (budget_limit > 0 && total_bytes > budget_limit) {
    RSQL_LOG(OPS, WARN, "text_index_reload_exceeds_budget",
             KV("index_id", idx->index_id()), KV("segment_bytes", seg_bytes),
             KV("delta_bytes", delta_bytes), KV("limit_bytes", budget_limit));
    idx->AbortReloadToEvicted(kReloadFailBackoffNs);
    return;
  }

  if (!TryReserveWithLruEviction(total_bytes, idx->index_id())) {
    idx->AbortReloadToEvicted(kReloadFailBackoffNs);
    return;
  }

  struct BytesGuard {
    RootMemoryPool* pool = nullptr;
    uint64_t bytes = 0;
    ~BytesGuard() noexcept {
      if (pool != nullptr && bytes > 0) {
        pool->ReleaseTextIndex(bytes);
      }
    }
  } bytes_guard{memory_pool_, total_bytes};

  if (sync_driver_.IsStopped() || idx->state() != TextIndexState::RELOADING) {
    idx->AbortReloadToEvicted(/*backoff_ns=*/0);
    return;
  }

  // Ownership of `total_bytes` and `new_sub` transfers atomically into
  // `InstallReloadedSegment` (which releases them cleanly on concurrent DROP).
  bytes_guard.bytes = 0;
  sub_guard.sub = nullptr;
  const bool installed = idx->InstallReloadedSegment(
      std::move(seg_ptr), std::move(local_delta), disk_applied_ts, recovered_ts,
      disk_gen, seg_bytes, delta_bytes, std::move(new_sub), min_vis_ts);
  if (installed) {
    RSQL_LOG(OPS, INFO, "text_index_reloaded", KV("index_id", idx->index_id()),
             KV("artifact_id", artifact_id),
             KV("loaded_from_disk", loaded_from_disk),
             KV("applied_ts", disk_applied_ts), KV("visible_ts", recovered_ts),
             KV("segment_bytes", seg_bytes), KV("delta_bytes", delta_bytes),
             KV("reload_count", idx->reload_count()));
    WakeSync();
  }
}

Result<bool> TextIndexManager::WaitForVisibleTs(
    uint32_t index_id, uint64_t expected_artifact_id, uint64_t target_ts,
    uint64_t timeout_ms, const SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr || idx->artifact_id() != expected_artifact_id) {
    return false;
  }
  const TextIndexState st = idx->state();
  if (st == TextIndexState::READY && idx->visible_ts() >= target_ts) {
    return true;
  }
  if (st == TextIndexState::EVICTED) {
    TriggerReloadIfEvicted(idx);
    if (idx->state() == TextIndexState::READY &&
        idx->visible_ts() >= target_ts) {
      return true;
    }
  } else if (st == TextIndexState::READY) {
    if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
      WakeSync();
    } else {
      (void)SyncOneIndex(idx);
    }
  } else if (st != TextIndexState::RELOADING) {
    return false;
  }

  auto caught_up =
      idx->WaitForVisibleTs(target_ts, timeout_ms, activity, cancel_flag);
  if (!caught_up.ok()) {
    return caught_up.status();
  }
  if (caught_up.value()) {
    return true;
  }

  // If reload finished right before the deadline but `visible_ts` still lags
  // `target_ts`, wake live sync and check once more.
  if (idx->state() == TextIndexState::READY && idx->visible_ts() < target_ts) {
    if (scheduler_ != nullptr && !scheduler_->IsStopping()) {
      WakeSync();
    } else {
      (void)SyncOneIndex(idx);
    }
    return idx->visible_ts() >= target_ts;
  }
  return false;
}

Status TextIndexManager::CompactIndex(uint32_t index_id, uint64_t safe_gc_ts,
                                      bool force) {
  auto idx = GetIndex(index_id);
  if (idx == nullptr || idx->state() != TextIndexState::READY) {
    return Status::Ok();
  }
  std::lock_guard<std::mutex> slk(idx->sync_mutex());
  Status st = idx->CompactAndCheckpoint(safe_gc_ts, force);
  if (idx->state() == TextIndexState::EVICTED) {
    idx->subscription().Close();
  }
  return st;
}

Status TextIndexManager::CompactEligible(uint64_t safe_gc_ts,
                                         bool schedule_async) {
  if (sync_driver_.IsStopped()) {
    return Status::Ok();
  }
  if (schedule_async && scheduler_ != nullptr && !scheduler_->IsStopping()) {
    (void)sync_driver_.ScheduleCompactionIfIdle(safe_gc_ts);
    return Status::Ok();
  }

  const std::vector<std::shared_ptr<TextIndex>> all = SnapshotAllIndexes();
  Status first_err = Status::Ok();
  for (const auto& idx : all) {
    if (sync_driver_.IsStopped() || idx == nullptr ||
        idx->state() != TextIndexState::READY) {
      continue;
    }
    if (!idx->NeedsCompaction(config_.delta_merge_threshold,
                              config_.compaction_delete_ratio_threshold)) {
      continue;
    }
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (Status st = idx->CompactAndCheckpoint(safe_gc_ts, /*force=*/false);
        !st.ok() && first_err.ok()) {
      first_err = std::move(st);
    }
    if (idx->state() == TextIndexState::EVICTED) {
      idx->subscription().Close();
    }
  }
  return first_err;
}

Status TextIndexManager::FlushAll() {
  if (Status st = SyncAllNow(); !st.ok()) {
    return st;
  }
  const uint64_t safe_gc_ts =
      (storage_ != nullptr) ? storage_->FullHistoryTsLow() : 0u;
  const std::vector<std::shared_ptr<TextIndex>> all = SnapshotAllIndexes();
  Status first_err = Status::Ok();
  for (const auto& idx : all) {
    if (idx == nullptr || idx->state() != TextIndexState::READY) {
      continue;
    }
    std::lock_guard<std::mutex> slk(idx->sync_mutex());
    if (Status st = idx->CompactAndCheckpoint(safe_gc_ts, /*force=*/true);
        !st.ok() && first_err.ok()) {
      first_err = std::move(st);
    }
    if (idx->state() == TextIndexState::EVICTED) {
      idx->subscription().Close();
    }
  }
  return first_err;
}

uint64_t TextIndexManager::MinDurableAppliedTs() const noexcept {
  std::shared_lock<std::shared_mutex> lk(registry_mu_);
  uint64_t min_ts = std::numeric_limits<uint64_t>::max();
  for (const auto& [iid, idx] : indexes_) {
    (void)iid;
    if (idx != nullptr && idx->state() == TextIndexState::READY) {
      min_ts = std::min(min_ts, idx->applied_ts());
    }
  }
  return min_ts;
}

std::vector<TextIndexTelemetryRow> TextIndexManager::GetTelemetryRows() const {
  const uint64_t cur_ts =
      (txn_mgr_ != nullptr) ? txn_mgr_->CurrentTimestamp() : 0u;
  std::vector<std::shared_ptr<TextIndex>> all = SnapshotAllIndexes();
  std::sort(all.begin(), all.end(),
            [](const std::shared_ptr<TextIndex>& a,
               const std::shared_ptr<TextIndex>& b) noexcept {
              return a->index_id() < b->index_id();
            });

  std::vector<TextIndexTelemetryRow> rows;
  rows.reserve(all.size());
  for (const auto& idx : all) {
    rows.push_back(idx->GetTelemetryRow(cur_ts));
  }
  return rows;
}

}  // namespace rocksql
