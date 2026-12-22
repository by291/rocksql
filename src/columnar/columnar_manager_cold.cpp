// =============================================================================
// columnar/columnar_manager_cold.cpp — Tiered Cold Lookup & Cold Segment Builds
// =============================================================================
//
// Implements `ColumnarManager`'s Stage 2B tiered-cold storage operations:
//   - `LookupColdRowByPk()` (RYOW + `S_patch` + cold-tombstone short-circuit +
//     per-segment PK ZoneMap -> lazy Blocked PK Bloom -> Mini-Block lookup)
//   - `BuildColdSegmentsFromRowStore()` (streaming PK-ascending seal when
//     `columnar_order_by` is unset, or spillable `PaxClusteringSorter` when set)
//   - `BuildColdSegmentsFromColdMerged()` (cold patch re-compaction merging
//     visible `.pax` segments with `S_patch`, with O(1)-RAM probe fallback when
//     `S_patch` exceeds `max_in_memory_patch_bytes`).
// =============================================================================

#include "columnar/columnar_manager.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/pax_clustering_sorter.hpp"
#include "columnar/pax_codec.hpp"
#include "columnar/pax_segment_reader.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/base/atomic_file.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "storage/storage_access.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Byte width of `[0x01][storage_id: 4B BE][0x00]` table logical-key prefix.
constexpr size_t kTableKeyPrefixBytes = 6;

[[nodiscard]] uint64_t EstimateRowUncompressedBytes(
    std::string_view pk_bytes, std::span<const Value> values) noexcept {
  uint64_t bytes = pk_bytes.size() + 16u;
  for (const Value& v : values) {
    if (v.IsNull()) {
      bytes += 1u;
      continue;
    }
    switch (v.Type().id) {
      case TypeId::BOOLEAN:
        bytes += 1u;
        break;
      case TypeId::INT4:
      case TypeId::DATE:
        bytes += 4u;
        break;
      case TypeId::INT8:
      case TypeId::FLOAT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
        bytes += 8u;
        break;
      case TypeId::NUMERIC:
      case TypeId::UUID:
      case TypeId::INTERVAL:
        bytes += 16u;
        break;
      case TypeId::TEXT:
        bytes += v.GetText().size() + 8u;
        break;
      case TypeId::BYTEA:
        bytes += v.GetBytea().size() + 8u;
        break;
      case TypeId::JSONB:
        bytes += v.GetJsonb().size() + 8u;
        break;
      case TypeId::JSONPATH:
        bytes += v.GetJsonpath().size() + 8u;
        break;
      case TypeId::VECTOR:
        bytes += v.GetVectorBytes().size() + 8u;
        break;
      case TypeId::GEOMETRY:
        bytes += v.GetGeometryBytes().size() + 8u;
        break;
      default:
        bytes += 32u;
        break;
    }
  }
  return bytes;
}

// Builds `PaxWriterOptions` for an authoritative cold `.pax` segment
// (`uses_ledger_commit_ts = true`, `fsync_on_finish = true`, atomic rename).
[[nodiscard]] PaxWriterOptions BuildColdPaxWriterOptions(
    const TableCatalogEntry& table, bool enable_ts_codecs) {
  PaxWriterOptions opts;
  opts.row_group_target_rows = kDefaultRowGroupRows;
  opts.mini_block_rows = kMiniBlockRows;
  opts.compression = ColumnarCompression::ZSTD;
  opts.fsync_on_finish = true;
  opts.atomic_rename = true;
  opts.uses_ledger_commit_ts = true;
  opts.enable_ts_codecs = enable_ts_codecs;

  if (table.columnar_options.has_value()) {
    const ColumnarStorageOptions& col_opts = *table.columnar_options;
    if (col_opts.row_group_target_rows > 0) {
      opts.row_group_target_rows = col_opts.row_group_target_rows;
    }
    opts.compression = col_opts.compression;

    // Validate `order_by_col_ids` against surviving columns; when unset,
    // stream directly in native `cf_data` PK ascending order (zero sort cost).
    if (!col_opts.order_by_col_ids.empty() &&
        col_opts.order_by_col_ids.size() == col_opts.order_by_desc.size()) {
      bool all_present = true;
      for (uint32_t cid : col_opts.order_by_col_ids) {
        bool found = false;
        for (const ColumnDef& col : table.columns) {
          if (col.col_id == cid) {
            found = true;
            break;
          }
        }
        if (!found) {
          all_present = false;
          break;
        }
      }
      if (all_present) {
        opts.order_by_col_ids = col_opts.order_by_col_ids;
        opts.order_by_desc = col_opts.order_by_desc;
        opts.is_sorted = true;
      }
    }
  }

  return opts;
}

// Streams decoded rows into one or more target-sized immutable `.pax` files
// inside `artifact_dir`, automatically splitting at `target_segment_rows` or
// `target_segment_bytes` and unlinking all created files on abort/error.
class ColdSegmentStreamBuilder {
 public:
  ColdSegmentStreamBuilder(std::shared_ptr<const TableCatalogEntry> table,
                           std::string artifact_dir,
                           PaxWriterOptions writer_opts,
                           uint64_t* next_segment_id_io, Catalog* catalog,
                           uint64_t target_segment_rows,
                           uint64_t target_segment_bytes,
                           RootMemoryPool* memory_pool)
      : table_(std::move(table)),
        artifact_dir_(std::move(artifact_dir)),
        writer_opts_(std::move(writer_opts)),
        next_segment_id_io_(next_segment_id_io),
        catalog_(catalog),
        target_segment_rows_(target_segment_rows),
        target_segment_bytes_(target_segment_bytes),
        memory_pool_(memory_pool) {}

  ~ColdSegmentStreamBuilder() noexcept {
    if (!committed_) {
      AbortAndUnlinkAll();
    }
  }

  [[nodiscard]] Status AppendRow(std::string_view pk_bytes,
                                 std::span<const Value> values) {
    if (writer_ == nullptr) {
      if (Status st = OpenNextWriter(); !st.ok()) {
        return st;
      }
    }

    if (Status st = writer_->AppendRow(pk_bytes, /*commit_ts=*/0, values);
        !st.ok()) {
      return st;
    }

    cur_est_bytes_ += EstimateRowUncompressedBytes(pk_bytes, values);

    const bool hit_rows =
        (target_segment_rows_ > 0 &&
         writer_->total_rows_written() >= target_segment_rows_);
    const bool hit_bytes =
        (target_segment_bytes_ > 0 && cur_est_bytes_ >= target_segment_bytes_);
    if (hit_rows || hit_bytes) {
      return FinishCurrentWriter();
    }
    return Status::Ok();
  }

  [[nodiscard]] Result<std::vector<BuiltColdSegment>> FinishAll() {
    if (writer_ != nullptr) {
      if (writer_->total_rows_written() > 0) {
        if (Status st = FinishCurrentWriter(); !st.ok()) {
          return st;
        }
      } else {
        writer_->Abort();
        writer_.reset();
      }
    }

    committed_ = true;
    return std::move(built_);
  }

  void AbortAndUnlinkAll() noexcept {
    if (writer_ != nullptr) {
      writer_->Abort();
      writer_.reset();
    }
    std::error_code ec;
    for (const BuiltColdSegment& seg : built_) {
      if (!seg.full_path.empty()) {
        fs::remove(seg.full_path, ec);
      }
    }
    built_.clear();
  }

 private:
  [[nodiscard]] Status OpenNextWriter() {
    if (next_segment_id_io_ != nullptr) {
      cur_seg_id_ = (*next_segment_id_io_)++;
    } else if (catalog_ != nullptr) {
      auto sid_res = catalog_->AllocatePaxSegmentId();
      if (!sid_res.ok()) {
        return sid_res.status();
      }
      cur_seg_id_ = sid_res.value();
    } else {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ColdSegmentStreamBuilder: missing segment ID allocator");
    }
    cur_pax_filename_ = FormatPaxFilename(cur_seg_id_);
    cur_full_path_ = (fs::path(artifact_dir_) / cur_pax_filename_).string();
    cur_est_bytes_ = 0;

    writer_ = std::make_unique<PaxSegmentWriter>(
        table_, cur_seg_id_, cur_full_path_, writer_opts_, memory_pool_);
    return writer_->Open();
  }

  [[nodiscard]] Status FinishCurrentWriter() {
    if (writer_ == nullptr) {
      return Status::Ok();
    }
    auto meta_res = writer_->Finish();
    writer_.reset();
    if (!meta_res.ok()) {
      return meta_res.status();
    }

    built_.push_back(BuiltColdSegment{
        .segment_id = cur_seg_id_,
        .pax_filename = std::move(cur_pax_filename_),
        .full_path = std::move(cur_full_path_),
        .meta = std::move(meta_res).value(),
    });
    cur_est_bytes_ = 0;
    return Status::Ok();
  }

  std::shared_ptr<const TableCatalogEntry> table_;
  std::string artifact_dir_;
  PaxWriterOptions writer_opts_;
  uint64_t* next_segment_id_io_ = nullptr;
  Catalog* catalog_ = nullptr;
  uint64_t target_segment_rows_ = 0;
  uint64_t target_segment_bytes_ = 0;
  RootMemoryPool* memory_pool_ = nullptr;

  std::unique_ptr<PaxSegmentWriter> writer_;
  uint64_t cur_seg_id_ = 0;
  std::string cur_pax_filename_;
  std::string cur_full_path_;
  uint64_t cur_est_bytes_ = 0;
  std::vector<BuiltColdSegment> built_;
  bool committed_ = false;
};

[[nodiscard]] Status CheckBuildCancelAndYield(
    uint64_t* counter, const std::atomic<bool>* mgr_stop,
    const ColdSegmentBuildOptions& opts, CooperativeScheduler* scheduler) {
  if (((*counter)++ & 255u) != 0) {
    return Status::Ok();
  }
  if (mgr_stop != nullptr && mgr_stop->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::ADMIN_SHUTDOWN,
                         "database is shutting down during cold segment build");
  }
  if (opts.stop_flag != nullptr &&
      opts.stop_flag->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "cold segment build canceled");
  }
  if (opts.cancel_check) {
    if (Status st = opts.cancel_check(); !st.ok()) {
      return st;
    }
  }
  if (scheduler != nullptr &&
      scheduler->ShouldYieldFast(WorkloadTier::L2_OLAP)) {
    scheduler->YieldIfHigherPriorityWaiting(WorkloadTier::L2_OLAP, nullptr,
                                            opts.stop_flag);
  }
  return Status::Ok();
}

}  // namespace

// =============================================================================
// AppendOnlySegmentStream — Streaming Direct-to-PAX Writer (Stage 2C)
// =============================================================================

struct AppendOnlySegmentStream::Impl {
  std::shared_ptr<const TableCatalogEntry> table;
  std::string artifact_dir;
  ColdSegmentBuildOptions opts;
  bool do_sort = false;
  ArtifactIoGate::ScopedWriteGuard io_guard;
  std::unique_ptr<PaxClusteringSorter> sorter;
  std::unique_ptr<ColdSegmentStreamBuilder> stream_builder;
  uint64_t rows_appended = 0;
  bool finished = false;

  ~Impl() noexcept {
    if (!finished) {
      AbortAndUnlinkAll();
    }
  }

  void AbortAndUnlinkAll() noexcept {
    sorter.reset();
    if (stream_builder != nullptr) {
      stream_builder->AbortAndUnlinkAll();
      stream_builder.reset();
    }
    io_guard.Release();
  }
};

AppendOnlySegmentStream::AppendOnlySegmentStream(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

AppendOnlySegmentStream::~AppendOnlySegmentStream() noexcept = default;

AppendOnlySegmentStream::AppendOnlySegmentStream(
    AppendOnlySegmentStream&&) noexcept = default;

AppendOnlySegmentStream& AppendOnlySegmentStream::operator=(
    AppendOnlySegmentStream&&) noexcept = default;

Status AppendOnlySegmentStream::AppendRow(std::string_view rowid_pk_bytes,
                                          std::span<const Value> full_row) {
  if (impl_ == nullptr || impl_->finished || impl_->stream_builder == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlySegmentStream::AppendRow called on closed stream");
  }
  if (impl_->do_sort && impl_->sorter != nullptr) {
    if (Status st =
            impl_->sorter->AppendRow(rowid_pk_bytes, /*commit_ts=*/0, full_row);
        !st.ok()) {
      return st;
    }
  } else {
    if (Status st = impl_->stream_builder->AppendRow(rowid_pk_bytes, full_row);
        !st.ok()) {
      return st;
    }
  }
  ++impl_->rows_appended;
  return Status::Ok();
}

Result<std::vector<BuiltColdSegment>> AppendOnlySegmentStream::FinishAll() {
  if (impl_ == nullptr || impl_->finished || impl_->stream_builder == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "AppendOnlySegmentStream::FinishAll called on closed stream");
  }

  if (impl_->do_sort && impl_->sorter != nullptr &&
      impl_->sorter->total_rows() > 0) {
    Status drain_st = impl_->sorter->DrainToCallback(
        [&](std::string_view pk_bytes, uint64_t /*commit_ts*/,
            std::span<const Value> values, PaxSortRowOrigin /*origin*/) {
          return impl_->stream_builder->AppendRow(pk_bytes, values);
        });
    if (!drain_st.ok()) {
      impl_->AbortAndUnlinkAll();
      return drain_st;
    }
    impl_->sorter.reset();
  }

  auto built_res = impl_->stream_builder->FinishAll();
  if (!built_res.ok()) {
    impl_->AbortAndUnlinkAll();
    return built_res.status();
  }

  std::vector<BuiltColdSegment> segments = std::move(built_res).value();
  if (!segments.empty()) {
    if (Status sync_st = atomic_file::FsyncDirectory(impl_->artifact_dir);
        !sync_st.ok()) {
      std::error_code ec;
      for (const BuiltColdSegment& seg : segments) {
        if (!seg.full_path.empty()) {
          fs::remove(seg.full_path, ec);
        }
      }
      impl_->stream_builder.reset();
      impl_->finished = true;
      impl_->io_guard.Release();
      return sync_st;
    }
  }

  impl_->finished = true;
  impl_->io_guard.Release();
  return segments;
}

void AppendOnlySegmentStream::AbortAndUnlinkAll() noexcept {
  if (impl_ != nullptr) {
    impl_->AbortAndUnlinkAll();
    impl_->finished = true;
  }
}

uint64_t AppendOnlySegmentStream::rows_appended() const noexcept {
  return (impl_ != nullptr) ? impl_->rows_appended : 0u;
}

// =============================================================================
// Unified Cold Row PK Lookup
// =============================================================================

Result<ColdPkLookupResult> ColumnarManager::LookupColdRowByPk(
    const TableCatalogEntry& table, const Transaction* txn, uint64_t read_ts,
    std::string_view raw_pk_bytes, std::span<const uint32_t> needed_col_indices,
    bool include_statement, ScanReadOptions read_opts) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::LookupColdRowByPk: null transaction");
  }

  // Resolve the historical `storage_id` valid for `read_ts` so older
  // `REPEATABLE READ` / `SERIALIZABLE` snapshots read their exact pre-seal or
  // pre-compaction `S_old` / `S_patch` prefix cleanly.
  const uint32_t read_sid = table.effective_storage_id_for_read_ts(read_ts);
  txn->RecordStorageTableMapping(read_sid, table.table_id);

  std::string logical_pk_key = KeyCodec::EncodeTablePrefix(read_sid);
  logical_pk_key.append(raw_pk_bytes.data(), raw_pk_bytes.size());

  // Layer 1 & 2: RYOW (`stmt_` when `include_statement` + `committed_`) and
  // `S_patch` in RocksDB at `read_ts` (also registers SSI point SIRead lock).
  auto patch_res = include_statement
                       ? txn->GetIncludingStatement(logical_pk_key)
                       : txn->Get(logical_pk_key, read_opts);
  if (!patch_res.ok()) {
    return patch_res.status();
  }

  if (patch_res.value().has_value()) {
    const std::string& raw_val = *patch_res.value();
    if (RowCodec::IsColdPatchTombstone(raw_val)) {
      return ColdPkLookupResult{
          .status = ColdPkLookupStatus::TOMBSTONED_IN_PATCH,
      };
    }

    ColdPkLookupResult out;
    out.status = ColdPkLookupStatus::FOUND_IN_PATCH;
    out.raw_row_value = raw_val;

    if (!needed_col_indices.empty()) {
      TxnToastResolver toast_resolver(txn, include_statement, read_opts);
      auto dec_res =
          DecodeTableRow(table, raw_val, needed_col_indices, &toast_resolver);
      if (!dec_res.ok()) {
        return dec_res.status();
      }
      out.decoded_needed = std::move(dec_res).value();
    }
    return out;
  }

  // Layer 3: Visible authoritative cold `.pax` segments at `read_ts`.
  // When `read_ts` falls inside a historical `HOT` period (prior to initial
  // seal or between a thaw and a subsequent re-seal), `PinLedgerSegments`
  // naturally returns 0 active segments and this lookup returns `NOT_FOUND`.
  if (table.pax_ledger_artifact_id == 0) {
    return ColdPkLookupResult{
        .status = ColdPkLookupStatus::NOT_FOUND,
    };
  }

  auto pinned_res =
      PinLedgerSegments(table.pax_ledger_artifact_id, read_ts, txn);
  if (!pinned_res.ok()) {
    return pinned_res.status();
  }

  PaxDecodeScratch scratch;
  for (const PinnedLedgerSegment& seg : pinned_res.value()) {
    if (seg.reader == nullptr) {
      continue;
    }

    auto match_res = seg.reader->LookupRowByPk(table, raw_pk_bytes, read_ts,
                                               seg.entry.created_commit_ts,
                                               needed_col_indices, &scratch);
    if (!match_res.ok()) {
      return match_res.status();
    }

    if (match_res.value().found) {
      ColdPkLookupResult out;
      out.status = ColdPkLookupStatus::FOUND_IN_COLD_PAX;
      out.decoded_needed = std::move(match_res.value().values);
      out.commit_ts = match_res.value().commit_ts;
      return out;
    }
  }

  return ColdPkLookupResult{
      .status = ColdPkLookupStatus::NOT_FOUND,
  };
}

// =============================================================================
// Authoritative Cold Segment Builders (Seal & Cold Patch Re-Compaction)
// =============================================================================

Result<std::vector<BuiltColdSegment>>
ColumnarManager::BuildColdSegmentsFromRowStore(
    const std::shared_ptr<const TableCatalogEntry>& table,
    uint32_t source_storage_id, uint64_t artifact_id, uint64_t snapshot_ts,
    uint64_t* next_segment_id_io, const ColdSegmentBuildOptions& opts) {
  if (table == nullptr || source_storage_id == 0 || artifact_id == 0 ||
      (next_segment_id_io == nullptr && catalog_ == nullptr)) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "ColumnarManager::BuildColdSegmentsFromRowStore: invalid argument");
  }
  if (storage_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::BuildColdSegmentsFromRowStore: missing storage");
  }

  const std::string artifact_dir = ReplicaDirPath(artifact_id);
  if (artifact_dir.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::BuildColdSegmentsFromRowStore: empty data_dir");
  }

  // Guard directory creation and all `.pax` / sorter spill writes against
  // concurrent deferred reclamation of `artifact_id`.
  ArtifactIoGate::ScopedWriteGuard io_guard =
      artifact_io_gate_->TryBeginWrite(artifact_id);
  if (!io_guard) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "ColumnarManager::BuildColdSegmentsFromRowStore: "
                         "artifact was retired");
  }

  std::error_code ec;
  fs::create_directories(artifact_dir, ec);
  if (ec) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::BuildColdSegmentsFromRowStore: failed to create "
        "{}: {}",
        artifact_dir, ec.message());
  }

  const std::string prefix = KeyCodec::EncodeTablePrefix(source_storage_id);
  const std::string prefix_end = KeyCodec::PrefixUpperBound(prefix);
  auto iter = storage_->NewStorageIterator(prefix, snapshot_ts, prefix,
                                           prefix_end, kOlapScanReadOptions,
                                           ScanDirection::FORWARD);
  if (iter == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::BuildColdSegmentsFromRowStore: null iterator");
  }

  const size_t ncols = table->columns.size();
  std::vector<LogicalType> full_schema;
  std::vector<uint32_t> all_indices;
  full_schema.reserve(ncols);
  all_indices.reserve(ncols);
  for (size_t i = 0; i < ncols; ++i) {
    full_schema.push_back(table->columns[i].type);
    all_indices.push_back(static_cast<uint32_t>(i));
  }

  const PaxWriterOptions writer_opts =
      BuildColdPaxWriterOptions(*table, enable_ts_codecs());
  const bool do_sort =
      writer_opts.is_sorted && !writer_opts.order_by_col_ids.empty();

  std::unique_ptr<PaxClusteringSorter> sorter;
  if (do_sort) {
    PaxClusteringSortOptions sort_opts;
    sort_opts.order_by_col_ids = writer_opts.order_by_col_ids;
    sort_opts.order_by_desc = writer_opts.order_by_desc;
    sort_opts.spill_dir = artifact_dir;
    sort_opts.memory_pool = memory_pool_;
    sort_opts.scheduler = scheduler_;
    sort_opts.stop_flag = opts.stop_flag != nullptr
                              ? opts.stop_flag
                              : &sync_driver_.stopped_flag();
    sorter = std::make_unique<PaxClusteringSorter>(table, std::move(sort_opts));
    if (Status st = sorter->Init(); !st.ok()) {
      return st;
    }
  }

  ColdSegmentStreamBuilder stream_builder(
      table, artifact_dir, writer_opts, next_segment_id_io, catalog_,
      opts.target_segment_rows, opts.target_segment_bytes, memory_pool_);

  SnapshotToastResolver toast_resolver(storage_, snapshot_ts,
                                       kOlapScanReadOptions);
  uint64_t yield_counter = 0;

  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    if (Status st = CheckBuildCancelAndYield(
            &yield_counter, &sync_driver_.stopped_flag(), opts, scheduler_);
        !st.ok()) {
      return st;
    }

    const std::string_view key = iter->Key();
    if (key.size() < kTableKeyPrefixBytes) {
      continue;
    }
    const std::string_view raw_val = iter->Value();
    if (RowCodec::IsColdPatchTombstone(raw_val)) {
      continue;
    }

    const std::string_view pk_bytes = key.substr(kTableKeyPrefixBytes);
    auto dec_res = DecodeTableRow(*table, raw_val, full_schema, all_indices,
                                  &toast_resolver);
    if (!dec_res.ok()) {
      return dec_res.status();
    }

    if (do_sort) {
      if (Status st =
              sorter->AppendRow(pk_bytes, /*commit_ts=*/0, dec_res.value());
          !st.ok()) {
        return st;
      }
    } else {
      if (Status st = stream_builder.AppendRow(pk_bytes, dec_res.value());
          !st.ok()) {
        return st;
      }
    }
  }

  if (Status iter_st = iter->status(); !iter_st.ok()) {
    return iter_st;
  }

  if (do_sort && sorter->total_rows() > 0) {
    Status drain_st = sorter->DrainToCallback(
        [&](std::string_view pk_bytes, uint64_t /*commit_ts*/,
            std::span<const Value> values, PaxSortRowOrigin /*origin*/) {
          return stream_builder.AppendRow(pk_bytes, values);
        });
    if (!drain_st.ok()) {
      return drain_st;
    }
  }

  auto built_res = stream_builder.FinishAll();
  if (!built_res.ok()) {
    return built_res.status();
  }
  if (!built_res.value().empty()) {
    if (Status sync_st = atomic_file::FsyncDirectory(artifact_dir);
        !sync_st.ok()) {
      std::error_code rm_ec;
      for (const BuiltColdSegment& seg : built_res.value()) {
        if (!seg.full_path.empty()) {
          fs::remove(seg.full_path, rm_ec);
        }
      }
      return sync_st;
    }
  }
  return built_res;
}

Result<std::vector<BuiltColdSegment>>
ColumnarManager::BuildColdSegmentsFromColdMerged(
    const std::shared_ptr<const TableCatalogEntry>& table,
    uint32_t patch_storage_id, uint64_t artifact_id, uint64_t snapshot_ts,
    uint64_t* next_segment_id_io, const ColdSegmentBuildOptions& opts) {
  if (table == nullptr || patch_storage_id == 0 || artifact_id == 0 ||
      (next_segment_id_io == nullptr && catalog_ == nullptr)) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "ColumnarManager::BuildColdSegmentsFromColdMerged: invalid argument");
  }
  if (storage_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::BuildColdSegmentsFromColdMerged: missing storage");
  }

  const std::string artifact_dir = ReplicaDirPath(artifact_id);
  if (artifact_dir.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::BuildColdSegmentsFromColdMerged: empty data_dir");
  }

  // Guard directory creation and all `.pax` / sorter spill writes against
  // concurrent deferred reclamation of `artifact_id`.
  ArtifactIoGate::ScopedWriteGuard io_guard =
      artifact_io_gate_->TryBeginWrite(artifact_id);
  if (!io_guard) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "ColumnarManager::BuildColdSegmentsFromColdMerged: "
                         "artifact was retired");
  }

  std::error_code ec;
  fs::create_directories(artifact_dir, ec);
  if (ec) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::BuildColdSegmentsFromColdMerged: failed to create "
        "{}: {}",
        artifact_dir, ec.message());
  }

  // 1. Pin all currently visible cold `.pax` segments at `snapshot_ts`.
  auto pinned_res =
      PinLedgerSegments(artifact_id, snapshot_ts, /*txn=*/nullptr);
  if (!pinned_res.ok()) {
    return pinned_res.status();
  }
  const std::vector<PinnedLedgerSegment> pinned_segments =
      std::move(pinned_res).value();

  // 2. Scan `0x01[patch_storage_id]` at `snapshot_ts` to collect suppressed
  //    PKs (`kColdPatchTombstone` or overwritten live rows). If the key set
  //    exceeds `opts.max_in_memory_patch_bytes`, switch cleanly to O(1)-RAM
  //    `StorageIterator::Seek` suppression probes.
  const std::string patch_prefix =
      KeyCodec::EncodeTablePrefix(patch_storage_id);
  const std::string patch_prefix_end = KeyCodec::PrefixUpperBound(patch_prefix);

  bool streaming_patch_probe = false;
  bool any_patch_entries = false;
  ankerl::unordered_dense::set<std::string> suppressed_pks;
  uint64_t tracked_set_bytes = 0;
  uint64_t yield_counter = 0;

  {
    auto patch_scan = storage_->NewStorageIterator(
        patch_prefix, snapshot_ts, patch_prefix, patch_prefix_end,
        kOlapScanReadOptions, ScanDirection::FORWARD);
    if (patch_scan == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ColumnarManager::BuildColdSegmentsFromColdMerged: null patch "
          "iterator");
    }

    for (patch_scan->SeekToFirst(); patch_scan->Valid(); patch_scan->Next()) {
      if (Status st = CheckBuildCancelAndYield(
              &yield_counter, &sync_driver_.stopped_flag(), opts, scheduler_);
          !st.ok()) {
        return st;
      }

      const std::string_view key = patch_scan->Key();
      if (key.size() < kTableKeyPrefixBytes) {
        continue;
      }
      any_patch_entries = true;
      const std::string_view pk_bytes = key.substr(kTableKeyPrefixBytes);
      tracked_set_bytes += pk_bytes.size() + sizeof(std::string) + 16u;

      if (opts.max_in_memory_patch_bytes > 0 &&
          tracked_set_bytes > opts.max_in_memory_patch_bytes) {
        suppressed_pks.clear();
        streaming_patch_probe = true;
        break;
      }
      suppressed_pks.emplace(pk_bytes.data(), pk_bytes.size());
    }

    if (!streaming_patch_probe) {
      if (Status st = patch_scan->status(); !st.ok()) {
        return st;
      }
    }
  }

  std::unique_ptr<StorageIterator> patch_probe_iter;
  if (streaming_patch_probe) {
    patch_probe_iter = storage_->NewStorageIterator(
        patch_prefix, snapshot_ts, patch_prefix, patch_prefix_end,
        kOltpScanReadOptions, ScanDirection::FORWARD);
    if (patch_probe_iter == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ColumnarManager::BuildColdSegmentsFromColdMerged: null probe "
          "iterator");
    }
  }

  const size_t ncols = table->columns.size();
  std::vector<LogicalType> full_schema;
  std::vector<uint32_t> all_indices;
  full_schema.reserve(ncols);
  all_indices.reserve(ncols);
  for (size_t i = 0; i < ncols; ++i) {
    full_schema.push_back(table->columns[i].type);
    all_indices.push_back(static_cast<uint32_t>(i));
  }

  const PaxWriterOptions writer_opts =
      BuildColdPaxWriterOptions(*table, enable_ts_codecs());
  const bool do_sort =
      writer_opts.is_sorted && !writer_opts.order_by_col_ids.empty();

  std::unique_ptr<PaxClusteringSorter> sorter;
  if (do_sort) {
    PaxClusteringSortOptions sort_opts;
    sort_opts.order_by_col_ids = writer_opts.order_by_col_ids;
    sort_opts.order_by_desc = writer_opts.order_by_desc;
    sort_opts.spill_dir = artifact_dir;
    sort_opts.memory_pool = memory_pool_;
    sort_opts.scheduler = scheduler_;
    sort_opts.stop_flag = opts.stop_flag != nullptr
                              ? opts.stop_flag
                              : &sync_driver_.stopped_flag();
    sorter = std::make_unique<PaxClusteringSorter>(table, std::move(sort_opts));
    if (Status st = sorter->Init(); !st.ok()) {
      return st;
    }
  }

  ColdSegmentStreamBuilder stream_builder(
      table, artifact_dir, writer_opts, next_segment_id_io, catalog_,
      opts.target_segment_rows, opts.target_segment_bytes, memory_pool_);

  auto emit_row = [&](std::string_view pk_bytes,
                      std::span<const Value> values) -> Status {
    if (do_sort) {
      return sorter->AppendRow(pk_bytes, /*commit_ts=*/0, values);
    }
    return stream_builder.AppendRow(pk_bytes, values);
  };

  // 3. Stream surviving rows from every visible cold `.pax` segment.
  PaxDecodeScratch scratch;
  Vector pk_vec(LogicalType{TypeId::BYTEA}, kMiniBlockRows);
  UnifiedVectorFormat pk_fmt;
  std::vector<Vector> col_vecs;
  col_vecs.reserve(ncols);
  for (size_t c = 0; c < ncols; ++c) {
    col_vecs.emplace_back(table->columns[c].type, kMiniBlockRows);
  }
  std::vector<Value> row_vals(ncols);
  std::string probe_key_buf;
  SelectionVector sel;

  for (const PinnedLedgerSegment& seg : pinned_segments) {
    if (seg.reader == nullptr) {
      continue;
    }

    const uint32_t rg_count = seg.reader->RowGroupCount();
    for (uint32_t rg_idx = 0; rg_idx < rg_count; ++rg_idx) {
      const RowGroupMeta& rg = seg.reader->RowGroup(rg_idx);
      const uint32_t mb_count = rg.MiniBlockCount();

      for (uint32_t mb_idx = 0; mb_idx < mb_count; ++mb_idx) {
        if (Status st = CheckBuildCancelAndYield(
                &yield_counter, &sync_driver_.stopped_flag(), opts, scheduler_);
            !st.ok()) {
          return st;
        }

        if (Status st = seg.reader->DecodeMiniBlockPkBytes(
                rg_idx, mb_idx, &pk_vec, nullptr, 0, nullptr, &scratch);
            !st.ok()) {
          return st;
        }

        const uint64_t mb_start =
            static_cast<uint64_t>(mb_idx) * rg.mini_block_rows;
        const uint32_t mb_rows = static_cast<uint32_t>(
            std::min<uint64_t>(rg.mini_block_rows, rg.row_count - mb_start));
        if (mb_rows == 0) {
          continue;
        }

        pk_vec.ToUnifiedFormat(mb_rows, &pk_fmt);
        const auto* pks = pk_fmt.GetData<std::string_view>();

        sel.indices.clear();
        if (!any_patch_entries) {
          sel.indices.reserve(mb_rows);
          for (uint32_t r = 0; r < mb_rows; ++r) {
            sel.indices.push_back(r);
          }
        } else if (!streaming_patch_probe) {
          sel.indices.reserve(mb_rows);
          for (uint32_t r = 0; r < mb_rows; ++r) {
            const uint32_t phys = pk_fmt.get_index(r);
            if (!pk_fmt.IsValid(phys)) {
              continue;
            }
            const std::string_view pk = pks[phys];
            probe_key_buf.assign(pk.data(), pk.size());
            if (!suppressed_pks.contains(probe_key_buf)) {
              sel.indices.push_back(r);
            }
          }
        } else {
          sel.indices.reserve(mb_rows);
          for (uint32_t r = 0; r < mb_rows; ++r) {
            const uint32_t phys = pk_fmt.get_index(r);
            if (!pk_fmt.IsValid(phys)) {
              continue;
            }
            const std::string_view pk = pks[phys];
            probe_key_buf.assign(patch_prefix);
            probe_key_buf.append(pk.data(), pk.size());
            patch_probe_iter->Seek(probe_key_buf);
            if (Status pst = patch_probe_iter->status(); !pst.ok()) {
              return pst;
            }
            const bool is_suppressed = patch_probe_iter->Valid() &&
                                       patch_probe_iter->Key() == probe_key_buf;
            if (!is_suppressed) {
              sel.indices.push_back(r);
            }
          }
        }

        const uint32_t sel_count = static_cast<uint32_t>(sel.indices.size());
        if (sel_count == 0) {
          continue;
        }

        for (size_t c = 0; c < ncols; ++c) {
          const ColumnDef& col = table->columns[c];
          if (Status st = seg.reader->DecodeMiniBlockColumn(
                  rg_idx, mb_idx, col.col_id, col.type, &col_vecs[c], &sel,
                  sel_count, col.missing_default_value, nullptr, &scratch);
              !st.ok()) {
            return st;
          }
        }

        for (uint32_t out_i = 0; out_i < sel_count; ++out_i) {
          const uint32_t orig_r = sel.indices[out_i];
          const uint32_t pk_phys = pk_fmt.get_index(orig_r);
          const std::string_view pk = pks[pk_phys];

          for (size_t c = 0; c < ncols; ++c) {
            row_vals[c] = col_vecs[c].GetValue(out_i);
          }
          if (Status st = emit_row(pk, row_vals); !st.ok()) {
            return st;
          }
        }
      }
    }
  }

  // 4. Stream all live (non-tombstone) `S_patch` rows at `snapshot_ts`,
  //    inlining any external `cf_blob` TOAST pointers via `SnapshotToastResolver`.
  if (any_patch_entries) {
    auto live_patch_iter = storage_->NewStorageIterator(
        patch_prefix, snapshot_ts, patch_prefix, patch_prefix_end,
        kOlapScanReadOptions, ScanDirection::FORWARD);
    if (live_patch_iter == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ColumnarManager::BuildColdSegmentsFromColdMerged: null live patch "
          "iterator");
    }

    SnapshotToastResolver toast_resolver(storage_, snapshot_ts,
                                         kOlapScanReadOptions);
    for (live_patch_iter->SeekToFirst(); live_patch_iter->Valid();
         live_patch_iter->Next()) {
      if (Status st = CheckBuildCancelAndYield(
              &yield_counter, &sync_driver_.stopped_flag(), opts, scheduler_);
          !st.ok()) {
        return st;
      }

      const std::string_view key = live_patch_iter->Key();
      if (key.size() < kTableKeyPrefixBytes) {
        continue;
      }
      const std::string_view raw_val = live_patch_iter->Value();
      if (RowCodec::IsColdPatchTombstone(raw_val)) {
        continue;
      }

      const std::string_view pk_bytes = key.substr(kTableKeyPrefixBytes);
      auto dec_res = DecodeTableRow(*table, raw_val, full_schema, all_indices,
                                    &toast_resolver);
      if (!dec_res.ok()) {
        return dec_res.status();
      }
      if (Status st = emit_row(pk_bytes, dec_res.value()); !st.ok()) {
        return st;
      }
    }

    if (Status st = live_patch_iter->status(); !st.ok()) {
      return st;
    }
  }

  if (do_sort && sorter->total_rows() > 0) {
    Status drain_st = sorter->DrainToCallback(
        [&](std::string_view pk_bytes, uint64_t /*commit_ts*/,
            std::span<const Value> values, PaxSortRowOrigin /*origin*/) {
          return stream_builder.AppendRow(pk_bytes, values);
        });
    if (!drain_st.ok()) {
      return drain_st;
    }
  }

  auto built_res = stream_builder.FinishAll();
  if (!built_res.ok()) {
    return built_res.status();
  }
  if (!built_res.value().empty()) {
    if (Status sync_st = atomic_file::FsyncDirectory(artifact_dir);
        !sync_st.ok()) {
      std::error_code rm_ec;
      for (const BuiltColdSegment& seg : built_res.value()) {
        if (!seg.full_path.empty()) {
          fs::remove(seg.full_path, rm_ec);
        }
      }
      return sync_st;
    }
  }
  return built_res;
}

Result<std::unique_ptr<AppendOnlySegmentStream>>
ColumnarManager::OpenAppendOnlySegmentStream(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t artifact_id,
    RootMemoryPool* memory_pool, const ColdSegmentBuildOptions& opts) {
  if (table == nullptr || artifact_id == 0 || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::OpenAppendOnlySegmentStream: invalid arguments");
  }

  // Hold the per-artifact writer guard inside `AppendOnlySegmentStream::Impl`
  // until `FinishAll()` or `AbortAndUnlinkAll()` completes so deferred reclaim
  // cannot unlink `artifact_dir` mid-stream.
  ArtifactIoGate::ScopedWriteGuard io_guard =
      artifact_io_gate_->TryBeginWrite(artifact_id);
  if (!io_guard) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "ColumnarManager::OpenAppendOnlySegmentStream: "
                         "artifact was retired");
  }

  const std::string artifact_dir = ReplicaDirPath(artifact_id);
  std::error_code ec;
  fs::create_directories(artifact_dir, ec);
  if (ec) {
    return Status::Errorf(
        SqlState::IO_ERROR,
        "ColumnarManager::OpenAppendOnlySegmentStream: failed to create {}: {}",
        artifact_dir, ec.message());
  }

  RootMemoryPool* eff_pool =
      (memory_pool != nullptr) ? memory_pool : memory_pool_;
  const PaxWriterOptions writer_opts =
      BuildColdPaxWriterOptions(*table, enable_ts_codecs());
  const bool do_sort =
      writer_opts.is_sorted && !writer_opts.order_by_col_ids.empty();

  auto impl = std::make_unique<AppendOnlySegmentStream::Impl>();
  impl->table = table;
  impl->artifact_dir = artifact_dir;
  impl->opts = opts;
  impl->do_sort = do_sort;
  impl->io_guard = std::move(io_guard);

  if (do_sort) {
    PaxClusteringSortOptions sort_opts;
    sort_opts.order_by_col_ids = writer_opts.order_by_col_ids;
    sort_opts.order_by_desc = writer_opts.order_by_desc;
    sort_opts.spill_dir = artifact_dir;
    sort_opts.memory_pool = eff_pool;
    sort_opts.scheduler = scheduler_;
    sort_opts.stop_flag = opts.stop_flag != nullptr
                              ? opts.stop_flag
                              : &sync_driver_.stopped_flag();
    impl->sorter =
        std::make_unique<PaxClusteringSorter>(table, std::move(sort_opts));
    if (Status st = impl->sorter->Init(); !st.ok()) {
      return st;
    }
  }

  impl->stream_builder = std::make_unique<ColdSegmentStreamBuilder>(
      table, artifact_dir, writer_opts, /*next_segment_id_io=*/nullptr,
      catalog_, opts.target_segment_rows, opts.target_segment_bytes, eff_pool);

  return std::make_unique<AppendOnlySegmentStream>(std::move(impl));
}

Result<std::vector<BuiltColdSegment>>
ColumnarManager::BuildCompactedSegmentsFromSegmentIds(
    const std::shared_ptr<const TableCatalogEntry>& table, uint64_t artifact_id,
    std::span<const uint64_t> source_segment_ids, uint64_t snapshot_ts,
    uint64_t* next_segment_id_io, const ColdSegmentBuildOptions& opts) {
  if (table == nullptr || artifact_id == 0 || catalog_ == nullptr ||
      catalog_->pax_segment_ledger() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ColumnarManager::BuildCompactedSegmentsFromSegmentIds: invalid "
        "arguments");
  }
  if (source_segment_ids.empty()) {
    return std::vector<BuiltColdSegment>{};
  }

  // Acquire the per-artifact writer guard before opening readers or creating
  // compacted segments so retired artifacts abort cleanly without disk writes.
  ArtifactIoGate::ScopedWriteGuard io_guard =
      artifact_io_gate_->TryBeginWrite(artifact_id);
  if (!io_guard) {
    return Status::Error(
        SqlState::QUERY_CANCELED,
        "ColumnarManager::BuildCompactedSegmentsFromSegmentIds: artifact was "
        "retired");
  }

  // Verify every requested source segment is still active at `snapshot_ts` and
  // open its cached `PaxSegmentReader` directly.
  const std::vector<PaxLedgerEntry> active_entries =
      catalog_->pax_segment_ledger()->GetActiveSegments(artifact_id,
                                                        snapshot_ts);
  ankerl::unordered_dense::map<uint64_t, PaxLedgerEntry> active_by_id;
  active_by_id.reserve(active_entries.size());
  for (const PaxLedgerEntry& e : active_entries) {
    active_by_id.emplace(e.segment_id, e);
  }

  std::vector<PinnedLedgerSegment> pinned_sources;
  pinned_sources.reserve(source_segment_ids.size());
  for (uint64_t seg_id : source_segment_ids) {
    const auto it = active_by_id.find(seg_id);
    if (it == active_by_id.end()) {
      return Status::Errorf(
          SqlState::SERIALIZATION_FAILURE,
          "ColumnarManager::BuildCompactedSegmentsFromSegmentIds: source "
          "segment {} is no longer active at snapshot {}",
          seg_id, snapshot_ts);
    }
    auto reader_res = OpenOrGetLedgerReader(artifact_id, it->second.segment_id,
                                            it->second.pax_filename);
    if (!reader_res.ok()) {
      return reader_res.status();
    }
    pinned_sources.push_back(PinnedLedgerSegment{
        .entry = it->second,
        .reader = std::move(reader_res).value(),
        .is_uncommitted_ryow = false,
    });
  }

  const std::string artifact_dir = ReplicaDirPath(artifact_id);
  std::error_code ec;
  fs::create_directories(artifact_dir, ec);
  if (ec) {
    return Status::Errorf(
        SqlState::IO_ERROR,
        "ColumnarManager::BuildCompactedSegmentsFromSegmentIds: failed to "
        "create {}: {}",
        artifact_dir, ec.message());
  }

  const PaxWriterOptions writer_opts =
      BuildColdPaxWriterOptions(*table, enable_ts_codecs());
  const bool do_sort =
      writer_opts.is_sorted && !writer_opts.order_by_col_ids.empty();

  std::unique_ptr<PaxClusteringSorter> sorter;
  if (do_sort) {
    PaxClusteringSortOptions sort_opts;
    sort_opts.order_by_col_ids = writer_opts.order_by_col_ids;
    sort_opts.order_by_desc = writer_opts.order_by_desc;
    sort_opts.spill_dir = artifact_dir;
    sort_opts.memory_pool = memory_pool_;
    sort_opts.scheduler = scheduler_;
    sort_opts.stop_flag = opts.stop_flag != nullptr
                              ? opts.stop_flag
                              : &sync_driver_.stopped_flag();
    sorter = std::make_unique<PaxClusteringSorter>(table, std::move(sort_opts));
    if (Status st = sorter->Init(); !st.ok()) {
      return st;
    }
  }

  ColdSegmentStreamBuilder stream_builder(
      table, artifact_dir, writer_opts, next_segment_id_io, catalog_,
      opts.target_segment_rows, opts.target_segment_bytes, memory_pool_);

  auto emit_row = [&](std::string_view pk_bytes,
                      std::span<const Value> values) -> Status {
    if (do_sort) {
      return sorter->AppendRow(pk_bytes, /*commit_ts=*/0, values);
    }
    return stream_builder.AppendRow(pk_bytes, values);
  };

  const size_t ncols = table->columns.size();
  std::vector<Vector> col_vecs;
  col_vecs.reserve(ncols);
  for (size_t c = 0; c < ncols; ++c) {
    col_vecs.emplace_back(table->columns[c].type, kMiniBlockRows);
  }
  Vector pk_vec(LogicalType{TypeId::BYTEA}, kMiniBlockRows);
  UnifiedVectorFormat pk_fmt;
  SelectionVector sel;
  std::vector<Value> row_vals(ncols);
  PaxDecodeScratch scratch;
  uint64_t yield_counter = 0;

  for (const PinnedLedgerSegment& seg : pinned_sources) {
    if (seg.reader == nullptr) {
      continue;
    }
    const uint32_t rg_count = seg.reader->RowGroupCount();
    for (uint32_t rg_idx = 0; rg_idx < rg_count; ++rg_idx) {
      const RowGroupMeta& rg = seg.reader->RowGroup(rg_idx);
      const uint32_t mb_count = rg.MiniBlockCount();
      for (uint32_t mb_idx = 0; mb_idx < mb_count; ++mb_idx) {
        if (Status st = CheckBuildCancelAndYield(
                &yield_counter, &sync_driver_.stopped_flag(), opts, scheduler_);
            !st.ok()) {
          return st;
        }

        if (Status st = seg.reader->DecodeMiniBlockPkBytes(
                rg_idx, mb_idx, &pk_vec, nullptr, 0, nullptr, &scratch);
            !st.ok()) {
          return st;
        }

        const uint64_t mb_start =
            static_cast<uint64_t>(mb_idx) * rg.mini_block_rows;
        const uint32_t mb_rows = static_cast<uint32_t>(
            std::min<uint64_t>(rg.mini_block_rows, rg.row_count - mb_start));
        if (mb_rows == 0) {
          continue;
        }

        pk_vec.ToUnifiedFormat(mb_rows, &pk_fmt);
        const auto* pks = pk_fmt.GetData<std::string_view>();

        sel.indices.clear();
        sel.indices.reserve(mb_rows);
        for (uint32_t r = 0; r < mb_rows; ++r) {
          sel.indices.push_back(r);
        }

        for (size_t c = 0; c < ncols; ++c) {
          const ColumnDef& col = table->columns[c];
          if (Status st = seg.reader->DecodeMiniBlockColumn(
                  rg_idx, mb_idx, col.col_id, col.type, &col_vecs[c], &sel,
                  mb_rows, col.missing_default_value, nullptr, &scratch);
              !st.ok()) {
            return st;
          }
        }

        for (uint32_t r = 0; r < mb_rows; ++r) {
          const uint32_t pk_phys = pk_fmt.get_index(r);
          const std::string_view pk =
              pk_fmt.IsValid(pk_phys) ? pks[pk_phys] : std::string_view{};
          for (size_t c = 0; c < ncols; ++c) {
            row_vals[c] = col_vecs[c].GetValue(r);
          }
          if (Status st = emit_row(pk, row_vals); !st.ok()) {
            return st;
          }
        }
      }
    }
  }

  if (do_sort && sorter->total_rows() > 0) {
    Status drain_st = sorter->DrainToCallback(
        [&](std::string_view pk_bytes, uint64_t /*commit_ts*/,
            std::span<const Value> values, PaxSortRowOrigin /*origin*/) {
          return stream_builder.AppendRow(pk_bytes, values);
        });
    if (!drain_st.ok()) {
      return drain_st;
    }
  }

  auto built_res = stream_builder.FinishAll();
  if (!built_res.ok()) {
    return built_res.status();
  }
  std::vector<BuiltColdSegment> segments = std::move(built_res).value();
  if (!segments.empty()) {
    if (Status sync_st = atomic_file::FsyncDirectory(artifact_dir);
        !sync_st.ok()) {
      std::error_code rm_ec;
      for (const BuiltColdSegment& seg : segments) {
        if (!seg.full_path.empty()) {
          fs::remove(seg.full_path, rm_ec);
        }
      }
      return sync_st;
    }
  }
  return segments;
}

}  // namespace rocksql
