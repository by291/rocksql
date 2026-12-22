// =============================================================================
// columnar/pax_segment_reader.cpp — Thread-Safe Immutable PAX Segment Reader
// =============================================================================
//
// Validates `.pax` framing, trailer checksum, and Mini-Block bounds on open,
// and executes thread-safe `pread` Mini-Block reads with exact `XXH3-64`
// verification, O(1) `ADD COLUMN` missing-default synthesis, and balanced
// `RootMemoryPool` (`COLUMNAR_CACHE`) accounting.
// =============================================================================

#include "columnar/pax_segment_reader.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <utility>

#include "columnar/pax_codec.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"

namespace rocksql {
namespace {

// RAII scope guard accounting a transient reader scratch buffer against
// `RootMemoryPool` (`COLUMNAR_CACHE`), guaranteeing exact release on every
// return path.
class ScopedColumnarCacheBytes {
 public:
  ScopedColumnarCacheBytes(RootMemoryPool* pool, uint64_t bytes) noexcept
      : pool_(pool), bytes_(bytes) {
    if (pool_ != nullptr && bytes_ > 0) {
      pool_->ForceReserve(bytes_, MemoryPoolKind::COLUMNAR_CACHE);
    }
  }

  ~ScopedColumnarCacheBytes() noexcept {
    if (pool_ != nullptr && bytes_ > 0) {
      pool_->Release(bytes_, MemoryPoolKind::COLUMNAR_CACHE);
    }
  }

  ScopedColumnarCacheBytes(const ScopedColumnarCacheBytes&) = delete;
  ScopedColumnarCacheBytes& operator=(const ScopedColumnarCacheBytes&) = delete;

 private:
  RootMemoryPool* pool_ = nullptr;
  uint64_t bytes_ = 0;
};

[[nodiscard]] Status PreadExactFd(int fd, std::string_view path,
                                  uint64_t offset, void* dst, size_t len) {
  auto* out = static_cast<uint8_t*>(dst);
  size_t remaining = len;
  uint64_t cur_off = offset;

  while (remaining > 0) {
    const ssize_t n = ::pread(fd, out, remaining, static_cast<off_t>(cur_off));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "PAX reader: pread failed on {}: {}", path,
                            std::strerror(errno));
    }
    if (n == 0) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PAX reader: unexpected EOF reading {} at offset {}", path, cur_off);
    }
    out += n;
    remaining -= static_cast<size_t>(n);
    cur_off += static_cast<uint64_t>(n);
  }

  return Status::Ok();
}

// Fills `out_vec` (`out_count` flat slots) with a constant value (or NULL when
// `!val.has_value() || val->IsNull()`) for O(1) `ADD COLUMN` evolution.
Status MaterializeMissingDefault(const LogicalType& col_type,
                                 const std::optional<Value>& missing_default,
                                 uint32_t out_count, Vector* out_vec) {
  out_vec->Reset(out_count);
  if (out_count == 0) {
    return Status::Ok();
  }

  if (!missing_default.has_value() || missing_default->IsNull()) {
    for (uint32_t i = 0; i < out_count; ++i) {
      out_vec->SetNull(i);
    }
    return Status::Ok();
  }

  if (missing_default->Type() != col_type) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "PAX reader: missing_default type {} does not match column type {}",
        missing_default->Type().Name(), col_type.Name());
  }

  for (uint32_t i = 0; i < out_count; ++i) {
    out_vec->SetValue(i, *missing_default);
  }
  return Status::Ok();
}

}  // namespace

// =============================================================================
// Open, Validation & Lifecycle
// =============================================================================

Result<std::unique_ptr<PaxSegmentReader>> PaxSegmentReader::Open(
    std::string file_path, RootMemoryPool* memory_pool) {
  const int fd = ::open(file_path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX reader: failed to open {}: {}", file_path,
                          std::strerror(errno));
  }

  struct stat st_buf{};
  if (::fstat(fd, &st_buf) != 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX reader: fstat failed on {}: {}", file_path,
                          std::strerror(err));
  }

  if (!S_ISREG(st_buf.st_mode) || st_buf.st_size < 0) {
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX reader: {} is not a regular file", file_path);
  }

  const uint64_t file_size = static_cast<uint64_t>(st_buf.st_size);
  if (file_size < kPaxHeaderBytes + kPaxTrailerBytes) {
    ::close(fd);
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX reader: truncated segment {} ({} bytes < minimum {} bytes)",
        file_path, file_size, kPaxHeaderBytes + kPaxTrailerBytes);
  }

  // Validate 8-byte file header (`"RSPX"` + version LE + flags LE).
  uint8_t header[kPaxHeaderBytes]{};
  if (Status st = PreadExactFd(fd, file_path, 0, header, kPaxHeaderBytes);
      !st.ok()) {
    ::close(fd);
    return st;
  }

  if (std::memcmp(header, kPaxMagic.data(), kPaxMagic.size()) != 0) {
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX reader: invalid header magic in {}", file_path);
  }

  const uint16_t version = binary_codec::DecodeU16Le(header + 4);
  if (version != kPaxFormatVersion) {
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX reader: unsupported version {} in {}", version,
                          file_path);
  }

  // Validate 16-byte trailer: `[footer_len: u32 LE | footer_xxh3: u64 LE |
  // "RSPX"]`.
  uint8_t trailer[kPaxTrailerBytes]{};
  if (Status st = PreadExactFd(fd, file_path, file_size - kPaxTrailerBytes,
                               trailer, kPaxTrailerBytes);
      !st.ok()) {
    ::close(fd);
    return st;
  }

  if (std::memcmp(trailer + 12, kPaxMagic.data(), kPaxMagic.size()) != 0) {
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX reader: invalid trailer magic in {}", file_path);
  }

  const uint32_t footer_len = binary_codec::DecodeU32Le(trailer);
  const uint64_t expected_footer_xxh3 = binary_codec::DecodeU64Le(trailer + 4);

  const uint64_t max_footer_bytes =
      file_size - kPaxHeaderBytes - kPaxTrailerBytes;
  if (footer_len > max_footer_bytes) {
    ::close(fd);
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PAX reader: corrupt footer_len {} exceeds payload space {} in {}",
        footer_len, max_footer_bytes, file_path);
  }

  const uint64_t footer_offset = file_size - kPaxTrailerBytes - footer_len;

  std::string footer_bytes(footer_len, '\0');
  {
    ScopedColumnarCacheBytes guard(memory_pool, footer_len);
    if (footer_len > 0) {
      if (Status st = PreadExactFd(fd, file_path, footer_offset,
                                   footer_bytes.data(), footer_len);
          !st.ok()) {
        ::close(fd);
        return st;
      }
    }

    const uint64_t actual_footer_xxh3 = HashBytes64(footer_bytes);
    if (actual_footer_xxh3 != expected_footer_xxh3) {
      ::close(fd);
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PAX reader: footer XXH3 checksum mismatch in {} (expected {:#x}, "
          "got {:#x})",
          file_path, expected_footer_xxh3, actual_footer_xxh3);
    }
  }

  auto footer_res = DecodePaxFooter(footer_bytes);
  if (!footer_res.ok()) {
    ::close(fd);
    return footer_res.status();
  }
  PaxSegmentFooter footer = std::move(footer_res).value();

  // Validate every RowGroup's column uniqueness, Mini-Block row/null counts,
  // and on-disk byte spans `[kPaxHeaderBytes, footer_offset]`.
  for (const RowGroupMeta& rg : footer.row_groups) {
    const uint32_t expected_mbs = rg.MiniBlockCount();
    ankerl::unordered_dense::set<uint32_t> seen_col_ids;
    seen_col_ids.reserve(rg.columns.size());

    for (const ColumnChunkMeta& col : rg.columns) {
      if (!seen_col_ids.insert(col.col_id).second) {
        ::close(fd);
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "PAX reader: duplicate col_id {} in RowGroup {} of {}", col.col_id,
            rg.row_group_id, file_path);
      }

      if (col.mini_blocks.size() != expected_mbs) {
        ::close(fd);
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "PAX reader: column {} mini_block count {} != expected {} in {}",
            col.col_id, col.mini_blocks.size(), expected_mbs, file_path);
      }

      for (uint32_t mb_idx = 0; mb_idx < expected_mbs; ++mb_idx) {
        const MiniBlockMeta& mb = col.mini_blocks[mb_idx];
        const uint64_t mb_start =
            static_cast<uint64_t>(mb_idx) * rg.mini_block_rows;
        const uint32_t expected_mb_rows = static_cast<uint32_t>(
            std::min<uint64_t>(rg.mini_block_rows, rg.row_count - mb_start));

        if (mb.row_count != expected_mb_rows) {
          ::close(fd);
          return Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "PAX reader: col {} Mini-Block {} row_count {} != expected {} "
              "in {}",
              col.col_id, mb_idx, mb.row_count, expected_mb_rows, file_path);
        }

        if (mb.null_count > mb.row_count) {
          ::close(fd);
          return Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "PAX reader: col {} Mini-Block {} null_count {} > row_count {} "
              "in {}",
              col.col_id, mb_idx, mb.null_count, mb.row_count, file_path);
        }

        if (col.col_id == kSystemCommitTsColId && mb.null_count != 0) {
          ::close(fd);
          return Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "PAX reader: system _commit_ts Mini-Block {} has non-zero "
              "null_count {} in {}",
              mb_idx, mb.null_count, file_path);
        }

        if (mb.offset < kPaxHeaderBytes || mb.offset > footer_offset ||
            mb.compressed_size > footer_offset - mb.offset) {
          ::close(fd);
          return Status::Errorf(
              SqlState::INTERNAL_ERROR,
              "PAX reader: Mini-Block span [{}, +{}) out of bounds in {}",
              mb.offset, mb.compressed_size, file_path);
        }
      }
    }
  }

  return std::unique_ptr<PaxSegmentReader>(new PaxSegmentReader(
      std::move(file_path), fd, file_size, std::move(footer), memory_pool));
}

PaxSegmentReader::PaxSegmentReader(std::string file_path, int fd,
                                   uint64_t file_size, PaxSegmentFooter footer,
                                   RootMemoryPool* memory_pool)
    : file_path_(std::move(file_path)),
      fd_(fd),
      file_size_(file_size),
      footer_(std::move(footer)),
      memory_pool_(memory_pool) {
  rg_col_index_.resize(footer_.row_groups.size());
  bool all_rgs_have_pk_zm = !footer_.row_groups.empty();
  bool any_pk_bounds = false;

  for (size_t rg_idx = 0; rg_idx < footer_.row_groups.size(); ++rg_idx) {
    const RowGroupMeta& rg = footer_.row_groups[rg_idx];
    auto& index = rg_col_index_[rg_idx];
    index.reserve(rg.columns.size());
    for (size_t c = 0; c < rg.columns.size(); ++c) {
      index.emplace(rg.columns[c].col_id, static_cast<uint32_t>(c));
    }

    if (rg.row_count == 0) {
      continue;
    }

    const ColumnChunkMeta* pk_col =
        FindColumn(static_cast<uint32_t>(rg_idx), kSystemPkColId);
    if (pk_col == nullptr || !pk_col->zone_map.has_zone_map ||
        !pk_col->zone_map.has_non_null) {
      all_rgs_have_pk_zm = false;
    } else if (all_rgs_have_pk_zm) {
      if (!any_pk_bounds) {
        seg_min_pk_ = pk_col->zone_map.min_encoded_key;
        seg_max_pk_ = pk_col->zone_map.max_encoded_key;
        any_pk_bounds = true;
      } else {
        if (pk_col->zone_map.min_encoded_key < seg_min_pk_) {
          seg_min_pk_ = pk_col->zone_map.min_encoded_key;
        }
        if (pk_col->zone_map.max_encoded_key > seg_max_pk_) {
          seg_max_pk_ = pk_col->zone_map.max_encoded_key;
        }
      }
    }
  }

  has_pk_range_ = all_rgs_have_pk_zm && any_pk_bounds;
  if (!has_pk_range_) {
    seg_min_pk_.clear();
    seg_max_pk_.clear();
  }

  tracked_metadata_bytes_ = EstimateMetadataBytes();
  if (memory_pool_ != nullptr && tracked_metadata_bytes_ > 0) {
    memory_pool_->ForceReserve(tracked_metadata_bytes_,
                               MemoryPoolKind::COLUMNAR_CACHE);
  }
}

PaxSegmentReader::~PaxSegmentReader() noexcept {
  Close();
}

void PaxSegmentReader::Close() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }

  pk_bloom_.reset();
  pk_bloom_built_.store(false, std::memory_order_release);
  const uint64_t bloom_bytes =
      tracked_bloom_bytes_.exchange(0, std::memory_order_acq_rel);
  if (memory_pool_ != nullptr && bloom_bytes > 0) {
    memory_pool_->Release(bloom_bytes, MemoryPoolKind::COLUMNAR_CACHE);
  }

  if (memory_pool_ != nullptr && tracked_metadata_bytes_ > 0) {
    memory_pool_->Release(tracked_metadata_bytes_,
                          MemoryPoolKind::COLUMNAR_CACHE);
    tracked_metadata_bytes_ = 0;
  }
}

uint64_t PaxSegmentReader::EstimateMetadataBytes() const noexcept {
  uint64_t bytes = sizeof(PaxSegmentReader) + file_path_.size() +
                   footer_.order_by_col_ids.size() * sizeof(uint32_t) +
                   footer_.order_by_desc.size();
  for (const RowGroupMeta& rg : footer_.row_groups) {
    bytes += sizeof(RowGroupMeta);
    for (const ColumnChunkMeta& col : rg.columns) {
      bytes += sizeof(ColumnChunkMeta) + col.zone_map.min_encoded_key.size() +
               col.zone_map.max_encoded_key.size() +
               col.mini_blocks.size() * sizeof(MiniBlockMeta);
    }
  }
  return bytes;
}

Status PaxSegmentReader::PreadExact(uint64_t offset, void* dst,
                                    size_t len) const {
  if (fd_ < 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX reader: segment is closed");
  }
  return PreadExactFd(fd_, file_path_, offset, dst, len);
}

// =============================================================================
// Lookup, ZoneMap Pruning & Mini-Block Decoding
// =============================================================================

const ColumnChunkMeta* PaxSegmentReader::FindColumn(
    uint32_t rg_idx, uint32_t col_id) const noexcept {
  if (rg_idx >= footer_.row_groups.size()) {
    return nullptr;
  }
  const auto& index = rg_col_index_[rg_idx];
  const auto it = index.find(col_id);
  if (it == index.end()) {
    return nullptr;
  }
  return &footer_.row_groups[rg_idx].columns[it->second];
}

ZoneMapPruneResult PaxSegmentReader::CanPruneSegment(
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs,
    const TableCatalogEntry* table) const {
  return EvaluateSegmentZoneMapPruning(footer_, pushed_predicates, pushed_rfs,
                                       table);
}

ZoneMapPruneResult PaxSegmentReader::CanPruneSortedSegmentByLedgerBounds(
    const PaxLedgerEntry& entry,
    std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs) {
  return EvaluateLedgerBoundsPruning(entry.is_sorted, entry.order_by_col_id,
                                     entry.min_order_key, entry.max_order_key,
                                     pushed_predicates, pushed_rfs);
}

ZoneMapPruneResult PaxSegmentReader::CanPruneRowGroup(
    uint32_t rg_idx, std::span<const PushedColumnPredicate> pushed_predicates,
    std::span<const PushedRuntimeFilter> pushed_rfs,
    const TableCatalogEntry* table,
    std::span<const PushedSpatialPredicate> pushed_spatial_predicates) const {
  if (rg_idx >= footer_.row_groups.size()) {
    return ZoneMapPruneResult::KEEP;
  }
  return EvaluateZoneMapPruning(footer_.row_groups[rg_idx], pushed_predicates,
                                pushed_rfs, table, pushed_spatial_predicates);
}

bool PaxSegmentReader::CanPruneMiniBlockSpatial(
    uint32_t rg_idx, uint32_t mb_idx,
    std::span<const PushedSpatialPredicate> pushed_spatial_predicates,
    const TableCatalogEntry* table) const {
  if (pushed_spatial_predicates.empty() ||
      rg_idx >= footer_.row_groups.size()) {
    return false;
  }
  return EvaluateMiniBlockSpatialPruning(footer_.row_groups[rg_idx], mb_idx,
                                         pushed_spatial_predicates, table);
}

Status PaxSegmentReader::DecodeMiniBlockColumn(
    uint32_t rg_idx, uint32_t mb_idx, uint32_t col_id,
    const LogicalType& col_type, Vector* out_vec,
    const SelectionVector* optional_sel, uint32_t sel_count,
    const std::optional<Value>& missing_default, uint64_t* bytes_read_out,
    PaxDecodeScratch* scratch) const {
  if (fd_ < 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentReader::DecodeMiniBlockColumn: segment is "
                         "closed");
  }
  if (out_vec == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentReader::DecodeMiniBlockColumn: null vector");
  }
  if (out_vec->type() != col_type) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "PaxSegmentReader::DecodeMiniBlockColumn: output vector type {} != "
        "requested column type {}",
        out_vec->type().Name(), col_type.Name());
  }
  if (rg_idx >= footer_.row_groups.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentReader: RowGroup index {} out of range ({})", rg_idx,
        footer_.row_groups.size());
  }

  const RowGroupMeta& rg = footer_.row_groups[rg_idx];
  const uint32_t mb_count = rg.MiniBlockCount();
  if (mb_idx >= mb_count) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentReader: Mini-Block index {} out of range ({})", mb_idx,
        mb_count);
  }

  const uint64_t mb_start = static_cast<uint64_t>(mb_idx) * rg.mini_block_rows;
  const uint32_t mb_row_count = static_cast<uint32_t>(
      std::min<uint64_t>(rg.mini_block_rows, rg.row_count - mb_start));

  if (optional_sel != nullptr) {
    if (!optional_sel->empty()) {
      if (sel_count > optional_sel->size()) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "PaxSegmentReader: sel_count {} exceeds SelectionVector size {}",
            sel_count, optional_sel->size());
      }
      for (uint32_t k = 0; k < sel_count; ++k) {
        if (optional_sel->indices[k] >= mb_row_count) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "PaxSegmentReader: SelectionVector index out of Mini-Block "
              "bounds");
        }
      }
    } else if (sel_count > mb_row_count) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PaxSegmentReader: identity sel_count exceeds Mini-Block row_count");
    }
  }

  // Late Materialization zero-I/O fast path: if all rows in this Mini-Block
  // were already eliminated by prior predicates, read ZERO bytes from disk!
  if (optional_sel != nullptr && sel_count == 0) {
    out_vec->Reset(0);
    return Status::Ok();
  }

  const uint32_t target_rows =
      (optional_sel != nullptr) ? sel_count : mb_row_count;

  const ColumnChunkMeta* col = FindColumn(rg_idx, col_id);
  if (col == nullptr) {
    // O(1) `ADD COLUMN` evolution: this older `.pax` segment predates `col_id`.
    // Synthesize `missing_default` (or SQL NULL) with zero disk I/O.
    return MaterializeMissingDefault(col_type, missing_default, target_rows,
                                     out_vec);
  }

  if (col->type_id != col_type.id) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "PaxSegmentReader: stored column {} TypeId {} != requested {}", col_id,
        LogicalType{col->type_id}.Name(), col_type.Name());
  }

  const MiniBlockMeta& mb = col->mini_blocks[mb_idx];
  if (mb.row_count != mb_row_count) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentReader: Mini-Block row_count {} != expected {}",
        mb.row_count, mb_row_count);
  }

  // All-NULL Mini-Block occupies 0 bytes on disk: verify checksum on empty span
  // and fill NULLs without issuing a `pread`.
  if (mb.null_count == mb.row_count && mb.compressed_size == 0) {
    return DecodePaxMiniBlockToVector(mb, col_type, std::string_view{}, out_vec,
                                      optional_sel, sel_count, scratch);
  }

  std::string local_buf;
  std::string& stored_buf =
      (scratch != nullptr) ? scratch->raw_io_buf : local_buf;
  stored_buf.resize(mb.compressed_size);
  ScopedColumnarCacheBytes io_guard(memory_pool_, mb.compressed_size);

  if (mb.compressed_size > 0) {
    if (Status st =
            PreadExact(mb.offset, stored_buf.data(), mb.compressed_size);
        !st.ok()) {
      return st;
    }
    if (bytes_read_out != nullptr) {
      *bytes_read_out += mb.compressed_size;
    }
  }

  return DecodePaxMiniBlockToVector(mb, col_type, stored_buf, out_vec,
                                    optional_sel, sel_count, scratch);
}

Status PaxSegmentReader::DecodeMiniBlockCommitTs(
    uint32_t rg_idx, uint32_t mb_idx, std::vector<uint64_t>* out_ts,
    uint64_t* bytes_read_out, PaxDecodeScratch* scratch,
    uint64_t ledger_commit_ts) const {
  if (fd_ < 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentReader::DecodeMiniBlockCommitTs: segment is closed");
  }
  if (out_ts == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentReader::DecodeMiniBlockCommitTs: null output");
  }
  if (rg_idx >= footer_.row_groups.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentReader: RowGroup index out of range");
  }

  const RowGroupMeta& rg = footer_.row_groups[rg_idx];
  if (mb_idx >= rg.MiniBlockCount()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentReader: Mini-Block index out of range");
  }

  // Zero-I/O fast path for authoritative ledger segments where all rows share
  // `PaxLedgerEntry::created_commit_ts` and `kSystemCommitTsColId` is omitted.
  if (footer_.uses_ledger_commit_ts) {
    const uint64_t mb_start =
        static_cast<uint64_t>(mb_idx) * rg.mini_block_rows;
    const uint32_t mb_row_count = static_cast<uint32_t>(
        std::min<uint64_t>(rg.mini_block_rows, rg.row_count - mb_start));
    out_ts->assign(mb_row_count, ledger_commit_ts);
    return Status::Ok();
  }

  const ColumnChunkMeta* col = FindColumn(rg_idx, kSystemCommitTsColId);
  if (col == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentReader: missing system _commit_ts column");
  }

  const MiniBlockMeta& mb = col->mini_blocks[mb_idx];
  std::string local_buf;
  std::string& stored_buf =
      (scratch != nullptr) ? scratch->raw_io_buf : local_buf;
  stored_buf.resize(mb.compressed_size);
  ScopedColumnarCacheBytes io_guard(memory_pool_, mb.compressed_size);

  if (mb.compressed_size > 0) {
    if (Status st =
            PreadExact(mb.offset, stored_buf.data(), mb.compressed_size);
        !st.ok()) {
      return st;
    }
    if (bytes_read_out != nullptr) {
      *bytes_read_out += mb.compressed_size;
    }
  }

  return DecodePaxMiniBlockCommitTs(mb, stored_buf, out_ts, scratch);
}

Status PaxSegmentReader::DecodeMiniBlockPkBytes(
    uint32_t rg_idx, uint32_t mb_idx, Vector* out_bytea_vec,
    const SelectionVector* optional_sel, uint32_t sel_count,
    uint64_t* bytes_read_out, PaxDecodeScratch* scratch) const {
  return DecodeMiniBlockColumn(
      rg_idx, mb_idx, kSystemPkColId, LogicalType{TypeId::BYTEA}, out_bytea_vec,
      optional_sel, sel_count, std::nullopt, bytes_read_out, scratch);
}

// =============================================================================
// Cold-Partition PK ZoneMap, Lazy Blocked Bloom & Point Lookup
// =============================================================================

std::optional<PaxPkRangeBounds> PaxSegmentReader::PkRange() const noexcept {
  if (!has_pk_range_) {
    return std::nullopt;
  }
  return PaxPkRangeBounds{
      .min_pk = seg_min_pk_,
      .max_pk = seg_max_pk_,
  };
}

void PaxSegmentReader::EnsurePkBloomBuilt() const {
  std::call_once(pk_bloom_once_, [this]() {
    if (fd_ < 0 || footer_.total_rows == 0 || footer_.row_groups.empty()) {
      return;
    }

    const uint64_t required_bytes =
        PaxPkBloomFilter::ComputeRequiredBytes(footer_.total_rows);
    if (required_bytes == 0) {
      return;
    }

    // Reserve Bloom memory under `COLUMNAR_CACHE`. On memory-pool denial,
    // cleanly degrade to RowGroup PK ZoneMap + Mini-Block probing without
    // failing the query.
    if (memory_pool_ != nullptr &&
        !memory_pool_->TryReserveColumnarCache(required_bytes)) {
      pk_bloom_budget_denied_.store(true, std::memory_order_release);
      return;
    }

    auto release_on_fail = [this, required_bytes]() noexcept {
      if (memory_pool_ != nullptr) {
        memory_pool_->Release(required_bytes, MemoryPoolKind::COLUMNAR_CACHE);
      }
    };

    auto filter = std::make_unique<PaxPkBloomFilter>();
    filter->Init(footer_.total_rows);

    PaxDecodeScratch local_scratch;
    Vector pk_vec(LogicalType{TypeId::BYTEA}, kMiniBlockRows);
    UnifiedVectorFormat pk_fmt;

    for (uint32_t rg_idx = 0;
         rg_idx < static_cast<uint32_t>(footer_.row_groups.size()); ++rg_idx) {
      const RowGroupMeta& rg = footer_.row_groups[rg_idx];
      const uint32_t mb_count = rg.MiniBlockCount();

      for (uint32_t mb_idx = 0; mb_idx < mb_count; ++mb_idx) {
        Status st = DecodeMiniBlockPkBytes(rg_idx, mb_idx, &pk_vec, nullptr, 0,
                                           nullptr, &local_scratch);
        if (!st.ok()) {
          // Leave `pk_bloom_` null so the caller's RowGroup scan surfaces the
          // exact I/O or checksum corruption status cleanly.
          release_on_fail();
          return;
        }

        const uint64_t mb_start =
            static_cast<uint64_t>(mb_idx) * rg.mini_block_rows;
        const uint32_t mb_rows = static_cast<uint32_t>(
            std::min<uint64_t>(rg.mini_block_rows, rg.row_count - mb_start));
        pk_vec.ToUnifiedFormat(mb_rows, &pk_fmt);
        const auto* pks = pk_fmt.GetData<std::string_view>();
        for (uint32_t r = 0; r < mb_rows; ++r) {
          const uint32_t phys = pk_fmt.get_index(r);
          if (pk_fmt.IsValid(phys)) {
            filter->Add(pks[phys]);
          }
        }
      }
    }

    pk_bloom_ = std::move(filter);
    tracked_bloom_bytes_.store(required_bytes, std::memory_order_release);
    pk_bloom_built_.store(true, std::memory_order_release);
  });
}

Result<PaxPkLookupMatch> PaxSegmentReader::LookupRowByPk(
    const TableCatalogEntry& table, std::string_view raw_pk_bytes,
    uint64_t read_ts, uint64_t ledger_commit_ts,
    std::span<const uint32_t> needed_col_indices,
    PaxDecodeScratch* scratch) const {
  if (fd_ < 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentReader::LookupRowByPk: segment is closed");
  }

  PaxPkLookupMatch empty_match;
  if (footer_.total_rows == 0 || footer_.row_groups.empty()) {
    return empty_match;
  }

  // 1. O(1) commit-timestamp visibility reject.
  if (footer_.uses_ledger_commit_ts) {
    if (ledger_commit_ts > read_ts) {
      return empty_match;
    }
  } else if (footer_.min_commit_ts > read_ts) {
    return empty_match;
  }

  // 2. O(1) segment-wide `kSystemPkColId` ZoneMap reject (zero disk I/O and
  //    zero Bloom construction for disjoint PK ranges).
  if (has_pk_range_ &&
      (raw_pk_bytes < seg_min_pk_ || raw_pk_bytes > seg_max_pk_)) {
    return empty_match;
  }

  // 3. Lazy per-segment Blocked PK Bloom Filter reject.
  EnsurePkBloomBuilt();
  if (pk_bloom_built_.load(std::memory_order_acquire) && pk_bloom_ != nullptr &&
      !pk_bloom_->MayContain(raw_pk_bytes)) {
    return empty_match;
  }

  // 4. RowGroup `kSystemPkColId` ZoneMap + 4K Mini-Block probe.
  PaxDecodeScratch local_scratch;
  PaxDecodeScratch* active_scratch =
      (scratch != nullptr) ? scratch : &local_scratch;
  Vector pk_vec(LogicalType{TypeId::BYTEA}, kMiniBlockRows);
  UnifiedVectorFormat pk_fmt;
  std::vector<uint64_t> commit_ts_vec;

  bool matched = false;
  uint32_t best_rg = 0;
  uint32_t best_mb = 0;
  uint32_t best_row = 0;
  uint64_t best_commit_ts = 0;

  for (uint32_t rg_idx = 0;
       rg_idx < static_cast<uint32_t>(footer_.row_groups.size()); ++rg_idx) {
    const RowGroupMeta& rg = footer_.row_groups[rg_idx];
    if (rg.row_count == 0) {
      continue;
    }

    const ColumnChunkMeta* pk_col = FindColumn(rg_idx, kSystemPkColId);
    if (pk_col == nullptr) {
      return Status::Errorf(
          SqlState::DATA_CORRUPTED,
          "PaxSegmentReader::LookupRowByPk: missing system PK column in {}",
          file_path_);
    }

    if (pk_col->zone_map.has_zone_map) {
      if (!pk_col->zone_map.has_non_null) {
        continue;
      }
      if (raw_pk_bytes < pk_col->zone_map.min_encoded_key ||
          raw_pk_bytes > pk_col->zone_map.max_encoded_key) {
        continue;
      }
    }

    if (!footer_.uses_ledger_commit_ts) {
      const ColumnChunkMeta* ts_col = FindColumn(rg_idx, kSystemCommitTsColId);
      if (ts_col != nullptr && ts_col->zone_map.has_zone_map &&
          ts_col->zone_map.has_non_null &&
          ts_col->zone_map.min_encoded_key.size() == sizeof(uint64_t)) {
        const uint64_t rg_min_ts =
            binary_codec::DecodeU64Be(ts_col->zone_map.min_encoded_key.data());
        if (rg_min_ts > read_ts) {
          continue;
        }
      }
    }

    const uint32_t mb_count = rg.MiniBlockCount();
    for (uint32_t mb_idx = 0; mb_idx < mb_count; ++mb_idx) {
      if (Status st = DecodeMiniBlockPkBytes(rg_idx, mb_idx, &pk_vec, nullptr,
                                             0, nullptr, active_scratch);
          !st.ok()) {
        return st;
      }

      const uint64_t mb_start =
          static_cast<uint64_t>(mb_idx) * rg.mini_block_rows;
      const uint32_t mb_rows = static_cast<uint32_t>(
          std::min<uint64_t>(rg.mini_block_rows, rg.row_count - mb_start));
      pk_vec.ToUnifiedFormat(mb_rows, &pk_fmt);
      const auto* pks = pk_fmt.GetData<std::string_view>();

      bool decoded_ts_for_mb = false;
      for (uint32_t r = 0; r < mb_rows; ++r) {
        const uint32_t phys = pk_fmt.get_index(r);
        if (!pk_fmt.IsValid(phys)) {
          continue;
        }
        const std::string_view candidate = pks[phys];
        if (candidate != raw_pk_bytes) {
          continue;
        }

        if (footer_.uses_ledger_commit_ts) {
          matched = true;
          best_rg = rg_idx;
          best_mb = mb_idx;
          best_row = r;
          best_commit_ts = ledger_commit_ts;
          break;
        }

        if (!decoded_ts_for_mb) {
          if (Status ts_st = DecodeMiniBlockCommitTs(
                  rg_idx, mb_idx, &commit_ts_vec, nullptr, active_scratch,
                  ledger_commit_ts);
              !ts_st.ok()) {
            return ts_st;
          }
          decoded_ts_for_mb = true;
        }

        if (r < commit_ts_vec.size() && commit_ts_vec[r] <= read_ts) {
          if (!matched || commit_ts_vec[r] >= best_commit_ts) {
            matched = true;
            best_rg = rg_idx;
            best_mb = mb_idx;
            best_row = r;
            best_commit_ts = commit_ts_vec[r];
          }
        }
      }

      if (matched && footer_.uses_ledger_commit_ts) {
        break;
      }
    }

    if (matched && footer_.uses_ledger_commit_ts) {
      break;
    }
  }

  if (!matched) {
    return empty_match;
  }

  // 5. Decode strictly the requested columns for the single matched row (using
  //    Late Materialization `sel_count = 1` + O(1) `ADD COLUMN` defaults).
  PaxPkLookupMatch out;
  out.found = true;
  out.row_group_idx = best_rg;
  out.mini_block_idx = best_mb;
  out.row_in_mini_block = best_row;
  out.commit_ts = best_commit_ts;

  if (!needed_col_indices.empty()) {
    out.values.reserve(needed_col_indices.size());
    SelectionVector single_sel;
    single_sel.indices.push_back(best_row);

    for (uint32_t col_idx : needed_col_indices) {
      if (col_idx >= table.columns.size()) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "PaxSegmentReader::LookupRowByPk: col_idx {} out of bounds ({})",
            col_idx, table.columns.size());
      }
      const ColumnDef& col = table.columns[col_idx];
      Vector col_vec(col.type, 1);
      if (Status st = DecodeMiniBlockColumn(
              best_rg, best_mb, col.col_id, col.type, &col_vec, &single_sel,
              /*sel_count=*/1, col.missing_default_value, nullptr,
              active_scratch);
          !st.ok()) {
        return st;
      }
      out.values.push_back(col_vec.GetValue(0));
    }
  }

  return out;
}

}  // namespace rocksql
