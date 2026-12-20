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
  for (size_t rg_idx = 0; rg_idx < footer_.row_groups.size(); ++rg_idx) {
    const RowGroupMeta& rg = footer_.row_groups[rg_idx];
    auto& index = rg_col_index_[rg_idx];
    index.reserve(rg.columns.size());
    for (size_t c = 0; c < rg.columns.size(); ++c) {
      index.emplace(rg.columns[c].col_id, static_cast<uint32_t>(c));
    }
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
  return EvaluateLedgerBoundsPruning(
      entry.is_sorted, entry.order_by_col_id, entry.min_order_key,
      entry.max_order_key, pushed_predicates, pushed_rfs);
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

}  // namespace rocksql
