// =============================================================================
// columnar/pax_segment_writer.cpp — Immutable Native PAX Segment Writer
// =============================================================================
//
// Buffers rows into RowGroups, tracks exact per-column ZoneMaps and
// `COLUMNAR_CACHE` memory usage, encodes 4K Mini-Blocks via `pax_codec`,
// writes the trailing Protobuf footer + `XXH3-64` trailer, and atomically
// renames `.tmp -> .pax` with `fsync`.
// =============================================================================

#include "columnar/pax_segment_writer.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <utility>

#include "columnar/pax_codec.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/composite_codec.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// Early RowGroup flush threshold (`128 MiB`) for any single column's buffered
// variable-length payload so wide rows never produce an individual Mini-Block
// exceeding the reader's `256 MiB` decompression safety cap.
constexpr size_t kEarlyFlushVarlenBytes = 128u * 1024u * 1024u;

[[nodiscard]] Status FsyncFd(int fd, std::string_view label) {
  while (::fsync(fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX writer: fsync failed for {}: {}", label,
                          std::strerror(errno));
  }
  return Status::Ok();
}

[[nodiscard]] Status FsyncParentDir(const std::string& file_path) {
  const fs::path parent = fs::path(file_path).parent_path();
  const std::string dir_str = parent.empty() ? "." : parent.string();

  const int dir_fd = ::open(dir_str.c_str(), O_RDONLY);
  if (dir_fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX writer: open parent dir {} failed: {}", dir_str,
                          std::strerror(errno));
  }

  Status st = Status::Ok();
  while (::fsync(dir_fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    // Some virtual filesystems reject fsync on directory FDs with EINVAL.
    if (errno == EINVAL) {
      break;
    }
    st = Status::Errorf(SqlState::INTERNAL_ERROR,
                        "PAX writer: fsync parent dir {} failed: {}", dir_str,
                        std::strerror(errno));
    break;
  }

  ::close(dir_fd);
  return st;
}

[[nodiscard]] constexpr bool IsVarLenColumn(TypeId id) noexcept {
  return id == TypeId::TEXT || id == TypeId::BYTEA || id == TypeId::JSONB ||
         id == TypeId::JSONPATH || id == TypeId::VECTOR ||
         id == TypeId::GEOMETRY || id == TypeId::ARRAY || id == TypeId::STRUCT;
}

[[nodiscard]] inline bool IsFiniteNonInvertedBBox(const BBox2D& b) noexcept {
  return std::isfinite(b.min_x) && std::isfinite(b.min_y) &&
         std::isfinite(b.max_x) && std::isfinite(b.max_y) &&
         b.min_x <= b.max_x && b.min_y <= b.max_y;
}

inline void UnionSpatialBBox(const BBox2D& src, SpatialZoneMap* dst) noexcept {
  if (!dst->has_bbox) {
    dst->bbox = src;
    dst->has_bbox = true;
  } else {
    dst->bbox.min_x = std::min(dst->bbox.min_x, src.min_x);
    dst->bbox.min_y = std::min(dst->bbox.min_y, src.min_y);
    dst->bbox.max_x = std::max(dst->bbox.max_x, src.max_x);
    dst->bbox.max_y = std::max(dst->bbox.max_y, src.max_y);
  }
}

inline void MergeSpatialZoneMap(const SpatialZoneMap& src,
                                SpatialZoneMap* dst) noexcept {
  dst->uniform_srid = MergeUniformSrid(dst->uniform_srid, src.uniform_srid);
  dst->has_empty = dst->has_empty || src.has_empty;
  if (src.has_bbox) {
    UnionSpatialBBox(src.bbox, dst);
  }
}

}  // namespace

// =============================================================================
// ColumnBuffer Helpers
// =============================================================================

void PaxSegmentWriter::ColumnBuffer::ResetForRowGroup() {
  has_any_null = false;
  valid.clear();
  bools.clear();
  i32s.clear();
  i64s.clear();
  u64s.clear();
  i128s.clear();
  intervals.clear();
  uuids.clear();
  varlen_bytes.clear();
  varlen_offsets.clear();
  if (is_system_pk || IsVarLenColumn(type.id)) {
    varlen_offsets.push_back(0);
  }

  zone_map = ColumnZoneMap{};
  // High-dimensional `VECTOR` columns, `GEOMETRY` columns (which use Stage 3A
  // `SpatialZoneMap` instead of 1D min/max bounds), and non-orderable types
  // (`JSONPATH`, `JSONPATH[]`, or `STRUCT` containing `JSONPATH`) are never
  // range-pruned via min/max ZoneMaps; skipping 1D ZoneMap construction avoids
  // invoking `KeyCodec` on non-orderable / spatial values and keeps sibling
  // scalar ZoneMaps active.
  zone_map.has_zone_map = (type.id != TypeId::VECTOR &&
                           type.id != TypeId::GEOMETRY && type.IsOrderable());
}

uint64_t PaxSegmentWriter::ColumnBuffer::EstimatedBytes() const noexcept {
  uint64_t bytes = valid.size() * sizeof(uint8_t);
  bytes += bools.size() * sizeof(uint8_t);
  bytes += i32s.size() * sizeof(int32_t);
  bytes += i64s.size() * sizeof(int64_t);
  bytes += u64s.size() * sizeof(uint64_t);
  bytes += i128s.size() * sizeof(Int128);
  bytes += intervals.size() * sizeof(PgInterval);
  bytes += uuids.size() * sizeof(PgUuid);
  bytes += varlen_bytes.size();
  bytes += varlen_offsets.size() * sizeof(uint64_t);
  bytes += zone_map.min_encoded_key.size() + zone_map.max_encoded_key.size();
  return bytes;
}

// =============================================================================
// PaxSegmentWriter Lifecycle
// =============================================================================

PaxSegmentWriter::PaxSegmentWriter(
    std::shared_ptr<const TableCatalogEntry> table, uint64_t segment_id,
    std::string output_path, PaxWriterOptions options,
    RootMemoryPool* memory_pool)
    : table_(std::move(table)),
      segment_id_(segment_id),
      output_path_(std::move(output_path)),
      options_(options),
      memory_pool_(memory_pool) {
  if (options_.row_group_target_rows == 0) {
    options_.row_group_target_rows = kDefaultRowGroupRows;
  }
  if (options_.mini_block_rows == 0) {
    options_.mini_block_rows = kMiniBlockRows;
  }
  staging_path_ =
      options_.atomic_rename ? (output_path_ + ".tmp") : output_path_;
}

PaxSegmentWriter::~PaxSegmentWriter() noexcept {
  if (!finished_) {
    Abort();
  } else {
    ReleaseTrackedMemory();
  }
}

void PaxSegmentWriter::InitColumnBuffers() {
  col_buffers_.clear();
  user_col_offset_ = options_.uses_ledger_commit_ts ? 1u : 2u;
  col_buffers_.reserve(user_col_offset_ + table_->columns.size());

  // System column 0: raw MemComparable logical PK bytes (`kSystemPkColId`).
  {
    ColumnBuffer pk_buf;
    pk_buf.col_id = kSystemPkColId;
    pk_buf.type = LogicalType{TypeId::BYTEA};
    pk_buf.is_system_pk = true;
    pk_buf.ResetForRowGroup();
    col_buffers_.push_back(std::move(pk_buf));
  }

  // System column 1: MVCC `_commit_ts` (`kSystemCommitTsColId`). Omitted
  // completely (`0` bytes on disk) for authoritative ledger segments where all
  // rows share `PaxLedgerEntry::created_commit_ts`.
  if (!options_.uses_ledger_commit_ts) {
    ColumnBuffer ts_buf;
    ts_buf.col_id = kSystemCommitTsColId;
    ts_buf.type = LogicalType{TypeId::INT8};
    ts_buf.is_system_commit_ts = true;
    ts_buf.ResetForRowGroup();
    col_buffers_.push_back(std::move(ts_buf));
  }

  // User columns + hidden `_rowid` (every entry in `table_->columns`).
  for (const ColumnDef& col : table_->columns) {
    ColumnBuffer buf;
    buf.col_id = col.col_id;
    buf.type = col.type;
    buf.ResetForRowGroup();
    col_buffers_.push_back(std::move(buf));
  }
}

Status PaxSegmentWriter::Open() {
  if (opened_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentWriter::Open called twice");
  }
  if (table_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentWriter::Open: null table catalog entry");
  }
  if (options_.order_by_col_ids.size() != options_.order_by_desc.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentWriter::Open: order_by_col_ids count {} != order_by_desc "
        "count {}",
        options_.order_by_col_ids.size(), options_.order_by_desc.size());
  }

  const fs::path parent = fs::path(staging_path_).parent_path();
  if (!parent.empty()) {
    std::error_code ec;
    fs::create_directories(parent, ec);
    if (ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "PAX writer: failed to create directory {}: {}",
                            parent.string(), ec.message());
    }
  }

  fd_ = ::open(staging_path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd_ < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX writer: failed to open {}: {}", staging_path_,
                          std::strerror(errno));
  }

  // Mark opened immediately after creating the staging file so any error while
  // writing the header cleanly unlinks `staging_path_` inside `Abort()`.
  opened_ = true;

  // Write 8-byte file header: `"RSPX"` | version (u16 LE) | flags (u16 LE).
  std::string header;
  header.reserve(kPaxHeaderBytes);
  header.append(kPaxMagic.data(), kPaxMagic.size());
  binary_codec::AppendU16Le(&header, kPaxFormatVersion);
  binary_codec::AppendU16Le(&header, 0);

  if (Status st = WriteAll(header.data(), header.size()); !st.ok()) {
    Abort();
    return st;
  }

  InitColumnBuffers();
  return Status::Ok();
}

void PaxSegmentWriter::UpdateZoneMapNonNull(ColumnBuffer* buf,
                                            std::string_view encoded_key) {
  ColumnZoneMap& zm = buf->zone_map;

  if (encoded_key.size() > kMaxZoneMapKeyBytes) {
    // Exceeded 128-byte cap: disable ZoneMap bounds for this RowGroup while
    // keeping `has_non_null = true` and exact `null_count`.
    zm.has_zone_map = false;
    zm.min_encoded_key.clear();
    zm.max_encoded_key.clear();
    zm.has_non_null = true;
    return;
  }

  if (zm.has_zone_map) {
    if (!zm.has_non_null) {
      zm.min_encoded_key.assign(encoded_key.data(), encoded_key.size());
      zm.max_encoded_key.assign(encoded_key.data(), encoded_key.size());
    } else {
      if (encoded_key < zm.min_encoded_key) {
        zm.min_encoded_key.assign(encoded_key.data(), encoded_key.size());
      }
      if (encoded_key > zm.max_encoded_key) {
        zm.max_encoded_key.assign(encoded_key.data(), encoded_key.size());
      }
    }
  }

  zm.has_non_null = true;
}

bool PaxSegmentWriter::ShouldFlushRowGroupEarly() const noexcept {
  for (const ColumnBuffer& buf : col_buffers_) {
    if (buf.varlen_bytes.size() >= kEarlyFlushVarlenBytes) {
      return true;
    }
  }
  return false;
}

void PaxSegmentWriter::SyncTrackedMemory() noexcept {
  if (memory_pool_ == nullptr) {
    return;
  }

  uint64_t target = 0;
  for (const ColumnBuffer& buf : col_buffers_) {
    target += buf.EstimatedBytes();
  }

  if (target > tracked_bytes_) {
    memory_pool_->ForceReserve(target - tracked_bytes_,
                               MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = target;
  } else if (target < tracked_bytes_) {
    memory_pool_->Release(tracked_bytes_ - target,
                          MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = target;
  }
}

void PaxSegmentWriter::ReleaseTrackedMemory() noexcept {
  if (memory_pool_ != nullptr && tracked_bytes_ > 0) {
    memory_pool_->Release(tracked_bytes_, MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = 0;
  }
}

Status PaxSegmentWriter::WriteAll(const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t remaining = len;

  while (remaining > 0) {
    const ssize_t n = ::write(fd_, ptr, remaining);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "PAX writer: write failed on {}: {}", staging_path_,
                            std::strerror(errno));
    }
    if (n == 0) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "PAX writer: short write (0 bytes) on {}",
                            staging_path_);
    }
    ptr += n;
    remaining -= static_cast<size_t>(n);
    current_offset_ += static_cast<uint64_t>(n);
  }

  return Status::Ok();
}

// =============================================================================
// Row Ingestion (`AppendRow` & Vectorized `AppendBatch`)
// =============================================================================

Status PaxSegmentWriter::AppendRow(std::string_view pk_bytes,
                                   uint64_t commit_ts,
                                   std::span<const Value> values) {
  if (!opened_ || finished_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentWriter::AppendRow: writer is not open");
  }
  if (values.size() != table_->columns.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentWriter::AppendRow: expected {} columns, got {}",
        table_->columns.size(), values.size());
  }

  // Pre-append Mini-Block safety guard: if appending this row's variable-length
  // payload would push any column past `kEarlyFlushVarlenBytes` (128 MiB),
  // flush the buffered RowGroup first so wide detoasted values (up to 256 MiB)
  // never overflow `kMaxMiniBlockUncompressedBytes`.
  if (buffered_rows_ > 0) {
    bool needs_pre_flush =
        (col_buffers_[0].varlen_bytes.size() + pk_bytes.size() >
         kEarlyFlushVarlenBytes);
    for (size_t c = 0; !needs_pre_flush && c < values.size(); ++c) {
      const Value& v = values[c];
      if (v.IsNull()) {
        continue;
      }
      const ColumnBuffer& buf = col_buffers_[user_col_offset_ + c];
      size_t add_bytes = 0;
      switch (buf.type.id) {
        case TypeId::TEXT:
          add_bytes = v.GetText().size();
          break;
        case TypeId::BYTEA:
          add_bytes = v.GetBytea().size();
          break;
        case TypeId::JSONB:
          add_bytes = v.GetJsonb().size();
          break;
        case TypeId::JSONPATH:
          add_bytes = v.GetJsonpath().size();
          break;
        case TypeId::VECTOR:
          add_bytes = v.GetVectorBytes().size();
          break;
        case TypeId::GEOMETRY:
          add_bytes = v.GetGeometryBytes().size();
          break;
        default:
          break;
      }
      if (add_bytes > 0 &&
          buf.varlen_bytes.size() + add_bytes > kEarlyFlushVarlenBytes) {
        needs_pre_flush = true;
      }
    }
    if (needs_pre_flush) {
      if (Status st = FlushRowGroup(); !st.ok()) {
        return st;
      }
    }
  }

  // Update segment-wide commit timestamp range (skipped when the segment relies
  // on authoritative ledger-level `created_commit_ts`).
  if (!options_.uses_ledger_commit_ts) {
    if (!has_commit_ts_) {
      min_commit_ts_ = commit_ts;
      max_commit_ts_ = commit_ts;
      has_commit_ts_ = true;
    } else {
      min_commit_ts_ = std::min(min_commit_ts_, commit_ts);
      max_commit_ts_ = std::max(max_commit_ts_, commit_ts);
    }
  }

  // System column 0: `_pk_bytes`.
  {
    ColumnBuffer& pk_buf = col_buffers_[0];
    pk_buf.valid.push_back(1);
    pk_buf.varlen_bytes.append(pk_bytes.data(), pk_bytes.size());
    pk_buf.varlen_offsets.push_back(
        static_cast<uint64_t>(pk_buf.varlen_bytes.size()));
    UpdateZoneMapNonNull(&pk_buf, pk_bytes);
  }

  // System column 1: `_commit_ts` (omitted when `uses_ledger_commit_ts`).
  if (!options_.uses_ledger_commit_ts) {
    ColumnBuffer& ts_buf = col_buffers_[1];
    ts_buf.valid.push_back(1);
    ts_buf.u64s.push_back(commit_ts);
    key_scratch_.clear();
    binary_codec::AppendU64Be(&key_scratch_, commit_ts);
    UpdateZoneMapNonNull(&ts_buf, key_scratch_);
  }

  // User columns + hidden `_rowid`.
  for (size_t c = 0; c < values.size(); ++c) {
    ColumnBuffer& buf = col_buffers_[user_col_offset_ + c];
    const Value& v = values[c];

    if (v.IsNull()) {
      buf.has_any_null = true;
      buf.valid.push_back(0);
      buf.zone_map.null_count++;

      switch (buf.type.id) {
        case TypeId::BOOLEAN:
          buf.bools.push_back(0);
          break;
        case TypeId::INT4:
        case TypeId::DATE:
          buf.i32s.push_back(0);
          break;
        case TypeId::INT8:
        case TypeId::TIMESTAMP:
        case TypeId::TIMESTAMPTZ:
          buf.i64s.push_back(0);
          break;
        case TypeId::FLOAT8:
          buf.u64s.push_back(0);
          break;
        case TypeId::NUMERIC:
          buf.i128s.push_back(0);
          break;
        case TypeId::INTERVAL:
          buf.intervals.push_back(PgInterval{});
          break;
        case TypeId::UUID:
          buf.uuids.push_back(PgUuid{});
          break;
        case TypeId::TEXT:
        case TypeId::BYTEA:
        case TypeId::JSONB:
        case TypeId::JSONPATH:
        case TypeId::VECTOR:
        case TypeId::GEOMETRY:
        case TypeId::ARRAY:
        case TypeId::STRUCT:
          buf.varlen_offsets.push_back(
              static_cast<uint64_t>(buf.varlen_bytes.size()));
          break;
        default:
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "PaxSegmentWriter: unsupported column type");
      }
      continue;
    }

    const bool vector_type_compat =
        (v.Type().id == TypeId::VECTOR && buf.type.id == TypeId::VECTOR &&
         (v.Type().vector_dim == 0 || buf.type.vector_dim == 0 ||
          v.Type().vector_dim == buf.type.vector_dim));
    const bool geom_type_compat =
        (v.Type().id == TypeId::GEOMETRY && buf.type.id == TypeId::GEOMETRY &&
         (buf.type.GeomSubtype() == GeometrySubtype::ANY ||
          v.Type().GeomSubtype() == GeometrySubtype::ANY ||
          v.Type().GeomSubtype() == buf.type.GeomSubtype()) &&
         (buf.type.GeomSrid() == 0 || v.Type().GeomSrid() == 0 ||
          v.Type().GeomSrid() == buf.type.GeomSrid()));
    if (v.Type() != buf.type && !vector_type_compat && !geom_type_compat) {
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "PaxSegmentWriter: column '{}' expects {}, got {}",
                            table_->columns[c].name, buf.type.Name(),
                            v.Type().Name());
    }

    buf.valid.push_back(1);
    switch (buf.type.id) {
      case TypeId::BOOLEAN:
        buf.bools.push_back(v.GetBool() ? 1u : 0u);
        break;
      case TypeId::INT4:
        buf.i32s.push_back(v.GetInt4());
        break;
      case TypeId::DATE:
        buf.i32s.push_back(v.GetDate());
        break;
      case TypeId::INT8:
        buf.i64s.push_back(v.GetInt8());
        break;
      case TypeId::TIMESTAMP:
        buf.i64s.push_back(v.GetTimestamp());
        break;
      case TypeId::TIMESTAMPTZ:
        buf.i64s.push_back(v.GetTimestampTz());
        break;
      case TypeId::FLOAT8:
        buf.u64s.push_back(std::bit_cast<uint64_t>(v.GetFloat8()));
        break;
      case TypeId::NUMERIC:
        buf.i128s.push_back(v.GetNumeric());
        break;
      case TypeId::INTERVAL:
        buf.intervals.push_back(v.GetInterval());
        break;
      case TypeId::UUID:
        buf.uuids.push_back(v.GetUuid());
        break;
      case TypeId::TEXT: {
        const std::string& s = v.GetText();
        buf.varlen_bytes.append(s.data(), s.size());
        buf.varlen_offsets.push_back(
            static_cast<uint64_t>(buf.varlen_bytes.size()));
        break;
      }
      case TypeId::BYTEA: {
        const std::string& s = v.GetBytea();
        buf.varlen_bytes.append(s.data(), s.size());
        buf.varlen_offsets.push_back(
            static_cast<uint64_t>(buf.varlen_bytes.size()));
        break;
      }
      case TypeId::JSONB: {
        const std::string& s = v.GetJsonb();
        buf.varlen_bytes.append(s.data(), s.size());
        buf.varlen_offsets.push_back(
            static_cast<uint64_t>(buf.varlen_bytes.size()));
        break;
      }
      case TypeId::JSONPATH: {
        const std::string& s = v.GetJsonpath();
        buf.varlen_bytes.append(s.data(), s.size());
        buf.varlen_offsets.push_back(
            static_cast<uint64_t>(buf.varlen_bytes.size()));
        break;
      }
      case TypeId::VECTOR: {
        const std::string& s = v.GetVectorBytes();
        buf.varlen_bytes.append(s.data(), s.size());
        buf.varlen_offsets.push_back(
            static_cast<uint64_t>(buf.varlen_bytes.size()));
        break;
      }
      case TypeId::GEOMETRY: {
        const std::string& s = v.GetGeometryBytes();
        buf.varlen_bytes.append(s.data(), s.size());
        buf.varlen_offsets.push_back(
            static_cast<uint64_t>(buf.varlen_bytes.size()));
        break;
      }
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        EncodeCompositeCell(v, &buf.varlen_bytes);
        buf.varlen_offsets.push_back(
            static_cast<uint64_t>(buf.varlen_bytes.size()));
        break;
      }
      default:
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "PaxSegmentWriter: unsupported column type");
    }

    if (buf.zone_map.has_zone_map) {
      key_scratch_.clear();
      KeyCodec::EncodeValueAsc(v, &key_scratch_);
      UpdateZoneMapNonNull(&buf, key_scratch_);
    } else {
      buf.zone_map.has_non_null = true;
    }
  }

  ++buffered_rows_;
  SyncTrackedMemory();

  if (buffered_rows_ >= options_.row_group_target_rows ||
      ShouldFlushRowGroupEarly()) {
    return FlushRowGroup();
  }

  return Status::Ok();
}

Status PaxSegmentWriter::AppendBatch(const DataChunk& chunk,
                                     std::span<const std::string_view> pk_bytes,
                                     std::span<const uint64_t> commit_ts) {
  if (!opened_ || finished_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentWriter::AppendBatch: writer is not open");
  }
  if (chunk.column_count() != table_->columns.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentWriter::AppendBatch: expected {} columns, got {}",
        table_->columns.size(), chunk.column_count());
  }
  if (pk_bytes.size() != chunk.size() || commit_ts.size() != chunk.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PaxSegmentWriter::AppendBatch: pk_bytes/commit_ts size mismatch");
  }

  const size_t n = chunk.size();
  if (n == 0) {
    return Status::Ok();
  }

  // Validate column types once per batch and extract unified read views.
  const size_t ncols = table_->columns.size();
  std::vector<UnifiedVectorFormat> ufs(ncols);
  for (size_t c = 0; c < ncols; ++c) {
    if (chunk.data(c).type() != table_->columns[c].type) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "PaxSegmentWriter::AppendBatch: column '{}' expects {}, got {}",
          table_->columns[c].name, table_->columns[c].type.Name(),
          chunk.data(c).type().Name());
    }
    chunk.data(c).ToUnifiedFormat(n, &ufs[c]);
  }

  KeyCodec::KeyBuilder kb(&key_scratch_);
  size_t row = 0;
  std::vector<size_t> slice_varlen(ncols, 0u);
  while (row < n) {
    const size_t room = options_.row_group_target_rows - buffered_rows_;
    const size_t max_take = std::min(room, n - row);

    // Pre-append Mini-Block safety guard: cap `take` so no varlen column's
    // buffered bytes exceed `kEarlyFlushVarlenBytes` (128 MiB). If row `row`
    // alone would push a non-empty buffer over budget, flush first so large
    // detoasted values land cleanly in their own RowGroup without tripping
    // `kMaxMiniBlockUncompressedBytes` (256 MiB).
    size_t take = 0;
    size_t pk_accum = col_buffers_[0].varlen_bytes.size();
    for (size_t c = 0; c < ncols; ++c) {
      slice_varlen[c] = col_buffers_[user_col_offset_ + c].varlen_bytes.size();
    }
    for (size_t i = 0; i < max_take; ++i) {
      const size_t r = row + i;
      bool exceeds = (pk_accum + pk_bytes[r].size() > kEarlyFlushVarlenBytes);
      for (size_t c = 0; !exceeds && c < ncols; ++c) {
        const TypeId tid = col_buffers_[user_col_offset_ + c].type.id;
        if (tid != TypeId::TEXT && tid != TypeId::BYTEA &&
            tid != TypeId::JSONB && tid != TypeId::JSONPATH &&
            tid != TypeId::GEOMETRY) {
          continue;
        }
        const UnifiedVectorFormat& uf = ufs[c];
        const uint32_t phys = uf.get_index(r);
        if (!uf.IsValid(phys)) {
          continue;
        }
        const size_t add = uf.GetData<std::string_view>()[phys].size();
        if (slice_varlen[c] + add > kEarlyFlushVarlenBytes) {
          exceeds = true;
        }
      }
      if (exceeds) {
        if (i == 0 && buffered_rows_ > 0) {
          if (Status st = FlushRowGroup(); !st.ok()) {
            return st;
          }
          take = 0;
          break;
        }
        if (i == 0) {
          take = 1;
        }
        break;
      }
      pk_accum += pk_bytes[r].size();
      for (size_t c = 0; c < ncols; ++c) {
        const TypeId tid = col_buffers_[user_col_offset_ + c].type.id;
        if (tid != TypeId::TEXT && tid != TypeId::BYTEA &&
            tid != TypeId::JSONB && tid != TypeId::JSONPATH &&
            tid != TypeId::GEOMETRY) {
          continue;
        }
        const UnifiedVectorFormat& uf = ufs[c];
        const uint32_t phys = uf.get_index(r);
        if (uf.IsValid(phys)) {
          slice_varlen[c] += uf.GetData<std::string_view>()[phys].size();
        }
      }
      take = i + 1u;
    }
    if (take == 0) {
      continue;
    }

    // Append system columns `_pk_bytes` and (when materialized) `_commit_ts`.
    ColumnBuffer& pk_buf = col_buffers_[0];
    ColumnBuffer* ts_buf =
        options_.uses_ledger_commit_ts ? nullptr : &col_buffers_[1];
    for (size_t i = 0; i < take; ++i) {
      const size_t r = row + i;

      pk_buf.valid.push_back(1);
      pk_buf.varlen_bytes.append(pk_bytes[r].data(), pk_bytes[r].size());
      pk_buf.varlen_offsets.push_back(
          static_cast<uint64_t>(pk_buf.varlen_bytes.size()));
      UpdateZoneMapNonNull(&pk_buf, pk_bytes[r]);

      if (ts_buf != nullptr) {
        const uint64_t ts = commit_ts[r];
        if (!has_commit_ts_) {
          min_commit_ts_ = ts;
          max_commit_ts_ = ts;
          has_commit_ts_ = true;
        } else {
          min_commit_ts_ = std::min(min_commit_ts_, ts);
          max_commit_ts_ = std::max(max_commit_ts_, ts);
        }

        ts_buf->valid.push_back(1);
        ts_buf->u64s.push_back(ts);
        key_scratch_.clear();
        binary_codec::AppendU64Be(&key_scratch_, ts);
        UpdateZoneMapNonNull(ts_buf, key_scratch_);
      }
    }

    // Append each column vector directly using `UnifiedVectorFormat`.
    for (size_t c = 0; c < ncols; ++c) {
      ColumnBuffer& buf = col_buffers_[user_col_offset_ + c];
      const UnifiedVectorFormat& uf = ufs[c];
      const Vector& vec = chunk.data(c);

      for (size_t i = 0; i < take; ++i) {
        const size_t r = row + i;
        const uint32_t phys = uf.get_index(r);
        if (!uf.IsValid(phys)) {
          buf.has_any_null = true;
          buf.valid.push_back(0);
          buf.zone_map.null_count++;

          switch (buf.type.id) {
            case TypeId::BOOLEAN:
              buf.bools.push_back(0);
              break;
            case TypeId::INT4:
            case TypeId::DATE:
              buf.i32s.push_back(0);
              break;
            case TypeId::INT8:
            case TypeId::TIMESTAMP:
            case TypeId::TIMESTAMPTZ:
              buf.i64s.push_back(0);
              break;
            case TypeId::FLOAT8:
              buf.u64s.push_back(0);
              break;
            case TypeId::NUMERIC:
              buf.i128s.push_back(0);
              break;
            case TypeId::INTERVAL:
              buf.intervals.push_back(PgInterval{});
              break;
            case TypeId::UUID:
              buf.uuids.push_back(PgUuid{});
              break;
            case TypeId::TEXT:
            case TypeId::BYTEA:
            case TypeId::JSONB:
            case TypeId::JSONPATH:
            case TypeId::VECTOR:
            case TypeId::GEOMETRY:
            case TypeId::ARRAY:
            case TypeId::STRUCT:
              buf.varlen_offsets.push_back(
                  static_cast<uint32_t>(buf.varlen_bytes.size()));
              break;
            default:
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "PaxSegmentWriter: unsupported column type");
          }
          continue;
        }

        buf.valid.push_back(1);
        const bool need_zm = buf.zone_map.has_zone_map;
        if (need_zm) {
          kb.Reset();
        }

        switch (buf.type.id) {
          case TypeId::BOOLEAN: {
            const bool v = uf.GetData<uint8_t>()[phys] != 0;
            buf.bools.push_back(v ? 1u : 0u);
            if (need_zm)
              kb.AppendBool(v);
            break;
          }
          case TypeId::INT4: {
            const int32_t v = uf.GetData<int32_t>()[phys];
            buf.i32s.push_back(v);
            if (need_zm)
              kb.AppendInt4(v);
            break;
          }
          case TypeId::DATE: {
            const int32_t v = uf.GetData<int32_t>()[phys];
            buf.i32s.push_back(v);
            if (need_zm)
              kb.AppendDate(v);
            break;
          }
          case TypeId::INT8: {
            const int64_t v = uf.GetData<int64_t>()[phys];
            buf.i64s.push_back(v);
            if (need_zm)
              kb.AppendInt8(v);
            break;
          }
          case TypeId::TIMESTAMP: {
            const int64_t v = uf.GetData<int64_t>()[phys];
            buf.i64s.push_back(v);
            if (need_zm)
              kb.AppendTimestamp(v);
            break;
          }
          case TypeId::TIMESTAMPTZ: {
            const int64_t v = uf.GetData<int64_t>()[phys];
            buf.i64s.push_back(v);
            if (need_zm)
              kb.AppendTimestampTz(v);
            break;
          }
          case TypeId::FLOAT8: {
            const double v = uf.GetData<double>()[phys];
            buf.u64s.push_back(std::bit_cast<uint64_t>(v));
            if (need_zm)
              kb.AppendFloat8(v);
            break;
          }
          case TypeId::NUMERIC: {
            const Int128 v = uf.GetData<Int128>()[phys];
            buf.i128s.push_back(v);
            if (need_zm)
              kb.AppendNumeric(v);
            break;
          }
          case TypeId::INTERVAL: {
            const PgInterval v = uf.GetData<PgInterval>()[phys];
            buf.intervals.push_back(v);
            if (need_zm)
              kb.AppendInterval(v);
            break;
          }
          case TypeId::UUID: {
            const PgUuid v = uf.GetData<PgUuid>()[phys];
            buf.uuids.push_back(v);
            if (need_zm)
              kb.AppendUuid(v);
            break;
          }
          case TypeId::TEXT: {
            const std::string_view sv = uf.GetData<std::string_view>()[phys];
            buf.varlen_bytes.append(sv.data(), sv.size());
            buf.varlen_offsets.push_back(
                static_cast<uint32_t>(buf.varlen_bytes.size()));
            if (need_zm)
              kb.AppendText(sv);
            break;
          }
          case TypeId::BYTEA: {
            const std::string_view sv = uf.GetData<std::string_view>()[phys];
            buf.varlen_bytes.append(sv.data(), sv.size());
            buf.varlen_offsets.push_back(
                static_cast<uint32_t>(buf.varlen_bytes.size()));
            if (need_zm)
              kb.AppendBytea(sv);
            break;
          }
          case TypeId::JSONB: {
            const std::string_view sv = uf.GetData<std::string_view>()[phys];
            buf.varlen_bytes.append(sv.data(), sv.size());
            buf.varlen_offsets.push_back(
                static_cast<uint32_t>(buf.varlen_bytes.size()));
            if (need_zm)
              kb.AppendJsonb(sv);
            break;
          }
          case TypeId::JSONPATH:
          case TypeId::VECTOR:
          case TypeId::GEOMETRY: {
            const std::string_view sv = uf.GetData<std::string_view>()[phys];
            buf.varlen_bytes.append(sv.data(), sv.size());
            buf.varlen_offsets.push_back(
                static_cast<uint32_t>(buf.varlen_bytes.size()));
            break;
          }
          case TypeId::ARRAY:
          case TypeId::STRUCT: {
            const Value val = vec.GetValue(r);
            EncodeCompositeCell(val, &buf.varlen_bytes);
            buf.varlen_offsets.push_back(
                static_cast<uint32_t>(buf.varlen_bytes.size()));
            if (need_zm)
              kb.AppendValue(val);
            break;
          }
          default:
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "PaxSegmentWriter: unsupported column type");
        }

        if (need_zm) {
          UpdateZoneMapNonNull(&buf, key_scratch_);
        } else {
          buf.zone_map.has_non_null = true;
        }
      }
    }

    buffered_rows_ += static_cast<uint32_t>(take);
    row += take;
    SyncTrackedMemory();

    if (buffered_rows_ >= options_.row_group_target_rows ||
        ShouldFlushRowGroupEarly()) {
      if (Status st = FlushRowGroup(); !st.ok()) {
        return st;
      }
    }
  }

  return Status::Ok();
}

// =============================================================================
// RowGroup Flush & Segment Finalization
// =============================================================================

Status PaxSegmentWriter::FlushRowGroup() {
  if (buffered_rows_ == 0) {
    return Status::Ok();
  }

  RowGroupMeta rg;
  rg.row_group_id = static_cast<uint32_t>(row_groups_.size());
  rg.row_count = buffered_rows_;
  rg.base_row_id = total_rows_flushed_;
  rg.mini_block_rows = options_.mini_block_rows;
  rg.columns.reserve(col_buffers_.size());

  const uint32_t num_mbs = rg.MiniBlockCount();

  for (ColumnBuffer& buf : col_buffers_) {
    ColumnChunkMeta col_meta;
    col_meta.col_id = buf.col_id;
    col_meta.type_id = buf.type.id;

    // Finalize ZoneMap: if the RowGroup had zero non-NULL values, clear
    // `has_zone_map` so readers never inspect empty bounds.
    if (!buf.zone_map.has_non_null) {
      buf.zone_map.has_zone_map = false;
      buf.zone_map.min_encoded_key.clear();
      buf.zone_map.max_encoded_key.clear();
    }
    col_meta.zone_map = std::move(buf.zone_map);
    col_meta.mini_blocks.reserve(num_mbs);

    const bool is_geom = (buf.type.id == TypeId::GEOMETRY);
    bool rg_has_spatial_zm = is_geom;
    SpatialZoneMap rg_spatial_zm{};

    for (uint32_t mb_idx = 0; mb_idx < num_mbs; ++mb_idx) {
      const uint32_t start = mb_idx * options_.mini_block_rows;
      const uint32_t count =
          std::min(options_.mini_block_rows, buffered_rows_ - start);

      PaxRawColumnSlice slice;
      slice.type = buf.type;
      slice.is_unsigned_u64 = buf.is_system_commit_ts;
      slice.start_row = start;
      slice.row_count = count;
      slice.valid = buf.has_any_null ? buf.valid.data() : nullptr;

      slice.bools = buf.bools.empty() ? nullptr : buf.bools.data();
      slice.i32s = buf.i32s.empty() ? nullptr : buf.i32s.data();
      slice.i64s = buf.i64s.empty() ? nullptr : buf.i64s.data();
      slice.u64s = buf.u64s.empty() ? nullptr : buf.u64s.data();
      slice.i128s = buf.i128s.empty() ? nullptr : buf.i128s.data();
      slice.intervals = buf.intervals.empty() ? nullptr : buf.intervals.data();
      slice.uuids = buf.uuids.empty() ? nullptr : buf.uuids.data();
      slice.varlen_bytes = buf.varlen_bytes.data();
      slice.varlen_offsets =
          buf.varlen_offsets.empty() ? nullptr : buf.varlen_offsets.data();

      auto encoded_res =
          EncodePaxMiniBlock(slice, options_.compression, options_.zstd_level,
                             options_.forced_encoding,
                             options_.enable_ts_codecs);
      if (!encoded_res.ok()) {
        return encoded_res.status();
      }
      EncodedMiniBlock encoded = std::move(encoded_res).value();

      if (is_geom) {
        bool mb_has_spatial_zm = true;
        SpatialZoneMap mb_spatial_zm{};
        for (uint32_t r = 0; r < count; ++r) {
          const uint32_t row_idx = start + r;
          if (buf.has_any_null && buf.valid[row_idx] == 0) {
            continue;
          }
          const uint64_t begin = buf.varlen_offsets[row_idx];
          const uint64_t end = buf.varlen_offsets[row_idx + 1u];
          const std::string_view raw(buf.varlen_bytes.data() + begin,
                                     static_cast<size_t>(end - begin));
          auto hdr_res = geometry_codec::ReadHeader(raw);
          if (!hdr_res.ok()) {
            // Conservatively disable spatial pruning for both this Mini-Block
            // and the enclosing RowGroup if any cell header is malformed.
            mb_has_spatial_zm = false;
            mb_spatial_zm = SpatialZoneMap{};
            rg_has_spatial_zm = false;
            rg_spatial_zm = SpatialZoneMap{};
            break;
          }
          const GeometryHeader& hdr = hdr_res.value();
          mb_spatial_zm.uniform_srid =
              MergeUniformSrid(mb_spatial_zm.uniform_srid, hdr.srid);
          if (hdr.is_empty()) {
            mb_spatial_zm.has_empty = true;
          } else if (IsFiniteNonInvertedBBox(hdr.bbox)) {
            UnionSpatialBBox(hdr.bbox, &mb_spatial_zm);
          } else {
            mb_has_spatial_zm = false;
            mb_spatial_zm = SpatialZoneMap{};
            rg_has_spatial_zm = false;
            rg_spatial_zm = SpatialZoneMap{};
            break;
          }
        }

        encoded.meta.has_spatial_zone_map = mb_has_spatial_zm;
        encoded.meta.spatial_zone_map = mb_spatial_zm;
        if (rg_has_spatial_zm && mb_has_spatial_zm) {
          MergeSpatialZoneMap(mb_spatial_zm, &rg_spatial_zm);
        }
      }

      encoded.meta.offset = current_offset_;
      if (!encoded.payload.empty()) {
        if (Status st =
                WriteAll(encoded.payload.data(), encoded.payload.size());
            !st.ok()) {
          return st;
        }
      }

      col_meta.mini_blocks.push_back(encoded.meta);
    }

    if (is_geom) {
      col_meta.zone_map.has_spatial_zone_map = rg_has_spatial_zm;
      col_meta.zone_map.spatial_zone_map =
          rg_has_spatial_zm ? rg_spatial_zm : SpatialZoneMap{};
    }

    rg.columns.push_back(std::move(col_meta));
    buf.ResetForRowGroup();
  }

  total_rows_flushed_ += buffered_rows_;
  buffered_rows_ = 0;
  row_groups_.push_back(std::move(rg));

  SyncTrackedMemory();
  return Status::Ok();
}

Result<PaxSegmentMeta> PaxSegmentWriter::Finish() {
  if (!opened_ || finished_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxSegmentWriter::Finish: writer is not open");
  }

  if (Status st = FlushRowGroup(); !st.ok()) {
    Abort();
    return st;
  }

  PaxSegmentFooter footer;
  footer.format_version = kPaxFormatVersion;
  footer.segment_id = segment_id_;
  footer.table_id = table_->table_id;
  footer.storage_id = table_->effective_storage_id();
  footer.schema_version = table_->schema_version;
  footer.total_rows = total_rows_flushed_;
  footer.min_commit_ts =
      (!options_.uses_ledger_commit_ts && has_commit_ts_) ? min_commit_ts_ : 0;
  footer.max_commit_ts =
      (!options_.uses_ledger_commit_ts && has_commit_ts_) ? max_commit_ts_ : 0;
  footer.row_groups = std::move(row_groups_);
  footer.order_by_col_ids = options_.order_by_col_ids;
  footer.order_by_desc = options_.order_by_desc;
  footer.is_sorted = options_.is_sorted;
  footer.uses_ledger_commit_ts = options_.uses_ledger_commit_ts;

  auto footer_bytes_res = EncodePaxFooter(footer);
  if (!footer_bytes_res.ok()) {
    Abort();
    return footer_bytes_res.status();
  }
  const std::string footer_bytes = std::move(footer_bytes_res).value();

  if (footer_bytes.size() > std::numeric_limits<uint32_t>::max()) {
    Abort();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PAX writer: serialized footer exceeds 4 GiB");
  }

  const uint64_t footer_xxh3 = HashBytes64(footer_bytes);

  if (!footer_bytes.empty()) {
    if (Status st = WriteAll(footer_bytes.data(), footer_bytes.size());
        !st.ok()) {
      Abort();
      return st;
    }
  }

  // Write 16-byte trailer: `[footer_len: u32 LE | footer_xxh3: u64 LE | "RSPX"]`.
  std::string trailer;
  trailer.reserve(kPaxTrailerBytes);
  binary_codec::AppendU32Le(&trailer,
                            static_cast<uint32_t>(footer_bytes.size()));
  binary_codec::AppendU64Le(&trailer, footer_xxh3);
  trailer.append(kPaxMagic.data(), kPaxMagic.size());

  if (Status st = WriteAll(trailer.data(), trailer.size()); !st.ok()) {
    Abort();
    return st;
  }

  if (options_.fsync_on_finish) {
    if (Status st = FsyncFd(fd_, staging_path_); !st.ok()) {
      Abort();
      return st;
    }
  }

  if (::close(fd_) != 0) {
    fd_ = -1;
    Abort();
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "PAX writer: close failed on {}: {}", staging_path_,
                          std::strerror(errno));
  }
  fd_ = -1;

  if (options_.atomic_rename) {
    if (::rename(staging_path_.c_str(), output_path_.c_str()) != 0) {
      const int err = errno;
      std::error_code ec;
      fs::remove(staging_path_, ec);
      ReleaseTrackedMemory();
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "PAX writer: atomic rename {} -> {} failed: {}",
                            staging_path_, output_path_, std::strerror(err));
    }

    if (options_.fsync_on_finish) {
      if (Status st = FsyncParentDir(output_path_); !st.ok()) {
        ReleaseTrackedMemory();
        return st;
      }
    }
  }

  finished_ = true;
  col_buffers_.clear();
  ReleaseTrackedMemory();

  PaxSegmentMeta meta;
  meta.segment_id = segment_id_;
  meta.file_path = output_path_;
  meta.file_size_bytes = current_offset_;
  meta.total_rows = footer.total_rows;
  meta.min_commit_ts = footer.min_commit_ts;
  meta.max_commit_ts = footer.max_commit_ts;
  meta.row_group_count = static_cast<uint32_t>(footer.row_groups.size());
  meta.is_sorted = footer.is_sorted;

  // Compute segment-wide MemComparable ascending bounds for the leading
  // clustering column (`order_by_col_ids[0]`) across all RowGroups so ledger
  // entries can prune entire segments before opening the `.pax` file.
  if (footer.is_sorted && !footer.order_by_col_ids.empty() &&
      !footer.row_groups.empty()) {
    const uint32_t lead_col_id = footer.order_by_col_ids[0];
    bool all_valid = true;
    bool any_non_null = false;
    std::string seg_min;
    std::string seg_max;

    for (const RowGroupMeta& rg : footer.row_groups) {
      if (rg.row_count == 0) {
        continue;
      }
      const ColumnChunkMeta* col = rg.FindColumn(lead_col_id);
      if (col == nullptr) {
        all_valid = false;
        break;
      }
      if (!col->zone_map.has_non_null) {
        // An all-NULL RowGroup contributes zero non-NULL values and does not
        // invalidate non-NULL bounds from sibling RowGroups.
        continue;
      }
      if (!col->zone_map.has_zone_map) {
        all_valid = false;
        break;
      }
      if (!any_non_null) {
        seg_min = col->zone_map.min_encoded_key;
        seg_max = col->zone_map.max_encoded_key;
        any_non_null = true;
      } else {
        if (col->zone_map.min_encoded_key < seg_min) {
          seg_min = col->zone_map.min_encoded_key;
        }
        if (col->zone_map.max_encoded_key > seg_max) {
          seg_max = col->zone_map.max_encoded_key;
        }
      }
    }

    if (all_valid && any_non_null) {
      meta.order_by_col_id = lead_col_id;
      meta.min_order_key = std::move(seg_min);
      meta.max_order_key = std::move(seg_max);
    }
  }

  meta.footer = std::move(footer);
  return meta;
}

void PaxSegmentWriter::Abort() noexcept {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }

  if (opened_ && !finished_) {
    std::error_code ec;
    fs::remove(staging_path_, ec);
  }

  finished_ = true;
  col_buffers_.clear();
  row_groups_.clear();
  buffered_rows_ = 0;
  ReleaseTrackedMemory();
}

}  // namespace rocksql
