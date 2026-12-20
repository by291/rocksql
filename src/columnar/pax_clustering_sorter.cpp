// =============================================================================
// columnar/pax_clustering_sorter.cpp — Memory-Bounded Spillable PAX Clustering
//                                      Sorter
// =============================================================================
//
// Encodes composite MemComparable sort keys (`KeyCodec::EncodeValueAsc/Desc` +
// `pk_bytes` + monotonic `seq_no` tie-breaker) and compact `RowCodec` row
// payloads carrying `PaxSortRowOrigin`, enforces `COLUMNAR_CACHE` memory
// ceilings via `SortedSpillFile`, and streams globally sorted rows into
// `PaxSegmentWriter` via in-memory `std::sort` or K-Way `SpillMergeCursor`.
// =============================================================================

#include "columnar/pax_clustering_sorter.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// Fixed header prepended to every compact sorted row payload:
//   `[commit_ts: u64 LE][src_seg_idx: u32 LE][src_gid: u64 LE][pk_len: u32 LE]`
// followed immediately by `[pk_bytes][RowCodec::EncodeLiveRow(...)]`.
constexpr size_t kPayloadHeaderBytes =
    sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t) + sizeof(uint32_t);

// Cooperative `L2_OLAP` yield check cadence (rows).
constexpr uint64_t kYieldStrideRows = 4096;

// Adapts an already-sorted `std::vector<BufferedRow>` tail into a
// `SpillMergeCursor::MemorySource` for K-Way external merge.
class VectorMemorySource final : public SpillMergeCursor::MemorySource {
 public:
  struct EntryRef {
    std::string_view key;
    std::string_view val;
  };

  explicit VectorMemorySource(std::vector<EntryRef> entries)
      : entries_(std::move(entries)) {}

  [[nodiscard]] bool Valid() const noexcept override {
    return pos_ < entries_.size();
  }

  [[nodiscard]] std::string_view Key() const noexcept override {
    return entries_[pos_].key;
  }

  [[nodiscard]] std::string_view Value() const noexcept override {
    return entries_[pos_].val;
  }

  void Next() override {
    if (pos_ < entries_.size()) {
      ++pos_;
    }
  }

 private:
  std::vector<EntryRef> entries_;
  size_t pos_ = 0;
};

// Appends one cell from a `UnifiedVectorFormat` directly into
// `KeyCodec::KeyBuilder` without boxing scalars into `Value`.
Status AppendVectorCellToKeyBuilder(const Vector& vec,
                                    const UnifiedVectorFormat& uf, size_t row,
                                    const LogicalType& col_type, bool is_desc,
                                    KeyCodec::KeyBuilder* kb) {
  const uint32_t phys = uf.get_index(row);
  if (!uf.IsValid(phys)) {
    kb->AppendNull(is_desc);
    return Status::Ok();
  }

  switch (col_type.id) {
    case TypeId::BOOLEAN:
      kb->AppendBool(uf.GetData<uint8_t>()[phys] != 0, is_desc);
      return Status::Ok();
    case TypeId::INT4:
      kb->AppendInt4(uf.GetData<int32_t>()[phys], is_desc);
      return Status::Ok();
    case TypeId::DATE:
      kb->AppendDate(uf.GetData<int32_t>()[phys], is_desc);
      return Status::Ok();
    case TypeId::INT8:
      kb->AppendInt8(uf.GetData<int64_t>()[phys], is_desc);
      return Status::Ok();
    case TypeId::TIMESTAMP:
      kb->AppendTimestamp(uf.GetData<int64_t>()[phys], is_desc);
      return Status::Ok();
    case TypeId::TIMESTAMPTZ:
      kb->AppendTimestampTz(uf.GetData<int64_t>()[phys], is_desc);
      return Status::Ok();
    case TypeId::FLOAT8:
      kb->AppendFloat8(uf.GetData<double>()[phys], is_desc);
      return Status::Ok();
    case TypeId::NUMERIC:
      kb->AppendNumeric(uf.GetData<Int128>()[phys], is_desc);
      return Status::Ok();
    case TypeId::INTERVAL:
      kb->AppendInterval(uf.GetData<PgInterval>()[phys], is_desc);
      return Status::Ok();
    case TypeId::UUID:
      kb->AppendUuid(uf.GetData<PgUuid>()[phys], is_desc);
      return Status::Ok();
    case TypeId::TEXT:
      kb->AppendText(uf.GetData<std::string_view>()[phys], is_desc);
      return Status::Ok();
    case TypeId::BYTEA:
      kb->AppendBytea(uf.GetData<std::string_view>()[phys], is_desc);
      return Status::Ok();
    default: {
      const Value val = vec.GetValue(row);
      kb->AppendValue(val, is_desc);
      return Status::Ok();
    }
  }
}

// Appends one cell from a `UnifiedVectorFormat` directly into
// `RowCodec::LiveRowBuilder` without boxing scalars into `Value`.
Status AppendVectorCellToRowBuilder(const Vector& vec,
                                    const UnifiedVectorFormat& uf, size_t row,
                                    const LogicalType& col_type,
                                    RowCodec::LiveRowBuilder* rb) {
  const uint32_t phys = uf.get_index(row);
  if (!uf.IsValid(phys)) {
    rb->AppendNull();
    return Status::Ok();
  }

  switch (col_type.id) {
    case TypeId::BOOLEAN:
      rb->AppendBool(uf.GetData<uint8_t>()[phys] != 0);
      return Status::Ok();
    case TypeId::INT4:
      rb->AppendInt4(uf.GetData<int32_t>()[phys]);
      return Status::Ok();
    case TypeId::DATE:
      rb->AppendDate(uf.GetData<int32_t>()[phys]);
      return Status::Ok();
    case TypeId::INT8:
      rb->AppendInt8(uf.GetData<int64_t>()[phys]);
      return Status::Ok();
    case TypeId::TIMESTAMP:
      rb->AppendTimestamp(uf.GetData<int64_t>()[phys]);
      return Status::Ok();
    case TypeId::TIMESTAMPTZ:
      rb->AppendTimestampTz(uf.GetData<int64_t>()[phys]);
      return Status::Ok();
    case TypeId::FLOAT8:
      rb->AppendFloat8(uf.GetData<double>()[phys]);
      return Status::Ok();
    case TypeId::NUMERIC:
      rb->AppendNumeric(uf.GetData<Int128>()[phys]);
      return Status::Ok();
    case TypeId::INTERVAL:
      rb->AppendInterval(uf.GetData<PgInterval>()[phys]);
      return Status::Ok();
    case TypeId::UUID:
      rb->AppendUuid(uf.GetData<PgUuid>()[phys]);
      return Status::Ok();
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
      rb->AppendRawBytes(uf.GetData<std::string_view>()[phys]);
      return Status::Ok();
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      const Value val = vec.GetValue(row);
      rb->AppendCompositeValue(val);
      return Status::Ok();
    }
    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PaxClusteringSorter: unsupported column type in AppendBatch");
  }
}

void AppendPayloadHeader(uint64_t commit_ts, PaxSortRowOrigin origin,
                         std::string_view pk_bytes, std::string* out) {
  binary_codec::AppendU64Le(out, commit_ts);
  binary_codec::AppendU32Le(out, origin.src_seg_idx);
  binary_codec::AppendU64Le(out, origin.src_gid);
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(pk_bytes.size()));
  out->append(pk_bytes.data(), pk_bytes.size());
}

}  // namespace

// =============================================================================
// Lifecycle & Initialization
// =============================================================================

PaxClusteringSorter::PaxClusteringSorter(
    std::shared_ptr<const TableCatalogEntry> table,
    PaxClusteringSortOptions options)
    : table_(std::move(table)), options_(std::move(options)) {
  if (options_.memory_budget_bytes == 0) {
    options_.memory_budget_bytes = 32ULL * 1024ULL * 1024ULL;
  }
}

PaxClusteringSorter::~PaxClusteringSorter() noexcept {
  Reset();
}

Status PaxClusteringSorter::Init() {
  if (table_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxClusteringSorter::Init: null table catalog entry");
  }
  if (options_.order_by_col_ids.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PaxClusteringSorter::Init: order_by_col_ids cannot be empty");
  }
  if (options_.order_by_col_ids.size() != options_.order_by_desc.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxClusteringSorter::Init: order_by_col_ids count {} != order_by_desc "
        "count {}",
        options_.order_by_col_ids.size(), options_.order_by_desc.size());
  }

  Reset();

  const size_t ncols = table_->columns.size();
  col_types_.clear();
  col_types_.reserve(ncols);
  all_col_indices_.clear();
  all_col_indices_.reserve(ncols);
  for (size_t i = 0; i < ncols; ++i) {
    col_types_.push_back(table_->columns[i].type);
    all_col_indices_.push_back(static_cast<uint32_t>(i));
  }

  sort_col_indices_.clear();
  sort_col_indices_.reserve(options_.order_by_col_ids.size());
  for (uint32_t col_id : options_.order_by_col_ids) {
    bool found = false;
    for (size_t i = 0; i < ncols; ++i) {
      if (table_->columns[i].col_id == col_id) {
        if (!IsColumnarOrderByType(table_->columns[i].type)) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "PaxClusteringSorter::Init: column '{}' of type {} cannot be "
              "used in columnar_order_by",
              table_->columns[i].name, table_->columns[i].type.Name());
        }
        sort_col_indices_.push_back(static_cast<uint32_t>(i));
        found = true;
        break;
      }
    }
    if (!found) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "PaxClusteringSorter::Init: sort key col_id {} not found in table "
          "'{}'",
          col_id, table_->table_name);
    }
  }

  if (!options_.spill_dir.empty()) {
    spill_file_.Configure(options_.spill_dir, ".tmp_pax_sort",
                          options_.spill_engine, nullptr);
  }

  initialized_ = true;
  return Status::Ok();
}

void PaxClusteringSorter::Reset() noexcept {
  ReleaseBufferedMemory();
  in_mem_rows_.clear();
  in_mem_rows_.shrink_to_fit();
  buffered_bytes_ = 0;
  spill_file_.Reset();
  next_seq_no_ = 0;
  total_rows_ = 0;
  yield_counter_ = 0;
  did_spill_ = false;
}

void PaxClusteringSorter::ReleaseBufferedMemory() noexcept {
  if (options_.memory_pool != nullptr && tracked_bytes_ > 0) {
    options_.memory_pool->Release(tracked_bytes_,
                                  MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ = 0;
  }
}

Status PaxClusteringSorter::CheckCancelAndYield() {
  if (options_.stop_flag != nullptr &&
      options_.stop_flag->load(std::memory_order_acquire)) {
    return Status::Error(SqlState::QUERY_CANCELED,
                         "PaxClusteringSorter: interrupted by stop signal");
  }

  if (options_.scheduler != nullptr &&
      (++yield_counter_ % kYieldStrideRows) == 0) {
    options_.scheduler->YieldIfHigherPriorityWaiting(
        WorkloadTier::L2_OLAP, nullptr, options_.stop_flag);
    if (options_.stop_flag != nullptr &&
        options_.stop_flag->load(std::memory_order_acquire)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "PaxClusteringSorter: interrupted after yield");
    }
  }

  return Status::Ok();
}

// =============================================================================
// Row Buffering & External Run Spilling
// =============================================================================

Status PaxClusteringSorter::BufferEncodedRow(std::string sort_key,
                                             std::string payload) {
  const uint64_t row_bytes =
      sizeof(BufferedRow) + sort_key.size() + payload.size();

  in_mem_rows_.push_back(BufferedRow{std::move(sort_key), std::move(payload)});
  buffered_bytes_ += row_bytes;
  ++total_rows_;

  if (options_.memory_pool != nullptr) {
    options_.memory_pool->ForceReserve(row_bytes,
                                       MemoryPoolKind::COLUMNAR_CACHE);
    tracked_bytes_ += row_bytes;
  }

  if (!options_.spill_dir.empty()) {
    const bool over_budget = (buffered_bytes_ >= options_.memory_budget_bytes);
    const uint64_t min_run_bytes =
        std::min<uint64_t>(options_.memory_budget_bytes, 64ULL * 1024ULL);
    const bool over_pool =
        (options_.memory_pool != nullptr &&
         options_.memory_pool->MaxQueryMemoryBytes() > 0 &&
         buffered_bytes_ >= min_run_bytes &&
         options_.memory_pool->WouldExceedLimit(0, MemoryClass::STANDARD));
    if (over_budget || over_pool) {
      return FlushRunToSpill();
    }
  }

  return Status::Ok();
}

Status PaxClusteringSorter::FlushRunToSpill() {
  if (in_mem_rows_.empty()) {
    return Status::Ok();
  }

  std::sort(in_mem_rows_.begin(), in_mem_rows_.end(),
            [](const BufferedRow& a, const BufferedRow& b) {
              return a.sort_key < b.sort_key;
            });

  size_t idx = 0;
  Status st = spill_file_.AppendSortedRun(
      [&](std::string_view* key_out, std::string_view* val_out) -> bool {
        if (idx >= in_mem_rows_.size()) {
          return false;
        }
        *key_out = in_mem_rows_[idx].sort_key;
        *val_out = in_mem_rows_[idx].payload;
        ++idx;
        return true;
      });
  if (!st.ok()) {
    return st;
  }

  did_spill_ = true;
  in_mem_rows_.clear();
  buffered_bytes_ = 0;
  ReleaseBufferedMemory();
  return Status::Ok();
}

Status PaxClusteringSorter::AppendRow(std::string_view pk_bytes,
                                      uint64_t commit_ts,
                                      std::span<const Value> values,
                                      PaxSortRowOrigin origin) {
  if (!initialized_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxClusteringSorter::AppendRow: Init() not called");
  }
  if (values.size() != table_->columns.size()) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxClusteringSorter::AppendRow: expected {} columns, got {}",
        table_->columns.size(), values.size());
  }
  if (pk_bytes.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxClusteringSorter::AppendRow: pk_bytes too large");
  }

  if (Status st = CheckCancelAndYield(); !st.ok()) {
    return st;
  }

  // 1. Build composite MemComparable sort key:
  //    `[order_by cols (ASC/DESC)...][pk_bytes][seq_no: u64 BE]`.
  std::string sort_key;
  sort_key.reserve(pk_bytes.size() + sort_col_indices_.size() * 16u + 8u);
  for (size_t k = 0; k < sort_col_indices_.size(); ++k) {
    const Value& v = values[sort_col_indices_[k]];
    if (!options_.order_by_desc[k]) {
      KeyCodec::EncodeValueAsc(v, &sort_key);
    } else {
      KeyCodec::EncodeValueDesc(v, &sort_key);
    }
  }
  sort_key.append(pk_bytes.data(), pk_bytes.size());
  binary_codec::AppendU64Be(&sort_key, next_seq_no_++);

  // 2. Encode compact payload carrying `(commit_ts, origin, pk_bytes, row)`.
  const std::string encoded_row =
      RowCodec::EncodeLiveRow(table_->schema_version, values);
  std::string payload;
  payload.reserve(kPayloadHeaderBytes + pk_bytes.size() + encoded_row.size());
  AppendPayloadHeader(commit_ts, origin, pk_bytes, &payload);
  payload.append(encoded_row.data(), encoded_row.size());

  return BufferEncodedRow(std::move(sort_key), std::move(payload));
}

Status PaxClusteringSorter::AppendBatch(
    const DataChunk& chunk, std::span<const std::string_view> pk_bytes,
    std::span<const uint64_t> commit_ts,
    std::span<const PaxSortRowOrigin> origins) {
  if (!initialized_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxClusteringSorter::AppendBatch: Init() not called");
  }
  const size_t ncols = table_->columns.size();
  if (chunk.column_count() != ncols) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "PaxClusteringSorter::AppendBatch: expected {} columns, got {}", ncols,
        chunk.column_count());
  }
  const size_t n = chunk.size();
  if (pk_bytes.size() != n || commit_ts.size() != n) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PaxClusteringSorter::AppendBatch: pk_bytes/commit_ts size mismatch");
  }
  if (!origins.empty() && origins.size() != n) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxClusteringSorter::AppendBatch: origins size "
                         "mismatch");
  }
  if (n == 0) {
    return Status::Ok();
  }

  std::vector<UnifiedVectorFormat> ufs(ncols);
  for (size_t c = 0; c < ncols; ++c) {
    if (chunk.data(c).type() != table_->columns[c].type) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "PaxClusteringSorter::AppendBatch: column '{}' expects {}, got {}",
          table_->columns[c].name, table_->columns[c].type.Name(),
          chunk.data(c).type().Name());
    }
    chunk.data(c).ToUnifiedFormat(n, &ufs[c]);
  }

  RowCodec::LiveRowBuilder rb;
  std::string row_buf;

  for (size_t r = 0; r < n; ++r) {
    if (Status st = CheckCancelAndYield(); !st.ok()) {
      return st;
    }
    if (pk_bytes[r].size() > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PaxClusteringSorter::AppendBatch: pk_bytes too large");
    }

    // 1. Build composite sort key directly from `UnifiedVectorFormat`.
    std::string sort_key;
    sort_key.reserve(pk_bytes[r].size() + sort_col_indices_.size() * 16u + 8u);
    KeyCodec::KeyBuilder kb(&sort_key);
    for (size_t k = 0; k < sort_col_indices_.size(); ++k) {
      const uint32_t col_idx = sort_col_indices_[k];
      if (Status st = AppendVectorCellToKeyBuilder(
              chunk.data(col_idx), ufs[col_idx], r, col_types_[col_idx],
              options_.order_by_desc[k], &kb);
          !st.ok()) {
        return st;
      }
    }
    sort_key.append(pk_bytes[r].data(), pk_bytes[r].size());
    binary_codec::AppendU64Be(&sort_key, next_seq_no_++);

    // 2. Encode compact live row directly into reusable `row_buf`.
    rb.Begin(table_->schema_version, static_cast<uint16_t>(ncols), &row_buf,
             /*reserve_toast_meta=*/false);
    for (size_t c = 0; c < ncols; ++c) {
      if (Status st = AppendVectorCellToRowBuilder(chunk.data(c), ufs[c], r,
                                                   col_types_[c], &rb);
          !st.ok()) {
        return st;
      }
    }
    rb.Finish();

    const PaxSortRowOrigin origin =
        origins.empty() ? PaxSortRowOrigin{} : origins[r];

    std::string payload;
    payload.reserve(kPayloadHeaderBytes + pk_bytes[r].size() + row_buf.size());
    AppendPayloadHeader(commit_ts[r], origin, pk_bytes[r], &payload);
    payload.append(row_buf.data(), row_buf.size());

    if (Status st = BufferEncodedRow(std::move(sort_key), std::move(payload));
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

// =============================================================================
// Global Merge & Emission to `PaxSegmentWriter`
// =============================================================================

Status PaxClusteringSorter::DrainTo(
    PaxSegmentWriter* writer,
    const std::function<void(PaxSortRowOrigin origin, uint64_t new_gid)>&
        on_row_emitted) {
  if (writer == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxClusteringSorter::DrainTo: null writer");
  }

  uint64_t emitted_gid = 0;
  return DrainToCallback([&](std::string_view pk_view, uint64_t commit_ts,
                             std::span<const Value> values,
                             PaxSortRowOrigin origin) -> Status {
    if (Status st = writer->AppendRow(pk_view, commit_ts, values); !st.ok()) {
      return st;
    }
    if (on_row_emitted) {
      on_row_emitted(origin, emitted_gid);
    }
    ++emitted_gid;
    return Status::Ok();
  });
}

Status PaxClusteringSorter::DrainToCallback(
    const std::function<Status(std::string_view pk_bytes, uint64_t commit_ts,
                               std::span<const Value> values,
                               PaxSortRowOrigin origin)>& on_row) {
  if (!initialized_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxClusteringSorter::DrainTo: Init() not called");
  }
  if (!on_row) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PaxClusteringSorter::DrainToCallback: null callback");
  }

  // Always release transient RAM and unlink temporary spill files before
  // returning while keeping sticky `total_rows_` and `did_spill_` readable.
  struct ScopedDrainCleanup {
    PaxClusteringSorter* self;
    ~ScopedDrainCleanup() noexcept {
      self->ReleaseBufferedMemory();
      self->in_mem_rows_.clear();
      self->in_mem_rows_.shrink_to_fit();
      self->buffered_bytes_ = 0;
      self->spill_file_.Reset();
    }
  } cleanup{this};

  if (total_rows_ == 0) {
    return Status::Ok();
  }

  auto dispatch_payload = [&](std::string_view payload) -> Status {
    if (Status st = CheckCancelAndYield(); !st.ok()) {
      return st;
    }
    if (payload.size() < kPayloadHeaderBytes) {
      return Status::Error(
          SqlState::DATA_CORRUPTED,
          "PaxClusteringSorter::DrainTo: truncated sorted row payload header");
    }

    const uint64_t commit_ts = binary_codec::DecodeU64Le(payload.data());
    PaxSortRowOrigin origin;
    origin.src_seg_idx = binary_codec::DecodeU32Le(payload.data() + 8);
    origin.src_gid = binary_codec::DecodeU64Le(payload.data() + 12);
    const uint32_t pk_len = binary_codec::DecodeU32Le(payload.data() + 20);

    if (payload.size() < kPayloadHeaderBytes + pk_len) {
      return Status::Error(
          SqlState::DATA_CORRUPTED,
          "PaxClusteringSorter::DrainTo: truncated sorted row pk_bytes");
    }

    const std::string_view pk_view =
        payload.substr(kPayloadHeaderBytes, pk_len);
    const std::string_view row_view =
        payload.substr(kPayloadHeaderBytes + pk_len);

    auto row_res = RowCodec::DecodeRow(row_view, col_types_, all_col_indices_);
    if (!row_res.ok()) {
      return row_res.status();
    }

    return on_row(pk_view, commit_ts, row_res.value(), origin);
  };

  if (!in_mem_rows_.empty()) {
    std::sort(in_mem_rows_.begin(), in_mem_rows_.end(),
              [](const BufferedRow& a, const BufferedRow& b) {
                return a.sort_key < b.sort_key;
              });
  }

  // Fast path: all rows fit inside the in-memory budget (zero spill runs).
  if (!spill_file_.HasRuns()) {
    for (const BufferedRow& row : in_mem_rows_) {
      if (Status st = dispatch_payload(row.payload); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  // External K-Way merge path across all immutable spilled runs plus any
  // remaining sorted in-memory tail.
  std::vector<VectorMemorySource::EntryRef> mem_refs;
  mem_refs.reserve(in_mem_rows_.size());
  for (const BufferedRow& row : in_mem_rows_) {
    mem_refs.push_back(VectorMemorySource::EntryRef{row.sort_key, row.payload});
  }
  VectorMemorySource mem_source(std::move(mem_refs));

  SpillMergeCursor cursor(spill_file_, MergeOrder::OLDEST_FIRST,
                          /*start_key=*/{}, /*end_key=*/{},
                          in_mem_rows_.empty() ? nullptr : &mem_source,
                          ScanDirection::FORWARD);

  while (cursor.Valid()) {
    if (Status st = dispatch_payload(cursor.Value()); !st.ok()) {
      return st;
    }
    cursor.Next();
  }

  if (!cursor.status().ok()) {
    return cursor.status();
  }

  return Status::Ok();
}

}  // namespace rocksql
