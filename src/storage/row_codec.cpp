// =============================================================================
// storage/row_codec.cpp — Compact Row, Schema Evolution & Tombstone Value Codec
// =============================================================================

#include "storage/row_codec.hpp"

#include <bit>
#include <cassert>
#include <cstring>
#include <limits>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "common/types/composite_codec.hpp"

namespace rocksql {
namespace {

void AppendUint128Le(UInt128 value, std::string* out) {
  for (unsigned i = 0; i < 16; ++i) {
    out->push_back(static_cast<char>((value >> (i * 8u)) & UInt128{0xFFu}));
  }
}

}  // namespace

std::string RowCodec::EncodeLiveRow(uint16_t schema_version,
                                    std::span<const Value> cols) {
  assert(schema_version <= kMaxSchemaVersion);
  assert(cols.size() <= std::numeric_limits<uint16_t>::max());

  const uint16_t col_count = static_cast<uint16_t>(cols.size());
  const size_t bitmap_bytes = (static_cast<size_t>(col_count) + 7u) / 8u;
  const size_t offsets_pos = kHeaderFixedBytes + bitmap_bytes;
  const size_t header_size = offsets_pos + static_cast<size_t>(col_count) * 4u;

  std::string out(header_size, '\0');
  out.reserve(header_size + static_cast<size_t>(col_count) * 8u);

  binary_codec::EncodeU16Le(schema_version & kSchemaVersionMask, &out[0]);
  binary_codec::EncodeU16Le(col_count, &out[2]);

  for (uint16_t i = 0; i < col_count; ++i) {
    if (cols[i].IsNull()) {
      out[kHeaderFixedBytes + (i / 8u)] |= static_cast<char>(1u << (i % 8u));
    } else {
      AppendCellPayload(cols[i], &out);
    }

    const size_t payload_end = out.size() - header_size;
    assert(payload_end <= std::numeric_limits<uint32_t>::max());

    // Index `out[...]` after payload append so string growth never invalidates
    // a cached pointer into the offset directory.
    binary_codec::EncodeU32Le(static_cast<uint32_t>(payload_end),
                              &out[offsets_pos + static_cast<size_t>(i) * 4u]);
  }

  return out;
}

void RowCodec::LiveRowBuilder::Begin(uint16_t schema_version,
                                     uint16_t col_count, std::string* out,
                                     bool reserve_toast_meta) {
  assert(out != nullptr);
  assert(schema_version <= kMaxSchemaVersion);
  out_ = out;
  col_count_ = col_count;
  cur_col_ = 0;
  reserve_toast_meta_ = reserve_toast_meta;
  any_toasted_ = false;

  bitmap_bytes_ = (static_cast<size_t>(col_count) + 7u) / 8u;
  toast_bitmap_pos_ = kHeaderFixedBytes + bitmap_bytes_;
  offsets_pos_ = kHeaderFixedBytes +
                 (reserve_toast_meta ? 2u * bitmap_bytes_ : bitmap_bytes_);
  header_size_ = offsets_pos_ + static_cast<size_t>(col_count) * 4u;

  out_->clear();
  if (out_->capacity() < header_size_ + static_cast<size_t>(col_count) * 8u) {
    out_->reserve(header_size_ + static_cast<size_t>(col_count) * 8u);
  }
  out_->assign(header_size_, '\0');

  const uint16_t header_word =
      (schema_version & kSchemaVersionMask) |
      (reserve_toast_meta ? kRowFlagHasToastMeta : uint16_t{0});
  binary_codec::EncodeU16Le(header_word, &(*out_)[0]);
  binary_codec::EncodeU16Le(col_count, &(*out_)[2]);
}

void RowCodec::LiveRowBuilder::RecordColumnEndOffset() noexcept {
  assert(out_ != nullptr && cur_col_ < col_count_);
  const size_t payload_end = out_->size() - header_size_;
  assert(payload_end <= std::numeric_limits<uint32_t>::max());

  // Re-index `(*out_)[...]` after payload append so buffer growth never
  // invalidates a pointer into the offset directory.
  binary_codec::EncodeU32Le(
      static_cast<uint32_t>(payload_end),
      &(*out_)[offsets_pos_ + static_cast<size_t>(cur_col_) * 4u]);
  ++cur_col_;
}

void RowCodec::LiveRowBuilder::AppendNull() {
  assert(out_ != nullptr && cur_col_ < col_count_);
  (*out_)[kHeaderFixedBytes + (cur_col_ / 8u)] |=
      static_cast<char>(1u << (cur_col_ % 8u));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendBool(bool v) {
  out_->push_back(v ? '\x01' : '\x00');
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendInt4(int32_t v) {
  binary_codec::AppendU32Le(out_, static_cast<uint32_t>(v));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendInt8(int64_t v) {
  binary_codec::AppendU64Le(out_, static_cast<uint64_t>(v));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendFloat8(double v) {
  binary_codec::AppendU64Le(out_, std::bit_cast<uint64_t>(v));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendNumeric(Int128 v) {
  AppendUint128Le(static_cast<UInt128>(v), out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendDate(int32_t v) {
  binary_codec::AppendU32Le(out_, static_cast<uint32_t>(v));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendTimestamp(int64_t v) {
  binary_codec::AppendU64Le(out_, static_cast<uint64_t>(v));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendTimestampTz(int64_t v) {
  binary_codec::AppendU64Le(out_, static_cast<uint64_t>(v));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendInterval(const PgInterval& iv) {
  binary_codec::AppendU32Le(out_, static_cast<uint32_t>(iv.months));
  binary_codec::AppendU32Le(out_, static_cast<uint32_t>(iv.days));
  binary_codec::AppendU64Le(out_, static_cast<uint64_t>(iv.usecs));
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendUuid(const PgUuid& uuid) {
  out_->append(reinterpret_cast<const char*>(uuid.bytes.data()), 16);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendRawBytes(std::string_view bytes) {
  out_->append(bytes);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendToastedCell(std::string_view toast_bytes) {
  assert(out_ != nullptr && cur_col_ < col_count_);
  assert(reserve_toast_meta_ &&
         "LiveRowBuilder::AppendToastedCell requires reserve_toast_meta=true");
  (*out_)[toast_bitmap_pos_ + (cur_col_ / 8u)] |=
      static_cast<char>(1u << (cur_col_ % 8u));
  any_toasted_ = true;
  out_->append(toast_bytes);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendValue(const Value& val) {
  if (val.IsNull()) {
    AppendNull();
    return;
  }
  AppendCellPayload(val, out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::AppendCompositeValue(const Value& val) {
  EncodeCompositeCell(val, out_);
  RecordColumnEndOffset();
}

void RowCodec::LiveRowBuilder::Finish() noexcept {
  assert(out_ != nullptr && cur_col_ == col_count_);

  // Compact away the pre-reserved `toast_bitmap` when zero cells ended up
  // TOAST-encoded so small rows always persist in zero-overhead v2 layout.
  if (reserve_toast_meta_ && !any_toasted_) {
    const uint16_t raw_header = binary_codec::DecodeU16Le(out_->data());
    binary_codec::EncodeU16Le(raw_header & kSchemaVersionMask, &(*out_)[0]);
    if (bitmap_bytes_ > 0) {
      const size_t tail_len = out_->size() - offsets_pos_;
      if (tail_len > 0) {
        std::memmove(out_->data() + toast_bitmap_pos_,
                     out_->data() + offsets_pos_, tail_len);
      }
      out_->resize(out_->size() - bitmap_bytes_);
    }
  }
}

Result<uint16_t> RowCodec::ReadSchemaVersion(std::string_view raw_val) {
  if (raw_val.size() < kHeaderFixedBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "RowCodec::ReadSchemaVersion: truncated row header");
  }

  return static_cast<uint16_t>(binary_codec::DecodeU16Le(raw_val.data()) &
                               kSchemaVersionMask);
}

Result<Value> RowCodec::DecodeCellValue(const LogicalType& type,
                                        std::string_view cell) {
  return DecodeCellPayload(type, cell);
}

Result<std::vector<Value>> RowCodec::DecodeRow(
    std::string_view raw_val, std::span<const LogicalType> schema,
    std::span<const uint32_t> projected_col_indices) {
  std::vector<Value> result;
  result.reserve(projected_col_indices.size());

  const Status st = ForEachProjectedCellEx(
      raw_val, schema, projected_col_indices,
      [&result](size_t /*out_c*/, const LogicalType& col_type, bool is_null,
                std::string_view cell, bool is_toasted) -> Status {
        if (is_toasted) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "RowCodec::DecodeRow: encountered TOAST-encoded cell without "
              "TOAST resolver");
        }
        if (is_null) {
          result.push_back(Value::Null(col_type));
          return Status::Ok();
        }

        auto decoded = DecodeCellPayload(col_type, cell);
        if (!decoded.ok()) {
          return decoded.status();
        }
        result.push_back(std::move(decoded).value());
        return Status::Ok();
      });

  if (!st.ok()) {
    return st;
  }

  return result;
}

}  // namespace rocksql
