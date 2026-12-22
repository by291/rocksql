// =============================================================================
// server/wire/wire_codec.cpp — Low-Level PostgreSQL Wire Framing & Socket I/O
// =============================================================================
//
// Implements exact blocking socket I/O, `PacketBuffer`, and `PayloadReader`
// declared in `server/wire/wire_codec.hpp`.
// =============================================================================

#include "server/wire/wire_codec.hpp"

#include <arpa/inet.h>

#include <cstring>
#include <string>
#include <string_view>
#include <system_error>

#include "common/base/binary_codec.hpp"
#include "common/types/value.hpp"

namespace rocksql::wire_detail {
namespace {

bool SupportsBinaryParamType(TypeId id) noexcept {
  return id == TypeId::BYTEA || id == TypeId::UUID || id == TypeId::JSONB ||
         id == TypeId::TIMESTAMPTZ || id == TypeId::INTERVAL;
}

uint32_t ReadBeU32(const char* p) noexcept {
  return binary_codec::DecodeU32Be(p);
}

uint64_t ReadBeU64(const char* p) noexcept {
  return binary_codec::DecodeU64Be(p);
}

Status ValidateWireFormatCodes(const std::vector<int16_t>& formats,
                               size_t expected_count,
                               std::string_view kind_name,
                               std::span<const LogicalType> param_types = {}) {
  // PG v3 format code rules:
  //   - 0 entries: default text (0) for all items
  //   - 1 entry:   broadcast format code to all items
  //   - N entries: 1:1 per item
  if (formats.size() > 1 && formats.size() != expected_count) {
    return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                          "bind message has {} {} format codes but expected {}",
                          formats.size(), kind_name, expected_count);
  }

  for (size_t i = 0; i < formats.size(); ++i) {
    const int16_t fmt = formats[i];
    if (fmt == 1) {
      // Allow PostgreSQL binary wire parameter format (`1`) for `BYTEA`,
      // `UUID`, `JSONB`, `TIMESTAMPTZ`, and `INTERVAL` parameters (sent by
      // default by drivers such as `psycopg`). Reject binary format for all
      // other types and for result columns.
      bool allowed_binary = false;
      if (!param_types.empty() && expected_count > 0) {
        if (formats.size() == 1) {
          allowed_binary = true;
          for (const LogicalType& pt : param_types) {
            if (!SupportsBinaryParamType(pt.id)) {
              allowed_binary = false;
              break;
            }
          }
        } else {
          allowed_binary = SupportsBinaryParamType(param_types[i].id);
        }
      }
      if (!allowed_binary) {
        return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                              "binary {} format is not supported", kind_name);
      }
      continue;
    }

    if (fmt != 0) {
      return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                            "unsupported {} format code: {}", kind_name, fmt);
    }
  }

  return Status::Ok();
}

}  // namespace

Status IoError(std::string_view context, int errnum) {
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      std::string(context) + ": " +
          std::error_code(errnum, std::generic_category()).message());
}

// -----------------------------------------------------------------------------
// PacketBuffer Implementation
// -----------------------------------------------------------------------------

void PacketBuffer::AppendUInt16(uint16_t v) {
  const uint16_t be = htons(v);
  const auto* p = reinterpret_cast<const char*>(&be);
  buf_.append(p, sizeof(be));
}

void PacketBuffer::AppendInt16(int16_t v) {
  AppendUInt16(static_cast<uint16_t>(v));
}

void PacketBuffer::AppendUInt32(uint32_t v) {
  const uint32_t be = htonl(v);
  const auto* p = reinterpret_cast<const char*>(&be);
  buf_.append(p, sizeof(be));
}

void PacketBuffer::AppendInt32(int32_t v) {
  AppendUInt32(static_cast<uint32_t>(v));
}

size_t PacketBuffer::BeginFrame(char type) {
  const size_t header_offset = buf_.size();
  AppendByte(type);
  AppendUInt32(0);
  return header_offset;
}

void PacketBuffer::FinishFrame(size_t header_offset) {
  const uint32_t frame_len =
      static_cast<uint32_t>(buf_.size() - header_offset - 1);
  const uint32_t be = htonl(frame_len);
  std::memcpy(buf_.data() + header_offset + 1, &be, sizeof(be));
}

// -----------------------------------------------------------------------------
// PayloadReader Implementation
// -----------------------------------------------------------------------------

Status PayloadReader::ReadByte(char* out) {
  if (Remaining() < 1) {
    return Truncated("byte");
  }
  *out = payload_[pos_++];
  return Status::Ok();
}

Status PayloadReader::ReadInt16(int16_t* out) {
  if (Remaining() < sizeof(uint16_t)) {
    return Truncated("int16");
  }
  uint16_t be = 0;
  std::memcpy(&be, payload_.data() + pos_, sizeof(be));
  pos_ += sizeof(be);
  *out = static_cast<int16_t>(ntohs(be));
  return Status::Ok();
}

Status PayloadReader::ReadUInt32(uint32_t* out) {
  if (Remaining() < sizeof(uint32_t)) {
    return Truncated("uint32");
  }
  uint32_t be = 0;
  std::memcpy(&be, payload_.data() + pos_, sizeof(be));
  pos_ += sizeof(be);
  *out = ntohl(be);
  return Status::Ok();
}

Status PayloadReader::ReadInt32(int32_t* out) {
  uint32_t u = 0;
  if (Status st = ReadUInt32(&u); !st.ok()) {
    return st;
  }
  *out = static_cast<int32_t>(u);
  return Status::Ok();
}

Status PayloadReader::ReadCString(std::string* out) {
  const size_t nul = payload_.find('\0', pos_);
  if (nul == std::string_view::npos) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "malformed PostgreSQL " + std::string(msg_name_) +
                             " message: unterminated string");
  }
  out->assign(payload_.data() + pos_, nul - pos_);
  pos_ = nul + 1;
  return Status::Ok();
}

Status PayloadReader::ReadBytes(size_t len, std::string* out) {
  if (Remaining() < len) {
    return Truncated("payload bytes");
  }
  out->assign(payload_.data() + pos_, len);
  pos_ += len;
  return Status::Ok();
}

Status PayloadReader::EnsureFullyConsumed() const {
  if (pos_ != payload_.size()) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "malformed PostgreSQL " + std::string(msg_name_) +
                             " message: unexpected trailing bytes");
  }
  return Status::Ok();
}

Status PayloadReader::Truncated(std::string_view field) const {
  return Status::Error(SqlState::PROTOCOL_VIOLATION,
                       "truncated PostgreSQL " + std::string(msg_name_) +
                           " message while reading " + std::string(field));
}

// -----------------------------------------------------------------------------
// PgWireBatchSink Implementation
// -----------------------------------------------------------------------------

PgWireBatchSink::PgWireBatchSink(size_t max_rows, size_t target_bytes,
                                 size_t initial_reserve_bytes)
    : max_rows_(max_rows), target_bytes_(target_bytes) {
  if (initial_reserve_bytes > 0) {
    pkt_.Reserve(initial_reserve_bytes);
  }
}

void PgWireBatchSink::ConsumeChunkSlice(const DataChunk& chunk,
                                        size_t start_row, size_t row_count,
                                        const TimeZoneSpec* tz) {
  if (row_count == 0) {
    return;
  }
  AppendDataChunkRows(&pkt_, chunk, start_row, start_row + row_count, tz);
  rows_emitted_ += row_count;
}

void PgWireBatchSink::ConsumeSingleRow(std::span<const Value> row,
                                       const TimeZoneSpec* tz) {
  AppendDataRow(&pkt_, row, tz);
  ++rows_emitted_;
}

bool PgWireBatchSink::ShouldYieldBatch() const noexcept {
  return rows_emitted_ >= max_rows_ || pkt_.size() >= target_bytes_;
}

size_t PgWireBatchSink::MaxRowsRemaining() const noexcept {
  return (rows_emitted_ < max_rows_) ? (max_rows_ - rows_emitted_) : 0;
}

void PgWireBatchSink::OnPortalSuspended() {
  AppendPortalSuspended(&pkt_);
}

void PgWireBatchSink::OnCommandComplete(std::string_view command_tag) {
  AppendCommandComplete(&pkt_, command_tag);
}

void PgWireBatchSink::Reset(size_t max_rows, size_t target_bytes) {
  max_rows_ = max_rows;
  target_bytes_ = target_bytes;
  rows_emitted_ = 0;
  pkt_.ResetAndShrinkIfLarge(kMaxRetainedBufferBytes, /*reserve_bytes=*/4096);
}

void PgWireBatchSink::DrainTo(PacketBuffer* dst) {
  if (dst != nullptr && !pkt_.empty()) {
    if (dst->empty() && pkt_.size() >= kSwapMinBytes &&
        pkt_.size() <= kMaxRetainedBufferBytes) {
      pkt_.Swap(*dst);
    } else {
      dst->AppendBytes(pkt_.view());
    }
  }
  Reset();
}

std::string PgWireBatchSink::TakeWireBytes() noexcept {
  rows_emitted_ = 0;
  return pkt_.TakeData();
}

// -----------------------------------------------------------------------------
// PostgreSQL v3 Bind Parameter & Format-Code Decoder
// -----------------------------------------------------------------------------

Result<std::vector<Value>> DecodeBindParams(
    std::span<const LogicalType> param_types, size_t result_column_count,
    const std::vector<int16_t>& param_formats,
    const std::vector<std::optional<std::string>>& param_values,
    const std::vector<int16_t>& result_formats, const TimeZoneSpec* tz) {
  if (param_values.size() != param_types.size()) {
    return Status::Errorf(
        SqlState::PROTOCOL_VIOLATION,
        "bind message supplies {} parameters, but prepared statement "
        "requires {}",
        param_values.size(), param_types.size());
  }

  if (Status st = ValidateWireFormatCodes(param_formats, param_values.size(),
                                          "parameter", param_types);
      !st.ok()) {
    return st;
  }

  if (Status st = ValidateWireFormatCodes(result_formats, result_column_count,
                                          "result");
      !st.ok()) {
    return st;
  }

  auto param_is_binary = [&](size_t idx) noexcept -> bool {
    if (param_formats.empty()) {
      return false;
    }
    if (param_formats.size() == 1) {
      return param_formats[0] == 1;
    }
    return param_formats[idx] == 1;
  };

  std::vector<Value> bound_params;
  bound_params.reserve(param_values.size());

  for (size_t i = 0; i < param_values.size(); ++i) {
    if (!param_values[i].has_value()) {
      bound_params.push_back(Value::Null(param_types[i]));
      continue;
    }

    if (param_is_binary(i)) {
      const std::string& raw = *param_values[i];
      const TypeId pt_id = param_types[i].id;

      if (pt_id == TypeId::BYTEA) {
        bound_params.push_back(Value::MakeBytea(raw));
        continue;
      }

      if (pt_id == TypeId::UUID) {
        if (raw.size() != 16) {
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "invalid binary uuid parameter length (expected 16 bytes)");
        }
        PgUuid u{};
        std::memcpy(u.bytes.data(), raw.data(), 16);
        bound_params.push_back(Value::MakeUuid(u));
        continue;
      }

      if (pt_id == TypeId::JSONB) {
        if (raw.empty() || static_cast<uint8_t>(raw[0]) != 1u) {
          return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                               "unsupported jsonb binary format version");
        }
        auto parsed_jsonb = Value::ParseFromText(
            param_types[i], std::string_view(raw.data() + 1, raw.size() - 1));
        if (!parsed_jsonb.ok()) {
          return parsed_jsonb.status();
        }
        bound_params.push_back(std::move(parsed_jsonb).value());
        continue;
      }

      if (pt_id == TypeId::TIMESTAMPTZ) {
        if (raw.size() != 8) {
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "invalid binary timestamptz parameter length (expected 8 bytes)");
        }
        const int64_t pg_usecs = static_cast<int64_t>(ReadBeU64(raw.data()));
        // Enforce PostgreSQL's documented timestamp range (`4713 BC` ..
        // `294276 AD`) so timezone offset adjustments never overflow `int64_t`.
        constexpr int64_t kMinPgTimestampUsecs = -210'866'803'200'000'000LL;
        constexpr int64_t kMaxPgTimestampUsecs = 9'223'371'331'200'000'000LL;
        if (pg_usecs < kMinPgTimestampUsecs ||
            pg_usecs > kMaxPgTimestampUsecs) {
          return Status::Error(SqlState::DATETIME_FIELD_OVERFLOW,
                               "timestamp out of range");
        }
        bound_params.push_back(Value::MakeTimestampTz(pg_usecs));
        continue;
      }

      if (pt_id == TypeId::INTERVAL) {
        if (raw.size() != 16) {
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "invalid binary interval parameter length (expected 16 bytes)");
        }
        PgInterval iv;
        iv.usecs = static_cast<int64_t>(ReadBeU64(raw.data()));
        iv.days = static_cast<int32_t>(ReadBeU32(raw.data() + 8));
        iv.months = static_cast<int32_t>(ReadBeU32(raw.data() + 12));
        bound_params.push_back(Value::MakeInterval(iv));
        continue;
      }
    }

    auto parsed_val =
        Value::ParseFromText(param_types[i], *param_values[i], tz);
    if (!parsed_val.ok()) {
      return parsed_val.status();
    }
    bound_params.push_back(std::move(parsed_val).value());
  }

  return bound_params;
}

}  // namespace rocksql::wire_detail
