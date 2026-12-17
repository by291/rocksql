// =============================================================================
// server/copy/copy_jsonl.cpp — Streaming JSONL / NDJSON COPY Codec
// =============================================================================

#include "server/copy/copy_jsonl.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/vector_codec.hpp"

namespace rocksql::copy {
namespace {

const jsonb::JsonbNode* FindObjectMember(const jsonb::JsonbNode& obj,
                                         std::string_view key) noexcept {
  const auto& entries = obj.object_entries;
  auto it = std::lower_bound(
      entries.begin(), entries.end(), key,
      [](const jsonb::JsonbNode::ObjectEntry& entry, std::string_view k) {
        return jsonb::PgJsonbKeyLess(entry.first, k);
      });
  if (it != entries.end() && it->first == key) {
    return &it->second;
  }
  return nullptr;
}

// Recursively converts a parsed `JsonbNode` into a strongly typed RockSQL
// `Value` matching `target_type`.
Result<Value> ConvertJsonbNodeToValue(const jsonb::JsonbNode& node,
                                      const LogicalType& target_type,
                                      const TimeZoneSpec* tz) {
  if (node.kind == jsonb::JsonbKind::NULL_VAL) {
    return Value::Null(target_type);
  }

  switch (target_type.id) {
    case TypeId::JSONB:
      return Value::MakeJsonb(jsonb::EncodeNodeToBinary(node));

    case TypeId::TEXT: {
      switch (node.kind) {
        case jsonb::JsonbKind::STRING:
          return Value::MakeText(node.str_val);
        case jsonb::JsonbKind::BOOL:
          return Value::MakeText(node.bool_val ? "true" : "false");
        case jsonb::JsonbKind::NUMBER:
          return Value::MakeText(node.num_val.raw);
        case jsonb::JsonbKind::ARRAY:
        case jsonb::JsonbKind::OBJECT:
          return Value::MakeText(
              jsonb::FormatBinaryToText(jsonb::EncodeNodeToBinary(node)));
        case jsonb::JsonbKind::NULL_VAL:
          return Value::Null(target_type);
      }
      break;
    }

    case TypeId::BOOLEAN: {
      if (node.kind == jsonb::JsonbKind::BOOL) {
        return Value::MakeBool(node.bool_val);
      }
      if (node.kind == jsonb::JsonbKind::STRING) {
        return Value::ParseFromText(target_type, node.str_val, tz);
      }
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "expected JSON boolean or string for BOOLEAN");
    }

    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC: {
      if (node.kind == jsonb::JsonbKind::NUMBER) {
        // Use exact decimal raw text from `JsonbNumber::raw` so `NUMERIC` and
        // `INT8` never lose precision through IEEE-754 double round-trips.
        return Value::ParseFromText(target_type, node.num_val.raw, tz);
      }
      if (node.kind == jsonb::JsonbKind::STRING) {
        return Value::ParseFromText(target_type, node.str_val, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "expected JSON number or string for {}",
                            target_type.Name());
    }

    case TypeId::VECTOR: {
      if (node.kind == jsonb::JsonbKind::STRING) {
        return Value::ParseFromText(target_type, node.str_val, tz);
      }
      if (node.kind == jsonb::JsonbKind::ARRAY) {
        if (target_type.vector_dim > 0 &&
            node.array_elems.size() !=
                static_cast<size_t>(target_type.vector_dim)) {
          return Status::Errorf(
              SqlState::DATA_EXCEPTION, "expected {} vector dimensions, got {}",
              target_type.vector_dim, node.array_elems.size());
        }
        std::vector<float> coords;
        coords.reserve(node.array_elems.size());
        for (const jsonb::JsonbNode& elem : node.array_elems) {
          if (elem.kind != jsonb::JsonbKind::NUMBER) {
            return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                                 "VECTOR JSON array elements must be numbers");
          }
          auto f_res = Value::ParseFromText(LogicalType{TypeId::FLOAT8},
                                            elem.num_val.raw, tz);
          if (!f_res.ok()) {
            return f_res.status();
          }
          const float f = static_cast<float>(f_res.value().GetFloat8());
          if (!std::isfinite(f)) {
            return Status::Error(SqlState::DATA_EXCEPTION,
                                 "VECTOR cannot contain NaN or Infinity");
          }
          coords.push_back(f);
        }
        if (coords.size() > std::numeric_limits<uint16_t>::max()) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "VECTOR dimension exceeds maximum supported size");
        }
        const uint16_t dim = static_cast<uint16_t>(coords.size());
        auto enc = vector_codec::EncodeFloats(coords);
        if (!enc.ok()) {
          return enc.status();
        }
        return Value::MakeVector(std::move(enc).value(), dim);
      }
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "expected JSON array or string for VECTOR");
    }

    case TypeId::GEOMETRY: {
      if (node.kind == jsonb::JsonbKind::STRING) {
        return Value::ParseFromText(target_type, node.str_val, tz);
      }
      if (node.kind == jsonb::JsonbKind::OBJECT) {
        const std::string jsonb_bin = jsonb::EncodeNodeToBinary(node);
        auto rsg1 = geometry_codec::ParseGeoJsonBinary(jsonb_bin);
        if (!rsg1.ok()) {
          return rsg1.status();
        }
        if (Status st = geometry_codec::ValidateTypmod(
                rsg1.value(), target_type.GeomSubtype(),
                target_type.GeomSrid());
            !st.ok()) {
          return st;
        }
        return Value::MakeGeometry(std::move(rsg1).value(),
                                   target_type.GeomSubtype(),
                                   target_type.GeomSrid());
      }
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "expected GeoJSON object or geometry string for GEOMETRY");
    }

    case TypeId::ARRAY: {
      if (node.kind == jsonb::JsonbKind::STRING) {
        return Value::ParseFromText(target_type, node.str_val, tz);
      }
      if (node.kind == jsonb::JsonbKind::ARRAY) {
        const LogicalType& elem_type = target_type.ArrayElemType();
        std::vector<Value> elems;
        elems.reserve(node.array_elems.size());
        for (const jsonb::JsonbNode& elem : node.array_elems) {
          auto v_res = ConvertJsonbNodeToValue(elem, elem_type, tz);
          if (!v_res.ok()) {
            return v_res.status();
          }
          elems.push_back(std::move(v_res).value());
        }
        return Value::MakeArray(target_type, std::move(elems));
      }
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "expected JSON array or string for ARRAY");
    }

    case TypeId::STRUCT: {
      if (node.kind == jsonb::JsonbKind::STRING) {
        return Value::ParseFromText(target_type, node.str_val, tz);
      }
      if (node.kind == jsonb::JsonbKind::OBJECT) {
        const auto& defs = target_type.StructFields();
        std::vector<Value> fields;
        fields.reserve(defs.size());
        for (const StructField& def : defs) {
          const jsonb::JsonbNode* member = FindObjectMember(node, def.name);
          if (member == nullptr) {
            fields.push_back(Value::Null(def.type));
          } else {
            auto v_res = ConvertJsonbNodeToValue(*member, def.type, tz);
            if (!v_res.ok()) {
              return v_res.status();
            }
            fields.push_back(std::move(v_res).value());
          }
        }
        return Value::MakeStruct(target_type, std::move(fields));
      }
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "expected JSON object or string for STRUCT");
    }

    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONPATH: {
      if (node.kind == jsonb::JsonbKind::STRING) {
        return Value::ParseFromText(target_type, node.str_val, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "expected JSON string for {}", target_type.Name());
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Value::Null(target_type);
  }

  return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                        "unsupported JSONL target type {}", target_type.Name());
}

bool IsAllAsciiWhitespace(std::string_view sv) noexcept {
  for (unsigned char ch : sv) {
    if (!std::isspace(ch)) {
      return false;
    }
  }
  return true;
}

class CopyJsonlReader final : public CopyRowReader {
 public:
  CopyJsonlReader(std::vector<CopyColumnSpec> columns, CopyOptions options,
                  const TimeZoneSpec* tz)
      : columns_(std::move(columns)), options_(std::move(options)), tz_(tz) {}

  Status Feed(std::string_view bytes, const CopyRowCallback& on_row) override {
    if (bytes.empty()) {
      return Status::Ok();
    }

    // Strip optional leading 3-byte UTF-8 BOM across arbitrary chunk splits.
    if (!bom_done_) {
      const size_t take = std::min<size_t>(3u - bom_buf_.size(), bytes.size());
      bom_buf_.append(bytes.data(), take);
      bytes.remove_prefix(take);
      if (bom_buf_.size() < 3u) {
        return Status::Ok();
      }
      bom_done_ = true;
      const bool is_bom = static_cast<unsigned char>(bom_buf_[0]) == 0xEF &&
                          static_cast<unsigned char>(bom_buf_[1]) == 0xBB &&
                          static_cast<unsigned char>(bom_buf_[2]) == 0xBF;
      if (!is_bom) {
        std::string prefix = std::move(bom_buf_);
        bom_buf_.clear();
        if (Status st = FeedChars(prefix, on_row); !st.ok()) {
          return st;
        }
      } else {
        bom_buf_.clear();
      }
    }

    return FeedChars(bytes, on_row);
  }

  Status Finish(const CopyRowCallback& on_row) override {
    if (!bom_done_ && !bom_buf_.empty()) {
      bom_done_ = true;
      std::string prefix = std::move(bom_buf_);
      bom_buf_.clear();
      if (Status st = FeedChars(prefix, on_row); !st.ok()) {
        return st;
      }
    }
    if (!line_buf_.empty()) {
      if (line_buf_.back() == '\r') {
        line_buf_.pop_back();
      }
      std::string line = std::move(line_buf_);
      line_buf_.clear();
      return ProcessLine(line, on_row);
    }
    return Status::Ok();
  }

  uint64_t rows_skipped() const noexcept override { return rows_skipped_; }

 private:
  Status FeedChars(std::string_view bytes, const CopyRowCallback& on_row) {
    for (char ch : bytes) {
      if (ch == '\n') {
        if (!line_buf_.empty() && line_buf_.back() == '\r') {
          line_buf_.pop_back();
        }
        std::string line = std::move(line_buf_);
        line_buf_.clear();
        if (Status st = ProcessLine(line, on_row); !st.ok()) {
          return st;
        }
      } else {
        line_buf_.push_back(ch);
      }
    }
    return Status::Ok();
  }

  Status ProcessLine(std::string_view line, const CopyRowCallback& on_row) {
    ++line_no_;
    if (IsAllAsciiWhitespace(line)) {
      return Status::Ok();
    }

    auto bin_res = jsonb::ParseTextToBinary(line);
    if (!bin_res.ok()) {
      if (options_.on_error == CopyOnError::IGNORE) {
        ++rows_skipped_;
        return Status::Ok();
      }
      return Status::Errorf(bin_res.status().sql_state(),
                            "COPY JSONL line {}: {}", line_no_,
                            bin_res.status().message());
    }

    auto node_res = jsonb::DecodeBinaryToNode(bin_res.value());
    if (!node_res.ok()) {
      if (options_.on_error == CopyOnError::IGNORE) {
        ++rows_skipped_;
        return Status::Ok();
      }
      return Status::Errorf(node_res.status().sql_state(),
                            "COPY JSONL line {}: {}", line_no_,
                            node_res.status().message());
    }

    const jsonb::JsonbNode& root = node_res.value();
    if (root.kind != jsonb::JsonbKind::OBJECT) {
      if (options_.on_error == CopyOnError::IGNORE) {
        ++rows_skipped_;
        return Status::Ok();
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "COPY JSONL line {}: top-level value must be a "
                            "JSON object",
                            line_no_);
    }

    ParsedCopyRow row;
    row.values.reserve(columns_.size());
    row.use_default.assign(columns_.size(), false);

    for (size_t c = 0; c < columns_.size(); ++c) {
      const jsonb::JsonbNode* member = FindObjectMember(root, columns_[c].name);
      if (member == nullptr) {
        // Missing key: delegate to table column `DEFAULT` / `IDENTITY` (or
        // SQL NULL if no default is defined).
        row.use_default[c] = true;
        row.values.push_back(Value::Null(columns_[c].type));
        continue;
      }

      auto val_res = ConvertJsonbNodeToValue(*member, columns_[c].type, tz_);
      if (!val_res.ok()) {
        if (options_.on_error == CopyOnError::IGNORE) {
          ++rows_skipped_;
          return Status::Ok();
        }
        return Status::Errorf(val_res.status().sql_state(),
                              "COPY JSONL line {}, column '{}': {}", line_no_,
                              columns_[c].name, val_res.status().message());
      }
      row.values.push_back(std::move(val_res).value());
    }

    return on_row(std::move(row));
  }

  std::vector<CopyColumnSpec> columns_;
  CopyOptions options_;
  const TimeZoneSpec* tz_ = nullptr;
  std::string bom_buf_;
  bool bom_done_ = false;
  std::string line_buf_;
  uint64_t line_no_ = 0;
  uint64_t rows_skipped_ = 0;
};

class CopyJsonlWriter final : public CopyRowWriter {
 public:
  CopyJsonlWriter(std::vector<CopyColumnSpec> columns, CopyOptions options,
                  const TimeZoneSpec* tz)
      : columns_(std::move(columns)), options_(std::move(options)), tz_(tz) {}

  Status WriteHeader(std::string* /*out*/) override { return Status::Ok(); }

  Status WriteRow(std::span<const Value> row, std::string* out) override {
    if (row.size() != columns_.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "COPY JSONL writer column count mismatch");
    }

    out->push_back('{');
    for (size_t i = 0; i < row.size(); ++i) {
      if (i > 0) {
        out->push_back(',');
      }
      jsonb::AppendJsonEscapedString(columns_[i].name, out);
      out->push_back(':');
      if (Status st = jsonb::AppendCompactJsonValue(row[i], tz_, out);
          !st.ok()) {
        return st;
      }
    }
    out->append("}\n");
    return Status::Ok();
  }

  Status Finish(std::string* /*out*/) override { return Status::Ok(); }

 private:
  std::vector<CopyColumnSpec> columns_;
  CopyOptions options_;
  const TimeZoneSpec* tz_ = nullptr;
};

}  // namespace

std::unique_ptr<CopyRowReader> CreateJsonlReader(
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz) {
  return std::make_unique<CopyJsonlReader>(std::move(columns),
                                           std::move(options), tz);
}

std::unique_ptr<CopyRowWriter> CreateJsonlWriter(
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz) {
  return std::make_unique<CopyJsonlWriter>(std::move(columns),
                                           std::move(options), tz);
}

}  // namespace rocksql::copy
