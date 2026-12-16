// =============================================================================
// common/types/sql_json_convert.cpp — SQL/JSON Input & Output Conversion Kernel
// =============================================================================
//
// Implements PostgreSQL 17/18-compatible input coercion and output conversion
// for SQL/JSON query functions (`JSON_VALUE`, `JSON_QUERY`), constructors,
// aggregates, and `JSON_TABLE` directly over RockSQL's Binary JSONB slices.
// =============================================================================

#include "common/types/sql_json_convert.hpp"

#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/jsonb_internal.hpp"
#include "common/types/jsonb_utils.hpp"

namespace rocksql::sql_json {
namespace {

// Maps `22P02` (`INVALID_TEXT_REPRESENTATION`) from `ParseTextToBinary` to
// SQL/JSON's `22032` (`INVALID_JSON_TEXT`) while preserving `22030`, `22P05`,
// `22021`, and `54000`.
Status NormalizeJsonParseError(const Status& st) {
  if (st.sql_state() == SqlState::INVALID_TEXT_REPRESENTATION) {
    return Status::Error(SqlState::INVALID_JSON_TEXT, st.message());
  }
  return st;
}

}  // namespace

Result<std::string> CoerceJsonInputToBinary(const Value& val,
                                            JsonFormatKind format,
                                            bool check_unique_keys,
                                            bool is_context_item,
                                            const TimeZoneSpec* tz) {
  if (val.IsNull()) {
    return std::string(1, static_cast<char>(jsonb::BinaryTag::kNull));
  }

  const TypeId tid = val.Type().id;
  if (tid == TypeId::JSONB) {
    // RockSQL Binary JSONB objects are already canonicalized with unique keys.
    return val.GetJsonb();
  }

  // `context_item` (or explicit `FORMAT JSON`) parses `TEXT` / UTF-8 `BYTEA`
  // directly as raw JSON text instead of encoding it as a JSON string.
  if (is_context_item || format == JsonFormatKind::JSON) {
    if (tid == TypeId::TEXT) {
      auto parsed = jsonb::ParseTextToBinary(val.GetText(), check_unique_keys);
      if (!parsed.ok()) {
        return NormalizeJsonParseError(parsed.status());
      }
      return parsed;
    }
    if (tid == TypeId::BYTEA) {
      const std::string_view bytes = val.GetBytea();
      if (Status utf8_st = jsonb::ValidateUtf8Bytes(bytes); !utf8_st.ok()) {
        return utf8_st;
      }
      auto parsed = jsonb::ParseTextToBinary(bytes, check_unique_keys);
      if (!parsed.ok()) {
        return NormalizeJsonParseError(parsed.status());
      }
      return parsed;
    }
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "cannot use type {} with FORMAT JSON",
                          val.Type().Name());
  }

  if (tid == TypeId::JSONPATH) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot convert type jsonpath to jsonb in SQL/JSON expression");
  }

  return jsonb::ValueToJsonbBinary(val, tz);
}

Result<Value> ConvertBinaryJsonbToReturning(std::string_view bin,
                                            const LogicalType& target) {
  switch (target.id) {
    case TypeId::JSONB:
      return Value::MakeJsonb(std::string(bin));
    case TypeId::TEXT:
      return Value::MakeText(jsonb::FormatBinaryToText(bin));
    case TypeId::BYTEA:
      return Value::MakeBytea(jsonb::FormatBinaryToText(bin));
    default:
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "unsupported SQL/JSON RETURNING type {}",
                            target.Name());
  }
}

SqlJsonEvalStep ConvertJsonValueResult(
    const jsonpath::JsonPathQueryResult& qres, const LogicalType& target_type,
    const TimeZoneSpec* tz) {
  if (qres.outcome == jsonpath::JsonPathOutcome::ERROR) {
    return SqlJsonEvalStep::MakeError(qres.error_status);
  }
  if (qres.outcome == jsonpath::JsonPathOutcome::EMPTY ||
      qres.items_jsonb.empty()) {
    return SqlJsonEvalStep::MakeEmpty();
  }
  if (qres.items_jsonb.size() > 1u) {
    return SqlJsonEvalStep::MakeError(Status::Error(
        SqlState::MORE_THAN_ONE_SQL_JSON_ITEM,
        "JSON path expression in JSON_VALUE should return singleton scalar "
        "item"));
  }

  const std::string_view bin = qres.items_jsonb[0];
  if (bin.empty()) {
    return SqlJsonEvalStep::MakeError(
        Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB item"));
  }

  const auto tag = static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag == jsonb::BinaryTag::kObject || tag == jsonb::BinaryTag::kArray) {
    return SqlJsonEvalStep::MakeError(Status::Error(
        SqlState::SQL_JSON_SCALAR_REQUIRED,
        "JSON path expression in JSON_VALUE should return singleton scalar "
        "item"));
  }

  // Per ISO SQL:2023 & PostgreSQL 17, JSON `null` maps to SQL `NULL` without
  // triggering `ON EMPTY` or `ON ERROR`, even when `RETURNING jsonb`.
  if (tag == jsonb::BinaryTag::kNull) {
    return SqlJsonEvalStep::MakeValue(Value::Null(target_type));
  }

  auto conv = jsonb::ConvertJsonbSliceToValue(bin, target_type, tz);
  if (!conv.ok()) {
    return SqlJsonEvalStep::MakeError(conv.status());
  }
  return SqlJsonEvalStep::MakeValue(std::move(conv).value());
}

SqlJsonEvalStep ConvertJsonQueryResult(
    const jsonpath::JsonPathQueryResult& qres, const LogicalType& target_type,
    JsonWrapperKind wrapper, JsonQuotesKind quotes, const TimeZoneSpec* tz) {
  if (qres.outcome == jsonpath::JsonPathOutcome::ERROR) {
    return SqlJsonEvalStep::MakeError(qres.error_status);
  }

  std::string wrapped_storage;
  std::string_view selected_bin;

  // Apply `WRAPPER` before multiplicity / emptiness checks per SQL:2023.
  if (wrapper == JsonWrapperKind::UNCONDITIONAL) {
    std::vector<std::string_view> elems;
    elems.reserve(qres.items_jsonb.size());
    for (const std::string& item : qres.items_jsonb) {
      elems.emplace_back(item);
    }
    auto packed = jsonb::BuildBinaryJsonbArray(elems);
    if (!packed.ok()) {
      return SqlJsonEvalStep::MakeError(packed.status());
    }
    wrapped_storage = std::move(packed).value();
    selected_bin = wrapped_storage;
  } else if (wrapper == JsonWrapperKind::CONDITIONAL) {
    if (qres.outcome == jsonpath::JsonPathOutcome::EMPTY ||
        qres.items_jsonb.empty()) {
      return SqlJsonEvalStep::MakeEmpty();
    }
    if (qres.items_jsonb.size() == 1u) {
      const std::string_view only = qres.items_jsonb[0];
      const auto tag =
          only.empty()
              ? jsonb::BinaryTag::kNull
              : static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(only[0]));
      if (tag == jsonb::BinaryTag::kArray || tag == jsonb::BinaryTag::kObject) {
        selected_bin = only;
      } else {
        std::string_view single[1] = {only};
        auto packed = jsonb::BuildBinaryJsonbArray(single);
        if (!packed.ok()) {
          return SqlJsonEvalStep::MakeError(packed.status());
        }
        wrapped_storage = std::move(packed).value();
        selected_bin = wrapped_storage;
      }
    } else {
      std::vector<std::string_view> elems;
      elems.reserve(qres.items_jsonb.size());
      for (const std::string& item : qres.items_jsonb) {
        elems.emplace_back(item);
      }
      auto packed = jsonb::BuildBinaryJsonbArray(elems);
      if (!packed.ok()) {
        return SqlJsonEvalStep::MakeError(packed.status());
      }
      wrapped_storage = std::move(packed).value();
      selected_bin = wrapped_storage;
    }
  } else {
    // `WITHOUT ARRAY WRAPPER` (`NONE` / `UNSPEC`).
    if (qres.outcome == jsonpath::JsonPathOutcome::EMPTY ||
        qres.items_jsonb.empty()) {
      return SqlJsonEvalStep::MakeEmpty();
    }
    if (qres.items_jsonb.size() > 1u) {
      return SqlJsonEvalStep::MakeError(Status::Error(
          SqlState::MORE_THAN_ONE_SQL_JSON_ITEM,
          "JSON path expression in JSON_QUERY should return singleton item "
          "without wrapper"));
    }
    selected_bin = qres.items_jsonb[0];
  }

  if (selected_bin.empty()) {
    return SqlJsonEvalStep::MakeError(
        Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB item"));
  }

  // `RETURNING JSONB`: preserve JSON `null` (`0x01`) as `'null'::jsonb`, NOT
  // SQL `NULL`!
  if (target_type.id == TypeId::JSONB) {
    return SqlJsonEvalStep::MakeValue(
        Value::MakeJsonb(std::string(selected_bin)));
  }

  // `RETURNING TEXT` / `BYTEA`: honor `KEEP QUOTES` vs `OMIT QUOTES` on scalar
  // JSON strings.
  if (target_type.id == TypeId::TEXT || target_type.id == TypeId::BYTEA) {
    const auto tag =
        static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(selected_bin[0]));
    std::string formatted;
    if (quotes == JsonQuotesKind::OMIT && tag == jsonb::BinaryTag::kString) {
      std::string_view sv;
      if (!jsonb::detail::ReadBinaryStringView(selected_bin, &sv)) {
        return SqlJsonEvalStep::MakeError(Status::Error(
            SqlState::INTERNAL_ERROR, "corrupt binary JSONB string"));
      }
      formatted.assign(sv.data(), sv.size());
    } else {
      formatted = jsonb::FormatBinaryToText(selected_bin);
    }
    return SqlJsonEvalStep::MakeValue(
        (target_type.id == TypeId::TEXT)
            ? Value::MakeText(std::move(formatted))
            : Value::MakeBytea(std::move(formatted)));
  }

  // Other SQL target types (`ARRAY`, `STRUCT`, or scalars like `INT4`).
  auto conv = jsonb::ConvertJsonbSliceToValue(selected_bin, target_type, tz);
  if (!conv.ok()) {
    return SqlJsonEvalStep::MakeError(conv.status());
  }
  return SqlJsonEvalStep::MakeValue(std::move(conv).value());
}

std::string FormatDefaultJsonTableColumnPath(std::string_view col_name) {
  static constexpr char kHex[] = "0123456789abcdef";

  std::string out;
  out.reserve(col_name.size() + 10u);
  out.append("lax $.\"");
  for (unsigned char ch : col_name) {
    switch (ch) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (ch < 0x20u) {
          out.append("\\u00");
          out.push_back(kHex[(ch >> 4u) & 0x0Fu]);
          out.push_back(kHex[ch & 0x0Fu]);
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

Result<Value> MakeEmptyContainerValue(JsonBehaviorKind behavior,
                                      const LogicalType& target_type,
                                      const TimeZoneSpec* tz) {
  const bool is_array = (behavior == JsonBehaviorKind::EMPTY_ARRAY);
  if (!is_array && behavior != JsonBehaviorKind::EMPTY_OBJECT) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "MakeEmptyContainerValue expects EMPTY_ARRAY or EMPTY_OBJECT");
  }

  auto bin_res = is_array ? jsonb::BuildBinaryJsonbArray({})
                          : jsonb::BuildBinaryJsonbObject({}, false);
  if (!bin_res.ok()) {
    return bin_res.status();
  }

  jsonpath::JsonPathQueryResult synth;
  synth.outcome = jsonpath::JsonPathOutcome::FOUND;
  synth.items_jsonb.push_back(std::move(bin_res).value());

  const auto step = ConvertJsonQueryResult(
      synth, target_type, JsonWrapperKind::NONE, JsonQuotesKind::KEEP, tz);
  if (step.outcome == SqlJsonStepOutcome::ERROR) {
    return step.error;
  }
  return step.value;
}

}  // namespace rocksql::sql_json
