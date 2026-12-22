// =============================================================================
// common/types/jsonb_codec.cpp — simdjson Ingestion, Binary & Text JSONB Codec
// =============================================================================
//
// Confines `<simdjson.h>` and its `thread_local` parser/padded scratch buffer
// strictly to this translation unit (enforced by `scripts/check_layer_deps.py`
// Rules 2n & 2ab). Implements RFC 8259 ingestion with PG parity, binary
// primitive writers, `JsonbNode` factories, PG text/pretty formatting, and
// `JsonbNode` <-> Binary JSONB encoding/decoding.
// =============================================================================

#include "common/types/jsonb_utils.hpp"

#include <simdjson.h>

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/binary_codec.hpp"
#include "common/types/jsonb_internal.hpp"

namespace rocksql::jsonb {
namespace detail {

std::string FormatDecimalFromNormalized(bool neg, int32_t exp10,
                                        std::string_view sig) {
  if (sig.empty()) {
    return "0";
  }

  std::string out;
  if (neg) {
    out.push_back('-');
  }

  const int64_t len = static_cast<int64_t>(sig.size());
  if (exp10 >= 0 && exp10 <= 20) {
    if (exp10 + 1 >= len) {
      out.append(sig);
      out.append(static_cast<size_t>(exp10 + 1 - len), '0');
    } else {
      const size_t split = static_cast<size_t>(exp10 + 1);
      out.append(sig.substr(0, split));
      out.push_back('.');
      out.append(sig.substr(split));
    }
    return out;
  }

  if (exp10 < 0 && exp10 >= -6) {
    out.append("0.");
    out.append(static_cast<size_t>(-exp10 - 1), '0');
    out.append(sig);
    return out;
  }

  out.push_back(sig[0]);
  if (sig.size() > 1) {
    out.push_back('.');
    out.append(sig.substr(1));
  }
  out.push_back('e');
  out.append(std::to_string(exp10));
  return out;
}

}  // namespace detail

namespace {

// -----------------------------------------------------------------------------
// ASCII Whitespace, JSON String Escaping & Decimal Formatting Helpers
// -----------------------------------------------------------------------------

constexpr bool IsJsonWs(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

std::string_view TrimTrailingJsonWs(std::string_view sv) noexcept {
  while (!sv.empty() && IsJsonWs(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

void AppendEscapedJsonString(std::string_view s, std::string* out) {
  out->push_back('"');

  for (unsigned char ch : s) {
    switch (ch) {
      case '"':
        out->append("\\\"");
        break;
      case '\\':
        out->append("\\\\");
        break;
      case '\b':
        out->append("\\b");
        break;
      case '\f':
        out->append("\\f");
        break;
      case '\n':
        out->append("\\n");
        break;
      case '\r':
        out->append("\\r");
        break;
      case '\t':
        out->append("\\t");
        break;
      default:
        if (ch < 0x20u) {
          static constexpr char kHex[] = "0123456789abcdef";
          out->append("\\u00");
          out->push_back(kHex[(ch >> 4u) & 0x0Fu]);
          out->push_back(kHex[ch & 0x0Fu]);
        } else {
          out->push_back(static_cast<char>(ch));
        }
        break;
    }
  }

  out->push_back('"');
}

// -----------------------------------------------------------------------------
// Binary JSONB Primitive Writers & Zero-Allocation Views
// -----------------------------------------------------------------------------

void AppendBinaryString(std::string_view s, std::string* out) {
  out->push_back(static_cast<char>(BinaryTag::kString));
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(s.size()));
  out->append(s.data(), s.size());
}

void AppendBinaryNumber(const JsonbNumber& num, std::string* out) {
  out->push_back(static_cast<char>(BinaryTag::kNumber));

  const bool raw_matches_sig =
      (!num.neg && !num.sig_digits.empty() && num.raw == num.sig_digits);
  uint8_t flags = 0;
  if (num.neg) {
    flags |= detail::kNumFlagNeg;
  }
  if (raw_matches_sig) {
    flags |= detail::kNumFlagRawMatchesSig;
  }

  out->push_back(static_cast<char>(flags));
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(num.exp10));
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(num.sig_digits.size()));
  out->append(num.sig_digits);

  if (!raw_matches_sig) {
    binary_codec::AppendU32Le(out, static_cast<uint32_t>(num.raw.size()));
    out->append(num.raw);
  }
}

Status AppendBinaryObjectFromEntries(
    std::vector<std::pair<std::string, std::string>>&& entries,
    bool check_unique_keys, std::string* out) {
  // Sort in PG `(len, lex)` order and either reject duplicate keys (`22030`)
  // when `check_unique_keys` is true or deduplicate keeping the LAST occurrence
  // per key so binary search on the flat offset table is exact.
  if (entries.size() > 1) {
    std::vector<size_t> order(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      order[i] = i;
    }

    std::sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
      const std::string& ka = entries[ia].first;
      const std::string& kb = entries[ib].first;
      if (PgJsonbKeyLess(ka, kb)) {
        return true;
      }
      if (PgJsonbKeyLess(kb, ka)) {
        return false;
      }
      // Put later insertion index FIRST so deduplication retains the last value.
      return ia > ib;
    });

    std::vector<std::pair<std::string, std::string>> deduped;
    deduped.reserve(entries.size());
    for (size_t idx : order) {
      if (!deduped.empty() && deduped.back().first == entries[idx].first) {
        if (check_unique_keys) {
          return Status::Errorf(SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE,
                                "duplicate JSON object key value: \"{}\"",
                                entries[idx].first);
        }
        continue;
      }
      deduped.push_back(std::move(entries[idx]));
    }
    entries = std::move(deduped);
  }

  const uint32_t count = static_cast<uint32_t>(entries.size());
  out->push_back(static_cast<char>(BinaryTag::kObject));
  binary_codec::AppendU32Le(out, count);

  const size_t key_offs_pos = out->size();
  out->append(static_cast<size_t>(count) * 4u, '\0');
  const size_t val_offs_pos = out->size();
  out->append(static_cast<size_t>(count) * 4u, '\0');

  const size_t keys_start = out->size();
  for (uint32_t i = 0; i < count; ++i) {
    out->append(entries[i].first);
    const uint32_t key_end = static_cast<uint32_t>(out->size() - keys_start);
    binary_codec::EncodeU32Le(
        key_end, &(*out)[key_offs_pos + static_cast<size_t>(i) * 4u]);
  }

  const size_t vals_start = out->size();
  for (uint32_t i = 0; i < count; ++i) {
    out->append(entries[i].second);
    const uint32_t val_end = static_cast<uint32_t>(out->size() - vals_start);
    binary_codec::EncodeU32Le(
        val_end, &(*out)[val_offs_pos + static_cast<size_t>(i) * 4u]);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// `simdjson` On-Demand Streaming Ingestion -> Binary JSONB
// -----------------------------------------------------------------------------

Status MapSimdjsonError(simdjson::error_code ec) {
  if (ec == simdjson::DEPTH_ERROR) {
    return Status::Error(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "invalid input syntax for type jsonb: maximum nesting depth exceeded");
  }

  return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                        "invalid input syntax for type jsonb: {}",
                        simdjson::error_message(ec));
}

Status EncodeOnDemandValue(simdjson::ondemand::value& val, size_t depth,
                           bool check_unique_keys, std::string* out);

Status EncodeOnDemandArray(simdjson::ondemand::array& arr, size_t depth,
                           bool check_unique_keys, std::string* out) {
  if (depth >= kMaxNestingDepth) {
    return Status::Error(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "invalid input syntax for type jsonb: maximum nesting depth exceeded");
  }

  std::string elems_buf;
  std::vector<uint32_t> elem_ends;

  for (auto elem_res : arr) {
    simdjson::ondemand::value elem;
    if (const auto ec = elem_res.get(elem); ec != simdjson::SUCCESS) {
      return MapSimdjsonError(ec);
    }

    if (Status st =
            EncodeOnDemandValue(elem, depth + 1, check_unique_keys, &elems_buf);
        !st.ok()) {
      return st;
    }

    elem_ends.push_back(static_cast<uint32_t>(elems_buf.size()));
  }

  const uint32_t count = static_cast<uint32_t>(elem_ends.size());
  out->push_back(static_cast<char>(BinaryTag::kArray));
  binary_codec::AppendU32Le(out, count);
  for (uint32_t end_off : elem_ends) {
    binary_codec::AppendU32Le(out, end_off);
  }
  out->append(elems_buf);
  return Status::Ok();
}

Status EncodeOnDemandObject(simdjson::ondemand::object& obj, size_t depth,
                            bool check_unique_keys, std::string* out) {
  if (depth >= kMaxNestingDepth) {
    return Status::Error(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "invalid input syntax for type jsonb: maximum nesting depth exceeded");
  }

  std::vector<std::pair<std::string, std::string>> entries;

  for (auto field_res : obj) {
    simdjson::ondemand::field field;
    if (const auto ec = std::move(field_res).get(field);
        ec != simdjson::SUCCESS) {
      return MapSimdjsonError(ec);
    }

    std::string_view key_sv;
    if (const auto ec = field.unescaped_key().get(key_sv);
        ec != simdjson::SUCCESS) {
      return MapSimdjsonError(ec);
    }

    if (key_sv.find('\0') != std::string_view::npos) {
      return Status::Error(
          SqlState::UNTRANSLATABLE_CHARACTER,
          "unsupported Unicode escape sequence: \\u0000 cannot be converted "
          "to text");
    }

    // Copy the key before descending into `field.value()` because nested
    // string unescaping advances `simdjson`'s internal string buffer.
    std::string key(key_sv);

    simdjson::ondemand::value val = field.value();

    std::string val_bin;
    if (Status st =
            EncodeOnDemandValue(val, depth + 1, check_unique_keys, &val_bin);
        !st.ok()) {
      return st;
    }

    entries.emplace_back(std::move(key), std::move(val_bin));
  }

  return AppendBinaryObjectFromEntries(std::move(entries), check_unique_keys,
                                       out);
}

Status EncodeOnDemandValue(simdjson::ondemand::value& val, size_t depth,
                           bool check_unique_keys, std::string* out) {
  simdjson::ondemand::json_type jtype;
  if (const auto ec = val.type().get(jtype); ec != simdjson::SUCCESS) {
    return MapSimdjsonError(ec);
  }

  switch (jtype) {
    case simdjson::ondemand::json_type::null: {
      bool is_null = false;
      if (const auto ec = val.is_null().get(is_null);
          ec != simdjson::SUCCESS || !is_null) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: expected null");
      }
      out->push_back(static_cast<char>(BinaryTag::kNull));
      return Status::Ok();
    }

    case simdjson::ondemand::json_type::boolean: {
      bool b = false;
      if (const auto ec = val.get_bool().get(b); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      out->push_back(
          static_cast<char>(b ? BinaryTag::kBoolTrue : BinaryTag::kBoolFalse));
      return Status::Ok();
    }

    case simdjson::ondemand::json_type::string: {
      std::string_view sv;
      if (const auto ec = val.get_string().get(sv); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      if (sv.find('\0') != std::string_view::npos) {
        return Status::Error(
            SqlState::UNTRANSLATABLE_CHARACTER,
            "unsupported Unicode escape sequence: \\u0000 cannot be converted "
            "to text");
      }
      AppendBinaryString(sv, out);
      return Status::Ok();
    }

    case simdjson::ondemand::json_type::number: {
      // Use `raw_json_token()` rather than `get_double()` / `get_int64()` so
      // arbitrary-precision PostgreSQL decimals (e.g. `1e500`, `1.00`, `-0.0`)
      // never lose precision or overflow IEEE-754 double.
      const std::string_view tok = TrimTrailingJsonWs(val.raw_json_token());
      auto num_res = ParseJsonbNumber(tok);
      if (!num_res.ok()) {
        return num_res.status();
      }
      AppendBinaryNumber(num_res.value(), out);
      return Status::Ok();
    }

    case simdjson::ondemand::json_type::array: {
      simdjson::ondemand::array arr;
      if (const auto ec = val.get_array().get(arr); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      return EncodeOnDemandArray(arr, depth, check_unique_keys, out);
    }

    case simdjson::ondemand::json_type::object: {
      simdjson::ondemand::object obj;
      if (const auto ec = val.get_object().get(obj); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      return EncodeOnDemandObject(obj, depth, check_unique_keys, out);
    }

    default:
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: unexpected token");
  }
}

// -----------------------------------------------------------------------------
// Direct Binary JSONB -> PG Text / Pretty / Node / KeyCodec Helpers
// -----------------------------------------------------------------------------

void FormatBinaryToTextRec(std::string_view bin, std::string* out) {
  if (bin.empty()) {
    out->append("null");
    return;
  }

  switch (static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]))) {
    case BinaryTag::kNull:
      out->append("null");
      return;

    case BinaryTag::kBoolFalse:
      out->append("false");
      return;

    case BinaryTag::kBoolTrue:
      out->append("true");
      return;

    case BinaryTag::kString: {
      std::string_view s;
      if (detail::ReadBinaryStringView(bin, &s)) {
        AppendEscapedJsonString(s, out);
      }
      return;
    }

    case BinaryTag::kNumber: {
      detail::BinaryNumberView nv;
      if (detail::ReadBinaryNumberView(bin, &nv)) {
        out->append(nv.raw);
      }
      return;
    }

    case BinaryTag::kArray: {
      detail::BinaryArrayView av;
      if (!detail::ReadBinaryArrayView(bin, &av)) {
        out->append("[]");
        return;
      }
      out->push_back('[');
      for (uint32_t i = 0; i < av.count; ++i) {
        if (i > 0) {
          out->append(", ");
        }
        std::string_view elem;
        if (av.TryElem(i, &elem)) {
          FormatBinaryToTextRec(elem, out);
        } else {
          out->append("null");
        }
      }
      out->push_back(']');
      return;
    }

    case BinaryTag::kObject: {
      detail::BinaryObjectView ov;
      if (!detail::ReadBinaryObjectView(bin, &ov)) {
        out->append("{}");
        return;
      }
      out->push_back('{');
      for (uint32_t i = 0; i < ov.count; ++i) {
        if (i > 0) {
          out->append(", ");
        }
        std::string_view k;
        std::string_view v;
        if (!ov.TryKey(i, &k) || !ov.TryVal(i, &v)) {
          break;
        }
        AppendEscapedJsonString(k, out);
        out->append(": ");
        FormatBinaryToTextRec(v, out);
      }
      out->push_back('}');
      return;
    }
  }
}

void FormatBinaryPrettyRec(std::string_view bin, int indent, std::string* out) {
  if (bin.empty()) {
    out->append("null");
    return;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag != BinaryTag::kArray && tag != BinaryTag::kObject) {
    FormatBinaryToTextRec(bin, out);
    return;
  }

  if (tag == BinaryTag::kArray) {
    detail::BinaryArrayView av;
    if (!detail::ReadBinaryArrayView(bin, &av) || av.count == 0) {
      out->append("[]");
      return;
    }

    out->append("[\n");
    for (uint32_t i = 0; i < av.count; ++i) {
      out->append(static_cast<size_t>(indent + 4), ' ');
      std::string_view elem;
      if (av.TryElem(i, &elem)) {
        FormatBinaryPrettyRec(elem, indent + 4, out);
      } else {
        out->append("null");
      }
      if (i + 1 < av.count) {
        out->push_back(',');
      }
      out->push_back('\n');
    }
    out->append(static_cast<size_t>(indent), ' ');
    out->push_back(']');
    return;
  }

  detail::BinaryObjectView ov;
  if (!detail::ReadBinaryObjectView(bin, &ov) || ov.count == 0) {
    out->append("{}");
    return;
  }

  out->append("{\n");
  for (uint32_t i = 0; i < ov.count; ++i) {
    std::string_view k;
    std::string_view v;
    if (!ov.TryKey(i, &k) || !ov.TryVal(i, &v)) {
      break;
    }
    out->append(static_cast<size_t>(indent + 4), ' ');
    AppendEscapedJsonString(k, out);
    out->append(": ");
    FormatBinaryPrettyRec(v, indent + 4, out);
    if (i + 1 < ov.count) {
      out->push_back(',');
    }
    out->push_back('\n');
  }
  out->append(static_cast<size_t>(indent), ' ');
  out->push_back('}');
}

void EncodeNodeToBinaryRec(const JsonbNode& node, std::string* out) {
  switch (node.kind) {
    case JsonbKind::NULL_VAL:
      out->push_back(static_cast<char>(BinaryTag::kNull));
      return;

    case JsonbKind::BOOL:
      out->push_back(static_cast<char>(node.bool_val ? BinaryTag::kBoolTrue
                                                     : BinaryTag::kBoolFalse));
      return;

    case JsonbKind::STRING:
      AppendBinaryString(node.str_val, out);
      return;

    case JsonbKind::NUMBER:
      AppendBinaryNumber(node.num_val, out);
      return;

    case JsonbKind::ARRAY: {
      std::string elems_buf;
      std::vector<uint32_t> elem_ends;
      elem_ends.reserve(node.array_elems.size());

      for (const JsonbNode& elem : node.array_elems) {
        EncodeNodeToBinaryRec(elem, &elems_buf);
        elem_ends.push_back(static_cast<uint32_t>(elems_buf.size()));
      }

      out->push_back(static_cast<char>(BinaryTag::kArray));
      binary_codec::AppendU32Le(out, static_cast<uint32_t>(elem_ends.size()));
      for (uint32_t end_off : elem_ends) {
        binary_codec::AppendU32Le(out, end_off);
      }
      out->append(elems_buf);
      return;
    }

    case JsonbKind::OBJECT: {
      // `JsonbNode::object_entries` is already deduplicated & PG-sorted.
      const uint32_t count = static_cast<uint32_t>(node.object_entries.size());
      out->push_back(static_cast<char>(BinaryTag::kObject));
      binary_codec::AppendU32Le(out, count);

      const size_t key_offs_pos = out->size();
      out->append(static_cast<size_t>(count) * 4u, '\0');
      const size_t val_offs_pos = out->size();
      out->append(static_cast<size_t>(count) * 4u, '\0');

      const size_t keys_start = out->size();
      for (uint32_t i = 0; i < count; ++i) {
        out->append(node.object_entries[i].first);
        const uint32_t key_end =
            static_cast<uint32_t>(out->size() - keys_start);
        binary_codec::EncodeU32Le(
            key_end, &(*out)[key_offs_pos + static_cast<size_t>(i) * 4u]);
      }

      const size_t vals_start = out->size();
      for (uint32_t i = 0; i < count; ++i) {
        EncodeNodeToBinaryRec(node.object_entries[i].second, out);
        const uint32_t val_end =
            static_cast<uint32_t>(out->size() - vals_start);
        binary_codec::EncodeU32Le(
            val_end, &(*out)[val_offs_pos + static_cast<size_t>(i) * 4u]);
      }
      return;
    }
  }
}

Result<JsonbNode> DecodeBinaryToNodeRec(std::string_view bin, size_t depth) {
  if (depth > kMaxNestingDepth + 2) {
    return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                         "Corrupt binary JSONB: excessive nesting depth");
  }
  if (bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt binary JSONB: empty payload");
  }

  switch (static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]))) {
    case BinaryTag::kNull:
      if (bin.size() != 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid null length");
      }
      return JsonbNode::MakeNull();

    case BinaryTag::kBoolFalse:
      if (bin.size() != 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid boolean length");
      }
      return JsonbNode::MakeBool(false);

    case BinaryTag::kBoolTrue:
      if (bin.size() != 1u) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid boolean length");
      }
      return JsonbNode::MakeBool(true);

    case BinaryTag::kString: {
      std::string_view s;
      if (!detail::ReadBinaryStringView(bin, &s)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid string payload");
      }
      return JsonbNode::MakeString(std::string(s));
    }

    case BinaryTag::kNumber: {
      detail::BinaryNumberView nv;
      if (!detail::ReadBinaryNumberView(bin, &nv)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid number payload");
      }
      JsonbNumber num;
      num.raw = std::string(nv.raw);
      num.neg = nv.neg;
      num.exp10 = nv.exp10;
      num.sig_digits = std::string(nv.sig_digits);
      return JsonbNode::MakeNumber(std::move(num));
    }

    case BinaryTag::kArray: {
      detail::BinaryArrayView av;
      if (!detail::ReadBinaryArrayView(bin, &av)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid array header");
      }
      std::vector<JsonbNode> elems;
      elems.reserve(av.count);
      for (uint32_t i = 0; i < av.count; ++i) {
        std::string_view elem;
        if (!av.TryElem(i, &elem)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt binary JSONB: invalid array element "
                               "offset");
        }
        auto child = DecodeBinaryToNodeRec(elem, depth + 1);
        if (!child.ok()) {
          return child.status();
        }
        elems.push_back(std::move(child).value());
      }
      return JsonbNode::MakeArray(std::move(elems));
    }

    case BinaryTag::kObject: {
      detail::BinaryObjectView ov;
      if (!detail::ReadBinaryObjectView(bin, &ov)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt binary JSONB: invalid object header");
      }
      std::vector<JsonbNode::ObjectEntry> entries;
      entries.reserve(ov.count);
      for (uint32_t i = 0; i < ov.count; ++i) {
        std::string_view k;
        std::string_view v;
        if (!ov.TryKey(i, &k) || !ov.TryVal(i, &v)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt binary JSONB: invalid object entry "
                               "offset");
        }
        auto child = DecodeBinaryToNodeRec(v, depth + 1);
        if (!child.ok()) {
          return child.status();
        }
        entries.emplace_back(std::string(k), std::move(child).value());
      }
      // Entries in binary `kObject` are already deduplicated and PG-sorted.
      JsonbNode n;
      n.kind = JsonbKind::OBJECT;
      n.object_entries = std::move(entries);
      return n;
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Corrupt binary JSONB: unknown tag");
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

JsonbNode JsonbNode::MakeNull() {
  JsonbNode n;
  n.kind = JsonbKind::NULL_VAL;
  return n;
}

JsonbNode JsonbNode::MakeBool(bool v) {
  JsonbNode n;
  n.kind = JsonbKind::BOOL;
  n.bool_val = v;
  return n;
}

JsonbNode JsonbNode::MakeString(std::string s) {
  JsonbNode n;
  n.kind = JsonbKind::STRING;
  n.str_val = std::move(s);
  return n;
}

JsonbNode JsonbNode::MakeNumber(JsonbNumber num) {
  JsonbNode n;
  n.kind = JsonbKind::NUMBER;
  n.num_val = std::move(num);
  return n;
}

JsonbNode JsonbNode::MakeArray(std::vector<JsonbNode> elems) {
  JsonbNode n;
  n.kind = JsonbKind::ARRAY;
  n.array_elems = std::move(elems);
  return n;
}

JsonbNode JsonbNode::MakeObject(std::vector<ObjectEntry> entries) {
  // PostgreSQL JSONB deduplication (last key wins) + PG `(len, lex)` ordering.
  if (entries.size() > 1) {
    std::vector<size_t> order(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      order[i] = i;
    }

    std::sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
      const std::string& ka = entries[ia].first;
      const std::string& kb = entries[ib].first;
      if (PgJsonbKeyLess(ka, kb)) {
        return true;
      }
      if (PgJsonbKeyLess(kb, ka)) {
        return false;
      }
      return ia > ib;
    });

    std::vector<ObjectEntry> deduped;
    deduped.reserve(entries.size());
    for (size_t idx : order) {
      if (!deduped.empty() && deduped.back().first == entries[idx].first) {
        continue;
      }
      deduped.push_back(std::move(entries[idx]));
    }
    entries = std::move(deduped);
  }

  JsonbNode n;
  n.kind = JsonbKind::OBJECT;
  n.object_entries = std::move(entries);
  return n;
}

bool PgJsonbKeyLess(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return a.size() < b.size();
  }
  return a < b;
}

Result<JsonbNumber> ParseJsonbNumber(std::string_view raw) {
  if (raw.empty()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type jsonb: empty number");
  }

  size_t pos = 0;
  bool neg = false;
  if (raw[pos] == '-') {
    neg = true;
    ++pos;
  }

  // Integer digits (RFC 8259 forbids leading zeros like `01` or `-00`).
  const size_t int_start = pos;
  while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
    ++pos;
  }
  const std::string_view int_part = raw.substr(int_start, pos - int_start);
  if (int_part.empty() || (int_part.size() > 1 && int_part[0] == '0')) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type jsonb: bad number");
  }

  // Optional fractional digits (RFC 8259 requires at least one digit after `.`).
  std::string_view frac_part;
  if (pos < raw.size() && raw[pos] == '.') {
    ++pos;
    const size_t frac_start = pos;
    while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
      ++pos;
    }
    frac_part = raw.substr(frac_start, pos - frac_start);
    if (frac_part.empty()) {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: missing fractional digits");
    }
  }

  // Optional base-10 exponent.
  int64_t exp_val = 0;
  if (pos < raw.size() && (raw[pos] == 'e' || raw[pos] == 'E')) {
    ++pos;
    bool exp_neg = false;
    if (pos < raw.size() && (raw[pos] == '+' || raw[pos] == '-')) {
      exp_neg = (raw[pos] == '-');
      ++pos;
    }
    const std::string_view exp_digits = raw.substr(pos);
    if (exp_digits.empty()) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type jsonb: bad exponent");
    }
    for (char ch : exp_digits) {
      if (ch < '0' || ch > '9') {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: bad exponent");
      }
      if (exp_val <= detail::kMaxAbsJsonbExponent) {
        exp_val = exp_val * 10 + (ch - '0');
      }
    }
    if (exp_neg) {
      exp_val = -exp_val;
    }
    pos = raw.size();
  }

  if (pos != raw.size()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type jsonb: bad number");
  }

  // Collect all digits and strip leading/trailing zeros to form canonical
  // normalized `(exp10, sig_digits)`.
  std::string digits;
  digits.reserve(int_part.size() + frac_part.size());
  digits.append(int_part);
  digits.append(frac_part);

  size_t first_nz = 0;
  while (first_nz < digits.size() && digits[first_nz] == '0') {
    ++first_nz;
  }

  JsonbNumber out;
  if (first_nz == digits.size()) {
    // Normalize `0`, `-0`, `-0.0` to positive zero (`sig_digits = ""`).
    out.neg = false;
    out.exp10 = 0;
    out.sig_digits.clear();
    out.raw = (neg && frac_part.empty())
                  ? "0"
                  : (neg ? std::string(raw.substr(1)) : std::string(raw));
    return out;
  }

  size_t last_nz = digits.size();
  while (last_nz > first_nz && digits[last_nz - 1] == '0') {
    --last_nz;
  }

  const int64_t shift = static_cast<int64_t>(int_part.size()) -
                        static_cast<int64_t>(first_nz) - 1;
  const int64_t norm_exp = exp_val + shift;
  if (norm_exp > detail::kMaxAbsJsonbExponent ||
      norm_exp < -detail::kMaxAbsJsonbExponent) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonb numeric exponent out of range");
  }

  out.raw = std::string(raw);
  out.neg = neg;
  out.exp10 = static_cast<int32_t>(norm_exp);
  out.sig_digits = digits.substr(first_nz, last_nz - first_nz);
  return out;
}

// -----------------------------------------------------------------------------
// Ingestion (`simdjson` On-Demand), Binary Encoding & PG Text Formatting
// -----------------------------------------------------------------------------

// Recursive `simdjson::ondemand` validator backing `IS JSON` on `TEXT` inputs.
// Consumes every element/field to verify full RFC 8259 syntax and nesting depth
// (`<= kMaxNestingDepth`), optionally enforcing per-object key uniqueness.
bool ValidateOnDemandValue(simdjson::ondemand::value& val, bool unique_keys,
                           size_t depth) {
  if (depth > kMaxNestingDepth) {
    return false;
  }

  simdjson::ondemand::json_type jt;
  if (val.type().get(jt) != simdjson::SUCCESS) {
    return false;
  }

  switch (jt) {
    case simdjson::ondemand::json_type::null: {
      bool is_null = false;
      return val.is_null().get(is_null) == simdjson::SUCCESS && is_null;
    }

    case simdjson::ondemand::json_type::boolean: {
      bool b = false;
      return val.get_bool().get(b) == simdjson::SUCCESS;
    }

    case simdjson::ondemand::json_type::string: {
      std::string_view s;
      return val.get_string().get(s) == simdjson::SUCCESS;
    }

    case simdjson::ondemand::json_type::number: {
      const std::string_view raw = TrimTrailingJsonWs(val.raw_json_token());
      return ParseJsonbNumber(raw).ok();
    }

    case simdjson::ondemand::json_type::array: {
      if (depth + 1u > kMaxNestingDepth) {
        return false;
      }
      simdjson::ondemand::array arr;
      if (val.get_array().get(arr) != simdjson::SUCCESS) {
        return false;
      }
      for (auto elem_res : arr) {
        simdjson::ondemand::value elem;
        if (elem_res.get(elem) != simdjson::SUCCESS) {
          return false;
        }
        if (!ValidateOnDemandValue(elem, unique_keys, depth + 1u)) {
          return false;
        }
      }
      return true;
    }

    case simdjson::ondemand::json_type::object: {
      if (depth + 1u > kMaxNestingDepth) {
        return false;
      }
      simdjson::ondemand::object obj;
      if (val.get_object().get(obj) != simdjson::SUCCESS) {
        return false;
      }

      ankerl::unordered_dense::set<std::string> seen_keys;
      for (auto field_res : obj) {
        simdjson::ondemand::field field;
        if (std::move(field_res).get(field) != simdjson::SUCCESS) {
          return false;
        }
        std::string_view key_sv;
        if (field.unescaped_key().get(key_sv) != simdjson::SUCCESS) {
          return false;
        }
        if (unique_keys && !seen_keys.emplace(key_sv).second) {
          return false;
        }

        simdjson::ondemand::value child = field.value();
        if (!ValidateOnDemandValue(child, unique_keys, depth + 1u)) {
          return false;
        }
      }
      return true;
    }

    default:
      return false;
  }
}

bool ValidateJsonText(std::string_view text, JsonItemType item_type,
                      bool unique_keys) {
  size_t first_non_ws = 0;
  while (first_non_ws < text.size() && IsJsonWs(text[first_non_ws])) {
    ++first_non_ws;
  }
  if (first_non_ws == text.size()) {
    return false;
  }

  std::string padded;
  padded.resize(text.size() + simdjson::SIMDJSON_PADDING);
  std::memcpy(padded.data(), text.data(), text.size());
  std::memset(padded.data() + text.size(), '\0', simdjson::SIMDJSON_PADDING);

  simdjson::ondemand::parser parser;
  const simdjson::padded_string_view padded_view(padded.data(), text.size(),
                                                 padded.size());

  simdjson::ondemand::document doc;
  if (parser.iterate(padded_view).get(doc) != simdjson::SUCCESS) {
    return false;
  }

  simdjson::ondemand::json_type root_type;
  if (doc.type().get(root_type) != simdjson::SUCCESS) {
    return false;
  }

  const bool is_object = (root_type == simdjson::ondemand::json_type::object);
  const bool is_array = (root_type == simdjson::ondemand::json_type::array);
  switch (item_type) {
    case JsonItemType::kValue:
      break;
    case JsonItemType::kObject:
      if (!is_object) {
        return false;
      }
      break;
    case JsonItemType::kArray:
      if (!is_array) {
        return false;
      }
      break;
    case JsonItemType::kScalar:
      if (is_object || is_array) {
        return false;
      }
      break;
  }

  switch (root_type) {
    case simdjson::ondemand::json_type::null: {
      bool is_null = false;
      if (doc.is_null().get(is_null) != simdjson::SUCCESS || !is_null) {
        return false;
      }
      return doc.at_end();
    }

    case simdjson::ondemand::json_type::boolean: {
      bool b = false;
      if (doc.get_bool().get(b) != simdjson::SUCCESS) {
        return false;
      }
      return doc.at_end();
    }

    case simdjson::ondemand::json_type::string: {
      std::string_view s;
      if (doc.get_string().get(s) != simdjson::SUCCESS) {
        return false;
      }
      return doc.at_end();
    }

    case simdjson::ondemand::json_type::number: {
      // `document::raw_json_token()` peeks without advancing `doc` to
      // `at_end()`, so verify explicitly that only JSON whitespace follows
      // the trimmed numeric token through `text.size()`.
      std::string_view raw;
      if (doc.raw_json_token().get(raw) != simdjson::SUCCESS) {
        return false;
      }
      const std::string_view trimmed = TrimTrailingJsonWs(raw);
      const size_t tok_end_off =
          static_cast<size_t>(trimmed.data() - padded.data()) + trimmed.size();
      for (size_t i = tok_end_off; i < text.size(); ++i) {
        if (!IsJsonWs(padded[i])) {
          return false;
        }
      }
      return ParseJsonbNumber(trimmed).ok();
    }

    case simdjson::ondemand::json_type::array: {
      simdjson::ondemand::array arr;
      if (doc.get_array().get(arr) != simdjson::SUCCESS) {
        return false;
      }
      for (auto elem_res : arr) {
        simdjson::ondemand::value elem;
        if (elem_res.get(elem) != simdjson::SUCCESS) {
          return false;
        }
        if (!ValidateOnDemandValue(elem, unique_keys, 1u)) {
          return false;
        }
      }
      return doc.at_end();
    }

    case simdjson::ondemand::json_type::object: {
      simdjson::ondemand::object obj;
      if (doc.get_object().get(obj) != simdjson::SUCCESS) {
        return false;
      }
      ankerl::unordered_dense::set<std::string> seen_keys;
      for (auto field_res : obj) {
        simdjson::ondemand::field field;
        if (std::move(field_res).get(field) != simdjson::SUCCESS) {
          return false;
        }
        std::string_view key_sv;
        if (field.unescaped_key().get(key_sv) != simdjson::SUCCESS) {
          return false;
        }
        if (unique_keys && !seen_keys.emplace(key_sv).second) {
          return false;
        }
        simdjson::ondemand::value child = field.value();
        if (!ValidateOnDemandValue(child, unique_keys, 1u)) {
          return false;
        }
      }
      return doc.at_end();
    }

    default:
      return false;
  }
}

Result<std::string> ParseTextToBinary(std::string_view text,
                                      bool check_unique_keys) {
  // Fast check for empty / whitespace-only input before touching `simdjson`.
  size_t first_non_ws = 0;
  while (first_non_ws < text.size() && IsJsonWs(text[first_non_ws])) {
    ++first_non_ws;
  }
  if (first_non_ws == text.size()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type jsonb: empty input");
  }

  // Thread-local reusable `simdjson` parser and bounded padded scratch buffer
  // avoid per-row allocations on hot OLTP/OLAP ingestion paths without
  // permanently retaining multi-MB buffers on worker threads after a single
  // oversized document.
  constexpr size_t kMaxTlsPaddedBytes = 1u << 20;  // 1 MiB
  thread_local simdjson::ondemand::parser tls_parser;
  thread_local std::string tls_padded;

  std::string local_padded;
  const size_t total_len = text.size() + simdjson::SIMDJSON_PADDING;
  std::string& padded_buf =
      (total_len <= kMaxTlsPaddedBytes) ? tls_padded : local_padded;
  padded_buf.resize(total_len);
  std::memcpy(padded_buf.data(), text.data(), text.size());
  std::memset(padded_buf.data() + text.size(), '\0',
              simdjson::SIMDJSON_PADDING);

  const simdjson::padded_string_view padded_view(padded_buf.data(), text.size(),
                                                 padded_buf.size());

  simdjson::ondemand::document doc;
  if (const auto ec = tls_parser.iterate(padded_view).get(doc);
      ec != simdjson::SUCCESS) {
    return MapSimdjsonError(ec);
  }

  simdjson::ondemand::json_type root_type;
  if (const auto ec = doc.type().get(root_type); ec != simdjson::SUCCESS) {
    return MapSimdjsonError(ec);
  }

  std::string out;
  out.reserve(text.size() + 16u);

  switch (root_type) {
    case simdjson::ondemand::json_type::null: {
      bool is_null = false;
      if (const auto ec = doc.is_null().get(is_null);
          ec != simdjson::SUCCESS || !is_null) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: expected null");
      }
      out.push_back(static_cast<char>(BinaryTag::kNull));
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    case simdjson::ondemand::json_type::boolean: {
      bool b = false;
      if (const auto ec = doc.get_bool().get(b); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      out.push_back(
          static_cast<char>(b ? BinaryTag::kBoolTrue : BinaryTag::kBoolFalse));
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    case simdjson::ondemand::json_type::string: {
      std::string_view sv;
      if (const auto ec = doc.get_string().get(sv); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      if (sv.find('\0') != std::string_view::npos) {
        return Status::Error(
            SqlState::UNTRANSLATABLE_CHARACTER,
            "unsupported Unicode escape sequence: \\u0000 cannot be converted "
            "to text");
      }
      AppendBinaryString(sv, &out);
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    case simdjson::ondemand::json_type::number: {
      // `document::raw_json_token()` peeks without advancing `doc` to `at_end()`,
      // so we explicitly verify that only ASCII whitespace follows the trimmed
      // numeric token through `text.size()`.
      std::string_view raw_tok;
      if (const auto ec = doc.raw_json_token().get(raw_tok);
          ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }

      const std::string_view trimmed = TrimTrailingJsonWs(raw_tok);
      const size_t tok_end_off =
          static_cast<size_t>(trimmed.data() - padded_buf.data()) +
          trimmed.size();
      for (size_t i = tok_end_off; i < text.size(); ++i) {
        if (!IsJsonWs(padded_buf[i])) {
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "invalid input syntax for type jsonb: unexpected trailing token");
        }
      }

      auto num_res = ParseJsonbNumber(trimmed);
      if (!num_res.ok()) {
        return num_res.status();
      }
      AppendBinaryNumber(num_res.value(), &out);
      return out;
    }

    case simdjson::ondemand::json_type::array: {
      simdjson::ondemand::array arr;
      if (const auto ec = doc.get_array().get(arr); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      if (Status st =
              EncodeOnDemandArray(arr, /*depth=*/0, check_unique_keys, &out);
          !st.ok()) {
        return st;
      }
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    case simdjson::ondemand::json_type::object: {
      simdjson::ondemand::object obj;
      if (const auto ec = doc.get_object().get(obj); ec != simdjson::SUCCESS) {
        return MapSimdjsonError(ec);
      }
      if (Status st =
              EncodeOnDemandObject(obj, /*depth=*/0, check_unique_keys, &out);
          !st.ok()) {
        return st;
      }
      if (!doc.at_end()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unexpected trailing token");
      }
      return out;
    }

    default:
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: unexpected token");
  }
}

Status ValidateUtf8Bytes(std::string_view bytes) noexcept {
  // Reject embedded NUL bytes first (`22P05`), then validate RFC 3629 UTF-8
  // byte sequences (`22021`).
  size_t i = 0;
  const size_t n = bytes.size();
  while (i < n) {
    const uint8_t b0 = static_cast<uint8_t>(bytes[i]);
    if (b0 == 0x00u) {
      return Status::Error(SqlState::UNTRANSLATABLE_CHARACTER,
                           "invalid byte sequence for encoding \"UTF8\": 0x00");
    }
    if (b0 < 0x80u) {
      ++i;
      continue;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (i + 1 >= n) {
        return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                             "invalid byte sequence for encoding \"UTF8\"");
      }
      const uint8_t b1 = static_cast<uint8_t>(bytes[i + 1]);
      if ((b1 & 0xC0u) != 0x80u) {
        return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                             "invalid byte sequence for encoding \"UTF8\"");
      }
      i += 2;
      continue;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
      if (i + 2 >= n) {
        return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                             "invalid byte sequence for encoding \"UTF8\"");
      }
      const uint8_t b1 = static_cast<uint8_t>(bytes[i + 1]);
      const uint8_t b2 = static_cast<uint8_t>(bytes[i + 2]);
      if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) {
        return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                             "invalid byte sequence for encoding \"UTF8\"");
      }
      // Reject overlong 3-byte sequences (`E0 80..9F`) and UTF-16 surrogates
      // (`ED A0..BF`).
      if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) {
        return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                             "invalid byte sequence for encoding \"UTF8\"");
      }
      i += 3;
      continue;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
      if (i + 3 >= n) {
        return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                             "invalid byte sequence for encoding \"UTF8\"");
      }
      const uint8_t b1 = static_cast<uint8_t>(bytes[i + 1]);
      const uint8_t b2 = static_cast<uint8_t>(bytes[i + 2]);
      const uint8_t b3 = static_cast<uint8_t>(bytes[i + 3]);
      if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u ||
          (b3 & 0xC0u) != 0x80u) {
        return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                             "invalid byte sequence for encoding \"UTF8\"");
      }
      // Reject overlong 4-byte sequences (`F0 80..8F`) and > U+10FFFF (`F4 90..`).
      if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) {
        return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                             "invalid byte sequence for encoding \"UTF8\"");
      }
      i += 4;
      continue;
    }
    return Status::Error(SqlState::CHARACTER_NOT_IN_REPERTOIRE,
                         "invalid byte sequence for encoding \"UTF8\"");
  }
  return Status::Ok();
}

Result<std::string> BuildBinaryJsonbObject(
    std::span<const std::pair<std::string_view, std::string_view>> entries,
    bool check_unique_keys) {
  std::vector<size_t> order(entries.size());
  for (size_t i = 0; i < entries.size(); ++i) {
    if (entries[i].first.find('\0') != std::string_view::npos) {
      return Status::Error(
          SqlState::UNTRANSLATABLE_CHARACTER,
          "unsupported Unicode escape sequence: \\u0000 cannot be converted "
          "to text");
    }
    order[i] = i;
  }

  if (order.size() > 1) {
    std::sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
      const std::string_view ka = entries[ia].first;
      const std::string_view kb = entries[ib].first;
      if (PgJsonbKeyLess(ka, kb)) {
        return true;
      }
      if (PgJsonbKeyLess(kb, ka)) {
        return false;
      }
      // Put later insertion index first so last-wins deduplication retains it.
      return ia > ib;
    });
  }

  std::vector<size_t> selected;
  selected.reserve(order.size());
  size_t keys_bytes = 0;
  size_t vals_bytes = 0;
  for (size_t idx : order) {
    if (!selected.empty() &&
        entries[selected.back()].first == entries[idx].first) {
      if (check_unique_keys) {
        return Status::Errorf(SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE,
                              "duplicate JSON object key value: \"{}\"",
                              entries[idx].first);
      }
      continue;
    }
    selected.push_back(idx);
    keys_bytes += entries[idx].first.size();
    vals_bytes += entries[idx].second.size();
  }

  const uint32_t count = static_cast<uint32_t>(selected.size());
  std::string out;
  out.reserve(5u + static_cast<size_t>(count) * 8u + keys_bytes + vals_bytes);
  out.push_back(static_cast<char>(BinaryTag::kObject));
  binary_codec::AppendU32Le(&out, count);

  const size_t key_offs_pos = out.size();
  out.append(static_cast<size_t>(count) * 4u, '\0');
  const size_t val_offs_pos = out.size();
  out.append(static_cast<size_t>(count) * 4u, '\0');

  const size_t keys_start = out.size();
  for (uint32_t i = 0; i < count; ++i) {
    out.append(entries[selected[i]].first);
    const uint32_t key_end = static_cast<uint32_t>(out.size() - keys_start);
    binary_codec::EncodeU32Le(key_end,
                              &out[key_offs_pos + static_cast<size_t>(i) * 4u]);
  }

  const size_t vals_start = out.size();
  for (uint32_t i = 0; i < count; ++i) {
    out.append(entries[selected[i]].second);
    const uint32_t val_end = static_cast<uint32_t>(out.size() - vals_start);
    binary_codec::EncodeU32Le(val_end,
                              &out[val_offs_pos + static_cast<size_t>(i) * 4u]);
  }

  if (Status st = CheckBinaryJsonbMaxDepth(out, kMaxNestingDepth); !st.ok()) {
    return st;
  }
  return out;
}

Result<std::string> BuildBinaryJsonbArray(
    std::span<const std::string_view> elems) {
  size_t payload_bytes = 0;
  for (std::string_view e : elems) {
    payload_bytes += e.size();
  }

  const uint32_t count = static_cast<uint32_t>(elems.size());
  std::string out;
  out.reserve(5u + static_cast<size_t>(count) * 4u + payload_bytes);
  out.push_back(static_cast<char>(BinaryTag::kArray));
  binary_codec::AppendU32Le(&out, count);

  uint32_t end_off = 0;
  for (std::string_view e : elems) {
    end_off += static_cast<uint32_t>(e.size());
    binary_codec::AppendU32Le(&out, end_off);
  }
  for (std::string_view e : elems) {
    out.append(e);
  }

  if (Status st = CheckBinaryJsonbMaxDepth(out, kMaxNestingDepth); !st.ok()) {
    return st;
  }
  return out;
}

std::string FormatBinaryToText(std::string_view bin) {
  std::string out;
  out.reserve(bin.size() + 8u);
  FormatBinaryToTextRec(bin, &out);
  return out;
}

std::string FormatBinaryPretty(std::string_view bin) {
  std::string out;
  out.reserve(bin.size() * 2u);
  FormatBinaryPrettyRec(bin, /*indent=*/0, &out);
  return out;
}

std::string EncodeNodeToBinary(const JsonbNode& node) {
  std::string out;
  EncodeNodeToBinaryRec(node, &out);
  return out;
}

Result<JsonbNode> DecodeBinaryToNode(std::string_view bin) {
  return DecodeBinaryToNodeRec(bin, /*depth=*/0);
}
}  // namespace rocksql::jsonb
