// =============================================================================
// common/jsonb_utils.cpp — PostgreSQL-Compatible JSONB Parser, Codec & Ops
// =============================================================================
//
// Implements:
//   1. Strict RFC 8259 recursive-descent JSON parser with full UTF-16
//      surrogate-pair decoding, `\u0000` rejection (`22P05`), depth limit
//      (`54000`), duplicate-key last-wins, and PG `(len, lex)` key sorting.
//   2. Exact decimal `JsonbNumber` normalization, total ordering (`1 == 1.0`),
//      and prefix-free MemComparable encoding (`EncodeJsonbAsc`,
//      `DecodeJsonbAsc`, `ScanInvertedJsonbPayloadSpan`).
//   3. Canonical PG `jsonb_out` and `jsonb_pretty` formatters.
//   4. All PostgreSQL JSONB operators (`->`, `->>`, `#>`, `#>>`, `@>`, `<@`,
//      `?`, `?|`, `?&`, `||`, `-`, `#-`) and built-in function helpers.
// =============================================================================

#include "common/jsonb_utils.hpp"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/value.hpp"

namespace rocksql::jsonb {
namespace {

// Maximum exponent magnitude accepted for exact `int32_t` MemComparable keys.
constexpr int64_t kMaxAbsJsonbExponent = 1'000'000'000LL;

// -----------------------------------------------------------------------------
// Endian & TiDB-Style 8-Byte Chunk Helpers (Matches `storage/key_codec.cpp`)
// -----------------------------------------------------------------------------

constexpr uint8_t kChunkGroupSize = 8;
constexpr uint8_t kChunkMarkerFull = 0xFF;

void AppendBe32(uint32_t v, std::string* out) {
  out->push_back(static_cast<char>((v >> 24) & 0xFFu));
  out->push_back(static_cast<char>((v >> 16) & 0xFFu));
  out->push_back(static_cast<char>((v >> 8) & 0xFFu));
  out->push_back(static_cast<char>(v & 0xFFu));
}

bool ReadBe32(std::string_view* cursor, uint32_t* out) noexcept {
  if (cursor->size() < 4) {
    return false;
  }
  const auto* p = reinterpret_cast<const uint8_t*>(cursor->data());
  *out = (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
  cursor->remove_prefix(4);
  return true;
}

void AppendSignFlippedI32Be(int32_t v, std::string* out) {
  const uint32_t u = static_cast<uint32_t>(v) ^ 0x80000000u;
  AppendBe32(u, out);
}

bool ReadSignFlippedI32Be(std::string_view* cursor, int32_t* out) noexcept {
  uint32_t u = 0;
  if (!ReadBe32(cursor, &u)) {
    return false;
  }
  *out = static_cast<int32_t>(u ^ 0x80000000u);
  return true;
}

void EncodeBytesChunked(std::string_view s, std::string* out) {
  size_t i = 0;
  while (i + kChunkGroupSize <= s.size()) {
    out->append(s.data() + i, kChunkGroupSize);
    out->push_back(static_cast<char>(kChunkMarkerFull));
    i += kChunkGroupSize;
  }
  const size_t rem = s.size() - i;
  const uint8_t pad = static_cast<uint8_t>(kChunkGroupSize - rem);
  if (rem > 0) {
    out->append(s.data() + i, rem);
  }
  out->append(pad, '\0');
  out->push_back(static_cast<char>(kChunkMarkerFull - pad));
}

Result<std::string> DecodeBytesChunked(std::string_view* cursor) {
  std::string out;
  while (true) {
    if (cursor->size() < kChunkGroupSize + 1) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt JSONB chunked key bytes: truncated chunk");
    }
    const uint8_t marker = static_cast<uint8_t>((*cursor)[kChunkGroupSize]);
    if (marker == kChunkMarkerFull) {
      out.append(cursor->data(), kChunkGroupSize);
      cursor->remove_prefix(kChunkGroupSize + 1);
      continue;
    }

    const uint8_t pad = static_cast<uint8_t>(kChunkMarkerFull - marker);
    if (pad == 0 || pad > kChunkGroupSize) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt JSONB chunked key bytes: invalid marker");
    }
    const size_t valid = kChunkGroupSize - pad;
    out.append(cursor->data(), valid);
    cursor->remove_prefix(kChunkGroupSize + 1);
    return out;
  }
}

// Scans one 8-byte chunked sequence in `buf` starting at `*off`. When
// `chunks_inverted` is true, each marker byte is bitwise-inverted (`~marker`)
// before testing against `kChunkMarkerFull`.
Status ScanChunkedSpan(std::string_view buf, size_t* off,
                       bool chunks_inverted) {
  while (true) {
    if (*off + kChunkGroupSize + 1 > buf.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: truncated chunk");
    }
    const uint8_t raw_marker =
        static_cast<uint8_t>(buf[*off + kChunkGroupSize]);
    const uint8_t asc_marker =
        chunks_inverted ? static_cast<uint8_t>(~raw_marker) : raw_marker;
    *off += kChunkGroupSize + 1;

    if (asc_marker == kChunkMarkerFull) {
      continue;
    }
    const uint8_t pad = static_cast<uint8_t>(kChunkMarkerFull - asc_marker);
    if (pad == 0 || pad > kChunkGroupSize) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: invalid chunk marker");
    }
    return Status::Ok();
  }
}

// -----------------------------------------------------------------------------
// UTF-8 Encoding & String Escaping Helpers
// -----------------------------------------------------------------------------

void AppendUtf8Codepoint(uint32_t cp, std::string* out) {
  if (cp <= 0x7Fu) {
    out->push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out->push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out->push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out->push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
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
          out->push_back(kHex[(ch >> 4) & 0x0Fu]);
          out->push_back(kHex[ch & 0x0Fu]);
        } else {
          out->push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  out->push_back('"');
}

// Reconstructs a clean decimal JSON string from `(neg, exp10, sig_digits)`
// when decoding a `JsonbNumber` back from MemComparable `KeyCodec` bytes.
std::string FormatDecimalFromNormalized(bool neg, int32_t exp10,
                                        std::string_view sig) {
  if (sig.empty()) {
    return "0";
  }

  std::string out;
  if (neg) {
    out.push_back('-');
  }

  // Use plain fixed notation when compact (`-6 <= exp10 <= 20` and reasonable
  // length), otherwise scientific notation matching JSON/PostgreSQL.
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

// -----------------------------------------------------------------------------
// Strict RFC 8259 Recursive-Descent JSONB Parser
// -----------------------------------------------------------------------------

class JsonbParser {
 public:
  explicit JsonbParser(std::string_view input) noexcept : input_(input) {}

  Result<JsonbNode> ParseDocument() {
    SkipWs();
    if (pos_ >= input_.size()) {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: empty input");
    }

    auto val = ParseValue(/*depth=*/0);
    if (!val.ok()) {
      return val.status();
    }

    SkipWs();
    if (pos_ != input_.size()) {
      return Status::Errorf(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: unexpected trailing token");
    }

    return val;
  }

 private:
  void SkipWs() noexcept {
    while (pos_ < input_.size()) {
      const char ch = input_[pos_];
      if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool ParseHex4(uint16_t* out) noexcept {
    if (pos_ + 4 > input_.size()) {
      return false;
    }
    uint16_t val = 0;
    for (int i = 0; i < 4; ++i) {
      const char ch = input_[pos_ + i];
      uint16_t nib = 0;
      if (ch >= '0' && ch <= '9') {
        nib = static_cast<uint16_t>(ch - '0');
      } else if (ch >= 'a' && ch <= 'f') {
        nib = static_cast<uint16_t>(ch - 'a' + 10);
      } else if (ch >= 'A' && ch <= 'F') {
        nib = static_cast<uint16_t>(ch - 'A' + 10);
      } else {
        return false;
      }
      val = static_cast<uint16_t>((val << 4) | nib);
    }
    pos_ += 4;
    *out = val;
    return true;
  }

  Result<std::string> ParseString() {
    assert(pos_ < input_.size() && input_[pos_] == '"');
    ++pos_;  // consume opening '"'

    std::string out;
    while (pos_ < input_.size()) {
      const unsigned char ch = static_cast<unsigned char>(input_[pos_]);
      if (ch == '"') {
        ++pos_;
        return out;
      }
      if (ch == '\0') {
        return Status::Error(
            SqlState::UNTRANSLATABLE_CHARACTER,
            "unsupported Unicode escape sequence: \\u0000 cannot be converted "
            "to text");
      }
      if (ch < 0x20u) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unescaped control character");
      }
      if (ch != '\\') {
        out.push_back(static_cast<char>(ch));
        ++pos_;
        continue;
      }

      // Escape sequence.
      ++pos_;
      if (pos_ >= input_.size()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unterminated escape");
      }
      const char esc = input_[pos_++];
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          uint16_t u1 = 0;
          if (!ParseHex4(&u1)) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "invalid input syntax for type jsonb: invalid \\uXXXX escape");
          }
          if (u1 == 0) {
            return Status::Error(
                SqlState::UNTRANSLATABLE_CHARACTER,
                "unsupported Unicode escape sequence: \\u0000 cannot be "
                "converted to text");
          }
          if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
            return Status::Error(
                SqlState::INVALID_TEXT_REPRESENTATION,
                "invalid input syntax for type jsonb: unpaired low surrogate");
          }
          uint32_t cp = u1;
          if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
            // Must be followed by a `\uXXXX` low surrogate in `[0xDC00, 0xDFFF]`.
            if (pos_ + 2 > input_.size() || input_[pos_] != '\\' ||
                input_[pos_ + 1] != 'u') {
              return Status::Error(
                  SqlState::INVALID_TEXT_REPRESENTATION,
                  "invalid input syntax for type jsonb: unpaired high "
                  "surrogate");
            }
            pos_ += 2;
            uint16_t u2 = 0;
            if (!ParseHex4(&u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
              return Status::Error(
                  SqlState::INVALID_TEXT_REPRESENTATION,
                  "invalid input syntax for type jsonb: invalid low surrogate");
            }
            cp = 0x10000u +
                 ((static_cast<uint32_t>(u1 - 0xD800u) << 10) |
                  static_cast<uint32_t>(u2 - 0xDC00u));
          }
          AppendUtf8Codepoint(cp, &out);
          break;
        }
        default:
          return Status::Error(
              SqlState::INVALID_TEXT_REPRESENTATION,
              "invalid input syntax for type jsonb: invalid escape sequence");
      }
    }

    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type jsonb: unterminated string literal");
  }

  Result<JsonbNode> ParseNumber() {
    const size_t start = pos_;
    if (pos_ < input_.size() && input_[pos_] == '-') {
      ++pos_;
    }
    if (pos_ >= input_.size()) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type jsonb: bad number");
    }

    // RFC 8259 forbids leading zeros like `01`.
    if (input_[pos_] == '0') {
      ++pos_;
      if (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: leading zero in number");
      }
    } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
    } else {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type jsonb: bad number");
    }

    // Optional fractional part.
    if (pos_ < input_.size() && input_[pos_] == '.') {
      ++pos_;
      const size_t fstart = pos_;
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
      if (pos_ == fstart) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: missing fractional digits");
      }
    }

    // Optional exponent part.
    if (pos_ < input_.size() &&
        (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < input_.size() &&
          (input_[pos_] == '+' || input_[pos_] == '-')) {
        ++pos_;
      }
      const size_t estart = pos_;
      while (pos_ < input_.size() && input_[pos_] >= '0' &&
             input_[pos_] <= '9') {
        ++pos_;
      }
      if (pos_ == estart) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: missing exponent digits");
      }
    }

    auto num = ParseJsonbNumber(input_.substr(start, pos_ - start));
    if (!num.ok()) {
      return num.status();
    }
    return JsonbNode::MakeNumber(std::move(num).value());
  }

  Result<JsonbNode> ParseArray(size_t depth) {
    if (depth >= kMaxNestingDepth) {
      return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                           "jsonb nesting depth exceeds maximum allowed limit");
    }
    ++pos_;  // consume '['
    SkipWs();

    std::vector<JsonbNode> elems;
    if (pos_ < input_.size() && input_[pos_] == ']') {
      ++pos_;
      return JsonbNode::MakeArray(std::move(elems));
    }

    while (true) {
      SkipWs();
      auto elem = ParseValue(depth + 1);
      if (!elem.ok()) {
        return elem.status();
      }
      elems.push_back(std::move(elem).value());

      SkipWs();
      if (pos_ >= input_.size()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unterminated array");
      }
      if (input_[pos_] == ']') {
        ++pos_;
        return JsonbNode::MakeArray(std::move(elems));
      }
      if (input_[pos_] != ',') {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: expected ',' or ']'");
      }
      ++pos_;
    }
  }

  Result<JsonbNode> ParseObject(size_t depth) {
    if (depth >= kMaxNestingDepth) {
      return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                           "jsonb nesting depth exceeds maximum allowed limit");
    }
    ++pos_;  // consume '{'
    SkipWs();

    std::vector<JsonbNode::ObjectEntry> entries;
    if (pos_ < input_.size() && input_[pos_] == '}') {
      ++pos_;
      return JsonbNode::MakeObject(std::move(entries));
    }

    while (true) {
      SkipWs();
      if (pos_ >= input_.size() || input_[pos_] != '"') {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: expected object key string");
      }
      auto key_res = ParseString();
      if (!key_res.ok()) {
        return key_res.status();
      }

      SkipWs();
      if (pos_ >= input_.size() || input_[pos_] != ':') {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: expected ':' after key");
      }
      ++pos_;

      SkipWs();
      auto val_res = ParseValue(depth + 1);
      if (!val_res.ok()) {
        return val_res.status();
      }

      entries.emplace_back(std::move(key_res).value(),
                           std::move(val_res).value());

      SkipWs();
      if (pos_ >= input_.size()) {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: unterminated object");
      }
      if (input_[pos_] == '}') {
        ++pos_;
        return JsonbNode::MakeObject(std::move(entries));
      }
      if (input_[pos_] != ',') {
        return Status::Error(
            SqlState::INVALID_TEXT_REPRESENTATION,
            "invalid input syntax for type jsonb: expected ',' or '}'");
      }
      ++pos_;
    }
  }

  Result<JsonbNode> ParseValue(size_t depth) {
    SkipWs();
    if (pos_ >= input_.size()) {
      return Status::Error(
          SqlState::INVALID_TEXT_REPRESENTATION,
          "invalid input syntax for type jsonb: unexpected end of input");
    }

    const char ch = input_[pos_];
    if (ch == '"') {
      auto s = ParseString();
      if (!s.ok()) {
        return s.status();
      }
      return JsonbNode::MakeString(std::move(s).value());
    }
    if (ch == '{') {
      return ParseObject(depth);
    }
    if (ch == '[') {
      return ParseArray(depth);
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
      return ParseNumber();
    }
    if (input_.substr(pos_).starts_with("true")) {
      pos_ += 4;
      return JsonbNode::MakeBool(true);
    }
    if (input_.substr(pos_).starts_with("false")) {
      pos_ += 5;
      return JsonbNode::MakeBool(false);
    }
    if (input_.substr(pos_).starts_with("null")) {
      pos_ += 4;
      return JsonbNode::MakeNull();
    }

    return Status::Error(
        SqlState::INVALID_TEXT_REPRESENTATION,
        "invalid input syntax for type jsonb: unexpected token");
  }

  std::string_view input_;
  size_t pos_ = 0;
};

// -----------------------------------------------------------------------------
// Recursive Serialization, MemComparable Encoding & DESC Span Scanner
// -----------------------------------------------------------------------------

void SerializeNode(const JsonbNode& node, std::string* out) {
  switch (node.kind) {
    case JsonbKind::NULL_VAL:
      out->append("null");
      return;

    case JsonbKind::BOOL:
      out->append(node.bool_val ? "true" : "false");
      return;

    case JsonbKind::NUMBER:
      out->append(node.num_val.raw);
      return;

    case JsonbKind::STRING:
      AppendEscapedJsonString(node.str_val, out);
      return;

    case JsonbKind::ARRAY:
      out->push_back('[');
      for (size_t i = 0; i < node.array_elems.size(); ++i) {
        if (i > 0) {
          out->append(", ");
        }
        SerializeNode(node.array_elems[i], out);
      }
      out->push_back(']');
      return;

    case JsonbKind::OBJECT:
      out->push_back('{');
      for (size_t i = 0; i < node.object_entries.size(); ++i) {
        if (i > 0) {
          out->append(", ");
        }
        AppendEscapedJsonString(node.object_entries[i].first, out);
        out->append(": ");
        SerializeNode(node.object_entries[i].second, out);
      }
      out->push_back('}');
      return;
  }
}

void FormatPrettyNode(const JsonbNode& node, int indent, std::string* out) {
  auto append_indent = [&](int spaces) { out->append(spaces, ' '); };

  switch (node.kind) {
    case JsonbKind::NULL_VAL:
    case JsonbKind::BOOL:
    case JsonbKind::NUMBER:
    case JsonbKind::STRING:
      SerializeNode(node, out);
      return;

    case JsonbKind::ARRAY:
      if (node.array_elems.empty()) {
        out->append("[]");
        return;
      }
      out->append("[\n");
      for (size_t i = 0; i < node.array_elems.size(); ++i) {
        append_indent(indent + 4);
        FormatPrettyNode(node.array_elems[i], indent + 4, out);
        if (i + 1 < node.array_elems.size()) {
          out->push_back(',');
        }
        out->push_back('\n');
      }
      append_indent(indent);
      out->push_back(']');
      return;

    case JsonbKind::OBJECT:
      if (node.object_entries.empty()) {
        out->append("{}");
        return;
      }
      out->append("{\n");
      for (size_t i = 0; i < node.object_entries.size(); ++i) {
        append_indent(indent + 4);
        AppendEscapedJsonString(node.object_entries[i].first, out);
        out->append(": ");
        FormatPrettyNode(node.object_entries[i].second, indent + 4, out);
        if (i + 1 < node.object_entries.size()) {
          out->push_back(',');
        }
        out->push_back('\n');
      }
      append_indent(indent);
      out->push_back('}');
      return;
  }
}

void EncodeNodeAsc(const JsonbNode& node, std::string* out) {
  out->push_back(static_cast<char>(node.kind));

  switch (node.kind) {
    case JsonbKind::NULL_VAL:
      return;

    case JsonbKind::STRING:
      EncodeBytesChunked(node.str_val, out);
      return;

    case JsonbKind::NUMBER: {
      const JsonbNumber& n = node.num_val;
      if (n.sig_digits.empty()) {
        out->push_back(static_cast<char>(0x02));  // Zero
        return;
      }

      if (!n.neg) {
        out->push_back(static_cast<char>(0x03));  // Positive
        AppendSignFlippedI32Be(n.exp10, out);
        EncodeBytesChunked(n.sig_digits, out);
      } else {
        out->push_back(static_cast<char>(0x01));  // Negative
        // Invert both sign-flipped exponent AND chunked mantissa digits so
        // larger magnitudes sort strictly EARLIER (`-10 < -2 < -1.5 < -1.2`).
        std::string tmp;
        AppendSignFlippedI32Be(n.exp10, &tmp);
        EncodeBytesChunked(n.sig_digits, &tmp);
        for (char& ch : tmp) {
          ch = static_cast<char>(~static_cast<uint8_t>(ch));
        }
        out->append(tmp);
      }
      return;
    }

    case JsonbKind::BOOL:
      out->push_back(static_cast<char>(node.bool_val ? 0x01 : 0x00));
      return;

    case JsonbKind::ARRAY:
      AppendBe32(static_cast<uint32_t>(node.array_elems.size()), out);
      for (const JsonbNode& elem : node.array_elems) {
        EncodeNodeAsc(elem, out);
      }
      return;

    case JsonbKind::OBJECT:
      AppendBe32(static_cast<uint32_t>(node.object_entries.size()), out);
      for (const auto& [k, v] : node.object_entries) {
        // Length-prefixed key matches PostgreSQL `(key.size(), memcmp(key))`
        // object key ordering directly in MemComparable bytes!
        AppendBe32(static_cast<uint32_t>(k.size()), out);
        out->append(k);
        EncodeNodeAsc(v, out);
      }
      return;
  }
}

Result<JsonbNode> DecodeNodeAsc(std::string_view* cursor, size_t depth) {
  if (depth > kMaxNestingDepth + 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt JSONB key: excessive nesting depth");
  }
  if (cursor->empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt JSONB key: truncated kind tag");
  }

  const uint8_t tag = static_cast<uint8_t>((*cursor)[0]);
  cursor->remove_prefix(1);

  switch (static_cast<JsonbKind>(tag)) {
    case JsonbKind::NULL_VAL:
      return JsonbNode::MakeNull();

    case JsonbKind::STRING: {
      auto s = DecodeBytesChunked(cursor);
      if (!s.ok()) {
        return s.status();
      }
      return JsonbNode::MakeString(std::move(s).value());
    }

    case JsonbKind::NUMBER: {
      if (cursor->empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated number sign");
      }
      const uint8_t sign = static_cast<uint8_t>((*cursor)[0]);
      cursor->remove_prefix(1);

      if (sign == 0x02) {
        return JsonbNode::MakeNumber(JsonbNumber{"0", false, 0, ""});
      }
      if (sign != 0x01 && sign != 0x03) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: invalid number sign tag");
      }

      if (sign == 0x03) {
        int32_t exp10 = 0;
        if (!ReadSignFlippedI32Be(cursor, &exp10)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt JSONB key: truncated number exponent");
        }
        auto sig = DecodeBytesChunked(cursor);
        if (!sig.ok()) {
          return sig.status();
        }
        JsonbNumber num;
        num.neg = false;
        num.exp10 = exp10;
        num.sig_digits = std::move(sig).value();
        num.raw = FormatDecimalFromNormalized(false, num.exp10, num.sig_digits);
        return JsonbNode::MakeNumber(std::move(num));
      }

      // Negative number: un-invert exponent (4 bytes) + inverted chunked
      // mantissa digits in place.
      if (cursor->size() < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated negative exponent");
      }
      std::string uninv;
      uninv.reserve(32);
      for (size_t i = 0; i < 4; ++i) {
        uninv.push_back(
            static_cast<char>(~static_cast<uint8_t>((*cursor)[i])));
      }
      cursor->remove_prefix(4);

      size_t off = 0;
      if (Status st = ScanChunkedSpan(*cursor, &off, /*chunks_inverted=*/true);
          !st.ok()) {
        return st;
      }
      for (size_t i = 0; i < off; ++i) {
        uninv.push_back(
            static_cast<char>(~static_cast<uint8_t>((*cursor)[i])));
      }
      cursor->remove_prefix(off);

      std::string_view tmp_view(uninv);
      int32_t exp10 = 0;
      if (!ReadSignFlippedI32Be(&tmp_view, &exp10)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: bad negative exponent");
      }
      auto sig = DecodeBytesChunked(&tmp_view);
      if (!sig.ok()) {
        return sig.status();
      }
      JsonbNumber num;
      num.neg = true;
      num.exp10 = exp10;
      num.sig_digits = std::move(sig).value();
      num.raw = FormatDecimalFromNormalized(true, num.exp10, num.sig_digits);
      return JsonbNode::MakeNumber(std::move(num));
    }

    case JsonbKind::BOOL: {
      if (cursor->empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated boolean");
      }
      const uint8_t b = static_cast<uint8_t>((*cursor)[0]);
      cursor->remove_prefix(1);
      return JsonbNode::MakeBool(b != 0);
    }

    case JsonbKind::ARRAY: {
      uint32_t count = 0;
      if (!ReadBe32(cursor, &count)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated array count");
      }
      std::vector<JsonbNode> elems;
      elems.reserve(count);
      for (uint32_t i = 0; i < count; ++i) {
        auto elem = DecodeNodeAsc(cursor, depth + 1);
        if (!elem.ok()) {
          return elem.status();
        }
        elems.push_back(std::move(elem).value());
      }
      return JsonbNode::MakeArray(std::move(elems));
    }

    case JsonbKind::OBJECT: {
      uint32_t count = 0;
      if (!ReadBe32(cursor, &count)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt JSONB key: truncated object count");
      }
      std::vector<JsonbNode::ObjectEntry> entries;
      entries.reserve(count);
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t klen = 0;
        if (!ReadBe32(cursor, &klen) || cursor->size() < klen) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt JSONB key: truncated object key");
        }
        std::string key(cursor->data(), klen);
        cursor->remove_prefix(klen);
        auto val = DecodeNodeAsc(cursor, depth + 1);
        if (!val.ok()) {
          return val.status();
        }
        entries.emplace_back(std::move(key), std::move(val).value());
      }
      return JsonbNode::MakeObject(std::move(entries));
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Corrupt JSONB key: unknown kind tag");
}

// Recursively scans the byte span of a bitwise-inverted (`DESC`) JSONB node
// starting at `buf[*off]`.
Status ScanInvertedNodeSpan(std::string_view buf, size_t* off, size_t depth) {
  if (depth > kMaxNestingDepth + 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt DESC JSONB key: excessive nesting depth");
  }
  if (*off >= buf.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Corrupt DESC JSONB key: truncated kind tag");
  }

  const uint8_t asc_tag = static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
  ++(*off);

  auto read_inverted_be32 = [&](uint32_t* out) -> Status {
    if (*off + 4 > buf.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Corrupt DESC JSONB key: truncated length header");
    }
    const uint8_t b0 = static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
    const uint8_t b1 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 1]));
    const uint8_t b2 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 2]));
    const uint8_t b3 =
        static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off + 3]));
    *off += 4;
    *out = (static_cast<uint32_t>(b0) << 24) |
           (static_cast<uint32_t>(b1) << 16) |
           (static_cast<uint32_t>(b2) << 8) | static_cast<uint32_t>(b3);
    return Status::Ok();
  };

  switch (static_cast<JsonbKind>(asc_tag)) {
    case JsonbKind::NULL_VAL:
      return Status::Ok();

    case JsonbKind::STRING:
      return ScanChunkedSpan(buf, off, /*chunks_inverted=*/true);

    case JsonbKind::NUMBER: {
      if (*off >= buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated number sign");
      }
      const uint8_t asc_sign =
          static_cast<uint8_t>(~static_cast<uint8_t>(buf[*off]));
      ++(*off);
      if (asc_sign == 0x02) {
        return Status::Ok();
      }
      if (asc_sign != 0x01 && asc_sign != 0x03) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: invalid number sign");
      }
      if (*off + 4 > buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated exponent");
      }
      *off += 4;
      // Positive numbers (`asc_sign == 0x03`) were inverted ONCE by `DESC`
      // (`chunks_inverted = true`); negative numbers (`asc_sign == 0x01`) were
      // inverted ONCE in `ASC` and a SECOND time in `DESC`, yielding raw
      // un-inverted chunk markers (`chunks_inverted = false`).
      return ScanChunkedSpan(buf, off, /*chunks_inverted=*/(asc_sign == 0x03));
    }

    case JsonbKind::BOOL:
      if (*off >= buf.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Corrupt DESC JSONB key: truncated boolean");
      }
      ++(*off);
      return Status::Ok();

    case JsonbKind::ARRAY: {
      uint32_t count = 0;
      if (Status st = read_inverted_be32(&count); !st.ok()) {
        return st;
      }
      for (uint32_t i = 0; i < count; ++i) {
        if (Status st = ScanInvertedNodeSpan(buf, off, depth + 1); !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    case JsonbKind::OBJECT: {
      uint32_t count = 0;
      if (Status st = read_inverted_be32(&count); !st.ok()) {
        return st;
      }
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t klen = 0;
        if (Status st = read_inverted_be32(&klen); !st.ok()) {
          return st;
        }
        if (*off + klen > buf.size()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Corrupt DESC JSONB key: truncated object key");
        }
        *off += klen;
        if (Status st = ScanInvertedNodeSpan(buf, off, depth + 1); !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Corrupt DESC JSONB key: unknown kind tag");
}

// Helper for PostgreSQL `jsonb_contains` distinguishing top-level vs nested
// context (`'[1, "a"]' @> '1'` is true at top level, while `'{"a":[1]}' @>
// '{"a":1}'` and `'[[1]]' @> '1'` are false).
bool JsonbContainsImpl(const JsonbNode& lhs, const JsonbNode& rhs,
                       bool top_level) noexcept {
  if (lhs.kind == JsonbKind::ARRAY && rhs.kind != JsonbKind::ARRAY) {
    // PostgreSQL top-level array contains primitive scalar directly; inside
    // nested containers or for object/array RHS, exact container type must
    // match.
    if (!top_level || rhs.kind == JsonbKind::OBJECT) {
      return false;
    }
    for (const JsonbNode& elem : lhs.array_elems) {
      if (CompareJsonbNodes(elem, rhs) == 0) {
        return true;
      }
    }
    return false;
  }

  if (lhs.kind != rhs.kind) {
    return false;
  }

  switch (lhs.kind) {
    case JsonbKind::NULL_VAL:
      return true;
    case JsonbKind::BOOL:
      return lhs.bool_val == rhs.bool_val;
    case JsonbKind::STRING:
      return lhs.str_val == rhs.str_val;
    case JsonbKind::NUMBER:
      return CompareJsonbNumber(lhs.num_val, rhs.num_val) == 0;

    case JsonbKind::ARRAY:
      // Every element in `rhs` must be contained by at least one element in
      // `lhs`. Note: nested arrays match elements recursively with
      // `top_level = false`!
      for (const JsonbNode& r_elem : rhs.array_elems) {
        bool matched = false;
        for (const JsonbNode& l_elem : lhs.array_elems) {
          if (JsonbContainsImpl(l_elem, r_elem, /*top_level=*/false)) {
            matched = true;
            break;
          }
        }
        if (!matched) {
          return false;
        }
      }
      return true;

    case JsonbKind::OBJECT:
      for (const auto& [rk, rv] : rhs.object_entries) {
        const JsonbNode* lv = JsonbGetField(lhs, rk);
        if (lv == nullptr ||
            !JsonbContainsImpl(*lv, rv, /*top_level=*/false)) {
          return false;
        }
      }
      return true;
  }

  return false;
}

bool ParseSignedIndex(std::string_view sv, int64_t* out) noexcept {
  if (sv.empty()) {
    return false;
  }
  int64_t val = 0;
  auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
  if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
    return false;
  }
  *out = val;
  return true;
}

// Recursive helper for `JsonbDeletePath`.
JsonbNode DeletePathRecursive(const JsonbNode& cur,
                              const std::vector<std::string>& path,
                              size_t depth) {
  if (depth >= path.size()) {
    return cur;
  }

  const std::string& step = path[depth];
  const bool is_leaf = (depth + 1 == path.size());

  if (cur.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> entries;
    entries.reserve(cur.object_entries.size());
    for (const auto& [k, v] : cur.object_entries) {
      if (k == step) {
        if (!is_leaf) {
          entries.emplace_back(k, DeletePathRecursive(v, path, depth + 1));
        }
      } else {
        entries.emplace_back(k, v);
      }
    }
    return JsonbNode::MakeObject(std::move(entries));
  }

  if (cur.kind == JsonbKind::ARRAY) {
    int64_t idx = 0;
    if (!ParseSignedIndex(step, &idx)) {
      return cur;
    }
    const int64_t n = static_cast<int64_t>(cur.array_elems.size());
    if (idx < 0) {
      idx += n;
    }
    if (idx < 0 || idx >= n) {
      return cur;
    }

    std::vector<JsonbNode> elems;
    elems.reserve(cur.array_elems.size());
    for (int64_t i = 0; i < n; ++i) {
      if (i == idx) {
        if (!is_leaf) {
          elems.push_back(
              DeletePathRecursive(cur.array_elems[static_cast<size_t>(i)], path,
                                  depth + 1));
        }
      } else {
        elems.push_back(cur.array_elems[static_cast<size_t>(i)]);
      }
    }
    return JsonbNode::MakeArray(std::move(elems));
  }

  return cur;
}

// Recursive helper for `JsonbSet`.
JsonbNode SetPathRecursive(const JsonbNode& cur,
                           const std::vector<std::string>& path, size_t depth,
                           const JsonbNode& new_val, bool create_if_missing) {
  if (depth >= path.size()) {
    return new_val;
  }

  const std::string& step = path[depth];
  const bool is_leaf = (depth + 1 == path.size());

  if (cur.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> entries;
    entries.reserve(cur.object_entries.size() + 1);
    bool found = false;
    for (const auto& [k, v] : cur.object_entries) {
      if (k == step) {
        found = true;
        if (is_leaf) {
          entries.emplace_back(k, new_val);
        } else {
          entries.emplace_back(
              k, SetPathRecursive(v, path, depth + 1, new_val,
                                  create_if_missing));
        }
      } else {
        entries.emplace_back(k, v);
      }
    }
    if (!found && is_leaf && create_if_missing) {
      entries.emplace_back(step, new_val);
    }
    return JsonbNode::MakeObject(std::move(entries));
  }

  if (cur.kind == JsonbKind::ARRAY) {
    int64_t idx = 0;
    if (!ParseSignedIndex(step, &idx)) {
      return cur;
    }
    const int64_t n = static_cast<int64_t>(cur.array_elems.size());
    int64_t target_idx = idx;
    if (target_idx < 0) {
      target_idx += n;
    }

    if (target_idx >= 0 && target_idx < n) {
      std::vector<JsonbNode> elems = cur.array_elems;
      if (is_leaf) {
        elems[static_cast<size_t>(target_idx)] = new_val;
      } else {
        elems[static_cast<size_t>(target_idx)] = SetPathRecursive(
            elems[static_cast<size_t>(target_idx)], path, depth + 1, new_val,
            create_if_missing);
      }
      return JsonbNode::MakeArray(std::move(elems));
    }

    if (is_leaf && create_if_missing) {
      std::vector<JsonbNode> elems = cur.array_elems;
      if (idx >= n) {
        elems.push_back(new_val);
      } else if (target_idx < 0) {
        elems.insert(elems.begin(), new_val);
      }
      return JsonbNode::MakeArray(std::move(elems));
    }
    return cur;
  }

  return cur;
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
    // Keep last occurrence per key by tagging original insertion index.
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
      // Put later insertion index FIRST so dedup retains the last value.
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

  // Split into integer digits, fractional digits, and optional base-10 exponent.
  const size_t int_start = pos;
  while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
    ++pos;
  }
  const std::string_view int_part = raw.substr(int_start, pos - int_start);

  std::string_view frac_part;
  if (pos < raw.size() && raw[pos] == '.') {
    ++pos;
    const size_t frac_start = pos;
    while (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
      ++pos;
    }
    frac_part = raw.substr(frac_start, pos - frac_start);
  }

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
      if (exp_val <= kMaxAbsJsonbExponent) {
        exp_val = exp_val * 10 + (ch - '0');
      }
    }
    if (exp_neg) {
      exp_val = -exp_val;
    }
    pos = raw.size();
  }

  if (pos != raw.size() || int_part.empty()) {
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
    // Normalize `0`, `-0`, `-0.0` to positive zero. Preserve fractional display
    // (e.g. `0.0`) unless negative zero (PostgreSQL displays `-0.0` as `0.0` or
    // `0`; keeping `"0"` for `-0` avoids `-0` confusion).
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

  const int64_t shift =
      static_cast<int64_t>(int_part.size()) - static_cast<int64_t>(first_nz) - 1;
  const int64_t norm_exp = exp_val + shift;
  if (norm_exp > kMaxAbsJsonbExponent || norm_exp < -kMaxAbsJsonbExponent) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonb numeric exponent out of range");
  }

  out.raw = std::string(raw);
  out.neg = neg;
  out.exp10 = static_cast<int32_t>(norm_exp);
  out.sig_digits = digits.substr(first_nz, last_nz - first_nz);
  return out;
}

int CompareJsonbNumber(const JsonbNumber& a, const JsonbNumber& b) noexcept {
  const bool a_zero = a.sig_digits.empty();
  const bool b_zero = b.sig_digits.empty();
  if (a_zero && b_zero) {
    return 0;
  }
  if (a_zero) {
    return b.neg ? 1 : -1;
  }
  if (b_zero) {
    return a.neg ? -1 : 1;
  }
  if (a.neg != b.neg) {
    return a.neg ? -1 : 1;
  }

  int mag_cmp = 0;
  if (a.exp10 != b.exp10) {
    mag_cmp = (a.exp10 < b.exp10) ? -1 : 1;
  } else {
    mag_cmp = (a.sig_digits < b.sig_digits)
                  ? -1
                  : ((a.sig_digits > b.sig_digits) ? 1 : 0);
  }
  return a.neg ? -mag_cmp : mag_cmp;
}

Result<JsonbNode> ParseJsonb(std::string_view text) {
  JsonbParser parser(text);
  return parser.ParseDocument();
}

std::string SerializeJsonb(const JsonbNode& node) {
  std::string out;
  SerializeNode(node, &out);
  return out;
}

std::string FormatJsonbPretty(const JsonbNode& node) {
  std::string out;
  FormatPrettyNode(node, /*indent=*/0, &out);
  return out;
}

Result<std::string> CanonicalizeJsonb(std::string_view text) {
  auto node = ParseJsonb(text);
  if (!node.ok()) {
    return node.status();
  }
  return SerializeJsonb(node.value());
}

int CompareJsonbNodes(const JsonbNode& a, const JsonbNode& b) noexcept {
  if (a.kind != b.kind) {
    return (static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind)) ? -1
                                                                         : 1;
  }

  switch (a.kind) {
    case JsonbKind::NULL_VAL:
      return 0;

    case JsonbKind::STRING:
      return (a.str_val < b.str_val) ? -1 : ((a.str_val > b.str_val) ? 1 : 0);

    case JsonbKind::NUMBER:
      return CompareJsonbNumber(a.num_val, b.num_val);

    case JsonbKind::BOOL:
      return (a.bool_val == b.bool_val) ? 0 : (a.bool_val ? 1 : -1);

    case JsonbKind::ARRAY:
      if (a.array_elems.size() != b.array_elems.size()) {
        return (a.array_elems.size() < b.array_elems.size()) ? -1 : 1;
      }
      for (size_t i = 0; i < a.array_elems.size(); ++i) {
        const int cmp = CompareJsonbNodes(a.array_elems[i], b.array_elems[i]);
        if (cmp != 0) {
          return cmp;
        }
      }
      return 0;

    case JsonbKind::OBJECT:
      if (a.object_entries.size() != b.object_entries.size()) {
        return (a.object_entries.size() < b.object_entries.size()) ? -1 : 1;
      }
      for (size_t i = 0; i < a.object_entries.size(); ++i) {
        const std::string& ka = a.object_entries[i].first;
        const std::string& kb = b.object_entries[i].first;
        if (PgJsonbKeyLess(ka, kb)) {
          return -1;
        }
        if (PgJsonbKeyLess(kb, ka)) {
          return 1;
        }
        const int vcmp = CompareJsonbNodes(a.object_entries[i].second,
                                           b.object_entries[i].second);
        if (vcmp != 0) {
          return vcmp;
        }
      }
      return 0;
  }

  return 0;
}

int CompareJsonbText(std::string_view canonical_a,
                     std::string_view canonical_b) {
  auto na = ParseJsonb(canonical_a);
  auto nb = ParseJsonb(canonical_b);
  assert(na.ok() && nb.ok() && "JSONB value must hold valid canonical JSON");
  if (!na.ok() || !nb.ok()) {
    return (canonical_a < canonical_b) ? -1
                                       : ((canonical_a > canonical_b) ? 1 : 0);
  }
  return CompareJsonbNodes(na.value(), nb.value());
}

void EncodeJsonbAsc(std::string_view canonical_jsonb, std::string* out) {
  auto parsed = ParseJsonb(canonical_jsonb);
  assert(parsed.ok() && "EncodeJsonbAsc requires valid canonical JSONB");
  if (!parsed.ok()) {
    EncodeNodeAsc(JsonbNode::MakeNull(), out);
    return;
  }
  EncodeNodeAsc(parsed.value(), out);
}

Result<std::string> DecodeJsonbAsc(std::string_view* cursor) {
  auto node = DecodeNodeAsc(cursor, /*depth=*/0);
  if (!node.ok()) {
    return node.status();
  }
  return SerializeJsonb(node.value());
}

Result<size_t> ScanInvertedJsonbPayloadSpan(
    std::string_view inverted_payload) {
  size_t off = 0;
  if (Status st = ScanInvertedNodeSpan(inverted_payload, &off, /*depth=*/0);
      !st.ok()) {
    return st;
  }
  return off;
}

std::string_view JsonbTypeOf(const JsonbNode& node) noexcept {
  switch (node.kind) {
    case JsonbKind::NULL_VAL:
      return "null";
    case JsonbKind::STRING:
      return "string";
    case JsonbKind::NUMBER:
      return "number";
    case JsonbKind::BOOL:
      return "boolean";
    case JsonbKind::ARRAY:
      return "array";
    case JsonbKind::OBJECT:
      return "object";
  }
  return "null";
}

std::optional<std::string> JsonbNodeToText(const JsonbNode& node) {
  if (node.kind == JsonbKind::NULL_VAL) {
    return std::nullopt;
  }
  if (node.kind == JsonbKind::STRING) {
    return node.str_val;
  }
  return SerializeJsonb(node);
}

const JsonbNode* JsonbGetField(const JsonbNode& node,
                               std::string_view key) noexcept {
  if (node.kind != JsonbKind::OBJECT) {
    return nullptr;
  }
  // `object_entries` is sorted in PG `(len, lex)` key order -> binary search.
  auto it = std::lower_bound(
      node.object_entries.begin(), node.object_entries.end(), key,
      [](const JsonbNode::ObjectEntry& e, std::string_view k) {
        return PgJsonbKeyLess(e.first, k);
      });
  if (it != node.object_entries.end() && it->first == key) {
    return &it->second;
  }
  return nullptr;
}

const JsonbNode* JsonbGetIndex(const JsonbNode& node, int64_t idx) noexcept {
  if (node.kind != JsonbKind::ARRAY) {
    return nullptr;
  }
  const int64_t n = static_cast<int64_t>(node.array_elems.size());
  if (idx < 0) {
    idx += n;
  }
  if (idx < 0 || idx >= n) {
    return nullptr;
  }
  return &node.array_elems[static_cast<size_t>(idx)];
}

const JsonbNode* JsonbExtractPath(
    const JsonbNode& node, const std::vector<std::string>& path) noexcept {
  const JsonbNode* cur = &node;
  for (const std::string& step : path) {
    if (cur->kind == JsonbKind::OBJECT) {
      cur = JsonbGetField(*cur, step);
    } else if (cur->kind == JsonbKind::ARRAY) {
      int64_t idx = 0;
      if (!ParseSignedIndex(step, &idx)) {
        return nullptr;
      }
      cur = JsonbGetIndex(*cur, idx);
    } else {
      return nullptr;
    }
    if (cur == nullptr) {
      return nullptr;
    }
  }
  return cur;
}

bool JsonbContains(const JsonbNode& lhs, const JsonbNode& rhs) noexcept {
  return JsonbContainsImpl(lhs, rhs, /*top_level=*/true);
}

bool JsonbExists(const JsonbNode& node, std::string_view key) noexcept {
  if (node.kind == JsonbKind::OBJECT) {
    return JsonbGetField(node, key) != nullptr;
  }
  if (node.kind == JsonbKind::ARRAY) {
    for (const JsonbNode& elem : node.array_elems) {
      if (elem.kind == JsonbKind::STRING && elem.str_val == key) {
        return true;
      }
    }
    return false;
  }
  if (node.kind == JsonbKind::STRING) {
    return node.str_val == key;
  }
  return false;
}

JsonbNode JsonbConcat(const JsonbNode& lhs, const JsonbNode& rhs) {
  // 1. Object || Object: shallow merge (RHS overwrites matching keys in LHS).
  if (lhs.kind == JsonbKind::OBJECT && rhs.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> merged;
    merged.reserve(lhs.object_entries.size() + rhs.object_entries.size());
    for (const auto& e : lhs.object_entries) {
      merged.push_back(e);
    }
    for (const auto& e : rhs.object_entries) {
      merged.push_back(e);
    }
    return JsonbNode::MakeObject(std::move(merged));
  }

  // 2. Array || Array: concatenate elements.
  if (lhs.kind == JsonbKind::ARRAY && rhs.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems;
    elems.reserve(lhs.array_elems.size() + rhs.array_elems.size());
    elems.insert(elems.end(), lhs.array_elems.begin(), lhs.array_elems.end());
    elems.insert(elems.end(), rhs.array_elems.begin(), rhs.array_elems.end());
    return JsonbNode::MakeArray(std::move(elems));
  }

  // 3. Array || non-Array: append element to array.
  if (lhs.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems = lhs.array_elems;
    elems.push_back(rhs);
    return JsonbNode::MakeArray(std::move(elems));
  }

  // 4. non-Array || Array: prepend element to array.
  if (rhs.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems;
    elems.reserve(rhs.array_elems.size() + 1);
    elems.push_back(lhs);
    elems.insert(elems.end(), rhs.array_elems.begin(), rhs.array_elems.end());
    return JsonbNode::MakeArray(std::move(elems));
  }

  // 5. Two non-container scalars (or object + scalar): 2-element array per PG.
  std::vector<JsonbNode> elems;
  elems.reserve(2);
  elems.push_back(lhs);
  elems.push_back(rhs);
  return JsonbNode::MakeArray(std::move(elems));
}

JsonbNode JsonbDeleteKey(const JsonbNode& node, std::string_view key) {
  if (node.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> entries;
    entries.reserve(node.object_entries.size());
    for (const auto& [k, v] : node.object_entries) {
      if (k != key) {
        entries.emplace_back(k, v);
      }
    }
    return JsonbNode::MakeObject(std::move(entries));
  }

  if (node.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems;
    elems.reserve(node.array_elems.size());
    for (const JsonbNode& e : node.array_elems) {
      if (!(e.kind == JsonbKind::STRING && e.str_val == key)) {
        elems.push_back(e);
      }
    }
    return JsonbNode::MakeArray(std::move(elems));
  }

  return node;
}

Result<JsonbNode> JsonbDeleteIndex(const JsonbNode& node, int64_t idx) {
  if (node.kind != JsonbKind::ARRAY) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot delete from non-array jsonb by integer index");
  }

  const int64_t n = static_cast<int64_t>(node.array_elems.size());
  if (idx < 0) {
    idx += n;
  }
  if (idx < 0 || idx >= n) {
    return node;
  }

  std::vector<JsonbNode> elems;
  elems.reserve(node.array_elems.size() - 1);
  for (int64_t i = 0; i < n; ++i) {
    if (i != idx) {
      elems.push_back(node.array_elems[static_cast<size_t>(i)]);
    }
  }
  return JsonbNode::MakeArray(std::move(elems));
}

JsonbNode JsonbDeletePath(const JsonbNode& node,
                          const std::vector<std::string>& path) {
  if (path.empty()) {
    return node;
  }
  return DeletePathRecursive(node, path, /*depth=*/0);
}

JsonbNode JsonbSet(const JsonbNode& target,
                   const std::vector<std::string>& path,
                   const JsonbNode& new_val, bool create_if_missing) {
  if (path.empty()) {
    return target;
  }
  return SetPathRecursive(target, path, /*depth=*/0, new_val,
                          create_if_missing);
}

JsonbNode JsonbStripNulls(const JsonbNode& node) {
  if (node.kind == JsonbKind::OBJECT) {
    std::vector<JsonbNode::ObjectEntry> entries;
    entries.reserve(node.object_entries.size());
    for (const auto& [k, v] : node.object_entries) {
      if (v.kind != JsonbKind::NULL_VAL) {
        entries.emplace_back(k, JsonbStripNulls(v));
      }
    }
    return JsonbNode::MakeObject(std::move(entries));
  }
  if (node.kind == JsonbKind::ARRAY) {
    std::vector<JsonbNode> elems;
    elems.reserve(node.array_elems.size());
    for (const JsonbNode& e : node.array_elems) {
      elems.push_back(JsonbStripNulls(e));
    }
    return JsonbNode::MakeArray(std::move(elems));
  }
  return node;
}

Result<JsonbNode> ValueToJsonbNode(const Value& val) {
  if (val.IsNull()) {
    return JsonbNode::MakeNull();
  }

  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      return JsonbNode::MakeBool(val.GetBool());

    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::NUMERIC: {
      auto num = ParseJsonbNumber(val.ToPgText());
      if (!num.ok()) {
        return num.status();
      }
      return JsonbNode::MakeNumber(std::move(num).value());
    }

    case TypeId::FLOAT8: {
      const double d = val.GetFloat8();
      if (!std::isfinite(d)) {
        // PostgreSQL `to_jsonb('NaN'::float8)` returns JSON string `"NaN"` /
        // `"Infinity"` / `"-Infinity"` because RFC 8259 has no NaN/Inf number.
        return JsonbNode::MakeString(val.ToPgText());
      }
      auto num = ParseJsonbNumber(val.ToPgText());
      if (!num.ok()) {
        return num.status();
      }
      return JsonbNode::MakeNumber(std::move(num).value());
    }

    case TypeId::TEXT: {
      const std::string& s = val.GetText();
      if (s.find('\0') != std::string::npos) {
        return Status::Error(
            SqlState::UNTRANSLATABLE_CHARACTER,
            "unsupported Unicode escape sequence: \\u0000 cannot be converted "
            "to jsonb");
      }
      return JsonbNode::MakeString(s);
    }

    case TypeId::JSONB:
      return ParseJsonb(val.GetJsonb());

    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
      return JsonbNode::MakeString(val.ToPgText());

    case TypeId::ARRAY: {
      const auto& elems = val.GetArray();
      std::vector<JsonbNode> items;
      items.reserve(elems.size());
      for (const Value& e : elems) {
        auto child = ValueToJsonbNode(e);
        if (!child.ok()) {
          return child.status();
        }
        items.push_back(std::move(child).value());
      }
      return JsonbNode::MakeArray(std::move(items));
    }

    case TypeId::STRUCT: {
      const auto& fields = val.GetStruct();
      const auto& defs = val.Type().StructFields();
      std::vector<std::pair<std::string, JsonbNode>> members;
      members.reserve(fields.size());
      for (size_t i = 0; i < fields.size(); ++i) {
        std::string key =
            (i < defs.size() && !defs[i].name.empty())
                ? defs[i].name
                : ("f" + std::to_string(i + 1));
        auto child = ValueToJsonbNode(fields[i]);
        if (!child.ok()) {
          return child.status();
        }
        members.emplace_back(std::move(key), std::move(child).value());
      }
      return JsonbNode::MakeObject(std::move(members));
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return JsonbNode::MakeNull();
  }

  return JsonbNode::MakeNull();
}

}  // namespace rocksql::jsonb
