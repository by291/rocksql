// =============================================================================
// common/types/vector_codec.cpp — `VECTOR(dim)` Text & Binary Packing Codec
// =============================================================================

#include "common/types/vector_codec.hpp"

#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/types/type.hpp"

namespace rocksql::vector_codec {
namespace {

void SkipAsciiSpace(std::string_view sv, size_t* pos) noexcept {
  while (*pos < sv.size() &&
         std::isspace(static_cast<unsigned char>(sv[*pos])) != 0) {
    ++(*pos);
  }
}

void AppendFloatLe(float val, std::string* out) {
  // Normalize `-0.0f` to `+0.0f` so equality, hashing, and formatting are
  // canonical across platforms.
  if (val == 0.0f) {
    val = 0.0f;
  }
  const uint32_t bits = std::bit_cast<uint32_t>(val);
  binary_codec::AppendU32Le(out, bits);
}

[[nodiscard]] Result<float> ParseOneFloat(std::string_view token) {
  if (token.empty()) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type vector: empty element");
  }

  // Use `strtod` via a small stack buffer for complete portability across
  // libc++/libstdc++ (Apple Clang's `std::from_chars` for float is recent,
  // while `strtod` cleanly detects overflow/NaN/Inf consistently).
  std::string tmp(token);
  char* end_ptr = nullptr;
  errno = 0;
  const double parsed = std::strtod(tmp.c_str(), &end_ptr);
  if (end_ptr != tmp.c_str() + tmp.size()) {
    return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                          "invalid input syntax for type vector: \"{}\"",
                          token);
  }

  if (std::isnan(parsed)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "NaN not allowed in vector");
  }
  if (std::isinf(parsed)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "infinite value not allowed in vector");
  }
  if (errno == ERANGE && parsed != 0.0) {
    return Status::Errorf(SqlState::NUMERIC_OUT_OF_RANGE,
                          "value \"{}\" is out of range for type vector",
                          token);
  }

  const float f = static_cast<float>(parsed);
  if (!std::isfinite(f)) {
    return Status::Errorf(SqlState::NUMERIC_OUT_OF_RANGE,
                          "value \"{}\" is out of range for type vector",
                          token);
  }

  return f;
}

}  // namespace

float ReadFloatAt(std::string_view raw_bytes, size_t index) noexcept {
  const uint32_t bits =
      binary_codec::DecodeU32Le(raw_bytes.data() + index * sizeof(float));
  return std::bit_cast<float>(bits);
}

Status ValidateVectorBytes(std::string_view raw_bytes, uint16_t expected_dim) {
  if (raw_bytes.empty() || (raw_bytes.size() % sizeof(float)) != 0) {
    return Status::Error(SqlState::DATA_EXCEPTION,
                         "vector must have at least 1 dimension");
  }

  const size_t dim = raw_bytes.size() / sizeof(float);
  if (dim > LogicalType::kMaxVectorDim) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "vector cannot have more than {} dimensions",
                          LogicalType::kMaxVectorDim);
  }
  if (expected_dim > 0 && dim != static_cast<size_t>(expected_dim)) {
    return Status::Errorf(SqlState::DATA_EXCEPTION,
                          "expected {} dimensions, not {}", expected_dim, dim);
  }

  for (size_t i = 0; i < dim; ++i) {
    const float v = ReadFloatAt(raw_bytes, i);
    if (std::isnan(v)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "NaN not allowed in vector");
    }
    if (!std::isfinite(v)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "infinite value not allowed in vector");
    }
  }

  return Status::Ok();
}

Result<std::string> EncodeFloats(std::span<const float> elems,
                                 uint16_t expected_dim) {
  if (elems.empty()) {
    return Status::Error(SqlState::DATA_EXCEPTION,
                         "vector must have at least 1 dimension");
  }
  if (elems.size() > LogicalType::kMaxVectorDim) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "vector cannot have more than {} dimensions",
                          LogicalType::kMaxVectorDim);
  }
  if (expected_dim > 0 && elems.size() != static_cast<size_t>(expected_dim)) {
    return Status::Errorf(SqlState::DATA_EXCEPTION,
                          "expected {} dimensions, not {}", expected_dim,
                          elems.size());
  }

  std::string out;
  out.reserve(elems.size() * sizeof(float));

  for (float v : elems) {
    if (std::isnan(v)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "NaN not allowed in vector");
    }
    if (!std::isfinite(v)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "infinite value not allowed in vector");
    }
    AppendFloatLe(v, &out);
  }

  return out;
}

Result<std::string> ParseVectorText(std::string_view text,
                                    uint16_t expected_dim) {
  size_t pos = 0;
  SkipAsciiSpace(text, &pos);

  if (pos >= text.size() || text[pos] != '[') {
    return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                          "vector must start with \"[\": \"{}\"", text);
  }
  ++pos;

  SkipAsciiSpace(text, &pos);
  if (pos < text.size() && text[pos] == ']') {
    return Status::Error(SqlState::DATA_EXCEPTION,
                         "vector must have at least 1 dimension");
  }

  std::vector<float> elems;
  if (expected_dim > 0) {
    elems.reserve(expected_dim);
  }

  while (true) {
    SkipAsciiSpace(text, &pos);
    const size_t tok_start = pos;
    while (pos < text.size() && text[pos] != ',' && text[pos] != ']' &&
           std::isspace(static_cast<unsigned char>(text[pos])) == 0) {
      ++pos;
    }

    auto val_res = ParseOneFloat(text.substr(tok_start, pos - tok_start));
    if (!val_res.ok()) {
      return val_res.status();
    }

    if (elems.size() >= LogicalType::kMaxVectorDim) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "vector cannot have more than {} dimensions",
                            LogicalType::kMaxVectorDim);
    }
    elems.push_back(val_res.value());

    SkipAsciiSpace(text, &pos);
    if (pos >= text.size()) {
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "vector must end with \"]\": \"{}\"", text);
    }
    if (text[pos] == ']') {
      ++pos;
      break;
    }
    if (text[pos] != ',') {
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "invalid input syntax for type vector: \"{}\"",
                            text);
    }
    ++pos;
  }

  SkipAsciiSpace(text, &pos);
  if (pos != text.size()) {
    return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                          "malformed vector literal: \"{}\"", text);
  }

  return EncodeFloats(elems, expected_dim);
}

std::string FormatVectorText(std::string_view raw_bytes) {
  const size_t dim = VectorDim(raw_bytes);
  std::string out;
  out.reserve(dim * 10u + 2u);
  out.push_back('[');

  char buf[32];
  for (size_t i = 0; i < dim; ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    float v = ReadFloatAt(raw_bytes, i);
    if (v == 0.0f) {
      v = 0.0f;
    }
    // Shortest round-trip decimal representation matches `pgvector`'s
    // `float4out` output (`1.5`, `-2`, `0.25`, etc.).
    auto [ptr, ec] =
        std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general);
    if (ec == std::errc{}) {
      out.append(buf, static_cast<size_t>(ptr - buf));
    } else {
      out += std::to_string(v);
    }
  }

  out.push_back(']');
  return out;
}

int CompareVectorBytes(std::string_view a, std::string_view b) noexcept {
  const size_t dim_a = VectorDim(a);
  const size_t dim_b = VectorDim(b);
  const size_t common = (dim_a < dim_b) ? dim_a : dim_b;

  for (size_t i = 0; i < common; ++i) {
    const float fa = ReadFloatAt(a, i);
    const float fb = ReadFloatAt(b, i);
    if (fa < fb) {
      return -1;
    }
    if (fa > fb) {
      return 1;
    }
  }

  if (dim_a < dim_b) {
    return -1;
  }
  if (dim_a > dim_b) {
    return 1;
  }
  return 0;
}

}  // namespace rocksql::vector_codec
