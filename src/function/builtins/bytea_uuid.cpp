// =============================================================================
// function/builtins/bytea_uuid.cpp — Regex, Bytea Codec & UUID Functions
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for:
//   - `regexp_replace(str, pattern, replacement [, flags])` (Google `RE2`)
//   - `get_byte(bytea, int)`, `set_byte(bytea, int, int)`
//   - `encode(bytea, fmt)`, `decode(text, fmt)` (`hex`, `base64`, `escape`)
//   - `gen_random_uuid()` (RFC 4122 Version 4)
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Shared Bytea Argument Validation
// -----------------------------------------------------------------------------

Result<BoundArgAction> CheckByteaArg(std::string_view func_name,
                                     const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::BYTEA) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL ||
      (arg.type.id == TypeId::TEXT && arg.is_string_literal)) {
    return BoundArgAction::Cast(LogicalType{TypeId::BYTEA});
  }

  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {}({}) does not exist", func_name,
                        arg.type.Name());
}

LogicalType HintByteaAndInts(size_t arg_idx, size_t /*total_args*/,
                             const std::vector<BoundArgInfo>& /*bound*/,
                             const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::BYTEA}
                        : LogicalType{TypeId::INT4};
}

LogicalType HintByteaAndText(size_t arg_idx, size_t /*total_args*/,
                             const std::vector<BoundArgInfo>& /*bound*/,
                             const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0) ? LogicalType{TypeId::BYTEA}
                        : LogicalType{TypeId::TEXT};
}

// -----------------------------------------------------------------------------
// 1. REGEXP_REPLACE(str, pattern, replacement [, flags])
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveRegexpReplace(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 3 || input.args.size() > 4) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function regexp_replace expects 3 or 4 arguments, got {}",
        input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (const BoundArgInfo& arg : input.args) {
    auto res = CheckTextArg(input.func_name, arg);
    if (!res.ok()) {
      return res.status();
    }
    actions.push_back(std::move(res.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

// Parses PostgreSQL `regexp_replace` option flags (`'g'`, `'i'`, `'c'` with
// last-wins semantics for `'i'`/`'c'`). Invalid flags return SQLSTATE `22023`.
Status ParseRegexpReplaceFlags(std::string_view flags, bool* out_global,
                               bool* out_icase) {
  bool global = false;
  bool icase = false;
  for (char f : flags) {
    if (f == 'g') {
      global = true;
    } else if (f == 'i') {
      icase = true;
    } else if (f == 'c') {
      icase = false;
    } else {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "invalid regular expression option: \"{}\"", f);
    }
  }
  *out_global = global;
  *out_icase = icase;
  return Status::Ok();
}

Status EvalRegexpReplaceVec(const LogicalType& /*return_type*/,
                            const std::vector<Vector>& arg_vecs, bool all_const,
                            size_t count, Vector* out,
                            const FunctionContext* /*ctx*/) {
  if (count == 0) {
    out->Reset(0);
    return Status::Ok();
  }

  auto row_has_null = [&](size_t idx) noexcept -> bool {
    for (const Vector& v : arg_vecs) {
      if (v.IsNull(idx)) {
        return true;
      }
    }
    return false;
  };

  if (all_const) {
    if (row_has_null(0)) {
      out->SetConstant(Value::Null(out->type()));
      return Status::Ok();
    }
    bool global = false;
    bool icase = false;
    const std::string_view flags =
        (arg_vecs.size() >= 4) ? arg_vecs[3].GetText(0) : std::string_view{};
    if (Status st = ParseRegexpReplaceFlags(flags, &global, &icase); !st.ok()) {
      return st;
    }
    auto compiled =
        text_utils::CompiledPosixRegex::Compile(arg_vecs[1].GetText(0), icase);
    if (!compiled.ok()) {
      return compiled.status();
    }
    out->SetConstant(Value::MakeText(compiled.value().Replace(
        arg_vecs[0].GetText(0), arg_vecs[2].GetText(0), global)));
    return Status::Ok();
  }

  out->Reset(count);
  const bool pat_and_flags_const =
      (arg_vecs[1].vector_type() == VectorType::CONSTANT) &&
      (arg_vecs.size() < 4 ||
       arg_vecs[3].vector_type() == VectorType::CONSTANT);

  bool cached_global = false;
  text_utils::CompiledPosixRegex cached_re;

  for (size_t i = 0; i < count; ++i) {
    if (row_has_null(i)) {
      out->SetNull(i);
      continue;
    }

    if (pat_and_flags_const) {
      if (!cached_re.valid()) {
        bool icase = false;
        const std::string_view flags = (arg_vecs.size() >= 4)
                                           ? arg_vecs[3].GetText(0)
                                           : std::string_view{};
        if (Status st = ParseRegexpReplaceFlags(flags, &cached_global, &icase);
            !st.ok()) {
          return st;
        }
        auto compiled = text_utils::CompiledPosixRegex::Compile(
            arg_vecs[1].GetText(0), icase);
        if (!compiled.ok()) {
          return compiled.status();
        }
        cached_re = std::move(compiled.value());
      }
      out->SetText(i, cached_re.Replace(arg_vecs[0].GetText(i),
                                        arg_vecs[2].GetText(i), cached_global));
    } else {
      bool global = false;
      bool icase = false;
      const std::string_view flags =
          (arg_vecs.size() >= 4) ? arg_vecs[3].GetText(i) : std::string_view{};
      if (Status st = ParseRegexpReplaceFlags(flags, &global, &icase);
          !st.ok()) {
        return st;
      }
      auto compiled = text_utils::CompiledPosixRegex::Compile(
          arg_vecs[1].GetText(i), icase);
      if (!compiled.ok()) {
        return compiled.status();
      }
      out->SetText(i, compiled.value().Replace(arg_vecs[0].GetText(i),
                                               arg_vecs[2].GetText(i), global));
    }
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. GET_BYTE & SET_BYTE
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveGetByte(const ScalarFunction& /*self*/,
                                          const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function get_byte expects 2 arguments, got {}",
                          input.args.size());
  }

  auto data_res = CheckByteaArg(input.func_name, input.args[0]);
  if (!data_res.ok()) {
    return data_res.status();
  }
  auto off_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!off_res.ok()) {
    return off_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT4},
      .arg_actions = {std::move(data_res.value()), std::move(off_res.value())},
  };
}

Status EvalGetByteRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view bytes = arg_vecs[0].GetBytea(in_idx);
  const int32_t off = arg_vecs[1].GetInt4(in_idx);
  if (off < 0 || static_cast<size_t>(off) >= bytes.size()) {
    return Status::Errorf(SqlState::ARRAY_SUBSCRIPT_ERROR,
                          "index {} out of valid range, 0..{}", off,
                          static_cast<int64_t>(bytes.size()) - 1);
  }

  dst->SetInt4(out_idx,
               static_cast<int32_t>(static_cast<unsigned char>(bytes[off])));
  return Status::Ok();
}

Result<FunctionBindResult> ResolveSetByte(const ScalarFunction& /*self*/,
                                          const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function set_byte expects 3 arguments, got {}",
                          input.args.size());
  }

  auto data_res = CheckByteaArg(input.func_name, input.args[0]);
  if (!data_res.ok()) {
    return data_res.status();
  }
  auto off_res =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!off_res.ok()) {
    return off_res.status();
  }
  auto val_res =
      CheckIntArg(input.func_name, input.args[2], LogicalType{TypeId::INT4});
  if (!val_res.ok()) {
    return val_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BYTEA},
      .arg_actions = {std::move(data_res.value()), std::move(off_res.value()),
                      std::move(val_res.value())},
  };
}

Status EvalSetByteRow(const LogicalType& /*return_type*/,
                      const std::vector<Vector>& arg_vecs, size_t in_idx,
                      Vector* dst, size_t out_idx,
                      const FunctionContext* /*ctx*/) {
  for (const Vector& v : arg_vecs) {
    if (v.IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
  }

  std::string bytes(arg_vecs[0].GetBytea(in_idx));
  const int32_t off = arg_vecs[1].GetInt4(in_idx);
  const int32_t val = arg_vecs[2].GetInt4(in_idx);

  if (off < 0 || static_cast<size_t>(off) >= bytes.size()) {
    return Status::Errorf(SqlState::ARRAY_SUBSCRIPT_ERROR,
                          "index {} out of valid range, 0..{}", off,
                          static_cast<int64_t>(bytes.size()) - 1);
  }

  bytes[static_cast<size_t>(off)] = static_cast<char>(val & 0xFF);
  dst->SetBytea(out_idx, bytes);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 3. ENCODE(bytea, fmt) & DECODE(text, fmt)
// -----------------------------------------------------------------------------

std::string EncodeHex(std::string_view bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (unsigned char b : bytes) {
    out.push_back(kHex[(b >> 4) & 0x0F]);
    out.push_back(kHex[b & 0x0F]);
  }
  return out;
}

Result<std::string> DecodeHex(std::string_view text) {
  auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
      return c - 'A' + 10;
    return -1;
  };

  std::string out;
  out.reserve(text.size() / 2);
  int hi = -1;
  for (char c : text) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      continue;
    }
    const int nibble = hex_val(c);
    if (nibble < 0) {
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "invalid hexadecimal digit: \"{}\"", c);
    }
    if (hi < 0) {
      hi = nibble;
    } else {
      out.push_back(static_cast<char>((hi << 4) | nibble));
      hi = -1;
    }
  }
  if (hi >= 0) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid hexadecimal data: odd number of digits");
  }
  return out;
}

std::string EncodeBase64(std::string_view bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + 2) / 3) * 4 + bytes.size() / 57);

  size_t line_len = 0;
  auto emit = [&](char c) {
    if (line_len == 76) {
      out.push_back('\n');
      line_len = 0;
    }
    out.push_back(c);
    ++line_len;
  };

  size_t i = 0;
  while (i + 3 <= bytes.size()) {
    const uint32_t v =
        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16) |
        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8) |
        static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 2]));
    emit(kAlphabet[(v >> 18) & 0x3F]);
    emit(kAlphabet[(v >> 12) & 0x3F]);
    emit(kAlphabet[(v >> 6) & 0x3F]);
    emit(kAlphabet[v & 0x3F]);
    i += 3;
  }

  const size_t rem = bytes.size() - i;
  if (rem == 1) {
    const uint32_t v =
        static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16;
    emit(kAlphabet[(v >> 18) & 0x3F]);
    emit(kAlphabet[(v >> 12) & 0x3F]);
    emit('=');
    emit('=');
  } else if (rem == 2) {
    const uint32_t v =
        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i])) << 16) |
        (static_cast<uint32_t>(static_cast<unsigned char>(bytes[i + 1])) << 8);
    emit(kAlphabet[(v >> 18) & 0x3F]);
    emit(kAlphabet[(v >> 12) & 0x3F]);
    emit(kAlphabet[(v >> 6) & 0x3F]);
    emit('=');
  }

  return out;
}

Result<std::string> DecodeBase64(std::string_view text) {
  auto b64_val = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z')
      return c - 'A';
    if (c >= 'a' && c <= 'z')
      return c - 'a' + 26;
    if (c >= '0' && c <= '9')
      return c - '0' + 52;
    if (c == '+')
      return 62;
    if (c == '/')
      return 63;
    return -1;
  };

  std::string cleaned;
  cleaned.reserve(text.size());
  for (char c : text) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      continue;
    }
    cleaned.push_back(c);
  }

  if ((cleaned.size() % 4) != 0) {
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid base64 end sequence");
  }

  std::string out;
  out.reserve((cleaned.size() / 4) * 3);

  for (size_t i = 0; i < cleaned.size(); i += 4) {
    const char c0 = cleaned[i];
    const char c1 = cleaned[i + 1];
    const char c2 = cleaned[i + 2];
    const char c3 = cleaned[i + 3];

    const int v0 = b64_val(static_cast<unsigned char>(c0));
    const int v1 = b64_val(static_cast<unsigned char>(c1));
    if (v0 < 0 || v1 < 0) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid symbol in base64 input");
    }

    const bool pad2 = (c2 == '=');
    const bool pad3 = (c3 == '=');
    if ((pad2 && !pad3) || ((pad2 || pad3) && (i + 4 != cleaned.size()))) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid base64 padding");
    }

    const int v2 = pad2 ? 0 : b64_val(static_cast<unsigned char>(c2));
    const int v3 = pad3 ? 0 : b64_val(static_cast<unsigned char>(c3));
    if (v2 < 0 || v3 < 0) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid symbol in base64 input");
    }

    const uint32_t triple =
        (static_cast<uint32_t>(v0) << 18) | (static_cast<uint32_t>(v1) << 12) |
        (static_cast<uint32_t>(v2) << 6) | static_cast<uint32_t>(v3);
    out.push_back(static_cast<char>((triple >> 16) & 0xFF));
    if (!pad2) {
      out.push_back(static_cast<char>((triple >> 8) & 0xFF));
    }
    if (!pad3) {
      out.push_back(static_cast<char>(triple & 0xFF));
    }
  }

  return out;
}

std::string EncodeEscape(std::string_view bytes) {
  std::string out;
  out.reserve(bytes.size());
  for (unsigned char b : bytes) {
    if (b == '\\') {
      out.append("\\\\");
    } else if (b < 0x20 || b >= 0x7F) {
      out.push_back('\\');
      out.push_back(static_cast<char>('0' + ((b >> 6) & 0x07)));
      out.push_back(static_cast<char>('0' + ((b >> 3) & 0x07)));
      out.push_back(static_cast<char>('0' + (b & 0x07)));
    } else {
      out.push_back(static_cast<char>(b));
    }
  }
  return out;
}

Result<std::string> DecodeEscape(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (size_t i = 0; i < text.size();) {
    if (text[i] != '\\') {
      out.push_back(text[i++]);
      continue;
    }
    if (i + 1 >= text.size()) {
      return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                           "invalid input syntax for type bytea");
    }
    if (text[i + 1] == '\\') {
      out.push_back('\\');
      i += 2;
      continue;
    }
    if (i + 3 < text.size() && text[i + 1] >= '0' && text[i + 1] <= '3' &&
        text[i + 2] >= '0' && text[i + 2] <= '7' && text[i + 3] >= '0' &&
        text[i + 3] <= '7') {
      const unsigned val = static_cast<unsigned>(text[i + 1] - '0') * 64U +
                           static_cast<unsigned>(text[i + 2] - '0') * 8U +
                           static_cast<unsigned>(text[i + 3] - '0');
      out.push_back(static_cast<char>(val));
      i += 4;
      continue;
    }
    return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                         "invalid input syntax for type bytea");
  }
  return out;
}

std::string NormalizeFormatName(std::string_view fmt) {
  std::string out;
  out.reserve(fmt.size());
  for (char c : fmt) {
    out.push_back(text_utils::ToLowerAscii(c));
  }
  return out;
}

Result<FunctionBindResult> ResolveEncodeFunc(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function encode expects 2 arguments, got {}",
                          input.args.size());
  }

  auto data_res = CheckByteaArg(input.func_name, input.args[0]);
  if (!data_res.ok()) {
    return data_res.status();
  }
  auto fmt_res = CheckTextArg(input.func_name, input.args[1]);
  if (!fmt_res.ok()) {
    return fmt_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = {std::move(data_res.value()), std::move(fmt_res.value())},
  };
}

Status EvalEncodeRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx,
                     const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view bytes = arg_vecs[0].GetBytea(in_idx);
  const std::string fmt = NormalizeFormatName(arg_vecs[1].GetText(in_idx));

  if (fmt == "hex") {
    dst->SetText(out_idx, EncodeHex(bytes));
  } else if (fmt == "base64") {
    dst->SetText(out_idx, EncodeBase64(bytes));
  } else if (fmt == "escape") {
    dst->SetText(out_idx, EncodeEscape(bytes));
  } else {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "unrecognized encoding: \"{}\"", fmt);
  }
  return Status::Ok();
}

Result<FunctionBindResult> ResolveDecodeFunc(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function decode expects 2 arguments, got {}",
                          input.args.size());
  }

  auto text_res = CheckTextArg(input.func_name, input.args[0]);
  if (!text_res.ok()) {
    return text_res.status();
  }
  auto fmt_res = CheckTextArg(input.func_name, input.args[1]);
  if (!fmt_res.ok()) {
    return fmt_res.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::BYTEA},
      .arg_actions = {std::move(text_res.value()), std::move(fmt_res.value())},
  };
}

Status EvalDecodeRow(const LogicalType& /*return_type*/,
                     const std::vector<Vector>& arg_vecs, size_t in_idx,
                     Vector* dst, size_t out_idx,
                     const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view text = arg_vecs[0].GetText(in_idx);
  const std::string fmt = NormalizeFormatName(arg_vecs[1].GetText(in_idx));

  if (fmt == "hex") {
    auto res = DecodeHex(text);
    if (!res.ok())
      return res.status();
    dst->SetBytea(out_idx, res.value());
  } else if (fmt == "base64") {
    auto res = DecodeBase64(text);
    if (!res.ok())
      return res.status();
    dst->SetBytea(out_idx, res.value());
  } else if (fmt == "escape") {
    auto res = DecodeEscape(text);
    if (!res.ok())
      return res.status();
    dst->SetBytea(out_idx, res.value());
  } else {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "unrecognized encoding: \"{}\"", fmt);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 4. GEN_RANDOM_UUID() -> UUID (RFC 4122 Version 4, VOLATILE)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveGenRandomUuid(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (!input.args.empty()) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "function gen_random_uuid expects 0 arguments, got {}",
        input.args.size());
  }
  return FunctionBindResult{
      .return_type = LogicalType{TypeId::UUID},
  };
}

void FillCryptoRandomBytes(uint8_t* dst, size_t len) {
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
  arc4random_buf(dst, len);
#else
  std::ifstream urandom("/dev/urandom", std::ios::binary);
  if (urandom.read(reinterpret_cast<char*>(dst),
                   static_cast<std::streamsize>(len))) {
    return;
  }
  thread_local std::mt19937_64 rng(std::random_device{}());
  for (size_t i = 0; i < len; ++i) {
    dst[i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
#endif
}

Status EvalGenRandomUuidRow(const LogicalType& /*return_type*/,
                            const std::vector<Vector>& /*arg_vecs*/,
                            size_t /*in_idx*/, Vector* dst, size_t out_idx,
                            const FunctionContext* /*ctx*/) {
  PgUuid uuid{};
  FillCryptoRandomBytes(uuid.bytes.data(), uuid.bytes.size());

  // Set RFC 4122 version 4 (bits 4..7 of byte 6 = 0b0100) and RFC 4122
  // variant 1 (bits 6..7 of byte 8 = 0b10).
  uuid.bytes[6] = static_cast<uint8_t>((uuid.bytes[6] & 0x0Fu) | 0x40u);
  uuid.bytes[8] = static_cast<uint8_t>((uuid.bytes[8] & 0x3Fu) | 0x80u);

  dst->SetUuid(out_idx, uuid);
  return Status::Ok();
}

}  // namespace

void RegisterByteaUuidBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "regexp_replace",
      .explain_name = "regexp_replace",
      .aliases = {},
      .min_args = 3,
      .max_args = 4,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveRegexpReplace,
      .eval = &EvalRegexpReplaceVec,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "get_byte",
      .explain_name = "get_byte",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintByteaAndInts,
      .resolve = &ResolveGetByte,
      .eval = &RunScalarRowLoop<&EvalGetByteRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "set_byte",
      .explain_name = "set_byte",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintByteaAndInts,
      .resolve = &ResolveSetByte,
      .eval = &RunScalarRowLoop<&EvalSetByteRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "encode",
      .explain_name = "encode",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintByteaAndText,
      .resolve = &ResolveEncodeFunc,
      .eval = &RunScalarRowLoop<&EvalEncodeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "decode",
      .explain_name = "decode",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveDecodeFunc,
      .eval = &RunScalarRowLoop<&EvalDecodeRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "gen_random_uuid",
      .explain_name = "gen_random_uuid",
      .aliases = {},
      .min_args = 0,
      .max_args = 0,
      .volatility = FunctionVolatility::VOLATILE,
      .resolve = &ResolveGenRandomUuid,
      .eval = &RunScalarRowLoop<&EvalGenRandomUuidRow>,
  });
}

}  // namespace rocksql::function_detail
