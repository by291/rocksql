// =============================================================================
// common/types/jsonpath_eval.cpp — Zero-DOM SQL/JSON Path Evaluator
// =============================================================================
//
// Evaluates compiled SQL/JSON Path IR (`CompiledJsonPath`) directly over
// RockSQL's self-contained Binary JSONB slices without decoding untouched
// document subtrees into a DOM. Produces the Stage-4-ready `JsonPathOutcome`
// (`FOUND` / `EMPTY` / `ERROR`) envelope as well as Stage 3's 5 entry points
// (`EvalJsonPathExists`, `EvalJsonPathMatch`, `EvalJsonPathQueryCore`,
// `EvalJsonPathQueryArray`, `EvalJsonPathQueryFirst`).
// =============================================================================

#include "common/types/jsonpath.hpp"
#include "common/types/jsonpath_internal.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/datetime_format.hpp"
#include "common/types/jsonb_internal.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql::jsonpath {
namespace {

using jsonb::BinaryTag;
using jsonb::detail::BinaryArrayView;
using jsonb::detail::BinaryNumberView;
using jsonb::detail::BinaryObjectView;
using jsonb::detail::ReadBinaryArrayView;
using jsonb::detail::ReadBinaryNumberView;
using jsonb::detail::ReadBinaryObjectView;
using jsonb::detail::ReadBinaryStringView;

// -----------------------------------------------------------------------------
// Compact Binary JSONB Builders (Zero-DOM Synthesis for Computed Scalars)
// -----------------------------------------------------------------------------

std::string MakeBinaryNull() {
  return std::string(1, static_cast<char>(BinaryTag::kNull));
}

std::string MakeBinaryBool(bool v) {
  return std::string(
      1, static_cast<char>(v ? BinaryTag::kBoolTrue : BinaryTag::kBoolFalse));
}

std::string MakeBinaryString(std::string_view s) {
  std::string out;
  out.reserve(5u + s.size());
  out.push_back(static_cast<char>(BinaryTag::kString));
  binary_codec::AppendU32Le(&out, static_cast<uint32_t>(s.size()));
  out.append(s.data(), s.size());
  return out;
}

Result<std::string> MakeBinaryNumberFromDecimalText(std::string_view text) {
  auto res = jsonb::ParseTextToBinary(text);
  if (!res.ok()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonpath numeric value out of range");
  }
  return res;
}

std::string MakeBinaryInt64(int64_t v) {
  char buf[32];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  (void)ec;
  auto res = jsonb::ParseTextToBinary(std::string_view(buf, ptr - buf));
  return res.ok() ? std::move(res).value() : MakeBinaryNull();
}

Result<std::string> MakeBinaryDouble(double d) {
  if (!std::isfinite(d)) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonpath double value is NaN or infinite");
  }
  if (d == 0.0) {
    d = 0.0;  // Canonicalize `-0.0` to `0`
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", d);
  return MakeBinaryNumberFromDecimalText(buf);
}

// Packs pre-encoded Binary JSONB slices into a Binary JSONB array without
// decoding any element into a DOM.
std::string PackBinaryArray(const std::vector<std::string>& elems) {
  std::string out;
  size_t total_payload = 0;
  for (const std::string& e : elems) {
    total_payload += e.size();
  }
  out.reserve(5u + elems.size() * 4u + total_payload);
  out.push_back(static_cast<char>(BinaryTag::kArray));
  binary_codec::AppendU32Le(&out, static_cast<uint32_t>(elems.size()));
  uint32_t end_off = 0;
  for (const std::string& e : elems) {
    end_off += static_cast<uint32_t>(e.size());
    binary_codec::AppendU32Le(&out, end_off);
  }
  for (const std::string& e : elems) {
    out.append(e);
  }
  return out;
}

// Packs a 3-key `.keyvalue()` object `{"id": obj_id, "key": key, "value": val}`
// in canonical PostgreSQL `PgJsonbKeyLess` key order: `"id"`, `"key"`, `"value"`.
std::string MakeKeyValueObject(int64_t obj_id, std::string_view key,
                               std::string_view val_bin) {
  const std::string v_id = MakeBinaryInt64(obj_id);
  const std::string v_key = MakeBinaryString(key);

  // Key lengths: "id" (2) < "key" (3) < "value" (5) -> strictly sorted in
  // `PgJsonbKeyLess` `(len, memcmp)` order!
  constexpr std::string_view kKeys = "idkeyvalue";
  const uint32_t k_ends[3] = {2u, 5u, 10u};
  const uint32_t v_ends[3] = {
      static_cast<uint32_t>(v_id.size()),
      static_cast<uint32_t>(v_id.size() + v_key.size()),
      static_cast<uint32_t>(v_id.size() + v_key.size() + val_bin.size()),
  };

  std::string out;
  out.reserve(5u + 24u + kKeys.size() + v_ends[2]);
  out.push_back(static_cast<char>(BinaryTag::kObject));
  binary_codec::AppendU32Le(&out, 3u);
  for (uint32_t ke : k_ends) {
    binary_codec::AppendU32Le(&out, ke);
  }
  for (uint32_t ve : v_ends) {
    binary_codec::AppendU32Le(&out, ve);
  }
  out.append(kKeys);
  out.append(v_id);
  out.append(v_key);
  out.append(val_bin);
  return out;
}

// -----------------------------------------------------------------------------
// Lightweight Zero-DOM `Item` Representation
// -----------------------------------------------------------------------------

struct EvalItem {
  enum class Kind : uint8_t {
    SLICE = 0,     // Zero-copy view into root or `vars` Binary JSONB
    OWNED = 1,     // Newly synthesized Binary JSONB string
    DATETIME = 2,  // Typed SQL/JSON `jbvDatetime` from `.datetime()`
  };

  Kind kind = Kind::SLICE;
  std::string_view slice;
  std::string owned;
  datetime_fmt::ParsedDatetime dt;

  static EvalItem FromSlice(std::string_view sv) noexcept {
    EvalItem it;
    it.kind = Kind::SLICE;
    it.slice = sv;
    return it;
  }

  static EvalItem FromOwned(std::string s) noexcept {
    EvalItem it;
    it.kind = Kind::OWNED;
    it.owned = std::move(s);
    return it;
  }

  static EvalItem FromDatetime(datetime_fmt::ParsedDatetime d) noexcept {
    EvalItem it;
    it.kind = Kind::DATETIME;
    it.dt = d;
    return it;
  }

  [[nodiscard]] bool IsDatetime() const noexcept {
    return kind == Kind::DATETIME;
  }

  [[nodiscard]] std::string_view BinaryView() const noexcept {
    return (kind == Kind::SLICE) ? slice : std::string_view(owned);
  }

  [[nodiscard]] BinaryTag Tag() const noexcept {
    const std::string_view bv = BinaryView();
    return bv.empty() ? BinaryTag::kNull
                      : static_cast<BinaryTag>(static_cast<uint8_t>(bv[0]));
  }

  [[nodiscard]] std::string ToSerializedJsonb(bool use_tz,
                                              const TimeZoneSpec* tz) const {
    if (kind == Kind::DATETIME) {
      return MakeBinaryString(
          datetime_fmt::FormatJsonPathDatetimeIso(dt, use_tz, tz));
    }
    const std::string_view bv = BinaryView();
    return std::string(bv.data(), bv.size());
  }
};

// -----------------------------------------------------------------------------
// Exact Numeric Helpers for Arithmetic, Rounding & Type Conversion Methods
// -----------------------------------------------------------------------------

// Parses a Binary JSONB number slice into finite `double` (used as fallback
// when decimal scale exceeds `NUMERIC(38, 12)` or for `.double()`).
Result<double> BinaryNumberToDouble(std::string_view bin) {
  BinaryNumberView nv;
  if (!ReadBinaryNumberView(bin, &nv)) {
    return Status::Error(SqlState::NON_NUMERIC_SQL_JSON_ITEM,
                         "jsonpath item is not a number");
  }
  return scalar_cast::ParseFloat8Raw(nv.raw);
}

// Parses a Binary JSONB number slice into exact fixed-point `NUMERIC(38, 12)`
// (`Int128`) whenever representable without overflow or precision loss.
struct ExactDec {
  Int128 raw = 0;
  uint8_t scale = 0;
};

constexpr uint8_t kWorkScale = 12;

bool TryParseExactDecimal(const BinaryNumberView& nv, ExactDec* out) noexcept {
  // Reject values whose least-significant non-zero digit lies beyond
  // `10^-kWorkScale` so sub-1e-12 magnitudes (e.g. `1e-13`, `1.0000000000001`)
  // fall back to `double` instead of silently rounding or underflowing to 0.
  if (!nv.sig_digits.empty()) {
    const int64_t lsd_exp = static_cast<int64_t>(nv.exp10) -
                            static_cast<int64_t>(nv.sig_digits.size()) + 1;
    if (lsd_exp < -static_cast<int64_t>(kWorkScale)) {
      return false;
    }
  }
  std::string_view num_text = nv.raw;
  while (!num_text.empty() &&
         (num_text.front() == ' ' || num_text.front() == '\t')) {
    num_text.remove_prefix(1);
  }
  while (!num_text.empty() &&
         (num_text.back() == ' ' || num_text.back() == '\t')) {
    num_text.remove_suffix(1);
  }
  if (num_text.empty()) {
    return false;
  }
  auto res =
      scalar_cast::ParseNumericRaw(LogicalType::Numeric(38, kWorkScale), num_text);
  if (!res.ok()) {
    return false;
  }
  if (!nv.sig_digits.empty() && res.value() == 0) {
    return false;
  }
  out->raw = res.value();
  out->scale = kWorkScale;
  return true;
}

Int128 Pow10I128(uint8_t exp) noexcept {
  Int128 r = 1;
  for (uint8_t i = 0; i < exp; ++i) {
    r *= 10;
  }
  return r;
}

std::string FormatExactDecimalCanonical(Int128 raw, uint8_t scale) {
  std::string s = scalar_cast::FormatNumericRaw(raw, scale);
  if (scale > 0 && s.find('.') != std::string::npos) {
    while (s.size() > 1 && s.back() == '0') {
      s.pop_back();
    }
    if (!s.empty() && s.back() == '.') {
      s.pop_back();
    }
  }
  if (s == "-0") {
    return "0";
  }
  return s;
}

// Evaluates exact numeric binary arithmetic (`ADD`, `SUB`, `MUL`, `DIV`, `MOD`)
// over two JSONB number slices, preferring exact `Int128` fixed-point math and
// falling back cleanly to checked IEEE-754 `double` for extreme magnitudes.
Result<std::string> EvalBinaryNumericOp(JsonPathOp op, std::string_view lhs_bin,
                                        std::string_view rhs_bin) {
  BinaryNumberView lnv;
  BinaryNumberView rnv;
  if (!ReadBinaryNumberView(lhs_bin, &lnv) ||
      !ReadBinaryNumberView(rhs_bin, &rnv)) {
    return Status::Error(SqlState::NON_NUMERIC_SQL_JSON_ITEM,
                         "arithmetic operand is not a numeric jsonpath item");
  }

  if ((op == JsonPathOp::DIV || op == JsonPathOp::MOD) &&
      rnv.sig_digits.empty()) {
    return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
  }

  ExactDec ld;
  ExactDec rd;
  if (TryParseExactDecimal(lnv, &ld) && TryParseExactDecimal(rnv, &rd)) {
    const Int128 kScaleFactor = Pow10I128(kWorkScale);
    __int128 out_raw = 0;
    bool exact_ok = true;
    switch (op) {
      case JsonPathOp::ADD:
        if (!__builtin_add_overflow(ld.raw, rd.raw, &out_raw)) {
          break;
        }
        exact_ok = false;
        break;
      case JsonPathOp::SUB:
        if (!__builtin_sub_overflow(ld.raw, rd.raw, &out_raw)) {
          break;
        }
        exact_ok = false;
        break;
      case JsonPathOp::MUL: {
        // Compute `(ld.raw * rd.raw) / 10^12` with half-away-from-zero rounding
        // when product fits in `__int128`.
        __int128 prod = 0;
        if (!__builtin_mul_overflow(ld.raw, rd.raw, &prod)) {
          const bool neg = (prod < 0);
          const unsigned __int128 ap =
              neg ? static_cast<unsigned __int128>(-prod)
                  : static_cast<unsigned __int128>(prod);
          const unsigned __int128 sf =
              static_cast<unsigned __int128>(kScaleFactor);
          const unsigned __int128 q = (ap + sf / 2u) / sf;
          out_raw = neg ? -static_cast<__int128>(q) : static_cast<__int128>(q);
        } else {
          exact_ok = false;
        }
        break;
      }
      case JsonPathOp::DIV: {
        __int128 scaled_num = 0;
        if (rd.raw != 0 &&
            !__builtin_mul_overflow(ld.raw, kScaleFactor, &scaled_num)) {
          out_raw = scaled_num / rd.raw;
        } else {
          exact_ok = false;
        }
        break;
      }
      case JsonPathOp::MOD:
        if (rd.raw != 0) {
          out_raw = ld.raw % rd.raw;
        } else {
          exact_ok = false;
        }
        break;
      default:
        exact_ok = false;
        break;
    }

    if (exact_ok) {
      std::string txt = FormatExactDecimalCanonical(out_raw, kWorkScale);
      return MakeBinaryNumberFromDecimalText(txt);
    }
  }

  // Fallback to checked `double` for extreme exponents/magnitudes.
  auto ldf = scalar_cast::ParseFloat8Raw(lnv.raw);
  auto rdf = scalar_cast::ParseFloat8Raw(rnv.raw);
  if (!ldf.ok() || !rdf.ok()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonpath numeric operand out of range");
  }
  double res = 0.0;
  switch (op) {
    case JsonPathOp::ADD:
      res = ldf.value() + rdf.value();
      break;
    case JsonPathOp::SUB:
      res = ldf.value() - rdf.value();
      break;
    case JsonPathOp::MUL:
      res = ldf.value() * rdf.value();
      break;
    case JsonPathOp::DIV:
      if (rdf.value() == 0.0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      res = ldf.value() / rdf.value();
      break;
    case JsonPathOp::MOD:
      if (rdf.value() == 0.0) {
        return Status::Error(SqlState::DIVISION_BY_ZERO, "division by zero");
      }
      res = std::fmod(ldf.value(), rdf.value());
      break;
    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "unexpected arithmetic op");
  }
  return MakeBinaryDouble(res);
}

// -----------------------------------------------------------------------------
// Zero-DOM Evaluator Engine
// -----------------------------------------------------------------------------

class JsonPathEvaluator {
 public:
  JsonPathEvaluator(std::string_view root_jsonb,
                    const CompiledJsonPath::Impl& impl,
                    const JsonPathEvalOptions& opts)
      : root_jsonb_(root_jsonb), impl_(impl), opts_(opts) {}

  [[nodiscard]] Status ValidateVars() const {
    if (!opts_.vars_jsonb.empty() &&
        static_cast<BinaryTag>(static_cast<uint8_t>(opts_.vars_jsonb[0])) !=
            BinaryTag::kObject) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "vars argument is not an object");
    }
    return Status::Ok();
  }

  // Evaluates `node_idx` into `*out`. When `stop_early` is true (outermost
  // `jsonb_path_exists` / `jsonb_path_query_first` / `exists(...)` step ONLY),
  // the outermost step may return as soon as it emits its first output item;
  // child `EvalNode` calls always pass `stop_early = false` so intermediate
  // sequences are never prematurely truncated.
  [[nodiscard]] Status EvalNode(uint32_t node_idx, std::vector<EvalItem>* out,
                                bool stop_early = false) {
    if (Status st = CheckCancelledAndDepth(); !st.ok()) {
      return st;
    }
    ++eval_depth_;
    struct Guard {
      uint32_t& d;
      ~Guard() { --d; }
    } g{eval_depth_};

    const JsonPathNode& n = impl_.nodes[node_idx];

    // Predicates evaluated as value expressions yield a single JSON boolean
    // (`true` / `false`) or empty on `UNKNOWN` (wait: in PG `jsonb_path_query`,
    // a predicate root yields `true`, `false`, or JSON `null` when UNKNOWN!).
    if (IsPredicateOp(n.op)) {
      auto b_res = EvalPredicate(node_idx);
      if (!b_res.ok()) {
        return b_res.status();
      }
      switch (b_res.value()) {
        case JsonPathBool::TRUE_VAL:
          return Emit(EvalItem::FromOwned(MakeBinaryBool(true)), out);
        case JsonPathBool::FALSE_VAL:
          return Emit(EvalItem::FromOwned(MakeBinaryBool(false)), out);
        case JsonPathBool::UNKNOWN:
          return Emit(EvalItem::FromOwned(MakeBinaryNull()), out);
      }
    }

    switch (n.op) {
      case JsonPathOp::ROOT:
        return Emit(EvalItem::FromSlice(root_jsonb_), out);

      case JsonPathOp::CURRENT:
        if (current_stack_.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "jsonpath '@' evaluated outside filter");
        }
        return Emit(*current_stack_.back(), out);

      case JsonPathOp::VARIABLE: {
        if (opts_.vars_jsonb.empty()) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "could not find jsonpath variable \"" +
                                   n.string_val + "\"");
        }
        auto val = jsonb::BinaryGetField(opts_.vars_jsonb, n.string_val);
        if (!val.has_value()) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "could not find jsonpath variable \"" +
                                   n.string_val + "\"");
        }
        return Emit(EvalItem::FromSlice(*val), out);
      }

      case JsonPathOp::LAST:
        if (last_index_stack_.empty()) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "jsonpath LAST evaluated outside subscript");
        }
        return Emit(EvalItem::FromOwned(MakeBinaryInt64(last_index_stack_.back())),
                    out);

      case JsonPathOp::LIT_NULL:
        return Emit(EvalItem::FromOwned(MakeBinaryNull()), out);

      case JsonPathOp::LIT_BOOL:
        return Emit(EvalItem::FromOwned(MakeBinaryBool(n.bool_val)), out);

      case JsonPathOp::LIT_STRING:
        return Emit(EvalItem::FromOwned(MakeBinaryString(n.string_val)), out);

      case JsonPathOp::LIT_NUMBER: {
        auto num = MakeBinaryNumberFromDecimalText(n.string_val);
        if (!num.ok()) {
          return num.status();
        }
        return Emit(EvalItem::FromOwned(std::move(num).value()), out);
      }

      case JsonPathOp::KEY:
        return EvalKeyAccess(n, out, stop_early);

      case JsonPathOp::ANY_KEY:
        return EvalAnyKeyAccess(n, out, stop_early);

      case JsonPathOp::ANY_ARRAY:
        return EvalAnyArrayAccess(n, out, stop_early);

      case JsonPathOp::INDEX_ARRAY:
        return EvalIndexArrayAccess(n, out, stop_early);

      case JsonPathOp::ANY:
        return EvalAnyRecursiveAccess(n, out, stop_early);

      case JsonPathOp::FILTER:
        return EvalFilter(n, out, stop_early);

      case JsonPathOp::METHOD_TYPE:
      case JsonPathOp::METHOD_SIZE:
      case JsonPathOp::METHOD_DOUBLE:
      case JsonPathOp::METHOD_CEILING:
      case JsonPathOp::METHOD_FLOOR:
      case JsonPathOp::METHOD_ABS:
      case JsonPathOp::METHOD_KEYVALUE:
      case JsonPathOp::METHOD_DATETIME:
      case JsonPathOp::METHOD_STRING:
      case JsonPathOp::METHOD_BIGINT:
      case JsonPathOp::METHOD_INTEGER:
      case JsonPathOp::METHOD_NUMBER:
      case JsonPathOp::METHOD_BOOLEAN:
      case JsonPathOp::METHOD_DECIMAL:
        return EvalMethod(n, out, stop_early);

      case JsonPathOp::PLUS:
      case JsonPathOp::MINUS:
        return EvalUnaryArithmetic(n, out, stop_early);

      case JsonPathOp::ADD:
      case JsonPathOp::SUB:
      case JsonPathOp::MUL:
      case JsonPathOp::DIV:
      case JsonPathOp::MOD:
        return EvalBinaryArithmetic(n, out);

      default:
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "unexpected JsonPathOp in EvalNode");
    }
  }

  // Evaluates a SQL/JSON 3VL predicate node (`TRUE` / `FALSE` / `UNKNOWN`).
  [[nodiscard]] Result<JsonPathBool> EvalPredicate(uint32_t node_idx) {
    if (Status st = CheckCancelledAndDepth(); !st.ok()) {
      return st;
    }
    ++eval_depth_;
    struct Guard {
      uint32_t& d;
      bool& silent;
      bool prev_silent;
      ~Guard() {
        --d;
        silent = prev_silent;
      }
    } g{eval_depth_, opts_.silent, opts_.silent};
    // Per PostgreSQL `executePredicate`: inside predicates, structural errors
    // in `strict` mode must NOT be silently dropped to empty sequences — they
    // surface to the predicate operator and map to 3VL `UNKNOWN` (SQL `NULL`
    // for `@@`), even when top-level `silent = true`.
    opts_.silent = false;

    const JsonPathNode& n = impl_.nodes[node_idx];

    switch (n.op) {
      case JsonPathOp::AND: {
        auto l = EvalPredicate(n.left);
        if (!l.ok()) {
          return l.status();
        }
        if (l.value() == JsonPathBool::FALSE_VAL) {
          return JsonPathBool::FALSE_VAL;
        }
        auto r = EvalPredicate(n.right);
        if (!r.ok()) {
          return r.status();
        }
        if (r.value() == JsonPathBool::FALSE_VAL) {
          return JsonPathBool::FALSE_VAL;
        }
        if (l.value() == JsonPathBool::TRUE_VAL &&
            r.value() == JsonPathBool::TRUE_VAL) {
          return JsonPathBool::TRUE_VAL;
        }
        return JsonPathBool::UNKNOWN;
      }

      case JsonPathOp::OR: {
        auto l = EvalPredicate(n.left);
        if (!l.ok()) {
          return l.status();
        }
        if (l.value() == JsonPathBool::TRUE_VAL) {
          return JsonPathBool::TRUE_VAL;
        }
        auto r = EvalPredicate(n.right);
        if (!r.ok()) {
          return r.status();
        }
        if (r.value() == JsonPathBool::TRUE_VAL) {
          return JsonPathBool::TRUE_VAL;
        }
        if (l.value() == JsonPathBool::FALSE_VAL &&
            r.value() == JsonPathBool::FALSE_VAL) {
          return JsonPathBool::FALSE_VAL;
        }
        return JsonPathBool::UNKNOWN;
      }

      case JsonPathOp::NOT: {
        auto s = EvalPredicate(n.left);
        if (!s.ok()) {
          return s.status();
        }
        if (s.value() == JsonPathBool::TRUE_VAL) {
          return JsonPathBool::FALSE_VAL;
        }
        if (s.value() == JsonPathBool::FALSE_VAL) {
          return JsonPathBool::TRUE_VAL;
        }
        return JsonPathBool::UNKNOWN;
      }

      case JsonPathOp::IS_UNKNOWN: {
        // Predicate evaluators already map soft structural/type errors into
        // `JsonPathBool::UNKNOWN`; any non-OK status returned here is a hard
        // runtime error (missing `$var`, TZ error, cancellation, limit) and
        // MUST propagate unchanged.
        auto s = EvalPredicate(n.left);
        if (!s.ok()) {
          return s.status();
        }
        return (s.value() == JsonPathBool::UNKNOWN) ? JsonPathBool::TRUE_VAL
                                                    : JsonPathBool::FALSE_VAL;
      }

      case JsonPathOp::EXISTS: {
        // Inside `exists(...)`, structural errors in `strict` mode map to
        // `UNKNOWN` (NOT an uncaught exception!), matching PG `executePredicate`.
        std::vector<EvalItem> items;
        Status st = EvalNode(n.left, &items, /*stop_early=*/true);
        if (!st.ok()) {
          if (IsHardRuntimeError(st)) {
            return st;
          }
          return JsonPathBool::UNKNOWN;
        }
        return items.empty() ? JsonPathBool::FALSE_VAL : JsonPathBool::TRUE_VAL;
      }

      case JsonPathOp::EQ:
      case JsonPathOp::NEQ:
      case JsonPathOp::LT:
      case JsonPathOp::LTE:
      case JsonPathOp::GT:
      case JsonPathOp::GTE:
        return EvalComparisonPredicate(n);

      case JsonPathOp::STARTS_WITH:
        return EvalStartsWithPredicate(n);

      case JsonPathOp::LIKE_REGEX:
        return EvalLikeRegexPredicate(n);

      default:
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "non-predicate op in EvalPredicate");
    }
  }

 private:
  // Hard runtime errors (cancellation, limits, bad `vars`, TZ immutability)
  // always propagate out of filter predicates rather than turning into UNKNOWN.
  static bool IsHardRuntimeError(const Status& st) noexcept {
    const SqlState s = st.sql_state();
    return s == SqlState::QUERY_CANCELED || s == SqlState::ADMIN_SHUTDOWN ||
           s == SqlState::PROGRAM_LIMIT_EXCEEDED ||
           s == SqlState::INVALID_PARAMETER_VALUE ||
           s == SqlState::INTERNAL_ERROR;
  }

  Status CheckCancelledAndDepth() {
    if (eval_depth_ >= kMaxJsonPathNestingDepth) {
      return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                           "jsonpath evaluation depth exceeds maximum of 256");
    }
    if ((++step_counter_ & 1023u) == 0u && opts_.is_cancelled != nullptr &&
        opts_.is_cancelled(opts_.cancel_ctx)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to user request");
    }
    return Status::Ok();
  }

  Status Emit(EvalItem item, std::vector<EvalItem>* out) {
    if (out->size() >= opts_.max_result_items) {
      return Status::Error(SqlState::PROGRAM_LIMIT_EXCEEDED,
                           "jsonpath result exceeds maximum item limit");
    }
    out->push_back(std::move(item));
    return Status::Ok();
  }

  // Unwraps nested arrays in `lax` mode (e.g., before `.key`, `.*`, comparisons,
  // arithmetic, and scalar item methods). Preserves `OWNED` backing across all
  // recursive levels so nested elements of synthesized arrays never alias freed
  // temporary buffers.
  Status UnwrapArrayView(std::string_view arr_bin, bool is_slice_backing,
                         bool recursive, std::vector<EvalItem>* out) {
    BinaryArrayView arr;
    if (!ReadBinaryArrayView(arr_bin, &arr)) {
      return Status::Ok();
    }
    for (uint32_t i = 0; i < arr.count; ++i) {
      std::string_view elem;
      if (!arr.TryElem(i, &elem)) {
        continue;
      }
      if (recursive &&
          static_cast<BinaryTag>(static_cast<uint8_t>(elem[0])) ==
              BinaryTag::kArray) {
        if (Status st = CheckCancelledAndDepth(); !st.ok()) {
          return st;
        }
        ++eval_depth_;
        struct DGuard {
          uint32_t& d;
          ~DGuard() { --d; }
        } dg{eval_depth_};
        if (Status st =
                UnwrapArrayView(elem, is_slice_backing, /*recursive=*/true, out);
            !st.ok()) {
          return st;
        }
      } else if (is_slice_backing) {
        if (Status st = Emit(EvalItem::FromSlice(elem), out); !st.ok()) {
          return st;
        }
      } else {
        if (Status st = Emit(EvalItem::FromOwned(std::string(elem)), out);
            !st.ok()) {
          return st;
        }
      }
    }
    return Status::Ok();
  }

  Status UnwrapArrayIfLax(const EvalItem& item, bool recursive,
                          std::vector<EvalItem>* out) {
    if (impl_.is_strict || item.IsDatetime() ||
        item.Tag() != BinaryTag::kArray) {
      return Emit(item, out);
    }
    return UnwrapArrayView(item.BinaryView(),
                           item.kind == EvalItem::Kind::SLICE, recursive, out);
  }

  // Preserves zero-copy `SLICE` when `parent` is `SLICE`, or copies into
  // `OWNED` when `parent` is a synthesized temporary buffer.
  static EvalItem ChildItem(const EvalItem& parent, std::string_view child) {
    if (parent.kind == EvalItem::Kind::SLICE) {
      return EvalItem::FromSlice(child);
    }
    return EvalItem::FromOwned(std::string(child));
  }

  Status EvalKeyAccess(const JsonPathNode& n, std::vector<EvalItem>* out,
                       bool stop_early) {
    std::vector<EvalItem> inputs;
    if (Status st = EvalNode(n.left, &inputs); !st.ok()) {
      return st;
    }

    std::vector<EvalItem> unwrapped;
    for (const EvalItem& it : inputs) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/true, &unwrapped);
          !st.ok()) {
        return st;
      }
    }

    for (const EvalItem& it : unwrapped) {
      if (it.IsDatetime() || it.Tag() != BinaryTag::kObject) {
        if (impl_.is_strict) {
          if (opts_.silent) {
            continue;
          }
          return Status::Error(
              SqlState::SQL_JSON_OBJECT_NOT_FOUND,
              "jsonpath member accessor can only be applied to an object");
        }
        continue;
      }

      auto val = jsonb::BinaryGetField(it.BinaryView(), n.string_val);
      if (!val.has_value()) {
        if (impl_.is_strict) {
          if (opts_.silent) {
            continue;
          }
          return Status::Error(SqlState::SQL_JSON_MEMBER_NOT_FOUND,
                               "JSON object does not contain key \"" +
                                   n.string_val + "\"");
        }
        continue;
      }
      if (Status st = Emit(ChildItem(it, *val), out); !st.ok()) {
        return st;
      }
      if (stop_early && !out->empty()) {
        return Status::Ok();
      }
    }
    return Status::Ok();
  }

  Status EvalAnyKeyAccess(const JsonPathNode& n, std::vector<EvalItem>* out,
                          bool stop_early) {
    std::vector<EvalItem> inputs;
    if (Status st = EvalNode(n.left, &inputs); !st.ok()) {
      return st;
    }

    std::vector<EvalItem> unwrapped;
    for (const EvalItem& it : inputs) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/true, &unwrapped);
          !st.ok()) {
        return st;
      }
    }

    for (const EvalItem& it : unwrapped) {
      if (it.IsDatetime() || it.Tag() != BinaryTag::kObject) {
        if (impl_.is_strict) {
          if (opts_.silent) {
            continue;
          }
          return Status::Error(
              SqlState::SQL_JSON_OBJECT_NOT_FOUND,
              "jsonpath wildcard member accessor can only be applied to an "
              "object");
        }
        continue;
      }
      BinaryObjectView obj;
      if (!ReadBinaryObjectView(it.BinaryView(), &obj)) {
        continue;
      }
      for (uint32_t i = 0; i < obj.count; ++i) {
        std::string_view v;
        if (obj.TryVal(i, &v)) {
          if (Status st = Emit(ChildItem(it, v), out); !st.ok()) {
            return st;
          }
          if (stop_early && !out->empty()) {
            return Status::Ok();
          }
        }
      }
    }
    return Status::Ok();
  }

  Status EvalAnyArrayAccess(const JsonPathNode& n, std::vector<EvalItem>* out,
                            bool stop_early) {
    std::vector<EvalItem> inputs;
    if (Status st = EvalNode(n.left, &inputs); !st.ok()) {
      return st;
    }

    for (const EvalItem& it : inputs) {
      if (it.IsDatetime() || it.Tag() != BinaryTag::kArray) {
        if (impl_.is_strict) {
          if (opts_.silent) {
            continue;
          }
          return Status::Error(
              SqlState::SQL_JSON_ARRAY_NOT_FOUND,
              "jsonpath wildcard array accessor can only be applied to an "
              "array");
        }
        // In `lax` mode, `[*]` wraps a non-array item into a 1-element array!
        if (Status st = Emit(it, out); !st.ok()) {
          return st;
        }
        if (stop_early && !out->empty()) {
          return Status::Ok();
        }
        continue;
      }
      BinaryArrayView arr;
      if (!ReadBinaryArrayView(it.BinaryView(), &arr)) {
        continue;
      }
      for (uint32_t i = 0; i < arr.count; ++i) {
        std::string_view elem;
        if (arr.TryElem(i, &elem)) {
          if (Status st = Emit(ChildItem(it, elem), out); !st.ok()) {
            return st;
          }
          if (stop_early && !out->empty()) {
            return Status::Ok();
          }
        }
      }
    }
    return Status::Ok();
  }

  // Evaluates a single subscript expression into a checked integer index.
  Result<int64_t> EvalSubscriptBound(uint32_t expr_idx) {
    std::vector<EvalItem> vals;
    Status st = EvalNode(expr_idx, &vals);
    if (!st.ok()) {
      return st;
    }
    if (vals.size() != 1u || vals[0].IsDatetime() ||
        vals[0].Tag() != BinaryTag::kNumber) {
      return Status::Error(
          SqlState::INVALID_SQL_JSON_SUBSCRIPT,
          "jsonpath array subscript is not a single numeric value");
    }
    BinaryNumberView nv;
    if (!ReadBinaryNumberView(vals[0].BinaryView(), &nv)) {
      return Status::Error(SqlState::INVALID_SQL_JSON_SUBSCRIPT,
                           "invalid jsonpath array subscript");
    }
    // PostgreSQL truncates fractional numeric subscripts toward zero.
    ExactDec dec;
    if (TryParseExactDecimal(nv, &dec)) {
      const Int128 whole = dec.raw / Pow10I128(kWorkScale);
      if (whole < std::numeric_limits<int32_t>::min() ||
          whole > std::numeric_limits<int32_t>::max()) {
        return Status::Error(SqlState::INVALID_SQL_JSON_SUBSCRIPT,
                             "jsonpath array subscript is out of integer range");
      }
      return static_cast<int64_t>(whole);
    }
    auto d_res = scalar_cast::ParseFloat8Raw(nv.raw);
    if (!d_res.ok() || !std::isfinite(d_res.value()) ||
        d_res.value() < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        d_res.value() > static_cast<double>(std::numeric_limits<int32_t>::max())) {
      return Status::Error(SqlState::INVALID_SQL_JSON_SUBSCRIPT,
                           "jsonpath array subscript is out of integer range");
    }
    return static_cast<int64_t>(std::trunc(d_res.value()));
  }

  Status EvalIndexArrayAccess(const JsonPathNode& n, std::vector<EvalItem>* out,
                              bool stop_early) {
    std::vector<EvalItem> inputs;
    if (Status st = EvalNode(n.left, &inputs); !st.ok()) {
      return st;
    }

    for (const EvalItem& it : inputs) {
      const bool is_arr = (!it.IsDatetime() && it.Tag() == BinaryTag::kArray);
      if (!is_arr && impl_.is_strict) {
        if (opts_.silent) {
          continue;
        }
        return Status::Error(
            SqlState::SQL_JSON_ARRAY_NOT_FOUND,
            "jsonpath array accessor can only be applied to an array");
      }

      BinaryArrayView arr;
      int64_t arr_len = 1;
      if (is_arr) {
        if (!ReadBinaryArrayView(it.BinaryView(), &arr)) {
          continue;
        }
        arr_len = static_cast<int64_t>(arr.count);
      }

      last_index_stack_.push_back(arr_len - 1);
      struct LastGuard {
        std::vector<int64_t>& s;
        ~LastGuard() { s.pop_back(); }
      } lg{last_index_stack_};

      for (uint32_t si = 0; si < n.sub_count; ++si) {
        const JsonPathSubscript& sub = impl_.subscripts[n.sub_begin + si];
        auto from_res = EvalSubscriptBound(sub.from_idx);
        if (!from_res.ok()) {
          if (!IsHardRuntimeError(from_res.status()) &&
              (!impl_.is_strict || opts_.silent)) {
            continue;
          }
          return from_res.status();
        }
        int64_t lo = from_res.value();
        int64_t hi = lo;
        if (sub.to_idx != kInvalidNodeIdx) {
          auto to_res = EvalSubscriptBound(sub.to_idx);
          if (!to_res.ok()) {
            if (!IsHardRuntimeError(to_res.status()) &&
                (!impl_.is_strict || opts_.silent)) {
              continue;
            }
            return to_res.status();
          }
          hi = to_res.value();
          if (lo > hi) {
            if (impl_.is_strict && !opts_.silent) {
              return Status::Error(SqlState::INVALID_SQL_JSON_SUBSCRIPT,
                                   "jsonpath array subscript range is inverted");
            }
            continue;
          }
        }

        if (impl_.is_strict && (lo < 0 || hi >= arr_len)) {
          if (opts_.silent) {
            continue;
          }
          return Status::Error(SqlState::INVALID_SQL_JSON_SUBSCRIPT,
                               "jsonpath array subscript is out of bounds");
        }

        const int64_t eff_lo = std::max<int64_t>(0, lo);
        const int64_t eff_hi = std::min<int64_t>(arr_len - 1, hi);
        for (int64_t idx = eff_lo; idx <= eff_hi; ++idx) {
          if (!is_arr) {
            // `lax` auto-wrap of scalar/object at index 0.
            if (idx == 0) {
              if (Status st = Emit(it, out); !st.ok()) {
                return st;
              }
            }
          } else {
            std::string_view elem;
            if (arr.TryElem(static_cast<uint32_t>(idx), &elem)) {
              if (Status st = Emit(ChildItem(it, elem), out); !st.ok()) {
                return st;
              }
            }
          }
          if (stop_early && !out->empty()) {
            return Status::Ok();
          }
        }
      }
    }
    return Status::Ok();
  }

  Status TraverseAnyRec(const EvalItem& cur, uint32_t level, uint32_t min_lvl,
                        uint32_t max_lvl, std::vector<EvalItem>* out,
                        bool stop_early) {
    if (Status st = CheckCancelledAndDepth(); !st.ok()) {
      return st;
    }
    if (level >= min_lvl && level <= max_lvl) {
      if (Status st = Emit(cur, out); !st.ok()) {
        return st;
      }
      if (stop_early && !out->empty()) {
        return Status::Ok();
      }
    }
    if (level >= max_lvl || cur.IsDatetime()) {
      return Status::Ok();
    }

    const BinaryTag tag = cur.Tag();
    if (tag == BinaryTag::kArray) {
      BinaryArrayView arr;
      if (!ReadBinaryArrayView(cur.BinaryView(), &arr)) {
        return Status::Ok();
      }
      ++eval_depth_;
      struct DGuard {
        uint32_t& d;
        ~DGuard() { --d; }
      } dg{eval_depth_};
      for (uint32_t i = 0; i < arr.count; ++i) {
        std::string_view elem;
        if (arr.TryElem(i, &elem)) {
          if (Status st = TraverseAnyRec(ChildItem(cur, elem), level + 1,
                                         min_lvl, max_lvl, out, stop_early);
              !st.ok()) {
            return st;
          }
          if (stop_early && !out->empty()) {
            return Status::Ok();
          }
        }
      }
    } else if (tag == BinaryTag::kObject) {
      BinaryObjectView obj;
      if (!ReadBinaryObjectView(cur.BinaryView(), &obj)) {
        return Status::Ok();
      }
      ++eval_depth_;
      struct DGuard {
        uint32_t& d;
        ~DGuard() { --d; }
      } dg{eval_depth_};
      for (uint32_t i = 0; i < obj.count; ++i) {
        std::string_view val;
        if (obj.TryVal(i, &val)) {
          if (Status st = TraverseAnyRec(ChildItem(cur, val), level + 1,
                                         min_lvl, max_lvl, out, stop_early);
              !st.ok()) {
            return st;
          }
          if (stop_early && !out->empty()) {
            return Status::Ok();
          }
        }
      }
    }
    return Status::Ok();
  }

  Status EvalAnyRecursiveAccess(const JsonPathNode& n,
                                std::vector<EvalItem>* out, bool stop_early) {
    std::vector<EvalItem> inputs;
    if (Status st = EvalNode(n.left, &inputs); !st.ok()) {
      return st;
    }
    const uint32_t min_lvl = n.any_min_is_last
                                 ? std::numeric_limits<uint32_t>::max()
                                 : n.any_min_level;
    const uint32_t max_lvl = n.any_max_is_last
                                 ? std::numeric_limits<uint32_t>::max()
                                 : n.any_max_level;
    if (min_lvl > max_lvl) {
      return Status::Ok();
    }
    for (const EvalItem& it : inputs) {
      if (Status st =
              TraverseAnyRec(it, 0, min_lvl, max_lvl, out, stop_early);
          !st.ok()) {
        return st;
      }
      if (stop_early && !out->empty()) {
        return Status::Ok();
      }
    }
    return Status::Ok();
  }

  Status EvalFilter(const JsonPathNode& n, std::vector<EvalItem>* out,
                    bool stop_early) {
    std::vector<EvalItem> inputs;
    Status st_in = EvalNode(n.left, &inputs);
    if (!st_in.ok()) {
      return st_in;
    }

    // In `lax` mode, filter `? (...)` unwraps top-level arrays one level
    // (PostgreSQL `executeItemOptUnwrapTarget` on `jpiFilter`)!
    std::vector<EvalItem> candidates;
    for (const EvalItem& it : inputs) {
      if (!impl_.is_strict && !it.IsDatetime() &&
          it.Tag() == BinaryTag::kArray) {
        BinaryArrayView arr;
        if (ReadBinaryArrayView(it.BinaryView(), &arr)) {
          for (uint32_t i = 0; i < arr.count; ++i) {
            std::string_view elem;
            if (arr.TryElem(i, &elem)) {
              if (Status st = Emit(ChildItem(it, elem), &candidates);
                  !st.ok()) {
                return st;
              }
            }
          }
        }
      } else {
        if (Status st = Emit(it, &candidates); !st.ok()) {
          return st;
        }
      }
    }

    for (const EvalItem& cand : candidates) {
      current_stack_.push_back(&cand);
      struct CurGuard {
        std::vector<const EvalItem*>& s;
        ~CurGuard() { s.pop_back(); }
      } cg{current_stack_};

      auto pred = EvalPredicate(n.right);
      if (!pred.ok()) {
        return pred.status();
      }
      if (pred.value() == JsonPathBool::TRUE_VAL) {
        if (Status st = Emit(cand, out); !st.ok()) {
          return st;
        }
        if (stop_early && !out->empty()) {
          return Status::Ok();
        }
      }
    }
    return Status::Ok();
  }

  // Exact PostgreSQL `compareItems` 3VL semantics (Spec §5.3.2):
  //   - `null == null` -> TRUE; `null != null` -> FALSE
  //   - `null == <non-null>` -> FALSE; `null != <non-null>` -> TRUE
  //   - `null < / <= / > / >= <anything>` -> UNKNOWN
  //   - `<non-null type A> <op> <non-null type B>` (A != B) -> UNKNOWN
  //   - `<array/object> <op> <array/object>` -> UNKNOWN
  //   - Same-type `string`, `number`, `datetime`: full `==/!=/</<=/>/>=`
  //   - Same-type `bool`: `==`/`!=` -> TRUE/FALSE; `<`/`<=`/`>`/`>=` -> UNKNOWN.
  Result<JsonPathBool> CompareTwoItems(JsonPathOp op, const EvalItem& a,
                                       const EvalItem& b) {
    // Datetime comparisons.
    if (a.IsDatetime() || b.IsDatetime()) {
      if (!a.IsDatetime() || !b.IsDatetime()) {
        // One side is datetime and the other is JSON `null` -> `==` FALSE,
        // `!=` TRUE; otherwise cross-type -> UNKNOWN.
        const bool other_is_null =
            (!a.IsDatetime() && a.Tag() == BinaryTag::kNull) ||
            (!b.IsDatetime() && b.Tag() == BinaryTag::kNull);
        if (other_is_null) {
          if (op == JsonPathOp::EQ) {
            return JsonPathBool::FALSE_VAL;
          }
          if (op == JsonPathOp::NEQ) {
            return JsonPathBool::TRUE_VAL;
          }
        }
        return JsonPathBool::UNKNOWN;
      }

      auto cmp_res = datetime_fmt::CompareJsonPathDatetimes(
          a.dt, b.dt, opts_.use_tz, opts_.tz);
      if (!cmp_res.ok()) {
        return cmp_res.status();
      }
      if (!cmp_res.value().has_value()) {
        return JsonPathBool::UNKNOWN;
      }
      return ApplyOrderResult(op, *cmp_res.value());
    }

    const BinaryTag ta = a.Tag();
    const BinaryTag tb = b.Tag();

    auto norm_cat = [](BinaryTag t) -> uint8_t {
      if (t == BinaryTag::kBoolFalse || t == BinaryTag::kBoolTrue) {
        return 1;
      }
      if (t == BinaryTag::kNull) {
        return 0;
      }
      if (t == BinaryTag::kString) {
        return 2;
      }
      if (t == BinaryTag::kNumber) {
        return 3;
      }
      return 4;  // Container (`kArray` / `kObject`)
    };

    const uint8_t ca = norm_cat(ta);
    const uint8_t cb = norm_cat(tb);

    // JSON `null` handling.
    if (ca == 0 || cb == 0) {
      if (ca == 0 && cb == 0) {
        if (op == JsonPathOp::EQ) {
          return JsonPathBool::TRUE_VAL;
        }
        if (op == JsonPathOp::NEQ) {
          return JsonPathBool::FALSE_VAL;
        }
        return JsonPathBool::UNKNOWN;
      }
      if (op == JsonPathOp::EQ) {
        return JsonPathBool::FALSE_VAL;
      }
      if (op == JsonPathOp::NEQ) {
        return JsonPathBool::TRUE_VAL;
      }
      return JsonPathBool::UNKNOWN;
    }

    // Cross-type non-null or containers -> UNKNOWN.
    if (ca != cb || ca == 4) {
      return JsonPathBool::UNKNOWN;
    }

    if (ca == 1) {
      const bool ba = (ta == BinaryTag::kBoolTrue);
      const bool bb = (tb == BinaryTag::kBoolTrue);
      if (op == JsonPathOp::EQ) {
        return (ba == bb) ? JsonPathBool::TRUE_VAL : JsonPathBool::FALSE_VAL;
      }
      if (op == JsonPathOp::NEQ) {
        return (ba != bb) ? JsonPathBool::TRUE_VAL : JsonPathBool::FALSE_VAL;
      }
      return JsonPathBool::UNKNOWN;
    }

    if (ca == 2) {
      std::string_view sa;
      std::string_view sb;
      if (!ReadBinaryStringView(a.BinaryView(), &sa) ||
          !ReadBinaryStringView(b.BinaryView(), &sb)) {
        return JsonPathBool::UNKNOWN;
      }
      const int cmp = (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
      return ApplyOrderResult(op, cmp);
    }

    // `ca == 3` (`kNumber`): exact canonical numeric comparison (`1 == 1.0 == 1e0`).
    BinaryNumberView na;
    BinaryNumberView nb;
    if (!ReadBinaryNumberView(a.BinaryView(), &na) ||
        !ReadBinaryNumberView(b.BinaryView(), &nb)) {
      return JsonPathBool::UNKNOWN;
    }
    return ApplyOrderResult(op, jsonb::detail::CompareBinaryNumberViews(na, nb));
  }

  static JsonPathBool ApplyOrderResult(JsonPathOp op, int cmp) noexcept {
    bool matched = false;
    switch (op) {
      case JsonPathOp::EQ:
        matched = (cmp == 0);
        break;
      case JsonPathOp::NEQ:
        matched = (cmp != 0);
        break;
      case JsonPathOp::LT:
        matched = (cmp < 0);
        break;
      case JsonPathOp::LTE:
        matched = (cmp <= 0);
        break;
      case JsonPathOp::GT:
        matched = (cmp > 0);
        break;
      case JsonPathOp::GTE:
        matched = (cmp >= 0);
        break;
      default:
        return JsonPathBool::UNKNOWN;
    }
    return matched ? JsonPathBool::TRUE_VAL : JsonPathBool::FALSE_VAL;
  }

  // Existential 3VL quantification over LHS x RHS sequences.
  Result<JsonPathBool> EvalComparisonPredicate(const JsonPathNode& n) {
    std::vector<EvalItem> lhs_raw;
    std::vector<EvalItem> rhs_raw;
    Status st_l = EvalNode(n.left, &lhs_raw);
    if (!st_l.ok()) {
      if (IsHardRuntimeError(st_l)) {
        return st_l;
      }
      return JsonPathBool::UNKNOWN;
    }
    Status st_r = EvalNode(n.right, &rhs_raw);
    if (!st_r.ok()) {
      if (IsHardRuntimeError(st_r)) {
        return st_r;
      }
      return JsonPathBool::UNKNOWN;
    }

    std::vector<EvalItem> lhs;
    std::vector<EvalItem> rhs;
    for (const EvalItem& it : lhs_raw) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/false, &lhs);
          !st.ok()) {
        return st;
      }
    }
    for (const EvalItem& it : rhs_raw) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/false, &rhs);
          !st.ok()) {
        return st;
      }
    }

    bool saw_unknown = false;
    for (const EvalItem& l : lhs) {
      for (const EvalItem& r : rhs) {
        if (Status st = CheckCancelledAndDepth(); !st.ok()) {
          return st;
        }
        auto res = CompareTwoItems(n.op, l, r);
        if (!res.ok()) {
          return res.status();
        }
        if (res.value() == JsonPathBool::TRUE_VAL) {
          return JsonPathBool::TRUE_VAL;
        }
        if (res.value() == JsonPathBool::UNKNOWN) {
          saw_unknown = true;
        }
      }
    }
    return saw_unknown ? JsonPathBool::UNKNOWN : JsonPathBool::FALSE_VAL;
  }

  Result<JsonPathBool> EvalStartsWithPredicate(const JsonPathNode& n) {
    std::vector<EvalItem> lhs_raw;
    std::vector<EvalItem> rhs_raw;
    Status st_l = EvalNode(n.left, &lhs_raw);
    if (!st_l.ok()) {
      return IsHardRuntimeError(st_l) ? Result<JsonPathBool>(st_l)
                                      : Result<JsonPathBool>(JsonPathBool::UNKNOWN);
    }
    Status st_r = EvalNode(n.right, &rhs_raw);
    if (!st_r.ok()) {
      return IsHardRuntimeError(st_r) ? Result<JsonPathBool>(st_r)
                                      : Result<JsonPathBool>(JsonPathBool::UNKNOWN);
    }

    std::vector<EvalItem> lhs;
    for (const EvalItem& it : lhs_raw) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/false, &lhs);
          !st.ok()) {
        return st;
      }
    }

    bool saw_unknown = false;
    for (const EvalItem& l : lhs) {
      for (const EvalItem& r : rhs_raw) {
        std::string_view ls;
        std::string_view rs;
        if (l.IsDatetime() || r.IsDatetime() ||
            !ReadBinaryStringView(l.BinaryView(), &ls) ||
            !ReadBinaryStringView(r.BinaryView(), &rs)) {
          saw_unknown = true;
          continue;
        }
        if (ls.size() >= rs.size() && ls.substr(0, rs.size()) == rs) {
          return JsonPathBool::TRUE_VAL;
        }
      }
    }
    return saw_unknown ? JsonPathBool::UNKNOWN : JsonPathBool::FALSE_VAL;
  }

  Result<JsonPathBool> EvalLikeRegexPredicate(const JsonPathNode& n) {
    std::vector<EvalItem> lhs_raw;
    Status st_l = EvalNode(n.left, &lhs_raw);
    if (!st_l.ok()) {
      return IsHardRuntimeError(st_l) ? Result<JsonPathBool>(st_l)
                                      : Result<JsonPathBool>(JsonPathBool::UNKNOWN);
    }

    std::vector<EvalItem> lhs;
    for (const EvalItem& it : lhs_raw) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/false, &lhs);
          !st.ok()) {
        return st;
      }
    }

    const CompiledRegexEntry& re = impl_.regexes[n.aux_idx];
    bool saw_unknown = false;
    for (const EvalItem& l : lhs) {
      std::string_view ls;
      if (l.IsDatetime() || !ReadBinaryStringView(l.BinaryView(), &ls)) {
        saw_unknown = true;
        continue;
      }
      if (re.regex.PartialMatch(ls)) {
        return JsonPathBool::TRUE_VAL;
      }
    }
    return saw_unknown ? JsonPathBool::UNKNOWN : JsonPathBool::FALSE_VAL;
  }

  Status EvalUnaryArithmetic(const JsonPathNode& n, std::vector<EvalItem>* out,
                             bool stop_early) {
    std::vector<EvalItem> inputs;
    if (Status st = EvalNode(n.left, &inputs); !st.ok()) {
      return st;
    }

    std::vector<EvalItem> unwrapped;
    for (const EvalItem& it : inputs) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/false, &unwrapped);
          !st.ok()) {
        return st;
      }
    }

    for (const EvalItem& it : unwrapped) {
      BinaryNumberView nv;
      if (it.IsDatetime() || !ReadBinaryNumberView(it.BinaryView(), &nv)) {
        if (opts_.silent) {
          continue;
        }
        return Status::Error(
            SqlState::NON_NUMERIC_SQL_JSON_ITEM,
            "unary +/- operand is not a numeric jsonpath item");
      }
      if (n.op == JsonPathOp::PLUS || nv.sig_digits.empty()) {
        if (Status st = Emit(it, out); !st.ok()) {
          return st;
        }
      } else {
        std::string negated;
        if (!nv.raw.empty() && nv.raw[0] == '-') {
          negated.assign(nv.raw.substr(1));
        } else {
          negated.push_back('-');
          negated.append(nv.raw.data(), nv.raw.size());
        }
        auto bin = MakeBinaryNumberFromDecimalText(negated);
        if (!bin.ok()) {
          return bin.status();
        }
        if (Status st = Emit(EvalItem::FromOwned(std::move(bin).value()), out);
            !st.ok()) {
          return st;
        }
      }
      if (stop_early && !out->empty()) {
        return Status::Ok();
      }
    }
    return Status::Ok();
  }

  Status EvalBinaryArithmetic(const JsonPathNode& n,
                              std::vector<EvalItem>* out) {
    std::vector<EvalItem> lhs_raw;
    std::vector<EvalItem> rhs_raw;
    if (Status st_l = EvalNode(n.left, &lhs_raw); !st_l.ok()) {
      return st_l;
    }
    if (Status st_r = EvalNode(n.right, &rhs_raw); !st_r.ok()) {
      return st_r;
    }

    // Per PostgreSQL `executeBinaryArithmExpr`: unwrap 1-level arrays in `lax`
    // mode before enforcing singleton numeric operands (`lax $.a + 3` on
    // `{"a": [2]}` yields `5`).
    std::vector<EvalItem> lhs;
    std::vector<EvalItem> rhs;
    for (const EvalItem& it : lhs_raw) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/false, &lhs);
          !st.ok()) {
        return st;
      }
    }
    for (const EvalItem& it : rhs_raw) {
      if (Status st = UnwrapArrayIfLax(it, /*recursive=*/false, &rhs);
          !st.ok()) {
        return st;
      }
    }

    if (lhs.size() != 1u || rhs.size() != 1u) {
      if (opts_.silent) {
        return Status::Ok();
      }
      return Status::Error(
          SqlState::SINGLETON_SQL_JSON_ITEM_REQUIRED,
          "binary arithmetic operator requires single numeric operands");
    }
    if (lhs[0].IsDatetime() || rhs[0].IsDatetime()) {
      if (opts_.silent) {
        return Status::Ok();
      }
      return Status::Error(SqlState::NON_NUMERIC_SQL_JSON_ITEM,
                           "arithmetic operand is not a numeric jsonpath item");
    }

    auto res = EvalBinaryNumericOp(n.op, lhs[0].BinaryView(),
                                   rhs[0].BinaryView());
    if (!res.ok()) {
      if (opts_.silent && !IsHardRuntimeError(res.status())) {
        return Status::Ok();
      }
      return res.status();
    }
    return Emit(EvalItem::FromOwned(std::move(res).value()), out);
  }

  Status EvalMethod(const JsonPathNode& n, std::vector<EvalItem>* out,
                    bool stop_early) {
    std::vector<EvalItem> inputs;
    if (Status st_in = EvalNode(n.left, &inputs); !st_in.ok()) {
      return st_in;
    }

    // `.type()` and `.size()` do NOT unwrap arrays in `lax` mode (matching PG).
    const bool unwrap_in_lax =
        (n.op != JsonPathOp::METHOD_TYPE && n.op != JsonPathOp::METHOD_SIZE);
    std::vector<EvalItem> items;
    if (unwrap_in_lax) {
      for (const EvalItem& it : inputs) {
        if (Status st = UnwrapArrayIfLax(it, /*recursive=*/false, &items);
            !st.ok()) {
          return st;
        }
      }
    } else {
      items = std::move(inputs);
    }

    for (const EvalItem& it : items) {
      switch (n.op) {
        case JsonPathOp::METHOD_TYPE: {
          std::string_view type_name = "string";
          if (it.IsDatetime()) {
            switch (it.dt.kind) {
              case datetime_fmt::JsonPathDatetimeKind::DATE:
                type_name = "date";
                break;
              case datetime_fmt::JsonPathDatetimeKind::TIME:
                type_name = "time without time zone";
                break;
              case datetime_fmt::JsonPathDatetimeKind::TIMETZ:
                type_name = "time with time zone";
                break;
              case datetime_fmt::JsonPathDatetimeKind::TIMESTAMP:
                type_name = "timestamp without time zone";
                break;
              case datetime_fmt::JsonPathDatetimeKind::TIMESTAMPTZ:
                type_name = "timestamp with time zone";
                break;
            }
          } else {
            type_name = jsonb::BinaryTypeOf(it.BinaryView());
          }
          if (Status st = Emit(EvalItem::FromOwned(MakeBinaryString(type_name)),
                               out);
              !st.ok()) {
            return st;
          }
          break;
        }

        case JsonPathOp::METHOD_SIZE: {
          if (!it.IsDatetime() && it.Tag() == BinaryTag::kArray) {
            BinaryArrayView arr;
            const int64_t sz =
                ReadBinaryArrayView(it.BinaryView(), &arr) ? arr.count : 0;
            if (Status st = Emit(EvalItem::FromOwned(MakeBinaryInt64(sz)), out);
                !st.ok()) {
              return st;
            }
          } else if (!impl_.is_strict) {
            if (Status st = Emit(EvalItem::FromOwned(MakeBinaryInt64(1)), out);
                !st.ok()) {
              return st;
            }
          } else {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::SQL_JSON_ARRAY_NOT_FOUND,
                "jsonpath item method .size() can only be applied to an array");
          }
          break;
        }

        case JsonPathOp::METHOD_DOUBLE: {
          double d = 0.0;
          if (!it.IsDatetime() && it.Tag() == BinaryTag::kNumber) {
            auto r = BinaryNumberToDouble(it.BinaryView());
            if (!r.ok()) {
              if (opts_.silent) {
                continue;
              }
              return r.status();
            }
            d = r.value();
          } else if (!it.IsDatetime() && it.Tag() == BinaryTag::kString) {
            std::string_view sv;
            (void)ReadBinaryStringView(it.BinaryView(), &sv);
            auto r = scalar_cast::ParseFloat8Raw(sv);
            if (!r.ok() || !std::isfinite(r.value())) {
              if (opts_.silent) {
                continue;
              }
              return Status::Error(
                  SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                  "string argument of jsonpath item method .double() is not a "
                  "valid representation of a double precision number");
            }
            d = r.value();
          } else {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                "jsonpath item method .double() can only be applied to a "
                "string or numeric value");
          }
          auto bin = MakeBinaryDouble(d);
          if (!bin.ok()) {
            if (opts_.silent) {
              continue;
            }
            return bin.status();
          }
          if (Status st =
                  Emit(EvalItem::FromOwned(std::move(bin).value()), out);
              !st.ok()) {
            return st;
          }
          break;
        }

        case JsonPathOp::METHOD_CEILING:
        case JsonPathOp::METHOD_FLOOR:
        case JsonPathOp::METHOD_ABS: {
          BinaryNumberView nv;
          if (it.IsDatetime() || !ReadBinaryNumberView(it.BinaryView(), &nv)) {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::NON_NUMERIC_SQL_JSON_ITEM,
                "jsonpath numeric method can only be applied to a numeric "
                "value");
          }
          ExactDec dec;
          if (TryParseExactDecimal(nv, &dec)) {
            const Int128 sf = Pow10I128(kWorkScale);
            Int128 out_raw = dec.raw;
            if (n.op == JsonPathOp::METHOD_ABS) {
              if (out_raw < 0) {
                out_raw = -out_raw;
              }
            } else if (n.op == JsonPathOp::METHOD_FLOOR) {
              Int128 q = out_raw / sf;
              Int128 r = out_raw % sf;
              if (r < 0) {
                --q;
              }
              out_raw = q * sf;
            } else {  // CEILING
              Int128 q = out_raw / sf;
              Int128 r = out_raw % sf;
              if (r > 0) {
                ++q;
              }
              out_raw = q * sf;
            }
            auto bin = MakeBinaryNumberFromDecimalText(
                FormatExactDecimalCanonical(out_raw, kWorkScale));
            if (!bin.ok()) {
              return bin.status();
            }
            if (Status st =
                    Emit(EvalItem::FromOwned(std::move(bin).value()), out);
                !st.ok()) {
              return st;
            }
          } else {
            auto dr = scalar_cast::ParseFloat8Raw(nv.raw);
            if (!dr.ok()) {
              if (opts_.silent) {
                continue;
              }
              return dr.status();
            }
            double v = dr.value();
            if (n.op == JsonPathOp::METHOD_ABS) {
              v = std::fabs(v);
            } else if (n.op == JsonPathOp::METHOD_FLOOR) {
              v = std::floor(v);
            } else {
              v = std::ceil(v);
            }
            auto bin = MakeBinaryDouble(v);
            if (!bin.ok()) {
              if (opts_.silent) {
                continue;
              }
              return bin.status();
            }
            if (Status st =
                    Emit(EvalItem::FromOwned(std::move(bin).value()), out);
                !st.ok()) {
              return st;
            }
          }
          break;
        }

        case JsonPathOp::METHOD_KEYVALUE: {
          if (it.IsDatetime() || it.Tag() != BinaryTag::kObject) {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::SQL_JSON_OBJECT_NOT_FOUND,
                "jsonpath item method .keyvalue() can only be applied to an "
                "object");
          }
          BinaryObjectView obj;
          if (!ReadBinaryObjectView(it.BinaryView(), &obj)) {
            continue;
          }
          const int64_t obj_id = next_keyvalue_obj_id_++;
          for (uint32_t i = 0; i < obj.count; ++i) {
            std::string_view k;
            std::string_view v;
            if (obj.TryKey(i, &k) && obj.TryVal(i, &v)) {
              if (Status st = Emit(
                      EvalItem::FromOwned(MakeKeyValueObject(obj_id, k, v)),
                      out);
                  !st.ok()) {
                return st;
              }
              if (stop_early && !out->empty()) {
                return Status::Ok();
              }
            }
          }
          break;
        }

        case JsonPathOp::METHOD_DATETIME: {
          std::string_view sv;
          if (it.IsDatetime() || !ReadBinaryStringView(it.BinaryView(), &sv)) {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION,
                "jsonpath item method .datetime() can only be applied to a "
                "string");
          }
          Result<datetime_fmt::ParsedDatetime> dt_res =
              (n.aux_idx != kInvalidNodeIdx)
                  ? datetime_fmt::ParseDatetimeWithTemplate(
                        sv, impl_.datetime_templates[n.aux_idx].compiled)
                  : datetime_fmt::ParseAutoIsoDatetime(sv);
          if (!dt_res.ok()) {
            if (opts_.silent) {
              continue;
            }
            return dt_res.status();
          }
          if (Status st = Emit(EvalItem::FromDatetime(dt_res.value()), out);
              !st.ok()) {
            return st;
          }
          break;
        }

        case JsonPathOp::METHOD_STRING: {
          if (it.IsDatetime()) {
            if (Status st = Emit(
                    EvalItem::FromOwned(MakeBinaryString(
                        datetime_fmt::FormatJsonPathDatetimeIso(
                            it.dt, opts_.use_tz, opts_.tz))),
                    out);
                !st.ok()) {
              return st;
            }
            break;
          }
          const BinaryTag tag = it.Tag();
          if (tag == BinaryTag::kString) {
            if (Status st = Emit(it, out); !st.ok()) {
              return st;
            }
          } else if (tag == BinaryTag::kBoolTrue) {
            if (Status st = Emit(EvalItem::FromOwned(MakeBinaryString("true")),
                                 out);
                !st.ok()) {
              return st;
            }
          } else if (tag == BinaryTag::kBoolFalse) {
            if (Status st = Emit(EvalItem::FromOwned(MakeBinaryString("false")),
                                 out);
                !st.ok()) {
              return st;
            }
          } else if (tag == BinaryTag::kNumber) {
            BinaryNumberView nv;
            (void)ReadBinaryNumberView(it.BinaryView(), &nv);
            if (Status st =
                    Emit(EvalItem::FromOwned(MakeBinaryString(nv.raw)), out);
                !st.ok()) {
              return st;
            }
          } else {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                "jsonpath item method .string() can only be applied to a "
                "boolean, string, numeric, or datetime value");
          }
          break;
        }

        case JsonPathOp::METHOD_BOOLEAN: {
          bool bv = false;
          if (!it.IsDatetime() &&
              (it.Tag() == BinaryTag::kBoolTrue ||
               it.Tag() == BinaryTag::kBoolFalse)) {
            bv = (it.Tag() == BinaryTag::kBoolTrue);
          } else if (!it.IsDatetime() && it.Tag() == BinaryTag::kNumber) {
            BinaryNumberView nv;
            (void)ReadBinaryNumberView(it.BinaryView(), &nv);
            bv = !nv.sig_digits.empty();
          } else if (!it.IsDatetime() && it.Tag() == BinaryTag::kString) {
            std::string_view sv;
            (void)ReadBinaryStringView(it.BinaryView(), &sv);
            auto br = scalar_cast::ParseBoolRaw(sv);
            if (!br.ok()) {
              if (opts_.silent) {
                continue;
              }
              return Status::Error(
                  SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                  "string argument of jsonpath item method .boolean() is not "
                  "a valid boolean");
            }
            bv = br.value();
          } else {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                "jsonpath item method .boolean() can only be applied to a "
                "boolean, string, or numeric value");
          }
          if (Status st = Emit(EvalItem::FromOwned(MakeBinaryBool(bv)), out);
              !st.ok()) {
            return st;
          }
          break;
        }

        case JsonPathOp::METHOD_INTEGER:
        case JsonPathOp::METHOD_BIGINT: {
          const bool is_i4 = (n.op == JsonPathOp::METHOD_INTEGER);
          int64_t iv = 0;
          if (!it.IsDatetime() && it.Tag() == BinaryTag::kNumber) {
            BinaryNumberView nv;
            (void)ReadBinaryNumberView(it.BinaryView(), &nv);
            ExactDec dec;
            if (TryParseExactDecimal(nv, &dec)) {
              auto ir = is_i4
                            ? Result<int64_t>(scalar_cast::NumericToInt4(
                                                  dec.raw, kWorkScale)
                                                  .ok()
                                                  ? Result<int64_t>(
                                                        scalar_cast::NumericToInt4(
                                                            dec.raw, kWorkScale)
                                                            .value())
                                                  : Result<int64_t>(
                                                        Status::Error(
                                                            SqlState::NUMERIC_OUT_OF_RANGE,
                                                            "integer out of range")))
                            : scalar_cast::NumericToInt8(dec.raw, kWorkScale);
              if (!ir.ok()) {
                if (opts_.silent) {
                  continue;
                }
                return ir.status();
              }
              iv = ir.value();
            } else {
              if (opts_.silent) {
                continue;
              }
              return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                   "jsonpath integer out of range");
            }
          } else if (!it.IsDatetime() && it.Tag() == BinaryTag::kString) {
            std::string_view sv;
            (void)ReadBinaryStringView(it.BinaryView(), &sv);
            if (is_i4) {
              auto r = scalar_cast::ParseInt4Raw(sv);
              if (!r.ok()) {
                if (opts_.silent) {
                  continue;
                }
                return Status::Error(
                    SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                    "cannot cast jsonpath string to integer");
              }
              iv = r.value();
            } else {
              auto r = scalar_cast::ParseInt8Raw(sv);
              if (!r.ok()) {
                if (opts_.silent) {
                  continue;
                }
                return Status::Error(
                    SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                    "cannot cast jsonpath string to bigint");
              }
              iv = r.value();
            }
          } else {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                "jsonpath integer/bigint method requires numeric or string");
          }
          if (Status st = Emit(EvalItem::FromOwned(MakeBinaryInt64(iv)), out);
              !st.ok()) {
            return st;
          }
          break;
        }

        case JsonPathOp::METHOD_NUMBER:
        case JsonPathOp::METHOD_DECIMAL: {
          std::string_view num_txt;
          BinaryNumberView nv;
          if (!it.IsDatetime() && it.Tag() == BinaryTag::kNumber) {
            (void)ReadBinaryNumberView(it.BinaryView(), &nv);
            num_txt = nv.raw;
          } else if (!it.IsDatetime() && it.Tag() == BinaryTag::kString) {
            (void)ReadBinaryStringView(it.BinaryView(), &num_txt);
          } else {
            if (opts_.silent) {
              continue;
            }
            return Status::Error(
                SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                "jsonpath .number()/.decimal() requires numeric or string");
          }

          if (n.op == JsonPathOp::METHOD_DECIMAL && n.has_dec_prec) {
            const uint8_t prec = static_cast<uint8_t>(n.dec_prec);
            const uint8_t scale =
                n.has_dec_scale ? static_cast<uint8_t>(n.dec_scale) : uint8_t{0};
            auto raw_res = scalar_cast::ParseNumericRaw(
                LogicalType::Numeric(prec, scale), num_txt);
            if (!raw_res.ok()) {
              if (opts_.silent) {
                continue;
              }
              return Status::Error(
                  raw_res.status().sql_state() == SqlState::NUMERIC_OUT_OF_RANGE
                      ? SqlState::NUMERIC_OUT_OF_RANGE
                      : SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                  raw_res.status().message());
            }
            std::string formatted =
                scalar_cast::FormatNumericRaw(raw_res.value(), scale);
            auto bin = MakeBinaryNumberFromDecimalText(formatted);
            if (!bin.ok()) {
              return bin.status();
            }
            if (Status st =
                    Emit(EvalItem::FromOwned(std::move(bin).value()), out);
                !st.ok()) {
              return st;
            }
          } else {
            // Trim whitespace around numeric string for `.number()`/`.decimal()`.
            while (!num_txt.empty() &&
                   (num_txt.front() == ' ' || num_txt.front() == '\t')) {
              num_txt.remove_prefix(1);
            }
            while (!num_txt.empty() &&
                   (num_txt.back() == ' ' || num_txt.back() == '\t')) {
              num_txt.remove_suffix(1);
            }
            auto bin = jsonb::ParseTextToBinary(num_txt);
            if (!bin.ok() || bin.value().empty() ||
                static_cast<BinaryTag>(static_cast<uint8_t>(bin.value()[0])) !=
                    BinaryTag::kNumber) {
              if (opts_.silent) {
                continue;
              }
              return Status::Error(
                  SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,
                  "invalid numeric literal in jsonpath .number()/.decimal()");
            }
            if (Status st =
                    Emit(EvalItem::FromOwned(std::move(bin).value()), out);
                !st.ok()) {
              return st;
            }
          }
          break;
        }

        default:
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "unexpected method in EvalMethod");
      }

      if (stop_early && !out->empty()) {
        return Status::Ok();
      }
    }
    return Status::Ok();
  }

  std::string_view root_jsonb_;
  const CompiledJsonPath::Impl& impl_;
  JsonPathEvalOptions opts_;
  uint32_t eval_depth_ = 0;
  uint64_t step_counter_ = 0;
  int64_t next_keyvalue_obj_id_ = 0;
  std::vector<const EvalItem*> current_stack_;
  std::vector<int64_t> last_index_stack_;
};

}  // namespace

JsonPathQueryResult EvalJsonPathQueryCore(std::string_view target_jsonb,
                                          const CompiledJsonPath& path,
                                          const JsonPathEvalOptions& opts) {
  JsonPathQueryResult out;
  JsonPathEvaluator ev(target_jsonb, path.impl(), opts);
  if (Status st = ev.ValidateVars(); !st.ok()) {
    out.outcome = JsonPathOutcome::ERROR;
    out.error_status = std::move(st);
    return out;
  }

  std::vector<EvalItem> items;
  Status st =
      ev.EvalNode(path.impl().root_idx, &items, opts.stop_after_first);
  if (!st.ok()) {
    out.outcome = JsonPathOutcome::ERROR;
    out.error_status = std::move(st);
    return out;
  }

  if (items.empty()) {
    out.outcome = JsonPathOutcome::EMPTY;
    return out;
  }

  out.outcome = JsonPathOutcome::FOUND;
  out.items_jsonb.reserve(items.size());
  for (const EvalItem& it : items) {
    out.items_jsonb.push_back(it.ToSerializedJsonb(opts.use_tz, opts.tz));
  }
  return out;
}

Result<bool> EvalJsonPathExists(std::string_view target_jsonb,
                                const CompiledJsonPath& path,
                                const JsonPathEvalOptions& opts) {
  JsonPathEvalOptions eff = opts;
  eff.stop_after_first = true;
  JsonPathEvaluator ev(target_jsonb, path.impl(), eff);
  if (Status st = ev.ValidateVars(); !st.ok()) {
    return st;
  }

  std::vector<EvalItem> items;
  Status st = ev.EvalNode(path.impl().root_idx, &items, /*stop_early=*/true);
  if (!st.ok()) {
    if (opts.silent &&
        st.sql_state() != SqlState::QUERY_CANCELED &&
        st.sql_state() != SqlState::ADMIN_SHUTDOWN &&
        st.sql_state() != SqlState::PROGRAM_LIMIT_EXCEEDED &&
        st.sql_state() != SqlState::INVALID_PARAMETER_VALUE) {
      return false;
    }
    return st;
  }
  return !items.empty();
}

Result<std::optional<bool>> EvalJsonPathMatch(
    std::string_view target_jsonb, const CompiledJsonPath& path,
    const JsonPathEvalOptions& opts) {
  JsonPathEvaluator ev(target_jsonb, path.impl(), opts);
  if (Status st = ev.ValidateVars(); !st.ok()) {
    return st;
  }

  // Predicate root: evaluate directly in 3VL (`TRUE` -> true, `FALSE` -> false,
  // `UNKNOWN` -> SQL NULL).
  if (path.is_predicate_root()) {
    auto p = ev.EvalPredicate(path.impl().root_idx);
    if (!p.ok()) {
      return p.status();
    }
    if (p.value() == JsonPathBool::TRUE_VAL) {
      return std::optional<bool>(true);
    }
    if (p.value() == JsonPathBool::FALSE_VAL) {
      return std::optional<bool>(false);
    }
    return std::optional<bool>(std::nullopt);
  }

  // Non-predicate root: must yield a singleton JSON boolean item (`22038`
  // otherwise, or SQL NULL when `silent == true`).
  std::vector<EvalItem> items;
  if (Status st = ev.EvalNode(path.impl().root_idx, &items); !st.ok()) {
    if (opts.silent &&
        st.sql_state() != SqlState::QUERY_CANCELED &&
        st.sql_state() != SqlState::ADMIN_SHUTDOWN &&
        st.sql_state() != SqlState::PROGRAM_LIMIT_EXCEEDED &&
        st.sql_state() != SqlState::INVALID_PARAMETER_VALUE) {
      return std::optional<bool>(std::nullopt);
    }
    return st;
  }

  if (items.size() != 1u || items[0].IsDatetime() ||
      (items[0].Tag() != BinaryTag::kBoolTrue &&
       items[0].Tag() != BinaryTag::kBoolFalse)) {
    if (opts.silent) {
      return std::optional<bool>(std::nullopt);
    }
    return Status::Error(SqlState::SINGLETON_SQL_JSON_ITEM_REQUIRED,
                         "single boolean result is expected");
  }
  return std::optional<bool>(items[0].Tag() == BinaryTag::kBoolTrue);
}

Result<std::string> EvalJsonPathQueryArray(std::string_view target_jsonb,
                                           const CompiledJsonPath& path,
                                           const JsonPathEvalOptions& opts) {
  JsonPathQueryResult res = EvalJsonPathQueryCore(target_jsonb, path, opts);
  if (res.outcome == JsonPathOutcome::ERROR) {
    return res.error_status;
  }
  return PackBinaryArray(res.items_jsonb);
}

Result<std::optional<std::string>> EvalJsonPathQueryFirst(
    std::string_view target_jsonb, const CompiledJsonPath& path,
    const JsonPathEvalOptions& opts) {
  JsonPathEvalOptions eff = opts;
  eff.stop_after_first = true;
  JsonPathQueryResult res = EvalJsonPathQueryCore(target_jsonb, path, eff);
  if (res.outcome == JsonPathOutcome::ERROR) {
    return res.error_status;
  }
  if (res.items_jsonb.empty()) {
    return std::optional<std::string>(std::nullopt);
  }
  return std::optional<std::string>(std::move(res.items_jsonb[0]));
}

}  // namespace rocksql::jsonpath
