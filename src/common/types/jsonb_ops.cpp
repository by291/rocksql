// =============================================================================
// common/types/jsonb_ops.cpp — Zero-DOM Binary JSONB Operators & Tree Mutations
// =============================================================================
//
// Implements:
//   - Zero-DOM read-only binary JSONB operators (`BinaryTypeOf`,
//     `BinaryArrayLength`, `BinaryGetField`, `BinaryGetIndex`,
//     `BinaryExtractPath`, `BinaryToText`, `BinaryExists`, `BinaryContains`,
//     `CompareBinary`, `BinaryReadScalarBool`, `BinaryReadScalarNumberRaw`).
//   - Recursive tree mutating operators and `Value` builders (`JsonbConcat`,
//     `JsonbDeleteKey`, `JsonbDeleteIndex`, `JsonbDeletePath`, `JsonbSet`,
//     `JsonbStripNulls`, `ValueToJsonbNode`).
// =============================================================================

#include "common/types/jsonb_utils.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/jsonb_internal.hpp"
#include "common/types/value.hpp"
#include "common/types/vector_codec.hpp"

namespace rocksql::jsonb {
namespace {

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

// Zero-DOM PostgreSQL `jsonb_contains` distinguishing top-level vs nested
// context (`'[1, "a"]' @> '1'` is true at top level, while `'{"a":[1]}' @>
// '{"a":1}'` and `'[[1]]' @> '1'` are false).
bool BinaryContainsImpl(std::string_view lhs, std::string_view rhs,
                        bool top_level) noexcept {
  if (lhs.empty() || rhs.empty()) {
    return false;
  }

  const auto ltag = static_cast<BinaryTag>(static_cast<uint8_t>(lhs[0]));
  const auto rtag = static_cast<BinaryTag>(static_cast<uint8_t>(rhs[0]));

  if (ltag == BinaryTag::kArray && rtag != BinaryTag::kArray) {
    if (!top_level || rtag == BinaryTag::kObject) {
      return false;
    }

    detail::BinaryArrayView lav;
    if (!detail::ReadBinaryArrayView(lhs, &lav)) {
      return false;
    }

    for (uint32_t i = 0; i < lav.count; ++i) {
      std::string_view elem;
      if (lav.TryElem(i, &elem) && CompareBinary(elem, rhs) == 0) {
        return true;
      }
    }
    return false;
  }

  if (ltag != rtag) {
    return false;
  }

  switch (ltag) {
    case BinaryTag::kNull:
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      return true;

    case BinaryTag::kString:
      return lhs == rhs;

    case BinaryTag::kNumber: {
      detail::BinaryNumberView la;
      detail::BinaryNumberView lb;
      if (!detail::ReadBinaryNumberView(lhs, &la) ||
          !detail::ReadBinaryNumberView(rhs, &lb)) {
        return false;
      }
      return detail::CompareBinaryNumberViews(la, lb) == 0;
    }

    case BinaryTag::kArray: {
      detail::BinaryArrayView lav;
      detail::BinaryArrayView rav;
      if (!detail::ReadBinaryArrayView(lhs, &lav) ||
          !detail::ReadBinaryArrayView(rhs, &rav)) {
        return false;
      }
      for (uint32_t ri = 0; ri < rav.count; ++ri) {
        std::string_view re;
        if (!rav.TryElem(ri, &re)) {
          return false;
        }
        bool matched = false;
        for (uint32_t li = 0; li < lav.count; ++li) {
          std::string_view le;
          if (lav.TryElem(li, &le) &&
              BinaryContainsImpl(le, re, /*top_level=*/false)) {
            matched = true;
            break;
          }
        }
        if (!matched) {
          return false;
        }
      }
      return true;
    }

    case BinaryTag::kObject: {
      detail::BinaryObjectView lov;
      detail::BinaryObjectView rov;
      if (!detail::ReadBinaryObjectView(lhs, &lov) ||
          !detail::ReadBinaryObjectView(rhs, &rov)) {
        return false;
      }
      if (rov.count > lov.count) {
        return false;
      }
      for (uint32_t ri = 0; ri < rov.count; ++ri) {
        std::string_view rk;
        std::string_view rv;
        if (!rov.TryKey(ri, &rk) || !rov.TryVal(ri, &rv)) {
          return false;
        }
        auto lv = BinaryGetField(lhs, rk);
        if (!lv.has_value() ||
            !BinaryContainsImpl(*lv, rv, /*top_level=*/false)) {
          return false;
        }
      }
      return true;
    }
  }

  return false;
}

// -----------------------------------------------------------------------------
// Recursive Tree Mutation Helpers (`JsonbDeletePath`, `JsonbSet`)
// -----------------------------------------------------------------------------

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
          elems.push_back(DeletePathRecursive(
              cur.array_elems[static_cast<size_t>(i)], path, depth + 1));
        }
      } else {
        elems.push_back(cur.array_elems[static_cast<size_t>(i)]);
      }
    }
    return JsonbNode::MakeArray(std::move(elems));
  }

  return cur;
}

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
          entries.emplace_back(k, SetPathRecursive(v, path, depth + 1, new_val,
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
        elems[static_cast<size_t>(target_idx)] =
            SetPathRecursive(elems[static_cast<size_t>(target_idx)], path,
                             depth + 1, new_val, create_if_missing);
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

// -----------------------------------------------------------------------------
// Zero-DOM Read-Only Binary JSONB Operators
// -----------------------------------------------------------------------------

std::string_view BinaryTypeOf(std::string_view bin) noexcept {
  if (bin.empty()) {
    return "null";
  }

  switch (static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]))) {
    case BinaryTag::kNull:
      return "null";
    case BinaryTag::kString:
      return "string";
    case BinaryTag::kNumber:
      return "number";
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      return "boolean";
    case BinaryTag::kArray:
      return "array";
    case BinaryTag::kObject:
      return "object";
  }

  return "null";
}

Result<int32_t> BinaryArrayLength(std::string_view bin) {
  detail::BinaryArrayView av;
  if (!detail::ReadBinaryArrayView(bin, &av)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot get array length of a non-array");
  }

  if (av.count > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "jsonb array length exceeds int32 range");
  }

  return static_cast<int32_t>(av.count);
}

std::optional<std::string_view> BinaryGetField(std::string_view bin,
                                               std::string_view key) noexcept {
  detail::BinaryObjectView ov;
  if (!detail::ReadBinaryObjectView(bin, &ov) || ov.count == 0) {
    return std::nullopt;
  }

  // Object keys are sorted strictly in PostgreSQL `(len, lex)` order -> O(log N)
  // zero-allocation binary search directly on the flat offset table.
  uint32_t lo = 0;
  uint32_t hi = ov.count;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2u;
    std::string_view mk;
    if (!ov.TryKey(mid, &mk)) {
      return std::nullopt;
    }
    if (PgJsonbKeyLess(mk, key)) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }

  std::string_view matched_key;
  std::string_view matched_val;
  if (lo < ov.count && ov.TryKey(lo, &matched_key) && matched_key == key &&
      ov.TryVal(lo, &matched_val)) {
    return matched_val;
  }

  return std::nullopt;
}

std::optional<std::string_view> BinaryGetIndex(std::string_view bin,
                                               int64_t idx) noexcept {
  detail::BinaryArrayView av;
  if (!detail::ReadBinaryArrayView(bin, &av)) {
    return std::nullopt;
  }

  const int64_t n = static_cast<int64_t>(av.count);
  if (idx < 0) {
    idx += n;
  }
  if (idx < 0 || idx >= n) {
    return std::nullopt;
  }

  std::string_view elem;
  if (!av.TryElem(static_cast<uint32_t>(idx), &elem)) {
    return std::nullopt;
  }
  return elem;
}

std::optional<std::string_view> BinaryExtractPath(
    std::string_view bin, std::span<const std::string> path) noexcept {
  std::string_view cur = bin;

  for (const std::string& step : path) {
    if (cur.empty()) {
      return std::nullopt;
    }

    const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(cur[0]));
    std::optional<std::string_view> next;
    if (tag == BinaryTag::kObject) {
      next = BinaryGetField(cur, step);
    } else if (tag == BinaryTag::kArray) {
      int64_t idx = 0;
      if (!ParseSignedIndex(step, &idx)) {
        return std::nullopt;
      }
      next = BinaryGetIndex(cur, idx);
    } else {
      return std::nullopt;
    }

    if (!next.has_value()) {
      return std::nullopt;
    }
    cur = *next;
  }

  return cur;
}

std::optional<std::string> BinaryToText(std::string_view bin) {
  if (bin.empty()) {
    return std::nullopt;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag == BinaryTag::kNull) {
    return std::nullopt;
  }

  if (tag == BinaryTag::kString) {
    std::string_view s;
    if (detail::ReadBinaryStringView(bin, &s)) {
      return std::string(s);
    }
  }

  return FormatBinaryToText(bin);
}

bool BinaryExists(std::string_view bin, std::string_view key) noexcept {
  if (bin.empty()) {
    return false;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag == BinaryTag::kObject) {
    return BinaryGetField(bin, key).has_value();
  }

  if (tag == BinaryTag::kArray) {
    detail::BinaryArrayView av;
    if (!detail::ReadBinaryArrayView(bin, &av)) {
      return false;
    }
    for (uint32_t i = 0; i < av.count; ++i) {
      std::string_view elem;
      std::string_view s;
      if (av.TryElem(i, &elem) && detail::ReadBinaryStringView(elem, &s) &&
          s == key) {
        return true;
      }
    }
    return false;
  }

  if (tag == BinaryTag::kString) {
    std::string_view s;
    return detail::ReadBinaryStringView(bin, &s) && s == key;
  }

  return false;
}

bool BinaryContains(std::string_view lhs, std::string_view rhs) noexcept {
  return BinaryContainsImpl(lhs, rhs, /*top_level=*/true);
}

int CompareBinary(std::string_view a, std::string_view b) noexcept {
  if (a.empty() || b.empty()) {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
  }

  const uint8_t ta = static_cast<uint8_t>(a[0]);
  const uint8_t tb = static_cast<uint8_t>(b[0]);
  // `BinaryTag` values are ordered strictly in PostgreSQL
  // `compareJsonbContainers` rank (`null < string < number < false < true <
  // array < object`), so differing tags resolve in 1 byte comparison.
  if (ta != tb) {
    return (ta < tb) ? -1 : 1;
  }

  switch (static_cast<BinaryTag>(ta)) {
    case BinaryTag::kNull:
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      return 0;

    case BinaryTag::kString: {
      std::string_view sa;
      std::string_view sb;
      if (!detail::ReadBinaryStringView(a, &sa) ||
          !detail::ReadBinaryStringView(b, &sb)) {
        return (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
    }

    case BinaryTag::kNumber: {
      detail::BinaryNumberView na;
      detail::BinaryNumberView nb;
      if (!detail::ReadBinaryNumberView(a, &na) ||
          !detail::ReadBinaryNumberView(b, &nb)) {
        return (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      return detail::CompareBinaryNumberViews(na, nb);
    }

    case BinaryTag::kArray: {
      detail::BinaryArrayView aa;
      detail::BinaryArrayView ab;
      if (!detail::ReadBinaryArrayView(a, &aa) ||
          !detail::ReadBinaryArrayView(b, &ab)) {
        return (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      if (aa.count != ab.count) {
        return (aa.count < ab.count) ? -1 : 1;
      }
      for (uint32_t i = 0; i < aa.count; ++i) {
        std::string_view ea;
        std::string_view eb;
        if (!aa.TryElem(i, &ea) || !ab.TryElem(i, &eb)) {
          return (a < b) ? -1 : ((a > b) ? 1 : 0);
        }
        const int cmp = CompareBinary(ea, eb);
        if (cmp != 0) {
          return cmp;
        }
      }
      return 0;
    }

    case BinaryTag::kObject: {
      detail::BinaryObjectView oa;
      detail::BinaryObjectView ob;
      if (!detail::ReadBinaryObjectView(a, &oa) ||
          !detail::ReadBinaryObjectView(b, &ob)) {
        return (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      if (oa.count != ob.count) {
        return (oa.count < ob.count) ? -1 : 1;
      }
      for (uint32_t i = 0; i < oa.count; ++i) {
        std::string_view ka;
        std::string_view kb;
        std::string_view va;
        std::string_view vb;
        if (!oa.TryKey(i, &ka) || !ob.TryKey(i, &kb) || !oa.TryVal(i, &va) ||
            !ob.TryVal(i, &vb)) {
          return (a < b) ? -1 : ((a > b) ? 1 : 0);
        }
        if (PgJsonbKeyLess(ka, kb)) {
          return -1;
        }
        if (PgJsonbKeyLess(kb, ka)) {
          return 1;
        }
        const int vcmp = CompareBinary(va, vb);
        if (vcmp != 0) {
          return vcmp;
        }
      }
      return 0;
    }
  }

  return 0;
}

std::optional<bool> BinaryReadScalarBool(std::string_view bin) noexcept {
  if (bin.size() != 1u) {
    return std::nullopt;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag == BinaryTag::kBoolFalse) {
    return false;
  }
  if (tag == BinaryTag::kBoolTrue) {
    return true;
  }

  return std::nullopt;
}

std::optional<std::string_view> BinaryReadScalarNumberRaw(
    std::string_view bin) noexcept {
  detail::BinaryNumberView nv;
  if (!detail::ReadBinaryNumberView(bin, &nv)) {
    return std::nullopt;
  }
  return nv.raw;
}

// -----------------------------------------------------------------------------
// PostgreSQL JSONB Mutating Operators & Builders
// -----------------------------------------------------------------------------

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
      if (e.kind != JsonbKind::STRING || e.str_val != key) {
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

Result<JsonbNode> ValueToJsonbNode(const Value& val, const TimeZoneSpec* tz) {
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
      return DecodeBinaryToNode(val.GetJsonb());

    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::VECTOR:
    case TypeId::JSONPATH:
    case TypeId::GEOMETRY:
      return JsonbNode::MakeString(val.ToPgText(tz));

    case TypeId::ARRAY: {
      const auto& elems = val.GetArray();
      std::vector<JsonbNode> items;
      items.reserve(elems.size());
      for (const Value& e : elems) {
        auto child = ValueToJsonbNode(e, tz);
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
        std::string key = (i < defs.size() && !defs[i].name.empty())
                              ? defs[i].name
                              : ("f" + std::to_string(i + 1));
        auto child = ValueToJsonbNode(fields[i], tz);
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

void AppendJsonEscapedString(std::string_view s, std::string* out) {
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

Status AppendCompactJsonValue(const Value& val, const TimeZoneSpec* tz,
                              std::string* out) {
  if (val.IsNull()) {
    out->append("null");
    return Status::Ok();
  }

  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      out->append(val.GetBool() ? "true" : "false");
      return Status::Ok();

    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::NUMERIC:
      out->append(val.ToPgText());
      return Status::Ok();

    case TypeId::FLOAT8: {
      const double d = val.GetFloat8();
      if (!std::isfinite(d)) {
        AppendJsonEscapedString(val.ToPgText(), out);
      } else {
        out->append(val.ToPgText());
      }
      return Status::Ok();
    }

    case TypeId::TEXT: {
      const std::string& s = val.GetText();
      if (s.find('\0') != std::string::npos) {
        return Status::Error(
            SqlState::UNTRANSLATABLE_CHARACTER,
            "unsupported Unicode escape sequence: \\u0000 cannot be exported "
            "to JSONL");
      }
      AppendJsonEscapedString(s, out);
      return Status::Ok();
    }

    case TypeId::JSONB:
      out->append(FormatBinaryToText(val.GetJsonb()));
      return Status::Ok();

    case TypeId::VECTOR: {
      // Emit native JSON float arrays (`[0.1,0.2,...]`) for downstream AI /
      // Python JSONL pipelines (JSONL import accepts both JSON arrays and
      // PostgreSQL vector text strings).
      const std::string_view raw = val.GetVectorBytes();
      const uint16_t dim = val.Type().vector_dim;
      out->push_back('[');
      for (uint16_t i = 0; i < dim; ++i) {
        if (i > 0) {
          out->push_back(',');
        }
        const float elem = vector_codec::ReadFloatAt(raw, i);
        if (!std::isfinite(elem)) {
          out->append("null");
        } else {
          out->append(Value::MakeFloat8(static_cast<double>(elem)).ToPgText());
        }
      }
      out->push_back(']');
      return Status::Ok();
    }

    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONPATH:
    case TypeId::GEOMETRY:
      AppendJsonEscapedString(val.ToPgText(tz), out);
      return Status::Ok();

    case TypeId::ARRAY: {
      const auto& elems = val.GetArray();
      out->push_back('[');
      for (size_t i = 0; i < elems.size(); ++i) {
        if (i > 0) {
          out->push_back(',');
        }
        if (Status st = AppendCompactJsonValue(elems[i], tz, out); !st.ok()) {
          return st;
        }
      }
      out->push_back(']');
      return Status::Ok();
    }

    case TypeId::STRUCT: {
      const auto& fields = val.GetStruct();
      const auto& defs = val.Type().StructFields();
      out->push_back('{');
      for (size_t i = 0; i < fields.size(); ++i) {
        if (i > 0) {
          out->push_back(',');
        }
        const std::string key = (i < defs.size() && !defs[i].name.empty())
                                    ? defs[i].name
                                    : ("f" + std::to_string(i + 1));
        AppendJsonEscapedString(key, out);
        out->push_back(':');
        if (Status st = AppendCompactJsonValue(fields[i], tz, out); !st.ok()) {
          return st;
        }
      }
      out->push_back('}');
      return Status::Ok();
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      out->append("null");
      return Status::Ok();
  }

  out->append("null");
  return Status::Ok();
}

}  // namespace rocksql::jsonb
