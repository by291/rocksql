// =============================================================================
// common/types/jsonb_patch.cpp — Zero-DOM Binary JSONB Mutation Kernel & Codec
// =============================================================================
//
// Implements direct binary-slice mutation and typed extraction over RockSQL's
// self-contained Binary JSONB format without decoding untouched sibling
// subtrees into `JsonbNode` DOM trees:
//   - Zero-copy container inspection (`BinaryArrayCount`, `BinaryArrayElementAt`,
//     `BinaryObjectCount`, `BinaryObjectEntryAt`).
//   - Single-path zero-DOM mutators (`BinaryJsonbSet`, `BinaryJsonbSetLax`,
//     `BinaryJsonbInsert`, `BinaryJsonbConcat`, `BinaryJsonbDeleteKey`,
//     `BinaryJsonbDeleteKeys`, `BinaryJsonbDeleteIndex`, `BinaryJsonbDeletePath`).
//   - Batched multi-path PG 14+ subscript assignment
//     (`BinaryJsonbSubscriptAssignBatch`) preserving strict left-to-right
//     semantics while coalescing sibling edits so each modified container is
//     rebuilt at most once.
//   - Typed Binary JSONB <-> RockSQL `Value` converters (`ValueToJsonbBinary`,
//     `ConvertJsonbSliceToValue`, `PopulateStructFromJsonb`).
// =============================================================================

#include "common/types/jsonb_utils.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/binary_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_internal.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/vector_codec.hpp"

namespace rocksql::jsonb {
namespace {

// Self-contained single-byte Binary JSONB `null` slice (`[0x01]`).
constexpr char kBinaryNullByte = static_cast<char>(BinaryTag::kNull);
constexpr std::string_view kBinaryNullSlice(&kBinaryNullByte, 1);

// Self-contained empty Binary JSONB array (`[0x06, 0, 0, 0, 0]`) and object
// (`[0x07, 0, 0, 0, 0]`) slices used for auto-vivification.
constexpr char kBinaryEmptyArrayBytes[5] = {
    static_cast<char>(BinaryTag::kArray), 0, 0, 0, 0};
constexpr std::string_view kBinaryEmptyArraySlice(kBinaryEmptyArrayBytes, 5);

constexpr char kBinaryEmptyObjectBytes[5] = {
    static_cast<char>(BinaryTag::kObject), 0, 0, 0, 0};
constexpr std::string_view kBinaryEmptyObjectSlice(kBinaryEmptyObjectBytes, 5);

// -----------------------------------------------------------------------------
// Low-Level Parsing, Binary Search & Nesting-Depth Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] bool ParseSignedInt64(std::string_view sv,
                                    int64_t* out) noexcept {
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

// Binary-searches `obj` for `key` in PostgreSQL `(key.size(), memcmp(key))`
// order. Returns `{found, slot_idx}` where `slot_idx` is either the exact
// matching slot or the sorted insertion position `[0 .. obj.count]`.
struct ObjectFindResult {
  bool found = false;
  uint32_t slot = 0;
};

[[nodiscard]] ObjectFindResult FindObjectSlot(
    const detail::BinaryObjectView& obj, std::string_view key) noexcept {
  uint32_t lo = 0;
  uint32_t hi = obj.count;

  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2u;
    std::string_view mid_key;
    if (!obj.TryKey(mid, &mid_key)) {
      return ObjectFindResult{false, lo};
    }

    if (PgJsonbKeyLess(mid_key, key)) {
      lo = mid + 1u;
    } else if (PgJsonbKeyLess(key, mid_key)) {
      hi = mid;
    } else {
      return ObjectFindResult{true, mid};
    }
  }

  return ObjectFindResult{false, lo};
}

// Computes the maximum container nesting depth inside `bin` (`0` for scalars,
// `1` for an empty or scalar-only array/object, etc.), stopping early once
// `cur_depth > kMaxNestingDepth` to guarantee bounded recursion.
[[nodiscard]] size_t ComputeBinarySubtreeDepth(std::string_view bin,
                                               size_t cur_depth) noexcept {
  if (bin.empty() || cur_depth > kMaxNestingDepth) {
    return cur_depth;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag == BinaryTag::kArray) {
    detail::BinaryArrayView av;
    if (!detail::ReadBinaryArrayView(bin, &av)) {
      return kMaxNestingDepth + 1u;
    }

    size_t max_d = cur_depth + 1u;
    if (max_d > kMaxNestingDepth) {
      return max_d;
    }

    for (uint32_t i = 0; i < av.count; ++i) {
      std::string_view elem;
      if (!av.TryElem(i, &elem)) {
        return kMaxNestingDepth + 1u;
      }
      const size_t d = ComputeBinarySubtreeDepth(elem, cur_depth + 1u);
      if (d > max_d) {
        max_d = d;
        if (max_d > kMaxNestingDepth) {
          return max_d;
        }
      }
    }
    return max_d;
  }

  if (tag == BinaryTag::kObject) {
    detail::BinaryObjectView ov;
    if (!detail::ReadBinaryObjectView(bin, &ov)) {
      return kMaxNestingDepth + 1u;
    }

    size_t max_d = cur_depth + 1u;
    if (max_d > kMaxNestingDepth) {
      return max_d;
    }

    for (uint32_t i = 0; i < ov.count; ++i) {
      std::string_view val;
      if (!ov.TryVal(i, &val)) {
        return kMaxNestingDepth + 1u;
      }
      const size_t d = ComputeBinarySubtreeDepth(val, cur_depth + 1u);
      if (d > max_d) {
        max_d = d;
        if (max_d > kMaxNestingDepth) {
          return max_d;
        }
      }
    }
    return max_d;
  }

  return cur_depth;
}

// Verifies that splicing `slice` at container depth `container_depth` does not
// exceed `kMaxNestingDepth`. Returns `SQLSTATE 54000` on overflow.
[[nodiscard]] Status CheckSpliceDepth(size_t container_depth,
                                      std::string_view slice) {
  if (ComputeBinarySubtreeDepth(slice, container_depth) > kMaxNestingDepth) {
    return Status::Errorf(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "jsonb nesting depth exceeds maximum allowed depth of {}",
        kMaxNestingDepth);
  }
  return Status::Ok();
}

// Checks that a key string contains no embedded NUL byte (`22P05`).
[[nodiscard]] Status CheckNoNulByte(std::string_view sv) {
  if (sv.find('\0') != std::string_view::npos) {
    return Status::Error(
        SqlState::UNTRANSLATABLE_CHARACTER,
        "unsupported Unicode escape sequence: \\u0000 cannot be converted to "
        "jsonb");
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Zero-DOM Container Slice Emitters (Bulk-Copy Untouched Runs)
// -----------------------------------------------------------------------------

// Emits a canonical `kArray` binary buffer from raw element slices in a single
// contiguous allocation.
[[nodiscard]] std::string EmitBinaryArrayFromSlices(
    std::span<const std::string_view> elems) {
  size_t total_payload = 0;
  for (std::string_view e : elems) {
    total_payload += e.size();
  }

  std::string out;
  out.reserve(5u + elems.size() * 4u + total_payload);
  out.push_back(static_cast<char>(BinaryTag::kArray));
  binary_codec::AppendU32Le(&out, static_cast<uint32_t>(elems.size()));

  uint32_t acc = 0;
  for (std::string_view e : elems) {
    acc += static_cast<uint32_t>(e.size());
    binary_codec::AppendU32Le(&out, acc);
  }

  for (std::string_view e : elems) {
    out.append(e);
  }
  return out;
}

// Emits a canonical `kObject` binary buffer from `(key, val_bin)` entries that
// are ALREADY deduplicated and sorted in PostgreSQL `(key.size(), key)` order.
[[nodiscard]] std::string EmitBinaryObjectFromSortedSlices(
    std::span<const std::pair<std::string_view, std::string_view>> entries) {
  size_t total_keys = 0;
  size_t total_vals = 0;
  for (const auto& [k, v] : entries) {
    total_keys += k.size();
    total_vals += v.size();
  }

  std::string out;
  out.reserve(5u + entries.size() * 8u + total_keys + total_vals);
  out.push_back(static_cast<char>(BinaryTag::kObject));
  binary_codec::AppendU32Le(&out, static_cast<uint32_t>(entries.size()));

  uint32_t key_acc = 0;
  for (const auto& [k, v] : entries) {
    key_acc += static_cast<uint32_t>(k.size());
    binary_codec::AppendU32Le(&out, key_acc);
  }

  uint32_t val_acc = 0;
  for (const auto& [k, v] : entries) {
    val_acc += static_cast<uint32_t>(v.size());
    binary_codec::AppendU32Le(&out, val_acc);
  }

  for (const auto& [k, v] : entries) {
    out.append(k);
  }
  for (const auto& [k, v] : entries) {
    out.append(v);
  }
  return out;
}

// Replaces value at existing slot `slot` inside `obj` with `new_val`, copying
// the entire keys section verbatim in 1 memcpy and untouched values in at most
// 2 bulk memcpys.
[[nodiscard]] std::string RebuildObjectReplaceSlot(
    const detail::BinaryObjectView& obj, uint32_t slot,
    std::string_view new_val) {
  const size_t key_bytes = obj.vals_start - obj.keys_start;
  const size_t old_val_start =
      (slot == 0) ? 0u
                  : static_cast<size_t>(binary_codec::DecodeU32Le(
                        obj.bin.data() + obj.val_offs_pos +
                        static_cast<size_t>(slot - 1u) * 4u));
  const size_t old_val_end = static_cast<size_t>(binary_codec::DecodeU32Le(
      obj.bin.data() + obj.val_offs_pos + static_cast<size_t>(slot) * 4u));
  const size_t old_val_len = old_val_end - old_val_start;
  const size_t old_total_vals = obj.bin.size() - obj.vals_start;
  const size_t new_total_vals = old_total_vals - old_val_len + new_val.size();
  const int64_t delta =
      static_cast<int64_t>(new_val.size()) - static_cast<int64_t>(old_val_len);

  std::string out;
  out.reserve(obj.keys_start + key_bytes + new_total_vals);

  // Header + key_end_offsets are completely unchanged.
  out.append(obj.bin.data(), obj.val_offs_pos);

  // Value end offsets before `slot` are unchanged; offsets at/after `slot`
  // shift by `delta`.
  out.append(obj.bin.data() + obj.val_offs_pos, static_cast<size_t>(slot) * 4u);
  for (uint32_t i = slot; i < obj.count; ++i) {
    const uint32_t old_end = binary_codec::DecodeU32Le(
        obj.bin.data() + obj.val_offs_pos + static_cast<size_t>(i) * 4u);
    const auto shifted =
        static_cast<uint32_t>(static_cast<int64_t>(old_end) + delta);
    binary_codec::AppendU32Le(&out, shifted);
  }

  // Copy untouched key payload verbatim.
  out.append(obj.bin.data() + obj.keys_start, key_bytes);

  // Splice value payload: prefix + new_val + suffix.
  out.append(obj.bin.data() + obj.vals_start, old_val_start);
  out.append(new_val);
  out.append(obj.bin.data() + obj.vals_start + old_val_end,
             old_total_vals - old_val_end);
  return out;
}

// Inserts a brand-new `(new_key, new_val)` entry at sorted position `pos` in
// `obj`, copying untouched keys and values in at most 2 bulk memcpys each.
[[nodiscard]] std::string RebuildObjectInsertAt(
    const detail::BinaryObjectView& obj, uint32_t pos, std::string_view new_key,
    std::string_view new_val) {
  const uint32_t new_count = obj.count + 1u;
  const size_t old_key_bytes = obj.vals_start - obj.keys_start;
  const size_t old_val_bytes = obj.bin.size() - obj.vals_start;
  const size_t key_split =
      (pos == 0)
          ? 0u
          : static_cast<size_t>(binary_codec::DecodeU32Le(
                obj.bin.data() + 5u + static_cast<size_t>(pos - 1u) * 4u));
  const size_t val_split = (pos == 0)
                               ? 0u
                               : static_cast<size_t>(binary_codec::DecodeU32Le(
                                     obj.bin.data() + obj.val_offs_pos +
                                     static_cast<size_t>(pos - 1u) * 4u));

  std::string out;
  out.reserve(5u + static_cast<size_t>(new_count) * 8u + old_key_bytes +
              new_key.size() + old_val_bytes + new_val.size());

  out.push_back(static_cast<char>(BinaryTag::kObject));
  binary_codec::AppendU32Le(&out, new_count);

  // Key end offsets: `[0..pos)` verbatim, inserted entry, `[pos..count)` + len.
  out.append(obj.bin.data() + 5u, static_cast<size_t>(pos) * 4u);
  binary_codec::AppendU32Le(&out,
                            static_cast<uint32_t>(key_split + new_key.size()));
  for (uint32_t i = pos; i < obj.count; ++i) {
    const uint32_t old_end = binary_codec::DecodeU32Le(
        obj.bin.data() + 5u + static_cast<size_t>(i) * 4u);
    binary_codec::AppendU32Le(&out,
                              old_end + static_cast<uint32_t>(new_key.size()));
  }

  // Value end offsets: `[0..pos)` verbatim, inserted entry, `[pos..count)` +
  // len.
  out.append(obj.bin.data() + obj.val_offs_pos, static_cast<size_t>(pos) * 4u);
  binary_codec::AppendU32Le(&out,
                            static_cast<uint32_t>(val_split + new_val.size()));
  for (uint32_t i = pos; i < obj.count; ++i) {
    const uint32_t old_end = binary_codec::DecodeU32Le(
        obj.bin.data() + obj.val_offs_pos + static_cast<size_t>(i) * 4u);
    binary_codec::AppendU32Le(&out,
                              old_end + static_cast<uint32_t>(new_val.size()));
  }

  // Splice keys and values in two contiguous runs each.
  out.append(obj.bin.data() + obj.keys_start, key_split);
  out.append(new_key);
  out.append(obj.bin.data() + obj.keys_start + key_split,
             old_key_bytes - key_split);

  out.append(obj.bin.data() + obj.vals_start, val_split);
  out.append(new_val);
  out.append(obj.bin.data() + obj.vals_start + val_split,
             old_val_bytes - val_split);
  return out;
}

// Deletes existing slot `slot` from `obj`, copying untouched keys and values in
// at most 2 bulk memcpys each.
[[nodiscard]] std::string RebuildObjectDeleteSlot(
    const detail::BinaryObjectView& obj, uint32_t slot) {
  if (obj.count == 1u) {
    return std::string(kBinaryEmptyObjectSlice);
  }

  const uint32_t new_count = obj.count - 1u;
  const size_t key_start =
      (slot == 0)
          ? 0u
          : static_cast<size_t>(binary_codec::DecodeU32Le(
                obj.bin.data() + 5u + static_cast<size_t>(slot - 1u) * 4u));
  const size_t key_end = static_cast<size_t>(binary_codec::DecodeU32Le(
      obj.bin.data() + 5u + static_cast<size_t>(slot) * 4u));
  const size_t key_len = key_end - key_start;

  const size_t val_start = (slot == 0)
                               ? 0u
                               : static_cast<size_t>(binary_codec::DecodeU32Le(
                                     obj.bin.data() + obj.val_offs_pos +
                                     static_cast<size_t>(slot - 1u) * 4u));
  const size_t val_end = static_cast<size_t>(binary_codec::DecodeU32Le(
      obj.bin.data() + obj.val_offs_pos + static_cast<size_t>(slot) * 4u));
  const size_t val_len = val_end - val_start;

  const size_t old_key_bytes = obj.vals_start - obj.keys_start;
  const size_t old_val_bytes = obj.bin.size() - obj.vals_start;

  std::string out;
  out.reserve(5u + static_cast<size_t>(new_count) * 8u +
              (old_key_bytes - key_len) + (old_val_bytes - val_len));

  out.push_back(static_cast<char>(BinaryTag::kObject));
  binary_codec::AppendU32Le(&out, new_count);

  out.append(obj.bin.data() + 5u, static_cast<size_t>(slot) * 4u);
  for (uint32_t i = slot + 1u; i < obj.count; ++i) {
    const uint32_t old_end = binary_codec::DecodeU32Le(
        obj.bin.data() + 5u + static_cast<size_t>(i) * 4u);
    binary_codec::AppendU32Le(&out, old_end - static_cast<uint32_t>(key_len));
  }

  out.append(obj.bin.data() + obj.val_offs_pos, static_cast<size_t>(slot) * 4u);
  for (uint32_t i = slot + 1u; i < obj.count; ++i) {
    const uint32_t old_end = binary_codec::DecodeU32Le(
        obj.bin.data() + obj.val_offs_pos + static_cast<size_t>(i) * 4u);
    binary_codec::AppendU32Le(&out, old_end - static_cast<uint32_t>(val_len));
  }

  out.append(obj.bin.data() + obj.keys_start, key_start);
  out.append(obj.bin.data() + obj.keys_start + key_end,
             old_key_bytes - key_end);

  out.append(obj.bin.data() + obj.vals_start, val_start);
  out.append(obj.bin.data() + obj.vals_start + val_end,
             old_val_bytes - val_end);
  return out;
}

// Replaces element at `slot` inside `arr` with `new_elem` using at most 2 bulk
// memcpys for untouched elements.
[[nodiscard]] std::string RebuildArrayReplaceSlot(
    const detail::BinaryArrayView& arr, uint32_t slot,
    std::string_view new_elem) {
  const size_t old_start =
      (slot == 0)
          ? 0u
          : static_cast<size_t>(binary_codec::DecodeU32Le(
                arr.bin.data() + 5u + static_cast<size_t>(slot - 1u) * 4u));
  const size_t old_end = static_cast<size_t>(binary_codec::DecodeU32Le(
      arr.bin.data() + 5u + static_cast<size_t>(slot) * 4u));
  const size_t old_len = old_end - old_start;
  const size_t old_payload = arr.bin.size() - arr.payload_start;
  const int64_t delta =
      static_cast<int64_t>(new_elem.size()) - static_cast<int64_t>(old_len);

  std::string out;
  out.reserve(arr.payload_start + old_payload - old_len + new_elem.size());

  out.append(arr.bin.data(), 5u + static_cast<size_t>(slot) * 4u);
  for (uint32_t i = slot; i < arr.count; ++i) {
    const uint32_t prev_end = binary_codec::DecodeU32Le(
        arr.bin.data() + 5u + static_cast<size_t>(i) * 4u);
    const auto shifted =
        static_cast<uint32_t>(static_cast<int64_t>(prev_end) + delta);
    binary_codec::AppendU32Le(&out, shifted);
  }

  out.append(arr.bin.data() + arr.payload_start, old_start);
  out.append(new_elem);
  out.append(arr.bin.data() + arr.payload_start + old_end,
             old_payload - old_end);
  return out;
}

// Inserts `new_elem` at position `pos` (`0 <= pos <= arr.count`) in `arr`.
[[nodiscard]] std::string RebuildArrayInsertAt(
    const detail::BinaryArrayView& arr, uint32_t pos,
    std::string_view new_elem) {
  const uint32_t new_count = arr.count + 1u;
  const size_t old_payload = arr.bin.size() - arr.payload_start;
  const size_t split =
      (pos == 0)
          ? 0u
          : static_cast<size_t>(binary_codec::DecodeU32Le(
                arr.bin.data() + 5u + static_cast<size_t>(pos - 1u) * 4u));

  std::string out;
  out.reserve(5u + static_cast<size_t>(new_count) * 4u + old_payload +
              new_elem.size());

  out.push_back(static_cast<char>(BinaryTag::kArray));
  binary_codec::AppendU32Le(&out, new_count);

  out.append(arr.bin.data() + 5u, static_cast<size_t>(pos) * 4u);
  binary_codec::AppendU32Le(&out,
                            static_cast<uint32_t>(split + new_elem.size()));
  for (uint32_t i = pos; i < arr.count; ++i) {
    const uint32_t old_end = binary_codec::DecodeU32Le(
        arr.bin.data() + 5u + static_cast<size_t>(i) * 4u);
    binary_codec::AppendU32Le(&out,
                              old_end + static_cast<uint32_t>(new_elem.size()));
  }

  out.append(arr.bin.data() + arr.payload_start, split);
  out.append(new_elem);
  out.append(arr.bin.data() + arr.payload_start + split, old_payload - split);
  return out;
}

// Deletes element `slot` from `arr` using at most 2 bulk memcpys.
[[nodiscard]] std::string RebuildArrayDeleteSlot(
    const detail::BinaryArrayView& arr, uint32_t slot) {
  if (arr.count == 1u) {
    return std::string(kBinaryEmptyArraySlice);
  }

  const uint32_t new_count = arr.count - 1u;
  const size_t start =
      (slot == 0)
          ? 0u
          : static_cast<size_t>(binary_codec::DecodeU32Le(
                arr.bin.data() + 5u + static_cast<size_t>(slot - 1u) * 4u));
  const size_t end = static_cast<size_t>(binary_codec::DecodeU32Le(
      arr.bin.data() + 5u + static_cast<size_t>(slot) * 4u));
  const size_t elem_len = end - start;
  const size_t old_payload = arr.bin.size() - arr.payload_start;

  std::string out;
  out.reserve(5u + static_cast<size_t>(new_count) * 4u +
              (old_payload - elem_len));

  out.push_back(static_cast<char>(BinaryTag::kArray));
  binary_codec::AppendU32Le(&out, new_count);

  out.append(arr.bin.data() + 5u, static_cast<size_t>(slot) * 4u);
  for (uint32_t i = slot + 1u; i < arr.count; ++i) {
    const uint32_t old_end = binary_codec::DecodeU32Le(
        arr.bin.data() + 5u + static_cast<size_t>(i) * 4u);
    binary_codec::AppendU32Le(&out, old_end - static_cast<uint32_t>(elem_len));
  }

  out.append(arr.bin.data() + arr.payload_start, start);
  out.append(arr.bin.data() + arr.payload_start + end, old_payload - end);
  return out;
}

// Extends `arr` to length `target_idx + 1` (`target_idx >= arr.count`) by
// padding `[arr.count .. target_idx - 1]` with JSON `null` (`[0x01]`) and
// placing `new_elem` at `target_idx`.
[[nodiscard]] std::string RebuildArrayExtendWithNulls(
    const detail::BinaryArrayView& arr, uint32_t target_idx,
    std::string_view new_elem) {
  const uint32_t pad_count = target_idx - arr.count;
  const uint32_t new_count = target_idx + 1u;
  const size_t old_payload = arr.bin.size() - arr.payload_start;

  std::string out;
  out.reserve(5u + static_cast<size_t>(new_count) * 4u + old_payload +
              pad_count + new_elem.size());

  out.push_back(static_cast<char>(BinaryTag::kArray));
  binary_codec::AppendU32Le(&out, new_count);

  out.append(arr.bin.data() + 5u, static_cast<size_t>(arr.count) * 4u);
  auto acc = static_cast<uint32_t>(old_payload);
  for (uint32_t i = 0; i < pad_count; ++i) {
    acc += 1u;
    binary_codec::AppendU32Le(&out, acc);
  }
  acc += static_cast<uint32_t>(new_elem.size());
  binary_codec::AppendU32Le(&out, acc);

  out.append(arr.bin.data() + arr.payload_start, old_payload);
  out.append(pad_count, kBinaryNullByte);
  out.append(new_elem);
  return out;
}

// -----------------------------------------------------------------------------
// Recursive Single-Path Zero-DOM Mutators (Set / Insert / DeletePath)
// -----------------------------------------------------------------------------

enum class SinglePathMode : uint8_t {
  kSet = 0,
  kInsert = 1,
};

// Recursively traverses `cur_bin` along `path[idx..]` and returns a newly
// built binary buffer when modified, or `std::nullopt` when the path was a
// no-op (avoiding unnecessary parent rebuilds on misses).
[[nodiscard]] Result<std::optional<std::string>> ApplySinglePathRec(
    std::string_view cur_bin, std::span<const std::string> path, size_t idx,
    std::string_view new_val_bin, SinglePathMode mode, bool flag_bool) {
  if (cur_bin.empty() || idx >= path.size()) {
    return std::optional<std::string>{std::nullopt};
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(cur_bin[0]));
  const std::string_view step = path[idx];
  const bool is_leaf = (idx + 1u == path.size());

  if (tag == BinaryTag::kObject) {
    detail::BinaryObjectView ov;
    if (!detail::ReadBinaryObjectView(cur_bin, &ov)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object");
    }

    const ObjectFindResult found = FindObjectSlot(ov, step);
    if (is_leaf) {
      if (mode == SinglePathMode::kSet) {
        if (found.found) {
          if (Status st = CheckSpliceDepth(idx + 1u, new_val_bin); !st.ok()) {
            return st;
          }
          return std::optional<std::string>(
              RebuildObjectReplaceSlot(ov, found.slot, new_val_bin));
        }
        if (!flag_bool) {
          return std::optional<std::string>{std::nullopt};
        }
        if (Status st = CheckNoNulByte(step); !st.ok()) {
          return st;
        }
        if (Status st = CheckSpliceDepth(idx + 1u, new_val_bin); !st.ok()) {
          return st;
        }
        return std::optional<std::string>(
            RebuildObjectInsertAt(ov, found.slot, step, new_val_bin));
      }

      // `jsonb_insert`: never overwrite an existing object key.
      if (found.found) {
        return std::optional<std::string>{std::nullopt};
      }
      if (Status st = CheckNoNulByte(step); !st.ok()) {
        return st;
      }
      if (Status st = CheckSpliceDepth(idx + 1u, new_val_bin); !st.ok()) {
        return st;
      }
      return std::optional<std::string>(
          RebuildObjectInsertAt(ov, found.slot, step, new_val_bin));
    }

    // Intermediate object step: must already exist for `jsonb_set`/`insert`.
    if (!found.found) {
      return std::optional<std::string>{std::nullopt};
    }

    std::string_view child_slice;
    if (!ov.TryVal(found.slot, &child_slice)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object value");
    }

    auto child_res = ApplySinglePathRec(child_slice, path, idx + 1u,
                                        new_val_bin, mode, flag_bool);
    if (!child_res.ok()) {
      return child_res.status();
    }
    if (!child_res.value().has_value()) {
      return std::optional<std::string>{std::nullopt};
    }

    return std::optional<std::string>(
        RebuildObjectReplaceSlot(ov, found.slot, *child_res.value()));
  }

  if (tag == BinaryTag::kArray) {
    detail::BinaryArrayView av;
    if (!detail::ReadBinaryArrayView(cur_bin, &av)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array");
    }

    int64_t arr_idx = 0;
    if (!ParseSignedInt64(step, &arr_idx)) {
      return std::optional<std::string>{std::nullopt};
    }

    const int64_t len = static_cast<int64_t>(av.count);
    const int64_t resolved = (arr_idx < 0) ? (len + arr_idx) : arr_idx;

    if (is_leaf) {
      if (mode == SinglePathMode::kSet) {
        if (resolved >= 0 && resolved < len) {
          if (Status st = CheckSpliceDepth(idx + 1u, new_val_bin); !st.ok()) {
            return st;
          }
          return std::optional<std::string>(RebuildArrayReplaceSlot(
              av, static_cast<uint32_t>(resolved), new_val_bin));
        }

        if (!flag_bool) {
          return std::optional<std::string>{std::nullopt};
        }

        if (Status st = CheckSpliceDepth(idx + 1u, new_val_bin); !st.ok()) {
          return st;
        }
        const uint32_t insert_pos = (resolved < 0) ? 0u : av.count;
        return std::optional<std::string>(
            RebuildArrayInsertAt(av, insert_pos, new_val_bin));
      }

      // `jsonb_insert` on array: resolve insertion slot with `insert_after`.
      if (Status st = CheckSpliceDepth(idx + 1u, new_val_bin); !st.ok()) {
        return st;
      }

      uint32_t insert_pos = 0;
      if (arr_idx >= 0) {
        if (arr_idx >= len) {
          insert_pos = av.count;
        } else {
          insert_pos = static_cast<uint32_t>(arr_idx) + (flag_bool ? 1u : 0u);
        }
      } else {
        // Negative index: `-1` refers to `len - 1`. With `insert_after=true`,
        // `-1` appends at `len`; `< -len` clamps to `0` (before first element).
        if (resolved < 0) {
          insert_pos = 0u;
        } else {
          insert_pos = static_cast<uint32_t>(resolved) + (flag_bool ? 1u : 0u);
        }
      }

      return std::optional<std::string>(
          RebuildArrayInsertAt(av, insert_pos, new_val_bin));
    }

    // Intermediate array step: must exist within bounds.
    if (resolved < 0 || resolved >= len) {
      return std::optional<std::string>{std::nullopt};
    }

    std::string_view child_slice;
    if (!av.TryElem(static_cast<uint32_t>(resolved), &child_slice)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array element");
    }

    auto child_res = ApplySinglePathRec(child_slice, path, idx + 1u,
                                        new_val_bin, mode, flag_bool);
    if (!child_res.ok()) {
      return child_res.status();
    }
    if (!child_res.value().has_value()) {
      return std::optional<std::string>{std::nullopt};
    }

    return std::optional<std::string>(RebuildArrayReplaceSlot(
        av, static_cast<uint32_t>(resolved), *child_res.value()));
  }

  // Scalar or `null` cannot be traversed.
  return std::optional<std::string>{std::nullopt};
}

[[nodiscard]] Result<std::optional<std::string>> ApplyDeletePathRec(
    std::string_view cur_bin, std::span<const std::string> path, size_t idx) {
  if (cur_bin.empty() || idx >= path.size()) {
    return std::optional<std::string>{std::nullopt};
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(cur_bin[0]));
  const std::string_view step = path[idx];
  const bool is_leaf = (idx + 1u == path.size());

  if (tag == BinaryTag::kObject) {
    detail::BinaryObjectView ov;
    if (!detail::ReadBinaryObjectView(cur_bin, &ov)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object");
    }

    const ObjectFindResult found = FindObjectSlot(ov, step);
    if (!found.found) {
      return std::optional<std::string>{std::nullopt};
    }

    if (is_leaf) {
      return std::optional<std::string>(
          RebuildObjectDeleteSlot(ov, found.slot));
    }

    std::string_view child_slice;
    if (!ov.TryVal(found.slot, &child_slice)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object value");
    }

    auto child_res = ApplyDeletePathRec(child_slice, path, idx + 1u);
    if (!child_res.ok()) {
      return child_res.status();
    }
    if (!child_res.value().has_value()) {
      return std::optional<std::string>{std::nullopt};
    }

    return std::optional<std::string>(
        RebuildObjectReplaceSlot(ov, found.slot, *child_res.value()));
  }

  if (tag == BinaryTag::kArray) {
    detail::BinaryArrayView av;
    if (!detail::ReadBinaryArrayView(cur_bin, &av)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array");
    }

    int64_t arr_idx = 0;
    if (!ParseSignedInt64(step, &arr_idx)) {
      return std::optional<std::string>{std::nullopt};
    }

    const int64_t len = static_cast<int64_t>(av.count);
    const int64_t resolved = (arr_idx < 0) ? (len + arr_idx) : arr_idx;
    if (resolved < 0 || resolved >= len) {
      return std::optional<std::string>{std::nullopt};
    }

    if (is_leaf) {
      return std::optional<std::string>(
          RebuildArrayDeleteSlot(av, static_cast<uint32_t>(resolved)));
    }

    std::string_view child_slice;
    if (!av.TryElem(static_cast<uint32_t>(resolved), &child_slice)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array element");
    }

    auto child_res = ApplyDeletePathRec(child_slice, path, idx + 1u);
    if (!child_res.ok()) {
      return child_res.status();
    }
    if (!child_res.value().has_value()) {
      return std::optional<std::string>{std::nullopt};
    }

    return std::optional<std::string>(RebuildArrayReplaceSlot(
        av, static_cast<uint32_t>(resolved), *child_res.value()));
  }

  return std::optional<std::string>{std::nullopt};
}

// -----------------------------------------------------------------------------
// Batched Multi-Path PG 14+ Subscript Assignment Engine
// -----------------------------------------------------------------------------

// Lightweight view into a single subscript patch suffix `[step_offset .. end)`.
struct ActiveSubscriptPatch {
  const JsonbSubscriptPatch* patch = nullptr;
  size_t step_offset = 0;

  [[nodiscard]] const JsonbPathStep& Step() const noexcept {
    return patch->path[step_offset];
  }
  [[nodiscard]] bool IsLeaf() const noexcept {
    return step_offset + 1u == patch->path.size();
  }
  [[nodiscard]] std::string_view ReplacementSlice() const noexcept {
    return patch->val_is_sql_null ? kBinaryNullSlice : patch->new_val_bin;
  }
};

// Recursively applies one or more subscript patches (in strict left-to-right
// order) onto `cur_bin` (or `std::nullopt` when auto-creating a missing
// container) at nesting `depth`, rebuilding each touched container at most
// once.
[[nodiscard]] Result<std::string> ApplySubscriptBatchRec(
    std::optional<std::string_view> cur_bin,
    std::span<const ActiveSubscriptPatch> patches, size_t depth) {
  if (depth > kMaxNestingDepth) {
    return Status::Errorf(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "jsonb nesting depth exceeds maximum allowed depth of {}",
        kMaxNestingDepth);
  }
  if (patches.empty()) {
    return cur_bin.has_value() ? std::string(*cur_bin)
                               : std::string(kBinaryEmptyObjectSlice);
  }

  // Determine effective container slice: when `cur_bin` is absent (SQL NULL
  // column or missing intermediate node), auto-initialize based on the first
  // patch's subscript type (`[]` for integer-typed subscript, `{}` otherwise).
  std::string_view effective_bin;
  if (!cur_bin.has_value()) {
    effective_bin = patches[0].Step().is_int_typed ? kBinaryEmptyArraySlice
                                                   : kBinaryEmptyObjectSlice;
  } else {
    effective_bin = *cur_bin;
  }

  if (effective_bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB slice");
  }

  const auto tag =
      static_cast<BinaryTag>(static_cast<uint8_t>(effective_bin[0]));

  // Scalar or JSON `null` cannot accept subscript assignment (PG 14+ `22023`).
  if (tag != BinaryTag::kObject && tag != BinaryTag::kArray) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot set path in scalar");
  }

  // ---- Branch 1: Target container is a Binary JSONB Object ------------------
  if (tag == BinaryTag::kObject) {
    detail::BinaryObjectView ov;
    if (!detail::ReadBinaryObjectView(effective_bin, &ov)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object");
    }

    // Fast path for single leaf patch on an object (zero extra map/vector).
    if (patches.size() == 1u && patches[0].IsLeaf()) {
      const std::string_view key = patches[0].Step().key;
      const std::string_view val = patches[0].ReplacementSlice();
      if (Status st = CheckNoNulByte(key); !st.ok()) {
        return st;
      }
      if (Status st = CheckSpliceDepth(depth + 1u, val); !st.ok()) {
        return st;
      }

      const ObjectFindResult found = FindObjectSlot(ov, key);
      if (found.found) {
        return RebuildObjectReplaceSlot(ov, found.slot, val);
      }
      return RebuildObjectInsertAt(ov, found.slot, key, val);
    }

    // Coalesce multi-path edits by key while strictly preserving left-to-right
    // semantics when later patches overwrite or descend into an earlier patch
    // on the same key.
    struct ObjectKeyPending {
      std::string key;
      bool has_owned_replace = false;
      std::string owned_replace;
      std::vector<ActiveSubscriptPatch> sub_patches;
    };

    ankerl::unordered_dense::map<std::string_view, size_t> key_to_idx;
    std::vector<ObjectKeyPending> pending;
    pending.reserve(patches.size());

    for (const ActiveSubscriptPatch& p : patches) {
      const std::string_view k = p.Step().key;
      if (Status st = CheckNoNulByte(k); !st.ok()) {
        return st;
      }

      size_t slot_idx = 0;
      auto it = key_to_idx.find(k);
      if (it == key_to_idx.end()) {
        slot_idx = pending.size();
        ObjectKeyPending entry;
        entry.key = std::string(k);
        pending.push_back(std::move(entry));
        key_to_idx.emplace(pending[slot_idx].key, slot_idx);
      } else {
        slot_idx = it->second;
      }

      ObjectKeyPending& target = pending[slot_idx];
      if (p.IsLeaf()) {
        // Preserve strict left-to-right error semantics: if earlier patches
        // targeted children under `k`, validate them against the existing slot
        // value before letting this leaf overwrite supersede them.
        if (!target.sub_patches.empty()) {
          const ObjectFindResult existing = FindObjectSlot(ov, target.key);
          std::optional<std::string_view> child_bin;
          if (existing.found) {
            std::string_view existing_val;
            if (!ov.TryVal(existing.slot, &existing_val)) {
              return Status::Error(SqlState::INTERNAL_ERROR,
                                   "corrupt binary JSONB object value");
            }
            child_bin = existing_val;
          }
          auto validate_res =
              ApplySubscriptBatchRec(child_bin, target.sub_patches, depth + 1u);
          if (!validate_res.ok()) {
            return validate_res.status();
          }
        }

        // A later leaf assignment on `k` supersedes any earlier edits under `k`.
        const std::string_view repl = p.ReplacementSlice();
        if (Status st = CheckSpliceDepth(depth + 1u, repl); !st.ok()) {
          return st;
        }
        target.sub_patches.clear();
        target.has_owned_replace = true;
        target.owned_replace.assign(repl.data(), repl.size());
      } else if (target.has_owned_replace) {
        // Descending into a newly-assigned value from an earlier patch in the
        // same statement (e.g., `SET doc['a'] = '{"x":1}', doc['a']['y'] = '2'`).
        ActiveSubscriptPatch child_p{p.patch, p.step_offset + 1u};
        auto updated = ApplySubscriptBatchRec(
            std::string_view(target.owned_replace),
            std::span<const ActiveSubscriptPatch>(&child_p, 1u), depth + 1u);
        if (!updated.ok()) {
          return updated.status();
        }
        target.owned_replace = std::move(updated.value());
      } else {
        target.sub_patches.push_back(
            ActiveSubscriptPatch{p.patch, p.step_offset + 1u});
      }
    }

    // Resolve every pending key's final binary value slice (without touching
    // any unaffected sibling keys in `ov`).
    std::vector<std::pair<std::string_view, std::string_view>> sorted_edits;
    sorted_edits.reserve(pending.size());

    for (ObjectKeyPending& entry : pending) {
      if (!entry.has_owned_replace) {
        const ObjectFindResult found = FindObjectSlot(ov, entry.key);
        std::optional<std::string_view> child_bin;
        if (found.found) {
          std::string_view existing_val;
          if (!ov.TryVal(found.slot, &existing_val)) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "corrupt binary JSONB object value");
          }
          child_bin = existing_val;
        }

        auto child_res =
            ApplySubscriptBatchRec(child_bin, entry.sub_patches, depth + 1u);
        if (!child_res.ok()) {
          return child_res.status();
        }
        entry.owned_replace = std::move(child_res.value());
        entry.has_owned_replace = true;
      }

      sorted_edits.emplace_back(std::string_view(entry.key),
                                std::string_view(entry.owned_replace));
    }

    // Single-key fast path avoids building a full merged vector when `ov` is
    // large and only one key was touched by nested/overlapping patches.
    if (sorted_edits.size() == 1u) {
      const ObjectFindResult found = FindObjectSlot(ov, sorted_edits[0].first);
      if (found.found) {
        return RebuildObjectReplaceSlot(ov, found.slot, sorted_edits[0].second);
      }
      return RebuildObjectInsertAt(ov, found.slot, sorted_edits[0].first,
                                   sorted_edits[0].second);
    }

    // Sort pending key edits in PG `(key.size(), memcmp(key))` order and
    // two-pointer merge with `ov` in a single pass.
    std::sort(sorted_edits.begin(), sorted_edits.end(),
              [](const auto& a, const auto& b) noexcept {
                return PgJsonbKeyLess(a.first, b.first);
              });

    std::vector<std::pair<std::string_view, std::string_view>> merged;
    merged.reserve(ov.count + sorted_edits.size());

    uint32_t oi = 0;
    size_t ei = 0;
    while (oi < ov.count && ei < sorted_edits.size()) {
      std::string_view ok;
      std::string_view oval;
      if (!ov.TryKey(oi, &ok) || !ov.TryVal(oi, &oval)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt binary JSONB object entry");
      }

      const std::string_view ek = sorted_edits[ei].first;
      if (PgJsonbKeyLess(ok, ek)) {
        merged.emplace_back(ok, oval);
        ++oi;
      } else if (PgJsonbKeyLess(ek, ok)) {
        merged.emplace_back(ek, sorted_edits[ei].second);
        ++ei;
      } else {
        merged.emplace_back(ek, sorted_edits[ei].second);
        ++oi;
        ++ei;
      }
    }

    while (oi < ov.count) {
      std::string_view ok;
      std::string_view oval;
      if (!ov.TryKey(oi, &ok) || !ov.TryVal(oi, &oval)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt binary JSONB object entry");
      }
      merged.emplace_back(ok, oval);
      ++oi;
    }

    while (ei < sorted_edits.size()) {
      merged.emplace_back(sorted_edits[ei]);
      ++ei;
    }

    return EmitBinaryObjectFromSortedSlices(merged);
  }

  // ---- Branch 2: Target container is a Binary JSONB Array -------------------
  detail::BinaryArrayView av;
  if (!detail::ReadBinaryArrayView(effective_bin, &av)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt binary JSONB array");
  }

  // Resolve a subscript step into a signed 64-bit array index, rejecting
  // non-integer text keys into arrays with PG `22023`.
  auto parse_array_step = [](const JsonbPathStep& s) -> Result<int64_t> {
    if (s.is_int_typed) {
      return s.int_val;
    }
    int64_t parsed = 0;
    if (!ParseSignedInt64(s.key, &parsed)) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "jsonb subscript \"{}\" is not a valid integer for array assignment",
          s.key);
    }
    return parsed;
  };

  // Single-patch fast path on an array: direct O(1)-copy rebuild without
  // materializing a slot vector for untouched elements.
  if (patches.size() == 1u) {
    auto idx_res = parse_array_step(patches[0].Step());
    if (!idx_res.ok()) {
      return idx_res.status();
    }

    const int64_t raw_idx = idx_res.value();
    const int64_t len = static_cast<int64_t>(av.count);
    const int64_t resolved = (raw_idx < 0) ? (len + raw_idx) : raw_idx;

    if (resolved >= len &&
        static_cast<uint64_t>(resolved) >= kMaxSubscriptArrayExpand) {
      return Status::Errorf(
          SqlState::PROGRAM_LIMIT_EXCEEDED,
          "jsonb array subscript {} exceeds maximum expansion limit of {}",
          resolved, kMaxSubscriptArrayExpand);
    }

    std::string owned_child;
    std::string_view new_elem;

    if (patches[0].IsLeaf()) {
      new_elem = patches[0].ReplacementSlice();
      if (Status st = CheckSpliceDepth(depth + 1u, new_elem); !st.ok()) {
        return st;
      }
    } else {
      std::optional<std::string_view> child_bin;
      if (resolved >= 0 && resolved < len) {
        std::string_view existing_elem;
        if (!av.TryElem(static_cast<uint32_t>(resolved), &existing_elem)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "corrupt binary JSONB array element");
        }
        child_bin = existing_elem;
      }

      ActiveSubscriptPatch child_p{patches[0].patch,
                                   patches[0].step_offset + 1u};
      auto child_res = ApplySubscriptBatchRec(
          child_bin, std::span<const ActiveSubscriptPatch>(&child_p, 1u),
          depth + 1u);
      if (!child_res.ok()) {
        return child_res.status();
      }
      owned_child = std::move(child_res.value());
      new_elem = owned_child;
    }

    if (resolved < 0) {
      return RebuildArrayInsertAt(av, 0u, new_elem);
    }
    if (resolved < len) {
      return RebuildArrayReplaceSlot(av, static_cast<uint32_t>(resolved),
                                     new_elem);
    }
    return RebuildArrayExtendWithNulls(av, static_cast<uint32_t>(resolved),
                                       new_elem);
  }

  // Multi-patch array path: maintain a shallow slot table of `std::string_view`
  // slices (never descending into untouched elements!) plus an arena owning
  // newly rebuilt child slices so negative indices and expansions compose in
  // exact left-to-right order, emitting the final binary array strictly once.
  std::vector<std::string_view> slots(av.count);
  for (uint32_t i = 0; i < av.count; ++i) {
    if (!av.TryElem(i, &slots[i])) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array element");
    }
  }

  std::vector<std::unique_ptr<std::string>> arena;
  arena.reserve(patches.size());

  for (const ActiveSubscriptPatch& p : patches) {
    auto idx_res = parse_array_step(p.Step());
    if (!idx_res.ok()) {
      return idx_res.status();
    }

    const int64_t raw_idx = idx_res.value();
    const int64_t len = static_cast<int64_t>(slots.size());
    const int64_t resolved = (raw_idx < 0) ? (len + raw_idx) : raw_idx;

    if (resolved >= len &&
        static_cast<uint64_t>(resolved) >= kMaxSubscriptArrayExpand) {
      return Status::Errorf(
          SqlState::PROGRAM_LIMIT_EXCEEDED,
          "jsonb array subscript {} exceeds maximum expansion limit of {}",
          resolved, kMaxSubscriptArrayExpand);
    }

    std::string_view new_elem;
    if (p.IsLeaf()) {
      new_elem = p.ReplacementSlice();
      if (Status st = CheckSpliceDepth(depth + 1u, new_elem); !st.ok()) {
        return st;
      }
    } else {
      std::optional<std::string_view> child_bin;
      if (resolved >= 0 && resolved < len) {
        child_bin = slots[static_cast<size_t>(resolved)];
      }
      ActiveSubscriptPatch child_p{p.patch, p.step_offset + 1u};
      auto child_res = ApplySubscriptBatchRec(
          child_bin, std::span<const ActiveSubscriptPatch>(&child_p, 1u),
          depth + 1u);
      if (!child_res.ok()) {
        return child_res.status();
      }
      arena.push_back(
          std::make_unique<std::string>(std::move(child_res.value())));
      new_elem = *arena.back();
    }

    if (resolved < 0) {
      slots.insert(slots.begin(), new_elem);
    } else if (resolved < len) {
      slots[static_cast<size_t>(resolved)] = new_elem;
    } else {
      slots.resize(static_cast<size_t>(resolved) + 1u, kBinaryNullSlice);
      slots[static_cast<size_t>(resolved)] = new_elem;
    }
  }

  return EmitBinaryArrayFromSlices(slots);
}

}  // namespace

// -----------------------------------------------------------------------------
// Zero-Copy Binary Container Inspection Helpers
// -----------------------------------------------------------------------------

Result<uint32_t> BinaryArrayCount(std::string_view bin) {
  if (bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB value");
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag != BinaryTag::kArray) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "cannot extract elements from a {}",
                          (tag == BinaryTag::kObject) ? "object" : "scalar");
  }

  detail::BinaryArrayView av;
  if (!detail::ReadBinaryArrayView(bin, &av)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt binary JSONB array");
  }
  return av.count;
}

bool BinaryArrayElementAt(std::string_view bin, uint32_t idx,
                          std::string_view* elem_out) noexcept {
  if (elem_out == nullptr) {
    return false;
  }

  detail::BinaryArrayView av;
  if (!detail::ReadBinaryArrayView(bin, &av)) {
    return false;
  }
  return av.TryElem(idx, elem_out);
}

Result<uint32_t> BinaryObjectCount(std::string_view bin) {
  if (bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB value");
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  if (tag != BinaryTag::kObject) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "cannot deconstruct a {}",
                          (tag == BinaryTag::kArray) ? "array" : "scalar");
  }

  detail::BinaryObjectView ov;
  if (!detail::ReadBinaryObjectView(bin, &ov)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt binary JSONB object");
  }
  return ov.count;
}

bool BinaryObjectEntryAt(std::string_view bin, uint32_t idx,
                         std::string_view* key_out,
                         std::string_view* val_out) noexcept {
  detail::BinaryObjectView ov;
  if (!detail::ReadBinaryObjectView(bin, &ov)) {
    return false;
  }

  std::string_view k;
  std::string_view v;
  if (!ov.TryKey(idx, &k) || !ov.TryVal(idx, &v)) {
    return false;
  }
  if (key_out != nullptr) {
    *key_out = k;
  }
  if (val_out != nullptr) {
    *val_out = v;
  }
  return true;
}

// -----------------------------------------------------------------------------
// Public Zero-DOM Binary Mutation Entrypoints
// -----------------------------------------------------------------------------

Result<std::string> BinaryJsonbSet(std::string_view target_bin,
                                   std::span<const std::string> path,
                                   std::string_view new_val_bin,
                                   bool create_if_missing) {
  if (path.empty()) {
    return std::string(target_bin);
  }

  auto res = ApplySinglePathRec(target_bin, path, 0u, new_val_bin,
                                SinglePathMode::kSet, create_if_missing);
  if (!res.ok()) {
    return res.status();
  }
  if (!res.value().has_value()) {
    return std::string(target_bin);
  }
  return std::move(*res.value());
}

Result<std::string> BinaryJsonbSetLax(
    std::string_view target_bin, std::span<const std::string> path,
    std::optional<std::string_view> new_val_bin, bool create_if_missing,
    JsonbNullTreatment null_treatment) {
  if (new_val_bin.has_value()) {
    return BinaryJsonbSet(target_bin, path, *new_val_bin, create_if_missing);
  }

  switch (null_treatment) {
    case JsonbNullTreatment::kUseJsonNull:
      return BinaryJsonbSet(target_bin, path, kBinaryNullSlice,
                            create_if_missing);

    case JsonbNullTreatment::kRaiseException:
      return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                           "JSON value must not be null");

    case JsonbNullTreatment::kReturnTarget:
      return std::string(target_bin);

    case JsonbNullTreatment::kDeleteKey:
      return BinaryJsonbDeletePath(target_bin, path);
  }

  return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                       "invalid null_value_treatment for jsonb_set_lax");
}

Result<std::string> BinaryJsonbInsert(std::string_view target_bin,
                                      std::span<const std::string> path,
                                      std::string_view new_val_bin,
                                      bool insert_after) {
  if (path.empty()) {
    return std::string(target_bin);
  }

  auto res = ApplySinglePathRec(target_bin, path, 0u, new_val_bin,
                                SinglePathMode::kInsert, insert_after);
  if (!res.ok()) {
    return res.status();
  }
  if (!res.value().has_value()) {
    return std::string(target_bin);
  }
  return std::move(*res.value());
}

Result<std::string> BinaryJsonbConcat(std::string_view lhs_bin,
                                      std::string_view rhs_bin) {
  if (lhs_bin.empty() || rhs_bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB value");
  }

  const auto ltag = static_cast<BinaryTag>(static_cast<uint8_t>(lhs_bin[0]));
  const auto rtag = static_cast<BinaryTag>(static_cast<uint8_t>(rhs_bin[0]));

  // Object || Object: two-pointer sorted merge in PG `(len, lex)` order with
  // right-hand side winning on duplicate keys (zero DOM allocation).
  if (ltag == BinaryTag::kObject && rtag == BinaryTag::kObject) {
    detail::BinaryObjectView lov;
    detail::BinaryObjectView rov;
    if (!detail::ReadBinaryObjectView(lhs_bin, &lov) ||
        !detail::ReadBinaryObjectView(rhs_bin, &rov)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object");
    }

    if (lov.count == 0u) {
      return std::string(rhs_bin);
    }
    if (rov.count == 0u) {
      return std::string(lhs_bin);
    }

    std::vector<std::pair<std::string_view, std::string_view>> merged;
    merged.reserve(lov.count + rov.count);

    uint32_t li = 0;
    uint32_t ri = 0;
    while (li < lov.count && ri < rov.count) {
      std::string_view lk;
      std::string_view lv;
      std::string_view rk;
      std::string_view rv;
      if (!lov.TryKey(li, &lk) || !lov.TryVal(li, &lv) ||
          !rov.TryKey(ri, &rk) || !rov.TryVal(ri, &rv)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt binary JSONB object entry");
      }

      if (PgJsonbKeyLess(lk, rk)) {
        merged.emplace_back(lk, lv);
        ++li;
      } else if (PgJsonbKeyLess(rk, lk)) {
        merged.emplace_back(rk, rv);
        ++ri;
      } else {
        merged.emplace_back(rk, rv);
        ++li;
        ++ri;
      }
    }

    while (li < lov.count) {
      std::string_view lk;
      std::string_view lv;
      if (!lov.TryKey(li, &lk) || !lov.TryVal(li, &lv)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt binary JSONB object entry");
      }
      merged.emplace_back(lk, lv);
      ++li;
    }

    while (ri < rov.count) {
      std::string_view rk;
      std::string_view rv;
      if (!rov.TryKey(ri, &rk) || !rov.TryVal(ri, &rv)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt binary JSONB object entry");
      }
      merged.emplace_back(rk, rv);
      ++ri;
    }

    return EmitBinaryObjectFromSortedSlices(merged);
  }

  // Array || Array: bulk payload concatenation in 2 memcpys.
  if (ltag == BinaryTag::kArray && rtag == BinaryTag::kArray) {
    detail::BinaryArrayView lav;
    detail::BinaryArrayView rav;
    if (!detail::ReadBinaryArrayView(lhs_bin, &lav) ||
        !detail::ReadBinaryArrayView(rhs_bin, &rav)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array");
    }

    if (lav.count == 0u) {
      return std::string(rhs_bin);
    }
    if (rav.count == 0u) {
      return std::string(lhs_bin);
    }

    const uint32_t new_count = lav.count + rav.count;
    const size_t lhs_payload = lhs_bin.size() - lav.payload_start;
    const size_t rhs_payload = rhs_bin.size() - rav.payload_start;

    std::string out;
    out.reserve(5u + static_cast<size_t>(new_count) * 4u + lhs_payload +
                rhs_payload);
    out.push_back(static_cast<char>(BinaryTag::kArray));
    binary_codec::AppendU32Le(&out, new_count);

    out.append(lhs_bin.data() + 5u, static_cast<size_t>(lav.count) * 4u);
    for (uint32_t i = 0; i < rav.count; ++i) {
      const uint32_t r_end = binary_codec::DecodeU32Le(
          rhs_bin.data() + 5u + static_cast<size_t>(i) * 4u);
      binary_codec::AppendU32Le(&out,
                                r_end + static_cast<uint32_t>(lhs_payload));
    }

    out.append(lhs_bin.data() + lav.payload_start, lhs_payload);
    out.append(rhs_bin.data() + rav.payload_start, rhs_payload);
    return out;
  }

  // Array || non-array: append `rhs_bin` as a single element (depth increases
  // by 1 for `rhs_bin`).
  if (ltag == BinaryTag::kArray) {
    detail::BinaryArrayView lav;
    if (!detail::ReadBinaryArrayView(lhs_bin, &lav)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array");
    }
    if (Status st = CheckSpliceDepth(1u, rhs_bin); !st.ok()) {
      return st;
    }
    return RebuildArrayInsertAt(lav, lav.count, rhs_bin);
  }

  // Non-array || Array: prepend `lhs_bin` as element 0.
  if (rtag == BinaryTag::kArray) {
    detail::BinaryArrayView rav;
    if (!detail::ReadBinaryArrayView(rhs_bin, &rav)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array");
    }
    if (Status st = CheckSpliceDepth(1u, lhs_bin); !st.ok()) {
      return st;
    }
    return RebuildArrayInsertAt(rav, 0u, lhs_bin);
  }

  // Scalar/Object || Scalar (or mixed non-array): wraps both into a 2-element
  // array `[lhs, rhs]`.
  if (Status st = CheckSpliceDepth(1u, lhs_bin); !st.ok()) {
    return st;
  }
  if (Status st = CheckSpliceDepth(1u, rhs_bin); !st.ok()) {
    return st;
  }
  const std::string_view elems[2] = {lhs_bin, rhs_bin};
  return EmitBinaryArrayFromSlices(elems);
}

Result<std::string> BinaryJsonbDeleteKey(std::string_view target_bin,
                                         std::string_view key) {
  if (target_bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB value");
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(target_bin[0]));
  if (tag == BinaryTag::kObject) {
    detail::BinaryObjectView ov;
    if (!detail::ReadBinaryObjectView(target_bin, &ov)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object");
    }

    const ObjectFindResult found = FindObjectSlot(ov, key);
    if (!found.found) {
      return std::string(target_bin);
    }
    return RebuildObjectDeleteSlot(ov, found.slot);
  }

  if (tag == BinaryTag::kArray) {
    detail::BinaryArrayView av;
    if (!detail::ReadBinaryArrayView(target_bin, &av)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array");
    }

    std::vector<std::string_view> kept;
    kept.reserve(av.count);
    bool removed_any = false;

    for (uint32_t i = 0; i < av.count; ++i) {
      std::string_view elem;
      if (!av.TryElem(i, &elem)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt binary JSONB array element");
      }

      std::string_view str_elem;
      if (detail::ReadBinaryStringView(elem, &str_elem) && str_elem == key) {
        removed_any = true;
        continue;
      }
      kept.push_back(elem);
    }

    if (!removed_any) {
      return std::string(target_bin);
    }
    return EmitBinaryArrayFromSlices(kept);
  }

  return std::string(target_bin);
}

Result<std::string> BinaryJsonbDeleteKeys(
    std::string_view target_bin, std::span<const std::string_view> keys) {
  if (target_bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB value");
  }
  if (keys.empty()) {
    return std::string(target_bin);
  }
  if (keys.size() == 1u) {
    return BinaryJsonbDeleteKey(target_bin, keys[0]);
  }

  ankerl::unordered_dense::set<std::string_view> remove_set;
  remove_set.reserve(keys.size());
  for (std::string_view k : keys) {
    remove_set.insert(k);
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(target_bin[0]));
  if (tag == BinaryTag::kObject) {
    detail::BinaryObjectView ov;
    if (!detail::ReadBinaryObjectView(target_bin, &ov)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object");
    }

    std::vector<std::pair<std::string_view, std::string_view>> kept;
    kept.reserve(ov.count);
    bool removed_any = false;

    for (uint32_t i = 0; i < ov.count; ++i) {
      std::string_view k;
      std::string_view v;
      if (!ov.TryKey(i, &k) || !ov.TryVal(i, &v)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt binary JSONB object entry");
      }
      if (remove_set.contains(k)) {
        removed_any = true;
        continue;
      }
      kept.emplace_back(k, v);
    }

    if (!removed_any) {
      return std::string(target_bin);
    }
    return EmitBinaryObjectFromSortedSlices(kept);
  }

  if (tag == BinaryTag::kArray) {
    detail::BinaryArrayView av;
    if (!detail::ReadBinaryArrayView(target_bin, &av)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB array");
    }

    std::vector<std::string_view> kept;
    kept.reserve(av.count);
    bool removed_any = false;

    for (uint32_t i = 0; i < av.count; ++i) {
      std::string_view elem;
      if (!av.TryElem(i, &elem)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt binary JSONB array element");
      }
      std::string_view str_elem;
      if (detail::ReadBinaryStringView(elem, &str_elem) &&
          remove_set.contains(str_elem)) {
        removed_any = true;
        continue;
      }
      kept.push_back(elem);
    }

    if (!removed_any) {
      return std::string(target_bin);
    }
    return EmitBinaryArrayFromSlices(kept);
  }

  return std::string(target_bin);
}

Result<std::string> BinaryJsonbDeleteIndex(std::string_view target_bin,
                                           int64_t idx) {
  if (target_bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB value");
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(target_bin[0]));
  if (tag != BinaryTag::kArray) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot delete from scalar or object by integer");
  }

  detail::BinaryArrayView av;
  if (!detail::ReadBinaryArrayView(target_bin, &av)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt binary JSONB array");
  }

  const int64_t len = static_cast<int64_t>(av.count);
  const int64_t resolved = (idx < 0) ? (len + idx) : idx;
  if (resolved < 0 || resolved >= len) {
    return std::string(target_bin);
  }

  return RebuildArrayDeleteSlot(av, static_cast<uint32_t>(resolved));
}

Result<std::string> BinaryJsonbDeletePath(std::string_view target_bin,
                                          std::span<const std::string> path) {
  if (path.empty()) {
    return std::string(target_bin);
  }

  auto res = ApplyDeletePathRec(target_bin, path, 0u);
  if (!res.ok()) {
    return res.status();
  }
  if (!res.value().has_value()) {
    return std::string(target_bin);
  }
  return std::move(*res.value());
}

Result<std::optional<std::string>> BinaryJsonbSubscriptAssignBatch(
    std::optional<std::string_view> target_bin,
    std::span<const JsonbSubscriptPatch> patches) {
  std::vector<ActiveSubscriptPatch> active;
  active.reserve(patches.size());

  for (const JsonbSubscriptPatch& p : patches) {
    if (p.has_null_step || p.path.empty()) {
      continue;
    }
    active.push_back(ActiveSubscriptPatch{&p, 0u});
  }

  if (active.empty()) {
    if (!target_bin.has_value()) {
      return std::optional<std::string>{std::nullopt};
    }
    return std::optional<std::string>(std::string(*target_bin));
  }

  auto res = ApplySubscriptBatchRec(target_bin, active, 0u);
  if (!res.ok()) {
    return res.status();
  }
  return std::optional<std::string>(std::move(res.value()));
}

// -----------------------------------------------------------------------------
// Typed Binary JSONB <-> RockSQL `Value` Converters
// -----------------------------------------------------------------------------

Result<std::string> ValueToJsonbBinary(const Value& val,
                                       const TimeZoneSpec* tz) {
  if (val.IsNull()) {
    return std::string(kBinaryNullSlice);
  }
  if (val.Type().id == TypeId::JSONB) {
    return val.GetJsonb();
  }

  auto node_res = ValueToJsonbNode(val, tz);
  if (!node_res.ok()) {
    return node_res.status();
  }
  return EncodeNodeToBinary(node_res.value());
}

Result<Value> ConvertJsonbSliceToValue(std::string_view bin,
                                       const LogicalType& target,
                                       const TimeZoneSpec* tz) {
  if (bin.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR, "empty binary JSONB slice");
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));

  // PostgreSQL `populate_record_field` converts JSON `null` (`0x01`) to SQL
  // `NULL` for every target column type (including `JSONB` columns).
  if (tag == BinaryTag::kNull) {
    return Value::Null(target);
  }

  switch (target.id) {
    case TypeId::JSONB:
      return Value::MakeJsonb(std::string(bin));

    case TypeId::TEXT: {
      auto txt = BinaryToText(bin);
      if (!txt.has_value()) {
        return Value::Null(target);
      }
      return Value::MakeText(std::move(*txt));
    }

    case TypeId::BOOLEAN: {
      if (tag == BinaryTag::kBoolTrue) {
        return Value::MakeBool(true);
      }
      if (tag == BinaryTag::kBoolFalse) {
        return Value::MakeBool(false);
      }
      std::string_view str_sv;
      if (detail::ReadBinaryStringView(bin, &str_sv)) {
        return Value::ParseFromText(target, str_sv, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "cannot convert jsonb {} to type BOOLEAN",
                            BinaryTypeOf(bin));
    }

    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC: {
      if (tag == BinaryTag::kNumber) {
        detail::BinaryNumberView nv;
        if (!detail::ReadBinaryNumberView(bin, &nv)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "corrupt binary JSONB number");
        }
        return Value::ParseFromText(target, nv.raw, tz);
      }
      std::string_view str_sv;
      if (detail::ReadBinaryStringView(bin, &str_sv)) {
        return Value::ParseFromText(target, str_sv, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "cannot convert jsonb {} to type {}",
                            BinaryTypeOf(bin), target.Name());
    }

    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONPATH: {
      std::string_view str_sv;
      if (detail::ReadBinaryStringView(bin, &str_sv)) {
        return Value::ParseFromText(target, str_sv, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "cannot convert jsonb {} to type {}",
                            BinaryTypeOf(bin), target.Name());
    }

    case TypeId::GEOMETRY: {
      if (tag == BinaryTag::kObject) {
        auto rsg1 = geometry_codec::ParseGeoJsonBinary(bin);
        if (!rsg1.ok()) {
          return rsg1.status();
        }
        if (Status st = geometry_codec::ValidateTypmod(
                rsg1.value(), target.GeomSubtype(), target.GeomSrid());
            !st.ok()) {
          return st;
        }
        return Value::MakeGeometry(std::move(rsg1).value(),
                                   target.GeomSubtype(), target.GeomSrid());
      }
      std::string_view str_sv;
      if (detail::ReadBinaryStringView(bin, &str_sv)) {
        return Value::ParseFromText(target, str_sv, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "cannot convert jsonb {} to type {}",
                            BinaryTypeOf(bin), target.Name());
    }

    case TypeId::ARRAY: {
      if (tag == BinaryTag::kArray) {
        detail::BinaryArrayView av;
        if (!detail::ReadBinaryArrayView(bin, &av)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "corrupt binary JSONB array");
        }

        const LogicalType elem_type = target.ArrayElemType();
        std::vector<Value> elems;
        elems.reserve(av.count);

        for (uint32_t i = 0; i < av.count; ++i) {
          std::string_view elem_bin;
          if (!av.TryElem(i, &elem_bin)) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "corrupt binary JSONB array element");
          }
          auto elem_val = ConvertJsonbSliceToValue(elem_bin, elem_type, tz);
          if (!elem_val.ok()) {
            return elem_val.status();
          }
          elems.push_back(std::move(elem_val.value()));
        }

        return Value::MakeArray(target, std::move(elems));
      }

      std::string_view str_sv;
      if (detail::ReadBinaryStringView(bin, &str_sv)) {
        return Value::ParseFromText(target, str_sv, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "cannot convert jsonb {} to type {}",
                            BinaryTypeOf(bin), target.Name());
    }

    case TypeId::STRUCT: {
      if (tag == BinaryTag::kObject) {
        return PopulateStructFromJsonb(Value::Null(target), target, bin, tz);
      }
      std::string_view str_sv;
      if (detail::ReadBinaryStringView(bin, &str_sv)) {
        return Value::ParseFromText(target, str_sv, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "cannot convert jsonb {} to type {}",
                            BinaryTypeOf(bin), target.Name());
    }

    case TypeId::VECTOR: {
      if (tag == BinaryTag::kArray) {
        detail::BinaryArrayView av;
        if (!detail::ReadBinaryArrayView(bin, &av)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "corrupt binary JSONB array");
        }

        const uint16_t expected_dim = target.vector_dim;
        if (expected_dim > 0u && av.count != expected_dim) {
          return Status::Errorf(SqlState::DATA_EXCEPTION,
                                "expected {} dimensions, not {}", expected_dim,
                                av.count);
        }

        std::vector<float> floats;
        floats.reserve(av.count);
        for (uint32_t i = 0; i < av.count; ++i) {
          std::string_view elem_bin;
          if (!av.TryElem(i, &elem_bin)) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "corrupt binary JSONB array element");
          }
          auto f_val = ConvertJsonbSliceToValue(
              elem_bin, LogicalType{TypeId::FLOAT8}, tz);
          if (!f_val.ok()) {
            return f_val.status();
          }
          if (f_val.value().IsNull()) {
            return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                                 "vector cannot contain NULL elements");
          }
          const float f = static_cast<float>(f_val.value().GetFloat8());
          if (!std::isfinite(f)) {
            return Status::Error(SqlState::INVALID_TEXT_REPRESENTATION,
                                 "vector cannot contain NaN or Infinity");
          }
          floats.push_back(f);
        }

        auto encoded = vector_codec::EncodeFloats(floats, expected_dim);
        if (!encoded.ok()) {
          return encoded.status();
        }
        return Value::MakeVector(std::move(encoded.value()), expected_dim);
      }

      std::string_view str_sv;
      if (detail::ReadBinaryStringView(bin, &str_sv)) {
        return Value::ParseFromText(target, str_sv, tz);
      }
      return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                            "cannot convert jsonb {} to type {}",
                            BinaryTypeOf(bin), target.Name());
    }

    default:
      return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                            "unsupported target type {} for jsonb conversion",
                            target.Name());
  }
}

Status CheckBinaryJsonbMaxDepth(std::string_view bin, size_t max_depth) {
  if (ComputeBinarySubtreeDepth(bin, 0u) > max_depth) {
    return Status::Errorf(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "jsonb nesting depth exceeds maximum allowed depth of {}",
        kMaxNestingDepth);
  }
  return Status::Ok();
}

Result<Value> PopulateStructFromJsonb(const Value& base_struct,
                                      const LogicalType& struct_type,
                                      std::string_view obj_bin,
                                      const TimeZoneSpec* tz,
                                      bool allow_json_null) {
  if (struct_type.id != TypeId::STRUCT) {
    return Status::Error(SqlState::DATATYPE_MISMATCH,
                         "first argument of jsonb_populate_record must be a "
                         "composite (STRUCT) type");
  }

  const auto& field_defs = struct_type.StructFields();
  std::vector<Value> fields;
  fields.reserve(field_defs.size());

  if (!base_struct.IsNull()) {
    const auto& base_fields = base_struct.GetStruct();
    for (size_t i = 0; i < field_defs.size(); ++i) {
      if (i < base_fields.size()) {
        fields.push_back(base_fields[i]);
      } else {
        fields.push_back(Value::Null(field_defs[i].type));
      }
    }
  } else {
    for (const StructField& fd : field_defs) {
      fields.push_back(Value::Null(fd.type));
    }
  }

  if (obj_bin.empty()) {
    return Value::MakeStruct(struct_type, std::move(fields));
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(obj_bin[0]));
  if (tag == BinaryTag::kNull && allow_json_null) {
    return Value::MakeStruct(struct_type, std::move(fields));
  }
  if (tag != BinaryTag::kObject) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "cannot call jsonb_populate_record on a non-object");
  }

  detail::BinaryObjectView ov;
  if (!detail::ReadBinaryObjectView(obj_bin, &ov)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt binary JSONB object");
  }

  for (size_t i = 0; i < field_defs.size(); ++i) {
    const ObjectFindResult found = FindObjectSlot(ov, field_defs[i].name);
    if (!found.found) {
      continue;
    }

    std::string_view val_slice;
    if (!ov.TryVal(found.slot, &val_slice)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt binary JSONB object value");
    }

    auto converted =
        ConvertJsonbSliceToValue(val_slice, field_defs[i].type, tz);
    if (!converted.ok()) {
      return converted.status();
    }
    fields[i] = std::move(converted.value());
  }

  return Value::MakeStruct(struct_type, std::move(fields));
}

}  // namespace rocksql::jsonb
