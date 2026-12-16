// =============================================================================
// common/types/jsonb_gin.cpp — Prefix-Free JSONB GIN Key Codecs & Query Planner
// =============================================================================
//
// Implements zero-DOM Binary JSONB key extraction (`jsonb_ops`,
// `jsonb_path_ops`), structural CBO extractors, and sound `GinQueryNode`
// compilation + simplification.
// =============================================================================

#include "common/types/jsonb_gin.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/jsonb_internal.hpp"

namespace rocksql::jsonb {
namespace {

// -----------------------------------------------------------------------------
// Wire Tag Constants & `jsonb_path_ops` Rolling-Hash Domain Salts
// -----------------------------------------------------------------------------

constexpr uint8_t kTagKeyOrElemStr = 0x01;
constexpr uint8_t kTagKeyOrElemHash = 0x02;
constexpr uint8_t kTagObjValStr = 0x03;
constexpr uint8_t kTagObjValHash = 0x04;
constexpr uint8_t kTagNull = 0x05;
constexpr uint8_t kTagBool = 0x06;
constexpr uint8_t kTagNumber = 0x07;
constexpr uint8_t kTagPathHash = 0x10;

// Fixed domain-separated salts for `jsonb_path_ops` rolling 64-bit hashes.
constexpr uint64_t kGinPathSeed = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kPathKeyDomain = 0x517CC1B727220A95ULL;
constexpr uint64_t kPathLeafDomain = 0x2545F4914F6CDD1DULL;

// Mixes one object-key path segment into rolling hash `h`.
[[nodiscard]] inline uint64_t MixPathStep(uint64_t h,
                                          std::string_view key) noexcept {
  return HashBytes64(key, h ^ kPathKeyDomain);
}

// Mixes a leaf scalar's type tag and canonical payload bytes into path hash `h`.
[[nodiscard]] inline uint64_t MixLeafValue(
    uint64_t path_h, BinaryTag leaf_tag,
    std::string_view canonical_payload) noexcept {
  const uint64_t seed =
      HashInit64(path_h ^ (static_cast<uint64_t>(leaf_tag) * kPathLeafDomain));
  return HashBytes64(canonical_payload, seed);
}

// Encodes a 64-bit `jsonb_path_ops` leaf hash into its fixed 9-byte `gin_key`.
[[nodiscard]] std::string EncodePathHashKey(uint64_t leaf_hash) {
  std::string out;
  out.reserve(9u);
  out.push_back(static_cast<char>(kTagPathHash));
  binary_codec::AppendU64Be(&out, leaf_hash);
  return out;
}

// Encodes a string into either a chunked key (`<= 1024B`) or a 17-byte
// `XXH3_128bits` hashed fallback (`> 1024B`).
[[nodiscard]] std::string EncodeGinStringWithTags(std::string_view s,
                                                  uint8_t inline_tag,
                                                  uint8_t hash_tag) {
  std::string out;
  if (s.size() <= kMaxGinStringKeyBytes) {
    out.reserve(1u + s.size() + (s.size() / 8u) + 9u);
    out.push_back(static_cast<char>(inline_tag));
    detail::EncodeBytesChunked(s, &out);
    return out;
  }

  out.reserve(17u);
  out.push_back(static_cast<char>(hash_tag));
  const auto [hi, lo] = HashBytes128(s, static_cast<uint64_t>(hash_tag));
  binary_codec::AppendU64Be(&out, hi);
  binary_codec::AppendU64Be(&out, lo);
  return out;
}

// Encodes a Binary JSONB number slice into canonical prefix-free `0x07` key.
[[nodiscard]] std::string EncodeGinNumberKey(std::string_view num_bin) {
  std::string out;
  out.reserve(16u);
  out.push_back(static_cast<char>(kTagNumber));

  detail::BinaryNumberView nv;
  if (!detail::ReadBinaryNumberView(num_bin, &nv)) {
    out.push_back(static_cast<char>(0x02));
    return out;
  }
  detail::EncodeJsonbNumberCanonical(nv, &out);
  return out;
}

// -----------------------------------------------------------------------------
// Zero-DOM Recursive Binary JSONB Walkers
// -----------------------------------------------------------------------------

// Walks Binary JSONB for `jsonb_ops`. `is_object_val == true` ONLY for direct
// object property values (matching `BinaryContainsImpl`'s `top_level` rule so
// `Keys(rhs) ⊆ Keys(lhs)` holds unconditionally without false negatives).
void ExtractJsonbOpsRec(std::string_view bin, bool is_object_val, size_t depth,
                        std::vector<std::string>* out) {
  if (bin.empty() || depth > kMaxNestingDepth + 2) {
    return;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  switch (tag) {
    case BinaryTag::kNull: {
      std::string k(1u, static_cast<char>(kTagNull));
      out->push_back(std::move(k));
      return;
    }

    case BinaryTag::kBoolFalse: {
      std::string k;
      k.reserve(2u);
      k.push_back(static_cast<char>(kTagBool));
      k.push_back(static_cast<char>(0x00));
      out->push_back(std::move(k));
      return;
    }

    case BinaryTag::kBoolTrue: {
      std::string k;
      k.reserve(2u);
      k.push_back(static_cast<char>(kTagBool));
      k.push_back(static_cast<char>(0x01));
      out->push_back(std::move(k));
      return;
    }

    case BinaryTag::kNumber:
      out->push_back(EncodeGinNumberKey(bin));
      return;

    case BinaryTag::kString: {
      std::string_view s;
      if (!detail::ReadBinaryStringView(bin, &s)) {
        return;
      }
      out->push_back(is_object_val ? EncodeGinObjectValueString(s)
                                   : EncodeGinKeyOrElemString(s));
      return;
    }

    case BinaryTag::kArray: {
      detail::BinaryArrayView av;
      if (!detail::ReadBinaryArrayView(bin, &av)) {
        return;
      }
      for (uint32_t i = 0; i < av.count; ++i) {
        std::string_view elem;
        if (av.TryElem(i, &elem)) {
          ExtractJsonbOpsRec(elem, /*is_object_val=*/false, depth + 1, out);
        }
      }
      return;
    }

    case BinaryTag::kObject: {
      detail::BinaryObjectView ov;
      if (!detail::ReadBinaryObjectView(bin, &ov)) {
        return;
      }
      for (uint32_t i = 0; i < ov.count; ++i) {
        std::string_view key;
        std::string_view val;
        if (!ov.TryKey(i, &key) || !ov.TryVal(i, &val)) {
          continue;
        }
        out->push_back(EncodeGinKeyOrElemString(key));
        ExtractJsonbOpsRec(val, /*is_object_val=*/true, depth + 1, out);
      }
      return;
    }
  }
}

// Walks Binary JSONB for `jsonb_path_ops`, collecting 64-bit leaf hashes.
// Array indices are intentionally ignored so `@>` matches elements at any
// position (and top-level arrays containing bare scalars share `kGinPathSeed`).
void ExtractPathHashesRec(std::string_view bin, uint64_t path_h, size_t depth,
                          std::vector<uint64_t>* out_hashes) {
  if (bin.empty() || depth > kMaxNestingDepth + 2) {
    return;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(bin[0]));
  switch (tag) {
    case BinaryTag::kNull:
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      out_hashes->push_back(MixLeafValue(path_h, tag, {}));
      return;

    case BinaryTag::kString: {
      std::string_view s;
      if (!detail::ReadBinaryStringView(bin, &s)) {
        return;
      }
      out_hashes->push_back(MixLeafValue(path_h, BinaryTag::kString, s));
      return;
    }

    case BinaryTag::kNumber: {
      std::string canonical_num;
      detail::BinaryNumberView nv;
      if (detail::ReadBinaryNumberView(bin, &nv)) {
        detail::EncodeJsonbNumberCanonical(nv, &canonical_num);
      } else {
        canonical_num.push_back(static_cast<char>(0x02));
      }
      out_hashes->push_back(
          MixLeafValue(path_h, BinaryTag::kNumber, canonical_num));
      return;
    }

    case BinaryTag::kArray: {
      detail::BinaryArrayView av;
      if (!detail::ReadBinaryArrayView(bin, &av)) {
        return;
      }
      for (uint32_t i = 0; i < av.count; ++i) {
        std::string_view elem;
        if (av.TryElem(i, &elem)) {
          ExtractPathHashesRec(elem, path_h, depth + 1, out_hashes);
        }
      }
      return;
    }

    case BinaryTag::kObject: {
      detail::BinaryObjectView ov;
      if (!detail::ReadBinaryObjectView(bin, &ov)) {
        return;
      }
      for (uint32_t i = 0; i < ov.count; ++i) {
        std::string_view key;
        std::string_view val;
        if (!ov.TryKey(i, &key) || !ov.TryVal(i, &val)) {
          continue;
        }
        ExtractPathHashesRec(val, MixPathStep(path_h, key), depth + 1,
                             out_hashes);
      }
      return;
    }
  }
}

// -----------------------------------------------------------------------------
// Selectivity Ranking Helper for Sound `AND` Cap (`kMaxGinQueryTerms = 64`)
// -----------------------------------------------------------------------------

// Returns a higher score for terms that are typically more selective so when an
// `AND` conjunction exceeds 64 terms we retain the sharpest posting filters.
[[nodiscard]] uint32_t GinTermSelectivityRank(const GinQueryNode& n) noexcept {
  if (n.kind != GinQueryNodeKind::TERM || n.key.empty()) {
    return 10u;  // Nested sub-expressions keep medium-low priority vs leaves
  }

  const uint8_t tag = static_cast<uint8_t>(n.key[0]);
  switch (tag) {
    case kTagPathHash:
      return 100u;  // 64-bit path+value hash: sharpest
    case kTagObjValHash:
      return 90u;   // Long object property string value
    case kTagObjValStr:
      return 80u + static_cast<uint32_t>(std::min<size_t>(n.key.size(), 15u));
    case kTagKeyOrElemHash:
      return 70u;
    case kTagNumber:
      return 60u;
    case kTagKeyOrElemStr:
      return 40u + static_cast<uint32_t>(std::min<size_t>(n.key.size(), 15u));
    case kTagNull:
      return 15u;
    case kTagBool:
      return 5u;    // Low cardinality (true/false)
    default:
      return 20u;
  }
}

// Recursive core of `SimplifyGinQueryNode` before the root cursor-budget guard.
[[nodiscard]] GinQueryNode SimplifyRec(GinQueryNode node) {
  if (node.kind != GinQueryNodeKind::AND && node.kind != GinQueryNodeKind::OR) {
    return node;
  }

  const GinQueryNodeKind kind = node.kind;
  std::vector<GinQueryNode> flat;
  flat.reserve(node.children.size());

  for (auto& raw_child : node.children) {
    GinQueryNode child = SimplifyRec(std::move(raw_child));

    if (kind == GinQueryNodeKind::AND) {
      if (child.kind == GinQueryNodeKind::EMPTY_MATCH) {
        return GinQueryNode{GinQueryNodeKind::EMPTY_MATCH, {}, {}};
      }
      if (child.kind == GinQueryNodeKind::FULL_SCAN_REQUIRED) {
        // Soundly drop non-prunable conjunct; residual_filter enforces it.
        continue;
      }
      if (child.kind == GinQueryNodeKind::AND) {
        for (auto& grand : child.children) {
          flat.push_back(std::move(grand));
        }
        continue;
      }
      flat.push_back(std::move(child));
    } else {
      // `OR` node: any non-prunable arm forces a full scan (never drop arms!).
      if (child.kind == GinQueryNodeKind::FULL_SCAN_REQUIRED) {
        return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
      }
      if (child.kind == GinQueryNodeKind::EMPTY_MATCH) {
        continue;
      }
      if (child.kind == GinQueryNodeKind::OR) {
        for (auto& grand : child.children) {
          flat.push_back(std::move(grand));
        }
        continue;
      }
      flat.push_back(std::move(child));
    }
  }

  if (flat.empty()) {
    return GinQueryNode{kind == GinQueryNodeKind::AND
                            ? GinQueryNodeKind::FULL_SCAN_REQUIRED
                            : GinQueryNodeKind::EMPTY_MATCH,
                        {},
                        {}};
  }

  // Deduplicate identical `TERM` keys deterministically while preserving any
  // nested non-TERM subtrees.
  std::vector<std::string> term_keys;
  std::vector<GinQueryNode> non_terms;
  for (auto& c : flat) {
    if (c.kind == GinQueryNodeKind::TERM) {
      term_keys.push_back(std::move(c.key));
    } else {
      non_terms.push_back(std::move(c));
    }
  }

  std::sort(term_keys.begin(), term_keys.end());
  term_keys.erase(std::unique(term_keys.begin(), term_keys.end()),
                  term_keys.end());

  std::vector<GinQueryNode> deduped;
  deduped.reserve(term_keys.size() + non_terms.size());
  for (auto& k : term_keys) {
    deduped.push_back(GinQueryNode{GinQueryNodeKind::TERM, std::move(k), {}});
  }
  for (auto& nt : non_terms) {
    deduped.push_back(std::move(nt));
  }

  if (deduped.size() == 1u) {
    return std::move(deduped[0]);
  }

  // Enforce the per-node term cap:
  //   - `AND`: soundly retain the 64 sharpest terms (residual_filter rechecks).
  //   - `OR`: NEVER truncate (would cause silent missing rows); degrade cleanly.
  if (deduped.size() > kMaxGinQueryTerms) {
    if (kind == GinQueryNodeKind::OR) {
      return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
    }

    std::stable_sort(
        deduped.begin(), deduped.end(),
        [](const GinQueryNode& a, const GinQueryNode& b) {
          const uint32_t ra = GinTermSelectivityRank(a);
          const uint32_t rb = GinTermSelectivityRank(b);
          if (ra != rb) {
            return ra > rb;
          }
          return a.key < b.key;
        });
    deduped.resize(kMaxGinQueryTerms);
  }

  return GinQueryNode{kind, {}, std::move(deduped)};
}

}  // namespace

// -----------------------------------------------------------------------------
// Public API Implementations
// -----------------------------------------------------------------------------

std::string EncodeGinKeyOrElemString(std::string_view s) {
  return EncodeGinStringWithTags(s, kTagKeyOrElemStr, kTagKeyOrElemHash);
}

std::string EncodeGinObjectValueString(std::string_view s) {
  return EncodeGinStringWithTags(s, kTagObjValStr, kTagObjValHash);
}

uint64_t ComputeJsonbPathLeafHash(
    std::span<const std::string_view> object_path, BinaryTag leaf_tag,
    std::string_view canonical_payload) noexcept {
  uint64_t h = kGinPathSeed;
  for (std::string_view step : object_path) {
    h = MixPathStep(h, step);
  }
  return MixLeafValue(h, leaf_tag, canonical_payload);
}

std::optional<uint64_t> ComputeJsonbPathScalarHash(
    std::span<const std::string_view> object_path,
    std::string_view scalar_jsonb_bin) {
  if (scalar_jsonb_bin.empty()) {
    return std::nullopt;
  }

  const auto tag =
      static_cast<BinaryTag>(static_cast<uint8_t>(scalar_jsonb_bin[0]));
  switch (tag) {
    case BinaryTag::kNull:
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      return ComputeJsonbPathLeafHash(object_path, tag, {});

    case BinaryTag::kString: {
      std::string_view s;
      if (!detail::ReadBinaryStringView(scalar_jsonb_bin, &s)) {
        return std::nullopt;
      }
      return ComputeJsonbPathLeafHash(object_path, BinaryTag::kString, s);
    }

    case BinaryTag::kNumber: {
      detail::BinaryNumberView nv;
      if (!detail::ReadBinaryNumberView(scalar_jsonb_bin, &nv)) {
        return std::nullopt;
      }
      std::string canonical_num;
      detail::EncodeJsonbNumberCanonical(nv, &canonical_num);
      return ComputeJsonbPathLeafHash(object_path, BinaryTag::kNumber,
                                      canonical_num);
    }

    case BinaryTag::kArray:
    case BinaryTag::kObject:
      return std::nullopt;
  }

  return std::nullopt;
}

void ExtractGinKeys(GinOpClassKind opclass, std::string_view jsonb_bin,
                    std::vector<std::string>* out_sorted_unique) {
  out_sorted_unique->clear();
  if (jsonb_bin.empty()) {
    return;
  }

  if (opclass == GinOpClassKind::JSONB_OPS) {
    ExtractJsonbOpsRec(jsonb_bin, /*is_object_val=*/false, /*depth=*/0,
                       out_sorted_unique);
    std::sort(out_sorted_unique->begin(), out_sorted_unique->end());
    out_sorted_unique->erase(
        std::unique(out_sorted_unique->begin(), out_sorted_unique->end()),
        out_sorted_unique->end());
    return;
  }

  std::vector<uint64_t> hashes;
  ExtractJsonbPathLeafHashes(jsonb_bin, &hashes);
  out_sorted_unique->reserve(hashes.size());
  for (uint64_t h : hashes) {
    out_sorted_unique->push_back(EncodePathHashKey(h));
  }
  // Because `EncodePathHashKey` writes big-endian `h` after fixed `0x10`,
  // ascending `hashes` are already strictly sorted and unique as byte keys.
}

void ExtractJsonbTopLevelExistsKeys(
    std::string_view jsonb_bin, size_t max_key_bytes,
    std::vector<std::string>* out_sorted_unique) {
  out_sorted_unique->clear();
  if (jsonb_bin.empty()) {
    return;
  }

  const auto tag = static_cast<BinaryTag>(static_cast<uint8_t>(jsonb_bin[0]));
  switch (tag) {
    case BinaryTag::kString: {
      std::string_view s;
      if (detail::ReadBinaryStringView(jsonb_bin, &s) &&
          s.size() <= max_key_bytes) {
        out_sorted_unique->emplace_back(s);
      }
      return;
    }

    case BinaryTag::kObject: {
      detail::BinaryObjectView ov;
      if (!detail::ReadBinaryObjectView(jsonb_bin, &ov)) {
        return;
      }
      out_sorted_unique->reserve(ov.count);
      for (uint32_t i = 0; i < ov.count; ++i) {
        std::string_view key;
        if (ov.TryKey(i, &key) && key.size() <= max_key_bytes) {
          out_sorted_unique->emplace_back(key);
        }
      }
      break;
    }

    case BinaryTag::kArray: {
      detail::BinaryArrayView av;
      if (!detail::ReadBinaryArrayView(jsonb_bin, &av)) {
        return;
      }
      for (uint32_t i = 0; i < av.count; ++i) {
        std::string_view elem;
        std::string_view s;
        if (av.TryElem(i, &elem) && detail::ReadBinaryStringView(elem, &s) &&
            s.size() <= max_key_bytes) {
          out_sorted_unique->emplace_back(s);
        }
      }
      break;
    }

    case BinaryTag::kNull:
    case BinaryTag::kNumber:
    case BinaryTag::kBoolFalse:
    case BinaryTag::kBoolTrue:
      return;
  }

  std::sort(out_sorted_unique->begin(), out_sorted_unique->end());
  out_sorted_unique->erase(
      std::unique(out_sorted_unique->begin(), out_sorted_unique->end()),
      out_sorted_unique->end());
}

void ExtractJsonbPathLeafHashes(std::string_view jsonb_bin,
                                std::vector<uint64_t>* out_sorted_unique) {
  out_sorted_unique->clear();
  if (jsonb_bin.empty()) {
    return;
  }

  ExtractPathHashesRec(jsonb_bin, kGinPathSeed, /*depth=*/0, out_sorted_unique);
  std::sort(out_sorted_unique->begin(), out_sorted_unique->end());
  out_sorted_unique->erase(
      std::unique(out_sorted_unique->begin(), out_sorted_unique->end()),
      out_sorted_unique->end());
}

bool ExtractTextArrayStringsFromValue(const Value& val,
                                      std::vector<std::string>* out_non_null,
                                      bool* has_null_elem) {
  out_non_null->clear();
  *has_null_elem = false;

  if (val.IsNull()) {
    return false;
  }

  if (val.Type().id == TypeId::ARRAY &&
      val.Type().ArrayElemType().id == TypeId::TEXT) {
    const auto& elems = val.GetArray();
    out_non_null->reserve(elems.size());
    for (const Value& e : elems) {
      if (e.IsNull()) {
        *has_null_elem = true;
      } else {
        out_non_null->push_back(e.GetText());
      }
    }
    return true;
  }

  if (val.Type().id == TypeId::TEXT) {
    const std::string& raw = val.GetText();
    std::vector<std::optional<std::string>> elems;
    bool braced = false;
    text_utils::ParsePgArrayText(raw, &elems, &braced);
    // Match `expr_scalar_helpers.cpp::ExtractPgTextArrayStrings` bit-for-bit:
    // malformed literals fail here so callers degrade to `FULL_SCAN_REQUIRED`
    // and let `residual_filter` raise PostgreSQL `SQLSTATE 22P02`.
    if (!braced && raw != "{}") {
      return false;
    }

    out_non_null->reserve(elems.size());
    for (auto& e : elems) {
      if (!e.has_value()) {
        *has_null_elem = true;
      } else {
        out_non_null->push_back(std::move(*e));
      }
    }
    return true;
  }

  return false;
}

GinQueryNode ExtractGinQueryPlan(GinOpClassKind opclass, BinaryOp op,
                                 const Value& rhs_val) {
  if (rhs_val.IsNull()) {
    return GinQueryNode{GinQueryNodeKind::EMPTY_MATCH, {}, {}};
  }

  if (op == BinaryOp::JSON_CONTAINS) {
    if (rhs_val.Type().id != TypeId::JSONB) {
      return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
    }

    std::vector<std::string> keys;
    ExtractGinKeys(opclass, rhs_val.GetJsonb(), &keys);
    if (keys.empty()) {
      // Empty container `'{}'`, `'[]'`, or `'{"a":{}}'` under `jsonb_path_ops`.
      return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
    }

    GinQueryNode node;
    node.kind = GinQueryNodeKind::AND;
    node.children.reserve(keys.size());
    for (auto& k : keys) {
      node.children.push_back(
          GinQueryNode{GinQueryNodeKind::TERM, std::move(k), {}});
    }
    return SimplifyGinQueryNode(std::move(node));
  }

  // Only `jsonb_ops` supports `?`, `?|`, and `?&`.
  if (opclass != GinOpClassKind::JSONB_OPS) {
    return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
  }

  if (op == BinaryOp::JSON_EXISTS) {
    if (rhs_val.Type().id != TypeId::TEXT) {
      return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
    }
    return GinQueryNode{GinQueryNodeKind::TERM,
                        EncodeGinKeyOrElemString(rhs_val.GetText()),
                        {}};
  }

  if (op == BinaryOp::JSON_EXISTS_ANY || op == BinaryOp::JSON_EXISTS_ALL) {
    std::vector<std::string> elems;
    bool has_null = false;
    if (!ExtractTextArrayStringsFromValue(rhs_val, &elems, &has_null)) {
      return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
    }

    if (op == BinaryOp::JSON_EXISTS_ANY) {
      if (elems.empty()) {
        // `ARRAY[]::text[]` or `ARRAY[NULL::text]` matches zero documents.
        return GinQueryNode{GinQueryNodeKind::EMPTY_MATCH, {}, {}};
      }

      GinQueryNode node;
      node.kind = GinQueryNodeKind::OR;
      node.children.reserve(elems.size());
      for (const std::string& e : elems) {
        node.children.push_back(
            GinQueryNode{GinQueryNodeKind::TERM, EncodeGinKeyOrElemString(e),
                         {}});
      }
      return SimplifyGinQueryNode(std::move(node));
    }

    // `JSON_EXISTS_ALL` (`?&`): any NULL element makes `?&` false for every
    // row; empty non-NULL array is vacuously true for every non-NULL document!
    if (has_null) {
      return GinQueryNode{GinQueryNodeKind::EMPTY_MATCH, {}, {}};
    }
    if (elems.empty()) {
      return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
    }

    GinQueryNode node;
    node.kind = GinQueryNodeKind::AND;
    node.children.reserve(elems.size());
    for (const std::string& e : elems) {
      node.children.push_back(
          GinQueryNode{GinQueryNodeKind::TERM, EncodeGinKeyOrElemString(e),
                       {}});
    }
    return SimplifyGinQueryNode(std::move(node));
  }

  return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
}

GinQueryNode SimplifyGinQueryNode(GinQueryNode node) {
  GinQueryNode simplified = SimplifyRec(std::move(node));

  // Total open-cursor budget guard: if a nested `AND`/`OR` tree still exceeds
  // 64 total `TERM` leaves after per-node simplification, degrade the root
  // cleanly to `FULL_SCAN_REQUIRED` so we never silently truncate an `OR`.
  if (CountGinQueryTerms(simplified) > kMaxGinQueryTerms) {
    return GinQueryNode{GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
  }
  return simplified;
}

uint32_t CountGinQueryTerms(const GinQueryNode& node) noexcept {
  if (node.kind == GinQueryNodeKind::TERM) {
    return 1u;
  }
  if (node.kind != GinQueryNodeKind::AND && node.kind != GinQueryNodeKind::OR) {
    return 0u;
  }

  uint32_t total = 0;
  for (const auto& c : node.children) {
    total += CountGinQueryTerms(c);
  }
  return total;
}

}  // namespace rocksql::jsonb
