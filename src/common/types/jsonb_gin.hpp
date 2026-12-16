#pragma once

// =============================================================================
// common/types/jsonb_gin.hpp — Prefix-Free JSONB GIN Key Codecs & Query Planner
// =============================================================================
//
// Zero-DOM Binary JSONB key extraction, structural CBO hash extractors, and
// opclass-agnostic `GinQueryNode` plan simplification shared across `storage/`,
// `execution/`, `execution/stats/`, `optimizer/`, and `ddl/`.
//
// Key Wire Format (`cf_index` suffix before `[pk_cols]`):
//   Every emitted `gin_key` starts with a disjoint 1-byte tag and is strictly
//   prefix-free within an index, guaranteeing that `[prefix + gin_key]` matches
//   exclusively postings for that term and enables O(1) zero-copy PK slicing.
//
//   `jsonb_ops`:
//     0x01  Object key / array string elem / root scalar string (<= 1024B, chunked)
//     0x02  Same as 0x01 when > 1024B (16B BE XXH3_128bits lossy fallback)
//     0x03  Direct object-property string value (<= 1024B, chunked)
//     0x04  Same as 0x03 when > 1024B (16B BE XXH3_128bits lossy fallback)
//     0x05  Scalar JSON null (1B)
//     0x06  Scalar JSON bool (2B: 0x00 false, 0x01 true)
//     0x07  Scalar JSON number (canonical MemComparable prefix-free encoding)
//
//   `jsonb_path_ops`:
//     0x10  Fixed 9-byte leaf-path hash (`0x10` + 8B BE XXH3_64bits rolling hash)
//
// Dependency Invariant:
//   Tier 2 (`src/common/types/`): depends only on `common/base/` and
//   `common/types/` (zero catalog, storage, optimizer, or execution headers).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/value.hpp"

namespace rocksql::jsonb {

// Maximum raw UTF-8 byte length stored verbatim in `jsonb_ops` tags `0x01` and
// `0x03`; longer strings hash lossily into fixed 17-byte tags `0x02` / `0x04`.
inline constexpr size_t kMaxGinStringKeyBytes = 1024;

// Maximum number of concurrent `TermCursor`s opened by a single GIN scan.
// `AND` nodes above this cap retain the 64 most selective terms (sound because
// residual recheck filters the superset); `OR` nodes or full trees exceeding
// this cap degrade to `FULL_SCAN_REQUIRED` so rows are never silently missed.
inline constexpr size_t kMaxGinQueryTerms = 64;

// Logical query tree compiled from one or more JSONB predicates and evaluated
// by `PhysicalGinIndexScan` via streaming `GinPkCursor`s.
enum class GinQueryNodeKind : uint8_t {
  TERM = 0,                // Single prefix-free encoded `gin_key`
  AND = 1,                 // Intersection of >= 2 children
  OR = 2,                  // Union of >= 2 children
  EMPTY_MATCH = 3,         // Guaranteed 0 rows (short-circuit)
  FULL_SCAN_REQUIRED = 4,  // Non-prunable (e.g. `@> '{}'`, large `OR`)
};

struct GinQueryNode {
  GinQueryNodeKind kind = GinQueryNodeKind::FULL_SCAN_REQUIRED;
  std::string key;                     // Populated iff `kind == TERM`
  std::vector<GinQueryNode> children;  // Populated iff `kind == AND / OR`
};

// Encodes an object key, array string element, or root scalar string into
// prefix-free `jsonb_ops` tag `0x01` (chunked) or `0x02` (16B XXH3_128 hash).
[[nodiscard]] std::string EncodeGinKeyOrElemString(std::string_view s);

// Encodes a direct object-property string value into prefix-free `jsonb_ops`
// tag `0x03` (chunked) or `0x04` (16B XXH3_128 hash).
[[nodiscard]] std::string EncodeGinObjectValueString(std::string_view s);

// Computes the exact 64-bit `jsonb_path_ops` leaf hash for `(object_path,
// leaf_tag, canonical_payload)`. Used identically by `ExtractGinKeys`,
// `ANALYZE` `JsonbColumnStats`, and CBO unindexed `doc->>'k' = 'v'` lookups.
[[nodiscard]] uint64_t ComputeJsonbPathLeafHash(
    std::span<const std::string_view> object_path, BinaryTag leaf_tag,
    std::string_view canonical_payload) noexcept;

// Computes the exact 64-bit `jsonb_path_ops` leaf hash for a Binary JSONB
// scalar (`kNull`, `kBoolFalse`, `kBoolTrue`, `kNumber`, `kString`) located at
// `object_path`. Returns `std::nullopt` if `scalar_jsonb_bin` is not a valid
// JSONB scalar.
[[nodiscard]] std::optional<uint64_t> ComputeJsonbPathScalarHash(
    std::span<const std::string_view> object_path,
    std::string_view scalar_jsonb_bin);

// Extracts all sorted, deduplicated prefix-free `gin_key`s for `jsonb_bin`
// under `opclass`. Walks Binary JSONB directly with zero DOM allocation.
void ExtractGinKeys(GinOpClassKind opclass, std::string_view jsonb_bin,
                    std::vector<std::string>* out_sorted_unique);

// Extracts sorted, deduplicated top-level `BinaryExists` keys (`<= max_bytes`)
// matching PostgreSQL `?` exact semantics: top-level object keys, top-level
// array string elements, or a root scalar string. Nested keys are excluded.
void ExtractJsonbTopLevelExistsKeys(
    std::string_view jsonb_bin, size_t max_key_bytes,
    std::vector<std::string>* out_sorted_unique);

// Extracts sorted, deduplicated 64-bit `jsonb_path_ops` leaf hashes across all
// depths of `jsonb_bin` (shared by `ANALYZE` and CBO `@>` selectivity).
void ExtractJsonbPathLeafHashes(std::string_view jsonb_bin,
                                std::vector<uint64_t>* out_sorted_unique);

// Parses either a native `ARRAY<TEXT>` `Value` or a legacy PostgreSQL `TEXT`
// array literal (`'{a,b}'`) into non-NULL strings and sets `*has_null_elem`.
// Returns `false` if the input is malformed or of an unsupported type.
[[nodiscard]] bool ExtractTextArrayStringsFromValue(
    const Value& val, std::vector<std::string>* out_non_null,
    bool* has_null_elem);

// Compiles a single normalized JSONB predicate (`op`, `rhs_val`) into a
// simplified `GinQueryNode` for `opclass`. `op` must be one of
// `JSON_CONTAINS` (caller flips `rhs <@ doc` into `JSON_CONTAINS`),
// `JSON_EXISTS`, `JSON_EXISTS_ANY`, or `JSON_EXISTS_ALL`.
[[nodiscard]] GinQueryNode ExtractGinQueryPlan(GinOpClassKind opclass,
                                               BinaryOp op,
                                               const Value& rhs_val);

// Flattens nested `AND`/`OR`, deduplicates `TERM`s, propagates `EMPTY_MATCH`
// and `FULL_SCAN_REQUIRED`, caps wide `AND` nodes soundly at 64 terms, and
// degrades wide `OR` nodes or over-budget trees cleanly to
// `FULL_SCAN_REQUIRED`.
[[nodiscard]] GinQueryNode SimplifyGinQueryNode(GinQueryNode node);

// Counts total `TERM` leaves in `node`.
[[nodiscard]] uint32_t CountGinQueryTerms(const GinQueryNode& node) noexcept;

}  // namespace rocksql::jsonb
