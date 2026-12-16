#pragma once

// =============================================================================
// graph_index/graph_node_dict.hpp — Two-Layer Node & Label Dictionaries
// =============================================================================
//
// Maps external SQL node keys (`INT64`, `UUID`, `TEXT`) and edge labels
// (`TEXT`, with `0 = NULL`) bidirectionally to dense 32-bit internal IDs:
//   - `GraphNodeDict`:
//       * Immutable compact mode (used by `GraphSegment`): stores external keys
//         in a single contiguous array (`int64_t[]`, `PgUuid[]`, or UTF-8
//         `offsets[] + char[]` arena) sorted in canonical SQL order so
//         `vid = 0 .. N-1` naturally matches ascending SQL `node_id` order.
//         Forward lookup (`Find`) uses zero-hash sorted binary search
//         (branchless for `INT64`/`UUID`, contiguous arena search for `TEXT`)
//         so immutable segments incur zero hash-table RAM or reload overhead.
//       * Appendable mutable mode (used by `GraphDeltaStore` &
//         `GraphRyowOverlay`): stores `TEXT` keys in a pointer-stable
//         `std::deque<std::string>` so `std::string_view` entries in the
//         forward hash table NEVER invalidate across arbitrary growth, with a
//         configurable `base_vid_offset` so delta/RYOW IDs form a disjoint
//         dense range above the base segment.
//   - `GraphLabelDict`:
//       * Reserves `0` (`kNullGraphLabelId`) for SQL NULL / unlabeled edges.
//       * Assigns `1 .. size()` to distinct non-NULL UTF-8 label strings.
//       * Immutable mode uses zero-hash sorted binary search over its
//         contiguous arena; mutable mode maintains an O(1) hash map.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/` and `graph_index/graph_types.hpp`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>
#include <xxhash.h>

#include "common/base/status.hpp"
#include "graph_index/graph_types.hpp"

namespace rocksql {

namespace graph_detail {

// Transparent XXH3-64 string hasher enabling zero-allocation `std::string_view`
// lookups into `ankerl::unordered_dense::map<std::string_view, ...>`.
struct TransparentGraphStrHash {
  using is_transparent = void;
  using is_avalanching = void;

  [[nodiscard]] size_t operator()(std::string_view sv) const noexcept {
    return static_cast<size_t>(XXH3_64bits(sv.data(), sv.size()));
  }
};

// XXH3-64 hasher for fixed 16-byte `PgUuid` keys.
struct GraphUuidHash {
  using is_avalanching = void;

  [[nodiscard]] size_t operator()(const PgUuid& uuid) const noexcept {
    return static_cast<size_t>(XXH3_64bits(uuid.bytes.data(), 16));
  }
};

}  // namespace graph_detail

// Bidirectional dictionary mapping external node keys (`INT64`/`UUID`/`TEXT`)
// to dense `GraphVid` IDs (`base_vid_offset .. base_vid_offset + size - 1`).
class GraphNodeDict {
 public:
  explicit GraphNodeDict(GraphNodeKeyKind kind = GraphNodeKeyKind::INT64,
                         GraphVid base_vid_offset = 0) noexcept;

  // Non-copyable because mutable mode's `text_to_vid_` stores `std::string_view`
  // keys pointing into `mut_text_storage_`; movable because `std::vector` and
  // `std::deque` transfer chunk ownership without relocating elements.
  GraphNodeDict(const GraphNodeDict&) = delete;
  GraphNodeDict& operator=(const GraphNodeDict&) = delete;
  GraphNodeDict(GraphNodeDict&&) noexcept = default;
  GraphNodeDict& operator=(GraphNodeDict&&) noexcept = default;

  // Builds a compact, immutable dictionary by deduplicating `keys` and sorting
  // them in canonical ascending `CompareGraphNodeKeys` order (`vid = 0..N-1`).
  // Rejects `uint32_t` node-count or 4 GiB text-arena overflow cleanly.
  [[nodiscard]] static Result<GraphNodeDict> BuildImmutableSorted(
      GraphNodeKeyKind kind, std::vector<GraphNodeKey> keys);

  // Reconstructs an immutable `INT64` dictionary from strictly ascending
  // deserialized keys (rejects unsorted or duplicate keys in O(N)).
  [[nodiscard]] static Result<GraphNodeDict> FromImmutableInt64(
      std::vector<int64_t> keys);

  // Reconstructs an immutable `UUID` dictionary from strictly ascending
  // deserialized keys in canonical byte order (rejects unsorted/duplicates).
  [[nodiscard]] static Result<GraphNodeDict> FromImmutableUuid(
      std::vector<PgUuid> keys);

  // Reconstructs an immutable `TEXT` dictionary from strictly ascending
  // deserialized arena arrays (`offsets.size() == num_nodes + 1`, monotonic,
  // `offsets.back() == arena.size()`).
  [[nodiscard]] static Result<GraphNodeDict> FromImmutableText(
      std::vector<uint32_t> offsets, std::vector<char> arena);

  // Looks up an existing key (O(log N) zero-hash sorted search when immutable,
  // O(1) hash lookup when mutable); returns `std::nullopt` if absent or if
  // `key.kind() != key_kind_`.
  [[nodiscard]] std::optional<GraphVid> Find(
      GraphNodeKeyView key) const noexcept;

  // Inserts `key` if absent (appendable mutable mode only) and returns its
  // assigned `GraphVid`. Fails with `INTERNAL_ERROR` if called on an immutable
  // dictionary, on key-kind mismatch, or on `uint32_t` ID space exhaustion.
  [[nodiscard]] Result<GraphVid> GetOrInsert(GraphNodeKeyView key);

  // Resolves a valid `GraphVid` in `[base_vid_offset_, base_vid_offset_ + size_)`
  // back to its external `GraphNodeKeyView` in O(1).
  [[nodiscard]] GraphNodeKeyView Resolve(GraphVid vid) const noexcept;

  [[nodiscard]] uint32_t size() const noexcept { return count_; }
  [[nodiscard]] bool empty() const noexcept { return count_ == 0u; }
  [[nodiscard]] GraphVid base_vid_offset() const noexcept {
    return base_vid_offset_;
  }
  [[nodiscard]] GraphNodeKeyKind key_kind() const noexcept { return key_kind_; }
  [[nodiscard]] bool is_immutable() const noexcept { return immutable_; }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept;

  // Contiguous storage accessors for `graph_format` binary serialization
  // (populated when `is_immutable() == true` for the matching `key_kind_`).
  [[nodiscard]] std::span<const int64_t> int64_keys() const noexcept {
    return vid_to_i64_;
  }
  [[nodiscard]] std::span<const PgUuid> uuid_keys() const noexcept {
    return vid_to_uuid_;
  }
  [[nodiscard]] std::span<const uint32_t> text_offsets() const noexcept {
    return imm_text_offsets_;
  }
  [[nodiscard]] std::span<const char> text_arena() const noexcept {
    return imm_text_arena_;
  }

 private:
  GraphNodeKeyKind key_kind_ = GraphNodeKeyKind::INT64;
  GraphVid base_vid_offset_ = 0;
  bool immutable_ = false;
  uint32_t count_ = 0;

  // Reverse tables (only the active `key_kind_` storage is populated).
  std::vector<int64_t> vid_to_i64_;
  std::vector<PgUuid> vid_to_uuid_;

  // Immutable contiguous TEXT arena (`imm_text_offsets_.size() == count_ + 1`).
  std::vector<uint32_t> imm_text_offsets_;
  std::vector<char> imm_text_arena_;

  // Pointer-stable mutable TEXT storage (`std::deque` never invalidates
  // element addresses on `push_back`, keeping `text_to_vid_` views valid).
  std::deque<std::string> mut_text_storage_;
  uint64_t mut_text_bytes_ = 0;

  // Forward hash maps populated ONLY in mutable mode (`immutable_ == false`).
  // Immutable dictionaries binary-search the sorted contiguous arrays directly.
  ankerl::unordered_dense::map<int64_t, GraphVid> i64_to_vid_;
  ankerl::unordered_dense::map<PgUuid, GraphVid, graph_detail::GraphUuidHash>
      uuid_to_vid_;
  ankerl::unordered_dense::map<std::string_view, GraphVid,
                               graph_detail::TransparentGraphStrHash,
                               std::equal_to<>>
      text_to_vid_;
};

// Bidirectional dictionary mapping non-NULL edge label strings to dense 1-based
// `GraphLabelId`s (`0 = kNullGraphLabelId` is permanently reserved for NULL).
class GraphLabelDict {
 public:
  GraphLabelDict() = default;

  // Non-copyable because mutable mode's `label_to_id_` stores `std::string_view`
  // keys pointing into `mut_storage_`.
  GraphLabelDict(const GraphLabelDict&) = delete;
  GraphLabelDict& operator=(const GraphLabelDict&) = delete;
  GraphLabelDict(GraphLabelDict&&) noexcept = default;
  GraphLabelDict& operator=(GraphLabelDict&&) noexcept = default;

  // Builds a compact, immutable dictionary by deduplicating and sorting
  // `labels` lexicographically (`1 .. N`). Rejects 30-bit label-count or
  // 4 GiB text-arena overflow cleanly.
  [[nodiscard]] static Result<GraphLabelDict> BuildImmutableSorted(
      std::vector<std::string> labels);

  // Reconstructs an immutable label dictionary from strictly ascending
  // deserialized arena arrays (`offsets.size() == num_labels + 1`, monotonic,
  // `offsets.back() == arena.size()`).
  [[nodiscard]] static Result<GraphLabelDict> FromImmutableText(
      std::vector<uint32_t> offsets, std::vector<char> arena);

  // Looks up a non-NULL label string (O(log L) zero-hash sorted search when
  // immutable, O(1) hash lookup when mutable); returns `std::nullopt` if absent.
  [[nodiscard]] std::optional<GraphLabelId> Find(
      std::string_view label) const noexcept;

  // Inserts a non-NULL label if absent (appendable mutable mode only) and
  // returns its 1-based `GraphLabelId`.
  [[nodiscard]] Result<GraphLabelId> GetOrInsert(std::string_view label);

  // Resolves a `GraphLabelId` back to its UTF-8 string view; returns
  // `std::nullopt` for `kNullGraphLabelId` (`0`) or out-of-range IDs.
  [[nodiscard]] std::optional<std::string_view> LabelOf(
      GraphLabelId id) const noexcept;

  [[nodiscard]] uint32_t size() const noexcept { return count_; }
  [[nodiscard]] bool empty() const noexcept { return count_ == 0u; }
  [[nodiscard]] bool is_immutable() const noexcept { return immutable_; }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept;

  [[nodiscard]] std::span<const uint32_t> text_offsets() const noexcept {
    return imm_offsets_;
  }
  [[nodiscard]] std::span<const char> text_arena() const noexcept {
    return imm_arena_;
  }

 private:
  bool immutable_ = false;
  uint32_t count_ = 0;

  std::vector<uint32_t> imm_offsets_;
  std::vector<char> imm_arena_;

  std::deque<std::string> mut_storage_;
  uint64_t mut_text_bytes_ = 0;

  // Populated ONLY in mutable mode (`immutable_ == false`).
  ankerl::unordered_dense::map<std::string_view, GraphLabelId,
                               graph_detail::TransparentGraphStrHash,
                               std::equal_to<>>
      label_to_id_;
};

}  // namespace rocksql
