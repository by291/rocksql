// =============================================================================
// graph_index/graph_node_dict.cpp — Two-Layer Node & Label Dictionary Impls
// =============================================================================

#include "graph_index/graph_node_dict.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <utility>

namespace rocksql {

namespace {

// Upper bound on label IDs so the top 2 bits of `raw_label_tag` in
// `GraphNeighborEdge` remain permanently available for layer encoding
// (`0 = base`, `1 = delta`, `2 = ryow`).
inline constexpr uint32_t kMaxGraphLabelId = (1u << 30) - 1u;

// Returns the UTF-8 string view stored at `idx` inside a validated contiguous
// `(offsets, arena)` pair.
[[nodiscard]] std::string_view TextArenaView(std::span<const uint32_t> offsets,
                                             std::span<const char> arena,
                                             uint32_t idx) noexcept {
  const uint32_t start = offsets[idx];
  const uint32_t len = offsets[idx + 1u] - start;
  return std::string_view(len == 0u ? "" : (arena.data() + start), len);
}

// Validates a deserialized contiguous UTF-8 offset/arena table (`offsets[0]==0`,
// monotonically non-decreasing, `offsets.back() == arena.size()`) AND verifies
// that stored strings are strictly ascending in canonical bytewise order
// (simultaneously rejecting unsorted and duplicate entries with zero extra RAM).
[[nodiscard]] Status ValidateStrictSortedTextArena(
    std::span<const uint32_t> offsets, std::span<const char> arena,
    std::string_view label) {
  if (offsets.empty()) {
    if (!arena.empty()) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "{}: non-empty arena with empty offsets", label);
    }
    return Status::Ok();
  }

  if (offsets.front() != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "{}: first text offset must be 0", label);
  }

  for (size_t i = 1; i < offsets.size(); ++i) {
    if (offsets[i] < offsets[i - 1]) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "{}: text offsets are not monotonic at index {}",
                            label, i);
    }
  }

  if (static_cast<size_t>(offsets.back()) != arena.size()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "{}: final text offset {} != arena size {}", label,
                          offsets.back(), arena.size());
  }

  const uint32_t count = static_cast<uint32_t>(offsets.size() - 1u);
  for (uint32_t i = 1; i < count; ++i) {
    if (TextArenaView(offsets, arena, i - 1u) >=
        TextArenaView(offsets, arena, i)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "{}: text keys are not strictly ascending at index {}", label, i);
    }
  }

  return Status::Ok();
}

// Branchless binary search over a strictly ascending `int64_t` slice.
// Compiles the inner step to `cmp + csel/cmov` with zero branch mispredictions.
[[nodiscard]] std::optional<uint32_t> BranchlessFindInt64(
    std::span<const int64_t> keys, int64_t target) noexcept {
  if (keys.empty()) {
    return std::nullopt;
  }

  size_t base = 0;
  size_t len = keys.size();
  while (len > 1u) {
    const size_t half = len >> 1u;
    base += (keys[base + half] <= target) ? half : 0u;
    len -= half;
  }

  return (keys[base] == target)
             ? std::optional<uint32_t>(static_cast<uint32_t>(base))
             : std::nullopt;
}

// Branchless binary search over a strictly ascending `PgUuid` slice ordered by
// canonical unsigned big-endian bytes (`ComparePgUuid`).
[[nodiscard]] std::optional<uint32_t> BranchlessFindUuid(
    std::span<const PgUuid> keys, const PgUuid& target) noexcept {
  if (keys.empty()) {
    return std::nullopt;
  }

  size_t base = 0;
  size_t len = keys.size();
  while (len > 1u) {
    const size_t half = len >> 1u;
    base += (ComparePgUuid(keys[base + half], target) <= 0) ? half : 0u;
    len -= half;
  }

  return (ComparePgUuid(keys[base], target) == 0)
             ? std::optional<uint32_t>(static_cast<uint32_t>(base))
             : std::nullopt;
}

// Binary search over a strictly ascending contiguous UTF-8 `(offsets, arena)`
// table (`count == offsets.size() - 1`).
[[nodiscard]] std::optional<uint32_t> BinarySearchSortedTextArena(
    std::span<const uint32_t> offsets, std::span<const char> arena,
    uint32_t count, std::string_view target) noexcept {
  uint32_t lo = 0;
  uint32_t hi = count;
  while (lo < hi) {
    const uint32_t mid = lo + ((hi - lo) >> 1u);
    const int cmp = TextArenaView(offsets, arena, mid).compare(target);
    if (cmp < 0) {
      lo = mid + 1u;
    } else if (cmp > 0) {
      hi = mid;
    } else {
      return mid;
    }
  }
  return std::nullopt;
}

}  // namespace

// -----------------------------------------------------------------------------
// GraphNodeDict
// -----------------------------------------------------------------------------

GraphNodeDict::GraphNodeDict(GraphNodeKeyKind kind,
                             GraphVid base_vid_offset) noexcept
    : key_kind_(kind), base_vid_offset_(base_vid_offset) {}

Result<GraphNodeDict> GraphNodeDict::BuildImmutableSorted(
    GraphNodeKeyKind kind, std::vector<GraphNodeKey> keys) {
  GraphNodeDict dict(kind, /*base_vid_offset=*/0);
  dict.immutable_ = true;

  if (keys.empty()) {
    if (kind == GraphNodeKeyKind::TEXT) {
      dict.imm_text_offsets_.push_back(0u);
    }
    return dict;
  }

  std::sort(keys.begin(), keys.end(),
            [](const GraphNodeKey& a, const GraphNodeKey& b) noexcept {
              return CompareGraphNodeKeys(a.AsView(), b.AsView()) < 0;
            });
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

  if (keys.size() >= static_cast<size_t>(kInvalidGraphVid)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphNodeDict: node count exceeds uint32_t limit");
  }

  dict.count_ = static_cast<uint32_t>(keys.size());

  switch (kind) {
    case GraphNodeKeyKind::INT64: {
      dict.vid_to_i64_.reserve(keys.size());
      for (const auto& k : keys) {
        dict.vid_to_i64_.push_back(k.as_int64());
      }
      break;
    }

    case GraphNodeKeyKind::UUID: {
      dict.vid_to_uuid_.reserve(keys.size());
      for (const auto& k : keys) {
        dict.vid_to_uuid_.push_back(k.as_uuid());
      }
      break;
    }

    case GraphNodeKeyKind::TEXT: {
      uint64_t total_chars = 0;
      for (const auto& k : keys) {
        total_chars += static_cast<uint64_t>(k.as_text().size());
        if (total_chars >
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "GraphNodeDict: TEXT node arena exceeds 4 GiB uint32_t limit");
        }
      }
      dict.imm_text_offsets_.reserve(keys.size() + 1);
      dict.imm_text_arena_.reserve(static_cast<size_t>(total_chars));
      dict.imm_text_offsets_.push_back(0u);
      for (const auto& k : keys) {
        const std::string& s = k.as_text();
        dict.imm_text_arena_.insert(dict.imm_text_arena_.end(), s.begin(),
                                    s.end());
        dict.imm_text_offsets_.push_back(
            static_cast<uint32_t>(dict.imm_text_arena_.size()));
      }
      break;
    }
  }

  // Immutable dictionaries binary-search the sorted contiguous arrays directly
  // with zero forward hash-map allocation.
  return dict;
}

Result<GraphNodeDict> GraphNodeDict::FromImmutableInt64(
    std::vector<int64_t> keys) {
  if (keys.size() >= static_cast<size_t>(kInvalidGraphVid)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphNodeDict: INT64 node count exceeds uint32_t");
  }

  for (size_t i = 1; i < keys.size(); ++i) {
    if (keys[i - 1] >= keys[i]) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "GraphNodeDict: INT64 keys are not strictly ascending at index {}",
          i);
    }
  }

  GraphNodeDict dict(GraphNodeKeyKind::INT64, 0u);
  dict.immutable_ = true;
  dict.count_ = static_cast<uint32_t>(keys.size());
  dict.vid_to_i64_ = std::move(keys);
  return dict;
}

Result<GraphNodeDict> GraphNodeDict::FromImmutableUuid(
    std::vector<PgUuid> keys) {
  if (keys.size() >= static_cast<size_t>(kInvalidGraphVid)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphNodeDict: UUID node count exceeds uint32_t");
  }

  for (size_t i = 1; i < keys.size(); ++i) {
    if (ComparePgUuid(keys[i - 1], keys[i]) >= 0) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "GraphNodeDict: UUID keys are not strictly ascending at index {}", i);
    }
  }

  GraphNodeDict dict(GraphNodeKeyKind::UUID, 0u);
  dict.immutable_ = true;
  dict.count_ = static_cast<uint32_t>(keys.size());
  dict.vid_to_uuid_ = std::move(keys);
  return dict;
}

Result<GraphNodeDict> GraphNodeDict::FromImmutableText(
    std::vector<uint32_t> offsets, std::vector<char> arena) {
  Status st = ValidateStrictSortedTextArena(offsets, arena, "GraphNodeDict");
  if (!st.ok()) {
    return st;
  }

  const size_t n = offsets.empty() ? 0u : (offsets.size() - 1u);
  if (n >= static_cast<size_t>(kInvalidGraphVid)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphNodeDict: TEXT node count exceeds uint32_t");
  }

  GraphNodeDict dict(GraphNodeKeyKind::TEXT, 0u);
  dict.immutable_ = true;
  dict.count_ = static_cast<uint32_t>(n);
  dict.imm_text_offsets_ = std::move(offsets);
  if (dict.imm_text_offsets_.empty()) {
    dict.imm_text_offsets_.push_back(0u);
  }
  dict.imm_text_arena_ = std::move(arena);
  return dict;
}

std::optional<GraphVid> GraphNodeDict::Find(
    GraphNodeKeyView key) const noexcept {
  if (key.kind() != key_kind_ || count_ == 0u) {
    return std::nullopt;
  }

  if (immutable_) {
    std::optional<uint32_t> local;
    switch (key_kind_) {
      case GraphNodeKeyKind::INT64:
        local = BranchlessFindInt64(vid_to_i64_, key.as_int64());
        break;
      case GraphNodeKeyKind::UUID:
        local = BranchlessFindUuid(vid_to_uuid_, key.as_uuid());
        break;
      case GraphNodeKeyKind::TEXT:
        local = BinarySearchSortedTextArena(imm_text_offsets_, imm_text_arena_,
                                            count_, key.as_text());
        break;
    }
    return local.has_value()
               ? std::optional<GraphVid>(base_vid_offset_ + *local)
               : std::nullopt;
  }

  switch (key_kind_) {
    case GraphNodeKeyKind::INT64: {
      const auto it = i64_to_vid_.find(key.as_int64());
      return (it != i64_to_vid_.end()) ? std::optional<GraphVid>(it->second)
                                       : std::nullopt;
    }

    case GraphNodeKeyKind::UUID: {
      const auto it = uuid_to_vid_.find(key.as_uuid());
      return (it != uuid_to_vid_.end()) ? std::optional<GraphVid>(it->second)
                                        : std::nullopt;
    }

    case GraphNodeKeyKind::TEXT: {
      const auto it = text_to_vid_.find(key.as_text());
      return (it != text_to_vid_.end()) ? std::optional<GraphVid>(it->second)
                                        : std::nullopt;
    }
  }

  return std::nullopt;
}

Result<GraphVid> GraphNodeDict::GetOrInsert(GraphNodeKeyView key) {
  if (immutable_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphNodeDict::GetOrInsert called on immutable dictionary");
  }
  if (key.kind() != key_kind_) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GraphNodeDict::GetOrInsert key kind mismatch");
  }

  if (const auto existing = Find(key); existing.has_value()) {
    return *existing;
  }

  const uint64_t next_vid_u64 =
      static_cast<uint64_t>(base_vid_offset_) + static_cast<uint64_t>(count_);
  if (next_vid_u64 >= static_cast<uint64_t>(kInvalidGraphVid)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphNodeDict: vertex ID space exhausted");
  }

  const auto vid = static_cast<GraphVid>(next_vid_u64);
  ++count_;

  switch (key_kind_) {
    case GraphNodeKeyKind::INT64:
      vid_to_i64_.push_back(key.as_int64());
      i64_to_vid_.emplace(key.as_int64(), vid);
      break;

    case GraphNodeKeyKind::UUID:
      vid_to_uuid_.push_back(key.as_uuid());
      uuid_to_vid_.emplace(key.as_uuid(), vid);
      break;

    case GraphNodeKeyKind::TEXT: {
      mut_text_storage_.emplace_back(key.as_text());
      const std::string& stored = mut_text_storage_.back();
      mut_text_bytes_ += sizeof(std::string) + stored.capacity();
      text_to_vid_.emplace(std::string_view(stored), vid);
      break;
    }
  }

  return vid;
}

GraphNodeKeyView GraphNodeDict::Resolve(GraphVid vid) const noexcept {
  assert(vid >= base_vid_offset_ && (vid - base_vid_offset_) < count_);
  const uint32_t local = vid - base_vid_offset_;

  switch (key_kind_) {
    case GraphNodeKeyKind::INT64:
      return GraphNodeKeyView::Int64(vid_to_i64_[local]);

    case GraphNodeKeyKind::UUID:
      return GraphNodeKeyView::Uuid(vid_to_uuid_[local]);

    case GraphNodeKeyKind::TEXT: {
      if (immutable_) {
        const uint32_t start = imm_text_offsets_[local];
        const uint32_t len = imm_text_offsets_[local + 1] - start;
        return GraphNodeKeyView::Text(std::string_view(
            len == 0u ? "" : (imm_text_arena_.data() + start), len));
      }
      return GraphNodeKeyView::Text(mut_text_storage_[local]);
    }
  }

  return GraphNodeKeyView::Int64(0);
}

uint64_t GraphNodeDict::EstimatedMemoryBytes() const noexcept {
  uint64_t bytes = sizeof(GraphNodeDict);
  bytes += vid_to_i64_.capacity() * sizeof(int64_t);
  bytes += vid_to_uuid_.capacity() * sizeof(PgUuid);
  bytes += imm_text_offsets_.capacity() * sizeof(uint32_t);
  bytes += imm_text_arena_.capacity() * sizeof(char);
  bytes += mut_text_bytes_;
  // Approximate `ankerl::unordered_dense::map` bucket + flat value array cost.
  bytes += i64_to_vid_.size() * (sizeof(int64_t) + sizeof(GraphVid) + 8u);
  bytes += uuid_to_vid_.size() * (sizeof(PgUuid) + sizeof(GraphVid) + 8u);
  bytes +=
      text_to_vid_.size() * (sizeof(std::string_view) + sizeof(GraphVid) + 8u);
  return bytes;
}

// -----------------------------------------------------------------------------
// GraphLabelDict
// -----------------------------------------------------------------------------

Result<GraphLabelDict> GraphLabelDict::BuildImmutableSorted(
    std::vector<std::string> labels) {
  GraphLabelDict dict;
  dict.immutable_ = true;

  if (labels.empty()) {
    dict.imm_offsets_.push_back(0u);
    return dict;
  }

  std::sort(labels.begin(), labels.end());
  labels.erase(std::unique(labels.begin(), labels.end()), labels.end());

  if (labels.size() > static_cast<size_t>(kMaxGraphLabelId)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphLabelDict: label count exceeds 30-bit limit");
  }

  dict.count_ = static_cast<uint32_t>(labels.size());
  uint64_t total_chars = 0;
  for (const auto& s : labels) {
    total_chars += static_cast<uint64_t>(s.size());
    if (total_chars >
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "GraphLabelDict: label arena exceeds 4 GiB uint32_t limit");
    }
  }

  dict.imm_offsets_.reserve(labels.size() + 1);
  dict.imm_arena_.reserve(static_cast<size_t>(total_chars));
  dict.imm_offsets_.push_back(0u);
  for (const auto& s : labels) {
    dict.imm_arena_.insert(dict.imm_arena_.end(), s.begin(), s.end());
    dict.imm_offsets_.push_back(static_cast<uint32_t>(dict.imm_arena_.size()));
  }

  // Immutable label dictionaries binary-search `(imm_offsets_, imm_arena_)`
  // directly with zero forward hash-map allocation.
  return dict;
}

Result<GraphLabelDict> GraphLabelDict::FromImmutableText(
    std::vector<uint32_t> offsets, std::vector<char> arena) {
  Status st = ValidateStrictSortedTextArena(offsets, arena, "GraphLabelDict");
  if (!st.ok()) {
    return st;
  }

  const size_t n = offsets.empty() ? 0u : (offsets.size() - 1u);
  if (n > static_cast<size_t>(kMaxGraphLabelId)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphLabelDict: label count exceeds 30-bit limit");
  }

  GraphLabelDict dict;
  dict.immutable_ = true;
  dict.count_ = static_cast<uint32_t>(n);
  dict.imm_offsets_ = std::move(offsets);
  if (dict.imm_offsets_.empty()) {
    dict.imm_offsets_.push_back(0u);
  }
  dict.imm_arena_ = std::move(arena);
  return dict;
}

std::optional<GraphLabelId> GraphLabelDict::Find(
    std::string_view label) const noexcept {
  if (count_ == 0u) {
    return std::nullopt;
  }

  if (immutable_) {
    const auto idx =
        BinarySearchSortedTextArena(imm_offsets_, imm_arena_, count_, label);
    return idx.has_value() ? std::optional<GraphLabelId>(
                                 static_cast<GraphLabelId>(*idx + 1u))
                           : std::nullopt;
  }

  const auto it = label_to_id_.find(label);
  return (it != label_to_id_.end()) ? std::optional<GraphLabelId>(it->second)
                                    : std::nullopt;
}

Result<GraphLabelId> GraphLabelDict::GetOrInsert(std::string_view label) {
  if (immutable_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphLabelDict::GetOrInsert called on immutable dictionary");
  }

  if (const auto existing = Find(label); existing.has_value()) {
    return *existing;
  }

  if (count_ >= kMaxGraphLabelId) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphLabelDict: label ID space exhausted");
  }

  mut_storage_.emplace_back(label);
  const std::string& stored = mut_storage_.back();
  mut_text_bytes_ += sizeof(std::string) + stored.capacity();
  ++count_;
  const auto id = static_cast<GraphLabelId>(count_);
  label_to_id_.emplace(std::string_view(stored), id);
  return id;
}

std::optional<std::string_view> GraphLabelDict::LabelOf(
    GraphLabelId id) const noexcept {
  if (id == kNullGraphLabelId || id > count_) {
    return std::nullopt;
  }

  const uint32_t idx = id - 1u;
  if (immutable_) {
    const uint32_t start = imm_offsets_[idx];
    const uint32_t len = imm_offsets_[idx + 1] - start;
    return std::string_view(len == 0u ? "" : (imm_arena_.data() + start), len);
  }
  return std::string_view(mut_storage_[idx]);
}

uint64_t GraphLabelDict::EstimatedMemoryBytes() const noexcept {
  uint64_t bytes = sizeof(GraphLabelDict);
  bytes += imm_offsets_.capacity() * sizeof(uint32_t);
  bytes += imm_arena_.capacity() * sizeof(char);
  bytes += mut_text_bytes_;
  bytes += label_to_id_.size() *
           (sizeof(std::string_view) + sizeof(GraphLabelId) + 8u);
  return bytes;
}

}  // namespace rocksql
