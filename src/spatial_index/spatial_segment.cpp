// =============================================================================
// spatial_index/spatial_segment.cpp — Persistent `.rtree` Segment & Manifest
// =============================================================================

#include "spatial_index/spatial_segment.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/atomic_file.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"

namespace rocksql {

// Pre-Flight Ruling 1: keep `index_enums.hpp` strictly Tier-1 stdlib-only and
// pin the spatial vs STR-Tree capacity bounds together at compile time here.
static_assert(kDefaultSpatialNodeCapacity == kDefaultStrTreeNodeCapacity &&
              kMinSpatialNodeCapacity == kMinStrTreeNodeCapacity &&
              kMaxSpatialNodeCapacity == kMaxStrTreeNodeCapacity);

namespace {

constexpr std::string_view kRtreeMagic = "RSRT";
constexpr std::string_view kManifestMagic = "RSMF";
constexpr size_t kManifestFixedBytes = 60;  // 4+4+8+8+8+8+8+4 + 8 checksum
constexpr size_t kMaxTreeFilenameBytes = 4096;
constexpr size_t kMaxStrTreeItems = static_cast<size_t>(1u) << 30;

[[nodiscard]] bool IsValidSridSummary(int32_t srid) noexcept {
  return srid == -1 || IsValidGeometrySrid(srid);
}

[[nodiscard]] bool IsValidPlainFilename(std::string_view name) noexcept {
  if (name.empty() || name.size() > kMaxTreeFilenameBytes) {
    return false;
  }
  if (name == "." || name == "..") {
    return false;
  }
  return name.find('/') == std::string_view::npos &&
         name.find('\\') == std::string_view::npos &&
         name.find('\0') == std::string_view::npos;
}

void AppendF64Le(std::string* out, double v) {
  binary_codec::AppendU64Le(out, std::bit_cast<uint64_t>(v));
}

void AppendBBoxLe(std::string* out, const BBox2D& bbox) {
  AppendF64Le(out, bbox.min_x);
  AppendF64Le(out, bbox.min_y);
  AppendF64Le(out, bbox.max_x);
  AppendF64Le(out, bbox.max_y);
}

[[nodiscard]] double DecodeF64Le(const uint8_t* p) noexcept {
  return std::bit_cast<double>(binary_codec::DecodeU64Le(p));
}

[[nodiscard]] BBox2D DecodeBBoxLe(const uint8_t* p) noexcept {
  return BBox2D{
      DecodeF64Le(p),
      DecodeF64Le(p + 8),
      DecodeF64Le(p + 16),
      DecodeF64Le(p + 24),
  };
}

[[nodiscard]] bool BBoxBitsEqual(const BBox2D& a, const BBox2D& b) noexcept {
  return std::bit_cast<uint64_t>(a.min_x) == std::bit_cast<uint64_t>(b.min_x) &&
         std::bit_cast<uint64_t>(a.min_y) == std::bit_cast<uint64_t>(b.min_y) &&
         std::bit_cast<uint64_t>(a.max_x) == std::bit_cast<uint64_t>(b.max_x) &&
         std::bit_cast<uint64_t>(a.max_y) == std::bit_cast<uint64_t>(b.max_y);
}

}  // namespace

namespace spatial_format {

std::string TreeFileName(uint64_t gen) {
  return "tree_" + std::to_string(gen) + ".rtree";
}

std::filesystem::path TreeFilePath(const std::filesystem::path& artifact_dir,
                                   uint64_t gen) {
  return artifact_dir / TreeFileName(gen);
}

std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir) {
  return artifact_dir / "manifest.bin";
}

}  // namespace spatial_format

Status WriteSpatialManifestAtomic(const std::filesystem::path& dir,
                                  const SpatialManifest& manifest) {
  if (!IsValidPlainFilename(manifest.tree_filename)) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "SpatialManifest: invalid tree_filename '{}'", manifest.tree_filename);
  }

  // Layout:
  //   [0..4)     magic "RSMF"
  //   [4..8)     version = 1 (u32 LE)
  //   [8..16)    applied_ts (u64 LE)
  //   [16..24)   min_visible_snapshot_ts (u64 LE)
  //   [24..32)   active_gen (u64 LE)
  //   [32..40)   item_count (u64 LE)
  //   [40..48)   empty_count (u64 LE)
  //   [48..52)   filename_len (u32 LE)
  //   [52..52+L) filename
  //   [52+L..60+L) xxh3_64 (u64 LE)
  std::string body;
  body.reserve(kManifestFixedBytes + manifest.tree_filename.size());
  body.append(kManifestMagic.data(), kManifestMagic.size());
  binary_codec::AppendU32Le(&body, spatial_format::kManifestFormatVersion);
  binary_codec::AppendU64Le(&body, manifest.applied_ts);
  binary_codec::AppendU64Le(&body, manifest.min_visible_snapshot_ts);
  binary_codec::AppendU64Le(&body, manifest.active_gen);
  binary_codec::AppendU64Le(&body, manifest.item_count);
  binary_codec::AppendU64Le(&body, manifest.empty_count);
  binary_codec::AppendU32Le(
      &body, static_cast<uint32_t>(manifest.tree_filename.size()));
  body.append(manifest.tree_filename);

  const uint64_t checksum = HashBytes64(body);
  binary_codec::AppendU64Le(&body, checksum);

  return atomic_file::WriteFileAtomically(
      spatial_format::ManifestFilePath(dir), body);
}

Result<SpatialManifest> LoadSpatialManifest(const std::filesystem::path& dir) {
  const auto path = spatial_format::ManifestFilePath(dir);
  std::string raw;
  if (Status st = atomic_file::ReadEntireFile(path, &raw); !st.ok()) {
    return st;
  }

  if (raw.size() < kManifestFixedBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialManifest: truncated file '{}' ({} bytes)",
                          path.string(), raw.size());
  }

  if (std::string_view(raw.data(), kManifestMagic.size()) != kManifestMagic) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialManifest: invalid magic in '{}'",
                          path.string());
  }

  const auto* p = reinterpret_cast<const uint8_t*>(raw.data());
  const uint32_t version = binary_codec::DecodeU32Le(p + 4);
  if (version != spatial_format::kManifestFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialManifest: unsupported version {} in '{}'",
                          version, path.string());
  }

  const uint32_t filename_len = binary_codec::DecodeU32Le(p + 48);
  if (static_cast<size_t>(filename_len) > raw.size() - kManifestFixedBytes ||
      raw.size() != kManifestFixedBytes + static_cast<size_t>(filename_len)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialManifest: filename length mismatch in '{}' (len={}, size={})",
        path.string(), filename_len, raw.size());
  }

  const size_t checksum_offset = raw.size() - sizeof(uint64_t);
  const uint64_t expected_checksum =
      binary_codec::DecodeU64Le(p + checksum_offset);
  const uint64_t actual_checksum =
      HashBytes64(std::string_view(raw.data(), checksum_offset));
  if (actual_checksum != expected_checksum) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialManifest: XXH3 checksum mismatch in '{}'",
                          path.string());
  }

  const std::string_view filename(raw.data() + 52, filename_len);
  if (!IsValidPlainFilename(filename)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialManifest: invalid tree_filename '{}' in '{}'",
                          filename, path.string());
  }

  SpatialManifest out;
  out.applied_ts = binary_codec::DecodeU64Le(p + 8);
  out.min_visible_snapshot_ts = binary_codec::DecodeU64Le(p + 16);
  out.active_gen = binary_codec::DecodeU64Le(p + 24);
  out.item_count = binary_codec::DecodeU64Le(p + 32);
  out.empty_count = binary_codec::DecodeU64Le(p + 40);
  out.tree_filename = std::string(filename);
  return out;
}

Result<std::shared_ptr<SpatialSegment>> SpatialSegment::BuildFromEntries(
    uint16_t node_capacity, std::vector<SpatialSegmentEntry> entries,
    uint64_t empty_count, int32_t uniform_srid) {
  if (!IsValidSridSummary(uniform_srid)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "SpatialSegment: invalid uniform_srid {}",
                          uniform_srid);
  }
  if (entries.size() > kMaxStrTreeItems) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "SpatialSegment: entry count {} exceeds max {}",
                          entries.size(), kMaxStrTreeItems);
  }

  uint64_t total_pk_bytes = 0;
  for (const SpatialSegmentEntry& e : entries) {
    total_pk_bytes += e.logical_pk.size();
    if (total_pk_bytes > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(
          SqlState::PROGRAM_LIMIT_EXCEEDED,
          "SpatialSegment: total primary-key blob size exceeds 4 GiB");
    }
  }

  std::vector<uint32_t> pk_offsets;
  pk_offsets.reserve(entries.size() + 1u);
  std::string pk_bytes;
  pk_bytes.reserve(static_cast<size_t>(total_pk_bytes));

  std::vector<StrTreeItem> items;
  items.reserve(entries.size());

  uint32_t cursor = 0;
  pk_offsets.push_back(0u);
  for (size_t i = 0; i < entries.size(); ++i) {
    const SpatialSegmentEntry& e = entries[i];
    pk_bytes.append(e.logical_pk);
    cursor += static_cast<uint32_t>(e.logical_pk.size());
    pk_offsets.push_back(cursor);
    items.push_back(StrTreeItem{e.bbox, static_cast<uint64_t>(i)});
  }

  auto tree_res = StrTree::Build(std::move(items), node_capacity);
  if (!tree_res.ok()) {
    return tree_res.status();
  }

  return std::shared_ptr<SpatialSegment>(new SpatialSegment(
      std::move(tree_res).value(), std::move(pk_offsets), std::move(pk_bytes),
      empty_count, uniform_srid));
}

Status SpatialSegment::SaveToFile(const std::filesystem::path& path) const {
  const auto& nodes = tree_.nodes();
  const auto& items = tree_.items();

  if (pk_bytes_.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::PROGRAM_LIMIT_EXCEEDED,
        "SpatialSegment::SaveToFile: pk_bytes exceeds uint32_t limit");
  }
  if (pk_offsets_.size() != items.size() + 1u) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpatialSegment::SaveToFile: pk_offsets size mismatch");
  }

  const uint32_t node_count = static_cast<uint32_t>(nodes.size());
  const uint32_t item_count = static_cast<uint32_t>(items.size());
  const uint64_t pk_blob_bytes = pk_bytes_.size();

  const size_t body_bytes =
      static_cast<size_t>(node_count) * sizeof(StrTreeNode) +
      static_cast<size_t>(item_count) * sizeof(StrTreeItem) +
      pk_offsets_.size() * sizeof(uint32_t) +
      static_cast<size_t>(pk_blob_bytes);

  std::string out;
  out.reserve(spatial_format::kRtreeHeaderBytes + body_bytes +
              spatial_format::kRtreeTrailerBytes);

  // [Header: 80 bytes]
  //   0..3   magic ("RSRT")
  //   4..5   format_version (u16 = 1)
  //   6..7   node_capacity (u16)
  //   8..11  node_count (u32)
  //   12..15 item_count (u32)
  //   16..23 empty_count (u64)
  //   24..27 uniform_srid (i32)
  //   28..31 flags (u32 = 0)
  //   32..63 extent_bbox (4 x f64)
  //   64..71 pk_blob_bytes (u64)
  //   72..79 reserved (u64 = 0)
  out.append(kRtreeMagic.data(), kRtreeMagic.size());
  binary_codec::AppendU16Le(&out, spatial_format::kRtreeFormatVersion);
  binary_codec::AppendU16Le(&out, tree_.node_capacity());
  binary_codec::AppendU32Le(&out, node_count);
  binary_codec::AppendU32Le(&out, item_count);
  binary_codec::AppendU64Le(&out, empty_count_);
  binary_codec::AppendU32Le(&out, static_cast<uint32_t>(uniform_srid_));
  binary_codec::AppendU32Le(&out, 0u);
  AppendBBoxLe(&out, tree_.extent_bbox());
  binary_codec::AppendU64Le(&out, pk_blob_bytes);
  binary_codec::AppendU64Le(&out, 0u);

  // [Body]
  for (const StrTreeNode& n : nodes) {
    AppendBBoxLe(&out, n.bbox);
    binary_codec::AppendU32Le(&out, n.child_offset);
    binary_codec::AppendU32Le(&out, n.child_count_and_leaf);
  }
  for (const StrTreeItem& it : items) {
    AppendBBoxLe(&out, it.bbox);
    binary_codec::AppendU64Le(&out, it.payload_id);
  }
  for (uint32_t off : pk_offsets_) {
    binary_codec::AppendU32Le(&out, off);
  }
  out.append(pk_bytes_);

  // [Trailer: 16 bytes]
  //   xxh3_64 (u64 LE over Header + Body)
  //   magic   ("RSRT")
  //   pad     (u32 = 0)
  const uint64_t checksum = HashBytes64(out);
  binary_codec::AppendU64Le(&out, checksum);
  out.append(kRtreeMagic.data(), kRtreeMagic.size());
  binary_codec::AppendU32Le(&out, 0u);

  return atomic_file::WriteFileAtomically(path, out);
}

Result<std::shared_ptr<SpatialSegment>> SpatialSegment::LoadFromFile(
    const std::filesystem::path& path) {
  std::string raw;
  if (Status st = atomic_file::ReadEntireFile(path, &raw); !st.ok()) {
    return st;
  }

  constexpr size_t kMinFileBytes = spatial_format::kRtreeHeaderBytes +
                                   sizeof(uint32_t) +
                                   spatial_format::kRtreeTrailerBytes;
  if (raw.size() < kMinFileBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: truncated .rtree '{}' ({} bytes)",
                          path.string(), raw.size());
  }

  const auto* base = reinterpret_cast<const uint8_t*>(raw.data());
  if (std::string_view(raw.data(), kRtreeMagic.size()) != kRtreeMagic) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: invalid header magic in '{}'",
                          path.string());
  }

  const size_t trailer_pos = raw.size() - spatial_format::kRtreeTrailerBytes;
  if (std::string_view(raw.data() + trailer_pos + 8, kRtreeMagic.size()) !=
      kRtreeMagic) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: invalid trailer magic in '{}'",
                          path.string());
  }
  const uint32_t trailer_pad =
      binary_codec::DecodeU32Le(base + trailer_pos + 12);
  if (trailer_pad != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: non-zero trailer pad 0x{:x} in '{}'",
                          trailer_pad, path.string());
  }

  const uint64_t expected_checksum =
      binary_codec::DecodeU64Le(base + trailer_pos);
  const uint64_t actual_checksum =
      HashBytes64(std::string_view(raw.data(), trailer_pos));
  if (actual_checksum != expected_checksum) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: XXH3 checksum mismatch in '{}'",
                          path.string());
  }

  // Parse and validate the 80-byte header.
  const uint16_t format_version = binary_codec::DecodeU16Le(base + 4);
  if (format_version != spatial_format::kRtreeFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: unsupported version {} in '{}'",
                          format_version, path.string());
  }
  const uint16_t node_capacity = binary_codec::DecodeU16Le(base + 6);
  if (node_capacity < kMinSpatialNodeCapacity ||
      node_capacity > kMaxSpatialNodeCapacity) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: invalid node_capacity {} in '{}'",
                          node_capacity, path.string());
  }

  const uint32_t node_count = binary_codec::DecodeU32Le(base + 8);
  const uint32_t item_count = binary_codec::DecodeU32Le(base + 12);
  const uint64_t empty_count = binary_codec::DecodeU64Le(base + 16);
  const int32_t uniform_srid =
      static_cast<int32_t>(binary_codec::DecodeU32Le(base + 24));
  const uint32_t flags = binary_codec::DecodeU32Le(base + 28);
  const BBox2D hdr_extent = DecodeBBoxLe(base + 32);
  const uint64_t pk_blob_bytes = binary_codec::DecodeU64Le(base + 64);
  const uint64_t reserved = binary_codec::DecodeU64Le(base + 72);

  if (flags != 0u || reserved != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: non-zero flags/reserved in '{}'",
                          path.string());
  }
  if (!IsValidSridSummary(uniform_srid)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: invalid uniform_srid {} in '{}'",
                          uniform_srid, path.string());
  }
  if (item_count > kMaxStrTreeItems || node_count >= kStrTreeEmptyRoot ||
      pk_blob_bytes > std::numeric_limits<uint32_t>::max()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: header count overflow in '{}'",
                          path.string());
  }

  const uint64_t actual_body_bytes =
      trailer_pos - spatial_format::kRtreeHeaderBytes;
  const uint64_t expected_body_bytes =
      static_cast<uint64_t>(node_count) * sizeof(StrTreeNode) +
      static_cast<uint64_t>(item_count) * sizeof(StrTreeItem) +
      (static_cast<uint64_t>(item_count) + 1u) * sizeof(uint32_t) +
      pk_blob_bytes;
  if (actual_body_bytes != expected_body_bytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialSegment: body size mismatch in '{}' (expected={}, actual={})",
        path.string(), expected_body_bytes, actual_body_bytes);
  }

  const uint8_t* cur = base + spatial_format::kRtreeHeaderBytes;
  std::vector<StrTreeNode> nodes(node_count);
  for (uint32_t i = 0; i < node_count; ++i) {
    nodes[i].bbox = DecodeBBoxLe(cur);
    nodes[i].child_offset = binary_codec::DecodeU32Le(cur + 32);
    nodes[i].child_count_and_leaf = binary_codec::DecodeU32Le(cur + 36);
    cur += sizeof(StrTreeNode);
  }

  std::vector<StrTreeItem> items(item_count);
  for (uint32_t i = 0; i < item_count; ++i) {
    items[i].bbox = DecodeBBoxLe(cur);
    items[i].payload_id = binary_codec::DecodeU64Le(cur + 32);
    if (items[i].payload_id >= item_count) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "SpatialSegment: payload_id {} out of range [0, {}) in '{}'",
          items[i].payload_id, item_count, path.string());
    }
    cur += sizeof(StrTreeItem);
  }

  auto tree_res =
      StrTree::FromRawBuffers(node_capacity, std::move(nodes), std::move(items));
  if (!tree_res.ok()) {
    return tree_res.status();
  }
  StrTree tree = std::move(tree_res).value();

  if (!BBoxBitsEqual(hdr_extent, tree.extent_bbox())) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialSegment: header extent_bbox mismatch in '{}'", path.string());
  }

  std::vector<uint32_t> pk_offsets(static_cast<size_t>(item_count) + 1u);
  for (size_t i = 0; i < pk_offsets.size(); ++i) {
    pk_offsets[i] = binary_codec::DecodeU32Le(cur);
    cur += sizeof(uint32_t);
  }
  if (pk_offsets[0] != 0u || pk_offsets.back() != pk_blob_bytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialSegment: invalid pk_offsets endpoints in '{}'", path.string());
  }
  for (size_t i = 0; i + 1u < pk_offsets.size(); ++i) {
    if (pk_offsets[i] > pk_offsets[i + 1u]) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "SpatialSegment: non-monotonic pk_offsets at {} in '{}'", i,
          path.string());
    }
  }

  std::string pk_bytes(reinterpret_cast<const char*>(cur),
                       static_cast<size_t>(pk_blob_bytes));

  return std::shared_ptr<SpatialSegment>(new SpatialSegment(
      std::move(tree), std::move(pk_offsets), std::move(pk_bytes), empty_count,
      uniform_srid));
}

std::string_view SpatialSegment::GetPk(uint64_t payload_id) const noexcept {
  if (pk_offsets_.empty() || payload_id >= pk_offsets_.size() - 1u) {
    return {};
  }
  const uint32_t start = pk_offsets_[static_cast<size_t>(payload_id)];
  const uint32_t end = pk_offsets_[static_cast<size_t>(payload_id) + 1u];
  if (start > end || end > pk_bytes_.size()) {
    return {};
  }
  return std::string_view(pk_bytes_.data() + start, end - start);
}

uint64_t SpatialSegment::EstimatedMemoryBytes() const noexcept {
  return sizeof(SpatialSegment) + tree_.EstimatedMemoryBytes() +
         pk_offsets_.capacity() * sizeof(uint32_t) + pk_bytes_.capacity();
}

}  // namespace rocksql
