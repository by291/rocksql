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

#include "common/base/binary_codec.hpp"
#include "sidecar/sidecar_binary_frame.hpp"

namespace rocksql {

// Pre-Flight Ruling 1: keep `index_enums.hpp` strictly Tier-1 stdlib-only and
// pin the spatial vs STR-Tree capacity bounds together at compile time here.
static_assert(kDefaultSpatialNodeCapacity == kDefaultStrTreeNodeCapacity &&
              kMinSpatialNodeCapacity == kMinStrTreeNodeCapacity &&
              kMaxSpatialNodeCapacity == kMaxStrTreeNodeCapacity);

namespace {

constexpr std::string_view kRtreeMagic = "RSQSPAT2";
constexpr std::string_view kManifestMagic = "RSQSMAN2";
constexpr size_t kManifestFixedPayloadBytes = 44u;  // 5*u64 + u32 filename_len
constexpr size_t kMaxTreeFilenameBytes = 4096;
constexpr size_t kMaxStrTreeItems = static_cast<size_t>(1u) << 30;

void AppendRawBytes(std::vector<uint8_t>* out, const void* data, size_t n) {
  if (n == 0u) {
    return;
  }
  const auto* p = static_cast<const uint8_t*>(data);
  out->insert(out->end(), p, p + n);
}

void AppendU16Le(std::vector<uint8_t>* out, uint16_t v) {
  uint8_t tmp[2];
  binary_codec::EncodeU16Le(v, tmp);
  out->insert(out->end(), tmp, tmp + sizeof(tmp));
}

void AppendU32Le(std::vector<uint8_t>* out, uint32_t v) {
  uint8_t tmp[4];
  binary_codec::EncodeU32Le(v, tmp);
  out->insert(out->end(), tmp, tmp + sizeof(tmp));
}

void AppendU64Le(std::vector<uint8_t>* out, uint64_t v) {
  uint8_t tmp[8];
  binary_codec::EncodeU64Le(v, tmp);
  out->insert(out->end(), tmp, tmp + sizeof(tmp));
}

void AppendF64Le(std::vector<uint8_t>* out, double v) {
  uint8_t tmp[8];
  binary_codec::EncodeF64Le(v, tmp);
  out->insert(out->end(), tmp, tmp + sizeof(tmp));
}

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

void AppendBBoxLe(std::vector<uint8_t>* out, const BBox2D& bbox) {
  AppendF64Le(out, bbox.min_x);
  AppendF64Le(out, bbox.min_y);
  AppendF64Le(out, bbox.max_x);
  AppendF64Le(out, bbox.max_y);
}

[[nodiscard]] BBox2D DecodeBBoxLe(const uint8_t* p) noexcept {
  return BBox2D{
      binary_codec::DecodeF64Le(p),
      binary_codec::DecodeF64Le(p + 8),
      binary_codec::DecodeF64Le(p + 16),
      binary_codec::DecodeF64Le(p + 24),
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

  // Manifest payload layout inside `SidecarBinaryFrame` v2:
  //   [0..8)     applied_ts (u64 LE)
  //   [8..16)    min_visible_snapshot_ts (u64 LE)
  //   [16..24)   active_gen (u64 LE)
  //   [24..32)   item_count (u64 LE)
  //   [32..40)   empty_count (u64 LE)
  //   [40..44)   filename_len (u32 LE)
  //   [44..44+L) filename
  std::vector<uint8_t> buf = sidecar_frame::BeginFramedBuffer(
      kManifestFixedPayloadBytes + manifest.tree_filename.size());
  AppendU64Le(&buf, manifest.applied_ts);
  AppendU64Le(&buf, manifest.min_visible_snapshot_ts);
  AppendU64Le(&buf, manifest.active_gen);
  AppendU64Le(&buf, manifest.item_count);
  AppendU64Le(&buf, manifest.empty_count);
  AppendU32Le(&buf, static_cast<uint32_t>(manifest.tree_filename.size()));
  AppendRawBytes(&buf, manifest.tree_filename.data(),
                 manifest.tree_filename.size());

  return sidecar_frame::FinalizeAndWriteFramedFile(
      spatial_format::ManifestFilePath(dir).string(), kManifestMagic,
      spatial_format::kManifestFormatVersion, /*flags=*/0u, &buf);
}

Result<SpatialManifest> LoadSpatialManifest(const std::filesystem::path& dir) {
  const auto path = spatial_format::ManifestFilePath(dir);
  auto frame_res = sidecar_frame::ReadFramedFile(
      path.string(), kManifestMagic, spatial_format::kManifestFormatVersion);
  if (!frame_res.ok()) {
    return frame_res.status();
  }
  const sidecar_frame::FramedFileView& view = frame_res.value();
  if (view.flags != 0u) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialManifest: unsupported frame flags 0x{:x} in '{}'", view.flags,
        path.string());
  }

  const std::span<const uint8_t> payload = view.payload();
  if (payload.size() < kManifestFixedPayloadBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialManifest: truncated payload '{}' ({} bytes)", path.string(),
        payload.size());
  }

  const uint8_t* p = payload.data();
  const uint32_t filename_len = binary_codec::DecodeU32Le(p + 40);
  if (static_cast<size_t>(filename_len) !=
      payload.size() - kManifestFixedPayloadBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialManifest: filename length mismatch in '{}' (len={}, size={})",
        path.string(), filename_len, payload.size());
  }

  const std::string_view filename(
      reinterpret_cast<const char*>(p + kManifestFixedPayloadBytes),
      filename_len);
  if (!IsValidPlainFilename(filename)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialManifest: invalid tree_filename '{}' in '{}'",
                          filename, path.string());
  }

  SpatialManifest out;
  out.applied_ts = binary_codec::DecodeU64Le(p + 0);
  out.min_visible_snapshot_ts = binary_codec::DecodeU64Le(p + 8);
  out.active_gen = binary_codec::DecodeU64Le(p + 16);
  out.item_count = binary_codec::DecodeU64Le(p + 24);
  out.empty_count = binary_codec::DecodeU64Le(p + 32);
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

  std::vector<uint8_t> out = sidecar_frame::BeginFramedBuffer(
      spatial_format::kRtreeMetaBytes + body_bytes);

  // Format-specific 72-byte metadata prefix at payload [0..72):
  //   [0..2)   node_capacity (u16 LE)
  //   [2..4)   reserved0 (u16 LE = 0)
  //   [4..8)   node_count (u32 LE)
  //   [8..12)  item_count (u32 LE)
  //   [12..16) uniform_srid (i32 as u32 LE)
  //   [16..24) empty_count (u64 LE)
  //   [24..56) extent_bbox (4 x f64 LE)
  //   [56..64) pk_blob_bytes (u64 LE)
  //   [64..72) reserved1 (u64 LE = 0)
  AppendU16Le(&out, tree_.node_capacity());
  AppendU16Le(&out, 0u);
  AppendU32Le(&out, node_count);
  AppendU32Le(&out, item_count);
  AppendU32Le(&out, static_cast<uint32_t>(uniform_srid_));
  AppendU64Le(&out, empty_count_);
  AppendBBoxLe(&out, tree_.extent_bbox());
  AppendU64Le(&out, pk_blob_bytes);
  AppendU64Le(&out, 0u);

  // [Body]
  for (const StrTreeNode& n : nodes) {
    AppendBBoxLe(&out, n.bbox);
    AppendU32Le(&out, n.child_offset);
    AppendU32Le(&out, n.child_count_and_leaf);
  }
  for (const StrTreeItem& it : items) {
    AppendBBoxLe(&out, it.bbox);
    AppendU64Le(&out, it.payload_id);
  }
  for (uint32_t off : pk_offsets_) {
    AppendU32Le(&out, off);
  }
  AppendRawBytes(&out, pk_bytes_.data(), pk_bytes_.size());

  return sidecar_frame::FinalizeAndWriteFramedFile(
      path.string(), kRtreeMagic, spatial_format::kRtreeFormatVersion,
      /*flags=*/0u, &out);
}

Result<std::shared_ptr<SpatialSegment>> SpatialSegment::LoadFromFile(
    const std::filesystem::path& path) {
  auto frame_res = sidecar_frame::ReadFramedFile(
      path.string(), kRtreeMagic, spatial_format::kRtreeFormatVersion);
  if (!frame_res.ok()) {
    return frame_res.status();
  }
  const sidecar_frame::FramedFileView& view = frame_res.value();
  if (view.flags != 0u) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialSegment: unsupported frame flags 0x{:x} in '{}'", view.flags,
        path.string());
  }

  constexpr size_t kMinPayloadBytes =
      spatial_format::kRtreeMetaBytes + sizeof(uint32_t);
  const std::span<const uint8_t> payload = view.payload();
  if (payload.size() < kMinPayloadBytes) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "SpatialSegment: truncated .rtree payload '{}' ({} bytes)",
        path.string(), payload.size());
  }

  // Parse and validate the 72-byte metadata prefix.
  const uint8_t* meta = payload.data();
  const uint16_t node_capacity = binary_codec::DecodeU16Le(meta + 0);
  const uint16_t reserved0 = binary_codec::DecodeU16Le(meta + 2);
  if (node_capacity < kMinSpatialNodeCapacity ||
      node_capacity > kMaxSpatialNodeCapacity) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: invalid node_capacity {} in '{}'",
                          node_capacity, path.string());
  }

  const uint32_t node_count = binary_codec::DecodeU32Le(meta + 4);
  const uint32_t item_count = binary_codec::DecodeU32Le(meta + 8);
  const int32_t uniform_srid =
      static_cast<int32_t>(binary_codec::DecodeU32Le(meta + 12));
  const uint64_t empty_count = binary_codec::DecodeU64Le(meta + 16);
  const BBox2D hdr_extent = DecodeBBoxLe(meta + 24);
  const uint64_t pk_blob_bytes = binary_codec::DecodeU64Le(meta + 56);
  const uint64_t reserved1 = binary_codec::DecodeU64Le(meta + 64);

  if (reserved0 != 0u || reserved1 != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "SpatialSegment: non-zero reserved bytes in '{}'",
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
                          "SpatialSegment: metadata count overflow in '{}'",
                          path.string());
  }

  const uint64_t actual_body_bytes =
      payload.size() - spatial_format::kRtreeMetaBytes;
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

  const uint8_t* cur = payload.data() + spatial_format::kRtreeMetaBytes;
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
