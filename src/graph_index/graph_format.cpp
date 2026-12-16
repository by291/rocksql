// =============================================================================
// graph_index/graph_format.cpp — Checksummed Binary `.graph` & Manifest Codec
// =============================================================================

#include "graph_index/graph_format.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <xxhash.h>

#include "common/base/atomic_file.hpp"

namespace rocksql::graph_format {

namespace {

inline constexpr char kSegmentMagic[8] = {'R', 'S', 'Q', 'L',
                                          'G', 'R', 'P', 'H'};
inline constexpr char kManifestMagic[8] = {'R', 'S', 'Q', 'L',
                                           'G', 'M', 'N', 'F'};

inline constexpr uint32_t kFlagDirected = 1u << 0;
inline constexpr uint32_t kFlagHasWeights = 1u << 1;
inline constexpr uint32_t kFlagHasLabels = 1u << 2;
inline constexpr uint32_t kValidSchemaFlagsMask =
    kFlagDirected | kFlagHasWeights | kFlagHasLabels;

// Segment Format v2 compact MVCC encoding flags (segment header only; forbidden
// in `manifest.bin`).
inline constexpr uint32_t kFlagOmitCreateTs = 1u << 3;
inline constexpr uint32_t kFlagOmitDeleteTs = 1u << 4;
inline constexpr uint32_t kValidSegmentFlagsMask =
    kValidSchemaFlagsMask | kFlagOmitCreateTs | kFlagOmitDeleteTs;

// --- Little-endian binary encoding helpers (alignment-safe via memcpy) -------

void AppendU32LE(std::string* out, uint32_t v) {
  const uint8_t b[4] = {
      static_cast<uint8_t>(v & 0xFFu),
      static_cast<uint8_t>((v >> 8) & 0xFFu),
      static_cast<uint8_t>((v >> 16) & 0xFFu),
      static_cast<uint8_t>((v >> 24) & 0xFFu),
  };
  out->append(reinterpret_cast<const char*>(b), 4);
}

void AppendU64LE(std::string* out, uint64_t v) {
  const uint8_t b[8] = {
      static_cast<uint8_t>(v & 0xFFu),
      static_cast<uint8_t>((v >> 8) & 0xFFu),
      static_cast<uint8_t>((v >> 16) & 0xFFu),
      static_cast<uint8_t>((v >> 24) & 0xFFu),
      static_cast<uint8_t>((v >> 32) & 0xFFu),
      static_cast<uint8_t>((v >> 40) & 0xFFu),
      static_cast<uint8_t>((v >> 48) & 0xFFu),
      static_cast<uint8_t>((v >> 56) & 0xFFu),
  };
  out->append(reinterpret_cast<const char*>(b), 8);
}

void AppendI64LE(std::string* out, int64_t v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  AppendU64LE(out, bits);
}

void AppendF64LE(std::string* out, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  AppendU64LE(out, bits);
}

void WriteU64LEAt(std::string* out, size_t offset, uint64_t v) {
  const uint8_t b[8] = {
      static_cast<uint8_t>(v & 0xFFu),
      static_cast<uint8_t>((v >> 8) & 0xFFu),
      static_cast<uint8_t>((v >> 16) & 0xFFu),
      static_cast<uint8_t>((v >> 24) & 0xFFu),
      static_cast<uint8_t>((v >> 32) & 0xFFu),
      static_cast<uint8_t>((v >> 40) & 0xFFu),
      static_cast<uint8_t>((v >> 48) & 0xFFu),
      static_cast<uint8_t>((v >> 56) & 0xFFu),
  };
  std::memcpy(out->data() + offset, b, 8);
}

[[nodiscard]] uint32_t ReadU32LE(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

[[nodiscard]] uint64_t ReadU64LE(const uint8_t* p) noexcept {
  return static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8) |
         (static_cast<uint64_t>(p[2]) << 16) |
         (static_cast<uint64_t>(p[3]) << 24) |
         (static_cast<uint64_t>(p[4]) << 32) |
         (static_cast<uint64_t>(p[5]) << 40) |
         (static_cast<uint64_t>(p[6]) << 48) |
         (static_cast<uint64_t>(p[7]) << 56);
}

[[maybe_unused]] [[nodiscard]] int64_t ReadI64LE(const uint8_t* p) noexcept {
  const uint64_t bits = ReadU64LE(p);
  int64_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

[[maybe_unused]] [[nodiscard]] double ReadF64LE(const uint8_t* p) noexcept {
  const uint64_t bits = ReadU64LE(p);
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

[[nodiscard]] uint32_t EncodeSchemaFlags(
    const GraphSchemaConfig& schema) noexcept {
  uint32_t flags = 0;
  if (schema.directed) {
    flags |= kFlagDirected;
  }
  if (schema.has_weights) {
    flags |= kFlagHasWeights;
  }
  if (schema.has_labels) {
    flags |= kFlagHasLabels;
  }
  return flags;
}

[[nodiscard]] Result<GraphSchemaConfig> DecodeSchema(uint32_t flags,
                                                     uint8_t key_kind_raw) {
  if ((flags & ~kValidSchemaFlagsMask) != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: unsupported reserved flags 0x{:x}",
                          flags);
  }
  if (key_kind_raw > static_cast<uint8_t>(GraphNodeKeyKind::TEXT)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: invalid key_kind {}", key_kind_raw);
  }

  return GraphSchemaConfig{
      .key_kind = static_cast<GraphNodeKeyKind>(key_kind_raw),
      .directed = (flags & kFlagDirected) != 0u,
      .has_weights = (flags & kFlagHasWeights) != 0u,
      .has_labels = (flags & kFlagHasLabels) != 0u,
  };
}

// Safe bounds-checked reader over a slice `[pos_, end_)` so no malformed count
// can ever trigger integer overflow or an out-of-bounds allocation.
class SectionReader {
 public:
  SectionReader(const uint8_t* data, size_t start, size_t end) noexcept
      : data_(data), pos_(start), end_(end) {}

  [[nodiscard]] size_t remaining() const noexcept {
    return (pos_ <= end_) ? (end_ - pos_) : 0u;
  }

  [[nodiscard]] bool HasBytes(uint64_t count, size_t elem_size) const noexcept {
    if (elem_size == 0u) {
      return true;
    }
    const size_t rem = remaining();
    return count <= static_cast<uint64_t>(rem / elem_size);
  }

  [[nodiscard]] Status ReadU64(uint64_t* out, std::string_view label) {
    if (!HasBytes(1u, 8u)) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: truncated uint64 scalar ({})",
                            label);
    }
    *out = ReadU64LE(data_ + pos_);
    pos_ += 8u;
    return Status::Ok();
  }

  [[nodiscard]] Status ReadU32Vec(uint64_t count, std::vector<uint32_t>* out,
                                  std::string_view label) {
    if (!HasBytes(count, 4u)) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: truncated uint32 array ({})", label);
    }
    out->resize(static_cast<size_t>(count));
    if constexpr (std::endian::native == std::endian::little) {
      if (!out->empty()) {
        const size_t nbytes = out->size() * 4u;
        std::memcpy(out->data(), data_ + pos_, nbytes);
        pos_ += nbytes;
      }
    } else {
      for (size_t i = 0; i < out->size(); ++i) {
        (*out)[i] = ReadU32LE(data_ + pos_);
        pos_ += 4u;
      }
    }
    return Status::Ok();
  }

  [[nodiscard]] Status ReadU64Vec(uint64_t count, std::vector<uint64_t>* out,
                                  std::string_view label) {
    if (!HasBytes(count, 8u)) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: truncated uint64 array ({})", label);
    }
    out->resize(static_cast<size_t>(count));
    if constexpr (std::endian::native == std::endian::little) {
      if (!out->empty()) {
        const size_t nbytes = out->size() * 8u;
        std::memcpy(out->data(), data_ + pos_, nbytes);
        pos_ += nbytes;
      }
    } else {
      for (size_t i = 0; i < out->size(); ++i) {
        (*out)[i] = ReadU64LE(data_ + pos_);
        pos_ += 8u;
      }
    }
    return Status::Ok();
  }

  [[nodiscard]] Status ReadI64Vec(uint64_t count, std::vector<int64_t>* out,
                                  std::string_view label) {
    if (!HasBytes(count, 8u)) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: truncated int64 array ({})", label);
    }
    out->resize(static_cast<size_t>(count));
    if constexpr (std::endian::native == std::endian::little) {
      if (!out->empty()) {
        const size_t nbytes = out->size() * 8u;
        std::memcpy(out->data(), data_ + pos_, nbytes);
        pos_ += nbytes;
      }
    } else {
      for (size_t i = 0; i < out->size(); ++i) {
        (*out)[i] = ReadI64LE(data_ + pos_);
        pos_ += 8u;
      }
    }
    return Status::Ok();
  }

  [[nodiscard]] Status ReadF64Vec(uint64_t count, std::vector<double>* out,
                                  std::string_view label) {
    if (!HasBytes(count, 8u)) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: truncated double array ({})", label);
    }
    out->resize(static_cast<size_t>(count));
    if constexpr (std::endian::native == std::endian::little) {
      if (!out->empty()) {
        const size_t nbytes = out->size() * 8u;
        std::memcpy(out->data(), data_ + pos_, nbytes);
        pos_ += nbytes;
      }
    } else {
      for (size_t i = 0; i < out->size(); ++i) {
        (*out)[i] = ReadF64LE(data_ + pos_);
        pos_ += 8u;
      }
    }
    return Status::Ok();
  }

  [[nodiscard]] Status ReadUuidVec(uint64_t count, std::vector<PgUuid>* out,
                                   std::string_view label) {
    if (!HasBytes(count, 16u)) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: truncated UUID array ({})", label);
    }
    out->resize(static_cast<size_t>(count));
    for (size_t i = 0; i < out->size(); ++i) {
      std::memcpy((*out)[i].bytes.data(), data_ + pos_, 16u);
      pos_ += 16u;
    }
    return Status::Ok();
  }

  [[nodiscard]] Status ReadBytes(uint64_t count, std::vector<uint8_t>* out,
                                 std::string_view label) {
    if (!HasBytes(count, 1u)) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: truncated byte arena ({})", label);
    }
    out->resize(static_cast<size_t>(count));
    if (count > 0u) {
      std::memcpy(out->data(), data_ + pos_, static_cast<size_t>(count));
      pos_ += static_cast<size_t>(count);
    }
    return Status::Ok();
  }

  [[nodiscard]] Status ReadChars(uint64_t count, std::vector<char>* out,
                                 std::string_view label) {
    if (!HasBytes(count, 1u)) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: truncated char arena ({})", label);
    }
    out->resize(static_cast<size_t>(count));
    if (count > 0u) {
      std::memcpy(out->data(), data_ + pos_, static_cast<size_t>(count));
      pos_ += static_cast<size_t>(count);
    }
    return Status::Ok();
  }

  [[nodiscard]] Status ExpectConsumed(std::string_view label) const {
    if (pos_ != end_) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "graph_format: trailing {} bytes in section {}",
                            remaining(), label);
    }
    return Status::Ok();
  }

 private:
  const uint8_t* data_ = nullptr;
  size_t pos_ = 0;
  size_t end_ = 0;
};

void WriteAdjSection(std::string* out, std::span<const uint64_t> offsets,
                     std::span<const GraphVid> neighbor_vids,
                     std::span<const GraphEdgeId> edge_ids,
                     std::span<const double> weights,
                     std::span<const GraphLabelId> label_ids) {
  for (uint64_t v : offsets) {
    AppendU64LE(out, v);
  }
  for (GraphVid v : neighbor_vids) {
    AppendU32LE(out, v);
  }
  for (GraphEdgeId e : edge_ids) {
    AppendU32LE(out, e);
  }
  for (double w : weights) {
    AppendF64LE(out, w);
  }
  for (GraphLabelId l : label_ids) {
    AppendU32LE(out, l);
  }
}

[[nodiscard]] Status ReadAdjSection(
    SectionReader* reader, std::string_view label,
    const GraphSchemaConfig& schema, uint32_t num_nodes, uint64_t num_entries,
    std::vector<uint64_t>* offsets, std::vector<GraphVid>* neighbor_vids,
    std::vector<GraphEdgeId>* edge_ids, std::vector<double>* weights,
    std::vector<GraphLabelId>* label_ids) {
  Status st =
      reader->ReadU64Vec(static_cast<uint64_t>(num_nodes) + 1u, offsets, label);
  if (!st.ok()) {
    return st;
  }
  st = reader->ReadU32Vec(num_entries, neighbor_vids, label);
  if (!st.ok()) {
    return st;
  }
  st = reader->ReadU32Vec(num_entries, edge_ids, label);
  if (!st.ok()) {
    return st;
  }
  if (schema.has_weights) {
    st = reader->ReadF64Vec(num_entries, weights, label);
    if (!st.ok()) {
      return st;
    }
  }
  if (schema.has_labels) {
    st = reader->ReadU32Vec(num_entries, label_ids, label);
    if (!st.ok()) {
      return st;
    }
  }
  return reader->ExpectConsumed(label);
}

}  // namespace

std::filesystem::path SegmentFilePath(const std::filesystem::path& artifact_dir,
                                      uint64_t gen) {
  return artifact_dir / ("seg_" + std::to_string(gen) + ".graph");
}

std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir) {
  return artifact_dir / "manifest.bin";
}

Status SaveSegmentToFile(const std::filesystem::path& dest_path,
                         const GraphSegment& segment, uint64_t artifact_id,
                         uint64_t applied_ts) {
  const GraphSchemaConfig& schema = segment.schema();
  std::string buf;
  buf.reserve(kSegmentHeaderBytes + kSegmentFooterBytes +
              static_cast<size_t>(segment.EstimatedMemoryBytes()));

  uint32_t seg_flags = EncodeSchemaFlags(schema);
  if (segment.omit_create_ts()) {
    seg_flags |= kFlagOmitCreateTs;
  }
  if (segment.omit_delete_ts()) {
    seg_flags |= kFlagOmitDeleteTs;
  }

  // Reserve 104-byte header (section_offsets[0..4] patched once written).
  buf.append(kSegmentMagic, 8);
  AppendU32LE(&buf, kSegmentFormatVersion);
  AppendU32LE(&buf, seg_flags);
  buf.push_back(static_cast<char>(schema.key_kind));
  buf.append(7, '\0');  // reserved
  AppendU64LE(&buf, artifact_id);
  AppendU64LE(&buf, applied_ts);
  AppendU32LE(&buf, segment.num_nodes());
  AppendU32LE(&buf, segment.num_labels());
  AppendU64LE(&buf, static_cast<uint64_t>(segment.num_edges()));
  AppendU64LE(&buf, segment.num_fwd_entries());
  const size_t offsets_table_pos = buf.size();
  for (int i = 0; i < 5; ++i) {
    AppendU64LE(&buf, 0u);
  }
  if (buf.size() != kSegmentHeaderBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_format: header size mismatch");
  }

  std::array<uint64_t, 5> sec_offsets{};

  // Section 1: Node Dictionary.
  sec_offsets[0] = static_cast<uint64_t>(buf.size());
  switch (schema.key_kind) {
    case GraphNodeKeyKind::INT64:
      for (int64_t k : segment.node_dict().int64_keys()) {
        AppendI64LE(&buf, k);
      }
      break;
    case GraphNodeKeyKind::UUID:
      for (const PgUuid& u : segment.node_dict().uuid_keys()) {
        buf.append(reinterpret_cast<const char*>(u.bytes.data()), 16);
      }
      break;
    case GraphNodeKeyKind::TEXT:
      for (uint32_t off : segment.node_dict().text_offsets()) {
        AppendU32LE(&buf, off);
      }
      if (!segment.node_dict().text_arena().empty()) {
        buf.append(segment.node_dict().text_arena().data(),
                   segment.node_dict().text_arena().size());
      }
      break;
  }

  // Section 2: Label Dictionary.
  sec_offsets[1] = static_cast<uint64_t>(buf.size());
  for (uint32_t off : segment.label_dict().text_offsets()) {
    AppendU32LE(&buf, off);
  }
  if (!segment.label_dict().text_arena().empty()) {
    buf.append(segment.label_dict().text_arena().data(),
               segment.label_dict().text_arena().size());
  }

  // Section 3: Forward CSR (`out_*`).
  sec_offsets[2] = static_cast<uint64_t>(buf.size());
  WriteAdjSection(&buf, segment.out_offsets(), segment.out_dst_vids(),
                  segment.out_edge_ids(), segment.out_weights(),
                  segment.out_label_ids());

  // Section 4: Reverse CSC (`in_*`, empty when undirected).
  sec_offsets[3] = static_cast<uint64_t>(buf.size());
  if (schema.directed) {
    WriteAdjSection(&buf, segment.in_offsets(), segment.in_src_vids(),
                    segment.in_edge_ids(), segment.in_weights(),
                    segment.in_label_ids());
  }

  // Section 5: Compact Logical Edge MVCC & Ascending Primary Key Table.
  sec_offsets[4] = static_cast<uint64_t>(buf.size());
  if (segment.omit_create_ts()) {
    AppendU64LE(&buf, segment.uniform_create_ts());
  } else {
    for (uint64_t ts : segment.edge_create_ts()) {
      AppendU64LE(&buf, ts);
    }
  }
  if (!segment.omit_delete_ts()) {
    for (uint64_t ts : segment.edge_delete_ts()) {
      AppendU64LE(&buf, ts);
    }
  }
  for (uint32_t off : segment.pk_offsets()) {
    AppendU32LE(&buf, off);
  }
  if (!segment.pk_arena().empty()) {
    buf.append(reinterpret_cast<const char*>(segment.pk_arena().data()),
               segment.pk_arena().size());
  }

  // Patch section offsets table in header before computing XXH3-64 trailer.
  for (size_t i = 0; i < 5; ++i) {
    WriteU64LEAt(&buf, offsets_table_pos + i * 8u, sec_offsets[i]);
  }

  const uint64_t checksum = XXH3_64bits(buf.data(), buf.size());
  AppendU64LE(&buf, checksum);

  return atomic_file::WriteFileAtomically(dest_path, buf);
}

Result<LoadedGraphSnapshot> LoadSegmentFromFile(
    const std::filesystem::path& path) {
  std::string raw;
  Status st = atomic_file::ReadEntireFile(path, &raw);
  if (!st.ok()) {
    return st;
  }

  if (raw.size() < kSegmentHeaderBytes + kSegmentFooterBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: segment file {} too small ({} bytes)",
                          path.string(), raw.size());
  }

  const auto* bytes = reinterpret_cast<const uint8_t*>(raw.data());
  const size_t payload_end = raw.size() - kSegmentFooterBytes;

  // Verify XXH3-64 trailer checksum FIRST before trusting any header counts.
  const uint64_t stored_crc = ReadU64LE(bytes + payload_end);
  const uint64_t actual_crc = XXH3_64bits(bytes, payload_end);
  if (stored_crc != actual_crc) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: checksum mismatch in {}",
                          path.string());
  }

  if (std::memcmp(bytes, kSegmentMagic, 8) != 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: bad segment magic in {}",
                          path.string());
  }

  const uint32_t version = ReadU32LE(bytes + 8);
  if (version != kSegmentFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: unsupported segment version {} in {}",
                          version, path.string());
  }

  const uint32_t flags = ReadU32LE(bytes + 12);
  if ((flags & ~kValidSegmentFlagsMask) != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: unsupported reserved flags 0x{:x}",
                          flags);
  }
  const bool omit_create_ts = (flags & kFlagOmitCreateTs) != 0u;
  const bool omit_delete_ts = (flags & kFlagOmitDeleteTs) != 0u;

  const uint8_t key_kind_raw = bytes[16];
  for (size_t i = 17; i < 24; ++i) {
    if (bytes[i] != 0u) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "graph_format: non-zero reserved header byte at offset {}", i);
    }
  }
  auto schema_res = DecodeSchema(flags & kValidSchemaFlagsMask, key_kind_raw);
  if (!schema_res.ok()) {
    return schema_res.status();
  }
  const GraphSchemaConfig schema = schema_res.value();

  const uint64_t artifact_id = ReadU64LE(bytes + 24);
  const uint64_t applied_ts = ReadU64LE(bytes + 32);
  const uint32_t num_nodes = ReadU32LE(bytes + 40);
  const uint32_t num_labels = ReadU32LE(bytes + 44);
  const uint64_t num_edges_u64 = ReadU64LE(bytes + 48);
  const uint64_t num_fwd_entries = ReadU64LE(bytes + 56);

  if (num_nodes >= kInvalidGraphVid) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_format: num_nodes exceeds uint32_t sentinel");
  }
  if (num_edges_u64 >=
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_format: num_edges exceeds uint32_t limit");
  }
  const auto num_edges = static_cast<uint32_t>(num_edges_u64);

  std::array<uint64_t, 6> bounds{};
  for (size_t i = 0; i < 5; ++i) {
    bounds[i] = ReadU64LE(bytes + 64 + i * 8u);
  }
  bounds[5] = static_cast<uint64_t>(payload_end);

  if (bounds[0] != kSegmentHeaderBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_format: section 1 offset != header size");
  }
  for (size_t i = 1; i < 6; ++i) {
    if (bounds[i] < bounds[i - 1] || bounds[i] > payload_end) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "graph_format: invalid section offset table");
    }
  }

  GraphSegmentRawParts parts;
  parts.schema = schema;

  // Section 1: Node Dictionary.
  {
    SectionReader sr(bytes, static_cast<size_t>(bounds[0]),
                     static_cast<size_t>(bounds[1]));
    switch (schema.key_kind) {
      case GraphNodeKeyKind::INT64: {
        std::vector<int64_t> keys;
        st = sr.ReadI64Vec(num_nodes, &keys, "node_dict_i64");
        if (!st.ok()) {
          return st;
        }
        st = sr.ExpectConsumed("node_dict_i64");
        if (!st.ok()) {
          return st;
        }
        auto d = GraphNodeDict::FromImmutableInt64(std::move(keys));
        if (!d.ok()) {
          return d.status();
        }
        parts.node_dict = std::move(d.value());
        break;
      }

      case GraphNodeKeyKind::UUID: {
        std::vector<PgUuid> keys;
        st = sr.ReadUuidVec(num_nodes, &keys, "node_dict_uuid");
        if (!st.ok()) {
          return st;
        }
        st = sr.ExpectConsumed("node_dict_uuid");
        if (!st.ok()) {
          return st;
        }
        auto d = GraphNodeDict::FromImmutableUuid(std::move(keys));
        if (!d.ok()) {
          return d.status();
        }
        parts.node_dict = std::move(d.value());
        break;
      }

      case GraphNodeKeyKind::TEXT: {
        std::vector<uint32_t> offsets;
        st = sr.ReadU32Vec(static_cast<uint64_t>(num_nodes) + 1u, &offsets,
                           "node_dict_text_offsets");
        if (!st.ok()) {
          return st;
        }
        const uint64_t arena_len = offsets.back();
        std::vector<char> arena;
        st = sr.ReadChars(arena_len, &arena, "node_dict_text_arena");
        if (!st.ok()) {
          return st;
        }
        st = sr.ExpectConsumed("node_dict_text");
        if (!st.ok()) {
          return st;
        }
        auto d = GraphNodeDict::FromImmutableText(std::move(offsets),
                                                  std::move(arena));
        if (!d.ok()) {
          return d.status();
        }
        parts.node_dict = std::move(d.value());
        break;
      }
    }
  }

  // Section 2: Label Dictionary.
  {
    SectionReader sr(bytes, static_cast<size_t>(bounds[1]),
                     static_cast<size_t>(bounds[2]));
    std::vector<uint32_t> offsets;
    st = sr.ReadU32Vec(static_cast<uint64_t>(num_labels) + 1u, &offsets,
                       "label_dict_offsets");
    if (!st.ok()) {
      return st;
    }
    const uint64_t arena_len = offsets.back();
    std::vector<char> arena;
    st = sr.ReadChars(arena_len, &arena, "label_dict_arena");
    if (!st.ok()) {
      return st;
    }
    st = sr.ExpectConsumed("label_dict");
    if (!st.ok()) {
      return st;
    }
    auto ld =
        GraphLabelDict::FromImmutableText(std::move(offsets), std::move(arena));
    if (!ld.ok()) {
      return ld.status();
    }
    parts.label_dict = std::move(ld.value());
  }

  // Section 3: Forward CSR.
  {
    SectionReader sr(bytes, static_cast<size_t>(bounds[2]),
                     static_cast<size_t>(bounds[3]));
    st = ReadAdjSection(&sr, "out_csr", schema, num_nodes, num_fwd_entries,
                        &parts.out_offsets, &parts.out_dst_vids,
                        &parts.out_edge_ids, &parts.out_weights,
                        &parts.out_label_ids);
    if (!st.ok()) {
      return st;
    }
  }

  // Section 4: Reverse CSC (directed only).
  {
    SectionReader sr(bytes, static_cast<size_t>(bounds[3]),
                     static_cast<size_t>(bounds[4]));
    if (schema.directed) {
      st = ReadAdjSection(&sr, "in_csc", schema, num_nodes, num_edges_u64,
                          &parts.in_offsets, &parts.in_src_vids,
                          &parts.in_edge_ids, &parts.in_weights,
                          &parts.in_label_ids);
      if (!st.ok()) {
        return st;
      }
    } else {
      st = sr.ExpectConsumed("undirected_empty_csc");
      if (!st.ok()) {
        return st;
      }
    }
  }

  // Section 5: Compact Logical Edge MVCC & Ascending Primary Key Table.
  {
    SectionReader sr(bytes, static_cast<size_t>(bounds[4]),
                     static_cast<size_t>(bounds[5]));
    parts.omit_create_ts = omit_create_ts;
    parts.omit_delete_ts = omit_delete_ts;

    if (omit_create_ts) {
      st = sr.ReadU64(&parts.uniform_create_ts, "uniform_create_ts");
      if (!st.ok()) {
        return st;
      }
    } else {
      st = sr.ReadU64Vec(num_edges, &parts.edge_create_ts, "edge_create_ts");
      if (!st.ok()) {
        return st;
      }
    }

    if (!omit_delete_ts) {
      st = sr.ReadU64Vec(num_edges, &parts.edge_delete_ts, "edge_delete_ts");
      if (!st.ok()) {
        return st;
      }
    }

    st = sr.ReadU32Vec(static_cast<uint64_t>(num_edges) + 1u, &parts.pk_offsets,
                       "pk_offsets");
    if (!st.ok()) {
      return st;
    }
    const uint64_t pk_arena_len = parts.pk_offsets.back();
    st = sr.ReadBytes(pk_arena_len, &parts.pk_arena, "pk_arena");
    if (!st.ok()) {
      return st;
    }
    st = sr.ExpectConsumed("edge_meta");
    if (!st.ok()) {
      return st;
    }
  }

  auto seg_res = GraphSegment::FromRawParts(std::move(parts));
  if (!seg_res.ok()) {
    return seg_res.status();
  }

  return LoadedGraphSnapshot{
      .segment = std::move(seg_res.value()),
      .artifact_id = artifact_id,
      .applied_ts = applied_ts,
  };
}

Status SaveManifest(const std::filesystem::path& artifact_dir,
                    const GraphIndexManifest& manifest) {
  std::string buf;
  buf.reserve(kManifestBytes);

  buf.append(kManifestMagic, 8);
  AppendU32LE(&buf, kManifestFormatVersion);
  AppendU32LE(&buf, EncodeSchemaFlags(manifest.schema));
  buf.push_back(static_cast<char>(manifest.schema.key_kind));
  buf.append(7, '\0');  // reserved
  AppendU64LE(&buf, manifest.artifact_id);
  AppendU64LE(&buf, manifest.active_gen);
  AppendU64LE(&buf, manifest.applied_ts);
  AppendU64LE(&buf, manifest.durable_applied_ts);
  AppendU64LE(&buf, manifest.min_visible_snapshot_ts);
  AppendU64LE(&buf, manifest.node_count);
  AppendU64LE(&buf, manifest.live_edge_count);
  AppendU64LE(&buf, manifest.deleted_edge_count);

  const uint64_t checksum = XXH3_64bits(buf.data(), buf.size());
  AppendU64LE(&buf, checksum);

  if (buf.size() != kManifestBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "graph_format: manifest size mismatch");
  }

  return atomic_file::WriteFileAtomically(ManifestFilePath(artifact_dir), buf);
}

Result<GraphIndexManifest> LoadManifest(
    const std::filesystem::path& artifact_dir) {
  const std::filesystem::path path = ManifestFilePath(artifact_dir);
  std::string raw;
  Status st = atomic_file::ReadEntireFile(path, &raw);
  if (!st.ok()) {
    return st;
  }

  if (raw.size() != kManifestBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: manifest {} has invalid size {}",
                          path.string(), raw.size());
  }

  const auto* bytes = reinterpret_cast<const uint8_t*>(raw.data());
  const uint64_t stored_crc = ReadU64LE(bytes + kManifestBytes - 8u);
  const uint64_t actual_crc = XXH3_64bits(bytes, kManifestBytes - 8u);
  if (stored_crc != actual_crc) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: manifest checksum mismatch in {}",
                          path.string());
  }

  if (std::memcmp(bytes, kManifestMagic, 8) != 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: bad manifest magic in {}",
                          path.string());
  }

  const uint32_t version = ReadU32LE(bytes + 8);
  if (version != kManifestFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "graph_format: unsupported manifest version {} in {}",
                          version, path.string());
  }

  for (size_t i = 17; i < 24; ++i) {
    if (bytes[i] != 0u) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "graph_format: non-zero reserved manifest byte at offset {}", i);
    }
  }
  auto schema_res = DecodeSchema(ReadU32LE(bytes + 12), bytes[16]);
  if (!schema_res.ok()) {
    return schema_res.status();
  }

  GraphIndexManifest mf;
  mf.schema = schema_res.value();
  mf.artifact_id = ReadU64LE(bytes + 24);
  mf.active_gen = ReadU64LE(bytes + 32);
  mf.applied_ts = ReadU64LE(bytes + 40);
  mf.durable_applied_ts = ReadU64LE(bytes + 48);
  mf.min_visible_snapshot_ts = ReadU64LE(bytes + 56);
  mf.node_count = ReadU64LE(bytes + 64);
  mf.live_edge_count = ReadU64LE(bytes + 72);
  mf.deleted_edge_count = ReadU64LE(bytes + 80);
  return mf;
}

}  // namespace rocksql::graph_format
