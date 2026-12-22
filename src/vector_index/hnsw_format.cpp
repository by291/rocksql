// =============================================================================
// vector_index/hnsw_format.cpp — Persistent `.hnsw` Graph & Manifest Format
// =============================================================================

#include "vector_index/hnsw_format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "sidecar/sidecar_binary_frame.hpp"

namespace rocksql::hnsw_format {
namespace {

constexpr std::string_view kGraphMagic = "RSQHNSW2";
constexpr std::string_view kManifestMagic = "RSQVMAN2";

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

[[nodiscard]] bool DecodeMetric(uint8_t raw,
                                VectorDistanceMetric* out) noexcept {
  switch (raw) {
    case 0:
      *out = VectorDistanceMetric::L2;
      return true;
    case 1:
      *out = VectorDistanceMetric::COSINE;
      return true;
    case 2:
      *out = VectorDistanceMetric::IP;
      return true;
    default:
      return false;
  }
}

[[nodiscard]] bool DecodeEncoding(uint8_t raw,
                                  HnswVectorEncoding* out) noexcept {
  switch (raw) {
    case 0:
      *out = HnswVectorEncoding::FLOAT32_RAW;
      return true;
    case 1:
      *out = HnswVectorEncoding::FLOAT16;
      return true;
    case 2:
      *out = HnswVectorEncoding::SQ8_PER_VECTOR;
      return true;
    case 3:
      *out = HnswVectorEncoding::BINARY_1BIT;
      return true;
    default:
      return false;
  }
}

}  // namespace

std::filesystem::path GraphFilePath(const std::filesystem::path& artifact_dir,
                                    uint64_t gen) {
  return artifact_dir / ("graph_" + std::to_string(gen) + ".hnsw");
}

std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir) {
  return artifact_dir / "manifest.bin";
}

Status SaveGraphToFile(const std::filesystem::path& dest_path,
                       const HnswGraph& graph, uint64_t artifact_id,
                       uint64_t applied_ts) {
  const uint64_t num_nodes = graph.num_nodes();

  const size_t section1_bytes = [&]() -> size_t {
    switch (graph.encoding()) {
      case HnswVectorEncoding::FLOAT32_RAW:
        return graph.vectors_raw().size() * sizeof(float);
      case HnswVectorEncoding::FLOAT16:
        return graph.fp16_vectors_raw().size() * sizeof(uint16_t);
      case HnswVectorEncoding::SQ8_PER_VECTOR:
        return graph.sq8_headers_raw().size() *
                   sizeof(vector_quant::Sq8Header) +
               graph.sq8_codes_raw().size();
      case HnswVectorEncoding::BINARY_1BIT:
        return graph.bq_words_raw().size() * sizeof(uint64_t);
    }
    return 0;
  }();

  const size_t approx_payload =
      kGraphMetaBytes + section1_bytes + graph.is_zero_norm_raw().size() +
      graph.level0_links_raw().size() * sizeof(uint32_t) +
      graph.node_levels_raw().size() * sizeof(uint32_t) +
      graph.node_mvcc_raw().size() * 16u + num_nodes * 24u;

  std::vector<uint8_t> buf = sidecar_frame::BeginFramedBuffer(approx_payload);

  // Format-specific 56-byte metadata prefix at payload [0..56):
  //   [0]      metric (u8)
  //   [1]      encoding (u8)
  //   [2..4)   dim (u16 LE)
  //   [4..6)   m (u16 LE)
  //   [6..8)   ef_construction (u16 LE)
  //   [8..12)  max_level (i32 as u32 LE)
  //   [12..16) entry_point (u32 LE)
  //   [16..24) reserved (u64 LE = 0)
  //   [24..32) num_nodes (u64 LE)
  //   [32..40) live_nodes (u64 LE)
  //   [40..48) applied_ts (u64 LE)
  //   [48..56) artifact_id (u64 LE)
  buf.push_back(static_cast<uint8_t>(graph.metric()));
  buf.push_back(static_cast<uint8_t>(graph.encoding()));
  AppendU16Le(&buf, graph.dim());
  AppendU16Le(&buf, graph.m());
  AppendU16Le(&buf, graph.ef_construction());
  AppendU32Le(&buf, static_cast<uint32_t>(graph.max_level()));
  AppendU32Le(&buf, graph.entry_point());
  AppendU64Le(&buf, 0u);
  AppendU64Le(&buf, num_nodes);
  AppendU64Le(&buf, graph.live_count());
  AppendU64Le(&buf, applied_ts);
  AppendU64Le(&buf, artifact_id);

  // Section 1: encoding-specific contiguous vector payload.
  switch (graph.encoding()) {
    case HnswVectorEncoding::FLOAT32_RAW:
      AppendRawBytes(&buf, graph.vectors_raw().data(),
                     graph.vectors_raw().size() * sizeof(float));
      break;

    case HnswVectorEncoding::FLOAT16:
      AppendRawBytes(&buf, graph.fp16_vectors_raw().data(),
                     graph.fp16_vectors_raw().size() * sizeof(uint16_t));
      break;

    case HnswVectorEncoding::SQ8_PER_VECTOR:
      AppendRawBytes(
          &buf, graph.sq8_headers_raw().data(),
          graph.sq8_headers_raw().size() * sizeof(vector_quant::Sq8Header));
      AppendRawBytes(&buf, graph.sq8_codes_raw().data(),
                     graph.sq8_codes_raw().size());
      break;

    case HnswVectorEncoding::BINARY_1BIT:
      AppendRawBytes(&buf, graph.bq_words_raw().data(),
                     graph.bq_words_raw().size() * sizeof(uint64_t));
      break;
  }

  // Section 2: `is_zero_norm` flags (`N` bytes).
  AppendRawBytes(&buf, graph.is_zero_norm_raw().data(),
                 graph.is_zero_norm_raw().size());

  // Section 3: flat fixed-stride Layer-0 adjacency (`N * (1 + 2*M)` u32s).
  AppendRawBytes(&buf, graph.level0_links_raw().data(),
                 graph.level0_links_raw().size() * sizeof(uint32_t));

  // Section 4: `node_levels` (`N` u32s).
  AppendRawBytes(&buf, graph.node_levels_raw().data(),
                 graph.node_levels_raw().size() * sizeof(uint32_t));

  // Section 5: sparse upper-layer neighbor lists for nodes with `level > 0`.
  for (const auto& node_layers : graph.upper_links_raw()) {
    for (const auto& layer_nbrs : node_layers) {
      AppendU32Le(&buf, static_cast<uint32_t>(layer_nbrs.size()));
      for (uint32_t nbr : layer_nbrs) {
        AppendU32Le(&buf, nbr);
      }
    }
  }

  // Section 6: per-node MVCC lifespan pairs (`insert_ts`, `delete_ts`).
  for (const NodeMvccTs& mvcc : graph.node_mvcc_raw()) {
    AppendU64Le(&buf, mvcc.insert_ts);
    AppendU64Le(&buf, mvcc.delete_ts);
  }

  // Section 7: logical primary keys (`uint32_t len` + bytes).
  for (const std::string& pk : graph.pk_keys_raw()) {
    AppendU32Le(&buf, static_cast<uint32_t>(pk.size()));
    AppendRawBytes(&buf, pk.data(), pk.size());
  }

  return sidecar_frame::FinalizeAndWriteFramedFile(
      dest_path.string(), kGraphMagic, kGraphFormatVersion, /*flags=*/0u, &buf);
}

Result<LoadedHnswSnapshot> LoadGraphFromFile(
    const std::filesystem::path& path) {
  auto frame_res = sidecar_frame::ReadFramedFile(path.string(), kGraphMagic,
                                                 kGraphFormatVersion);
  if (!frame_res.ok()) {
    return frame_res.status();
  }
  const sidecar_frame::FramedFileView& view = frame_res.value();
  if (view.flags != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: unsupported frame flags 0x{:x} in '{}'",
                          view.flags, path.string());
  }

  const std::span<const uint8_t> payload = view.payload();
  if (payload.size() < kGraphMetaBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: truncated metadata in '{}' ({} bytes)",
                          path.string(), payload.size());
  }

  const uint8_t* meta = payload.data();
  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  if (!DecodeMetric(meta[0], &metric)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: invalid metric byte {} in '{}'", meta[0],
                          path.string());
  }

  HnswVectorEncoding encoding = HnswVectorEncoding::FLOAT32_RAW;
  if (!DecodeEncoding(meta[1], &encoding)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: unsupported encoding {} in '{}'", meta[1],
                          path.string());
  }

  const uint16_t dim = binary_codec::DecodeU16Le(meta + 2);
  const uint16_t m = binary_codec::DecodeU16Le(meta + 4);
  const uint16_t ef_construction = binary_codec::DecodeU16Le(meta + 6);
  const int max_level = static_cast<int>(
      static_cast<int32_t>(binary_codec::DecodeU32Le(meta + 8)));
  const uint32_t entry_point = binary_codec::DecodeU32Le(meta + 12);
  const uint64_t reserved = binary_codec::DecodeU64Le(meta + 16);
  const uint64_t num_nodes = binary_codec::DecodeU64Le(meta + 24);
  const uint64_t applied_ts = binary_codec::DecodeU64Le(meta + 40);
  const uint64_t artifact_id = binary_codec::DecodeU64Le(meta + 48);

  if (reserved != 0u || dim == 0 || m < 2 || ef_construction < 4) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: invalid metadata parameters in '{}'",
                          path.string());
  }

  const size_t section_bytes = payload.size() - kGraphMetaBytes;
  // Every node requires at least 16 bytes for `node_mvcc` alone; guard against
  // crafted `num_nodes` causing `size_t` multiplication overflow below.
  if (num_nodes > section_bytes / 16u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: implausible num_nodes {} in '{}'",
                          num_nodes, path.string());
  }

  const uint8_t* cur = payload.data() + kGraphMetaBytes;
  const uint8_t* end = payload.data() + payload.size();
  auto require_bytes = [&](size_t need) -> Status {
    if (static_cast<size_t>(end - cur) < need) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "HNSW load: unexpected EOF in '{}'", path.string());
    }
    return Status::Ok();
  };

  // Section 1: encoding-specific contiguous vector payload.
  HnswDeserializedVectors vec_payload;
  const size_t n_nodes = static_cast<size_t>(num_nodes);
  switch (encoding) {
    case HnswVectorEncoding::FLOAT32_RAW: {
      const size_t vec_floats = n_nodes * dim;
      if (Status st = require_bytes(vec_floats * sizeof(float)); !st.ok()) {
        return st;
      }
      vec_payload.vectors.resize(vec_floats);
      if (vec_floats > 0) {
        std::memcpy(vec_payload.vectors.data(), cur,
                    vec_floats * sizeof(float));
        cur += vec_floats * sizeof(float);
      }
      break;
    }

    case HnswVectorEncoding::FLOAT16: {
      const size_t vec_elems = n_nodes * dim;
      if (Status st = require_bytes(vec_elems * sizeof(uint16_t)); !st.ok()) {
        return st;
      }
      vec_payload.fp16_vectors.resize(vec_elems);
      if (vec_elems > 0) {
        std::memcpy(vec_payload.fp16_vectors.data(), cur,
                    vec_elems * sizeof(uint16_t));
        cur += vec_elems * sizeof(uint16_t);
      }
      break;
    }

    case HnswVectorEncoding::SQ8_PER_VECTOR: {
      const size_t hdr_bytes = n_nodes * sizeof(vector_quant::Sq8Header);
      const size_t code_bytes = n_nodes * dim;
      if (Status st = require_bytes(hdr_bytes + code_bytes); !st.ok()) {
        return st;
      }
      vec_payload.sq8_headers.resize(n_nodes);
      vec_payload.sq8_codes.resize(code_bytes);
      if (hdr_bytes > 0) {
        std::memcpy(vec_payload.sq8_headers.data(), cur, hdr_bytes);
        cur += hdr_bytes;
      }
      if (code_bytes > 0) {
        std::memcpy(vec_payload.sq8_codes.data(), cur, code_bytes);
        cur += code_bytes;
      }
      break;
    }

    case HnswVectorEncoding::BINARY_1BIT: {
      const size_t words = n_nodes * vector_quant::BinaryWordsForDim(dim);
      if (Status st = require_bytes(words * sizeof(uint64_t)); !st.ok()) {
        return st;
      }
      vec_payload.bq_words.resize(words);
      if (words > 0) {
        std::memcpy(vec_payload.bq_words.data(), cur, words * sizeof(uint64_t));
        cur += words * sizeof(uint64_t);
      }
      break;
    }
  }

  // Section 2: is_zero_norm.
  if (Status st = require_bytes(static_cast<size_t>(num_nodes)); !st.ok()) {
    return st;
  }
  std::vector<uint8_t> is_zero_norm(static_cast<size_t>(num_nodes));
  if (num_nodes > 0) {
    std::memcpy(is_zero_norm.data(), cur, static_cast<size_t>(num_nodes));
    cur += num_nodes;
  }

  // Section 3: Layer-0 flat adjacency.
  const size_t l0_stride = static_cast<size_t>(m) * 2u + 1u;
  const size_t l0_u32s = static_cast<size_t>(num_nodes) * l0_stride;
  if (Status st = require_bytes(l0_u32s * sizeof(uint32_t)); !st.ok()) {
    return st;
  }
  std::vector<uint32_t> level0_links(l0_u32s);
  if (l0_u32s > 0) {
    std::memcpy(level0_links.data(), cur, l0_u32s * sizeof(uint32_t));
    cur += l0_u32s * sizeof(uint32_t);
  }

  // Section 4: node levels.
  if (Status st =
          require_bytes(static_cast<size_t>(num_nodes) * sizeof(uint32_t));
      !st.ok()) {
    return st;
  }
  std::vector<uint32_t> node_levels(static_cast<size_t>(num_nodes));
  if (num_nodes > 0) {
    std::memcpy(node_levels.data(), cur,
                static_cast<size_t>(num_nodes) * sizeof(uint32_t));
    cur += static_cast<size_t>(num_nodes) * sizeof(uint32_t);
  }

  // Section 5: upper layer adjacency lists.
  std::vector<std::vector<std::vector<uint32_t>>> upper_links(
      static_cast<size_t>(num_nodes));
  for (size_t i = 0; i < num_nodes; ++i) {
    const uint32_t lv = node_levels[i];
    if (lv > 64u) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "HNSW load: corrupt node level {} in '{}'", lv,
                            path.string());
    }
    upper_links[i].resize(lv);
    for (uint32_t l = 0; l < lv; ++l) {
      if (Status st = require_bytes(sizeof(uint32_t)); !st.ok()) {
        return st;
      }
      const uint32_t cnt = binary_codec::DecodeU32Le(cur);
      cur += sizeof(uint32_t);
      if (Status st =
              require_bytes(static_cast<size_t>(cnt) * sizeof(uint32_t));
          !st.ok()) {
        return st;
      }
      upper_links[i][l].resize(cnt);
      for (uint32_t k = 0; k < cnt; ++k) {
        upper_links[i][l][k] = binary_codec::DecodeU32Le(cur);
        cur += sizeof(uint32_t);
      }
    }
  }

  // Section 6: MVCC timestamps.
  if (Status st = require_bytes(static_cast<size_t>(num_nodes) * 16u);
      !st.ok()) {
    return st;
  }
  std::vector<NodeMvccTs> node_mvcc(static_cast<size_t>(num_nodes));
  for (size_t i = 0; i < num_nodes; ++i) {
    node_mvcc[i].insert_ts = binary_codec::DecodeU64Le(cur);
    cur += sizeof(uint64_t);
    node_mvcc[i].delete_ts = binary_codec::DecodeU64Le(cur);
    cur += sizeof(uint64_t);
  }

  // Section 7: logical primary keys.
  std::vector<std::string> pk_keys(static_cast<size_t>(num_nodes));
  for (size_t i = 0; i < num_nodes; ++i) {
    if (Status st = require_bytes(sizeof(uint32_t)); !st.ok()) {
      return st;
    }
    const uint32_t pk_len = binary_codec::DecodeU32Le(cur);
    cur += sizeof(uint32_t);
    if (Status st = require_bytes(pk_len); !st.ok()) {
      return st;
    }
    pk_keys[i].assign(reinterpret_cast<const char*>(cur), pk_len);
    cur += pk_len;
  }

  if (cur != end) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: trailing garbage bytes in '{}'",
                          path.string());
  }

  auto graph_res = HnswGraph::FromDeserialized(
      dim, metric, encoding, m, ef_construction, entry_point, max_level,
      std::move(vec_payload), std::move(is_zero_norm), std::move(level0_links),
      std::move(node_levels), std::move(upper_links), std::move(node_mvcc),
      std::move(pk_keys));
  if (!graph_res.ok()) {
    return graph_res.status();
  }

  return LoadedHnswSnapshot{
      .graph = std::move(graph_res).value(),
      .applied_ts = applied_ts,
      .artifact_id = artifact_id,
  };
}

Status SaveManifest(const std::filesystem::path& artifact_dir,
                    const VectorIndexManifest& manifest) {
  // 44-byte manifest payload inside `SidecarBinaryFrame` v2 (76 bytes total):
  //   [0]      metric (u8)
  //   [1]      encoding (u8: 0=FLOAT32_RAW, 1=FLOAT16, 2=SQ8_PER_VECTOR,
  //            3=BINARY_1BIT)
  //   [2..4)   reserved (2 zero bytes)
  //   [4..6)   dim (u16 LE)
  //   [6..8)   m (u16 LE)
  //   [8..10)  ef_construction (u16 LE)
  //   [10..12) reserved (u16 LE = 0)
  //   [12..20) artifact_id (u64 LE)
  //   [20..28) active_gen (u64 LE)
  //   [28..36) applied_ts (u64 LE)
  //   [36..44) min_visible_snapshot_ts (u64 LE)
  std::vector<uint8_t> buf =
      sidecar_frame::BeginFramedBuffer(kManifestPayloadBytes);
  buf.push_back(static_cast<uint8_t>(manifest.metric));
  buf.push_back(static_cast<uint8_t>(manifest.encoding));
  buf.push_back(0u);
  buf.push_back(0u);
  AppendU16Le(&buf, manifest.dim);
  AppendU16Le(&buf, manifest.m);
  AppendU16Le(&buf, manifest.ef_construction);
  AppendU16Le(&buf, 0u);
  AppendU64Le(&buf, manifest.artifact_id);
  AppendU64Le(&buf, manifest.active_gen);
  AppendU64Le(&buf, manifest.applied_ts);
  AppendU64Le(&buf, manifest.min_visible_snapshot_ts);

  return sidecar_frame::FinalizeAndWriteFramedFile(
      ManifestFilePath(artifact_dir).string(), kManifestMagic,
      kManifestFormatVersion, /*flags=*/0u, &buf);
}

Result<VectorIndexManifest> LoadManifest(
    const std::filesystem::path& artifact_dir) {
  const auto path = ManifestFilePath(artifact_dir);
  auto frame_res = sidecar_frame::ReadFramedFile(path.string(), kManifestMagic,
                                                 kManifestFormatVersion);
  if (!frame_res.ok()) {
    return frame_res.status();
  }
  const sidecar_frame::FramedFileView& view = frame_res.value();
  if (view.flags != 0u) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "HNSW manifest: unsupported frame flags 0x{:x} in '{}'", view.flags,
        path.string());
  }

  const std::span<const uint8_t> payload = view.payload();
  if (payload.size() != kManifestPayloadBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: invalid payload size {} in '{}'",
                          payload.size(), path.string());
  }

  const uint8_t* p = payload.data();
  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  if (!DecodeMetric(p[0], &metric)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: invalid metric {} in '{}'", p[0],
                          path.string());
  }

  HnswVectorEncoding encoding = HnswVectorEncoding::FLOAT32_RAW;
  if (!DecodeEncoding(p[1], &encoding)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: invalid encoding {} in '{}'", p[1],
                          path.string());
  }

  VectorIndexManifest out;
  out.metric = metric;
  out.encoding = encoding;
  out.dim = binary_codec::DecodeU16Le(p + 4);
  out.m = binary_codec::DecodeU16Le(p + 6);
  out.ef_construction = binary_codec::DecodeU16Le(p + 8);
  out.artifact_id = binary_codec::DecodeU64Le(p + 12);
  out.active_gen = binary_codec::DecodeU64Le(p + 20);
  out.applied_ts = binary_codec::DecodeU64Le(p + 28);
  out.min_visible_snapshot_ts = binary_codec::DecodeU64Le(p + 36);
  return out;
}

}  // namespace rocksql::hnsw_format
