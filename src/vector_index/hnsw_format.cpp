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

#include "common/base/atomic_file.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"

namespace rocksql::hnsw_format {
namespace {

constexpr std::string_view kGraphMagic = "RSQHNSW1";
constexpr std::string_view kManifestMagic = "RSQVMAN1";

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

[[nodiscard]] uint16_t ReadU16Le(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               (static_cast<uint16_t>(p[1]) << 8u));
}

[[nodiscard]] uint32_t ReadU32Le(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] uint64_t ReadU64Le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

void AppendU16Le(std::string* out, uint16_t v) {
  out->push_back(static_cast<char>(v & 0xFFu));
  out->push_back(static_cast<char>((v >> 8u) & 0xFFu));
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

  // Assemble contiguous little-endian payload first so we can compute exact
  // `payload_bytes` and `checksum_xxh3` before prepending the 80-byte header.
  std::string payload;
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
      section1_bytes + graph.is_zero_norm_raw().size() +
      graph.level0_links_raw().size() * sizeof(uint32_t) +
      graph.node_levels_raw().size() * sizeof(uint32_t) +
      graph.node_mvcc_raw().size() * 16u + num_nodes * 24u;
  payload.reserve(approx_payload);

  // Section 1: encoding-specific contiguous vector payload.
  switch (graph.encoding()) {
    case HnswVectorEncoding::FLOAT32_RAW:
      if (!graph.vectors_raw().empty()) {
        payload.append(
            reinterpret_cast<const char*>(graph.vectors_raw().data()),
            graph.vectors_raw().size() * sizeof(float));
      }
      break;

    case HnswVectorEncoding::FLOAT16:
      if (!graph.fp16_vectors_raw().empty()) {
        payload.append(
            reinterpret_cast<const char*>(graph.fp16_vectors_raw().data()),
            graph.fp16_vectors_raw().size() * sizeof(uint16_t));
      }
      break;

    case HnswVectorEncoding::SQ8_PER_VECTOR:
      if (!graph.sq8_headers_raw().empty()) {
        payload.append(
            reinterpret_cast<const char*>(graph.sq8_headers_raw().data()),
            graph.sq8_headers_raw().size() * sizeof(vector_quant::Sq8Header));
      }
      if (!graph.sq8_codes_raw().empty()) {
        payload.append(
            reinterpret_cast<const char*>(graph.sq8_codes_raw().data()),
            graph.sq8_codes_raw().size());
      }
      break;

    case HnswVectorEncoding::BINARY_1BIT:
      if (!graph.bq_words_raw().empty()) {
        payload.append(
            reinterpret_cast<const char*>(graph.bq_words_raw().data()),
            graph.bq_words_raw().size() * sizeof(uint64_t));
      }
      break;
  }

  // Section 2: `is_zero_norm` flags (`N` bytes).
  if (!graph.is_zero_norm_raw().empty()) {
    payload.append(
        reinterpret_cast<const char*>(graph.is_zero_norm_raw().data()),
        graph.is_zero_norm_raw().size());
  }

  // Section 3: flat fixed-stride Layer-0 adjacency (`N * (1 + 2*M)` u32s).
  if (!graph.level0_links_raw().empty()) {
    payload.append(
        reinterpret_cast<const char*>(graph.level0_links_raw().data()),
        graph.level0_links_raw().size() * sizeof(uint32_t));
  }

  // Section 4: `node_levels` (`N` u32s).
  if (!graph.node_levels_raw().empty()) {
    payload.append(
        reinterpret_cast<const char*>(graph.node_levels_raw().data()),
        graph.node_levels_raw().size() * sizeof(uint32_t));
  }

  // Section 5: sparse upper-layer neighbor lists for nodes with `level > 0`.
  for (const auto& node_layers : graph.upper_links_raw()) {
    for (const auto& layer_nbrs : node_layers) {
      binary_codec::AppendU32Le(&payload,
                                static_cast<uint32_t>(layer_nbrs.size()));
      for (uint32_t nbr : layer_nbrs) {
        binary_codec::AppendU32Le(&payload, nbr);
      }
    }
  }

  // Section 6: per-node MVCC lifespan pairs (`insert_ts`, `delete_ts`).
  for (const NodeMvccTs& mvcc : graph.node_mvcc_raw()) {
    binary_codec::AppendU64Le(&payload, mvcc.insert_ts);
    binary_codec::AppendU64Le(&payload, mvcc.delete_ts);
  }

  // Section 7: logical primary keys (`uint32_t len` + bytes).
  for (const std::string& pk : graph.pk_keys_raw()) {
    binary_codec::AppendU32Le(&payload, static_cast<uint32_t>(pk.size()));
    payload.append(pk.data(), pk.size());
  }

  const uint64_t payload_bytes = payload.size();

  // Fixed 80-byte little-endian header:
  //   [0..8)   magic ("RSQHNSW1")
  //   [8..12)  format_version (u32)
  //   [12]     metric (u8)
  //   [13]     encoding (u8 = FLOAT32_RAW)
  //   [14..16) dim (u16)
  //   [16..18) m (u16)
  //   [18..20) ef_construction (u16)
  //   [20..24) max_level (i32 as u32)
  //   [24..28) entry_point (u32)
  //   [28..32) reserved (u32 = 0)
  //   [32..40) num_nodes (u64)
  //   [40..48) live_nodes (u64)
  //   [48..56) applied_ts (u64)
  //   [56..64) artifact_id (u64)
  //   [64..72) payload_bytes (u64)
  //   [72..80) checksum_xxh3 over header[0..72) + payload
  std::string file_bytes;
  file_bytes.reserve(kGraphHeaderBytes + payload.size());
  file_bytes.append(kGraphMagic.data(), kGraphMagic.size());
  binary_codec::AppendU32Le(&file_bytes, kGraphFormatVersion);
  file_bytes.push_back(static_cast<char>(static_cast<uint8_t>(graph.metric())));
  file_bytes.push_back(
      static_cast<char>(static_cast<uint8_t>(graph.encoding())));
  AppendU16Le(&file_bytes, graph.dim());
  AppendU16Le(&file_bytes, graph.m());
  AppendU16Le(&file_bytes, graph.ef_construction());
  binary_codec::AppendU32Le(&file_bytes,
                            static_cast<uint32_t>(graph.max_level()));
  binary_codec::AppendU32Le(&file_bytes, graph.entry_point());
  binary_codec::AppendU32Le(&file_bytes, 0u);
  binary_codec::AppendU64Le(&file_bytes, num_nodes);
  binary_codec::AppendU64Le(&file_bytes, graph.live_count());
  binary_codec::AppendU64Le(&file_bytes, applied_ts);
  binary_codec::AppendU64Le(&file_bytes, artifact_id);
  binary_codec::AppendU64Le(&file_bytes, payload_bytes);

  const uint64_t hash_pair[2] = {
      HashBytes64(std::string_view(file_bytes.data(), 72)),
      HashBytes64(payload),
  };
  const uint64_t checksum = HashBytes64(std::string_view(
      reinterpret_cast<const char*>(hash_pair), sizeof(hash_pair)));
  binary_codec::AppendU64Le(&file_bytes, checksum);
  file_bytes.append(payload);

  return atomic_file::WriteFileAtomically(dest_path, file_bytes);
}

Result<LoadedHnswSnapshot> LoadGraphFromFile(
    const std::filesystem::path& path) {
  std::string raw;
  if (Status st = atomic_file::ReadEntireFile(path, &raw); !st.ok()) {
    return st;
  }

  if (raw.size() < kGraphHeaderBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: truncated file '{}' ({} bytes)",
                          path.string(), raw.size());
  }

  const auto* hdr = reinterpret_cast<const uint8_t*>(raw.data());
  if (std::string_view(raw.data(), kGraphMagic.size()) != kGraphMagic) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: invalid magic in '{}'", path.string());
  }

  const uint32_t version = ReadU32Le(hdr + 8);
  if (version != kGraphFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: unsupported format version {} in '{}'",
                          version, path.string());
  }

  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  if (!DecodeMetric(hdr[12], &metric)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: invalid metric byte {} in '{}'", hdr[12],
                          path.string());
  }

  HnswVectorEncoding encoding = HnswVectorEncoding::FLOAT32_RAW;
  if (!DecodeEncoding(hdr[13], &encoding)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: unsupported encoding {} in '{}'", hdr[13],
                          path.string());
  }

  const uint16_t dim = ReadU16Le(hdr + 14);
  const uint16_t m = ReadU16Le(hdr + 16);
  const uint16_t ef_construction = ReadU16Le(hdr + 18);
  const int max_level =
      static_cast<int>(static_cast<int32_t>(ReadU32Le(hdr + 20)));
  const uint32_t entry_point = ReadU32Le(hdr + 24);
  const uint64_t num_nodes = ReadU64Le(hdr + 32);
  const uint64_t applied_ts = ReadU64Le(hdr + 48);
  const uint64_t artifact_id = ReadU64Le(hdr + 56);
  const uint64_t payload_bytes = ReadU64Le(hdr + 64);
  const uint64_t expected_checksum = ReadU64Le(hdr + 72);

  if (raw.size() != kGraphHeaderBytes + payload_bytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: payload size mismatch in '{}' "
                          "(header={}, actual={})",
                          path.string(), payload_bytes,
                          raw.size() - kGraphHeaderBytes);
  }

  const std::string_view payload_view(raw.data() + kGraphHeaderBytes,
                                      static_cast<size_t>(payload_bytes));
  const uint64_t hash_pair[2] = {
      HashBytes64(std::string_view(raw.data(), 72)),
      HashBytes64(payload_view),
  };
  const uint64_t actual_checksum = HashBytes64(std::string_view(
      reinterpret_cast<const char*>(hash_pair), sizeof(hash_pair)));
  if (actual_checksum != expected_checksum) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: XXH3 checksum mismatch in '{}'",
                          path.string());
  }

  if (dim == 0 || m < 2 || ef_construction < 4) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: invalid header parameters in '{}'",
                          path.string());
  }

  // Every node requires at least 16 bytes for `node_mvcc` alone; guard against
  // crafted `num_nodes` causing `size_t` multiplication overflow below.
  if (num_nodes > payload_bytes / 16u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW load: implausible num_nodes {} in '{}'",
                          num_nodes, path.string());
  }

  const auto* cur = reinterpret_cast<const uint8_t*>(payload_view.data());
  const auto* end = cur + payload_view.size();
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
      const uint32_t cnt = ReadU32Le(cur);
      cur += sizeof(uint32_t);
      if (Status st =
              require_bytes(static_cast<size_t>(cnt) * sizeof(uint32_t));
          !st.ok()) {
        return st;
      }
      upper_links[i][l].resize(cnt);
      for (uint32_t k = 0; k < cnt; ++k) {
        upper_links[i][l][k] = ReadU32Le(cur);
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
    node_mvcc[i].insert_ts = ReadU64Le(cur);
    cur += sizeof(uint64_t);
    node_mvcc[i].delete_ts = ReadU64Le(cur);
    cur += sizeof(uint64_t);
  }

  // Section 7: logical primary keys.
  std::vector<std::string> pk_keys(static_cast<size_t>(num_nodes));
  for (size_t i = 0; i < num_nodes; ++i) {
    if (Status st = require_bytes(sizeof(uint32_t)); !st.ok()) {
      return st;
    }
    const uint32_t pk_len = ReadU32Le(cur);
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
  // Fixed 64-byte little-endian manifest:
  //   [0..8)   magic ("RSQVMAN1")
  //   [8..12)  version (u32 = 1)
  //   [12]     metric (u8)
  //   [13]     encoding (u8: 0=FLOAT32_RAW, 1=FLOAT16, 2=SQ8_PER_VECTOR,
  //            3=BINARY_1BIT; legacy manifests carry 0)
  //   [14..16) reserved (2 bytes = 0)
  //   [16..18) dim (u16)
  //   [18..20) m (u16)
  //   [20..22) ef_construction (u16)
  //   [22..24) reserved (u16 = 0)
  //   [24..32) artifact_id (u64)
  //   [32..40) active_gen (u64)
  //   [40..48) applied_ts (u64)
  //   [48..56) min_visible_snapshot_ts (u64)
  //   [56..64) checksum_xxh3 over bytes [0..56)
  std::string body;
  body.reserve(kManifestBytes);
  body.append(kManifestMagic.data(), kManifestMagic.size());
  binary_codec::AppendU32Le(&body, kManifestFormatVersion);
  body.push_back(static_cast<char>(static_cast<uint8_t>(manifest.metric)));
  body.push_back(static_cast<char>(static_cast<uint8_t>(manifest.encoding)));
  body.push_back('\0');
  body.push_back('\0');
  AppendU16Le(&body, manifest.dim);
  AppendU16Le(&body, manifest.m);
  AppendU16Le(&body, manifest.ef_construction);
  AppendU16Le(&body, 0u);
  binary_codec::AppendU64Le(&body, manifest.artifact_id);
  binary_codec::AppendU64Le(&body, manifest.active_gen);
  binary_codec::AppendU64Le(&body, manifest.applied_ts);
  binary_codec::AppendU64Le(&body, manifest.min_visible_snapshot_ts);

  const uint64_t checksum = HashBytes64(body);
  binary_codec::AppendU64Le(&body, checksum);

  return atomic_file::WriteFileAtomically(ManifestFilePath(artifact_dir), body);
}

Result<VectorIndexManifest> LoadManifest(
    const std::filesystem::path& artifact_dir) {
  const auto path = ManifestFilePath(artifact_dir);
  std::string raw;
  if (Status st = atomic_file::ReadEntireFile(path, &raw); !st.ok()) {
    return st;
  }

  if (raw.size() != kManifestBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: invalid size {} in '{}'", raw.size(),
                          path.string());
  }

  if (std::string_view(raw.data(), kManifestMagic.size()) != kManifestMagic) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: invalid magic in '{}'",
                          path.string());
  }

  const auto* p = reinterpret_cast<const uint8_t*>(raw.data());
  const uint64_t expected_checksum = ReadU64Le(p + 56);
  const uint64_t actual_checksum =
      HashBytes64(std::string_view(raw.data(), 56));
  if (actual_checksum != expected_checksum) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: XXH3 checksum mismatch in '{}'",
                          path.string());
  }

  const uint32_t version = ReadU32Le(p + 8);
  if (version != kManifestFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: unsupported version {} in '{}'",
                          version, path.string());
  }

  VectorDistanceMetric metric = VectorDistanceMetric::L2;
  if (!DecodeMetric(p[12], &metric)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: invalid metric {} in '{}'", p[12],
                          path.string());
  }

  HnswVectorEncoding encoding = HnswVectorEncoding::FLOAT32_RAW;
  if (!DecodeEncoding(p[13], &encoding)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "HNSW manifest: invalid encoding {} in '{}'", p[13],
                          path.string());
  }

  VectorIndexManifest out;
  out.metric = metric;
  out.encoding = encoding;
  out.dim = ReadU16Le(p + 16);
  out.m = ReadU16Le(p + 18);
  out.ef_construction = ReadU16Le(p + 20);
  out.artifact_id = ReadU64Le(p + 24);
  out.active_gen = ReadU64Le(p + 32);
  out.applied_ts = ReadU64Le(p + 40);
  out.min_visible_snapshot_ts = ReadU64Le(p + 48);
  return out;
}

}  // namespace rocksql::hnsw_format
