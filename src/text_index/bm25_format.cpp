// =============================================================================
// text_index/bm25_format.cpp — Persistent `.bm25` Inverted Segment & Manifest
// =============================================================================

#include "text_index/bm25_format.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/atomic_file.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"

namespace rocksql::bm25_format {
namespace {

constexpr std::string_view kSegmentMagic = "RSQBM251";
constexpr std::string_view kManifestMagic = "RSQTMAN1";

[[nodiscard]] bool DecodeTokenizer(uint8_t raw,
                                   TextTokenizerKind* out) noexcept {
  switch (raw) {
    case 0:
      *out = TextTokenizerKind::STANDARD;
      return true;
    case 1:
      *out = TextTokenizerKind::ENGLISH;
      return true;
    case 2:
      *out = TextTokenizerKind::SIMPLE;
      return true;
    case 3:
      *out = TextTokenizerKind::JIEBA;
      return true;
    default:
      return false;
  }
}

[[nodiscard]] bool DecodeModeAndFlags(uint8_t mode_byte, uint8_t flags_byte,
                                      TextIndexMode* out_mode,
                                      uint8_t* out_gram_size,
                                      bool* out_cjk_bigram) noexcept {
  if (mode_byte == 0u) {
    if (flags_byte != 0u) {
      return false;
    }
    *out_mode = TextIndexMode::BM25;
    *out_gram_size = 3u;
    *out_cjk_bigram = true;
    return true;
  }
  if (mode_byte == 1u) {
    const uint8_t gram = static_cast<uint8_t>(flags_byte & 0x0Fu);
    const bool cjk = ((flags_byte & 0x10u) != 0u);
    if ((flags_byte & 0xE0u) != 0u || (gram != 2u && gram != 3u) ||
        (gram == 2u && cjk)) {
      return false;
    }
    *out_mode = TextIndexMode::TRIGRAM;
    *out_gram_size = gram;
    *out_cjk_bigram = cjk;
    return true;
  }
  return false;
}

[[nodiscard]] uint8_t EncodeModeFlags(TextIndexMode mode, uint8_t gram_size,
                                      bool cjk_bigram) noexcept {
  if (mode == TextIndexMode::BM25) {
    return 0u;
  }
  return static_cast<uint8_t>((gram_size & 0x0Fu) |
                              (cjk_bigram ? 0x10u : 0x00u));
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

[[nodiscard]] float ReadF32Le(const uint8_t* p) noexcept {
  float v = 0.0f;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] double ReadF64Le(const uint8_t* p) noexcept {
  double v = 0.0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

void AppendU16Le(std::string* out, uint16_t v) {
  out->push_back(static_cast<char>(v & 0xFFu));
  out->push_back(static_cast<char>((v >> 8u) & 0xFFu));
}

void AppendF32Le(std::string* out, float v) {
  char buf[sizeof(float)];
  std::memcpy(buf, &v, sizeof(float));
  out->append(buf, sizeof(float));
}

void AppendF64Le(std::string* out, double v) {
  char buf[sizeof(double)];
  std::memcpy(buf, &v, sizeof(double));
  out->append(buf, sizeof(double));
}

}  // namespace

std::filesystem::path SegmentFilePath(const std::filesystem::path& artifact_dir,
                                      uint64_t gen) {
  return artifact_dir / ("seg_" + std::to_string(gen) + ".bm25");
}

std::filesystem::path ManifestFilePath(
    const std::filesystem::path& artifact_dir) {
  return artifact_dir / "manifest.bin";
}

Status SaveSegmentToFile(const std::filesystem::path& dest_path,
                         const Bm25Segment& segment, uint64_t artifact_id,
                         uint64_t applied_ts) {
  const auto& weights = segment.field_weights();
  if (weights.empty() || weights.size() > 8u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "BM25 save: invalid field weight count");
  }

  std::string payload;
  payload.reserve(segment.EstimatedMemoryBytes() + 256u);

  // Section 1: field weights (`num_fields * f32`).
  for (float w : weights) {
    AppendF32Le(&payload, w);
  }

  // Section 2: document table (`num_docs` entries).
  const auto& lens = segment.doc_lens_raw();
  const auto& mvccs = segment.doc_mvcc_raw();
  const auto& pks = segment.pk_keys_raw();
  for (size_t i = 0; i < mvccs.size(); ++i) {
    AppendF32Le(&payload, lens[i]);
    binary_codec::AppendU64Le(&payload, mvccs[i].insert_ts);
    binary_codec::AppendU64Le(&payload, mvccs[i].delete_ts);
    binary_codec::AppendU32Le(&payload, static_cast<uint32_t>(pks[i].size()));
    payload.append(pks[i].data(), pks[i].size());
  }

  // Section 3: sorted term dictionary (`u32 num_terms` + entries).
  const auto& terms = segment.terms_raw();
  binary_codec::AppendU32Le(&payload, static_cast<uint32_t>(terms.size()));
  for (const Bm25TermEntry& t : terms) {
    binary_codec::AppendU32Le(&payload, static_cast<uint32_t>(t.term.size()));
    payload.append(t.term.data(), t.term.size());
    binary_codec::AppendU32Le(&payload, t.doc_freq);
    AppendF32Le(&payload, t.max_tf);
    AppendF32Le(&payload, t.min_dl);
    binary_codec::AppendU32Le(&payload, t.first_block);
    binary_codec::AppendU32Le(&payload, t.num_blocks);
  }

  // Section 4: posting block metadata (`u32 num_blocks` + entries).
  const auto& blocks = segment.blocks_raw();
  binary_codec::AppendU32Le(&payload, static_cast<uint32_t>(blocks.size()));
  for (const Bm25PostingBlockMeta& blk : blocks) {
    binary_codec::AppendU32Le(&payload, blk.last_doc_id);
    AppendU16Le(&payload, blk.doc_count);
    AppendU16Le(&payload, 0u);  // alignment pad
    AppendF32Le(&payload, blk.block_max_tf);
    AppendF32Le(&payload, blk.block_min_dl);
    binary_codec::AppendU64Le(&payload, blk.posting_offset);
    binary_codec::AppendU32Le(&payload, blk.posting_bytes);
    binary_codec::AppendU64Le(&payload, blk.pos_offset);
    binary_codec::AppendU32Le(&payload, blk.pos_bytes);
  }

  // Section 5: flat postings & positions blobs (`u64 len` + bytes each).
  const auto& pblob = segment.postings_blob_raw();
  binary_codec::AppendU64Le(&payload, pblob.size());
  if (!pblob.empty()) {
    payload.append(reinterpret_cast<const char*>(pblob.data()), pblob.size());
  }

  const auto& posblob = segment.positions_blob_raw();
  binary_codec::AppendU64Le(&payload, posblob.size());
  if (!posblob.empty()) {
    payload.append(reinterpret_cast<const char*>(posblob.data()),
                   posblob.size());
  }

  // Fixed 80-byte little-endian header:
  //   [0..8)   magic ("RSQBM251")
  //   [8..12)  format_version (u32 = 1)
  //   [12]     tokenizer (u8)
  //   [13]     num_fields (u8)
  //   [14]     index_mode (u8: 0 = BM25, 1 = TRIGRAM)
  //   [15]     mode_flags (u8: TRIGRAM [0..3]=gram_size, bit 4=cjk_bigram)
  //   [16..20) k1 (f32)
  //   [20..24) b (f32)
  //   [24..32) num_docs (u64)
  //   [32..40) live_docs (u64)
  //   [40..48) total_weighted_len (f64)
  //   [48..56) applied_ts (u64)
  //   [56..64) artifact_id (u64)
  //   [64..72) payload_bytes (u64)
  //   [72..80) checksum_xxh3 over header[0..72) + payload
  std::string file_bytes;
  file_bytes.reserve(kSegmentHeaderBytes + payload.size());
  file_bytes.append(kSegmentMagic.data(), kSegmentMagic.size());
  binary_codec::AppendU32Le(&file_bytes, kSegmentFormatVersion);
  file_bytes.push_back(
      static_cast<char>(static_cast<uint8_t>(segment.tokenizer())));
  file_bytes.push_back(static_cast<char>(static_cast<uint8_t>(weights.size())));
  file_bytes.push_back(
      static_cast<char>(static_cast<uint8_t>(segment.index_mode())));
  file_bytes.push_back(static_cast<char>(EncodeModeFlags(
      segment.index_mode(), segment.gram_size(), segment.cjk_bigram())));
  AppendF32Le(&file_bytes, segment.k1());
  AppendF32Le(&file_bytes, segment.b());
  binary_codec::AppendU64Le(&file_bytes, segment.num_docs());
  binary_codec::AppendU64Le(&file_bytes, segment.live_docs());
  AppendF64Le(&file_bytes, segment.total_weighted_len());
  binary_codec::AppendU64Le(&file_bytes, applied_ts);
  binary_codec::AppendU64Le(&file_bytes, artifact_id);
  binary_codec::AppendU64Le(&file_bytes, payload.size());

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

Result<LoadedBm25Snapshot> LoadSegmentFromFile(
    const std::filesystem::path& path) {
  std::string raw;
  if (Status st = atomic_file::ReadEntireFile(path, &raw); !st.ok()) {
    return st;
  }

  if (raw.size() < kSegmentHeaderBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: truncated file '{}' ({} bytes)",
                          path.string(), raw.size());
  }

  const auto* hdr = reinterpret_cast<const uint8_t*>(raw.data());
  if (std::string_view(raw.data(), kSegmentMagic.size()) != kSegmentMagic) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: invalid magic in '{}'", path.string());
  }

  const uint32_t version = ReadU32Le(hdr + 8);
  if (version != kSegmentFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: unsupported format version {} in '{}'",
                          version, path.string());
  }

  TextTokenizerKind tokenizer = TextTokenizerKind::STANDARD;
  if (!DecodeTokenizer(hdr[12], &tokenizer)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: invalid tokenizer {} in '{}'", hdr[12],
                          path.string());
  }

  const uint8_t num_fields = hdr[13];
  TextIndexMode index_mode = TextIndexMode::BM25;
  uint8_t gram_size = 3;
  bool cjk_bigram = true;
  if (!DecodeModeAndFlags(hdr[14], hdr[15], &index_mode, &gram_size,
                          &cjk_bigram)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: invalid index_mode/flags ({}/{}) in '{}'",
                          hdr[14], hdr[15], path.string());
  }
  const float k1 = ReadF32Le(hdr + 16);
  const float b = ReadF32Le(hdr + 20);
  const uint64_t num_docs = ReadU64Le(hdr + 24);
  const uint64_t live_docs = ReadU64Le(hdr + 32);
  const double total_weighted_len = ReadF64Le(hdr + 40);
  const uint64_t applied_ts = ReadU64Le(hdr + 48);
  const uint64_t artifact_id = ReadU64Le(hdr + 56);
  const uint64_t payload_bytes = ReadU64Le(hdr + 64);
  const uint64_t expected_checksum = ReadU64Le(hdr + 72);

  if (payload_bytes != raw.size() - kSegmentHeaderBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: payload size mismatch in '{}'",
                          path.string());
  }

  const std::string_view payload_view(raw.data() + kSegmentHeaderBytes,
                                      static_cast<size_t>(payload_bytes));
  const uint64_t hash_pair[2] = {
      HashBytes64(std::string_view(raw.data(), 72)),
      HashBytes64(payload_view),
  };
  const uint64_t actual_checksum = HashBytes64(std::string_view(
      reinterpret_cast<const char*>(hash_pair), sizeof(hash_pair)));
  if (actual_checksum != expected_checksum) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: XXH3 checksum mismatch in '{}'",
                          path.string());
  }

  if (num_fields == 0 || num_fields > 8u || num_docs > payload_bytes / 24u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: invalid header fields in '{}'",
                          path.string());
  }

  const auto* cur = reinterpret_cast<const uint8_t*>(payload_view.data());
  const auto* end = cur + payload_view.size();
  auto require_bytes = [&](size_t need) -> Status {
    if (static_cast<size_t>(end - cur) < need) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "BM25 load: unexpected EOF in '{}'", path.string());
    }
    return Status::Ok();
  };

  // Section 1: field weights.
  if (Status st =
          require_bytes(static_cast<size_t>(num_fields) * sizeof(float));
      !st.ok()) {
    return st;
  }
  std::vector<float> weights(num_fields);
  for (uint8_t i = 0; i < num_fields; ++i) {
    weights[i] = ReadF32Le(cur);
    cur += sizeof(float);
  }

  // Section 2: document table.
  const size_t n = static_cast<size_t>(num_docs);
  std::vector<float> doc_lens(n);
  std::vector<Bm25DocMvcc> doc_mvcc(n);
  std::vector<std::string> pk_keys(n);
  for (size_t i = 0; i < n; ++i) {
    if (Status st = require_bytes(24u); !st.ok()) {
      return st;
    }
    doc_lens[i] = ReadF32Le(cur);
    cur += 4u;
    doc_mvcc[i].insert_ts = ReadU64Le(cur);
    cur += 8u;
    doc_mvcc[i].delete_ts = ReadU64Le(cur);
    cur += 8u;
    const uint32_t pk_len = ReadU32Le(cur);
    cur += 4u;
    if (Status st = require_bytes(pk_len); !st.ok()) {
      return st;
    }
    pk_keys[i].assign(reinterpret_cast<const char*>(cur), pk_len);
    cur += pk_len;
  }

  // Section 3: term dictionary.
  if (Status st = require_bytes(sizeof(uint32_t)); !st.ok()) {
    return st;
  }
  const uint32_t num_terms = ReadU32Le(cur);
  cur += sizeof(uint32_t);
  if (num_terms > static_cast<size_t>(end - cur) / 24u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: implausible num_terms {} in '{}'",
                          num_terms, path.string());
  }
  std::vector<Bm25TermEntry> terms(num_terms);
  for (uint32_t i = 0; i < num_terms; ++i) {
    if (Status st = require_bytes(sizeof(uint32_t)); !st.ok()) {
      return st;
    }
    const uint32_t tlen = ReadU32Le(cur);
    cur += sizeof(uint32_t);
    if (Status st = require_bytes(static_cast<size_t>(tlen) + 20u); !st.ok()) {
      return st;
    }
    terms[i].term.assign(reinterpret_cast<const char*>(cur), tlen);
    cur += tlen;
    terms[i].doc_freq = ReadU32Le(cur);
    cur += 4u;
    terms[i].max_tf = ReadF32Le(cur);
    cur += 4u;
    terms[i].min_dl = ReadF32Le(cur);
    cur += 4u;
    terms[i].first_block = ReadU32Le(cur);
    cur += 4u;
    terms[i].num_blocks = ReadU32Le(cur);
    cur += 4u;
  }

  // Section 4: block metadata.
  if (Status st = require_bytes(sizeof(uint32_t)); !st.ok()) {
    return st;
  }
  const uint32_t num_blocks = ReadU32Le(cur);
  cur += sizeof(uint32_t);
  constexpr size_t kBlockMetaBytes = 40u;
  if (num_blocks > static_cast<size_t>(end - cur) / kBlockMetaBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: implausible num_blocks {} in '{}'",
                          num_blocks, path.string());
  }
  std::vector<Bm25PostingBlockMeta> blocks(num_blocks);
  for (uint32_t i = 0; i < num_blocks; ++i) {
    if (Status st = require_bytes(kBlockMetaBytes); !st.ok()) {
      return st;
    }
    blocks[i].last_doc_id = ReadU32Le(cur);
    cur += 4u;
    blocks[i].doc_count = ReadU16Le(cur);
    cur += 4u;  // u16 + 2B pad
    blocks[i].block_max_tf = ReadF32Le(cur);
    cur += 4u;
    blocks[i].block_min_dl = ReadF32Le(cur);
    cur += 4u;
    blocks[i].posting_offset = ReadU64Le(cur);
    cur += 8u;
    blocks[i].posting_bytes = ReadU32Le(cur);
    cur += 4u;
    blocks[i].pos_offset = ReadU64Le(cur);
    cur += 8u;
    blocks[i].pos_bytes = ReadU32Le(cur);
    cur += 4u;
  }

  // Section 5: postings & positions blobs.
  if (Status st = require_bytes(sizeof(uint64_t)); !st.ok()) {
    return st;
  }
  const uint64_t pblob_len = ReadU64Le(cur);
  cur += sizeof(uint64_t);
  if (Status st = require_bytes(static_cast<size_t>(pblob_len)); !st.ok()) {
    return st;
  }
  std::vector<uint8_t> postings_blob(static_cast<size_t>(pblob_len));
  if (pblob_len > 0) {
    std::memcpy(postings_blob.data(), cur, static_cast<size_t>(pblob_len));
    cur += pblob_len;
  }

  if (Status st = require_bytes(sizeof(uint64_t)); !st.ok()) {
    return st;
  }
  const uint64_t posblob_len = ReadU64Le(cur);
  cur += sizeof(uint64_t);
  if (Status st = require_bytes(static_cast<size_t>(posblob_len)); !st.ok()) {
    return st;
  }
  std::vector<uint8_t> positions_blob(static_cast<size_t>(posblob_len));
  if (posblob_len > 0) {
    std::memcpy(positions_blob.data(), cur, static_cast<size_t>(posblob_len));
    cur += posblob_len;
  }

  if (cur != end) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: trailing garbage bytes in '{}'",
                          path.string());
  }

  auto seg_res = Bm25Segment::FromDeserialized(
      tokenizer, k1, b, std::move(weights), live_docs, total_weighted_len,
      std::move(doc_lens), std::move(doc_mvcc), std::move(pk_keys),
      std::move(terms), std::move(blocks), std::move(postings_blob),
      std::move(positions_blob), index_mode, gram_size, cjk_bigram);
  if (!seg_res.ok()) {
    return seg_res.status();
  }

  return LoadedBm25Snapshot{
      .segment = std::move(seg_res).value(),
      .applied_ts = applied_ts,
      .artifact_id = artifact_id,
  };
}

Status SaveManifest(const std::filesystem::path& artifact_dir,
                    const TextIndexManifest& manifest) {
  // Fixed 72-byte little-endian manifest:
  //   [0..8)   magic ("RSQTMAN1")
  //   [8..12)  version (u32 = 1)
  //   [12]     tokenizer (u8)
  //   [13]     num_fields (u8)
  //   [14]     index_mode (u8: 0 = BM25, 1 = TRIGRAM)
  //   [15]     mode_flags (u8: TRIGRAM [0..3]=gram_size, bit 4=cjk_bigram)
  //   [16..20) k1 (f32)
  //   [20..24) b (f32)
  //   [24..32) reserved (u64 = 0)
  //   [32..40) artifact_id (u64)
  //   [40..48) active_gen (u64)
  //   [48..56) applied_ts (u64)
  //   [56..64) min_visible_snapshot_ts (u64)
  //   [64..72) checksum_xxh3 over bytes [0..64)
  std::string body;
  body.reserve(kManifestBytes);
  body.append(kManifestMagic.data(), kManifestMagic.size());
  binary_codec::AppendU32Le(&body, kManifestFormatVersion);
  body.push_back(static_cast<char>(static_cast<uint8_t>(manifest.tokenizer)));
  body.push_back(static_cast<char>(manifest.num_fields));
  body.push_back(static_cast<char>(static_cast<uint8_t>(manifest.index_mode)));
  body.push_back(static_cast<char>(EncodeModeFlags(
      manifest.index_mode, manifest.gram_size, manifest.cjk_bigram)));
  AppendF32Le(&body, manifest.k1);
  AppendF32Le(&body, manifest.b);
  binary_codec::AppendU64Le(&body, 0u);
  binary_codec::AppendU64Le(&body, manifest.artifact_id);
  binary_codec::AppendU64Le(&body, manifest.active_gen);
  binary_codec::AppendU64Le(&body, manifest.applied_ts);
  binary_codec::AppendU64Le(&body, manifest.min_visible_snapshot_ts);

  const uint64_t checksum = HashBytes64(body);
  binary_codec::AppendU64Le(&body, checksum);

  return atomic_file::WriteFileAtomically(ManifestFilePath(artifact_dir), body);
}

Result<TextIndexManifest> LoadManifest(
    const std::filesystem::path& artifact_dir) {
  const auto path = ManifestFilePath(artifact_dir);
  std::string raw;
  if (Status st = atomic_file::ReadEntireFile(path, &raw); !st.ok()) {
    return st;
  }

  if (raw.size() != kManifestBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: invalid size {} in '{}'", raw.size(),
                          path.string());
  }
  if (std::string_view(raw.data(), kManifestMagic.size()) != kManifestMagic) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: invalid magic in '{}'",
                          path.string());
  }

  const auto* p = reinterpret_cast<const uint8_t*>(raw.data());
  const uint64_t expected_checksum = ReadU64Le(p + 64);
  const uint64_t actual_checksum =
      HashBytes64(std::string_view(raw.data(), 64));
  if (actual_checksum != expected_checksum) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: XXH3 checksum mismatch in '{}'",
                          path.string());
  }

  const uint32_t version = ReadU32Le(p + 8);
  if (version != kManifestFormatVersion) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: unsupported version {} in '{}'",
                          version, path.string());
  }

  TextTokenizerKind tokenizer = TextTokenizerKind::STANDARD;
  if (!DecodeTokenizer(p[12], &tokenizer)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: invalid tokenizer {} in '{}'", p[12],
                          path.string());
  }

  TextIndexManifest out;
  out.tokenizer = tokenizer;
  out.num_fields = p[13];
  if (!DecodeModeAndFlags(p[14], p[15], &out.index_mode, &out.gram_size,
                          &out.cjk_bigram)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "BM25 manifest: invalid index_mode/flags ({}/{}) in '{}'", p[14], p[15],
        path.string());
  }
  out.k1 = ReadF32Le(p + 16);
  out.b = ReadF32Le(p + 20);
  out.artifact_id = ReadU64Le(p + 32);
  out.active_gen = ReadU64Le(p + 40);
  out.applied_ts = ReadU64Le(p + 48);
  out.min_visible_snapshot_ts = ReadU64Le(p + 56);
  if (out.num_fields == 0 || out.num_fields > 8u || !std::isfinite(out.k1) ||
      !std::isfinite(out.b)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: invalid parameter fields in '{}'",
                          path.string());
  }
  return out;
}

}  // namespace rocksql::bm25_format
