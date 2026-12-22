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

#include "common/base/binary_codec.hpp"
#include "sidecar/sidecar_binary_frame.hpp"

namespace rocksql::bm25_format {
namespace {

constexpr std::string_view kSegmentMagic = "RSQBM252";
constexpr std::string_view kManifestMagic = "RSQTMAN2";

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

void AppendF32Le(std::vector<uint8_t>* out, float v) {
  uint8_t tmp[4];
  binary_codec::EncodeF32Le(v, tmp);
  out->insert(out->end(), tmp, tmp + sizeof(tmp));
}

void AppendF64Le(std::vector<uint8_t>* out, double v) {
  uint8_t tmp[8];
  binary_codec::EncodeF64Le(v, tmp);
  out->insert(out->end(), tmp, tmp + sizeof(tmp));
}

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

  std::vector<uint8_t> buf = sidecar_frame::BeginFramedBuffer(
      kSegmentMetaBytes + segment.EstimatedMemoryBytes() + 256u);

  // Format-specific 56-byte metadata prefix at payload [0..56):
  //   [0]      tokenizer (u8)
  //   [1]      num_fields (u8)
  //   [2]      index_mode (u8: 0 = BM25, 1 = TRIGRAM)
  //   [3]      mode_flags (u8: TRIGRAM [0..3]=gram_size, bit 4=cjk_bigram)
  //   [4..8)   k1 (f32 LE)
  //   [8..12)  b (f32 LE)
  //   [12..16) reserved (u32 LE = 0)
  //   [16..24) num_docs (u64 LE)
  //   [24..32) live_docs (u64 LE)
  //   [32..40) total_weighted_len (f64 LE)
  //   [40..48) applied_ts (u64 LE)
  //   [48..56) artifact_id (u64 LE)
  buf.push_back(static_cast<uint8_t>(segment.tokenizer()));
  buf.push_back(static_cast<uint8_t>(weights.size()));
  buf.push_back(static_cast<uint8_t>(segment.index_mode()));
  buf.push_back(EncodeModeFlags(segment.index_mode(), segment.gram_size(),
                                segment.cjk_bigram()));
  AppendF32Le(&buf, segment.k1());
  AppendF32Le(&buf, segment.b());
  AppendU32Le(&buf, 0u);
  AppendU64Le(&buf, segment.num_docs());
  AppendU64Le(&buf, segment.live_docs());
  AppendF64Le(&buf, segment.total_weighted_len());
  AppendU64Le(&buf, applied_ts);
  AppendU64Le(&buf, artifact_id);

  // Section 1: field weights (`num_fields * f32`).
  for (float w : weights) {
    AppendF32Le(&buf, w);
  }

  // Section 2: document table (`num_docs` entries).
  const auto& lens = segment.doc_lens_raw();
  const auto& mvccs = segment.doc_mvcc_raw();
  const auto& pks = segment.pk_keys_raw();
  for (size_t i = 0; i < mvccs.size(); ++i) {
    AppendF32Le(&buf, lens[i]);
    AppendU64Le(&buf, mvccs[i].insert_ts);
    AppendU64Le(&buf, mvccs[i].delete_ts);
    AppendU32Le(&buf, static_cast<uint32_t>(pks[i].size()));
    AppendRawBytes(&buf, pks[i].data(), pks[i].size());
  }

  // Section 3: sorted term dictionary (`u32 num_terms` + entries).
  const auto& terms = segment.terms_raw();
  AppendU32Le(&buf, static_cast<uint32_t>(terms.size()));
  for (const Bm25TermEntry& t : terms) {
    AppendU32Le(&buf, static_cast<uint32_t>(t.term.size()));
    AppendRawBytes(&buf, t.term.data(), t.term.size());
    AppendU32Le(&buf, t.doc_freq);
    AppendF32Le(&buf, t.max_tf);
    AppendF32Le(&buf, t.min_dl);
    AppendU32Le(&buf, t.first_block);
    AppendU32Le(&buf, t.num_blocks);
  }

  // Section 4: posting block metadata (`u32 num_blocks` + entries).
  const auto& blocks = segment.blocks_raw();
  AppendU32Le(&buf, static_cast<uint32_t>(blocks.size()));
  for (const Bm25PostingBlockMeta& blk : blocks) {
    AppendU32Le(&buf, blk.last_doc_id);
    AppendU16Le(&buf, blk.doc_count);
    AppendU16Le(&buf, 0u);  // alignment pad
    AppendF32Le(&buf, blk.block_max_tf);
    AppendF32Le(&buf, blk.block_min_dl);
    AppendU64Le(&buf, blk.posting_offset);
    AppendU32Le(&buf, blk.posting_bytes);
    AppendU64Le(&buf, blk.pos_offset);
    AppendU32Le(&buf, blk.pos_bytes);
  }

  // Section 5: flat postings & positions blobs (`u64 len` + bytes each).
  const auto& pblob = segment.postings_blob_raw();
  AppendU64Le(&buf, pblob.size());
  AppendRawBytes(&buf, pblob.data(), pblob.size());

  const auto& posblob = segment.positions_blob_raw();
  AppendU64Le(&buf, posblob.size());
  AppendRawBytes(&buf, posblob.data(), posblob.size());

  return sidecar_frame::FinalizeAndWriteFramedFile(
      dest_path.string(), kSegmentMagic, kSegmentFormatVersion, /*flags=*/0u,
      &buf);
}

Result<LoadedBm25Snapshot> LoadSegmentFromFile(
    const std::filesystem::path& path) {
  auto frame_res = sidecar_frame::ReadFramedFile(path.string(), kSegmentMagic,
                                                 kSegmentFormatVersion);
  if (!frame_res.ok()) {
    return frame_res.status();
  }
  const sidecar_frame::FramedFileView& view = frame_res.value();
  if (view.flags != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: unsupported frame flags 0x{:x} in '{}'",
                          view.flags, path.string());
  }

  const std::span<const uint8_t> payload = view.payload();
  if (payload.size() < kSegmentMetaBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: truncated metadata in '{}' ({} bytes)",
                          path.string(), payload.size());
  }

  const uint8_t* meta = payload.data();
  TextTokenizerKind tokenizer = TextTokenizerKind::STANDARD;
  if (!DecodeTokenizer(meta[0], &tokenizer)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: invalid tokenizer {} in '{}'", meta[0],
                          path.string());
  }

  const uint8_t num_fields = meta[1];
  TextIndexMode index_mode = TextIndexMode::BM25;
  uint8_t gram_size = 3;
  bool cjk_bigram = true;
  if (!DecodeModeAndFlags(meta[2], meta[3], &index_mode, &gram_size,
                          &cjk_bigram)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: invalid index_mode/flags ({}/{}) in '{}'",
                          meta[2], meta[3], path.string());
  }

  const float k1 = binary_codec::DecodeF32Le(meta + 4);
  const float b = binary_codec::DecodeF32Le(meta + 8);
  const uint32_t reserved = binary_codec::DecodeU32Le(meta + 12);
  const uint64_t num_docs = binary_codec::DecodeU64Le(meta + 16);
  const uint64_t live_docs = binary_codec::DecodeU64Le(meta + 24);
  const double total_weighted_len = binary_codec::DecodeF64Le(meta + 32);
  const uint64_t applied_ts = binary_codec::DecodeU64Le(meta + 40);
  const uint64_t artifact_id = binary_codec::DecodeU64Le(meta + 48);

  const size_t section_bytes = payload.size() - kSegmentMetaBytes;
  if (reserved != 0u || num_fields == 0 || num_fields > 8u ||
      num_docs > section_bytes / 24u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 load: invalid metadata fields in '{}'",
                          path.string());
  }

  const uint8_t* cur = payload.data() + kSegmentMetaBytes;
  const uint8_t* end = payload.data() + payload.size();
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
    weights[i] = binary_codec::DecodeF32Le(cur);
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
    doc_lens[i] = binary_codec::DecodeF32Le(cur);
    cur += 4u;
    doc_mvcc[i].insert_ts = binary_codec::DecodeU64Le(cur);
    cur += 8u;
    doc_mvcc[i].delete_ts = binary_codec::DecodeU64Le(cur);
    cur += 8u;
    const uint32_t pk_len = binary_codec::DecodeU32Le(cur);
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
  const uint32_t num_terms = binary_codec::DecodeU32Le(cur);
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
    const uint32_t tlen = binary_codec::DecodeU32Le(cur);
    cur += sizeof(uint32_t);
    if (Status st = require_bytes(static_cast<size_t>(tlen) + 20u); !st.ok()) {
      return st;
    }
    terms[i].term.assign(reinterpret_cast<const char*>(cur), tlen);
    cur += tlen;
    terms[i].doc_freq = binary_codec::DecodeU32Le(cur);
    cur += 4u;
    terms[i].max_tf = binary_codec::DecodeF32Le(cur);
    cur += 4u;
    terms[i].min_dl = binary_codec::DecodeF32Le(cur);
    cur += 4u;
    terms[i].first_block = binary_codec::DecodeU32Le(cur);
    cur += 4u;
    terms[i].num_blocks = binary_codec::DecodeU32Le(cur);
    cur += 4u;
  }

  // Section 4: block metadata.
  if (Status st = require_bytes(sizeof(uint32_t)); !st.ok()) {
    return st;
  }
  const uint32_t num_blocks = binary_codec::DecodeU32Le(cur);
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
    blocks[i].last_doc_id = binary_codec::DecodeU32Le(cur);
    cur += 4u;
    blocks[i].doc_count = binary_codec::DecodeU16Le(cur);
    cur += 4u;  // u16 + 2B pad
    blocks[i].block_max_tf = binary_codec::DecodeF32Le(cur);
    cur += 4u;
    blocks[i].block_min_dl = binary_codec::DecodeF32Le(cur);
    cur += 4u;
    blocks[i].posting_offset = binary_codec::DecodeU64Le(cur);
    cur += 8u;
    blocks[i].posting_bytes = binary_codec::DecodeU32Le(cur);
    cur += 4u;
    blocks[i].pos_offset = binary_codec::DecodeU64Le(cur);
    cur += 8u;
    blocks[i].pos_bytes = binary_codec::DecodeU32Le(cur);
    cur += 4u;
  }

  // Section 5: postings & positions blobs.
  if (Status st = require_bytes(sizeof(uint64_t)); !st.ok()) {
    return st;
  }
  const uint64_t pblob_len = binary_codec::DecodeU64Le(cur);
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
  const uint64_t posblob_len = binary_codec::DecodeU64Le(cur);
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
  // 48-byte manifest payload inside `SidecarBinaryFrame` v2 (80 bytes total):
  //   [0]      tokenizer (u8)
  //   [1]      num_fields (u8)
  //   [2]      index_mode (u8: 0 = BM25, 1 = TRIGRAM)
  //   [3]      mode_flags (u8: TRIGRAM [0..3]=gram_size, bit 4=cjk_bigram)
  //   [4..8)   k1 (f32 LE)
  //   [8..12)  b (f32 LE)
  //   [12..16) reserved (u32 LE = 0)
  //   [16..24) artifact_id (u64 LE)
  //   [24..32) active_gen (u64 LE)
  //   [32..40) applied_ts (u64 LE)
  //   [40..48) min_visible_snapshot_ts (u64 LE)
  std::vector<uint8_t> buf =
      sidecar_frame::BeginFramedBuffer(kManifestPayloadBytes);
  buf.push_back(static_cast<uint8_t>(manifest.tokenizer));
  buf.push_back(manifest.num_fields);
  buf.push_back(static_cast<uint8_t>(manifest.index_mode));
  buf.push_back(EncodeModeFlags(manifest.index_mode, manifest.gram_size,
                                manifest.cjk_bigram));
  AppendF32Le(&buf, manifest.k1);
  AppendF32Le(&buf, manifest.b);
  AppendU32Le(&buf, 0u);
  AppendU64Le(&buf, manifest.artifact_id);
  AppendU64Le(&buf, manifest.active_gen);
  AppendU64Le(&buf, manifest.applied_ts);
  AppendU64Le(&buf, manifest.min_visible_snapshot_ts);

  return sidecar_frame::FinalizeAndWriteFramedFile(
      ManifestFilePath(artifact_dir).string(), kManifestMagic,
      kManifestFormatVersion, /*flags=*/0u, &buf);
}

Result<TextIndexManifest> LoadManifest(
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
        "BM25 manifest: unsupported frame flags 0x{:x} in '{}'", view.flags,
        path.string());
  }

  const std::span<const uint8_t> payload = view.payload();
  if (payload.size() != kManifestPayloadBytes) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: invalid payload size {} in '{}'",
                          payload.size(), path.string());
  }

  const uint8_t* p = payload.data();
  TextTokenizerKind tokenizer = TextTokenizerKind::STANDARD;
  if (!DecodeTokenizer(p[0], &tokenizer)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: invalid tokenizer {} in '{}'", p[0],
                          path.string());
  }

  TextIndexManifest out;
  out.tokenizer = tokenizer;
  out.num_fields = p[1];
  if (!DecodeModeAndFlags(p[2], p[3], &out.index_mode, &out.gram_size,
                          &out.cjk_bigram)) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "BM25 manifest: invalid index_mode/flags ({}/{}) in '{}'", p[2], p[3],
        path.string());
  }

  out.k1 = binary_codec::DecodeF32Le(p + 4);
  out.b = binary_codec::DecodeF32Le(p + 8);
  const uint32_t reserved = binary_codec::DecodeU32Le(p + 12);
  out.artifact_id = binary_codec::DecodeU64Le(p + 16);
  out.active_gen = binary_codec::DecodeU64Le(p + 24);
  out.applied_ts = binary_codec::DecodeU64Le(p + 32);
  out.min_visible_snapshot_ts = binary_codec::DecodeU64Le(p + 40);
  if (reserved != 0u || out.num_fields == 0 || out.num_fields > 8u ||
      !std::isfinite(out.k1) || !std::isfinite(out.b)) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "BM25 manifest: invalid parameter fields in '{}'",
                          path.string());
  }
  return out;
}

}  // namespace rocksql::bm25_format
