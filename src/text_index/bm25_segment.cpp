// =============================================================================
// text_index/bm25_segment.cpp — Immutable Block-Compressed BM25F Segment Core
// =============================================================================
//
// Implements delta-varint posting/position codecs, `Bm25SegmentBuilder`, and
// `Bm25Segment` core lookups, point-in-time MVCC corpus stats, zero-retokenize
// compaction, and deserialization validation. Search cursors live in
// `bm25_cursor.cpp` (`Bm25SearchCursor`) and `trigram_cursor.cpp`
// (`TrigramDnfCursor`, `TrigramSimilarityCursor`).
// =============================================================================

#include "text_index/bm25_segment.hpp"
#include "text_index/bm25_segment_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "text_index/text_delta_store.hpp"

namespace rocksql {
namespace {

[[nodiscard]] uint32_t EncodeTfX16(float weighted_tf) noexcept {
  const double scaled = std::round(static_cast<double>(weighted_tf) *
                                   static_cast<double>(kBm25TfScale));
  if (!(scaled >= 1.0)) {
    return 1u;
  }
  constexpr double kMaxEncoded = 1e9;
  return static_cast<uint32_t>(std::min(scaled, kMaxEncoded));
}

}  // namespace

namespace bm25_detail {

// -----------------------------------------------------------------------------
// Shared Block-Compressed Posting & Position Decoders
// -----------------------------------------------------------------------------

// Decodes one block's posting `(doc_id, tf_x16)` pairs from `postings_blob`.
[[nodiscard]] bool DecodePostingBlock(const std::vector<uint8_t>& blob,
                                      const Bm25PostingBlockMeta& meta,
                                      std::vector<uint32_t>* out_docs,
                                      std::vector<float>* out_tfs) {
  out_docs->clear();
  out_tfs->clear();
  if (meta.posting_offset + meta.posting_bytes > blob.size()) {
    return false;
  }

  out_docs->reserve(meta.doc_count);
  out_tfs->reserve(meta.doc_count);

  const uint8_t* ptr = blob.data() + meta.posting_offset;
  size_t pos = 0;
  uint32_t prev_doc = 0;

  for (uint16_t i = 0; i < meta.doc_count; ++i) {
    uint32_t delta = 0;
    uint32_t tf_x16 = 0;
    if (!Bm25Segment::ReadVarintU32(ptr, meta.posting_bytes, &pos, &delta) ||
        !Bm25Segment::ReadVarintU32(ptr, meta.posting_bytes, &pos, &tf_x16)) {
      return false;
    }
    const uint32_t doc_id = (i == 0) ? delta : (prev_doc + delta);
    prev_doc = doc_id;
    out_docs->push_back(doc_id);
    out_tfs->push_back(DecodeTfX16(tf_x16));
  }
  return true;
}

// Decodes one block's per-doc position lists from `positions_blob` (invoked
// lazily ONLY when evaluating phrase clauses).
[[nodiscard]] bool DecodePositionBlock(
    const std::vector<uint8_t>& blob, const Bm25PostingBlockMeta& meta,
    std::vector<std::vector<uint32_t>>* out_positions) {
  out_positions->clear();
  if (meta.pos_offset + meta.pos_bytes > blob.size()) {
    return false;
  }

  out_positions->resize(meta.doc_count);
  const uint8_t* ptr = blob.data() + meta.pos_offset;
  size_t pos = 0;

  for (uint16_t i = 0; i < meta.doc_count; ++i) {
    uint32_t pcnt = 0;
    if (!Bm25Segment::ReadVarintU32(ptr, meta.pos_bytes, &pos, &pcnt)) {
      return false;
    }
    auto& pvec = (*out_positions)[i];
    pvec.reserve(pcnt);
    uint32_t prev_p = 0;
    for (uint32_t j = 0; j < pcnt; ++j) {
      uint32_t delta = 0;
      if (!Bm25Segment::ReadVarintU32(ptr, meta.pos_bytes, &pos, &delta)) {
        return false;
      }
      const uint32_t p = (j == 0) ? delta : (prev_p + delta);
      prev_p = p;
      pvec.push_back(p);
    }
  }
  return true;
}

}  // namespace bm25_detail

using bm25_detail::DecodePositionBlock;
using bm25_detail::DecodePostingBlock;
using bm25_detail::DecodeTfX16;

// =============================================================================
// Varint Helpers
// =============================================================================

void Bm25Segment::AppendVarintU32(std::vector<uint8_t>* out, uint32_t v) {
  while (v >= 0x80u) {
    out->push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
    v >>= 7u;
  }
  out->push_back(static_cast<uint8_t>(v));
}

bool Bm25Segment::ReadVarintU32(const uint8_t* data, size_t size, size_t* pos,
                                uint32_t* out) noexcept {
  uint32_t result = 0;
  uint32_t shift = 0;
  size_t p = *pos;

  while (p < size && shift < 35u) {
    const uint8_t byte = data[p++];
    result |= static_cast<uint32_t>(byte & 0x7Fu) << shift;
    if ((byte & 0x80u) == 0u) {
      *pos = p;
      *out = result;
      return true;
    }
    shift += 7u;
  }
  return false;
}

// =============================================================================
// Bm25SegmentBuilder
// =============================================================================

Bm25SegmentBuilder::Bm25SegmentBuilder(TextTokenizerKind tokenizer, float k1,
                                       float b,
                                       std::vector<float> field_weights,
                                       TextIndexMode index_mode,
                                       uint8_t gram_size, bool cjk_bigram)
    : tokenizer_(tokenizer),
      k1_(k1),
      b_(b),
      field_weights_(std::move(field_weights)),
      index_mode_(index_mode),
      gram_size_(gram_size),
      cjk_bigram_(cjk_bigram) {
  if (field_weights_.empty()) {
    field_weights_.push_back(1.0f);
  }
}

uint32_t Bm25SegmentBuilder::AddRawDocSlot(std::string_view logical_pk,
                                           float weighted_doc_len,
                                           Bm25DocMvcc mvcc) {
  const uint32_t doc_id = static_cast<uint32_t>(doc_mvcc_.size());
  doc_lens_.push_back(std::max(0.0f, weighted_doc_len));
  doc_mvcc_.push_back(mvcc);
  pk_keys_.emplace_back(logical_pk);

  if (mvcc.delete_ts == std::numeric_limits<uint64_t>::max()) {
    live_pk_to_doc_id_[pk_keys_.back()] = doc_id;
  }
  return doc_id;
}

void Bm25SegmentBuilder::AddRawPosting(uint32_t doc_id, std::string_view term,
                                       uint32_t tf_x16,
                                       std::span<const uint32_t> positions) {
  if (term.empty() || tf_x16 == 0) {
    return;
  }
  auto& vec = term_postings_[std::string(term)];
  PendingPosting p;
  p.doc_id = doc_id;
  p.tf_x16 = tf_x16;
  p.positions.assign(positions.begin(), positions.end());
  vec.push_back(std::move(p));
}

void Bm25SegmentBuilder::AddDocument(std::string_view logical_pk,
                                     const text_query::TokenizedDocument& doc,
                                     uint64_t insert_ts, uint64_t delete_ts) {
  // Stamp `delete_ts = insert_ts` on any prior live version of this PK so
  // multi-version snapshots remain exact.
  if (auto it = live_pk_to_doc_id_.find(logical_pk);
      it != live_pk_to_doc_id_.end()) {
    const uint32_t old_id = it->second;
    if (doc_mvcc_[old_id].delete_ts == std::numeric_limits<uint64_t>::max()) {
      doc_mvcc_[old_id].delete_ts = insert_ts;
    }
    live_pk_to_doc_id_.erase(it);
  }

  if (doc.is_all_null) {
    return;
  }

  const uint32_t doc_id = AddRawDocSlot(logical_pk, doc.weighted_doc_len,
                                        Bm25DocMvcc{insert_ts, delete_ts});

  for (const auto& [term, posting] : doc.postings) {
    const uint32_t tf_x16 = EncodeTfX16(posting.weighted_tf);
    auto& list = term_postings_[term];
    list.push_back(PendingPosting{
        .doc_id = doc_id,
        .tf_x16 = tf_x16,
        .positions = posting.positions,
    });
  }
}

Bm25Segment Bm25SegmentBuilder::Build() {
  Bm25Segment seg;
  seg.tokenizer_ = tokenizer_;
  seg.k1_ = k1_;
  seg.b_ = b_;
  seg.field_weights_ = std::move(field_weights_);
  seg.index_mode_ = index_mode_;
  seg.gram_size_ = gram_size_;
  seg.cjk_bigram_ = cjk_bigram_;
  seg.doc_lens_ = std::move(doc_lens_);
  seg.doc_mvcc_ = std::move(doc_mvcc_);
  seg.pk_keys_ = std::move(pk_keys_);

  // Count strictly live (`delete_ts == UINT64_MAX`) documents for baseline
  // corpus statistics.
  seg.live_docs_ = 0;
  seg.deleted_docs_ = 0;
  seg.total_weighted_len_ = 0.0;
  for (size_t i = 0; i < seg.doc_mvcc_.size(); ++i) {
    if (seg.doc_mvcc_[i].delete_ts == std::numeric_limits<uint64_t>::max()) {
      ++seg.live_docs_;
      seg.total_weighted_len_ += static_cast<double>(seg.doc_lens_[i]);
    } else {
      ++seg.deleted_docs_;
    }
  }

  // Sort unique terms lexicographically so `FindTerm()` runs in O(log V) via
  // binary search with zero hash-table overhead.
  std::vector<std::string> sorted_terms;
  sorted_terms.reserve(term_postings_.size());
  for (const auto& [term, list] : term_postings_) {
    if (!list.empty()) {
      sorted_terms.push_back(term);
    }
  }
  std::sort(sorted_terms.begin(), sorted_terms.end());

  seg.terms_.reserve(sorted_terms.size());

  for (std::string& term : sorted_terms) {
    auto& postings = term_postings_.at(term);
    std::sort(postings.begin(), postings.end(),
              [](const PendingPosting& a, const PendingPosting& b) noexcept {
                return a.doc_id < b.doc_id;
              });

    Bm25TermEntry entry;
    entry.term = std::move(term);
    entry.first_block = static_cast<uint32_t>(seg.blocks_.size());
    entry.doc_freq = 0;
    entry.max_tf = 0.0f;
    entry.min_dl = std::numeric_limits<float>::max();

    for (size_t start = 0; start < postings.size(); start += kBm25BlockDocs) {
      const size_t end = std::min(start + kBm25BlockDocs, postings.size());
      Bm25PostingBlockMeta blk;
      blk.last_doc_id = postings[end - 1u].doc_id;
      blk.doc_count = static_cast<uint16_t>(end - start);
      blk.block_max_tf = 0.0f;
      blk.block_min_dl = std::numeric_limits<float>::max();
      blk.posting_offset = seg.postings_blob_.size();
      const bool store_positions = (index_mode_ == TextIndexMode::BM25);
      blk.pos_offset = store_positions ? seg.positions_blob_.size() : 0u;

      uint32_t prev_doc = 0;
      for (size_t i = start; i < end; ++i) {
        const PendingPosting& p = postings[i];
        const float tf = DecodeTfX16(p.tf_x16);
        const float dl = seg.doc_lens_[p.doc_id];

        if (seg.doc_mvcc_[p.doc_id].delete_ts ==
            std::numeric_limits<uint64_t>::max()) {
          ++entry.doc_freq;
        }
        blk.block_max_tf = std::max(blk.block_max_tf, tf);
        blk.block_min_dl = std::min(blk.block_min_dl, dl);
        entry.max_tf = std::max(entry.max_tf, tf);
        entry.min_dl = std::min(entry.min_dl, dl);

        const uint32_t doc_delta =
            (i == start) ? p.doc_id : (p.doc_id - prev_doc);
        prev_doc = p.doc_id;
        Bm25Segment::AppendVarintU32(&seg.postings_blob_, doc_delta);
        Bm25Segment::AppendVarintU32(&seg.postings_blob_, p.tf_x16);

        // Encode sorted positions separately so non-phrase queries skip them,
        // and omit the position stream entirely in compact `TRIGRAM` mode.
        if (store_positions) {
          Bm25Segment::AppendVarintU32(
              &seg.positions_blob_, static_cast<uint32_t>(p.positions.size()));
          uint32_t prev_p = 0;
          for (size_t j = 0; j < p.positions.size(); ++j) {
            const uint32_t p_delta =
                (j == 0) ? p.positions[j] : (p.positions[j] - prev_p);
            prev_p = p.positions[j];
            Bm25Segment::AppendVarintU32(&seg.positions_blob_, p_delta);
          }
        }
      }

      if (blk.block_min_dl == std::numeric_limits<float>::max()) {
        blk.block_min_dl = 0.0f;
      }
      blk.posting_bytes =
          static_cast<uint32_t>(seg.postings_blob_.size() - blk.posting_offset);
      blk.pos_bytes = store_positions
                          ? static_cast<uint32_t>(seg.positions_blob_.size() -
                                                  blk.pos_offset)
                          : 0u;
      seg.blocks_.push_back(blk);
    }

    if (entry.min_dl == std::numeric_limits<float>::max()) {
      entry.min_dl = 0.0f;
    }
    entry.num_blocks =
        static_cast<uint32_t>(seg.blocks_.size()) - entry.first_block;
    seg.terms_.push_back(std::move(entry));
  }

  seg.RebuildAuxiliaryMaps();
  return seg;
}

// =============================================================================
// Bm25Segment Core Methods & Compaction
// =============================================================================

void Bm25Segment::RebuildAuxiliaryMaps() {
  live_pk_to_doc_id_.clear();
  live_pk_to_doc_id_.reserve(static_cast<size_t>(live_docs_));

  for (uint32_t i = 0; i < doc_mvcc_.size(); ++i) {
    if (doc_mvcc_[i].delete_ts == std::numeric_limits<uint64_t>::max()) {
      live_pk_to_doc_id_[pk_keys_[i]] = i;
    }
  }
}

uint64_t Bm25Segment::EstimatedMemoryBytes() const noexcept {
  uint64_t bytes = sizeof(Bm25Segment);
  bytes += field_weights_.capacity() * sizeof(float);
  bytes += doc_lens_.capacity() * sizeof(float);
  bytes += doc_mvcc_.capacity() * sizeof(Bm25DocMvcc);
  bytes += pk_keys_.capacity() * sizeof(std::string);
  for (const std::string& pk : pk_keys_) {
    bytes += pk.capacity();
  }
  bytes += terms_.capacity() * sizeof(Bm25TermEntry);
  for (const Bm25TermEntry& t : terms_) {
    bytes += t.term.capacity();
  }
  bytes += blocks_.capacity() * sizeof(Bm25PostingBlockMeta);
  bytes += postings_blob_.capacity();
  bytes += positions_blob_.capacity();
  bytes += live_pk_to_doc_id_.bucket_count() * 24u;
  return bytes;
}

const Bm25TermEntry* Bm25Segment::FindTerm(
    std::string_view term) const noexcept {
  auto it = std::lower_bound(
      terms_.begin(), terms_.end(), term,
      [](const Bm25TermEntry& e, std::string_view key) noexcept {
        return std::string_view(e.term) < key;
      });
  if (it != terms_.end() && std::string_view(it->term) == term) {
    return &(*it);
  }
  return nullptr;
}

bool Bm25Segment::DocHasTerm(uint32_t doc_id,
                             const Bm25TermEntry& entry) const noexcept {
  if (entry.num_blocks == 0) {
    return false;
  }
  const auto blk_begin = blocks_.begin() + entry.first_block;
  const auto blk_end = blk_begin + entry.num_blocks;
  auto bit = std::lower_bound(
      blk_begin, blk_end, doc_id,
      [](const Bm25PostingBlockMeta& meta, uint32_t target) noexcept {
        return meta.last_doc_id < target;
      });
  if (bit == blk_end) {
    return false;
  }

  std::vector<uint32_t> docs;
  std::vector<float> tfs;
  if (!DecodePostingBlock(postings_blob_, *bit, &docs, &tfs)) {
    return false;
  }
  return std::binary_search(docs.begin(), docs.end(), doc_id);
}

EffectiveBm25Stats Bm25Segment::ComputeEffectiveStats(
    uint64_t read_ts, uint64_t seg_applied_ts,
    const std::vector<std::string>& unique_positive_terms,
    const ankerl::unordered_dense::set<std::string,
                                       text_query::TransparentTermHash,
                                       std::equal_to<>>& superseded_pks,
    uint64_t extra_live_docs, double extra_weighted_len,
    std::span<const uint64_t> extra_term_dfs) const {
  const size_t num_q = unique_positive_terms.size();
  std::vector<const Bm25TermEntry*> q_entries(num_q, nullptr);
  std::vector<int64_t> eff_dfs(num_q, 0);

  for (size_t i = 0; i < num_q; ++i) {
    q_entries[i] = FindTerm(unique_positive_terms[i]);
    if (q_entries[i] != nullptr) {
      eff_dfs[i] = static_cast<int64_t>(q_entries[i]->doc_freq);
    }
    if (i < extra_term_dfs.size()) {
      eff_dfs[i] += static_cast<int64_t>(extra_term_dfs[i]);
    }
  }

  int64_t eff_n =
      static_cast<int64_t>(live_docs_) + static_cast<int64_t>(extra_live_docs);
  double eff_len = total_weighted_len_ + extra_weighted_len;

  // 1. Adjust for historical MVCC versions AND superseded PKs when querying an
  //    older snapshot (`read_ts < seg_applied_ts`). Checking `superseded_pks`
  //    directly on every visible version guarantees a historical version (not
  //    present in `live_pk_to_doc_id_`) is never double-counted alongside a
  //    `REPEATABLE READ` transaction's uncommitted RYOW override.
  if (read_ts < seg_applied_ts) {
    for (uint32_t id = 0; id < doc_mvcc_.size(); ++id) {
      const Bm25DocMvcc& mvcc = doc_mvcc_[id];
      const bool is_live =
          (mvcc.delete_ts == std::numeric_limits<uint64_t>::max());
      const bool vis_at_read = mvcc.VisibleAt(read_ts);
      const bool is_superseded =
          vis_at_read && superseded_pks.contains(pk_keys_[id]);
      if (is_live && (!vis_at_read || is_superseded)) {
        --eff_n;
        eff_len -= static_cast<double>(doc_lens_[id]);
        for (size_t qi = 0; qi < num_q; ++qi) {
          if (q_entries[qi] != nullptr && DocHasTerm(id, *q_entries[qi])) {
            --eff_dfs[qi];
          }
        }
      } else if (!is_live && vis_at_read && !is_superseded) {
        // Historical version was alive at `read_ts` and NOT superseded by
        // delta/RYOW: add it back!
        ++eff_n;
        eff_len += static_cast<double>(doc_lens_[id]);
        for (size_t qi = 0; qi < num_q; ++qi) {
          if (q_entries[qi] != nullptr && DocHasTerm(id, *q_entries[qi])) {
            ++eff_dfs[qi];
          }
        }
      }
    }
  } else {
    // 2. Fast O(|superseded|) subtraction when `read_ts >= seg_applied_ts`
    //    (every doc visible at `read_ts` in the segment is live in
    //    `live_pk_to_doc_id_`).
    for (const std::string& pk : superseded_pks) {
      const auto it = live_pk_to_doc_id_.find(pk);
      if (it == live_pk_to_doc_id_.end()) {
        continue;
      }
      const uint32_t doc_id = it->second;
      if (!doc_mvcc_[doc_id].VisibleAt(read_ts)) {
        continue;
      }
      --eff_n;
      eff_len -= static_cast<double>(doc_lens_[doc_id]);
      for (size_t qi = 0; qi < num_q; ++qi) {
        if (q_entries[qi] != nullptr && DocHasTerm(doc_id, *q_entries[qi])) {
          --eff_dfs[qi];
        }
      }
    }
  }

  EffectiveBm25Stats out;
  out.live_docs = static_cast<uint64_t>(std::max<int64_t>(1, eff_n));
  out.avgdl = std::max(1.0, eff_len / static_cast<double>(out.live_docs));
  out.term_idfs.resize(num_q);
  for (size_t qi = 0; qi < num_q; ++qi) {
    const uint64_t df =
        static_cast<uint64_t>(std::clamp<int64_t>(eff_dfs[qi], 0, eff_n));
    out.term_idfs[qi] = text_query::ComputeOkapiIdf(out.live_docs, df);
  }
  return out;
}

Result<Bm25Segment> Bm25Segment::Compact(uint64_t safe_gc_ts,
                                         const TextDeltaStore* delta_to_fold,
                                         uint64_t compact_ts) const {
  Bm25SegmentBuilder builder(tokenizer_, k1_, b_, field_weights_, index_mode_,
                             gram_size_, cjk_bigram_);

  // Collect all folded delta versions with `commit_ts <= compact_ts` per PK,
  // sorted chronologically ascending so multi-version lifespans are exact.
  struct FoldedDeltaItem {
    std::string_view pk;
    const TextDeltaVersion* ver = nullptr;
  };
  std::vector<FoldedDeltaItem> folded_items;
  ankerl::unordered_dense::map<std::string_view, uint64_t,
                               text_query::TransparentTermHash, std::equal_to<>>
      earliest_delta_ts_per_pk;

  if (delta_to_fold != nullptr) {
    for (const auto& [pk, chain] : delta_to_fold->chains()) {
      for (const TextDeltaVersion& ver : chain) {
        if (ver.commit_ts <= compact_ts) {
          folded_items.push_back(FoldedDeltaItem{pk, &ver});
          auto [it, inserted] =
              earliest_delta_ts_per_pk.emplace(pk, ver.commit_ts);
          if (!inserted && ver.commit_ts < it->second) {
            it->second = ver.commit_ts;
          }
        }
      }
    }
  }

  // Remap surviving segment documents (`effective_delete_ts > safe_gc_ts`)
  // without re-tokenizing any raw text!
  constexpr uint32_t kDroppedDoc = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> old_to_new(doc_mvcc_.size(), kDroppedDoc);

  for (uint32_t old_id = 0; old_id < doc_mvcc_.size(); ++old_id) {
    Bm25DocMvcc mvcc = doc_mvcc_[old_id];
    if (mvcc.delete_ts == std::numeric_limits<uint64_t>::max()) {
      if (auto it = earliest_delta_ts_per_pk.find(pk_keys_[old_id]);
          it != earliest_delta_ts_per_pk.end()) {
        mvcc.delete_ts = it->second;
      }
    }
    if (mvcc.delete_ts > safe_gc_ts) {
      old_to_new[old_id] =
          builder.AddRawDocSlot(pk_keys_[old_id], doc_lens_[old_id], mvcc);
    }
  }

  // Stream every surviving segment posting directly into `builder`.
  std::vector<uint32_t> blk_docs;
  std::vector<float> blk_tfs;
  std::vector<std::vector<uint32_t>> blk_positions;

  const bool has_positions = (index_mode_ == TextIndexMode::BM25);
  for (const Bm25TermEntry& entry : terms_) {
    for (uint32_t b = 0; b < entry.num_blocks; ++b) {
      const Bm25PostingBlockMeta& meta = blocks_[entry.first_block + b];
      if (!DecodePostingBlock(postings_blob_, meta, &blk_docs, &blk_tfs) ||
          (has_positions &&
           !DecodePositionBlock(positions_blob_, meta, &blk_positions))) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Bm25Segment::Compact corrupt posting block");
      }
      for (size_t i = 0; i < blk_docs.size(); ++i) {
        const uint32_t new_id = old_to_new[blk_docs[i]];
        if (new_id == kDroppedDoc) {
          continue;
        }
        const std::span<const uint32_t> pos_span =
            has_positions ? std::span<const uint32_t>(blk_positions[i])
                          : std::span<const uint32_t>{};
        builder.AddRawPosting(new_id, entry.term, EncodeTfX16(blk_tfs[i]),
                              pos_span);
      }
    }
  }

  // Fold chronological delta versions (`<= compact_ts`) retaining strictly
  // those whose next version / delete timestamp is `> safe_gc_ts`.
  if (!folded_items.empty()) {
    // Group per PK in ascending `commit_ts` order to stamp exact `delete_ts`
    // between adjacent delta versions of the same PK.
    std::stable_sort(folded_items.begin(), folded_items.end(),
                     [](const FoldedDeltaItem& a, const FoldedDeltaItem& b) {
                       if (a.pk != b.pk) {
                         return a.pk < b.pk;
                       }
                       return a.ver->commit_ts < b.ver->commit_ts;
                     });

    for (size_t i = 0; i < folded_items.size(); ++i) {
      const FoldedDeltaItem& cur = folded_items[i];
      if (cur.ver->is_delete || cur.ver->doc.is_all_null) {
        continue;
      }
      const uint64_t next_del_ts =
          (i + 1u < folded_items.size() && folded_items[i + 1u].pk == cur.pk)
              ? folded_items[i + 1u].ver->commit_ts
              : std::numeric_limits<uint64_t>::max();
      if (next_del_ts <= safe_gc_ts) {
        continue;
      }
      const uint32_t new_id =
          builder.AddRawDocSlot(cur.pk, cur.ver->doc.weighted_doc_len,
                                Bm25DocMvcc{cur.ver->commit_ts, next_del_ts});
      for (const auto& [term, posting] : cur.ver->doc.postings) {
        builder.AddRawPosting(new_id, term, EncodeTfX16(posting.weighted_tf),
                              posting.positions);
      }
    }
  }

  return builder.Build();
}

Result<Bm25Segment> Bm25Segment::FromDeserialized(
    TextTokenizerKind tokenizer, float k1, float b,
    std::vector<float> field_weights, uint64_t live_docs,
    double total_weighted_len, std::vector<float> doc_lens,
    std::vector<Bm25DocMvcc> doc_mvcc, std::vector<std::string> pk_keys,
    std::vector<Bm25TermEntry> terms, std::vector<Bm25PostingBlockMeta> blocks,
    std::vector<uint8_t> postings_blob, std::vector<uint8_t> positions_blob,
    TextIndexMode index_mode, uint8_t gram_size, bool cjk_bigram) {
  const size_t n = doc_mvcc.size();
  if (field_weights.empty() || field_weights.size() > 8u ||
      !std::isfinite(k1) || k1 < 0.0f || k1 > 10.0f || !std::isfinite(b) ||
      b < 0.0f || b > 1.0f || doc_lens.size() != n || pk_keys.size() != n ||
      !std::isfinite(total_weighted_len) || total_weighted_len < 0.0 ||
      (index_mode == TextIndexMode::TRIGRAM &&
       ((gram_size != 2u && gram_size != 3u) ||
        (gram_size == 2u && cjk_bigram)))) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Bm25Segment::FromDeserialized invalid metadata");
  }

  for (float w : field_weights) {
    if (!std::isfinite(w) || !(w > 0.0f)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Bm25Segment::FromDeserialized invalid field weight");
    }
  }
  for (float dl : doc_lens) {
    if (!std::isfinite(dl) || dl < 0.0f) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Bm25Segment::FromDeserialized invalid doc_len");
    }
  }

  // Verify lexicographic term ordering and block bounds.
  for (size_t i = 0; i < terms.size(); ++i) {
    if (i > 0 && !(terms[i - 1u].term < terms[i].term)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Bm25Segment::FromDeserialized unsorted terms");
    }
    const Bm25TermEntry& t = terms[i];
    if (static_cast<size_t>(t.first_block) + t.num_blocks > blocks.size() ||
        !std::isfinite(t.max_tf) || t.max_tf < 0.0f ||
        !std::isfinite(t.min_dl) || t.min_dl < 0.0f) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Bm25Segment::FromDeserialized invalid term entry");
    }
  }

  for (const Bm25PostingBlockMeta& blk : blocks) {
    if (blk.doc_count == 0 || blk.doc_count > kBm25BlockDocs ||
        (n > 0 && blk.last_doc_id >= n) || !std::isfinite(blk.block_max_tf) ||
        blk.block_max_tf < 0.0f || !std::isfinite(blk.block_min_dl) ||
        blk.block_min_dl < 0.0f ||
        blk.posting_offset + blk.posting_bytes > postings_blob.size() ||
        blk.pos_offset + blk.pos_bytes > positions_blob.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Bm25Segment::FromDeserialized invalid block meta");
    }
  }

  Bm25Segment seg;
  seg.tokenizer_ = tokenizer;
  seg.k1_ = k1;
  seg.b_ = b;
  seg.field_weights_ = std::move(field_weights);
  seg.index_mode_ = index_mode;
  seg.gram_size_ = gram_size;
  seg.cjk_bigram_ = cjk_bigram;
  seg.doc_lens_ = std::move(doc_lens);
  seg.doc_mvcc_ = std::move(doc_mvcc);
  seg.pk_keys_ = std::move(pk_keys);
  seg.terms_ = std::move(terms);
  seg.blocks_ = std::move(blocks);
  seg.postings_blob_ = std::move(postings_blob);
  seg.positions_blob_ = std::move(positions_blob);

  uint64_t actual_live = 0;
  uint64_t actual_deleted = 0;
  for (const Bm25DocMvcc& mvcc : seg.doc_mvcc_) {
    if (mvcc.delete_ts == std::numeric_limits<uint64_t>::max()) {
      ++actual_live;
    } else {
      ++actual_deleted;
    }
  }
  if (actual_live != live_docs) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Bm25Segment::FromDeserialized live_docs mismatch");
  }
  seg.live_docs_ = actual_live;
  seg.deleted_docs_ = actual_deleted;
  seg.total_weighted_len_ = total_weighted_len;
  seg.RebuildAuxiliaryMaps();
  return seg;
}

}  // namespace rocksql
