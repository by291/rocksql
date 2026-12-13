// =============================================================================
// text_index/bm25_segment.cpp — Immutable Block-Compressed BM25F Segment & WAND
// =============================================================================

#include "text_index/bm25_segment.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "text_index/text_delta_store.hpp"

namespace rocksql {
namespace {

constexpr uint32_t kInvalidCursorIdx = std::numeric_limits<uint32_t>::max();

[[nodiscard]] uint32_t EncodeTfX16(float weighted_tf) noexcept {
  const double scaled = std::round(static_cast<double>(weighted_tf) *
                                   static_cast<double>(kBm25TfScale));
  if (!(scaled >= 1.0)) {
    return 1u;
  }
  constexpr double kMaxEncoded = 1e9;
  return static_cast<uint32_t>(std::min(scaled, kMaxEncoded));
}

[[nodiscard]] float DecodeTfX16(uint32_t tf_x16) noexcept {
  return static_cast<float>(tf_x16) / kBm25TfScale;
}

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

}  // namespace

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

// =============================================================================
// Bm25SearchCursor — Block-Max WAND & Unordered Filter Streaming
// =============================================================================

void Bm25SearchCursor::TermPostingCursor::Init(const Bm25Segment* s,
                                               const Bm25TermEntry* e,
                                               double term_idf, double avgdl,
                                               double k1, double b) {
  seg = s;
  entry = e;
  idf = term_idf;
  block_idx = e->first_block;
  block_end = e->first_block + e->num_blocks;
  block_decoded = false;
  pos_decoded = false;
  in_block_idx = 0;
  cur_doc = kExhaustedDoc;
  cur_tf = 0.0f;
  term_ub = text_query::ComputeOkapiTermScore(e->max_tf, e->min_dl, avgdl, idf,
                                              k1, b);
}

void Bm25SearchCursor::TermPostingCursor::DecodeCurrentBlock(
    uint64_t* blocks_visited) {
  if (block_decoded || block_idx >= block_end) {
    return;
  }
  const Bm25PostingBlockMeta& meta = seg->blocks_[block_idx];
  if (!DecodePostingBlock(seg->postings_blob_, meta, &doc_ids, &tfs) ||
      doc_ids.empty()) {
    cur_doc = kExhaustedDoc;
    block_idx = block_end;
    return;
  }
  block_decoded = true;
  pos_decoded = false;
  in_block_idx = 0;
  cur_doc = doc_ids[0];
  cur_tf = tfs[0];
  ++(*blocks_visited);
}

void Bm25SearchCursor::TermPostingCursor::AdvanceTo(uint32_t target_doc,
                                                    uint64_t* blocks_visited,
                                                    uint64_t* blocks_skipped) {
  if (block_idx >= block_end || target_doc == kExhaustedDoc) {
    cur_doc = kExhaustedDoc;
    block_idx = block_end;
    return;
  }

  // If `target_doc` lies beyond the current block's `last_doc_id`, jump over
  // whole blocks using only block headers (zero decoding of skipped blocks!).
  if (target_doc > seg->blocks_[block_idx].last_doc_id) {
    const uint32_t start_blk = block_idx;
    const auto begin_it = seg->blocks_.begin() + block_idx;
    const auto end_it = seg->blocks_.begin() + block_end;
    auto it = std::lower_bound(
        begin_it, end_it, target_doc,
        [](const Bm25PostingBlockMeta& meta, uint32_t target) noexcept {
          return meta.last_doc_id < target;
        });
    if (it == end_it) {
      *blocks_skipped += (block_end - start_blk) - (block_decoded ? 1u : 0u);
      block_idx = block_end;
      cur_doc = kExhaustedDoc;
      block_decoded = false;
      pos_decoded = false;
      return;
    }
    const uint32_t next_blk = static_cast<uint32_t>(it - seg->blocks_.begin());
    const uint32_t jumped = next_blk - start_blk;
    if (jumped > (block_decoded ? 1u : 0u)) {
      *blocks_skipped += jumped - (block_decoded ? 1u : 0u);
    }
    block_idx = next_blk;
    block_decoded = false;
    pos_decoded = false;
  }

  if (!block_decoded) {
    DecodeCurrentBlock(blocks_visited);
    if (cur_doc == kExhaustedDoc) {
      return;
    }
  }

  if (cur_doc >= target_doc) {
    return;
  }

  auto it = std::lower_bound(doc_ids.begin() + in_block_idx, doc_ids.end(),
                             target_doc);
  if (it == doc_ids.end()) {
    ++block_idx;
    block_decoded = false;
    pos_decoded = false;
    if (block_idx >= block_end) {
      cur_doc = kExhaustedDoc;
    } else {
      DecodeCurrentBlock(blocks_visited);
    }
    return;
  }

  in_block_idx = static_cast<uint32_t>(it - doc_ids.begin());
  cur_doc = doc_ids[in_block_idx];
  cur_tf = tfs[in_block_idx];
}

std::span<const uint32_t>
Bm25SearchCursor::TermPostingCursor::CurrentPositions() {
  if (!block_decoded || block_idx >= block_end ||
      in_block_idx >= doc_ids.size()) {
    return {};
  }
  if (!pos_decoded) {
    const Bm25PostingBlockMeta& meta = seg->blocks_[block_idx];
    if (!DecodePositionBlock(seg->positions_blob_, meta, &positions)) {
      return {};
    }
    pos_decoded = true;
  }
  if (in_block_idx >= positions.size()) {
    return {};
  }
  return positions[in_block_idx];
}

uint32_t Bm25SearchCursor::TermPostingCursor::CurrentBlockLastDoc()
    const noexcept {
  if (block_idx >= block_end) {
    return kExhaustedDoc;
  }
  return seg->blocks_[block_idx].last_doc_id;
}

double Bm25SearchCursor::TermPostingCursor::CurrentBlockUpperBound(
    double avgdl, double k1, double b) const noexcept {
  if (block_idx >= block_end) {
    return 0.0;
  }
  const Bm25PostingBlockMeta& meta = seg->blocks_[block_idx];
  return text_query::ComputeOkapiTermScore(meta.block_max_tf, meta.block_min_dl,
                                           avgdl, idf, k1, b);
}

Status Bm25SearchCursor::Init(const Bm25Segment* segment,
                              const text_query::ParsedBm25Query* query,
                              const EffectiveBm25Stats* stats, uint64_t read_ts,
                              bool ordered_by_score) {
  if (segment == nullptr || query == nullptr || stats == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Bm25SearchCursor::Init null argument");
  }
  if (stats->term_idfs.size() != query->unique_positive_terms.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Bm25SearchCursor::Init term_idfs size mismatch");
  }

  seg_ = segment;
  query_ = query;
  stats_ = stats;
  read_ts_ = read_ts;
  ordered_by_score_ = ordered_by_score;
  min_score_threshold_ = 0.0;
  blocks_visited_ = 0;
  blocks_skipped_ = 0;
  docs_scored_ = 0;
  pos_cursors_.clear();
  pos_cursor_map_.clear();
  neg_cursors_.clear();
  neg_cursor_map_.clear();
  order_.clear();
  done_ = false;

  if (!query_->has_positive_clause || seg_->num_docs() == 0) {
    done_ = true;
    return Status::Ok();
  }

  // Instantiate one posting cursor per present deduplicated positive term.
  pos_cursors_.reserve(query_->unique_positive_terms.size());
  for (size_t i = 0; i < query_->unique_positive_terms.size(); ++i) {
    const std::string& term = query_->unique_positive_terms[i];
    const Bm25TermEntry* entry = seg_->FindTerm(term);
    if (entry == nullptr || entry->num_blocks == 0) {
      pos_cursor_map_.emplace(term, kInvalidCursorIdx);
      continue;
    }
    const uint32_t cidx = static_cast<uint32_t>(pos_cursors_.size());
    pos_cursors_.emplace_back();
    pos_cursors_.back().Init(seg_, entry, stats_->term_idfs[i], stats_->avgdl,
                             seg_->k1(), seg_->b());
    pos_cursors_.back().DecodeCurrentBlock(&blocks_visited_);
    pos_cursor_map_.emplace(term, cidx);
    if (pos_cursors_.back().cur_doc != TermPostingCursor::kExhaustedDoc) {
      order_.push_back(cidx);
    }
  }

  // Short-circuit immediately if any REQUIRED term or phrase term is missing
  // from the segment!
  for (const auto& tc : query_->terms) {
    if (tc.required && !tc.negated) {
      const auto it = pos_cursor_map_.find(tc.term);
      if (it == pos_cursor_map_.end() || it->second == kInvalidCursorIdx) {
        done_ = true;
        return Status::Ok();
      }
    }
  }
  for (const auto& pc : query_->phrases) {
    if (pc.required && !pc.negated) {
      for (const std::string& t : pc.terms) {
        const auto it = pos_cursor_map_.find(t);
        if (it == pos_cursor_map_.end() || it->second == kInvalidCursorIdx) {
          done_ = true;
          return Status::Ok();
        }
      }
    }
  }

  if (order_.empty()) {
    done_ = true;
    return Status::Ok();
  }

  // Prepare lazy auxiliary cursors for negated terms / phrase terms (never
  // decoded unless a candidate doc passes positive matching!).
  auto register_neg_term = [&](std::string_view term) {
    if (neg_cursor_map_.contains(term)) {
      return;
    }
    const Bm25TermEntry* entry = seg_->FindTerm(term);
    if (entry == nullptr || entry->num_blocks == 0) {
      neg_cursor_map_.emplace(term, kInvalidCursorIdx);
      return;
    }
    const uint32_t nidx = static_cast<uint32_t>(neg_cursors_.size());
    neg_cursors_.emplace_back();
    neg_cursors_.back().Init(seg_, entry, /*term_idf=*/0.0, stats_->avgdl,
                             seg_->k1(), seg_->b());
    neg_cursor_map_.emplace(term, nidx);
  };

  for (const auto& tc : query_->terms) {
    if (tc.negated) {
      register_neg_term(tc.term);
    }
  }
  for (const auto& pc : query_->phrases) {
    if (pc.negated) {
      for (const std::string& t : pc.terms) {
        register_neg_term(t);
      }
    }
  }

  return Status::Ok();
}

bool Bm25SearchCursor::VerifyMatchedDocClauses(uint32_t doc_id) {
  auto pos_aligned = [&](std::string_view term) -> TermPostingCursor* {
    const auto it = pos_cursor_map_.find(term);
    if (it == pos_cursor_map_.end() || it->second == kInvalidCursorIdx) {
      return nullptr;
    }
    TermPostingCursor& c = pos_cursors_[it->second];
    return (c.cur_doc == doc_id) ? &c : nullptr;
  };

  auto neg_aligned = [&](std::string_view term) -> TermPostingCursor* {
    const auto it = neg_cursor_map_.find(term);
    if (it == neg_cursor_map_.end() || it->second == kInvalidCursorIdx) {
      return nullptr;
    }
    TermPostingCursor& c = neg_cursors_[it->second];
    c.AdvanceTo(doc_id, &blocks_visited_, &blocks_skipped_);
    return (c.cur_doc == doc_id) ? &c : nullptr;
  };

  bool has_any_required = false;
  bool matched_any_optional = false;

  for (const auto& tc : query_->terms) {
    if (tc.negated) {
      if (neg_aligned(tc.term) != nullptr) {
        return false;
      }
      continue;
    }
    const bool present = (pos_aligned(tc.term) != nullptr);
    if (tc.required) {
      has_any_required = true;
      if (!present) {
        return false;
      }
    } else if (present) {
      matched_any_optional = true;
    }
  }

  for (const auto& pc : query_->phrases) {
    if (pc.negated) {
      // Check negated phrase only if every term is present on `doc_id`.
      bool all_present = true;
      for (const std::string& t : pc.terms) {
        if (neg_aligned(t) == nullptr) {
          all_present = false;
          break;
        }
      }
      if (all_present) {
        const bool matched = text_query::PhrasePositionsMatch(
            pc, [&](const std::string& t) -> std::span<const uint32_t> {
              TermPostingCursor* c = neg_aligned(t);
              return (c != nullptr) ? c->CurrentPositions()
                                    : std::span<const uint32_t>{};
            });
        if (matched) {
          return false;
        }
      }
      continue;
    }

    bool all_present = true;
    for (const std::string& t : pc.terms) {
      if (pos_aligned(t) == nullptr) {
        all_present = false;
        break;
      }
    }
    const bool matched =
        all_present &&
        text_query::PhrasePositionsMatch(
            pc, [&](const std::string& t) -> std::span<const uint32_t> {
              TermPostingCursor* c = pos_aligned(t);
              return (c != nullptr) ? c->CurrentPositions()
                                    : std::span<const uint32_t>{};
            });
    if (pc.required) {
      has_any_required = true;
      if (!matched) {
        return false;
      }
    } else if (matched) {
      matched_any_optional = true;
    }
  }

  return has_any_required || matched_any_optional;
}

double Bm25SearchCursor::ScoreAlignedDoc(uint32_t doc_id) {
  const double dl = static_cast<double>(seg_->DocWeightedLen(doc_id));
  const double avgdl = stats_->avgdl;
  const double k1 = seg_->k1();
  const double b = seg_->b();
  double score = 0.0;

  for (uint32_t cidx : order_) {
    const TermPostingCursor& c = pos_cursors_[cidx];
    if (c.cur_doc == doc_id) {
      score +=
          text_query::ComputeOkapiTermScore(c.cur_tf, dl, avgdl, c.idf, k1, b);
    }
  }
  ++docs_scored_;
  return score;
}

bool Bm25SearchCursor::NextOrderedCandidate(Bm25Candidate* out) {
  const double avgdl = stats_->avgdl;
  const double k1 = seg_->k1();
  const double b = seg_->b();

  while (!order_.empty()) {
    // Sort active positive cursors by ascending `cur_doc` and prune exhausted.
    std::sort(order_.begin(), order_.end(), [&](uint32_t a, uint32_t b_idx) {
      return pos_cursors_[a].cur_doc < pos_cursors_[b_idx].cur_doc;
    });
    while (!order_.empty() && pos_cursors_[order_.back()].cur_doc ==
                                  TermPostingCursor::kExhaustedDoc) {
      order_.pop_back();
    }
    if (order_.empty()) {
      done_ = true;
      return false;
    }

    // Step 1: Find WAND pivot using global `term_ub` (skipping strictly `<
    // min_score_threshold_` to preserve deterministic equal-score ties!).
    double ub_sum = 0.0;
    size_t pivot_pos = order_.size();
    for (size_t i = 0; i < order_.size(); ++i) {
      ub_sum += pos_cursors_[order_[i]].term_ub;
      if (ub_sum >= min_score_threshold_) {
        pivot_pos = i;
        break;
      }
    }
    if (pivot_pos == order_.size()) {
      // Remaining active terms combined cannot reach `min_score_threshold_`.
      done_ = true;
      return false;
    }

    const uint32_t pivot_doc = pos_cursors_[order_[pivot_pos]].cur_doc;
    while (pivot_pos + 1u < order_.size() &&
           pos_cursors_[order_[pivot_pos + 1u]].cur_doc == pivot_doc) {
      ++pivot_pos;
    }

    // Step 2: Block-Max WAND refinement (tighter per-block upper bound!).
    if (min_score_threshold_ > 0.0) {
      double block_ub_sum = 0.0;
      uint32_t min_blk_end = TermPostingCursor::kExhaustedDoc;

      for (size_t i = 0; i <= pivot_pos; ++i) {
        const TermPostingCursor& c = pos_cursors_[order_[i]];
        // Find block covering `pivot_doc` via header binary search (zero
        // decoding!).
        const auto blk_begin = seg_->blocks_.begin() + c.block_idx;
        const auto blk_end = seg_->blocks_.begin() + c.block_end;
        auto bit = std::lower_bound(
            blk_begin, blk_end, pivot_doc,
            [](const Bm25PostingBlockMeta& meta, uint32_t target) noexcept {
              return meta.last_doc_id < target;
            });
        if (bit != blk_end) {
          block_ub_sum += text_query::ComputeOkapiTermScore(
              bit->block_max_tf, bit->block_min_dl, avgdl, c.idf, k1, b);
          min_blk_end = std::min(min_blk_end, bit->last_doc_id);
        }
      }

      // Include any higher cursor whose current block might start before
      // `min_blk_end`, capping skip target cleanly at `next_doc - 1`.
      if (pivot_pos + 1u < order_.size()) {
        const uint32_t next_doc = pos_cursors_[order_[pivot_pos + 1u]].cur_doc;
        if (next_doc > pivot_doc && next_doc - 1u < min_blk_end) {
          min_blk_end = next_doc - 1u;
        }
      }

      if (block_ub_sum < min_score_threshold_) {
        const uint32_t skip_target =
            (min_blk_end < TermPostingCursor::kExhaustedDoc)
                ? (min_blk_end + 1u)
                : TermPostingCursor::kExhaustedDoc;
        // Advance the cursor in `0..pivot_pos` with the highest `term_ub`
        // (most selective skip) strictly past `min_blk_end`.
        size_t best_i = 0;
        for (size_t i = 1u; i <= pivot_pos; ++i) {
          if (pos_cursors_[order_[i]].term_ub >
              pos_cursors_[order_[best_i]].term_ub) {
            best_i = i;
          }
        }
        pos_cursors_[order_[best_i]].AdvanceTo(skip_target, &blocks_visited_,
                                               &blocks_skipped_);
        continue;
      }
    }

    // Step 3: Align all cursors in `0..pivot_pos` onto `pivot_doc`.
    if (pos_cursors_[order_[0]].cur_doc < pivot_doc) {
      // Pick the lagging cursor with highest `term_ub` (rarest term) to jump
      // directly to `pivot_doc`.
      size_t lag_i = 0;
      for (size_t i = 1u; i <= pivot_pos; ++i) {
        if (pos_cursors_[order_[i]].cur_doc < pivot_doc &&
            pos_cursors_[order_[i]].term_ub >
                pos_cursors_[order_[lag_i]].term_ub) {
          lag_i = i;
        }
      }
      pos_cursors_[order_[lag_i]].AdvanceTo(pivot_doc, &blocks_visited_,
                                            &blocks_skipped_);
      continue;
    }

    // All cursors in `0..pivot_pos` sit at `pivot_doc`!
    bool emit = false;
    double score = 0.0;
    if (seg_->DocMvcc(pivot_doc).VisibleAt(read_ts_) &&
        VerifyMatchedDocClauses(pivot_doc)) {
      score = ScoreAlignedDoc(pivot_doc);
      if (score >= min_score_threshold_) {
        emit = true;
      }
    }

    // Advance every cursor currently positioned on `pivot_doc`.
    const uint32_t next_target = (pivot_doc < TermPostingCursor::kExhaustedDoc)
                                     ? (pivot_doc + 1u)
                                     : TermPostingCursor::kExhaustedDoc;
    for (size_t i = 0; i <= pivot_pos; ++i) {
      if (pos_cursors_[order_[i]].cur_doc == pivot_doc) {
        pos_cursors_[order_[i]].AdvanceTo(next_target, &blocks_visited_,
                                          &blocks_skipped_);
      }
    }

    if (emit) {
      *out = Bm25Candidate{
          .doc_id = pivot_doc,
          .score = score,
          .logical_pk = seg_->DocPk(pivot_doc),
      };
      return true;
    }
  }

  done_ = true;
  return false;
}

bool Bm25SearchCursor::NextUnorderedCandidate(Bm25Candidate* out) {
  // Fast Leapfrog intersection path when every positive clause in `query_` is
  // required (e.g., `+foo +bar`), allowing cursors to gallop directly to
  // `max_doc` instead of visiting the union of all posting lists.
  bool all_positive_required = !order_.empty();
  if (all_positive_required) {
    for (const auto& tc : query_->terms) {
      if (!tc.negated && !tc.required) {
        all_positive_required = false;
        break;
      }
    }
  }
  if (all_positive_required) {
    for (const auto& pc : query_->phrases) {
      if (!pc.negated && !pc.required) {
        all_positive_required = false;
        break;
      }
    }
  }

  if (all_positive_required) {
    while (!order_.empty()) {
      uint32_t max_doc = 0;
      uint32_t min_doc = TermPostingCursor::kExhaustedDoc;
      for (uint32_t cidx : order_) {
        const uint32_t d = pos_cursors_[cidx].cur_doc;
        if (d == TermPostingCursor::kExhaustedDoc) {
          order_.clear();
          done_ = true;
          return false;
        }
        min_doc = std::min(min_doc, d);
        max_doc = std::max(max_doc, d);
      }

      if (min_doc < max_doc) {
        for (uint32_t cidx : order_) {
          if (pos_cursors_[cidx].cur_doc < max_doc) {
            pos_cursors_[cidx].AdvanceTo(max_doc, &blocks_visited_,
                                         &blocks_skipped_);
          }
        }
        continue;
      }

      const bool matched = seg_->DocMvcc(max_doc).VisibleAt(read_ts_) &&
                           VerifyMatchedDocClauses(max_doc);
      const uint32_t next_target = (max_doc < TermPostingCursor::kExhaustedDoc)
                                       ? (max_doc + 1u)
                                       : TermPostingCursor::kExhaustedDoc;
      for (uint32_t cidx : order_) {
        pos_cursors_[cidx].AdvanceTo(next_target, &blocks_visited_,
                                     &blocks_skipped_);
      }

      if (matched) {
        *out = Bm25Candidate{
            .doc_id = max_doc,
            .score = 0.0,
            .logical_pk = seg_->DocPk(max_doc),
        };
        return true;
      }
    }
    done_ = true;
    return false;
  }

  while (!order_.empty()) {
    uint32_t min_doc = TermPostingCursor::kExhaustedDoc;
    for (uint32_t cidx : order_) {
      min_doc = std::min(min_doc, pos_cursors_[cidx].cur_doc);
    }
    if (min_doc == TermPostingCursor::kExhaustedDoc) {
      order_.clear();
      done_ = true;
      return false;
    }

    const bool matched = seg_->DocMvcc(min_doc).VisibleAt(read_ts_) &&
                         VerifyMatchedDocClauses(min_doc);

    const uint32_t next_target = (min_doc < TermPostingCursor::kExhaustedDoc)
                                     ? (min_doc + 1u)
                                     : TermPostingCursor::kExhaustedDoc;
    for (uint32_t cidx : order_) {
      if (pos_cursors_[cidx].cur_doc == min_doc) {
        pos_cursors_[cidx].AdvanceTo(next_target, &blocks_visited_,
                                     &blocks_skipped_);
      }
    }

    if (matched) {
      *out = Bm25Candidate{
          .doc_id = min_doc,
          .score = 0.0,
          .logical_pk = seg_->DocPk(min_doc),
      };
      return true;
    }
  }

  done_ = true;
  return false;
}

bool Bm25SearchCursor::NextBatch(size_t batch_size,
                                 std::vector<Bm25Candidate>* out) {
  out->clear();
  if (done_ || batch_size == 0) {
    return false;
  }

  out->reserve(batch_size);
  Bm25Candidate cand;
  while (out->size() < batch_size) {
    const bool ok = ordered_by_score_ ? NextOrderedCandidate(&cand)
                                      : NextUnorderedCandidate(&cand);
    if (!ok) {
      break;
    }
    out->push_back(cand);
  }
  return !out->empty();
}

// =============================================================================
// TrigramDnfCursor — Rarest-First Leapfrog / Galloping DNF Intersection
// =============================================================================

void TrigramDnfCursor::PostingCursor::Init(const Bm25Segment* s,
                                           const Bm25TermEntry* e) {
  seg = s;
  entry = e;
  block_idx = e->first_block;
  block_end = e->first_block + e->num_blocks;
  block_decoded = false;
  in_block_idx = 0;
  cur_doc = kExhaustedDoc;

  if (block_idx < block_end) {
    uint64_t dummy_visited = 0;
    DecodeCurrentBlock(&dummy_visited);
    if (!doc_ids.empty()) {
      cur_doc = doc_ids[0];
    }
  }
}

void TrigramDnfCursor::PostingCursor::DecodeCurrentBlock(
    uint64_t* blocks_visited) {
  if (block_decoded || block_idx >= block_end) {
    return;
  }
  const Bm25PostingBlockMeta& meta = seg->blocks_[block_idx];
  if (!DecodePostingBlock(seg->postings_blob_, meta, &doc_ids, &tfs)) {
    doc_ids.clear();
    tfs.clear();
    cur_doc = kExhaustedDoc;
    block_idx = block_end;
    return;
  }
  block_decoded = true;
  in_block_idx = 0;
  ++(*blocks_visited);
}

void TrigramDnfCursor::PostingCursor::AdvanceTo(uint32_t target_doc,
                                                uint64_t* blocks_visited,
                                                uint64_t* blocks_skipped) {
  if (block_idx >= block_end || target_doc == kExhaustedDoc) {
    cur_doc = kExhaustedDoc;
    block_idx = block_end;
    return;
  }
  if (cur_doc != kExhaustedDoc && cur_doc >= target_doc) {
    return;
  }

  // Binary-search over 128-doc block headers so frequent grams jump directly
  // past non-overlapping blocks in O(log B) without decoding skipped payloads.
  if (target_doc > seg->blocks_[block_idx].last_doc_id) {
    const uint32_t start_blk = block_idx;
    const auto begin_it = seg->blocks_.begin() + block_idx;
    const auto end_it = seg->blocks_.begin() + block_end;
    auto it = std::lower_bound(
        begin_it, end_it, target_doc,
        [](const Bm25PostingBlockMeta& meta, uint32_t target) noexcept {
          return meta.last_doc_id < target;
        });
    if (it == end_it) {
      *blocks_skipped += (block_end - start_blk) - (block_decoded ? 1u : 0u);
      block_idx = block_end;
      cur_doc = kExhaustedDoc;
      block_decoded = false;
      return;
    }
    const uint32_t next_blk = static_cast<uint32_t>(it - seg->blocks_.begin());
    const uint32_t jumped = next_blk - start_blk;
    if (jumped > (block_decoded ? 1u : 0u)) {
      *blocks_skipped += jumped - (block_decoded ? 1u : 0u);
    }
    block_idx = next_blk;
    block_decoded = false;
  }

  if (!block_decoded) {
    DecodeCurrentBlock(blocks_visited);
    if (doc_ids.empty()) {
      cur_doc = kExhaustedDoc;
      return;
    }
  }

  auto it = std::lower_bound(
      doc_ids.begin() + static_cast<std::ptrdiff_t>(in_block_idx),
      doc_ids.end(), target_doc);
  if (it != doc_ids.end()) {
    in_block_idx = static_cast<uint32_t>(it - doc_ids.begin());
    cur_doc = *it;
    return;
  }

  ++block_idx;
  block_decoded = false;
  if (block_idx < block_end) {
    DecodeCurrentBlock(blocks_visited);
    cur_doc = doc_ids.empty() ? kExhaustedDoc : doc_ids[0];
  } else {
    cur_doc = kExhaustedDoc;
  }
}

void TrigramDnfCursor::BranchState::AdvanceToNextMatch(
    const Bm25Segment* seg, uint64_t read_ts, uint32_t min_target_doc,
    uint64_t* blocks_visited, uint64_t* blocks_skipped) {
  if (exhausted || cursors.empty()) {
    cur_doc = PostingCursor::kExhaustedDoc;
    exhausted = true;
    return;
  }

  cursors[0].AdvanceTo(min_target_doc, blocks_visited, blocks_skipped);
  while (cursors[0].cur_doc != PostingCursor::kExhaustedDoc) {
    uint32_t target = cursors[0].cur_doc;
    bool aligned = true;

    for (size_t i = 1u; i < cursors.size(); ++i) {
      cursors[i].AdvanceTo(target, blocks_visited, blocks_skipped);
      if (cursors[i].cur_doc == PostingCursor::kExhaustedDoc) {
        cur_doc = PostingCursor::kExhaustedDoc;
        exhausted = true;
        return;
      }
      if (cursors[i].cur_doc > target) {
        target = cursors[i].cur_doc;
        cursors[0].AdvanceTo(target, blocks_visited, blocks_skipped);
        aligned = false;
        break;
      }
    }

    if (!aligned) {
      continue;
    }

    if (seg->DocMvcc(target).VisibleAt(read_ts)) {
      cur_doc = target;
      exhausted = false;
      return;
    }

    if (target == PostingCursor::kExhaustedDoc) {
      break;
    }
    cursors[0].AdvanceTo(target + 1u, blocks_visited, blocks_skipped);
  }

  cur_doc = PostingCursor::kExhaustedDoc;
  exhausted = true;
}

Status TrigramDnfCursor::Init(const Bm25Segment* segment,
                              const trigram_query::TrigramDnfQuery* query,
                              uint64_t read_ts) {
  seg_ = segment;
  read_ts_ = read_ts;
  done_ = true;
  branches_.clear();
  blocks_visited_ = 0;
  blocks_skipped_ = 0;

  if (seg_ == nullptr || query == nullptr || query->match_all ||
      query->branches.empty()) {
    return Status::Ok();
  }

  branches_.reserve(query->branches.size());
  for (const trigram_query::TrigramBranch& qb : query->branches) {
    if (qb.required_grams.empty()) {
      continue;
    }

    struct TermChoice {
      const Bm25TermEntry* entry = nullptr;
      uint32_t doc_freq = 0;
      uint32_t num_blocks = 0;
      uint32_t first_block = 0;
    };
    std::vector<TermChoice> entries;
    entries.reserve(qb.required_grams.size());
    bool branch_possible = true;
    for (const std::string& gram : qb.required_grams) {
      const Bm25TermEntry* e = seg_->FindTerm(gram);
      if (e == nullptr || e->num_blocks == 0u) {
        branch_possible = false;
        break;
      }
      entries.push_back(
          TermChoice{e, e->doc_freq, e->num_blocks, e->first_block});
    }
    if (!branch_possible) {
      continue;
    }

    // Order posting cursors by ascending `doc_freq` (deterministic tie-break
    // on `num_blocks` and `first_block`) so the rarest gram drives leapfrog
    // skipping.
    std::sort(entries.begin(), entries.end(),
              [](const TermChoice& a, const TermChoice& b) noexcept {
                if (a.doc_freq != b.doc_freq) {
                  return a.doc_freq < b.doc_freq;
                }
                if (a.num_blocks != b.num_blocks) {
                  return a.num_blocks < b.num_blocks;
                }
                return a.first_block < b.first_block;
              });

    BranchState bs;
    bs.cursors.resize(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      bs.cursors[i].Init(seg_, entries[i].entry);
    }
    bs.exhausted = false;
    bs.AdvanceToNextMatch(seg_, read_ts_, /*min_target_doc=*/0u,
                          &blocks_visited_, &blocks_skipped_);
    if (!bs.exhausted) {
      branches_.push_back(std::move(bs));
    }
  }

  done_ = branches_.empty();
  return Status::Ok();
}

bool TrigramDnfCursor::NextBatch(size_t batch_size,
                                 std::vector<Bm25Candidate>* out) {
  out->clear();
  if (done_ || batch_size == 0u) {
    return false;
  }

  out->reserve(batch_size);
  while (out->size() < batch_size) {
    uint32_t min_doc = PostingCursor::kExhaustedDoc;
    for (const BranchState& bs : branches_) {
      if (!bs.exhausted) {
        min_doc = std::min(min_doc, bs.cur_doc);
      }
    }

    if (min_doc == PostingCursor::kExhaustedDoc) {
      done_ = true;
      break;
    }

    out->push_back(Bm25Candidate{
        .doc_id = min_doc,
        .score = 0.0,
        .logical_pk = seg_->DocPk(min_doc),
    });

    const uint32_t next_target = (min_doc < PostingCursor::kExhaustedDoc)
                                     ? (min_doc + 1u)
                                     : PostingCursor::kExhaustedDoc;
    bool any_active = false;
    for (BranchState& bs : branches_) {
      if (!bs.exhausted && bs.cur_doc == min_doc) {
        bs.AdvanceToNextMatch(seg_, read_ts_, next_target, &blocks_visited_,
                              &blocks_skipped_);
      }
      if (!bs.exhausted) {
        any_active = true;
      }
    }
    if (!any_active) {
      done_ = true;
      break;
    }
  }

  return !out->empty();
}

// =============================================================================
// TrigramSimilarityCursor — WAND / T-Occurrence Exact Jaccard Similarity
// =============================================================================

void TrigramSimilarityCursor::PostingCursor::Init(const Bm25Segment* s,
                                                  const Bm25TermEntry* e) {
  seg = s;
  entry = e;
  block_idx = e->first_block;
  block_end = e->first_block + e->num_blocks;
  block_decoded = false;
  in_block_idx = 0;
  cur_doc = kExhaustedDoc;

  if (block_idx < block_end) {
    uint64_t dummy_visited = 0;
    DecodeCurrentBlock(&dummy_visited);
    if (!doc_ids.empty()) {
      cur_doc = doc_ids[0];
    }
  }
}

void TrigramSimilarityCursor::PostingCursor::DecodeCurrentBlock(
    uint64_t* blocks_visited) {
  if (block_decoded || block_idx >= block_end) {
    return;
  }
  const Bm25PostingBlockMeta& meta = seg->blocks_[block_idx];
  if (!DecodePostingBlock(seg->postings_blob_, meta, &doc_ids, &tfs)) {
    doc_ids.clear();
    tfs.clear();
    cur_doc = kExhaustedDoc;
    block_idx = block_end;
    return;
  }
  block_decoded = true;
  in_block_idx = 0;
  ++(*blocks_visited);
}

void TrigramSimilarityCursor::PostingCursor::AdvanceTo(
    uint32_t target_doc, uint64_t* blocks_visited, uint64_t* blocks_skipped) {
  if (block_idx >= block_end || target_doc == kExhaustedDoc) {
    cur_doc = kExhaustedDoc;
    block_idx = block_end;
    return;
  }
  if (cur_doc != kExhaustedDoc && cur_doc >= target_doc) {
    return;
  }

  // Binary-search over 128-doc block headers in O(log B) and account strictly
  // for skipped undecoded blocks.
  if (target_doc > seg->blocks_[block_idx].last_doc_id) {
    const uint32_t start_blk = block_idx;
    const auto begin_it = seg->blocks_.begin() + block_idx;
    const auto end_it = seg->blocks_.begin() + block_end;
    auto it = std::lower_bound(
        begin_it, end_it, target_doc,
        [](const Bm25PostingBlockMeta& meta, uint32_t target) noexcept {
          return meta.last_doc_id < target;
        });
    if (it == end_it) {
      *blocks_skipped += (block_end - start_blk) - (block_decoded ? 1u : 0u);
      block_idx = block_end;
      cur_doc = kExhaustedDoc;
      block_decoded = false;
      return;
    }
    const uint32_t next_blk = static_cast<uint32_t>(it - seg->blocks_.begin());
    const uint32_t jumped = next_blk - start_blk;
    if (jumped > (block_decoded ? 1u : 0u)) {
      *blocks_skipped += jumped - (block_decoded ? 1u : 0u);
    }
    block_idx = next_blk;
    block_decoded = false;
  }

  if (!block_decoded) {
    DecodeCurrentBlock(blocks_visited);
    if (doc_ids.empty()) {
      cur_doc = kExhaustedDoc;
      return;
    }
  }

  auto it = std::lower_bound(
      doc_ids.begin() + static_cast<std::ptrdiff_t>(in_block_idx),
      doc_ids.end(), target_doc);
  if (it != doc_ids.end()) {
    in_block_idx = static_cast<uint32_t>(it - doc_ids.begin());
    cur_doc = *it;
    return;
  }

  ++block_idx;
  block_decoded = false;
  if (block_idx < block_end) {
    DecodeCurrentBlock(blocks_visited);
    cur_doc = doc_ids.empty() ? kExhaustedDoc : doc_ids[0];
  } else {
    cur_doc = kExhaustedDoc;
  }
}

void TrigramSimilarityCursor::RecomputeMinOverlap() noexcept {
  if (query_gram_count_ == 0u) {
    k_req_ = 1u;
    return;
  }
  if (min_sim_ <= 0.0) {
    k_req_ = 1u;
    return;
  }
  if (min_sim_ >= 1.0) {
    k_req_ =
        threshold_inclusive_ ? query_gram_count_ : (query_gram_count_ + 1u);
    return;
  }

  // Since `L_d >= overlap`, `sim = overlap / (L_d + Q - overlap) <= overlap / Q`.
  // Verify the initial `ceil(min_sim * Q)` bound directly against exact
  // binary64 division `ov / Q` so IEEE-754 rounding on large `Q` (where
  // `ULP(min_sim * Q) > 1e-12`) never prunes a valid boundary document.
  const double q_cnt = static_cast<double>(query_gram_count_);
  const double raw = min_sim_ * q_cnt;
  size_t needed = (raw <= 1.0) ? 1u : static_cast<size_t>(std::ceil(raw));
  if (needed > query_gram_count_) {
    needed = query_gram_count_;
  }
  while (needed > 1u) {
    const double max_sim_below = static_cast<double>(needed - 1u) / q_cnt;
    const bool below_passes = threshold_inclusive_ ? (max_sim_below >= min_sim_)
                                                   : (max_sim_below > min_sim_);
    if (!below_passes) {
      break;
    }
    --needed;
  }
  k_req_ = std::max<size_t>(1u, needed);
}

void TrigramSimilarityCursor::UpdateMinSimilarityThreshold(
    double min_sim) noexcept {
  if (min_sim > min_sim_) {
    min_sim_ = min_sim;
    // Top-K floor updates must remain inclusive so tied-score candidates reach
    // deterministic `logical_pk` tie-breaking.
    threshold_inclusive_ = true;
    RecomputeMinOverlap();
    if (order_.size() < k_req_) {
      done_ = true;
    }
  }
}

Status TrigramSimilarityCursor::Init(const Bm25Segment* segment,
                                     std::span<const std::string> query_grams,
                                     double min_similarity,
                                     bool threshold_inclusive,
                                     uint64_t read_ts) {
  seg_ = segment;
  read_ts_ = read_ts;
  query_gram_count_ = query_grams.size();
  min_sim_ = std::max(0.0, min_similarity);
  threshold_inclusive_ = threshold_inclusive;
  done_ = true;
  cursors_.clear();
  order_.clear();
  blocks_visited_ = 0;
  blocks_skipped_ = 0;

  if (seg_ == nullptr || query_grams.empty()) {
    return Status::Ok();
  }
  if (min_sim_ > 1.0 || (min_sim_ == 1.0 && !threshold_inclusive_)) {
    return Status::Ok();
  }

  RecomputeMinOverlap();

  cursors_.reserve(query_grams.size());
  for (const std::string& gram : query_grams) {
    const Bm25TermEntry* e = seg_->FindTerm(gram);
    if (e == nullptr || e->num_blocks == 0u) {
      continue;
    }
    PostingCursor pc;
    pc.Init(seg_, e);
    if (pc.cur_doc != PostingCursor::kExhaustedDoc) {
      order_.push_back(static_cast<uint32_t>(cursors_.size()));
      cursors_.push_back(std::move(pc));
    }
  }

  done_ = (order_.size() < k_req_);
  return Status::Ok();
}

bool TrigramSimilarityCursor::NextCandidate(Bm25Candidate* out) {
  while (order_.size() >= k_req_) {
    std::sort(order_.begin(), order_.end(),
              [this](uint32_t a, uint32_t b) noexcept {
                return cursors_[a].cur_doc < cursors_[b].cur_doc;
              });

    const uint32_t pivot = cursors_[order_[k_req_ - 1u]].cur_doc;
    if (pivot == PostingCursor::kExhaustedDoc) {
      done_ = true;
      return false;
    }

    // T-occurrence WAND skip: if fewer than `k_req_` cursors are at `order_[0]`,
    // no doc strictly `< pivot` can possibly reach `k_req_` overlapping grams.
    if (cursors_[order_[0]].cur_doc < pivot) {
      for (size_t i = 0; i < k_req_ - 1u; ++i) {
        PostingCursor& pc = cursors_[order_[i]];
        if (pc.cur_doc < pivot) {
          pc.AdvanceTo(pivot, &blocks_visited_, &blocks_skipped_);
        }
      }
      order_.erase(std::remove_if(order_.begin(), order_.end(),
                                  [this](uint32_t idx) noexcept {
                                    return cursors_[idx].cur_doc ==
                                           PostingCursor::kExhaustedDoc;
                                  }),
                   order_.end());
      continue;
    }

    // At least `k_req_` cursors align at `pivot`; count exact overlap across
    // all cursors currently at `pivot` and advance them past `pivot`.
    size_t overlap = 0;
    while (overlap < order_.size() &&
           cursors_[order_[overlap]].cur_doc == pivot) {
      ++overlap;
    }

    const uint32_t next_target = (pivot < PostingCursor::kExhaustedDoc)
                                     ? (pivot + 1u)
                                     : PostingCursor::kExhaustedDoc;
    for (size_t i = 0; i < overlap; ++i) {
      cursors_[order_[i]].AdvanceTo(next_target, &blocks_visited_,
                                    &blocks_skipped_);
    }
    order_.erase(std::remove_if(order_.begin(), order_.end(),
                                [this](uint32_t idx) noexcept {
                                  return cursors_[idx].cur_doc ==
                                         PostingCursor::kExhaustedDoc;
                                }),
                 order_.end());

    if (!seg_->DocMvcc(pivot).VisibleAt(read_ts_)) {
      continue;
    }

    const double dl = static_cast<double>(seg_->DocWeightedLen(pivot));
    const double q_cnt = static_cast<double>(query_gram_count_);
    const double ov = static_cast<double>(overlap);
    const double denom = dl + q_cnt - ov;
    const double sim = (denom > 0.0) ? (ov / denom) : 0.0;

    const bool passes =
        threshold_inclusive_ ? (sim >= min_sim_) : (sim > min_sim_);
    if (passes) {
      *out = Bm25Candidate{
          .doc_id = pivot,
          .score = sim,
          .logical_pk = seg_->DocPk(pivot),
      };
      return true;
    }
  }

  done_ = true;
  return false;
}

bool TrigramSimilarityCursor::NextBatch(size_t batch_size,
                                        std::vector<Bm25Candidate>* out) {
  out->clear();
  if (done_ || batch_size == 0u) {
    return false;
  }

  out->reserve(batch_size);
  Bm25Candidate cand;
  while (out->size() < batch_size) {
    if (!NextCandidate(&cand)) {
      break;
    }
    out->push_back(cand);
  }
  return !out->empty();
}

}  // namespace rocksql
