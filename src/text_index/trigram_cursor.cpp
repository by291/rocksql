// =============================================================================
// text_index/trigram_cursor.cpp — Trigram DNF & Jaccard Similarity Cursors
// =============================================================================
//
// Implements `TrigramDnfCursor` (rarest-first Leapfrog / galloping DNF posting
// intersection for `LIKE`/`ILIKE`/`~`/`~*`) and `TrigramSimilarityCursor`
// (WAND / T-occurrence exact Jaccard `similarity()` search) over immutable
// trigram `Bm25Segment`s.
// =============================================================================

#include "text_index/bm25_segment.hpp"
#include "text_index/bm25_segment_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rocksql {

using bm25_detail::DecodePostingBlock;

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
