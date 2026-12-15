// =============================================================================
// text_index/bm25_cursor.cpp — Block-Max WAND & Unordered BM25 Search Cursor
// =============================================================================
//
// Implements `Bm25SearchCursor` and `Bm25SearchCursor::TermPostingCursor` over
// immutable block-compressed `Bm25Segment`s, including dynamic per-query
// Block-Max WAND upper-bound pruning, lazy phrase-position decoding, and
// unordered MVCC-visible filter streaming.
// =============================================================================

#include "text_index/bm25_segment.hpp"
#include "text_index/bm25_segment_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql {

using bm25_detail::DecodePositionBlock;
using bm25_detail::DecodePostingBlock;
using bm25_detail::kInvalidCursorIdx;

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

}  // namespace rocksql
