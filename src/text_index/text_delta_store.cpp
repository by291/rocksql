// =============================================================================
// text_index/text_delta_store.cpp — Multi-Version Post-Checkpoint Text Delta
// =============================================================================

#include "text_index/text_delta_store.hpp"

#include <algorithm>
#include <utility>

namespace rocksql {
namespace {

[[nodiscard]] uint64_t EstimateTokenizedDocumentBytes(
    const text_query::TokenizedDocument& doc) noexcept {
  uint64_t bytes = doc.postings.bucket_count() * 32u;
  for (const auto& [term, posting] : doc.postings) {
    bytes += term.capacity() + posting.positions.capacity() * sizeof(uint32_t);
  }
  return bytes;
}

}  // namespace

uint64_t TextDeltaExtraBytes::operator()(
    const TextDeltaVersion& ver) const noexcept {
  return EstimateTokenizedDocumentBytes(ver.doc);
}

void TextDeltaStore::ApplyPut(std::string_view logical_pk, uint64_t commit_ts,
                              text_query::TokenizedDocument doc) {
  TextDeltaVersion ver;
  ver.commit_ts = commit_ts;
  ver.is_delete = false;
  ver.doc = std::move(doc);
  map_.InsertVersion(logical_pk, std::move(ver));
}

void TextDeltaStore::ApplyDelete(std::string_view logical_pk,
                                 uint64_t commit_ts) {
  TextDeltaVersion ver;
  ver.commit_ts = commit_ts;
  ver.is_delete = true;
  ver.doc.is_all_null = true;
  map_.InsertVersion(logical_pk, std::move(ver));
}

const TextDeltaVersion* TextDeltaStore::ResolveVisible(
    std::string_view logical_pk, uint64_t read_ts) const noexcept {
  return map_.ResolveVisible(logical_pk, read_ts);
}

TextDeltaStatsSummary TextDeltaStore::SummarizeVisibleAt(
    uint64_t read_ts, const std::vector<std::string>& unique_positive_terms,
    const TextDeltaPkSet* exclude_pks) const {
  TextDeltaStatsSummary out;
  out.term_dfs.assign(unique_positive_terms.size(), 0u);
  out.superseded_pks.reserve(map_.KeyCount());

  for (const auto& [pk, chain] : map_.chains()) {
    if (exclude_pks != nullptr && exclude_pks->contains(pk)) {
      continue;
    }
    const TextDeltaVersion* vis = nullptr;
    for (const TextDeltaVersion& v : chain) {
      if (v.commit_ts <= read_ts) {
        vis = &v;
        break;
      }
    }
    if (vis == nullptr) {
      continue;
    }

    out.superseded_pks.insert(pk);
    if (vis->is_delete || vis->doc.is_all_null) {
      continue;
    }

    ++out.live_docs;
    out.total_weighted_len += static_cast<double>(vis->doc.weighted_doc_len);
    for (size_t i = 0; i < unique_positive_terms.size(); ++i) {
      if (vis->doc.postings.contains(unique_positive_terms[i])) {
        ++out.term_dfs[i];
      }
    }
  }

  return out;
}

void TextDeltaStore::CollectVisibleMatches(
    uint64_t read_ts, const text_query::ParsedBm25Query& query,
    const EffectiveBm25Stats& stats, float k1, float b, bool ordered_by_score,
    std::vector<TextDeltaCandidate>* out_matches,
    const TextDeltaPkSet* exclude_pks) const {
  out_matches->clear();
  if (!query.has_positive_clause) {
    return;
  }

  for (const auto& [pk, chain] : map_.chains()) {
    if (exclude_pks != nullptr && exclude_pks->contains(pk)) {
      continue;
    }
    const TextDeltaVersion* vis = nullptr;
    for (const TextDeltaVersion& v : chain) {
      if (v.commit_ts <= read_ts) {
        vis = &v;
        break;
      }
    }
    if (vis == nullptr || vis->is_delete || vis->doc.is_all_null) {
      continue;
    }
    if (!text_query::MatchesBm25Query(vis->doc, query)) {
      continue;
    }

    double score = 0.0;
    if (ordered_by_score) {
      const double dl = static_cast<double>(vis->doc.weighted_doc_len);
      for (size_t i = 0; i < query.unique_positive_terms.size(); ++i) {
        const auto pit = vis->doc.postings.find(query.unique_positive_terms[i]);
        if (pit != vis->doc.postings.end()) {
          score += text_query::ComputeOkapiTermScore(
              static_cast<double>(pit->second.weighted_tf), dl, stats.avgdl,
              stats.term_idfs[i], k1, b);
        }
      }
    }

    out_matches->push_back(TextDeltaCandidate{pk, score});
  }

  if (ordered_by_score) {
    std::sort(out_matches->begin(), out_matches->end(),
              [](const TextDeltaCandidate& a,
                 const TextDeltaCandidate& b_cand) noexcept {
                if (a.score != b_cand.score) {
                  return a.score > b_cand.score;
                }
                return a.logical_pk < b_cand.logical_pk;
              });
  }
}

void TextDeltaStore::CollectVisibleTrigramDnfMatches(
    uint64_t read_ts, const trigram_query::TrigramDnfQuery& query,
    std::vector<TextDeltaCandidate>* out_matches,
    TextDeltaPkSet* out_superseded_pks,
    const TextDeltaPkSet* exclude_pks) const {
  out_matches->clear();
  out_superseded_pks->clear();

  for (const auto& [pk, chain] : map_.chains()) {
    const TextDeltaVersion* vis = nullptr;
    for (const TextDeltaVersion& v : chain) {
      if (v.commit_ts <= read_ts) {
        vis = &v;
        break;
      }
    }
    if (vis == nullptr) {
      continue;
    }

    // Any visible delta version (`PUT`, `ALL_NULL`, or `DELETE`) supersedes an
    // older version of `pk` in the immutable segment.
    out_superseded_pks->insert(pk);
    if (exclude_pks != nullptr && exclude_pks->contains(pk)) {
      continue;
    }
    if (vis->is_delete || vis->doc.is_all_null) {
      continue;
    }
    if (trigram_query::MatchesTrigramDnf(vis->doc, query)) {
      out_matches->push_back(TextDeltaCandidate{pk, 0.0});
    }
  }
}

void TextDeltaStore::CollectVisibleTrigramSimilarityMatches(
    uint64_t read_ts, std::span<const std::string> query_grams, double min_sim,
    bool threshold_inclusive, bool ordered,
    std::vector<TextDeltaCandidate>* out_matches,
    TextDeltaPkSet* out_superseded_pks,
    const TextDeltaPkSet* exclude_pks) const {
  out_matches->clear();
  out_superseded_pks->clear();

  const double q_cnt = static_cast<double>(query_grams.size());
  for (const auto& [pk, chain] : map_.chains()) {
    const TextDeltaVersion* vis = nullptr;
    for (const TextDeltaVersion& v : chain) {
      if (v.commit_ts <= read_ts) {
        vis = &v;
        break;
      }
    }
    if (vis == nullptr) {
      continue;
    }

    out_superseded_pks->insert(pk);
    if (exclude_pks != nullptr && exclude_pks->contains(pk)) {
      continue;
    }
    if (vis->is_delete || vis->doc.is_all_null || query_grams.empty()) {
      continue;
    }

    size_t overlap = 0;
    for (const std::string& gram : query_grams) {
      if (vis->doc.postings.contains(gram)) {
        ++overlap;
      }
    }
    if (overlap == 0u) {
      continue;
    }

    const double dl = static_cast<double>(vis->doc.weighted_doc_len);
    const double ov = static_cast<double>(overlap);
    const double denom = dl + q_cnt - ov;
    const double sim = (denom > 0.0) ? (ov / denom) : 0.0;
    const bool passes =
        threshold_inclusive ? (sim >= min_sim) : (sim > min_sim);
    if (passes) {
      out_matches->push_back(TextDeltaCandidate{pk, sim});
    }
  }

  if (ordered) {
    std::sort(out_matches->begin(), out_matches->end(),
              [](const TextDeltaCandidate& a,
                 const TextDeltaCandidate& b_cand) noexcept {
                if (a.score != b_cand.score) {
                  return a.score > b_cand.score;
                }
                return a.logical_pk < b_cand.logical_pk;
              });
  }
}

void TextDeltaStore::PruneAtOrBelow(uint64_t compact_ts) {
  map_.PruneAtOrBelow(compact_ts);
}

void TextDeltaStore::Clear() noexcept {
  map_.Clear();
}

}  // namespace rocksql
