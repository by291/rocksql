#pragma once

// =============================================================================
// text_index/text_delta_store.hpp — Multi-Version Post-Checkpoint Text Delta
// =============================================================================
//
// Buffers committed post-checkpoint `PUT` (tokenized document or all-NULL) and
// `DELETE` mutations per logical primary key with full descending `commit_ts`
// version chains so older `REPEATABLE READ` / `SERIALIZABLE` snapshots observe
// exact pre-mutation documents while newer queries observe freshly committed
// documents immediately with zero full-segment rebuilds.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/types/text_query.hpp"
#include "common/types/trigram_query.hpp"
#include "text_index/bm25_segment.hpp"

namespace rocksql {

// One committed MVCC version of a document in `TextDeltaStore`.
struct TextDeltaVersion {
  uint64_t commit_ts = 0;
  bool is_delete = false;
  text_query::TokenizedDocument doc;
};

// One matching candidate produced by `TextDeltaStore::CollectVisibleMatches`.
struct TextDeltaCandidate {
  std::string logical_pk;
  double score = 0.0;
};

using TextDeltaPkSet =
    ankerl::unordered_dense::set<std::string, text_query::TransparentTermHash,
                                 std::equal_to<>>;

// Summary of visible delta documents at `read_ts` used to compute exact
// `EffectiveBm25Stats` before scoring segment and delta matches.
struct TextDeltaStatsSummary {
  uint64_t live_docs = 0;
  double total_weighted_len = 0.0;
  // Aligned 1-to-1 with `unique_positive_terms`.
  std::vector<uint64_t> term_dfs;
  // Every PK that has ANY visible delta version (`PUT`, `ALL_NULL`, or
  // `DELETE`) at `read_ts`, superseding any older version in `Bm25Segment`.
  TextDeltaPkSet superseded_pks;
};

class TextDeltaStore {
 public:
  TextDeltaStore() = default;

  // Records a committed `PUT` (including `doc.is_all_null == true`) at
  // `commit_ts`. Deduplicates identical `commit_ts` retries idempotently.
  void ApplyPut(std::string_view logical_pk, uint64_t commit_ts,
                text_query::TokenizedDocument doc);

  // Records a committed `DELETE` tombstone at `commit_ts`.
  void ApplyDelete(std::string_view logical_pk, uint64_t commit_ts);

  // Returns the newest version with `commit_ts <= read_ts`, or `nullptr`.
  [[nodiscard]] const TextDeltaVersion* ResolveVisible(
      std::string_view logical_pk, uint64_t read_ts) const noexcept;

  // Summarizes all visible delta versions at `read_ts` (live doc count,
  // weighted length sum, per-query-term DF additions, and `superseded_pks`).
  [[nodiscard]] TextDeltaStatsSummary SummarizeVisibleAt(
      uint64_t read_ts, const std::vector<std::string>& unique_positive_terms,
      const TextDeltaPkSet* exclude_pks = nullptr) const;

  // Evaluates `query` against all visible non-deleted delta documents at
  // `read_ts`, scoring matches with `stats` (`k1`, `b`) and appending sorted
  // descending-score candidates into `out_matches`.
  void CollectVisibleMatches(uint64_t read_ts,
                             const text_query::ParsedBm25Query& query,
                             const EffectiveBm25Stats& stats, float k1, float b,
                             bool ordered_by_score,
                             std::vector<TextDeltaCandidate>* out_matches,
                             const TextDeltaPkSet* exclude_pks = nullptr) const;

  // Evaluates a `TrigramDnfQuery` against all visible post-checkpoint delta
  // versions at `read_ts`, populating `out_superseded_pks` with EVERY visible
  // delta PK (`PUT`, `ALL_NULL`, or `DELETE`) and `out_matches` with matching
  // non-deleted delta documents.
  void CollectVisibleTrigramDnfMatches(
      uint64_t read_ts, const trigram_query::TrigramDnfQuery& query,
      std::vector<TextDeltaCandidate>* out_matches,
      TextDeltaPkSet* out_superseded_pks,
      const TextDeltaPkSet* exclude_pks = nullptr) const;

  // Evaluates exact Jaccard trigram similarity over `query_grams` against all
  // visible post-checkpoint delta versions at `read_ts`, populating
  // `out_superseded_pks` and `out_matches` (sorted descending when `ordered`).
  void CollectVisibleTrigramSimilarityMatches(
      uint64_t read_ts, std::span<const std::string> query_grams,
      double min_sim, bool threshold_inclusive, bool ordered,
      std::vector<TextDeltaCandidate>* out_matches,
      TextDeltaPkSet* out_superseded_pks,
      const TextDeltaPkSet* exclude_pks = nullptr) const;

  // Prunes all versions with `commit_ts <= compact_ts` after compaction has
  // durably folded them into the new `Bm25Segment`.
  void PruneAtOrBelow(uint64_t compact_ts);

  void Clear() noexcept;

  [[nodiscard]] size_t VersionCount() const noexcept { return version_count_; }
  [[nodiscard]] bool Empty() const noexcept { return chains_.empty(); }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept {
    return estimated_bytes_;
  }

  // Iterates all stored `(logical_pk, descending_chain)` entries (used by
  // `Bm25Segment::Compact` to fold delta versions `<= compact_ts`).
  [[nodiscard]] const ankerl::unordered_dense::map<
      std::string, std::vector<TextDeltaVersion>,
      text_query::TransparentTermHash, std::equal_to<>>&
  chains() const noexcept {
    return chains_;
  }

 private:
  static uint64_t EstimateVersionBytes(const TextDeltaVersion& ver) noexcept;
  void InsertVersion(std::string_view logical_pk, TextDeltaVersion ver);

  ankerl::unordered_dense::map<std::string, std::vector<TextDeltaVersion>,
                               text_query::TransparentTermHash, std::equal_to<>>
      chains_;
  size_t version_count_ = 0;
  uint64_t estimated_bytes_ = 0;
};

}  // namespace rocksql
