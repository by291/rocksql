#pragma once

// =============================================================================
// text_index/bm25_segment.hpp — Immutable Block-Compressed BM25F Segment & WAND
// =============================================================================
//
// Implements RockSQL's immutable multi-version inverted index segment and
// Block-Max WAND (Ding & Suel, SIGIR 2011) search cursor:
//   - Flat 128-doc delta-varint posting blocks (`postings_blob_`) with
//     per-block `(last_doc_id, block_max_tf, block_min_dl)` headers enabling
//     O(1) Block-Max WAND skipping without decoding skipped blocks.
//   - Separate lazy-decoded phrase position streams (`positions_blob_`):
//     non-phrase BM25 queries skip position bytes in O(1) without touching them.
//   - Full Multi-Version MVCC Visibility:
//       Each document carries `Bm25DocMvcc { insert_ts, delete_ts }`. Live
//       corpus stats (`live_docs_`, `total_weighted_len_`, `term.doc_freq`)
//       count strictly `delete_ts == UINT64_MAX` documents while retained
//       historical versions (`delete_ts > safe_gc_ts`) remain indexed and
//       tracked in `versioned_doc_ids_` so `REPEATABLE READ` snapshots compute
//       exact point-in-time corpus statistics.
//   - Dynamic Per-Query Block-Max WAND (`Bm25SearchCursor`):
//       Computes `term_upper_bound` and `block_ub` dynamically per query from
//       effective `(N, avgdl, df[t])`, skips blocks strictly `< threshold`
//       (preserving deterministic `logical_pk` tie-break parity), and supports
//       live threshold updates after batched RocksDB MVCC/filter verification.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/status.hpp"
#include "common/types/text_query.hpp"
#include "common/types/text_tokenizer.hpp"
#include "common/types/trigram_query.hpp"

namespace rocksql {

class TextDeltaStore;

// Persistent segment specialization sharing `Bm25Segment` storage & MVCC.
enum class TextIndexMode : uint8_t {
  BM25 = 0,
  TRIGRAM = 1,
};

// Fixed number of postings per compressed block (tunable WAND skip granularity).
inline constexpr uint32_t kBm25BlockDocs = 128;

// Fixed-point scaling factor for weighted BM25F term frequency (`tf_x16 =
// round(weighted_tf * 16)`), supporting both integer and fractional weights.
inline constexpr float kBm25TfScale = 16.0f;

// Per-document MVCC visibility lifespan (`[insert_ts, delete_ts)`).
struct Bm25DocMvcc {
  uint64_t insert_ts = 0;
  uint64_t delete_ts = std::numeric_limits<uint64_t>::max();

  [[nodiscard]] bool VisibleAt(uint64_t read_ts) const noexcept {
    return insert_ts <= read_ts && read_ts < delete_ts;
  }
};

// Metadata for one compressed 128-doc posting block inside `Bm25Segment`.
struct Bm25PostingBlockMeta {
  uint32_t last_doc_id = 0;
  uint16_t doc_count = 0;
  float block_max_tf = 0.0f;
  float block_min_dl = 0.0f;
  uint64_t posting_offset = 0;
  uint32_t posting_bytes = 0;
  uint64_t pos_offset = 0;
  uint32_t pos_bytes = 0;
};

// Sorted dictionary entry for one unique indexed term.
struct Bm25TermEntry {
  std::string term;
  // Number of currently live (`delete_ts == UINT64_MAX`) documents containing
  // `term`.
  uint32_t doc_freq = 0;
  // Maximum `weighted_tf` and minimum `weighted_doc_len` across all posting
  // blocks of `term` (including retained historical MVCC versions) for sound
  // global WAND upper bounds.
  float max_tf = 0.0f;
  float min_dl = 0.0f;
  uint32_t first_block = 0;
  uint32_t num_blocks = 0;
};

// Effective point-in-time corpus statistics combining `Bm25Segment`,
// `TextDeltaStore`, and uncommitted `RYOW` mutations for one query snapshot.
struct EffectiveBm25Stats {
  uint64_t live_docs = 1;
  double avgdl = 1.0;
  // Aligned 1-to-1 with `ParsedBm25Query::unique_positive_terms`.
  std::vector<double> term_idfs;
};

// One scored or filtered document candidate yielded by `Bm25SearchCursor`.
struct Bm25Candidate {
  uint32_t doc_id = 0;
  double score = 0.0;
  std::string_view logical_pk;
};

class Bm25Segment;

// Stateful Block-Max WAND / streaming filter cursor over an immutable
// `Bm25Segment` at MVCC snapshot `read_ts`.
class Bm25SearchCursor {
 public:
  Bm25SearchCursor() = default;

  // Initializes the cursor for `query` against `segment` at `read_ts`.
  // When `ordered_by_score == true`, executes Block-Max WAND using `stats`;
  // when `ordered_by_score == false`, streams all MVCC-visible matching docs
  // in ascending `doc_id` order.
  [[nodiscard]] Status Init(const Bm25Segment* segment,
                            const text_query::ParsedBm25Query* query,
                            const EffectiveBm25Stats* stats, uint64_t read_ts,
                            bool ordered_by_score);

  // Raises the Block-Max WAND score pruning floor once `limit + offset`
  // verified rows have been accepted (`min_score` must be monotonic
  // non-decreasing). Blocks strictly `< min_score` are skipped safely without
  // pruning tied-score documents.
  void UpdateMinScoreThreshold(double min_score) noexcept {
    if (min_score > min_score_threshold_) {
      min_score_threshold_ = min_score;
    }
  }

  // Pulls up to `batch_size` additional MVCC-visible matching candidates into
  // `out` (cleared before populating). Returns `false` when exhausted.
  [[nodiscard]] bool NextBatch(size_t batch_size,
                               std::vector<Bm25Candidate>* out);

  [[nodiscard]] bool done() const noexcept { return done_; }
  [[nodiscard]] uint64_t blocks_visited() const noexcept {
    return blocks_visited_;
  }
  [[nodiscard]] uint64_t blocks_skipped() const noexcept {
    return blocks_skipped_;
  }
  [[nodiscard]] uint64_t docs_scored() const noexcept { return docs_scored_; }

 private:
  // Posting cursor over one term's 128-doc blocks with lazy block & position
  // decoding.
  struct TermPostingCursor {
    static constexpr uint32_t kExhaustedDoc =
        std::numeric_limits<uint32_t>::max();

    const Bm25Segment* seg = nullptr;
    const Bm25TermEntry* entry = nullptr;
    uint32_t block_idx = 0;
    uint32_t block_end = 0;
    uint32_t cur_doc = kExhaustedDoc;
    float cur_tf = 0.0f;
    double idf = 0.0;
    double term_ub = 0.0;
    bool block_decoded = false;
    bool pos_decoded = false;
    uint32_t in_block_idx = 0;

    std::vector<uint32_t> doc_ids;
    std::vector<float> tfs;
    std::vector<std::vector<uint32_t>> positions;

    void Init(const Bm25Segment* s, const Bm25TermEntry* e, double term_idf,
              double avgdl, double k1, double b);
    void AdvanceTo(uint32_t target_doc, uint64_t* blocks_visited,
                   uint64_t* blocks_skipped);
    void DecodeCurrentBlock(uint64_t* blocks_visited);
    [[nodiscard]] std::span<const uint32_t> CurrentPositions();
    [[nodiscard]] uint32_t CurrentBlockLastDoc() const noexcept;
    [[nodiscard]] double CurrentBlockUpperBound(double avgdl, double k1,
                                                double b) const noexcept;
  };

  [[nodiscard]] bool VerifyMatchedDocClauses(uint32_t doc_id);
  [[nodiscard]] double ScoreAlignedDoc(uint32_t doc_id);
  [[nodiscard]] bool NextOrderedCandidate(Bm25Candidate* out);
  [[nodiscard]] bool NextUnorderedCandidate(Bm25Candidate* out);

  const Bm25Segment* seg_ = nullptr;
  const text_query::ParsedBm25Query* query_ = nullptr;
  const EffectiveBm25Stats* stats_ = nullptr;
  uint64_t read_ts_ = 0;
  bool ordered_by_score_ = true;
  bool done_ = true;
  double min_score_threshold_ = 0.0;

  // Deduplicated positive scoring term cursors (1-to-1 with
  // `query_->unique_positive_terms` entries that exist in `seg_`).
  std::vector<TermPostingCursor> pos_cursors_;
  // Maps term string -> index into `pos_cursors_` (or `UINT32_MAX` if absent).
  ankerl::unordered_dense::map<std::string_view, uint32_t,
                               text_query::TransparentTermHash, std::equal_to<>>
      pos_cursor_map_;

  // Auxiliary posting cursors for negated terms / phrases (strictly excluded
  // from WAND upper-bound sums!).
  std::vector<TermPostingCursor> neg_cursors_;
  ankerl::unordered_dense::map<std::string_view, uint32_t,
                               text_query::TransparentTermHash, std::equal_to<>>
      neg_cursor_map_;

  // Scratch index list sorted by `pos_cursors_[idx].cur_doc` during WAND steps.
  std::vector<uint32_t> order_;

  uint64_t blocks_visited_ = 0;
  uint64_t blocks_skipped_ = 0;
  uint64_t docs_scored_ = 0;
};

// Stateful Leapfrog / Galloping DNF cursor evaluating `TrigramDnfQuery`
// (`LIKE` / `ILIKE` / `~` / `~*`) over an immutable trigram `Bm25Segment` at
// MVCC snapshot `read_ts`. Yields distinct matching `doc_id`s in ascending
// order.
class TrigramDnfCursor {
 public:
  TrigramDnfCursor() = default;

  [[nodiscard]] Status Init(const Bm25Segment* segment,
                            const trigram_query::TrigramDnfQuery* query,
                            uint64_t read_ts);

  // Pulls up to `batch_size` additional MVCC-visible matching candidates into
  // `out` (cleared before populating). Returns `false` when exhausted.
  [[nodiscard]] bool NextBatch(size_t batch_size,
                               std::vector<Bm25Candidate>* out);

  [[nodiscard]] bool done() const noexcept { return done_; }
  [[nodiscard]] uint64_t blocks_visited() const noexcept {
    return blocks_visited_;
  }
  [[nodiscard]] uint64_t blocks_skipped() const noexcept {
    return blocks_skipped_;
  }

 private:
  struct PostingCursor {
    static constexpr uint32_t kExhaustedDoc =
        std::numeric_limits<uint32_t>::max();

    const Bm25Segment* seg = nullptr;
    const Bm25TermEntry* entry = nullptr;
    uint32_t block_idx = 0;
    uint32_t block_end = 0;
    uint32_t cur_doc = kExhaustedDoc;
    bool block_decoded = false;
    uint32_t in_block_idx = 0;
    std::vector<uint32_t> doc_ids;
    std::vector<float> tfs;

    void Init(const Bm25Segment* s, const Bm25TermEntry* e);
    void AdvanceTo(uint32_t target_doc, uint64_t* blocks_visited,
                   uint64_t* blocks_skipped);
    void DecodeCurrentBlock(uint64_t* blocks_visited);
  };

  struct BranchState {
    std::vector<PostingCursor> cursors;
    uint32_t cur_doc = PostingCursor::kExhaustedDoc;
    bool exhausted = true;

    void AdvanceToNextMatch(const Bm25Segment* seg, uint64_t read_ts,
                            uint32_t min_target_doc, uint64_t* blocks_visited,
                            uint64_t* blocks_skipped);
  };

  const Bm25Segment* seg_ = nullptr;
  uint64_t read_ts_ = 0;
  bool done_ = true;
  std::vector<BranchState> branches_;
  uint64_t blocks_visited_ = 0;
  uint64_t blocks_skipped_ = 0;
};

// Stateful WAND / T-occurrence similarity cursor evaluating exact Jaccard
// `similarity(col, query)` over an immutable `gram_size = 3` trigram
// `Bm25Segment` at MVCC snapshot `read_ts`.
class TrigramSimilarityCursor {
 public:
  TrigramSimilarityCursor() = default;

  [[nodiscard]] Status Init(const Bm25Segment* segment,
                            std::span<const std::string> query_grams,
                            double min_similarity, bool threshold_inclusive,
                            uint64_t read_ts);

  // Monotonically raises the minimum Jaccard similarity floor once a Top-K
  // heap reaches `limit + offset` verified rows. Ties at `min_sim` are always
  // retained so deterministic `logical_pk` tie-breaking stays 100% exact.
  void UpdateMinSimilarityThreshold(double min_sim) noexcept;

  // Pulls up to `batch_size` additional MVCC-visible matching candidates (with
  // exact Jaccard similarity in `Bm25Candidate::score`) into `out`.
  [[nodiscard]] bool NextBatch(size_t batch_size,
                               std::vector<Bm25Candidate>* out);

  [[nodiscard]] bool done() const noexcept { return done_; }
  [[nodiscard]] uint64_t blocks_visited() const noexcept {
    return blocks_visited_;
  }
  [[nodiscard]] uint64_t blocks_skipped() const noexcept {
    return blocks_skipped_;
  }

 private:
  struct PostingCursor {
    static constexpr uint32_t kExhaustedDoc =
        std::numeric_limits<uint32_t>::max();

    const Bm25Segment* seg = nullptr;
    const Bm25TermEntry* entry = nullptr;
    uint32_t block_idx = 0;
    uint32_t block_end = 0;
    uint32_t cur_doc = kExhaustedDoc;
    bool block_decoded = false;
    uint32_t in_block_idx = 0;
    std::vector<uint32_t> doc_ids;
    std::vector<float> tfs;

    void Init(const Bm25Segment* s, const Bm25TermEntry* e);
    void AdvanceTo(uint32_t target_doc, uint64_t* blocks_visited,
                   uint64_t* blocks_skipped);
    void DecodeCurrentBlock(uint64_t* blocks_visited);
  };

  void RecomputeMinOverlap() noexcept;
  [[nodiscard]] bool NextCandidate(Bm25Candidate* out);

  const Bm25Segment* seg_ = nullptr;
  uint64_t read_ts_ = 0;
  size_t query_gram_count_ = 0;
  double min_sim_ = 0.0;
  bool threshold_inclusive_ = true;
  size_t k_req_ = 1;
  bool done_ = true;

  std::vector<PostingCursor> cursors_;
  std::vector<uint32_t> order_;
  uint64_t blocks_visited_ = 0;
  uint64_t blocks_skipped_ = 0;
};

// Builder accumulating documents into an immutable, block-compressed
// `Bm25Segment` (supporting both `BM25` and position-less `TRIGRAM` modes).
class Bm25SegmentBuilder {
 public:
  Bm25SegmentBuilder(TextTokenizerKind tokenizer, float k1, float b,
                     std::vector<float> field_weights,
                     TextIndexMode index_mode = TextIndexMode::BM25,
                     uint8_t gram_size = 3, bool cjk_bigram = true);

  // Appends one tokenized document version for `logical_pk` at `insert_ts`.
  // If `logical_pk` currently has a live document (`delete_ts == UINT64_MAX`),
  // that prior document's `delete_ts` is stamped to `insert_ts`.
  void AddDocument(std::string_view logical_pk,
                   const text_query::TokenizedDocument& doc, uint64_t insert_ts,
                   uint64_t delete_ts = std::numeric_limits<uint64_t>::max());

  // Appends a pre-encoded document directly from compacting postings
  // (`weighted_tf` + sorted `positions`).
  void AddRawPosting(uint32_t doc_id, std::string_view term, uint32_t tf_x16,
                     std::span<const uint32_t> positions);

  // Registers a document slot directly (used by zero-retokenization `Compact`).
  uint32_t AddRawDocSlot(std::string_view logical_pk, float weighted_doc_len,
                         Bm25DocMvcc mvcc);

  // Finalizes sorted term dictionary and 128-doc delta-varint posting blocks.
  [[nodiscard]] Bm25Segment Build();

 private:
  struct PendingPosting {
    uint32_t doc_id = 0;
    uint32_t tf_x16 = 0;
    std::vector<uint32_t> positions;
  };

  TextTokenizerKind tokenizer_ = TextTokenizerKind::STANDARD;
  float k1_ = 1.2f;
  float b_ = 0.75f;
  std::vector<float> field_weights_;
  TextIndexMode index_mode_ = TextIndexMode::BM25;
  uint8_t gram_size_ = 3;
  bool cjk_bigram_ = true;

  std::vector<float> doc_lens_;
  std::vector<Bm25DocMvcc> doc_mvcc_;
  std::vector<std::string> pk_keys_;

  ankerl::unordered_dense::map<std::string, uint32_t,
                               text_query::TransparentTermHash, std::equal_to<>>
      live_pk_to_doc_id_;
  ankerl::unordered_dense::map<std::string, std::vector<PendingPosting>,
                               text_query::TransparentTermHash, std::equal_to<>>
      term_postings_;
};

// Immutable multi-version block-compressed BM25F inverted segment.
class Bm25Segment {
 public:
  Bm25Segment() = default;

  Bm25Segment(const Bm25Segment&) = delete;
  Bm25Segment& operator=(const Bm25Segment&) = delete;
  Bm25Segment(Bm25Segment&&) noexcept = default;
  Bm25Segment& operator=(Bm25Segment&&) noexcept = default;

  // --- Metadata & Accounting -----------------------------------------------

  [[nodiscard]] TextTokenizerKind tokenizer() const noexcept {
    return tokenizer_;
  }
  [[nodiscard]] TextIndexMode index_mode() const noexcept {
    return index_mode_;
  }
  [[nodiscard]] uint8_t gram_size() const noexcept { return gram_size_; }
  [[nodiscard]] bool cjk_bigram() const noexcept { return cjk_bigram_; }
  [[nodiscard]] float k1() const noexcept { return k1_; }
  [[nodiscard]] float b() const noexcept { return b_; }
  [[nodiscard]] const std::vector<float>& field_weights() const noexcept {
    return field_weights_;
  }
  [[nodiscard]] uint32_t num_docs() const noexcept {
    return static_cast<uint32_t>(doc_mvcc_.size());
  }
  [[nodiscard]] uint64_t live_docs() const noexcept { return live_docs_; }
  [[nodiscard]] uint64_t deleted_docs() const noexcept { return deleted_docs_; }
  [[nodiscard]] double total_weighted_len() const noexcept {
    return total_weighted_len_;
  }
  [[nodiscard]] size_t num_terms() const noexcept { return terms_.size(); }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept;

  // --- Point-In-Time Lookups & Corpus Stats --------------------------------

  [[nodiscard]] const Bm25TermEntry* FindTerm(
      std::string_view term) const noexcept;

  [[nodiscard]] bool DocHasTerm(uint32_t doc_id,
                                const Bm25TermEntry& entry) const noexcept;

  [[nodiscard]] float DocWeightedLen(uint32_t doc_id) const noexcept {
    return doc_lens_[doc_id];
  }
  [[nodiscard]] const Bm25DocMvcc& DocMvcc(uint32_t doc_id) const noexcept {
    return doc_mvcc_[doc_id];
  }
  [[nodiscard]] std::string_view DocPk(uint32_t doc_id) const noexcept {
    return pk_keys_[doc_id];
  }

  // Computes exact point-in-time corpus stats `(N, avgdl, term_idfs)` at
  // `read_ts`, accounting for:
  //   1. Segment live counts & historical `versioned_doc_ids_` when
  //      `read_ts < seg_applied_ts`,
  //   2. Segment documents superseded by `superseded_pks` (delta + RYOW), and
  //   3. Visible live delta + RYOW document additions.
  [[nodiscard]] EffectiveBm25Stats ComputeEffectiveStats(
      uint64_t read_ts, uint64_t seg_applied_ts,
      const std::vector<std::string>& unique_positive_terms,
      const ankerl::unordered_dense::set<std::string,
                                         text_query::TransparentTermHash,
                                         std::equal_to<>>& superseded_pks,
      uint64_t extra_live_docs, double extra_weighted_len,
      std::span<const uint64_t> extra_term_dfs) const;

  // Rebuilds a compacted segment retaining strictly documents with
  // `delete_ts > safe_gc_ts` and folding all `TextDeltaStore` versions with
  // `commit_ts <= compact_ts` without re-tokenizing surviving segment docs!
  [[nodiscard]] Result<Bm25Segment> Compact(
      uint64_t safe_gc_ts, const TextDeltaStore* delta_to_fold = nullptr,
      uint64_t compact_ts = std::numeric_limits<uint64_t>::max()) const;

  // --- Raw Accessors & Deserialization (used by `bm25_format.{hpp,cpp}`) ---

  [[nodiscard]] const std::vector<float>& doc_lens_raw() const noexcept {
    return doc_lens_;
  }
  [[nodiscard]] const std::vector<Bm25DocMvcc>& doc_mvcc_raw() const noexcept {
    return doc_mvcc_;
  }
  [[nodiscard]] const std::vector<std::string>& pk_keys_raw() const noexcept {
    return pk_keys_;
  }
  [[nodiscard]] const std::vector<Bm25TermEntry>& terms_raw() const noexcept {
    return terms_;
  }
  [[nodiscard]] const std::vector<Bm25PostingBlockMeta>& blocks_raw()
      const noexcept {
    return blocks_;
  }
  [[nodiscard]] const std::vector<uint8_t>& postings_blob_raw() const noexcept {
    return postings_blob_;
  }
  [[nodiscard]] const std::vector<uint8_t>& positions_blob_raw()
      const noexcept {
    return positions_blob_;
  }

  // Validates and restores a `Bm25Segment` directly from deserialized sections,
  // rebuilding `live_pk_to_doc_id_` and `versioned_doc_ids_`.
  [[nodiscard]] static Result<Bm25Segment> FromDeserialized(
      TextTokenizerKind tokenizer, float k1, float b,
      std::vector<float> field_weights, uint64_t live_docs,
      double total_weighted_len, std::vector<float> doc_lens,
      std::vector<Bm25DocMvcc> doc_mvcc, std::vector<std::string> pk_keys,
      std::vector<Bm25TermEntry> terms,
      std::vector<Bm25PostingBlockMeta> blocks,
      std::vector<uint8_t> postings_blob, std::vector<uint8_t> positions_blob,
      TextIndexMode index_mode = TextIndexMode::BM25, uint8_t gram_size = 3,
      bool cjk_bigram = true);

  // Helper varint codec shared between `Bm25SegmentBuilder`, `Bm25SearchCursor`,
  // and `Compact`.
  static void AppendVarintU32(std::vector<uint8_t>* out, uint32_t v);
  [[nodiscard]] static bool ReadVarintU32(const uint8_t* data, size_t size,
                                          size_t* pos, uint32_t* out) noexcept;

 private:
  friend class Bm25SegmentBuilder;
  friend class Bm25SearchCursor;
  friend class TrigramDnfCursor;
  friend class TrigramSimilarityCursor;

  void RebuildAuxiliaryMaps();

  TextTokenizerKind tokenizer_ = TextTokenizerKind::STANDARD;
  float k1_ = 1.2f;
  float b_ = 0.75f;
  std::vector<float> field_weights_;
  TextIndexMode index_mode_ = TextIndexMode::BM25;
  uint8_t gram_size_ = 3;
  bool cjk_bigram_ = true;

  uint64_t live_docs_ = 0;
  uint64_t deleted_docs_ = 0;
  double total_weighted_len_ = 0.0;

  std::vector<float> doc_lens_;
  std::vector<Bm25DocMvcc> doc_mvcc_;
  std::vector<std::string> pk_keys_;

  // Lexicographically sorted term dictionary + contiguous block metadata +
  // flat delta-varint posting & position byte blobs.
  std::vector<Bm25TermEntry> terms_;
  std::vector<Bm25PostingBlockMeta> blocks_;
  std::vector<uint8_t> postings_blob_;
  std::vector<uint8_t> positions_blob_;

  // Rebuilt on construct/load for O(1) lookup when subtracting superseded
  // live segment docs overridden by delta/RYOW writes.
  ankerl::unordered_dense::map<std::string_view, uint32_t,
                               text_query::TransparentTermHash, std::equal_to<>>
      live_pk_to_doc_id_;
};

}  // namespace rocksql
