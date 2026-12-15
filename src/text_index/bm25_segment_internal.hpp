#pragma once

// =============================================================================
// text_index/bm25_segment_internal.hpp — Private Segment Block-Decoding Helpers
// =============================================================================
//
// Declares shared posting/position block-decoding routines consumed strictly by
// the three inverted-segment implementation TUs under `src/text_index/`:
//   - `src/text_index/bm25_segment.cpp`   (builder, segment core, compaction)
//   - `src/text_index/bm25_cursor.cpp`    (`Bm25SearchCursor` Block-Max WAND)
//   - `src/text_index/trigram_cursor.cpp` (`TrigramDnfCursor` &
//                                          `TrigramSimilarityCursor`)
//
// Visibility Invariant (enforced by Rule 2ac in `scripts/check_layer_deps.py`):
//   This header MUST NEVER be included outside those three sibling TUs.
// =============================================================================

#include <cstdint>
#include <limits>
#include <vector>

#include "text_index/bm25_segment.hpp"

namespace rocksql::bm25_detail {

inline constexpr uint32_t kInvalidCursorIdx =
    std::numeric_limits<uint32_t>::max();

[[nodiscard]] inline float DecodeTfX16(uint32_t tf_x16) noexcept {
  return static_cast<float>(tf_x16) / kBm25TfScale;
}

// Decodes one block's posting `(doc_id, tf_x16)` pairs from `postings_blob`
// (defined in `src/text_index/bm25_segment.cpp`).
[[nodiscard]] bool DecodePostingBlock(const std::vector<uint8_t>& blob,
                                      const Bm25PostingBlockMeta& meta,
                                      std::vector<uint32_t>* out_docs,
                                      std::vector<float>* out_tfs);

// Decodes one block's per-doc position lists from `positions_blob` (invoked
// lazily ONLY when evaluating phrase clauses or compacting BM25 segments;
// defined in `src/text_index/bm25_segment.cpp`).
[[nodiscard]] bool DecodePositionBlock(
    const std::vector<uint8_t>& blob, const Bm25PostingBlockMeta& meta,
    std::vector<std::vector<uint32_t>>* out_positions);

}  // namespace rocksql::bm25_detail
