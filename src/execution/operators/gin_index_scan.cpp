// =============================================================================
// execution/operators/gin_index_scan.cpp — Streaming Inline GIN Index Scan
// =============================================================================
//
// Implements `PhysicalGinIndexScan` and its zero-buffering `GinPkCursor` tree:
//   - `TermCursor`: range scan over one prefix-free GIN term (`[term_prefix,
//     term_upper)`) with O(1) zero-copy PK slicing and O(log N) monotonic
//     `TxnIterator::Seek()`.
//   - `AndCursor`: Leapfrog / Zig-Zag intersection jumping lagging cursors
//     directly to `max_pk` with cooperative cancellation every 1,024 seeks.
//   - `OrCursor`: deduplicated ascending union across 2..M cursors (linear
//     min-scan for M <= 8, binary min-heap for M > 8).
// =============================================================================

#include "execution/operators/gin_index_scan.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonpath.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

using GinPkCursor = PhysicalGinIndexScan::GinPkCursor;

// -----------------------------------------------------------------------------
// TermCursor — Single Prefix-Free GIN Posting List Cursor
// -----------------------------------------------------------------------------

class TermCursor final : public GinPkCursor {
 public:
  TermCursor(const Transaction* txn, uint32_t read_sid, uint32_t index_id,
             std::string gin_key, const ExecContext* exec_ctx,
             uint64_t* seeks_counter, uint64_t* postings_counter)
      : txn_(txn),
        term_prefix_(
            KeyCodec::EncodeGinTermPrefix(read_sid, index_id, gin_key)),
        term_upper_(KeyCodec::PrefixUpperBound(term_prefix_)),
        exec_ctx_(exec_ctx),
        seeks_counter_(seeks_counter),
        postings_counter_(postings_counter) {}

  Status Open() override {
    if (seeks_counter_ != nullptr) {
      ++(*seeks_counter_);
    }
    const SessionActivity* activity =
        (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
    // Opening `ScanRange(term_prefix_, term_upper_)` registers the SSI
    // `SIRead` range lock over the entire term posting list (including empty
    // posting lists!), covering every subsequent monotonic `Seek()` jump.
    iter_ = txn_->ScanRange(term_prefix_, term_upper_, ScanDirection::FORWARD,
                            kOltpScanReadOptions, activity);
    if (!iter_) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "GinTermCursor: failed to open TxnIterator");
    }
    if (!iter_->status().ok()) {
      return iter_->status();
    }
    if (iter_->Valid() && postings_counter_ != nullptr) {
      ++(*postings_counter_);
    }
    return Status::Ok();
  }

  Status Next() override {
    if (!iter_ || !iter_->Valid()) {
      return Status::Ok();
    }
    iter_->Next();
    if (!iter_->status().ok()) {
      return iter_->status();
    }
    if (iter_->Valid() && postings_counter_ != nullptr) {
      ++(*postings_counter_);
    }
    return Status::Ok();
  }

  Status Seek(std::string_view target_pk) override {
    if (!iter_ || !iter_->Valid()) {
      return Status::Ok();
    }
    if (CurrentPk() >= target_pk) {
      return Status::Ok();  // Monotonic no-op
    }

    // Adaptive short-step probe: a RocksDB `Seek()` re-runs MemTable skiplist
    // and multi-level SST binary searches (~10-20x the cost of `Next()`).
    // Probe up to 4 adjacent postings via `Next()` before issuing a full seek.
    constexpr uint32_t kShortStepProbeLimit = 4;
    for (uint32_t step = 0; step < kShortStepProbeLimit; ++step) {
      iter_->Next();
      if (!iter_->status().ok()) {
        return iter_->status();
      }
      if (!iter_->Valid()) {
        return Status::Ok();
      }
      if (postings_counter_ != nullptr) {
        ++(*postings_counter_);
      }
      if (CurrentPk() >= target_pk) {
        return Status::Ok();
      }
    }

    if (seeks_counter_ != nullptr) {
      ++(*seeks_counter_);
    }
    seek_buf_.clear();
    seek_buf_.reserve(term_prefix_.size() + target_pk.size());
    seek_buf_.append(term_prefix_);
    seek_buf_.append(target_pk);
    iter_->Seek(seek_buf_);
    if (!iter_->status().ok()) {
      return iter_->status();
    }
    if (iter_->Valid() && postings_counter_ != nullptr) {
      ++(*postings_counter_);
    }
    return Status::Ok();
  }

  [[nodiscard]] bool Valid() const noexcept override {
    return iter_ != nullptr && iter_->Valid();
  }

  [[nodiscard]] std::string_view CurrentPk() const noexcept override {
    assert(Valid());
    const std::string_view full_key = iter_->LogicalKey();
    assert(full_key.size() >= term_prefix_.size());
    return full_key.substr(term_prefix_.size());
  }

 private:
  const Transaction* txn_ = nullptr;
  std::string term_prefix_;
  std::string term_upper_;
  std::string seek_buf_;
  const ExecContext* exec_ctx_ = nullptr;
  uint64_t* seeks_counter_ = nullptr;
  uint64_t* postings_counter_ = nullptr;
  std::unique_ptr<TxnIterator> iter_;
};

// -----------------------------------------------------------------------------
// AndCursor — Leapfrog / Zig-Zag Streaming Intersection
// -----------------------------------------------------------------------------

class AndCursor final : public GinPkCursor {
 public:
  AndCursor(std::vector<std::unique_ptr<GinPkCursor>> children,
            const ExecContext* exec_ctx)
      : children_(std::move(children)),
        jump_wins_(children_.size(), 0u),
        exec_ctx_(exec_ctx) {}

  Status Open() override {
    if (children_.empty()) {
      valid_ = false;
      return Status::Ok();
    }
    for (auto& child : children_) {
      if (Status st = child->Open(); !st.ok()) {
        valid_ = false;
        return st;
      }
      if (!child->Valid()) {
        valid_ = false;
        return Status::Ok();
      }
    }

    // Seed adaptive driver selection with the child exhibiting the largest
    // initial PK gap (strong signal of lowest posting density).
    size_t best_idx = 0;
    for (size_t i = 1; i < children_.size(); ++i) {
      if (children_[i]->CurrentPk() > children_[best_idx]->CurrentPk()) {
        best_idx = i;
      }
    }
    driver_idx_ = best_idx;
    return AdvanceToIntersection();
  }

  Status Next() override {
    if (!valid_) {
      return Status::Ok();
    }
    if (Status st = children_[driver_idx_]->Next(); !st.ok()) {
      valid_ = false;
      return st;
    }
    if (!children_[driver_idx_]->Valid()) {
      valid_ = false;
      return Status::Ok();
    }
    return AdvanceToIntersection();
  }

  Status Seek(std::string_view target_pk) override {
    if (!valid_) {
      return Status::Ok();
    }
    if (CurrentPk() >= target_pk) {
      return Status::Ok();
    }
    for (auto& child : children_) {
      if (Status st = child->Seek(target_pk); !st.ok()) {
        valid_ = false;
        return st;
      }
      if (!child->Valid()) {
        valid_ = false;
        return Status::Ok();
      }
    }
    return AdvanceToIntersection();
  }

  [[nodiscard]] bool Valid() const noexcept override { return valid_; }

  [[nodiscard]] std::string_view CurrentPk() const noexcept override {
    assert(valid_);
    return children_[driver_idx_]->CurrentPk();
  }

 private:
  Status AdvanceToIntersection() {
    // Initialize `max_pk_` from the largest current PK across all children.
    size_t max_idx = driver_idx_;
    for (size_t i = 0; i < children_.size(); ++i) {
      if (!children_[i]->Valid()) {
        valid_ = false;
        return Status::Ok();
      }
      if (children_[i]->CurrentPk() > children_[max_idx]->CurrentPk()) {
        max_idx = i;
      }
    }
    max_pk_.assign(children_[max_idx]->CurrentPk());

    uint64_t seek_ops = 0;
    while (true) {
      bool all_equal = true;
      for (size_t i = 0; i < children_.size(); ++i) {
        if (!children_[i]->Valid()) {
          valid_ = false;
          return Status::Ok();
        }
        const std::string_view cur = children_[i]->CurrentPk();
        if (cur == max_pk_) {
          continue;
        }
        if (cur < max_pk_) {
          if (exec_ctx_ != nullptr && (++seek_ops & 1023u) == 0u) {
            if (Status cancel_st = exec_ctx_->CheckCancelled();
                !cancel_st.ok()) {
              valid_ = false;
              return cancel_st;
            }
          }
          if (Status st = children_[i]->Seek(max_pk_); !st.ok()) {
            valid_ = false;
            return st;
          }
          if (!children_[i]->Valid()) {
            valid_ = false;
            return Status::Ok();
          }
          const std::string_view after = children_[i]->CurrentPk();
          if (after > max_pk_) {
            max_pk_.assign(after);
            if (++jump_wins_[i] > jump_wins_[driver_idx_]) {
              driver_idx_ = i;
            }
            all_equal = false;
            break;
          }
        } else {
          max_pk_.assign(cur);
          if (++jump_wins_[i] > jump_wins_[driver_idx_]) {
            driver_idx_ = i;
          }
          all_equal = false;
          break;
        }
      }
      if (all_equal) {
        valid_ = true;
        return Status::Ok();
      }
    }
  }

  std::vector<std::unique_ptr<GinPkCursor>> children_;
  std::vector<uint64_t> jump_wins_;
  size_t driver_idx_ = 0;
  const ExecContext* exec_ctx_ = nullptr;
  std::string max_pk_;
  bool valid_ = false;
};

// -----------------------------------------------------------------------------
// Selectivity Ranking & Bloom-Probing Multi-Term AND Intersection
// -----------------------------------------------------------------------------

uint64_t DecodeBeU64(const char* p) noexcept {
  uint64_t v = 0;
  for (size_t i = 0; i < sizeof(uint64_t); ++i) {
    v = (v << 8u) | static_cast<uint8_t>(p[i]);
  }
  return v;
}

// Estimates posting selectivity in `[0.0, 1.0]` (smaller = rarer = better
// driver) using `ANALYZE` `JsonbColumnStats` when available, falling back to
// tag-based selectivity priors (`0x10` path hash and `0x03`/`0x04`/`0x07`
// scalar values before `0x06` bools and ubiquitous `0x01` key names).
double EstimateGinTermSelectivity(std::string_view gin_key,
                                  const JsonbColumnStats* stats) noexcept {
  if (gin_key.empty()) {
    return 1.0;
  }
  const uint8_t tag = static_cast<uint8_t>(gin_key[0]);

  // `jsonb_path_ops`: fixed 9-byte `[0x10][8B BE hash]`.
  if (tag == 0x10u && gin_key.size() == 9u) {
    if (stats != nullptr && stats->sampled_docs > 0) {
      const uint64_t h = DecodeBeU64(gin_key.data() + 1u);
      auto it = std::lower_bound(
          stats->top_path_vals.begin(), stats->top_path_vals.end(), h,
          [](const JsonbPathValFreq& entry, uint64_t target) noexcept {
            return entry.path_hash < target;
          });
      if (it != stats->top_path_vals.end() && it->path_hash == h) {
        return it->freq;
      }
      return stats->default_unseen_path_val_freq;
    }
    return 0.05;
  }

  // `jsonb_ops`: direct object-property string values (`0x03` / `0x04`),
  // numbers (`0x07`), and nulls (`0x05`) are typically far more selective than
  // ubiquitous key names (`0x01`). Break ties in favor of longer values.
  if (tag == 0x03u || tag == 0x04u) {
    const double len_bonus =
        static_cast<double>(std::min<size_t>(gin_key.size(), 64u)) * 1e-5;
    return 0.02 - len_bonus;
  }
  if (tag == 0x07u || tag == 0x05u) {
    return 0.03;
  }
  if (tag == 0x06u) {
    return 0.40;
  }

  // `jsonb_ops` key/array-elem tag `0x01`: decode single-chunk unescaped key
  // and consult `JsonbColumnStats::top_keys` so rare keys (e.g. `vip_code`)
  // outrank ubiquitous keys (e.g. `region`, `tier`).
  if (tag == 0x01u && stats != nullptr && stats->sampled_docs > 0) {
    // Prefix-free 8-byte chunked string encoding (`EncodeGinKeyOrElemString`):
    // for short keys, strip trailing `0x00` padding and chunk terminator bytes
    // only when single-chunk (`size == 10`: `[0x01][8B chunk][marker <= 8]`).
    if (gin_key.size() == 10u) {
      const uint8_t marker = static_cast<uint8_t>(gin_key[9]);
      if (marker <= 8u) {
        const std::string_view raw_key(gin_key.data() + 1u, marker);
        auto it = std::lower_bound(
            stats->top_keys.begin(), stats->top_keys.end(), raw_key,
            [](const JsonbKeyFreq& entry, std::string_view target) noexcept {
              return entry.key < target;
            });
        if (it != stats->top_keys.end() && it->key == raw_key) {
          return it->freq;
        }
        return stats->default_unseen_key_freq;
      }
    }
  }

  return 0.50;
}

// Hybrid multi-term `AND` intersection optimized for RocksDB `cf_index` with
// 14-bit Whole-Key Full Bloom Filters:
//   - Scans ONLY the rarest `driver` term sequentially in 64-PK batches (1
//     RocksDB iterator, zero `Seek()` calls).
//   - Cascades remaining `probe` terms rarest-first via sorted
//     `Transaction::MultiGet`, rejecting non-matching PKs in O(1) inside
//     `cf_index`'s 14-bit Bloom Filter and short-circuiting as soon as a batch
//     empties.
//   - Safety valve: if `driver` proves dense (`>= 256` driver postings scanned
//     with `< 10%` survival while more postings remain), seamlessly transitions
//     at `last_driver_pk + '\0'` to an adaptive Leapfrog `AndCursor` so skewed
//     queries without stats never degenerate to scanning a dense driver.
class BloomProbingAndCursor final : public GinPkCursor {
 public:
  static constexpr size_t kInitialProbeBatchSize = 128;
  static constexpr size_t kMaxProbeBatchSize = 256;
  static constexpr uint64_t kAdaptiveFallbackThreshold = 256;

  BloomProbingAndCursor(const Transaction* txn, uint32_t read_sid,
                        uint32_t index_id, std::vector<std::string> sorted_keys,
                        const ExecContext* exec_ctx, uint64_t* seeks_counter,
                        uint64_t* postings_counter)
      : txn_(txn),
        read_sid_(read_sid),
        index_id_(index_id),
        term_keys_(std::move(sorted_keys)),
        exec_ctx_(exec_ctx),
        seeks_counter_(seeks_counter),
        postings_counter_(postings_counter) {
    assert(term_keys_.size() >= 2u);
    term_prefixes_.reserve(term_keys_.size());
    term_uppers_.reserve(term_keys_.size());
    for (const std::string& gk : term_keys_) {
      std::string pref = KeyCodec::EncodeGinTermPrefix(read_sid_, index_id_, gk);
      std::string upper = KeyCodec::PrefixUpperBound(pref);
      term_prefixes_.push_back(std::move(pref));
      term_uppers_.push_back(std::move(upper));
    }
  }

  Status Open() override {
    if (seeks_counter_ != nullptr) {
      ++(*seeks_counter_);
    }
    const SessionActivity* activity =
        (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

    // Open ONLY the rarest driving term's iterator (`ScanRange` registers its
    // SSI range lock). For `SERIALIZABLE`, also lock every probe term's range
    // so concurrent phantom inserts on any probe term are caught identically
    // to opening all term iterators.
    driver_iter_ =
        txn_->ScanRange(term_prefixes_[0], term_uppers_[0],
                        ScanDirection::FORWARD, kOltpScanReadOptions, activity);
    if (!driver_iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "BloomProbingAndCursor: failed to open driver TxnIterator");
    }
    if (!driver_iter_->status().ok()) {
      return driver_iter_->status();
    }
    if (txn_->isolation_level() == IsolationLevel::SERIALIZABLE) {
      for (size_t t = 1; t < term_prefixes_.size(); ++t) {
        if (Status ssi_st =
                txn_->RecordSsiReadRange(term_prefixes_[t], term_uppers_[t]);
            !ssi_st.ok()) {
          return ssi_st;
        }
      }
    }

    return RefillReadyBatch();
  }

  Status Next() override {
    if (fallback_leapfrog_ != nullptr) {
      return fallback_leapfrog_->Next();
    }
    if (ready_idx_ < ready_pks_.size()) {
      ++ready_idx_;
    }
    if (ready_idx_ < ready_pks_.size()) {
      return Status::Ok();
    }
    return RefillReadyBatch();
  }

  Status Seek(std::string_view target_pk) override {
    if (fallback_leapfrog_ != nullptr) {
      return fallback_leapfrog_->Seek(target_pk);
    }
    while (ready_idx_ < ready_pks_.size() &&
           ready_pks_[ready_idx_] < target_pk) {
      ++ready_idx_;
    }
    if (ready_idx_ < ready_pks_.size()) {
      return Status::Ok();
    }
    if (pending_fallback_pk_.has_value()) {
      std::string after_pk = std::move(*pending_fallback_pk_);
      pending_fallback_pk_.reset();
      if (Status st = SwitchToLeapfrogAfter(after_pk); !st.ok()) {
        return st;
      }
      if (fallback_leapfrog_->Valid() &&
          fallback_leapfrog_->CurrentPk() < target_pk) {
        return fallback_leapfrog_->Seek(target_pk);
      }
      return Status::Ok();
    }
    if (!driver_iter_ || !driver_iter_->Valid()) {
      return Status::Ok();
    }

    const std::string_view cur_driver_pk = DriverCurrentPk();
    if (cur_driver_pk < target_pk) {
      if (seeks_counter_ != nullptr) {
        ++(*seeks_counter_);
      }
      seek_buf_.clear();
      seek_buf_.reserve(term_prefixes_[0].size() + target_pk.size());
      seek_buf_.append(term_prefixes_[0]);
      seek_buf_.append(target_pk);
      driver_iter_->Seek(seek_buf_);
      if (!driver_iter_->status().ok()) {
        return driver_iter_->status();
      }
    }
    return RefillReadyBatch();
  }

  [[nodiscard]] bool Valid() const noexcept override {
    if (fallback_leapfrog_ != nullptr) {
      return fallback_leapfrog_->Valid();
    }
    return ready_idx_ < ready_pks_.size();
  }

  [[nodiscard]] std::string_view CurrentPk() const noexcept override {
    if (fallback_leapfrog_ != nullptr) {
      return fallback_leapfrog_->CurrentPk();
    }
    assert(ready_idx_ < ready_pks_.size());
    return ready_pks_[ready_idx_];
  }

 private:
  [[nodiscard]] std::string_view DriverCurrentPk() const noexcept {
    const std::string_view full = driver_iter_->LogicalKey();
    assert(full.size() >= term_prefixes_[0].size());
    return full.substr(term_prefixes_[0].size());
  }

  // Transitions cleanly from Bloom-probe mode to adaptive Leapfrog `AndCursor`
  // strictly after `last_checked_pk` (no duplicates, no skipped rows).
  Status SwitchToLeapfrogAfter(std::string_view last_checked_pk) {
    driver_iter_.reset();
    ready_pks_.clear();
    ready_idx_ = 0;

    std::vector<std::unique_ptr<GinPkCursor>> children;
    children.reserve(term_keys_.size());
    for (const std::string& gk : term_keys_) {
      children.push_back(std::make_unique<TermCursor>(
          txn_, read_sid_, index_id_, gk, exec_ctx_, seeks_counter_,
          postings_counter_));
    }
    fallback_leapfrog_ =
        std::make_unique<AndCursor>(std::move(children), exec_ctx_);
    if (Status st = fallback_leapfrog_->Open(); !st.ok()) {
      fallback_leapfrog_.reset();
      return st;
    }
    if (!fallback_leapfrog_->Valid()) {
      return Status::Ok();
    }

    // `last_checked_pk + '\0'` is the exact bytewise successor of
    // `last_checked_pk`, skipping every PK already evaluated by Bloom probing.
    std::string next_pk;
    next_pk.reserve(last_checked_pk.size() + 1u);
    next_pk.append(last_checked_pk);
    next_pk.push_back('\0');
    return fallback_leapfrog_->Seek(next_pk);
  }

  Status RefillReadyBatch() {
    ready_pks_.clear();
    ready_idx_ = 0;

    if (pending_fallback_pk_.has_value()) {
      std::string after_pk = std::move(*pending_fallback_pk_);
      pending_fallback_pk_.reset();
      return SwitchToLeapfrogAfter(after_pk);
    }

    while (driver_iter_ && driver_iter_->Valid()) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      candidates_.clear();
      candidates_.reserve(current_batch_size_);
      while (candidates_.size() < current_batch_size_ &&
             driver_iter_->Valid()) {
        const std::string_view pk = DriverCurrentPk();
        candidates_.emplace_back(pk.data(), pk.size());
        ++driver_rows_scanned_;
        if (postings_counter_ != nullptr) {
          ++(*postings_counter_);
        }
        driver_iter_->Next();
        if (!driver_iter_->status().ok()) {
          return driver_iter_->status();
        }
      }
      if (candidates_.empty()) {
        break;
      }

      if (current_batch_size_ < kMaxProbeBatchSize) {
        current_batch_size_ =
            std::min(current_batch_size_ * 2u, kMaxProbeBatchSize);
      }

      const std::string last_checked_pk = candidates_.back();

      // Cascade `MultiGet` Bloom-filter probes across remaining terms in
      // rarest-first order, using a single flat reusable arena (`probe_arena_`)
      // to eliminate per-key heap allocations and short-circuiting immediately
      // when zero candidates survive.
      for (size_t t = 1; t < term_prefixes_.size() && !candidates_.empty();
           ++t) {
        if (seeks_counter_ != nullptr) {
          ++(*seeks_counter_);
        }
        const std::string& pref = term_prefixes_[t];
        size_t total_bytes = 0;
        for (const std::string& pk : candidates_) {
          total_bytes += pref.size() + pk.size();
        }
        probe_arena_.clear();
        probe_arena_.reserve(total_bytes);
        probe_offsets_.clear();
        probe_offsets_.reserve(candidates_.size() + 1u);
        probe_offsets_.push_back(0u);
        for (const std::string& pk : candidates_) {
          probe_arena_.append(pref);
          probe_arena_.append(pk);
          probe_offsets_.push_back(probe_arena_.size());
        }

        probe_views_.clear();
        probe_views_.reserve(candidates_.size());
        const char* base = probe_arena_.data();
        for (size_t i = 0; i < candidates_.size(); ++i) {
          probe_views_.emplace_back(base + probe_offsets_[i],
                                    probe_offsets_[i + 1u] - probe_offsets_[i]);
        }

        auto mg_res = txn_->MultiGet(probe_views_, kOltpScanReadOptions);
        if (!mg_res.ok()) {
          return mg_res.status();
        }
        const auto& found = mg_res.value();

        size_t keep = 0;
        for (size_t i = 0; i < candidates_.size(); ++i) {
          if (found[i].has_value()) {
            if (keep != i) {
              candidates_[keep] = std::move(candidates_[i]);
            }
            ++keep;
          }
        }
        candidates_.resize(keep);
      }

      probe_survivors_ += candidates_.size();

      // Adaptive safety valve: if our initial driver scanned >= 256 rows with
      // < 10% survival and still has more rows, switch to Leapfrog so a rarer
      // probe term takes over in O(log N) jumps.
      const bool should_fallback =
          driver_iter_->Valid() &&
          driver_rows_scanned_ >= kAdaptiveFallbackThreshold &&
          probe_survivors_ * 10u < driver_rows_scanned_;

      if (!candidates_.empty()) {
        ready_pks_.swap(candidates_);
        if (should_fallback) {
          pending_fallback_pk_ = last_checked_pk;
        }
        return Status::Ok();
      }

      if (should_fallback) {
        return SwitchToLeapfrogAfter(last_checked_pk);
      }
    }

    return Status::Ok();
  }

  const Transaction* txn_ = nullptr;
  uint32_t read_sid_ = 0;
  uint32_t index_id_ = 0;
  std::vector<std::string> term_keys_;
  std::vector<std::string> term_prefixes_;
  std::vector<std::string> term_uppers_;
  const ExecContext* exec_ctx_ = nullptr;
  uint64_t* seeks_counter_ = nullptr;
  uint64_t* postings_counter_ = nullptr;

  std::unique_ptr<TxnIterator> driver_iter_;
  std::string seek_buf_;
  std::vector<std::string> candidates_;
  std::string probe_arena_;
  std::vector<size_t> probe_offsets_;
  std::vector<std::string_view> probe_views_;
  std::vector<std::string> ready_pks_;
  size_t ready_idx_ = 0;
  size_t current_batch_size_ = kInitialProbeBatchSize;
  uint64_t driver_rows_scanned_ = 0;
  uint64_t probe_survivors_ = 0;
  std::optional<std::string> pending_fallback_pk_;

  std::unique_ptr<AndCursor> fallback_leapfrog_;
};

// -----------------------------------------------------------------------------
// OrCursor — Deduplicated Ascending Streaming Union
// -----------------------------------------------------------------------------

class OrCursor final : public GinPkCursor {
 public:
  explicit OrCursor(std::vector<std::unique_ptr<GinPkCursor>> children)
      : children_(std::move(children)) {}

  Status Open() override {
    for (auto& child : children_) {
      if (Status st = child->Open(); !st.ok()) {
        valid_ = false;
        return st;
      }
    }
    RecomputeMin();
    return Status::Ok();
  }

  Status Next() override {
    if (!valid_) {
      return Status::Ok();
    }

    // Advance every child currently sitting on `min_pk_` to guarantee strict
    // ascending deduplication across overlapping posting lists.
    if (children_.size() <= 8u) {
      for (auto& child : children_) {
        if (child->Valid() && child->CurrentPk() == min_pk_) {
          if (Status st = child->Next(); !st.ok()) {
            valid_ = false;
            return st;
          }
        }
      }
      RecomputeMin();
      return Status::Ok();
    }

    auto heap_greater = [this](size_t a, size_t b) noexcept {
      return children_[a]->CurrentPk() > children_[b]->CurrentPk();
    };
    while (!heap_.empty() && children_[heap_.front()]->CurrentPk() == min_pk_) {
      const size_t idx = heap_.front();
      std::pop_heap(heap_.begin(), heap_.end(), heap_greater);
      heap_.pop_back();

      if (Status st = children_[idx]->Next(); !st.ok()) {
        valid_ = false;
        return st;
      }
      if (children_[idx]->Valid()) {
        heap_.push_back(idx);
        std::push_heap(heap_.begin(), heap_.end(), heap_greater);
      }
    }

    if (heap_.empty()) {
      valid_ = false;
      return Status::Ok();
    }
    min_pk_.assign(children_[heap_.front()]->CurrentPk());
    valid_ = true;
    return Status::Ok();
  }

  Status Seek(std::string_view target_pk) override {
    if (!valid_) {
      return Status::Ok();
    }
    if (min_pk_ >= target_pk) {
      return Status::Ok();
    }
    for (auto& child : children_) {
      if (child->Valid() && child->CurrentPk() < target_pk) {
        if (Status st = child->Seek(target_pk); !st.ok()) {
          valid_ = false;
          return st;
        }
      }
    }
    RecomputeMin();
    return Status::Ok();
  }

  [[nodiscard]] bool Valid() const noexcept override { return valid_; }

  [[nodiscard]] std::string_view CurrentPk() const noexcept override {
    assert(valid_);
    return min_pk_;
  }

 private:
  void RecomputeMin() {
    valid_ = false;
    if (children_.size() <= 8u) {
      for (const auto& child : children_) {
        if (!child->Valid()) {
          continue;
        }
        const std::string_view pk = child->CurrentPk();
        if (!valid_ || pk < min_pk_) {
          min_pk_.assign(pk);
          valid_ = true;
        }
      }
      return;
    }

    heap_.clear();
    for (size_t i = 0; i < children_.size(); ++i) {
      if (children_[i]->Valid()) {
        heap_.push_back(i);
      }
    }
    if (heap_.empty()) {
      return;
    }
    auto heap_greater = [this](size_t a, size_t b) noexcept {
      return children_[a]->CurrentPk() > children_[b]->CurrentPk();
    };
    std::make_heap(heap_.begin(), heap_.end(), heap_greater);
    min_pk_.assign(children_[heap_.front()]->CurrentPk());
    valid_ = true;
  }

  std::vector<std::unique_ptr<GinPkCursor>> children_;
  std::vector<size_t> heap_;
  std::string min_pk_;
  bool valid_ = false;
};

}  // namespace

// -----------------------------------------------------------------------------
// PhysicalGinIndexScan Lifecycle & Streaming Execution
// -----------------------------------------------------------------------------

PhysicalGinIndexScan::PhysicalGinIndexScan(
    std::shared_ptr<const TableCatalogEntry> table, IndexCatalogEntry index,
    GinScanExpr gin_expr, std::vector<uint32_t> projected_col_indices,
    std::vector<uint32_t> fetch_col_indices,
    std::unique_ptr<PhysicalExpr> residual_filter, const Transaction* txn,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node,
    std::vector<uint8_t> skip_detoast_columns)
    : table_(std::move(table)),
      index_(std::move(index)),
      gin_expr_(std::move(gin_expr)),
      projected_col_indices_(std::move(projected_col_indices)),
      fetch_col_indices_(std::move(fetch_col_indices)),
      residual_filter_(std::move(residual_filter)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node),
      skip_detoast_columns_(std::move(skip_detoast_columns)) {
  if (table_ != nullptr) {
    full_schema_types_.reserve(table_->columns.size());
    for (const ColumnDef& col : table_->columns) {
      full_schema_types_.push_back(col.type);
    }
    output_types_.reserve(projected_col_indices_.size());
    for (uint32_t col_idx : projected_col_indices_) {
      output_types_.push_back(ResolveProjectedColumnType(*table_, col_idx));
    }

    // Ensure `fetch_col_indices_` covers every physical projected column
    // (excluding virtual `kPartitionTableIdColIdx`) and stays sorted/deduped.
    for (uint32_t col_idx : projected_col_indices_) {
      if (col_idx != kPartitionTableIdColIdx) {
        fetch_col_indices_.push_back(col_idx);
      }
    }
    std::sort(fetch_col_indices_.begin(), fetch_col_indices_.end());
    fetch_col_indices_.erase(
        std::unique(fetch_col_indices_.begin(), fetch_col_indices_.end()),
        fetch_col_indices_.end());
  }
}

PhysicalGinIndexScan::~PhysicalGinIndexScan() noexcept { Close(); }

void PhysicalGinIndexScan::FlushTelemetry() noexcept {
  if (telemetry_flushed_) {
    return;
  }
  telemetry_flushed_ = true;
  if (telemetry_ != nullptr && plan_node_ != nullptr) {
    telemetry_->AddGinIndexStats(plan_node_, gin_seeks_, gin_postings_,
                                 gin_candidates_, gin_recheck_filtered_,
                                 fallback_exact_);
    if (toast_fetches_ > 0 || toast_bytes_read_ > 0) {
      telemetry_->AddToastStats(plan_node_, toast_fetches_, toast_bytes_read_);
    }
  }
}

void PhysicalGinIndexScan::Close() noexcept {
  root_cursor_.reset();
  fallback_iter_.reset();
  FlushTelemetry();
}

Result<jsonb::GinQueryNode> PhysicalGinIndexScan::EvalGinScanExpr(
    const GinScanExpr& expr, GinOpClassKind opclass,
    const DataChunk& empty_one_row) {
  if (expr.kind == GinScanExprKind::PREDICATE) {
    if (expr.rhs_expr == nullptr) {
      return jsonb::GinQueryNode{jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED,
                                 {},
                                 {}};
    }
    Vector rhs_vec(expr.rhs_expr->return_type, 1);
    if (Status st = ExpressionExecutor::Evaluate(
            *expr.rhs_expr, empty_one_row, &rhs_vec, exec_ctx_);
        !st.ok()) {
      return st;
    }

    if (expr.op == BinaryOp::JSON_PATH_EXISTS ||
        expr.op == BinaryOp::JSON_PATH_MATCH) {
      // Evaluate ALL scan-invariant arguments left-to-right BEFORE checking
      // NULLs so argument-evaluation errors (e.g. `1/0`) match `SeqScan` /
      // `ExpressionExecutor` argument-fault parity even when an earlier
      // argument is NULL.
      const Value path_val = rhs_vec.GetValue(0);

      std::optional<Value> vars_val;
      if (expr.vars_expr != nullptr) {
        Vector vars_vec(expr.vars_expr->return_type, 1);
        if (Status st = ExpressionExecutor::Evaluate(
                *expr.vars_expr, empty_one_row, &vars_vec, exec_ctx_);
            !st.ok()) {
          return st;
        }
        vars_val = vars_vec.GetValue(0);
      }

      std::optional<Value> silent_val;
      if (expr.silent_expr != nullptr) {
        Vector silent_vec(expr.silent_expr->return_type, 1);
        if (Status st = ExpressionExecutor::Evaluate(
                *expr.silent_expr, empty_one_row, &silent_vec, exec_ctx_);
            !st.ok()) {
          return st;
        }
        silent_val = silent_vec.GetValue(0);
      }

      if (path_val.IsNull() || (vars_val.has_value() && vars_val->IsNull()) ||
          (silent_val.has_value() && silent_val->IsNull())) {
        return jsonb::GinQueryNode{jsonb::GinQueryNodeKind::EMPTY_MATCH, {}, {}};
      }
      if (path_val.Type().id != TypeId::JSONPATH) {
        return jsonb::GinQueryNode{jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED,
                                   {},
                                   {}};
      }

      std::optional<std::string_view> vars_sv;
      if (vars_val.has_value()) {
        if (vars_val->Type().id != TypeId::JSONB) {
          return jsonb::GinQueryNode{
              jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED, {}, {}};
        }
        vars_sv = vars_val->GetJsonb();
      }

      const bool silent =
          silent_val.has_value() ? silent_val->GetBool() : expr.default_silent;

      return jsonpath::ExtractJsonPathGinQueryPlan(
          opclass, expr.op == BinaryOp::JSON_PATH_MATCH,
          path_val.GetJsonpath(), vars_sv, silent);
    }

    return jsonb::ExtractGinQueryPlan(opclass, expr.op, rhs_vec.GetValue(0));
  }

  jsonb::GinQueryNode out;
  out.kind = (expr.kind == GinScanExprKind::AND) ? jsonb::GinQueryNodeKind::AND
                                                 : jsonb::GinQueryNodeKind::OR;
  out.children.reserve(expr.children.size());
  for (const GinScanExpr& child : expr.children) {
    auto sub = EvalGinScanExpr(child, opclass, empty_one_row);
    if (!sub.ok()) {
      return sub.status();
    }
    out.children.push_back(std::move(sub).value());
  }
  return out;
}

std::unique_ptr<GinPkCursor> PhysicalGinIndexScan::BuildCursorTree(
    const jsonb::GinQueryNode& node, uint32_t read_sid) {
  // Fetch optional `JsonbColumnStats` for the indexed column (lock-free live
  // snapshot) to rank `AND` terms rarest-first before opening any iterators.
  std::shared_ptr<const TableStats> stats_pin;
  const JsonbColumnStats* jstats = nullptr;
  if (exec_ctx_ != nullptr && exec_ctx_->services.catalog != nullptr &&
      table_ != nullptr && !index_.key_columns.empty()) {
    const uint32_t col_idx = index_.key_columns[0].col_idx;
    if (col_idx < table_->columns.size()) {
      const uint32_t col_id = table_->columns[col_idx].col_id;
      const LiveTableStatsView live =
          exec_ctx_->services.catalog->GetLiveTableStats(table_->table_id,
                                                         txn_);
      if (live.base != nullptr) {
        stats_pin = live.base;
        if (const ColumnStats* cs = stats_pin->FindColumnStats(col_id);
            cs != nullptr && cs->jsonb_stats.has_value()) {
          jstats = &(*cs->jsonb_stats);
        }
      }
    }
  }

  switch (node.kind) {
    case jsonb::GinQueryNodeKind::TERM:
      return std::make_unique<TermCursor>(txn_, read_sid, index_.index_id,
                                          node.key, exec_ctx_, &gin_seeks_,
                                          &gin_postings_);

    case jsonb::GinQueryNodeKind::AND: {
      bool all_terms = (node.children.size() >= 2u);
      for (const jsonb::GinQueryNode& c : node.children) {
        if (c.kind != jsonb::GinQueryNodeKind::TERM) {
          all_terms = false;
          break;
        }
      }
      if (all_terms) {
        std::vector<std::pair<double, std::string>> ranked;
        ranked.reserve(node.children.size());
        for (const jsonb::GinQueryNode& c : node.children) {
          ranked.emplace_back(EstimateGinTermSelectivity(c.key, jstats), c.key);
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& a, const auto& b) noexcept {
                           return a.first < b.first;
                         });
        std::vector<std::string> sorted_keys;
        sorted_keys.reserve(ranked.size());
        for (auto& [sel, key] : ranked) {
          (void)sel;
          sorted_keys.push_back(std::move(key));
        }
        return std::make_unique<BloomProbingAndCursor>(
            txn_, read_sid, index_.index_id, std::move(sorted_keys), exec_ctx_,
            &gin_seeks_, &gin_postings_);
      }

      // Mixed AND (containing nested OR/AND sub-trees): sort direct TERM
      // children rarest-first ahead of compound children for Leapfrog.
      std::vector<std::pair<double, size_t>> order;
      order.reserve(node.children.size());
      for (size_t i = 0; i < node.children.size(); ++i) {
        const double score =
            (node.children[i].kind == jsonb::GinQueryNodeKind::TERM)
                ? EstimateGinTermSelectivity(node.children[i].key, jstats)
                : 0.75;
        order.emplace_back(score, i);
      }
      std::stable_sort(order.begin(), order.end(),
                       [](const auto& a, const auto& b) noexcept {
                         return a.first < b.first;
                       });

      std::vector<std::unique_ptr<GinPkCursor>> children;
      children.reserve(node.children.size());
      for (const auto& [score, idx] : order) {
        (void)score;
        children.push_back(BuildCursorTree(node.children[idx], read_sid));
      }
      return std::make_unique<AndCursor>(std::move(children), exec_ctx_);
    }

    case jsonb::GinQueryNodeKind::OR: {
      std::vector<std::unique_ptr<GinPkCursor>> children;
      children.reserve(node.children.size());
      for (const jsonb::GinQueryNode& c : node.children) {
        children.push_back(BuildCursorTree(c, read_sid));
      }
      return std::make_unique<OrCursor>(std::move(children));
    }

    case jsonb::GinQueryNodeKind::EMPTY_MATCH:
    case jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED:
      return nullptr;
  }
  return nullptr;
}

Status PhysicalGinIndexScan::InitializeOnce() {
  if (initialized_) {
    return Status::Ok();
  }
  initialized_ = true;

  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalGinIndexScan: null table or transaction");
  }
  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  read_sid_ = table_->effective_storage_id_for_read_ts(txn_->read_ts());
  txn_->RecordStorageTableMapping(read_sid_, table_->table_id);

  const GinIndexSpec* gspec = index_.SpecAs<GinIndexSpec>();
  const GinOpClassKind opclass =
      (gspec != nullptr) ? gspec->opclass : GinOpClassKind::JSONB_OPS;

  // Evaluate scan-invariant RHS expressions (`const` / `$1` param) once.
  DataChunk empty_one_row;
  empty_one_row.Initialize({}, /*capacity=*/1);
  empty_one_row.SetCardinality(1);

  auto raw_plan = EvalGinScanExpr(gin_expr_, opclass, empty_one_row);
  if (!raw_plan.ok()) {
    return raw_plan.status();
  }
  const jsonb::GinQueryNode plan =
      jsonb::SimplifyGinQueryNode(std::move(raw_plan).value());

  if (plan.kind == jsonb::GinQueryNodeKind::EMPTY_MATCH) {
    exhausted_ = true;
    return Status::Ok();
  }

  if (plan.kind == jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED) {
    fallback_exact_ = true;
    const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(read_sid_);
    const std::string tbl_upper = KeyCodec::PrefixUpperBound(tbl_prefix);
    const SessionActivity* activity =
        (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;
    fallback_iter_ = txn_->ScanRange(tbl_prefix, tbl_upper,
                                     ScanDirection::FORWARD,
                                     kOltpScanReadOptions, activity);
    if (!fallback_iter_) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalGinIndexScan: failed to open fallback TxnIterator");
    }
    return fallback_iter_->status();
  }

  root_cursor_ = BuildCursorTree(plan, read_sid_);
  if (!root_cursor_) {
    exhausted_ = true;
    return Status::Ok();
  }
  if (Status st = root_cursor_->Open(); !st.ok()) {
    return st;
  }
  if (!root_cursor_->Valid()) {
    exhausted_ = true;
  }
  return Status::Ok();
}

Status PhysicalGinIndexScan::FilterAndProjectBatch(
    const std::vector<std::string_view>& live_payloads, DataChunk* out) {
  const size_t n = live_payloads.size();
  if (n == 0) {
    out->SetCardinality(0);
    return Status::Ok();
  }

  // Zero-column `COUNT(*)` with no residual filter (not normally reachable for
  // GIN since exact recheck is mandatory, but guarded cleanly).
  if (residual_filter_ == nullptr && projected_col_indices_.empty()) {
    if (out->capacity() < n) {
      out->Initialize(output_types_, std::max(n, kGinBatchSize));
    } else {
      out->Reset();
    }
    out->SetCardinality(n);
    return Status::Ok();
  }

  if (eval_batch_chunk_.column_count() != full_schema_types_.size() ||
      eval_batch_chunk_.capacity() < n) {
    eval_batch_chunk_.Initialize(full_schema_types_,
                                 std::max(n, kGinBatchSize));
  } else {
    eval_batch_chunk_.Reset();
  }

  std::vector<ProjectedColumnTarget> fetch_targets;
  fetch_targets.reserve(fetch_col_indices_.size());
  for (uint32_t col_idx : fetch_col_indices_) {
    fetch_targets.push_back(ProjectedColumnTarget{col_idx, col_idx});
  }

  TxnToastResolver toast_resolver(txn_, /*include_statement=*/false,
                                  kOltpScanReadOptions);
  Status dec_st = DecodeLiveRowBatchColumnsToChunk(
      live_payloads, *table_, full_schema_types_, fetch_targets,
      &eval_batch_chunk_, &toast_resolver, skip_detoast_columns_);
  toast_fetches_ += toast_resolver.toast_fetches();
  toast_bytes_read_ += toast_resolver.toast_bytes();
  if (!dec_st.ok()) {
    return dec_st;
  }
  eval_batch_chunk_.SetCardinality(n);

  std::vector<uint32_t> passing;
  passing.reserve(n);
  if (residual_filter_ != nullptr) {
    Vector pred_vec(LogicalType{TypeId::BOOLEAN}, n);
    if (Status st = ExpressionExecutor::Evaluate(
            *residual_filter_, eval_batch_chunk_, &pred_vec, exec_ctx_);
        !st.ok()) {
      return st;
    }
    for (size_t r = 0; r < n; ++r) {
      if (!pred_vec.IsNull(r) && pred_vec.GetBool(r)) {
        passing.push_back(static_cast<uint32_t>(r));
      } else {
        ++gin_recheck_filtered_;
      }
    }
  } else {
    for (size_t r = 0; r < n; ++r) {
      passing.push_back(static_cast<uint32_t>(r));
    }
  }

  if (passing.empty()) {
    out->SetCardinality(0);
    return Status::Ok();
  }

  if (projected_col_indices_.empty()) {
    if (out->capacity() < passing.size()) {
      out->Initialize(output_types_, std::max(passing.size(), kGinBatchSize));
    } else {
      out->Reset();
    }
    out->SetCardinality(passing.size());
    return Status::Ok();
  }

  if (out->capacity() < passing.size()) {
    out->Initialize(output_types_, passing.size());
  } else {
    out->Reset();
  }

  for (size_t out_c = 0; out_c < projected_col_indices_.size(); ++out_c) {
    Vector& dst_col = out->data(out_c);
    if (projected_col_indices_[out_c] == kPartitionTableIdColIdx) {
      const Value tid_val =
          Value::MakeInt4(static_cast<int32_t>(table_->table_id));
      for (size_t i = 0; i < passing.size(); ++i) {
        dst_col.SetValue(i, tid_val);
      }
      continue;
    }
    const Vector& src_col =
        eval_batch_chunk_.data(projected_col_indices_[out_c]);
    for (size_t i = 0; i < passing.size(); ++i) {
      dst_col.SetValue(i, src_col.GetValue(passing[i]));
    }
  }
  out->SetCardinality(passing.size());
  return Status::Ok();
}

Result<SourceResult> PhysicalGinIndexScan::PullCursorBatch(DataChunk* chunk) {
  while (!exhausted_) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    multiget_keys_.clear();
    multiget_keys_.reserve(kGinBatchSize);

    while (multiget_keys_.size() < kGinBatchSize && root_cursor_->Valid()) {
      std::string table_key;
      KeyCodec::BuildTableLogicalKeyFromGinEntry(
          read_sid_, root_cursor_->CurrentPk(), &table_key);
      multiget_keys_.push_back(std::move(table_key));

      if (Status st = root_cursor_->Next(); !st.ok()) {
        return st;
      }
    }

    if (multiget_keys_.empty()) {
      exhausted_ = true;
      FlushTelemetry();
      return SourceResult::FINISHED;
    }

    gin_candidates_ += multiget_keys_.size();

    std::vector<std::string_view> mg_views;
    mg_views.reserve(multiget_keys_.size());
    for (const std::string& k : multiget_keys_) {
      mg_views.emplace_back(k);
    }

    auto mg_res = txn_->MultiGet(mg_views);
    if (!mg_res.ok()) {
      return mg_res.status();
    }
    const auto& fetched = mg_res.value();

    std::vector<std::string_view> live_payloads;
    live_payloads.reserve(fetched.size());
    for (const auto& opt_row : fetched) {
      if (opt_row.has_value()) {
        live_payloads.emplace_back(*opt_row);
      }
    }

    if (Status st = FilterAndProjectBatch(live_payloads, chunk); !st.ok()) {
      return st;
    }
    if (chunk->size() > 0) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
    if (!root_cursor_->Valid()) {
      exhausted_ = true;
    }
  }

  FlushTelemetry();
  return SourceResult::FINISHED;
}

Result<SourceResult> PhysicalGinIndexScan::PullFallbackBatch(DataChunk* chunk) {
  while (!exhausted_) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    fallback_payload_buf_.clear();
    fallback_payload_buf_.reserve(kGinBatchSize);

    while (fallback_payload_buf_.size() < kGinBatchSize &&
           fallback_iter_->Valid()) {
      fallback_payload_buf_.emplace_back(fallback_iter_->Value());
      fallback_iter_->Next();
      if (!fallback_iter_->status().ok()) {
        return fallback_iter_->status();
      }
    }

    if (fallback_payload_buf_.empty()) {
      exhausted_ = true;
      FlushTelemetry();
      return SourceResult::FINISHED;
    }

    gin_candidates_ += fallback_payload_buf_.size();

    std::vector<std::string_view> views;
    views.reserve(fallback_payload_buf_.size());
    for (const std::string& s : fallback_payload_buf_) {
      views.emplace_back(s);
    }

    if (Status st = FilterAndProjectBatch(views, chunk); !st.ok()) {
      return st;
    }
    if (chunk->size() > 0) {
      return SourceResult::HAVE_MORE_OUTPUT;
    }
    if (!fallback_iter_->Valid()) {
      exhausted_ = true;
    }
  }

  FlushTelemetry();
  return SourceResult::FINISHED;
}

Result<SourceResult> PhysicalGinIndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalGinIndexScan::GetData: null chunk");
  }
  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalGinIndexScan::GetData: output chunk column count mismatch");
  }
  if (Status st = InitializeOnce(); !st.ok()) {
    return st;
  }
  if (exhausted_) {
    FlushTelemetry();
    return SourceResult::FINISHED;
  }
  if (fallback_exact_) {
    return PullFallbackBatch(chunk);
  }
  return PullCursorBatch(chunk);
}

}  // namespace rocksql
