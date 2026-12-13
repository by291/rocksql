#pragma once

// =============================================================================
// execution/runtime_filter.hpp — Hash Join Runtime Filters (Bloom + Min/Max)
// =============================================================================
//
// Implements build-side Runtime Filters populated by `HashJoinBuildSink` and
// evaluated on Probe-side `PhysicalSeqScan` / `PhysicalIndexScan` operators:
//   - Empty / all-NULL build instant short-circuit (0 RocksDB seeks).
//   - Exact Min/Max range pruning using PostgreSQL canonical total order
//     (`CompareNonNullPgValues`, automatically disabled on `FLOAT8 NaN` or
//     `JSONB`), tightening `PhysicalIndexScan` bounds inside
//     `EnsureBoundsEvaluated()`.
//   - Cache-line-aligned `BlockedBloomFilter` (64-byte blocks, 4 bit probes)
//     keyed by `RowLayout::HashVectorTuple` / `HashCompactRowRange` so
//     `-0.0 == +0.0`, canonical `INTERVAL`/`JSONB`, and `NUMERIC` match
//     `HashJoin` bit-for-bit with zero false negatives.
//
// Member Destruction Order Invariant:
//   `RuntimeFilterState::tracker` is declared FIRST (before `bloom`) so all
//   tracked Bloom bytes are released before `tracker` destructs.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/base/config.hpp"
#include "common/memory_pool.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/tuple_data_collection.hpp"

namespace rocksql {

// 64-byte cache-line-aligned Blocked Bloom Filter using 4 bit probes per
// 64-bit canonical hash. All memory is reserved through `OperatorMemoryPool`
// via `TryReserve` so global `max_query_memory_bytes` caps degrade gracefully
// to Min/Max without aborting queries.
class BlockedBloomFilter {
 public:
  struct alignas(64) Block {
    uint64_t words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  };

  BlockedBloomFilter() = default;
  ~BlockedBloomFilter() noexcept { Reset(); }

  BlockedBloomFilter(const BlockedBloomFilter&) = delete;
  BlockedBloomFilter& operator=(const BlockedBloomFilter&) = delete;
  BlockedBloomFilter(BlockedBloomFilter&& other) noexcept;
  BlockedBloomFilter& operator=(BlockedBloomFilter&& other) noexcept;

  // Initializes a power-of-2 block array sized for `expected_keys` (~12 bits
  // per key, capped at `max_bytes`). On `TryReserve` failure, halves the block
  // count down to 1 block or disables the Bloom filter cleanly.
  void Init(size_t expected_keys, OperatorMemoryPool* tracker,
            size_t max_bytes = 256ULL * 1024ULL);

  // Releases tracked bytes and disables the Bloom filter.
  void Reset() noexcept;

  // Inserts a canonical 64-bit hash into one cache-line block.
  void InsertHash(uint64_t hash) noexcept;

  // Returns false iff `hash` is guaranteed absent; returns true if the filter
  // is disabled or all 4 probe bits are set (zero false negatives).
  [[nodiscard]] bool MayContainHash(uint64_t hash) const noexcept;

  // Issues a read prefetch for the 64-byte cache-line block probed by
  // `MayContainHash(hash)` to hide L2/L3 cache latency during batch probing.
  inline void PrefetchBlock(uint64_t hash) const noexcept {
    if (enabled_ && num_blocks_ > 0) {
      const size_t block_idx =
          static_cast<size_t>(hash >> 32) & (num_blocks_ - 1);
      __builtin_prefetch(&blocks_[block_idx], 0, 1);
    }
  }

  // Disables the Bloom filter if inserted key count saturates the bit array
  // (`inserted_count > bit_count / 2`), preserving zero false negatives while
  // letting exact Min/Max bounds remain active.
  void CheckSaturation() noexcept;

  // Bitwise-OR merges `other` into `*this`. Disables Bloom if shapes differ or
  // either side is disabled.
  void MergeFrom(const BlockedBloomFilter& other) noexcept;

  [[nodiscard]] bool enabled() const noexcept { return enabled_; }
  [[nodiscard]] size_t num_blocks() const noexcept { return num_blocks_; }
  [[nodiscard]] uint64_t inserted_count() const noexcept {
    return inserted_count_;
  }

 private:
  OperatorMemoryPool* tracker_ = nullptr;
  std::vector<Block> blocks_;
  size_t num_blocks_ = 0;
  uint64_t reserved_bytes_ = 0;
  uint64_t inserted_count_ = 0;
  bool enabled_ = false;
};

// Runtime state for a single or multi-column composite HashJoin build key
// pushed down to one or more Probe-side scan nodes. Immutable and lock-free to
// read once `published == true`.
//
// Member Destruction Order: `tracker` MUST be declared FIRST before `bloom`
// and tracked exact/bitset vectors, and `~RuntimeFilterState()` releases
// tracked exact/bitset bytes before `tracker` destructs.
struct RuntimeFilterState {
  // Maximum distinct build keys eligible for zero-false-positive exact `IN`-list
  // representation before falling back to `BlockedBloomFilter`.
  static constexpr size_t kMaxExactRfKeys = 128;

  // Maximum integer value span (`max - min`) eligible for a branchless O(1)
  // dense `uint64_t` bitset on small (`<= kMaxExactRfKeys`) exact sets
  // (`<= 520` bytes per filter).
  static constexpr int64_t kMaxDenseBitsetSpan = 4096;

  // Maximum integer value span (`max - min`) eligible for a 0%-FP dense
  // `uint64_t` bitset on large (`> kMaxExactRfKeys`) in-memory builds
  // (`(1LL << 21) - 1`, exact `32,768` words = `256 KiB`).
  static constexpr int64_t kMaxLargeDenseBitsetSpan = 2'097'151;

  // Single-column Runtime Filter constructors.
  explicit RuntimeFilterState(uint32_t id, const LogicalType& type,
                              RootMemoryPool* mem_mgr = nullptr,
                              uint64_t work_mem_bytes = kDefaultWorkMemBytes,
                              MemoryClass mem_class = MemoryClass::STANDARD);
  RuntimeFilterState(uint32_t id, const LogicalType& type,
                     std::shared_ptr<QueryMemoryPool> query_pool,
                     uint64_t work_mem_bytes);

  // Multi-column composite Runtime Filter constructors (`key_types.size() >= 2`).
  explicit RuntimeFilterState(uint32_t id, std::vector<LogicalType> key_types,
                              RootMemoryPool* mem_mgr = nullptr,
                              uint64_t work_mem_bytes = kDefaultWorkMemBytes,
                              MemoryClass mem_class = MemoryClass::STANDARD);
  RuntimeFilterState(uint32_t id, std::vector<LogicalType> key_types,
                     std::shared_ptr<QueryMemoryPool> query_pool,
                     uint64_t work_mem_bytes);

  ~RuntimeFilterState() noexcept;

  RuntimeFilterState(const RuntimeFilterState&) = delete;
  RuntimeFilterState& operator=(const RuntimeFilterState&) = delete;

  // Returns true iff `type` supports exact Min/Max pruning via
  // `CompareNonNullPgValues`.
  [[nodiscard]] static bool SupportsMinMax(const LogicalType& type) noexcept;

  // Returns true iff `type` supports exact `IN`-list deduplication via
  // `CompareNonNullPgValues`.
  [[nodiscard]] static bool SupportsExactInList(
      const LogicalType& type) noexcept;

  // Updates Min/Max bounds and exact `IN`-list (when `<= kMaxExactRfKeys`) for
  // a non-NULL single-column build key value (disables Min/Max & exact on
  // `FLOAT8 NaN`).
  void RecordNonNullValue(const Value& val);

  // Two-pass optimal single-column build from an in-memory
  // `HashJoinState::build_tuples` collection, skipping any build row with a
  // disqualified NULL join key.
  void BuildFromInMemoryBuild(const RowLayout& build_layout,
                              const TupleDataCollection& build_tuples,
                              size_t key_col_idx, uint64_t total_rows,
                              size_t distinct_key_estimate,
                              const std::vector<bool>& null_safe_keys,
                              size_t num_join_keys, uint64_t work_mem_bytes);

  // Two-pass optimal multi-column composite build over potentially
  // non-contiguous `key_col_indices` in `build_tuples`.
  void BuildCompositeFromInMemoryBuild(
      const RowLayout& build_layout, const TupleDataCollection& build_tuples,
      std::span<const size_t> key_col_indices, uint64_t total_rows,
      size_t distinct_key_estimate, const std::vector<bool>& null_safe_keys,
      size_t num_join_keys, uint64_t work_mem_bytes);

  // Initializes incremental Min/Max + exact + saturation-guarded Bloom tracking
  // for spilled Grace Hash Join or parallel Radix builds.
  void BeginIncrementalSpilled(uint64_t work_mem_bytes);

  // Feeds one non-NULL single-column build key + precomputed canonical hash
  // into an incremental runtime filter.
  void AddIncrementalKey(const Value& val, uint64_t canonical_hash);

  // Feeds one non-NULL composite build tuple (canonical encoded key +
  // canonical `RowLayout::HashVectorTuple`/`HashCompactRowCols` hash).
  void AddIncrementalCompositeKey(std::string_view encoded_key,
                                  uint64_t canonical_hash);

  // Finalizes exact `IN`-list / dense integer bitset mode (and releases
  // redundant Bloom when exact mode covers 100% of build keys with 0% FP).
  void FinalizeExactOrBitset();

  // Builds an exact 0%-FP dense integer bitset covering `[min_val, max_val]`
  // across 1 (serial) or up to 16 (parallel) in-memory `TupleDataCollection`s.
  // Checks BOTH `CompactRowHasDisqualifiedNullKey` AND `RowLayout::IsNull(ptr,
  // key_col_idx)` (safe even on `IS NOT DISTINCT FROM` null-safe multi-key
  // joins). Reserves memory via `tracker.TryReserve` BEFORE modifying `bloom`,
  // releasing any redundant `bloom` only on success.
  [[nodiscard]] bool TryBuildDenseBitsetFromCollections(
      const RowLayout& build_layout,
      std::span<const TupleDataCollection* const> collections,
      size_t key_col_idx, const std::vector<bool>& null_safe_keys,
      size_t num_join_keys, size_t max_bitset_bytes);

  // Merges a parallel worker-local runtime filter state into `*this`.
  // When merging two exact-mode states overflows `kMaxExactRfKeys` and `bloom`
  // was not yet initialized, synthesizes `BlockedBloomFilter` directly from the
  // union of both sides' exact keys (preventing any Bloom hole!).
  void MergeFrom(const RuntimeFilterState& other);

  // Returns true iff this filter proves zero probe rows can possibly match
  // (empty build side or every build row had a disqualified NULL join key).
  [[nodiscard]] bool IsAlwaysFalse() const noexcept {
    return published && (total_build_rows == 0 || !has_non_null_key);
  }

  // Scalar membership test for single-column equality prefix pruning
  // (dense bitset -> exact IN-list -> Min/Max -> Blocked Bloom).
  [[nodiscard]] bool MayContainValue(
      const Value& val, std::string* jsonb_scratch = nullptr) const;

  // Vectorized single-column chunk filter over `col_idx`, writing surviving
  // row indices into `out_sel` and returning surviving count. Supports
  // in-place compaction (`in_sel == out_sel`) with zero heap allocations.
  [[nodiscard]] size_t FilterChunk(const DataChunk& chunk, uint32_t col_idx,
                                   const SelectionVector* in_sel,
                                   size_t in_count, SelectionVector* out_sel,
                                   std::string* jsonb_scratch) const;

  // Vectorized multi-column composite chunk filter over `probe_col_indices`
  // (aligned 1:1 with `composite_key_types`). Supports in-place compaction
  // (`in_sel == out_sel`) with zero heap allocations.
  [[nodiscard]] size_t FilterChunkComposite(
      const DataChunk& chunk, std::span<const uint32_t> probe_col_indices,
      const SelectionVector* in_sel, size_t in_count, SelectionVector* out_sel,
      std::string* scratch) const;

  void ClearExactStorage() noexcept;
  void ClearBitsetStorage() noexcept;

  // `tracker` MUST be declared FIRST so `bloom` and exact/bitset storage
  // release tracked bytes strictly before `tracker` destructs.
  OperatorMemoryPool tracker;

  uint32_t filter_id = 0;
  bool is_composite = false;
  LogicalType key_type;
  RowLayout single_key_layout;
  std::vector<LogicalType> composite_key_types;
  RowLayout composite_layout;

  uint64_t total_build_rows = 0;
  bool has_non_null_key = false;
  bool min_max_valid = false;
  bool min_max_disabled = false;
  Value min_val;
  Value max_val;

  // Small-cardinality exact `IN`-list & dense integer bitset state.
  bool exact_in_list_enabled = false;
  bool exact_overflowed = false;
  std::vector<Value> exact_values;
  std::vector<int64_t> exact_int64_values;
  std::vector<std::string> exact_composite_keys;
  std::vector<uint64_t> exact_composite_hashes;
  bool dense_bitset_enabled = false;
  int64_t bitset_min_val = 0;
  uint64_t bitset_span = 0;
  std::vector<uint64_t> bitset_words;
  uint64_t tracked_exact_bytes = 0;
  uint64_t tracked_bitset_bytes = 0;

  BlockedBloomFilter bloom;
  bool published = false;
};

// Per-plan-execution registry mapping `filter_id -> RuntimeFilterState`.
// Allocated freshly by `MakeEffectiveExecContext` for every `PipelineBuilder`
// invocation so nested subplans never collide on `filter_id`.
struct RuntimeFilterRegistry {
  void Publish(uint32_t filter_id, std::shared_ptr<RuntimeFilterState> state);

  [[nodiscard]] std::shared_ptr<const RuntimeFilterState> Find(
      uint32_t filter_id) const;

 private:
  mutable std::mutex mu_;
  std::unordered_map<uint32_t, std::shared_ptr<RuntimeFilterState>> filters_;
};

}  // namespace rocksql
