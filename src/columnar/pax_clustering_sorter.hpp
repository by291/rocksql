#pragma once

// =============================================================================
// columnar/pax_clustering_sorter.hpp — Memory-Bounded Spillable PAX Clustering
//                                      Sorter
// =============================================================================
//
// Sorts incoming rows (via `AppendRow` or vectorized `AppendBatch`) globally
// across all RowGroups of a `.pax` segment according to `columnar_order_by`
// (`order_by_col_ids`, `order_by_desc`), then streams sorted rows into a
// `PaxSegmentWriter`.
//
// Key Properties:
//   - Composite MemComparable sort key:
//       `[EncodeValueAsc/Desc(col_0)] ... [EncodeValueAsc/Desc(col_k)]`
//       `[pk_bytes][seq_no: u64 BE]`
//     Appending a monotonic 8-byte big-endian `seq_no` guarantees strictly
//     unique keys across all runs so `SortedSpillFile` / `SpillMergeCursor`
//     never loses or deduplicates rows sharing identical clustering keys.
//   - Lossless origin propagation: carries `PaxSortRowOrigin{src_seg_idx,
//     src_gid}` through both in-memory sorts and spilled K-Way merges so
//     `ColumnarReplica::Compact()` can remap concurrent Phase-2 deletions to
//     exact post-sort `new_gid`s.
//   - Memory governance: accounts all buffered in-memory rows against
//     `RootMemoryPool::COLUMNAR_CACHE` and spills sorted runs to
//     `SortedSpillFile` when exceeding `memory_budget_bytes` (or global pool
//     pressure), returning tracked memory deterministically to `0` on
//     `DrainTo()`, `Reset()`, or destruction.
//   - Cooperative scheduling: periodically checks `stop_flag` and calls
//     `CooperativeScheduler::YieldIfHigherPriorityWaiting(L2_OLAP)` so heavy
//     re-clustering never starves `L0_OLTP`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "columnar/pax_segment_writer.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sorted_spill_file.hpp"
#include "runtime/spill_engine.hpp"

namespace rocksql {

// Configuration governing `PaxClusteringSorter` sort key, memory ceiling,
// external merge spill target, and cooperative L2_OLAP yielding.
struct PaxClusteringSortOptions {
  std::vector<uint32_t> order_by_col_ids;
  std::vector<bool> order_by_desc;

  // Soft in-memory buffer ceiling before spilling a sorted run to
  // `SortedSpillFile` (default 32 MiB; further bounded by `memory_pool`).
  uint64_t memory_budget_bytes = 32ULL * 1024ULL * 1024ULL;

  // Optional spill directory & engine for external K-Way merge fallback.
  // When `spill_dir` is empty, sorting remains purely in memory.
  std::string spill_dir;
  SpillEngine* spill_engine = nullptr;
  RootMemoryPool* memory_pool = nullptr;

  // Optional cooperative scheduler and cancellation flag for background
  // `L2_OLAP` flush/compaction tasks.
  CooperativeScheduler* scheduler = nullptr;
  const std::atomic<bool>* stop_flag = nullptr;
};

// Origin tag preserved intact through in-memory and spilled sorts so
// `ColumnarReplica::Compact()` can map every surviving `(src_seg_idx, src_gid)`
// to its exact post-sort `new_gid` for concurrent Phase-2 delete carry-over.
struct PaxSortRowOrigin {
  uint32_t src_seg_idx = 0;
  uint64_t src_gid = 0;

  bool operator==(const PaxSortRowOrigin&) const = default;
};

class PaxClusteringSorter {
 public:
  PaxClusteringSorter(std::shared_ptr<const TableCatalogEntry> table,
                      PaxClusteringSortOptions options);
  ~PaxClusteringSorter() noexcept;

  PaxClusteringSorter(const PaxClusteringSorter&) = delete;
  PaxClusteringSorter& operator=(const PaxClusteringSorter&) = delete;
  PaxClusteringSorter(PaxClusteringSorter&&) = delete;
  PaxClusteringSorter& operator=(PaxClusteringSorter&&) = delete;

  // Validates `order_by_col_ids` / `order_by_desc` against `table_->columns`,
  // precomputes column index mappings, and configures `SortedSpillFile` if
  // `spill_dir` is provided.
  [[nodiscard]] Status Init();

  // Buffers one row (with optional `origin`). Automatically sorts and spills
  // an immutable run to `SortedSpillFile` when buffered memory exceeds budget.
  [[nodiscard]] Status AppendRow(std::string_view pk_bytes, uint64_t commit_ts,
                                 std::span<const Value> values,
                                 PaxSortRowOrigin origin = {});

  // Buffers a vectorized `DataChunk` batch (with matching `pk_bytes` and
  // `commit_ts` spans of length `chunk.size()`, and optional `origins` of
  // length `0` or `chunk.size()`), encoding scalar sort keys and row payloads
  // without per-row `Value` boxing.
  [[nodiscard]] Status AppendBatch(
      const DataChunk& chunk, std::span<const std::string_view> pk_bytes,
      std::span<const uint64_t> commit_ts,
      std::span<const PaxSortRowOrigin> origins = {});

  // Sorts any remaining in-memory rows (or runs a K-Way merge across all
  // spilled runs + in-memory tail via `SpillMergeCursor`) and streams every
  // row in global clustering order into `writer`.
  //
  // Invokes optional `on_row_emitted(origin, new_gid)` for each emitted row,
  // then releases all tracked `COLUMNAR_CACHE` memory and unlinks any spill
  // file while preserving `total_rows()` and `did_spill()` for inspection.
  [[nodiscard]] Status DrainTo(
      PaxSegmentWriter* writer,
      const std::function<void(PaxSortRowOrigin origin, uint64_t new_gid)>&
          on_row_emitted = nullptr);

  // Sorts and merges all buffered/spilled rows in global clustering order,
  // invoking `on_row(pk_bytes, commit_ts, values, origin)` for each row.
  // Enables multi-segment output splitting (e.g., cold-partition sealing and
  // compaction) without duplicating external K-Way merge logic.
  [[nodiscard]] Status DrainToCallback(
      const std::function<Status(std::string_view pk_bytes, uint64_t commit_ts,
                                 std::span<const Value> values,
                                 PaxSortRowOrigin origin)>& on_row);

  // Discards buffered rows, unlinks any active spill file, releases all
  // tracked `COLUMNAR_CACHE` memory, and resets row/spill counters. Idempotent.
  void Reset() noexcept;

  [[nodiscard]] uint64_t total_rows() const noexcept { return total_rows_; }
  [[nodiscard]] bool did_spill() const noexcept { return did_spill_; }

 private:
  struct BufferedRow {
    std::string sort_key;
    std::string payload;
  };

  [[nodiscard]] Status CheckCancelAndYield();
  [[nodiscard]] Status BufferEncodedRow(std::string sort_key,
                                        std::string payload);
  [[nodiscard]] Status FlushRunToSpill();

  void ReleaseBufferedMemory() noexcept;

  std::shared_ptr<const TableCatalogEntry> table_;
  PaxClusteringSortOptions options_;
  bool initialized_ = false;

  // Resolved indices into `table_->columns` for each entry in
  // `options_.order_by_col_ids`.
  std::vector<uint32_t> sort_col_indices_;

  // Cached full-row column schema and identity projection indices `[0 .. N-1]`
  // for `RowCodec::DecodeRow`.
  std::vector<LogicalType> col_types_;
  std::vector<uint32_t> all_col_indices_;

  std::vector<BufferedRow> in_mem_rows_;
  uint64_t buffered_bytes_ = 0;
  uint64_t tracked_bytes_ = 0;

  uint64_t next_seq_no_ = 0;
  uint64_t total_rows_ = 0;
  uint64_t yield_counter_ = 0;
  bool did_spill_ = false;

  SortedSpillFile spill_file_;
};

}  // namespace rocksql
