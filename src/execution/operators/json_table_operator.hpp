#pragma once

// =============================================================================
// execution/operators/json_table_operator.hpp — Streaming JSON_TABLE Operator
// =============================================================================
//
// Declares `PhysicalJsonTableSource`, the O(depth) streaming `PhysicalSource`
// executing `PhysicalJsonTableNode` (`FROM [LATERAL] JSON_TABLE(...)`):
//   - Lazy one-time initialization on first `GetData()` evaluating
//     `context_expr`, `PASSING` arguments, and root scan path against
//     `ExecContext` (automatically resolving `LATERAL` outer rows from
//     `exec_ctx_->state.outer_rows`).
//   - Recursive `PlanCursor` tree implementing PostgreSQL 17/18 parent
//     `LEFT OUTER` + sibling `NESTED PATH` `UNION` semantics without
//     materializing the full expanded output table.
//   - Strict isolation between top-level `EMPTY [ARRAY]`/`ERROR ON ERROR` and
//     column-level `ON EMPTY`/`ON ERROR`, lazy `DEFAULT <expr>` evaluation,
//     per-parent-item caching for non-volatile columns, sound `projected_columns`
//     skipping, `OperatorMemoryPool` accounting, and cooperative cancellation.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "plan/physical_plan.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

class PhysicalJsonTableSource final : public PhysicalSource {
 public:
  PhysicalJsonTableSource(const PhysicalJsonTableNode* jt_node,
                          std::vector<LogicalType> output_types,
                          const ExecContext* exec_ctx = nullptr,
                          detail::PipelineTelemetryTable* telemetry = nullptr);

  ~PhysicalJsonTableSource() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  // Streaming cursor state mirroring one `PhysicalJsonTablePlanNode` level.
  struct PlanCursor {
    const PhysicalJsonTablePlanNode* plan = nullptr;
    std::vector<std::string> items;
    uint64_t tracked_item_bytes = 0;
    size_t item_idx = 0;
    int32_t ordinal = 0;
    bool item_loaded = false;
    bool leaf_emitted = false;
    size_t active_child = 0;
    bool child_opened = false;
    bool any_child_emitted = false;
    std::vector<std::optional<Value>> cached_vals;
    std::vector<PlanCursor> children;
  };

  void InitCursorTree(PlanCursor* cur, const PhysicalJsonTablePlanNode* plan);
  void ReleaseCursorMemory(PlanCursor* cur) noexcept;
  void ReleaseAllCursorMemory(PlanCursor* cur) noexcept;
  void FlushTelemetryOnce() noexcept;

  [[nodiscard]] Status InitializeSource();
  [[nodiscard]] Status OpenChildCursor(PlanCursor* child,
                                       std::string_view parent_item);
  [[nodiscard]] Result<bool> AdvanceOneRow(PlanCursor* cur,
                                           std::vector<Value>* row_out);
  [[nodiscard]] Status PopulateLevelColumns(PlanCursor* cur,
                                            std::vector<Value>* row_out);
  [[nodiscard]] Result<Value> EvalColumnValue(
      const PhysicalJsonTableColumn& col, const PlanCursor& cur,
      std::string_view item_jsonb);

  // Declared FIRST so reverse destruction releases all tracked buffers strictly
  // before `~OperatorMemoryPool()`.
  OperatorMemoryPool tracker_;

  const PhysicalJsonTableNode* jt_node_ = nullptr;
  std::vector<LogicalType> output_types_;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;

  DataChunk one_row_dummy_;
  std::string root_context_jsonb_;
  std::string vars_jsonb_;
  PlanCursor root_cursor_;
  std::vector<Value> row_scratch_;

  uint64_t rows_emitted_ = 0;
  bool initialized_ = false;
  bool finished_ = false;
  bool telemetry_flushed_ = false;
  std::optional<Status> init_error_;
};

}  // namespace rocksql
