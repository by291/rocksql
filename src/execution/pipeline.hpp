#pragma once

// =============================================================================
// execution/pipeline.hpp — Vectorized Push Pipeline & PhysicalPlan Builder
// =============================================================================
//
// `Pipeline` connects one `PhysicalSource`, zero or more streaming
// `PhysicalOperator`s, and one terminal `PhysicalSink`, pumping `DataChunk`
// batches (`<= 1024` rows) from source to sink.
//
// `PipelineBuilder` lowers an M1/M2 `PhysicalPlanNode` tree (`SELECT`,
// `INSERT`, `UPDATE`, or `DELETE`) into an executable `Pipeline` bound to the
// active `Transaction` and `Catalog`.
// =============================================================================

#include <memory>
#include <vector>

#include "common/status.hpp"
#include "execution/operator.hpp"
#include "planner/physical_plan.hpp"

namespace rocksql {

class Catalog;
class Transaction;

// Single linear vectorized execution pipeline (`Source -> [Op...] -> Sink`).
class Pipeline {
 public:
  Pipeline(std::unique_ptr<PhysicalSource> source,
           std::vector<std::unique_ptr<PhysicalOperator>> operators,
           std::unique_ptr<PhysicalSink> sink);

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  Pipeline(Pipeline&&) noexcept = default;
  Pipeline& operator=(Pipeline&&) noexcept = default;

  // Pulls batches from `source_` until exhausted or terminated, pushing each
  // non-empty transformed batch through `operators_` into `sink_` and calling
  // `sink_->Finalize()` upon completion.
  [[nodiscard]] Status Execute();

  [[nodiscard]] PhysicalSink* sink() const noexcept { return sink_.get(); }

 private:
  std::unique_ptr<PhysicalSource> source_;
  std::vector<std::unique_ptr<PhysicalOperator>> operators_;
  std::unique_ptr<PhysicalSink> sink_;
};

// Translates an M1/M2 `PhysicalPlanNode` tree into an executable `Pipeline`.
class PipelineBuilder {
 public:
  // Builds a `Pipeline` for `plan`:
  //   - `PhysicalPlanKind::INSERT`: ends in `PhysicalInsert` sink.
  //   - `PhysicalPlanKind::UPDATE`: ends in `PhysicalUpdate` sink.
  //   - `PhysicalPlanKind::DELETE`: ends in `PhysicalDelete` sink.
  //   - `SELECT` plans (`PROJECTION`, `FILTER`, `SEQ_SCAN`, `INDEX_SCAN`,
  //     `VALUES`): ends in `QueryResultSink`.
  [[nodiscard]] static Result<std::unique_ptr<Pipeline>> Build(
      const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog);
};

}  // namespace rocksql
