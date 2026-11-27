// =============================================================================
// execution/pipeline.cpp — Vectorized Push Pipeline Execution & Builder
// =============================================================================

#include "execution/pipeline.hpp"

#include <cstddef>
#include <span>
#include <utility>

namespace rocksql {
namespace {

std::vector<LogicalType> ExtractSchemaTypes(
    std::span<const ColumnSchema> schema) {
  std::vector<LogicalType> types;
  types.reserve(schema.size());
  for (const ColumnSchema& col : schema) {
    types.push_back(col.type);
  }
  return types;
}

std::vector<std::unique_ptr<BoundExpr>> CloneBoundExprs(
    const std::vector<std::unique_ptr<BoundExpr>>& exprs) {
  std::vector<std::unique_ptr<BoundExpr>> cloned;
  cloned.reserve(exprs.size());
  for (const auto& e : exprs) {
    cloned.push_back(e ? e->Clone() : nullptr);
  }
  return cloned;
}

std::vector<std::vector<std::unique_ptr<BoundExpr>>> CloneBoundRows(
    const std::vector<std::vector<std::unique_ptr<BoundExpr>>>& rows) {
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> cloned;
  cloned.reserve(rows.size());
  for (const auto& row : rows) {
    cloned.push_back(CloneBoundExprs(row));
  }
  return cloned;
}

// Recursively walks from an upstream `PhysicalPlanNode` down to its leaf
// source (`SEQ_SCAN`, `INDEX_SCAN`, or `VALUES`), appending each streaming
// operator along the path in bottom-up execution order
// (`Source -> Op_0 -> ... -> Op_k`).
Status BuildUpstreamChain(
    const PhysicalPlanNode& node, const Transaction* txn,
    std::unique_ptr<PhysicalSource>* out_source,
    std::vector<std::unique_ptr<PhysicalOperator>>* out_operators) {
  switch (node.kind) {
    case PhysicalPlanKind::SEQ_SCAN: {
      const auto& scan = static_cast<const PhysicalSeqScanNode&>(node);
      *out_source = std::make_unique<PhysicalSeqScan>(
          scan.table, scan.projected_col_indices, txn);
      return Status::Ok();
    }

    case PhysicalPlanKind::VALUES: {
      const auto& vals = static_cast<const PhysicalValuesNode&>(node);
      *out_source = std::make_unique<PhysicalValues>(
          ExtractSchemaTypes(vals.schema), CloneBoundRows(vals.rows));
      return Status::Ok();
    }

    case PhysicalPlanKind::FILTER: {
      const auto& filter = static_cast<const PhysicalFilterNode&>(node);
      if (filter.children.size() != 1 || filter.children[0] == nullptr ||
          filter.predicate == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalFilterNode missing child or predicate");
      }
      if (Status st = BuildUpstreamChain(*filter.children[0], txn, out_source,
                                         out_operators);
          !st.ok()) {
        return st;
      }
      out_operators->push_back(std::make_unique<PhysicalFilter>(
          filter.predicate->Clone(), ExtractSchemaTypes(filter.schema)));
      return Status::Ok();
    }

    case PhysicalPlanKind::PROJECTION: {
      const auto& proj = static_cast<const PhysicalProjectionNode&>(node);
      if (proj.children.size() != 1 || proj.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalProjectionNode expected 1 child");
      }
      if (Status st = BuildUpstreamChain(*proj.children[0], txn, out_source,
                                         out_operators);
          !st.ok()) {
        return st;
      }
      out_operators->push_back(std::make_unique<PhysicalProjection>(
          CloneBoundExprs(proj.expressions), ExtractSchemaTypes(proj.schema)));
      return Status::Ok();
    }

    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      *out_source = std::make_unique<PhysicalIndexScan>(
          scan.table, scan.spec, scan.projected_col_indices, txn);
      return Status::Ok();
    }

    case PhysicalPlanKind::HASH_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "feature not supported: M3 physical operator execution not yet "
          "implemented");

    case PhysicalPlanKind::INSERT:
    case PhysicalPlanKind::UPDATE:
    case PhysicalPlanKind::DELETE:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PipelineBuilder: DML sink cannot appear inside upstream chain");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PipelineBuilder: unknown PhysicalPlanKind");
}

}  // namespace

// =============================================================================
// QueryResultSink
// =============================================================================

Result<SinkResult> QueryResultSink::Consume(const DataChunk& chunk) {
  const size_t row_count = chunk.size();
  const size_t col_count = chunk.column_count();

  rows_.reserve(rows_.size() + row_count);
  for (size_t r = 0; r < row_count; ++r) {
    std::vector<Value> row;
    row.reserve(col_count);
    for (size_t c = 0; c < col_count; ++c) {
      row.push_back(chunk.data(c).GetValue(r));
    }
    rows_.push_back(std::move(row));
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status QueryResultSink::Finalize() { return Status::Ok(); }

// =============================================================================
// Pipeline
// =============================================================================

Pipeline::Pipeline(std::unique_ptr<PhysicalSource> source,
                   std::vector<std::unique_ptr<PhysicalOperator>> operators,
                   std::unique_ptr<PhysicalSink> sink)
    : source_(std::move(source)),
      operators_(std::move(operators)),
      sink_(std::move(sink)) {}

Status Pipeline::Execute() {
  if (source_ == nullptr || sink_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Pipeline::Execute called with null source or sink");
  }

  // Allocate one reusable DataChunk for the source and one per streaming
  // operator, matching each stage's exact OutputTypes() schema so downstream
  // type changes (e.g., Filter -> Projection) never corrupt `source_chunk`.
  DataChunk source_chunk;
  source_chunk.Initialize(source_->OutputTypes(), kStandardVectorSize);

  std::vector<DataChunk> op_chunks(operators_.size());
  for (size_t i = 0; i < operators_.size(); ++i) {
    if (operators_[i] == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Pipeline::Execute encountered null operator");
    }
    op_chunks[i].Initialize(operators_[i]->OutputTypes(), kStandardVectorSize);
  }

  while (true) {
    // Reset downstream operator chunks in reverse order before resetting
    // `source_chunk`. Because `PhysicalFilter` shares `source_chunk`'s
    // VectorBuffers via `ReferenceAndSlice`, dropping downstream references
    // first keeps `buffer_.use_count() == 1` and avoids CoW reallocations.
    for (size_t i = op_chunks.size(); i-- > 0;) {
      op_chunks[i].Reset();
    }
    source_chunk.Reset();

    auto src_res = source_->GetData(&source_chunk);
    if (!src_res.ok()) {
      return src_res.status();
    }

    const bool source_finished = (src_res.value() == SourceResult::FINISHED);
    if (source_chunk.size() == 0) {
      if (source_finished) {
        break;
      }
      continue;
    }

    const DataChunk* current_chunk = &source_chunk;
    bool skip_sink = false;
    bool pipeline_finished = false;

    for (size_t i = 0; i < operators_.size(); ++i) {
      auto op_res = operators_[i]->Execute(*current_chunk, &op_chunks[i]);
      if (!op_res.ok()) {
        return op_res.status();
      }

      current_chunk = &op_chunks[i];

      if (op_res.value() == OperatorResult::FINISHED) {
        // Stop pulling further batches from `source_` once this batch finishes
        // flowing downstream, but do NOT break early while rows remain: any
        // non-empty final batch must still pass through subsequent operators
        // (e.g., `PhysicalProjection`) before reaching `sink_->Consume()`.
        pipeline_finished = true;
      }

      // Critical Multi-Batch Invariant (Review Focus #4):
      // A selective operator such as `PhysicalFilter` (or an operator returning
      // `FINISHED` with 0 rows, such as `LIMIT 0`) can leave
      // `current_chunk->size() == 0`. Skip downstream operators and
      // `sink_->Consume()`, then continue pulling the next batch from `source_`
      // unless `source_finished || pipeline_finished`.
      if (current_chunk->size() == 0) {
        skip_sink = true;
        break;
      }
    }

    if (!skip_sink && current_chunk->size() > 0) {
      auto sink_res = sink_->Consume(*current_chunk);
      if (!sink_res.ok()) {
        return sink_res.status();
      }
      if (sink_res.value() == SinkResult::FINISHED) {
        pipeline_finished = true;
      }
    }

    if (source_finished || pipeline_finished) {
      break;
    }
  }

  return sink_->Finalize();
}

// =============================================================================
// PipelineBuilder
// =============================================================================

Result<std::unique_ptr<Pipeline>> PipelineBuilder::Build(
    const PhysicalPlanNode& plan, Transaction* txn, Catalog* catalog) {
  std::unique_ptr<PhysicalSource> source;
  std::vector<std::unique_ptr<PhysicalOperator>> operators;
  std::unique_ptr<PhysicalSink> sink;

  switch (plan.kind) {
    case PhysicalPlanKind::INSERT: {
      const auto& ins = static_cast<const PhysicalInsertNode&>(plan);
      if (ins.children.size() != 1 || ins.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalInsertNode expected 1 child");
      }

      if (Status st = BuildUpstreamChain(*ins.children[0], txn, &source,
                                         &operators);
          !st.ok()) {
        return st;
      }
      sink = std::make_unique<PhysicalInsert>(ins.table, txn, catalog);
      break;
    }

    case PhysicalPlanKind::UPDATE: {
      const auto& upd = static_cast<const PhysicalUpdateNode&>(plan);
      if (upd.children.size() != 1 || upd.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalUpdateNode expected 1 child");
      }

      if (Status st = BuildUpstreamChain(*upd.children[0], txn, &source,
                                         &operators);
          !st.ok()) {
        return st;
      }

      std::vector<BoundUpdateAssignment> assigns;
      assigns.reserve(upd.assignments.size());
      for (const BoundUpdateAssignment& a : upd.assignments) {
        assigns.push_back(BoundUpdateAssignment{
            a.col_idx, a.value ? a.value->Clone() : nullptr});
      }
      sink = std::make_unique<PhysicalUpdate>(
          upd.table, std::move(assigns), txn);
      break;
    }

    case PhysicalPlanKind::DELETE: {
      const auto& del = static_cast<const PhysicalDeleteNode&>(plan);
      if (del.children.size() != 1 || del.children[0] == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PipelineBuilder: PhysicalDeleteNode expected 1 child");
      }

      if (Status st = BuildUpstreamChain(*del.children[0], txn, &source,
                                         &operators);
          !st.ok()) {
        return st;
      }
      sink = std::make_unique<PhysicalDelete>(del.table, txn);
      break;
    }

    case PhysicalPlanKind::SEQ_SCAN:
    case PhysicalPlanKind::INDEX_SCAN:
    case PhysicalPlanKind::VALUES:
    case PhysicalPlanKind::FILTER:
    case PhysicalPlanKind::PROJECTION:
      if (Status st = BuildUpstreamChain(plan, txn, &source, &operators);
          !st.ok()) {
        return st;
      }
      sink = std::make_unique<QueryResultSink>();
      break;

    case PhysicalPlanKind::HASH_JOIN:
    case PhysicalPlanKind::NESTED_LOOP_JOIN:
    case PhysicalPlanKind::HASH_AGG:
    case PhysicalPlanKind::SORT:
    case PhysicalPlanKind::LIMIT:
    case PhysicalPlanKind::DISTINCT:
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "feature not supported: M3 physical operator execution not yet "
          "implemented");
  }

  return std::make_unique<Pipeline>(std::move(source), std::move(operators),
                                    std::move(sink));
}

}  // namespace rocksql
