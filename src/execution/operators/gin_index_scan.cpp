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
      : children_(std::move(children)), exec_ctx_(exec_ctx) {}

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
    return AdvanceToIntersection();
  }

  Status Next() override {
    if (!valid_) {
      return Status::Ok();
    }
    if (Status st = children_[0]->Next(); !st.ok()) {
      valid_ = false;
      return st;
    }
    if (!children_[0]->Valid()) {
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
    return children_[0]->CurrentPk();
  }

 private:
  Status AdvanceToIntersection() {
    // Initialize `max_pk_` from the largest current PK across all children.
    size_t max_idx = 0;
    for (size_t i = 1; i < children_.size(); ++i) {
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
            all_equal = false;
            break;
          }
        } else {
          max_pk_.assign(cur);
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
  const ExecContext* exec_ctx_ = nullptr;
  std::string max_pk_;
  bool valid_ = false;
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
      output_types_.push_back(table_->columns[col_idx].type);
    }

    // Ensure `fetch_col_indices_` covers every projected column and stays
    // sorted/deduplicated for `DecodeTableRow`.
    for (uint32_t col_idx : projected_col_indices_) {
      fetch_col_indices_.push_back(col_idx);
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
  switch (node.kind) {
    case jsonb::GinQueryNodeKind::TERM:
      return std::make_unique<TermCursor>(txn_, read_sid, index_.index_id,
                                          node.key, exec_ctx_, &gin_seeks_,
                                          &gin_postings_);

    case jsonb::GinQueryNodeKind::AND: {
      std::vector<std::unique_ptr<GinPkCursor>> children;
      children.reserve(node.children.size());
      for (const jsonb::GinQueryNode& c : node.children) {
        children.push_back(BuildCursorTree(c, read_sid));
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
    const Vector& src_col =
        eval_batch_chunk_.data(projected_col_indices_[out_c]);
    Vector& dst_col = out->data(out_c);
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
