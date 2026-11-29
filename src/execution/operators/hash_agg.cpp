// =============================================================================
// execution/operators/hash_agg.cpp — Registry-Driven Hash Aggregation Breaker
// =============================================================================
//
// Implements `HashAggState`, `HashAggSink`, and `HashAggSource` generically
// over `AggregateFunction` descriptors from `FunctionRegistry`:
//   - Computes exact aligned byte offsets for all aggregates in a query once
//     in `HashAggSink`'s constructor.
//   - Allocates one strictly over-aligned byte buffer per group (`std::align_val_t`)
//     so 16-byte aligned states (`Int128`/`UInt128` on arm64) never suffer UB.
//   - Dispatches `Init` / `Update` / `Finalize` / `Destroy` through each
//     `AggregateFunction` descriptor with zero aggregate-specific switch arms.
//   - Guarantees deterministic RAII teardown of non-trivial states even when
//     `Consume()` or `Finalize()` exits early on runtime overflow (`22003`).
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {
namespace {

constexpr bool IsPowerOfTwo(size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

constexpr size_t AlignUp(size_t offset, size_t align) noexcept {
  return (offset + align - 1) & ~(align - 1);
}

// Allocates a group's over-aligned aggregate state buffer and placement-
// initializes every aggregate slot via `spec.func->init`.
Status InitGroupAggBuffer(const HashAggState& state,
                          HashAggGroupState* group) {
  group->state_buf = nullptr;
  group->state_align = state.group_state_align;
  group->initialized_count = 0;

  if (state.agg_specs.empty() || state.group_state_bytes == 0) {
    return Status::Ok();
  }

  group->state_buf = static_cast<uint8_t*>(::operator new(
      state.group_state_bytes, std::align_val_t{state.group_state_align}));

  for (size_t j = 0; j < state.agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = state.agg_specs[j];
    if (spec.func == nullptr || spec.func->init == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: aggregate spec missing AggregateFunction::init");
    }
    spec.func->init(spec, group->state_buf + spec.state_offset);
    group->initialized_count = j + 1;
  }

  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// HashAggState RAII Teardown
// -----------------------------------------------------------------------------

HashAggState::~HashAggState() { DestroyAllGroups(); }

void HashAggState::DestroyAllGroups() noexcept {
  for (HashAggGroupState& grp : groups) {
    if (grp.state_buf == nullptr) {
      continue;
    }

    const size_t limit = std::min(grp.initialized_count, agg_specs.size());
    for (size_t j = limit; j > 0; --j) {
      const AggregateExecSpec& spec = agg_specs[j - 1];
      if (spec.func != nullptr && spec.func->destroy != nullptr) {
        spec.func->destroy(spec, grp.state_buf + spec.state_offset);
      }
    }

    ::operator delete(grp.state_buf, std::align_val_t{grp.state_align});
    grp.state_buf = nullptr;
    grp.initialized_count = 0;
  }

  std::unordered_map<std::string, size_t>{}.swap(group_index);
  std::vector<HashAggGroupState>{}.swap(groups);
}

// -----------------------------------------------------------------------------
// HashAggSink
// -----------------------------------------------------------------------------

HashAggSink::HashAggSink(std::shared_ptr<HashAggState> state,
                         std::vector<std::unique_ptr<BoundExpr>> group_by,
                         std::vector<std::unique_ptr<BoundAggExpr>> aggregates,
                         const ExecContext* exec_ctx)
    : state_(std::move(state)),
      group_by_(std::move(group_by)),
      aggregates_(std::move(aggregates)),
      exec_ctx_(exec_ctx) {
  if (state_ == nullptr) {
    return;
  }

  state_->num_group_cols = group_by_.size();
  state_->agg_specs.clear();
  state_->agg_specs.reserve(aggregates_.size());

  size_t cur_offset = 0;
  size_t max_align = alignof(std::max_align_t);

  for (const auto& agg : aggregates_) {
    AggregateExecSpec spec;
    if (agg != nullptr) {
      spec.func = agg->func;
      spec.is_star = agg->is_star;
      spec.return_type = agg->return_type;
      spec.arg_types.reserve(agg->args.size());
      for (const auto& arg : agg->args) {
        spec.arg_types.push_back(arg ? arg->return_type
                                     : LogicalType{TypeId::INVALID});
      }

      if (spec.func == nullptr) {
        layout_status_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "HashAggSink: aggregate expression missing AggregateFunction");
      } else if (spec.func->state_size == 0 ||
                 !IsPowerOfTwo(spec.func->state_align)) {
        layout_status_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "HashAggSink: aggregate descriptor has invalid state layout");
      } else {
        cur_offset = AlignUp(cur_offset, spec.func->state_align);
        spec.state_offset = cur_offset;
        cur_offset += spec.func->state_size;
        max_align = std::max(max_align, spec.func->state_align);
      }
    } else {
      layout_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAggSink: encountered null BoundAggExpr");
    }
    state_->agg_specs.push_back(std::move(spec));
  }

  state_->group_state_align = max_align;
  state_->group_state_bytes =
      (cur_offset > 0) ? AlignUp(cur_offset, max_align) : 0;
}

Result<SinkResult> HashAggSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Consume called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }

  if (state_->output_types.size() != group_by_.size() + aggregates_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Consume: schema arity mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  // 1. Evaluate all GROUP BY key expressions over the incoming batch.
  std::vector<Vector> gb_vecs;
  gb_vecs.reserve(group_by_.size());
  for (const auto& gb : group_by_) {
    if (gb == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAggSink encountered null group_by expression");
    }
    gb_vecs.emplace_back(gb->return_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*gb, chunk, &gb_vecs.back(),
                                                 exec_ctx_);
        !st.ok()) {
      return st;
    }
  }

  // 2. Evaluate every argument expression of every registered aggregate once
  //    for the batch (handles arbitrary arity: 0 for `COUNT(*)`, 1 for
  //    `SUM`/`BOOL_AND`, 2 for `STRING_AGG`, etc.).
  const size_t agg_count = aggregates_.size();
  std::vector<std::vector<Vector>> agg_arg_vecs(agg_count);
  std::vector<std::vector<const Vector*>> agg_arg_ptrs(agg_count);

  for (size_t j = 0; j < agg_count; ++j) {
    const auto& agg = aggregates_[j];
    if (agg == nullptr || agg->func == nullptr || agg->func->update == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAggSink encountered null aggregate expr or descriptor");
    }

    agg_arg_vecs[j].reserve(agg->args.size());
    agg_arg_ptrs[j].reserve(agg->args.size());
    for (const auto& arg : agg->args) {
      if (arg == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "HashAggSink: aggregate missing argument expr");
      }
      agg_arg_vecs[j].emplace_back(arg->return_type, row_count);
      if (Status st = ExpressionExecutor::Evaluate(
              *arg, chunk, &agg_arg_vecs[j].back(), exec_ctx_);
          !st.ok()) {
        return st;
      }
    }
    for (const Vector& v : agg_arg_vecs[j]) {
      agg_arg_ptrs[j].push_back(&v);
    }
  }

  // 3. Group rows by canonicalized PostgreSQL composite key (`NULL == NULL`,
  //    `-0.0 == +0.0`, `NaN == NaN`) and update per-group aggregate states.
  std::string key_buf;
  const size_t g = group_by_.size();

  for (size_t r = 0; r < row_count; ++r) {
    EncodeVectorTupleKey(gb_vecs, r, &key_buf);

    size_t group_idx = 0;
    auto it = state_->group_index.find(key_buf);
    if (it != state_->group_index.end()) {
      group_idx = it->second;
    } else {
      HashAggGroupState new_group;
      new_group.group_values.reserve(g);
      for (size_t i = 0; i < g; ++i) {
        Value v = gb_vecs[i].GetValue(r);
        if (v.IsNull() && v.Type().id == TypeId::SQL_NULL) {
          v = Value::Null(state_->output_types[i]);
        }
        new_group.group_values.push_back(std::move(v));
      }

      group_idx = state_->groups.size();
      state_->groups.push_back(std::move(new_group));
      if (Status init_st =
              InitGroupAggBuffer(*state_, &state_->groups[group_idx]);
          !init_st.ok()) {
        return init_st;
      }
      state_->group_index.emplace(key_buf, group_idx);
    }

    HashAggGroupState& grp = state_->groups[group_idx];
    for (size_t j = 0; j < agg_count; ++j) {
      const AggregateExecSpec& spec = state_->agg_specs[j];
      if (Status st = spec.func->update(spec, agg_arg_ptrs[j], r,
                                        grp.state_buf + spec.state_offset);
          !st.ok()) {
        return st;
      }
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashAggSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Finalize called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }

  if (state_->finalized) {
    return Status::Ok();
  }

  if (state_->output_types.size() !=
      state_->num_group_cols + state_->agg_specs.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Finalize: schema arity mismatch");
  }

  // Empty-table SQL semantics:
  //   - Ungrouped global aggregate (`GROUP BY` absent) with 0 input rows MUST
  //     synthesize 1 default group emitting `(0, NULL, NULL, ...)`.
  //   - Grouped aggregate (`GROUP BY` present) with 0 input rows emits 0 rows.
  if (state_->num_group_cols == 0 && state_->groups.empty()) {
    state_->groups.emplace_back();
    if (Status init_st = InitGroupAggBuffer(*state_, &state_->groups.back());
        !init_st.ok()) {
      return init_st;
    }
  }

  const size_t g = state_->num_group_cols;
  const size_t a = state_->agg_specs.size();

  state_->result_rows.reserve(state_->groups.size());
  for (HashAggGroupState& grp : state_->groups) {
    std::vector<Value> row;
    row.reserve(g + a);
    for (size_t i = 0; i < g; ++i) {
      row.push_back(std::move(grp.group_values[i]));
    }
    for (size_t j = 0; j < a; ++j) {
      const AggregateExecSpec& spec = state_->agg_specs[j];
      if (spec.func == nullptr || spec.func->finalize == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "HashAggSink::Finalize missing AggregateFunction::finalize");
      }
      auto val_res =
          spec.func->finalize(spec, grp.state_buf + spec.state_offset);
      if (!val_res.ok()) {
        return val_res.status();
      }
      row.push_back(std::move(val_res).value());
    }
    state_->result_rows.push_back(std::move(row));
  }

  // Release hash table and destroy all per-group aggregate buffers eagerly
  // before downstream `HashAggSource` starts streaming result rows.
  state_->DestroyAllGroups();
  state_->finalized = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// HashAggSource
// -----------------------------------------------------------------------------

HashAggSource::HashAggSource(std::shared_ptr<HashAggState> state,
                             std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Result<SourceResult> HashAggSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSource::GetData called with unfinalized state");
  }
  return EmitMaterializedRows(state_->result_rows, output_types_.size(),
                              &cursor_, chunk);
}

}  // namespace rocksql
