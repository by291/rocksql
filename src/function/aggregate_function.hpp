#pragma once

// =============================================================================
// function/aggregate_function.hpp — Self-Contained Aggregate Function Contract
// =============================================================================
//
// Defines the metadata, execution specification, and state-lifecycle callbacks
// (`AggregateFunction`) describing every built-in SQL aggregate in RockSQL.
//
// Architecture:
//   - `BoundAggExpr` holds a non-owning `const AggregateFunction*` into the
//     immutable process-wide `FunctionRegistry`, eliminating the old monolithic
//     `AggFuncKind` enum and all downstream switch statements in Binder,
//     Planner, Explain, and HashAgg.
//   - Each aggregate declares its exact per-group state `state_size` and
//     `state_align` together with `Init / Update / Combine / Finalize / Destroy`
//     callbacks. `HashAgg` packs all aggregates for a group into a single
//     strictly over-aligned byte buffer and invokes `Destroy` via RAII on
//     teardown or error.
//   - Forward-declares AST, Binder, and Execution types so core IR headers
//     (`binder/bound_expr.hpp`) incur zero transitive include bloat.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/function_bind.hpp"

namespace rocksql {

namespace ast {
struct FuncCallExpr;
}  // namespace ast

namespace binder_detail {
struct BindContext;
}  // namespace binder_detail

struct AggregateFunction;
struct BoundExpr;
class Value;
class Vector;

// -----------------------------------------------------------------------------
// Aggregate Dynamic Heap Growth Classification & Execution Specification
// -----------------------------------------------------------------------------

// Classifies how an aggregate accumulator's out-of-line dynamic heap memory
// grows across rows so `HashAgg` and `PhysicalStreamAgg` can schedule
// vectorized batch updates/combines and type-aware memory accounting:
//   - `NONE`: fixed-size state (`count`, `sum`, `avg`, `bool_and`, `bool_or`).
//   - `BOUNDED_PER_GROUP`: at most 1 owned value per group (`min`, `max`,
//     `any_value`; zero dynamic heap bytes for all fixed-width SQL types).
//   - `UNBOUNDED_PER_ROW`: grows unboundedly per input row (`string_agg`,
//     `array_agg`), requiring per-row hot-group spill checks.
enum class AggDynamicGrowthKind : uint8_t {
  NONE = 0,
  BOUNDED_PER_GROUP = 1,
  UNBOUNDED_PER_ROW = 2,
};

// Describes one bound aggregate slot inside an aggregation operator (`HashAgg`)
// including its resolved argument/return types and byte offset inside a group's
// aligned state buffer.
struct AggregateExecSpec {
  const AggregateFunction* func = nullptr;
  bool is_star = false;
  std::vector<LogicalType> arg_types;
  LogicalType return_type{TypeId::INVALID};
  size_t state_offset = 0;
  bool is_distinct = false;
  bool has_filter = false;
};

// -----------------------------------------------------------------------------
// Bind & Aggregate State Lifecycle Callback Signatures
// -----------------------------------------------------------------------------

// Validates arguments, inserts any implicit casts, resolves return type, and
// constructs a `BoundAggExpr` referencing `self`.
using AggFuncBindFn = Result<std::unique_ptr<BoundExpr>> (*)(
    const AggregateFunction& self, const ast::FuncCallExpr& fc,
    const binder_detail::BindContext& ctx, LogicalType expected_type);

// Placement-initializes an aggregate's typed state inside `[state, state +
// state_size)`. The caller guarantees `state` is aligned to `self.state_align`.
using AggStateInitFn = void (*)(const AggregateExecSpec& spec, uint8_t* state);

// Destroys non-trivial members inside an initialized aggregate state. May be
// `nullptr` for trivially destructible state structs.
using AggStateDestroyFn = void (*)(const AggregateExecSpec& spec,
                                   uint8_t* state) noexcept;

// Updates `state` with one row's evaluated argument vectors (`arg_vecs[i]`
// corresponds to `BoundAggExpr::args[i]`). For `COUNT(*)` (`spec.is_star`),
// `arg_vecs` is empty.
using AggStateUpdateFn = Status (*)(const AggregateExecSpec& spec,
                                    const std::vector<const Vector*>& arg_vecs,
                                    size_t row_idx, uint8_t* state);

// Vectorized batch counterpart of `AggStateUpdateFn`: updates `count` logical
// rows into aggregate state slot(s) at byte offset `state_offset`:
//   - Grouped scatter mode (`group_states != nullptr`): entry `i in [0..count)`
//     updates `group_states[i] + state_offset`.
//   - Single-target mode (`group_states == nullptr`, `single_state != nullptr`):
//     all `count` rows update `single_state + state_offset` (enabling
//     register-accumulated tight loops in ungrouped `HashAgg` and
//     `PhysicalStreamAgg` contiguous group runs).
//
// `input_row_count` is the logical cardinality of `arg_vecs` so
// `Vector::ToUnifiedFormat(input_row_count, &fmt)` safely covers any sparse
// index in `row_indices[0..count)`. When `row_indices == nullptr`, logical row
// indices are contiguous `[0 .. count)`. When `out_dynamic_bytes_delta !=
// nullptr`, accumulates the exact signed net change in `dynamic_bytes` across
// all mutated states into `*out_dynamic_bytes_delta` (caller initializes
// `*out_dynamic_bytes_delta` before calling; fixed-size aggregates ignore it).
// When `count == 0`, returns `Ok()` immediately without touching any pointer.
// May be `nullptr` for scalar fallback.
using AggStateUpdateBatchFn = Status (*)(
    const AggregateExecSpec& spec, const std::vector<const Vector*>& arg_vecs,
    size_t input_row_count, const uint32_t* row_indices, size_t count,
    uint8_t* const* group_states, uint8_t* single_state, size_t state_offset,
    int64_t* out_dynamic_bytes_delta);

// Merges a partial source aggregate state `src_state` into `dst_state`
// (supporting future parallel / partitioned aggregation and verified by unit
// tests for every built-in aggregate).
using AggStateCombineFn = Status (*)(const AggregateExecSpec& spec,
                                     const uint8_t* src_state,
                                     uint8_t* dst_state);

// Vectorized batch counterpart of `AggStateCombineFn`: merges `count` partial
// aggregate states from `src_group_states[i] + state_offset` into
// `dst_group_states[i] + state_offset`. When `out_dynamic_bytes_delta !=
// nullptr`, accumulates the exact signed net change in `dynamic_bytes` across
// all mutated destination states into `*out_dynamic_bytes_delta`. When `count ==
// 0`, returns `Ok()` immediately. May be `nullptr` for scalar fallback.
using AggStateCombineBatchFn = Status (*)(
    const AggregateExecSpec& spec, const uint8_t* const* src_group_states,
    uint8_t* const* dst_group_states, size_t count, size_t state_offset,
    int64_t* out_dynamic_bytes_delta);

// Extracts the final SQL `Value` from `state` without mutating it (empty-group
// state yields `0` for `COUNT` and `Value::Null(spec.return_type)` for all
// other standard SQL aggregates).
using AggStateFinalizeFn = Result<Value> (*)(const AggregateExecSpec& spec,
                                             const uint8_t* state);

// Appends a self-contained binary representation of an initialized aggregate
// accumulator state `state` into `*out` (used by spilled parallel `HashAgg`
// partial-state partitioning).
using AggStateSerializeFn = Status (*)(const AggregateExecSpec& spec,
                                       const uint8_t* state, std::string* out);

// Reconstructs an aggregate accumulator state from `data` into an ALREADY
// `init`-ed `state` buffer (paired with `AggStateSerializeFn`).
using AggStateDeserializeFn = Status (*)(const AggregateExecSpec& spec,
                                         std::string_view data, uint8_t* state);

// Returns estimated dynamic heap bytes currently owned by `state` outside its
// fixed `state_size` slot (e.g. `ArrayAggState::elems` or `StringAggState`).
// May be `nullptr` for fixed-size aggregate states.
using AggStateDynamicBytesFn = uint64_t (*)(const AggregateExecSpec& spec,
                                            const uint8_t* state) noexcept;

// -----------------------------------------------------------------------------
// Aggregate Function Descriptor
// -----------------------------------------------------------------------------

// Immutable descriptor pairing a built-in aggregate function's identity,
// EXPLAIN label, aliases, arity/star rules, state layout, binder callback, and
// execution lifecycle callbacks in one self-contained record.
//
// Lifetime requirement: `name`, `explain_name`, and every entry in `aliases`
// are non-owning `std::string_view`s and must refer to static / process-
// lifetime lowercase ASCII strings (uppercase for `explain_name`).
struct AggregateFunction {
  // Canonical lowercase SQL name registered in `FunctionRegistry` (e.g. "sum").
  std::string_view name;

  // Display label rendered by `EXPLAIN` and `InferAggLabel` (e.g. "SUM").
  std::string_view explain_name;

  // Additional lowercase SQL aliases resolving to this exact descriptor
  // (e.g. {"every"} for "bool_and").
  std::vector<std::string_view> aliases;

  // Inclusive allowed argument count bounds (excluding `func(*)` when
  // `allow_star == true`).
  size_t min_args = 0;
  size_t max_args = 0;

  // True iff SQL `func(*)` syntax is permitted (currently only `count`).
  bool allow_star = false;

  // Per-group state layout (`state_size > 0`; `state_align` must be a non-zero
  // power of two).
  size_t state_size = 0;
  size_t state_align = 1;

  // Transitional legacy bind callback (removed once aggregates migrate to
  // `resolve`), plus optional AST-free pre-bind hint and resolver callbacks.
  AggFuncBindFn bind = nullptr;
  FuncArgHintFn arg_hint = nullptr;
  AggFuncResolveFn resolve = nullptr;

  // Non-null execution lifecycle callbacks.
  AggStateInitFn init = nullptr;
  AggStateUpdateFn update = nullptr;
  AggStateCombineFn combine = nullptr;
  AggStateFinalizeFn finalize = nullptr;

  // Optional destructor callback for non-trivially-destructible states
  // (e.g. states holding `std::string` or `std::optional<Value>`).
  AggStateDestroyFn destroy = nullptr;

  // Binary partial-state serialization callbacks for spilled parallel `HashAgg`.
  AggStateSerializeFn serialize = nullptr;
  AggStateDeserializeFn deserialize = nullptr;

  // Optional dynamic heap-byte estimator and growth classification for
  // `OperatorMemoryPool` accounting and spill scheduling in `HashAgg`.
  AggStateDynamicBytesFn dynamic_bytes = nullptr;
  AggDynamicGrowthKind dynamic_growth = AggDynamicGrowthKind::NONE;

  // Optional vectorized batch update & combine callbacks. When
  // `nullptr`, `HashAgg` and `PhysicalStreamAgg` automatically fall back to
  // per-row `update` / `combine`.
  AggStateUpdateBatchFn update_batch = nullptr;
  AggStateCombineBatchFn combine_batch = nullptr;
};

// Execution-side kernel bundle attached to a metadata-only `AggregateFunction`
// entry by `src/execution/functions/` via `FunctionRegistry::AttachAggregateKernel`.
struct AggregateKernelSpec {
  size_t state_size = 0;
  size_t state_align = 1;

  AggStateInitFn init = nullptr;
  AggStateUpdateFn update = nullptr;
  AggStateCombineFn combine = nullptr;
  AggStateFinalizeFn finalize = nullptr;
  AggStateDestroyFn destroy = nullptr;
  AggStateSerializeFn serialize = nullptr;
  AggStateDeserializeFn deserialize = nullptr;
  AggStateDynamicBytesFn dynamic_bytes = nullptr;
  AggDynamicGrowthKind dynamic_growth = AggDynamicGrowthKind::NONE;
  AggStateUpdateBatchFn update_batch = nullptr;
  AggStateCombineBatchFn combine_batch = nullptr;
};

// Returns true iff `id` stores out-of-line variable-length or nested heap
// payloads (`TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`). Fixed-width scalar
// types always incur 0 dynamic heap bytes in `BOUNDED_PER_GROUP` accumulators.
[[nodiscard]] constexpr bool TypeHasDynamicHeapBytes(TypeId id) noexcept {
  switch (id) {
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return true;
    default:
      return false;
  }
}

// Returns true iff `spec`'s accumulator can allocate dynamic heap bytes for
// its resolved `return_type`, requiring `OperatorMemoryPool` delta accounting.
[[nodiscard]] inline bool SpecNeedsDynamicBytesTracking(
    const AggregateExecSpec& spec) noexcept {
  if (spec.func == nullptr || spec.func->dynamic_bytes == nullptr ||
      spec.func->dynamic_growth == AggDynamicGrowthKind::NONE) {
    return false;
  }
  if (spec.func->dynamic_growth == AggDynamicGrowthKind::BOUNDED_PER_GROUP) {
    return TypeHasDynamicHeapBytes(spec.return_type.id);
  }
  return true;
}

}  // namespace rocksql
