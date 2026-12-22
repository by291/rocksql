// =============================================================================
// execution/operators/partition_append.cpp — Streaming Parallel PartitionAppend
// =============================================================================
//
// Implements `PhysicalPartitionAppendSource`:
//   - Init-time `$1..$n` + `RuntimeFilter` dynamic partition pruning across
//     `RANGE` (single & multi-column lexicographic, gap-free `DEFAULT`),
//     `LIST` (exact/range/Bloom `MayContainValue`, `DEFAULT`), and `HASH`
//     (finite Cartesian exact routing).
//   - Dual-level parallelism: intra-partition morsel delegation when dynamic
//     pruning leaves 1 child, and lock-free atomic inter-partition work
//     stealing when `K >= 2` children survive and `!preserve_order`.
//   - Per-branch `PipelineDriver` execution with immediate RocksDB iterator
//     cleanup on branch completion and `row_limit_hint` early stop.
// =============================================================================

#include "execution/operators/partition_append.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog.hpp"
#include "catalog/partition_directory.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline_driver.hpp"
#include "execution/runtime_filter.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

constexpr size_t kMaxDynamicHashCartesian = 256;

// Lightweight per-partition-key domain assembled once at `Open()` time from
// evaluated `$1..$n` `DynamicPruneClause`s and published `RuntimeFilter`s.
struct DynamicBound {
  Value val;
  bool inclusive = true;
};

struct DynamicKeyDomain {
  std::optional<DynamicBound> lower;
  std::optional<DynamicBound> upper;
  std::optional<std::vector<Value>> in_vals;
  bool known_not_null = false;
  bool contradicted = false;

  void TightenLower(const Value& v, bool inclusive) {
    if (contradicted) {
      return;
    }
    known_not_null = true;
    if (!lower.has_value()) {
      lower = DynamicBound{v, inclusive};
    } else {
      const int cmp = CompareNonNullPgValues(v, lower->val);
      if (cmp > 0 || (cmp == 0 && !inclusive && lower->inclusive)) {
        lower = DynamicBound{v, inclusive};
      }
    }
    CheckBounds();
  }

  void TightenUpper(const Value& v, bool inclusive) {
    if (contradicted) {
      return;
    }
    known_not_null = true;
    if (!upper.has_value()) {
      upper = DynamicBound{v, inclusive};
    } else {
      const int cmp = CompareNonNullPgValues(v, upper->val);
      if (cmp < 0 || (cmp == 0 && !inclusive && upper->inclusive)) {
        upper = DynamicBound{v, inclusive};
      }
    }
    CheckBounds();
  }

  void IntersectValues(std::vector<Value> candidates) {
    if (contradicted) {
      return;
    }
    known_not_null = true;

    // Sort & deduplicate `candidates` using PostgreSQL value ordering.
    std::sort(candidates.begin(), candidates.end(),
              [](const Value& a, const Value& b) {
                return CompareNonNullPgValues(a, b) < 0;
              });
    candidates.erase(std::unique(candidates.begin(), candidates.end(),
                                 [](const Value& a, const Value& b) {
                                   return CompareNonNullPgValues(a, b) == 0;
                                 }),
                     candidates.end());

    if (in_vals.has_value()) {
      std::vector<Value> merged;
      for (const Value& c : candidates) {
        auto it = std::lower_bound(in_vals->begin(), in_vals->end(), c,
                                   [](const Value& a, const Value& b) {
                                     return CompareNonNullPgValues(a, b) < 0;
                                   });
        if (it != in_vals->end() && CompareNonNullPgValues(*it, c) == 0) {
          merged.push_back(c);
        }
      }
      in_vals = std::move(merged);
    } else {
      in_vals = std::move(candidates);
    }

    FilterInValsByBounds();
  }

  void CheckBounds() {
    if (lower.has_value() && upper.has_value()) {
      const int cmp = CompareNonNullPgValues(lower->val, upper->val);
      if (cmp > 0 || (cmp == 0 && (!lower->inclusive || !upper->inclusive))) {
        contradicted = true;
        return;
      }
    }
    FilterInValsByBounds();
  }

  void FilterInValsByBounds() {
    if (!in_vals.has_value()) {
      return;
    }
    std::vector<Value> kept;
    kept.reserve(in_vals->size());
    for (const Value& v : *in_vals) {
      if (lower.has_value()) {
        const int c = CompareNonNullPgValues(v, lower->val);
        if (c < 0 || (c == 0 && !lower->inclusive)) {
          continue;
        }
      }
      if (upper.has_value()) {
        const int c = CompareNonNullPgValues(v, upper->val);
        if (c > 0 || (c == 0 && !upper->inclusive)) {
          continue;
        }
      }
      kept.push_back(v);
    }
    in_vals = std::move(kept);
    if (in_vals->empty()) {
      contradicted = true;
      return;
    }
    // Tighten `lower` and `upper` from surviving finite `in_vals`.
    TightenLowerRaw(in_vals->front(), true);
    TightenUpperRaw(in_vals->back(), true);
  }

  [[nodiscard]] std::optional<Value> EqConst() const {
    if (in_vals.has_value() && in_vals->size() == 1) {
      return (*in_vals)[0];
    }
    if (lower.has_value() && upper.has_value() && lower->inclusive &&
        upper->inclusive &&
        CompareNonNullPgValues(lower->val, upper->val) == 0) {
      return lower->val;
    }
    return std::nullopt;
  }

 private:
  void TightenLowerRaw(const Value& v, bool inclusive) {
    if (!lower.has_value()) {
      lower = DynamicBound{v, inclusive};
    } else {
      const int cmp = CompareNonNullPgValues(v, lower->val);
      if (cmp > 0 || (cmp == 0 && !inclusive && lower->inclusive)) {
        lower = DynamicBound{v, inclusive};
      }
    }
  }

  void TightenUpperRaw(const Value& v, bool inclusive) {
    if (!upper.has_value()) {
      upper = DynamicBound{v, inclusive};
    } else {
      const int cmp = CompareNonNullPgValues(v, upper->val);
      if (cmp < 0 || (cmp == 0 && !inclusive && upper->inclusive)) {
        upper = DynamicBound{v, inclusive};
      }
    }
  }
};

[[nodiscard]] Result<Value> EvalDynamicScalarExpr(const PhysicalExpr& expr,
                                                  const ExecContext* exec_ctx) {
  DataChunk empty_chunk;
  empty_chunk.Initialize({}, 1);
  empty_chunk.SetCardinality(1);
  Vector out_vec(expr.return_type, 1);
  if (Status st =
          ExpressionExecutor::Evaluate(expr, empty_chunk, &out_vec, exec_ctx);
      !st.ok()) {
    return st;
  }
  return out_vec.GetValue(0);
}

[[nodiscard]] std::optional<Value> CoerceDynamicValue(const Value& v,
                                                      const LogicalType& target,
                                                      const TimeZoneSpec* tz) {
  if (v.IsNull()) {
    return std::nullopt;
  }
  if (v.Type() == target) {
    return v;
  }
  auto res = v.CastTo(target, tz);
  if (!res.ok() || res.value().IsNull()) {
    return std::nullopt;
  }
  return std::move(res).value();
}

[[nodiscard]] int CompareValToBoundDatum(
    const Value& val, const PartitionBoundDatum& datum) noexcept {
  if (datum.kind == PartitionBoundKind::MINVALUE) {
    return 1;
  }
  if (datum.kind == PartitionBoundKind::MAXVALUE) {
    return -1;
  }
  if (!datum.typed_value.has_value() || datum.typed_value->IsNull()) {
    return 0;
  }
  return CompareNonNullPgValues(val, *datum.typed_value);
}

[[nodiscard]] bool RangeEntryMayOverlapDynamicDomains(
    const PartitionDirectory::RangeEntry& entry,
    std::span<const DynamicKeyDomain> domains) noexcept {
  const size_t arity = domains.size();
  if (entry.lower.size() != arity || entry.upper.size() != arity) {
    return true;
  }

  // Lower-bound check against exclusive `entry.upper`.
  for (size_t k = 0; k < arity; ++k) {
    const DynamicKeyDomain& dom = domains[k];
    const PartitionBoundDatum& hi = entry.upper[k];
    if (hi.kind == PartitionBoundKind::MAXVALUE) {
      break;
    }
    if (!dom.lower.has_value()) {
      break;
    }
    const int cmp = CompareValToBoundDatum(dom.lower->val, hi);
    if (cmp > 0) {
      return false;
    }
    if (cmp < 0) {
      break;
    }
    if (k + 1 == arity) {
      return false;
    }
    if (!dom.lower->inclusive) {
      return false;
    }
    if (dom.EqConst().has_value()) {
      continue;
    }
    break;
  }

  // Upper-bound check against inclusive `entry.lower`.
  for (size_t k = 0; k < arity; ++k) {
    const DynamicKeyDomain& dom = domains[k];
    const PartitionBoundDatum& lo = entry.lower[k];
    if (lo.kind == PartitionBoundKind::MINVALUE) {
      break;
    }
    if (!dom.upper.has_value()) {
      break;
    }
    const int cmp = CompareValToBoundDatum(dom.upper->val, lo);
    if (cmp < 0) {
      return false;
    }
    if (cmp > 0) {
      break;
    }
    if (!dom.upper->inclusive) {
      return false;
    }
    if (k + 1 == arity) {
      break;
    }
    continue;
  }

  // Exact finite `in_vals` check on leading key column.
  if (domains[0].in_vals.has_value()) {
    bool any_match = false;
    for (const Value& cand : *domains[0].in_vals) {
      const int cmp_lo = CompareValToBoundDatum(cand, entry.lower[0]);
      const int cmp_hi = CompareValToBoundDatum(cand, entry.upper[0]);
      if (cmp_lo < 0) {
        continue;
      }
      if (arity == 1 ? (cmp_hi >= 0) : (cmp_hi > 0)) {
        continue;
      }
      any_match = true;
      break;
    }
    if (!any_match) {
      return false;
    }
  }

  return true;
}

[[nodiscard]] bool DynamicRangesCompletelyCoverSingleKey(
    const std::vector<const PartitionDirectory::RangeEntry*>& surviving,
    const DynamicKeyDomain& dom) noexcept {
  if (!dom.known_not_null || surviving.empty()) {
    return false;
  }
  if (dom.in_vals.has_value()) {
    for (const Value& cand : *dom.in_vals) {
      bool covered = false;
      for (const auto* re : surviving) {
        if (CompareValToBoundDatum(cand, re->lower[0]) >= 0 &&
            CompareValToBoundDatum(cand, re->upper[0]) < 0) {
          covered = true;
          break;
        }
      }
      if (!covered) {
        return false;
      }
    }
    return true;
  }

  for (size_t i = 1; i < surviving.size(); ++i) {
    if (ComparePartitionBoundDatum(surviving[i - 1]->upper[0],
                                   surviving[i]->lower[0]) != 0) {
      return false;
    }
  }

  const PartitionBoundDatum& first_lo = surviving.front()->lower[0];
  if (first_lo.kind != PartitionBoundKind::MINVALUE) {
    if (!dom.lower.has_value() ||
        CompareValToBoundDatum(dom.lower->val, first_lo) < 0) {
      return false;
    }
  }

  const PartitionBoundDatum& last_hi = surviving.back()->upper[0];
  if (last_hi.kind != PartitionBoundKind::MAXVALUE) {
    if (!dom.upper.has_value()) {
      return false;
    }
    const int cmp = CompareValToBoundDatum(dom.upper->val, last_hi);
    if (cmp > 0 || (cmp == 0 && dom.upper->inclusive)) {
      return false;
    }
  }

  return true;
}

[[nodiscard]] bool ValueSatisfiesDynamicDomain(
    const Value& v, const DynamicKeyDomain& dom) noexcept {
  if (dom.in_vals.has_value()) {
    bool found = false;
    for (const Value& cand : *dom.in_vals) {
      if (CompareNonNullPgValues(v, cand) == 0) {
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  if (dom.lower.has_value()) {
    const int cmp = CompareNonNullPgValues(v, dom.lower->val);
    if (cmp < 0 || (cmp == 0 && !dom.lower->inclusive)) {
      return false;
    }
  }
  if (dom.upper.has_value()) {
    const int cmp = CompareNonNullPgValues(v, dom.upper->val);
    if (cmp > 0 || (cmp == 0 && !dom.upper->inclusive)) {
      return false;
    }
  }
  return true;
}

// Holds an open child partition branch (`BuiltPartitionBranch` + active
// `PipelineDriver`) and guarantees deterministic teardown in reverse order.
struct PartitionBranchRunner {
  BuiltPartitionBranch branch;
  std::vector<PhysicalOperator*> raw_ops;
  std::unique_ptr<PipelineDriver> driver;

  void Close() noexcept {
    if (driver != nullptr) {
      driver->Close();
      driver.reset();
    }
    if (branch.source != nullptr) {
      branch.source->Close();
    }
    for (auto& op : branch.ops) {
      if (op != nullptr) {
        op->Close();
      }
    }
    raw_ops.clear();
    branch.ops.clear();
    branch.op_plans.clear();
    branch.source.reset();
    branch.source_plan = nullptr;
  }

  ~PartitionBranchRunner() noexcept { Close(); }
};

// Walks `node` and its descendants within one partition child branch to
// increment `loops` on every operator — including fused `PhysicalFilter
// (PhysicalSeqScan)` trees whose `LoweredChain` folds `Filter` into the scan
// and leaves `source_plan == nullptr` / `op_plans` empty.
void IncrementSubtreeLoops(detail::PipelineTelemetryTable* telemetry,
                           const PhysicalPlanNode* node) {
  if (telemetry == nullptr || node == nullptr) {
    return;
  }
  telemetry->IncrementLoops(node);
  for (const auto& ch : node->children) {
    IncrementSubtreeLoops(telemetry, ch.get());
  }
}

Result<std::unique_ptr<PartitionBranchRunner>> OpenBranchRunner(
    const PartitionBranchFactory& factory, const PhysicalPlanNode& child_plan,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    bool prefer_cached_reads, bool record_touched_flags) {
  auto built_res = factory(child_plan);
  if (!built_res.ok()) {
    return built_res.status();
  }

  auto runner = std::make_unique<PartitionBranchRunner>();
  runner->branch = std::move(built_res).value();
  if (runner->branch.source == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalPartitionAppendSource: child branch factory returned null "
        "source");
  }

  if (prefer_cached_reads) {
    runner->branch.source->PreferCachedReads();
  }

  // Dynamically opened child branches increment their own `loops` count here
  // (pruned children never reach this path and stay at `loops = 0`).
  IncrementSubtreeLoops(telemetry, &child_plan);

  runner->raw_ops.reserve(runner->branch.ops.size());
  for (const auto& op : runner->branch.ops) {
    runner->raw_ops.push_back(op.get());
  }

  PipelineDriverConfig cfg;
  cfg.source = runner->branch.source.get();
  cfg.source_plan = runner->branch.source_plan;
  cfg.ops = runner->raw_ops;
  cfg.op_plan_nodes = runner->branch.op_plans;
  cfg.exec_ctx = exec_ctx;
  cfg.telemetry = telemetry;
  cfg.drain_policy = DriverDrainPolicy::ALL_OPERATORS;
  cfg.batch_capacity = runner->branch.source->PreferredBatchCapacity();
  cfg.record_touched_flags = record_touched_flags;

  runner->driver = std::make_unique<PipelineDriver>(cfg);
  return runner;
}

// Global parallel state shared across worker threads for
// `PhysicalPartitionAppendSource`:
//   - Single-child delegation mode (`delegated_child_global != nullptr`)
//   - Multi-child lock-free work-stealing mode (`active_indices.size() >= 2`)
class PartitionAppendGlobalState final : public GlobalSourceState {
 public:
  const PhysicalPartitionAppendNode* plan_node = nullptr;
  PartitionBranchFactory branch_factory;
  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  bool prefer_cached_reads = false;
  uint64_t row_limit_hint = 0;

  std::vector<size_t> active_indices;
  std::atomic<size_t> next_active_pos{0};
  std::atomic<uint64_t> rows_emitted{0};

  // Single-child intra-partition parallel delegation state (when dynamic
  // pruning leaves exactly 1 parallel-capable leaf source).
  BuiltPartitionBranch delegated_branch;
  std::shared_ptr<GlobalSourceState> delegated_child_global;
  bool short_circuited = false;

  void Close() noexcept override {
    if (delegated_child_global != nullptr) {
      delegated_child_global->Close();
      delegated_child_global.reset();
    }
    if (delegated_branch.source != nullptr) {
      delegated_branch.source->Close();
      delegated_branch.source.reset();
    }
    delegated_branch.ops.clear();
  }

  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    if (short_circuited) {
      return true;
    }
    if (delegated_child_global != nullptr) {
      return delegated_child_global->IsShortCircuited();
    }
    return active_indices.empty();
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    if (short_circuited || active_indices.empty()) {
      return 0;
    }
    if (delegated_child_global != nullptr) {
      return delegated_child_global->EffectiveWorkers(requested);
    }
    if (active_indices.size() <= 1) {
      return 1;
    }
    return std::min<uint32_t>(requested,
                              static_cast<uint32_t>(active_indices.size()));
  }
};

// Worker source claiming whole surviving child partitions via lock-free atomic
// work stealing (or delegating morsels to the 1 surviving parallel child).
class PartitionAppendWorkerSource final : public PhysicalSource {
 public:
  PartitionAppendWorkerSource(
      std::shared_ptr<PartitionAppendGlobalState> global_state,
      std::vector<LogicalType> output_types,
      std::unique_ptr<PhysicalSource> delegated_worker)
      : global_(std::move(global_state)),
        output_types_(std::move(output_types)),
        delegated_worker_(std::move(delegated_worker)) {}

  ~PartitionAppendWorkerSource() noexcept override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (delegated_worker_ != nullptr) {
      if (global_->row_limit_hint > 0 &&
          global_->rows_emitted.load(std::memory_order_relaxed) >=
              global_->row_limit_hint) {
        delegated_worker_->Close();
        return SourceResult::FINISHED;
      }
      auto res = delegated_worker_->GetData(chunk);
      if (!res.ok()) {
        return res.status();
      }
      if (res.value() == SourceResult::HAVE_MORE_OUTPUT && chunk != nullptr) {
        global_->rows_emitted.fetch_add(chunk->size(),
                                        std::memory_order_relaxed);
        delegated_rows_ += chunk->size();
      }
      return res;
    }

    while (true) {
      if (global_->exec_ctx != nullptr) {
        if (Status st = global_->exec_ctx->CheckCancelled(); !st.ok()) {
          Close();
          return st;
        }
      }

      if (global_->row_limit_hint > 0 &&
          global_->rows_emitted.load(std::memory_order_relaxed) >=
              global_->row_limit_hint) {
        Close();
        return SourceResult::FINISHED;
      }

      if (active_runner_ == nullptr) {
        const size_t pos =
            global_->next_active_pos.fetch_add(1, std::memory_order_relaxed);
        if (pos >= global_->active_indices.size()) {
          return SourceResult::FINISHED;
        }
        const size_t child_idx = global_->active_indices[pos];
        auto open_res = OpenBranchRunner(
            global_->branch_factory, *global_->plan_node->children[child_idx],
            global_->exec_ctx, global_->telemetry, global_->prefer_cached_reads,
            /*record_touched_flags=*/false);
        if (!open_res.ok()) {
          return open_res.status();
        }
        active_runner_ = std::move(open_res).value();
      }

      auto pull_res = active_runner_->driver->NextChunkSwap(chunk);
      if (!pull_res.ok()) {
        active_runner_->Close();
        active_runner_.reset();
        return pull_res.status();
      }

      if (pull_res.value() == SourceResult::HAVE_MORE_OUTPUT) {
        if (chunk != nullptr && chunk->size() > 0) {
          global_->rows_emitted.fetch_add(chunk->size(),
                                          std::memory_order_relaxed);
          return SourceResult::HAVE_MORE_OUTPUT;
        }
        continue;
      }

      // Current partition branch exhausted; release its RocksDB iterator
      // immediately before stealing the next surviving partition.
      active_runner_->Close();
      active_runner_.reset();
    }
  }

  void Close() noexcept override {
    if (delegated_worker_ != nullptr) {
      delegated_worker_->Close();
      if (!delegated_telemetry_flushed_ && global_ != nullptr &&
          global_->telemetry != nullptr &&
          global_->delegated_branch.source_plan != nullptr &&
          delegated_rows_ > 0) {
        delegated_telemetry_flushed_ = true;
        global_->telemetry->AddStats(global_->delegated_branch.source_plan,
                                     delegated_rows_, 0.0);
      }
    }
    if (active_runner_ != nullptr) {
      active_runner_->Close();
      active_runner_.reset();
    }
  }

 private:
  std::shared_ptr<PartitionAppendGlobalState> global_;
  std::vector<LogicalType> output_types_;
  std::unique_ptr<PhysicalSource> delegated_worker_;
  std::unique_ptr<PartitionBranchRunner> active_runner_;
  uint64_t delegated_rows_ = 0;
  bool delegated_telemetry_flushed_ = false;
};

}  // namespace

struct PhysicalPartitionAppendSource::ActiveBranchState {
  std::unique_ptr<PartitionBranchRunner> runner;
};

PhysicalPartitionAppendSource::PhysicalPartitionAppendSource(
    const PhysicalPartitionAppendNode* plan_node,
    PartitionBranchFactory branch_factory, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry, bool parallel_safe)
    : plan_node_(plan_node),
      branch_factory_(std::move(branch_factory)),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      parallel_safe_(parallel_safe) {
  if (plan_node_ != nullptr) {
    output_types_ = ExtractSchemaTypes(plan_node_->schema);
  }
}

PhysicalPartitionAppendSource::~PhysicalPartitionAppendSource() noexcept {
  Close();
}

Result<std::vector<size_t>>
PhysicalPartitionAppendSource::ComputeActiveBranches() const {
  std::vector<size_t> all_indices;
  if (plan_node_ == nullptr || plan_node_->children.empty()) {
    return all_indices;
  }

  const size_t n_children = plan_node_->children.size();
  all_indices.reserve(n_children);
  for (size_t i = 0; i < n_children; ++i) {
    all_indices.push_back(i);
  }

  auto record_telemetry = [&](size_t surviving_count) {
    if (telemetry_ != nullptr && !telemetry_recorded_) {
      telemetry_recorded_ = true;
      const uint32_t pruned_dyn =
          (n_children >= surviving_count)
              ? static_cast<uint32_t>(n_children - surviving_count)
              : 0u;
      telemetry_->AddPartitionStats(
          plan_node_, plan_node_->total_partition_count,
          plan_node_->statically_pruned_count, pruned_dyn);
    }
  };

  const bool has_dyn_clauses = !plan_node_->dynamic_prune_clauses.empty();
  const bool has_rf_probes = !plan_node_->rf_probes.empty() &&
                             exec_ctx_ != nullptr &&
                             exec_ctx_->state.runtime_filters != nullptr;

  if ((!has_dyn_clauses && !has_rf_probes) ||
      plan_node_->parent_table == nullptr ||
      !plan_node_->parent_table->partition_spec.has_value() ||
      exec_ctx_ == nullptr || exec_ctx_->services.catalog == nullptr) {
    record_telemetry(all_indices.size());
    return all_indices;
  }

  const TableCatalogEntry& parent = *plan_node_->parent_table;
  const PartitionSpec& spec = *parent.partition_spec;
  const size_t arity = spec.key_col_ids.size();

  auto dir = exec_ctx_->services.catalog->GetPartitionDirectory(
      parent.table_id, exec_ctx_->config.txn);
  if (dir == nullptr || arity == 0) {
    record_telemetry(all_indices.size());
    return all_indices;
  }

  std::vector<LogicalType> key_types;
  key_types.reserve(arity);
  for (uint32_t col_id : spec.key_col_ids) {
    auto idx = parent.FindColumnIndexById(col_id);
    if (!idx.has_value()) {
      record_telemetry(all_indices.size());
      return all_indices;
    }
    key_types.push_back(parent.columns[*idx].type);
  }

  const TimeZoneSpec* tz =
      (exec_ctx_ != nullptr) ? exec_ctx_->config.timezone.get() : nullptr;

  std::vector<DynamicKeyDomain> domains(arity);
  std::vector<std::vector<std::shared_ptr<const RuntimeFilterState>>> key_rfs(
      arity);
  bool always_false = false;

  // 1. Evaluate `$1..$n` dynamic pruning clauses.
  for (const DynamicPruneClause& clause : plan_node_->dynamic_prune_clauses) {
    if (clause.part_key_ordinal >= arity || clause.rhs_exprs.empty()) {
      continue;
    }
    DynamicKeyDomain& dom = domains[clause.part_key_ordinal];
    const LogicalType& ktype = key_types[clause.part_key_ordinal];

    if (!clause.is_in_list) {
      auto val_res = EvalDynamicScalarExpr(*clause.rhs_exprs[0], exec_ctx_);
      if (!val_res.ok()) {
        return val_res.status();
      }
      const Value& raw = val_res.value();
      if (raw.IsNull()) {
        // Strict comparison with NULL evaluates to UNKNOWN -> 0 matching rows!
        always_false = true;
        break;
      }
      auto coerced = CoerceDynamicValue(raw, ktype, tz);
      if (!coerced.has_value()) {
        continue;
      }
      switch (clause.op) {
        case BinaryOp::EQ:
          dom.IntersectValues({*coerced});
          break;
        case BinaryOp::LT:
          dom.TightenUpper(*coerced, /*inclusive=*/false);
          break;
        case BinaryOp::LTE:
          dom.TightenUpper(*coerced, /*inclusive=*/true);
          break;
        case BinaryOp::GT:
          dom.TightenLower(*coerced, /*inclusive=*/false);
          break;
        case BinaryOp::GTE:
          dom.TightenLower(*coerced, /*inclusive=*/true);
          break;
        default:
          break;
      }
    } else {
      std::vector<Value> list_vals;
      list_vals.reserve(clause.rhs_exprs.size());
      bool all_coerced = true;
      for (const auto& rhs_expr : clause.rhs_exprs) {
        auto val_res = EvalDynamicScalarExpr(*rhs_expr, exec_ctx_);
        if (!val_res.ok()) {
          return val_res.status();
        }
        const Value& raw = val_res.value();
        if (raw.IsNull()) {
          continue;
        }
        auto coerced = CoerceDynamicValue(raw, ktype, tz);
        if (!coerced.has_value()) {
          all_coerced = false;
          break;
        }
        list_vals.push_back(std::move(*coerced));
      }
      if (all_coerced) {
        if (list_vals.empty()) {
          always_false = true;
          break;
        }
        dom.IntersectValues(std::move(list_vals));
      }
    }

    if (dom.contradicted) {
      always_false = true;
      break;
    }
  }

  // 2. Apply published HashJoin `RuntimeFilter` probes targeting partition keys.
  if (!always_false && has_rf_probes) {
    const size_t n_probes =
        std::min(plan_node_->rf_probes.size(),
                 plan_node_->rf_probe_part_key_ordinals.size());
    for (size_t j = 0; j < n_probes; ++j) {
      const uint32_t ord = plan_node_->rf_probe_part_key_ordinals[j];
      if (ord >= arity) {
        continue;
      }
      auto rf = exec_ctx_->state.runtime_filters->Find(
          plan_node_->rf_probes[j].filter_id);
      if (rf == nullptr || !rf->published) {
        continue;
      }
      if (rf->IsAlwaysFalse()) {
        always_false = true;
        break;
      }

      DynamicKeyDomain& dom = domains[ord];
      const LogicalType& ktype = key_types[ord];
      dom.known_not_null = true;
      key_rfs[ord].push_back(rf);

      if (rf->exact_in_list_enabled && !rf->exact_values.empty()) {
        std::vector<Value> exact_coerced;
        exact_coerced.reserve(rf->exact_values.size());
        bool all_ok = true;
        for (const Value& v : rf->exact_values) {
          auto c = CoerceDynamicValue(v, ktype, tz);
          if (!c.has_value()) {
            all_ok = false;
            break;
          }
          exact_coerced.push_back(std::move(*c));
        }
        if (all_ok && !exact_coerced.empty()) {
          dom.IntersectValues(std::move(exact_coerced));
        }
      } else if (rf->min_max_valid) {
        if (auto cmin = CoerceDynamicValue(rf->min_val, ktype, tz);
            cmin.has_value()) {
          dom.TightenLower(*cmin, /*inclusive=*/true);
        }
        if (auto cmax = CoerceDynamicValue(rf->max_val, ktype, tz);
            cmax.has_value()) {
          dom.TightenUpper(*cmax, /*inclusive=*/true);
        }
      }

      if (dom.contradicted) {
        always_false = true;
        break;
      }
    }
  }

  if (always_false) {
    record_telemetry(0);
    return std::vector<size_t>{};
  }

  // 3. Evaluate surviving child `table_id`s against `PartitionDirectory`.
  ankerl::unordered_dense::set<uint32_t> allowed_ids;
  const uint32_t def_id = dir->default_partition_id();

  switch (dir->strategy()) {
    case PartitionStrategy::RANGE: {
      std::vector<const PartitionDirectory::RangeEntry*> surviving_ranges;
      surviving_ranges.reserve(dir->range_entries().size());
      for (const PartitionDirectory::RangeEntry& re : dir->range_entries()) {
        if (RangeEntryMayOverlapDynamicDomains(re, domains)) {
          allowed_ids.insert(re.table_id);
          surviving_ranges.push_back(&re);
        }
      }
      if (def_id != 0) {
        const bool default_pruned =
            (arity == 1) &&
            DynamicRangesCompletelyCoverSingleKey(surviving_ranges, domains[0]);
        if (!default_pruned) {
          allowed_ids.insert(def_id);
        }
      }
      break;
    }

    case PartitionStrategy::LIST: {
      const DynamicKeyDomain& dom = domains[0];
      const auto& rfs0 = key_rfs[0];
      std::string jsonb_scratch;

      if (dom.in_vals.has_value()) {
        // Exact finite candidate set -> O(1) lookup per value via
        // `PartitionDirectory::LookupListKey`, pruning `DEFAULT` when every
        // candidate maps to an explicit partition!
        bool need_default = false;
        std::string enc_buf;
        for (const Value& cand : *dom.in_vals) {
          bool rf_pass = true;
          for (const auto& rf : rfs0) {
            if (!rf->MayContainValue(cand, &jsonb_scratch)) {
              rf_pass = false;
              break;
            }
          }
          if (!rf_pass) {
            continue;
          }
          enc_buf.clear();
          KeyCodec::EncodeValueAsc(cand, &enc_buf);
          const uint32_t hit = dir->LookupListKey(enc_buf);
          if (hit != 0) {
            allowed_ids.insert(hit);
          } else {
            need_default = true;
          }
        }
        if (need_default && def_id != 0) {
          allowed_ids.insert(def_id);
        }
      } else {
        // Inspect each concrete LIST child's explicit value list against
        // `dom` + `rf->MayContainValue(...)`.
        for (uint32_t cid : dir->all_child_ids()) {
          if (cid == def_id) {
            allowed_ids.insert(cid);
            continue;
          }
          auto c_res = exec_ctx_->services.catalog->GetTableById(
              cid, CatalogReadContext{exec_ctx_->config.txn});
          if (!c_res.ok() || c_res.value() == nullptr ||
              !c_res.value()->partition_bound.has_value()) {
            allowed_ids.insert(cid);
            continue;
          }
          const PartitionBoundSpec& b = *c_res.value()->partition_bound;
          bool any_match = false;
          if (b.list_has_null && !dom.known_not_null) {
            any_match = true;
          }
          if (!any_match) {
            for (const PartitionBoundDatum& d : b.list_values) {
              if (!d.typed_value.has_value() || d.typed_value->IsNull()) {
                continue;
              }
              if (!ValueSatisfiesDynamicDomain(*d.typed_value, dom)) {
                continue;
              }
              bool rf_pass = true;
              for (const auto& rf : rfs0) {
                if (!rf->MayContainValue(*d.typed_value, &jsonb_scratch)) {
                  rf_pass = false;
                  break;
                }
              }
              if (rf_pass) {
                any_match = true;
                break;
              }
            }
          }
          if (any_match) {
            allowed_ids.insert(cid);
          }
        }
      }
      break;
    }

    case PartitionStrategy::HASH: {
      bool all_finite = true;
      size_t product = 1;
      for (size_t k = 0; k < arity; ++k) {
        if (!domains[k].in_vals.has_value() || domains[k].in_vals->empty()) {
          all_finite = false;
          break;
        }
        if (product > kMaxDynamicHashCartesian / domains[k].in_vals->size()) {
          all_finite = false;
          break;
        }
        product *= domains[k].in_vals->size();
      }

      if (!all_finite) {
        for (uint32_t cid : dir->all_child_ids()) {
          allowed_ids.insert(cid);
        }
      } else {
        std::vector<std::string> enc_bufs(arity);
        std::vector<std::optional<std::string_view>> enc_views(arity);
        std::vector<size_t> cursors(arity, 0);
        while (true) {
          for (size_t k = 0; k < arity; ++k) {
            enc_bufs[k].clear();
            KeyCodec::EncodeValueAsc((*domains[k].in_vals)[cursors[k]],
                                     &enc_bufs[k]);
            enc_views[k] = std::string_view(enc_bufs[k]);
          }
          const uint32_t hit = dir->RouteRow(enc_views);
          if (hit != 0) {
            allowed_ids.insert(hit);
          }
          size_t carry = arity;
          while (carry > 0) {
            --carry;
            ++cursors[carry];
            if (cursors[carry] < domains[carry].in_vals->size()) {
              break;
            }
            cursors[carry] = 0;
            if (carry == 0) {
              carry = arity + 1;
              break;
            }
          }
          if (carry == arity + 1) {
            break;
          }
        }
      }
      break;
    }

    default:
      for (uint32_t cid : dir->all_child_ids()) {
        allowed_ids.insert(cid);
      }
      break;
  }

  // Filter `plan_node_->child_table_ids` preserving exact optimizer branch order.
  std::vector<size_t> active;
  active.reserve(n_children);
  for (size_t i = 0; i < n_children && i < plan_node_->child_table_ids.size();
       ++i) {
    if (allowed_ids.contains(plan_node_->child_table_ids[i])) {
      active.push_back(i);
    }
  }

  record_telemetry(active.size());
  return active;
}

void PhysicalPartitionAppendSource::CloseActiveBranch() noexcept {
  if (active_branch_ != nullptr) {
    if (active_branch_->runner != nullptr) {
      active_branch_->runner->Close();
      active_branch_->runner.reset();
    }
    active_branch_.reset();
  }
}

Status PhysicalPartitionAppendSource::OpenNextSequentialBranch() {
  CloseActiveBranch();
  if (next_active_pos_ >= active_indices_.size()) {
    exhausted_ = true;
    return Status::Ok();
  }

  const size_t child_idx = active_indices_[next_active_pos_++];
  auto open_res = OpenBranchRunner(
      branch_factory_, *plan_node_->children[child_idx], exec_ctx_, telemetry_,
      prefer_cached_reads_, /*record_touched_flags=*/true);
  if (!open_res.ok()) {
    return open_res.status();
  }

  active_branch_ = std::make_unique<ActiveBranchState>();
  active_branch_->runner = std::move(open_res).value();
  return Status::Ok();
}

Result<SourceResult> PhysicalPartitionAppendSource::GetData(DataChunk* chunk) {
  if (exhausted_ || plan_node_ == nullptr) {
    return SourceResult::FINISHED;
  }

  if (!initialized_) {
    initialized_ = true;
    auto active_res = ComputeActiveBranches();
    if (!active_res.ok()) {
      return active_res.status();
    }
    active_indices_ = std::move(active_res).value();
    if (active_indices_.empty()) {
      exhausted_ = true;
      return SourceResult::FINISHED;
    }
  }

  const uint64_t limit_hint = plan_node_->row_limit_hint;

  while (true) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        Close();
        return st;
      }
    }

    if (limit_hint > 0 && rows_emitted_ >= limit_hint) {
      Close();
      return SourceResult::FINISHED;
    }

    if (active_branch_ == nullptr) {
      if (Status st = OpenNextSequentialBranch(); !st.ok()) {
        Close();
        return st;
      }
      if (exhausted_) {
        return SourceResult::FINISHED;
      }
    }

    auto pull_res = active_branch_->runner->driver->NextChunkSwap(chunk);
    if (!pull_res.ok()) {
      Close();
      return pull_res.status();
    }

    if (pull_res.value() == SourceResult::HAVE_MORE_OUTPUT) {
      if (chunk != nullptr && chunk->size() > 0) {
        rows_emitted_ += chunk->size();
        return SourceResult::HAVE_MORE_OUTPUT;
      }
      continue;
    }

    // Branch exhausted; release immediately before opening the next partition.
    CloseActiveBranch();
  }
}

void PhysicalPartitionAppendSource::Close() noexcept {
  CloseActiveBranch();
  exhausted_ = true;
}

Result<std::shared_ptr<GlobalSourceState>>
PhysicalPartitionAppendSource::CreateGlobalSourceState(
    const ParallelSourceRequest& req) {
  auto state = std::make_shared<PartitionAppendGlobalState>();
  state->plan_node = plan_node_;
  state->branch_factory = branch_factory_;
  state->exec_ctx = exec_ctx_;
  state->telemetry = telemetry_;
  state->prefer_cached_reads = prefer_cached_reads_;
  state->row_limit_hint =
      (plan_node_ != nullptr) ? plan_node_->row_limit_hint : 0u;

  auto active_res = ComputeActiveBranches();
  if (!active_res.ok()) {
    return active_res.status();
  }
  state->active_indices = std::move(active_res).value();

  if (state->active_indices.empty()) {
    state->short_circuited = true;
    return state;
  }

  // Single surviving child after dynamic pruning: delegate intra-partition
  // morsel parallelism directly to that concrete child source when eligible.
  if (state->active_indices.size() == 1) {
    const size_t only_idx = state->active_indices[0];
    auto built_res = branch_factory_(*plan_node_->children[only_idx]);
    if (!built_res.ok()) {
      return built_res.status();
    }
    BuiltPartitionBranch branch = std::move(built_res).value();
    if (branch.ops.empty() && branch.source != nullptr &&
        branch.source->SupportsParallel()) {
      if (prefer_cached_reads_) {
        branch.source->PreferCachedReads();
      }
      auto child_gs_res = branch.source->CreateGlobalSourceState(req);
      if (!child_gs_res.ok()) {
        branch.source->Close();
        return child_gs_res.status();
      }
      auto child_gs = std::move(child_gs_res).value();
      if (child_gs != nullptr &&
          child_gs->EffectiveWorkers(req.max_workers) > 1) {
        IncrementSubtreeLoops(telemetry_, plan_node_->children[only_idx].get());
        state->delegated_branch = std::move(branch);
        state->delegated_child_global = std::move(child_gs);
      } else {
        // Sequential fallback will open this single branch once in `GetData()`.
        if (child_gs != nullptr) {
          child_gs->Close();
        }
        branch.source->Close();
      }
    } else {
      // Fall back cleanly to sequential execution (EffectiveWorkers == 1).
      if (branch.source != nullptr) {
        branch.source->Close();
      }
    }
  }

  return state;
}

std::unique_ptr<PhysicalSource>
PhysicalPartitionAppendSource::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state, uint32_t worker_id) const {
  auto state = std::static_pointer_cast<PartitionAppendGlobalState>(
      std::move(global_state));
  std::unique_ptr<PhysicalSource> delegated_worker;
  if (state->delegated_child_global != nullptr &&
      state->delegated_branch.source != nullptr) {
    delegated_worker = state->delegated_branch.source->CreateWorkerSource(
        state->delegated_child_global, worker_id);
  }
  return std::make_unique<PartitionAppendWorkerSource>(
      std::move(state), output_types_, std::move(delegated_worker));
}

}  // namespace rocksql
