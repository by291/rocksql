// =============================================================================
// optimizer/rewrites/decorrelate_internal.hpp — Private Decorrelation Contracts
// =============================================================================
//
// Strictly private to `src/optimizer/rewrites/{subquery_extract,
// dependent_join_unnest,dependent_join_pushdown}.cpp` (enforced by
// `scripts/check_layer_deps.py` Rule 2ac). Never included by public optimizer
// headers, upper layers, tests, or benchmarks.
// =============================================================================

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "optimizer/analysis/correl_analysis.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql::optimizer_detail::decorr {

struct DomainPlan {
  std::unique_ptr<LogicalPlanNode> plan;
  std::vector<ColumnSchema> schema;
  std::vector<ColumnBinding> bindings;
};

using DomainFactory = std::function<DomainPlan()>;

struct CteDomainInfo {
  std::vector<ColumnSchema> d_schema;
};

using CteDomainMap = ankerl::unordered_dense::map<uint64_t, CteDomainInfo>;

struct PushedPlan {
  std::unique_ptr<LogicalPlanNode> plan;
  std::vector<ColumnBinding> d_bindings;
  std::vector<ColumnSchema> d_schema;
};

// -----------------------------------------------------------------------------
// Neumann-Kemper Pushdown (`dependent_join_pushdown.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] bool CanPushDependentJoin(
    const LogicalPlanNode* node,
    const ankerl::unordered_dense::set<uint64_t>& widened_ctes);

[[nodiscard]] PushedPlan PushDependentJoin(
    std::unique_ptr<LogicalPlanNode> node, const DomainFactory& make_domain,
    const std::vector<ColumnBinding>& corr,
    const std::vector<ColumnSchema>& corr_schema,
    const CteDomainMap& cte_domains);

// -----------------------------------------------------------------------------
// Dependent-Join Unnesting (`dependent_join_unnest.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] bool CanUnnestDependentJoin(const LogicalDependentJoin& dj);

[[nodiscard]] std::unique_ptr<LogicalPlanNode> UnnestDependentJoin(
    std::unique_ptr<LogicalDependentJoin> dj);

}  // namespace rocksql::optimizer_detail::decorr
