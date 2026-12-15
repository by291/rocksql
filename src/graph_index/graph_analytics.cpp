// =============================================================================
// graph_index/graph_analytics.cpp — PageRank, WCC, Common Neighbors & Jaccard
// =============================================================================

#include "graph_index/graph_algorithms.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "runtime/memory_pool.hpp"
#include "runtime/workload_budget.hpp"

namespace rocksql {

namespace {

inline constexpr uint64_t kCoopCheckStride = 4096u;

struct AnalyticsGuard {
  const GraphExecContext& ctx;
  uint64_t ops_since_check = 0;
  int64_t last_clock_ns = 0;
  uint32_t chunk_counter = 0;

  explicit AnalyticsGuard(const GraphExecContext& exec_ctx) noexcept
      : ctx(exec_ctx) {}

  [[nodiscard]] Status CheckImmediate() const {
    if (ctx.cancel_flag != nullptr &&
        ctx.cancel_flag->load(std::memory_order_relaxed)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "graph analytics query canceled");
    }
    return Status::Ok();
  }

  [[nodiscard]] Status Step(uint64_t delta = 1u) {
    ops_since_check += delta;
    if (ops_since_check < kCoopCheckStride) {
      return Status::Ok();
    }
    const uint64_t batch = ops_since_check;
    ops_since_check = 0;
    if (ctx.cancel_flag != nullptr &&
        ctx.cancel_flag->load(std::memory_order_relaxed)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "graph analytics query canceled");
    }
    if (ctx.budget != nullptr) {
      ctx.budget->OnBatchCheckpoint(batch, /*spilled_now=*/false,
                                    &last_clock_ns, &chunk_counter);
    }
    return Status::Ok();
  }
};

[[nodiscard]] Status ReserveOrOom(TrackedReservation* res, uint64_t bytes,
                                  std::string_view op_name) {
  if (bytes == 0u || res == nullptr) {
    return Status::Ok();
  }
  Status st = res->TryAdd(bytes);
  if (!st.ok()) {
    return Status::Errorf(SqlState::OUT_OF_MEMORY,
                          "{}: memory budget exceeded while reserving {} bytes",
                          op_name, bytes);
  }
  return Status::Ok();
}

[[nodiscard]] Status ValidatePairInputs(const GraphReadView& view,
                                        GraphNodeKeyView key_a,
                                        GraphNodeKeyView key_b,
                                        std::optional<std::string_view> label) {
  if (key_a.kind() != view.schema().key_kind ||
      key_b.kind() != view.schema().key_kind) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph node key kind does not match index schema");
  }
  if (label.has_value() && !view.schema().has_labels) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "label filter requires a graph index configured with label_col");
  }
  return Status::Ok();
}

// Advances `idx` past consecutive duplicate `GraphVid` values in a sorted
// CSR/CSC slice (arising from parallel edges), returning the distinct value.
[[nodiscard]] inline GraphVid NextDistinctVid(std::span<const GraphVid> s,
                                              size_t* idx) noexcept {
  const GraphVid v = s[*idx];
  do {
    ++(*idx);
  } while (*idx < s.size() && s[*idx] == v);
  return v;
}

// Collects sorted, deduplicated live neighbor `GraphVid`s of `u` into `out`
// with full `OperatorMemoryPool` tracking.
[[nodiscard]] Status CollectDistinctNeighbors(
    const GraphReadView& view, GraphVid u, GraphDirection dir,
    const GraphLabelFilter& filter, AnalyticsGuard* guard,
    TrackedReservation* res, std::vector<GraphVid>* out,
    GraphTraversalCounters* counters, std::string_view op_name) {
  out->clear();
  Status loop_status = Status::Ok();

  view.ForEachNeighbor(
      u, dir, filter,
      [&](const GraphNeighborEdge& e) {
        if (counters != nullptr) {
          ++counters->expanded_edges;
        }
        loop_status = guard->Step();
        if (!loop_status.ok()) {
          return false;
        }
        loop_status = ReserveOrOom(res, sizeof(GraphVid), op_name);
        if (!loop_status.ok()) {
          return false;
        }
        out->push_back(e.neighbor);
        return true;
      },
      counters);

  if (!loop_status.ok()) {
    return loop_status;
  }

  std::sort(out->begin(), out->end());
  out->erase(std::unique(out->begin(), out->end()), out->end());
  return Status::Ok();
}

}  // namespace

// -----------------------------------------------------------------------------
// 7. GraphPageRank (Unweighted & Weighted Damped Power Iteration)
// -----------------------------------------------------------------------------

Result<std::vector<GraphPageRankRow>> GraphPageRank(
    const GraphReadView& view, double damping, int32_t max_iters,
    double tolerance, bool weighted, const GraphExecContext& ctx) {
  if (!std::isfinite(damping) || damping <= 0.0 || damping >= 1.0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph_pagerank: damping must lie strictly in (0, 1)");
  }
  if (max_iters < 1 || max_iters > 1000) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph_pagerank: max_iters must be in [1, 1000]");
  }
  if (!std::isfinite(tolerance) || tolerance < 0.0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph_pagerank: tolerance must be >= 0.0");
  }

  AnalyticsGuard guard(ctx);
  Status st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  const uint32_t max_vid = view.MaxVidExclusive();
  if (max_vid == 0u) {
    return std::vector<GraphPageRankRow>{};
  }

  TrackedReservation res(ctx.memory_pool);
  st = ReserveOrOom(&res, static_cast<uint64_t>(max_vid) * sizeof(uint32_t),
                    "graph_pagerank");
  if (!st.ok()) {
    return st;
  }

  // Dense `vid -> active_idx` table (`UINT32_MAX` = inactive/orphaned vertex).
  std::vector<uint32_t> vid_to_active(max_vid, kInvalidGraphVid);
  std::vector<GraphVid> active_to_vid;

  struct PrEdge {
    uint32_t src_idx;
    uint32_t dst_idx;
    double weight;
  };
  std::vector<PrEdge> pr_edges;
  std::vector<uint32_t> out_deg;
  std::vector<double> out_w_sum;

  auto get_or_activate = [&](GraphVid v) -> Result<uint32_t> {
    if (vid_to_active[v] != kInvalidGraphVid) {
      return vid_to_active[v];
    }
    const uint64_t per_active =
        sizeof(GraphVid) + sizeof(uint32_t) + 3u * sizeof(double);
    Status rst = ReserveOrOom(&res, per_active, "graph_pagerank");
    if (!rst.ok()) {
      return rst;
    }
    const auto idx = static_cast<uint32_t>(active_to_vid.size());
    vid_to_active[v] = idx;
    active_to_vid.push_back(v);
    out_deg.push_back(0u);
    out_w_sum.push_back(0.0);
    return idx;
  };

  const bool directed = view.schema().directed;
  Status scan_status = Status::Ok();

  view.ForEachLiveEdge(
      [&](const GraphLogicalEdge& e) {
        scan_status = guard.Step();
        if (!scan_status.ok()) {
          return false;
        }
        if (weighted && (!std::isfinite(e.weight) || e.weight <= 0.0)) {
          scan_status = Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "graph_pagerank(weighted=true) requires strictly positive edge "
              "weights (> 0.0)");
          return false;
        }

        auto u_idx = get_or_activate(e.src);
        if (!u_idx.ok()) {
          scan_status = u_idx.status();
          return false;
        }
        auto v_idx = get_or_activate(e.dst);
        if (!v_idx.ok()) {
          scan_status = v_idx.status();
          return false;
        }

        const uint32_t ui = u_idx.value();
        const uint32_t vi = v_idx.value();
        const double w = weighted ? e.weight : 1.0;
        const bool add_reverse = (!directed && ui != vi);

        scan_status = ReserveOrOom(
            &res, (add_reverse ? 2u : 1u) * sizeof(PrEdge), "graph_pagerank");
        if (!scan_status.ok()) {
          return false;
        }

        pr_edges.push_back(PrEdge{ui, vi, w});
        ++out_deg[ui];
        out_w_sum[ui] += w;

        if (add_reverse) {
          pr_edges.push_back(PrEdge{vi, ui, w});
          ++out_deg[vi];
          out_w_sum[vi] += w;
        }
        return true;
      },
      ctx.counters);

  if (!scan_status.ok()) {
    return scan_status;
  }

  const size_t n = active_to_vid.size();
  if (n == 0u) {
    return std::vector<GraphPageRankRow>{};
  }
  if (ctx.counters != nullptr) {
    ctx.counters->visited_nodes += n;
  }

  std::vector<double> rank(n, 1.0 / static_cast<double>(n));
  std::vector<double> next_rank(n, 0.0);

  for (int32_t iter = 0; iter < max_iters; ++iter) {
    st = guard.CheckImmediate();
    if (!st.ok()) {
      return st;
    }

    double dangling_mass = 0.0;
    for (size_t i = 0; i < n; ++i) {
      if (out_deg[i] == 0u) {
        dangling_mass += rank[i];
      }
    }

    const double base_mass = (1.0 - damping) / static_cast<double>(n) +
                             damping * dangling_mass / static_cast<double>(n);
    std::fill(next_rank.begin(), next_rank.end(), base_mass);

    for (const auto& e : pr_edges) {
      if (ctx.counters != nullptr) {
        ++ctx.counters->expanded_edges;
      }
      st = guard.Step();
      if (!st.ok()) {
        return st;
      }
      const double denom = weighted ? out_w_sum[e.src_idx]
                                    : static_cast<double>(out_deg[e.src_idx]);
      next_rank[e.dst_idx] += damping * rank[e.src_idx] * (e.weight / denom);
    }

    double l1_delta = 0.0;
    for (size_t i = 0; i < n; ++i) {
      l1_delta += std::abs(next_rank[i] - rank[i]);
    }
    rank.swap(next_rank);

    if (l1_delta <= tolerance) {
      break;
    }
  }

  st = ReserveOrOom(&res, n * sizeof(GraphPageRankRow), "graph_pagerank");
  if (!st.ok()) {
    return st;
  }

  std::vector<GraphPageRankRow> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    out.push_back(GraphPageRankRow{
        .node_id = GraphNodeKey::FromView(view.ResolveNode(active_to_vid[i])),
        .score = rank[i],
    });
  }

  std::sort(out.begin(), out.end(),
            [](const GraphPageRankRow& a, const GraphPageRankRow& b) noexcept {
              return CompareGraphNodeKeys(a.node_id.AsView(),
                                          b.node_id.AsView()) < 0;
            });
  return out;
}

// -----------------------------------------------------------------------------
// 8. GraphWcc (Undirected Union-Find with Canonical Minimum External Key)
// -----------------------------------------------------------------------------

Result<std::vector<GraphWccRow>> GraphWcc(const GraphReadView& view,
                                          const GraphExecContext& ctx) {
  AnalyticsGuard guard(ctx);
  Status st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  const uint32_t max_vid = view.MaxVidExclusive();
  if (max_vid == 0u) {
    return std::vector<GraphWccRow>{};
  }

  TrackedReservation res(ctx.memory_pool);
  const uint64_t dsu_bytes = static_cast<uint64_t>(max_vid) *
                             (2u * sizeof(uint32_t) + 2u * sizeof(uint8_t));
  st = ReserveOrOom(&res, dsu_bytes, "graph_wcc");
  if (!st.ok()) {
    return st;
  }

  std::vector<uint32_t> parent(max_vid);
  std::iota(parent.begin(), parent.end(), uint32_t{0});
  std::vector<uint8_t> dsu_rank(max_vid, 0u);
  std::vector<uint8_t> active(max_vid, 0u);

  auto find_root = [&](uint32_t x) noexcept -> uint32_t {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];  // Path halving.
      x = parent[x];
    }
    return x;
  };

  auto unite = [&](uint32_t a, uint32_t b) noexcept {
    a = find_root(a);
    b = find_root(b);
    if (a == b) {
      return;
    }
    if (dsu_rank[a] < dsu_rank[b]) {
      std::swap(a, b);
    }
    parent[b] = a;
    if (dsu_rank[a] == dsu_rank[b]) {
      ++dsu_rank[a];
    }
  };

  Status scan_status = Status::Ok();
  view.ForEachLiveEdge(
      [&](const GraphLogicalEdge& e) {
        if (ctx.counters != nullptr) {
          ++ctx.counters->expanded_edges;
        }
        scan_status = guard.Step();
        if (!scan_status.ok()) {
          return false;
        }
        active[e.src] = 1u;
        active[e.dst] = 1u;
        unite(e.src, e.dst);
        return true;
      },
      ctx.counters);

  if (!scan_status.ok()) {
    return scan_status;
  }

  // Compute canonical minimum external key `vid` per component root so
  // `component_id` is 100% invariant to internal `vid` compaction order.
  std::vector<GraphVid> comp_min_vid(max_vid, kInvalidGraphVid);
  size_t active_count = 0;
  for (uint32_t v = 0; v < max_vid; ++v) {
    if (!active[v]) {
      continue;
    }
    ++active_count;
    const uint32_t r = find_root(v);
    if (comp_min_vid[r] == kInvalidGraphVid ||
        CompareGraphNodeKeys(view.ResolveNode(v),
                             view.ResolveNode(comp_min_vid[r])) < 0) {
      comp_min_vid[r] = v;
    }
  }

  if (ctx.counters != nullptr) {
    ctx.counters->visited_nodes += active_count;
  }

  st = ReserveOrOom(&res, active_count * sizeof(GraphWccRow), "graph_wcc");
  if (!st.ok()) {
    return st;
  }

  std::vector<GraphWccRow> out;
  out.reserve(active_count);
  for (uint32_t v = 0; v < max_vid; ++v) {
    if (!active[v]) {
      continue;
    }
    const uint32_t r = find_root(v);
    out.push_back(GraphWccRow{
        .node_id = GraphNodeKey::FromView(view.ResolveNode(v)),
        .component_id =
            GraphNodeKey::FromView(view.ResolveNode(comp_min_vid[r])),
    });
  }

  std::sort(out.begin(), out.end(),
            [](const GraphWccRow& a, const GraphWccRow& b) noexcept {
              return CompareGraphNodeKeys(a.node_id.AsView(),
                                          b.node_id.AsView()) < 0;
            });
  return out;
}

// -----------------------------------------------------------------------------
// 9. GraphCommonNeighbors & 10. GraphJaccard
// -----------------------------------------------------------------------------

Result<std::vector<GraphNodeKey>> GraphCommonNeighbors(
    const GraphReadView& view, GraphNodeKeyView key_a, GraphNodeKeyView key_b,
    GraphDirection dir, std::optional<std::string_view> label,
    const GraphExecContext& ctx) {
  Status st = ValidatePairInputs(view, key_a, key_b, label);
  if (!st.ok()) {
    return st;
  }

  AnalyticsGuard guard(ctx);
  st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  const auto vid_a = view.LookupNode(key_a);
  const auto vid_b = view.LookupNode(key_b);
  const GraphLabelFilter filter = view.PrepareLabelFilter(label);
  if (!vid_a.has_value() || !vid_b.has_value() || filter.matches_nothing()) {
    return std::vector<GraphNodeKey>{};
  }
  if (ctx.counters != nullptr) {
    ctx.counters->visited_nodes += 2u;
  }

  TrackedReservation res(ctx.memory_pool);

  // Zero-sort O(deg_a + deg_b) two-pointer fast path on clean dense segments.
  if (view.IsCleanDenseSegment() && !filter.active &&
      (!view.schema().directed || dir != GraphDirection::BOTH)) {
    const auto sa = view.TryGetCleanCsrSlice(*vid_a, dir);
    const auto sb = view.TryGetCleanCsrSlice(*vid_b, dir);
    if (ctx.counters != nullptr) {
      ctx.counters->csr_hits += sa.size() + sb.size();
      ctx.counters->expanded_edges += sa.size() + sb.size();
    }

    std::vector<GraphNodeKey> out;
    size_t ia = 0;
    size_t ib = 0;
    while (ia < sa.size() && ib < sb.size()) {
      const GraphVid va = sa[ia];
      const GraphVid vb = sb[ib];
      if (va == vb) {
        st = ReserveOrOom(&res, sizeof(GraphNodeKey), "graph_common_neighbors");
        if (!st.ok()) {
          return st;
        }
        out.push_back(GraphNodeKey::FromView(view.ResolveNode(va)));
        (void)NextDistinctVid(sa, &ia);
        (void)NextDistinctVid(sb, &ib);
      } else if (va < vb) {
        (void)NextDistinctVid(sa, &ia);
      } else {
        (void)NextDistinctVid(sb, &ib);
      }
    }
    // Base segment `vid`s are already in canonical ascending external-key order.
    return out;
  }

  std::vector<GraphVid> set_a;
  std::vector<GraphVid> set_b;
  st = CollectDistinctNeighbors(view, *vid_a, dir, filter, &guard, &res, &set_a,
                                ctx.counters, "graph_common_neighbors");
  if (!st.ok()) {
    return st;
  }
  st = CollectDistinctNeighbors(view, *vid_b, dir, filter, &guard, &res, &set_b,
                                ctx.counters, "graph_common_neighbors");
  if (!st.ok()) {
    return st;
  }

  std::vector<GraphNodeKey> out;
  size_t ia = 0;
  size_t ib = 0;
  while (ia < set_a.size() && ib < set_b.size()) {
    if (set_a[ia] == set_b[ib]) {
      st = ReserveOrOom(&res, sizeof(GraphNodeKey), "graph_common_neighbors");
      if (!st.ok()) {
        return st;
      }
      out.push_back(GraphNodeKey::FromView(view.ResolveNode(set_a[ia])));
      ++ia;
      ++ib;
    } else if (set_a[ia] < set_b[ib]) {
      ++ia;
    } else {
      ++ib;
    }
  }

  std::sort(out.begin(), out.end(),
            [](const GraphNodeKey& a, const GraphNodeKey& b) noexcept {
              return CompareGraphNodeKeys(a.AsView(), b.AsView()) < 0;
            });
  return out;
}

Result<double> GraphJaccard(const GraphReadView& view, GraphNodeKeyView key_a,
                            GraphNodeKeyView key_b, GraphDirection dir,
                            std::optional<std::string_view> label,
                            const GraphExecContext& ctx) {
  Status st = ValidatePairInputs(view, key_a, key_b, label);
  if (!st.ok()) {
    return st;
  }

  AnalyticsGuard guard(ctx);
  st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  const auto vid_a = view.LookupNode(key_a);
  const auto vid_b = view.LookupNode(key_b);
  const GraphLabelFilter filter = view.PrepareLabelFilter(label);
  if (!vid_a.has_value() || !vid_b.has_value() || filter.matches_nothing()) {
    return 0.0;
  }
  if (ctx.counters != nullptr) {
    ctx.counters->visited_nodes += 2u;
  }

  // Zero-allocation O(deg_a + deg_b) two-pointer fast path on clean segments.
  if (view.IsCleanDenseSegment() && !filter.active &&
      (!view.schema().directed || dir != GraphDirection::BOTH)) {
    const auto sa = view.TryGetCleanCsrSlice(*vid_a, dir);
    const auto sb = view.TryGetCleanCsrSlice(*vid_b, dir);
    if (ctx.counters != nullptr) {
      ctx.counters->csr_hits += sa.size() + sb.size();
      ctx.counters->expanded_edges += sa.size() + sb.size();
    }

    uint64_t inter = 0;
    uint64_t uni = 0;
    size_t ia = 0;
    size_t ib = 0;
    while (ia < sa.size() && ib < sb.size()) {
      const GraphVid va = sa[ia];
      const GraphVid vb = sb[ib];
      if (va == vb) {
        ++inter;
        ++uni;
        (void)NextDistinctVid(sa, &ia);
        (void)NextDistinctVid(sb, &ib);
      } else if (va < vb) {
        ++uni;
        (void)NextDistinctVid(sa, &ia);
      } else {
        ++uni;
        (void)NextDistinctVid(sb, &ib);
      }
    }
    while (ia < sa.size()) {
      ++uni;
      (void)NextDistinctVid(sa, &ia);
    }
    while (ib < sb.size()) {
      ++uni;
      (void)NextDistinctVid(sb, &ib);
    }
    return (uni == 0u)
               ? 0.0
               : (static_cast<double>(inter) / static_cast<double>(uni));
  }

  TrackedReservation res(ctx.memory_pool);
  std::vector<GraphVid> set_a;
  std::vector<GraphVid> set_b;
  st = CollectDistinctNeighbors(view, *vid_a, dir, filter, &guard, &res, &set_a,
                                ctx.counters, "graph_jaccard");
  if (!st.ok()) {
    return st;
  }
  st = CollectDistinctNeighbors(view, *vid_b, dir, filter, &guard, &res, &set_b,
                                ctx.counters, "graph_jaccard");
  if (!st.ok()) {
    return st;
  }

  uint64_t inter = 0;
  size_t ia = 0;
  size_t ib = 0;
  while (ia < set_a.size() && ib < set_b.size()) {
    if (set_a[ia] == set_b[ib]) {
      ++inter;
      ++ia;
      ++ib;
    } else if (set_a[ia] < set_b[ib]) {
      ++ia;
    } else {
      ++ib;
    }
  }
  const uint64_t uni = static_cast<uint64_t>(set_a.size()) +
                       static_cast<uint64_t>(set_b.size()) - inter;
  return (uni == 0u) ? 0.0
                     : (static_cast<double>(inter) / static_cast<double>(uni));
}

}  // namespace rocksql
