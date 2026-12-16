// =============================================================================
// graph_index/graph_analytics.cpp — PageRank, WCC, Common Neighbors & Jaccard
// =============================================================================

#include "graph_index/graph_algorithms.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "graph_index/graph_op_guard_internal.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

namespace {

using graph_detail::BufferedGraphReservation;
using graph_detail::GraphOpGuard;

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
    const GraphLabelFilter& filter, GraphOpGuard* guard,
    BufferedGraphReservation* res, std::vector<GraphVid>* out,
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
        loop_status = res->Reserve(sizeof(GraphVid), op_name);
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
  if (Status flush_st = res->Flush(op_name); !flush_st.ok()) {
    return flush_st;
  }

  std::sort(out->begin(), out->end());
  out->erase(std::unique(out->begin(), out->end()), out->end());
  return Status::Ok();
}

// Exact IEEE 754 power-of-two scale factor used when a vertex's outgoing
// finite positive weights sum to `+inf` (e.g. multiple `1e308` edges).
// Because `DBL_MAX * 2^-512 * 2^32 < 2^544 < 2^1024`, the scaled sum is
// guaranteed finite and stored negated (`-scaled_sum < 0.0`) in `out_w_sum[u]`.
inline constexpr double kPageRankOverflowScale = 0x1p-512;

[[nodiscard]] inline double PageRankContrib(double damping, double rank_u,
                                            double denom) noexcept {
  if (denom < 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return (damping * rank_u) / denom;
}

[[nodiscard]] inline double PageRankScaledEdgeMass(double damping,
                                                   double rank_u, double w,
                                                   double denom) noexcept {
  const double ratio =
      (denom < 0.0) ? ((w * kPageRankOverflowScale) / (-denom)) : (w / denom);
  return (damping * rank_u) * ratio;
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

  GraphOpGuard guard(ctx);
  Status st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  const uint32_t max_vid = view.MaxVidExclusive();
  if (max_vid == 0u) {
    return std::vector<GraphPageRankRow>{};
  }

  BufferedGraphReservation res(ctx.memory_pool);

  // Zero-copy fast path on clean dense segments: iterates `base_->out_*` /
  // `base_->in_*` directly (skipping the `O(E)` `pr_edges` copy and
  // `vid_to_active` remap), hoists `contrib[u] = damping * rank[u] / denom[u]`
  // once per vertex per iteration (`O(V)` divisions instead of `O(E)`), and
  // emits output directly in canonical `GraphVid = 0 .. N-1` order without
  // sorting. When `ResolveGraphParallelWorkers > 1`, dispatches a single fused
  // CSC-pull `CooperativeScheduler::RunParallel` pass per iteration with zero
  // atomic writes.
  if (const GraphSegment* clean_seg = view.TryGetCleanBaseSegment();
      clean_seg != nullptr) {
    const size_t n = clean_seg->num_nodes();
    if (n == 0u) {
      return std::vector<GraphPageRankRow>{};
    }

    const bool directed = clean_seg->schema().directed;
    const auto out_offsets = clean_seg->out_offsets();
    const auto out_dst = clean_seg->out_dst_vids();
    const bool use_weights = weighted && clean_seg->schema().has_weights;
    const auto out_weights = clean_seg->out_weights();

    const uint32_t workers = graph_detail::ResolveGraphParallelWorkers(
        ctx, clean_seg->num_fwd_entries());
    const bool use_parallel = (workers > 1u);

    // Parallel CSC pull maintains a double-buffered `next_contrib` vector so
    // each iteration executes BOTH the O(E) pull and the O(V) next-iteration
    // `contrib`/`dangling_mass`/`l1_delta` update inside ONE `RunParallel`
    // barrier with zero atomic writes.
    const uint64_t dbl_arrays =
        (use_parallel ? 4u : 3u) + (use_weights ? 1u : 0u);
    const uint64_t scratch_bytes =
        static_cast<uint64_t>(n) * dbl_arrays * sizeof(double) +
        (use_parallel
             ? static_cast<uint64_t>(workers) *
                   (2u * sizeof(double) + sizeof(uint64_t) + sizeof(uint8_t))
             : uint64_t{0});
    st = res.Reserve(scratch_bytes, "graph_pagerank");
    if (!st.ok()) {
      return st;
    }
    st = res.Flush("graph_pagerank");
    if (!st.ok()) {
      return st;
    }

    const auto check_cancelled = [&]() -> Status {
      return guard.CheckImmediate();
    };

    std::vector<double> out_w_sum;
    if (use_weights) {
      out_w_sum.assign(n, 0.0);
      if (use_parallel) {
        const std::vector<size_t> out_ranges =
            graph_detail::BuildEdgeBalancedRanges(out_offsets, n, workers);
        const WorkloadTier tier = (ctx.budget != nullptr)
                                      ? ctx.budget->tier()
                                      : WorkloadTier::L0_OLTP;
        st = ctx.scheduler->RunParallel(
            workers, tier, check_cancelled, [&](uint32_t wid) -> Status {
              GraphOpGuard worker_guard(ctx);
              const size_t u_begin = out_ranges[wid];
              const size_t u_end = out_ranges[wid + 1];
              for (size_t u = u_begin; u < u_end; ++u) {
                const uint64_t begin = out_offsets[u];
                const uint64_t end = out_offsets[u + 1];
                double sum = 0.0;
                for (uint64_t pos = begin; pos < end;) {
                  const uint64_t chunk_end = std::min<uint64_t>(
                      end, pos + graph_detail::kCoopCheckStride);
                  for (uint64_t idx = pos; idx < chunk_end; ++idx) {
                    const double w = out_weights[idx];
                    if (!std::isfinite(w) || w <= 0.0) {
                      return Status::Error(
                          SqlState::INVALID_PARAMETER_VALUE,
                          "graph_pagerank(weighted=true) requires strictly "
                          "positive edge weights (> 0.0)");
                    }
                    sum += w;
                  }
                  if (Status step_st = worker_guard.Step(chunk_end - pos);
                      !step_st.ok()) {
                    return step_st;
                  }
                  pos = chunk_end;
                }
                if (begin == end) {
                  if (Status step_st = worker_guard.Step(1u); !step_st.ok()) {
                    return step_st;
                  }
                }
                if (!std::isfinite(sum)) {
                  double scaled = 0.0;
                  for (uint64_t idx = begin; idx < end; ++idx) {
                    scaled += out_weights[idx] * kPageRankOverflowScale;
                  }
                  out_w_sum[u] = -scaled;
                } else {
                  out_w_sum[u] = sum;
                }
              }
              return Status::Ok();
            });
        if (!st.ok()) {
          return st;
        }
      } else {
        for (size_t u = 0; u < n; ++u) {
          const uint64_t begin = out_offsets[u];
          const uint64_t end = out_offsets[u + 1];
          double sum = 0.0;
          for (uint64_t pos = begin; pos < end;) {
            const uint64_t chunk_end =
                std::min<uint64_t>(end, pos + graph_detail::kCoopCheckStride);
            for (uint64_t idx = pos; idx < chunk_end; ++idx) {
              const double w = out_weights[idx];
              if (!std::isfinite(w) || w <= 0.0) {
                return Status::Error(
                    SqlState::INVALID_PARAMETER_VALUE,
                    "graph_pagerank(weighted=true) requires strictly positive "
                    "edge weights (> 0.0)");
              }
              sum += w;
            }
            st = guard.Step(chunk_end - pos);
            if (!st.ok()) {
              return st;
            }
            pos = chunk_end;
          }
          if (!std::isfinite(sum)) {
            double scaled = 0.0;
            for (uint64_t idx = begin; idx < end; ++idx) {
              scaled += out_weights[idx] * kPageRankOverflowScale;
            }
            out_w_sum[u] = -scaled;
          } else {
            out_w_sum[u] = sum;
          }
        }
      }
    }

    if (ctx.counters != nullptr) {
      ctx.counters->visited_nodes += n;
      ctx.counters->parallel_workers = workers;
    }

    const double inv_n = 1.0 / static_cast<double>(n);
    std::vector<double> rank(n, inv_n);
    std::vector<double> next_rank(n, 0.0);
    std::vector<double> contrib(n, 0.0);

    if (use_parallel) {
      // Directed segments expose reverse CSC in `in_*`; undirected segments
      // store symmetric adjacency (with single self-loops) directly in `out_*`.
      const auto pull_offsets =
          directed ? clean_seg->in_offsets() : clean_seg->out_offsets();
      const auto pull_src =
          directed ? clean_seg->in_src_vids() : clean_seg->out_dst_vids();
      const auto pull_weights =
          directed ? clean_seg->in_weights() : clean_seg->out_weights();

      const std::vector<size_t> pull_ranges =
          graph_detail::BuildEdgeBalancedRanges(pull_offsets, n, workers);
      std::vector<double> next_contrib(n, 0.0);

      // Initialize iteration-0 `contrib[u]` and `dangling_mass` for uniform
      // `rank[u] = 1/n` so every subsequent iteration runs in ONE barrier.
      double dangling_mass = 0.0;
      bool has_nonfinite_contrib = false;
      for (size_t u = 0; u < n; ++u) {
        if ((u & (graph_detail::kCoopCheckStride - 1u)) == 0u && u > 0u) {
          st = guard.Step(graph_detail::kCoopCheckStride);
          if (!st.ok()) {
            return st;
          }
        }
        const uint64_t deg = out_offsets[u + 1] - out_offsets[u];
        if (deg == 0u) {
          dangling_mass += inv_n;
          contrib[u] = 0.0;
        } else {
          const double denom =
              use_weights ? out_w_sum[u] : static_cast<double>(deg);
          const double c = PageRankContrib(damping, inv_n, denom);
          contrib[u] = c;
          if (!std::isfinite(c)) {
            has_nonfinite_contrib = true;
          }
        }
      }

      std::vector<double> worker_l1(workers, 0.0);
      std::vector<double> worker_next_dangling(workers, 0.0);
      std::vector<uint64_t> worker_edges(workers, 0u);
      std::vector<uint8_t> worker_nonfinite(workers, 0u);

      for (int32_t iter = 0; iter < max_iters; ++iter) {
        st = guard.CheckImmediate();
        if (!st.ok()) {
          return st;
        }

        const double base_mass =
            (1.0 - damping) * inv_n + damping * dangling_mass * inv_n;
        const WorkloadTier tier = (ctx.budget != nullptr)
                                      ? ctx.budget->tier()
                                      : WorkloadTier::L0_OLTP;

        st = ctx.scheduler->RunParallel(
            workers, tier, check_cancelled, [&](uint32_t wid) -> Status {
              GraphOpGuard worker_guard(ctx);
              const size_t v_begin = pull_ranges[wid];
              const size_t v_end = pull_ranges[wid + 1];

              double local_l1 = 0.0;
              double local_next_dangling = 0.0;
              uint64_t local_edges = 0u;
              bool local_nonfinite = false;

              for (size_t v = v_begin; v < v_end; ++v) {
                const uint64_t begin = pull_offsets[v];
                const uint64_t end = pull_offsets[v + 1];

                // Start at `base_mass` and accumulate incoming edges in
                // canonical ascending `(src_vid, edge_id)` order, matching the
                // exact left-to-right IEEE-754 summation order of serial push.
                double acc = base_mass;
                if (begin == end) {
                  if (Status step_st = worker_guard.Step(1u); !step_st.ok()) {
                    return step_st;
                  }
                } else {
                  local_edges += (end - begin);
                  for (uint64_t pos = begin; pos < end;) {
                    const uint64_t chunk_end = std::min<uint64_t>(
                        end, pos + graph_detail::kCoopCheckStride);
                    if (!use_weights) {
                      for (uint64_t idx = pos; idx < chunk_end; ++idx) {
                        acc += contrib[pull_src[idx]];
                      }
                    } else if (!has_nonfinite_contrib) {
                      for (uint64_t idx = pos; idx < chunk_end; ++idx) {
                        acc += contrib[pull_src[idx]] * pull_weights[idx];
                      }
                    } else {
                      // Subnormal-weight or overflow-sum fallback: compute
                      // `(damping * rank[u]) * (w / denom)` safely without
                      // overflowing `contrib[u]` or losing mass on `+inf` sums.
                      for (uint64_t idx = pos; idx < chunk_end; ++idx) {
                        const GraphVid u = pull_src[idx];
                        const double c = contrib[u];
                        if (std::isfinite(c)) {
                          acc += c * pull_weights[idx];
                        } else {
                          acc += PageRankScaledEdgeMass(damping, rank[u],
                                                        pull_weights[idx],
                                                        out_w_sum[u]);
                        }
                      }
                    }
                    if (Status step_st = worker_guard.Step(chunk_end - pos);
                        !step_st.ok()) {
                      return step_st;
                    }
                    pos = chunk_end;
                  }
                }

                next_rank[v] = acc;
                local_l1 += std::abs(acc - rank[v]);

                const uint64_t out_deg = out_offsets[v + 1] - out_offsets[v];
                if (out_deg == 0u) {
                  local_next_dangling += acc;
                  next_contrib[v] = 0.0;
                } else {
                  const double denom =
                      use_weights ? out_w_sum[v] : static_cast<double>(out_deg);
                  const double nc = PageRankContrib(damping, acc, denom);
                  next_contrib[v] = nc;
                  if (!std::isfinite(nc)) {
                    local_nonfinite = true;
                  }
                }
              }

              worker_l1[wid] = local_l1;
              worker_next_dangling[wid] = local_next_dangling;
              worker_edges[wid] = local_edges;
              worker_nonfinite[wid] = local_nonfinite ? 1u : 0u;
              return Status::Ok();
            });
        if (!st.ok()) {
          return st;
        }

        // Deterministic worker-order reduction (`0 .. workers - 1`).
        double l1_delta = 0.0;
        double next_dangling = 0.0;
        bool next_nonfinite = false;
        uint64_t iter_edges = 0u;
        for (uint32_t w = 0; w < workers; ++w) {
          l1_delta += worker_l1[w];
          next_dangling += worker_next_dangling[w];
          iter_edges += worker_edges[w];
          if (worker_nonfinite[w] != 0u) {
            next_nonfinite = true;
          }
        }
        if (ctx.counters != nullptr) {
          ctx.counters->expanded_edges += iter_edges;
          ctx.counters->csr_hits += iter_edges;
        }

        rank.swap(next_rank);
        contrib.swap(next_contrib);
        dangling_mass = next_dangling;
        has_nonfinite_contrib = next_nonfinite;

        if (l1_delta <= tolerance) {
          break;
        }
      }
    } else {
      for (int32_t iter = 0; iter < max_iters; ++iter) {
        st = guard.CheckImmediate();
        if (!st.ok()) {
          return st;
        }

        double dangling_mass = 0.0;
        for (size_t u = 0; u < n; ++u) {
          const uint64_t deg = out_offsets[u + 1] - out_offsets[u];
          if (deg == 0u) {
            dangling_mass += rank[u];
            contrib[u] = 0.0;
          } else {
            const double denom =
                use_weights ? out_w_sum[u] : static_cast<double>(deg);
            contrib[u] = PageRankContrib(damping, rank[u], denom);
          }
        }

        const double base_mass =
            (1.0 - damping) * inv_n + damping * dangling_mass * inv_n;
        std::fill(next_rank.begin(), next_rank.end(), base_mass);

        for (size_t u = 0; u < n; ++u) {
          const uint64_t begin = out_offsets[u];
          const uint64_t end = out_offsets[u + 1];
          if (begin == end) {
            continue;
          }

          const double c = contrib[u];
          const bool c_finite = std::isfinite(c);
          if (ctx.counters != nullptr) {
            const uint64_t deg = end - begin;
            ctx.counters->expanded_edges += deg;
            ctx.counters->csr_hits += deg;
          }

          // Chunked edge loop keeps super-hubs responsive to cancellation while
          // letting normal vertices execute a tight straight-line inner loop.
          for (uint64_t pos = begin; pos < end;) {
            const uint64_t chunk_end =
                std::min<uint64_t>(end, pos + graph_detail::kCoopCheckStride);
            if (use_weights) {
              if (c_finite) {
                for (uint64_t idx = pos; idx < chunk_end; ++idx) {
                  next_rank[out_dst[idx]] += c * out_weights[idx];
                }
              } else {
                const double denom = out_w_sum[u];
                for (uint64_t idx = pos; idx < chunk_end; ++idx) {
                  next_rank[out_dst[idx]] += PageRankScaledEdgeMass(
                      damping, rank[u], out_weights[idx], denom);
                }
              }
            } else {
              for (uint64_t idx = pos; idx < chunk_end; ++idx) {
                next_rank[out_dst[idx]] += c;
              }
            }
            st = guard.Step(chunk_end - pos);
            if (!st.ok()) {
              return st;
            }
            pos = chunk_end;
          }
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
    }

    st = res.Reserve(n * sizeof(GraphPageRankRow), "graph_pagerank");
    if (!st.ok()) {
      return st;
    }
    st = res.Flush("graph_pagerank");
    if (!st.ok()) {
      return st;
    }

    // Clean segment `vid`s `0 .. n-1` are already sorted in canonical ascending
    // external-key order, so no trailing `std::sort` is required.
    std::vector<GraphPageRankRow> out;
    out.reserve(n);
    for (size_t u = 0; u < n; ++u) {
      out.push_back(GraphPageRankRow{
          .node_id = GraphNodeKey::FromView(
              view.ResolveNode(static_cast<GraphVid>(u))),
          .score = rank[u],
      });
    }
    return out;
  }

  st = res.Reserve(static_cast<uint64_t>(max_vid) * sizeof(uint32_t),
                   "graph_pagerank");
  if (!st.ok()) {
    return st;
  }
  st = res.Flush("graph_pagerank");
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
        sizeof(GraphVid) + sizeof(uint32_t) + 4u * sizeof(double);
    Status rst = res.Reserve(per_active, "graph_pagerank");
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

        scan_status = res.Reserve((add_reverse ? 2u : 1u) * sizeof(PrEdge),
                                  "graph_pagerank");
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

  // Commit buffered active-vertex and edge-list reservations before returning
  // empty or allocating the rank/contribution scratch vectors.
  st = res.Flush("graph_pagerank");
  if (!st.ok()) {
    return st;
  }

  const size_t n = active_to_vid.size();
  if (n == 0u) {
    return std::vector<GraphPageRankRow>{};
  }
  if (ctx.counters != nullptr) {
    ctx.counters->visited_nodes += n;
  }

  if (weighted) {
    bool any_overflow = false;
    for (size_t i = 0; i < n; ++i) {
      if (out_deg[i] > 0u && !std::isfinite(out_w_sum[i])) {
        any_overflow = true;
        break;
      }
    }
    if (any_overflow) {
      std::vector<double> scaled_sums(n, 0.0);
      for (const auto& e : pr_edges) {
        if (!std::isfinite(out_w_sum[e.src_idx])) {
          scaled_sums[e.src_idx] += e.weight * kPageRankOverflowScale;
        }
      }
      for (size_t i = 0; i < n; ++i) {
        if (out_deg[i] > 0u && !std::isfinite(out_w_sum[i])) {
          out_w_sum[i] = -scaled_sums[i];
        }
      }
    }
  }

  const double inv_n = 1.0 / static_cast<double>(n);
  std::vector<double> rank(n, inv_n);
  std::vector<double> next_rank(n, 0.0);
  std::vector<double> contrib(n, 0.0);

  for (int32_t iter = 0; iter < max_iters; ++iter) {
    st = guard.CheckImmediate();
    if (!st.ok()) {
      return st;
    }

    double dangling_mass = 0.0;
    for (size_t i = 0; i < n; ++i) {
      if (out_deg[i] == 0u) {
        dangling_mass += rank[i];
        contrib[i] = 0.0;
      } else {
        const double denom =
            weighted ? out_w_sum[i] : static_cast<double>(out_deg[i]);
        contrib[i] = PageRankContrib(damping, rank[i], denom);
      }
    }

    const double base_mass =
        (1.0 - damping) * inv_n + damping * dangling_mass * inv_n;
    std::fill(next_rank.begin(), next_rank.end(), base_mass);

    for (const auto& e : pr_edges) {
      if (ctx.counters != nullptr) {
        ++ctx.counters->expanded_edges;
      }
      st = guard.Step();
      if (!st.ok()) {
        return st;
      }
      if (weighted) {
        const double c = contrib[e.src_idx];
        if (std::isfinite(c)) {
          next_rank[e.dst_idx] += c * e.weight;
        } else {
          next_rank[e.dst_idx] += PageRankScaledEdgeMass(
              damping, rank[e.src_idx], e.weight, out_w_sum[e.src_idx]);
        }
      } else {
        next_rank[e.dst_idx] += contrib[e.src_idx];
      }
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

  st = res.Reserve(n * sizeof(GraphPageRankRow), "graph_pagerank");
  if (!st.ok()) {
    return st;
  }
  st = res.Flush("graph_pagerank");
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
  GraphOpGuard guard(ctx);
  Status st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  const uint32_t max_vid = view.MaxVidExclusive();
  if (max_vid == 0u) {
    return std::vector<GraphWccRow>{};
  }

  BufferedGraphReservation res(ctx.memory_pool);

  // Clean dense segment fast path:
  //   1. Every vertex `0 .. n-1` is active (zero orphans) and ordered strictly
  //      ascending by canonical external key (`CompareGraphNodeKeys`), so the
  //      minimum `GraphVid` in any component IS its canonical `component_id`.
  //   2. Always linking `max(root_u, root_v) -> min(root_u, root_v)` enforces
  //      the monotonic forest invariant `0 <= parent[x] <= x`, eliminating
  //      `dsu_rank`, `active`, `comp_min_vid`, `CompareGraphNodeKeys`, and
  //      trailing `std::sort` (cutting scratch RAM by 60%).
  //   3. When `ResolveGraphParallelWorkers > 1`, executes lock-free atomic
  //      min-root CAS Union-Find over edge-balanced CSR ranges, followed by a
  //      single O(V) upward compression pass (`parent[v] = parent[parent[v]]`).
  if (const GraphSegment* clean_seg = view.TryGetCleanBaseSegment();
      clean_seg != nullptr) {
    const size_t n = clean_seg->num_nodes();
    if (n == 0u) {
      return std::vector<GraphWccRow>{};
    }

    const auto out_offsets = clean_seg->out_offsets();
    const auto out_dst = clean_seg->out_dst_vids();
    const bool directed = clean_seg->schema().directed;

    const uint32_t workers = graph_detail::ResolveGraphParallelWorkers(
        ctx, clean_seg->num_fwd_entries());
    const bool use_parallel = (workers > 1u);

    const uint64_t dsu_bytes =
        static_cast<uint64_t>(n) *
            (use_parallel ? sizeof(std::atomic<uint32_t>) : sizeof(uint32_t)) +
        (use_parallel ? static_cast<uint64_t>(workers) * sizeof(uint64_t)
                      : uint64_t{0});
    st = res.Reserve(dsu_bytes, "graph_wcc");
    if (!st.ok()) {
      return st;
    }
    st = res.Flush("graph_wcc");
    if (!st.ok()) {
      return st;
    }

    if (ctx.counters != nullptr) {
      ctx.counters->visited_nodes += n;
      ctx.counters->parallel_workers = workers;
    }

    if (use_parallel) {
      static_assert(std::atomic<uint32_t>::is_always_lock_free,
                    "Parallel GraphWcc requires lock-free 32-bit atomics");

      auto parent = std::make_unique<std::atomic<uint32_t>[]>(n);
      for (uint32_t v = 0; v < n; ++v) {
        if ((v & (graph_detail::kCoopCheckStride - 1u)) == 0u && v > 0u) {
          st = guard.Step(graph_detail::kCoopCheckStride);
          if (!st.ok()) {
            return st;
          }
        }
        parent[v].store(v, std::memory_order_relaxed);
      }

      const std::vector<size_t> out_ranges =
          graph_detail::BuildEdgeBalancedRanges(out_offsets, n, workers);
      std::vector<uint64_t> worker_edges(workers, 0u);

      const auto check_cancelled = [&]() -> Status {
        return guard.CheckImmediate();
      };
      const WorkloadTier tier =
          (ctx.budget != nullptr) ? ctx.budget->tier() : WorkloadTier::L0_OLTP;

      // Lock-free strictly-decreasing min-root Union-Find (Rem / Anderson-Woll
      // style): every successful CAS strictly lowers `parent[x]`, guaranteeing
      // acyclicity and termination; on CAS failure (`expected < hi`), linking
      // continues with `(expected, lo)` so no edge is ever lost.
      auto unite_atomic = [&](uint32_t u, uint32_t v) noexcept {
        while (true) {
          while (true) {
            const uint32_t pu = parent[u].load(std::memory_order_relaxed);
            if (pu == u) {
              break;
            }
            const uint32_t ppu = parent[pu].load(std::memory_order_relaxed);
            if (ppu != pu) {
              uint32_t expected = pu;
              (void)parent[u].compare_exchange_weak(expected, ppu,
                                                    std::memory_order_relaxed,
                                                    std::memory_order_relaxed);
            }
            u = ppu;
          }

          while (true) {
            const uint32_t pv = parent[v].load(std::memory_order_relaxed);
            if (pv == v) {
              break;
            }
            const uint32_t ppv = parent[pv].load(std::memory_order_relaxed);
            if (ppv != pv) {
              uint32_t expected = pv;
              (void)parent[v].compare_exchange_weak(expected, ppv,
                                                    std::memory_order_relaxed,
                                                    std::memory_order_relaxed);
            }
            v = ppv;
          }

          if (u == v) {
            return;
          }
          const uint32_t hi = (u > v) ? u : v;
          const uint32_t lo = (u > v) ? v : u;
          uint32_t expected = hi;
          if (parent[hi].compare_exchange_weak(expected, lo,
                                               std::memory_order_relaxed,
                                               std::memory_order_relaxed)) {
            return;
          }
          u = expected;
          v = lo;
        }
      };

      st = ctx.scheduler->RunParallel(
          workers, tier, check_cancelled, [&](uint32_t wid) -> Status {
            GraphOpGuard worker_guard(ctx);
            const size_t u_begin = out_ranges[wid];
            const size_t u_end = out_ranges[wid + 1];
            uint64_t local_edges = 0u;

            for (size_t u = u_begin; u < u_end; ++u) {
              const uint64_t begin = out_offsets[u];
              const uint64_t end = out_offsets[u + 1];
              if (begin == end) {
                if (Status step_st = worker_guard.Step(1u); !step_st.ok()) {
                  return step_st;
                }
                continue;
              }

              const auto u32 = static_cast<uint32_t>(u);
              local_edges += (end - begin);
              for (uint64_t pos = begin; pos < end;) {
                const uint64_t chunk_end = std::min<uint64_t>(
                    end, pos + graph_detail::kCoopCheckStride);
                for (uint64_t idx = pos; idx < chunk_end; ++idx) {
                  const uint32_t v32 = out_dst[idx];
                  if (v32 == u32 || (!directed && v32 < u32)) {
                    continue;
                  }
                  // Fast-path filter avoids CAS work once endpoints already
                  // share the same compressed parent.
                  if (parent[u32].load(std::memory_order_relaxed) ==
                      parent[v32].load(std::memory_order_relaxed)) {
                    continue;
                  }
                  unite_atomic(u32, v32);
                }
                if (Status step_st = worker_guard.Step(chunk_end - pos);
                    !step_st.ok()) {
                  return step_st;
                }
                pos = chunk_end;
              }
            }

            worker_edges[wid] = local_edges;
            return Status::Ok();
          });
      if (!st.ok()) {
        return st;
      }

      if (ctx.counters != nullptr) {
        for (uint32_t w = 0; w < workers; ++w) {
          ctx.counters->expanded_edges += worker_edges[w];
          ctx.counters->csr_hits += worker_edges[w];
        }
      }

      // Single O(V) upward compression pass: because `parent[v] <= v` holds
      // strictly for every vertex, when visiting `v` in ascending order,
      // `parent[parent[v]]` is already the final canonical minimum root.
      for (uint32_t v = 0; v < n; ++v) {
        if ((v & (graph_detail::kCoopCheckStride - 1u)) == 0u && v > 0u) {
          st = guard.Step(graph_detail::kCoopCheckStride);
          if (!st.ok()) {
            return st;
          }
        }
        const uint32_t p = parent[v].load(std::memory_order_relaxed);
        if (p != v) {
          parent[v].store(parent[p].load(std::memory_order_relaxed),
                          std::memory_order_relaxed);
        }
      }

      st = res.Reserve(n * sizeof(GraphWccRow), "graph_wcc");
      if (!st.ok()) {
        return st;
      }
      st = res.Flush("graph_wcc");
      if (!st.ok()) {
        return st;
      }

      std::vector<GraphWccRow> out;
      out.reserve(n);
      for (uint32_t v = 0; v < n; ++v) {
        if ((v & (graph_detail::kCoopCheckStride - 1u)) == 0u && v > 0u) {
          st = guard.Step(graph_detail::kCoopCheckStride);
          if (!st.ok()) {
            return st;
          }
        }
        const uint32_t root_vid = parent[v].load(std::memory_order_relaxed);
        out.push_back(GraphWccRow{
            .node_id = GraphNodeKey::FromView(view.ResolveNode(v)),
            .component_id = GraphNodeKey::FromView(view.ResolveNode(root_vid)),
        });
      }
      return out;
    }

    // Serial clean-segment min-root fast path: zero atomics, 4 B/vertex RAM,
    // and zero trailing `std::sort`.
    std::vector<uint32_t> parent(n);
    std::iota(parent.begin(), parent.end(), uint32_t{0});

    auto find_root_clean = [&](uint32_t x) noexcept -> uint32_t {
      while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
      }
      return x;
    };

    for (size_t u = 0; u < n; ++u) {
      const uint64_t begin = out_offsets[u];
      const uint64_t end = out_offsets[u + 1];
      if (begin == end) {
        continue;
      }

      const auto u32 = static_cast<uint32_t>(u);
      if (ctx.counters != nullptr) {
        const uint64_t deg = end - begin;
        ctx.counters->expanded_edges += deg;
        ctx.counters->csr_hits += deg;
      }

      for (uint64_t pos = begin; pos < end;) {
        const uint64_t chunk_end =
            std::min<uint64_t>(end, pos + graph_detail::kCoopCheckStride);
        for (uint64_t idx = pos; idx < chunk_end; ++idx) {
          const uint32_t v32 = out_dst[idx];
          if (v32 == u32 || (!directed && v32 < u32)) {
            continue;
          }
          const uint32_t ru = find_root_clean(u32);
          const uint32_t rv = find_root_clean(v32);
          if (ru != rv) {
            if (ru < rv) {
              parent[rv] = ru;
            } else {
              parent[ru] = rv;
            }
          }
        }
        st = guard.Step(chunk_end - pos);
        if (!st.ok()) {
          return st;
        }
        pos = chunk_end;
      }
    }

    // Upward O(V) compression (`parent[v] <= v` invariant).
    for (uint32_t v = 0; v < n; ++v) {
      if ((v & (graph_detail::kCoopCheckStride - 1u)) == 0u && v > 0u) {
        st = guard.Step(graph_detail::kCoopCheckStride);
        if (!st.ok()) {
          return st;
        }
      }
      const uint32_t p = parent[v];
      if (p != v) {
        parent[v] = parent[p];
      }
    }

    st = res.Reserve(n * sizeof(GraphWccRow), "graph_wcc");
    if (!st.ok()) {
      return st;
    }
    st = res.Flush("graph_wcc");
    if (!st.ok()) {
      return st;
    }

    std::vector<GraphWccRow> out;
    out.reserve(n);
    for (uint32_t v = 0; v < n; ++v) {
      if ((v & (graph_detail::kCoopCheckStride - 1u)) == 0u && v > 0u) {
        st = guard.Step(graph_detail::kCoopCheckStride);
        if (!st.ok()) {
          return st;
        }
      }
      out.push_back(GraphWccRow{
          .node_id = GraphNodeKey::FromView(view.ResolveNode(v)),
          .component_id = GraphNodeKey::FromView(view.ResolveNode(parent[v])),
      });
    }
    return out;
  }

  const uint64_t dsu_bytes = static_cast<uint64_t>(max_vid) *
                             (2u * sizeof(uint32_t) + 2u * sizeof(uint8_t));
  st = res.Reserve(dsu_bytes, "graph_wcc");
  if (!st.ok()) {
    return st;
  }
  st = res.Flush("graph_wcc");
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
    if (Status step_st = guard.Step(); !step_st.ok()) {
      return step_st;
    }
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

  st = res.Reserve(active_count * sizeof(GraphWccRow), "graph_wcc");
  if (!st.ok()) {
    return st;
  }
  st = res.Flush("graph_wcc");
  if (!st.ok()) {
    return st;
  }

  std::vector<GraphWccRow> out;
  out.reserve(active_count);
  for (uint32_t v = 0; v < max_vid; ++v) {
    if (Status step_st = guard.Step(); !step_st.ok()) {
      return step_st;
    }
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

  GraphOpGuard guard(ctx);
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

  BufferedGraphReservation res(ctx.memory_pool);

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
      const size_t prev_ia = ia;
      const size_t prev_ib = ib;
      const GraphVid va = sa[ia];
      const GraphVid vb = sb[ib];
      if (va == vb) {
        st = res.Reserve(sizeof(GraphNodeKey), "graph_common_neighbors");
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
      st = guard.Step(static_cast<uint64_t>((ia - prev_ia) + (ib - prev_ib)));
      if (!st.ok()) {
        return st;
      }
    }
    st = res.Flush("graph_common_neighbors");
    if (!st.ok()) {
      return st;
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
      st = res.Reserve(sizeof(GraphNodeKey), "graph_common_neighbors");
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
  st = res.Flush("graph_common_neighbors");
  if (!st.ok()) {
    return st;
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

  GraphOpGuard guard(ctx);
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
      const size_t prev_ia = ia;
      const size_t prev_ib = ib;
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
      st = guard.Step(static_cast<uint64_t>((ia - prev_ia) + (ib - prev_ib)));
      if (!st.ok()) {
        return st;
      }
    }
    while (ia < sa.size()) {
      const size_t prev_ia = ia;
      ++uni;
      (void)NextDistinctVid(sa, &ia);
      st = guard.Step(static_cast<uint64_t>(ia - prev_ia));
      if (!st.ok()) {
        return st;
      }
    }
    while (ib < sb.size()) {
      const size_t prev_ib = ib;
      ++uni;
      (void)NextDistinctVid(sb, &ib);
      st = guard.Step(static_cast<uint64_t>(ib - prev_ib));
      if (!st.ok()) {
        return st;
      }
    }
    return (uni == 0u)
               ? 0.0
               : (static_cast<double>(inter) / static_cast<double>(uni));
  }

  BufferedGraphReservation res(ctx.memory_pool);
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
  st = res.Flush("graph_jaccard");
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
