// =============================================================================
// benchmarks/micro/bench_graph_csr.cpp — Native CSR/CSC Graph & GraphRAG Bench
// =============================================================================
//
// Layer 1 Google Benchmark suite measuring RockSQL's native CSR/CSC graph index
// engine and end-to-end SQL GraphRAG stack:
//   - `BM_GraphSegmentBuild`: In-memory CSR+CSC build throughput over a 5,000-
//     node / 25,000-edge weighted directed graph.
//   - `BM_GraphBfs2HopDirectPruned` / `BM_GraphBfs2HopDirectWithPath`: Direct
//     `GraphBfs` throughput comparing `materialize_path = false` (column-pruned
//     GraphRAG fast path) vs. `true`.
//   - `BM_SqlGraphBfs2HopCsr` vs. `BM_SqlRecursiveCte2Hop`: Apples-to-apples
//     SQL 2-hop traversal latency comparing `graph_bfs` against a B-Tree-backed
//     `WITH RECURSIVE` CTE over the identical relational edge table.
//   - `BM_SqlGraphShortestPathCsr` & `BM_SqlGraphDijkstraCsr`: End-to-end SQL
//     bidirectional BFS and weighted Dijkstra latency.
//   - `BM_GraphPageRank20Iter`, `BM_GraphWcc`, `BM_GraphJaccardCleanFastPath`:
//     Whole-graph analytics and zero-allocation sorted CSR Jaccard throughput.
//   - `BM_SqlGraphDegreeBatch25K`, `BM_SqlGraphJaccardBatch5K`,
//     `BM_SqlGraphReachableBatch1K`: End-to-end SQL vectorized chunk scalar
//     scan throughput across 1K–25K rows.
//   - `BM_SqlGraphPageRankCsr` & `BM_SqlGraphWccCsr`: End-to-end SQL whole-
//     graph analytics TVF materialization latency (5,000 rows).
//   - `BM_SqlGraphBfs2HopPrepared` & `BM_SqlGraphDegreePointPrepared`:
//     Generic-plan-cached Prepared Statement latency via Extended Query API.
//   - `BM_SqlGraphRagHnswBfsBm25`: Single-snapshot ACID GraphRAG combining HNSW
//     vector KNN + `LATERAL graph_bfs` + BM25 lexical scoring.
// =============================================================================

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/base/config.hpp"
#include "common/base/index_enums.hpp"
#include "graph_index/graph_algorithms.hpp"
#include "graph_index/graph_format.hpp"
#include "graph_index/graph_node_dict.hpp"
#include "graph_index/graph_read_view.hpp"
#include "graph_index/graph_segment.hpp"
#include "graph_index/graph_types.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr int64_t kBenchNodes = 5000;
constexpr int64_t kBenchAvgDegree = 5;
constexpr int64_t kBenchEdges = kBenchNodes * kBenchAvgDegree;
constexpr int64_t kRagNodes = 1000;

constexpr std::array<std::string_view, 24> kRagVocab = {
    "graph",    "rag",      "csr",     "csc",      "traversal", "bfs",
    "dijkstra", "pagerank", "vector",  "hnsw",     "bm25",      "mvcc",
    "acid",     "snapshot", "sidecar", "columnar", "hybrid",    "retrieval",
    "ranking",  "semantic", "entity",  "relation", "knowledge", "cluster",
};

struct SyntheticEdge {
  int64_t id;
  int64_t src;
  int64_t dst;
  double weight;
};

// Generates a deterministic small-world directed graph (`kBenchNodes` vertices,
// `kBenchEdges` edges) combining local ring neighborhoods with random long-
// range shortcuts so 2-hop BFS and shortest-path benchmarks have realistic
// branching factors.
std::vector<SyntheticEdge> BuildSyntheticEdges() {
  std::vector<SyntheticEdge> edges;
  edges.reserve(static_cast<size_t>(kBenchEdges));

  std::mt19937_64 rng(0x524F434B53514C47ULL);
  std::uniform_int_distribution<int64_t> node_dist(1, kBenchNodes);
  std::uniform_real_distribution<double> w_dist(0.5, 10.0);

  int64_t eid = 1;
  for (int64_t u = 1; u <= kBenchNodes; ++u) {
    for (int64_t k = 0; k < kBenchAvgDegree; ++k) {
      int64_t v = 0;
      if (k < 2) {
        // Local ring connections ensure high connectivity and common neighbors.
        v = ((u + k) % kBenchNodes) + 1;
      } else {
        v = node_dist(rng);
      }
      edges.push_back(SyntheticEdge{
          .id = eid++,
          .src = u,
          .dst = v,
          .weight = std::round(w_dist(rng) * 100.0) / 100.0,
      });
    }
  }
  return edges;
}

std::string MakeUnitVec8(std::mt19937_64& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::array<float, 8> v{};
  float norm_sq = 0.0f;
  for (float& x : v) {
    x = dist(rng);
    norm_sq += x * x;
  }
  const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-6f));
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) {
      out.push_back(',');
    }
    fmt::format_to(std::back_inserter(out), "{:.4f}", v[i] * inv);
  }
  out.push_back(']');
  return out;
}

std::string MakeRagText(std::mt19937_64& rng, size_t words) {
  std::uniform_int_distribution<size_t> dist(0, kRagVocab.size() - 1u);
  std::string out;
  out.reserve(words * 10u);
  for (size_t i = 0; i < words; ++i) {
    if (i > 0) {
      out.push_back(' ');
    }
    out.append(kRagVocab[dist(rng)]);
  }
  return out;
}

// Lazily initialized process-shared direct CSR segment + embedded `Database`
// fixture so benchmark setup runs once and temporary data is removed on exit.
struct SharedGraphBenchFixture {
  fs::path data_dir;
  std::string init_error;
  std::vector<SyntheticEdge> edges;
  std::shared_ptr<const GraphSegment> direct_seg;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> sess;

  SharedGraphBenchFixture() {
    edges = BuildSyntheticEdges();

    // 1. Build an immutable clean CSR+CSC `GraphSegment` for engine microbenches.
    GraphSchemaConfig schema;
    schema.key_kind = GraphNodeKeyKind::INT64;
    schema.directed = true;
    schema.has_weights = true;
    schema.has_labels = false;

    GraphSegmentBuilder builder(schema);
    for (const SyntheticEdge& e : edges) {
      GraphEdgeInput in;
      in.logical_pk = std::to_string(e.id);
      in.src = GraphNodeKey::Int64(e.src);
      in.dst = GraphNodeKey::Int64(e.dst);
      in.weight = e.weight;
      in.create_ts = 1;
      if (Status st = builder.AddEdge(std::move(in)); !st.ok()) {
        init_error = std::string(st.message());
        return;
      }
    }
    auto built_seg = builder.Build();
    if (!built_seg.ok()) {
      init_error = std::string(built_seg.status().message());
      return;
    }
    direct_seg =
        std::make_shared<const GraphSegment>(std::move(built_seg).value());

    // 2. Open an embedded `Database` with BOTH a B-Tree index (for fair
    //    `WITH RECURSIVE` comparison) and a native `USING graph` CSR index,
    //    plus a 1,000-node GraphRAG table carrying HNSW + BM25 + graph edges.
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    data_dir = fs::temp_directory_path() /
               ("rocksql_bench_graph_csr_" + std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(data_dir, ec);

    DbConfig cfg;
    cfg.data_dir = data_dir.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      init_error = std::string(db_res.status().message());
      return;
    }
    db = std::move(db_res).value();
    sess = db->CreateSession();

    auto exec_checked = [&](std::string_view sql) -> bool {
      if (!init_error.empty()) {
        return false;
      }
      auto res = sess->Execute(sql);
      if (!res.ok()) {
        init_error = std::string(res.status().message());
        return false;
      }
      return true;
    };

    if (!exec_checked(
            "CREATE TABLE bench_edges ("
            "  id INT PRIMARY KEY, src BIGINT NOT NULL, dst BIGINT NOT NULL, "
            "  w FLOAT8 NOT NULL)")) {
      return;
    }

    constexpr size_t kBatch = 500;
    for (size_t off = 0; off < edges.size(); off += kBatch) {
      const size_t end = std::min(edges.size(), off + kBatch);
      std::string sql = "INSERT INTO bench_edges VALUES ";
      for (size_t i = off; i < end; ++i) {
        if (i > off) {
          sql += ',';
        }
        fmt::format_to(std::back_inserter(sql), "({},{},{},{:.2f})",
                       edges[i].id, edges[i].src, edges[i].dst,
                       edges[i].weight);
      }
      if (!exec_checked(sql)) {
        return;
      }
    }

    // Create B-Tree on `(src, dst)` for apples-to-apples `WITH RECURSIVE`
    // comparison alongside the native `USING graph` CSR index.
    if (!exec_checked("CREATE INDEX idx_bench_bt ON bench_edges (src, dst)") ||
        !exec_checked(
            "CREATE INDEX idx_bench_g ON bench_edges USING graph (src, dst) "
            "WITH (weight_col = 'w')") ||
        !exec_checked("ANALYZE bench_edges")) {
      return;
    }

    // Seed 1,000-entity GraphRAG schema (`HNSW` + `BM25` + `USING graph`).
    if (!exec_checked(
            "CREATE TABLE rag_entities ("
            "  id BIGINT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL, "
            "  emb VECTOR(8) NOT NULL)") ||
        !exec_checked("CREATE TABLE rag_edges ("
                      "  id INT PRIMARY KEY, src_id BIGINT NOT NULL, "
                      "  dst_id BIGINT NOT NULL, w FLOAT8 NOT NULL)")) {
      return;
    }

    std::mt19937_64 rag_rng(0x6772617068726167ULL);
    for (int64_t off = 1; off <= kRagNodes; off += 100) {
      const int64_t end = std::min(kRagNodes, off + 99);
      std::string sql = "INSERT INTO rag_entities VALUES ";
      for (int64_t id = off; id <= end; ++id) {
        if (id > off) {
          sql += ',';
        }
        fmt::format_to(std::back_inserter(sql), "({},'{}','{}','{}')", id,
                       MakeRagText(rag_rng, 3), MakeRagText(rag_rng, 16),
                       MakeUnitVec8(rag_rng));
      }
      if (!exec_checked(sql)) {
        return;
      }
    }

    std::uniform_int_distribution<int64_t> rag_node_dist(1, kRagNodes);
    int64_t reid = 1;
    for (int64_t off = 1; off <= kRagNodes; off += 100) {
      const int64_t end = std::min(kRagNodes, off + 99);
      std::string sql = "INSERT INTO rag_edges VALUES ";
      bool first = true;
      for (int64_t u = off; u <= end; ++u) {
        for (int k = 0; k < 4; ++k) {
          if (!first) {
            sql += ',';
          }
          first = false;
          const int64_t v =
              (k == 0) ? ((u % kRagNodes) + 1) : rag_node_dist(rag_rng);
          fmt::format_to(std::back_inserter(sql), "({},{},{},1.0)", reid++, u,
                         v);
        }
      }
      if (!exec_checked(sql)) {
        return;
      }
    }

    if (!exec_checked("CREATE INDEX idx_rag_hnsw ON rag_entities "
                      "USING hnsw (emb vector_cosine_ops) WITH (m = 12, "
                      "ef_construction = 48)") ||
        !exec_checked("CREATE INDEX idx_rag_bm25 ON rag_entities USING bm25 "
                      "(title, body)") ||
        !exec_checked("CREATE INDEX idx_rag_graph ON rag_edges USING graph "
                      "(src_id, dst_id) WITH (weight_col = 'w')") ||
        !exec_checked("ANALYZE rag_entities") ||
        !exec_checked("ANALYZE rag_edges")) {
      return;
    }

    // 3. Prepare and warm up Extended Query statements so they enter the
    //    cached generic plan path before timed measurement begins.
    auto prepare_and_warm = [&](const std::string& stmt_name,
                                std::string_view sql) -> bool {
      if (Status st = sess->Parse(stmt_name, sql, /*param_oids=*/{});
          !st.ok()) {
        init_error = std::string(st.message());
        return false;
      }
      for (int64_t w = 1; w <= 6; ++w) {
        if (Status st = sess->BindValues("", stmt_name, {Value::MakeInt8(w)});
            !st.ok()) {
          init_error = std::string(st.message());
          return false;
        }
        auto res = sess->ExecutePortal("", /*max_rows=*/0);
        if (!res.ok()) {
          init_error = std::string(res.status().message());
          return false;
        }
      }
      const auto stats = sess->GetPreparedStatementStats(stmt_name);
      if (!stats.has_value() || !stats->has_cached_generic_plan) {
        init_error = "Prepared statement \"" + stmt_name +
                     "\" failed to cache generic plan";
        return false;
      }
      return true;
    };

    if (!prepare_and_warm("graph_bfs_2hop",
                          "SELECT node_id, hop FROM graph_bfs('idx_bench_g', "
                          "$1, 2, 'out')") ||
        !prepare_and_warm("graph_deg_point",
                          "SELECT graph_degree('idx_bench_g', $1, 'out')")) {
      return;
    }
  }

  ~SharedGraphBenchFixture() {
    sess.reset();
    db.reset();
    if (!data_dir.empty()) {
      std::error_code ec;
      fs::remove_all(data_dir, ec);
    }
  }
};

SharedGraphBenchFixture& Fixture() {
  static SharedGraphBenchFixture f;
  return f;
}

bool RequireFixtureReady(SharedGraphBenchFixture& f, benchmark::State& state) {
  if (!f.init_error.empty() || f.direct_seg == nullptr || f.sess == nullptr) {
    state.SkipWithError(f.init_error.empty() ? "Graph benchmark fixture failed"
                                             : f.init_error);
    return false;
  }
  return true;
}

// -----------------------------------------------------------------------------
// 1. CSR + CSC Segment Build Throughput
// -----------------------------------------------------------------------------

void BM_GraphSegmentBuild(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  GraphSchemaConfig schema;
  schema.key_kind = GraphNodeKeyKind::INT64;
  schema.directed = true;
  schema.has_weights = true;
  schema.has_labels = false;

  for (auto _ : state) {
    GraphSegmentBuilder builder(schema);
    Status add_st = Status::Ok();
    for (const SyntheticEdge& e : f.edges) {
      GraphEdgeInput in;
      in.logical_pk = std::to_string(e.id);
      in.src = GraphNodeKey::Int64(e.src);
      in.dst = GraphNodeKey::Int64(e.dst);
      in.weight = e.weight;
      in.create_ts = 1;
      add_st = builder.AddEdge(std::move(in));
      if (!add_st.ok()) {
        break;
      }
    }
    if (!add_st.ok()) {
      state.SkipWithError(std::string(add_st.message()));
      break;
    }
    auto seg = builder.Build();
    if (!seg.ok()) {
      state.SkipWithError(std::string(seg.status().message()));
      break;
    }
    benchmark::DoNotOptimize(seg);
  }
  state.SetItemsProcessed(state.iterations() * kBenchEdges);
}
BENCHMARK(BM_GraphSegmentBuild)->Unit(benchmark::kMillisecond);

// -----------------------------------------------------------------------------
// 2. Direct Engine 2-Hop BFS (Path-Pruned vs. Materialized Path)
// -----------------------------------------------------------------------------

void BM_GraphBfs2HopDirectPruned(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  GraphReadView view(f.direct_seg, nullptr, nullptr, nullptr, 1);
  GraphExecContext gctx;
  gctx.materialize_path = false;

  int64_t seed = 1;
  for (auto _ : state) {
    auto res = GraphBfs(view, GraphNodeKeyView::Int64(seed), 2,
                        GraphDirection::OUT, std::nullopt, gctx);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    seed = (seed % kBenchNodes) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_GraphBfs2HopDirectPruned)->Unit(benchmark::kMicrosecond);

void BM_GraphBfs2HopDirectWithPath(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  GraphReadView view(f.direct_seg, nullptr, nullptr, nullptr, 1);
  GraphExecContext gctx;
  gctx.materialize_path = true;

  int64_t seed = 1;
  for (auto _ : state) {
    auto res = GraphBfs(view, GraphNodeKeyView::Int64(seed), 2,
                        GraphDirection::OUT, std::nullopt, gctx);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    seed = (seed % kBenchNodes) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_GraphBfs2HopDirectWithPath)->Unit(benchmark::kMicrosecond);

// -----------------------------------------------------------------------------
// 3. SQL 2-Hop Traversal: Native CSR `graph_bfs` vs. `WITH RECURSIVE` CTE
// -----------------------------------------------------------------------------

void BM_SqlGraphBfs2HopCsr(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  int64_t seed = 1;
  for (auto _ : state) {
    const std::string sql = fmt::format(
        "SELECT node_id, hop FROM graph_bfs('idx_bench_g', {}, 2, 'out')",
        seed);
    auto res = f.sess->Execute(sql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    seed = (seed % kBenchNodes) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGraphBfs2HopCsr)->Unit(benchmark::kMicrosecond);

void BM_SqlRecursiveCte2Hop(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  int64_t seed = 1;
  for (auto _ : state) {
    const std::string sql = fmt::format(
        "WITH RECURSIVE walk(node_id, hop) AS ("
        "  SELECT {}::bigint, 0 "
        "  UNION "
        "  SELECT e.dst, w.hop + 1 "
        "  FROM walk w JOIN bench_edges e ON e.src = w.node_id "
        "  WHERE w.hop < 2"
        ") SELECT node_id, MIN(hop) FROM walk GROUP BY node_id",
        seed);
    auto res = f.sess->Execute(sql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    seed = (seed % kBenchNodes) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlRecursiveCte2Hop)->Unit(benchmark::kMicrosecond);

// -----------------------------------------------------------------------------
// 4. SQL Shortest Path & Weighted Dijkstra
// -----------------------------------------------------------------------------

void BM_SqlGraphShortestPathCsr(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  int64_t seed = 1;
  for (auto _ : state) {
    const int64_t dst = ((seed + 250) % kBenchNodes) + 1;
    const std::string sql = fmt::format(
        "SELECT step, node_id FROM graph_shortest_path('idx_bench_g', {}, {}, "
        "6, 'out')",
        seed, dst);
    auto res = f.sess->Execute(sql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    seed = (seed % kBenchNodes) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGraphShortestPathCsr)->Unit(benchmark::kMicrosecond);

void BM_SqlGraphDijkstraCsr(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  int64_t seed = 1;
  for (auto _ : state) {
    const int64_t dst = ((seed + 250) % kBenchNodes) + 1;
    const std::string sql = fmt::format(
        "SELECT step, node_id, cum_weight FROM graph_dijkstra('idx_bench_g', "
        "{}, {}, NULL, 'out')",
        seed, dst);
    auto res = f.sess->Execute(sql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    seed = (seed % kBenchNodes) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGraphDijkstraCsr)->Unit(benchmark::kMicrosecond);

// -----------------------------------------------------------------------------
// 5. Whole-Graph Analytics (PageRank, WCC) & Zero-Alloc Jaccard Fast Path
// -----------------------------------------------------------------------------

void BM_GraphPageRank20Iter(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  GraphReadView view(f.direct_seg, nullptr, nullptr, nullptr, 1);
  GraphExecContext gctx;

  for (auto _ : state) {
    auto res = GraphPageRank(view, 0.85, 20, 1e-6, /*weighted=*/false, gctx);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * kBenchEdges);
}
BENCHMARK(BM_GraphPageRank20Iter)->Unit(benchmark::kMillisecond);

void BM_GraphWcc(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  GraphReadView view(f.direct_seg, nullptr, nullptr, nullptr, 1);
  GraphExecContext gctx;

  for (auto _ : state) {
    auto res = GraphWcc(view, gctx);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * kBenchEdges);
}
BENCHMARK(BM_GraphWcc)->Unit(benchmark::kMillisecond);

void BM_GraphJaccardCleanFastPath(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  GraphReadView view(f.direct_seg, nullptr, nullptr, nullptr, 1);
  GraphExecContext gctx;

  int64_t a = 1;
  for (auto _ : state) {
    const int64_t b = (a % kBenchNodes) + 1;
    auto res = GraphJaccard(view, GraphNodeKeyView::Int64(a),
                            GraphNodeKeyView::Int64(b), GraphDirection::OUT,
                            std::nullopt, gctx);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    a = b;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_GraphJaccardCleanFastPath)->Unit(benchmark::kNanosecond);

// -----------------------------------------------------------------------------
// 6. Single-Snapshot ACID GraphRAG: HNSW + LATERAL graph_bfs + BM25
// -----------------------------------------------------------------------------

void BM_SqlGraphRagHnswBfsBm25(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  constexpr std::string_view kSql =
      "WITH seeds AS ("
      "  SELECT id FROM rag_entities "
      "  ORDER BY emb <=> '[1,0,0,0,0,0,0,0]'::vector LIMIT 3"
      ") "
      "SELECT s.id, g.node_id, g.hop, "
      "       bm25_score(e.title, e.body, 'graph rag csr') AS lex "
      "FROM seeds s, "
      "     LATERAL graph_bfs('idx_rag_graph', s.id, 2, 'out') AS g "
      "JOIN rag_entities e ON e.id = g.node_id "
      "WHERE g.hop > 0 "
      "ORDER BY g.hop, lex DESC LIMIT 10";

  for (auto _ : state) {
    auto res = f.sess->Execute(kSql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGraphRagHnswBfsBm25)->Unit(benchmark::kMicrosecond);

// -----------------------------------------------------------------------------
// 7. Vectorized SQL Batch Scalar Scans (`graph_degree`, `graph_jaccard`,
//    `graph_reachable`)
// -----------------------------------------------------------------------------

void BM_SqlGraphDegreeBatch25K(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  constexpr std::string_view kSql =
      "SELECT SUM(graph_degree('idx_bench_g', src, 'out')) FROM bench_edges";

  for (auto _ : state) {
    auto res = f.sess->Execute(kSql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * kBenchEdges);
}
BENCHMARK(BM_SqlGraphDegreeBatch25K)->Unit(benchmark::kMillisecond);

void BM_SqlGraphJaccardBatch5K(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  constexpr std::string_view kSql =
      "SELECT SUM(graph_jaccard('idx_bench_g', src, dst, 'out')) "
      "FROM bench_edges WHERE id <= 5000";

  for (auto _ : state) {
    auto res = f.sess->Execute(kSql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * kBenchNodes);
}
BENCHMARK(BM_SqlGraphJaccardBatch5K)->Unit(benchmark::kMillisecond);

void BM_SqlGraphReachableBatch1K(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM bench_edges "
      "WHERE id <= 1000 AND graph_reachable('idx_bench_g', src, dst, 2, 'out')";

  for (auto _ : state) {
    auto res = f.sess->Execute(kSql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * 1000);
}
BENCHMARK(BM_SqlGraphReachableBatch1K)->Unit(benchmark::kMillisecond);

// -----------------------------------------------------------------------------
// 8. End-to-End SQL Analytics TVF Materialization (5,000 Output Rows)
// -----------------------------------------------------------------------------

void BM_SqlGraphPageRankCsr(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  constexpr std::string_view kSql =
      "SELECT COUNT(*), SUM(score) FROM graph_pagerank('idx_bench_g', 0.85, "
      "20, 1e-6, false)";

  for (auto _ : state) {
    auto res = f.sess->Execute(kSql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * kBenchNodes);
}
BENCHMARK(BM_SqlGraphPageRankCsr)->Unit(benchmark::kMillisecond);

void BM_SqlGraphWccCsr(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  constexpr std::string_view kSql =
      "SELECT COUNT(*), MIN(component_id) FROM graph_wcc('idx_bench_g')";

  for (auto _ : state) {
    auto res = f.sess->Execute(kSql);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * kBenchNodes);
}
BENCHMARK(BM_SqlGraphWccCsr)->Unit(benchmark::kMillisecond);

// -----------------------------------------------------------------------------
// 9. Prepared Statement Generic-Plan Latency (`graph_bfs` & `graph_degree`)
// -----------------------------------------------------------------------------

void BM_SqlGraphBfs2HopPrepared(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  int64_t seed = 1;
  for (auto _ : state) {
    if (Status st =
            f.sess->BindValues("", "graph_bfs_2hop", {Value::MakeInt8(seed)});
        !st.ok()) {
      state.SkipWithError(std::string(st.message()));
      break;
    }
    auto res = f.sess->ExecutePortal("", /*max_rows=*/0);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    seed = (seed % kBenchNodes) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGraphBfs2HopPrepared)->Unit(benchmark::kMicrosecond);

void BM_SqlGraphDegreePointPrepared(benchmark::State& state) {
  auto& f = Fixture();
  if (!RequireFixtureReady(f, state)) {
    return;
  }
  int64_t seed = 1;
  for (auto _ : state) {
    if (Status st =
            f.sess->BindValues("", "graph_deg_point", {Value::MakeInt8(seed)});
        !st.ok()) {
      state.SkipWithError(std::string(st.message()));
      break;
    }
    auto res = f.sess->ExecutePortal("", /*max_rows=*/0);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
    seed = (seed % kBenchNodes) + 1;
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlGraphDegreePointPrepared)->Unit(benchmark::kMicrosecond);

// -----------------------------------------------------------------------------
// 10. Multi-Core Whole-Graph Analytics Scaling (50K Nodes / 500K Edges)
// -----------------------------------------------------------------------------

constexpr int64_t kLargeNodes = 50'000;
constexpr int64_t kLargeAvgDegree = 10;
constexpr int64_t kLargeEdges = kLargeNodes * kLargeAvgDegree;

struct LargeGraphBenchFixture {
  std::string init_error;
  std::shared_ptr<const GraphSegment> seg;
  std::unique_ptr<CooperativeScheduler> sched;

  LargeGraphBenchFixture() {
    GraphSchemaConfig schema;
    schema.key_kind = GraphNodeKeyKind::INT64;
    schema.directed = true;
    schema.has_weights = true;
    schema.has_labels = false;

    GraphSegmentBuilder builder(schema);
    std::mt19937_64 rng(0x4C415247454752ULL);
    std::uniform_int_distribution<int64_t> vdist(1, kLargeNodes);
    std::uniform_real_distribution<double> wdist(0.5, 10.0);

    int64_t eid = 1;
    for (int64_t u = 1; u <= kLargeNodes; ++u) {
      for (int64_t k = 0; k < kLargeAvgDegree; ++k) {
        const int64_t v = (k < 2) ? (((u + k) % kLargeNodes) + 1) : vdist(rng);
        GraphEdgeInput in;
        in.logical_pk = std::to_string(eid++);
        in.src = GraphNodeKey::Int64(u);
        in.dst = GraphNodeKey::Int64(v);
        in.weight = wdist(rng);
        in.create_ts = 1;
        if (Status st = builder.AddEdge(std::move(in)); !st.ok()) {
          init_error = std::string(st.message());
          return;
        }
      }
    }

    auto built =
        builder.Build(GraphSegmentBuildOptions{.freeze_create_ts_at = 1u});
    if (!built.ok()) {
      init_error = std::string(built.status().message());
      return;
    }
    seg = std::make_shared<const GraphSegment>(std::move(built).value());

    // Persist the 50K/500K Format v2 segment once for cold-reload benchmarks.
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    seg_tmp_dir = fs::temp_directory_path() /
                  fmt::format("rocksql_bench_graph_v2_load_500k_{}", nonce);
    std::error_code ec;
    fs::remove_all(seg_tmp_dir, ec);
    ec.clear();
    fs::create_directories(seg_tmp_dir, ec);
    if (ec) {
      init_error = "create_directories failed: " + ec.message();
      return;
    }
    seg_path = graph_format::SegmentFilePath(seg_tmp_dir, 1);
    if (Status st = graph_format::SaveSegmentToFile(seg_path, *seg, 1, 1);
        !st.ok()) {
      init_error = std::string(st.message());
      return;
    }
    disk_bytes = fs::file_size(seg_path, ec);
    if (ec) {
      init_error = "file_size failed: " + ec.message();
      return;
    }

    CooperativeSchedulerConfig scfg;
    scfg.compute_cores = 14;
    scfg.olap_max_cores = 7;
    scfg.interactive_max_cores = 11;
    scfg.lazy_start = false;
    sched = std::make_unique<CooperativeScheduler>(scfg);
  }

  ~LargeGraphBenchFixture() {
    if (sched != nullptr) {
      sched->Stop();
    }
    if (!seg_tmp_dir.empty()) {
      std::error_code ec;
      fs::remove_all(seg_tmp_dir, ec);
    }
  }

  fs::path seg_tmp_dir;
  fs::path seg_path;
  uint64_t disk_bytes = 0;
};

LargeGraphBenchFixture& LargeFixture() {
  static LargeGraphBenchFixture f;
  return f;
}

void RunLargePageRankBench(benchmark::State& state, uint32_t workers) {
  auto& f = LargeFixture();
  if (!f.init_error.empty() || f.seg == nullptr || f.sched == nullptr) {
    state.SkipWithError(f.init_error.empty() ? "LargeGraphBenchFixture failed"
                                             : f.init_error);
    return;
  }

  GraphReadView view(f.seg, nullptr, nullptr, nullptr, 1);
  GraphExecContext gctx;
  gctx.scheduler = (workers > 1u) ? f.sched.get() : nullptr;
  gctx.max_parallel_workers = workers;

  for (auto _ : state) {
    auto res = GraphPageRank(view, 0.85, 20, 1e-6, /*weighted=*/false, gctx);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * kLargeEdges);
}

void RunLargeWccBench(benchmark::State& state, uint32_t workers) {
  auto& f = LargeFixture();
  if (!f.init_error.empty() || f.seg == nullptr || f.sched == nullptr) {
    state.SkipWithError(f.init_error.empty() ? "LargeGraphBenchFixture failed"
                                             : f.init_error);
    return;
  }

  GraphReadView view(f.seg, nullptr, nullptr, nullptr, 1);
  GraphExecContext gctx;
  gctx.scheduler = (workers > 1u) ? f.sched.get() : nullptr;
  gctx.max_parallel_workers = workers;

  for (auto _ : state) {
    auto res = GraphWcc(view, gctx);
    if (!res.ok()) {
      state.SkipWithError(std::string(res.status().message()));
      break;
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations() * kLargeEdges);
}

void BM_GraphPageRank500K_1T(benchmark::State& state) {
  RunLargePageRankBench(state, 1u);
}
BENCHMARK(BM_GraphPageRank500K_1T)
    ->Unit(benchmark::kMillisecond)
    ->UseRealTime();

void BM_GraphPageRank500K_4T(benchmark::State& state) {
  RunLargePageRankBench(state, 4u);
}
BENCHMARK(BM_GraphPageRank500K_4T)
    ->Unit(benchmark::kMillisecond)
    ->UseRealTime();

void BM_GraphPageRank500K_7T(benchmark::State& state) {
  RunLargePageRankBench(state, 7u);
}
BENCHMARK(BM_GraphPageRank500K_7T)
    ->Unit(benchmark::kMillisecond)
    ->UseRealTime();

void BM_GraphWcc500K_1T(benchmark::State& state) {
  RunLargeWccBench(state, 1u);
}
BENCHMARK(BM_GraphWcc500K_1T)->Unit(benchmark::kMillisecond)->UseRealTime();

void BM_GraphWcc500K_4T(benchmark::State& state) {
  RunLargeWccBench(state, 4u);
}
BENCHMARK(BM_GraphWcc500K_4T)->Unit(benchmark::kMillisecond)->UseRealTime();

void BM_GraphWcc500K_7T(benchmark::State& state) {
  RunLargeWccBench(state, 7u);
}
BENCHMARK(BM_GraphWcc500K_7T)->Unit(benchmark::kMillisecond)->UseRealTime();

// -----------------------------------------------------------------------------
// 11. Format v2 Cold-Reload & Zero-Hash NodeDict Lookup Density (50K / 500K)
// -----------------------------------------------------------------------------

void BM_GraphSegmentLoad500K(benchmark::State& state) {
  auto& f = LargeFixture();
  if (!f.init_error.empty() || f.seg == nullptr || f.seg_path.empty()) {
    state.SkipWithError(f.init_error.empty() ? "LargeGraphBenchFixture failed"
                                             : f.init_error);
    return;
  }

  for (auto _ : state) {
    auto loaded = graph_format::LoadSegmentFromFile(f.seg_path);
    if (!loaded.ok()) {
      state.SkipWithError(std::string(loaded.status().message()));
      break;
    }
    benchmark::DoNotOptimize(loaded);
  }

  const double ram_bytes = static_cast<double>(f.seg->EstimatedMemoryBytes());
  const double disk_bytes = static_cast<double>(f.disk_bytes);
  state.counters["ram_MB"] = ram_bytes / (1024.0 * 1024.0);
  state.counters["disk_MB"] = disk_bytes / (1024.0 * 1024.0);
  state.counters["ram_B_per_edge"] =
      ram_bytes / static_cast<double>(kLargeEdges);
  state.counters["disk_B_per_edge"] =
      disk_bytes / static_cast<double>(kLargeEdges);
  state.SetItemsProcessed(state.iterations() * kLargeEdges);
}
BENCHMARK(BM_GraphSegmentLoad500K)
    ->Unit(benchmark::kMillisecond)
    ->UseRealTime();

void BM_GraphNodeDictFind50K_Int64(benchmark::State& state) {
  auto& f = LargeFixture();
  if (!f.init_error.empty() || f.seg == nullptr) {
    state.SkipWithError(f.init_error.empty() ? "LargeGraphBenchFixture failed"
                                             : f.init_error);
    return;
  }
  const GraphNodeDict& dict = f.seg->node_dict();
  std::mt19937_64 rng(0x444943543634ULL);
  std::uniform_int_distribution<int64_t> dist(1, kLargeNodes);
  std::vector<int64_t> probes(4096);
  for (int64_t& p : probes) {
    p = dist(rng);
  }

  size_t idx = 0;
  for (auto _ : state) {
    auto res = dict.Find(GraphNodeKeyView::Int64(probes[idx & 4095u]));
    benchmark::DoNotOptimize(res);
    ++idx;
  }
  state.counters["dict_KB"] =
      static_cast<double>(dict.EstimatedMemoryBytes()) / 1024.0;
  state.counters["B_per_node"] =
      static_cast<double>(dict.EstimatedMemoryBytes()) /
      static_cast<double>(dict.size());
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_GraphNodeDictFind50K_Int64)->Unit(benchmark::kNanosecond);

void BM_GraphNodeDictFind50K_Uuid(benchmark::State& state) {
  std::vector<PgUuid> uuids;
  uuids.reserve(static_cast<size_t>(kLargeNodes));
  for (uint32_t i = 0; i < static_cast<uint32_t>(kLargeNodes); ++i) {
    PgUuid u{};
    u.bytes[0] = static_cast<uint8_t>((i >> 16) & 0xFFu);
    u.bytes[1] = static_cast<uint8_t>((i >> 8) & 0xFFu);
    u.bytes[2] = static_cast<uint8_t>(i & 0xFFu);
    u.bytes[15] = static_cast<uint8_t>((i * 31u) & 0xFFu);
    uuids.push_back(u);
  }
  auto dict_res = GraphNodeDict::FromImmutableUuid(uuids);
  if (!dict_res.ok()) {
    state.SkipWithError(std::string(dict_res.status().message()));
    return;
  }
  const GraphNodeDict dict = std::move(dict_res).value();

  std::mt19937_64 rng(0x444943545555ULL);
  std::uniform_int_distribution<size_t> dist(0, uuids.size() - 1u);
  std::vector<PgUuid> probes(4096);
  for (PgUuid& p : probes) {
    p = uuids[dist(rng)];
  }

  size_t idx = 0;
  for (auto _ : state) {
    auto res = dict.Find(GraphNodeKeyView::Uuid(probes[idx & 4095u]));
    benchmark::DoNotOptimize(res);
    ++idx;
  }
  state.counters["dict_KB"] =
      static_cast<double>(dict.EstimatedMemoryBytes()) / 1024.0;
  state.counters["B_per_node"] =
      static_cast<double>(dict.EstimatedMemoryBytes()) /
      static_cast<double>(dict.size());
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_GraphNodeDictFind50K_Uuid)->Unit(benchmark::kNanosecond);

void BM_GraphNodeDictFind50K_Text(benchmark::State& state) {
  std::vector<GraphNodeKey> keys;
  keys.reserve(static_cast<size_t>(kLargeNodes));
  std::vector<std::string> raw_keys;
  raw_keys.reserve(static_cast<size_t>(kLargeNodes));
  for (int64_t i = 0; i < kLargeNodes; ++i) {
    raw_keys.push_back(fmt::format("entity_{:08d}", i));
    keys.push_back(GraphNodeKey::Text(raw_keys.back()));
  }
  auto dict_res =
      GraphNodeDict::BuildImmutableSorted(GraphNodeKeyKind::TEXT, keys);
  if (!dict_res.ok()) {
    state.SkipWithError(std::string(dict_res.status().message()));
    return;
  }
  const GraphNodeDict dict = std::move(dict_res).value();

  std::mt19937_64 rng(0x444943545458ULL);
  std::uniform_int_distribution<size_t> dist(0, raw_keys.size() - 1u);
  std::vector<std::string_view> probes(4096);
  for (std::string_view& p : probes) {
    p = raw_keys[dist(rng)];
  }

  size_t idx = 0;
  for (auto _ : state) {
    auto res = dict.Find(GraphNodeKeyView::Text(probes[idx & 4095u]));
    benchmark::DoNotOptimize(res);
    ++idx;
  }
  state.counters["dict_KB"] =
      static_cast<double>(dict.EstimatedMemoryBytes()) / 1024.0;
  state.counters["B_per_node"] =
      static_cast<double>(dict.EstimatedMemoryBytes()) /
      static_cast<double>(dict.size());
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_GraphNodeDictFind50K_Text)->Unit(benchmark::kNanosecond);

}  // namespace
}  // namespace rocksql
