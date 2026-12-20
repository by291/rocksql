// =============================================================================
// ddl/ddl_executor.cpp — Standalone Transactional DDL Execution
// =============================================================================
//
// Executes all transactional SQL DDL statements (`CREATE/DROP TABLE`,
// `CREATE/DROP INDEX`, `CREATE/ALTER/DROP SCHEMA`, `CREATE/ALTER/DROP VIEW`,
// `CREATE/DROP TYPE`, `CREATE/ALTER/DROP SEQUENCE`, `CREATE/DROP STATISTICS`,
// `CREATE TABLE AS`, `TRUNCATE`, and `ALTER TABLE`) strictly through narrow
// `ddl::DdlContext` handles — zero `#include "server/..."` and zero wire
// protocol dependencies.
// =============================================================================

#include "ddl/ddl_executor.hpp"

#include <fmt/format.h>
#include "common/obs/logging.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "ddl/alter_table_executor.hpp"
#include "ddl/ddl_partition_executor.hpp"
#include "ddl/index_backfill.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/ast.hpp"
#include "plan/physical_plan.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "storage/key_codec.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/vector_index_manager.hpp"

namespace rocksql::ddl {
namespace {

// Compiles and executes the bound `INSERT ... SELECT` driving `CREATE TABLE AS`
// strictly inside `ctx.txn`, promoting statement writes on success or rolling
// back statement writes on error.
Result<uint64_t> ExecuteCtasInsertInTxn(const BoundInsert& ins,
                                        const DdlContext& ctx) {
  OptimizerContext opt_ctx;
  opt_ctx.catalog = ctx.catalog_view();
  opt_ctx.snapshot_read_ts = ctx.txn->read_ts();
  if (ctx.optimizer_config != nullptr) {
    opt_ctx.config = *ctx.optimizer_config;
  }

  auto logical_res = Planner::CreateLogicalPlan(ins);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> optimized =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value(), opt_ctx);

  auto physical_res = Planner::CreatePhysicalPlan(*optimized, opt_ctx);
  if (!physical_res.ok()) {
    return physical_res.status();
  }

  ExecContext run_ctx = BuildDdlExecContext(ctx, /*allow_parallel=*/true,
                                            ctx.txn->start_pg_usecs());

  auto exec_res = PipelineBuilder::BuildExecutor(
      *physical_res.value(), ctx.txn, ctx.services.catalog,
      /*collect_telemetry=*/false, &run_ctx, /*discard_results=*/false);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

  if (Status st = exec->Execute(); !st.ok()) {
    ctx.txn->RollbackStatement();
    return st;
  }

  if (Status st = ctx.txn->CommitStatement(); !st.ok()) {
    ctx.txn->RollbackStatement();
    return st;
  }

  return exec->rows_affected();
}

// Executes the shared online non-blocking `CREATE INDEX ... USING hnsw | bm25 |
// trigram` lifecycle:
//   1. Rejects explicit transaction blocks (`25001 ACTIVE_SQL_TRANSACTION`) so
//      concurrent OLTP DML proceeds freely under `SHARE_UPDATE_EXCLUSIVE`.
//   2. Short-circuits `IF NOT EXISTS` / duplicate relation names BEFORE
//      allocating a sidecar artifact ID or scanning the table.
//   3. Subscribes to `ChangeStream` strictly BEFORE opening the read-only
//      `REPEATABLE_READ` snapshot transaction (Dekker fence) and prebuilds the
//      sidecar artifact directory via `prebuild_fn`.
//   4. Registers the index in `Catalog` within `ctx.txn` and attaches
//      `prebuilt_sidecar_backfill` for post-commit activation by
//      `SidecarCoordinator::ActivatePrebuiltBackfill`.
struct OnlineSidecarCreateOutcome {
  bool skipped_if_not_exists = false;
  uint64_t artifact_id = 0;
  std::optional<PrebuiltSidecarBackfill> prebuilt;
};

template <typename PrebuildFn>
Result<OnlineSidecarCreateOutcome> ExecuteOnlineSidecarCreateIndex(
    SidecarKind kind, std::string_view am_name, CreateIndexRequest* req,
    const DdlContext& ctx, const CatalogView& cat_view, bool has_manager,
    PrebuildFn&& prebuild_fn) {
  if (ctx.in_explicit_txn) {
    return Status::Errorf(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "CREATE INDEX USING {} cannot run inside a transaction block", am_name);
  }

  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;

  auto tbl_res = cat_view.ResolveTable(req->schema_name, req->table_name);
  if (!tbl_res.ok()) {
    return tbl_res.status();
  }
  const std::shared_ptr<const TableCatalogEntry>& table = tbl_res.value();

  // Short-circuit `IF NOT EXISTS` or duplicate relation name BEFORE allocating
  // a sidecar artifact ID or scanning the table.
  if (auto existing_idx = catalog->GetIndex(req->schema_name, req->index_name,
                                            CatalogReadContext{txn});
      existing_idx.ok()) {
    if (req->if_not_exists) {
      return OnlineSidecarCreateOutcome{.skipped_if_not_exists = true};
    }
    return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                          "relation \"{}\" already exists", req->index_name);
  }

  auto aid_res = catalog->AllocateSidecarArtifactId();
  if (!aid_res.ok()) {
    return aid_res.status();
  }
  const uint64_t artifact_id = aid_res.value();
  req->sidecar_artifact_id = artifact_id;

  std::optional<PrebuiltSidecarBackfill> prebuilt_out;
  if (has_manager && ctx.txn_mgr != nullptr) {
    ChangeStream* cs = ctx.txn_mgr->change_stream();
    ChangeStream::Subscription pre_sub = (cs != nullptr)
                                             ? cs->Subscribe({table->table_id})
                                             : ChangeStream::Subscription{};

    // Pin `backfill_read_ts` strictly AFTER subscribing to `ChangeStream`
    // (Dekker fence) using a read-only transaction so MVCC GC retains snapshot
    // history across the online sidecar build.
    auto backfill_txn = ctx.txn_mgr->Begin(IsolationLevel::REPEATABLE_READ,
                                           AccessMode::READ_ONLY);
    if (backfill_txn == nullptr) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "CREATE INDEX USING {} failed to open snapshot "
                            "transaction",
                            am_name);
    }
    struct BackfillTxnGuard {
      TxnManager* mgr = nullptr;
      std::unique_ptr<Transaction> t;
      void CloseNow() noexcept {
        if (mgr != nullptr && t != nullptr) {
          mgr->Abort(t.get());
          t.reset();
        }
      }
      ~BackfillTxnGuard() noexcept { CloseNow(); }
    } backfill_guard{ctx.txn_mgr, std::move(backfill_txn)};

    const uint64_t backfill_read_ts = backfill_guard.t->read_ts();

    IndexCatalogEntry prebuild_entry(
        /*iid=*/0, table->table_id, table->schema_name, req->index_name,
        /*unique=*/false, req->key_columns, /*created_ts=*/0,
        /*constraint=*/false, req->access_method, artifact_id, req->am_spec);

    auto cancel_check = [&ctx]() -> Status {
      return (ctx.services.activity != nullptr)
                 ? ctx.services.activity->CheckCancelled()
                 : Status::Ok();
    };

    Result<std::string> staging_dir_res =
        prebuild_fn(table, prebuild_entry, backfill_read_ts, cancel_check);
    if (!staging_dir_res.ok()) {
      return staging_dir_res.status();
    }
    backfill_guard.CloseNow();

    PrebuiltSidecarBackfill pb;
    pb.kind = kind;
    pb.table_id = table->table_id;
    pb.new_replica_id = artifact_id;
    pb.backfill_read_ts = backfill_read_ts;
    pb.staging_dir = std::move(staging_dir_res).value();
    pb.pre_backfill_sub = std::move(pre_sub);
    pb.cleanup_on_destroy = true;
    prebuilt_out = std::move(pb);
  }

  auto idx_res = catalog->CreateIndexInTxn(*req, txn, ctx.services.activity);
  if (!idx_res.ok()) {
    return idx_res.status();
  }
  if (prebuilt_out.has_value()) {
    prebuilt_out->index_id = idx_res.value().index_id;
  }

  return OnlineSidecarCreateOutcome{
      .skipped_if_not_exists = false,
      .artifact_id = artifact_id,
      .prebuilt = std::move(prebuilt_out),
  };
}

}  // namespace

PrebuiltSidecarBackfill::~PrebuiltSidecarBackfill() noexcept {
  if (cleanup_on_destroy) {
    CleanupStagingDirNow();
  }
}

PrebuiltSidecarBackfill::PrebuiltSidecarBackfill(
    PrebuiltSidecarBackfill&& other) noexcept
    : kind(other.kind),
      table_id(std::exchange(other.table_id, 0)),
      index_id(std::exchange(other.index_id, 0)),
      new_replica_id(std::exchange(other.new_replica_id, 0)),
      old_replica_id(std::exchange(other.old_replica_id, 0)),
      backfill_read_ts(std::exchange(other.backfill_read_ts, 0)),
      staging_dir(std::move(other.staging_dir)),
      pre_backfill_sub(std::move(other.pre_backfill_sub)),
      cleanup_on_destroy(std::exchange(other.cleanup_on_destroy, false)) {}

PrebuiltSidecarBackfill& PrebuiltSidecarBackfill::operator=(
    PrebuiltSidecarBackfill&& other) noexcept {
  if (this != &other) {
    if (cleanup_on_destroy) {
      CleanupStagingDirNow();
    }
    kind = other.kind;
    table_id = std::exchange(other.table_id, 0);
    index_id = std::exchange(other.index_id, 0);
    new_replica_id = std::exchange(other.new_replica_id, 0);
    old_replica_id = std::exchange(other.old_replica_id, 0);
    backfill_read_ts = std::exchange(other.backfill_read_ts, 0);
    staging_dir = std::move(other.staging_dir);
    pre_backfill_sub = std::move(other.pre_backfill_sub);
    cleanup_on_destroy = std::exchange(other.cleanup_on_destroy, false);
  }
  return *this;
}

void PrebuiltSidecarBackfill::CleanupStagingDirNow() noexcept {
  cleanup_on_destroy = false;
  if (staging_dir.empty()) {
    return;
  }

  std::error_code ec;
  std::filesystem::remove_all(staging_dir, ec);
  if (ec) {
    try {
      if (kind == SidecarKind::COLUMNAR_REPLICA) {
        RSQL_LOG(COLUMNAR, WARN, "sidecar_staging_cleanup_failed",
                 KV("sidecar", SidecarKindName(kind)), KV("table_id", table_id),
                 KV("artifact_id", new_replica_id), KV("dir", staging_dir),
                 KV("msg", ec.message()));
      } else {
        RSQL_LOG(OPS, WARN, "sidecar_staging_cleanup_failed",
                 KV("sidecar", SidecarKindName(kind)), KV("table_id", table_id),
                 KV("artifact_id", new_replica_id), KV("dir", staging_dir),
                 KV("msg", ec.message()));
      }
    } catch (...) {}
  }
}

Result<DdlResult> ExecuteDdlStatement(const ast::Statement& stmt,
                                      const DdlContext& ctx) {
  if (ctx.services.catalog == nullptr || ctx.txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ddl::ExecuteDdlStatement called without catalog or transaction");
  }

  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const CatalogView cat_view = ctx.catalog_view();
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t txn_id = txn->txn_id();

  auto elapsed_ms = [&t0]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  auto join_names = [](const auto& items, auto get_name) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
      if (i > 0) {
        out.push_back(',');
      }
      out.append(get_name(items[i]));
    }
    return out;
  };

  // ---------------------------------------------------------------------------
  // `CREATE TABLE [IF NOT EXISTS] [schema.]table_name (...)`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_TABLE) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create =
        static_cast<const BoundCreateTable&>(*bound_res.value());
    if (create.request.parent_table_id != 0) {
      auto part_res = ExecuteCreatePartitionChildInTxn(create.request, ctx);
      if (!part_res.ok()) {
        return part_res.status();
      }
      RSQL_LOG(AUDIT, INFO, "ddl_create_partition", KV("conn_id", ctx.conn_id),
               KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
               KV("schema", create.request.schema_name),
               KV("table", create.request.table_name),
               KV("parent_id", create.request.parent_table_id),
               KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      return part_res;
    }

    auto tbl_res = catalog->CreateTableInTxn(create.request, txn);
    if (!tbl_res.ok()) {
      return tbl_res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_create_table", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", create.request.schema_name),
             KV("table", create.request.table_name),
             KV("cols", create.request.columns.size()),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "CREATE TABLE"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE [UNIQUE] INDEX [IF NOT EXISTS] idx ON tbl (...)`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_INDEX) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    auto& create_idx = static_cast<BoundCreateIndex&>(*bound_res.value());

    // Cascading `CREATE INDEX ON partitioned_parent`: stage a zero-storage
    // logical template on the parent and create+backfill linked child indexes
    // across all existing partitions atomically.
    if (auto target_tbl_res = cat_view.ResolveTable(
            create_idx.request.schema_name, create_idx.request.table_name);
        target_tbl_res.ok() && target_tbl_res.value() != nullptr &&
        target_tbl_res.value()->IsPartitionedParent()) {
      auto part_idx_res = ExecuteCreateIndexOnPartitionedParentInTxn(
          create_idx.request, *target_tbl_res.value(), ctx);
      if (!part_idx_res.ok()) {
        return part_idx_res.status();
      }
      RSQL_LOG(AUDIT, INFO, "ddl_create_partitioned_index",
               KV("conn_id", ctx.conn_id), KV("txn_id", txn_id),
               KV("in_txn", ctx.in_explicit_txn),
               KV("schema", create_idx.request.schema_name),
               KV("index", create_idx.request.index_name),
               KV("table", create_idx.request.table_name),
               KV("unique", create_idx.request.is_unique),
               KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      return part_idx_res;
    }

    // Online non-blocking `CREATE INDEX ... USING hnsw | bm25 | trigram`
    // lifecycle (autocommit only under `SHARE_UPDATE_EXCLUSIVE`).
    if (create_idx.request.access_method == IndexAccessMethod::HNSW) {
      auto online_res = ExecuteOnlineSidecarCreateIndex(
          SidecarKind::VECTOR_INDEX, "hnsw", &create_idx.request, ctx, cat_view,
          ctx.services.vector_index_manager != nullptr,
          [&](const std::shared_ptr<const TableCatalogEntry>& table,
              const IndexCatalogEntry& prebuild_entry,
              uint64_t backfill_read_ts,
              const std::function<Status()>& cancel_check)
              -> Result<std::string> {
            if (Status pre_st = ctx.services.vector_index_manager
                                    ->PrebuildIndexSnapshotToDir(
                                        table, prebuild_entry, backfill_read_ts,
                                        cancel_check);
                !pre_st.ok()) {
              return pre_st;
            }
            return ctx.services.vector_index_manager
                ->ArtifactDirPath(prebuild_entry.sidecar_artifact_id)
                .string();
          });
      if (!online_res.ok()) {
        return online_res.status();
      }
      OnlineSidecarCreateOutcome outcome = std::move(online_res).value();
      if (outcome.skipped_if_not_exists) {
        return DdlResult{.command_tag = "CREATE INDEX"};
      }

      const HnswIndexSpec* hnsw_spec =
          create_idx.request.SpecAs<HnswIndexSpec>();
      RSQL_LOG(AUDIT, INFO, "ddl_create_hnsw_index", KV("conn_id", ctx.conn_id),
               KV("txn_id", txn_id),
               KV("schema", create_idx.request.schema_name),
               KV("index", create_idx.request.index_name),
               KV("table", create_idx.request.table_name),
               KV("artifact_id", outcome.artifact_id),
               KV("m", hnsw_spec != nullptr ? hnsw_spec->m : 0),
               KV("ef_construction",
                  hnsw_spec != nullptr ? hnsw_spec->ef_construction : 0),
               KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      return DdlResult{
          .command_tag = "CREATE INDEX",
          .rows_affected = 0,
          .prebuilt_sidecar_backfill = std::move(outcome.prebuilt),
      };
    }

    if (create_idx.request.access_method == IndexAccessMethod::BM25 ||
        create_idx.request.access_method == IndexAccessMethod::TRIGRAM) {
      const bool is_trigram =
          (create_idx.request.access_method == IndexAccessMethod::TRIGRAM);
      auto online_res = ExecuteOnlineSidecarCreateIndex(
          SidecarKind::TEXT_INDEX, is_trigram ? "trigram" : "bm25",
          &create_idx.request, ctx, cat_view,
          ctx.services.text_index_manager != nullptr,
          [&](const std::shared_ptr<const TableCatalogEntry>& table,
              const IndexCatalogEntry& prebuild_entry,
              uint64_t backfill_read_ts,
              const std::function<Status()>& cancel_check)
              -> Result<std::string> {
            if (Status pre_st =
                    ctx.services.text_index_manager->PrebuildIndexSnapshotToDir(
                        table, prebuild_entry, backfill_read_ts, cancel_check);
                !pre_st.ok()) {
              return pre_st;
            }
            return ctx.services.text_index_manager
                ->ArtifactDirPath(prebuild_entry.sidecar_artifact_id)
                .string();
          });
      if (!online_res.ok()) {
        return online_res.status();
      }
      OnlineSidecarCreateOutcome outcome = std::move(online_res).value();
      if (outcome.skipped_if_not_exists) {
        return DdlResult{.command_tag = "CREATE INDEX"};
      }

      if (is_trigram) {
        const TrigramIndexSpec* tri_spec =
            create_idx.request.SpecAs<TrigramIndexSpec>();
        RSQL_LOG(
            AUDIT, INFO, "ddl_create_trigram_index", KV("conn_id", ctx.conn_id),
            KV("txn_id", txn_id), KV("schema", create_idx.request.schema_name),
            KV("index", create_idx.request.index_name),
            KV("table", create_idx.request.table_name),
            KV("artifact_id", outcome.artifact_id),
            KV("gram_size",
               tri_spec != nullptr ? static_cast<int>(tri_spec->gram_size) : 0),
            KV("cjk_bigram", tri_spec != nullptr && tri_spec->cjk_bigram),
            KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      } else {
        const Bm25IndexSpec* bm25_spec =
            create_idx.request.SpecAs<Bm25IndexSpec>();
        RSQL_LOG(AUDIT, INFO, "ddl_create_bm25_index",
                 KV("conn_id", ctx.conn_id), KV("txn_id", txn_id),
                 KV("schema", create_idx.request.schema_name),
                 KV("index", create_idx.request.index_name),
                 KV("table", create_idx.request.table_name),
                 KV("artifact_id", outcome.artifact_id),
                 KV("tokenizer",
                    TextTokenizerName(bm25_spec != nullptr
                                          ? bm25_spec->tokenizer
                                          : TextTokenizerKind::STANDARD)),
                 KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      }
      return DdlResult{
          .command_tag = "CREATE INDEX",
          .rows_affected = 0,
          .prebuilt_sidecar_backfill = std::move(outcome.prebuilt),
      };
    }

    if (create_idx.request.access_method == IndexAccessMethod::GRAPH) {
      auto online_res = ExecuteOnlineSidecarCreateIndex(
          SidecarKind::GRAPH_INDEX, "graph", &create_idx.request, ctx, cat_view,
          ctx.services.graph_index_manager != nullptr,
          [&](const std::shared_ptr<const TableCatalogEntry>& table,
              const IndexCatalogEntry& prebuild_entry,
              uint64_t backfill_read_ts,
              const std::function<Status()>& cancel_check)
              -> Result<std::string> {
            if (Status pre_st = ctx.services.graph_index_manager
                                    ->PrebuildIndexSnapshotToDir(
                                        table, prebuild_entry, backfill_read_ts,
                                        cancel_check);
                !pre_st.ok()) {
              return pre_st;
            }
            return ctx.services.graph_index_manager
                ->ArtifactDirPath(prebuild_entry.sidecar_artifact_id)
                .string();
          });
      if (!online_res.ok()) {
        return online_res.status();
      }
      OnlineSidecarCreateOutcome outcome = std::move(online_res).value();
      if (outcome.skipped_if_not_exists) {
        return DdlResult{.command_tag = "CREATE INDEX"};
      }

      const GraphIndexSpec* graph_spec =
          create_idx.request.SpecAs<GraphIndexSpec>();
      RSQL_LOG(
          AUDIT, INFO, "ddl_create_graph_index", KV("conn_id", ctx.conn_id),
          KV("txn_id", txn_id), KV("schema", create_idx.request.schema_name),
          KV("index", create_idx.request.index_name),
          KV("table", create_idx.request.table_name),
          KV("artifact_id", outcome.artifact_id),
          KV("key_type", GraphNodeKeyKindName(graph_spec != nullptr
                                                  ? graph_spec->key_kind
                                                  : GraphNodeKeyKind::INT64)),
          KV("directed", graph_spec == nullptr || graph_spec->directed),
          KV("has_weights",
             graph_spec != nullptr && graph_spec->weight_col_id.has_value()),
          KV("has_labels",
             graph_spec != nullptr && graph_spec->label_col_id.has_value()),
          KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      return DdlResult{
          .command_tag = "CREATE INDEX",
          .rows_affected = 0,
          .prebuilt_sidecar_backfill = std::move(outcome.prebuilt),
      };
    }

    if (create_idx.request.access_method == IndexAccessMethod::GIST) {
      auto online_res = ExecuteOnlineSidecarCreateIndex(
          SidecarKind::SPATIAL_INDEX, "gist", &create_idx.request, ctx,
          cat_view, ctx.services.spatial_index_manager != nullptr,
          [&](const std::shared_ptr<const TableCatalogEntry>& table,
              const IndexCatalogEntry& prebuild_entry,
              uint64_t backfill_read_ts,
              const std::function<Status()>& cancel_check)
              -> Result<std::string> {
            if (Status pre_st = ctx.services.spatial_index_manager
                                    ->PrebuildIndexSnapshotToDir(
                                        table, prebuild_entry, backfill_read_ts,
                                        cancel_check);
                !pre_st.ok()) {
              return pre_st;
            }
            return ctx.services.spatial_index_manager
                ->ArtifactDirPath(prebuild_entry.sidecar_artifact_id)
                .string();
          });
      if (!online_res.ok()) {
        return online_res.status();
      }
      OnlineSidecarCreateOutcome outcome = std::move(online_res).value();
      if (outcome.skipped_if_not_exists) {
        return DdlResult{.command_tag = "CREATE INDEX"};
      }

      const SpatialIndexSpec* spatial_spec =
          create_idx.request.SpecAs<SpatialIndexSpec>();
      RSQL_LOG(
          AUDIT, INFO, "ddl_create_spatial_index", KV("conn_id", ctx.conn_id),
          KV("txn_id", txn_id), KV("schema", create_idx.request.schema_name),
          KV("index", create_idx.request.index_name),
          KV("table", create_idx.request.table_name),
          KV("artifact_id", outcome.artifact_id),
          KV("opclass",
             SpatialOpClassName(
                 spatial_spec != nullptr
                     ? spatial_spec->opclass
                     : SpatialOpClassKind::GIST_GEOMETRY_OPS_2D)),
          KV("node_capacity", spatial_spec != nullptr
                                  ? spatial_spec->node_capacity
                                  : kDefaultSpatialNodeCapacity),
          KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      return DdlResult{
          .command_tag = "CREATE INDEX",
          .rows_affected = 0,
          .prebuilt_sidecar_backfill = std::move(outcome.prebuilt),
      };
    }

    const bool needs_inline_backfill =
        create_idx.request.access_method == IndexAccessMethod::GIN ||
        create_idx.request.HasExpressions() ||
        create_idx.request.HasPredicate();

    auto idx_res =
        needs_inline_backfill
            ? ddl::BackfillInlineIndexInTxn(create_idx.request, txn, ctx)
            : catalog->CreateIndexInTxn(create_idx.request, txn,
                                        ctx.services.activity);
    if (!idx_res.ok()) {
      return idx_res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_create_index", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", create_idx.request.schema_name),
             KV("index", create_idx.request.index_name),
             KV("table", create_idx.request.table_name),
             KV("unique", create_idx.request.is_unique),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "CREATE INDEX"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE SEQUENCE [IF NOT EXISTS] [schema.]seq_name ...`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_SEQUENCE) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create_seq =
        static_cast<const BoundCreateSequence&>(*bound_res.value());
    auto seq_res = catalog->CreateSequenceInTxn(create_seq.request, txn);
    if (!seq_res.ok()) {
      return seq_res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_create_sequence", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", create_seq.request.schema_name),
             KV("seq", create_seq.request.seq_name),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "CREATE SEQUENCE"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER SEQUENCE [IF EXISTS] [schema.]seq_name ...`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_SEQUENCE) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& alter_seq =
        static_cast<const BoundAlterSequence&>(*bound_res.value());
    if (Status st = catalog->AlterSequenceInTxn(alter_seq.request, txn);
        !st.ok()) {
      return st;
    }

    RSQL_LOG(AUDIT, INFO, "ddl_alter_sequence", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", alter_seq.request.schema_name),
             KV("seq", alter_seq.request.seq_name),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "ALTER SEQUENCE"};
  }

  // ---------------------------------------------------------------------------
  // `DROP SEQUENCE [IF EXISTS] [schema.]seq_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_SEQUENCE) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop_seq =
        static_cast<const BoundDropSequence&>(*bound_res.value());
    if (Status st = catalog->DropSequenceInTxn(
            drop_seq.schema_name, drop_seq.seq_name, drop_seq.if_exists, txn);
        !st.ok()) {
      return st;
    }

    RSQL_LOG(AUDIT, INFO, "ddl_drop_sequence", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", drop_seq.schema_name), KV("seq", drop_seq.seq_name),
             KV("if_exists", drop_seq.if_exists),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "DROP SEQUENCE"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE SCHEMA [IF NOT EXISTS] schema_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create =
        static_cast<const BoundCreateSchema&>(*bound_res.value());
    auto sch_res = catalog->CreateSchemaInTxn(create.schema_name,
                                              create.if_not_exists, txn);
    if (!sch_res.ok()) {
      return sch_res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_create_schema", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", create.schema_name),
             KV("if_not_exists", create.if_not_exists),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "CREATE SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `DROP SCHEMA [IF EXISTS] s1 [, s2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropSchema&>(*bound_res.value());

    std::vector<std::string> schemas_to_drop;
    std::unordered_set<std::string> drop_schema_set;
    for (const std::string& sch : drop.schema_names) {
      if (!cat_view.GetSchema(sch).ok()) {
        if (drop.if_exists) {
          continue;
        }
        return Status::Errorf(SqlState::INVALID_SCHEMA_NAME,
                              "schema \"{}\" does not exist", sch);
      }
      if (drop_schema_set.insert(sch).second) {
        schemas_to_drop.push_back(sch);
      }
    }

    if (schemas_to_drop.empty()) {
      return DdlResult{.command_tag = "DROP SCHEMA"};
    }

    std::vector<std::shared_ptr<const TableCatalogEntry>> in_tables;
    std::unordered_set<uint32_t> in_tids;
    std::vector<std::shared_ptr<const ViewCatalogEntry>> seed_views;
    std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>> in_mvs;
    std::unordered_set<uint32_t> in_mvids;
    std::vector<SequenceCatalogEntry> in_seqs;
    std::vector<std::shared_ptr<const CompositeTypeEntry>> in_types;
    std::vector<std::shared_ptr<const TableCatalogEntry>> ext_stat_tables;
    std::unordered_set<uint32_t> ext_stat_tids;

    for (const std::string& sch : schemas_to_drop) {
      for (const auto& tbl : cat_view.ListTablesInSchema(sch)) {
        if (in_tids.insert(tbl->table_id).second) {
          in_tables.push_back(tbl);
        }
      }
      for (const auto& view : cat_view.ListViewsInSchema(sch)) {
        seed_views.push_back(view);
      }
      for (const auto& mv : cat_view.ListMaterializedViewsInSchema(sch)) {
        if (mv != nullptr && in_mvids.insert(mv->matview_id).second) {
          in_mvs.push_back(mv);
        }
      }
      for (const SequenceCatalogEntry& seq :
           cat_view.ListSequencesInSchema(sch)) {
        in_seqs.push_back(seq);
      }
      for (const auto& ct : cat_view.ListCompositeTypesInSchema(sch)) {
        if (ct != nullptr) {
          in_types.push_back(ct);
        }
      }
      for (const auto& ext_tbl :
           cat_view.ListTablesWithExtendedStatsInSchema(sch)) {
        if (ext_tbl != nullptr &&
            ext_stat_tids.insert(ext_tbl->table_id).second) {
          ext_stat_tables.push_back(ext_tbl);
        }
      }
    }

    if (!drop.cascade) {
      if (!in_tables.empty() || !seed_views.empty() || !in_mvs.empty() ||
          !in_seqs.empty() || !in_types.empty() || !ext_stat_tables.empty()) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop schema \"{}\" because other objects depend on it",
            schemas_to_drop.front());
      }
      for (const std::string& sch : schemas_to_drop) {
        if (Status st = catalog->DropSchemaInTxn(sch, /*if_exists=*/false, txn);
            !st.ok()) {
          return st;
        }
      }

      const std::string joined_schemas =
          join_names(schemas_to_drop, [](const std::string& s) { return s; });
      RSQL_LOG(AUDIT, INFO, "ddl_drop_schema", KV("conn_id", ctx.conn_id),
               KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
               KV("schemas", joined_schemas), KV("cascade", false),
               KV("dropped_tables", 0), KV("dropped_views", 0),
               KV("dropped_seqs", 0), KV("dropped_types", 0),
               KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      return DdlResult{.command_tag = "DROP SCHEMA"};
    }

    // Strip cross-schema extended statistics belonging to any dropped schema
    // from surviving external tables before dropping tables/schemas.
    for (const auto& ext_tbl : ext_stat_tables) {
      if (in_tids.contains(ext_tbl->table_id)) {
        continue;
      }
      auto cur_r = cat_view.GetTableById(ext_tbl->table_id);
      if (!cur_r.ok() || cur_r.value() == nullptr) {
        continue;
      }
      TableCatalogEntry updated = *cur_r.value();
      std::erase_if(updated.extended_stats, [&](const ExtendedStatDef& def) {
        return drop_schema_set.contains(def.schema_name);
      });
      if (Status st = catalog->StageTableMutationInTxn(
              txn,
              std::make_shared<const TableCatalogEntry>(std::move(updated)),
              {});
          !st.ok()) {
        return st;
      }
    }

    // `DROP SCHEMA ... CASCADE` teardown order:
    //   1. Drop all internal views plus all external views transitively
    //      depending on any dropped table or view (reverse topological order).
    //   2. Strip referencing FKs on surviving external child tables and
    //      cross-table FKs between co-dropped tables.
    //   3. Drop all tables in the dropped schemas (also drops owned sequences).
    //   4. Drop all remaining standalone sequences and composite types.
    //   5. Drop the schemas themselves.
    for (const auto& tbl : in_tables) {
      for (const auto& dep_view :
           cat_view.ListDependentViewsOfTable(tbl->table_id)) {
        seed_views.push_back(dep_view);
      }
      for (const auto& dep_mv :
           cat_view.ListDependentMatviewsOfTable(tbl->table_id)) {
        if (dep_mv != nullptr && in_mvids.insert(dep_mv->matview_id).second) {
          in_mvs.push_back(dep_mv);
        }
      }
    }
    for (const auto& mv : in_mvs) {
      for (const auto& dep_view :
           cat_view.ListDependentViewsOfMatview(mv->matview_id)) {
        seed_views.push_back(dep_view);
      }
    }

    const auto views_to_drop =
        cat_view.CollectTransitiveDependentViewsReverseTopo(seed_views);
    for (const auto& v : views_to_drop) {
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn);
          !st.ok()) {
        return st;
      }
    }
    for (const auto& mv : in_mvs) {
      if (Status st = catalog->DropMaterializedViewInTxn(
              mv->schema_name, mv->view_name, /*if_exists=*/true,
              /*cascade=*/true, txn);
          !st.ok()) {
        return st;
      }
    }

    std::unordered_set<uint32_t> external_children_to_strip;
    for (const auto& tbl : in_tables) {
      for (const auto& [child_tbl, fk] :
           cat_view.ListReferencingForeignKeys(tbl->table_id)) {
        (void)fk;
        if (!in_tids.contains(child_tbl->table_id)) {
          external_children_to_strip.insert(child_tbl->table_id);
        }
      }
    }

    for (uint32_t child_tid : external_children_to_strip) {
      auto c_res = cat_view.GetTableById(child_tid);
      if (!c_res.ok()) {
        continue;
      }
      TableCatalogEntry updated = *c_res.value();
      std::erase_if(updated.foreign_keys,
                    [&](const ForeignKeyConstraintDef& f) {
                      return in_tids.contains(f.ref_table_id);
                    });
      if (Status st = catalog->StageTableMutationInTxn(
              txn,
              std::make_shared<const TableCatalogEntry>(std::move(updated)),
              {});
          !st.ok()) {
        return st;
      }
    }

    if (in_tables.size() > 1) {
      for (const auto& tbl : in_tables) {
        bool has_cross_drop_fk = false;
        for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
          if (fk.ref_table_id != tbl->table_id &&
              in_tids.contains(fk.ref_table_id)) {
            has_cross_drop_fk = true;
            break;
          }
        }
        if (has_cross_drop_fk) {
          TableCatalogEntry updated = *tbl;
          std::erase_if(updated.foreign_keys,
                        [&](const ForeignKeyConstraintDef& f) {
                          return in_tids.contains(f.ref_table_id);
                        });
          if (Status st = catalog->StageTableMutationInTxn(
                  txn,
                  std::make_shared<const TableCatalogEntry>(std::move(updated)),
                  {});
              !st.ok()) {
            return st;
          }
        }
      }
    }

    for (const auto& tbl : in_tables) {
      if (Status st = catalog->DropTableInTxn(tbl->schema_name, tbl->table_name,
                                              /*if_exists=*/false, txn);
          !st.ok()) {
        return st;
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      for (const SequenceCatalogEntry& seq :
           cat_view.ListSequencesInSchema(sch)) {
        if (Status st = catalog->DropSequenceInTxn(
                seq.schema_name, seq.seq_name, /*if_exists=*/false, txn);
            !st.ok()) {
          return st;
        }
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      for (const auto& ct : cat_view.ListCompositeTypesInSchema(sch)) {
        if (ct == nullptr) {
          continue;
        }
        if (Status st = catalog->DropCompositeTypeInTxn(
                ct->schema_name, ct->type_name, /*if_exists=*/true,
                /*cascade=*/true, txn);
            !st.ok()) {
          return st;
        }
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      if (Status st = catalog->DropSchemaInTxn(sch, /*if_exists=*/false, txn);
          !st.ok()) {
        return st;
      }
    }

    const std::string joined_schemas =
        join_names(schemas_to_drop, [](const std::string& s) { return s; });
    RSQL_LOG(AUDIT, INFO, "ddl_drop_schema", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schemas", joined_schemas), KV("cascade", true),
             KV("dropped_tables", in_tables.size()),
             KV("dropped_views", views_to_drop.size()),
             KV("dropped_seqs", in_seqs.size()),
             KV("dropped_types", in_types.size()),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "DROP SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE TYPE [schema.]name AS (f1 T1, ...)`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_TYPE) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create =
        static_cast<const BoundCreateType&>(*bound_res.value());
    auto res = catalog->CreateCompositeTypeInTxn(create.request, txn);
    if (!res.ok()) {
      return res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_create_type", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", create.request.schema_name),
             KV("type", create.request.type_name),
             KV("fields", create.request.fields.size()),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "CREATE TYPE"};
  }

  // ---------------------------------------------------------------------------
  // `DROP TYPE [IF EXISTS] [schema.]t1 [, t2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_TYPE) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropType&>(*bound_res.value());
    for (const auto& t : drop.targets) {
      if (Status st = catalog->DropCompositeTypeInTxn(
              t.schema_name, t.type_name, drop.if_exists, drop.cascade, txn);
          !st.ok()) {
        return st;
      }
    }

    const std::string joined_types = join_names(
        drop.targets,
        [](const auto& t) { return t.schema_name + "." + t.type_name; });
    RSQL_LOG(AUDIT, INFO, "ddl_drop_type", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("types", joined_types), KV("cascade", drop.cascade),
             KV("if_exists", drop.if_exists),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "DROP TYPE"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER SCHEMA old_name RENAME TO new_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& alt = static_cast<const BoundAlterSchema&>(*bound_res.value());
    if (Status st = catalog->RenameSchemaInTxn(alt.old_name, alt.new_name, txn);
        !st.ok()) {
      return st;
    }

    RSQL_LOG(AUDIT, INFO, "ddl_alter_schema", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("old_schema", alt.old_name), KV("new_schema", alt.new_name),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "ALTER SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE [OR REPLACE] VIEW [schema.]view_name [(cols...)] AS <SelectStmt>`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_VIEW) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create =
        static_cast<const BoundCreateView&>(*bound_res.value());
    auto view_res = catalog->CreateViewInTxn(create.request, txn);
    if (!view_res.ok()) {
      return view_res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_create_view", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", create.request.schema_name),
             KV("view", create.request.view_name),
             KV("or_replace", create.request.or_replace),
             KV("cols", create.request.columns.size()),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "CREATE VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE STATISTICS [IF NOT EXISTS] [[schema.]name] [(kinds)] ON ...`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_STATISTICS) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create =
        static_cast<const BoundCreateStatistics&>(*bound_res.value());
    auto id_res = catalog->CreateExtendedStatInTxn(create.request, txn);
    if (!id_res.ok()) {
      return id_res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_create_statistics", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", create.request.schema_name),
             KV("stat", create.request.stat_name),
             KV("table_id", create.request.table_id),
             KV("cols", create.request.col_ids.size()),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "CREATE STATISTICS"};
  }

  // ---------------------------------------------------------------------------
  // `DROP STATISTICS [IF EXISTS] [schema.]s1 [, s2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_STATISTICS) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop =
        static_cast<const BoundDropStatistics&>(*bound_res.value());
    for (const auto& [sch, sname] : drop.targets) {
      if (Status st =
              catalog->DropExtendedStatInTxn(sch, sname, drop.if_exists, txn);
          !st.ok()) {
        return st;
      }
    }

    const std::string joined_stats = join_names(
        drop.targets, [](const auto& p) { return p.first + "." + p.second; });
    RSQL_LOG(AUDIT, INFO, "ddl_drop_statistics", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("stats", joined_stats), KV("if_exists", drop.if_exists),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "DROP STATISTICS"};
  }

  // ---------------------------------------------------------------------------
  // `DROP VIEW [IF EXISTS] v1 [, v2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_VIEW) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropView&>(*bound_res.value());

    std::vector<std::shared_ptr<const ViewCatalogEntry>> drop_views;
    std::unordered_set<uint32_t> drop_vids;
    for (const auto& [sch, vname] : drop.targets) {
      auto v_res = cat_view.GetView(sch, vname);
      if (!v_res.ok()) {
        if (drop.if_exists &&
            v_res.status().sql_state() == SqlState::UNDEFINED_TABLE) {
          continue;
        }
        return v_res.status();
      }
      if (drop_vids.insert(v_res.value()->view_id).second) {
        drop_views.push_back(v_res.value());
      }
    }

    if (drop_views.empty()) {
      return DdlResult{.command_tag = "DROP VIEW"};
    }

    // Under `RESTRICT`, reject if any surviving view outside `drop_vids`
    // depends on any target view.
    if (!drop.cascade) {
      for (const auto& v : drop_views) {
        for (const auto& dep : cat_view.ListDependentViewsOfView(v->view_id)) {
          if (!drop_vids.contains(dep->view_id)) {
            return Status::Errorf(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop view \"{}\" because view \"{}\" depends on it",
                v->view_name, dep->view_name);
          }
        }
      }
    }

    // Reverse topological order handles both `CASCADE` (including external
    // transitive dependents) and multi-view `DROP VIEW v1, v2`.
    const auto ordered_drops =
        cat_view.CollectTransitiveDependentViewsReverseTopo(drop_views);
    size_t dropped_count = 0;
    for (const auto& v : ordered_drops) {
      if (!drop.cascade && !drop_vids.contains(v->view_id)) {
        continue;
      }
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn);
          !st.ok()) {
        return st;
      }
      ++dropped_count;
    }

    const std::string joined_views = join_names(drop_views, [](const auto& v) {
      return v->schema_name + "." + v->view_name;
    });
    RSQL_LOG(AUDIT, INFO, "ddl_drop_view", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("views", joined_views), KV("dropped", dropped_count),
             KV("cascade", drop.cascade), KV("if_exists", drop.if_exists),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "DROP VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER VIEW [IF EXISTS] [schema.]view_name RENAME TO new_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_VIEW) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& alt = static_cast<const BoundAlterView&>(*bound_res.value());
    if (alt.if_exists &&
        !cat_view.GetView(alt.schema_name, alt.view_name).ok()) {
      return DdlResult{.command_tag = "ALTER VIEW"};
    }
    if (Status st = catalog->RenameViewInTxn(alt.schema_name, alt.view_name,
                                             alt.new_name, txn);
        !st.ok()) {
      return st;
    }

    RSQL_LOG(AUDIT, INFO, "ddl_alter_view", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", alt.schema_name), KV("old_view", alt.view_name),
             KV("new_view", alt.new_name),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "ALTER VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE MATERIALIZED VIEW [IF NOT EXISTS] [schema.]mv [(cols)]
  //  WITH (continuous = on, ...) AS <SelectStmt> [WITH [NO] DATA]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_MATERIALIZED_VIEW) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create =
        static_cast<const BoundCreateMaterializedView&>(*bound_res.value());
    const bool already_exists =
        create.request.if_not_exists &&
        cat_view
            .GetMaterializedView(create.request.schema_name,
                                 create.request.view_name)
            .ok();
    auto mv_res = catalog->CreateMaterializedViewInTxn(create.request, txn);
    if (!mv_res.ok()) {
      return mv_res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_create_materialized_view",
             KV("conn_id", ctx.conn_id), KV("txn_id", txn_id),
             KV("in_txn", ctx.in_explicit_txn),
             KV("schema", create.request.schema_name),
             KV("matview", create.request.view_name),
             KV("skip_data", create.skip_data),
             KV("already_exists", already_exists),
             KV("cols", create.request.columns.size()),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    DdlResult res;
    res.command_tag = "SELECT 0";
    if (!already_exists) {
      res.created_matview_schema = create.request.schema_name;
      res.created_matview_name = create.request.view_name;
    }
    return res;
  }

  // ---------------------------------------------------------------------------
  // `ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv SET/RESET (...)`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_MATERIALIZED_VIEW) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& alt =
        static_cast<const BoundAlterMaterializedView&>(*bound_res.value());
    auto mv_res = catalog->AlterMaterializedViewInTxn(alt.request, txn);
    if (!mv_res.ok()) {
      return mv_res.status();
    }

    RSQL_LOG(AUDIT, INFO, "ddl_alter_materialized_view",
             KV("conn_id", ctx.conn_id), KV("txn_id", txn_id),
             KV("in_txn", ctx.in_explicit_txn),
             KV("schema", alt.request.schema_name),
             KV("matview", alt.request.view_name),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "ALTER MATERIALIZED VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv RENAME TO new_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::RENAME_MATERIALIZED_VIEW) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& ren =
        static_cast<const BoundRenameMaterializedView&>(*bound_res.value());
    if (ren.if_exists &&
        !cat_view.GetMaterializedView(ren.schema_name, ren.mv_name).ok()) {
      return DdlResult{.command_tag = "ALTER MATERIALIZED VIEW"};
    }
    if (Status st = catalog->RenameMaterializedViewInTxn(
            ren.schema_name, ren.mv_name, ren.new_name, txn);
        !st.ok()) {
      return st;
    }

    RSQL_LOG(AUDIT, INFO, "ddl_rename_materialized_view",
             KV("conn_id", ctx.conn_id), KV("txn_id", txn_id),
             KV("in_txn", ctx.in_explicit_txn), KV("schema", ren.schema_name),
             KV("old_matview", ren.mv_name), KV("new_matview", ren.new_name),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "ALTER MATERIALIZED VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `DROP MATERIALIZED VIEW [IF EXISTS] mv1 [, mv2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_MATERIALIZED_VIEW) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop =
        static_cast<const BoundDropMaterializedView&>(*bound_res.value());

    std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>> drop_mvs;
    std::unordered_set<uint32_t> drop_mvids;
    for (const auto& [sch, mvname] : drop.targets) {
      auto mv_res = cat_view.GetMaterializedView(sch, mvname);
      if (!mv_res.ok()) {
        if (drop.if_exists &&
            mv_res.status().sql_state() == SqlState::UNDEFINED_TABLE) {
          continue;
        }
        return mv_res.status();
      }
      if (drop_mvids.insert(mv_res.value()->matview_id).second) {
        drop_mvs.push_back(mv_res.value());
      }
    }

    if (drop_mvs.empty()) {
      return DdlResult{.command_tag = "DROP MATERIALIZED VIEW"};
    }

    // Collect any dependent regular views on these materialized views.
    std::vector<std::shared_ptr<const ViewCatalogEntry>> seed_dep_views;
    for (const auto& mv : drop_mvs) {
      for (const auto& dep_v :
           cat_view.ListDependentViewsOfMatview(mv->matview_id)) {
        if (dep_v == nullptr) {
          continue;
        }
        if (!drop.cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop materialized view \"{}\" because view \"{}\" "
              "depends on it",
              mv->view_name, dep_v->view_name);
        }
        seed_dep_views.push_back(dep_v);
      }
    }

    if (!seed_dep_views.empty()) {
      const auto ordered_dep_views =
          cat_view.CollectTransitiveDependentViewsReverseTopo(seed_dep_views);
      for (const auto& dep_v : ordered_dep_views) {
        if (Status st = catalog->DropViewInTxn(dep_v->schema_name,
                                               dep_v->view_name,
                                               /*if_exists=*/false, txn);
            !st.ok()) {
          return st;
        }
      }
    }

    for (const auto& mv : drop_mvs) {
      if (Status st = catalog->DropMaterializedViewInTxn(
              mv->schema_name, mv->view_name, /*if_exists=*/false, drop.cascade,
              txn);
          !st.ok()) {
        return st;
      }
    }

    const std::string joined_mvs = join_names(drop_mvs, [](const auto& m) {
      return m->schema_name + "." + m->view_name;
    });
    RSQL_LOG(AUDIT, INFO, "ddl_drop_materialized_view",
             KV("conn_id", ctx.conn_id), KV("txn_id", txn_id),
             KV("in_txn", ctx.in_explicit_txn), KV("matviews", joined_mvs),
             KV("cascade", drop.cascade), KV("if_exists", drop.if_exists),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "DROP MATERIALIZED VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER TABLE` (delegated to `ddl/alter_table_executor.cpp`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_TABLE) {
    return ExecuteAlterTableStatement(
        static_cast<const ast::AlterTableStmt&>(stmt), ctx);
  }

  // ---------------------------------------------------------------------------
  // `CREATE TABLE [IF NOT EXISTS] t [(cols)] AS <query> [WITH [NO] DATA]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_TABLE_AS) {
    const auto& ctas = static_cast<const ast::CreateTableAsStmt&>(stmt);
    if (ctas.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "table name cannot be empty");
    }
    if (ctas.schema_name == "pg_catalog") {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot create table in system catalog schema \"pg_catalog\"");
    }

    auto schema_res = cat_view.ResolveCreationSchema(ctas.schema_name);
    if (!schema_res.ok()) {
      return schema_res.status();
    }
    const std::string schema = std::move(schema_res).value();

    // PostgreSQL semantics: `CREATE TABLE IF NOT EXISTS` skips BOTH table
    // creation AND query execution when the relation already exists.
    if (cat_view.RelationNameExists(schema, ctas.table_name)) {
      if (ctas.if_not_exists) {
        return DdlResult{.command_tag = "SELECT 0"};
      }
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + ctas.table_name + "\" already exists");
    }

    if (ctas.query == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CREATE TABLE AS missing query");
    }
    auto bound_query_res = Binder::Bind(*ctas.query, cat_view);
    if (!bound_query_res.ok()) {
      return bound_query_res.status();
    }
    std::unique_ptr<BoundSelect> bound_sel(
        static_cast<BoundSelect*>(bound_query_res.value().release()));

    if (bound_sel->select_list.empty()) {
      return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                           "CREATE TABLE AS query returned zero columns");
    }
    if (ctas.col_names.size() > bound_sel->select_list.size()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "CREATE TABLE specifies more column names than columns");
    }

    CreateTableRequest create_req;
    create_req.schema_name = schema;
    create_req.table_name = ctas.table_name;
    create_req.if_not_exists = ctas.if_not_exists;
    create_req.columns.reserve(bound_sel->select_list.size());

    std::unordered_set<std::string> seen_cols;
    for (size_t i = 0; i < bound_sel->select_list.size(); ++i) {
      std::string col_name = (i < ctas.col_names.size())
                                 ? ctas.col_names[i]
                                 : bound_sel->select_list[i].name;
      if (col_name.empty()) {
        col_name = "?column?";
      }
      if (!seen_cols.insert(col_name).second) {
        return Status::Error(
            SqlState::DUPLICATE_COLUMN,
            "column \"" + col_name + "\" specified more than once");
      }

      LogicalType col_type = bound_sel->select_list[i].expr->return_type;
      if (col_type.id == TypeId::SQL_NULL || col_type.id == TypeId::INVALID) {
        // PostgreSQL resolves untyped `NULL` columns in CTAS to `TEXT`.
        col_type = LogicalType{TypeId::TEXT};
      }
      create_req.columns.emplace_back(static_cast<uint32_t>(i),
                                      std::move(col_name), col_type,
                                      /*nullable=*/true);
    }

    auto new_tbl_res = catalog->CreateTableInTxn(create_req, txn);
    if (!new_tbl_res.ok()) {
      return new_tbl_res.status();
    }

    if (ctas.skip_data) {
      RSQL_LOG(AUDIT, INFO, "ddl_create_table_as", KV("conn_id", ctx.conn_id),
               KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
               KV("schema", schema), KV("table", ctas.table_name),
               KV("cols", create_req.columns.size()), KV("rows", 0),
               KV("skip_data", true),
               KV("elapsed_ms", LogFixed2{elapsed_ms()}));
      return DdlResult{.command_tag = "SELECT 0"};
    }

    // Pipe the bound `SELECT` directly through `Planner -> Optimizer ->
    // PhysicalInsert` into the newly staged table.
    BoundInsert ins;
    ins.table = new_tbl_res.value();
    ins.column_indices.reserve(bound_sel->select_list.size());
    for (size_t i = 0; i < bound_sel->select_list.size(); ++i) {
      ins.column_indices.push_back(static_cast<uint32_t>(i));
    }
    ins.source_query = std::move(bound_sel);

    auto rows_res = ExecuteCtasInsertInTxn(ins, ctx);
    if (!rows_res.ok()) {
      return rows_res.status();
    }

    const uint64_t rows = rows_res.value();
    RSQL_LOG(AUDIT, INFO, "ddl_create_table_as", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", schema), KV("table", ctas.table_name),
             KV("cols", create_req.columns.size()), KV("rows", rows),
             KV("skip_data", false), KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{
        .command_tag = fmt::format("SELECT {}", rows),
        .rows_affected = rows,
    };
  }

  // ---------------------------------------------------------------------------
  // `DROP TABLE [IF EXISTS] t1 [, t2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_TABLE) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropTable&>(*bound_res.value());

    std::vector<std::shared_ptr<const TableCatalogEntry>> drop_tables;
    std::unordered_set<uint32_t> drop_tids;
    for (const auto& [sch, tbl_name] : drop.targets) {
      auto t_res = cat_view.GetTable(sch, tbl_name);
      if (!t_res.ok()) {
        if (drop.if_exists &&
            t_res.status().sql_state() == SqlState::UNDEFINED_TABLE) {
          continue;
        }
        return t_res.status();
      }
      if (drop_tids.insert(t_res.value()->table_id).second) {
        // When dropping a partitioned parent, expand and drop every attached
        // child partition BEFORE dropping the parent itself so child deferred
        // drops, sidecar detachments, and view/FK audits all execute cleanly.
        if (t_res.value()->IsPartitionedParent()) {
          for (uint32_t cid :
               cat_view.GetChildPartitionIds(t_res.value()->table_id)) {
            auto c_res = cat_view.GetTableById(cid);
            if (c_res.ok() && c_res.value() != nullptr &&
                drop_tids.insert(cid).second) {
              drop_tables.push_back(c_res.value());
            }
          }
        }
        drop_tables.push_back(t_res.value());
      }
    }

    // Audit dependent views and Continuous Aggregate materialized views across
    // all target tables (`RESTRICT` rejects `2BP01`; `CASCADE` collects direct
    // seeds for reverse-topological teardown).
    std::vector<std::shared_ptr<const ViewCatalogEntry>> direct_dep_views;
    std::vector<std::shared_ptr<const MaterializedViewCatalogEntry>>
        direct_dep_mvs;
    std::unordered_set<uint32_t> dep_mv_ids;
    for (const auto& tbl : drop_tables) {
      for (const auto& dep_view :
           cat_view.ListDependentViewsOfTable(tbl->table_id)) {
        if (!drop.cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table \"{}\" because view \"{}\" depends on it",
              tbl->table_name, dep_view->view_name);
        }
        direct_dep_views.push_back(dep_view);
      }
      for (const auto& dep_mv :
           cat_view.ListDependentMatviewsOfTable(tbl->table_id)) {
        if (!drop.cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table \"{}\" because materialized view \"{}\" "
              "depends on it",
              tbl->table_name, dep_mv->view_name);
        }
        if (dep_mv != nullptr && dep_mv_ids.insert(dep_mv->matview_id).second) {
          direct_dep_mvs.push_back(dep_mv);
          for (const auto& mv_dep_view :
               cat_view.ListDependentViewsOfMatview(dep_mv->matview_id)) {
            direct_dep_views.push_back(mv_dep_view);
          }
        }
      }
    }

    // Collect referencing FKs from tables outside `drop_tids` (and strip FKs
    // between tables inside `drop_tids` so multi-table `DROP TABLE p, c` works
    // in any order).
    std::unordered_set<uint32_t> surviving_children_to_strip;
    for (const auto& tbl : drop_tables) {
      for (const auto& [child_tbl, fk] :
           cat_view.ListReferencingForeignKeys(tbl->table_id)) {
        if (drop_tids.contains(child_tbl->table_id)) {
          continue;
        }
        if (!drop.cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table \"{}\" because constraint \"{}\" on table "
              "\"{}\" depends on it",
              tbl->table_name, fk.name, child_tbl->table_name);
        }
        surviving_children_to_strip.insert(child_tbl->table_id);
      }
    }

    // Under `CASCADE`, drop all transitively dependent views in reverse
    // topological order before stripping FKs and dropping base tables.
    size_t cascaded_views = 0;
    if (!direct_dep_views.empty()) {
      const auto ordered_views =
          cat_view.CollectTransitiveDependentViewsReverseTopo(direct_dep_views);
      cascaded_views = ordered_views.size();
      for (const auto& v : ordered_views) {
        if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                               /*if_exists=*/false, txn);
            !st.ok()) {
          return st;
        }
      }
    }
    for (const auto& mv : direct_dep_mvs) {
      if (Status st = catalog->DropMaterializedViewInTxn(
              mv->schema_name, mv->view_name, /*if_exists=*/true,
              /*cascade=*/true, txn);
          !st.ok()) {
        return st;
      }
    }

    // Under `CASCADE`, remove referencing FKs from surviving child tables first
    // (PostgreSQL drops the FK constraint on child, NOT the child table itself).
    size_t stripped_fks = 0;
    for (uint32_t child_tid : surviving_children_to_strip) {
      auto c_res = cat_view.GetTableById(child_tid);
      if (!c_res.ok()) {
        continue;
      }
      TableCatalogEntry updated = *c_res.value();
      stripped_fks += std::erase_if(updated.foreign_keys,
                                    [&](const ForeignKeyConstraintDef& f) {
                                      return drop_tids.contains(f.ref_table_id);
                                    });
      if (Status st = catalog->StageTableMutationInTxn(
              txn,
              std::make_shared<const TableCatalogEntry>(std::move(updated)),
              {});
          !st.ok()) {
        return st;
      }
    }

    // Strip internal FKs between co-dropped tables before calling `DropTableInTxn`
    // so `DROP TABLE parent, child` succeeds regardless of listed order.
    if (drop_tables.size() > 1) {
      for (const auto& tbl : drop_tables) {
        bool has_cross_drop_fk = false;
        for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
          if (fk.ref_table_id != tbl->table_id &&
              drop_tids.contains(fk.ref_table_id)) {
            has_cross_drop_fk = true;
            break;
          }
        }
        if (has_cross_drop_fk) {
          TableCatalogEntry updated = *tbl;
          std::erase_if(updated.foreign_keys,
                        [&](const ForeignKeyConstraintDef& f) {
                          return drop_tids.contains(f.ref_table_id);
                        });
          if (Status st = catalog->StageTableMutationInTxn(
                  txn,
                  std::make_shared<const TableCatalogEntry>(std::move(updated)),
                  {});
              !st.ok()) {
            return st;
          }
        }
      }
    }

    for (const auto& tbl : drop_tables) {
      if (Status st = catalog->DropTableInTxn(tbl->schema_name, tbl->table_name,
                                              /*if_exists=*/false, txn);
          !st.ok()) {
        return st;
      }
    }

    const std::string joined_tables = join_names(
        drop_tables,
        [](const auto& t) { return t->schema_name + "." + t->table_name; });
    RSQL_LOG(AUDIT, INFO, "ddl_drop_table", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("tables", joined_tables), KV("targets", drop_tables.size()),
             KV("cascade", drop.cascade), KV("cascaded_views", cascaded_views),
             KV("stripped_fks", stripped_fks), KV("if_exists", drop.if_exists),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "DROP TABLE"};
  }

  // ---------------------------------------------------------------------------
  // `DROP INDEX [IF EXISTS] idx [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_INDEX) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop_idx =
        static_cast<const BoundDropIndex&>(*bound_res.value());

    size_t cascaded_fks = 0;
    if (drop_idx.cascade) {
      if (auto idx_res =
              cat_view.GetIndex(drop_idx.schema_name, drop_idx.index_name);
          idx_res.ok() && !idx_res.value().is_constraint &&
          idx_res.value().is_unique) {
        const IndexCatalogEntry& idx = idx_res.value();
        auto owner_res = cat_view.GetTableById(idx.table_id);
        if (owner_res.ok()) {
          const TableCatalogEntry& owner = *owner_res.value();
          std::unordered_map<uint32_t, std::unordered_set<uint32_t>>
              fks_to_drop_by_child;
          for (const auto& [child_tbl, fk] :
               cat_view.ListReferencingForeignKeys(owner.table_id)) {
            if (!Catalog::HasCoveringUniqueKey(
                    owner, fk.ref_col_ids,
                    /*excluded_index_id=*/idx.index_id)) {
              fks_to_drop_by_child[child_tbl->table_id].insert(fk.fk_id);
            }
          }
          for (const auto& [child_tid, fk_ids] : fks_to_drop_by_child) {
            auto c_res = cat_view.GetTableById(child_tid);
            if (!c_res.ok()) {
              continue;
            }
            TableCatalogEntry updated = *c_res.value();
            cascaded_fks += std::erase_if(
                updated.foreign_keys, [&](const ForeignKeyConstraintDef& f) {
                  return fk_ids.contains(f.fk_id);
                });
            if (Status st = catalog->StageTableMutationInTxn(
                    txn,
                    std::make_shared<const TableCatalogEntry>(
                        std::move(updated)),
                    {});
                !st.ok()) {
              return st;
            }
          }
        }
      }
    }

    // Cascading `DROP INDEX` on a partitioned parent: drop all linked child
    // indexes (`parent_index_id == parent_idx.index_id`) before removing the
    // logical parent index.
    if (auto idx_res =
            cat_view.GetIndex(drop_idx.schema_name, drop_idx.index_name);
        idx_res.ok()) {
      if (auto owner_res = cat_view.GetTableById(idx_res.value().table_id);
          owner_res.ok() && owner_res.value() != nullptr &&
          owner_res.value()->IsPartitionedParent()) {
        if (Status st = ExecuteDropIndexOnPartitionedParentInTxn(
                idx_res.value(), *owner_res.value(), ctx);
            !st.ok()) {
          return st;
        }
        RSQL_LOG(AUDIT, INFO, "ddl_drop_partitioned_index",
                 KV("conn_id", ctx.conn_id), KV("txn_id", txn_id),
                 KV("in_txn", ctx.in_explicit_txn),
                 KV("schema", drop_idx.schema_name),
                 KV("index", drop_idx.index_name),
                 KV("elapsed_ms", LogFixed2{elapsed_ms()}));
        return DdlResult{.command_tag = "DROP INDEX"};
      }
    }

    if (Status st = catalog->DropIndexInTxn(
            drop_idx.schema_name, drop_idx.index_name, drop_idx.if_exists, txn);
        !st.ok()) {
      return st;
    }

    RSQL_LOG(AUDIT, INFO, "ddl_drop_index", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("schema", drop_idx.schema_name),
             KV("index", drop_idx.index_name), KV("cascade", drop_idx.cascade),
             KV("cascaded_fks", cascaded_fks),
             KV("if_exists", drop_idx.if_exists),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "DROP INDEX"};
  }

  // ---------------------------------------------------------------------------
  // `TRUNCATE [TABLE] t1 [, t2 ...] [RESTART|CONTINUE IDENTITY] [RESTRICT|CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::TRUNCATE) {
    auto bound_res = Binder::Bind(stmt, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& trunc = static_cast<const BoundTruncate&>(*bound_res.value());

    std::vector<uint32_t> target_order;
    std::unordered_set<uint32_t> target_set;
    for (const auto& [sch, tbl_name] : trunc.targets) {
      auto t_res = cat_view.GetTable(sch, tbl_name);
      if (!t_res.ok()) {
        return t_res.status();
      }
      if (target_set.insert(t_res.value()->table_id).second) {
        target_order.push_back(t_res.value()->table_id);
      }
    }

    // Expand partitioned parents to all their concrete child partitions.
    for (size_t qi = 0; qi < target_order.size(); ++qi) {
      auto t_res = cat_view.GetTableById(target_order[qi]);
      if (t_res.ok() && t_res.value() != nullptr &&
          t_res.value()->IsPartitionedParent()) {
        for (uint32_t cid :
             cat_view.GetChildPartitionIds(t_res.value()->table_id)) {
          if (target_set.insert(cid).second) {
            target_order.push_back(cid);
          }
        }
      }
    }

    // Enforce FK `RESTRICT` or BFS-expand transitive children under `CASCADE`.
    for (size_t qi = 0; qi < target_order.size(); ++qi) {
      const uint32_t parent_tid = target_order[qi];
      for (const auto& [child_tbl, fk] :
           cat_view.ListReferencingForeignKeys(parent_tid)) {
        (void)fk;
        if (target_set.contains(child_tbl->table_id)) {
          continue;
        }
        if (!trunc.cascade) {
          auto p_res = cat_view.GetTableById(parent_tid);
          const std::string pname =
              p_res.ok() ? p_res.value()->table_name : std::string{};
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot truncate a table referenced in a foreign key constraint "
              "(table \"{}\" references \"{}\")",
              child_tbl->table_name, pname);
        }
        target_set.insert(child_tbl->table_id);
        target_order.push_back(child_tbl->table_id);
      }
    }

    // Under `REPEATABLE READ` / `SERIALIZABLE`, reject if any target table has
    // committed writes newer than `txn->read_ts()` (`40001`).
    for (uint32_t tid : target_order) {
      auto post_res = catalog->HasPostSnapshotCommittedWrites(tid, *txn);
      if (!post_res.ok()) {
        return post_res.status();
      }
      if (post_res.value()) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent update on table "
            "during TRUNCATE");
      }
    }

    // Perform O(1) physical `storage_id` swap per target table (writing only
    // 1 `cf_meta` put + deferred-drop range entry instead of O(N) row/index
    // tombstones), invalidate optimizer stats, and transactionally restart
    // owned sequences when `RESTART IDENTITY` is requested.
    std::vector<std::string> truncated_names;
    truncated_names.reserve(target_order.size());
    for (uint32_t tid : target_order) {
      if (ctx.services.activity != nullptr) {
        if (Status st = ctx.services.activity->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      auto tbl_res = cat_view.GetTableById(tid);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      const TableCatalogEntry& tbl = *tbl_res.value();

      // Snapshot compatibility guard (row-rewritten table check).
      if (Status st = Catalog::CheckTableSnapshotCompatible(tbl, *txn);
          !st.ok()) {
        return st;
      }

      truncated_names.push_back(tbl.schema_name + "." + tbl.table_name);
      // Logical partitioned parents hold zero physical data (their concrete
      // children were expanded into `target_order` above), so skip swapping a
      // physical `storage_id` on the parent while still restarting any parent-
      // owned `IDENTITY`/`SERIAL` sequences below.
      if (!tbl.IsPartitionedParent()) {
        if (Status st = catalog->TruncateTableInTxn(tid, txn); !st.ok()) {
          return st;
        }
      } else if (!tbl.is_internal_backing) {
        // Root partitioned parent `TRUNCATE` emits a `full_resync` sentinel
        // for every dependent Continuous Aggregate (even if the parent has
        // zero attached children or earlier partitions were detached).
        for (const auto& mv : cat_view.ListDependentMatviewsOfTable(tid)) {
          if (mv != nullptr) {
            txn->cagg_dirty_tracker().RecordCommittedFullResync(mv->matview_id);
          }
        }
      }

      if (trunc.restart_identity) {
        for (const SequenceCatalogEntry& seq :
             cat_view.ListOwnedSequences(tid)) {
          AlterSequenceRequest sreq;
          sreq.schema_name = seq.schema_name;
          sreq.seq_name = seq.seq_name;
          sreq.has_restart = true;
          if (Status st = catalog->AlterSequenceInTxn(sreq, txn); !st.ok()) {
            return st;
          }
        }
      }
    }

    const std::string joined_trunc =
        join_names(truncated_names, [](const std::string& s) { return s; });
    RSQL_LOG(AUDIT, INFO, "ddl_truncate", KV("conn_id", ctx.conn_id),
             KV("txn_id", txn_id), KV("in_txn", ctx.in_explicit_txn),
             KV("tables", joined_trunc),
             KV("total_tables", target_order.size()),
             KV("cascade", trunc.cascade),
             KV("restart_identity", trunc.restart_identity),
             KV("elapsed_ms", LogFixed2{elapsed_ms()}));
    return DdlResult{.command_tag = "TRUNCATE TABLE"};
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "ddl::ExecuteDdlStatement unexpected statement");
}

}  // namespace rocksql::ddl
