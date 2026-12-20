// =============================================================================
// server/metadata_lock_planner.cpp — Statement & Closure MDL Acquisition Engine
// =============================================================================
//
// Implements `MetadataLockPlanner` and `ScopedLockOwnerGuard`:
//   - Canonical multi-target MDL acquisition with atomic rollback marks,
//   - Bounded peek-sort-lock-verify closure loops across schemas, tables,
//     views, indexes, sequences, composite types, FK graphs, and extended stats,
//   - Unified unqualified schema resolution helper, and
//   - Post-bind DML sequence MDL (reading pre-extracted `default_seq_refs`).
// =============================================================================

#include "server/metadata_lock_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "parser/ast.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Adds `SCHEMA(s, SHARE)` MDL targets for every non-`pg_catalog` object
// target in `*targets` so `DROP SCHEMA` / `ALTER SCHEMA RENAME` (`EXCLUSIVE`
// on `SCHEMA(s)`, strictly ahead of `TABLE < INDEX < SEQUENCE`) serializes
// cleanly against concurrent queries, DML, and object DDL.
void AppendSchemaShareMdlForObjects(std::vector<MdlLockTarget>* targets) {
  const size_t initial_size = targets->size();
  for (size_t i = 0; i < initial_size; ++i) {
    const MdlLockTarget& t = (*targets)[i];
    if (t.domain == MdlObjectDomain::SCHEMA) {
      continue;
    }
    const std::string sch =
        t.schema.empty() ? std::string(Catalog::kDefaultSchema) : t.schema;
    if (sch == Catalog::kPgCatalogSchema) {
      continue;
    }
    targets->emplace_back(LockResourceKind::OBJECT, sch, "", RowLockMode::SHARE,
                          MdlObjectDomain::SCHEMA);
  }
}

// Expands every `TABLE` MDL target in `*targets` that currently resolves to a
// `ViewCatalogEntry` or `MaterializedViewCatalogEntry` into its transitive
// `dep_view_ids`, `dep_matview_ids`, `dep_table_ids`, and Continuous Aggregate
// `(source_table, backing_table)` relations (`ACCESS_SHARE` / `SHARE` on
// `TABLE`) so view / matview expansion never races with concurrent `DROP` /
// `ALTER` on underlying views, matviews, backing tables, or base tables.
void ExpandViewReadClosure(const CatalogView& cat,
                           std::vector<MdlLockTarget>* targets) {
  std::unordered_set<uint32_t> visited_vids;
  std::unordered_set<uint32_t> visited_mvids;
  std::vector<uint32_t> view_queue;
  std::vector<uint32_t> mv_queue;

  for (const MdlLockTarget& t : *targets) {
    if (t.domain != MdlObjectDomain::TABLE || t.name.empty()) {
      continue;
    }
    const std::string_view sch = t.schema.empty()
                                     ? std::string_view{Catalog::kDefaultSchema}
                                     : std::string_view{t.schema};
    if (auto vres = cat.GetView(sch, t.name);
        vres.ok() && visited_vids.insert(vres.value()->view_id).second) {
      view_queue.push_back(vres.value()->view_id);
    } else if (auto mvres = cat.GetMaterializedView(sch, t.name);
               mvres.ok() && mvres.value() != nullptr &&
               visited_mvids.insert(mvres.value()->matview_id).second) {
      mv_queue.push_back(mvres.value()->matview_id);
    }
  }

  for (size_t qi = 0; qi < view_queue.size(); ++qi) {
    auto vres = cat.GetViewById(view_queue[qi]);
    if (!vres.ok()) {
      continue;
    }
    const ViewCatalogEntry& v = *vres.value();

    for (uint32_t dep_tid : v.dep_table_ids) {
      if (auto tres = cat.GetTableById(dep_tid); tres.ok()) {
        targets->emplace_back(LockResourceKind::RELATION,
                              tres.value()->schema_name,
                              tres.value()->table_name, RowLockMode::SHARE,
                              MdlObjectDomain::TABLE);
      }
    }

    for (uint32_t dep_vid : v.dep_view_ids) {
      if (visited_vids.insert(dep_vid).second) {
        if (auto dv_res = cat.GetViewById(dep_vid); dv_res.ok()) {
          targets->emplace_back(LockResourceKind::RELATION,
                                dv_res.value()->schema_name,
                                dv_res.value()->view_name, RowLockMode::SHARE,
                                MdlObjectDomain::TABLE);
          view_queue.push_back(dep_vid);
        }
      }
    }

    for (uint32_t dep_mvid : v.dep_matview_ids) {
      if (visited_mvids.insert(dep_mvid).second) {
        if (auto mv_res = cat.GetMaterializedViewById(dep_mvid);
            mv_res.ok() && mv_res.value() != nullptr) {
          targets->emplace_back(LockResourceKind::RELATION,
                                mv_res.value()->schema_name,
                                mv_res.value()->view_name,
                                RowLockMode::ACCESS_SHARE,
                                MdlObjectDomain::TABLE);
          mv_queue.push_back(dep_mvid);
        }
      }
    }
  }

  // Expand every referenced Continuous Aggregate into `ACCESS_SHARE` on its
  // source table and its hidden `pg_rocksql_internal.__cagg_<mv_id>` backing
  // table. `ExpandPartitionReadClosure` immediately after expands all concrete
  // child partitions of both parents.
  for (uint32_t mvid : mv_queue) {
    auto mv_res = cat.GetMaterializedViewById(mvid);
    if (!mv_res.ok() || mv_res.value() == nullptr) {
      continue;
    }
    const MaterializedViewCatalogEntry& mv = *mv_res.value();
    if (auto src_res = cat.GetTableById(mv.source_table_id);
        src_res.ok() && src_res.value() != nullptr) {
      targets->emplace_back(LockResourceKind::RELATION,
                            src_res.value()->schema_name,
                            src_res.value()->table_name,
                            RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE);
    }
    if (auto back_res = cat.GetTableById(mv.backing_table_id);
        back_res.ok() && back_res.value() != nullptr) {
      targets->emplace_back(LockResourceKind::RELATION,
                            back_res.value()->schema_name,
                            back_res.value()->table_name,
                            RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE);
    }
  }
}

// Appends MDL targets for a Continuous Aggregate's hidden backing table (and
// all of its concrete child partitions) under `backing_mode`.
void AppendMatviewBackingTableMdl(const CatalogView& cat,
                                  const MaterializedViewCatalogEntry& mv,
                                  RowLockMode backing_mode,
                                  std::vector<MdlLockTarget>* targets) {
  auto back_res = cat.GetTableById(mv.backing_table_id);
  if (!back_res.ok() || back_res.value() == nullptr) {
    return;
  }
  const TableCatalogEntry& back = *back_res.value();
  targets->emplace_back(LockResourceKind::RELATION, back.schema_name,
                        back.table_name, backing_mode, MdlObjectDomain::TABLE);
  if (back.IsPartitionedParent()) {
    for (uint32_t cid : cat.GetChildPartitionIds(back.table_id)) {
      if (auto c_res = cat.GetTableById(cid);
          c_res.ok() && c_res.value() != nullptr) {
        targets->emplace_back(LockResourceKind::RELATION,
                              c_res.value()->schema_name,
                              c_res.value()->table_name, backing_mode,
                              MdlObjectDomain::TABLE);
      }
    }
  }
}

// Expands transitive dependent views and Continuous Aggregates (via
// `ListDependentViewsOfTable`, `ListDependentMatviewsOfTable`,
// `ListDependentViewsOfMatview`, and `ListDependentViewsOfView`) for
// `root_tids`, `root_vids`, and `root_mvids`, appending `TABLE` targets with
// `dep_mode` (`EXCLUSIVE` for `CASCADE`, `SHARE` for `RESTRICT`).
void ExpandDependentViewsClosure(const CatalogView& cat,
                                 const std::vector<uint32_t>& root_tids,
                                 const std::vector<uint32_t>& root_vids,
                                 RowLockMode dep_mode,
                                 std::vector<MdlLockTarget>* targets,
                                 const std::vector<uint32_t>& root_mvids = {}) {
  std::unordered_set<uint32_t> visited_vids;
  std::unordered_set<uint32_t> visited_mvids;
  std::vector<uint32_t> queue;
  std::vector<uint32_t> mv_ids;

  for (uint32_t mvid : root_mvids) {
    if (visited_mvids.insert(mvid).second) {
      mv_ids.push_back(mvid);
    }
  }

  for (uint32_t tid : root_tids) {
    for (const auto& dep_v : cat.ListDependentViewsOfTable(tid)) {
      if (dep_v != nullptr && visited_vids.insert(dep_v->view_id).second) {
        targets->emplace_back(LockResourceKind::RELATION, dep_v->schema_name,
                              dep_v->view_name, dep_mode,
                              MdlObjectDomain::TABLE);
        queue.push_back(dep_v->view_id);
      }
    }
    for (const auto& dep_mv : cat.ListDependentMatviewsOfTable(tid)) {
      if (dep_mv != nullptr &&
          visited_mvids.insert(dep_mv->matview_id).second) {
        targets->emplace_back(LockResourceKind::RELATION, dep_mv->schema_name,
                              dep_mv->view_name, dep_mode,
                              MdlObjectDomain::TABLE);
        mv_ids.push_back(dep_mv->matview_id);
        if (dep_mode == RowLockMode::EXCLUSIVE ||
            dep_mode == RowLockMode::ACCESS_EXCLUSIVE) {
          AppendMatviewBackingTableMdl(cat, *dep_mv,
                                       RowLockMode::ACCESS_EXCLUSIVE, targets);
        }
      }
    }
  }

  for (uint32_t mvid : mv_ids) {
    for (const auto& dep_v : cat.ListDependentViewsOfMatview(mvid)) {
      if (dep_v != nullptr && visited_vids.insert(dep_v->view_id).second) {
        targets->emplace_back(LockResourceKind::RELATION, dep_v->schema_name,
                              dep_v->view_name, dep_mode,
                              MdlObjectDomain::TABLE);
        queue.push_back(dep_v->view_id);
      }
    }
  }

  for (uint32_t vid : root_vids) {
    for (const auto& dep_v : cat.ListDependentViewsOfView(vid)) {
      if (dep_v != nullptr && visited_vids.insert(dep_v->view_id).second) {
        targets->emplace_back(LockResourceKind::RELATION, dep_v->schema_name,
                              dep_v->view_name, dep_mode,
                              MdlObjectDomain::TABLE);
        queue.push_back(dep_v->view_id);
      }
    }
  }

  for (size_t qi = 0; qi < queue.size(); ++qi) {
    for (const auto& dep_v : cat.ListDependentViewsOfView(queue[qi])) {
      if (dep_v != nullptr && visited_vids.insert(dep_v->view_id).second) {
        targets->emplace_back(LockResourceKind::RELATION, dep_v->schema_name,
                              dep_v->view_name, dep_mode,
                              MdlObjectDomain::TABLE);
        queue.push_back(dep_v->view_id);
      }
    }
  }
}

// Resolves an optional schema qualifier for a table/view/sequence relation
// lookup (`explicit_schema` if non-empty, else `ResolveRelation` on active
// `search_path`, else `ResolveCreationSchema`, else `"public"`).
std::string ResolveRelationLookupSchema(const CatalogView& cat,
                                        std::string_view explicit_schema,
                                        std::string_view rel_name) {
  if (!explicit_schema.empty()) {
    return std::string(explicit_schema);
  }
  if (auto rel_r = cat.ResolveRelation("", rel_name);
      rel_r.ok() && rel_r.value().kind != ResolvedRelationKind::NONE &&
      rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
    return rel_r.value().schema_name;
  }
  if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
    return cr.value();
  }
  return std::string(Catalog::kDefaultSchema);
}

// Appends `EXCLUSIVE` MDL targets for every owned sequence, extended stat, and
// index attached to committed table `table` (`DROP TABLE`).
void AppendTableOwnedResourcesMdl(const CatalogView& cat,
                                  const TableCatalogEntry& table,
                                  std::vector<MdlLockTarget>* targets) {
  for (const SequenceCatalogEntry& seq :
       cat.ListOwnedSequences(table.table_id)) {
    targets->emplace_back(LockResourceKind::OBJECT, seq.schema_name,
                          seq.seq_name, RowLockMode::EXCLUSIVE,
                          MdlObjectDomain::SEQUENCE);
  }
  for (const ExtendedStatDef& ext : table.extended_stats) {
    targets->emplace_back(LockResourceKind::OBJECT, ext.schema_name,
                          ext.stat_name, RowLockMode::EXCLUSIVE,
                          MdlObjectDomain::STATISTIC);
  }
  if (table.IsPartitionedParent() || table.IsPartitionChild()) {
    for (const IndexCatalogEntry& idx : table.indexes) {
      targets->emplace_back(LockResourceKind::OBJECT, idx.schema_name,
                            idx.index_name, RowLockMode::ACCESS_EXCLUSIVE,
                            MdlObjectDomain::INDEX);
    }
  }
}

// Expands read/scan (`ACCESS_SHARE` / `SHARE`) `TABLE` MDL targets across
// parent-child declarative partition links so direct child reads pin their
// parent in `ACCESS_SHARE` (preventing concurrent `DROP`/`ALTER parent` while
// remaining compatible with `SHARE_UPDATE_EXCLUSIVE` sibling topology DDL) and
// parent reads cover every child partition in `ACCESS_SHARE`.
void ExpandPartitionReadClosure(const CatalogView& cat,
                                std::vector<MdlLockTarget>* targets,
                                bool expand_analyze_sue = false) {
  const size_t initial_size = targets->size();
  for (size_t i = 0; i < initial_size; ++i) {
    const MdlLockTarget t = (*targets)[i];
    if (t.domain != MdlObjectDomain::TABLE || t.name.empty()) {
      continue;
    }
    const bool is_analyze_sue =
        expand_analyze_sue && t.mode == RowLockMode::SHARE_UPDATE_EXCLUSIVE;
    if (t.mode != RowLockMode::ACCESS_SHARE && t.mode != RowLockMode::SHARE &&
        !is_analyze_sue) {
      continue;
    }

    const std::string_view sch =
        t.schema.empty() ? std::string_view{Catalog::kDefaultSchema}
                         : std::string_view{t.schema};
    if (sch == Catalog::kPgCatalogSchema) {
      continue;
    }

    auto tbl_res = cat.GetTable(sch, t.name);
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      continue;
    }
    const TableCatalogEntry& tbl = *tbl_res.value();

    if (tbl.IsPartitionChild()) {
      if (auto p_res = cat.GetTableById(tbl.parent_table_id);
          p_res.ok() && p_res.value() != nullptr) {
        targets->emplace_back(LockResourceKind::RELATION,
                              p_res.value()->schema_name,
                              p_res.value()->table_name,
                              RowLockMode::ACCESS_SHARE,
                              MdlObjectDomain::TABLE);
      }
    } else if (tbl.IsPartitionedParent()) {
      // `ANALYZE parent` takes `SHARE_UPDATE_EXCLUSIVE` on parent and must
      // propagate `SHARE_UPDATE_EXCLUSIVE` to every concrete child partition;
      // plain reads propagate `ACCESS_SHARE`.
      const RowLockMode child_mode =
          (t.mode == RowLockMode::SHARE_UPDATE_EXCLUSIVE)
              ? RowLockMode::SHARE_UPDATE_EXCLUSIVE
              : RowLockMode::ACCESS_SHARE;
      for (uint32_t cid : cat.GetChildPartitionIds(tbl.table_id)) {
        if (auto c_res = cat.GetTableById(cid);
            c_res.ok() && c_res.value() != nullptr) {
          targets->emplace_back(LockResourceKind::RELATION,
                                c_res.value()->schema_name,
                                c_res.value()->table_name, child_mode,
                                MdlObjectDomain::TABLE);
        }
      }
    }
  }
}

// When a historical `REPEATABLE READ` / `SERIALIZABLE` transaction resolves a
// table `(schema, name) -> table_id` in its visible snapshot whose
// `(schema, name)` changed in the latest committed catalog (e.g., concurrent
// `ALTER TABLE t RENAME TO t2`), also append `ACCESS_SHARE` MDL on
// `(latest_schema, latest_name)` looked up by immutable `table_id` strictly
// BEFORE `CanonicalizeMdlTargets()` sorts the lock set. This preserves global
// canonical lock order (zero deadlocks) while fencing concurrent `DROP TABLE`
// on the renamed table. (If `table_id` was already dropped in `latest`,
// `DeferredDropQueue` already pins its physical ranges until `safe_gc_ts >
// read_ts`.)
void AppendHistoricalRenamedTableMdl(const CatalogView& cat_view,
                                     std::vector<MdlLockTarget>* targets) {
  if (!cat_view || !cat_view.IsHistoricalSnapshot() ||
      cat_view.txn() == nullptr ||
      cat_view.txn()->isolation_level() == IsolationLevel::READ_COMMITTED) {
    return;
  }

  const CatalogView latest_view = cat_view.WithTxn(nullptr);
  const size_t initial_size = targets->size();
  for (size_t i = 0; i < initial_size; ++i) {
    const MdlLockTarget& t = (*targets)[i];
    if (t.domain != MdlObjectDomain::TABLE || t.name.empty()) {
      continue;
    }

    const std::string_view vis_schema =
        t.schema.empty() ? std::string_view{Catalog::kDefaultSchema}
                         : std::string_view{t.schema};
    if (vis_schema == Catalog::kPgCatalogSchema) {
      continue;
    }

    auto vis_tbl_res = cat_view.GetTable(vis_schema, t.name);
    if (!vis_tbl_res.ok() || vis_tbl_res.value() == nullptr) {
      continue;
    }

    const uint32_t tid = vis_tbl_res.value()->table_id;
    auto latest_tbl_res = latest_view.GetTableById(tid);
    if (!latest_tbl_res.ok() || latest_tbl_res.value() == nullptr) {
      continue;
    }

    const TableCatalogEntry& latest_tbl = *latest_tbl_res.value();
    const bool schema_changed = (latest_tbl.schema_name != vis_schema);
    const bool name_changed = (latest_tbl.table_name != t.name);
    if (schema_changed || name_changed) {
      // Do not touch `t` or `vis_schema` after mutating `targets`, because
      // `push_back` can reallocate the vector and invalidate references/views
      // into its elements.
      targets->emplace_back(LockResourceKind::RELATION, latest_tbl.schema_name,
                            latest_tbl.table_name, RowLockMode::ACCESS_SHARE,
                            MdlObjectDomain::TABLE);
      if (schema_changed &&
          latest_tbl.schema_name != Catalog::kPgCatalogSchema) {
        targets->emplace_back(LockResourceKind::OBJECT, latest_tbl.schema_name,
                              "", RowLockMode::SHARE, MdlObjectDomain::SCHEMA);
      }
    }
  }
}

}  // namespace

Status MetadataLockPlanner::AcquireMdlTargets(
    uint64_t owner_id, const std::vector<MdlLockTarget>& targets,
    const MdlExecContext& ctx) const {
  if (targets.empty()) {
    if (ctx.activity != nullptr) {
      if (Status st = ctx.activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  if (lock_manager_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "MetadataLockPlanner::AcquireMdlTargets called without Catalog or "
        "LockManager");
  }

  const size_t undo_mark = lock_manager_->CaptureUndoMark(owner_id);
  const uint32_t session_pid =
      (ctx.activity != nullptr) ? ctx.activity->pid() : ctx.session_pid;

  const CatalogView cat_view =
      ctx.catalog_view ? ctx.catalog_view : catalog_->View();
  for (const MdlLockTarget& target : targets) {
    const std::string_view schema_sv =
        target.schema.empty() ? std::string_view{Catalog::kDefaultSchema}
                              : std::string_view{target.schema};

    uint32_t table_id = 0;
    std::string mdl_key;
    if (target.domain == MdlObjectDomain::SCHEMA) {
      mdl_key = LockManager::EncodeSchemaMdlKey(schema_sv);
    } else if (target.domain == MdlObjectDomain::TABLE) {
      if (auto tbl_res = cat_view.GetTable(schema_sv, target.name);
          tbl_res.ok()) {
        table_id = tbl_res.value()->table_id;
      } else if (auto latest_res = catalog_->GetTable(schema_sv, target.name);
                 latest_res.ok()) {
        table_id = latest_res.value()->table_id;
      }
      mdl_key = LockManager::EncodeTableMdlKey(schema_sv, target.name);
    } else if (target.domain == MdlObjectDomain::INDEX) {
      if (auto idx_res = cat_view.GetIndex(schema_sv, target.name);
          idx_res.ok()) {
        table_id = idx_res.value().table_id;
      }
      mdl_key = LockManager::EncodeIndexMdlKey(schema_sv, target.name);
    } else if (target.domain == MdlObjectDomain::TYPE) {
      mdl_key = LockManager::EncodeTypeMdlKey(schema_sv, target.name);
    } else if (target.domain == MdlObjectDomain::STATISTIC) {
      mdl_key = LockManager::EncodeStatisticMdlKey(schema_sv, target.name);
    } else {
      mdl_key = LockManager::EncodeSequenceMdlKey(schema_sv, target.name);
    }

    auto acq_res = lock_manager_->Acquire(
        owner_id, session_pid, table_id, mdl_key, target.mode,
        LockWaitPolicy::BLOCK, ctx.activity, ctx.lock_timeout_ms, target.kind);
    if (!acq_res.ok()) {
      lock_manager_->RollbackToUndoMark(owner_id, undo_mark);
      // Kept at DEBUG for target-name forensics: `LockManager::AcquireInternal`
      // and `Session::LogQueryError` already emit WARN on 40P01/55P03, and
      // client 57014 cancels are routine.
      RSQL_LOG(TXN, DEBUG, "mdl_acquire_failed", KV("owner_id", owner_id),
               KV("table_id", table_id), KV("target", target.name),
               KV("mode", RowLockModeName(target.mode)),
               KV("timeout_ms", ctx.lock_timeout_ms),
               KV("sqlstate", acq_res.status().sql_state()));
      return acq_res.status();
    }
  }

  return Status::Ok();
}

Status MetadataLockPlanner::AcquireClosureMdl(
    uint64_t owner_id,
    const std::function<std::vector<MdlLockTarget>(const CatalogView&)>&
        compute_targets,
    std::string_view op_name, const MdlExecContext& ctx,
    std::vector<MdlLockTarget>* out_locked,
    uint64_t* out_verified_ddl_epoch) const {
  if (lock_manager_ == nullptr || catalog_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "MetadataLockPlanner::AcquireClosureMdl called without Catalog or "
        "LockManager");
  }

  const CatalogView cat_view =
      ctx.catalog_view ? ctx.catalog_view : catalog_->View();

  constexpr int kMaxClosureRetries = 8;
  for (int attempt = 0; attempt <= kMaxClosureRetries; ++attempt) {
    std::vector<MdlLockTarget> targets = compute_targets(cat_view);
    AppendHistoricalRenamedTableMdl(cat_view, &targets);
    CanonicalizeMdlTargets(&targets);

    const size_t undo_mark = lock_manager_->CaptureUndoMark(owner_id);
    if (Status acq_st = AcquireMdlTargets(owner_id, targets, ctx);
        !acq_st.ok()) {
      return acq_st;
    }

    // Sample `verified_ddl_epoch` strictly AFTER MDL grant and strictly BEFORE
    // re-evaluating `compute_targets(cat_view)`: waiters unblocked by a
    // committing DDL never starve, while any concurrent DDL committing during
    // or after verification is caught by the caller's post-snapshot epoch check.
    const uint64_t verified_ddl_epoch = cat_view.ddl_epoch();
    std::vector<MdlLockTarget> verify = compute_targets(cat_view);
    AppendHistoricalRenamedTableMdl(cat_view, &verify);
    CanonicalizeMdlTargets(&verify);
    if (verify == targets) {
      if (out_locked != nullptr) {
        *out_locked = std::move(targets);
      }
      if (out_verified_ddl_epoch != nullptr) {
        *out_verified_ddl_epoch = verified_ddl_epoch;
      }
      return Status::Ok();
    }

    lock_manager_->RollbackToUndoMark(owner_id, undo_mark);
    RSQL_LOG(TXN, DEBUG, "mdl_closure_retry", KV("op", op_name),
             KV("attempt", attempt + 1), KV("max_retries", kMaxClosureRetries),
             KV("targets", targets.size()));
  }

  RSQL_LOG(TXN, WARN, "mdl_closure_retry_exhausted", KV("op", op_name),
           KV("owner_id", owner_id), KV("retries", kMaxClosureRetries));
  return Status::Errorf(
      SqlState::SERIALIZATION_FAILURE,
      "could not serialize access due to concurrent DDL during {}", op_name);
}

Status MetadataLockPlanner::AcquireDropIndexMdl(
    uint64_t owner_id, const ast::DropIndexStmt& stmt,
    const MdlExecContext& ctx, uint64_t* out_verified_ddl_epoch) const {
  if (stmt.schema_name == "pg_catalog" || stmt.index_name.empty()) {
    if (out_verified_ddl_epoch != nullptr) {
      const CatalogView cat_view =
          ctx.catalog_view ? ctx.catalog_view : catalog_->View();
      *out_verified_ddl_epoch = cat_view.ddl_epoch();
    }
    return AcquireMdlTargets(owner_id, {}, ctx);
  }

  const RowLockMode child_mode =
      stmt.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;

  return AcquireClosureMdl(
      owner_id,
      [&](const CatalogView& cat) {
        std::vector<MdlLockTarget> targets;
        std::string resolved_schema = stmt.schema_name;
        if (resolved_schema.empty()) {
          if (auto idx_r = cat.ResolveIndex("", stmt.index_name); idx_r.ok()) {
            resolved_schema = idx_r.value().schema_name;
          } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
            resolved_schema = cr.value();
          } else {
            resolved_schema = Catalog::kDefaultSchema;
          }
        }
        targets.emplace_back(LockResourceKind::OBJECT, resolved_schema,
                             stmt.index_name, RowLockMode::EXCLUSIVE,
                             MdlObjectDomain::INDEX);
        if (auto idx_res = cat.GetIndex(resolved_schema, stmt.index_name);
            idx_res.ok()) {
          if (auto tbl_res = cat.GetTableById(idx_res.value().table_id);
              tbl_res.ok()) {
            const auto& owner = *tbl_res.value();
            targets.emplace_back(LockResourceKind::RELATION, owner.schema_name,
                                 owner.table_name, RowLockMode::EXCLUSIVE,
                                 MdlObjectDomain::TABLE);
            if (owner.IsPartitionedParent()) {
              const uint32_t parent_idx_id = idx_res.value().index_id;
              for (uint32_t cid : cat.GetChildPartitionIds(owner.table_id)) {
                if (auto c_res = cat.GetTableById(cid);
                    c_res.ok() && c_res.value() != nullptr) {
                  const TableCatalogEntry& child = *c_res.value();
                  targets.emplace_back(LockResourceKind::RELATION,
                                       child.schema_name, child.table_name,
                                       RowLockMode::ACCESS_EXCLUSIVE,
                                       MdlObjectDomain::TABLE);
                  for (const IndexCatalogEntry& cidx : child.indexes) {
                    if (cidx.parent_index_id == parent_idx_id) {
                      targets.emplace_back(LockResourceKind::OBJECT,
                                           cidx.schema_name, cidx.index_name,
                                           RowLockMode::ACCESS_EXCLUSIVE,
                                           MdlObjectDomain::INDEX);
                    }
                  }
                }
              }
            }
            for (const auto& [child_tbl, fk] :
                 cat.ListReferencingForeignKeys(owner.table_id)) {
              (void)fk;
              targets.emplace_back(
                  LockResourceKind::RELATION, child_tbl->schema_name,
                  child_tbl->table_name, child_mode, MdlObjectDomain::TABLE);
            }
          }
        }
        AppendSchemaShareMdlForObjects(&targets);
        return targets;
      },
      "DROP INDEX", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
}

Status MetadataLockPlanner::AcquireDropTableMdl(
    uint64_t owner_id, const ast::DropTableStmt& stmt,
    const MdlExecContext& ctx, uint64_t* out_verified_ddl_epoch) const {
  std::vector<ast::TableRef> refs = stmt.targets;
  if (refs.empty() && !stmt.table_name.empty()) {
    refs.push_back(ast::TableRef{stmt.schema_name, stmt.table_name, {}});
  }
  if (refs.empty()) {
    if (out_verified_ddl_epoch != nullptr) {
      const CatalogView cat_view =
          ctx.catalog_view ? ctx.catalog_view : catalog_->View();
      *out_verified_ddl_epoch = cat_view.ddl_epoch();
    }
    return AcquireMdlTargets(owner_id, {}, ctx);
  }

  const RowLockMode child_mode =
      stmt.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;

  return AcquireClosureMdl(
      owner_id,
      [&](const CatalogView& cat) {
        std::vector<MdlLockTarget> targets;
        std::vector<uint32_t> root_tids;
        for (const ast::TableRef& ref : refs) {
          if (ref.schema_name == "pg_catalog" || ref.table_name.empty()) {
            continue;
          }
          const std::string resolved_schema =
              ResolveRelationLookupSchema(cat, ref.schema_name, ref.table_name);
          targets.emplace_back(LockResourceKind::RELATION, resolved_schema,
                               ref.table_name, RowLockMode::EXCLUSIVE,
                               MdlObjectDomain::TABLE);
          if (auto tbl_res = cat.GetTable(resolved_schema, ref.table_name);
              tbl_res.ok()) {
            const TableCatalogEntry& tbl = *tbl_res.value();
            const uint32_t tid = tbl.table_id;
            root_tids.push_back(tid);
            AppendTableOwnedResourcesMdl(cat, tbl, &targets);

            // Direct `DROP TABLE child` acquires `SHARE_UPDATE_EXCLUSIVE` on
            // `parent` (bumping `parent.topology_epoch` without blocking
            // sibling DML). `DROP TABLE parent` cascades `ACCESS_EXCLUSIVE`
            // across every attached child partition and its owned resources.
            if (tbl.IsPartitionChild()) {
              if (auto p_res = cat.GetTableById(tbl.parent_table_id);
                  p_res.ok() && p_res.value() != nullptr) {
                targets.emplace_back(LockResourceKind::RELATION,
                                     p_res.value()->schema_name,
                                     p_res.value()->table_name,
                                     RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                                     MdlObjectDomain::TABLE);
              }
            } else if (tbl.IsPartitionedParent()) {
              for (uint32_t cid : cat.GetChildPartitionIds(tid)) {
                if (auto c_res = cat.GetTableById(cid);
                    c_res.ok() && c_res.value() != nullptr) {
                  const TableCatalogEntry& child = *c_res.value();
                  root_tids.push_back(child.table_id);
                  targets.emplace_back(LockResourceKind::RELATION,
                                       child.schema_name, child.table_name,
                                       RowLockMode::ACCESS_EXCLUSIVE,
                                       MdlObjectDomain::TABLE);
                  AppendTableOwnedResourcesMdl(cat, child, &targets);
                  for (const auto& [fk_child, fk] :
                       cat.ListReferencingForeignKeys(child.table_id)) {
                    (void)fk;
                    targets.emplace_back(LockResourceKind::RELATION,
                                         fk_child->schema_name,
                                         fk_child->table_name, child_mode,
                                         MdlObjectDomain::TABLE);
                  }
                }
              }
            }

            for (const auto& [child_tbl, fk] :
                 cat.ListReferencingForeignKeys(tid)) {
              (void)fk;
              targets.emplace_back(
                  LockResourceKind::RELATION, child_tbl->schema_name,
                  child_tbl->table_name, child_mode, MdlObjectDomain::TABLE);
            }
          }
        }
        ExpandDependentViewsClosure(cat, root_tids, {}, child_mode, &targets);
        AppendSchemaShareMdlForObjects(&targets);
        return targets;
      },
      "DROP TABLE", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
}

Status MetadataLockPlanner::AcquireSequenceMdl(
    uint64_t owner_id, const ast::Statement& stmt, const MdlExecContext& ctx,
    uint64_t* out_verified_ddl_epoch) const {
  std::string raw_schema;
  std::string seq_name;
  std::string new_owner_schema;
  std::string new_owner_table;

  if (stmt.kind == ast::StmtKind::ALTER_SEQUENCE) {
    const auto& s = static_cast<const ast::AlterSequenceStmt&>(stmt);
    raw_schema = s.schema_name;
    seq_name = s.seq_name;
    if (s.options.has_owned_by && !s.options.owned_by_none &&
        !s.options.owned_by_table.empty()) {
      new_owner_schema = s.options.owned_by_schema.empty()
                             ? raw_schema
                             : s.options.owned_by_schema;
      new_owner_table = s.options.owned_by_table;
    }
  } else if (stmt.kind == ast::StmtKind::DROP_SEQUENCE) {
    const auto& s = static_cast<const ast::DropSequenceStmt&>(stmt);
    raw_schema = s.schema_name;
    seq_name = s.seq_name;
  } else {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MetadataLockPlanner::AcquireSequenceMdl called with "
                         "non-sequence statement");
  }

  if (raw_schema == "pg_catalog" || seq_name.empty()) {
    if (out_verified_ddl_epoch != nullptr) {
      const CatalogView cat_view =
          ctx.catalog_view ? ctx.catalog_view : catalog_->View();
      *out_verified_ddl_epoch = cat_view.ddl_epoch();
    }
    return AcquireMdlTargets(owner_id, {}, ctx);
  }
  if (lock_manager_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "MetadataLockPlanner::AcquireSequenceMdl called without LockManager");
  }

  return AcquireClosureMdl(
      owner_id,
      [&](const CatalogView& cat) {
        std::string norm_schema = raw_schema;
        if (norm_schema.empty()) {
          if (auto rel_r = cat.ResolveRelation("", seq_name);
              rel_r.ok() && rel_r.value().kind != ResolvedRelationKind::NONE &&
              rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
            norm_schema = rel_r.value().schema_name;
          } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
            norm_schema = cr.value();
          } else {
            norm_schema = Catalog::kDefaultSchema;
          }
        }

        std::vector<MdlLockTarget> targets;
        targets.emplace_back(LockResourceKind::OBJECT, norm_schema, seq_name,
                             RowLockMode::EXCLUSIVE, MdlObjectDomain::SEQUENCE);
        if (auto seq_res = cat.GetSequence(norm_schema, seq_name);
            seq_res.ok() && seq_res.value().owned_by_table_id != 0) {
          if (auto tbl_res =
                  cat.GetTableById(seq_res.value().owned_by_table_id);
              tbl_res.ok()) {
            targets.emplace_back(LockResourceKind::RELATION,
                                 tbl_res.value()->schema_name,
                                 tbl_res.value()->table_name,
                                 RowLockMode::SHARE, MdlObjectDomain::TABLE);
          }
        }
        if (!new_owner_table.empty() && new_owner_schema != "pg_catalog") {
          std::string own_sch =
              new_owner_schema.empty() ? norm_schema : new_owner_schema;
          targets.emplace_back(LockResourceKind::RELATION, own_sch,
                               new_owner_table, RowLockMode::SHARE,
                               MdlObjectDomain::TABLE);
        }
        AppendSchemaShareMdlForObjects(&targets);
        return targets;
      },
      "sequence DDL", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
}

Status MetadataLockPlanner::AcquireStatementMdl(
    uint64_t owner_id, const ast::Statement& stmt, const MdlExecContext& ctx,
    bool force_share, std::vector<MdlLockTarget>* out_locked,
    uint64_t* out_verified_ddl_epoch) const {
  // Unwrap `EXPLAIN [ANALYZE] <inner>` so `EXPLAIN [ANALYZE]` over DML,
  // `COPY`, or `ANALYZE` targeting a partitioned parent runs the exact same
  // parent->child partition & FK MDL closure expansion as executing `<inner>`
  // directly.
  if (stmt.kind == ast::StmtKind::EXPLAIN) {
    const auto& exp = static_cast<const ast::ExplainStmt&>(stmt);
    if (exp.inner != nullptr) {
      return AcquireStatementMdl(owner_id, *exp.inner, ctx, force_share,
                                 out_locked, out_verified_ddl_epoch);
    }
  }
  // Shared transitive closure helper: given initial composite `type_id`s, adds
  // `dep_mode` MDL targets for all dependent composite types (transitively) and
  // all dependent views (transitively via `ExpandDependentViewsClosure`).
  auto expand_dependent_types_and_views =
      [&](const CatalogView& cat, std::unordered_set<uint32_t> target_type_ids,
          RowLockMode dep_mode, std::vector<MdlLockTarget>* targets) {
        if (target_type_ids.empty()) {
          return;
        }
        bool grew = true;
        while (grew) {
          grew = false;
          for (const auto& ct : cat.ListCompositeTypes()) {
            if (ct == nullptr || target_type_ids.contains(ct->type_id)) {
              continue;
            }
            bool refs = false;
            std::function<void(const LogicalType&)> scan =
                [&](const LogicalType& t) {
                  if (refs)
                    return;
                  if (t.id == TypeId::ARRAY) {
                    scan(t.ArrayElemType());
                  } else if (t.id == TypeId::STRUCT) {
                    const auto* si = t.GetStructInfo();
                    if (si != nullptr) {
                      if (si->type_oid != 0 &&
                          target_type_ids.contains(si->type_oid)) {
                        refs = true;
                        return;
                      }
                      for (const StructField& f : si->fields) {
                        scan(f.type);
                      }
                    }
                  }
                };
            for (const StructField& f : ct->fields) {
              scan(f.type);
            }
            if (refs) {
              target_type_ids.insert(ct->type_id);
              targets->emplace_back(LockResourceKind::OBJECT, ct->schema_name,
                                    ct->type_name, dep_mode,
                                    MdlObjectDomain::TYPE);
              grew = true;
            }
          }
        }

        std::vector<uint32_t> dep_vids;
        for (const auto& v : cat.ListViews()) {
          if (v == nullptr)
            continue;
          bool refs = false;
          for (uint32_t tid : v->dep_type_ids) {
            if (target_type_ids.contains(tid)) {
              refs = true;
              break;
            }
          }
          if (!refs) {
            std::function<void(const LogicalType&)> scan_col =
                [&](const LogicalType& t) {
                  if (refs)
                    return;
                  if (t.id == TypeId::ARRAY) {
                    scan_col(t.ArrayElemType());
                  } else if (t.id == TypeId::STRUCT) {
                    const auto* si = t.GetStructInfo();
                    if (si != nullptr) {
                      if (si->type_oid != 0 &&
                          target_type_ids.contains(si->type_oid)) {
                        refs = true;
                        return;
                      }
                      for (const StructField& f : si->fields) {
                        scan_col(f.type);
                      }
                    }
                  }
                };
            for (const ViewColumnDef& vc : v->columns) {
              scan_col(vc.type);
            }
          }
          if (refs) {
            targets->emplace_back(LockResourceKind::RELATION, v->schema_name,
                                  v->view_name, dep_mode,
                                  MdlObjectDomain::TABLE);
            dep_vids.push_back(v->view_id);
          }
        }
        if (!dep_vids.empty()) {
          ExpandDependentViewsClosure(cat, {}, dep_vids, dep_mode, targets);
        }
      };

  if (!force_share) {
    if (stmt.kind == ast::StmtKind::DROP_SCHEMA) {
      const auto& s = static_cast<const ast::DropSchemaStmt&>(stmt);
      const RowLockMode dep_mode =
          s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets;
            std::vector<uint32_t> root_tids;
            std::vector<uint32_t> root_vids;
            std::vector<uint32_t> root_mvids;
            std::unordered_set<uint32_t> root_type_ids;

            for (const std::string& sch : s.schema_names) {
              if (sch.empty() || sch == Catalog::kPgCatalogSchema) {
                continue;
              }
              targets.emplace_back(LockResourceKind::OBJECT, sch, "",
                                   RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::SCHEMA);
              for (const auto& tbl : cat.ListTablesInSchema(sch)) {
                targets.emplace_back(LockResourceKind::RELATION,
                                     tbl->schema_name, tbl->table_name,
                                     RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TABLE);
                root_tids.push_back(tbl->table_id);
                for (const auto& [child_tbl, fk] :
                     cat.ListReferencingForeignKeys(tbl->table_id)) {
                  (void)fk;
                  targets.emplace_back(
                      LockResourceKind::RELATION, child_tbl->schema_name,
                      child_tbl->table_name, dep_mode, MdlObjectDomain::TABLE);
                }
              }
              for (const auto& view : cat.ListViewsInSchema(sch)) {
                targets.emplace_back(LockResourceKind::RELATION,
                                     view->schema_name, view->view_name,
                                     RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TABLE);
                root_vids.push_back(view->view_id);
              }
              for (const auto& mv : cat.ListMaterializedViewsInSchema(sch)) {
                if (mv == nullptr) {
                  continue;
                }
                targets.emplace_back(LockResourceKind::RELATION,
                                     mv->schema_name, mv->view_name,
                                     RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TABLE);
                root_mvids.push_back(mv->matview_id);
                AppendMatviewBackingTableMdl(cat, *mv,
                                             RowLockMode::ACCESS_EXCLUSIVE,
                                             &targets);
              }
              for (const SequenceCatalogEntry& seq :
                   cat.ListSequencesInSchema(sch)) {
                targets.emplace_back(LockResourceKind::OBJECT, seq.schema_name,
                                     seq.seq_name, RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::SEQUENCE);
              }
              for (const auto& ct : cat.ListCompositeTypesInSchema(sch)) {
                if (ct == nullptr)
                  continue;
                targets.emplace_back(LockResourceKind::OBJECT, ct->schema_name,
                                     ct->type_name, RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TYPE);
                root_type_ids.insert(ct->type_id);
              }
              // Lock any cross-schema tables owning extended statistics in
              // `sch` plus those statistics objects in canonical order.
              for (const auto& ext_tbl :
                   cat.ListTablesWithExtendedStatsInSchema(sch)) {
                if (ext_tbl == nullptr)
                  continue;
                targets.emplace_back(LockResourceKind::RELATION,
                                     ext_tbl->schema_name, ext_tbl->table_name,
                                     dep_mode, MdlObjectDomain::TABLE);
                for (const ExtendedStatDef& ext : ext_tbl->extended_stats) {
                  if (ext.schema_name == sch) {
                    targets.emplace_back(LockResourceKind::OBJECT,
                                         ext.schema_name, ext.stat_name,
                                         RowLockMode::EXCLUSIVE,
                                         MdlObjectDomain::STATISTIC);
                  }
                }
              }
            }

            ExpandDependentViewsClosure(cat, root_tids, root_vids, dep_mode,
                                        &targets, root_mvids);
            expand_dependent_types_and_views(cat, std::move(root_type_ids),
                                             dep_mode, &targets);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "DROP SCHEMA", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::ALTER_SCHEMA) {
      const auto& s = static_cast<const ast::AlterSchemaStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets;
            if (!s.old_name.empty() &&
                s.old_name != Catalog::kPgCatalogSchema) {
              targets.emplace_back(LockResourceKind::OBJECT, s.old_name, "",
                                   RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::SCHEMA);
              std::vector<uint32_t> root_tids;
              std::vector<uint32_t> root_vids;
              std::vector<uint32_t> root_mvids;
              std::unordered_set<uint32_t> root_type_ids;
              for (const auto& tbl : cat.ListTablesInSchema(s.old_name)) {
                targets.emplace_back(LockResourceKind::RELATION,
                                     tbl->schema_name, tbl->table_name,
                                     RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TABLE);
                root_tids.push_back(tbl->table_id);
              }
              for (const auto& view : cat.ListViewsInSchema(s.old_name)) {
                targets.emplace_back(LockResourceKind::RELATION,
                                     view->schema_name, view->view_name,
                                     RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TABLE);
                root_vids.push_back(view->view_id);
              }
              for (const auto& mv :
                   cat.ListMaterializedViewsInSchema(s.old_name)) {
                if (mv == nullptr) {
                  continue;
                }
                targets.emplace_back(LockResourceKind::RELATION,
                                     mv->schema_name, mv->view_name,
                                     RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TABLE);
                root_mvids.push_back(mv->matview_id);
              }
              for (const SequenceCatalogEntry& seq :
                   cat.ListSequencesInSchema(s.old_name)) {
                targets.emplace_back(LockResourceKind::OBJECT, seq.schema_name,
                                     seq.seq_name, RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::SEQUENCE);
              }
              for (const auto& ct :
                   cat.ListCompositeTypesInSchema(s.old_name)) {
                if (ct == nullptr)
                  continue;
                targets.emplace_back(LockResourceKind::OBJECT, ct->schema_name,
                                     ct->type_name, RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TYPE);
                root_type_ids.insert(ct->type_id);
              }
              for (const auto& ext_tbl :
                   cat.ListTablesWithExtendedStatsInSchema(s.old_name)) {
                if (ext_tbl == nullptr)
                  continue;
                targets.emplace_back(LockResourceKind::RELATION,
                                     ext_tbl->schema_name, ext_tbl->table_name,
                                     RowLockMode::EXCLUSIVE,
                                     MdlObjectDomain::TABLE);
                for (const ExtendedStatDef& ext : ext_tbl->extended_stats) {
                  if (ext.schema_name == s.old_name) {
                    targets.emplace_back(LockResourceKind::OBJECT,
                                         ext.schema_name, ext.stat_name,
                                         RowLockMode::EXCLUSIVE,
                                         MdlObjectDomain::STATISTIC);
                    if (!s.new_name.empty() &&
                        s.new_name != Catalog::kPgCatalogSchema) {
                      targets.emplace_back(
                          LockResourceKind::OBJECT, s.new_name, ext.stat_name,
                          RowLockMode::EXCLUSIVE, MdlObjectDomain::STATISTIC);
                    }
                  }
                }
              }
              ExpandDependentViewsClosure(cat, root_tids, root_vids,
                                          RowLockMode::SHARE, &targets,
                                          root_mvids);
              expand_dependent_types_and_views(cat, std::move(root_type_ids),
                                               RowLockMode::SHARE, &targets);
            }
            if (!s.new_name.empty() &&
                s.new_name != Catalog::kPgCatalogSchema) {
              targets.emplace_back(LockResourceKind::OBJECT, s.new_name, "",
                                   RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::SCHEMA);
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "ALTER SCHEMA", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::DROP_TYPE) {
      const auto& s = static_cast<const ast::DropTypeStmt&>(stmt);
      const RowLockMode dep_mode =
          s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets;
            std::unordered_set<uint32_t> target_type_ids;
            for (const ast::TableRef& ref : s.targets) {
              if (ref.schema_name == Catalog::kPgCatalogSchema ||
                  ref.table_name.empty()) {
                continue;
              }
              std::string sch = ref.schema_name;
              if (auto ct_res = cat.ResolveCompositeType(sch, ref.table_name);
                  ct_res.ok() && ct_res.value() != nullptr) {
                sch = ct_res.value()->schema_name;
                target_type_ids.insert(ct_res.value()->type_id);
              } else if (sch.empty()) {
                auto create_res = cat.ResolveCreationSchema("");
                sch = create_res.ok() ? create_res.value()
                                      : std::string(Catalog::kDefaultSchema);
              }
              targets.emplace_back(LockResourceKind::OBJECT, sch,
                                   ref.table_name, RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::TYPE);
            }
            expand_dependent_types_and_views(cat, std::move(target_type_ids),
                                             dep_mode, &targets);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "DROP TYPE", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::DROP_VIEW) {
      const auto& s = static_cast<const ast::DropViewStmt&>(stmt);
      const RowLockMode dep_mode =
          s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets;
            std::vector<uint32_t> root_vids;
            for (const ast::TableRef& ref : s.targets) {
              if (ref.schema_name == Catalog::kPgCatalogSchema ||
                  ref.table_name.empty()) {
                continue;
              }
              std::string resolved_schema = ref.schema_name;
              if (resolved_schema.empty()) {
                if (auto rel_r = cat.ResolveRelation("", ref.table_name);
                    rel_r.ok() &&
                    rel_r.value().kind != ResolvedRelationKind::NONE &&
                    rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
                  resolved_schema = rel_r.value().schema_name;
                } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                  resolved_schema = cr.value();
                } else {
                  resolved_schema = Catalog::kDefaultSchema;
                }
              }
              targets.emplace_back(LockResourceKind::RELATION, resolved_schema,
                                   ref.table_name, RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::TABLE);
              if (auto vres = cat.GetView(resolved_schema, ref.table_name);
                  vres.ok()) {
                root_vids.push_back(vres.value()->view_id);
              }
            }
            ExpandDependentViewsClosure(cat, {}, root_vids, dep_mode, &targets);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "DROP VIEW", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::ALTER_VIEW) {
      const auto& s = static_cast<const ast::AlterViewStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, cat);
            std::string resolved_schema = s.schema_name;
            if (resolved_schema.empty()) {
              if (auto rel_r = cat.ResolveRelation("", s.view_name);
                  rel_r.ok() &&
                  rel_r.value().kind == ResolvedRelationKind::VIEW) {
                resolved_schema = rel_r.value().schema_name;
              }
            }
            if (!resolved_schema.empty()) {
              if (auto vres = cat.GetView(resolved_schema, s.view_name);
                  vres.ok()) {
                ExpandDependentViewsClosure(cat, {}, {vres.value()->view_id},
                                            RowLockMode::SHARE, &targets);
              }
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "ALTER VIEW", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::CREATE_MATERIALIZED_VIEW) {
      const auto& s =
          static_cast<const ast::CreateMaterializedViewStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, cat);
            const std::string mv_schema =
                s.schema_name.empty()
                    ? (cat.ResolveCreationSchema("").ok()
                           ? cat.ResolveCreationSchema("").value()
                           : std::string(Catalog::kDefaultSchema))
                    : s.schema_name;

            // Serialize lazy first-time `pg_rocksql_internal` creation under
            // `EXCLUSIVE` schema MDL when the schema does not exist yet.
            if (!cat.SchemaExists(Catalog::kInternalSchemaName)) {
              targets.emplace_back(LockResourceKind::OBJECT,
                                   Catalog::kInternalSchemaName, "",
                                   RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::SCHEMA);
            }

            // Upgrade referenced base source table(s) (and their child
            // partitions) to `SHARE_ROW_EXCLUSIVE` so every in-flight DML
            // drains cleanly before the Continuous Aggregate starts tracking
            // dirty buckets.
            const size_t base_count = targets.size();
            for (size_t i = 0; i < base_count; ++i) {
              MdlLockTarget& t = targets[i];
              if (t.domain != MdlObjectDomain::TABLE || t.name.empty()) {
                continue;
              }
              const std::string_view sch =
                  t.schema.empty() ? std::string_view{Catalog::kDefaultSchema}
                                   : std::string_view{t.schema};
              if (sch == mv_schema && t.name == s.mv_name) {
                continue;
              }
              if (t.mode == RowLockMode::ACCESS_SHARE ||
                  t.mode == RowLockMode::SHARE) {
                t.mode = RowLockMode::SHARE_ROW_EXCLUSIVE;
                if (auto tbl_res = cat.GetTable(sch, t.name);
                    tbl_res.ok() && tbl_res.value() != nullptr &&
                    tbl_res.value()->IsPartitionedParent()) {
                  for (uint32_t cid :
                       cat.GetChildPartitionIds(tbl_res.value()->table_id)) {
                    if (auto c_res = cat.GetTableById(cid);
                        c_res.ok() && c_res.value() != nullptr) {
                      targets.emplace_back(
                          LockResourceKind::RELATION,
                          c_res.value()->schema_name,
                          c_res.value()->table_name,
                          RowLockMode::SHARE_ROW_EXCLUSIVE,
                          MdlObjectDomain::TABLE);
                    }
                  }
                }
              }
            }

            ExpandViewReadClosure(cat, &targets);
            ExpandPartitionReadClosure(cat, &targets);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "CREATE MATERIALIZED VIEW", ctx, /*out_locked=*/nullptr,
          out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::REFRESH_MATERIALIZED_VIEW) {
      // `ContinuousAggManager` manages per-chunk canonical `AcquireClosureMdl`
      // strictly outside explicit user transactions so each chunk acquires a
      // fresh snapshot and releases locks between chunks.
      if (out_verified_ddl_epoch != nullptr) {
        const CatalogView cat_view =
            ctx.catalog_view ? ctx.catalog_view : catalog_->View();
        *out_verified_ddl_epoch = cat_view.ddl_epoch();
      }
      return AcquireMdlTargets(owner_id, {}, ctx);
    }

    if (stmt.kind == ast::StmtKind::ALTER_MATERIALIZED_VIEW) {
      const auto& s = static_cast<const ast::AlterMaterializedViewStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, cat);
            const std::string resolved_schema =
                ResolveRelationLookupSchema(cat, s.schema_name, s.mv_name);
            if (auto mv_res =
                    cat.GetMaterializedView(resolved_schema, s.mv_name);
                mv_res.ok() && mv_res.value() != nullptr) {
              AppendMatviewBackingTableMdl(
                  cat, *mv_res.value(), RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                  &targets);
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "ALTER MATERIALIZED VIEW", ctx, /*out_locked=*/nullptr,
          out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::RENAME_MATERIALIZED_VIEW) {
      const auto& s =
          static_cast<const ast::RenameMaterializedViewStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, cat);
            const std::string resolved_schema =
                ResolveRelationLookupSchema(cat, s.schema_name, s.mv_name);
            if (auto mv_res =
                    cat.GetMaterializedView(resolved_schema, s.mv_name);
                mv_res.ok() && mv_res.value() != nullptr) {
              ExpandDependentViewsClosure(cat, {}, {}, RowLockMode::SHARE,
                                          &targets,
                                          {mv_res.value()->matview_id});
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "RENAME MATERIALIZED VIEW", ctx, /*out_locked=*/nullptr,
          out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::DROP_MATERIALIZED_VIEW) {
      const auto& s = static_cast<const ast::DropMaterializedViewStmt&>(stmt);
      const RowLockMode dep_mode =
          s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets;
            std::vector<uint32_t> root_mvids;
            for (const ast::TableRef& ref : s.targets) {
              if (ref.schema_name == Catalog::kPgCatalogSchema ||
                  ref.table_name.empty()) {
                continue;
              }
              const std::string resolved_schema = ResolveRelationLookupSchema(
                  cat, ref.schema_name, ref.table_name);
              targets.emplace_back(LockResourceKind::RELATION, resolved_schema,
                                   ref.table_name, RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::TABLE);
              if (auto mv_res =
                      cat.GetMaterializedView(resolved_schema, ref.table_name);
                  mv_res.ok() && mv_res.value() != nullptr) {
                const MaterializedViewCatalogEntry& mv = *mv_res.value();
                root_mvids.push_back(mv.matview_id);
                AppendMatviewBackingTableMdl(
                    cat, mv, RowLockMode::ACCESS_EXCLUSIVE, &targets);
                if (auto src_res = cat.GetTableById(mv.source_table_id);
                    src_res.ok() && src_res.value() != nullptr) {
                  targets.emplace_back(
                      LockResourceKind::RELATION, src_res.value()->schema_name,
                      src_res.value()->table_name, RowLockMode::ACCESS_SHARE,
                      MdlObjectDomain::TABLE);
                }
              }
            }
            ExpandDependentViewsClosure(cat, {}, {}, dep_mode, &targets,
                                        root_mvids);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "DROP MATERIALIZED VIEW", ctx, /*out_locked=*/nullptr,
          out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::DROP_INDEX) {
      return AcquireDropIndexMdl(owner_id,
                                 static_cast<const ast::DropIndexStmt&>(stmt),
                                 ctx, out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::CREATE_STATISTICS) {
      const auto& s = static_cast<const ast::CreateStatisticsStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets;
            std::string tbl_schema = s.table_schema;
            if (tbl_schema.empty()) {
              if (auto rel_r = cat.ResolveRelation("", s.table_name);
                  rel_r.ok() &&
                  rel_r.value().kind != ResolvedRelationKind::NONE &&
                  rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
                tbl_schema = rel_r.value().schema_name;
              } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                tbl_schema = cr.value();
              } else {
                tbl_schema = Catalog::kDefaultSchema;
              }
            }

            if (tbl_schema != Catalog::kPgCatalogSchema &&
                !s.table_name.empty()) {
              targets.emplace_back(
                  LockResourceKind::RELATION, tbl_schema, s.table_name,
                  RowLockMode::SHARE_UPDATE_EXCLUSIVE, MdlObjectDomain::TABLE);
            }

            // For anonymous `CREATE STATISTICS ON c1, c2 FROM t`, synthesize
            // the first unused name inside the peek-lock-verify closure so
            // `(SCHEMA SHARE) < (TABLE EX) < (STATISTIC EX)` is acquired
            // atomically without TOCTOU or Catalog-internal locking.
            std::string stat_schema = s.schema_name;
            std::string stat_name = s.stat_name;
            if (stat_name.empty()) {
              stat_schema = tbl_schema;
              stat_name = cat.SynthesizeAnonymousStatName(
                  stat_schema, s.table_name, s.column_names);
            } else if (stat_schema.empty()) {
              if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                stat_schema = cr.value();
              } else {
                stat_schema = Catalog::kDefaultSchema;
              }
            }

            if (stat_schema != Catalog::kPgCatalogSchema &&
                !stat_name.empty()) {
              targets.emplace_back(LockResourceKind::OBJECT, stat_schema,
                                   stat_name, RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::STATISTIC);
            }

            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "CREATE STATISTICS", ctx, /*out_locked=*/nullptr,
          out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::DROP_STATISTICS) {
      const auto& s = static_cast<const ast::DropStatisticsStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets;
            for (const ast::TableRef& ref : s.targets) {
              if (ref.schema_name == Catalog::kPgCatalogSchema ||
                  ref.table_name.empty()) {
                continue;
              }
              std::string resolved_schema = ref.schema_name;
              if (auto res =
                      cat.ResolveExtendedStat(ref.schema_name, ref.table_name);
                  res.ok()) {
                resolved_schema = res.value().def.schema_name;
                if (auto tbl_r = cat.GetTableById(res.value().table_id);
                    tbl_r.ok() && tbl_r.value() != nullptr) {
                  targets.emplace_back(LockResourceKind::RELATION,
                                       tbl_r.value()->schema_name,
                                       tbl_r.value()->table_name,
                                       RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                                       MdlObjectDomain::TABLE);
                }
              } else if (resolved_schema.empty()) {
                if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                  resolved_schema = cr.value();
                } else {
                  resolved_schema = Catalog::kDefaultSchema;
                }
              }

              targets.emplace_back(LockResourceKind::OBJECT, resolved_schema,
                                   ref.table_name, RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::STATISTIC);
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "DROP STATISTICS", ctx, /*out_locked=*/nullptr,
          out_verified_ddl_epoch);
    }
    if (stmt.kind == ast::StmtKind::DROP_TABLE) {
      return AcquireDropTableMdl(owner_id,
                                 static_cast<const ast::DropTableStmt&>(stmt),
                                 ctx, out_verified_ddl_epoch);
    }
    if (stmt.kind == ast::StmtKind::ALTER_SEQUENCE ||
        stmt.kind == ast::StmtKind::DROP_SEQUENCE) {
      return AcquireSequenceMdl(owner_id, stmt, ctx, out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::TRUNCATE) {
      const auto& s = static_cast<const ast::TruncateStmt&>(stmt);
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets;
            std::unordered_set<uint32_t> visited_tids;
            std::vector<uint32_t> queue;

            for (const ast::TableRef& ref : s.targets) {
              if (ref.schema_name == "pg_catalog" || ref.table_name.empty()) {
                continue;
              }
              std::string norm_schema = ref.schema_name;
              if (norm_schema.empty()) {
                if (auto rel_r = cat.ResolveRelation("", ref.table_name);
                    rel_r.ok() &&
                    rel_r.value().kind != ResolvedRelationKind::NONE &&
                    rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
                  norm_schema = rel_r.value().schema_name;
                } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                  norm_schema = cr.value();
                } else {
                  norm_schema = Catalog::kDefaultSchema;
                }
              }
              targets.emplace_back(LockResourceKind::RELATION, norm_schema,
                                   ref.table_name, RowLockMode::EXCLUSIVE,
                                   MdlObjectDomain::TABLE);
              if (auto tbl_res = cat.GetTable(norm_schema, ref.table_name);
                  tbl_res.ok() &&
                  visited_tids.insert(tbl_res.value()->table_id).second) {
                queue.push_back(tbl_res.value()->table_id);
              }
            }

            for (size_t qi = 0; qi < queue.size(); ++qi) {
              const uint32_t tid = queue[qi];
              if (auto t_res = cat.GetTableById(tid);
                  t_res.ok() && t_res.value() != nullptr &&
                  t_res.value()->IsPartitionedParent()) {
                for (uint32_t cid : cat.GetChildPartitionIds(tid)) {
                  if (auto c_res = cat.GetTableById(cid);
                      c_res.ok() && c_res.value() != nullptr) {
                    targets.emplace_back(LockResourceKind::RELATION,
                                         c_res.value()->schema_name,
                                         c_res.value()->table_name,
                                         RowLockMode::ACCESS_EXCLUSIVE,
                                         MdlObjectDomain::TABLE);
                    if (visited_tids.insert(cid).second) {
                      queue.push_back(cid);
                    }
                  }
                }
              }
              if (s.restart_identity) {
                for (const SequenceCatalogEntry& seq :
                     cat.ListOwnedSequences(tid)) {
                  targets.emplace_back(
                      LockResourceKind::OBJECT, seq.schema_name, seq.seq_name,
                      RowLockMode::EXCLUSIVE, MdlObjectDomain::SEQUENCE);
                }
              }
              for (const auto& [child_tbl, fk] :
                   cat.ListReferencingForeignKeys(tid)) {
                (void)fk;
                targets.emplace_back(
                    LockResourceKind::RELATION, child_tbl->schema_name,
                    child_tbl->table_name,
                    s.cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE,
                    MdlObjectDomain::TABLE);
                if (s.cascade &&
                    visited_tids.insert(child_tbl->table_id).second) {
                  queue.push_back(child_tbl->table_id);
                }
              }
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "TRUNCATE", ctx, /*out_locked=*/nullptr, out_verified_ddl_epoch);
    }

    if (stmt.kind == ast::StmtKind::ALTER_TABLE) {
      const auto& s = static_cast<const ast::AlterTableStmt&>(stmt);
      bool needs_child_check = false;
      bool has_cascade = false;
      bool needs_owned_seqs = false;
      bool needs_parent_check = false;
      bool needs_view_check = false;
      bool has_view_cascade = false;
      for (const ast::AlterTableAction& act : s.actions) {
        if (act.kind == ast::AlterTableActionKind::DROP_COLUMN ||
            act.kind == ast::AlterTableActionKind::DROP_CONSTRAINT ||
            act.kind == ast::AlterTableActionKind::ALTER_COLUMN_TYPE) {
          needs_child_check = true;
          if (act.cascade) {
            has_cascade = true;
          }
        }
        if (act.kind == ast::AlterTableActionKind::DROP_COLUMN ||
            act.kind == ast::AlterTableActionKind::ALTER_COLUMN_TYPE ||
            act.kind == ast::AlterTableActionKind::RENAME_TABLE ||
            act.kind == ast::AlterTableActionKind::RENAME_COLUMN) {
          needs_view_check = true;
          if (act.kind == ast::AlterTableActionKind::DROP_COLUMN &&
              act.cascade) {
            has_view_cascade = true;
          }
        }
        if (act.kind == ast::AlterTableActionKind::DROP_COLUMN ||
            act.kind == ast::AlterTableActionKind::ALTER_COLUMN_TYPE) {
          needs_owned_seqs = true;
        }
        if (act.kind == ast::AlterTableActionKind::ALTER_COLUMN_TYPE) {
          needs_parent_check = true;
        }
      }

      // Always route `ALTER TABLE` through `AcquireClosureMdl` so search_path
      // resolution, parent/child FKs, owned sequences, dependent views, and
      // schema `SHARE` locks remain atomic against concurrent `DROP/ALTER SCHEMA`.
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, cat);
            std::string norm_schema = s.schema_name;
            if (norm_schema.empty()) {
              if (auto rel_r = cat.ResolveRelation("", s.table_name);
                  rel_r.ok() &&
                  rel_r.value().kind != ResolvedRelationKind::NONE &&
                  rel_r.value().schema_name != Catalog::kPgCatalogSchema) {
                norm_schema = rel_r.value().schema_name;
              } else if (auto cr = cat.ResolveCreationSchema(""); cr.ok()) {
                norm_schema = cr.value();
              } else {
                norm_schema = Catalog::kDefaultSchema;
              }
            }
            if (auto tbl_res = cat.GetTable(norm_schema, s.table_name);
                tbl_res.ok()) {
              const auto& tbl = *tbl_res.value();
              if (needs_child_check) {
                const RowLockMode cmode =
                    has_cascade ? RowLockMode::EXCLUSIVE : RowLockMode::SHARE;
                for (const auto& [child_tbl, fk] :
                     cat.ListReferencingForeignKeys(tbl.table_id)) {
                  (void)fk;
                  targets.emplace_back(
                      LockResourceKind::RELATION, child_tbl->schema_name,
                      child_tbl->table_name, cmode, MdlObjectDomain::TABLE);
                }
              }
              if (needs_view_check) {
                ExpandDependentViewsClosure(cat, {tbl.table_id}, {},
                                            has_view_cascade
                                                ? RowLockMode::EXCLUSIVE
                                                : RowLockMode::SHARE,
                                            &targets);
              }
              if (needs_parent_check) {
                for (const ForeignKeyConstraintDef& fk : tbl.foreign_keys) {
                  if (auto p_res = cat.GetTableById(fk.ref_table_id);
                      p_res.ok()) {
                    targets.emplace_back(
                        LockResourceKind::RELATION, p_res.value()->schema_name,
                        p_res.value()->table_name, RowLockMode::SHARE,
                        MdlObjectDomain::TABLE);
                  }
                }
              }
              if (needs_owned_seqs) {
                for (const SequenceCatalogEntry& seq :
                     cat.ListOwnedSequences(tbl.table_id)) {
                  targets.emplace_back(
                      LockResourceKind::OBJECT, seq.schema_name, seq.seq_name,
                      RowLockMode::EXCLUSIVE, MdlObjectDomain::SEQUENCE);
                }
              }

              // Declarative partitioning `ALTER TABLE` closure expansion:
              //   - Child partition: pin parent in `ACCESS_SHARE` so parent
              //     schema / NOT NULL checks stay consistent.
              //   - Partitioned parent: expand all children for reloption
              //     propagation (`SHARE_UPDATE_EXCLUSIVE`) or schema-altering
              //     DDL (`ACCESS_EXCLUSIVE` + child indexes/views/FKs/seqs).
              //     `ATTACH`/`DETACH` and pure `RENAME TABLE` do NOT lock
              //     untouched siblings.
              if (tbl.IsPartitionChild()) {
                if (auto p_res = cat.GetTableById(tbl.parent_table_id);
                    p_res.ok() && p_res.value() != nullptr) {
                  targets.emplace_back(LockResourceKind::RELATION,
                                       p_res.value()->schema_name,
                                       p_res.value()->table_name,
                                       RowLockMode::ACCESS_SHARE,
                                       MdlObjectDomain::TABLE);
                }
              } else if (tbl.IsPartitionedParent()) {
                bool has_schema_cascade = false;
                bool has_relopt_cascade = false;
                for (const ast::AlterTableAction& act : s.actions) {
                  if (act.kind == ast::AlterTableActionKind::ATTACH_PARTITION ||
                      act.kind == ast::AlterTableActionKind::DETACH_PARTITION ||
                      act.kind == ast::AlterTableActionKind::RENAME_TABLE) {
                    continue;
                  }
                  if (act.kind == ast::AlterTableActionKind::SET_RELOPTIONS ||
                      act.kind == ast::AlterTableActionKind::RESET_RELOPTIONS) {
                    has_relopt_cascade = true;
                  } else {
                    has_schema_cascade = true;
                  }
                }
                if (has_schema_cascade || has_relopt_cascade) {
                  const RowLockMode part_mode =
                      has_schema_cascade ? RowLockMode::ACCESS_EXCLUSIVE
                                         : RowLockMode::SHARE_UPDATE_EXCLUSIVE;
                  std::vector<uint32_t> child_tids;
                  for (uint32_t cid : cat.GetChildPartitionIds(tbl.table_id)) {
                    if (auto c_res = cat.GetTableById(cid);
                        c_res.ok() && c_res.value() != nullptr) {
                      const TableCatalogEntry& child = *c_res.value();
                      targets.emplace_back(LockResourceKind::RELATION,
                                           child.schema_name, child.table_name,
                                           part_mode, MdlObjectDomain::TABLE);
                      child_tids.push_back(cid);
                      if (has_schema_cascade) {
                        for (const IndexCatalogEntry& cidx : child.indexes) {
                          targets.emplace_back(LockResourceKind::OBJECT,
                                               cidx.schema_name,
                                               cidx.index_name,
                                               RowLockMode::ACCESS_EXCLUSIVE,
                                               MdlObjectDomain::INDEX);
                        }
                        if (needs_owned_seqs) {
                          for (const SequenceCatalogEntry& seq :
                               cat.ListOwnedSequences(cid)) {
                            targets.emplace_back(LockResourceKind::OBJECT,
                                                 seq.schema_name, seq.seq_name,
                                                 RowLockMode::EXCLUSIVE,
                                                 MdlObjectDomain::SEQUENCE);
                          }
                        }
                        if (needs_child_check) {
                          const RowLockMode fk_mode = has_cascade
                                                          ? RowLockMode::EXCLUSIVE
                                                          : RowLockMode::SHARE;
                          for (const auto& [ref_child_tbl, fk] :
                               cat.ListReferencingForeignKeys(cid)) {
                            (void)fk;
                            targets.emplace_back(LockResourceKind::RELATION,
                                                 ref_child_tbl->schema_name,
                                                 ref_child_tbl->table_name,
                                                 fk_mode,
                                                 MdlObjectDomain::TABLE);
                          }
                        }
                      }
                    }
                  }
                  if (has_schema_cascade && needs_view_check &&
                      !child_tids.empty()) {
                    ExpandDependentViewsClosure(cat, child_tids, {},
                                                has_view_cascade
                                                    ? RowLockMode::EXCLUSIVE
                                                    : RowLockMode::SHARE,
                                                &targets);
                  }
                }
              }
            }
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "ALTER TABLE", ctx, out_locked, out_verified_ddl_epoch);
    }

    // DML (`INSERT`, `UPDATE`, `DELETE`, and `COPY FROM`) acquires `SHARE` MDL
    // on the transitive FK parent/child closure AND any views referenced in
    // subqueries/CTEs/FROM via `AcquireClosureMdl`.
    const bool is_copy_from = (stmt.kind == ast::StmtKind::COPY &&
                               static_cast<const ast::CopyStmt&>(stmt).is_from);
    if (stmt.kind == ast::StmtKind::INSERT ||
        stmt.kind == ast::StmtKind::UPDATE ||
        stmt.kind == ast::StmtKind::DELETE || is_copy_from) {
      std::string target_schema;
      std::string target_table;
      if (stmt.kind == ast::StmtKind::INSERT) {
        const auto& s = static_cast<const ast::InsertStmt&>(stmt);
        target_schema = s.schema_name;
        target_table = s.table_name;
      } else if (stmt.kind == ast::StmtKind::UPDATE) {
        const auto& s = static_cast<const ast::UpdateStmt&>(stmt);
        target_schema = s.target.schema_name;
        target_table = s.target.table_name;
      } else if (stmt.kind == ast::StmtKind::DELETE) {
        const auto& s = static_cast<const ast::DeleteStmt&>(stmt);
        target_schema = s.target.schema_name;
        target_table = s.target.table_name;
      } else {
        const auto& s = static_cast<const ast::CopyStmt&>(stmt);
        target_schema = s.table_schema;
        target_table = s.table_name;
      }

      if (!target_table.empty() && target_schema != "pg_catalog") {
        return AcquireClosureMdl(
            owner_id,
            [&](const CatalogView& cat) {
              std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, cat);
              ExpandViewReadClosure(cat, &targets);
              ExpandPartitionReadClosure(cat, &targets);

              std::string norm_schema = target_schema;
              if (norm_schema.empty()) {
                if (auto rel_r = cat.ResolveRelation("", target_table);
                    rel_r.ok() &&
                    rel_r.value().kind == ResolvedRelationKind::TABLE) {
                  norm_schema = rel_r.value().schema_name;
                } else {
                  norm_schema = Catalog::kDefaultSchema;
                }
              }
              auto root_res = cat.GetTable(norm_schema, target_table);
              if (!root_res.ok()) {
                AppendSchemaShareMdlForObjects(&targets);
                return targets;
              }

              const TableCatalogEntry& root_tbl = *root_res.value();
              // Direct child DML pins parent in `ACCESS_SHARE` (blocking
              // `DROP`/`ALTER parent` while remaining compatible with
              // `SHARE_UPDATE_EXCLUSIVE` sibling topology DDL). Parent DML
              // expands `ROW_EXCLUSIVE` to every child partition.
              if (root_tbl.IsPartitionChild()) {
                if (auto p_res = cat.GetTableById(root_tbl.parent_table_id);
                    p_res.ok() && p_res.value() != nullptr) {
                  targets.emplace_back(LockResourceKind::RELATION,
                                       p_res.value()->schema_name,
                                       p_res.value()->table_name,
                                       RowLockMode::ACCESS_SHARE,
                                       MdlObjectDomain::TABLE);
                }
              } else if (root_tbl.IsPartitionedParent()) {
                for (uint32_t cid :
                     cat.GetChildPartitionIds(root_tbl.table_id)) {
                  if (auto c_res = cat.GetTableById(cid);
                      c_res.ok() && c_res.value() != nullptr) {
                    targets.emplace_back(LockResourceKind::RELATION,
                                         c_res.value()->schema_name,
                                         c_res.value()->table_name,
                                         RowLockMode::ROW_EXCLUSIVE,
                                         MdlObjectDomain::TABLE);
                  }
                }
              }

              std::unordered_set<uint32_t> visited;
              std::vector<uint32_t> queue;
              visited.insert(root_res.value()->table_id);
              queue.push_back(root_res.value()->table_id);
              // Seed all concrete child partitions into the FK BFS queue so
              // child-local outgoing/incoming FKs (e.g., from `ATTACH
              // PARTITION`) are locked alongside parent FKs.
              if (root_tbl.IsPartitionedParent()) {
                for (uint32_t cid :
                     cat.GetChildPartitionIds(root_tbl.table_id)) {
                  if (visited.insert(cid).second) {
                    queue.push_back(cid);
                  }
                }
              }

              for (size_t qi = 0; qi < queue.size(); ++qi) {
                auto tbl_res = cat.GetTableById(queue[qi]);
                if (!tbl_res.ok()) {
                  continue;
                }
                const auto& tbl = *tbl_res.value();

                // Outgoing parents (`AccessShareLock`): `FkEnforcer` only reads
                // and row-SHARE-locks parent PKs without mutating parent rows
                // or secondary indexes.
                for (const ForeignKeyConstraintDef& fk : tbl.foreign_keys) {
                  if (visited.insert(fk.ref_table_id).second) {
                    if (auto p_res = cat.GetTableById(fk.ref_table_id);
                        p_res.ok()) {
                      targets.emplace_back(
                          LockResourceKind::RELATION,
                          p_res.value()->schema_name, p_res.value()->table_name,
                          RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE);
                      queue.push_back(fk.ref_table_id);
                    }
                  }
                }

                // Incoming children (`RowExclusiveLock`): cascading `ON DELETE`
                // / `ON UPDATE` actions mutate child rows and child secondary
                // indexes, so they MUST conflict with concurrent `CREATE INDEX`
                // (`ShareRowExclusiveLock`) on child tables.
                for (const auto& [child_tbl, fk] :
                     cat.ListReferencingForeignKeys(tbl.table_id)) {
                  (void)fk;
                  if (visited.insert(child_tbl->table_id).second) {
                    targets.emplace_back(
                        LockResourceKind::RELATION, child_tbl->schema_name,
                        child_tbl->table_name, RowLockMode::ROW_EXCLUSIVE,
                        MdlObjectDomain::TABLE);
                    queue.push_back(child_tbl->table_id);
                  }
                }
              }
              AppendSchemaShareMdlForObjects(&targets);
              return targets;
            },
            "DML", ctx, out_locked, out_verified_ddl_epoch);
      }
    }

    // `SELECT`, `EXPLAIN`, `CREATE TABLE AS`, `CREATE VIEW`, `CREATE TABLE`,
    // `CREATE INDEX`, `CREATE SEQUENCE`, and `ANALYZE` resolve unqualified
    // names via explicit `search_path` (and queries/views may also expand nested
    // views); route all of them through `AcquireClosureMdl` so concurrent
    // `DROP/ALTER SCHEMA` or `DROP/ALTER VIEW` cannot shift target resolution
    // between peek and lock grant.
    if (stmt.kind == ast::StmtKind::SELECT ||
        stmt.kind == ast::StmtKind::EXPLAIN ||
        stmt.kind == ast::StmtKind::COPY ||
        stmt.kind == ast::StmtKind::CREATE_TABLE_AS ||
        stmt.kind == ast::StmtKind::CREATE_VIEW ||
        stmt.kind == ast::StmtKind::CREATE_TABLE ||
        stmt.kind == ast::StmtKind::CREATE_INDEX ||
        stmt.kind == ast::StmtKind::CREATE_SEQUENCE ||
        stmt.kind == ast::StmtKind::CREATE_TYPE ||
        stmt.kind == ast::StmtKind::ANALYZE) {
      return AcquireClosureMdl(
          owner_id,
          [&](const CatalogView& cat) {
            std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, cat);
            ExpandViewReadClosure(cat, &targets);
            ExpandPartitionReadClosure(
                cat, &targets,
                /*expand_analyze_sue=*/stmt.kind == ast::StmtKind::ANALYZE);
            AppendSchemaShareMdlForObjects(&targets);
            return targets;
          },
          "query/ddl", ctx, out_locked, out_verified_ddl_epoch);
    }
  }

  const CatalogView cat_view =
      ctx.catalog_view ? ctx.catalog_view : catalog_->View();
  const uint64_t pre_extract_ddl_epoch = cat_view.ddl_epoch();
  std::vector<MdlLockTarget> targets = ExtractMdlTargets(stmt, cat_view);
  ExpandViewReadClosure(cat_view, &targets);
  ExpandPartitionReadClosure(cat_view, &targets);
  AppendSchemaShareMdlForObjects(&targets);
  AppendHistoricalRenamedTableMdl(cat_view, &targets);
  CanonicalizeMdlTargets(&targets);
  if (force_share) {
    // Extended Query `Parse` downgrades every extracted MDL target to `SHARE`
    // so prepare-time validation never acquires `EXCLUSIVE` DDL locks early.
    for (MdlLockTarget& target : targets) {
      target.mode = RowLockMode::SHARE;
    }
  }
  if (Status acq_st = AcquireMdlTargets(owner_id, targets, ctx); !acq_st.ok()) {
    return acq_st;
  }
  if (out_locked != nullptr) {
    *out_locked = std::move(targets);
  }
  if (out_verified_ddl_epoch != nullptr) {
    *out_verified_ddl_epoch = pre_extract_ddl_epoch;
  }
  return Status::Ok();
}

Status MetadataLockPlanner::AcquirePostBindDmlSequenceMdl(
    uint64_t owner_id, const BoundStatement& bound, const MdlExecContext& ctx,
    std::vector<MdlLockTarget>* out_seq_targets) const {
  const TableCatalogEntry* target_table = nullptr;
  bool is_delete = false;
  bool is_update_like = false;
  if (bound.kind == BoundStmtKind::INSERT) {
    const auto& ins = static_cast<const BoundInsert&>(bound);
    target_table = ins.table.get();
    is_update_like =
        ins.on_conflict.has_value() &&
        ins.on_conflict->action == ast::OnConflictAction::DO_UPDATE;
  } else if (bound.kind == BoundStmtKind::UPDATE) {
    target_table = static_cast<const BoundUpdate&>(bound).table.get();
    is_update_like = true;
  } else if (bound.kind == BoundStmtKind::DELETE) {
    target_table = static_cast<const BoundDelete&>(bound).table.get();
    is_delete = true;
  }
  if (target_table == nullptr || catalog_ == nullptr) {
    return Status::Ok();
  }

  const CatalogView cat_view =
      ctx.catalog_view ? ctx.catalog_view : catalog_->View();
  std::vector<MdlLockTarget> seq_targets;

  auto collect_col_sequences = [&](const ColumnDef& col) {
    if (col.identity != IdentityKind::NONE && col.identity_seq_id != 0) {
      if (auto seq_res = cat_view.GetSequenceById(col.identity_seq_id);
          seq_res.ok()) {
        seq_targets.emplace_back(LockResourceKind::OBJECT,
                                 seq_res.value().schema_name,
                                 seq_res.value().seq_name, RowLockMode::SHARE,
                                 MdlObjectDomain::SEQUENCE);
      }
    } else if (!col.default_seq_refs.empty()) {
      // Structured `default_seq_refs` populated at DDL bind time eliminate any
      // runtime SQL re-parsing on the DML hot path. Prefer resolving by stable
      // `seq_id` so renamed sequences still acquire the correct `SHARE` MDL.
      for (const DefaultSequenceRef& ref : col.default_seq_refs) {
        if (ref.seq_id != 0) {
          if (auto seq_res = cat_view.GetSequenceById(ref.seq_id);
              seq_res.ok()) {
            seq_targets.emplace_back(
                LockResourceKind::OBJECT, seq_res.value().schema_name,
                seq_res.value().seq_name, RowLockMode::SHARE,
                MdlObjectDomain::SEQUENCE);
            continue;
          }
        }
        if (!ref.seq_name.empty()) {
          std::string resolved_schema = ref.schema_name;
          std::string resolved_name = ref.seq_name;
          if (resolved_schema.empty()) {
            if (auto seq_res = cat_view.ResolveSequence("", ref.seq_name);
                seq_res.ok()) {
              resolved_schema = seq_res.value().schema_name;
              resolved_name = seq_res.value().seq_name;
            } else {
              resolved_schema = std::string(Catalog::kDefaultSchema);
            }
          }
          seq_targets.emplace_back(LockResourceKind::OBJECT,
                                   std::move(resolved_schema),
                                   std::move(resolved_name), RowLockMode::SHARE,
                                   MdlObjectDomain::SEQUENCE);
        }
      }
    }
  };

  // 1. Inspect the direct target table's `IDENTITY` columns and `DEFAULT`
  //    expressions (`INSERT` / `UPDATE ... SET col = DEFAULT`).
  if (!is_delete) {
    for (const ColumnDef& col : target_table->columns) {
      collect_col_sequences(col);
    }
  }

  // 2. Walk transitive incoming FK child tables reachable by `DELETE` or
  //    `UPDATE` / `ON CONFLICT DO UPDATE` cascades so any `SET DEFAULT` child
  //    column referencing an `IDENTITY` or `nextval(...)` sequence holds
  //    `SHARE` sequence MDL strictly AFTER table MDL (`TABLE < SEQUENCE`).
  if (is_delete || is_update_like) {
    // Queue stores `(table_id, triggered_by_delete)` pairs.
    std::vector<std::pair<uint32_t, bool>> queue;
    std::unordered_set<uint64_t> visited;
    auto push_state = [&](uint32_t tid, bool by_del) {
      const uint64_t key =
          (static_cast<uint64_t>(tid) << 1) | (by_del ? 1u : 0u);
      if (visited.insert(key).second) {
        queue.emplace_back(tid, by_del);
      }
    };
    push_state(target_table->table_id, is_delete);

    for (auto [parent_tid, by_del] : queue) {
      for (const auto& [child_tbl, fk] :
           cat_view.ListReferencingForeignKeys(parent_tid)) {
        const ForeignKeyAction act = by_del ? fk.on_delete : fk.on_update;
        if (act == ForeignKeyAction::SET_DEFAULT) {
          for (uint32_t cid : fk.col_ids) {
            if (const auto cidx = child_tbl->FindColumnIndexById(cid);
                cidx.has_value()) {
              collect_col_sequences(child_tbl->columns[*cidx]);
            }
          }
          // Updating child columns may trigger downstream `ON UPDATE` cascades.
          push_state(child_tbl->table_id, /*by_del=*/false);
        } else if (act == ForeignKeyAction::CASCADE) {
          push_state(child_tbl->table_id, by_del);
        } else if (act == ForeignKeyAction::SET_NULL) {
          push_state(child_tbl->table_id, /*by_del=*/false);
        }
      }
    }
  }

  if (seq_targets.empty()) {
    if (out_seq_targets != nullptr) {
      out_seq_targets->clear();
    }
    return Status::Ok();
  }

  CanonicalizeMdlTargets(&seq_targets);
  if (Status acq_st = AcquireMdlTargets(owner_id, seq_targets, ctx);
      !acq_st.ok()) {
    return acq_st;
  }

  if (out_seq_targets != nullptr) {
    *out_seq_targets = std::move(seq_targets);
  }
  return Status::Ok();
}

Status MetadataLockPlanner::AcquirePostBindTableSequenceMdl(
    uint64_t owner_id, const TableCatalogEntry& table,
    const MdlExecContext& ctx,
    std::vector<MdlLockTarget>* out_seq_targets) const {
  if (catalog_ == nullptr) {
    return Status::Ok();
  }

  const CatalogView cat_view =
      ctx.catalog_view ? ctx.catalog_view : catalog_->View();
  std::vector<MdlLockTarget> seq_targets;

  for (const ColumnDef& col : table.columns) {
    if (col.identity != IdentityKind::NONE && col.identity_seq_id != 0) {
      if (auto seq_res = cat_view.GetSequenceById(col.identity_seq_id);
          seq_res.ok()) {
        seq_targets.emplace_back(LockResourceKind::OBJECT,
                                 seq_res.value().schema_name,
                                 seq_res.value().seq_name, RowLockMode::SHARE,
                                 MdlObjectDomain::SEQUENCE);
      }
    } else if (!col.default_seq_refs.empty()) {
      for (const DefaultSequenceRef& ref : col.default_seq_refs) {
        if (ref.seq_id != 0) {
          if (auto seq_res = cat_view.GetSequenceById(ref.seq_id);
              seq_res.ok()) {
            seq_targets.emplace_back(
                LockResourceKind::OBJECT, seq_res.value().schema_name,
                seq_res.value().seq_name, RowLockMode::SHARE,
                MdlObjectDomain::SEQUENCE);
            continue;
          }
        }
        if (!ref.seq_name.empty()) {
          std::string resolved_schema = ref.schema_name;
          std::string resolved_name = ref.seq_name;
          if (resolved_schema.empty()) {
            if (auto seq_res = cat_view.ResolveSequence("", ref.seq_name);
                seq_res.ok()) {
              resolved_schema = seq_res.value().schema_name;
              resolved_name = seq_res.value().seq_name;
            } else {
              resolved_schema = std::string(Catalog::kDefaultSchema);
            }
          }
          seq_targets.emplace_back(LockResourceKind::OBJECT,
                                   std::move(resolved_schema),
                                   std::move(resolved_name), RowLockMode::SHARE,
                                   MdlObjectDomain::SEQUENCE);
        }
      }
    }
  }

  if (seq_targets.empty()) {
    if (out_seq_targets != nullptr) {
      out_seq_targets->clear();
    }
    return Status::Ok();
  }

  CanonicalizeMdlTargets(&seq_targets);
  if (Status acq_st = AcquireMdlTargets(owner_id, seq_targets, ctx);
      !acq_st.ok()) {
    return acq_st;
  }

  if (out_seq_targets != nullptr) {
    *out_seq_targets = std::move(seq_targets);
  }
  return Status::Ok();
}

ScopedLockOwnerGuard::~ScopedLockOwnerGuard() {
  if (lock_manager_ != nullptr && owner_id_ != 0) {
    lock_manager_->ReleaseAll(owner_id_);
  }
}

}  // namespace rocksql
