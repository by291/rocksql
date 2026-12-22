// =============================================================================
// catalog/catalog_ddl_matview.cpp — Continuous Aggregate Materialized View DDL
// =============================================================================
//
// Implements transactional catalog DDL staging for Stage 3C Incremental
// Continuous Aggregates (`MaterializedViewCatalogEntry`, `cf_meta` kind `'M'`):
//   - Lazy creation of reserved schema `pg_rocksql_internal` inside the first
//     `CREATE MATERIALIZED VIEW` transaction (zero `ts = 0` UDT bootstrap
//     writes on open, zero collision with pre-existing `schema_id = 2`).
//   - Creation of the hidden keyless `TIERED` range-partitioned backing table
//     `pg_rocksql_internal.__cagg_<mv_id>` (`is_internal_backing = true`,
//     `columnar_order_by = 'bucket[, group_keys...]'`).
//   - Online reloption updates (`ALTER MATERIALIZED VIEW SET/RESET`),
//     `RENAME`, `DROP [CASCADE|RESTRICT]` (with dependent regular view and
//     backing child-partition cleanup + `cf_sys["cagg_dirty:*"]` purge), and
//     atomic watermark-only updates (`UpdateMaterializedViewStateInTxn`).
// =============================================================================

#include "catalog/catalog_store.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store_internal.hpp"
#include "catalog/sequence_manager.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Converts Continuous Aggregate backing partition interval fields into a
// `PartitionLifecyclePolicy` attached to `pg_rocksql_internal.__cagg_<mv_id>`.
PartitionLifecyclePolicy BuildBackingPartitionPolicy(
    const CaggBucketSpec& bucket, const ContinuousAggPolicy& pol) {
  PartitionLifecyclePolicy out;
  out.auto_create_lookahead = 0;

  if (bucket.IsTemporal()) {
    out.partition_interval.is_set = true;
    out.partition_interval.is_time_interval = true;
    out.partition_interval.time_interval =
        PgInterval{pol.partition_interval_months, pol.partition_interval_days,
                   pol.partition_interval_micros};
  } else {
    out.partition_interval.is_set = true;
    out.partition_interval.is_time_interval = false;
    out.partition_interval.int64_step = pol.partition_interval_int;
  }

  if (pol.has_columnar_tier_after) {
    out.tier_after.is_set = true;
    out.tier_after.is_time_interval = true;
    out.tier_after.time_interval =
        PgInterval{pol.columnar_tier_after_months, pol.columnar_tier_after_days,
                   pol.columnar_tier_after_micros};
  }

  if (pol.has_retention) {
    out.retention.is_set = true;
    out.retention.is_time_interval = true;
    out.retention.time_interval = PgInterval{
        pol.retention_months, pol.retention_days, pol.retention_micros};
  }

  return out;
}

}  // namespace

Result<SchemaCatalogEntry> CatalogStore::EnsureInternalSchemaInTxn(
    Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::EnsureInternalSchemaInTxn requires active transaction");
  }

  auto snap = VisibleSnapshot(txn);
  if (const auto it = snap->schema_id_by_name.find(kInternalSchemaName);
      it != snap->schema_id_by_name.end()) {
    return snap->schemas_by_id.at(it->second);
  }

  auto sid_res = seq_mgr_->AllocateSchemaId();
  if (!sid_res.ok()) {
    return sid_res.status();
  }

  SchemaCatalogEntry entry;
  entry.schema_id = sid_res.value();
  entry.schema_name = std::string(kInternalSchemaName);

  auto enc_res = catalog_detail::SerializeSchemaProto(entry);
  if (!enc_res.ok()) {
    return enc_res.status();
  }

  if (Status st =
          txn->ApplyMetaPut(KeyCodec::EncodeMetaSchemaKey(entry.schema_id),
                            std::move(enc_res).value());
      !st.ok()) {
    return st;
  }

  return entry;
}

Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
CatalogStore::CreateMaterializedViewInTxn(
    const CreateMaterializedViewRequest& req, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::CreateMaterializedViewInTxn requires transaction");
  }
  if (req.view_name.empty() || req.query_sql.empty() || req.columns.empty() ||
      req.source_table_id == 0) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "invalid continuous aggregate definition");
  }

  const std::string norm_schema(
      catalog_detail::NormalizeSchema(req.schema_name));
  if (catalog_detail::IsReservedSchemaName(norm_schema)) {
    return Status::Error(
        SqlState::INSUFFICIENT_PRIVILEGE,
        "permission denied to create materialized view in reserved schema \"" +
            norm_schema + "\"");
  }

  auto snap = VisibleSnapshot(txn);
  const auto sch_it = snap->schema_id_by_name.find(norm_schema);
  if (sch_it == snap->schema_id_by_name.end()) {
    return Status::Error(SqlState::INVALID_SCHEMA_NAME,
                         "schema \"" + norm_schema + "\" does not exist");
  }
  const uint32_t schema_id = sch_it->second;

  // Handle `IF NOT EXISTS` and relation name collision across tables, views,
  // matviews, sequences, composite types, and indexes.
  if (const auto mvit = snap->matview_id_by_name.find(
          CatalogSchemaObjectView{norm_schema, req.view_name});
      mvit != snap->matview_id_by_name.end()) {
    if (req.if_not_exists) {
      return snap->matviews_by_id.at(mvit->second);
    }
    return Status::Error(SqlState::DUPLICATE_TABLE,
                         "relation \"" + req.view_name + "\" already exists");
  }
  if (snap->RelationNameExists(norm_schema, req.view_name)) {
    if (req.if_not_exists) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + req.view_name + "\" already exists");
    }
    return Status::Error(SqlState::DUPLICATE_TABLE,
                         "relation \"" + req.view_name + "\" already exists");
  }

  // Validate source table exists and is not an internal backing store.
  const auto src_it = snap->tables_by_id.find(req.source_table_id);
  if (src_it == snap->tables_by_id.end() || src_it->second == nullptr) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "source relation \"" + req.source_table_name + "\" does not exist");
  }
  if (src_it->second->is_internal_backing) {
    return Status::Error(
        SqlState::INSUFFICIENT_PRIVILEGE,
        "cannot create continuous aggregate over internal backing table");
  }

  // Validate column uniqueness.
  std::unordered_set<std::string_view> seen_cols;
  seen_cols.reserve(req.columns.size());
  for (const ViewColumnDef& col : req.columns) {
    if (col.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "materialized view column name cannot be empty");
    }
    if (!seen_cols.insert(col.name).second) {
      return Status::Error(
          SqlState::DUPLICATE_COLUMN,
          "column \"" + col.name + "\" specified more than once");
    }
  }

  // Lazily bootstrap `pg_rocksql_internal` inside this DDL transaction.
  auto int_sch_res = EnsureInternalSchemaInTxn(txn);
  if (!int_sch_res.ok()) {
    return int_sch_res.status();
  }

  auto mvid_res = seq_mgr_->AllocateMatviewId();
  if (!mvid_res.ok()) {
    return mvid_res.status();
  }
  const uint32_t mv_id = mvid_res.value();
  const std::string backing_name = "__cagg_" + std::to_string(mv_id);

  // Build hidden keyless `TIERED` range-partitioned backing table in
  // `pg_rocksql_internal`.
  CreateTableRequest backing_req;
  backing_req.schema_name = std::string(kInternalSchemaName);
  backing_req.table_name = backing_name;
  backing_req.is_partitioned = true;
  backing_req.is_internal_backing = true;
  backing_req.columnar_mode = ColumnarStorageMode::TIERED;
  backing_req.storage_tier = PartitionStorageTier::HOT;
  backing_req.columns.reserve(req.columns.size());

  for (size_t i = 0; i < req.columns.size(); ++i) {
    ColumnDef cdef;
    cdef.name = req.columns[i].name;
    cdef.type = req.columns[i].type;
    cdef.col_id = static_cast<uint32_t>(i);
    cdef.nullable = (i != req.bucket_spec.bucket_col_idx);
    backing_req.columns.push_back(std::move(cdef));
  }

  // Range partition on the bucket column (0-based `col_id` matching
  // `BuildValidatedTableEntry`).
  PartitionSpec ps;
  ps.strategy = PartitionStrategy::RANGE;
  ps.key_col_ids = {req.bucket_spec.bucket_col_idx};
  backing_req.partition_spec = std::move(ps);
  backing_req.partition_policy =
      BuildBackingPartitionPolicy(req.bucket_spec, req.policy);

  // Configure `columnar_order_by = 'bucket[, group_keys...]'` on the backing
  // `TIERED` parent so sealed `COLD` PAX segments cluster by `(bucket, groups)`.
  // Skip non-orderable group-key types (e.g., JSONB, ARRAY, STRUCT, GEOMETRY,
  // VECTOR) and cap at `kMaxColumnarOrderByColumns` so cold PAX sealing never
  // fails in `PaxClusteringSorter::Init`.
  ColumnarStorageOptions order_opts;
  order_opts.hot_replica = false;
  if (req.bucket_spec.bucket_col_idx < req.columns.size() &&
      IsColumnarOrderByType(req.columns[req.bucket_spec.bucket_col_idx].type)) {
    order_opts.order_by_col_ids.push_back(req.bucket_spec.bucket_col_idx);
    order_opts.order_by_desc.push_back(false);
  }
  for (uint32_t gk_idx : req.group_key_col_indices) {
    if (order_opts.order_by_col_ids.size() >= kMaxColumnarOrderByColumns) {
      break;
    }
    if (gk_idx < req.columns.size() &&
        gk_idx != req.bucket_spec.bucket_col_idx &&
        IsColumnarOrderByType(req.columns[gk_idx].type)) {
      order_opts.order_by_col_ids.push_back(gk_idx);
      order_opts.order_by_desc.push_back(false);
    }
  }
  backing_req.columnar_options = std::move(order_opts);

  auto backing_res = CreateTableInTxn(backing_req, txn);
  if (!backing_res.ok()) {
    return backing_res.status();
  }
  const uint32_t backing_table_id = backing_res.value()->table_id;

  MaterializedViewCatalogEntry entry;
  entry.matview_id = mv_id;
  entry.schema_id = schema_id;
  entry.schema_name = norm_schema;
  entry.view_name = req.view_name;
  entry.query_sql = req.query_sql;
  entry.source_table_id = req.source_table_id;
  entry.source_schema_name = req.source_schema_name;
  entry.source_table_name = req.source_table_name;
  entry.dep_source_col_ids = req.dep_source_col_ids;
  catalog_detail::DeduplicateAndSort(entry.dep_source_col_ids);
  entry.backing_table_id = backing_table_id;
  entry.backing_table_name = backing_name;
  entry.columns = req.columns;
  entry.bucket_spec = req.bucket_spec;
  entry.policy = req.policy;
  entry.group_key_col_indices = req.group_key_col_indices;

  auto enc_res = catalog_detail::SerializeMatviewProto(entry);
  if (!enc_res.ok()) {
    return enc_res.status();
  }

  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaMatviewKey(mv_id),
                                    std::move(enc_res).value());
      !st.ok()) {
    return st;
  }

  // Bump ONLY in-memory `cagg_epoch` on `source_table` (and every attached
  // child partition when `source_table` is partitioned) so cached `DELETE`
  // plans — including direct child-partition `DELETE`s — recompile to preserve
  // `ts_col` and disable `pk_only_fast_path` without mutating `cf_meta` or
  // `schema_epoch`.
  txn->ddl_journal().RecordTableEpochMutation(
      req.source_table_id, /*schema_mutated=*/false, /*replica_mutated=*/false,
      /*topology_mutated=*/false, /*storage_gen_mutated=*/false,
      /*cagg_mutated=*/true);
  if (const auto pit = snap->partitions_by_parent_id.find(req.source_table_id);
      pit != snap->partitions_by_parent_id.end()) {
    for (uint32_t child_tid : pit->second) {
      txn->ddl_journal().RecordTableEpochMutation(
          child_tid, /*schema_mutated=*/false, /*replica_mutated=*/false,
          /*topology_mutated=*/false, /*storage_gen_mutated=*/false,
          /*cagg_mutated=*/true);
    }
  }

  return std::make_shared<const MaterializedViewCatalogEntry>(std::move(entry));
}

Result<std::shared_ptr<const MaterializedViewCatalogEntry>>
CatalogStore::AlterMaterializedViewInTxn(
    const AlterMaterializedViewRequest& req, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::AlterMaterializedViewInTxn requires transaction");
  }

  const std::string norm_schema(
      catalog_detail::NormalizeSchema(req.schema_name));
  auto snap = VisibleSnapshot(txn);
  const auto mvit = snap->matview_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, req.view_name});
  if (mvit == snap->matview_id_by_name.end()) {
    if (req.if_exists) {
      return std::shared_ptr<const MaterializedViewCatalogEntry>{};
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "materialized view \"" + req.view_name + "\" does not exist");
  }

  MaterializedViewCatalogEntry updated = *snap->matviews_by_id.at(mvit->second);
  if (req.set_realtime.has_value()) {
    updated.policy.realtime = *req.set_realtime;
  }
  if (req.set_refresh_interval_ms.has_value()) {
    updated.policy.refresh_interval_ms = *req.set_refresh_interval_ms;
  }
  if (req.set_refresh_lag_units.has_value()) {
    updated.policy.refresh_lag_units = *req.set_refresh_lag_units;
  }
  if (req.update_columnar_tier_after) {
    updated.policy.has_columnar_tier_after = req.has_columnar_tier_after;
    updated.policy.columnar_tier_after_months = req.tier_after_months;
    updated.policy.columnar_tier_after_days = req.tier_after_days;
    updated.policy.columnar_tier_after_micros = req.tier_after_micros;
  }
  if (req.update_retention) {
    updated.policy.has_retention = req.has_retention;
    updated.policy.retention_months = req.retention_months;
    updated.policy.retention_days = req.retention_days;
    updated.policy.retention_micros = req.retention_micros;
  }

  // Propagate `columnar_tier_after` / `retention` changes to the backing
  // `TIERED` parent table's online `partition_policy`.
  if (req.update_columnar_tier_after || req.update_retention) {
    const auto bit = snap->tables_by_id.find(updated.backing_table_id);
    if (bit != snap->tables_by_id.end() && bit->second != nullptr) {
      auto backing_copy = std::make_shared<TableCatalogEntry>(*bit->second);
      backing_copy->partition_policy =
          BuildBackingPartitionPolicy(updated.bucket_spec, updated.policy);
      TableOverlayMutationFlags flags;
      flags.replica_only = true;
      if (Status st = StageTableMutationInTxn(txn, backing_copy, flags);
          !st.ok()) {
        return st;
      }
    }
  }

  auto enc_res = catalog_detail::SerializeMatviewProto(updated);
  if (!enc_res.ok()) {
    return enc_res.status();
  }
  if (Status st =
          txn->ApplyMetaPut(KeyCodec::EncodeMetaMatviewKey(updated.matview_id),
                            std::move(enc_res).value());
      !st.ok()) {
    return st;
  }

  return std::make_shared<const MaterializedViewCatalogEntry>(
      std::move(updated));
}

Status CatalogStore::RenameMaterializedViewInTxn(std::string_view schema,
                                                 std::string_view old_name,
                                                 std::string_view new_name,
                                                 Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::RenameMaterializedViewInTxn requires transaction");
  }
  if (new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "materialized view name cannot be empty");
  }

  const std::string norm_schema(catalog_detail::NormalizeSchema(schema));
  auto snap = VisibleSnapshot(txn);
  const auto mvit = snap->matview_id_by_name.find(
      CatalogSchemaObjectView{norm_schema, old_name});
  if (mvit == snap->matview_id_by_name.end()) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "materialized view \"" + std::string(old_name) + "\" does not exist");
  }
  if (old_name == new_name) {
    return Status::Ok();
  }
  if (snap->RelationNameExists(norm_schema, new_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + std::string(new_name) + "\" already exists");
  }

  // Block renaming if a regular SQL view depends on this materialized view.
  const uint32_t mv_id = mvit->second;
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)vid;
    if (view == nullptr) {
      continue;
    }
    if (std::find(view->dep_matview_ids.begin(), view->dep_matview_ids.end(),
                  mv_id) != view->dep_matview_ids.end()) {
      return Status::Error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                           "cannot rename materialized view \"" +
                               std::string(old_name) + "\" because view \"" +
                               view->view_name + "\" depends on it");
    }
  }

  MaterializedViewCatalogEntry updated = *snap->matviews_by_id.at(mv_id);
  updated.view_name = std::string(new_name);

  auto enc_res = catalog_detail::SerializeMatviewProto(updated);
  if (!enc_res.ok()) {
    return enc_res.status();
  }
  return txn->ApplyMetaPut(KeyCodec::EncodeMetaMatviewKey(mv_id),
                           std::move(enc_res).value());
}

Status CatalogStore::DropMaterializedViewInTxn(std::string_view schema,
                                               std::string_view name,
                                               bool if_exists, bool cascade,
                                               Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::DropMaterializedViewInTxn requires transaction");
  }

  const std::string norm_schema(catalog_detail::NormalizeSchema(schema));
  auto snap = VisibleSnapshot(txn);
  const auto mvit =
      snap->matview_id_by_name.find(CatalogSchemaObjectView{norm_schema, name});
  if (mvit == snap->matview_id_by_name.end()) {
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "materialized view \"" + std::string(name) + "\" does not exist");
  }

  const auto mv = snap->matviews_by_id.at(mvit->second);
  const uint32_t mv_id = mv->matview_id;

  // Check regular SQL views depending on this materialized view.
  std::vector<std::shared_ptr<const ViewCatalogEntry>> dep_views;
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)vid;
    if (view != nullptr &&
        std::find(view->dep_matview_ids.begin(), view->dep_matview_ids.end(),
                  mv_id) != view->dep_matview_ids.end()) {
      dep_views.push_back(view);
    }
  }
  if (!dep_views.empty() && !cascade) {
    return Status::Error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                         "cannot drop materialized view \"" + mv->view_name +
                             "\" because view \"" + dep_views[0]->view_name +
                             "\" depends on it");
  }

  // Cascade-drop dependent regular views in reverse topological order.
  if (cascade && !dep_views.empty()) {
    std::vector<std::shared_ptr<const ViewCatalogEntry>> ordered;
    std::unordered_set<uint32_t> visited;
    auto dfs = [&](auto&& self, uint32_t vid) -> void {
      if (!visited.insert(vid).second) {
        return;
      }
      for (const auto& [other_vid, other_v] : snap->views_by_id) {
        if (other_v != nullptr && std::find(other_v->dep_view_ids.begin(),
                                            other_v->dep_view_ids.end(), vid) !=
                                      other_v->dep_view_ids.end()) {
          self(self, other_vid);
        }
      }
      if (const auto vit = snap->views_by_id.find(vid);
          vit != snap->views_by_id.end() && vit->second != nullptr) {
        ordered.push_back(vit->second);
      }
    };
    for (const auto& dv : dep_views) {
      dfs(dfs, dv->view_id);
    }
    for (const auto& dv : ordered) {
      if (Status st = DropViewInTxn(dv->schema_name, dv->view_name,
                                    /*if_exists=*/true, txn);
          !st.ok()) {
        return st;
      }
    }
  }

  // Drop all child partitions of the internal backing `TIERED` table first,
  // then drop the backing parent table itself (reclaiming all KV ranges and
  // cold `.pax` artifacts via `DeferredDropQueue`).
  if (const auto pit = snap->partitions_by_parent_id.find(mv->backing_table_id);
      pit != snap->partitions_by_parent_id.end()) {
    for (uint32_t child_tid : pit->second) {
      const auto cit = snap->tables_by_id.find(child_tid);
      if (cit != snap->tables_by_id.end() && cit->second != nullptr) {
        if (Status st = DropTableInTxn(cit->second->schema_name,
                                       cit->second->table_name,
                                       /*if_exists=*/true, txn);
            !st.ok()) {
          return st;
        }
      }
    }
  }
  if (Status st = DropTableInTxn(kInternalSchemaName, mv->backing_table_name,
                                 /*if_exists=*/true, txn);
      !st.ok()) {
    return st;
  }

  // Delete the materialized view's `cf_meta` entry.
  if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaMatviewKey(mv_id));
      !st.ok()) {
    return st;
  }

  // Purge all persisted `cf_sys["cagg_dirty:<mv_id>:*"]` records atomically on
  // commit and suppress any same-txn dirty markers for `mv_id`.
  txn->ddl_journal().RecordDroppedMatviewId(mv_id);
  if (engine_ != nullptr) {
    const std::string dirty_prefix = KeyCodec::EncodeCaggDirtyPrefix(mv_id);
    auto iter = engine_->NewSysPrefixIterator(dirty_prefix);
    if (iter != nullptr) {
      for (iter->Seek(dirty_prefix); iter->Valid(); iter->Next()) {
        const std::string_view k = iter->Key();
        if (!k.starts_with(dirty_prefix)) {
          break;
        }
        txn->ddl_journal().RecordSysDelete(std::string(k));
      }
    }
  }

  // Bump ONLY in-memory `cagg_epoch` on `source_table` (and every attached
  // child partition) so cached `DELETE` plans can re-enable column pruning /
  // `pk_only_fast_path`.
  txn->ddl_journal().RecordTableEpochMutation(
      mv->source_table_id, /*schema_mutated=*/false, /*replica_mutated=*/false,
      /*topology_mutated=*/false, /*storage_gen_mutated=*/false,
      /*cagg_mutated=*/true);
  if (const auto pit = snap->partitions_by_parent_id.find(mv->source_table_id);
      pit != snap->partitions_by_parent_id.end()) {
    for (uint32_t child_tid : pit->second) {
      txn->ddl_journal().RecordTableEpochMutation(
          child_tid, /*schema_mutated=*/false, /*replica_mutated=*/false,
          /*topology_mutated=*/false, /*storage_gen_mutated=*/false,
          /*cagg_mutated=*/true);
    }
  }

  return Status::Ok();
}

Status CatalogStore::UpdateMaterializedViewStateInTxn(
    const MaterializedViewCatalogEntry& updated, Transaction* txn) {
  if (txn == nullptr || updated.matview_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::UpdateMaterializedViewStateInTxn invalid arguments");
  }

  auto enc_res = catalog_detail::SerializeMatviewProto(updated);
  if (!enc_res.ok()) {
    return enc_res.status();
  }
  return txn->ApplyMetaPut(KeyCodec::EncodeMetaMatviewKey(updated.matview_id),
                           std::move(enc_res).value());
}

}  // namespace rocksql
