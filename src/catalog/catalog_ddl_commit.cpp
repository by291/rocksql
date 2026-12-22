// =============================================================================
// catalog/catalog_ddl_commit.cpp — DDL Commit Validation & Atomic Publication
// =============================================================================
//
// Implements commit-time DDL conflict validation, `pending_*_commit_ts_stamp`
// stamping, ghost-delete suppression, `cf_meta`/`cf_sys` staging, deferred-drop
// enqueueing, and atomic `CatalogSnapshot` publication.
// =============================================================================

#include "catalog/catalog_store.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store_internal.hpp"
#include "catalog/deferred_drop_queue.hpp"
#include "catalog/sequence_manager.hpp"
#include "catalog/stats_manager.hpp"
#include "common/obs/logging.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Returns true iff `old_tbl` and `new_tbl` are identical across every
// persisted field EXCEPT online reloptions (`columnar_options`,
// `columnar_replica`, `partition_policy`, `toast_options`, and `NONE <->
// REPLICA` transitions on `columnar_mode`). Used as a defense-in-depth guard in
// `ValidateStageAndCommitDdl` so `schema_epoch` bumping can never be skipped
// if any structural table field changed.
[[nodiscard]] bool TableDiffersOnlyInOnlineReloptions(
    const TableCatalogEntry& old_tbl,
    const TableCatalogEntry& new_tbl) noexcept {
  const auto is_heap_family_mode = [](ColumnarStorageMode m) noexcept {
    return m == ColumnarStorageMode::NONE || m == ColumnarStorageMode::REPLICA;
  };
  const bool mode_ok = (old_tbl.columnar_mode == new_tbl.columnar_mode) ||
                       (is_heap_family_mode(old_tbl.columnar_mode) &&
                        is_heap_family_mode(new_tbl.columnar_mode));

  return old_tbl.table_id == new_tbl.table_id &&
         old_tbl.schema_name == new_tbl.schema_name &&
         old_tbl.table_name == new_tbl.table_name &&
         old_tbl.schema_version == new_tbl.schema_version &&
         old_tbl.next_col_id == new_tbl.next_col_id &&
         old_tbl.next_fk_id == new_tbl.next_fk_id &&
         old_tbl.min_compatible_read_ts == new_tbl.min_compatible_read_ts &&
         old_tbl.pending_min_compatible_read_ts_stamp ==
             new_tbl.pending_min_compatible_read_ts_stamp &&
         old_tbl.pk_constraint_name == new_tbl.pk_constraint_name &&
         old_tbl.columns == new_tbl.columns &&
         old_tbl.pk_col_indices == new_tbl.pk_col_indices &&
         old_tbl.has_hidden_rowid == new_tbl.has_hidden_rowid &&
         old_tbl.indexes == new_tbl.indexes &&
         old_tbl.check_constraints == new_tbl.check_constraints &&
         old_tbl.foreign_keys == new_tbl.foreign_keys &&
         old_tbl.extended_stats == new_tbl.extended_stats &&
         old_tbl.schema_history == new_tbl.schema_history &&
         old_tbl.storage_id == new_tbl.storage_id &&
         old_tbl.storage_history == new_tbl.storage_history &&
         old_tbl.is_partitioned == new_tbl.is_partitioned &&
         old_tbl.parent_table_id == new_tbl.parent_table_id &&
         old_tbl.partition_spec == new_tbl.partition_spec &&
         old_tbl.partition_bound == new_tbl.partition_bound && mode_ok &&
         old_tbl.storage_tier == new_tbl.storage_tier &&
         old_tbl.pax_ledger_artifact_id == new_tbl.pax_ledger_artifact_id &&
         old_tbl.auto_created_partition == new_tbl.auto_created_partition &&
         old_tbl.is_internal_backing == new_tbl.is_internal_backing;
}

// Returns true iff `old_tbl` and `new_tbl` differ strictly in `storage_id` /
// `storage_history` (used by `APPEND_ONLY` `S_stage` micro-batch
// flushes so `storage_gen_epoch` bumps cleanly without bumping `schema_epoch`).
[[nodiscard]] bool TableDiffersOnlyInStorageGeneration(
    const TableCatalogEntry& old_tbl,
    const TableCatalogEntry& new_tbl) noexcept {
  return old_tbl.table_id == new_tbl.table_id &&
         old_tbl.schema_name == new_tbl.schema_name &&
         old_tbl.table_name == new_tbl.table_name &&
         old_tbl.schema_version == new_tbl.schema_version &&
         old_tbl.next_col_id == new_tbl.next_col_id &&
         old_tbl.next_fk_id == new_tbl.next_fk_id &&
         old_tbl.min_compatible_read_ts == new_tbl.min_compatible_read_ts &&
         old_tbl.pending_min_compatible_read_ts_stamp ==
             new_tbl.pending_min_compatible_read_ts_stamp &&
         old_tbl.pk_constraint_name == new_tbl.pk_constraint_name &&
         old_tbl.columns == new_tbl.columns &&
         old_tbl.pk_col_indices == new_tbl.pk_col_indices &&
         old_tbl.has_hidden_rowid == new_tbl.has_hidden_rowid &&
         old_tbl.indexes == new_tbl.indexes &&
         old_tbl.check_constraints == new_tbl.check_constraints &&
         old_tbl.foreign_keys == new_tbl.foreign_keys &&
         old_tbl.extended_stats == new_tbl.extended_stats &&
         old_tbl.schema_history == new_tbl.schema_history &&
         old_tbl.columnar_options == new_tbl.columnar_options &&
         old_tbl.columnar_replica == new_tbl.columnar_replica &&
         old_tbl.toast_options == new_tbl.toast_options &&
         old_tbl.is_partitioned == new_tbl.is_partitioned &&
         old_tbl.parent_table_id == new_tbl.parent_table_id &&
         old_tbl.partition_spec == new_tbl.partition_spec &&
         old_tbl.partition_bound == new_tbl.partition_bound &&
         old_tbl.partition_policy == new_tbl.partition_policy &&
         old_tbl.columnar_mode == new_tbl.columnar_mode &&
         old_tbl.storage_tier == new_tbl.storage_tier &&
         old_tbl.pax_ledger_artifact_id == new_tbl.pax_ledger_artifact_id &&
         old_tbl.auto_created_partition == new_tbl.auto_created_partition &&
         old_tbl.is_internal_backing == new_tbl.is_internal_backing;
}

// Returns true iff `old_mv` and `new_mv` are identical across every structural
// and policy field, differing strictly in incremental materialization state
// (`is_populated`, watermark, refresh timestamps). Enables targeted
// `watermark_epoch`-only bumps without invalidating structural metadata or
// global `schema_ddl_epoch`.
[[nodiscard]] bool MatviewDiffersOnlyInWatermark(
    const MaterializedViewCatalogEntry& old_mv,
    const MaterializedViewCatalogEntry& new_mv) noexcept {
  return old_mv.matview_id == new_mv.matview_id &&
         old_mv.schema_id == new_mv.schema_id &&
         old_mv.schema_name == new_mv.schema_name &&
         old_mv.view_name == new_mv.view_name &&
         old_mv.query_sql == new_mv.query_sql &&
         old_mv.source_table_id == new_mv.source_table_id &&
         old_mv.source_schema_name == new_mv.source_schema_name &&
         old_mv.source_table_name == new_mv.source_table_name &&
         old_mv.dep_source_col_ids == new_mv.dep_source_col_ids &&
         old_mv.backing_table_id == new_mv.backing_table_id &&
         old_mv.backing_table_name == new_mv.backing_table_name &&
         old_mv.columns == new_mv.columns &&
         old_mv.bucket_spec == new_mv.bucket_spec &&
         old_mv.policy == new_mv.policy &&
         old_mv.group_key_col_indices == new_mv.group_key_col_indices;
}

}  // namespace

// =============================================================================
// Commit-Time Validation, Stamping, Staging & Atomic Publication
// =============================================================================

Status CatalogStore::ValidateStageAndCommitDdl(
    uint64_t txn_id, uint64_t base_read_ts, bool is_snapshot_isolated,
    uint64_t effective_commit_ts,
    const std::vector<StagedMetaWrite>& meta_writes,
    const TxnDdlJournal& ddl_journal, StorageWriteBatch* batch,
    bool* has_surviving_ddl_writes_out,
    const std::function<Status(bool has_surviving_ddl_writes)>&
        write_and_publish_fn) {
  assert(batch != nullptr && has_surviving_ddl_writes_out != nullptr);
  *has_surviving_ddl_writes_out = false;

  std::shared_ptr<const CatalogSnapshot> committed;
  std::shared_ptr<const CatalogSnapshot> base_snap;
  bool base_pruned = false;
  {
    StripedSnapshotLock::ReadGuard lock(snapshot_lock_, txn_id);
    committed = committed_history_.back().snapshot;
    if (is_snapshot_isolated) {
      base_pruned = (base_read_ts < committed_history_.front().commit_ts);
      base_snap = SnapshotForReadTsLocked(base_read_ts);
    } else {
      base_snap = committed;
    }
  }

  auto exists_in_committed = [&](char kind, uint32_t obj_id) -> bool {
    switch (kind) {
      case KeyCodec::kMetaTableKind:
        return committed->tables_by_id.contains(obj_id);
      case KeyCodec::kMetaSchemaKind:
        return committed->schemas_by_id.contains(obj_id);
      case KeyCodec::kMetaViewKind:
        return committed->views_by_id.contains(obj_id);
      case KeyCodec::kMetaTypeKind:
        return committed->types_by_id.contains(obj_id);
      case KeyCodec::kMetaSequenceKind:
        return committed->sequences_by_id.contains(obj_id);
      case KeyCodec::kMetaMatviewKind:
        return committed->matviews_by_id.contains(obj_id);
      default:
        return false;
    }
  };

  // Optimistic per-object concurrency check for non-`READ_COMMITTED` DDL
  // transactions: reject with `40001 SERIALIZATION_FAILURE` if any `0x03`
  // object mutated or deleted by this transaction changed or was dropped
  // between `base_snap` (`base_read_ts`) and `committed` (`latest`), or if
  // `base_read_ts` predates the oldest retained snapshot while `obj_id` exists
  // in `committed`.
  if (is_snapshot_isolated &&
      (base_snap.get() != committed.get() || base_pruned)) {
    for (const StagedMetaWrite& mw : meta_writes) {
      char kind = 0;
      uint32_t obj_id = 0;
      if (!KeyCodec::DecodeMetaKey(mw.key, &kind, &obj_id) || obj_id == 0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "CatalogStore::ValidateStageAndCommitDdl malformed 0x03 key");
      }

      if (base_pruned) {
        if (exists_in_committed(kind, obj_id)) {
          return Status::Error(
              SqlState::SERIALIZATION_FAILURE,
              "could not serialize access due to concurrent schema change");
        }
        continue;
      }

      bool conflict = false;
      switch (kind) {
        case KeyCodec::kMetaTableKind: {
          if (const auto bit = base_snap->table_epochs.find(obj_id);
              bit != base_snap->table_epochs.end()) {
            const auto lit = committed->table_epochs.find(obj_id);
            if (lit == committed->table_epochs.end() ||
                lit->second != bit->second) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaViewKind: {
          if (const auto bit = base_snap->view_schema_epochs.find(obj_id);
              bit != base_snap->view_schema_epochs.end()) {
            const auto lit = committed->view_schema_epochs.find(obj_id);
            if (lit == committed->view_schema_epochs.end() ||
                lit->second != bit->second) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaSchemaKind: {
          if (const auto bit = base_snap->schemas_by_id.find(obj_id);
              bit != base_snap->schemas_by_id.end()) {
            const auto lit = committed->schemas_by_id.find(obj_id);
            if (lit == committed->schemas_by_id.end() ||
                !(lit->second == bit->second)) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaTypeKind: {
          if (const auto bit = base_snap->types_by_id.find(obj_id);
              bit != base_snap->types_by_id.end() && bit->second != nullptr) {
            const auto lit = committed->types_by_id.find(obj_id);
            if (lit == committed->types_by_id.end() || lit->second == nullptr ||
                !(*lit->second == *bit->second)) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaSequenceKind: {
          if (const auto bit = base_snap->sequences_by_id.find(obj_id);
              bit != base_snap->sequences_by_id.end()) {
            const auto lit = committed->sequences_by_id.find(obj_id);
            if (lit == committed->sequences_by_id.end() ||
                !(lit->second == bit->second)) {
              conflict = true;
            }
          }
          break;
        }
        case KeyCodec::kMetaMatviewKind: {
          if (const auto bit = base_snap->matview_epochs.find(obj_id);
              bit != base_snap->matview_epochs.end()) {
            const auto lit = committed->matview_epochs.find(obj_id);
            if (lit == committed->matview_epochs.end() ||
                lit->second != bit->second) {
              conflict = true;
            }
          }
          break;
        }
        default:
          break;
      }

      if (conflict) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent schema change");
      }
    }
  }

  // Build candidate next committed snapshot by shallow-copying `*committed`
  // (zero `TableCatalogEntry` deep copies), applying surviving `0x03` deltas
  // incrementally, suppressing ghost tombstones for IDs absent from
  // `committed`, and stamping `pending_*_commit_ts_stamp` fields to
  // `effective_commit_ts`.
  auto next_snap = std::make_shared<CatalogSnapshot>(*committed);

  struct FinalMetaOp {
    std::string key;
    bool is_delete = false;
    std::string value;
  };
  std::vector<FinalMetaOp> final_meta_ops;
  final_meta_ops.reserve(meta_writes.size());

  std::vector<CatalogSnapshot::ObjectDelta> applied_deltas;
  applied_deltas.reserve(meta_writes.size());

  std::vector<uint32_t> dropped_committed_table_ids;
  std::vector<uint32_t> upserted_table_ids;
  std::unordered_set<uint32_t> bumped_table_ids;
  bool schema_changed = false;
  std::vector<SequenceManager::CommitLockGuard::SeqCommitOp> seq_ops;
  std::unordered_set<uint32_t> seen_seq_ops;

  // Aggregate per-table epoch mutation flags across the transaction so a
  // multi-action `ALTER TABLE` mixing schema DDL + replica options still bumps
  // `schema_epoch` alongside `replica_epoch`, while pure replica-option,
  // partition-topology, and `APPEND_ONLY` staging-generation mutations bump
  // only their isolated epochs without aborting concurrent snapshot writers.
  struct AggEpochMutation {
    bool schema_mutated = false;
    bool replica_mutated = false;
    bool topology_mutated = false;
    bool storage_gen_mutated = false;
    bool cagg_mutated = false;
  };
  ankerl::unordered_dense::map<uint32_t, AggEpochMutation> table_epoch_muts;
  for (const TxnDdlJournal::TableEpochMutation& mut :
       ddl_journal.table_epoch_mutations()) {
    auto& slot = table_epoch_muts[mut.table_id];
    slot.schema_mutated = slot.schema_mutated || mut.schema_mutated;
    slot.replica_mutated = slot.replica_mutated || mut.replica_mutated;
    slot.topology_mutated = slot.topology_mutated || mut.topology_mutated;
    slot.storage_gen_mutated =
        slot.storage_gen_mutated || mut.storage_gen_mutated;
    slot.cagg_mutated = slot.cagg_mutated || mut.cagg_mutated;
  }

  for (const StagedMetaWrite& mw : meta_writes) {
    char kind = 0;
    uint32_t obj_id = 0;
    if (!KeyCodec::DecodeMetaKey(mw.key, &kind, &obj_id) || obj_id == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CatalogStore::ValidateStageAndCommitDdl malformed "
                           "0x03 key");
    }

    const bool existed_committed = exists_in_committed(kind, obj_id);

    // Ghost-delete suppression (`CREATE X; DROP X; COMMIT;`): skip emitting
    // UDT tombstones for IDs never committed to `cf_meta`.
    if (mw.is_delete && !existed_committed) {
      continue;
    }

    std::string stamped_bytes = mw.value;
    CatalogSnapshot::ObjectDelta delta;
    if (Status st = catalog_detail::DecodeMetaWriteToDelta(
            kind, obj_id, mw.is_delete, mw.value, &delta, effective_commit_ts,
            (!mw.is_delete && kind == KeyCodec::kMetaTableKind) ? &stamped_bytes
                                                                : nullptr);
        !st.ok()) {
      return st;
    }

    final_meta_ops.push_back(
        FinalMetaOp{mw.key, mw.is_delete, std::move(stamped_bytes)});

    if (kind == KeyCodec::kMetaTableKind) {
      if (mw.is_delete) {
        dropped_committed_table_ids.push_back(obj_id);
        next_snap->table_epochs.erase(obj_id);
      } else {
        upserted_table_ids.push_back(obj_id);
        const auto ep_it = next_snap->table_epochs.find(obj_id);
        if (ep_it == next_snap->table_epochs.end()) {
          next_snap->table_epochs.emplace(obj_id,
                                          TableEpochState{1u, 1u, 1u, 1u, 1u});
          bumped_table_ids.insert(obj_id);
        } else {
          const auto mut_it = table_epoch_muts.find(obj_id);
          const auto old_tbl_it = committed->tables_by_id.find(obj_id);
          const bool has_old_and_new =
              (old_tbl_it != committed->tables_by_id.end() &&
               old_tbl_it->second != nullptr && delta.table != nullptr);
          const bool replica_spec_changed =
              has_old_and_new && (old_tbl_it->second->columnar_options !=
                                      delta.table->columnar_options ||
                                  old_tbl_it->second->columnar_replica !=
                                      delta.table->columnar_replica ||
                                  old_tbl_it->second->partition_policy !=
                                      delta.table->partition_policy);
          const bool toast_opts_changed =
              has_old_and_new &&
              (old_tbl_it->second->toast_options != delta.table->toast_options);
          const bool non_online_relopt_changed =
              !has_old_and_new || !TableDiffersOnlyInOnlineReloptions(
                                      *old_tbl_it->second, *delta.table);
          const bool online_relopt_only =
              !non_online_relopt_changed &&
              ((mut_it != table_epoch_muts.end() &&
                !mut_it->second.schema_mutated &&
                mut_it->second.replica_mutated) ||
               (toast_opts_changed && (mut_it == table_epoch_muts.end() ||
                                       !mut_it->second.schema_mutated)));
          const bool storage_gen_only = has_old_and_new &&
                                        mut_it != table_epoch_muts.end() &&
                                        !mut_it->second.schema_mutated &&
                                        mut_it->second.storage_gen_mutated &&
                                        TableDiffersOnlyInStorageGeneration(
                                            *old_tbl_it->second, *delta.table);

          if (online_relopt_only) {
            if (replica_spec_changed || (mut_it != table_epoch_muts.end() &&
                                         mut_it->second.replica_mutated)) {
              ++ep_it->second.replica_epoch;
            }
          } else if (storage_gen_only) {
            ++ep_it->second.storage_gen_epoch;
          } else {
            ++ep_it->second.schema_epoch;
            if ((mut_it != table_epoch_muts.end() &&
                 mut_it->second.replica_mutated) ||
                replica_spec_changed) {
              ++ep_it->second.replica_epoch;
            }
            bumped_table_ids.insert(obj_id);
          }

          if (mut_it != table_epoch_muts.end() &&
              mut_it->second.topology_mutated) {
            ++ep_it->second.topology_epoch;
          }
          if (mut_it != table_epoch_muts.end() &&
              mut_it->second.storage_gen_mutated && !storage_gen_only) {
            ++ep_it->second.storage_gen_epoch;
          }
          if (mut_it != table_epoch_muts.end() && mut_it->second.cagg_mutated) {
            ++ep_it->second.cagg_epoch;
          }
        }
      }
    } else if (kind == KeyCodec::kMetaViewKind) {
      if (mw.is_delete) {
        next_snap->view_schema_epochs.erase(obj_id);
      } else {
        uint64_t& ep = next_snap->view_schema_epochs[obj_id];
        ep = (ep == 0u) ? 1u : (ep + 1u);
      }
    } else if (kind == KeyCodec::kMetaMatviewKind) {
      if (mw.is_delete) {
        next_snap->matview_epochs.erase(obj_id);
      } else {
        const auto ep_it = next_snap->matview_epochs.find(obj_id);
        if (ep_it == next_snap->matview_epochs.end()) {
          next_snap->matview_epochs.emplace(obj_id, MatviewEpochState{1u, 1u});
        } else {
          const auto old_mv_it = committed->matviews_by_id.find(obj_id);
          const bool watermark_only =
              old_mv_it != committed->matviews_by_id.end() &&
              old_mv_it->second != nullptr && delta.matview != nullptr &&
              MatviewDiffersOnlyInWatermark(*old_mv_it->second, *delta.matview);
          if (watermark_only) {
            ++ep_it->second.watermark_epoch;
          } else {
            ++ep_it->second.schema_epoch;
            ++ep_it->second.watermark_epoch;
          }
        }
      }
    } else if (kind == KeyCodec::kMetaSchemaKind) {
      schema_changed = true;
    } else if (kind == KeyCodec::kMetaSequenceKind) {
      SequenceManager::CommitLockGuard::SeqCommitOp op;
      op.seq_id = obj_id;
      op.is_delete = mw.is_delete;
      op.existed_committed = existed_committed;
      if (existed_committed) {
        op.prev_def = committed->sequences_by_id.at(obj_id);
      }
      if (!mw.is_delete && delta.sequence.has_value()) {
        op.new_def = *delta.sequence;
        if (auto rt = ddl_journal.FindLatestSeqRuntime(obj_id);
            rt.has_value() && !rt->altered_committed_without_restart) {
          op.has_staged_runtime = true;
          op.staged_last_val = rt->last_val;
          op.staged_is_called = rt->is_called;
        }
      }
      seq_ops.push_back(std::move(op));
      seen_seq_ops.insert(obj_id);
    }

    applied_deltas.push_back(std::move(delta));
  }

  // Incrementally update primary maps and all derived lookup indexes while
  // validating cross-namespace `(schema, name)` uniqueness and cross-object
  // referential integrity before touching `SequenceManager` locks or
  // `StorageWriteBatch`.
  if (!applied_deltas.empty()) {
    if (Status st = next_snap->ApplyIncrementalMetaDelta(applied_deltas);
        !st.ok()) {
      return st;
    }

    const bool rr_snapshot_diverged =
        is_snapshot_isolated &&
        (base_snap.get() != committed.get() || base_pruned);

    auto make_ref_error = [&](SqlState fallback_state,
                              std::string fallback_msg) -> Status {
      if (rr_snapshot_diverged) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent schema change");
      }
      return Status::Error(fallback_state, std::move(fallback_msg));
    };

    // (a) Verify every surviving schema-scoped object (including extended
    //     statistics and indexes on mutated/created tables) still resides in a
    //     live schema in `next_snap`.
    auto verify_schema_alive = [&](std::string_view sch_name) -> Status {
      if (next_snap->schema_id_by_name.contains(sch_name)) {
        return Status::Ok();
      }
      if (is_snapshot_isolated &&
          (base_pruned || base_snap->schema_id_by_name.contains(sch_name))) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent schema change");
      }
      return Status::Error(
          SqlState::INVALID_SCHEMA_NAME,
          "schema \"" + std::string(sch_name) + "\" does not exist");
    };

    auto verify_custom_types_alive = [&](auto&& self,
                                         const LogicalType& t) -> Status {
      if (t.id == TypeId::ARRAY && t.extra_info != nullptr) {
        return self(self, t.ArrayElemType());
      }
      if (t.id == TypeId::STRUCT) {
        const StructTypeInfo* si = t.GetStructInfo();
        if (si != nullptr) {
          if (si->type_oid != 0 &&
              !next_snap->types_by_id.contains(si->type_oid)) {
            return make_ref_error(SqlState::UNDEFINED_OBJECT,
                                  "type with oid " +
                                      std::to_string(si->type_oid) +
                                      " does not exist");
          }
          for (const StructField& f : si->fields) {
            if (Status st = self(self, f.type); !st.ok()) {
              return st;
            }
          }
        }
      }
      return Status::Ok();
    };

    ankerl::unordered_dense::set<std::string_view> disappeared_schema_names;
    ankerl::unordered_dense::set<std::string_view> renamed_target_schema_names;
    ankerl::unordered_dense::set<uint32_t> dropped_tids;
    ankerl::unordered_dense::set<uint32_t> dropped_vids;
    ankerl::unordered_dense::set<uint32_t> dropped_mvids;
    ankerl::unordered_dense::set<uint32_t> dropped_typids;

    for (const CatalogSnapshot::ObjectDelta& d : applied_deltas) {
      if (d.kind == KeyCodec::kMetaSchemaKind) {
        if (const auto sit = committed->schemas_by_id.find(d.obj_id);
            sit != committed->schemas_by_id.end()) {
          if (d.is_delete) {
            if (!next_snap->schema_id_by_name.contains(
                    sit->second.schema_name)) {
              disappeared_schema_names.insert(sit->second.schema_name);
            }
          } else if (d.schema.has_value() &&
                     d.schema->schema_name != sit->second.schema_name) {
            if (!next_snap->schema_id_by_name.contains(
                    sit->second.schema_name)) {
              disappeared_schema_names.insert(sit->second.schema_name);
            }
            renamed_target_schema_names.insert(d.schema->schema_name);
          }
        }
        continue;
      }

      if (d.is_delete) {
        if (d.kind == KeyCodec::kMetaTableKind) {
          dropped_tids.insert(d.obj_id);
        } else if (d.kind == KeyCodec::kMetaViewKind) {
          dropped_vids.insert(d.obj_id);
        } else if (d.kind == KeyCodec::kMetaMatviewKind) {
          dropped_mvids.insert(d.obj_id);
        } else if (d.kind == KeyCodec::kMetaTypeKind) {
          dropped_typids.insert(d.obj_id);
        }
        continue;
      }

      switch (d.kind) {
        case KeyCodec::kMetaTableKind:
          if (d.table != nullptr) {
            if (Status st = verify_schema_alive(d.table->schema_name);
                !st.ok()) {
              return st;
            }
            for (const IndexCatalogEntry& idx : d.table->indexes) {
              if (Status st = verify_schema_alive(idx.schema_name); !st.ok()) {
                return st;
              }
            }
            for (const ExtendedStatDef& ext : d.table->extended_stats) {
              if (Status st = verify_schema_alive(ext.schema_name); !st.ok()) {
                return st;
              }
            }
            for (const ColumnDef& col : d.table->columns) {
              if (Status st = verify_custom_types_alive(
                      verify_custom_types_alive, col.type);
                  !st.ok()) {
                return st;
              }
            }

            // (c1) Verify every outgoing FK on a created/mutated table still
            //      targets a live parent table with a covering PK/unique key.
            for (const ForeignKeyConstraintDef& fk : d.table->foreign_keys) {
              const auto pit = next_snap->tables_by_id.find(fk.ref_table_id);
              if (pit == next_snap->tables_by_id.end() ||
                  pit->second == nullptr) {
                return make_ref_error(SqlState::UNDEFINED_TABLE,
                                      "referenced table with id " +
                                          std::to_string(fk.ref_table_id) +
                                          " does not exist");
              }
              if (!HasCoveringUniqueKey(*pit->second, fk.ref_col_ids)) {
                return make_ref_error(
                    SqlState::INVALID_FOREIGN_KEY,
                    "there is no unique constraint matching given keys for "
                    "referenced table \"" +
                        pit->second->table_name + "\"");
              }
            }

            // If an altered table had unique/PK constraints modified, verify
            // every surviving child FK referencing it still has a covering key.
            if (const auto rfk_it =
                    next_snap->referencing_fks_by_target_id.find(d.obj_id);
                rfk_it != next_snap->referencing_fks_by_target_id.end()) {
              for (const CatalogSnapshot::ReverseFkEntry& entry :
                   rfk_it->second) {
                if (!HasCoveringUniqueKey(*d.table, entry.fk.ref_col_ids)) {
                  return make_ref_error(
                      SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                      "cannot alter table \"" + d.table->table_name +
                          "\" because foreign key constraint \"" +
                          entry.fk.name + "\" depends on its unique key");
                }
              }
            }
            // Verify every surviving Continuous Aggregate referencing this
            // altered table still finds every depended-on `col_id`.
            for (const auto& [mvid, mv] : next_snap->matviews_by_id) {
              (void)mvid;
              if (mv == nullptr || mv->source_table_id != d.obj_id) {
                continue;
              }
              for (uint32_t dep_cid : mv->dep_source_col_ids) {
                bool col_exists = false;
                for (const ColumnDef& col : d.table->columns) {
                  if (col.col_id == dep_cid) {
                    col_exists = true;
                    break;
                  }
                }
                if (!col_exists) {
                  return make_ref_error(
                      SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                      "cannot alter table \"" + d.table->table_name +
                          "\" because materialized view \"" + mv->view_name +
                          "\" depends on column id " + std::to_string(dep_cid));
                }
              }
            }
          }
          break;

        case KeyCodec::kMetaViewKind:
          if (d.view != nullptr) {
            if (Status st = verify_schema_alive(d.view->schema_name);
                !st.ok()) {
              return st;
            }
            // (c2) Verify all objects depended upon by a created/mutated view
            //      still exist in `next_snap`.
            for (uint32_t dep_tid : d.view->dep_table_ids) {
              if (!next_snap->tables_by_id.contains(dep_tid)) {
                return make_ref_error(SqlState::UNDEFINED_TABLE,
                                      "relation referenced by view \"" +
                                          d.view->view_name +
                                          "\" does not exist");
              }
            }
            for (uint32_t dep_vid : d.view->dep_view_ids) {
              if (!next_snap->views_by_id.contains(dep_vid)) {
                return make_ref_error(SqlState::UNDEFINED_TABLE,
                                      "view referenced by view \"" +
                                          d.view->view_name +
                                          "\" does not exist");
              }
            }
            for (uint32_t dep_mvid : d.view->dep_matview_ids) {
              if (!next_snap->matviews_by_id.contains(dep_mvid)) {
                return make_ref_error(
                    SqlState::UNDEFINED_TABLE,
                    "materialized view referenced by view \"" +
                        d.view->view_name + "\" does not exist");
              }
            }
            for (uint32_t dep_typid : d.view->dep_type_ids) {
              if (!next_snap->types_by_id.contains(dep_typid)) {
                return make_ref_error(SqlState::UNDEFINED_OBJECT,
                                      "type referenced by view \"" +
                                          d.view->view_name +
                                          "\" does not exist");
              }
            }
          }
          break;

        case KeyCodec::kMetaTypeKind:
          if (d.type != nullptr) {
            if (Status st = verify_schema_alive(d.type->schema_name);
                !st.ok()) {
              return st;
            }
            for (const StructField& field : d.type->fields) {
              if (Status st = verify_custom_types_alive(
                      verify_custom_types_alive, field.type);
                  !st.ok()) {
                return st;
              }
            }
          }
          break;

        case KeyCodec::kMetaSequenceKind:
          if (d.sequence.has_value()) {
            if (Status st = verify_schema_alive(d.sequence->schema_name);
                !st.ok()) {
              return st;
            }
            // (c3) Verify `OWNED BY` target table still exists in `next_snap`.
            if (d.sequence->owned_by_table_id != 0 &&
                !next_snap->tables_by_id.contains(
                    d.sequence->owned_by_table_id)) {
              return make_ref_error(SqlState::UNDEFINED_TABLE,
                                    "table owning sequence \"" +
                                        d.sequence->seq_name +
                                        "\" does not exist");
            }
          }
          break;

        case KeyCodec::kMetaMatviewKind:
          if (d.matview != nullptr) {
            if (Status st = verify_schema_alive(d.matview->schema_name);
                !st.ok()) {
              return st;
            }
            // Verify source table, backing table, and all referenced source
            // columns still exist in `next_snap` (protects `REPEATABLE READ`
            // DDL transactions against concurrent `DROP TABLE` / `DROP COLUMN`).
            const auto src_it =
                next_snap->tables_by_id.find(d.matview->source_table_id);
            if (src_it == next_snap->tables_by_id.end() ||
                src_it->second == nullptr) {
              return make_ref_error(
                  SqlState::UNDEFINED_TABLE,
                  "source table referenced by materialized view \"" +
                      d.matview->view_name + "\" does not exist");
            }
            if (!next_snap->tables_by_id.contains(
                    d.matview->backing_table_id)) {
              return make_ref_error(SqlState::UNDEFINED_TABLE,
                                    "backing table for materialized view \"" +
                                        d.matview->view_name +
                                        "\" does not exist");
            }
            for (uint32_t dep_cid : d.matview->dep_source_col_ids) {
              bool col_exists = false;
              for (const ColumnDef& col : src_it->second->columns) {
                if (col.col_id == dep_cid) {
                  col_exists = true;
                  break;
                }
              }
              if (!col_exists) {
                return make_ref_error(
                    SqlState::UNDEFINED_COLUMN,
                    "column referenced by materialized view \"" +
                        d.matview->view_name + "\" does not exist");
              }
            }
          }
          break;

        default:
          break;
      }
    }

    // (b) Verify any schema whose old name disappeared in `next_snap` (either
    //     dropped OR renamed via `ALTER SCHEMA s RENAME TO s2`) has ZERO
    //     remaining tables, indexes, extended stats, views, types, or sequences
    //     still referencing that old schema name — and for `ALTER SCHEMA
    //     RENAME`, zero surviving views depending on objects in the renamed
    //     schema.
    if (!disappeared_schema_names.empty()) {
      auto check_no_orphan = [&](std::string_view sch_name) -> Status {
        if (!disappeared_schema_names.contains(sch_name)) {
          return Status::Ok();
        }
        return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                              "cannot drop or rename schema \"" +
                                  std::string(sch_name) +
                                  "\" because other objects depend on it");
      };
      for (const auto& [tid, tbl] : next_snap->tables_by_id) {
        (void)tid;
        if (tbl != nullptr) {
          if (Status st = check_no_orphan(tbl->schema_name); !st.ok()) {
            return st;
          }
          for (const IndexCatalogEntry& idx : tbl->indexes) {
            if (Status st = check_no_orphan(idx.schema_name); !st.ok()) {
              return st;
            }
          }
          for (const ExtendedStatDef& ext : tbl->extended_stats) {
            if (Status st = check_no_orphan(ext.schema_name); !st.ok()) {
              return st;
            }
          }
        }
      }
      for (const auto& [vid, view] : next_snap->views_by_id) {
        (void)vid;
        if (view != nullptr) {
          if (Status st = check_no_orphan(view->schema_name); !st.ok()) {
            return st;
          }
        }
      }
      for (const auto& [mvid, mv] : next_snap->matviews_by_id) {
        (void)mvid;
        if (mv != nullptr) {
          if (Status st = check_no_orphan(mv->schema_name); !st.ok()) {
            return st;
          }
        }
      }
      for (const auto& [typid, ct] : next_snap->types_by_id) {
        (void)typid;
        if (ct != nullptr) {
          if (Status st = check_no_orphan(ct->schema_name); !st.ok()) {
            return st;
          }
        }
      }
      for (const auto& [sid, seq] : next_snap->sequences_by_id) {
        (void)sid;
        if (Status st = check_no_orphan(seq.schema_name); !st.ok()) {
          return st;
        }
      }
    }

    if (!renamed_target_schema_names.empty()) {
      ankerl::unordered_dense::set<uint32_t> renamed_tids;
      ankerl::unordered_dense::set<uint32_t> renamed_vids;
      ankerl::unordered_dense::set<uint32_t> renamed_mvids;
      ankerl::unordered_dense::set<uint32_t> renamed_typids;
      for (const auto& [tid, tbl] : next_snap->tables_by_id) {
        if (tbl != nullptr &&
            renamed_target_schema_names.contains(tbl->schema_name)) {
          renamed_tids.insert(tid);
        }
      }
      for (const auto& [vid, view] : next_snap->views_by_id) {
        if (view != nullptr &&
            renamed_target_schema_names.contains(view->schema_name)) {
          renamed_vids.insert(vid);
        }
      }
      for (const auto& [mvid, mv] : next_snap->matviews_by_id) {
        if (mv != nullptr &&
            renamed_target_schema_names.contains(mv->schema_name)) {
          renamed_mvids.insert(mvid);
        }
      }
      for (const auto& [typid, ct] : next_snap->types_by_id) {
        if (ct != nullptr &&
            renamed_target_schema_names.contains(ct->schema_name)) {
          renamed_typids.insert(typid);
        }
      }
      for (const auto& [mvid, mv] : next_snap->matviews_by_id) {
        (void)mvid;
        if (mv == nullptr) {
          continue;
        }
        if (renamed_tids.contains(mv->source_table_id)) {
          return make_ref_error(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot rename schema because materialized view \"" +
                  mv->view_name + "\" depends on objects in it");
        }
      }
      for (const auto& [vid, view] : next_snap->views_by_id) {
        (void)vid;
        if (view == nullptr) {
          continue;
        }
        for (uint32_t dep_tid : view->dep_table_ids) {
          if (renamed_tids.contains(dep_tid)) {
            return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                  "cannot rename schema because view \"" +
                                      view->view_name +
                                      "\" depends on objects in it");
          }
        }
        for (uint32_t dep_vid : view->dep_view_ids) {
          if (renamed_vids.contains(dep_vid)) {
            return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                  "cannot rename schema because view \"" +
                                      view->view_name +
                                      "\" depends on objects in it");
          }
        }
        for (uint32_t dep_mvid : view->dep_matview_ids) {
          if (renamed_mvids.contains(dep_mvid)) {
            return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                  "cannot rename schema because view \"" +
                                      view->view_name +
                                      "\" depends on objects in it");
          }
        }
        for (uint32_t dep_typid : view->dep_type_ids) {
          if (renamed_typids.contains(dep_typid)) {
            return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                  "cannot rename schema because view \"" +
                                      view->view_name +
                                      "\" depends on objects in it");
          }
        }
        if (!renamed_typids.empty()) {
          for (const ViewColumnDef& vc : view->columns) {
            for (uint32_t renamed_tid : renamed_typids) {
              if (catalog_detail::LogicalTypeReferencesOid(vc.type,
                                                           renamed_tid)) {
                return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                      "cannot rename schema because view \"" +
                                          view->view_name +
                                          "\" depends on objects in it");
              }
            }
          }
        }
      }
    }

    // (c4) Verify no surviving object in `next_snap` still depends on any
    //      table, view, or composite type dropped in `applied_deltas`.
    if (!dropped_tids.empty()) {
      for (uint32_t tid : dropped_tids) {
        if (const auto rfk_it =
                next_snap->referencing_fks_by_target_id.find(tid);
            rfk_it != next_snap->referencing_fks_by_target_id.end()) {
          for (const CatalogSnapshot::ReverseFkEntry& entry : rfk_it->second) {
            if (entry.child_table_id != tid) {
              return make_ref_error(
                  SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                  "cannot drop table because foreign key constraint \"" +
                      entry.fk.name + "\" depends on it");
            }
          }
        }
      }
      for (const auto& [sid, seq] : next_snap->sequences_by_id) {
        (void)sid;
        if (seq.owned_by_table_id != 0 &&
            dropped_tids.contains(seq.owned_by_table_id)) {
          return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                "cannot drop table because sequence \"" +
                                    seq.seq_name + "\" depends on it");
        }
      }
      for (const auto& [mvid, mv] : next_snap->matviews_by_id) {
        (void)mvid;
        if (mv == nullptr) {
          continue;
        }
        if (dropped_tids.contains(mv->source_table_id) ||
            dropped_tids.contains(mv->backing_table_id)) {
          return make_ref_error(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table because materialized view \"" + mv->view_name +
                  "\" depends on it");
        }
      }
    }

    if (!dropped_tids.empty() || !dropped_vids.empty() ||
        !dropped_mvids.empty() || !dropped_typids.empty()) {
      for (const auto& [vid, view] : next_snap->views_by_id) {
        (void)vid;
        if (view == nullptr) {
          continue;
        }
        for (uint32_t dep_tid : view->dep_table_ids) {
          if (dropped_tids.contains(dep_tid)) {
            return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                  "cannot drop table because view \"" +
                                      view->view_name + "\" depends on it");
          }
        }
        for (uint32_t dep_vid : view->dep_view_ids) {
          if (dropped_vids.contains(dep_vid)) {
            return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                  "cannot drop view because view \"" +
                                      view->view_name + "\" depends on it");
          }
        }
        for (uint32_t dep_mvid : view->dep_matview_ids) {
          if (dropped_mvids.contains(dep_mvid)) {
            return make_ref_error(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop materialized view because view \"" +
                    view->view_name + "\" depends on it");
          }
        }
        for (uint32_t dep_typid : view->dep_type_ids) {
          if (dropped_typids.contains(dep_typid)) {
            return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                  "cannot drop type because view \"" +
                                      view->view_name + "\" depends on it");
          }
        }
        if (!dropped_typids.empty()) {
          for (const ViewColumnDef& vc : view->columns) {
            for (uint32_t doomed_tid : dropped_typids) {
              if (catalog_detail::LogicalTypeReferencesOid(vc.type,
                                                           doomed_tid)) {
                return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                      "cannot drop type because view \"" +
                                          view->view_name + "\" depends on it");
              }
            }
          }
        }
      }
    }

    if (!dropped_typids.empty()) {
      for (const auto& [tid, tbl] : next_snap->tables_by_id) {
        (void)tid;
        if (tbl == nullptr) {
          continue;
        }
        for (const ColumnDef& col : tbl->columns) {
          for (uint32_t doomed_tid : dropped_typids) {
            if (catalog_detail::LogicalTypeReferencesOid(col.type,
                                                         doomed_tid)) {
              return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                    "cannot drop type because column \"" +
                                        col.name + "\" of table \"" +
                                        tbl->table_name + "\" depends on it");
            }
          }
        }
      }
      for (const auto& [typid, ct] : next_snap->types_by_id) {
        (void)typid;
        if (ct == nullptr) {
          continue;
        }
        for (const StructField& field : ct->fields) {
          for (uint32_t doomed_tid : dropped_typids) {
            if (catalog_detail::LogicalTypeReferencesOid(field.type,
                                                         doomed_tid)) {
              return make_ref_error(SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                                    "cannot drop type because field \"" +
                                        field.name + "\" of type \"" +
                                        ct->type_name + "\" depends on it");
            }
          }
        }
      }
    }
  }

  // If a created, altered, or dropped child table changed its outgoing foreign
  // keys, bump each referenced live parent table's epoch so cached DML plans
  // on the parent refresh their pre-bound FK cascade metadata.
  //
  // For inherited outgoing FKs on declarative child partitions (`is_inherited
  // == true`), bump `topology_epoch` (never `schema_epoch`) so `PlanCache` on
  // the referenced table still refreshes while in-flight `REPEATABLE READ`
  // writers (including autonomous on-demand auto-partition `INSERT`s) never
  // hit spurious `40001 SERIALIZATION_FAILURE` on `VerifyOutgoingFks`.
  ankerl::unordered_dense::set<uint32_t> topo_bumped_fk_targets;
  auto bump_fk_targets_if_changed = [&](uint32_t child_tid) {
    const auto old_it = committed->tables_by_id.find(child_tid);
    const auto new_it = next_snap->tables_by_id.find(child_tid);
    const TableCatalogEntry* old_tbl = (old_it != committed->tables_by_id.end())
                                           ? old_it->second.get()
                                           : nullptr;
    const TableCatalogEntry* new_tbl = (new_it != next_snap->tables_by_id.end())
                                           ? new_it->second.get()
                                           : nullptr;
    const std::vector<ForeignKeyConstraintDef>* old_fks =
        (old_tbl != nullptr) ? &old_tbl->foreign_keys : nullptr;
    const std::vector<ForeignKeyConstraintDef>* new_fks =
        (new_tbl != nullptr) ? &new_tbl->foreign_keys : nullptr;
    const bool fks_unchanged =
        (old_fks == nullptr && new_fks == nullptr) ||
        (old_fks != nullptr && new_fks != nullptr && *old_fks == *new_fks);
    if (fks_unchanged) {
      return;
    }

    const bool child_is_partition =
        (old_tbl != nullptr && old_tbl->IsPartitionChild()) ||
        (new_tbl != nullptr && new_tbl->IsPartitionChild());

    auto bump_parent = [&](uint32_t parent_tid, bool is_inherited_fk) {
      if (parent_tid == child_tid ||
          !next_snap->tables_by_id.contains(parent_tid)) {
        return;
      }
      auto ep_it = next_snap->table_epochs.find(parent_tid);
      if (ep_it == next_snap->table_epochs.end()) {
        ep_it = next_snap->table_epochs
                    .emplace(parent_tid, TableEpochState{1u, 1u, 1u, 1u, 1u})
                    .first;
      }
      if (child_is_partition && is_inherited_fk) {
        if (topo_bumped_fk_targets.insert(parent_tid).second) {
          ++ep_it->second.topology_epoch;
        }
        return;
      }
      if (bumped_table_ids.insert(parent_tid).second) {
        ++ep_it->second.schema_epoch;
      }
    };
    if (old_fks != nullptr) {
      for (const ForeignKeyConstraintDef& fk : *old_fks) {
        bump_parent(fk.ref_table_id, fk.is_inherited);
      }
    }
    if (new_fks != nullptr) {
      for (const ForeignKeyConstraintDef& fk : *new_fks) {
        bump_parent(fk.ref_table_id, fk.is_inherited);
      }
    }
  };
  for (uint32_t tid : upserted_table_ids) {
    bump_fk_targets_if_changed(tid);
  }
  for (uint32_t tid : dropped_committed_table_ids) {
    bump_fk_targets_if_changed(tid);
  }

  // Apply standalone `topology_mutated` / `storage_gen_mutated` epoch bumps on
  // surviving tables whose own `cf_meta` bytes were NOT rewritten (e.g.,
  // partitioned parents when a child partition is created, attached, detached,
  // or dropped). Crucially, this leaves `schema_epoch` untouched so concurrent
  // `REPEATABLE READ` / `SERIALIZABLE` writers on sibling partitions never hit
  // spurious `40001 SERIALIZATION_FAILURE` aborts.
  ankerl::unordered_dense::set<uint32_t> upserted_tid_set(
      upserted_table_ids.begin(), upserted_table_ids.end());
  for (const auto& [tid, mut] : table_epoch_muts) {
    if (upserted_tid_set.contains(tid) ||
        !next_snap->tables_by_id.contains(tid)) {
      continue;
    }
    auto ep_it = next_snap->table_epochs.find(tid);
    if (ep_it == next_snap->table_epochs.end()) {
      ep_it = next_snap->table_epochs
                  .emplace(tid, TableEpochState{1u, 1u, 1u, 1u, 1u})
                  .first;
    }
    if (mut.schema_mutated) {
      ++ep_it->second.schema_epoch;
    }
    if (mut.topology_mutated) {
      ++ep_it->second.topology_epoch;
    }
    if (mut.storage_gen_mutated) {
      ++ep_it->second.storage_gen_epoch;
    }
    if (mut.replica_mutated) {
      ++ep_it->second.replica_epoch;
    }
    if (mut.cagg_mutated) {
      ++ep_it->second.cagg_epoch;
    }
  }

  // Filter `staged_rowid_next` to keyless tables that actually survived in
  // `next_snap` (so rolled-back `CREATE TABLE` leaves zero `cf_sys` residue),
  // and collect newly created committed table IDs so `SequenceManager` eagerly
  // registers their in-memory `AtomicRowIdSlot(1, 0)` slots before publishing
  // `committed_snapshot_`.
  std::vector<std::pair<uint32_t, int64_t>> surviving_rowid_hwms;
  for (const auto& [tid, next_rowid] : ddl_journal.staged_rowid_next()) {
    if (next_rowid > 1 && next_snap->tables_by_id.contains(tid)) {
      surviving_rowid_hwms.emplace_back(tid, next_rowid);
    }
  }
  std::vector<uint32_t> new_committed_table_ids;
  for (uint32_t tid : upserted_table_ids) {
    if (!committed->tables_by_id.contains(tid) &&
        next_snap->tables_by_id.contains(tid)) {
      new_committed_table_ids.push_back(tid);
    }
  }

  // Aggregate per-table write/stats effects (`TRUNCATE`, row-rewriting `ALTER`).
  struct AggEffect {
    bool clear_stats = false;
    bool mark_rewritten = false;
  };
  ankerl::unordered_dense::map<uint32_t, AggEffect> table_effects;
  for (const TxnDdlJournal::TableWriteEffect& eff :
       ddl_journal.table_write_effects()) {
    if (next_snap->tables_by_id.contains(eff.table_id)) {
      auto& slot = table_effects[eff.table_id];
      slot.clear_stats = slot.clear_stats || eff.clear_stats;
      slot.mark_rewritten = slot.mark_rewritten || eff.mark_rewritten;
    }
  }

  // Merge all deferred physical drop ranges and retired sidecar artifact IDs
  // from `ddl_journal`, deduplicating by `(kind, artifact_id)`.
  std::vector<std::pair<std::string, std::string>> merged_drop_ranges;
  std::vector<RetiredSidecarArtifact> merged_retired_sidecars;
  for (const TxnDdlJournal::DeferredDropOp& drop :
       ddl_journal.deferred_drops()) {
    for (const auto& r : drop.ranges) {
      merged_drop_ranges.push_back(r);
    }
    for (const RetiredSidecarArtifact& artifact : drop.retired_sidecars) {
      if (artifact.artifact_id != 0) {
        merged_retired_sidecars.push_back(artifact);
      }
    }
  }
  std::sort(
      merged_retired_sidecars.begin(), merged_retired_sidecars.end(),
      [](const RetiredSidecarArtifact& a, const RetiredSidecarArtifact& b) {
        if (a.kind != b.kind) {
          return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
        }
        return a.artifact_id < b.artifact_id;
      });
  merged_retired_sidecars.erase(std::unique(merged_retired_sidecars.begin(),
                                            merged_retired_sidecars.end()),
                                merged_retired_sidecars.end());

  const bool has_surviving_ddl_writes =
      !final_meta_ops.empty() || !merged_drop_ranges.empty() ||
      !merged_retired_sidecars.empty() || !table_effects.empty() ||
      !surviving_rowid_hwms.empty() || !seq_ops.empty() ||
      !ddl_journal.sys_deletes().empty() || !ddl_journal.sys_puts().empty();
  *has_surviving_ddl_writes_out = has_surviving_ddl_writes;

  if (!has_surviving_ddl_writes) {
    // Net-empty DDL (e.g., `CREATE TABLE t; DROP TABLE t; COMMIT;`): invoke
    // `write_and_publish_fn(false)` so pure data writes (if any) still commit
    // normally or read-only fast path runs without bumping `commit_ts`.
    Status st = write_and_publish_fn(/*has_surviving_ddl_writes=*/false);
    if (st.ok()) {
      std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
      ryow_cache_.erase(txn_id);
    }
    return st;
  }

  // Acquire sorted `SequenceManager` slot locks strictly BEFORE validating
  // `ALTER SEQUENCE` without `RESTART` and staging `WriteBatch`, holding them
  // across `write_and_publish_fn(true)` and `ApplyCommitted()` (acyclic DAG).
  auto seq_guard =
      seq_mgr_->AcquireCommitLocks(seq_ops, dropped_committed_table_ids);

  if (Status st = seq_guard.ValidateAndStageSysWrites(
          seq_ops, dropped_committed_table_ids, surviving_rowid_hwms,
          new_committed_table_ids, batch);
      !st.ok()) {
    return st;
  }

  // Stage surviving `cf_meta` UDT puts/deletes at `effective_commit_ts`.
  for (const FinalMetaOp& op : final_meta_ops) {
    if (op.is_delete) {
      batch->DeleteUdt(op.key, effective_commit_ts);
    } else {
      batch->PutUdt(op.key, effective_commit_ts, op.value);
    }
  }

  // Stage `cf_sys["stats:<tid>"]` deletions for dropped tables and cleared
  // stats (`TRUNCATE` / row-rewriting `ALTER TABLE`).
  for (uint32_t tid : dropped_committed_table_ids) {
    StatsManager::StageDeleteStats(tid, batch);
  }
  for (const auto& [tid, eff] : table_effects) {
    if (eff.clear_stats) {
      StatsManager::StageDeleteStats(tid, batch);
    }
  }

  // Stage explicit non-UDT `cf_sys` deletions (e.g., clearing a Phase-1 thaw
  // staging marker `thaw_staging:<S_hot>` or covered `cagg_dirty:` markers
  // atomically with the `cf_meta` update) and explicit `cf_sys` puts (e.g.,
  // monotonic `ttl_dropped_upper:<parent_tid>` on TTL partition drops).
  for (const std::string& sys_key : ddl_journal.sys_deletes()) {
    batch->DeleteSys(sys_key);
  }
  for (const auto& [sys_key, sys_val] : ddl_journal.sys_puts()) {
    batch->PutSys(sys_key, sys_val);
  }

  // Stage deferred physical drop record in `cf_sys["gc_drop:<id>"]` whenever
  // KV key ranges or retired sidecar artifacts exist.
  std::optional<DeferredDropEntry> staged_drop;
  if (!merged_drop_ranges.empty() || !merged_retired_sidecars.empty()) {
    DeferredDropEntry drop_entry;
    if (Status st = drop_queue_->StageDeferredDrop(
            effective_commit_ts, std::move(merged_drop_ranges), batch,
            &drop_entry, std::move(merged_retired_sidecars));
        !st.ok()) {
      return st;
    }
    staged_drop = std::move(drop_entry);
  }

  // Execute SSI validation + `watermark_->AllocateBatch(1)` + `WriteBatch` +
  // `watermark_->Complete()` + `ssi_manager_->FinalizeCommit()`.
  if (Status st = write_and_publish_fn(/*has_surviving_ddl_writes=*/true);
      !st.ok()) {
    return st;
  }

  // Durable commit succeeded: install new/updated/dropped `SequenceManager`
  // slots strictly BEFORE publishing `committed_snapshot_ = next_snap`, so any
  // concurrent dynamic `nextval()` / `setval()` observing a newly created
  // sequence in `committed_snapshot_` always finds its initialized `SeqSlot`
  // (including in-txn staged advances), and any reader still holding the old
  // snapshot for a dropped sequence immediately observes `42P01`.
  seq_guard.ApplyCommitted();

  if (!final_meta_ops.empty()) {
    // Sample `safe_gc_ts` strictly OUTSIDE `snapshot_lock_` (preserving the
    // leaf lock hierarchy) right after `write_and_publish_fn` published
    // `watermark_->Complete(effective_commit_ts, 1)`.
    const uint64_t safe_gc_ts = QuerySafeGcTsForCommit(txn_id);

    StripedSnapshotLock::WriteGuard lock(snapshot_lock_);
    const uint64_t next_epoch = ddl_epoch_.load(std::memory_order_relaxed) + 1;
    next_snap->ddl_epoch = next_epoch;
    const uint64_t next_schema_epoch =
        schema_changed ? (schema_ddl_epoch_.load(std::memory_order_relaxed) + 1)
                       : schema_ddl_epoch_.load(std::memory_order_relaxed);
    next_snap->schema_ddl_epoch = next_schema_epoch;

    // Publish `next_snap` into `committed_history_` and update
    // `latest_ddl_commit_ts_` strictly BEFORE advancing lock-free
    // `ddl_epoch_` / `schema_ddl_epoch_` atomics so no reader can observe a
    // post-DDL epoch alongside a pre-DDL `latest_ddl_commit_ts_`.
    if (!committed_history_.empty() &&
        committed_history_.back().commit_ts == effective_commit_ts) {
      committed_history_.back().snapshot = next_snap;
    } else {
      committed_history_.push_back(
          VersionedCatalogSnapshot{effective_commit_ts, next_snap});
    }
    latest_ddl_commit_ts_.store(effective_commit_ts, std::memory_order_release);
    ddl_epoch_.store(next_epoch, std::memory_order_release);
    if (schema_changed) {
      schema_ddl_epoch_.store(next_schema_epoch, std::memory_order_release);
    }
    PruneSnapshotHistoryLocked(safe_gc_ts);
  }

  if (staged_drop.has_value()) {
    drop_queue_->OnCommitted(std::move(*staged_drop));
  }

  for (uint32_t tid : dropped_committed_table_ids) {
    stats_mgr_->OnTableDropped(tid);
  }
  for (const auto& [tid, eff] : table_effects) {
    if (eff.clear_stats) {
      stats_mgr_->OnStatsCleared(tid, /*reset_mutations=*/!eff.mark_rewritten);
    }
  }
  for (uint32_t tid : upserted_table_ids) {
    if (const auto tit = next_snap->tables_by_id.find(tid);
        tit != next_snap->tables_by_id.end() && tit->second != nullptr) {
      stats_mgr_->PruneOrphanedExtendedStats(*tit->second);
    }
  }

  {
    std::lock_guard<std::mutex> cache_lock(ryow_cache_mu_);
    ryow_cache_.erase(txn_id);
  }

  return Status::Ok();
}

}  // namespace rocksql
