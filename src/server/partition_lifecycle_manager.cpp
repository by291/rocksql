// =============================================================================
// server/partition_lifecycle_manager.cpp — Auto-Interval & TTL Lifecycle Engine
// =============================================================================
//
// Implements autonomous on-demand `RANGE` partition creation with:
//   - Canonical sorted MDL acquisition (`SCHEMA < TABLE < INDEX < SEQUENCE`),
//   - Delegated Wait-For Graph deadlock detection (`delegating_owner_id`),
//   - Atomic `DowngradeAndCoGrant` lock handoff (`AE -> RE`) before commit,
//   - Full schema / constraint / FK / index / columnar-replica inheritance
//     matching `BindCreatePartitionChildTable` and `ExecuteCreatePartitionChildInTxn`,
//   - `Transaction::RecordAdoptedAutoPartition` for `REPEATABLE READ` RYOW.
// =============================================================================

#include "server/partition_lifecycle_manager.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/partition_directory.hpp"
#include "catalog/partition_interval_math.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "ddl/ddl_context.hpp"
#include "ddl/ddl_partition_executor.hpp"
#include "execution/exec_context.hpp"
#include "server/database.hpp"
#include "server/mdl_extractor.hpp"
#include "server/sidecar_coordinator.hpp"
#include "server/tiered_storage_manager.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

constexpr int kMaxAutoPartitionRetries = 6;

// Encodes one `MdlLockTarget` into its canonical `LockManager` key string.
std::string EncodeMdlKeyForTarget(const MdlLockTarget& target) {
  const std::string_view sch = target.schema.empty()
                                   ? std::string_view{Catalog::kDefaultSchema}
                                   : std::string_view{target.schema};
  switch (target.domain) {
    case MdlObjectDomain::SCHEMA:
      return LockManager::EncodeSchemaMdlKey(sch);
    case MdlObjectDomain::TABLE:
      return LockManager::EncodeTableMdlKey(sch, target.name);
    case MdlObjectDomain::INDEX:
      return LockManager::EncodeIndexMdlKey(sch, target.name);
    case MdlObjectDomain::SEQUENCE:
      return LockManager::EncodeSequenceMdlKey(sch, target.name);
    case MdlObjectDomain::TYPE:
      return LockManager::EncodeTypeMdlKey(sch, target.name);
    case MdlObjectDomain::STATISTIC:
      return LockManager::EncodeStatisticMdlKey(sch, target.name);
  }
  return LockManager::EncodeTableMdlKey(sch, target.name);
}

// Returns true iff `name` is currently free across the table/view/sequence/
// composite-type relation namespace in `schema` (latest committed snapshot).
bool IsRelationNameUnusedInLatest(const Catalog& catalog,
                                  std::string_view schema,
                                  std::string_view name) {
  if (catalog.GetTable(schema, name).ok()) {
    return false;
  }
  if (catalog.GetView(schema, name).ok()) {
    return false;
  }
  if (catalog.GetSequence(schema, name).ok()) {
    return false;
  }
  if (catalog.GetCompositeType(schema, name).ok()) {
    return false;
  }
  return true;
}

// Picks the first unused PostgreSQL-legal (`<= 63`-byte) auto-partition name
// for `(parent.schema_name, parent.table_name, canonical_tag)`.
std::string PickUnusedAutoPartitionName(const Catalog& catalog,
                                        const TableCatalogEntry& parent,
                                        std::string_view canonical_tag,
                                        uint32_t start_suffix = 0) {
  for (uint32_t suffix = start_suffix; suffix < start_suffix + 10000u;
       ++suffix) {
    std::string candidate = BuildAutoPartitionTableName(
        parent.table_name, canonical_tag, suffix);
    if (IsRelationNameUnusedInLatest(catalog, parent.schema_name, candidate)) {
      return candidate;
    }
  }
  return BuildAutoPartitionTableName(parent.table_name, canonical_tag,
                                     start_suffix + 10000u);
}

// Builds the full canonical sorted MDL target list required to create a child
// partition `child_name` under `parent` (matching `mdl_extractor.cpp:284-345`).
std::vector<MdlLockTarget> BuildAutoCreateMdlTargets(
    const Catalog& catalog, const TableCatalogEntry& parent,
    std::string_view child_name) {
  std::vector<MdlLockTarget> targets;
  targets.reserve(4u + parent.foreign_keys.size() * 2u +
                  parent.indexes.size() * 2u);

  targets.emplace_back(LockResourceKind::OBJECT, parent.schema_name, "",
                       RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA);
  targets.emplace_back(LockResourceKind::RELATION, parent.schema_name,
                       parent.table_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                       MdlObjectDomain::TABLE);
  targets.emplace_back(LockResourceKind::RELATION, parent.schema_name,
                       std::string(child_name), RowLockMode::ACCESS_EXCLUSIVE,
                       MdlObjectDomain::TABLE);

  for (const ForeignKeyConstraintDef& fk : parent.foreign_keys) {
    if (auto ref_res = catalog.GetTableById(fk.ref_table_id);
        ref_res.ok() && ref_res.value() != nullptr) {
      const TableCatalogEntry& ref_tbl = *ref_res.value();
      targets.emplace_back(LockResourceKind::OBJECT, ref_tbl.schema_name, "",
                           RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA);
      targets.emplace_back(LockResourceKind::RELATION, ref_tbl.schema_name,
                           ref_tbl.table_name, RowLockMode::SHARE_ROW_EXCLUSIVE,
                           MdlObjectDomain::TABLE);
    }
  }

  for (const IndexCatalogEntry& pidx : parent.indexes) {
    targets.emplace_back(LockResourceKind::OBJECT, pidx.schema_name,
                         pidx.index_name, RowLockMode::ACCESS_EXCLUSIVE,
                         MdlObjectDomain::INDEX);
    targets.emplace_back(
        LockResourceKind::OBJECT, parent.schema_name,
        std::string(child_name) + "_" + pidx.index_name,
        RowLockMode::ACCESS_EXCLUSIVE, MdlObjectDomain::INDEX);
  }

  CanonicalizeMdlTargets(&targets);
  return targets;
}

// Builds the full canonical sorted `NOWAIT` MDL target list required to drop
// expired child partition `child` under `parent`, covering all child-owned
// indexes, sequences, and extended statistics (matching
// `AppendTableOwnedResourcesMdl`).
std::vector<MdlLockTarget> BuildTtlDropMdlTargets(
    const TableCatalogEntry& parent, const TableCatalogEntry& child,
    std::span<const SequenceCatalogEntry> owned_seqs) {
  std::vector<MdlLockTarget> targets;
  targets.reserve(3u + child.indexes.size() + owned_seqs.size() +
                  child.extended_stats.size());

  targets.emplace_back(LockResourceKind::OBJECT, parent.schema_name, "",
                       RowLockMode::ACCESS_SHARE, MdlObjectDomain::SCHEMA);
  targets.emplace_back(LockResourceKind::RELATION, parent.schema_name,
                       parent.table_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                       MdlObjectDomain::TABLE);
  targets.emplace_back(LockResourceKind::RELATION, child.schema_name,
                       child.table_name, RowLockMode::ACCESS_EXCLUSIVE,
                       MdlObjectDomain::TABLE);

  for (const IndexCatalogEntry& idx : child.indexes) {
    targets.emplace_back(LockResourceKind::OBJECT, idx.schema_name,
                         idx.index_name, RowLockMode::ACCESS_EXCLUSIVE,
                         MdlObjectDomain::INDEX);
  }
  for (const SequenceCatalogEntry& seq : owned_seqs) {
    targets.emplace_back(LockResourceKind::OBJECT, seq.schema_name,
                         seq.seq_name, RowLockMode::EXCLUSIVE,
                         MdlObjectDomain::SEQUENCE);
  }
  for (const ExtendedStatDef& stx : child.extended_stats) {
    targets.emplace_back(LockResourceKind::OBJECT, stx.schema_name,
                         stx.stat_name, RowLockMode::EXCLUSIVE,
                         MdlObjectDomain::STATISTIC);
  }

  CanonicalizeMdlTargets(&targets);
  return targets;
}

// Checks whether the parent's outgoing FK target IDs and logical index IDs
// still match the snapshot peeked prior to MDL acquisition.
bool ParentCreateMdlClosureUnchanged(const TableCatalogEntry& peeked,
                                     const TableCatalogEntry& verified) {
  if (peeked.schema_name != verified.schema_name ||
      peeked.table_name != verified.table_name) {
    return false;
  }
  if (peeked.foreign_keys.size() != verified.foreign_keys.size() ||
      peeked.indexes.size() != verified.indexes.size()) {
    return false;
  }
  for (size_t i = 0; i < peeked.foreign_keys.size(); ++i) {
    if (peeked.foreign_keys[i].ref_table_id !=
        verified.foreign_keys[i].ref_table_id) {
      return false;
    }
  }
  for (size_t i = 0; i < peeked.indexes.size(); ++i) {
    if (peeked.indexes[i].index_id != verified.indexes[i].index_id ||
        peeked.indexes[i].index_name != verified.indexes[i].index_name) {
      return false;
    }
  }
  return true;
}

// Constructs a complete `CreateTableRequest` for an auto-created child
// partition inheriting exact parent `col_id`s, `next_col_id`, PK, CHECKs,
// outgoing FKs, TOAST options, and columnar replica template (exact parity
// with `BindCreatePartitionChildTable`).
Result<CreateTableRequest> BuildAutoPartitionCreateRequest(
    const Catalog& catalog, const TableCatalogEntry& parent,
    std::string child_name, const ComputedPartitionBucket& bucket) {
  CreateTableRequest req;
  req.schema_name = parent.schema_name;
  req.table_name = std::move(child_name);
  req.if_not_exists = false;
  req.require_schema_exists = true;
  req.is_partitioned = false;
  req.parent_table_id = parent.table_id;
  req.partition_bound = bucket.bound_spec;
  req.preserve_column_ids = true;
  req.initial_next_col_id = parent.next_col_id;
  req.auto_created_partition = true;
  req.is_internal_backing = parent.is_internal_backing;
  req.toast_options = parent.toast_options;
  req.columnar_mode = parent.columnar_mode;
  req.storage_tier = PartitionStorageTier::HOT;

  if (parent.columnar_replica.has_value()) {
    ColumnarReplicaSpec child_rep = *parent.columnar_replica;
    child_rep.replica_id = 0;  // Allocated monotonically by `CreateTableInTxn`.
    child_rep.state = ColumnarReplicaState::READY;
    req.columnar_replica = std::move(child_rep);
  }

  // 1. Copy user columns preserving exact `col_id`s and clearing parent-only
  //    `IDENTITY` ownership.
  const size_t user_cols =
      parent.has_hidden_rowid && !parent.columns.empty()
          ? (parent.columns.size() - 1u)
          : parent.columns.size();
  req.columns.reserve(user_cols);
  for (size_t i = 0; i < user_cols; ++i) {
    ColumnDef col = parent.columns[i];
    col.identity = IdentityKind::NONE;
    col.identity_seq_id = 0;
    req.columns.push_back(std::move(col));
  }

  // 2. Inherit explicit PRIMARY KEY.
  if (!parent.has_hidden_rowid && !parent.pk_col_indices.empty()) {
    req.pk_column_names.reserve(parent.pk_col_indices.size());
    for (uint32_t pk_idx : parent.pk_col_indices) {
      if (pk_idx >= user_cols) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "parent PK column index out of range during auto-partition create");
      }
      req.pk_column_names.push_back(parent.columns[pk_idx].name);
    }
  }

  // 3. Inherit parent `CHECK` constraints (`is_inherited = true`).
  req.check_constraints.reserve(parent.check_constraints.size());
  for (const CheckConstraintDef& pchk : parent.check_constraints) {
    CheckConstraintDef cchk = pchk;
    cchk.is_inherited = true;
    req.check_constraints.push_back(std::move(cchk));
  }

  // 4. Inherit parent outgoing `FOREIGN KEY` constraints (`is_inherited = true`).
  req.foreign_keys.reserve(parent.foreign_keys.size());
  for (const ForeignKeyConstraintDef& pfk : parent.foreign_keys) {
    auto ref_res = catalog.GetTableById(pfk.ref_table_id);
    if (!ref_res.ok() || ref_res.value() == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "parent outgoing FK references missing target table");
    }
    const TableCatalogEntry& ref_tbl = *ref_res.value();

    CreateTableForeignKeySpec fk_spec;
    fk_spec.constraint_name = pfk.name;
    fk_spec.ref_schema = ref_tbl.schema_name;
    fk_spec.ref_table = ref_tbl.table_name;
    fk_spec.on_delete = pfk.on_delete;
    fk_spec.on_update = pfk.on_update;
    fk_spec.is_inherited = true;

    for (uint32_t cid : pfk.col_ids) {
      auto cidx = parent.FindColumnIndexById(cid);
      if (!cidx.has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "parent outgoing FK references missing column id");
      }
      fk_spec.col_names.push_back(parent.columns[*cidx].name);
    }
    for (uint32_t rcid : pfk.ref_col_ids) {
      auto ridx = ref_tbl.FindColumnIndexById(rcid);
      if (!ridx.has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "parent outgoing FK references missing referenced column id");
      }
      fk_spec.ref_col_names.push_back(ref_tbl.columns[*ridx].name);
    }
    req.foreign_keys.push_back(std::move(fk_spec));
  }

  return req;
}

// Populates a `ddl::DdlContext` for an autonomous partition lifecycle DDL txn.
ddl::DdlContext BuildAutonomousDdlContext(Database* db, Transaction* auto_txn,
                                          const ExecContext* base_exec_ctx,
                                          uint32_t session_pid,
                                          uint64_t lock_timeout_ms,
                                          SessionActivity* activity) {
  ddl::DdlContext ddl_ctx;
  ddl_ctx.services.catalog = db->catalog();
  ddl_ctx.services.columnar_manager = db->columnar_manager();
  ddl_ctx.services.vector_index_manager = db->vector_index_manager();
  ddl_ctx.services.text_index_manager = db->text_index_manager();
  ddl_ctx.services.graph_index_manager = db->graph_index_manager();
  ddl_ctx.services.spatial_index_manager = db->spatial_index_manager();
  ddl_ctx.services.memory_pool = db->memory_pool();
  ddl_ctx.services.spill_engine = db->spill_engine();
  ddl_ctx.services.scheduler = db->scheduler();
  ddl_ctx.services.session_registry = db->session_registry();
  ddl_ctx.services.activity = activity;
  ddl_ctx.txn_mgr = db->txn_manager();
  ddl_ctx.txn = auto_txn;
  ddl_ctx.base_exec_ctx = base_exec_ctx;
  ddl_ctx.spill_dir = db->spill_dir();
  ddl_ctx.lock_timeout_ms = lock_timeout_ms;
  ddl_ctx.conn_id = session_pid;
  ddl_ctx.in_explicit_txn = false;
  return ddl_ctx;
}

// Acquires every target in `targets` under `owner_id`, optionally delegating
// WFG cycle detection to `delegating_owner_id`.
Status AcquireCanonicalMdlTargets(
    LockManager& lock_mgr, const std::vector<MdlLockTarget>& targets,
    uint64_t owner_id, uint32_t session_pid, LockWaitPolicy wait_policy,
    uint64_t lock_timeout_ms, SessionActivity* activity,
    uint64_t delegating_owner_id) {
  for (const MdlLockTarget& target : targets) {
    const std::string key = EncodeMdlKeyForTarget(target);
    auto acq = lock_mgr.Acquire(owner_id, session_pid, /*table_id=*/0, key,
                                target.mode, wait_policy, activity,
                                lock_timeout_ms, target.kind,
                                delegating_owner_id);
    if (!acq.ok()) {
      return acq.status();
    }
  }
  return Status::Ok();
}

// Resolves the single `RANGE` key column's `LogicalType` from `parent`.
Result<LogicalType> ResolveSingleRangeKeyType(const TableCatalogEntry& parent) {
  if (!parent.partition_spec.has_value() ||
      parent.partition_spec->strategy != PartitionStrategy::RANGE ||
      parent.partition_spec->key_col_ids.size() != 1u) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "automatic partitioning requires a single-column RANGE parent");
  }
  const auto key_idx =
      parent.FindColumnIndexById(parent.partition_spec->key_col_ids[0]);
  if (!key_idx.has_value()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "parent partition key column id not found");
  }
  return parent.columns[*key_idx].type;
}

// RAII abort guard ensuring an uncommitted autonomous DDL transaction always
// releases all its locks cleanly on any error or retry path.
struct ScopedAutoTxnAbort {
  TxnManager* txn_mgr = nullptr;
  std::unique_ptr<Transaction> txn;

  void ReleaseNow() noexcept {
    if (txn_mgr != nullptr && txn != nullptr) {
      txn_mgr->Abort(txn.get());
      txn.reset();
    }
  }

  ~ScopedAutoTxnAbort() noexcept { ReleaseNow(); }
};

}  // namespace

PartitionLifecycleManager::PartitionLifecycleManager(Database* db) noexcept
    : db_(db) {}

void PartitionLifecycleManager::SetClockForTest(PartitionClockFn fn) {
  std::lock_guard<std::mutex> lock(clock_mu_);
  clock_fn_ = std::move(fn);
}

int64_t PartitionLifecycleManager::NowUtcPgUsecs() const {
  PartitionClockFn fn_copy;
  {
    std::lock_guard<std::mutex> lock(clock_mu_);
    fn_copy = clock_fn_;
  }
  if (fn_copy) {
    return fn_copy();
  }
  return datetime_utils::CurrentUtcPgUsecs();
}

Result<uint32_t> PartitionLifecycleManager::EnsureAutoPartitionForRow(
    uint32_t parent_table_id, std::span<const Value> key_vals,
    Transaction* caller_txn, uint32_t session_pid, uint64_t lock_timeout_ms,
    SessionActivity* activity) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr || caller_txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionLifecycleManager::EnsureAutoPartitionForRow missing context");
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  LockManager* lock_mgr = txn_mgr->lock_manager();
  if (lock_mgr == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PartitionLifecycleManager: LockManager unavailable");
  }

  // NULL partition keys cannot map to any finite RANGE bucket; return 0 so the
  // DML operator emits the standard `23514 no partition found for row`.
  if (key_vals.size() != 1u || key_vals[0].IsNull()) {
    return uint32_t{0};
  }

  std::string enc_key;
  KeyCodec::EncodeValueAsc(key_vals[0], &enc_key);
  const std::array<std::optional<std::string_view>, 1> enc_probe = {
      std::optional<std::string_view>{enc_key}};

  uint32_t name_suffix_hint = 0;

  for (int attempt = 0; attempt < kMaxAutoPartitionRetries; ++attempt) {
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // 1. Peek latest committed parent definition.
    auto parent_res = catalog->GetTableById(parent_table_id);
    if (!parent_res.ok() || parent_res.value() == nullptr) {
      return uint32_t{0};
    }
    const std::shared_ptr<const TableCatalogEntry> peeked_parent =
        std::move(parent_res).value();

    // Fast path: if a peer or background lookahead worker ALREADY committed a
    // matching child partition after `caller_txn->read_ts()`, adopt it directly
    // (acquiring `ROW_EXCLUSIVE` on the child under `caller_txn`) without even
    // starting an autonomous DDL transaction!
    if (auto latest_dir = catalog->GetPartitionDirectory(parent_table_id);
        latest_dir != nullptr) {
      if (const uint32_t existing_tid = latest_dir->RouteRow(enc_probe);
          existing_tid != 0) {
        auto existing_res = catalog->GetTableById(existing_tid);
        if (existing_res.ok() && existing_res.value() != nullptr) {
          const std::shared_ptr<const TableCatalogEntry>& child_peek =
              existing_res.value();
          const std::string child_mdl_key = LockManager::EncodeTableMdlKey(
              child_peek->schema_name, child_peek->table_name);
          const size_t caller_mark =
              lock_mgr->CaptureUndoMark(caller_txn->txn_id());

          auto acq = lock_mgr->Acquire(
              caller_txn->txn_id(), session_pid, existing_tid, child_mdl_key,
              RowLockMode::ROW_EXCLUSIVE, LockWaitPolicy::BLOCK, activity,
              lock_timeout_ms, LockResourceKind::RELATION);
          if (!acq.ok()) {
            return acq.status();
          }

          // Re-verify under `ROW_EXCLUSIVE(existing_child)` that it is still
          // attached to `parent_table_id` under the exact same name.
          auto ver_child = catalog->GetTableById(existing_tid);
          if (ver_child.ok() && ver_child.value() != nullptr &&
              ver_child.value()->parent_table_id == parent_table_id &&
              ver_child.value()->schema_name == child_peek->schema_name &&
              ver_child.value()->table_name == child_peek->table_name) {
            caller_txn->RecordAdoptedAutoPartition(existing_tid);
            return existing_tid;
          }

          // Child was concurrently dropped or renamed between peek and lock;
          // release the speculative lock and retry cleanly.
          lock_mgr->RollbackToUndoMark(caller_txn->txn_id(), caller_mark);
          continue;
        }
      }
    }

    // If parent does not have automatic `partition_interval` enabled, return 0
    // so the operator raises standard `23514 no partition found for row`.
    if (!peeked_parent->IsPartitionedParent() ||
        !peeked_parent->partition_policy.has_value() ||
        !peeked_parent->partition_policy->partition_interval.is_set) {
      return uint32_t{0};
    }

    auto key_type_res = ResolveSingleRangeKeyType(*peeked_parent);
    if (!key_type_res.ok()) {
      return key_type_res.status();
    }
    const LogicalType key_type = key_type_res.value();

    // Compute canonical `[lower, upper)` bucket (propagates `22003` overflow).
    auto bucket_res = ComputePartitionBucket(
        key_vals[0], key_type,
        peeked_parent->partition_policy->partition_interval);
    if (!bucket_res.ok()) {
      return bucket_res.status();
    }
    const ComputedPartitionBucket peeked_bucket = std::move(bucket_res).value();

    // 2. Pick a candidate unused child name (`<= 63` bytes) and assemble the
    //    full canonically sorted MDL target set.
    const std::string child_name = PickUnusedAutoPartitionName(
        *catalog, *peeked_parent, peeked_bucket.canonical_tag,
        name_suffix_hint);
    const std::vector<MdlLockTarget> mdl_targets =
        BuildAutoCreateMdlTargets(*catalog, *peeked_parent, child_name);

    // 3. Fast-fail direct self-conflicts (`55000`) when `caller_txn` itself
    //    already holds a conflicting lock on parent or an outgoing FK target
    //    (e.g., `BEGIN; LOCK TABLE parent IN EXCLUSIVE MODE; INSERT ...;`).
    //    If the self-conflict is strictly on our newly proposed `child_name`
    //    (or its cloned index names) — which can happen under `REPEATABLE READ`
    //    when `caller_txn` locked an older dropped/detached/renamed sibling of
    //    that same name from its `base` snapshot — simply bump
    //    `name_suffix_hint` and retry with a fresh candidate name.
    bool candidate_name_self_conflict = false;
    for (const MdlLockTarget& target : mdl_targets) {
      const std::string key = EncodeMdlKeyForTarget(target);
      if (lock_mgr->OwnerHoldsConflictingMode(caller_txn->txn_id(), target.kind,
                                              key, target.mode)) {
        const bool is_candidate_child_target =
            (target.domain == MdlObjectDomain::TABLE &&
             target.name == child_name) ||
            (target.domain == MdlObjectDomain::INDEX &&
             target.name.starts_with(child_name + "_"));
        if (is_candidate_child_target) {
          ++name_suffix_hint;
          candidate_name_self_conflict = true;
          break;
        }
        return Status::Error(
            SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE,
            "cannot auto-create partition while current transaction holds a "
            "conflicting lock on relation \"" +
                (target.name.empty() ? target.schema : target.name) + "\"");
      }
    }
    if (candidate_name_self_conflict) {
      continue;
    }

    // 4. Begin an independent short `READ COMMITTED` autonomous DDL txn and
    //    acquire all canonical MDL targets with `delegating_owner_id =
    //    caller_txn->txn_id()` so multi-hop cross-owner FIFO deadlocks fail
    //    immediately with `40P01`.
    ScopedAutoTxnAbort auto_guard{
        txn_mgr,
        txn_mgr->Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE,
                       /*deferrable=*/false, session_pid)};
    if (auto_guard.txn == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "failed to begin autonomous transaction for auto-partition creation");
    }

    bool peer_already_created = false;
    Status mdl_st = Status::Ok();
    for (const MdlLockTarget& target : mdl_targets) {
      // Short-circuit BEFORE requesting `ACCESS_EXCLUSIVE` on the candidate
      // child (or cloned child index) if a racing peer already committed a
      // matching partition (either before acquiring `SUE(parent)` when a
      // truncated `child_name < parent_name`, or while waiting on
      // `SUE(parent)`). Avoiding `AE(existing_child)` prevents spurious 3-hop
      // deadlocks against post-creation writers holding `RE(existing_child)`.
      const bool is_candidate_child_target =
          (target.domain == MdlObjectDomain::TABLE &&
           target.name == child_name) ||
          (target.domain == MdlObjectDomain::INDEX &&
           target.name.starts_with(child_name + "_"));
      if (is_candidate_child_target) {
        if (auto dir_mid = catalog->GetPartitionDirectory(parent_table_id);
            dir_mid != nullptr && dir_mid->RouteRow(enc_probe) != 0) {
          peer_already_created = true;
          break;
        }
      }

      const std::string key = EncodeMdlKeyForTarget(target);
      auto acq = lock_mgr->Acquire(
          auto_guard.txn->txn_id(), session_pid, /*table_id=*/0, key,
          target.mode, LockWaitPolicy::BLOCK, activity, lock_timeout_ms,
          target.kind, /*delegating_owner_id=*/caller_txn->txn_id());
      if (!acq.ok()) {
        mdl_st = acq.status();
        break;
      }
    }

    if (peer_already_created) {
      auto_guard.ReleaseNow();
      continue;
    }
    if (!mdl_st.ok()) {
      auto_guard.ReleaseNow();
      // If a concurrent peer finished creating the target partition while we
      // contended on `child_name`, retry once to adopt the existing partition
      // instead of propagating a spurious `40P01`.
      if (mdl_st.sql_state() == SqlState::DEADLOCK_DETECTED) {
        if (auto dir_after = catalog->GetPartitionDirectory(parent_table_id);
            dir_after != nullptr && dir_after->RouteRow(enc_probe) != 0) {
          continue;
        }
      }
      return mdl_st;
    }

    // 5. Re-verify parent identity, policy, and MDL closure under locks.
    auto ver_parent_res = catalog->GetTableById(parent_table_id);
    if (!ver_parent_res.ok() || ver_parent_res.value() == nullptr) {
      return uint32_t{0};
    }
    const std::shared_ptr<const TableCatalogEntry>& parent_ver =
        ver_parent_res.value();

    if (!ParentCreateMdlClosureUnchanged(*peeked_parent, *parent_ver)) {
      auto_guard.ReleaseNow();
      continue;
    }
    if (!parent_ver->IsPartitionedParent() ||
        !parent_ver->partition_policy.has_value() ||
        !parent_ver->partition_policy->partition_interval.is_set) {
      return uint32_t{0};
    }

    // 6. Double-checked idempotency: if a racing peer committed a partition
    //    covering `key_vals[0]` while we waited on `SUE(parent)`, release
    //    `auto_txn` and loop once to adopt that existing child!
    if (auto dir_under_lock = catalog->GetPartitionDirectory(parent_table_id);
        dir_under_lock != nullptr) {
      if (dir_under_lock->RouteRow(enc_probe) != 0) {
        auto_guard.ReleaseNow();
        continue;
      }
    }

    // If `child_name` was claimed concurrently by an unrelated relation, bump
    // suffix and retry.
    if (!IsRelationNameUnusedInLatest(*catalog, parent_ver->schema_name,
                                      child_name)) {
      ++name_suffix_hint;
      auto_guard.ReleaseNow();
      continue;
    }

    // Recompute bucket under live `parent_ver` policy (in case online
    // `ALTER TABLE parent SET (partition_interval = ...)` raced before lock).
    auto live_bucket_res = ComputePartitionBucket(
        key_vals[0], key_type,
        parent_ver->partition_policy->partition_interval);
    if (!live_bucket_res.ok()) {
      return live_bucket_res.status();
    }
    const ComputedPartitionBucket live_bucket =
        std::move(live_bucket_res).value();

    // 7. Build complete inherited `CreateTableRequest` and execute child
    //    creation + parent index cloning inside `auto_txn`.
    auto req_res = BuildAutoPartitionCreateRequest(
        *catalog, *parent_ver, child_name, live_bucket);
    if (!req_res.ok()) {
      return req_res.status();
    }
    const CreateTableRequest& req = req_res.value();

    ExecContext auto_exec_ctx;
    auto_exec_ctx.services.catalog = catalog;
    auto_exec_ctx.services.columnar_manager = db_->columnar_manager();
    auto_exec_ctx.services.vector_index_manager = db_->vector_index_manager();
    auto_exec_ctx.services.text_index_manager = db_->text_index_manager();
    auto_exec_ctx.services.graph_index_manager = db_->graph_index_manager();
    auto_exec_ctx.services.spatial_index_manager = db_->spatial_index_manager();
    auto_exec_ctx.services.memory_pool = db_->memory_pool();
    auto_exec_ctx.services.spill_engine = db_->spill_engine();
    auto_exec_ctx.services.scheduler = db_->scheduler();
    auto_exec_ctx.services.session_registry = db_->session_registry();
    auto_exec_ctx.services.activity = activity;
    auto_exec_ctx.config.txn = auto_guard.txn.get();
    auto_exec_ctx.config.spill_dir = db_->spill_dir();
    auto_exec_ctx.config.lock_timeout_ms = lock_timeout_ms;

    const ddl::DdlContext ddl_ctx = BuildAutonomousDdlContext(
        db_, auto_guard.txn.get(), &auto_exec_ctx, session_pid, lock_timeout_ms,
        activity);

    auto ddl_res = ddl::ExecuteCreatePartitionChildInTxn(req, ddl_ctx);
    if (!ddl_res.ok()) {
      return ddl_res.status();
    }

    auto staged_child_res = catalog->GetTable(
        req.schema_name, req.table_name,
        CatalogReadContext{auto_guard.txn.get()});
    if (!staged_child_res.ok() || staged_child_res.value() == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "auto-created partition missing in autonomous transaction overlay");
    }
    const uint32_t created_child_tid = staged_child_res.value()->table_id;

    // 8. Atomic lock handoff BEFORE `Commit`: downgrade `auto_txn`'s
    //    `ACCESS_EXCLUSIVE(child_new)` to `ROW_EXCLUSIVE` and co-grant
    //    `ROW_EXCLUSIVE(child_new)` to `caller_txn` in one critical section so
    //    `caller_txn` holds `ROW_EXCLUSIVE(child_new)` continuously across
    //    autonomous commit with zero TOCTOU drop window and zero AB-BA risk.
    const std::string child_mdl_key =
        LockManager::EncodeTableMdlKey(req.schema_name, req.table_name);
    const size_t caller_lock_mark =
        lock_mgr->CaptureUndoMark(caller_txn->txn_id());
    if (Status handoff_st = lock_mgr->DowngradeAndCoGrant(
            auto_guard.txn->txn_id(), caller_txn->txn_id(), session_pid,
            created_child_tid, LockResourceKind::RELATION, child_mdl_key,
            RowLockMode::ROW_EXCLUSIVE);
        !handoff_st.ok()) {
      return handoff_st;
    }

    // 9. Commit autonomous DDL (`TxnManager::Commit` atomically bumps
    //    `parent.topology_epoch` and invokes `SidecarCoordinator::
    //    OnDdlOpsCommitted` for any child columnar replica / cloned sidecars).
    //    On commit failure, `TxnManager::Commit` leaves `auto_txn` active with
    //    MDL locks held — explicitly abort via `ReleaseNow()` to avoid leaking
    //    locks or pinning `OldestActiveReadTs()`.
    const Status commit_st = txn_mgr->Commit(auto_guard.txn.get(), catalog);
    if (!commit_st.ok()) {
      auto_guard.ReleaseNow();
      lock_mgr->RollbackToUndoMark(caller_txn->txn_id(), caller_lock_mark);
      return commit_st;
    }
    auto_guard.txn.reset();

    // Defensive activation if any prebuilt sidecar backfills were produced.
    if (SidecarCoordinator* sidecars = db_->sidecar_coordinator();
        sidecars != nullptr) {
      for (ddl::PrebuiltSidecarBackfill& pb :
           ddl_res.value().extra_prebuilt_sidecar_backfills) {
        sidecars->ActivatePrebuiltBackfill(pb, catalog, txn_mgr);
      }
    }

    // 10. Record adoption on `caller_txn` for `REPEATABLE READ` RYOW visibility
    //     and emit structured audit telemetry.
    caller_txn->RecordAdoptedAutoPartition(created_child_tid);

    RSQL_LOG(AUDIT, INFO, "partition_auto_created",
             KV("parent_id", parent_ver->table_id),
             KV("parent", parent_ver->table_name),
             KV("child_id", created_child_tid), KV("child", req.table_name),
             KV("lower", live_bucket.lower_val.ToPgText()),
             KV("upper", live_bucket.upper_val.ToPgText()),
             KV("trigger", "on_demand"));

    return created_child_tid;
  }

  return Status::Error(
      SqlState::SERIALIZATION_FAILURE,
      "could not auto-create partition due to repeated concurrent DDL changes");
}

PartitionMaintenanceStats PartitionLifecycleManager::RunMaintenancePass(
    const std::atomic<bool>* stop_flag) {
  PartitionMaintenanceStats stats;
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return stats;
  }

  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  LockManager* lock_mgr = txn_mgr->lock_manager();
  if (lock_mgr == nullptr) {
    return stats;
  }

  auto is_stopped = [stop_flag]() noexcept {
    return stop_flag != nullptr && stop_flag->load(std::memory_order_acquire);
  };

  const int64_t now_utc = NowUtcPgUsecs();

  // Snapshot all user partitioned parents that carry a declarative
  // `PartitionLifecyclePolicy`.
  std::vector<uint32_t> parent_ids;
  for (const std::shared_ptr<const TableCatalogEntry>& tbl :
       catalog->ListTables()) {
    if (tbl != nullptr && tbl->IsPartitionedParent() &&
        tbl->partition_policy.has_value() &&
        tbl->schema_name != Catalog::kPgCatalogSchema) {
      parent_ids.push_back(tbl->table_id);
    }
  }
  std::sort(parent_ids.begin(), parent_ids.end());
  stats.parents_scanned = parent_ids.size();

  for (uint32_t parent_tid : parent_ids) {
    if (is_stopped()) {
      break;
    }

    auto parent_peek_res = catalog->GetTableById(parent_tid);
    if (!parent_peek_res.ok() || parent_peek_res.value() == nullptr) {
      continue;
    }
    const std::shared_ptr<const TableCatalogEntry> parent_peek =
        std::move(parent_peek_res).value();
    if (!parent_peek->IsPartitionedParent() ||
        !parent_peek->partition_policy.has_value()) {
      continue;
    }

    auto key_type_res = ResolveSingleRangeKeyType(*parent_peek);
    if (!key_type_res.ok()) {
      continue;
    }
    const LogicalType key_type = key_type_res.value();
    const PartitionLifecyclePolicy policy_peek = *parent_peek->partition_policy;

    // -------------------------------------------------------------------------
    // Phase 1: Temporal Lookahead Pre-Creation (`0 .. auto_create_lookahead`)
    // -------------------------------------------------------------------------
    // `auto_create_lookahead == 0` explicitly disables background pre-creation
    // while keeping on-demand auto-creation active.
    if (policy_peek.partition_interval.is_set &&
        policy_peek.partition_interval.is_time_interval &&
        policy_peek.auto_create_lookahead > 0) {
      for (uint32_t offset = 0; offset <= policy_peek.auto_create_lookahead;
           ++offset) {
        if (is_stopped()) {
          break;
        }

        auto bucket_res = ComputeLookaheadBucket(
            now_utc, key_type, policy_peek.partition_interval, offset);
        if (!bucket_res.ok()) {
          ++stats.errors;
          break;
        }
        const ComputedPartitionBucket bucket = std::move(bucket_res).value();
        const std::array<std::optional<std::string_view>, 1> lo_probe = {
            std::optional<std::string_view>{
                bucket.bound_spec.range_lower[0].encoded_asc_key}};

        // Lock-free fast check: skip immediately when a child already covers
        // this bucket.
        if (auto dir = catalog->GetPartitionDirectory(parent_tid);
            dir != nullptr && dir->RouteRow(lo_probe) != 0) {
          continue;
        }

        // Refresh live parent before picking child name & MDL targets.
        auto fresh_parent_res = catalog->GetTableById(parent_tid);
        if (!fresh_parent_res.ok() || fresh_parent_res.value() == nullptr) {
          break;
        }
        const std::shared_ptr<const TableCatalogEntry>& fresh_parent =
            fresh_parent_res.value();
        if (!fresh_parent->IsPartitionedParent() ||
            !fresh_parent->partition_policy.has_value() ||
            !fresh_parent->partition_policy->partition_interval.is_set ||
            !fresh_parent->partition_policy->partition_interval
                 .is_time_interval ||
            fresh_parent->partition_policy->partition_interval !=
                policy_peek.partition_interval ||
            fresh_parent->partition_policy->auto_create_lookahead == 0 ||
            offset > fresh_parent->partition_policy->auto_create_lookahead) {
          break;
        }

        const std::string child_name = PickUnusedAutoPartitionName(
            *catalog, *fresh_parent, bucket.canonical_tag);
        const std::vector<MdlLockTarget> mdl_targets =
            BuildAutoCreateMdlTargets(*catalog, *fresh_parent, child_name);

        ScopedAutoTxnAbort auto_guard{
            txn_mgr,
            txn_mgr->Begin(IsolationLevel::READ_COMMITTED,
                           AccessMode::READ_WRITE, /*deferrable=*/false,
                           /*session_pid=*/0)};
        if (auto_guard.txn == nullptr) {
          ++stats.errors;
          break;
        }

        const Status mdl_st = AcquireCanonicalMdlTargets(
            *lock_mgr, mdl_targets, auto_guard.txn->txn_id(),
            /*session_pid=*/0, LockWaitPolicy::NOWAIT, /*lock_timeout_ms=*/0,
            /*activity=*/nullptr, /*delegating_owner_id=*/0);
        if (!mdl_st.ok()) {
          if (mdl_st.sql_state() == SqlState::LOCK_NOT_AVAILABLE) {
            ++stats.partitions_skipped_locked;
          } else {
            ++stats.errors;
          }
          break;
        }

        // Re-verify parent & directory under MDL (TOCTOU guard).
        auto ver_parent_res = catalog->GetTableById(parent_tid);
        if (!ver_parent_res.ok() || ver_parent_res.value() == nullptr) {
          break;
        }
        const std::shared_ptr<const TableCatalogEntry>& parent_ver =
            ver_parent_res.value();
        if (!ParentCreateMdlClosureUnchanged(*fresh_parent, *parent_ver) ||
            !parent_ver->partition_policy.has_value() ||
            !parent_ver->partition_policy->partition_interval.is_set ||
            !parent_ver->partition_policy->partition_interval
                 .is_time_interval ||
            parent_ver->partition_policy->partition_interval !=
                policy_peek.partition_interval ||
            parent_ver->partition_policy->auto_create_lookahead == 0 ||
            offset > parent_ver->partition_policy->auto_create_lookahead) {
          break;
        }
        if (auto dir_locked = catalog->GetPartitionDirectory(parent_tid);
            dir_locked != nullptr && dir_locked->RouteRow(lo_probe) != 0) {
          continue;
        }
        if (!IsRelationNameUnusedInLatest(*catalog, parent_ver->schema_name,
                                          child_name)) {
          continue;
        }

        auto req_res = BuildAutoPartitionCreateRequest(
            *catalog, *parent_ver, child_name, bucket);
        if (!req_res.ok()) {
          ++stats.errors;
          continue;
        }

        ExecContext bg_exec_ctx;
        bg_exec_ctx.services.catalog = catalog;
        bg_exec_ctx.services.columnar_manager = db_->columnar_manager();
        bg_exec_ctx.services.vector_index_manager = db_->vector_index_manager();
        bg_exec_ctx.services.text_index_manager = db_->text_index_manager();
        bg_exec_ctx.services.graph_index_manager = db_->graph_index_manager();
        bg_exec_ctx.services.spatial_index_manager =
            db_->spatial_index_manager();
        bg_exec_ctx.services.memory_pool = db_->memory_pool();
        bg_exec_ctx.services.spill_engine = db_->spill_engine();
        bg_exec_ctx.services.scheduler = db_->scheduler();
        bg_exec_ctx.services.session_registry = db_->session_registry();
        bg_exec_ctx.config.txn = auto_guard.txn.get();
        bg_exec_ctx.config.spill_dir = db_->spill_dir();

        const ddl::DdlContext ddl_ctx = BuildAutonomousDdlContext(
            db_, auto_guard.txn.get(), &bg_exec_ctx, /*session_pid=*/0,
            /*lock_timeout_ms=*/0, /*activity=*/nullptr);

        auto ddl_res =
            ddl::ExecuteCreatePartitionChildInTxn(req_res.value(), ddl_ctx);
        if (!ddl_res.ok()) {
          ++stats.errors;
          LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                     "partition_lookahead_create_failed", ddl_res.status(),
                     KV("parent", parent_ver->table_name),
                     KV("child", child_name));
          continue;
        }

        auto staged_child_res = catalog->GetTable(
            parent_ver->schema_name, child_name,
            CatalogReadContext{auto_guard.txn.get()});
        const uint32_t created_child_tid =
            (staged_child_res.ok() && staged_child_res.value() != nullptr)
                ? staged_child_res.value()->table_id
                : 0u;

        const Status commit_st = txn_mgr->Commit(auto_guard.txn.get(), catalog);
        if (!commit_st.ok()) {
          auto_guard.ReleaseNow();
          ++stats.errors;
          LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                     "partition_lookahead_commit_failed", commit_st,
                     KV("parent", parent_ver->table_name),
                     KV("child", child_name));
          continue;
        }
        auto_guard.txn.reset();

        if (SidecarCoordinator* sidecars = db_->sidecar_coordinator();
            sidecars != nullptr) {
          for (ddl::PrebuiltSidecarBackfill& pb :
               ddl_res.value().extra_prebuilt_sidecar_backfills) {
            sidecars->ActivatePrebuiltBackfill(pb, catalog, txn_mgr);
          }
        }

        ++stats.partitions_precreated;
        RSQL_LOG(AUDIT, INFO, "partition_auto_created",
                 KV("parent_id", parent_ver->table_id),
                 KV("parent", parent_ver->table_name),
                 KV("child_id", created_child_tid), KV("child", child_name),
                 KV("lower", bucket.lower_val.ToPgText()),
                 KV("upper", bucket.upper_val.ToPgText()),
                 KV("trigger", "lookahead"));
      }
    }

    // -------------------------------------------------------------------------
    // Phase 2: TTL `retention` Reclamation (`range_upper <= now() - retention`)
    // -------------------------------------------------------------------------
    if (policy_peek.retention.is_set &&
        policy_peek.retention.is_time_interval && !is_stopped()) {
      std::vector<uint32_t> expired_child_ids;
      if (auto dir = catalog->GetPartitionDirectory(parent_tid);
          dir != nullptr) {
        // `range_entries()` inherently excludes any `DEFAULT` partition.
        for (const PartitionDirectory::RangeEntry& re : dir->range_entries()) {
          auto child_res = catalog->GetTableById(re.table_id);
          if (!child_res.ok() || child_res.value() == nullptr ||
              !child_res.value()->partition_bound.has_value()) {
            continue;
          }
          auto exp_res = IsPartitionExpiredByRetention(
              *child_res.value()->partition_bound, key_type,
              policy_peek.retention, now_utc);
          if (exp_res.ok() && exp_res.value()) {
            expired_child_ids.push_back(re.table_id);
          }
        }
      }

      for (uint32_t child_tid : expired_child_ids) {
        if (is_stopped()) {
          break;
        }

        auto parent_now_res = catalog->GetTableById(parent_tid);
        auto child_now_res = catalog->GetTableById(child_tid);
        if (!parent_now_res.ok() || parent_now_res.value() == nullptr ||
            !child_now_res.ok() || child_now_res.value() == nullptr) {
          continue;
        }
        const std::shared_ptr<const TableCatalogEntry>& parent_now =
            parent_now_res.value();
        const std::shared_ptr<const TableCatalogEntry>& child_now =
            child_now_res.value();
        if (child_now->parent_table_id != parent_tid) {
          continue;
        }

        // Guard 1: never drop a child partition referenced by an incoming FK.
        if (!catalog->ListReferencingForeignKeys(child_tid).empty()) {
          ++stats.partitions_skipped_fk;
          RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 60000,
                              "partition_ttl_skipped_referencing_fk",
                              KV("parent_id", parent_tid),
                              KV("parent", parent_now->table_name),
                              KV("child_id", child_tid),
                              KV("child", child_now->table_name));
          continue;
        }

        // Guard 2: never drop a child partition referenced directly by a view.
        if (!catalog->ListDependentViewsOfTable(child_tid).empty()) {
          ++stats.partitions_skipped_views;
          RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 60000,
                              "partition_ttl_skipped_dependent_view",
                              KV("parent_id", parent_tid),
                              KV("parent", parent_now->table_name),
                              KV("child_id", child_tid),
                              KV("child", child_now->table_name));
          continue;
        }

        const std::vector<SequenceCatalogEntry> owned_seqs =
            catalog->ListOwnedSequences(child_tid);
        const std::vector<MdlLockTarget> drop_targets =
            BuildTtlDropMdlTargets(*parent_now, *child_now, owned_seqs);

        ScopedAutoTxnAbort drop_guard{
            txn_mgr,
            txn_mgr->Begin(IsolationLevel::READ_COMMITTED,
                           AccessMode::READ_WRITE, /*deferrable=*/false,
                           /*session_pid=*/0)};
        if (drop_guard.txn == nullptr) {
          ++stats.errors;
          continue;
        }

        // Strictly non-blocking (`NOWAIT`): active SELECT/DML on the child or
        // DDL on the parent causes an immediate skip with zero OLTP stalling.
        const Status mdl_st = AcquireCanonicalMdlTargets(
            *lock_mgr, drop_targets, drop_guard.txn->txn_id(),
            /*session_pid=*/0, LockWaitPolicy::NOWAIT, /*lock_timeout_ms=*/0,
            /*activity=*/nullptr, /*delegating_owner_id=*/0);
        if (!mdl_st.ok()) {
          if (mdl_st.sql_state() == SqlState::LOCK_NOT_AVAILABLE) {
            ++stats.partitions_skipped_locked;
          } else {
            ++stats.errors;
          }
          continue;
        }

        // Full TOCTOU re-verification under MDL.
        auto parent_ver_res = catalog->GetTableById(parent_tid);
        auto child_ver_res = catalog->GetTableById(child_tid);
        if (!parent_ver_res.ok() || parent_ver_res.value() == nullptr ||
            !child_ver_res.ok() || child_ver_res.value() == nullptr) {
          continue;
        }
        const std::shared_ptr<const TableCatalogEntry>& parent_ver =
            parent_ver_res.value();
        const std::shared_ptr<const TableCatalogEntry>& child_ver =
            child_ver_res.value();

        const std::vector<SequenceCatalogEntry> verified_seqs =
            catalog->ListOwnedSequences(child_tid);
        auto child_drop_closure_unchanged = [&]() -> bool {
          if (child_ver->indexes.size() != child_now->indexes.size() ||
              child_ver->extended_stats.size() !=
                  child_now->extended_stats.size() ||
              verified_seqs.size() != owned_seqs.size()) {
            return false;
          }
          for (size_t i = 0; i < child_now->indexes.size(); ++i) {
            if (child_ver->indexes[i].index_id !=
                    child_now->indexes[i].index_id ||
                child_ver->indexes[i].index_name !=
                    child_now->indexes[i].index_name) {
              return false;
            }
          }
          for (size_t i = 0; i < child_now->extended_stats.size(); ++i) {
            if (child_ver->extended_stats[i].stat_id !=
                    child_now->extended_stats[i].stat_id ||
                child_ver->extended_stats[i].stat_name !=
                    child_now->extended_stats[i].stat_name) {
              return false;
            }
          }
          for (size_t i = 0; i < owned_seqs.size(); ++i) {
            if (verified_seqs[i].seq_id != owned_seqs[i].seq_id ||
                verified_seqs[i].schema_name != owned_seqs[i].schema_name ||
                verified_seqs[i].seq_name != owned_seqs[i].seq_name) {
              return false;
            }
          }
          return true;
        };

        if (parent_ver->schema_name != parent_now->schema_name ||
            parent_ver->table_name != parent_now->table_name ||
            child_ver->schema_name != child_now->schema_name ||
            child_ver->table_name != child_now->table_name ||
            child_ver->parent_table_id != parent_tid ||
            !child_ver->partition_bound.has_value() ||
            !child_drop_closure_unchanged()) {
          continue;
        }

        if (!parent_ver->partition_policy.has_value() ||
            !parent_ver->partition_policy->retention.is_set) {
          continue;
        }

        auto still_expired = IsPartitionExpiredByRetention(
            *child_ver->partition_bound, key_type,
            parent_ver->partition_policy->retention, now_utc);
        if (!still_expired.ok() || !still_expired.value()) {
          continue;
        }

        if (!catalog->ListReferencingForeignKeys(child_tid).empty()) {
          ++stats.partitions_skipped_fk;
          continue;
        }
        if (!catalog->ListDependentViewsOfTable(child_tid).empty()) {
          ++stats.partitions_skipped_views;
          continue;
        }

        // Route through `Catalog::DropTableInTxn`: stages O(1)
        // `DeferredDropQueue` ranges, bumps ONLY `parent.topology_epoch`, and
        // `TxnManager::Commit` automatically invokes
        // `SidecarCoordinator::OnDdlOpsCommitted` to retire live child sidecars.
        const Status drop_st = catalog->DropTableInTxn(
            child_ver->schema_name, child_ver->table_name, /*if_exists=*/true,
            drop_guard.txn.get());
        if (!drop_st.ok()) {
          ++stats.errors;
          LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                     "partition_ttl_drop_failed", drop_st,
                     KV("parent", parent_ver->table_name),
                     KV("child", child_ver->table_name));
          continue;
        }

        // Persist monotonic `cf_sys["ttl_dropped_upper:<parent_tid>"]` inside
        // the same DDL transaction so Stage 3C Continuous Aggregates clamp
        // historical dirty-bucket refreshes strictly above dropped raw data,
        // protecting retained cold rollups against late stray writes.
        if (!parent_ver->is_internal_backing &&
            !child_ver->partition_bound->range_upper.empty() &&
            child_ver->partition_bound->range_upper[0].typed_value.has_value()) {
          const Value& uval =
              *child_ver->partition_bound->range_upper[0].typed_value;
          std::optional<int64_t> upper_i64;
          uint8_t type_tag = 0;
          if (uval.Type().id == TypeId::TIMESTAMP) {
            upper_i64 = uval.GetTimestamp();
            type_tag = 0;
          } else if (uval.Type().id == TypeId::TIMESTAMPTZ) {
            upper_i64 = uval.GetTimestampTz();
            type_tag = 1;
          } else if (uval.Type().id == TypeId::DATE) {
            upper_i64 = static_cast<int64_t>(uval.GetDate()) * 86'400'000'000LL;
            type_tag = 0;
          }
          if (upper_i64.has_value() && db_->engine() != nullptr) {
            const std::string ttl_key =
                KeyCodec::EncodeTtlDroppedUpperKey(parent_ver->table_id);
            int64_t next_upper = *upper_i64;
            if (auto cur_res = db_->engine()->GetSys(ttl_key);
                cur_res.ok() && cur_res.value().has_value()) {
              uint8_t prev_tag = 0;
              int64_t prev_upper = 0;
              if (KeyCodec::DecodeTtlDroppedUpperValue(*cur_res.value(),
                                                       &prev_tag,
                                                       &prev_upper) &&
                  prev_tag == type_tag && prev_upper > next_upper) {
                next_upper = prev_upper;
              }
            }
            drop_guard.txn->ddl_journal().RecordSysPut(
                ttl_key,
                KeyCodec::EncodeTtlDroppedUpperValue(type_tag, next_upper));
          }
        }

        const Status commit_st = txn_mgr->Commit(drop_guard.txn.get(), catalog);
        if (!commit_st.ok()) {
          drop_guard.ReleaseNow();
          ++stats.errors;
          LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                     "partition_ttl_commit_failed", commit_st,
                     KV("parent", parent_ver->table_name),
                     KV("child", child_ver->table_name));
          continue;
        }
        drop_guard.txn.reset();

        ++stats.partitions_dropped_ttl;
        std::string upper_text;
        if (!child_ver->partition_bound->range_upper.empty() &&
            child_ver->partition_bound->range_upper[0].typed_value.has_value()) {
          upper_text = child_ver->partition_bound->range_upper[0]
                           .typed_value->ToPgText();
        }
        RSQL_LOG(AUDIT, INFO, "partition_ttl_dropped",
                 KV("parent_id", parent_ver->table_id),
                 KV("parent", parent_ver->table_name), KV("child_id", child_tid),
                 KV("child", child_ver->table_name), KV("upper", upper_text));
      }
    }

    // -------------------------------------------------------------------------
    // Phase 3: Stage 2B `TIERED` Hot-to-Cold Auto-Tiering (`columnar_tier_after`)
    // -------------------------------------------------------------------------
    if (!is_stopped() &&
        parent_peek->EffectiveColumnarMode() == ColumnarStorageMode::TIERED &&
        policy_peek.tier_after.is_set && db_->tiered_storage() != nullptr) {
      std::vector<uint32_t> hot_aged_child_ids;
      if (auto dir = catalog->GetPartitionDirectory(parent_tid);
          dir != nullptr) {
        // `range_entries()` inherently excludes `DEFAULT` partitions.
        for (const PartitionDirectory::RangeEntry& re : dir->range_entries()) {
          auto child_res = catalog->GetTableById(re.table_id);
          if (!child_res.ok() || child_res.value() == nullptr ||
              !child_res.value()->partition_bound.has_value() ||
              child_res.value()->storage_tier != PartitionStorageTier::HOT) {
            continue;
          }
          auto aged_res = IsPartitionExpiredByRetention(
              *child_res.value()->partition_bound, key_type,
              policy_peek.tier_after, now_utc);
          if (aged_res.ok() && aged_res.value()) {
            hot_aged_child_ids.push_back(re.table_id);
          }
        }
      }

      for (uint32_t child_tid : hot_aged_child_ids) {
        if (is_stopped()) {
          break;
        }
        auto seal_res = db_->tiered_storage()->SealPartitionToCold(
            child_tid, /*non_blocking_mdl=*/true, /*activity=*/nullptr,
            stop_flag);
        if (!seal_res.ok()) {
          if (seal_res.status().sql_state() == SqlState::LOCK_NOT_AVAILABLE) {
            ++stats.partitions_skipped_locked;
          } else {
            ++stats.errors;
            LogIfError(LogComp::GOVERNANCE, LogLevel::WARN,
                       "partition_tiered_auto_seal_failed", seal_res.status(),
                       KV("parent_id", parent_tid), KV("child_id", child_tid));
          }
          continue;
        }
        if (seal_res.value().transitioned) {
          ++stats.partitions_sealed;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Phase 3b: Automatic Cold-Partition `S_patch` Re-Compaction Trigger
  // ---------------------------------------------------------------------------
  if (!is_stopped() && db_->tiered_storage() != nullptr) {
    const ColdCompactSweepStats compact_stats =
        db_->tiered_storage()->CompactAllEligibleColdPartitions(
            /*force_if_any_patch_or_stale_order=*/false,
            /*non_blocking_mdl=*/true, stop_flag);
    stats.partitions_patch_compacted += compact_stats.partitions_compacted;
    stats.partitions_skipped_locked += compact_stats.partitions_skipped_locked;
    stats.errors += compact_stats.errors;
  }

  if (stats.partitions_precreated > 0 || stats.partitions_dropped_ttl > 0 ||
      stats.partitions_skipped_locked > 0 || stats.partitions_skipped_fk > 0 ||
      stats.partitions_skipped_views > 0 || stats.partitions_sealed > 0 ||
      stats.partitions_patch_compacted > 0 || stats.errors > 0) {
    RSQL_LOG(GOVERNANCE, INFO, "partition_lifecycle_tick",
             KV("parents_scanned", stats.parents_scanned),
             KV("precreated", stats.partitions_precreated),
             KV("dropped_ttl", stats.partitions_dropped_ttl),
             KV("skipped_locked", stats.partitions_skipped_locked),
             KV("skipped_fk", stats.partitions_skipped_fk),
             KV("skipped_views", stats.partitions_skipped_views),
             KV("sealed", stats.partitions_sealed),
             KV("patch_compacted", stats.partitions_patch_compacted),
             KV("errors", stats.errors));
  }

  return stats;
}

}  // namespace rocksql
