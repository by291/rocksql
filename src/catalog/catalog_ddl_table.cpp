// =============================================================================
// catalog/catalog_ddl_table.cpp — Transactional Table DDL Staging
// =============================================================================
//
// Implements transactional table creation, drop, truncate, and generic
// `StageTableMutationInTxn` overlay staging onto transaction `cf_meta` writes.
// =============================================================================

#include "catalog/catalog_store.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store_internal.hpp"
#include "catalog/pax_segment_ledger.hpp"
#include "catalog/sequence_manager.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

[[nodiscard]] Status AppendTableAndIndexDeleteRanges(
    uint32_t table_id, const TableCatalogEntry& table, std::string_view context,
    std::vector<std::pair<std::string, std::string>>* out_ranges) {
  const std::string data_prefix = KeyCodec::EncodeTablePrefix(table_id);
  auto data_upper = catalog_detail::ComputePrefixUpper(data_prefix, context);
  if (!data_upper.ok()) {
    return data_upper.status();
  }
  out_ranges->emplace_back(data_prefix, std::move(data_upper).value());

  // Enqueue the table's out-of-line `cf_blob` (`0x04`) prefix so `DROP TABLE`
  // and `TRUNCATE TABLE` reclaim all external TOAST blobs in O(1).
  const std::string blob_prefix = KeyCodec::EncodeBlobTablePrefix(table_id);
  auto blob_upper = catalog_detail::ComputePrefixUpper(blob_prefix, context);
  if (!blob_upper.ok()) {
    return blob_upper.status();
  }
  out_ranges->emplace_back(blob_prefix, std::move(blob_upper).value());

  for (const IndexCatalogEntry& idx : table.indexes) {
    if (!idx.IsInlineIndex()) {
      continue;
    }
    const std::string idx_prefix =
        KeyCodec::EncodeIndexPrefix(table_id, idx.index_id);
    auto idx_upper = catalog_detail::ComputePrefixUpper(idx_prefix, context);
    if (!idx_upper.ok()) {
      return idx_upper.status();
    }
    out_ranges->emplace_back(idx_prefix, std::move(idx_upper).value());
  }
  return Status::Ok();
}

[[nodiscard]] Status BuildValidatedTableEntry(const CreateTableRequest& req,
                                              TableCatalogEntry* out_entry) {
  if (req.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (req.columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "table \"" + req.table_name + "\" must have at least one column");
  }

  TableCatalogEntry entry;
  entry.schema_name =
      std::string(catalog_detail::NormalizeSchema(req.schema_name));
  entry.table_name = req.table_name;
  entry.schema_version = 1;
  entry.toast_options = req.toast_options;
  entry.is_partitioned = req.is_partitioned;
  entry.parent_table_id = req.parent_table_id;
  entry.partition_spec = req.partition_spec;
  entry.partition_bound = req.partition_bound;
  entry.partition_policy = req.partition_policy;
  entry.columnar_mode = req.columnar_mode;
  entry.storage_tier = req.storage_tier;
  entry.auto_created_partition = req.auto_created_partition;
  entry.is_internal_backing = req.is_internal_backing;
  entry.columns.reserve(req.columns.size() +
                        (req.pk_column_names.empty() ? 1u : 0u));

  ankerl::unordered_dense::map<std::string_view, uint32_t> col_index_by_name;
  col_index_by_name.reserve(req.columns.size());
  uint32_t max_col_id_plus_1 = 0;

  for (size_t i = 0; i < req.columns.size(); ++i) {
    const ColumnDef& src = req.columns[i];
    if (src.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column name cannot be empty");
    }
    if (!catalog_detail::IsValidColumnStorageType(src.type)) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column \"" + src.name + "\" has unsupported type");
    }
    if (req.pk_column_names.empty() &&
        src.name == CatalogStore::kHiddenRowIdColumnName) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column name \"_rowid\" conflicts with internal row identifier");
    }

    const uint32_t col_idx = static_cast<uint32_t>(i);
    const uint32_t assigned_col_id =
        req.preserve_column_ids ? src.col_id : col_idx;
    if (assigned_col_id + 1u > max_col_id_plus_1) {
      max_col_id_plus_1 = assigned_col_id + 1u;
    }
    ColumnDef col_def{
        assigned_col_id,
        src.name,
        src.type,
        src.nullable,
        src.default_expr_sql,
        src.identity,
        src.identity_seq_id,
    };
    col_def.default_seq_refs = src.default_seq_refs;
    col_def.generated_kind = src.generated_kind;
    col_def.generated_expr_sql = src.generated_expr_sql;
    col_def.generated_ref_col_ids = src.generated_ref_col_ids;
    entry.columns.push_back(std::move(col_def));

    const auto [it, inserted] =
        col_index_by_name.emplace(entry.columns.back().name, col_idx);
    if (!inserted) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column \"" + src.name + "\" specified more than once");
    }
  }

  if (req.pk_column_names.empty()) {
    const uint32_t rowid_idx = static_cast<uint32_t>(entry.columns.size());
    const uint32_t rowid_col_id =
        req.preserve_column_ids
            ? std::max(req.initial_next_col_id, max_col_id_plus_1)
            : rowid_idx;
    if (rowid_col_id + 1u > max_col_id_plus_1) {
      max_col_id_plus_1 = rowid_col_id + 1u;
    }
    entry.columns.emplace_back(rowid_col_id,
                               CatalogStore::kHiddenRowIdColumnName,
                               LogicalType{TypeId::INT8},
                               /*nullable=*/false);
    entry.has_hidden_rowid = true;
    entry.pk_col_indices.push_back(rowid_idx);
  } else {
    entry.has_hidden_rowid = false;
    entry.pk_constraint_name = req.pk_constraint_name.empty()
                                   ? (entry.table_name + "_pkey")
                                   : req.pk_constraint_name;
    entry.pk_col_indices.reserve(req.pk_column_names.size());
    std::unordered_set<uint32_t> seen_pk_cols;

    for (const std::string& pk_name : req.pk_column_names) {
      const auto col_it = col_index_by_name.find(pk_name);
      if (col_it == col_index_by_name.end()) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + pk_name + "\" named in key does not exist");
      }

      const uint32_t pk_idx = col_it->second;
      if (!seen_pk_cols.insert(pk_idx).second) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "column \"" + pk_name +
                                 "\" appears twice in primary key constraint");
      }

      entry.columns[pk_idx].nullable = false;
      entry.pk_col_indices.push_back(pk_idx);
    }
  }

  entry.next_col_id =
      req.preserve_column_ids
          ? std::max(req.initial_next_col_id, max_col_id_plus_1)
          : static_cast<uint32_t>(entry.columns.size());
  entry.next_fk_id = 1;

  if (!req.check_constraints.empty()) {
    std::unordered_set<std::string_view> seen_check_names;
    entry.check_constraints.reserve(req.check_constraints.size());
    for (const CheckConstraintDef& chk : req.check_constraints) {
      if (chk.name.empty() || chk.expr_sql.empty()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "CHECK constraint must specify non-empty name and expression");
      }
      entry.check_constraints.push_back(chk);
      if (!seen_check_names.insert(entry.check_constraints.back().name)
               .second) {
        return Status::Error(SqlState::DUPLICATE_OBJECT,
                             "constraint \"" + chk.name + "\" for relation \"" +
                                 entry.table_name + "\" already exists");
      }
    }
  }

  *out_entry = std::move(entry);
  return Status::Ok();
}

[[nodiscard]] std::string AllocateUniqueRelationName(
    const CatalogSnapshot& snap, std::string_view norm_schema,
    const std::string& base, const std::unordered_set<std::string>& reserved) {
  if (!reserved.contains(base) && !snap.RelationNameExists(norm_schema, base)) {
    return base;
  }
  for (uint32_t suffix = 1; suffix < 1000000; ++suffix) {
    std::string cand = base + std::to_string(suffix);
    if (!reserved.contains(cand) &&
        !snap.RelationNameExists(norm_schema, cand)) {
      return cand;
    }
  }
  return base + "_dup";
}

}  // namespace

// =============================================================================
// Transactional Table DDL Staging
// =============================================================================

Result<std::shared_ptr<const TableCatalogEntry>> CatalogStore::CreateTableInTxn(
    const CreateTableRequest& req, Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::CreateTableInTxn null Transaction");
  }

  TableCatalogEntry new_entry;
  if (Status st = BuildValidatedTableEntry(req, &new_entry); !st.ok()) {
    return st;
  }

  auto snap = VisibleSnapshot(txn);
  if (!snap->schema_id_by_name.contains(new_entry.schema_name)) {
    return Status::Error(
        SqlState::INVALID_SCHEMA_NAME,
        "schema \"" + new_entry.schema_name + "\" does not exist");
  }

  if (const auto tbl_it = snap->table_id_by_name.find(
          CatalogSchemaObjectView{new_entry.schema_name, new_entry.table_name});
      tbl_it != snap->table_id_by_name.end()) {
    if (req.if_not_exists) {
      return snap->tables_by_id.at(tbl_it->second);
    }
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.table_name + "\" already exists");
  }

  if (snap->RelationNameExists(new_entry.schema_name, new_entry.table_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + new_entry.table_name + "\" already exists");
  }

  std::unordered_set<std::string> reserved_names;
  reserved_names.insert(new_entry.table_name);

  const std::string pk_name = new_entry.EffectivePkName();
  if (!pk_name.empty()) {
    if (reserved_names.contains(pk_name) ||
        snap->RelationNameExists(new_entry.schema_name, pk_name)) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + pk_name + "\" already exists");
    }
    reserved_names.insert(pk_name);
  }

  auto tid_res = seq_mgr_->AllocateTableId();
  if (!tid_res.ok()) {
    return tid_res.status();
  }
  new_entry.table_id = tid_res.value();
  new_entry.storage_id = new_entry.table_id;

  // Logical partitioned parents (`is_partitioned == true`) never own physical
  // row-store or columnar-replica storage: retain `columnar_replica` as a pure
  // template (`replica_id = 0`) without allocating a replica ID or emitting a
  // `SidecarDdlOp`.
  //
  // Concrete `TIERED` child partitions ALWAYS allocate a dedicated
  // `pax_ledger_artifact_id` once at creation, and allocate a strictly distinct
  // `columnar_replica->replica_id` ONLY when `hot_replica == true`.
  uint64_t allocated_columnar_rid = 0;
  if (!req.is_partitioned &&
      new_entry.EffectiveColumnarMode() == ColumnarStorageMode::APPEND_ONLY) {
    // Concrete `APPEND_ONLY` (`USING pax`) tables — both standalone and
    // partition children — allocate a dedicated `pax_ledger_artifact_id` once
    // at creation and NEVER allocate an async `ChangeStream` `replica_id`.
    auto ledger_aid_res = AllocateSidecarArtifactId();
    if (!ledger_aid_res.ok()) {
      return ledger_aid_res.status();
    }
    new_entry.pax_ledger_artifact_id = ledger_aid_res.value();

    ColumnarReplicaSpec spec =
        req.columnar_replica.value_or(ColumnarReplicaSpec{});
    spec.replica_id = 0;
    spec.hot_replica = false;
    spec.auto_managed = false;
    spec.state = ColumnarReplicaState::READY;
    new_entry.columnar_replica = spec;
  } else if (!req.is_partitioned &&
             new_entry.EffectiveColumnarMode() == ColumnarStorageMode::TIERED) {
    auto ledger_aid_res = AllocateSidecarArtifactId();
    if (!ledger_aid_res.ok()) {
      return ledger_aid_res.status();
    }
    new_entry.pax_ledger_artifact_id = ledger_aid_res.value();
    new_entry.storage_tier = PartitionStorageTier::HOT;

    ColumnarReplicaSpec spec =
        req.columnar_replica.value_or(ColumnarReplicaSpec{});
    spec.auto_managed = false;
    if (spec.hot_replica) {
      auto rid_res = AllocateSidecarArtifactId();
      if (!rid_res.ok()) {
        return rid_res.status();
      }
      allocated_columnar_rid = rid_res.value();
      spec.replica_id = allocated_columnar_rid;
      spec.state = ColumnarReplicaState::READY;
    } else {
      spec.replica_id = 0;
      spec.state = ColumnarReplicaState::BACKFILLING;
    }
    new_entry.columnar_replica = spec;
  } else if (req.columnar_replica.has_value()) {
    ColumnarReplicaSpec spec = *req.columnar_replica;
    if (req.is_partitioned) {
      spec.replica_id = 0;
      spec.state =
          (new_entry.EffectiveColumnarMode() == ColumnarStorageMode::TIERED &&
           !spec.hot_replica)
              ? ColumnarReplicaState::BACKFILLING
              : ColumnarReplicaState::READY;
      spec.auto_managed = false;
      new_entry.columnar_replica = spec;
    } else {
      auto rid_res = AllocateSidecarArtifactId();
      if (!rid_res.ok()) {
        return rid_res.status();
      }
      allocated_columnar_rid = rid_res.value();
      spec.replica_id = allocated_columnar_rid;
      spec.state = ColumnarReplicaState::READY;
      spec.auto_managed = false;
      new_entry.columnar_replica = spec;
    }
    if (new_entry.columnar_mode == ColumnarStorageMode::NONE) {
      new_entry.columnar_mode = ColumnarStorageMode::REPLICA;
    }
  }

  // 1. Materialize inline/table `UNIQUE` constraint indexes.
  for (const CreateTableUniqueSpec& uq : req.unique_constraints) {
    if (uq.col_names.empty()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "UNIQUE constraint must specify at least one column");
    }
    std::vector<IndexColumnDef> key_cols;
    key_cols.reserve(uq.col_names.size());
    std::unordered_set<uint32_t> seen_uq_cols;
    for (const std::string& col_name : uq.col_names) {
      const auto col_idx = new_entry.FindColumnIndex(col_name);
      if (!col_idx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(new_entry, *col_idx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_name + "\" named in key does not exist");
      }
      if (!seen_uq_cols.insert(*col_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + col_name + "\" appears twice in unique constraint");
      }
      key_cols.push_back(IndexColumnDef{*col_idx, /*is_desc=*/false});
    }

    std::string idx_name;
    if (!uq.constraint_name.empty()) {
      if (reserved_names.contains(uq.constraint_name) ||
          snap->RelationNameExists(new_entry.schema_name, uq.constraint_name)) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "relation \"" + uq.constraint_name + "\" already exists");
      }
      idx_name = uq.constraint_name;
    } else {
      std::string base = new_entry.table_name;
      for (const std::string& col_name : uq.col_names) {
        base += "_" + col_name;
      }
      base += "_key";
      idx_name = AllocateUniqueRelationName(*snap, new_entry.schema_name, base,
                                            reserved_names);
    }
    reserved_names.insert(idx_name);

    auto iid_res = seq_mgr_->AllocateIndexId();
    if (!iid_res.ok()) {
      return iid_res.status();
    }

    IndexCatalogEntry idx_entry{
        iid_res.value(),       new_entry.table_id,
        new_entry.schema_name, std::move(idx_name),
        /*unique=*/true,       std::move(key_cols),
        /*created_ts=*/0,
        /*constraint=*/true,
    };
    idx_entry.pending_commit_ts_stamp = true;
    new_entry.indexes.push_back(std::move(idx_entry));
  }

  // 2. Materialize owned `SERIAL` and `GENERATED AS IDENTITY` sequences.
  std::vector<SequenceCatalogEntry> owned_sequences;
  for (const CreateTableAutoSeqSpec& spec : req.auto_sequences) {
    if (spec.col_idx >= new_entry.columns.size() ||
        catalog_detail::IsHiddenRowIdColumn(new_entry, spec.col_idx)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CatalogStore::CreateTableInTxn auto_sequence col_idx out of range");
    }

    ColumnDef& col = new_entry.columns[spec.col_idx];
    if (col.type.id != TypeId::INT4 && col.type.id != TypeId::INT8) {
      return Status::Error(SqlState::DATATYPE_MISMATCH,
                           "identity or serial column \"" + col.name +
                               "\" must have integer or bigint type");
    }

    CreateSequenceRequest sreq = spec.seq_options;
    sreq.schema_name = new_entry.schema_name;
    sreq.data_type = col.type;
    if (sreq.seq_name.empty()) {
      const std::string base = new_entry.table_name + "_" + col.name + "_seq";
      sreq.seq_name = AllocateUniqueRelationName(*snap, new_entry.schema_name,
                                                 base, reserved_names);
    } else if (reserved_names.contains(sreq.seq_name) ||
               snap->RelationNameExists(new_entry.schema_name, sreq.seq_name)) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + sreq.seq_name + "\" already exists");
    }
    reserved_names.insert(sreq.seq_name);

    SequenceCatalogEntry seq_entry;
    if (Status st =
            SequenceManager::BuildValidatedSequenceEntry(sreq, &seq_entry);
        !st.ok()) {
      return st;
    }

    auto sid_res = seq_mgr_->AllocateSeqId();
    if (!sid_res.ok()) {
      return sid_res.status();
    }
    seq_entry.seq_id = sid_res.value();
    seq_entry.owned_by_table_id = new_entry.table_id;
    seq_entry.owned_by_col_id = col.col_id;

    col.nullable = false;
    if (spec.is_identity) {
      col.identity_seq_id = seq_entry.seq_id;
      col.default_expr_sql.reset();
      col.default_seq_refs.clear();
    } else {
      const std::string qualified_seq = QuoteSqlIdent(seq_entry.schema_name) +
                                        "." + QuoteSqlIdent(seq_entry.seq_name);
      col.default_expr_sql =
          "nextval('" + EscapeSqlSingleQuotes(qualified_seq) + "')";
      col.default_seq_refs = {DefaultSequenceRef{
          seq_entry.seq_id,
          seq_entry.schema_name,
          seq_entry.seq_name,
      }};
    }

    owned_sequences.push_back(std::move(seq_entry));
  }

  // 3. Materialize `FOREIGN KEY` constraints (external & self-referencing).
  for (const CreateTableForeignKeySpec& fk_spec : req.foreign_keys) {
    std::vector<uint32_t> child_col_ids;
    child_col_ids.reserve(fk_spec.col_names.size());
    for (const std::string& cn : fk_spec.col_names) {
      const auto cidx = new_entry.FindColumnIndex(cn);
      if (!cidx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(new_entry, *cidx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + cn + "\" referenced in foreign key does not exist");
      }
      child_col_ids.push_back(new_entry.columns[*cidx].col_id);
    }

    const std::string_view ref_schema =
        catalog_detail::NormalizeSchema(fk_spec.ref_schema);
    const bool is_self = (ref_schema == new_entry.schema_name &&
                          fk_spec.ref_table == new_entry.table_name);
    const TableCatalogEntry* parent_ptr = nullptr;
    if (is_self) {
      parent_ptr = &new_entry;
    } else {
      const auto pit = snap->table_id_by_name.find(
          CatalogSchemaObjectView{ref_schema, fk_spec.ref_table});
      if (pit == snap->table_id_by_name.end()) {
        return Status::Error(
            SqlState::UNDEFINED_TABLE,
            "relation \"" + fk_spec.ref_table + "\" does not exist");
      }
      parent_ptr = snap->tables_by_id.at(pit->second).get();
    }

    std::vector<uint32_t> ref_col_ids;
    ref_col_ids.reserve(fk_spec.ref_col_names.size());
    for (const std::string& rcn : fk_spec.ref_col_names) {
      const auto ridx = parent_ptr->FindColumnIndex(rcn);
      if (!ridx.has_value() ||
          catalog_detail::IsHiddenRowIdColumn(*parent_ptr, *ridx)) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + rcn + "\" referenced in foreign key does not exist");
      }
      ref_col_ids.push_back(parent_ptr->columns[*ridx].col_id);
    }

    if (!HasCoveringUniqueKey(*parent_ptr, ref_col_ids)) {
      return Status::Error(
          SqlState::INVALID_FOREIGN_KEY,
          "there is no unique constraint matching given keys for referenced "
          "table \"" +
              parent_ptr->table_name + "\"");
    }

    std::string fk_name = fk_spec.constraint_name;
    if (fk_name.empty()) {
      std::string base = new_entry.table_name;
      for (const std::string& cn : fk_spec.col_names) {
        base += "_" + cn;
      }
      base += "_fkey";
      fk_name = base;
      for (uint32_t suffix = 1; reserved_names.contains(fk_name); ++suffix) {
        fk_name = base + std::to_string(suffix);
      }
    } else if (reserved_names.contains(fk_name)) {
      return Status::Errorf(
          SqlState::DUPLICATE_OBJECT,
          "constraint \"{}\" for relation \"{}\" already exists", fk_name,
          new_entry.table_name);
    }
    reserved_names.insert(fk_name);

    ForeignKeyConstraintDef fk_def;
    fk_def.fk_id = new_entry.next_fk_id++;
    fk_def.name = std::move(fk_name);
    fk_def.col_ids = std::move(child_col_ids);
    fk_def.ref_table_id = parent_ptr->table_id;
    fk_def.ref_col_ids = std::move(ref_col_ids);
    fk_def.on_delete = fk_spec.on_delete;
    fk_def.on_update = fk_spec.on_update;
    fk_def.is_inherited = fk_spec.is_inherited;
    new_entry.foreign_keys.push_back(std::move(fk_def));
  }

  // 4. Serialize and stage table + owned sequences into `TxnWriteBuffer`.
  auto tbl_pb = catalog_detail::SerializeTableProto(new_entry);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  std::vector<std::pair<std::string, std::string>> seq_pbs;
  seq_pbs.reserve(owned_sequences.size());
  for (const SequenceCatalogEntry& seq : owned_sequences) {
    auto spb = catalog_detail::SerializeSequenceProto(seq);
    if (!spb.ok()) {
      return spb.status();
    }
    seq_pbs.emplace_back(KeyCodec::EncodeMetaSequenceKey(seq.seq_id),
                         std::move(spb).value());
  }

  if (Status st =
          txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(new_entry.table_id),
                            std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  if (allocated_columnar_rid != 0) {
    txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
        .kind = SidecarKind::COLUMNAR_REPLICA,
        .action = SidecarDdlAction::ACTIVATE_OR_REFRESH,
        .table_id = new_entry.table_id,
        .new_artifact_id = allocated_columnar_rid,
        .old_artifact_id = 0,
        .prebuilt_already_activated = false,
    });
  }

  for (size_t i = 0; i < owned_sequences.size(); ++i) {
    if (Status st =
            txn->ApplyMetaPut(seq_pbs[i].first, std::move(seq_pbs[i].second));
        !st.ok()) {
      return st;
    }
    txn->ddl_journal().RecordSeqRuntime(
        owned_sequences[i].seq_id, owned_sequences[i].start_value,
        /*is_called=*/false, /*is_reset=*/false);
  }

  if (new_entry.IsPartitionChild()) {
    txn->ddl_journal().RecordTableEpochMutation(
        new_entry.parent_table_id, /*schema_mutated=*/false,
        /*replica_mutated=*/false, /*topology_mutated=*/true,
        /*storage_gen_mutated=*/false);
  }

  return std::make_shared<const TableCatalogEntry>(std::move(new_entry));
}

Status CatalogStore::DropTableInTxn(std::string_view schema,
                                    std::string_view name, bool if_exists,
                                    Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "CatalogStore::DropTableInTxn null Transaction");
  }

  const std::string_view norm_schema = catalog_detail::NormalizeSchema(schema);
  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto tbl_it =
      snap->table_id_by_name.find(CatalogSchemaObjectView{norm_schema, name});
  if (tbl_it == snap->table_id_by_name.end()) {
    if (snap->view_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name}) ||
        snap->seq_id_by_name.contains(
            CatalogSchemaObjectView{norm_schema, name})) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + std::string(name) + "\" is not a table");
    }
    if (if_exists) {
      return Status::Ok();
    }
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "table \"" + std::string(norm_schema) + "." +
                             std::string(name) + "\" does not exist");
  }

  const std::shared_ptr<const TableCatalogEntry> target =
      snap->tables_by_id.at(tbl_it->second);
  const uint32_t tid = target->table_id;

  if (Status st = CheckTableWriteCompatible(tid, *txn); !st.ok()) {
    return st;
  }

  // Reject dropping a table still referenced by another surviving table's FK
  // (`CASCADE` callers strip child FKs first).
  if (const auto rfk_it = snap->referencing_fks_by_target_id.find(tid);
      rfk_it != snap->referencing_fks_by_target_id.end()) {
    for (const auto& entry : rfk_it->second) {
      if (entry.child_table_id != tid) {
        const auto& child_tbl = snap->tables_by_id.at(entry.child_table_id);
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop table \"{}\" because constraint \"{}\" on table "
            "\"{}\" depends on it",
            target->table_name, entry.fk.name, child_tbl->table_name);
      }
    }
  }

  // Reject dropping a table while any surviving view depends on it.
  for (const auto& [vid, view] : snap->views_by_id) {
    (void)vid;
    if (view != nullptr &&
        std::find(view->dep_table_ids.begin(), view->dep_table_ids.end(),
                  tid) != view->dep_table_ids.end()) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop table \"{}\" because view \"{}\" depends on it",
          target->table_name, view->view_name);
    }
  }

  // Collect all owned sequences (`SERIAL` / `IDENTITY`) to cascade-drop.
  std::vector<uint32_t> owned_seq_ids;
  for (const auto& [sid, seq] : snap->sequences_by_id) {
    if (seq.owned_by_table_id == tid) {
      owned_seq_ids.push_back(sid);
    }
  }

  // Compute deferred physical drop ranges when `tid` existed in the committed
  // snapshot (covering both committed table rows and committed index prefixes
  // under the committed physical `storage_id`).
  std::vector<std::pair<std::string, std::string>> deferred_ranges;
  uint32_t dropped_committed_tid = 0;
  uint32_t committed_sid = 0;
  std::vector<RetiredSidecarArtifact> retired_sidecars;
  std::array<bool, kSidecarKindCount> had_deferred_sidecar_ids{};
  if (const auto cit = committed->tables_by_id.find(tid);
      cit != committed->tables_by_id.end() && cit->second != nullptr &&
      !cit->second->IsPartitionedParent()) {
    dropped_committed_tid = tid;
    committed_sid = cit->second->effective_storage_id();
    if (Status st = AppendTableAndIndexDeleteRanges(
            committed_sid, *cit->second, "CatalogStore::DropTableInTxn",
            &deferred_ranges);
        !st.ok()) {
      return st;
    }
    if (cit->second->columnar_replica.has_value() &&
        cit->second->columnar_replica->replica_id != 0) {
      retired_sidecars.push_back(
          RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA,
                                 cit->second->columnar_replica->replica_id});
    }
    if (cit->second->pax_ledger_artifact_id != 0) {
      if (pax_ledger_ != nullptr) {
        for (const StagedPaxSegmentOp& retire_op :
             pax_ledger_->BuildRetireAllOpsForArtifact(
                 cit->second->pax_ledger_artifact_id)) {
          txn->ddl_journal().RecordPaxSegmentOp(retire_op);
        }
      }
      const uint64_t hot_rid = cit->second->columnar_replica.has_value()
                                   ? cit->second->columnar_replica->replica_id
                                   : 0u;
      if (cit->second->pax_ledger_artifact_id != hot_rid) {
        retired_sidecars.push_back(
            RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA,
                                   cit->second->pax_ledger_artifact_id});
      }
    }
    for (const IndexCatalogEntry& idx : cit->second->indexes) {
      if (idx.sidecar_artifact_id == 0) {
        continue;
      }
      const std::optional<SidecarKind> kind = idx.SidecarKindOpt();
      if (kind.has_value()) {
        retired_sidecars.push_back(
            RetiredSidecarArtifact{*kind, idx.sidecar_artifact_id});
        had_deferred_sidecar_ids[static_cast<size_t>(*kind)] = true;
      }
    }
  }

  // Apply `0x03` deletions to `TxnWriteBuffer`.
  if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaTableKey(tid));
      !st.ok()) {
    return st;
  }
  for (uint32_t sid : owned_seq_ids) {
    if (Status st = txn->ApplyMetaDelete(KeyCodec::EncodeMetaSequenceKey(sid));
        !st.ok()) {
      return st;
    }
  }

  // Record data-prefix filter (for concrete tables only — logical partitioned
  // parents hold zero physical row/index data).
  if (!target->IsPartitionedParent()) {
    const uint32_t target_sid = target->effective_storage_id();
    txn->ddl_journal().RecordDroppedTableDataPrefix(target_sid);
    if (committed_sid != 0 && committed_sid != target_sid) {
      txn->ddl_journal().RecordDroppedTableDataPrefix(committed_sid);
    }
    if (dropped_committed_tid != 0) {
      txn->ddl_journal().RecordDeferredDrop(std::move(deferred_ranges),
                                            dropped_committed_tid,
                                            std::move(retired_sidecars));
    }
  }

  // Dropping a concrete child partition directly bumps ONLY the parent's
  // `topology_epoch` (never `schema_epoch`).
  if (target->IsPartitionChild()) {
    txn->ddl_journal().RecordTableEpochMutation(
        target->parent_table_id, /*schema_mutated=*/false,
        /*replica_mutated=*/false, /*topology_mutated=*/true,
        /*storage_gen_mutated=*/false);
  }

  // Record post-commit replica detachment when either the active staged entry
  // or the pre-existing committed entry carried a columnar replica.
  const uint64_t target_rid = target->columnar_replica.has_value()
                                  ? target->columnar_replica->replica_id
                                  : 0u;
  uint64_t committed_rid = 0;
  if (const auto cit = committed->tables_by_id.find(tid);
      cit != committed->tables_by_id.end() && cit->second != nullptr &&
      cit->second->columnar_replica.has_value()) {
    committed_rid = cit->second->columnar_replica->replica_id;
  }
  for (SidecarKind kind : kSecondaryIndexSidecarKinds) {
    if (had_deferred_sidecar_ids[static_cast<size_t>(kind)]) {
      txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
          .kind = kind,
          .action = SidecarDdlAction::DROP_TABLE,
          .table_id = tid,
      });
    }
  }
  if (committed_rid != 0) {
    txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
        .kind = SidecarKind::COLUMNAR_REPLICA,
        .action = SidecarDdlAction::DISABLE_OR_DROP_REPLICA,
        .table_id = tid,
        .new_artifact_id = 0,
        .old_artifact_id = committed_rid,
    });
  }
  if (target_rid != 0 && target_rid != committed_rid) {
    txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
        .kind = SidecarKind::COLUMNAR_REPLICA,
        .action = SidecarDdlAction::DISABLE_OR_DROP_REPLICA,
        .table_id = tid,
        .new_artifact_id = 0,
        .old_artifact_id = target_rid,
    });
  }
  return Status::Ok();
}

Status CatalogStore::TruncateTableInTxn(uint32_t table_id, Transaction* txn) {
  if (engine_ == nullptr || txn == nullptr || table_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::TruncateTableInTxn called with invalid arguments");
  }
  if (txn->state() != Transaction::State::ACTIVE) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::TruncateTableInTxn called on non-active transaction");
  }
  if (txn->is_read_only()) {
    return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                         "cannot execute TRUNCATE in a read-only transaction");
  }

  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const auto tbl_it = snap->tables_by_id.find(table_id);
  if (tbl_it == snap->tables_by_id.end() || tbl_it->second == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "relation with table_id " + std::to_string(table_id) +
                             " does not exist");
  }
  if (Status st = CheckTableWriteCompatible(table_id, *txn); !st.ok()) {
    return st;
  }
  const std::shared_ptr<const TableCatalogEntry> old_table = tbl_it->second;

  auto new_sid_res = seq_mgr_->AllocateTableId();
  if (!new_sid_res.ok()) {
    return new_sid_res.status();
  }
  const uint32_t new_storage_id = new_sid_res.value();
  const uint32_t old_storage_id = old_table->effective_storage_id();

  TableCatalogEntry updated = *old_table;
  updated.storage_id = new_storage_id;

  // The newly allocated physical `storage_id` starts completely empty with zero
  // old-version rows on disk, so clearing `schema_history` and frozen column
  // `missing_default_value` entries resets schema-evolution history cleanly.
  // Older MVCC snapshots continue reading their pre-truncate immutable
  // `TableCatalogEntry` (with full `schema_history`) from `committed_history_`.
  updated.schema_history.clear();
  for (ColumnDef& col : updated.columns) {
    col.missing_default_value.reset();
  }
  updated.RefreshEvolutionLayouts();

  // Rotate `replica_id` alongside the fresh `storage_id` when the table runs
  // an active async columnar replica (`REPLICA`, or `TIERED` with
  // `hot_replica == true`). For `TIERED` and `APPEND_ONLY` tables, `TRUNCATE`
  // also retires all active ledger segments (and resets `TIERED` `storage_tier`
  // back to `HOT` so post-truncate writes resume cleanly in the hot tier).
  const ColumnarStorageMode trunc_mode = old_table->EffectiveColumnarMode();
  if (trunc_mode == ColumnarStorageMode::TIERED ||
      trunc_mode == ColumnarStorageMode::APPEND_ONLY) {
    if (trunc_mode == ColumnarStorageMode::TIERED) {
      updated.storage_tier = PartitionStorageTier::HOT;
    }
    if (old_table->pax_ledger_artifact_id != 0 && pax_ledger_ != nullptr) {
      for (const StagedPaxSegmentOp& retire_op :
           pax_ledger_->BuildRetireAllOpsForArtifact(
               old_table->pax_ledger_artifact_id)) {
        txn->ddl_journal().RecordPaxSegmentOp(retire_op);
      }
    }
  }

  uint64_t old_replica_id = 0;
  uint64_t new_replica_id = 0;
  if (old_table->columnar_replica.has_value()) {
    old_replica_id = old_table->columnar_replica->replica_id;
    const bool needs_hot_replica =
        (old_table->EffectiveColumnarMode() == ColumnarStorageMode::REPLICA) ||
        (old_table->EffectiveColumnarMode() == ColumnarStorageMode::TIERED &&
         old_table->columnar_replica->hot_replica);
    if (needs_hot_replica) {
      auto new_rid_res = AllocateSidecarArtifactId();
      if (!new_rid_res.ok()) {
        return new_rid_res.status();
      }
      new_replica_id = new_rid_res.value();
      updated.columnar_replica->replica_id = new_replica_id;
      updated.columnar_replica->state = ColumnarReplicaState::READY;
    } else {
      updated.columnar_replica->replica_id = 0;
      updated.columnar_replica->state =
          (old_table->EffectiveColumnarMode() ==
           ColumnarStorageMode::APPEND_ONLY)
              ? ColumnarReplicaState::READY
              : ColumnarReplicaState::BACKFILLING;
    }
  }

  // When `old_storage_id` is the committed physical generation on disk:
  //   1. Prune obsolete `storage_history` entries already below RocksDB's
  //      `FullHistoryTsLow()` GC watermark so `storage_history` stays bounded.
  //   2. Append `{old_storage_id, 0, pending_commit_ts_stamp = true}` (stamped
  //      to `effective_commit_ts` at COMMIT) so older `REPEATABLE READ`
  //      snapshots continue scanning `old_storage_id` cleanly.
  //   3. Enqueue `[old_storage_id data + index ranges]` (and committed
  //      `old_replica_id`, if any) into `DeferredDropQueue` so physical space
  //      is reclaimed once all older snapshots complete.
  // Rotate each sidecar index's `sidecar_artifact_id` alongside
  // `new_storage_id` so post-commit initializes clean empty artifacts for the
  // truncated table, while pre-truncate artifact directories are reclaimed once
  // older snapshots finish.
  std::array<bool, kSidecarKindCount> rotated_any_sidecar{};
  for (IndexCatalogEntry& idx : updated.indexes) {
    const std::optional<SidecarKind> kind = idx.SidecarKindOpt();
    if (!kind.has_value()) {
      continue;
    }
    auto new_aid_res = AllocateSidecarArtifactId();
    if (!new_aid_res.ok()) {
      return new_aid_res.status();
    }
    idx.SetSidecarArtifactId(new_aid_res.value());
    rotated_any_sidecar[static_cast<size_t>(*kind)] = true;
  }

  std::vector<std::pair<std::string, std::string>> deferred_ranges;
  std::vector<RetiredSidecarArtifact> retired_sidecars;
  const auto cit = committed->tables_by_id.find(table_id);
  if (cit != committed->tables_by_id.end() && cit->second != nullptr &&
      cit->second->effective_storage_id() == old_storage_id) {
    const uint64_t gc_low = engine_->FullHistoryTsLow();
    std::erase_if(updated.storage_history,
                  [gc_low](const StorageGenerationEntry& gen) {
                    return !gen.pending_commit_ts_stamp &&
                           gen.replaced_commit_ts <= gc_low;
                  });
    updated.storage_history.push_back(StorageGenerationEntry{
        .storage_id = old_storage_id,
        .replaced_commit_ts = 0,
        .pending_commit_ts_stamp = true,
    });

    if (Status st = AppendTableAndIndexDeleteRanges(
            old_storage_id, *cit->second, "CatalogStore::TruncateTableInTxn",
            &deferred_ranges);
        !st.ok()) {
      return st;
    }
    if (cit->second->columnar_replica.has_value() &&
        cit->second->columnar_replica->replica_id != 0) {
      retired_sidecars.push_back(
          RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA,
                                 cit->second->columnar_replica->replica_id});
    }
    for (const IndexCatalogEntry& cidx : cit->second->indexes) {
      if (cidx.sidecar_artifact_id == 0) {
        continue;
      }
      if (const std::optional<SidecarKind> kind = cidx.SidecarKindOpt();
          kind.has_value()) {
        retired_sidecars.push_back(
            RetiredSidecarArtifact{*kind, cidx.sidecar_artifact_id});
      }
    }
  }

  auto tbl_pb = catalog_detail::SerializeTableProto(updated);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(table_id),
                                    std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  txn->ddl_journal().RecordTableEpochMutation(
      table_id, /*schema_mutated=*/true,
      /*replica_mutated=*/new_replica_id != 0);

  // Record CAGG dirty markers when truncating a Continuous Aggregate source
  // table or one of its child partitions (bounded `[lo, hi - 1]` for RANGE
  // partitions on `ts_col`, otherwise `full_resync`).
  if (!old_table->is_internal_backing) {
    auto record_cagg_truncate_for = [&](uint32_t target_tid,
                                        bool is_child_part) {
      const auto cit = snap->caggs_by_source_table_id.find(target_tid);
      if (cit == snap->caggs_by_source_table_id.end()) {
        return;
      }
      const TableCatalogEntry* parent_ptr = nullptr;
      if (is_child_part) {
        if (const auto pit = snap->tables_by_id.find(target_tid);
            pit != snap->tables_by_id.end()) {
          parent_ptr = pit->second.get();
        }
      }
      for (uint32_t mvid : cit->second) {
        const auto mvit = snap->matviews_by_id.find(mvid);
        if (mvit == snap->matviews_by_id.end() || mvit->second == nullptr) {
          continue;
        }
        const MaterializedViewCatalogEntry& mv = *mvit->second;
        bool bounded = false;
        if (is_child_part && parent_ptr != nullptr &&
            parent_ptr->partition_spec.has_value() &&
            parent_ptr->partition_spec->strategy == PartitionStrategy::RANGE &&
            parent_ptr->partition_spec->key_col_ids.size() == 1u &&
            parent_ptr->partition_spec->key_col_ids[0] ==
                mv.bucket_spec.ts_col_id &&
            old_table->partition_bound.has_value() &&
            !old_table->partition_bound->is_default &&
            old_table->partition_bound->range_lower.size() == 1u &&
            old_table->partition_bound->range_upper.size() == 1u &&
            old_table->partition_bound->range_lower[0].kind ==
                PartitionBoundKind::VALUE &&
            old_table->partition_bound->range_upper[0].kind ==
                PartitionBoundKind::VALUE &&
            old_table->partition_bound->range_lower[0]
                .typed_value.has_value() &&
            old_table->partition_bound->range_upper[0]
                .typed_value.has_value()) {
          auto extract_i64 = [&](const Value& v) -> std::optional<int64_t> {
            if (v.IsNull()) {
              return std::nullopt;
            }
            if (mv.bucket_spec.ts_type_id == TypeId::TIMESTAMP &&
                v.Type().id == TypeId::TIMESTAMP) {
              return v.GetTimestamp();
            }
            if (mv.bucket_spec.ts_type_id == TypeId::TIMESTAMPTZ &&
                v.Type().id == TypeId::TIMESTAMPTZ) {
              return v.GetTimestampTz();
            }
            if (mv.bucket_spec.ts_type_id == TypeId::INT8 &&
                v.Type().id == TypeId::INT8) {
              return v.GetInt8();
            }
            return std::nullopt;
          };
          const auto lo =
              extract_i64(*old_table->partition_bound->range_lower[0]
                               .typed_value);
          const auto hi =
              extract_i64(*old_table->partition_bound->range_upper[0]
                               .typed_value);
          if (lo.has_value() && hi.has_value() && *lo < *hi) {
            txn->cagg_dirty_tracker().RecordCommittedRange(mvid, *lo, *hi - 1);
            bounded = true;
          }
        }
        if (!bounded) {
          txn->cagg_dirty_tracker().RecordCommittedFullResync(mvid);
        }
      }
    };

    record_cagg_truncate_for(table_id, /*is_child_part=*/false);
    if (old_table->parent_table_id != 0) {
      record_cagg_truncate_for(old_table->parent_table_id,
                               /*is_child_part=*/true);
    }
  }

  if (!deferred_ranges.empty() || !retired_sidecars.empty()) {
    txn->ddl_journal().RecordDeferredDrop(std::move(deferred_ranges),
                                          /*dropped_committed_table_id=*/0,
                                          std::move(retired_sidecars));
  }
  if (new_replica_id != 0 || old_replica_id != 0) {
    txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
        .kind = SidecarKind::COLUMNAR_REPLICA,
        .action = (new_replica_id == 0)
                      ? SidecarDdlAction::DISABLE_OR_DROP_REPLICA
                      : SidecarDdlAction::ACTIVATE_OR_REFRESH,
        .table_id = table_id,
        .new_artifact_id = new_replica_id,
        .old_artifact_id = old_replica_id,
    });
  }
  for (SidecarKind kind : kSecondaryIndexSidecarKinds) {
    if (rotated_any_sidecar[static_cast<size_t>(kind)]) {
      txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
          .kind = kind,
          .action = SidecarDdlAction::ACTIVATE_OR_REFRESH,
          .table_id = table_id,
          .preserves_existing = false,
          .rotates_all = true,
      });
    }
  }
  txn->ddl_journal().RecordDroppedTableDataPrefix(old_storage_id);
  txn->ddl_journal().RecordTableWriteEffect(table_id, /*clear_stats=*/true,
                                            /*mark_rewritten=*/false);
  txn->ddl_journal().RecordTruncatedTable(table_id);

  // Register the newly allocated physical `storage_id` so subsequent writes in
  // the same transaction immediately map back to logical `table_id`.
  txn->RecordStorageTableMapping(new_storage_id, table_id);

  return Status::Ok();
}

Status CatalogStore::StageTableMutationInTxn(
    Transaction* txn, const std::shared_ptr<const TableCatalogEntry>& updated,
    const TableOverlayMutationFlags& flags) {
  if (txn == nullptr || updated == nullptr || updated->table_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "CatalogStore::StageTableMutationInTxn called with invalid arguments");
  }

  auto [snap, committed] = VisibleAndCommittedSnapshots(txn);

  const uint32_t tid = updated->table_id;
  const auto cur_it = snap->tables_by_id.find(tid);
  if (cur_it == snap->tables_by_id.end() || !cur_it->second) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "relation \"" + updated->table_name + "\" does not exist");
  }
  if (Status st = CheckTableWriteCompatible(tid, *txn); !st.ok()) {
    return st;
  }
  const std::shared_ptr<const TableCatalogEntry> cur = cur_it->second;

  // 1. Validate table rename.
  const bool renamed = (cur->schema_name != updated->schema_name ||
                        cur->table_name != updated->table_name);
  if (renamed &&
      snap->RelationNameExists(updated->schema_name, updated->table_name)) {
    return Status::Error(
        SqlState::DUPLICATE_TABLE,
        "relation \"" + updated->table_name + "\" already exists");
  }

  // 2. Validate PK constraint name change.
  const std::string cur_pk_name = cur->EffectivePkName();
  const std::string new_pk_name = updated->EffectivePkName();
  if (!new_pk_name.empty() && new_pk_name != cur_pk_name) {
    if (new_pk_name == updated->table_name ||
        snap->RelationNameExists(updated->schema_name, new_pk_name)) {
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + new_pk_name + "\" already exists");
    }
  }

  // 3. Validate newly added or renamed index names.
  std::unordered_set<std::string> self_idx_names;
  for (const IndexCatalogEntry& old_idx : cur->indexes) {
    self_idx_names.insert(old_idx.schema_name + "\x1f" + old_idx.index_name);
  }
  std::unordered_set<std::string> seen_new_idx_names;
  for (const IndexCatalogEntry& idx : updated->indexes) {
    const std::string key = idx.schema_name + "\x1f" + idx.index_name;
    if (!seen_new_idx_names.insert(key).second) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + idx.index_name + "\" already exists");
    }
    if (self_idx_names.contains(key)) {
      continue;
    }
    if (idx.index_name == updated->table_name ||
        (!new_pk_name.empty() && idx.index_name == new_pk_name) ||
        snap->RelationNameExists(idx.schema_name, idx.index_name)) {
      return Status::Error(
          SqlState::DUPLICATE_TABLE,
          "relation \"" + idx.index_name + "\" already exists");
    }
  }

  // 4. Mark transient `pending_*_commit_ts_stamp` flags directly on the staged
  //    entry so commit stamps exact `effective_commit_ts` and savepoints
  //    restore prior flags automatically via `TxnWriteBuffer`.
  TableCatalogEntry staged = *updated;
  if (flags.row_layout_rewritten) {
    staged.pending_min_compatible_read_ts_stamp = true;
  }

  if (!flags.newly_created_index_ids.empty()) {
    std::unordered_set<uint32_t> new_iids(flags.newly_created_index_ids.begin(),
                                          flags.newly_created_index_ids.end());
    for (IndexCatalogEntry& idx : staged.indexes) {
      if (new_iids.contains(idx.index_id)) {
        idx.pending_commit_ts_stamp = true;
      }
    }
  }
  if (!flags.newly_added_check_names.empty()) {
    std::unordered_set<std::string> new_chks(
        flags.newly_added_check_names.begin(),
        flags.newly_added_check_names.end());
    for (CheckConstraintDef& chk : staged.check_constraints) {
      if (new_chks.contains(chk.name)) {
        chk.pending_commit_ts_stamp = true;
      }
    }
  }
  if (!flags.newly_added_fk_ids.empty()) {
    std::unordered_set<uint32_t> new_fks(flags.newly_added_fk_ids.begin(),
                                         flags.newly_added_fk_ids.end());
    for (ForeignKeyConstraintDef& fk : staged.foreign_keys) {
      if (new_fks.contains(fk.fk_id)) {
        fk.pending_commit_ts_stamp = true;
      }
    }
  }
  if (!flags.newly_set_not_null_col_ids.empty()) {
    std::unordered_set<uint32_t> set_nn(
        flags.newly_set_not_null_col_ids.begin(),
        flags.newly_set_not_null_col_ids.end());
    for (ColumnDef& col : staged.columns) {
      if (set_nn.contains(col.col_id)) {
        col.pending_not_null_commit_ts_stamp = true;
      }
    }
  }
  if (!flags.dropped_not_null_col_ids.empty()) {
    std::unordered_set<uint32_t> drop_nn(flags.dropped_not_null_col_ids.begin(),
                                         flags.dropped_not_null_col_ids.end());
    for (ColumnDef& col : staged.columns) {
      if (drop_nn.contains(col.col_id)) {
        col.pending_not_null_commit_ts_stamp = false;
      }
    }
  }

  auto tbl_pb = catalog_detail::SerializeTableProto(staged);
  if (!tbl_pb.ok()) {
    return tbl_pb.status();
  }

  // Compute deferred drop ranges for any replaced/dropped committed indexes
  // and dropped toast-eligible columns under the committed physical
  // `storage_id`.
  std::vector<std::pair<std::string, std::string>> deferred_ranges;
  uint32_t committed_sid = 0;
  if (!flags.replaced_or_dropped_index_ids.empty() ||
      !flags.dropped_blob_col_ids.empty()) {
    std::unordered_set<uint32_t> committed_iids;
    bool has_committed_table = false;
    if (const auto cit = committed->tables_by_id.find(tid);
        cit != committed->tables_by_id.end() && cit->second != nullptr) {
      has_committed_table = true;
      committed_sid = cit->second->effective_storage_id();
      for (const IndexCatalogEntry& cidx : cit->second->indexes) {
        committed_iids.insert(cidx.index_id);
      }
    }
    for (uint32_t old_iid : flags.replaced_or_dropped_index_ids) {
      if (committed_iids.contains(old_iid)) {
        const std::string idx_prefix =
            KeyCodec::EncodeIndexPrefix(committed_sid, old_iid);
        auto upper = catalog_detail::ComputePrefixUpper(
            idx_prefix, "CatalogStore::StageTableMutationInTxn");
        if (!upper.ok()) {
          return upper.status();
        }
        deferred_ranges.emplace_back(idx_prefix, std::move(upper).value());
      }
    }
    if (has_committed_table && !flags.dropped_blob_col_ids.empty()) {
      for (uint32_t dropped_col_id : flags.dropped_blob_col_ids) {
        const std::string blob_col_prefix =
            KeyCodec::EncodeBlobColumnPrefix(committed_sid, dropped_col_id);
        auto upper = catalog_detail::ComputePrefixUpper(
            blob_col_prefix, "CatalogStore::StageTableMutationInTxn");
        if (!upper.ok()) {
          return upper.status();
        }
        deferred_ranges.emplace_back(blob_col_prefix, std::move(upper).value());
      }
    }
  }

  if (Status st = txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(tid),
                                    std::move(tbl_pb).value());
      !st.ok()) {
    return st;
  }

  const uint32_t cur_sid = cur->effective_storage_id();
  const uint32_t upd_sid = updated->effective_storage_id();
  for (uint32_t old_iid : flags.replaced_or_dropped_index_ids) {
    txn->ddl_journal().RecordDroppedIndexDataPrefix(cur_sid, old_iid);
    if (upd_sid != cur_sid) {
      txn->ddl_journal().RecordDroppedIndexDataPrefix(upd_sid, old_iid);
    }
    if (committed_sid != 0 && committed_sid != cur_sid &&
        committed_sid != upd_sid) {
      txn->ddl_journal().RecordDroppedIndexDataPrefix(committed_sid, old_iid);
    }
  }
  for (uint32_t dropped_col_id : flags.dropped_blob_col_ids) {
    txn->ddl_journal().RecordDroppedBlobColumnPrefix(cur_sid, dropped_col_id);
    if (upd_sid != cur_sid) {
      txn->ddl_journal().RecordDroppedBlobColumnPrefix(upd_sid, dropped_col_id);
    }
    if (committed_sid != 0 && committed_sid != cur_sid &&
        committed_sid != upd_sid) {
      txn->ddl_journal().RecordDroppedBlobColumnPrefix(committed_sid,
                                                       dropped_col_id);
    }
  }
  std::vector<RetiredSidecarArtifact> retired_sidecars;
  std::array<bool, kSidecarKindCount> had_retired_sidecar_artifacts{};
  for (const RetiredSidecarArtifact& artifact : flags.retired_sidecars) {
    if (artifact.artifact_id == 0) {
      continue;
    }
    retired_sidecars.push_back(artifact);
    had_retired_sidecar_artifacts[static_cast<size_t>(artifact.kind)] = true;
  }
  if (!deferred_ranges.empty() || !retired_sidecars.empty()) {
    txn->ddl_journal().RecordDeferredDrop(std::move(deferred_ranges),
                                          /*dropped_committed_table_id=*/0,
                                          std::move(retired_sidecars));
  }
  if (flags.clear_stats || flags.row_layout_rewritten) {
    txn->ddl_journal().RecordTableWriteEffect(tid, flags.clear_stats,
                                              flags.row_layout_rewritten);
  }

  // Classify this mutation so commit-time epoch bumping separates:
  //   - `storage_gen_only` (`APPEND_ONLY` `S_stage` flush swap): bumps ONLY
  //     `storage_gen_epoch` (never `schema_epoch`, zero spurious `40001`).
  //   - `replica_only`: bumps ONLY `replica_epoch`.
  //   - Schema-level DDL: bumps `schema_epoch` (plus `replica_epoch` when
  //     replica metadata also changed).
  if (flags.storage_gen_only) {
    txn->ddl_journal().RecordTableEpochMutation(
        tid, /*schema_mutated=*/false, /*replica_mutated=*/false,
        /*topology_mutated=*/false, /*storage_gen_mutated=*/true);
  } else {
    const bool replica_changed =
        (cur->columnar_replica != updated->columnar_replica);
    txn->ddl_journal().RecordTableEpochMutation(
        tid, /*schema_mutated=*/!flags.replica_only,
        /*replica_mutated=*/flags.replica_only || replica_changed);
  }

  // Logical partitioned parents hold ZERO physical rows, `cf_index` keys,
  // secondary sidecar artifacts, or columnar replicas (template metadata only).
  // Never emit `SidecarDdlOp`s for a partitioned parent.
  if (updated->IsPartitionedParent()) {
    return Status::Ok();
  }

  // Track per-sidecar-kind whether surviving secondary indexes kept their
  // existing `sidecar_artifact_id`s (O(1) instant DDL, which MUST keep
  // `ChangeStream` capture enabled for same-txn DML) or rotated all artifacts
  // (full-table rewrite, which rebuilds fresh artifacts from the committed
  // snapshot post-commit).
  std::array<ankerl::unordered_dense::map<uint32_t, uint64_t>,
             kSidecarKindCount>
      old_sidecar_artifacts;
  for (const IndexCatalogEntry& old_idx : cur->indexes) {
    const std::optional<SidecarKind> kind = old_idx.SidecarKindOpt();
    if (kind.has_value()) {
      old_sidecar_artifacts[static_cast<size_t>(*kind)].emplace(
          old_idx.index_id, old_idx.sidecar_artifact_id);
    }
  }

  std::array<bool, kSidecarKindCount> touches_sidecar =
      had_retired_sidecar_artifacts;
  std::array<bool, kSidecarKindCount> preserves_sidecar{};
  std::array<bool, kSidecarKindCount> rotates_sidecar{};
  for (const IndexCatalogEntry& idx : updated->indexes) {
    const std::optional<SidecarKind> kind = idx.SidecarKindOpt();
    if (!kind.has_value()) {
      continue;
    }
    const size_t kidx = static_cast<size_t>(*kind);
    touches_sidecar[kidx] = true;
    const auto& old_map = old_sidecar_artifacts[kidx];
    const auto it = old_map.find(idx.index_id);
    if (it != old_map.end() && it->second == idx.sidecar_artifact_id) {
      preserves_sidecar[kidx] = true;
    } else if (it != old_map.end()) {
      rotates_sidecar[kidx] = true;
    }
  }

  // Full-table rewrites allocate brand-new `index_id`s and retire all prior
  // artifact IDs (`had_retired_sidecar_artifacts[k] = true`,
  // `preserves_sidecar[k] = false`), so treat either explicit in-place
  // rotation or full retirement without any surviving preserved index as
  // `rotates_all = true`.
  for (SidecarKind kind : kSecondaryIndexSidecarKinds) {
    const size_t kidx = static_cast<size_t>(kind);
    if (!touches_sidecar[kidx]) {
      continue;
    }
    txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
        .kind = kind,
        .action = SidecarDdlAction::ACTIVATE_OR_REFRESH,
        .table_id = tid,
        .preserves_existing = preserves_sidecar[kidx],
        .rotates_all =
            (rotates_sidecar[kidx] || had_retired_sidecar_artifacts[kidx]) &&
            !preserves_sidecar[kidx],
    });
  }

  const uint64_t old_replica_id = cur->columnar_replica.has_value()
                                      ? cur->columnar_replica->replica_id
                                      : 0u;
  const uint64_t new_replica_id = updated->columnar_replica.has_value()
                                      ? updated->columnar_replica->replica_id
                                      : 0u;
  if (old_replica_id != new_replica_id) {
    txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
        .kind = SidecarKind::COLUMNAR_REPLICA,
        .action = (new_replica_id == 0)
                      ? SidecarDdlAction::DISABLE_OR_DROP_REPLICA
                      : SidecarDdlAction::ACTIVATE_OR_REFRESH,
        .table_id = tid,
        .new_artifact_id = new_replica_id,
        .old_artifact_id = old_replica_id,
        .prebuilt_already_activated = flags.prebuilt_columnar_replica_activated,
    });
  } else if (new_replica_id != 0 &&
             (flags.clear_stats || flags.row_layout_rewritten)) {
    // Metadata-only DDL (e.g., O(1) `ADD/DROP COLUMN`) preserves the live
    // replica without rotating `replica_id`, but records a table write effect
    // at `commit_ts`. Record a preserve op (`new == old`) so commit keeps
    // `ChangeStream` capture enabled for any same-txn DML and advances
    // `visible_ts` past `commit_ts` after `ReleaseOrHandoffLeader()`.
    txn->ddl_journal().RecordSidecarOp(SidecarDdlOp{
        .kind = SidecarKind::COLUMNAR_REPLICA,
        .action = SidecarDdlAction::ACTIVATE_OR_REFRESH,
        .table_id = tid,
        .new_artifact_id = new_replica_id,
        .old_artifact_id = old_replica_id,
        .prebuilt_already_activated = false,
    });
  }

  return Status::Ok();
}

}  // namespace rocksql
