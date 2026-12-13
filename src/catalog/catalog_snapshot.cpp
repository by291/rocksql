// =============================================================================
// catalog/catalog_snapshot.cpp — Immutable CatalogSnapshot & Delta Decoding
// =============================================================================
//
// Implements:
//   - Shared `catalog_detail` `cf_meta` decoding and commit-timestamp stamping
//     helpers (`ApplyDecodedMetaEntry`, `DecodeMetaWriteToDelta`).
//   - `CatalogSnapshot` derived index construction (`RebuildDerivedIndexes`),
//     namespace collision checks, and incremental `ObjectDelta` application.
// =============================================================================

#include "catalog/catalog_store.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_store_internal.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

// Stamps any transient `pending_*_commit_ts_stamp` booleans on `table` to
// `effective_commit_ts` and clears all transient flags before disk persistence.
void StampTablePendingCommitTs(TableCatalogEntry* table,
                               uint64_t effective_commit_ts) noexcept {
  if (table->pending_min_compatible_read_ts_stamp) {
    table->min_compatible_read_ts = effective_commit_ts;
    table->pending_min_compatible_read_ts_stamp = false;
  }
  for (ColumnDef& col : table->columns) {
    if (col.pending_not_null_commit_ts_stamp) {
      col.not_null_commit_ts = effective_commit_ts;
      col.pending_not_null_commit_ts_stamp = false;
    }
  }
  for (IndexCatalogEntry& idx : table->indexes) {
    if (idx.pending_commit_ts_stamp) {
      idx.created_commit_ts = effective_commit_ts;
      idx.pending_commit_ts_stamp = false;
    }
  }
  for (CheckConstraintDef& chk : table->check_constraints) {
    if (chk.pending_commit_ts_stamp) {
      chk.created_commit_ts = effective_commit_ts;
      chk.pending_commit_ts_stamp = false;
    }
  }
  for (ForeignKeyConstraintDef& fk : table->foreign_keys) {
    if (fk.pending_commit_ts_stamp) {
      fk.created_commit_ts = effective_commit_ts;
      fk.pending_commit_ts_stamp = false;
    }
  }
  for (StorageGenerationEntry& gen : table->storage_history) {
    if (gen.pending_commit_ts_stamp) {
      gen.replaced_commit_ts = effective_commit_ts;
      gen.pending_commit_ts_stamp = false;
    }
  }
}

}  // namespace

namespace catalog_detail {

Status ApplyDecodedMetaEntry(CatalogSnapshot* target, char kind,
                             uint32_t obj_id, bool is_delete,
                             std::string_view raw_bytes,
                             uint64_t stamp_commit_ts,
                             std::string* restamped_bytes_out) {
  switch (kind) {
    case KeyCodec::kMetaTableKind: {
      if (is_delete) {
        target->tables_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec = catalog_detail::DeserializeTableProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      TableCatalogEntry entry = std::move(dec).value();
      if (stamp_commit_ts > 0) {
        StampTablePendingCommitTs(&entry, stamp_commit_ts);
        if (restamped_bytes_out != nullptr) {
          auto enc = catalog_detail::SerializeTableProto(entry);
          if (!enc.ok()) {
            return enc.status();
          }
          *restamped_bytes_out = std::move(enc).value();
        }
      }
      target->tables_by_id[obj_id] =
          std::make_shared<const TableCatalogEntry>(std::move(entry));
      return Status::Ok();
    }

    case KeyCodec::kMetaSchemaKind: {
      if (is_delete) {
        target->schemas_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec = catalog_detail::DeserializeSchemaProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      target->schemas_by_id[obj_id] = std::move(dec).value();
      return Status::Ok();
    }

    case KeyCodec::kMetaViewKind: {
      if (is_delete) {
        target->views_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec = catalog_detail::DeserializeViewProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      target->views_by_id[obj_id] =
          std::make_shared<const ViewCatalogEntry>(std::move(dec).value());
      return Status::Ok();
    }

    case KeyCodec::kMetaTypeKind: {
      if (is_delete) {
        target->types_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec =
          catalog_detail::DeserializeCompositeTypeProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      target->types_by_id[obj_id] =
          std::make_shared<const CompositeTypeEntry>(std::move(dec).value());
      return Status::Ok();
    }

    case KeyCodec::kMetaSequenceKind: {
      if (is_delete) {
        target->sequences_by_id.erase(obj_id);
        return Status::Ok();
      }
      auto dec = catalog_detail::DeserializeSequenceProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      target->sequences_by_id[obj_id] = std::move(dec).value();
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CatalogStore: unrecognized cf_meta key kind byte");
  }
}

Status DecodeMetaWriteToDelta(char kind, uint32_t obj_id, bool is_delete,
                              std::string_view raw_bytes,
                              CatalogSnapshot::ObjectDelta* out_delta,
                              uint64_t stamp_commit_ts,
                              std::string* restamped_bytes_out) {
  CatalogSnapshot::ObjectDelta delta;
  delta.kind = kind;
  delta.obj_id = obj_id;
  delta.is_delete = is_delete;

  if (is_delete) {
    *out_delta = std::move(delta);
    return Status::Ok();
  }

  switch (kind) {
    case KeyCodec::kMetaTableKind: {
      auto dec = catalog_detail::DeserializeTableProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      TableCatalogEntry entry = std::move(dec).value();
      if (stamp_commit_ts > 0) {
        StampTablePendingCommitTs(&entry, stamp_commit_ts);
        if (restamped_bytes_out != nullptr) {
          auto enc = catalog_detail::SerializeTableProto(entry);
          if (!enc.ok()) {
            return enc.status();
          }
          *restamped_bytes_out = std::move(enc).value();
        }
      }
      delta.table = std::make_shared<const TableCatalogEntry>(std::move(entry));
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    case KeyCodec::kMetaSchemaKind: {
      auto dec = catalog_detail::DeserializeSchemaProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      delta.schema = std::move(dec).value();
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    case KeyCodec::kMetaViewKind: {
      auto dec = catalog_detail::DeserializeViewProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      delta.view =
          std::make_shared<const ViewCatalogEntry>(std::move(dec).value());
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    case KeyCodec::kMetaTypeKind: {
      auto dec =
          catalog_detail::DeserializeCompositeTypeProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      delta.type =
          std::make_shared<const CompositeTypeEntry>(std::move(dec).value());
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    case KeyCodec::kMetaSequenceKind: {
      auto dec = catalog_detail::DeserializeSequenceProto(raw_bytes, obj_id);
      if (!dec.ok()) {
        return dec.status();
      }
      delta.sequence = std::move(dec).value();
      *out_delta = std::move(delta);
      return Status::Ok();
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CatalogStore: unrecognized cf_meta key kind byte");
  }
}

}  // namespace catalog_detail

// =============================================================================
// CatalogSnapshot Derived Index Builder & Namespace Checks
// =============================================================================

Status CatalogSnapshot::RebuildDerivedIndexes() {
  table_id_by_name.clear();
  index_loc_by_name.clear();
  ext_stat_loc_by_name.clear();
  pk_table_id_by_name.clear();
  schema_id_by_name.clear();
  view_id_by_name.clear();
  type_id_by_name.clear();
  seq_id_by_name.clear();
  referencing_fks_by_target_id.clear();

  // 1. Schemas.
  for (const auto& [sid, sch] : schemas_by_id) {
    if (!schema_id_by_name.emplace(sch.schema_name, sid).second) {
      return Status::Error(SqlState::DUPLICATE_SCHEMA,
                           "schema \"" + sch.schema_name + "\" already exists");
    }
  }

  // Track shared schema relation namespace `(schema, name)` across tables,
  // views, sequences, composite types, secondary indexes, and PK index names.
  SchemaObjMap<uint8_t> relation_ns;
  auto claim_rel_name = [&](const std::string& sch, const std::string& name,
                            SqlState dup_state) -> Status {
    if (!relation_ns.emplace(CatalogSchemaObjectKey{sch, name}, 1u).second) {
      return Status::Error(dup_state,
                           "relation \"" + name + "\" already exists");
    }
    return Status::Ok();
  };

  // 2. Tables, indexes, PK names, extended stats, and reverse FK index.
  for (const auto& [tid, tbl] : tables_by_id) {
    if (!tbl) {
      continue;
    }
    if (Status st = claim_rel_name(tbl->schema_name, tbl->table_name,
                                   SqlState::DUPLICATE_TABLE);
        !st.ok()) {
      return st;
    }
    table_id_by_name.emplace(
        CatalogSchemaObjectKey{tbl->schema_name, tbl->table_name}, tid);

    const std::string pk_name = tbl->EffectivePkName();
    if (!pk_name.empty()) {
      if (Status st = claim_rel_name(tbl->schema_name, pk_name,
                                     SqlState::DUPLICATE_TABLE);
          !st.ok()) {
        return st;
      }
      pk_table_id_by_name.emplace(
          CatalogSchemaObjectKey{tbl->schema_name, pk_name}, tid);
    }

    for (const IndexCatalogEntry& idx : tbl->indexes) {
      if (Status st = claim_rel_name(idx.schema_name, idx.index_name,
                                     SqlState::DUPLICATE_OBJECT);
          !st.ok()) {
        return st;
      }
      index_loc_by_name.emplace(
          CatalogSchemaObjectKey{idx.schema_name, idx.index_name},
          IndexLocation{tid, idx.index_id});
    }

    for (const ExtendedStatDef& ext : tbl->extended_stats) {
      if (!ext_stat_loc_by_name
               .emplace(CatalogSchemaObjectKey{ext.schema_name, ext.stat_name},
                        ExtStatLocation{tid, ext.stat_id})
               .second) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "statistics object \"" + ext.stat_name + "\" already exists");
      }
    }

    for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
      referencing_fks_by_target_id[fk.ref_table_id].push_back(
          ReverseFkEntry{tid, fk});
    }
  }

  for (auto& [parent_tid, vec] : referencing_fks_by_target_id) {
    (void)parent_tid;
    std::sort(vec.begin(), vec.end(),
              [](const ReverseFkEntry& a, const ReverseFkEntry& b) {
                if (a.child_table_id != b.child_table_id) {
                  return a.child_table_id < b.child_table_id;
                }
                return a.fk.fk_id < b.fk.fk_id;
              });
  }

  // 3. Views.
  for (const auto& [vid, view] : views_by_id) {
    if (!view) {
      continue;
    }
    if (Status st = claim_rel_name(view->schema_name, view->view_name,
                                   SqlState::DUPLICATE_TABLE);
        !st.ok()) {
      return st;
    }
    view_id_by_name.emplace(
        CatalogSchemaObjectKey{view->schema_name, view->view_name}, vid);
  }

  // 4. Sequences.
  for (const auto& [sid, seq] : sequences_by_id) {
    if (Status st = claim_rel_name(seq.schema_name, seq.seq_name,
                                   SqlState::DUPLICATE_TABLE);
        !st.ok()) {
      return st;
    }
    seq_id_by_name.emplace(
        CatalogSchemaObjectKey{seq.schema_name, seq.seq_name}, sid);
  }

  // 5. Composite Types.
  for (const auto& [typid, ct] : types_by_id) {
    if (!ct) {
      continue;
    }
    if (Status st = claim_rel_name(ct->schema_name, ct->type_name,
                                   SqlState::DUPLICATE_OBJECT);
        !st.ok()) {
      return st;
    }
    type_id_by_name.emplace(
        CatalogSchemaObjectKey{ct->schema_name, ct->type_name}, typid);
  }

  return Status::Ok();
}

bool CatalogSnapshot::RelationNameExists(std::string_view norm_schema,
                                         std::string_view name) const noexcept {
  const CatalogSchemaObjectView key{norm_schema, name};
  return table_id_by_name.contains(key) || view_id_by_name.contains(key) ||
         seq_id_by_name.contains(key) || type_id_by_name.contains(key) ||
         index_loc_by_name.contains(key) || pk_table_id_by_name.contains(key);
}

void CatalogSnapshot::RemoveTableFromDerivedIndexes(
    uint32_t table_id, const TableCatalogEntry& old_tbl) {
  table_id_by_name.erase(
      CatalogSchemaObjectView{old_tbl.schema_name, old_tbl.table_name});

  const std::string old_pk_name = old_tbl.EffectivePkName();
  if (!old_pk_name.empty()) {
    pk_table_id_by_name.erase(
        CatalogSchemaObjectView{old_tbl.schema_name, old_pk_name});
  }

  for (const IndexCatalogEntry& idx : old_tbl.indexes) {
    index_loc_by_name.erase(
        CatalogSchemaObjectView{idx.schema_name, idx.index_name});
  }

  for (const ExtendedStatDef& ext : old_tbl.extended_stats) {
    ext_stat_loc_by_name.erase(
        CatalogSchemaObjectView{ext.schema_name, ext.stat_name});
  }

  for (const ForeignKeyConstraintDef& fk : old_tbl.foreign_keys) {
    const auto pit = referencing_fks_by_target_id.find(fk.ref_table_id);
    if (pit == referencing_fks_by_target_id.end()) {
      continue;
    }
    auto& vec = pit->second;
    std::erase_if(vec, [table_id](const ReverseFkEntry& entry) noexcept {
      return entry.child_table_id == table_id;
    });
    if (vec.empty()) {
      referencing_fks_by_target_id.erase(pit);
    }
  }
}

void CatalogSnapshot::RemoveObjectFromDerivedIndexes(char kind,
                                                     uint32_t obj_id) {
  switch (kind) {
    case KeyCodec::kMetaTableKind: {
      if (const auto it = tables_by_id.find(obj_id);
          it != tables_by_id.end() && it->second != nullptr) {
        RemoveTableFromDerivedIndexes(obj_id, *it->second);
      }
      break;
    }
    case KeyCodec::kMetaSchemaKind: {
      if (const auto it = schemas_by_id.find(obj_id);
          it != schemas_by_id.end()) {
        schema_id_by_name.erase(it->second.schema_name);
      }
      break;
    }
    case KeyCodec::kMetaViewKind: {
      if (const auto it = views_by_id.find(obj_id);
          it != views_by_id.end() && it->second != nullptr) {
        view_id_by_name.erase(CatalogSchemaObjectView{it->second->schema_name,
                                                      it->second->view_name});
      }
      break;
    }
    case KeyCodec::kMetaTypeKind: {
      if (const auto it = types_by_id.find(obj_id);
          it != types_by_id.end() && it->second != nullptr) {
        type_id_by_name.erase(CatalogSchemaObjectView{it->second->schema_name,
                                                      it->second->type_name});
      }
      break;
    }
    case KeyCodec::kMetaSequenceKind: {
      if (const auto it = sequences_by_id.find(obj_id);
          it != sequences_by_id.end()) {
        seq_id_by_name.erase(CatalogSchemaObjectView{it->second.schema_name,
                                                     it->second.seq_name});
      }
      break;
    }
    default:
      break;
  }
}

Status CatalogSnapshot::InsertObjectIntoDerivedIndexes(
    const ObjectDelta& delta) {
  if (delta.is_delete) {
    return Status::Ok();
  }

  switch (delta.kind) {
    case KeyCodec::kMetaSchemaKind: {
      if (!delta.schema.has_value()) {
        return Status::Ok();
      }
      if (!schema_id_by_name.emplace(delta.schema->schema_name, delta.obj_id)
               .second) {
        return Status::Error(
            SqlState::DUPLICATE_SCHEMA,
            "schema \"" + delta.schema->schema_name + "\" already exists");
      }
      return Status::Ok();
    }

    case KeyCodec::kMetaTableKind: {
      if (delta.table == nullptr) {
        return Status::Ok();
      }
      const TableCatalogEntry& tbl = *delta.table;
      if (RelationNameExists(tbl.schema_name, tbl.table_name)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + tbl.table_name + "\" already exists");
      }
      table_id_by_name.emplace(
          CatalogSchemaObjectKey{tbl.schema_name, tbl.table_name},
          delta.obj_id);

      const std::string pk_name = tbl.EffectivePkName();
      if (!pk_name.empty()) {
        if (RelationNameExists(tbl.schema_name, pk_name)) {
          return Status::Error(SqlState::DUPLICATE_TABLE,
                               "relation \"" + pk_name + "\" already exists");
        }
        pk_table_id_by_name.emplace(
            CatalogSchemaObjectKey{tbl.schema_name, pk_name}, delta.obj_id);
      }

      for (const IndexCatalogEntry& idx : tbl.indexes) {
        if (RelationNameExists(idx.schema_name, idx.index_name)) {
          return Status::Error(
              SqlState::DUPLICATE_OBJECT,
              "relation \"" + idx.index_name + "\" already exists");
        }
        index_loc_by_name.emplace(
            CatalogSchemaObjectKey{idx.schema_name, idx.index_name},
            IndexLocation{delta.obj_id, idx.index_id});
      }

      for (const ExtendedStatDef& ext : tbl.extended_stats) {
        if (!ext_stat_loc_by_name
                 .emplace(
                     CatalogSchemaObjectKey{ext.schema_name, ext.stat_name},
                     ExtStatLocation{delta.obj_id, ext.stat_id})
                 .second) {
          return Status::Error(
              SqlState::DUPLICATE_OBJECT,
              "statistics object \"" + ext.stat_name + "\" already exists");
        }
      }

      for (const ForeignKeyConstraintDef& fk : tbl.foreign_keys) {
        auto& vec = referencing_fks_by_target_id[fk.ref_table_id];
        ReverseFkEntry entry{delta.obj_id, fk};
        auto pos = std::lower_bound(
            vec.begin(), vec.end(), entry,
            [](const ReverseFkEntry& a, const ReverseFkEntry& b) noexcept {
              if (a.child_table_id != b.child_table_id) {
                return a.child_table_id < b.child_table_id;
              }
              return a.fk.fk_id < b.fk.fk_id;
            });
        vec.insert(pos, std::move(entry));
      }
      return Status::Ok();
    }

    case KeyCodec::kMetaViewKind: {
      if (delta.view == nullptr) {
        return Status::Ok();
      }
      const ViewCatalogEntry& view = *delta.view;
      if (RelationNameExists(view.schema_name, view.view_name)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + view.view_name + "\" already exists");
      }
      view_id_by_name.emplace(
          CatalogSchemaObjectKey{view.schema_name, view.view_name},
          delta.obj_id);
      return Status::Ok();
    }

    case KeyCodec::kMetaSequenceKind: {
      if (!delta.sequence.has_value()) {
        return Status::Ok();
      }
      const SequenceCatalogEntry& seq = *delta.sequence;
      if (RelationNameExists(seq.schema_name, seq.seq_name)) {
        return Status::Error(
            SqlState::DUPLICATE_TABLE,
            "relation \"" + seq.seq_name + "\" already exists");
      }
      seq_id_by_name.emplace(
          CatalogSchemaObjectKey{seq.schema_name, seq.seq_name}, delta.obj_id);
      return Status::Ok();
    }

    case KeyCodec::kMetaTypeKind: {
      if (delta.type == nullptr) {
        return Status::Ok();
      }
      const CompositeTypeEntry& ct = *delta.type;
      if (RelationNameExists(ct.schema_name, ct.type_name)) {
        return Status::Error(
            SqlState::DUPLICATE_OBJECT,
            "relation \"" + ct.type_name + "\" already exists");
      }
      type_id_by_name.emplace(
          CatalogSchemaObjectKey{ct.schema_name, ct.type_name}, delta.obj_id);
      return Status::Ok();
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "CatalogSnapshot: unrecognized cf_meta key kind byte");
  }
}

Status CatalogSnapshot::ApplyIncrementalMetaDelta(
    std::span<const ObjectDelta> deltas) {
  if (deltas.empty()) {
    return Status::Ok();
  }

  // Phase 1: Remove old derived-index entries for every mutated/deleted object
  // in `deltas` and update primary ID maps first so multi-object renames,
  // swaps, and drop-recreate pairs within one transaction never trigger false
  // self-collisions regardless of object-ID ordering.
  for (const ObjectDelta& delta : deltas) {
    RemoveObjectFromDerivedIndexes(delta.kind, delta.obj_id);

    switch (delta.kind) {
      case KeyCodec::kMetaTableKind:
        if (delta.is_delete) {
          tables_by_id.erase(delta.obj_id);
        } else {
          tables_by_id[delta.obj_id] = delta.table;
        }
        break;

      case KeyCodec::kMetaSchemaKind:
        if (delta.is_delete) {
          schemas_by_id.erase(delta.obj_id);
        } else if (delta.schema.has_value()) {
          schemas_by_id[delta.obj_id] = *delta.schema;
        }
        break;

      case KeyCodec::kMetaViewKind:
        if (delta.is_delete) {
          views_by_id.erase(delta.obj_id);
        } else {
          views_by_id[delta.obj_id] = delta.view;
        }
        break;

      case KeyCodec::kMetaTypeKind:
        if (delta.is_delete) {
          types_by_id.erase(delta.obj_id);
        } else {
          types_by_id[delta.obj_id] = delta.type;
        }
        break;

      case KeyCodec::kMetaSequenceKind:
        if (delta.is_delete) {
          sequences_by_id.erase(delta.obj_id);
        } else if (delta.sequence.has_value()) {
          sequences_by_id[delta.obj_id] = *delta.sequence;
        }
        break;

      default:
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "CatalogSnapshot::ApplyIncrementalMetaDelta unrecognized kind");
    }
  }

  // Phase 2: Validate cross-namespace uniqueness and insert derived-index
  // entries strictly for surviving upserted objects.
  for (const ObjectDelta& delta : deltas) {
    if (Status st = InsertObjectIntoDerivedIndexes(delta); !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

Status CatalogSnapshot::ApplyObjectDelta(const ObjectDelta& delta) {
  const std::span<const ObjectDelta> single(&delta, 1);
  return ApplyIncrementalMetaDelta(single);
}

}  // namespace rocksql
