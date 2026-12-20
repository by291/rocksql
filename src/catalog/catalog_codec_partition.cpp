// =============================================================================
// catalog/catalog_codec_partition.cpp — Partitioning & 3-Mode Storage Codec
// =============================================================================
//
// Isolated sibling translation unit of `catalog_codec.cpp` handling Protobuf
// serialization, deserialization, and structural validation for:
//   - `ColumnarReplicaSpecPb` tags 6..8 (`order_by_col_ids`, `order_by_desc`,
//     `hot_replica`)
//   - `TableCatalogEntryPb` tags 23..31 (`is_partitioned`, `parent_table_id`,
//     `partition_spec`, `partition_bound`, `partition_policy`,
//     `columnar_mode`, `storage_tier`, `pax_ledger_artifact_id`,
//     `auto_created_partition`)
//   - Legacy upgrade normalization (`columnar_mode == NONE` +
//     `has_columnar_replica()` -> `ColumnarStorageMode::REPLICA`)
//
// Layer Boundary Invariant:
//   Allowlisted alongside `catalog_codec.cpp` in Rule 2g (`PROTOBUF_CPP_ALLOWLIST`)
//   so `.pb.h` never escapes `src/catalog/` and `catalog_codec.cpp` stays lean.
// =============================================================================

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_codec_internal.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "catalog/proto/catalog.pb.h"

namespace rocksql::catalog_detail {
namespace {

namespace pb = ::rocksql::catalog::pb;

// Serializes one `PartitionBoundDatum` (canonical MemComparable bytes plus
// optional self-contained typed `Value` + `LogicalType`) into `out`.
void WriteBoundDatumPb(const PartitionBoundDatum& datum,
                       pb::PartitionBoundDatumPb* out) {
  out->set_kind(static_cast<pb::PartitionBoundKindPb>(datum.kind));

  if (datum.kind == PartitionBoundKind::VALUE) {
    out->set_encoded_asc_key(datum.encoded_asc_key);

    if (datum.typed_value.has_value()) {
      WriteStatValuePbShared(*datum.typed_value, out->mutable_typed_value());
      WriteLogicalTypePbShared(datum.typed_value->Type(),
                               out->mutable_value_type());
    }
  }
}

// Deserializes and validates one `PartitionBoundDatumPb`.
Result<PartitionBoundDatum> ReadBoundDatumPb(
    const pb::PartitionBoundDatumPb& in, std::string_view context) {
  if (!pb::PartitionBoundKindPb_IsValid(in.kind())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: invalid PartitionBoundKind in " + std::string(context));
  }

  PartitionBoundDatum datum;
  datum.kind = static_cast<PartitionBoundKind>(in.kind());

  if (datum.kind == PartitionBoundKind::VALUE) {
    if (in.encoded_asc_key().empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: empty encoded_asc_key for VALUE bound in " +
              std::string(context));
    }

    datum.encoded_asc_key = in.encoded_asc_key();

    if (in.has_typed_value() && in.has_value_type()) {
      auto type_res = ReadLogicalTypePbShared(in.value_type());
      if (!type_res.ok()) {
        return type_res.status();
      }

      auto val_res = ReadStatValuePbWithType(
          in.typed_value(), type_res.value(), context, /*allow_null=*/false);
      if (!val_res.ok()) {
        return val_res.status();
      }

      datum.typed_value = std::move(val_res).value();
    }
  }

  return datum;
}

// Serializes a `PartitionIntervalValue` into `out`.
void WriteIntervalValuePb(const PartitionIntervalValue& val,
                          pb::PartitionIntervalValuePb* out) {
  out->set_is_set(val.is_set);
  if (!val.is_set) {
    return;
  }

  out->set_is_time_interval(val.is_time_interval);
  if (val.is_time_interval) {
    out->set_months(val.time_interval.months);
    out->set_days(val.time_interval.days);
    out->set_usecs(val.time_interval.usecs);
  } else {
    out->set_int64_step(val.int64_step);
  }
}

// Deserializes a `PartitionIntervalValuePb` into a `PartitionIntervalValue`.
PartitionIntervalValue ReadIntervalValuePb(
    const pb::PartitionIntervalValuePb& in) {
  PartitionIntervalValue val;
  val.is_set = in.is_set();
  if (!val.is_set) {
    return val;
  }

  val.is_time_interval = in.is_time_interval();
  if (val.is_time_interval) {
    val.time_interval = PgInterval{in.months(), in.days(), in.usecs()};
  } else {
    val.int64_step = in.int64_step();
  }

  return val;
}

}  // namespace

// =============================================================================
// Public Split Codec Entrypoints (Private to catalog_codec.cpp)
// =============================================================================

Status WritePartitionMetadataToPb(const TableCatalogEntry& entry,
                                  pb::TableCatalogEntryPb* doc) {
  // 1. Extended `ColumnarReplicaSpecPb` fields (tags 6..8).
  if (entry.columnar_replica.has_value()) {
    const ColumnarReplicaSpec& spec = *entry.columnar_replica;
    if (spec.order_by_col_ids.size() != spec.order_by_desc.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: mismatched columnar order_by_col_ids / order_by_desc "
          "lengths");
    }

    pb::ColumnarReplicaSpecPb* r_pb = doc->mutable_columnar_replica();
    for (uint32_t cid : spec.order_by_col_ids) {
      r_pb->add_order_by_col_ids(cid);
    }
    for (bool desc : spec.order_by_desc) {
      r_pb->add_order_by_desc(desc);
    }
    if (spec.hot_replica) {
      r_pb->set_hot_replica(true);
    }
  }

  // 2. Partition topology & storage mode invariants (tags 23..31).
  if (entry.is_partitioned && entry.parent_table_id != 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: multi-level subpartitioned table is not supported in Stage "
        "1A");
  }

  if (entry.is_partitioned) {
    doc->set_is_partitioned(true);
  }
  if (entry.parent_table_id != 0) {
    doc->set_parent_table_id(entry.parent_table_id);
  }

  if (entry.partition_spec.has_value()) {
    const PartitionSpec& ps = *entry.partition_spec;
    if (ps.strategy == PartitionStrategy::NONE || ps.key_col_ids.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid PartitionSpec (empty strategy or key_col_ids)");
    }

    pb::PartitionSpecPb* ps_pb = doc->mutable_partition_spec();
    ps_pb->set_strategy(static_cast<pb::PartitionStrategyPb>(ps.strategy));
    for (uint32_t cid : ps.key_col_ids) {
      ps_pb->add_key_col_ids(cid);
    }
  }

  if (entry.partition_bound.has_value()) {
    const PartitionBoundSpec& pb_spec = *entry.partition_bound;
    pb::PartitionBoundSpecPb* b_pb = doc->mutable_partition_bound();
    b_pb->set_is_default(pb_spec.is_default);

    for (const PartitionBoundDatum& d : pb_spec.range_lower) {
      WriteBoundDatumPb(d, b_pb->add_range_lower());
    }
    for (const PartitionBoundDatum& d : pb_spec.range_upper) {
      WriteBoundDatumPb(d, b_pb->add_range_upper());
    }
    for (const PartitionBoundDatum& d : pb_spec.list_values) {
      WriteBoundDatumPb(d, b_pb->add_list_values());
    }
    if (pb_spec.list_has_null) {
      b_pb->set_list_has_null(true);
    }
    if (pb_spec.hash_modulus != 0) {
      b_pb->set_hash_modulus(pb_spec.hash_modulus);
      b_pb->set_hash_remainder(pb_spec.hash_remainder);
    }
  }

  if (entry.partition_policy.has_value()) {
    const PartitionLifecyclePolicy& pol = *entry.partition_policy;
    pb::PartitionLifecyclePolicyPb* p_pb = doc->mutable_partition_policy();

    if (pol.partition_interval.is_set) {
      WriteIntervalValuePb(pol.partition_interval,
                           p_pb->mutable_partition_interval());
    }
    if (pol.retention.is_set) {
      WriteIntervalValuePb(pol.retention, p_pb->mutable_retention());
    }
    if (pol.tier_after.is_set) {
      WriteIntervalValuePb(pol.tier_after, p_pb->mutable_tier_after());
    }
    p_pb->set_auto_create_lookahead(pol.auto_create_lookahead);
  }

  if (entry.columnar_mode != ColumnarStorageMode::NONE) {
    doc->set_columnar_mode(
        static_cast<pb::ColumnarStorageModePb>(entry.columnar_mode));
  }
  if (entry.storage_tier != PartitionStorageTier::HOT) {
    doc->set_storage_tier(
        static_cast<pb::PartitionStorageTierPb>(entry.storage_tier));
  }
  if (entry.pax_ledger_artifact_id != 0) {
    doc->set_pax_ledger_artifact_id(entry.pax_ledger_artifact_id);
  }
  if (entry.auto_created_partition) {
    doc->set_auto_created_partition(true);
  }
  if (entry.is_internal_backing) {
    doc->set_is_internal_backing(true);
  }

  return Status::Ok();
}

Status ReadPartitionMetadataFromPb(const pb::TableCatalogEntryPb& doc,
                                   TableCatalogEntry* entry) {
  // 1. Extended `ColumnarReplicaSpecPb` fields (tags 6..8).
  if (doc.has_columnar_replica() && entry->columnar_replica.has_value()) {
    const pb::ColumnarReplicaSpecPb& r_pb = doc.columnar_replica();
    if (r_pb.order_by_col_ids_size() != r_pb.order_by_desc_size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: mismatched columnar order_by arrays in Protobuf metadata");
    }

    ColumnarReplicaSpec& spec = *entry->columnar_replica;
    spec.order_by_col_ids.reserve(
        static_cast<size_t>(r_pb.order_by_col_ids_size()));
    spec.order_by_desc.reserve(static_cast<size_t>(r_pb.order_by_desc_size()));

    for (uint32_t cid : r_pb.order_by_col_ids()) {
      if (!entry->FindColumnIndexById(cid).has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: columnar order_by references unknown col_id");
      }
      spec.order_by_col_ids.push_back(cid);
    }
    for (bool desc : r_pb.order_by_desc()) {
      spec.order_by_desc.push_back(desc);
    }
    spec.hot_replica = r_pb.hot_replica();
  }

  // 2. Validate enums for storage mode & tier.
  if (!pb::ColumnarStorageModePb_IsValid(doc.columnar_mode())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: unknown columnar_mode enum in Protobuf table metadata");
  }
  if (!pb::PartitionStorageTierPb_IsValid(doc.storage_tier())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: unknown storage_tier enum in Protobuf table metadata");
  }

  entry->is_partitioned = doc.is_partitioned();
  entry->parent_table_id = doc.parent_table_id();
  entry->columnar_mode = static_cast<ColumnarStorageMode>(doc.columnar_mode());
  entry->storage_tier = static_cast<PartitionStorageTier>(doc.storage_tier());
  entry->pax_ledger_artifact_id = doc.pax_ledger_artifact_id();
  entry->auto_created_partition = doc.auto_created_partition();
  entry->is_internal_backing = doc.is_internal_backing();

  // Backward-compatibility normalization: pre-Stage-1A tables persisted
  // `columnar_replica` with proto3 default `columnar_mode == NONE`.
  if (entry->columnar_mode == ColumnarStorageMode::NONE &&
      entry->columnar_replica.has_value()) {
    entry->columnar_mode = ColumnarStorageMode::REPLICA;
  }

  // 3. Partition strategy & key columns (required on partitioned parents).
  if (doc.has_partition_spec()) {
    const pb::PartitionSpecPb& ps_pb = doc.partition_spec();
    if (!pb::PartitionStrategyPb_IsValid(ps_pb.strategy()) ||
        ps_pb.strategy() == pb::PARTITION_STRATEGY_NONE ||
        ps_pb.key_col_ids_size() == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed partition_spec in Protobuf table metadata");
    }

    PartitionSpec ps;
    ps.strategy = static_cast<PartitionStrategy>(ps_pb.strategy());
    ps.key_col_ids.reserve(static_cast<size_t>(ps_pb.key_col_ids_size()));

    for (uint32_t cid : ps_pb.key_col_ids()) {
      if (!entry->FindColumnIndexById(cid).has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: partition_spec references unknown col_id");
      }
      ps.key_col_ids.push_back(cid);
    }

    entry->partition_spec = std::move(ps);
  }

  if (entry->is_partitioned && !entry->partition_spec.has_value()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: partitioned parent table is missing partition_spec");
  }

  // 4. Child partition bound descriptor.
  if (doc.has_partition_bound()) {
    const pb::PartitionBoundSpecPb& b_pb = doc.partition_bound();
    PartitionBoundSpec bound;
    bound.is_default = b_pb.is_default();

    bound.range_lower.reserve(static_cast<size_t>(b_pb.range_lower_size()));
    for (const pb::PartitionBoundDatumPb& d_pb : b_pb.range_lower()) {
      auto d = ReadBoundDatumPb(d_pb, "partition_bound.range_lower");
      if (!d.ok()) {
        return d.status();
      }
      bound.range_lower.push_back(std::move(d).value());
    }

    bound.range_upper.reserve(static_cast<size_t>(b_pb.range_upper_size()));
    for (const pb::PartitionBoundDatumPb& d_pb : b_pb.range_upper()) {
      auto d = ReadBoundDatumPb(d_pb, "partition_bound.range_upper");
      if (!d.ok()) {
        return d.status();
      }
      bound.range_upper.push_back(std::move(d).value());
    }

    bound.list_values.reserve(static_cast<size_t>(b_pb.list_values_size()));
    for (const pb::PartitionBoundDatumPb& d_pb : b_pb.list_values()) {
      auto d = ReadBoundDatumPb(d_pb, "partition_bound.list_values");
      if (!d.ok()) {
        return d.status();
      }
      bound.list_values.push_back(std::move(d).value());
    }

    bound.list_has_null = b_pb.list_has_null();
    bound.hash_modulus = b_pb.hash_modulus();
    bound.hash_remainder = b_pb.hash_remainder();

    if (bound.hash_modulus != 0 && bound.hash_remainder >= bound.hash_modulus) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: hash_remainder >= hash_modulus in Protobuf metadata");
    }

    entry->partition_bound = std::move(bound);
  }

  if (entry->parent_table_id != 0 && !entry->partition_bound.has_value()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: child partition table is missing partition_bound");
  }

  // 5. Partition lifecycle policy (Stages 1C / 2B).
  if (doc.has_partition_policy()) {
    const pb::PartitionLifecyclePolicyPb& p_pb = doc.partition_policy();
    PartitionLifecyclePolicy pol;

    if (p_pb.has_partition_interval()) {
      pol.partition_interval = ReadIntervalValuePb(p_pb.partition_interval());
    }
    if (p_pb.has_retention()) {
      pol.retention = ReadIntervalValuePb(p_pb.retention());
    }
    if (p_pb.has_tier_after()) {
      pol.tier_after = ReadIntervalValuePb(p_pb.tier_after());
    }
    pol.auto_create_lookahead = p_pb.auto_create_lookahead();

    entry->partition_policy = pol;
  }

  return Status::Ok();
}

Result<std::string> SerializePaxLedgerEntryProto(const PaxLedgerEntry& entry) {
  if (entry.artifact_id == 0 || entry.segment_id == 0 ||
      entry.pax_filename.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: cannot serialize PaxLedgerEntry with zero id or empty "
        "pax_filename");
  }

  pb::PaxLedgerEntryPb doc;
  doc.set_artifact_id(entry.artifact_id);
  doc.set_segment_id(entry.segment_id);
  doc.set_table_id(entry.table_id);
  doc.set_storage_id(entry.storage_id);
  doc.set_pax_filename(entry.pax_filename);
  doc.set_row_count(entry.row_count);
  doc.set_file_size_bytes(entry.file_size_bytes);
  doc.set_created_commit_ts(entry.created_commit_ts);
  doc.set_retired_commit_ts(entry.retired_commit_ts);
  doc.set_is_sorted(entry.is_sorted);
  doc.set_min_order_key(entry.min_order_key);
  doc.set_max_order_key(entry.max_order_key);
  doc.set_schema_version(entry.schema_version);
  doc.set_uses_ledger_commit_ts(entry.uses_ledger_commit_ts);
  doc.set_order_by_col_id(entry.order_by_col_id);

  std::string out;
  if (!doc.SerializeToString(&out)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: failed to serialize PaxLedgerEntryPb");
  }
  return out;
}

Result<PaxLedgerEntry> DeserializePaxLedgerEntryProto(
    std::string_view raw_bytes, std::optional<uint64_t> expected_artifact_id,
    std::optional<uint64_t> expected_segment_id) {
  pb::PaxLedgerEntryPb doc;
  if (!doc.ParseFromArray(raw_bytes.data(),
                          static_cast<int>(raw_bytes.size()))) {
    return Status::Error(SqlState::DATA_CORRUPTED,
                         "Catalog: failed to parse PaxLedgerEntryPb");
  }

  if (doc.artifact_id() == 0 || doc.segment_id() == 0 ||
      doc.pax_filename().empty()) {
    return Status::Error(
        SqlState::DATA_CORRUPTED,
        "Catalog: corrupt PaxLedgerEntryPb with zero id or empty filename");
  }
  if (expected_artifact_id.has_value() &&
      doc.artifact_id() != *expected_artifact_id) {
    return Status::Error(
        SqlState::DATA_CORRUPTED,
        "Catalog: PaxLedgerEntryPb artifact_id mismatch against cf_sys key");
  }
  if (expected_segment_id.has_value() &&
      doc.segment_id() != *expected_segment_id) {
    return Status::Error(
        SqlState::DATA_CORRUPTED,
        "Catalog: PaxLedgerEntryPb segment_id mismatch against cf_sys key");
  }
  if (doc.retired_commit_ts() != 0 &&
      doc.retired_commit_ts() < doc.created_commit_ts()) {
    return Status::Error(
        SqlState::DATA_CORRUPTED,
        "Catalog: PaxLedgerEntryPb retired_commit_ts precedes "
        "created_commit_ts");
  }
  if (!doc.min_order_key().empty() && !doc.max_order_key().empty() &&
      doc.min_order_key() > doc.max_order_key()) {
    return Status::Error(
        SqlState::DATA_CORRUPTED,
        "Catalog: PaxLedgerEntryPb min_order_key exceeds max_order_key");
  }

  PaxLedgerEntry entry;
  entry.artifact_id = doc.artifact_id();
  entry.segment_id = doc.segment_id();
  entry.table_id = doc.table_id();
  entry.storage_id = doc.storage_id();
  entry.pax_filename = doc.pax_filename();
  entry.row_count = doc.row_count();
  entry.file_size_bytes = doc.file_size_bytes();
  entry.created_commit_ts = doc.created_commit_ts();
  entry.retired_commit_ts = doc.retired_commit_ts();
  entry.is_sorted = doc.is_sorted();
  entry.uses_ledger_commit_ts = doc.uses_ledger_commit_ts();
  entry.order_by_col_id = doc.order_by_col_id();
  entry.min_order_key = doc.min_order_key();
  entry.max_order_key = doc.max_order_key();
  entry.schema_version = doc.schema_version();
  return entry;
}

}  // namespace rocksql::catalog_detail
