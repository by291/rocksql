// =============================================================================
// catalog/catalog_codec.cpp — Protobuf Binary Catalog Serialization & Validation
// =============================================================================
//
// Encodes, decodes, and structurally validates core table & index catalog
// records using generated Protobuf bindings (`catalog/proto/catalog.pb.h`),
// keeping `protobuf::libprotobuf` strictly `PRIVATE` to
// `src/catalog/catalog_codec*.cpp`.
//
// Sibling codec TUs:
//   - `catalog_codec_stats.cpp`: `TableStats` validation & serialization
//   - `catalog_codec_objects.cpp`: DeferredDrop, Sequence, Schema, View, Type
//   - `catalog_codec_partition.cpp`: Partitioning & 3-mode columnar metadata
//   - `catalog_codec_matview.cpp`: MaterializedView / Continuous Aggregate
//
// Binary `StatValuePb` Value Encoding:
//   - `BOOLEAN`                   -> `StatValuePb::bool_val`
//   - `INT4`, `DATE`              -> `StatValuePb::int32_val` (raw int32 / days)
//   - `INT8`, `TIMESTAMP`,
//     `TIMESTAMPTZ`               -> `StatValuePb::int64_val` (raw int64 / usecs)
//   - `FLOAT8`                    -> `StatValuePb::double_val`
//   - `TEXT`, `BYTEA`, `JSONB`,
//     `UUID`, `NUMERIC`,
//     `INTERVAL`, `ARRAY`,
//     `STRUCT`                    -> `StatValuePb::bytes_val` encoded via
//                                    `common/composite_codec` (`AppendCellPayload`
//                                    / `DecodeCellPayload`), 100% timezone-
//                                    independent and NUL/UTF-8 safe.
// =============================================================================

#include "catalog/catalog_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_codec_internal.hpp"
#include "catalog/index_am.hpp"
#include "catalog/proto/catalog.pb.h"
#include "common/types/composite_codec.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql::catalog_detail {
namespace {

namespace pb = ::rocksql::catalog::pb;

// =============================================================================
// LogicalType Protobuf Conversion & Structural Validation
// =============================================================================

// Enforces `IndexCatalogEntry::sidecar_artifact_id` ownership invariants:
//   - Inline indexes (`BTREE`, `GIN`) own zero sidecar storage (`id == 0`).
//   - Logical partitioned parent sidecar templates own zero storage (`id == 0`).
//   - Concrete sidecar indexes (`HNSW`, `BM25`, `TRIGRAM`, `GRAPH`, `GIST`)
//     must reference a live monotonic artifact ID (`id != 0`).
Status ValidateIndexSidecarArtifactId(const IndexCatalogEntry& idx,
                                      bool is_partitioned_parent) {
  const bool is_sidecar = idx.SidecarKindOpt().has_value();

  if (!is_sidecar && idx.sidecar_artifact_id != 0) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "Catalog: inline index \"{}\" must have sidecar_artifact_id == 0 "
        "(got {})",
        idx.index_name, idx.sidecar_artifact_id);
  }

  if (is_sidecar && is_partitioned_parent && idx.sidecar_artifact_id != 0) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "Catalog: partitioned parent sidecar template index \"{}\" must have "
        "sidecar_artifact_id == 0 (got {})",
        idx.index_name, idx.sidecar_artifact_id);
  }

  if (is_sidecar && !is_partitioned_parent && idx.sidecar_artifact_id == 0) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "Catalog: concrete sidecar index \"{}\" requires non-zero "
        "sidecar_artifact_id",
        idx.index_name);
  }

  return Status::Ok();
}

bool IsValidPersistedTypeId(uint32_t raw_id) noexcept {
  switch (static_cast<TypeId>(raw_id)) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TEXT:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return true;
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return false;
  }
  return false;
}

Result<LogicalType> ReadLogicalTypePb(const pb::LogicalTypePb& in,
                                      uint8_t depth = 0) {
  if (depth > LogicalType::kMaxNestingDepth) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: persisted type exceeds max nesting depth");
  }

  if (!IsValidPersistedTypeId(in.type_id())) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: unsupported or corrupt persisted TypeId " +
                             std::to_string(in.type_id()));
  }

  const TypeId id = static_cast<TypeId>(in.type_id());
  if (id == TypeId::NUMERIC) {
    if (in.precision() > 255u || in.scale() > 255u) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: NUMERIC precision/scale out of uint8_t range");
    }
    const uint8_t precision = static_cast<uint8_t>(in.precision());
    const uint8_t scale = static_cast<uint8_t>(in.scale());
    if (!LogicalType::IsValidNumericSpec(precision, scale)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid NUMERIC precision/scale in persisted metadata");
    }
    return LogicalType::Numeric(precision, scale);
  }

  if (id == TypeId::VECTOR) {
    if (in.vector_dim() > LogicalType::kMaxVectorDim) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: VECTOR dimension out of range in persisted metadata");
    }
    return LogicalType::Vector(static_cast<uint16_t>(in.vector_dim()));
  }

  if (id == TypeId::GEOMETRY) {
    if (in.geom_subtype() >
            static_cast<uint32_t>(GeometrySubtype::GEOMETRYCOLLECTION) ||
        !IsValidGeometrySrid(in.geom_srid())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: GEOMETRY subtype/SRID out of range in persisted metadata");
    }
    return LogicalType::Geometry(
        static_cast<GeometrySubtype>(in.geom_subtype()), in.geom_srid());
  }

  if (id == TypeId::ARRAY) {
    if (!in.has_elem_type()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: ARRAY type missing elem_type in persisted metadata");
    }
    auto elem =
        ReadLogicalTypePb(in.elem_type(), static_cast<uint8_t>(depth + 1));
    if (!elem.ok()) {
      return elem.status();
    }
    return LogicalType::Array(std::move(elem).value());
  }

  if (id == TypeId::STRUCT) {
    if (in.struct_fields_size() == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: STRUCT type has empty fields in persisted metadata");
    }
    std::vector<StructField> fields;
    fields.reserve(static_cast<size_t>(in.struct_fields_size()));
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(static_cast<size_t>(in.struct_fields_size()));

    for (const pb::StructFieldPb& f_pb : in.struct_fields()) {
      if (f_pb.name().empty() || !f_pb.has_type()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: malformed STRUCT field in persisted metadata");
      }
      if (!seen_names.insert(f_pb.name()).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: duplicate STRUCT field name '" + f_pb.name() + "'");
      }
      auto f_type =
          ReadLogicalTypePb(f_pb.type(), static_cast<uint8_t>(depth + 1));
      if (!f_type.ok()) {
        return f_type.status();
      }
      fields.push_back(StructField{f_pb.name(), std::move(f_type).value()});
    }

    return LogicalType::Struct(std::move(fields), in.struct_type_name(),
                               in.struct_type_oid());
  }

  return LogicalType{id};
}

// Returns true iff `entry` is a concrete non-partitioned table that hosts an
// active asynchronous PAX columnar replica (`REPLICA`, or `TIERED` `HOT` with
// `columnar_options->hot_replica == true`).
bool TableCanHostColumnarReplica(const TableCatalogEntry& entry) noexcept {
  if (entry.is_partitioned) {
    return false;
  }
  if (entry.columnar_mode == ColumnarStorageMode::REPLICA) {
    return true;
  }
  return entry.columnar_mode == ColumnarStorageMode::TIERED &&
         entry.storage_tier == PartitionStorageTier::HOT &&
         entry.columnar_options.has_value() &&
         entry.columnar_options->hot_replica;
}

// Validates and serializes all columnar storage metadata (`columnar_mode`,
// `columnar_options`, `columnar_replica`) onto `doc`.
Status WriteColumnarMetadataToPb(const TableCatalogEntry& entry,
                                 pb::TableCatalogEntryPb* doc) {
  if (entry.columnar_mode == ColumnarStorageMode::NONE) {
    if (entry.columnar_options.has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_options must not be set when columnar_mode is "
          "NONE");
    }
    if (entry.columnar_replica.has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_replica must not be set when columnar_mode is "
          "NONE");
    }
    return Status::Ok();
  }

  if (!pb::ColumnarStorageModePb_IsValid(
          static_cast<int>(entry.columnar_mode))) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: unsupported columnar_mode for Protobuf serialization");
  }

  doc->set_columnar_mode(
      static_cast<pb::ColumnarStorageModePb>(entry.columnar_mode));

  if (!entry.columnar_options.has_value()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: columnar_options is required when columnar_mode != NONE");
  }

  const ColumnarStorageOptions& opts = *entry.columnar_options;
  if (opts.row_group_target_rows == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: columnar_options requires non-zero row_group_target_rows");
  }
  if (!pb::ColumnarCompressionPb_IsValid(static_cast<int>(opts.compression))) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: unsupported columnar_options compression for Protobuf "
        "serialization");
  }
  if (opts.order_by_col_ids.size() != opts.order_by_desc.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: mismatched columnar order_by_col_ids / order_by_desc "
        "lengths");
  }
  for (uint32_t cid : opts.order_by_col_ids) {
    if (!entry.FindColumnIndexById(cid).has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar order_by references unknown col_id");
    }
  }
  if (opts.hot_replica && entry.columnar_mode != ColumnarStorageMode::TIERED) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: columnar_options.hot_replica is only valid when "
        "columnar_mode is TIERED");
  }

  pb::ColumnarStorageOptionsPb* o_pb = doc->mutable_columnar_options();
  o_pb->set_row_group_target_rows(opts.row_group_target_rows);
  o_pb->set_compression(
      static_cast<pb::ColumnarCompressionPb>(opts.compression));
  for (uint32_t cid : opts.order_by_col_ids) {
    o_pb->add_order_by_col_ids(cid);
  }
  for (bool desc : opts.order_by_desc) {
    o_pb->add_order_by_desc(desc);
  }
  if (opts.hot_replica) {
    o_pb->set_hot_replica(true);
  }

  const bool can_host_replica = TableCanHostColumnarReplica(entry);
  if (entry.columnar_replica.has_value()) {
    if (!can_host_replica) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_replica is only valid on concrete REPLICA or "
          "TIERED HOT (hot_replica=true) tables");
    }
    const ColumnarReplicaRuntime& rep = *entry.columnar_replica;
    if (rep.replica_id == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_replica requires non-zero replica_id");
    }
    if (!pb::ColumnarReplicaStatePb_IsValid(static_cast<int>(rep.state))) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: unsupported columnar_replica state for Protobuf "
          "serialization");
    }

    pb::ColumnarReplicaRuntimePb* r_pb = doc->mutable_columnar_replica();
    r_pb->set_replica_id(rep.replica_id);
    r_pb->set_state(static_cast<pb::ColumnarReplicaStatePb>(rep.state));
  } else if (can_host_replica) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: concrete REPLICA or TIERED HOT (hot_replica=true) table "
        "requires columnar_replica");
  }

  return Status::Ok();
}

// Deserializes and validates all columnar storage metadata (`columnar_mode`,
// `columnar_options`, `columnar_replica`) from `doc` onto `entry`. Requires
// `entry->columns`, `entry->is_partitioned`, and `entry->storage_tier` to be
// populated first.
Status ReadColumnarMetadataFromPb(const pb::TableCatalogEntryPb& doc,
                                  TableCatalogEntry* entry) {
  if (!pb::ColumnarStorageModePb_IsValid(doc.columnar_mode())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: unknown columnar_mode enum in Protobuf table metadata");
  }

  entry->columnar_mode = static_cast<ColumnarStorageMode>(doc.columnar_mode());

  if (entry->columnar_mode == ColumnarStorageMode::NONE) {
    if (doc.has_columnar_options()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_options must not be set when columnar_mode is "
          "NONE");
    }
    if (doc.has_columnar_replica()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_replica must not be set when columnar_mode is "
          "NONE");
    }
    return Status::Ok();
  }

  if (!doc.has_columnar_options()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: columnar_options is required when columnar_mode != NONE");
  }

  const pb::ColumnarStorageOptionsPb& o_pb = doc.columnar_options();
  if (o_pb.row_group_target_rows() == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: columnar_options has zero row_group_target_rows in Protobuf "
        "table metadata");
  }
  if (!pb::ColumnarCompressionPb_IsValid(o_pb.compression())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: unsupported columnar_options compression in Protobuf table "
        "metadata");
  }
  if (o_pb.order_by_col_ids_size() != o_pb.order_by_desc_size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: mismatched columnar order_by arrays in Protobuf metadata");
  }
  if (o_pb.hot_replica() &&
      entry->columnar_mode != ColumnarStorageMode::TIERED) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: columnar_options.hot_replica is only valid when "
        "columnar_mode is TIERED");
  }

  ColumnarStorageOptions opts;
  opts.row_group_target_rows = o_pb.row_group_target_rows();
  opts.compression = static_cast<ColumnarCompression>(o_pb.compression());
  opts.hot_replica = o_pb.hot_replica();
  opts.order_by_col_ids.reserve(
      static_cast<size_t>(o_pb.order_by_col_ids_size()));
  opts.order_by_desc.reserve(static_cast<size_t>(o_pb.order_by_desc_size()));
  for (uint32_t cid : o_pb.order_by_col_ids()) {
    if (!entry->FindColumnIndexById(cid).has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar order_by references unknown col_id");
    }
    opts.order_by_col_ids.push_back(cid);
  }
  for (bool desc : o_pb.order_by_desc()) {
    opts.order_by_desc.push_back(desc);
  }
  entry->columnar_options = std::move(opts);

  const bool can_host_replica = TableCanHostColumnarReplica(*entry);
  if (doc.has_columnar_replica()) {
    if (!can_host_replica) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_replica is only valid on concrete REPLICA or "
          "TIERED HOT (hot_replica=true) tables");
    }
    const pb::ColumnarReplicaRuntimePb& r_pb = doc.columnar_replica();
    if (r_pb.replica_id() == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_replica has zero replica_id in Protobuf table "
          "metadata");
    }
    if (!pb::ColumnarReplicaStatePb_IsValid(r_pb.state())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: unsupported columnar_replica state in Protobuf table "
          "metadata");
    }
    entry->columnar_replica = ColumnarReplicaRuntime{
        .replica_id = r_pb.replica_id(),
        .state = static_cast<ColumnarReplicaState>(r_pb.state()),
    };
  } else if (can_host_replica) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: concrete REPLICA or TIERED HOT (hot_replica=true) table "
        "requires columnar_replica");
  }

  return Status::Ok();
}

}  // namespace

// =============================================================================
// Shared LogicalType & StatValuePb Conversion Helpers
// =============================================================================

void WriteLogicalTypePbShared(const LogicalType& type, pb::LogicalTypePb* out) {
  out->set_type_id(static_cast<uint32_t>(type.id));

  if (type.id == TypeId::NUMERIC) {
    out->set_precision(type.precision);
    out->set_scale(type.scale);
  } else if (type.id == TypeId::VECTOR) {
    out->set_vector_dim(type.vector_dim);
  } else if (type.id == TypeId::GEOMETRY) {
    out->set_geom_subtype(static_cast<uint32_t>(type.GeomSubtype()));
    out->set_geom_srid(type.GeomSrid());
  } else if (type.id == TypeId::ARRAY) {
    WriteLogicalTypePbShared(type.ArrayElemType(), out->mutable_elem_type());
  } else if (type.id == TypeId::STRUCT) {
    const StructTypeInfo* si = type.GetStructInfo();
    if (si != nullptr) {
      if (!si->type_name.empty()) {
        out->set_struct_type_name(si->type_name);
      }
      if (si->type_oid != 0) {
        out->set_struct_type_oid(si->type_oid);
      }
      for (const StructField& f : si->fields) {
        pb::StructFieldPb* f_pb = out->add_struct_fields();
        f_pb->set_name(f.name);
        WriteLogicalTypePbShared(f.type, f_pb->mutable_type());
      }
    }
  }
}

Result<LogicalType> ReadLogicalTypePbShared(const pb::LogicalTypePb& in) {
  return ReadLogicalTypePb(in);
}

void WriteStatValuePbShared(const Value& val, pb::StatValuePb* out) {
  if (val.IsNull()) {
    out->set_is_null(true);
    return;
  }

  out->set_is_null(false);
  switch (val.Type().id) {
    case TypeId::BOOLEAN:
      out->set_bool_val(val.GetBool());
      return;
    case TypeId::INT4:
      out->set_int32_val(val.GetInt4());
      return;
    case TypeId::DATE:
      out->set_int32_val(val.GetDate());
      return;
    case TypeId::INT8:
      out->set_int64_val(val.GetInt8());
      return;
    case TypeId::TIMESTAMP:
      out->set_int64_val(val.GetTimestamp());
      return;
    case TypeId::TIMESTAMPTZ:
      out->set_int64_val(val.GetTimestampTz());
      return;
    case TypeId::FLOAT8:
      out->set_double_val(val.GetFloat8());
      return;
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::UUID:
    case TypeId::NUMERIC:
    case TypeId::INTERVAL:
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      std::string raw;
      AppendCellPayload(val, &raw);
      out->set_bytes_val(std::move(raw));
      return;
    }
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      out->set_is_null(true);
      return;
  }
}

Result<Value> ReadStatValuePbShared(const pb::StatValuePb& in,
                                    const ColumnDef& col,
                                    std::string_view field_name,
                                    bool allow_null) {
  if (in.is_null()) {
    if (!allow_null) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: unexpected NULL StatValuePb in '" +
                               std::string(field_name) + "' for column '" +
                               col.name + "'");
    }
    return Value::Null(col.type);
  }

  auto bad_case = [field_name](const char* expected) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         std::string("Catalog: expected ") + expected +
                             " in '" + std::string(field_name) + "'");
  };

  switch (col.type.id) {
    case TypeId::BOOLEAN:
      if (in.data_case() != pb::StatValuePb::kBoolVal) {
        return bad_case("bool_val");
      }
      return Value::MakeBool(in.bool_val());

    case TypeId::INT4:
      if (in.data_case() != pb::StatValuePb::kInt32Val) {
        return bad_case("int32_val");
      }
      return Value::MakeInt4(in.int32_val());

    case TypeId::DATE:
      if (in.data_case() != pb::StatValuePb::kInt32Val) {
        return bad_case("int32_val (DATE)");
      }
      return Value::MakeDate(in.int32_val());

    case TypeId::INT8:
      if (in.data_case() != pb::StatValuePb::kInt64Val) {
        return bad_case("int64_val");
      }
      return Value::MakeInt8(in.int64_val());

    case TypeId::TIMESTAMP:
      if (in.data_case() != pb::StatValuePb::kInt64Val) {
        return bad_case("int64_val (TIMESTAMP)");
      }
      return Value::MakeTimestamp(in.int64_val());

    case TypeId::TIMESTAMPTZ:
      if (in.data_case() != pb::StatValuePb::kInt64Val) {
        return bad_case("int64_val (TIMESTAMPTZ)");
      }
      return Value::MakeTimestampTz(in.int64_val());

    case TypeId::FLOAT8:
      if (in.data_case() != pb::StatValuePb::kDoubleVal) {
        return bad_case("double_val");
      }
      return Value::MakeFloat8(in.double_val());

    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::UUID:
    case TypeId::NUMERIC:
    case TypeId::INTERVAL:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      if (in.data_case() != pb::StatValuePb::kBytesVal) {
        return bad_case("bytes_val");
      }
      return DecodeCellPayload(col.type, in.bytes_val());

    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: invalid column type in TableStats");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Catalog: unhandled column type in TableStats");
}

Result<Value> ReadStatValuePbWithType(const pb::StatValuePb& in,
                                      const LogicalType& type,
                                      std::string_view field_name,
                                      bool allow_null) {
  ColumnDef dummy_col;
  dummy_col.name = std::string(field_name);
  dummy_col.type = type;
  return ReadStatValuePbShared(in, dummy_col, field_name, allow_null);
}

// =============================================================================
// TableCatalogEntry Protobuf Serialization & Validation
// =============================================================================

Result<std::string> SerializeTableProto(const TableCatalogEntry& entry) {
  if (entry.storage_id == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: TableCatalogEntry requires non-zero storage_id for Protobuf "
        "serialization");
  }
  if (!entry.has_hidden_rowid && entry.pk_constraint_name.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: TableCatalogEntry requires non-empty pk_constraint_name when "
        "!has_hidden_rowid");
  }

  pb::TableCatalogEntryPb doc;
  doc.set_table_id(entry.table_id);
  doc.set_schema_name(entry.schema_name);
  doc.set_table_name(entry.table_name);
  doc.set_schema_version(entry.schema_version);
  doc.set_next_col_id(entry.next_col_id);
  doc.set_next_fk_id(entry.next_fk_id);
  doc.set_min_compatible_read_ts(entry.min_compatible_read_ts);
  doc.set_pending_min_compatible_read_ts_stamp(
      entry.pending_min_compatible_read_ts_stamp);
  if (!entry.pk_constraint_name.empty()) {
    doc.set_pk_constraint_name(entry.pk_constraint_name);
  }
  doc.set_has_hidden_rowid(entry.has_hidden_rowid);

  for (const ColumnDef& col : entry.columns) {
    pb::ColumnDefPb* c_pb = doc.add_columns();
    c_pb->set_col_id(col.col_id);
    c_pb->set_name(col.name);
    WriteLogicalTypePbShared(col.type, c_pb->mutable_type());
    c_pb->set_nullable(col.nullable);
    if (col.default_expr_sql.has_value()) {
      c_pb->set_has_default(true);
      c_pb->set_default_expr_sql(*col.default_expr_sql);
    }
    c_pb->set_identity(static_cast<uint32_t>(col.identity));
    c_pb->set_identity_seq_id(col.identity_seq_id);
    c_pb->set_not_null_commit_ts(col.not_null_commit_ts);
    c_pb->set_pending_not_null_commit_ts_stamp(
        col.pending_not_null_commit_ts_stamp);
    for (const DefaultSequenceRef& ref : col.default_seq_refs) {
      pb::DefaultSequenceRefPb* r_pb = c_pb->add_default_seq_refs();
      r_pb->set_seq_id(ref.seq_id);
      r_pb->set_schema_name(ref.schema_name);
      r_pb->set_seq_name(ref.seq_name);
    }

    if (col.missing_default_value.has_value()) {
      c_pb->set_has_missing_default(true);
      WriteStatValuePbShared(*col.missing_default_value,
                             c_pb->mutable_missing_default_value());
    }

    if (col.IsGenerated()) {
      c_pb->set_generated_kind(static_cast<uint32_t>(col.generated_kind));
      if (col.generated_expr_sql.has_value()) {
        c_pb->set_generated_expr_sql(*col.generated_expr_sql);
      }
      for (uint32_t ref_cid : col.generated_ref_col_ids) {
        c_pb->add_generated_ref_col_ids(ref_cid);
      }
    }
  }

  for (uint32_t pk_idx : entry.pk_col_indices) {
    doc.add_pk_col_indices(pk_idx);
  }

  for (const IndexCatalogEntry& idx : entry.indexes) {
    if (Status st =
            ValidateIndexSidecarArtifactId(idx, entry.IsPartitionedParent());
        !st.ok()) {
      return st;
    }

    pb::IndexCatalogEntryPb* i_pb = doc.add_indexes();
    i_pb->set_index_id(idx.index_id);
    i_pb->set_table_id(idx.table_id);
    i_pb->set_schema_name(idx.schema_name);
    i_pb->set_index_name(idx.index_name);
    i_pb->set_is_unique(idx.is_unique);
    i_pb->set_created_commit_ts(idx.created_commit_ts);
    i_pb->set_is_constraint(idx.is_constraint);
    i_pb->set_pending_commit_ts_stamp(idx.pending_commit_ts_stamp);
    switch (idx.access_method) {
      case IndexAccessMethod::BTREE:
        i_pb->set_access_method(pb::INDEX_ACCESS_METHOD_BTREE);
        break;
      case IndexAccessMethod::HNSW:
        i_pb->set_access_method(pb::INDEX_ACCESS_METHOD_HNSW);
        break;
      case IndexAccessMethod::BM25:
        i_pb->set_access_method(pb::INDEX_ACCESS_METHOD_BM25);
        break;
      case IndexAccessMethod::TRIGRAM:
        i_pb->set_access_method(pb::INDEX_ACCESS_METHOD_TRIGRAM);
        break;
      case IndexAccessMethod::GRAPH:
        i_pb->set_access_method(pb::INDEX_ACCESS_METHOD_GRAPH);
        break;
      case IndexAccessMethod::GIN:
        i_pb->set_access_method(pb::INDEX_ACCESS_METHOD_GIN);
        break;
      case IndexAccessMethod::GIST:
        i_pb->set_access_method(pb::INDEX_ACCESS_METHOD_GIST);
        break;
    }
    if (idx.sidecar_artifact_id != 0) {
      i_pb->set_sidecar_artifact_id(idx.sidecar_artifact_id);
    }
    if (idx.access_method == IndexAccessMethod::BTREE) {
      if (idx.am_spec != nullptr) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "B-Tree index \"{}\" must not carry a non-null IndexAmSpec",
            idx.index_name);
      }
    } else if (const HnswIndexSpec* hnsw_spec = idx.SpecAs<HnswIndexSpec>();
               hnsw_spec != nullptr) {
      pb::HnswIndexSpecPb* h_pb = i_pb->mutable_hnsw();
      switch (hnsw_spec->metric) {
        case VectorDistanceMetric::L2:
          h_pb->set_metric(pb::VECTOR_METRIC_L2);
          break;
        case VectorDistanceMetric::COSINE:
          h_pb->set_metric(pb::VECTOR_METRIC_COSINE);
          break;
        case VectorDistanceMetric::IP:
          h_pb->set_metric(pb::VECTOR_METRIC_IP);
          break;
      }
      h_pb->set_m(hnsw_spec->m);
      h_pb->set_ef_construction(hnsw_spec->ef_construction);
      switch (hnsw_spec->quantization) {
        case VectorQuantization::NONE:
          h_pb->set_quantization(pb::VECTOR_QUANT_NONE);
          break;
        case VectorQuantization::FP16:
          h_pb->set_quantization(pb::VECTOR_QUANT_FP16);
          break;
        case VectorQuantization::SQ8:
          h_pb->set_quantization(pb::VECTOR_QUANT_SQ8);
          break;
        case VectorQuantization::BQ:
          h_pb->set_quantization(pb::VECTOR_QUANT_BQ);
          break;
      }
    } else if (const Bm25IndexSpec* bm25_spec = idx.SpecAs<Bm25IndexSpec>();
               bm25_spec != nullptr) {
      pb::Bm25IndexSpecPb* b_pb = i_pb->mutable_bm25();
      switch (bm25_spec->tokenizer) {
        case TextTokenizerKind::STANDARD:
          b_pb->set_tokenizer(pb::TEXT_TOKENIZER_STANDARD);
          break;
        case TextTokenizerKind::ENGLISH:
          b_pb->set_tokenizer(pb::TEXT_TOKENIZER_ENGLISH);
          break;
        case TextTokenizerKind::SIMPLE:
          b_pb->set_tokenizer(pb::TEXT_TOKENIZER_SIMPLE);
          break;
        case TextTokenizerKind::JIEBA:
          b_pb->set_tokenizer(pb::TEXT_TOKENIZER_JIEBA);
          break;
      }
      b_pb->set_k1(bm25_spec->k1);
      b_pb->set_b(bm25_spec->b);
      for (float w : bm25_spec->field_weights) {
        b_pb->add_field_weights(w);
      }
    } else if (const TrigramIndexSpec* trigram_spec =
                   idx.SpecAs<TrigramIndexSpec>();
               trigram_spec != nullptr) {
      pb::TrigramIndexSpecPb* t_pb = i_pb->mutable_trigram();
      t_pb->set_gram_size(trigram_spec->gram_size);
      t_pb->set_cjk_bigram(trigram_spec->cjk_bigram);
    } else if (const GraphIndexSpec* graph_spec = idx.SpecAs<GraphIndexSpec>();
               graph_spec != nullptr) {
      pb::GraphIndexSpecPb* g_pb = i_pb->mutable_graph();
      switch (graph_spec->key_kind) {
        case GraphNodeKeyKind::INT64:
          g_pb->set_key_kind(pb::GRAPH_NODE_KEY_INT64);
          break;
        case GraphNodeKeyKind::UUID:
          g_pb->set_key_kind(pb::GRAPH_NODE_KEY_UUID);
          break;
        case GraphNodeKeyKind::TEXT:
          g_pb->set_key_kind(pb::GRAPH_NODE_KEY_TEXT);
          break;
      }
      g_pb->set_directed(graph_spec->directed);
      if (graph_spec->weight_col_id.has_value()) {
        g_pb->set_has_weight_col(true);
        g_pb->set_weight_col_id(*graph_spec->weight_col_id);
        g_pb->set_weight_col_name(graph_spec->weight_col_name);
      }
      if (graph_spec->label_col_id.has_value()) {
        g_pb->set_has_label_col(true);
        g_pb->set_label_col_id(*graph_spec->label_col_id);
        g_pb->set_label_col_name(graph_spec->label_col_name);
      }
    } else if (const GinIndexSpec* gin_spec = idx.SpecAs<GinIndexSpec>();
               gin_spec != nullptr) {
      i_pb->mutable_gin()->set_opclass(
          static_cast<uint32_t>(gin_spec->opclass));
    } else if (const SpatialIndexSpec* spatial_spec =
                   idx.SpecAs<SpatialIndexSpec>();
               spatial_spec != nullptr) {
      pb::SpatialIndexSpecPb* s_pb = i_pb->mutable_spatial();
      s_pb->set_opclass(static_cast<uint32_t>(spatial_spec->opclass));
      s_pb->set_node_capacity(spatial_spec->node_capacity);
    } else {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "non-B-Tree index \"{}\" is missing or has mismatched IndexAmSpec "
          "for access method {}",
          idx.index_name, static_cast<int>(idx.access_method));
    }
    for (const IndexColumnDef& kc : idx.key_columns) {
      pb::IndexColumnDefPb* kc_pb = i_pb->add_key_columns();
      kc_pb->set_col_idx(kc.col_idx);
      kc_pb->set_is_desc(kc.is_desc);
      if (kc.is_expression) {
        kc_pb->set_is_expression(true);
        kc_pb->set_expr_sql(kc.expr_sql);
        WriteLogicalTypePbShared(kc.expr_type, kc_pb->mutable_expr_type());
        for (uint32_t ref_cid : kc.referenced_col_ids) {
          kc_pb->add_referenced_col_ids(ref_cid);
        }
      }
    }

    if (idx.predicate_sql.has_value()) {
      i_pb->set_has_predicate(true);
      i_pb->set_predicate_sql(*idx.predicate_sql);
      for (uint32_t ref_cid : idx.predicate_ref_col_ids) {
        i_pb->add_predicate_ref_col_ids(ref_cid);
      }
    }
    if (idx.parent_index_id != 0) {
      i_pb->set_parent_index_id(idx.parent_index_id);
    }
  }

  for (const CheckConstraintDef& chk : entry.check_constraints) {
    pb::CheckConstraintDefPb* ch_pb = doc.add_check_constraints();
    ch_pb->set_name(chk.name);
    ch_pb->set_expr_sql(chk.expr_sql);
    ch_pb->set_created_commit_ts(chk.created_commit_ts);
    ch_pb->set_pending_commit_ts_stamp(chk.pending_commit_ts_stamp);
    if (chk.is_inherited) {
      ch_pb->set_is_inherited(true);
    }
  }

  for (const ForeignKeyConstraintDef& fk : entry.foreign_keys) {
    pb::ForeignKeyConstraintDefPb* fk_pb = doc.add_foreign_keys();
    fk_pb->set_fk_id(fk.fk_id);
    fk_pb->set_name(fk.name);
    for (uint32_t cid : fk.col_ids) {
      fk_pb->add_col_ids(cid);
    }
    fk_pb->set_ref_table_id(fk.ref_table_id);
    for (uint32_t rcid : fk.ref_col_ids) {
      fk_pb->add_ref_col_ids(rcid);
    }
    fk_pb->set_on_delete(static_cast<uint32_t>(fk.on_delete));
    fk_pb->set_on_update(static_cast<uint32_t>(fk.on_update));
    fk_pb->set_created_commit_ts(fk.created_commit_ts);
    fk_pb->set_pending_commit_ts_stamp(fk.pending_commit_ts_stamp);
    if (fk.is_inherited) {
      fk_pb->set_is_inherited(true);
    }
  }

  for (const ExtendedStatDef& ext : entry.extended_stats) {
    pb::ExtendedStatDefPb* e_pb = doc.add_extended_stats();
    e_pb->set_stat_id(ext.stat_id);
    e_pb->set_schema_name(ext.schema_name);
    e_pb->set_stat_name(ext.stat_name);
    for (uint32_t cid : ext.col_ids) {
      e_pb->add_col_ids(cid);
    }
    e_pb->set_kinds(ext.kinds);
  }

  for (const SchemaVersionEntry& hist : entry.schema_history) {
    pb::SchemaVersionEntryPb* h_pb = doc.add_schema_history();
    h_pb->set_schema_version(hist.schema_version);
    for (uint32_t cid : hist.physical_col_ids) {
      h_pb->add_physical_col_ids(cid);
    }
  }

  // Persist current physical `storage_id` (always non-zero on persisted
  // tables) and any MVCC `storage_history` entries created by O(1) `TRUNCATE`.
  doc.set_storage_id(entry.storage_id);
  for (const StorageGenerationEntry& gen : entry.storage_history) {
    pb::StorageGenerationEntryPb* g_pb = doc.add_storage_history();
    g_pb->set_storage_id(gen.storage_id);
    g_pb->set_replaced_commit_ts(gen.replaced_commit_ts);
    g_pb->set_pending_commit_ts_stamp(gen.pending_commit_ts_stamp);
  }

  // Validate and persist columnar storage mode, static options, and live
  // replica runtime (tags 21, 28, 33).
  if (Status st = WriteColumnarMetadataToPb(entry, &doc); !st.ok()) {
    return st;
  }

  // Always persist per-table TOAST storage options (tag 22) so decoded
  // catalog entries never rely on implicit absent-message defaults.
  pb::ToastStorageOptionsPb* t_pb = doc.mutable_toast_options();
  t_pb->set_toast_threshold(entry.toast_options.toast_threshold);
  t_pb->set_compression(
      static_cast<pb::ToastCompressionPb>(entry.toast_options.compression));

  // Persist declarative partitioning, lifecycle policy, and storage-tier
  // metadata (tags 23..27, 29..32).
  if (Status st = WritePartitionMetadataToPb(entry, &doc); !st.ok()) {
    return st;
  }

  return SerializeProtoStrict(doc, "TableCatalogEntry");
}

Result<TableCatalogEntry> DeserializeTableProto(std::string_view raw_bytes,
                                                uint32_t expected_table_id) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf payload for table_id " +
                             std::to_string(expected_table_id));
  }

  pb::TableCatalogEntryPb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "TableCatalogEntry", &doc);
      !st.ok()) {
    return st;
  }

  if (doc.table_id() == 0 || doc.table_id() != expected_table_id) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: table_id mismatch in Protobuf table metadata");
  }
  if (doc.schema_name().empty() || doc.table_name().empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: empty schema_name or table_name in Protobuf table metadata");
  }
  if (doc.schema_version() == 0 ||
      doc.schema_version() > RowCodec::kMaxSchemaVersion) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: invalid schema_version in Protobuf table metadata");
  }
  if (doc.columns_size() == 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: table metadata has zero columns");
  }
  if (doc.storage_id() == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: table metadata requires non-zero storage_id");
  }
  if (!doc.has_hidden_rowid() && doc.pk_constraint_name().empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: table metadata requires non-empty pk_constraint_name when "
        "!has_hidden_rowid");
  }
  if (!doc.has_toast_options()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: table metadata is missing required toast_options");
  }

  TableCatalogEntry entry;
  entry.table_id = doc.table_id();
  entry.schema_name = doc.schema_name();
  entry.table_name = doc.table_name();
  entry.schema_version = static_cast<uint16_t>(doc.schema_version());
  entry.min_compatible_read_ts = doc.min_compatible_read_ts();
  entry.pending_min_compatible_read_ts_stamp =
      doc.pending_min_compatible_read_ts_stamp();
  entry.pk_constraint_name = doc.pk_constraint_name();
  entry.has_hidden_rowid = doc.has_hidden_rowid();
  entry.storage_id = doc.storage_id();

  {
    const pb::ToastStorageOptionsPb& t_pb = doc.toast_options();
    if (!pb::ToastCompressionPb_IsValid(t_pb.compression())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: unsupported toast_compression in Protobuf table metadata");
    }
    const uint32_t threshold = t_pb.toast_threshold();
    if (threshold != 0 &&
        (threshold < ToastStorageOptions::kMinToastThreshold ||
         threshold > ToastStorageOptions::kMaxToastThreshold)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: out-of-range toast_threshold in Protobuf table metadata");
    }
    entry.toast_options.toast_threshold = threshold;
    entry.toast_options.compression =
        static_cast<ToastCompression>(t_pb.compression());
  }

  entry.columns.reserve(static_cast<size_t>(doc.columns_size()));
  std::unordered_set<uint32_t> seen_col_ids;
  std::unordered_set<std::string> seen_col_names;
  uint32_t max_col_id = 0;

  for (const pb::ColumnDefPb& c_pb : doc.columns()) {
    if (c_pb.name().empty() || !c_pb.has_type()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed column definition in Protobuf table metadata");
    }
    if (!seen_col_ids.insert(c_pb.col_id()).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: duplicate col_id in Protobuf table metadata");
    }
    if (!seen_col_names.insert(c_pb.name()).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: duplicate column name '" + c_pb.name() + "'");
    }
    if (c_pb.identity() > static_cast<uint32_t>(IdentityKind::BY_DEFAULT)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid identity kind in Protobuf column metadata");
    }

    auto col_type = ReadLogicalTypePb(c_pb.type());
    if (!col_type.ok()) {
      return col_type.status();
    }

    ColumnDef col;
    col.col_id = c_pb.col_id();
    col.name = c_pb.name();
    col.type = std::move(col_type).value();
    col.nullable = c_pb.nullable();
    if (c_pb.has_default()) {
      if (c_pb.default_expr_sql().empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: empty default_expr_sql when has_default is set");
      }
      col.default_expr_sql = c_pb.default_expr_sql();
    }
    col.identity = static_cast<IdentityKind>(c_pb.identity());
    col.identity_seq_id = c_pb.identity_seq_id();
    col.not_null_commit_ts = c_pb.not_null_commit_ts();
    col.pending_not_null_commit_ts_stamp =
        c_pb.pending_not_null_commit_ts_stamp();

    if (col.identity != IdentityKind::NONE) {
      if (col.default_expr_sql.has_value() || col.identity_seq_id == 0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid identity column metadata in Protobuf");
      }
    }

    col.default_seq_refs.reserve(
        static_cast<size_t>(c_pb.default_seq_refs_size()));
    for (const pb::DefaultSequenceRefPb& r_pb : c_pb.default_seq_refs()) {
      if (r_pb.seq_id() == 0 && r_pb.seq_name().empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: empty DefaultSequenceRef in Protobuf column metadata");
      }
      col.default_seq_refs.push_back(DefaultSequenceRef{
          r_pb.seq_id(),
          r_pb.schema_name(),
          r_pb.seq_name(),
      });
    }

    if (c_pb.has_missing_default()) {
      if (!c_pb.has_missing_default_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: missing_default_value payload absent when "
            "has_missing_default is set");
      }
      auto mv_res = ReadStatValuePbShared(c_pb.missing_default_value(), col,
                                          "missing_default_value",
                                          /*allow_null=*/true);
      if (!mv_res.ok()) {
        return mv_res.status();
      }
      col.missing_default_value = std::move(mv_res).value();
    }

    if (c_pb.generated_kind() > static_cast<uint32_t>(GeneratedKind::VIRTUAL)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid generated_kind in Protobuf column metadata");
    }
    col.generated_kind = static_cast<GeneratedKind>(c_pb.generated_kind());
    if (col.IsGenerated()) {
      if (c_pb.generated_expr_sql().empty() ||
          col.default_expr_sql.has_value() ||
          col.identity != IdentityKind::NONE) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid generated column metadata in Protobuf");
      }
      col.generated_expr_sql = c_pb.generated_expr_sql();
      col.generated_ref_col_ids.assign(c_pb.generated_ref_col_ids().begin(),
                                       c_pb.generated_ref_col_ids().end());
    }

    max_col_id = std::max(max_col_id, col.col_id);
    entry.columns.push_back(std::move(col));
  }

  const uint32_t min_next_col_id =
      (max_col_id == std::numeric_limits<uint32_t>::max()) ? max_col_id
                                                           : (max_col_id + 1u);
  entry.next_col_id = std::max(doc.next_col_id(), min_next_col_id);

  // Validate primary-key column indices.
  if (doc.pk_col_indices_size() == 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: table metadata has empty pk_col_indices");
  }
  entry.pk_col_indices.reserve(static_cast<size_t>(doc.pk_col_indices_size()));
  std::unordered_set<uint32_t> seen_pk_idx;
  for (uint32_t pk_idx : doc.pk_col_indices()) {
    if (pk_idx >= entry.columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: pk_col_index out of bounds in Protobuf table metadata");
    }
    if (!seen_pk_idx.insert(pk_idx).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: duplicate pk_col_index in Protobuf table metadata");
    }
    entry.pk_col_indices.push_back(pk_idx);
  }

  if (entry.has_hidden_rowid) {
    if (entry.pk_col_indices.size() != 1u ||
        entry.columns[entry.pk_col_indices[0]].name !=
            Catalog::kHiddenRowIdColumnName ||
        entry.columns[entry.pk_col_indices[0]].type.id != TypeId::INT8 ||
        entry.columns[entry.pk_col_indices[0]].nullable) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: inconsistent hidden _rowid column in Protobuf table");
    }
  }

  // Validate attached secondary/unique indexes.
  entry.indexes.reserve(static_cast<size_t>(doc.indexes_size()));
  for (const pb::IndexCatalogEntryPb& i_pb : doc.indexes()) {
    if (i_pb.index_id() == 0 || i_pb.table_id() != entry.table_id ||
        i_pb.schema_name() != entry.schema_name || i_pb.index_name().empty() ||
        i_pb.key_columns_size() == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed index definition in Protobuf table metadata");
    }

    IndexCatalogEntry idx;
    idx.index_id = i_pb.index_id();
    idx.table_id = i_pb.table_id();
    idx.schema_name = i_pb.schema_name();
    idx.index_name = i_pb.index_name();
    idx.is_unique = i_pb.is_unique();
    idx.created_commit_ts = i_pb.created_commit_ts();
    idx.is_constraint = i_pb.is_constraint();
    idx.pending_commit_ts_stamp = i_pb.pending_commit_ts_stamp();
    idx.parent_index_id = i_pb.parent_index_id();
    switch (i_pb.access_method()) {
      case pb::INDEX_ACCESS_METHOD_BTREE:
        idx.access_method = IndexAccessMethod::BTREE;
        break;
      case pb::INDEX_ACCESS_METHOD_HNSW:
        idx.access_method = IndexAccessMethod::HNSW;
        break;
      case pb::INDEX_ACCESS_METHOD_BM25:
        idx.access_method = IndexAccessMethod::BM25;
        break;
      case pb::INDEX_ACCESS_METHOD_TRIGRAM:
        idx.access_method = IndexAccessMethod::TRIGRAM;
        break;
      case pb::INDEX_ACCESS_METHOD_GRAPH:
        idx.access_method = IndexAccessMethod::GRAPH;
        break;
      case pb::INDEX_ACCESS_METHOD_GIN:
        idx.access_method = IndexAccessMethod::GIN;
        break;
      case pb::INDEX_ACCESS_METHOD_GIST:
        idx.access_method = IndexAccessMethod::GIST;
        break;
      default:
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: unknown index access_method in Protobuf metadata");
    }
    // Validate that `oneof am_spec` matches `access_method` strictly so
    // corrupt or mismatched payloads cannot silently drop AM parameters.
    idx.sidecar_artifact_id = i_pb.sidecar_artifact_id();
    const pb::IndexCatalogEntryPb::AmSpecCase spec_case = i_pb.am_spec_case();
    if (idx.access_method == IndexAccessMethod::BTREE) {
      if (spec_case != pb::IndexCatalogEntryPb::AM_SPEC_NOT_SET) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: B-Tree index must not set am_spec in Protobuf metadata");
      }
    } else if (idx.access_method == IndexAccessMethod::HNSW) {
      if (spec_case != pb::IndexCatalogEntryPb::kHnsw) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: HNSW index requires am_spec.hnsw in Protobuf metadata");
      }
      const pb::HnswIndexSpecPb& h_pb = i_pb.hnsw();
      HnswIndexSpec spec;
      switch (h_pb.metric()) {
        case pb::VECTOR_METRIC_L2:
          spec.metric = VectorDistanceMetric::L2;
          break;
        case pb::VECTOR_METRIC_COSINE:
          spec.metric = VectorDistanceMetric::COSINE;
          break;
        case pb::VECTOR_METRIC_IP:
          spec.metric = VectorDistanceMetric::IP;
          break;
        default:
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: unknown HNSW metric in Protobuf metadata");
      }
      if (h_pb.m() < 2 || h_pb.m() > 100 || h_pb.ef_construction() < 4 ||
          h_pb.ef_construction() > 1000) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid HNSW parameters in Protobuf metadata");
      }
      spec.m = static_cast<uint16_t>(h_pb.m());
      spec.ef_construction = static_cast<uint16_t>(h_pb.ef_construction());
      switch (h_pb.quantization()) {
        case pb::VECTOR_QUANT_NONE:
          spec.quantization = VectorQuantization::NONE;
          break;
        case pb::VECTOR_QUANT_FP16:
          spec.quantization = VectorQuantization::FP16;
          break;
        case pb::VECTOR_QUANT_SQ8:
          spec.quantization = VectorQuantization::SQ8;
          break;
        case pb::VECTOR_QUANT_BQ:
          spec.quantization = VectorQuantization::BQ;
          break;
        default:
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: unknown HNSW quantization in Protobuf metadata");
      }
      idx.am_spec = std::make_shared<HnswIndexSpec>(spec);
    } else if (idx.access_method == IndexAccessMethod::BM25) {
      if (spec_case != pb::IndexCatalogEntryPb::kBm25) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: BM25 index requires am_spec.bm25 in Protobuf metadata");
      }
      const pb::Bm25IndexSpecPb& b_pb = i_pb.bm25();
      Bm25IndexSpec spec;
      switch (b_pb.tokenizer()) {
        case pb::TEXT_TOKENIZER_STANDARD:
          spec.tokenizer = TextTokenizerKind::STANDARD;
          break;
        case pb::TEXT_TOKENIZER_ENGLISH:
          spec.tokenizer = TextTokenizerKind::ENGLISH;
          break;
        case pb::TEXT_TOKENIZER_SIMPLE:
          spec.tokenizer = TextTokenizerKind::SIMPLE;
          break;
        case pb::TEXT_TOKENIZER_JIEBA:
          spec.tokenizer = TextTokenizerKind::JIEBA;
          break;
        default:
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: unknown BM25 tokenizer in Protobuf metadata");
      }
      if (!std::isfinite(b_pb.k1()) || b_pb.k1() < 0.0f || b_pb.k1() > 10.0f ||
          !std::isfinite(b_pb.b()) || b_pb.b() < 0.0f || b_pb.b() > 1.0f ||
          b_pb.field_weights_size() == 0 || b_pb.field_weights_size() > 8) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid BM25 parameters in Protobuf metadata");
      }
      spec.k1 = b_pb.k1();
      spec.b = b_pb.b();
      spec.field_weights.clear();
      spec.field_weights.reserve(
          static_cast<size_t>(b_pb.field_weights_size()));
      for (float w : b_pb.field_weights()) {
        if (!std::isfinite(w) || !(w > 0.0f) || w > 100.0f) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid BM25 field weight in Protobuf metadata");
        }
        spec.field_weights.push_back(w);
      }
      if (!spec.field_weights.empty() &&
          spec.field_weights.size() !=
              static_cast<size_t>(i_pb.key_columns_size())) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: BM25 field_weights count mismatch in Protobuf metadata");
      }
      idx.am_spec = std::make_shared<Bm25IndexSpec>(std::move(spec));
    } else if (idx.access_method == IndexAccessMethod::TRIGRAM) {
      if (spec_case != pb::IndexCatalogEntryPb::kTrigram) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: trigram index requires am_spec.trigram "
                             "in Protobuf metadata");
      }
      const pb::TrigramIndexSpecPb& t_pb = i_pb.trigram();
      if (t_pb.gram_size() != 2u && t_pb.gram_size() != 3u) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid trigram gram_size in Protobuf metadata");
      }
      if (t_pb.gram_size() == 2u && t_pb.cjk_bigram()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid trigram cjk_bigram with gram_size=2 in Protobuf "
            "metadata");
      }
      TrigramIndexSpec spec;
      spec.gram_size = static_cast<uint8_t>(t_pb.gram_size());
      spec.cjk_bigram = t_pb.cjk_bigram();
      idx.am_spec = std::make_shared<TrigramIndexSpec>(spec);
    } else if (idx.access_method == IndexAccessMethod::GRAPH) {
      if (spec_case != pb::IndexCatalogEntryPb::kGraph) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: graph index requires am_spec.graph in Protobuf metadata");
      }
      if (i_pb.key_columns_size() != 2) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: graph index must have exactly 2 key columns in Protobuf "
            "metadata");
      }
      const pb::GraphIndexSpecPb& g_pb = i_pb.graph();
      GraphIndexSpec spec;
      switch (g_pb.key_kind()) {
        case pb::GRAPH_NODE_KEY_INT64:
          spec.key_kind = GraphNodeKeyKind::INT64;
          break;
        case pb::GRAPH_NODE_KEY_UUID:
          spec.key_kind = GraphNodeKeyKind::UUID;
          break;
        case pb::GRAPH_NODE_KEY_TEXT:
          spec.key_kind = GraphNodeKeyKind::TEXT;
          break;
        default:
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: unknown graph key_kind in Protobuf metadata");
      }
      spec.directed = g_pb.directed();
      if (g_pb.has_weight_col()) {
        if (g_pb.weight_col_name().empty() ||
            !seen_col_ids.contains(g_pb.weight_col_id())) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid graph weight_col in Protobuf metadata");
        }
        spec.weight_col_id = g_pb.weight_col_id();
        spec.weight_col_name = g_pb.weight_col_name();
      }
      if (g_pb.has_label_col()) {
        if (g_pb.label_col_name().empty() ||
            !seen_col_ids.contains(g_pb.label_col_id())) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid graph label_col in Protobuf metadata");
        }
        spec.label_col_id = g_pb.label_col_id();
        spec.label_col_name = g_pb.label_col_name();
      }
      if (spec.weight_col_id.has_value() && spec.label_col_id.has_value() &&
          *spec.weight_col_id == *spec.label_col_id) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: graph weight_col and label_col collide in Protobuf "
            "metadata");
      }
      idx.am_spec = std::make_shared<GraphIndexSpec>(std::move(spec));
    } else if (idx.access_method == IndexAccessMethod::GIN) {
      if (spec_case != pb::IndexCatalogEntryPb::kGin ||
          i_pb.gin().opclass() > 1u) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: missing or invalid am_spec.gin in Protobuf metadata");
      }
      idx.am_spec = std::make_shared<GinIndexSpec>(
          static_cast<GinOpClassKind>(i_pb.gin().opclass()));
    } else if (idx.access_method == IndexAccessMethod::GIST) {
      if (spec_case != pb::IndexCatalogEntryPb::kSpatial ||
          i_pb.key_columns_size() != 1) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: missing am_spec.spatial or bad key "
                             "count in Protobuf");
      }
      const pb::SpatialIndexSpecPb& s_pb = i_pb.spatial();
      if (s_pb.opclass() > 0u ||
          s_pb.node_capacity() < kMinSpatialNodeCapacity ||
          s_pb.node_capacity() > kMaxSpatialNodeCapacity) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid GiST spatial parameters in Protobuf");
      }
      idx.am_spec = std::make_shared<SpatialIndexSpec>(
          static_cast<SpatialOpClassKind>(s_pb.opclass()),
          static_cast<uint16_t>(s_pb.node_capacity()));
    }

    idx.key_columns.reserve(static_cast<size_t>(i_pb.key_columns_size()));
    std::unordered_set<uint32_t> seen_cols;
    for (const pb::IndexColumnDefPb& kc_pb : i_pb.key_columns()) {
      IndexColumnDef kc;
      kc.is_desc = kc_pb.is_desc();
      if (kc_pb.is_expression()) {
        if (kc_pb.expr_sql().empty() || !kc_pb.has_expr_type()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: malformed expression key_column in Protobuf index "
              "metadata");
        }
        auto expr_type_res = ReadLogicalTypePb(kc_pb.expr_type());
        if (!expr_type_res.ok()) {
          return expr_type_res.status();
        }
        kc.is_expression = true;
        kc.expr_sql = kc_pb.expr_sql();
        kc.expr_type = std::move(expr_type_res).value();
        kc.referenced_col_ids.reserve(
            static_cast<size_t>(kc_pb.referenced_col_ids_size()));
        for (uint32_t ref_cid : kc_pb.referenced_col_ids()) {
          if (!seen_col_ids.contains(ref_cid)) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Catalog: expression key references unknown col_id in "
                "Protobuf index metadata");
          }
          kc.referenced_col_ids.push_back(ref_cid);
        }
      } else {
        if (kc_pb.col_idx() >= entry.columns.size() ||
            IsHiddenRowIdColumn(entry, kc_pb.col_idx()) ||
            !seen_cols.insert(kc_pb.col_idx()).second) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid key_column in Protobuf index metadata");
        }
        kc.col_idx = kc_pb.col_idx();
      }
      idx.key_columns.push_back(std::move(kc));
    }

    if (i_pb.has_predicate()) {
      if (i_pb.predicate_sql().empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: empty predicate_sql when has_predicate is set");
      }
      idx.predicate_sql = i_pb.predicate_sql();
      idx.predicate_ref_col_ids.reserve(
          static_cast<size_t>(i_pb.predicate_ref_col_ids_size()));
      for (uint32_t ref_cid : i_pb.predicate_ref_col_ids()) {
        if (!seen_col_ids.contains(ref_cid)) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: partial index predicate references unknown col_id in "
              "Protobuf index metadata");
        }
        idx.predicate_ref_col_ids.push_back(ref_cid);
      }
    }
    entry.indexes.push_back(std::move(idx));
  }

  // Validate CHECK constraints.
  entry.check_constraints.reserve(
      static_cast<size_t>(doc.check_constraints_size()));
  std::unordered_set<std::string> seen_check_names;
  for (const pb::CheckConstraintDefPb& ch_pb : doc.check_constraints()) {
    if (ch_pb.name().empty() || ch_pb.expr_sql().empty() ||
        !seen_check_names.insert(ch_pb.name()).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed CHECK constraint in Protobuf table metadata");
    }
    CheckConstraintDef chk;
    chk.name = ch_pb.name();
    chk.expr_sql = ch_pb.expr_sql();
    chk.created_commit_ts = ch_pb.created_commit_ts();
    chk.pending_commit_ts_stamp = ch_pb.pending_commit_ts_stamp();
    chk.is_inherited = ch_pb.is_inherited();
    entry.check_constraints.push_back(std::move(chk));
  }

  // Validate FOREIGN KEY constraints.
  entry.foreign_keys.reserve(static_cast<size_t>(doc.foreign_keys_size()));
  std::unordered_set<uint32_t> seen_fk_ids;
  std::unordered_set<std::string> seen_fk_names;
  uint32_t max_fk_id = 0;

  for (const pb::ForeignKeyConstraintDefPb& fk_pb : doc.foreign_keys()) {
    if (fk_pb.fk_id() == 0 || fk_pb.name().empty() ||
        fk_pb.ref_table_id() == 0 || fk_pb.col_ids_size() == 0 ||
        fk_pb.col_ids_size() != fk_pb.ref_col_ids_size() ||
        fk_pb.on_delete() >
            static_cast<uint32_t>(ForeignKeyAction::SET_DEFAULT) ||
        fk_pb.on_update() >
            static_cast<uint32_t>(ForeignKeyAction::SET_DEFAULT)) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: malformed FOREIGN KEY constraint in "
                           "Protobuf table metadata");
    }
    if (!seen_fk_ids.insert(fk_pb.fk_id()).second ||
        !seen_fk_names.insert(fk_pb.name()).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: duplicate FOREIGN KEY id or name in Protobuf table");
    }

    ForeignKeyConstraintDef fk;
    fk.fk_id = fk_pb.fk_id();
    fk.name = fk_pb.name();
    fk.ref_table_id = fk_pb.ref_table_id();
    fk.on_delete = static_cast<ForeignKeyAction>(fk_pb.on_delete());
    fk.on_update = static_cast<ForeignKeyAction>(fk_pb.on_update());
    fk.created_commit_ts = fk_pb.created_commit_ts();
    fk.pending_commit_ts_stamp = fk_pb.pending_commit_ts_stamp();
    fk.is_inherited = fk_pb.is_inherited();

    fk.col_ids.reserve(static_cast<size_t>(fk_pb.col_ids_size()));
    for (uint32_t cid : fk_pb.col_ids()) {
      const auto cidx = entry.FindColumnIndexById(cid);
      if (!cidx.has_value() || IsHiddenRowIdColumn(entry, *cidx)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: FOREIGN KEY references unknown or hidden col_id");
      }
      fk.col_ids.push_back(cid);
    }

    fk.ref_col_ids.reserve(static_cast<size_t>(fk_pb.ref_col_ids_size()));
    for (uint32_t rcid : fk_pb.ref_col_ids()) {
      fk.ref_col_ids.push_back(rcid);
    }

    max_fk_id = std::max(max_fk_id, fk.fk_id);
    entry.foreign_keys.push_back(std::move(fk));
  }

  const uint32_t min_next_fk_id =
      (max_fk_id == std::numeric_limits<uint32_t>::max()) ? max_fk_id
                                                          : (max_fk_id + 1u);
  entry.next_fk_id = std::max({uint32_t{1}, doc.next_fk_id(), min_next_fk_id});

  // Validate multi-column extended statistics definitions.
  entry.extended_stats.reserve(static_cast<size_t>(doc.extended_stats_size()));
  std::unordered_set<uint32_t> seen_stat_ids;
  for (const pb::ExtendedStatDefPb& e_pb : doc.extended_stats()) {
    if (e_pb.stat_id() == 0 || !seen_stat_ids.insert(e_pb.stat_id()).second ||
        e_pb.schema_name().empty() || e_pb.stat_name().empty() ||
        e_pb.kinds() == 0 || (e_pb.kinds() & ~uint32_t{kExtStatAll}) != 0 ||
        static_cast<size_t>(e_pb.col_ids_size()) < 2 ||
        static_cast<size_t>(e_pb.col_ids_size()) > kMaxExtendedStatColumns) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed extended_stats in Protobuf table metadata");
    }

    ExtendedStatDef def;
    def.stat_id = e_pb.stat_id();
    def.schema_name = e_pb.schema_name();
    def.stat_name = e_pb.stat_name();
    def.kinds = static_cast<uint8_t>(e_pb.kinds());
    def.col_ids.reserve(static_cast<size_t>(e_pb.col_ids_size()));

    for (int i = 0; i < e_pb.col_ids_size(); ++i) {
      const uint32_t cid = e_pb.col_ids(i);
      if (i > 0 && cid <= def.col_ids.back()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: col_ids must be strictly sorted in extended_stats");
      }
      if (!entry.FindColumnIndexById(cid).has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: extended_stats references unknown col_id");
      }
      def.col_ids.push_back(cid);
    }

    entry.extended_stats.push_back(std::move(def));
  }

  // Validate and load historical physical column-slot layouts for O(1)
  // `ALTER TABLE ADD/DROP COLUMN` row evolution.
  entry.schema_history.reserve(static_cast<size_t>(doc.schema_history_size()));
  std::unordered_set<uint16_t> seen_hist_versions;
  for (const pb::SchemaVersionEntryPb& h_pb : doc.schema_history()) {
    if (h_pb.schema_version() == 0 ||
        h_pb.schema_version() > RowCodec::kMaxSchemaVersion ||
        h_pb.physical_col_ids_size() == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed schema_history entry in Protobuf table metadata");
    }
    const uint16_t ver = static_cast<uint16_t>(h_pb.schema_version());
    if (!seen_hist_versions.insert(ver).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: duplicate schema_version in Protobuf schema_history");
    }

    SchemaVersionEntry hist;
    hist.schema_version = ver;
    hist.physical_col_ids.reserve(
        static_cast<size_t>(h_pb.physical_col_ids_size()));
    std::unordered_set<uint32_t> seen_phys_cids;
    for (uint32_t cid : h_pb.physical_col_ids()) {
      if (!seen_phys_cids.insert(cid).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: duplicate col_id in Protobuf schema_history entry");
      }
      hist.physical_col_ids.push_back(cid);
    }
    entry.schema_history.push_back(std::move(hist));
  }

  std::sort(entry.schema_history.begin(), entry.schema_history.end(),
            [](const SchemaVersionEntry& a, const SchemaVersionEntry& b) {
              return a.schema_version < b.schema_version;
            });

  // Validate and load physical storage generation history recorded by O(1)
  // `TRUNCATE TABLE` swaps so older MVCC snapshots resolve their pre-truncate
  // `storage_id`.
  entry.storage_history.reserve(
      static_cast<size_t>(doc.storage_history_size()));
  for (const pb::StorageGenerationEntryPb& g_pb : doc.storage_history()) {
    if (g_pb.storage_id() == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: storage_history entry has zero storage_id");
    }
    StorageGenerationEntry gen;
    gen.storage_id = g_pb.storage_id();
    gen.replaced_commit_ts = g_pb.replaced_commit_ts();
    gen.pending_commit_ts_stamp = g_pb.pending_commit_ts_stamp();
    entry.storage_history.push_back(gen);
  }

  // Deserialize declarative partitioning, lifecycle policy, and storage-tier
  // metadata (tags 23..27, 29..32), then validate and load columnar storage
  // metadata (tags 21, 28, 33) against populated columns, `is_partitioned`,
  // and `storage_tier`.
  if (Status st = ReadPartitionMetadataFromPb(doc, &entry); !st.ok()) {
    return st;
  }

  // Validate `sidecar_artifact_id` strictly AFTER `ReadPartitionMetadataFromPb`
  // so `entry.IsPartitionedParent()` accurately distinguishes zero-storage
  // partitioned parent templates from concrete sidecar indexes.
  for (const IndexCatalogEntry& idx : entry.indexes) {
    if (Status st =
            ValidateIndexSidecarArtifactId(idx, entry.IsPartitionedParent());
        !st.ok()) {
      return st;
    }
  }

  if (Status st = ReadColumnarMetadataFromPb(doc, &entry); !st.ok()) {
    return st;
  }

  // Pre-build the zero-allocation `evolution_layouts` cache deterministically
  // so every `TableCatalogEntry` loaded from disk or RYOW snapshots is ready
  // for `DecodeTableRow` / `ForEachTableRowCellEx`.
  entry.RefreshEvolutionLayouts();

  return entry;
}

}  // namespace rocksql::catalog_detail
