// =============================================================================
// catalog/catalog_codec.cpp — Protobuf Binary Catalog Serialization & Validation
// =============================================================================
//
// Encodes, decodes, and structurally validates all persistent catalog records
// using generated Protobuf bindings (`catalog/proto/catalog.pb.h`), keeping
// `protobuf::libprotobuf` strictly `PRIVATE` inside this translation unit.
//
// Binary `TableStats` Value Encoding:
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
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog_codec_internal.hpp"
#include "catalog/index_am.hpp"
#include "catalog/proto/catalog.pb.h"
#include "common/types/composite_codec.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "storage/key_codec.hpp"

namespace rocksql::catalog_detail {
namespace {

namespace pb = ::rocksql::catalog::pb;

// Parses a Protobuf message strictly from `raw_bytes`, rejecting truncated or
// malformed wire bytes without throwing exceptions.
template <typename MsgT>
Status ParseProtoStrict(std::string_view raw_bytes, const char* kind_name,
                        MsgT* out) {
  if (raw_bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: oversized Protobuf payload for ") + kind_name);
  }

  if (!out->ParseFromArray(raw_bytes.data(),
                           static_cast<int>(raw_bytes.size()))) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: corrupt Protobuf payload for ") + kind_name);
  }

  return Status::Ok();
}

template <typename MsgT>
Result<std::string> SerializeProtoStrict(const MsgT& msg,
                                         const char* kind_name) {
  std::string out;
  if (!msg.SerializeToString(&out)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: Protobuf serialization failed for ") + kind_name);
  }
  return out;
}

// =============================================================================
// LogicalType Protobuf Conversion & Structural Validation
// =============================================================================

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

void WriteLogicalTypePb(const LogicalType& type, pb::LogicalTypePb* out) {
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
    WriteLogicalTypePb(type.ArrayElemType(), out->mutable_elem_type());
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
        WriteLogicalTypePb(f.type, f_pb->mutable_type());
      }
    }
  }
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

// =============================================================================
// Binary StatValuePb Conversion & Validation
// =============================================================================

const ColumnDef* FindColumnById(const TableCatalogEntry& table,
                                uint32_t col_id) noexcept {
  for (const ColumnDef& col : table.columns) {
    if (col.col_id == col_id) {
      return &col;
    }
  }
  return nullptr;
}

Status ValidateStatNonNullValueType(const ColumnDef& col,
                                    std::string_view field_name,
                                    const Value& val) {
  if (val.IsNull()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: unexpected NULL value in '" +
                             std::string(field_name) + "' for column '" +
                             col.name + "'");
  }
  if (!(val.Type() == col.type)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: " + std::string(field_name) +
                             " type mismatch for column '" + col.name + "'");
  }
  return Status::Ok();
}

Status ValidateStatBoundaryValue(const ColumnDef& col,
                                 std::string_view field_name,
                                 std::optional<Value>* val) {
  if (!val->has_value()) {
    return Status::Ok();
  }
  if ((*val)->IsNull()) {
    val->reset();
    return Status::Ok();
  }
  return ValidateStatNonNullValueType(col, field_name, **val);
}

void WriteStatValuePb(const Value& val, pb::StatValuePb* out) {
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

Result<Value> ReadStatValuePb(const pb::StatValuePb& in, const ColumnDef& col,
                              std::string_view field_name, bool allow_null) {
  if (in.is_null()) {
    if (!allow_null) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: unexpected NULL StatValuePb in '" +
                               std::string(field_name) + "' for column '" +
                               col.name + "'");
    }
    return Value::Null(col.type);
  }

  switch (col.type.id) {
    case TypeId::BOOLEAN:
      if (in.data_case() != pb::StatValuePb::kBoolVal) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: expected bool_val in '" + std::string(field_name) + "'");
      }
      return Value::MakeBool(in.bool_val());

    case TypeId::INT4:
      if (in.data_case() != pb::StatValuePb::kInt32Val) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: expected int32_val in '" + std::string(field_name) + "'");
      }
      return Value::MakeInt4(in.int32_val());

    case TypeId::DATE:
      if (in.data_case() != pb::StatValuePb::kInt32Val) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: expected int32_val (DATE) in '" +
                                 std::string(field_name) + "'");
      }
      return Value::MakeDate(in.int32_val());

    case TypeId::INT8:
      if (in.data_case() != pb::StatValuePb::kInt64Val) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: expected int64_val in '" + std::string(field_name) + "'");
      }
      return Value::MakeInt8(in.int64_val());

    case TypeId::TIMESTAMP:
      if (in.data_case() != pb::StatValuePb::kInt64Val) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: expected int64_val (TIMESTAMP) in '" +
                                 std::string(field_name) + "'");
      }
      return Value::MakeTimestamp(in.int64_val());

    case TypeId::TIMESTAMPTZ:
      if (in.data_case() != pb::StatValuePb::kInt64Val) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: expected int64_val (TIMESTAMPTZ) in '" +
                                 std::string(field_name) + "'");
      }
      return Value::MakeTimestampTz(in.int64_val());

    case TypeId::FLOAT8:
      if (in.data_case() != pb::StatValuePb::kDoubleVal) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: expected double_val in '" +
                                 std::string(field_name) + "'");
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
    case TypeId::STRUCT: {
      if (in.data_case() != pb::StatValuePb::kBytesVal) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: expected bytes_val in '" + std::string(field_name) + "'");
      }
      return DecodeCellPayload(col.type, in.bytes_val());
    }

    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: invalid column type in TableStats");
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Catalog: unhandled column type in TableStats");
}

}  // namespace

void WriteLogicalTypePbShared(const LogicalType& type,
                              pb::LogicalTypePb* out) {
  WriteLogicalTypePb(type, out);
}

Result<LogicalType> ReadLogicalTypePbShared(const pb::LogicalTypePb& in) {
  return ReadLogicalTypePb(in);
}

void WriteStatValuePbShared(const Value& val, pb::StatValuePb* out) {
  WriteStatValuePb(val, out);
}

Result<Value> ReadStatValuePbWithType(const pb::StatValuePb& in,
                                      const LogicalType& type,
                                      std::string_view field_name,
                                      bool allow_null) {
  ColumnDef dummy_col;
  dummy_col.name = std::string(field_name);
  dummy_col.type = type;
  return ReadStatValuePb(in, dummy_col, field_name, allow_null);
}

// =============================================================================
// TableCatalogEntry Protobuf Serialization & Validation
// =============================================================================

Result<std::string> SerializeTableProto(const TableCatalogEntry& entry) {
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
    WriteLogicalTypePb(col.type, c_pb->mutable_type());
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
      WriteStatValuePb(*col.missing_default_value,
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
    if (idx.access_method == IndexAccessMethod::BTREE) {
      if (idx.am_spec != nullptr) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "B-Tree index \"{}\" must not carry a non-null IndexAmSpec",
            idx.index_name);
      }
    } else if (const HnswIndexSpec* hnsw_spec = idx.SpecAs<HnswIndexSpec>();
               hnsw_spec != nullptr) {
      pb::HnswIndexSpecPb* h_pb = i_pb->mutable_hnsw_spec();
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
      h_pb->set_artifact_id(idx.sidecar_artifact_id);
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
      pb::Bm25IndexSpecPb* b_pb = i_pb->mutable_bm25_spec();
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
      b_pb->set_artifact_id(idx.sidecar_artifact_id);
      for (float w : bm25_spec->field_weights) {
        b_pb->add_field_weights(w);
      }
    } else if (const TrigramIndexSpec* trigram_spec =
                   idx.SpecAs<TrigramIndexSpec>();
               trigram_spec != nullptr) {
      pb::TrigramIndexSpecPb* t_pb = i_pb->mutable_trigram_spec();
      t_pb->set_gram_size(trigram_spec->gram_size);
      t_pb->set_cjk_bigram(trigram_spec->cjk_bigram);
      t_pb->set_artifact_id(idx.sidecar_artifact_id);
    } else if (const GraphIndexSpec* graph_spec = idx.SpecAs<GraphIndexSpec>();
               graph_spec != nullptr) {
      pb::GraphIndexSpecPb* g_pb = i_pb->mutable_graph_spec();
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
      g_pb->set_artifact_id(idx.sidecar_artifact_id);
    } else if (const GinIndexSpec* gin_spec = idx.SpecAs<GinIndexSpec>();
               gin_spec != nullptr) {
      i_pb->mutable_gin_spec()->set_opclass(
          static_cast<uint32_t>(gin_spec->opclass));
    } else if (const SpatialIndexSpec* spatial_spec =
                   idx.SpecAs<SpatialIndexSpec>();
               spatial_spec != nullptr) {
      pb::SpatialIndexSpecPb* s_pb = i_pb->mutable_spatial_spec();
      s_pb->set_opclass(static_cast<uint32_t>(spatial_spec->opclass));
      s_pb->set_node_capacity(spatial_spec->node_capacity);
      s_pb->set_artifact_id(idx.sidecar_artifact_id);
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
        WriteLogicalTypePb(kc.expr_type, kc_pb->mutable_expr_type());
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

  // Persist current physical `storage_id` (`0` = identity `table_id`) and any
  // MVCC `storage_history` entries created by O(1) `TRUNCATE TABLE`.
  doc.set_storage_id(entry.storage_id);
  for (const StorageGenerationEntry& gen : entry.storage_history) {
    pb::StorageGenerationEntryPb* g_pb = doc.add_storage_history();
    g_pb->set_storage_id(gen.storage_id);
    g_pb->set_replaced_commit_ts(gen.replaced_commit_ts);
    g_pb->set_pending_commit_ts_stamp(gen.pending_commit_ts_stamp);
  }

  // Persist optional native PAX columnar replica configuration (tag 21).
  // Partitioned parents, `TIERED` concrete partitions without an active hot
  // async replica, and `APPEND_ONLY` (`USING pax`) tables carry config-only
  // options (`order_by`, `compression`, `row_group_target_rows`,
  // `hot_replica`) with `replica_id == 0`; concrete `REPLICA` tables require a
  // non-zero monotonic `replica_id`.
  if (entry.columnar_replica.has_value()) {
    const ColumnarReplicaSpec& spec = *entry.columnar_replica;
    const bool allow_zero_replica_id =
        entry.is_partitioned ||
        entry.columnar_mode == ColumnarStorageMode::TIERED ||
        entry.columnar_mode == ColumnarStorageMode::APPEND_ONLY;
    if ((!allow_zero_replica_id && spec.replica_id == 0) ||
        spec.row_group_target_rows == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid columnar_replica spec for Protobuf serialization");
    }
    pb::ColumnarReplicaSpecPb* r_pb = doc.mutable_columnar_replica();
    r_pb->set_replica_id(spec.replica_id);
    r_pb->set_state(static_cast<pb::ColumnarReplicaStatePb>(spec.state));
    r_pb->set_row_group_target_rows(spec.row_group_target_rows);
    r_pb->set_compression(
        static_cast<pb::ColumnarCompressionPb>(spec.compression));
    r_pb->set_auto_managed(spec.auto_managed);
  }

  // Persist non-default per-table TOAST storage options (tag 22).
  if (entry.toast_options != ToastStorageOptions{}) {
    pb::ToastStorageOptionsPb* t_pb = doc.mutable_toast_options();
    t_pb->set_toast_threshold(entry.toast_options.toast_threshold);
    t_pb->set_compression(
        static_cast<pb::ToastCompressionPb>(entry.toast_options.compression));
  }

  // Persist declarative partitioning, lifecycle policy, and 3-mode columnar
  // storage metadata (tags 23..31 and ColumnarReplicaSpecPb tags 6..8).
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

  if (doc.has_columnar_replica()) {
    const pb::ColumnarReplicaSpecPb& r_pb = doc.columnar_replica();
    const bool allow_zero_replica_id =
        doc.is_partitioned() ||
        doc.columnar_mode() == pb::COLUMNAR_MODE_TIERED ||
        doc.columnar_mode() == pb::COLUMNAR_MODE_APPEND_ONLY;
    if (!allow_zero_replica_id && r_pb.replica_id() == 0) {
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
    if (!pb::ColumnarCompressionPb_IsValid(r_pb.compression())) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: unsupported columnar_replica compression in Protobuf table "
          "metadata");
    }
    if (r_pb.row_group_target_rows() == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: columnar_replica has zero row_group_target_rows in "
          "Protobuf table metadata");
    }

    ColumnarReplicaSpec spec;
    spec.replica_id = r_pb.replica_id();
    spec.state = static_cast<ColumnarReplicaState>(r_pb.state());
    spec.row_group_target_rows = r_pb.row_group_target_rows();
    spec.compression = static_cast<ColumnarCompression>(r_pb.compression());
    spec.auto_managed = r_pb.auto_managed();
    entry.columnar_replica = spec;
  }

  if (doc.has_toast_options()) {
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
      auto mv_res = ReadStatValuePb(c_pb.missing_default_value(), col,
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
    if (idx.access_method == IndexAccessMethod::HNSW) {
      if (!i_pb.has_hnsw_spec()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: HNSW index missing hnsw_spec in Protobuf metadata");
      }
      const pb::HnswIndexSpecPb& h_pb = i_pb.hnsw_spec();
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
      idx.sidecar_artifact_id = h_pb.artifact_id();
      idx.am_spec = std::make_shared<HnswIndexSpec>(spec);
    } else if (idx.access_method == IndexAccessMethod::BM25) {
      if (!i_pb.has_bm25_spec()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: BM25 index missing bm25_spec in Protobuf metadata");
      }
      const pb::Bm25IndexSpecPb& b_pb = i_pb.bm25_spec();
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
      idx.sidecar_artifact_id = b_pb.artifact_id();
      idx.am_spec = std::make_shared<Bm25IndexSpec>(std::move(spec));
    } else if (idx.access_method == IndexAccessMethod::TRIGRAM) {
      if (!i_pb.has_trigram_spec()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: trigram index missing trigram_spec in Protobuf metadata");
      }
      const pb::TrigramIndexSpecPb& t_pb = i_pb.trigram_spec();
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
      idx.sidecar_artifact_id = t_pb.artifact_id();
      idx.am_spec = std::make_shared<TrigramIndexSpec>(spec);
    } else if (idx.access_method == IndexAccessMethod::GRAPH) {
      if (!i_pb.has_graph_spec()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: graph index missing graph_spec in Protobuf metadata");
      }
      if (i_pb.key_columns_size() != 2) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: graph index must have exactly 2 key columns in Protobuf "
            "metadata");
      }
      const pb::GraphIndexSpecPb& g_pb = i_pb.graph_spec();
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
      idx.sidecar_artifact_id = g_pb.artifact_id();
      idx.am_spec = std::make_shared<GraphIndexSpec>(std::move(spec));
    } else if (idx.access_method == IndexAccessMethod::GIN) {
      if (!i_pb.has_gin_spec() || i_pb.gin_spec().opclass() > 1u) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: missing or invalid gin_spec in Protobuf metadata");
      }
      idx.am_spec = std::make_shared<GinIndexSpec>(
          static_cast<GinOpClassKind>(i_pb.gin_spec().opclass()));
    } else if (idx.access_method == IndexAccessMethod::GIST) {
      if (!i_pb.has_spatial_spec() || i_pb.key_columns_size() != 1) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: missing spatial_spec or bad key count in Protobuf");
      }
      const pb::SpatialIndexSpecPb& s_pb = i_pb.spatial_spec();
      if (s_pb.opclass() > 0u ||
          s_pb.node_capacity() < kMinSpatialNodeCapacity ||
          s_pb.node_capacity() > kMaxSpatialNodeCapacity) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid GiST spatial_spec parameters in Protobuf");
      }
      idx.sidecar_artifact_id = s_pb.artifact_id();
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

  // Deserialize declarative partitioning, lifecycle policy, and 3-mode
  // columnar storage metadata (tags 23..31 and ColumnarReplicaSpecPb 6..8).
  if (Status st = ReadPartitionMetadataFromPb(doc, &entry); !st.ok()) {
    return st;
  }

  // Pre-build the zero-allocation `evolution_layouts` cache deterministically
  // so every `TableCatalogEntry` loaded from disk or RYOW snapshots is ready
  // for `DecodeTableRow` / `ForEachTableRowCellEx`.
  entry.RefreshEvolutionLayouts();

  return entry;
}

// =============================================================================
// Optimizer TableStats Validation & Binary Protobuf Serialization
// =============================================================================

namespace {

// Validates and normalizes one `ColumnStats` payload against `col` (shared
// between base-table `column_stats` and expression-index `expr_key_stats`).
Status ValidateAndNormalizeSingleColumnStats(const ColumnStats& cs,
                                             const ColumnDef& col,
                                             ColumnStats* out_clean) {
  if (!std::isfinite(cs.null_frac) || cs.null_frac < 0.0 ||
      cs.null_frac > 1.0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: invalid null_frac in ColumnStats");
  }
  if (cs.avg_width < 0 || cs.avg_width > kMaxColumnAvgWidthBytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: out-of-range avg_width in ColumnStats");
  }

  ColumnStats clean_cs = cs;
  if (Status st = ValidateStatBoundaryValue(col, "min_val", &clean_cs.min_val);
      !st.ok()) {
    return st;
  }
  if (Status st = ValidateStatBoundaryValue(col, "max_val", &clean_cs.max_val);
      !st.ok()) {
    return st;
  }

  if (clean_cs.mcv.size() > kMaxMcvEntries) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: mcv size exceeds kMaxMcvEntries for column '" + col.name +
            "'");
  }

  const double non_null_budget = std::clamp(1.0 - clean_cs.null_frac, 0.0, 1.0);
  if (!clean_cs.mcv.empty() && non_null_budget <= 0.0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: non-empty mcv with null_frac == 1.0 for column '" + col.name +
            "'");
  }

  std::unordered_set<std::string> seen_mcv_keys;
  seen_mcv_keys.reserve(clean_cs.mcv.size());
  std::vector<std::pair<McvEntry, std::string>> keyed_mcv;
  keyed_mcv.reserve(clean_cs.mcv.size());
  double mcv_freq_sum = 0.0;
  std::string enc_key;

  for (const McvEntry& entry : clean_cs.mcv) {
    if (Status st = ValidateStatNonNullValueType(col, "mcv", entry.value);
        !st.ok()) {
      return st;
    }
    if (!std::isfinite(entry.freq) || entry.freq <= 0.0 || entry.freq > 1.0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: invalid mcv frequency for column '" +
                               col.name + "'");
    }

    enc_key.clear();
    KeyCodec::EncodeValueAsc(entry.value, &enc_key);
    if (!seen_mcv_keys.insert(enc_key).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: duplicate canonical mcv value for column '" +
                               col.name + "'");
    }
    mcv_freq_sum += entry.freq;
    keyed_mcv.emplace_back(entry, enc_key);
  }

  if (mcv_freq_sum > non_null_budget + 1e-6) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: mcv frequencies exceed non-null fraction for column '" +
            col.name + "'");
  }

  std::sort(keyed_mcv.begin(), keyed_mcv.end(),
            [](const auto& a, const auto& b) {
              if (a.first.freq != b.first.freq) {
                return a.first.freq > b.first.freq;
              }
              return a.second < b.second;
            });
  clean_cs.mcv.clear();
  clean_cs.mcv.reserve(keyed_mcv.size());
  for (auto& [entry, key] : keyed_mcv) {
    (void)key;
    clean_cs.mcv.push_back(std::move(entry));
  }

  if (mcv_freq_sum > non_null_budget && mcv_freq_sum > 0.0) {
    const double scale = non_null_budget / mcv_freq_sum;
    for (McvEntry& entry : clean_cs.mcv) {
      entry.freq *= scale;
    }
  }

  if (!clean_cs.histogram_bounds.empty()) {
    if (clean_cs.histogram_bounds.size() < 2 ||
        clean_cs.histogram_bounds.size() > kMaxHistogramBuckets + 1) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid histogram_bounds size for column '" + col.name +
              "'");
    }

    std::string prev_key;
    for (size_t i = 0; i < clean_cs.histogram_bounds.size(); ++i) {
      if (Status st = ValidateStatNonNullValueType(
              col, "histogram_bounds", clean_cs.histogram_bounds[i]);
          !st.ok()) {
        return st;
      }
      enc_key.clear();
      KeyCodec::EncodeValueAsc(clean_cs.histogram_bounds[i], &enc_key);
      if (i > 0 && enc_key < prev_key) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: histogram_bounds not sorted in ascending canonical "
            "order for column '" +
                col.name + "'");
      }
      prev_key = enc_key;
    }
  }

  if (clean_cs.jsonb_stats.has_value()) {
    const JsonbColumnStats& js = *clean_cs.jsonb_stats;
    constexpr size_t kMaxJsonbTopEntries = 128;
    if (!std::isfinite(js.avg_keys_per_doc) || js.avg_keys_per_doc < 0.0 ||
        !std::isfinite(js.default_unseen_key_freq) ||
        js.default_unseen_key_freq < 0.0 || js.default_unseen_key_freq > 1.0 ||
        !std::isfinite(js.default_unseen_path_val_freq) ||
        js.default_unseen_path_val_freq < 0.0 ||
        js.default_unseen_path_val_freq > 1.0 ||
        js.top_keys.size() > kMaxJsonbTopEntries ||
        js.top_path_vals.size() > kMaxJsonbTopEntries) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid jsonb_stats metadata for column '" + col.name +
              "'");
    }
    for (size_t i = 0; i < js.top_keys.size(); ++i) {
      if (!std::isfinite(js.top_keys[i].freq) || js.top_keys[i].freq < 0.0 ||
          js.top_keys[i].freq > 1.0 ||
          (i > 0 && js.top_keys[i].key <= js.top_keys[i - 1].key)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid or unsorted jsonb_stats.top_keys for column '" +
                col.name + "'");
      }
    }
    for (size_t i = 0; i < js.top_path_vals.size(); ++i) {
      if (!std::isfinite(js.top_path_vals[i].freq) ||
          js.top_path_vals[i].freq < 0.0 || js.top_path_vals[i].freq > 1.0 ||
          (i > 0 &&
           js.top_path_vals[i].path_hash <= js.top_path_vals[i - 1].path_hash)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid or unsorted jsonb_stats.top_path_vals for "
            "column '" +
                col.name + "'");
      }
    }
  }

  if (clean_cs.spatial_stats.has_value()) {
    const SpatialColumnStats& ss = *clean_cs.spatial_stats;
    auto valid_bbox = [](const BBox2D& b) noexcept {
      return std::isfinite(b.min_x) && std::isfinite(b.min_y) &&
             std::isfinite(b.max_x) && std::isfinite(b.max_y) &&
             b.min_x <= b.max_x && b.min_y <= b.max_y;
    };
    bool ok = (col.type.id == TypeId::GEOMETRY) &&
              (ss.uniform_srid == -1 || IsValidGeometrySrid(ss.uniform_srid));
    if (ok && ss.sampled_non_empty == 0u) {
      ok = (ss.grid_nx == 0u && ss.grid_ny == 0u && ss.cell_counts.empty() &&
            ss.avg_bbox_width == 0.0 && ss.avg_bbox_height == 0.0 &&
            ss.grid_extent == BBox2D{} && ss.observed_extent == BBox2D{});
    } else if (ok) {
      ok = valid_bbox(ss.grid_extent) && valid_bbox(ss.observed_extent) &&
           ss.grid_nx >= 1u && ss.grid_nx <= kMaxSpatialGridDim &&
           ss.grid_ny >= 1u && ss.grid_ny <= kMaxSpatialGridDim &&
           ss.cell_counts.size() ==
               static_cast<size_t>(ss.grid_nx) *
                   static_cast<size_t>(ss.grid_ny) &&
           std::isfinite(ss.avg_bbox_width) && ss.avg_bbox_width >= 0.0 &&
           std::isfinite(ss.avg_bbox_height) && ss.avg_bbox_height >= 0.0;
      if (ok) {
        for (float c : ss.cell_counts) {
          if (!std::isfinite(c) || c < 0.0f) {
            ok = false;
            break;
          }
        }
      }
    }
    if (!ok) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid spatial_stats metadata for column '" + col.name +
              "'");
    }
  }

  *out_clean = std::move(clean_cs);
  return Status::Ok();
}

void WriteColumnStatsPb(const ColumnStats& cs, pb::ColumnStatsPb* cs_pb) {
  cs_pb->set_col_id(cs.col_id);
  cs_pb->set_null_frac(cs.null_frac);
  cs_pb->set_ndv(cs.ndv);
  if (cs.min_val.has_value() && !cs.min_val->IsNull()) {
    WriteStatValuePb(*cs.min_val, cs_pb->mutable_min_val());
  }
  if (cs.max_val.has_value() && !cs.max_val->IsNull()) {
    WriteStatValuePb(*cs.max_val, cs_pb->mutable_max_val());
  }
  for (const McvEntry& m : cs.mcv) {
    pb::McvEntryPb* m_pb = cs_pb->add_mcv();
    WriteStatValuePb(m.value, m_pb->mutable_value());
    m_pb->set_freq(m.freq);
  }
  for (const Value& b : cs.histogram_bounds) {
    WriteStatValuePb(b, cs_pb->add_histogram_bounds());
  }
  cs_pb->set_avg_width(cs.avg_width);
  if (cs.jsonb_stats.has_value()) {
    const JsonbColumnStats& js = *cs.jsonb_stats;
    pb::JsonbColumnStatsPb* j_pb = cs_pb->mutable_jsonb_stats();
    j_pb->set_sampled_docs(js.sampled_docs);
    j_pb->set_avg_keys_per_doc(js.avg_keys_per_doc);
    j_pb->set_default_unseen_key_freq(js.default_unseen_key_freq);
    j_pb->set_default_unseen_path_val_freq(js.default_unseen_path_val_freq);
    for (const JsonbKeyFreq& kf : js.top_keys) {
      pb::JsonbKeyFreqPb* kf_pb = j_pb->add_top_keys();
      kf_pb->set_key(kf.key);
      kf_pb->set_freq(kf.freq);
    }
    for (const JsonbPathValFreq& pf : js.top_path_vals) {
      pb::JsonbPathValFreqPb* pf_pb = j_pb->add_top_path_vals();
      pf_pb->set_path_hash(pf.path_hash);
      pf_pb->set_freq(pf.freq);
    }
  }
  if (cs.spatial_stats.has_value()) {
    const SpatialColumnStats& ss = *cs.spatial_stats;
    pb::SpatialColumnStatsPb* s_pb = cs_pb->mutable_spatial_stats();
    s_pb->set_sampled_non_empty(ss.sampled_non_empty);
    s_pb->set_sampled_empty(ss.sampled_empty);
    s_pb->set_extent_min_x(ss.grid_extent.min_x);
    s_pb->set_extent_min_y(ss.grid_extent.min_y);
    s_pb->set_extent_max_x(ss.grid_extent.max_x);
    s_pb->set_extent_max_y(ss.grid_extent.max_y);
    s_pb->set_observed_min_x(ss.observed_extent.min_x);
    s_pb->set_observed_min_y(ss.observed_extent.min_y);
    s_pb->set_observed_max_x(ss.observed_extent.max_x);
    s_pb->set_observed_max_y(ss.observed_extent.max_y);
    s_pb->set_grid_nx(ss.grid_nx);
    s_pb->set_grid_ny(ss.grid_ny);
    for (float c : ss.cell_counts) {
      s_pb->add_cell_counts(c);
    }
    s_pb->set_avg_bbox_width(ss.avg_bbox_width);
    s_pb->set_avg_bbox_height(ss.avg_bbox_height);
    s_pb->set_uniform_srid(ss.uniform_srid);
  }
}

Result<ColumnStats> ReadColumnStatsPb(const pb::ColumnStatsPb& cs_pb,
                                      const ColumnDef& col) {
  ColumnStats cs;
  cs.col_id = cs_pb.col_id();
  cs.null_frac = cs_pb.null_frac();
  cs.ndv = cs_pb.ndv();
  cs.avg_width = cs_pb.avg_width();

  if (cs_pb.has_min_val()) {
    auto v = ReadStatValuePb(cs_pb.min_val(), col, "min_val",
                             /*allow_null=*/false);
    if (!v.ok()) {
      return v.status();
    }
    cs.min_val = std::move(v).value();
  }
  if (cs_pb.has_max_val()) {
    auto v = ReadStatValuePb(cs_pb.max_val(), col, "max_val",
                             /*allow_null=*/false);
    if (!v.ok()) {
      return v.status();
    }
    cs.max_val = std::move(v).value();
  }

  cs.mcv.reserve(static_cast<size_t>(cs_pb.mcv_size()));
  for (const pb::McvEntryPb& m_pb : cs_pb.mcv()) {
    if (!m_pb.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: missing value in Protobuf MCV entry");
    }
    auto v = ReadStatValuePb(m_pb.value(), col, "mcv", /*allow_null=*/false);
    if (!v.ok()) {
      return v.status();
    }
    cs.mcv.push_back(McvEntry{std::move(v).value(), m_pb.freq()});
  }

  cs.histogram_bounds.reserve(
      static_cast<size_t>(cs_pb.histogram_bounds_size()));
  for (const pb::StatValuePb& b_pb : cs_pb.histogram_bounds()) {
    auto v = ReadStatValuePb(b_pb, col, "histogram_bounds",
                             /*allow_null=*/false);
    if (!v.ok()) {
      return v.status();
    }
    cs.histogram_bounds.push_back(std::move(v).value());
  }

  if (cs_pb.has_jsonb_stats()) {
    const pb::JsonbColumnStatsPb& j_pb = cs_pb.jsonb_stats();
    JsonbColumnStats js;
    js.sampled_docs = j_pb.sampled_docs();
    js.avg_keys_per_doc = j_pb.avg_keys_per_doc();
    js.default_unseen_key_freq = j_pb.default_unseen_key_freq();
    js.default_unseen_path_val_freq = j_pb.default_unseen_path_val_freq();
    js.top_keys.reserve(static_cast<size_t>(j_pb.top_keys_size()));
    for (const pb::JsonbKeyFreqPb& kf : j_pb.top_keys()) {
      js.top_keys.push_back(JsonbKeyFreq{kf.key(), kf.freq()});
    }
    js.top_path_vals.reserve(static_cast<size_t>(j_pb.top_path_vals_size()));
    for (const pb::JsonbPathValFreqPb& pf : j_pb.top_path_vals()) {
      js.top_path_vals.push_back(JsonbPathValFreq{pf.path_hash(), pf.freq()});
    }
    cs.jsonb_stats = std::move(js);
  }

  if (cs_pb.has_spatial_stats()) {
    const pb::SpatialColumnStatsPb& s_pb = cs_pb.spatial_stats();
    constexpr int kMaxSpatialCells =
        static_cast<int>(kMaxSpatialGridDim * kMaxSpatialGridDim);
    // Reject oversized cell arrays before allocating to guard against corrupt
    // payloads triggering excessive memory allocation on startup.
    if (s_pb.cell_counts_size() > kMaxSpatialCells) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: spatial_stats cell_counts exceeds maximum for column '" +
              col.name + "'");
    }
    SpatialColumnStats ss;
    ss.sampled_non_empty = s_pb.sampled_non_empty();
    ss.sampled_empty = s_pb.sampled_empty();
    ss.grid_extent = BBox2D{s_pb.extent_min_x(), s_pb.extent_min_y(),
                            s_pb.extent_max_x(), s_pb.extent_max_y()};
    ss.observed_extent = BBox2D{s_pb.observed_min_x(), s_pb.observed_min_y(),
                                s_pb.observed_max_x(), s_pb.observed_max_y()};
    ss.grid_nx = s_pb.grid_nx();
    ss.grid_ny = s_pb.grid_ny();
    ss.cell_counts.assign(s_pb.cell_counts().begin(), s_pb.cell_counts().end());
    ss.avg_bbox_width = s_pb.avg_bbox_width();
    ss.avg_bbox_height = s_pb.avg_bbox_height();
    ss.uniform_srid = s_pb.uniform_srid();
    cs.spatial_stats = std::move(ss);
  }

  return cs;
}

}  // namespace

Status ValidateAndNormalizeTableStats(const TableStats& stats,
                                      const TableCatalogEntry& table,
                                      TableStats* out_normalized) {
  TableStats normalized;
  normalized.table_id = stats.table_id;
  normalized.row_count = stats.row_count;
  normalized.column_stats.reserve(stats.column_stats.size());

  std::unordered_set<uint32_t> seen_col_ids;
  seen_col_ids.reserve(stats.column_stats.size());

  for (const ColumnStats& cs : stats.column_stats) {
    const ColumnDef* col = FindColumnById(table, cs.col_id);
    if (col == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: stats reference unknown col_id " +
                               std::to_string(cs.col_id) + " on table " +
                               std::to_string(table.table_id));
    }
    if (!seen_col_ids.insert(cs.col_id).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: duplicate col_id " +
                               std::to_string(cs.col_id) + " in TableStats");
    }

    ColumnStats clean_cs;
    if (Status st = ValidateAndNormalizeSingleColumnStats(cs, *col, &clean_cs);
        !st.ok()) {
      return st;
    }

    normalized.column_stats.push_back(std::move(clean_cs));
  }

  // Validate and normalize optional multi-column `extended_stats` payloads.
  std::unordered_map<uint32_t, const ExtendedStatDef*> live_ext_defs;
  live_ext_defs.reserve(table.extended_stats.size());
  for (const ExtendedStatDef& def : table.extended_stats) {
    live_ext_defs.emplace(def.stat_id, &def);
  }

  std::unordered_set<uint32_t> seen_ext_stat_ids;
  for (const ExtendedStatData& ext : stats.extended_stats) {
    const auto def_it = live_ext_defs.find(ext.stat_id);
    if (def_it == live_ext_defs.end() ||
        def_it->second->col_ids != ext.col_ids) {
      continue;
    }
    if (!seen_ext_stat_ids.insert(ext.stat_id).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: duplicate extended stat_id in TableStats");
    }

    const ExtendedStatDef& def = *def_it->second;
    std::unordered_set<uint32_t> allowed_cids(def.col_ids.begin(),
                                              def.col_ids.end());

    ExtendedStatData clean_ext;
    clean_ext.stat_id = ext.stat_id;
    clean_ext.col_ids = def.col_ids;

    for (const NdistinctEntry& nd : ext.ndistinct) {
      if (nd.col_ids.size() < 2 || nd.col_ids.size() > def.col_ids.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid col_ids size in extended ndistinct entry");
      }
      for (size_t i = 0; i < nd.col_ids.size(); ++i) {
        if (!allowed_cids.contains(nd.col_ids[i]) ||
            (i > 0 && nd.col_ids[i] <= nd.col_ids[i - 1])) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid or unsorted col_ids in extended ndistinct");
        }
      }
      NdistinctEntry clean_nd = nd;
      if (normalized.row_count > 0 && clean_nd.ndv > normalized.row_count) {
        clean_nd.ndv = normalized.row_count;
      }
      clean_ext.ndistinct.push_back(std::move(clean_nd));
    }

    if (ext.dependencies.size() > kMaxDependencyEntries) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: extended dependencies entry count exceeds limit");
    }
    for (const DependencyEntry& dep : ext.dependencies) {
      if (dep.det_col_ids.empty() ||
          dep.det_col_ids.size() > kMaxDependencyDeterminantCols ||
          !allowed_cids.contains(dep.dep_col_id)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: invalid columns in extended dependency entry");
      }
      for (size_t i = 0; i < dep.det_col_ids.size(); ++i) {
        if (!allowed_cids.contains(dep.det_col_ids[i]) ||
            dep.det_col_ids[i] == dep.dep_col_id ||
            (i > 0 && dep.det_col_ids[i] <= dep.det_col_ids[i - 1])) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: invalid determinant in extended dependency entry");
        }
      }
      if (!std::isfinite(dep.degree) || dep.degree < 0.0 || dep.degree > 1.0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: out-of-range degree in extended dependency entry");
      }
      clean_ext.dependencies.push_back(dep);
    }

    if (ext.mcv.size() > kMaxMultiColMcvEntries) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: extended MCV entry count exceeds limit");
    }
    double mcv_sum = 0.0;
    for (const MultiColMcvEntry& m : ext.mcv) {
      if (m.values.size() != def.col_ids.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Catalog: extended MCV tuple arity mismatch");
      }
      if (!std::isfinite(m.freq) || m.freq <= 0.0 || m.freq > 1.0 ||
          !std::isfinite(m.base_freq) || m.base_freq < 0.0 ||
          m.base_freq > 1.0) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: out-of-range frequency in extended MCV entry");
      }
      for (size_t i = 0; i < def.col_ids.size(); ++i) {
        if (m.values[i].IsNull()) {
          continue;
        }
        const ColumnDef* col = FindColumnById(table, def.col_ids[i]);
        if (col == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Catalog: extended MCV references unknown col_id");
        }
        if (Status st =
                ValidateStatNonNullValueType(*col, "extended_mcv", m.values[i]);
            !st.ok()) {
          return st;
        }
      }
      mcv_sum += m.freq;
      clean_ext.mcv.push_back(m);
    }
    if (mcv_sum > 1.0 && mcv_sum > 0.0) {
      const double scale = 1.0 / mcv_sum;
      for (MultiColMcvEntry& m : clean_ext.mcv) {
        m.freq *= scale;
      }
    }

    normalized.extended_stats.push_back(std::move(clean_ext));
  }

  // Validate and normalize optional per-index statistics (`index_stats`) for
  // expression and partial indexes. Silently skip orphaned entries whose index
  // was dropped since the last `ANALYZE`.
  std::unordered_map<uint32_t, const IndexCatalogEntry*> live_indexes;
  live_indexes.reserve(table.indexes.size());
  for (const IndexCatalogEntry& idx : table.indexes) {
    live_indexes.emplace(idx.index_id, &idx);
  }

  std::unordered_set<uint32_t> seen_idx_stat_ids;
  for (const IndexStats& is : stats.index_stats) {
    const auto idx_it = live_indexes.find(is.index_id);
    if (idx_it == live_indexes.end()) {
      continue;
    }
    if (!seen_idx_stat_ids.insert(is.index_id).second) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: duplicate index_id in TableStats");
    }
    if (!std::isfinite(is.indexed_frac) || is.indexed_frac < 0.0 ||
        is.indexed_frac > 1.0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: invalid indexed_frac in IndexStats");
    }

    const IndexCatalogEntry& live_idx = *idx_it->second;
    IndexStats clean_is;
    clean_is.index_id = is.index_id;
    clean_is.indexed_row_count = is.indexed_row_count;
    clean_is.indexed_frac = is.indexed_frac;

    std::unordered_set<uint32_t> seen_key_pos;
    for (const ColumnStats& ecs : is.expr_key_stats) {
      const uint32_t key_pos = ecs.col_id;
      if (key_pos >= live_idx.key_columns.size() ||
          !live_idx.key_columns[key_pos].is_expression) {
        continue;
      }
      if (!seen_key_pos.insert(key_pos).second) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: duplicate expression key_pos in IndexStats");
      }

      ColumnDef synth_col(key_pos, live_idx.index_name,
                          live_idx.key_columns[key_pos].expr_type,
                          /*is_nullable=*/true);
      ColumnStats clean_ecs;
      if (Status st =
              ValidateAndNormalizeSingleColumnStats(ecs, synth_col, &clean_ecs);
          !st.ok()) {
        return st;
      }
      clean_is.expr_key_stats.push_back(std::move(clean_ecs));
    }

    normalized.index_stats.push_back(std::move(clean_is));
  }

  // Populate pre-encoded canonical summary keys and the O(1) column-id index
  // once so every downstream consumer reads immutable caches with zero work.
  normalized.BuildEncodedCaches();

  *out_normalized = std::move(normalized);
  return Status::Ok();
}

Result<std::string> SerializeTableStatsProto(const TableStats& stats) {
  pb::TableStatsPb doc;
  doc.set_table_id(stats.table_id);
  doc.set_row_count(stats.row_count);

  for (const ColumnStats& cs : stats.column_stats) {
    WriteColumnStatsPb(cs, doc.add_column_stats());
  }

  for (const ExtendedStatData& ext : stats.extended_stats) {
    pb::ExtendedStatDataPb* e_pb = doc.add_extended_stats();
    e_pb->set_stat_id(ext.stat_id);
    for (uint32_t cid : ext.col_ids) {
      e_pb->add_col_ids(cid);
    }
    for (const NdistinctEntry& nd : ext.ndistinct) {
      pb::NdistinctEntryPb* nd_pb = e_pb->add_ndistinct();
      for (uint32_t cid : nd.col_ids) {
        nd_pb->add_col_ids(cid);
      }
      nd_pb->set_ndv(nd.ndv);
    }
    for (const DependencyEntry& dep : ext.dependencies) {
      pb::DependencyEntryPb* dep_pb = e_pb->add_dependencies();
      for (uint32_t cid : dep.det_col_ids) {
        dep_pb->add_det_col_ids(cid);
      }
      dep_pb->set_dep_col_id(dep.dep_col_id);
      dep_pb->set_degree(dep.degree);
    }
    for (const MultiColMcvEntry& m : ext.mcv) {
      pb::MultiColMcvEntryPb* m_pb = e_pb->add_mcv();
      for (const Value& v : m.values) {
        WriteStatValuePb(v, m_pb->add_values());
      }
      m_pb->set_freq(m.freq);
      m_pb->set_base_freq(m.base_freq);
    }
  }

  for (const IndexStats& is : stats.index_stats) {
    pb::IndexStatsPb* is_pb = doc.add_index_stats();
    is_pb->set_index_id(is.index_id);
    is_pb->set_indexed_row_count(is.indexed_row_count);
    is_pb->set_indexed_frac(is.indexed_frac);
    for (const ColumnStats& ecs : is.expr_key_stats) {
      WriteColumnStatsPb(ecs, is_pb->add_expr_key_stats());
    }
  }

  return SerializeProtoStrict(doc, "TableStats");
}

Result<TableStats> DeserializeTableStatsProto(std::string_view raw_bytes,
                                              const TableCatalogEntry& table) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf stats payload for table_id " +
                             std::to_string(table.table_id));
  }

  pb::TableStatsPb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "TableStats", &doc); !st.ok()) {
    return st;
  }

  if (doc.table_id() == 0 || doc.table_id() != table.table_id) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: table_id mismatch in Protobuf TableStats");
  }

  TableStats raw_stats;
  raw_stats.table_id = doc.table_id();
  raw_stats.row_count = doc.row_count();
  raw_stats.column_stats.reserve(static_cast<size_t>(doc.column_stats_size()));

  for (const pb::ColumnStatsPb& cs_pb : doc.column_stats()) {
    const ColumnDef* col = FindColumnById(table, cs_pb.col_id());
    if (col == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: Protobuf stats reference unknown col_id " +
                               std::to_string(cs_pb.col_id()));
    }

    auto cs_res = ReadColumnStatsPb(cs_pb, *col);
    if (!cs_res.ok()) {
      return cs_res.status();
    }
    raw_stats.column_stats.push_back(std::move(cs_res).value());
  }

  raw_stats.extended_stats.reserve(
      static_cast<size_t>(doc.extended_stats_size()));
  for (const pb::ExtendedStatDataPb& e_pb : doc.extended_stats()) {
    ExtendedStatData ext;
    ext.stat_id = e_pb.stat_id();
    ext.col_ids.assign(e_pb.col_ids().begin(), e_pb.col_ids().end());

    ext.ndistinct.reserve(static_cast<size_t>(e_pb.ndistinct_size()));
    for (const pb::NdistinctEntryPb& nd_pb : e_pb.ndistinct()) {
      NdistinctEntry nd;
      nd.col_ids.assign(nd_pb.col_ids().begin(), nd_pb.col_ids().end());
      nd.ndv = nd_pb.ndv();
      ext.ndistinct.push_back(std::move(nd));
    }

    ext.dependencies.reserve(static_cast<size_t>(e_pb.dependencies_size()));
    for (const pb::DependencyEntryPb& dep_pb : e_pb.dependencies()) {
      DependencyEntry dep;
      dep.det_col_ids.assign(dep_pb.det_col_ids().begin(),
                             dep_pb.det_col_ids().end());
      dep.dep_col_id = dep_pb.dep_col_id();
      dep.degree = dep_pb.degree();
      ext.dependencies.push_back(std::move(dep));
    }

    ext.mcv.reserve(static_cast<size_t>(e_pb.mcv_size()));
    for (const pb::MultiColMcvEntryPb& m_pb : e_pb.mcv()) {
      if (static_cast<size_t>(m_pb.values_size()) != ext.col_ids.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Catalog: extended MCV tuple arity mismatch in Protobuf");
      }
      MultiColMcvEntry m;
      m.freq = m_pb.freq();
      m.base_freq = m_pb.base_freq();
      m.values.reserve(ext.col_ids.size());

      bool orphan_col = false;
      for (size_t i = 0; i < ext.col_ids.size(); ++i) {
        const ColumnDef* col = FindColumnById(table, ext.col_ids[i]);
        if (col == nullptr) {
          orphan_col = true;
          break;
        }
        auto v = ReadStatValuePb(m_pb.values(static_cast<int>(i)), *col,
                                 "extended_mcv", /*allow_null=*/true);
        if (!v.ok()) {
          return v.status();
        }
        m.values.push_back(std::move(v).value());
      }
      if (orphan_col) {
        ext.mcv.clear();
        break;
      }
      ext.mcv.push_back(std::move(m));
    }

    raw_stats.extended_stats.push_back(std::move(ext));
  }

  raw_stats.index_stats.reserve(static_cast<size_t>(doc.index_stats_size()));
  for (const pb::IndexStatsPb& is_pb : doc.index_stats()) {
    const IndexCatalogEntry* live_idx = nullptr;
    for (const IndexCatalogEntry& idx : table.indexes) {
      if (idx.index_id == is_pb.index_id()) {
        live_idx = &idx;
        break;
      }
    }
    if (live_idx == nullptr) {
      continue;
    }

    IndexStats is;
    is.index_id = is_pb.index_id();
    is.indexed_row_count = is_pb.indexed_row_count();
    is.indexed_frac = is_pb.indexed_frac();
    is.expr_key_stats.reserve(
        static_cast<size_t>(is_pb.expr_key_stats_size()));

    for (const pb::ColumnStatsPb& cs_pb : is_pb.expr_key_stats()) {
      const uint32_t key_pos = cs_pb.col_id();
      if (key_pos >= live_idx->key_columns.size() ||
          !live_idx->key_columns[key_pos].is_expression) {
        continue;
      }

      ColumnDef synth_col(key_pos, live_idx->index_name,
                          live_idx->key_columns[key_pos].expr_type,
                          /*is_nullable=*/true);
      auto cs_res = ReadColumnStatsPb(cs_pb, synth_col);
      if (!cs_res.ok()) {
        return cs_res.status();
      }
      is.expr_key_stats.push_back(std::move(cs_res).value());
    }

    raw_stats.index_stats.push_back(std::move(is));
  }

  TableStats normalized;
  if (Status st = ValidateAndNormalizeTableStats(raw_stats, table, &normalized);
      !st.ok()) {
    return st;
  }
  return normalized;
}

// =============================================================================
// DeferredDropEntry Protobuf Serialization (Raw Bytes Ranges, Zero Hex)
// =============================================================================

Result<std::string> SerializeDeferredDropProto(const DeferredDropEntry& entry) {
  if (entry.drop_id == 0 ||
      (entry.data_delete_ranges.empty() && entry.retired_sidecars.empty())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: invalid DeferredDropEntry for Protobuf serialization");
  }

  pb::DeferredDropEntryPb doc;
  doc.set_drop_id(entry.drop_id);
  doc.set_drop_ts(entry.drop_ts);

  for (const auto& [start, end] : entry.data_delete_ranges) {
    if (start.empty() || end.empty() || start >= end) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid [start, end) range in DeferredDropEntry");
    }
    pb::KeyRangePb* r_pb = doc.add_ranges();
    r_pb->set_start(start);
    r_pb->set_end(end);
  }

  // Preserve exact Protobuf wire compatibility by projecting unified
  // `RetiredSidecarArtifact` entries onto existing repeated fields 4, 5, 6.
  for (const RetiredSidecarArtifact& artifact : entry.retired_sidecars) {
    if (artifact.artifact_id == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: zero sidecar artifact_id in DeferredDropEntry");
    }
    switch (artifact.kind) {
      case SidecarKind::COLUMNAR_REPLICA:
        doc.add_columnar_replica_ids(artifact.artifact_id);
        break;
      case SidecarKind::VECTOR_INDEX:
        doc.add_vector_artifact_ids(artifact.artifact_id);
        break;
      case SidecarKind::TEXT_INDEX:
        doc.add_text_artifact_ids(artifact.artifact_id);
        break;
      case SidecarKind::GRAPH_INDEX:
        doc.add_graph_artifact_ids(artifact.artifact_id);
        break;
      case SidecarKind::SPATIAL_INDEX:
        doc.add_spatial_artifact_ids(artifact.artifact_id);
        break;
    }
  }

  return SerializeProtoStrict(doc, "DeferredDropEntry");
}

Result<DeferredDropEntry> DeserializeDeferredDropProto(
    std::string_view raw_bytes, std::optional<uint64_t> expected_drop_id) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf DeferredDropEntry payload");
  }

  pb::DeferredDropEntryPb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "DeferredDropEntry", &doc);
      !st.ok()) {
    return st;
  }

  if (doc.drop_id() == 0 ||
      (expected_drop_id.has_value() && doc.drop_id() != *expected_drop_id)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: drop_id mismatch in Protobuf DeferredDropEntry");
  }
  if (doc.ranges_size() == 0 && doc.columnar_replica_ids_size() == 0 &&
      doc.vector_artifact_ids_size() == 0 &&
      doc.text_artifact_ids_size() == 0 &&
      doc.graph_artifact_ids_size() == 0 &&
      doc.spatial_artifact_ids_size() == 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: empty ranges and sidecar artifact lists in Protobuf "
        "DeferredDropEntry");
  }

  DeferredDropEntry entry;
  entry.drop_id = doc.drop_id();
  entry.drop_ts = doc.drop_ts();
  entry.data_delete_ranges.reserve(static_cast<size_t>(doc.ranges_size()));
  entry.retired_sidecars.reserve(
      static_cast<size_t>(doc.columnar_replica_ids_size()) +
      static_cast<size_t>(doc.vector_artifact_ids_size()) +
      static_cast<size_t>(doc.text_artifact_ids_size()) +
      static_cast<size_t>(doc.graph_artifact_ids_size()) +
      static_cast<size_t>(doc.spatial_artifact_ids_size()));

  for (const pb::KeyRangePb& r_pb : doc.ranges()) {
    if (r_pb.start().empty() || r_pb.end().empty() ||
        r_pb.start() >= r_pb.end()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: invalid [start, end) range in Protobuf DeferredDropEntry");
    }
    entry.data_delete_ranges.emplace_back(r_pb.start(), r_pb.end());
  }

  for (uint64_t rid : doc.columnar_replica_ids()) {
    if (rid == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: zero columnar_replica_id in Protobuf DeferredDropEntry");
    }
    entry.retired_sidecars.push_back(
        RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, rid});
  }

  for (uint64_t aid : doc.vector_artifact_ids()) {
    if (aid == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: zero vector_artifact_id in Protobuf DeferredDropEntry");
    }
    entry.retired_sidecars.push_back(
        RetiredSidecarArtifact{SidecarKind::VECTOR_INDEX, aid});
  }

  for (uint64_t aid : doc.text_artifact_ids()) {
    if (aid == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: zero text_artifact_id in Protobuf DeferredDropEntry");
    }
    entry.retired_sidecars.push_back(
        RetiredSidecarArtifact{SidecarKind::TEXT_INDEX, aid});
  }

  for (uint64_t aid : doc.graph_artifact_ids()) {
    if (aid == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: zero graph_artifact_id in Protobuf DeferredDropEntry");
    }
    entry.retired_sidecars.push_back(
        RetiredSidecarArtifact{SidecarKind::GRAPH_INDEX, aid});
  }

  for (uint64_t aid : doc.spatial_artifact_ids()) {
    if (aid == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: zero spatial_artifact_id in Protobuf DeferredDropEntry");
    }
    entry.retired_sidecars.push_back(
        RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, aid});
  }

  return entry;
}

// =============================================================================
// SequenceCatalogEntry & SequenceValueState Protobuf Serialization
// =============================================================================

Result<std::string> SerializeSequenceProto(const SequenceCatalogEntry& entry) {
  pb::SequenceCatalogEntryPb doc;
  doc.set_seq_id(entry.seq_id);
  doc.set_schema_name(entry.schema_name);
  doc.set_seq_name(entry.seq_name);
  doc.set_data_type_id(static_cast<uint32_t>(entry.data_type.id));
  doc.set_increment(entry.increment);
  doc.set_min_value(entry.min_value);
  doc.set_max_value(entry.max_value);
  doc.set_start_value(entry.start_value);
  doc.set_cache_size(entry.cache_size);
  doc.set_cycle(entry.cycle);
  doc.set_owned_by_table_id(entry.owned_by_table_id);
  doc.set_owned_by_col_id(entry.owned_by_col_id);
  return SerializeProtoStrict(doc, "SequenceCatalogEntry");
}

Result<SequenceCatalogEntry> DeserializeSequenceProto(
    std::string_view raw_bytes, uint32_t expected_seq_id) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf SequenceCatalogEntry");
  }

  pb::SequenceCatalogEntryPb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "SequenceCatalogEntry", &doc);
      !st.ok()) {
    return st;
  }

  if (doc.seq_id() == 0 || doc.seq_id() != expected_seq_id ||
      doc.schema_name().empty() || doc.seq_name().empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: malformed header in Protobuf SequenceCatalogEntry");
  }

  const TypeId dt = static_cast<TypeId>(doc.data_type_id());
  if (dt != TypeId::INT4 && dt != TypeId::INT8) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: unsupported sequence data_type in Protobuf");
  }

  SequenceCatalogEntry entry;
  entry.seq_id = doc.seq_id();
  entry.schema_name = doc.schema_name();
  entry.seq_name = doc.seq_name();
  entry.data_type = LogicalType{dt};
  entry.increment = doc.increment();
  entry.min_value = doc.min_value();
  entry.max_value = doc.max_value();
  entry.start_value = doc.start_value();
  entry.cache_size = doc.cache_size();
  entry.cycle = doc.cycle();
  entry.owned_by_table_id = doc.owned_by_table_id();
  entry.owned_by_col_id = doc.owned_by_col_id();

  if (entry.increment == 0 || entry.min_value > entry.max_value ||
      entry.start_value < entry.min_value ||
      entry.start_value > entry.max_value || entry.cache_size < 1) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: invalid bounds/increment in Protobuf SequenceCatalogEntry");
  }

  return entry;
}

Result<std::string> SerializeSequenceValueProto(int64_t last_val,
                                                bool is_called) {
  pb::SequenceValueStatePb doc;
  doc.set_last_val(last_val);
  doc.set_is_called(is_called);
  return SerializeProtoStrict(doc, "SequenceValueState");
}

Result<std::pair<int64_t, bool>> DeserializeSequenceValueProto(
    std::string_view raw_bytes) {
  pb::SequenceValueStatePb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "SequenceValueState", &doc);
      !st.ok()) {
    return st;
  }
  return std::pair<int64_t, bool>{doc.last_val(), doc.is_called()};
}

// =============================================================================
// Schema, View & CompositeType Protobuf Serialization
// =============================================================================

Result<std::string> SerializeSchemaProto(const SchemaCatalogEntry& entry) {
  pb::SchemaCatalogEntryPb doc;
  doc.set_schema_id(entry.schema_id);
  doc.set_schema_name(entry.schema_name);
  return SerializeProtoStrict(doc, "SchemaCatalogEntry");
}

Result<SchemaCatalogEntry> DeserializeSchemaProto(std::string_view raw_bytes,
                                                  uint32_t expected_schema_id) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf SchemaCatalogEntry");
  }

  pb::SchemaCatalogEntryPb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "SchemaCatalogEntry", &doc);
      !st.ok()) {
    return st;
  }

  if (doc.schema_id() == 0 || doc.schema_id() != expected_schema_id ||
      doc.schema_name().empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: malformed Protobuf SchemaCatalogEntry");
  }

  return SchemaCatalogEntry{doc.schema_id(), doc.schema_name()};
}

Result<std::string> SerializeViewProto(const ViewCatalogEntry& entry) {
  pb::ViewCatalogEntryPb doc;
  doc.set_view_id(entry.view_id);
  doc.set_schema_name(entry.schema_name);
  doc.set_view_name(entry.view_name);
  doc.set_query_sql(entry.query_sql);

  for (const ViewColumnDef& col : entry.columns) {
    pb::ViewColumnDefPb* c_pb = doc.add_columns();
    c_pb->set_name(col.name);
    WriteLogicalTypePb(col.type, c_pb->mutable_type());
  }
  for (const std::string& sp : entry.created_search_path) {
    doc.add_created_search_path(sp);
  }
  for (uint32_t tid : entry.dep_table_ids) {
    doc.add_dep_table_ids(tid);
  }
  for (uint32_t vid : entry.dep_view_ids) {
    doc.add_dep_view_ids(vid);
  }
  for (const auto& [tid, cid] : entry.dep_table_cols) {
    pb::TableColDepPb* tc_pb = doc.add_dep_table_cols();
    tc_pb->set_table_id(tid);
    tc_pb->set_col_id(cid);
  }
  for (uint32_t typid : entry.dep_type_ids) {
    doc.add_dep_type_ids(typid);
  }
  for (uint32_t mvid : entry.dep_matview_ids) {
    doc.add_dep_matview_ids(mvid);
  }

  return SerializeProtoStrict(doc, "ViewCatalogEntry");
}

Result<ViewCatalogEntry> DeserializeViewProto(std::string_view raw_bytes,
                                              uint32_t expected_view_id) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf ViewCatalogEntry");
  }

  pb::ViewCatalogEntryPb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "ViewCatalogEntry", &doc);
      !st.ok()) {
    return st;
  }

  if (doc.view_id() == 0 || doc.view_id() != expected_view_id ||
      doc.schema_name().empty() || doc.view_name().empty() ||
      doc.query_sql().empty() || doc.columns_size() == 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: malformed Protobuf ViewCatalogEntry");
  }

  ViewCatalogEntry entry;
  entry.view_id = doc.view_id();
  entry.schema_name = doc.schema_name();
  entry.view_name = doc.view_name();
  entry.query_sql = doc.query_sql();

  entry.columns.reserve(static_cast<size_t>(doc.columns_size()));
  for (const pb::ViewColumnDefPb& c_pb : doc.columns()) {
    if (c_pb.name().empty() || !c_pb.has_type()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Catalog: malformed column in Protobuf View");
    }
    auto ct = ReadLogicalTypePb(c_pb.type());
    if (!ct.ok()) {
      return ct.status();
    }
    entry.columns.push_back(ViewColumnDef{c_pb.name(), std::move(ct).value()});
  }

  entry.created_search_path.assign(doc.created_search_path().begin(),
                                   doc.created_search_path().end());
  entry.dep_table_ids.assign(doc.dep_table_ids().begin(),
                             doc.dep_table_ids().end());
  entry.dep_view_ids.assign(doc.dep_view_ids().begin(),
                            doc.dep_view_ids().end());
  entry.dep_table_cols.reserve(static_cast<size_t>(doc.dep_table_cols_size()));
  for (const pb::TableColDepPb& tc_pb : doc.dep_table_cols()) {
    entry.dep_table_cols.emplace_back(tc_pb.table_id(), tc_pb.col_id());
  }
  entry.dep_type_ids.assign(doc.dep_type_ids().begin(),
                            doc.dep_type_ids().end());
  entry.dep_matview_ids.assign(doc.dep_matview_ids().begin(),
                               doc.dep_matview_ids().end());

  return entry;
}

Result<std::string> SerializeCompositeTypeProto(
    const CompositeTypeEntry& entry) {
  pb::CompositeTypeEntryPb doc;
  doc.set_type_id(entry.type_id);
  doc.set_schema_name(entry.schema_name);
  doc.set_type_name(entry.type_name);

  for (const StructField& f : entry.fields) {
    pb::StructFieldPb* f_pb = doc.add_fields();
    f_pb->set_name(f.name);
    WriteLogicalTypePb(f.type, f_pb->mutable_type());
  }

  return SerializeProtoStrict(doc, "CompositeTypeEntry");
}

Result<CompositeTypeEntry> DeserializeCompositeTypeProto(
    std::string_view raw_bytes, uint32_t expected_type_id) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf CompositeTypeEntry");
  }

  pb::CompositeTypeEntryPb doc;
  if (Status st = ParseProtoStrict(raw_bytes, "CompositeTypeEntry", &doc);
      !st.ok()) {
    return st;
  }

  if (doc.type_id() < Catalog::kFirstUserTypeId ||
      doc.type_id() != expected_type_id || doc.schema_name().empty() ||
      doc.type_name().empty() || doc.fields_size() == 0) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: malformed Protobuf CompositeTypeEntry");
  }

  CompositeTypeEntry entry;
  entry.type_id = doc.type_id();
  entry.schema_name = doc.schema_name();
  entry.type_name = doc.type_name();
  entry.fields.reserve(static_cast<size_t>(doc.fields_size()));

  std::unordered_set<std::string> seen_names;
  for (const pb::StructFieldPb& f_pb : doc.fields()) {
    if (f_pb.name().empty() || !f_pb.has_type() ||
        !seen_names.insert(f_pb.name()).second) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Catalog: malformed field in Protobuf CompositeTypeEntry");
    }
    auto ft = ReadLogicalTypePb(f_pb.type());
    if (!ft.ok()) {
      return ft.status();
    }
    entry.fields.push_back(StructField{f_pb.name(), std::move(ft).value()});
  }

  return entry;
}

}  // namespace rocksql::catalog_detail
