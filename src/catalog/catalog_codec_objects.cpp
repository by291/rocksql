// =============================================================================
// catalog/catalog_codec_objects.cpp — Non-Table Catalog Object Protobuf Codecs
// =============================================================================
//
// Isolated sibling translation unit of `catalog_codec.cpp` handling Protobuf
// serialization, deserialization, and structural validation for:
//   - `DeferredDropEntry` (`cf_sys["gc_drop:..."]`)
//   - `SequenceCatalogEntry` & `SequenceValueState`
//   - `SchemaCatalogEntry`
//   - `ViewCatalogEntry`
//   - `CompositeTypeEntry`
//
// Layer Boundary Invariant:
//   Allowlisted via `"catalog/catalog_codec*.cpp"` in
//   `scripts/check_layer_deps.py` so `.pb.h` never escapes `src/catalog/`.
// =============================================================================

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_codec_internal.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

#include "catalog/proto/catalog.pb.h"

namespace rocksql::catalog_detail {
namespace {

namespace pb = ::rocksql::catalog::pb;

}  // namespace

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
    WriteLogicalTypePbShared(col.type, c_pb->mutable_type());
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
    auto ct = ReadLogicalTypePbShared(c_pb.type());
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
    WriteLogicalTypePbShared(f.type, f_pb->mutable_type());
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
    auto ft = ReadLogicalTypePbShared(f_pb.type());
    if (!ft.ok()) {
      return ft.status();
    }
    entry.fields.push_back(StructField{f_pb.name(), std::move(ft).value()});
  }

  return entry;
}

}  // namespace rocksql::catalog_detail
