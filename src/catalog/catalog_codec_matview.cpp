// =============================================================================
// catalog/catalog_codec_matview.cpp — Materialized View / CAGG Protobuf Codec
// =============================================================================
//
// Isolated sibling translation unit of `catalog_codec.cpp` handling Protobuf
// serialization, deserialization, and structural validation for Stage 3C
// `MaterializedViewCatalogEntry` (`cf_meta` kind `kMetaMatviewKind = 'M'`).
//
// Layer Boundary Invariant:
//   Allowlisted alongside `catalog_codec.cpp` and `catalog_codec_partition.cpp`
//   in Rule 2g (`PROTOBUF_CPP_ALLOWLIST`) and Rule 2ac
//   (`catalog_codec_internal.hpp`) so `.pb.h` never escapes `src/catalog/` and
//   `catalog_codec.cpp` never grows further.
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

bool IsSupportedCaggTsType(TypeId id) noexcept {
  return id == TypeId::TIMESTAMP || id == TypeId::TIMESTAMPTZ ||
         id == TypeId::INT8;
}

}  // namespace

Result<std::string> SerializeMatviewProto(
    const MaterializedViewCatalogEntry& entry) {
  if (entry.matview_id == 0 || entry.schema_name.empty() ||
      entry.view_name.empty() || entry.query_sql.empty() ||
      entry.source_table_id == 0 || entry.backing_table_id == 0 ||
      entry.backing_table_name.empty() || entry.columns.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: cannot serialize incomplete MaterializedViewCatalogEntry");
  }

  pb::MaterializedViewCatalogEntryPb doc;
  doc.set_matview_id(entry.matview_id);
  doc.set_schema_id(entry.schema_id);
  doc.set_schema_name(entry.schema_name);
  doc.set_view_name(entry.view_name);
  doc.set_query_sql(entry.query_sql);
  doc.set_source_table_id(entry.source_table_id);
  doc.set_source_schema_name(entry.source_schema_name);
  doc.set_source_table_name(entry.source_table_name);
  for (uint32_t cid : entry.dep_source_col_ids) {
    doc.add_dep_source_col_ids(cid);
  }
  doc.set_backing_table_id(entry.backing_table_id);
  doc.set_backing_table_name(entry.backing_table_name);

  for (const ViewColumnDef& col : entry.columns) {
    pb::ViewColumnDefPb* c_pb = doc.add_columns();
    c_pb->set_name(col.name);
    WriteLogicalTypePbShared(col.type, c_pb->mutable_type());
  }

  // Bucket specification.
  pb::CaggBucketSpecPb* b_pb = doc.mutable_bucket_spec();
  b_pb->set_func_kind(static_cast<uint32_t>(entry.bucket_spec.func_kind));
  b_pb->set_ts_col_id(entry.bucket_spec.ts_col_id);
  b_pb->set_ts_col_name(entry.bucket_spec.ts_col_name);
  b_pb->set_ts_type_id(static_cast<uint32_t>(entry.bucket_spec.ts_type_id));
  b_pb->set_bucket_col_idx(entry.bucket_spec.bucket_col_idx);
  b_pb->set_stride_months(entry.bucket_spec.stride_months);
  b_pb->set_stride_days(entry.bucket_spec.stride_days);
  b_pb->set_stride_micros(entry.bucket_spec.stride_micros);
  b_pb->set_int_stride(entry.bucket_spec.int_stride);
  b_pb->set_has_origin(entry.bucket_spec.has_origin);
  b_pb->set_origin_value(entry.bucket_spec.origin_value);
  b_pb->set_has_offset(entry.bucket_spec.has_offset);
  b_pb->set_offset_micros(entry.bucket_spec.offset_micros);
  b_pb->set_timezone_name(entry.bucket_spec.timezone_name);

  // Continuous aggregate policy.
  pb::ContinuousAggPolicyPb* p_pb = doc.mutable_policy();
  p_pb->set_continuous(entry.policy.continuous);
  p_pb->set_realtime(entry.policy.realtime);
  p_pb->set_refresh_interval_ms(entry.policy.refresh_interval_ms);
  p_pb->set_refresh_lag_units(entry.policy.refresh_lag_units);
  p_pb->set_partition_interval_months(entry.policy.partition_interval_months);
  p_pb->set_partition_interval_days(entry.policy.partition_interval_days);
  p_pb->set_partition_interval_micros(entry.policy.partition_interval_micros);
  p_pb->set_partition_interval_int(entry.policy.partition_interval_int);
  p_pb->set_has_columnar_tier_after(entry.policy.has_columnar_tier_after);
  p_pb->set_columnar_tier_after_months(entry.policy.columnar_tier_after_months);
  p_pb->set_columnar_tier_after_days(entry.policy.columnar_tier_after_days);
  p_pb->set_columnar_tier_after_micros(entry.policy.columnar_tier_after_micros);
  p_pb->set_has_retention(entry.policy.has_retention);
  p_pb->set_retention_months(entry.policy.retention_months);
  p_pb->set_retention_days(entry.policy.retention_days);
  p_pb->set_retention_micros(entry.policy.retention_micros);

  doc.set_is_populated(entry.is_populated);
  doc.set_has_materialized_watermark(entry.has_materialized_watermark);
  doc.set_materialized_watermark(entry.materialized_watermark);
  doc.set_last_refresh_commit_ts(entry.last_refresh_commit_ts);
  doc.set_last_refresh_wall_us(entry.last_refresh_wall_us);

  for (uint32_t idx : entry.group_key_col_indices) {
    doc.add_group_key_col_indices(idx);
  }

  std::string out;
  if (!doc.SerializeToString(&out)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Catalog: failed to serialize MaterializedViewCatalogEntryPb");
  }
  return out;
}

Result<MaterializedViewCatalogEntry> DeserializeMatviewProto(
    std::string_view raw_bytes, uint32_t expected_matview_id) {
  if (raw_bytes.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Catalog: empty Protobuf MaterializedViewCatalogEntry");
  }

  pb::MaterializedViewCatalogEntryPb doc;
  if (!doc.ParseFromArray(raw_bytes.data(),
                          static_cast<int>(raw_bytes.size()))) {
    return Status::Error(
        SqlState::DATA_CORRUPTED,
        "Catalog: failed to parse MaterializedViewCatalogEntryPb");
  }

  if (doc.matview_id() == 0 || doc.matview_id() != expected_matview_id ||
      doc.schema_name().empty() || doc.view_name().empty() ||
      doc.query_sql().empty() || doc.source_table_id() == 0 ||
      doc.backing_table_id() == 0 || doc.backing_table_name().empty() ||
      doc.columns_size() == 0 || !doc.has_bucket_spec() || !doc.has_policy()) {
    return Status::Error(
        SqlState::DATA_CORRUPTED,
        "Catalog: malformed Protobuf MaterializedViewCatalogEntry");
  }

  MaterializedViewCatalogEntry entry;
  entry.matview_id = doc.matview_id();
  entry.schema_id = doc.schema_id();
  entry.schema_name = doc.schema_name();
  entry.view_name = doc.view_name();
  entry.query_sql = doc.query_sql();
  entry.source_table_id = doc.source_table_id();
  entry.source_schema_name = doc.source_schema_name();
  entry.source_table_name = doc.source_table_name();
  entry.dep_source_col_ids.assign(doc.dep_source_col_ids().begin(),
                                  doc.dep_source_col_ids().end());
  entry.backing_table_id = doc.backing_table_id();
  entry.backing_table_name = doc.backing_table_name();

  entry.columns.reserve(static_cast<size_t>(doc.columns_size()));
  for (const pb::ViewColumnDefPb& c_pb : doc.columns()) {
    if (c_pb.name().empty() || !c_pb.has_type()) {
      return Status::Error(
          SqlState::DATA_CORRUPTED,
          "Catalog: malformed column in Protobuf MaterializedView");
    }
    auto ct = ReadLogicalTypePbShared(c_pb.type());
    if (!ct.ok()) {
      return ct.status();
    }
    entry.columns.push_back(ViewColumnDef{c_pb.name(), std::move(ct).value()});
  }

  // Bucket spec validation.
  const pb::CaggBucketSpecPb& b_pb = doc.bucket_spec();
  if (b_pb.func_kind() > static_cast<uint32_t>(CaggBucketFuncKind::DATE_BIN)) {
    return Status::Error(SqlState::DATA_CORRUPTED,
                         "Catalog: invalid CaggBucketFuncKind in matview");
  }
  const TypeId ts_tid = static_cast<TypeId>(b_pb.ts_type_id());
  if (!IsSupportedCaggTsType(ts_tid) || b_pb.ts_col_name().empty() ||
      b_pb.bucket_col_idx() >= entry.columns.size()) {
    return Status::Error(SqlState::DATA_CORRUPTED,
                         "Catalog: invalid CaggBucketSpec in matview");
  }

  entry.bucket_spec.func_kind =
      static_cast<CaggBucketFuncKind>(b_pb.func_kind());
  entry.bucket_spec.ts_col_id = b_pb.ts_col_id();
  entry.bucket_spec.ts_col_name = b_pb.ts_col_name();
  entry.bucket_spec.ts_type_id = ts_tid;
  entry.bucket_spec.bucket_col_idx = b_pb.bucket_col_idx();
  entry.bucket_spec.stride_months = b_pb.stride_months();
  entry.bucket_spec.stride_days = b_pb.stride_days();
  entry.bucket_spec.stride_micros = b_pb.stride_micros();
  entry.bucket_spec.int_stride = b_pb.int_stride();
  entry.bucket_spec.has_origin = b_pb.has_origin();
  entry.bucket_spec.origin_value = b_pb.origin_value();
  entry.bucket_spec.has_offset = b_pb.has_offset();
  entry.bucket_spec.offset_micros = b_pb.offset_micros();
  entry.bucket_spec.timezone_name = b_pb.timezone_name();

  // Policy.
  const pb::ContinuousAggPolicyPb& p_pb = doc.policy();
  entry.policy.continuous = p_pb.continuous();
  entry.policy.realtime = p_pb.realtime();
  entry.policy.refresh_interval_ms = p_pb.refresh_interval_ms();
  entry.policy.refresh_lag_units = p_pb.refresh_lag_units();
  entry.policy.partition_interval_months = p_pb.partition_interval_months();
  entry.policy.partition_interval_days = p_pb.partition_interval_days();
  entry.policy.partition_interval_micros = p_pb.partition_interval_micros();
  entry.policy.partition_interval_int = p_pb.partition_interval_int();
  entry.policy.has_columnar_tier_after = p_pb.has_columnar_tier_after();
  entry.policy.columnar_tier_after_months = p_pb.columnar_tier_after_months();
  entry.policy.columnar_tier_after_days = p_pb.columnar_tier_after_days();
  entry.policy.columnar_tier_after_micros = p_pb.columnar_tier_after_micros();
  entry.policy.has_retention = p_pb.has_retention();
  entry.policy.retention_months = p_pb.retention_months();
  entry.policy.retention_days = p_pb.retention_days();
  entry.policy.retention_micros = p_pb.retention_micros();

  entry.is_populated = doc.is_populated();
  entry.has_materialized_watermark = doc.has_materialized_watermark();
  entry.materialized_watermark = doc.materialized_watermark();
  entry.last_refresh_commit_ts = doc.last_refresh_commit_ts();
  entry.last_refresh_wall_us = doc.last_refresh_wall_us();
  entry.group_key_col_indices.assign(doc.group_key_col_indices().begin(),
                                     doc.group_key_col_indices().end());

  return entry;
}

}  // namespace rocksql::catalog_detail
