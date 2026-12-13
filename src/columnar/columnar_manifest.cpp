// =============================================================================
// columnar/columnar_manifest.cpp — Atomic Per-Replica Protobuf Manifest Codec
// =============================================================================
//
// Confines `columnar/proto/columnar.pb.h` strictly to this translation unit
// (allowlisted alongside `columnar/pax_codec.cpp` and `catalog/catalog_codec.cpp`)
// and enforces crash-safe atomic persistence via `.tmp -> fsync -> rename ->
// dir fsync`.
// =============================================================================

#include "columnar/columnar_manifest.hpp"

#include <filesystem>
#include <string>

#include "columnar/proto/columnar.pb.h"
#include "common/base/atomic_file.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

}  // namespace

Status ColumnarManifest::SaveAtomic(const std::string& replica_dir,
                                    const ColumnarManifest& manifest) {
  if (replica_dir.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "ColumnarManifest::SaveAtomic: empty replica_dir");
  }
  if (manifest.replica_id == 0 || manifest.table_id == 0) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "ColumnarManifest::SaveAtomic: invalid identity (replica_id={}, "
        "table_id={})",
        manifest.replica_id, manifest.table_id);
  }

  std::error_code ec;
  fs::create_directories(replica_dir, ec);
  if (ec) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest::SaveAtomic: create_directories "
                          "{} failed: {}",
                          replica_dir, ec.message());
  }

  columnar::pb::ColumnarManifestPb pb;
  pb.set_format_version(manifest.format_version == 0 ? kColumnarManifestVersion
                                                     : manifest.format_version);
  pb.set_replica_id(manifest.replica_id);
  pb.set_table_id(manifest.table_id);
  pb.set_storage_id(manifest.storage_id);
  pb.set_applied_ts(manifest.applied_ts);
  pb.set_next_segment_id(manifest.next_segment_id);
  pb.set_generation(manifest.generation);

  for (const ManifestSegmentEntry& seg : manifest.segments) {
    auto* entry = pb.add_segments();
    entry->set_segment_id(seg.segment_id);
    entry->set_pax_filename(seg.pax_filename);
    entry->set_del_filename(seg.del_filename);
    entry->set_row_count(seg.row_count);
    entry->set_deleted_row_count(seg.deleted_row_count);
    entry->set_file_size_bytes(seg.file_size_bytes);
    entry->set_min_commit_ts(seg.min_commit_ts);
    entry->set_max_commit_ts(seg.max_commit_ts);
  }

  std::string serialized;
  if (!pb.SerializeToString(&serialized)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ColumnarManifest::SaveAtomic: protobuf serialize "
                         "failed");
  }

  const fs::path final_path = fs::path(replica_dir) / kColumnarManifestFilename;
  return atomic_file::WriteFileAtomically(final_path, serialized);
}

Status ColumnarManifest::Load(const std::string& replica_dir,
                              ColumnarManifest* out) {
  if (out == nullptr) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "ColumnarManifest::Load: null output pointer");
  }

  const fs::path final_path = fs::path(replica_dir) / kColumnarManifestFilename;
  const std::string final_path_str = final_path.string();

  std::string raw;
  if (Status st = atomic_file::ReadEntireFile(final_path, &raw); !st.ok()) {
    return st;
  }
  if (raw.empty()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest::Load: empty manifest file {}",
                          final_path_str);
  }

  columnar::pb::ColumnarManifestPb pb;
  if (!pb.ParseFromArray(raw.data(), static_cast<int>(raw.size()))) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest::Load: corrupt protobuf in {}",
                          final_path_str);
  }

  if (pb.format_version() != kColumnarManifestVersion) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ColumnarManifest::Load: unsupported format version {} in {}",
        pb.format_version(), final_path_str);
  }
  if (pb.replica_id() == 0 || pb.table_id() == 0) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ColumnarManifest::Load: invalid identity (replica_id={}, table_id={}) "
        "in {}",
        pb.replica_id(), pb.table_id(), final_path_str);
  }

  ColumnarManifest decoded;
  decoded.format_version = pb.format_version();
  decoded.replica_id = pb.replica_id();
  decoded.table_id = pb.table_id();
  decoded.storage_id = pb.storage_id();
  decoded.applied_ts = pb.applied_ts();
  decoded.next_segment_id =
      pb.next_segment_id() == 0 ? 1u : pb.next_segment_id();
  decoded.generation = pb.generation();
  decoded.segments.reserve(static_cast<size_t>(pb.segments_size()));

  for (const auto& entry : pb.segments()) {
    if (entry.segment_id() == 0 || entry.pax_filename().empty()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "ColumnarManifest::Load: invalid segment entry in {}",
          final_path_str);
    }

    ManifestSegmentEntry seg;
    seg.segment_id = entry.segment_id();
    seg.pax_filename = entry.pax_filename();
    seg.del_filename = entry.del_filename();
    seg.row_count = entry.row_count();
    seg.deleted_row_count = entry.deleted_row_count();
    seg.file_size_bytes = entry.file_size_bytes();
    seg.min_commit_ts = entry.min_commit_ts();
    seg.max_commit_ts = entry.max_commit_ts();
    decoded.segments.push_back(std::move(seg));
  }

  *out = std::move(decoded);
  return Status::Ok();
}

}  // namespace rocksql
