#pragma once

// =============================================================================
// columnar/columnar_manifest.hpp — Atomic Per-Replica Protobuf Manifest
// =============================================================================
//
// Protobuf-free C++ representation and crash-safe persistence helpers for
// `<data_dir>/columnar/r_<replica_id>/manifest.pb`.
//
// Persistence Protocol:
//   1. Serialize `ColumnarManifest` into `rocksql::columnar::pb::ColumnarManifestPb`
//      (strictly confined inside `columnar_manifest.cpp`).
//   2. Write to `<replica_dir>/manifest.pb.tmp.<pid>.<seq>`, `fsync` the file
//      descriptor, atomically `rename()` over `<replica_dir>/manifest.pb`, and
//      `fsync` the parent directory.
//
// Dependency Invariant:
//   Exposes ZERO Protobuf, RocksDB, or upper-layer headers.
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "common/base/status.hpp"

namespace rocksql {

inline constexpr uint32_t kColumnarManifestVersion = 1;
inline constexpr const char* kColumnarManifestFilename = "manifest.pb";

// Durable descriptor for one immutable `.pax` segment and its optional
// companion `.del` timestamped delete map.
struct ManifestSegmentEntry {
  uint64_t segment_id = 0;
  std::string pax_filename;
  std::string del_filename;
  uint64_t row_count = 0;
  uint64_t deleted_row_count = 0;
  uint64_t file_size_bytes = 0;
  uint64_t min_commit_ts = 0;
  uint64_t max_commit_ts = 0;

  bool operator==(const ManifestSegmentEntry&) const = default;
};

// Complete durable metadata state for one live columnar replica directory.
struct ColumnarManifest {
  uint32_t format_version = kColumnarManifestVersion;
  uint64_t replica_id = 0;
  uint32_t table_id = 0;
  uint32_t storage_id = 0;
  uint64_t applied_ts = 0;
  uint64_t next_segment_id = 1;
  uint64_t generation = 0;
  std::vector<ManifestSegmentEntry> segments;

  bool operator==(const ColumnarManifest&) const = default;

  // Atomically persists `manifest` to `<replica_dir>/manifest.pb` via
  // `.tmp -> fsync -> rename -> parent dir fsync`.
  [[nodiscard]] static Status SaveAtomic(const std::string& replica_dir,
                                         const ColumnarManifest& manifest);

  // Loads and structurally validates `<replica_dir>/manifest.pb` into `*out`.
  [[nodiscard]] static Status Load(const std::string& replica_dir,
                                   ColumnarManifest* out);
};

}  // namespace rocksql
