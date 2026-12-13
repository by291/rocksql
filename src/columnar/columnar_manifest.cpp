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

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>

#include "columnar/proto/columnar.pb.h"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

std::atomic<uint64_t> g_manifest_tmp_seq{0};

[[nodiscard]] Status WriteAllFd(int fd, const void* data, size_t len,
                                std::string_view label) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t written = 0;

  while (written < len) {
    const ssize_t n = ::write(fd, ptr + written, len - written);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "ColumnarManifest: write failed for {}: {}", label,
                            std::strerror(errno));
    }
    if (n == 0) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "ColumnarManifest: short write for {}", label);
    }
    written += static_cast<size_t>(n);
  }

  return Status::Ok();
}

[[nodiscard]] Status ReadAllFile(const std::string& path, std::string* out) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest: failed to open {}: {}", path,
                          std::strerror(errno));
  }

  const off_t sz = ::lseek(fd, 0, SEEK_END);
  if (sz < 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest: lseek failed for {}: {}", path,
                          std::strerror(err));
  }
  if (::lseek(fd, 0, SEEK_SET) < 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest: rewind failed for {}: {}", path,
                          std::strerror(err));
  }

  out->assign(static_cast<size_t>(sz), '\0');
  size_t total_read = 0;
  while (total_read < out->size()) {
    const ssize_t n =
        ::read(fd, out->data() + total_read, out->size() - total_read);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      ::close(fd);
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "ColumnarManifest: read failed for {}: {}", path,
                            std::strerror(err));
    }
    if (n == 0) {
      break;
    }
    total_read += static_cast<size_t>(n);
  }

  ::close(fd);
  if (total_read != out->size()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest: truncated read for {}", path);
  }

  return Status::Ok();
}

[[nodiscard]] Status FsyncFd(int fd, std::string_view label) {
  while (::fsync(fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest: fsync failed for {}: {}", label,
                          std::strerror(errno));
  }
  return Status::Ok();
}

[[nodiscard]] Status FsyncDir(const std::string& dir_path) {
  const int dir_fd = ::open(dir_path.c_str(), O_RDONLY);
  if (dir_fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest: open dir {} failed: {}", dir_path,
                          std::strerror(errno));
  }

  Status st = Status::Ok();
  while (::fsync(dir_fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    if (errno == EINVAL) {
      break;
    }
    st = Status::Errorf(SqlState::INTERNAL_ERROR,
                        "ColumnarManifest: fsync dir {} failed: {}", dir_path,
                        std::strerror(errno));
    break;
  }

  ::close(dir_fd);
  return st;
}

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

  const std::string final_path =
      (fs::path(replica_dir) / kColumnarManifestFilename).string();
  const uint64_t seq =
      g_manifest_tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string tmp_path =
      final_path + ".tmp." + std::to_string(static_cast<uint64_t>(::getpid())) +
      "." + std::to_string(seq);

  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest::SaveAtomic: failed to open {}: {}",
                          tmp_path, std::strerror(errno));
  }

  Status st = WriteAllFd(fd, serialized.data(), serialized.size(), tmp_path);
  if (st.ok()) {
    st = FsyncFd(fd, tmp_path);
  }
  ::close(fd);

  if (!st.ok()) {
    fs::remove(tmp_path, ec);
    return st;
  }

  if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    const int err = errno;
    fs::remove(tmp_path, ec);
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ColumnarManifest::SaveAtomic: atomic rename {} -> {} failed: {}",
        tmp_path, final_path, std::strerror(err));
  }

  if (Status dir_st = FsyncDir(replica_dir); !dir_st.ok()) {
    return dir_st;
  }

  return Status::Ok();
}

Status ColumnarManifest::Load(const std::string& replica_dir,
                              ColumnarManifest* out) {
  if (out == nullptr) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "ColumnarManifest::Load: null output pointer");
  }

  const std::string final_path =
      (fs::path(replica_dir) / kColumnarManifestFilename).string();

  std::string raw;
  if (Status st = ReadAllFile(final_path, &raw); !st.ok()) {
    return st;
  }
  if (raw.empty()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest::Load: empty manifest file {}",
                          final_path);
  }

  columnar::pb::ColumnarManifestPb pb;
  if (!pb.ParseFromArray(raw.data(), static_cast<int>(raw.size()))) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "ColumnarManifest::Load: corrupt protobuf in {}",
                          final_path);
  }

  if (pb.format_version() != kColumnarManifestVersion) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ColumnarManifest::Load: unsupported format version {} in {}",
        pb.format_version(), final_path);
  }
  if (pb.replica_id() == 0 || pb.table_id() == 0) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "ColumnarManifest::Load: invalid identity (replica_id={}, table_id={}) "
        "in {}",
        pb.replica_id(), pb.table_id(), final_path);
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
          "ColumnarManifest::Load: invalid segment entry in {}", final_path);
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
