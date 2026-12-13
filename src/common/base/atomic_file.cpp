// =============================================================================
// common/base/atomic_file.cpp — Crash-Safe Atomic File & Directory I/O Helpers
// =============================================================================

#include "common/base/atomic_file.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rocksql::atomic_file {
namespace {

namespace fs = std::filesystem;

std::atomic<uint64_t> g_tmp_file_seq{0};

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
                            "atomic_file: write failed for {}: {}", label,
                            std::strerror(errno));
    }
    if (n == 0) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "atomic_file: short write for {}", label);
    }
    written += static_cast<size_t>(n);
  }

  return Status::Ok();
}

[[nodiscard]] Status FsyncFd(int fd, std::string_view label) {
  while (::fsync(fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "atomic_file: fsync failed for {}: {}", label,
                          std::strerror(errno));
  }

  return Status::Ok();
}

}  // namespace

Status ReadEntireFile(const fs::path& path, std::string* out) {
  if (out == nullptr) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "atomic_file::ReadEntireFile: null output pointer");
  }

  const std::string path_str = path.string();
  const int fd = ::open(path_str.c_str(), O_RDONLY);
  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "atomic_file: failed to open {}: {}", path_str,
                          std::strerror(errno));
  }

  const off_t sz = ::lseek(fd, 0, SEEK_END);
  if (sz < 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "atomic_file: lseek failed for {}: {}", path_str,
                          std::strerror(err));
  }
  if (::lseek(fd, 0, SEEK_SET) < 0) {
    const int err = errno;
    ::close(fd);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "atomic_file: rewind failed for {}: {}", path_str,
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
                            "atomic_file: read failed for {}: {}", path_str,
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
                          "atomic_file: truncated read for {}", path_str);
  }

  return Status::Ok();
}

Status FsyncDirectory(const fs::path& dir_path) {
  const std::string dir_str = dir_path.string();
  const int dir_fd = ::open(dir_str.c_str(), O_RDONLY);
  if (dir_fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "atomic_file: open dir {} failed: {}", dir_str,
                          std::strerror(errno));
  }

  Status st = Status::Ok();
  while (::fsync(dir_fd) != 0) {
    if (errno == EINTR) {
      continue;
    }
    if (errno == EINVAL) {
      // Some virtual/network filesystems do not support directory fsync.
      break;
    }
    st = Status::Errorf(SqlState::INTERNAL_ERROR,
                        "atomic_file: fsync dir {} failed: {}", dir_str,
                        std::strerror(errno));
    break;
  }

  ::close(dir_fd);
  return st;
}

Status WriteFileAtomically(const fs::path& dest_path, std::string_view bytes) {
  if (dest_path.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "atomic_file::WriteFileAtomically: empty dest_path");
  }

  const fs::path parent_dir =
      dest_path.has_parent_path() ? dest_path.parent_path() : fs::path(".");
  std::error_code ec;
  fs::create_directories(parent_dir, ec);
  if (ec) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "atomic_file: create_directories {} failed: {}",
                          parent_dir.string(), ec.message());
  }

  const std::string final_str = dest_path.string();
  const uint64_t seq = g_tmp_file_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string tmp_str =
      final_str + ".tmp." + std::to_string(static_cast<uint64_t>(::getpid())) +
      "." + std::to_string(seq);

  const int fd = ::open(tmp_str.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "atomic_file: failed to open {}: {}", tmp_str,
                          std::strerror(errno));
  }

  Status st = WriteAllFd(fd, bytes.data(), bytes.size(), tmp_str);
  if (st.ok()) {
    st = FsyncFd(fd, tmp_str);
  }
  ::close(fd);

  if (!st.ok()) {
    fs::remove(tmp_str, ec);
    return st;
  }

  if (::rename(tmp_str.c_str(), final_str.c_str()) != 0) {
    const int err = errno;
    fs::remove(tmp_str, ec);
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "atomic_file: atomic rename {} -> {} failed: {}",
                          tmp_str, final_str, std::strerror(err));
  }

  return FsyncDirectory(parent_dir);
}

}  // namespace rocksql::atomic_file
