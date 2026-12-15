// =============================================================================
// common/base/atomic_file.cpp — Crash-Safe Atomic File & Directory I/O Helpers
// =============================================================================

#include "common/base/atomic_file.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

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

size_t SweepTempFiles(const fs::path& dir_path) noexcept {
  if (dir_path.empty()) {
    return 0u;
  }

  std::error_code ec;
  if (!fs::exists(dir_path, ec) || ec || !fs::is_directory(dir_path, ec) ||
      ec) {
    return 0u;
  }

  std::vector<fs::path> to_remove;
  {
    fs::directory_iterator it(dir_path, ec);
    if (ec) {
      return 0u;
    }

    // Collect matching entries before unlinking to avoid mutating the
    // directory stream during iteration (unspecified behavior per C++20
    // `[fs.class.directory_iterator]`).
    for (; it != fs::directory_iterator(); it.increment(ec)) {
      if (ec) {
        break;
      }

      const fs::directory_entry& entry = *it;
      std::error_code entry_ec;
      if (entry.is_symlink(entry_ec) || entry_ec) {
        continue;
      }
      if (!entry.is_regular_file(entry_ec) || entry_ec) {
        continue;
      }

      const std::string fname = entry.path().filename().string();
      if (fname.find(".tmp") == std::string::npos) {
        continue;
      }

      to_remove.push_back(entry.path());
    }
  }

  size_t removed = 0;
  for (const fs::path& p : to_remove) {
    std::error_code rm_ec;
    if (fs::remove(p, rm_ec) && !rm_ec) {
      ++removed;
    }
  }

  if (removed > 0u) {
    (void)FsyncDirectory(dir_path);
  }
  return removed;
}

size_t SweepOrphanPrefixDirs(
    const fs::path& root_dir, std::string_view prefix,
    const std::function<bool(uint64_t)>& is_live_id) noexcept {
  if (root_dir.empty() || prefix.empty() || !is_live_id) {
    return 0u;
  }

  std::error_code ec;
  if (!fs::exists(root_dir, ec) || ec || !fs::is_directory(root_dir, ec) ||
      ec) {
    return 0u;
  }

  std::vector<fs::path> to_remove;
  {
    fs::directory_iterator it(root_dir, ec);
    if (ec) {
      return 0u;
    }

    // Snapshot candidate paths first so `fs::remove_all()` never mutates the
    // directory stream while `fs::directory_iterator` is active.
    for (; it != fs::directory_iterator(); it.increment(ec)) {
      if (ec) {
        break;
      }

      const fs::directory_entry& entry = *it;
      std::error_code entry_ec;
      if (entry.is_symlink(entry_ec) || entry_ec) {
        // Never follow or delete symlinks when sweeping artifact roots.
        continue;
      }

      const std::string fname = entry.path().filename().string();
      if (fname.find(".tmp") != std::string::npos) {
        to_remove.push_back(entry.path());
        continue;
      }

      if (!entry.is_directory(entry_ec) || entry_ec) {
        continue;
      }

      const std::string_view sv(fname);
      if (!sv.starts_with(prefix)) {
        continue;
      }

      const std::string_view suffix = sv.substr(prefix.size());
      if (suffix.empty() || suffix.front() < '0' || suffix.front() > '9') {
        continue;
      }

      uint64_t parsed_id = 0;
      const auto [ptr, parse_ec] = std::from_chars(
          suffix.data(), suffix.data() + suffix.size(), parsed_id);
      if (parse_ec != std::errc{} || ptr != suffix.data() + suffix.size()) {
        continue;
      }

      if (is_live_id(parsed_id)) {
        continue;
      }

      to_remove.push_back(entry.path());
    }
  }

  size_t removed = 0;
  for (const fs::path& p : to_remove) {
    std::error_code rm_ec;
    const std::uintmax_t n = fs::remove_all(p, rm_ec);
    if (!rm_ec && n > 0u) {
      ++removed;
    }
  }

  if (removed > 0u) {
    (void)FsyncDirectory(root_dir);
  }
  return removed;
}

}  // namespace rocksql::atomic_file
