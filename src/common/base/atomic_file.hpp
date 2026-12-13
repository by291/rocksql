#pragma once

// =============================================================================
// common/base/atomic_file.hpp — Crash-Safe Atomic File & Directory I/O Helpers
// =============================================================================
//
// Shared durability primitives for sidecar disk artifacts (`src/columnar/` PAX
// manifests and `src/vector_index/` HNSW snapshots & manifests):
//   - `WriteFileAtomically`: writes payload to a unique sibling `.tmp.<pid>.<n>`
//     file, calls `fsync` on the file descriptor, atomically renames over the
//     destination path, and calls `fsync` on the parent directory.
//   - `ReadEntireFile`: reads an entire regular file into a `std::string` with
//     EINTR retry and truncated-read detection.
//   - `FsyncDirectory`: flushes directory metadata after file creation/rename
//     or unlink.
// =============================================================================

#include <filesystem>
#include <string>
#include <string_view>

#include "common/base/status.hpp"

namespace rocksql::atomic_file {

// Reads the complete contents of `path` into `*out`.
[[nodiscard]] Status ReadEntireFile(const std::filesystem::path& path,
                                    std::string* out);

// Flushes directory entries for `dir_path` via POSIX `fsync` (tolerating
// `EINVAL` on filesystems that do not support directory fsync).
[[nodiscard]] Status FsyncDirectory(const std::filesystem::path& dir_path);

// Durably writes `bytes` to `dest_path` using the crash-safe sequence:
//   create parent dirs -> write `.tmp.<pid>.<seq>` -> `fsync(fd)` ->
//   `rename(tmp, dest)` -> `fsync(parent_dir)`.
// On any error prior to `rename`, removes the partial temporary file.
[[nodiscard]] Status WriteFileAtomically(const std::filesystem::path& dest_path,
                                         std::string_view bytes);

}  // namespace rocksql::atomic_file
