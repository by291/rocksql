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

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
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

// Removes non-recursively all regular files in `dir_path` whose filename
// contains `".tmp"`, then fsyncs `dir_path` if any file was removed.
// Missing directories and I/O errors are tolerated silently (returns count of
// files removed).
[[nodiscard]] size_t SweepTempFiles(
    const std::filesystem::path& dir_path) noexcept;

// Scans `root_dir` on crash-recovery startup and removes:
//   1. Any entry whose filename contains `".tmp"` (partial temp files or
//      staging directories left behind by a mid-build crash), and
//   2. Any real subdirectory (never a symlink or regular file) whose filename
//      matches `<prefix><uint64>` (strict base-10 digits, no sign/whitespace or
//      trailing characters) and for which `is_live_id(id)` returns `false`.
// Unrelated entries, symlinks, non-numeric directories (e.g., `g_backup`,
// `g_`, `g_12abc`), and regular files matching `<prefix><uint64>` are left
// untouched. Calls `FsyncDirectory(root_dir)` when at least one entry is
// removed. Returns total entries removed (`0` if `root_dir` does not exist or
// `is_live_id` is null).
[[nodiscard]] size_t SweepOrphanPrefixDirs(
    const std::filesystem::path& root_dir, std::string_view prefix,
    const std::function<bool(uint64_t)>& is_live_id) noexcept;

}  // namespace rocksql::atomic_file
