// =============================================================================
// tests/unit/atomic_file_test.cpp — Atomic File & Orphan Sweep Unit Tests
// =============================================================================

#include "common/base/atomic_file.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace rocksql::atomic_file {
namespace {

namespace fs = std::filesystem;

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string& tag) {
    path_ = fs::temp_directory_path() /
            ("rocksql_atomic_file_test_" + tag + "_" +
             std::to_string(static_cast<uint64_t>(::getpid())));
    std::error_code ec;
    fs::remove_all(path_, ec);
    fs::create_directories(path_, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  [[nodiscard]] const fs::path& path() const noexcept { return path_; }

 private:
  fs::path path_;
};

void WriteRawFile(const fs::path& p, const std::string& content) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out << content;
}

TEST(AtomicFileTest, WriteReadAndSweepTempFiles) {
  ScopedTempDir tmp("sweep_tmp");
  const fs::path manifest = tmp.path() / "manifest.bin";
  ASSERT_TRUE(WriteFileAtomically(manifest, "payload_v1").ok());

  std::string roundtrip;
  ASSERT_TRUE(ReadEntireFile(manifest, &roundtrip).ok());
  EXPECT_EQ(roundtrip, "payload_v1");

  WriteRawFile(tmp.path() / "manifest.bin.tmp.123.1", "partial");
  WriteRawFile(tmp.path() / "seg_1.graph.tmp", "partial2");
  fs::create_directories(tmp.path() / "subdir.tmp");

  EXPECT_EQ(SweepTempFiles(tmp.path()), 2u);
  EXPECT_TRUE(fs::exists(manifest));
  EXPECT_FALSE(fs::exists(tmp.path() / "manifest.bin.tmp.123.1"));
  EXPECT_FALSE(fs::exists(tmp.path() / "seg_1.graph.tmp"));
  // SweepTempFiles only removes regular files, not subdirectories.
  EXPECT_TRUE(fs::exists(tmp.path() / "subdir.tmp"));

  // Missing directory is a clean zero-removal no-op.
  EXPECT_EQ(SweepTempFiles(tmp.path() / "does_not_exist"), 0u);
}

TEST(AtomicFileTest, SweepOrphanPrefixDirsStrictParsingAndSafety) {
  ScopedTempDir tmp("sweep_orphans");
  const fs::path root = tmp.path();

  // Live artifact dir and orphan artifact dir with nested file.
  fs::create_directories(root / "g_10");
  WriteRawFile(root / "g_10" / "manifest.bin", "live");
  fs::create_directories(root / "g_20");
  WriteRawFile(root / "g_20" / "manifest.bin", "orphan");

  // Stale temporary directory should be swept.
  fs::create_directories(root / "g_30.tmp");
  WriteRawFile(root / "g_30.tmp" / "partial", "tmp");

  // Unrelated / malformed / non-directory / symlink entries MUST survive.
  fs::create_directories(root / "g_backup");
  fs::create_directories(root / "g_");
  fs::create_directories(root / "g_12abc");
  fs::create_directories(root / "other_5");
  WriteRawFile(root / "g_99", "regular_file_not_dir");
  std::error_code ec;
  fs::create_directory_symlink(root / "g_10", root / "g_40", ec);
  ASSERT_FALSE(ec) << ec.message();

  const size_t removed =
      SweepOrphanPrefixDirs(root, "g_", [](uint64_t id) { return id == 10u; });
  EXPECT_EQ(removed, 2u);

  EXPECT_TRUE(fs::exists(root / "g_10" / "manifest.bin"));
  EXPECT_FALSE(fs::exists(root / "g_20"));
  EXPECT_FALSE(fs::exists(root / "g_30.tmp"));

  EXPECT_TRUE(fs::exists(root / "g_backup"));
  EXPECT_TRUE(fs::exists(root / "g_"));
  EXPECT_TRUE(fs::exists(root / "g_12abc"));
  EXPECT_TRUE(fs::exists(root / "other_5"));
  EXPECT_TRUE(fs::exists(root / "g_99"));
  EXPECT_TRUE(fs::is_symlink(root / "g_40"));

  // Missing root dir or null predicate is safe.
  EXPECT_EQ(SweepOrphanPrefixDirs(root / "missing", "g_",
                                  [](uint64_t) { return false; }),
            0u);
  EXPECT_EQ(SweepOrphanPrefixDirs(root, "g_", nullptr), 0u);

  // Batch sweep across many orphan & live dirs removes every orphan cleanly.
  ScopedTempDir batch_tmp("sweep_batch");
  for (uint64_t i = 1; i <= 50; ++i) {
    fs::create_directories(batch_tmp.path() / ("g_" + std::to_string(i)));
  }
  const size_t batch_removed = SweepOrphanPrefixDirs(
      batch_tmp.path(), "g_", [](uint64_t id) { return (id % 2u) == 0u; });
  EXPECT_EQ(batch_removed, 25u);
  for (uint64_t i = 1; i <= 50; ++i) {
    EXPECT_EQ(fs::exists(batch_tmp.path() / ("g_" + std::to_string(i))),
              (i % 2u) == 0u);
  }
}

}  // namespace
}  // namespace rocksql::atomic_file
