#pragma once

// =============================================================================
// tests/common/test_temp_dir.hpp — Isolated Temporary Directory RAII Helper
// =============================================================================
//
// Zero-dependency GTest fixture providing unique per-test temporary directories
// safe under parallel `ctest -j` execution and parameterized GTest names:
//   - Strictly zero `src/` includes (only `<gtest/gtest.h>`, POSIX `<unistd.h>`,
//     and the C++ standard library) so any test tier can include it freely.
//   - Sanitizes non-alphanumeric characters (such as `/` in parameterized test
//     names `Suite/Test/0`) to `_` so generated paths stay single-level.
//   - Embeds PID, `steady_clock` nonce, and an atomic sequence counter so
//     concurrent test processes and repeated invocations never collide.
//   - Uses non-throwing `std::filesystem` APIs in construction, directory
//     creation, and teardown so transient errors never abort test runs.
// =============================================================================

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

namespace rocksql::test {

namespace detail {

// Replaces non-alphanumeric characters (except `_`) with `_` so parameterized
// GTest names like `Suite/Case/0` flatten safely into a single directory name.
inline void AppendSanitizedName(std::string_view input, std::string* out) {
  out->reserve(out->size() + input.size());
  for (char ch : input) {
    const unsigned char uch = static_cast<unsigned char>(ch);
    out->push_back((std::isalnum(uch) != 0 || ch == '_') ? ch : '_');
  }
}

}  // namespace detail

// Creates a unique temporary directory path under `temp_directory_path()` and
// removes it on destruction using non-throwing `std::filesystem` APIs so test
// teardown never terminates due to transient cleanup errors.
class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string_view prefix = "rocksql_test") {
    static std::atomic<uint64_t> next_id{1};

    const uint64_t pid = static_cast<uint64_t>(::getpid());
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    const uint64_t seq = next_id.fetch_add(1, std::memory_order_relaxed);

    std::string name;
    detail::AppendSanitizedName(prefix, &name);

    if (const auto* info =
            ::testing::UnitTest::GetInstance()->current_test_info();
        info != nullptr) {
      name.push_back('_');
      detail::AppendSanitizedName(info->name(), &name);
    }

    name.push_back('_');
    name.append(std::to_string(pid));
    name.push_back('_');
    name.append(std::to_string(nonce));
    name.push_back('_');
    name.append(std::to_string(seq));

    std::error_code ec;
    std::filesystem::path base = std::filesystem::temp_directory_path(ec);
    if (ec) {
      base = std::filesystem::path("/tmp");
      ec.clear();
    }

    path_ = base / name;

    // Guarantee a clean path before callers or `Database::Open()` use it.
    std::filesystem::remove_all(path_, ec);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;
  ScopedTempDir(ScopedTempDir&&) = delete;
  ScopedTempDir& operator=(ScopedTempDir&&) = delete;

  // Optionally pre-creates the directory tree using non-throwing APIs.
  // Returns `true` if the directory exists or was created without error.
  bool CreateDir() const {
    std::error_code ec;
    std::filesystem::create_directories(path_, ec);
    return !ec;
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

  [[nodiscard]] std::string string() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

}  // namespace rocksql::test
