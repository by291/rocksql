#pragma once

// =============================================================================
// server/cli_config.hpp — CLI11-Backed Server Configuration Parser
// =============================================================================
//
// Parses `rocksql-server` command-line flags, `ROCKSQL_*` environment variable
// fallbacks, and optional `--config` INI/TOML files into a validated `DbConfig`
// without leaking `<CLI/CLI.hpp>` into engine headers.
// =============================================================================

#include <string>

#include "common/base/config.hpp"

namespace rocksql {

// Outcome of parsing `rocksql-server` CLI arguments.
enum class CliParseStatus {
  OK,       // Configuration parsed and validated; proceed to start server.
  EXIT_OK,  // Informational exit requested (e.g. `-h` / `--help`).
  ERROR,    // Invalid flag, value, range, or config file syntax.
};

struct CliParseResult {
  CliParseStatus status = CliParseStatus::OK;

  // Populated with help text (`EXIT_OK`) or diagnostic message (`ERROR`).
  std::string message;
};

// Detects host physical RAM in bytes (using `hw.memsize` on macOS or
// `_SC_PHYS_PAGES * _SC_PAGESIZE` on POSIX systems); returns `0` if unknown.
[[nodiscard]] uint64_t DetectHostPhysicalMemoryBytes() noexcept;

// Parses `argc`/`argv` (plus `ROCKSQL_*` environment fallbacks and optional
// `--config <path>`) into `*out_config`. Never throws C++ exceptions.
[[nodiscard]] CliParseResult ParseServerConfig(int argc,
                                               const char* const* argv,
                                               DbConfig* out_config);

}  // namespace rocksql
