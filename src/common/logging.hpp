#pragma once

// =============================================================================
// common/logging.hpp — Centralized Structured Logging & SQL Log Sanitization
// =============================================================================
//
// Wraps `spdlog` with a single deterministic initialization entry point for
// `rocksql-server` and embedded tools:
//   - Unified single-line log pattern (`[ts] [level] [t:tid] message`)
//   - Colorized `stderr` sink plus optional rotating file sink (50 MiB × 5)
//   - Case-insensitive log-level parsing (`trace|debug|info|warn|error|off`)
//   - `FormatSqlForLog()` sanitizer that collapses multi-line / control
//     whitespace and UTF-8-safely truncates long SQL statements so log records
//     never break line framing.
// =============================================================================

#include <spdlog/common.h>

#include <cstddef>
#include <string>
#include <string_view>

#include "common/config.hpp"
#include "common/status.hpp"

namespace rocksql {

// Configuration parameters controlling RockSQL's default `spdlog` logger.
struct LogConfig {
  // Minimum severity level emitted (`trace`, `debug`, `info`, `warn`, `error`,
  // `off`).
  std::string level = "info";

  // Optional filesystem path for an additional rotating file sink. When empty,
  // only the colorized stderr sink is registered.
  std::string file_path;

  // Rotation limits used when `file_path` is non-empty (50 MiB × 5 files).
  size_t max_file_bytes = 50u * 1024u * 1024u;
  size_t max_files = 5;

  // Convenience constructor projecting logging knobs directly from `DbConfig`.
  static LogConfig FromDbConfig(const DbConfig& cfg) {
    LogConfig out;
    out.level = cfg.log_level;
    out.file_path = cfg.log_file;
    return out;
  }
};

// Parses a textual severity name (case-insensitive: `trace`, `debug`, `info`,
// `warn`/`warning`, `error`/`err`, `off`) into `spdlog::level::level_enum`.
[[nodiscard]] Result<spdlog::level::level_enum> ParseLogLevel(
    std::string_view level_str);

// Configures and registers RockSQL's default `spdlog` logger. Safe to call
// repeatedly (e.g., in unit tests). Never throws across engine boundaries;
// filesystem errors opening `file_path` are returned as `Status`.
[[nodiscard]] Status InitLogging(const LogConfig& config);

// Formats arbitrary SQL text into a compact single-line excerpt suitable for
// structured `sql="..."` log fields:
//   - Strips leading/trailing ASCII whitespace and control bytes.
//   - Collapses internal runs of whitespace / `\r` / `\n` / `\t` / control
//     bytes into a single ASCII space so user input cannot forge fake log lines.
//   - Truncates cleanly to at most `max_len` bytes on a UTF-8 codepoint
//     boundary and appends `"..."` when truncated.
[[nodiscard]] std::string FormatSqlForLog(std::string_view sql,
                                          size_t max_len = 256);

}  // namespace rocksql
