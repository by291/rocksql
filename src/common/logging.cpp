// =============================================================================
// common/logging.cpp — Centralized Structured Logging Implementation
// =============================================================================

#include "common/logging.hpp"

#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/text_utils.hpp"

namespace rocksql {
namespace {

// Unified single-line log pattern carrying millisecond timestamp, colorized
// severity level, OS thread id, and structured `key=value` payload.
constexpr const char* kLogPattern = "[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [t:%t] %v";

// Returns true for ASCII whitespace or control bytes (`<= 0x20` or `0x7F`)
// that should be collapsed into a single space inside single-line SQL logs.
bool IsLogWhitespaceOrControl(unsigned char ch) noexcept {
  return ch <= 0x20 || ch == 0x7F;
}

}  // namespace

Result<spdlog::level::level_enum> ParseLogLevel(std::string_view level_str) {
  std::string lower;
  lower.reserve(level_str.size());
  for (char ch : level_str) {
    lower.push_back(text_utils::ToLowerAscii(ch));
  }

  if (lower == "trace") {
    return spdlog::level::trace;
  }
  if (lower == "debug") {
    return spdlog::level::debug;
  }
  if (lower == "info") {
    return spdlog::level::info;
  }
  if (lower == "warn" || lower == "warning") {
    return spdlog::level::warn;
  }
  if (lower == "error" || lower == "err") {
    return spdlog::level::err;
  }
  if (lower == "off") {
    return spdlog::level::off;
  }

  return Status::Errorf(
      SqlState::INVALID_TEXT_REPRESENTATION,
      "invalid log level '{}'; expected trace|debug|info|warn|error|off",
      level_str);
}

Status InitLogging(const LogConfig& config) {
  auto level_res = ParseLogLevel(config.level);
  if (!level_res.ok()) {
    return level_res.status();
  }
  const spdlog::level::level_enum level = level_res.value();

  try {
    std::vector<spdlog::sink_ptr> sinks;
    sinks.push_back(std::make_shared<spdlog::sinks::stderr_color_sink_mt>());

    if (!config.file_path.empty()) {
      const size_t max_bytes =
          (config.max_file_bytes > 0) ? config.max_file_bytes : (1024u * 1024u);
      const size_t max_files = std::max<size_t>(config.max_files, 1);

      sinks.push_back(std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
          config.file_path, max_bytes, max_files));
    }

    auto logger =
        std::make_shared<spdlog::logger>("rocksql", sinks.begin(), sinks.end());
    logger->set_pattern(kLogPattern);
    logger->set_level(level);
    logger->flush_on(spdlog::level::warn);

    spdlog::set_default_logger(std::move(logger));
  } catch (const std::exception& ex) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to initialize logging (file='{}'): {}",
                          config.file_path, ex.what());
  }

  return Status::Ok();
}

std::string FormatSqlForLog(std::string_view sql, size_t max_len) {
  std::string out;
  out.reserve(std::min(sql.size(), max_len));

  bool pending_space = false;
  bool truncated = false;

  for (size_t i = 0; i < sql.size(); ++i) {
    const unsigned char byte = static_cast<unsigned char>(sql[i]);

    if (IsLogWhitespaceOrControl(byte)) {
      if (!out.empty()) {
        pending_space = true;
      }
      continue;
    }

    // Materialize a single collapsed space only when another non-whitespace
    // byte follows, so trailing whitespace after exact-`max_len` SQL never
    // triggers false truncation.
    const size_t needed = pending_space ? 2u : 1u;
    if (out.size() + needed > max_len) {
      truncated = true;
      break;
    }

    if (pending_space) {
      out.push_back(' ');
      pending_space = false;
    }

    out.push_back(static_cast<char>(byte));
  }

  if (!truncated) {
    return out;
  }

  // Never leave a partial multi-byte UTF-8 sequence when truncating on a byte
  // boundary: drop any trailing UTF-8 continuation bytes (`10xxxxxx`) and an
  // incomplete leading byte (`11xxxxxx`) whose codepoint did not fit.
  if (!out.empty() && (static_cast<unsigned char>(out.back()) & 0x80) != 0) {
    size_t lead = out.size() - 1;
    while (lead > 0 && (static_cast<unsigned char>(out[lead]) & 0xC0) == 0x80) {
      --lead;
    }

    const unsigned char lead_byte = static_cast<unsigned char>(out[lead]);
    size_t expected_len = 1;
    if ((lead_byte & 0xE0) == 0xC0) {
      expected_len = 2;
    } else if ((lead_byte & 0xF0) == 0xE0) {
      expected_len = 3;
    } else if ((lead_byte & 0xF8) == 0xF0) {
      expected_len = 4;
    }

    if (out.size() - lead < expected_len) {
      out.resize(lead);
    }
  }

  while (!out.empty() && out.back() == ' ') {
    out.pop_back();
  }

  out += "...";
  return out;
}

}  // namespace rocksql
