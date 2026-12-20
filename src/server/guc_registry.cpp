// =============================================================================
// server/guc_registry.cpp — Table-Driven PostgreSQL GUC Registry Implementation
// =============================================================================
//
// Implements all 49 supported configuration descriptors (50 map keys including
// the `"time zone"` alias) behind a single
// `ankerl::unordered_dense::map<std::string_view, const GucDescriptor*>` table:
//   - 30 writable `USERSET` parameters (plus `"time zone"` alias for
//     `"timezone"`)
//   - 12 startup-read-only `POSTMASTER_RO` parameters (`max_query_memory`,
//     `total_memory_budget`, `block_cache_bytes`, `rocksdb_write_buffer_bytes`,
//     `rocksdb_max_background_jobs`, `rocksdb_rate_limit_bytes_per_sec`,
//     `temp_file_limit`, `spill_io_limit_bytes_per_sec`, `gc_interval_ms`,
//     `auto_analyze_interval_ms`, `worker_threads`, `olap_max_cores`)
//   - 7 internal-read-only `INTERNAL_RO` parameters (`server_version`,
//     `transaction_*`, `default_transaction_*`)
// =============================================================================

#include "server/guc_registry.hpp"

#include <ankerl/unordered_dense.h>
#include <fmt/format.h>

#include <charconv>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/timezone.hpp"
#include "server/concurrency_policy.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// =============================================================================
// GUC Parsing & Formatting Helpers
// =============================================================================

std::string_view TrimAsciiWs(std::string_view sv) noexcept {
  auto is_ws = [](char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
  };
  while (!sv.empty() && is_ws(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && is_ws(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

std::string ToLowerAscii(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (char ch : sv) {
    out.push_back((ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a')
                                           : ch);
  }
  return out;
}

std::string_view PgIsolationDisplay(IsolationLevel iso) noexcept {
  switch (iso) {
    case IsolationLevel::REPEATABLE_READ:
      return "repeatable read";
    case IsolationLevel::READ_COMMITTED:
      return "read committed";
    case IsolationLevel::SERIALIZABLE:
      return "serializable";
  }
  return "repeatable read";
}

std::string_view PgReadOnlyDisplay(AccessMode mode) noexcept {
  return (mode == AccessMode::READ_ONLY) ? "on" : "off";
}

std::string_view PgDeferrableDisplay(bool deferrable) noexcept {
  return deferrable ? "on" : "off";
}

std::string_view PgPlanCacheModeDisplay(PlanCacheMode mode) noexcept {
  switch (mode) {
    case PlanCacheMode::AUTO:
      return "auto";
    case PlanCacheMode::FORCE_GENERIC_PLAN:
      return "force_generic_plan";
    case PlanCacheMode::FORCE_CUSTOM_PLAN:
      return "force_custom_plan";
  }
  return "auto";
}

Result<PlanCacheMode> ParsePlanCacheMode(std::string_view raw) {
  const std::string lowered = ToLowerAscii(raw);
  if (lowered == "auto") {
    return PlanCacheMode::AUTO;
  }
  if (lowered == "force_generic_plan") {
    return PlanCacheMode::FORCE_GENERIC_PLAN;
  }
  if (lowered == "force_custom_plan") {
    return PlanCacheMode::FORCE_CUSTOM_PLAN;
  }

  return Status::Errorf(
      SqlState::INVALID_PARAMETER_VALUE,
      "invalid value for parameter \"plan_cache_mode\": \"{}\"", raw);
}

// Parses a PostgreSQL `work_mem` size literal into exact bytes within
// `[kMinWorkMemBytes, kMaxWorkMemBytes]` (`[64kB, 1GB]`). Bare integers default
// to kilobytes (`kB`), matching PostgreSQL conventions.
Result<uint64_t> ParseWorkMemBytes(std::string_view raw) {
  const std::string_view sv = TrimAsciiWs(raw);
  if (sv.empty() || sv.front() < '0' || sv.front() > '9') {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid value for parameter \"work_mem\": \"{}\"",
                          raw);
  }

  uint64_t magnitude = 0;
  size_t pos = 0;
  while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') {
    const uint64_t digit = static_cast<uint64_t>(sv[pos] - '0');
    if (magnitude > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "value \"{}\" is out of range for parameter "
                            "\"work_mem\"",
                            raw);
    }
    magnitude = magnitude * 10ULL + digit;
    ++pos;
  }

  const std::string unit = ToLowerAscii(TrimAsciiWs(sv.substr(pos)));
  uint64_t multiplier = 1024ULL;
  if (unit.empty() || unit == "kb") {
    multiplier = 1024ULL;
  } else if (unit == "b") {
    multiplier = 1ULL;
  } else if (unit == "mb") {
    multiplier = 1024ULL * 1024ULL;
  } else if (unit == "gb") {
    multiplier = 1024ULL * 1024ULL * 1024ULL;
  } else {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid value for parameter \"work_mem\": \"{}\"",
                          raw);
  }

  if (magnitude > std::numeric_limits<uint64_t>::max() / multiplier) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "value \"{}\" is out of range for parameter "
                          "\"work_mem\"",
                          raw);
  }

  const uint64_t bytes = magnitude * multiplier;
  if (bytes < kMinWorkMemBytes || bytes > kMaxWorkMemBytes) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "\"{}\" is outside the valid range for parameter \"work_mem\" "
        "(64kB .. 1GB)",
        raw);
  }

  return bytes;
}

std::string FormatWorkMemBytes(uint64_t bytes) {
  constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kMiB = 1024ULL * 1024ULL;
  constexpr uint64_t kKiB = 1024ULL;

  if (bytes >= kGiB && (bytes % kGiB) == 0) {
    return fmt::format("{}GB", bytes / kGiB);
  }
  if (bytes >= kMiB && (bytes % kMiB) == 0) {
    return fmt::format("{}MB", bytes / kMiB);
  }
  if (bytes >= kKiB && (bytes % kKiB) == 0) {
    return fmt::format("{}kB", bytes / kKiB);
  }
  return fmt::format("{}B", bytes);
}

Result<uint64_t> ParseBoundedUint64Guc(std::string_view name,
                                       std::string_view raw, uint64_t min_val,
                                       uint64_t max_val) {
  const std::string_view trimmed = TrimAsciiWs(raw);
  uint64_t val = 0;
  const auto [ptr, ec] =
      std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), val);
  if (ec != std::errc{} || ptr != trimmed.data() + trimmed.size() ||
      val < min_val || val > max_val) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "invalid value for parameter \"{}\": \"{}\" (expected integer in "
        "[{}, {}])",
        name, raw, min_val, max_val);
  }
  return val;
}

Result<bool> ParsePgBoolGuc(std::string_view name, std::string_view raw) {
  const std::string lowered = ToLowerAscii(TrimAsciiWs(raw));
  if (lowered == "on" || lowered == "true" || lowered == "t" ||
      lowered == "yes" || lowered == "y" || lowered == "1") {
    return true;
  }
  if (lowered == "off" || lowered == "false" || lowered == "f" ||
      lowered == "no" || lowered == "n" || lowered == "0") {
    return false;
  }
  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "invalid value for parameter \"{}\": \"{}\"", name,
                        raw);
}

Result<double> ParsePgDoubleGuc(std::string_view name, std::string_view raw) {
  std::string_view sv = TrimAsciiWs(raw);
  if (sv.empty()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid value for parameter \"{}\": \"{}\"", name,
                          raw);
  }

  if (sv.front() == '+') {
    sv.remove_prefix(1);
    if (sv.empty() ||
        ((sv.front() < '0' || sv.front() > '9') && sv.front() != '.')) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "invalid value for parameter \"{}\": \"{}\"", name,
                            raw);
    }
  }

  // Reject hex floats (`0x...`, `-0x...`).
  const std::string_view check_hex =
      (!sv.empty() && sv.front() == '-') ? sv.substr(1) : sv;
  if (check_hex.size() >= 2 && check_hex[0] == '0' &&
      (check_hex[1] == 'x' || check_hex[1] == 'X')) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid value for parameter \"{}\": \"{}\"", name,
                          raw);
  }

  double val = 0.0;
  const char* begin = sv.data();
  const char* end = sv.data() + sv.size();
  const auto [ptr, ec] =
      std::from_chars(begin, end, val, std::chars_format::general);
  if (ec != std::errc{} || ptr != end || !std::isfinite(val)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid value for parameter \"{}\": \"{}\"", name,
                          raw);
  }

  if (val < 0.0 || val > kMaxCostParamValue) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "\"{}\" is outside the valid range for parameter \"{}\" (0 .. {:g})",
        raw, name, kMaxCostParamValue);
  }

  if (val == 0.0) {
    val = 0.0;  // Canonicalize `-0.0` -> `+0.0`.
  }
  return val;
}

Result<uint32_t> ParseMaxParallelWorkers(std::string_view raw) {
  std::string_view sv = TrimAsciiWs(raw);
  if (sv.empty()) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "invalid value for parameter \"max_parallel_workers_per_gather\": "
        "\"{}\"",
        raw);
  }

  bool negative = false;
  if (sv.front() == '-') {
    negative = true;
    sv.remove_prefix(1);
  } else if (sv.front() == '+') {
    sv.remove_prefix(1);
  }

  if (sv.empty()) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "invalid value for parameter \"max_parallel_workers_per_gather\": "
        "\"{}\"",
        raw);
  }

  uint64_t val = 0;
  for (char ch : sv) {
    if (ch < '0' || ch > '9') {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "invalid value for parameter \"max_parallel_workers_per_gather\": "
          "\"{}\"",
          raw);
    }
    if (val <= 1000) {
      val = val * 10 + static_cast<uint64_t>(ch - '0');
    }
  }

  if (negative || val > kMaxParallelWorkersPerGather) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "\"{}\" is outside the valid range for parameter "
                          "\"max_parallel_workers_per_gather\" (0 .. {})",
                          raw, kMaxParallelWorkersPerGather);
  }

  return static_cast<uint32_t>(val);
}

Result<std::vector<std::string>> ParseSearchPathString(std::string_view raw) {
  raw = TrimAsciiWs(raw);
  if (raw.empty()) {
    return std::vector<std::string>{};
  }

  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= raw.size()) {
    bool in_quotes = false;
    const size_t start = pos;
    while (pos < raw.size()) {
      if (raw[pos] == '"') {
        if (in_quotes && pos + 1 < raw.size() && raw[pos + 1] == '"') {
          pos += 2;
          continue;
        }
        in_quotes = !in_quotes;
      } else if (raw[pos] == ',' && !in_quotes) {
        break;
      }
      ++pos;
    }

    if (in_quotes) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "invalid list syntax in parameter \"search_path\"");
    }

    std::string_view seg = TrimAsciiWs(raw.substr(start, pos - start));
    if (seg.empty()) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "invalid list syntax in parameter \"search_path\"");
    }

    if (seg.size() >= 2 && seg.front() == '"' && seg.back() == '"') {
      seg.remove_prefix(1);
      seg.remove_suffix(1);
      std::string unquoted;
      unquoted.reserve(seg.size());
      for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '"' && i + 1 < seg.size() && seg[i + 1] == '"') {
          unquoted.push_back('"');
          ++i;
        } else {
          unquoted.push_back(seg[i]);
        }
      }
      if (!unquoted.empty()) {
        out.push_back(std::move(unquoted));
      }
    } else {
      out.push_back(ToLowerAscii(seg));
    }

    if (pos == raw.size()) {
      break;
    }
    ++pos;  // Consume ','
  }

  return out;
}

std::string FormatSearchPathDisplay(const std::vector<std::string>& path) {
  auto format_ident = [](std::string_view id) -> std::string {
    bool simple = !id.empty();
    if (simple) {
      const unsigned char c0 = static_cast<unsigned char>(id[0]);
      if ((c0 < 'a' || c0 > 'z') && c0 != '_') {
        simple = false;
      }
    }
    for (size_t i = 1; simple && i < id.size(); ++i) {
      const unsigned char ch = static_cast<unsigned char>(id[i]);
      if ((ch < 'a' || ch > 'z') && (ch < '0' || ch > '9') && ch != '_') {
        simple = false;
      }
    }
    if (simple) {
      return std::string(id);
    }

    std::string quoted;
    quoted.reserve(id.size() + 2);
    quoted.push_back('"');
    for (char ch : id) {
      if (ch == '"') {
        quoted.push_back('"');
      }
      quoted.push_back(ch);
    }
    quoted.push_back('"');
    return quoted;
  };

  std::string out;
  for (size_t i = 0; i < path.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += format_ident(path[i]);
  }
  return out;
}

// =============================================================================
// Descriptor Table Definitions
// =============================================================================

struct GucDescriptor {
  std::string_view name;
  GucMutability mutability = GucMutability::USERSET;

  // Parses, validates, and applies `stmt` onto `ctx.config`. Null for read-only
  // GUCs (rejected before invocation using `mutability`).
  std::function<Status(const ast::SetGucStmt&, bool persist_session,
                       bool apply_effective, const GucSetContext&)>
      set_fn;

  // Formats the active display value for `SHOW <name>`.
  std::function<std::string(const GucShowContext&)> show_fn;
};

// Transparent hash/equality for zero-allocation `std::string_view` lookup in
// `ankerl::unordered_dense::map`.
struct SvHash {
  using is_transparent = void;
  using is_avalanching = void;

  [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
    return ankerl::unordered_dense::hash<std::string_view>{}(sv);
  }
};

struct SvEqual {
  using is_transparent = void;

  [[nodiscard]] bool operator()(std::string_view a,
                                std::string_view b) const noexcept {
    return a == b;
  }
};

// Factory helpers for repetitive typed GUC categories (timeouts, booleans,
// cost weights) so each parameter is a single declarative line in the table.
GucDescriptor MakeTimeoutGuc(std::string_view name,
                             uint64_t SessionGucs::* field) {
  return GucDescriptor{
      name,
      GucMutability::USERSET,
      [field](const ast::SetGucStmt& stmt, bool persist_session,
              bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t new_val = ctx.config->reset_baseline().*field;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParsePgTimeoutMs(stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().*field = new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().*field = new_val;
        }
        return Status::Ok();
      },
      [field](const GucShowContext& ctx) -> std::string {
        return FormatPgTimeoutMs(ctx.config->effective().*field);
      },
  };
}

Result<int64_t> ParseLogMinDurationStatementMs(std::string_view raw) {
  const std::string_view sv = TrimAsciiWs(raw);
  if (sv.empty()) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "invalid value for parameter \"log_min_duration_statement\": \"{}\"",
        raw);
  }

  const std::string lowered = ToLowerAscii(sv);
  if (lowered == "-1" || lowered == "-1ms") {
    return int64_t{-1};
  }
  if (sv.front() == '-') {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "\"{}\" is outside the valid range for parameter "
                          "\"log_min_duration_statement\" (-1 .. {}ms)",
                          raw, kMaxPgTimeoutMs);
  }

  auto ms_res = ParsePgTimeoutMs(raw);
  if (!ms_res.ok()) {
    return ms_res.status();
  }
  return static_cast<int64_t>(ms_res.value());
}

std::string FormatLogMinDurationStatementMs(int64_t ms) {
  if (ms < 0) {
    return "-1";
  }
  return FormatPgTimeoutMs(static_cast<uint64_t>(ms));
}

GucDescriptor MakeOptToggleBoolGuc(std::string_view name,
                                   bool OptimizerToggles::* field) {
  return GucDescriptor{
      name,
      GucMutability::USERSET,
      [field](const ast::SetGucStmt& stmt, bool persist_session,
              bool apply_effective, const GucSetContext& ctx) -> Status {
        bool new_val = ctx.config->reset_baseline().optimizer.toggles.*field;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParsePgBoolGuc(stmt.name, stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().optimizer.toggles.*field = new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().optimizer.toggles.*field = new_val;
        }
        return Status::Ok();
      },
      [field](const GucShowContext& ctx) -> std::string {
        return (ctx.config->effective().optimizer.toggles.*field) ? "on"
                                                                  : "off";
      },
  };
}

GucDescriptor MakeOptConfigBoolGuc(std::string_view name,
                                   bool OptimizerConfig::* field) {
  return GucDescriptor{
      name,
      GucMutability::USERSET,
      [field](const ast::SetGucStmt& stmt, bool persist_session,
              bool apply_effective, const GucSetContext& ctx) -> Status {
        bool new_val = ctx.config->reset_baseline().optimizer.*field;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParsePgBoolGuc(stmt.name, stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().optimizer.*field = new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().optimizer.*field = new_val;
        }
        return Status::Ok();
      },
      [field](const GucShowContext& ctx) -> std::string {
        return (ctx.config->effective().optimizer.*field) ? "on" : "off";
      },
  };
}

GucDescriptor MakeSessionBoolGuc(std::string_view name,
                                 bool SessionGucs::* field) {
  return GucDescriptor{
      name,
      GucMutability::USERSET,
      [field](const ast::SetGucStmt& stmt, bool persist_session,
              bool apply_effective, const GucSetContext& ctx) -> Status {
        bool new_val = ctx.config->reset_baseline().*field;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParsePgBoolGuc(stmt.name, stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().*field = new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().*field = new_val;
        }
        return Status::Ok();
      },
      [field](const GucShowContext& ctx) -> std::string {
        return (ctx.config->effective().*field) ? "on" : "off";
      },
  };
}

GucDescriptor MakeCostParamGuc(std::string_view name,
                               double CostParameters::* field) {
  return GucDescriptor{
      name,
      GucMutability::USERSET,
      [field](const ast::SetGucStmt& stmt, bool persist_session,
              bool apply_effective, const GucSetContext& ctx) -> Status {
        double new_val = ctx.config->reset_baseline().optimizer.cost.*field;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParsePgDoubleGuc(stmt.name, stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().optimizer.cost.*field = new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().optimizer.cost.*field = new_val;
        }
        return Status::Ok();
      },
      [field](const GucShowContext& ctx) -> std::string {
        return fmt::format("{:g}",
                           ctx.config->effective().optimizer.cost.*field);
      },
  };
}

}  // namespace

// =============================================================================
// GucRegistry::Impl & Table Registration
// =============================================================================

struct GucRegistry::Impl {
  std::vector<GucDescriptor> descriptors;
  ankerl::unordered_dense::map<std::string_view, const GucDescriptor*, SvHash,
                               SvEqual>
      by_name;
};

GucRegistry::GucRegistry() : impl_(std::make_unique<Impl>()) {
  std::vector<GucDescriptor>& d = impl_->descriptors;
  d.reserve(66);

  // --- 1. Session Timeouts & Logging (4 writable + 2 process-global) -------
  d.push_back(
      MakeTimeoutGuc("statement_timeout", &SessionGucs::statement_timeout_ms));
  d.push_back(MakeTimeoutGuc("idle_in_transaction_session_timeout",
                             &SessionGucs::idle_in_txn_timeout_ms));
  d.push_back(MakeTimeoutGuc("lock_timeout", &SessionGucs::lock_timeout_ms));

  d.push_back(GucDescriptor{
      "log_min_duration_statement",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        int64_t new_val =
            ctx.config->reset_baseline().log_min_duration_statement_ms;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseLogMinDurationStatementMs(stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().log_min_duration_statement_ms = new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().log_min_duration_statement_ms =
              new_val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return FormatLogMinDurationStatementMs(
            ctx.config->effective().log_min_duration_statement_ms);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.log_level",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        const std::string_view target =
            (stmt.is_default || stmt.is_reset)
                ? (ctx.db_config != nullptr
                       ? std::string_view(ctx.db_config->log_level)
                       : std::string_view("info"))
                : std::string_view(stmt.value_text);
        auto parsed = ParseLogLevel(target);
        if (!parsed.ok()) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value for parameter \"rocksql.log_level\": \"{}\"",
              target);
        }
        const LogLevel old_level = GetGlobalLogLevel();
        const LogLevel new_level = parsed.value();
        SetGlobalLogLevel(new_level);
        RSQL_LOG(AUDIT, INFO, "guc_log_level_changed",
                 KV("old_level", LogLevelName(old_level)),
                 KV("new_level", LogLevelName(new_level)),
                 KV("is_reset", stmt.is_default || stmt.is_reset));
        return Status::Ok();
      },
      [](const GucShowContext& /*ctx*/) -> std::string {
        return std::string(LogLevelName(GetGlobalLogLevel()));
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.log_components",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        const std::string_view target =
            (stmt.is_default || stmt.is_reset)
                ? (ctx.db_config != nullptr
                       ? std::string_view(ctx.db_config->log_components)
                       : std::string_view(""))
                : std::string_view(stmt.value_text);
        const std::string old_spec = FormatComponentLogLevels();
        if (Status st = ApplyComponentLogLevels(target); !st.ok()) {
          return st;
        }
        const std::string new_spec = FormatComponentLogLevels();
        RSQL_LOG(AUDIT, INFO, "guc_log_components_changed",
                 KV("old_components", old_spec), KV("new_components", new_spec),
                 KV("is_reset", stmt.is_default || stmt.is_reset));
        return Status::Ok();
      },
      [](const GucShowContext& /*ctx*/) -> std::string {
        return FormatComponentLogLevels();
      },
  });

  // --- 2. Memory & Concurrency (2 writable + 12 startup-RO) ----------------
  d.push_back(GucDescriptor{
      "work_mem",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t new_val =
            ctx.config->reset_baseline().optimizer.work_mem_bytes;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseWorkMemBytes(stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().optimizer.work_mem_bytes = new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().optimizer.work_mem_bytes = new_val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return FormatWorkMemBytes(
            ctx.config->effective().optimizer.work_mem_bytes);
      },
  });

  d.push_back(GucDescriptor{
      "max_parallel_workers_per_gather",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint32_t new_val =
            ctx.config->reset_baseline().optimizer.max_parallel_workers;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseMaxParallelWorkers(stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().optimizer.max_parallel_workers =
              new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().optimizer.max_parallel_workers =
              new_val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(
            ctx.config->effective().optimizer.max_parallel_workers);
      },
  });

  d.push_back(GucDescriptor{
      "max_query_memory",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t bytes = (ctx.db_config != nullptr)
                                   ? ctx.db_config->max_query_memory_bytes
                                   : 0u;
        return FormatWorkMemBytes(bytes);
      },
  });

  d.push_back(GucDescriptor{
      "total_memory_budget",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t bytes = (ctx.db_config != nullptr)
                                   ? ctx.db_config->total_memory_budget_bytes
                                   : 0u;
        return FormatWorkMemBytes(bytes);
      },
  });

  d.push_back(GucDescriptor{
      "block_cache_bytes",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t bytes =
            (ctx.db_config != nullptr) ? ctx.db_config->block_cache_bytes : 0u;
        return FormatWorkMemBytes(bytes);
      },
  });

  d.push_back(GucDescriptor{
      "rocksdb_write_buffer_bytes",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t bytes = (ctx.db_config != nullptr)
                                   ? ctx.db_config->rocksdb_write_buffer_bytes
                                   : 0u;
        return FormatWorkMemBytes(bytes);
      },
  });

  d.push_back(GucDescriptor{
      "rocksdb_max_background_jobs",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint32_t jobs = (ctx.db_config != nullptr)
                                  ? ctx.db_config->rocksdb_max_background_jobs
                                  : 0u;
        return std::to_string(jobs);
      },
  });

  d.push_back(GucDescriptor{
      "rocksdb_rate_limit_bytes_per_sec",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t bps =
            (ctx.db_config != nullptr)
                ? ctx.db_config->rocksdb_rate_limit_bytes_per_sec
                : 0u;
        return std::to_string(bps);
      },
  });

  d.push_back(GucDescriptor{
      "temp_file_limit",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t bytes = (ctx.db_config != nullptr)
                                   ? ctx.db_config->temp_file_limit_bytes
                                   : 0u;
        return FormatWorkMemBytes(bytes);
      },
  });

  d.push_back(GucDescriptor{
      "spill_io_limit_bytes_per_sec",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t bps = (ctx.db_config != nullptr)
                                 ? ctx.db_config->spill_io_limit_bytes_per_sec
                                 : 0u;
        return std::to_string(bps);
      },
  });

  d.push_back(GucDescriptor{
      "gc_interval_ms",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t ms =
            (ctx.db_config != nullptr) ? ctx.db_config->gc_interval_ms : 0u;
        return std::to_string(ms);
      },
  });

  d.push_back(GucDescriptor{
      "auto_analyze_interval_ms",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t ms = (ctx.db_config != nullptr)
                                ? ctx.db_config->auto_analyze_interval_ms
                                : 0u;
        return std::to_string(ms);
      },
  });

  d.push_back(GucDescriptor{
      "partition_maintenance_interval_ms",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t ms =
            (ctx.db_config != nullptr)
                ? ctx.db_config->partition_maintenance_interval_ms
                : 0u;
        return std::to_string(ms);
      },
  });

  d.push_back(GucDescriptor{
      "worker_threads",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        if (ctx.resolved_worker_threads > 0) {
          return std::to_string(ctx.resolved_worker_threads);
        }
        const ConcurrencyPolicy resolved = ConcurrencyPolicy::Resolve(
            (ctx.db_config != nullptr) ? *ctx.db_config : DbConfig{});
        return std::to_string(resolved.compute_cores);
      },
  });

  d.push_back(GucDescriptor{
      "olap_max_cores",
      GucMutability::POSTMASTER_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        if (ctx.resolved_olap_max_cores > 0) {
          return std::to_string(ctx.resolved_olap_max_cores);
        }
        const ConcurrencyPolicy resolved = ConcurrencyPolicy::Resolve(
            (ctx.db_config != nullptr) ? *ctx.db_config : DbConfig{});
        return std::to_string(resolved.olap_max_cores);
      },
  });

  // --- 3. Optimizer Toggles (12) & Optimizer Config Bools (2) --------------
  d.push_back(MakeOptToggleBoolGuc("enable_runtime_filter",
                                   &OptimizerToggles::enable_runtime_filter));
  d.push_back(MakeOptToggleBoolGuc("enable_seqscan",
                                   &OptimizerToggles::enable_seqscan));
  d.push_back(MakeOptToggleBoolGuc("enable_columnar_scan",
                                   &OptimizerToggles::enable_columnar_scan));
  d.push_back(MakeOptToggleBoolGuc("enable_indexscan",
                                   &OptimizerToggles::enable_indexscan));
  d.push_back(MakeOptToggleBoolGuc("enable_hashjoin",
                                   &OptimizerToggles::enable_hashjoin));
  d.push_back(MakeOptToggleBoolGuc("enable_mergejoin",
                                   &OptimizerToggles::enable_mergejoin));
  d.push_back(MakeOptToggleBoolGuc("enable_nestloop",
                                   &OptimizerToggles::enable_nestloop));
  d.push_back(
      MakeOptToggleBoolGuc("enable_inlj", &OptimizerToggles::enable_inlj));
  d.push_back(MakeOptToggleBoolGuc(
      "enable_eager_aggregation", &OptimizerToggles::enable_eager_aggregation));
  d.push_back(MakeOptToggleBoolGuc("enable_partitioned_topn",
                                   &OptimizerToggles::enable_partitioned_topn));
  d.push_back(MakeOptToggleBoolGuc("enable_cost_based_cte",
                                   &OptimizerToggles::enable_cost_based_cte));
  d.push_back(MakeOptToggleBoolGuc("enable_multi_index_scan",
                                   &OptimizerToggles::enable_multi_index_scan));
  d.push_back(
      MakeOptToggleBoolGuc("spatial.enable_indexscan",
                           &OptimizerToggles::enable_spatial_indexscan));
  d.push_back(MakeOptToggleBoolGuc("spatial.enable_join",
                                   &OptimizerToggles::enable_spatial_join));

  d.push_back(MakeOptConfigBoolGuc("enable_extended_stats",
                                   &OptimizerConfig::enable_extended_stats));
  d.push_back(
      MakeOptConfigBoolGuc("enable_exponential_backoff",
                           &OptimizerConfig::enable_exponential_backoff));

  // --- 4. Session Runtime Bools & Spill Codec ------------------------------
  d.push_back(MakeSessionBoolGuc("enable_aqe", &SessionGucs::enable_aqe));
  d.push_back(
      MakeSessionBoolGuc("enable_psp_cache", &SessionGucs::enable_psp_cache));
  d.push_back(GucDescriptor{
      "enable_spill_compression",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        bool enable = (ctx.config->reset_baseline().spill_compression !=
                       SpillCompressionCodec::NONE);
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed =
              ParsePgBoolGuc("enable_spill_compression", stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          enable = parsed.value();
        }
        auto apply_to = [enable](SessionGucs* target) {
          if (!enable) {
            target->spill_compression = SpillCompressionCodec::NONE;
          } else if (target->spill_compression == SpillCompressionCodec::NONE) {
            target->spill_compression = SpillCompressionCodec::LZ4;
          }
        };
        if (persist_session) {
          apply_to(&ctx.config->mutable_session());
        }
        if (apply_effective) {
          apply_to(&ctx.config->mutable_effective());
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return (ctx.config->effective().spill_compression !=
                SpillCompressionCodec::NONE)
                   ? "on"
                   : "off";
      },
  });
  d.push_back(GucDescriptor{
      "spill_compression",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        SpillCompressionCodec new_codec =
            ctx.config->reset_baseline().spill_compression;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseSpillCompressionCodec(stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_codec = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().spill_compression = new_codec;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().spill_compression = new_codec;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::string(SpillCompressionCodecName(
            ctx.config->effective().spill_compression));
      },
  });

  // --- 5. Optimizer Cost Weights (4) ---------------------------------------
  d.push_back(
      MakeCostParamGuc("seq_page_cost", &CostParameters::seq_page_cost));
  d.push_back(
      MakeCostParamGuc("random_page_cost", &CostParameters::random_page_cost));
  d.push_back(MakeCostParamGuc("parallel_setup_cost",
                               &CostParameters::parallel_setup_cost));
  d.push_back(MakeCostParamGuc("parallel_tuple_cost",
                               &CostParameters::parallel_tuple_cost));

  // --- 6. Special / String / Enum GUCs (4 + "time zone" alias) -------------
  d.push_back(GucDescriptor{
      "application_name",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        const std::string new_val =
            (stmt.is_default || stmt.is_reset)
                ? ctx.config->reset_baseline().application_name
                : stmt.value_text;
        if (persist_session) {
          ctx.config->mutable_session().application_name = new_val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().application_name = new_val;
          if (ctx.on_application_name_changed) {
            ctx.on_application_name_changed(
                ctx.config->effective().application_name);
          }
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return ctx.config->effective().application_name;
      },
  });

  d.push_back(GucDescriptor{
      "search_path",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        std::vector<std::string> new_path =
            ctx.config->reset_baseline().search_path;
        if (!stmt.is_default && !stmt.is_reset) {
          if (stmt.value_list.size() > 1) {
            new_path.clear();
            new_path.reserve(stmt.value_list.size());
            for (const std::string& elem : stmt.value_list) {
              if (!elem.empty()) {
                new_path.push_back(elem);
              }
            }
          } else {
            const std::string_view raw =
                stmt.value_list.empty() ? std::string_view(stmt.value_text)
                                        : std::string_view(stmt.value_list[0]);
            auto parsed_res = ParseSearchPathString(raw);
            if (!parsed_res.ok()) {
              return parsed_res.status();
            }
            new_path = std::move(parsed_res).value();
          }
        }
        auto new_snapshot =
            std::make_shared<const std::vector<std::string>>(new_path);
        if (persist_session) {
          ctx.config->mutable_session().search_path = new_path;
          ctx.config->mutable_session().search_path_snapshot = new_snapshot;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().search_path = std::move(new_path);
          ctx.config->mutable_effective().search_path_snapshot =
              std::move(new_snapshot);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return FormatSearchPathDisplay(ctx.config->effective().search_path);
      },
  });

  d.push_back(GucDescriptor{
      "plan_cache_mode",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        PlanCacheMode new_mode = ctx.config->reset_baseline().plan_cache_mode;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParsePlanCacheMode(stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          new_mode = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().plan_cache_mode = new_mode;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().plan_cache_mode = new_mode;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::string(
            PgPlanCacheModeDisplay(ctx.config->effective().plan_cache_mode));
      },
  });

  const size_t tz_idx = d.size();
  d.push_back(GucDescriptor{
      "timezone",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        std::string new_name = ctx.config->reset_baseline().timezone;
        std::shared_ptr<const TimeZoneSpec> new_spec =
            ctx.config->reset_baseline().timezone_spec;
        if (!stmt.is_default && !stmt.is_reset) {
          auto tz_res = ResolveTimeZone(stmt.value_text);
          if (!tz_res.ok()) {
            return tz_res.status();
          }
          new_spec = std::move(tz_res).value();
          new_name = new_spec->name();
        }
        if (persist_session) {
          ctx.config->mutable_session().timezone = new_name;
          ctx.config->mutable_session().timezone_spec = new_spec;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().timezone = std::move(new_name);
          ctx.config->mutable_effective().timezone_spec = std::move(new_spec);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return ctx.config->effective().timezone;
      },
  });

  // --- 6b. HNSW Vector Index Runtime GUCs (5, outside OptimizerConfig) -----
  d.push_back(GucDescriptor{
      "hnsw.ef_search",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint32_t val = ctx.config->reset_baseline().hnsw_ef_search;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed =
              ParseBoundedUint64Guc("hnsw.ef_search", stmt.value_text,
                                    kMinHnswEfSearch, kMaxHnswEfSearch);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = static_cast<uint32_t>(parsed.value());
        }
        if (persist_session) {
          ctx.config->mutable_session().hnsw_ef_search = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().hnsw_ef_search = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().hnsw_ef_search);
      },
  });

  d.push_back(GucDescriptor{
      "hnsw.iterative_scan",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        HnswIterativeScanMode mode =
            ctx.config->reset_baseline().hnsw_iterative_scan;
        if (!stmt.is_default && !stmt.is_reset) {
          std::string lower = stmt.value_text;
          std::transform(lower.begin(), lower.end(), lower.begin(),
                         [](unsigned char c) {
                           return static_cast<char>(std::tolower(c));
                         });
          if (lower == "off" || lower == "false" || lower == "0") {
            mode = HnswIterativeScanMode::OFF;
          } else if (lower == "relaxed_order") {
            mode = HnswIterativeScanMode::RELAXED_ORDER;
          } else if (lower == "strict_order") {
            mode = HnswIterativeScanMode::STRICT_ORDER;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value for parameter \"hnsw.iterative_scan\": \"{}\" "
                "(expected off, relaxed_order, or strict_order)",
                stmt.value_text);
          }
        }
        if (persist_session) {
          ctx.config->mutable_session().hnsw_iterative_scan = mode;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().hnsw_iterative_scan = mode;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        switch (ctx.config->effective().hnsw_iterative_scan) {
          case HnswIterativeScanMode::OFF:
            return "off";
          case HnswIterativeScanMode::RELAXED_ORDER:
            return "relaxed_order";
          case HnswIterativeScanMode::STRICT_ORDER:
            return "strict_order";
        }
        return "relaxed_order";
      },
  });

  d.push_back(GucDescriptor{
      "hnsw.max_scan_tuples",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint32_t val = ctx.config->reset_baseline().hnsw_max_scan_tuples;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed =
              ParseBoundedUint64Guc("hnsw.max_scan_tuples", stmt.value_text, 1u,
                                    kMaxHnswMaxScanTuples);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = static_cast<uint32_t>(parsed.value());
        }
        if (persist_session) {
          ctx.config->mutable_session().hnsw_max_scan_tuples = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().hnsw_max_scan_tuples = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().hnsw_max_scan_tuples);
      },
  });

  d.push_back(GucDescriptor{
      "hnsw.catchup_timeout_ms",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t val = ctx.config->reset_baseline().hnsw_catchup_timeout_ms;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed =
              ParseBoundedUint64Guc("hnsw.catchup_timeout_ms", stmt.value_text,
                                    0u, kMaxHnswCatchupTimeoutMs);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().hnsw_catchup_timeout_ms = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().hnsw_catchup_timeout_ms = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().hnsw_catchup_timeout_ms);
      },
  });

  d.push_back(GucDescriptor{
      "hnsw.rerank_factor",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint32_t val = ctx.config->reset_baseline().hnsw_rerank_factor;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "hnsw.rerank_factor", stmt.value_text, 0u, kMaxHnswRerankFactor);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = static_cast<uint32_t>(parsed.value());
        }
        if (persist_session) {
          ctx.config->mutable_session().hnsw_rerank_factor = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().hnsw_rerank_factor = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().hnsw_rerank_factor);
      },
  });

  d.push_back(GucDescriptor{
      "bm25.catchup_timeout_ms",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t val = ctx.config->reset_baseline().bm25_catchup_timeout_ms;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed =
              ParseBoundedUint64Guc("bm25.catchup_timeout_ms", stmt.value_text,
                                    0u, kMaxBm25CatchupTimeoutMs);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().bm25_catchup_timeout_ms = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().bm25_catchup_timeout_ms = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().bm25_catchup_timeout_ms);
      },
  });

  d.push_back(GucDescriptor{
      "trigram.catchup_timeout_ms",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t val = ctx.config->reset_baseline().trigram_catchup_timeout_ms;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc("trigram.catchup_timeout_ms",
                                              stmt.value_text, 0u,
                                              kMaxTrigramCatchupTimeoutMs);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().trigram_catchup_timeout_ms = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().trigram_catchup_timeout_ms = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(
            ctx.config->effective().trigram_catchup_timeout_ms);
      },
  });

  d.push_back(GucDescriptor{
      "graph.sync_wait_timeout_ms",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t val = ctx.config->reset_baseline().graph_sync_wait_timeout_ms;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc("graph.sync_wait_timeout_ms",
                                              stmt.value_text, 0u,
                                              kMaxGraphSyncWaitTimeoutMs);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().graph_sync_wait_timeout_ms = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().graph_sync_wait_timeout_ms = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(
            ctx.config->effective().graph_sync_wait_timeout_ms);
      },
  });

  d.push_back(GucDescriptor{
      "graph.max_hops",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint32_t val = ctx.config->reset_baseline().graph_max_hops;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed =
              ParseBoundedUint64Guc("graph.max_hops", stmt.value_text,
                                    kMinGraphMaxHops, kMaxGraphMaxHops);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = static_cast<uint32_t>(parsed.value());
        }
        if (persist_session) {
          ctx.config->mutable_session().graph_max_hops = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().graph_max_hops = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().graph_max_hops);
      },
  });

  d.push_back(GucDescriptor{
      "graph.max_visited_nodes",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t val = ctx.config->reset_baseline().graph_max_visited_nodes;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "graph.max_visited_nodes", stmt.value_text,
              kMinGraphMaxVisitedNodes, kMaxGraphMaxVisitedNodes);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().graph_max_visited_nodes = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().graph_max_visited_nodes = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().graph_max_visited_nodes);
      },
  });

  // --- 6c. Native STR-Tree Spatial Index Runtime GUCs (2, outside OptimizerConfig) ---
  d.push_back(GucDescriptor{
      "spatial.catchup_timeout_ms",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t val =
            ctx.config->reset_baseline().spatial_catchup_timeout_ms;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc("spatial.catchup_timeout_ms",
                                              stmt.value_text, 0u,
                                              kMaxSpatialCatchupTimeoutMs);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().spatial_catchup_timeout_ms = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().spatial_catchup_timeout_ms = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(
            ctx.config->effective().spatial_catchup_timeout_ms);
      },
  });

  d.push_back(GucDescriptor{
      "spatial.knn_batch_size",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint32_t val = ctx.config->reset_baseline().spatial_knn_batch_size;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "spatial.knn_batch_size", stmt.value_text,
              kMinSpatialKnnBatchSize, kMaxSpatialKnnBatchSize);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = static_cast<uint32_t>(parsed.value());
        }
        if (persist_session) {
          ctx.config->mutable_session().spatial_knn_batch_size = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().spatial_knn_batch_size = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().spatial_knn_batch_size);
      },
  });

  // --- 6d. Tiered Cold-Partition Patch Compaction GUCs (2, GLOBAL_ADMIN) ---
  d.push_back(GucDescriptor{
      "rocksql.tiered_patch_compact_rows",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        uint64_t val = (ctx.db_config != nullptr)
                           ? ctx.db_config->tiered_patch_compact_rows
                           : ctx.config->reset_baseline()
                                 .tiered_patch_compact_rows;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.tiered_patch_compact_rows", stmt.value_text,
              kMinTieredPatchCompactRows, kMaxTieredPatchCompactRows);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        ctx.config->mutable_session().tiered_patch_compact_rows = val;
        ctx.config->mutable_effective().tiered_patch_compact_rows = val;
        if (ctx.on_tiered_patch_compact_rows_changed) {
          ctx.on_tiered_patch_compact_rows_changed(val);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t live = (ctx.live_tiered_patch_compact_rows > 0)
                                  ? ctx.live_tiered_patch_compact_rows
                                  : ctx.config->effective()
                                        .tiered_patch_compact_rows;
        return std::to_string(live);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.tiered_patch_compact_bytes",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        uint64_t val = (ctx.db_config != nullptr)
                           ? ctx.db_config->tiered_patch_compact_bytes
                           : ctx.config->reset_baseline()
                                 .tiered_patch_compact_bytes;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.tiered_patch_compact_bytes", stmt.value_text,
              kMinTieredPatchCompactBytes, kMaxTieredPatchCompactBytes);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        ctx.config->mutable_session().tiered_patch_compact_bytes = val;
        ctx.config->mutable_effective().tiered_patch_compact_bytes = val;
        if (ctx.on_tiered_patch_compact_bytes_changed) {
          ctx.on_tiered_patch_compact_bytes_changed(val);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t live = (ctx.live_tiered_patch_compact_bytes > 0)
                                  ? ctx.live_tiered_patch_compact_bytes
                                  : ctx.config->effective()
                                        .tiered_patch_compact_bytes;
        return std::to_string(live);
      },
  });

  // --- 6e. Append-Only (`USING pax`) Direct-Write, Staging & Compaction GUCs
  //         (1 USERSET + 4 GLOBAL_ADMIN) ------------------------------------
  d.push_back(GucDescriptor{
      "rocksql.pax_direct_write_min_rows",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t val = ctx.config->reset_baseline().pax_direct_write_min_rows;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.pax_direct_write_min_rows", stmt.value_text,
              kMinPaxDirectWriteMinRows, kMaxPaxDirectWriteMinRows);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().pax_direct_write_min_rows = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().pax_direct_write_min_rows = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(
            ctx.config->effective().pax_direct_write_min_rows);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.pax_staging_flush_rows",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        uint64_t val =
            (ctx.db_config != nullptr)
                ? ctx.db_config->pax_staging_flush_rows
                : ctx.config->reset_baseline().pax_staging_flush_rows;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.pax_staging_flush_rows", stmt.value_text,
              kMinPaxStagingFlushRows, kMaxPaxStagingFlushRows);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        ctx.config->mutable_session().pax_staging_flush_rows = val;
        ctx.config->mutable_effective().pax_staging_flush_rows = val;
        if (ctx.on_pax_staging_flush_rows_changed) {
          ctx.on_pax_staging_flush_rows_changed(val);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t live = (ctx.live_pax_staging_flush_rows > 0)
                                  ? ctx.live_pax_staging_flush_rows
                                  : ctx.config->effective()
                                        .pax_staging_flush_rows;
        return std::to_string(live);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.pax_staging_flush_bytes",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        uint64_t val =
            (ctx.db_config != nullptr)
                ? ctx.db_config->pax_staging_flush_bytes
                : ctx.config->reset_baseline().pax_staging_flush_bytes;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.pax_staging_flush_bytes", stmt.value_text,
              kMinPaxStagingFlushBytes, kMaxPaxStagingFlushBytes);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        ctx.config->mutable_session().pax_staging_flush_bytes = val;
        ctx.config->mutable_effective().pax_staging_flush_bytes = val;
        if (ctx.on_pax_staging_flush_bytes_changed) {
          ctx.on_pax_staging_flush_bytes_changed(val);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t live = (ctx.live_pax_staging_flush_bytes > 0)
                                  ? ctx.live_pax_staging_flush_bytes
                                  : ctx.config->effective()
                                        .pax_staging_flush_bytes;
        return std::to_string(live);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.pax_staging_flush_interval_ms",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        uint64_t val =
            (ctx.db_config != nullptr)
                ? ctx.db_config->pax_staging_flush_interval_ms
                : ctx.config->reset_baseline().pax_staging_flush_interval_ms;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.pax_staging_flush_interval_ms", stmt.value_text,
              kMinPaxStagingFlushIntervalMs, kMaxPaxStagingFlushIntervalMs);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        ctx.config->mutable_session().pax_staging_flush_interval_ms = val;
        ctx.config->mutable_effective().pax_staging_flush_interval_ms = val;
        if (ctx.on_pax_staging_flush_interval_ms_changed) {
          ctx.on_pax_staging_flush_interval_ms_changed(val);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t live = (ctx.live_pax_staging_flush_interval_ms > 0)
                                  ? ctx.live_pax_staging_flush_interval_ms
                                  : ctx.config->effective()
                                        .pax_staging_flush_interval_ms;
        return std::to_string(live);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.pax_compaction_min_segments",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        uint64_t val =
            (ctx.db_config != nullptr)
                ? ctx.db_config->pax_compaction_min_segments
                : ctx.config->reset_baseline().pax_compaction_min_segments;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.pax_compaction_min_segments", stmt.value_text,
              kMinPaxCompactionMinSegments, kMaxPaxCompactionMinSegments);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        ctx.config->mutable_session().pax_compaction_min_segments = val;
        ctx.config->mutable_effective().pax_compaction_min_segments = val;
        if (ctx.on_pax_compaction_min_segments_changed) {
          ctx.on_pax_compaction_min_segments_changed(val);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        const uint64_t live = (ctx.live_pax_compaction_min_segments > 0)
                                  ? ctx.live_pax_compaction_min_segments
                                  : ctx.config->effective()
                                        .pax_compaction_min_segments;
        return std::to_string(live);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.pax_enable_ts_codecs",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        bool val = (ctx.db_config != nullptr)
                       ? ctx.db_config->pax_enable_ts_codecs
                       : ctx.config->reset_baseline().pax_enable_ts_codecs;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed =
              ParsePgBoolGuc("rocksql.pax_enable_ts_codecs", stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        ctx.config->mutable_session().pax_enable_ts_codecs = val;
        ctx.config->mutable_effective().pax_enable_ts_codecs = val;
        if (ctx.on_pax_enable_ts_codecs_changed) {
          ctx.on_pax_enable_ts_codecs_changed(val);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        const bool live = ctx.live_pax_enable_ts_codecs.has_value()
                              ? *ctx.live_pax_enable_ts_codecs
                              : ctx.config->effective().pax_enable_ts_codecs;
        return live ? "on" : "off";
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.max_gapfill_buckets",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        uint64_t val = ctx.config->reset_baseline().max_gapfill_buckets;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.max_gapfill_buckets", stmt.value_text,
              kMinMaxGapfillBuckets, kMaxMaxGapfillBuckets);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().max_gapfill_buckets = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().max_gapfill_buckets = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return std::to_string(ctx.config->effective().max_gapfill_buckets);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.cagg_refresh_interval_ms",
      GucMutability::GLOBAL_ADMIN,
      [](const ast::SetGucStmt& stmt, bool /*persist_session*/,
         bool /*apply_effective*/, const GucSetContext& ctx) -> Status {
        int64_t val =
            (ctx.db_config != nullptr)
                ? ctx.db_config->cagg_refresh_interval_ms
                : ctx.config->reset_baseline().cagg_refresh_interval_ms;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed = ParseBoundedUint64Guc(
              "rocksql.cagg_refresh_interval_ms", stmt.value_text,
              /*min_val=*/0u,
              static_cast<uint64_t>(kMaxCaggRefreshIntervalMs));
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = static_cast<int64_t>(parsed.value());
        }
        ctx.config->mutable_session().cagg_refresh_interval_ms = val;
        ctx.config->mutable_effective().cagg_refresh_interval_ms = val;
        if (ctx.on_cagg_refresh_interval_ms_changed) {
          ctx.on_cagg_refresh_interval_ms_changed(val);
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        const int64_t live =
            ctx.live_cagg_refresh_interval_ms.has_value()
                ? *ctx.live_cagg_refresh_interval_ms
                : ctx.config->effective().cagg_refresh_interval_ms;
        return std::to_string(live);
      },
  });

  d.push_back(GucDescriptor{
      "rocksql.kv_sync_wal",
      GucMutability::USERSET,
      [](const ast::SetGucStmt& stmt, bool persist_session,
         bool apply_effective, const GucSetContext& ctx) -> Status {
        bool val = ctx.config->reset_baseline().kv_sync_wal;
        if (!stmt.is_default && !stmt.is_reset) {
          auto parsed =
              ParsePgBoolGuc("rocksql.kv_sync_wal", stmt.value_text);
          if (!parsed.ok()) {
            return parsed.status();
          }
          val = parsed.value();
        }
        if (persist_session) {
          ctx.config->mutable_session().kv_sync_wal = val;
        }
        if (apply_effective) {
          ctx.config->mutable_effective().kv_sync_wal = val;
        }
        return Status::Ok();
      },
      [](const GucShowContext& ctx) -> std::string {
        return ctx.config->effective().kv_sync_wal ? "on" : "off";
      },
  });

  // --- 7. Read-Only Internal GUCs (7) --------------------------------------
  d.push_back(GucDescriptor{
      "server_version",
      GucMutability::INTERNAL_RO,
      nullptr,
      [](const GucShowContext&) -> std::string { return "16.0 (RockSQL)"; },
  });

  d.push_back(GucDescriptor{
      "transaction_isolation",
      GucMutability::INTERNAL_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const IsolationLevel iso =
            (ctx.in_active_txn && ctx.active_txn != nullptr)
                ? ctx.active_txn->isolation_level()
                : ctx.config->default_txn_chars().isolation_level;
        return std::string(PgIsolationDisplay(iso));
      },
  });

  d.push_back(GucDescriptor{
      "transaction_read_only",
      GucMutability::INTERNAL_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const AccessMode mode =
            (ctx.in_active_txn && ctx.active_txn != nullptr)
                ? ctx.active_txn->access_mode()
                : ctx.config->default_txn_chars().access_mode;
        return std::string(PgReadOnlyDisplay(mode));
      },
  });

  d.push_back(GucDescriptor{
      "transaction_deferrable",
      GucMutability::INTERNAL_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        const bool deferrable =
            (ctx.in_active_txn && ctx.active_txn != nullptr)
                ? ctx.active_txn->is_deferrable()
                : ctx.config->default_txn_chars().deferrable;
        return std::string(PgDeferrableDisplay(deferrable));
      },
  });

  d.push_back(GucDescriptor{
      "default_transaction_isolation",
      GucMutability::INTERNAL_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        return std::string(PgIsolationDisplay(
            ctx.config->default_txn_chars().isolation_level));
      },
  });

  d.push_back(GucDescriptor{
      "default_transaction_read_only",
      GucMutability::INTERNAL_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        return std::string(
            PgReadOnlyDisplay(ctx.config->default_txn_chars().access_mode));
      },
  });

  d.push_back(GucDescriptor{
      "default_transaction_deferrable",
      GucMutability::INTERNAL_RO,
      nullptr,
      [](const GucShowContext& ctx) -> std::string {
        return std::string(
            PgDeferrableDisplay(ctx.config->default_txn_chars().deferrable));
      },
  });

  // Index all descriptors (plus PostgreSQL's `"time zone"` alias) by name.
  impl_->by_name.reserve(d.size() + 1);
  for (const GucDescriptor& desc : d) {
    impl_->by_name.emplace(desc.name, &desc);
  }
  impl_->by_name.emplace("time zone", &d[tz_idx]);
}

GucRegistry::~GucRegistry() = default;

const GucRegistry& GucRegistry::Instance() {
  static const GucRegistry kInstance;
  return kInstance;
}

Result<std::string> GucRegistry::ExecuteSet(const ast::SetGucStmt& stmt,
                                            const GucSetContext& ctx) const {
  if (ctx.config == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GucRegistry::ExecuteSet called with null config");
  }

  if (stmt.is_reset_all) {
    ctx.config->ResetAll();
    if (ctx.on_application_name_changed) {
      ctx.on_application_name_changed(ctx.config->effective().application_name);
    }
    return std::string("RESET");
  }

  const auto it = impl_->by_name.find(stmt.name);
  if (it == impl_->by_name.end()) {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "unrecognized configuration parameter \"{}\"",
                          stmt.name);
  }

  const GucDescriptor& desc = *it->second;
  if (desc.mutability == GucMutability::INTERNAL_RO) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "parameter \"{}\" cannot be changed", stmt.name);
  }
  if (desc.mutability == GucMutability::POSTMASTER_RO) {
    return Status::Errorf(
        SqlState::CANT_CHANGE_RUNTIME_PARAM,
        "parameter \"{}\" cannot be changed without restarting the server",
        stmt.name);
  }
  // Reject `SET LOCAL` on process-global runtime knobs strictly BEFORE the
  // outside-transaction no-op logic so operators get an immediate, unambiguous
  // SQLSTATE 55P02 instead of silently thinking a global log change was scoped
  // to one transaction.
  if (desc.mutability == GucMutability::GLOBAL_ADMIN && stmt.is_local) {
    return Status::Errorf(
        SqlState::CANT_CHANGE_RUNTIME_PARAM,
        "parameter \"{}\" is a process-global runtime setting and cannot be "
        "changed with SET LOCAL",
        stmt.name);
  }

  // `SET LOCAL` outside an active transaction is a PostgreSQL-compatible no-op
  // (still validated for syntax/range before returning `"SET"`!).
  const bool persist_session = !stmt.is_local;
  const bool apply_effective = ctx.in_active_txn || !stmt.is_local;

  if (Status st = desc.set_fn(stmt, persist_session, apply_effective, ctx);
      !st.ok()) {
    return st;
  }

  return std::string(stmt.is_reset ? "RESET" : "SET");
}

Result<std::string> GucRegistry::ExecuteShow(std::string_view name,
                                             const GucShowContext& ctx) const {
  if (ctx.config == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GucRegistry::ExecuteShow called with null config");
  }

  const auto it = impl_->by_name.find(name);
  if (it == impl_->by_name.end()) {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "unrecognized configuration parameter \"{}\"", name);
  }

  return it->second->show_fn(ctx);
}

}  // namespace rocksql
