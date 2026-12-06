// =============================================================================
// server/session_guc.cpp — Session GUC Parsing, Formatting & Characteristics
// =============================================================================
//
// Implements `Session`'s configuration parameter (`GUC`) and session-default
// transaction characteristic handling:
//   - `session_detail::IsolationLevelName` / `AccessModeName` log formatters
//   - PostgreSQL `SET [SESSION | LOCAL]`, `RESET [ALL]`, `SHOW <param>`
//   - `SET SESSION CHARACTERISTICS AS TRANSACTION ...`
//   - Live `pg_stat_activity.application_name` synchronization
// =============================================================================

#include "server/session.hpp"
#include "server/database.hpp"
#include "server/session_internal.hpp"

#include <fmt/format.h>

#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "common/config.hpp"
#include "common/session_activity.hpp"
#include "common/status.hpp"
#include "parser/ast.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace session_detail {

std::string_view IsolationLevelName(IsolationLevel iso) noexcept {
  switch (iso) {
    case IsolationLevel::REPEATABLE_READ:
      return "repeatable_read";
    case IsolationLevel::READ_COMMITTED:
      return "read_committed";
    case IsolationLevel::SERIALIZABLE:
      return "serializable";
  }
  return "unknown";
}

std::string_view AccessModeName(AccessMode mode) noexcept {
  switch (mode) {
    case AccessMode::READ_WRITE:
      return "read_write";
    case AccessMode::READ_ONLY:
      return "read_only";
  }
  return "unknown";
}

}  // namespace session_detail

namespace {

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

// Parses a PostgreSQL `plan_cache_mode` GUC value case-insensitively
// (`auto`, `force_generic_plan`, `force_custom_plan`).
Result<PlanCacheMode> ParsePlanCacheMode(std::string_view raw) {
  std::string lowered;
  lowered.reserve(raw.size());
  for (char ch : raw) {
    lowered.push_back((ch >= 'A' && ch <= 'Z')
                          ? static_cast<char>(ch - 'A' + 'a')
                          : ch);
  }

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
// `[kMinWorkMemBytes, kMaxWorkMemBytes]` (`[64kB, 1GB]`).
// Matches PostgreSQL conventions:
//   - Bare integer (no unit suffix) is interpreted as kilobytes (`kB`).
//   - Case-insensitive unit suffixes: `B`, `kB`, `MB`, `GB`.
//   - Negative, empty, malformed, overflowed, or out-of-range values fail with
//     SQLSTATE `22023` (`INVALID_PARAMETER_VALUE`).
Result<uint64_t> ParseWorkMemBytes(std::string_view raw) {
  auto is_space = [](char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
  };

  std::string_view sv = raw;
  while (!sv.empty() && is_space(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && is_space(sv.back())) {
    sv.remove_suffix(1);
  }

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

  while (pos < sv.size() && is_space(sv[pos])) {
    ++pos;
  }

  std::string unit;
  while (pos < sv.size()) {
    const char ch = sv[pos++];
    unit.push_back((ch >= 'A' && ch <= 'Z')
                       ? static_cast<char>(ch - 'A' + 'a')
                       : ch);
  }

  // PostgreSQL `work_mem` uses kilobytes as its default unit for bare numbers.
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

// Formats `work_mem` bytes using PostgreSQL's largest exact binary unit
// (`GB`, `MB`, `kB`, or `B`).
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

// Parses a PostgreSQL boolean GUC literal (`on`/`off`/`true`/`false`/`yes`/`no`/`1`/`0`).
Result<bool> ParsePgBoolGuc(std::string_view name, std::string_view raw) {
  auto is_space = [](char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
  };
  std::string_view sv = raw;
  while (!sv.empty() && is_space(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && is_space(sv.back())) {
    sv.remove_suffix(1);
  }

  std::string lowered;
  lowered.reserve(sv.size());
  for (char ch : sv) {
    lowered.push_back((ch >= 'A' && ch <= 'Z')
                          ? static_cast<char>(ch - 'A' + 'a')
                          : ch);
  }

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

// Parses a PostgreSQL non-negative floating-point cost GUC (`seq_page_cost`,
// `random_page_cost`) in `[0.0, kMaxCostParamValue]`:
//   - Trims leading/trailing ASCII whitespace.
//   - Accepts an optional single leading `'+'` strictly before a digit or `'.'`.
//   - Rejects hexadecimal floats (`0x`/`0X`), trailing garbage, `NaN`, `Inf`,
//     negative values, or values exceeding `kMaxCostParamValue` with `22023`.
//   - Normalizes `-0.0` to `+0.0` so `SHOW` never prints `"-0"`.
Result<double> ParsePgDoubleGuc(std::string_view name, std::string_view raw) {
  auto is_space = [](char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
  };
  std::string_view sv = raw;
  while (!sv.empty() && is_space(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && is_space(sv.back())) {
    sv.remove_suffix(1);
  }

  if (sv.empty()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid value for parameter \"{}\": \"{}\"", name,
                          raw);
  }

  if (sv.front() == '+') {
    sv.remove_prefix(1);
    if (sv.empty() || !((sv.front() >= '0' && sv.front() <= '9') ||
                        sv.front() == '.')) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "invalid value for parameter \"{}\": \"{}\"", name,
                            raw);
    }
  }

  // Explicitly reject hex float literals (`0x...`, `-0x...`).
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

// Parses `max_parallel_workers_per_gather` as an integer in `[0, 64]`.
Result<uint32_t> ParseMaxParallelWorkers(std::string_view raw) {
  auto is_space = [](char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
  };
  std::string_view sv = raw;
  while (!sv.empty() && is_space(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && is_space(sv.back())) {
    sv.remove_suffix(1);
  }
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
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "\"{}\" is outside the valid range for parameter "
        "\"max_parallel_workers_per_gather\" (0 .. {})",
        raw, kMaxParallelWorkersPerGather);
  }

  return static_cast<uint32_t>(val);
}

bool IsReadOnlyGuc(std::string_view name) noexcept {
  return name == "server_version" || name == "transaction_isolation" ||
         name == "transaction_read_only" || name == "transaction_deferrable" ||
         name == "default_transaction_isolation" ||
         name == "default_transaction_read_only" ||
         name == "default_transaction_deferrable";
}

// Startup-only instance memory governance GUCs (`SHOW`-observable, rejecting
// runtime `SET`/`RESET` with PostgreSQL `55P02 cant_change_runtime_param`).
bool IsStartupReadOnlyGuc(std::string_view name) noexcept {
  return name == "max_query_memory" || name == "total_memory_budget";
}

// Parses a PostgreSQL comma-separated `search_path` string (e.g.
// `'"$user", app, public'` or `''`) into normalized schema tokens, honoring
// double-quoted identifiers (`""` -> `"`) and folding unquoted ASCII
// identifiers to lowercase.
Result<std::vector<std::string>> ParseSearchPathString(std::string_view raw) {
  auto trim_ws = [](std::string_view sv) {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' ||
            sv.front() == '\r')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' ||
            sv.back() == '\r')) {
      sv.remove_suffix(1);
    }
    return sv;
  };

  raw = trim_ws(raw);
  if (raw.empty()) {
    return std::vector<std::string>{};
  }

  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= raw.size()) {
    // Advance to the next unquoted comma separator.
    bool in_quotes = false;
    size_t start = pos;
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
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "invalid list syntax in parameter \"search_path\"");
    }

    std::string_view seg = trim_ws(raw.substr(start, pos - start));
    if (seg.empty()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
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
      std::string lowered;
      lowered.reserve(seg.size());
      for (char ch : seg) {
        lowered.push_back((ch >= 'A' && ch <= 'Z')
                              ? static_cast<char>(ch - 'A' + 'a')
                              : ch);
      }
      out.push_back(std::move(lowered));
    }

    if (pos == raw.size()) {
      break;
    }
    ++pos;  // Consume ','
  }

  return out;
}

// Formats a `search_path` vector for `SHOW search_path`, quoting entries that
// contain `$`, uppercase letters, or non-simple identifier characters (so the
// default `{"$user", "public"}` renders as `"\"$user\", public"`).
std::string FormatSearchPathDisplay(const std::vector<std::string>& path) {
  auto format_ident = [](std::string_view id) -> std::string {
    bool simple = !id.empty();
    if (simple) {
      const unsigned char c0 = static_cast<unsigned char>(id[0]);
      if (!((c0 >= 'a' && c0 <= 'z') || c0 == '_')) {
        simple = false;
      }
    }
    for (size_t i = 1; simple && i < id.size(); ++i) {
      const unsigned char ch = static_cast<unsigned char>(id[i]);
      if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
            ch == '_')) {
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

}  // namespace

void Session::SyncApplicationName() noexcept {
  if (activity_) {
    activity_->SetApplicationName(gucs_.effective.application_name);
  }
}

QueryResult Session::ApplySessionCharacteristics(
    const ast::SetSessionCharacteristicsStmt& stmt) noexcept {
  if (stmt.isolation_level.has_value()) {
    session_default_txn_chars_.isolation_level = *stmt.isolation_level;
  }
  if (stmt.access_mode.has_value()) {
    session_default_txn_chars_.access_mode = *stmt.access_mode;
  }
  if (stmt.deferrable.has_value()) {
    session_default_txn_chars_.deferrable = *stmt.deferrable;
  }
  return QueryResult{.command_tag = "SET"};
}

Result<QueryResult> Session::ExecuteSetGuc(const ast::SetGucStmt& stmt) {
  if (stmt.is_reset_all) {
    gucs_.session = reset_gucs_;
    gucs_.effective = reset_gucs_;
    session_default_txn_chars_ = TxnCharacteristics{
        IsolationLevel::REPEATABLE_READ, AccessMode::READ_WRITE,
        /*deferrable=*/false};
    SyncApplicationName();
    return QueryResult{.command_tag = "RESET"};
  }

  if (IsReadOnlyGuc(stmt.name)) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "parameter \"{}\" cannot be changed", stmt.name);
  }

  if (IsStartupReadOnlyGuc(stmt.name)) {
    return Status::Errorf(
        SqlState::CANT_CHANGE_RUNTIME_PARAM,
        "parameter \"{}\" cannot be changed without restarting the server",
        stmt.name);
  }

  const char* tag = stmt.is_reset ? "RESET" : "SET";
  const bool persist_session = !stmt.is_local;
  const bool apply_effective = (txn_state_ == TxnState::IN_TXN) || !stmt.is_local;

  auto apply_timeout_guc = [&](uint64_t SessionGucs::* field)
      -> Result<QueryResult> {
    uint64_t new_val = reset_gucs_.*field;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParsePgTimeoutMs(stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_val = parsed.value();
    }
    if (persist_session) {
      gucs_.session.*field = new_val;
    }
    if (apply_effective) {
      gucs_.effective.*field = new_val;
    }
    return QueryResult{.command_tag = tag};
  };

  if (stmt.name == "statement_timeout") {
    return apply_timeout_guc(&SessionGucs::statement_timeout_ms);
  }

  if (stmt.name == "idle_in_transaction_session_timeout") {
    return apply_timeout_guc(&SessionGucs::idle_in_txn_timeout_ms);
  }

  if (stmt.name == "lock_timeout") {
    return apply_timeout_guc(&SessionGucs::lock_timeout_ms);
  }

  if (stmt.name == "work_mem") {
    uint64_t new_val = reset_gucs_.optimizer.work_mem_bytes;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParseWorkMemBytes(stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_val = parsed.value();
    }
    if (persist_session) {
      gucs_.session.optimizer.work_mem_bytes = new_val;
    }
    if (apply_effective) {
      gucs_.effective.optimizer.work_mem_bytes = new_val;
    }
    return QueryResult{.command_tag = tag};
  }

  if (stmt.name == "max_parallel_workers_per_gather") {
    uint32_t new_val = reset_gucs_.optimizer.max_parallel_workers;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParseMaxParallelWorkers(stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_val = parsed.value();
    }
    if (persist_session) {
      gucs_.session.optimizer.max_parallel_workers = new_val;
    }
    if (apply_effective) {
      gucs_.effective.optimizer.max_parallel_workers = new_val;
    }
    return QueryResult{.command_tag = tag};
  }

  auto apply_optimizer_bool_guc = [&](bool OptimizerToggles::* field)
      -> Result<QueryResult> {
    bool new_val = reset_gucs_.optimizer.toggles.*field;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParsePgBoolGuc(stmt.name, stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_val = parsed.value();
    }
    if (persist_session) {
      gucs_.session.optimizer.toggles.*field = new_val;
    }
    if (apply_effective) {
      gucs_.effective.optimizer.toggles.*field = new_val;
    }
    return QueryResult{.command_tag = tag};
  };

  if (stmt.name == "enable_runtime_filter") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_runtime_filter);
  }
  if (stmt.name == "enable_seqscan") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_seqscan);
  }
  if (stmt.name == "enable_indexscan") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_indexscan);
  }
  if (stmt.name == "enable_hashjoin") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_hashjoin);
  }
  if (stmt.name == "enable_mergejoin") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_mergejoin);
  }
  if (stmt.name == "enable_nestloop") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_nestloop);
  }
  if (stmt.name == "enable_inlj") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_inlj);
  }
  if (stmt.name == "enable_eager_aggregation") {
    return apply_optimizer_bool_guc(
        &OptimizerToggles::enable_eager_aggregation);
  }
  if (stmt.name == "enable_partitioned_topn") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_partitioned_topn);
  }
  if (stmt.name == "enable_cost_based_cte") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_cost_based_cte);
  }
  if (stmt.name == "enable_multi_index_scan") {
    return apply_optimizer_bool_guc(&OptimizerToggles::enable_multi_index_scan);
  }
  auto apply_session_bool_guc = [&](bool SessionGucs::* field)
      -> Result<QueryResult> {
    bool new_val = reset_gucs_.*field;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParsePgBoolGuc(stmt.name, stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_val = parsed.value();
    }

    if (persist_session) {
      gucs_.session.*field = new_val;
    }
    if (apply_effective) {
      gucs_.effective.*field = new_val;
    }
    return QueryResult{.command_tag = tag};
  };

  if (stmt.name == "enable_aqe") {
    return apply_session_bool_guc(&SessionGucs::enable_aqe);
  }
  if (stmt.name == "enable_psp_cache") {
    return apply_session_bool_guc(&SessionGucs::enable_psp_cache);
  }
  if (stmt.name == "enable_spill_compression") {
    return apply_session_bool_guc(&SessionGucs::enable_spill_compression);
  }

  auto apply_optimizer_cfg_bool_guc = [&](bool OptimizerConfig::* field)
      -> Result<QueryResult> {
    bool new_val = reset_gucs_.optimizer.*field;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParsePgBoolGuc(stmt.name, stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_val = parsed.value();
    }
    if (persist_session) {
      gucs_.session.optimizer.*field = new_val;
    }
    if (apply_effective) {
      gucs_.effective.optimizer.*field = new_val;
    }
    return QueryResult{.command_tag = tag};
  };

  if (stmt.name == "enable_extended_stats") {
    return apply_optimizer_cfg_bool_guc(
        &OptimizerConfig::enable_extended_stats);
  }
  if (stmt.name == "enable_exponential_backoff") {
    return apply_optimizer_cfg_bool_guc(
        &OptimizerConfig::enable_exponential_backoff);
  }

  auto apply_optimizer_cost_guc = [&](double CostParameters::* field)
      -> Result<QueryResult> {
    double new_val = reset_gucs_.optimizer.cost.*field;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParsePgDoubleGuc(stmt.name, stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_val = parsed.value();
    }
    if (persist_session) {
      gucs_.session.optimizer.cost.*field = new_val;
    }
    if (apply_effective) {
      gucs_.effective.optimizer.cost.*field = new_val;
    }
    return QueryResult{.command_tag = tag};
  };

  if (stmt.name == "seq_page_cost") {
    return apply_optimizer_cost_guc(&CostParameters::seq_page_cost);
  }
  if (stmt.name == "random_page_cost") {
    return apply_optimizer_cost_guc(&CostParameters::random_page_cost);
  }
  if (stmt.name == "parallel_setup_cost") {
    return apply_optimizer_cost_guc(&CostParameters::parallel_setup_cost);
  }
  if (stmt.name == "parallel_tuple_cost") {
    return apply_optimizer_cost_guc(&CostParameters::parallel_tuple_cost);
  }

  if (stmt.name == "application_name") {
    const std::string new_val =
        (stmt.is_default || stmt.is_reset) ? reset_gucs_.application_name
                                           : stmt.value_text;
    if (persist_session) {
      gucs_.session.application_name = new_val;
    }
    if (apply_effective) {
      gucs_.effective.application_name = new_val;
      SyncApplicationName();
    }
    return QueryResult{.command_tag = tag};
  }

  if (stmt.name == "search_path") {
    std::vector<std::string> new_path = reset_gucs_.search_path;
    if (!stmt.is_default && !stmt.is_reset) {
      if (stmt.value_list.size() > 1) {
        // Multi-argument `SET search_path = "$user", s1, public`: each AST arg
        // is already an individual identifier/string token from `libpg-query`.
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
    if (persist_session) {
      gucs_.session.search_path = new_path;
    }
    if (apply_effective) {
      gucs_.effective.search_path = std::move(new_path);
    }
    return QueryResult{.command_tag = tag};
  }

  if (stmt.name == "plan_cache_mode") {
    PlanCacheMode new_mode = reset_gucs_.plan_cache_mode;
    if (!stmt.is_default && !stmt.is_reset) {
      auto parsed = ParsePlanCacheMode(stmt.value_text);
      if (!parsed.ok()) {
        return parsed.status();
      }
      new_mode = parsed.value();
    }
    if (persist_session) {
      gucs_.session.plan_cache_mode = new_mode;
    }
    if (apply_effective) {
      gucs_.effective.plan_cache_mode = new_mode;
    }
    return QueryResult{.command_tag = tag};
  }

  if (stmt.name == "timezone" || stmt.name == "time zone") {
    std::string new_name = reset_gucs_.timezone;
    std::shared_ptr<const TimeZoneSpec> new_spec = reset_gucs_.timezone_spec;
    if (!stmt.is_default && !stmt.is_reset) {
      auto tz_res = ResolveTimeZone(stmt.value_text);
      if (!tz_res.ok()) {
        return tz_res.status();
      }
      new_spec = std::move(tz_res).value();
      new_name = new_spec->name();
    }
    if (persist_session) {
      gucs_.session.timezone = new_name;
      gucs_.session.timezone_spec = new_spec;
    }
    if (apply_effective) {
      gucs_.effective.timezone = std::move(new_name);
      gucs_.effective.timezone_spec = std::move(new_spec);
    }
    return QueryResult{.command_tag = tag};
  }

  return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                        "unrecognized configuration parameter \"{}\"",
                        stmt.name);
}

Result<QueryResult> Session::ExecuteShowGuc(
    const ast::ShowGucStmt& stmt) const {
  std::optional<std::string> val;
  if (stmt.name == "statement_timeout") {
    val = FormatPgTimeoutMs(gucs_.effective.statement_timeout_ms);
  } else if (stmt.name == "idle_in_transaction_session_timeout") {
    val = FormatPgTimeoutMs(gucs_.effective.idle_in_txn_timeout_ms);
  } else if (stmt.name == "lock_timeout") {
    val = FormatPgTimeoutMs(gucs_.effective.lock_timeout_ms);
  } else if (stmt.name == "work_mem") {
    val = FormatWorkMemBytes(gucs_.effective.optimizer.work_mem_bytes);
  } else if (stmt.name == "max_query_memory") {
    const uint64_t bytes =
        (db_ != nullptr) ? db_->config().max_query_memory_bytes : 0u;
    val = FormatWorkMemBytes(bytes);
  } else if (stmt.name == "total_memory_budget") {
    const uint64_t bytes =
        (db_ != nullptr) ? db_->config().total_memory_budget_bytes : 0u;
    val = FormatWorkMemBytes(bytes);
  } else if (stmt.name == "max_parallel_workers_per_gather") {
    val = std::to_string(gucs_.effective.optimizer.max_parallel_workers);
  } else if (stmt.name == "enable_runtime_filter") {
    val = gucs_.effective.optimizer.toggles.enable_runtime_filter ? "on"
                                                                  : "off";
  } else if (stmt.name == "enable_seqscan") {
    val = gucs_.effective.optimizer.toggles.enable_seqscan ? "on" : "off";
  } else if (stmt.name == "enable_indexscan") {
    val = gucs_.effective.optimizer.toggles.enable_indexscan ? "on" : "off";
  } else if (stmt.name == "enable_hashjoin") {
    val = gucs_.effective.optimizer.toggles.enable_hashjoin ? "on" : "off";
  } else if (stmt.name == "enable_mergejoin") {
    val = gucs_.effective.optimizer.toggles.enable_mergejoin ? "on" : "off";
  } else if (stmt.name == "enable_nestloop") {
    val = gucs_.effective.optimizer.toggles.enable_nestloop ? "on" : "off";
  } else if (stmt.name == "enable_inlj") {
    val = gucs_.effective.optimizer.toggles.enable_inlj ? "on" : "off";
  } else if (stmt.name == "enable_eager_aggregation") {
    val = gucs_.effective.optimizer.toggles.enable_eager_aggregation ? "on"
                                                                     : "off";
  } else if (stmt.name == "enable_partitioned_topn") {
    val = gucs_.effective.optimizer.toggles.enable_partitioned_topn ? "on"
                                                                    : "off";
  } else if (stmt.name == "enable_cost_based_cte") {
    val = gucs_.effective.optimizer.toggles.enable_cost_based_cte ? "on"
                                                                  : "off";
  } else if (stmt.name == "enable_multi_index_scan") {
    val = gucs_.effective.optimizer.toggles.enable_multi_index_scan ? "on"
                                                                    : "off";
  } else if (stmt.name == "enable_aqe") {
    val = gucs_.effective.enable_aqe ? "on" : "off";
  } else if (stmt.name == "enable_psp_cache") {
    val = gucs_.effective.enable_psp_cache ? "on" : "off";
  } else if (stmt.name == "enable_spill_compression") {
    val = gucs_.effective.enable_spill_compression ? "on" : "off";
  } else if (stmt.name == "enable_extended_stats") {
    val = gucs_.effective.optimizer.enable_extended_stats ? "on" : "off";
  } else if (stmt.name == "enable_exponential_backoff") {
    val = gucs_.effective.optimizer.enable_exponential_backoff ? "on" : "off";
  } else if (stmt.name == "seq_page_cost") {
    val = fmt::format("{:g}", gucs_.effective.optimizer.cost.seq_page_cost);
  } else if (stmt.name == "random_page_cost") {
    val = fmt::format("{:g}", gucs_.effective.optimizer.cost.random_page_cost);
  } else if (stmt.name == "parallel_setup_cost") {
    val =
        fmt::format("{:g}", gucs_.effective.optimizer.cost.parallel_setup_cost);
  } else if (stmt.name == "parallel_tuple_cost") {
    val =
        fmt::format("{:g}", gucs_.effective.optimizer.cost.parallel_tuple_cost);
  } else if (stmt.name == "application_name") {
    val = gucs_.effective.application_name;
  } else if (stmt.name == "search_path") {
    val = FormatSearchPathDisplay(gucs_.effective.search_path);
  } else if (stmt.name == "plan_cache_mode") {
    val = std::string(PgPlanCacheModeDisplay(gucs_.effective.plan_cache_mode));
  } else if (stmt.name == "timezone" || stmt.name == "time zone") {
    val = gucs_.effective.timezone;
  } else if (stmt.name == "server_version") {
    val = "16.0 (RockSQL)";
  } else if (stmt.name == "transaction_isolation") {
    const IsolationLevel iso =
        (txn_state_ == TxnState::IN_TXN && active_txn_)
            ? active_txn_->isolation_level()
            : session_default_txn_chars_.isolation_level;
    val = std::string(PgIsolationDisplay(iso));
  } else if (stmt.name == "transaction_read_only") {
    const AccessMode mode =
        (txn_state_ == TxnState::IN_TXN && active_txn_)
            ? active_txn_->access_mode()
            : session_default_txn_chars_.access_mode;
    val = std::string(PgReadOnlyDisplay(mode));
  } else if (stmt.name == "transaction_deferrable") {
    const bool deferrable =
        (txn_state_ == TxnState::IN_TXN && active_txn_)
            ? active_txn_->is_deferrable()
            : session_default_txn_chars_.deferrable;
    val = std::string(PgDeferrableDisplay(deferrable));
  } else if (stmt.name == "default_transaction_isolation") {
    val = std::string(
        PgIsolationDisplay(session_default_txn_chars_.isolation_level));
  } else if (stmt.name == "default_transaction_read_only") {
    val = std::string(
        PgReadOnlyDisplay(session_default_txn_chars_.access_mode));
  } else if (stmt.name == "default_transaction_deferrable") {
    val = std::string(
        PgDeferrableDisplay(session_default_txn_chars_.deferrable));
  } else {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "unrecognized configuration parameter \"{}\"",
                          stmt.name);
  }

  QueryResult result;
  result.command_tag = "SHOW";
  result.columns.push_back(ColumnSchema{stmt.name, LogicalType{TypeId::TEXT}});
  result.rows.push_back({Value::MakeText(std::move(*val))});
  return result;
}

}  // namespace rocksql
