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
#include "server/session_internal.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <utility>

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

bool IsReadOnlyGuc(std::string_view name) noexcept {
  return name == "server_version" || name == "transaction_isolation" ||
         name == "transaction_read_only" || name == "transaction_deferrable" ||
         name == "default_transaction_isolation" ||
         name == "default_transaction_read_only" ||
         name == "default_transaction_deferrable";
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
  } else if (stmt.name == "application_name") {
    val = gucs_.effective.application_name;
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
