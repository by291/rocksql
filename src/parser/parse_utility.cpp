// =============================================================================
// parser/parse_utility.cpp — Transaction, GUC, EXPLAIN, VACUUM, COPY & NOTIFY
// =============================================================================
//
// Translates `libpg-query` `protobuf-c` transaction control, GUC `SET`/`SHOW`,
// `EXPLAIN`, `VACUUM`/`ANALYZE`, `COPY`, and `LISTEN`/`UNLISTEN`/`NOTIFY`
// statement nodes into RockSQL's internal `ast::Statement` nodes.
// =============================================================================

#include "parser/parser_internal.hpp"

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql::parser_detail {
namespace {

// Extracts a Boolean-valued integer/bool constant from a transaction-mode
// `DefElem` (`transaction_read_only` or `transaction_deferrable`). PostgreSQL's
// grammar constructs `A_Const` wrapping an integer `0`/`1`, and this helper
// also handles `boolval`/`Integer`/`Boolean` nodes defensively.
Result<bool> ExtractTxnBoolOption(const PgQuery__DefElem& de,
                                  std::string_view defname) {
  if (de.arg == nullptr) {
    return Unsupported(fmt::format("transaction option '{}'", defname));
  }

  const PgQuery__Node* arg = de.arg;
  if (arg->node_case == PG_QUERY__NODE__NODE_A_CONST &&
      arg->a_const != nullptr) {
    const PgQuery__AConst& c = *arg->a_const;
    if (!c.isnull && c.val_case == PG_QUERY__A__CONST__VAL_IVAL &&
        c.ival != nullptr) {
      return c.ival->ival != 0;
    }
    if (!c.isnull && c.val_case == PG_QUERY__A__CONST__VAL_BOOLVAL &&
        c.boolval != nullptr) {
      return c.boolval->boolval != 0;
    }
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "Parser: {} missing integer/bool constant", defname);
  }

  if (arg->node_case == PG_QUERY__NODE__NODE_INTEGER &&
      arg->integer != nullptr) {
    return arg->integer->ival != 0;
  }
  if (arg->node_case == PG_QUERY__NODE__NODE_BOOLEAN &&
      arg->boolean != nullptr) {
    return arg->boolean->boolval != 0;
  }

  return Unsupported(
      fmt::format("non-constant transaction option '{}'", defname));
}

// Parses PostgreSQL transaction-mode `DefElem` lists shared across `BEGIN`,
// `START TRANSACTION`, `SET TRANSACTION`, and `SET SESSION CHARACTERISTICS`:
//   - `transaction_isolation`: `"repeatable read"` -> `REPEATABLE_READ`,
//     `"read committed"` -> `READ_COMMITTED`,
//     `"serializable"` -> `SERIALIZABLE`; `"read uncommitted"` and any unknown
//     level fail with `0A000`.
//   - `transaction_read_only`: non-zero (`READ ONLY`) -> `AccessMode::READ_ONLY`,
//     zero (`READ WRITE`) -> `AccessMode::READ_WRITE`.
//   - `transaction_deferrable`: non-zero (`DEFERRABLE`) -> `true`,
//     zero (`NOT DEFERRABLE`) -> `false`.
//
// Options are applied sequentially without rejecting repeated categories so
// that, matching PostgreSQL's `transaction_mode_list`, the last option wins
// (e.g. `BEGIN READ ONLY, READ WRITE` resolves to `READ_WRITE`, and
// `BEGIN DEFERRABLE, NOT DEFERRABLE` resolves to `false`).
Status ParseTxnModeOptions(std::span<PgQuery__Node* const> nodes,
                           std::optional<IsolationLevel>* iso,
                           std::optional<AccessMode>* mode,
                           std::optional<bool>* deferrable) {
  for (const PgQuery__Node* opt_node : nodes) {
    if (opt_node == nullptr ||
        opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        opt_node->def_elem == nullptr) {
      return Unsupported("unexpected transaction option node");
    }

    const PgQuery__DefElem& de = *opt_node->def_elem;
    const std::string_view defname = PbStr(de.defname);

    if (de.arg == nullptr) {
      return Unsupported(fmt::format("transaction option '{}'", defname));
    }

    if (defname == "transaction_isolation") {
      std::string_view iso_str;
      if (de.arg->node_case == PG_QUERY__NODE__NODE_A_CONST &&
          de.arg->a_const != nullptr) {
        const PgQuery__AConst& a_const = *de.arg->a_const;
        if (a_const.isnull ||
            a_const.val_case != PG_QUERY__A__CONST__VAL_SVAL ||
            a_const.sval == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: transaction_isolation missing sval");
        }
        iso_str = PbStr(a_const.sval->sval);
      } else if (de.arg->node_case == PG_QUERY__NODE__NODE_STRING &&
                 de.arg->string != nullptr) {
        iso_str = PbStr(de.arg->string->sval);
      } else {
        return Unsupported(
            fmt::format("non-constant transaction option '{}'", defname));
      }

      if (iso_str == "repeatable read") {
        *iso = IsolationLevel::REPEATABLE_READ;
      } else if (iso_str == "read committed") {
        *iso = IsolationLevel::READ_COMMITTED;
      } else if (iso_str == "serializable") {
        *iso = IsolationLevel::SERIALIZABLE;
      } else {
        return Unsupported(fmt::format("isolation level '{}'", iso_str));
      }
    } else if (defname == "transaction_read_only") {
      auto read_only = ExtractTxnBoolOption(de, defname);
      if (!read_only.ok())
        return read_only.status();
      *mode =
          read_only.value() ? AccessMode::READ_ONLY : AccessMode::READ_WRITE;
    } else if (defname == "transaction_deferrable") {
      auto is_deferrable = ExtractTxnBoolOption(de, defname);
      if (!is_deferrable.ok())
        return is_deferrable.status();
      *deferrable = is_deferrable.value();
    } else {
      return Unsupported(fmt::format("transaction option '{}'", defname));
    }
  }

  return Status::Ok();
}

// Extracts the savepoint name from `SAVEPOINT`, `ROLLBACK TO [SAVEPOINT]`, or
// `RELEASE [SAVEPOINT]`. Modern `libpg-query` sets `stmt.savepoint_name`,
// while older grammar variants encoded `DefElem("savepoint_name", String|AConst)`
// inside `stmt.options`; checking both avoids fragility while still rejecting
// `AND CHAIN` or unexpected extra options with `0A000`.
Result<std::string> ExtractSavepointName(const PgQuery__TransactionStmt& stmt) {
  if (stmt.chain) {
    return Unsupported("AND CHAIN on savepoint statement");
  }

  std::string name(PbStr(stmt.savepoint_name));
  const auto options = PbNodes(stmt.options, stmt.n_options);

  if (!name.empty()) {
    if (!options.empty()) {
      return Unsupported("savepoint options");
    }
    return name;
  }

  for (const PgQuery__Node* opt_node : options) {
    if (opt_node == nullptr ||
        opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        opt_node->def_elem == nullptr) {
      return Unsupported("unexpected savepoint option node");
    }

    const PgQuery__DefElem& de = *opt_node->def_elem;
    const std::string_view defname = PbStr(de.defname);
    if (defname != "savepoint_name") {
      return Unsupported(fmt::format("savepoint option '{}'", defname));
    }
    if (de.arg == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: savepoint_name DefElem missing arg");
    }

    if (de.arg->node_case == PG_QUERY__NODE__NODE_STRING &&
        de.arg->string != nullptr) {
      name = std::string(PbStr(de.arg->string->sval));
    } else if (de.arg->node_case == PG_QUERY__NODE__NODE_A_CONST &&
               de.arg->a_const != nullptr && !de.arg->a_const->isnull &&
               de.arg->a_const->val_case == PG_QUERY__A__CONST__VAL_SVAL &&
               de.arg->a_const->sval != nullptr) {
      name = std::string(PbStr(de.arg->a_const->sval->sval));
    } else {
      return Unsupported("non-string savepoint_name option");
    }
  }

  if (name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: TransactionStmt missing savepoint_name");
  }
  return name;
}

// Extracts a single constant GUC argument (`A_Const` integer, float/numeric
// string, text, or boolean) as canonical string `value_text`.
// Formatting signed integers explicitly (`std::to_string`) preserves negative
// values such as `SET statement_timeout = -1` so `Session`'s `ParsePgTimeoutMs`
// rejects them cleanly with SQLSTATE `22023` (`invalid_parameter_value`).
Result<std::string> ExtractGucValueText(const PgQuery__Node* arg) {
  if (arg == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: null argument node in SET statement");
  }

  // `SET TIME ZONE INTERVAL '+08:00'` wraps the literal string inside a
  // `TypeCast` targeting `interval`; unwrap only `interval` casts.
  if (arg->node_case == PG_QUERY__NODE__NODE_TYPE_CAST &&
      arg->type_cast != nullptr && arg->type_cast->arg != nullptr &&
      arg->type_cast->type_name != nullptr) {
    auto base_t = ExtractBaseTypeName(*arg->type_cast->type_name);
    if (base_t.ok() && base_t.value() == "interval") {
      return ExtractGucValueText(arg->type_cast->arg);
    }
  }

  // `SET TIME ZONE -5` or `SET TIME ZONE +8` may emit a unary `A_Expr`
  // wrapping an integer/float `A_Const`.
  if (arg->node_case == PG_QUERY__NODE__NODE_A_EXPR && arg->a_expr != nullptr &&
      arg->a_expr->kind == PG_QUERY__A__EXPR__KIND__AEXPR_OP &&
      arg->a_expr->lexpr == nullptr && arg->a_expr->rexpr != nullptr) {
    const auto op_nodes = PbNodes(arg->a_expr->name, arg->a_expr->n_name);
    if (op_nodes.size() == 1) {
      auto op_res = ExtractPgStringNode(op_nodes[0]);
      if (op_res.ok() && (op_res.value() == "-" || op_res.value() == "+")) {
        auto rhs_res = ExtractGucValueText(arg->a_expr->rexpr);
        if (!rhs_res.ok())
          return rhs_res.status();
        return op_res.value() + rhs_res.value();
      }
    }
  }

  if (arg->node_case == PG_QUERY__NODE__NODE_A_CONST &&
      arg->a_const != nullptr) {
    const PgQuery__AConst& c = *arg->a_const;
    if (c.isnull) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "SET parameter value cannot be NULL");
    }

    switch (c.val_case) {
      case PG_QUERY__A__CONST__VAL_IVAL:
        if (c.ival == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SET A_Const missing ival payload");
        }
        return std::to_string(static_cast<int64_t>(c.ival->ival));

      case PG_QUERY__A__CONST__VAL_FVAL:
        if (c.fval == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SET A_Const missing fval payload");
        }
        return std::string(PbStr(c.fval->fval));

      case PG_QUERY__A__CONST__VAL_SVAL:
        if (c.sval == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SET A_Const missing sval payload");
        }
        return std::string(PbStr(c.sval->sval));

      case PG_QUERY__A__CONST__VAL_BOOLVAL:
        if (c.boolval == nullptr) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "Parser: SET A_Const missing boolval payload");
        }
        return c.boolval->boolval != 0 ? std::string("true")
                                       : std::string("false");

      case PG_QUERY__A__CONST__VAL_BSVAL:
        return Unsupported("bit string literal in SET statement");

      case PG_QUERY__A__CONST__VAL__NOT_SET:
      default:
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: SET A_Const missing literal payload");
    }
  }

  // Defensive fallbacks in case a grammar path emits raw scalar value nodes
  // directly rather than wrapping them inside `A_Const`.
  switch (arg->node_case) {
    case PG_QUERY__NODE__NODE_INTEGER:
      if (arg->integer != nullptr) {
        return std::to_string(static_cast<int64_t>(arg->integer->ival));
      }
      break;

    case PG_QUERY__NODE__NODE_FLOAT:
      if (arg->float_ != nullptr) {
        return std::string(PbStr(arg->float_->fval));
      }
      break;

    case PG_QUERY__NODE__NODE_STRING:
      if (arg->string != nullptr) {
        return std::string(PbStr(arg->string->sval));
      }
      break;

    case PG_QUERY__NODE__NODE_BOOLEAN:
      if (arg->boolean != nullptr) {
        return arg->boolean->boolval != 0 ? std::string("true")
                                          : std::string("false");
      }
      break;

    default:
      break;
  }

  return Unsupported(
      fmt::format("non-constant expression '{}' in SET", PbNodeTypeName(arg)));
}

Result<bool> ParseBooleanKeyword(std::string_view text) {
  const std::string low = ToLowerAscii(text);
  if (low == "true" || low == "t" || low == "on" || low == "yes" ||
      low == "1") {
    return true;
  }
  if (low == "false" || low == "f" || low == "off" || low == "no" ||
      low == "0") {
    return false;
  }
  return Status::Error(SqlState::SYNTAX_ERROR,
                       "option requires a Boolean value");
}

Result<bool> ParseDefElemBoolean(const PgQuery__DefElem& de) {
  if (de.arg == nullptr) {
    return true;
  }

  const PgQuery__Node* arg = de.arg;
  switch (arg->node_case) {
    case PG_QUERY__NODE__NODE_INTEGER:
      if (arg->integer != nullptr) {
        return arg->integer->ival != 0;
      }
      break;

    case PG_QUERY__NODE__NODE_BOOLEAN:
      if (arg->boolean != nullptr) {
        return arg->boolean->boolval != 0;
      }
      break;

    case PG_QUERY__NODE__NODE_STRING:
      if (arg->string != nullptr) {
        return ParseBooleanKeyword(PbStr(arg->string->sval));
      }
      break;

    case PG_QUERY__NODE__NODE_A_CONST:
      if (arg->a_const != nullptr && !arg->a_const->isnull) {
        const PgQuery__AConst& c = *arg->a_const;
        if (c.val_case == PG_QUERY__A__CONST__VAL_BOOLVAL &&
            c.boolval != nullptr) {
          return c.boolval->boolval != 0;
        }
        if (c.val_case == PG_QUERY__A__CONST__VAL_IVAL && c.ival != nullptr) {
          return c.ival->ival != 0;
        }
        if (c.val_case == PG_QUERY__A__CONST__VAL_SVAL && c.sval != nullptr) {
          return ParseBooleanKeyword(PbStr(c.sval->sval));
        }
      }
      break;

    default:
      break;
  }

  return Status::Error(SqlState::SYNTAX_ERROR,
                       "option requires a Boolean value");
}

}  // namespace

// -----------------------------------------------------------------------------
// Transaction, GUC, EXPLAIN, VACUUM, COPY & Pub/Sub Converters
// -----------------------------------------------------------------------------

// Parses `TransactionStmt`:
//   - `TRANS_STMT_BEGIN` / `TRANS_STMT_START`:
//       `options` holds `DefElem` nodes (`transaction_isolation`,
//       `transaction_read_only`, `transaction_deferrable`). Omitted fields stay
//       `std::nullopt` so `Session` inherits session defaults at `BEGIN` time.
//   - `TRANS_STMT_COMMIT` / `TRANS_STMT_ROLLBACK`: propagates `stmt.chain`
//     (`AND [NO] CHAIN`) and rejects non-empty `options` with `0A000`.
//   - `TRANS_STMT_SAVEPOINT` / `TRANS_STMT_ROLLBACK_TO` / `TRANS_STMT_RELEASE`:
//     extracts savepoint identifier and rejects `chain` / extra options.
//   - 2PC (`TRANS_STMT_PREPARE`, `COMMIT_PREPARED`, `ROLLBACK_PREPARED`):
//     rejected with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseTransactionStmt(
    const PgQuery__TransactionStmt& stmt) {
  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_BEGIN ||
      stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_START) {
    if (stmt.chain) {
      return Unsupported("AND CHAIN on BEGIN");
    }

    std::optional<IsolationLevel> iso;
    std::optional<AccessMode> mode;
    std::optional<bool> deferrable;
    Status st = ParseTxnModeOptions(PbNodes(stmt.options, stmt.n_options), &iso,
                                    &mode, &deferrable);
    if (!st.ok()) {
      return st;
    }

    return std::make_unique<ast::BeginStmt>(iso, mode, deferrable);
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_COMMIT) {
    if (!PbNodes(stmt.options, stmt.n_options).empty()) {
      return Unsupported("COMMIT options");
    }
    return std::make_unique<ast::CommitStmt>(stmt.chain != 0);
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_ROLLBACK) {
    if (!PbNodes(stmt.options, stmt.n_options).empty()) {
      return Unsupported("ROLLBACK options");
    }
    return std::make_unique<ast::RollbackStmt>(stmt.chain != 0);
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_SAVEPOINT) {
    auto sp_name = ExtractSavepointName(stmt);
    if (!sp_name.ok())
      return sp_name.status();
    return std::make_unique<ast::SavepointStmt>(std::move(sp_name).value());
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_ROLLBACK_TO) {
    auto sp_name = ExtractSavepointName(stmt);
    if (!sp_name.ok())
      return sp_name.status();
    return std::make_unique<ast::RollbackToSavepointStmt>(
        std::move(sp_name).value());
  }

  if (stmt.kind == PG_QUERY__TRANSACTION_STMT_KIND__TRANS_STMT_RELEASE) {
    auto sp_name = ExtractSavepointName(stmt);
    if (!sp_name.ok())
      return sp_name.status();
    return std::make_unique<ast::ReleaseSavepointStmt>(
        std::move(sp_name).value());
  }

  return Unsupported(fmt::format(
      "transaction statement kind '{}'",
      PbEnumName(pg_query__transaction_stmt_kind__descriptor, stmt.kind)));
}

// Parses `VariableSetStmt`:
//   - `VAR_SET_MULTI`:
//       `SET TRANSACTION ...` (`name == "transaction"`, `!is_local`) and
//       `SET SESSION CHARACTERISTICS AS TRANSACTION ...` (`name == "session
//       characteristics"`, `!is_local`); rejects `SET LOCAL TRANSACTION` and
//       unknown multi-option forms with `0A000`.
//   - `VAR_SET_VALUE`:
//       `SET [SESSION | LOCAL] <name> = <const>` -> `ast::SetGucStmt` with
//       single `A_Const` formatted into `value_text`. Rejects multi-argument
//       lists (e.g. `SET search_path = a, b`) and non-constant expressions.
//   - `VAR_SET_DEFAULT`:
//       `SET [SESSION | LOCAL] <name> TO DEFAULT` -> `ast::SetGucStmt` with
//       `is_default = true`.
//   - `VAR_RESET` / `VAR_RESET_ALL`:
//       `RESET <name>` / `RESET ALL` -> `ast::SetGucStmt` with `is_reset = true`
//       (and `is_reset_all = true`, empty `name` for `RESET ALL`).
Result<std::unique_ptr<ast::Statement>> ParseVariableSetStmt(
    const PgQuery__VariableSetStmt& stmt) {
  const std::string lower_name = ToLowerAscii(PbStr(stmt.name));

  switch (stmt.kind) {
    case PG_QUERY__VARIABLE_SET_KIND__VAR_SET_MULTI: {
      if (stmt.is_local) {
        return Unsupported("SET LOCAL TRANSACTION");
      }
      if (lower_name != "transaction" &&
          lower_name != "session characteristics") {
        return Unsupported(
            fmt::format("SET multi-option '{}'", PbStr(stmt.name)));
      }

      std::optional<IsolationLevel> iso;
      std::optional<AccessMode> mode;
      std::optional<bool> deferrable;
      Status st = ParseTxnModeOptions(PbNodes(stmt.args, stmt.n_args), &iso,
                                      &mode, &deferrable);
      if (!st.ok()) {
        return st;
      }

      if (lower_name == "transaction") {
        return std::make_unique<ast::SetTransactionStmt>(iso, mode, deferrable);
      }
      return std::make_unique<ast::SetSessionCharacteristicsStmt>(iso, mode,
                                                                  deferrable);
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_SET_VALUE: {
      if (lower_name.empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: VariableSetStmt VAR_SET_VALUE missing name");
      }

      const auto args = PbNodes(stmt.args, stmt.n_args);
      if (args.empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "SET statement requires a parameter value");
      }
      if (args.size() != 1 && lower_name != "search_path") {
        return Unsupported("multi-argument SET statement");
      }

      auto out = std::make_unique<ast::SetGucStmt>();
      out->name = lower_name;
      out->is_local = (stmt.is_local != 0);
      out->value_list.reserve(args.size());
      for (const PgQuery__Node* arg : args) {
        auto val_res = ExtractGucValueText(arg);
        if (!val_res.ok()) {
          return val_res.status();
        }
        out->value_list.push_back(std::move(val_res).value());
      }
      if (out->value_list.size() == 1) {
        out->value_text = out->value_list[0];
      }
      return out;
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_SET_DEFAULT: {
      if (lower_name.empty()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Parser: VariableSetStmt VAR_SET_DEFAULT missing name");
      }
      if (!PbNodes(stmt.args, stmt.n_args).empty()) {
        return Unsupported("arguments in SET ... TO DEFAULT");
      }

      auto out = std::make_unique<ast::SetGucStmt>();
      out->name = lower_name;
      out->is_local = (stmt.is_local != 0);
      out->is_default = true;
      return out;
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_RESET: {
      if (lower_name.empty()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Parser: VariableSetStmt VAR_RESET missing name");
      }
      if (stmt.is_local) {
        return Unsupported("LOCAL RESET");
      }

      auto out = std::make_unique<ast::SetGucStmt>();
      out->name = lower_name;
      out->is_reset = true;
      return out;
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_RESET_ALL: {
      auto out = std::make_unique<ast::SetGucStmt>();
      out->is_reset = true;
      out->is_reset_all = true;
      return out;
    }

    case PG_QUERY__VARIABLE_SET_KIND__VAR_SET_CURRENT:
      return Unsupported("SET ... FROM CURRENT");

    case PG_QUERY__VARIABLE_SET_KIND__VARIABLE_SET_KIND_UNDEFINED:
    default:
      return Unsupported(
          fmt::format("SET/RESET statement '{}'",
                      lower_name.empty() ? "<all>" : lower_name));
  }
}

// Parses `VariableShowStmt` (`SHOW <name>`), normalizing `name` to lowercase
// and rejecting `SHOW ALL` with `0A000` (multi-row parameter enumeration is
// deferred).
Result<std::unique_ptr<ast::Statement>> ParseVariableShowStmt(
    const PgQuery__VariableShowStmt& stmt) {
  std::string lower_name = ToLowerAscii(PbStr(stmt.name));
  if (lower_name.empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: VariableShowStmt missing name");
  }
  if (lower_name == "all") {
    return Unsupported("SHOW ALL");
  }
  return std::make_unique<ast::ShowGucStmt>(std::move(lower_name));
}

// Parses `ExplainStmt` (`EXPLAIN [(ANALYZE, BUFFERS)] <SELECT | INSERT |
// UPDATE | DELETE>`). Allows `"analyze"` and `"buffers"` boolean options,
// rejects duplicate options with `42601`, rejects `BUFFERS` without `ANALYZE`
// with `0A000`, and rejects all other options (`VERBOSE`, `FORMAT`, etc.) or
// non-DML/non-query inner statements with `0A000`.
Result<std::unique_ptr<ast::Statement>> ParseExplainStmt(
    const PgQuery__ExplainStmt& stmt) {
  bool analyze = false;
  bool saw_analyze = false;
  bool buffers = false;
  bool saw_buffers = false;

  for (const PgQuery__Node* opt_node : PbNodes(stmt.options, stmt.n_options)) {
    if (opt_node == nullptr ||
        opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        opt_node->def_elem == nullptr) {
      return Unsupported("unexpected EXPLAIN option node");
    }
    const PgQuery__DefElem& de = *opt_node->def_elem;
    const std::string_view defname = PbStr(de.defname);
    const std::string lower = ToLowerAscii(defname);

    if (lower == "analyze") {
      if (saw_analyze) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant options");
      }
      auto flag = ParseDefElemBoolean(de);
      if (!flag.ok())
        return flag.status();
      analyze = flag.value();
      saw_analyze = true;
    } else if (lower == "buffers") {
      if (saw_buffers) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "conflicting or redundant options");
      }
      auto flag = ParseDefElemBoolean(de);
      if (!flag.ok())
        return flag.status();
      buffers = flag.value();
      saw_buffers = true;
    } else {
      return Unsupported(fmt::format("EXPLAIN option '{}'", defname));
    }
  }

  if (buffers && !analyze) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "EXPLAIN option BUFFERS requires ANALYZE");
  }

  if (stmt.query == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: ExplainStmt missing query");
  }

  auto inner = ParseSingleStatement(stmt.query);
  if (!inner.ok())
    return inner.status();

  const ast::StmtKind k = inner.value()->kind;
  if (k != ast::StmtKind::SELECT && k != ast::StmtKind::INSERT &&
      k != ast::StmtKind::UPDATE && k != ast::StmtKind::DELETE) {
    return Unsupported("EXPLAIN for non-query/non-DML statement");
  }

  auto out = std::make_unique<ast::ExplainStmt>();
  out->analyze = analyze;
  out->buffers = buffers;
  out->inner = std::move(inner.value());
  return out;
}

// Parses `VacuumStmt`.
// In `libpg-query`, `VACUUM` sets `is_vacuumcmd: true` whereas standalone
// `ANALYZE` leaves `is_vacuumcmd` false:
//   - `VACUUM [table];`: empty `rels` vacuums the database; 1 `VacuumRelation`
//     vacuums that table; >1 tables, `va_cols`, or options -> 0A000.
//   - `ANALYZE [table];`: empty `rels` analyzes all tables; 1 `VacuumRelation`
//     analyzes that table; >1 tables, `va_cols`, or options -> 0A000.
Result<std::unique_ptr<ast::Statement>> ParseVacuumStmt(
    const PgQuery__VacuumStmt& stmt) {
  const auto options = PbNodes(stmt.options, stmt.n_options);
  const auto rels = PbNodes(stmt.rels, stmt.n_rels);

  if (!stmt.is_vacuumcmd) {
    if (!options.empty()) {
      return Unsupported("ANALYZE options");
    }

    auto out = std::make_unique<ast::AnalyzeStmt>();
    if (rels.empty()) {
      return out;
    }
    if (rels.size() > 1) {
      return Unsupported("ANALYZE multiple tables");
    }

    const PgQuery__Node* r_node = rels[0];
    if (r_node == nullptr ||
        r_node->node_case != PG_QUERY__NODE__NODE_VACUUM_RELATION ||
        r_node->vacuum_relation == nullptr) {
      return Unsupported("unexpected node in ANALYZE relation list");
    }
    const PgQuery__VacuumRelation& vrel = *r_node->vacuum_relation;

    if (!PbNodes(vrel.va_cols, vrel.n_va_cols).empty()) {
      return Unsupported("ANALYZE column list");
    }
    if (vrel.relation == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Parser: VacuumRelation missing relation");
    }

    auto rel = ParseRangeVar(*vrel.relation, /*allow_alias=*/false);
    if (!rel.ok())
      return rel.status();
    out->table = std::move(rel.value());
    return out;
  }

  if (!options.empty()) {
    return Unsupported("VACUUM options (FULL, FREEZE, ANALYZE, etc.)");
  }

  auto out = std::make_unique<ast::VacuumStmt>();
  if (rels.empty()) {
    return out;
  }
  if (rels.size() > 1) {
    return Unsupported("VACUUM multiple tables");
  }

  const PgQuery__Node* r_node = rels[0];
  if (r_node == nullptr ||
      r_node->node_case != PG_QUERY__NODE__NODE_VACUUM_RELATION ||
      r_node->vacuum_relation == nullptr) {
    return Unsupported("unexpected node in VACUUM relation list");
  }
  const PgQuery__VacuumRelation& vrel = *r_node->vacuum_relation;
  if (!PbNodes(vrel.va_cols, vrel.n_va_cols).empty()) {
    return Unsupported("VACUUM column list");
  }
  if (vrel.relation == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Parser: VacuumRelation missing relation");
  }

  auto rel = ParseRangeVar(*vrel.relation, /*allow_alias=*/false);
  if (!rel.ok()) {
    return rel.status();
  }
  out->target_schema = std::move(rel.value().schema_name);
  out->target_table = std::move(rel.value().table_name);
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseCopyStmt(
    const PgQuery__CopyStmt& cs) {
  auto out = std::make_unique<ast::CopyStmt>();
  out->is_from = (cs.is_from != 0);
  out->is_program = (cs.is_program != 0);

  if (cs.relation != nullptr) {
    out->table_schema = std::string(PbStr(cs.relation->schemaname));
    out->table_name = std::string(PbStr(cs.relation->relname));
  }

  for (size_t i = 0; i < cs.n_attlist; ++i) {
    const PgQuery__Node* col_node = cs.attlist[i];
    if (col_node == nullptr ||
        col_node->node_case != PG_QUERY__NODE__NODE_STRING ||
        col_node->string == nullptr) {
      return Unsupported("non-identifier column in COPY column list");
    }
    out->column_names.emplace_back(PbStr(col_node->string->sval));
  }

  if (cs.query != nullptr) {
    auto q_res = ParseSingleStatement(cs.query);
    if (!q_res.ok()) {
      return q_res.status();
    }
    out->query = std::move(q_res).value();
  }

  // `PgQuery__CopyStmt::filename` is a proto3 string without a presence bit:
  // empty string represents `STDIN`/`STDOUT`.
  const std::string_view fname = PbStr(cs.filename);
  if (!fname.empty()) {
    out->filename = std::string(fname);
  }

  out->options.reserve(cs.n_options);
  for (size_t i = 0; i < cs.n_options; ++i) {
    const PgQuery__Node* opt_node = cs.options[i];
    if (opt_node == nullptr ||
        opt_node->node_case != PG_QUERY__NODE__NODE_DEF_ELEM ||
        opt_node->def_elem == nullptr) {
      return Unsupported("unexpected COPY option node");
    }

    const PgQuery__DefElem& de = *opt_node->def_elem;
    ast::CopyOption opt;
    opt.name = std::string(PbStr(de.defname));
    for (char& ch : opt.name) {
      if (ch >= 'A' && ch <= 'Z') {
        ch = static_cast<char>(ch - 'A' + 'a');
      }
    }

    if (de.arg == nullptr) {
      opt.kind = ast::CopyOption::ValueKind::NONE;
    } else {
      switch (de.arg->node_case) {
        case PG_QUERY__NODE__NODE_BOOLEAN:
          if (de.arg->boolean == nullptr) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: null COPY boolean option");
          }
          opt.kind = ast::CopyOption::ValueKind::BOOL;
          opt.bool_val = (de.arg->boolean->boolval != 0);
          break;

        case PG_QUERY__NODE__NODE_INTEGER:
          if (de.arg->integer == nullptr) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: null COPY integer option");
          }
          opt.kind = ast::CopyOption::ValueKind::INT;
          opt.int_val = de.arg->integer->ival;
          break;

        case PG_QUERY__NODE__NODE_STRING:
          if (de.arg->string == nullptr) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: null COPY string option");
          }
          opt.kind = ast::CopyOption::ValueKind::STRING;
          opt.str_val = std::string(PbStr(de.arg->string->sval));
          break;

        case PG_QUERY__NODE__NODE_FLOAT:
          if (de.arg->float_ == nullptr) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: null COPY float option");
          }
          opt.kind = ast::CopyOption::ValueKind::STRING;
          opt.str_val = std::string(PbStr(de.arg->float_->fval));
          break;

        case PG_QUERY__NODE__NODE_A_STAR:
          opt.kind = ast::CopyOption::ValueKind::STAR;
          break;

        case PG_QUERY__NODE__NODE_LIST: {
          if (de.arg->list == nullptr) {
            return Status::Error(SqlState::INTERNAL_ERROR,
                                 "Parser: null COPY option list");
          }
          opt.kind = ast::CopyOption::ValueKind::IDENT_LIST;
          opt.ident_list.reserve(de.arg->list->n_items);
          for (size_t j = 0; j < de.arg->list->n_items; ++j) {
            const PgQuery__Node* item = de.arg->list->items[j];
            if (item == nullptr ||
                item->node_case != PG_QUERY__NODE__NODE_STRING ||
                item->string == nullptr) {
              return Status::Errorf(
                  SqlState::INVALID_PARAMETER_VALUE,
                  "COPY option '{}' list items must be column identifiers",
                  opt.name);
            }
            opt.ident_list.emplace_back(PbStr(item->string->sval));
          }
          break;
        }

        case PG_QUERY__NODE__NODE_TYPE_NAME: {
          if (de.arg->type_name != nullptr && de.arg->type_name->n_names > 0 &&
              de.arg->type_name->names[de.arg->type_name->n_names - 1] !=
                  nullptr &&
              de.arg->type_name->names[de.arg->type_name->n_names - 1]
                      ->node_case == PG_QUERY__NODE__NODE_STRING &&
              de.arg->type_name->names[de.arg->type_name->n_names - 1]
                      ->string != nullptr) {
            opt.kind = ast::CopyOption::ValueKind::STRING;
            opt.str_val = std::string(
                PbStr(de.arg->type_name->names[de.arg->type_name->n_names - 1]
                          ->string->sval));
            break;
          }
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid argument for COPY option '{}'",
                                opt.name);
        }

        default:
          return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                                "invalid argument for COPY option '{}'",
                                opt.name);
      }
    }

    out->options.push_back(std::move(opt));
  }

  if (cs.where_clause != nullptr) {
    auto w_res = ParseExpr(cs.where_clause);
    if (!w_res.ok()) {
      return w_res.status();
    }
    out->where_clause = std::move(w_res).value();
  }

  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseListenStmt(
    const PgQuery__ListenStmt& stmt) {
  auto out = std::make_unique<ast::ListenStmt>();
  out->channel = std::string(PbStr(stmt.conditionname));
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseUnlistenStmt(
    const PgQuery__UnlistenStmt& stmt) {
  auto out = std::make_unique<ast::UnlistenStmt>();
  const std::string_view ch = PbStr(stmt.conditionname);
  if (ch.empty()) {
    out->unlisten_all = true;
  } else {
    out->channel = std::string(ch);
  }
  return out;
}

Result<std::unique_ptr<ast::Statement>> ParseNotifyStmt(
    const PgQuery__NotifyStmt& stmt) {
  auto out = std::make_unique<ast::NotifyStmt>();
  out->channel = std::string(PbStr(stmt.conditionname));
  out->payload = std::string(PbStr(stmt.payload));
  return out;
}

}  // namespace rocksql::parser_detail
