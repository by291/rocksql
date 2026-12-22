#pragma once

// =============================================================================
// common/base/status.hpp — Error Handling & PostgreSQL SQLSTATE Propagation
// =============================================================================
//
// RockSQL avoids throwing C++ exceptions across engine module boundaries.
// Instead, fallible operations return either `Status` (for void outcomes) or
// `Result<T>` (for typed values). Every error carries a standard 5-character
// PostgreSQL SQLSTATE code so the PG v3 wire layer can emit faithful
// ErrorResponse ('E') packets and clients like `psql` see real PG error codes.
// =============================================================================

#include <fmt/format.h>

#include <cassert>
#include <cstdlib>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace rocksql {

// Standard PostgreSQL 5-character SQLSTATE condition codes used across RockSQL.
// Reference: PostgreSQL Appendix A ("PostgreSQL Error Codes").
enum class SqlState {
  OK,                            // 00000: successful_completion
  SYNTAX_ERROR,                  // 42601: syntax_error
  UNDEFINED_TABLE,               // 42P01: undefined_table
  DUPLICATE_PREPARED_STATEMENT,  // 42P05: duplicate_prepared_statement
  DUPLICATE_SCHEMA,              // 42P06: duplicate_schema
  DUPLICATE_TABLE,               // 42P07: duplicate_table
  INVALID_COLUMN_REFERENCE,  // 42P10: invalid_column_reference (ON CONFLICT arbiter mismatch)
  INVALID_TABLE_DEFINITION,   // 42P16: invalid_table_definition
  INVALID_OBJECT_DEFINITION,  // 42P17: invalid_object_definition
  WINDOWING_ERROR,            // 42P20: windowing_error
  DUPLICATE_COLUMN,           // 42701: duplicate_column
  AMBIGUOUS_COLUMN,           // 42702: ambiguous_column
  UNDEFINED_COLUMN,           // 42703: undefined_column
  UNDEFINED_OBJECT,           // 42704: undefined_object (e.g. missing index)
  DUPLICATE_OBJECT,           // 42710: duplicate_object (e.g. existing index)
  DUPLICATE_ALIAS,         // 42712: duplicate_alias (dup table/alias in FROM)
  AMBIGUOUS_FUNCTION,      // 42725: ambiguous_function / ambiguous operator
  GROUPING_ERROR,          // 42803: grouping_error
  DATATYPE_MISMATCH,       // 42804: datatype_mismatch
  WRONG_OBJECT_TYPE,       // 42809: wrong_object_type (e.g. DROP TABLE on view)
  INVALID_FOREIGN_KEY,     // 42830: invalid_foreign_key
  UNDEFINED_FUNCTION,      // 42883: undefined_function (or operator mismatch)
  GENERATED_ALWAYS,        // 428C9: generated_always (IDENTITY ALWAYS write)
  RESERVED_NAME,           // 42939: reserved_name (e.g. pg_* schema prefix)
  INDETERMINATE_DATATYPE,  // 42P18: indeterminate_datatype (unbound/unresolved $n)
  INVALID_RECURSION,  // 42P19: invalid_recursion (WITH RECURSIVE violation)
  INVALID_SCHEMA_NAME,  // 3F000: invalid_schema_name (missing schema / empty search_path)
  CARDINALITY_VIOLATION,  // 21000: cardinality_violation (scalar subquery > 1 row)
  NOT_NULL_VIOLATION,     // 23502: not_null_violation
  FOREIGN_KEY_VIOLATION,              // 23503: foreign_key_violation
  UNIQUE_VIOLATION,                   // 23505: unique_violation
  CHECK_VIOLATION,                    // 23514: check_violation
  DATA_EXCEPTION,                     // 22000: data_exception (vector dims)
  NUMERIC_OUT_OF_RANGE,               // 22003: numeric_value_out_of_range
  NULL_VALUE_NOT_ALLOWED,             // 22004: null_value_not_allowed
  INVALID_DATETIME_FORMAT,            // 22007: invalid_datetime_format
  DATETIME_FIELD_OVERFLOW,            // 22008: datetime_field_overflow
  SEQUENCE_GENERATOR_LIMIT_EXCEEDED,  // 2200H: sequence_generator_limit_exceeded
  SUBSTRING_ERROR,   // 22011: substring_error (negative length)
  DIVISION_BY_ZERO,  // 22012: division_by_zero
  INVALID_PRECEDING_OR_FOLLOWING_SIZE,  // 22013: invalid_preceding_or_following_size
  INVALID_ARGUMENT_FOR_NTH_VALUE,       // 22014: invalid_argument_for_nth_value
  INVALID_REGULAR_EXPRESSION,           // 2201B: invalid_regular_expression
  INVALID_ARGUMENT_FOR_LOGARITHM,       // 2201E: invalid_argument_for_logarithm
  INVALID_ARGUMENT_FOR_POWER_FUNCTION,  // 2201F: invalid_argument_for_power_function
  INVALID_ARGUMENT_FOR_NTILE,           // 2201G: invalid_argument_for_ntile
  INVALID_PARAMETER_VALUE,              // 22023: invalid_parameter_value
  ARRAY_SUBSCRIPT_ERROR,  // 2202E: array_subscript_error / byte offset error
  DUPLICATE_JSON_OBJECT_KEY_VALUE,                  // 22030
  INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION,  // 22031
  INVALID_JSON_TEXT,                                // 22032
  INVALID_SQL_JSON_SUBSCRIPT,                       // 22033
  MORE_THAN_ONE_SQL_JSON_ITEM,                      // 22034
  NO_SQL_JSON_ITEM,                                 // 22035
  NON_NUMERIC_SQL_JSON_ITEM,                        // 22036
  NON_UNIQUE_KEYS_IN_A_JSON_OBJECT,                 // 22037
  SINGLETON_SQL_JSON_ITEM_REQUIRED,                 // 22038
  SQL_JSON_ARRAY_NOT_FOUND,                         // 22039
  SQL_JSON_MEMBER_NOT_FOUND,                        // 2203A
  SQL_JSON_NUMBER_NOT_FOUND,                        // 2203B
  SQL_JSON_OBJECT_NOT_FOUND,                        // 2203C
  TOO_MANY_JSON_ARRAY_ELEMENTS,                     // 2203D
  TOO_MANY_JSON_OBJECT_MEMBERS,                     // 2203E
  SQL_JSON_SCALAR_REQUIRED,                         // 2203F
  SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE,      // 2203G
  INVALID_TEXT_REPRESENTATION,  // 22P02: invalid_text_representation
  BAD_COPY_FILE_FORMAT,         // 22P04: bad_copy_file_format
  UNTRANSLATABLE_CHARACTER,  // 22P05: untranslatable_character (e.g. \u0000 in jsonb)
  CHARACTER_NOT_IN_REPERTOIRE,  // 22021: character_not_in_repertoire (invalid UTF-8)
  DEPENDENT_OBJECTS_STILL_EXIST,        // 2BP01: dependent_objects_still_exist
  ACTIVE_SQL_TRANSACTION,               // 25001: active_sql_transaction
  READ_ONLY_SQL_TRANSACTION,            // 25006: read_only_sql_transaction
  NO_ACTIVE_SQL_TRANSACTION,            // 25P01: no_active_sql_transaction
  IN_FAILED_SQL_TRANSACTION,            // 25P02: in_failed_sql_transaction
  IDLE_IN_TRANSACTION_SESSION_TIMEOUT,  // 25P03: idle_in_transaction_session_timeout
  INVALID_SQL_STATEMENT_NAME,           // 26000: invalid_sql_statement_name
  INVALID_CURSOR_NAME,                  // 34000: invalid_cursor_name
  INVALID_SAVEPOINT_SPECIFICATION,  // 3B001: invalid_savepoint_specification
  SERIALIZATION_FAILURE,  // 40001: serialization_failure (MVCC write-write conflict)
  DEADLOCK_DETECTED,             // 40P01: deadlock_detected
  DISK_FULL,                     // 53100: disk_full
  OUT_OF_MEMORY,                 // 53200: out_of_memory
  TOO_MANY_CONNECTIONS,          // 53300: too_many_connections
  CONFIGURATION_LIMIT_EXCEEDED,  // 53400: configuration_limit_exceeded
  PROGRAM_LIMIT_EXCEEDED,        // 54000: program_limit_exceeded
  STATEMENT_TOO_COMPLEX,  // 54001: statement_too_complex (FK cascade depth)
  OBJECT_NOT_IN_PREREQUISITE_STATE,  // 55000: object_not_in_prerequisite_state
  CANT_CHANGE_RUNTIME_PARAM,         // 55P02: cant_change_runtime_param
  LOCK_NOT_AVAILABLE,      // 55P03: lock_not_available (NOWAIT / lock_timeout)
  QUERY_CANCELED,          // 57014: query_canceled
  ADMIN_SHUTDOWN,          // 57P01: admin_shutdown
  IO_ERROR,                // 58030: io_error
  INSUFFICIENT_PRIVILEGE,  // 42501: insufficient_privilege
  PROTOCOL_VIOLATION,      // 08P01: protocol_violation
  FEATURE_NOT_SUPPORTED,   // 0A000: feature_not_supported
  INTERNAL_ERROR,          // XX000: internal_error
  DATA_CORRUPTED           // XX001: data_corrupted
};

// Maps a strongly-typed SqlState enum to its exact 5-character PostgreSQL code.
[[nodiscard]] constexpr std::string_view SqlStateCode(SqlState state) noexcept {
  switch (state) {
    case SqlState::OK:
      return "00000";
    case SqlState::SYNTAX_ERROR:
      return "42601";
    case SqlState::UNDEFINED_TABLE:
      return "42P01";
    case SqlState::DUPLICATE_PREPARED_STATEMENT:
      return "42P05";
    case SqlState::DUPLICATE_SCHEMA:
      return "42P06";
    case SqlState::DUPLICATE_TABLE:
      return "42P07";
    case SqlState::INVALID_COLUMN_REFERENCE:
      return "42P10";
    case SqlState::INVALID_TABLE_DEFINITION:
      return "42P16";
    case SqlState::INVALID_OBJECT_DEFINITION:
      return "42P17";
    case SqlState::WINDOWING_ERROR:
      return "42P20";
    case SqlState::DUPLICATE_COLUMN:
      return "42701";
    case SqlState::AMBIGUOUS_COLUMN:
      return "42702";
    case SqlState::UNDEFINED_COLUMN:
      return "42703";
    case SqlState::UNDEFINED_OBJECT:
      return "42704";
    case SqlState::DUPLICATE_OBJECT:
      return "42710";
    case SqlState::DUPLICATE_ALIAS:
      return "42712";
    case SqlState::AMBIGUOUS_FUNCTION:
      return "42725";
    case SqlState::GROUPING_ERROR:
      return "42803";
    case SqlState::DATATYPE_MISMATCH:
      return "42804";
    case SqlState::WRONG_OBJECT_TYPE:
      return "42809";
    case SqlState::INVALID_FOREIGN_KEY:
      return "42830";
    case SqlState::UNDEFINED_FUNCTION:
      return "42883";
    case SqlState::GENERATED_ALWAYS:
      return "428C9";
    case SqlState::RESERVED_NAME:
      return "42939";
    case SqlState::INDETERMINATE_DATATYPE:
      return "42P18";
    case SqlState::INVALID_RECURSION:
      return "42P19";
    case SqlState::INVALID_SCHEMA_NAME:
      return "3F000";
    case SqlState::CARDINALITY_VIOLATION:
      return "21000";
    case SqlState::NOT_NULL_VIOLATION:
      return "23502";
    case SqlState::FOREIGN_KEY_VIOLATION:
      return "23503";
    case SqlState::UNIQUE_VIOLATION:
      return "23505";
    case SqlState::CHECK_VIOLATION:
      return "23514";
    case SqlState::DATA_EXCEPTION:
      return "22000";
    case SqlState::NUMERIC_OUT_OF_RANGE:
      return "22003";
    case SqlState::NULL_VALUE_NOT_ALLOWED:
      return "22004";
    case SqlState::INVALID_DATETIME_FORMAT:
      return "22007";
    case SqlState::DATETIME_FIELD_OVERFLOW:
      return "22008";
    case SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED:
      return "2200H";
    case SqlState::SUBSTRING_ERROR:
      return "22011";
    case SqlState::DIVISION_BY_ZERO:
      return "22012";
    case SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE:
      return "22013";
    case SqlState::INVALID_ARGUMENT_FOR_NTH_VALUE:
      return "22014";
    case SqlState::INVALID_REGULAR_EXPRESSION:
      return "2201B";
    case SqlState::INVALID_ARGUMENT_FOR_LOGARITHM:
      return "2201E";
    case SqlState::INVALID_ARGUMENT_FOR_POWER_FUNCTION:
      return "2201F";
    case SqlState::INVALID_ARGUMENT_FOR_NTILE:
      return "2201G";
    case SqlState::INVALID_PARAMETER_VALUE:
      return "22023";
    case SqlState::ARRAY_SUBSCRIPT_ERROR:
      return "2202E";
    case SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE:
      return "22030";
    case SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION:
      return "22031";
    case SqlState::INVALID_JSON_TEXT:
      return "22032";
    case SqlState::INVALID_SQL_JSON_SUBSCRIPT:
      return "22033";
    case SqlState::MORE_THAN_ONE_SQL_JSON_ITEM:
      return "22034";
    case SqlState::NO_SQL_JSON_ITEM:
      return "22035";
    case SqlState::NON_NUMERIC_SQL_JSON_ITEM:
      return "22036";
    case SqlState::NON_UNIQUE_KEYS_IN_A_JSON_OBJECT:
      return "22037";
    case SqlState::SINGLETON_SQL_JSON_ITEM_REQUIRED:
      return "22038";
    case SqlState::SQL_JSON_ARRAY_NOT_FOUND:
      return "22039";
    case SqlState::SQL_JSON_MEMBER_NOT_FOUND:
      return "2203A";
    case SqlState::SQL_JSON_NUMBER_NOT_FOUND:
      return "2203B";
    case SqlState::SQL_JSON_OBJECT_NOT_FOUND:
      return "2203C";
    case SqlState::TOO_MANY_JSON_ARRAY_ELEMENTS:
      return "2203D";
    case SqlState::TOO_MANY_JSON_OBJECT_MEMBERS:
      return "2203E";
    case SqlState::SQL_JSON_SCALAR_REQUIRED:
      return "2203F";
    case SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE:
      return "2203G";
    case SqlState::INVALID_TEXT_REPRESENTATION:
      return "22P02";
    case SqlState::BAD_COPY_FILE_FORMAT:
      return "22P04";
    case SqlState::UNTRANSLATABLE_CHARACTER:
      return "22P05";
    case SqlState::CHARACTER_NOT_IN_REPERTOIRE:
      return "22021";
    case SqlState::DEPENDENT_OBJECTS_STILL_EXIST:
      return "2BP01";
    case SqlState::ACTIVE_SQL_TRANSACTION:
      return "25001";
    case SqlState::READ_ONLY_SQL_TRANSACTION:
      return "25006";
    case SqlState::NO_ACTIVE_SQL_TRANSACTION:
      return "25P01";
    case SqlState::IN_FAILED_SQL_TRANSACTION:
      return "25P02";
    case SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT:
      return "25P03";
    case SqlState::INVALID_SQL_STATEMENT_NAME:
      return "26000";
    case SqlState::INVALID_CURSOR_NAME:
      return "34000";
    case SqlState::INVALID_SAVEPOINT_SPECIFICATION:
      return "3B001";
    case SqlState::SERIALIZATION_FAILURE:
      return "40001";
    case SqlState::DEADLOCK_DETECTED:
      return "40P01";
    case SqlState::DISK_FULL:
      return "53100";
    case SqlState::OUT_OF_MEMORY:
      return "53200";
    case SqlState::TOO_MANY_CONNECTIONS:
      return "53300";
    case SqlState::CONFIGURATION_LIMIT_EXCEEDED:
      return "53400";
    case SqlState::PROGRAM_LIMIT_EXCEEDED:
      return "54000";
    case SqlState::STATEMENT_TOO_COMPLEX:
      return "54001";
    case SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE:
      return "55000";
    case SqlState::CANT_CHANGE_RUNTIME_PARAM:
      return "55P02";
    case SqlState::LOCK_NOT_AVAILABLE:
      return "55P03";
    case SqlState::QUERY_CANCELED:
      return "57014";
    case SqlState::ADMIN_SHUTDOWN:
      return "57P01";
    case SqlState::IO_ERROR:
      return "58030";
    case SqlState::INSUFFICIENT_PRIVILEGE:
      return "42501";
    case SqlState::PROTOCOL_VIOLATION:
      return "08P01";
    case SqlState::FEATURE_NOT_SUPPORTED:
      return "0A000";
    case SqlState::INTERNAL_ERROR:
      return "XX000";
    case SqlState::DATA_CORRUPTED:
      return "XX001";
  }

  return "XX000";
}

// Represents the success or failure of an operation that produces no value.
// Default-constructed Status is OK; errors always carry a non-OK SqlState and
// a human-readable diagnostic message.
class Status {
 public:
  Status() = default;

  [[nodiscard]] static Status Ok() { return Status{}; }

  [[nodiscard]] static Status Error(SqlState state, std::string msg) {
    // Guard against accidentally tagging an error path with SqlState::OK,
    // which would make ok() return true and silently mask the failure.
    if (state == SqlState::OK) {
      assert(false && "Status::Error called with SqlState::OK");
      state = SqlState::INTERNAL_ERROR;
    }
    return Status(state, std::move(msg));
  }

  // Compile-time format-checked convenience builder backed by `fmt::format`.
  template <typename... Args>
  [[nodiscard]] static Status Errorf(SqlState state,
                                     fmt::format_string<Args...> fmt_str,
                                     Args&&... args) {
    return Error(state, fmt::format(fmt_str, std::forward<Args>(args)...));
  }

  [[nodiscard]] bool ok() const noexcept { return state_ == SqlState::OK; }
  [[nodiscard]] SqlState sql_state() const noexcept { return state_; }
  [[nodiscard]] const std::string& message() const noexcept { return message_; }

  bool operator==(const Status& other) const = default;

 private:
  Status(SqlState state, std::string msg)
      : state_(state), message_(std::move(msg)) {}

  SqlState state_ = SqlState::OK;
  std::string message_;
};

// Discriminated sum type holding either a successfully computed value of type T
// or a non-OK Status explaining why the operation failed.
//
// Both T and Status convert implicitly into Result<T>, allowing clean ergonomic
// early returns (`return Status::Error(...)` or `return computed_value;`).
// Ref-qualified `value()` overloads support moving move-only types such as
// `std::unique_ptr` directly out of temporary Results.
template <typename T>
class Result {
 public:
  Result(const T& val)
    requires std::is_copy_constructible_v<T>
      : storage_(std::in_place_type<T>, val) {}

  Result(T&& val)
    requires std::is_move_constructible_v<T>
      : storage_(std::in_place_type<T>, std::move(val)) {}

  // Converting constructor for derived-to-base pointers (e.g. unique_ptr<Derived>
  // -> Result<unique_ptr<Base>>) or string literals -> Result<std::string>.
  template <typename U>
    requires(!std::is_same_v<std::decay_t<U>, T> &&
             !std::is_same_v<std::decay_t<U>, Status> &&
             !std::is_same_v<std::decay_t<U>, Result<T>> &&
             std::is_convertible_v<U&&, T>)
  Result(U&& val) : storage_(std::in_place_type<T>, std::forward<U>(val)) {}

  Result(Status status)
      : storage_(std::in_place_type<Status>, std::move(status)) {
    assert(!std::get<Status>(storage_).ok() &&
           "Result<T> constructed from Status::Ok() has no value");
  }

  [[nodiscard]] bool ok() const noexcept {
    return std::holds_alternative<T>(storage_);
  }

  [[nodiscard]] const Status& status() const noexcept {
    if (ok()) {
      static const Status kOkStatus = Status::Ok();
      return kOkStatus;
    }
    return std::get<Status>(storage_);
  }

  T& value() & {
    EnsureOk();
    return std::get<T>(storage_);
  }

  const T& value() const& {
    EnsureOk();
    return std::get<T>(storage_);
  }

  T&& value() && {
    EnsureOk();
    return std::get<T>(std::move(storage_));
  }

  const T&& value() const&& {
    EnsureOk();
    return std::get<T>(std::move(storage_));
  }

 private:
  void EnsureOk() const {
    if (!ok()) {
      assert(false && "Accessed Result<T>::value() on an error Result");
      std::abort();
    }
  }

  std::variant<T, Status> storage_;
};

}  // namespace rocksql
