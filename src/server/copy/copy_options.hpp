#pragma once

// =============================================================================
// server/copy/copy_options.hpp — COPY Format Options, Sandbox & Codec Contracts
// =============================================================================
//
// Declares the format-agnostic options model, extension inference, canonical
// server-side path sandbox validator (`ResolveAndValidateCopyPath`), and
// streaming `CopyRowReader` / `CopyRowWriter` interfaces shared across RockSQL's
// four native COPY formats (`TEXT`, `CSV`, `JSONL`, and Excel `XLSX`).
//
// Compile-Firewall Invariant:
//   This header and every codec implementation (`copy_text_csv`, `copy_jsonl`,
//   `copy_xlsx`) intentionally avoid `txn/txn.hpp`, `server/session_internal.hpp`,
//   `server/wire/*`, and `<asio/...>` to keep `txn/lock_manager.hpp` fan-in
//   strictly below the 20% ceiling and keep codecs unit-testable in isolation.
// =============================================================================

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "parser/ast.hpp"

namespace rocksql {

class TimeZoneSpec;

namespace copy {

// Supported native data exchange formats for `COPY ... WITH (FORMAT ...)`.
enum class CopyFormat : uint8_t {
  TEXT,
  CSV,
  JSONL,
  XLSX,
};

// `HEADER` option mode for `COPY`:
//   - `NONE`:  no header row written or skipped.
//   - `TRUE`:  write header row on `TO`; skip first row on `FROM`.
//   - `MATCH`: `FROM` only (`CSV`/`XLSX`) — validate header column names match
//              target columns (count, order, case-insensitive name).
enum class CopyHeaderMode : uint8_t {
  NONE,
  TRUE,
  MATCH,
};

// Error handling policy for malformed input rows during `COPY ... FROM`.
enum class CopyOnError : uint8_t {
  STOP,
  IGNORE,
};

// Schema description of one column participating in a `COPY` operation.
struct CopyColumnSpec {
  std::string name;
  LogicalType type;
  bool has_default = false;
};

// Validated, normalized options resolved from `ast::CopyStmt`.
struct CopyOptions {
  CopyFormat format = CopyFormat::TEXT;
  CopyHeaderMode header = CopyHeaderMode::NONE;
  char delimiter = '\t';
  std::string null_str = "\\N";
  char quote = '"';
  char escape = '"';

  bool force_quote_all = false;
  std::vector<std::string> force_quote_cols;
  bool force_not_null_all = false;
  std::vector<std::string> force_not_null_cols;
  bool force_null_all = false;
  std::vector<std::string> force_null_cols;

  // Excel `.xlsx` worksheet selector (mutually exclusive: exact name or
  // 1-based positive index; defaults to sheet 1 on import / `"Sheet1"` on
  // export).
  std::optional<std::string> sheet_name;
  std::optional<int64_t> sheet_index;

  CopyOnError on_error = CopyOnError::STOP;

  // Returns true when PostgreSQL v3 `CopyInResponse` / `CopyOutResponse`
  // should advertise binary wire framing (`overall_format = 1`), preserving
  // raw ZIP bytes verbatim across `psql \copy` and `psycopg3`.
  [[nodiscard]] bool IsBinaryWireFormat() const noexcept {
    return format == CopyFormat::XLSX;
  }
};

// Single row emitted by a `CopyRowReader`.
// `values` and `use_default` are aligned 1-to-1 with the reader's target
// `CopyColumnSpec` vector. When `use_default[i]` is true (sparse key-mapped
// JSONL where key `columns[i].name` was absent), `CopyInSession` evaluates the
// table's compiled `DEFAULT`/`IDENTITY` expression for column `i`.
struct ParsedCopyRow {
  std::vector<Value> values;
  std::vector<bool> use_default;
};

using CopyRowCallback = std::function<Status(ParsedCopyRow&&)>;

// Abstract streaming row reader for `COPY ... FROM`.
class CopyRowReader {
 public:
  virtual ~CopyRowReader() = default;

  // Feeds an arbitrary byte slice from wire `CopyData` or file reads and
  // invokes `on_row` for every complete decoded row.
  [[nodiscard]] virtual Status Feed(std::string_view bytes,
                                    const CopyRowCallback& on_row) = 0;

  // Signals end-of-stream, flushes any final buffered row (or parses a staged
  // `.xlsx` archive), and validates EOF invariants (e.g. unclosed CSV quotes).
  [[nodiscard]] virtual Status Finish(const CopyRowCallback& on_row) = 0;

  [[nodiscard]] virtual uint64_t rows_skipped() const noexcept = 0;

  // True if a `TEXT` stream encountered PostgreSQL's `\.` end-of-data line.
  [[nodiscard]] virtual bool saw_end_marker() const noexcept { return false; }
};

// Abstract streaming row writer for `COPY ... TO`.
class CopyRowWriter {
 public:
  virtual ~CopyRowWriter() = default;

  [[nodiscard]] virtual Status WriteHeader(std::string* out) = 0;
  [[nodiscard]] virtual Status WriteRow(std::span<const Value> row,
                                        std::string* out) = 0;
  [[nodiscard]] virtual Status Finish(std::string* out) = 0;
};

// Returns a short canonical lowercase format name (`"text"`, `"csv"`,
// `"jsonl"`, `"xlsx"`) for logs and error diagnostics.
[[nodiscard]] std::string_view CopyFormatName(CopyFormat fmt) noexcept;

// Infers `CopyFormat` from a filename's lowercase extension (`.csv` -> `CSV`,
// `.tsv`/`.txt` -> `TEXT`, `.jsonl`/`.ndjson` -> `JSONL`, `.xlsx` -> `XLSX`),
// returning `std::nullopt` for unrecognized extensions.
[[nodiscard]] std::optional<CopyFormat> InferCopyFormatFromFilename(
    std::string_view filename) noexcept;

// Parses and validates all `COPY` options from `stmt`, applying extension-based
// format inference when `FORMAT` is omitted and `stmt.filename` is set.
[[nodiscard]] Result<CopyOptions> ParseCopyOptions(const ast::CopyStmt& stmt);

// Resolves `requested_path` against `allowed_dir` and enforces strict canonical
// directory confinement:
//   - Empty `allowed_dir` -> `42501 INSUFFICIENT_PRIVILEGE` (disabled by
//     default; directs users to `STDIN`/`STDOUT` / `psql \copy` or
//     `--copy-dir`).
//   - Rejects empty path or embedded NUL (`22023`).
//   - Canonicalizes `allowed_dir` and verifies every path component prefix
//     matches (blocking `../` traversal, prefix tricks like `/dir_evil`, and
//     symlink escapes).
//   - For `is_from == true`: verifies target exists and is a regular file.
//   - For `is_from == false`: verifies parent directory exists inside
//     `allowed_dir`, target is not a directory, and any existing target is not
//     a symlink pointing outside `allowed_dir`.
[[nodiscard]] Result<std::filesystem::path> ResolveAndValidateCopyPath(
    std::string_view allowed_dir, std::string_view requested_path,
    bool is_from);

// Validates `columns` against header names for `HEADER 'match'` (case-
// insensitive match, exact count & order).
[[nodiscard]] Status ValidateMatchedHeader(
    std::span<const CopyColumnSpec> columns,
    std::span<const std::string> header_fields);

// Case-insensitive ASCII equality helper shared by option and header checks.
[[nodiscard]] bool AsciiEqualsIgnoreCase(std::string_view a,
                                         std::string_view b) noexcept;

}  // namespace copy
}  // namespace rocksql
