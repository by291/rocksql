#pragma once

// =============================================================================
// server/copy/copy_text_csv.hpp — Streaming PostgreSQL TEXT & RFC 4180 CSV Codecs
// =============================================================================
//
// Provides stateful, chunk-boundary-safe streaming readers and writers for:
//   1. PostgreSQL `TEXT` format: `\t`-delimited (or custom `DELIMITER`),
//      backslash escape decoding/encoding (`\b`, `\f`, `\n`, `\r`, `\t`, `\v`,
//      `\\`, `\ooo` octal, `\xhh` hex), `\N` NULL handling, and `\.`
//      end-of-data sentinel recognition.
//   2. RFC 4180 + PostgreSQL `CSV` format: multiline quoted fields, custom
//      `DELIMITER` / `QUOTE` / `ESCAPE`, UTF-8 BOM stripping, `HEADER` /
//      `HEADER 'match'`, `FORCE_QUOTE`, `FORCE_NOT_NULL`, and `FORCE_NULL`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "server/copy/copy_options.hpp"

namespace rocksql::copy {

// Constructs a streaming `TEXT` or `CSV` `CopyRowReader` for `columns`.
[[nodiscard]] std::unique_ptr<CopyRowReader> CreateTextOrCsvReader(
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz);

// Constructs a streaming `TEXT` or `CSV` `CopyRowWriter` for `columns`.
[[nodiscard]] std::unique_ptr<CopyRowWriter> CreateTextOrCsvWriter(
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz);

}  // namespace rocksql::copy
