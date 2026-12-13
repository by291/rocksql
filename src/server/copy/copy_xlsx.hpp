#pragma once

// =============================================================================
// server/copy/copy_xlsx.hpp — Native Excel OOXML (.xlsx) Streaming COPY Codec
// =============================================================================
//
// Implements native ECMA-376 Excel `.xlsx` import and export backed by
// `libzip` (ZIP container) and `expat` (streaming SAX XML parser), strictly
// confining `<zip.h>`, `<expat.h>`, and `<zlib.h>` to `copy_xlsx.cpp`:
//   - Import (`CreateXlsxReaderFromFile` / `CreateXlsxReaderForStream`):
//       * Resolves worksheet by `SHEET` name or 1-based index (default 1) via
//         `xl/workbook.xml` + `xl/_rels/workbook.xml.rels` (with zip-slip
//         path rejection).
//       * Parses `xl/styles.xml` for built-in and custom Excel date/time
//         number formats and `workbookPr date1904` epoch selection.
//       * Parses `xl/sharedStrings.xml` (including rich text `<r><t>` runs)
//         and streams `sheetN.xml` in `64 KiB` inflate chunks via `expat`,
//         handling sparse cell coordinates (`r="AB12"`), `sharedStrings`,
//         `inlineStr`, formula string results, booleans, Excel serial dates,
//         `HEADER true/match/false`, `ON_ERROR 'ignore'`, and zip-bomb caps.
//   - Export (`CreateXlsxWriter`):
//       * Streams rows in `O(1)` memory into a temporary worksheet XML using
//         `inlineStr` + native Excel numeric/boolean/date/timestamp cells and
//         styles (`General`, `Bold Header`, `yyyy-mm-dd`, `yyyy-mm-dd
//         hh:mm:ss`), then seals a valid OOXML `.xlsx` archive via `libzip`.
// =============================================================================

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "server/copy/copy_options.hpp"

namespace rocksql::copy {

// Creates an `.xlsx` reader directly over an existing local file `xlsx_path`
// (zero staging copy; `Feed()` is a no-op and `Finish(on_row)` streams rows).
[[nodiscard]] std::unique_ptr<CopyRowReader> CreateXlsxReaderFromFile(
    std::filesystem::path xlsx_path, std::vector<CopyColumnSpec> columns,
    CopyOptions options, const TimeZoneSpec* tz, uint64_t max_xlsx_bytes);

// Creates an `.xlsx` reader for wire `STDIN` streaming: `Feed()` appends raw
// ZIP bytes into `staging_path` (enforcing `max_xlsx_bytes`), `Finish(on_row)`
// parses and streams all rows, and the destructor unlinks `staging_path`.
[[nodiscard]] std::unique_ptr<CopyRowReader> CreateXlsxReaderForStream(
    std::filesystem::path staging_path, std::vector<CopyColumnSpec> columns,
    CopyOptions options, const TimeZoneSpec* tz, uint64_t max_xlsx_bytes);

// Creates an `.xlsx` writer that streams worksheet XML into
// `worksheet_temp_path` and seals the final `.xlsx` archive at
// `output_xlsx_path` inside `Finish()` (`worksheet_temp_path` is always
// unlinked by `Finish()` and the destructor).
[[nodiscard]] std::unique_ptr<CopyRowWriter> CreateXlsxWriter(
    std::filesystem::path output_xlsx_path,
    std::filesystem::path worksheet_temp_path,
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz);

}  // namespace rocksql::copy
