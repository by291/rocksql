#pragma once

// =============================================================================
// server/copy/copy_jsonl.hpp — Streaming JSONL / NDJSON COPY Codec
// =============================================================================
//
// Implements streaming line-delimited JSON (`FORMAT jsonl` / `FORMAT ndjson`)
// import and export by reusing RockSQL's existing `simdjson`-backed
// `common/types/jsonb_utils.hpp` (keeping `<simdjson.h>` strictly confined to
// `common/types/jsonb_codec.cpp`).
//
// Import maps each JSON object's keys to target columns (omitted keys mark
// `use_default[i] = true` so table `DEFAULT`/`IDENTITY` expressions fire),
// preserves exact `NUMERIC` precision via `JsonbNumber::raw`, and supports
// native JSON arrays for `VECTOR` and `ARRAY` columns.
//
// Export emits one compact RFC 8259 JSON object per line in exact projection
// column order.
// =============================================================================

#include <memory>
#include <vector>

#include "server/copy/copy_options.hpp"

namespace rocksql::copy {

[[nodiscard]] std::unique_ptr<CopyRowReader> CreateJsonlReader(
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz);

[[nodiscard]] std::unique_ptr<CopyRowWriter> CreateJsonlWriter(
    std::vector<CopyColumnSpec> columns, CopyOptions options,
    const TimeZoneSpec* tz);

}  // namespace rocksql::copy
