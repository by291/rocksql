#pragma once

// =============================================================================
// common/types/composite_codec.hpp — Binary Scalar & Composite (ARRAY/STRUCT) Codec
// =============================================================================
//
// Centralizes RockSQL's compact binary cell encoding for both scalar values
// and recursively nested composite values (`ARRAY` / `STRUCT`):
//
//   Composite Cell Layout:
//     `[count: uint32 LE]`
//     `[null_bitmap: ceil(count / 8) bytes]` (bit i = 1 iff item i is NULL)
//     `[end_offsets: count * uint32 LE]`     (cumulative end offsets into payload)
//     `[payloads: contiguous raw bytes for non-NULL items]`
//
// Why This Lives in `src/common/types/`:
//   Both `storage/RowCodec` (on-disk table rows) and `execution/` runtime
//   structures (`TupleDataCollection`, `HashJoin`, `MergeJoin`, `Window`,
//   `RuntimeFilter` spill/materialization) share this exact cell encoding.
//   Hosting it in `src/common/types/` eliminates upward execution -> storage
//   header dependencies while guaranteeing byte-for-byte parity between storage
//   rows and in-memory / spilled tuple buffers.
// =============================================================================

#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

// Appends the raw binary payload of a non-NULL scalar or composite `Value`
// directly onto `out` (without an outer length prefix, as callers record
// cumulative end offsets in their enclosing directory).
void AppendCellPayload(const Value& val, std::string* out);

// Decodes a non-NULL raw binary cell payload back into a typed `Value`
// matching `type` (dispatches recursively for `ARRAY` and `STRUCT`).
[[nodiscard]] Result<Value> DecodeCellPayload(const LogicalType& type,
                                              std::string_view cell);

// Encodes a non-NULL `ARRAY` or `STRUCT` `Value` into RockSQL's self-contained
// recursive binary composite cell format (`[count:u32][null_bitmap]
// [end_offsets...][payloads...]`).
void EncodeCompositeCell(const Value& val, std::string* out);

// Decodes a binary composite cell payload produced by `EncodeCompositeCell`
// back into a typed `Value` matching `type` (`ARRAY` or `STRUCT`), validating
// max nesting depth (`LogicalType::kMaxNestingDepth`) and directory bounds.
[[nodiscard]] Result<Value> DecodeCompositeCell(const LogicalType& type,
                                                std::string_view cell);

}  // namespace rocksql
