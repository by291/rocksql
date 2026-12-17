#pragma once

// =============================================================================
// catalog/table_row_codec.hpp — Schema-Evolution-Aware Table Row Decode Helpers
// =============================================================================
//
// Provides the single shared entry point for all `cf_data` raw-row readers
// across the engine (`SeqScan`, `IndexScan`, `MultiIndexScan`, `LockRows`/EPQ,
// `Insert` ON CONFLICT, `FkEnforcer`, `CreateIndexInTxn` backfill,
// `StatsAnalyzer`, and `AlterTableExecutor`).
//
// Fast Path:
//   When the 2-byte `RowCodec` header `row_version == table.schema_version`
//   (true for all freshly written rows and all tables without O(1) `ADD/DROP
//   COLUMN` history), `RowCodec::*WithEvolution` immediately delegates to the
//   zero-overhead direct decoder with zero layout lookups or allocations.
//
// Evolved Path:
//   When `row_version != table.schema_version`, resolves the historical
//   `RowVersionLayout` in O(log V) via `table.FindEvolutionLayout(row_version)`,
//   skipping dropped columns in O(1) and materializing frozen
//   `ColumnDef::missing_default_value`s for newly added columns.
// =============================================================================

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"

namespace rocksql {

// Decodes the projected column subset `projected_col_indices` from a raw
// `cf_data` live row belonging to `table`, transparently handling both
// current-version rows, historical schema-evolution rows, and TOAST-encoded
// cells (`INLINE_COMPRESSED` and `EXTERNAL_POINTER`).
[[nodiscard]] inline Result<std::vector<Value>> DecodeTableRow(
    const TableCatalogEntry& table, std::string_view raw_val,
    std::span<const LogicalType> full_schema,
    std::span<const uint32_t> projected_col_indices,
    const ToastResolver* toast_resolver = nullptr) {
  std::vector<Value> result;
  result.reserve(projected_col_indices.size());

  const Status st = RowCodec::ForEachProjectedCellWithEvolutionEx(
      raw_val, table.schema_version, full_schema,
      [&table](uint16_t row_ver) noexcept -> const RowVersionLayout* {
        return table.FindEvolutionLayout(row_ver);
      },
      projected_col_indices,
      [&result, toast_resolver](size_t /*out_c*/, const LogicalType& col_type,
                                bool is_null, std::string_view cell,
                                bool is_toasted) -> Status {
        if (is_null) {
          result.push_back(Value::Null(col_type));
          return Status::Ok();
        }
        auto decoded =
            is_toasted
                ? ToastCodec::DecodeToastedCellValue(col_type, cell,
                                                     toast_resolver)
                : RowCodec::DecodeCellValue(col_type, cell);
        if (!decoded.ok()) {
          return decoded.status();
        }
        result.push_back(std::move(decoded).value());
        return Status::Ok();
      },
      [&result](size_t /*out_c*/, const Value& default_val) -> Status {
        result.push_back(default_val);
        return Status::Ok();
      });

  if (!st.ok()) {
    return st;
  }
  return result;
}

// Convenience overload that builds `full_schema` and projects `projected_col_indices`
// directly from `table.columns` (for point-lookup / cold-path callers that do
// not already cache a `full_schema` vector).
[[nodiscard]] inline Result<std::vector<Value>> DecodeTableRow(
    const TableCatalogEntry& table, std::string_view raw_val,
    std::span<const uint32_t> projected_col_indices,
    const ToastResolver* toast_resolver = nullptr) {
  constexpr size_t kStackCap = 32;
  LogicalType stack_types[kStackCap];
  std::vector<LogicalType> heap_types;
  std::span<const LogicalType> full_schema;

  if (table.columns.size() <= kStackCap) {
    for (size_t i = 0; i < table.columns.size(); ++i) {
      stack_types[i] = table.columns[i].type;
    }
    full_schema =
        std::span<const LogicalType>(stack_types, table.columns.size());
  } else {
    heap_types.reserve(table.columns.size());
    for (const ColumnDef& col : table.columns) {
      heap_types.push_back(col.type);
    }
    full_schema = heap_types;
  }

  return DecodeTableRow(table, raw_val, full_schema, projected_col_indices,
                        toast_resolver);
}

// Convenience overload decoding ALL columns `0 .. table.columns.size() - 1`
// (including hidden `_rowid` if present) of a raw `cf_data` row.
[[nodiscard]] inline Result<std::vector<Value>> DecodeFullTableRow(
    const TableCatalogEntry& table, std::string_view raw_val,
    const ToastResolver* toast_resolver = nullptr) {
  constexpr size_t kStackCap = 32;
  LogicalType stack_types[kStackCap];
  uint32_t stack_indices[kStackCap];
  std::vector<LogicalType> heap_types;
  std::vector<uint32_t> heap_indices;
  std::span<const LogicalType> full_schema;
  std::span<const uint32_t> all_indices;

  const size_t n = table.columns.size();
  if (n <= kStackCap) {
    for (size_t i = 0; i < n; ++i) {
      stack_types[i] = table.columns[i].type;
      stack_indices[i] = static_cast<uint32_t>(i);
    }
    full_schema = std::span<const LogicalType>(stack_types, n);
    all_indices = std::span<const uint32_t>(stack_indices, n);
  } else {
    heap_types.reserve(n);
    heap_indices.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      heap_types.push_back(table.columns[i].type);
      heap_indices.push_back(static_cast<uint32_t>(i));
    }
    full_schema = heap_types;
    all_indices = heap_indices;
  }

  return DecodeTableRow(table, raw_val, full_schema, all_indices,
                        toast_resolver);
}

// Extended zero-allocation streaming cell decoder exposing each cell's
// `is_toasted` bit for batched `MultiGet` detoasting on scan hot paths.
template <typename OnCellFn, typename OnDefaultFn>
[[nodiscard]] inline Status ForEachTableRowCellEx(
    const TableCatalogEntry& table, std::string_view raw_val,
    std::span<const LogicalType> full_schema,
    std::span<const uint32_t> projected_col_indices, OnCellFn&& on_cell,
    OnDefaultFn&& on_default) {
  return RowCodec::ForEachProjectedCellWithEvolutionEx(
      raw_val, table.schema_version, full_schema,
      [&table](uint16_t row_ver) noexcept -> const RowVersionLayout* {
        return table.FindEvolutionLayout(row_ver);
      },
      projected_col_indices, std::forward<OnCellFn>(on_cell),
      std::forward<OnDefaultFn>(on_default));
}

// Zero-allocation streaming cell decoder over a raw `cf_data` row belonging to
// `table` (non-TOAST-aware legacy callback signature).
template <typename OnCellFn, typename OnDefaultFn>
[[nodiscard]] inline Status ForEachTableRowCell(
    const TableCatalogEntry& table, std::string_view raw_val,
    std::span<const LogicalType> full_schema,
    std::span<const uint32_t> projected_col_indices, OnCellFn&& on_cell,
    OnDefaultFn&& on_default) {
  return RowCodec::ForEachProjectedCellWithEvolution(
      raw_val, table.schema_version, full_schema,
      [&table](uint16_t row_ver) noexcept -> const RowVersionLayout* {
        return table.FindEvolutionLayout(row_ver);
      },
      projected_col_indices, std::forward<OnCellFn>(on_cell),
      std::forward<OnDefaultFn>(on_default));
}

}  // namespace rocksql
