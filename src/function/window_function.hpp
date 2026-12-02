#pragma once

// =============================================================================
// function/window_function.hpp — Built-In SQL Window Function Metadata
// =============================================================================
//
// Centralizes the 11 dedicated PostgreSQL SQL window functions plus the
// `AGGREGATE` variant (which delegates to any registered `AggregateFunction`
// over `OVER (...)`) so Parser, Binder, Logical/Physical Plan, EXPLAIN, and
// `PhysicalWindowOperator` share one authoritative definition.
// =============================================================================

#include <optional>
#include <string_view>

namespace rocksql {

// Window frame unit (`ROWS`, `RANGE`, `GROUPS`).
enum class WindowFrameMode {
  RANGE,
  ROWS,
  GROUPS
};

// Window frame boundary kind.
enum class WindowFrameBoundKind {
  UNBOUNDED_PRECEDING,
  OFFSET_PRECEDING,
  CURRENT_ROW,
  OFFSET_FOLLOWING,
  UNBOUNDED_FOLLOWING
};

// Window frame exclusion clause (`EXCLUDE NO OTHERS / CURRENT ROW / GROUP / TIES`).
enum class WindowFrameExclude {
  NO_OTHERS,
  CURRENT_ROW,
  GROUP,
  TIES
};

// Discriminator for built-in window functions (`OVER (...)`).
enum class WindowFuncKind {
  // Ranking functions (partition-level; frame clause validated but ignored):
  ROW_NUMBER,
  RANK,
  DENSE_RANK,
  NTILE,
  PERCENT_RANK,
  CUME_DIST,

  // Navigation / value functions:
  LAG,          // Partition-level offset navigation (ignores frame).
  LEAD,         // Partition-level offset navigation (ignores frame).
  FIRST_VALUE,  // Frame-sensitive (respects ROWS/RANGE/GROUPS + EXCLUDE).
  LAST_VALUE,   // Frame-sensitive (respects ROWS/RANGE/GROUPS + EXCLUDE).
  NTH_VALUE,    // Frame-sensitive (respects ROWS/RANGE/GROUPS + EXCLUDE).

  // Window aggregate delegating to `AggregateFunction` in `FunctionRegistry`.
  AGGREGATE
};

// Looks up a lowercase SQL function name among the 11 dedicated built-in
// window functions (returns `std::nullopt` for aggregates and scalars).
[[nodiscard]] constexpr std::optional<WindowFuncKind> LookupDedicatedWindowFunc(
    std::string_view lower_name) noexcept {
  if (lower_name == "row_number") return WindowFuncKind::ROW_NUMBER;
  if (lower_name == "rank") return WindowFuncKind::RANK;
  if (lower_name == "dense_rank") return WindowFuncKind::DENSE_RANK;
  if (lower_name == "ntile") return WindowFuncKind::NTILE;
  if (lower_name == "percent_rank") return WindowFuncKind::PERCENT_RANK;
  if (lower_name == "cume_dist") return WindowFuncKind::CUME_DIST;
  if (lower_name == "lag") return WindowFuncKind::LAG;
  if (lower_name == "lead") return WindowFuncKind::LEAD;
  if (lower_name == "first_value") return WindowFuncKind::FIRST_VALUE;
  if (lower_name == "last_value") return WindowFuncKind::LAST_VALUE;
  if (lower_name == "nth_value") return WindowFuncKind::NTH_VALUE;
  return std::nullopt;
}

// Returns the canonical uppercase EXPLAIN label for a dedicated window kind.
[[nodiscard]] constexpr std::string_view WindowFuncExplainName(
    WindowFuncKind kind) noexcept {
  switch (kind) {
    case WindowFuncKind::ROW_NUMBER:
      return "ROW_NUMBER";
    case WindowFuncKind::RANK:
      return "RANK";
    case WindowFuncKind::DENSE_RANK:
      return "DENSE_RANK";
    case WindowFuncKind::NTILE:
      return "NTILE";
    case WindowFuncKind::PERCENT_RANK:
      return "PERCENT_RANK";
    case WindowFuncKind::CUME_DIST:
      return "CUME_DIST";
    case WindowFuncKind::LAG:
      return "LAG";
    case WindowFuncKind::LEAD:
      return "LEAD";
    case WindowFuncKind::FIRST_VALUE:
      return "FIRST_VALUE";
    case WindowFuncKind::LAST_VALUE:
      return "LAST_VALUE";
    case WindowFuncKind::NTH_VALUE:
      return "NTH_VALUE";
    case WindowFuncKind::AGGREGATE:
      return "AGG";
  }
  return "WINDOW";
}

// Returns true iff the window function evaluates over the sliding window frame
// (as opposed to full-partition ranking / LAG / LEAD).
[[nodiscard]] constexpr bool WindowFuncUsesFrame(WindowFuncKind kind) noexcept {
  return kind == WindowFuncKind::FIRST_VALUE ||
         kind == WindowFuncKind::LAST_VALUE ||
         kind == WindowFuncKind::NTH_VALUE ||
         kind == WindowFuncKind::AGGREGATE;
}

}  // namespace rocksql
