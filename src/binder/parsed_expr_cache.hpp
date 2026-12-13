#pragma once

// =============================================================================
// binder/parsed_expr_cache.hpp — Thread-Safe Pre-Parsed Constraint AST Cache
// =============================================================================
//
// Caches immutable `ast::Expr` trees parsed from persisted catalog SQL strings
// (column `DEFAULT` expressions and table `CHECK` constraints) so repeated DML
// binds skip `libpg_query` `Parser::ParseExpr` calls while keeping
// `rocksql_catalog` strictly free of `parser/` or `binder/` dependencies.
//
// Concurrency & Bounded Memory:
//   - Guarded by an internal mutex (`mu_`) that is NEVER held across
//     `Parser::ParseExpr(expr_sql)` invocations.
//   - Uses transparent `std::string_view` lookup (`ankerl::unordered_dense`)
//     for zero-allocation cache hits.
//   - Hard-capped at `kMaxEntries` (`4096`) entries to bound resident memory.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include <ankerl/unordered_dense.h>

#include "common/base/status.hpp"
#include "parser/ast.hpp"

namespace rocksql {

// Cumulative hit/miss and occupancy telemetry for `ParsedExprCache`.
struct ParsedExprCacheStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  size_t entries = 0;
};

// Process-wide bounded thread-safe cache mapping `expr_sql -> shared immutable
// ast::Expr`.
class ParsedExprCache {
 public:
  static constexpr size_t kMaxEntries = 4096;

  ParsedExprCache() = default;
  ParsedExprCache(const ParsedExprCache&) = delete;
  ParsedExprCache& operator=(const ParsedExprCache&) = delete;
  ParsedExprCache(ParsedExprCache&&) = delete;
  ParsedExprCache& operator=(ParsedExprCache&&) = delete;

  // Returns the process-wide singleton cache instance.
  [[nodiscard]] static ParsedExprCache& Instance() noexcept;

  // Looks up `expr_sql` under `mu_` and returns its cached immutable AST on
  // hit. On miss, parses `expr_sql` via `Parser::ParseExpr` strictly outside
  // `mu_`, inserts the resulting shared AST, and returns it.
  [[nodiscard]] Result<std::shared_ptr<const ast::Expr>> GetOrParseExpr(
      std::string_view expr_sql);

  // Returns a consistent snapshot of cumulative hits, misses, and resident
  // entry count.
  [[nodiscard]] ParsedExprCacheStats GetStats() const;

  // Drops all cached entries and resets hit/miss counters (for deterministic
  // unit testing).
  void ClearForTest();

 private:
  struct TransparentStringHash {
    using is_transparent = void;
    using is_avalanching = void;

    [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
      return ankerl::unordered_dense::hash<std::string_view>{}(sv);
    }
  };

  struct TransparentStringEqual {
    using is_transparent = void;

    [[nodiscard]] bool operator()(std::string_view a,
                                  std::string_view b) const noexcept {
      return a == b;
    }
  };

  mutable std::mutex mu_;
  ankerl::unordered_dense::map<std::string, std::shared_ptr<const ast::Expr>,
                               TransparentStringHash, TransparentStringEqual>
      entries_;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
};

}  // namespace rocksql
