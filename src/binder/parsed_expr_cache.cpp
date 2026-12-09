// =============================================================================
// binder/parsed_expr_cache.cpp — Thread-Safe Pre-Parsed Constraint AST Cache
// =============================================================================

#include "binder/parsed_expr_cache.hpp"

#include <utility>

#include "parser/parser.hpp"

namespace rocksql {

ParsedExprCache& ParsedExprCache::Instance() noexcept {
  static ParsedExprCache kInstance;
  return kInstance;
}

Result<std::shared_ptr<const ast::Expr>> ParsedExprCache::GetOrParseExpr(
    std::string_view expr_sql) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (const auto it = entries_.find(expr_sql); it != entries_.end()) {
      ++hits_;
      return it->second;
    }
    ++misses_;
  }

  // Parse outside `mu_` so concurrent sessions never serialize behind
  // `libpg_query` expression parsing.
  auto parsed_res = Parser::ParseExpr(expr_sql);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }

  std::shared_ptr<const ast::Expr> shared_ast = std::move(parsed_res).value();

  {
    std::lock_guard<std::mutex> lock(mu_);
    if (const auto it = entries_.find(expr_sql); it != entries_.end()) {
      return it->second;
    }
    if (entries_.size() >= kMaxEntries) {
      entries_.clear();
    }
    entries_.emplace(std::string(expr_sql), shared_ast);
  }

  return shared_ast;
}

ParsedExprCacheStats ParsedExprCache::GetStats() const {
  std::lock_guard<std::mutex> lock(mu_);
  return ParsedExprCacheStats{
      .hits = hits_,
      .misses = misses_,
      .entries = entries_.size(),
  };
}

void ParsedExprCache::ClearForTest() {
  std::lock_guard<std::mutex> lock(mu_);
  entries_.clear();
  hits_ = 0;
  misses_ = 0;
}

}  // namespace rocksql
