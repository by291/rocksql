// =============================================================================
// function/builtins/fulltext.cpp — Built-In BM25 Full-Text & Hybrid RRF Ops
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluation for
// RockSQL's modern BM25/BM25F full-text search and Hybrid RAG fusion builtins:
//   - Full-text matching & scoring:
//       * `bm25_match(c1 [, c2 ... c8], query) -> boolean`   (operator `@@@`)
//       * `__bm25_match_tok(c1 [, ...], query, tok_id) -> boolean` (internal)
//       * `bm25_score(c1 [, c2 ... c8], query) -> float8`
//       * `__bm25_score_tok(c1 [, ...], query, tok_id) -> float8` (internal)
//       * `bm25_snippet(text, query [, max_chars [, pre, post [, tok]]]) -> text`
//   - Hybrid Reciprocal Rank Fusion (Vector + BM25):
//       * `rrf_score(rank1, rank2 [, k := 60]) -> float8`
//       * `rrf_score_weighted(rank1, w1, rank2, w2 [, k := 60]) -> float8`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/text_query.hpp"
#include "common/types/text_tokenizer.hpp"
#include "common/types/trigram_query.hpp"
#include "common/types/type.hpp"
#include "common/vector/vector.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::function_detail {
namespace {

// -----------------------------------------------------------------------------
// Argument Hints & Signature Resolvers
// -----------------------------------------------------------------------------

LogicalType HintBm25MatchTok(size_t arg_idx, size_t total_args,
                             const std::vector<BoundArgInfo>& /*bound_so_far*/,
                             const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx + 1u == total_args) ? LogicalType{TypeId::INT4}
                                      : LogicalType{TypeId::TEXT};
}

LogicalType HintBm25Snippet(size_t arg_idx, size_t /*total_args*/,
                            const std::vector<BoundArgInfo>& /*bound_so_far*/,
                            const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 2u) ? LogicalType{TypeId::INT4}
                         : LogicalType{TypeId::TEXT};
}

LogicalType HintRrfScore(size_t arg_idx, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound_so_far*/,
                         const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx < 2u) ? LogicalType{TypeId::INT8}
                        : LogicalType{TypeId::FLOAT8};
}

LogicalType HintRrfScoreWeighted(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& /*bound_so_far*/,
    const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 0u || arg_idx == 2u) ? LogicalType{TypeId::INT8}
                                          : LogicalType{TypeId::FLOAT8};
}

[[nodiscard]] Result<BoundArgAction> CheckTextArg(std::string_view func_name,
                                                  const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::TEXT) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::Cast(LogicalType{TypeId::TEXT});
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} expects text argument, got {}", func_name,
                        arg.type.Name());
}

[[nodiscard]] Result<BoundArgAction> CheckRankInt8Arg(
    std::string_view func_name, const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::INT8) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::INT4 || arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::Cast(LogicalType{TypeId::INT8});
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} expects integer rank, got {}", func_name,
                        arg.type.Name());
}

[[nodiscard]] Result<BoundArgAction> CheckFloat8NumericArg(
    std::string_view func_name, const BoundArgInfo& arg) {
  if (arg.type.id == TypeId::FLOAT8) {
    return BoundArgAction::Keep();
  }
  if (arg.type.id == TypeId::INT4 || arg.type.id == TypeId::INT8 ||
      arg.type.id == TypeId::NUMERIC || arg.type.id == TypeId::SQL_NULL) {
    return BoundArgAction::Cast(LogicalType{TypeId::FLOAT8});
  }
  return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                        "function {} expects numeric argument, got {}",
                        func_name, arg.type.Name());
}

template <TypeId ReturnId>
Result<FunctionBindResult> ResolveVariadicBm25Text(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 2u || input.args.size() > 9u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 to 9 arguments, got {}",
                          input.func_name, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (const BoundArgInfo& arg : input.args) {
    auto act = CheckTextArg(input.func_name, arg);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{ReturnId},
      .arg_actions = std::move(actions),
  };
}

template <TypeId ReturnId>
Result<FunctionBindResult> ResolveBm25WithTok(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() < 3u || input.args.size() > 10u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 3 to 10 arguments, got {}",
                          input.func_name, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (size_t i = 0; i + 1u < input.args.size(); ++i) {
    auto act = CheckTextArg(input.func_name, input.args[i]);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act.value()));
  }

  const BoundArgInfo& tok_arg = input.args.back();
  if (tok_arg.type.id == TypeId::INT4) {
    actions.push_back(BoundArgAction::Keep());
  } else if (tok_arg.type.id == TypeId::INT8 ||
             tok_arg.type.id == TypeId::SQL_NULL) {
    actions.push_back(BoundArgAction::Cast(LogicalType{TypeId::INT4}));
  } else {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects int4 tokenizer id, got {}",
                          input.func_name, tok_arg.type.Name());
  }

  return FunctionBindResult{
      .return_type = LogicalType{ReturnId},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveBm25Snippet(const ScalarFunction& /*self*/,
                                              const FunctionBindInput& input) {
  if (input.args.size() < 2u || input.args.size() > 6u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 to 6 arguments, got {}",
                          input.func_name, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (size_t i = 0; i < 2u; ++i) {
    auto act = CheckTextArg(input.func_name, input.args[i]);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act.value()));
  }

  if (input.args.size() >= 3u) {
    const BoundArgInfo& mc = input.args[2];
    if (mc.type.id == TypeId::INT4) {
      actions.push_back(BoundArgAction::Keep());
    } else if (mc.type.id == TypeId::INT8 || mc.type.id == TypeId::SQL_NULL) {
      actions.push_back(BoundArgAction::Cast(LogicalType{TypeId::INT4}));
    } else {
      return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                            "function {} expects integer max_chars, got {}",
                            input.func_name, mc.type.Name());
    }
  }

  for (size_t i = 3u; i < input.args.size(); ++i) {
    auto act = CheckTextArg(input.func_name, input.args[i]);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveRrfScore(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.size() < 2u || input.args.size() > 3u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 or 3 arguments, got {}",
                          input.func_name, input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (size_t i = 0; i < 2u; ++i) {
    auto act = CheckRankInt8Arg(input.func_name, input.args[i]);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act.value()));
  }
  if (input.args.size() == 3u) {
    auto act = CheckFloat8NumericArg(input.func_name, input.args[2]);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::FLOAT8},
      .arg_actions = std::move(actions),
  };
}

Result<FunctionBindResult> ResolveRrfScoreWeighted(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 4u || input.args.size() > 5u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 4 or 5 arguments, got {}",
                          input.func_name, input.args.size());
  }

  auto r1 = CheckRankInt8Arg(input.func_name, input.args[0]);
  if (!r1.ok()) {
    return r1.status();
  }
  auto w1 = CheckFloat8NumericArg(input.func_name, input.args[1]);
  if (!w1.ok()) {
    return w1.status();
  }
  auto r2 = CheckRankInt8Arg(input.func_name, input.args[2]);
  if (!r2.ok()) {
    return r2.status();
  }
  auto w2 = CheckFloat8NumericArg(input.func_name, input.args[3]);
  if (!w2.ok()) {
    return w2.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(std::move(r1.value()));
  actions.push_back(std::move(w1.value()));
  actions.push_back(std::move(r2.value()));
  actions.push_back(std::move(w2.value()));

  if (input.args.size() == 5u) {
    auto k = CheckFloat8NumericArg(input.func_name, input.args[4]);
    if (!k.ok()) {
      return k.status();
    }
    actions.push_back(std::move(k.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::FLOAT8},
      .arg_actions = std::move(actions),
  };
}

// -----------------------------------------------------------------------------
// Vectorized Chunk & Row Evaluators
// -----------------------------------------------------------------------------

[[nodiscard]] TextTokenizerKind DecodeTokenizerId(int32_t raw) noexcept {
  switch (raw) {
    case 1:
      return TextTokenizerKind::ENGLISH;
    case 2:
      return TextTokenizerKind::SIMPLE;
    case 3:
      return TextTokenizerKind::JIEBA;
    default:
      return TextTokenizerKind::STANDARD;
  }
}

Status EvalBm25MatchChunk(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, bool all_const,
                          size_t count, Vector* out,
                          const FunctionContext* /*ctx*/, bool has_tok_arg) {
  const size_t n_args = arg_vecs.size();
  const size_t query_arg_idx = has_tok_arg ? (n_args - 2u) : (n_args - 1u);
  const size_t field_count = query_arg_idx;

  // Fast-path: parse constant query string once per chunk.
  const bool const_query =
      (arg_vecs[query_arg_idx].vector_type() == VectorType::CONSTANT) &&
      (!has_tok_arg || arg_vecs.back().vector_type() == VectorType::CONSTANT);
  std::optional<text_query::ParsedBm25Query> cached_query;
  TextTokenizerKind cached_tok = TextTokenizerKind::STANDARD;
  bool cached_query_null = false;

  if (const_query) {
    if (arg_vecs[query_arg_idx].IsNull(0)) {
      cached_query_null = true;
    } else {
      if (has_tok_arg && !arg_vecs.back().IsNull(0)) {
        cached_tok = DecodeTokenizerId(arg_vecs.back().GetInt4(0));
      }
      cached_query = text_query::ParseBm25Query(
          arg_vecs[query_arg_idx].GetText(0), cached_tok);
    }
  }

  std::vector<std::optional<std::string_view>> fields(field_count);

  auto eval_one = [&](size_t in_idx, Vector* dst, size_t out_idx) {
    if (const_query) {
      if (cached_query_null) {
        dst->SetNull(out_idx);
        return;
      }
      if (!cached_query->has_positive_clause) {
        dst->SetBool(out_idx, false);
        return;
      }
      for (size_t f = 0; f < field_count; ++f) {
        if (arg_vecs[f].IsNull(in_idx)) {
          fields[f] = std::nullopt;
        } else {
          fields[f] = arg_vecs[f].GetText(in_idx);
        }
      }
      const auto doc =
          text_query::TokenizeDocumentFields(fields, {}, cached_tok);
      dst->SetBool(out_idx, text_query::MatchesBm25Query(doc, *cached_query));
      return;
    }

    if (arg_vecs[query_arg_idx].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return;
    }
    const TextTokenizerKind tok =
        (has_tok_arg && !arg_vecs.back().IsNull(in_idx))
            ? DecodeTokenizerId(arg_vecs.back().GetInt4(in_idx))
            : TextTokenizerKind::STANDARD;
    const auto parsed = text_query::ParseBm25Query(
        arg_vecs[query_arg_idx].GetText(in_idx), tok);
    if (!parsed.has_positive_clause) {
      dst->SetBool(out_idx, false);
      return;
    }
    for (size_t f = 0; f < field_count; ++f) {
      if (arg_vecs[f].IsNull(in_idx)) {
        fields[f] = std::nullopt;
      } else {
        fields[f] = arg_vecs[f].GetText(in_idx);
      }
    }
    const auto doc = text_query::TokenizeDocumentFields(fields, {}, tok);
    dst->SetBool(out_idx, text_query::MatchesBm25Query(doc, parsed));
  };

  if (all_const) {
    Vector tmp(out->type(), 1);
    eval_one(0, &tmp, 0);
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    eval_one(i, out, i);
  }
  return Status::Ok();
}

Status EvalBm25Match(const LogicalType& return_type,
                     const std::vector<Vector>& arg_vecs, bool all_const,
                     size_t count, Vector* out, const FunctionContext* ctx) {
  return EvalBm25MatchChunk(return_type, arg_vecs, all_const, count, out, ctx,
                            /*has_tok_arg=*/false);
}

Status EvalBm25MatchTok(const LogicalType& return_type,
                        const std::vector<Vector>& arg_vecs, bool all_const,
                        size_t count, Vector* out, const FunctionContext* ctx) {
  return EvalBm25MatchChunk(return_type, arg_vecs, all_const, count, out, ctx,
                            /*has_tok_arg=*/true);
}

Status EvalBm25ScoreChunk(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, bool all_const,
                          size_t count, Vector* out,
                          const FunctionContext* /*ctx*/, bool has_tok_arg) {
  const size_t n_args = arg_vecs.size();
  const size_t query_arg_idx = has_tok_arg ? (n_args - 2u) : (n_args - 1u);
  const size_t field_count = query_arg_idx;
  const bool const_query =
      (arg_vecs[query_arg_idx].vector_type() == VectorType::CONSTANT) &&
      (!has_tok_arg || arg_vecs.back().vector_type() == VectorType::CONSTANT);

  std::optional<text_query::ParsedBm25Query> cached_query;
  TextTokenizerKind cached_tok = TextTokenizerKind::STANDARD;
  bool cached_query_null = false;
  if (const_query) {
    if (arg_vecs[query_arg_idx].IsNull(0)) {
      cached_query_null = true;
    } else {
      if (has_tok_arg && !arg_vecs.back().IsNull(0)) {
        cached_tok = DecodeTokenizerId(arg_vecs.back().GetInt4(0));
      }
      cached_query = text_query::ParseBm25Query(
          arg_vecs[query_arg_idx].GetText(0), cached_tok);
    }
  }

  std::vector<std::optional<std::string_view>> fields(field_count);

  auto eval_one = [&](size_t in_idx, Vector* dst, size_t out_idx) {
    if (const_query) {
      if (cached_query_null) {
        dst->SetNull(out_idx);
        return;
      }
      if (!cached_query->has_positive_clause) {
        dst->SetFloat8(out_idx, 0.0);
        return;
      }
      for (size_t f = 0; f < field_count; ++f) {
        fields[f] =
            arg_vecs[f].IsNull(in_idx)
                ? std::nullopt
                : std::optional<std::string_view>(arg_vecs[f].GetText(in_idx));
      }
      const auto doc =
          text_query::TokenizeDocumentFields(fields, {}, cached_tok);
      dst->SetFloat8(out_idx,
                     text_query::ScoreSingleDocBm25(doc, *cached_query));
      return;
    }

    if (arg_vecs[query_arg_idx].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return;
    }
    const TextTokenizerKind tok =
        (has_tok_arg && !arg_vecs.back().IsNull(in_idx))
            ? DecodeTokenizerId(arg_vecs.back().GetInt4(in_idx))
            : TextTokenizerKind::STANDARD;
    const auto parsed = text_query::ParseBm25Query(
        arg_vecs[query_arg_idx].GetText(in_idx), tok);
    if (!parsed.has_positive_clause) {
      dst->SetFloat8(out_idx, 0.0);
      return;
    }
    for (size_t f = 0; f < field_count; ++f) {
      fields[f] =
          arg_vecs[f].IsNull(in_idx)
              ? std::nullopt
              : std::optional<std::string_view>(arg_vecs[f].GetText(in_idx));
    }
    const auto doc = text_query::TokenizeDocumentFields(fields, {}, tok);
    dst->SetFloat8(out_idx, text_query::ScoreSingleDocBm25(doc, parsed));
  };

  if (all_const) {
    Vector tmp(out->type(), 1);
    eval_one(0, &tmp, 0);
    out->SetConstant(tmp.GetValue(0));
    return Status::Ok();
  }

  out->Reset(count);
  for (size_t i = 0; i < count; ++i) {
    eval_one(i, out, i);
  }
  return Status::Ok();
}

Status EvalBm25Score(const LogicalType& return_type,
                     const std::vector<Vector>& arg_vecs, bool all_const,
                     size_t count, Vector* out, const FunctionContext* ctx) {
  return EvalBm25ScoreChunk(return_type, arg_vecs, all_const, count, out, ctx,
                            /*has_tok_arg=*/false);
}

Status EvalBm25ScoreTok(const LogicalType& return_type,
                        const std::vector<Vector>& arg_vecs, bool all_const,
                        size_t count, Vector* out, const FunctionContext* ctx) {
  return EvalBm25ScoreChunk(return_type, arg_vecs, all_const, count, out, ctx,
                            /*has_tok_arg=*/true);
}

Status EvalBm25SnippetRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  size_t max_chars = 160;
  if (arg_vecs.size() >= 3u) {
    if (arg_vecs[2].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    const int32_t mc = arg_vecs[2].GetInt4(in_idx);
    if (mc <= 0) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "bm25_snippet max_chars must be positive (got {})",
                            mc);
    }
    max_chars = static_cast<size_t>(mc);
  }

  std::string_view pre_tag = "<b>";
  std::string_view post_tag = "</b>";
  if (arg_vecs.size() >= 4u) {
    if (arg_vecs[3].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    pre_tag = arg_vecs[3].GetText(in_idx);
  }
  if (arg_vecs.size() >= 5u) {
    if (arg_vecs[4].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    post_tag = arg_vecs[4].GetText(in_idx);
  }

  TextTokenizerKind tok = TextTokenizerKind::STANDARD;
  if (arg_vecs.size() >= 6u) {
    if (arg_vecs[5].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    const std::string_view raw_tok = arg_vecs[5].GetText(in_idx);
    if (!ParseTextTokenizerKind(raw_tok, &tok)) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "invalid bm25_snippet tokenizer \"{}\" "
                            "(expected standard, english, simple, or jieba)",
                            raw_tok);
    }
  }

  const auto parsed =
      text_query::ParseBm25Query(arg_vecs[1].GetText(in_idx), tok);
  const std::string snippet = text_query::ExtractBm25Snippet(
      arg_vecs[0].GetText(in_idx), parsed, tok, max_chars, pre_tag, post_tag);
  dst->SetText(out_idx, snippet);
  return Status::Ok();
}

Status EvalRrfScoreRow(const LogicalType& /*return_type*/,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
  double k = 60.0;
  if (arg_vecs.size() == 3u) {
    if (arg_vecs[2].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    k = arg_vecs[2].GetFloat8(in_idx);
    if (!std::isfinite(k) || !(k > 0.0)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "rrf_score smoothing constant k must be > 0");
    }
  }

  double score = 0.0;
  if (!arg_vecs[0].IsNull(in_idx)) {
    const int64_t r1 = arg_vecs[0].GetInt8(in_idx);
    if (r1 < 1) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "rrf_score rank must be >= 1 (got {})", r1);
    }
    score += 1.0 / (k + static_cast<double>(r1));
  }
  if (!arg_vecs[1].IsNull(in_idx)) {
    const int64_t r2 = arg_vecs[1].GetInt8(in_idx);
    if (r2 < 1) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "rrf_score rank must be >= 1 (got {})", r2);
    }
    score += 1.0 / (k + static_cast<double>(r2));
  }

  dst->SetFloat8(out_idx, score);
  return Status::Ok();
}

Status EvalRrfScoreWeightedRow(const LogicalType& /*return_type*/,
                               const std::vector<Vector>& arg_vecs,
                               size_t in_idx, Vector* dst, size_t out_idx,
                               const FunctionContext* /*ctx*/) {
  if (arg_vecs[1].IsNull(in_idx) || arg_vecs[3].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const double w1 = arg_vecs[1].GetFloat8(in_idx);
  const double w2 = arg_vecs[3].GetFloat8(in_idx);
  if (!std::isfinite(w1) || w1 < 0.0 || !std::isfinite(w2) || w2 < 0.0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "rrf_score_weighted weights must be finite and >= 0");
  }

  double k = 60.0;
  if (arg_vecs.size() == 5u) {
    if (arg_vecs[4].IsNull(in_idx)) {
      dst->SetNull(out_idx);
      return Status::Ok();
    }
    k = arg_vecs[4].GetFloat8(in_idx);
    if (!std::isfinite(k) || !(k > 0.0)) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "rrf_score_weighted smoothing constant k must be > 0");
    }
  }

  double score = 0.0;
  if (!arg_vecs[0].IsNull(in_idx)) {
    const int64_t r1 = arg_vecs[0].GetInt8(in_idx);
    if (r1 < 1) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "rrf_score_weighted rank must be >= 1 (got {})",
                            r1);
    }
    score += w1 / (k + static_cast<double>(r1));
  }
  if (!arg_vecs[2].IsNull(in_idx)) {
    const int64_t r2 = arg_vecs[2].GetInt8(in_idx);
    if (r2 < 1) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "rrf_score_weighted rank must be >= 1 (got {})",
                            r2);
    }
    score += w2 / (k + static_cast<double>(r2));
  }

  dst->SetFloat8(out_idx, score);
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Trigram Similarity & Introspection (`similarity`, `show_trgm`)
// -----------------------------------------------------------------------------

Result<FunctionBindResult> ResolveSimilarity(const ScalarFunction& /*self*/,
                                             const FunctionBindInput& input) {
  if (input.args.size() != 2u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function similarity expects 2 arguments, got {}",
                          input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(2u);
  for (const BoundArgInfo& arg : input.args) {
    auto act = CheckTextArg("similarity", arg);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act).value());
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::FLOAT8},
      .arg_actions = std::move(actions),
  };
}

Status EvalSimilarityRow(const LogicalType& /*return_type*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const double sim = trigram_query::ComputeTrigramSimilarity(
      arg_vecs[0].GetText(in_idx), arg_vecs[1].GetText(in_idx));
  dst->SetFloat8(out_idx, sim);
  return Status::Ok();
}

Result<FunctionBindResult> ResolveShowTrgm(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.size() != 1u) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function show_trgm expects 1 argument, got {}",
                          input.args.size());
  }

  auto act = CheckTextArg("show_trgm", input.args[0]);
  if (!act.ok()) {
    return act.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType::Array(LogicalType{TypeId::TEXT}),
      .arg_actions = {std::move(act).value()},
  };
}

Status EvalShowTrgmRow(const LogicalType& return_type,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::vector<std::string> tagged =
      trigram_query::ExtractCanonicalTrigrams(arg_vecs[0].GetText(in_idx));
  std::vector<std::string> formatted;
  formatted.reserve(tagged.size());
  for (const std::string& g : tagged) {
    formatted.push_back(trigram_query::FormatTrigramForShow(g));
  }
  std::sort(formatted.begin(), formatted.end());
  formatted.erase(std::unique(formatted.begin(), formatted.end()),
                  formatted.end());

  std::vector<Value> elems;
  elems.reserve(formatted.size());
  for (std::string& s : formatted) {
    elems.push_back(Value::MakeText(std::move(s)));
  }

  dst->SetValue(out_idx, Value::MakeArray(return_type, std::move(elems)));
  return Status::Ok();
}

}  // namespace

void RegisterFullTextBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "bm25_match",
      .explain_name = "bm25_match",
      .aliases = {},
      .min_args = 2,
      .max_args = 9,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveVariadicBm25Text<TypeId::BOOLEAN>,
      .eval = &EvalBm25Match,
      .is_strict = false,
  });

  // Internal tokenizer-bound matcher emitted by the physical optimizer on
  // fallback (`SeqScan` / `B-Tree + Filter` / `Projection`) paths so
  // `'english'` / `'simple'` / `'jieba'` BM25 indexes maintain 100% plan
  // invariance across all plans.
  registry.RegisterScalar(ScalarFunction{
      .name = "__bm25_match_tok",
      .explain_name = "bm25_match",
      .aliases = {},
      .min_args = 3,
      .max_args = 10,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintBm25MatchTok,
      .resolve = &ResolveBm25WithTok<TypeId::BOOLEAN>,
      .eval = &EvalBm25MatchTok,
      .is_internal = true,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "bm25_score",
      .explain_name = "bm25_score",
      .aliases = {},
      .min_args = 2,
      .max_args = 9,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveVariadicBm25Text<TypeId::FLOAT8>,
      .eval = &EvalBm25Score,
      .is_strict = false,
  });

  // Internal tokenizer-bound scorer mirroring `__bm25_match_tok` so fallback
  // `WHERE bm25_score(...)`, `ORDER BY bm25_score(...)`, and `SELECT`
  // projections use the matching non-`STANDARD` BM25 index tokenizer.
  registry.RegisterScalar(ScalarFunction{
      .name = "__bm25_score_tok",
      .explain_name = "bm25_score",
      .aliases = {},
      .min_args = 3,
      .max_args = 10,
      .volatility = FunctionVolatility::STABLE,
      .arg_hint = &HintBm25MatchTok,
      .resolve = &ResolveBm25WithTok<TypeId::FLOAT8>,
      .eval = &EvalBm25ScoreTok,
      .is_internal = true,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "bm25_snippet",
      .explain_name = "bm25_snippet",
      .aliases = {},
      .min_args = 2,
      .max_args = 6,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintBm25Snippet,
      .resolve = &ResolveBm25Snippet,
      .eval = &RunScalarRowLoop<&EvalBm25SnippetRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rrf_score",
      .explain_name = "rrf_score",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintRrfScore,
      .resolve = &ResolveRrfScore,
      .eval = &RunScalarRowLoop<&EvalRrfScoreRow>,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "rrf_score_weighted",
      .explain_name = "rrf_score_weighted",
      .aliases = {},
      .min_args = 4,
      .max_args = 5,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintRrfScoreWeighted,
      .resolve = &ResolveRrfScoreWeighted,
      .eval = &RunScalarRowLoop<&EvalRrfScoreWeightedRow>,
      .is_strict = false,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "similarity",
      .explain_name = "similarity",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveSimilarity,
      .eval = &RunScalarRowLoop<&EvalSimilarityRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "show_trgm",
      .explain_name = "show_trgm",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveShowTrgm,
      .eval = &RunScalarRowLoop<&EvalShowTrgmRow>,
      .is_strict = true,
  });
}

}  // namespace rocksql::function_detail
