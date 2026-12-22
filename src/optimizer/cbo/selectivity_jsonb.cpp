// =============================================================================
// optimizer/cbo/selectivity_jsonb.cpp — JSONB Structural Selectivity Estimator
// =============================================================================
//
// Estimates filter selectivity for JSONB GIN-eligible operators (`@>`, `<@`,
// `?`, `?|`, `?&`) and unindexed JSONB path equality predicates (`doc->>'k' =
// 'v'`, `doc['a']['b'] = '"v"'`) using compact `ColumnStats::jsonb_stats`
// collected off-snapshot by `ANALYZE`.
// =============================================================================

#include "optimizer/cbo/selectivity_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/jsonb_gin.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/sql_json_convert.hpp"
#include "common/types/timezone.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::optimizer_detail {
namespace {

// Resolves a constant, sample-bound `$1` parameter, or unfolded
// `__make_array(const, ...)` call (for `?| ARRAY[...]` / `?& ARRAY[...]`) to a
// concrete `Value`. Works identically on `BoundExpr` and `PhysicalExpr`.
template <typename ExprT>
std::optional<Value> ResolveJsonbRhsValueT(
    const ExprT* expr, const std::vector<Value>* sample_params) {
  if (expr == nullptr) {
    return std::nullopt;
  }
  if (auto v = ResolveConstantOrSampleParam(expr, sample_params);
      v.has_value()) {
    return v;
  }

  using ET = ExprTraits<ExprT>;
  if (expr->kind == ET::Kind::SCALAR_FUNC &&
      expr->return_type.id == TypeId::ARRAY &&
      expr->return_type.ArrayElemType().id == TypeId::TEXT) {
    const auto& fn = static_cast<const typename ET::ScalarFunc&>(*expr);
    if (fn.func != nullptr && fn.func->name == "__make_array") {
      std::vector<Value> elems;
      elems.reserve(fn.args.size());
      for (const auto& arg : fn.args) {
        auto ev = ResolveConstantOrSampleParam(arg.get(), sample_params);
        if (!ev.has_value()) {
          return std::nullopt;
        }
        elems.push_back(std::move(*ev));
      }
      return Value::MakeArray(expr->return_type, std::move(elems));
    }
  }
  return std::nullopt;
}

[[nodiscard]] double LookupJsonbTopKeyFreq(const JsonbColumnStats& js,
                                           std::string_view key) noexcept {
  const auto it = std::lower_bound(
      js.top_keys.begin(), js.top_keys.end(), key,
      [](const JsonbKeyFreq& e, std::string_view k) { return e.key < k; });
  if (it != js.top_keys.end() && it->key == key) {
    return std::clamp(it->freq, 1e-6, 1.0);
  }
  return std::clamp(js.default_unseen_key_freq, 1e-6, 1.0);
}

[[nodiscard]] std::optional<double> FindJsonbPathHashFreq(
    const JsonbColumnStats& js, uint64_t hash) noexcept {
  const auto it = std::lower_bound(
      js.top_path_vals.begin(), js.top_path_vals.end(), hash,
      [](const JsonbPathValFreq& e, uint64_t h) { return e.path_hash < h; });
  if (it != js.top_path_vals.end() && it->path_hash == hash) {
    return std::clamp(it->freq, 1e-6, 1.0);
  }
  return std::nullopt;
}

// Combines correlated JSONB leaf/key probabilities with exponential backoff:
// `f_0 * f_1^(1/2) * f_2^(1/4) * ...` after sorting `f_0 <= f_1 <= ...`.
[[nodiscard]] double CombineWithExponentialBackoff(
    std::vector<double>* freqs) noexcept {
  if (freqs->empty()) {
    return 1.0;
  }
  std::sort(freqs->begin(), freqs->end());
  double result = 1.0;
  double exponent = 1.0;
  for (double f : *freqs) {
    result *= std::pow(std::clamp(f, 1e-6, 1.0), exponent);
    exponent *= 0.5;
  }
  return std::clamp(result, 1e-6, 1.0);
}

// Estimates selectivity for JSONB GIN-eligible operators (`@>`, `<@`, `?`,
// `?|`, `?&`) using `ColumnStats::jsonb_stats` when available, with sound
// Recursively estimates selectivity for a `JsonPathCboProbeNode` tree using
// `JsonbColumnStats::top_path_vals` and `top_keys` with exponential backoff on
// `AND` and independence on `OR`.
double EvalJsonPathCboProbeRec(const jsonpath::JsonPathCboProbeNode& node,
                               const JsonbColumnStats* js) noexcept {
  switch (node.kind) {
    case jsonpath::JsonPathCboProbeKind::PATH_LEAF_HASH: {
      if (js != nullptr) {
        auto f = FindJsonbPathHashFreq(*js, node.path_leaf_hash);
        return std::clamp(f.value_or(js->default_unseen_path_val_freq), 1e-6,
                          1.0);
      }
      return 0.02;
    }
    case jsonpath::JsonPathCboProbeKind::TOP_KEY: {
      const double f =
          (js != nullptr) ? LookupJsonbTopKeyFreq(*js, node.top_key) : 0.10;
      return std::clamp(f, 1e-6, 1.0);
    }
    case jsonpath::JsonPathCboProbeKind::RANGE_ON_KEY: {
      const double f =
          (js != nullptr) ? LookupJsonbTopKeyFreq(*js, node.top_key) : 0.20;
      return std::clamp(f * 0.25, 1e-6, 1.0);
    }
    case jsonpath::JsonPathCboProbeKind::REGEX_ON_KEY: {
      const double f =
          (js != nullptr) ? LookupJsonbTopKeyFreq(*js, node.top_key) : 0.20;
      return std::clamp(f * 0.10, 1e-6, 1.0);
    }
    case jsonpath::JsonPathCboProbeKind::AND: {
      if (node.children.empty()) {
        return 0.05;
      }
      std::vector<double> freqs;
      freqs.reserve(node.children.size());
      for (const auto& c : node.children) {
        freqs.push_back(EvalJsonPathCboProbeRec(c, js));
      }
      return std::clamp(CombineWithExponentialBackoff(&freqs), 1e-6, 1.0);
    }
    case jsonpath::JsonPathCboProbeKind::OR: {
      if (node.children.empty()) {
        return 0.10;
      }
      double prod_miss = 1.0;
      for (const auto& c : node.children) {
        prod_miss *=
            (1.0 - std::clamp(EvalJsonPathCboProbeRec(c, js), 0.0, 1.0));
      }
      return std::clamp(1.0 - prod_miss, 1e-6, 1.0);
    }
    case jsonpath::JsonPathCboProbeKind::UNKNOWN:
      return 0.10;
  }
  return 0.10;
}

double EstimateJsonPathPredicateSelectivity(
    const JsonbColumnStats* js, double non_null, bool is_match,
    const std::optional<Value>& path_val, const std::optional<Value>& vars_val,
    const std::optional<Value>& silent_val) {
  if (!path_val.has_value()) {
    return non_null * 0.05;
  }
  if (path_val->IsNull()) {
    return 0.0;
  }
  if (vars_val.has_value() && vars_val->IsNull()) {
    return 0.0;
  }
  if (silent_val.has_value() && silent_val->IsNull()) {
    return 0.0;
  }
  if (path_val->Type().id != TypeId::JSONPATH) {
    return non_null * 0.05;
  }

  auto parsed = jsonpath::ParseJsonPath(path_val->GetJsonpath());
  if (!parsed.ok()) {
    return non_null * 0.05;
  }

  // Predicate-root `@?` / `jsonb_path_exists` always emits 1 boolean/null item
  // (`true` for every non-NULL document).
  if (!is_match && parsed.value()->is_predicate_root()) {
    return non_null;
  }

  std::optional<std::string_view> vars_sv;
  if (vars_val.has_value() && vars_val->Type().id == TypeId::JSONB) {
    vars_sv = vars_val->GetJsonb();
  }

  const jsonpath::JsonPathCboProbeNode probes =
      jsonpath::ExtractJsonPathCboProbes(is_match, *parsed.value(), vars_sv);
  return std::clamp(non_null * EvalJsonPathCboProbeRec(probes, js), 0.0, 1.0);
}

// Estimates selectivity for JSONB GIN-eligible operators (`@>`, `<@`, `?`,
// `?|`, `?&`, `@?`, `@@`) using `ColumnStats::jsonb_stats`, falling back to
// conservative defaults for unanalyzed columns or dynamic `$1` parameters.
template <typename Traits>
std::optional<double> TryEstimateJsonbOpSelectivityT(
    const typename Traits::Expr::Binary& bin,
    const typename Traits::Map& col_sources, const SelectivityConfig& sel_cfg) {
  using ET = typename Traits::Expr;
  const bool is_jsonb_op =
      (bin.op == BinaryOp::JSON_CONTAINS ||
       bin.op == BinaryOp::JSON_CONTAINED_BY ||
       bin.op == BinaryOp::JSON_EXISTS || bin.op == BinaryOp::JSON_EXISTS_ANY ||
       bin.op == BinaryOp::JSON_EXISTS_ALL ||
       bin.op == BinaryOp::JSON_PATH_EXISTS ||
       bin.op == BinaryOp::JSON_PATH_MATCH);
  if (!is_jsonb_op || bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  BinaryOp norm_op = bin.op;
  const typename ET::Expr* col_side = bin.left.get();
  const typename ET::Expr* rhs_side = bin.right.get();
  if (bin.op == BinaryOp::JSON_CONTAINED_BY) {
    if (bin.left->return_type.id != TypeId::JSONB ||
        bin.right->return_type.id != TypeId::JSONB) {
      return std::nullopt;
    }
    norm_op = BinaryOp::JSON_CONTAINS;
    col_side = bin.right.get();
    rhs_side = bin.left.get();
  } else if (bin.op == BinaryOp::JSON_CONTAINS) {
    if (bin.left->return_type.id != TypeId::JSONB ||
        bin.right->return_type.id != TypeId::JSONB) {
      return std::nullopt;
    }
  } else {
    if (bin.left->return_type.id != TypeId::JSONB) {
      return std::nullopt;
    }
  }

  if (HasLocalColumnRef(rhs_side)) {
    return std::nullopt;
  }

  const auto* col_ref = UnwrapCastColumnRefT<typename ET::Expr>(col_side);
  const ColumnStats* cs = nullptr;
  if (col_ref != nullptr) {
    typename Traits::Key key{};
    if (Traits::ExtractKey(*col_ref, &key)) {
      if (const ColumnStatSource* src = Traits::Find(key, col_sources);
          src != nullptr && src->col_stats != nullptr) {
        cs = src->col_stats.get();
      }
    }
  }
  const double non_null =
      (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
  const JsonbColumnStats* js = (cs != nullptr && cs->jsonb_stats.has_value() &&
                                cs->jsonb_stats->sampled_docs > 0u)
                                   ? &(*cs->jsonb_stats)
                                   : nullptr;

  if (norm_op == BinaryOp::JSON_PATH_EXISTS ||
      norm_op == BinaryOp::JSON_PATH_MATCH) {
    auto rhs_opt = ResolveJsonbRhsValueT(rhs_side, sel_cfg.sample_params);
    return EstimateJsonPathPredicateSelectivity(
        js, non_null, norm_op == BinaryOp::JSON_PATH_MATCH, rhs_opt,
        std::nullopt, std::nullopt);
  }

  auto rhs_opt = ResolveJsonbRhsValueT(rhs_side, sel_cfg.sample_params);
  if (!rhs_opt.has_value()) {
    if (norm_op == BinaryOp::JSON_CONTAINS) {
      return non_null * 0.05;
    }
    if (norm_op == BinaryOp::JSON_EXISTS_ANY) {
      return non_null * 0.20;
    }
    return non_null * 0.10;
  }

  const Value& rhs_val = *rhs_opt;
  if (rhs_val.IsNull()) {
    return 0.0;
  }

  if (norm_op == BinaryOp::JSON_EXISTS) {
    if (rhs_val.Type().id != TypeId::TEXT) {
      return non_null * 0.10;
    }
    const double f =
        (js != nullptr) ? LookupJsonbTopKeyFreq(*js, rhs_val.GetText()) : 0.10;
    return std::clamp(non_null * f, 0.0, 1.0);
  }

  if (norm_op == BinaryOp::JSON_EXISTS_ANY ||
      norm_op == BinaryOp::JSON_EXISTS_ALL) {
    std::vector<std::string> elems;
    bool has_null = false;
    if (!jsonb::ExtractTextArrayStringsFromValue(rhs_val, &elems, &has_null)) {
      return non_null * ((norm_op == BinaryOp::JSON_EXISTS_ANY) ? 0.20 : 0.10);
    }

    if (norm_op == BinaryOp::JSON_EXISTS_ANY) {
      if (elems.empty()) {
        return 0.0;
      }
      double prod_miss = 1.0;
      for (const std::string& e : elems) {
        const double f = (js != nullptr) ? LookupJsonbTopKeyFreq(*js, e) : 0.10;
        prod_miss *= (1.0 - std::clamp(f, 0.0, 1.0));
      }
      return std::clamp(non_null * (1.0 - prod_miss), 0.0, 1.0);
    }

    if (has_null) {
      return 0.0;
    }
    if (elems.empty()) {
      return non_null;
    }
    std::vector<double> freqs;
    freqs.reserve(elems.size());
    for (const std::string& e : elems) {
      freqs.push_back((js != nullptr) ? LookupJsonbTopKeyFreq(*js, e) : 0.10);
    }
    return std::clamp(non_null * CombineWithExponentialBackoff(&freqs), 0.0,
                      1.0);
  }

  // `@>` containment: probe path-leaf hashes first, falling back to top-level
  // keys for empty-container shapes such as `{"a": {}}`.
  if (rhs_val.Type().id != TypeId::JSONB) {
    return non_null * 0.05;
  }
  const std::string& rhs_bin = rhs_val.GetJsonb();
  std::vector<uint64_t> leaf_hashes;
  jsonb::ExtractJsonbPathLeafHashes(rhs_bin, &leaf_hashes);
  if (!leaf_hashes.empty()) {
    std::vector<double> freqs;
    freqs.reserve(leaf_hashes.size());
    for (uint64_t h : leaf_hashes) {
      if (js != nullptr) {
        auto f = FindJsonbPathHashFreq(*js, h);
        freqs.push_back(f.value_or(js->default_unseen_path_val_freq));
      } else {
        freqs.push_back(0.02);
      }
    }
    return std::clamp(non_null * CombineWithExponentialBackoff(&freqs), 0.0,
                      1.0);
  }

  std::vector<std::string> top_keys;
  jsonb::ExtractJsonbTopLevelExistsKeys(rhs_bin, 256, &top_keys);
  if (top_keys.empty()) {
    return non_null;
  }
  std::vector<double> freqs;
  freqs.reserve(top_keys.size());
  for (const std::string& k : top_keys) {
    freqs.push_back((js != nullptr) ? LookupJsonbTopKeyFreq(*js, k) : 0.10);
  }
  return std::clamp(non_null * CombineWithExponentialBackoff(&freqs), 0.0, 1.0);
}

// Peels a simple JSONB object-key extraction chain (`doc->>'k'`,
// `doc->'a'->'b'`, `doc['a']['b']`) down to its base `JSONB` `ColumnRef`,
// populating `out_path` in outer-to-inner key order.
template <typename ExprT>
const typename ExprTraits<ExprT>::ColumnRef* ExtractJsonbPathChainT(
    const ExprT* expr, std::vector<std::string>* out_path,
    bool* out_is_text_extract) {
  using ET = ExprTraits<ExprT>;
  out_path->clear();
  *out_is_text_extract = false;

  const ExprT* cur = expr;
  bool first = true;
  while (cur != nullptr) {
    if (cur->kind == ET::Kind::BINARY) {
      const auto& bin = static_cast<const typename ET::Binary&>(*cur);
      if ((bin.op == BinaryOp::JSON_GET || bin.op == BinaryOp::JSON_GET_TEXT) &&
          bin.left != nullptr && bin.right != nullptr &&
          bin.right->kind == ET::Kind::CONSTANT) {
        const auto& key_c =
            static_cast<const typename ET::Constant&>(*bin.right);
        if (key_c.value.IsNull() || key_c.value.Type().id != TypeId::TEXT) {
          return nullptr;
        }
        if (first && bin.op == BinaryOp::JSON_GET_TEXT) {
          *out_is_text_extract = true;
        } else if (!first && bin.op == BinaryOp::JSON_GET_TEXT) {
          return nullptr;
        }
        out_path->push_back(key_c.value.GetText());
        cur = bin.left.get();
        first = false;
        continue;
      }
      return nullptr;
    }

    if (cur->kind == ET::Kind::SCALAR_FUNC) {
      const auto& fn = static_cast<const typename ET::ScalarFunc&>(*cur);
      if (fn.func != nullptr && fn.func->name == "__jsonb_subscript" &&
          fn.args.size() == 2u && fn.args[1] != nullptr &&
          fn.args[1]->kind == ET::Kind::CONSTANT) {
        const auto& key_c =
            static_cast<const typename ET::Constant&>(*fn.args[1]);
        if (key_c.value.IsNull() || key_c.value.Type().id != TypeId::TEXT) {
          return nullptr;
        }
        out_path->push_back(key_c.value.GetText());
        cur = fn.args[0].get();
        first = false;
        continue;
      }
      return nullptr;
    }

    if (out_path->empty()) {
      return nullptr;
    }
    const auto* ref = UnwrapCastColumnRefT<ExprT>(cur);
    if (ref == nullptr || ref->return_type.id != TypeId::JSONB) {
      return nullptr;
    }
    std::reverse(out_path->begin(), out_path->end());
    return ref;
  }

  return nullptr;
}

// Fallback selectivity for unindexed `doc->>'k' = 'v'` / `doc['k'] = '"v"'`
// equality predicates using `JsonbColumnStats::top_path_vals` (invoked strictly
// AFTER Part 2A's expression-index `IndexStats` check returns `std::nullopt`).
template <typename Traits>
std::optional<double> TryEstimateJsonbPathEqSelectivityT(
    const typename Traits::Expr::Binary& bin,
    const typename Traits::Map& col_sources, const SelectivityConfig& sel_cfg) {
  using ET = typename Traits::Expr;
  if (bin.op != BinaryOp::EQ || bin.left == nullptr || bin.right == nullptr) {
    return std::nullopt;
  }

  const typename ET::Expr* expr_side = nullptr;
  std::optional<Value> const_val =
      ResolveConstantOrSampleParam(bin.right.get(), sel_cfg.sample_params);
  if (const_val.has_value()) {
    expr_side = bin.left.get();
  } else {
    const_val =
        ResolveConstantOrSampleParam(bin.left.get(), sel_cfg.sample_params);
    if (const_val.has_value()) {
      expr_side = bin.right.get();
    }
  }
  if (expr_side == nullptr || !const_val.has_value()) {
    return std::nullopt;
  }
  if (const_val->IsNull()) {
    return 0.0;
  }

  std::vector<std::string> path_storage;
  bool is_text_extract = false;
  const auto* col_ref =
      ExtractJsonbPathChainT(expr_side, &path_storage, &is_text_extract);
  if (col_ref == nullptr) {
    return std::nullopt;
  }

  typename Traits::Key key{};
  if (!Traits::ExtractKey(*col_ref, &key)) {
    return std::nullopt;
  }
  const ColumnStatSource* src = Traits::Find(key, col_sources);
  if (src == nullptr || src->col_stats == nullptr ||
      !src->col_stats->jsonb_stats.has_value() ||
      src->col_stats->jsonb_stats->sampled_docs == 0u) {
    return std::nullopt;
  }

  const ColumnStats& cs = *src->col_stats;
  const JsonbColumnStats& js = *cs.jsonb_stats;
  const double non_null = std::clamp(1.0 - cs.null_frac, 0.0, 1.0);

  std::vector<std::string_view> path_views;
  path_views.reserve(path_storage.size());
  for (const std::string& p : path_storage) {
    path_views.emplace_back(p);
  }

  if (!is_text_extract && const_val->Type().id == TypeId::JSONB) {
    auto h =
        jsonb::ComputeJsonbPathScalarHash(path_views, const_val->GetJsonb());
    if (!h.has_value()) {
      return std::nullopt;
    }
    const double f =
        FindJsonbPathHashFreq(js, *h).value_or(js.default_unseen_path_val_freq);
    return std::clamp(non_null * f, 0.0, 1.0);
  }

  if (is_text_extract && const_val->Type().id == TypeId::TEXT) {
    const std::string& text = const_val->GetText();
    double matched_freq = 0.0;
    bool any_mcv_hit = false;

    const uint64_t h_str = jsonb::ComputeJsonbPathLeafHash(
        path_views, jsonb::BinaryTag::kString, text);
    if (auto f = FindJsonbPathHashFreq(js, h_str); f.has_value()) {
      matched_freq += *f;
      any_mcv_hit = true;
    }

    if (text == "true") {
      const uint64_t h_b = jsonb::ComputeJsonbPathLeafHash(
          path_views, jsonb::BinaryTag::kBoolTrue, {});
      if (auto f = FindJsonbPathHashFreq(js, h_b); f.has_value()) {
        matched_freq += *f;
        any_mcv_hit = true;
      }
    } else if (text == "false") {
      const uint64_t h_b = jsonb::ComputeJsonbPathLeafHash(
          path_views, jsonb::BinaryTag::kBoolFalse, {});
      if (auto f = FindJsonbPathHashFreq(js, h_b); f.has_value()) {
        matched_freq += *f;
        any_mcv_hit = true;
      }
    } else if (!text.empty() &&
               (text[0] == '-' || (text[0] >= '0' && text[0] <= '9'))) {
      if (auto num_bin = jsonb::ParseTextToBinary(text);
          num_bin.ok() && !num_bin.value().empty() &&
          static_cast<jsonb::BinaryTag>(static_cast<uint8_t>(
              num_bin.value()[0])) == jsonb::BinaryTag::kNumber) {
        if (auto h_num =
                jsonb::ComputeJsonbPathScalarHash(path_views, num_bin.value());
            h_num.has_value()) {
          if (auto f = FindJsonbPathHashFreq(js, *h_num); f.has_value()) {
            matched_freq += *f;
            any_mcv_hit = true;
          }
        }
      }
    }

    const double final_f = any_mcv_hit ? std::clamp(matched_freq, 1e-6, 1.0)
                                       : js.default_unseen_path_val_freq;
    return std::clamp(non_null * final_f, 0.0, 1.0);
  }

  return std::nullopt;
}

template <typename Traits>
std::optional<double> TryEstimateJsonbFuncSelectivityT(
    const typename Traits::Expr::ScalarFunc& sf,
    const typename Traits::Map& col_sources, const SelectivityConfig& sel_cfg) {
  using ET = typename Traits::Expr;
  if (sf.func == nullptr || sf.args.size() < 2u || sf.args.size() > 4u ||
      sf.args[0] == nullptr || sf.args[1] == nullptr ||
      sf.args[0]->return_type.id != TypeId::JSONB ||
      sf.args[1]->return_type.id != TypeId::JSONPATH) {
    return std::nullopt;
  }

  bool is_match = false;
  if (sf.func->name == "jsonb_path_exists" ||
      sf.func->name == "jsonb_path_exists_tz") {
    is_match = false;
  } else if (sf.func->name == "jsonb_path_match" ||
             sf.func->name == "jsonb_path_match_tz") {
    is_match = true;
  } else {
    return std::nullopt;
  }

  if (HasLocalColumnRef(sf.args[1].get())) {
    return std::nullopt;
  }

  const auto* col_ref =
      UnwrapCastColumnRefT<typename ET::Expr>(sf.args[0].get());
  const ColumnStats* cs = nullptr;
  if (col_ref != nullptr) {
    typename Traits::Key key{};
    if (Traits::ExtractKey(*col_ref, &key)) {
      if (const ColumnStatSource* src = Traits::Find(key, col_sources);
          src != nullptr && src->col_stats != nullptr) {
        cs = src->col_stats.get();
      }
    }
  }

  const double non_null =
      (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
  const JsonbColumnStats* js = (cs != nullptr && cs->jsonb_stats.has_value() &&
                                cs->jsonb_stats->sampled_docs > 0u)
                                   ? &(*cs->jsonb_stats)
                                   : nullptr;

  auto path_val =
      ResolveJsonbRhsValueT(sf.args[1].get(), sel_cfg.sample_params);
  std::optional<Value> vars_val;
  if (sf.args.size() >= 3u && sf.args[2] != nullptr &&
      !HasLocalColumnRef(sf.args[2].get())) {
    vars_val = ResolveJsonbRhsValueT(sf.args[2].get(), sel_cfg.sample_params);
  }
  std::optional<Value> silent_val;
  if (sf.args.size() >= 4u && sf.args[3] != nullptr &&
      !HasLocalColumnRef(sf.args[3].get())) {
    silent_val = ResolveJsonbRhsValueT(sf.args[3].get(), sel_cfg.sample_params);
  }

  return EstimateJsonPathPredicateSelectivity(js, non_null, is_match, path_val,
                                              vars_val, silent_val);
}

template <typename Traits>
std::optional<double> TryEstimateJsonExprSelectivityT(
    const typename Traits::Expr::JsonExpr& je,
    const typename Traits::Map& col_sources, SelectivityConfig sel_cfg) {
  using ET = typename Traits::Expr;
  if (je.op != JsonQueryOp::EXISTS || je.context_expr == nullptr ||
      je.path_expr == nullptr ||
      je.context_expr->return_type.id != TypeId::JSONB ||
      je.path_expr->return_type.id != TypeId::JSONPATH ||
      je.on_error == JsonBehaviorKind::TRUE_VAL) {
    return std::nullopt;
  }

  const ColumnStats* cs = nullptr;
  const auto* col_ref =
      UnwrapCastColumnRefT<typename ET::Expr>(je.context_expr.get());
  if (col_ref != nullptr) {
    typename Traits::Key key{};
    if (Traits::ExtractKey(*col_ref, &key)) {
      if (const ColumnStatSource* src = Traits::Find(key, col_sources);
          src != nullptr && src->col_stats != nullptr) {
        cs = src->col_stats.get();
      }
    }
  }

  const double non_null =
      (cs != nullptr) ? std::clamp(1.0 - cs->null_frac, 0.0, 1.0) : 1.0;
  const JsonbColumnStats* js = (cs != nullptr && cs->jsonb_stats.has_value() &&
                                cs->jsonb_stats->sampled_docs > 0u)
                                   ? &(*cs->jsonb_stats)
                                   : nullptr;

  auto path_val =
      ResolveJsonbRhsValueT(je.path_expr.get(), sel_cfg.sample_params);

  // Assemble statically-resolvable `PASSING` arguments into a JSONB `vars`
  // object so `ExtractJsonPathCboProbes` can score `$var` equality predicates
  // against `JsonbColumnStats::top_path_vals`.
  std::optional<Value> vars_val;
  if (!je.passing.empty()) {
    std::vector<std::pair<std::string, std::string>> owned;
    owned.reserve(je.passing.size());
    const TimeZoneSpec* utc = UtcTimeZone().get();
    bool all_resolved = true;
    for (const auto& p : je.passing) {
      auto pv =
          ResolveConstantOrSampleParam(p.expr.get(), sel_cfg.sample_params);
      if (!pv.has_value()) {
        all_resolved = false;
        break;
      }
      if (pv->IsNull()) {
        auto nb = jsonb::ValueToJsonbBinary(Value::Null(), utc);
        if (!nb.ok()) {
          all_resolved = false;
          break;
        }
        owned.emplace_back(p.name, std::move(nb).value());
      } else {
        auto vb =
            sql_json::CoerceJsonInputToBinary(*pv, p.format, false, false, utc);
        if (!vb.ok()) {
          all_resolved = false;
          break;
        }
        owned.emplace_back(p.name, std::move(vb).value());
      }
    }
    if (all_resolved) {
      std::vector<std::pair<std::string_view, std::string_view>> views;
      views.reserve(owned.size());
      for (const auto& [k, v] : owned) {
        views.emplace_back(k, v);
      }
      auto obj = jsonb::BuildBinaryJsonbObject(views, false);
      if (obj.ok()) {
        vars_val = Value::MakeJsonb(std::move(obj).value());
      }
    }
  }

  return EstimateJsonPathPredicateSelectivity(js, non_null, /*is_match=*/false,
                                              path_val, vars_val, std::nullopt);
}

}  // namespace

std::optional<double> TryEstimateJsonbOpSelectivity(
    const BoundBinaryExpr& bin, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonbOpSelectivityT<PhysicalColLookup>(bin, sources,
                                                           sel_cfg);
}

std::optional<double> TryEstimateJsonbOpSelectivity(
    const PhysicalBinaryExpr& bin, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonbOpSelectivityT<PhysicalExprColLookup>(bin, sources,
                                                               sel_cfg);
}

std::optional<double> TryEstimateJsonbOpSelectivity(
    const BoundBinaryExpr& bin, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonbOpSelectivityT<LogicalColLookup>(bin, sources,
                                                          sel_cfg);
}

std::optional<double> TryEstimateJsonbPathEqSelectivity(
    const BoundBinaryExpr& bin, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonbPathEqSelectivityT<PhysicalColLookup>(bin, sources,
                                                               sel_cfg);
}

std::optional<double> TryEstimateJsonbPathEqSelectivity(
    const PhysicalBinaryExpr& bin, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonbPathEqSelectivityT<PhysicalExprColLookup>(bin, sources,
                                                                   sel_cfg);
}

std::optional<double> TryEstimateJsonbPathEqSelectivity(
    const BoundBinaryExpr& bin, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonbPathEqSelectivityT<LogicalColLookup>(bin, sources,
                                                              sel_cfg);
}

std::optional<double> TryEstimateJsonbFuncSelectivity(
    const BoundScalarFuncExpr& sf, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonbFuncSelectivityT<PhysicalColLookup>(sf, sources,
                                                             sel_cfg);
}

std::optional<double> TryEstimateJsonbFuncSelectivity(
    const PhysicalScalarFuncExpr& sf,
    const std::vector<ColumnStatSource>& sources, SelectivityConfig sel_cfg) {
  return TryEstimateJsonbFuncSelectivityT<PhysicalExprColLookup>(sf, sources,
                                                                 sel_cfg);
}

std::optional<double> TryEstimateJsonbFuncSelectivity(
    const BoundScalarFuncExpr& sf, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonbFuncSelectivityT<LogicalColLookup>(sf, sources,
                                                            sel_cfg);
}

std::optional<double> TryEstimateJsonExprSelectivity(
    const BoundJsonExpr& je, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonExprSelectivityT<PhysicalColLookup>(je, sources,
                                                            sel_cfg);
}

std::optional<double> TryEstimateJsonExprSelectivity(
    const PhysicalJsonExpr& je, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonExprSelectivityT<PhysicalExprColLookup>(je, sources,
                                                                sel_cfg);
}

std::optional<double> TryEstimateJsonExprSelectivity(
    const BoundJsonExpr& je, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateJsonExprSelectivityT<LogicalColLookup>(je, sources,
                                                           sel_cfg);
}

}  // namespace rocksql::optimizer_detail
