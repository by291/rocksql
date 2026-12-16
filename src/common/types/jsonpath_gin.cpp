// =============================================================================
// common/types/jsonpath_gin.cpp — Sound JSONPath GIN & CBO Probe Extractor
// =============================================================================
//
// Extracts zero-false-negative `GinQueryNode` posting trees (`jsonb_ops` and
// `jsonb_path_ops`) and `JsonPathCboProbeNode` trees from compiled SQL/JSON
// Path predicates (`@?`, `@@`, `jsonb_path_exists`, `jsonb_path_match`).
//
// Soundness & Error-Parity Invariants:
//   1. Zero false negatives: every JSONB document matching the JSONPath
//      predicate MUST satisfy the returned `GinQueryNode` against
//      `ExtractGinKeys(opclass, doc)`.
//   2. `silent == false` error parity: rows pruned by GIN term cursors never
//      reach `residual_filter`. Therefore whenever `silent == false`, any
//      error-capable path (`strict` mode, non-predicate `jsonb_path_match`, or
//      top-level throwing steps outside a filter predicate) returns
//      `FULL_SCAN_REQUIRED` so `SeqScan` / fallback scan surfaces exact PG
//      SQLSTATEs (`2203A`, `22038`, `22036`, `22023`, etc.).
//   3. `lax` string equality under `jsonb_ops`: `$.a == "x"` can match BOTH
//      `{"a": "x"}` (`kValString` 0x03/0x04) AND `{"a": ["x"]}` (`kKeyOrElem`
//      0x01/0x02) via `lax` auto-unwrapping, so it emits the 2-term union
//      `OR(EncodeGinObjectValueString("x"), EncodeGinKeyOrElemString("x"))`.
// =============================================================================

#include "common/types/jsonpath.hpp"
#include "common/types/jsonpath_internal.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/types/jsonb_gin.hpp"
#include "common/types/jsonb_internal.hpp"
#include "common/types/jsonb_utils.hpp"

namespace rocksql::jsonpath {
namespace {

using jsonb::BinaryTag;
using jsonb::GinQueryNode;
using jsonb::GinQueryNodeKind;

constexpr uint8_t kGinTagNull = 0x05;
constexpr uint8_t kGinTagBool = 0x06;
constexpr uint8_t kGinTagNumber = 0x07;
constexpr uint8_t kGinTagPathHash = 0x10;

GinQueryNode MakeFullScan() {
  GinQueryNode n;
  n.kind = GinQueryNodeKind::FULL_SCAN_REQUIRED;
  return n;
}

GinQueryNode MakeTerm(std::string key) {
  GinQueryNode n;
  n.kind = GinQueryNodeKind::TERM;
  n.key = std::move(key);
  return n;
}

GinQueryNode MakeAnd(std::vector<GinQueryNode> children) {
  GinQueryNode n;
  n.kind = GinQueryNodeKind::AND;
  n.children = std::move(children);
  return n;
}

GinQueryNode MakeOr(std::vector<GinQueryNode> children) {
  GinQueryNode n;
  n.kind = GinQueryNodeKind::OR;
  n.children = std::move(children);
  return n;
}

std::string EncodePathOpsHashKey(uint64_t h) {
  std::string out;
  out.reserve(9u);
  out.push_back(static_cast<char>(kGinTagPathHash));
  binary_codec::AppendU64Be(&out, h);
  return out;
}

// -----------------------------------------------------------------------------
// Static Error-Capability Check for `silent == false` Error Parity
// -----------------------------------------------------------------------------

// Returns true iff evaluating `node_idx` could raise a HARD runtime error
// (`22023` missing `$var` or non-`_tz` `.datetime()` TZ conversion error)
// that propagates EVEN when `silent == true`.
bool SubtreeMayThrowHardError(const CompiledJsonPath::Impl& impl,
                              uint32_t node_idx,
                              std::optional<std::string_view> vars_jsonb) {
  if (node_idx == kInvalidNodeIdx) {
    return false;
  }
  const JsonPathNode& n = impl.nodes[node_idx];

  switch (n.op) {
    case JsonPathOp::ROOT:
    case JsonPathOp::CURRENT:
    case JsonPathOp::LAST:
    case JsonPathOp::LIT_NULL:
    case JsonPathOp::LIT_BOOL:
    case JsonPathOp::LIT_NUMBER:
    case JsonPathOp::LIT_STRING:
      return false;

    case JsonPathOp::VARIABLE: {
      // Missing variable raises `22023` even when `silent == true`!
      if (!vars_jsonb.has_value() || vars_jsonb->empty()) {
        return true;
      }
      return !jsonb::BinaryGetField(*vars_jsonb, n.string_val).has_value();
    }

    // `.datetime()` can raise a hard `22023` TZ-immutability error when
    // comparing TZ-aware vs TZ-naive datetimes under non-`_tz` functions even
    // when `silent == true`.
    case JsonPathOp::METHOD_DATETIME:
      return true;

    case JsonPathOp::INDEX_ARRAY: {
      if (SubtreeMayThrowHardError(impl, n.left, vars_jsonb)) {
        return true;
      }
      for (uint32_t i = 0; i < n.sub_count; ++i) {
        const JsonPathSubscript& sub = impl.subscripts[n.sub_begin + i];
        if (SubtreeMayThrowHardError(impl, sub.from_idx, vars_jsonb) ||
            SubtreeMayThrowHardError(impl, sub.to_idx, vars_jsonb)) {
          return true;
        }
      }
      return false;
    }

    default:
      return SubtreeMayThrowHardError(impl, n.left, vars_jsonb) ||
             SubtreeMayThrowHardError(impl, n.right, vars_jsonb);
  }
}

// Returns true iff evaluating `node_idx` in `lax` mode with `silent == false`
// could raise a runtime error on any valid JSONB document.
bool SubtreeMayThrowWhenNotSilent(const CompiledJsonPath::Impl& impl,
                                  uint32_t node_idx,
                                  std::optional<std::string_view> vars_jsonb,
                                  bool inside_predicate) {
  if (node_idx == kInvalidNodeIdx) {
    return false;
  }
  const JsonPathNode& n = impl.nodes[node_idx];

  switch (n.op) {
    case JsonPathOp::ROOT:
    case JsonPathOp::CURRENT:
    case JsonPathOp::LAST:
    case JsonPathOp::LIT_NULL:
    case JsonPathOp::LIT_BOOL:
    case JsonPathOp::LIT_NUMBER:
    case JsonPathOp::LIT_STRING:
      return false;

    case JsonPathOp::VARIABLE: {
      // Missing variable raises `22023` even inside predicates!
      if (!vars_jsonb.has_value() || vars_jsonb->empty()) {
        return true;
      }
      return !jsonb::BinaryGetField(*vars_jsonb, n.string_val).has_value();
    }

    case JsonPathOp::KEY:
    case JsonPathOp::ANY_KEY:
    case JsonPathOp::ANY_ARRAY:
    case JsonPathOp::ANY:
      return SubtreeMayThrowWhenNotSilent(impl, n.left, vars_jsonb,
                                          inside_predicate);

    case JsonPathOp::INDEX_ARRAY: {
      if (SubtreeMayThrowWhenNotSilent(impl, n.left, vars_jsonb,
                                       inside_predicate)) {
        return true;
      }
      for (uint32_t i = 0; i < n.sub_count; ++i) {
        const JsonPathSubscript& sub = impl.subscripts[n.sub_begin + i];
        if (SubtreeMayThrowWhenNotSilent(impl, sub.from_idx, vars_jsonb,
                                         inside_predicate) ||
            SubtreeMayThrowWhenNotSilent(impl, sub.to_idx, vars_jsonb,
                                         inside_predicate)) {
          return true;
        }
      }
      return false;
    }

    case JsonPathOp::FILTER:
      return SubtreeMayThrowWhenNotSilent(impl, n.left, vars_jsonb,
                                          inside_predicate) ||
             SubtreeMayThrowWhenNotSilent(impl, n.right, vars_jsonb,
                                          /*inside_predicate=*/true);

    // Pure `lax` safe methods (`.type()` and `.size()` never throw in `lax`).
    case JsonPathOp::METHOD_TYPE:
    case JsonPathOp::METHOD_SIZE:
      return SubtreeMayThrowWhenNotSilent(impl, n.left, vars_jsonb,
                                          inside_predicate);

    // Methods & arithmetic that can throw (`22036`, `2203C`, `22031`, `2203G`,
    // `22012`, `22003`, `22023`): outside a predicate they abort the query;
    // inside a predicate `.datetime()` can still raise `22023` on TZ mismatch.
    case JsonPathOp::METHOD_DATETIME:
      return true;

    case JsonPathOp::METHOD_DOUBLE:
    case JsonPathOp::METHOD_CEILING:
    case JsonPathOp::METHOD_FLOOR:
    case JsonPathOp::METHOD_ABS:
    case JsonPathOp::METHOD_KEYVALUE:
    case JsonPathOp::METHOD_STRING:
    case JsonPathOp::METHOD_BIGINT:
    case JsonPathOp::METHOD_INTEGER:
    case JsonPathOp::METHOD_NUMBER:
    case JsonPathOp::METHOD_BOOLEAN:
    case JsonPathOp::METHOD_DECIMAL:
    case JsonPathOp::PLUS:
    case JsonPathOp::MINUS:
    case JsonPathOp::ADD:
    case JsonPathOp::SUB:
    case JsonPathOp::MUL:
    case JsonPathOp::DIV:
    case JsonPathOp::MOD:
      if (!inside_predicate) {
        return true;
      }
      return SubtreeMayThrowWhenNotSilent(impl, n.left, vars_jsonb, true) ||
             SubtreeMayThrowWhenNotSilent(impl, n.right, vars_jsonb, true);

    case JsonPathOp::AND:
    case JsonPathOp::OR:
    case JsonPathOp::EQ:
    case JsonPathOp::NEQ:
    case JsonPathOp::LT:
    case JsonPathOp::LTE:
    case JsonPathOp::GT:
    case JsonPathOp::GTE:
    case JsonPathOp::STARTS_WITH:
      return SubtreeMayThrowWhenNotSilent(impl, n.left, vars_jsonb, true) ||
             SubtreeMayThrowWhenNotSilent(impl, n.right, vars_jsonb, true);

    case JsonPathOp::NOT:
    case JsonPathOp::IS_UNKNOWN:
    case JsonPathOp::EXISTS:
    case JsonPathOp::LIKE_REGEX:
      return SubtreeMayThrowWhenNotSilent(impl, n.left, vars_jsonb, true);
  }
  return true;
}

// -----------------------------------------------------------------------------
// Constant Scalar Resolution (Literals & Bound `$var`)
// -----------------------------------------------------------------------------

struct ResolvedScalar {
  BinaryTag tag = BinaryTag::kNull;
  std::string string_or_bin;  // UTF-8 bytes for `kString`, Binary JSONB for `kNumber`
};

std::optional<ResolvedScalar> TryResolveConstantScalar(
    const CompiledJsonPath::Impl& impl, uint32_t idx,
    std::optional<std::string_view> vars_jsonb) {
  const JsonPathNode& n = impl.nodes[idx];
  switch (n.op) {
    case JsonPathOp::LIT_NULL:
      return ResolvedScalar{BinaryTag::kNull, {}};
    case JsonPathOp::LIT_BOOL:
      return ResolvedScalar{
          n.bool_val ? BinaryTag::kBoolTrue : BinaryTag::kBoolFalse, {}};
    case JsonPathOp::LIT_STRING:
      return ResolvedScalar{BinaryTag::kString, n.string_val};
    case JsonPathOp::LIT_NUMBER: {
      auto bin = jsonb::ParseTextToBinary(n.string_val);
      if (!bin.ok()) {
        return std::nullopt;
      }
      return ResolvedScalar{BinaryTag::kNumber, std::move(bin).value()};
    }
    case JsonPathOp::MINUS: {
      // Negative numeric literal `-42` parses as `MINUS(LIT_NUMBER("42"))`.
      const JsonPathNode& sub = impl.nodes[n.left];
      if (sub.op == JsonPathOp::LIT_NUMBER) {
        auto bin = jsonb::ParseTextToBinary("-" + sub.string_val);
        if (!bin.ok()) {
          return std::nullopt;
        }
        return ResolvedScalar{BinaryTag::kNumber, std::move(bin).value()};
      }
      return std::nullopt;
    }
    case JsonPathOp::VARIABLE: {
      if (!vars_jsonb.has_value() || vars_jsonb->empty()) {
        return std::nullopt;
      }
      auto slice = jsonb::BinaryGetField(*vars_jsonb, n.string_val);
      if (!slice.has_value() || slice->empty()) {
        return std::nullopt;
      }
      const BinaryTag t =
          static_cast<BinaryTag>(static_cast<uint8_t>((*slice)[0]));
      if (t == BinaryTag::kNull || t == BinaryTag::kBoolFalse ||
          t == BinaryTag::kBoolTrue) {
        return ResolvedScalar{t, {}};
      }
      if (t == BinaryTag::kString) {
        std::string_view sv;
        if (!jsonb::detail::ReadBinaryStringView(*slice, &sv)) {
          return std::nullopt;
        }
        return ResolvedScalar{BinaryTag::kString, std::string(sv)};
      }
      if (t == BinaryTag::kNumber) {
        return ResolvedScalar{BinaryTag::kNumber, std::string(*slice)};
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

// -----------------------------------------------------------------------------
// Path Chain Analysis (`$` / `@` -> `.key` / `[*]` / `[i]` / `.*` / `.**`)
// -----------------------------------------------------------------------------

struct ExtractedFilter {
  std::vector<std::string_view> rel_keys;
  bool path_exact = true;
  bool after_array_step = false;
  uint32_t pred_idx = kInvalidNodeIdx;
};

struct ExtractedPathInfo {
  bool valid_doc_path = false;
  // True iff the path is rooted at `$` (not `@`).
  bool rooted_at_dollar = false;
  // True iff every step from root (`$` or `@`) to leaf is a deterministic
  // `.key` / `[*]` / `[i]` (zero `.*`, `.**`, arithmetic, or item methods).
  bool path_exact = true;
  // True iff any `[*]` / `[i]` array step appeared after the last `.key`
  // (relevant for `strict` string equality under `jsonb_ops`).
  bool array_step_after_last_key = false;
  // Ordered object keys along the path (even when `path_exact == false`, these
  // literal keys MUST exist somewhere in any matching document!).
  std::vector<std::string_view> keys;
  // Nested filter predicates attached along this path chain (`?(...)`).
  std::vector<ExtractedFilter> filters;
};

// Peels an accessor chain into its base (`ROOT` or `CURRENT`), traversed keys,
// exactness flag, and any inline `?(...)` filter predicates.
ExtractedPathInfo AnalyzePathChain(const CompiledJsonPath::Impl& impl,
                                   uint32_t node_idx) {
  std::vector<uint32_t> chain;
  uint32_t cur = node_idx;
  while (cur != kInvalidNodeIdx) {
    const JsonPathNode& n = impl.nodes[cur];
    if (n.op == JsonPathOp::ROOT || n.op == JsonPathOp::CURRENT) {
      chain.push_back(cur);
      break;
    }
    if (n.op == JsonPathOp::KEY || n.op == JsonPathOp::ANY_KEY ||
        n.op == JsonPathOp::ANY_ARRAY || n.op == JsonPathOp::INDEX_ARRAY ||
        n.op == JsonPathOp::ANY || n.op == JsonPathOp::FILTER) {
      chain.push_back(cur);
      cur = n.left;
      continue;
    }
    return ExtractedPathInfo{};
  }

  if (chain.empty()) {
    return ExtractedPathInfo{};
  }
  const JsonPathNode& root = impl.nodes[chain.back()];
  if (root.op != JsonPathOp::ROOT && root.op != JsonPathOp::CURRENT) {
    return ExtractedPathInfo{};
  }

  ExtractedPathInfo info;
  info.valid_doc_path = true;
  info.rooted_at_dollar = (root.op == JsonPathOp::ROOT);
  info.path_exact = true;

  for (auto it = chain.rbegin() + 1; it != chain.rend(); ++it) {
    const JsonPathNode& step = impl.nodes[*it];
    switch (step.op) {
      case JsonPathOp::KEY:
        info.keys.emplace_back(step.string_val);
        info.array_step_after_last_key = false;
        break;
      case JsonPathOp::ANY_ARRAY:
      case JsonPathOp::INDEX_ARRAY:
        // `jsonb_path_ops` hashes array elements under the parent object's
        // path, so array steps preserve `path_exact`!
        info.array_step_after_last_key = true;
        break;
      case JsonPathOp::ANY_KEY:
      case JsonPathOp::ANY:
        info.path_exact = false;
        break;
      case JsonPathOp::FILTER:
        info.filters.push_back(ExtractedFilter{
            info.keys,
            info.path_exact,
            info.array_step_after_last_key,
            step.right,
        });
        break;
      default:
        info.valid_doc_path = false;
        return info;
    }
  }
  return info;
}

// -----------------------------------------------------------------------------
// GIN Term Extractor
// -----------------------------------------------------------------------------

class GinExtractor {
 public:
  GinExtractor(GinOpClassKind opclass, const CompiledJsonPath::Impl& impl,
               std::optional<std::string_view> vars_jsonb)
      : opclass_(opclass), impl_(impl), vars_jsonb_(vars_jsonb) {}

  // Extracts sound GIN terms from a value-returning path expression (used by
  // `@?` / `jsonb_path_exists` and `exists(...)`).
  GinQueryNode ExtractPathExpr(uint32_t node_idx,
                               const std::vector<std::string_view>& ctx_path,
                               bool ctx_exact, bool ctx_after_array_step) {
    const ExtractedPathInfo info = AnalyzePathChain(impl_, node_idx);
    if (!info.valid_doc_path) {
      return MakeFullScan();
    }

    std::vector<std::string_view> base_path =
        info.rooted_at_dollar ? std::vector<std::string_view>{} : ctx_path;
    const bool base_exact = info.rooted_at_dollar ? true : ctx_exact;
    const bool base_after_array =
        info.rooted_at_dollar ? false : ctx_after_array_step;

    std::vector<GinQueryNode> terms;

    // Under `jsonb_ops`, every literal `.key` traversed along the chain MUST
    // exist somewhere in a matching document.
    if (opclass_ == GinOpClassKind::JSONB_OPS) {
      for (std::string_view k : info.keys) {
        terms.push_back(MakeTerm(jsonb::EncodeGinKeyOrElemString(k)));
      }
    }

    // Extract required terms from every `?(predicate)` attached along the chain.
    for (const ExtractedFilter& f : info.filters) {
      std::vector<std::string_view> f_path = base_path;
      f_path.insert(f_path.end(), f.rel_keys.begin(), f.rel_keys.end());
      const bool f_exact = base_exact && f.path_exact;
      const bool f_after_array = !f.rel_keys.empty()
                                     ? f.after_array_step
                                     : (base_after_array || f.after_array_step);
      GinQueryNode p_node =
          ExtractPredicate(f.pred_idx, f_path, f_exact, f_after_array);
      if (p_node.kind != GinQueryNodeKind::FULL_SCAN_REQUIRED) {
        terms.push_back(std::move(p_node));
      }
    }

    if (terms.empty()) {
      return MakeFullScan();
    }
    if (terms.size() == 1u) {
      return std::move(terms[0]);
    }
    return MakeAnd(std::move(terms));
  }

  // Extracts sound GIN terms from a boolean predicate node (used by `@@`,
  // `jsonb_path_match`, and `? (...)`).
  GinQueryNode ExtractPredicate(uint32_t pred_idx,
                                const std::vector<std::string_view>& ctx_path,
                                bool ctx_exact, bool ctx_after_array_step) {
    const JsonPathNode& n = impl_.nodes[pred_idx];
    switch (n.op) {
      case JsonPathOp::AND: {
        GinQueryNode l = ExtractPredicate(n.left, ctx_path, ctx_exact,
                                          ctx_after_array_step);
        GinQueryNode r = ExtractPredicate(n.right, ctx_path, ctx_exact,
                                          ctx_after_array_step);
        if (l.kind == GinQueryNodeKind::FULL_SCAN_REQUIRED) {
          return r;
        }
        if (r.kind == GinQueryNodeKind::FULL_SCAN_REQUIRED) {
          return l;
        }
        return MakeAnd({std::move(l), std::move(r)});
      }

      case JsonPathOp::OR: {
        GinQueryNode l = ExtractPredicate(n.left, ctx_path, ctx_exact,
                                          ctx_after_array_step);
        GinQueryNode r = ExtractPredicate(n.right, ctx_path, ctx_exact,
                                          ctx_after_array_step);
        if (l.kind == GinQueryNodeKind::FULL_SCAN_REQUIRED ||
            r.kind == GinQueryNodeKind::FULL_SCAN_REQUIRED) {
          return MakeFullScan();
        }
        return MakeOr({std::move(l), std::move(r)});
      }

      case JsonPathOp::EXISTS:
        return ExtractPathExpr(n.left, ctx_path, ctx_exact,
                               ctx_after_array_step);

      case JsonPathOp::EQ:
        return ExtractEquality(n.left, n.right, ctx_path, ctx_exact,
                               ctx_after_array_step);

      // Non-equality predicates still require their LHS path keys to exist in
      // `jsonb_ops`!
      case JsonPathOp::NEQ:
      case JsonPathOp::LT:
      case JsonPathOp::LTE:
      case JsonPathOp::GT:
      case JsonPathOp::GTE:
      case JsonPathOp::STARTS_WITH:
      case JsonPathOp::LIKE_REGEX: {
        std::vector<GinQueryNode> terms;
        GinQueryNode l = ExtractPathExpr(n.left, ctx_path, ctx_exact,
                                         ctx_after_array_step);
        if (l.kind != GinQueryNodeKind::FULL_SCAN_REQUIRED) {
          terms.push_back(std::move(l));
        }
        if (n.op != JsonPathOp::LIKE_REGEX && n.right != kInvalidNodeIdx) {
          GinQueryNode r = ExtractPathExpr(n.right, ctx_path, ctx_exact,
                                           ctx_after_array_step);
          if (r.kind != GinQueryNodeKind::FULL_SCAN_REQUIRED) {
            terms.push_back(std::move(r));
          }
        }
        if (terms.empty()) {
          return MakeFullScan();
        }
        return (terms.size() == 1u) ? std::move(terms[0])
                                    : MakeAnd(std::move(terms));
      }

      case JsonPathOp::NOT:
      case JsonPathOp::IS_UNKNOWN:
      default:
        return MakeFullScan();
    }
  }

 private:
  GinQueryNode ExtractEquality(uint32_t lhs_idx, uint32_t rhs_idx,
                               const std::vector<std::string_view>& ctx_path,
                               bool ctx_exact, bool ctx_after_array_step) {
    // Support both `<path> == <const>` and `<const> == <path>`.
    uint32_t path_idx = kInvalidNodeIdx;
    std::optional<ResolvedScalar> scalar =
        TryResolveConstantScalar(impl_, rhs_idx, vars_jsonb_);
    if (scalar.has_value()) {
      path_idx = lhs_idx;
    } else {
      scalar = TryResolveConstantScalar(impl_, lhs_idx, vars_jsonb_);
      if (scalar.has_value()) {
        path_idx = rhs_idx;
      }
    }

    if (!scalar.has_value()) {
      // Path-to-path equality (`$.a == $.b`): still extract key presence on
      // both sides under `jsonb_ops`.
      std::vector<GinQueryNode> terms;
      GinQueryNode l = ExtractPathExpr(lhs_idx, ctx_path, ctx_exact,
                                       ctx_after_array_step);
      GinQueryNode r = ExtractPathExpr(rhs_idx, ctx_path, ctx_exact,
                                       ctx_after_array_step);
      if (l.kind != GinQueryNodeKind::FULL_SCAN_REQUIRED) {
        terms.push_back(std::move(l));
      }
      if (r.kind != GinQueryNodeKind::FULL_SCAN_REQUIRED) {
        terms.push_back(std::move(r));
      }
      if (terms.empty()) {
        return MakeFullScan();
      }
      return (terms.size() == 1u) ? std::move(terms[0])
                                  : MakeAnd(std::move(terms));
    }

    const ExtractedPathInfo info = AnalyzePathChain(impl_, path_idx);
    if (!info.valid_doc_path) {
      return MakeFullScan();
    }

    std::vector<std::string_view> full_path =
        info.rooted_at_dollar ? std::vector<std::string_view>{} : ctx_path;
    full_path.insert(full_path.end(), info.keys.begin(), info.keys.end());
    const bool full_exact =
        (info.rooted_at_dollar ? true : ctx_exact) && info.path_exact;
    const bool full_after_array =
        info.rooted_at_dollar
            ? info.array_step_after_last_key
            : (!info.keys.empty()
                   ? info.array_step_after_last_key
                   : (ctx_after_array_step || info.array_step_after_last_key));

    std::vector<GinQueryNode> terms;

    // Include any nested filter predicates along `path_idx`.
    GinQueryNode path_terms = ExtractPathExpr(path_idx, ctx_path, ctx_exact,
                                              ctx_after_array_step);
    if (path_terms.kind != GinQueryNodeKind::FULL_SCAN_REQUIRED) {
      terms.push_back(std::move(path_terms));
    }

    if (opclass_ == GinOpClassKind::JSONB_PATH_OPS) {
      if (full_exact) {
        std::optional<uint64_t> leaf_h;
        if (scalar->tag == BinaryTag::kNull) {
          leaf_h = jsonb::ComputeJsonbPathLeafHash(full_path, BinaryTag::kNull,
                                                   {});
        } else if (scalar->tag == BinaryTag::kBoolFalse ||
                   scalar->tag == BinaryTag::kBoolTrue) {
          leaf_h =
              jsonb::ComputeJsonbPathLeafHash(full_path, scalar->tag, {});
        } else if (scalar->tag == BinaryTag::kString) {
          leaf_h = jsonb::ComputeJsonbPathLeafHash(
              full_path, BinaryTag::kString, scalar->string_or_bin);
        } else if (scalar->tag == BinaryTag::kNumber) {
          leaf_h = jsonb::ComputeJsonbPathScalarHash(full_path,
                                                     scalar->string_or_bin);
        }
        if (leaf_h.has_value()) {
          terms.push_back(MakeTerm(EncodePathOpsHashKey(*leaf_h)));
        }
      }
    } else {
      // `jsonb_ops`: emit scalar value term soundly!
      switch (scalar->tag) {
        case BinaryTag::kNull:
          terms.push_back(
              MakeTerm(std::string(1, static_cast<char>(kGinTagNull))));
          break;
        case BinaryTag::kBoolFalse:
        case BinaryTag::kBoolTrue: {
          std::string k;
          k.push_back(static_cast<char>(kGinTagBool));
          k.push_back(
              static_cast<char>(scalar->tag == BinaryTag::kBoolTrue ? 1 : 0));
          terms.push_back(MakeTerm(std::move(k)));
          break;
        }
        case BinaryTag::kNumber: {
          jsonb::detail::BinaryNumberView nv;
          if (jsonb::detail::ReadBinaryNumberView(scalar->string_or_bin, &nv)) {
            std::string k;
            k.push_back(static_cast<char>(kGinTagNumber));
            jsonb::detail::EncodeJsonbNumberCanonical(nv, &k);
            terms.push_back(MakeTerm(std::move(k)));
          }
          break;
        }
        case BinaryTag::kString: {
          // Under `jsonb_ops`, a string directly as an object property emits
          // `kValString` (`0x03`/`0x04`), whereas an array element or root
          // scalar string emits `kKeyOrElem` (`0x01`/`0x02`).
          // In `strict` mode ending directly at `.key` (with no trailing array
          // step), ONLY `kValString` can match; in `lax` mode (auto-unwrap of
          // `{"a": ["x"]}`), emit the sound 2-term `OR(kValString, kKeyOrElem)`.
          const bool strict_direct_member =
              impl_.is_strict && !full_path.empty() && !full_after_array &&
              full_exact;
          if (strict_direct_member) {
            terms.push_back(
                MakeTerm(jsonb::EncodeGinObjectValueString(scalar->string_or_bin)));
          } else {
            terms.push_back(MakeOr({
                MakeTerm(
                    jsonb::EncodeGinObjectValueString(scalar->string_or_bin)),
                MakeTerm(
                    jsonb::EncodeGinKeyOrElemString(scalar->string_or_bin)),
            }));
          }
          break;
        }
        default:
          break;
      }
    }

    if (terms.empty()) {
      return MakeFullScan();
    }
    return (terms.size() == 1u) ? std::move(terms[0])
                                : MakeAnd(std::move(terms));
  }

  GinOpClassKind opclass_;
  const CompiledJsonPath::Impl& impl_;
  std::optional<std::string_view> vars_jsonb_;
};

// -----------------------------------------------------------------------------
// CBO Structural Probe Extractor
// -----------------------------------------------------------------------------

class CboProbeExtractor {
 public:
  CboProbeExtractor(const CompiledJsonPath::Impl& impl,
                    std::optional<std::string_view> vars_jsonb)
      : impl_(impl), vars_jsonb_(vars_jsonb) {}

  JsonPathCboProbeNode ExtractPathExpr(
      uint32_t node_idx, const std::vector<std::string_view>& ctx_path,
      bool ctx_exact) {
    const ExtractedPathInfo info = AnalyzePathChain(impl_, node_idx);
    if (!info.valid_doc_path) {
      return JsonPathCboProbeNode{};
    }

    std::vector<std::string_view> base_path =
        info.rooted_at_dollar ? std::vector<std::string_view>{} : ctx_path;
    const bool base_exact = info.rooted_at_dollar ? true : ctx_exact;

    std::vector<JsonPathCboProbeNode> children;

    // Extract probes from filters first (more selective than key presence).
    for (const ExtractedFilter& f : info.filters) {
      std::vector<std::string_view> f_path = base_path;
      f_path.insert(f_path.end(), f.rel_keys.begin(), f.rel_keys.end());
      auto p = ExtractPredicate(f.pred_idx, f_path, base_exact && f.path_exact);
      if (p.kind != JsonPathCboProbeKind::UNKNOWN) {
        children.push_back(std::move(p));
      }
    }

    // If no filter yielded a leaf hash probe, fall back to top-level key probe.
    if (children.empty()) {
      std::vector<std::string_view> full = base_path;
      full.insert(full.end(), info.keys.begin(), info.keys.end());
      if (!full.empty() && base_exact) {
        JsonPathCboProbeNode tk;
        tk.kind = JsonPathCboProbeKind::TOP_KEY;
        tk.top_key = std::string(full[0]);
        return tk;
      }
      return JsonPathCboProbeNode{};
    }

    if (children.size() == 1u) {
      return std::move(children[0]);
    }
    JsonPathCboProbeNode out;
    out.kind = JsonPathCboProbeKind::AND;
    out.children = std::move(children);
    return out;
  }

  JsonPathCboProbeNode ExtractPredicate(
      uint32_t pred_idx, const std::vector<std::string_view>& ctx_path,
      bool ctx_exact) {
    const JsonPathNode& n = impl_.nodes[pred_idx];
    switch (n.op) {
      case JsonPathOp::AND: {
        auto l = ExtractPredicate(n.left, ctx_path, ctx_exact);
        auto r = ExtractPredicate(n.right, ctx_path, ctx_exact);
        if (l.kind == JsonPathCboProbeKind::UNKNOWN) {
          return r;
        }
        if (r.kind == JsonPathCboProbeKind::UNKNOWN) {
          return l;
        }
        JsonPathCboProbeNode out;
        out.kind = JsonPathCboProbeKind::AND;
        out.children.push_back(std::move(l));
        out.children.push_back(std::move(r));
        return out;
      }

      case JsonPathOp::OR: {
        auto l = ExtractPredicate(n.left, ctx_path, ctx_exact);
        auto r = ExtractPredicate(n.right, ctx_path, ctx_exact);
        if (l.kind == JsonPathCboProbeKind::UNKNOWN ||
            r.kind == JsonPathCboProbeKind::UNKNOWN) {
          return JsonPathCboProbeNode{};
        }
        JsonPathCboProbeNode out;
        out.kind = JsonPathCboProbeKind::OR;
        out.children.push_back(std::move(l));
        out.children.push_back(std::move(r));
        return out;
      }

      case JsonPathOp::EXISTS:
        return ExtractPathExpr(n.left, ctx_path, ctx_exact);

      case JsonPathOp::EQ: {
        uint32_t path_idx = kInvalidNodeIdx;
        auto scalar = TryResolveConstantScalar(impl_, n.right, vars_jsonb_);
        if (scalar.has_value()) {
          path_idx = n.left;
        } else {
          scalar = TryResolveConstantScalar(impl_, n.left, vars_jsonb_);
          if (scalar.has_value()) {
            path_idx = n.right;
          }
        }
        if (!scalar.has_value()) {
          return JsonPathCboProbeNode{};
        }
        const ExtractedPathInfo info = AnalyzePathChain(impl_, path_idx);
        if (!info.valid_doc_path) {
          return JsonPathCboProbeNode{};
        }
        std::vector<std::string_view> full =
            info.rooted_at_dollar ? std::vector<std::string_view>{} : ctx_path;
        full.insert(full.end(), info.keys.begin(), info.keys.end());
        const bool full_exact =
            (info.rooted_at_dollar ? true : ctx_exact) && info.path_exact;
        if (!full_exact) {
          return JsonPathCboProbeNode{};
        }

        std::optional<uint64_t> h;
        if (scalar->tag == BinaryTag::kNull) {
          h = jsonb::ComputeJsonbPathLeafHash(full, BinaryTag::kNull, {});
        } else if (scalar->tag == BinaryTag::kBoolFalse ||
                   scalar->tag == BinaryTag::kBoolTrue) {
          h = jsonb::ComputeJsonbPathLeafHash(full, scalar->tag, {});
        } else if (scalar->tag == BinaryTag::kString) {
          h = jsonb::ComputeJsonbPathLeafHash(full, BinaryTag::kString,
                                              scalar->string_or_bin);
        } else if (scalar->tag == BinaryTag::kNumber) {
          h = jsonb::ComputeJsonbPathScalarHash(full, scalar->string_or_bin);
        }
        if (h.has_value()) {
          JsonPathCboProbeNode out;
          out.kind = JsonPathCboProbeKind::PATH_LEAF_HASH;
          out.path_leaf_hash = *h;
          return out;
        }
        return JsonPathCboProbeNode{};
      }

      case JsonPathOp::LT:
      case JsonPathOp::LTE:
      case JsonPathOp::GT:
      case JsonPathOp::GTE:
      case JsonPathOp::STARTS_WITH:
      case JsonPathOp::LIKE_REGEX: {
        const ExtractedPathInfo info = AnalyzePathChain(impl_, n.left);
        if (!info.valid_doc_path) {
          return JsonPathCboProbeNode{};
        }
        std::vector<std::string_view> full =
            info.rooted_at_dollar ? std::vector<std::string_view>{} : ctx_path;
        full.insert(full.end(), info.keys.begin(), info.keys.end());
        if (full.empty()) {
          return JsonPathCboProbeNode{};
        }
        JsonPathCboProbeNode out;
        out.kind = (n.op == JsonPathOp::STARTS_WITH ||
                    n.op == JsonPathOp::LIKE_REGEX)
                       ? JsonPathCboProbeKind::REGEX_ON_KEY
                       : JsonPathCboProbeKind::RANGE_ON_KEY;
        out.top_key = std::string(full[0]);
        return out;
      }

      default:
        return JsonPathCboProbeNode{};
    }
  }

 private:
  const CompiledJsonPath::Impl& impl_;
  std::optional<std::string_view> vars_jsonb_;
};

}  // namespace

jsonb::GinQueryNode ExtractJsonPathGinQueryPlan(
    GinOpClassKind opclass, bool is_match, const CompiledJsonPath& path,
    std::optional<std::string_view> vars_jsonb, bool silent) {
  const CompiledJsonPath::Impl& impl = path.impl();

  // If `vars_jsonb` is supplied and non-empty, it MUST be a JSON object; if
  // malformed/non-object, fall back so `residual_filter` raises `22023`.
  if (vars_jsonb.has_value() && !vars_jsonb->empty() &&
      static_cast<BinaryTag>(static_cast<uint8_t>((*vars_jsonb)[0])) !=
          BinaryTag::kObject) {
    return MakeFullScan();
  }

  // Unconditional hard-error parity guard: unresolved `$var` and `.datetime()`
  // TZ-immutability errors raise `22023` EVEN when `silent == true`, so rows
  // must never be pruned before `residual_filter` can observe them.
  if (SubtreeMayThrowHardError(impl, impl.root_idx, vars_jsonb)) {
    return MakeFullScan();
  }

  // Exact error-parity guard when `silent == false`: rows pruned by GIN term
  // cursors never execute `residual_filter`, so any error-capable path MUST
  // fall back to `FULL_SCAN_REQUIRED`.
  if (!silent) {
    if (impl.is_strict) {
      return MakeFullScan();
    }
    if (is_match && !impl.is_predicate_root) {
      return MakeFullScan();
    }
    if (SubtreeMayThrowWhenNotSilent(impl, impl.root_idx, vars_jsonb,
                                     /*inside_predicate=*/impl.is_predicate_root)) {
      return MakeFullScan();
    }
  }

  // A predicate root evaluated under `jsonb_path_exists` / `@?` ALWAYS emits a
  // single boolean/null item (`true`, `false`, or `null`), so `exists` returns
  // `true` even on `{}`! Never prune rows for `!is_match && is_predicate_root`.
  if (!is_match && impl.is_predicate_root) {
    return MakeFullScan();
  }

  GinExtractor ex(opclass, impl, vars_jsonb);
  GinQueryNode raw =
      impl.is_predicate_root
          ? ex.ExtractPredicate(impl.root_idx, {}, true, false)
          : ex.ExtractPathExpr(impl.root_idx, {}, true, false);
  return jsonb::SimplifyGinQueryNode(std::move(raw));
}

jsonb::GinQueryNode ExtractJsonPathGinQueryPlan(
    GinOpClassKind opclass, bool is_match, std::string_view path_text,
    std::optional<std::string_view> vars_jsonb, bool silent) {
  auto parsed = ParseJsonPath(path_text);
  if (!parsed.ok()) {
    return MakeFullScan();
  }
  return ExtractJsonPathGinQueryPlan(opclass, is_match, *parsed.value(),
                                     vars_jsonb, silent);
}

JsonPathCboProbeNode ExtractJsonPathCboProbes(
    bool /*is_match*/, const CompiledJsonPath& path,
    std::optional<std::string_view> vars_jsonb) {
  const CompiledJsonPath::Impl& impl = path.impl();
  CboProbeExtractor ex(impl, vars_jsonb);
  return impl.is_predicate_root
             ? ex.ExtractPredicate(impl.root_idx, {}, true)
             : ex.ExtractPathExpr(impl.root_idx, {}, true);
}

}  // namespace rocksql::jsonpath
