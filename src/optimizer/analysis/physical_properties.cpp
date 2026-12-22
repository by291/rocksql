// =============================================================================
// optimizer/analysis/physical_properties.cpp — OrderSpec & PhysicalProperties Engine
// =============================================================================
//
// Implements sound ordering satisfaction (`OrderSatisfies`), top-down required
// order mapping across relational operators, and bottom-up `PhysicalProperties`
// derivation/propagation for Sort elimination, Backward Index Scan
// selection, and MergeJoin ordering alignment.
// =============================================================================

#include "optimizer/analysis/physical_properties.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr_utils.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/rewrites/outer_join_simplify.hpp"

namespace rocksql {
namespace {

// Returns `true` if `expr` is strictly a scan/row-invariant literal or bound
// parameter (`BoundConstantExpr` or `BoundParamExpr`), never a volatile call.
bool IsStrictConstantOrParam(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  return expr->kind == BoundExprKind::CONSTANT ||
         expr->kind == BoundExprKind::PARAM;
}

// Returns `true` iff `expr` is a direct `BoundColumnRefExpr` with a valid
// `ColumnBinding` (strictly NO `BoundCastExpr` wrapper).
const BoundColumnRefExpr* AsDirectValidColRef(const BoundExpr* expr) noexcept {
  if (expr == nullptr || expr->kind != BoundExprKind::COLUMN_REF) {
    return nullptr;
  }
  const auto* ref = static_cast<const BoundColumnRefExpr*>(expr);
  return ref->binding.IsValid() ? ref : nullptr;
}

// Returns the underlying `BoundColumnRefExpr` if `expr` is either a direct
// column ref or a strictly order-preserving lossless widening cast
// (`INT4 -> INT8`), which preserves `<`, `=`, and `NULL` identically.
const BoundColumnRefExpr* AsOrderPreservingValidColRef(
    const BoundExpr* expr) noexcept {
  if (const auto* direct = AsDirectValidColRef(expr)) {
    return direct;
  }
  if (expr != nullptr && expr->kind == BoundExprKind::CAST) {
    const auto& cast = static_cast<const BoundCastExpr&>(*expr);
    if (cast.return_type.id == TypeId::INT8 && cast.arg != nullptr &&
        cast.arg->return_type.id == TypeId::INT4) {
      return AsDirectValidColRef(cast.arg.get());
    }
  }
  return nullptr;
}

// Re-inserts every multi-member equivalence class from `src` whose members map
// via `remap_fn` into `dst` (preserving exact `member_type`).
template <typename RemapFn>
void RemapEquivalenceClasses(const EquivalenceClassSet& src,
                             EquivalenceClassSet* dst, RemapFn&& remap_fn) {
  const std::vector<size_t> class_ids = src.ActiveClassIds();
  for (size_t cid : class_ids) {
    const EquivalenceClass* ec = src.GetClass(cid);
    if (ec == nullptr || ec->members.empty()) {
      continue;
    }

    std::vector<ColumnBinding> mapped_members;
    for (const ColumnBinding& m : ec->members) {
      remap_fn(m, &mapped_members);
    }

    for (size_t i = 1; i < mapped_members.size(); ++i) {
      dst->AddColumnEquality(mapped_members[0], ec->member_type, "",
                             mapped_members[i], ec->member_type, "");
    }
  }
}

// Returns `true` iff `a` and `b` denote strictly order-isomorphic columns
// across `props.eq_classes` and lossless widening-cast `props.order_eq_pairs`.
[[nodiscard]] bool BindingsAreOrderEquivalent(const PhysicalProperties& props,
                                              ColumnBinding a,
                                              ColumnBinding b) noexcept {
  if (!a.IsValid() || !b.IsValid()) {
    return false;
  }
  if (a == b || props.eq_classes.AreEquivalent(a, b)) {
    return true;
  }
  if (props.order_eq_pairs.empty()) {
    return false;
  }

  std::vector<ColumnBinding> visited;
  visited.push_back(a);
  for (size_t idx = 0; idx < visited.size(); ++idx) {
    const ColumnBinding cur = visited[idx];
    for (const auto& [lhs, rhs] : props.order_eq_pairs) {
      ColumnBinding next{};
      if (cur == lhs || props.eq_classes.AreEquivalent(cur, lhs)) {
        next = rhs;
      } else if (cur == rhs || props.eq_classes.AreEquivalent(cur, rhs)) {
        next = lhs;
      } else {
        continue;
      }
      if (next == b || props.eq_classes.AreEquivalent(next, b)) {
        return true;
      }
      bool seen = false;
      for (const ColumnBinding& v : visited) {
        if (v == next || props.eq_classes.AreEquivalent(v, next)) {
          seen = true;
          break;
        }
      }
      if (!seen) {
        visited.push_back(next);
      }
    }
  }
  return false;
}

void AppendUniqueOrderEqPair(
    std::vector<std::pair<ColumnBinding, ColumnBinding>>* dst, ColumnBinding a,
    ColumnBinding b) {
  if (!a.IsValid() || !b.IsValid() || a == b) {
    return;
  }
  for (const auto& [u, v] : *dst) {
    if ((u == a && v == b) || (u == b && v == a)) {
      return;
    }
  }
  dst->emplace_back(a, b);
}

}  // namespace

// =============================================================================
// Sound Order Satisfaction & Equivalence Helpers
// =============================================================================

bool IsBindingConstantInProps(const PhysicalProperties& props,
                              ColumnBinding b) noexcept {
  if (!b.IsValid()) {
    return false;
  }
  if (props.constant_bindings.contains(b)) {
    return true;
  }

  const auto cid = props.eq_classes.FindClassId(b);
  if (cid.has_value()) {
    const EquivalenceClass* ec = props.eq_classes.GetClass(*cid);
    if (ec != nullptr) {
      if (!ec->constants.empty()) {
        return true;
      }
      for (const ColumnBinding& member : ec->members) {
        if (props.constant_bindings.contains(member)) {
          return true;
        }
      }
    }
  }
  if (!props.order_eq_pairs.empty()) {
    for (const ColumnBinding& cb : props.constant_bindings) {
      if (BindingsAreOrderEquivalent(props, b, cb)) {
        return true;
      }
    }
  }
  return false;
}

bool IsBindingNonNullInProps(const PhysicalProperties& props,
                             ColumnBinding b) noexcept {
  if (!b.IsValid()) {
    return false;
  }
  if (props.non_null_bindings.contains(b)) {
    return true;
  }

  const auto cid = props.eq_classes.FindClassId(b);
  if (cid.has_value()) {
    const EquivalenceClass* ec = props.eq_classes.GetClass(*cid);
    if (ec != nullptr) {
      for (const ColumnBinding& member : ec->members) {
        if (props.non_null_bindings.contains(member)) {
          return true;
        }
      }
    }
  }
  if (!props.order_eq_pairs.empty()) {
    for (const ColumnBinding& nb : props.non_null_bindings) {
      if (BindingsAreOrderEquivalent(props, b, nb)) {
        return true;
      }
    }
  }
  return false;
}

bool OrderSatisfies(const PhysicalProperties& provided,
                    const OrderSpec& required) noexcept {
  if (required.Empty()) {
    return true;
  }

  // Track already-matched required keys so duplicate or EC-equivalent trailing
  // tie-breakers (`ORDER BY a ASC, a DESC` or `ORDER BY a, b` under `a = b`)
  // are recognized as functionally determined by the earlier key.
  std::vector<ColumnBinding> matched_keys;
  matched_keys.reserve(required.keys.size());

  auto already_matched = [&](ColumnBinding b) noexcept -> bool {
    for (const ColumnBinding& prev : matched_keys) {
      if (BindingsAreOrderEquivalent(provided, prev, b)) {
        return true;
      }
    }
    return false;
  };

  const size_t strict_end =
      std::min(required.strict_prefix_count, required.keys.size());

  size_t prov_idx = 0;
  for (size_t req_i = 0; req_i < strict_end; ++req_i) {
    const OrderKey& req = required.keys[req_i];
    if (!req.binding.IsValid()) {
      return false;
    }

    // Constant keys and keys equivalent to an earlier matched required key
    // cannot distinguish any two rows that tied on preceding keys.
    if (IsBindingConstantInProps(provided, req.binding) ||
        already_matched(req.binding)) {
      continue;
    }

    // Skip constant keys and keys EC-equivalent to an earlier matched key in
    // the provided stream (`WHERE a = b ORDER BY a, c` on `PK(a, b, c)`).
    while (prov_idx < provided.order.keys.size() &&
           (IsBindingConstantInProps(provided,
                                     provided.order.keys[prov_idx].binding) ||
            already_matched(provided.order.keys[prov_idx].binding))) {
      ++prov_idx;
    }

    if (prov_idx >= provided.order.keys.size()) {
      return false;
    }

    const OrderKey& prov = provided.order.keys[prov_idx];
    const bool binding_matches =
        BindingsAreOrderEquivalent(provided, prov.binding, req.binding);
    if (!binding_matches) {
      return false;
    }

    if (prov.is_desc != req.is_desc) {
      return false;
    }

    // `NULLS FIRST` vs `NULLS LAST` only matters when NULL values can actually
    // appear in this column; provably non-NULL columns ignore NULL placement.
    const bool nulls_match = (prov.nulls_first == req.nulls_first) ||
                             IsBindingNonNullInProps(provided, req.binding) ||
                             IsBindingNonNullInProps(provided, prov.binding);
    if (!nulls_match) {
      return false;
    }

    matched_keys.push_back(req.binding);
    ++prov_idx;
  }

  // Optional unordered grouping tail `[strict_end, required.keys.size())`
  // pushed by `StreamAgg` / `SortedDistinct`: remaining distinct non-constant
  // keys may match the next non-constant provided keys in ANY permutation,
  // ANY direction, and ANY NULL placement.
  if (strict_end < required.keys.size()) {
    std::vector<ColumnBinding> remaining_tail;
    remaining_tail.reserve(required.keys.size() - strict_end);
    for (size_t req_i = strict_end; req_i < required.keys.size(); ++req_i) {
      const ColumnBinding b = required.keys[req_i].binding;
      if (!b.IsValid()) {
        return false;
      }
      if (IsBindingConstantInProps(provided, b) || already_matched(b)) {
        continue;
      }
      bool dup = false;
      for (const ColumnBinding& existing : remaining_tail) {
        if (BindingsAreOrderEquivalent(provided, existing, b)) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        remaining_tail.push_back(b);
      }
    }

    while (!remaining_tail.empty()) {
      while (prov_idx < provided.order.keys.size() &&
             (IsBindingConstantInProps(provided,
                                       provided.order.keys[prov_idx].binding) ||
              already_matched(provided.order.keys[prov_idx].binding))) {
        ++prov_idx;
      }
      if (prov_idx >= provided.order.keys.size()) {
        return false;
      }

      const ColumnBinding prov_b = provided.order.keys[prov_idx].binding;
      size_t found_idx = remaining_tail.size();
      for (size_t i = 0; i < remaining_tail.size(); ++i) {
        if (BindingsAreOrderEquivalent(provided, remaining_tail[i], prov_b)) {
          found_idx = i;
          break;
        }
      }
      if (found_idx == remaining_tail.size()) {
        return false;
      }

      matched_keys.push_back(remaining_tail[found_idx]);
      remaining_tail.erase(remaining_tail.begin() +
                           static_cast<std::ptrdiff_t>(found_idx));
      ++prov_idx;
    }
  }

  return true;
}

bool WindowOrderSatisfied(
    const PhysicalProperties& provided,
    const std::vector<std::unique_ptr<BoundExpr>>& partition_by,
    const std::vector<BoundOrderByItem>& order_by) noexcept {
  if (partition_by.empty() && order_by.empty()) {
    return true;
  }

  // Extract distinct non-constant direct column bindings from `partition_by`.
  std::vector<ColumnBinding> remaining_part;
  remaining_part.reserve(partition_by.size());
  for (const auto& expr : partition_by) {
    if (IsStrictConstantOrParam(expr.get())) {
      continue;
    }
    const auto* ref = AsDirectValidColRef(expr.get());
    if (ref == nullptr) {
      return false;
    }
    if (IsBindingConstantInProps(provided, ref->binding)) {
      continue;
    }
    bool dup = false;
    for (const ColumnBinding& existing : remaining_part) {
      if (BindingsAreOrderEquivalent(provided, existing, ref->binding)) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      remaining_part.push_back(ref->binding);
    }
  }

  // Convert `order_by` into direct column `OrderSpec` (fails on computed expr).
  auto ord_spec = OrderSpecFromOrderByItems(order_by);
  if (!ord_spec.has_value()) {
    return false;
  }

  std::vector<ColumnBinding> matched_keys;
  matched_keys.reserve(remaining_part.size() + ord_spec->keys.size());

  auto already_matched = [&](ColumnBinding b) noexcept -> bool {
    for (const ColumnBinding& prev : matched_keys) {
      if (BindingsAreOrderEquivalent(provided, prev, b)) {
        return true;
      }
    }
    return false;
  };

  size_t prov_idx = 0;

  // Phase A: Match every distinct non-constant partition key in ANY
  // permutation, ANY sort direction, and ANY NULL placement.
  while (!remaining_part.empty()) {
    while (prov_idx < provided.order.keys.size() &&
           (IsBindingConstantInProps(provided,
                                     provided.order.keys[prov_idx].binding) ||
            already_matched(provided.order.keys[prov_idx].binding))) {
      ++prov_idx;
    }
    if (prov_idx >= provided.order.keys.size()) {
      return false;
    }

    const ColumnBinding prov_b = provided.order.keys[prov_idx].binding;
    size_t found_idx = remaining_part.size();
    for (size_t i = 0; i < remaining_part.size(); ++i) {
      if (BindingsAreOrderEquivalent(provided, remaining_part[i], prov_b)) {
        found_idx = i;
        break;
      }
    }
    if (found_idx == remaining_part.size()) {
      return false;
    }

    matched_keys.push_back(remaining_part[found_idx]);
    remaining_part.erase(remaining_part.begin() +
                         static_cast<std::ptrdiff_t>(found_idx));
    ++prov_idx;
  }

  // Phase B: Match `order_by` keys in exact order, direction, and NULL order
  // (ignoring NULL order on provably non-NULL columns, and skipping keys
  // already constant or fixed by `matched_keys`).
  for (const OrderKey& req : ord_spec->keys) {
    if (!req.binding.IsValid()) {
      return false;
    }
    if (IsBindingConstantInProps(provided, req.binding) ||
        already_matched(req.binding)) {
      continue;
    }

    while (prov_idx < provided.order.keys.size() &&
           (IsBindingConstantInProps(provided,
                                     provided.order.keys[prov_idx].binding) ||
            already_matched(provided.order.keys[prov_idx].binding))) {
      ++prov_idx;
    }
    if (prov_idx >= provided.order.keys.size()) {
      return false;
    }

    const OrderKey& prov = provided.order.keys[prov_idx];
    const bool binding_matches =
        BindingsAreOrderEquivalent(provided, prov.binding, req.binding);
    if (!binding_matches || prov.is_desc != req.is_desc) {
      return false;
    }

    const bool nulls_match = (prov.nulls_first == req.nulls_first) ||
                             IsBindingNonNullInProps(provided, req.binding) ||
                             IsBindingNonNullInProps(provided, prov.binding);
    if (!nulls_match) {
      return false;
    }

    matched_keys.push_back(req.binding);
    ++prov_idx;
  }

  return true;
}

OrderSpec BuildWindowRequiredOrder(
    uint64_t window_table_index,
    const std::vector<std::unique_ptr<BoundExpr>>& partition_by,
    const std::vector<BoundOrderByItem>& order_by,
    const OrderSpec& parent_req) {
  // Unpartitioned, unordered `OVER ()` imposes no order of its own and
  // preserves child row order verbatim, so forward `parent_req` when it
  // references only child columns.
  if (partition_by.empty() && order_by.empty()) {
    for (const OrderKey& k : parent_req.keys) {
      if (k.binding.table_index == window_table_index) {
        return {};
      }
    }
    return parent_req;
  }

  std::vector<ColumnBinding> part_bindings;
  part_bindings.reserve(partition_by.size());
  for (const auto& expr : partition_by) {
    if (IsStrictConstantOrParam(expr.get())) {
      continue;
    }
    const auto* ref = AsDirectValidColRef(expr.get());
    if (ref == nullptr) {
      return {};
    }
    if (std::find(part_bindings.begin(), part_bindings.end(), ref->binding) ==
        part_bindings.end()) {
      part_bindings.push_back(ref->binding);
    }
  }

  auto ord_spec = OrderSpecFromOrderByItems(order_by);
  if (!ord_spec.has_value()) {
    return {};
  }

  OrderSpec req;
  req.keys.reserve(part_bindings.size() + ord_spec->keys.size());

  // First emit any `partition_by` keys that appear as a leading prefix of
  // `parent_req` (preserving parent direction/NULL order for free outer Sort
  // elimination), then emit remaining partition keys as `ASC NULLS LAST`.
  std::vector<bool> emitted(part_bindings.size(), false);
  for (const OrderKey& pk : parent_req.keys) {
    auto it = std::find(part_bindings.begin(), part_bindings.end(), pk.binding);
    if (it == part_bindings.end()) {
      break;
    }
    const size_t idx = static_cast<size_t>(it - part_bindings.begin());
    if (!emitted[idx]) {
      emitted[idx] = true;
      req.keys.push_back(pk);
    }
  }
  for (size_t i = 0; i < part_bindings.size(); ++i) {
    if (!emitted[i]) {
      req.keys.push_back(OrderKey{part_bindings[i], /*is_desc=*/false,
                                  /*nulls_first=*/false});
    }
  }

  for (const OrderKey& ok : ord_spec->keys) {
    bool already = false;
    for (const OrderKey& prev : req.keys) {
      if (prev.binding == ok.binding) {
        already = true;
        break;
      }
    }
    if (!already) {
      req.keys.push_back(ok);
    }
  }

  return req;
}

// =============================================================================
// Top-Down Required Order Conversion & Mapping
// =============================================================================

std::optional<OrderSpec> OrderSpecFromOrderByItems(
    const std::vector<BoundOrderByItem>& items) {
  OrderSpec spec;
  spec.keys.reserve(items.size());

  for (const BoundOrderByItem& item : items) {
    if (const auto* ref = AsDirectValidColRef(item.expr.get())) {
      spec.keys.push_back(
          OrderKey{ref->binding, item.is_desc, item.nulls_first});
      continue;
    }

    // Constant literal or parameter `ORDER BY` items sort all rows identically
    // and impose no ordering constraint on the input stream.
    if (IsStrictConstantOrParam(item.expr.get())) {
      continue;
    }

    // Any computed expression (`a + 1`, cast, function call) cannot be
    // satisfied purely by column ordering.
    return std::nullopt;
  }

  return spec;
}

OrderSpec MapRequiredOrderThroughProjection(const LogicalProjection& proj,
                                            const OrderSpec& required) {
  if (required.Empty()) {
    return {};
  }

  ankerl::unordered_dense::map<ColumnBinding, size_t> out_pos;
  out_pos.reserve(proj.bindings.size());
  for (size_t i = 0; i < proj.bindings.size(); ++i) {
    if (proj.bindings[i].IsValid()) {
      out_pos.emplace(proj.bindings[i], i);
    }
  }

  OrderSpec child_req;
  child_req.keys.reserve(required.keys.size());
  size_t mapped_strict = 0;

  for (size_t i = 0; i < required.keys.size(); ++i) {
    const OrderKey& req = required.keys[i];
    const auto it = out_pos.find(req.binding);
    if (it == out_pos.end() || it->second >= proj.expressions.size()) {
      return {};
    }

    const BoundExpr* expr = proj.expressions[it->second].get();
    if (const auto* ref = AsDirectValidColRef(expr)) {
      child_req.keys.push_back(
          OrderKey{ref->binding, req.is_desc, req.nulls_first});
      if (i < required.strict_prefix_count) {
        ++mapped_strict;
      }
      continue;
    }

    if (IsStrictConstantOrParam(expr)) {
      continue;
    }

    // Required key maps to a non-column computed expression: child ordering
    // cannot eliminate the enclosing Sort, so return an empty requirement.
    return {};
  }

  if (required.strict_prefix_count < required.keys.size()) {
    child_req.strict_prefix_count = mapped_strict;
  }

  return child_req;
}

OrderSpec MapRequiredOrderThroughSubquery(const LogicalSubquery& sub,
                                          const OrderSpec& required) {
  if (required.Empty() || sub.children.empty() || sub.children[0] == nullptr) {
    return {};
  }

  const auto& child_bindings = sub.children[0]->bindings;
  const size_t n = std::min(sub.bindings.size(), child_bindings.size());

  ankerl::unordered_dense::map<ColumnBinding, ColumnBinding> sub_to_child;
  sub_to_child.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (sub.bindings[i].IsValid() && child_bindings[i].IsValid()) {
      sub_to_child.emplace(sub.bindings[i], child_bindings[i]);
    }
  }

  OrderSpec child_req;
  child_req.keys.reserve(required.keys.size());
  child_req.strict_prefix_count = required.strict_prefix_count;
  for (const OrderKey& req : required.keys) {
    const auto it = sub_to_child.find(req.binding);
    if (it == sub_to_child.end()) {
      return {};
    }
    child_req.keys.push_back(
        OrderKey{it->second, req.is_desc, req.nulls_first});
  }

  return child_req;
}

OrderSpec MapRequiredOrderThroughInljOuter(
    const OrderSpec& required,
    const std::vector<ColumnBinding>& outer_bindings) {
  if (required.Empty() || outer_bindings.empty()) {
    return {};
  }

  ankerl::unordered_dense::set<ColumnBinding> outer_set(outer_bindings.begin(),
                                                        outer_bindings.end());

  for (const OrderKey& req : required.keys) {
    if (!outer_set.contains(req.binding)) {
      return {};
    }
  }

  return required;
}

// =============================================================================
// Bottom-Up Property Derivation & Propagation
// =============================================================================

PhysicalProperties DeriveSeqScanProperties(const LogicalGet& get,
                                           StorageFormat scan_format) {
  PhysicalProperties props;
  if (get.table == nullptr) {
    return props;
  }

  const TableCatalogEntry& table = *get.table;
  const size_t n =
      std::min(get.projected_col_indices.size(), get.bindings.size());

  ankerl::unordered_dense::map<uint32_t, ColumnBinding> col_to_binding;
  col_to_binding.reserve(n);

  ankerl::unordered_dense::set<uint32_t> pk_col_set(
      table.pk_col_indices.begin(), table.pk_col_indices.end());

  for (size_t i = 0; i < n; ++i) {
    const uint32_t col_idx = get.projected_col_indices[i];
    const ColumnBinding binding = get.bindings[i];
    if (!binding.IsValid()) {
      continue;
    }

    col_to_binding.emplace(col_idx, binding);

    const bool is_pk = pk_col_set.contains(col_idx);
    const bool is_not_null = is_pk || (col_idx < table.columns.size() &&
                                       !table.columns[col_idx].nullable);
    if (is_not_null) {
      props.non_null_bindings.insert(binding);
    }
  }

  // `ROW_ROCKSDB` iterates `[0x01][table_id]` in ascending MemComparable PK
  // byte order across RocksDB and `TxnWriteBuffer`. `COLUMNAR_PAX` RowGroups
  // are append/flush ordered and MUST NEVER claim PK ordering.
  if (scan_format == StorageFormat::ROW_ROCKSDB && !table.has_hidden_rowid &&
      !table.pk_col_indices.empty()) {
    for (uint32_t pk_col : table.pk_col_indices) {
      const auto it = col_to_binding.find(pk_col);
      if (it == col_to_binding.end()) {
        break;
      }
      props.order.keys.push_back(
          OrderKey{it->second, /*is_desc=*/false, /*nulls_first=*/false});
    }
  }

  return props;
}

PhysicalProperties DeriveMultiIndexScanProperties(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const std::vector<ColumnBinding>& bindings) {
  PhysicalProperties props;
  const size_t n = std::min(projected_col_indices.size(), bindings.size());

  ankerl::unordered_dense::map<uint32_t, ColumnBinding> col_to_binding;
  col_to_binding.reserve(n);
  ankerl::unordered_dense::set<uint32_t> pk_col_set(
      table.pk_col_indices.begin(), table.pk_col_indices.end());

  for (size_t i = 0; i < n; ++i) {
    const uint32_t col_idx = projected_col_indices[i];
    const ColumnBinding binding = bindings[i];
    if (!binding.IsValid()) {
      continue;
    }
    col_to_binding.emplace(col_idx, binding);

    const bool is_pk = pk_col_set.contains(col_idx);
    const bool is_not_null = is_pk || (col_idx < table.columns.size() &&
                                       !table.columns[col_idx].nullable);
    if (is_not_null) {
      props.non_null_bindings.insert(binding);
    }
  }

  // Both PK-merge (`merged_pk_keys_` sorted in MemComparable ascending PK byte
  // order) and `work_mem` fallback (`PhysicalSeqScan` ascending table prefix)
  // emit rows strictly ordered by `(pk_col_1 ASC NULLS LAST, ...)`.
  if (!table.has_hidden_rowid && !table.pk_col_indices.empty()) {
    for (uint32_t pk_col : table.pk_col_indices) {
      const auto it = col_to_binding.find(pk_col);
      if (it == col_to_binding.end()) {
        break;
      }
      props.order.keys.push_back(
          OrderKey{it->second, /*is_desc=*/false, /*nulls_first=*/false});
    }
  }

  return props;
}

PhysicalProperties DeriveIndexScanProperties(
    const TableCatalogEntry& table, const IndexScanSpec& spec,
    const std::vector<uint32_t>& projected_col_indices,
    const std::vector<ColumnBinding>& bindings) {
  PhysicalProperties props;
  const size_t n = std::min(projected_col_indices.size(), bindings.size());

  ankerl::unordered_dense::map<uint32_t, ColumnBinding> col_to_binding;
  col_to_binding.reserve(n);

  ankerl::unordered_dense::set<uint32_t> pk_col_set(
      table.pk_col_indices.begin(), table.pk_col_indices.end());

  for (size_t i = 0; i < n; ++i) {
    const uint32_t col_idx = projected_col_indices[i];
    const ColumnBinding binding = bindings[i];
    if (!binding.IsValid()) {
      continue;
    }

    col_to_binding.emplace(col_idx, binding);

    const bool is_pk = pk_col_set.contains(col_idx);
    const bool is_not_null = is_pk || (col_idx < table.columns.size() &&
                                       !table.columns[col_idx].nullable);
    if (is_not_null) {
      props.non_null_bindings.insert(binding);
    }
  }

  if (spec.ranges.empty()) {
    return props;
  }

  const bool is_backward = (spec.scan_direction == ScanDirection::BACKWARD);
  const bool single_range = (spec.ranges.size() == 1);

  // Build ordered key-column list `(col_idx, key_is_desc)` plus whether the
  // scan touches only a single contiguous ordering partition.
  struct KeyColMeta {
    uint32_t col_idx = 0;
    bool is_desc = false;
  };
  std::vector<KeyColMeta> key_cols;
  size_t index_key_count = 0;
  bool is_single_col_unique = false;

  if (!spec.index.has_value()) {
    if (table.has_hidden_rowid || table.pk_col_indices.empty()) {
      return props;
    }
    key_cols.reserve(table.pk_col_indices.size());
    for (uint32_t pk_col : table.pk_col_indices) {
      key_cols.push_back(KeyColMeta{pk_col, /*is_desc=*/false});
    }
    index_key_count = key_cols.size();
  } else {
    const IndexCatalogEntry& idx = *spec.index;
    if (idx.key_columns.empty()) {
      return props;
    }
    index_key_count = idx.key_columns.size();
    is_single_col_unique = idx.is_unique && (index_key_count == 1);

    // Check multi-column unique index NULL-partition safety: when `idx` has
    // >= 2 key columns and is unique, entries with ANY NULL key live in `0x00`
    // while all-non-NULL entries live in `0x01`, interleaving leading key
    // values across partitions. Only expose ordering if `0x00` is provably
    // untouched (all columns catalog `NOT NULL`, or every range constrains all
    // key columns).
    if (idx.is_unique && index_key_count > 1) {
      bool all_catalog_not_null = true;
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (kc.is_expression || kc.col_idx >= table.columns.size() ||
            table.columns[kc.col_idx].nullable) {
          all_catalog_not_null = false;
          break;
        }
      }

      bool all_ranges_full_prefix = true;
      for (const IndexScanRange& rng : spec.ranges) {
        const size_t matched =
            rng.eq_prefix_exprs.size() +
            ((rng.range_low.has_value() || rng.range_high.has_value() ||
              rng.exclude_range_col_nulls)
                 ? 1u
                 : 0u);
        if (matched < index_key_count) {
          all_ranges_full_prefix = false;
          break;
        }
      }

      if (!all_catalog_not_null && !all_ranges_full_prefix) {
        // Still record single-range constant/non-NULL prefix bindings below,
        // but conservatively leave `props.order` empty.
        if (single_range) {
          const IndexScanRange& rng = spec.ranges[0];
          for (size_t i = 0;
               i < rng.eq_prefix_exprs.size() && i < index_key_count; ++i) {
            if (idx.key_columns[i].is_expression) {
              continue;
            }
            if (const auto it = col_to_binding.find(idx.key_columns[i].col_idx);
                it != col_to_binding.end()) {
              props.constant_bindings.insert(it->second);
              props.non_null_bindings.insert(it->second);
            }
          }
          if ((rng.range_low.has_value() || rng.range_high.has_value() ||
               rng.exclude_range_col_nulls) &&
              rng.eq_prefix_exprs.size() < index_key_count &&
              !idx.key_columns[rng.eq_prefix_exprs.size()].is_expression) {
            const uint32_t rcol =
                idx.key_columns[rng.eq_prefix_exprs.size()].col_idx;
            if (const auto it = col_to_binding.find(rcol);
                it != col_to_binding.end()) {
              props.non_null_bindings.insert(it->second);
            }
          }
        }
        return props;
      }
    }

    ankerl::unordered_dense::set<uint32_t> seen_cols;
    key_cols.reserve(index_key_count + table.pk_col_indices.size());
    for (const IndexColumnDef& kc : idx.key_columns) {
      if (kc.is_expression) {
        // Expression keys do not correspond to any base-table ColumnBinding;
        // use `UINT32_MAX` so `col_to_binding.find` never aliases column 0.
        key_cols.push_back(KeyColMeta{UINT32_MAX, kc.is_desc});
      } else {
        key_cols.push_back(KeyColMeta{kc.col_idx, kc.is_desc});
        seen_cols.insert(kc.col_idx);
      }
    }

    // Non-unique secondary indexes always append user PK columns in ascending
    // MemComparable byte order as deterministic tie-breakers.
    if (!idx.is_unique && !table.has_hidden_rowid) {
      for (uint32_t pk_col : table.pk_col_indices) {
        if (seen_cols.insert(pk_col).second) {
          key_cols.push_back(KeyColMeta{pk_col, /*is_desc=*/false});
        }
      }
    }
  }

  // Record equality-prefix constants (single-range) and non-NULL guarantees
  // (every range constraining a key column guarantees all emitted rows have a
  // non-NULL value in that column).
  size_t single_range_eq_len = 0;
  if (single_range) {
    const IndexScanRange& rng = spec.ranges[0];
    single_range_eq_len = std::min(rng.eq_prefix_exprs.size(), index_key_count);
    for (size_t i = 0; i < single_range_eq_len; ++i) {
      if (const auto it = col_to_binding.find(key_cols[i].col_idx);
          it != col_to_binding.end()) {
        props.constant_bindings.insert(it->second);
        props.non_null_bindings.insert(it->second);
      }
    }
    if ((rng.range_low.has_value() || rng.range_high.has_value() ||
         rng.exclude_range_col_nulls) &&
        rng.eq_prefix_exprs.size() < index_key_count) {
      const uint32_t rcol = key_cols[rng.eq_prefix_exprs.size()].col_idx;
      if (const auto it = col_to_binding.find(rcol);
          it != col_to_binding.end()) {
        props.non_null_bindings.insert(it->second);
      }
    }
  } else {
    size_t min_constrained = index_key_count;
    for (const IndexScanRange& rng : spec.ranges) {
      const size_t constrained =
          rng.eq_prefix_exprs.size() +
          ((rng.range_low.has_value() || rng.range_high.has_value() ||
            rng.exclude_range_col_nulls)
               ? 1u
               : 0u);
      min_constrained = std::min(min_constrained, constrained);
    }
    for (size_t i = 0; i < min_constrained; ++i) {
      if (const auto it = col_to_binding.find(key_cols[i].col_idx);
          it != col_to_binding.end()) {
        props.non_null_bindings.insert(it->second);
      }
    }
  }

  // Emit `OrderKey`s for the maximal leading prefix of `key_cols`.
  // If a leading key column was pruned from `projected_col_indices` ONLY
  // because it is pinned to a single constant value (`i < single_range_eq_len`),
  // skip it without breaking the ordering chain (`WHERE a = 5 ORDER BY b`).
  for (size_t i = 0; i < key_cols.size(); ++i) {
    const auto it = col_to_binding.find(key_cols[i].col_idx);
    if (it == col_to_binding.end()) {
      if (single_range && i < single_range_eq_len) {
        continue;
      }
      break;
    }

    const bool eff_is_desc = key_cols[i].is_desc ^ is_backward;
    bool eff_nulls_first = eff_is_desc;
    if (is_single_col_unique && i == 0 && spec.unique_nulls_first.has_value()) {
      eff_nulls_first = *spec.unique_nulls_first;
    }

    props.order.keys.push_back(
        OrderKey{it->second, eff_is_desc, eff_nulls_first});
  }

  return props;
}

PhysicalProperties PropagateFilterProperties(
    const PhysicalProperties& child_props, const BoundExpr* predicate) {
  PhysicalProperties props = child_props;
  if (predicate == nullptr) {
    return props;
  }

  std::vector<const BoundExpr*> conjuncts;
  CollectAndConjuncts(predicate, &conjuncts);

  for (const BoundExpr* c : conjuncts) {
    if (c == nullptr) {
      continue;
    }

    // 1. Direct equality facts:
    //      - `col = const/param` -> `constant_bindings` + `non_null_bindings`
    //      - `col_a = col_b` (same exact type) -> `eq_classes` + both non-NULL
    if (c->kind == BoundExprKind::BINARY) {
      const auto& bin = static_cast<const BoundBinaryExpr&>(*c);
      if (bin.op == BinaryOp::EQ && bin.left != nullptr &&
          bin.right != nullptr) {
        const auto* l_col = AsDirectValidColRef(bin.left.get());
        const auto* r_col = AsDirectValidColRef(bin.right.get());

        if (l_col != nullptr && r_col != nullptr) {
          if (l_col->return_type == r_col->return_type) {
            props.eq_classes.AddPredicateEquality(*c);
          }
          props.non_null_bindings.insert(l_col->binding);
          props.non_null_bindings.insert(r_col->binding);
        } else if (l_col != nullptr &&
                   IsStrictConstantOrParam(bin.right.get())) {
          props.constant_bindings.insert(l_col->binding);
          props.non_null_bindings.insert(l_col->binding);
          if (bin.right->kind == BoundExprKind::CONSTANT) {
            props.eq_classes.AddPredicateEquality(*c);
          }
        } else if (r_col != nullptr &&
                   IsStrictConstantOrParam(bin.left.get())) {
          props.constant_bindings.insert(r_col->binding);
          props.non_null_bindings.insert(r_col->binding);
          if (bin.left->kind == BoundExprKind::CONSTANT) {
            props.eq_classes.AddPredicateEquality(*c);
          }
        }
      }
    }

    // 2. 3VL null-rejection: any single column whose NULL value guarantees `c`
    //    cannot evaluate to `TRUE` is provably non-NULL after this filter.
    ankerl::unordered_dense::set<ColumnBinding> refs;
    CollectReferencedBindings(c, &refs);
    for (const ColumnBinding& b : refs) {
      if (!b.IsValid() || props.non_null_bindings.contains(b)) {
        continue;
      }
      const ankerl::unordered_dense::set<ColumnBinding> single_target{b};
      if (RejectsNulls(*c, single_target)) {
        props.non_null_bindings.insert(b);
      }
    }
  }

  return props;
}

PhysicalProperties PropagateProjectionProperties(
    const PhysicalProperties& child_props, const LogicalProjection& proj) {
  PhysicalProperties out;
  const size_t n = std::min(proj.expressions.size(), proj.bindings.size());

  // Map each child `ColumnBinding` -> list of projected output bindings that
  // pass it through verbatim (`BoundColumnRefExpr`), along with its type.
  struct OutputMapping {
    ColumnBinding out_binding;
    LogicalType type{TypeId::INVALID};
  };
  ankerl::unordered_dense::map<ColumnBinding, std::vector<OutputMapping>>
      child_to_outs;

  for (size_t i = 0; i < n; ++i) {
    const ColumnBinding out_b = proj.bindings[i];
    const BoundExpr* expr = proj.expressions[i].get();
    if (!out_b.IsValid() || expr == nullptr) {
      continue;
    }

    if (const auto* ref = AsDirectValidColRef(expr)) {
      child_to_outs[ref->binding].push_back(
          OutputMapping{out_b, ref->return_type});

      if (IsBindingConstantInProps(child_props, ref->binding)) {
        out.constant_bindings.insert(out_b);
      }
      if (IsBindingNonNullInProps(child_props, ref->binding)) {
        out.non_null_bindings.insert(out_b);
      }
    } else if (IsStrictConstantOrParam(expr)) {
      out.constant_bindings.insert(out_b);
      if (expr->kind == BoundExprKind::CONSTANT &&
          !static_cast<const BoundConstantExpr&>(*expr).value.IsNull()) {
        out.non_null_bindings.insert(out_b);
      }
    }
  }

  // Merge duplicate projections of the same child column (`SELECT a AS x, a AS y`)
  // into `out.eq_classes` so ordering on either alias satisfies the other.
  for (const auto& [child_b, outs] : child_to_outs) {
    (void)child_b;
    for (size_t i = 1; i < outs.size(); ++i) {
      out.eq_classes.AddColumnEquality(outs[0].out_binding, outs[0].type, "",
                                       outs[i].out_binding, outs[i].type, "");
    }
  }

  // Remap existing multi-column equivalence classes from `child_props`.
  RemapEquivalenceClasses(
      child_props.eq_classes, &out.eq_classes,
      [&](ColumnBinding child_b, std::vector<ColumnBinding>* dst_members) {
        if (const auto it = child_to_outs.find(child_b);
            it != child_to_outs.end()) {
          for (const OutputMapping& om : it->second) {
            dst_members->push_back(om.out_binding);
          }
        }
      });

  // Remap lossless widening order-equivalence pairs into projected space.
  for (const auto& [lhs, rhs] : child_props.order_eq_pairs) {
    const auto lit = child_to_outs.find(lhs);
    const auto rit = child_to_outs.find(rhs);
    if (lit != child_to_outs.end() && !lit->second.empty() &&
        rit != child_to_outs.end() && !rit->second.empty()) {
      AppendUniqueOrderEqPair(&out.order_eq_pairs, lit->second[0].out_binding,
                              rit->second[0].out_binding);
    }
  }

  // Map `child_props.order` forward through projected columns (including EC
  // equivalents and lossless widening-cast order-equivalent aliases if the
  // original key column was pruned in favor of an equal column, and skipping
  // pruned constant keys cleanly).
  for (const OrderKey& k : child_props.order.keys) {
    std::optional<ColumnBinding> mapped_out;

    if (const auto it = child_to_outs.find(k.binding);
        it != child_to_outs.end() && !it->second.empty()) {
      mapped_out = it->second[0].out_binding;
    } else if (const auto cid = child_props.eq_classes.FindClassId(k.binding);
               cid.has_value()) {
      if (const EquivalenceClass* ec = child_props.eq_classes.GetClass(*cid)) {
        for (const ColumnBinding& member : ec->members) {
          if (const auto mit = child_to_outs.find(member);
              mit != child_to_outs.end() && !mit->second.empty()) {
            mapped_out = mit->second[0].out_binding;
            break;
          }
        }
      }
    }
    if (!mapped_out.has_value() && !child_props.order_eq_pairs.empty()) {
      for (const auto& [child_b, outs] : child_to_outs) {
        if (!outs.empty() &&
            BindingsAreOrderEquivalent(child_props, k.binding, child_b)) {
          mapped_out = outs[0].out_binding;
          break;
        }
      }
    }

    if (mapped_out.has_value()) {
      out.order.keys.push_back(OrderKey{*mapped_out, k.is_desc, k.nulls_first});
      continue;
    }

    if (IsBindingConstantInProps(child_props, k.binding)) {
      continue;
    }

    // An unprojected non-constant key breaks the sort prefix chain.
    break;
  }

  return out;
}

PhysicalProperties PropagateSubqueryProperties(
    const PhysicalProperties& child_props, const LogicalSubquery& sub) {
  PhysicalProperties out;
  if (sub.children.empty() || sub.children[0] == nullptr) {
    return out;
  }

  const auto& child_bindings = sub.children[0]->bindings;
  const size_t n = std::min(sub.bindings.size(), child_bindings.size());

  ankerl::unordered_dense::map<ColumnBinding, ColumnBinding> child_to_sub;
  child_to_sub.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (child_bindings[i].IsValid() && sub.bindings[i].IsValid()) {
      child_to_sub.emplace(child_bindings[i], sub.bindings[i]);
    }
  }

  for (const ColumnBinding& cb : child_props.constant_bindings) {
    if (const auto it = child_to_sub.find(cb); it != child_to_sub.end()) {
      out.constant_bindings.insert(it->second);
    }
  }

  for (const ColumnBinding& cb : child_props.non_null_bindings) {
    if (const auto it = child_to_sub.find(cb); it != child_to_sub.end()) {
      out.non_null_bindings.insert(it->second);
    }
  }

  RemapEquivalenceClasses(
      child_props.eq_classes, &out.eq_classes,
      [&](ColumnBinding child_b, std::vector<ColumnBinding>* dst_members) {
        if (const auto it = child_to_sub.find(child_b);
            it != child_to_sub.end()) {
          dst_members->push_back(it->second);
        }
      });

  for (const auto& [lhs, rhs] : child_props.order_eq_pairs) {
    const auto lit = child_to_sub.find(lhs);
    const auto rit = child_to_sub.find(rhs);
    if (lit != child_to_sub.end() && rit != child_to_sub.end()) {
      AppendUniqueOrderEqPair(&out.order_eq_pairs, lit->second, rit->second);
    }
  }

  for (const OrderKey& k : child_props.order.keys) {
    if (const auto it = child_to_sub.find(k.binding);
        it != child_to_sub.end()) {
      out.order.keys.push_back(OrderKey{it->second, k.is_desc, k.nulls_first});
      continue;
    }
    if (!child_props.order_eq_pairs.empty()) {
      bool remapped = false;
      for (const auto& [child_b, sub_b] : child_to_sub) {
        if (BindingsAreOrderEquivalent(child_props, k.binding, child_b)) {
          out.order.keys.push_back(OrderKey{sub_b, k.is_desc, k.nulls_first});
          remapped = true;
          break;
        }
      }
      if (remapped) {
        continue;
      }
    }
    if (IsBindingConstantInProps(child_props, k.binding)) {
      continue;
    }
    break;
  }

  return out;
}

PhysicalProperties PropagateInljProperties(
    const PhysicalProperties& outer_props, JoinType join_type) {
  // INLJ always iterates its outer child strictly in outer arrival order
  // (`INNER`, `LEFT`, `SEMI`, `ANTI`, and `RIGHT` lowered as flipped `LEFT`).
  // Inner-side properties are intentionally NOT merged here: for `LEFT` INLJ
  // inner columns can become NULL-padded (so neither `non_null_bindings`,
  // `constant_bindings`, nor cross-side `eq_classes` may include inner cols).
  if (join_type == JoinType::FULL || join_type == JoinType::CROSS) {
    return {};
  }
  return outer_props;
}

PhysicalProperties DeriveSortProperties(
    const PhysicalProperties& child_props,
    const std::vector<BoundOrderByItem>& order_by) {
  PhysicalProperties out;
  out.eq_classes = child_props.eq_classes;
  out.order_eq_pairs = child_props.order_eq_pairs;
  out.constant_bindings = child_props.constant_bindings;
  out.non_null_bindings = child_props.non_null_bindings;

  for (const BoundOrderByItem& item : order_by) {
    if (const auto* ref = AsDirectValidColRef(item.expr.get())) {
      out.order.keys.push_back(
          OrderKey{ref->binding, item.is_desc, item.nulls_first});
      continue;
    }
    if (IsStrictConstantOrParam(item.expr.get())) {
      continue;
    }
    // Computed expression stops the raw column-ordering prefix.
    break;
  }

  return out;
}

PhysicalProperties PropagateMergeJoinProperties(
    JoinType join_type, const PhysicalProperties& left_props,
    const PhysicalProperties& right_props,
    const std::vector<std::unique_ptr<BoundExpr>>& left_keys,
    const std::vector<std::unique_ptr<BoundExpr>>& right_keys,
    const std::vector<MergeKeyOrder>& key_order_specs) {
  PhysicalProperties out;

  // `FULL` outer join interleaves unmatched right rows (with NULL-padded left
  // keys) into the output stream, so neither side's key order is monotonic.
  if (join_type == JoinType::FULL || join_type == JoinType::CROSS) {
    return out;
  }

  const size_t n_keys =
      std::min({left_keys.size(), right_keys.size(), key_order_specs.size()});

  if (join_type == JoinType::INNER) {
    out.constant_bindings = left_props.constant_bindings;
    out.constant_bindings.insert(right_props.constant_bindings.begin(),
                                 right_props.constant_bindings.end());

    out.non_null_bindings = left_props.non_null_bindings;
    out.non_null_bindings.insert(right_props.non_null_bindings.begin(),
                                 right_props.non_null_bindings.end());

    out.eq_classes = left_props.eq_classes;
    RemapEquivalenceClasses(
        right_props.eq_classes, &out.eq_classes,
        [](ColumnBinding b, std::vector<ColumnBinding>* dst) {
          dst->push_back(b);
        });
    out.order_eq_pairs = left_props.order_eq_pairs;
    for (const auto& [lhs, rhs] : right_props.order_eq_pairs) {
      AppendUniqueOrderEqPair(&out.order_eq_pairs, lhs, rhs);
    }

    for (size_t i = 0; i < n_keys; ++i) {
      const auto* l_direct = AsDirectValidColRef(left_keys[i].get());
      const auto* r_direct = AsDirectValidColRef(right_keys[i].get());
      if (l_direct != nullptr && r_direct != nullptr &&
          l_direct->return_type == r_direct->return_type) {
        out.eq_classes.AddColumnEquality(
            l_direct->binding, l_direct->return_type, "", r_direct->binding,
            r_direct->return_type, "");
      }
      const auto* l_ord = AsOrderPreservingValidColRef(left_keys[i].get());
      const auto* r_ord = AsOrderPreservingValidColRef(right_keys[i].get());
      if (l_ord != nullptr) {
        out.non_null_bindings.insert(l_ord->binding);
      }
      if (r_ord != nullptr) {
        out.non_null_bindings.insert(r_ord->binding);
      }
      if (l_ord != nullptr && r_ord != nullptr &&
          l_ord->return_type != r_ord->return_type) {
        AppendUniqueOrderEqPair(&out.order_eq_pairs, l_ord->binding,
                                r_ord->binding);
      }
    }

    // Emit leading key ordering prefix (either `l_ord` or `r_ord` works for
    // exact-type pairs via `out.eq_classes`, and lossless `INT4 -> INT8`
    // widening casts preserve strict monotonicity on the underlying column).
    for (size_t i = 0; i < n_keys; ++i) {
      const auto* l_ord = AsOrderPreservingValidColRef(left_keys[i].get());
      const auto* r_ord = AsOrderPreservingValidColRef(right_keys[i].get());
      if (l_ord != nullptr) {
        out.order.keys.push_back(OrderKey{l_ord->binding,
                                          key_order_specs[i].is_desc,
                                          key_order_specs[i].nulls_first});
      } else if (r_ord != nullptr) {
        out.order.keys.push_back(OrderKey{r_ord->binding,
                                          key_order_specs[i].is_desc,
                                          key_order_specs[i].nulls_first});
      } else {
        break;
      }
    }
    return out;
  }

  if (join_type == JoinType::LEFT || join_type == JoinType::SEMI ||
      join_type == JoinType::ANTI || join_type == JoinType::MARK ||
      join_type == JoinType::SINGLE) {
    // Only the preserved left side's properties survive; right side may be
    // NULL-padded (`LEFT`) or omitted (`SEMI`/`ANTI`).
    out.constant_bindings = left_props.constant_bindings;
    out.non_null_bindings = left_props.non_null_bindings;
    out.eq_classes = left_props.eq_classes;
    out.order_eq_pairs = left_props.order_eq_pairs;

    for (size_t i = 0; i < n_keys; ++i) {
      const auto* l_ord = AsOrderPreservingValidColRef(left_keys[i].get());
      if (l_ord == nullptr) {
        break;
      }
      out.order.keys.push_back(OrderKey{l_ord->binding,
                                        key_order_specs[i].is_desc,
                                        key_order_specs[i].nulls_first});
    }
    return out;
  }

  // `JoinType::RIGHT`: only the preserved right side's properties survive.
  out.constant_bindings = right_props.constant_bindings;
  out.non_null_bindings = right_props.non_null_bindings;
  out.eq_classes = right_props.eq_classes;
  out.order_eq_pairs = right_props.order_eq_pairs;

  for (size_t i = 0; i < n_keys; ++i) {
    const auto* r_ord = AsOrderPreservingValidColRef(right_keys[i].get());
    if (r_ord == nullptr) {
      break;
    }
    out.order.keys.push_back(OrderKey{r_ord->binding,
                                      key_order_specs[i].is_desc,
                                      key_order_specs[i].nulls_first});
  }
  return out;
}

// =============================================================================
// Streaming Ordered Aggregation (`StreamAgg`) & `SortedDistinct` Helpers
// =============================================================================

bool GroupByOrderSatisfied(
    const PhysicalProperties& provided,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by,
    std::vector<size_t>* out_perm,
    std::vector<OrderKey>* out_matched_keys) noexcept {
  if (group_by.empty()) {
    return false;
  }

  struct PendingGbKey {
    ColumnBinding binding;
    size_t gb_index = 0;
  };

  std::vector<PendingGbKey> remaining;
  remaining.reserve(group_by.size());
  std::vector<size_t> skipped_indices;

  for (size_t i = 0; i < group_by.size(); ++i) {
    const BoundExpr* expr = group_by[i].get();
    if (IsStrictConstantOrParam(expr)) {
      skipped_indices.push_back(i);
      continue;
    }
    const auto* ref = AsDirectValidColRef(expr);
    if (ref == nullptr) {
      return false;
    }
    if (IsBindingConstantInProps(provided, ref->binding)) {
      skipped_indices.push_back(i);
      continue;
    }

    bool dup = false;
    for (const PendingGbKey& existing : remaining) {
      if (BindingsAreOrderEquivalent(provided, existing.binding,
                                     ref->binding)) {
        dup = true;
        break;
      }
    }
    if (dup) {
      skipped_indices.push_back(i);
    } else {
      remaining.push_back(PendingGbKey{ref->binding, i});
    }
  }

  std::vector<ColumnBinding> matched_bindings;
  matched_bindings.reserve(remaining.size());
  std::vector<size_t> perm;
  if (out_perm != nullptr) {
    perm.reserve(group_by.size());
  }
  std::vector<OrderKey> matched_keys;
  if (out_matched_keys != nullptr) {
    matched_keys.reserve(remaining.size());
  }

  auto already_matched = [&](ColumnBinding b) noexcept -> bool {
    for (const ColumnBinding& prev : matched_bindings) {
      if (BindingsAreOrderEquivalent(provided, prev, b)) {
        return true;
      }
    }
    return false;
  };

  size_t prov_idx = 0;
  while (!remaining.empty()) {
    while (prov_idx < provided.order.keys.size() &&
           (IsBindingConstantInProps(provided,
                                     provided.order.keys[prov_idx].binding) ||
            already_matched(provided.order.keys[prov_idx].binding))) {
      ++prov_idx;
    }
    if (prov_idx >= provided.order.keys.size()) {
      return false;
    }

    const OrderKey& prov = provided.order.keys[prov_idx];
    size_t found_idx = remaining.size();
    for (size_t i = 0; i < remaining.size(); ++i) {
      if (BindingsAreOrderEquivalent(provided, remaining[i].binding,
                                     prov.binding)) {
        found_idx = i;
        break;
      }
    }
    if (found_idx == remaining.size()) {
      return false;
    }

    matched_bindings.push_back(remaining[found_idx].binding);
    if (out_perm != nullptr) {
      perm.push_back(remaining[found_idx].gb_index);
    }
    if (out_matched_keys != nullptr) {
      matched_keys.push_back(OrderKey{remaining[found_idx].binding,
                                      prov.is_desc, prov.nulls_first});
    }
    remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(found_idx));
    ++prov_idx;
  }

  if (out_perm != nullptr) {
    for (size_t idx : skipped_indices) {
      perm.push_back(idx);
    }
    *out_perm = std::move(perm);
  }
  if (out_matched_keys != nullptr) {
    *out_matched_keys = std::move(matched_keys);
  }
  return true;
}

OrderSpec BuildGroupByRequiredOrder(const LogicalAggregate& agg,
                                    const OrderSpec& parent_req) {
  if (agg.group_by.empty()) {
    return {};
  }

  // Extract direct non-constant child bindings along with their corresponding
  // aggregate output bindings (`agg.bindings[i]`).
  struct GbEntry {
    ColumnBinding child_binding;
    ColumnBinding out_binding;
  };
  std::vector<GbEntry> entries;
  entries.reserve(agg.group_by.size());
  ankerl::unordered_dense::set<ColumnBinding> const_out_bindings;

  for (size_t i = 0; i < agg.group_by.size(); ++i) {
    const BoundExpr* expr = agg.group_by[i].get();
    const ColumnBinding out_b =
        (i < agg.bindings.size()) ? agg.bindings[i] : ColumnBinding{};
    if (IsStrictConstantOrParam(expr)) {
      if (out_b.IsValid()) {
        const_out_bindings.insert(out_b);
      }
      continue;
    }
    const auto* ref = AsDirectValidColRef(expr);
    if (ref == nullptr) {
      return {};
    }
    entries.push_back(GbEntry{ref->binding, out_b});
  }

  if (entries.empty()) {
    return {};
  }

  OrderSpec req;
  req.keys.reserve(entries.size());

  auto child_already_emitted = [&](ColumnBinding cb) noexcept -> bool {
    for (const OrderKey& k : req.keys) {
      if (k.binding == cb) {
        return true;
      }
    }
    return false;
  };

  // Align leading strict keys with `parent_req` whenever `parent_req` orders
  // by `agg`'s group-by output bindings (skipping constant group-by output
  // columns that impose no ordering constraint), so `StreamAgg` eliminates the
  // outer `Sort` / `TopN` in one pass!
  size_t strict_matched = 0;
  for (size_t i = 0; i < parent_req.keys.size(); ++i) {
    const OrderKey& pk = parent_req.keys[i];
    if (const_out_bindings.contains(pk.binding)) {
      continue;
    }
    size_t match_idx = entries.size();
    for (size_t j = 0; j < entries.size(); ++j) {
      if (entries[j].out_binding.IsValid() &&
          entries[j].out_binding == pk.binding) {
        match_idx = j;
        break;
      }
    }
    if (match_idx == entries.size()) {
      break;
    }
    if (!child_already_emitted(entries[match_idx].child_binding)) {
      req.keys.push_back(OrderKey{entries[match_idx].child_binding, pk.is_desc,
                                  pk.nulls_first});
      if (i < parent_req.strict_prefix_count) {
        ++strict_matched;
      }
    }
  }

  // Append all remaining distinct non-constant group-by bindings as an
  // unordered grouping tail (satisfied by any permutation / direction).
  for (const GbEntry& e : entries) {
    if (!child_already_emitted(e.child_binding)) {
      req.keys.push_back(OrderKey{e.child_binding, /*is_desc=*/false,
                                  /*nulls_first=*/false});
    }
  }

  req.strict_prefix_count = strict_matched;
  return req;
}

PhysicalProperties PropagateStreamAggProperties(
    const PhysicalProperties& child_props, const LogicalAggregate& agg) {
  PhysicalProperties out;
  const size_t num_gb = std::min(agg.group_by.size(), agg.bindings.size());
  if (num_gb == 0) {
    return out;
  }

  std::vector<const BoundColumnRefExpr*> gb_refs(num_gb, nullptr);
  for (size_t i = 0; i < num_gb; ++i) {
    const BoundExpr* expr = agg.group_by[i].get();
    const ColumnBinding out_b = agg.bindings[i];
    if (!out_b.IsValid()) {
      continue;
    }

    if (IsStrictConstantOrParam(expr)) {
      out.constant_bindings.insert(out_b);
      if (expr != nullptr && expr->kind == BoundExprKind::CONSTANT &&
          !static_cast<const BoundConstantExpr&>(*expr).value.IsNull()) {
        out.non_null_bindings.insert(out_b);
      }
      continue;
    }

    const auto* ref = AsDirectValidColRef(expr);
    if (ref == nullptr) {
      continue;
    }
    gb_refs[i] = ref;

    if (IsBindingConstantInProps(child_props, ref->binding)) {
      out.constant_bindings.insert(out_b);
    }
    if (IsBindingNonNullInProps(child_props, ref->binding)) {
      out.non_null_bindings.insert(out_b);
    }
  }

  // Propagate equivalence classes between group-by output columns that share
  // identical or EC-equivalent child bindings.
  for (size_t i = 0; i < num_gb; ++i) {
    if (gb_refs[i] == nullptr || !agg.bindings[i].IsValid()) {
      continue;
    }
    for (size_t j = i + 1; j < num_gb; ++j) {
      if (gb_refs[j] == nullptr || !agg.bindings[j].IsValid()) {
        continue;
      }
      if (gb_refs[i]->binding == gb_refs[j]->binding ||
          child_props.eq_classes.AreEquivalent(gb_refs[i]->binding,
                                               gb_refs[j]->binding)) {
        out.eq_classes.AddColumnEquality(
            agg.bindings[i], gb_refs[i]->return_type, gb_refs[i]->col_name,
            agg.bindings[j], gb_refs[j]->return_type, gb_refs[j]->col_name);
      } else if (BindingsAreOrderEquivalent(child_props, gb_refs[i]->binding,
                                            gb_refs[j]->binding)) {
        AppendUniqueOrderEqPair(&out.order_eq_pairs, agg.bindings[i],
                                agg.bindings[j]);
      }
    }
  }

  // Project the leading non-constant prefix of `child_props.order` onto the
  // matched `group_by` output bindings, preserving exact direction and NULL
  // ordering. Stop at the first non-constant child order key not represented
  // in `group_by` (trailing non-group keys collapse inside each group).
  ankerl::unordered_dense::set<ColumnBinding> emitted;
  for (const OrderKey& ck : child_props.order.keys) {
    if (IsBindingConstantInProps(child_props, ck.binding)) {
      continue;
    }
    size_t match_i = num_gb;
    for (size_t i = 0; i < num_gb; ++i) {
      if (gb_refs[i] == nullptr || !agg.bindings[i].IsValid()) {
        continue;
      }
      if (BindingsAreOrderEquivalent(child_props, gb_refs[i]->binding,
                                     ck.binding)) {
        match_i = i;
        break;
      }
    }
    if (match_i == num_gb) {
      break;
    }
    if (emitted.insert(agg.bindings[match_i]).second) {
      out.order.keys.push_back(
          OrderKey{agg.bindings[match_i], ck.is_desc, ck.nulls_first});
    }
  }

  return out;
}

bool DistinctOrderSatisfied(
    const PhysicalProperties& provided,
    const std::vector<ColumnBinding>& output_bindings) noexcept {
  std::vector<ColumnBinding> remaining;
  remaining.reserve(output_bindings.size());
  for (const ColumnBinding& b : output_bindings) {
    if (!b.IsValid()) {
      return false;
    }
    if (IsBindingConstantInProps(provided, b)) {
      continue;
    }
    bool dup = false;
    for (const ColumnBinding& existing : remaining) {
      if (BindingsAreOrderEquivalent(provided, existing, b)) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      remaining.push_back(b);
    }
  }

  std::vector<ColumnBinding> matched;
  matched.reserve(remaining.size());
  auto already_matched = [&](ColumnBinding b) noexcept -> bool {
    for (const ColumnBinding& prev : matched) {
      if (BindingsAreOrderEquivalent(provided, prev, b)) {
        return true;
      }
    }
    return false;
  };

  size_t prov_idx = 0;
  while (!remaining.empty()) {
    while (prov_idx < provided.order.keys.size() &&
           (IsBindingConstantInProps(provided,
                                     provided.order.keys[prov_idx].binding) ||
            already_matched(provided.order.keys[prov_idx].binding))) {
      ++prov_idx;
    }
    if (prov_idx >= provided.order.keys.size()) {
      return false;
    }

    const ColumnBinding prov_b = provided.order.keys[prov_idx].binding;
    size_t found_idx = remaining.size();
    for (size_t i = 0; i < remaining.size(); ++i) {
      if (BindingsAreOrderEquivalent(provided, remaining[i], prov_b)) {
        found_idx = i;
        break;
      }
    }
    if (found_idx == remaining.size()) {
      return false;
    }

    matched.push_back(remaining[found_idx]);
    remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(found_idx));
    ++prov_idx;
  }

  return true;
}

OrderSpec BuildDistinctRequiredOrder(
    const std::vector<ColumnBinding>& output_bindings,
    const OrderSpec& parent_req) {
  if (output_bindings.empty()) {
    return {};
  }

  OrderSpec req;
  req.keys.reserve(output_bindings.size());

  auto contains_binding = [&](ColumnBinding b) noexcept -> bool {
    for (const ColumnBinding& ob : output_bindings) {
      if (ob == b) {
        return true;
      }
    }
    return false;
  };

  auto already_emitted = [&](ColumnBinding b) noexcept -> bool {
    for (const OrderKey& k : req.keys) {
      if (k.binding == b) {
        return true;
      }
    }
    return false;
  };

  size_t strict_matched = 0;
  for (size_t i = 0; i < parent_req.keys.size(); ++i) {
    const OrderKey& pk = parent_req.keys[i];
    if (!pk.binding.IsValid() || !contains_binding(pk.binding)) {
      break;
    }
    if (!already_emitted(pk.binding)) {
      req.keys.push_back(pk);
      if (i < parent_req.strict_prefix_count) {
        ++strict_matched;
      }
    }
  }

  for (const ColumnBinding& ob : output_bindings) {
    if (!ob.IsValid()) {
      return {};
    }
    if (!already_emitted(ob)) {
      req.keys.push_back(OrderKey{ob, /*is_desc=*/false,
                                  /*nulls_first=*/false});
    }
  }

  req.strict_prefix_count = strict_matched;
  return req;
}

PhysicalProperties PropagateSortedDistinctProperties(
    const PhysicalProperties& child_props) {
  return child_props;
}

// Returns `true` iff `a` and `b` denote strictly order-isomorphic columns
// across `props.eq_classes` and lossless widening-cast `props.order_eq_pairs`.
[[nodiscard]] bool BindingsAreOrderEquivalent(const PhysicalProperties& props,
                                              ColumnBinding a,
                                              ColumnBinding b) noexcept {
  if (!a.IsValid() || !b.IsValid()) {
    return false;
  }
  if (a == b || props.eq_classes.AreEquivalent(a, b)) {
    return true;
  }
  if (props.order_eq_pairs.empty()) {
    return false;
  }

  std::vector<ColumnBinding> visited;
  visited.push_back(a);
  for (size_t idx = 0; idx < visited.size(); ++idx) {
    const ColumnBinding cur = visited[idx];
    for (const auto& [lhs, rhs] : props.order_eq_pairs) {
      ColumnBinding next{};
      if (cur == lhs || props.eq_classes.AreEquivalent(cur, lhs)) {
        next = rhs;
      } else if (cur == rhs || props.eq_classes.AreEquivalent(cur, rhs)) {
        next = lhs;
      } else {
        continue;
      }
      if (next == b || props.eq_classes.AreEquivalent(next, b)) {
        return true;
      }
      bool seen = false;
      for (const ColumnBinding& v : visited) {
        if (v == next || props.eq_classes.AreEquivalent(v, next)) {
          seen = true;
          break;
        }
      }
      if (!seen) {
        visited.push_back(next);
      }
    }
  }
  return false;
}

void AppendUniqueOrderEqPair(
    std::vector<std::pair<ColumnBinding, ColumnBinding>>* dst, ColumnBinding a,
    ColumnBinding b) {
  if (!a.IsValid() || !b.IsValid() || a == b) {
    return;
  }
  for (const auto& [u, v] : *dst) {
    if ((u == a && v == b) || (u == b && v == a)) {
      return;
    }
  }
  dst->emplace_back(a, b);
}

}  // namespace rocksql
