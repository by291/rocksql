// =============================================================================
// execution/inline_index_eval.cpp — Unified Synchronous Inline Index Evaluator
// =============================================================================

#include "execution/inline_index_eval.hpp"

#include <utility>
#include <vector>

#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {

const CompiledInlineIndex* FindCompiledInlineIndex(
    std::span<const CompiledInlineIndex> inline_indexes,
    uint32_t index_id) noexcept {
  for (const CompiledInlineIndex& idx : inline_indexes) {
    if (idx.index_id == index_id) {
      return &idx;
    }
  }
  return nullptr;
}

Result<std::optional<detail::EncodedIndexRecord>> EvalBtreeIndexRecord(
    const CompiledInlineIndex& idx, uint32_t write_storage_id,
    std::span<const LogicalType> user_schema_types, std::span<const Value> row,
    std::span<const Value> pk_vals, const ExecContext* exec_ctx,
    DataChunk* reusable_row_chunk) {
  if (idx.access_method != IndexAccessMethod::BTREE) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "EvalBtreeIndexRecord called for non-BTREE access method {}",
        static_cast<int>(idx.access_method));
  }

  const bool needs_expr_eval = idx.HasPredicate() || idx.HasExpressions();
  DataChunk local_chunk;
  DataChunk* eval_chunk = nullptr;

  if (needs_expr_eval) {
    if (row.size() < user_schema_types.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "EvalBtreeIndexRecord: row width smaller than user schema");
    }
    eval_chunk = (reusable_row_chunk != nullptr) ? reusable_row_chunk
                                                 : &local_chunk;
    detail::PopulateOneRowChunk(
        user_schema_types, row.subspan(0, user_schema_types.size()),
        eval_chunk);
  }

  // Evaluate partial-index `WHERE` predicate FIRST so expression keys are
  // never evaluated on excluded rows (PostgreSQL semantics: `NULL` or `FALSE`
  // excludes the row from the partial index).
  if (idx.predicate != nullptr) {
    Vector pred_vec(LogicalType{TypeId::BOOLEAN}, 1);
    if (Status st = ExpressionExecutor::Evaluate(*idx.predicate, *eval_chunk,
                                                 &pred_vec, exec_ctx);
        !st.ok()) {
      return st;
    }
    if (pred_vec.IsNull(0) || !pred_vec.GetBool(0)) {
      return std::optional<detail::EncodedIndexRecord>{std::nullopt};
    }
  }

  std::vector<Value> idx_vals;
  std::vector<bool> is_desc;
  idx_vals.reserve(idx.keys.size());
  is_desc.reserve(idx.keys.size());

  for (const CompiledIndexKey& k : idx.keys) {
    if (k.is_expression) {
      if (k.expr == nullptr) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "EvalBtreeIndexRecord: expression key missing compiled PhysicalExpr");
      }
      Vector key_vec(k.key_type, 1);
      if (Status st = ExpressionExecutor::Evaluate(*k.expr, *eval_chunk,
                                                   &key_vec, exec_ctx);
          !st.ok()) {
        return st;
      }
      Value v = key_vec.GetValue(0);
      if (v.IsNull() && v.Type().id == TypeId::SQL_NULL) {
        v = Value::Null(k.key_type);
      }
      idx_vals.push_back(std::move(v));
    } else {
      if (k.col_idx >= row.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "EvalBtreeIndexRecord: plain key col_idx out of bounds");
      }
      idx_vals.push_back(row[k.col_idx]);
    }
    is_desc.push_back(k.is_desc);
  }

  detail::EncodedIndexRecord rec;
  if (idx.is_unique) {
    bool has_null = false;
    rec.key = KeyCodec::EncodeUniqueIndexKey(
        write_storage_id, idx.index_id, idx_vals, is_desc, pk_vals, &has_null);
    rec.is_unique_non_null = !has_null;
    rec.val = KeyCodec::EncodeIndexValue(rec.is_unique_non_null, pk_vals);
  } else {
    rec.key = KeyCodec::EncodeNonUniqueIndexKey(
        write_storage_id, idx.index_id, idx_vals, is_desc, pk_vals);
    rec.is_unique_non_null = false;
    rec.val = KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
  }

  return std::optional<detail::EncodedIndexRecord>{std::move(rec)};
}

}  // namespace rocksql
