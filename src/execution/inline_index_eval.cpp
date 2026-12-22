// =============================================================================
// execution/inline_index_eval.cpp — Unified Synchronous Inline Index Evaluator
// =============================================================================

#include "execution/inline_index_eval.hpp"

#include <utility>
#include <vector>

#include "common/types/jsonb_gin.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Populates a single-row `DataChunk` when expression or partial-predicate
// evaluation is needed, then evaluates `idx.predicate` (if present). Sets
// `*out_eval_chunk` to the populated chunk (`reusable_row_chunk` or
// `local_chunk`) and `*out_included` to `false` when excluded by `FALSE`/`NULL`
// (so callers skip expression keys on excluded rows per PostgreSQL semantics).
[[nodiscard]] Status PrepareSingleRowAndCheckPredicate(
    const char* caller_name, const CompiledInlineIndex& idx,
    std::span<const LogicalType> user_schema_types, std::span<const Value> row,
    const ExecContext* exec_ctx, DataChunk* reusable_row_chunk,
    DataChunk* local_chunk, DataChunk** out_eval_chunk, bool* out_included) {
  *out_eval_chunk = nullptr;
  *out_included = true;

  const bool needs_expr_eval = idx.HasPredicate() || idx.HasExpressions();
  if (!needs_expr_eval) {
    return Status::Ok();
  }

  if (row.size() < user_schema_types.size()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "{}: row width smaller than user schema",
                          caller_name);
  }

  DataChunk* eval_chunk =
      (reusable_row_chunk != nullptr) ? reusable_row_chunk : local_chunk;
  detail::PopulateOneRowChunk(
      user_schema_types, row.subspan(0, user_schema_types.size()), eval_chunk);
  *out_eval_chunk = eval_chunk;

  if (idx.predicate != nullptr) {
    Vector pred_vec(LogicalType{TypeId::BOOLEAN}, 1);
    if (Status st = ExpressionExecutor::Evaluate(*idx.predicate, *eval_chunk,
                                                 &pred_vec, exec_ctx);
        !st.ok()) {
      return st;
    }
    if (pred_vec.IsNull(0) || !pred_vec.GetBool(0)) {
      *out_included = false;
    }
  }

  return Status::Ok();
}

}  // namespace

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

  DataChunk local_chunk;
  DataChunk* eval_chunk = nullptr;
  bool included = true;
  if (Status st = PrepareSingleRowAndCheckPredicate(
          "EvalBtreeIndexRecord", idx, user_schema_types, row, exec_ctx,
          reusable_row_chunk, &local_chunk, &eval_chunk, &included);
      !st.ok()) {
    return st;
  }
  if (!included) {
    return std::optional<detail::EncodedIndexRecord>{std::nullopt};
  }

  std::vector<Value> idx_vals;
  std::vector<bool> is_desc;
  idx_vals.reserve(idx.keys.size());
  is_desc.reserve(idx.keys.size());

  for (const CompiledIndexKey& k : idx.keys) {
    if (k.is_expression) {
      if (k.expr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "EvalBtreeIndexRecord: expression key missing "
                             "compiled PhysicalExpr");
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
    rec.key = KeyCodec::EncodeNonUniqueIndexKey(write_storage_id, idx.index_id,
                                                idx_vals, is_desc, pk_vals);
    rec.is_unique_non_null = false;
    rec.val = KeyCodec::EncodeIndexValue(/*is_unique_non_null=*/false, pk_vals);
  }

  return std::optional<detail::EncodedIndexRecord>{std::move(rec)};
}

Result<std::vector<std::string>> EvalGinIndexKeys(
    const CompiledInlineIndex& idx,
    std::span<const LogicalType> user_schema_types, std::span<const Value> row,
    const ExecContext* exec_ctx, DataChunk* reusable_row_chunk) {
  if (idx.access_method != IndexAccessMethod::GIN) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "EvalGinIndexKeys called for non-GIN access method {}",
        static_cast<int>(idx.access_method));
  }
  if (idx.keys.size() != 1u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EvalGinIndexKeys: GIN index must have 1 key");
  }

  DataChunk local_chunk;
  DataChunk* eval_chunk = nullptr;
  bool included = true;
  if (Status st = PrepareSingleRowAndCheckPredicate(
          "EvalGinIndexKeys", idx, user_schema_types, row, exec_ctx,
          reusable_row_chunk, &local_chunk, &eval_chunk, &included);
      !st.ok()) {
    return st;
  }
  if (!included) {
    return std::vector<std::string>{};
  }

  const CompiledIndexKey& k = idx.keys[0];
  std::vector<std::string> out_keys;

  if (k.is_expression) {
    if (k.expr == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "EvalGinIndexKeys: expression key missing compiled PhysicalExpr");
    }
    Vector key_vec(k.key_type, 1);
    if (Status st = ExpressionExecutor::Evaluate(*k.expr, *eval_chunk, &key_vec,
                                                 exec_ctx);
        !st.ok()) {
      return st;
    }
    if (key_vec.IsNull(0)) {
      return out_keys;
    }
    const Value v = key_vec.GetValue(0);
    if (v.IsNull() || v.Type().id != TypeId::JSONB) {
      return out_keys;
    }
    jsonb::ExtractGinKeys(idx.gin_opclass, v.GetJsonb(), &out_keys);
    return out_keys;
  }

  if (k.col_idx >= row.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EvalGinIndexKeys: plain key col_idx out of bounds");
  }
  const Value& v = row[k.col_idx];
  if (v.IsNull() || v.Type().id != TypeId::JSONB) {
    return out_keys;
  }
  jsonb::ExtractGinKeys(idx.gin_opclass, v.GetJsonb(), &out_keys);
  return out_keys;
}

Status EmitGinIndexDiff(const CompiledInlineIndex& idx,
                        uint32_t write_storage_id,
                        std::span<const Value> old_pk_vals,
                        std::span<const Value> new_pk_vals,
                        std::span<const std::string> old_keys,
                        std::span<const std::string> new_keys,
                        Transaction* txn) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "EmitGinIndexDiff: null transaction");
  }

  // Compare PK tuples: when PK is unchanged, a two-pointer merge over the
  // sorted key lists skips all untouched terms with zero RocksDB writes.
  bool pk_equal = (old_pk_vals.size() == new_pk_vals.size());
  if (pk_equal) {
    for (size_t i = 0; i < old_pk_vals.size(); ++i) {
      if (old_pk_vals[i] != new_pk_vals[i]) {
        pk_equal = false;
        break;
      }
    }
  }

  if (pk_equal) {
    size_t i = 0;
    size_t j = 0;
    while (i < old_keys.size() && j < new_keys.size()) {
      const int cmp = old_keys[i].compare(new_keys[j]);
      if (cmp == 0) {
        ++i;
        ++j;
        continue;
      }
      if (cmp < 0) {
        std::string del_key = KeyCodec::EncodeGinIndexKey(
            write_storage_id, idx.index_id, old_keys[i], old_pk_vals);
        if (Status st = txn->BufferDelete(std::move(del_key)); !st.ok()) {
          return st;
        }
        ++i;
      } else {
        std::string put_key = KeyCodec::EncodeGinIndexKey(
            write_storage_id, idx.index_id, new_keys[j], new_pk_vals);
        if (Status st = txn->BufferPut(std::move(put_key), std::string{},
                                       WriteIntent::INSERT);
            !st.ok()) {
          return st;
        }
        ++j;
      }
    }
    while (i < old_keys.size()) {
      std::string del_key = KeyCodec::EncodeGinIndexKey(
          write_storage_id, idx.index_id, old_keys[i], old_pk_vals);
      if (Status st = txn->BufferDelete(std::move(del_key)); !st.ok()) {
        return st;
      }
      ++i;
    }
    while (j < new_keys.size()) {
      std::string put_key = KeyCodec::EncodeGinIndexKey(
          write_storage_id, idx.index_id, new_keys[j], new_pk_vals);
      if (Status st = txn->BufferPut(std::move(put_key), std::string{},
                                     WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
      ++j;
    }
    return Status::Ok();
  }

  // PK changed: every posting key carries the PK suffix, so remove all old
  // postings and insert all new postings.
  for (const std::string& gk : old_keys) {
    std::string del_key = KeyCodec::EncodeGinIndexKey(
        write_storage_id, idx.index_id, gk, old_pk_vals);
    if (Status st = txn->BufferDelete(std::move(del_key)); !st.ok()) {
      return st;
    }
  }
  for (const std::string& gk : new_keys) {
    std::string put_key = KeyCodec::EncodeGinIndexKey(
        write_storage_id, idx.index_id, gk, new_pk_vals);
    if (Status st = txn->BufferPut(std::move(put_key), std::string{},
                                   WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

}  // namespace rocksql
