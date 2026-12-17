// =============================================================================
// storage/scan_predicate.cpp — Pushed Predicate Encoding & Vector Filter
// =============================================================================
//
// Implements:
//   - `PopulatePushedPredicateEncodings`: strict type/scale validation and
//     non-NULL MemComparable bound encoding via `KeyCodec::EncodeValueAsc`.
//   - `EvalPushedPredicateOnVector`: fast native single-column predicate
//     evaluation over RockSQL `Vector`s for Mini-Block Late Materialization.
//   - `EvalPushedPredicateOnRow`: zero-allocation row-level predicate
//     evaluation for RowStore Stage-1 inline filtering.
// =============================================================================

#include "storage/scan_predicate.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value_compare.hpp"
#include "common/types/vector_codec.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

// Validates that `val` is either SQL NULL or strictly matches `col_type`
// (including exact `NUMERIC(precision, scale)` and recursive `ARRAY`/`STRUCT`
// metadata).
Status ValidateLiteralType(const LogicalType& col_type, const Value& val) {
  if (val.IsNull()) {
    return Status::Ok();
  }

  if (val.Type() != col_type) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "PushedColumnPredicate literal type {} does not match column type {}",
        val.Type().Name(), col_type.Name());
  }

  return Status::Ok();
}

// Evaluates a binary comparison result (`cmp < 0`, `== 0`, `> 0`) against a
// pushed comparison operator.
[[nodiscard]] inline bool EvalCmpOp(ScanPredOp op, int cmp) noexcept {
  switch (op) {
    case ScanPredOp::EQ:
      return cmp == 0;
    case ScanPredOp::NE:
      return cmp != 0;
    case ScanPredOp::LT:
      return cmp < 0;
    case ScanPredOp::LE:
      return cmp <= 0;
    case ScanPredOp::GT:
      return cmp > 0;
    case ScanPredOp::GE:
      return cmp >= 0;
    default:
      return false;
  }
}

// Compares a non-NULL cell at physical index `phys_idx` inside `uf` / `vec`
// against a non-NULL `Value` literal of matching `LogicalType`, obeying
// PostgreSQL total order (`CompareFloat8Pg`, `ComparePgInterval`,
// `ComparePgUuid`, `jsonb::CompareBinary`, `CompareNonNullPgValues`).
[[nodiscard]] int CompareVectorCellToLiteral(const UnifiedVectorFormat& uf,
                                             const Vector& vec,
                                             size_t logical_idx,
                                             size_t phys_idx,
                                             const Value& lit) noexcept {
  switch (uf.type.id) {
    case TypeId::BOOLEAN: {
      const int lhs = uf.GetData<uint8_t>()[phys_idx] != 0 ? 1 : 0;
      const int rhs = lit.GetBool() ? 1 : 0;
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::INT4: {
      const int32_t lhs = uf.GetData<int32_t>()[phys_idx];
      const int32_t rhs = lit.GetInt4();
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::DATE: {
      const int32_t lhs = uf.GetData<int32_t>()[phys_idx];
      const int32_t rhs = lit.GetDate();
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::INT8: {
      const int64_t lhs = uf.GetData<int64_t>()[phys_idx];
      const int64_t rhs = lit.GetInt8();
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::TIMESTAMP: {
      const int64_t lhs = uf.GetData<int64_t>()[phys_idx];
      const int64_t rhs = lit.GetTimestamp();
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::TIMESTAMPTZ: {
      const int64_t lhs = uf.GetData<int64_t>()[phys_idx];
      const int64_t rhs = lit.GetTimestampTz();
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::FLOAT8:
      return CompareFloat8Pg(uf.GetData<double>()[phys_idx], lit.GetFloat8());

    case TypeId::NUMERIC: {
      const Int128 lhs = uf.GetData<Int128>()[phys_idx];
      const Int128 rhs = lit.GetNumeric();
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::INTERVAL:
      return ComparePgInterval(uf.GetData<PgInterval>()[phys_idx],
                               lit.GetInterval());

    case TypeId::UUID:
      return ComparePgUuid(uf.GetData<PgUuid>()[phys_idx], lit.GetUuid());

    case TypeId::TEXT: {
      const std::string_view lhs = uf.GetData<std::string_view>()[phys_idx];
      const std::string_view rhs = lit.GetText();
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::BYTEA: {
      const std::string_view lhs = uf.GetData<std::string_view>()[phys_idx];
      const std::string_view rhs = lit.GetBytea();
      return (lhs < rhs) ? -1 : ((lhs > rhs) ? 1 : 0);
    }

    case TypeId::JSONB: {
      const std::string_view lhs = uf.GetData<std::string_view>()[phys_idx];
      return jsonb::CompareBinary(lhs, lit.GetJsonb());
    }

    case TypeId::VECTOR: {
      const std::string_view lhs = uf.GetData<std::string_view>()[phys_idx];
      return vector_codec::CompareVectorBytes(lhs, lit.GetVectorBytes());
    }

    case TypeId::GEOMETRY: {
      const std::string_view lhs = uf.GetData<std::string_view>()[phys_idx];
      return geometry_codec::CompareGeometryBytes(lhs, lit.GetGeometryBytes());
    }

    case TypeId::JSONPATH:
      assert(false && "ScanPredicate called on non-orderable JSONPATH");
      return 0;

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      const Value lhs_val = vec.GetValue(logical_idx);
      return CompareNonNullPgValues(lhs_val, lit);
    }

    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;
  }

  return 0;
}

// Helper applying a row-level predicate functor `fn(logical_idx, phys_idx)`
// across the current selection (`in_out_sel` / `*in_out_count`) and writing
// compacted surviving indices back into `in_out_sel` / `*in_out_count`.
template <typename MatchFn>
void FilterSelection(const UnifiedVectorFormat& uf, SelectionVector* in_out_sel,
                     uint32_t* in_out_count, MatchFn&& match_fn) {
  const uint32_t input_count = *in_out_count;
  if (input_count == 0) {
    in_out_sel->clear();
    return;
  }

  if (in_out_sel->empty()) {
    // Identity fast-path: avoid allocating `in_out_sel->indices` until the
    // first row is actually rejected.
    uint32_t first_rejected = input_count;
    for (uint32_t i = 0; i < input_count; ++i) {
      const uint32_t phys = uf.get_index(i);
      if (!match_fn(i, phys)) {
        first_rejected = i;
        break;
      }
    }

    if (first_rejected == input_count) {
      return;
    }

    in_out_sel->indices.clear();
    in_out_sel->indices.reserve(input_count);
    for (uint32_t i = 0; i < first_rejected; ++i) {
      in_out_sel->indices.push_back(i);
    }

    for (uint32_t i = first_rejected + 1; i < input_count; ++i) {
      const uint32_t phys = uf.get_index(i);
      if (match_fn(i, phys)) {
        in_out_sel->indices.push_back(i);
      }
    }

    *in_out_count = static_cast<uint32_t>(in_out_sel->indices.size());
    return;
  }

  uint32_t out_n = 0;
  for (uint32_t i = 0; i < input_count; ++i) {
    const uint32_t row_idx = in_out_sel->indices[i];
    const uint32_t phys = uf.get_index(row_idx);
    if (match_fn(row_idx, phys)) {
      in_out_sel->indices[out_n++] = row_idx;
    }
  }

  in_out_sel->indices.resize(out_n);
  *in_out_count = out_n;
}

}  // namespace

Status PopulatePushedPredicateEncodings(const LogicalType& col_type,
                                        PushedColumnPredicate* pred) {
  if (pred == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PopulatePushedPredicateEncodings: null predicate");
  }

  pred->encoded_lo.clear();
  pred->encoded_hi.clear();
  pred->encoded_in.clear();

  switch (pred->op) {
    case ScanPredOp::IS_NULL:
    case ScanPredOp::IS_NOT_NULL:
      return Status::Ok();

    case ScanPredOp::EQ:
    case ScanPredOp::NE:
    case ScanPredOp::LT:
    case ScanPredOp::LE:
    case ScanPredOp::GT:
    case ScanPredOp::GE: {
      if (Status st = ValidateLiteralType(col_type, pred->literal); !st.ok()) {
        return st;
      }

      if (!pred->literal.IsNull()) {
        KeyCodec::EncodeValueAsc(pred->literal, &pred->encoded_lo);
      }
      return Status::Ok();
    }

    case ScanPredOp::BETWEEN: {
      if (Status st = ValidateLiteralType(col_type, pred->literal); !st.ok()) {
        return st;
      }
      if (Status st = ValidateLiteralType(col_type, pred->literal_hi);
          !st.ok()) {
        return st;
      }

      if (!pred->literal.IsNull()) {
        KeyCodec::EncodeValueAsc(pred->literal, &pred->encoded_lo);
      }
      if (!pred->literal_hi.IsNull()) {
        KeyCodec::EncodeValueAsc(pred->literal_hi, &pred->encoded_hi);
      }
      return Status::Ok();
    }

    case ScanPredOp::IN_LIST: {
      pred->encoded_in.reserve(pred->in_values.size());
      for (const Value& v : pred->in_values) {
        if (Status st = ValidateLiteralType(col_type, v); !st.ok()) {
          return st;
        }
        if (!v.IsNull()) {
          std::string enc;
          KeyCodec::EncodeValueAsc(v, &enc);
          pred->encoded_in.push_back(std::move(enc));
        }
      }
      return Status::Ok();
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "PopulatePushedPredicateEncodings: unknown ScanPredOp");
}

void EvalPushedPredicateOnVector(const PushedColumnPredicate& pred,
                                 const Vector& vec, uint32_t row_count,
                                 SelectionVector* in_out_sel,
                                 uint32_t* in_out_count) {
  assert(in_out_sel != nullptr && in_out_count != nullptr);

  if (*in_out_count == 0 || row_count == 0) {
    *in_out_count = 0;
    in_out_sel->clear();
    return;
  }

  UnifiedVectorFormat uf;
  vec.ToUnifiedFormat(row_count, &uf);

  switch (pred.op) {
    case ScanPredOp::IS_NULL: {
      if (uf.all_valid) {
        *in_out_count = 0;
        in_out_sel->clear();
        return;
      }

      FilterSelection(
          uf, in_out_sel, in_out_count,
          [&](uint32_t /*row*/, uint32_t phys) { return !uf.IsValid(phys); });
      return;
    }

    case ScanPredOp::IS_NOT_NULL: {
      if (uf.all_valid) {
        return;
      }

      FilterSelection(
          uf, in_out_sel, in_out_count,
          [&](uint32_t /*row*/, uint32_t phys) { return uf.IsValid(phys); });
      return;
    }

    case ScanPredOp::EQ:
    case ScanPredOp::NE:
    case ScanPredOp::LT:
    case ScanPredOp::LE:
    case ScanPredOp::GT:
    case ScanPredOp::GE: {
      // Comparing against SQL NULL always yields UNKNOWN (falsy in WHERE).
      if (pred.literal.IsNull()) {
        *in_out_count = 0;
        in_out_sel->clear();
        return;
      }

      FilterSelection(
          uf, in_out_sel, in_out_count, [&](uint32_t row, uint32_t phys) {
            if (!uf.IsValid(phys)) {
              return false;
            }
            const int cmp =
                CompareVectorCellToLiteral(uf, vec, row, phys, pred.literal);
            return EvalCmpOp(pred.op, cmp);
          });
      return;
    }

    case ScanPredOp::BETWEEN: {
      if (pred.literal.IsNull() || pred.literal_hi.IsNull()) {
        *in_out_count = 0;
        in_out_sel->clear();
        return;
      }

      FilterSelection(
          uf, in_out_sel, in_out_count, [&](uint32_t row, uint32_t phys) {
            if (!uf.IsValid(phys)) {
              return false;
            }
            const int cmp_lo =
                CompareVectorCellToLiteral(uf, vec, row, phys, pred.literal);
            if (cmp_lo < 0) {
              return false;
            }
            const int cmp_hi =
                CompareVectorCellToLiteral(uf, vec, row, phys, pred.literal_hi);
            return cmp_hi <= 0;
          });
      return;
    }

    case ScanPredOp::IN_LIST: {
      if (pred.in_values.empty()) {
        *in_out_count = 0;
        in_out_sel->clear();
        return;
      }

      // Collect non-NULL pointers so NULL items in the IN list never match
      // (a NULL item turns FALSE into UNKNOWN, which is still falsy in WHERE).
      std::vector<const Value*> non_null_vals;
      non_null_vals.reserve(pred.in_values.size());
      for (const Value& v : pred.in_values) {
        if (!v.IsNull()) {
          non_null_vals.push_back(&v);
        }
      }

      if (non_null_vals.empty()) {
        *in_out_count = 0;
        in_out_sel->clear();
        return;
      }

      FilterSelection(
          uf, in_out_sel, in_out_count, [&](uint32_t row, uint32_t phys) {
            if (!uf.IsValid(phys)) {
              return false;
            }
            for (const Value* cand : non_null_vals) {
              if (CompareVectorCellToLiteral(uf, vec, row, phys, *cand) == 0) {
                return true;
              }
            }
            return false;
          });
      return;
    }
  }
}

bool EvalPushedPredicateOnRow(const PushedColumnPredicate& pred,
                              const Vector& vec, uint32_t row_idx) {
  UnifiedVectorFormat uf;
  vec.ToUnifiedFormat(row_idx + 1, &uf);
  const uint32_t phys = uf.get_index(row_idx);

  switch (pred.op) {
    case ScanPredOp::IS_NULL:
      return !uf.IsValid(phys);

    case ScanPredOp::IS_NOT_NULL:
      return uf.IsValid(phys);

    case ScanPredOp::EQ:
    case ScanPredOp::NE:
    case ScanPredOp::LT:
    case ScanPredOp::LE:
    case ScanPredOp::GT:
    case ScanPredOp::GE: {
      if (pred.literal.IsNull() || !uf.IsValid(phys)) {
        return false;
      }
      const int cmp =
          CompareVectorCellToLiteral(uf, vec, row_idx, phys, pred.literal);
      return EvalCmpOp(pred.op, cmp);
    }

    case ScanPredOp::BETWEEN: {
      if (pred.literal.IsNull() || pred.literal_hi.IsNull() ||
          !uf.IsValid(phys)) {
        return false;
      }
      if (CompareVectorCellToLiteral(uf, vec, row_idx, phys, pred.literal) <
          0) {
        return false;
      }
      return CompareVectorCellToLiteral(uf, vec, row_idx, phys,
                                        pred.literal_hi) <= 0;
    }

    case ScanPredOp::IN_LIST: {
      if (!uf.IsValid(phys)) {
        return false;
      }
      for (const Value& cand : pred.in_values) {
        if (!cand.IsNull() &&
            CompareVectorCellToLiteral(uf, vec, row_idx, phys, cand) == 0) {
          return true;
        }
      }
      return false;
    }
  }

  return false;
}

}  // namespace rocksql
