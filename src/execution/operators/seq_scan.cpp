// =============================================================================
// execution/operators/seq_scan.cpp — Format-Agnostic TableScanSession Coordinator
// =============================================================================
//
// Implements:
//   1. Shared scan Runtime Filter helpers (`scan_detail::ResolveActiveRuntimeFilters`,
//      `scan_detail::RunRuntimeFilterCascadeMask`, and
//      `scan_detail::ApplyRuntimeFiltersToChunk`) reused across `SeqScan`,
//      `IndexScan`, and `MultiIndexScan`.
//   2. Format-agnostic `PhysicalSeqScan`, `SeqScanGlobalState`, and
//      `SeqScanWorkerSource` coordinating `ColumnarScanSession` (`COLUMNAR_PAX`
//      with transparent RowStore fallback) and `RowStoreScanSession`
//      (`ROW_ROCKSDB`) exclusively through `TableScanSession`:
//        - Extracts single-column `PushedColumnPredicate`s (`EQ`/`NE`/`LT`/
//          `LE`/`GT`/`GE`/`BETWEEN`/`IN_LIST`/`IS_NULL`/`IS_NOT_NULL`) with
//          strict type/scale validation while preserving complex conjuncts in
//          `residual_filter_`.
//        - Wraps resolved `ActiveRuntimeFilter`s into thread-safe
//          `PushedRuntimeFilter`s with pre-encoded MemComparable Min/Max bounds.
//        - Publishes disjoint scan-vs-fused-filter stats, RocksDB perf stats,
//          and native PAX columnar counters into `PipelineTelemetryTable`.
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/geometry_types.hpp"
#include "execution/pipeline.hpp"
#include "execution/scan/columnar_scan_session.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"

namespace rocksql {
namespace {

// Runs the active Runtime Filter cascade over `chunk` (`row_count` rows).
// Returns the surviving count and sets `*out_sel` to the final selection vector
// (or `nullptr` if `active_rfs` is empty).
size_t RunRuntimeFilterCascade(std::span<const ActiveRuntimeFilter> active_rfs,
                               const DataChunk& chunk, size_t row_count,
                               SelectionVector* sel_a, SelectionVector* sel_b,
                               const SelectionVector** out_sel,
                               std::string* jsonb_scratch) {
  const SelectionVector* cur_sel = nullptr;
  size_t cur_count = row_count;
  bool use_b = false;

  for (const ActiveRuntimeFilter& rf : active_rfs) {
    SelectionVector* dst = use_b ? sel_b : sel_a;
    if (rf.IsComposite()) {
      cur_count = rf.state->FilterChunkComposite(
          chunk, rf.probe_col_indices, cur_sel, cur_count, dst, jsonb_scratch);
    } else {
      cur_count = rf.state->FilterChunk(chunk, rf.probe_col_idx, cur_sel,
                                        cur_count, dst, jsonb_scratch);
    }
    cur_sel = dst;
    use_b = !use_b;
    if (cur_count == 0) {
      break;
    }
  }

  *out_sel = cur_sel;
  return cur_count;
}

// Recursively flattens top-level `AND` connectives into individual conjuncts.
void FlattenAndConjuncts(const PhysicalExpr* expr,
                         std::vector<const PhysicalExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  if (expr->kind == PhysicalExprKind::BOOL) {
    const auto& b = static_cast<const PhysicalBoolExpr&>(*expr);
    if (b.op == BoolOp::AND) {
      for (const auto& arg : b.args) {
        FlattenAndConjuncts(arg.get(), out);
      }
      return;
    }
  }
  out->push_back(expr);
}

// Resolves a literal constant or bound `$N` parameter into a non-NULL `Value`.
[[nodiscard]] bool TryExtractNonNullConstValue(const PhysicalExpr* expr,
                                               const ExecContext* exec_ctx,
                                               Value* out) {
  if (expr == nullptr) {
    return false;
  }
  if (expr->kind == PhysicalExprKind::CONSTANT) {
    const auto& c = static_cast<const PhysicalConstantExpr&>(*expr);
    if (c.value.IsNull()) {
      return false;
    }
    *out = c.value;
    return true;
  }
  if (expr->kind == PhysicalExprKind::PARAM) {
    const auto& p = static_cast<const PhysicalParamExpr&>(*expr);
    if (exec_ctx == nullptr || exec_ctx->config.params == nullptr ||
        p.param_idx == 0 || p.param_idx > exec_ctx->config.params->size()) {
      return false;
    }
    const Value& v = (*exec_ctx->config.params)[p.param_idx - 1];
    if (v.IsNull()) {
      return false;
    }
    *out = v;
    return true;
  }
  return false;
}

[[nodiscard]] std::optional<ScanPredOp> BinaryOpToScanPredOp(
    BinaryOp op, bool flipped) noexcept {
  switch (op) {
    case BinaryOp::EQ:
      return ScanPredOp::EQ;
    case BinaryOp::NEQ:
      return ScanPredOp::NE;
    case BinaryOp::LT:
      return flipped ? ScanPredOp::GT : ScanPredOp::LT;
    case BinaryOp::LTE:
      return flipped ? ScanPredOp::GE : ScanPredOp::LE;
    case BinaryOp::GT:
      return flipped ? ScanPredOp::LT : ScanPredOp::GT;
    case BinaryOp::GTE:
      return flipped ? ScanPredOp::LE : ScanPredOp::GE;
    default:
      return std::nullopt;
  }
}

// Attempts to match a single `col <op> const` or `const <op> col` comparison
// into a validated `PushedColumnPredicate`.
[[nodiscard]] bool TryMatchBinaryComparison(
    const PhysicalBinaryExpr& bin, const TableCatalogEntry& table,
    std::span<const uint32_t> projected_col_indices,
    const ExecContext* exec_ctx, PushedColumnPredicate* out_pred) {
  const PhysicalColumnRefExpr* col_ref = nullptr;
  Value lit;
  bool flipped = false;

  if (bin.left != nullptr && bin.right != nullptr) {
    if (bin.left->kind == PhysicalExprKind::COLUMN_REF &&
        TryExtractNonNullConstValue(bin.right.get(), exec_ctx, &lit)) {
      col_ref = static_cast<const PhysicalColumnRefExpr*>(bin.left.get());
      flipped = false;
    } else if (bin.right->kind == PhysicalExprKind::COLUMN_REF &&
               TryExtractNonNullConstValue(bin.left.get(), exec_ctx, &lit)) {
      col_ref = static_cast<const PhysicalColumnRefExpr*>(bin.right.get());
      flipped = true;
    }
  }
  if (col_ref == nullptr || col_ref->col_idx >= projected_col_indices.size()) {
    return false;
  }

  const auto scan_op = BinaryOpToScanPredOp(bin.op, flipped);
  if (!scan_op.has_value()) {
    return false;
  }

  const uint32_t table_col_idx = projected_col_indices[col_ref->col_idx];
  if (table_col_idx >= table.columns.size()) {
    return false;
  }

  const ColumnDef& col_def = table.columns[table_col_idx];
  // Strict type & scale check (including exact `NUMERIC(precision, scale)`).
  if (lit.Type() != col_def.type) {
    return false;
  }

  PushedColumnPredicate pred;
  pred.col_idx = table_col_idx;
  pred.col_id = col_def.col_id;
  pred.op = *scan_op;
  pred.literal = std::move(lit);

  if (!PopulatePushedPredicateEncodings(col_def.type, &pred).ok()) {
    return false;
  }

  *out_pred = std::move(pred);
  return true;
}

// Attempts to match a single conjunct into a `PushedColumnPredicate`:
//   - `col <op> const` / `const <op> col` (`=`, `!=`, `<`, `<=`, `>`, `>=`)
//   - `col IS NULL` / `col IS NOT NULL`
//   - `col IN (c1, c2, ...)` (lowered as `OR` of `col = c_i` arms)
[[nodiscard]] bool TryExtractSingleConjunct(
    const PhysicalExpr* conjunct, const TableCatalogEntry& table,
    std::span<const uint32_t> projected_col_indices,
    const ExecContext* exec_ctx, PushedColumnPredicate* out_pred) {
  if (conjunct == nullptr) {
    return false;
  }

  if (conjunct->kind == PhysicalExprKind::NULL_TEST) {
    const auto& nt = static_cast<const PhysicalNullTestExpr&>(*conjunct);
    if (nt.arg == nullptr || nt.arg->kind != PhysicalExprKind::COLUMN_REF) {
      return false;
    }
    const auto& col_ref = static_cast<const PhysicalColumnRefExpr&>(*nt.arg);
    if (col_ref.col_idx >= projected_col_indices.size()) {
      return false;
    }
    const uint32_t table_col_idx = projected_col_indices[col_ref.col_idx];
    if (table_col_idx >= table.columns.size()) {
      return false;
    }

    const ColumnDef& col_def = table.columns[table_col_idx];
    PushedColumnPredicate pred;
    pred.col_idx = table_col_idx;
    pred.col_id = col_def.col_id;
    pred.op = (nt.op == NullTestOp::IS_NULL) ? ScanPredOp::IS_NULL
                                             : ScanPredOp::IS_NOT_NULL;
    if (!PopulatePushedPredicateEncodings(col_def.type, &pred).ok()) {
      return false;
    }
    *out_pred = std::move(pred);
    return true;
  }

  if (conjunct->kind == PhysicalExprKind::BINARY) {
    return TryMatchBinaryComparison(
        static_cast<const PhysicalBinaryExpr&>(*conjunct), table,
        projected_col_indices, exec_ctx, out_pred);
  }

  if (conjunct->kind == PhysicalExprKind::BOOL) {
    const auto& b = static_cast<const PhysicalBoolExpr&>(*conjunct);
    if (b.op != BoolOp::OR || b.args.size() < 2) {
      return false;
    }

    std::optional<uint32_t> shared_table_col;
    std::vector<Value> in_vals;
    in_vals.reserve(b.args.size());

    for (const auto& arm : b.args) {
      if (arm == nullptr || arm->kind != PhysicalExprKind::BINARY) {
        return false;
      }
      PushedColumnPredicate arm_pred;
      if (!TryMatchBinaryComparison(
              static_cast<const PhysicalBinaryExpr&>(*arm), table,
              projected_col_indices, exec_ctx, &arm_pred) ||
          arm_pred.op != ScanPredOp::EQ) {
        return false;
      }
      if (!shared_table_col.has_value()) {
        shared_table_col = arm_pred.col_idx;
      } else if (*shared_table_col != arm_pred.col_idx) {
        return false;
      }
      in_vals.push_back(std::move(arm_pred.literal));
    }

    if (!shared_table_col.has_value() ||
        *shared_table_col >= table.columns.size()) {
      return false;
    }

    const ColumnDef& col_def = table.columns[*shared_table_col];
    PushedColumnPredicate pred;
    pred.col_idx = *shared_table_col;
    pred.col_id = col_def.col_id;
    pred.op = ScanPredOp::IN_LIST;
    pred.in_values = std::move(in_vals);
    if (!PopulatePushedPredicateEncodings(col_def.type, &pred).ok()) {
      return false;
    }
    *out_pred = std::move(pred);
    return true;
  }

  return false;
}

// Returns true if evaluating `expr` could raise a SQL runtime error (such as
// division/modulo by zero, arithmetic overflow, invalid cast/regex, or a
// scalar/subquery error). Used to preserve strict left-to-right `AND`
// short-circuit fault semantics: no later conjunct may be pushed ahead of an
// earlier potentially-faulting residual conjunct.
[[nodiscard]] bool MayPhysicalExprFault(const PhysicalExpr& expr) {
  bool may_fault = false;
  VisitPhysicalExpr(expr, [&](const PhysicalExpr& e) {
    if (may_fault) {
      return;
    }
    switch (e.kind) {
      case PhysicalExprKind::UNARY:
      case PhysicalExprKind::CAST:
      case PhysicalExprKind::SCALAR_FUNC:
      case PhysicalExprKind::SUBQUERY:
      case PhysicalExprKind::JSON_EXPR:
        may_fault = true;
        return;
      case PhysicalExprKind::BINARY: {
        const auto& b = static_cast<const PhysicalBinaryExpr&>(e);
        switch (b.op) {
          case BinaryOp::EQ:
          case BinaryOp::NEQ:
          case BinaryOp::LT:
          case BinaryOp::LTE:
          case BinaryOp::GT:
          case BinaryOp::GTE:
          case BinaryOp::IS_DISTINCT_FROM:
          case BinaryOp::IS_NOT_DISTINCT_FROM:
            return;
          default:
            may_fault = true;
            return;
        }
      }
      default:
        return;
    }
  });
  return may_fault;
}

// Decomposes `pushed_filter` into pushable single-column `PushedColumnPredicate`s
// (combining matching `GE`/`LE` pairs on the same column into `BETWEEN`) and an
// optional `residual_filter` retaining any complex non-pushable conjuncts.
void ExtractPushedAndResidualPredicates(
    const PhysicalExpr* pushed_filter, const TableCatalogEntry& table,
    std::span<const uint32_t> projected_col_indices,
    const ExecContext* exec_ctx, std::vector<PushedColumnPredicate>* out_pushed,
    std::unique_ptr<PhysicalExpr>* out_residual) {
  out_pushed->clear();
  out_residual->reset();

  if (pushed_filter == nullptr) {
    return;
  }

  std::vector<const PhysicalExpr*> conjuncts;
  FlattenAndConjuncts(pushed_filter, &conjuncts);

  // Compute suffix `has_trailing_faulting[i]` (`true` iff any later conjunct
  // `j > i` may raise a runtime error). Under PostgreSQL 3VL `AND` semantics,
  // `FALSE AND <fault>` short-circuits cleanly while `NULL AND <fault>` MUST
  // evaluate `<fault>`. Ahead of a trailing faulting conjunct, we may ONLY
  // push predicates guaranteed never to evaluate to SQL `NULL` (`IS [NOT] NULL`
  // or comparisons on a statically `NOT NULL` / PK column).
  const size_t n_conj = conjuncts.size();
  std::vector<uint8_t> has_trailing_faulting(n_conj, 0u);
  bool any_fault_after = false;
  for (size_t i = n_conj; i-- > 0;) {
    has_trailing_faulting[i] = any_fault_after ? 1u : 0u;
    if (conjuncts[i] != nullptr && MayPhysicalExprFault(*conjuncts[i])) {
      any_fault_after = true;
    }
  }

  auto is_col_statically_not_null = [&](uint32_t col_idx) noexcept -> bool {
    if (col_idx >= table.columns.size()) {
      return false;
    }
    if (!table.columns[col_idx].nullable) {
      return true;
    }
    for (uint32_t pk_col : table.pk_col_indices) {
      if (pk_col == col_idx) {
        return true;
      }
    }
    return false;
  };

  std::vector<std::unique_ptr<PhysicalExpr>> residual_conjuncts;
  bool seen_potentially_faulting = false;
  for (size_t i = 0; i < n_conj; ++i) {
    const PhysicalExpr* c = conjuncts[i];
    if (c == nullptr) {
      continue;
    }
    PushedColumnPredicate pred;
    bool can_push = !seen_potentially_faulting &&
                    TryExtractSingleConjunct(c, table, projected_col_indices,
                                             exec_ctx, &pred);
    if (can_push && has_trailing_faulting[i] != 0u) {
      const bool never_null_bool = (pred.op == ScanPredOp::IS_NULL ||
                                    pred.op == ScanPredOp::IS_NOT_NULL ||
                                    is_col_statically_not_null(pred.col_idx));
      if (!never_null_bool) {
        can_push = false;
      }
    }
    if (can_push) {
      out_pushed->push_back(std::move(pred));
    } else {
      if (MayPhysicalExprFault(*c)) {
        seen_potentially_faulting = true;
      }
      residual_conjuncts.push_back(c->Clone());
    }
  }

  // Merge matching `(GE(col, lo), LE(col, hi))` pairs on the same column into
  // `ScanPredOp::BETWEEN` so `col BETWEEN c1 AND c2` executes as a single
  // pushed range predicate.
  std::vector<uint8_t> consumed(out_pushed->size(), 0u);
  std::vector<PushedColumnPredicate> merged;
  merged.reserve(out_pushed->size());

  for (size_t i = 0; i < out_pushed->size(); ++i) {
    if (consumed[i] != 0u) {
      continue;
    }
    if ((*out_pushed)[i].op == ScanPredOp::GE) {
      size_t le_idx = out_pushed->size();
      for (size_t j = 0; j < out_pushed->size(); ++j) {
        if (j != i && consumed[j] == 0u &&
            (*out_pushed)[j].op == ScanPredOp::LE &&
            (*out_pushed)[j].col_idx == (*out_pushed)[i].col_idx) {
          le_idx = j;
          break;
        }
      }
      if (le_idx < out_pushed->size()) {
        const uint32_t col_idx = (*out_pushed)[i].col_idx;
        const ColumnDef& col_def = table.columns[col_idx];
        PushedColumnPredicate between_pred;
        between_pred.col_idx = col_idx;
        between_pred.col_id = col_def.col_id;
        between_pred.op = ScanPredOp::BETWEEN;
        between_pred.literal = (*out_pushed)[i].literal;
        between_pred.literal_hi = (*out_pushed)[le_idx].literal;
        if (PopulatePushedPredicateEncodings(col_def.type, &between_pred)
                .ok()) {
          consumed[i] = 1u;
          consumed[le_idx] = 1u;
          merged.push_back(std::move(between_pred));
          continue;
        }
      }
    }
    consumed[i] = 1u;
    merged.push_back(std::move((*out_pushed)[i]));
  }
  *out_pushed = std::move(merged);

  if (residual_conjuncts.size() == 1) {
    *out_residual = std::move(residual_conjuncts[0]);
  } else if (residual_conjuncts.size() > 1) {
    *out_residual = std::make_unique<PhysicalBoolExpr>(
        BoolOp::AND, std::move(residual_conjuncts));
  }
}

// -----------------------------------------------------------------------------
// Lossless PAX Spatial ZoneMap Predicate Extraction (Spec §6.3)
// -----------------------------------------------------------------------------

struct SpatialPredSpec {
  std::string_view func_name;
  size_t arity = 2;
  SpatialPredKind fwd_kind = SpatialPredKind::BBOX_OVERLAPS;
  SpatialPredKind rev_kind = SpatialPredKind::BBOX_OVERLAPS;
};

constexpr std::array<SpatialPredSpec, 12> kSpatialPredTable = {{
    {"st_bbox_overlaps", 2, SpatialPredKind::BBOX_OVERLAPS,
     SpatialPredKind::BBOX_OVERLAPS},
    {"st_intersects", 2, SpatialPredKind::INTERSECTS,
     SpatialPredKind::INTERSECTS},
    {"st_contains", 2, SpatialPredKind::CONTAINS, SpatialPredKind::WITHIN},
    {"st_within", 2, SpatialPredKind::WITHIN, SpatialPredKind::CONTAINS},
    {"st_covers", 2, SpatialPredKind::COVERS, SpatialPredKind::COVERED_BY},
    {"st_coveredby", 2, SpatialPredKind::COVERED_BY, SpatialPredKind::COVERS},
    {"st_touches", 2, SpatialPredKind::TOUCHES, SpatialPredKind::TOUCHES},
    {"st_crosses", 2, SpatialPredKind::CROSSES, SpatialPredKind::CROSSES},
    {"st_overlaps", 2, SpatialPredKind::OVERLAPS, SpatialPredKind::OVERLAPS},
    {"st_equals", 2, SpatialPredKind::EQUALS, SpatialPredKind::EQUALS},
    {"st_dwithin", 3, SpatialPredKind::DWITHIN, SpatialPredKind::DWITHIN},
    {"st_dwithinsphere", 3, SpatialPredKind::DWITHIN_SPHERE,
     SpatialPredKind::DWITHIN_SPHERE},
}};

[[nodiscard]] const SpatialPredSpec* LookupSpatialPredSpec(
    std::string_view func_name) noexcept {
  for (const SpatialPredSpec& spec : kSpatialPredTable) {
    if (spec.func_name == func_name) {
      return &spec;
    }
  }
  return nullptr;
}

// Unwraps identity or widening unconstrained `GEOMETRY` casts (`GEOMETRY(T, S)`
// -> `GEOMETRY` or identical typmod) while refusing narrowing typmod casts
// that enforce subtype/SRID validation at runtime.
[[nodiscard]] const PhysicalExpr* StripIdentityGeometryCast(
    const PhysicalExpr* e) noexcept {
  while (e != nullptr && e->kind == PhysicalExprKind::CAST) {
    const auto& cast = static_cast<const PhysicalCastExpr&>(*e);
    if (cast.arg != nullptr && cast.arg->return_type.id == TypeId::GEOMETRY &&
        cast.return_type.id == TypeId::GEOMETRY &&
        (cast.return_type == cast.arg->return_type ||
         (cast.return_type.GeomSubtype() == GeometrySubtype::ANY &&
          cast.return_type.GeomSrid() == 0))) {
      e = cast.arg.get();
    } else {
      break;
    }
  }
  return e;
}

[[nodiscard]] bool IsScanInvariantPhysicalExpr(const PhysicalExpr& expr) {
  bool invariant = true;
  VisitPhysicalExpr(expr, [&](const PhysicalExpr& e) {
    if (!invariant) {
      return;
    }
    switch (e.kind) {
      case PhysicalExprKind::COLUMN_REF:
      case PhysicalExprKind::OUTER_COLUMN_REF:
      case PhysicalExprKind::SUBQUERY:
        invariant = false;
        return;
      case PhysicalExprKind::SCALAR_FUNC: {
        const auto& fn = static_cast<const PhysicalScalarFuncExpr&>(e);
        if (fn.func == nullptr ||
            fn.func->volatility == FunctionVolatility::VOLATILE ||
            fn.func->volatility == FunctionVolatility::CATALOG_DEPENDENT) {
          invariant = false;
        }
        return;
      }
      default:
        return;
    }
  });
  return invariant;
}

[[nodiscard]] Result<Value> EvalScalarConstOrParamOnce(
    const PhysicalExpr& expr, const ExecContext* exec_ctx) {
  DataChunk empty_chunk;
  empty_chunk.Initialize({}, 1);
  empty_chunk.SetCardinality(1);

  Vector out_vec(expr.return_type, 1);
  if (Status st =
          ExpressionExecutor::Evaluate(expr, empty_chunk, &out_vec, exec_ctx);
      !st.ok()) {
    return st;
  }
  return out_vec.GetValue(0);
}

[[nodiscard]] Result<std::optional<double>> ValueToRadiusDouble(
    const Value& v) {
  if (v.IsNull()) {
    return std::optional<double>{std::nullopt};
  }
  switch (v.Type().id) {
    case TypeId::FLOAT8:
      return std::optional<double>{v.GetFloat8()};
    case TypeId::INT4:
      return std::optional<double>{static_cast<double>(v.GetInt4())};
    case TypeId::INT8:
      return std::optional<double>{static_cast<double>(v.GetInt8())};
    case TypeId::NUMERIC: {
      const double scale = std::pow(10.0, static_cast<double>(v.Type().scale));
      return std::optional<double>{static_cast<double>(v.GetNumeric()) / scale};
    }
    default:
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "spatial distance radius must be numeric, got {}",
                            v.Type().Name());
  }
}

[[nodiscard]] bool TryResolveGeomColIndex(
    const PhysicalExpr* expr, const TableCatalogEntry& table,
    std::span<const uint32_t> projected_col_indices, uint32_t* out_table_col) {
  const PhysicalExpr* stripped = StripIdentityGeometryCast(expr);
  if (stripped == nullptr || stripped->kind != PhysicalExprKind::COLUMN_REF ||
      stripped->return_type.id != TypeId::GEOMETRY) {
    return false;
  }
  const auto& ref = static_cast<const PhysicalColumnRefExpr&>(*stripped);
  if (ref.col_idx >= projected_col_indices.size()) {
    return false;
  }
  const uint32_t table_col_idx = projected_col_indices[ref.col_idx];
  if (table_col_idx >= table.columns.size() ||
      table.columns[table_col_idx].type.id != TypeId::GEOMETRY) {
    return false;
  }
  *out_table_col = table_col_idx;
  return true;
}

// Attempts to translate one top-level `AND` conjunct into a lossless
// `PushedSpatialPredicate` hint. Never removes the conjunct from
// `residual_filter_`; exact Refine still executes on every surviving row.
[[nodiscard]] bool TryExtractSpatialPredicateConjunct(
    const PhysicalExpr* conjunct, const TableCatalogEntry& table,
    std::span<const uint32_t> projected_col_indices,
    const ExecContext* exec_ctx, bool has_trailing_fault,
    PushedSpatialPredicate* out_pred) {
  if (conjunct == nullptr || conjunct->kind != PhysicalExprKind::SCALAR_FUNC) {
    return false;
  }
  const auto& fn = static_cast<const PhysicalScalarFuncExpr&>(*conjunct);
  if (fn.func == nullptr) {
    return false;
  }
  const SpatialPredSpec* spec = LookupSpatialPredSpec(fn.func->name);
  if (spec == nullptr || fn.args.size() != spec->arity ||
      fn.args[0] == nullptr || fn.args[1] == nullptr) {
    return false;
  }

  uint32_t table_col_idx = 0;
  SpatialPredKind kind = spec->fwd_kind;
  const PhysicalExpr* query_expr = nullptr;
  const PhysicalExpr* radius_expr =
      (spec->arity == 3u) ? fn.args[2].get() : nullptr;

  if (TryResolveGeomColIndex(fn.args[0].get(), table, projected_col_indices,
                             &table_col_idx) &&
      fn.args[1]->return_type.id == TypeId::GEOMETRY &&
      IsScanInvariantPhysicalExpr(*fn.args[1])) {
    kind = spec->fwd_kind;
    query_expr = fn.args[1].get();
  } else if (TryResolveGeomColIndex(fn.args[1].get(), table,
                                    projected_col_indices, &table_col_idx) &&
             fn.args[0]->return_type.id == TypeId::GEOMETRY &&
             IsScanInvariantPhysicalExpr(*fn.args[0])) {
    kind = spec->rev_kind;
    query_expr = fn.args[0].get();
  } else {
    return false;
  }

  if (spec->arity == 3u &&
      (radius_expr == nullptr || !IsScanInvariantPhysicalExpr(*radius_expr))) {
    return false;
  }

  auto q_res = EvalScalarConstOrParamOnce(*query_expr, exec_ctx);
  if (!q_res.ok()) {
    return false;
  }
  const Value& qval = q_res.value();
  const ColumnDef& col_def = table.columns[table_col_idx];

  PushedSpatialPredicate sp{};
  sp.col_idx = table_col_idx;
  sp.col_id = col_def.col_id;

  // Strict SQL spatial predicates return `NULL` when `query_geom` is `NULL`.
  // Ahead of a trailing faulting conjunct we must skip pushing so
  // `NULL AND <fault>` still evaluates `<fault>`.
  if (qval.IsNull()) {
    // `ExpressionExecutor` evaluates all `SCALAR_FUNC` arguments eagerly before
    // invoking `eval`, so a faulting 3rd argument (e.g., `1.0 / 0.0`) still
    // raises on non-empty tables even when `query_geom` is `NULL`.
    if (spec->arity == 3u && radius_expr != nullptr) {
      auto r_res = EvalScalarConstOrParamOnce(*radius_expr, exec_ctx);
      if (!r_res.ok()) {
        return false;
      }
    }
    if (has_trailing_fault) {
      return false;
    }
    *out_pred = sp;
    return true;
  }
  if (qval.Type().id != TypeId::GEOMETRY) {
    return false;
  }

  auto hdr_res = geometry_codec::ReadHeader(qval.GetGeometryBytes());
  if (!hdr_res.ok()) {
    return false;
  }
  const GeometryHeader& hdr = hdr_res.value();

  if (spec->arity == 3u) {
    auto r_res = EvalScalarConstOrParamOnce(*radius_expr, exec_ctx);
    if (!r_res.ok()) {
      return false;
    }
    auto d_res = ValueToRadiusDouble(r_res.value());
    if (!d_res.ok()) {
      return false;
    }
    if (!d_res.value().has_value()) {
      // Strict `NULL` radius: skip ahead of trailing faults; otherwise prune
      // safely with zero SRID/geographic risk.
      if (has_trailing_fault) {
        return false;
      }
      *out_pred = sp;
      return true;
    }

    const double radius = *d_res.value();
    const bool is_sphere = (kind == SpatialPredKind::DWITHIN_SPHERE);
    if (is_sphere && !geometry_ops::CheckGeographicOperand(hdr).ok()) {
      return false;
    }
    if (std::isnan(radius) || (std::isinf(radius) && radius > 0.0)) {
      return false;
    }

    sp.query_srid = hdr.srid;
    sp.require_geographic_bounds = is_sphere;
    sp.require_no_nulls = has_trailing_fault;

    if (hdr.is_empty() || radius < 0.0) {
      sp.box_count = 0;
      *out_pred = sp;
      return true;
    }

    if (is_sphere) {
      const size_t n_boxes =
          ExpandBBoxSpherical(hdr.bbox, radius, &sp.query_boxes);
      if (n_boxes == 0u) {
        return false;
      }
      sp.box_count = static_cast<uint8_t>(n_boxes);
    } else {
      auto expanded = ExpandBBoxEuclidean(hdr.bbox, radius);
      if (!expanded.has_value()) {
        return false;
      }
      sp.query_boxes[0] = *expanded;
      sp.box_count = 1;
    }

    *out_pred = sp;
    return true;
  }

  sp.query_srid = hdr.srid;
  sp.require_no_nulls = has_trailing_fault;
  if (hdr.is_empty()) {
    sp.box_count = 0;
    sp.allow_empty_match = (kind == SpatialPredKind::EQUALS);
    *out_pred = sp;
    return true;
  }

  sp.query_boxes[0] = hdr.bbox;
  sp.box_count = 1;
  sp.require_block_contains_query = (kind == SpatialPredKind::CONTAINS ||
                                     kind == SpatialPredKind::COVERS);
  *out_pred = sp;
  return true;
}

// Extracts lossless spatial ZoneMap pruning hints from `pushed_filter` for
// `COLUMNAR_PAX` scans, honoring the strict left-to-right fault barrier and
// `NULL`-operand trailing-fault semantics (Spec §6.3).
void ExtractPushedSpatialPredicates(
    const PhysicalExpr* pushed_filter, const TableCatalogEntry& table,
    std::span<const uint32_t> projected_col_indices,
    const ExecContext* exec_ctx,
    std::vector<PushedSpatialPredicate>* out_spatial) {
  out_spatial->clear();
  if (pushed_filter == nullptr) {
    return;
  }

  std::vector<const PhysicalExpr*> conjuncts;
  FlattenAndConjuncts(pushed_filter, &conjuncts);

  const size_t n_conj = conjuncts.size();
  std::vector<uint8_t> has_trailing_faulting(n_conj, 0u);
  bool any_fault_after = false;
  for (size_t i = n_conj; i-- > 0;) {
    has_trailing_faulting[i] = any_fault_after ? 1u : 0u;
    if (conjuncts[i] != nullptr && MayPhysicalExprFault(*conjuncts[i])) {
      any_fault_after = true;
    }
  }

  for (size_t i = 0; i < n_conj; ++i) {
    const PhysicalExpr* c = conjuncts[i];
    if (c == nullptr) {
      continue;
    }
    PushedSpatialPredicate sp{};
    if (TryExtractSpatialPredicateConjunct(c, table, projected_col_indices,
                                           exec_ctx,
                                           has_trailing_faulting[i] != 0u,
                                           &sp)) {
      out_spatial->push_back(sp);
      continue;
    }
    if (MayPhysicalExprFault(*c)) {
      break;
    }
  }
}

// Wraps resolved `ActiveRuntimeFilter`s into format-agnostic, thread-safe
// `PushedRuntimeFilter`s (pre-encoding Min/Max bounds via
// `KeyCodec::EncodeValueAsc` for ZoneMap pruning and leading-PK range
// narrowing) and collects referenced output slots for RowStore Stage-1 decode.
void BuildPushedRuntimeFilters(const TableCatalogEntry& table,
                               std::span<const ActiveRuntimeFilter> active_rfs,
                               std::vector<PushedRuntimeFilter>* out_pushed_rfs,
                               std::vector<uint32_t>* out_early_slots) {
  out_pushed_rfs->clear();
  out_early_slots->clear();
  out_pushed_rfs->reserve(active_rfs.size());

  for (const ActiveRuntimeFilter& rf : active_rfs) {
    PushedRuntimeFilter prf;
    prf.always_false = (rf.state != nullptr && rf.state->IsAlwaysFalse());

    if (rf.IsComposite()) {
      prf.col_idx = PushedRuntimeFilter::kCompositeColSentinel;
      prf.col_id = PushedRuntimeFilter::kCompositeColSentinel;
      for (uint32_t pcol : rf.probe_col_indices) {
        out_early_slots->push_back(pcol);
      }

      std::shared_ptr<const RuntimeFilterState> state = rf.state;
      std::vector<uint32_t> probe_cols = rf.probe_col_indices;
      prf.eval_fn = [state = std::move(state),
                     probe_cols = std::move(probe_cols)](
                        const DataChunk& chunk, SelectionVector* in_out_sel,
                        uint32_t* in_out_count) {
        if (state == nullptr || in_out_sel == nullptr ||
            in_out_count == nullptr || *in_out_count == 0) {
          return;
        }
        const SelectionVector* cur_sel =
            in_out_sel->empty() ? nullptr : in_out_sel;
        std::string jsonb_scratch;
        const size_t surviving = state->FilterChunkComposite(
            chunk, probe_cols, cur_sel, *in_out_count, in_out_sel,
            &jsonb_scratch);
        *in_out_count = static_cast<uint32_t>(surviving);
      };
    } else {
      out_early_slots->push_back(rf.probe_col_idx);
      if (rf.table_col_idx < table.columns.size()) {
        const ColumnDef& col_def = table.columns[rf.table_col_idx];
        prf.col_idx = rf.table_col_idx;
        prf.col_id = col_def.col_id;

        if (rf.state != nullptr && rf.state->min_max_valid &&
            rf.state->key_type == col_def.type && !rf.state->min_val.IsNull() &&
            !rf.state->max_val.IsNull()) {
          std::string enc_min;
          KeyCodec::EncodeValueAsc(rf.state->min_val, &enc_min);
          std::string enc_max;
          KeyCodec::EncodeValueAsc(rf.state->max_val, &enc_max);
          prf.encoded_min_key = std::move(enc_min);
          prf.encoded_max_key = std::move(enc_max);
        }
      }

      std::shared_ptr<const RuntimeFilterState> state = rf.state;
      const uint32_t probe_col = rf.probe_col_idx;
      const bool needs_jsonb_scratch =
          (state != nullptr && state->key_type.id == TypeId::JSONB);
      prf.eval_fn = [state = std::move(state), probe_col, needs_jsonb_scratch](
                        const DataChunk& chunk, SelectionVector* in_out_sel,
                        uint32_t* in_out_count) {
        if (state == nullptr || in_out_sel == nullptr ||
            in_out_count == nullptr || *in_out_count == 0) {
          return;
        }
        const SelectionVector* cur_sel =
            in_out_sel->empty() ? nullptr : in_out_sel;
        const uint32_t eval_col = (chunk.column_count() == 1u) ? 0u : probe_col;
        size_t surviving = 0;
        if (needs_jsonb_scratch) {
          std::string jsonb_scratch;
          surviving =
              state->FilterChunk(chunk, eval_col, cur_sel, *in_out_count,
                                 in_out_sel, &jsonb_scratch);
        } else {
          surviving = state->FilterChunk(chunk, eval_col, cur_sel,
                                         *in_out_count, in_out_sel, nullptr);
        }
        *in_out_count = static_cast<uint32_t>(surviving);
      };
    }

    out_pushed_rfs->push_back(std::move(prf));
  }
}

struct OpenedScanSession {
  std::unique_ptr<TableScanSession> session;
  RowStoreScanSession* row_store_ptr = nullptr;
  bool using_columnar = false;
  bool fell_back_to_row_store = false;
  bool short_circuited = false;
};

// Opens `ColumnarScanSession` (when `scan_format == COLUMNAR_PAX` and
// `columnar_manager != nullptr`) with transparent fallback to
// `RowStoreScanSession` whenever `NeedsRowStoreFallback()` is signaled.
[[nodiscard]] Result<OpenedScanSession> OpenUnifiedScanSession(
    StorageFormat scan_format, const TableScanRequest& req,
    const RowStoreScanOptions& row_opts, const ExecContext* exec_ctx) {
  OpenedScanSession out;

  if (scan_format == StorageFormat::COLUMNAR_PAX) {
    ColumnarManager* mgr =
        (exec_ctx != nullptr) ? exec_ctx->services.columnar_manager : nullptr;
    if (mgr != nullptr) {
      auto col_sess = std::make_unique<ColumnarScanSession>(mgr);
      if (Status st = col_sess->Open(req); !st.ok()) {
        return st;
      }
      if (!col_sess->NeedsRowStoreFallback()) {
        out.session = std::move(col_sess);
        out.using_columnar = true;
        return out;
      }
      col_sess->Close();
      out.fell_back_to_row_store = true;
    } else {
      out.fell_back_to_row_store = true;
    }
  }

  auto row_sess = std::make_unique<RowStoreScanSession>(row_opts);
  if (Status st = row_sess->Open(req); !st.ok()) {
    return st;
  }
  out.short_circuited = row_sess->IsShortCircuited();
  out.row_store_ptr = row_sess.get();
  out.session = std::move(row_sess);
  out.using_columnar = false;
  return out;
}

// Publishes scan telemetry counters (RF filtered rows, RocksDB profile stats,
// native PAX columnar stats, and disjoint scan-vs-fused-filter stats) into
// `PipelineTelemetryTable`.
void PublishScanTelemetry(
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node, const PhysicalPlanNode* filter_plan_node,
    bool has_pushed_filter, bool using_columnar, bool fell_back_to_row_store,
    const TableScanTelemetry& table_tel,
    const RowStoreSessionMetrics* row_metrics, uint64_t columnar_filter_rows,
    double columnar_total_ms, double columnar_filter_ms) noexcept {
  if (telemetry == nullptr) {
    return;
  }

  if (plan_node != nullptr && table_tel.rows_filtered_rf > 0) {
    telemetry->AddRfFilteredRows(plan_node, table_tel.rows_filtered_rf);
  }

  if (plan_node != nullptr && row_metrics != nullptr &&
      row_metrics->perf_accum.HasAny()) {
    telemetry->AddProfileStats(plan_node, row_metrics->perf_accum.io_wait_ms,
                               /*lock_wait_ms=*/0.0,
                               row_metrics->perf_accum.multiget_calls,
                               row_metrics->perf_accum.multiget_keys,
                               row_metrics->perf_accum.block_cache_hits,
                               row_metrics->perf_accum.block_cache_misses,
                               row_metrics->perf_accum.storage_bytes_read);
  }

  const uint64_t total_toast_fetches =
      ((row_metrics != nullptr) ? row_metrics->toast_fetches : 0u) +
      table_tel.toast_fetches;
  const uint64_t total_toast_bytes =
      ((row_metrics != nullptr) ? row_metrics->toast_bytes_read : 0u) +
      table_tel.toast_bytes_read;
  if (plan_node != nullptr &&
      (total_toast_fetches > 0 || total_toast_bytes > 0)) {
    telemetry->AddToastStats(plan_node, total_toast_fetches, total_toast_bytes);
  }

  const bool effective_fallback =
      fell_back_to_row_store || table_tel.fell_back_to_row_store;
  if (plan_node != nullptr && (using_columnar || effective_fallback)) {
    telemetry->AddColumnarStats(
        plan_node, table_tel.row_groups_total,
        table_tel.row_groups_pruned_zonemap, table_tel.row_groups_pruned_rf,
        table_tel.mini_blocks_skipped_late_mat, table_tel.delta_rows_merged,
        table_tel.pax_bytes_read, effective_fallback);
  }

  if (has_pushed_filter) {
    std::array<detail::PipelineTelemetryTable::StatDelta, 2> deltas;
    size_t count = 0;

    if (using_columnar) {
      const uint64_t scan_rows =
          (table_tel.rows_scanned >= table_tel.rows_filtered_rf)
              ? (table_tel.rows_scanned - table_tel.rows_filtered_rf)
              : 0u;
      const double scan_ms =
          std::max(0.0, columnar_total_ms - columnar_filter_ms);
      if (plan_node != nullptr) {
        deltas[count++] = {plan_node, scan_rows, scan_ms};
      }
      if (filter_plan_node != nullptr) {
        deltas[count++] = {filter_plan_node, columnar_filter_rows,
                           columnar_filter_ms};
      }
    } else if (row_metrics != nullptr) {
      if (plan_node != nullptr) {
        deltas[count++] = {plan_node, row_metrics->scan_rows,
                           row_metrics->scan_ms};
      }
      if (filter_plan_node != nullptr) {
        deltas[count++] = {filter_plan_node, row_metrics->filter_rows,
                           row_metrics->filter_ms};
      }
    } else {
      // Short-circuited before session execution: register 0-row deltas so
      // `EXPLAIN ANALYZE` shows `(actual rows=0 time=0.00ms)` cleanly.
      if (plan_node != nullptr) {
        deltas[count++] = {plan_node, 0u, 0.0};
      }
      if (filter_plan_node != nullptr) {
        deltas[count++] = {filter_plan_node, 0u, 0.0};
      }
    }

    if (count > 0) {
      telemetry->AddStatsBatch(
          std::span<const detail::PipelineTelemetryTable::StatDelta>(
              deltas.data(), count));
    }
  }
}

}  // namespace

// =============================================================================
// Shared Scan Runtime Filter Helpers (`scan_detail`)
// =============================================================================

namespace scan_detail {

bool ResolveActiveRuntimeFilters(
    std::span<const RuntimeFilterProbeSpec> rf_probes, size_t output_col_count,
    const ExecContext* exec_ctx,
    std::vector<ActiveRuntimeFilter>* out_active_rfs) {
  out_active_rfs->clear();
  if (rf_probes.empty() || exec_ctx == nullptr ||
      !exec_ctx->config.enable_runtime_filter ||
      exec_ctx->state.runtime_filters == nullptr) {
    return false;
  }

  for (const RuntimeFilterProbeSpec& spec : rf_probes) {
    if (spec.IsComposite()) {
      bool valid = true;
      for (uint32_t pcol : spec.probe_col_indices) {
        if (pcol >= output_col_count) {
          valid = false;
          break;
        }
      }
      if (!valid) {
        continue;
      }
    } else if (spec.probe_col_idx >= output_col_count) {
      continue;
    }

    auto state = exec_ctx->state.runtime_filters->Find(spec.filter_id);
    if (state == nullptr || !state->published) {
      continue;
    }
    if (state->IsAlwaysFalse()) {
      out_active_rfs->clear();
      return true;
    }
    out_active_rfs->push_back(ActiveRuntimeFilter{
        std::move(state), spec.probe_col_idx, spec.table_col_idx,
        spec.probe_col_indices, spec.table_col_indices});
  }
  return false;
}

void RunRuntimeFilterCascadeMask(
    const DataChunk& chunk, std::span<const ActiveRuntimeFilter> active_rfs,
    SelectionVector* out_sel, uint32_t* out_count, std::string* jsonb_scratch) {
  out_sel->clear();
  const size_t row_count = chunk.size();
  if (row_count == 0 || active_rfs.empty()) {
    *out_count = static_cast<uint32_t>(row_count);
    return;
  }

  SelectionVector sel_a;
  SelectionVector sel_b;
  const SelectionVector* cur_sel = nullptr;
  const size_t cur_count = RunRuntimeFilterCascade(
      active_rfs, chunk, row_count, &sel_a, &sel_b, &cur_sel, jsonb_scratch);

  if (cur_sel == &sel_a) {
    *out_sel = std::move(sel_a);
  } else if (cur_sel == &sel_b) {
    *out_sel = std::move(sel_b);
  }
  *out_count = static_cast<uint32_t>(cur_count);
}

bool ApplyRuntimeFiltersToChunk(std::span<const ActiveRuntimeFilter> active_rfs,
                                DataChunk* chunk, std::string* jsonb_scratch,
                                uint64_t* out_filtered_rows) {
  if (chunk == nullptr || chunk->size() == 0) {
    return false;
  }
  if (active_rfs.empty()) {
    return true;
  }

  const size_t row_count = chunk->size();
  SelectionVector sel;
  uint32_t cur_count = 0;
  RunRuntimeFilterCascadeMask(*chunk, active_rfs, &sel, &cur_count,
                              jsonb_scratch);

  if (out_filtered_rows != nullptr) {
    *out_filtered_rows += static_cast<uint64_t>(row_count - cur_count);
  }

  if (cur_count == 0) {
    chunk->Reset();
    return false;
  }
  if (cur_count < row_count) {
    chunk->Slice(sel, cur_count);
  }
  return true;
}

}  // namespace scan_detail

// =============================================================================
// Sequential `PhysicalSeqScan`
// =============================================================================

PhysicalSeqScan::PhysicalSeqScan(
    std::shared_ptr<const TableCatalogEntry> table,
    std::vector<uint32_t> projected_col_indices, const Transaction* txn,
    std::vector<RuntimeFilterProbeSpec> rf_probes, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node,
    std::unique_ptr<PhysicalExpr> pushed_filter,
    const PhysicalPlanNode* filter_plan_node, bool preserve_order,
    size_t max_batch_rows, std::optional<ScanReadOptions> read_opts_override,
    StorageFormat scan_format, std::vector<uint8_t> skip_detoast_columns)
    : table_(std::move(table)),
      projected_col_indices_(std::move(projected_col_indices)),
      txn_(txn),
      rf_probes_(std::move(rf_probes)),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node),
      pushed_filter_(std::move(pushed_filter)),
      filter_plan_node_(filter_plan_node),
      preserve_order_(preserve_order),
      max_batch_rows_(max_batch_rows),
      scan_format_(scan_format),
      skip_detoast_columns_(std::move(skip_detoast_columns)),
      read_opts_(read_opts_override.has_value()
                     ? *read_opts_override
                     : scan_detail::SelectScanReadOptions(
                           plan_node, /*is_parallel=*/false,
                           /*null_plan_is_cold=*/true)),
      has_read_opts_override_(read_opts_override.has_value()),
      residual_exec_(exec_ctx) {
  if (table_ != nullptr) {
    output_types_.reserve(projected_col_indices_.size());
    for (uint32_t col_idx : projected_col_indices_) {
      if (col_idx < table_->columns.size()) {
        output_types_.push_back(table_->columns[col_idx].type);
      } else {
        output_types_.push_back(LogicalType{TypeId::INVALID});
      }
    }
  }

  if (exec_ctx_ != nullptr) {
    min_parallel_rows_ = exec_ctx_->config.min_parallel_rows;
    if (exec_ctx_->services.catalog != nullptr && table_ != nullptr) {
      const Transaction* stats_txn =
          (txn_ != nullptr) ? txn_ : exec_ctx_->config.txn;
      const bool cleared_in_txn =
          (stats_txn != nullptr &&
           stats_txn->ddl_journal().HasClearedStatsForTable(table_->table_id));
      if (!cleared_in_txn && exec_ctx_->services.catalog->GetTableStatsVersion(
                                 table_->table_id) > 0u) {
        const LiveTableStatsView live =
            exec_ctx_->services.catalog->GetLiveTableStats(table_->table_id,
                                                           stats_txn);
        if (live.base != nullptr) {
          has_table_stats_ = true;
          estimated_rows_ = static_cast<double>(live.EffectiveRowCount());
        }
      }
    }
  }
}

PhysicalSeqScan::~PhysicalSeqScan() {
  Close();
}

void PhysicalSeqScan::FlushTelemetryOnce() noexcept {
  if (telemetry_flushed_ || !initialized_) {
    return;
  }
  telemetry_flushed_ = true;

  TableScanTelemetry table_tel{};
  std::optional<RowStoreSessionMetrics> row_metrics;
  if (session_ != nullptr) {
    table_tel = session_->Telemetry();
  }
  if (row_store_session_ != nullptr) {
    row_metrics = row_store_session_->Metrics();
  }

  PublishScanTelemetry(
      telemetry_, plan_node_, filter_plan_node_, pushed_filter_ != nullptr,
      using_columnar_session_, fell_back_to_row_store_, table_tel,
      row_metrics.has_value() ? &(*row_metrics) : nullptr,
      columnar_filter_rows_, columnar_total_ms_, columnar_filter_ms_);
}

void PhysicalSeqScan::Close() noexcept {
  if (session_ != nullptr && worker_opened_) {
    session_->CloseWorker(0);
    worker_opened_ = false;
  }
  FlushTelemetryOnce();
  if (session_ != nullptr) {
    session_->Close();
    session_.reset();
  }
  row_store_session_ = nullptr;
}

Result<bool> PhysicalSeqScan::EnsureSessionOpened(size_t batch_cap) {
  if (initialized_) {
    return !short_circuited_ && session_ != nullptr;
  }
  initialized_ = true;

  // 1. Resolve published Runtime Filters and short-circuit immediately on an
  //    empty build side.
  std::vector<ActiveRuntimeFilter> active_rfs;
  if (scan_detail::ResolveActiveRuntimeFilters(rf_probes_, output_types_.size(),
                                               exec_ctx_, &active_rfs)) {
    short_circuited_ = true;
    return false;
  }

  // 2. Decompose fused `pushed_filter_` into single-column pushed predicates
  //    and any complex `residual_filter_`.
  std::vector<PushedColumnPredicate> pushed_preds;
  ExtractPushedAndResidualPredicates(pushed_filter_.get(), *table_,
                                     projected_col_indices_, exec_ctx_,
                                     &pushed_preds, &residual_filter_);
  if (residual_filter_ != nullptr) {
    residual_exec_.AddExpression(*residual_filter_);
  }

  // 3. Wrap resolved Runtime Filters into thread-safe `PushedRuntimeFilter`s.
  std::vector<PushedRuntimeFilter> pushed_rfs;
  std::vector<uint32_t> rf_early_slots;
  BuildPushedRuntimeFilters(*table_, active_rfs, &pushed_rfs, &rf_early_slots);

  // 4. Construct format-agnostic `TableScanRequest` and open `ColumnarScanSession`
  //    (with transparent fallback to `RowStoreScanSession`).
  TableScanRequest req;
  req.table = table_;
  req.projected_col_indices = projected_col_indices_;
  req.txn = txn_;
  req.pushed_predicates = std::move(pushed_preds);
  req.pushed_rfs = std::move(pushed_rfs);
  if (scan_format_ == StorageFormat::COLUMNAR_PAX) {
    ExtractPushedSpatialPredicates(pushed_filter_.get(), *table_,
                                   projected_col_indices_, exec_ctx_,
                                   &req.pushed_spatial_predicates);
  }
  req.preserve_order = preserve_order_;
  req.max_batch_rows = batch_cap;
  if (has_read_opts_override_) {
    req.read_opts_override = read_opts_;
  }
  if (exec_ctx_ != nullptr) {
    req.memory_pool = exec_ctx_->services.memory_pool;
    req.workload_budget = exec_ctx_->state.workload_budget;
    req.activity = exec_ctx_->services.activity;
  }

  RowStoreScanOptions row_opts;
  row_opts.exec_ctx = exec_ctx_;
  row_opts.residual_filter = residual_filter_.get();
  row_opts.extra_early_output_slots = std::move(rf_early_slots);
  row_opts.skip_detoast_columns = skip_detoast_columns_;
  row_opts.initial_read_opts = read_opts_;
  row_opts.has_read_opts_override = has_read_opts_override_;
  row_opts.is_parallel_request = false;
  row_opts.requested_workers = 1;
  row_opts.estimated_rows =
      (estimated_rows_ > 0.0)
          ? estimated_rows_
          : (plan_node_ != nullptr ? plan_node_->estimated_rows : 0.0);
  row_opts.collect_perf = (telemetry_ != nullptr);
  row_opts.time_filter = (pushed_filter_ != nullptr && telemetry_ != nullptr);

  auto open_res =
      OpenUnifiedScanSession(scan_format_, req, row_opts, exec_ctx_);
  if (!open_res.ok()) {
    return open_res.status();
  }

  OpenedScanSession opened = std::move(open_res).value();
  session_ = std::move(opened.session);
  row_store_session_ = opened.row_store_ptr;
  using_columnar_session_ = opened.using_columnar;
  fell_back_to_row_store_ = opened.fell_back_to_row_store;
  short_circuited_ = opened.short_circuited;

  if (short_circuited_) {
    return false;
  }

  if (Status st = session_->OpenWorker(0, 1); !st.ok()) {
    return st;
  }
  worker_opened_ = true;
  return true;
}

Result<SourceResult> PhysicalSeqScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr || table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::GetData called with null chunk, table, or txn");
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }

  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan: projected column index out of bounds");
    }
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::GetData: chunk column count mismatch");
  }

  size_t batch_cap = kStandardVectorSize;
  if (max_batch_rows_ > 0 && pushed_filter_ == nullptr && rf_probes_.empty()) {
    batch_cap = std::min(batch_cap, max_batch_rows_);
  }
  if (chunk->capacity() > 0) {
    batch_cap = std::min(batch_cap, chunk->capacity());
  }

  const bool time_columnar =
      (pushed_filter_ != nullptr && telemetry_ != nullptr);
  const auto call_t0 = time_columnar ? std::chrono::steady_clock::now()
                                     : std::chrono::steady_clock::time_point{};

  auto init_res = EnsureSessionOpened(batch_cap);
  if (!init_res.ok()) {
    return init_res.status();
  }
  if (!init_res.value()) {
    chunk->Reset();
    return SourceResult::FINISHED;
  }

  if (!using_columnar_session_) {
    if (Status st = session_->NextChunk(0, chunk); !st.ok()) {
      return st;
    }
    if (chunk->size() == 0) {
      return SourceResult::FINISHED;
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // Columnar scan loop: `ColumnarScanSession` natively evaluates all pushed
  // predicates and Runtime Filters; evaluate any remaining complex
  // `residual_filter_` here until a non-empty chunk survives or EOF.
  struct ColumnarCallTimer {
    bool enabled = false;
    std::chrono::steady_clock::time_point t0;
    double* total_ms = nullptr;

    ~ColumnarCallTimer() noexcept {
      if (enabled) {
        *total_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
      }
    }
  } timer{time_columnar, call_t0, &columnar_total_ms_};

  while (true) {
    if (Status st = session_->NextChunk(0, chunk); !st.ok()) {
      return st;
    }
    if (chunk->size() == 0) {
      return SourceResult::FINISHED;
    }

    if (residual_filter_ != nullptr && residual_exec_.expression_count() == 1) {
      const size_t in_rows = chunk->size();
      Result<size_t> sel_res = 0u;
      if (time_columnar) {
        const auto ft0 = std::chrono::steady_clock::now();
        sel_res = residual_exec_.Select(*chunk, &residual_sel_);
        const auto ft1 = std::chrono::steady_clock::now();
        columnar_filter_ms_ +=
            std::chrono::duration<double, std::milli>(ft1 - ft0).count();
      } else {
        sel_res = residual_exec_.Select(*chunk, &residual_sel_);
      }

      if (!sel_res.ok()) {
        return sel_res.status();
      }

      const size_t surviving = sel_res.value();
      if (surviving == 0) {
        continue;
      }
      if (surviving < in_rows) {
        chunk->Slice(residual_sel_, surviving);
      }
    }

    columnar_filter_rows_ += chunk->size();
    return SourceResult::HAVE_MORE_OUTPUT;
  }
}

// =============================================================================
// Parallel Morsel-Driven SeqScan (`SeqScanGlobalState` & `SeqScanWorkerSource`)
// =============================================================================

SeqScanGlobalState::~SeqScanGlobalState() noexcept {
  Close();
}

void SeqScanGlobalState::Close() noexcept {
  const bool should_flush =
      !telemetry_flushed &&
      (any_worker_started.load(std::memory_order_acquire) || short_circuited);

  if (should_flush) {
    telemetry_flushed = true;
    TableScanTelemetry table_tel{};
    std::optional<RowStoreSessionMetrics> row_metrics;
    if (session != nullptr) {
      table_tel = session->Telemetry();
    }
    if (row_store_session != nullptr) {
      row_metrics = row_store_session->Metrics();
    }

    uint64_t c_filter_rows = 0;
    double c_total_ms = 0.0;
    double c_filter_ms = 0.0;
    {
      std::lock_guard<std::mutex> lk(stats_mu);
      c_filter_rows = columnar_filter_rows;
      c_total_ms = columnar_total_ms;
      c_filter_ms = columnar_filter_ms;
    }

    PublishScanTelemetry(telemetry, plan_node, filter_plan_node,
                         has_pushed_filter, using_columnar_session,
                         fell_back_to_row_store, table_tel,
                         row_metrics.has_value() ? &(*row_metrics) : nullptr,
                         c_filter_rows, c_total_ms, c_filter_ms);
  }

  if (session != nullptr) {
    session->Close();
    session.reset();
  }
  row_store_session = nullptr;
}

namespace {

class SeqScanWorkerSource final : public PhysicalSource {
 public:
  SeqScanWorkerSource(std::shared_ptr<SeqScanGlobalState> global,
                      uint32_t worker_id)
      : global_(std::move(global)),
        worker_id_(worker_id),
        residual_exec_(global_ != nullptr ? global_->exec_ctx : nullptr) {
    if (global_ != nullptr && global_->using_columnar_session &&
        global_->residual_filter != nullptr) {
      residual_exec_.AddExpression(*global_->residual_filter);
    }
  }

  ~SeqScanWorkerSource() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  void Close() noexcept override {
    if (global_ != nullptr && worker_opened_ && global_->session != nullptr) {
      global_->session->CloseWorker(worker_id_);
      worker_opened_ = false;
    }

    if (global_ != nullptr && global_->using_columnar_session &&
        !local_stats_merged_) {
      local_stats_merged_ = true;
      std::lock_guard<std::mutex> lk(global_->stats_mu);
      global_->columnar_filter_rows += local_columnar_filter_rows_;
      global_->columnar_total_ms += local_columnar_total_ms_;
      global_->columnar_filter_ms += local_columnar_filter_ms_;
    }
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (chunk == nullptr || global_ == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SeqScanWorkerSource::GetData null argument");
    }

    if (global_->short_circuited || global_->session == nullptr) {
      chunk->Reset();
      Close();
      return SourceResult::FINISHED;
    }

    if (!worker_opened_) {
      global_->any_worker_started.store(true, std::memory_order_release);
      if (Status st =
              global_->session->OpenWorker(worker_id_, global_->num_workers);
          !st.ok()) {
        return st;
      }
      worker_opened_ = true;
    }

    if (!global_->using_columnar_session) {
      if (Status st = global_->session->NextChunk(worker_id_, chunk);
          !st.ok()) {
        return st;
      }
      if (chunk->size() == 0) {
        return SourceResult::FINISHED;
      }
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    const bool time_columnar =
        (global_->has_pushed_filter && global_->telemetry != nullptr);
    const auto call_t0 = time_columnar
                             ? std::chrono::steady_clock::now()
                             : std::chrono::steady_clock::time_point{};
    struct WorkerCallTimer {
      bool enabled = false;
      std::chrono::steady_clock::time_point t0;
      double* total_ms = nullptr;

      ~WorkerCallTimer() noexcept {
        if (enabled) {
          *total_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
        }
      }
    } timer{time_columnar, call_t0, &local_columnar_total_ms_};

    while (true) {
      if (Status st = global_->session->NextChunk(worker_id_, chunk);
          !st.ok()) {
        return st;
      }
      if (chunk->size() == 0) {
        return SourceResult::FINISHED;
      }

      if (global_->residual_filter != nullptr &&
          residual_exec_.expression_count() == 1) {
        const size_t in_rows = chunk->size();
        Result<size_t> sel_res = 0u;
        if (time_columnar) {
          const auto ft0 = std::chrono::steady_clock::now();
          sel_res = residual_exec_.Select(*chunk, &residual_sel_);
          const auto ft1 = std::chrono::steady_clock::now();
          local_columnar_filter_ms_ +=
              std::chrono::duration<double, std::milli>(ft1 - ft0).count();
        } else {
          sel_res = residual_exec_.Select(*chunk, &residual_sel_);
        }

        if (!sel_res.ok()) {
          return sel_res.status();
        }

        const size_t surviving = sel_res.value();
        if (surviving == 0) {
          continue;
        }
        if (surviving < in_rows) {
          chunk->Slice(residual_sel_, surviving);
        }
      }

      local_columnar_filter_rows_ += chunk->size();
      return SourceResult::HAVE_MORE_OUTPUT;
    }
  }

 private:
  // Declared FIRST so `global_->residual_filter` outlives `residual_exec_`.
  std::shared_ptr<SeqScanGlobalState> global_;
  uint32_t worker_id_ = 0;
  bool worker_opened_ = false;
  bool local_stats_merged_ = false;
  ExpressionExecutor residual_exec_;
  SelectionVector residual_sel_;
  uint64_t local_columnar_filter_rows_ = 0;
  double local_columnar_total_ms_ = 0.0;
  double local_columnar_filter_ms_ = 0.0;
};

}  // namespace

Result<std::shared_ptr<SeqScanGlobalState>> PhysicalSeqScan::CreateGlobalState(
    uint32_t num_workers, bool allow_dynamic_wait) const {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSeqScan::CreateGlobalState called with null table or txn");
  }
  if (Status st = Catalog::CheckTableSnapshotCompatible(*table_, *txn_);
      !st.ok()) {
    return st;
  }
  for (uint32_t col_idx : projected_col_indices_) {
    if (col_idx >= table_->columns.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalSeqScan: projected column index out of bounds");
    }
  }

  auto global = std::make_shared<SeqScanGlobalState>();
  global->table = table_;
  global->output_types = output_types_;
  global->exec_ctx = exec_ctx_;
  global->telemetry = telemetry_;
  global->plan_node = plan_node_;
  global->filter_plan_node = filter_plan_node_;
  global->scan_format = scan_format_;
  global->has_pushed_filter = (pushed_filter_ != nullptr);
  global->num_workers = std::max<uint32_t>(1, num_workers);

  // 1. Resolve published Runtime Filters once on coordinator.
  std::vector<ActiveRuntimeFilter> active_rfs;
  if (scan_detail::ResolveActiveRuntimeFilters(rf_probes_, output_types_.size(),
                                               exec_ctx_, &active_rfs)) {
    global->short_circuited = true;
    return global;
  }

  // 2. Decompose fused `pushed_filter_` once on coordinator.
  std::vector<PushedColumnPredicate> pushed_preds;
  ExtractPushedAndResidualPredicates(pushed_filter_.get(), *table_,
                                     projected_col_indices_, exec_ctx_,
                                     &pushed_preds, &global->residual_filter);

  // 3. Wrap Runtime Filters into thread-safe `PushedRuntimeFilter`s.
  std::vector<PushedRuntimeFilter> pushed_rfs;
  std::vector<uint32_t> rf_early_slots;
  BuildPushedRuntimeFilters(*table_, active_rfs, &pushed_rfs, &rf_early_slots);

  // 4. Open parallel `ColumnarScanSession` or `RowStoreScanSession`.
  TableScanRequest req;
  req.table = table_;
  req.projected_col_indices = projected_col_indices_;
  req.txn = txn_;
  req.pushed_predicates = std::move(pushed_preds);
  req.pushed_rfs = std::move(pushed_rfs);
  if (scan_format_ == StorageFormat::COLUMNAR_PAX) {
    ExtractPushedSpatialPredicates(pushed_filter_.get(), *table_,
                                   projected_col_indices_, exec_ctx_,
                                   &req.pushed_spatial_predicates);
  }
  req.preserve_order = preserve_order_;
  req.max_batch_rows = kStandardVectorSize;
  if (has_read_opts_override_) {
    req.read_opts_override = read_opts_;
  }
  if (exec_ctx_ != nullptr) {
    req.memory_pool = exec_ctx_->services.memory_pool;
    req.workload_budget = exec_ctx_->state.workload_budget;
    req.activity = exec_ctx_->services.activity;
  }

  RowStoreScanOptions row_opts;
  row_opts.exec_ctx = exec_ctx_;
  row_opts.residual_filter = global->residual_filter.get();
  row_opts.extra_early_output_slots = std::move(rf_early_slots);
  row_opts.skip_detoast_columns = skip_detoast_columns_;
  row_opts.initial_read_opts = read_opts_;
  row_opts.has_read_opts_override = has_read_opts_override_;
  row_opts.allow_dynamic_wait = allow_dynamic_wait;
  row_opts.is_parallel_request = true;
  row_opts.requested_workers = global->num_workers;
  row_opts.estimated_rows =
      (estimated_rows_ > 0.0)
          ? estimated_rows_
          : (plan_node_ != nullptr ? plan_node_->estimated_rows : 0.0);
  row_opts.collect_perf = (telemetry_ != nullptr);
  row_opts.time_filter = (pushed_filter_ != nullptr && telemetry_ != nullptr);

  auto open_res =
      OpenUnifiedScanSession(scan_format_, req, row_opts, exec_ctx_);
  if (!open_res.ok()) {
    return open_res.status();
  }

  OpenedScanSession opened = std::move(open_res).value();
  global->session = std::move(opened.session);
  global->row_store_session = opened.row_store_ptr;
  global->using_columnar_session = opened.using_columnar;
  global->fell_back_to_row_store = opened.fell_back_to_row_store;
  global->short_circuited = opened.short_circuited;
  return global;
}

Result<std::shared_ptr<GlobalSourceState>>
PhysicalSeqScan::CreateGlobalSourceState(const ParallelSourceRequest& req) {
  auto gs_res = CreateGlobalState(req.max_workers, !req.for_streaming_gather);
  if (!gs_res.ok()) {
    return gs_res.status();
  }
  return std::shared_ptr<GlobalSourceState>(std::move(gs_res.value()));
}

std::unique_ptr<PhysicalSource> PhysicalSeqScan::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state, uint32_t worker_id) const {
  auto typed =
      std::static_pointer_cast<SeqScanGlobalState>(std::move(global_state));
  return CreateWorkerSource(std::move(typed), worker_id);
}

std::unique_ptr<PhysicalSource> PhysicalSeqScan::CreateWorkerSource(
    std::shared_ptr<SeqScanGlobalState> global_state,
    uint32_t worker_id) const {
  return std::make_unique<SeqScanWorkerSource>(std::move(global_state),
                                               worker_id);
}

}  // namespace rocksql
