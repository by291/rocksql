// =============================================================================
// binder/bind_ddl_partition.cpp — Declarative Partitioning & Storage-Mode Binder
// =============================================================================
//
// Sibling translation unit of `bind_ddl.cpp` and `bind_ddl_alter.cpp` handling
// semantic binding and Stage 1A validation for PostgreSQL declarative
// partitioning and multi-mode columnar storage options:
//   - `USING heap | pax` and `WITH (...)` option validation & Stage 1A gates
//   - `CREATE TABLE ... PARTITION BY RANGE | LIST | HASH (...)`
//   - `CREATE TABLE ... PARTITION OF parent FOR VALUES ... | DEFAULT`
//   - `Binder::BindPartitionBound` (constant folding, type coercion, encoding)
//   - `Binder::ValidateAttachPartition` & `Binder::ValidateDetachPartition`
//   - `Binder::ValidateAlterPartitionedTableAction` (parent & child guards)
//   - Stage 1A parent direct query/DML/ANALYZE gate
//
// Keeping partitioning logic in this focused TU preserves the 2,500-LOC TU
// ceiling on `bind_ddl.cpp` and `bind_ddl_alter.cpp` and depends strictly on
// lower layers (`common/`, `storage/key_codec.hpp`, `catalog/`, `parser/`).
// =============================================================================

#include "binder/binder_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/partition_directory.hpp"
#include "catalog/partition_interval_math.hpp"
#include "common/base/text_utils.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

using namespace binder_detail;

// Returns a human-readable uppercase label for `strategy` in error messages.
[[nodiscard]] std::string_view PartitionStrategyLabel(
    PartitionStrategy strategy) noexcept {
  switch (strategy) {
    case PartitionStrategy::RANGE:
      return "RANGE";
    case PartitionStrategy::LIST:
      return "LIST";
    case PartitionStrategy::HASH:
      return "HASH";
    case PartitionStrategy::NONE:
      return "NONE";
  }
  return "NONE";
}

// Returns true iff `name` appears in `cols`.
[[nodiscard]] bool ContainsColumnName(const std::vector<std::string>& cols,
                                      std::string_view name) noexcept {
  for (const std::string& c : cols) {
    if (c == name) {
      return true;
    }
  }
  return false;
}

// Constant-evaluates a bound partition bound expression (`CONSTANT`, unary
// `+`/`-`, integer binary arithmetic, or `CAST`). Rejects any non-constant
// expression cleanly with `INVALID_OBJECT_DEFINITION` (`42P17`).
[[nodiscard]] Result<Value> EvalPartitionBoundExpr(const BoundExpr& expr) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
      return static_cast<const BoundConstantExpr&>(expr).value;

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      auto v_res = EvalPartitionBoundExpr(*u.arg);
      if (!v_res.ok()) {
        return v_res.status();
      }
      const Value& v = v_res.value();
      if (v.IsNull()) {
        return Value::Null(u.return_type);
      }
      if (u.op == UnaryOp::PLUS) {
        return v;
      }
      if (u.op != UnaryOp::MINUS) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "partition bound expression must be a constant value");
      }

      switch (v.Type().id) {
        case TypeId::INT4: {
          const int32_t x = v.GetInt4();
          if (x == std::numeric_limits<int32_t>::min()) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "integer out of range in partition bound");
          }
          return Value::MakeInt4(-x);
        }
        case TypeId::INT8: {
          const int64_t x = v.GetInt8();
          if (x == std::numeric_limits<int64_t>::min()) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range in partition bound");
          }
          return Value::MakeInt8(-x);
        }
        case TypeId::FLOAT8:
          return Value::MakeFloat8(-v.GetFloat8());
        case TypeId::NUMERIC:
          return Value::MakeNumeric(-v.GetNumeric(), v.Type().precision,
                                    v.Type().scale);
        default:
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "unsupported unary negation in partition bound expression");
      }
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      auto l_res = EvalPartitionBoundExpr(*b.left);
      if (!l_res.ok()) {
        return l_res.status();
      }
      auto r_res = EvalPartitionBoundExpr(*b.right);
      if (!r_res.ok()) {
        return r_res.status();
      }
      const Value& lv = l_res.value();
      const Value& rv = r_res.value();
      if (lv.IsNull() || rv.IsNull()) {
        return Value::Null(b.return_type);
      }
      if (b.return_type.id != TypeId::INT4 &&
          b.return_type.id != TypeId::INT8) {
        return Status::Error(
            SqlState::INVALID_OBJECT_DEFINITION,
            "partition bound expression must be a constant value");
      }
      const int64_t l =
          (lv.Type().id == TypeId::INT4) ? lv.GetInt4() : lv.GetInt8();
      const int64_t r =
          (rv.Type().id == TypeId::INT4) ? rv.GetInt4() : rv.GetInt8();
      int64_t res = 0;
      switch (b.op) {
        case BinaryOp::ADD:
          if (__builtin_add_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range in partition bound");
          }
          break;
        case BinaryOp::SUB:
          if (__builtin_sub_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range in partition bound");
          }
          break;
        case BinaryOp::MUL:
          if (__builtin_mul_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range in partition bound");
          }
          break;
        case BinaryOp::DIV:
          if (r == 0) {
            return Status::Error(SqlState::DIVISION_BY_ZERO,
                                 "division by zero in partition bound");
          }
          if (l == std::numeric_limits<int64_t>::min() && r == -1) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range in partition bound");
          }
          res = l / r;
          break;
        default:
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "partition bound expression must be a constant value");
      }

      if (b.return_type.id == TypeId::INT4) {
        if (res < std::numeric_limits<int32_t>::min() ||
            res > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range in partition bound");
        }
        return Value::MakeInt4(static_cast<int32_t>(res));
      }
      return Value::MakeInt8(res);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      auto v_res = EvalPartitionBoundExpr(*c.arg);
      if (!v_res.ok()) {
        return v_res.status();
      }
      return v_res.value().CastTo(c.return_type);
    }

    default:
      return Status::Error(
          SqlState::INVALID_OBJECT_DEFINITION,
          "partition bound expression must be a constant value");
  }
}

// Binds, constant-evaluates, casts to `key_type`, canonicalizes floating-point
// `-0.0` / rejects `NaN`, and MemComparable-encodes one concrete `VALUE` datum.
// When `allow_null` is true and the expression evaluates to SQL `NULL`, sets
// `*out_is_null = true` and returns an empty `PartitionBoundDatum`.
[[nodiscard]] Result<PartitionBoundDatum> BindBoundValueDatum(
    const ast::Expr& expr, const LogicalType& key_type,
    const CatalogView& catalog, bool allow_null, bool* out_is_null) {
  if (out_is_null != nullptr) {
    *out_is_null = false;
  }

  BindContext empty_ctx;
  empty_ctx.allow_aggregates = false;
  empty_ctx.catalog = catalog;

  auto bound_res = BindExpr(expr, empty_ctx, key_type);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (ExprContainsSubquery(*bound_res.value())) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot use subquery in partition bound expression");
  }
  if (ExprContainsParam(*bound_res.value())) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "cannot use parameter in partition bound expression");
  }

  auto coerced_res =
      CoerceForAssignment(std::move(bound_res).value(), expr, key_type);
  if (!coerced_res.ok()) {
    return coerced_res.status();
  }

  auto eval_res = EvalPartitionBoundExpr(*coerced_res.value());
  if (!eval_res.ok()) {
    return eval_res.status();
  }

  Value val = std::move(eval_res).value();
  if (val.IsNull()) {
    if (!allow_null) {
      return Status::Error(SqlState::INVALID_OBJECT_DEFINITION,
                           "cannot specify NULL in RANGE partition bound");
    }
    if (out_is_null != nullptr) {
      *out_is_null = true;
    }
    return PartitionBoundDatum{};
  }

  if (val.Type() != key_type) {
    auto cast_res = val.CastTo(key_type);
    if (!cast_res.ok()) {
      return cast_res.status();
    }
    val = std::move(cast_res).value();
  }

  // Canonicalize `-0.0` -> `+0.0` and reject `NaN` in declarative partition
  // bounds so bound comparisons remain strictly total-ordered.
  if (val.Type().id == TypeId::FLOAT8) {
    const double d = val.GetFloat8();
    if (std::isnan(d)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "cannot use NaN in partition bound specification");
    }
    if (d == 0.0) {
      val = Value::MakeFloat8(0.0);
    }
  }

  PartitionBoundDatum datum;
  datum.kind = PartitionBoundKind::VALUE;
  KeyCodec::EncodeValueAsc(val, &datum.encoded_asc_key);
  datum.typed_value = std::move(val);
  return datum;
}

// Helper to resolve parent partition key column types in declared key order.
[[nodiscard]] Result<std::vector<LogicalType>> ResolveParentKeyTypes(
    const TableCatalogEntry& parent) {
  if (!parent.IsPartitionedParent() || !parent.partition_spec.has_value()) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a partitioned table",
                          parent.table_name);
  }

  const PartitionSpec& spec = *parent.partition_spec;
  std::vector<LogicalType> key_types;
  key_types.reserve(spec.key_col_ids.size());

  for (uint32_t col_id : spec.key_col_ids) {
    const auto idx = parent.FindColumnIndexById(col_id);
    if (!idx.has_value()) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "partitioned table \"{}\" references missing key column id {}",
          parent.table_name, col_id);
    }
    key_types.push_back(parent.columns[*idx].type);
  }

  return key_types;
}

// Returns true iff `mode` belongs to the `{NONE, REPLICA}` heap mode family.
[[nodiscard]] bool IsHeapModeFamily(ColumnarStorageMode mode) noexcept {
  return mode == ColumnarStorageMode::NONE ||
         mode == ColumnarStorageMode::REPLICA;
}

// Converts a positive temporal `PgInterval` into PostgreSQL-equivalent total
// microseconds (`1 month = 30 days`) for deterministic `retention >=
// columnar_tier_after` validation.
[[nodiscard]] Int128 IntervalToComparableUsecs(const PgInterval& iv) noexcept {
  constexpr int64_t kUsecsPerDay = 86400LL * 1000000LL;
  return (Int128{iv.months} * Int128{30} + Int128{iv.days}) *
             Int128{kUsecsPerDay} +
         Int128{iv.usecs};
}

// Returns true iff `options` contains a `columnar_tier` storage option.
[[nodiscard]] bool HasColumnarTierOption(
    const ast::TableStorageOptions& options) noexcept {
  for (const ast::TableStorageOption& opt : options) {
    std::string key;
    key.reserve(opt.key.size());
    for (char ch : opt.key) {
      key.push_back(text_utils::ToLowerAscii(ch));
    }
    if (key == "columnar_tier") {
      return true;
    }
  }
  return false;
}

}  // namespace

// -----------------------------------------------------------------------------
// Public `Binder` Partitioning Entry Points
// -----------------------------------------------------------------------------

Result<PartitionBoundSpec> Binder::BindPartitionBound(
    const TableCatalogEntry& parent, const ast::PartitionBoundAst& ast_bound,
    const CatalogView& catalog, bool check_existing_overlap) {
  auto key_types_res = ResolveParentKeyTypes(parent);
  if (!key_types_res.ok()) {
    return key_types_res.status();
  }
  const std::vector<LogicalType>& key_types = key_types_res.value();
  const PartitionStrategy strategy = parent.partition_spec->strategy;

  PartitionBoundSpec bound;

  if (ast_bound.is_default) {
    if (strategy == PartitionStrategy::HASH) {
      return Status::Error(
          SqlState::INVALID_OBJECT_DEFINITION,
          "a hash-partitioned table may not have a default partition");
    }
    if (parent.partition_policy.has_value() &&
        parent.partition_policy->partition_interval.is_set) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "cannot create DEFAULT partition on table with partition_interval "
          "enabled");
    }
    bound.is_default = true;
  } else {
    if (ast_bound.strategy != strategy) {
      return Status::Errorf(
          SqlState::INVALID_OBJECT_DEFINITION,
          "invalid bound specification for {} partitioned table \"{}\"",
          PartitionStrategyLabel(strategy), parent.table_name);
    }

    switch (strategy) {
      case PartitionStrategy::RANGE: {
        if (ast_bound.range_lower.size() != key_types.size() ||
            ast_bound.range_upper.size() != key_types.size()) {
          return Status::Errorf(
              SqlState::INVALID_OBJECT_DEFINITION,
              "FROM/TO bound lists must each contain {} column(s) for "
              "partitioned table \"{}\"",
              key_types.size(), parent.table_name);
        }

        auto convert_tuple =
            [&](const std::vector<ast::PartitionBoundDatumAst>& src,
                std::vector<PartitionBoundDatum>* dst) -> Status {
          dst->reserve(src.size());
          for (size_t i = 0; i < src.size(); ++i) {
            if (src[i].kind == PartitionBoundKind::MINVALUE) {
              PartitionBoundDatum d;
              d.kind = PartitionBoundKind::MINVALUE;
              dst->push_back(std::move(d));
              continue;
            }
            if (src[i].kind == PartitionBoundKind::MAXVALUE) {
              PartitionBoundDatum d;
              d.kind = PartitionBoundKind::MAXVALUE;
              dst->push_back(std::move(d));
              continue;
            }
            if (src[i].value_expr == nullptr) {
              return Status::Error(SqlState::SYNTAX_ERROR,
                                   "RANGE partition bound missing expression");
            }
            auto d_res = BindBoundValueDatum(*src[i].value_expr, key_types[i],
                                             catalog, /*allow_null=*/false,
                                             nullptr);
            if (!d_res.ok()) {
              return d_res.status();
            }
            dst->push_back(std::move(d_res).value());
          }
          return Status::Ok();
        };

        if (Status st = convert_tuple(ast_bound.range_lower, &bound.range_lower);
            !st.ok()) {
          return st;
        }
        if (Status st = convert_tuple(ast_bound.range_upper, &bound.range_upper);
            !st.ok()) {
          return st;
        }
        break;
      }

      case PartitionStrategy::LIST: {
        if (key_types.size() != 1u) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "LIST partitioning requires exactly one partition key column");
        }
        if (ast_bound.list_values.empty()) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "LIST partition bound requires at least one value");
        }

        std::unordered_set<std::string> seen_encoded;
        seen_encoded.reserve(ast_bound.list_values.size());

        for (const ast::PartitionBoundDatumAst& item : ast_bound.list_values) {
          if (item.value_expr == nullptr) {
            return Status::Error(SqlState::SYNTAX_ERROR,
                                 "LIST partition bound missing expression");
          }
          bool is_null = false;
          auto d_res = BindBoundValueDatum(*item.value_expr, key_types[0],
                                           catalog, /*allow_null=*/true,
                                           &is_null);
          if (!d_res.ok()) {
            return d_res.status();
          }
          if (is_null) {
            if (bound.list_has_null) {
              return Status::Error(
                  SqlState::INVALID_OBJECT_DEFINITION,
                  "duplicate NULL value in LIST partition bound");
            }
            bound.list_has_null = true;
            continue;
          }
          if (!seen_encoded.insert(d_res.value().encoded_asc_key).second) {
            return Status::Error(
                SqlState::INVALID_OBJECT_DEFINITION,
                "duplicate value in LIST partition bound specification");
          }
          bound.list_values.push_back(std::move(d_res).value());
        }

        std::sort(bound.list_values.begin(), bound.list_values.end(),
                  [](const PartitionBoundDatum& a,
                     const PartitionBoundDatum& b) {
                    return a.encoded_asc_key < b.encoded_asc_key;
                  });
        break;
      }

      case PartitionStrategy::HASH: {
        if (ast_bound.hash_modulus <= 0 ||
            ast_bound.hash_modulus >
                static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "modulus for hash partition must be a positive integer");
        }
        if (ast_bound.hash_remainder < 0 ||
            ast_bound.hash_remainder >= ast_bound.hash_modulus) {
          return Status::Error(
              SqlState::INVALID_OBJECT_DEFINITION,
              "remainder for hash partition must be less than modulus and "
              "non-negative");
        }
        bound.hash_modulus = static_cast<uint32_t>(ast_bound.hash_modulus);
        bound.hash_remainder = static_cast<uint32_t>(ast_bound.hash_remainder);
        break;
      }

      case PartitionStrategy::NONE:
        return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                             "target table is not partitioned");
    }
  }

  // Validate structural invariants (`lower < upper`, modulus/remainder,
  // `DEFAULT` disallowed on `HASH`) and, when requested, non-overlap against
  // all currently attached sibling partitions via `PartitionDirectory`.
  if (check_existing_overlap) {
    if (auto dir = catalog.GetPartitionDirectory(parent.table_id);
        dir != nullptr) {
      if (Status st = dir->ValidateNewBound(bound); !st.ok()) {
        return st;
      }
      return bound;
    }
  }

  auto empty_dir_res = PartitionDirectory::Build(parent, {});
  if (!empty_dir_res.ok()) {
    return empty_dir_res.status();
  }
  if (Status st = empty_dir_res.value().ValidateNewBound(bound); !st.ok()) {
    return st;
  }

  return bound;
}

Result<PartitionBoundSpec> Binder::ValidateAttachPartition(
    const TableCatalogEntry& parent, const TableCatalogEntry& child,
    const ast::PartitionBoundAst& ast_bound, const CatalogView& catalog) {
  if (!parent.IsPartitionedParent()) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a partitioned table",
                          parent.table_name);
  }
  if (child.table_id == parent.table_id) {
    return Status::Errorf(
        SqlState::INVALID_OBJECT_DEFINITION,
        "cannot attach table \"{}\" as a partition of itself",
        child.table_name);
  }
  if (child.IsPartitionedParent()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "multi-level subpartitioning (attaching a partitioned table) is not "
        "supported");
  }
  if (child.IsPartitionChild()) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is already a partition", child.table_name);
  }
  if (child.schema_name != parent.schema_name) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cross-schema partitions are not supported (parent schema \"{}\", "
        "child schema \"{}\")",
        parent.schema_name, child.schema_name);
  }

  // Storage-mode compatibility and index guards:
  //   - `APPEND_ONLY` parent accepts ONLY `APPEND_ONLY` children with zero
  //     indexes, zero explicit PK/UNIQUE, and zero outgoing FKs (zero-copy).
  //   - `TIERED` parent accepts `NONE` or `REPLICA` children ONLY when the
  //     child has zero secondary/sidecar indexes and zero non-PK UNIQUE
  //     constraints (rejecting `APPEND_ONLY` or indexed children with `0A000`).
  //   - `{NONE, REPLICA}` parent requires a `{NONE, REPLICA}` child.
  const ColumnarStorageMode parent_mode = parent.EffectiveColumnarMode();
  const ColumnarStorageMode child_mode = child.EffectiveColumnarMode();
  if (parent_mode == ColumnarStorageMode::APPEND_ONLY) {
    if (child_mode != ColumnarStorageMode::APPEND_ONLY) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot attach non-append_only table to append_only (USING pax) "
          "partitioned table");
    }
    if (!child.indexes.empty() || !child.has_hidden_rowid ||
        !child.foreign_keys.empty()) {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot attach table \"{}\" with indexes or key constraints to "
          "append_only (USING pax) partitioned table \"{}\"",
          child.table_name, parent.table_name);
    }
  } else if (parent_mode == ColumnarStorageMode::TIERED) {
    if (!IsHeapModeFamily(child_mode)) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot attach partition across incompatible columnar storage mode "
          "families");
    }
    if (!child.indexes.empty()) {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot attach table \"{}\" with secondary indexes or non-PRIMARY "
          "KEY UNIQUE constraints to tiered partitioned table \"{}\"",
          child.table_name, parent.table_name);
    }
  } else if (!IsHeapModeFamily(parent_mode) || !IsHeapModeFamily(child_mode)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot attach partition across incompatible columnar storage mode "
        "families");
  }

  // Strict ordinal & type parity contract (shifted physical `col_id`s from
  // prior `DROP`/`ADD COLUMN` on `child` are explicitly permitted).
  const uint32_t parent_user_cols = UserColumnCount(parent);
  const uint32_t child_user_cols = UserColumnCount(child);
  if (child_user_cols != parent_user_cols) {
    return Status::Errorf(
        SqlState::WRONG_OBJECT_TYPE,
        "child table \"{}\" has {} column(s) but partitioned parent \"{}\" has "
        "{} column(s)",
        child.table_name, child_user_cols, parent.table_name, parent_user_cols);
  }

  for (uint32_t i = 0; i < parent_user_cols; ++i) {
    const ColumnDef& pcol = parent.columns[i];
    const ColumnDef& ccol = child.columns[i];

    if (ccol.name != pcol.name) {
      return Status::Errorf(
          SqlState::WRONG_OBJECT_TYPE,
          "child table \"{}\" column {} is named \"{}\" but parent \"{}\" "
          "expects \"{}\" in ordinal order",
          child.table_name, i + 1u, ccol.name, parent.table_name, pcol.name);
    }
    if (ccol.type != pcol.type) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "child table \"{}\" has different type {} for column \"{}\" "
          "(expected {})",
          child.table_name, ccol.type.Name(), ccol.name, pcol.type.Name());
    }
    if (!pcol.nullable && ccol.nullable) {
      return Status::Errorf(
          SqlState::WRONG_OBJECT_TYPE,
          "column \"{}\" in child table \"{}\" must be marked NOT NULL",
          ccol.name, child.table_name);
    }
    if (ccol.identity != IdentityKind::NONE) {
      return Status::Errorf(
          SqlState::WRONG_OBJECT_TYPE,
          "table \"{}\" being attached contains an identity column \"{}\"",
          child.table_name, ccol.name);
    }
  }

  // Exact PRIMARY KEY & hidden `_rowid` parity contract.
  if (child.has_hidden_rowid != parent.has_hidden_rowid ||
      child.pk_col_indices != parent.pk_col_indices) {
    return Status::Errorf(
        SqlState::WRONG_OBJECT_TYPE,
        "child table \"{}\" PRIMARY KEY does not match partitioned parent "
        "\"{}\"",
        child.table_name, parent.table_name);
  }

  return Binder::BindPartitionBound(parent, ast_bound, catalog,
                                    /*check_existing_overlap=*/true);
}

Status Binder::ValidateDetachPartition(const TableCatalogEntry& parent,
                                       const TableCatalogEntry& child) {
  if (!parent.IsPartitionedParent()) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a partitioned table",
                          parent.table_name);
  }
  if (child.parent_table_id != parent.table_id) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a partition of \"{}\"",
                          child.table_name, parent.table_name);
  }
  if (child.IsTieredCold()) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot detach cold tiered partition \"{}\"; run ALTER TABLE ... SET "
        "(columnar_tier = 'hot') first",
        child.table_name);
  }
  return Status::Ok();
}

Status Binder::ValidateAlterPartitionedTableAction(
    const TableCatalogEntry& table, const ast::AlterTableAction& action,
    const CatalogView& catalog) {
  // Enforce `columnar_tier` targeting and single-option isolation rules across
  // standalone tables, partitioned parents, and partition children alike.
  if ((action.kind == ast::AlterTableActionKind::SET_RELOPTIONS ||
       action.kind == ast::AlterTableActionKind::RESET_RELOPTIONS) &&
      HasColumnarTierOption(action.storage_options)) {
    if (!table.IsPartitionChild() ||
        table.EffectiveColumnarMode() != ColumnarStorageMode::TIERED) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_tier can only be set on a child partition of a tiered "
          "partitioned table");
    }
    if (action.storage_options.size() > 1u) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot combine columnar_tier transition with other ALTER TABLE "
          "actions or storage options");
    }
  }

  // Secondary indexes and non-PRIMARY KEY UNIQUE constraints are disallowed on
  // all `TIERED` tables (both parent and child partitions).
  if (table.EffectiveColumnarMode() == ColumnarStorageMode::TIERED) {
    if (action.kind == ast::AlterTableActionKind::ADD_UNIQUE ||
        (action.kind == ast::AlterTableActionKind::ADD_COLUMN &&
         action.column_spec.is_unique)) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "secondary indexes and non-PRIMARY KEY UNIQUE constraints are not "
          "supported on columnar_mode = 'tiered' tables");
    }
  }

  // `APPEND_ONLY` (`USING pax`) tables disallow PRIMARY KEY, UNIQUE, and
  // FOREIGN KEY constraints (both outgoing and incoming).
  if (table.EffectiveColumnarMode() == ColumnarStorageMode::APPEND_ONLY) {
    if (action.kind == ast::AlterTableActionKind::ADD_PRIMARY_KEY ||
        action.kind == ast::AlterTableActionKind::ADD_UNIQUE ||
        action.kind == ast::AlterTableActionKind::ADD_FOREIGN_KEY ||
        (action.kind == ast::AlterTableActionKind::ADD_COLUMN &&
         (action.column_spec.is_primary_key || action.column_spec.is_unique ||
          !action.column_spec.foreign_keys.empty()))) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "PRIMARY KEY, UNIQUE, and FOREIGN KEY constraints are not supported "
          "on append_only (USING pax) tables");
    }
  }

  // Reject incoming `ALTER TABLE ... ADD FOREIGN KEY ... REFERENCES ao_t`
  // targeting an `APPEND_ONLY` table (`0A000`).
  if (action.kind == ast::AlterTableActionKind::ADD_FOREIGN_KEY) {
    auto ref_res = catalog.ResolveTable(action.fk_spec.ref_schema,
                                        action.fk_spec.ref_table);
    if (ref_res.ok() && ref_res.value() != nullptr &&
        ref_res.value()->EffectiveColumnarMode() ==
            ColumnarStorageMode::APPEND_ONLY) {
      return Status::Errorf(
          SqlState::FEATURE_NOT_SUPPORTED,
          "foreign key referencing append_only (USING pax) table \"{}\" is not "
          "supported",
          ref_res.value()->table_name);
    }
  }
  if (action.kind == ast::AlterTableActionKind::ADD_COLUMN) {
    for (const ast::ForeignKeySpec& fk : action.column_spec.foreign_keys) {
      auto ref_res = catalog.ResolveTable(fk.ref_schema, fk.ref_table);
      if (ref_res.ok() && ref_res.value() != nullptr &&
          ref_res.value()->EffectiveColumnarMode() ==
              ColumnarStorageMode::APPEND_ONLY) {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "foreign key referencing append_only (USING pax) table \"{}\" is "
            "not supported",
            ref_res.value()->table_name);
      }
    }
  }

  if (table.IsPartitionedParent()) {
    switch (action.kind) {
      case ast::AlterTableActionKind::ADD_COLUMN:
        if (action.column_spec.is_primary_key) {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "ALTER TABLE ADD COLUMN ... PRIMARY KEY on a partitioned table "
              "is not supported in Stage 1A");
        }
        if (action.column_spec.is_unique) {
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "unique constraint on partitioned table \"{}\" must include all "
              "partitioning columns",
              table.table_name);
        }
        return Status::Ok();

      case ast::AlterTableActionKind::ADD_PRIMARY_KEY:
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "ALTER TABLE ADD PRIMARY KEY on a partitioned table is not "
            "supported in Stage 1A");

      case ast::AlterTableActionKind::DROP_CONSTRAINT: {
        const std::string pk_name = table.EffectivePkName();
        if (!pk_name.empty() && action.constraint_name == pk_name) {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "ALTER TABLE DROP PRIMARY KEY on a partitioned table is not "
              "supported in Stage 1A");
        }
        return Status::Ok();
      }

      case ast::AlterTableActionKind::ADD_UNIQUE: {
        if (!table.partition_spec.has_value()) {
          return Status::Ok();
        }
        for (uint32_t key_col_id : table.partition_spec->key_col_ids) {
          const auto idx = table.FindColumnIndexById(key_col_id);
          if (!idx.has_value()) {
            continue;
          }
          const std::string& key_name = table.columns[*idx].name;
          if (!ContainsColumnName(action.unique_spec.columns, key_name)) {
            return Status::Errorf(
                SqlState::FEATURE_NOT_SUPPORTED,
                "unique constraint on partitioned table \"{}\" must include "
                "all partitioning columns (missing \"{}\")",
                table.table_name, key_name);
          }
        }
        return Status::Ok();
      }

      case ast::AlterTableActionKind::DROP_COLUMN:
      case ast::AlterTableActionKind::ALTER_COLUMN_TYPE: {
        if (table.partition_spec.has_value()) {
          for (uint32_t key_col_id : table.partition_spec->key_col_ids) {
            const auto idx = table.FindColumnIndexById(key_col_id);
            if (idx.has_value() && table.columns[*idx].name == action.col_name) {
              return Status::Errorf(
                  SqlState::FEATURE_NOT_SUPPORTED,
                  "cannot drop or alter type of column \"{}\" used in "
                  "partition key of \"{}\"",
                  action.col_name, table.table_name);
            }
          }
        }
        return Status::Ok();
      }

      default:
        return Status::Ok();
    }
  }

  if (table.IsPartitionChild()) {
    switch (action.kind) {
      case ast::AlterTableActionKind::ADD_COLUMN:
      case ast::AlterTableActionKind::DROP_COLUMN:
      case ast::AlterTableActionKind::RENAME_COLUMN:
      case ast::AlterTableActionKind::ALTER_COLUMN_TYPE:
      case ast::AlterTableActionKind::ADD_PRIMARY_KEY:
      case ast::AlterTableActionKind::ATTACH_PARTITION:
      case ast::AlterTableActionKind::DETACH_PARTITION:
        return Status::Errorf(
            SqlState::WRONG_OBJECT_TYPE,
            "cannot alter inherited schema of partition \"{}\" directly; "
            "alter parent table instead",
            table.table_name);

      case ast::AlterTableActionKind::DROP_NOT_NULL: {
        auto parent_res = catalog.GetTableById(table.parent_table_id);
        if (parent_res.ok() && parent_res.value() != nullptr) {
          const TableCatalogEntry& parent = *parent_res.value();
          if (auto pidx = parent.FindColumnIndex(action.col_name);
              pidx.has_value() && !parent.columns[*pidx].nullable) {
            return Status::Errorf(
                SqlState::WRONG_OBJECT_TYPE,
                "column \"{}\" is marked NOT NULL in parent table \"{}\"",
                action.col_name, parent.table_name);
          }
        }
        return Status::Ok();
      }

      case ast::AlterTableActionKind::DROP_CONSTRAINT: {
        const std::string pk_name = table.EffectivePkName();
        if (!pk_name.empty() && action.constraint_name == pk_name) {
          return Status::Errorf(
              SqlState::WRONG_OBJECT_TYPE,
              "cannot drop inherited primary key constraint \"{}\" of "
              "partition \"{}\"",
              action.constraint_name, table.table_name);
        }
        for (const CheckConstraintDef& chk : table.check_constraints) {
          if (chk.name == action.constraint_name && chk.is_inherited) {
            return Status::Errorf(
                SqlState::WRONG_OBJECT_TYPE,
                "cannot drop inherited constraint \"{}\" of partition \"{}\"",
                action.constraint_name, table.table_name);
          }
        }
        for (const ForeignKeyConstraintDef& fk : table.foreign_keys) {
          if (fk.name == action.constraint_name && fk.is_inherited) {
            return Status::Errorf(
                SqlState::WRONG_OBJECT_TYPE,
                "cannot drop inherited constraint \"{}\" of partition \"{}\"",
                action.constraint_name, table.table_name);
          }
        }
        for (const IndexCatalogEntry& idx : table.indexes) {
          if (idx.index_name == action.constraint_name &&
              idx.parent_index_id != 0) {
            return Status::Errorf(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop inherited unique constraint \"{}\" of partition "
                "\"{}\"",
                action.constraint_name, table.table_name);
          }
        }
        return Status::Ok();
      }

      case ast::AlterTableActionKind::SET_RELOPTIONS:
      case ast::AlterTableActionKind::RESET_RELOPTIONS: {
        // Mode-family and parent-level tiered lifecycle options MUST be altered
        // on the partitioned parent table so all children stay homogeneous;
        // child-level `columnar_tier` and `columnar_order_by` remain allowed.
        for (const ast::TableStorageOption& opt : action.storage_options) {
          std::string lower;
          lower.reserve(opt.key.size());
          for (char ch : opt.key) {
            lower.push_back(text_utils::ToLowerAscii(ch));
          }
          if (lower == "columnar_mode") {
            return Status::Errorf(
                SqlState::FEATURE_NOT_SUPPORTED,
                "cannot change columnar_mode directly on partition \"{}\"; "
                "alter parent table instead",
                table.table_name);
          }
          if (lower == "columnar_replica" &&
              table.EffectiveColumnarMode() == ColumnarStorageMode::TIERED) {
            return Status::Errorf(
                SqlState::FEATURE_NOT_SUPPORTED,
                "cannot set or reset columnar_replica on tiered partition "
                "\"{}\"; use columnar_hot_replica on parent table instead",
                table.table_name);
          }
          if (lower == "columnar_hot_replica" ||
              lower == "columnar_tier_after") {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "storage parameter \"{}\" can only be set on a partitioned "
                "parent table",
                lower);
          }
        }
        return Status::Ok();
      }

      default:
        return Status::Ok();
    }
  }

  return Status::Ok();
}

Status Binder::ApplyPartitionPolicyOptions(
    bool is_partitioned, const std::optional<PartitionSpec>& partition_spec,
    std::span<const ColumnDef> columns,
    ColumnarStorageMode effective_columnar_mode,
    const BoundTableStorageOptions& opts, bool is_reset,
    std::optional<PartitionLifecyclePolicy>* policy) {
  if (policy == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "null policy pointer in ApplyPartitionPolicyOptions");
  }

  const bool touches_policy = opts.partition_interval.has_value() ||
                              opts.retention.has_value() ||
                              opts.partition_precreate.has_value() ||
                              opts.columnar_tier_after.has_value();

  // If the table is transitioning off `TIERED` mode and no explicit
  // `columnar_tier_after` option was passed, clear any previously configured
  // `tier_after` policy cleanly.
  if (!touches_policy) {
    if (effective_columnar_mode != ColumnarStorageMode::TIERED &&
        policy->has_value() && (*policy)->tier_after.is_set) {
      (*policy)->tier_after = PartitionIntervalValue{};
      if (!(*policy)->partition_interval.is_set &&
          !(*policy)->retention.is_set &&
          (*policy)->auto_create_lookahead == 2u) {
        policy->reset();
      }
    }
    return Status::Ok();
  }

  if (!is_partitioned || !partition_spec.has_value()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "partition_interval, retention, partition_precreate, and "
        "columnar_tier_after are only valid on partitioned parent tables");
  }
  if (partition_spec->strategy != PartitionStrategy::RANGE ||
      partition_spec->key_col_ids.size() != 1u) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "partition_interval, retention, partition_precreate, and "
        "columnar_tier_after require a single-column RANGE partitioned table");
  }

  const uint32_t key_col_id = partition_spec->key_col_ids[0];
  std::optional<LogicalType> key_type;
  for (const ColumnDef& col : columns) {
    if (col.col_id == key_col_id) {
      key_type = col.type;
      break;
    }
  }
  if (!key_type.has_value()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "partition key column missing during policy binding");
  }

  PartitionLifecyclePolicy next = policy->value_or(PartitionLifecyclePolicy{});

  if (opts.partition_interval.has_value()) {
    if (is_reset) {
      next.partition_interval = PartitionIntervalValue{};
    } else {
      auto iv_res =
          ParsePartitionIntervalOption(*opts.partition_interval, *key_type);
      if (!iv_res.ok()) {
        return iv_res.status();
      }
      next.partition_interval = iv_res.value();
    }
  }

  if (opts.retention.has_value()) {
    if (is_reset) {
      next.retention = PartitionIntervalValue{};
    } else {
      auto ret_res = ParseTemporalPolicyIntervalOption(
          *opts.retention, *key_type, "retention");
      if (!ret_res.ok()) {
        return ret_res.status();
      }
      next.retention = ret_res.value();
    }
  }

  if (opts.columnar_tier_after.has_value()) {
    if (is_reset) {
      next.tier_after = PartitionIntervalValue{};
    } else {
      if (effective_columnar_mode != ColumnarStorageMode::TIERED) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "columnar_tier_after is only valid when columnar_mode = 'tiered'");
      }
      auto ta_res = ParseTemporalPolicyIntervalOption(
          *opts.columnar_tier_after, *key_type, "columnar_tier_after");
      if (!ta_res.ok()) {
        return ta_res.status();
      }
      next.tier_after = ta_res.value();
    }
  } else if (effective_columnar_mode != ColumnarStorageMode::TIERED) {
    next.tier_after = PartitionIntervalValue{};
  }

  if (opts.partition_precreate.has_value()) {
    if (is_reset) {
      next.auto_create_lookahead = 2u;
    } else {
      const bool is_temporal = (key_type->id == TypeId::DATE ||
                                key_type->id == TypeId::TIMESTAMP ||
                                key_type->id == TypeId::TIMESTAMPTZ);
      if (!is_temporal) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "partition_precreate is only supported for temporal (DATE, "
            "TIMESTAMP, TIMESTAMPTZ) RANGE partition keys");
      }
      if (*opts.partition_precreate > 32u) {
        return Status::Error(
            SqlState::INVALID_PARAMETER_VALUE,
            "partition_precreate must be between 0 and 32");
      }
      next.auto_create_lookahead = *opts.partition_precreate;
    }
  }

  // Enforce `retention >= columnar_tier_after` whenever both policies are set
  // (whether `columnar_tier_after` or `retention` was mutated).
  if (next.retention.is_set && next.tier_after.is_set) {
    if (IntervalToComparableUsecs(next.retention.time_interval) <
        IntervalToComparableUsecs(next.tier_after.time_interval)) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "retention must be greater than or equal to columnar_tier_after");
    }
  }

  if (!next.partition_interval.is_set && !next.retention.is_set &&
      !next.tier_after.is_set && next.auto_create_lookahead == 2u) {
    policy->reset();
  } else {
    *policy = next;
  }

  return Status::Ok();
}

// -----------------------------------------------------------------------------
// Internal Binder Helpers (`rocksql::binder_detail`)
// -----------------------------------------------------------------------------

namespace binder_detail {

Status ValidateCreateTableAccessMethodAndOptions(
    std::string_view access_method, const ast::TableStorageOptions& raw_options,
    const TableCatalogEntry* parent_defaults, CreateTableRequest* req) {
  if (req == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "null CreateTableRequest in storage option binding");
  }

  std::string am_lower;
  am_lower.reserve(access_method.size());
  for (char ch : access_method) {
    am_lower.push_back(text_utils::ToLowerAscii(ch));
  }

  if (!am_lower.empty() && am_lower != "heap" && am_lower != "pax") {
    return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                          "access method \"{}\" does not exist", access_method);
  }

  // Inherit parent template storage defaults for `PARTITION OF` children
  // before applying any child-specific `WITH (...)` overrides.
  if (parent_defaults != nullptr) {
    req->columnar_mode = parent_defaults->EffectiveColumnarMode();
    req->toast_options = parent_defaults->toast_options;
    if (parent_defaults->columnar_replica.has_value()) {
      ColumnarReplicaSpec child_spec = *parent_defaults->columnar_replica;
      child_spec.replica_id = 0;  // Fresh replica_id allocated in CreateTableInTxn.
      child_spec.state = ColumnarReplicaState::READY;
      req->columnar_replica = std::move(child_spec);
    }
  }

  BoundTableStorageOptions opts;
  if (!raw_options.empty()) {
    // Check `USING pax` conflicts before Stage 1A `0A000` runtime gates so
    // contradictory combinations always return `22023`.
    if (am_lower == "pax") {
      for (const ast::TableStorageOption& raw : raw_options) {
        std::string key;
        key.reserve(raw.key.size());
        for (char ch : raw.key) {
          key.push_back(text_utils::ToLowerAscii(ch));
        }
        if (key == "columnar_replica") {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "USING pax conflicts with columnar_replica option");
        }
        if (key == "columnar_mode" &&
            raw.value_kind == ast::TableStorageOption::ValueKind::STRING) {
          std::string val;
          val.reserve(raw.str_val.size());
          for (char ch : raw.str_val) {
            val.push_back(text_utils::ToLowerAscii(ch));
          }
          if (val != "append_only") {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "USING pax conflicts with columnar_mode = '{}'", raw.str_val);
          }
        }
      }
    }

    auto opts_res =
        Binder::BindTableStorageOptions(raw_options, /*is_reset=*/false);
    if (!opts_res.ok()) {
      return opts_res.status();
    }
    opts = std::move(opts_res).value();
  }

  if (opts.columnar_tier.has_value()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "columnar_tier cannot be specified in CREATE TABLE; use ALTER TABLE "
        "<partition> SET (columnar_tier = ...)");
  }

  // Resolve effective `columnar_mode` (`NONE` vs `REPLICA` vs `TIERED` vs
  // `APPEND_ONLY`) from `USING <am>`, explicit `WITH` options, or inherited
  // parent defaults.
  if (am_lower == "heap" && opts.columnar_mode.has_value() &&
      *opts.columnar_mode == ColumnarStorageMode::APPEND_ONLY) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "USING heap conflicts with columnar_mode = 'append_only'");
  }

  ColumnarStorageMode target_mode = req->columnar_mode;
  if (am_lower == "pax") {
    target_mode = ColumnarStorageMode::APPEND_ONLY;
  } else if (opts.columnar_mode.has_value()) {
    target_mode = *opts.columnar_mode;
  } else if (opts.columnar_replica.has_value()) {
    if (parent_defaults != nullptr &&
        parent_defaults->EffectiveColumnarMode() ==
            ColumnarStorageMode::TIERED) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_replica cannot be set on a partition of a tiered table; "
          "use columnar_hot_replica instead");
    }
    if (parent_defaults != nullptr &&
        parent_defaults->EffectiveColumnarMode() ==
            ColumnarStorageMode::APPEND_ONLY) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_replica cannot be set on a partition of an append_only "
          "(USING pax) table");
    }
    target_mode = *opts.columnar_replica ? ColumnarStorageMode::REPLICA
                                         : ColumnarStorageMode::NONE;
  }

  if (parent_defaults == nullptr && !req->is_partitioned &&
      target_mode == ColumnarStorageMode::TIERED) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "columnar_mode = 'tiered' is only supported on partitioned tables");
  }
  if (parent_defaults != nullptr) {
    const ColumnarStorageMode parent_mode =
        parent_defaults->EffectiveColumnarMode();
    if (am_lower == "heap" && parent_mode == ColumnarStorageMode::APPEND_ONLY) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "partition child cannot use USING heap under an append_only (USING "
          "pax) parent");
    }
    if ((parent_mode == ColumnarStorageMode::APPEND_ONLY) !=
        (target_mode == ColumnarStorageMode::APPEND_ONLY)) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "partition child cannot diverge from parent's append_only (USING "
          "pax) columnar_mode");
    }
    if ((parent_mode == ColumnarStorageMode::TIERED) !=
        (target_mode == ColumnarStorageMode::TIERED)) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "partition child cannot diverge from parent's tiered columnar_mode");
    }
  }
  if (opts.columnar_hot_replica.has_value() &&
      target_mode != ColumnarStorageMode::TIERED) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "columnar_hot_replica is only valid when columnar_mode = 'tiered'");
  }
  if (target_mode == ColumnarStorageMode::APPEND_ONLY) {
    if (!req->pk_column_names.empty() || !req->unique_constraints.empty() ||
        !req->foreign_keys.empty()) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "PRIMARY KEY, UNIQUE, and FOREIGN KEY constraints are not supported "
          "on append_only (USING pax) tables");
    }
  }

  if (target_mode == ColumnarStorageMode::NONE) {
    if (opts.columnar_order_by.has_value()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_order_by requires columnar_mode != 'none' (or "
          "columnar_replica = on)");
    }
    if (opts.columnar_compression.has_value() ||
        opts.columnar_row_group_rows.has_value()) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "cannot set columnar_compression or columnar_row_group_rows without "
          "columnar_replica = on or columnar_mode = 'replica'/'tiered'");
    }
    req->columnar_mode = ColumnarStorageMode::NONE;
    req->columnar_replica.reset();
  } else {
    if (target_mode == ColumnarStorageMode::TIERED &&
        !req->unique_constraints.empty()) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "secondary indexes and non-PRIMARY KEY UNIQUE constraints are not "
          "supported on columnar_mode = 'tiered' tables");
    }

    req->columnar_mode = target_mode;
    req->storage_tier = PartitionStorageTier::HOT;
    ColumnarReplicaSpec spec =
        req->columnar_replica.value_or(ColumnarReplicaSpec{});
    spec.replica_id = 0;  // Allocated in CreateTableInTxn (0 on parent).
    if (target_mode == ColumnarStorageMode::TIERED) {
      spec.hot_replica = opts.columnar_hot_replica.value_or(
          req->columnar_replica.has_value() ? req->columnar_replica->hot_replica
                                            : false);
      spec.state = spec.hot_replica ? ColumnarReplicaState::READY
                                    : ColumnarReplicaState::BACKFILLING;
    } else {
      spec.hot_replica = false;
      spec.state = ColumnarReplicaState::READY;
    }
    if (opts.columnar_row_group_rows.has_value()) {
      spec.row_group_target_rows = *opts.columnar_row_group_rows;
    } else if (!req->columnar_replica.has_value()) {
      spec.row_group_target_rows = 65536u;
    }
    if (opts.columnar_compression.has_value()) {
      spec.compression = *opts.columnar_compression;
    } else if (!req->columnar_replica.has_value()) {
      spec.compression = ColumnarCompression::ZSTD;
    }
    if (opts.columnar_order_by.has_value()) {
      auto order_res = Binder::ResolveColumnarOrderBySpec(
          *opts.columnar_order_by, req->columns);
      if (!order_res.ok()) {
        return order_res.status();
      }
      spec.order_by_col_ids = std::move(order_res.value().first);
      spec.order_by_desc = std::move(order_res.value().second);
    }
    spec.auto_managed = false;
    req->columnar_replica = std::move(spec);
  }

  if (opts.toast_threshold.has_value()) {
    req->toast_options.toast_threshold = *opts.toast_threshold;
  }
  if (opts.toast_compression.has_value()) {
    req->toast_options.compression = *opts.toast_compression;
  }

  // Validate and apply parent-only lifecycle policy options
  // (`partition_interval`, `retention`, `partition_precreate`,
  // `columnar_tier_after`).
  if (Status st = Binder::ApplyPartitionPolicyOptions(
          req->is_partitioned, req->partition_spec, req->columns,
          req->columnar_mode, opts, /*is_reset=*/false, &req->partition_policy);
      !st.ok()) {
    return st;
  }

  return Status::Ok();
}

Status BindPartitionSpecForCreateTable(const ast::PartitionSpecAst& spec_ast,
                                       CreateTableRequest* req) {
  if (req == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "null CreateTableRequest in partition spec binding");
  }
  if (spec_ast.key_columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "PARTITION BY requires at least one key column");
  }
  if (spec_ast.strategy == PartitionStrategy::LIST &&
      spec_ast.key_columns.size() != 1u) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot use \"list\" partition strategy with more than one column");
  }

  std::unordered_map<std::string_view, size_t> col_map;
  col_map.reserve(req->columns.size());
  for (size_t i = 0; i < req->columns.size(); ++i) {
    col_map.emplace(req->columns[i].name, i);
  }

  PartitionSpec spec;
  spec.strategy = spec_ast.strategy;
  spec.key_col_ids.reserve(spec_ast.key_columns.size());

  std::unordered_set<uint32_t> seen_key_ids;
  seen_key_ids.reserve(spec_ast.key_columns.size());

  for (const std::string& key_name : spec_ast.key_columns) {
    const auto it = col_map.find(key_name);
    if (it == col_map.end()) {
      return Status::Errorf(
          SqlState::UNDEFINED_COLUMN,
          "column \"{}\" named in partition key does not exist", key_name);
    }
    const ColumnDef& col = req->columns[it->second];
    if (!seen_key_ids.insert(col.col_id).second) {
      return Status::Errorf(
          SqlState::SYNTAX_ERROR,
          "column \"{}\" appears twice in partition key specification",
          key_name);
    }
    if (!IsPartitionKeyTypeEligible(col.type)) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "data type {} cannot be used as a {} partition key column",
          col.type.Name(), PartitionStrategyLabel(spec_ast.strategy));
    }
    spec.key_col_ids.push_back(col.col_id);
  }

  // PostgreSQL invariant: PRIMARY KEY and every UNIQUE constraint on a
  // partitioned table MUST include all partitioning key columns.
  if (!req->pk_column_names.empty()) {
    for (const std::string& key_name : spec_ast.key_columns) {
      if (!ContainsColumnName(req->pk_column_names, key_name)) {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "unique constraint on partitioned table \"{}\" must include all "
            "partitioning columns (PRIMARY KEY missing \"{}\")",
            req->table_name, key_name);
      }
    }
  }

  for (const CreateTableUniqueSpec& uq : req->unique_constraints) {
    for (const std::string& key_name : spec_ast.key_columns) {
      if (!ContainsColumnName(uq.col_names, key_name)) {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "unique constraint on partitioned table \"{}\" must include all "
            "partitioning columns (UNIQUE missing \"{}\")",
            req->table_name, key_name);
      }
    }
  }

  req->is_partitioned = true;
  req->partition_spec = std::move(spec);
  return Status::Ok();
}

Result<std::unique_ptr<BoundStatement>> BindCreatePartitionChildTable(
    const ast::CreateTableStmt& stmt, const CatalogView& catalog) {
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (!stmt.partition_of_parent.has_value() ||
      !stmt.partition_bound.has_value()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PARTITION OF statement missing parent table or partition bound");
  }
  if (stmt.partition_spec.has_value()) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "multi-level subpartitioning is not supported");
  }

  auto parent_res = catalog.ResolveTable(stmt.partition_of_parent->schema_name,
                                         stmt.partition_of_parent->table_name);
  if (!parent_res.ok()) {
    return parent_res.status();
  }
  const TableCatalogEntry& parent = *parent_res.value();
  if (!parent.IsPartitionedParent()) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a partitioned table",
                          parent.table_name);
  }

  auto sch_res = catalog.ResolveCreationSchema(stmt.schema_name);
  if (!sch_res.ok()) {
    return sch_res.status();
  }
  const std::string child_schema = std::move(sch_res).value();
  if (child_schema != parent.schema_name) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cross-schema partitions are not supported (parent schema \"{}\", "
        "child schema \"{}\")",
        parent.schema_name, child_schema);
  }

  // Bind and validate the partition bound against the parent's directory.
  // When `IF NOT EXISTS` is set and the target child table already exists, skip
  // overlap validation so execution can cleanly short-circuit as a no-op.
  const bool existing_if_not_exists =
      stmt.if_not_exists &&
      catalog.GetTable(child_schema, stmt.table_name).ok();
  auto bound_res = Binder::BindPartitionBound(
      parent, *stmt.partition_bound, catalog,
      /*check_existing_overlap=*/!existing_if_not_exists);
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  CreateTableRequest req;
  req.schema_name = child_schema;
  req.table_name = stmt.table_name;
  req.if_not_exists = stmt.if_not_exists;
  req.require_schema_exists = true;
  req.is_partitioned = false;
  req.parent_table_id = parent.table_id;
  req.partition_bound = std::move(bound_res).value();
  req.preserve_column_ids = true;
  req.initial_next_col_id = parent.next_col_id;

  // 1. Inherit active user columns from `parent`, preserving exact `col_id`s,
  //    types, `NOT NULL`, `DEFAULT`, and `GENERATED STORED`, while CLEARING
  //    `identity` / `identity_seq_id` (PostgreSQL-exact parent-only IDENTITY).
  const uint32_t parent_user_cols = UserColumnCount(parent);
  req.columns.reserve(parent_user_cols);
  std::unordered_map<std::string_view, uint32_t> col_indices;
  col_indices.reserve(parent_user_cols);

  for (uint32_t i = 0; i < parent_user_cols; ++i) {
    ColumnDef col = parent.columns[i];
    col.identity = IdentityKind::NONE;
    col.identity_seq_id = 0;
    req.columns.push_back(std::move(col));
    col_indices.emplace(req.columns.back().name, i);
  }

  // 2. Inherit PRIMARY KEY from `parent` (if explicit).
  std::unordered_set<std::string> used_constraint_names;
  if (!parent.has_hidden_rowid && !parent.pk_col_indices.empty()) {
    req.pk_column_names.reserve(parent.pk_col_indices.size());
    for (uint32_t pk_idx : parent.pk_col_indices) {
      req.pk_column_names.push_back(parent.columns[pk_idx].name);
    }
    used_constraint_names.insert(req.table_name + "_pkey");
  }

  // 3. Inherit parent `CHECK` constraints (`is_inherited = true`).
  req.check_constraints.reserve(parent.check_constraints.size() +
                                stmt.check_constraints.size());
  for (const CheckConstraintDef& pchk : parent.check_constraints) {
    CheckConstraintDef cchk = pchk;
    cchk.is_inherited = true;
    used_constraint_names.insert(cchk.name);
    req.check_constraints.push_back(std::move(cchk));
  }

  // 4. Inherit parent outgoing `FOREIGN KEY` constraints (`is_inherited = true`).
  req.foreign_keys.reserve(parent.foreign_keys.size() +
                           stmt.foreign_keys.size());
  for (const ForeignKeyConstraintDef& pfk : parent.foreign_keys) {
    auto ref_tbl_res = catalog.GetTableById(pfk.ref_table_id);
    if (!ref_tbl_res.ok()) {
      return ref_tbl_res.status();
    }
    const TableCatalogEntry& ref_tbl = *ref_tbl_res.value();

    CreateTableForeignKeySpec fk_spec;
    fk_spec.constraint_name = pfk.name;
    fk_spec.ref_schema = ref_tbl.schema_name;
    fk_spec.ref_table = ref_tbl.table_name;
    fk_spec.on_delete = pfk.on_delete;
    fk_spec.on_update = pfk.on_update;
    fk_spec.is_inherited = true;

    for (uint32_t cid : pfk.col_ids) {
      auto cidx = parent.FindColumnIndexById(cid);
      if (!cidx.has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "parent foreign key references missing column id");
      }
      fk_spec.col_names.push_back(parent.columns[*cidx].name);
    }
    for (uint32_t rcid : pfk.ref_col_ids) {
      auto ridx = ref_tbl.FindColumnIndexById(rcid);
      if (!ridx.has_value()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "parent foreign key references missing referenced column id");
      }
      fk_spec.ref_col_names.push_back(ref_tbl.columns[*ridx].name);
    }
    used_constraint_names.insert(fk_spec.constraint_name);
    req.foreign_keys.push_back(std::move(fk_spec));
  }

  // 5. Apply optional child column options (`col WITH OPTIONS ...`) and
  //    validate that no brand-new columns or disallowed PK/IDENTITY clauses are
  //    introduced on the child.
  if (!stmt.table_pk_cols.empty()) {
    return Status::Error(
        SqlState::WRONG_OBJECT_TYPE,
        "cannot specify PRIMARY KEY on a partition; define PRIMARY KEY on the "
        "parent table instead");
  }

  // Build single-table `BindContext` for any child-local `CHECK` constraints.
  std::vector<BoundRelationColumn> temp_cols;
  temp_cols.reserve(req.columns.size());
  for (const ColumnDef& c : req.columns) {
    temp_cols.push_back(BoundRelationColumn{c.name, c.type});
  }
  BindContext check_ctx;
  check_ctx.allow_aggregates = false;
  check_ctx.catalog = catalog;
  if (Status st = AddRelationBinding(
          &check_ctx, TableBinding{req.schema_name, req.table_name, "",
                                   std::move(temp_cols), AllocateTableIndex()});
      !st.ok()) {
    return st;
  }

  auto add_local_check = [&](const ast::CheckConstraintSpec& chk,
                             const std::string& auto_base) -> Status {
    if (chk.expr == nullptr) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "CHECK constraint missing expression");
    }
    auto bound_chk =
        BindExpr(*chk.expr, check_ctx, LogicalType{TypeId::BOOLEAN});
    if (!bound_chk.ok()) {
      return bound_chk.status();
    }
    if (ExprContainsSubquery(*bound_chk.value())) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "cannot use subquery in check constraint");
    }
    if (ExprContainsParam(*bound_chk.value())) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot use parameter in check constraint");
    }
    const TypeId ret_id = bound_chk.value()->return_type.id;
    if (ret_id != TypeId::BOOLEAN && ret_id != TypeId::SQL_NULL) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "argument of CHECK must be type boolean, not type {}",
          bound_chk.value()->return_type.Name());
    }

    std::string final_name = chk.name;
    if (!final_name.empty()) {
      if (!used_constraint_names.insert(final_name).second) {
        return Status::Errorf(
            SqlState::DUPLICATE_OBJECT,
            "duplicate constraint name \"{}\" on table \"{}\"", final_name,
            req.table_name);
      }
    } else {
      final_name = auto_base;
      for (uint32_t suffix = 1;
           !used_constraint_names.insert(final_name).second; ++suffix) {
        final_name = auto_base + std::to_string(suffix);
      }
    }

    CheckConstraintDef def;
    def.name = std::move(final_name);
    def.expr_sql = chk.expr_sql;
    def.is_inherited = false;
    req.check_constraints.push_back(std::move(def));
    return Status::Ok();
  };

  std::unordered_set<uint32_t> seen_opt_cols;
  for (const ast::ColumnSpec& spec : stmt.columns) {
    const auto it = col_indices.find(spec.name);
    if (it == col_indices.end()) {
      return Status::Errorf(
          SqlState::INVALID_TABLE_DEFINITION,
          "cannot add column \"{}\" to partition \"{}\"; column does not exist "
          "in parent table \"{}\"",
          spec.name, req.table_name, parent.table_name);
    }
    const uint32_t cidx = it->second;
    if (!seen_opt_cols.insert(cidx).second) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "column \"{}\" specified more than once",
                            spec.name);
    }
    if (spec.is_serial || spec.identity != IdentityKind::NONE) {
      return Status::Errorf(
          SqlState::WRONG_OBJECT_TYPE,
          "cannot define SERIAL or IDENTITY column \"{}\" on a partition",
          spec.name);
    }
    if (spec.is_primary_key) {
      return Status::Error(
          SqlState::WRONG_OBJECT_TYPE,
          "cannot specify PRIMARY KEY on a partition; define PRIMARY KEY on "
          "the parent table instead");
    }
    if (spec.generated_kind != GeneratedKind::NONE) {
      return Status::Error(
          SqlState::WRONG_OBJECT_TYPE,
          "cannot redefine GENERATED column expression on a partition");
    }

    ColumnDef& target_col = req.columns[cidx];
    if ((spec.type_ref.resolved.has_value() &&
         spec.type_ref.resolved->id != TypeId::INVALID) ||
        !spec.type_ref.type_name.empty()) {
      auto resolved_t = Binder::ResolveTypeRef(spec.type_ref, catalog);
      if (!resolved_t.ok()) {
        return resolved_t.status();
      }
      if (resolved_t.value() != target_col.type) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "partition column \"{}\" type {} does not match parent type {}",
            spec.name, resolved_t.value().Name(), target_col.type.Name());
      }
    }

    if (!spec.nullable) {
      target_col.nullable = false;
    }

    if (spec.default_expr != nullptr) {
      auto bound_def = Binder::BindColumnDefaultExpr(
          *spec.default_expr, target_col.type, catalog);
      if (!bound_def.ok()) {
        return bound_def.status();
      }
      target_col.default_expr_sql = spec.default_expr_sql;
      target_col.default_seq_refs =
          Binder::ExtractDefaultSequenceRefs(*spec.default_expr, catalog);
    }

    if (spec.is_unique) {
      if (!target_col.type.IsOrderable()) {
        return Status::Errorf(
            SqlState::UNDEFINED_OBJECT,
            "data type {} has no default operator class for access method "
            "\"btree\"",
            target_col.type.Name());
      }
      if (!spec.unique_constraint_name.empty() &&
          !used_constraint_names.insert(spec.unique_constraint_name).second) {
        return Status::Errorf(
            SqlState::DUPLICATE_OBJECT,
            "duplicate constraint name \"{}\" on table \"{}\"",
            spec.unique_constraint_name, req.table_name);
      }
      req.unique_constraints.push_back(
          CreateTableUniqueSpec{spec.unique_constraint_name, {spec.name}});
    }

    const std::string col_base = req.table_name + "_" + spec.name + "_check";
    for (const ast::CheckConstraintSpec& chk : spec.checks) {
      if (Status st = add_local_check(chk, col_base); !st.ok()) {
        return st;
      }
    }

    if (!spec.foreign_keys.empty()) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "child-local inline FOREIGN KEY in CREATE TABLE PARTITION OF is not "
          "supported; add FOREIGN KEY on the parent or via ALTER TABLE");
    }
  }

  for (const ast::UniqueConstraintSpec& uq : stmt.unique_constraints) {
    if (uq.columns.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "UNIQUE constraint must specify at least one column");
    }
    if (!uq.name.empty() && !used_constraint_names.insert(uq.name).second) {
      return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                            "duplicate constraint name \"{}\" on table \"{}\"",
                            uq.name, req.table_name);
    }
    std::unordered_set<uint32_t> seen_uq;
    for (const std::string& cn : uq.columns) {
      const auto cit = col_indices.find(cn);
      if (cit == col_indices.end()) {
        return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                              "column \"{}\" named in key does not exist", cn);
      }
      if (!seen_uq.insert(cit->second).second) {
        return Status::Errorf(
            SqlState::SYNTAX_ERROR,
            "column \"{}\" appears twice in unique constraint", cn);
      }
      if (!req.columns[cit->second].type.IsOrderable()) {
        return Status::Errorf(
            SqlState::UNDEFINED_OBJECT,
            "data type {} has no default operator class for access method "
            "\"btree\"",
            req.columns[cit->second].type.Name());
      }
    }
    req.unique_constraints.push_back(
        CreateTableUniqueSpec{uq.name, uq.columns});
  }

  const std::string tbl_base = req.table_name + "_check";
  for (const ast::CheckConstraintSpec& chk : stmt.check_constraints) {
    if (Status st = add_local_check(chk, tbl_base); !st.ok()) {
      return st;
    }
  }

  if (!stmt.foreign_keys.empty()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "child-local FOREIGN KEY in CREATE TABLE PARTITION OF is not "
        "supported; add FOREIGN KEY on the parent or via ALTER TABLE");
  }

  // 6. Validate `USING` and `WITH (...)` options, inheriting parent defaults.
  if (Status st = ValidateCreateTableAccessMethodAndOptions(
          stmt.access_method, stmt.storage_options, &parent, &req);
      !st.ok()) {
    return st;
  }

  return std::make_unique<BoundCreateTable>(std::move(req));
}

}  // namespace binder_detail
}  // namespace rocksql
