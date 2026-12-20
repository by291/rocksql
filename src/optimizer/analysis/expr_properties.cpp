// =============================================================================
// optimizer/analysis/expr_properties.cpp — Unified Single-Pass Expression Property Analysis
// =============================================================================

#include "optimizer/analysis/expr_properties.hpp"

#include "binder/bound_expr_visitor.hpp"
#include "optimizer/logical_plan_visitor.hpp"
#include "plan/physical_expr_visitor.hpp"

namespace rocksql::optimizer_detail {

namespace {

// Returns true if evaluating `op` on valid operands can raise a runtime SQL
// error (e.g., integer overflow 22003, division by zero 22012, invalid regex
// or JSON path syntax 22P02).
[[nodiscard]] inline bool BinaryOpMayFault(BinaryOp op) noexcept {
  switch (op) {
    case BinaryOp::ADD:
    case BinaryOp::SUB:
    case BinaryOp::MUL:
    case BinaryOp::DIV:
    case BinaryOp::MOD:
    case BinaryOp::REGEX_MATCH:
    case BinaryOp::REGEX_NOT_MATCH:
    case BinaryOp::REGEX_IMATCH:
    case BinaryOp::REGEX_NOT_IMATCH:
    case BinaryOp::JSON_PATH:
    case BinaryOp::JSON_PATH_TEXT:
    case BinaryOp::JSON_EXISTS_ANY:
    case BinaryOp::JSON_EXISTS_ALL:
    case BinaryOp::JSON_DELETE_PATH:
    case BinaryOp::JSON_PATH_EXISTS:
    case BinaryOp::JSON_PATH_MATCH:
      return true;
    default:
      return false;
  }
}

}  // namespace

uint32_t ComputeExprProperties(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return kExprPropNone;
  }

  uint32_t props = kExprPropNone;

  // Visit every node in the expression tree once (shallow on SUBQUERY: does
  // not descend into `BoundSubqueryExpr::subquery`).
  VisitBoundExpr(*expr, [&props](const BoundExpr& node) {
    switch (node.kind) {
      case BoundExprKind::PARAM:
        props |= kExprPropParam;
        break;

      case BoundExprKind::SUBQUERY:
        props |= kExprPropSubquery | kExprPropMayFaultCore;
        break;

      case BoundExprKind::OUTER_COLUMN_REF:
        props |= kExprPropOuterRef;
        break;

      case BoundExprKind::AGGREGATE:
        props |= kExprPropAggregate;
        break;

      case BoundExprKind::GAPFILL_FUNC:
        props |= kExprPropWindow;
        break;

      case BoundExprKind::WINDOW:
        props |= kExprPropWindow;
        break;

      case BoundExprKind::CAST:
      case BoundExprKind::JSON_EXPR:
        props |= kExprPropMayFaultCore;
        break;

      case BoundExprKind::SCALAR_FUNC: {
        const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
        props |= kExprPropMayFaultCore;

        // Treat unresolved scalar functions conservatively as volatile so
        // passes never hoist, duplicate, or parallelize them unsafely.
        if (sf.func == nullptr ||
            sf.func->volatility == FunctionVolatility::VOLATILE) {
          props |= kExprPropVolatile;
        }
        break;
      }

      case BoundExprKind::UNARY: {
        if (static_cast<const BoundUnaryExpr&>(node).op == UnaryOp::MINUS) {
          props |= kExprPropMayFaultCore;
        }
        break;
      }

      case BoundExprKind::BINARY: {
        if (BinaryOpMayFault(static_cast<const BoundBinaryExpr&>(node).op)) {
          props |= kExprPropMayFaultCore;
        }
        break;
      }

      default:
        break;
    }
  });

  return props;
}

uint32_t ComputeExprProperties(const PhysicalExpr* expr) noexcept {
  if (expr == nullptr) {
    return kExprPropNone;
  }

  uint32_t props = kExprPropNone;

  // Mirror `BoundExpr` semantics identically across physical expressions,
  // including `PhysicalExprKind::SUBQUERY` and `OUTER_COLUMN_REF`.
  VisitPhysicalExpr(*expr, [&props](const PhysicalExpr& node) {
    switch (node.kind) {
      case PhysicalExprKind::PARAM:
        props |= kExprPropParam;
        break;

      case PhysicalExprKind::SUBQUERY:
        props |= kExprPropSubquery | kExprPropMayFaultCore;
        break;

      case PhysicalExprKind::OUTER_COLUMN_REF:
        props |= kExprPropOuterRef;
        break;

      case PhysicalExprKind::CAST:
      case PhysicalExprKind::JSON_EXPR:
        props |= kExprPropMayFaultCore;
        break;

      case PhysicalExprKind::SCALAR_FUNC: {
        const auto& sf = static_cast<const PhysicalScalarFuncExpr&>(node);
        props |= kExprPropMayFaultCore;

        if (sf.func == nullptr ||
            sf.func->volatility == FunctionVolatility::VOLATILE) {
          props |= kExprPropVolatile;
        }
        break;
      }

      case PhysicalExprKind::UNARY: {
        if (static_cast<const PhysicalUnaryExpr&>(node).op == UnaryOp::MINUS) {
          props |= kExprPropMayFaultCore;
        }
        break;
      }

      case PhysicalExprKind::BINARY: {
        if (BinaryOpMayFault(static_cast<const PhysicalBinaryExpr&>(node).op)) {
          props |= kExprPropMayFaultCore;
        }
        break;
      }

      default:
        break;
    }
  });

  return props;
}

bool ExprHasVolatileOrSubquery(const BoundExpr* expr) noexcept {
  return (ComputeExprProperties(expr) &
          (kExprPropVolatile | kExprPropSubquery)) != 0;
}

bool ExprHasVolatileOrSubquery(const PhysicalExpr* expr) noexcept {
  return (ComputeExprProperties(expr) &
          (kExprPropVolatile | kExprPropSubquery)) != 0;
}

bool MayRaiseRuntimeError(const BoundExpr* expr) noexcept {
  return ExprMayRaiseError(expr, /*allow_param=*/false);
}

bool MayRaiseRuntimeError(const PhysicalExpr* expr) noexcept {
  return ExprMayRaiseError(expr, /*allow_param=*/false);
}

bool SubtreeHasSubqueryExpr(const LogicalPlanNode* root) noexcept {
  if (root == nullptr) {
    return false;
  }

  bool found = false;

  ForEachLogicalNodeExpr(*root, [&found](const BoundExpr& expr) {
    if (!found && ExprHasSubquery(&expr)) {
      found = true;
    }
  });

  if (found) {
    return true;
  }

  for (const auto& ch : root->children) {
    if (SubtreeHasSubqueryExpr(ch.get())) {
      return true;
    }
  }

  return false;
}

void CollectOrDisjunctViews(const BoundExpr* expr,
                            std::vector<const BoundExpr*>* out) {
  if (expr == nullptr || out == nullptr) {
    return;
  }

  if (expr->kind == BoundExprKind::BOOL) {
    const auto& b = static_cast<const BoundBoolExpr&>(*expr);
    if (b.op == BoolOp::OR) {
      for (const auto& arg : b.args) {
        CollectOrDisjunctViews(arg.get(), out);
      }
      return;
    }
  }

  out->push_back(expr);
}

}  // namespace rocksql::optimizer_detail
