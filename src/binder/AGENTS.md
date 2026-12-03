# `src/binder/` — Semantic Analysis, Scoping & Type Coercion

Read root `AGENTS.md` first. This file covers `binder`-specific invariants.

## File Ownership & Visibility
- `binder.hpp` is the sole public API; `binder_internal.hpp` MUST NEVER be included outside `src/binder/`.
- Split cleanly by responsibility:
  - `binder.cpp`: `BindContext` scope, view dependency collection (`CollectView*Deps`), `Bind` / `BindWithParams`.
  - `bind_ddl.cpp` & `bind_dml.cpp`: DDL statements/constraints/views/types and DML (`INSERT`/`ON CONFLICT`/`RETURNING`/`UPDATE`/`DELETE`) binding.
  - `bind_select.cpp`: CTEs (non-recursive & `WITH RECURSIVE`), `FROM`/`JOIN`, set operations, `VALUES`, projection/`*` expansion, grouping, window validation, `ORDER BY`/`LIMIT`.
  - `bind_expr.cpp`: Scalar expressions, column refs, casts, `CASE`/`COALESCE`, subqueries, coercion helpers.
  - `bind_functions.cpp`: Declarative SQL / aggregate / `pg_catalog` function binding registry.
  - `bound_expr_visitor.hpp` & `bound_expr_utils.cpp`: Exhaustive expression traversal, cloning, equality, and dependency walkers.

## Core Invariants
- **Position-independent `ColumnBinding`**: Always assign unique `table_index` values and resolve references via `ColumnBinding{table_index, column_index}` (never physical slot offsets), except standalone `CHECK` / `USING` expressions explicitly documented in `binder.hpp`.
- **Hidden `_rowid`**: Exclude hidden `_rowid` from `*` / `table.*` expansion and reject direct user references with `42703` (`UNDEFINED_COLUMN`).
- **Two-pass `$1..$n` parameter inference (`ParamBindState`)**: Unhinted parameters infer or widen via `CommonSuperType` and set `needs_rebind = true` so all occurrences rebind with the converged type. Never override caller-hinted parameter types (`hinted[slot] == true`). Reject unresolved parameters or gaps with `42P18` (`INDETERMINATE_DATATYPE`) and conflicts with `42883`.
- **CTE & `WITH RECURSIVE` lexical scoping**:
  - Shadowed outer CTEs must not leak into inner recursive `ORDER BY`/`LIMIT` or non-recursive subqueries.
  - Enforce PG `WITH RECURSIVE` restrictions with exact SQLSTATE `42P19` (`INVALID_RECURSION`) and `42804` (`DATATYPE_MISMATCH`) for anchor/recursive term column count/type mismatch.
- **Exact PG SQLSTATE mapping**: Preserve all documented SQLSTATE codes (`42P01`, `42702`, `42703`, `42712`, `42803`, `42883`, `42601`, `42P18`, `42P19`, `42P20`, `22003`, `0A000`).
- **View & dependency traversal**: Any new `BoundExprKind` or `BoundTableRefKind` MUST be added to `bound_expr_visitor.hpp`, `bound_expr_utils.cpp`, and `CollectView*Deps` in `binder.cpp`.

## Targeted Tests
`ctest --test-dir build -R "binder|column_binding|cte|window|view|param" -j 4 --output-on-failure`
