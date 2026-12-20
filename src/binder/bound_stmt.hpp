#pragma once

// =============================================================================
// binder/bound_stmt.hpp — Semantically Bound Top-Level SQL Statements
// =============================================================================
//
// Produced by `Binder::Bind` and consumed by either `Session` (for DDL,
// transaction control, `EXPLAIN`, and `VACUUM`) or `Planner` (for `INSERT`,
// `SELECT`, `UPDATE`, and `DELETE` lowered into `LogicalPlanNode` trees).
// =============================================================================

#include <ankerl/unordered_dense.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/sql_enums.hpp"
#include "function/table_function.hpp"
#include "parser/ast.hpp"
#include "txn/lock_mode.hpp"

namespace rocksql {

// Discriminator for bound SQL statements across queries, DML, DDL, and txns.
enum class BoundStmtKind {
  CREATE_SCHEMA,
  DROP_SCHEMA,
  ALTER_SCHEMA,
  CREATE_TYPE,
  DROP_TYPE,
  CREATE_VIEW,
  DROP_VIEW,
  ALTER_VIEW,
  CREATE_MATERIALIZED_VIEW,
  REFRESH_MATERIALIZED_VIEW,
  ALTER_MATERIALIZED_VIEW,
  RENAME_MATERIALIZED_VIEW,
  DROP_MATERIALIZED_VIEW,
  CREATE_TABLE,
  CREATE_TABLE_AS,
  DROP_TABLE,
  TRUNCATE,
  INSERT,
  SELECT,
  BEGIN,
  COMMIT,
  ROLLBACK,
  SAVEPOINT,
  ROLLBACK_TO_SAVEPOINT,
  RELEASE_SAVEPOINT,
  SET_TRANSACTION,
  SET_SESSION_CHARACTERISTICS,
  CREATE_INDEX,
  DROP_INDEX,
  CREATE_SEQUENCE,
  ALTER_SEQUENCE,
  DROP_SEQUENCE,
  UPDATE,
  DELETE,
  EXPLAIN,
  VACUUM,
  ANALYZE,
  CREATE_STATISTICS,
  DROP_STATISTICS
};

// Base class for all bound statements.
struct BoundStatement {
  BoundStmtKind kind;

  explicit BoundStatement(BoundStmtKind k) noexcept : kind(k) {}
  virtual ~BoundStatement() = default;

  BoundStatement(const BoundStatement&) = delete;
  BoundStatement& operator=(const BoundStatement&) = delete;
  BoundStatement(BoundStatement&&) = delete;
  BoundStatement& operator=(BoundStatement&&) = delete;
};

// Validated table storage option updates produced by
// `Binder::BindTableStorageOptions` for `CREATE TABLE ... WITH (...)`,
// `ALTER TABLE ... SET (...)`, and `ALTER TABLE ... RESET (...)`.
struct BoundTableStorageOptions {
  std::optional<bool> columnar_replica;
  std::optional<ColumnarCompression> columnar_compression;
  std::optional<uint32_t> columnar_row_group_rows;
  std::optional<uint32_t> toast_threshold;
  std::optional<ToastCompression> toast_compression;

  // Multi-mode columnar & declarative partitioning lifecycle options.
  std::optional<ColumnarStorageMode> columnar_mode;
  std::optional<std::string> columnar_order_by;
  std::optional<std::string> columnar_tier_after;
  std::optional<bool> columnar_hot_replica;
  std::optional<PartitionStorageTier> columnar_tier;
  std::optional<std::string> partition_interval;
  std::optional<std::string> retention;
  std::optional<uint32_t> partition_precreate;
};

// Bound `CREATE TABLE`: carries a validated `CreateTableRequest` ready for
// `Catalog::CreateTable` under an exclusive schema lock.
struct BoundCreateTable : BoundStatement {
  CreateTableRequest request;

  explicit BoundCreateTable(CreateTableRequest req)
      : BoundStatement(BoundStmtKind::CREATE_TABLE), request(std::move(req)) {}
};

// Bound `CREATE SCHEMA [IF NOT EXISTS] schema_name`.
struct BoundCreateSchema : BoundStatement {
  std::string schema_name;
  bool if_not_exists = false;

  BoundCreateSchema(std::string name, bool ine)
      : BoundStatement(BoundStmtKind::CREATE_SCHEMA),
        schema_name(std::move(name)),
        if_not_exists(ine) {}
};

// Bound `DROP SCHEMA [IF EXISTS] s1 [, s2 ...] [RESTRICT | CASCADE]`.
struct BoundDropSchema : BoundStatement {
  std::vector<std::string> schema_names;
  bool if_exists = false;
  bool cascade = false;

  BoundDropSchema(std::vector<std::string> names, bool ie, bool casc)
      : BoundStatement(BoundStmtKind::DROP_SCHEMA),
        schema_names(std::move(names)),
        if_exists(ie),
        cascade(casc) {}
};

// Bound `ALTER SCHEMA old_name RENAME TO new_name`.
struct BoundAlterSchema : BoundStatement {
  std::string old_name;
  std::string new_name;

  BoundAlterSchema(std::string old_n, std::string new_n)
      : BoundStatement(BoundStmtKind::ALTER_SCHEMA),
        old_name(std::move(old_n)),
        new_name(std::move(new_n)) {}
};

// Bound `CREATE TYPE [schema.]name AS (f1 T1, ...)`.
struct BoundCreateType : BoundStatement {
  CreateCompositeTypeRequest request;

  explicit BoundCreateType(CreateCompositeTypeRequest req)
      : BoundStatement(BoundStmtKind::CREATE_TYPE), request(std::move(req)) {}
};

// Bound `DROP TYPE [IF EXISTS] [schema.]t1 [, t2 ...] [RESTRICT | CASCADE]`.
struct BoundDropType : BoundStatement {
  struct Target {
    std::string schema_name;
    std::string type_name;
  };
  std::vector<Target> targets;
  bool if_exists = false;
  bool cascade = false;

  BoundDropType(std::vector<Target> t, bool ie, bool casc)
      : BoundStatement(BoundStmtKind::DROP_TYPE),
        targets(std::move(t)),
        if_exists(ie),
        cascade(casc) {}
};

// Bound `CREATE [OR REPLACE] VIEW`: carries a fully bound and dependency-audited
// `CreateViewRequest` ready for `Catalog::CreateViewInTxn`.
struct BoundCreateView : BoundStatement {
  CreateViewRequest request;

  explicit BoundCreateView(CreateViewRequest req)
      : BoundStatement(BoundStmtKind::CREATE_VIEW), request(std::move(req)) {}
};

// Bound `DROP VIEW [IF EXISTS] v1 [, v2 ...] [RESTRICT | CASCADE]`.
struct BoundDropView : BoundStatement {
  std::vector<std::pair<std::string, std::string>> targets;
  bool if_exists = false;
  bool cascade = false;

  BoundDropView(std::vector<std::pair<std::string, std::string>> target_list,
                bool ie, bool casc)
      : BoundStatement(BoundStmtKind::DROP_VIEW),
        targets(std::move(target_list)),
        if_exists(ie),
        cascade(casc) {}
};

// Bound `ALTER VIEW [IF EXISTS] [schema.]view_name RENAME TO new_name`.
struct BoundAlterView : BoundStatement {
  std::string schema_name;
  std::string view_name;
  bool if_exists = false;
  std::string new_name;

  BoundAlterView(std::string sch, std::string vname, bool ie, std::string new_n)
      : BoundStatement(BoundStmtKind::ALTER_VIEW),
        schema_name(std::move(sch)),
        view_name(std::move(vname)),
        if_exists(ie),
        new_name(std::move(new_n)) {}
};

// Bound `CREATE MATERIALIZED VIEW ... WITH (continuous = on, ...) AS <SELECT>`.
struct BoundCreateMaterializedView : BoundStatement {
  CreateMaterializedViewRequest request;
  bool skip_data = false;

  BoundCreateMaterializedView(CreateMaterializedViewRequest req, bool skip)
      : BoundStatement(BoundStmtKind::CREATE_MATERIALIZED_VIEW),
        request(std::move(req)),
        skip_data(skip) {}
};

// Bound `REFRESH MATERIALIZED VIEW [CONCURRENTLY] [schema.]mv [WITH [NO] DATA]`.
struct BoundRefreshMaterializedView : BoundStatement {
  std::string schema_name;
  std::string mv_name;
  bool concurrent = false;
  bool skip_data = false;

  BoundRefreshMaterializedView(std::string sch, std::string name, bool conc,
                               bool skip)
      : BoundStatement(BoundStmtKind::REFRESH_MATERIALIZED_VIEW),
        schema_name(std::move(sch)),
        mv_name(std::move(name)),
        concurrent(conc),
        skip_data(skip) {}
};

// Bound `ALTER MATERIALIZED VIEW ... SET (...) / RESET (...)`.
struct BoundAlterMaterializedView : BoundStatement {
  AlterMaterializedViewRequest request;

  explicit BoundAlterMaterializedView(AlterMaterializedViewRequest req)
      : BoundStatement(BoundStmtKind::ALTER_MATERIALIZED_VIEW),
        request(std::move(req)) {}
};

// Bound `ALTER MATERIALIZED VIEW [IF EXISTS] [schema.]mv RENAME TO new_name`.
struct BoundRenameMaterializedView : BoundStatement {
  std::string schema_name;
  std::string mv_name;
  std::string new_name;
  bool if_exists = false;

  BoundRenameMaterializedView(std::string sch, std::string name, std::string nn,
                              bool ie)
      : BoundStatement(BoundStmtKind::RENAME_MATERIALIZED_VIEW),
        schema_name(std::move(sch)),
        mv_name(std::move(name)),
        new_name(std::move(nn)),
        if_exists(ie) {}
};

// Bound `DROP MATERIALIZED VIEW [IF EXISTS] [schema.]mv [, ...] [CASCADE]`.
struct BoundDropMaterializedView : BoundStatement {
  std::vector<std::pair<std::string, std::string>> targets;
  bool if_exists = false;
  bool cascade = false;

  BoundDropMaterializedView(
      std::vector<std::pair<std::string, std::string>> tgts, bool ie, bool casc)
      : BoundStatement(BoundStmtKind::DROP_MATERIALIZED_VIEW),
        targets(std::move(tgts)),
        if_exists(ie),
        cascade(casc) {}
};

// Bound `CREATE STATISTICS [IF NOT EXISTS] [[schema.]name] [(kinds)] ON c1, c2
// FROM tbl`: carries a fully validated `CreateExtendedStatRequest`.
struct BoundCreateStatistics : BoundStatement {
  CreateExtendedStatRequest request;

  explicit BoundCreateStatistics(CreateExtendedStatRequest req)
      : BoundStatement(BoundStmtKind::CREATE_STATISTICS),
        request(std::move(req)) {}
};

// Bound `DROP STATISTICS [IF EXISTS] [schema.]s1 [, s2 ...] [RESTRICT | CASCADE]`.
struct BoundDropStatistics : BoundStatement {
  std::vector<std::pair<std::string, std::string>> targets;
  bool if_exists = false;
  bool cascade = false;

  BoundDropStatistics(
      std::vector<std::pair<std::string, std::string>> target_list, bool ie,
      bool casc)
      : BoundStatement(BoundStmtKind::DROP_STATISTICS),
        targets(std::move(target_list)),
        if_exists(ie),
        cascade(casc) {}
};

// Bound `DROP TABLE [IF EXISTS] t1 [, t2 ...] [RESTRICT | CASCADE]`.
// `schema_name` and `table_name` mirror `targets[0]` for single-table callers.
struct BoundDropTable : BoundStatement {
  std::string schema_name;
  std::string table_name;
  std::vector<std::pair<std::string, std::string>> targets;
  bool if_exists = false;
  bool cascade = false;

  BoundDropTable(std::vector<std::pair<std::string, std::string>> target_list,
                 bool missing_ok, bool is_cascade = false)
      : BoundStatement(BoundStmtKind::DROP_TABLE),
        schema_name(target_list.empty() ? std::string{} : target_list[0].first),
        table_name(target_list.empty() ? std::string{} : target_list[0].second),
        targets(std::move(target_list)),
        if_exists(missing_ok),
        cascade(is_cascade) {}
};

// Bound `TRUNCATE [TABLE] t1 [, t2 ...] [RESTART|CONTINUE IDENTITY]
// [RESTRICT|CASCADE]`.
struct BoundTruncate : BoundStatement {
  std::vector<std::pair<std::string, std::string>> targets;
  bool restart_identity = false;
  bool cascade = false;

  BoundTruncate(std::vector<std::pair<std::string, std::string>> target_list,
                bool restart_id, bool is_cascade)
      : BoundStatement(BoundStmtKind::TRUNCATE),
        targets(std::move(target_list)),
        restart_identity(restart_id),
        cascade(is_cascade) {}
};

// Bound `CREATE SEQUENCE`: carries a validated `CreateSequenceRequest`.
struct BoundCreateSequence : BoundStatement {
  CreateSequenceRequest request;

  explicit BoundCreateSequence(CreateSequenceRequest req)
      : BoundStatement(BoundStmtKind::CREATE_SEQUENCE),
        request(std::move(req)) {}
};

// Bound `ALTER SEQUENCE`: carries a validated `AlterSequenceRequest`.
struct BoundAlterSequence : BoundStatement {
  AlterSequenceRequest request;

  explicit BoundAlterSequence(AlterSequenceRequest req)
      : BoundStatement(BoundStmtKind::ALTER_SEQUENCE),
        request(std::move(req)) {}
};

// Bound `DROP SEQUENCE`: carries normalized `(schema_name, seq_name, if_exists)`.
struct BoundDropSequence : BoundStatement {
  std::string schema_name;
  std::string seq_name;
  bool if_exists = false;

  BoundDropSequence(std::string sch, std::string seq, bool missing_ok)
      : BoundStatement(BoundStmtKind::DROP_SEQUENCE),
        schema_name(std::move(sch)),
        seq_name(std::move(seq)),
        if_exists(missing_ok) {}
};

// Bound `INSERT INTO table [(cols...)] VALUES (...), ...`.
//
// Invariant:
// Single output expression in a `BoundSelect` or DML `RETURNING` list along
// with its resolved result column name (explicit `AS` alias, column name, or
// `?column?`).
struct BoundSelectItem {
  std::string name;
  std::unique_ptr<BoundExpr> expr;
};

struct BoundSelect;

// Discriminator for bound `FROM`-clause table expressions.
enum class BoundTableRefKind {
  BASE_TABLE,
  SUBQUERY,
  VIRTUAL_TABLE,
  JOIN,
  TABLE_FUNC,
  JSON_TABLE,
  CTE_SCAN,
  WORK_TABLE
};

// Bound `CHECK` constraint expression bound against `table_index` for
// DML enforcement (`PhysicalInsert`/`PhysicalUpdate`) and optimizer
// contradiction pruning (`LogicalGet::check_constraints`).
struct BoundCheckConstraint {
  std::string name;
  std::unique_ptr<BoundExpr> expr;
  // Copied from `CheckConstraintDef::created_commit_ts` so Stage 2 optimizer
  // contradiction pruning ignores checks added after `snapshot_read_ts`.
  uint64_t created_commit_ts = 0;
  // `0` for table-wide / parent-inherited checks; concrete child `table_id`
  // for child-local (`!is_inherited`) checks bound on a partitioned parent DML.
  uint32_t target_table_id = 0;

  [[nodiscard]] BoundCheckConstraint Clone() const {
    return BoundCheckConstraint{name, expr ? expr->Clone() : nullptr,
                                created_commit_ts, target_table_id};
  }
};

// Base class for bound `FROM` trees giving every joined column a flat 0-based
// `col_idx` in the combined `FROM` schema.
struct BoundTableRef {
  BoundTableRefKind kind;

  explicit BoundTableRef(BoundTableRefKind k) noexcept : kind(k) {}
  virtual ~BoundTableRef() = default;

  BoundTableRef(const BoundTableRef&) = delete;
  BoundTableRef& operator=(const BoundTableRef&) = delete;
  BoundTableRef(BoundTableRef&&) = delete;
  BoundTableRef& operator=(BoundTableRef&&) = delete;
};

// Leaf table binding in a `FROM` tree.
// `table_index` uniquely identifies this scan scope for `ColumnBinding`
// (`{table_index, col}`).
struct BoundBaseTableRef : BoundTableRef {
  std::shared_ptr<const TableCatalogEntry> table;
  std::string alias;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  // Optimizer-only metadata: table `CHECK` constraints bound under
  // `table_index` in `Binder` (strict acyclic layering prevents `optimizer/`
  // from invoking `Parser` or `Binder`).
  std::vector<BoundCheckConstraint> check_constraints;

  BoundBaseTableRef(std::shared_ptr<const TableCatalogEntry> tbl,
                    std::string tbl_alias,
                    uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                    std::vector<BoundCheckConstraint> checks = {})
      : BoundTableRef(BoundTableRefKind::BASE_TABLE),
        table(std::move(tbl)),
        alias(std::move(tbl_alias)),
        table_index(tbl_idx),
        check_constraints(std::move(checks)) {}
};

// Derived-table or non-recursive CTE binding in a `FROM` tree.
// Output columns are exposed to the enclosing query under `{table_index, i}`
// with optional column alias overrides resolved in `col_names`.
// When `is_lateral == true`, `subquery` may reference sibling `FROM` columns
// at `outer_depth == 1` (`lateral_outer_bindings`) and enclosing outer queries
// at `outer_depth >= 2`.
struct BoundSubqueryTableRef : BoundTableRef {
  std::unique_ptr<BoundSelect> subquery;
  std::string alias;
  std::vector<std::string> col_names;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  bool is_lateral = false;
  std::vector<ColumnBinding> lateral_outer_bindings;

  BoundSubqueryTableRef(std::unique_ptr<BoundSelect> sub, std::string sub_alias,
                        std::vector<std::string> cols,
                        uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                        bool lateral = false,
                        std::vector<ColumnBinding> lateral_bindings = {});
  ~BoundSubqueryTableRef() override;
};

// Virtual `pg_catalog` metadata relation leaf in a `FROM` tree.
// Materializes rows lazily from `Catalog*` via `PhysicalVirtualScan`.
struct BoundVirtualTableRef : BoundTableRef {
  const VirtualTable* virtual_table = nullptr;
  std::string table_name;
  std::string alias;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;

  BoundVirtualTableRef(const VirtualTable* vt, std::string tbl_name,
                       std::string tbl_alias,
                       uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex)
      : BoundTableRef(BoundTableRefKind::VIRTUAL_TABLE),
        virtual_table(vt),
        table_name(std::move(tbl_name)),
        alias(std::move(tbl_alias)),
        table_index(tbl_idx) {}
};

// Binary relational join node inside a bound `FROM` tree.
// `condition` is `nullptr` only for `JoinType::CROSS`.
struct BoundJoinRef : BoundTableRef {
  JoinType join_type;
  std::unique_ptr<BoundTableRef> left;
  std::unique_ptr<BoundTableRef> right;
  std::unique_ptr<BoundExpr> condition;

  BoundJoinRef(JoinType jt, std::unique_ptr<BoundTableRef> lhs,
               std::unique_ptr<BoundTableRef> rhs,
               std::unique_ptr<BoundExpr> cond)
      : BoundTableRef(BoundTableRefKind::JOIN),
        join_type(jt),
        left(std::move(lhs)),
        right(std::move(rhs)),
        condition(std::move(cond)) {}
};

// Bound table-valued function leaf referencing an immutable `TableFunction`
// descriptor owned by `FunctionRegistry::Instance()` (e.g. `generate_series`)
// with multi-column output definitions and optional `bind_data`.
// When `is_lateral == true`, `args` reference sibling `FROM` columns at
// `outer_depth == 1` (`lateral_outer_bindings`) and enclosing queries at
// `outer_depth >= 2`.
struct BoundTableFuncRef : BoundTableRef {
  const TableFunction* func = nullptr;
  std::vector<std::unique_ptr<BoundExpr>> args;
  std::shared_ptr<const TableFuncBindData> bind_data;
  std::string alias;
  std::vector<TableFuncColumn> columns;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  bool is_lateral = false;
  std::vector<ColumnBinding> lateral_outer_bindings;
  std::vector<uint32_t> referenced_table_ids;
  bool with_ordinality = false;

  BoundTableFuncRef(const TableFunction* fn,
                    std::vector<std::unique_ptr<BoundExpr>> fn_args,
                    std::shared_ptr<const TableFuncBindData> fn_bind_data,
                    std::string tbl_alias,
                    std::vector<TableFuncColumn> out_columns,
                    uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                    bool lateral = false,
                    std::vector<ColumnBinding> lateral_bindings = {},
                    std::vector<uint32_t> ref_table_ids = {},
                    bool ordinality = false)
      : BoundTableRef(BoundTableRefKind::TABLE_FUNC),
        func(fn),
        args(std::move(fn_args)),
        bind_data(std::move(fn_bind_data)),
        alias(std::move(tbl_alias)),
        columns(std::move(out_columns)),
        table_index(tbl_idx),
        is_lateral(lateral),
        lateral_outer_bindings(std::move(lateral_bindings)),
        referenced_table_ids(std::move(ref_table_ids)),
        with_ordinality(ordinality) {}
};

// Bound leaf column definition inside one scan level of `JSON_TABLE`.
struct BoundJsonTableColumn {
  JsonTableColKind kind = JsonTableColKind::REGULAR;
  std::string name;
  LogicalType type{TypeId::INVALID};
  size_t output_col_idx = 0;   // 0-based index in flattened output schema
  std::string path_canonical;  // empty only for `ORDINALITY`
  JsonFormatKind format = JsonFormatKind::DEFAULT;
  JsonWrapperKind wrapper = JsonWrapperKind::NONE;
  JsonQuotesKind quotes = JsonQuotesKind::KEEP;
  JsonBehaviorKind on_empty = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<BoundExpr> on_empty_expr;
  JsonBehaviorKind on_error = JsonBehaviorKind::UNSPEC;
  std::unique_ptr<BoundExpr> on_error_expr;

  [[nodiscard]] BoundJsonTableColumn Clone() const {
    return BoundJsonTableColumn{
        .kind = kind,
        .name = name,
        .type = type,
        .output_col_idx = output_col_idx,
        .path_canonical = path_canonical,
        .format = format,
        .wrapper = wrapper,
        .quotes = quotes,
        .on_empty = on_empty,
        .on_empty_expr = on_empty_expr ? on_empty_expr->Clone() : nullptr,
        .on_error = on_error,
        .on_error_expr = on_error_expr ? on_error_expr->Clone() : nullptr,
    };
  }
};

// Recursive scan-level plan tree for `JSON_TABLE` (root path + `NESTED PATH`
// child branches). Parent-child relationship has `LEFT OUTER` semantics and
// sibling `nested_children` have `UNION` semantics per PostgreSQL 17/18.
struct BoundJsonTablePlanNode {
  std::string path_canonical;
  std::string path_name;
  std::vector<BoundJsonTableColumn> columns;
  std::vector<std::unique_ptr<BoundJsonTablePlanNode>> nested_children;

  [[nodiscard]] std::unique_ptr<BoundJsonTablePlanNode> Clone() const {
    auto out = std::make_unique<BoundJsonTablePlanNode>();
    out->path_canonical = path_canonical;
    out->path_name = path_name;
    out->columns.reserve(columns.size());
    for (const BoundJsonTableColumn& col : columns) {
      out->columns.push_back(col.Clone());
    }
    out->nested_children.reserve(nested_children.size());
    for (const auto& child : nested_children) {
      out->nested_children.push_back(child ? child->Clone() : nullptr);
    }
    return out;
  }
};

// Bound SQL/JSON `FROM [LATERAL] JSON_TABLE(...)` relation.
// Implicitly `LATERAL` whenever preceding sibling `FROM` relations are in scope:
// when `is_lateral == true`, `context_expr`, `passing`, and column `DEFAULT`
// expressions reference sibling `FROM` columns at `outer_depth == 1`
// (`lateral_outer_bindings`) and enclosing queries at `outer_depth >= 2`.
struct BoundJsonTableRef : BoundTableRef {
  std::unique_ptr<BoundExpr> context_expr;
  JsonFormatKind context_format = JsonFormatKind::DEFAULT;
  std::vector<BoundJsonPassingArg> passing;
  std::unique_ptr<BoundJsonTablePlanNode> root_plan;
  JsonBehaviorKind on_error = JsonBehaviorKind::EMPTY_ARRAY;
  std::string alias;
  std::vector<TableFuncColumn> columns;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  bool is_lateral = false;
  std::vector<ColumnBinding> lateral_outer_bindings;

  BoundJsonTableRef(std::unique_ptr<BoundExpr> ctx_expr,
                    JsonFormatKind ctx_format,
                    std::vector<BoundJsonPassingArg> pass_args,
                    std::unique_ptr<BoundJsonTablePlanNode> plan,
                    JsonBehaviorKind top_on_error, std::string tbl_alias,
                    std::vector<TableFuncColumn> out_columns,
                    uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex,
                    bool lateral = false,
                    std::vector<ColumnBinding> lateral_bindings = {})
      : BoundTableRef(BoundTableRefKind::JSON_TABLE),
        context_expr(std::move(ctx_expr)),
        context_format(ctx_format),
        passing(std::move(pass_args)),
        root_plan(std::move(plan)),
        on_error(top_on_error),
        alias(std::move(tbl_alias)),
        columns(std::move(out_columns)),
        table_index(tbl_idx),
        is_lateral(lateral),
        lateral_outer_bindings(std::move(lateral_bindings)) {}
};

// Reference to a bound CTE (`WITH name AS (...)`) inside a `FROM` tree.
// Carries the CTE's resolved output column names and types so standalone
// subquery planners (which do not inherit the enclosing `PlannerCteMap`) can
// emit `LogicalCteScan` directly.
struct BoundCteScanRef : BoundTableRef {
  uint64_t cte_id = 0;
  std::string cte_name;
  std::string alias;
  std::vector<std::string> col_names;
  std::vector<LogicalType> col_types;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;

  BoundCteScanRef(uint64_t id, std::string name, std::string tbl_alias,
                  std::vector<std::string> cols, std::vector<LogicalType> types,
                  uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex)
      : BoundTableRef(BoundTableRefKind::CTE_SCAN),
        cte_id(id),
        cte_name(std::move(name)),
        alias(std::move(tbl_alias)),
        col_names(std::move(cols)),
        col_types(std::move(types)),
        table_index(tbl_idx) {}
};

// Self-reference to an active recursive CTE's working table inside its
// recursive term (`WITH RECURSIVE c AS (anchor UNION [ALL] ... FROM c)`).
struct BoundWorkTableRef : BoundTableRef {
  uint64_t cte_id = 0;
  std::string cte_name;
  std::string alias;
  std::vector<std::string> col_names;
  std::vector<LogicalType> col_types;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;

  BoundWorkTableRef(uint64_t id, std::string name, std::string tbl_alias,
                    std::vector<std::string> cols,
                    std::vector<LogicalType> types,
                    uint64_t tbl_idx = ColumnBinding::kInvalidTableIndex)
      : BoundTableRef(BoundTableRefKind::WORK_TABLE),
        cte_id(id),
        cte_name(std::move(name)),
        alias(std::move(tbl_alias)),
        col_names(std::move(cols)),
        col_types(std::move(types)),
        table_index(tbl_idx) {}
};

// Bound `WITH [RECURSIVE]` CTE definition attached in topological order to its
// owning `BoundSelect`, `BoundInsert`, `BoundUpdate`, or `BoundDelete`.
//
// Invariants:
//   - For non-recursive CTEs (`is_recursive == false`), `query` holds the
//     bound CTE body while `anchor_query` and `recursive_query` are null.
//   - For recursive CTEs (`is_recursive == true`), `query` is null,
//     `anchor_query` and `recursive_query` hold the non-recursive and
//     recursive terms, `union_all` distinguishes `UNION ALL` from `UNION`
//     (distinct), and `recursive_order_by` / `recursive_limit` /
//     `recursive_offset` hold any outer clauses attached to the recursive
//     `UNION` node (referencing `recursive_output_table_index`).
//   - `ref_count`, `contains_volatile`, and `referenced_in_subquery` drive
//     PostgreSQL 12+ auto-materialization policy in `LogicalPlanner`.
struct BoundCteDef {
  uint64_t cte_id = 0;
  std::string name;
  ast::CteMaterialize materialize = ast::CteMaterialize::DEFAULT;
  std::vector<std::string> col_names;
  std::vector<LogicalType> col_types;

  std::unique_ptr<BoundSelect> query;

  bool is_recursive = false;
  bool union_all = true;
  std::unique_ptr<BoundSelect> anchor_query;
  std::unique_ptr<BoundSelect> recursive_query;
  uint64_t recursive_output_table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<BoundOrderByItem> recursive_order_by;
  std::unique_ptr<BoundExpr> recursive_limit;
  std::unique_ptr<BoundExpr> recursive_offset;

  uint32_t ref_count = 0;
  bool contains_volatile = false;
  bool referenced_in_subquery = false;

  BoundCteDef() noexcept;
  ~BoundCteDef();

  BoundCteDef(const BoundCteDef&) = delete;
  BoundCteDef& operator=(const BoundCteDef&) = delete;
  BoundCteDef(BoundCteDef&&) noexcept;
  BoundCteDef& operator=(BoundCteDef&&) noexcept;
};

// Single bound `ORDER BY` sort key with resolved `is_desc` and `nulls_first`.
// `BoundOrderByItem` is defined in `binder/bound_expr.hpp` so both
// `BoundWindowExpr` and `BoundSelect` share it without circular includes.

// Resolved base-table target for `SELECT ... FOR UPDATE / FOR SHARE`.
// `table_index` identifies the locked `BoundBaseTableRef` scope in `from_ref`.
struct BoundRowLockTarget {
  std::shared_ptr<const TableCatalogEntry> table;
  RowLockMode mode = RowLockMode::EXCLUSIVE;
  LockWaitPolicy wait_policy = LockWaitPolicy::BLOCK;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
};

// Bound specification for a `time_bucket_gapfill(...)` query block.
// Recorded during `BindSelectNode` and lowered into `LogicalGapfill` directly
// above `LogicalAggregate` and strictly below `HAVING`.
struct BoundGapfillSpec {
  // 0-based index into `BoundSelect::group_by` matching the canonical
  // `time_bucket(...)` expression.
  size_t bucket_group_by_idx = 0;

  // Canonical `time_bucket(width, ts[, origin[, offset | tz]])` expression
  // computed as a grouping key by `LogicalAggregate`.
  std::unique_ptr<BoundExpr> bucket_expr;

  // Raw timestamp/integer expression `ts` (used to infer `WHERE` range bounds
  // when explicit `start` / `finish` arguments are omitted).
  std::unique_ptr<BoundExpr> ts_expr;

  // Constant or `$k`-parameterized grid parameters evaluated once at
  // `PhysicalGapfillOperator` initialization.
  std::unique_ptr<BoundExpr> width_expr;
  std::unique_ptr<BoundExpr> start_expr;
  std::unique_ptr<BoundExpr> finish_expr;
  std::unique_ptr<BoundExpr> origin_expr;    // optional
  std::unique_ptr<BoundExpr> offset_expr;    // optional
  std::unique_ptr<BoundExpr> timezone_expr;  // optional

  // Boundary modifiers preserved when `start` / `finish` are inferred from
  // strict `ts > L` or inclusive `ts <= U` predicates in `WHERE` (applied at
  // runtime after evaluating prepared-statement parameters).
  bool start_exclusive = false;
  bool finish_inclusive = false;

  [[nodiscard]] BoundGapfillSpec Clone() const {
    BoundGapfillSpec out;
    out.bucket_group_by_idx = bucket_group_by_idx;
    out.bucket_expr = bucket_expr ? bucket_expr->Clone() : nullptr;
    out.ts_expr = ts_expr ? ts_expr->Clone() : nullptr;
    out.width_expr = width_expr ? width_expr->Clone() : nullptr;
    out.start_expr = start_expr ? start_expr->Clone() : nullptr;
    out.finish_expr = finish_expr ? finish_expr->Clone() : nullptr;
    out.origin_expr = origin_expr ? origin_expr->Clone() : nullptr;
    out.offset_expr = offset_expr ? offset_expr->Clone() : nullptr;
    out.timezone_expr = timezone_expr ? timezone_expr->Clone() : nullptr;
    out.start_exclusive = start_exclusive;
    out.finish_inclusive = finish_inclusive;
    return out;
  }
};

// Bound `SELECT [DISTINCT] target_list [FROM from_ref] [WHERE ...]
//              [GROUP BY ...] [HAVING ...] [ORDER BY ...] [LIMIT ...] [OFFSET ...]`.
//
// Compatibility & Invariants:
//   - When the query omits `FROM`, `table` and `from_ref` are both `nullptr`.
//   - When `from_ref` is a single `BoundBaseTableRef`, `table` is ALSO set to
//     that table so single-table planners and tests keep working cleanly.
//   - When `from_ref` is a `BoundJoinRef` or `BoundSubqueryTableRef`, `table`
//     is `nullptr`.
//   - `aggregates` contains the deduplicated set of all `BoundAggExpr` nodes
//     referenced across `select_list`, `having_expr`, and `order_by`.
struct BoundSelect : BoundStatement {
  // Bound `WITH [RECURSIVE]` CTE definitions in topological dependency order.
  std::vector<std::unique_ptr<BoundCteDef>> ctes;

  ast::SetOpKind set_op = ast::SetOpKind::NONE;
  std::unique_ptr<BoundSelect> set_left;
  std::unique_ptr<BoundSelect> set_right;
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> values_rows;
  std::shared_ptr<const TableCatalogEntry> table;
  std::unique_ptr<BoundTableRef> from_ref;
  std::vector<BoundSelectItem> select_list;
  std::unique_ptr<BoundExpr> where_expr;
  bool is_distinct = false;
  std::vector<std::unique_ptr<BoundExpr>> group_by;

  // Expanded grouping sets for `GROUPING SETS / ROLLUP / CUBE / () /
  // GROUP BY DISTINCT`. Empty for ordinary `GROUP BY a, b` (zero-overhead fast
  // path). Each inner vector lists sorted, deduplicated active indices into
  // `group_by`.
  std::vector<std::vector<size_t>> grouping_sets;

  std::vector<std::unique_ptr<BoundAggExpr>> aggregates;

  // Deduplicated `GROUPING(...)` bitmask calls referenced across `select_list`,
  // `having_expr`, and `order_by` (emitted as trailing `INT4` slots of
  // `LogicalAggregate`).
  std::vector<std::unique_ptr<BoundGroupingExpr>> grouping_funcs;

  // Optional `time_bucket_gapfill(...)` grid specification and deduplicated
  // `locf(...)` / `interpolate(...)` calls evaluated in `LogicalGapfill`
  // between `LogicalAggregate` and `HAVING`.
  std::optional<BoundGapfillSpec> gapfill_spec;
  std::vector<std::unique_ptr<BoundGapfillExpr>> gapfill_exprs;

  std::unique_ptr<BoundExpr> having_expr;

  // Deduplicated window function invocations referenced across `select_list`
  // and `order_by` (lowered into grouped `LogicalWindow` stages after
  // `LogicalAggregate` / `HAVING` and before final `LogicalProjection`).
  std::vector<std::unique_ptr<BoundWindowExpr>> windows;

  std::vector<BoundOrderByItem> order_by;

  // Optional `LIMIT` and `OFFSET` expressions coerced to `INT8` (or `nullptr`
  // when omitted / folded from `LIMIT ALL` / `LIMIT NULL` / `OFFSET NULL`).
  std::unique_ptr<BoundExpr> limit;
  std::unique_ptr<BoundExpr> offset;

  std::vector<BoundRowLockTarget> row_locks;

  // Logical output scope allocated for `UNION` / `UNION ALL` and standalone
  // `VALUES` queries so their `select_list` and top-level `ORDER BY` items
  // carry stable `ColumnBinding{output_table_index, i}` references.
  uint64_t output_table_index = ColumnBinding::kInvalidTableIndex;

  BoundSelect() noexcept;
  ~BoundSelect() override;
};

inline BoundSubqueryTableRef::BoundSubqueryTableRef(
    std::unique_ptr<BoundSelect> sub, std::string sub_alias,
    std::vector<std::string> cols, uint64_t tbl_idx, bool lateral,
    std::vector<ColumnBinding> lateral_bindings)
    : BoundTableRef(BoundTableRefKind::SUBQUERY),
      subquery(std::move(sub)),
      alias(std::move(sub_alias)),
      col_names(std::move(cols)),
      table_index(tbl_idx),
      is_lateral(lateral),
      lateral_outer_bindings(std::move(lateral_bindings)) {}

inline BoundSubqueryTableRef::~BoundSubqueryTableRef() = default;

inline BoundSelect::BoundSelect() noexcept
    : BoundStatement(BoundStmtKind::SELECT) {}

inline BoundSelect::~BoundSelect() = default;

inline BoundCteDef::BoundCteDef() noexcept = default;
inline BoundCteDef::~BoundCteDef() = default;
inline BoundCteDef::BoundCteDef(BoundCteDef&&) noexcept = default;
inline BoundCteDef& BoundCteDef::operator=(BoundCteDef&&) noexcept = default;

// Bound `BEGIN` / `START TRANSACTION` with optional isolation level, access
// mode, and deferrable flag (`std::nullopt` inherits session defaults at
// `Session::Execute` time).
struct BoundBegin : BoundStatement {
  std::optional<IsolationLevel> isolation_level;
  std::optional<AccessMode> access_mode;
  std::optional<bool> deferrable;

  BoundBegin() noexcept : BoundStatement(BoundStmtKind::BEGIN) {}
  BoundBegin(std::optional<IsolationLevel> iso, std::optional<AccessMode> mode,
             std::optional<bool> def = std::nullopt) noexcept
      : BoundStatement(BoundStmtKind::BEGIN),
        isolation_level(iso),
        access_mode(mode),
        deferrable(def) {}
};

// Bound `COMMIT [AND [NO] CHAIN]`.
struct BoundCommit : BoundStatement {
  bool chain = false;

  explicit BoundCommit(bool and_chain = false) noexcept
      : BoundStatement(BoundStmtKind::COMMIT), chain(and_chain) {}
};

// Bound `ROLLBACK [AND [NO] CHAIN]`.
struct BoundRollback : BoundStatement {
  bool chain = false;

  explicit BoundRollback(bool and_chain = false) noexcept
      : BoundStatement(BoundStmtKind::ROLLBACK), chain(and_chain) {}
};

// Bound `SAVEPOINT <name>`.
struct BoundSavepoint : BoundStatement {
  std::string name;

  explicit BoundSavepoint(std::string sp_name)
      : BoundStatement(BoundStmtKind::SAVEPOINT), name(std::move(sp_name)) {}
};

// Bound `ROLLBACK [WORK | TRANSACTION] TO [SAVEPOINT] <name>`.
struct BoundRollbackToSavepoint : BoundStatement {
  std::string name;

  explicit BoundRollbackToSavepoint(std::string sp_name)
      : BoundStatement(BoundStmtKind::ROLLBACK_TO_SAVEPOINT),
        name(std::move(sp_name)) {}
};

// Bound `RELEASE [SAVEPOINT] <name>`.
struct BoundReleaseSavepoint : BoundStatement {
  std::string name;

  explicit BoundReleaseSavepoint(std::string sp_name)
      : BoundStatement(BoundStmtKind::RELEASE_SAVEPOINT),
        name(std::move(sp_name)) {}
};

// Bound `SET TRANSACTION <transaction_mode [, ...]>`.
struct BoundSetTransaction : BoundStatement {
  std::optional<IsolationLevel> isolation_level;
  std::optional<AccessMode> access_mode;
  std::optional<bool> deferrable;

  BoundSetTransaction(std::optional<IsolationLevel> iso,
                      std::optional<AccessMode> mode,
                      std::optional<bool> def = std::nullopt) noexcept
      : BoundStatement(BoundStmtKind::SET_TRANSACTION),
        isolation_level(iso),
        access_mode(mode),
        deferrable(def) {}
};

// Bound `SET SESSION CHARACTERISTICS AS TRANSACTION <transaction_mode [, ...]>`.
struct BoundSetSessionCharacteristics : BoundStatement {
  std::optional<IsolationLevel> isolation_level;
  std::optional<AccessMode> access_mode;
  std::optional<bool> deferrable;

  BoundSetSessionCharacteristics(
      std::optional<IsolationLevel> iso, std::optional<AccessMode> mode,
      std::optional<bool> def = std::nullopt) noexcept
      : BoundStatement(BoundStmtKind::SET_SESSION_CHARACTERISTICS),
        isolation_level(iso),
        access_mode(mode),
        deferrable(def) {}
};

// Bound `CREATE [UNIQUE] INDEX`: carries a validated `CreateIndexRequest`
// whose column names have been resolved to 0-based user column indices.
struct BoundCreateIndex : BoundStatement {
  CreateIndexRequest request;

  explicit BoundCreateIndex(CreateIndexRequest req)
      : BoundStatement(BoundStmtKind::CREATE_INDEX), request(std::move(req)) {}
};

// Bound `DROP INDEX`: carries normalized `(schema_name, index_name, if_exists)`.
struct BoundDropIndex : BoundStatement {
  std::string schema_name;
  std::string index_name;
  bool if_exists = false;
  bool cascade = false;

  BoundDropIndex(std::string sch, std::string idx, bool missing_ok,
                 bool is_cascade = false)
      : BoundStatement(BoundStmtKind::DROP_INDEX),
        schema_name(std::move(sch)),
        index_name(std::move(idx)),
        if_exists(missing_ok),
        cascade(is_cascade) {}
};

// Single validated `col_idx = coerced_value` assignment shared by `BoundUpdate`
// and `BoundOnConflict` (`DO UPDATE SET`).
struct BoundUpdateAssignment {
  uint32_t col_idx = 0;
  std::unique_ptr<BoundExpr> value;
};

// Bound `ON CONFLICT` clause carried by `BoundInsert` and `LogicalInsert`
// (lowered into `PhysicalOnConflict` at the physical planning boundary;
// `OnConflictAction` and `OnConflictArbiterKind` live in
// `common/base/expr_enums.hpp`).
//
// For `DO_UPDATE`, expressions in `assignments` and `where_expr` reference
// existing target columns under `BoundInsert::table_index` and proposed
// `EXCLUDED` columns under `excluded_table_index`; `PhysicalPlanner` lowers
// them into combined slots `[0 .. user_cols - 1]` (existing) and
// `[user_cols .. 2 * user_cols - 1]` (`EXCLUDED`).
struct BoundOnConflict {
  ast::OnConflictAction action = ast::OnConflictAction::NONE;
  OnConflictArbiterKind arbiter_kind = OnConflictArbiterKind::ANY_UNIQUE;
  uint32_t arbiter_index_id = 0;
  uint64_t excluded_table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<BoundUpdateAssignment> assignments;
  std::unique_ptr<BoundExpr> where_expr;

  [[nodiscard]] BoundOnConflict Clone() const {
    BoundOnConflict out;
    out.action = action;
    out.arbiter_kind = arbiter_kind;
    out.arbiter_index_id = arbiter_index_id;
    out.excluded_table_index = excluded_table_index;
    out.assignments.reserve(assignments.size());
    for (const BoundUpdateAssignment& a : assignments) {
      out.assignments.push_back(BoundUpdateAssignment{
          a.col_idx, a.value ? a.value->Clone() : nullptr});
    }
    if (where_expr != nullptr) {
      out.where_expr = where_expr->Clone();
    }
    return out;
  }
};

// Bound expression for one `GENERATED ALWAYS AS (<expr>) STORED` column.
// Evaluated over a full-table user row after base columns / DEFAULT / IDENTITY
// values are populated and strictly before `NOT NULL`, `CHECK`, PK/index
// encoding, and `RETURNING`.
struct BoundGeneratedCol {
  uint32_t col_idx = 0;
  uint32_t col_id = 0;
  std::vector<uint32_t> referenced_col_indices;
  std::unique_ptr<BoundExpr> expr;

  [[nodiscard]] BoundGeneratedCol Clone() const {
    return BoundGeneratedCol{col_idx, col_id, referenced_col_indices,
                             expr ? expr->Clone() : nullptr};
  }
};

// Bound key element for one position inside an inline index (`BTREE` / `GIN`).
struct BoundInlineIndexKey {
  bool is_expression = false;
  uint32_t col_idx = 0;
  bool is_desc = false;
  LogicalType key_type{TypeId::SQL_NULL};
  std::unique_ptr<BoundExpr> expr;

  [[nodiscard]] BoundInlineIndexKey Clone() const {
    return BoundInlineIndexKey{is_expression, col_idx, is_desc, key_type,
                               expr ? expr->Clone() : nullptr};
  }
};

// Bound specification for one synchronous inline index (`IsInlineIndex()`)
// attached to a table. Lowered into `CompiledInlineIndex` at the physical
// planning boundary so `src/execution/` remains 100% binder-free.
struct BoundInlineIndex {
  size_t index_pos = 0;
  uint32_t index_id = 0;
  IndexAccessMethod access_method = IndexAccessMethod::BTREE;
  GinOpClassKind gin_opclass = GinOpClassKind::JSONB_OPS;
  bool is_unique = false;
  std::unique_ptr<BoundExpr> predicate;
  std::vector<BoundInlineIndexKey> keys;
  std::vector<uint32_t> referenced_col_indices;

  [[nodiscard]] BoundInlineIndex Clone() const {
    BoundInlineIndex out;
    out.index_pos = index_pos;
    out.index_id = index_id;
    out.access_method = access_method;
    out.gin_opclass = gin_opclass;
    out.is_unique = is_unique;
    if (predicate != nullptr) {
      out.predicate = predicate->Clone();
    }
    out.keys.reserve(keys.size());
    for (const BoundInlineIndexKey& k : keys) {
      out.keys.push_back(k.Clone());
    }
    out.referenced_col_indices = referenced_col_indices;
    return out;
  }
};

// Pre-bound runtime expressions for one referencing child table that may be
// mutated by an FK referential action (`CASCADE`, `SET NULL`, `SET DEFAULT`).
// Pre-bound once in `Binder::BindFkCascadeExprs` so `FkEnforcer` in
// `src/execution/` has ZERO dependency on `Parser` or `Binder`.
struct FkCascadeTableExprs {
  // All `CHECK` constraints of this child table bound against physical user
  // column slots `0..user_cols-1` for direct 1-row `ExpressionExecutor` eval.
  std::vector<BoundCheckConstraint> check_constraints;

  // Map from child column `col_id` -> pre-bound `DEFAULT` expression for any
  // FK column participating in an `ON DELETE/UPDATE SET DEFAULT` action.
  ankerl::unordered_dense::map<uint32_t, std::unique_ptr<BoundExpr>>
      col_defaults;

  // All `GENERATED ALWAYS AS (...) STORED` columns of this child table bound
  // against physical user column slots `0..user_cols-1` so `ON UPDATE CASCADE`
  // / `SET NULL` / `SET DEFAULT` recomputes dependent generated columns before
  // `CHECK` and secondary index maintenance.
  std::vector<BoundGeneratedCol> generated_cols;

  // All synchronous inline indexes (plain, expression, and partial) of this
  // child table bound against physical user column slots `0..user_cols-1` so
  // `ON DELETE CASCADE` and `ON UPDATE CASCADE`/`SET NULL`/`SET DEFAULT`
  // maintain expression and partial indexes accurately.
  std::vector<BoundInlineIndex> inline_indexes;
};

// Map from child `table_id` -> pre-bound cascade expressions, shared via
// `std::shared_ptr<const FkCascadeExprMap>` across logical/physical plans so
// plan cloning and plan-cache reuse are O(1) and thread-safe.
using FkCascadeExprMap =
    ankerl::unordered_dense::map<uint32_t, FkCascadeTableExprs>;

// Bound `INSERT INTO table [(cols...)] { VALUES ... | SELECT ... }
//  [ON CONFLICT ...] [RETURNING ...]`.
//   - `table_index` identifies the target relation scope for `ON CONFLICT DO
//     UPDATE` and `RETURNING`.
//   - `column_indices` records the explicitly targeted (or all) user column
//     indices in statement order.
//   - For plain `INSERT ... VALUES`, `source_query == nullptr` and every row in
//     `rows` is already reordered and aligned to ALL user-visible columns
//     `[0 .. user_col_count - 1]` (omitted columns filled with typed NULLs).
//   - For `INSERT ... SELECT` (including `WITH`, `UNION`, and `VALUES ...
//     ORDER BY / LIMIT`), `source_query != nullptr`, `rows` is empty, and
//     `LogicalPlanner::BuildInsertPlan` aligns & casts `source_query`'s outputs
//     into `[0 .. user_col_count - 1]`.
struct BoundInsert : BoundStatement {
  std::vector<std::unique_ptr<BoundCteDef>> ctes;
  std::shared_ptr<const TableCatalogEntry> table;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::vector<uint32_t> column_indices;
  std::vector<std::vector<std::unique_ptr<BoundExpr>>> rows;
  std::unique_ptr<BoundSelect> source_query;
  // For `INSERT ... SELECT`, full-width (`user_col_count`) override/default
  // expressions for columns that are omitted or replaced via `OVERRIDING USER
  // VALUE` (`nullptr` means pass through the corresponding `source_query` col).
  std::vector<std::unique_ptr<BoundExpr>> select_col_exprs;
  std::optional<BoundOnConflict> on_conflict;
  std::vector<BoundCheckConstraint> check_constraints;
  std::vector<BoundGeneratedCol> generated_cols;
  std::vector<BoundInlineIndex> inline_indexes;
  std::shared_ptr<const FkCascadeExprMap> fk_cascade_exprs;
  std::vector<BoundSelectItem> returning_list;

  BoundInsert() noexcept : BoundStatement(BoundStmtKind::INSERT) {}
};

// Bound `[WITH ...] UPDATE table SET ... [FROM from_ref] [WHERE predicate]
// [RETURNING ...]`.
// Every assignment's RHS expression is bound in the combined target + `FROM`
// scope (`table_index` + `from_ref`) and coerced to the target column's
// declared `LogicalType`.
struct BoundUpdate : BoundStatement {
  std::vector<std::unique_ptr<BoundCteDef>> ctes;
  std::shared_ptr<const TableCatalogEntry> table;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::unique_ptr<BoundTableRef> from_ref;
  std::vector<BoundUpdateAssignment> assignments;
  std::unique_ptr<BoundExpr> where_expr;
  std::vector<BoundCheckConstraint> check_constraints;
  std::vector<BoundGeneratedCol> generated_cols;
  std::vector<BoundInlineIndex> inline_indexes;
  std::shared_ptr<const FkCascadeExprMap> fk_cascade_exprs;
  std::vector<BoundSelectItem> returning_list;

  BoundUpdate() noexcept : BoundStatement(BoundStmtKind::UPDATE) {}
};

// Bound `[WITH ...] DELETE FROM table [USING using_ref] [WHERE predicate]
// [RETURNING ...]`.
struct BoundDelete : BoundStatement {
  std::vector<std::unique_ptr<BoundCteDef>> ctes;
  std::shared_ptr<const TableCatalogEntry> table;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
  std::unique_ptr<BoundTableRef> using_ref;
  std::unique_ptr<BoundExpr> where_expr;
  std::vector<BoundCheckConstraint> check_constraints;
  std::vector<BoundGeneratedCol> generated_cols;
  std::vector<BoundInlineIndex> inline_indexes;
  std::shared_ptr<const FkCascadeExprMap> fk_cascade_exprs;
  std::vector<BoundSelectItem> returning_list;

  BoundDelete() noexcept : BoundStatement(BoundStmtKind::DELETE) {}
};

// Bound `EXPLAIN [(ANALYZE, BUFFERS)] <SELECT | INSERT | UPDATE | DELETE>`.
struct BoundExplain : BoundStatement {
  std::unique_ptr<BoundStatement> inner;
  bool analyze = false;
  bool buffers = false;

  explicit BoundExplain(std::unique_ptr<BoundStatement> inner_stmt,
                        bool analyze_flag = false, bool buffers_flag = false)
      : BoundStatement(BoundStmtKind::EXPLAIN),
        inner(std::move(inner_stmt)),
        analyze(analyze_flag),
        buffers(buffers_flag) {}
};

// Bound `VACUUM`.
struct BoundVacuum : BoundStatement {
  BoundVacuum() noexcept : BoundStatement(BoundStmtKind::VACUUM) {}
};

// Bound `ANALYZE [table]`. `table == std::nullopt` analyzes all tables.
struct BoundAnalyze : BoundStatement {
  std::optional<std::shared_ptr<const TableCatalogEntry>> table;

  BoundAnalyze() noexcept : BoundStatement(BoundStmtKind::ANALYZE) {}
  explicit BoundAnalyze(std::shared_ptr<const TableCatalogEntry> tbl)
      : BoundStatement(BoundStmtKind::ANALYZE), table(std::move(tbl)) {}
};

}  // namespace rocksql
