# P1.2 (`R2-a` / `R6-a`) 表达式化 `IndexScanSpec` 与 `LIMIT / OFFSET` 设计文档

- **日期**：2026-11-29
- **目标阶段**：Phase 1.2（路线图 [2026-11-29-sql-module-roadmap-and-refactoring.md](2026-11-29-sql-module-roadmap-and-refactoring.md) 第 2 项）
- **前置依赖**：P1.1（`R1` 稳定 `ColumnBinding` 已合入 `main`，提交 `dc6e3b6`）

---

## 1. 背景与问题

当前 RockSQL 的参数化查询（PostgreSQL Extended Query `$1..$n`）与关联子查询存在两处关键短板：

1. **`IndexScanSpec` 仅接受编译期常量 `Value`**：
   - `IndexSelection::TryExtractColComparison` 仅识别 `col <op> BoundConstantExpr`，导致 OLTP 最核心的 `WHERE pk = $1`、`WHERE k >= $1 AND k <= $2`、`WHERE pk = $1 + 1` 以及关联子查询内表查找 `WHERE u.id = outer.id` 全部退化为 `SeqScan`。
   - `PhysicalIndexScan` 不持有 `ExecContext*`，无法在扫描初始化时对参数或外层关联列求值。
2. **`LIMIT / OFFSET` 仅接受绑定期折叠常量 `std::optional<int64_t>`**：
   - `Binder::BindLimitOrOffset` 直接拒绝 `ContainsParam` 及任何不能被 `EvalConstantLimitExpr` 折叠的表达式，导致 ORM/业务分页必备的 `LIMIT $1 OFFSET $2`、`LIMIT COALESCE($1, 10)` 与 `LIMIT (SELECT ...)` 全部报 `0A000`。

本设计将 `IndexScanSpec` 边界与 `LIMIT / OFFSET` 统一升级为 `std::unique_ptr<BoundExpr>`，为 Phase 2 的 `Index Nested Loop Join` 与 `PreparedStatement` Plan Cache 铺平道路。

---

## 2. 总体架构与核心约束

### 2.1 全局不变式

1. **零物理退化与类型安全**：
   - `IndexScanSpec` 中的每个等值/范围表达式必须满足 `expr->return_type == table->columns[key_col].type`（由 `Binder` 常规比较提升/强转保证）。
   - `LIMIT / OFFSET` 表达式经 `Binder` 统一按期望类型 `INT8` 绑定与强转（`LIMIT $1` 自动推断 `$1` 为 `BIGINT`）。
2. **三值 NULL 语义与错误语义严格对齐 PostgreSQL**：
   - 索引扫描任一等值前缀或范围边界在运行期求值为 `NULL` → 短路返回 0 行。
   - `LIMIT NULL` 表示不限制行数；`OFFSET NULL` 表示偏移 0 行；`LIMIT < 0` 或 `OFFSET < 0` 必须报 `SqlState::NUMERIC_OUT_OF_RANGE`（`22003`），**即使底层表为空也必须在拉取数据前触发**。
3. **编译期常量快速路径与 `EXPLAIN` 完全向后兼容**：
   - 常量 `LIMIT 2 + 3`、`LIMIT -1`、`LIMIT NULL` 仍在 `Binder` 折叠/校验，保持现有绑定期错误码契约不变。
   - `EXPLAIN` 对常量索引边界继续输出 `cond=[id = 42]`、对常量分页继续输出 `limit=10, offset=2`；对参数分别输出 `cond=[id = $1]` 与 `limit=$1, offset=$2`。
4. **C++20 零警告（`-Wall -Wextra -Wpedantic`）**，所有新增与修改代码保持清晰逻辑空行与详细注释。

---

## 3. 详细设计

### 3.1 `LIMIT / OFFSET` 表达式化（`R6-a`）

1. **IR 升级**：
   - `BoundSelect::limit` / `offset`（`src/binder/bound_stmt.hpp`）：由 `std::optional<int64_t>` 改为 `std::unique_ptr<BoundExpr>`（`nullptr` 表示未指定）。
   - `LogicalLimit::limit` / `offset`（`src/planner/logical_plan.hpp`）与 `PhysicalLimitNode::limit` / `offset`（`src/planner/physical_plan.hpp`）：同步改为 `std::unique_ptr<BoundExpr>`。
   - `VisitBoundSelectExprs` / `VisitBoundSelectExprsMut`（`src/binder/bound_expr_visitor.hpp`）：补充遍历 `sel.limit` 与 `sel.offset`，确保外层引用收集、深拷贝（`CloneBoundSelect`）和 α-等价比较（`BoundSelectEqualsImpl`）全部覆盖。
2. **`Binder::BindLimitOrOffset`（`src/binder/bind_select.cpp`）**：
   - 使用 `BindExpr(*expr, lim_ctx, LogicalType{TypeId::INT8})` 绑定（使 `LIMIT $1` / `OFFSET $2` 自动推断参数类型为 `INT8`）。
   - 校验拒绝本地列引用（`BoundColumnRefExpr`）和外层列引用（`BoundOuterColRefExpr`）——返回 `SqlState::FEATURE_NOT_SUPPORTED`（沿用既有错误码）；聚合函数由 `lim_ctx.allow_aggregates = false` 自动拒绝（`42803`）。
   - 允许类型：`INT4`、`INT8`、`SQL_NULL`；其他类型报 `SqlState::UNDEFINED_FUNCTION`。
   - 若表达式为编译期常量（无参数、无子查询、无非折叠标量函数），沿用 `EvalConstantLimitExpr`：
     - `NULL` → 返回 `nullptr`（与 `LIMIT ALL` / `OFFSET NULL` 一致）；
     - `< 0` → 绑定期立即报错 `SqlState::NUMERIC_OUT_OF_RANGE`；
     - `>= 0` → 返回 `BoundConstantExpr(Value::MakeInt8(n))`。
   - 若为动态表达式（含 `$n`、标量函数或标量子查询），通过 `EnsureCast(..., LogicalType{TypeId::INT8})` 统一为 `INT8` 返回。
3. **优化与代价估算**：
   - `FoldConstantsAndSimplifyPlan`（`src/optimizer/constant_folding.cpp`）：对 `LogicalLimit::limit` 与 `offset` 执行常量折叠。
   - `SubqueryDecorrelate`（`src/optimizer/subquery_decorrelate.cpp`）与 `BuildLockRowsSelectPlan`（`src/planner/logical_planner.cpp`）：检查 `sel.limit != nullptr || sel.offset != nullptr`。
   - `CostModel`（`src/optimizer/cost_model.cpp`）：若 `limit`/`offset` 为 `BoundConstantExpr` 则按精确数值估算；若为动态表达式，`limit` 采用保守截断 `std::min(rem, 10.0)`（或保持 `rem` 不低于 0），`offset` 按 0 处理，确保 `EXPLAIN` 确定性。
4. **物理化与执行期求值**：
   - `Planner::CreatePhysicalPlan`（`src/planner/physical_planner.cpp`）：克隆 `lim.limit` / `lim.offset` 并用空 `SlotMap{}` 调用 `ResolvePhysicalExpr`（防呆拒绝非法本地列引用，并允许关联标量子查询作为边界）。
   - `PipelineBuilder::BuildPipelineChain`（`src/execution/pipeline.cpp`）：在构造 `PhysicalLimit` 时调用 `EvaluateLimitOrOffsetExpr(expr, clause_name, exec_ctx)` 对无列 1 行 `DataChunk` 求值一次：
     - `NULL` → `std::nullopt`；
     - `< 0` → 立即返回 `SqlState::NUMERIC_OUT_OF_RANGE`（即使表为空或未拉取数据）；
     - `>= 0` → 传入 `PhysicalLimit(limit_opt, offset_opt, output_types)`。
   - `PhysicalLimit` 算子本体保持零拷贝流式实现与既有构造函数完全兼容。

---

### 3.2 `IndexScanSpec` 边界表达式化（`R2-a`）

1. **IR 升级（`src/planner/logical_plan.hpp`）**：
   - `IndexKeyBound`：`Value value` 改为 `std::unique_ptr<BoundExpr> expr`，提供 `Clone()` 与移动构造/赋值（move-only）。
   - `IndexScanSpec`：`std::vector<Value> eq_prefix_values` 改为 `std::vector<std::unique_ptr<BoundExpr>> eq_prefix_exprs`，提供 `Clone()` 与移动构造/赋值。
   - `FoldConstantsAndSimplifyPlan` 对 `LogicalIndexScan::spec` 中的表达式同步执行折叠。
2. **扫描不变（Scan-Invariant）边界判定与候选提取（`src/optimizer/index_selection.cpp`）**：
   - `IsScanInvariantIndexBound(const BoundExpr& expr)` 返回 `true` 当且仅当 `expr` 满足：
     1. 不含本地 `BoundColumnRefExpr`；
     2. 不含 `BoundAggExpr`；
     3. 不含 `VOLATILE` 标量函数（如 `random()`，防止每行语义被错误提前求值）；
     4. 不含关联 `BoundSubqueryExpr`（即 `sub.is_correlated == true` 的嵌套子查询；允许**无关联标量子查询**以及直接的 **`BoundOuterColRefExpr`**，从而天然支持关联子查询内表索引查找）。
   - 若 `expr` 是 `BoundConstantExpr` 且 `value.IsNull()`，仍不作为索引边界（避免无意义索引扫描，留给常量折叠/过滤处理）。
   - **多条件冲突与收紧策略**：
     - 等值前缀 `eq_prefix_exprs`：首个匹配 `key_col = rhs` 进入前缀并标记 `consumed`；后续同一 `key_col` 的重复等值若为常量同值或 `BoundExprEquals` 相同表达式则标记 `consumed`，其余（例如 `pk = $1 AND pk = $2` 或 `pk = 1 AND pk = 2`）**保留在残余 `LogicalFilter`**。
     - 范围边界 `range_low` / `range_high`：
       - 若已有边界与新边界均为 `BoundConstantExpr`，沿用 `CompareNonNullSqlValues` 编译期收紧并标记 `consumed`；
       - 若任一侧已有边界且涉及动态表达式（如 `k >= $1 AND k >= $2` 或 `k >= 10 AND k >= $1`），保留已有边界进入 `IndexScanSpec`，将额外同侧动态条件**保留在残余 `LogicalFilter`**（不标记 `consumed`），保证语义 100% 精确。
3. **代价估算（`src/optimizer/cost_model.cpp`）**：
   - `EstimateLogicalSingleComparisonSelectivity` / `EstimateSingleComparisonSelectivity`：当 `col <op> rhs` 中 `rhs` 不是列引用且不是常量（如 `$1`、`outer.id`）时：
     - `EQ`：若有 `ColumnStats`，使用 `(1 - null_frac) / max(1, ndv)`；否则 `kDefaultEqSelectivity`；
     - `NEQ`：`1 - eq_sel`；
     - `LT/LTE/GT/GTE`：若有 `ColumnStats`，使用 `(1 - null_frac) * kDefaultRangeSelectivity`；否则 `kDefaultRangeSelectivity`。
   - `EstimateIndexSpecSelectivity`：对非 `BoundConstantExpr` 的等值/范围边界采用上述对应选择率估算；PK/Unique 点查（如 `WHERE pk = $1`）仍然封顶 `est_rows = std::min(est_rows, 1.0)`，确保点查始终优先走索引。
4. **物理化与执行（`src/planner/physical_planner.cpp`、`src/execution/pipeline.cpp`、`src/execution/operators/index_scan.cpp`）**：
   - `Planner::CreatePhysicalPlan`：通过 `scan.spec.Clone()` 构造 `PhysicalIndexScanNode`，并对 `spec` 中每个 `BoundExpr` 调用 `ResolvePhysicalExpr(expr, empty_slots)`（保证不含未降级的本地列引用；保留已由外层降级的 `BoundOuterColRefExpr`）。
   - `PipelineBuilder`：构造 `PhysicalIndexScan` 时传入 `scan.spec.Clone()` 与 `exec_ctx`。
   - `PhysicalIndexScan`：
     - 新增 `const ExecContext* exec_ctx_` 与运行期解析后的 `ResolvedBounds`（`std::vector<Value> eq_values`、`std::optional<ResolvedRangeBound> range_low/range_high`、`bool has_null_bound`、`bool bounds_evaluated_`）。
     - 首次 `GetData` 调用 `EnsureBoundsEvaluated()`，用无列 1 行 `DataChunk` + `exec_ctx_` 对所有边界表达式求值一次：
       - 若任一求值返回错误（如 `1 / 0`、非法类型转换），立即向上返回该 `Status`；
       - 若任一求值为 `NULL`，置 `has_null_bound = true`，`GetDataPointLookup` / `GetDataRangeScan` 均直接返回 `SourceResult::FINISHED`（0 行）；
       - 否则用求值结果执行既有的点查 / 区间扫描 / 覆盖索引扫描逻辑（含唯一索引双分区 `0x00`/`0x01` 与 `DESC` 倒序边界）。
5. **EXPLAIN 展示（`src/planner/explain.cpp`）**：
   - `FormatIndexConditions` 使用 `FormatBoundExpr(expr, nullptr)` 格式化等值与范围边界。
   - `PhysicalLimitNode` 使用 `FormatBoundExpr(lim.limit.get(), nullptr)` / `FormatBoundExpr(lim.offset.get(), nullptr)`。

---

## 4. 验证计划

1. **新增专项单元测试**（`tests/unit/p1_2_expr_bounds_limit_test.cpp`）：
   - `LIMIT $1 OFFSET $2` 参数类型推断（`INT8`）、`LIMIT COALESCE($1, 2)`、`LIMIT (SELECT ...)`、`LIMIT 0`、`LIMIT NULL`、`OFFSET NULL`、空表执行 `LIMIT $1`（`$1 = -1`）报 `22003`、非法列引用/类型校验。
   - `PhysicalIndexScan` 直接求值 `$1`、`$1 = NULL` 短路、边界求值运行期报错透传。
   - `IndexSelection` 与 CBO：`WHERE pk = $1` 选 PK 点查、`WHERE idx_col = $1` 选二级/覆盖索引、`WHERE k >= $1 AND k <= $2`（含 `ASC` / `DESC` 复合索引）、`WHERE pk = $1 + 1`、`WHERE k >= $1 AND k >= $2` 残余过滤保真、`WHERE pk = random()` 拒绝走索引、关联子查询 `SELECT (SELECT u.v FROM u WHERE u.id = t.id) FROM t` 内表走 PK 索引查找、`EXPLAIN` 格式化校验。
2. **Extended Query / Wire E2E 验证**（`tests/e2e/test_m4_ecosystem.py`）：
   - 通过真实 `psycopg` Extended Query 执行参数化点查、参数化范围查、参数化 `LIMIT $1 OFFSET $2`、重复绑定不同参数值（命中/未命中/NULL/负数报错）以及 `EXPLAIN` 计划验证。
3. **全量回归**：`cmake --build build -j`（0 warnings）+ `ctest --test-dir build -LE e2e` + `ctest --test-dir build -L e2e` 100% 通过。
