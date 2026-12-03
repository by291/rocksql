# RockSQL SQL 模块架构评估、扩展清单与分阶段重构路线图

- **日期**: 2026-11-29
- **状态**: Living Roadmap（用于后续迭代跟踪，避免实施过程中遗忘关键架构债与前置依赖）
- **评估基线**: 已完成 `libpg_query` Protobuf 解析、自包含 AST、Binder、Logical/Physical Plan、6-Pass Optimizer、Push-Based Vectorized Pipeline、`FunctionRegistry`、SSI、行锁/EPQ、表级 MDL、事务 DDL、Extended Query、`pg_catalog` 虚拟表与大事务写缓冲 Spill。

---

## 总体结论

1. **宏观分层架构健康，无需推倒重写**：`Parser → Binder → LogicalPlan → Optimizer → PhysicalPlan → Vectorized Push Pipeline` 边界清晰、强类型、无循环依赖。
2. **增量扩展友好，深水区存在结构性瓶颈**：新增常规标量函数、独立 RBO 规则、虚拟表或基础语法映射可直接沿用现有结构；但向现代专业数据库（PostgreSQL / DuckDB / TiDB / CockroachDB）核心能力演进时，存在 **6 处结构性紧耦合**，需要先做针对性的局部重构再叠加复杂特性。

---

## 一、SQL 模块待扩展能力清单

### 1. SQL 语言与语义层（Parser / Binder / Catalog）

- **分析查询核心能力**
  - [ ] **Window Functions（窗口函数）**：`OVER (PARTITION BY ... ORDER BY ... ROWS/RANGE/GROUPS BETWEEN ...)`，`ROW_NUMBER`/`RANK`/`DENSE_RANK`/`LAG`/`LEAD`/聚合窗口
  - [ ] **完整集合运算**：在 `ast::SetOpKind`（`src/parser/ast.hpp`）补齐 `INTERSECT [ALL]`、`EXCEPT [ALL]`
  - [ ] **聚合增强**：`COUNT(DISTINCT x)` / `SUM(DISTINCT x)`、聚合 `FILTER (WHERE ...)`、有序聚合（`STRING_AGG(... ORDER BY ...)`、`ARRAY_AGG`）、`GROUPING SETS / ROLLUP / CUBE`、`DISTINCT ON (...)`
  - [ ] **CTE 与子查询补齐**：`WITH RECURSIVE`（递归 CTE）、CTE 物化控制（`MATERIALIZED` / `NOT MATERIALIZED`，解决 `src/binder/bind_select.cpp` 当前直接内联导致的重复计算）、`LATERAL` 子查询与表函数、`op ANY/ALL (subquery)`
- **生产级 DML**
  - [x] `INSERT INTO ... SELECT ...`（扩展 `ast::InsertStmt`，突破当前仅支持 `VALUES`）
  - [x] `INSERT ... ON CONFLICT DO UPDATE / DO NOTHING`（UPSERT）
  - [x] `INSERT / UPDATE / DELETE ... RETURNING`
  - [ ] 多表 `UPDATE ... FROM ...`（已完成）、`DELETE ... USING ...`（已完成）、`MERGE INTO`（待办）
- **DDL、约束与数据库对象**
  - [ ] `ALTER TABLE`（`ADD/DROP/RENAME COLUMN`、`ALTER TYPE`、`ADD/DROP CONSTRAINT`）、`TRUNCATE`、`CREATE TABLE AS`（复用 `RowCodec` 已预留的 `schema_version`）
  - [ ] 约束与默认值体系：列 `DEFAULT` 表达式、`CHECK` 约束、`FOREIGN KEY`（含 `ON DELETE/UPDATE` 级联动作）、`SEQUENCE` / `SERIAL` / `IDENTITY` / 生成列
  - [ ] 对象与索引增强：`VIEW` / `MATERIALIZED VIEW`、多 Schema 与 `search_path`（解除 `Catalog::kDefaultSchema = "public"` 强假设）、部分索引（Partial Index）、表达式索引、`INCLUDE` 覆盖列索引
  - [ ] 动态参数化 `LIMIT / OFFSET`（支持 `LIMIT $1 OFFSET $2`）

### 2. 类型系统与函数生态

- [ ] **高频 PostgreSQL 类型**：`TIMESTAMPTZ`、`TIME`、`INTERVAL`、`BYTEA`、`UUID`、`JSON / JSONB`、一等公民 `ARRAY<T>`（替换当前 `src/function/array_functions.cpp` 基于 `TEXT` 字符串解析的模拟实现）、`VARCHAR(n)` 长度约束与 `COLLATION`
- [ ] **内置函数补齐**：日期时间函数（`NOW()`、`CURRENT_TIMESTAMP`、`DATE_TRUNC`、`EXTRACT`、`AGE` 等）、常用字符串函数（`SUBSTR`、`TRIM`、`REPLACE`、`SPLIT_PART`、`POSITION`、`CONCAT_WS`）、数学函数（`ROUND`、`CEIL`、`FLOOR`、`POWER`、`SQRT`）、条件函数（`GREATEST`、`LEAST`）
- [ ] **函数体系扩展**：聚合函数与表函数注册表化 + 函数重载解析（Overload Resolution）

### 3. 查询优化器与统计信息（RBO / CBO）

- [ ] **统计信息升级**：在 `ColumnStats`（`src/catalog/catalog_types.hpp`）补充等深直方图（Equi-Depth Histogram）、高频值（MCV）、多列相关性统计，并增加后台 `AUTO-ANALYZE`
- [ ] **物理属性与排序消除（Interesting Orders）**：利用 PK / IndexScan 天然有序性消除 `ORDER BY` 的 `Sort`、`Backward Index Scan`、`Sort + Limit → Top-N 堆排序`、以及 `Merge Join / Stream Aggregate`
- [ ] **访问路径与 OLTP 关键优化**：
  - [ ] 参数化谓词走索引（解决 `src/optimizer/index_selection.cpp` 仅匹配 `BoundConstantExpr` 导致 `WHERE id = $1` 全表扫描的问题）
  - [ ] `Index Nested Loop Join (INLJ)`
  - [ ] `IN (...)` / `OR` 多区间扫描（Multi-Range Index Scan / Index Union）与 `LIKE 'prefix%'` 前缀范围推导
- [ ] **通用逻辑改写**：
  - [ ] 通用子查询去关联（突破 `src/optimizer/subquery_decorrelate.cpp` 仅支持 1 层 `IN`/`EXISTS`/`NOT EXISTS` 的限制，支持 Scalar、聚合关联、`LATERAL`、Dependent Join / Mark Join）
  - [ ] 等价类推导（Equivalence Classes，如 `a.id = b.id AND a.id = 5 ⇒ b.id = 5`）
  - [ ] Outer Join 化简为 Inner Join、Limit 下推、冗余 Join 消除
- [ ] **执行计划缓存（Plan Cache）**：为 `PreparedStatement` 引入 Generic Plan / Custom Plan 缓存与 Schema Version 失效机制（取代 `src/server/session_extended.cpp` 每次 `ExecutePortal` 全链路重编）

### 4. 执行引擎与运行时

- [ ] **统一内存管理与算子落盘（Spill-to-Disk）**：引入查询级/全局 `MemoryManager`（`work_mem`），复用现有 `SpillStore` 为 `Sort`、`HashJoin`、`HashAgg`、`Distinct` 实现 External Merge Sort 与分区哈希落盘
- [ ] **端到端列式/紧凑内存表示**：消除热路径退化为 `std::vector<std::vector<Value>>` 与 `std::unordered_map<std::string, ...>`
- [ ] **流式结果输出与网络背压**：打破 `QueryResultSink` / `Portal` 先全量物化再按 `max_rows` 切片的模式，直接按 `DataChunk` 流向 Wire 编码器，并补齐 Wire 二进制格式（`format_code = 1`）
- [ ] **单查询并行与运行时优化**：`Morsel-Driven` 并行执行框架、HashJoin Build 侧 `Runtime Filter / Bloom Filter` 下推至 Probe Scan

---

## 二、当前架构评估与 6 大局部重构点

### 可直接平滑扩展的部分（无需结构改动）
- 新增常见标量函数（`FunctionRegistry`）
- 新增简单独立 RBO 规则（`kOptimizerPipeline`）
- 新增 `pg_catalog` 虚拟表与 GUC 参数
- 扩展 `libpg_query` Protobuf 语法解析覆盖
- 基于 `RowCodec::schema_version` 实现基础 Schema 版本兼容读取

### 需要局部重构的 6 个结构性瓶颈

| 编号 | 结构性瓶颈 | 当前代码位置 | 核心问题 | 重构方向 |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | **位置依赖的扁平列下标 `col_idx`** | `src/binder/bound_expr.hpp`<br>`src/optimizer/join_order.cpp`<br>`src/optimizer/predicate_pushdown.cpp`<br>`src/planner/logical_planner.cpp` | 全程用 0-based `col_idx` 和 `outer_depth + outer_col_idx` 定位列；每次 Join 重排、谓词下推、列裁剪都要手工平移/编解码下标，加入窗口函数、通用去关联、CTE 共享或 Cascades 时极易失控 | 在 Binder / LogicalPlan / Optimizer 全面引入全局稳定列标识 **`ColumnBinding { table_index, column_index }`**，仅在 `Logical → Physical` 阶段一次性绑定为物理 `DataChunk` 的 `slot_idx` |
| **R2** | **常量写死的 `IndexScanSpec` 与固定 6-Pass + 1:1 降级** | `src/planner/logical_plan.hpp`<br>`src/optimizer/optimizer.cpp`<br>`src/optimizer/index_selection.cpp`<br>`src/planner/physical_planner.cpp` | `IndexScanSpec` 只存编译期 `Value`（参数化 `$1` 无法走索引）；固定顺序 6-Pass + 单亲 `unique_ptr` 树 + 1:1 物理降级无法表达 Interesting Orders、INLJ 联合寻优和 CTE DAG 共享 | **短期**：`IndexScanSpec` 边界改为 `BoundExpr` + 多区间支持；`PhysicalPlanner` 引入 `PhysicalProperties`（有序性传播与 `TopN` 融合）；CTE 引入显式 `LogicalCteProduce/Consume`。<br>**长期**：演进到 Volcano / Cascades Memo 框架 |
| **R3** | **热路径行存 `Value` 退化与无界 Breaker 内存** | `src/execution/analytics_operators.hpp`<br>`src/execution/operators/seq_scan.cpp`<br>`src/execution/operators/sort.cpp`<br>`src/execution/operators/hash_join.cpp`<br>`src/execution/operators/hash_agg.cpp` | `RowCodec::DecodeRow` 与各 Breaker 内部退化为 `std::vector<std::vector<Value>>` + `std::unordered_map<std::string, ...>`，吃掉向量化收益且无法准确统计内存和高效落盘 | 引入按 Block 分配的 **紧凑行布局（`TupleDataCollection` / `RowLayout`）** 与 **开放寻址向量化 HashTable**；`RowCodec` 直接解码进 `DataChunk`；接入 `MemoryManager` + `SpillStore` |
| **R4** | **执行管线耦合于单线程、全量物化与无输出 DML Sink** | `src/execution/operator_base.hpp`<br>`src/execution/pipeline.hpp`<br>`src/server/session.hpp` | Source/Sink 未拆分 Global/Local 状态（无法并行）；DML 仅作为无输出 Sink（不支持 `RETURNING`）；`QueryResultSink` / `Portal` 全量物化结果行（无法流式背压） | 拆分 `GlobalState / LocalState` + `Combine()`；让 DML 支持向下游输出 `DataChunk`；引入可暂停/流式 `ResultSink` 直接对接 Wire 编码 |
| **R5** | **类型与函数注册表非对称扩展** | `src/common/type.hpp`<br>`src/common/value.hpp`<br>`src/execution/vector.hpp`<br>`src/function/scalar_function.hpp` | `LogicalType` 仅 3 字节定长且 `VectorBuffer` 为封闭 `std::variant`，装不下 `ARRAY<T>` / `STRUCT` / `VARCHAR(n)`；聚合函数（`AggFuncKind` + `HashAggAccumulator`）与表函数未注册化，标量函数缺重载解析 | `LogicalType` 增加可选 `std::shared_ptr<const ExtraTypeInfo>`，`Vector` 支持嵌套子向量；建立 `AggregateFunctionRegistry`（`StateSize/Init/Update/Combine/Finalize`）与 `TableFunctionRegistry`，补齐重载解析 |
| **R6** | **执行期延迟规划子查询 + Prepared 无计划缓存** | `src/execution/expr/subquery_executor.cpp`<br>`src/server/session_extended.cpp`<br>`src/binder/bound_stmt.hpp` | 未去关联子查询在执行期反向调用 `Planner`（`EXPLAIN` 不可见、依赖倒置）；`ExecutePortal` 每次全量重编；`limit/offset` 为静态 `int64_t` | 将未去关联子查询前移到 `Planner` 统一产出子计划节点；`limit/offset` 改为 `BoundExpr`；为 `PreparedStatement` 实现基于 `schema_version` 校验的 Plan Cache |

---

## 三、分阶段实施路线图

### Phase 1：核心 IR 地基加固（高杠杆前置重构，避免后续大规模返工）
- **目标**：消除 R1、R2（轻量部分）、R5（函数部分）、R6（前移规划与参数化），让后续所有功能开发在干净的抽象上推进。
- **关键交付**：
  1. [x] **R1**：Binder / LogicalPlan / Optimizer 全面迁移到 `ColumnBinding { table_index, column_index }`，在物理化边界统一降级为 `slot_idx`。
  2. [x] **R2-a / R6-a**：`IndexScanSpec` 边界表达式化（`BoundExpr`）+ `BoundSelect::limit/offset` 表达式化，打通 `WHERE pk = $1` 走索引与 `LIMIT $1 OFFSET $2`。
  3. [x] **R5-a**：抽离 `AggregateFunctionRegistry` 与 `TableFunctionRegistry`（同步支撑后续 `COUNT(DISTINCT)`、`FILTER`、窗口函数和并行聚合）。
  4. [x] **R6-b**：将 `SubqueryExecutor` 的子查询规划前移至 `Planner`，切断 `execution → planner` 运行时反向依赖，并让 `EXPLAIN [ANALYZE]` 展示嵌套子计划。

### Phase 2：OLTP 生产完备性（补齐核心业务 SQL、DDL 与并发吞吐）
- **目标**：满足真实 OLTP 应用与主流 PG 驱动/ORM 的日常生产需求。
- **关键交付**：
  1. [x] **DML 生产能力**：`INSERT ... SELECT`、`INSERT/UPDATE/DELETE ... RETURNING`（含 **R4** DML 输出流化）、`INSERT ... ON CONFLICT (UPSERT)`、`UPDATE ... FROM` / `DELETE ... USING`。
  2. [x] **DDL 与约束体系**：`ALTER TABLE`、`DEFAULT`、`CHECK`、`FOREIGN KEY`、`SEQUENCE / SERIAL / IDENTITY`、`VIEW`、多 Schema 与 `search_path`。
  3. [x] **OLTP 查询性能**：`Index Nested Loop Join`、`IN`/`OR` 多区间索引扫描、前缀 `LIKE` 范围索引、`PreparedStatement` Plan Cache（Generic/Custom Plan）。
  4. [x] **流式结果与类型函数补齐**：流式 `Portal` / Wire 输出（消除全量物化）、`TIMESTAMPTZ` / `INTERVAL` / `UUID` / `BYTEA` / `JSONB` 及高频日期/字符串/数学函数。

### Phase 3：OLAP 深度能力与大规模查询稳定性
- **目标**：在大数据集下不 OOM、具备现代分析查询表达力与多核扩展能力。
- **关键交付**：
  1. [x] **R3 内存治理与高性能存储**：`TupleDataCollection` 紧凑行存储 + 向量化开放寻址 HashTable + `RowCodec` 直写 `DataChunk` + `MemoryManager (work_mem)` + `Sort / HashJoin / HashAgg / Distinct` 落盘。
  2. [x] **CBO 与物理属性**：等深直方图 + MCV + `AUTO-ANALYZE`；`PhysicalProperties`（Interesting Orders 消除 Sort、`TopN` 堆排序、`Backward Index Scan`、`Merge Join`）；等价类推导与 Outer Join 化简。
  3. [x] **高级分析 SQL**：窗口函数、`WITH RECURSIVE`、CTE 共享物化（DAG Plan）、`INTERSECT / EXCEPT`、`GROUPING SETS / ROLLUP / CUBE`、通用子查询去关联（Dependent Join / Mark Join / Single Join / `ANY`/`ALL` / `LATERAL`）。
  4a. [x] **R4 终极形态 (Phase 3.4a)**：`ParallelExecutor` + `GlobalState / LocalState` Morsel-Driven 单查询并行执行 + Blocked Bloom / Min-Max `Runtime Filter` 下推（含多 SST 区间分片、MemTable/RYOW 批次并行、并行 `HashAgg` 部分状态+原始分片对账、`Sort`/`TopN`/`Distinct`/`HashJoin` 并行合并、会话 TLS 透传与 SSI/GUC 完整兼容）。
  4b. [x] **R5 终极形态 (Phase 3.4b)**：`LogicalType::ExtraTypeInfo` 与一等公民递归 `ARRAY<T> / STRUCT (RECORD)` 复合类型体系（嵌套列式 `Vector`/深拷贝 CoW/零拷贝 `ProjectStructField`、`RowCodec`/`KeyCodec`/`RowLayout` 递归规范哈希与落盘、事务化 `CREATE/DROP TYPE` 与 `pg_type`/MDL 闭环、语法级 3VL `RowCompareExpr`、4 段列字段解析与 `(s).*` 展开、全套数组/结构体函数、可落盘/并行 `array_agg` 与复合 `MIN`/`MAX`、`unnest`/`LATERAL unnest` 及 `psycopg` 原生数组线协议往返）。
