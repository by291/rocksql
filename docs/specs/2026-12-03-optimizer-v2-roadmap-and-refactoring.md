# RockSQL Optimizer v2 架构演进、局部重构与分阶段路线图（记账本）

- **日期**: 2026-12-03
- **状态**: Living Roadmap（Phase 4 迭代总账，按子阶段拆分 Spec / Plan 并逐项核销）
- **评估基线**: 已完成 Phase 1–3 全量能力——位置无关 `ColumnBinding`、8-Pass 逻辑优化管道（[optimizer.cpp](file:///Users/by291/devel/cpp/rocksql/src/optimizer/optimizer.cpp)）、Neumann-Kemper 通用子查询去关联、MCV + 等深直方图统计与 `AUTO-ANALYZE`、Selinger 子集 DP（`n <= 8`）+ Greedy Join 重排、多区间/前缀 `LIKE`/覆盖/反向索引扫描与 `INLJ`、`PhysicalProperties` 排序消除与 `MergeJoin`/`TopN`、Prepared Plan Cache、以及 Morsel-Driven 并行执行与 Runtime Filter 下推。
- **核心架构选型（针对 B2）**: **采用路线二——“可迭代 RBO Rewrite Group + `LogicalProperties` + DPhyp 超图 Join 重排 + 独立 Physical Optimization 阶段”（PostgreSQL / DuckDB / Umbra 路线）**，暂不引入全量 Cascades/Memo 框架。
  - **决策依据**: RockSQL 是单机多核 LSM 引擎，无分布式 Shuffle/Partitioning 物理属性维度；路线二可 100% 复用现有 `ColumnBinding`、`LogicalPlanNode`、`SelectivityEstimator` 与 `PhysicalProperties` 资产，编译耗时低、计划可预测性强、回归调试成本可控，同时保留未来平滑升级的抽象边界（`OptimizerContext` + `LogicalProperties`）。

---

## 一、四大结构性瓶颈与局部重构点（B1–B4）

底层 IR（`ColumnBinding` + 清晰分层）无需推倒重写，但向一流单机现代优化器演进前，需要解决以下 4 处结构性瓶颈：

| 编号 | 结构性瓶颈 | 当前代码位置 | 核心症结 | 局部重构方向 | 解决阶段 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1** | **单向固定 8-Pass 流水线与裸参数透传** | `src/optimizer/optimizer.cpp`<br>`src/optimizer/equivalence_class.cpp` | Pass 间存在 Phase Ordering 互相解锁（如去关联/Join 消除/聚合下推后再触发下推与 EC），目前靠局部嵌套回调打补丁；各 Pass 仅接收 `(catalog, snapshot_read_ts)`，缺乏统一会话/代价上下文 | 引入统一 **`OptimizerContext`**（封装 `Catalog`、`snapshot_read_ts`、`work_mem`、并行度、代价参数、`enable_*` 开关、CTE 元数据）；将逻辑改写组织为**有界不动点迭代的 Rewrite Group** | Phase 4.1a |
| **B2** | **逻辑寻优与物理探索割裂** | `src/optimizer/join_order.cpp`<br>`src/optimizer/index_selection.cpp`<br>`src/planner/physical_planner.cpp` | Join 重排在索引选择之前且仅支持 `INNER`/`CROSS` 区域、每子集仅留 1 个形态（丢弃 Interesting Orders）；`MergeJoin`/有序扫描探索混在 2800 行的 `physical_planner.cpp` 中（依赖 `merge_explore_budget = 16`）；Runtime Filter 在定型后盲目挂载 | 1. 将物理探索抽回 `src/optimizer/physical_optimizer.*`，`physical_planner.cpp` 回归纯粹 `ColumnBinding -> slot_idx` 降级；<br>2. 将 `join_order.cpp` 升级为 **DPhyp 超图 DP**（跨 Outer/Semi/Anti 重排 + 按 `(subset, order)` 保留帕累托前沿），统一竞争 Base Access Path + `HashJoin`/`MergeJoin`/`INLJ` | Phase 4.4a / 4.4b |
| **B3** | **缺少一等公民 `LogicalProperties` 派生与缓存** | `src/optimizer/cost_model.cpp`<br>`src/optimizer/physical_properties.hpp` | `EstimateLogicalPlan` / `ResolveLogicalColumnStatMap` 反复递归重算整棵子树；`CTE_SCAN` 硬编码 100 行且丢弃生产端列统计（重创去关联 `__decorr_outer`）；缺少统一向上传播的 `unique_keys` / `non_null` / `functional_dependencies` | 新增 **`LogicalProperties` 派生与缓存层**，统一计算并传播 `estimated_rows`、`LogicalColumnStatMap`（打通 `CTE_ANCHOR -> CTE_SCAN`）、`unique_keys`、`non_null_bindings` 与 `functional_dependencies` | Phase 4.1b |
| **B4** | **代价模型维度单一且与运行时单向隔离** | `src/optimizer/cost_model.hpp`<br>`src/planner/physical_plan.hpp`<br>`src/execution/pipeline.cpp` | 单标量经验常数，不感知列宽、RocksDB LSM I/O、`work_mem` Spill 悬崖与并行度 DOP；物理计划树执行期不可变，缺乏基于遥测的运行时纠偏 | 代价模型接入 `CostParameters`、行宽、Spill 惩罚与 DOP 加速比；远期在 `PipelineExecutor` 阶段边界增加轻量 AQE 反馈钩子 | Phase 4.1a / 4.3b / 4.5b |

---

## 二、现代优化器能力扩展总账（Master Checklist）

### 1. 优化器基础设施与上下文
- [x] `OptimizerContext` 与 `CostParameters`（`work_mem`、`max_parallel_workers`、代价权重、`enable_hashjoin`/`enable_mergejoin`/`enable_indexscan`/`enable_inlj`/`enable_seqscan` GUC）
- [x] 有界不动点迭代的 Rewrite Group 框架（替代单向静态 Pass 硬拼接）
- [ ] `LogicalProperties` 派生与缓存（`estimated_rows`、列统计、`CTE_ANCHOR -> CTE_SCAN` 统计/约束传播、`unique_keys`、`non_null_bindings`、`functional_dependencies`）

### 2. 逻辑改写与语义优化（RBO）
- [ ] 跨 `LogicalAggregate` 谓词下推（仅依赖所有 `GROUPING SETS` 交集列的 `HAVING`/外层谓词）
- [ ] 跨 `UNION` / `SET_OP` 与单消费者 `CTE` 谓词下推
- [ ] 等价类范围/不等式传递（`a = b AND a >= C => b >= C`）
- [ ] `OR` 公共因子提取（CNF Factoring）
- [ ] 超大 `IN (...)` 列表转 `Hash Semi Join (Values)`（突破 `kMaxIndexOrBranches = 1024` 退化）
- [ ] 冗余 `LEFT JOIN` 消除（基于右表 PK/Unique + 无右表列引用）
- [ ] 冗余 `INNER JOIN` 消除（基于 `FK + NOT NULL` + 无父表非键列引用）
- [ ] 冗余 `DISTINCT` 消除与 `GROUP BY` 函数依赖列裁剪（基于 `unique_keys` & `FD`）
- [ ] 基于 `CHECK` 约束的矛盾消除与分区/分支剪枝
- [ ] Eager Aggregation（部分聚合下推至 Join 下方）
- [ ] 窗口 Top-N 改写（`ROW_NUMBER() / RANK() OVER (PARTITION BY ... ORDER BY ...) <= N` -> `Partitioned Top-N`）
- [ ] 代价驱动的 CTE 物化/内联决策（替代静态启发式）
- [ ] 表达式级优化（表达式 CSE、Sargable 算术/时间改写）

### 3. 统计信息与基数估计（CBO 核心）
- [ ] 多列相关性统计（`CREATE STATISTICS` / 自动采集：Multi-Column NDV、Functional Dependencies、Multi-Column MCV）
- [ ] `SelectivityEstimator` 接入多列统计，修正多条件联合过滤与复合键 `GROUP BY`/Join 的独立性低估
- [ ] 基于 `FOREIGN KEY -> PRIMARY KEY` 的参照完整性 Join 基数估计
- [ ] `CTE_SCAN` / `SET_OP` / `TABLE_FUNC` 基数与统计传播校准（消除硬编码 `100.0` / `10.0`）

### 4. 超图 Join 重排与物理寻优
- [ ] 物理优化阶段独立化（`src/optimizer/physical_optimizer.{hpp,cpp}`），剥离 `physical_planner.cpp` 中的寻优逻辑
- [ ] **DPhyp** 超图 Join 重排（支持冲突规则 TES/SES，跨 `INNER`/`LEFT`/`RIGHT`/`SEMI`/`ANTI` 联合重排）
- [ ] 稀疏连接图精确 DP 扩容至 15~20 表 + 超大规模回退（Linearized DP / GOO + 局部搜索）
- [ ] Property-Aware DP：按 `(subset, interesting_order)` 维护帕累托前沿，联合竞争 Base Access Path（Seq/Index/Ordered Index）与 `HashJoin` / `MergeJoin` / `INLJ`
- [ ] Runtime Filter 预期剪枝收益纳入 Join 顺序与 Build/Probe 方向代价评估

### 5. 物理算子、访问路径、代价模型与 AQE
- [ ] `PhysicalStreamAggNode`（流式有序聚合）与 Sorted `DISTINCT`
- [ ] `Index-Only MIN/MAX` 单点 Seek 优化
- [ ] 多索引合并（Bitmap Index Intersection / Index Union）与 `Index Skip Scan`
- [ ] Partial Index / Expression Index / `INCLUDE` 覆盖列索引匹配（随 Catalog 索引能力同步启用）
- [ ] 精细化代价模型：列宽 + RocksDB LSM（Point-Get vs Range Seek vs 回表）+ `work_mem` Spill 悬崖惩罚 + 并行度 DOP 加速比
- [ ] 轻量 AQE（基于 `PipelineExecutor` 阶段边界的实际行数反馈：动态 Build/Probe 反转、动态并行度/Bloom Filter 调节）
- [ ] 参数敏感多计划缓存（PSP：按倾斜列参数桶维护多套计划）

---

## 三、分阶段拆分路线图（Phase 4.1 – 4.5）

以下每个子阶段均为**自包含的工程交付单元**，后续推进时可按单子阶段独立编写 `docs/specs/` 设计稿与 `docs/plans/` 实施计划。

### Phase 4.1：优化器底座加固（解决 B1、B3、B4-a）
> **目标**：先建好基础设施，消除统计重复计算与 CTE 失明，为后续所有改写和 DPhyp 提供统一上下文与逻辑属性。

- **4.1a `OptimizerContext`、`CostParameters` 与迭代式 Rewrite Group**
  - **改动模块**: `src/optimizer/optimizer.{hpp,cpp}`, `src/optimizer/cost_model.{hpp,cpp}`, `src/server/session*.cpp`（GUC 透传）
  - **交付内容**:
    1. 定义 `OptimizerContext`（`catalog`, `snapshot_read_ts`, `work_mem_bytes`, `max_parallel_workers`, `CostParameters`, `PlanToggleFlags` 如 `enable_hashjoin`/`enable_mergejoin`/`enable_indexscan`/`enable_inlj`/`enable_seqscan`）。
    2. 暴露核心优化器 GUC（支持 `SET enable_hashjoin = off` 等标准 PG 调优/测试开关）。
    3. 重构 `Optimizer::Optimize` 为分阶段编排：`Pre-Rewrite` -> `Bounded Rewrite Fixed-Point Loop` -> `Join/Access-Path CBO` -> `Post-Rewrite / Column Pruning`。
  - **验收标准**: 全量现有测试零退化；通过 GUC 开关可在 `EXPLAIN` 中精确切换算子选择。

- **4.1b `LogicalProperties` 派生与 CTE 统计/约束传播**
  - **改动模块**: `src/optimizer/logical_properties.{hpp,cpp}`（新增）, `src/optimizer/cost_model.cpp`
  - **交付内容**:
    1. 建立按节点派生并缓存的 `LogicalProperties`：`estimated_rows`、`LogicalColumnStatMap`、`unique_key_sets`（由 PK/Unique/`GROUP BY`/`DISTINCT`/1-row 推导）、`non_null_bindings`、`functional_dependencies`。
    2. 打通 `LogicalCteAnchor -> LogicalCteScan` 属性映射表，让去关联生成的 `__decorr_outer` 与用户 CTE 完整保留生产端基数、列统计与唯一键信息。
    3. `CostModel` 复用缓存属性，消除 DP 与物理化阶段的重复子树遍历。
  - **验收标准**: 去关联后的 CTE 下游 Join/Filter 估算行数与真实分布同量级（不再硬编码 `100.0`）；`unique_keys` 在 SPJ/Agg/CTE 上推导完整正确。

---

### Phase 4.2：语义级逻辑改写与跨边界下推（高 ROI RBO 升级）
> **目标**：充分利用 Catalog 约束与 `LogicalProperties`，覆盖真实业务/ORM/BI 查询中收益最高的一批无损代数改写。

- **4.2a 跨边界谓词下推与表达式规范化**
  - **依赖**: Phase 4.1a
  - **改动模块**: `src/optimizer/predicate_pushdown.cpp`, `src/optimizer/equivalence_class.cpp`, `src/optimizer/constant_folding.cpp`, `src/optimizer/index_selection.cpp`
  - **交付内容**:
    1. `LogicalAggregate` 下推仅引用所有 `GROUPING SETS` 交集列的 `HAVING`/外层过滤（确保不破坏 `ROLLUP`/`CUBE` 生成的 NULL 汇总行与 `GROUPING()`）。
    2. `LogicalUnion` / `LogicalSetOp` 分支下推（严格遵守 `INTERSECT`/`EXCEPT` 语义与列位映射）及单消费者 `CTE_ANCHOR` 谓词下推。
    3. `EquivalenceClass` 支持安全的一元区间/不等式传播（`a = b AND a >= C => b >= C`，遵守精确类型与 3VL/fault 安全）。
    4. `OR` CNF 公共因子提取；超大常量 `IN (...)` 列表转为 `LogicalValues + Hash Semi Join`。
  - **验收标准**: 典型 `HAVING` 过滤、视图 `UNION ALL` 过滤、跨 Join 范围条件均可在 `EXPLAIN` 中下推至基表并触发索引扫描。

- **4.2b 约束驱动语义优化（Join / Distinct / GroupBy / Check 消除）**
  - **依赖**: Phase 4.1b (`LogicalProperties::unique_keys` / `non_null_bindings` / `FD`)
  - **改动模块**: `src/optimizer/semantic_rewrite.{hpp,cpp}`（新增）, `src/optimizer/column_pruning.cpp`
  - **交付内容**:
    1. **冗余 `LEFT JOIN` 消除**：当右表连接键覆盖右表某个 `unique_key` 且上层不引用右表任何列（含 `COUNT(*)` 场景安全）时直接消除右表与 Join。
    2. **冗余 `INNER JOIN` 消除**：基于 `Catalog` 中已校验的 `FK + 子表 FK 列 NOT NULL`（且无父表非键列引用及非等价残余条件）消除父表扫描。
    3. **冗余 `DISTINCT` 消除与 `GROUP BY` 键精简**：利用 `unique_keys` 消除多余 `LogicalDistinct`；利用 PK/Unique 函数依赖缩减 `GROUP BY` 分组键。
    4. **`CHECK` 约束剪枝**：结合 `TableCatalogEntry::check_constraints` 与查询谓词做矛盾检测，直接化简为空表扫描。
  - **验收标准**: ORM 宽表视图查询自动裁掉未引用维度表；所有 3VL / NULL / `MayRaiseRuntimeError` 边界回归通过。

---

### Phase 4.3：高精度基数估计与精细化代价模型（解决 B4-b）
> **目标**：补齐 CBO 最核心的“算得准”能力，让复杂过滤、多表连接、宽行表和大内存查询的计划选择稳定可靠。

- **4.3a 多列相关性统计（Extended Statistics）**
  - **依赖**: 无强阻塞（与 4.2 可并行）
  - **改动模块**: `src/parser/`, `src/binder/`, `src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.cpp`, `src/execution/analyze*`, `src/optimizer/selectivity_estimator.cpp`
  - **交付内容**:
    1. 扩展 `TableStats` 存储多列统计对象（`ndistinct` 联合 NDV、`dependencies` 列间函数依赖度、联合 `mcv`），支持 `CREATE / DROP STATISTICS`（兼容 PG 语法）并在 `ANALYZE` / `AUTO-ANALYZE` 时基于现有 30K 蓄水池样本同步计算。
    2. 升级 `SelectivityEstimator` 在多列 AND 过滤与多列 `GROUP BY`/Join 时优先使用多列统计，回退采用指数衰减（Exponential Backoff）而非盲目连乘，缓解独立性假设雪崩。
  - **验收标准**: 强相关列组合过滤与多列 `GROUP BY` 估算误差从数量级偏差收敛至可控范围。

- **4.3b FK-PK 基数估计与存储/内存/并行感知代价模型**
  - **依赖**: Phase 4.1a, 4.1b, 4.3a
  - **改动模块**: `src/optimizer/selectivity_estimator.cpp`, `src/optimizer/cost_model.cpp`
  - **交付内容**:
    1. 利用 `ForeignKeyConstraintDef` 精确推导子表外键 Join 父表主键的基数（`|Child ⋈ Parent| = |Child| * sel(Parent)`）。
    2. 在 `CostModel` 中引入平均行宽估算、RocksDB Point-Get / Range Seek / 回表随机读权重差异。
    3. 引入 `work_mem` 内存预算估算与 Spill 悬崖代价惩罚（使超内存 `HashJoin`/`HashAgg` 合理让位给 `MergeJoin`/`StreamAgg` 或调整 Build 侧）。
    4. 引入并行度（DOP）与 `Combine` 开销建模，统一权衡单线程索引扫描与多核并行全表扫描。
  - **验收标准**: 构造宽行表、超 `work_mem` 场景与高并发扫描基准，CBO 自动选择更优物理策略。

---

### Phase 4.4：超图 Join 重排与物理优化解耦（解决 B2 核心）
> **目标**：完成 Optimizer v2 的标志性架构升级——打破 Outer/Semi/Anti 屏障，将 Join 枚举与物理属性寻优统一纳入现代 CBO 框架。

- **4.4a 物理优化阶段抽离 + `StreamAggregate` / `Index MIN/MAX`**
  - **依赖**: Phase 4.1a, 4.1b
  - **改动模块**: `src/optimizer/physical_optimizer.{hpp,cpp}`（新增）, `src/planner/physical_planner.cpp`, `src/planner/physical_plan.hpp`, `src/execution/operators/stream_agg.*`（新增）
  - **交付内容**:
    1. 新增 `PhysicalStreamAggNode` 及流式有序聚合执行算子（支持 `GROUP BY` 按序流式输出、`O(1)` 内存、支持 `FILTER` 与有序 `DISTINCT`）。
    2. 实现 `Index-Only MIN/MAX` 改写（单列无分组 `MIN/MAX` 转化为索引前向/后向 `LIMIT 1` Seek）。
    3. 将 `physical_planner.cpp` 中现有的有序索引候选构造、TopN 融合、`MergeJoin` vs `HashJoin` 竞争与 `PhysicalProperties` 传播抽回 `src/optimizer/physical_optimizer.*`，让 `physical_planner.cpp` 回归纯粹的 `ColumnBinding -> slot_idx` 降级与子查询编译。
  - **验收标准**: `physical_planner.cpp` 体积显著瘦身且职责单一；有序输入上的 `GROUP BY` 自动走 `StreamAgg` 消除哈希建表开销；`SELECT MAX(id) FROM big_table` 实现单次 Seek 毫秒级返回。

- **4.4b DPhyp 超图 Join 重排与 Property-Aware DP**
  - **依赖**: Phase 4.1b, 4.3b, 4.4a
  - **改动模块**: `src/optimizer/join_hypergraph.{hpp,cpp}`（新增）, `src/optimizer/join_order.cpp`, `src/optimizer/index_selection.cpp`, `src/optimizer/physical_optimizer.cpp`
  - **交付内容**:
    1. 实现 **Join Hypergraph** 与 **Conflict Rules（TES / SES）**：统一表示 `INNER`、`CROSS`、`LEFT`、`RIGHT`、`FULL`、`SEMI`、`ANTI`、`MARK` 连接及其重排合法性约束，打破原有非内连接屏障。
    2. 实现 **DPhyp**（Moerkotte & Neumann）按连通子图枚举有效 `(S1, S2)` 对：对星型/链式等稀疏图在 15~20 表内保持毫秒级精确最优；超过边数/子图上限（如 `max_csg_cmp_pairs` 预算）平滑降级到 **GOO + Linearized DP / 局部搜索**。
    3. **Access Path 与 Property-Aware 联合寻优**：
       - 枚举每个基表节点的候选 Access Path（`SeqScan` + Top-K `IndexScan` + 满足 Interesting Orders 的有序扫描）；
       - DP 表按 `(subset, interesting_order)` 维护帕累托前沿（支配剪枝），在同一次 DP 中联合比较 `HashJoin`、`MergeJoin` 与 `INLJ`；
       - 在 `HashJoin` 代价中计入可行 `RuntimeFilter`（Bloom + Min/Max）对 Probe 侧基表的预期过滤收益。
  - **验收标准**: 混合 `INNER + LEFT + SEMI/ANTI`（含去关联产出的复杂嵌套查询）可跨边界重排找到最优连接序；12~16 表星型查询（如类 JOB/TPC-H/TPC-DS 风格）规划耗时在毫秒级且无退化。

---

### Phase 4.5：高阶分析优化与运行时闭环（解决 B4-c）
> **目标**：补齐顶级 OLAP 场景的最后几块拼图，并打通优化器与执行引擎之间的动态反馈闭环。

- **4.5a 高阶分析改写与多索引路径**
  - **依赖**: Phase 4.1b, 4.4a, 4.4b
  - **改动模块**: `src/optimizer/`, `src/execution/operators/`
  - **交付内容**:
    1. **Eager Aggregation（部分聚合下推）**：基于 `LogicalProperties` 与代价对比，在“大表 Join 维表后按维表键聚合”模式中评估将局部聚合下推至大表侧的收益。
    2. **Partitioned Top-N 算子与改写**：将 `ROW_NUMBER()/RANK() OVER (PARTITION BY k ORDER BY v) <= N` 改写为分区有界堆 Top-N，消除全量排序与大内存占用。
    3. **代价驱动 CTE 物化/内联决策**：结合消费者数量、可下推谓词选择率与生产代价，自动决定 CTE 共享物化或内联展开。
    4. **多索引路径扩展**：Bitmap Index Intersection / Union、`Index Skip Scan`，以及随 Catalog 扩展支持 Partial / Expression / `INCLUDE` 索引匹配。
  - **验收标准**: 窗口分组 Top-N 内存降至 $O(\text{groups} \times N)$；典型事实表聚合查询通过局部聚合下推大幅降低 Join 行数。

- **4.5b 轻量自适应查询执行（AQE）与参数敏感多计划缓存（PSP）**
  - **依赖**: Phase 4.3b, 4.4b
  - **改动模块**: `src/execution/pipeline.cpp`, `src/server/plan_cache*`, `src/optimizer/`
  - **交付内容**:
    1. **Pipeline 阶段边界轻量 AQE**：上游 Build / CTE 阶段完成后对比 `actual_rows` 与 `estimated_rows`，触发安全边界内的自适应调整（如 Build 侧异常膨胀或极小时动态调整 Probe 策略/Bloom Filter 启用与否/下游并行度）。
    2. **参数敏感多计划缓存（PSP）**：对绑定参数命中高倾斜 MCV 列或范围跨度差异极大的 Prepared Statement，按参数特征桶缓存多套计划，兼顾编译零开销与倾斜查询稳定性。
  - **验收标准**: 构造统计过期/严重倾斜场景，AQE 与 PSP 可避免灾难性 OOM 或全表退化。

---

## 四、阶段依赖关系总览

```mermaid
flowchart TD
    P41a["4.1a OptimizerContext + CostParams + Rewrite Loop (B1/B4-a)"]
    P41b["4.1b LogicalProperties + CTE 统计/约束传播 (B3)"]
    P42a["4.2a 跨边界谓词下推 + EC 区间 + OR/IN 改写"]
    P42b["4.2b 约束语义优化 (Join/Distinct/GroupBy/Check 消除)"]
    P43a["4.3a 多列相关性统计 (Extended Stats)"]
    P43b["4.3b FK-PK 基数 + 行宽/Spill/DOP 代价模型 (B4-b)"]
    P44a["4.4a 物理优化抽离 + StreamAgg + Index MIN/MAX (B2-a)"]
    P44b["4.4b DPhyp 超图 Join 重排 + Property-Aware DP (B2-b)"]
    P45a["4.5a Eager Agg + Partitioned TopN + 多索引 + CTE 代价化"]
    P45b["4.5b 轻量 AQE + 参数敏感多计划缓存 PSP (B4-c)"]

    P41a --> P41b
    P41a --> P42a
    P41b --> P42b
    P41b --> P43b
    P43a --> P43b
    P41a --> P44a
    P41b --> P44a
    P43b --> P44b
    P44a --> P44b
    P44b --> P45a
    P43b --> P45b
    P44b --> P45b
```

---

## 五、迭代进度记账表

| 阶段 | 名称 | 对应瓶颈 | 状态 | Spec / Plan 文档 | 备注 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **4.1a** | `OptimizerContext`、`CostParameters` 与迭代式 Rewrite Group | B1, B4-a | `[x]` 已完成 | [Spec](2026-12-03-p4-1a-optimizer-context-and-rewrite-loop-design.md) / [Plan](../plans/2026-12-03-p4-1a-optimizer-context-and-rewrite-loop.md) | 已完成全量实现、独立 `pro` 审查与回归验证（`a3f95c9`..`d3670c6`） |
| **4.1b** | `LogicalProperties` 派生与 CTE 统计/约束传播 | B3 | `[ ]` 待启动 | — | 解决去关联 CTE 统计失明 |
| **4.2a** | 跨边界谓词下推、EC 区间传播与 `OR`/`IN` 改写 | — | `[ ]` 待启动 | — | 可与 4.1b/4.3a 穿插 |
| **4.2b** | 约束驱动语义优化（Join / Distinct / GroupBy / Check 消除） | — | `[ ]` 待启动 | — | 依赖 4.1b `unique_keys`/`FD` |
| **4.3a** | 多列相关性统计（Extended Statistics） | — | `[ ]` 待启动 | — | 相对独立，可随时并行 |
| **4.3b** | FK-PK 基数与行宽 / Spill / DOP 感知代价模型 | B4-b | `[ ]` 待启动 | — | 为 4.4b 提供精准代价基准 |
| **4.4a** | 物理优化阶段抽离 + `StreamAgg` + `Index MIN/MAX` | B2-a | `[ ]` 待启动 | — | 给 `physical_planner.cpp` 减负 |
| **4.4b** | DPhyp 超图 Join 重排 + Property-Aware DP | B2-b | `[ ]` 待启动 | — | Optimizer v2 核心里程碑 |
| **4.5a** | Eager Agg + Partitioned Top-N + 代价化 CTE + 多索引路径 | — | `[ ]` 待启动 | — | 高阶 OLAP 补齐 |
| **4.5b** | 轻量 AQE（阶段边界纠偏）+ 参数敏感多计划缓存 PSP | B4-c | `[ ]` 待启动 | — | 运行时与计划稳定性闭环 |
