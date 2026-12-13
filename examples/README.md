# RockSQL Hands-On Examples

一套**渐进式、开箱即用、可重复执行**的 SQL & 并发体验集：从 5 秒入门 CRUD 到双引擎 HTAP、CBO 优化器、复杂分析、现代类型、事务 DDL、引擎内省和双连接并发（真 `SERIALIZABLE` SSI + `SKIP LOCKED`）。

---

## 1. 30 秒启动并运行

先构建并启动 `rocksql-server`（如果尚未构建）：

```bash
cmake --preset default
cmake --build build --target rocksql-server -j

./build/rocksql-server --host 127.0.0.1 --port 7654 --data-dir /tmp/rocksql_examples_data
```

然后另开一个终端，用 `psql` 运行任意示例（每个 `.sql` 脚本开头都会自动清理旧表，可反复执行）：

```bash
# 方式 A：通过 TCP 连接
psql -h 127.0.0.1 -p 7654 -U postgres -f examples/00_quickstart_crud.sql

# 方式 B：通过本地 Unix Socket 连接（默认 /tmp/.s.PGSQL.7654，更低延迟）
psql -p 7654 -U postgres -f examples/00_quickstart_crud.sql
```

双连接并发演示（纯 Python 3 标准库，**无需安装 `psycopg`**）：

```bash
python3 examples/08_concurrency_ssi_and_skip_locked.py --host 127.0.0.1 --port 7654
```

---

## 2. 示例导航（由浅入深）

| 序号 | 文件 | 难度 | 你将体验到 |
|---|---|---|---|
| `00` | [`00_quickstart_crud.sql`](00_quickstart_crud.sql) | 入门 | 最简建表、`INSERT` / `SELECT` / `UPDATE ... RETURNING` / `DELETE`、事务 `ROLLBACK` 与 `SAVEPOINT` |
| `01` | [`01_joins_indexes_and_explain.sql`](01_joins_indexes_and_explain.sql) | 入门 | 用户+订单两表关联：建组合二级索引前后 `EXPLAIN ANALYZE` 对比（全表扫描 → 索引/覆盖索引 + 免排序 `LIMIT`） |
| `02` | [`02_htap_row_vs_columnar.sql`](02_htap_row_vs_columnar.sql) | 核心 | **双引擎 HTAP**：10 万行同表同时承接 OLTP 点查与 PAX 列存聚合，现场对比 `enable_columnar_scan = on/off` 与压缩率 |
| `03` | [`03_optimizer_cbo_magic.sql`](03_optimizer_cbo_magic.sql) | 核心 | **优化器黑科技**：星型连接 Runtime Filter、关联子查询自动去相关、`LATERAL` / ASOF 就近时间匹配、`PartitionedTopN`、`Index-Only MIN/MAX` |
| `04` | [`04_analytics_window_recursive.sql`](04_analytics_window_recursive.sql) | 核心 | **复杂分析 SQL**：`WITH RECURSIVE` 组织树、`GROUPING SETS / ROLLUP` + `FILTER (WHERE ...)`、滑动窗口移动平均与累计占比 |
| `05` | [`05_modern_types_jsonb_array_struct.sql`](05_modern_types_jsonb_array_struct.sql) | 进阶 | **现代 PostgreSQL 类型**：二进制 `JSONB` 路径与包含查询、`ARRAY`、`CREATE TYPE` 复合类型 `STRUCT`、`NUMERIC` 与时区转换 |
| `06` | [`06_transactional_ddl_and_schema_evolution.sql`](06_transactional_ddl_and_schema_evolution.sql) | 进阶 | **事务 DDL 与 O(1) 模式演进**：事务内 `CREATE/ALTER TABLE` 原子回滚、不重写历史行的秒级加减列、在线开启列存副本 |
| `07` | [`07_observability_pg_catalog.sql`](07_observability_pg_catalog.sql) | 进阶 | **引擎实时内省**：直查 `pg_catalog.rocksql_*` 实时查看内存池、RocksDB 缓存、落盘统计、MLFQ 调度器与列存副本状态 |
| `08` | [`08_concurrency_ssi_and_skip_locked.py`](08_concurrency_ssi_and_skip_locked.py) | 并发 | **双连接实机并发**：真 `SERIALIZABLE` SSI 写偏斜检测（`40001`） + `FOR UPDATE SKIP LOCKED` 无阻塞任务队列 |
