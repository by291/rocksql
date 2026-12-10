# SQL Dialect, Data Types & Wire Protocol Reference

RockSQL uses PostgreSQL 16's C SQL parser (`libpg-query`) and speaks the PostgreSQL v3 wire protocol (`server_version = 16.0 (RockSQL)`), providing broad compatibility with `psql`, `psycopg` (psycopg3), and standard PostgreSQL tooling.

---

## 1. Supported Data Types (All 15 Types)

All 15 types are supported end-to-end across RocksDB row storage, secondary indexes, native PAX columnar replicas, vectorized execution, spilling, and PostgreSQL v3 wire serialization:

| Category | SQL Type(s) | Internal `TypeId` | PG `pg_type.oid` | Physical Representation & Notes |
| :--- | :--- | :--- | :--- | :--- |
| Boolean | `BOOLEAN`, `BOOL` | `BOOLEAN` | `16` | 1-byte boolean |
| Integer | `INT4`, `INT`, `INTEGER`, `SMALLINT` | `INT4` | `23` | Signed 32-bit integer |
| Big Integer | `INT8`, `BIGINT` | `INT8` | `20` | Signed 64-bit integer |
| Floating Point | `FLOAT8`, `DOUBLE PRECISION`, `REAL` | `FLOAT8` | `701` | IEEE-754 64-bit double (bit-exact `-0.0` preserved in PAX dict) |
| Fixed-Point | `NUMERIC(p, s)`, `DECIMAL(p, s)` | `NUMERIC` | `1700` | Signed 128-bit (`Int128`), `1 <= p <= 38`, `0 <= s <= p`; bare `NUMERIC` defaults to `(18, 6)` |
| Text | `TEXT`, `VARCHAR(n)`, `CHAR(n)` | `TEXT` | `25` | UTF-8 variable-length string (`StringHeap`) |
| Binary | `BYTEA` | `BYTEA` | `17` | Arbitrary byte array (`\x...` hex wire format) |
| Date | `DATE` | `DATE` | `1082` | 32-bit days since `2000-01-01` |
| Timestamp | `TIMESTAMP [WITHOUT TIME ZONE]` | `TIMESTAMP` | `1114` | 64-bit microseconds since `2000-01-01 00:00:00` |
| Timestamp TZ | `TIMESTAMPTZ`, `TIMESTAMP WITH TIME ZONE` | `TIMESTAMPTZ` | `1184` | 64-bit UTC microseconds; formatted/cast using session `timezone` |
| Interval | `INTERVAL` | `INTERVAL` | `1186` | 16-byte `{months: i32, days: i32, usecs: i64}`; compared via 128-bit total microseconds (`1 day = 24h`, `1 mon = 30d`) |
| UUID | `UUID` | `UUID` | `2950` | 16-byte big-endian RFC 4122 |
| JSONB | `JSONB` | `JSONB` | `3802` | Compact binary JSON parsed via `simdjson` |
| Array | `T[]` (recursive, up to depth 16) | `ARRAY` | `_bool` (`1000`), `_int4` (`1007`), `_text` (`1009`), etc. | First-class recursive `ARRAY<T>` (`ARRAY[...]`, indexing, slicing, `UNNEST`, `@>`, `<@`, `&&`, `||`) |
| Composite | `CREATE TYPE ... AS (...)` / `ROW(...)` | `STRUCT` | Named type OID or `2249` (`record`) | Named catalog composite types & anonymous `RECORD` structs with field projection `(col).field` |

### Implicit Coercion Lattices
- Numeric lattice: `INT4 -> INT8 -> NUMERIC(p, s) -> FLOAT8`
- Temporal lattice: `DATE -> TIMESTAMP -> TIMESTAMPTZ`
- Composite unification: Recursive `ARRAY<CommonSuperType(A, B)>` and arity-matched `STRUCT` unification.

---

## 2. Data Definition Language (DDL)

DDL in RockSQL is **fully transactional** (supports `BEGIN ... CREATE/ALTER/DROP ... ROLLBACK` and `SAVEPOINT`s), except for online non-blocking `ALTER TABLE ... SET/RESET (columnar_replica ...)`, which runs outside explicit transaction blocks (`SQLSTATE 25001`).

### Tables, Constraints & Columnar Options
- `CREATE TABLE [IF NOT EXISTS] [schema.]name (...) [WITH (columnar_replica = on|off, columnar_compression = 'zstd'|'lz4'|'none', columnar_row_group_rows = N)]`
- `CREATE TABLE [IF NOT EXISTS] name AS SELECT ...` (CTAS)
- Constraints: `PRIMARY KEY`, `UNIQUE [NULLS [NOT] DISTINCT]`, `NOT NULL`, `CHECK (...)`, `DEFAULT <expr>`, `SERIAL` / `BIGSERIAL`, `FOREIGN KEY (...) REFERENCES parent(...) [ON DELETE/UPDATE NO ACTION | RESTRICT | CASCADE | SET NULL | SET DEFAULT]`
- `ALTER TABLE`:
  - `ADD COLUMN` / `DROP COLUMN` (O(1) metadata-only schema evolution in both RowStore and Columnar replicas)
  - `RENAME TO` / `RENAME COLUMN`
  - `ALTER COLUMN ... SET DEFAULT / DROP DEFAULT / SET NOT NULL / DROP NOT NULL / TYPE <type> [USING <expr>]`
  - `ADD CONSTRAINT` / `DROP CONSTRAINT` (PK, UNIQUE, CHECK, FK)
  - `SET (columnar_replica = ..., columnar_compression = ..., columnar_row_group_rows = ...)` / `RESET (...)`
- `DROP TABLE [IF EXISTS] name [CASCADE | RESTRICT]`
- `TRUNCATE [TABLE] name [RESTART IDENTITY | CONTINUE IDENTITY] [CASCADE | RESTRICT]` (O(1) `storage_id` swap + deferred drop)

### Indexes, Schemas, Views, Sequences, Types & Statistics
- `CREATE [UNIQUE] INDEX [IF NOT EXISTS] idx ON tbl (col [ASC|DESC] [NULLS FIRST|LAST], ...) [INCLUDE (...)] [WHERE predicate]`
- `DROP INDEX [IF EXISTS] idx`
- `CREATE SCHEMA [IF NOT EXISTS] s` / `DROP SCHEMA [IF EXISTS] s [CASCADE | RESTRICT]`
- `CREATE [OR REPLACE] VIEW v AS SELECT ...` / `DROP VIEW [IF EXISTS] v`
- `CREATE SEQUENCE [IF NOT EXISTS] seq [INCREMENT BY] [MINVALUE] [MAXVALUE] [START WITH] [CACHE] [CYCLE]` / `ALTER SEQUENCE` / `DROP SEQUENCE`
- `CREATE TYPE name AS (field1 type1, ...)` / `DROP TYPE [IF EXISTS] name`
- `CREATE STATISTICS [IF NOT EXISTS] name [(ndistinct, dependencies, mcv)] ON col1, col2, ... FROM tbl` / `DROP STATISTICS`
- `ANALYZE [tbl]` / `VACUUM [tbl]`

---

## 3. Data Manipulation (DML) & Row Locking

- `INSERT INTO tbl [(cols)] VALUES (...), ... | SELECT ...`
  - `ON CONFLICT [(target)] DO NOTHING | DO UPDATE SET ... [WHERE ...]` (`EXCLUDED.*` references supported)
  - `RETURNING ...`
- `UPDATE tbl SET col = expr, ... [FROM ...] [WHERE ...] [RETURNING ...]`
- `DELETE FROM tbl [USING ...] [WHERE ...] [RETURNING ...]`
- Pessimistic row locking on `SELECT`:
  - `FOR UPDATE [NOWAIT | SKIP LOCKED]`
  - `FOR SHARE [NOWAIT | SKIP LOCKED]`

---

## 4. Queries, Analytical SQL & Built-In Functions

### Relational & Analytical Constructs
- **Joins**: `INNER`, `LEFT`, `RIGHT`, `FULL OUTER`, `CROSS`, `NATURAL`, `USING (...)`, `LATERAL`, inequality/range joins (`RangeJoin`), and nearest-match `ASOF` join patterns
- **Subqueries**: Correlated & uncorrelated `EXISTS`, `IN`, `NOT IN`, `= ANY`, `= ALL`, scalar subqueries (unnested via Neumann-Kemper decorrelation)
- **CTEs**: `WITH [RECURSIVE] cte [(cols)] AS [[NOT] MATERIALIZED] (...)` with cost-based inlining vs. materialization and multi-reference DAG execution
- **Aggregation**: `GROUP BY`, `HAVING`, `GROUPING SETS`, `ROLLUP`, `CUBE`, `GROUPING(...)`, `COUNT(DISTINCT ...)`, `AGG(...) FILTER (WHERE ...)`, `STRING_AGG`, `ARRAY_AGG`, `BOOL_AND`/`BOOL_OR`, `STDDEV`/`VARIANCE`
- **Window Functions**: `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`, `LAG`, `LEAD`, `FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE`, and all aggregate functions over `OVER (PARTITION BY ... ORDER BY ... [ROWS|RANGE|GROUPS BETWEEN ... AND ... [EXCLUDE ...]])`
- **Set Operations**: `UNION [ALL]`, `INTERSECT [ALL]`, `EXCEPT [ALL]`
- **Sorting & Pagination**: `ORDER BY ... [ASC|DESC] [NULLS FIRST|LAST]`, `LIMIT`, `OFFSET`, `FETCH FIRST N ROWS ONLY`, `DISTINCT`, `DISTINCT ON (...)`

### Built-In Function Categories
- **String & Regex**: `length`, `octet_length`, `lower`, `upper`, `btrim`/`ltrim`/`rtrim`, `substring`/`substr`, `left`, `right`, `replace`, `split_part`, `concat`, `concat_ws`, `position`/`strpos`, `reverse`, `repeat`, `lpad`/`rpad`, `LIKE`/`ILIKE`, `SIMILAR TO`, `~`/`~*`, `regexp_replace`, `regexp_match`, `regexp_substr` (via `RE2`)
- **Math**: `abs`, `ceil`/`ceiling`, `floor`, `round`, `trunc`, `mod`, `power`/`pow`, `sqrt`, `ln`, `log`, `exp`, `sign`, `greatest`, `least`, `random`, trigonometric functions
- **Date/Time**: `now`, `current_date`, `current_timestamp`, `date_trunc`, `date_part`, `extract`, `age`, `make_date`, `make_timestamp`, `make_interval`, `to_timestamp`, `AT TIME ZONE`
- **JSONB**: `->`, `->>`, `#>`, `#>>`, `@>`, `<@`, `?`, `?|`, `?&`, `||`, `-`, `jsonb_build_object`, `jsonb_build_array`, `jsonb_typeof`, `jsonb_array_length`, `jsonb_object_keys`, `jsonb_each`, `jsonb_each_text`, `jsonb_array_elements`, `jsonb_array_elements_text`, `jsonb_pretty`, `jsonb_strip_nulls`, `jsonb_set`
- **Array & Table Functions**: `array_length`, `cardinality`, `array_dims`, `array_upper`, `array_lower`, `array_append`, `array_prepend`, `array_cat`, `array_position`, `array_remove`, `array_replace`, `array_to_string`, `string_to_array`, `unnest`, `generate_series`
- **Sequences & System**: `nextval`, `currval`, `setval`, `lastval`, `version`, `current_schema`, `current_schemas`, `pg_backend_pid`, `pg_cancel_backend`, `pg_terminate_backend`, `pg_sleep`, `pg_get_viewdef`, `pg_get_indexdef`, `pg_get_constraintdef`, `pg_get_expr`, `format_type`, `obj_description`

---

## 5. `EXPLAIN` & `EXPLAIN (ANALYZE, BUFFERS)`

RockSQL supports `EXPLAIN`, `EXPLAIN ANALYZE`, and `EXPLAIN (ANALYZE, BUFFERS)` with detailed execution telemetry:

```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT tenant_id, SUM(amount)
FROM events
WHERE tenant_id = 42 AND amount > 100
GROUP BY tenant_id;
```

- **Storage scan annotation**: Clearly distinguishes `SeqScan on events` (RowStore) vs. `ColumnarScan on events` (PAX Columnar Replica), including pushed predicates, Runtime Filters, RowGroups scanned vs. pruned by ZoneMaps, Mini-Blocks decoded, DeltaStore rows merged, and bytes read.
- **AQE & Spill annotations**: Reports `AQE: empty-build-skip`, `AQE: dop-adjusted`, `AQE: inlj-to-hash`, peak memory usage, and spilled bytes/runs per operator.
- **Buffer & RocksDB telemetry**: Under `BUFFERS`, prints shared block cache hits/misses, bytes read, and RocksDB iterator/MultiGet counts.

---

## 6. PostgreSQL v3 Wire Protocol & Client Compatibility

`PgServer` (`src/server/wire/`) implements PostgreSQL v3 over async Asio TCP coroutines:

- **Supported Wire Features**:
  - Startup handshake, SSL negotiation (`SSLRequest` -> `'N'` cleartext decline), `ParameterStatus` updates, `BackendKeyData`, `CancelRequest` (out-of-band query cancellation)
  - **Simple Query** (`Q`): multi-statement scripts, empty queries, transactions
  - **Extended Query** (`Parse`, `Bind`, `Describe`, `Execute`, `Close`, `Sync`, `Flush`): prepared statements, parameter binding, pipelined requests, and streaming cursors with `max_rows` (`PortalSuspended` + wire write backpressure)
  - Accurate PostgreSQL `SQLSTATE` error codes (`22xxx`, `23505`, `23503`, `25001`, `40001`, `40P01`, `42xxx`, `53100`, `53400`, `55P03`, `57014`, `57P01`, etc.)
- **Client Compatibility Notes**:
  - **`psql`**: Works out of the box, including meta-commands (`\dt`, `\d <table>`, `\di`, `\dv`, `\ds`, `\dn`, `\df`, `\bind`).
  - **`psycopg` (psycopg3)**: RockSQL currently implements PostgreSQL v3 **text wire format (`format = 0`)**. Because `psycopg3`'s default `%s` (`PyFormat.AUTO`) sends binary format for `int`/`bool`/`float` parameters (rejected with `0A000`), use `%t` (`PyFormat.TEXT`) for parameterized queries:
    ```python
    cur.execute("SELECT * FROM users WHERE id = %t", (42,))
    ```
