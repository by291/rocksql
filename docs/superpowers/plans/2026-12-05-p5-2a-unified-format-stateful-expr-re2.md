# Phase 5.2a: `UnifiedVectorFormat`, Stateful `ExpressionExecutor` / `ExpressionState` & Compiled `LIKE` / Google `RE2` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` (native inline execution) or `superpowers:subagent-driven-development` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Strictly preserve RockSQL code style conventions throughout: **clean logical blank lines** separating phases/guards and **detailed comments** explaining invariants, lifetimes, CoW/aliasing rules, and edge cases.

**Goal:** Eliminate per-row layout/`std::variant` dispatch, per-chunk expression scratch allocations, and slow per-row `std::regex` recompilation by introducing `UnifiedVectorFormat` + `Vector::ReleaseSharedRef()`, Google `RE2` + `CompiledLikePattern`, an instantiable stateful `ExpressionExecutor` / `ExpressionState` tree, and full hot-path operator migration (including parallel worker-local states).

**Architecture:** `Vector::ToUnifiedFormat()` unifies `FLAT`/`CONSTANT`/`DICTIONARY` behind zero-branch static selection tables (`<= 1024` rows) and a single `std::visit` pointer unpack; `Vector::ReleaseSharedRef()` prevents persistent executors and operator scratch vectors from pinning upstream `VectorBuffer`s across chunks; `CompiledLikePattern` + pimpl-encapsulated `CompiledPosixRegex` (Google `RE2` with strict PostgreSQL POSIX ERE flags) replace all 3 `std::regex` sites in `src/`; `ExpressionExecutor` owns a mirroring `ExpressionState` tree with pre-allocated reusable buffers, RAII cleanup guards, and lazy NULL-safe 1-slot pattern caches; all 14 hot-path execution operators own worker-local `ExpressionExecutor` instances declared strictly after the `BoundExpr`s they reference.

**Tech Stack:** C++20, Google `RE2` (`re2::re2` via `vcpkg`), CMake/Ninja (`-Wall -Wextra -Wpedantic`), GoogleTest, Python `psycopg` + `pytest`.

**Design Spec:** `docs/superpowers/specs/2026-12-05-p5-2a-unified-format-stateful-expr-re2-design.md`

---

### Task 1: `UnifiedVectorFormat`, `Vector::ToUnifiedFormat()` & `Vector::ReleaseSharedRef()`

**Files:**
- Modify: `src/execution/vector.hpp`
- Modify: `src/execution/vector.cpp`
- Modify: `CMakeLists.txt` (register `tests/unit/phase5_2a_expr_state_test.cpp`)
- Create: `tests/unit/phase5_2a_expr_state_test.cpp`

**Interfaces:**
- Produces:
  - `struct UnifiedVectorFormat` (`sel`, `data`, `validity`, `type`, `vector_type`, `all_valid`, `owned_sel`, `get_index`, `IsValid`, `GetData<T>`)
  - `Vector::ToUnifiedFormat(size_t count, UnifiedVectorFormat* out) const`
  - `Vector::ReleaseSharedRef() noexcept` (and `buffer_ == nullptr`-safe `capacity()`, `Reset()`, `SetConstant()`, `Reference()`, `HasSharedBuffer()`)

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_2a_expr_state_test.cpp` and register in `CMakeLists.txt`**

Add `Phase52aTest.UnifiedVectorFormatAllLayoutsOversizedAndReleaseSharedRef`:
1. `FLAT` (`all_valid == true` and with NULLs), `CONSTANT` (non-NULL, NULL, 0-capacity), `DICTIONARY` (sliced & 0-row empty), `SQL_NULL`, `ARRAY`/`STRUCT`, and detached (`buffer_ == nullptr`) `Vector`s.
2. Oversized chunks (`count = 1500 > kStandardVectorSize`) alternating `CONSTANT` -> `FLAT` into the same `UnifiedVectorFormat` instance (verifying `owned_sel` is overwritten with `0..1499`, never stale zeros).
3. `ReleaseSharedRef()`: verify a privately owned `Vector` (`use_count == 1`) retains its buffer pointer across `ReleaseSharedRef()`, whereas a `Reference()`-aliased `Vector` drops its shared ref so the upstream `Vector::Reset()` reuses its backing buffer in place without CoW reallocation!

- [ ] **Step 2: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (`UnifiedVectorFormat`, `ToUnifiedFormat`, `ReleaseSharedRef` not defined).

- [ ] **Step 3: Implement `UnifiedVectorFormat`, `ToUnifiedFormat()`, and `ReleaseSharedRef()` in `src/execution/vector.{hpp,cpp}`**

Include clean logical blank lines and detailed lifetime/CoW/null-buffer comments. Verify `Vector::capacity()`, `Reset()`, `Reset(size_t)`, `SetConstant()`, `Reference()`, `DetachForWrite()`, and `HasSharedBuffer()` all tolerate `buffer_ == nullptr` cleanly.

- [ ] **Step 4: Build & verify vector tests pass**

Run: `cmake --build build --target rocksql_unit_tests -j 4 && ctest --test-dir build -R "Phase52a|VectorExec|CompositeTypeCodec" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all tests green).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/execution/vector.hpp src/execution/vector.cpp tests/unit/phase5_2a_expr_state_test.cpp
git commit -m "feat(exec): add UnifiedVectorFormat and Vector::ReleaseSharedRef"
```

---

### Task 2: Google `RE2` Integration, `CompiledLikePattern` & `CompiledPosixRegex` (Replace All `std::regex`)

**Files:**
- Modify: `vcpkg.json` (add `"re2"`)
- Modify: `CMakeLists.txt` (`find_package(re2 CONFIG REQUIRED)` + link `re2::re2` into `rocksql_core`)
- Modify: `src/common/text_utils.hpp` (`CompiledLikePattern`, `CompiledPosixRegex`)
- Modify: `src/common/text_utils.cpp` (implement `CompiledLikePattern`, pimpl `CompiledPosixRegex` backed by `re2::RE2`, replace `EvalPosixRegex`, remove `<regex>`)
- Modify: `src/function/string_functions.cpp` (replace `std::regex` in `EvalSubstr` and `EvalRegexpReplace` with lazy batch-constant `CompiledPosixRegex`, remove `<regex>`)
- Modify: `tests/unit/phase5_2a_expr_state_test.cpp`

**Interfaces:**
- Produces:
  - `text_utils::CompiledLikePattern` (`MATCH_ALL`, `EXACT`, `PREFIX`, `SUFFIX`, `SUBSTRING`, `GENERAL`)
  - `text_utils::CompiledPosixRegex` (`Compile`, `PartialMatch`, `ExtractSubstring`, `Replace`, `valid`)
  - Zero `#include <regex>` in `src/`

- [ ] **Step 1: Add `"re2"` to `vcpkg.json` and wire `re2::re2` in `CMakeLists.txt`**

- [ ] **Step 2: Write failing unit tests in `tests/unit/phase5_2a_expr_state_test.cpp`**

Add:
1. `Phase52aTest.CompiledLikePatternAllKindsUtf8EscapesMalformedAndBinaryNull`:
   - Tests all 6 kinds (`MATCH_ALL`, `EXACT`, `PREFIX`, `SUFFIX`, `SUBSTRING`, `GENERAL`) for both `LIKE` and `ILIKE`.
   - Verifies trailing unescaped `\`, `\%`/`\_`/`\\`, UTF-8 multi-byte `_`, malformed/backslash-split UTF-8 `"\xC3\\\xA9%"`, embedded `\0` bytes, and 100% parity against `text_utils::MatchLike` across a comprehensive corpus.
2. `Phase52aTest.CompiledPosixRegexRe2SemanticsSubstringReplaceAndReDoS`:
   - Verifies `~`/`!~`/`~*`/`!~*`, single-line anchors (`'a\nb' ~ '^b'` == false), `.` matching `\n` (`'a\nb' ~ 'a.b'` == true), POSIX leftmost-longest (`ExtractSubstring("ab")` on `"a|ab"` == `"ab"`), unmatched optional group -> `std::nullopt`, zero-length match -> `""` (not `std::nullopt`), `Replace` (`\&`, `\1..\9`, `\0` -> `'0'`, out-of-range `\9` -> `""`, `\\`, trailing `\`, global vs single), invalid syntax -> `2201B`, embedded `\0`, and ReDoS pattern `(a+)+b` against 100-char string completing in `< 50ms`.

- [ ] **Step 3: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: vcpkg installs `re2` cleanly and compilation fails ONLY on undefined `CompiledLikePattern` / `CompiledPosixRegex`.

- [ ] **Step 4: Implement `CompiledLikePattern`, `CompiledPosixRegex`, and replace all 3 `std::regex` call sites**

1. Implement `CompiledLikePattern` in `src/common/text_utils.{hpp,cpp}` checking raw UTF-8 tokens before unescaping, trailing `\`, binary `\0`, and ASCII-only `ILIKE` folding.
2. Implement pimpl `CompiledPosixRegex` in `src/common/text_utils.{hpp,cpp}` using `re2::RE2::Options` (`posix_syntax=true`, `longest_match=true`, `one_line=true`, `dot_nl=true`, `case_sensitive=!icase`, `log_errors=false`) and explicit `(sv.data(), sv.size())` `absl::string_view` spans; rewrite `EvalPosixRegex` to use it and drop `<regex>`.
3. Upgrade `EvalSubstr` (2-arg regex overload) and `EvalRegexpReplace` in `src/function/string_functions.cpp` to batch-level loops compiling `CompiledPosixRegex` (and validating flags) **lazily on the first row where all arguments are non-NULL** when pattern/flags are `CONSTANT`, preserving `all_const -> SetConstant()` folding, and drop `<regex>`.

- [ ] **Step 5: Build & verify regex, string, array, pg_catalog, and SLT suites pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests sqllogictest_suite -j 4 && ctest --test-dir build -R "Phase52a|MultiRange|ExtendedTypes|PgCatalog|ArrayStruct|pg_catalog" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all tests green). Also verify `grep -rn "#include <regex>" src/` returns 0 matches.

- [ ] **Step 6: Commit**

```bash
git add vcpkg.json CMakeLists.txt src/common/text_utils.hpp src/common/text_utils.cpp src/function/string_functions.cpp tests/unit/phase5_2a_expr_state_test.cpp
git commit -m "feat(text): replace std::regex with Google RE2 and add CompiledLikePattern"
```

---

### Task 3: Stateful `ExpressionExecutor` & `ExpressionState` Tree

**Files:**
- Modify: `src/execution/expression_executor.hpp`
- Modify: `src/execution/expression_executor.cpp`
- Modify: `src/execution/expr/expr_internal.hpp`
- Modify: `src/execution/expr/subquery_executor.cpp`
- Modify: `tests/unit/phase5_2a_expr_state_test.cpp`

**Interfaces:**
- Consumes: `UnifiedVectorFormat`, `Vector::ReleaseSharedRef()`, `CompiledLikePattern`, `CompiledPosixRegex`
- Produces:
  - Instantiable `ExpressionExecutor` (`AddExpression`, `ClearExpressions`, `SetContext`, `Evaluate`, `EvaluateExpression`, `Select`) + backward-compatible static `Evaluate` / `Select` shims
  - Opaque `ExpressionState` tree with reusable child/control-flow/selection buffers, RAII `ReleaseSharedRef()` & `DataChunk::Clear()` guards, `SUBQUERY` `test_expr` state support, and lazy NULL-safe 1-slot `LIKE`/`RE2` pattern caching

- [ ] **Step 1: Write failing unit tests in `tests/unit/phase5_2a_expr_state_test.cpp`**

Add `Phase52aTest.StatefulExpressionExecutorReusePatternCacheNullSafetyAndNoPinning`:
1. Multi-chunk reuse across `UNARY`, `BINARY`, `BOOL` (`AND`/`OR`/`NOT` short-circuit with `1/0`), `NULL_TEST`, `CAST`, `CASE` (short-circuit), `COALESCE` (short-circuit), `SCALAR_FUNC` (`VOLATILE` non-collapse), and `Select()`.
2. `LIKE`/`ILIKE`/RE2 pattern cache: constant patterns, dynamic `$1` parameter changes across executions, NULL-safe lazy regex compilation (`NULL ~ '[bad'` yields NULL without error; non-NULL row raises `2201B` without poisoning cache).
3. Zero upstream `VectorBuffer` pinning: verify `chunk.data(c).HasSharedBuffer() == false` immediately after `EvaluateExpression` / `Select` on `COLUMN_REF`, identity `CAST`, `BOOL` `AND`/`OR`, `CASE`, `COALESCE`, and `SCALAR_FUNC`!
4. Precondition error checks (`Select` with `expression_count() != 1`, out-of-bounds `expr_idx`, null child inside `BoundExpr`).

- [ ] **Step 2: Run build to verify RED failure**

Run: `cmake --build build --target rocksql_unit_tests -j 4`
Expected: FAIL (instantiable `ExpressionExecutor` constructor / `AddExpression` / instance `EvaluateExpression` / `Select` not defined).

- [ ] **Step 3: Implement stateful `ExpressionExecutor` & `ExpressionState` tree**

1. Add optional pre-evaluated `const Vector* pre_eval_test_vec = nullptr` parameter to `expr_detail::EvalSubquery` (`expr_internal.hpp`, `subquery_executor.cpp`).
2. Define `ExpressionState` and stateful `ExpressionExecutor` in `expression_executor.{hpp,cpp}`:
   - Null-safe `InitState()` for all `BoundExprKind`s (leaf `child_vecs` capacity 0; computed `child_vecs` capacity `kStandardVectorSize`; `SUBQUERY` `test_expr` child slot).
   - RAII guards releasing `child_vecs` / `select_pred_vec` shared refs (`ReleaseSharedRef()`) and clearing `working_chunk` / `match_chunk` (`DataChunk::Clear()`) on every exit path.
   - `UnifiedVectorFormat` unpacking in `Select()`, `EvalNullTest()`, `EvalBool()`, and `LIKE`/`ILIKE`/`REGEX_*` binary paths.
   - Lazy NULL-safe 1-slot `CompiledLikePattern` and `CompiledPosixRegex` caching on `ExpressionState`.
   - Backward-compatible static `Evaluate` / `Select` delegating to stack-local `ExpressionExecutor`.

- [ ] **Step 4: Build & verify expression & subquery tests pass**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase52a|VectorExec|ExprBounds|ParamsBinding|Subquery|ExtendedTypes|EmbeddedCore" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all tests green).

- [ ] **Step 5: Commit**

```bash
git add src/execution/expression_executor.hpp src/execution/expression_executor.cpp src/execution/expr/expr_internal.hpp src/execution/expr/subquery_executor.cpp tests/unit/phase5_2a_expr_state_test.cpp
git commit -m "feat(exec): add stateful ExpressionExecutor, ExpressionState & pattern caching"
```

---

### Task 4: Full Hot-Path Operator Migration (Option A — All 14 Operators & Parallel Worker-Local States)

**Files:**
- Modify: `src/execution/operators/scan_operators.hpp`, `filter.cpp`, `projection.cpp`, `seq_scan.cpp`, `multi_index_scan.cpp`
- Modify: `src/execution/operators/join_operators.hpp`, `hash_join.cpp`, `nested_loop_join.cpp`, `index_nested_loop_join.cpp`, `merge_join.cpp`
- Modify: `src/execution/operators/cte_subquery_operators.hpp`, `dependent_join.cpp`
- Modify: `src/execution/operators/hash_agg_distinct_operators.hpp`, `hash_agg.cpp`
- Modify: `src/execution/operators/stream_agg_distinct_operators.hpp`, `stream_agg.cpp`
- Modify: `src/execution/operators/sort_topn_operators.hpp`, `sort.cpp`, `topn.cpp`, `partitioned_topn.cpp`
- Modify: `src/execution/operators/window_setop_operators.hpp`, `window.cpp`
- Modify: `tests/unit/phase5_2a_expr_state_test.cpp`

**Interfaces:**
- Consumes: Stateful `ExpressionExecutor`, `Vector::ReleaseSharedRef()`
- Produces: Zero per-chunk `ExpressionState` reconstruction across all 14 streaming & blocking execution operators with strict worker-local parallel isolation and `BoundExpr`-before-`ExpressionExecutor` member destruction order.

- [ ] **Step 1: Add unit test in `tests/unit/phase5_2a_expr_state_test.cpp` verifying parallel worker-local `ExpressionExecutor` isolation**

Add `Phase52aTest.ParallelWorkersIsolatedStatefulExecutorsAndNoPinning`:
- Runs `PhysicalFilter::CloneForWorker()`, `PhysicalProjection::CloneForWorker()`, and `PhysicalSeqScan` fused filter parallel workers concurrently across 4 threads with `LIKE`/`ILIKE`/RE2 predicates over multi-chunk inputs, verifying zero races, zero upstream buffer pinning, and exact parity with sequential execution.

- [ ] **Step 2: Migrate all 14 operators in cohesive groups**

1. **Scan/Filter/Projection group**: `PhysicalFilter`, `PhysicalProjection`, `PhysicalSeqScan` & `SeqScanWorkerSource` (updating `ExecuteTwoStageBatch` & `FinishSingleStageChunk`), `PhysicalMultiIndexScan` (with null `fallback_predicate_` guard).
2. **Join group**: `HashJoinBuildSink`, `HashJoinProbeOp` & `HashJoinProbeLocalState` (lazy-init `residual_exec`/`mark_test_exec` + `SetContext` for `AdaptiveInljProbeOp` & `spilled_probe_local`, plus `PartitionSpilledProbeBatch`), `NestedLoopProbeOp`, `IndexNestedLoopProbeOp` (pre-sized `chunk_range_vecs_` + `range_exec_`, `inner_filter_exec_`, `residual_exec_`), `MergeJoinSource` (post-move `StreamCursor::key_exec` + `ReleaseSharedRef()` before `PullNextChunk`), `DependentJoinOp`.
3. **Agg/Sort/TopN/Window group**: `HashAggSink` (clear `agg_distinct_vecs_` copies + `ReleaseSharedRef()`), `PhysicalStreamAgg` (`gb_vecs_` typed from `group_by_[i]->return_type`), `SortSink` / `TopNSink` / `PartitionedTopNSink` (clear payload refs & `ReleaseSharedRef()` before `TransitionToSpillFallback`, guard `P==0`/`O==0` & null exprs), `PhysicalWindowOperator` (all 4 paths: `Execute`, spilled Pass 1, spilled Pass 2, and loop-hoisted `EvalExprsOverCollection`).

- [ ] **Step 3: Build & verify full operator regression suite passes**

Run: `cmake --build build --target rocksql_unit_tests rocksql_integration_tests -j 4 && ctest --test-dir build -R "Phase52a|Phase51|Phase45|JoinExec|Inlj|MergeJoin|AggSort|AggJoin|AggFilter|SortDistinct|TopN|Window|ParallelRuntimeFilter|StreamingPipeline|StreamingPortal|Decorrelation" -j 4 --output-on-failure`
Expected: PASS (0 warnings, all tests green).

- [ ] **Step 4: Commit**

```bash
git add src/execution/operators/ tests/unit/phase5_2a_expr_state_test.cpp
git commit -m "feat(exec): migrate all hot-path execution operators to stateful ExpressionExecutor"
```

---

### Task 5: Integration Suite, Live Wire E2E, Roadmap Ledger Sync, Independent `pro` Whole-Branch Review & Final Gate

**Files:**
- Modify: `CMakeLists.txt` (register `tests/integration/phase5_2a_integration_test.cpp`)
- Create: `tests/integration/phase5_2a_integration_test.cpp`
- Create: `tests/e2e/test_phase5_2a_expr_engine.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` (mark **5.2a** `[x] Done` with spec/plan links and check off the 3 Phase 5.2a Master Capability Checklist items)

- [ ] **Step 1: Write `tests/integration/phase5_2a_integration_test.cpp` and `tests/e2e/test_phase5_2a_expr_engine.py`**

Cover end-to-end SQL scenarios:
1. All migrated operators (`Filter`, `Projection`, `SeqScan` fused filter, `HashJoin` + residual, `HashAgg` + `FILTER`, `StreamAgg`, `Sort`, `TopN`, `PartitionedTopN`, `Window`, `INLJ`, `NLJ`, `MergeJoin`, `DependentJoin`) exercising `LIKE`/`ILIKE`/RE2 `~`/`!~`/`~*`/`!~*`, `substring(... FROM ...)`, `regexp_replace`, `CASE`/`COALESCE` short-circuiting, NULL-before-regex validation, and zero `MemoryManager` leaks.
2. Prepared statement `$1` pattern re-binding across executions (validating 1-slot pattern cache invalidates cleanly when `$1` changes), sequential vs parallel (`max_parallel_workers_per_gather = 4`), and streaming portals (`ExecutePortal` + early `ClosePortal`).
3. Live wire `psycopg` E2E (`tests/e2e/test_phase5_2a_expr_engine.py`): parameterized `LIKE`/`ILIKE`/RE2 queries, `regexp_replace` & `substring(... FROM ...)`, ReDoS linear-time protection, parallel `DOP=4`, and `cur.stream()`.

- [ ] **Step 2: Update Roadmap Ledger & run Phase 5.2a suites**

Update `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md` to mark **5.2a** `[x] Done` with spec/plan links and check off the 3 Phase 5.2a capability checklist items.

Run: `cmake --build build -j 4 && ctest --test-dir build -R "Phase52a" -j 4 --output-on-failure && ROCKSQL_SERVER_BIN=build/rocksql-server .venv/bin/pytest tests/e2e/test_phase5_2a_expr_engine.py -v`
Expected: PASS (0 warnings).

- [ ] **Step 3: Commit integration/E2E suites & ledger update**

```bash
git add CMakeLists.txt tests/integration/phase5_2a_integration_test.cpp tests/e2e/test_phase5_2a_expr_engine.py docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md
git commit -m "test(exec): add Phase 5.2a integration/E2E suites and mark roadmap 5.2a complete"
```

- [ ] **Step 4: Run independent `pro` whole-branch code review (`<plan-base>..HEAD`) and single TDD hardening pass (if findings exist)**

- Dispatch a fresh `pro` reviewer subagent to audit the entire Phase 5.2a diff against the spec, CoW/buffer-pinning safety, RE2/PostgreSQL semantic parity, parallel worker isolation, error/cancel paths, and repository code style (logical blank lines & detailed comments).
- Fix any valid findings in one hardening commit.

- [ ] **Step 5: Run final full verification gate strictly AFTER the final edit**

- `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
- `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
- `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
