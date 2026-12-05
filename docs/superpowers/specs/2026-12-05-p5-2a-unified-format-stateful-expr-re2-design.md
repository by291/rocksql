# Phase 5.2a Design: `UnifiedVectorFormat`, Stateful `ExpressionExecutor` / `ExpressionState` & Compiled `LIKE` / Google `RE2` Pattern Caching

- **Date**: 2026-12-05
- **Status**: Hardened via Independent Builder Check (Pending User Approval)
- **Parent Roadmap**: [Executor v2 Architecture Evolution & Phased Roadmap](2026-12-05-executor-v2-roadmap-and-refactoring.md) (Phase 5.2a — Bottleneck E1-a)
- **Scope**: Zero-branch `UnifiedVectorFormat` layout abstraction + `Vector::ReleaseSharedRef()`, instantiable stateful `ExpressionExecutor` / `ExpressionState` tree with zero steady-state heap allocations, compiled `LIKE`/`ILIKE` fast-path matcher + Google `RE2` replacing all `std::regex` usages, and full hot-path operator migration (including parallel worker-local states).

---

## 1. Problem Statement & Motivation

Phase 5.1a and 5.1b resolved the major memory-safety, spill-compression, and RocksDB storage-boundary bottlenecks. The next dominant CPU bottleneck (**E1**) sits in expression evaluation:

1. **Per-row layout & `std::variant` dispatch**: `Vector` stores `FLAT`, `CONSTANT`, and `DICTIONARY` layouts inside a `std::variant` `VectorBuffer::PayloadStorage`. Every scalar getter (`GetInt4`, `GetText`, `IsNull`) branches on `VectorType`, inspects `SelectionVector`, and invokes `std::get_if` inside per-row loops, blocking SIMD auto-vectorization (Phase 5.2b) and adding branch mispredictions on every row.
2. **Stateless per-chunk heap allocation**: `ExpressionExecutor` only exposes static `Evaluate(...)` and `Select(...)` methods. On every 1024-row chunk, `EvalUnary`, `EvalBinary`, `EvalBool`, `EvalNullTest`, `EvalCast`, `EvalCase`, `EvalCoalesce`, `SCALAR_FUNC`, and `Select` allocate fresh transient `Vector` / `VectorBuffer` / `SelectionVector` / `DataChunk` objects on the heap and destroy them immediately after the batch.
3. **Slow, uncached `std::regex` & uncompiled `LIKE`/`ILIKE`**: `text_utils::EvalPosixRegex` constructs a fresh `std::regex` on **every single row** (and `std::regex` on libc++/libstdc++ is 10–100x slower than DFA engines with exponential backtracking / ReDoS risks). `LIKE`/`ILIKE` always runs the general two-pointer UTF-8 wildcard loop even for simple `EXACT`, `PREFIX`, `SUFFIX`, `SUBSTRING`, or `MATCH_ALL` patterns.

Phase 5.2a eliminates all three overheads cleanly while preparing the exact `UnifiedVectorFormat` + `ExpressionState` foundation required by Phase 5.2b (SIMD templated kernels, vectorized `CAST`, and fused `Select`).

---

## 2. Architecture Overview

Phase 5.2a is organized into four cohesive pillars:

```mermaid
flowchart LR
    P1["Pillar 1: UnifiedVectorFormat\n& ReleaseSharedRef (vector.hpp/cpp)"]
    P2["Pillar 2: CompiledLikePattern\n& Google RE2 (text_utils, string_functions)"]
    P3["Pillar 3: Stateful ExpressionExecutor\n& ExpressionState Tree"]
    P4["Pillar 4: Full Hot-Path Operator\nMigration (Worker-Local States)"]

    P1 --> P3
    P2 --> P3
    P3 --> P4
```

### Non-Goals (Explicitly Deferred to Phase 5.2b)
- Templated SIMD-friendly arithmetic/comparison tight loops (`vector_kernels.hpp`).
- Vectorized unboxed `CAST` kernels replacing `Value::CastTo`.
- Fused comparison-to-`SelectionVector` short-circuit evaluation in `ExpressionExecutor::Select`.
- Changing `ScalarFunction::eval` callback ABI (`ScalarFuncEvalFn` remains unchanged; `substring` and `regexp_replace` optimize batch-constant regexes internally via lazy `CompiledPosixRegex`).

---

## 3. Pillar 1: `UnifiedVectorFormat` & `Vector::ReleaseSharedRef()` (`src/execution/vector.{hpp,cpp}`)

### 3.1 `UnifiedVectorFormat` Struct Definition
Add `UnifiedVectorFormat` to `src/execution/vector.hpp`:

```cpp
// Zero-branch read-only view unifying `FLAT`, `CONSTANT`, and `DICTIONARY`
// `Vector` layouts for tight expression and operator loops.
//
// Invariants:
//   - `sel` always points to an array of at least `count` physical indices
//     (`kIdentitySel` for `FLAT`, `kZeroSel` for `CONSTANT`, `sel_.indices` for
//     non-empty `DICTIONARY`, or `owned_sel` when `count > kStandardVectorSize`).
//   - `data` points directly to the flat typed payload array inside
//     `VectorBuffer::data` (eliminating per-row `std::get_if`), or `nullptr`
//     for `STRUCT` / `SQL_NULL` / `INVALID` / detached buffers.
//   - `all_valid` is true iff the vector is valid-typed and guarantees no NULL
//     entries across the backing buffer (or row 0 for `CONSTANT`), letting hot
//     loops skip `ValidityMask` bit tests entirely.
struct UnifiedVectorFormat {
  const uint32_t* sel = nullptr;
  const void* data = nullptr;
  const ValidityMask* validity = nullptr;
  LogicalType type{TypeId::INVALID};
  VectorType vector_type = VectorType::FLAT;
  bool all_valid = true;

  // Fallback selection index buffer allocated ONLY when `count >
  // kStandardVectorSize` on a `FLAT`/`CONSTANT` vector. Normal `<= 1024`-row
  // batches incur zero allocations.
  std::vector<uint32_t> owned_sel;

  [[nodiscard]] uint32_t get_index(size_t i) const noexcept {
    return sel[i];
  }

  [[nodiscard]] bool IsValid(size_t phys_idx) const noexcept {
    if (type.id == TypeId::SQL_NULL || type.id == TypeId::INVALID ||
        validity == nullptr) {
      return false;
    }
    return all_valid || validity->RowIsValid(phys_idx);
  }

  template <typename T>
  [[nodiscard]] const T* GetData() const noexcept {
    return static_cast<const T*>(data);
  }
};
```

### 3.2 `Vector::ToUnifiedFormat(size_t count, UnifiedVectorFormat* out) const`
- Process-wide immutable static selection tables in `src/execution/vector.cpp`:
  - `kIdentitySel[kStandardVectorSize]` = `{0, 1, 2, ..., 1023}`
  - `kZeroSel[kStandardVectorSize]` = `{0, 0, 0, ..., 0}`
- Hardened implementation guards:
  1. **Null-buffer / detached guard**: If `buffer_ == nullptr`, populate `out->type = LogicalType{TypeId::INVALID}`, `out->vector_type = VectorType::FLAT`, `out->data = nullptr`, `out->validity = nullptr`, `out->all_valid = false`, and bind `out->sel` to `kIdentitySel` (or `owned_sel` filled via `std::iota` when `count > kStandardVectorSize`). Also guard `Vector::capacity()` to return `buffer_ ? buffer_->capacity : 0`.
  2. **Typed data extraction**: Extract `out->data` ONCE via `std::visit` over `buffer_->data` (returning `nullptr` for `std::monostate`, or `vec.data()` for every concrete `std::vector<T>`).
  3. **`all_valid` computation**:
     - `false` when `type_.id == TypeId::SQL_NULL || type_.id == TypeId::INVALID`.
     - For `VectorType::CONSTANT`: `(buffer_->capacity > 0) && buffer_->validity.RowIsValid(0)` (never invoking `RowIsValid(0)` on a 0-capacity buffer).
     - For `VectorType::FLAT` / `VectorType::DICTIONARY`: `buffer_->validity.AllValid()`.
  4. **Selection pointer binding**:
     - `VectorType::CONSTANT`: `count <= kStandardVectorSize ? kZeroSel.data()` else `out->owned_sel.assign(count, 0u); out->sel = out->owned_sel.data();`.
     - `VectorType::FLAT`: `assert(count == 0 || buffer_->capacity >= count);` — if `count <= kStandardVectorSize`, bind `kIdentitySel.data()`, else resize `out->owned_sel` to `count` and **unconditionally** fill `0 .. count - 1` (`std::iota`) so alternating `CONSTANT`/`FLAT` reuse over `> 1024` rows never leaves stale zeros.
     - `VectorType::DICTIONARY`:
       - If `!sel_.indices.empty()`: `assert(sel_.indices.size() >= count); out->sel = sel_.indices.data();`
       - If `sel_.indices.empty()`: `assert(count == 0); out->sel = kIdentitySel.data();` (an empty `DICTIONARY` selection only validly represents a 0-row slice).

### 3.3 `Vector::ReleaseSharedRef()` (Preventing Cross-Chunk CoW Pinning)
- **Critical CoW Invariant**: `Pipeline::Execute()` resets upstream `source_chunk` / `op_chunks` **before** calling `source_->GetData()`. Because `Vector::Reset()` checks `HasSharedBuffer()` (`buffer_.use_count() > 1`), any persistent `ExpressionState` or operator scratch `Vector` that still holds a `Reference()` to an input chunk column (from `COLUMN_REF`, identity `CAST`, 1-arg `BOOL`, or operator key/payload vectors) would pin the upstream `VectorBuffer` and force a brand-new 1024-row heap allocation on every single batch!
- **Solution**: Add a zero-allocation helper on `Vector`:
  ```cpp
  // Drops `buffer_` ONLY when it is currently shared (`HasSharedBuffer()`),
  // leaving privately owned (`use_count == 1`) buffers intact for zero-alloc
  // in-place reuse on the next chunk.
  void ReleaseSharedRef() noexcept {
    if (buffer_ != nullptr && HasSharedBuffer()) {
      buffer_.reset();
      vector_type_ = VectorType::FLAT;
      sel_.clear();
    }
  }
  ```
- Harden `Vector::Reset()`, `Vector::Reset(size_t)`, `Vector::SetConstant()`, `Vector::Reference()`, `Vector::capacity()`, and `Vector::HasSharedBuffer()` so a `buffer_ == nullptr` vector re-allocates seamlessly only when actually written to (and for `COLUMN_REF` / `CONSTANT` leaf vectors, `Reference()` / `SetConstant()` simply rebinds `buffer_` with **zero** wasted flat allocation!).

---

## 4. Pillar 2: `CompiledLikePattern` & Google `RE2` (`vcpkg.json`, `CMakeLists.txt`, `text_utils.{hpp,cpp}`, `string_functions.cpp`)

### 4.1 Build & Dependency Integration
- Add `"re2"` to `vcpkg.json` (`abseil` is already installed in `vcpkg_installed` via `protobuf`).
- In `CMakeLists.txt`: add `find_package(re2 CONFIG REQUIRED)` and link `re2::re2` into `rocksql_core` (`PRIVATE`).
- Keep `<re2/re2.h>` encapsulated strictly inside `src/common/text_utils.cpp` behind an opaque `CompiledPosixRegex::Impl` (`std::unique_ptr<Impl>`) so no public header pulls in RE2/Abseil headers.

### 4.2 `CompiledLikePattern` (`src/common/text_utils.{hpp,cpp}`)
- Compiles `(std::string_view pattern, bool case_insensitive)` into one of 6 fast-path dispatch kinds:
  ```cpp
  class CompiledLikePattern {
   public:
    enum class Kind : uint8_t {
      MATCH_ALL,   // 1+ unescaped '%' only (e.g. '%', '%%')
      EXACT,       // valid UTF-8 literal only, no unescaped '%' or '_'
      PREFIX,      // valid UTF-8 literal + 1+ trailing unescaped '%'
      SUFFIX,      // 1+ leading unescaped '%' + valid UTF-8 literal
      SUBSTRING,   // 1+ leading '%' + valid UTF-8 literal + 1+ trailing '%'
      GENERAL,     // arbitrary '%', '_', multi-segment, or malformed UTF-8
    };

    CompiledLikePattern() = default;
    [[nodiscard]] static CompiledLikePattern Compile(std::string_view pattern,
                                                     bool case_insensitive);

    [[nodiscard]] Kind kind() const noexcept { return kind_; }
    [[nodiscard]] bool Match(std::string_view text) const noexcept;
  };
  ```
- **Exact `MatchLike` Parity Invariants**:
  1. **Raw token-by-token UTF-8 validation BEFORE unescaping**: Mirror `AnalyzeLikePrefix` (`text_utils.cpp:222-244`) on raw `pattern` — compute `escaped = (pattern[pi] == '\\' && pi + 1 < pattern.size())`, `lit_pi = escaped ? pi + 1 : pi`, `plen = Utf8CharLen(pattern, lit_pi)`. If `(static_cast<unsigned char>(pattern[lit_pi]) & 0x80u) != 0 && plen == 1` (malformed/truncated or backslash-split UTF-8 such as `"\xC3\\\xA9%"`), immediately fall back to `Kind::GENERAL` (`MatchLike`).
  2. **Trailing unescaped `\`**: Matches `MatchLike` (`pi + 1 == pattern.size()` -> `escaped == false`), treating a lone trailing `\` as a literal `'\\'` (e.g., `'abc\'` -> `EXACT("abc\\")`, `'%\'` -> `SUFFIX("\\")`).
  3. **Binary `\0` safety & ASCII-only case folding**: All `EXACT`/`PREFIX`/`SUFFIX`/`SUBSTRING` matchers use length-aware `std::string_view` byte comparisons (never C-string ops), and `case_insensitive == true` folds strictly ASCII `'A'..'Z'` via `ToLowerAscii` (pre-lowercasing `literal_` at compile time, matching `CharsEqualLike`).
  4. Empty cases: `''` -> `EXACT("")` (`text.empty()`); `'%'` / `'%%'` -> `MATCH_ALL` (returns `true` unconditionally).

### 4.3 `CompiledPosixRegex` (Google `RE2`) & Complete Removal of `std::regex`
- Encapsulates a compiled `re2::RE2` instance with **exact PostgreSQL / POSIX ERE semantics**:
  ```cpp
  re2::RE2::Options opts;
  opts.set_posix_syntax(true);
  opts.set_longest_match(true);   // POSIX leftmost-longest ('a|ab' on 'ab' -> 'ab')
  opts.set_one_line(true);        // '^'/'$' match start/end of string, NOT every '\n'
  opts.set_dot_nl(true);          // '.' matches '\n' (matching PG default & std::regex)
  opts.set_case_sensitive(!case_insensitive);
  opts.set_log_errors(false);
  ```
- Always construct `re2::StringPiece` / `absl::string_view` explicitly from `(sv.data(), sv.size())` (or empty `absl::string_view{}` when `sv.empty()`) so embedded `\0` bytes in patterns or subjects are never truncated.
- Public interface in `src/common/text_utils.hpp`:
  ```cpp
  class CompiledPosixRegex {
   public:
    CompiledPosixRegex();
    ~CompiledPosixRegex();
    CompiledPosixRegex(CompiledPosixRegex&&) noexcept;
    CompiledPosixRegex& operator=(CompiledPosixRegex&&) noexcept;
    CompiledPosixRegex(const CompiledPosixRegex&) = delete;
    CompiledPosixRegex& operator=(const CompiledPosixRegex&) = delete;

    // Compiles `pattern` with PostgreSQL-compatible POSIX ERE RE2 options.
    // Invalid syntax returns `SqlState::INVALID_REGULAR_EXPRESSION` (`2201B`).
    [[nodiscard]] static Result<CompiledPosixRegex> Compile(
        std::string_view pattern, bool case_insensitive);

    // Unanchored partial match (`~`, `!~`, `~*`, `!~*`), zero-copy.
    [[nodiscard]] bool PartialMatch(std::string_view text) const noexcept;

    // PostgreSQL `substring(text FROM pattern)`:
    //   - Uses `nsubmatch = (NumberOfCapturingGroups() >= 1) ? 2 : 1`.
    //   - Returns `std::nullopt` if unmatched OR if capturing group 1 did not
    //     participate (`submatch[1].data() == nullptr`).
    //   - Returns empty `std::string_view{}` (NOT `std::nullopt`) on a valid
    //     zero-length match (e.g. `substring('abc' FROM 'b*')`).
    [[nodiscard]] std::optional<std::string_view> ExtractSubstring(
        std::string_view text) const;

    // PostgreSQL `regexp_replace(text, pattern, pg_replacement, global)`:
    // Translates PG replacement escapes once against `NumberOfCapturingGroups()`:
    //   - `\&` -> `\0` (whole match)
    //   - `\1`..`\9` -> `\k` if `k <= NumberOfCapturingGroups()`, else `""`
    //   - `\\` -> `\\`
    //   - `\0` or other `\x` -> literal `x` (NOT RE2 `\0`!)
    //   - trailing lone `\` -> `\\` (escaped literal backslash for RE2)
    [[nodiscard]] std::string Replace(std::string_view text,
                                      std::string_view pg_replacement,
                                      bool global) const;

    [[nodiscard]] bool valid() const noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
  };
  ```
- **All 3 `std::regex` call sites replaced** (zero `#include <regex>` remains in `src/`):
  1. `text_utils::EvalPosixRegex` (also automatically upgrades `src/function/array_functions.cpp` `ANY`/`ALL` regex comparisons!).
  2. `src/function/string_functions.cpp` (`EvalSubstr` 2-arg regex overload): batch-level loop compiling `CompiledPosixRegex` **lazily on the first row where all arguments are non-NULL** when `arg_vecs[1]` is `CONSTANT` (and per-row when dynamic), preserving `arg_vecs[1].type().id == TypeId::TEXT` check and `all_const -> SetConstant()` folding.
  3. `src/function/string_functions.cpp` (`EvalRegexpReplace`): batch-level loop parsing flags (`'g'`, `'i'`, `'c'` last-wins; invalid flag -> `22023`) and compiling `CompiledPosixRegex` **lazily on the first row where all arguments are non-NULL** when `(pattern, flags)` are `CONSTANT`, preserving `all_const -> SetConstant()` folding and NULL-before-validation PG semantics (`SELECT regexp_replace(NULL, '[bad', 'x', 'Z')` -> `NULL`, never `2201B`/`22023`).

---

## 5. Pillar 3: Stateful `ExpressionExecutor` & `ExpressionState` Tree (`src/execution/expression_executor.{hpp,cpp}`, `expr/subquery_executor.cpp`)

### 5.1 `ExpressionState` Tree
Declared opaque (`struct ExpressionState;`) in `expression_executor.hpp` and defined in `expression_executor.cpp` so operators incur zero transitive include bloat.

Each `ExpressionState` node mirrors its `const BoundExpr* expr` (defensively guarding null child pointers in `InitState()` so malformed trees return `SqlState::INTERNAL_ERROR` at evaluation time rather than crashing in `AddExpression()`) and owns:
1. **Child states**: `std::vector<std::unique_ptr<ExpressionState>> children`
   - `UNARY`, `NULL_TEST`, `CAST`: 1 child
   - `BINARY`: 2 children (`left`, `right`)
   - `BOOL`, `COALESCE`, `SCALAR_FUNC`: `args.size()` children
   - `CASE`: `2 * whens.size() + (else_expr ? 1 : 0)` children (`cond_0, res_0, ..., [else]`)
   - `SUBQUERY`: 1 child when `sub.test_expr != nullptr` (enabling cached `LIKE`/`RE2` and reusable scratch on `WHERE (col LIKE '%x%') IN (SELECT ...)` via `expr_detail::EvalSubquery` accepting an optional pre-evaluated `const Vector* test_vec`!)
2. **Pre-allocated reusable child `Vector` buffers (`std::vector<Vector> child_vecs`)**:
   - Initialized with each child's `return_type`:
     - Leaf children (`COLUMN_REF`, `CONSTANT`, `PARAM`, `OUTER_COLUMN_REF`): initialized with `capacity = 0` (they only bind `Reference()` / `SetConstant()`, allocating zero 1024-row backing buffers).
     - Computed children: initialized with `capacity = kStandardVectorSize`.
   - **RAII Shared-Ref Release Guard**: Every node that evaluates children into `child_vecs` (and `Select()` for `select_pred_vec`) invokes `ReleaseSharedRef()` on any `child_vecs[k]` / `select_pred_vec` before returning (via a lightweight scope guard so even error paths never pin upstream chunk buffers!). Privately owned computed buffers (`use_count == 1`) stay resident and rewind in place via `Reset(count)` with **zero heap allocations**.
3. **Reusable 1-row constant scratch**: `std::optional<Vector> const_scratch` (capacity 1, for `CONSTANT` fast paths in `EvalUnary` / `EvalBinary`).
4. **Reusable `UnifiedVectorFormat` slots**: `UnifiedVectorFormat left_fmt`, `UnifiedVectorFormat right_fmt`.
5. **Reusable control-flow scratch (`BOOL`, `CASE`, `COALESCE`)**:
   - Persistent containers: `SelectionVector active_sel`, `SelectionVector match_sel`, `std::vector<uint32_t> next_active`, `std::vector<uint32_t> matched_orig`, `DataChunk working_chunk`, `DataChunk match_chunk`.
   - Per-chunk iteration locals (`cur_chunk = &chunk`, `using_selection = false`, `all_decided = false`) MUST remain stack locals (never persisted on `ExpressionState`).
   - **RAII `DataChunk::Clear()` Guard**: `EvalBool`, `EvalCase`, and `EvalCoalesce` install an RAII scope guard that unconditionally calls `state->working_chunk.Clear()` and `state->match_chunk.Clear()` on every return path so shallow-copied input columns never pin `input`'s `VectorBuffer`s across chunks!
6. **Per-node 1-slot pattern cache (`BinaryOp::LIKE`, `ILIKE`, `REGEX_*`)**:
   - `bool has_like_cache = false; bool like_cache_icase = false; std::string like_cache_pat; text_utils::CompiledLikePattern compiled_like;`
   - `bool has_regex_cache = false; bool regex_cache_icase = false; std::string regex_cache_pat; text_utils::CompiledPosixRegex compiled_regex;`
   - **Lazy NULL-safe compilation**:
     - If `right_vec` is `CONSTANT` and `IsNull(0)`: immediately emit `CONSTANT` NULL (never compiles).
     - Otherwise compile ONLY on the first non-NULL `(left, right)` pair when cache misses (`!has_cache || cached_icase != icase || cached_pat != r_sv`). Constant literals and repeated `$1` parameters compile ONCE per query/parameter value; dynamic columns recompile only when the pattern string changes.
     - On `CompiledPosixRegex::Compile` failure, return `SqlState::INVALID_REGULAR_EXPRESSION` (`2201B`) immediately without setting `has_regex_cache = true`.
7. **Root `Select()` boolean scratch**: `std::optional<Vector> select_pred_vec` (pre-allocated `BOOLEAN`, `kStandardVectorSize`, with `ReleaseSharedRef()` on exit so `WHERE flag` never pins `chunk.data(flag)`!).

### 5.2 Public `ExpressionExecutor` API (`src/execution/expression_executor.hpp`)
```cpp
struct ExpressionState;

class ExpressionExecutor {
 public:
  explicit ExpressionExecutor(const ExecContext* ctx = nullptr);
  explicit ExpressionExecutor(const BoundExpr& expr,
                              const ExecContext* ctx = nullptr);
  ~ExpressionExecutor();

  ExpressionExecutor(const ExpressionExecutor&) = delete;
  ExpressionExecutor& operator=(const ExpressionExecutor&) = delete;
  ExpressionExecutor(ExpressionExecutor&&) noexcept;
  ExpressionExecutor& operator=(ExpressionExecutor&&) noexcept;

  void AddExpression(const BoundExpr& expr);
  void ClearExpressions() noexcept;
  void SetContext(const ExecContext* ctx) noexcept { ctx_ = ctx; }

  [[nodiscard]] size_t expression_count() const noexcept {
    return expressions_.size();
  }

  [[nodiscard]] Status Evaluate(const DataChunk& chunk, DataChunk* result);
  [[nodiscard]] Status EvaluateExpression(size_t expr_idx,
                                          const DataChunk& chunk, Vector* out);
  [[nodiscard]] Status EvaluateExpression(const DataChunk& chunk, Vector* out);
  [[nodiscard]] Result<size_t> Select(const DataChunk& chunk,
                                      SelectionVector* sel);

  // Backward-compatible stateless convenience shims (cold/one-shot callers).
  [[nodiscard]] static Status Evaluate(const BoundExpr& expr,
                                       const DataChunk& chunk, Vector* out,
                                       const ExecContext* ctx = nullptr);
  [[nodiscard]] static Result<size_t> Select(const BoundExpr& predicate,
                                             const DataChunk& chunk,
                                             SelectionVector* sel,
                                             const ExecContext* ctx = nullptr);

 private:
  const ExecContext* ctx_ = nullptr;
  std::vector<const BoundExpr*> expressions_;
  std::vector<std::unique_ptr<ExpressionState>> states_;
};
```
- **Precondition guards**:
  - `EvaluateExpression(expr_idx, chunk, out)` validates `expr_idx < expressions_.size()`, `expressions_[expr_idx] != nullptr`, and `out != nullptr`.
  - `Select(chunk, sel)` validates `sel != nullptr`, `expressions_.size() == 1`, `expressions_[0] != nullptr`, checks `predicate->return_type` is `BOOLEAN` or `SQL_NULL`, clears `sel` even when `chunk.size() == 0`, and returns `0` when `pred_vec.type().id == TypeId::SQL_NULL`.
- **Unified layout usage**: `Select()`, `EvalNullTest()`, `EvalBool()`, and `EvalBinary` (`LIKE`/`ILIKE`/`REGEX_*` loops) unpack inputs once per chunk via `ToUnifiedFormat()`, hoisting `VectorType` and `std::variant` dispatch out of row loops.

---

## 6. Pillar 4: Full Hot-Path Operator Migration (Option A)

All per-chunk execution operators own persistent, worker-local `ExpressionExecutor` instances declared **after** the `BoundExpr`s they reference (guaranteeing safe destruction order), and call `ReleaseSharedRef()` on any reusable key/arg/payload `Vector` slots before returning `NEED_MORE_INPUT` / advancing upstream iterators so upstream chunk buffers are never pinned:

| Operator / State | Header / Source | Stateful Executors & Scratch | Worker & Lifecycle Invariants |
| :--- | :--- | :--- | :--- |
| `PhysicalFilter` | `scan_operators.hpp`, `filter.cpp` | `pred_exec_`, reusable `sel_` | `CloneForWorker()` builds fresh `PhysicalFilter` |
| `PhysicalProjection` | `scan_operators.hpp`, `projection.cpp` | `proj_exec_` (all projection exprs) | `CloneForWorker()` builds fresh `PhysicalProjection` |
| `PhysicalSeqScan` & `SeqScanWorkerSource` | `scan_operators.hpp`, `seq_scan.cpp` | `filter_exec_` + `filter_sel_` passed into `ExecuteTwoStageBatch` / `FinishSingleStageChunk` | `SeqScanWorkerSource` declares `global_` BEFORE `filter_exec_` (worker-local) |
| `PhysicalMultiIndexScan` | `scan_operators.hpp`, `multi_index_scan.cpp` | `fallback_exec_` (guarded if `fallback_predicate_ != nullptr`) + `fallback_sel_` | Returns `INTERNAL_ERROR` if `fallback_predicate_ == nullptr` on fallback |
| `HashJoinBuildSink` | `join_operators.hpp`, `hash_join.cpp` | `build_key_exec_` + reusable `key_vecs_` (`ReleaseSharedRef()` at end of `Consume`) | `CreateWorkerSink()` builds fresh `HashJoinBuildSink` |
| `HashJoinProbeOp` & `HashJoinProbeLocalState` | `join_operators.hpp`, `hash_join.cpp` | `probe_key_exec_` + `active_key_vecs_` (including `PartitionSpilledProbeBatch`); `HashJoinProbeLocalState` holds lazily-initialized `residual_exec`, `mark_test_exec`, `residual_sel`, `mark_test_vec` with `SetContext(exec_ctx)` | Handles post-ctor `residual_condition`/`mark_test_expr` assignment & `AdaptiveInljProbeOp` `exec_ctx` updates cleanly; every `CloneForWorker()` gets private `probe_local_`; `ReleaseSharedRef()` when outer batch finishes |
| `NestedLoopProbeOp` | `join_operators.hpp`, `nested_loop_join.cpp` | `cond_exec_`, `mark_exec_`, reusable `sel_` / `mark_vec_` | Sequential; `ReleaseSharedRef()` before returning |
| `IndexNestedLoopProbeOp` | `join_operators.hpp`, `index_nested_loop_join.cpp` | Pre-sized `chunk_range_vecs_` + flat `range_exec_` (initialized after `lookup_spec_`), `inner_filter_exec_` + `inner_filter_vec_`, `residual_exec_` + `residual_out_` | Sequential; `ReleaseSharedRef()` on `chunk_range_vecs_` when outer chunk finishes; `AdaptiveInljProbeOp` inherits automatically |
| `MergeJoinSource` | `join_operators.hpp`, `merge_join.cpp` | `StreamCursor::key_exec` (declared after `key_exprs`, initialized post-move in ctor body), `residual_exec_` reusing `eval_out_` | `ReleaseSharedRef()` on `key_vecs` BEFORE `pipe->PullNextChunk(&data_chunk)` |
| `DependentJoinOp` | `cte_subquery_operators.hpp`, `dependent_join.cpp` | `cond_exec_`, `mark_exec_`, reusable `sel_`, `mark_vec_` | Sequential |
| `HashAggSink` | `hash_agg_distinct_operators.hpp`, `hash_agg.cpp` | `group_exec_`, `agg_arg_execs_`, `agg_filter_execs_` + reusable `gb_vecs_` (typed from `group_by_[i]->return_type`), `agg_arg_vecs_`, `agg_filter_sel_` | `CreateWorkerSink()` builds fresh `HashAggSink`; clears `agg_distinct_vecs_` copies & calls `ReleaseSharedRef()` at end of `Consume()` |
| `PhysicalStreamAgg` | `stream_agg_distinct_operators.hpp`, `stream_agg.cpp` | `group_exec_`, `agg_arg_execs_`, `agg_filter_execs_` + reusable `gb_vecs_` (typed from `group_by_[i]->return_type`), `agg_arg_vecs_`, `agg_filter_sel_` | Sequential; `ReleaseSharedRef()` at end of `Execute()` |
| `SortSink`, `TopNSink`, `PartitionedTopNSink` | `sort_topn_operators.hpp`, `sort.cpp`, `topn.cpp`, `partitioned_topn.cpp` | `sort_key_exec_` / `part_key_exec_` + reusable key `Vector`s; guards null `BoundExpr*` & `P==0`/`O==0` | `CreateWorkerSink()` builds fresh sinks; clears payload refs & calls `ReleaseSharedRef()` at end of `Consume()` and before `TransitionToSpillFallback()` |
| `PhysicalWindowOperator` | `window_setop_operators.hpp`, `window.cpp` | Persistent `part_key_exec_` for `Execute` (handling `HAVE_MORE_OUTPUT` `input_resume_row_`), persistent/local executors for spilled Pass 1 & Pass 2, and loop-hoisted `ExpressionExecutor` inside `EvalExprsOverCollection` | Sequential; `ReleaseSharedRef()` when input chunk finishes |

Cold / one-shot callers (`ConstantFolding`, `Selectivity`, `BindDdl`, `SessionAlterTable`, `FkEnforcer`, `PhysicalValues`, `PhysicalIndexScan::EvaluateSpecRanges`, `PhysicalLockRows` EPQ, `PhysicalInsert`/`PhysicalUpdate`) retain the static `ExpressionExecutor::Evaluate`/`Select` shims cleanly.

---

## 7. Verification Plan

1. **Unit Tests (`tests/unit/phase5_2a_expr_state_test.cpp`)**:
   - `UnifiedVectorFormat` & `ReleaseSharedRef()`: `FLAT`, `CONSTANT` (non-NULL, NULL, 0-cap), `DICTIONARY` (sliced & 0-row empty), `SQL_NULL`, `ARRAY`/`STRUCT`, `> 1024` `owned_sel` alternation (`CONSTANT` -> `FLAT`), detached `buffer_ == nullptr` safety, and verifying `ReleaseSharedRef()` keeps `buffer_.use_count() == 1` across multi-chunk execution (no CoW reallocation on `input.Reset()`!).
   - `CompiledLikePattern`: all 6 kinds (`MATCH_ALL`, `EXACT`, `PREFIX`, `SUFFIX`, `SUBSTRING`, `GENERAL`), `LIKE` vs `ILIKE`, trailing unescaped `\`, `\%`/`\_`/`\\`, UTF-8 multi-byte `_`, malformed/escaped UTF-8 (`"\xC3\\\xA9%"`), embedded `\0` bytes, verifying 100% parity against `MatchLike`.
   - `CompiledPosixRegex` (Google `RE2`): `~`/`!~`/`~*`/`!~*`, multiline `^`/`$` (`'a\nb' ~ '^b'` == false), `.` matching `\n` (`'a\nb' ~ 'a.b'` == true), POSIX leftmost-longest (`substring('ab' FROM 'a|ab') == 'ab'`), unmatched optional group -> `NULL`, empty match `""` -> non-NULL `""`, `Replace` (`\&`, `\1..\9`, `\0` -> `'0'`, out-of-range `\9` -> `""`, `\\`, trailing `\`, global vs first), invalid syntax -> `2201B`, and pathological ReDoS `(a+)+b` completing in linear time (< 5 ms).
   - Stateful `ExpressionExecutor`: multi-chunk reuse across all `BoundExprKind`s (including `BOOL`/`CASE`/`COALESCE` short-circuiting with `1/0`, `SUBQUERY` `test_expr`, `VOLATILE` `SCALAR_FUNC` non-collapse), NULL-safe lazy regex compilation (`NULL ~ '[bad'` -> `NULL`; non-NULL row -> `2201B`), dynamic `$1` parameter pattern changes, and verifying zero upstream `VectorBuffer` pinning across chunks.
   - Parallel worker isolation: `PhysicalFilter`, `PhysicalProjection`, `PhysicalSeqScan`, `HashJoin`, `HashAgg`, `Sort` with `LIKE`/`RE2` under 4 parallel workers verifying zero data races and bit-for-bit parity with sequential execution.

2. **Integration Tests (`tests/integration/phase5_2a_integration_test.cpp`)**:
   - End-to-end SQL parity across all migrated operators (`Filter`, `Projection`, `SeqScan` fused filter, `HashJoin`, `HashAgg` + `FILTER`, `StreamAgg`, `Sort`, `TopN`, `PartitionedTopN`, `Window`, `INLJ`, `NLJ`, `MergeJoin`, `DependentJoin`) with `LIKE`/`ILIKE`/`~`/`~*`/`!~`/`!~*`/`substring(... FROM ...)`/`regexp_replace`, NULL-before-regex validation, prepared statement `$1` pattern changes, sequential vs parallel (`max_parallel_workers_per_gather = 4`), streaming portals, and zero `MemoryManager` leaks.

3. **Live Wire E2E (`tests/e2e/test_phase5_2a_expr_engine.py`)**:
   - `psycopg` verification of parameterized `LIKE`/`ILIKE`/RE2 queries (re-bound with changing patterns), `regexp_replace` & `substring(... FROM ...)`, ReDoS linear-time protection, parallel `DOP=4` queries, and streaming `cur.stream()`.

4. **Full Regression Gate**:
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
   - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
