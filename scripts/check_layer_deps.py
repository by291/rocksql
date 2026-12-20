#!/usr/bin/env python3
"""Verify RockSQL compile-firewall invariants, header fan-in, and module SCCs.

Scans `src/**/*.{hpp,cpp}` (plus `tests/` and `benchmarks/` where noted) to
compute exact transitive `#include` closures and module-level dependency graphs,
failing with a non-zero exit code if any compile-firewall boundary regresses.
"""

from __future__ import annotations

import pathlib
import re
import sys
from collections import defaultdict
from dataclasses import dataclass

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
TESTS_ROOT = REPO_ROOT / "tests"

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)

DOMAIN_MODULES = {
    "common/obs",
    "common/vector",
    "notify",
    "text",
    "runtime",
    "storage",
    "txn",
    "catalog",
    "columnar",
    "vector_index",
    "text_index",
    "graph_index",
    "spatial_index",
    "parser",
    "binder",
    "function",
    "plan",
    "optimizer",
    "execution",
    "ddl",
    "server",
}

# Transitive fan-in ceilings across all `src/**/*.cpp` translation units.
FAN_IN_CEILINGS_PCT: dict[str, float] = {
    "txn/txn.hpp": 20.0,
    "txn/lock_manager.hpp": 8.0,
    "txn/ssi_manager.hpp": 8.0,
    "text/text_tokenizer.hpp": 8.0,
}
ROCKSDB_FAN_IN_CEILING_PCT = 2.5
ROCKSDB_CPP_ALLOWLIST = {
    "storage/rocks_engine.cpp",
    "storage/rocks_engine_io.cpp",
    "storage/rocks_engine_range.cpp",
    "storage/storage_perf.cpp",
}
ROCKSDB_HPP_ALLOWLIST = {
    "storage/rocks_engine_internal.hpp",
    "storage/rocks_engine_test_access.hpp",
}
PROTOBUF_CPP_ALLOWLIST = {
    "catalog/catalog_codec.cpp",
    "catalog/catalog_codec_matview.cpp",
    "catalog/catalog_codec_partition.cpp",
    "columnar/pax_encoder.cpp",
    "columnar/columnar_manifest.cpp",
}
COLUMNAR_FORBIDDEN_MODS = {
    "notify",
    "text",
    "parser",
    "binder",
    "function",
    "plan",
    "optimizer",
    "execution",
    "ddl",
    "server",
}

# Declarative module isolation & private-header tables (Rules 2u, 2w, 2ac).
FUNCTION_PRIVATE_RULES = [
    (
        "function/builtins/builtin_registration.hpp",
        re.compile(r"(function/function_registry\.cpp|function/builtins/[^/]+\.cpp)"),
    ),
    (
        "function/builtins/datetime_internal.hpp",
        re.compile(r"function/builtins/datetime[^/]*\.cpp"),
    ),
    (
        "function/builtins/array_internal.hpp",
        re.compile(r"function/builtins/array_[^/]+\.cpp"),
    ),
    (
        "function/builtins/agg_internal.hpp",
        re.compile(r"function/builtins/agg_[^/]+\.cpp"),
    ),
]

PARSER_FORBIDDEN_MODULES = {
    "common/obs",
    "common/vector",
    "notify",
    "text",
    "runtime",
    "storage",
    "txn",
    "catalog",
    "columnar",
    "vector_index",
    "text_index",
    "graph_index",
    "spatial_index",
    "function",
    "binder",
    "plan",
    "optimizer",
    "execution",
    "ddl",
    "server",
}

BINDER_FORBIDDEN_MODULES = {
    "notify",
    "text",
    "columnar",
    "vector_index",
    "text_index",
    "graph_index",
    "spatial_index",
    "plan",
    "optimizer",
    "execution",
    "ddl",
    "server",
}

UNIT_TARGET_RULES: dict[str, tuple[set[str], set[str], bool]] = {
    "rocksql_storage_txn_tests": (
        {
            "common/vector",
            "notify",
            "text",
            "columnar",
            "vector_index",
            "text_index",
            "graph_index",
            "spatial_index",
            "function",
            "parser",
            "binder",
            "plan",
            "optimizer",
            "execution",
            "ddl",
            "server",
        },
        set(),
        True,
    ),
    "rocksql_execution_tests": (
        {"parser", "binder", "optimizer", "ddl", "server"},
        set(),
        True,
    ),
    "rocksql_frontend_opt_tests": (
        {"ddl", "server"},
        set(),
        True,
    ),
    "rocksql_engine_unit_tests": (
        set(),
        set(),
        True,
    ),
}

CORE_PRIVATE_HEADER_RULES = [
    (
        "catalog/catalog_codec_internal.hpp",
        re.compile(r"catalog/catalog_codec(?:|_matview|_partition)\.cpp"),
    ),
    (
        "catalog/catalog_store_internal.hpp",
        re.compile(
            r"catalog/catalog_(?:store|snapshot|ddl_table|ddl_index_seq|"
            r"ddl_matview|ddl_schema_view_type|ddl_commit)\.cpp"
        ),
    ),
    (
        "catalog/pg_catalog/pg_catalog_live_internal.hpp",
        re.compile(
            r"catalog/pg_catalog/(?:pg_live_catalog_tables|"
            r"rocksql_telemetry_views)\.cpp"
        ),
    ),
    (
        "txn/txn_manager_internal.hpp",
        re.compile(r"txn/txn_(?:manager|commit_pipeline|commit_barrier)\.cpp"),
    ),
    (
        "storage/rocks_engine_internal.hpp",
        re.compile(r"storage/rocks_engine(?:|_io|_range)\.cpp"),
    ),
    (
        "columnar/pax_codec_internal.hpp",
        re.compile(r"columnar/pax_(?:bitpack|encoder|decoder|ts_codecs)\.cpp"),
    ),
    (
        "runtime/tuple_data_internal.hpp",
        re.compile(
            r"runtime/(?:row_layout|row_layout_codec|"
            r"tuple_data_collection)\.cpp"
        ),
    ),
    (
        "runtime/spill_internal.hpp",
        re.compile(r"runtime/spill_(?:io_helpers|engine|stream)\.cpp"),
    ),
    (
        "common/types/jsonb_internal.hpp",
        re.compile(
            r"common/types/(?:jsonb_(?:codec|gin|key_codec|ops|patch)|"
            r"jsonpath_(?:eval|gin)|sql_json_convert)\.cpp"
        ),
    ),
    (
        "common/types/jsonpath_internal.hpp",
        re.compile(r"common/types/jsonpath_(?:parser|eval|gin)\.cpp"),
    ),
    (
        "runtime/scheduler_internal.hpp",
        re.compile(r"runtime/(?:cooperative_scheduler|scheduler_workers)\.cpp"),
    ),
    (
        "ddl/alter_table_internal.hpp",
        re.compile(
            r"ddl/alter_table_(?:helpers|rewrite|columns|executor)\.cpp"
        ),
    ),
    (
        "execution/expr/expr_internal.hpp",
        re.compile(
            r"execution/(?:expression_executor\.cpp|"
            r"expr/[^/]+\.(?:cpp|hpp))"
        ),
    ),
    (
        "binder/binder_internal.hpp",
        re.compile(r"binder/[^/]+\.cpp"),
    ),
    (
        "parser/parser_internal.hpp",
        re.compile(r"parser/[^/]+\.cpp"),
    ),
    (
        "optimizer/rewrites/decorrelate_internal.hpp",
        re.compile(
            r"optimizer/rewrites/(?:subquery_extract|"
            r"dependent_join_unnest|dependent_join_pushdown)\.cpp"
        ),
    ),
    (
        "optimizer/rewrites/constraint_rewrites_internal.hpp",
        re.compile(
            r"optimizer/rewrites/constraint_rewrites(?:|_joins|_check)\.cpp"
        ),
    ),
    (
        "execution/operators/index_scan_internal.hpp",
        re.compile(
            r"execution/operators/index_scan(?:|_bounds|_parallel)\.cpp"
        ),
    ),
    (
        "optimizer/cbo/join_order_internal.hpp",
        re.compile(r"optimizer/cbo/join_order_(?:pricing|dphyp)\.cpp"),
    ),
    (
        "server/wire/pg_connection_internal.hpp",
        re.compile(
            r"server/wire/pg_connection(?:|_copy_notify)\.cpp"
        ),
    ),
    (
        "optimizer/physical/physical_optimizer_internal.hpp",
        re.compile(
            r"optimizer/(?:physical/physical_(?:optimizer|scan_candidates|"
            r"vector_candidates|bm25_candidates|trigram_candidates|"
            r"gin_candidates|spatial_candidates|dml_lowering|join_lowering|"
            r"ordered_agg)\.cpp|"
            r"rewrites/runtime_filter_pushdown\.cpp)"
        ),
    ),
    (
        "optimizer/analysis/logical_properties_internal.hpp",
        re.compile(
            r"optimizer/analysis/(?:logical_properties|"
            r"predicate_properties)\.cpp"
        ),
    ),
    (
        "text_index/bm25_segment_internal.hpp",
        re.compile(
            r"text_index/(?:bm25_segment|bm25_cursor|trigram_cursor)\.cpp"
        ),
    ),
    (
        "graph_index/graph_op_guard_internal.hpp",
        re.compile(r"graph_index/graph_(?:traversal|analytics)\.cpp"),
    ),
]


@dataclass(frozen=True)
class DepGraph:
    """Precomputed include graph and transitive closures across `src/`."""

    hpp_files: list[pathlib.Path]
    cpp_files: list[pathlib.Path]
    all_files: list[pathlib.Path]
    cpp_rels: list[str]
    known_headers: set[str]
    direct_local: dict[str, list[str]]
    direct_sys: dict[str, list[str]]
    memo_local: dict[str, set[str]]
    memo_sys: dict[str, set[str]]
    test_paths: list[pathlib.Path]


def parse_includes(path: pathlib.Path) -> tuple[list[str], list[str]]:
    """Return (local_includes, system_includes) for a source or header file."""
    local_incs: list[str] = []
    sys_incs: list[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        match = INCLUDE_RE.match(line)
        if not match:
            continue
        delim, target = match.group(1), match.group(2)
        if delim == '"':
            local_incs.append(target)
        else:
            sys_incs.append(target)
    return local_incs, sys_incs


def tarjan_scc(nodes: set[str], edges: dict[str, set[str]]) -> list[list[str]]:
    """Compute strongly connected components using Tarjan's algorithm."""
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for nxt in sorted(edges.get(node, ())):
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])

        if lowlink[node] == indices[node]:
            comp: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                comp.append(member)
                if member == node:
                    break
            sccs.append(sorted(comp))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return sccs


def module_of(rel_path: str) -> str:
    parts = rel_path.split("/")
    if len(parts) <= 1:
        return "<root>"
    if parts[0] == "common":
        if len(parts) >= 3 and parts[1] in {"base", "types", "obs", "vector"}:
            return f"common/{parts[1]}"
        return "common/<unexpected>"
    return parts[0]


def parse_cmake_executable_sources(
    cmake_path: pathlib.Path, target_name: str
) -> list[str] | None:
    """Extract source file paths from a multi-line `add_executable(...)` block.

    Strips `#` line comments before matching so commented-out entries are ignored.
    Returns `None` if `target_name` is not declared in `cmake_path`, or a list of
    repository-relative source paths (possibly empty if malformed).
    """
    raw_lines = cmake_path.read_text(encoding="utf-8", errors="replace").splitlines()
    stripped_lines = [line.split("#", 1)[0] for line in raw_lines]
    cleaned = "\n".join(stripped_lines)

    pattern = re.compile(
        r'\badd_executable\s*\(\s*"?'
        + re.escape(target_name)
        + r'"?(?=\s|\))([^)]*)\)',
        re.DOTALL,
    )
    match = pattern.search(cleaned)
    if not match:
        return None

    # Filter out CMake keywords (e.g., WIN32, MACOSX_BUNDLE, EXCLUDE_FROM_ALL)
    # and keep only concrete C/C++ translation unit / header source paths.
    tokens = match.group(1).split()
    return [
        tok.strip('"')
        for tok in tokens
        if tok.strip('"').endswith((".cpp", ".cc", ".cxx", ".c", ".hpp", ".h"))
    ]



def build_dep_graph() -> DepGraph:
    """Scan `src/` and `tests/` and compute transitive `#include` closures."""
    hpp_files = sorted(SRC_ROOT.rglob("*.hpp"))
    cpp_files = sorted(SRC_ROOT.rglob("*.cpp"))
    all_files = hpp_files + cpp_files

    direct_local: dict[str, list[str]] = {}
    direct_sys: dict[str, list[str]] = {}
    known_headers: set[str] = set()

    for path in all_files:
        rel = path.relative_to(SRC_ROOT).as_posix()
        if path.suffix == ".hpp":
            known_headers.add(rel)
        local_incs, sys_incs = parse_includes(path)
        direct_local[rel] = local_incs
        direct_sys[rel] = sys_incs

    memo_local: dict[str, set[str]] = {}
    memo_sys: dict[str, set[str]] = {}

    def closure(
        rel: str, visiting: set[str] | None = None
    ) -> tuple[set[str], set[str]]:
        if rel in memo_local:
            return memo_local[rel], memo_sys[rel]
        if visiting is None:
            visiting = set()
        if rel in visiting:
            return set(), set()

        visiting.add(rel)
        loc_set: set[str] = set()
        sys_set: set[str] = set(direct_sys.get(rel, ()))

        for inc in direct_local.get(rel, ()):
            loc_set.add(inc)
            if inc in known_headers:
                sub_loc, sub_sys = closure(inc, visiting)
                loc_set.update(sub_loc)
                sys_set.update(sub_sys)

        visiting.remove(rel)
        memo_local[rel] = loc_set
        memo_sys[rel] = sys_set
        return loc_set, sys_set

    for rel in list(direct_local.keys()):
        closure(rel)

    test_paths: list[pathlib.Path] = []
    if TESTS_ROOT.exists():
        test_paths.extend(sorted(TESTS_ROOT.rglob("*.hpp")))
        test_paths.extend(sorted(TESTS_ROOT.rglob("*.cpp")))

    cpp_rels = [p.relative_to(SRC_ROOT).as_posix() for p in cpp_files]
    return DepGraph(
        hpp_files=hpp_files,
        cpp_files=cpp_files,
        all_files=all_files,
        cpp_rels=cpp_rels,
        known_headers=known_headers,
        direct_local=direct_local,
        direct_sys=direct_sys,
        memo_local=memo_local,
        memo_sys=memo_sys,
        test_paths=test_paths,
    )


def _collect_test_tu_closures(
    src_path: pathlib.Path, g: DepGraph
) -> tuple[set[str], set[str]]:
    """Compute transitive local & system include closures for one test TU."""
    tu_closure: set[str] = set()
    tu_sys_closure: set[str] = set()
    visited_test_files: set[pathlib.Path] = {src_path.resolve()}
    worklist: list[pathlib.Path] = [src_path]

    while worklist:
        cur_file = worklist.pop()
        direct_incs, sys_incs = parse_includes(cur_file)
        tu_sys_closure.update(sys_incs)
        for inc in direct_incs:
            tu_closure.add(inc)
            if inc in g.memo_local:
                tu_closure.update(g.memo_local[inc])
                tu_sys_closure.update(g.memo_sys.get(inc, ()))
                continue

            for candidate in (cur_file.parent / inc, REPO_ROOT / inc):
                resolved = candidate.resolve()
                if (
                    resolved.is_file()
                    and resolved not in visited_test_files
                    and TESTS_ROOT.resolve() in resolved.parents
                ):
                    visited_test_files.add(resolved)
                    worklist.append(resolved)
                    break

    return tu_closure, tu_sys_closure


def check_fan_in(g: DepGraph, failures: list[str]) -> None:
    """Rule 1: Enforce transitive `.cpp` fan-in ceilings for heavy headers."""
    hpp_files = g.hpp_files
    cpp_rels = g.cpp_rels
    total_cpps = len(g.cpp_rels)
    memo_local = g.memo_local
    memo_sys = g.memo_sys

    # 1. Compute transitive `.cpp` fan-in for heavy headers and `<rocksdb/...>`.
    print(f"Scanned {len(hpp_files)} headers and {total_cpps} translation units under src/.")
    print("\nHeader fan-in across src/**/*.cpp:")

    for hdr, ceiling_pct in FAN_IN_CEILINGS_PCT.items():
        count = sum(1 for cpp in cpp_rels if hdr in memo_local[cpp])
        pct = (100.0 * count / total_cpps) if total_cpps else 0.0
        status = "OK" if pct <= ceiling_pct else "FAIL"
        print(f"  [{status}] {hdr:<26s}: {count:3d}/{total_cpps} ({pct:5.1f}%, limit <= {ceiling_pct:.1f}%)")
        if pct > ceiling_pct:
            failures.append(
                f"{hdr} fan-in {pct:.1f}% ({count}/{total_cpps}) exceeds limit {ceiling_pct:.1f}%"
            )

    rocksdb_count = sum(
        1
        for cpp in cpp_rels
        if any(inc.startswith("rocksdb/") for inc in memo_sys[cpp])
    )
    rocksdb_pct = (100.0 * rocksdb_count / total_cpps) if total_cpps else 0.0
    rocksdb_status = "OK" if rocksdb_pct <= ROCKSDB_FAN_IN_CEILING_PCT else "FAIL"
    print(
        f"  [{rocksdb_status}] {'<rocksdb/...>':<26s}: "
        f"{rocksdb_count:3d}/{total_cpps} ({rocksdb_pct:5.1f}%, limit <= {ROCKSDB_FAN_IN_CEILING_PCT:.1f}%)"
    )
    if rocksdb_pct > ROCKSDB_FAN_IN_CEILING_PCT:
        failures.append(
            f"<rocksdb/...> fan-in {rocksdb_pct:.1f}% ({rocksdb_count}/{total_cpps}) "
            f"exceeds limit {ROCKSDB_FAN_IN_CEILING_PCT:.1f}%"
        )

    # 2. Enforce specific compile-firewall invariants.
    print("\nCompile-firewall invariants:")



def check_ast_pipeline_and_foundation(g: DepGraph, failures: list[str]) -> None:
    """Rules 2a-2d: Enforce pure AST, perf_profiler, pipeline, and src/common/ leaf."""
    memo_local = g.memo_local
    memo_sys = g.memo_sys
    direct_local = g.direct_local

    # 2a. `parser/ast.hpp` must stay strictly decoupled from storage/txn/catalog/rocksdb.
    ast_forbidden_mods = {"storage", "txn", "catalog"}
    ast_hits = sorted(
        inc
        for inc in memo_local.get("parser/ast.hpp", set())
        if module_of(inc) in ast_forbidden_mods
    )
    ast_rocks = sorted(
        inc for inc in memo_sys.get("parser/ast.hpp", set()) if inc.startswith("rocksdb/")
    )
    if ast_hits or ast_rocks:
        failures.append(
            f"parser/ast.hpp leaks forbidden headers: local={ast_hits}, rocksdb={ast_rocks}"
        )
        print(f"  [FAIL] parser/ast.hpp leaks: {ast_hits + ast_rocks}")
    else:
        print("  [OK]   parser/ast.hpp has zero storage/txn/catalog/rocksdb transitive includes")

    # 2b. `execution/perf_profiler.hpp` must never pull `<rocksdb/...>`.
    perf_rocks = sorted(
        inc
        for inc in memo_sys.get("execution/perf_profiler.hpp", set())
        if inc.startswith("rocksdb/")
    )
    if perf_rocks:
        failures.append(f"execution/perf_profiler.hpp leaks <rocksdb/...>: {perf_rocks}")
        print(f"  [FAIL] execution/perf_profiler.hpp leaks: {perf_rocks}")
    else:
        print("  [OK]   execution/perf_profiler.hpp has zero <rocksdb/...> includes")

    # 2c. `execution/pipeline.hpp` must not include umbrella `execution/operator.hpp`.
    if "execution/operator.hpp" in direct_local.get("execution/pipeline.hpp", []):
        failures.append("execution/pipeline.hpp includes umbrella execution/operator.hpp")
        print("  [FAIL] execution/pipeline.hpp includes execution/operator.hpp")
    else:
        print("  [OK]   execution/pipeline.hpp does not include umbrella execution/operator.hpp")

    # 2d. `src/common/` 4-tier acyclic leaf firewall (`base` -> `types` ->
    #     `obs` -> `vector`): strictly ZERO loose root files under `src/common/`,
    #     strictly subdirectories `{base, types, obs, vector}`, and ZERO
    #     outgoing dependencies to `runtime/`, `text/`, `notify/`, or any
    #     domain module.
    common_allowed_by_tier = {
        "common/base": {"common/base"},
        "common/types": {"common/base", "common/types"},
        "common/obs": {"common/base", "common/types", "common/obs"},
        "common/vector": {
            "common/base",
            "common/types",
            "common/obs",
            "common/vector",
        },
    }
    common_leaks: list[str] = []
    common_unexpected = sorted(
        p.relative_to(SRC_ROOT).as_posix()
        for p in (SRC_ROOT / "common").iterdir()
        if p.is_file()
        or (p.is_dir() and p.name not in {"base", "types", "obs", "vector"})
    )
    for rel, incs in memo_local.items():
        if not rel.startswith("common/"):
            continue
        src_tier = module_of(rel)
        allowed = common_allowed_by_tier.get(src_tier, set())
        for inc in incs:
            dst_mod = module_of(inc)
            if dst_mod not in allowed:
                common_leaks.append(f"{rel} -> {inc}")
    if common_leaks or common_unexpected:
        failures.append(
            f"src/common/ firewall violations: leaks={common_leaks}, "
            f"unexpected={common_unexpected}"
        )
        print(
            f"  [FAIL] src/common/ leaks={common_leaks}, unexpected={common_unexpected}"
        )
    else:
        print(
            "  [OK]   src/common/ zero-root 4-tier acyclic leaf enforced "
            "(base -> types -> obs -> vector; zero root files; zero outgoing deps)"
        )



def check_runtime_notify_text_modules(g: DepGraph, failures: list[str]) -> None:
    """Rules 2d-runtime, 2d-notify, 2d-text: Enforce standalone foundation modules."""
    memo_local = g.memo_local
    memo_sys = g.memo_sys
    direct_local = g.direct_local

    # 2d-runtime. `src/runtime/` stateful resource-governance firewall:
    #             - `src/runtime/` (memory pools, spill engine, cooperative
    #               scheduler, workload budgets, pool-backed tuple store &
    #               SwissTable) may depend ONLY on `common/{base,types,obs,
    #               vector}` and `runtime` (zero `text/`, `notify/`,
    #               `storage/`, `txn/`, `catalog/`, or upper modules).
    runtime_allowed_deps = {
        "common/base",
        "common/types",
        "common/obs",
        "common/vector",
        "runtime",
    }
    runtime_out_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("runtime/")
        for inc in incs
        if module_of(inc) not in runtime_allowed_deps
    )
    if runtime_out_leaks:
        failures.append(f"src/runtime/ firewall violations: out={runtime_out_leaks}")
        print(f"  [FAIL] src/runtime/ firewall violations: out={runtime_out_leaks}")
    else:
        print(
            "  [OK]   src/runtime/ firewall enforced "
            "(depends only on common/{base,types,obs,vector}; zero text/notify/domain leaks)"
        )

    # 2d-notify. `src/notify/` standalone pub/sub firewall:
    #            - `src/notify/` may depend ONLY on `common/base`,
    #              `common/obs`, and `notify`.
    #            - Only `function/` and `server/` may include `notify/`
    #              (keeping storage, txn, catalog, sidecars, execution, parser,
    #              binder, optimizer, and ddl strictly free of pub/sub).
    notify_allowed_deps = {"common/base", "common/obs", "notify"}
    notify_out_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("notify/")
        for inc in incs
        if module_of(inc) not in notify_allowed_deps
    )
    notify_allowed_consumers = {"notify", "function", "server"}
    notify_in_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel != "main.cpp" and module_of(rel) not in notify_allowed_consumers
        for inc in incs
        if module_of(inc) == "notify"
    )
    if notify_out_leaks or notify_in_leaks:
        failures.append(
            f"src/notify/ firewall violations: out={notify_out_leaks}, "
            f"in={notify_in_leaks}"
        )
        print(
            f"  [FAIL] src/notify/ firewall violations: out={notify_out_leaks}, "
            f"in={notify_in_leaks}"
        )
    else:
        print(
            "  [OK]   src/notify/ firewall enforced "
            "(depends only on common/base + common/obs; consumed only by function/ & server/)"
        )

    # 2d-text. `src/text/` standalone text-analysis firewall:
    #          - `src/text/` (including `src/text/assets/`) may depend ONLY on
    #            `common/base` and `text` (zero `common/types`, `common/obs`,
    #            `common/vector`, `runtime`, `notify`, or domain mods).
    #          - Only `text/`, `function/`, `plan/`, `text_index/`,
    #            `execution/`, `optimizer/`, `ddl/`, `server/` (and `main.cpp`
    #            transitively via `server/`) may depend on `text/`, keeping
    #            `common/*`, `notify/`, `storage/`, `txn/`, `catalog/`,
    #            `columnar/`, `vector_index/`, `parser/`, and `binder/` strictly
    #            free of text analysis.
    text_allowed_deps = {"common/base", "text"}
    text_out_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("text/")
        for inc in incs
        if module_of(inc) not in text_allowed_deps
    )
    text_allowed_consumers = {
        "text",
        "function",
        "plan",
        "text_index",
        "execution",
        "optimizer",
        "ddl",
        "server",
    }
    text_in_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel != "main.cpp" and module_of(rel) not in text_allowed_consumers
        for inc in incs
        if module_of(inc) == "text"
    )
    if text_out_leaks or text_in_leaks:
        failures.append(
            f"src/text/ firewall violations: out={text_out_leaks}, "
            f"in={text_in_leaks}"
        )
        print(
            f"  [FAIL] src/text/ firewall violations: out={text_out_leaks}, "
            f"in={text_in_leaks}"
        )
    else:
        print(
            "  [OK]   src/text/ firewall enforced "
            "(depends only on common/base; isolated from common/types, storage/txn/catalog, columnar/vector_index, parser/binder)"
        )



def check_storage_txn_catalog(g: DepGraph, failures: list[str]) -> None:
    """Rules 2e-2g: Enforce RocksDB Pimpl, lower-layer DAG, and Protobuf/JSON isolation."""
    cpp_rels = g.cpp_rels
    known_headers = g.known_headers
    memo_local = g.memo_local
    memo_sys = g.memo_sys
    direct_local = g.direct_local
    tests_root = TESTS_ROOT

    # 2e. `<rocksdb/...>` is strictly isolated inside `storage/rocks_engine{,_io,_range}.cpp`,
    #     `storage/storage_perf.cpp`, private `storage/rocks_engine_internal.hpp`, and
    #     test-only `storage/rocks_engine_test_access.hpp`, and `src/` outside
    #     `storage/rocks_engine.cpp` must never include `storage/rocks_engine_test_access.hpp`.
    #     `src/execution/` must also never include `storage/rocks_engine.hpp`.
    rocksdb_cpp_leaks = sorted(
        cpp
        for cpp in cpp_rels
        if cpp not in ROCKSDB_CPP_ALLOWLIST
        and any(inc.startswith("rocksdb/") for inc in memo_sys[cpp])
    )
    rocksdb_hpp_leaks = sorted(
        rel
        for rel in known_headers
        if rel not in ROCKSDB_HPP_ALLOWLIST
        and any(inc.startswith("rocksdb/") for inc in memo_sys[rel])
    )
    test_access_leaks = sorted(
        rel
        for rel, incs in memo_local.items()
        if rel != "storage/rocks_engine.cpp"
        and "storage/rocks_engine_test_access.hpp" in incs
    )
    exec_rocks_engine = sorted(
        rel
        for rel, incs in memo_local.items()
        if rel.startswith("execution/") and "storage/rocks_engine.hpp" in incs
    )
    if rocksdb_cpp_leaks or rocksdb_hpp_leaks or test_access_leaks or exec_rocks_engine:
        failures.append(
            f"RocksDB firewall violation: cpp_leaks={rocksdb_cpp_leaks}, "
            f"hpp_leaks={rocksdb_hpp_leaks}, test_access_leaks={test_access_leaks}, "
            f"exec_rocks_engine={exec_rocks_engine}"
        )
        print(
            f"  [FAIL] RocksDB firewall violation: "
            f"{rocksdb_cpp_leaks + rocksdb_hpp_leaks + test_access_leaks + exec_rocks_engine}"
        )
    else:
        print(
            "  [OK]   <rocksdb/...> is strictly confined to storage/{rocks_engine*,storage_perf}.cpp "
            "(zero leaks across src/ headers, execution/, or rocks_engine_test_access.hpp)"
        )

    # 2f. Lower-layer acyclic boundaries enforced at header level:
    #       storage/ -> common/{base,types,obs}/ only
    #                   (+ common/vector/ strictly in storage/scan_predicate.*)
    #       txn/     -> common/{base,types,obs}/, runtime/, storage/ only
    #       catalog/ -> common/{base,types,obs}/, runtime/, storage/, txn/ only
    lower_layer_rules = [
        (
            "storage",
            {"common/base", "common/types", "common/obs", "storage"},
        ),
        (
            "txn",
            {
                "common/base",
                "common/types",
                "common/obs",
                "runtime",
                "storage",
                "txn",
            },
        ),
        (
            "catalog",
            {
                "common/base",
                "common/types",
                "common/obs",
                "runtime",
                "storage",
                "txn",
                "catalog",
            },
        ),
    ]
    storage_vector_allowlist = {
        "storage/scan_predicate.hpp",
        "storage/scan_predicate.cpp",
    }
    for layer, allowed_mods in lower_layer_rules:
        upward = sorted(
            f"{rel} -> {inc}"
            for rel, incs in memo_local.items()
            if rel.startswith(f"{layer}/")
            for inc in incs
            if module_of(inc) in DOMAIN_MODULES
            and module_of(inc) not in allowed_mods
            and not (
                rel in storage_vector_allowlist
                and module_of(inc) == "common/vector"
            )
        )
        if upward:
            failures.append(f"src/{layer}/ has upward includes: {upward}")
            print(f"  [FAIL] src/{layer}/ upward leaks: {upward}")
        else:
            print(f"  [OK]   src/{layer}/ has zero upward module includes")

    # 2g. Protobuf isolation: `.pb.h` and `<google/protobuf/...>` are strictly
    #     confined to `catalog/catalog_codec.cpp`, `columnar/pax_encoder.cpp`,
    #     and `columnar/columnar_manifest.cpp`, and `nlohmann` is deleted from
    #     both `src/` and `tests/`.
    proto_leaks = sorted(
        rel
        for rel in direct_local
        if rel not in PROTOBUF_CPP_ALLOWLIST
        and (
            any(inc.endswith(".pb.h") for inc in memo_local[rel])
            or any(inc.startswith("google/protobuf/") for inc in memo_sys[rel])
        )
    )
    if proto_leaks:
        failures.append(f"Protobuf headers leaked outside allowlisted codecs: {proto_leaks}")
        print(f"  [FAIL] Protobuf header leaks: {proto_leaks}")
    else:
        print(
            "  [OK]   Protobuf headers (.pb.h / google/protobuf) confined to "
            "catalog/catalog_codec.cpp and columnar/{pax_encoder,columnar_manifest}.cpp"
        )

    nlohmann_leaks: list[str] = []
    tests_root = REPO_ROOT / "tests"
    scan_roots = [SRC_ROOT] + ([tests_root] if tests_root.exists() else [])
    for root in scan_roots:
        for ext in ("*.hpp", "*.cpp"):
            for path in sorted(root.rglob(ext)):
                loc_incs, sys_incs = parse_includes(path)
                if any("nlohmann" in inc for inc in loc_incs + sys_incs):
                    nlohmann_leaks.append(path.relative_to(REPO_ROOT).as_posix())
    if nlohmann_leaks:
        failures.append(f"Removed nlohmann-json still included by: {nlohmann_leaks}")
        print(f"  [FAIL] nlohmann includes found: {nlohmann_leaks}")
    else:
        print("  [OK]   zero nlohmann-json includes across src/ and tests/")



def check_dead_headers_and_module_bounds(g: DepGraph, failures: list[str]) -> None:
    """Rules 2h-2j: Ban deleted dead headers and isolate ddl/, stats/, and wire/."""
    memo_local = g.memo_local
    direct_local = g.direct_local

    # 2h. Removed dead headers must not reappear in includes (across src/,
    #     tests/, and benchmarks/) or on disk.
    dead_headers = {
        "binder/functions/builtin_binders.hpp",
        "binder/functions/function_bind_helpers.hpp",
        "catalog/ddl_types.hpp",
        "columnar/columnar_scan_session.hpp",
        "columnar/table_scan_session.hpp",
        "common/shared_gate.hpp",
        "execution/functions/builtin_kernels.hpp",
        "execution/functions/function_eval_helpers.hpp",
        "execution/memory_manager.hpp",
        "execution/range_split_utils.hpp",
        "execution/row_store_scan_session.hpp",
        "optimizer/const_eval.hpp",
        "planner/physical_lowering_helpers.hpp",
        "planner/planner.hpp",
        "server/stats_analyzer.hpp",
        "server/worker_pool.hpp",
        "server/wire/worker_pool.hpp",
        "txn/txn_types.hpp",
    }
    dead_refs = [
        f"src/{rel} -> {inc}"
        for rel, incs in direct_local.items()
        for inc in incs
        if inc in dead_headers
    ]
    for extra_root in (REPO_ROOT / "tests", REPO_ROOT / "benchmarks"):
        if not extra_root.exists():
            continue
        for path in sorted(extra_root.rglob("*")):
            if not path.is_file() or path.suffix not in {".hpp", ".cpp", ".h", ".cc"}:
                continue
            loc_incs, _ = parse_includes(path)
            for inc in loc_incs:
                if inc in dead_headers:
                    rel = path.relative_to(REPO_ROOT).as_posix()
                    dead_refs.append(f"{rel} -> {inc}")
    dead_files = sorted(
        hdr for hdr in dead_headers if (SRC_ROOT / hdr).exists()
    )
    if dead_refs or dead_files:
        failures.append(
            f"Deleted legacy headers still present: refs={dead_refs}, files={dead_files}"
        )
        print(f"  [FAIL] deleted headers still present: refs={dead_refs}, files={dead_files}")
    else:
        print(
            "  [OK]   zero references (src/tests/benchmarks) or leftover files "
            "for deleted dead headers"
        )

    # 2i. `src/ddl/` and `src/execution/stats/` module isolation:
    #     - `src/ddl/` must have ZERO transitive `server/` or PG wire includes.
    #     - `src/execution/stats/` must have ZERO transitive `server/` or
    #       `optimizer/` includes.
    ddl_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("ddl/")
        for inc in incs
        if inc.startswith("server/") or "wire/" in inc or "pg_wire" in inc
    )
    if ddl_leaks:
        failures.append(f"src/ddl/ leaks server/wire headers: {ddl_leaks}")
        print(f"  [FAIL] src/ddl/ server/wire leaks: {ddl_leaks}")
    else:
        print("  [OK]   src/ddl/ has zero transitive server/ or wire includes")

    stats_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("execution/stats/")
        for inc in incs
        if inc.startswith("server/") or inc.startswith("optimizer/")
    )
    if stats_leaks:
        failures.append(f"src/execution/stats/ leaks server/optimizer headers: {stats_leaks}")
        print(f"  [FAIL] src/execution/stats/ leaks: {stats_leaks}")
    else:
        print("  [OK]   src/execution/stats/ has zero transitive server/ or optimizer/ includes")

    # 2j. `server/wire/` isolation:
    #     Only `src/server/wire/*` and `src/main.cpp` may transitively include
    #     any `server/wire/*` header. All non-wire `src/server/*` files (and
    #     every lower layer) must stay 100% protocol-agnostic.
    wire_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if not rel.startswith("server/wire/") and rel != "main.cpp"
        for inc in incs
        if inc.startswith("server/wire/")
    )
    if wire_leaks:
        failures.append(f"server/wire/* leaked outside src/server/wire/ and main.cpp: {wire_leaks}")
        print(f"  [FAIL] server/wire/ isolation violations: {wire_leaks}")
    else:
        print("  [OK]   server/wire/* is strictly confined to src/server/wire/ and src/main.cpp")



def check_wire_session_and_exec_bounds(g: DepGraph, failures: list[str]) -> None:
    """Rules 2k-2m: Confine <asio/...>, session_internal.hpp, and exec frontend bans."""
    memo_local = g.memo_local
    memo_sys = g.memo_sys
    direct_local = g.direct_local

    # 2k. `<asio/...>` strict confinement:
    #     Transitive `<asio/...>` includes are confined strictly to the async
    #     wire runtime files inside `src/server/wire/` (`pg_wire_async.hpp`,
    #     `pg_wire.cpp`, `pg_connection.{hpp,cpp}`, `pg_server.cpp`) — zero
    #     leakage into `Session`, `Database`, `ResourceScheduler`,
    #     `CooperativeScheduler`, `pg_server.hpp`, or `main.cpp`.
    asio_allowlist = {
        "server/wire/pg_wire_async.hpp",
        "server/wire/pg_wire.cpp",
        "server/wire/pg_connection.hpp",
        "server/wire/pg_connection_internal.hpp",
        "server/wire/pg_connection.cpp",
        "server/wire/pg_connection_copy_notify.cpp",
        "server/wire/pg_server.cpp",
    }
    asio_leaks = sorted(
        rel
        for rel, sys_incs in memo_sys.items()
        if rel not in asio_allowlist
        and any(inc == "asio.hpp" or inc.startswith("asio/") for inc in sys_incs)
    )
    if asio_leaks:
        failures.append(f"<asio/...> leaked outside async wire files: {asio_leaks}")
        print(f"  [FAIL] <asio/...> confinement violations: {asio_leaks}")
    else:
        print("  [OK]   <asio/...> is strictly confined to src/server/wire/ async files")

    # 2l. `server/session_internal.hpp` privacy: `session_internal.hpp` must
    #     NEVER be included by `session.hpp`, any `server/wire/*` file, or any
    #     file outside `server/`.
    session_internal_leaks = sorted(
        f"src/{rel}"
        for rel, incs in memo_local.items()
        if "server/session_internal.hpp" in incs
        and (
            rel == "server/session.hpp"
            or rel.startswith("server/wire/")
            or not rel.startswith("server/")
        )
    )
    for extra_root in (REPO_ROOT / "tests", REPO_ROOT / "benchmarks"):
        if not extra_root.exists():
            continue
        for path in sorted(extra_root.rglob("*")):
            if not path.is_file() or path.suffix not in {".hpp", ".cpp", ".h", ".cc"}:
                continue
            local_incs, sys_incs = parse_includes(path)
            trans_incs: set[str] = set(local_incs)
            for inc in local_incs:
                trans_incs.update(memo_local.get(inc, ()))
            if (
                "server/session_internal.hpp" in trans_incs
                or "server/session_internal.hpp" in sys_incs
            ):
                session_internal_leaks.append(path.relative_to(REPO_ROOT).as_posix())
    session_internal_leaks.sort()
    if session_internal_leaks:
        failures.append(
            f"Server header privacy violation: session_internal_leaks={session_internal_leaks}"
        )
        print(
            f"  [FAIL] Server header privacy violations: {session_internal_leaks}"
        )
    else:
        print(
            "  [OK]   server/session_internal.hpp is private to non-wire src/server/"
        )

    # 2m. `src/execution/` must never include `parser/parser.hpp` or
    #     `binder/binder.hpp` (FK cascade & runtime expression trees are
    #     pre-bound during Binder / DDL rather than re-parsed at runtime).
    exec_frontend_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("execution/")
        for inc in incs
        if inc in {"parser/parser.hpp", "binder/binder.hpp"}
    )
    if exec_frontend_leaks:
        failures.append(
            f"src/execution/ includes parser/binder headers: {exec_frontend_leaks}"
        )
        print(f"  [FAIL] src/execution/ parser/binder leaks: {exec_frontend_leaks}")
    else:
        print(
            "  [OK]   src/execution/ has zero transitive parser/parser.hpp or "
            "binder/binder.hpp includes"
        )



def check_tls_posix_and_rtti_hygiene(g: DepGraph, failures: list[str]) -> None:
    """Rules 2n-2p: Enforce zero session TLS, SpillEngine POSIX firewall, and zero RTTI."""
    all_files = g.all_files
    tests_root = TESTS_ROOT

    # 2n. Zero session/query `thread_local` globals across `src/`:
    #     - Deleted TLS RAII guards (`ScopedCatalogTxnView`, `ScopedSearchPath`,
    #       `ScopedTimeZone`, `ScopedViewExpandState`) and `CurrentTimeZone(`
    #       must never reappear in code.
    #     - Every `thread_local` keyword in non-comment code across `src/` is
    #       confined to the strict mechanical runtime/PRNG/scratch allowlist.
    forbidden_tls_re = re.compile(
        r"\b(?:ScopedCatalogTxnView|ScopedSearchPath|ScopedTimeZone|"
        r"ScopedViewExpandState)\b|\bCurrentTimeZone\s*\("
    )
    thread_local_re = re.compile(r"\bthread_local\b")
    tls_allowlist = {
        "common/obs/blocking_wait_scope.cpp",
        "runtime/cooperative_scheduler.cpp",
        "common/types/jsonb_codec.cpp",
        # Mechanical thread-local GEOSContextHandle_t scratch handle only
        # (zero session/query state; strictly confined to geometry_geos.cpp).
        "common/types/geometry_geos.cpp",
        # Purely diagnostic correlation metadata (`LogContext`: conn_id/txn_id/
        # qid/tier); never alters SQL execution semantics or query correctness.
        "common/obs/logging.cpp",
        "function/builtins/bytea_uuid.cpp",
        "function/builtins/math.cpp",
    }
    forbidden_tls_hits: list[str] = []
    unexpected_tls_files: set[str] = set()

    for path in all_files:
        rel = path.relative_to(SRC_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        # Strip `/* ... */` block comments and `// ...` line comments before
        # scanning so doc comments explaining why TLS was removed do not
        # trigger false positives.
        code = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        for lineno, raw_line in enumerate(code.splitlines(), 1):
            line = re.sub(r"//.*", "", raw_line)
            if forbidden_tls_re.search(line):
                forbidden_tls_hits.append(f"src/{rel}:{lineno}")
            if thread_local_re.search(line) and rel not in tls_allowlist:
                unexpected_tls_files.add(rel)

    if tests_root.exists():
        for ext in ("*.hpp", "*.cpp"):
            for path in sorted(tests_root.rglob(ext)):
                rel = path.relative_to(REPO_ROOT).as_posix()
                text = path.read_text(encoding="utf-8", errors="replace")
                code = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
                for lineno, raw_line in enumerate(code.splitlines(), 1):
                    line = re.sub(r"//.*", "", raw_line)
                    if forbidden_tls_re.search(line):
                        forbidden_tls_hits.append(f"{rel}:{lineno}")

    if forbidden_tls_hits or unexpected_tls_files:
        failures.append(
            f"Session/execution TLS violation: forbidden={forbidden_tls_hits}, "
            f"unexpected_thread_local={sorted(unexpected_tls_files)}"
        )
        print(
            f"  [FAIL] TLS firewall violations: "
            f"forbidden={forbidden_tls_hits}, unexpected={sorted(unexpected_tls_files)}"
        )
    else:
        print(
            "  [OK]   zero session/query TLS guards and all thread_local uses "
            "confined to the mechanical allowlist"
        )

    # 2o. Unified `TempBlockManager` spill I/O firewall: `src/ddl/` and
    #     `src/execution/` must never call raw POSIX `::open`, `::lseek`,
    #     `::pread`, or `::pwrite` directly (all temporary spill I/O routes
    #     through `TempBlockManager`).
    raw_posix_io_re = re.compile(r"::(?:open|lseek|pread|pwrite)\s*\(")
    raw_posix_hits: list[str] = []
    for path in all_files:
        rel = path.relative_to(SRC_ROOT).as_posix()
        if not (rel.startswith("ddl/") or rel.startswith("execution/")):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        code = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        for lineno, raw_line in enumerate(code.splitlines(), 1):
            line = re.sub(r"//.*", "", raw_line)
            if raw_posix_io_re.search(line):
                raw_posix_hits.append(f"{rel}:{lineno}")

    if raw_posix_hits:
        failures.append(
            f"Raw POSIX spill I/O in ddl/ or execution/: {raw_posix_hits}"
        )
        print(f"  [FAIL] raw POSIX spill I/O violations: {raw_posix_hits}")
    else:
        print(
            "  [OK]   src/ddl/ and src/execution/ have zero raw POSIX "
            "::open/::lseek/::pread/::pwrite calls"
        )

    # 2p. Zero RTTI `dynamic_cast<` in non-comment code across `src/`:
    #     parallel sinks use `ParallelSinkBase<Derived, SinkKind>` and
    #     sources use explicit virtual hooks.
    dynamic_cast_re = re.compile(r"\bdynamic_cast\s*<")
    dynamic_cast_hits: list[str] = []
    for path in all_files:
        rel = path.relative_to(SRC_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        code = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        for lineno, raw_line in enumerate(code.splitlines(), 1):
            line = re.sub(r"//.*", "", raw_line)
            if dynamic_cast_re.search(line):
                dynamic_cast_hits.append(f"{rel}:{lineno}")

    if dynamic_cast_hits:
        failures.append(f"RTTI dynamic_cast found in src/: {dynamic_cast_hits}")
        print(f"  [FAIL] dynamic_cast violations: {dynamic_cast_hits}")
    else:
        print("  [OK]   zero dynamic_cast<...> uses across src/")



def check_pipeline_and_window_firewalls(g: DepGraph, failures: list[str]) -> None:
    """Rules 2q-2s: Isolate pipeline_builder, pipeline headers, and window internals."""
    memo_local = g.memo_local
    direct_local = g.direct_local

    # 2q. `execution/pipeline_builder_internal.hpp` is strictly private to
    #     `src/execution/pipeline_builder*.cpp`.
    pb_internal_leaks = sorted(
        rel
        for rel, incs in memo_local.items()
        if "execution/pipeline_builder_internal.hpp" in incs
        and not (rel.startswith("execution/pipeline_builder") and rel.endswith(".cpp"))
    )
    if pb_internal_leaks:
        failures.append(
            f"execution/pipeline_builder_internal.hpp leaked outside pipeline_builder*.cpp: "
            f"{pb_internal_leaks}"
        )
        print(f"  [FAIL] pipeline_builder_internal.hpp leaks: {pb_internal_leaks}")
    else:
        print(
            "  [OK]   execution/pipeline_builder_internal.hpp is private to "
            "src/execution/pipeline_builder*.cpp"
        )

    # 2r. `execution/pipeline.hpp` and `execution/pipeline_driver.hpp` must have
    #     ZERO transitive includes of umbrella `execution/operator.hpp` or any
    #     concrete `execution/operators/*` header; and `pipeline_builder*.{hpp,cpp}`
    #     must never include umbrella `execution/operator.hpp`.
    pipeline_hdr_leaks: list[str] = []
    for hdr in ("execution/pipeline.hpp", "execution/pipeline_driver.hpp"):
        for inc in sorted(memo_local.get(hdr, set())):
            if inc == "execution/operator.hpp" or inc.startswith("execution/operators/"):
                pipeline_hdr_leaks.append(f"{hdr} -> {inc}")
    for rel, incs in sorted(memo_local.items()):
        if rel.startswith("execution/pipeline_builder") and "execution/operator.hpp" in incs:
            pipeline_hdr_leaks.append(f"{rel} -> execution/operator.hpp")

    if pipeline_hdr_leaks:
        failures.append(f"Pipeline header isolation violations: {pipeline_hdr_leaks}")
        print(f"  [FAIL] pipeline header isolation violations: {pipeline_hdr_leaks}")
    else:
        print(
            "  [OK]   pipeline.hpp & pipeline_driver.hpp have zero operator.hpp / "
            "operators/* includes (and pipeline_builder* avoids umbrella operator.hpp)"
        )

    # 2s. Unified Window `TempBlockManager` isolation & internal header privacy:
    #     - `execution/operators/window_internal.hpp` is strictly private to
    #       `src/execution/operators/window*.cpp`.
    #     - `execution/operators/window_operator.hpp` and all
    #       `src/execution/operators/window*.cpp` files have ZERO transitive
    #       includes of legacy `txn/spill_store.hpp`.
    window_internal_leaks = sorted(
        rel
        for rel, incs in memo_local.items()
        if "execution/operators/window_internal.hpp" in incs
        and not (
            rel.startswith("execution/operators/window") and rel.endswith(".cpp")
        )
    )
    window_spill_store_leaks = sorted(
        rel
        for rel, incs in memo_local.items()
        if (
            rel == "execution/operators/window_operator.hpp"
            or (
                rel.startswith("execution/operators/window")
                and rel.endswith(".cpp")
            )
        )
        and "txn/spill_store.hpp" in incs
    )
    if window_internal_leaks or window_spill_store_leaks:
        failures.append(
            f"Window isolation violations: internal_leaks={window_internal_leaks}, "
            f"spill_store_leaks={window_spill_store_leaks}"
        )
        print(
            f"  [FAIL] window isolation violations: "
            f"internal_leaks={window_internal_leaks}, "
            f"spill_store_leaks={window_spill_store_leaks}"
        )
    else:
        print(
            "  [OK]   window_internal.hpp is private to window*.cpp and "
            "window_operator.hpp / window*.cpp have zero txn/spill_store.hpp includes"
        )



def check_hash_operator_and_spill_firewalls(g: DepGraph, failures: list[str]) -> None:
    """Rule 2t: Isolate HashJoin/HashAgg internals and ban SequentialSpillFile."""
    all_files = g.all_files
    direct_local = g.direct_local
    memo_local = g.memo_local
    test_paths = g.test_paths

    # 2t. HashJoin / HashAgg internal header privacy, SequentialSpillFile
    #     retirement, and non-txn execution isolation from `txn/spill_store.hpp`:
    #     - `execution/operators/hash_join_internal.hpp` is strictly private to
    #       `src/execution/operators/hash_join*.cpp`.
    #     - `execution/operators/hash_agg_internal.hpp` is strictly private to
    #       `src/execution/operators/hash_agg*.cpp`.
    #     - Zero non-comment references to retired `SequentialSpillFile` across
    #       `src/` and `tests/`.
    #     - `execution/spill_partition_set.hpp` and every `src/execution/` file
    #       that does NOT transitively include `txn/txn.hpp` has ZERO transitive
    #       `txn/spill_store.hpp` includes (zero allowlist exemptions).
    #     - Direct `#include "txn/spill_store.hpp"` inside `src/execution/` is
    #       forbidden everywhere (zero allowlist exemptions).
    hj_owner_re = re.compile(r"execution/operators/hash_join[^/]*\.cpp")
    ha_owner_re = re.compile(r"execution/operators/hash_agg[^/]*\.cpp")
    hj_internal_leaks = sorted(
        rel
        for rel, incs in memo_local.items()
        if "execution/operators/hash_join_internal.hpp" in incs
        and not hj_owner_re.fullmatch(rel)
    )
    ha_internal_leaks = sorted(
        rel
        for rel, incs in memo_local.items()
        if "execution/operators/hash_agg_internal.hpp" in incs
        and not ha_owner_re.fullmatch(rel)
    )

    for path in test_paths:
        rel = path.relative_to(REPO_ROOT).as_posix()
        local_incs, _ = parse_includes(path)
        if "execution/operators/hash_join_internal.hpp" in local_incs:
            hj_internal_leaks.append(rel)
        if "execution/operators/hash_agg_internal.hpp" in local_incs:
            ha_internal_leaks.append(rel)
    hj_internal_leaks.sort()
    ha_internal_leaks.sort()

    seq_spill_re = re.compile(r"SequentialSpillFile")
    comment_re = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
    seq_spill_hits: list[str] = []
    scan_paths = list(all_files) + test_paths
    for path in scan_paths:
        rel = path.relative_to(REPO_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        code = comment_re.sub(lambda m: "\n" * m.group(0).count("\n"), text)
        for lineno, line in enumerate(code.splitlines(), 1):
            if seq_spill_re.search(line):
                seq_spill_hits.append(f"{rel}:{lineno}")

    exec_nontxn_spill_leaks = sorted(
        rel
        for rel, incs in memo_local.items()
        if rel.startswith("execution/")
        and "txn/spill_store.hpp" in incs
        and (rel == "execution/spill_partition_set.hpp" or "txn/txn.hpp" not in incs)
    )

    exec_direct_spill_leaks = sorted(
        rel
        for rel, incs in direct_local.items()
        if rel.startswith("execution/") and "txn/spill_store.hpp" in incs
    )

    if (
        hj_internal_leaks
        or ha_internal_leaks
        or seq_spill_hits
        or exec_nontxn_spill_leaks
        or exec_direct_spill_leaks
    ):
        failures.append(
            "Hash operator / SequentialSpillFile isolation violations: "
            f"hj_internal_leaks={hj_internal_leaks}, "
            f"ha_internal_leaks={ha_internal_leaks}, "
            f"seq_spill_hits={seq_spill_hits}, "
            f"exec_nontxn_spill_leaks={exec_nontxn_spill_leaks}, "
            f"exec_direct_spill_leaks={exec_direct_spill_leaks}"
        )
        print(
            "  [FAIL] hash operator / SequentialSpillFile isolation violations: "
            f"hj_internal={hj_internal_leaks}, ha_internal={ha_internal_leaks}, "
            f"seq_spill={seq_spill_hits}, nontxn_spill={exec_nontxn_spill_leaks}, "
            f"direct_spill={exec_direct_spill_leaks}"
        )
    else:
        print(
            "  [OK]   hash_join_internal.hpp / hash_agg_internal.hpp are private, "
            "zero SequentialSpillFile in src/ & tests/, and non-txn execution "
            "has zero txn/spill_store.hpp leaks"
        )



def check_modular_isolation_2u(g: DepGraph, failures: list[str]) -> None:
    """Rule 2u: Enforce function/, parser/, binder/, optimizer/, and value_internal bounds."""
    memo_local = g.memo_local
    memo_sys = g.memo_sys
    direct_local = g.direct_local
    test_paths = g.test_paths

    # 2u. Function, Parser, Binder & Optimizer modular isolation:
    #     - `src/function/`: zero transitive includes outside
    #       `{common/*, storage, txn, catalog, function}`, and zero `<rocksdb/...>`
    #       or `<asio/...>` includes (completely decoupled from parser, binder,
    #       planner, optimizer, execution, ddl, server).
    #     - `src/parser/`: zero transitive includes outside
    #       `{common/base, common/types, parser}`, and `<pg_query.h>` strictly
    #       confined to `src/parser/`.
    #     - `src/binder/`: zero transitive includes of
    #       `{planner, optimizer, execution, ddl, server}`.
    #     - `src/optimizer/`: zero transitive includes of `execution/`.
    #     - `common/types/value_internal.hpp` strictly private to
    #       `src/common/types/value*.cpp`.
    #     - Zero references to deleted `execution/memory_manager.hpp` in `tests/`.
    function_allowed_mods = {
        "common/obs",
        "common/vector",
        "notify",
        "text",
        "runtime",
        "storage",
        "txn",
        "catalog",
        "function",
    }
    function_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("function/")
        for inc in incs
        if module_of(inc) in DOMAIN_MODULES
        and module_of(inc) not in function_allowed_mods
    )
    function_sys_leaks = sorted(
        f"{rel} -> <{inc}>"
        for rel, incs in memo_sys.items()
        if rel.startswith("function/")
        for inc in incs
        if inc.startswith("rocksdb/") or inc.startswith("asio/")
    )
    retired_func_paths = sorted(
        p
        for p in (
            "binder/functions",
            "execution/functions",
            "function/builtin_function_metadata.cpp",
        )
        if (SRC_ROOT / p).exists()
    )
    fn_private_rules = FUNCTION_PRIVATE_RULES
    function_private_leaks = sorted(
        f"{rel} -> {hdr}"
        for hdr, owner_re in fn_private_rules
        for rel, incs in memo_local.items()
        if hdr in incs and rel != hdr and not owner_re.fullmatch(rel)
    )
    parser_forbidden = PARSER_FORBIDDEN_MODULES
    parser_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("parser/")
        for inc in incs
        if module_of(inc) in parser_forbidden
    )
    pg_query_leaks = sorted(
        rel
        for rel in direct_local
        if not rel.startswith("parser/")
        and any(
            inc in {"pg_query.h", "pg_query.pb-c.h"}
            or inc.endswith("/pg_query.h")
            or inc.endswith("/pg_query.pb-c.h")
            for inc in (memo_sys.get(rel, set()) | memo_local.get(rel, set()))
        )
    )
    binder_forbidden = BINDER_FORBIDDEN_MODULES
    binder_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("binder/")
        for inc in incs
        if module_of(inc) in binder_forbidden
    )
    optimizer_exec_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("optimizer/")
        for inc in incs
        if inc.startswith("execution/")
    )
    val_owner_re = re.compile(r"common/types/value[^/]*\.cpp")
    val_internal_leaks = sorted(
        rel
        for rel, incs in memo_local.items()
        if "common/types/value_internal.hpp" in incs and not val_owner_re.fullmatch(rel)
    )
    mem_mgr_test_leaks = sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in test_paths
        if "execution/memory_manager.hpp" in parse_includes(path)[0]
    )

    if (
        function_leaks
        or function_sys_leaks
        or retired_func_paths
        or function_private_leaks
        or parser_leaks
        or pg_query_leaks
        or binder_leaks
        or optimizer_exec_leaks
        or val_internal_leaks
        or mem_mgr_test_leaks
    ):
        failures.append(
            "Modular isolation (Rule 2u) violations: "
            f"function={function_leaks}, function_sys={function_sys_leaks}, "
            f"retired_func_paths={retired_func_paths}, "
            f"function_private={function_private_leaks}, "
            f"parser={parser_leaks}, pg_query={pg_query_leaks}, "
            f"binder={binder_leaks}, optimizer_exec={optimizer_exec_leaks}, "
            f"value_internal={val_internal_leaks}, "
            f"mem_mgr_tests={mem_mgr_test_leaks}"
        )
        print(
            "  [FAIL] Rule 2u modular isolation violations: "
            f"function={function_leaks}, function_sys={function_sys_leaks}, "
            f"retired_func_paths={retired_func_paths}, "
            f"function_private={function_private_leaks}, "
            f"parser={parser_leaks}, pg_query={pg_query_leaks}, "
            f"binder={binder_leaks}, optimizer_exec={optimizer_exec_leaks}, "
            f"value_internal={val_internal_leaks}, "
            f"mem_mgr_tests={mem_mgr_test_leaks}"
        )
    else:
        print(
            "  [OK]   function/ (self-contained, private headers & retired split dirs), "
            "parser/ (<pg_query.h>), binder/, and optimizer/ (zero execution/) "
            "isolation + value_internal.hpp privacy enforced"
        )



def check_plan_and_execution_firewalls(g: DepGraph, failures: list[str]) -> None:
    """Rule 2v: Enforce pure src/plan/ IR and src/execution/ compile firewall."""
    memo_local = g.memo_local

    # 2v. Pure Plan IR (`src/plan/`) & execution compile firewall:
    #     - Retired `src/planner/` directory must not exist on disk.
    #     - `src/execution/`: zero transitive includes of `binder/`, `parser/`,
    #       `optimizer/`, `ddl/`, or `server/`.
    #     - `src/plan/` (`rocksql_core`): zero transitive includes of `binder/`,
    #       `parser/`, `optimizer/`, `execution/`, `ddl/`, or `server/`.
    retired_planner_exists = (SRC_ROOT / "planner").exists()
    exec_forbidden_mods = {"binder", "parser", "optimizer", "ddl", "server"}
    exec_firewall_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("execution/")
        for inc in incs
        if module_of(inc) in exec_forbidden_mods
    )

    plan_forbidden_mods = {
        "binder",
        "parser",
        "optimizer",
        "execution",
        "ddl",
        "server",
    }
    plan_firewall_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("plan/")
        for inc in incs
        if module_of(inc) in plan_forbidden_mods
    )

    if retired_planner_exists or exec_firewall_leaks or plan_firewall_leaks:
        failures.append(
            "Plan IR / execution firewall (Rule 2v) violations: "
            f"retired_planner_dir={retired_planner_exists}, "
            f"execution={exec_firewall_leaks}, plan={plan_firewall_leaks}"
        )
        print(
            "  [FAIL] Rule 2v plan/execution firewall violations: "
            f"retired_planner_dir={retired_planner_exists}, "
            f"execution={exec_firewall_leaks}, plan={plan_firewall_leaks}"
        )
    else:
        print(
            "  [OK]   src/plan/ (pure binder-free IR) and src/execution/ compile "
            "firewall enforced (src/planner/ retired; zero binder/parser/optimizer leaks)"
        )



def check_test_hygiene(g: DepGraph, failures: list[str]) -> None:
    """Rule 2w: Enforce test naming hygiene and subsystem unit-binary isolation."""
    tests_root = TESTS_ROOT
    comment_re = COMMENT_RE

    # 2w. Test hygiene & subsystem unit-binary header isolation:
    #     - Zero `phase\d` (case-insensitive) source filenames under
    #       `tests/{unit,integration,e2e}/` (source files `.cpp`/`.hpp`/`.py`
    #       only, skipping `__pycache__`).
    #     - Zero `phase\d` (case-insensitive) in C++ `TEST(?:_F|_P)?(...)`
    #       suite or case names across `tests/{unit,integration}/*.cpp`
    #       (naturally preserves domain terms such as `TwoPhaseAnalyze...`),
    #       and zero `phase\d` in Python `def`/`class` names under
    #       `tests/e2e/*.py`.
    #     - Dynamic `CMakeLists.txt` target header-isolation enforcement across
    #       all four non-wire subsystem unit binaries:
    #         * `rocksql_storage_txn_tests`
    #         * `rocksql_execution_tests`
    #         * `rocksql_frontend_opt_tests`
    #         * `rocksql_engine_unit_tests` (zero `asio` includes)
    phase_num_re = re.compile(r"phase\d", re.IGNORECASE)
    gtest_decl_re = re.compile(
        r"\bTEST(?:_F|_P)?\s*\(\s*([^,\s]+)\s*,\s*([^)\s]+)",
        re.DOTALL,
    )
    py_decl_re = re.compile(r"^\s*(?:def|class)\s+([A-Za-z0-9_]+)", re.MULTILINE)

    test_phase_filename_hits: list[str] = []
    test_phase_ident_hits: list[str] = []

    for subdir in ("unit", "integration", "e2e"):
        tier_dir = tests_root / subdir
        if not tier_dir.exists():
            continue

        for path in sorted(tier_dir.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix not in {".cpp", ".hpp", ".py"}:
                continue

            rel = path.relative_to(REPO_ROOT).as_posix()
            if phase_num_re.search(path.name):
                test_phase_filename_hits.append(rel)

            if subdir in {"unit", "integration"} and path.suffix == ".cpp":
                text = path.read_text(encoding="utf-8", errors="replace")
                code = comment_re.sub(
                    lambda m: "\n" * m.group(0).count("\n"), text
                )
                for match in gtest_decl_re.finditer(code):
                    suite_name, case_name = match.group(1), match.group(2)
                    if phase_num_re.search(suite_name) or phase_num_re.search(
                        case_name
                    ):
                        test_phase_ident_hits.append(
                            f"{rel}: {suite_name}.{case_name}"
                        )
            elif subdir == "e2e" and path.suffix == ".py":
                text = path.read_text(encoding="utf-8", errors="replace")
                for match in py_decl_re.finditer(text):
                    ident = match.group(1)
                    if phase_num_re.search(ident):
                        test_phase_ident_hits.append(f"{rel}: {ident}")

    # Parse isolated unit test targets dynamically from `CMakeLists.txt` so
    # newly added TUs are automatically checked and missing/empty targets fail.
    # Each entry maps target_name -> (forbidden_modules, forbidden_headers, forbid_asio).
    cmake_path = REPO_ROOT / "CMakeLists.txt"
    unit_target_rules = UNIT_TARGET_RULES

    unit_target_missing: list[str] = []
    unit_target_header_leaks: list[str] = []

    for target_name, (
        forbidden_mods,
        forbidden_hdrs,
        forbid_asio,
    ) in unit_target_rules.items():
        sources = parse_cmake_executable_sources(cmake_path, target_name)
        if not sources:
            unit_target_missing.append(target_name)
            continue

        for rel_src in sources:
            src_path = REPO_ROOT / rel_src
            if not src_path.is_file():
                unit_target_missing.append(f"{target_name}:{rel_src}")
                continue

            tu_closure, tu_sys_closure = _collect_test_tu_closures(src_path, g)
            for inc in sorted(tu_closure):
                if module_of(inc) in forbidden_mods or inc in forbidden_hdrs:
                    unit_target_header_leaks.append(
                        f"{target_name} ({rel_src}) -> {inc}"
                    )

            if forbid_asio:
                for inc in sorted(tu_closure | tu_sys_closure):
                    if inc == "asio.hpp" or inc.startswith("asio/"):
                        unit_target_header_leaks.append(
                            f"{target_name} ({rel_src}) -> {inc}"
                        )

    if (
        test_phase_filename_hits
        or test_phase_ident_hits
        or unit_target_missing
        or unit_target_header_leaks
    ):
        failures.append(
            "Test hygiene / unit-binary isolation (Rule 2w) violations: "
            f"phase_files={test_phase_filename_hits}, "
            f"phase_idents={test_phase_ident_hits}, "
            f"missing_targets={unit_target_missing}, "
            f"header_leaks={unit_target_header_leaks}"
        )
        print(
            "  [FAIL] Rule 2w test hygiene / unit-binary isolation violations: "
            f"phase_files={test_phase_filename_hits}, "
            f"phase_idents={test_phase_ident_hits}, "
            f"missing_targets={unit_target_missing}, "
            f"header_leaks={unit_target_header_leaks}"
        )
    else:
        print(
            "  [OK]   Test hygiene & unit-binary header isolation enforced "
            "(zero phase-numbered tests; storage_txn/execution/frontend_opt/"
            "engine_unit binaries isolated)"
        )



def check_optimizer_hygiene(g: DepGraph, failures: list[str]) -> None:
    """Rule 2x: Enforce private optimizer analysis headers and container hygiene."""
    memo_local = g.memo_local
    comment_re = COMMENT_RE

    # 2x. Optimizer private analysis headers & rewrite hygiene:
    #     - `optimizer/value_domain.hpp` and `optimizer/expr_properties.hpp`
    #       are strictly private to internal `src/optimizer/*` files (excluding
    #       `optimizer/optimizer.hpp`) and `tests/unit/*` — zero transitive
    #       includes from `optimizer/optimizer.hpp` or any non-`optimizer/`
    #       file under `src/`.
    #     - Zero non-comment references to retired `SignatureHasher`,
    #       `PlanRewriteSignature`, or `is_simple_oltp_plan` across
    #       `src/optimizer/`.
    #     - Zero local C++ definitions of retired duplicate expression walkers
    #       outside `src/optimizer/expr_properties.{hpp,cpp}` (anchored to full
    #       function definitions so specialized `ExprContainsVolatileRecursive`
    #       and call sites never false-positive).
    #     - Zero `std::unordered_map` / `std::unordered_set` regressions across
    #       `src/optimizer/` (all optimizer hash containers stay unified on
    #       `ankerl::unordered_dense`).
    opt_private_headers = {
        "optimizer/analysis/value_domain.hpp",
        "optimizer/analysis/expr_properties.hpp",
    }
    opt_private_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if (not rel.startswith("optimizer/") or rel == "optimizer/optimizer.hpp")
        for inc in incs
        if inc in opt_private_headers
    )

    retired_opt_re = re.compile(
        r"\b(?:SignatureHasher|PlanRewriteSignature|is_simple_oltp_plan)\b"
    )
    dup_walker_def_re = re.compile(
        r"\b(?:bool|void)\s+(?:"
        r"ExprContainsSubquery|"
        r"ExprContainsVolatile|"
        r"ExprContainsVolatileScalar|"
        r"ExprContainsVolatileOrSubquery|"
        r"ExprContainsOuterColRef|"
        r"HasVolatileScalarFunc|"
        r"MayRaiseRuntimeErrorAllowingParam|"
        r"CollectOrDisjunctViews"
        r")\s*\("
    )
    std_unordered_re = re.compile(
        r"(?:\bstd::unordered_(?:map|set)\b|#\s*include\s*<unordered_(?:map|set)>)"
    )

    retired_opt_hits: list[str] = []
    dup_walker_hits: list[str] = []
    opt_std_unordered_hits: list[str] = []

    opt_dir = SRC_ROOT / "optimizer"
    for path in sorted(opt_dir.rglob("*")):
        if not path.is_file() or path.suffix not in {".hpp", ".cpp"}:
            continue
        rel = path.relative_to(SRC_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        code = comment_re.sub(
            lambda m: "\n" * m.group(0).count("\n"), text
        )

        if retired_opt_re.search(code):
            retired_opt_hits.append(rel)

        if rel not in {
            "optimizer/analysis/expr_properties.hpp",
            "optimizer/analysis/expr_properties.cpp",
        }:
            for match in dup_walker_def_re.finditer(code):
                dup_walker_hits.append(f"{rel}: {match.group(0).strip()}")

        if std_unordered_re.search(code):
            opt_std_unordered_hits.append(rel)

    if (
        opt_private_leaks
        or retired_opt_hits
        or dup_walker_hits
        or opt_std_unordered_hits
    ):
        failures.append(
            "Optimizer hygiene / private header (Rule 2x) violations: "
            f"private_leaks={opt_private_leaks}, "
            f"retired_rewrite={retired_opt_hits}, "
            f"dup_walkers={dup_walker_hits}, "
            f"std_unordered={opt_std_unordered_hits}"
        )
        print(
            "  [FAIL] Rule 2x optimizer hygiene violations: "
            f"private_leaks={opt_private_leaks}, "
            f"retired_rewrite={retired_opt_hits}, "
            f"dup_walkers={dup_walker_hits}, "
            f"std_unordered={opt_std_unordered_hits}"
        )
    else:
        print(
            "  [OK]   Optimizer hygiene enforced (value_domain/expr_properties "
            "private, zero retired signature/OLTP-whitelist/dup walkers, "
            "all hash containers unified on ankerl::unordered_dense)"
        )



def check_cost_model_hygiene(g: DepGraph, failures: list[str]) -> None:
    """Rule 2y: Enforce cost-model hygiene and single HTAP access-path definitions."""
    comment_re = COMMENT_RE

    # 2y. Cost-model hygiene, exclusive physical cost annotation & HTAP access
    #     path single-definition firewall:
    #     - Zero non-comment references to retired `EstimateLegacyRangeFraction`
    #       or `EstimateLimitRowsLocal` across `src/optimizer/`.
    #     - Exclusive physical cost annotation (`physical_planner.cpp` only):
    #       zero direct `->estimated_{rows,cost,startup_cost,row_width_bytes} =`
    #       assignments inside the physical lowering TUs
    #       (`physical_optimizer.cpp`, `physical_join_lowering.cpp`,
    #       `physical_ordered_agg.cpp`).
    #     - Single-definition check: `enum class StorageFormat` stays defined
    #       strictly in `storage/storage_access.hpp`, and `struct
    #       StorageAccessPath` stays defined strictly in
    #       `planner/plan_types.hpp`.
    retired_cost_re = re.compile(
        r"\b(?:EstimateLegacyRangeFraction|EstimateLimitRowsLocal)\b"
    )
    posthoc_est_assign_re = re.compile(
        r"->estimated_(?:rows|cost|startup_cost|row_width_bytes)\s*=(?!=)"
    )
    storage_format_def_re = re.compile(
        r"\benum\s+class\s+StorageFormat\b(?:\s*:\s*[\w:]+)?\s*\{"
    )
    storage_access_path_def_re = re.compile(
        r"\bstruct\s+StorageAccessPath\b\s*\{"
    )

    retired_cost_hits: list[str] = []
    posthoc_est_hits: list[str] = []
    storage_format_defs: list[str] = []
    storage_access_path_defs: list[str] = []

    phys_lowering_tus = {
        "optimizer/physical/physical_optimizer.cpp",
        "optimizer/physical/physical_scan_candidates.cpp",
        "optimizer/physical/physical_vector_candidates.cpp",
        "optimizer/physical/physical_bm25_candidates.cpp",
        "optimizer/physical/physical_trigram_candidates.cpp",
        "optimizer/physical/physical_gin_candidates.cpp",
        "optimizer/physical/physical_spatial_candidates.cpp",
        "optimizer/physical/physical_dml_lowering.cpp",
        "optimizer/physical/physical_join_lowering.cpp",
        "optimizer/physical/physical_ordered_agg.cpp",
        "optimizer/physical/index_selection.cpp",
        "optimizer/physical/inlj_selection.cpp",
        "optimizer/physical/physical_expr_lowering.cpp",
    }

    for path in sorted(SRC_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in {".hpp", ".cpp"}:
            continue
        rel = path.relative_to(SRC_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        code = comment_re.sub(
            lambda m: "\n" * m.group(0).count("\n"), text
        )

        if rel.startswith("optimizer/") and retired_cost_re.search(code):
            retired_cost_hits.append(rel)

        if rel in phys_lowering_tus:
            for match in posthoc_est_assign_re.finditer(code):
                posthoc_est_hits.append(f"{rel}: {match.group(0).strip()}")

        if storage_format_def_re.search(code):
            storage_format_defs.append(rel)

        if storage_access_path_def_re.search(code):
            storage_access_path_defs.append(rel)

    if (
        retired_cost_hits
        or posthoc_est_hits
        or storage_format_defs != ["storage/storage_access.hpp"]
        or storage_access_path_defs != ["plan/plan_types.hpp"]
    ):
        failures.append(
            "Cost-model hygiene / HTAP access-path firewall (Rule 2y) "
            "violations: "
            f"retired_cost={retired_cost_hits}, "
            f"posthoc_est_writes={posthoc_est_hits}, "
            f"storage_format_defs={storage_format_defs}, "
            f"storage_access_path_defs={storage_access_path_defs}"
        )
        print(
            "  [FAIL] Rule 2y cost-model hygiene violations: "
            f"retired_cost={retired_cost_hits}, "
            f"posthoc_est_writes={posthoc_est_hits}, "
            f"storage_format_defs={storage_format_defs}, "
            f"storage_access_path_defs={storage_access_path_defs}"
        )
    else:
        print(
            "  [OK]   Cost-model hygiene & HTAP access-path firewall enforced "
            "(zero legacy range/limit duplicates, zero post-hoc physical "
            "estimated_* patches, single StorageFormat/StorageAccessPath defs)"
        )



def check_pure_logical_ir(g: DepGraph, failures: list[str]) -> None:
    """Rule 2z: Enforce pure Logical IR and retired physical-pass bans."""
    comment_re = COMMENT_RE

    # 2z. Pure Logical IR & retired Stage 3 physical-pass firewall:
    #     - Zero non-comment occurrences of retired physical logical-plan
    #       structs/hints (`LogicalIndexScan`, `LogicalMultiIndexScan`,
    #       `LogicalIndexNestedLoopJoin`, `JoinOrderHint`, `prefer_pk_order`,
    #       `order_hint`, `order_hint_credit`) or retired `LogicalPlanKind`
    #       enumerators (`INDEX_SCAN`, `MULTI_INDEX_SCAN`,
    #       `INDEX_NESTED_LOOP_JOIN`) across `src/`.
    #     - Zero non-comment occurrences of retired logical-phase physical
    #       selection passes (`SelectIndexesInPlan`, `FinalizeCoveringFlags`,
    #       `TrySelectInljForJoin`) across `src/optimizer/`.
    retired_logical_phys_re = re.compile(
        r"\b(?:LogicalIndexScan|LogicalMultiIndexScan|"
        r"LogicalIndexNestedLoopJoin|JoinOrderHint|prefer_pk_order|"
        r"order_hint|order_hint_credit)\b|"
        r"LogicalPlanKind::(?:INDEX_SCAN|MULTI_INDEX_SCAN|"
        r"INDEX_NESTED_LOOP_JOIN)\b"
    )
    retired_opt_pass_re = re.compile(
        r"\b(?:SelectIndexesInPlan|FinalizeCoveringFlags|"
        r"TrySelectInljForJoin)\b"
    )

    retired_logical_phys_hits: list[str] = []
    retired_opt_pass_hits: list[str] = []

    for path in sorted(SRC_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in {".hpp", ".cpp"}:
            continue
        rel = path.relative_to(SRC_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        code = comment_re.sub(
            lambda m: "\n" * m.group(0).count("\n"), text
        )

        for match in retired_logical_phys_re.finditer(code):
            retired_logical_phys_hits.append(f"{rel}: {match.group(0)}")

        if rel.startswith("optimizer/"):
            for match in retired_opt_pass_re.finditer(code):
                retired_opt_pass_hits.append(f"{rel}: {match.group(0)}")

    if retired_logical_phys_hits or retired_opt_pass_hits:
        failures.append(
            "Pure Logical IR / retired physical-pass firewall (Rule 2z) "
            "violations: "
            f"retired_logical_phys={retired_logical_phys_hits}, "
            f"retired_opt_passes={retired_opt_pass_hits}"
        )
        print(
            "  [FAIL] Rule 2z pure logical IR violations: "
            f"retired_logical_phys={retired_logical_phys_hits}, "
            f"retired_opt_passes={retired_opt_pass_hits}"
        )
    else:
        print(
            "  [OK]   Pure Logical IR & retired physical-pass firewall enforced "
            "(zero LogicalIndexScan/MultiIndexScan/INLJ/hints in src/, zero "
            "SelectIndexesInPlan/FinalizeCoveringFlags/TrySelectInljForJoin)"
        )



def check_logging_and_third_party(g: DepGraph, failures: list[str]) -> None:
    """Rules 2aa-2ab: Enforce structured logging gateway and third-party confinement."""
    all_files = g.all_files
    known_headers = g.known_headers
    direct_local = g.direct_local
    direct_sys = g.direct_sys
    memo_sys = g.memo_sys

    # 2aa. Structured logging v2 firewall (`common/obs/logging.hpp` single gateway):
    #      - `<spdlog/spdlog.h>` and raw `spdlog::(trace|debug|info|warn|error|
    #        critical|log|should_log|default_logger|set_default_logger)` calls
    #        are strictly confined to `src/common/obs/logging.cpp`.
    #      - All engine modules must emit logs via `RSQL_LOG*` / `LogIfError`.
    raw_spdlog_call_re = re.compile(
        r"\bspdlog::(?:trace|debug|info|warn|error|critical|log|should_log|"
        r"default_logger|set_default_logger)\s*\("
    )
    raw_spdlog_includes: list[str] = []
    raw_spdlog_calls: list[str] = []
    for path in all_files:
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel == "common/obs/logging.cpp":
            continue
        _, sys_incs = parse_includes(path)
        for inc in sys_incs:
            if inc == "spdlog/spdlog.h":
                raw_spdlog_includes.append(f"src/{rel} -> <{inc}>")
        text = path.read_text(encoding="utf-8", errors="replace")
        code = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
        for lineno, raw_line in enumerate(code.splitlines(), 1):
            line = re.sub(r"//.*", "", raw_line)
            if raw_spdlog_call_re.search(line):
                raw_spdlog_calls.append(f"src/{rel}:{lineno}")

    if raw_spdlog_includes or raw_spdlog_calls:
        failures.append(
            f"Raw spdlog firewall violation: includes={raw_spdlog_includes}, "
            f"calls={raw_spdlog_calls}"
        )
        print(
            f"  [FAIL] Raw spdlog firewall violations: "
            f"includes={raw_spdlog_includes}, calls={raw_spdlog_calls}"
        )
    else:
        print(
            "  [OK]   Structured logging v2 firewall (Rule 2aa) enforced "
            "(zero <spdlog/spdlog.h> includes or raw spdlog::* calls outside "
            "common/obs/logging.cpp)"
        )

    # 2ab. Canonical `src/`-relative local includes & strict third-party header
    #      confinement:
    #      - Every quoted `#include "..."` inside `src/` must resolve to an
    #        exact `src/`-relative header in `known_headers` (or generated
    #        Protobuf headers) so relative includes like `"../types/value.hpp"`
    #        or `"value_internal.hpp"` can never bypass `closure()` or Tarjan SCC.
    #      - `<spdlog/...>` is confined strictly to `common/obs/logging.cpp`.
    #      - `<lz4.h>` and `<zstd.h>` are confined strictly to
    #        `runtime/spill_io_helpers.cpp`, `text/jieba_tokenizer.cpp`, and
    #        `columnar/pax_bitpack.cpp`.
    #      - `<simdjson.h>` is confined strictly to `common/types/jsonb_codec.cpp`.
    #      - `<geos_c.h>` is confined strictly to `common/types/geometry_geos.cpp`;
    #        `<geos/...>` C++ headers are banned everywhere.
    #      - `<re2/...>` is confined strictly to `common/base/text_utils.cpp`.
    #      - `<zip.h>`, `<expat.h>`, and `<zlib.h>` are confined strictly to
    #        `server/copy/copy_xlsx.cpp`.
    generated_proto_headers = {
        "catalog/proto/catalog.pb.h",
        "columnar/proto/columnar.pb.h",
    }
    non_canonical_local_incs: list[str] = []
    for rel, incs in sorted(direct_local.items()):
        for inc in incs:
            if inc not in known_headers and inc not in generated_proto_headers:
                non_canonical_local_incs.append(f"src/{rel} -> \"{inc}\"")

    spdlog_header_allowlist = {
        "common/obs/logging.cpp",
    }
    lz4_zstd_allowlist = {
        "runtime/spill_io_helpers.cpp",
        "text/jieba_tokenizer.cpp",
        "columnar/pax_bitpack.cpp",
        "storage/toast_codec.cpp",
    }
    simdjson_allowlist = {"common/types/jsonb_codec.cpp"}
    geos_allowlist = {"common/types/geometry_geos.cpp"}
    re2_allowlist = {"common/base/text_utils.cpp"}
    xlsx_third_party_allowlist = {"server/copy/copy_xlsx.cpp"}

    third_party_header_leaks: list[str] = []
    for rel, sys_incs in sorted(direct_sys.items()):
        for inc in sys_incs:
            if inc.startswith("spdlog/") and rel not in spdlog_header_allowlist:
                third_party_header_leaks.append(f"src/{rel} -> <{inc}>")
            elif (
                (inc == "lz4.h" or inc.startswith("lz4") or inc == "zstd.h" or inc.startswith("zstd"))
                and rel not in lz4_zstd_allowlist
            ):
                third_party_header_leaks.append(f"src/{rel} -> <{inc}>")
            elif inc == "simdjson.h" and rel not in simdjson_allowlist:
                third_party_header_leaks.append(f"src/{rel} -> <{inc}>")
            elif inc == "geos_c.h" and rel not in geos_allowlist:
                third_party_header_leaks.append(f"src/{rel} -> <{inc}>")
            elif inc == "geos.h" or inc.startswith("geos/"):
                third_party_header_leaks.append(f"src/{rel} -> <{inc}>")
            elif inc.startswith("re2/") and rel not in re2_allowlist:
                third_party_header_leaks.append(f"src/{rel} -> <{inc}>")
            elif (
                inc in {"zip.h", "expat.h", "zlib.h"}
                and rel not in xlsx_third_party_allowlist
            ):
                third_party_header_leaks.append(f"src/{rel} -> <{inc}>")

    if non_canonical_local_incs or third_party_header_leaks:
        failures.append(
            "Canonical include / third-party header firewall (Rule 2ab) violations: "
            f"non_canonical={non_canonical_local_incs}, "
            f"third_party={third_party_header_leaks}"
        )
        print(
            "  [FAIL] Rule 2ab canonical include / third-party confinement violations: "
            f"non_canonical={non_canonical_local_incs}, "
            f"third_party={third_party_header_leaks}"
        )
    else:
        print(
            "  [OK]   Canonical src/-relative include & third-party confinement "
            "(Rule 2ab) enforced (zero relative local includes; spdlog/lz4/zstd/"
            "simdjson/geos/re2 strictly confined)"
        )



def check_private_internals(g: DepGraph, failures: list[str]) -> None:
    """Rule 2ac: Confine core engine *_internal.hpp headers to sibling TUs."""
    memo_local = g.memo_local

    # 2ac. Core engine private `*_internal.hpp` header confinement:
    #      Every decomposed core-engine private internal header may only be
    #      included by its exact sibling `.cpp` translation units — zero leaks
    #      into public headers, other modules, or `tests/`.
    core_private_header_rules = CORE_PRIVATE_HEADER_RULES
    core_private_leaks: list[str] = []
    for hdr, owner_re in core_private_header_rules:
        for rel, incs in memo_local.items():
            if hdr in incs and rel != hdr and not owner_re.fullmatch(rel):
                core_private_leaks.append(f"src/{rel} -> {hdr}")
        for extra_root in (REPO_ROOT / "tests", REPO_ROOT / "benchmarks"):
            if not extra_root.exists():
                continue
            for path in sorted(extra_root.rglob("*")):
                if not path.is_file() or path.suffix not in {".hpp", ".cpp", ".h", ".cc"}:
                    continue
                rel = path.relative_to(REPO_ROOT).as_posix()
                # White-box unit tests intentionally exercising private internal APIs.
                if (
                    hdr == "execution/expr/expr_internal.hpp"
                    and rel == "tests/unit/vector_kernels_test.cpp"
                ) or (
                    hdr == "optimizer/physical/physical_optimizer_internal.hpp"
                    and rel == "tests/unit/optimizer_test.cpp"
                ):
                    continue
                local_incs, sys_incs = parse_includes(path)
                trans_incs: set[str] = set(local_incs)
                for inc in local_incs:
                    trans_incs.update(memo_local.get(inc, ()))
                if hdr in trans_incs or hdr in sys_incs:
                    core_private_leaks.append(f"{rel} -> {hdr}")
    core_private_leaks.sort()

    if core_private_leaks:
        failures.append(
            f"Core engine private internal header (Rule 2ac) leaks: {core_private_leaks}"
        )
        print(f"  [FAIL] Rule 2ac core private header leaks: {core_private_leaks}")
    else:
        print(
            "  [OK]   Core engine private *_internal.hpp headers (Rule 2ac) "
            "strictly confined to their sibling implementation TUs"
        )



def check_memory_and_spill_unification(g: DepGraph, failures: list[str]) -> None:
    """Rule 3a: Enforce MemoryPool/SpillEngine unification and ban retired headers."""
    scan_roots = [SRC_ROOT] + ([TESTS_ROOT] if TESTS_ROOT.exists() else [])

    # 3a. MemoryPool / SpillEngine unification & retired legacy memory/spill
    #     firewall:
    #     - Zero `#include` of retired headers (`common/memory_manager.hpp`,
    #       `common/memory_accounting.hpp`, `common/io/temp_block_manager.hpp`,
    #       or `txn/spill_store.hpp`) across `src/` and `tests/`.
    #     - Zero files matching the 7 deleted legacy implementation/header
    #       paths exist on disk under `src/`.
    retired_memory_spill_headers = {
        "common/memory_manager.hpp",
        "common/memory_accounting.hpp",
        "common/io/temp_block_manager.hpp",
        "txn/spill_store.hpp",
    }
    retired_memory_spill_paths = (
        "src/common/memory_manager.hpp",
        "src/common/memory_manager.cpp",
        "src/common/memory_accounting.hpp",
        "src/common/io/temp_block_manager.hpp",
        "src/common/io/temp_block_manager.cpp",
        "src/txn/spill_store.hpp",
        "src/txn/spill_store.cpp",
    )

    retired_memory_spill_includes: list[str] = []
    source_suffixes = {".hpp", ".cpp", ".h", ".cc", ".cxx", ".c"}
    for root in scan_roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in source_suffixes:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            loc_incs, sys_incs = parse_includes(path)
            for inc in loc_incs + sys_incs:
                normalized = inc.replace("\\", "/")
                if (
                    normalized in retired_memory_spill_headers
                    or normalized.removeprefix("src/")
                    in retired_memory_spill_headers
                ):
                    retired_memory_spill_includes.append(f"{rel} -> {inc}")
                    continue
                # Also catch relative includes inside `src/` subdirectories
                # (e.g. `#include "memory_manager.hpp"` in `src/common/`).
                if root == SRC_ROOT:
                    try:
                        rel_from_src = (
                            (path.parent / normalized)
                            .resolve()
                            .relative_to(SRC_ROOT.resolve())
                            .as_posix()
                        )
                    except ValueError:
                        rel_from_src = ""
                    if rel_from_src in retired_memory_spill_headers:
                        retired_memory_spill_includes.append(f"{rel} -> {inc}")

    retired_memory_spill_files = [
        rel_path
        for rel_path in retired_memory_spill_paths
        if (REPO_ROOT / rel_path).exists()
    ]

    if retired_memory_spill_includes or retired_memory_spill_files:
        failures.append(
            "MemoryPool / SpillEngine retired legacy firewall (Rule 3a) "
            "violations: "
            f"includes={retired_memory_spill_includes}, "
            f"files={retired_memory_spill_files}"
        )
        print(
            "  [FAIL] Rule 3a retired memory/spill firewall violations: "
            f"includes={retired_memory_spill_includes}, "
            f"files={retired_memory_spill_files}"
        )
    else:
        print(
            "  [OK]   MemoryPool / SpillEngine firewall (Rule 3a) enforced "
            "(zero retired memory/spill includes across src/ & tests/, "
            "7 legacy paths absent)"
        )



def check_scheduler_unification(g: DepGraph, failures: list[str]) -> None:
    """Rule 3b: Enforce CooperativeScheduler unification and ban retired headers."""
    scan_roots = [SRC_ROOT] + ([TESTS_ROOT] if TESTS_ROOT.exists() else [])
    source_suffixes = {".hpp", ".cpp", ".h", ".cc"}

    # 3b. CooperativeScheduler unification & retired legacy scheduling firewall:
    #     - Zero `#include` of retired headers (`server/worker_pool.hpp`,
    #       `execution/parallel_executor.hpp`,
    #       `execution/olap_admission_gate.hpp`, or
    #       `execution/olap_plan_classifier.hpp`) across `src/` and `tests/`.
    #     - Zero files matching the 7 deleted legacy implementation/header
    #       paths exist on disk under `src/`.
    retired_sched_headers = {
        "server/worker_pool.hpp",
        "execution/parallel_executor.hpp",
        "execution/olap_admission_gate.hpp",
        "execution/olap_plan_classifier.hpp",
    }
    retired_sched_paths = (
        "src/server/worker_pool.hpp",
        "src/server/worker_pool.cpp",
        "src/execution/parallel_executor.hpp",
        "src/execution/parallel_executor.cpp",
        "src/execution/olap_admission_gate.hpp",
        "src/execution/olap_plan_classifier.hpp",
        "src/execution/olap_plan_classifier.cpp",
    )

    retired_sched_includes: list[str] = []
    for root in scan_roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in source_suffixes:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            loc_incs, sys_incs = parse_includes(path)
            for inc in loc_incs + sys_incs:
                normalized = inc.replace("\\", "/")
                if (
                    normalized in retired_sched_headers
                    or normalized.removeprefix("src/") in retired_sched_headers
                ):
                    retired_sched_includes.append(f"{rel} -> {inc}")
                    continue
                # Also catch relative includes inside `src/` subdirectories
                # (e.g. `#include "worker_pool.hpp"` in `src/server/` or
                # `#include "parallel_executor.hpp"` in `src/execution/`).
                if root == SRC_ROOT:
                    try:
                        rel_from_src = (
                            (path.parent / normalized)
                            .resolve()
                            .relative_to(SRC_ROOT.resolve())
                            .as_posix()
                        )
                    except ValueError:
                        rel_from_src = ""
                    if rel_from_src in retired_sched_headers:
                        retired_sched_includes.append(f"{rel} -> {inc}")

    retired_sched_files = [
        rel_path
        for rel_path in retired_sched_paths
        if (REPO_ROOT / rel_path).exists()
    ]

    if retired_sched_includes or retired_sched_files:
        failures.append(
            "CooperativeScheduler retired legacy firewall (Rule 3b) "
            "violations: "
            f"includes={retired_sched_includes}, "
            f"files={retired_sched_files}"
        )
        print(
            "  [FAIL] Rule 3b retired scheduling firewall violations: "
            f"includes={retired_sched_includes}, "
            f"files={retired_sched_files}"
        )
    else:
        print(
            "  [OK]   CooperativeScheduler firewall (Rule 3b) enforced "
            "(zero retired scheduling includes across src/ & tests/, "
            "7 legacy paths absent)"
        )



def check_columnar_engine_firewall(g: DepGraph, failures: list[str]) -> None:
    """Rule 3c: Enforce src/columnar/ and execution/scan/ TableScanSession firewall."""
    all_files = g.all_files
    memo_local = g.memo_local
    memo_sys = g.memo_sys
    comment_re = COMMENT_RE

    # 3c. Columnar Engine & Unified `execution/scan/` Firewall:
    #     - `src/columnar/` must have ZERO transitive includes from
    #       `{parser, binder, function, planner, optimizer, execution, ddl,
    #       server}`, `<rocksdb/...>`, or `<asio/...>`.
    #     - `src/execution/scan/row_store_scan_session.{hpp,cpp}` must have ZERO
    #       transitive `columnar/` includes (row-store scan never depends on PAX).
    #     - `src/execution/operators/seq_scan.cpp` must contain ZERO direct
    #       `KeyCodec::Decode*` or `RowCodec::Decode*` row-decoding calls.
    #     - Zero remaining `TableCatalogEntry::storage_format` (or
    #       `.storage_format` / `->storage_format`) references in non-comment
    #       code across `src/**/*.{hpp,cpp}`.
    columnar_forbidden_mods = COLUMNAR_FORBIDDEN_MODS | {
        "graph_index",
        "spatial_index",
    }
    columnar_mod_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("columnar/")
        for inc in incs
        if module_of(inc) in columnar_forbidden_mods
    )
    row_scan_columnar_leaks = sorted(
        f"{rel} -> {inc}"
        for rel in (
            "execution/scan/row_store_scan_session.hpp",
            "execution/scan/row_store_scan_session.cpp",
        )
        for inc in memo_local.get(rel, set())
        if inc.startswith("columnar/")
    )
    columnar_sys_leaks = sorted(
        f"{rel} -> <{inc}>"
        for rel, sys_incs in memo_sys.items()
        if rel.startswith("columnar/")
        for inc in sys_incs
        if inc.startswith("rocksdb/")
        or inc == "asio.hpp"
        or inc.startswith("asio/")
    )

    seq_scan_decode_re = re.compile(r"\b(?:KeyCodec|RowCodec)::Decode\w*")
    seq_scan_decode_hits: list[str] = []
    seq_scan_path = SRC_ROOT / "execution" / "operators" / "seq_scan.cpp"
    if seq_scan_path.exists():
        seq_text = seq_scan_path.read_text(encoding="utf-8", errors="replace")
        seq_code = comment_re.sub(
            lambda m: "\n" * m.group(0).count("\n"), seq_text
        )
        for lineno, line in enumerate(seq_code.splitlines(), 1):
            if seq_scan_decode_re.search(line):
                seq_scan_decode_hits.append(
                    f"execution/operators/seq_scan.cpp:{lineno}"
                )

    retired_storage_format_re = re.compile(
        r"(?:\bTableCatalogEntry::storage_format\b|(?:->|\.)storage_format\b)"
    )
    storage_format_hits: list[str] = []
    for path in all_files:
        rel = path.relative_to(SRC_ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        code = comment_re.sub(
            lambda m: "\n" * m.group(0).count("\n"), text
        )
        for lineno, line in enumerate(code.splitlines(), 1):
            if retired_storage_format_re.search(line):
                storage_format_hits.append(f"{rel}:{lineno}")

    if (
        columnar_mod_leaks
        or row_scan_columnar_leaks
        or columnar_sys_leaks
        or seq_scan_decode_hits
        or storage_format_hits
    ):
        failures.append(
            "Columnar engine firewall (Rule 3c) violations: "
            f"mod_leaks={columnar_mod_leaks}, "
            f"row_scan_columnar={row_scan_columnar_leaks}, "
            f"sys_leaks={columnar_sys_leaks}, "
            f"seq_scan_decodes={seq_scan_decode_hits}, "
            f"storage_format_refs={storage_format_hits}"
        )
        print(
            "  [FAIL] Rule 3c columnar engine firewall violations: "
            f"mod_leaks={columnar_mod_leaks}, "
            f"row_scan_columnar={row_scan_columnar_leaks}, "
            f"sys_leaks={columnar_sys_leaks}, "
            f"seq_scan_decodes={seq_scan_decode_hits}, "
            f"storage_format_refs={storage_format_hits}"
        )
    else:
        print(
            "  [OK]   Columnar engine & execution/scan/ firewall (Rule 3c) enforced "
            "(src/columnar/ isolated from upper/rocksdb/asio layers, "
            "row_store_scan_session has zero columnar/ includes, "
            "zero direct KeyCodec/RowCodec decode in seq_scan.cpp, "
            "zero TableCatalogEntry::storage_format references in src/)"
        )



def check_vector_and_text_index_firewalls(g: DepGraph, failures: list[str]) -> None:
    """Rules 3d-3e: Enforce src/vector_index/ and src/text_index/ isolation."""
    memo_local = g.memo_local
    memo_sys = g.memo_sys

    # 3d. Vector Index Engine Firewall (`src/vector_index/`):
    #     - `src/vector_index/` must have ZERO transitive includes from
    #       `{parser, binder, function, plan, optimizer, execution, columnar,
    #       text_index, ddl, server}`, `storage/rocks_engine.hpp`,
    #       `<rocksdb/...>`, or `<asio/...>`.
    vec_forbidden_mods = COLUMNAR_FORBIDDEN_MODS | {
        "columnar",
        "text_index",
        "graph_index",
        "spatial_index",
    }
    vec_mod_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("vector_index/")
        for inc in incs
        if module_of(inc) in vec_forbidden_mods
        or inc == "storage/rocks_engine.hpp"
    )
    vec_sys_leaks = sorted(
        f"{rel} -> <{inc}>"
        for rel, sys_incs in memo_sys.items()
        if rel.startswith("vector_index/")
        for inc in sys_incs
        if inc.startswith("rocksdb/")
        or inc == "asio.hpp"
        or inc.startswith("asio/")
    )
    if vec_mod_leaks or vec_sys_leaks:
        failures.append(
            "Vector index firewall (Rule 3d) violations: "
            f"mod_leaks={vec_mod_leaks}, sys_leaks={vec_sys_leaks}"
        )
        print(
            "  [FAIL] Rule 3d vector index firewall violations: "
            f"mod_leaks={vec_mod_leaks}, sys_leaks={vec_sys_leaks}"
        )
    else:
        print(
            "  [OK]   Vector index engine firewall (Rule 3d) enforced "
            "(src/vector_index/ isolated from upper/columnar/text_index/rocksdb/asio layers)"
        )

    # 3e. Text Index Engine Firewall (`src/text_index/`):
    #     - `src/text_index/` must have ZERO transitive includes from
    #       `{parser, binder, function, plan, optimizer, execution, columnar,
    #       vector_index, ddl, server}`, `storage/rocks_engine.hpp`,
    #       `<rocksdb/...>`, or `<asio/...>`.
    text_forbidden_mods = (COLUMNAR_FORBIDDEN_MODS - {"text"}) | {
        "columnar",
        "vector_index",
        "graph_index",
        "spatial_index",
    }
    text_mod_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("text_index/")
        for inc in incs
        if module_of(inc) in text_forbidden_mods
        or inc == "storage/rocks_engine.hpp"
    )
    text_sys_leaks = sorted(
        f"{rel} -> <{inc}>"
        for rel, sys_incs in memo_sys.items()
        if rel.startswith("text_index/")
        for inc in sys_incs
        if inc.startswith("rocksdb/")
        or inc == "asio.hpp"
        or inc.startswith("asio/")
    )
    if text_mod_leaks or text_sys_leaks:
        failures.append(
            "Text index firewall (Rule 3e) violations: "
            f"mod_leaks={text_mod_leaks}, sys_leaks={text_sys_leaks}"
        )
        print(
            "  [FAIL] Rule 3e text index firewall violations: "
            f"mod_leaks={text_mod_leaks}, sys_leaks={text_sys_leaks}"
        )
    else:
        print(
            "  [OK]   Text index engine firewall (Rule 3e) enforced "
            "(src/text_index/ isolated from upper/columnar/vector_index/graph_index/rocksdb/asio layers)"
        )

    # 3j. Graph Index Engine Firewall (`src/graph_index/`):
    #     - `src/graph_index/` must have ZERO transitive includes from
    #       `{parser, binder, function, plan, optimizer, execution, columnar,
    #       vector_index, text_index, notify, text, ddl, server}`,
    #       `storage/rocks_engine.hpp`, `<rocksdb/...>`, `<asio/...>`, or
    #       Protobuf headers (`<google/protobuf/...>`, `*.pb.h`).
    graph_forbidden_mods = COLUMNAR_FORBIDDEN_MODS | {
        "columnar",
        "vector_index",
        "text_index",
        "spatial_index",
    }
    graph_mod_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("graph_index/")
        for inc in incs
        if module_of(inc) in graph_forbidden_mods
        or inc == "storage/rocks_engine.hpp"
        or inc.endswith(".pb.h")
    )
    graph_sys_leaks = sorted(
        f"{rel} -> <{inc}>"
        for rel, sys_incs in memo_sys.items()
        if rel.startswith("graph_index/")
        for inc in sys_incs
        if inc.startswith("rocksdb/")
        or inc == "asio.hpp"
        or inc.startswith("asio/")
        or inc.startswith("google/protobuf/")
        or inc.endswith(".pb.h")
    )
    if graph_mod_leaks or graph_sys_leaks:
        failures.append(
            "Graph index firewall (Rule 3j) violations: "
            f"mod_leaks={graph_mod_leaks}, sys_leaks={graph_sys_leaks}"
        )
        print(
            "  [FAIL] Rule 3j graph index firewall violations: "
            f"mod_leaks={graph_mod_leaks}, sys_leaks={graph_sys_leaks}"
        )
    else:
        print(
            "  [OK]   Graph index engine firewall (Rule 3j) enforced "
            "(src/graph_index/ isolated from upper/columnar/vector_index/text_index/rocksdb/asio/protobuf layers)"
        )

    # 3k. Spatial Index Engine Firewall (`src/spatial_index/`):
    #     - `src/spatial_index/` must have ZERO transitive includes from
    #       `{parser, binder, function, plan, optimizer, execution, columnar,
    #       vector_index, text_index, graph_index, notify, text, ddl, server}`,
    #       `storage/rocks_engine.hpp`, `<rocksdb/...>`, `<asio/...>`,
    #       Protobuf headers (`<google/protobuf/...>`, `*.pb.h`), or
    #       `<geos_c.h>`.
    spatial_forbidden_mods = COLUMNAR_FORBIDDEN_MODS | {
        "columnar",
        "vector_index",
        "text_index",
        "graph_index",
    }
    spatial_mod_leaks = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("spatial_index/")
        for inc in incs
        if module_of(inc) in spatial_forbidden_mods
        or inc == "storage/rocks_engine.hpp"
        or inc.endswith(".pb.h")
    )
    spatial_sys_leaks = sorted(
        f"{rel} -> <{inc}>"
        for rel, sys_incs in memo_sys.items()
        if rel.startswith("spatial_index/")
        for inc in sys_incs
        if inc.startswith("rocksdb/")
        or inc == "asio.hpp"
        or inc.startswith("asio/")
        or inc.startswith("google/protobuf/")
        or inc.endswith(".pb.h")
        or inc == "geos_c.h"
    )
    if spatial_mod_leaks or spatial_sys_leaks:
        failures.append(
            "Spatial index firewall (Rule 3k) violations: "
            f"mod_leaks={spatial_mod_leaks}, sys_leaks={spatial_sys_leaks}"
        )
        print(
            "  [FAIL] Rule 3k spatial index firewall violations: "
            f"mod_leaks={spatial_mod_leaks}, sys_leaks={spatial_sys_leaks}"
        )
    else:
        print(
            "  [OK]   Spatial index engine firewall (Rule 3k) enforced "
            "(src/spatial_index/ isolated from upper/columnar/vector_index/text_index/graph_index/rocksdb/asio/protobuf/geos layers)"
        )



def check_index_am_and_sidecar_lifecycle(g: DepGraph, failures: list[str]) -> None:
    """Rules 3f-3g: Enforce open-closed IndexAmSpec and unified sidecar lifecycle."""
    all_files = g.all_files
    comment_re = COMMENT_RE

    # 3f. Open-Closed Index AM Spec Firewall (`src/catalog/catalog_types.hpp`):
    #     - `catalog_types.hpp` defines only the abstract `IndexAmSpec` base and
    #       the open `std::shared_ptr<const IndexAmSpec> am_spec` handle on
    #       `IndexCatalogEntry` / `CreateIndexRequest`.
    #     - Concrete AM option structs (`HnswIndexSpec`, `Bm25IndexSpec`,
    #       `TrigramIndexSpec`, ...) MUST stay outside `catalog_types.hpp` (in
    #       `src/catalog/index_am.hpp`), and zero parallel
    #       `std::optional<*IndexSpec>` fields may creep back into
    #       `catalog_types.hpp`.
    catalog_types_path = SRC_ROOT / "catalog" / "catalog_types.hpp"
    catalog_types_code = comment_re.sub(
        lambda m: "\n" * m.group(0).count("\n"),
        catalog_types_path.read_text(encoding="utf-8", errors="replace"),
    )
    concrete_am_spec_leaks = sorted(
        set(
            re.findall(
                r"\b(?!IndexAmSpec\b)[A-Za-z0-9_]*IndexSpec\b",
                catalog_types_code,
            )
        )
    )
    optional_am_spec_leaks = sorted(
        set(
            re.findall(
                r"std::optional\s*<\s*[A-Za-z0-9_]*IndexSpec\s*>",
                catalog_types_code,
            )
        )
    )
    missing_open_am_handle = (
        "struct IndexAmSpec" not in catalog_types_code
        or re.search(
            r"std::shared_ptr\s*<\s*const\s+IndexAmSpec\s*>\s*am_spec",
            catalog_types_code,
        )
        is None
    )
    if (
        concrete_am_spec_leaks
        or optional_am_spec_leaks
        or missing_open_am_handle
    ):
        failures.append(
            "Open-closed IndexAmSpec firewall (Rule 3f) violations in "
            "src/catalog/catalog_types.hpp: "
            f"concrete_specs={concrete_am_spec_leaks}, "
            f"optional_specs={optional_am_spec_leaks}, "
            f"missing_open_am_handle={missing_open_am_handle}"
        )
        print(
            "  [FAIL] Rule 3f open-closed IndexAmSpec firewall violations: "
            f"concrete_specs={concrete_am_spec_leaks}, "
            f"optional_specs={optional_am_spec_leaks}, "
            f"missing_open_am_handle={missing_open_am_handle}"
        )
    else:
        print(
            "  [OK]   Open-closed IndexAmSpec firewall (Rule 3f) enforced "
            "(src/catalog/catalog_types.hpp contains zero concrete AM specs or "
            "parallel std::optional<*IndexSpec> fields)"
        )

    # 3g. Sidecar Lifecycle Unification Firewall (`src/`):
    #     - Permanently retires the triplicated sidecar DDL journal mutators,
    #       post-commit DDL callbacks, deferred-drop callbacks, and duplicate
    #       DDL backfill types in favor of `SidecarDdlOp`,
    #       `RetiredSidecarArtifact`, `SidecarEngine`, `SidecarSyncDriver`,
    #       and `SidecarCoordinator`.
    retired_sidecar_symbols = (
        "RecordColumnarReplicaOp",
        "RecordVectorIndexOp",
        "RecordTextIndexOp",
        "SetPostCommitColumnarDdlCallback",
        "SetPostCommitVectorDdlCallback",
        "SetPostCommitTextDdlCallback",
        "SetColumnarDropCallback",
        "SetVectorIndexDropCallback",
        "SetTextIndexDropCallback",
        "SidecarBackfillKind",
        "PrebuiltColumnarBackfill",
        "prebuilt_columnar_backfill",
    )
    retired_sidecar_re = re.compile(
        r"\b(?:" + "|".join(retired_sidecar_symbols) + r")\b"
    )
    retired_sidecar_hits: list[str] = []
    for rel in sorted(all_files):
        text = comment_re.sub(
            lambda m: "\n" * m.group(0).count("\n"),
            (SRC_ROOT / rel).read_text(encoding="utf-8", errors="replace"),
        )
        found = sorted(set(retired_sidecar_re.findall(text)))
        if found:
            display_path = (
                rel.relative_to(SRC_ROOT.parent)
                if isinstance(rel, pathlib.Path) and rel.is_absolute()
                else rel
            )
            retired_sidecar_hits.append(f"{display_path}: {', '.join(found)}")

    if retired_sidecar_hits:
        failures.append(
            "Sidecar lifecycle unification firewall (Rule 3g) violations — "
            "retired triplicated sidecar symbols found in src/: "
            + "; ".join(retired_sidecar_hits)
        )
        print(
            "  [FAIL] Rule 3g retired triplicated sidecar symbols found in src/: "
            + "; ".join(retired_sidecar_hits)
        )
    else:
        print(
            "  [OK]   Sidecar lifecycle unification firewall (Rule 3g) enforced "
            "(zero retired triplicated sidecar DDL/drop/backfill symbols across src/)"
        )



def check_sidecar_scan_and_server_copy(g: DepGraph, failures: list[str]) -> None:
    """Rules 3h-3i: Enforce SidecarScanHelper and server/copy + Session firewalls."""
    memo_local = g.memo_local
    memo_sys = g.memo_sys

    # 3h. SidecarScanHelper Compile-Firewall (`src/execution/operators/`):
    #     - `execution/operators/sidecar_scan_helper.hpp` is strictly private to
    #       its own `.cpp` and the three sidecar scan operator `.cpp` TUs
    #       (`vector_index_scan.cpp`, `bm25_index_scan.cpp`,
    #       `trigram_index_scan.cpp`) — zero `.hpp` header leaks anywhere under
    #       `src/`.
    #     - `execution/operators/sidecar_scan_helper.{hpp,cpp}` MUST have zero
    #       direct or transitive includes from sidecar engine or frontend/server
    #       modules (`vector_index`, `text_index`, `columnar`, `server`, `ddl`,
    #       `parser`, `binder`, `optimizer`) and zero `<rocksdb/...>` includes.
    sidecar_helper_hdr = "execution/operators/sidecar_scan_helper.hpp"
    sidecar_helper_allowed = {
        "execution/operators/sidecar_scan_helper.cpp",
        "execution/operators/vector_index_scan.cpp",
        "execution/operators/bm25_index_scan.cpp",
        "execution/operators/trigram_index_scan.cpp",
        "execution/operators/spatial_index_scan.cpp",
        "execution/graph_query_adapter.cpp",
    }
    sidecar_helper_privacy_leaks = sorted(
        f"src/{rel}"
        for rel, incs in memo_local.items()
        if sidecar_helper_hdr in incs
        and rel != sidecar_helper_hdr
        and rel not in sidecar_helper_allowed
    )
    sidecar_helper_test_allowlist = {
        "tests/unit/sidecar_scan_helper_test.cpp",
    }
    for extra_root in (REPO_ROOT / "tests", REPO_ROOT / "benchmarks"):
        if not extra_root.exists():
            continue
        for path in sorted(extra_root.rglob("*")):
            if not path.is_file() or path.suffix not in {".hpp", ".cpp", ".h", ".cc"}:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel in sidecar_helper_test_allowlist:
                continue
            local_incs, sys_incs = parse_includes(path)
            trans_incs: set[str] = set(local_incs)
            for inc in local_incs:
                trans_incs.update(memo_local.get(inc, ()))
            if sidecar_helper_hdr in trans_incs or sidecar_helper_hdr in sys_incs:
                sidecar_helper_privacy_leaks.append(rel)
    sidecar_helper_privacy_leaks.sort()
    sidecar_helper_forbidden_mods = {
        "vector_index",
        "text_index",
        "graph_index",
        "spatial_index",
        "columnar",
        "server",
        "ddl",
        "parser",
        "binder",
        "optimizer",
    }
    sidecar_helper_dep_leaks: list[str] = []
    for rel in (
        "execution/operators/sidecar_scan_helper.hpp",
        "execution/operators/sidecar_scan_helper.cpp",
    ):
        for inc in sorted(memo_local.get(rel, set())):
            if module_of(inc) in sidecar_helper_forbidden_mods:
                sidecar_helper_dep_leaks.append(f"{rel} -> {inc}")
        for sys_inc in sorted(memo_sys.get(rel, set())):
            if sys_inc.startswith("rocksdb/"):
                sidecar_helper_dep_leaks.append(f"{rel} -> <{sys_inc}>")

    if sidecar_helper_privacy_leaks or sidecar_helper_dep_leaks:
        failures.append(
            "SidecarScanHelper firewall (Rule 3h) violations: "
            f"privacy_leaks={sidecar_helper_privacy_leaks}, "
            f"dep_leaks={sidecar_helper_dep_leaks}"
        )
        print(
            "  [FAIL] Rule 3h SidecarScanHelper firewall violations: "
            f"privacy_leaks={sidecar_helper_privacy_leaks}, "
            f"dep_leaks={sidecar_helper_dep_leaks}"
        )
    else:
        print(
            "  [OK]   SidecarScanHelper firewall (Rule 3h) enforced "
            "(private to the allowlisted sidecar scan .cpp TUs; zero "
            "vector_index/text_index/columnar/rocksdb leaks)"
        )

    # 3i. `server/copy/` & `Session` Collaborator Header Firewall:
    #     1. Inside `src/server/copy/`, ONLY `copy_executor.cpp` may include
    #        `txn/txn.hpp` or `server/session_internal.hpp` (directly or
    #        transitively).
    #     2. `server/session.hpp`, `server/session_txn.hpp`,
    #        `server/session_extended_state.hpp`,
    #        `server/session_stream_runner.hpp`, and
    #        `server/copy/session_copy_coordinator.hpp` MUST have ZERO direct or
    #        transitive includes of `txn/txn.hpp`, `server/session_internal.hpp`,
    #        or any `server/wire/*` header.
    copy_txn_leaks: list[str] = []
    for rel, incs in sorted(memo_local.items()):
        if not rel.startswith("server/copy/") or rel == "server/copy/copy_executor.cpp":
            continue
        for forbidden in ("txn/txn.hpp", "server/session_internal.hpp"):
            if forbidden in incs:
                copy_txn_leaks.append(f"{rel} -> {forbidden}")

    session_hdr_firewall_targets = (
        "server/session.hpp",
        "server/session_config.hpp",
        "server/session_txn.hpp",
        "server/session_extended_state.hpp",
        "server/session_stream_runner.hpp",
        "server/copy/session_copy_coordinator.hpp",
    )
    session_hdr_leaks: list[str] = []
    for rel in session_hdr_firewall_targets:
        for inc in sorted(memo_local.get(rel, set())):
            if (
                inc in {"txn/txn.hpp", "server/session_internal.hpp"}
                or inc.startswith("server/wire/")
            ):
                session_hdr_leaks.append(f"{rel} -> {inc}")

    if copy_txn_leaks or session_hdr_leaks:
        failures.append(
            "Server copy & Session header firewall (Rule 3i) violations: "
            f"copy_txn_leaks={copy_txn_leaks}, "
            f"session_hdr_leaks={session_hdr_leaks}"
        )
        print(
            "  [FAIL] Rule 3i server/copy & Session header firewall violations: "
            f"copy_txn_leaks={copy_txn_leaks}, "
            f"session_hdr_leaks={session_hdr_leaks}"
        )
    else:
        print(
            "  [OK]   Server copy & Session header firewall (Rule 3i) enforced "
            "(server/copy/ confines txn/session_internal to copy_executor.cpp; "
            "Session collaborator headers free of txn.hpp/session_internal/wire)"
        )



def check_scc(g: DepGraph, failures: list[str]) -> None:
    """Enforce zero strongly connected components (0 cycles) in the module DAG."""
    direct_local = g.direct_local

    # 3. Compute & enforce module-level dependency graph SCC ceiling (0 SCCs).
    mod_nodes: set[str] = set()
    mod_edges: dict[str, set[str]] = defaultdict(set)
    for rel, incs in direct_local.items():
        src_mod = module_of(rel)
        if src_mod == "<root>":
            continue
        mod_nodes.add(src_mod)
        for inc in incs:
            dst_mod = module_of(inc)
            if dst_mod != "<root>" and dst_mod != src_mod:
                mod_nodes.add(dst_mod)
                mod_edges[src_mod].add(dst_mod)

    sccs = [c for c in tarjan_scc(mod_nodes, mod_edges) if len(c) > 1]
    print("\nModule-level strongly connected components (ceiling: 0 cycles):")
    if sccs:
        for comp in sccs:
            print(f"  cycle: {' <-> '.join(comp)}")
    else:
        print("  none (acyclic module graph)")

    if sccs:
        failures.append(
            f"Module SCC ceiling exceeded (limit 0 cycles): {sccs}"
        )



def check_tu_sizes(g: DepGraph) -> None:
    """Emit non-blocking advisory warnings for human-authored TUs > 2,500 lines."""
    # 4. Non-blocking translation-unit size advisory (warning only, exit code
    #    unaffected): flag any human-authored `src/**/*.cpp` exceeding 2,500
    #    lines so future file bloat stays visible without maintaining a brittle
    #    whitelist. Auto-generated binary data blobs (compiled from upstream
    #    assets by `scripts/build_jieba_dict.py`) are excluded explicitly.
    generated_binary_assets = {
        "text/assets/jieba_dict_data.cpp",
    }
    soft_loc_limit = 2500
    oversized_tus: list[tuple[int, str]] = []
    for path in sorted(SRC_ROOT.rglob("*.cpp")):
        if not path.is_file():
            continue
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel in generated_binary_assets:
            continue
        line_count = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        if line_count > soft_loc_limit:
            oversized_tus.append((line_count, rel))

    print(f"\nTranslation-unit size advisory (non-blocking warning > {soft_loc_limit} lines):")
    print(
        f"  [OK]   excluded {len(generated_binary_assets)} generated binary "
        f"asset(s) from human-authored LOC advisory"
    )
    if oversized_tus:
        for line_count, rel in sorted(oversized_tus, reverse=True):
            print(
                f"  [WARN] src/{rel}: {line_count} lines "
                f"(exceeds {soft_loc_limit}-line guideline; consider decomposing)"
            )
    else:
        print(f"  [OK]   zero translation units exceed {soft_loc_limit} lines")



def main() -> int:
    """Run all RockSQL compile-firewall, SCC, and TU-size checks."""
    graph = build_dep_graph()
    failures: list[str] = []

    check_fan_in(graph, failures)
    check_ast_pipeline_and_foundation(graph, failures)
    check_runtime_notify_text_modules(graph, failures)
    check_storage_txn_catalog(graph, failures)
    check_dead_headers_and_module_bounds(graph, failures)
    check_wire_session_and_exec_bounds(graph, failures)
    check_tls_posix_and_rtti_hygiene(graph, failures)
    check_pipeline_and_window_firewalls(graph, failures)
    check_hash_operator_and_spill_firewalls(graph, failures)
    check_modular_isolation_2u(graph, failures)
    check_plan_and_execution_firewalls(graph, failures)
    check_test_hygiene(graph, failures)
    check_optimizer_hygiene(graph, failures)
    check_cost_model_hygiene(graph, failures)
    check_pure_logical_ir(graph, failures)
    check_logging_and_third_party(graph, failures)
    check_private_internals(graph, failures)
    check_memory_and_spill_unification(graph, failures)
    check_scheduler_unification(graph, failures)
    check_columnar_engine_firewall(graph, failures)
    check_vector_and_text_index_firewalls(graph, failures)
    check_index_am_and_sidecar_lifecycle(graph, failures)
    check_sidecar_scan_and_server_copy(graph, failures)
    check_scc(graph, failures)
    check_tu_sizes(graph)

    if failures:
        print("\nLAYER DEPENDENCY CHECK FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("\nAll compile-firewall checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
