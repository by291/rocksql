#!/usr/bin/env python3
"""Verify RockSQL compile-firewall invariants, header fan-in, and module SCCs.

Scans `src/**/*.{hpp,cpp}` to compute exact transitive include closures and
module-level dependency graphs, failing with a non-zero exit code if any
compile-firewall boundary regresses.
"""

from __future__ import annotations

import pathlib
import re
import sys
from collections import defaultdict

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')

DOMAIN_MODULES = {
    "storage",
    "txn",
    "catalog",
    "parser",
    "binder",
    "function",
    "planner",
    "optimizer",
    "execution",
    "server",
}

# Wave 0 transitive fan-in ceilings across all `src/**/*.cpp` translation units.
# Tightened further as later waves decouple spill primitives and catalog layers.
FAN_IN_CEILINGS_PCT: dict[str, float] = {
    "txn/spill_store.hpp": 35.0,
    "txn/txn.hpp": 20.0,
    "txn/lock_manager.hpp": 20.0,
    "txn/ssi_manager.hpp": 20.0,
}
ROCKSDB_FAN_IN_CEILING_PCT = 8.0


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
    return parts[0] if len(parts) > 1 else "<root>"


def main() -> int:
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

    # Compute transitive closure for every file in `src/`.
    memo_local: dict[str, set[str]] = {}
    memo_sys: dict[str, set[str]] = {}

    def closure(rel: str, visiting: set[str] | None = None) -> tuple[set[str], set[str]]:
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

    failures: list[str] = []

    # 1. Compute transitive `.cpp` fan-in for heavy headers and `<rocksdb/...>`.
    cpp_rels = [p.relative_to(SRC_ROOT).as_posix() for p in cpp_files]
    total_cpps = len(cpp_rels)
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

    # 2a. `parser/ast.hpp` must stay decoupled from storage/txn/catalog/rocksdb.
    ast_forbidden = {
        "txn/txn.hpp",
        "txn/lock_manager.hpp",
        "txn/spill_store.hpp",
        "catalog/catalog.hpp",
    }
    ast_hits = sorted(ast_forbidden & memo_local.get("parser/ast.hpp", set()))
    ast_rocks = sorted(
        inc for inc in memo_sys.get("parser/ast.hpp", set()) if inc.startswith("rocksdb/")
    )
    if ast_hits or ast_rocks:
        failures.append(
            f"parser/ast.hpp leaks forbidden headers: local={ast_hits}, rocksdb={ast_rocks}"
        )
        print(f"  [FAIL] parser/ast.hpp leaks: {ast_hits + ast_rocks}")
    else:
        print("  [OK]   parser/ast.hpp has zero txn/catalog/rocksdb transitive includes")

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

    # 2d. `src/common/` headers must not depend on any higher domain module.
    common_leaks: list[str] = []
    for path in hpp_files:
        rel = path.relative_to(SRC_ROOT).as_posix()
        if not rel.startswith("common/"):
            continue
        for inc in direct_local[rel]:
            if module_of(inc) in DOMAIN_MODULES:
                common_leaks.append(f"{rel} -> {inc}")
    if common_leaks:
        failures.append(f"src/common/ headers include domain modules: {common_leaks}")
        print(f"  [FAIL] src/common/ domain leaks: {common_leaks}")
    else:
        print("  [OK]   src/common/ headers have zero upward domain module includes")

    # 2e. `src/execution/` must never include `storage/rocks_engine.hpp` OR any
    #     `<rocksdb/...>` header (direct or transitive, e.g. via `txn_iterator.hpp`),
    #     except the single isolated telemetry bridge `execution/perf_profiler.cpp`
    #     which reads RocksDB's thread-local `PerfContext`/`IOStatsContext`.
    EXEC_ROCKSDB_ALLOWLIST = {"execution/perf_profiler.cpp"}
    exec_rocks_engine = sorted(
        rel
        for rel, incs in memo_local.items()
        if rel.startswith("execution/") and "storage/rocks_engine.hpp" in incs
    )
    exec_transitive_rocks = sorted(
        rel
        for rel, incs in memo_sys.items()
        if rel.startswith("execution/")
        and rel not in EXEC_ROCKSDB_ALLOWLIST
        and any(inc.startswith("rocksdb/") for inc in incs)
    )
    if exec_rocks_engine or exec_transitive_rocks:
        failures.append(
            f"execution/ leaks RocksEngine or <rocksdb/...>: "
            f"rocks_engine={exec_rocks_engine}, transitive_rocks={exec_transitive_rocks}"
        )
        print(
            f"  [FAIL] execution/ RocksEngine/RocksDB leaks: "
            f"{exec_rocks_engine + exec_transitive_rocks}"
        )
    else:
        print(
            "  [OK]   src/execution/ has zero storage/rocks_engine.hpp and zero "
            "transitive <rocksdb/...> includes (except isolated perf_profiler.cpp)"
        )

    # 2f. `src/storage/` must never include `txn/` or `catalog/` (acyclic base).
    storage_upward = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("storage/")
        for inc in incs
        if module_of(inc) in {"txn", "catalog"}
    )
    if storage_upward:
        failures.append(
            f"src/storage/ includes txn/ or catalog/: {storage_upward}"
        )
        print(f"  [FAIL] src/storage/ upward leaks: {storage_upward}")
    else:
        print("  [OK]   src/storage/ has zero txn/ or catalog/ includes")

    # 2g. `src/txn/` must never include `catalog/` (decoupled via TxnCommitParticipant).
    txn_catalog = sorted(
        f"{rel} -> {inc}"
        for rel, incs in memo_local.items()
        if rel.startswith("txn/")
        for inc in incs
        if module_of(inc) == "catalog"
    )
    if txn_catalog:
        failures.append(f"src/txn/ includes catalog/: {txn_catalog}")
        print(f"  [FAIL] src/txn/ catalog leaks: {txn_catalog}")
    else:
        print("  [OK]   src/txn/ has zero catalog/ includes")

    # 2h. Removed dead headers must not reappear in includes.
    dead_refs = [
        rel
        for rel, incs in direct_local.items()
        if "common/shared_gate.hpp" in incs
    ]
    if dead_refs:
        failures.append(f"Deleted header common/shared_gate.hpp still included by: {dead_refs}")
        print(f"  [FAIL] common/shared_gate.hpp still referenced by: {dead_refs}")
    else:
        print("  [OK]   zero references to deleted dead headers")

    # 3. Report module-level dependency graph SCCs (visibility for future waves).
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
    print("\nModule-level strongly connected components (informational):")
    if sccs:
        for comp in sccs:
            print(f"  cycle: {' <-> '.join(comp)}")
    else:
        print("  none (acyclic module graph)")

    if failures:
        print("\nLAYER DEPENDENCY CHECK FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("\nAll compile-firewall checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
