#!/usr/bin/env python3
"""Declarative architecture guard for RockSQL's 7-library, 24-module DAG.

Scans `src/**/*.{hpp,cpp}` and unit-test targets in `CMakeLists.txt` to enforce
header fan-in ceilings, the 24-module DAG matrix, third-party confinement,
convention-based `*_internal.hpp` privacy, unit-test isolation, core C++
hygiene, zero module SCCs, and a non-blocking TU-size advisory (`> 2,500` LOC).
"""

from __future__ import annotations

import pathlib
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
TESTS_ROOT = REPO_ROOT / "tests"
CMAKE_PATH = REPO_ROOT / "CMakeLists.txt"

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
DYNAMIC_CAST_RE = re.compile(r"\bdynamic_cast\s*<")
RAW_POSIX_IO_RE = re.compile(r"::(?:open|lseek|pread|pwrite)\s*\(")
THREAD_LOCAL_RE = re.compile(r"\bthread_local\b")
RAW_SPDLOG_CALL_RE = re.compile(
    r"\bspdlog::(?:trace|debug|info|warn|error|critical|log|should_log|"
    r"default_logger|set_default_logger)\s*\("
)

# ---------------------------------------------------------------------------
# Declarative Architecture Tables
# ---------------------------------------------------------------------------

COMMON_TIERS: frozenset[str] = frozenset({"base", "types", "obs", "vector"})
COMMON_ALL: frozenset[str] = frozenset(f"common/{t}" for t in COMMON_TIERS)
STORAGE_STACK: frozenset[str] = COMMON_ALL | {"runtime", "storage", "txn", "catalog"}
SIDECAR_MODS: frozenset[str] = frozenset(
    {
        "sidecar",
        "columnar",
        "vector_index",
        "text_index",
        "graph_index",
        "spatial_index",
    }
)
ENGINE_LOWER: frozenset[str] = (
    STORAGE_STACK
    | SIDECAR_MODS
    | {
        "notify",
        "text",
        "function",
        "plan",
        "parser",
        "binder",
        "optimizer",
        "execution",
    }
)

# Allowed transitive module dependencies matching the 7-library CMake DAG
# (every module implicitly allows self-includes within itself).
MODULE_ALLOWED_DEPS: dict[str, set[str]] = {
    # 1. rocksql_common
    "common/base": set(),
    "common/types": {"common/base"},
    "common/obs": {"common/base", "common/types"},
    "common/vector": {"common/base", "common/types", "common/obs"},
    "notify": {"common/base", "common/obs"},
    "text": {"common/base"},
    "runtime": set(COMMON_ALL),
    # 2. rocksql_storage
    "storage": set(COMMON_ALL) | {"runtime"},
    "txn": set(COMMON_ALL) | {"runtime", "storage"},
    "catalog": set(COMMON_ALL) | {"runtime", "storage", "txn"},
    # 3. rocksql_sidecars
    "sidecar": set(STORAGE_STACK),
    "columnar": set(STORAGE_STACK) | {"sidecar"},
    "vector_index": set(STORAGE_STACK) | {"sidecar"},
    "text_index": set(STORAGE_STACK) | {"text", "sidecar"},
    "graph_index": set(STORAGE_STACK) | {"sidecar"},
    "spatial_index": set(STORAGE_STACK) | {"sidecar"},
    # 4. rocksql_core
    "function": set(STORAGE_STACK) | {"notify", "text"},
    "plan": set(STORAGE_STACK) | {"notify", "text", "function"},
    # 5. rocksql_frontend
    "parser": {"common/base", "common/types"},
    "binder": set(STORAGE_STACK) | {"function", "parser"},
    "optimizer": set(STORAGE_STACK)
    | {"notify", "text", "function", "plan", "parser", "binder"},
    # 6. rocksql_execution
    "execution": set(STORAGE_STACK)
    | SIDECAR_MODS
    | {"notify", "text", "function", "plan"},
    # 7. rocksql_server
    "ddl": set(ENGINE_LOWER),
    "server": set(ENGINE_LOWER) | {"ddl"},
}

FAN_IN_CEILINGS_PCT: dict[str, float] = {
    "txn/txn.hpp": 20.0,
    "txn/lock_manager.hpp": 8.0,
    "txn/ssi_manager.hpp": 8.0,
    "text/text_tokenizer.hpp": 8.0,
}
ROCKSDB_FAN_IN_CEILING_PCT = 2.5

# (label, fnmatch_header_patterns, allowed_files_or_dir_prefixes)
ThirdPartyRule = tuple[str, tuple[str, ...], tuple[str, ...]]
THIRD_PARTY_CONFINEMENT: tuple[ThirdPartyRule, ...] = (
    (
        "<rocksdb/...>",
        ("rocksdb/*",),
        (
            "storage/rocks_engine.cpp",
            "storage/rocks_engine_io.cpp",
            "storage/rocks_engine_range.cpp",
            "storage/storage_perf.cpp",
            "storage/rocks_engine_internal.hpp",
            "storage/rocks_engine_test_access.hpp",
        ),
    ),
    (
        "<pg_query.h>",
        ("pg_query.h", "pg_query.pb-c.h", "*/pg_query.h", "*/pg_query.pb-c.h"),
        ("parser/",),
    ),
    ("<asio/...>", ("asio/*", "asio.hpp"), ("server/wire/",)),
    (
        "protobuf (.pb.h / <google/protobuf/...>)",
        ("google/protobuf/*", "*.pb.h"),
        (
            "catalog/catalog_codec*.cpp",
            "columnar/pax_encoder.cpp",
            "columnar/columnar_manifest.cpp",
        ),
    ),
    ("<spdlog/...>", ("spdlog/*",), ("common/obs/logging.cpp",)),
    ("<geos_c.h>", ("geos_c.h",), ("common/types/geometry_geos.cpp",)),
    ("<geos/...> (banned C++ API)", ("geos/*", "geos.h"), ()),
    ("<simdjson.h>", ("simdjson.h", "simdjson/*"), ("common/types/",)),
    ("<re2/...>", ("re2/*",), ("common/base/text_utils.cpp",)),
    (
        "<lz4.h>/<zstd.h>",
        ("lz4*", "zstd*"),
        ("common/", "runtime/", "storage/", "text/", "columnar/"),
    ),
    (
        "<zip.h>/<expat.h>/<zlib.h>",
        ("zip.h", "expat.h", "zlib.h"),
        ("server/copy/copy_xlsx.cpp",),
    ),
    ("<CLI/...>", ("CLI/*",), ("server/cli_config.cpp",)),
)

# Non-wire CMake unit-test targets -> forbidden modules (all listed targets forbid `<asio/...>`).
UNIT_TARGET_RULES: dict[str, set[str]] = {
    "rocksql_storage_txn_tests": set(SIDECAR_MODS)
    | {
        "common/vector",
        "notify",
        "text",
        "function",
        "parser",
        "binder",
        "plan",
        "optimizer",
        "execution",
        "ddl",
        "server",
    },
    "rocksql_execution_tests": {"parser", "binder", "optimizer", "ddl", "server"},
    "rocksql_frontend_opt_tests": {"ddl", "server"},
    "rocksql_engine_unit_tests": set(),
}

# Mechanical runtime/PRNG/scratch `thread_local` allowlist (zero session/query TLS).
THREAD_LOCAL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "common/obs/blocking_wait_scope.cpp",
        "common/obs/logging.cpp",
        "common/types/geometry_geos.cpp",
        "common/types/jsonb_codec.cpp",
        "function/builtins/bytea_uuid.cpp",
        "function/builtins/math.cpp",
        "runtime/cooperative_scheduler.cpp",
    }
)

GENERATED_PROTO_HEADERS: frozenset[str] = frozenset(
    {"catalog/proto/catalog.pb.h", "columnar/proto/columnar.pb.h"}
)
GENERATED_BINARY_ASSETS: frozenset[str] = frozenset({"text/assets/jieba_dict_data.cpp"})
SOFT_TU_LOC_LIMIT = 2500


# ---------------------------------------------------------------------------
# Graph Model & Parsing Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepGraph:
    """Precomputed `#include` graph, transitive closures, and TU line counts."""

    direct_local: dict[str, list[str]] = field(default_factory=dict)
    direct_sys: dict[str, list[str]] = field(default_factory=dict)
    memo_local: dict[str, set[str]] = field(default_factory=dict)
    memo_sys: dict[str, set[str]] = field(default_factory=dict)
    known_headers: set[str] = field(default_factory=set)
    cpp_rels: list[str] = field(default_factory=list)
    tu_loc: dict[str, int] = field(default_factory=dict)
    all_files: list[pathlib.Path] = field(default_factory=list)


def module_of(rel_path: str) -> str:
    """Return the logical RockSQL module for a `src/`-relative path."""
    parts = rel_path.split("/")
    if len(parts) <= 1:
        return "<root>"
    if parts[0] == "common":
        return (
            f"common/{parts[1]}"
            if len(parts) >= 3 and parts[1] in COMMON_TIERS
            else "common/<unexpected>"
        )
    return parts[0]


def parse_includes_from_lines(lines: list[str]) -> tuple[list[str], list[str]]:
    """Return `(local_includes, system_includes)` from file lines."""
    local_incs: list[str] = []
    sys_incs: list[str] = []
    for line in lines:
        if match := INCLUDE_RE.match(line):
            (local_incs if match.group(1) == '"' else sys_incs).append(match.group(2))
    return local_incs, sys_incs


def compute_closures(
    known_headers: set[str],
    direct_local: dict[str, list[str]],
    direct_sys: dict[str, list[str]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Compute exact transitive local and system `#include` closures (cycle-safe)."""
    memo_local: dict[str, set[str]] = {}
    memo_sys: dict[str, set[str]] = {}

    for root in sorted(set(direct_local) | set(direct_sys)):
        loc_set: set[str] = set()
        sys_set: set[str] = set(direct_sys.get(root, ()))
        visited: set[str] = {root}
        stack: list[str] = [root]
        while stack:
            cur = stack.pop()
            for inc in direct_local.get(cur, ()):
                loc_set.add(inc)
                if inc in known_headers and inc not in visited:
                    visited.add(inc)
                    sys_set.update(direct_sys.get(inc, ()))
                    stack.append(inc)
        memo_local[root] = loc_set
        memo_sys[root] = sys_set
    return memo_local, memo_sys


def build_dep_graph(src_root: pathlib.Path = SRC_ROOT) -> DepGraph:
    """Scan `src/` in a single pass and build its transitive `#include` graph."""
    all_files = sorted(src_root.rglob("*.hpp")) + sorted(src_root.rglob("*.cpp"))
    direct_local: dict[str, list[str]] = {}
    direct_sys: dict[str, list[str]] = {}
    known_headers: set[str] = set()
    cpp_rels: list[str] = []
    tu_loc: dict[str, int] = {}

    for path in all_files:
        rel = path.relative_to(src_root).as_posix()
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if path.suffix == ".hpp":
            known_headers.add(rel)
        else:
            cpp_rels.append(rel)
            tu_loc[rel] = len(lines)
        direct_local[rel], direct_sys[rel] = parse_includes_from_lines(lines)

    memo_local, memo_sys = compute_closures(known_headers, direct_local, direct_sys)
    return DepGraph(
        direct_local,
        direct_sys,
        memo_local,
        memo_sys,
        known_headers,
        cpp_rels,
        tu_loc,
        all_files,
    )


def tarjan_scc(nodes: set[str], edges: dict[str, set[str]]) -> list[list[str]]:
    """Compute strongly connected components using Tarjan's algorithm."""
    index, indices, lowlink, stack, on_stack, sccs = 0, {}, {}, [], set(), []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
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


def parse_cmake_executable_sources(
    cmake_path: pathlib.Path, target_name: str
) -> list[str] | None:
    """Extract concrete source paths from a multi-line `add_executable(...)` block."""
    cleaned = "\n".join(
        line.split("#", 1)[0]
        for line in cmake_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
    )
    match = re.search(
        r'\badd_executable\s*\(\s*"?'
        + re.escape(target_name)
        + r'"?(?=\s|\))([^)]*)\)',
        cleaned,
        re.DOTALL,
    )
    if not match:
        return None
    suffixes = (".cpp", ".cc", ".cxx", ".c", ".hpp", ".h")
    return [
        tok.strip('"')
        for tok in match.group(1).split()
        if tok.strip('"').endswith(suffixes)
    ]


def _collect_test_tu_closures(
    src_path: pathlib.Path, g: DepGraph
) -> tuple[set[str], set[str]]:
    """Compute transitive local and system include closures for one test TU."""
    tu_local: set[str] = set()
    tu_sys: set[str] = set()
    visited, worklist, tests_root = (
        {src_path.resolve()},
        [src_path],
        TESTS_ROOT.resolve(),
    )
    while worklist:
        cur = worklist.pop()
        loc_incs, sys_incs = parse_includes_from_lines(
            cur.read_text(encoding="utf-8", errors="replace").splitlines()
        )
        tu_sys.update(sys_incs)
        for inc in loc_incs:
            tu_local.add(inc)
            if inc in g.memo_local:
                tu_local.update(g.memo_local[inc])
                tu_sys.update(g.memo_sys.get(inc, ()))
                continue
            for cand in (cur.parent / inc, REPO_ROOT / inc):
                resolved = cand.resolve()
                if (
                    resolved.is_file()
                    and resolved not in visited
                    and tests_root in resolved.parents
                ):
                    visited.add(resolved)
                    worklist.append(resolved)
                    break
    return tu_local, tu_sys


def _report(ok: bool, ok_msg: str, fail_msg: str, failures: list[str]) -> None:
    tag = "[OK]  " if ok else "[FAIL]"
    print(f"  {tag} {ok_msg if ok else fail_msg}")
    if not ok:
        failures.append(fail_msg)


# ---------------------------------------------------------------------------
# Architecture Guard Checks
# ---------------------------------------------------------------------------


def check_fan_in(g: DepGraph, failures: list[str]) -> None:
    """Enforce transitive `.cpp` fan-in ceilings for heavy headers and RocksDB."""
    total = len(g.cpp_rels)
    print(
        f"Scanned {len(g.known_headers)} headers and {total} translation units under src/."
    )
    print("\nHeader fan-in across src/**/*.cpp:")
    rows = [
        (hdr, sum(1 for c in g.cpp_rels if hdr in g.memo_local.get(c, ())), lim)
        for hdr, lim in FAN_IN_CEILINGS_PCT.items()
    ] + [
        (
            "<rocksdb/...>",
            sum(
                1
                for c in g.cpp_rels
                if any(i.startswith("rocksdb/") for i in g.memo_sys.get(c, ()))
            ),
            ROCKSDB_FAN_IN_CEILING_PCT,
        )
    ]
    for label, count, lim in rows:
        pct = (100.0 * count / total) if total else 0.0
        status = "OK" if pct <= lim else "FAIL"
        print(
            f"  [{status}] {label:<26s}: {count:3d}/{total} ({pct:5.1f}%, limit <= {lim:.1f}%)"
        )
        if pct > lim:
            failures.append(
                f"{label} fan-in {pct:.1f}% ({count}/{total}) exceeds {lim:.1f}%"
            )


def check_module_dag(
    g: DepGraph, failures: list[str], src_root: pathlib.Path | None = SRC_ROOT
) -> None:
    """Enforce `MODULE_ALLOWED_DEPS`, `common/` leaf, wire/stats, and RocksEngine bounds."""
    dag_leaks, stats_leaks, wire_leaks, rocks_leaks = [], [], [], []
    for rel, incs in sorted(g.memo_local.items()):
        src_mod = module_of(rel)
        if rel != "main.cpp":
            allowed = MODULE_ALLOWED_DEPS.get(src_mod)
            if allowed is None:
                dag_leaks.append(f"{rel} (unregistered module '{src_mod}')")
            else:
                dag_leaks.extend(
                    f"{rel} -> {i} ({src_mod} !-> {dst})"
                    for i in sorted(incs)
                    if (dst := module_of(i)) != src_mod and dst not in allowed
                )
        if rel.startswith("execution/stats/"):
            stats_leaks.extend(
                f"{rel} -> {i}"
                for i in sorted(incs)
                if i.startswith(("optimizer/", "server/"))
            )
        if not rel.startswith("server/wire/") and rel != "main.cpp":
            wire_leaks.extend(
                f"{rel} -> {i}" for i in sorted(incs) if i.startswith("server/wire/")
            )
        if rel.startswith("execution/") and "storage/rocks_engine.hpp" in incs:
            rocks_leaks.append(f"{rel} -> storage/rocks_engine.hpp")
        if (
            rel != "storage/rocks_engine.cpp"
            and "storage/rocks_engine_test_access.hpp" in incs
        ):
            rocks_leaks.append(f"{rel} -> storage/rocks_engine_test_access.hpp")

    common_bad = (
        sorted(
            p.relative_to(src_root).as_posix()
            for p in (src_root / "common").iterdir()
            if p.is_file() or (p.is_dir() and p.name not in COMMON_TIERS)
        )
        if src_root is not None and (src_root / "common").is_dir()
        else []
    )
    _report(
        not dag_leaks,
        f"24-module 7-library DAG enforced ({len(MODULE_ALLOWED_DEPS)} modules)",
        f"Module DAG violations: {dag_leaks}",
        failures,
    )
    _report(
        not common_bad,
        "src/common/ zero-root 4-tier leaf enforced (base -> types -> obs -> vector)",
        f"Unexpected src/common/ entries: {common_bad}",
        failures,
    )
    _report(
        not stats_leaks,
        "src/execution/stats/ has zero optimizer/ or server/ transitive includes",
        f"execution/stats/ leaks: {stats_leaks}",
        failures,
    )
    _report(
        not wire_leaks,
        "server/wire/* strictly isolated to src/server/wire/ and src/main.cpp",
        f"server/wire/ leaks: {wire_leaks}",
        failures,
    )
    _report(
        not rocks_leaks,
        "storage/rocks_engine.hpp forbidden in execution/ & test_access confined",
        f"RocksEngine header violations: {rocks_leaks}",
        failures,
    )


def check_third_party_confinement(g: DepGraph, failures: list[str]) -> None:
    """Enforce transitive third-party header confinement across `src/`."""
    leaks: list[str] = []
    all_rels = sorted(set(g.memo_sys) | set(g.memo_local))
    for name, patterns, allowed in THIRD_PARTY_CONFINEMENT:
        for rel in all_rels:
            if any(
                rel.startswith(p)
                if p.endswith("/")
                else (rel.count("/") == p.count("/") and fnmatchcase(rel, p))
                for p in allowed
            ):
                continue
            incs = g.memo_sys.get(rel, set()) | g.memo_local.get(rel, set())
            if hits := sorted(
                i for i in incs if any(fnmatchcase(i, pat) for pat in patterns)
            ):
                leaks.append(f"{name}: {rel} -> {hits}")
    _report(
        not leaks,
        f"Third-party confinement enforced ({len(THIRD_PARTY_CONFINEMENT)} library rules)",
        f"Third-party leaks: {leaks}",
        failures,
    )


def check_internal_header_privacy(g: DepGraph, failures: list[str]) -> None:
    """Enforce convention-based `*_internal.hpp` module privacy."""
    leaks = [
        f"{rel} -> {inc}"
        for rel, incs in sorted(g.memo_local.items())
        for inc in sorted(incs)
        if inc.endswith("_internal.hpp")
        and inc != rel
        and (
            module_of(rel) != module_of(inc)
            or (
                inc == "server/session_internal.hpp"
                and (rel.startswith("server/wire/") or rel == "server/session.hpp")
            )
        )
    ]
    _report(
        not leaks,
        "Convention-based *_internal.hpp privacy enforced (incl. session_internal vs wire/)",
        f"Internal header privacy leaks: {leaks}",
        failures,
    )


def check_unit_target_isolation(
    g: DepGraph, failures: list[str], cmake_path: pathlib.Path = CMAKE_PATH
) -> None:
    """Verify non-wire unit-test targets in `CMakeLists.txt` obey layer isolation."""
    missing, leaks = [], []
    for target, forbidden_mods in UNIT_TARGET_RULES.items():
        sources = parse_cmake_executable_sources(cmake_path, target)
        if not sources:
            missing.append(target)
            continue
        for rel_src in sources:
            src_path = REPO_ROOT / rel_src
            if not src_path.is_file():
                missing.append(f"{target}:{rel_src}")
                continue
            tu_local, tu_sys = _collect_test_tu_closures(src_path, g)
            leaks.extend(
                f"{target} ({rel_src}) -> {i}"
                for i in sorted(tu_local)
                if module_of(i) in forbidden_mods
            )
            leaks.extend(
                f"{target} ({rel_src}) -> <{i}>"
                for i in sorted(tu_local | tu_sys)
                if i == "asio.hpp" or i.startswith("asio/")
            )
    _report(
        not missing and not leaks,
        f"Unit-test target isolation enforced ({len(UNIT_TARGET_RULES)} CMake targets)",
        f"Unit-test isolation violations: missing={missing}, leaks={leaks}",
        failures,
    )


def check_cpp_hygiene(
    g: DepGraph, failures: list[str], src_root: pathlib.Path = SRC_ROOT
) -> None:
    """Enforce canonical includes, zero `dynamic_cast<`, POSIX I/O, and TLS bounds."""
    non_canonical = [
        f'{rel} -> "{inc}"'
        for rel, incs in sorted(g.direct_local.items())
        for inc in incs
        if inc.startswith(("./", "../"))
        or "/../" in inc
        or "/./" in inc
        or (
            bool(g.known_headers)
            and inc not in g.known_headers
            and inc not in GENERATED_PROTO_HEADERS
        )
    ] + [
        f"{rel} -> <{inc}> (use quoted include for project header)"
        for rel, incs in sorted(g.direct_sys.items())
        for inc in incs
        if inc in g.known_headers or inc in GENERATED_PROTO_HEADERS
    ]
    dyn_hits, posix_hits, raw_spdlog, unexpected_tls = [], [], [], set()
    for path in g.all_files:
        rel = path.relative_to(src_root).as_posix()
        code = COMMENT_RE.sub(
            lambda m: "\n" * m.group(0).count("\n"),
            path.read_text(encoding="utf-8", errors="replace"),
        )
        check_posix, check_tls, check_spdlog = (
            rel.startswith(("ddl/", "execution/")),
            rel not in THREAD_LOCAL_ALLOWLIST,
            rel != "common/obs/logging.cpp",
        )
        for lineno, line in enumerate(code.splitlines(), 1):
            if DYNAMIC_CAST_RE.search(line):
                dyn_hits.append(f"{rel}:{lineno}")
            if check_posix and RAW_POSIX_IO_RE.search(line):
                posix_hits.append(f"{rel}:{lineno}")
            if check_tls and THREAD_LOCAL_RE.search(line):
                unexpected_tls.add(rel)
            if check_spdlog and RAW_SPDLOG_CALL_RE.search(line):
                raw_spdlog.append(f"{rel}:{lineno}")

    _report(
        not non_canonical,
        "Canonical src/-relative local #includes enforced (zero '../', './', or <repo_hdr>)",
        f"Non-canonical/relative #includes: {non_canonical}",
        failures,
    )
    _report(
        not dyn_hits,
        "Zero dynamic_cast<...> uses across src/",
        f"RTTI dynamic_cast<...> violations: {dyn_hits}",
        failures,
    )
    _report(
        not posix_hits,
        "Zero raw POSIX ::open/::lseek/::pread/::pwrite in ddl/ and execution/",
        f"Raw POSIX I/O violations: {posix_hits}",
        failures,
    )
    _report(
        not unexpected_tls and not raw_spdlog,
        f"thread_local confined to {len(THREAD_LOCAL_ALLOWLIST)}-file allowlist & zero raw spdlog::*",
        f"TLS/logging hygiene violations: tls={sorted(unexpected_tls)}, spdlog={raw_spdlog}",
        failures,
    )


def check_module_sccs(g: DepGraph, failures: list[str]) -> None:
    """Enforce zero strongly connected components (0 cycles) in the module graph."""
    mod_nodes: set[str] = set()
    mod_edges: dict[str, set[str]] = defaultdict(set)
    for rel, incs in g.direct_local.items():
        if (src_mod := module_of(rel)) == "<root>":
            continue
        mod_nodes.add(src_mod)
        for inc in incs:
            if (dst_mod := module_of(inc)) not in {"<root>", src_mod}:
                mod_nodes.add(dst_mod)
                mod_edges[src_mod].add(dst_mod)

    sccs = [comp for comp in tarjan_scc(mod_nodes, mod_edges) if len(comp) > 1]
    print("\nModule-level strongly connected components (ceiling: 0 cycles):")
    if sccs:
        for comp in sccs:
            print(f"  cycle: {' <-> '.join(comp)}")
        failures.append(f"Module SCC ceiling exceeded (limit 0 cycles): {sccs}")
    else:
        print("  none (acyclic module graph)")


def check_tu_sizes(g: DepGraph) -> None:
    """Emit non-blocking advisory warnings for human-authored TUs > 2,500 LOC."""
    oversized = sorted(
        (
            (loc, rel)
            for rel, loc in g.tu_loc.items()
            if rel not in GENERATED_BINARY_ASSETS and loc > SOFT_TU_LOC_LIMIT
        ),
        reverse=True,
    )
    print(
        f"\nTranslation-unit size advisory (non-blocking warning > {SOFT_TU_LOC_LIMIT} lines):"
    )
    print(
        f"  [OK]   excluded {len(GENERATED_BINARY_ASSETS)} generated binary asset(s) from human-authored LOC advisory"
    )
    for loc, rel in oversized:
        print(
            f"  [WARN] src/{rel}: {loc} lines (exceeds {SOFT_TU_LOC_LIMIT}-line guideline; consider decomposing)"
        )
    if not oversized:
        print(f"  [OK]   zero translation units exceed {SOFT_TU_LOC_LIMIT} lines")


def main() -> int:
    """Run all RockSQL declarative architecture, hygiene, SCC, and TU-size checks."""
    graph = build_dep_graph()
    failures: list[str] = []

    check_fan_in(graph, failures)
    print("\nArchitecture & hygiene invariants:")
    check_module_dag(graph, failures)
    check_third_party_confinement(graph, failures)
    check_internal_header_privacy(graph, failures)
    check_unit_target_isolation(graph, failures)
    check_cpp_hygiene(graph, failures)
    check_module_sccs(graph, failures)
    check_tu_sizes(graph)

    if failures:
        print("\nLAYER DEPENDENCY CHECK FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    print("\nAll architecture guard checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
