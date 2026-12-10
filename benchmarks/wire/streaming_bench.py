# =============================================================================
# benchmarks/wire/streaming_bench.py — Layer 3 psycopg3 Wire Streaming Bench
# =============================================================================
#
# Measures sustained PostgreSQL v3 extended-protocol result streaming over TCP
# using `psycopg` (`%t` text wire format, `PortalSuspended` pagination via
# `cur.stream(..., size=fetch_size)`), emitting structured JSON on stdout for
# `benchmarks/lib/wire_runner.py`.
# =============================================================================

from __future__ import annotations

import argparse
import json
import sys
import time

import psycopg


def run_streaming_benchmark(
    *,
    host: str,
    port: int,
    user: str,
    dbname: str,
    rows: int,
    warmup: int,
    runs: int,
    fetch_size: int,
) -> dict[str, object]:
    """Stream up to `rows` rows from `wire_accounts` using `%t` text format."""
    sql = "SELECT aid, abalance, filler FROM wire_accounts LIMIT %t"
    elapsed_ms_samples: list[float] = []
    rows_per_sec_samples: list[float] = []
    last_rows_fetched = 0

    with psycopg.connect(
        host=host,
        port=port,
        user=user,
        dbname=dbname,
        autocommit=True,
        sslmode="disable",
    ) as conn:
        for _ in range(max(0, warmup)):
            with conn.cursor() as cur:
                count = 0
                for _row in cur.stream(sql, (rows,), size=fetch_size):
                    count += 1
                if count <= 0:
                    raise RuntimeError(
                        "wire_accounts returned 0 rows during streaming warmup"
                    )

        for _ in range(max(1, runs)):
            with conn.cursor() as cur:
                t0 = time.perf_counter()
                count = 0
                for _row in cur.stream(sql, (rows,), size=fetch_size):
                    count += 1
                elapsed_sec = max(1e-9, time.perf_counter() - t0)
                if count <= 0:
                    raise RuntimeError(
                        "wire_accounts returned 0 rows during streaming run"
                    )
                last_rows_fetched = count
                elapsed_ms_samples.append(elapsed_sec * 1000.0)
                rows_per_sec_samples.append(float(count) / elapsed_sec)

    return {
        "id": "wire/streaming_fetch_100k",
        "rows_requested": rows,
        "rows_fetched": last_rows_fetched,
        "fetch_size": fetch_size,
        "elapsed_ms_samples": elapsed_ms_samples,
        "rows_per_sec_samples": rows_per_sec_samples,
        "error_count": 0,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RockSQL Layer 3 psycopg3 streaming wire benchmark",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--user", default="rocksql")
    parser.add_argument("--dbname", default="rocksql")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--fetch-size", type=int, default=2048)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    payload = run_streaming_benchmark(
        host=args.host,
        port=args.port,
        user=args.user,
        dbname=args.dbname,
        rows=args.rows,
        warmup=args.warmup,
        runs=args.runs,
        fetch_size=args.fetch_size,
    )
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
