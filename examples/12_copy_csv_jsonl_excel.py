#!/usr/bin/env python3
"""
12_copy_csv_jsonl_excel.py — Extended COPY Protocol Showcase (CSV / JSONL / Excel .xlsx)

Uses a tiny zero-dependency PostgreSQL v3 client built purely on the Python 3
standard library (`socket`, `struct`, `zipfile`, `xml.etree.ElementTree`) to
demonstrate RockSQL's native streaming COPY protocol over the wire (identical
to `psql \\copy` and `psycopg3 cur.copy()` — works out-of-the-box without
enabling server-side `--copy-dir`):

  Demo A — Streaming CSV Import (`HEADER 'match'`, `ON_ERROR 'ignore'`, `WHERE`):
    Streams CSV rows with an intentional malformed row and a `WHERE` filter
    into a table with `GENERATED ALWAYS AS IDENTITY` and `DEFAULT` columns.

  Demo B — JSONL / NDJSON Import & Query Export (JSONB + VECTOR + ARRAY):
    Streams JSONL records carrying nested `JSONB`, `VECTOR(3)` embeddings, and
    `INT4[]` tags, runs a vector nearest-neighbor query, and streams the result
    back out as `JSONL` via `COPY (SELECT ...) TO STDOUT`.

  Demo C — Native Excel `.xlsx` Export & Re-Import Over Wire:
    Exports an analytical report to a real ECMA-376 `.xlsx` workbook over the
    PostgreSQL binary COPY wire (`overall_format = 1`), inspects the generated
    ZIP/OOXML sheets with Python's built-in `zipfile` + `xml.etree.ElementTree`,
    streams the `.xlsx` bytes right back into a new table, and queries live
    telemetry from `pg_catalog.rocksql_copy_stats`.

Usage:
  python3 examples/12_copy_csv_jsonl_excel.py --host 127.0.0.1 --port 7654
"""

from __future__ import annotations

import argparse
import io
import json
import socket
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile


class PgError(RuntimeError):
    def __init__(self, sqlstate: str, message: str) -> None:
        super().__init__(f"[{sqlstate}] {message}")
        self.sqlstate = sqlstate
        self.message = message


class MiniPgCopyClient:
    """Zero-dependency PostgreSQL v3 client supporting Simple Query and COPY IN/OUT."""

    def __init__(self, host: str, port: int, user: str = "postgres") -> None:
        self._sock = socket.create_connection((host, port), timeout=10.0)
        self._startup(user)

    def close(self) -> None:
        try:
            self._sock.sendall(b"X" + struct.pack("!I", 4))
        except OSError:
            pass
        self._sock.close()

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        remaining = n
        while remaining > 0:
            data = self._sock.recv(remaining)
            if not data:
                raise EOFError("Connection closed by server")
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def _read_msg(self) -> tuple[str, bytes]:
        hdr = self._recv_exact(5)
        msg_type = chr(hdr[0])
        length = struct.unpack("!I", hdr[1:5])[0]
        payload = self._recv_exact(length - 4) if length > 4 else b""
        return msg_type, payload

    @staticmethod
    def _parse_error(payload: bytes) -> PgError:
        fields = {}
        idx = 0
        while idx < len(payload) and payload[idx] != 0:
            code = chr(payload[idx])
            end = payload.index(0, idx + 1)
            fields[code] = payload[idx + 1 : end].decode("utf-8", errors="replace")
            idx = end + 1
        return PgError(fields.get("C", "?????"), fields.get("M", "unknown error"))

    def _startup(self, user: str) -> None:
        body = (
            struct.pack("!I", 196608)
            + b"user\x00"
            + user.encode()
            + b"\x00database\x00postgres\x00\x00"
        )
        self._sock.sendall(struct.pack("!I", len(body) + 4) + body)
        while True:
            t, payload = self._read_msg()
            if t == "Z":
                return
            if t == "E":
                raise self._parse_error(payload)

    def query(self, sql: str) -> list[list[str | None]]:
        data = sql.encode("utf-8") + b"\x00"
        self._sock.sendall(b"Q" + struct.pack("!I", len(data) + 4) + data)
        rows: list[list[str | None]] = []
        err: PgError | None = None
        while True:
            t, payload = self._read_msg()
            if t == "D":
                ncols = struct.unpack("!H", payload[:2])[0]
                pos = 2
                row: list[str | None] = []
                for _ in range(ncols):
                    flen = struct.unpack("!i", payload[pos : pos + 4])[0]
                    pos += 4
                    if flen == -1:
                        row.append(None)
                    else:
                        row.append(payload[pos : pos + flen].decode("utf-8"))
                        pos += flen
                rows.append(row)
            elif t == "E":
                err = self._parse_error(payload)
            elif t == "Z":
                if err is not None:
                    raise err
                return rows

    def copy_in(
        self, sql: str, raw_bytes: bytes, chunk_size: int = 16384
    ) -> tuple[int, str]:
        data = sql.encode("utf-8") + b"\x00"
        self._sock.sendall(b"Q" + struct.pack("!I", len(data) + 4) + data)
        overall_fmt = -1
        tag = ""
        err: PgError | None = None

        while True:
            t, payload = self._read_msg()
            if t == "G":  # CopyInResponse
                overall_fmt = payload[0]
                for off in range(0, len(raw_bytes), chunk_size):
                    chunk = raw_bytes[off : off + chunk_size]
                    self._sock.sendall(b"d" + struct.pack("!I", 4 + len(chunk)) + chunk)
                self._sock.sendall(b"c" + struct.pack("!I", 4))
            elif t == "C":
                tag = payload.rstrip(b"\x00").decode("utf-8")
            elif t == "E":
                err = self._parse_error(payload)
            elif t == "Z":
                if err is not None:
                    raise err
                return overall_fmt, tag

    def copy_out(self, sql: str) -> tuple[int, bytes, str]:
        data = sql.encode("utf-8") + b"\x00"
        self._sock.sendall(b"Q" + struct.pack("!I", len(data) + 4) + data)
        overall_fmt = -1
        chunks: list[bytes] = []
        tag = ""
        err: PgError | None = None

        while True:
            t, payload = self._read_msg()
            if t == "H":  # CopyOutResponse
                overall_fmt = payload[0]
            elif t == "d":  # CopyData
                chunks.append(payload)
            elif t == "C":
                tag = payload.rstrip(b"\x00").decode("utf-8")
            elif t == "E":
                err = self._parse_error(payload)
            elif t == "Z":
                if err is not None:
                    raise err
                return overall_fmt, b"".join(chunks), tag


def run_demo(host: str, port: int) -> None:
    client = MiniPgCopyClient(host, port)
    try:
        client.query("DROP SCHEMA IF EXISTS copy_demo CASCADE;")
        client.query("CREATE SCHEMA copy_demo;")
        client.query("SET search_path = copy_demo, public;")

        # ---------------------------------------------------------------------
        # Demo A: Streaming CSV Import (HEADER 'match' + ON_ERROR 'ignore' + WHERE)
        # ---------------------------------------------------------------------
        print(
            "== Demo A: Streaming CSV Import (HEADER 'match', ON_ERROR 'ignore', WHERE) =="
        )
        client.query(
            """
            CREATE TABLE sales (
                id INT8 GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                region TEXT NOT NULL,
                product TEXT NOT NULL,
                amount NUMERIC(10, 2) NOT NULL,
                sale_date DATE NOT NULL,
                channel TEXT DEFAULT 'online'
            );
            """
        )

        csv_payload = (
            b"region,product,amount,sale_date\n"
            b"APAC,RockSQL Pro,199.50,2026-10-01\n"
            b"EMEA,Bad Row,not_a_number,2026-10-02\n"
            b"EMEA,RockSQL Cloud,45.00,2026-10-03\n"
            b"NA,RockSQL Enterprise,1250.00,2026-10-04\n"
            b"APAC,RockSQL Vector,420.75,2026-10-05\n"
        )

        fmt_code, tag = client.copy_in(
            "COPY sales (region, product, amount, sale_date) FROM STDIN "
            "WITH (FORMAT csv, HEADER 'match', ON_ERROR 'ignore') "
            "WHERE amount >= 100.00",
            csv_payload,
        )
        print(f"  Imported CSV (wire_format={fmt_code}): {tag}")
        assert fmt_code == 0 and tag == "COPY 3", (fmt_code, tag)

        rows = client.query(
            "SELECT id, region, product, amount, channel FROM sales ORDER BY id;"
        )
        for r in rows:
            print(f"    row={r}")
        assert len(rows) == 3
        assert all(r[4] == "online" for r in rows)

        # ---------------------------------------------------------------------
        # Demo B: JSONL Import & Query Export (JSONB + VECTOR(3) + INT4[])
        # ---------------------------------------------------------------------
        print("\n== Demo B: JSONL Import & Vector Query Export ==")
        client.query(
            """
            CREATE TABLE catalog_items (
                sku INT4 PRIMARY KEY,
                title TEXT NOT NULL,
                attrs JSONB,
                embedding VECTOR(3),
                tags INT4[]
            );
            """
        )
        jsonl_in = (
            "\n".join(
                [
                    json.dumps(
                        {
                            "sku": 101,
                            "title": "Vector Engine",
                            "attrs": {"tier": "core", "simd": True},
                            "embedding": [1.0, 0.0, 0.0],
                            "tags": [1, 2],
                        }
                    ),
                    json.dumps(
                        {
                            "sku": 102,
                            "title": "Columnar PAX",
                            "attrs": {"tier": "htap", "codec": "zstd"},
                            "embedding": [0.0, 1.0, 0.0],
                            "tags": [3, 4],
                        }
                    ),
                    json.dumps(
                        {
                            "sku": 103,
                            "title": "Excel COPY Streamer",
                            "attrs": {
                                "tier": "wire",
                                "formats": ["csv", "jsonl", "xlsx"],
                            },
                            "embedding": [0.9, 0.1, 0.0],
                            "tags": [5],
                        }
                    ),
                ]
            ).encode("utf-8")
            + b"\n"
        )

        fmt_code, tag = client.copy_in(
            "COPY catalog_items FROM STDIN WITH (FORMAT jsonl)", jsonl_in
        )
        print(f"  Imported JSONL (wire_format={fmt_code}): {tag}")
        assert tag == "COPY 3"

        fmt_code, jsonl_out, tag = client.copy_out(
            "COPY (SELECT sku, title, attrs->>'tier' AS tier "
            "FROM catalog_items "
            "ORDER BY embedding <-> '[1,0,0]'::vector(3) LIMIT 2) "
            "TO STDOUT WITH (FORMAT jsonl)"
        )
        exported_objs = [
            json.loads(line) for line in jsonl_out.decode("utf-8").splitlines()
        ]
        print(f"  Exported top-2 nearest items as JSONL ({tag}): {exported_objs}")
        assert [o["sku"] for o in exported_objs] == [101, 103]

        # ---------------------------------------------------------------------
        # Demo C: Native Excel (.xlsx) Export, Inspection & Wire Re-Import
        # ---------------------------------------------------------------------
        print("\n== Demo C: Native Excel (.xlsx) Round-Trip Over Binary Wire ==")
        fmt_code, xlsx_bytes, tag = client.copy_out(
            "COPY (SELECT region, product, amount, sale_date "
            "FROM sales ORDER BY amount DESC) "
            "TO STDOUT WITH (FORMAT xlsx, HEADER true, SHEET 'Q4_Report')"
        )
        print(
            f"  Exported Excel .xlsx (wire_format={fmt_code}, bytes={len(xlsx_bytes)}): {tag}"
        )
        assert fmt_code == 1 and tag == "COPY 3"
        assert xlsx_bytes[:2] == b"PK"

        # Inspect the real OOXML workbook using Python's stdlib zipfile + ET.
        with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
            names = sorted(zf.namelist())
            print(f"  OOXML archive entries: {names}")
            assert "xl/workbook.xml" in names
            assert "xl/worksheets/sheet1.xml" in names
            wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
            sheet_names = [
                el.attrib.get("name")
                for el in wb_xml.iter()
                if el.tag.endswith("}sheet")
            ]
            print(f"  Workbook sheet names: {sheet_names}")
            assert sheet_names == ["Q4_Report"]

        # Stream the exact binary `.xlsx` back into a fresh table via COPY IN.
        client.query(
            """
            CREATE TABLE sales_restored (
                region TEXT,
                product TEXT,
                amount NUMERIC(10, 2),
                sale_date DATE
            );
            """
        )
        fmt_code, tag = client.copy_in(
            "COPY sales_restored FROM STDIN "
            "WITH (FORMAT xlsx, HEADER true, SHEET 'Q4_Report')",
            xlsx_bytes,
        )
        print(f"  Re-imported .xlsx workbook (wire_format={fmt_code}): {tag}")
        assert fmt_code == 1 and tag == "COPY 3"

        restored = client.query(
            "SELECT region, product, amount, sale_date "
            "FROM sales_restored ORDER BY amount DESC;"
        )
        print(f"  Restored rows from Excel: {restored}")
        assert restored[0] == ["NA", "RockSQL Enterprise", "1250.00", "2026-10-04"]

        # Live engine COPY telemetry from `pg_catalog.rocksql_copy_stats`.
        stats = client.query(
            "SELECT total_copy_in, total_copy_out, total_rows_imported, "
            "total_rows_exported, total_rows_skipped, active_copy_sessions "
            "FROM pg_catalog.rocksql_copy_stats;"
        )
        print(f"\n  rocksql_copy_stats: {stats[0]}")
        assert int(stats[0][0]) >= 3
        assert int(stats[0][1]) >= 2
        assert int(stats[0][4]) >= 1
        assert int(stats[0][5]) == 0

        client.query("DROP SCHEMA copy_demo CASCADE;")
        print("\nALL DEMOS PASSED")
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="RockSQL Extended COPY Showcase")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7654)
    args = parser.parse_args()
    run_demo(args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
