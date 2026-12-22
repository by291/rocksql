# =============================================================================
# tests/e2e/conftest.py — Shared Pytest E2E Server, Driver & Raw Wire Harness
# =============================================================================
#
# Provides the reusable Tier-3 E2E test infrastructure for RockSQL:
#   - `RockSqlServer`: manages a live `rocksql-server` subprocess on loopback
#     (`127.0.0.1`) with an OS-assigned ephemeral port (`--port 0`), non-blocking
#     background stderr draining, clean `SIGTERM` shutdown with `SIGKILL`
#     fallback, `restart()` on the same `data_dir`, `psycopg` connection helper,
#     and `psql` CLI runner.
#   - `PgRawClient`: minimal PostgreSQL v3.0 TCP socket framing helper for raw
#     wire-protocol probes (Simple Query, Extended Query, ErrorResponse, and
#     ReadyForQuery state transitions).
#   - Pytest fixtures `server` (function-scoped `RockSqlServer`) and
#     `server_factory` (for tests requiring custom flags such as
#     `--max-connections`).
# =============================================================================

from __future__ import annotations

import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Self

import psycopg
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SERVER_STARTED_RE = re.compile(r"server_started\b.*\bport=(\d+)")
_PG_LISTENING_UDS_RE = re.compile(r'pg_server_listening\b.*\bunix_socket="([^"]*)"')
_MACOS_SUN_PATH_LIMIT = 104
_PG_PROTOCOL_V3 = 196608  # (3 << 16) | 0
_PG_SSL_REQUEST_CODE = 80877103  # (1234 << 16) | 5679


def find_server_binary() -> Path:
    """Locate the compiled `rocksql-server` executable.

    Honors `ROCKSQL_SERVER_BIN` when set (used by CTest and custom build dirs),
    falling back to `<repo>/build/rocksql-server`.
    """
    override = os.environ.get("ROCKSQL_SERVER_BIN")
    candidate = (
        Path(override) if override else (_REPO_ROOT / "build" / "rocksql-server")
    )

    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise FileNotFoundError(
            f"rocksql-server binary not found or not executable at {candidate}. "
            "Build it first with `cmake --build build --target rocksql-server` "
            "or set ROCKSQL_SERVER_BIN."
        )
    return candidate


def find_psql_binary() -> Path:
    """Locate a PostgreSQL `psql` client executable on the host."""
    candidates = (
        Path("/opt/homebrew/opt/postgresql@18/bin/psql"),
        Path("/usr/local/opt/postgresql@18/bin/psql"),
        Path("/opt/homebrew/bin/psql"),
        Path("/usr/local/bin/psql"),
        Path("/usr/bin/psql"),
    )
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path

    discovered = shutil.which("psql")
    if discovered:
        return Path(discovered)

    raise FileNotFoundError(
        "psql binary not found in standard paths or PATH. "
        "Install PostgreSQL client tools (e.g. `brew install postgresql@18`)."
    )


class RockSqlServer:
    """Manages an out-of-process `rocksql-server` instance for E2E tests.

    Why `--port 0`:
        Hardcoding a TCP port (like 7654) breaks parallel pytest runs or collides
        with developer instances and TIME_WAIT sockets after rapid restarts.
        Passing `--port 0` asks the OS kernel to bind an unused ephemeral port
        on `127.0.0.1`, which `rocksql-server` logs in its `server_started`
        line on stderr.

    Why a background stderr reader thread:
        `rocksql-server` logs structured spdlog events to stderr. If stderr is
        captured via a pipe without continuously draining it, the OS pipe
        buffer (~64 KiB) can fill under verbose logs or heavy queries and
        deadlock the server inside `write(STDERR_FILENO, ...)`. A daemon thread
        drains stderr line-by-line into a list protected by a
        `threading.Condition`, waking `start()` immediately either when
        `server_started ... port=<N>` appears or when stderr hits EOF on a
        premature crash.
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        extra_args: Sequence[str] | None = None,
        unix_socket_dir: Path | str | None = None,
        server_bin: Path | None = None,
        start_timeout: float = 10.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.extra_args = list(extra_args) if extra_args else []
        self._configured_unix_socket_dir: str | None = (
            str(unix_socket_dir) if unix_socket_dir is not None else None
        )
        self.server_bin = Path(server_bin) if server_bin else find_server_binary()
        self.start_timeout = start_timeout

        self.port: int = 0
        self.unix_socket_path: str = ""
        self.unix_socket_dir: str | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._stderr_lines: list[str] = []
        self._stderr_eof = False
        self._last_returncode: int | None = None

    def __enter__(self) -> Self:
        if self._proc is None:
            self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        """Continuously consume child stderr so the OS pipe never stalls."""
        assert proc.stderr is not None
        try:
            for line in proc.stderr:
                uds_match = _PG_LISTENING_UDS_RE.search(line)
                match = _SERVER_STARTED_RE.search(line)
                with self._cond:
                    self._stderr_lines.append(line)
                    if uds_match:
                        uds_path = uds_match.group(1)
                        self.unix_socket_path = uds_path
                        self.unix_socket_dir = (
                            str(Path(uds_path).parent) if uds_path else None
                        )
                    if match and self.port == 0:
                        self.port = int(match.group(1))
                        self._cond.notify_all()
        finally:
            with self._cond:
                self._stderr_eof = True
                self._cond.notify_all()

    def start(self, timeout: float | None = None) -> None:
        """Start `rocksql-server` and wait for `server_started ... port=<N>`."""
        if self._proc is not None and self._proc.poll() is None:
            raise RuntimeError(f"rocksql-server is already running on port {self.port}")

        self.data_dir.mkdir(parents=True, exist_ok=True)
        startup_timeout = self.start_timeout if timeout is None else timeout

        with self._cond:
            self.port = 0
            self.unix_socket_path = ""
            self.unix_socket_dir = None
            self._stderr_lines.clear()
            self._stderr_eof = False
            self._last_returncode = None

        def _has_flag(flag: str) -> bool:
            prefix = f"{flag}="
            return any(arg == flag or arg.startswith(prefix) for arg in self.extra_args)

        # Use `--sync-wal false` and `--gc-interval-ms 0` by default for fast,
        # deterministic test execution while keeping WAL enabled, unless a
        # caller explicitly overrides those flags via `extra_args`.
        cmd = [
            str(self.server_bin),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--data-dir",
            str(self.data_dir),
        ]
        if not _has_flag("--sync-wal"):
            cmd.extend(["--sync-wal", "false"])
        if not _has_flag("--gc-interval-ms"):
            cmd.extend(["--gc-interval-ms", "0"])
        if self._configured_unix_socket_dir is not None and not _has_flag(
            "--unix-socket-dir"
        ):
            if self._configured_unix_socket_dir:
                probe_sock = Path(self._configured_unix_socket_dir) / ".s.PGSQL.65535"
                probe_bytes = len(str(probe_sock).encode("utf-8"))
                if probe_bytes >= _MACOS_SUN_PATH_LIMIT:
                    raise ValueError(
                        f"unix_socket_dir path too long for sun_path limit "
                        f"({probe_bytes} >= {_MACOS_SUN_PATH_LIMIT} bytes): "
                        f"{probe_sock}"
                    )
            cmd.extend(["--unix-socket-dir", self._configured_unix_socket_dir])
        cmd.extend(self.extra_args)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._proc = proc

        reader = threading.Thread(
            target=self._drain_stderr,
            args=(proc,),
            name=f"rocksql-stderr-{proc.pid}",
            daemon=True,
        )
        self._reader_thread = reader
        reader.start()

        # Fail fast if the child exits prematurely before logging `port=...`
        # instead of burning the full 10s deadline.
        deadline = time.monotonic() + startup_timeout
        with self._cond:
            while self.port == 0:
                if self._stderr_eof:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(remaining, 0.1))

        if self.port == 0:
            # Distinguish premature crash (EOF already observed or child exited)
            # from a live hung process so timeouts stop immediately without
            # burning extra seconds joining a still-open stderr pipe.
            exited = proc.poll()
            if exited is not None or self._stderr_eof:
                reader.join(timeout=1.0)
                if exited is None:
                    try:
                        exited = proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        exited = proc.poll()

            if exited is not None:
                logs = self.stderr_log()
                self._last_returncode = exited
                self._cleanup_process_refs()
                raise RuntimeError(
                    f"rocksql-server exited prematurely with code {exited} "
                    f"before reporting bound port.\n--- stderr ---\n{logs}"
                )

            self.stop(timeout=5.0)
            logs = self.stderr_log()
            raise TimeoutError(
                f"rocksql-server did not emit `server_started ... port=<N>` "
                f"within {startup_timeout:.1f}s.\n--- stderr ---\n{logs}"
            )

    def _cleanup_process_refs(self) -> None:
        if self._proc is not None and self._proc.stderr is not None:
            try:
                self._proc.stderr.close()
            except OSError:
                pass
        self._proc = None
        self._reader_thread = None
        self.port = 0
        self.unix_socket_path = ""
        self.unix_socket_dir = None

    def stop(self, timeout: float = 10.0) -> int:
        """Gracefully stop the server via SIGTERM, falling back to SIGKILL.

        Why SIGTERM + fallback SIGKILL:
            `rocksql-server` handles `SIGTERM` by waking `PgServer::Stop()`,
            closing active client sockets, joining worker threads, and flushing
            RocksDB before exiting 0. If a bug hangs shutdown, escalating to
            `SIGKILL` after `timeout` ensures pytest never leaks zombie server
            processes holding RocksDB file locks.
        """
        proc = self._proc
        if proc is None:
            return 0 if self._last_returncode is None else self._last_returncode

        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)

        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2.0)

        rc = proc.returncode if proc.returncode is not None else -1
        self._last_returncode = rc
        self._cleanup_process_refs()
        return rc

    def restart(self, timeout: float = 10.0) -> None:
        """Stop the server cleanly and restart it on the same `data_dir`."""
        self.stop(timeout=timeout)
        self.start(timeout=timeout)

    def stderr_log(self) -> str:
        """Return a thread-safe snapshot of all captured server stderr output."""
        with self._cond:
            return "".join(self._stderr_lines)

    def connect(
        self,
        autocommit: bool = True,
        sslmode: str = "disable",
        **kwargs: Any,
    ) -> psycopg.Connection[Any]:
        """Open a live `psycopg` (psycopg3) TCP connection to this server."""
        if self.port == 0:
            raise RuntimeError("Cannot connect: rocksql-server is not started")

        return psycopg.connect(
            host="127.0.0.1",
            port=self.port,
            user=kwargs.pop("user", "rocksql"),
            dbname=kwargs.pop("dbname", "rocksql"),
            autocommit=autocommit,
            sslmode=sslmode,
            **kwargs,
        )

    def connect_uds(
        self,
        autocommit: bool = True,
        **kwargs: Any,
    ) -> psycopg.Connection[Any]:
        """Open a live `psycopg` (psycopg3) Unix Domain Socket connection."""
        if self.port == 0 or not self.unix_socket_dir:
            raise RuntimeError(
                "Cannot connect via UDS: rocksql-server is not started or UDS is disabled"
            )

        return psycopg.connect(
            host=self.unix_socket_dir,
            port=self.port,
            user=kwargs.pop("user", "rocksql"),
            dbname=kwargs.pop("dbname", "rocksql"),
            autocommit=autocommit,
            **kwargs,
        )

    def _run_psql(
        self,
        host: str,
        sql: str,
        *,
        aligned: bool,
        single_packet: bool,
        timeout: float,
    ) -> tuple[int, str]:
        psql_bin = find_psql_binary()
        cmd = [str(psql_bin), "-X", "-h", host, "-p", str(self.port)]
        if not aligned:
            cmd.extend(["-At", "-F", "|"])

        if single_packet:
            # Passing `-c <sql>` sends all semicolon-separated statements inside
            # a single PostgreSQL SimpleQuery ('Q') wire frame.
            cmd.extend(["-c", sql])
            stdin_text: str | None = None
        else:
            stdin_text = sql if sql.endswith("\n") else f"{sql}\n"

        proc = subprocess.run(
            cmd,
            input=stdin_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout

    def run_psql(
        self,
        sql: str,
        *,
        aligned: bool = False,
        single_packet: bool = False,
        timeout: float = 15.0,
    ) -> tuple[int, str]:
        """Execute SQL or meta-commands over TCP using the local `psql` binary.

        Leaves `sslmode` at `psql`'s default (`prefer`) so `SSLRequest -> 'N'`
        negotiation is exercised end-to-end on real client invocations.
        """
        if self.port == 0:
            raise RuntimeError("Cannot run psql: rocksql-server is not started")

        return self._run_psql(
            "127.0.0.1",
            sql,
            aligned=aligned,
            single_packet=single_packet,
            timeout=timeout,
        )

    def run_psql_uds(
        self,
        sql: str,
        *,
        aligned: bool = False,
        single_packet: bool = False,
        timeout: float = 15.0,
    ) -> tuple[int, str]:
        """Execute SQL or meta-commands over UDS using the local `psql` binary."""
        if self.port == 0 or not self.unix_socket_dir:
            raise RuntimeError(
                "Cannot run psql over UDS: rocksql-server is not started or UDS is disabled"
            )

        return self._run_psql(
            self.unix_socket_dir,
            sql,
            aligned=aligned,
            single_packet=single_packet,
            timeout=timeout,
        )


class PgRawClient:
    """Compact raw TCP socket client speaking PostgreSQL v3.0 wire frames.

    PostgreSQL v3 framing rules:
      - Startup phase (`StartupMessage`, `SSLRequest`): NO 1-byte message tag;
        encoded as `[int32 total_len_including_self][int32 code][payload]`.
      - Query phase (frontend and backend): `[1-byte ASCII tag][int32 len][body]`,
        where `len` is big-endian and ALWAYS includes its own 4 bytes (so an
        empty body like `Sync` `'S'` has `len = 4`).
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._sock: socket.socket | None = None
        if host is not None and port is not None:
            self.connect(host, port, timeout=timeout)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def connect(
        self,
        host: str,
        port: int,
        timeout: float = 10.0,
    ) -> PgRawClient:
        """Open a TCP connection with TCP_NODELAY enabled."""
        self.close()
        sock = socket.create_connection((host, port), timeout=timeout)
        sock.settimeout(timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        return self

    def _require_sock(self) -> socket.socket:
        if self._sock is None:
            raise RuntimeError("PgRawClient is not connected")
        return self._sock

    def _recv_exact(self, length: int) -> bytes:
        sock = self._require_sock()
        chunks: list[bytes] = []
        remaining = length
        while remaining > 0:
            chunk = sock.recv(remaining)
            if not chunk:
                raise EOFError(
                    f"Peer closed socket while reading {length} bytes "
                    f"({length - remaining} read)"
                )
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def send_ssl_request(self) -> bytes:
        """Send an 8-byte SSLRequest probe and read the 1-byte server reply."""
        sock = self._require_sock()
        sock.sendall(struct.pack("!II", 8, _PG_SSL_REQUEST_CODE))
        return self._recv_exact(1)

    def startup(
        self,
        user: str = "raw",
        database: str = "rocksql",
        *,
        drain: bool = True,
        **extra_params: str,
    ) -> list[tuple[str, bytes]]:
        """Send a v3.0 StartupMessage and optionally drain until ReadyForQuery."""
        sock = self._require_sock()
        params = bytearray()
        params.extend(b"user\x00" + user.encode("utf-8") + b"\x00")
        if database:
            params.extend(b"database\x00" + database.encode("utf-8") + b"\x00")
        for key, val in extra_params.items():
            params.extend(key.encode("utf-8") + b"\x00" + val.encode("utf-8") + b"\x00")
        params.append(0)  # empty key terminates StartupMessage parameter list

        total_len = 8 + len(params)
        header = struct.pack("!II", total_len, _PG_PROTOCOL_V3)
        sock.sendall(header + bytes(params))

        if not drain:
            return []

        packets, _ = self.read_until_ready()
        return packets

    def send_packet(self, msg_type: str | bytes, payload: bytes = b"") -> None:
        """Frame and send a typed PostgreSQL v3 frontend packet."""
        sock = self._require_sock()
        tag = msg_type.encode("ascii") if isinstance(msg_type, str) else msg_type
        if len(tag) != 1:
            raise ValueError(f"Expected 1-byte message tag, got {msg_type!r}")
        frame_len = 4 + len(payload)
        sock.sendall(tag + struct.pack("!I", frame_len) + payload)

    def read_packet(self) -> tuple[str, bytes]:
        """Read one typed PostgreSQL v3 backend packet `(msg_type, body)`."""
        raw_type = self._recv_exact(1)
        (total_len,) = struct.unpack("!I", self._recv_exact(4))
        if total_len < 4:
            raise ValueError(f"Invalid PG packet length {total_len} < 4")
        body = self._recv_exact(total_len - 4) if total_len > 4 else b""
        return chr(raw_type[0]), body

    def read_until_ready(self) -> tuple[list[tuple[str, bytes]], str]:
        """Read backend frames until `ReadyForQuery` ('Z') arrives."""
        packets: list[tuple[str, bytes]] = []
        while True:
            msg_type, body = self.read_packet()
            if msg_type == "Z":
                if len(body) != 1:
                    raise ValueError(
                        f"Expected 1-byte ReadyForQuery status, got {body!r}"
                    )
                return packets, chr(body[0])
            packets.append((msg_type, body))

    def send_simple_query(self, sql: str) -> None:
        """Send a Simple Query ('Q') packet with NUL-terminated SQL."""
        self.send_packet("Q", sql.encode("utf-8") + b"\x00")

    def send_parse(
        self,
        stmt_name: str = "",
        query: str = "",
        param_oids: Sequence[int] = (),
    ) -> None:
        """Send an Extended Query Parse ('P') packet."""
        buf = bytearray()
        buf.extend(stmt_name.encode("utf-8") + b"\x00")
        buf.extend(query.encode("utf-8") + b"\x00")
        buf.extend(struct.pack("!h", len(param_oids)))
        for oid in param_oids:
            buf.extend(struct.pack("!I", oid))
        self.send_packet("P", bytes(buf))

    def send_bind(
        self,
        portal_name: str = "",
        stmt_name: str = "",
        param_formats: Sequence[int] = (),
        param_values: Sequence[str | bytes | None] = (),
        result_formats: Sequence[int] = (),
    ) -> None:
        """Send an Extended Query Bind ('B') packet (`None` encodes SQL NULL)."""
        buf = bytearray()
        buf.extend(portal_name.encode("utf-8") + b"\x00")
        buf.extend(stmt_name.encode("utf-8") + b"\x00")

        buf.extend(struct.pack("!h", len(param_formats)))
        for fmt in param_formats:
            buf.extend(struct.pack("!h", fmt))

        buf.extend(struct.pack("!h", len(param_values)))
        for val in param_values:
            if val is None:
                buf.extend(struct.pack("!i", -1))
            else:
                raw = val.encode("utf-8") if isinstance(val, str) else val
                buf.extend(struct.pack("!i", len(raw)))
                buf.extend(raw)

        buf.extend(struct.pack("!h", len(result_formats)))
        for fmt in result_formats:
            buf.extend(struct.pack("!h", fmt))

        self.send_packet("B", bytes(buf))

    def send_describe(self, target: str, name: str = "") -> None:
        """Send an Extended Query Describe ('D') packet (`target` is 'S' or 'P')."""
        if target not in ("S", "P"):
            raise ValueError(f"Describe target must be 'S' or 'P', got {target!r}")
        self.send_packet("D", target.encode("ascii") + name.encode("utf-8") + b"\x00")

    def send_execute(self, portal_name: str = "", max_rows: int = 0) -> None:
        """Send an Extended Query Execute ('E') packet (`max_rows=0` = unlimited)."""
        payload = portal_name.encode("utf-8") + b"\x00" + struct.pack("!i", max_rows)
        self.send_packet("E", payload)

    def send_close(self, target: str, name: str = "") -> None:
        """Send an Extended Query Close ('C') packet (`target` is 'S' or 'P')."""
        if target not in ("S", "P"):
            raise ValueError(f"Close target must be 'S' or 'P', got {target!r}")
        self.send_packet("C", target.encode("ascii") + name.encode("utf-8") + b"\x00")

    def send_flush(self) -> None:
        """Send an Extended Query Flush ('H') packet."""
        self.send_packet("H")

    def send_sync(self) -> None:
        """Send an Extended Query Sync ('S') packet."""
        self.send_packet("S")

    def send_terminate(self) -> None:
        """Send a Terminate ('X') packet."""
        self.send_packet("X")

    def wait_for_peer_close(self, timeout: float = 2.0) -> bool:
        """Return True once the peer closes or resets the socket with EOF."""
        sock = self._require_sock()
        prev_timeout = sock.gettimeout()
        sock.settimeout(timeout)
        try:
            data = sock.recv(1)
            return data == b""
        except TimeoutError:
            return False
        except OSError:
            return True
        finally:
            sock.settimeout(prev_timeout)

    def close(self) -> None:
        """Close the underlying TCP socket immediately (without sending 'X')."""
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    @staticmethod
    def decode_error_fields(body: bytes) -> dict[str, str]:
        """Decode PG `ErrorResponse` ('E') NUL-terminated tag/value fields."""
        fields: dict[str, str] = {}
        pos = 0
        while pos < len(body):
            tag = chr(body[pos])
            pos += 1
            if tag == "\x00":
                break
            nul = body.find(b"\x00", pos)
            if nul == -1:
                break
            fields[tag] = body[pos:nul].decode("utf-8", errors="replace")
            pos = nul + 1
        return fields

    @staticmethod
    def decode_data_row(body: bytes) -> list[str | None]:
        """Decode a text-format PG `DataRow` ('D') body into string/None values."""
        (num_cols,) = struct.unpack_from("!h", body, 0)
        pos = 2
        cols: list[str | None] = []
        for _ in range(num_cols):
            (col_len,) = struct.unpack_from("!i", body, pos)
            pos += 4
            if col_len == -1:
                cols.append(None)
            else:
                cols.append(body[pos : pos + col_len].decode("utf-8"))
                pos += col_len
        return cols

    @staticmethod
    def decode_command_complete(body: bytes) -> str:
        """Decode a `CommandComplete` ('C') command tag string."""
        return body.rstrip(b"\x00").decode("utf-8")


@pytest.fixture
def uds_dir() -> Iterator[Path]:
    """Create a short `/tmp` directory safe for macOS 104-byte `sun_path`."""
    path = Path(tempfile.mkdtemp(prefix="rsq_uds_", dir="/tmp"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def server(tmp_path: Path) -> Iterator[RockSqlServer]:
    """Start a fresh isolated `rocksql-server` per test and stop it cleanly."""
    srv = RockSqlServer(tmp_path / "data")
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def server_factory(tmp_path: Path) -> Iterator[Callable[..., RockSqlServer]]:
    """Factory yielding `RockSqlServer` instances with custom CLI arguments."""
    created: list[RockSqlServer] = []
    counter = 0

    def _create(
        *args: str | Sequence[str],
        extra_args: Sequence[str] | None = None,
        data_dir: Path | None = None,
        unix_socket_dir: Path | str | None = None,
        start: bool = True,
    ) -> RockSqlServer:
        nonlocal counter
        counter += 1
        resolved_args: list[str] = []
        if len(args) == 1 and not isinstance(args[0], (str, bytes)):
            resolved_args.extend(args[0])
        else:
            for item in args:
                if isinstance(item, str):
                    resolved_args.append(item)
                else:
                    resolved_args.extend(item)
        if extra_args is not None:
            resolved_args.extend(extra_args)

        db_dir = data_dir if data_dir is not None else (tmp_path / f"data_{counter}")
        srv = RockSqlServer(
            db_dir,
            extra_args=resolved_args,
            unix_socket_dir=unix_socket_dir,
        )
        created.append(srv)
        if start:
            srv.start()
        return srv

    try:
        yield _create
    finally:
        for srv in reversed(created):
            srv.stop()
