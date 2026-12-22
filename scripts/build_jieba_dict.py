#!/usr/bin/env python3
"""Compile upstream MIT Jieba dict + HMM model into a zstd-compressed C++ blob.

Reads:
  - `jieba.dict.utf8` (format: `<word> <freq> [<pos>]`)
  - `hmm_model.utf8`  (4-state B/E/M/S start, trans, and emission log-probs)

Writes:
  - `src/text/assets/jieba_dict_data.cpp` containing `kJiebaDictZstd[]`
    (zstd-compressed `RJBD` v1 columnar little-endian binary table).
"""

from __future__ import annotations

import argparse
import math
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

RJBD_MAGIC = 0x44424A52  # "RJBD" little-endian
RJBD_VERSION = 1
MIN_HMM_SENTINEL = -1.0e30


def clamp_hmm_float(val: float) -> float:
    if not math.isfinite(val) or val <= MIN_HMM_SENTINEL:
        return MIN_HMM_SENTINEL
    return float(val)


def parse_dict_file(path: pathlib.Path) -> tuple[list[tuple[bytes, int]], int]:
    word_freqs: dict[bytes, int] = {}

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            word = parts[0]
            try:
                freq = round(float(parts[1]))
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_no}: invalid freq {parts[1]!r}"
                ) from exc
            if freq <= 0:
                continue
            wb = word.encode("utf-8")
            if not wb or len(wb) > 64:
                continue
            prev = word_freqs.get(wb)
            if prev is None or freq > prev:
                word_freqs[wb] = freq

    if not word_freqs:
        raise ValueError(f"{path}: dictionary is empty")

    # Deterministic lexicographical order maximizes zstd match density.
    entries = sorted(word_freqs.items(), key=lambda kv: kv[0])
    total_freq = sum(freq for _, freq in entries)
    return entries, total_freq


def parse_hmm_file(
    path: pathlib.Path,
) -> tuple[list[float], list[list[float]], list[list[tuple[int, float]]]]:
    non_comment_lines: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            non_comment_lines.append(line)

    if len(non_comment_lines) != 9:
        raise ValueError(
            f"{path}: expected 9 non-comment lines (1 start + 4 trans + 4 emit), "
            f"got {len(non_comment_lines)}"
        )

    start_probs = [clamp_hmm_float(float(x)) for x in non_comment_lines[0].split()]
    if len(start_probs) != 4:
        raise ValueError(f"{path}: expected 4 start probs, got {len(start_probs)}")

    trans_probs: list[list[float]] = []
    for row_idx in range(4):
        row = [
            clamp_hmm_float(float(x)) for x in non_comment_lines[1 + row_idx].split()
        ]
        if len(row) != 4:
            raise ValueError(
                f"{path}: trans row {row_idx} expected 4 values, got {len(row)}"
            )
        trans_probs.append(row)

    emit_tables: list[list[tuple[int, float]]] = []
    for state_idx in range(4):
        raw_emit = non_comment_lines[5 + state_idx]
        state_map: dict[int, float] = {}
        for item in raw_emit.split(","):
            item = item.strip()
            if not item:
                continue
            colon_pos = item.rfind(":")
            if colon_pos <= 0:
                continue
            ch_str = item[:colon_pos]
            prob_str = item[colon_pos + 1 :]
            if len(ch_str) != 1:
                continue
            cp = ord(ch_str)
            state_map[cp] = clamp_hmm_float(float(prob_str))
        emit_tables.append(sorted(state_map.items(), key=lambda kv: kv[0]))

    return start_probs, trans_probs, emit_tables


def build_rjbd_payload(
    entries: list[tuple[bytes, int]],
    total_freq: int,
    start_probs: list[float],
    trans_probs: list[list[float]],
    emit_tables: list[list[tuple[int, float]]],
) -> bytes:
    arena = bytearray()
    word_lens = bytearray()
    word_freqs = bytearray()
    for wb, freq in entries:
        arena.extend(wb)
        word_lens.append(len(wb))
        word_freqs.extend(struct.pack("<I", freq))

    header = struct.pack(
        "<IIIIQIIII",
        RJBD_MAGIC,
        RJBD_VERSION,
        len(entries),
        len(arena),
        total_freq,
        len(emit_tables[0]),
        len(emit_tables[1]),
        len(emit_tables[2]),
        len(emit_tables[3]),
    )
    assert len(header) == 40

    hmm_blob = bytearray()
    hmm_blob.extend(struct.pack("<4f", *start_probs))
    for row in trans_probs:
        hmm_blob.extend(struct.pack("<4f", *row))
    for table in emit_tables:
        for cp, _ in table:
            hmm_blob.extend(struct.pack("<I", cp))
        for _, lp in table:
            hmm_blob.extend(struct.pack("<f", lp))

    return (
        bytes(header)
        + bytes(arena)
        + bytes(word_lens)
        + bytes(word_freqs)
        + bytes(hmm_blob)
    )


def compress_zstd(raw: bytes, level: int = 19) -> bytes:
    if shutil.which("zstd") is None:
        raise FileNotFoundError(
            "Required 'zstd' CLI binary not found in PATH. "
            "Install it first (e.g., `brew install zstd` on macOS or "
            "`sudo apt-get install zstd` on Debian/Ubuntu)."
        )
    with tempfile.TemporaryDirectory(prefix="rocksql_jieba_") as td:
        in_path = pathlib.Path(td) / "rjbd.bin"
        out_path = pathlib.Path(td) / "rjbd.bin.zst"
        in_path.write_bytes(raw)
        subprocess.run(
            [
                "zstd",
                f"-{level}",
                "--quiet",
                "--force",
                str(in_path),
                "-o",
                str(out_path),
            ],
            check=True,
        )
        compressed = out_path.read_bytes()

        # Round-trip integrity verification via `zstd -d`.
        verify_path = pathlib.Path(td) / "rjbd.verify.bin"
        subprocess.run(
            ["zstd", "-d", "--quiet", "--force", str(out_path), "-o", str(verify_path)],
            check=True,
        )
        if verify_path.read_bytes() != raw:
            raise RuntimeError("zstd round-trip verification failed")
        return compressed


def emit_cpp(
    out_path: pathlib.Path,
    compressed: bytes,
    raw_size: int,
    word_count: int,
    emit_counts: list[int],
) -> None:
    lines: list[str] = [
        "// =============================================================================",
        "// text/assets/jieba_dict_data.cpp — Embedded Zstd-Compressed Jieba Dict Asset",
        "// =============================================================================",
        "//",
        "// Generated automatically by `scripts/build_jieba_dict.py` from upstream",
        "// MIT-licensed `jieba.dict.utf8` and `hmm_model.utf8` (see",
        "// `third_party/jieba/LICENSE`). Do NOT edit by hand.",
        f"//   - Dictionary words : {word_count}",
        (
            f"//   - HMM emit entries : B={emit_counts[0]}, E={emit_counts[1]}, "
            f"M={emit_counts[2]}, S={emit_counts[3]}"
        ),
        f"//   - Uncompressed RJBD: {raw_size} bytes",
        f"//   - Zstd compressed  : {len(compressed)} bytes",
        "// =============================================================================",
        "",
        '#include "text/assets/jieba_dict_data.hpp"',
        "",
        "namespace rocksql::text_tokenizer::jieba_detail {",
        "",
        "// clang-format off",
        "alignas(8) const uint8_t kJiebaDictZstd[] = {",
    ]

    per_line = 20
    for i in range(0, len(compressed), per_line):
        chunk = compressed[i : i + per_line]
        hex_items = ",".join(f"0x{b:02X}" for b in chunk)
        lines.append(f"    {hex_items},")

    lines.extend(
        [
            "};",
            "// clang-format on",
            "",
            "const size_t kJiebaDictZstdSize = sizeof(kJiebaDictZstd);",
            "",
            "}  // namespace rocksql::text_tokenizer::jieba_detail",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dict", type=pathlib.Path, required=True)
    parser.add_argument("--hmm", type=pathlib.Path, required=True)
    default_out_cpp = (
        pathlib.Path(__file__).resolve().parent.parent
        / "src"
        / "text"
        / "assets"
        / "jieba_dict_data.cpp"
    )
    parser.add_argument(
        "--out-cpp",
        type=pathlib.Path,
        default=default_out_cpp,
        help="Output C++ asset path (default: src/text/assets/jieba_dict_data.cpp)",
    )
    parser.add_argument("--zstd-level", type=int, default=19)
    args = parser.parse_args()

    entries, total_freq = parse_dict_file(args.dict)
    start_probs, trans_probs, emit_tables = parse_hmm_file(args.hmm)
    raw = build_rjbd_payload(entries, total_freq, start_probs, trans_probs, emit_tables)
    compressed = compress_zstd(raw, level=args.zstd_level)
    emit_cpp(
        args.out_cpp,
        compressed,
        len(raw),
        len(entries),
        [len(t) for t in emit_tables],
    )
    print(
        f"Built {args.out_cpp}: words={len(entries)}, "
        f"hmm_emits={[len(t) for t in emit_tables]}, "
        f"raw={len(raw)} B, zstd={len(compressed)} B "
        f"({len(compressed) / 1024.0 / 1024.0:.2f} MiB)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
