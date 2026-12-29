#!/usr/bin/env python3
"""Byte-level PGO verification helper for mobile-physics-cpp kernel_bench.

Adapted from symplect3d (https://github.com/tuzuminami/symplect3d), PR #112 (commit 0498661),
scripts/pgo.py (MIT License, Copyright (c) 2026 tuzumi minami).

Compares a baseline kernel_bench binary against a PGO-built candidate binary:
  1. Verifies every shared kernel emits the exact same 64-bit state hash.
  2. Optionally verifies arbitrary output files are byte-for-byte identical (SHA-256).
  3. Summarizes median timing delta without leaking hostnames, usernames, or absolute paths.

Exit codes:
  0  all hashes (and optional raw files) match byte-for-byte
  1  hash mismatch, byte mismatch, or execution failure
  2  invalid CLI arguments
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class CheckError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_kernel_bench(
    binary: Path,
    items: Optional[str],
    steps: Optional[int],
    samples: int,
    threads: int,
) -> Dict[str, dict]:
    cmd: List[str] = [str(binary), "--samples", str(samples), "--threads", str(threads)]
    if items:
        cmd += ["--items", items]
    if steps is not None:
        cmd += ["--steps", str(steps)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise CheckError(f"failed to execute {binary.name}: {exc}")
    if proc.returncode != 0:
        raise CheckError(
            f"{binary.name} exited with code {proc.returncode}: {proc.stderr.strip()}"
        )
    results: Dict[str, dict] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CheckError(f"invalid JSON from {binary.name}: {exc}")
        name = row.get("name")
        if not isinstance(name, str) or "hash" not in row:
            raise CheckError(f"malformed kernel_bench row from {binary.name}: {row}")
        results[name] = row
    if not results:
        raise CheckError(f"{binary.name} produced no kernel results")
    return results


def compare_results(
    baseline: Dict[str, dict], candidate: Dict[str, dict]
) -> Tuple[bool, List[dict]]:
    all_names = sorted(set(baseline.keys()) | set(candidate.keys()))
    ok = True
    rows: List[dict] = []
    for name in all_names:
        in_base = name in baseline
        in_cand = name in candidate
        if not (in_base and in_cand):
            rows.append(
                {
                    "name": name,
                    "status": "only_in_baseline" if in_base else "only_in_candidate",
                    "hash_match": None,
                }
            )
            continue
        b = baseline[name]
        c = candidate[name]
        b_hash = str(b["hash"])
        c_hash = str(c["hash"])
        match = b_hash == c_hash
        if not match:
            ok = False
        b_ms = float(b.get("median_ms", 0.0))
        c_ms = float(c.get("median_ms", 0.0))
        delta_pct = ((c_ms - b_ms) / b_ms * 100.0) if b_ms > 0.0 else 0.0
        rows.append(
            {
                "name": name,
                "status": "ok" if match else "HASH_MISMATCH",
                "hash_match": match,
                "baseline_hash": b_hash,
                "candidate_hash": c_hash,
                "baseline_median_ms": round(b_ms, 6),
                "candidate_median_ms": round(c_ms, 6),
                "delta_pct": round(delta_pct, 3),
            }
        )
    return ok, rows


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify byte-level hash determinism between baseline and PGO kernel_bench builds."
    )
    p.add_argument("--baseline", type=Path, help="Path to baseline kernel_bench binary")
    p.add_argument("--candidate", type=Path, help="Path to PGO/candidate kernel_bench binary")
    p.add_argument(
        "--self-check",
        type=Path,
        help="Run a single binary twice as both baseline and candidate to verify repeatability",
    )
    p.add_argument("--items", type=str, default=None, help="Comma-separated kernel names")
    p.add_argument("--steps", type=int, default=4, help="Step override for kernel_bench")
    p.add_argument("--samples", type=int, default=1, help="Samples per kernel")
    p.add_argument("--threads", type=int, default=1, help="Thread count")
    p.add_argument(
        "--raw-files",
        nargs=2,
        type=Path,
        metavar=("FILE_A", "FILE_B"),
        help="Optional pair of raw output files to compare byte-for-byte via SHA-256",
    )
    p.add_argument("--json", type=Path, default=None, help="Optional sanitized JSON report output")
    args = p.parse_args(argv)
    if args.self_check:
        args.baseline = args.self_check
        args.candidate = args.self_check
    if not args.baseline or not args.candidate:
        p.error("provide either --self-check BIN or both --baseline BIN and --candidate BIN")
    if args.steps is not None and args.steps < 1:
        p.error("--steps must be >= 1")
    if args.samples < 1 or args.threads < 1:
        p.error("--samples and --threads must be >= 1")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        base_res = run_kernel_bench(
            args.baseline, args.items, args.steps, args.samples, args.threads
        )
        cand_res = run_kernel_bench(
            args.candidate, args.items, args.steps, args.samples, args.threads
        )
    except CheckError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    ok, rows = compare_results(base_res, cand_res)

    raw_report = None
    if args.raw_files:
        fa, fb = args.raw_files
        if not fa.is_file() or not fb.is_file():
            print("ERROR: --raw-files targets must exist and be regular files", file=sys.stderr)
            return 1
        ha = sha256_file(fa)
        hb = sha256_file(fb)
        raw_match = ha == hb
        if not raw_match:
            ok = False
        raw_report = {"match": raw_match, "sha256_a": ha, "sha256_b": hb}

    for r in rows:
        if r["hash_match"] is True:
            print(
                f"OK   {r['name']:24s} hash={r['baseline_hash']} "
                f"delta={r['delta_pct']:+.2f}%"
            )
        elif r["hash_match"] is False:
            print(
                f"FAIL {r['name']:24s} HASH MISMATCH "
                f"baseline={r['baseline_hash']} candidate={r['candidate_hash']}"
            )
        else:
            print(f"INFO {r['name']:24s} {r['status']}")

    if raw_report is not None:
        tag = "OK  " if raw_report["match"] else "FAIL"
        print(f"{tag} raw_files sha256_a={raw_report['sha256_a']} sha256_b={raw_report['sha256_b']}")

    if args.json:
        report = {
            "all_match": ok,
            "steps": args.steps,
            "samples": args.samples,
            "threads": args.threads,
            "kernels": rows,
        }
        if raw_report is not None:
            report["raw_files"] = raw_report
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
