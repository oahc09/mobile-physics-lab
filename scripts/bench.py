#!/usr/bin/env python3
"""Drift-resistant simulation kernel benchmark & bit-exact determinism regression gate.

Ported and adapted from tuzuminami/symplect3d PR #72 (commit 13f59e6), scripts/bench.py
(MIT License, Copyright (c) 2026 tuzumi minami).

Supports:
  - Single-build benchmarking (--bin <path>)
  - Dual-build comparison (--baseline <old_bin> --bin <new_bin>) with alternating round order
  - Same-build A/A noise baseline (--noise) reporting median delta and IQR
  - Strict 64-bit state hash verification across all thread counts and builds
  - Child CPU time via RUSAGE_CHILDREN + opportunistic Linux perf stat counters
  - Privacy-clean JSON and CSV export (no hostname, username, or absolute paths)

Exit codes:
  0: all hashes identical (only_in kernels on one side do not fail)
  1: hash mismatch (RESULT CHANGED) or runtime / I/O error
  2: invalid CLI arguments
"""

import argparse
import csv
import functools
import io
import itertools
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

try:
    import resource
except ImportError:  # Windows
    resource = None

PERF_CMD = ["perf", "stat", "-x,", "-e", "instructions:u,cycles:u,task-clock"]
CSV_COLUMNS = [
    "name", "unit", "updates", "steps", "threads", "build", "commit", "run",
    "ms", "min_ms", "updates_per_sec", "cpu_ms", "wall_ms",
    "instructions", "cycles", "hash", "identical", "load",
    "machine", "cores", "arch", "os",
]


class Case(NamedTuple):
    name: str
    tools: Dict[str, Path]


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def child_cpu_ms() -> float:
    """Cumulative CPU time (user + sys) of finished child processes in ms."""
    if resource is None:
        used = os.times()
        return (used.children_user + used.children_system) * 1000.0
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (used.ru_utime + used.ru_stime) * 1000.0


def perf_counts(text: str) -> Dict[str, float]:
    """Parse CSV output of PERF_CMD. Returns empty dict unless all 3 counters succeeded."""
    found = {
        name: float(value)
        for value, name in re.findall(
            r"^([\d.]+),[^,]*,(instructions|cycles|task-clock)\b", text, re.M
        )
    }
    if len(found) < 3:
        return {}
    return {
        "instructions": int(found["instructions"]),
        "cycles": int(found["cycles"]),
        "cpu_ms": round(found["task-clock"], 3),
    }


@functools.lru_cache(maxsize=1)
def perf_works() -> bool:
    """Probe whether Linux perf stat user counters are permitted on this host."""
    if sys.platform != "linux":
        return False
    try:
        done = subprocess.run([*PERF_CMD, "true"], capture_output=True, text=True)
    except OSError:
        return False
    return bool(perf_counts(done.stderr))


def load_average() -> Optional[float]:
    return round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None


def launch(command: List[str], what: str, use_perf: bool = True) -> Tuple[str, Dict[str, object]]:
    """Run a child command and return (stdout_text, resource_usage)."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "out"
        err_path = Path(tmp) / "err"
        cnt_path = Path(tmp) / "counts"
        prefix = [*PERF_CMD, "-o", str(cnt_path), "--"] if (use_perf and perf_works()) else []
        used: Dict[str, object] = {"load": load_average()}
        with out_path.open("wb") as stdout, err_path.open("wb") as stderr:
            cpu_before = child_cpu_ms()
            t0 = time.perf_counter()
            child = subprocess.Popen(
                [str(part) for part in [*prefix, *command]],
                stdout=stdout,
                stderr=stderr,
            )
            child.wait()
            used["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            used["cpu_ms"] = round(max(0.0, child_cpu_ms() - cpu_before), 3)
        if child.returncode != 0:
            problem = err_path.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"command failed on {what} (exit {child.returncode}): {problem}")
        if prefix and cnt_path.is_file():
            used.update(perf_counts(cnt_path.read_text(encoding="utf-8", errors="replace")))
        return out_path.read_text(encoding="utf-8", errors="replace"), used


def list_kernels(tool: Path) -> List[str]:
    text, _ = launch([str(tool), "--list"], "--list", use_perf=False)
    return [line.strip() for line in text.splitlines() if line.strip()]


def run_kernel(
    tool: Path,
    name: str,
    threads: int,
    steps: Optional[int],
    samples: Optional[int],
) -> Tuple[str, Dict[str, object]]:
    cmd = [str(tool), "--items", name, "--threads", str(threads)]
    if steps is not None:
        cmd += ["--steps", str(steps)]
    if samples is not None:
        cmd += ["--samples", str(samples)]
    text, used = launch(cmd, name, use_perf=True)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"expected 1 JSON line for {name}, got {len(lines)}: {text.strip()[:200]!r}")
    try:
        row = json.loads(lines[0])
        row_name = row.get("name", row.get("kernel"))
        if row_name != name:
            raise ValueError(f"unexpected kernel name {row_name!r}")
        state_hash = str(row["hash"])
        if not state_hash:
            raise ValueError("empty hash")
        median_ms = float(row["median_ms"])
        min_ms = float(row["min_ms"])
        updates = int(row["updates"])
        steps_ran = int(row["steps"])
        unit = str(row["unit"])
        ups = row.get("updates_per_sec", row.get("updates_per_second"))
        updates_per_sec = round(float(ups)) if ups is not None else (
            round(updates / median_ms * 1000.0) if median_ms > 0 else 0
        )
        used.update(
            ms=median_ms,
            min_ms=min_ms,
            updates=updates,
            steps=steps_ran,
            unit=unit,
            updates_per_sec=updates_per_sec,
            hash=state_hash,
        )
    except (ValueError, KeyError, TypeError) as err:
        raise RuntimeError(f"malformed JSON for {name}: {err} ({lines[0][:200]!r})") from None
    return state_hash, used


def quartiles(values: List[float]) -> Tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, med, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, med, q3


def summarize(name: str, threads: int, build: str, runs: List[Dict[str, object]]) -> Dict[str, object]:
    row: Dict[str, object] = {"name": name, "threads": threads, "build": build}
    for key, digits in [("ms", 4), ("cpu_ms", 2)]:
        vals = [float(r[key]) for r in runs]
        q1, med, q3 = quartiles(vals)
        row[f"median_{key}"] = round(med, digits)
        row[f"min_{key}"] = round(min(vals), digits)
        row[f"mean_{key}"] = round(statistics.fmean(vals), digits)
        row[f"q1_{key}"] = round(q1, digits)
        row[f"q3_{key}"] = round(q3, digits)
        row[f"iqr_{key}"] = round(q3 - q1, digits)
    row["median_wall_ms"] = round(statistics.median(float(r["wall_ms"]) for r in runs), 2)
    for key in ["instructions", "cycles"]:
        if all(key in r for r in runs):
            row[f"median_{key}"] = round(statistics.median(float(r[key]) for r in runs))
    row["unit"] = runs[0]["unit"]
    row["updates"] = runs[0]["updates"]
    row["steps"] = runs[0]["steps"]
    row["min_ms"] = round(min(float(r["min_ms"]) for r in runs), 4)
    row["hash"] = runs[0]["hash"]
    med_ms = float(row["median_ms"])
    row["updates_per_sec"] = round(int(row["updates"]) / med_ms * 1000.0) if med_ms > 0 else 0
    return row


def compare(new_runs: List[Dict[str, object]], old_runs: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    """Paired percentage delta of each round against the baseline round: 100 * (new / old - 1)."""
    changes: Dict[str, Dict[str, float]] = {}
    for key in ["ms", "cpu_ms", "instructions", "cycles"]:
        pairs = [(r.get(key), o.get(key)) for r, o in zip(new_runs, old_runs)]
        if pairs and all(n is not None and o is not None and float(o) > 0.0 for n, o in pairs):
            deltas = [100.0 * (float(n) / float(o) - 1.0) for n, o in pairs]
            q1, med, q3 = quartiles(deltas)
            changes[key] = {
                "median": round(med, 2),
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(q3 - q1, 2),
            }
    return changes


def show_row(label: str, row: Dict[str, object]) -> None:
    ups_m = float(row["updates_per_sec"]) / 1e6
    print(
        f"{label} {row['threads']}T  {row['build']:<8}  "
        f"median {float(row['median_ms']):8.4f} ms  min {float(row['min_ms']):8.4f} ms  "
        f"CPU {float(row['median_cpu_ms']):7.1f} ms  {ups_m:.3f} M {row['unit']}/s",
        flush=True,
    )


def show_change(label: str, diff: Dict[str, object]) -> None:
    parts = [f"{label} {diff['threads']}T  {diff['build']:<8}  vs {diff['against']}:"]
    for key, title in [("ms", "time"), ("cpu_ms", "CPU")]:
        if key in diff:
            d = diff[key]
            parts.append(
                f"{title} {d['median']:+.2f}% [{d['q1']:+.2f}, {d['q3']:+.2f}] (IQR {d['iqr']:.2f}%)"
            )
    for key in ["cycles", "instructions"]:
        if key in diff:
            d = diff[key]
            parts.append(f"{key} {d['median']:+.2f}%")
    print("  ".join(parts), flush=True)


def output_of(*command: str) -> str:
    try:
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env={**os.environ, "LC_ALL": "C"},
        )
    except OSError:
        return ""
    return done.stdout.strip()


def describe_machine() -> Dict[str, object]:
    """Collect hardware/OS metadata without hostname, username, or filesystem paths."""
    cpu_name = ""
    if sys.platform == "darwin":
        cpu_name = output_of("sysctl", "-n", "machdep.cpu.brand_string")
    elif sys.platform == "linux":
        match = re.search(r"^Model name:\s*(.+)", output_of("lscpu"), re.M)
        cpu_name = match.group(1).strip() if match else ""
    os_label = f"{platform.system()}-{platform.release()}"
    return {
        "machine": cpu_name or platform.processor() or platform.machine(),
        "cores": os.cpu_count() or 1,
        "arch": platform.machine(),
        "os": os_label,
    }


def save_text(path: Path, label: str, content: str) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as err:
        print(f"bench: could not write {label} report: {err}", file=sys.stderr)
        return False
    return True


def default_binary() -> Path:
    for candidate in [Path("build/kernel_bench"), Path("kernel_bench")]:
        if is_executable(candidate):
            return candidate
    return Path("build/kernel_bench")


def plan_cases(
    builds: Dict[str, Path],
    requested_items: Optional[List[str]],
    error_fn,
) -> List[Case]:
    listed: Dict[str, List[str]] = {}
    for build, path in builds.items():
        if not is_executable(path):
            error_fn(f"{path} is not an executable file")
        listed[build] = list_kernels(path)

    if requested_items:
        ordered_names = requested_items
    else:
        ordered_names = list(dict.fromkeys(itertools.chain.from_iterable(listed.values())))

    cases: List[Case] = []
    for name in ordered_names:
        tools = {build: path for build, path in builds.items() if name in listed[build]}
        if not tools:
            error_fn(f"no build has the kernel '{name}'")
        cases.append(Case(name=name, tools=tools))
    if not cases:
        error_fn("there is nothing to run")
    return cases


def parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--bin", "--binary", dest="binary", type=Path, default=None,
        help="path to candidate kernel_bench executable",
    )
    parser.add_argument(
        "--baseline", type=Path, default=None,
        help="path to baseline kernel_bench executable for dual-build comparison",
    )
    parser.add_argument(
        "--noise", action="store_true",
        help="run a same-build A/A noise baseline and report median delta + IQR",
    )
    parser.add_argument(
        "--items", type=str, default=None,
        help="comma-separated subset of kernel names to run (default: all)",
    )
    parser.add_argument(
        "--steps", type=positive, default=None,
        help="override step count per sample passed to kernel_bench",
    )
    parser.add_argument(
        "--samples", type=positive, default=None,
        help="override sample count passed to kernel_bench",
    )
    parser.add_argument(
        "--threads", nargs="+", type=positive, default=[1],
        help="one or more thread counts to test (default: 1)",
    )
    parser.add_argument(
        "--rounds", "--runs", dest="rounds", type=positive, default=5,
        help="number of interleaved rounds per build/thread count (default: 5)",
    )
    parser.add_argument("--commit", type=str, default=None, help="candidate commit label")
    parser.add_argument("--baseline-commit", type=str, default=None, help="baseline commit label")
    parser.add_argument("--json", type=Path, default=None, help="write JSON report to path")
    parser.add_argument("--csv", type=Path, default=None, help="write per-round CSV to path")
    args = parser.parse_args(argv)

    if args.binary is None:
        args.binary = default_binary()
    for opt, path in [("--json", args.json), ("--csv", args.csv)]:
        if path is not None and path.is_dir():
            parser.error(f"{opt} requires a filename, got directory")
    return parser, args


def main(argv: Optional[List[str]] = None) -> int:
    parser, args = parse_args(argv)
    builds: Dict[str, Path] = {}
    commits: Dict[str, Optional[str]] = {}
    if args.baseline is not None:
        builds["baseline"] = args.baseline.resolve()
        commits["baseline"] = args.baseline_commit
    builds["current"] = args.binary.resolve()
    commits["current"] = args.commit

    first = next(iter(builds))
    if args.noise:
        builds["same"] = builds[first]
        commits["same"] = commits[first]

    requested_items = None
    if args.items is not None:
        requested_items = [x.strip() for x in args.items.split(",") if x.strip()]
        if not requested_items:
            parser.error("--items must name at least one kernel")

    results: List[Dict[str, object]] = []
    differences: List[Dict[str, object]] = []
    csv_rows: List[Dict[str, object]] = []
    only_in: Dict[str, str] = {}
    reference_hashes: Dict[str, str] = {}
    changed: Dict[str, set] = {}
    start_load = load_average()

    try:
        cases = plan_cases(builds, requested_items, parser.error)
        width = max(20, *(len(c.name) for c in cases))
        for case, threads in itertools.product(cases, args.threads):
            label = f"{case.name:<{width}}"
            if len(case.tools) < len(builds) and case.name not in only_in:
                only_in[case.name] = next(iter(case.tools))
                print(f"{label} only in {only_in[case.name]}", flush=True)

            runs: Dict[str, List[Dict[str, object]]] = {b: [] for b in case.tools}
            for round_num in range(1, args.rounds + 1):
                # Alternate execution order every round to cancel background load drift.
                order = sorted(runs.keys(), reverse=(round_num % 2 == 0))
                for build in order:
                    state_hash, used = run_kernel(
                        case.tools[build], case.name, threads, args.steps, args.samples
                    )
                    expected = reference_hashes.setdefault(case.name, state_hash)
                    ok = (state_hash == expected)
                    if not ok:
                        print(
                            f"MISMATCH {case.name} state: {build} build, {threads} threads, run {round_num} "
                            f"(got {state_hash}, expected {expected})",
                            file=sys.stderr,
                            flush=True,
                        )
                        changed.setdefault(case.name, set()).add(build)
                    runs[build].append(used)
                    csv_rows.append({
                        "name": case.name,
                        "unit": used["unit"],
                        "updates": used["updates"],
                        "steps": used["steps"],
                        "threads": threads,
                        "build": build,
                        "commit": commits.get(build) or "",
                        "run": round_num,
                        "ms": used["ms"],
                        "min_ms": used["min_ms"],
                        "updates_per_sec": used["updates_per_sec"],
                        "cpu_ms": used["cpu_ms"],
                        "wall_ms": used["wall_ms"],
                        "instructions": used.get("instructions", ""),
                        "cycles": used.get("cycles", ""),
                        "hash": state_hash,
                        "identical": ok,
                        "load": used["load"],
                    })

            for build, build_runs in runs.items():
                summary = summarize(case.name, threads, build, build_runs)
                results.append(summary)
                show_row(label, summary)

            for build in runs:
                if build != first and first in runs:
                    diff: Dict[str, object] = {
                        "name": case.name,
                        "threads": threads,
                        "build": build,
                        "against": first,
                        **compare(runs[build], runs[first]),
                    }
                    differences.append(diff)
                    show_change(label, diff)
    except (OSError, RuntimeError) as err:
        print(f"bench: {err}", file=sys.stderr)
        return 1

    machine = describe_machine() if (args.json or args.csv) else {}
    if args.json:
        report = {
            "rounds": args.rounds,
            "identical": not changed,
            "hashes": reference_hashes,
            "results": results,
            "differences": differences,
            "only_in": only_in,
            "commits": {b: commits.get(b) for b in builds},
            "environment": {**machine, "load": [start_load, load_average()]},
        }
        if not save_text(args.json, "JSON", json.dumps(report, indent=2) + "\n"):
            return 1
    if args.csv:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in csv_rows:
            writer.writerow({**row, **machine})
        if not save_text(args.csv, "CSV", buf.getvalue()):
            return 1

    for name, wrong_builds in changed.items():
        print(f"RESULT CHANGED: {name} ({', '.join(sorted(wrong_builds))})")
    print(f"identical output: {str(not changed).lower()}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
