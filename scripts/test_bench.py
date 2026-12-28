#!/usr/bin/env python3
"""Unit and integration tests for scripts/bench.py (Python stdlib only)."""

import csv
import getpass
import json
import os
import platform
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BENCH_SCRIPT = SCRIPT_DIR / "bench.py"
sys.path.insert(0, str(SCRIPT_DIR))
import bench  # noqa: E402


def make_fake_kernel_bench(directory: Path, name: str, kernels: dict) -> Path:
    """Create a tiny executable Python script mimicking kernel_bench CLI & NDJSON output."""
    path = directory / name
    spec_json = json.dumps(kernels)
    script = f"""#!{sys.executable}
import json, sys

KERNELS = json.loads({spec_json!r})
args = sys.argv[1:]
if "--list" in args:
    for k in KERNELS:
        print(k)
    sys.exit(0)

items = list(KERNELS.keys())
steps_override = None
threads = 1
i = 0
while i < len(args):
    a = args[i]
    if a == "--items":
        items = args[i + 1].split(",")
        i += 2
    elif a == "--steps":
        steps_override = int(args[i + 1])
        i += 2
    elif a == "--threads":
        threads = int(args[i + 1])
        i += 2
    elif a == "--samples":
        i += 2
    else:
        i += 1

for item in items:
    if item not in KERNELS:
        print(f"unknown kernel {{item}}", file=sys.stderr)
        sys.exit(2)
    row = dict(KERNELS[item])
    if "hash_by_thread" in row:
        row["hash"] = row["hash_by_thread"].get(str(threads), row["hash"])
        del row["hash_by_thread"]
    row["threads"] = threads
    if steps_override is not None:
        row["steps"] = steps_override
    print(json.dumps(row))
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


CLOTH_ROW = {
    "name": "banded_cloth",
    "unit": "vertex",
    "updates": 1024,
    "steps": 40,
    "threads": 1,
    "median_ms": 1.2500,
    "min_ms": 1.1800,
    "updates_per_sec": 819200,
    "hash": "1122334455667788",
}

WATER_ROW = {
    "name": "shallow_water",
    "unit": "cell",
    "updates": 4096,
    "steps": 60,
    "threads": 1,
    "median_ms": 0.8000,
    "min_ms": 0.7600,
    "updates_per_sec": 5120000,
    "hash": "99aabbccddeeff00",
}

CAUSTICS_ROW = {
    "name": "water_caustics",
    "unit": "cell",
    "updates": 4096,
    "steps": 30,
    "threads": 1,
    "median_ms": 2.4000,
    "min_ms": 2.2500,
    "updates_per_sec": 1706667,
    "hash": "abcdef0123456789",
}


class BenchScriptTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_bench(self, *args):
        return subprocess.run(
            [sys.executable, str(BENCH_SCRIPT), *[str(a) for a in args]],
            capture_output=True,
            text=True,
        )

    def test_dual_build_identical_alternating_order_and_privacy(self):
        old_bin = make_fake_kernel_bench(
            self.dir, "old_bench", {"banded_cloth": CLOTH_ROW, "shallow_water": WATER_ROW}
        )
        faster_cloth = {**CLOTH_ROW, "median_ms": 1.0000, "min_ms": 0.9500, "updates_per_sec": 1024000}
        new_bin = make_fake_kernel_bench(
            self.dir, "new_bench", {"banded_cloth": faster_cloth, "shallow_water": WATER_ROW}
        )
        json_out = self.dir / "report.json"
        csv_out = self.dir / "report.csv"

        done = self.run_bench(
            "--baseline", old_bin,
            "--bin", new_bin,
            "--baseline-commit", "1111aaa",
            "--commit", "2222bbb",
            "--rounds", "3",
            "--steps", "5",
            "--threads", "1", "2",
            "--json", json_out,
            "--csv", csv_out,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("identical output: true", done.stdout)

        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertTrue(data["identical"])
        self.assertEqual(data["rounds"], 3)
        self.assertEqual(data["hashes"]["banded_cloth"], CLOTH_ROW["hash"])
        self.assertEqual(data["hashes"]["shallow_water"], WATER_ROW["hash"])
        self.assertEqual(data["commits"], {"baseline": "1111aaa", "current": "2222bbb"})
        self.assertEqual(data["only_in"], {})
        self.assertEqual(set(data["environment"].keys()), {"machine", "cores", "arch", "os", "load"})

        # Check paired comparison delta for banded_cloth: (1.0 / 1.25 - 1) * 100 = -20.0%
        cloth_diffs = [d for d in data["differences"] if d["name"] == "banded_cloth"]
        self.assertEqual(len(cloth_diffs), 2)
        for d in cloth_diffs:
            self.assertAlmostEqual(d["ms"]["median"], -20.0, places=2)
            self.assertAlmostEqual(d["ms"]["iqr"], 0.0, places=2)

        # Verify alternating execution order in CSV:
        # Round 1: baseline, current; Round 2: current, baseline; Round 3: baseline, current
        with csv_out.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2 * 2 * 3 * 2)  # 2 kernels * 2 thread counts * 3 rounds * 2 builds
        first_six = [(r["run"], r["build"], r["commit"]) for r in rows[:6]]
        self.assertEqual(
            first_six,
            [
                ("1", "baseline", "1111aaa"),
                ("1", "current", "2222bbb"),
                ("2", "current", "2222bbb"),
                ("2", "baseline", "1111aaa"),
                ("3", "baseline", "1111aaa"),
                ("3", "current", "2222bbb"),
            ],
        )

        # Privacy check: no hostname, no username, no absolute paths
        for saved in [json_out.read_text(encoding="utf-8"), csv_out.read_text(encoding="utf-8")]:
            for forbidden_path in [str(self.dir), str(Path.home()), "/workspace/", "/tmp/", "/home/"]:
                self.assertNotIn(forbidden_path, saved)
            for secret in [platform.node(), getpass.getuser()]:
                if secret:
                    self.assertNotRegex(saved, rf"\b{re.escape(secret)}\b")

    def test_hash_change_across_builds_exits_1(self):
        old_bin = make_fake_kernel_bench(
            self.dir, "old_bench", {"banded_cloth": CLOTH_ROW, "shallow_water": WATER_ROW}
        )
        bad_water = {**WATER_ROW, "hash": "99aabbccddeeff01"}
        new_bin = make_fake_kernel_bench(
            self.dir, "new_bench", {"banded_cloth": CLOTH_ROW, "shallow_water": bad_water}
        )
        json_out = self.dir / "mismatch.json"

        done = self.run_bench(
            "--baseline", old_bin,
            "--bin", new_bin,
            "--rounds", "2",
            "--json", json_out,
        )
        self.assertEqual(done.returncode, 1)
        self.assertIn("MISMATCH shallow_water state: current build, 1 threads, run 1", done.stderr)
        self.assertIn("RESULT CHANGED: shallow_water (current)", done.stdout)
        self.assertNotIn("RESULT CHANGED: banded_cloth", done.stdout)
        self.assertIn("identical output: false", done.stdout)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertFalse(data["identical"])

    def test_hash_change_across_threads_exits_1(self):
        nondet_cloth = {
            **CLOTH_ROW,
            "hash_by_thread": {"1": "1122334455667788", "2": "1122334455667799"},
        }
        cand_bin = make_fake_kernel_bench(self.dir, "cand_bench", {"banded_cloth": nondet_cloth})
        done = self.run_bench("--bin", cand_bin, "--threads", "1", "2", "--rounds", "2")
        self.assertEqual(done.returncode, 1)
        self.assertIn("MISMATCH banded_cloth state: current build, 2 threads, run 1", done.stderr)
        self.assertIn("RESULT CHANGED: banded_cloth (current)", done.stdout)

    def test_only_in_kernel_does_not_fail(self):
        old_bin = make_fake_kernel_bench(self.dir, "old_bench", {"banded_cloth": CLOTH_ROW})
        new_bin = make_fake_kernel_bench(
            self.dir, "new_bench", {"banded_cloth": CLOTH_ROW, "water_caustics": CAUSTICS_ROW}
        )
        json_out = self.dir / "only_in.json"
        done = self.run_bench(
            "--baseline", old_bin,
            "--bin", new_bin,
            "--rounds", "2",
            "--json", json_out,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("water_caustics", done.stdout)
        self.assertIn("only in current", done.stdout)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertTrue(data["identical"])
        self.assertEqual(data["only_in"], {"water_caustics": "current"})

    def test_noise_mode_reports_median_and_iqr(self):
        cand_bin = make_fake_kernel_bench(
            self.dir, "cand_bench", {"banded_cloth": CLOTH_ROW, "shallow_water": WATER_ROW}
        )
        json_out = self.dir / "noise.json"
        done = self.run_bench(
            "--bin", cand_bin,
            "--noise",
            "--rounds", "3",
            "--json", json_out,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("IQR", done.stdout)
        self.assertIn("identical output: true", done.stdout)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(len(data["differences"]), 2)
        for diff in data["differences"]:
            self.assertEqual(diff["build"], "same")
            self.assertEqual(diff["against"], "current")
            self.assertIn("median", diff["ms"])
            self.assertIn("iqr", diff["ms"])
            self.assertAlmostEqual(diff["ms"]["median"], 0.0, places=2)

    def test_perf_counts_parser(self):
        sample = (
            "123456789,,instructions:u,1000000,100.00,1.50,insn per cycle\n"
            "82304526,,cycles:u,1000000,100.00,,\n"
            "42.50,msec,task-clock,42500000,100.00,1.00,CPUs utilized\n"
        )
        parsed = bench.perf_counts(sample)
        self.assertEqual(parsed["instructions"], 123456789)
        self.assertEqual(parsed["cycles"], 82304526)
        self.assertAlmostEqual(parsed["cpu_ms"], 42.5, places=3)
        self.assertEqual(bench.perf_counts("<not supported>,,instructions:u\n"), {})


if __name__ == "__main__":
    unittest.main()
