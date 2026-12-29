#!/usr/bin/env python3
"""Unit tests for scripts/pgo_check.py (stdlib only)."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("pgo_check.py")


def make_fake_bench(path: Path, hash_value: str, median_ms: float) -> None:
    code = (
        f"#!{sys.executable}\n"
        "import json\n"
        f'print(json.dumps({{"name":"det_test","unit":"ops","updates":100,'
        f'"steps":4,"threads":1,"median_ms":{median_ms},"min_ms":{median_ms},'
        f'"updates_per_sec":1000.0,"hash":"{hash_value}"}}))\n'
    )
    path.write_text(code, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class TestPgoCheck(unittest.TestCase):
    def test_matching_hashes_and_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            b1 = d / "bench_base.py"
            b2 = d / "bench_pgo.py"
            rep = d / "report.json"
            make_fake_bench(b1, "0123456789abcdef", 10.0)
            make_fake_bench(b2, "0123456789abcdef", 8.5)
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--baseline", str(b1), "--candidate", str(b2), "--json", str(rep)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(rep.read_text(encoding="utf-8"))
            self.assertTrue(data["all_match"])
            self.assertEqual(data["kernels"][0]["delta_pct"], -15.0)
            # Ensure no absolute paths leaked into JSON report
            self.assertNotIn(str(d), rep.read_text(encoding="utf-8"))

    def test_hash_mismatch_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            b1 = d / "bench_base.py"
            b2 = d / "bench_bad.py"
            make_fake_bench(b1, "0123456789abcdef", 10.0)
            make_fake_bench(b2, "fedcba9876543210", 9.0)
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--baseline", str(b1), "--candidate", str(b2)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("HASH MISMATCH", proc.stdout)

    def test_raw_files_byte_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            b1 = d / "bench.py"
            make_fake_bench(b1, "aaaaaaaaaaaaaaaa", 5.0)
            fa = d / "a.bin"
            fb = d / "b.bin"
            fc = d / "c.bin"
            fa.write_bytes(b"\x00\x01\x02\x03")
            fb.write_bytes(b"\x00\x01\x02\x03")
            fc.write_bytes(b"\x00\x01\x02\x04")
            ok_proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--self-check", str(b1), "--raw-files", str(fa), str(fb)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok_proc.returncode, 0)
            bad_proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--self-check", str(b1), "--raw-files", str(fa), str(fc)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad_proc.returncode, 1)


if __name__ == "__main__":
    unittest.main()
