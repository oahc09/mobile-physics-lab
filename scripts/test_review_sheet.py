"""Run from the repository root with python3 -m unittest scripts/test_review_sheet.py."""

from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_sheet as review  # noqa: E402


def rgb(w, h, pixel):
    return review.Image(w, h, [bytearray(v for x in range(w) for v in pixel(x, y))
                               for y in range(h)])


def png(w, h, raw, color=2):
    header = struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)
    return (review.SIGNATURE + review.chunk(b"IHDR", header)
            + review.chunk(b"IDAT", zlib.compress(raw)) + review.chunk(b"IEND", b""))


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frames = self.root / "frames"
        self.frames.mkdir()
        self.a = self.save("frame_0.png", rgb(16, 12, lambda x, y: (x, y, 0)))
        self.b = self.save("frame_1.png", rgb(16, 12, lambda x, y: (x, y, 255)))
        self.dest = self.root / "review.png"
        self.packet = self.root / "packet"

    def save(self, name, image):
        path = self.frames / name
        with path.open("wb") as stream:
            review.write_png(stream, image)
        return path

    def cli(self, *args):
        return review.main(list(map(str, args)))

    def reject(self, *args):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            self.cli(*args)
        self.assertEqual(error.exception.code, 2)
        self.assertIn("error:", stderr.getvalue())

    def test_filter_reconstruction(self):
        # The target second row is (9, 15, 21), (24, 27, 30).
        first = bytes([3, 6, 9, 12, 15, 18])
        second = bytes([9, 15, 21, 24, 27, 30])
        for mode, filtered in enumerate((second, (9, 15, 21, 15, 12, 9),
                                         (6, 9, 12, 12, 12, 12), (8, 12, 17, 14, 12, 11),
                                         (6, 9, 12, 12, 12, 9))):
            with self.subTest(mode=mode):
                self.a.write_bytes(png(2, 2, b"\0"+first+bytes([mode])+bytes(filtered)))
                self.assertEqual(review.read_png(self.a).rows, [first, second])

    def test_invalid_images_preserve_destination(self):
        valid = png(1, 1, b"\0abc")
        corrupt = bytearray(valid)
        corrupt[-1] ^= 1
        self.dest.write_bytes(b"existing")
        for data in (b"", b"not PNG", valid[:-1], valid+b"x", corrupt, png(0, 1, b""),
                     png(1, 0, b""), png(4097, 4096, b""), png(2**31, 1, b""),
                     png(1, 1, b"\0abc", color=6), png(1, 1, b"\5abc"), png(1, 1, b"\0a"),
                     png(1, 1, bytes(2_000_000)), review.SIGNATURE+b"\xff"*8):
            with self.subTest(size=len(data)):
                self.b.write_bytes(data)
                self.reject(self.a, self.b, "-o", self.dest)
                self.assertEqual(self.dest.read_bytes(), b"existing")
        with self.a.open("wb") as stream:
            stream.truncate(review.MAX_BYTES+1)
        self.reject(self.a, "-o", self.dest)

    def test_budget_before_canvas_allocation(self):
        with self.assertRaises(ValueError):
            review.Image(4097, 4096)
        with self.assertRaises(ValueError):
            review.Image(1, 1).resize(review.MAX_SIDE+1, 1)
        with patch.object(review, "MAX_PIXELS", 100000):
            self.reject(self.a, self.b, "-o", self.dest)
        self.assertFalse(self.dest.exists())

    def test_reject_bad_invocations_and_dimensions(self):
        other = self.save("other.png", review.Image(2, 2))
        for args in ((), ("--before", self.a), ("--clay", self.b),
                     (self.a, "--before", self.a, "--after", self.b), (self.a, other),
                     (self.a, "--count", 0), (self.a, "--columns", 9999),
                     (self.a, "--strip-start", 1), (self.a, "--label", "a\nb"),
                     (self.a, "--crop", "1,2"), (self.a, "--crop", "0,0,0,1"),
                     (self.a, "--crop", "1,2,16,8"), (self.a, "--crop", "0,0,99999999,1")):
            with self.subTest(args=args):
                self.reject(*args, "-o", self.dest)
        self.reject(self.a, "-o", self.root / "file.jpg")
        self.assertFalse(self.dest.exists())

    def test_input_alias_and_symlinks(self):
        original = self.a.read_bytes()
        self.reject(self.a, "-o", self.a)
        os.link(self.a, self.dest)
        self.reject(self.a, "-o", self.dest)
        self.dest.unlink()
        for target in (self.a, self.b, self.root / "missing"):
            self.dest.symlink_to(target)
            self.reject(self.a, "-o", self.dest)
            self.assertTrue(self.dest.is_symlink())
            self.dest.unlink()
        self.dest.mkdir()
        self.reject(self.a, "-o", self.dest)
        self.assertEqual(self.a.read_bytes(), original)

    def test_packet_preflight_includes_sidecars_and_skipped_frames(self):
        self.packet.mkdir()
        link = self.packet / "review_packet.json"
        link.symlink_to(self.a)
        self.reject(self.frames, "--out-dir", self.packet)
        self.assertEqual(list(self.packet.iterdir()), [link])
        link.unlink()
        (self.packet / "crops").symlink_to(self.frames, target_is_directory=True)
        self.reject(self.frames, "--out-dir", self.packet)
        self.assertFalse((self.packet / "contact.png").exists())
        self.reject(*([self.a]*9+[self.b, self.a]), "--count", 2, "-o", self.b)

    def test_failed_replace_preserves_destination_and_cleans_up(self):
        self.dest.write_bytes(b"existing")
        before = set(self.root.iterdir())
        with patch.object(os, "replace", side_effect=OSError("busy")) as replace:
            self.reject(self.a, "-o", self.dest)
        replace.assert_called_once()
        self.assertEqual(Path(replace.call_args.args[0]).parent, self.dest.parent)
        self.assertEqual(self.dest.read_bytes(), b"existing")
        self.assertEqual(set(self.root.iterdir()), before)

    def test_write_failure_and_late_symlink_are_rejected(self):
        with patch.object(review, "write_png", side_effect=OSError("full")):
            self.reject(self.a, "-o", self.dest)
        self.assertEqual(set(self.root.iterdir()), {self.frames})
        original = self.a.read_bytes()
        with patch.object(review, "write_png", side_effect=lambda *_: self.dest.symlink_to(self.a)):
            self.reject(self.a, "-o", self.dest)
        self.assertTrue(self.dest.is_symlink())
        self.assertEqual(self.a.read_bytes(), original)
        self.assertEqual(set(self.root.iterdir()), {self.frames, self.dest})

    def test_combined_sheet_and_metadata(self):
        self.dest.write_bytes(b"old")
        pair = ("--before", self.a, "--after", self.b, "--crop", "2,3,4,5")
        self.assertEqual(self.cli(*pair, "--output", self.dest), 0)
        first = self.dest.read_bytes()
        sheet = review.read_png(self.dest)
        self.assertGreater(sheet.w, 640)
        self.assertGreater(sheet.h, 360)
        pixels = b"".join(sheet.rows)
        self.assertIn(b"\xff\xff\0"*16, pixels)
        self.assertIn(b"\xdb\xe8\xf6", pixels)
        self.assertEqual(self.cli(*pair, "-o", self.dest, "--label", "V2"), 0)
        self.assertNotEqual(first, self.dest.read_bytes())
        self.assertEqual(set(self.root.iterdir()), {self.frames, self.dest})

    def test_pair_crops_and_overlay(self):
        self.cli("--beauty", self.a, "--clay", self.b, "--crop", "2,3,4,5",
                 "--out-dir", self.packet)
        for z in range(1, 5):
            image = review.read_png(self.packet / "crops" / f"clay_{z}x.png")
            self.assertEqual((image.w, image.h), (4*z, 5*z))
            self.assertEqual(image.rows[z-1][:3*z], bytes([2, 3, 255])*z)
            self.assertEqual(image.rows[-1][-3:], bytes([5, 7, 255]))
        a = rgb(3, 1, lambda x, y: (0, 0, 0))
        b = rgb(3, 1, lambda x, y: (0, 0, (0, 1, 255)[x]))
        heat, overlay = review.comparison(a, b)
        self.assertEqual(heat.rows[0], bytes([0, 0, 0, 4, 0, 0, 255, 255, 0]))
        self.assertEqual(overlay.rows[0], bytes(6)+b"\0\xff\xff")

    def test_exposure_thresholds_and_pattern(self):
        image = rgb(4, 1, lambda x, y: [(249, 255, 255), (0, 0, 6), (250,)*3, (5,)*3][x])
        self.save("beauty_42.png", image)
        self.cli(self.frames, "--pattern", "beauty_*.png", "--out-dir", self.packet)
        report = json.loads((self.packet / "review_packet.json").read_text())
        self.assertEqual(report["frame_count"], 1)
        self.assertEqual(set(report["exposure_samples"]), {"white", "black"})
        middle = image.crop((0, 0, 2, 1))
        self.assertEqual(review.exposure_crops([(0, middle, middle)]), {})

    def test_directory_edge_pop_sampling_and_repeatability(self):
        for i in range(12):
            def pixel(x, y):
                value = 220 if x >= 120 else 0
                if i == 4 and 5 <= x < 24 and 8 <= y < 28:
                    value = 255
                return (value,)*3
            self.save(f"frame_{i}.png", rgb(160, 90, pixel))
        args = (self.frames, "--count", 4, "--out-dir", self.packet)
        self.cli(*args)
        report = json.loads((self.packet / "review_packet.json").read_text())
        self.assertEqual([item["file"] for item in report["contact"]],
                         ["frame_0.png", "frame_3.png", "frame_7.png", "frame_11.png"])
        x, _, w, _ = report["crop_xywh"]
        self.assertTrue(x < 120 < x+w)
        self.assertLess(report["strip_xywh"][0], 24)
        self.assertEqual(len(report["strip"]), 8)
        self.assertEqual([s["index"] for s in report["strip"] if s["aligned_mae"]], [4, 5])
        self.assertTrue((self.packet / "strip_0-7.png").is_file())
        self.assertIn("frame + (x, y)", (self.packet / "review.md").read_text())
        files = {p: p.read_bytes() for p in self.packet.rglob("*") if p.is_file()}
        self.cli(*args)
        self.assertEqual({p: p.read_bytes() for p in files}, files)

    def test_motion_alignment_and_one_pixel(self):
        a = rgb(16, 8, lambda x, y: (x*8,)*3)
        b = rgb(16, 8, lambda x, y: (max(0, x-1)*8,)*3)
        self.assertEqual(review.aligned_error(a, b), (0.0, (1, 0)))
        single = self.save("one.png", review.Image(1, 1))
        self.assertEqual(self.cli(single, "--out-dir", self.packet), 0)
        report = json.loads((self.packet / "review_packet.json").read_text())
        self.assertEqual(report["crop_xywh"], [0, 0, 1, 1])
        self.assertIsNone(report["strip"][0]["aligned_mae"])


if __name__ == "__main__":
    unittest.main()
