#!/usr/bin/env python3
# Ported from tuzuminami/symplect3d scripts/review_sheet.py, PR #113 (commit 2e69e37).
#
# MIT License
# Copyright (c) 2026 tuzumi minami
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Build offline review evidence from non-interlaced RGB8 render PNGs.

    python3 scripts/review_sheet.py out/ --out-dir review/
    python3 scripts/review_sheet.py --before a.png --after b.png --crop 40,20,80,60 -o pair.png
    python3 scripts/review_sheet.py --beauty b.png --clay c.png -o passes.png

Directories use natural filename order. Use --pattern 'beauty_*.png' to isolate
one pass. Explicit paths keep their argument order. The first and last images
are compared. Coordinates start at the top left of the original frame.
"""

import argparse
import fnmatch
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import zlib

SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
MAX_SIDE = 16384
MAX_FRAMES = 10000
GAP = 8
LABEL = 22


def check_size(w, h):
    if not (0 < w <= MAX_SIDE and 0 < h <= MAX_SIDE and w * h <= MAX_PIXELS):
        raise ValueError(f"invalid or oversized image: {w}x{h}")


class Image:
    def __init__(self, w, h, rows=None):
        check_size(w, h)
        self.w, self.h = w, h
        self.rows = rows if rows is not None else [bytearray(b"\x11\x16\x20" * w) for _ in range(h)]

    def paste(self, other, x, y):
        for i, row in enumerate(other.rows, y):
            self.rows[i][3*x:3*(x+other.w)] = row

    def crop(self, box):
        x, y, w, h = box
        return Image(w, h, [row[3*x:3*(x+w)] for row in self.rows[y:y+h]])

    def resize(self, w, h):
        """Nearest neighbour preserves pixel boundaries at integer zooms."""
        check_size(w, h)
        offsets = [3 * (x * self.w // w) for x in range(w)]
        rows = []
        for y in range(h):
            src = self.rows[y * self.h // h]
            rows.append(bytearray().join(src[i:i+3] for i in offsets))
        return Image(w, h, rows)


def unfilter(row, prev, mode):
    if mode == 0:
        return
    if mode > 4:
        raise ValueError("invalid PNG filter")
    for i, value in enumerate(row):
        left = row[i-3] if i >= 3 else 0
        up = prev[i]
        if mode == 1:
            predictor = left
        elif mode == 2:
            predictor = up
        elif mode == 3:
            predictor = (left + up) // 2
        else:  # Paeth, with the specified tie order
            corner = prev[i-3] if i >= 3 else 0
            a, b = abs(up - corner), abs(left - corner)
            c = abs(left + up - 2 * corner)
            predictor = left if a <= b and a <= c else up if b <= c else corner
        row[i] = (value + predictor) & 255


def read_png(path):
    """Bound both compressed data and zlib output before allocating scanlines."""
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
        raise ValueError(f"expected a regular PNG up to {MAX_BYTES} bytes: {path}")
    with path.open("rb") as stream:
        if stream.read(8) != SIGNATURE:
            raise ValueError(f"invalid PNG signature: {path}")
        decoder = zlib.decompressobj()
        raw = bytearray()
        expected = None
        previous = None
        palette = False
        started = False
        while True:
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError(f"truncated PNG: {path}")
            size, tag = struct.unpack(">I4s", header)
            if not tag.isalpha() or not tag[2:3].isupper():
                raise ValueError(f"invalid PNG chunk name: {path}")
            if size + stream.tell() + 4 > info.st_size or (previous is None and size != 13):
                raise ValueError(f"invalid PNG chunk length: {path}")
            data = stream.read(size)
            if stream.read(4) != struct.pack(">I", zlib.crc32(data, zlib.crc32(tag))):
                raise ValueError(f"invalid PNG checksum: {path}")
            if tag == b"IHDR" and previous is None and size == 13:
                w, h, depth, color, comp, filt, interlace = struct.unpack(">IIBBBBB", data)
                check_size(w, h)
                if (depth, color, comp, filt, interlace) != (8, 2, 0, 0, 0):
                    raise ValueError(f"expected non-interlaced RGB8 PNG: {path}")
                stride = w * 3 + 1
                expected = stride * h
            elif expected is None:
                raise ValueError(f"invalid PNG header: {path}")
            elif tag == b"IDAT":
                if previous != b"IDAT" and started:
                    raise ValueError("non-consecutive PNG data")
                started = True
                raw.extend(decoder.decompress(data, expected - len(raw) + 1))
                if len(raw) > expected or decoder.unused_data:
                    raise ValueError(f"excess PNG data: {path}")
            elif tag == b"IEND":
                if size or not decoder.eof or len(raw) != expected or stream.read(1):
                    raise ValueError(f"invalid PNG end or pixel count: {path}")
                break
            elif tag == b"PLTE":
                if started or palette or not 0 < size <= 768 or size % 3:
                    raise ValueError("invalid PNG palette")
                palette = True
            elif not tag[0] & 32:
                raise ValueError(f"invalid or unsupported critical PNG chunk: {tag!r}")
            previous = tag
    rows = []
    prev = bytes(w * 3)
    for start in range(0, expected, stride):
        row = raw[start+1:start+stride]
        unfilter(row, prev, raw[start])
        rows.append(row)
        prev = row
    return Image(w, h, rows)


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def write_png(stream, image):
    stream.write(SIGNATURE)
    stream.write(chunk(b"IHDR", struct.pack(">IIBBBBB", image.w, image.h, 8, 2, 0, 0, 0)))
    encoder = zlib.compressobj()
    for row in image.rows:
        block = encoder.compress(b"\0" + row)
        if block:
            stream.write(chunk(b"IDAT", block))
    stream.write(chunk(b"IDAT", encoder.flush()))
    stream.write(chunk(b"IEND", b""))


# Five columns per glyph, low bit at the top. No platform fonts or locale.
FONT = dict(zip(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-+.,:/_()= %?",
    ("3e5149453e 00427f4000 4261514946 2141454b31 1814127f10 2745454539 3c4a494930 "
     "0171090503 3649494936 064949291e 7e1111117e 7f49494936 3e41414122 7f4141221c "
     "7f49494941 7f09090901 3e4149497a 7f0808087f 00417f4100 2040413f01 7f08142241 "
     "7f40404040 7f020c027f 7f0408107f 3e4141413e 7f09090906 3e4151215e 7f09192946 "
     "2649494932 01017f0101 3f4040403f 1f2040201f 3f4038403f 6314081463 0304780403 "
     "6151494543 0808080808 08083e0808 0060600000 0040200000 0036360000 2010080402 "
     "4040404040 001c224100 0041221c00 1414141414 0000000000 2313086462 0201510906").split()
))


def caption(image, x, y, text, scale=1):
    for ch in text.upper():
        if x + 5 * scale > image.w:
            break
        for i, bits in enumerate(bytes.fromhex(FONT.get(ch, FONT["?"]))):
            for j in range(7):
                if bits & (1 << j):
                    start = (x + i * scale) * 3
                    for k in range(scale):
                        image.rows[y+j*scale+k][start:start+3*scale] = b"\xdb\xe8\xf6" * scale
        x += 6 * scale


def grid(items, columns, min_width=144):
    """Return labelled cells, retaining native pixel dimensions and scale."""
    columns = min(columns, len(items))
    cw = max(min_width, max(max(im.w, len(label) * 6) for label, im in items)) + GAP
    ch = max(im.h for _, im in items) + LABEL + GAP
    result = Image(cw * columns + GAP, ch * ((len(items)+columns-1)//columns) + GAP)
    for i, (label, im) in enumerate(items):
        r, c = divmod(i, columns)
        x, y = c*cw + GAP, r*ch + GAP
        caption(result, x, y+4, label)
        result.paste(im, x, y+LABEL)
    return result


def sheet(sections):
    result = Image(max(max(im.w, 12*len(title)+GAP) for title, im in sections),
                   sum(im.h + 32 for _, im in sections))
    y = 0
    for title, im in sections:
        result.rows[y:y+32] = [bytearray(b"\x24\x39\x50" * result.w) for _ in range(32)]
        caption(result, GAP, y+9, title, 2)
        result.paste(im, 0, y+32)
        y += im.h + 32
    return result


def thumbnail(im):
    scale = min(320 / im.w, 180 / im.h)
    return im.resize(max(1, round(im.w * scale)), max(1, round(im.h * scale)))


def ruled(thumb, w, h):
    result = Image(thumb.w+34, thumb.h+16)
    result.paste(thumb, 34, 16)
    for i in range(4):
        x, y = i * thumb.w // 4, i * thumb.h // 4
        if thumb.w >= 128:
            caption(result, 34+x, 2, str(x*w//thumb.w))
            result.rows[12][(34+x)*3:(35+x)*3] = b"\xff" * 3
        if thumb.h >= 48:
            caption(result, 0, 16+y, str(y*h//thumb.h))
            result.rows[16+y][90:99] = b"\xff" * 9
    return result


def delta(a, b, i):
    return max(abs(a[i+k] - b[i+k]) for k in range(3))


def gradient(im, x, y, step=1):
    i = 3*x
    row = im.rows[y]
    left = max(0, x-step)*3
    above = im.rows[max(0, y-step)]
    return max(delta(row, above, i),
               max(abs(row[i+k] - row[left+k]) for k in range(3)))


def comparison(a, b):
    """Black through red to yellow for max-channel absolute RGB8 difference."""
    heat = Image(a.w, a.h)
    overlay = Image(a.w, a.h)
    for y, (left, right) in enumerate(zip(a.rows, b.rows)):
        for i in range(0, 3*a.w, 3):
            d = delta(left, right, i)
            heat.rows[y][i:i+3] = bytes((min(255, 4*d), max(0, d*2-255), 0))
            # Mark contours of the second image in cyan on the first.
            edge = gradient(b, i//3, y) >= 32
            overlay.rows[y][i:i+3] = b"\x00\xff\xff" if edge else left[i:i+3]
    return heat, overlay


def centered(w, h, x, y):
    cw, ch = min(80, w), min(64, h)
    return (min(w-cw, max(0, x-cw//2)), min(h-ch, max(0, y-ch//2)), cw, ch)


def edge_box(first, last):
    """Sample a fixed grid, breaking ties by proximity to the frame centre."""
    w, h = first.w, first.h
    step = max(1, max(w, h) // 512)
    _, _, x, y = max(
        (max(gradient(first, x, y, step), gradient(last, x, y, step)),
         -((x-w//2)**2 + (y-h//2)**2), x, y)
        for y in range(0, h, step) for x in range(0, w, step)
    )
    return centered(w, h, x, y)


def changed_box(thumbs, w, h, fallback):
    """Find the highest sum of absolute changes in a 12x12 preview patch."""
    best = 0
    box = fallback
    for a, b in zip(thumbs, thumbs[1:]):
        for y in range(0, a.h, 12):
            for x in range(0, a.w, 12):
                score = sum(abs(i-j) for r in range(y, min(y+12, a.h))
                            for i, j in zip(a.rows[r][x*3:x*3+36], b.rows[r][x*3:x*3+36]))
                if score > best:
                    best = score
                    box = centered(w, h, min(a.w-1, x+6)*w//a.w, min(a.h-1, y+6)*h//a.h)
    return box


def exposure_crops(frames):
    """Find a reproducible example of each exposure extreme on the preview grid."""
    examples = {}
    for index, im, thumb in frames:
        for y, row in enumerate(thumb.rows):
            for x in range(thumb.w):
                pixel = row[3*x:3*x+3]
                if min(pixel) >= 250:  # Same white threshold as qa_diagnostics.
                    kind = "white"
                elif max(pixel) <= 5:
                    kind = "black"
                else:
                    continue
                if kind not in examples:
                    sx, sy = x*im.w//thumb.w, y*im.h//thumb.h
                    box = centered(im.w, im.h, sx, sy)
                    examples[kind] = (index, box, im.crop(box))
                    if len(examples) == 2:
                        return examples
    return examples


def aligned_error(prev, cur):
    """Local integer translation search, comparing the same interior at each offset."""
    m = min(2, (min(prev.w, prev.h)-1)//2)
    end = prev.w-m
    scores = []
    for dy in range(-m, m+1):
        for dx in range(-m, m+1):
            total = sum(abs(a-b) for y in range(m, prev.h-m)
                        for a, b in zip(prev.rows[y][3*m:3*end],
                                        cur.rows[y+dy][3*(m+dx):3*(end+dx)]))
            scores.append((total, dx*dx+dy*dy, dx, dy))
    total, _, dx, dy = min(scores)
    return round(total / (3*(prev.w-2*m)*(prev.h-2*m)), 3), (dx, dy)


def strip_panel(frames, box, load):
    items, stats = [], []
    prev = None
    for index, name in frames:
        im = load(index).crop(box)
        pixels = im.w * im.h
        means = [sum(sum(row[k::3]) for row in im.rows) / pixels for k in range(3)]
        luma = round(sum(c*v for c, v in zip(means, (0.2126, 0.7152, 0.0722))), 3)
        error, shift = aligned_error(prev, im) if prev else (None, None)
        stats.append({"index": index, "file": name, "mean_luma": luma,
                      "aligned_mae": error, "shift_xy": shift})
        label = f"F{index} Y{luma:.1f} D{error:.2f}" if prev else f"F{index} Y{luma:.1f} D-"
        items.append((label, im.resize(im.w*2, im.h*2)))
        prev = im
    return grid(items, len(items)), stats


def checked_box(spec, w, h):
    x, y, cw, ch = map(int, spec.split(","))
    if not (0 <= x and 0 <= y and 0 < cw <= 256 and 0 < ch <= 256
            and x+cw <= w and y+ch <= h):
        raise ValueError("--crop needs an in-frame x,y,w,h up to 256x256")
    return x, y, cw, ch


def make_review(paths, labels, args):
    first = read_png(paths[0])
    w, h = first.w, first.h
    last_index = len(paths)-1
    last = read_png(paths[-1]) if last_index else first
    if (last.w, last.h) != (w, h):
        raise ValueError("all frames must have the same dimensions")

    def load(index):
        if index in (0, last_index):
            return first if index == 0 else last
        im = read_png(paths[index])
        if (im.w, im.h) != (w, h):
            raise ValueError(f"frame dimensions differ: {paths[index]}")
        return im

    box = checked_box(args.crop, w, h) if args.crop else edge_box(first, last)
    n = min(len(paths), args.count)
    indices = [i*last_index//(n-1) for i in range(n)] if n > 1 else [0]
    strip = range(args.strip_start, min(len(paths), args.strip_start+8))
    thumbs = {i: thumbnail(load(i)) for i in sorted(set(indices).union(strip))}
    temporal_box = box if args.crop else changed_box([thumbs[i] for i in strip], w, h, box)
    contact = []
    for i in indices:
        name = paths[i].name
        role = labels[0] if i == 0 else labels[1] if i == last_index else ""
        contact.append((f"F{i} {role} {name[-36:]}", ruled(thumbs[i], w, h)))
    sections = [(f"{args.label} / {w}X{h} / {len(paths)} FRAMES", grid(contact, args.columns))]
    crops = [(labels[0], first.crop(box))]
    if last_index:
        crops.append((labels[1], last.crop(box)))
    zooms = [(f"{name} {z}X", im.resize(im.w*z, im.h*z))
             for name, im in crops for z in (1, 2, 3, 4)]
    coords = ",".join(map(str, box))
    sections.append((f"CROP X,Y,W,H / {coords}", grid(zooms, 4)))
    exposure = {}
    if not args.crop:
        exposure = exposure_crops([(0, first, thumbs[0]), (last_index, last, thumbs[last_index])])
    if exposure:
        examples = []
        for kind, (index, region, patch) in exposure.items():
            for z in (1, 3):
                title = f"F{index} {kind} {z}X {region[0]},{region[1]}"
                examples.append((title, patch.resize(patch.w*z, patch.h*z)))
        sections.append(("EXPOSURE / ALL CHANNELS 250-255 OR 0-5", grid(examples, 4)))
    if last_index:
        heat, edges = comparison(thumbs[0], thumbs[last_index])
        detail, contours = comparison(crops[0][1], crops[1][1])
        sections.append(("RGB DIFF / CYAN = SECOND IMAGE EDGES", grid([
            ("DIFF PREVIEW", heat), ("EDGES PREVIEW", edges),
            ("DIFF 4X", detail.resize(box[2]*4, box[3]*4)),
            ("EDGES 4X", contours.resize(box[2]*4, box[3]*4))], 4)))
    frames = [(i, paths[i].name) for i in strip]
    panel, stats = strip_panel(frames, temporal_box, load)
    roi = ",".join(map(str, temporal_box))
    sections.append((f"STRIP 2X / {roi} / Y LUMA / D ALIGNED MAE", panel))
    review = sheet(sections)
    strip_name = f"strip_{strip.start}-{strip.stop-1}.png"
    report = {
        "width": w, "height": h, "label": args.label, "frame_count": len(paths),
        "contact": [{"index": i, "file": paths[i].name} for i in indices],
        "crop_xywh": box, "strip_xywh": temporal_box, "strip": stats,
        "exposure_samples": {kind: {"index": i, "crop_xywh": region}
                             for kind, (i, region, _) in exposure.items()},
        "strip_file": strip_name, "comparison": [paths[0].name, paths[-1].name],
    }
    files = {"contact.png": review, strip_name: panel}
    files.update({f"crops/{label.lower().replace(' ', '_')}.png": im for label, im in zooms})
    files["review_packet.json"] = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode()
    files["review.md"] = (
        "# Visual inspection\n\n"
        "Report each verified defect as frame + (x, y) + measured metric + visual defect. "
        "List unverified regions separately. Coordinates are source pixels from top left.\n\n"
        f"- Check silhouettes, shadow steps and clipped regions in crop {coords}.\n"
        "- Check the first/last RGB difference (black = unchanged) and cyan edge overlay.\n"
        f"- Check {strip_name} for pops in {roi}. Y is Rec.709 luma on RGB8 bytes. "
        "D is mean absolute RGB8 error after local translation up to two pixels. "
        "A large residual alone does not prove a rendering defect.\n"
    ).encode()
    return files


def inputs(args):
    if args.before or args.after or args.beauty or args.clay:
        if args.inputs or (args.before or args.after) and (args.beauty or args.clay):
            raise ValueError("choose one input sequence or one comparison pair")
        if args.before and args.after:
            return [args.before, args.after], ("BEFORE", "AFTER")
        if args.beauty and args.clay:
            return [args.beauty, args.clay], ("BEAUTY", "CLAY")
        raise ValueError("supply both --before and --after, or both --beauty and --clay")
    paths = args.inputs
    if len(paths) == 1 and paths[0].is_dir():
        paths = []
        for path in args.inputs[0].iterdir():
            if not fnmatch.fnmatchcase(path.name, args.pattern):
                continue
            paths.append(path)
            if len(paths) > MAX_FRAMES:
                raise ValueError(f"too many frames (limit {MAX_FRAMES})")

        def key(path):
            pieces = re.split(r"([0-9]+)", path.name.lower())
            return [int(s) if i % 2 else s for i, s in enumerate(pieces)], path.name

        paths.sort(key=key)
    if not 1 <= len(paths) <= MAX_FRAMES:
        raise ValueError(f"expected 1..{MAX_FRAMES} input PNGs")
    return paths, ("BEFORE", "AFTER") if len(paths) > 1 else ("FRAME",)


def validate_target(path, sources):
    if path.parent.is_symlink():
        raise ValueError(f"refusing symbolic link output directory: {path.parent}")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"refusing symlink or non-file output: {path}")
    if (info.st_dev, info.st_ino) in sources:
        raise ValueError(f"output aliases an input PNG: {path}")


def publish(path, content, sources):
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_target(path, sources)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            if isinstance(content, Image):
                write_png(stream, content)
            else:
                stream.write(content)
        validate_target(path, sources)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="*", help="PNG files in order, or a frame directory")
    for name in ("before", "after", "beauty", "clay"):
        parser.add_argument("--"+name, type=Path, metavar="PNG")
    parser.add_argument("--pattern", default="*.png", help="Directory glob (default *.png)")
    parser.add_argument("--crop", metavar="X,Y,W,H", help="Source ROI up to 256x256 (default automatic)")
    parser.add_argument("--columns", type=int, default=4, help="Contact columns (1..8)")
    parser.add_argument("--count", type=int, default=16, help="Maximum evenly spaced previews (2..64)")
    parser.add_argument("--strip-start", type=int, default=0, help="First strip index, zero based")
    parser.add_argument("--label", default="REVIEW", help="Short ASCII title")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("-o", "--output", type=Path, help="Combined sheet PNG")
    dest.add_argument("--out-dir", type=Path, help="Write sheet, crops, strip, JSON and Markdown here")
    args = parser.parse_args(argv)
    try:
        paths, labels = inputs(args)
        if not 1 <= args.columns <= 8 or not 2 <= args.count <= 64:
            raise ValueError("expected 1..8 columns and 2..64 previews")
        if not 0 <= args.strip_start < len(paths):
            raise ValueError("--strip-start outside input sequence")
        if (not args.label.isascii() or not 1 <= len(args.label) <= 48
                or any(ch not in FONT for ch in args.label.upper())):
            raise ValueError("use 1..48 ASCII letters, digits, spaces or simple punctuation for --label")
        if args.output and args.output.suffix.lower() != ".png":
            raise ValueError("--output must end in .png")
        sources = set()
        for path in paths:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"expected a regular input file: {path}")
            sources.add((info.st_dev, info.st_ino))
        target = args.output or args.out_dir / "contact.png"
        validate_target(target, sources)
        files = make_review(paths, labels, args)
        if args.output:
            publish(target, files["contact.png"], sources)
        else:
            for name in files:
                validate_target(args.out_dir / name, sources)
            for name, content in files.items():
                publish(args.out_dir / name, content, sources)
    except (OSError, ValueError, zlib.error) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
