#!/usr/bin/env python3
"""
Generate 5 glTF 2.0 compliant .glb binary 3D models with embedded PNG textures,
UVs, outward normals, and triangle indices for mobile-physics-cpp business scenes.
"""
import io
import json
import math
import os
import struct
from PIL import Image, ImageDraw

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "models")
os.makedirs(OUT_DIR, exist_ok=True)


def normalize3(v):
    l = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if l < 1e-12:
        return (0.0, 1.0, 0.0)
    return (v[0]/l, v[1]/l, v[2]/l)


def recompute_normals(positions, indices):
    nx = [0.0] * len(positions)
    ny = [0.0] * len(positions)
    nz = [0.0] * len(positions)
    for i in range(0, len(indices), 3):
        i0, i1, i2 = indices[i], indices[i+1], indices[i+2]
        p0, p1, p2 = positions[i0], positions[i1], positions[i2]
        e1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
        e2 = (p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2])
        cx = e1[1]*e2[2] - e1[2]*e2[1]
        cy = e1[2]*e2[0] - e1[0]*e2[2]
        cz = e1[0]*e2[1] - e1[1]*e2[0]
        for idx in (i0, i1, i2):
            nx[idx] += cx
            ny[idx] += cy
            nz[idx] += cz
    return [normalize3((nx[i], ny[i], nz[i])) for i in range(len(positions))]


def pad4(b: bytes, fill: bytes = b"\x00") -> bytes:
    rem = len(b) % 4
    return b if rem == 0 else b + fill * (4 - rem)


def write_glb(path, name, positions, normals, uvs, indices, pil_image, base_color=(1.0, 1.0, 1.0, 1.0), double_sided=False):
    png_buf = io.BytesIO()
    pil_image.convert("RGBA").save(png_buf, format="PNG", optimize=True)
    png_bytes = png_buf.getvalue()

    pos_bytes = b"".join(struct.pack("<3f", *p) for p in positions)
    nrm_bytes = b"".join(struct.pack("<3f", *n) for n in normals)
    uv_bytes  = b"".join(struct.pack("<2f", *t) for t in uvs)
    idx_bytes = b"".join(struct.pack("<I", i) for i in indices)

    # Concatenate into single BIN buffer with 4-byte alignment
    chunks = []
    offsets = []
    lengths = []
    cur = 0
    for chunk in (pos_bytes, nrm_bytes, uv_bytes, idx_bytes, png_bytes):
        offsets.append(cur)
        lengths.append(len(chunk))
        padded = pad4(chunk)
        chunks.append(padded)
        cur += len(padded)
    bin_blob = b"".join(chunks)

    pmin = [min(p[k] for p in positions) for k in range(3)]
    pmax = [max(p[k] for p in positions) for k in range(3)]

    gltf = {
        "asset": {"version": "2.0", "generator": "mobile-physics-cpp/generate_glb_assets.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0,
                "mode": 4
            }]
        }],
        "materials": [{
            "name": f"{name}_mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": list(base_color),
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.05,
                "roughnessFactor": 0.75
            },
            "doubleSided": double_sided
        }],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": [{"bufferView": 4, "mimeType": "image/png", "name": f"{name}_tex"}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": lengths[0], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": lengths[1], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": lengths[2], "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": lengths[3], "target": 34963},
            {"buffer": 0, "byteOffset": offsets[4], "byteLength": lengths[4]},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3", "min": pmin, "max": pmax},
            {"bufferView": 1, "componentType": 5126, "count": len(normals),   "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uvs),       "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": len(indices),   "type": "SCALAR"},
        ],
    }

    json_bytes = pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)

    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(bin_blob), b"BIN\x00"))
        f.write(bin_blob)
    print(f"Generated {os.path.basename(path)}: {len(positions)} verts, {len(indices)//3} tris, {total_len//1024} KB")


# ----------------------------------------------------------------------------
# 1. mannequin_torso.glb — Studio Dressmaker Mannequin Torso + Neck + Shoulders
# ----------------------------------------------------------------------------
def gen_mannequin():
    # Profile (y, rx, rz) from pedestal base (y=0.0) to top of neck (y=1.68)
    profile = [
        (0.00, 0.24, 0.24),
        (0.05, 0.24, 0.24),
        (0.08, 0.045, 0.045),
        (0.68, 0.045, 0.045),
        (0.72, 0.19, 0.14),
        (0.84, 0.22, 0.16),
        (1.00, 0.17, 0.13),  # waist
        (1.18, 0.21, 0.16),  # ribcage
        (1.34, 0.24, 0.17),  # chest
        (1.46, 0.28, 0.14),  # shoulders
        (1.52, 0.11, 0.10),  # collar
        (1.66, 0.085, 0.085),# neck
        (1.70, 0.001, 0.001),# cap
    ]
    segs = 28
    positions, uvs, indices = [], [], []
    n_rings = len(profile)
    for r_idx, (y, rx, rz) in enumerate(profile):
        v = r_idx / (n_rings - 1)
        for s in range(segs + 1):
            u = s / segs
            ang = u * 2.0 * math.pi
            x = rx * math.cos(ang)
            z = rz * math.sin(ang)
            positions.append((x, y, z))
            uvs.append((u, 1.0 - v))
    stride = segs + 1
    for r_idx in range(n_rings - 1):
        for s in range(segs):
            a = r_idx * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            indices.extend([a, b, d, a, d, c])
    normals = recompute_normals(positions, indices)

    # Ivory linen tailor mannequin texture with subtle vertical princess seams & dark wood stand
    img = Image.new("RGBA", (256, 256), (234, 224, 208, 255))
    draw = ImageDraw.Draw(img)
    # Dark mahogany stand bottom band (v near 0 -> y near bottom of texture)
    draw.rectangle([0, 165, 255, 255], fill=(82, 56, 40, 255))
    draw.rectangle([0, 160, 255, 166], fill=(176, 146, 92, 255))  # brass collar ring
    # Subtle woven linen grain
    for y in range(0, 160, 4):
        shade = 230 + ((y // 4) % 2) * 8
        draw.line([(0, y), (255, y)], fill=(shade, shade - 10, shade - 24, 255))
    # Tailor seam lines
    for sx in (0, 64, 128, 192):
        draw.line([(sx, 12), (sx, 158)], fill=(185, 170, 150, 255), width=2)
    # Waist tape band
    draw.rectangle([0, 96, 255, 102], fill=(158, 52, 58, 255))

    write_glb(os.path.join(OUT_DIR, "mannequin_torso.glb"), "MannequinTorso",
              positions, normals, uvs, indices, img)


# ----------------------------------------------------------------------------
# 2. fabric_cape.glb — 16x16 Royal Brocade Fabric Cape (UV-mapped for Cloth3D)
# ----------------------------------------------------------------------------
def gen_fabric_cape():
    rows, cols = 16, 16
    spacing = 0.09
    width = (cols - 1) * spacing
    positions, uvs, indices = [], [], []
    for r in range(rows):
        for c in range(cols):
            x = c * spacing - 0.5 * width
            y = 1.50
            z = r * spacing
            positions.append((x, y, z))
            uvs.append((c / (cols - 1), r / (rows - 1)))
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            b = a + 1
            d = (r + 1) * cols + c
            e = d + 1
            indices.extend([a, d, e, a, e, b])
    normals = recompute_normals(positions, indices)

    # Royal crimson & gold brocade woven tartan + ornate embroidered bottom border
    img = Image.new("RGBA", (256, 256), (148, 26, 42, 255))
    draw = ImageDraw.Draw(img)
    # Woven fabric stripes
    for i in range(0, 256, 16):
        draw.rectangle([i, 0, i + 3, 255], fill=(176, 38, 54, 255))
        draw.rectangle([0, i, 255, i + 3], fill=(128, 20, 34, 255))
    # Subtle gold threads every 32px
    for i in range(16, 256, 32):
        draw.line([(i, 0), (i, 255)], fill=(224, 182, 86, 255), width=2)
        draw.line([(0, i), (255, i)], fill=(214, 170, 78, 255), width=2)
    # Ornate gold embroidered hem & side borders
    draw.rectangle([0, 224, 255, 255], fill=(198, 152, 54, 255))
    draw.rectangle([0, 230, 255, 248], fill=(120, 20, 34, 255))
    for x in range(8, 256, 16):
        draw.polygon([(x, 232), (x + 6, 239), (x, 246), (x - 6, 239)], fill=(242, 204, 96, 255))
    draw.rectangle([0, 0, 12, 255], fill=(212, 168, 68, 255))
    draw.rectangle([244, 0, 255, 255], fill=(212, 168, 68, 255))

    write_glb(os.path.join(OUT_DIR, "fabric_cape.glb"), "FabricCape",
              positions, normals, uvs, indices, img, double_sided=True)


# ----------------------------------------------------------------------------
# 3. soft_cushion.glb — Rounded Quilted 3D Soft Cushion (for VBD Tet Cage)
# ----------------------------------------------------------------------------
def gen_soft_cushion():
    # Subdivided spherified cube (6 faces x 5x5 grid) -> smooth rounded pillow
    sub = 5
    positions, uvs, indices = [], [], []
    faces = [
        ((0, 0, 1),  (1, 0, 0),  (0, 1, 0)),  # +Z
        ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),  # -Z
        ((1, 0, 0),  (0, 0, -1), (0, 1, 0)),  # +X
        ((-1, 0, 0), (0, 0, 1),  (0, 1, 0)),  # -X
        ((0, 1, 0),  (1, 0, 0),  (0, 0, -1)), # +Y
        ((0, -1, 0), (1, 0, 0),  (0, 0, 1)),  # -Y
    ]
    for nrm, u_ax, v_ax in faces:
        base = len(positions)
        for iy in range(sub + 1):
            fv = iy / sub
            sy = fv * 2.0 - 1.0
            for ix in range(sub + 1):
                fu = ix / sub
                sx = fu * 2.0 - 1.0
                px = nrm[0] + u_ax[0]*sx + v_ax[0]*sy
                py = nrm[1] + u_ax[1]*sx + v_ax[1]*sy
                pz = nrm[2] + u_ax[2]*sx + v_ax[2]*sy
                # Blend 45% cube + 55% sphere for soft plump cushion silhouette
                l = math.sqrt(px*px + py*py + pz*pz)
                bx = (0.45 * px + 0.55 * (px / l)) * 0.44
                by = (0.45 * py + 0.55 * (py / l)) * 0.38 + 0.44
                bz = (0.45 * pz + 0.55 * (pz / l)) * 0.44
                positions.append((bx, by, bz))
                uvs.append((fu, 1.0 - fv))
        stride = sub + 1
        for iy in range(sub):
            for ix in range(sub):
                a = base + iy * stride + ix
                b = a + 1
                c = a + stride
                d = c + 1
                indices.extend([a, b, d, a, d, c])
    normals = recompute_normals(positions, indices)

    # Warm teal quilted diamond-stitch cushion texture with cream buttons
    img = Image.new("RGBA", (256, 256), (42, 148, 158, 255))
    draw = ImageDraw.Draw(img)
    for y in range(0, 256, 8):
        shade = 40 + ((y // 8) % 2) * 8
        draw.line([(0, y), (255, y)], fill=(shade, 144 + ((y // 8) % 2) * 8, 156, 255), width=2)
    step = 64
    for i in range(-256, 512, step):
        draw.line([(i, 0), (i + 256, 256)], fill=(22, 92, 102, 255), width=3)
        draw.line([(i, 256), (i + 256, 0)], fill=(22, 92, 102, 255), width=3)
        draw.line([(i + 2, 0), (i + 258, 256)], fill=(120, 212, 218, 255), width=1)
    for y in range(32, 256, 64):
        for x in range(32, 256, 64):
            draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(244, 232, 198, 255), outline=(24, 88, 96, 255), width=2)
    draw.rectangle([0, 0, 255, 10], fill=(232, 186, 98, 255))
    draw.rectangle([0, 245, 255, 255], fill=(232, 186, 98, 255))

    write_glb(os.path.join(OUT_DIR, "soft_cushion.glb"), "SoftCushion",
              positions, normals, uvs, indices, img)


# ----------------------------------------------------------------------------
# 4. wood_crate.glb — Wooden Shipping Crate (Wood Planks + Diagonal Brace + Rivets)
# ----------------------------------------------------------------------------
def gen_wood_crate():
    h = 0.5
    face_defs = [
        # (corners CCW, normal)
        ([(-h,-h, h), ( h,-h, h), ( h, h, h), (-h, h, h)], ( 0, 0, 1)),
        ([( h,-h,-h), (-h,-h,-h), (-h, h,-h), ( h, h,-h)], ( 0, 0,-1)),
        ([( h,-h, h), ( h,-h,-h), ( h, h,-h), ( h, h, h)], ( 1, 0, 0)),
        ([(-h,-h,-h), (-h,-h, h), (-h, h, h), (-h, h,-h)], (-1, 0, 0)),
        ([(-h, h, h), ( h, h, h), ( h, h,-h), (-h, h,-h)], ( 0, 1, 0)),
        ([(-h,-h,-h), ( h,-h,-h), ( h,-h, h), (-h,-h, h)], ( 0,-1, 0)),
    ]
    positions, normals, uvs, indices = [], [], [], []
    for corners, nrm in face_defs:
        base = len(positions)
        for p in corners:
            positions.append(p)
            normals.append(nrm)
        uvs.extend([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        indices.extend([base, base+1, base+2, base, base+2, base+3])

    # Rich wooden plank texture with frame border, diagonal cross-brace & iron rivets
    img = Image.new("RGBA", (256, 256), (168, 114, 62, 255))
    draw = ImageDraw.Draw(img)
    # Horizontal planks + grain
    for y in range(256):
        grain = int(10 * math.sin(y * 0.35) + 6 * math.cos(y * 0.13))
        r = max(0, min(255, 168 + grain))
        g = max(0, min(255, 114 + int(grain * 0.7)))
        b = max(0, min(255, 62 + int(grain * 0.4)))
        draw.line([(0, y), (255, y)], fill=(r, g, b, 255))
    for py in (64, 128, 192):
        draw.line([(0, py), (255, py)], fill=(86, 54, 28, 255), width=3)
    # Diagonal wooden brace
    draw.line([(26, 230), (230, 26)], fill=(138, 88, 44, 255), width=26)
    draw.line([(26, 230), (230, 26)], fill=(96, 60, 30, 255), width=2)
    # Outer wooden frame border
    bw = 26
    draw.rectangle([0, 0, 255, bw], fill=(142, 92, 46, 255), outline=(78, 48, 24, 255), width=3)
    draw.rectangle([0, 255 - bw, 255, 255], fill=(142, 92, 46, 255), outline=(78, 48, 24, 255), width=3)
    draw.rectangle([0, 0, bw, 255], fill=(142, 92, 46, 255), outline=(78, 48, 24, 255), width=3)
    draw.rectangle([255 - bw, 0, 255, 255], fill=(142, 92, 46, 255), outline=(78, 48, 24, 255), width=3)
    # Iron corner rivets
    for rx in (13, 242):
        for ry in (13, 242):
            draw.ellipse([rx-5, ry-5, rx+5, ry+5], fill=(72, 78, 86, 255), outline=(185, 192, 200, 255), width=1)

    write_glb(os.path.join(OUT_DIR, "wood_crate.glb"), "WoodCrate",
              positions, normals, uvs, indices, img)


# ----------------------------------------------------------------------------
# 5. stone_basin.glb — Stone Water Basin (Floor + 4 Raised Stone Rim Walls)
# ----------------------------------------------------------------------------
def gen_stone_basin():
    positions, normals, uvs, indices = [], [], [], []

    def add_box(cx, cy, cz, hx, hy, hz, uv_scale=1.0):
        faces = [
            ([(-hx,-hy, hz), ( hx,-hy, hz), ( hx, hy, hz), (-hx, hy, hz)], ( 0, 0, 1), 2*hx, 2*hy),
            ([( hx,-hy,-hz), (-hx,-hy,-hz), (-hx, hy,-hz), ( hx, hy,-hz)], ( 0, 0,-1), 2*hx, 2*hy),
            ([( hx,-hy, hz), ( hx,-hy,-hz), ( hx, hy,-hz), ( hx, hy, hz)], ( 1, 0, 0), 2*hz, 2*hy),
            ([(-hx,-hy,-hz), (-hx,-hy, hz), (-hx, hy, hz), (-hx, hy,-hz)], (-1, 0, 0), 2*hz, 2*hy),
            ([(-hx, hy, hz), ( hx, hy, hz), ( hx, hy,-hz), (-hx, hy,-hz)], ( 0, 1, 0), 2*hx, 2*hz),
            ([(-hx,-hy,-hz), ( hx,-hy,-hz), ( hx,-hy, hz), (-hx,-hy, hz)], ( 0,-1, 0), 2*hx, 2*hz),
        ]
        for corners, nrm, uw, vh in faces:
            base = len(positions)
            for p in corners:
                positions.append((cx + p[0], cy + p[1], cz + p[2]))
                normals.append(nrm)
            su, sv = uw * uv_scale, vh * uv_scale
            uvs.extend([(0.0, sv), (su, sv), (su, 0.0), (0.0, 0.0)])
            indices.extend([base, base+1, base+2, base, base+2, base+3])

    # Recessed basin floor (4.8m x 4.8m inner area, y=0.0 top surface)
    add_box(0.0, -0.15, 0.0, 2.75, 0.15, 2.75, uv_scale=0.5)
    # 4 stone rim walls enclosing [-2.4, 2.4] x [-2.4, 2.4] up to y=0.95
    add_box(0.0, 0.48, -2.58, 2.75, 0.48, 0.18, uv_scale=0.5)
    add_box(0.0, 0.48,  2.58, 2.75, 0.48, 0.18, uv_scale=0.5)
    add_box(-2.58, 0.48, 0.0, 0.18, 0.48, 2.40, uv_scale=0.5)
    add_box( 2.58, 0.48, 0.0, 0.18, 0.48, 2.40, uv_scale=0.5)

    # Carved slate-stone masonry texture with subtle moss accents
    img = Image.new("RGBA", (256, 256), (92, 102, 112, 255))
    draw = ImageDraw.Draw(img)
    rows = 4
    bh = 256 // rows
    for r in range(rows):
        y0 = r * bh
        offset = (r % 2) * 32
        for c in range(-1, 5):
            x0 = c * 64 + offset
            shade = 84 + ((r * 7 + c * 13) % 24)
            moss = 10 if ((r + c) % 3 == 0) else 0
            draw.rectangle([x0 + 2, y0 + 2, x0 + 62, y0 + bh - 2],
                           fill=(shade, shade + 6 + moss, shade + 12, 255),
                           outline=(52, 60, 68, 255), width=2)
    write_glb(os.path.join(OUT_DIR, "stone_basin.glb"), "StoneBasin",
              positions, normals, uvs, indices, img)


if __name__ == "__main__":
    gen_mannequin()
    gen_fabric_cape()
    gen_soft_cushion()
    gen_wood_crate()
    gen_stone_basin()

# ============================================================================
# Textured glTF 2.0 assets for Scenes 14-21 (procedural geometry + 256x256 textures)
# ============================================================================
import random

class MB:
    """Mesh builder: collects positions / uvs / indices; normals recomputed at export."""
    def __init__(self):
        self.p, self.uv, self.idx, self.n = [], [], [], []

    def v(self, pos, uv, nrm=None):
        self.p.append(tuple(float(c) for c in pos))
        self.uv.append((float(uv[0]), float(uv[1])))
        self.n.append(nrm)
        return len(self.p) - 1

    def tri(self, a, b, c):
        self.idx.extend([a, b, c])

    def quad(self, a, b, c, d):
        self.idx.extend([a, b, c, a, c, d])

    def box(self, cx, cy, cz, hx, hy, hz, uv=(0.0, 0.0, 1.0, 1.0)):
        u0, v0, u1, v1 = uv
        faces = [
            ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
            ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
            ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
            ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ]
        for n, cs in faces:
            ids = [self.v((cx + x, cy + y, cz + z), t, n) for (x, y, z), t in
                   zip(cs, [(u0, v1), (u1, v1), (u1, v0), (u0, v0)])]
            self.quad(*ids)

    def loft(self, sections, segs=24, uv=(0, 0, 1, 1), cap_front=True, cap_back=True, axis="x"):
        """sections: list of (t, half_a, half_b, off_a). Cross-section ellipse in plane perpendicular to axis."""
        u0, v0, u1, v1 = uv
        rings = []
        nS = len(sections)
        for si, (t, ra, rb, oa) in enumerate(sections):
            ring = []
            for s in range(segs + 1):
                ang = 2 * math.pi * s / segs
                ca, cb = ra * math.cos(ang), rb * math.sin(ang)
                if axis == "x":
                    pos = (t, oa + ca, cb)
                elif axis == "y":
                    pos = (oa + ca, t, cb)
                else:
                    pos = (oa + ca, cb, t)
                ring.append(self.v(pos, (u0 + (u1 - u0) * si / max(1, nS - 1), v0 + (v1 - v0) * s / segs)))
            rings.append(ring)
        for si in range(nS - 1):
            for s in range(segs):
                a, b = rings[si][s], rings[si][s + 1]
                c, d = rings[si + 1][s + 1], rings[si + 1][s]
                if axis == "x":
                    self.idx.extend([a, c, b, a, d, c])
                else:
                    self.idx.extend([a, b, c, a, c, d])
        def cap(ring, sec, sign):
            t, ra, rb, oa = sec
            if axis == "x":
                cpos, n = (t, oa, 0.0), (sign, 0.0, 0.0)
            elif axis == "y":
                cpos, n = (oa, t, 0.0), (0.0, sign, 0.0)
            else:
                cpos, n = (oa, 0.0, t), (0.0, 0.0, sign)
            ci = self.v(cpos, (0.5 * (u0 + u1), 0.5 * (v0 + v1)), n)
            for s in range(segs):
                a = self.v(self.p[ring[s]], (0.5, 0.5), n)
                b = self.v(self.p[ring[s + 1]], (0.5, 0.5), n)
                if sign > 0:
                    self.tri(ci, a, b)
                else:
                    self.tri(ci, b, a)
        if cap_back:
            cap(rings[0], sections[0], -1 if axis != "x" else 1)
        if cap_front:
            cap(rings[-1], sections[-1], 1 if axis != "x" else -1)

    def surface(self, fn, nu, nv, uv=(0, 0, 1, 1), flip=False):
        u0, v0, u1, v1 = uv
        grid = []
        for j in range(nv + 1):
            row = []
            for i in range(nu + 1):
                su, sv = i / nu, j / nv
                row.append(self.v(fn(su, sv), (u0 + (u1 - u0) * su, v0 + (v1 - v0) * sv)))
            grid.append(row)
        for j in range(nv):
            for i in range(nu):
                a, b = grid[j][i], grid[j][i + 1]
                c, d = grid[j + 1][i + 1], grid[j + 1][i]
                if flip:
                    self.idx.extend([a, b, c, a, c, d])
                else:
                    self.idx.extend([a, d, c, a, c, b])

    def sphere(self, cx, cy, cz, r, seg=28, rings=18, uv=(0, 0, 1, 1), squash=(1, 1, 1)):
        def fn(u, v):
            th = v * math.pi
            ph = u * 2 * math.pi
            return (cx + r * squash[0] * math.sin(th) * math.cos(ph),
                    cy + r * squash[1] * math.cos(th),
                    cz + r * squash[2] * math.sin(th) * math.sin(ph))
        start = len(self.p)
        self.surface(fn, seg, rings, uv, flip=True)
        for k in range(start, len(self.p)):
            px, py, pz = self.p[k]
            self.n[k] = normalize3(((px - cx) / squash[0], (py - cy) / squash[1], (pz - cz) / squash[2]))

    def cylinder_y(self, cx, cz, y0, y1, r0, r1, seg=32, uv=(0, 0, 1, 1), caps=True):
        u0, v0, u1, v1 = uv
        ring0, ring1 = [], []
        for s in range(seg + 1):
            a = 2 * math.pi * s / seg
            ring0.append(self.v((cx + r0 * math.cos(a), y0, cz + r0 * math.sin(a)), (u0 + (u1 - u0) * s / seg, v1)))
            ring1.append(self.v((cx + r1 * math.cos(a), y1, cz + r1 * math.sin(a)), (u0 + (u1 - u0) * s / seg, v0)))
        for s in range(seg):
            self.idx.extend([ring0[s], ring0[s + 1], ring1[s + 1], ring0[s], ring1[s + 1], ring1[s]])
        if caps:
            for (ring, y, ny) in ((ring1, y1, 1.0), (ring0, y0, -1.0)):
                ci = self.v((cx, y, cz), (0.5, 0.5), (0, ny, 0))
                for s in range(seg):
                    a = self.v(self.p[ring[s]], (0.5, 0.5), (0, ny, 0))
                    b = self.v(self.p[ring[s + 1]], (0.5, 0.5), (0, ny, 0))
                    if ny > 0:
                        self.tri(ci, b, a)
                    else:
                        self.tri(ci, a, b)

    def export(self, fname, name, img, double_sided=False, base_color=(1, 1, 1, 1)):
        normals = recompute_normals(self.p, self.idx)
        for k, n in enumerate(self.n):
            if n is not None:
                normals[k] = normalize3(n)
        # fix flipped explicit normals: keep explicit ones (they encode outward direction)
        write_glb(os.path.join(OUT_DIR, fname), name, self.p, normals, self.uv, self.idx, img,
                  base_color=base_color, double_sided=double_sided)
        img.convert("RGB").save(os.path.join("/workspace/tex_upgrade/tex_" + fname.replace(".glb", ".png")))


def noise_img(base, amp, seed=1, size=256):
    rnd = random.Random(seed)
    img = Image.new("RGBA", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            d = rnd.randint(-amp, amp)
            px[x, y] = tuple(max(0, min(255, c + d)) for c in base[:3]) + (255,)
    return img


def blotches(draw, n, colors, rmin, rmax, seed=3, size=256):
    rnd = random.Random(seed)
    for _ in range(n):
        x, y = rnd.randrange(size), rnd.randrange(size)
        r = rnd.randint(rmin, rmax)
        c = rnd.choice(colors)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c)


# ---------------------------------------------------------------- textures
def tex_glider():
    img = noise_img((238, 240, 236), 5, 11)
    d = ImageDraw.Draw(img)
    # u along fuselage stations, v around; paint stripes
    d.rectangle([0, 0, 255, 40], fill=(214, 48, 42, 255))
    d.rectangle([0, 214, 255, 255], fill=(214, 48, 42, 255))
    d.rectangle([0, 44, 255, 50], fill=(32, 70, 140, 255))
    d.rectangle([0, 206, 255, 212], fill=(32, 70, 140, 255))
    # panel seams
    for x in range(16, 256, 32):
        d.line([(x, 0), (x, 255)], fill=(170, 176, 182, 255), width=1)
    for y in (80, 128, 176):
        d.line([(0, y), (255, y)], fill=(186, 190, 196, 255), width=1)
    # rivets
    for x in range(20, 256, 32):
        for y in range(60, 200, 12):
            d.point((x + 3, y), fill=(120, 126, 134, 255))
    # canopy band (dark tinted glass) around middle v and front u
    d.rectangle([150, 104, 214, 152], fill=(38, 70, 110, 255), outline=(20, 30, 50, 255), width=2)
    d.line([(182, 104), (182, 152)], fill=(150, 190, 230, 255), width=2)
    return img


def tex_valley():
    img = noise_img((86, 138, 62), 10, 5)
    d = ImageDraw.Draw(img)
    # meadow patches
    blotches(d, 90, [(96, 150, 66, 255), (74, 124, 54, 255), (110, 160, 72, 255)], 6, 18, 7)
    # contour lines
    for k in range(7):
        pts = []
        for x in range(0, 257, 4):
            y = 18 + k * 36 + 9 * math.sin(x * 0.035 + k * 1.3) + 4 * math.sin(x * 0.11 + k)
            pts.append((x, y))
        d.line(pts, fill=(58, 96, 44, 255), width=2)
    # runway strip across v in [0.42, 0.58] -> rows 107..148
    d.rectangle([0, 106, 255, 150], fill=(62, 64, 68, 255))
    for x in range(6, 256, 26):
        d.rectangle([x, 126, x + 14, 130], fill=(240, 240, 236, 255))
    d.line([(0, 109), (255, 109)], fill=(230, 230, 226, 255), width=2)
    d.line([(0, 147), (255, 147)], fill=(230, 230, 226, 255), width=2)
    for x in range(4, 30, 5):
        d.rectangle([x, 114, x + 2, 142], fill=(236, 236, 232, 255))
        d.rectangle([255 - x - 2, 114, 255 - x, 142], fill=(236, 236, 232, 255))
    return img


def tex_boulder():
    img = noise_img((128, 126, 118), 14, 9)
    d = ImageDraw.Draw(img)
    rnd = random.Random(4)
    for _ in range(40):
        x, y = rnd.randrange(256), rnd.randrange(256)
        pts = [(x + rnd.randint(-18, 18), y + rnd.randint(-12, 12)) for _ in range(5)]
        d.line(pts, fill=(86, 84, 80, 255), width=2)
    blotches(d, 60, [(78, 116, 52, 255), (92, 132, 58, 255), (64, 100, 46, 255), (110, 140, 70, 255)], 5, 16, 12)
    blotches(d, 25, [(150, 148, 140, 255)], 2, 5, 13)
    return img


def tex_meadow():
    img = noise_img((92, 124, 54), 12, 21)
    d = ImageDraw.Draw(img)
    blotches(d, 120, [(80, 108, 46, 255), (104, 136, 60, 255), (70, 96, 42, 255)], 4, 14, 22)
    rnd = random.Random(23)
    for _ in range(160):
        x, y = rnd.randrange(256), rnd.randrange(256)
        r = rnd.randint(3, 9)
        d.ellipse([x - r, y - r // 2, x + r, y + r // 2], fill=(104, 78, 50, 255))
    for _ in range(700):
        x, y = rnd.randrange(256), rnd.randrange(256)
        d.line([(x, y), (x + rnd.randint(-2, 2), y - rnd.randint(3, 7))], fill=(120, 160, 70, 255))
    return img


def tex_blade():
    img = Image.new("RGBA", (256, 256))
    px = img.load()
    rnd = random.Random(31)
    for y in range(256):
        t = 1.0 - y / 255.0  # v=0 top of texture = tip? use v: y=0 tip (light), y=255 root (dark)
        for x in range(256):
            edge = abs(x - 128) / 128.0
            r = 40 + 110 * t
            g = 92 + 130 * t
            b = 30 + 30 * t
            vein = 18 if (x % 32) < 3 else 0
            n = rnd.randint(-6, 6)
            px[x, y] = (int(max(0, r - 30 * edge + vein + n)), int(max(0, g - 30 * edge + vein + n)),
                        int(max(0, b - 10 * edge + n)), 255)
    d = ImageDraw.Draw(img)
    d.line([(128, 0), (128, 255)], fill=(190, 226, 120, 255), width=4)
    return img


def tex_chassis():
    img = noise_img((206, 92, 38), 5, 41)   # burnt orange body
    d = ImageDraw.Draw(img)
    # lower rocker band dark (v around middle -> sides). Use horizontal bands.
    d.rectangle([0, 196, 255, 255], fill=(42, 44, 50, 255))
    d.rectangle([0, 188, 255, 196], fill=(224, 226, 230, 255))
    # roof band light (top)
    d.rectangle([0, 0, 255, 58], fill=(232, 230, 222, 255))
    d.rectangle([0, 58, 255, 64], fill=(40, 42, 48, 255))
    # windows band
    d.rectangle([0, 70, 255, 118], fill=(46, 78, 112, 255))
    for x in range(0, 256, 52):
        d.rectangle([x, 70, x + 5, 118], fill=(28, 30, 36, 255))
    d.line([(0, 74), (255, 74)], fill=(140, 180, 220, 255), width=2)
    # door seams
    for x in (70, 128, 186):
        d.line([(x, 118), (x, 196)], fill=(120, 48, 18, 255), width=2)
    # headlight / tail light spots at ends
    d.rectangle([4, 130, 26, 160], fill=(255, 248, 200, 255), outline=(80, 80, 80, 255), width=2)
    d.rectangle([230, 130, 252, 160], fill=(220, 36, 36, 255), outline=(80, 20, 20, 255), width=2)
    return img


def tex_wheel():
    """u = around circumference, v = across width: sidewall | tread | sidewall; hub drawn on side caps via uv (0..0.25)."""
    img = noise_img((34, 34, 38), 4, 51)
    d = ImageDraw.Draw(img)
    # tread blocks
    for x in range(0, 256, 16):
        off = 10 if (x // 16) % 2 else 0
        d.polygon([(x, 70 + off), (x + 10, 62 + off), (x + 12, 120), (x + 2, 124)], fill=(58, 58, 64, 255))
        d.polygon([(x, 150 - off), (x + 10, 142 - off), (x + 12, 196), (x + 2, 192)], fill=(58, 58, 64, 255))
    d.rectangle([0, 124, 255, 134], fill=(22, 22, 26, 255))
    # sidewall lettering band
    for y in (30, 222):
        d.line([(0, y), (255, y)], fill=(70, 70, 76, 255), width=3)
    for x in range(8, 256, 24):
        d.rectangle([x, 40, x + 10, 46], fill=(120, 120, 126, 255))
        d.rectangle([x, 210, x + 10, 216], fill=(120, 120, 126, 255))
    return img


def tex_hub():
    img = Image.new("RGBA", (256, 256), (40, 40, 44, 255))
    d = ImageDraw.Draw(img)
    cx = cy = 128
    d.ellipse([8, 8, 248, 248], fill=(30, 30, 34, 255))
    d.ellipse([40, 40, 216, 216], fill=(176, 180, 186, 255), outline=(90, 94, 100, 255), width=3)
    for k in range(6):
        a = k * math.pi / 3
        x1, y1 = cx + 80 * math.cos(a - 0.18), cy + 80 * math.sin(a - 0.18)
        x2, y2 = cx + 80 * math.cos(a + 0.18), cy + 80 * math.sin(a + 0.18)
        d.polygon([(cx, cy), (x1, y1), (x2, y2)], fill=(70, 74, 80, 255))
    d.ellipse([104, 104, 152, 152], fill=(210, 214, 220, 255), outline=(90, 94, 100, 255), width=3)
    for k in range(5):
        a = k * 2 * math.pi / 5
        x, y = cx + 16 * math.cos(a), cy + 16 * math.sin(a)
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(60, 62, 68, 255))
    return img


def tex_road():
    img = noise_img((66, 68, 72), 9, 61)
    d = ImageDraw.Draw(img)
    # v across road width: shoulders, lane edges, center dashed line
    d.rectangle([0, 0, 255, 26], fill=(96, 92, 70, 255))
    d.rectangle([0, 230, 255, 255], fill=(96, 92, 70, 255))
    d.line([(0, 34), (255, 34)], fill=(232, 232, 226, 255), width=4)
    d.line([(0, 222), (255, 222)], fill=(232, 232, 226, 255), width=4)
    for x in range(0, 256, 48):
        d.rectangle([x, 125, x + 28, 131], fill=(236, 236, 230, 255))
    return img


def tex_bump():
    img = Image.new("RGBA", (256, 256), (240, 196, 30, 255))
    d = ImageDraw.Draw(img)
    for k in range(-8, 16):
        x = k * 32
        d.polygon([(x, 0), (x + 16, 0), (x + 16 - 256, 256), (x - 256, 256)], fill=(28, 28, 30, 255))
    return img


def tex_granite():
    img = noise_img((138, 136, 132), 12, 71)
    d = ImageDraw.Draw(img)
    rnd = random.Random(72)
    for _ in range(2600):
        x, y = rnd.randrange(256), rnd.randrange(256)
        c = rnd.choice([(70, 70, 74, 255), (190, 188, 182, 255), (110, 106, 100, 255), (160, 156, 150, 255)])
        r = rnd.choice([1, 1, 2, 3])
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    # weathering cracks
    for _ in range(9):
        x, y = rnd.randrange(256), rnd.randrange(256)
        pts = [(x, y)]
        for _ in range(6):
            x += rnd.randint(-20, 20); y += rnd.randint(4, 22)
            pts.append((x, y))
        d.line(pts, fill=(60, 58, 56, 255), width=2)
    blotches(d, 18, [(96, 118, 70, 255), (84, 106, 62, 255)], 4, 12, 73)
    return img


def tex_crystal_cut():
    img = noise_img((214, 96, 48), 10, 81)
    d = ImageDraw.Draw(img)
    rnd = random.Random(82)
    # crystalline facets
    for _ in range(70):
        x, y = rnd.randrange(256), rnd.randrange(256)
        s = rnd.randint(10, 30)
        c = rnd.choice([(236, 124, 62, 255), (188, 70, 40, 255), (248, 170, 96, 255), (255, 214, 150, 255), (170, 56, 36, 255)])
        pts = [(x + rnd.randint(-s, s), y + rnd.randint(-s, s)) for _ in range(rnd.randint(4, 6))]
        d.polygon(pts, fill=c, outline=(130, 40, 28, 255))
    for _ in range(40):
        x, y = rnd.randrange(256), rnd.randrange(256)
        d.line([(x, y), (x + rnd.randint(-14, 14), y + rnd.randint(-14, 14))], fill=(255, 236, 200, 255), width=1)
    return img


def tex_steel():
    img = noise_img((150, 156, 164), 4, 91)
    d = ImageDraw.Draw(img)
    rnd = random.Random(92)
    for _ in range(900):
        y = rnd.randrange(256)
        x = rnd.randrange(256)
        l = rnd.randint(10, 60)
        g = rnd.randint(-22, 22)
        d.line([(x, y), (x + l, y)], fill=(max(0, 150 + g), max(0, 156 + g), max(0, 164 + g), 255))
    # warning rivets band
    d.rectangle([0, 112, 255, 144], fill=(236, 190, 30, 255))
    for k in range(-4, 12):
        x = k * 32
        d.polygon([(x, 112), (x + 14, 112), (x + 14 - 32, 144), (x - 32, 144)], fill=(26, 26, 28, 255))
    for x in range(10, 256, 22):
        for y in (20, 236):
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(96, 100, 108, 255), outline=(210, 214, 220, 255), width=1)
    return img


def tex_slab():
    img = noise_img((112, 112, 116), 8, 95)
    d = ImageDraw.Draw(img)
    for i in range(0, 257, 64):
        d.line([(i, 0), (i, 255)], fill=(60, 60, 64, 255), width=3)
        d.line([(0, i), (255, i)], fill=(60, 60, 64, 255), width=3)
    blotches(d, 30, [(124, 122, 120, 255), (100, 100, 104, 255)], 4, 12, 96)
    return img


def tex_pedestal():
    img = noise_img((150, 146, 140), 6, 101)
    d = ImageDraw.Draw(img)
    rnd = random.Random(102)
    for _ in range(30):
        x, y = rnd.randrange(256), rnd.randrange(256)
        pts = [(x, y)]
        for _ in range(5):
            x += rnd.randint(-30, 30); y += rnd.randint(-20, 20)
            pts.append((x, y))
        d.line(pts, fill=(96, 90, 84, 255), width=1)
    # brushed metal rim band
    d.rectangle([0, 0, 255, 36], fill=(176, 180, 188, 255))
    for y in range(2, 36, 3):
        g = rnd.randint(-18, 18)
        d.line([(0, y), (255, y)], fill=(176 + g, 180 + g, 188 + g, 255))
    d.rectangle([0, 36, 255, 40], fill=(214, 176, 84, 255))
    return img


def tex_wax():
    img = noise_img((236, 140, 96), 5, 111)
    d = ImageDraw.Draw(img)
    blotches(d, 40, [(246, 164, 118, 255), (222, 118, 82, 255)], 8, 22, 112)
    return img


def tex_pool_tile():
    img = noise_img((206, 222, 226), 4, 121)
    d = ImageDraw.Draw(img)
    ts = 32
    rnd = random.Random(122)
    for r in range(8):
        for c in range(8):
            x0, y0 = c * ts, r * ts
            shade = rnd.randint(-10, 10)
            col = (70 + shade, 150 + shade, 186 + shade, 255) if (r + c) % 2 == 0 else (92 + shade, 170 + shade, 200 + shade, 255)
            d.rectangle([x0 + 2, y0 + 2, x0 + ts - 2, y0 + ts - 2], fill=col)
            d.line([(x0 + 3, y0 + 3), (x0 + ts - 4, y0 + 3)], fill=(170, 220, 236, 255))
    # waterline band (darker) at bottom rows
    return img


def tex_wet_rock():
    img = noise_img((78, 74, 70), 12, 131)
    d = ImageDraw.Draw(img)
    rnd = random.Random(132)
    # horizontal strata
    for y in range(0, 256, 18):
        d.line([(0, y + rnd.randint(-3, 3)), (255, y + rnd.randint(-3, 3))], fill=(52, 50, 48, 255), width=2)
    for _ in range(20):
        x, y = rnd.randrange(256), rnd.randrange(256)
        pts = [(x, y)]
        for _ in range(5):
            x += rnd.randint(-4, 4); y += rnd.randint(6, 20)
            pts.append((x, y))
        d.line(pts, fill=(40, 40, 42, 255), width=2)
    blotches(d, 55, [(70, 104, 48, 255), (58, 90, 42, 255), (86, 118, 56, 255)], 5, 15, 133)
    # wet sheen streaks
    for _ in range(30):
        x, y = rnd.randrange(256), rnd.randrange(256)
        d.line([(x, y), (x, y + rnd.randint(10, 40))], fill=(120, 126, 130, 255), width=1)
    return img


def tex_lab_glass():
    img = Image.new("RGBA", (256, 256), (206, 222, 230, 255))
    d = ImageDraw.Draw(img)
    # frosted noise
    rnd = random.Random(141)
    px = img.load()
    for y in range(256):
        for x in range(256):
            n = rnd.randint(-8, 8)
            px[x, y] = (206 + n, 222 + n, 230 + n, 255)
    # graduation marks along u (vertical ticks), v across
    for i in range(0, 256, 8):
        major = (i % 40 == 0)
        d.line([(i, 256 - (70 if major else 36)), (i, 255)], fill=(40, 70, 110, 255), width=3 if major else 2)
    for i in range(0, 256, 40):
        d.rectangle([i + 3, 150, i + 5, 156], fill=(40, 70, 110, 255))
    return img


# ---------------------------------------------------------------- geometry helpers
def airfoil_section(n=10):
    pts = []
    for i in range(n + 1):
        x = i / n
        pts.append(x)
    return pts


def wing(mb, root_le, span_dir, chord_dir, span, root_chord, tip_chord, thick, uv, sweep=0.0, n=8):
    """Loft a wing: span_dir unit vector, chord_dir unit vector (leading->trailing)."""
    def add(v, a, s):
        return (v[0] + a[0] * s, v[1] + a[1] * s, v[2] + a[2] * s)
    up = normalize3((span_dir[1] * chord_dir[2] - span_dir[2] * chord_dir[1],
                     span_dir[2] * chord_dir[0] - span_dir[0] * chord_dir[2],
                     span_dir[0] * chord_dir[1] - span_dir[1] * chord_dir[0]))
    rings_top, rings_bot = [], []
    stations = [0.0, 0.5, 1.0]
    for st in stations:
        chord = root_chord + (tip_chord - root_chord) * st
        base = add(root_le, span_dir, span * st)
        base = add(base, chord_dir, sweep * st)
        top, bot = [], []
        for i in range(n + 1):
            xc = i / n
            yt = 5 * thick * chord * (0.2969 * math.sqrt(xc) - 0.1260 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1015 * xc ** 4)
            p = add(base, chord_dir, xc * chord)
            top.append(mb.v(add(p, up, yt), (uv[0] + (uv[2] - uv[0]) * xc, uv[1] + (uv[3] - uv[1]) * st)))
            bot.append(mb.v(add(p, up, -yt), (uv[0] + (uv[2] - uv[0]) * xc, uv[1] + (uv[3] - uv[1]) * (1 - st))))
        rings_top.append(top)
        rings_bot.append(bot)
    for s in range(len(stations) - 1):
        for i in range(n):
            a, b = rings_top[s][i], rings_top[s][i + 1]
            c, d = rings_top[s + 1][i + 1], rings_top[s + 1][i]
            mb.quad(a, d, c, b)
            a, b = rings_bot[s][i], rings_bot[s][i + 1]
            c, d = rings_bot[s + 1][i + 1], rings_bot[s + 1][i]
            mb.quad(a, b, c, d)
    # tip cap
    s = len(stations) - 1
    for i in range(n):
        mb.quad(rings_top[s][i], rings_top[s][i + 1], rings_bot[s][i + 1], rings_bot[s][i])


# ---------------------------------------------------------------- assets
def gen_glider():
    mb = MB()
    # fuselage along +X (nose at +X)
    secs = [(1.05, 0.012, 0.012, 0.0), (0.92, 0.07, 0.065, 0.0), (0.70, 0.105, 0.095, 0.0),
            (0.40, 0.125, 0.11, 0.0), (0.05, 0.125, 0.11, 0.0), (-0.35, 0.10, 0.09, 0.01),
            (-0.75, 0.065, 0.06, 0.02), (-1.15, 0.04, 0.04, 0.03), (-1.32, 0.02, 0.02, 0.035)]
    mb.loft(secs, segs=28, uv=(0.0, 0.0, 1.0, 1.0), axis="x")
    # canopy bubble
    mb.sphere(0.42, 0.10, 0.0, 0.13, 20, 10, uv=(0.6, 0.40, 0.84, 0.60), squash=(1.9, 0.75, 0.8))
    # main wings (span along Z), root chord along -X
    wing(mb, (-0.04 + 0.30, 0.05, 0.08), (0, 0, 1), (-1, 0, 0), 1.55, 0.52, 0.30, 0.10, (0.0, 0.55, 1.0, 0.95), sweep=0.05)
    wing(mb, (-0.04 + 0.30, 0.05, -0.08), (0, 0, -1), (-1, 0, 0), 1.55, 0.52, 0.30, 0.10, (0.0, 0.55, 1.0, 0.95), sweep=0.05)
    # horizontal tail
    wing(mb, (-1.02, 0.08, 0.03), (0, 0, 1), (-1, 0, 0), 0.56, 0.28, 0.20, 0.08, (0.0, 0.0, 1.0, 0.16))
    wing(mb, (-1.02, 0.08, -0.03), (0, 0, -1), (-1, 0, 0), 0.56, 0.28, 0.20, 0.08, (0.0, 0.0, 1.0, 0.16))
    # vertical tail (span up)
    wing(mb, (-1.02, 0.08, 0.0), (0, 1, 0), (-1, 0, 0), 0.46, 0.32, 0.20, 0.08, (0.0, 0.0, 1.0, 0.16), sweep=0.12)
    mb.export("glider_aircraft.glb", "GliderAircraft", tex_glider())


def gen_valley():
    mb = MB()
    N = 40
    size = 90.0
    def h(x, z):
        return 1.6 * math.sin(x * 0.07) * math.cos(z * 0.06) + 0.9 * math.sin(x * 0.15 + z * 0.1) - 0.0
    def fn(u, v):
        x = (u - 0.5) * size
        z = (v - 0.5) * size
        # flatten runway corridor |z| < 5
        hh = h(x, z)
        k = min(1.0, max(0.0, (abs(z) - 5.0) / 6.0))
        return (x, hh * k * k * (3 - 2 * k) - 0.02, z)
    mb.surface(fn, N, N, flip=False)
    mb.export("valley_terrain.glb", "ValleyTerrain", tex_valley())


def gen_boulder():
    mb = MB()
    rnd = random.Random(5)
    bumps = [(rnd.uniform(0, 6.28), rnd.uniform(-1, 1), rnd.uniform(0.05, 0.12)) for _ in range(7)]
    def fn(u, v):
        th = v * math.pi
        ph = u * 2 * math.pi
        nx, ny, nz = math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)
        r = 0.40
        for (a, b, amp) in bumps:
            r += amp * math.sin(3.0 * ph + a) * math.cos(2.0 * th + b) * 0.5
        r *= 1.0
        return (r * nx * 1.05, r * ny * 0.92, r * nz)
    mb.surface(fn, 28, 18, flip=True)
    mb.export("meadow_boulder.glb", "MeadowBoulder", tex_boulder())


def gen_meadow_ground():
    mb = MB()
    s = 3.7
    mb.surface(lambda u, v: ((u - 0.5) * 2 * s, 0.0, (v - 0.5) * 2 * s), 8, 8)
    mb.export("meadow_ground.glb", "MeadowGround", tex_meadow())


def gen_grass_blade():
    mb = MB()
    # unit blade: base y=0, tip y=1, width 0.12 tapering; slight curve; v: 1 root -> 0 tip
    segs = 5
    L, R = [], []
    for i in range(segs + 1):
        t = i / segs
        w = 0.06 * (1.0 - 0.85 * t)
        bend = 0.12 * t * t
        L.append(mb.v((-w, t, bend), (0.0, 1.0 - t)))
        R.append(mb.v((w, t, bend), (1.0, 1.0 - t)))
    for i in range(segs):
        mb.quad(L[i], R[i], R[i + 1], L[i + 1])
    mb.export("grass_blade.glb", "GrassBlade", tex_blade(), double_sided=True)


def gen_chassis():
    mb = MB()
    # body: lower hull x in [-1.95, 1.95], y [-0.28, 0.28] relative to chassis center; use loft along x with rounded ends
    secs = [(-1.95, 0.70, 0.20, 0.0), (-1.80, 0.84, 0.27, 0.0), (-1.2, 0.86, 0.28, 0.0), (0.9, 0.86, 0.28, 0.0),
            (1.55, 0.84, 0.26, -0.01), (1.85, 0.76, 0.22, -0.03), (1.95, 0.60, 0.16, -0.05)]
    mb.loft(secs, segs=24, uv=(0.0, 0.40, 1.0, 1.0), axis="x")
    # cabin greenhouse
    cab = [(-1.15, 0.60, 0.20, 0.46), (-1.0, 0.70, 0.25, 0.46), (0.55, 0.70, 0.25, 0.46), (0.80, 0.58, 0.20, 0.42)]
    mb.loft(cab, segs=20, uv=(0.1, 0.0, 0.9, 0.46), axis="x")
    # hood
    mb.box(1.25, 0.27, 0.0, 0.55, 0.03, 0.62, uv=(0.6, 0.45, 0.95, 0.6))
    # roof rack rails
    mb.box(-0.25, 0.74, 0.55, 0.75, 0.025, 0.03, uv=(0.0, 0.0, 0.3, 0.1))
    mb.box(-0.25, 0.74, -0.55, 0.75, 0.025, 0.03, uv=(0.0, 0.0, 0.3, 0.1))
    # bumpers
    mb.box(1.98, -0.12, 0.0, 0.06, 0.09, 0.80, uv=(0.0, 0.80, 0.2, 0.98))
    mb.box(-1.98, -0.12, 0.0, 0.06, 0.09, 0.80, uv=(0.0, 0.80, 0.2, 0.98))
    mb.export("offroad_chassis.glb", "OffroadChassis", tex_chassis())


def gen_wheel():
    mb = MB()
    R = 0.34
    hw = 0.14
    seg = 36
    # tyre as lathe around Z axis: profile (radius, z)
    prof = [(0.20, -hw), (0.30, -hw * 1.02), (R, -hw * 0.8), (R, hw * 0.8), (0.30, hw * 1.02), (0.20, hw)]
    rings = []
    for pi, (r, z) in enumerate(prof):
        ring = []
        for s in range(seg + 1):
            a = 2 * math.pi * s / seg
            ring.append(mb.v((r * math.cos(a), r * math.sin(a), z), (0.5 * s / seg, pi / (len(prof) - 1))))
        rings.append(ring)
    for pi in range(len(prof) - 1):
        for s in range(seg):
            a, b = rings[pi][s], rings[pi][s + 1]
            c, d = rings[pi + 1][s + 1], rings[pi + 1][s]
            mb.idx.extend([a, d, c, a, c, b])
    # hub discs on both sides (planar mapped to hub texture)
    for z, sgn in ((hw * 0.85, 1), (-hw * 0.85, -1)):
        ci = mb.v((0, 0, z), (0.75, 0.5), (0, 0, sgn))
        ids = []
        for s in range(seg + 1):
            a = 2 * math.pi * s / seg
            ids.append(mb.v((0.205 * math.cos(a), 0.205 * math.sin(a), z), (0.75 + 0.24 * math.cos(a), 0.5 + 0.48 * math.sin(a)), (0, 0, sgn)))
        for s in range(seg):
            if sgn > 0:
                mb.tri(ci, ids[s], ids[s + 1])
            else:
                mb.tri(ci, ids[s + 1], ids[s])
    normals = recompute_normals(mb.p, mb.idx)
    # split texture: not possible with single image -> composite hub into wheel texture corners? Use separate approach:
    # remap hub uv into a second texture is impossible; instead bake hub into wheel texture is complex.
    comp = Image.new("RGBA", (256, 256))
    comp.paste(tex_wheel().resize((128, 256)), (0, 0))
    comp.paste(tex_hub().resize((128, 256)), (128, 0))
    mb.export("offroad_wheel.glb", "OffroadWheel", comp)


def gen_road():
    mb = MB()
    mb.surface(lambda u, v: (u, 0.0, (v - 0.5) * 6.0), 4, 4)
    mb.export("road_speedbump.glb", "RoadSpeedBump", tex_road(), double_sided=True)
    mb = MB()
    mb.surface(lambda u, v: (u, 0.0, (v - 0.5) * 6.0), 1, 1)
    mb.export("speedbump_stripes.glb", "SpeedBumpStripes", tex_bump(), double_sided=True)


def gen_fracture_assets():
    mb = MB()
    mb.box(0, 0, 0, 0.5, 0.5, 0.5)
    mb.export("fracture_outer_stone.glb", "FractureOuterStone", tex_granite())
    mb = MB()
    mb.box(0, 0, 0, 0.5, 0.5, 0.5)
    mb.export("fracture_inner_cut.glb", "FractureInnerCut", tex_crystal_cut())
    mb = MB()
    mb.sphere(0, 0, 0, 1.0, 32, 20)
    # rivet studs around equator
    for k in range(10):
        a = k * 2 * math.pi / 10
        mb.sphere(1.0 * math.cos(a), 0.0, 1.0 * math.sin(a), 0.07, 8, 6, uv=(0.0, 0.0, 0.2, 0.1))
    mb.export("steel_impactor.glb", "SteelImpactor", tex_steel())
    mb = MB()
    mb.box(0, -0.15, 0, 7.0, 0.15, 5.0, uv=(0, 0, 6, 4))
    mb.export("fracture_ground.glb", "FractureGround", tex_slab())


def gen_showreel_assets():
    mb = MB()
    mb.cylinder_y(0, 0, -1.42, -1.22, 1.25, 1.18, 48, uv=(0, 0.16, 1, 1))
    mb.cylinder_y(0, 0, -1.22, -1.16, 1.30, 1.30, 48, uv=(0, 0.0, 1, 0.15))
    mb.export("exhibit_pedestal.glb", "ExhibitPedestal", tex_pedestal())
    mb = MB()
    mb.sphere(0, 0, 0, 1.0)
    mb.export("viscous_wax.glb", "ViscousWax", tex_wax())

    # wave tank: floor + back wall + side walls + front low lip, outer shell
    mb = MB()
    t = 0.08
    mb.box(1.5, -t * 0.5, 0.75, 1.5 + t, t * 0.5, 0.75 + t, uv=(0, 0, 4, 2))
    mb.box(1.5, 0.9, -t * 0.5, 1.5 + t, 0.9, t * 0.5, uv=(0, 0, 4, 2))
    mb.box(-t * 0.5, 0.9, 0.75, t * 0.5, 0.9, 0.75, uv=(0, 0, 2, 2))
    mb.box(3.0 + t * 0.5, 0.9, 0.75, t * 0.5, 0.9, 0.75, uv=(0, 0, 2, 2))
    mb.box(1.5, 0.12, 1.5 + t * 0.5, 1.5 + t, 0.12, t * 0.5, uv=(0, 0, 4, 0.3))
    mb.export("wave_tank.glb", "WaveTank", tex_pool_tile())

    mb = MB()
    mb.box(0, 0, 0, 0.5, 0.5, 0.5)
    mb.export("cliff_terrace.glb", "CliffTerrace", tex_wet_rock())

    # lab dish: base slab + outer walls (for 3D view of the 2D well extruded along z)
    mb = MB()
    # frosted-glass lab base slab with graduated front edge + rear scale plate
    mb.box(0.0, -0.10, 0.0, 1.05, 0.10, 0.55, uv=(0.0, 0.55, 1.0, 1.0))
    mb.box(0.0, 0.36, -0.66, 1.05, 0.36, 0.035, uv=(0.0, 0.55, 1.0, 1.0))
    # brushed steel feet
    for sx in (-0.9, 0.9):
        mb.box(sx, -0.23, 0.0, 0.08, 0.03, 0.45, uv=(0.0, 0.0, 0.2, 0.1))
    mb.export("lab_dish.glb", "LabDish", tex_lab_glass())


if __name__ == "__main__" and os.environ.get("MPHYS_NEW_ASSETS", "1") == "1":
    gen_glider()
    gen_valley()
    gen_boulder()
    gen_meadow_ground()
    gen_grass_blade()
    gen_chassis()
    gen_wheel()
    gen_road()
    gen_fracture_assets()
    gen_showreel_assets()
