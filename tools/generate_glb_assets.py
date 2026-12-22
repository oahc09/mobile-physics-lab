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
# High-Detail 512x512 Procedural Textures & Watertight glTF 2.0 Assets (Scenes 14-21)
# ============================================================================
import random
import numpy as np

# ---------------- Vectorized Tileable 512x512 Noise Helpers ----------------
def _value_noise_tile(size, freq, rng):
    g = rng.random((freq, freq)).astype(np.float32)
    coords = np.linspace(0.0, freq, size, endpoint=False, dtype=np.float32)
    ix = np.floor(coords).astype(np.int32)
    fx = coords - ix
    # Quintic smoothstep
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    ix0 = ix % freq
    ix1 = (ix0 + 1) % freq
    c00 = g[ix0[:, None], ix0[None, :]]
    c10 = g[ix0[:, None], ix1[None, :]]
    c01 = g[ix1[:, None], ix0[None, :]]
    c11 = g[ix1[:, None], ix1[None, :]]
    nx0 = c00 * (1.0 - ux[None, :]) + c10 * ux[None, :]
    nx1 = c01 * (1.0 - ux[None, :]) + c11 * ux[None, :]
    return nx0 * (1.0 - ux[:, None]) + nx1 * ux[:, None]

def fbm2d(size=512, octaves=6, base_freq=4, seed=0, persistence=0.52):
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    freq = base_freq
    for _ in range(octaves):
        acc += amp * _value_noise_tile(size, freq, rng)
        norm += amp
        amp *= persistence
        freq = min(size, freq * 2)
    return acc / max(norm, 1e-6)

def ridged2d(size=512, octaves=5, base_freq=6, seed=100, persistence=0.52):
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    freq = base_freq
    for _ in range(octaves):
        n = _value_noise_tile(size, freq, rng)
        r = 1.0 - np.abs(2.0 * n - 1.0)
        acc += amp * (r * r)
        norm += amp
        amp *= persistence
        freq = min(size, freq * 2)
    return acc / max(norm, 1e-6)

def arr_to_rgba(rgb, alpha=None):
    rgb_u8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    h, w, _ = rgb_u8.shape
    if alpha is None:
        a_u8 = np.full((h, w, 1), 255, dtype=np.uint8)
    else:
        a_u8 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., None]
    return Image.fromarray(np.concatenate([rgb_u8, a_u8], axis=-1), mode="RGBA")

# ---------------- Mesh Builder with Guaranteed Outward CCW Winding ----------------
class MB:
    """Mesh builder with outward-facing CCW primitives & clean normal export."""
    def __init__(self):
        self.p, self.uv, self.idx, self.n = [], [], [], []

    def v(self, pos, uv, nrm=None):
        self.p.append((float(pos[0]), float(pos[1]), float(pos[2])))
        self.uv.append((float(uv[0]), float(uv[1])))
        self.n.append(None if nrm is None else (float(nrm[0]), float(nrm[1]), float(nrm[2])))
        return len(self.p) - 1

    def tri(self, a, b, c):
        self.idx.extend([a, b, c])

    def quad(self, a, b, c, d):
        self.idx.extend([a, b, c, a, c, d])

    def quad_outward(self, p0, p1, p2, p3, uv_box, ref_out):
        """Emit a flat quad guaranteed to face along ref_out."""
        u0, v0, u1, v1 = uv_box
        e1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
        e2 = (p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2])
        nx = e1[1]*e2[2] - e1[2]*e2[1]
        ny = e1[2]*e2[0] - e1[0]*e2[2]
        nz = e1[0]*e2[1] - e1[1]*e2[0]
        nl = math.sqrt(nx*nx + ny*ny + nz*nz)
        if nl < 1e-9:
            return
        nx, ny, nz = nx/nl, ny/nl, nz/nl
        if nx*ref_out[0] + ny*ref_out[1] + nz*ref_out[2] < 0.0:
            p1, p3 = p3, p1
            nx, ny, nz = -nx, -ny, -nz
        n = (nx, ny, nz)
        a = self.v(p0, (u0, v1), n)
        b = self.v(p1, (u1, v1), n)
        c = self.v(p2, (u1, v0), n)
        d = self.v(p3, (u0, v0), n)
        self.quad(a, b, c, d)

    def box(self, cx, cy, cz, hx, hy, hz, uv=(0.0, 0.0, 1.0, 1.0)):
        u0, v0, u1, v1 = uv
        faces = [
            ((1, 0, 0),  [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
            ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
            ((0, 1, 0),  [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
            ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
            ((0, 0, 1),  [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
            ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ]
        for n, cs in faces:
            ids = [self.v((cx + x, cy + y, cz + z), t, n) for (x, y, z), t in
                   zip(cs, [(u0, v1), (u1, v1), (u1, v0), (u0, v0)])]
            self.quad(*ids)

    def tapered_box(self, x0, x1, y_bot, y_top, z0_bot, z1_bot, z0_top, z1_top,
                    x_top0=None, x_top1=None, uv_side=(0,0,1,1), uv_top=None, uv_front=None, uv_back=None):
        """Convex frustum/prism along X with guaranteed outward CCW normals on all 6 faces."""
        xt0 = x0 if x_top0 is None else x_top0
        xt1 = x1 if x_top1 is None else x_top1
        ut = uv_side if uv_top is None else uv_top
        uf = uv_side if uv_front is None else uv_front
        ub = uv_side if uv_back is None else uv_back
        # 8 corners: B=bottom, T=top; 0=back(-X), 1=front(+X); L=-Z, R=+Z
        B0L = (x0,  y_bot, -z0_bot); B0R = (x0,  y_bot,  z0_bot)
        B1L = (x1,  y_bot, -z1_bot); B1R = (x1,  y_bot,  z1_bot)
        T0L = (xt0, y_top, -z0_top); T0R = (xt0, y_top,  z0_top)
        T1L = (xt1, y_top, -z1_top); T1R = (xt1, y_top,  z1_top)
        cx = 0.5 * (x0 + x1); cy = 0.5 * (y_bot + y_top)
        def out_from_center(pts):
            mx = sum(p[0] for p in pts) * 0.25 - cx
            my = sum(p[1] for p in pts) * 0.25 - cy
            mz = sum(p[2] for p in pts) * 0.25
            return (mx, my, mz)
        self.quad_outward(B1R, B1L, T1L, T1R, uf, out_from_center([B1R, B1L, T1L, T1R]))  # +X front
        self.quad_outward(B0L, B0R, T0R, T0L, ub, out_from_center([B0L, B0R, T0R, T0L]))  # -X back
        self.quad_outward(T0R, T1R, T1L, T0L, ut, (0, 1, 0))                               # +Y top
        self.quad_outward(B0L, B1L, B1R, B0R, uv_side, (0, -1, 0))                         # -Y bottom
        self.quad_outward(B0R, B1R, T1R, T0R, uv_side, (0, 0, 1))                          # +Z right
        self.quad_outward(B1L, B0L, T0L, T1L, uv_side, (0, 0, -1))                         # -Z left

    def loft(self, sections, segs=24, uv=(0, 0, 1, 1), cap_front=True, cap_back=True, axis="x"):
        u0, v0, u1, v1 = uv
        rings = []
        nS = len(sections)
        for si, (t, ra, rb, oa) in enumerate(sections):
            ring = []
            for s in range(segs + 1):
                ang = 2 * math.pi * s / segs
                ca, cb = ra * math.cos(ang), rb * math.sin(ang)
                if axis == "x":
                    p = (t, cb + oa, ca)
                elif axis == "y":
                    p = (ca, t, cb + oa)
                else:
                    p = (ca, cb + oa, t)
                u = u0 + (u1 - u0) * (si / max(1, nS - 1))
                v = v0 + (v1 - v0) * (s / segs)
                ring.append(self.v(p, (u, v)))
            rings.append(ring)
        for si in range(nS - 1):
            for s in range(segs):
                a, b = rings[si][s], rings[si][s + 1]
                c, d = rings[si + 1][s + 1], rings[si + 1][s]
                self.quad(a, d, c, b)
        if cap_back:
            t, _, _, oa = sections[0]
            cp = (t, oa, 0) if axis == "x" else ((0, t, oa) if axis == "y" else (0, oa, t))
            ci = self.v(cp, (u0, 0.5 * (v0 + v1)))
            for s in range(segs):
                self.tri(ci, rings[0][s], rings[0][s + 1])
        if cap_front:
            t, _, _, oa = sections[-1]
            cp = (t, oa, 0) if axis == "x" else ((0, t, oa) if axis == "y" else (0, oa, t))
            ci = self.v(cp, (u1, 0.5 * (v0 + v1)))
            for s in range(segs):
                self.tri(ci, rings[-1][s + 1], rings[-1][s])

    def surface(self, fn, nu, nv, uv=(0, 0, 1, 1)):
        u0, v0, u1, v1 = uv
        grid = []
        for j in range(nv + 1):
            row = []
            for i in range(nu + 1):
                fu, fv = i / nu, j / nv
                row.append(self.v(fn(fu, fv), (u0 + (u1 - u0) * fu, v0 + (v1 - v0) * fv)))
            grid.append(row)
        for j in range(nv):
            for i in range(nu):
                self.quad(grid[j][i], grid[j + 1][i], grid[j + 1][i + 1], grid[j][i + 1])

    def sphere(self, cx, cy, cz, r, segs=32, rings=20, deform=None, uv=(0, 0, 1, 1)):
        u0, v0, u1, v1 = uv
        grid = []
        for j in range(rings + 1):
            phi = math.pi * j / rings
            row = []
            for i in range(segs + 1):
                th = 2 * math.pi * i / segs
                nx = math.sin(phi) * math.cos(th)
                ny = math.cos(phi)
                nz = math.sin(phi) * math.sin(th)
                rr = r * (deform(nx, ny, nz) if deform else 1.0)
                row.append(self.v((cx + rr * nx, cy + rr * ny, cz + rr * nz),
                                  (u0 + (u1 - u0) * (i / segs), v0 + (v1 - v0) * (j / rings))))
            grid.append(row)
        for j in range(rings):
            for i in range(segs):
                self.quad(grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i])

    def cylinder_y(self, cx, cz, y0, y1, r0, r1, segs=48, uv=(0, 0, 1, 1), top_uv=(0.5, 0.58, 0.36)):
        u0, v0, u1, v1 = uv
        bot, top = [], []
        for s in range(segs + 1):
            a = 2 * math.pi * s / segs
            ca, sa = math.cos(a), math.sin(a)
            u = u0 + (u1 - u0) * (s / segs)
            bot.append(self.v((cx + r0 * ca, y0, cz + r0 * sa), (u, v1), (ca, 0, sa)))
            top.append(self.v((cx + r1 * ca, y1, cz + r1 * sa), (u, v0), (ca, 0, sa)))
        for s in range(segs):
            self.quad(bot[s], bot[s + 1], top[s + 1], top[s])
        # Planar-mapped top & bottom caps so marble veining is crisp on top surface
        tu, tv, tr = top_uv
        ct = self.v((cx, y1, cz), (tu, tv), (0, 1, 0))
        cb = self.v((cx, y0, cz), (tu, tv), (0, -1, 0))
        t_ring, b_ring = [], []
        for s in range(segs + 1):
            a = 2 * math.pi * s / segs
            ca, sa = math.cos(a), math.sin(a)
            t_ring.append(self.v((cx + r1 * ca, y1, cz + r1 * sa), (tu + tr * ca, tv + tr * sa), (0, 1, 0)))
            b_ring.append(self.v((cx + r0 * ca, y0, cz + r0 * sa), (tu + tr * ca, tv + tr * sa), (0, -1, 0)))
        for s in range(segs):
            self.tri(ct, t_ring[s + 1], t_ring[s])
            self.tri(cb, b_ring[s], b_ring[s + 1])

    def export(self, filename, name, img, double_sided=False):
        nrm = recompute_normals(self.p, self.idx)
        for i, en in enumerate(self.n):
            if en is not None:
                nrm[i] = en
        write_glb(os.path.join(OUT_DIR, filename), name, self.p, nrm, self.uv, self.idx, img, double_sided=double_sided)


# ---------------- 512x512 Realistic fBm Procedural Textures ----------------
def tex_glider_512():
    S = 512
    f = fbm2d(S, 5, 8, seed=11)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    # Clean composite aircraft white with subtle satin micro-grain
    rgb[..., 0] = 0.91 + 0.04 * (f - 0.5)
    rgb[..., 1] = 0.93 + 0.04 * (f - 0.5)
    rgb[..., 2] = 0.95 + 0.04 * (f - 0.5)
    # Subtle panel seams
    for x in range(48, S, 64):
        rgb[:, x:x+2, :] *= 0.86
    for y in range(64, S, 64):
        rgb[y:y+1, :, :] *= 0.90
    # Crimson racing stripe band (v in [0.42, 0.56]) + dark navy pinstripe
    rgb[214:282, :, :] = [0.80, 0.14, 0.14]
    rgb[208:214, :, :] = [0.10, 0.22, 0.42]
    rgb[282:288, :, :] = [0.10, 0.22, 0.42]
    # Wingtip crimson accent (u in [0.86, 1.0])
    rgb[:, 440:, :] = [0.82, 0.15, 0.15]
    # Deep tinted glass canopy region (u in [0.0, 0.30], v in [0.0, 0.28])
    yy, xx = np.mgrid[0:144, 0:156].astype(np.float32)
    sheen = np.exp(-((yy / 144.0 - 0.32) ** 2) * 18.0) * 0.35
    rgb[0:144, 0:156, 0] = 0.10 + sheen * 0.7
    rgb[0:144, 0:156, 1] = 0.22 + sheen * 0.9
    rgb[0:144, 0:156, 2] = 0.38 + sheen * 1.1
    return arr_to_rgba(rgb)


def tex_valley_512():
    S = 512
    f1 = fbm2d(S, 6, 4, seed=21)
    f2 = fbm2d(S, 5, 16, seed=22)
    f3 = fbm2d(S, 4, 48, seed=23)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    # Lush alpine grass meadow with soft natural color variation (zero jagged contour lines)
    t = np.clip(0.55 * f1 + 0.30 * f2 + 0.15 * f3, 0.0, 1.0)
    rgb[..., 0] = 0.22 + 0.24 * t
    rgb[..., 1] = 0.38 + 0.28 * t
    rgb[..., 2] = 0.16 + 0.10 * t
    # Subtle warmer dry-grass patches
    dry = np.clip((f1 - 0.58) * 3.0, 0.0, 1.0)
    rgb[..., 0] = rgb[..., 0] * (1 - 0.35 * dry) + 0.56 * (0.35 * dry)
    rgb[..., 1] = rgb[..., 1] * (1 - 0.35 * dry) + 0.54 * (0.35 * dry)
    rgb[..., 2] = rgb[..., 2] * (1 - 0.35 * dry) + 0.26 * (0.35 * dry)
    # Crisp dark asphalt airstrip runway (u in [0.06, 0.23])
    x0, x1 = 30, 120
    asph = fbm2d(S, 5, 32, seed=24)
    # Soft gravel shoulder blend
    rgb[:, x0-5:x0, :] = 0.44 + 0.08 * asph[:, x0-5:x0, None]
    rgb[:, x1:x1+5, :] = 0.44 + 0.08 * asph[:, x1:x1+5, None]
    base_a = 0.18 + 0.06 * asph[:, x0:x1]
    rgb[:, x0:x1, 0] = base_a
    rgb[:, x0:x1, 1] = base_a * 1.02
    rgb[:, x0:x1, 2] = base_a * 1.08
    # White edge markings
    rgb[:, x0+3:x0+6, :] = 0.90
    rgb[:, x1-6:x1-3, :] = 0.90
    # Dashed centerline
    cx = (x0 + x1) // 2
    for y in range(20, S - 40, 48):
        rgb[y:y+24, cx-2:cx+2, :] = 0.92
    # Piano-key threshold markings at runway end
    for kx in range(x0 + 10, x1 - 10, 10):
        rgb[16:48, kx:kx+5, :] = 0.92
        rgb[S-48:S-16, kx:kx+5, :] = 0.92
    return arr_to_rgba(rgb)


def tex_boulder_512():
    S = 512
    f1 = fbm2d(S, 6, 4, seed=31)
    f2 = fbm2d(S, 5, 24, seed=32)
    cr = ridged2d(S, 5, 8, seed=33)
    # Fine granite mineral speckle
    speck = fbm2d(S, 3, 64, seed=34)
    base = 0.36 + 0.24 * f1 + 0.12 * (f2 - 0.5) + 0.10 * (speck - 0.5)
    # Darken fine crevices
    crack_mask = np.clip((cr - 0.72) * 3.5, 0.0, 0.65)
    base *= (1.0 - 0.55 * crack_mask)
    rgb = np.stack([base * 1.01, base * 1.00, base * 0.97], axis=-1)
    # Natural feathered moss patina driven by multi-octave fBm (NO flat green circles)
    moss_n = fbm2d(S, 6, 5, seed=35)
    moss = np.clip((moss_n - 0.56) * 4.5, 0.0, 1.0) * (0.55 + 0.45 * f2)
    rgb[..., 0] = rgb[..., 0] * (1 - moss) + (0.20 + 0.10 * f2) * moss
    rgb[..., 1] = rgb[..., 1] * (1 - moss) + (0.36 + 0.14 * f2) * moss
    rgb[..., 2] = rgb[..., 2] * (1 - moss) + (0.14 + 0.06 * f2) * moss
    return arr_to_rgba(rgb)


def tex_meadow_512():
    S = 512
    f1 = fbm2d(S, 6, 5, seed=41)
    f2 = fbm2d(S, 5, 20, seed=42)
    f3 = fbm2d(S, 4, 64, seed=43)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    # Lush lawn base with fine grass texture
    t = 0.5 * f1 + 0.3 * f2 + 0.2 * f3
    rgb[..., 0] = 0.18 + 0.20 * t
    rgb[..., 1] = 0.36 + 0.26 * t
    rgb[..., 2] = 0.12 + 0.08 * t
    # Soft natural loamy soil patches
    soil_n = fbm2d(S, 5, 6, seed=44)
    soil = np.clip((soil_n - 0.62) * 5.0, 0.0, 0.85)
    rgb[..., 0] = rgb[..., 0] * (1 - soil) + (0.34 + 0.10 * f3) * soil
    rgb[..., 1] = rgb[..., 1] * (1 - soil) + (0.25 + 0.08 * f3) * soil
    rgb[..., 2] = rgb[..., 2] * (1 - soil) + (0.15 + 0.05 * f3) * soil
    return arr_to_rgba(rgb)


def tex_blade_512():
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / float(S)
    # v=0 tip (bright sunlit yellow-green), v=1 root (rich deep emerald)
    vein = 0.5 + 0.5 * np.cos((xx - 0.5) * 28.0)
    midrib = np.exp(-((xx - 0.5) * 18.0) ** 2)
    f = fbm2d(S, 4, 16, seed=47)
    r = (0.48 * (1 - yy) + 0.14 * yy) + 0.05 * midrib + 0.04 * (f - 0.5)
    g = (0.78 * (1 - yy) + 0.36 * yy) + 0.07 * midrib + 0.03 * vein + 0.05 * (f - 0.5)
    b = (0.16 * (1 - yy) + 0.10 * yy) + 0.02 * midrib
    return arr_to_rgba(np.stack([r, g, b], axis=-1))


def tex_chassis_512():
    S = 512
    f = fbm2d(S, 5, 16, seed=51)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    # Region A (v in [0, 0.35], rows 0..180): Metallic rally terracotta / burnt orange SUV paint
    rgb[0:180, :, 0] = 0.80 + 0.05 * (f[0:180, :] - 0.5)
    rgb[0:180, :, 1] = 0.30 + 0.03 * (f[0:180, :] - 0.5)
    rgb[0:180, :, 2] = 0.10 + 0.02 * (f[0:180, :] - 0.5)
    # Subtle silver racing pinstripe along mid-body
    rgb[148:158, :, :] = [0.88, 0.89, 0.90]
    # Crisp door seam lines
    for x in (170, 340):
        rgb[0:180, x:x+2, :] *= 0.55
    # Region B (v in [0.35, 0.65], rows 180..332): Matte charcoal lower cladding / bumpers / fenders / grille
    c_base = 0.14 + 0.04 * (f[180:332, :] - 0.5)
    rgb[180:332, :, 0] = c_base
    rgb[180:332, :, 1] = c_base * 1.03
    rgb[180:332, :, 2] = c_base * 1.08
    # Subtle horizontal grille slats in left half of Region B
    for y in range(190, 324, 10):
        rgb[y:y+3, 0:256, :] *= 0.65
    # Region C (u in [0, 0.5], v in [0.65, 1.0], rows 332..512, cols 0..256): Dark tinted automotive glass
    yy, xx = np.mgrid[0:180, 0:256].astype(np.float32)
    diag = np.exp(-(((xx / 256.0) * 0.7 + (yy / 180.0) * 0.6 - 0.55) ** 2) * 14.0) * 0.24
    rgb[332:512, 0:256, 0] = 0.09 + diag * 0.8
    rgb[332:512, 0:256, 1] = 0.16 + diag * 0.95
    rgb[332:512, 0:256, 2] = 0.26 + diag * 1.15
    # Subtle black window frame border
    rgb[332:340, 0:256, :] = 0.08
    rgb[504:512, 0:256, :] = 0.08
    rgb[332:512, 0:8, :] = 0.08
    rgb[332:512, 248:256, :] = 0.08
    # Region D (u in [0.5, 0.75], v in [0.65, 1.0]): Warm bright LED headlights
    rgb[332:512, 256:384, 0] = 0.98
    rgb[332:512, 256:384, 1] = 0.94
    rgb[332:512, 256:384, 2] = 0.78
    # Region E (u in [0.75, 1.0], v in [0.65, 1.0]): Deep ruby LED taillights
    rgb[332:512, 384:512, 0] = 0.90
    rgb[332:512, 384:512, 1] = 0.10
    rgb[332:512, 384:512, 2] = 0.10
    return arr_to_rgba(rgb)


def tex_wheel_512():
    S = 512
    f = fbm2d(S, 5, 24, seed=61)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    # Left half (u in [0, 0.5], cols 0..256): Chunky off-road rubber tread
    base = 0.11 + 0.03 * (f[:, 0:256] - 0.5)
    rgb[:, 0:256, 0] = base
    rgb[:, 0:256, 1] = base
    rgb[:, 0:256, 2] = base * 1.06
    # Deep off-road chevron tread blocks along u (circumference)
    for y in range(0, S, 24):
        rgb[y:y+14, 16:120, :] = 0.18
        rgb[(y+12)%S:min(S, (y+12)%S+14), 136:240, :] = 0.18
    # Circumferential drainage grooves
    rgb[:, 122:134, :] = 0.06
    # Right half (u in [0.5, 1.0], cols 256..512): Brushed satin alloy rim & brake disc
    yy, xx = np.mgrid[0:S, 0:256].astype(np.float32)
    dx = (xx - 128.0) / 128.0
    dy = (yy - 256.0) / 256.0
    rad = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    # Brushed metallic silver alloy
    m = 0.68 + 0.06 * np.sin(rad * 40.0) + 0.04 * (f[:, 256:512] - 0.5)
    # Dark brake rotor cutouts between 5 spokes
    spoke = np.abs(np.cos(ang * 2.5))
    is_cutout = (rad > 0.25) & (rad < 0.78) & (spoke < 0.55)
    m = np.where(is_cutout, 0.16, m)
    # Center lug cap
    m = np.where(rad < 0.16, 0.22, m)
    rgb[:, 256:512, 0] = m * 0.96
    rgb[:, 256:512, 1] = m * 0.98
    rgb[:, 256:512, 2] = m * 1.03
    return arr_to_rgba(rgb)


def tex_road_512():
    S = 512
    f1 = fbm2d(S, 6, 12, seed=71)
    f2 = fbm2d(S, 4, 64, seed=72)
    # Realistic fine aggregate asphalt
    a = 0.22 + 0.06 * (f1 - 0.5) + 0.07 * (f2 - 0.5)
    rgb = np.stack([a, a * 1.01, a * 1.04], axis=-1)
    # Subtle darker tire wear tracks
    for yc in (165, 347):
        yy = np.arange(S, dtype=np.float32)[:, None]
        wear = np.exp(-((yy - yc) / 38.0) ** 2) * 0.045
        rgb -= wear[..., None]
    # Gravel/earth verges at v edges
    rgb[0:32, :, :] = np.stack([0.36 + 0.08*f2[0:32], 0.34 + 0.08*f2[0:32], 0.26 + 0.06*f2[0:32]], axis=-1)
    rgb[S-32:S, :, :] = np.stack([0.36 + 0.08*f2[S-32:S], 0.34 + 0.08*f2[S-32:S], 0.26 + 0.06*f2[S-32:S]], axis=-1)
    # Solid white shoulder lines with slight weathered grain
    paint_grain = 0.86 + 0.08 * f2
    rgb[44:58, :, :] = paint_grain[44:58, :, None]
    rgb[S-58:S-44, :, :] = paint_grain[S-58:S-44, :, None]
    # Dashed white center line
    for x in range(16, S, 128):
        rgb[S//2-6:S//2+6, x:x+68, :] = paint_grain[S//2-6:S//2+6, x:x+68, None]
    return arr_to_rgba(rgb)


def tex_bump_512():
    S = 512
    f = fbm2d(S, 5, 24, seed=76)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / float(S)
    # Wide, bold, smooth anti-aliased diagonal safety stripes (no skinny moire!)
    phase = (xx * 3.0 + yy * 3.0) % 1.0
    # Smooth step between yellow and charcoal
    s1 = np.clip((phase - 0.02) / 0.04, 0.0, 1.0)
    s2 = np.clip((0.52 - phase) / 0.04, 0.0, 1.0)
    is_yel = s1 * s2
    grime = 0.90 + 0.14 * (f - 0.5)
    r = (0.13 * (1 - is_yel) + 0.92 * is_yel) * grime
    g = (0.14 * (1 - is_yel) + 0.72 * is_yel) * grime
    b = (0.16 * (1 - is_yel) + 0.08 * is_yel) * grime
    return arr_to_rgba(np.stack([r, g, b], axis=-1))


def tex_granite_512():
    S = 512
    f1 = fbm2d(S, 6, 4, seed=81)
    f2 = fbm2d(S, 5, 16, seed=82)
    f3 = fbm2d(S, 4, 64, seed=83)
    cr = ridged2d(S, 5, 8, seed=84)
    # Realistic weathered cool granite / basalt mineral texture (ZERO green dots!)
    base = 0.34 + 0.20 * (f1 - 0.5) + 0.16 * (f2 - 0.5) + 0.18 * (f3 - 0.5)
    # Subtle quartz bright specks & biotite dark specks
    bright = np.clip((f3 - 0.68) * 3.2, 0.0, 0.25)
    dark = np.clip((0.32 - f3) * 3.2, 0.0, 0.22)
    val = base + bright - dark
    # Fine geological micro-cracks
    crack = np.clip((cr - 0.76) * 4.5, 0.0, 0.75)
    val *= (1.0 - 0.60 * crack)
    rgb = np.stack([val * 0.98, val * 0.99, val * 1.03], axis=-1)
    return arr_to_rgba(rgb)


def tex_crystal_cut_512():
    S = 512
    f1 = fbm2d(S, 6, 6, seed=86)
    f2 = fbm2d(S, 5, 24, seed=87)
    r1 = ridged2d(S, 5, 10, seed=88)
    r2 = ridged2d(S, 4, 32, seed=89)
    # Freshly fractured warm terracotta / ochre crystalline rock interior
    facet = 0.55 * r1 + 0.45 * r2
    glint = np.clip((r2 - 0.68) * 3.5, 0.0, 1.0)
    r = 0.74 + 0.18 * (f1 - 0.5) + 0.12 * (facet - 0.5) + 0.16 * glint
    g = 0.34 + 0.14 * (f1 - 0.5) + 0.10 * (facet - 0.5) + 0.18 * glint
    b = 0.14 + 0.08 * (f2 - 0.5) + 0.06 * (facet - 0.5) + 0.12 * glint
    return arr_to_rgba(np.stack([r, g, b], axis=-1))


def tex_steel_512():
    S = 512
    f = fbm2d(S, 5, 16, seed=91)
    # Anisotropic brushed steel lines
    row_noise = np.random.default_rng(92).normal(0.0, 0.035, (S, 1)).astype(np.float32)
    base = 0.56 + 0.08 * (f - 0.5) + row_noise
    rgb = np.stack([base * 0.96, base * 0.99, base * 1.05], axis=-1)
    # Equator industrial hazard band & dark bolted seam
    rgb[S//2-14:S//2+14, :, :] = [0.85, 0.68, 0.10]
    for x in range(0, S, 32):
        rgb[S//2-14:S//2+14, x:x+14, :] = [0.14, 0.16, 0.18]
    rgb[S//2-17:S//2-14, :, :] = 0.18
    rgb[S//2+14:S//2+17, :, :] = 0.18
    return arr_to_rgba(rgb)


def tex_slab_512():
    S = 512
    f1 = fbm2d(S, 6, 6, seed=95)
    f2 = fbm2d(S, 4, 48, seed=96)
    base = 0.44 + 0.09 * (f1 - 0.5) + 0.06 * (f2 - 0.5)
    rgb = np.stack([base * 0.97, base * 0.99, base * 1.03], axis=-1)
    # Architectural concrete expansion joints
    for k in (0, 256):
        rgb[k:k+3, :, :] *= 0.58
        rgb[:, k:k+3, :] *= 0.58
    return arr_to_rgba(rgb)


def tex_pedestal_512():
    S = 512
    f1 = fbm2d(S, 6, 5, seed=101)
    f2 = fbm2d(S, 5, 20, seed=102)
    v1 = ridged2d(S, 5, 6, seed=103)
    # Deep Nero Marquina / charcoal luxury marble with delicate white-gold mineral veins
    base = 0.14 + 0.07 * (f1 - 0.5) + 0.04 * (f2 - 0.5)
    vein = np.clip((v1 - 0.78) * 5.2, 0.0, 1.0) ** 1.4
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    rgb[..., 0] = base * 0.95 + vein * 0.62
    rgb[..., 1] = base * 0.98 + vein * 0.56
    rgb[..., 2] = base * 1.08 + vein * 0.44
    # Satin brushed brass/titanium rim collar band (v in [0.0, 0.16], rows 0..82)
    row_n = np.random.default_rng(104).normal(0.0, 0.025, (72, 1)).astype(np.float32)
    rgb[0:72, :, 0] = 0.76 + row_n
    rgb[0:72, :, 1] = 0.64 + row_n * 0.9
    rgb[0:72, :, 2] = 0.36 + row_n * 0.6
    rgb[72:82, :, :] = [0.22, 0.24, 0.28]
    return arr_to_rgba(rgb)


def tex_wax_512():
    S = 512
    f1 = fbm2d(S, 5, 4, seed=111)
    f2 = fbm2d(S, 4, 14, seed=112)
    # Warm sculpted coral-amber translucent resin/wax
    t = 0.65 * f1 + 0.35 * f2
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    rgb[..., 0] = 0.88 + 0.10 * (t - 0.5)
    rgb[..., 1] = 0.46 + 0.16 * (t - 0.5)
    rgb[..., 2] = 0.30 + 0.10 * (t - 0.5)
    return arr_to_rgba(rgb)


def tex_pool_tile_512():
    S = 512
    f = fbm2d(S, 4, 16, seed=121)
    tiles = 8
    ts = S // tiles
    rng = np.random.default_rng(122)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    for gy in range(tiles):
        for gx in range(tiles):
            y0, y1 = gy * ts, (gy + 1) * ts
            x0, x1 = gx * ts, (gx + 1) * ts
            dv = rng.uniform(-0.04, 0.04)
            # Crisp cerulean ceramic glaze
            rgb[y0:y1, x0:x1, 0] = 0.24 + dv + 0.03 * (f[y0:y1, x0:x1] - 0.5)
            rgb[y0:y1, x0:x1, 1] = 0.56 + dv + 0.03 * (f[y0:y1, x0:x1] - 0.5)
            rgb[y0:y1, x0:x1, 2] = 0.72 + dv + 0.03 * (f[y0:y1, x0:x1] - 0.5)
            # Clean grout lines
            rgb[y0:y0+3, x0:x1, :] = [0.76, 0.84, 0.90]
            rgb[y0:y1, x0:x0+3, :] = [0.76, 0.84, 0.90]
            # Subtle tile inner bevel shadow
            rgb[y1-2:y1, x0+3:x1, :] *= 0.82
            rgb[y0+3:y1, x1-2:x1, :] *= 0.82
    return arr_to_rgba(rgb)


def tex_wet_rock_512():
    S = 512
    f1 = fbm2d(S, 6, 4, seed=131)
    f2 = fbm2d(S, 5, 20, seed=132)
    cr = ridged2d(S, 5, 8, seed=133)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / float(S)
    # Natural wet canyon basalt/slate with subtle warped bedding & damp streaks
    strata = 0.5 + 0.5 * np.sin((yy * 4.5 + 1.35 * f1) * 2.0 * math.pi)
    damp = fbm2d(S, 5, 10, seed=134)
    f3 = fbm2d(S, 4, 48, seed=136)
    base = 0.20 + 0.055 * strata + 0.12 * (f1 - 0.5) + 0.09 * (f2 - 0.5) + 0.06 * (f3 - 0.5) - 0.05 * damp
    crack = np.clip((cr - 0.73) * 4.2, 0.0, 0.72)
    base *= (1.0 - 0.58 * crack)
    rgb = np.stack([base * 0.95, base * 0.99, base * 1.04], axis=-1)
    # Organic moss gradient concentrated on damp rock pockets (ZERO stripes or polka dots)
    moss_n = fbm2d(S, 6, 5, seed=135)
    moss = np.clip((moss_n * 0.80 + strata * 0.20 - 0.56) * 3.8, 0.0, 0.78)
    rgb[..., 0] = rgb[..., 0] * (1 - moss) + (0.16 + 0.08 * f2) * moss
    rgb[..., 1] = rgb[..., 1] * (1 - moss) + (0.30 + 0.12 * f2) * moss
    rgb[..., 2] = rgb[..., 2] * (1 - moss) + (0.14 + 0.05 * f2) * moss
    return arr_to_rgba(rgb)


def tex_lab_glass_512():
    S = 512
    f = fbm2d(S, 4, 24, seed=141)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    # Top half (v in [0.0, 0.48], rows 0..246): Clean frosted borosilicate glass
    rgb[0:246, :, 0] = 0.80 + 0.04 * (f[0:246, :] - 0.5)
    rgb[0:246, :, 1] = 0.88 + 0.04 * (f[0:246, :] - 0.5)
    rgb[0:246, :, 2] = 0.94 + 0.04 * (f[0:246, :] - 0.5)
    # Bottom-left (u in [0, 0.5], v in [0.52, 1.0]): Sleek brushed dark anodized aluminum lab stage
    row_n = np.random.default_rng(142).normal(0.0, 0.015, (266, 1)).astype(np.float32)
    rgb[246:512, 0:256, 0] = 0.24 + row_n
    rgb[246:512, 0:256, 1] = 0.27 + row_n
    rgb[246:512, 0:256, 2] = 0.32 + row_n
    # Bottom-right (u in [0.5, 1.0], v in [0.52, 1.0]): Clean graduated scientific scale backplate
    rgb[246:512, 256:512, 0] = 0.78 + 0.02 * (f[246:512, 256:512] - 0.5)
    rgb[246:512, 256:512, 1] = 0.83 + 0.02 * (f[246:512, 256:512] - 0.5)
    rgb[246:512, 256:512, 2] = 0.88 + 0.02 * (f[246:512, 256:512] - 0.5)
    # Crisp horizontal millimeter graduation ticks along left & right edges of scale plate
    for idx, y in enumerate(range(260, 504, 12)):
        tw = 34 if (idx % 5 == 0) else 18
        rgb[y:y+2, 266:266+tw, :] = [0.16, 0.26, 0.42]
        rgb[y:y+2, 502-tw:502, :] = [0.16, 0.26, 0.42]
    return arr_to_rgba(rgb)


# ---------------- Geometry Generators (Scenes 14-21) ----------------
def _wing(mb, z0, z1, c0, c1, x0, x1, y0, y1, t0, t1, uv):
    u0, v0, u1, v1 = uv
    def af(s):
        th = math.pi * s
        xc = 0.5 * (1.0 - math.cos(th))
        yt = 5.0 * (0.2969 * math.sqrt(max(0.0, xc)) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1015 * xc**4)
        return xc, yt
    rings = []
    segs = 20
    for si, (z, c, xo, yo, thk) in enumerate([(z0, c0, x0, y0, t0), (z1, c1, x1, y1, t1)]):
        ring = []
        for k in range(segs + 1):
            ang = 2 * math.pi * k / segs
            s = abs(math.cos(ang * 0.5))
            xc, yt = af(s)
            yp = yt * thk * (1.0 if k <= segs // 2 else -0.65)
            ring.append(mb.v((xo + (0.3 - xc) * c, yo + yp, z),
                             (u0 + (u1 - u0) * si, v0 + (v1 - v0) * (k / segs))))
        rings.append(ring)
    for k in range(segs):
        a, b = rings[0][k], rings[0][k + 1]
        c, d = rings[1][k + 1], rings[1][k]
        if z1 > z0:
            mb.quad(a, d, c, b)
        else:
            mb.quad(a, b, c, d)


def gen_glider():
    mb = MB()
    secs = [
        (-1.40, 0.04, 0.05, 0.01), (-0.95, 0.07, 0.09, 0.01), (-0.30, 0.12, 0.14, 0.0),
        (0.25, 0.16, 0.18, 0.0), (0.75, 0.15, 0.16, -0.01), (1.15, 0.09, 0.10, -0.02),
        (1.38, 0.02, 0.02, -0.025),
    ]
    mb.loft(secs, segs=24, uv=(0.0, 0.30, 1.0, 1.0), axis="x")
    csec = [(0.05, 0.08, 0.05, 0.14), (0.32, 0.13, 0.11, 0.17), (0.62, 0.11, 0.09, 0.15), (0.85, 0.04, 0.03, 0.10)]
    mb.loft(csec, segs=20, uv=(0.0, 0.0, 0.28, 0.26), axis="x")
    _wing(mb, 0.10, 2.05, 0.56, 0.26, 0.15, -0.05, 0.06, 0.16, 0.08, 0.04, (0.0, 0.35, 1.0, 0.85))
    _wing(mb, -0.10, -2.05, 0.56, 0.26, 0.15, -0.05, 0.06, 0.16, 0.08, 0.04, (0.0, 0.35, 1.0, 0.85))
    _wing(mb, 0.02, 0.58, 0.24, 0.14, -1.25, -1.32, 0.08, 0.08, 0.03, 0.02, (0.86, 0.35, 0.99, 0.85))
    _wing(mb, -0.02, -0.58, 0.24, 0.14, -1.25, -1.32, 0.08, 0.08, 0.03, 0.02, (0.86, 0.35, 0.99, 0.85))
    # Vertical fin
    mb.tapered_box(-1.38, -1.04, 0.05, 0.52, 0.025, 0.025, 0.015, 0.015,
                   x_top0=-1.44, x_top1=-1.24, uv_side=(0.86, 0.35, 0.99, 0.85))
    mb.export("glider_aircraft.glb", "GliderAircraft", tex_glider_512())


def gen_valley():
    mb = MB()
    def h(u, v):
        x = (u - 0.5) * 48.0
        z = (v - 0.5) * 40.0
        runway_mask = min(1.0, max(0.0, (u - 0.26) / 0.12))
        y = runway_mask * (0.75 * math.sin(x * 0.14) * math.cos(z * 0.13) + 0.35 * math.sin(x * 0.30 + z * 0.22))
        return (x, max(0.0, y), z)
    mb.surface(h, 40, 36)
    mb.export("valley_terrain.glb", "ValleyTerrain", tex_valley_512())


def gen_boulder():
    mb = MB()
    def d(nx, ny, nz):
        return 1.0 + 0.08 * math.sin(nx * 3.1 + ny * 2.4) + 0.06 * math.cos(nz * 3.6 - nx * 2.1) + 0.04 * math.sin((nx + ny + nz) * 5.2)
    mb.sphere(0, 0, 0, 0.40, segs=32, rings=22, deform=d)
    mb.export("meadow_boulder.glb", "MeadowBoulder", tex_boulder_512())


def gen_meadow_ground():
    mb = MB()
    s = 3.7
    mb.surface(lambda u, v: ((u - 0.5) * 2 * s, 0.0, (v - 0.5) * 2 * s), 8, 8)
    mb.export("meadow_ground.glb", "MeadowGround", tex_meadow_512())


def gen_grass_blade():
    mb = MB()
    segs = 5
    L, R = [], []
    for i in range(segs + 1):
        t = i / segs
        w = 0.072 * (1.0 - 0.82 * t)
        bend = 0.12 * t * t
        L.append(mb.v((-w, t, bend), (0.0, 1.0 - t)))
        R.append(mb.v((w, t, bend), (1.0, 1.0 - t)))
    for i in range(segs):
        mb.quad(L[i], R[i], R[i + 1], L[i + 1])
    mb.export("grass_blade.glb", "GrassBlade", tex_blade_512(), double_sided=True)


def gen_chassis():
    """Watertight, outward-CCW rugged off-road SUV (x:+forward, y:+up, z:left/right)."""
    mb = MB()
    UV_PAINT  = (0.02, 0.02, 0.98, 0.33)
    UV_CLAD   = (0.52, 0.37, 0.98, 0.63)
    UV_GRILLE = (0.02, 0.37, 0.48, 0.63)
    UV_GLASS  = (0.04, 0.67, 0.46, 0.96)
    UV_HEAD   = (0.52, 0.67, 0.73, 0.96)
    UV_TAIL   = (0.77, 0.67, 0.98, 0.96)

    # 1. Lower dark chassis skirt / rocker panel (sits cleanly between front & rear wheel arches)
    mb.tapered_box(-1.82, 1.84, -0.24, -0.04, 0.78, 0.78, 0.82, 0.82, uv_side=UV_CLAD)
    # 2. Main painted body tub (beltline)
    mb.tapered_box(-1.84, 1.86, -0.04, 0.28, 0.84, 0.84, 0.82, 0.80,
                   x_top0=-1.80, x_top1=1.80, uv_side=UV_PAINT, uv_front=UV_GRILLE, uv_back=UV_PAINT)
    # 3. Sculpted hood bulge (+X front)
    mb.tapered_box(0.68, 1.78, 0.26, 0.33, 0.68, 0.64, 0.60, 0.54,
                   x_top0=0.72, x_top1=1.70, uv_side=UV_PAINT)
    # 4. Cabin greenhouse (painted pillars/roof + sloped front windshield)
    mb.tapered_box(-1.56, 0.72, 0.27, 0.78, 0.76, 0.76, 0.66, 0.66,
                   x_top0=-1.46, x_top1=0.38, uv_side=UV_PAINT, uv_front=UV_GLASS, uv_back=UV_GLASS)
    # 5. Recessed/flush dark tinted side windows (left & right)
    for sz in (-1.0, 1.0):
        # Front side window
        mb.box(0.05, 0.53, sz * 0.73, 0.34, 0.16, 0.02, uv=UV_GLASS)
        # Rear side window
        mb.box(-0.78, 0.53, sz * 0.73, 0.40, 0.16, 0.02, uv=UV_GLASS)
        # Rear quarter window
        mb.box(-1.34, 0.53, sz * 0.73, 0.14, 0.15, 0.02, uv=UV_GLASS)
    # 6. Roof rack rails + crossbars
    for sz in (-0.54, 0.54):
        mb.box(-0.54, 0.82, sz, 0.82, 0.025, 0.03, uv=UV_CLAD)
    for rx in (-1.15, -0.55, 0.05):
        mb.box(rx, 0.82, 0.0, 0.03, 0.02, 0.54, uv=UV_CLAD)
    # 7. Front & rear heavy-duty steel bumpers
    mb.tapered_box(1.84, 2.00, -0.22, -0.02, 0.84, 0.78, 0.84, 0.78, uv_side=UV_CLAD)
    mb.tapered_box(-2.00, -1.84, -0.22, -0.02, 0.78, 0.84, 0.78, 0.84, uv_side=UV_CLAD)
    # 8. Front LED headlights & Rear LED taillights
    for sz in (-0.60, 0.60):
        mb.box(1.86, 0.14, sz, 0.03, 0.075, 0.13, uv=UV_HEAD)
        mb.box(-1.85, 0.14, sz, 0.03, 0.08, 0.12, uv=UV_TAIL)
    # 9. Four chunky dark wheel-arch fender flares
    for wx in (-1.30, 1.30):
        for sz in (-0.84, 0.84):
            mb.box(wx, 0.05, sz, 0.42, 0.06, 0.06, uv=UV_CLAD)
    # 10. Rear tailgate-mounted spare wheel pod
    mb.box(-1.94, 0.18, 0.0, 0.11, 0.28, 0.28, uv=UV_CLAD)
    mb.export("offroad_chassis.glb", "OffroadChassis", tex_chassis_512())


def gen_wheel():
    """Watertight, thick, outward-CCW 3D off-road tire + 5-spoke alloy rim (axle along Z)."""
    mb = MB()
    R = 0.34
    hw = 0.14
    seg = 36
    # Closed outer profile around Z axis: (radius, z) walking from -Z inner rim -> -Z sidewall -> tread -> +Z sidewall -> +Z inner rim
    prof = [
        (0.20, -hw * 0.78),
        (0.22, -hw),
        (0.305, -hw),
        (R, -hw * 0.82),
        (R,  hw * 0.82),
        (0.305,  hw),
        (0.22,  hw),
        (0.20,  hw * 0.78),
    ]
    rings = []
    for pi, (r, z) in enumerate(prof):
        ring = []
        v_coord = pi / (len(prof) - 1)
        for s in range(seg + 1):
            a = 2.0 * math.pi * s / seg
            # u in [0, 0.5] maps to rubber tread texture
            ring.append(mb.v((r * math.cos(a), r * math.sin(a), z), (0.02 + 0.42 * s / seg, v_coord)))
        rings.append(ring)
    # Emit quads with VERIFIED outward normal!
    for pi in range(len(prof) - 1):
        r0, z0 = prof[pi]; r1, z1 = prof[pi + 1]
        # Outward radial/axial hint from profile tangent (dr, dz) -> outward normal is (dz, -dr) in (r, z) plane
        dr, dz = r1 - r0, z1 - z0
        nr_hint, nz_hint = dz, -dr
        for s in range(seg):
            a_mid = 2.0 * math.pi * (s + 0.5) / seg
            ref = (nr_hint * math.cos(a_mid), nr_hint * math.sin(a_mid), nz_hint)
            i0, i1 = rings[pi][s], rings[pi][s + 1]
            i2, i3 = rings[pi + 1][s + 1], rings[pi + 1][s]
            p0, p1, p2 = mb.p[i0], mb.p[i1], mb.p[i2]
            e1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
            e2 = (p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2])
            nx = e1[1]*e2[2] - e1[2]*e2[1]
            ny = e1[2]*e2[0] - e1[0]*e2[2]
            nz = e1[0]*e2[1] - e1[1]*e2[0]
            if nx*ref[0] + ny*ref[1] + nz*ref[2] >= 0.0:
                mb.quad(i0, i1, i2, i3)
            else:
                mb.quad(i0, i3, i2, i1)

    # Recessed metallic alloy hub discs on BOTH sides (u in [0.5, 1.0])
    for z, sgn in ((hw * 0.78, 1.0), (-hw * 0.78, -1.0)):
        ci = mb.v((0.0, 0.0, z), (0.75, 0.50), (0.0, 0.0, sgn))
        ids = []
        for s in range(seg + 1):
            a = 2.0 * math.pi * s / seg
            ids.append(mb.v((0.205 * math.cos(a), 0.205 * math.sin(a), z),
                            (0.75 + 0.23 * math.cos(a), 0.50 + 0.46 * math.sin(a)),
                            (0.0, 0.0, sgn)))
        for s in range(seg):
            if sgn > 0:
                mb.tri(ci, ids[s], ids[s + 1])
            else:
                mb.tri(ci, ids[s + 1], ids[s])
    mb.export("offroad_wheel.glb", "OffroadWheel", tex_wheel_512())


def gen_road():
    mb = MB()
    mb.surface(lambda u, v: (u, 0.0, (v - 0.5) * 6.0), 4, 4)
    mb.export("road_speedbump.glb", "RoadSpeedBump", tex_road_512(), double_sided=True)
    mb = MB()
    mb.surface(lambda u, v: (u, 0.0, (v - 0.5) * 6.0), 1, 1)
    mb.export("speedbump_stripes.glb", "SpeedBumpStripes", tex_bump_512(), double_sided=True)


def gen_fracture_assets():
    mb = MB()
    mb.box(0, 0, 0, 0.5, 0.5, 0.5)
    mb.export("fracture_outer_stone.glb", "FractureOuterStone", tex_granite_512())
    mb = MB()
    mb.box(0, 0, 0, 0.5, 0.5, 0.5)
    mb.export("fracture_inner_cut.glb", "FractureInnerCut", tex_crystal_cut_512())
    mb = MB()
    mb.sphere(0, 0, 0, 1.0, 32, 20)
    for k in range(10):
        a = k * 2 * math.pi / 10
        mb.sphere(1.0 * math.cos(a), 0.0, 1.0 * math.sin(a), 0.065, 8, 6, uv=(0.0, 0.0, 0.2, 0.1))
    mb.export("steel_impactor.glb", "SteelImpactor", tex_steel_512())
    mb = MB()
    mb.box(0, -0.15, 0, 7.0, 0.15, 5.0, uv=(0, 0, 6, 4))
    mb.export("fracture_ground.glb", "FractureGround", tex_slab_512())


def gen_showreel_assets():
    # Museum-grade dark veined marble pedestal with satin brass rim & planar top-cap marble UVs
    mb = MB()
    mb.cylinder_y(0, 0, -1.42, -1.22, 1.24, 1.18, 48, uv=(0.0, 0.18, 1.0, 1.0), top_uv=(0.50, 0.58, 0.38))
    mb.cylinder_y(0, 0, -1.22, -1.16, 1.28, 1.28, 48, uv=(0.0, 0.0, 1.0, 0.14), top_uv=(0.50, 0.58, 0.38))
    mb.export("exhibit_pedestal.glb", "ExhibitPedestal", tex_pedestal_512())

    mb = MB()
    mb.sphere(0, 0, 0, 1.0)
    mb.export("viscous_wax.glb", "ViscousWax", tex_wax_512())

    # Ceramic mosaic tiled wave tank
    mb = MB()
    t = 0.08
    mb.box(1.5, -t * 0.5, 0.75, 1.5 + t, t * 0.5, 0.75 + t, uv=(0, 0, 3, 1.5))
    mb.box(1.5, 0.9, -t * 0.5, 1.5 + t, 0.9, t * 0.5, uv=(0, 0, 3, 1.8))
    mb.box(-t * 0.5, 0.9, 0.75, t * 0.5, 0.9, 0.75, uv=(0, 0, 1.5, 1.8))
    mb.box(3.0 + t * 0.5, 0.9, 0.75, t * 0.5, 0.9, 0.75, uv=(0, 0, 1.5, 1.8))
    mb.box(1.5, 0.12, 1.5 + t * 0.5, 1.5 + t, 0.12, t * 0.5, uv=(0, 0, 3, 0.25))
    mb.export("wave_tank.glb", "WaveTank", tex_pool_tile_512())

    mb = MB()
    mb.box(0, 0, 0, 0.5, 0.5, 0.5)
    mb.export("cliff_terrace.glb", "CliffTerrace", tex_wet_rock_512())

    # Sleek anodized lab stage + graduated glass scale backplate
    mb = MB()
    mb.box(0.0, -0.105, 0.0, 1.05, 0.09, 0.56, uv=(0.02, 0.54, 0.48, 0.98))   # dark anodized aluminum base
    mb.box(0.0, 0.36, -0.58, 0.92, 0.36, 0.03, uv=(0.52, 0.52, 0.98, 0.98))  # graduated back scale plate
    for sx in (-0.88, 0.88):
        mb.box(sx, -0.21, 0.0, 0.09, 0.03, 0.44, uv=(0.02, 0.54, 0.48, 0.98))
    mb.export("lab_dish.glb", "LabDish", tex_lab_glass_512())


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
