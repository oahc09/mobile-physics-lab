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
