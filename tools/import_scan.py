"""Import a phone room scan (textured OBJ, y-up, meters) into assets/<room>/.

  .venv/bin/python -I tools/import_scan.py <extracted_scan_dir> assets/yash_room

Aligns the dominant wall direction to the axes, centers the room interior on the origin, puts
the floor at z=0 (MuJoCo z-up), crops stray geometry outside the walls, splits the ceiling off
(so top-down views can hide it), dedupes (v, vt) pairs, and writes:
  scan.npz            per (texture page, part) arrays: verts float32 (n,3), uv float32 (n,2),
                      faces uint32 (m,3)
  tex_<page>.jpg      textures downsized to TEX_SIZE
  frame.json          the transform used, so it's reproducible
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TEX_SIZE = 2048
# Found by inspecting the Quietbit scan of our room (wall-normal histogram + plan slices):
YAW_DEG = 25.75                      # rotate scan xz by this to make the walls axis-aligned
INTERIOR = dict(a0=(-1.28, 2.96), a1=(-1.55, 2.60))  # aligned interior wall planes (m)
CROP_MARGIN = 0.12                   # keep this much beyond the interior planes (wall surfaces)
# Ceiling split (MuJoCo z, m). The main ceiling is at 2.87 with beams along y bottoming out at
# 2.53; the entry/closet run and the window head have a dropped ceiling at 2.40. Every face whose
# centroid is above CEILING_Z is ceiling (beam sides and the top band of the walls included, so
# top-down views show no beam edges), and in the two dropped strips everything above SOFFIT_Z
# (the closet top-shelf contents stop at ~2.36).
CEILING_Z = 2.47
SOFFIT_Z = 2.37
SOFFIT_Y = (-1.36, 1.84)             # dropped ceiling where mj y < [0] (entry) or y > [1] (window)


def parse_obj(path):
    v, vt, faces, mats = [], [], [], []
    cur = 0
    names = {}
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                v.append(line.split()[1:4])
            elif line.startswith("vt "):
                vt.append(line.split()[1:3])
            elif line.startswith("usemtl"):
                name = line.split()[1]
                cur = names.setdefault(name, len(names))
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx = [t.split("/") for t in toks]
                for k in range(1, len(idx) - 1):  # fan-triangulate
                    tri = [idx[0], idx[k], idx[k + 1]]
                    faces.append([int(t[0]) - 1 for t in tri] + [int(t[1]) - 1 for t in tri])
                    mats.append(cur)
    inv = {i: n for n, i in names.items()}
    return (np.array(v, float), np.array(vt, float), np.array(faces, np.int64), np.array(mats),
            [inv[i] for i in range(len(inv))])


def main(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    V, VT, F, M, matnames = parse_obj(src / "scan.obj")

    # scan (x, y-up, z) -> aligned (a0, y, a1): rotation about +y; then -> MuJoCo (a0, -a1, y)
    t = np.radians(YAW_DEG)
    a0 = np.cos(t) * V[:, 0] + np.sin(t) * V[:, 2]
    a1 = -np.sin(t) * V[:, 0] + np.cos(t) * V[:, 2]
    c0, c1 = np.mean(INTERIOR["a0"]), np.mean(INTERIOR["a1"])

    # floor height: densest height among upward-facing faces near the bottom
    tri = V[F[:, :3]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    up = (n[:, 1] > 0.9) & (tri[:, :, 1].mean(1) < 0.5)
    h, e = np.histogram(tri[up, :, 1].mean(1), bins=np.arange(-0.2, 0.5, 0.01), weights=area[up])
    floor = (e[np.argmax(h)] + e[np.argmax(h) + 1]) / 2

    P = np.column_stack([a0 - c0, -(a1 - c1), V[:, 1] - floor]).astype(np.float32)
    hx = (INTERIOR["a0"][1] - INTERIOR["a0"][0]) / 2 + CROP_MARGIN
    hy = (INTERIOR["a1"][1] - INTERIOR["a1"][0]) / 2 + CROP_MARGIN
    inside = (np.abs(P[:, 0]) < hx) & (np.abs(P[:, 1]) < hy) & (P[:, 2] > -0.05)
    keep = inside[F[:, :3]].all(1)

    # ceiling: see CEILING_Z / SOFFIT_Z
    cen = P[F[:, :3]].mean(1)
    zc, yc = cen[:, 2], cen[:, 1]
    ceil_z = np.percentile(P[inside, 2], 99.5)
    soffit = (yc < SOFFIT_Y[0]) | (yc > SOFFIT_Y[1])
    ceiling = (zc > CEILING_Z) | (soffit & (zc > SOFFIT_Z))

    out = {}
    for page, name in enumerate(matnames):
        for part, sel in (("room", keep & ~ceiling & (M == page)), ("ceiling", keep & ceiling & (M == page))):
            f = F[sel]
            if not len(f):
                continue
            pairs = np.stack([f[:, :3].ravel(), f[:, 3:].ravel()], 1)
            uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
            out[f"{part}_{page}_verts"] = P[uniq[:, 0]]
            out[f"{part}_{page}_uv"] = VT[uniq[:, 1]].astype(np.float32)
            out[f"{part}_{page}_faces"] = inv.reshape(-1, 3).astype(np.uint32)
            print(f"{part:8s} page {page}: {len(uniq):7d} verts {len(f):7d} faces")
    np.savez_compressed(dst / "scan.npz", **out)

    for page, name in enumerate(matnames):
        mtl = (src / "scan.mtl").read_text().split(f"newmtl {name}")[1]
        tex = next(l.split()[1] for l in mtl.splitlines() if l.strip().startswith("map_Kd"))
        Image.open(src / tex).convert("RGB").resize((TEX_SIZE, TEX_SIZE), Image.LANCZOS).save(
            dst / f"tex_{page}.jpg", quality=90)

    meta = dict(source="Quietbit Scan OBJ (meters, y-up)", yaw_deg=YAW_DEG, interior_aligned=INTERIOR,
                center_aligned=[c0, c1], floor_y=round(float(floor), 4), ceiling_z=round(float(ceil_z), 3),
                ceiling_split=dict(above_z=CEILING_Z, soffit_z=SOFFIT_Z, soffit_y=SOFFIT_Y),
                interior_mj=dict(x=[-(hx - CROP_MARGIN), hx - CROP_MARGIN], y=[-(hy - CROP_MARGIN), hy - CROP_MARGIN]),
                mapping="mj = (a0 - c0, -(a1 - c1), y - floor_y), a = R_y(yaw) applied to scan xz")
    (dst / "frame.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
