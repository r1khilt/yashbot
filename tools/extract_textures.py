#!/usr/bin/env python3
"""Rectified photo textures of our dorm room, cut from the phone walkthrough video.

    .venv/bin/python -I tools/extract_textures.py [--video ~/Downloads/IMG_2639.mov] [--only a,b] [--sheet PATH]

Run it with -I: it reads an untrusted download. Writes assets/yash_room_photos/*.jpg + manifest.json and a
contact sheet (default /tmp/photos_sheet.png). Needs numpy, Pillow and ffmpeg; nothing else.

Pipeline, per texture (everything is in the TEXTURES table below):
  frame     video frame index n (60000/1001 fps, t = n / fps), picked as the sharpest frame near the moment
            (Laplacian variance) and never one with a person in it -- excluded: 7.6-10.1 s and 42-43 s (the
            filmer in the mirror), 22.4-23.8 s (roommate's face), 44.3-44.7 s (a hand), 47.6-49.5 s (roommate
            at the window desk). Crops were checked for people and personal photos (none used).
  decode    the clip is HLG / BT.2020 10-bit: ffmpeg -> rgb48 with the BT.2020 matrix, then here: HLG inverse
            OETF, OOTF (gamma 1.2), BT.2020 -> BT.709 primaries; HLG reference white (75%) -> 1.0
  color     white balance + exposure from a neutral reference patch *in the same frame* (white paint,
            shelving, wall), mapped to a fixed albedo, so every texture gets the same correction rule even
            though the room's light mix changes from corner to corner (warm ceiling light, cool floor lamp)
  geometry  a 4-point homography from image corners (line-fitted edges) to the surface's metric rectangle, or,
            for surfaces never fully in frame, the phone's camera model (iPhone 13 Pro Max main lens, f ~ FOCAL
            px at 1920x1080) from one edge of known width plus the side directions (edge_H) or the two sides
            only (sides_H). The door is mosaicked from five frames, the right closet from three (frame-to-frame
            homographies from NCC tie points + RANSAC). Physical scale comes from known sizes (door leaf, dresser,
            fridge/microwave, 12x18 in poster, scan measurements); estimates are noted per plane.
  tiling    tileable textures: low-frequency lighting divided out, then image-quilting min-error seams so they
            wrap seamlessly
  colors    COLORS: flat colours for the parametric parts, sampled the same way (see the table)

Output: assets/yash_room_photos/<name>.jpg (q 88, <= 1024 px) and manifest.json {"textures": {name: {file,
size_m [w, h], what, where, tileable, source}}, "colors": {name: "#RRGGBB"}}.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "yash_room_photos"
VIDEO = Path.home() / "Downloads" / "IMG_2639.mov"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
FPS = 60000 / 1001
W, H = 1920, 1080
FOCAL = 1650.0          # px; refined from vanishing points of rectangles (see estimate_focal)
MAX_PX = 1024
JPG_Q = 88


# ---------------------------------------------------------------------------- decode
def decode(video, n):
    """Frame n as display-linear BT.709 float32 (H, W, 3); HLG reference white = 1.0."""
    t = max(0.0, (n - 0.3) / FPS)               # -ss to just before frame n's timestamp -> first frame out is n
    cmd = [FFMPEG, "-v", "error", "-ss", f"{t:.5f}", "-i", str(video), "-frames:v", "1",
           "-vf", "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc,format=rgb48le", "-f", "rawvideo", "-"]
    e = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, "<u2")
    e = e.reshape(H, W, 3).astype(np.float32) / 65535.0
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    L = np.where(e <= 0.5, e * e / 3.0, (np.exp((e - c) / a) + b) / 12.0)          # HLG inverse OETF
    Y = (L * np.array([0.2627, 0.6780, 0.0593], np.float32)).sum(-1, keepdims=True)
    Fd = L * np.power(np.maximum(Y, 1e-6), 0.2)                                     # OOTF, gamma 1.2
    m = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]],
                 np.float32)                                                         # BT.2020 -> BT.709
    ref = ((np.exp((0.75 - c) / a) + b) / 12.0) ** 1.2
    rgb = (Fd @ m.T) / ref
    # BT.2020 colours outside BT.709 (the lime door, the blue bin): pull toward grey at constant luminance
    # just enough to clear the gamut, instead of clipping a channel to zero
    Y709 = (rgb * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1, keepdims=True)
    lo = rgb.min(-1, keepdims=True)
    t = np.where(lo < 0, Y709 / np.maximum(Y709 - lo, 1e-6), 1.0)
    return np.maximum(Y709 + (rgb - Y709) * np.clip(t, 0, 1), 0.0)


class Frames:
    def __init__(self, video, cache=None):
        self.video, self.cache, self.mem = video, cache, {}

    def __call__(self, n):
        if n not in self.mem:
            p = self.cache / f"{n}.npy" if self.cache else None
            if p is not None and p.exists():
                self.mem[n] = np.load(p).astype(np.float32)
            else:
                self.mem[n] = decode(self.video, n)
                if p is not None:
                    np.save(p, self.mem[n].astype(np.float16))
        return self.mem[n]


# ---------------------------------------------------------------------------- color
def srgb(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def rolloff(x, knee=0.80):
    """Identity below the knee, then compress highlights smoothly toward 1.0 (no hard clipping)."""
    y = x - knee
    return np.where(x <= knee, x, knee + (1 - knee) * y / (y + (1 - knee)))


ROOM_WB = (1.31, 0.73)   # r/g, b/g of white paint under the room's ceiling light (median over many frames)


def gains(img, box, albedo, wb=None):
    """Per-channel gains that turn the median of a neutral patch into gray `albedo` (WB + exposure).
    wb=(r/g, b/g): use that white balance instead and take only the exposure from the patch -- for patches
    tinted by coloured bounce light (the jamb next to the lime door)."""
    x0, y0, x1, y1 = box
    m = np.median(img[y0:y1, x0:x1].reshape(-1, 3), 0)
    if wb is None:
        return albedo / np.maximum(m, 1e-4)
    w = 1.0 / np.array([wb[0], 1.0, wb[1]])
    return w * albedo / max(float((m * w).mean()), 1e-4)


def to_u8(lin):
    return (srgb(rolloff(lin)) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------- geometry
def homography(src, dst):
    """3x3 H with dst ~ H @ src (DLT, 4+ points)."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    h = np.linalg.svd(np.asarray(A, float))[2][-1]
    return (h / h[-1]).reshape(3, 3)


def sample(img, x, y):
    """Bilinear sample img (h, w, c) at float coords; outside -> nan."""
    h, w = img.shape[:2]
    ok = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    out = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
           + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    out[~ok] = np.nan
    return out


def warp(img, H_uv2img, size_m, px, ss=2):
    """Render the metric rectangle [0, w] x [0, h] (m, v down) at px = (cols, rows), supersampled."""
    cols, rows = px
    u = (np.arange(cols * ss) + 0.5) / (cols * ss) * size_m[0]
    v = (np.arange(rows * ss) + 0.5) / (rows * ss) * size_m[1]
    U, V = np.meshgrid(u, v)
    p = np.stack([U, V, np.ones_like(U)], -1) @ np.asarray(H_uv2img).T
    out = sample(img, p[..., 0] / p[..., 2], p[..., 1] / p[..., 2])
    return out.reshape(rows, ss, cols, ss, -1).mean((1, 3))


def quad_H(quad, size_m):
    """Image quad (TL, TR, BR, BL) -> H mapping metric (u, v) onto the image."""
    w, h = size_m
    return homography([(0, 0), (w, 0), (w, h), (0, h)], quad)


def _K(f=None):
    f = f or FOCAL
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def _line(p, q):
    return np.cross([*p, 1.0], [*q, 1.0])


def edge_H(c0, c1, side0, side1, width, f=None, flip=False):
    """Camera-model rectification of a rectangle of known `width` from one visible edge (corners c0 -> c1,
    which are u = 0 .. width) and its two side edges (each a pair of image points; they only give the
    vanishing direction of the sides). Returns H mapping (u, v) -> image, v measured from the c0-c1 edge
    along the sides toward side0's far point (flip=True reverses)."""
    K = _K(f)
    Ki = np.linalg.inv(K)
    dv = Ki @ np.cross(_line(*side0), _line(*side1))           # side direction (vanishing point)
    dv /= np.linalg.norm(dv)
    dh = np.cross(K.T @ _line(c0, c1), dv)                      # edge direction: in the edge's plane, _|_ dv
    dh /= np.linalg.norm(dh)
    N = np.cross(dh, dv)

    def on_plane(p):                                            # back-project an image point onto N.X = +-1
        r = Ki @ [*p, 1.0]
        return r / abs(np.dot(N, r)), np.sign(np.dot(N, r))

    (X0, s0), (X1, s1) = on_plane(c0), on_plane(c1)
    far = max(side0, key=lambda q: np.hypot(q[0] - c0[0], q[1] - c0[1]))
    Xf, sf = on_plane(far)
    if not (s0 == s1 == sf):
        raise ValueError("edge_H: inconsistent lines (near-frontal view?) -- use a quad instead")
    if np.dot(X1 - X0, dh) < 0:
        dh = -dh
    if (np.dot(Xf - X0, dv) < 0) != flip:
        dv = -dv
    s = width / abs(np.dot(X1 - X0, dh))
    return K @ np.column_stack([dh, dv, s * X0])


def sides_H(side0, side1, width, anchor, anchor_v, f=None):
    """Rectification from the two side edges only (a door seen mid-height: no horizontal edge in view).
    The sides fix the vertical vanishing direction and the scale (`width` apart); the missing yaw is taken
    as zero (horizontal lines of the surface parallel to the image plane -- fine for near-frontal views).
    v (downward) is pinned by an image point `anchor` known to lie at v = anchor_v (e.g. the knob)."""
    K = _K(f)
    Ki = np.linalg.inv(K)
    dv = Ki @ np.cross(_line(*side0), _line(*side1))
    dv /= np.linalg.norm(dv)
    dh = np.cross(dv, [0.0, 0.0, 1.0])
    dh /= np.linalg.norm(dh)
    N = np.cross(dh, dv)
    r = Ki @ [*np.mean(side0, 0), 1.0]
    X0 = r / np.dot(N, r)                                        # a point on side 0, plane N.X = 1
    n1 = K.T @ _line(*side1)                                     # back-projection plane of side 1
    X1 = np.linalg.solve(np.array([n1, N, dv]), [0.0, 1.0, np.dot(dv, X0)])
    if np.dot(X1 - X0, dh) < 0:
        dh = -dh
    s = width / np.linalg.norm(X1 - X0)
    Hm = K @ np.column_stack([dh, dv, s * X0])
    if (Hm @ [0, 1, 1])[1] / (Hm @ [0, 1, 1])[2] < (Hm @ [0, 0, 1])[1] / (Hm @ [0, 0, 1])[2]:
        Hm = Hm @ np.diag([1.0, -1.0, 1.0])                      # v down the image
    q = np.linalg.solve(Hm, [*anchor, 1.0])
    return Hm @ np.array([[1, 0, 0], [0, 1, q[1] / q[2] - anchor_v], [0, 0, 1.0]])


def estimate_focal(rects):
    """f from rectangles seen in perspective: their two edge directions are orthogonal, so the two vanishing
    points satisfy (v1 - c).(v2 - c) = -f^2. rects: list of (TL, TR, BR, BL) image corners."""
    c = np.array([W / 2, H / 2])
    out = []
    for tl, tr, br, bl in rects:
        v1 = np.cross(_line(tl, tr), _line(bl, br))
        v2 = np.cross(_line(tl, bl), _line(tr, br))
        f2 = -np.dot(v1[:2] / v1[2] - c, v2[:2] / v2[2] - c)
        out.append(np.sqrt(f2) if f2 > 0 else np.nan)
    return out


# ---------------------------------------------------------------------------- tiling
def blur(img, r):
    """Box blur, 3 passes (~gaussian), radius r px, edge-clamped; works on (h, w, c)."""
    out = img.astype(np.float64)
    for axis in (0, 1):
        for _ in range(3):
            pad = [(0, 0)] * out.ndim
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
            n = out.shape[axis]
            out = (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis) - np.take(c, np.arange(n), axis)) / (2 * r + 1)
    return out.astype(np.float32)


def flatten(img, r):
    """Divide out low-frequency lighting (keeps the mean color)."""
    low = blur(img, r)
    return img / np.maximum(low, 1e-4) * img.reshape(-1, img.shape[-1]).mean(0)


def delight(img, r, tol=0.12):
    """Uniformly painted surface: divide out baked lighting (hotspots, falloff, seams between source frames).
    The low-frequency luminance is estimated from paint-coloured pixels only (chromaticity within `tol` of
    the median), so hardware such as a knob or a closer neither feeds the estimate nor gets a halo."""
    Y = img.mean(-1, keepdims=True)
    chroma = img / np.maximum(Y, 1e-4)
    ref = np.median(chroma.reshape(-1, 3), 0)
    m = (np.abs(chroma - ref).max(-1, keepdims=True) < tol).astype(np.float32)
    low = blur(Y * m, r) / np.maximum(blur(m, r), 1e-3)
    return img * (np.median(Y[m[..., 0] > 0]) / np.maximum(low, 1e-4))


def repaint(img, boxes, origin, size, tol=0.12, fe=0.06):
    """Inside the boxes (texture metres, feathered by fe): plain paint colour times the fine luminance grain --
    for a specular hotspot of the ceiling light baked into a painted surface (no features there)."""
    h, w = img.shape[:2]
    Y = img.mean(-1, keepdims=True)
    chroma = img / np.maximum(Y, 1e-4)
    ref = np.median(chroma.reshape(-1, 3), 0)
    paint = np.median(img[(np.abs(chroma - ref).max(-1) < tol)], 0)
    grain = np.clip(Y / np.maximum(blur(Y, 4), 1e-4), 0.85, 1.15)
    U = (np.arange(w) + 0.5) / w * size[0] + origin[0]
    V = (np.arange(h) + 0.5) / h * size[1] + origin[1]
    a = np.zeros((h, w, 1), np.float32)
    for u0, v0, u1, v1 in boxes:
        au = np.clip(np.minimum(U - u0, u1 - U) / fe + 0.5, 0, 1)
        av = np.clip(np.minimum(V - v0, v1 - V) / fe + 0.5, 0, 1)
        a = np.maximum(a, (av[:, None] * au[None, :])[..., None])
    return img * (1 - a) + paint * grain * a


def _min_cut(err):
    """err (n_along, ov): cheapest top-to-bottom path through the overlap (image-quilting seam).
    Returns, for each row, the column where the seam switches from strip A (left) to strip B (right)."""
    n, ov = err.shape
    cost = err.copy()
    back = np.zeros((n, ov), int)
    for i in range(1, n):
        prev = np.stack([np.r_[np.inf, cost[i - 1, :-1]], cost[i - 1], np.r_[cost[i - 1, 1:], np.inf]])
        k = prev.argmin(0)
        back[i] = np.arange(ov) + k - 1
        cost[i] += prev[k, np.arange(ov)]
    path = np.zeros(n, int)
    path[-1] = cost[-1].argmin()
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def make_tileable(img, ov):
    """Wrap-around seams by image quilting: the last `ov` px of each axis overlap the first `ov`; inside the
    overlap a minimum-error cut picks which copy to show (2 px feather), then the overlap is folded away.
    The result tiles seamlessly and is `ov` px smaller per axis."""
    for axis in (1, 0):
        x = np.moveaxis(img, axis, 1)                       # (n_along, n_across, c), seam runs along axis 0
        n = x.shape[1]
        A, B = x[:, n - ov:], x[:, :ov]                     # end strip, start strip (B continues A)
        path = _min_cut(((A - B) ** 2).sum(-1))
        cols = np.arange(ov)[None, :]
        w = np.clip((cols - path[:, None]) / 2.0 + 0.5, 0, 1)[..., None]   # 0 -> A, 1 -> B
        seam = A * (1 - w) + B * w
        x = np.concatenate([seam, x[:, ov:n - ov]], 1)     # seam strip first: its right side continues B
        img = np.moveaxis(x, 1, axis)
    return img


# ---------------------------------------------------------------------------- the table
# PLANES: a surface seen in one frame -> H mapping plane metres (u right, v down) onto that frame.
#   quad:  4 image corners (TL, TR, BR, BL) of a rectangle of size `rect` (m)
#   edge:  camera-model rectification from one edge (c0 -> c1 at u = 0 .. width) and the side edges
#   ref:   neutral patch in that frame (x0, y0, x1, y1) and the albedo it is mapped to
#   off:   (du, dv) added to plane coordinates so several frames can share one surface coordinate system
PLANES = {
    # bunk (+x) wall, frame-left = +y. Origin: top-left corner of the Artemis II poster (12x18 in -> the
    # edge width 0.30 m reproduces its 0.445 m height). Poster sits at y 0.06..0.36, z 1.96..2.40 (scan).
    "bunk_wall": dict(frame=3212, edge=((1457.1, 203.2), (1771.9, 144.3), ((1458, 215), (1492, 590)),
                                        ((1773, 151), (1816, 585)), 0.30),
                      ref=((500, 270, 800, 340), 0.80)),
    # loft desk (-x wall), seen from the room at t = 64.1 s. Plane of the monitor faces; origin = top-left of the
    # left monitor (0.68 x 0.375 m with bezels; the scan puts it at y -0.40..0.30, top z 1.30), u -> +y.
    "monitors": dict(frame=3844, quad=[(168.8, 175.8), (708.0, 163.2), (720.5, 450.5), (163.3, 489.5)],
                     rect=(0.68, 0.375), ref=((750, 225, 960, 420), 0.75)),
    # the MacBook Pro 16 lid (0.356 x 0.24 m), same frame
    "laptop": dict(frame=3844, quad=[(344, 512), (706, 482), (740, 706), (365, 752)], rect=(0.356, 0.24),
                   ref=((750, 225, 960, 420), 0.75)),
    # right (+x) closet run, clothes front (faces +y). u = 2.05 - x (0 at the bunk-wall end of the rod,
    # 1.32 at the end panel by the door), v = 1.81 - z (0 at the front edge of the shelf over the rod).
    # 2419 sees the whole run from below the shelf; 2392 / 2381 (closer, lower) are chained to it.
    # (near-frontal view: shelf edge and end panel edge, square pixels assumed for the 0.30 m below it)
    "closet_r": dict(frame=2419, quad=[(0, 600), (1462, 585), (1458, 917), (-3, 932)], rect=(1.32, 0.30),
                     ref=((1500, 300, 1560, 700), 0.80)),
    "closet_r_mid": dict(frame=2392, via="closet_r", ref=((1610, 200, 1680, 700), 0.80),
                         via_H=[[0.907982, 0.053373, 263.243111], [-0.021356, 0.921077, -494.080285],
                                [-9e-05, 0.000207, 1.0]]),
    "closet_r_low": dict(frame=2381, via="closet_r_mid", ref=((1640, 100, 1700, 600), 0.80),
                         via_H=[[0.908469, 0.064509, 66.035691], [-0.05125, 1.037809, -295.966428],
                                [-7.3e-05, 9e-05, 1.0]]),
    # left (-x) closet run seen from the alcove at t = 10.24 s (the mirror on the far right only reflects clothes).
    # Near-frontal quads, scale from known widths: the clothes block over the dresser (x -0.70..-1.30), and the
    # MicroChill microwave / fridge fronts (0.47 m wide; fridge top z 0.80, microwave 0.26 m tall above it).
    "closet_l": dict(frame=614, quad=[(385, 0), (935, 0), (930, 905), (365, 905)], rect=(0.60, 0.85),
                     ref=((60, 200, 200, 600), 0.80)),
    "microwave": dict(frame=822, quad=[(502, 60), (1567, 292), (1447, 702), (457, 575)], rect=(0.47, 0.26),
                      ref=((1650, 150, 1800, 400), 0.80)),     # t = 13.7 s, from above: keypad visible, some blur
    "fridge_top": dict(frame=614, quad=[(949, 917), (1232, 817), (1225, 973), (941, 1073)], rect=(0.47, 0.26),
                       ref=((60, 200, 200, 600), 0.80)),
    # left-run dresser (0.60 x 0.85 m, x -0.70..-1.30, front y -1.52): two doors over two drawers, whole front
    # in view at t = 11.14 s (edges line-fitted); white alcove end panel at the frame's left edge as reference
    "dresser": dict(frame=668, quad=[(89.0, 112.7), (1301.2, 71.2), (1109.6, 819.7), (358.4, 1093.3)],
                    rect=(0.60, 0.85), ref=((15, 300, 75, 900), 0.80)),
    # door leaf (0.855 x 2.345 m), room side, u = 0 at the hinge (+x) edge, v = 0 at the top. Three partial views:
    # top edge + closer (3.44 s), knob (4.24 s; knob centre z 0.96 -> v 1.385), bottom edge (4.90 s).
    # The jamb is tinted by light bouncing off the door, so these use the room WB with the jamb's exposure.
    "door_top": dict(frame=206, edge=((673.2, 152.2), (1659.5, 338.2), ((659.7, 229.1), (513.1, 1058.8)),
                                      ((1659.7, 380.0), (1663.7, 1060.0)), 0.855),
                     ref=((1675, 450, 1700, 1000), 0.80), wb=ROOM_WB),
    # 3.80 s: anchored on a small white mark on the leaf that 4.24 s also sees (at v = 0.832 there)
    "door_upper": dict(frame=228, sides=(((513.1, 21.2), (405.7, 1060.1)), ((1600.2, 19.9), (1569.3, 1059.8)), 0.855,
                                         (1023.1, 990.7), 0.832),
                       ref=((1610, 200, 1640, 900), 0.80), wb=ROOM_WB),
    "door_mid": dict(frame=254, sides=(((244.2, 20.6), (356.9, 1059.8)), ((1482.1, 20.1), (1417.8, 1059.6)), 0.855,
                                       (1357, 907), 1.385),
                     ref=((1500, 200, 1540, 900), 0.80), wb=ROOM_WB),
    "door_low": dict(frame=264, sides=(((171.1, 25.6), (388.2, 1062.1)), ((1416.0, 19.9), (1353.1, 1059.7)), 0.855,
                                       (1305, 578), 1.385),
                     ref=((1420, 100, 1470, 900), 0.80), wb=ROOM_WB),
    "door_bot": dict(frame=294, edge=((284.8, 788.8), (1035.3, 464.3), ((13.2, 349.2), (267.8, 761.3)),
                                      ((998.4, 20.4), (1033.1, 438.2)), 0.855), v_up_from=2.345,
                     ref=((1022, 30, 1045, 400), 0.80), wb=ROOM_WB),
    # floor in front of the fridge at t = 12.51 s (sharpest carpet view). Base edge: the fridge's bottom-front line
    # from the dresser (x -1.32) to where it meets the side-wall baseboard (x -2.12) = 0.80 m. Floor y direction:
    # vanishing point (85, -1514) chosen so the carpet streaks come out parallel (searched; side points are taken
    # a quarter of the way to it). u -> -x, v -> +y (toward the room), v = 0 at the fridge front.
    "floor": dict(frame=750, edge=((380.8, 488.2), (1142.1, 353.6), ((380.8, 488.2), (306.9, -12.4)),
                                   ((1142.1, 353.6), (877.9, -113.4)), 0.80), flip=True,
                  ref=((1700, 450, 1900, 600), 0.80), wb=ROOM_WB),
    # the same dresser at t = 11.38 s (sharpest): bottom edge + both sides visible; colour calibrated on the drawers
    # against the 11.14 s view (which has a white reference in frame)
    "dresser_sharp": dict(frame=682, edge=((318.0, 968.5), (1102.0, 707.4), ((32.5, 182.7), (303.5, 928.7)),
                                           ((1261.6, 39.9), (1100.2, 715.0)), 0.60), v_up_from=0.85,
                          calib=("dresser", (0.05, 0.50, 0.55, 0.80))),
    # open white shelving in the left end wall of the door alcove (faces +x), t = 2.12 s. Edge: front edge of the
    # middle shelf, opening width ~0.62 m (alcove run is 0.69 m incl. posts); sides: the two posts.
    # v = 0 at that shelf, + down; rectified contents check out (deodorant sticks ~6.5 cm wide).
    # (white-balanced on its own back panel, which removes the yellow bounce light from the door)
    "shelves": dict(frame=127, edge=((622, 517), (1335, 435), ((607, 40), (601, 1060)), ((1340, 40), (1395, 990)), 0.62),
                    ref=((650, 100, 700, 400), 0.75)),
    # bedding: fabric is draped, so these are plain crops at an estimated scale (quad = the crop box) and are
    # exposed on the fabric itself (albedo below), room white balance.
    # upper bunk: gray comforter with white chevrons, t = 52.79 s; ~1065 px/m (the Artemis poster, 0.30 m wide,
    # is 259 px at ~1.9 m; the comforter is ~1.55 m from the camera) -> chevron pitch ~5 cm
    "bed_upper": dict(frame=3164, quad=[(1055, 600), (1290, 600), (1290, 760), (1055, 760)], rect=(0.221, 0.150),
                      ref=((1055, 600, 1290, 760), 0.42), wb=ROOM_WB),
    # lower bunk: white/light-blue geometric-print comforter hanging over the bed rail, t = 58.74 s; ~950 px/m
    # (sneakers under the bed, ~10 cm wide, are ~82 px slightly further away) -> motif repeat ~12 cm
    "bed_lower": dict(frame=3521, quad=[(0, 0), (900, 0), (900, 330), (0, 330)], rect=(0.947, 0.347),
                      ref=((0, 0, 900, 330), 0.62), wb=ROOM_WB),
    # loft: crumpled white duvet seen across the top of the loft at t = 32.13 s; ~900 px/m across, the top surface
    # is seen at a grazing angle so v is stretched x3 to undo the foreshortening (approximate)
    "bed_loft": dict(frame=1926, quad=[(1545, 372), (1917, 372), (1917, 458), (1545, 458)], rect=(0.413, 0.287),
                     ref=((1545, 372, 1920, 458), 0.78), wb=ROOM_WB),
    # window curtain, bunched at the +x end of the window, t = 55.12 s from the upper bunk; ~900 px/m at ~1.7 m.
    # Seen obliquely, so pleats may read ~20% narrower than true. Exposed on the curtain itself.
    "curtain": dict(frame=3304, quad=[(770, 0), (1040, 0), (1040, 560), (770, 560)], rect=(0.30, 0.622),
                    ref=((770, 0, 1040, 560), 0.50), wb=ROOM_WB),
}

T = dict  # texture entries; `parts` = [(plane, (u0, v0, u1, v1))] in the texture's own metre frame
TEXTURES = [
    T(name="poster_1", parts=[("bunk_wall", (0.0, 0.0, 0.30, 0.445))], px_per_m=1100,
      what="NASA 'ARTEMIS II' poster (astronaut on black), 12x18 in",
      where="bunk wall (+x), above the upper bunk's head end; center ~ (2.11, 0.21, 2.18), facing -x"),
    T(name="poster_2", parts=[("bunk_wall", (-0.84, -0.05, -0.58, 0.37))], px_per_m=1100,
      mask=dict(poly=[(-0.817, -0.028), (-0.601, -0.028), (-0.701, 0.352)], fill="wall_tackboard"),
      what="navy 'Cal / UC Berkeley' pennant (gold Cal script, light-blue stripe), hung point-down; tackboard around it",
      where="bunk wall (+x), above the upper bunk; center ~ (2.11, 1.07, 2.24), facing -x"),
    T(name="poster_3", parts=[("bunk_wall", (-0.40, -0.05, -0.155, 0.37))], px_per_m=1100,
      mask=dict(poly=[(-0.383, -0.028), (-0.174, -0.028), (-0.243, 0.356)], fill="wall_tackboard"),
      what="navy 'UC Berkeley Engineering' pennant (gold band), hung point-down; tackboard around it",
      where="bunk wall (+x), above the upper bunk; center ~ (2.11, 0.64, 2.24), facing -x"),
    T(name="desk_monitors", parts=[("monitors", (-0.08, -0.10, 1.92, 0.52))],
      what="loft desk from the front: two black monitors (left with a light bar; right = LG on an arm), "
           "the laptop's screen top, lamps; bottom edge = desk top at the wall",
      where="vertical decal just in front of the loft-wall (-x) monitors, facing +x: x ~ -1.95, "
            "y -0.48..1.52, z 0.78..1.40; center ~ (-1.95, 0.52, 1.09)"),
    T(name="desk_laptop", parts=[("laptop", (0.0, 0.0, 0.356, 0.24))], px_per_m=1200,
      what="open MacBook Pro 16 lid, screen on (terminal + Finder; text not legible)",
      where="on the loft desk, lid facing +x; lid center ~ (-1.55, 0.05, 0.90)"),
    T(name="closet_right_clothes", parts=[("closet_r", (0.0, -0.10, 1.32, 0.20)), ("closet_r_mid", (0.0, 0.16, 1.32, 0.56)),
                                          ("closet_r_low", (0.0, 0.52, 1.32, 0.97))],
      what="hanging clothes in the right closet run (navy/gray puffers, rust vest, dark jackets, white shirts), rod at top",
      where="entry wall, +x run, front of the hanging clothes facing +y: x 2.05..0.73, z 1.91..0.84, y ~ -1.55; "
            "center ~ (1.39, -1.55, 1.37)"),
    T(name="closet_left_clothes", parts=[("closet_l", (0.0, 0.0, 0.60, 0.70))],
      what="hanging clothes in the left closet run over the dresser (black, yellow, royal blue, gray-blue, white, "
           "beige shirts/jackets); hanger tops cut off",
      where="entry wall, -x run, front of the clothes facing +y over the dresser: x -0.70..-1.30, z 1.07..1.77, "
            "y ~ -1.55; center ~ (-1.00, -1.55, 1.42). Further along (over the fridge) hangs a gray zip hoodie"),
    T(name="microwave_front", parts=[("microwave", (0.0, 0.0, 0.47, 0.26))], px_per_m=700,
      what="black MicroChill microwave front: dark glass door with logo, chrome bar handle, keypad on the right",
      where="on the mini fridge, front face at y -1.60, x -1.32..-1.79, z 0.80..1.06, facing +y; "
            "center ~ (-1.555, -1.60, 0.93)"),
    T(name="fridge_front", parts=[("fridge_top", (0.04, 0.0, 0.47, 0.26))], px_per_m=700,
      what="top 0.26 m of the black MicroChill mini-fridge door: white 'College...' rental sticker (left), "
           "MicroChill script logo (right); the rest of the door is plain glossy black (colors.fridge)",
      where="fridge front, y -1.58, x -1.36..-1.79, z 0.54..0.80 (top band of the door), facing +y; "
            "center ~ (-1.575, -1.58, 0.67)"),
    T(name="dresser_front", parts=[("dresser", (0.0, 0.0, 0.60, 0.85))],
      what="maple dorm dresser front: two doors over two drawers (the left door was ajar)",
      where="left (-x) closet run, under the hanging clothes: front face y -1.52, x -0.70..-1.30, z 0..0.85, "
            "facing +y; center ~ (-1.00, -1.52, 0.425). The two right-run dressers (x 0.80..1.82) are the same model"),
    T(name="door_front", parts=[("door_top", (0.0, 0.0, 0.855, 0.62)), ("door_upper", (0.0, 0.55, 0.855, 1.00)),
                                ("door_mid", (0.0, 0.85, 0.855, 1.45)), ("door_low", (0.0, 1.35, 0.855, 1.85)),
                                ("door_bot", (0.0, 1.75, 0.855, 2.345))], feather=0.06, match=True, delight=40,
      repaint=[(0.03, 0.075, 0.835, 0.82)],
      what="lime-green (chartreuse) entry door leaf, room side: overhead closer at the top, hinges on the left, "
           "round brushed knob on the right",
      where="entry wall (-y), leaf in the door alcove: x 0.50 (hinge, texture left) .. -0.355 (knob, texture right), "
            "z 0..2.345, room face y -2.07, facing +y; center ~ (0.07, -2.07, 1.17)"),
    T(name="carpet", parts=[("floor", (0.05, 0.07, 0.58, 0.60))], px_per_m=1024, tile=dict(flat=40, ov=72),
      rotate=1.0,
      what="charcoal-gray loop carpet with fine white/beige streaks (seamless tile, lighting flattened); "
           "the streaks run along the texture's v axis",
      where="whole floor; lay with texture v along MuJoCo y (the streaks run toward the window), "
            "repeat every size_m"),
    T(name="wood", parts=[("dresser_sharp", (0.03, 0.562, 0.55, 0.688))], px_per_m=1200, tile=dict(flat=50, ov=24),
      what="maple veneer of the dorm furniture (dresser drawer front), grain along u; seamless tile, lighting flattened",
      where="bunk, loft bed, desks, dressers, wardrobe trim: tile with u along the long axis of each board"),
    T(name="shelves_left", parts=[("shelves", (-0.02, -0.30, 0.64, 0.42))],
      what="white open shelving, two bays: toiletries (Aveeno, spray bottle) + black duffel bag on the middle "
           "shelf (at v = 0.30 m from the top of the image), detergent, deodorants, hair wax on the shelf below "
           "(v = 0.70); shelf pitch ~0.40 m",
      where="door alcove, left (-x) end wall, facing +x (toward the door's knob side): plane x ~ -0.38, "
            "y -2.02 (texture left, door side) .. -1.38 (right), z ~ 0.75..1.49 (middle shelf at z ~ 1.19); "
            "center ~ (-0.38, -1.70, 1.12). Lower bays hold books (not captured)"),
    T(name="bedding_bunk_upper", parts=[("bed_upper", (0.0, 0.0, 0.221, 0.150))], px_per_m=1065,
      tile=dict(flat=30, ov=20),
      what="upper-bunk comforter: mid-gray with white chevron/corner marks (seamless tile); a navy blanket with "
           "a white stripe lies over part of it (colors.bedding_blanket_navy)",
      where="top of the upper bunk mattress (+x wall), x 1.17..2.12, y -0.40..1.64, z ~1.74; tile over the top "
            "and sides"),
    T(name="bedding_bunk_lower", parts=[("bed_lower", (0.0, 0.0, 0.947, 0.347))], px_per_m=950,
      tile=dict(flat=60, ov=40),
      what="lower-bunk comforter: white with a light/steel-blue geometric (star/petal) print (seamless tile); "
           "a navy fleece blanket lies over its foot end",
      where="top of the lower bunk mattress (+x wall), x 1.17..2.12, y -0.40..1.64, z ~0.55; tile over the top "
            "and the side that drapes toward the room"),
    T(name="bedding_loft", parts=[("bed_loft", (0.0, 0.0, 0.413, 0.287))], px_per_m=900,
      tile=dict(flat=40, ov=24),
      what="loft bed: crumpled white duvet (seamless tile); under it a pale lavender-gray fitted sheet "
           "(colors.bedding_loft_sheet)",
      where="top of the loft mattress (-x wall), x -2.12..-1.04, y -0.55..1.54, z ~1.76"),
    T(name="window_view", parts=[("curtain", (0.02, 0.10, 0.28, 0.60))], px_per_m=900, tile=dict(flat=60, ov=24),
      rotate=-7.4,
      what="window curtain: light steel-blue pleated drape, vertical folds (seamless tile). The glass itself is "
           "black at night with room reflections (colors.window_glass_night); the frame is dark bronze aluminium "
           "(colors.window_frame)",
      where="window wall (+y): curtains bunched at both ends of the window (x ~ -1.25 and ~1.20), hanging from "
            "z ~2.40 to the sill (z 0.86) just inside the glass at y ~ 1.90; tile with v vertical"),
    T(name="wall_tackboard", parts=[("bunk_wall", (-1.24, 0.02, -0.86, 0.36))], px_per_m=1000,
      tile=dict(flat=25, ov=16),
      what="gray-beige fabric tackboard panel that lines the walls above the beds (tileable)",
      where="bunk (+x) and loft (-x) walls behind/above the mattresses, roughly z 1.4..2.4"),
]


# COLORS: flat colours for parametric parts, as they would look under neutral light. Either sampled from a frame
# (median linear RGB of `box`, or the `pct` luminance percentile for lattice/clutter), white-balanced with ROOM_WB
# and exposed so the `ref` patch (a white or known surface in the same frame) has the given albedo -- or taken
# from a finished texture (mean in linear light; `sat` keeps only pixels with saturation above it).
C = dict
COLORS = {
    "wall": C(frame=1926, box=(30, 150, 200, 600), ref=((30, 150, 200, 600), 0.80)),         # white paint
    "ceiling": C(frame=3104, box=(300, 10, 1300, 50), ref=((1665, 45, 1905, 495), 0.80)),    # vs. wall
    "trim": C(frame=668, box=(15, 300, 75, 900), ref=((15, 300, 75, 900), 0.80)),           # alcove end panel
    # white melamine; near the door it is tinted by light bouncing off the lime leaf, so sample the shelving
    # unit's end panel on the dresser side (t = 11.1 s) instead of the shelves themselves
    "shelving": C(frame=668, box=(15, 300, 75, 900), ref=((15, 300, 75, 900), 0.78)),
    "carpet": C(tex="carpet"),
    "wood": C(tex="wood"),
    "door": C(tex="door_front", sat=0.5),
    "chair": C(frame=1559, box=(950, 280, 1150, 400), match=((0, 630, 420, 1050), "carpet")),    # navy vinyl seat
    "fridge": C(frame=614, box=(1070, 900, 1170, 1040), ref=((60, 200, 200, 600), 0.80)),       # glossy black
    "microwave": C(tex="microwave_front"),
    "bin": C(frame=750, box=(1450, 150, 1550, 400), ref=((1700, 450, 1900, 600), 0.80)),   # lit inner wall
    "bin_label": C(frame=750, box=(1135, 120, 1215, 330), ref=((1700, 450, 1900, 600), 0.80)),
    # lattice bars; the basket is only seen in deep shadow, so only its chroma is measured: albedo 0.70 assumed
    "hamper": C(frame=2604, box=(30, 650, 350, 800), pct=90, ref=((30, 650, 350, 800), 0.60)),
    "tackboard": C(tex="wall_tackboard"),
    "curtain": C(tex="window_view"),
    "window_glass_night": C(frame=3304, box=(105, 90, 195, 450), ref=((770, 0, 1040, 560), 0.50)),
    "window_frame": C(frame=3304, box=(285, 300, 320, 450), ref=((770, 0, 1040, 560), 0.50)),
    "bedding_bunk_upper": C(tex="bedding_bunk_upper"),
    "bedding_bunk_lower": C(tex="bedding_bunk_lower"),
    "bedding_loft": C(tex="bedding_loft"),
    "bedding_loft_sheet": C(frame=1926, box=(600, 800, 1800, 900), ref=((1545, 372, 1920, 458), 0.78)),
    "bedding_blanket_navy": C(frame=3164, box=(720, 560, 980, 660), ref=((1055, 600, 1290, 760), 0.42)),
}


def _lin(u8):
    c = np.asarray(u8, np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def sample_colors(frames, only=None):
    out = {}
    for name, c in COLORS.items():
        if "tex" in c:
            f = OUT / f"{c['tex']}.jpg"
            if not f.exists():
                continue
            px = np.asarray(Image.open(f).convert("RGB"), np.float32).reshape(-1, 3) / 255.0
            if "sat" in c:
                px = px[(px.max(1) - px.min(1)) / np.maximum(px.max(1), 1e-4) > c["sat"]]
            lin = _lin(px * 255).mean(0)
        else:
            img = frames(c["frame"])
            x0, y0, x1, y1 = c["box"]
            reg = img[y0:y1, x0:x1].reshape(-1, 3)
            if "pct" in c:
                Y = reg.mean(1)
                reg = reg[np.abs(Y - np.percentile(Y, c["pct"])) < 0.05 * max(np.percentile(Y, c["pct"]), 1e-3)]
            m = np.median(reg, 0)
            if "match" in c:            # expose so that a patch of a known surface gets that surface's colour
                (a0, b0, a1, b1), other = c["match"]
                w = 1.0 / np.array([ROOM_WB[0], 1.0, ROOM_WB[1]])
                ref_lin = np.array(_hex_to_lin(out[other]))
                mm = np.median(img[b0:b1, a0:a1].reshape(-1, 3), 0) * w
                lin = m * w * (ref_lin.mean() / max(float(mm.mean()), 1e-6))
            elif tuple(c["ref"][0]) == tuple(c["box"]):     # self-referenced: keep chroma, set brightness
                w = m / np.array([ROOM_WB[0], 1.0, ROOM_WB[1]])
                lin = w * c["ref"][1] / max(float(w.mean()), 1e-6)
            else:
                box, albedo = c["ref"]
                lin = m * gains(img, box, albedo, ROOM_WB)
        out[name] = "#%02X%02X%02X" % tuple(int(round(v)) for v in srgb(np.clip(lin, 0, 1)) * 255)
    return out


def _hex_to_lin(h):
    return [float(_lin(int(h[i:i + 2], 16))) for i in (1, 3, 5)]


def plane_H(p):
    if "via" in p:          # same surface, other frame: stored frame-to-frame homography (NCC tie points)
        return np.asarray(p["via_H"], float) @ plane_H(PLANES[p["via"]])
    if "quad" in p:
        Hm = quad_H(p["quad"], p["rect"])
    elif "sides" in p:
        Hm = sides_H(*p["sides"], f=p.get("f"))
    else:
        c0, c1, s0, s1, width = p["edge"]
        Hm = edge_H(c0, c1, s0, s1, width, f=p.get("f"), flip=p.get("flip", False))
    if "v_up_from" in p:    # rectified from a bottom edge (v measured upward): texture v = v_up_from - v_edge
        Hm = Hm @ np.array([[1, 0, 0], [0, -1, p["v_up_from"]], [0, 0, 1.0]])
    du, dv = p.get("off", (0.0, 0.0))
    return Hm @ np.array([[1, 0, -du], [0, 1, -dv], [0, 0, 1.0]])


def render(tex, frames):
    """Linear-light RGB image of a texture (mosaic of its parts, colour-normalised per source frame)."""
    parts = tex["parts"]
    u0 = min(r[0] for _, r in parts); v0 = min(r[1] for _, r in parts)
    u1 = max(r[2] for _, r in parts); v1 = max(r[3] for _, r in parts)
    size = (u1 - u0, v1 - v0)
    s = MAX_PX / max(size)
    if tex.get("px_per_m"):
        s = min(s, tex["px_per_m"])
    px = (max(8, round(size[0] * s)), max(8, round(size[1] * s)))
    acc = np.zeros((px[1], px[0], 3), np.float32)
    wsum = np.zeros((px[1], px[0], 1), np.float32)
    first = None
    for pname, (a0, b0, a1, b1) in parts:
        p = PLANES[pname]
        img = frames(p["frame"])
        if "calib" in p:        # no neutral in view: match the same surface region as seen in another plane's frame
            other, (c0, d0, c1, d1) = p["calib"]
            q = PLANES[other]
            reg = ((c1 - c0, d1 - d0), (64, 64))
            mine = warp(img, plane_H(p) @ np.array([[1, 0, c0], [0, 1, d0], [0, 0, 1.0]]), *reg)
            oimg = frames(q["frame"])
            ref = warp(oimg, plane_H(q) @ np.array([[1, 0, c0], [0, 1, d0], [0, 0, 1.0]]), *reg)
            ref = ref * gains(oimg, q["ref"][0], q["ref"][1], q.get("wb"))
            g = np.nanmedian(ref.reshape(-1, 3), 0) / np.nanmedian(mine.reshape(-1, 3), 0)
        else:
            box, albedo = p["ref"]
            g = gains(img, box, albedo, p.get("wb")) * p.get("gain", 1.0)
        R = np.eye(3)
        if tex.get("rotate"):   # rotate the texture frame (deg) about the patch centre, e.g. to align carpet streaks
            c, s_ = np.cos(np.radians(tex["rotate"])), np.sin(np.radians(tex["rotate"]))
            cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
            R = np.array([[1, 0, cu], [0, 1, cv], [0, 0, 1]]) @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) \
                @ np.array([[1, 0, -cu], [0, 1, -cv], [0, 0, 1]])
        out = warp(img, plane_H(p) @ R @ np.array([[1, 0, u0], [0, 1, v0], [0, 0, 1.0]]), size, px)
        if first is None:
            first = True
        elif tex.get("match"):  # photometric match to the mosaic so far, where both see the surface
            have = (wsum[..., 0] > 0.5) & np.isfinite(out).all(-1)
            if have.sum() > 100:
                g = np.median(acc[have] / wsum[have], 0) / np.maximum(np.median(out[have], 0), 1e-6)
        # this part's footprint, feathered at its inner borders so mosaics blend
        U = (np.arange(px[0]) + 0.5) / px[0] * size[0] + u0
        V = (np.arange(px[1]) + 0.5) / px[1] * size[1] + v0
        fe = tex.get("feather", 0.04)
        big = 1e9

        def ramp(X, lo, hi, X0, X1):
            d0 = X - lo if lo > X0 + 1e-6 else np.full_like(X, big)
            d1 = hi - X if hi < X1 - 1e-6 else np.full_like(X, big)
            return np.clip(np.minimum(d0, d1) / fe + 0.5, 0, 1)

        wu, wv = ramp(U, a0, a1, u0, u1), ramp(V, b0, b1, v0, v1)
        wgt = (wv[:, None] * wu[None, :])[..., None] * np.isfinite(out).all(-1, keepdims=True)
        acc += np.nan_to_num(out * g) * wgt
        wsum += wgt
    img = acc / np.maximum(wsum, 1e-6)
    hole = wsum[..., 0] < 1e-3
    if hole.any():              # small corners outside the frame: fill from the surroundings
        print(f"  ! {tex['name']}: {hole.mean():.1%} of pixels have no source (filled)")
        assert hole.mean() < 0.01, "too much missing -- adjust the crop"
        valid = (~hole)[..., None].astype(np.float32)
        r = 4
        while True:
            fill = blur(img * valid, r) / np.maximum(blur(valid, r), 1e-6)
            if (blur(valid, r)[hole] > 1e-4).all():
                break
            r *= 2
        img = np.where(hole[..., None], fill, img)
    if tex.get("repaint"):
        img = repaint(img, tex["repaint"], (u0, v0), size)
    if tex.get("delight"):
        img = delight(img, tex["delight"])
    size_m = list(size)
    t = tex.get("tile")
    if t:
        img = flatten(img, t["flat"])
        img = make_tileable(img, t["ov"])
        size_m = [size[0] * img.shape[1] / px[0], size[1] * img.shape[0] / px[1]]
    if tex.get("mask"):
        img = fill_outside(img, tex["mask"], (u0, v0), size, frames)
    return img, size_m


_RENDERED = {}


def rendered(name, frames):
    if name not in _RENDERED:
        _RENDERED[name] = render(next(t for t in TEXTURES if t["name"] == name), frames)
    return _RENDERED[name]


def fill_outside(img, mask, origin, size, frames):
    """Keep the polygon mask["poly"] (texture metres); outside it, lay the tileable texture mask["fill"] at
    true scale, matched to the median of the replaced pixels (removes clutter next to a pennant)."""
    h, w = img.shape[:2]
    ss = 4
    m = Image.new("L", (w * ss, h * ss), 0)
    poly = [((u - origin[0]) / size[0] * w * ss, (v - origin[1]) / size[1] * h * ss) for u, v in mask["poly"]]
    ImageDraw.Draw(m).polygon(poly, fill=255)
    a = np.asarray(m.resize((w, h), Image.BILINEAR), np.float32)[..., None] / 255.0
    fill, fsize = rendered(mask["fill"], frames)
    fy = (np.arange(h) + 0.5) / h * size[1] / fsize[1] * fill.shape[0]
    fx = (np.arange(w) + 0.5) / w * size[0] / fsize[0] * fill.shape[1]
    tile = fill[np.floor(fy).astype(int) % fill.shape[0]][:, np.floor(fx).astype(int) % fill.shape[1]]
    # one brightness scale, from replaced pixels that share the fill's hue (skips clutter such as a jacket)
    r = img[a[..., 0] < 0.5] / tile.reshape(-1, 3).mean(0)
    r = r[(r.max(1) / np.maximum(r.min(1), 1e-4)) < 1.12]
    tile = tile * (np.median(r.mean(1)) if len(r) > 50 else 1.0)
    return img * a + tile * (1 - a)


def frame_of(tex):
    return sorted({PLANES[p]["frame"] for p, _ in tex["parts"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=VIDEO)
    ap.add_argument("--only", default="", help="comma-separated texture names (default: all)")
    ap.add_argument("--cache", type=Path, default=None, help="dir to cache decoded frames (.npy)")
    ap.add_argument("--sheet", type=Path, default=Path("/tmp/photos_sheet.png"))
    args = ap.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    frames = Frames(args.video, args.cache)
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    man.setdefault("textures", {})
    only = set(filter(None, args.only.split(",")))
    for tex in TEXTURES:
        if only and tex["name"] not in only:
            continue
        print(tex["name"], "frames", frame_of(tex))
        img, size_m = rendered(tex["name"], frames)
        u8 = to_u8(img)
        if tex.get("post"):
            u8 = tex["post"](u8)
        fn = f"{tex['name']}.jpg"
        Image.fromarray(u8).save(OUT / fn, quality=JPG_Q, optimize=True)
        man["textures"][tex["name"]] = dict(
            file=fn, size_m=[round(x, 3) for x in size_m], what=tex["what"], where=tex["where"],
            tileable=bool(tex.get("tile")),
            source="video t=" + ", ".join(f"{n / FPS:.2f}s" for n in frame_of(tex)) + " (IMG_2639.mov)")
    known = {t["name"] for t in TEXTURES}
    man["textures"] = {k: v for k, v in sorted(man["textures"].items()) if k in known}
    man["colors"] = sample_colors(frames)
    man["notes"] = ("Textures are linear-light rectified video frames, white-balanced to neutral (room-light white "
                    "point removed) and exposed so white paint ~ sRGB 230; lighting is baked in except where noted "
                    "(tileables are flattened). size_m = [width, height] of the image in metres. "
                    "Source: IMG_2639.mov (HLG/BT.2020, decoded and tone-mapped to sRGB). See tools/extract_textures.py.")
    man_path.write_text(json.dumps(man, indent=2) + "\n")
    contact_sheet(man, args.sheet)


def contact_sheet(man, path):
    items = list(man["textures"].items())
    cell, pad = 300, 22
    cols = 5
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cell + 8), rows * (cell + pad + 8)), (32, 32, 32))
    d = ImageDraw.Draw(sheet)
    for i, (name, t) in enumerate(items):
        im = Image.open(OUT / t["file"]).convert("RGB")
        im.thumbnail((cell, cell))
        x, y = (i % cols) * (cell + 8) + 4, (i // cols) * (cell + pad + 8) + 4
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        d.text((x, y + cell + 4), f"{name} {t['size_m'][0]:.2f}x{t['size_m'][1]:.2f}m" + (" T" if t["tileable"] else ""),
               fill=(255, 255, 0))
    sheet.save(path)
    print("contact sheet ->", path)


if __name__ == "__main__":
    main()
