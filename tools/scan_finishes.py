"""Rebake the HD floor with .venv/bin/python tools/scan_finishes.py.

All data is local. The scan supplies spatial variation, the leveled walkthrough
crop supplies the actual carpet weave, and EECS Time's pile adds fiber detail.
The JPEG runs from loft to bunk (left to right) and window to door (top to
bottom), i.e. (_quad's default UVs) (X0,Y0)=(0,1), (X1,Y1)=(1,0).
"""
from pathlib import Path

import numpy as np
from PIL import Image

from yashbot.rooms.yash_room_common import X0, X1, Y0, Y1

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SCAN, HD = ASSETS / "yash_room", ASSETS / "dorm_hd"
WIDTH = 4096
PPM = WIDTH / (X1 - X0)
HEIGHT = round((Y1 - Y0) * PPM)


def floor_samples():
    """Up-facing triangles within 3 cm of the floor, sampled in the OBJ atlases."""
    samples = []
    with np.load(SCAN / "scan.npz") as scan:
        for page in range(4):
            key = f"room_{page}_"
            faces = scan[key + "faces"]
            p = scan[key + "verts"][faces]
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            floor = (n[:, 2] > .98 * np.linalg.norm(n, axis=1)) & (abs(p[:, :, 2]).max(axis=1) < .03)
            tex = np.asarray(Image.open(SCAN / f"tex_{page}.jpg"))
            u, v = scan[key + "uv"][faces[floor]].mean(axis=1).T
            r, g, b = tex[((1 - v) * tex.shape[0]).astype(int), (u * tex.shape[1]).astype(int)].astype(float).T
            # Restrict to the warm-gray carpet cluster under the scan's color
            # cast. Reject dark shadows, bright objects and colored clutter.
            keep = (g > 35) & (g < 135) & (abs(r - b - 24) < 13) & (abs(r - g - 12) < 8)
            x, y, _ = p[floor].mean(axis=1).T
            samples.append(np.column_stack([x, y, g, n[floor, 2] / 2])[keep])
    return np.vstack(samples).T


def floor_gain():
    """Conservative local contrast estimate, not a calibrated reflectance map."""
    x, y, grey, area = floor_samples()
    # Normalize both filters by observed area. Suppress the room-wide lighting
    # gradient and high-frequency noise, then fade to unity in unobserved cells.
    def raster(weights):
        return np.histogram2d(Y1 - y, x - X0, bins=(207, 212),
                              range=((0, Y1 - Y0), (0, X1 - X0)), weights=weights)[0] / .02**2

    coverage = raster(area)
    signal = raster(area * np.log(grey))

    def smooth(sigma):
        kernel = np.exp(-.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma)**2)
        kernel /= kernel.sum()

        def blur(a):
            for axis in (0, 1):
                a = np.apply_along_axis(lambda row: np.convolve(row, kernel, "same"), axis, a)
            return a

        weight = blur(coverage)
        return blur(signal) / weight.clip(1e-8), weight

    local, weight = smooth(2)   # 4 cm
    light, _ = smooth(9)        # 18 cm
    gain = 1 + (local - light).clip(-.10, .10) * .55 * weight.clip(0, 1)
    return Image.fromarray(gain.astype("f")).resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)


def carpet():
    # Feather randomly offset patches without rotating the lengthwise yarns.
    rng = np.random.default_rng(2639)
    tile = round(.46 * PPM)
    photo = Image.open(ASSETS / "yash_room_photos/carpet.jpg").resize((tile, tile))
    weave = np.asarray(photo, dtype="f")
    pile = Image.open(HD / "pile.webp").convert("L")
    pile = np.asarray(pile.resize((round(.88 * PPM),) * 2), dtype="f")
    detail = 1 + .32 * (pile / pile.mean() - 1)
    gain = np.asarray(floor_gain())
    out = np.empty((HEIGHT, WIDTH, 3), dtype="f")
    overlap = 28
    fade = np.linspace(0, 1, overlap, dtype="f")[:, None]
    for y in range(0, HEIGHT - overlap, tile - overlap):
        target = out[y:y + tile]
        strip = np.empty_like(target)
        for x in range(0, WIDTH - overlap, tile - overlap):
            patch = strip[:, x:x + tile]
            sample = np.roll(weave, rng.integers(tile, size=2), (0, 1))[:len(strip), :patch.shape[1]]
            if x:
                sample[:, :overlap] = patch[:, :overlap] * (1 - fade) + sample[:, :overlap] * fade
            patch[:] = sample
        if y:
            strip[:overlap] = target[:overlap] * (1 - fade[:, None]) + strip[:overlap] * fade[:, None]
        target[:] = strip
    row = np.arange(HEIGHT) % len(detail)
    col = np.arange(WIDTH) % len(detail)
    out *= (gain * detail[row[:, None], col])[:, :, None]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    carpet().save(HD / "carpet.jpg", quality=92, optimize=True)
