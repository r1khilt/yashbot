"""Books from IMG_2639.mov near frame 44. Titles and jacket art are illustrative.

The scan shows dark cloth, ochre, cream and blue bindings and an ornate
pocket edition at the end of the row. Its lettering isn't legible.
"""
from functools import cache
from math import cos, sin, tan
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .yash_room import MESH, _local, _mat
from .yash_room_common import Body


@cache
def _jackets():
    with Image.open(Path(__file__).resolve().parents[2] / "assets/dorm_hd/book_jackets.webp") as image:
        return image.width, image.height, image.convert("RGB").tobytes()


def _binding(spec, name, index, width, thick, height):
    """Fold an atlas tile around the cover, grooved hinge and curved spine."""
    vertices, uv, faces = [], [], []
    u, v = index % 4 * 512, index // 4 * 1024

    def panel(a, b, c, d, left, right, top, bottom):
        i = len(vertices)
        vertices.extend((a, b, c, d))
        uv.extend(((left, bottom), (right, bottom), (right, top), (left, top)))
        faces.extend((i, i + 1, i + 2, i, i + 2, i + 3))

    t, h = thick / 2, height
    # World +x points out of the shelf. Front cover reads towards -x
    # when viewed from the open space at the right (+y) of the row.
    curve = [(-0.003 * s**2, t * s, 56 + 48 * s) for s in np.linspace(-1, 1, 13)]
    profile = [(-width, -t, 4), *curve, (-0.005, t, 109), (-0.008, t - 0.001, 116),
               (-0.011, t, 124), (-width, t, 507)]
    for (x, y, a), (xx, yy, b) in zip(profile, profile[1:]):
        panel((x, y, 0), (xx, yy, 0), (xx, yy, h), (x, y, h), u + a, u + b, v + 5, v + 1019)

    # Head and tail of the projecting boards. The page block is inset by
    # 2 mm, with parallel page grain from the eighth tile of the atlas.
    for (x, y, _), (xx, yy, _) in zip(curve, curve[1:]):
        panel((x, y, h), (xx, yy, h), (-0.005, yy, h), (-0.005, y, h), u + 3, u + 6, v + 4, v + 7)
        panel((x, y, 0), (-0.005, y, 0), (-0.005, yy, 0), (xx, yy, 0), u + 3, u + 6, v + 4, v + 7)
    p = t - 0.0018
    for a, b in ((-t, -p), (p, t)):
        for z, l, r in ((h, -width, -0.005), (0, -0.005, -width)):
            panel((l, a, z), (r, a, z), (r, b, z), (l, b, z), u + 3, u + 6, v + 4, v + 7)
        panel((-width, b, 0), (-width, a, 0), (-width, a, h), (-width, b, h), u + 3, u + 6, v + 4, v + 7)
    x = -width + 0.003
    for z, l, r in ((h - 0.002, -0.005, x), (0.002, x, -0.005)):
        panel((l, -p, z), (l, p, z), (r, p, z), (r, -p, z), 1550, 2040, 1032, 2040)
    panel((x, p, 0.002), (x, -p, 0.002), (x, -p, h - 0.002), (x, p, h - 0.002), 1550, 2040, 1032, 2040)
    local = np.asarray(vertices) + [width / 2, 0, -height / 2]
    spec.add_mesh(name=name, uservert=local.ravel(), userface=faces,
                  usertexcoord=(np.asarray(uv) / 2048).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)


def build_books(spec, shelf, z):
    width, height, data = _jackets()
    spec.add_texture(name="book_jackets", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     width=width, height=height, nchannel=3).data = data
    _mat(spec, "hd_book_cloth", [1, 1, 1, 1], texture="book_jackets", specular=0.17)
    left = -2.053 + 0.209 * sin(0.154)  # first book leans against the side panel
    # Spine positions, depths, thicknesses, heights and leaning angles.
    for i, (x, w, t, h, lean) in enumerate((
        (-0.524, 0.138, 0.016, 0.209, 0.154), (-0.515, 0.152, 0.019, 0.232, 0.162),
        (-0.519, 0.143, 0.023, 0.227, 0.164), (-0.505, 0.166, 0.036, 0.269, 0.172),
        (-0.522, 0.148, 0.027, 0.226, 0.183), (-0.533, 0.126, 0.018, 0.215, 0.189),
        (-0.535, 0.106, 0.033, 0.184, 0.215),
    )):
        if i:
            left += min(h, previous_h) * (tan(lean) - tan(previous_lean))
        name = f"shelf_book_{i}"
        center = (x - w / 2, left + (t * cos(lean) - h * sin(lean)) / 2, z + (h * cos(lean) + t * sin(lean)) / 2)
        book = Body(shelf, name, center, quat=[cos(lean / 2), sin(lean / 2), 0, 0])
        _local(book.b).box(-w/2, w/2, -t/2, t/2, -h/2, h/2, name=name + "_contact")
        _binding(spec, name, i, w, t, h)
        book._add("vis", "hd_book_cloth", name, True, None, type=MESH, meshname=name)
        left += t / cos(lean) + 0.0002
        previous_h, previous_lean = h, lean
