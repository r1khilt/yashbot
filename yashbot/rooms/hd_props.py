"""Visual skins for the measured room's rigid chore objects, in body-local meters."""
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .yash_room import MESH, _img_tex, _mat
from .yash_room_common import CYL, HAMPER, ROLE, props


def _triangles(grid):
    a, b = grid[:-1, :-1], grid[:-1, 1:]
    c, d = grid[1:, 1:], grid[1:, :-1]
    return np.stack((a, b, c, a, c, d), axis=-1).ravel()


def _mesh(spec, body, name, points, faces, material, uv=(), z=0):
    if spec.mesh(name) is None:
        spec.add_mesh(name=name, uservert=points.ravel(), userface=faces.astype(np.int32),
                      usertexcoord=np.asarray(uv).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    body.add_geom(type=MESH, meshname=name, material=material, pos=[0, 0, z], density=0, **ROLE["vis"])


def _textile(spec, fabric):
    """Fold details follow the garment's UVs, including the selvage and stitching."""
    base = spec.material("yr_" + fabric).rgba[:3] * 255
    im = Image.new("RGB", (512, 384), tuple(base.astype(int)))
    pen = ImageDraw.Draw(im)
    if fabric == "shirt":
        pen.ellipse((400, 101, 558, 283), fill="#701823", outline="#991922", width=14)
        pen.arc((390, 91, 568, 293), 90, 270, fill="#dc5a53", width=2)
        pen.rounded_rectangle((480, 174, 506, 210), 3, fill="#e9e1d8")
        for d in (12, 17):
            pen.line((d, 0, d, 384), "#861d24", 2)
    elif fabric == "denim":
        pen.rectangle((452, 0, 511, 383), "#253b61")
        pen.polygon([(389, 64), (389, 282), (225, 269), (193, 169), (234, 55)], "#324c75")
        for i in (0, 7):
            pen.line([(385-i, 67+i), (385-i, 277-i), (230+i, 265-i),
                      (198+i, 169), (238+i, 59+i), (385-i, 67+i)], "#c69e66", 2)
            for x in (456+i, 496+i):
                pen.line((x, 0, x, 384), "#c69e66", 2)
        for y in (53, 279):
            pen.rectangle((438, y, 510, y+19), "#355989", outline="#c69e66", width=2)
    else:
        for x in (48, 464):
            for d, width in ((0, 22), (-22, 4), (22, 4)):
                pen.line((x+d, 0, x+d, 383), "#437f92", width)
    y, x = np.indices((384, 512))
    yarn = np.random.default_rng(332).normal(1, .075, y.shape)
    yarn += .055 * np.cos(2.1 * (y + x if fabric == "denim" else y))
    name = "hd_" + fabric
    return _mat(spec, name, [1, 1, 1, 1], specular=.035,
                texture=_img_tex(spec, name, np.asarray(im) * yarn[..., None]))


def _laundry(spec, body, fabric, phase):
    # Two overlapping layers, rounded hems and continuous creases. The bottom
    # rests on the collision box's lower plane even as the upper layer ripples.
    mat = _textile(spec, fabric)
    u, v = np.meshgrid(np.linspace(-1, 1, 57), np.linspace(-1, 1, 41))
    uv = np.stack(((1 + u) / 2, (1 - v) / 2), -1)
    ids = np.arange(u.size).reshape(u.shape)
    rim = np.r_[ids[0], ids[1:, -1], ids[-1, -2::-1], ids[-2::-1, 0]]
    faces = np.concatenate((_triangles(ids), _triangles(ids[::-1] + u.size),
                            _triangles(np.stack([rim + u.size, rim]))))
    fold = np.sin(9*v + 3*np.sin(2*u + phase)) + .52*np.cos(18*u + 5*v + phase)
    crease = np.exp(-65 * (v + .46*u + .23*np.cos(5*u + phase))**2)
    top = .011 + .003*fold + .005*crease
    if fabric == "shirt":
        # The neck rib curves around a sunken collar, matching the UV artwork.
        neck = np.hypot((256*u - 223) / 79, 192*v / 91)
        top += .003*np.exp(-28*(neck - .94)**2) - .006*np.exp(-3*neck**2)
    elif fabric == "denim":
        top += .002*np.tanh(40*(u - .77))  # folded waistband
    for layer in (0, 1):
        x = .137*u * (1 - .05*v**8) + .003*np.sin(6*v + phase + layer)
        y = .096*v * (1 - .07*u**8) + .004*np.sin(7*u - phase + layer)
        hem = .004 * (1 - (1 - u**10) * (1 - v**10))
        base = -.015 + hem if not layer else -.005 + .002*fold + hem
        surface = top if layer else .001 + .002*fold
        points = np.stack([np.stack([x, y, z], -1) for z in (surface - hem, base)])
        _mesh(spec, body, f"{fabric}_fold_{layer}", points, faces, mat, (uv, uv))


def _lathe(spec, body, name, material, radius, height, z=0, crinkle=False):
    """Revolve a profile with optional pinched folds for the tied refuse sack."""
    a = np.arange(96) * (2*np.pi / 96)
    r, h, a = np.broadcast_arrays(np.asarray(radius)[:, None], np.asarray(height)[:, None], a)
    if crinkle:
        r = r * (1 + .048*np.sin(12*a + 50*h) + .037*np.sin(7*a - 30*h)
                 + .021*np.cos(29*a + 18*h) + .018*np.sin(310*h + 5*a))
    points = np.stack((r*np.cos(a), (.85 if crinkle else 1)*r*np.sin(a), h), -1)
    idx = np.arange(r.size).reshape(r.shape)
    _mesh(spec, body, name, points, _triangles(np.c_[idx, idx[:, 0]]), material, z=z)


def _bag(spec, body):
    z = np.linspace(-.075, .105, 56)
    r = np.interp(z, [-.075, -.072, -.052, -.018, .012, .045, .067, .075, .084, .105],
                  [.001, .045, .074, .094, .091, .073, .033, .010, .012, .026])
    _lathe(spec, body, "bag_film", "yr_bag", r, z, crinkle=True)
    body.add_geom(type=CYL, size=[.013, .003, 0], pos=[0, 0, .08], material="yr_shirt_dark",
                  density=0, **ROLE["vis"])


def _basket(spec, body):
    r, h = HAMPER["r"] - .006, HAMPER["h"]
    for a in np.arange(32) * (2*np.pi / 32):
        body.add_geom(type=CYL, pos=[r*np.cos(a), r*np.sin(a), h/2], size=[.005, h/2 - .005, 0],
                      density=0, material="yr_plastic", **ROLE["vis"])
    a = np.linspace(0, 2*np.pi, 13)
    for i, z in enumerate(np.linspace(.021, h - .012, 13)):
        lip = i in (0, 12)
        t = .011 if lip else .005
        _lathe(spec, body, "basket_lip" if lip else "basket_ring", "yr_plastic",
               r + t*np.cos(a), 1.15*t*np.sin(a), z)


def build_props(spec, w):
    props(w)
    # Keep the original contacts, inertias and task sites. Only the basket's
    # bottom disc and the recycling bin still use their original render shapes.
    for name in ("hamper", "trash_bag", "laundry_0", "laundry_1", "laundry_2"):
        for g in spec.body(name).geoms:
            if name == "hamper" and g.type == CYL:
                g.material = "yr_plastic"
            else:
                g.group, g.castshadow = 3, False
    for i, fabric in enumerate(("shirt", "denim", "towel")):
        _laundry(spec, spec.body(f"laundry_{i}"), fabric, i * 1.9)
    _bag(spec, spec.body("trash_bag"))
    _basket(spec, spec.body("hamper"))
