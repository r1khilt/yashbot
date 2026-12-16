"""Floor purifier and power strip at the foot of the bunk (walkthrough 38.12 and 59.02 s).

Dimensions are estimated from the bed post and shoe lengths. The grille has
open cutouts through to a recessed filter, so the shadows change with view.
"""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .yash_room import MESH, _img_tex, _local, _mat, _quad
from .yash_room_common import Body


def _surface(spec, b, tag, rings, mat, opening=None):
    """Join stacks of closed profile rings in millimetres, repeating for each aperture."""
    name = "purifier_" + tag
    pts = np.asarray(rings)
    indexes = np.arange(pts.size // 3).reshape(pts.shape[:-1])
    a = indexes[..., :-1, :]
    c = np.roll(indexes[..., 1:, :], -1, axis=-1)
    faces = np.stack((a, np.roll(a, -1, axis=-1), c, a, c, indexes[..., 1:, :]), -1)
    if opening is not None:
        faces = np.delete(faces.reshape(-1, 6), opening, axis=0)
    spec.add_mesh(name=name, uservert=(pts * .001).ravel(), userface=faces.ravel(),
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    b._add("vis", mat, name, True, None, type=MESH, meshname=name)


def _shell(spec, b, tag, mat, profiles, front_open=False):
    # Each section is (height, front, rear, half-width, corner radius).
    a = (np.arange(4)[:, None] + np.linspace(0, 1, 10)) * np.pi/2
    rings = []
    for z, lo, hi, w, r in profiles:
        x = np.array([hi-r, lo+r, lo+r, hi-r])[:, None] + r*np.cos(a)
        y = (w-r)*np.array([1, 1, -1, -1])[:, None] + r*np.sin(a)
        rings.append(np.stack([x, y, np.full_like(x, z)], -1).reshape(-1, 3))
    # Leave the first section open between the two front corner arcs for the grille.
    _surface(spec, b, tag, rings, mat, opening=2*a.shape[1]-1 if front_open else None)


def _grille(spec, b):
    # One fine mesh, rather than a contact shape or a draw call per slot.
    row, col = np.indices((21, 28))
    y = ((col-13.5)*9).reshape(-1, 1, 1)
    z = (48 + row*14 + (col%2-.5)*5).reshape(-1, 1, 1)
    a = np.linspace(np.pi/4, 2.25*np.pi, 12, endpoint=False)
    u, v = -np.cos(a), np.sin(a)
    edge = np.maximum(abs(u), abs(v))
    yy = y + np.stack([4.5*u/edge, 1.91*u, 1.62*u, 1.62*u])
    zz = z + np.stack([7*v/edge, 1.91*v, 1.62*v, 1.62*v]) + np.sign(v) * np.array([0, 2, 2, 2])[:, None]
    xx = np.broadcast_to(np.array([-91, -91, -90.62, -87])[:, None], yy.shape)
    _surface(spec, b, "intake", np.stack([xx, yy, zz], -1), "hd_abs")
    # Flat borders reach the staggered lower and upper ends of each column.
    for i in range(2):
        limits = np.arange(i, 28, 2)*9 - 126
        borders = []
        for low, high in [(12, 38.5+5*i), (332.5+5*i, 390)]:
            for y0 in limits:
                borders.append([[[-91, y0, low], [-91, y0, high]],
                                [[-91, y0+9, low], [-91, y0+9, high]]])
        # The strips have open ends, unlike a tubular section.
        tag = f"purifier_border_{i}"
        ids = np.arange(0, len(borders)*4, 4)[:, None]
        spec.add_mesh(name=tag, uservert=(np.array(borders)*.001).ravel(),
                      userface=(ids+[0, 1, 3, 0, 3, 2]).ravel(),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        b._add("vis", "hd_abs", tag, True, None, type=MESH, meshname=tag)


def _controls(spec, b):
    image = Image.new("RGB", (1200, 220), (30, 31, 34))
    p = ImageDraw.Draw(image)
    ink = (182, 182, 186)
    for i in range(7):
        x, y = 96 + i*168, 121
        p.ellipse((x-48, y-48, x+48, y+48), outline=(57, 58, 62), width=2)
        if i == 3:
            p.arc((x-22, y-22, x+22, y+22), -60, 240, ink, 5)
            p.line((x, y-27, x, y), ink, 5)
        elif i == 2:
            for a in np.arange(3)*2*np.pi/3:
                u, v = x+14*np.cos(a), y+14*np.sin(a)
                p.ellipse((u-9, v-9, u+9, v+9), fill=ink)
        else:
            p.ellipse((x-18, y-18, x+18, y+18), outline=ink, width=3)
            if i == 0:
                p.ellipse((x-8, y-25, x+27, y+9), fill=(30, 31, 34))
            elif i == 1:
                p.line((x, y-12, x, y, x+11, y+6), ink, 3)
            elif i == 4:
                p.text((x, y), "A", font=ImageFont.load_default(size=24), fill=ink, anchor="mm")
            else:
                p.line((x-14, y+16, x+15, y-16), ink, 3)
        for j in (-1, 0, 1):
            k = x+20*j
            p.ellipse((k-4, 40, k+4, 48), fill=(110, 183, 255) if i == 2 and j < 1 else (69, 70, 74))
    for name, img, shade in [("controls", image, .83),
                             ("mark", Image.new("RGB", (320, 112), (240, 240, 235)), .18)]:
        if name == "mark":
            ImageDraw.Draw(img).text((160, 55), "levoit", font=ImageFont.load_default(size=88),
                                     anchor="mm", fill=(150, 153, 155))
        key = "hd_purifier_" + name
        _mat(spec, key, [1]*4, texture=_img_tex(spec, key, np.asarray(img)), specular=shade, shininess=.85)
    _quad(spec, b, "air_controls", (-.066, .128, .4073), (0, -.256, 0), (.047, 0, 0), "hd_purifier_controls")
    _quad(spec, b, "air_logo", (-.09112, .026, .355), (0, -.052, 0), (0, 0, .018), "hd_purifier_mark")


def build_purifier(spec, w):
    _mat(spec, "hd_abs", [.94, .94, .922, 1], specular=.26, shininess=.65)
    _mat(spec, "hd_smoked", [.118, .122, .133, 1], specular=.72, shininess=.9)
    b = _local(w.b.add_body(name="air_purifier", pos=[1.014, -.139, 0]))
    b.box(-.091, .09, -.164, .164, 0, .407, name="purifier_contact")
    # The motor housing and the projecting filter door have separate return
    # radii. A dark inlet is exposed between them around both sides.
    _shell(spec, b, "housing", "hd_abs", [
        (6, -50, 84, 157, 16), (10, -56, 89, 163, 22), (16, -57, 90, 164, 23),
        (393, -57, 90, 164, 23), (401, -57, 88, 162, 22), (405, -57, 84, 158, 20),
        (406, -57, 79, 153, 17), (406, 8, 9, 1, .3)])
    _shell(spec, b, "door", "hd_abs", [
        (12, -91, -65, 164, 12), (390, -91, -65, 164, 12),
        (398, -90, -63, 163, 12), (403, -87, -54, 161, 14),
        (406, -80, -52, 154, 12), (406, -65, -63, 1, .6)], front_open=True)
    b.box(-.085, -.050, -.149, .149, .010, .393, "yr_shadow", "vis")
    for side in (-1, 1):
        b.box(-.091, -.083, side*.126, side*.152, .012, .390, "hd_abs", "vis")
        b.box(-.039, .052, side*.109, side*.146, 0, .009, "yr_charcoal", "vis")
    _grille(spec, b)
    _shell(spec, b, "skirt", "hd_abs", [(2, -94, 86, 165, 21), (5, -94, 86, 165, 21),
                                          (9, -90, 84, 161, 20), (9, -1, 1, 2, .8)])
    _shell(spec, b, "rim", "hd_smoked", [(405, -76, 78, 150, 18), (407, -75, 77, 149, 17),
                                           (407, 0, 1, 1, .3)])
    _controls(spec, b)
    b.box(-.011, .066, -.138, .138, .4071, .4073, "yr_shadow", "vis")
    for x in np.linspace(-.011, .066, 8):
        b.box(x, x+.0016, -.138, .138, .4073, .411, "hd_smoked", "vis")
    for y in np.linspace(-.138, .138, 6):
        b.box(-.011, .067, y-.0009, y+.0009, .4073, .411, "hd_smoked", "vis")

    strip = Body(w, "bunk_power_strip", (1.092, -.409, .118))
    strip.box(1.074, 1.110, -.437, -.381, .017, .219, "hd_abs", "col")
    for z in (.046, .094, .142, .19):
        for y in (-.416, -.402):
            strip.box(1.073, 1.074, y-.0012, y+.0012, z-.004, z+.004, "yr_shadow", "vis")
        strip.cyl((1.073, -.409, z-.012), (1.074, -.409, z-.012), .0026, "yr_shadow", "vis")
    strip.box(1.034, 1.074, -.43, -.39, .07, .112, "hd_abs", "vis")
    points = np.array([(1.043, -.395, .081), (1.043, -.365, .038), (1.066, -.335, .018),
                       (1.11, -.297, .018), (1.127, -.25, .026), (1.103, -.21, .054)])
    for start, end in zip(points, points[1:]):
        strip.cyl(start, end, .0035, "hd_abs", "vis")
