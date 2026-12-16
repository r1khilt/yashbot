"""Shelf stock, reconstructed from the opening pan of IMG_2639.mov.

The shapes, colors and arrangement follow the video. Most type is illegible,
so shelf_print.webp supplies illustrative packaging, one print per atlas tile.
Use metres for placement, millimetres for the small molded profiles.
"""
from functools import cache
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .yash_room import MESH, _local, _mat, _quad
from .yash_room_common import Body


@cache
def _print():
    with Image.open(Path(__file__).resolve().parents[2] / "assets/dorm_hd/shelf_print.webp") as im:
        return im.width, im.height, im.convert("RGB").tobytes()


class _Item:
    """Mesh components and contact primitives in one object's local frame."""

    def __init__(self, spec, parent, name, x, y, z, yaw=0, loose=False):
        self.spec = spec
        self.body = Body(parent, name, (x, y, z), quat=[cos(yaw/2), 0, 0, sin(yaw/2)])
        if loose:
            self.body.b.add_freejoint(name=name + "_free")
        self.local = _local(self.body.b)
        self.part = 0

    def mesh(self, rings, material, uv=None):
        """Stitch consecutive rings into triangle strips, winding outward."""
        count, n, _ = rings.shape
        a = np.arange(n*(count-1)).reshape(-1, n)
        b = np.roll(a, -1, axis=1)
        faces = np.stack([a, b, a+n, b, b+n, a+n], axis=-1)
        key = f"{self.body.b.name}_part_{self.part}"
        self.part += 1
        self.spec.add_mesh(name=key, uservert=rings.ravel() / 1000, userface=faces.ravel(),
                           usertexcoord=uv.ravel() if uv is not None else [],
                           inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        self.local._add("vis", material, key, True, None, type=MESH, meshname=key)

    def shell(self, sections, mat, *, power=2, label=None, flutes=False, fabric=False):
        """Horizontal cross sections (height, depth radius, width radius, optional offsets)."""
        t = np.linspace(-pi, pi, 128 if flutes else 56, endpoint=False)
        xy = np.array([np.cos(t), np.sin(t)])
        xy /= np.sum(abs(xy)**power, axis=0)**(1/power)
        if flutes:
            xy *= 1 + 0.018 * np.cos(t*48)
        rings = []
        for z, rx, ry, *offset in sections:
            x, y = offset or (0, 0)
            rings.append(np.column_stack([x + rx*xy[0], y + ry*xy[1], np.full(len(t), z)]))
        rings = np.array(rings)
        if fabric:
            x, y, z = rings.transpose(2, 0, 1)
            x += 2.4 * np.sin(0.084*y+0.017*z) + 1.7 * np.cos(0.13*z+0.023*y)
            z += 0.020*z * np.sin(0.046*y+0.003*x)
        uv = None
        if label is not None:
            # Project the artwork on the front of the mold. Around the back,
            # continue the base color from the blank edges of the print.
            tile, bottom, top = label
            u = np.broadcast_to(np.clip(0.5 + t/2.04, 0.015, 0.985), rings.shape[:2])
            v = np.clip((top - rings[:, :, 2]) / (top - bottom), 0.015, 0.985)
            uv = np.stack([u + tile % 4, v + tile // 4], axis=-1) * 0.25
            mat = "hd_pack_print"
        self.mesh(rings, mat, uv)

    def trim(self, points, radii, mat):
        """Sweep cord, straps or a molded grip along a curved path."""
        p = np.array(points, dtype=float)
        for _ in range(2):
            # Chaikin smoothing with fixed ends.
            pairs = p[:-1, None] + np.diff(p, axis=0)[:, None] * np.array([[.25], [.75]])
            p = np.vstack((p[0], pairs.reshape(-1, 3), p[-1]))
        normal = np.gradient(p, axis=0)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        axis = np.eye(3)[np.max(abs(normal), axis=0).argmin()]
        a = np.cross(normal, axis)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = np.cross(normal, a)
        t = np.arange(12) * pi / 6
        rings = p[:, None] + radii[0]*a[:, None]*np.cos(t[:, None]) + radii[1]*b[:, None]*np.sin(t[:, None])
        self.mesh(np.concatenate([0.99*p[:1, None]+.01*rings[:1], rings, 0.99*p[-1:, None]+.01*rings[-1:]]), mat)

    def cap(self, z, height, radius, mat, *, flutes=False):
        top = z + height
        self.shell([(z, 0.2, 0.2), (z, radius-1, radius-1), (z+1, radius, radius),
                    (top-1, radius, radius), (top, radius-1, radius-1), (top, 0.2, 0.2)], mat, flutes=flutes)

    def contact(self, rx, ry, h, mass=0.22):
        self.local.box(-rx, rx, -ry, ry, 0, h, mass=mass)


def _pump(bottle, tile, body, cap, height):
    w = 40 if tile == 0 else 32
    bottle.shell([(0, 1, 1), (0, 19, w-6), (4, 24, w), (19, 25, w+1), (78, 27, w+2),
                  (height-46, 25, w), (height-31, 24, w-1), (height-20, 22, w-4),
                  (height-10, 18, w-11), (height-4, 16, 20), (height, 12, 13), (height, 1, 1)],
                 body, label=(tile, 12, height-15))
    bottle.cap(height-2, 19, 16, cap, flutes=True)
    bottle.cap(height+17, 13, 6, body)
    bottle.cap(height+26, 8, 14, body)
    bottle.trim([(0, 0, height+30), (2, 14, height+30), (4, 27, height+29),
                 (6, 34, height+26), (7, 35, height+23)], (3.5, 8), body)
    bottle.contact(0.025, w/1000, height/1000)
    bottle.local.cyl((0, 0, height/1000), (0, 0, (height+32)/1000), 0.014)


def _tube(tube, tile, height, cap, lean):
    tube.cap(0, 22, 19, cap)
    tube.cap(6, 1.2, 19.5, "yr_closer")
    # Laminated tube flattens to a crimped seam, tilted toward its neighbor.
    tube.shell([(21, 13, 13), (24, 19, 20), (30, 21, 23), (54, 19, 27, 0, lean*.25),
                (height*.7, 11, 30, 0, lean*.6), (height-10, 2.5, 32, 0, lean),
                (height-6, 0.8, 32, 0, lean), (height, 0.8, 32, 0, lean), (height, 0.2, 0.2, 0, lean)],
               cap, label=(tile, 23, height-8))
    tube.contact(0.018, 0.028, height/1000)


def _trays(spec, shelf, z):
    # Cream vanity tray, one large lotion pump and two flattened travel tubes.
    left = _Item(spec, shelf, "shelf_tray_0", -0.568, -1.927, z)
    left.shell([(0, 1, 1), (0, 80, 97), (3, 88, 105), (9, 91, 108), (32, 95, 112),
                (35, 94, 111), (35, 91, 108), (31, 90, 107), (10, 85, 102), (7, 81, 98),
                (7, 1, 1)], "hd_pack_ivory", power=6)
    left.shell([(5, 89, 106), (6, 90, 107), (10, 92, 109), (12, 91, 108)], "yr_alu", power=6)
    left.contact(.09, .108, .007)
    for side in (-1, 1):
        left.local.box(side*.088, side*.094, -.103, .103, .007, .034)
        left.local.box(-.085, .085, side*.104, side*.110, .007, .034)
    _pump(_Item(spec, left.body, "tray_lotion_0", -.595, -1.949, z+.007, .38),
          0, "hd_pack_ivory", "hd_pack_olive", 202)
    _tube(_Item(spec, left.body, "tray_cleanser", -.521, -1.986, z+.007, .12), 1, 123, "hd_pack_blue", -7)
    _tube(_Item(spec, left.body, "tray_gel_0", -.536, -1.884, z+.007, -.40), 2, 144, "yr_black", 16)

    # Smoked, translucent shower caddy. Molded lip and handle, open center.
    right = _Item(spec, shelf, "shelf_tray_1", -.570, -1.528, z)
    right.shell([(0, 1, 1), (0, 74, 91), (4, 78, 95), (9, 80, 97), (94, 94, 110), (96, 97, 113),
                 (101, 97, 113), (103, 94, 110), (101, 91, 107), (9, 77, 94), (5, 74, 91), (5, 1, 1)],
                "yr_clear_bin", power=7)
    right.shell([(94, 95, 111), (97, 98, 114), (101, 98, 114), (103, 95, 111)], "yr_liner_edge", power=7)
    right.trim([(-15, -111, 89), (-27, -110, 134), (-45, -104, 191), (-66, -85, 244),
                (-68, -47, 252), (-68, 60, 252), (-62, 91, 244), (-40, 106, 192),
                (-28, 110, 128), (-15, 111, 89)], (3, 11), "yr_liner_edge")
    right.contact(.08, .097, .005)
    for side in (-1, 1):
        right.local.box(side*.085, side*.09, -.104, .104, .005, .102)
        right.local.box(-.085, .085, side*.101, side*.106, .005, .102)
    _quad(spec, right.local, "caddy_tag", (.083, -.065, .017), (0, .049, 0), (.009, 0, .054),
          "hd_pack_print", uv=((.757, .992), (.993, .992), (.993, .758), (.757, .758)))
    _tube(_Item(spec, right.body, "tray_scrub", -.619, -1.575, z+.005, .17), 4, 221, "yr_black", -12)
    wash = _Item(spec, right.body, "tray_wash", -.595, -1.478, z+.005, .14)
    wash.shell([(0, 1, 1), (0, 20, 26), (6, 27, 32), (36, 28, 35), (105, 25, 31),
                (161, 31, 37), (175, 31, 37), (183, 28, 32), (192, 13, 16), (192, 1, 1)],
               "yr_black", label=(5, 60, 184))
    wash.cap(190, 28, 19, "hd_pack_orange", flutes=True)
    wash.contact(.028, .032, .21)
    tonic = _Item(spec, right.body, "tray_serum", -.524, -1.535, z+.005, -.25)
    tonic.shell([(0, 1, 1), (0, 23, 23), (4, 25, 25), (133, 25, 25), (138, 23, 23),
                 (144, 16, 16), (145, 10, 10), (145, 1, 1)], "yr_black", label=(3, 54, 130))
    tonic.cap(143, 18, 13, "yr_black", flutes=True)
    tonic.cap(159, 22, 8, "yr_black")
    tonic.contact(.025, .025, .18)
    for i, (y, color, lean) in enumerate(((-1.609, "hd_pack_blue", .03), (-1.447, "hd_pack_ivory", -.04))):
        brush = _Item(spec, right.body, f"tray_brush_{i}", -.544, y, z+.005)
        brush.trim([(0, 0, 2), (2, 0, 42), (3, 1, 110), (6, lean*90, 160),
                    (8, lean*170, 185), (7, lean*170, 218)], (5, 3.5), color)
        for j in range(5):
            brush.local.cyl((.007, lean*.17, .19+j*.005), (.016, lean*.17, .19+j*.005), .0023, "yr_white", "vis")
        brush.contact(.007, .006, .216)


def _supplies(spec, world, shelf, z):
    # Molded detergent jug. The open loop is part of the silhouette, with
    # a finger-width opening between the handle and the side of the jug.
    jug = _Item(spec, shelf, "shelf_detergent", -.615, -1.929, z, -.04)
    jug.shell([(0, 1, 1), (0, 42, 50), (7, 49, 59), (21, 50, 61), (44, 51, 60),
               (99, 48, 47, 0, 9), (154, 43, 46, 0, 12), (177, 39, 42, 0, 13),
               (193, 31, 31, 0, 2), (195, 1, 1)], "yr_red", label=(7, 9, 182))
    jug.trim([(0, -34, 21), (0, -63, 30), (0, -82, 48), (0, -89, 84),
              (0, -81, 125), (0, -60, 153), (0, -27, 171), (0, -13, 170)], (12, 15), "hd_pack_red")
    jug.cap(193, 34, 31, "hd_pack_blue", flutes=True)
    jug.local.cyl((0, 0, .192), (0, 0, .228), .031)
    jug.contact(.048, .058, .19)
    jug.local.cyl((0, -.079, .04), (0, -.079, .14), .014)
    _pump(_Item(spec, shelf, "shelf_pump", -.605, -1.788, z, -.10), 8, "yr_black", "yr_black", 236)

    mist = _Item(spec, shelf, "shelf_mist", -.505, -2.002, z, .38)
    mist.shell([(0, 1, 1), (0, 20, 20), (5, 22, 22), (131, 22, 22), (138, 19, 19),
                (143, 10, 10), (144, 1, 1)], "yr_brass", label=(13, 12, 129))
    mist.cap(142, 20, 13, "hd_pack_ivory", flutes=True)
    mist.cap(161, 15, 9, "hd_pack_ivory")
    mist.contact(.022, .022, .174)
    wax = _Item(spec, shelf, "shelf_wax", -.525, -1.851, z, .18)
    wax.shell([(0, .1, .1), (0, 37, 37), (4, 42, 42), (44, 44, 44), (44, .1, .1)],
              "yr_white", label=(9, 2, 44))
    wax.cap(44, 12, 45, "yr_black", flutes=True)
    wax.contact(.043, .043, .056)

    for name, parent, x, y, yaw, tile, loose in (
        ("shelf_stick", shelf, -.543, -1.683, .26, 13, False),
        ("shelf_deodorant", world, -.53, -1.565, -.18, 10, True),
    ):
        stick = _Item(spec, parent, name, x, y, z, yaw, loose)
        stick.shell([(0, .1, .1), (0, 18, 31), (4, 21, 35), (12, 21, 35),
                     (20, 19, 32), (49, 19, 32), (111, 21, 36), (116, 20, 35),
                     (116, 1, 1)], "yr_white", label=(tile, 15, 112))
        stick.shell([(115, .1, .1), (115, 21, 36), (117, 22, 36), (140, 21, 35),
                     (146, 19, 33), (149, 14, 27), (151, .1, .1)], "yr_black")
        stick.contact(.021, .035, .146)

    spray = _Item(spec, world, "shelf_spray", -.552, -1.465, z, -.44, loose=True)
    spray.shell([(0, .1, .1), (0, 26, 26), (4, 29, 29), (148, 29, 29), (156, 27, 27),
                 (167, 19, 19), (169, 1, 1)], "yr_brushed", label=(11, 6, 149))
    spray.cap(1, 3, 29.5, "yr_brushed")
    spray.cap(155, 38, 26, "hd_pack_lemon")
    spray.cap(193, 7, 17, "hd_pack_lemon")
    spray.local.cyl((0, 0, 0), (0, 0, .196), .029, mass=.18)


def _top(spec, shelf, z):
    cleaner = _Item(spec, shelf, "shelf_cleaner", -.583, -1.963, z, .25)
    cleaner.shell([(0, 1, 1), (0, 27, 41), (6, 34, 46), (47, 34, 45),
                   (74, 32, 43), (117, 21, 28, 0, 11), (152, 16, 17, 0, 11),
                   (201, 13, 15), (201, 1, 1)], "yr_royal", label=(12, 3, 105))
    cleaner.cap(199, 18, 19, "hd_pack_blue", flutes=True)
    cleaner.trim([(0, 25, 225), (0, 11, 227), (0, -10, 231), (0, -35, 236),
                  (0, -54, 236)], (12, 18), "hd_pack_blue")
    cleaner.trim([(0, -19, 225), (0, -27, 214), (0, -32, 200), (0, -45, 186)], (4, 8), "hd_pack_blue")
    cleaner.local.cyl((0, -.064, .236), (0, -.047, .236), .012, "hd_pack_blue", "col")
    cleaner.contact(.033, .042, .217)
    _pump(_Item(spec, shelf, "shelf_lotion", -.534, -1.853, z, .09),
          0, "hd_pack_ivory", "hd_pack_olive", 239)

    # A soft case with rippled sides, bound top seam and two drooping handles.
    case = _Item(spec, shelf, "shelf_duffel", -.568, -1.608, z)
    case.shell([(0, 1, 1), (0, 73, 152), (8, 81, 168), (22, 86, 171), (55, 90, 172),
                (74, 87, 174), (97, 85, 171), (128, 83, 167), (152, 79, 166),
                (170, 67, 152), (182, 48, 141), (184, 1, 1)], "yr_black_cloth",
               label=(14, 20, 174), power=5, fabric=True)
    case.shell([(5, 84, 170), (8, 86, 172), (19, 90, 174)], "yr_black_cloth", power=5)
    for side in (-1, 1):
        case.trim([(74*side, -94, 153), (87*side, -93, 126), (96*side, -86, 85),
                   (99*side, -60, 53), (101*side, -26, 39), (101*side, 12, 36),
                   (100*side, 60, 50), (98*side, 80, 75), (88*side, 91, 128),
                   (74*side, 94, 156)], (10, 2.3), "yr_black_cloth")
        case.trim([(side*3, -164, 151), (side*3, -141, 183), (side*3, -100, 186),
                   (side*3, 80, 186), (side*3, 138, 182), (side*3, 165, 151)], (2.7, 2.2), "yr_charcoal")
    case.local.box(-.007, .007, -.118, -.084, .185, .190, "yr_brushed", "vis")
    case.contact(.085, .169, .176)


def build_toiletries(spec, w, shelf, levels):
    width, height, pixels = _print()
    spec.add_texture(name="shelf_print", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     width=width, height=height, nchannel=3).data = pixels
    _mat(spec, "hd_pack_print", [1]*4, texture="shelf_print", specular=.32, shininess=.5)
    for name, rgb in (("ivory", (.97, .95, .89)), ("olive", (.25, .35, .22)), ("blue", (.08, .25, .51)),
                      ("red", (.82, .21, .13)), ("orange", (.99, .53, .15)), ("lemon", (.98, .85, .22))):
        _mat(spec, "hd_pack_"+name, [*rgb, 1], specular=.4, shininess=.5)
    _trays(spec, shelf, levels[0])
    _supplies(spec, w, shelf, levels[1])
    _top(spec, shelf, levels[2])
