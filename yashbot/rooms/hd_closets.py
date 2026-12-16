"""Measured storage runs, in the scan frame (+y toward the window).

The fronts follow dresser_front.jpg (two doors above two drawers). Door travel,
drawer slides and masses are estimates. The hanger and drape profiles adapt
EECS Time's unit-triple/modules/closet.js to the colors and spacing in the
walkthrough. Hanging clothes are fixed objects with individual contact boxes.
"""
from math import radians, sin

import mujoco
import numpy as np

from .hd_storage import build_storage
from .hd_garments import folded_shirt, hang_clothes, hanging_towel
from .hd_cart import build_cart
from .hd_entry import ENTRY_RIGHT
from .hd_toiletries import _Item, _pump
from .yash_room import ROD_Y, ROD_Z, SHELF_Z, _soft
from .yash_room_common import (ALCOVE, CLOSET_CLOTHES, CLOSET_Y, CORNER_BAG, LEFT_DRESSER,
                               RIGHT_DRESSERS, SOFFIT_Z, TOWELS, X0, X1, Y0, Body)


def _pull(b, x, y, z, vertical):
    """Leave a 30 mm finger gap behind the grip. The target travels with it."""
    axis = np.array([0, 0, 0.055] if vertical else [0.075, 0, 0])
    center = np.array([x, y + 0.039, z])
    for foot in (center - axis, center + axis):
        b.cyl(foot - [0, 0.039, 0], foot, 0.007, "yr_brushed", "col", mass=0.025)
    b.cyl(center - axis, center + axis, 0.009, "yr_wood", "col", mass=0.06, name=b.b.name + "_pull")
    b.site(b.b.name + "_handle", center, 0.009)


def _dresser(w, name, x0, x1, height):
    f, r, mid = CLOSET_Y, CLOSET_Y - 0.50, (x0 + x1) / 2
    cabinet = Body(w, name, origin=(mid, (f + r) / 2, 0))
    a, b = x0 + 0.021, x1 - 0.021
    for left, right in ((x0, a), (b, x1)):
        cabinet.box(left, right, r, f, 0, height - 0.024, "yr_wood", "col")
    cabinet.box(x0, x1, r, f, height - 0.024, height, "yr_wood", "col")
    cabinet.box(a, b, r, f - 0.035, 0, 0.04, "yr_maple_dark", "col")
    cabinet.box(a, b, r, r + 0.012, 0.04, height - 0.024, "yr_wood", "col")
    cabinet.box(a, b, r + 0.012, f, 0.38, 0.40, "yr_wood", "col")
    for i, lo in enumerate((0.044, 0.212)):
        hi = lo + 0.162
        tag = f"{name}_drawer_{i}"
        drawer = Body(cabinet, tag, origin=(mid, f, lo))
        drawer.b.add_joint(name=tag + "_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
                           axis=[0, 1, 0], range=[0, 0.33], damping=6, frictionloss=1.8)
        # Separate base and walls leave the inside usable even when fully extended.
        drawer.box(a + 0.003, b - 0.003, f - 0.021, f, lo, hi, "yr_wood", "col", mass=0.85)
        drawer.box(a + 0.01, b - 0.01, r + 0.04, f - 0.021, lo, lo + 0.01, "yr_wood", "col", mass=1.1)
        drawer.box(a + 0.01, b - 0.01, r + 0.04, r + 0.052, lo + 0.01, hi - 0.03, "yr_wood", "col", mass=0.45)
        for x in (a + 0.01, b - 0.022):
            drawer.box(x, x + 0.012, r + 0.052, f - 0.021, lo + 0.01, hi - 0.03, "yr_wood", "col", mass=0.42)
        _pull(drawer, mid, f, hi - 0.055, False)
    for i, (pin, side) in enumerate(((a + 0.004, 1), (b - 0.004, -1))):
        tag = f"{name}_door_{i}"
        door = Body(cabinet, tag, origin=(pin, f, 0.404))
        # Stop short of 90° so opposing grips on neighboring chests can pass.
        door.b.add_joint(name=tag + "_hinge", type=mujoco.mjtJoint.mjJNT_HINGE,
                         axis=[0, 0, side], range=[0, radians(80)], damping=0.30, frictionloss=0.12)
        door.box(pin, mid - side * 0.003, f - 0.020, f, 0.404, height - 0.028, "yr_wood", "col", mass=1.25)
        _pull(door, mid - side * 0.035, f, 0.625, True)


def _wardrobe(spec, w, side, x0, x1):
    closet = Body(w, "closet_" + side)
    front = CLOSET_CLOTHES["front"]
    closet.box(x0, x1, Y0, front, SHELF_Z - 0.022, SHELF_Z, "yr_white", "col")
    closet.box(x0, x1, front - 0.02, front, SHELF_Z - 0.042, SHELF_Z - 0.022, "yr_trim", "col")
    closet.cyl((x0, ROD_Y, ROD_Z), (x1, ROD_Y, ROD_Z), 0.013, "yr_chrome", "col")
    for x, inward in ((x0, 1), (x1, -1)):
        closet.cyl((x, ROD_Y, ROD_Z), (x + inward * 0.008, ROD_Y, ROD_Z), 0.029, "yr_brushed", "vis")
    hang_clothes(spec, closet, side)


def _dresser_top(spec, w):
    # The folded stack and toiletries sit below the short shirts, clear of
    # the fridge door and outside the travel of the drawers (walkthrough 10.9 s).
    z = LEFT_DRESSER["h"]
    for i, color in enumerate(("charcoal", "white_cloth", "red")):
        x = -0.861 + 0.008 * sin(i)
        folded_shirt(spec, w, i, color, x, -1.74, z + .054*i)
    _pump(_Item(spec, w, "dresser_lotion", -1.066, -1.624, z, 1.3),
          0, "hd_pack_ivory", "hd_pack_blue", 160)
    tonic = _Item(spec, w, "dresser_tonic", -1.154, -1.683, z, 1.65)
    tonic.shell([(0, 1, 1), (0, 21, 21), (3, 26, 26), (90, 26, 26), (98, 24, 24),
                 (102, 15, 15), (104, 1, 1)], "yr_black", label=(3, 33, 91))
    tonic.cap(102, 26, 18, "yr_black_matte", flutes=True)
    tonic.contact(.025, .025, .128)
    stick = _Item(spec, w, "dresser_deodorant", -1.235, -1.585, z, 1.2)
    stick.shell([(0, 1, 1), (0, 17, 26), (5, 19, 30), (80, 20, 32), (87, 18, 31),
                 (88, 1, 1)], "yr_red", power=3, label=(7, 4, 79))
    stick.shell([(85, 20, 32), (112, 21, 33), (123, 17, 29), (125, 1, 1)], "yr_clear_bin", power=3)
    stick.contact(.020, .031, .125)


def _mirrors(spec, w):
    """Opposed side-wall mirrors and stainless return rails (10.22 s and 43.16 s)."""
    for side, wall, direction in (("loft", X0, 1), ("bunk", X1, -1)):
        center = (TOWELS["y0"] + TOWELS["y1"])/2
        p = wall + .011*direction
        mirror = Body(w, side + "_mirror", (wall, center, 1.487))
        mirror.box(wall, p, center-.235, center+.235, 1.135, 1.839, "yr_brushed", "col")
        mirror.box(p, p+.004*direction, center-.231, center+.231, 1.139, 1.835,
                   "yr_mirror", "col", name=side + "_mirror_glass")
        for offset in (-.165, .165):
            for height in (1.138, 1.836):
                y = center + offset
                mirror.box(p, p+.006*direction, y-.011, y+.011, height-.005, height+.005,
                           "yr_chrome", "vis")
        x = wall + .060*direction
        z = TOWELS["z1"] - .08
        rail = Body(w, side + "_towel_bar", (x, center, z))
        rail.cyl((x, center-.238, z), (x, center+.238, z), .010, "yr_brushed", "col",
                 name=side + "_towel_rail")
        for y, turn in ((center-.238, -1), (center+.238, 1)):
            # Brushed round escutcheons, ferrule and a continuous bent tube.
            y += turn*.024
            for start, end, radius, mat in [(0, .005, .036, "yr_brushed"),
                                            (.005, .011, .030, "yr_chrome"),
                                            (.011, .036, .010, "yr_brushed")]:
                rail.cyl((wall+direction*start, y, z), (wall+direction*end, y, z), radius, mat, "col")
            theta = np.linspace(0, np.pi/2, 10)
            pts = [(wall+direction*(.036+.024*np.sin(t)), y+turn*.024*(np.cos(t)-1), z) for t in theta]
            for a, b in zip(pts, pts[1:]):
                rail.cyl(a, b, .010, "yr_brushed", "vis")
            rail.cyl(pts[0], pts[-1], .011, name=side + "_rail_return_" + str(turn))
        if side == "loft":
            hanging_towel(spec, w, 0, "gray_cloth", x, -1.106, z, .145)
            hanging_towel(spec, w, 1, "charcoal", x, -.872, z, .186)
        else:
            hanging_towel(spec, w, 2, "gray_cloth", x, -1.104, z, .24)


def _cart(spec, w):
    b = Body(w, "corner_duffel")
    _soft(spec, b, (1.932, -1.43, 0.21), (0.108, 0.27, 0.21), "yr_black_cloth", e=0.55)
    _soft(spec, b, (1.956, -1.25, 0.42), (0.07, 0.09, 0.10), "yr_white_cloth", e=0.7, name="duffel_towel")
    b.box(CORNER_BAG["x0"], 2.04, -1.69, CORNER_BAG["y1"], 0, CORNER_BAG["h"])
    build_cart(spec, w)


def build_closets(spec, w):
    _wardrobe(spec, w, "left", X0, ALCOVE["left"])
    _wardrobe(spec, w, "right", ALCOVE["right"], X1)
    panel = Body(w, "closet_right_partition")
    panel.box(ENTRY_RIGHT, ALCOVE["right"], Y0, ALCOVE["y"], 0, SOFFIT_Z, "yr_white", "col")
    panel.box(ENTRY_RIGHT, ALCOVE["right"], ALCOVE["y"], ALCOVE["y"] + 0.01, 0, 0.10, "yr_cove", "col")
    _dresser(w, "dresser_left", LEFT_DRESSER["x0"], LEFT_DRESSER["x1"] - 0.004, LEFT_DRESSER["h"])
    rd = RIGHT_DRESSERS
    mid = (rd["x0"] + rd["x1"]) / 2
    _dresser(w, "dresser_center", rd["x0"] + 0.003, mid - 0.003, rd["h"])
    _dresser(w, "dresser_right", mid + 0.003, rd["x1"], rd["h"])
    _dresser_top(spec, w)
    build_storage(spec, w)
    _mirrors(spec, w)
    _cart(spec, w)
