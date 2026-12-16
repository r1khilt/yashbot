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
from .hd_garments import hang_clothes
from .hd_entry import ENTRY_RIGHT, _bottle
from .yash_room import ROD_Y, ROD_Z, SHELF_Z, _ell, _soft
from .yash_room_common import (ALCOVE, CART, CLOSET_CLOTHES, CLOSET_Y, CORNER_BAG, LEFT_DRESSER,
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
        shirt = Body(w, f"folded_shirt_{i}", (x, -1.74, z + 0.054*i))
        _soft(spec, shirt, (x, -1.74, z + 0.027 + 0.054*i), (0.13, 0.175, 0.027), "yr_" + color,
              e=0.32, yaw=0.07 * sin(i), role="col")
    _bottle(w, "dresser_lotion", -1.066, -1.644, z, 0.039, 0.183, "cream", "white")
    _bottle(w, "dresser_tonic", -1.18, -1.75, z, 0.029, 0.108, "black_matte", "brushed")
    _bottle(w, "dresser_deodorant", -1.218, -1.611, z, 0.032, 0.116, "red", "cream")


def _towel_bar(spec, w):
    y0, y1, z = TOWELS["y0"], TOWELS["y1"], TOWELS["z1"] - 0.08
    m = Body(w, "closet_mirror")
    m.box(X0, X0 + 0.008, y0 + 0.06, y1 - 0.06, 1.12, 1.78, "yr_brushed", "col")
    m.box(X0 + 0.008, X0 + 0.011, y0 + 0.07, y1 - 0.07, 1.13, 1.77, "yr_mirror", "col")
    b = Body(w, "towel_bar")
    x = X0 + 0.06
    b.cyl((x, y0 + 0.02, z), (x, y1 - 0.02, z), 0.010, "yr_chrome", "col")
    for y in (y0 + 0.02, y1 - 0.02):
        b.cyl((X0, y, z), (x, y, z), 0.012, "yr_chrome", "col")
    for i, (y, low, mat) in enumerate(((-1.11, 0.36, "yr_gray_cloth"), (-0.87, 0.50, "yr_charcoal"))):
        _soft(spec, b, (x, y, (z + 0.02 + low) / 2), (0.021, 0.113, (z + 0.02 - low) / 2),
              mat, e=0.25, name=f"hanging_towel_{i}")
        b.box(x - 0.02, x + 0.02, y - 0.11, y + 0.11, low, z + 0.02)


def _cart(spec, w):
    b = Body(w, "corner_duffel")
    _soft(spec, b, (1.97, -1.43, 0.21), (0.14, 0.27, 0.21), "yr_black_cloth", e=0.55)
    _soft(spec, b, (1.98, -1.25, 0.42), (0.07, 0.09, 0.10), "yr_white_cloth", e=0.7, name="duffel_towel")
    b.box(CORNER_BAG["x0"], X1, -1.69, CORNER_BAG["y1"], 0, CORNER_BAG["h"])
    c = Body(w, "cart")
    x0, x1, y0, y1 = CART["x0"], CART["x1"], CART["y0"], CART["y1"]
    for x in (x0 + 0.02, x1 - 0.02):
        for y in (y0 + 0.02, y1 - 0.02):
            c.cyl((x, y, 0.03), (x, y, CART["h"] - 0.04), 0.009, "yr_cart", "col")
            _ell(c, (x, y, 0.025), 0.025, "yr_chair_black", "col")
    for i, z in enumerate((0.12, 0.42, CART["h"] - 0.06)):
        c.box(x0, x1, y0, y1, z, z + 0.012, "yr_cart", "col", name=f"cart_level_{i}")
        for y in (y0, y1):
            c.cyl((x0, y, z + 0.04), (x1, y, z + 0.04), 0.004, "yr_cart", "col")
    c.box(x0 + 0.03, x1 - 0.03, y0 + 0.03, y1 - 0.03, CART["h"] - 0.048, CART["h"], "yr_tray", "col",
          name="cart_tray")
    _soft(spec, c, (1.83, -0.99, 0.22), (0.18, 0.092, 0.09), "yr_khaki", e=0.4, name="cart_bag")
    c.box(1.65, 2.01, -1.08, -0.90, 0.132, 0.31)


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
    _towel_bar(spec, w)
    _cart(spec, w)
