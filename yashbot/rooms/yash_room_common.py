"""Shared measurements and parametric parts of our dorm room, used by both versions of it:
yash_room (clean parametric geometry) and yash_room_scan (the phone scan).

Everything is in MuJoCo world coordinates (m): +x toward the bunk wall, +y toward the window, z up,
interior centered on the origin, floor at z = 0. The numbers come from plan / height slices of the
scan (assets/yash_room/, imported by tools/import_scan.py).

The parametric parts (door, mini fridge + microwave, light switch + ceiling fixture, hamper, trash
bin, laundry, trash bag) use materials by name; part_materials(spec, mat) defines them with the
room's own material factory, so each room can light them its own way.
"""
from math import radians

import mujoco
import numpy as np

from ..spec import look_at_quat

BOX, CYL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
SPHERE, ELLIPSOID, PLANE = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_PLANE
HINGE = mujoco.mjtJoint.mjJNT_HINGE

# ---------------------------------------------------------------------------- measured layout
# interior wall planes, ceiling (from plan / height slices of the scan)
X0, X1, Y0, Y1 = -2.12, 2.12, -2.075, 2.07
CEIL_Z = 2.87                      # main ceiling
SOFFIT_Z = 2.40                    # dropped ceiling over the entry/closet run and the window head
SOFFIT_Y = (-1.38, 1.86)
BEAMS_X, BEAM_W, BEAM_Z = (-1.17, -0.27, 0.25, 1.15), 0.14, 2.53   # beams running along y
WINDOW = dict(x0=-1.25, x1=1.20, z0=0.86, z1=2.40, sill_y=1.86)

# door alcove between the closet runs; the leaf sits in the entry wall plane, room face at DOOR["y"].
# the alcove's side walls are the closet runs' end walls (left one holds open shelving facing the
# alcove); their room faces stand at y = ALCOVE["y"], 14 cm proud of the dresser fronts (CLOSET_Y)
ALCOVE = dict(x0=-0.38, x1=0.565, y=-1.38, left=-0.70, right=0.80)
CLOSET_Y = -1.52
DOOR = dict(x0=-0.355, x1=0.50, y=-2.07, t=0.045, h=2.345, knob_z=0.96)
# the fridge stands 5 mm off the entry wall, so the wall backs it when its door is pushed shut
FRIDGE = dict(x0=-1.79, x1=-1.32, back=-2.07, front=-1.60, h=0.80, door_t=0.045, split=0.545)
MICROWAVE = dict(front=-1.62, depth=0.38, h=0.26)
# the fridge + microwave are one free body (~20 kg fridge, compressor low at the back, + an 11 kg
# microwave) on furniture sliders: carpet friction 0.25, so the robot can slide it without tipping it
FRIDGE_MASS = dict(cabinet=13.5, freezer_door=0.5, compressor=6.0, microwave=11.0)
FRIDGE_FRICTION = 0.25
FRIDGE_GRIP_Z = FRIDGE["h"] - 0.03  # the grip sites' (handholds') height: just under the cabinet's top
SWITCH = dict(x=-0.46, y=ALCOVE["y"], z=1.20)       # room face of the left end wall, latch side
SWITCH_ON = 0.25                                     # initial light_switch qpos: lights on
HAMPER = dict(x=1.84, y=-0.66, r=0.19, h=0.52)      # round lattice laundry basket, bunk foot
TRASH_BIN = dict(x0=-2.085, x1=-1.845, y0=-1.595, y1=-1.315, h=0.37)   # blue recycling bin
LIGHT = dict(x=0.0, y=-0.15)                         # round flush fixture, middle ceiling bay

# furniture (outer extents). Beds: 8 cm posts; the end frames are rung ladders over z rungs..deck;
# deck .. top is the deck frame + mattress + bedding.
LOFT = dict(x0=X0, x1=-1.03, y0=-0.61, y1=1.60, post=0.08, h=2.05, rungs=0.78, deck=1.40, top=1.76, rail=1.98)
LOFT_DESK = dict(x0=X0, x1=-1.05, y0=-0.50, y1=1.50, z0=0.70, z1=0.78)       # long desk under the loft
BUNK = dict(x0=1.11, x1=X1, y0=-0.45, y1=1.68, post=0.08, h=1.98, low=0.80, deck=1.40, top=1.74, rail=1.90)
WINDOW_DESK = dict(x0=-0.15, x1=0.90, y0=1.13, y1=WINDOW["sill_y"], z0=0.70, z1=0.78)
# the closet runs' hanging clothes + shelves (left: over the dresser, fridge and bin; right: over
# the two dressers), from z0 up to the soffit
CLOSET_CLOTHES = dict(back=Y0, front=-1.55, left_z0=1.10, right_z0=0.95)
LEFT_DRESSER = dict(x0=-1.30, x1=ALCOVE["left"], h=0.85)
RIGHT_DRESSERS = dict(x0=ALCOVE["right"], x1=1.82, h=0.86)
TOWELS = dict(y0=-1.25, y1=-0.72, z0=0.30, z1=1.10)            # towel bar under the mirror, loft wall
CORNER_BAG = dict(x0=1.82, y1=-1.12, h=0.55)                   # bag + stuff, right closet / bunk corner
CART = dict(x0=1.60, x1=2.06, y0=-1.12, y1=-0.86, h=0.78)      # wire cart with a tray, bunk foot
WINDOW_CLUTTER = dict(x0=-1.00, x1=-0.15, y0=1.55, h=0.95)     # tower fan, floor lamp, heater
BUNK_HEAD_BAGS = dict(x0=0.90, x1=1.11, y0=1.55, h=0.90)       # suitcase + bag by the bunk head
BACKPACK = dict(x0=0.76, x1=1.09, y0=-0.23, y1=0.13, h=0.40)
# task chairs: seat center (x, y)
CHAIRS = dict(chair_loft_window=(-0.83, 1.21), chair_loft_foot=(-0.82, -0.20), chair_window=(0.51, 0.90))

LAYOUT = dict(
    bounds=(X0, X1, Y0, Y1),
    # open carpet between the closets, the loft-side chair and the backpack
    floor_clear=(-0.25, 0.45, -1.10, 0.05),
    robot_spawn=(0.0, 0.10),
    spawn=dict(
        lights_off=(-0.60, -0.28, -1.10, -0.80),     # in front of the switch, left of the door
        close_door=(0.72, 1.05, -1.08, -0.78),       # on the knob (room-face) side of the open leaf
        close_fridge=(-0.95, -0.66, -1.10, -0.88),   # facing the open door's outer face
        move_fridge=(-1.65, -1.45, -1.12, -0.92),    # in front of the nook, facing the fridge
        return_fridge=(-1.10, -0.88, -1.10, -0.90),  # east of the loft-foot spot, facing the fridge's front
    ),
    # the fridge's (x, y, yaw) poses: body origin on the floor at the cabinet's footprint center, yaw =
    # heading of its front (door) face. Home: in its nook between the dresser and the bin, front +y.
    fridge_home=((FRIDGE["x0"] + FRIDGE["x1"]) / 2, (FRIDGE["back"] + FRIDGE["front"]) / 2, np.pi / 2),
    # where Yash moves it every day: the foot of his loft, back toward the towel-bar wall (2.5 cm clear of
    # the bar), front +x into the room so its door opens, between the bin and the loft's foot frame
    fridge_yash_spot=(-1.78, -0.97, 0.0),
    hamper_r=0.15,
    trash_bin_r=0.10,
    task_camera=dict(lights_off="cam_window", close_door="cam_window", close_fridge="cam_window",
                     laundry="cam_corner", trash="cam_window", move_fridge="cam_fridge", return_fridge="cam_fridge"),
    # from the loft/window corner: bunk, lime door, closets, fridge and bin behind the robot
    hero=((-0.55, 1.50, 2.05), (0.35, -1.30, 0.80)),     # frustum ray-cast clear (fovy 65)
    # dollhouse orbit: above the walls (the ceiling is hidden), eyes clamped inside the footprint
    tour=dict(center=(0.0, -0.15, 0.6), radius=2.1, height=3.9),
)

ROLE = {
    "col": dict(contype=1, conaffinity=1, group=0),
    "ceil": dict(contype=0, conaffinity=0, group=1),
    "vis": dict(contype=0, conaffinity=0, group=2),
    "proxy": dict(contype=1, conaffinity=1, group=3),
}


# ---------------------------------------------------------------------------- helpers
class Body:
    """A MjsBody plus geom helpers taking world-frame coordinates."""

    def __init__(self, parent, name=None, origin=(0.0, 0.0, 0.0), **kw):
        self.o = np.asarray(origin, float)
        if isinstance(parent, Body):
            self.b = parent.b.add_body(name=name, pos=self.o - parent.o, **kw)
        elif name is None:
            self.b = parent
        else:
            self.b = parent.add_body(name=name, pos=self.o, **kw)

    def _add(self, role, mat, name, shadow, mass, **kw):
        kw.update(ROLE[role])
        if role in ("vis", "ceil"):
            kw["density"] = 0.0
        if role == "proxy":
            shadow = False
        if mass is not None:
            kw["mass"] = mass
        g = self.b.add_geom(material=mat, **kw)
        if name:
            g.name = name
        if not shadow:
            g.castshadow = False
        return g

    def box(self, x0, x1, y0, y1, z0, z1, mat="yr_proxy", role="proxy", name=None, shadow=True, mass=None,
            **kw):
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]) - self.o
        return self._add(role, mat, name, shadow, mass, type=BOX, pos=c,
                         size=[abs(x1 - x0) / 2, abs(y1 - y0) / 2, abs(z1 - z0) / 2], **kw)

    def cyl(self, p0, p1, r, mat="yr_proxy", role="proxy", name=None, shadow=True, mass=None, **kw):
        return self._add(role, mat, name, shadow, mass, type=CYL,
                         fromto=np.r_[np.asarray(p0) - self.o, np.asarray(p1) - self.o], size=[r, 0, 0], **kw)

    def site(self, name, p, r=0.02):
        return self.b.add_site(name=name, pos=np.asarray(p) - self.o, size=[r, 0, 0], group=4)


def part_materials(spec, mat):
    """The parametric parts' materials, made with the room's factory mat(spec, name, rgba, **kw)."""
    spec.add_texture(name="yr_lattice_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=64, height=64,
                     rgb1=[0.80, 0.80, 0.78], rgb2=[0.38, 0.38, 0.37])
    mat(spec, "yr_door", [0.66, 0.64, 0.17, 1], specular=0.25, shininess=0.4)
    mat(spec, "yr_trim", [0.93, 0.92, 0.88, 1], specular=0.2, shininess=0.3)
    mat(spec, "yr_brushed", [0.72, 0.70, 0.66, 1], specular=0.8, shininess=0.8)
    mat(spec, "yr_brass", [0.70, 0.56, 0.30, 1], specular=0.8, shininess=0.8)
    mat(spec, "yr_closer", [0.42, 0.42, 0.43, 1], specular=0.4, shininess=0.5)
    mat(spec, "yr_black", [0.035, 0.035, 0.04, 1], specular=0.6, shininess=0.8, reflectance=0.04)
    mat(spec, "yr_black_matte", [0.06, 0.06, 0.065, 1], specular=0.2, shininess=0.3)
    mat(spec, "yr_mw_glass", [0.02, 0.02, 0.025, 1], specular=1.0, shininess=1.0, reflectance=0.15)
    mat(spec, "yr_label", [0.92, 0.92, 0.90, 1])
    mat(spec, "yr_liner", [0.90, 0.91, 0.90, 1])
    mat(spec, "yr_liner_edge", [0.70, 0.75, 0.78, 1])
    mat(spec, "yr_bin", [0.14, 0.22, 0.72, 1], specular=0.4, shininess=0.5)
    mat(spec, "yr_bin_label", [0.85, 0.72, 0.22, 1])
    mat(spec, "yr_hamper", [1, 1, 1, 1], texture="yr_lattice_tex", texrepeat=(6, 6), texuniform=True)
    mat(spec, "yr_hamper_rim", [0.72, 0.72, 0.70, 1])
    mat(spec, "yr_plastic", [0.95, 0.94, 0.91, 1], specular=0.3, shininess=0.4)
    mat(spec, "lightbox_lens", [0.98, 0.96, 0.90, 1])
    for name, rgb in (("shirt", (0.74, 0.16, 0.17)), ("shirt_dark", (0.55, 0.10, 0.11)),
                      ("denim", (0.22, 0.33, 0.55)), ("denim_dark", (0.15, 0.23, 0.40)),
                      ("towel", (0.93, 0.92, 0.88)), ("towel_stripe", (0.30, 0.55, 0.62))):
        mat(spec, f"yr_{name}", [*rgb, 1])
    mat(spec, "yr_bag", [0.05, 0.05, 0.06, 1], specular=0.9, shininess=0.8)


# ---------------------------------------------------------------------------- door
def door(w):
    x0, x1, yd, t, h = DOOR["x0"], DOOR["x1"], DOOR["y"], DOOR["t"], DOOR["h"]
    a0, a1 = ALCOVE["x0"], ALCOVE["x1"]
    v = dict(role="vis")
    # hollow-metal frame: jambs + header + stops, threshold (visual; the alcove walls collide)
    w.box(a0, x0 - 0.002, yd - 0.07, yd + 0.008, 0, SOFFIT_Z, "yr_trim", **v)
    w.box(x1 + 0.002, a1, yd - 0.07, yd + 0.008, 0, SOFFIT_Z, "yr_trim", **v)
    w.box(a0, a1, yd - 0.07, yd + 0.008, h + 0.006, SOFFIT_Z, "yr_trim", **v)
    w.box(x0 - 0.02, x1 + 0.02, yd - t - 0.03, yd - t - 0.012, h - 0.01, h + 0.006, "yr_trim", **v)
    w.box(a0, a1, yd - 0.08, yd + 0.01, -0.005, 0.006, "yr_brushed", **v)

    # leaf on the hinge (+x edge, pin at the room face), opening into the room about -z
    d = Body(w, "door", origin=(x1, yd, 0))
    d.b.add_joint(name="door_hinge", type=HINGE, axis=[0, 0, -1], range=[0, radians(95)],
                  damping=2.0, frictionloss=0.5)
    d.box(x0, x1 - 0.003, yd - t, yd, 0.012, h, "yr_door", "col", name="door_leaf", mass=15)
    # round knob + rose on the room face (collidable so a hand can catch it), 6.4 cm backset
    kx, kz = x0 + 0.064, DOOR["knob_z"]
    d.cyl((kx, yd, kz), (kx, yd + 0.010, kz), 0.030, "yr_brass", "col", mass=0.05)
    d.cyl((kx, yd + 0.010, kz), (kx, yd + 0.045, kz), 0.011, "yr_brass", "col", mass=0.05)
    d.b.add_geom(type=SPHERE, pos=[kx - x1, 0.058, kz], size=[0.028, 0, 0], material="yr_brass",
                 mass=0.1, **ROLE["col"])
    d.site("door_handle", (kx, yd + 0.058, kz))
    # hallway knob, closer on the room face at the top (hinge side), hinge knuckles (visual)
    d.cyl((kx, yd - t - 0.045, kz), (kx, yd - t, kz), 0.024, "yr_brass", **v)
    d.box(x1 - 0.48, x1 - 0.12, yd, yd + 0.055, h - 0.135, h - 0.06, "yr_closer", **v)
    for z in (0.28, 1.17, 2.06):
        d.cyl((x1 + 0.004, yd + 0.004, z - 0.05), (x1 + 0.004, yd + 0.004, z + 0.05), 0.009, "yr_brass", **v)
    return d


# ---------------------------------------------------------------------------- fridge + microwave
def fridge(w, microwave_front=True):
    """The mini fridge + microwave (free body `fridge`, freejoint `fridge_free`; the microwave is a geom of
    it) and the fridge door (hinged child body `fridge_door`), plus the floor sites `fridge_home` and
    `fridge_yash_spot` (world). microwave_front=False leaves out the microwave's modeled glass, panel and
    handle (for a photo)."""
    f, fm = FRIDGE, FRIDGE_MASS
    x0, x1, back, front, h, t = f["x0"], f["x1"], f["back"], f["front"], f["h"], f["door_t"]
    face = front + t
    b = Body(w, "fridge", origin=((x0 + x1) / 2, (back + front) / 2, 0))
    b.b.add_freejoint(name="fridge_free")
    # the cabinet carries the floor contact: priority 1, so its slider friction beats the carpet's
    b.box(x0, x1, back, front, 0.0, h, "yr_black", "col", name="fridge_body", mass=fm["cabinet"],
          friction=[FRIDGE_FRICTION, 0.005, 0.0001], priority=1)
    # the compressor: hidden ballast low at the back (the cabinet's mass center is ~0.3 m up)
    b.box(x0 + 0.08, x1 - 0.08, back + 0.02, back + 0.17, 0.01, 0.17, "yr_black_matte", "vis",
          mass=fm["compressor"])
    # freezer door (fixed) on top, its grip lip and the energy label
    b.box(x0 + 0.003, x1 - 0.003, front, face, f["split"] + 0.006, h - 0.004, "yr_black", "col",
          mass=fm["freezer_door"])
    b.box(x0 + 0.003, x1 - 0.003, face, face + 0.012, f["split"] + 0.006, f["split"] + 0.022, "yr_black_matte", "vis")
    b.box(x1 - 0.17, x1 - 0.04, face, face + 0.001, h - 0.12, h - 0.05, "yr_label", "vis")
    b.box(x0 + 0.01, x1 - 0.01, front, front + 0.004, 0.0, 0.045, "yr_black_matte", "vis")   # toe grille
    # white liner + shelf, seen when the door is open
    b.box(x0 + 0.03, x1 - 0.03, front, front + 0.002, 0.08, f["split"] - 0.03, "yr_liner", "vis")
    b.box(x0 + 0.03, x1 - 0.03, front + 0.002, front + 0.006, 0.30, 0.31, "yr_liner_edge", "vis")

    # microwave on top: body, door glass on the left, handle + panel on the right (-x)
    mw = MICROWAVE
    my0, my1 = h + 0.003, h + 0.003 + mw["h"]
    b.box(x0, x1, mw["front"] - mw["depth"], mw["front"], my0, my1, "yr_black", "col", name="microwave",
          mass=fm["microwave"])
    if microwave_front:
        b.box(x0 + 0.13, x1 - 0.03, mw["front"], mw["front"] + 0.004, my0 + 0.04, my1 - 0.04, "yr_mw_glass", "vis")
        b.box(x0 + 0.03, x0 + 0.11, mw["front"], mw["front"] + 0.003, my0 + 0.06, my1 - 0.04, "yr_black_matte",
              "vis")
        b.box(x0 + 0.115, x0 + 0.13, mw["front"] + 0.004, mw["front"] + 0.028, my0 + 0.04, my1 - 0.04, "yr_brushed",
              "vis")

    # main door, hinged on its +x front corner: the leaf lies along -x from the pin and positive
    # rotation about -z swings it toward +y, into the room (same convention as the room door)
    door = Body(b, "fridge_door", origin=(x1, face, 0))
    door.b.add_joint(name="fridge_door_hinge", type=HINGE, axis=[0, 0, -1], range=[0, radians(110)],
                     damping=0.5, frictionloss=0.2)
    dz0, dz1 = 0.05, f["split"]
    door.box(x0 + 0.003, x1 - 0.003, front + 0.002, face, dz0, dz1, "yr_black", "col", mass=2.0,
             name="fridge_door_slab")
    # vertical grip on the -x (free) edge of the outer face
    hz0, hz1 = dz1 - 0.30, dz1 - 0.04
    door.box(x0 + 0.012, x0 + 0.032, face + 0.026, face + 0.040, hz0, hz1, "yr_black_matte", "col", mass=0.1)
    for z in (hz0 + 0.02, hz1 - 0.02):
        door.box(x0 + 0.014, x0 + 0.030, face, face + 0.026, z - 0.01, z + 0.01, "yr_black_matte", "col",
                 mass=0.02)
    door.site("fridge_handle", (x0 + 0.022, face + 0.033, (hz0 + hz1) / 2), 0.015)
    door.box(x0 + 0.02, x0 + 0.09, face, face + 0.001, dz1 - 0.07, dz1 - 0.045, "yr_brushed", "vis")   # logo

    # task sites: the front face's center, and handholds near the top of the cabinet where the grip assist
    # latches a hand: on the front face 6 cm in from each side (fl, fr), and on each side near its front
    # and back edges (lf, lb, rf, rb); l / r as seen facing the front (here l is +x). They sit 2.5 cm off
    # the face, where the center of a hand resting on it is.
    b.site("fridge_front", ((x0 + x1) / 2, face, h / 2))
    g = 0.025
    for name, x, y in (("fl", x1 - 0.06, face + g), ("fr", x0 + 0.06, face + g), ("lf", x1 + g, front - 0.085),
                       ("lb", x1 + g, back + 0.06), ("rf", x0 - g, front - 0.085), ("rb", x0 - g, back + 0.06)):
        b.site(f"fridge_grip_{name}", (x, y, FRIDGE_GRIP_Z))
    for name in ("fridge_home", "fridge_yash_spot"):
        x, y, yaw = LAYOUT[name]
        w.b.add_site(name=name, pos=[x, y, 0.0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
                     size=[0.03, 0, 0], group=4)
    return b, door


# ---------------------------------------------------------------------------- light switch + fixture
def switch(spec, w):
    s = SWITCH
    x, y, z = s["x"], s["y"], s["z"]
    w.box(x - 0.0375, x + 0.0375, y - 0.004, y + 0.008, z - 0.0605, z + 0.0605, "yr_plastic", "vis")
    w.box(x - 0.045, x + 0.045, y - 0.03, y - 0.004, z - 0.07, z + 0.07, "yr_wall", "vis", shadow=False)
    # The room starts with the light ON: qpos0 = ref = SWITCH_ON. The body is built pre-tilted by the
    # same angle, so the rocker's tilt from the plate always equals qpos (top pressed in when > 0).
    sb = Body(w, "light_switch_body", origin=(x, y + 0.024, z),
              quat=[np.cos(SWITCH_ON / 2), np.sin(SWITCH_ON / 2), 0, 0])
    sb.b.add_joint(name="light_switch", type=HINGE, axis=[1, 0, 0], range=[-0.3, 0.3], ref=SWITCH_ON,
                   frictionloss=0.05, damping=0.01)
    sb.b.add_geom(type=BOX, size=[0.012, 0.008, 0.03], material="yr_plastic", mass=0.01, name="light_switch_rocker",
                  **ROLE["col"])
    sb.b.add_site(name="light_switch_paddle", pos=[0, 0.01, 0], size=[0.01, 0, 0], group=4)
    # the rocker tilts toward the plate/closet: never collide it with the static room
    for body in ("world", "closet_left"):
        spec.add_exclude(bodyname1=body, bodyname2="light_switch_body")

    # round flush ceiling fixture in the middle bay (contract: geom + material lightbox_lens)
    c = dict(role="ceil", shadow=False)
    lx, ly = LIGHT["x"], LIGHT["y"]
    w.cyl((lx, ly, CEIL_Z - 0.045), (lx, ly, CEIL_Z + 0.02), 0.20, "yr_plastic", **c)
    w.cyl((lx, ly, CEIL_Z - 0.055), (lx, ly, CEIL_Z - 0.045), 0.175, "lightbox_lens", name="lightbox_lens", **c)


# ---------------------------------------------------------------------------- containers + props
def hamper(w):
    """Round lattice laundry basket: a bottom disc and 14 wall staves (open top)."""
    hp = HAMPER
    x, y, r, h = hp["x"], hp["y"], hp["r"], hp["h"]
    c = Body(w, "hamper", origin=(x, y, 0))
    c.cyl((x, y, 0.0), (x, y, 0.015), r, "yr_hamper", "col")
    n, t = 14, 0.012
    half = r * np.tan(np.pi / n) + 0.004
    for k in range(n):
        a = 2 * np.pi * k / n
        q = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        c._add("col", "yr_hamper", None, True, None, type=BOX, quat=q,
               pos=[(r - t / 2) * np.cos(a), (r - t / 2) * np.sin(a), h / 2], size=[t / 2, half, h / 2])
        c._add("vis", "yr_hamper_rim", None, True, None, type=BOX, quat=q,
               pos=[(r - t / 2) * np.cos(a), (r - t / 2) * np.sin(a), h - 0.012], size=[t / 2 + 0.004, half, 0.013])
    c.site("hamper_opening", (x, y, h))


def trash_bin(w):
    """The blue recycling bin: open-top box with 1.2 cm walls, label on the front."""
    tb = TRASH_BIN
    x0, x1, y0, y1, h = tb["x0"], tb["x1"], tb["y0"], tb["y1"], tb["h"]
    c = Body(w, "trash_bin", origin=((x0 + x1) / 2, (y0 + y1) / 2, 0))
    t = 0.012
    c.box(x0, x1, y0, y1, 0, t, "yr_bin", "col")
    c.box(x0, x0 + t, y0, y1, 0, h, "yr_bin", "col")
    c.box(x1 - t, x1, y0, y1, 0, h, "yr_bin", "col")
    c.box(x0 + t, x1 - t, y0, y0 + t, 0, h, "yr_bin", "col")
    c.box(x0 + t, x1 - t, y1 - t, y1, 0, h, "yr_bin", "col")
    c.box(x0 + 0.05, x1 - 0.05, y1, y1 + 0.002, 0.12, 0.27, "yr_bin_label", "vis")
    c.site("trash_bin_opening", ((x0 + x1) / 2, (y0 + y1) / 2, h))


def props(w):
    hamper(w)
    trash_bin(w)
    # laundry: flat rigid "cloth" boxes (same collision box/mass/friction as units_triple)
    # default spots (hinge tasks leave them here): on open carpet, clear of every spawn rect
    spots = [(0.05, -0.68, 0.3), (0.36, -0.45, -0.5), (0.22, -1.00, 1.1)]
    looks = [("shirt", "shirt_dark"), ("denim", "denim_dark"), ("towel", "towel_stripe")]
    for i, ((x, y, yaw), (m0, m1)) in enumerate(zip(spots, looks)):
        lb = Body(w, f"laundry_{i}", origin=(x, y, 0.016), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        lb.b.add_freejoint(name=f"laundry_{i}_free")
        lb.b.add_geom(type=BOX, size=[0.14, 0.10, 0.015], material=f"yr_{m0}", mass=0.3, friction=[1.2, 0.01, 0.001],
                      **ROLE["col"])
        detail = {0: [((0.06, 0.0), (0.03, 0.06))],                                  # collar band
                  1: [((0.0, 0.0), (0.13, 0.004)), ((0.12, 0.0), (0.012, 0.095))],  # seam, waistband
                  2: [((0.10, 0.0), (0.012, 0.095)), ((-0.10, 0.0), (0.012, 0.095))]}[i]
        for (px, py), (sx, sy) in detail:
            lb.b.add_geom(type=BOX, pos=[px, py, 0.017], size=[sx, sy, 0.002], material=f"yr_{m1}",
                          **ROLE["vis"], density=0.0)
    tbag = Body(w, "trash_bag", origin=(-0.12, -0.30, 0.076))
    tbag.b.add_freejoint(name="trash_bag_free")
    tbag.b.add_geom(type=ELLIPSOID, size=[0.10, 0.085, 0.075], material="yr_bag", mass=0.4, **ROLE["col"])
    tbag.b.add_geom(type=ELLIPSOID, pos=[0, 0, 0.075], size=[0.025, 0.025, 0.03], material="yr_bag",
                    **ROLE["vis"], density=0.0)


# ---------------------------------------------------------------------------- cameras
def cameras(w):
    for name, eye, tgt, fovy in [
        # cam_door: under the entry soffit, looking past the open floor to the window wall
        ("cam_door", (0.05, -1.45, 2.35), (0.25, 1.20, 0.45), 75),
        # cam_window: high over the window desk, looking back at the door, closets, fridge, switch, bin
        ("cam_window", (0.0, 1.50, 2.35), (-0.35, -1.50, 0.70), 72),
        # cam_corner: in front of the loft's foot, looking across the floor to the bunk and the hamper
        ("cam_corner", (-0.80, -0.85, 2.40), (1.45, 0.25, 0.10), 64),
        # cam_fridge: high over the open floor, looking west down the corridor between the closets and the
        # loft: the fridge's nook (left, past the shelving) and the loft's foot (right)
        ("cam_fridge", (0.95, -0.78, 2.45), (-0.95, -1.18, 0.30), 60),
    ]:
        w.b.add_camera(name=name, pos=eye, quat=look_at_quat(eye, tgt), fovy=fovy)
    # straight down, orthographic, +x right / +y up; fovy is the frustum height in meters
    w.b.add_camera(name="cam_plan", pos=[0.0, 0.0, 8.0], quat=[1, 0, 0, 0], fovy=4.45,
                   proj=mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC)
