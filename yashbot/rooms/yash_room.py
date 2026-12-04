"""Our actual dorm room, from a phone 3D scan plus a walkthrough video.

The scan (Quietbit, textured OBJ) is imported by tools/import_scan.py into assets/yash_room/:
yaw-aligned, interior centered on the origin, floor at z = 0. Everything in this file is in
MuJoCo world coordinates (m): +x toward the bunk wall, +y toward the window, z up.

  window wall (+y): big window over a sill/heater box, window desk in front of it
  loft wall (-x):   loft bed over a long desk (dual monitors); towel bar + mirror toward the entry
  bunk wall (+x):   wooden bunk; lattice laundry basket, wire cart and a bag at its foot
  entry wall (-y):  lime-green door in a 0.93 m alcove between two closet runs. Left (-x) run:
                    open shelving, dresser, black 2-door mini fridge with a microwave on top, blue
                    recycling bin in the corner. Right (+x) run: two dressers under hanging clothes.

What is scan and what is parametric:
  scan       visual only: the textured meshes (group 2; the ceiling in group 1), mostly self-lit
             because the textures have the room's lighting baked in
  backing    plain wall / carpet / ceiling boxes just behind the scan surfaces, so holes in the scan
             show a surface instead of the void
  proxies    invisible boxes and cylinders (group 3) fitted to everything the robot can touch
  parametric drawn and colliding: door leaf, mini fridge + microwave + fridge door, light switch,
             ceiling light, hamper (the lattice basket), trash bin (the blue bin), laundry, trash
             bag. The scanned door, fridge, basket and bin are cut out of the scan at build time.

CONTRACT -- build_room(spec) adds these to spec.worldbody (names and semantics as units_triple.py):
  joints
    door_hinge         hinge, 0 = closed, + opens into the room, range [0, 95 deg]; hinged on the
                       leaf's +x edge, round knob near its -x edge
    fridge_door_hinge  hinge, 0 = closed, + opens, range [0, 110 deg]; hinged on the fridge's +x
                       (dresser-side) edge, handle on the -x edge; open, its outer face (and the
                       handle) faces the room
    light_switch       rocker hinge, range [-0.3, 0.3]; qpos > 0 = ON, < 0 = OFF; holds (frictionloss)
    laundry_{0,1,2}_free, trash_bag_free   freejoints (bodies laundry_{0,1,2}, trash_bag)
  sites (all in site group 4, so default viewers don't draw them)
    door_handle, fridge_handle, light_switch_paddle,
    hamper_opening, trash_bin_opening (center of the open top), robot_spawn (floor)
  bodies
    hamper, trash_bin (static, open-top containers)
  lights / geoms / materials
    light ceiling_light, geom lightbox_lens, material lightbox_lens
  cameras
    cam_door, cam_window, cam_corner, cam_plan (orthographic, straight down: hide geom group 1)
sync_lights(model, data): with the switch OFF the ceiling light, its lens glow and most of the
scan's self-illumination go out (night outside: only a dim glow from the window remains).

Geom groups: 0 parametric parts (drawn + colliding), 1 all ceiling geometry (visual), 2 scan and
other visual detail, 3 invisible collision proxies (the G1's collision meshes also live there).
"""
from math import radians
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from ..spec import look_at_quat

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "yash_room"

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
FRIDGE = dict(x0=-1.79, x1=-1.32, back=-2.05, front=-1.58, h=0.80, door_t=0.045, split=0.545)
MICROWAVE = dict(front=-1.60, depth=0.38, h=0.26)
SWITCH = dict(x=-0.46, y=ALCOVE["y"], z=1.20)       # room face of the left end wall, latch side
SWITCH_ON = 0.25                                     # initial light_switch qpos: lights on
HAMPER = dict(x=1.84, y=-0.66, r=0.19, h=0.52)      # round lattice laundry basket, bunk foot
TRASH_BIN = dict(x0=-2.085, x1=-1.845, y0=-1.595, y1=-1.315, h=0.37)   # blue recycling bin
LIGHT = dict(x=0.0, y=-0.15)                         # round flush fixture, middle ceiling bay

# scanned objects replaced by parametric ones: faces whose centroid is inside are dropped
CUTS = {
    "door": (-0.375, 0.558, -2.16, -1.97, 0.015, 2.395),
    "fridge": (-1.81, -1.305, -2.08, -1.49, 0.015, 1.085),
    "trash_bin": (-2.13, -1.82, -1.63, -1.27, 0.012, 0.43),
    "hamper": (1.58, 2.08, -0.90, -0.455, 0.012, 0.70),
    "switch": (SWITCH["x"] - 0.045, SWITCH["x"] + 0.045, SWITCH["y"] - 0.07, SWITCH["y"] + 0.06,
               SWITCH["z"] - 0.07, SWITCH["z"] + 0.07),               # scan noise over the plate
}

LAYOUT = dict(
    bounds=(X0, X1, Y0, Y1),
    # open carpet between the closets, the loft-side chair and the backpack
    floor_clear=(-0.25, 0.45, -1.10, 0.05),
    robot_spawn=(0.0, 0.10),
    spawn=dict(
        lights_off=(-0.60, -0.28, -1.10, -0.80),     # in front of the switch, left of the door
        close_door=(0.72, 1.05, -1.08, -0.78),       # on the knob (room-face) side of the open leaf
        close_fridge=(-0.95, -0.66, -1.10, -0.88),   # facing the open door's outer face
    ),
    hamper_r=0.15,
    trash_bin_r=0.10,
    task_camera=dict(lights_off="cam_window", close_door="cam_window", close_fridge="cam_window",
                     laundry="cam_corner", trash="cam_window"),
    # from the loft/window corner: bunk, lime door, closets, fridge and bin behind the robot
    hero=((-0.55, 1.50, 2.05), (0.35, -1.30, 0.80)),     # frustum ray-cast clear (fovy 65)
    # dollhouse orbit: above the walls (the ceiling is hidden), eyes clamped inside the footprint
    tour=dict(center=(0.0, -0.15, 0.6), radius=2.1, height=3.9),
)

_ROLE = {
    "col": dict(contype=1, conaffinity=1, group=0),
    "ceil": dict(contype=0, conaffinity=0, group=1),
    "vis": dict(contype=0, conaffinity=0, group=2),
    "proxy": dict(contype=1, conaffinity=1, group=3),
}

# material -> self-illumination with the light ON and OFF (sync_lights switches between them).
# The scan's textures have the room's light baked in, so the scan (and the backing that stands in
# for it) is mostly self-lit; the parametric parts get a little so they sit with it.
SCAN_EMISSION = (0.42, 0.12)
_EMISSION = {
    **{f"yr_scan_{p}": SCAN_EMISSION for p in range(4)},
    **dict.fromkeys(("yr_wall", "yr_carpet", "yr_ceiling"), SCAN_EMISSION),
    "yr_hallway": (0.45, 0.25), "yr_door": (0.32, 0.10), "yr_trim": (0.40, 0.12), "yr_brushed": (0.15, 0.05),
    "yr_brass": (0.15, 0.05), "yr_closer": (0.20, 0.06), "yr_black": (0.05, 0.0), "yr_black_matte": (0.05, 0.0),
    "yr_label": (0.40, 0.12), "yr_liner": (0.45, 0.10), "yr_liner_edge": (0.35, 0.08), "yr_bin": (0.25, 0.08),
    "yr_bin_label": (0.30, 0.10), "yr_hamper": (0.35, 0.10), "yr_hamper_rim": (0.35, 0.10),
    "yr_plastic": (0.40, 0.12), "lightbox_lens": (1.0, 0.0),
    **dict.fromkeys(("yr_shirt", "yr_shirt_dark", "yr_denim", "yr_denim_dark", "yr_towel", "yr_towel_stripe"),
                    (0.20, 0.06)),
    "yr_bag": (0.05, 0.0),
}


# ---------------------------------------------------------------------------- helpers
class _Body:
    """A MjsBody plus geom helpers taking world-frame coordinates."""

    def __init__(self, parent, name=None, origin=(0.0, 0.0, 0.0), **kw):
        self.o = np.asarray(origin, float)
        if isinstance(parent, _Body):
            self.b = parent.b.add_body(name=name, pos=self.o - parent.o, **kw)
        elif name is None:
            self.b = parent
        else:
            self.b = parent.add_body(name=name, pos=self.o, **kw)

    def _add(self, role, mat, name, shadow, mass, **kw):
        kw.update(_ROLE[role])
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


def _mat(spec, name, rgba, emission=None, specular=0.1, shininess=0.1, reflectance=0.0, texture=None,
         texrepeat=(1, 1), texuniform=False):
    """Material; its emission defaults to the lights-ON value in _EMISSION."""
    if emission is None:
        emission = _EMISSION.get(name, (0.0,))[0]
    spec.add_material(name=name, rgba=list(rgba), emission=emission, specular=specular, shininess=shininess,
                      reflectance=reflectance, texrepeat=list(texrepeat), texuniform=texuniform,
                      textures=["", texture] if texture else [])
    return name


def _materials(spec):
    T2 = mujoco.mjtTexture.mjTEXTURE_2D
    flat, checker = mujoco.mjtBuiltin.mjBUILTIN_FLAT, mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    rand = mujoco.mjtMark.mjMARK_RANDOM

    def tex(name, builtin, rgb1, rgb2, w=128, h=128, markrgb=None, random=0.0):
        t = spec.add_texture(name=name, type=T2, builtin=builtin, width=w, height=h, rgb1=rgb1, rgb2=rgb2)
        if markrgb is not None:
            t.mark, t.markrgb, t.random = rand, markrgb, random
        return name

    # backing surfaces: tuned to read like the scan's (self-lit) wall, carpet and ceiling
    tex("yr_carpet_tex", flat, [0.42, 0.40, 0.36], [0.42, 0.40, 0.36], 256, 256, [0.55, 0.53, 0.48], 0.4)
    _mat(spec, "yr_wall", [0.80, 0.77, 0.72, 1])
    _mat(spec, "yr_carpet", [1, 1, 1, 1], texture="yr_carpet_tex", texrepeat=(4, 4),
         texuniform=True, specular=0.0)
    _mat(spec, "yr_ceiling", [0.86, 0.83, 0.74, 1])
    _mat(spec, "yr_hallway", [0.30, 0.29, 0.27, 1])
    _mat(spec, "yr_night", [0.10, 0.12, 0.17, 1], 0.9)           # outside the window at night
    _mat(spec, "yr_proxy", [1.0, 0.25, 0.2, 0.35])

    # parametric parts (lit by the real lights; a little self-light so they sit with the scan)
    tex("yr_lattice_tex", checker, [0.80, 0.80, 0.78], [0.38, 0.38, 0.37], 64, 64)
    _mat(spec, "yr_door", [0.66, 0.64, 0.17, 1], specular=0.25, shininess=0.4)
    _mat(spec, "yr_trim", [0.93, 0.92, 0.88, 1], specular=0.2, shininess=0.3)
    _mat(spec, "yr_brushed", [0.72, 0.70, 0.66, 1], specular=0.8, shininess=0.8)
    _mat(spec, "yr_brass", [0.70, 0.56, 0.30, 1], specular=0.8, shininess=0.8)
    _mat(spec, "yr_closer", [0.42, 0.42, 0.43, 1], specular=0.4, shininess=0.5)
    _mat(spec, "yr_black", [0.035, 0.035, 0.04, 1], specular=0.6, shininess=0.8, reflectance=0.04)
    _mat(spec, "yr_black_matte", [0.06, 0.06, 0.065, 1], specular=0.2, shininess=0.3)
    _mat(spec, "yr_mw_glass", [0.02, 0.02, 0.025, 1], specular=1.0, shininess=1.0, reflectance=0.15)
    _mat(spec, "yr_label", [0.92, 0.92, 0.90, 1])
    _mat(spec, "yr_liner", [0.90, 0.91, 0.90, 1])
    _mat(spec, "yr_liner_edge", [0.70, 0.75, 0.78, 1])
    _mat(spec, "yr_bin", [0.14, 0.22, 0.72, 1], specular=0.4, shininess=0.5)
    _mat(spec, "yr_bin_label", [0.85, 0.72, 0.22, 1])
    _mat(spec, "yr_hamper", [1, 1, 1, 1], texture="yr_lattice_tex", texrepeat=(6, 6), texuniform=True)
    _mat(spec, "yr_hamper_rim", [0.72, 0.72, 0.70, 1])
    _mat(spec, "yr_plastic", [0.95, 0.94, 0.91, 1], specular=0.3, shininess=0.4)
    _mat(spec, "lightbox_lens", [0.98, 0.96, 0.90, 1])
    for name, rgb in (("shirt", (0.74, 0.16, 0.17)), ("shirt_dark", (0.55, 0.10, 0.11)),
                      ("denim", (0.22, 0.33, 0.55)), ("denim_dark", (0.15, 0.23, 0.40)),
                      ("towel", (0.93, 0.92, 0.88)), ("towel_stripe", (0.30, 0.55, 0.62))):
        _mat(spec, f"yr_{name}", [*rgb, 1])
    _mat(spec, "yr_bag", [0.05, 0.05, 0.06, 1], specular=0.9, shininess=0.8)


# ---------------------------------------------------------------------------- scan
def _cut_mask(cen):
    drop = np.zeros(len(cen), bool)
    for x0, x1, y0, y1, z0, z1 in CUTS.values():
        drop |= ((cen[:, 0] > x0) & (cen[:, 0] < x1) & (cen[:, 1] > y0) & (cen[:, 1] < y1)
                 & (cen[:, 2] > z0) & (cen[:, 2] < z1))
    return drop


def _scan(spec, w):
    """The textured scan meshes (visual, self-lit). Ceiling pieces go in group 1."""
    data = np.load(ASSETS / "scan.npz")
    pages = sorted({int(k.split("_")[1]) for k in data.files})
    for p in pages:
        img = np.asarray(Image.open(ASSETS / f"tex_{p}.jpg").convert("RGB"))
        t = spec.add_texture(name=f"yr_scan_tex_{p}", type=mujoco.mjtTexture.mjTEXTURE_2D,
                             width=img.shape[1], height=img.shape[0], nchannel=3)
        t.data = img.tobytes()
        _mat(spec, f"yr_scan_{p}", [1, 1, 1, 1], specular=0.0, shininess=0.0,
             texture=f"yr_scan_tex_{p}")
    for part in ("room", "ceiling"):
        for p in pages:
            key = f"{part}_{p}"
            if f"{key}_faces" not in data.files:
                continue
            V, UV, F = data[f"{key}_verts"], data[f"{key}_uv"], data[f"{key}_faces"].astype(np.int64)
            F = F[~_cut_mask(V[F].mean(1))]
            used, inv = np.unique(F, return_inverse=True)
            uv = UV[used].astype(np.float64)
            uv[:, 1] = 1.0 - uv[:, 1]                       # OBJ v is up, MuJoCo texture rows go down
            spec.add_mesh(name=f"yr_scan_{key}", uservert=V[used].astype(np.float64).ravel(),
                          userface=inv.reshape(-1).astype(np.int32), usertexcoord=uv.ravel(),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            w._add("ceil" if part == "ceiling" else "vis", f"yr_scan_{p}", f"scan_{key}", False, None,
                   type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"yr_scan_{key}")


def _backing(w):
    """Plain surfaces just behind the scan's walls, floor and ceiling (visual)."""
    t, e = 0.14, 0.025                               # thickness, gap behind the scanned surface
    v = dict(role="vis", shadow=False)
    # floor: the collision plane is invisible (group 3); this carpet slab sits just under the scan
    w.box(X0 - e - t, X1 + e + t, Y0 - e - t, Y1 + e + t, -0.06, -0.012, "yr_carpet", **v)
    # side walls
    w.box(X0 - e - t, X0 - e, Y0 - e - t, Y1 + e + t, -0.06, CEIL_Z + 0.05, "yr_wall", **v)
    w.box(X1 + e, X1 + e + t, Y0 - e - t, Y1 + e + t, -0.06, CEIL_Z + 0.05, "yr_wall", **v)
    # entry wall around the door opening; dim corridor seen through the open doorway
    yb = (Y0 - e - t, Y0 - e)
    w.box(X0 - e, ALCOVE["x0"], *yb, -0.06, CEIL_Z + 0.05, "yr_wall", **v)
    w.box(ALCOVE["x1"], X1 + e, *yb, -0.06, CEIL_Z + 0.05, "yr_wall", **v)
    w.box(ALCOVE["x0"], ALCOVE["x1"], *yb, SOFFIT_Z, CEIL_Z + 0.05, "yr_wall", **v)
    w.box(ALCOVE["x0"], ALCOVE["x1"], yb[0] - 0.02, yb[0], -0.06, SOFFIT_Z, "yr_hallway", **v)
    # window wall around the window; night outside the glass
    yb = (Y1 + e, Y1 + e + t)
    wn = WINDOW
    w.box(X0 - e, wn["x0"], *yb, -0.06, CEIL_Z + 0.05, "yr_wall", **v)
    w.box(wn["x1"], X1 + e, *yb, -0.06, CEIL_Z + 0.05, "yr_wall", **v)
    w.box(wn["x0"], wn["x1"], *yb, -0.06, wn["z0"], "yr_wall", **v)
    w.box(wn["x0"], wn["x1"], *yb, wn["z1"], CEIL_Z + 0.05, "yr_wall", **v)
    w.box(wn["x0"], wn["x1"], yb[1], yb[1] + 0.02, wn["z0"], wn["z1"], "yr_night", **v)
    # ceiling (group 1): slab, dropped strips over the closets and the window head, beams
    c = dict(role="ceil", shadow=False)
    w.box(X0 - e - t, X1 + e + t, Y0 - e - t, Y1 + e + t, CEIL_Z + e, CEIL_Z + e + 0.08, "yr_ceiling", **c)
    w.box(X0 - e, X1 + e, Y0 - e, SOFFIT_Y[0], SOFFIT_Z + 0.02, CEIL_Z + e, "yr_ceiling", **c)
    w.box(X0 - e, X1 + e, SOFFIT_Y[1], Y1 + e, SOFFIT_Z + 0.02, CEIL_Z + e, "yr_ceiling", **c)
    for x in BEAMS_X:
        w.box(x - BEAM_W / 2 + 0.02, x + BEAM_W / 2 - 0.02, SOFFIT_Y[0], SOFFIT_Y[1], BEAM_Z + 0.02, CEIL_Z + e,
              "yr_ceiling", **c)


# ---------------------------------------------------------------------------- collision proxies
def _proxies(w):
    """Invisible collision stand-ins (group 3) for everything in the scan the robot could touch.
    Static furniture lives in jointless child bodies of the world (static-static pairs are free)."""
    # the only plane (the env treats planes as the floor); never drawn, the scan is the floor you see
    floor = w.b.add_geom(name="floor", type=PLANE, size=[(X1 - X0) / 2 + 0.2, (Y1 - Y0) / 2 + 0.2, 0.05],
                         rgba=[0, 0, 0, 0], **_ROLE["proxy"])
    floor.castshadow = False

    walls = _Body(w, "walls")
    T = 0.2
    walls.box(X0 - T, X0, Y0 - T, Y1 + T, 0, CEIL_Z)
    walls.box(X1, X1 + T, Y0 - T, Y1 + T, 0, CEIL_Z)
    walls.box(X0, ALCOVE["x0"], Y0 - T, Y0, 0, CEIL_Z)                 # entry wall, both sides of the door
    walls.box(ALCOVE["x1"], X1, Y0 - T, Y0, 0, CEIL_Z)
    walls.box(ALCOVE["x0"], ALCOVE["x1"], Y0 - T, Y0 - 0.05, SOFFIT_Z, CEIL_Z)   # above the door
    walls.box(X0, X1, Y1, Y1 + T, 0, CEIL_Z, name="window_glazing")  # window wall incl. the glass
    walls.box(WINDOW["x0"], WINDOW["x1"], WINDOW["sill_y"], Y1, 0, WINDOW["z0"])   # sill / heater box

    # entry: the two closet runs flanking the door alcove
    cl = _Body(w, "closet_left")
    cl.box(ALCOVE["left"], ALCOVE["x0"], Y0, ALCOVE["y"], 0, SOFFIT_Z)  # end wall with the shelving
    cl.box(-1.30, ALCOVE["left"], Y0, CLOSET_Y, 0, 0.85)                # dresser
    cl.box(X0, ALCOVE["left"], Y0, -1.55, 1.10, SOFFIT_Z)               # hanging clothes + shelves
    cl.box(X0, FRIDGE["x0"] - 0.005, Y0, TRASH_BIN["y0"] - 0.02, 0, 1.10)   # corner behind the bin
    cl.box(X0, X0 + 0.08, -1.25, -0.72, 0.30, 1.10)                    # towels on the bar
    cr = _Body(w, "closet_right")
    cr.box(ALCOVE["x1"], ALCOVE["right"], Y0, ALCOVE["y"], 0, SOFFIT_Z)  # end wall at the alcove
    cr.box(ALCOVE["right"], 1.82, Y0, CLOSET_Y - 0.01, 0, 0.86)         # two dressers
    cr.box(ALCOVE["right"], X1, Y0, -1.55, 0.95, SOFFIT_Z)              # hanging clothes + shelves
    cr.box(1.82, X1, Y0, -1.12, 0, 0.55)                                # bag + stuff in the corner
    cr.box(1.60, 2.06, -1.12, -0.86, 0, 0.78)                           # wire cart with a tray

    # loft bed (-x wall) over a long desk; posts 8 cm, end frames are rung ladders
    lo = _Body(w, "loft")
    for x in ((-2.12, -2.04), (-1.11, -1.03)):
        for y in ((-0.61, -0.53), (1.52, 1.60)):
            lo.box(*x, *y, 0, 2.05)
    lo.box(-2.12, -1.04, -0.55, 1.54, 1.40, 1.76)                       # deck, mattress, bedding
    lo.box(-1.11, -1.04, -0.55, 1.54, 1.76, 1.98)                       # guard rail
    lo.box(-2.12, -1.04, -0.61, -0.53, 0.78, 1.40)                      # foot frame rungs
    lo.box(-2.12, -1.04, 1.52, 1.60, 0.78, 1.40)                        # head frame rungs
    lo.box(-2.12, -1.05, -0.50, 1.50, 0.70, 0.78)                       # desk top
    lo.box(-2.12, -1.24, -0.50, 1.50, 0, 0.70)                          # pedestal, bins, cables

    # bunk (+x wall)
    bu = _Body(w, "bunk")
    for x in ((1.11, 1.19), (2.04, 2.12)):
        for y in ((-0.45, -0.37), (1.60, 1.68)):
            bu.box(*x, *y, 0, 1.98)
    bu.box(1.12, X1, -0.40, 1.64, 0, 0.80)                              # lower bunk + stuff under it
    bu.box(1.12, X1, -0.40, 1.64, 1.40, 1.74)                           # upper deck + mattress
    bu.box(1.11, 1.17, -0.40, 1.64, 1.74, 1.90)                         # upper guard rail
    bu.box(1.11, X1, -0.45, -0.37, 0.80, 1.40)                          # foot frame rungs
    bu.box(1.11, X1, 1.60, 1.68, 0.80, 1.40)                            # head frame rungs

    # window desk + clutter along the window wall
    wd = _Body(w, "window_desk")
    wd.box(-0.15, 0.90, 1.13, WINDOW["sill_y"], 0.70, 0.78)
    wd.box(-0.15, 0.90, 1.30, WINDOW["sill_y"], 0, 0.70)
    wd.box(-1.00, -0.15, 1.55, WINDOW["sill_y"], 0, 0.95)              # cart, tower fan, lamp base
    wd.box(0.90, 1.11, 1.55, Y1, 0, 0.90)                               # bags by the bunk head

    # floor clutter: task chairs (star base + seat as a cylinder, back as a box) and a backpack
    fl = _Body(w, "floor_clutter")
    for name, (x, y), back in (("chair_loft_window", (-0.83, 1.21), (-1.06, -0.98, 0.98, 1.44)),
                               ("chair_loft_foot", (-0.82, -0.20), (-1.07, -0.99, -0.43, 0.03)),
                               ("chair_window", (0.51, 0.90), (0.29, 0.73, 1.10, 1.18))):
        fl.cyl((x, y, 0.0), (x, y, 0.53), 0.28, name=name)
        fl.box(*back, 0.53, 0.95)
    fl.box(0.76, 1.09, -0.23, 0.13, 0, 0.40, name="backpack")


# ---------------------------------------------------------------------------- door
def _door(w):
    x0, x1, yd, t, h = DOOR["x0"], DOOR["x1"], DOOR["y"], DOOR["t"], DOOR["h"]
    a0, a1 = ALCOVE["x0"], ALCOVE["x1"]
    v = dict(role="vis")
    # hollow-metal frame: jambs + header + stops, threshold (visual; the alcove proxies collide)
    w.box(a0, x0 - 0.002, yd - 0.07, yd + 0.008, 0, SOFFIT_Z, "yr_trim", **v)
    w.box(x1 + 0.002, a1, yd - 0.07, yd + 0.008, 0, SOFFIT_Z, "yr_trim", **v)
    w.box(a0, a1, yd - 0.07, yd + 0.008, h + 0.006, SOFFIT_Z, "yr_trim", **v)
    w.box(x0 - 0.02, x1 + 0.02, yd - t - 0.03, yd - t - 0.012, h - 0.01, h + 0.006, "yr_trim", **v)
    w.box(a0, a1, yd - 0.08, yd + 0.01, -0.005, 0.006, "yr_brushed", **v)

    # leaf on the hinge (+x edge, pin at the room face), opening into the room about -z
    d = _Body(w, "door", origin=(x1, yd, 0))
    d.b.add_joint(name="door_hinge", type=HINGE, axis=[0, 0, -1], range=[0, radians(95)],
                  damping=2.0, frictionloss=0.5)
    d.box(x0, x1 - 0.003, yd - t, yd, 0.012, h, "yr_door", "col", name="door_leaf", mass=15)
    # round knob + rose on the room face (collidable so a hand can catch it), 6.4 cm backset
    kx, kz = x0 + 0.064, DOOR["knob_z"]
    d.cyl((kx, yd, kz), (kx, yd + 0.010, kz), 0.030, "yr_brass", "col", mass=0.05)
    d.cyl((kx, yd + 0.010, kz), (kx, yd + 0.045, kz), 0.011, "yr_brass", "col", mass=0.05)
    d.b.add_geom(type=SPHERE, pos=[kx - x1, 0.058, kz], size=[0.028, 0, 0], material="yr_brass",
                 mass=0.1, **_ROLE["col"])
    d.site("door_handle", (kx, yd + 0.058, kz))
    # hallway knob, closer on the room face at the top (hinge side), hinge knuckles (visual)
    d.cyl((kx, yd - t - 0.045, kz), (kx, yd - t, kz), 0.024, "yr_brass", **v)
    d.box(x1 - 0.48, x1 - 0.12, yd, yd + 0.055, h - 0.135, h - 0.06, "yr_closer", **v)
    for z in (0.28, 1.17, 2.06):
        d.cyl((x1 + 0.004, yd + 0.004, z - 0.05), (x1 + 0.004, yd + 0.004, z + 0.05), 0.009, "yr_brass", **v)


# ---------------------------------------------------------------------------- fridge + microwave
def _fridge(w):
    f = FRIDGE
    x0, x1, back, front, h, t = f["x0"], f["x1"], f["back"], f["front"], f["h"], f["door_t"]
    face = front + t
    b = _Body(w, "fridge", origin=((x0 + x1) / 2, (back + front) / 2, 0))
    b.box(x0, x1, back, front, 0.0, h, "yr_black", "col", name="fridge_body")
    # freezer door (fixed) on top, its grip lip and the energy label
    b.box(x0 + 0.003, x1 - 0.003, front, face, f["split"] + 0.006, h - 0.004, "yr_black", "col")
    b.box(x0 + 0.003, x1 - 0.003, face, face + 0.012, f["split"] + 0.006, f["split"] + 0.022, "yr_black_matte", "vis")
    b.box(x1 - 0.17, x1 - 0.04, face, face + 0.001, h - 0.12, h - 0.05, "yr_label", "vis")
    b.box(x0 + 0.01, x1 - 0.01, front, front + 0.004, 0.0, 0.045, "yr_black_matte", "vis")   # toe grille
    # white liner + shelf, seen when the door is open
    b.box(x0 + 0.03, x1 - 0.03, front, front + 0.002, 0.08, f["split"] - 0.03, "yr_liner", "vis")
    b.box(x0 + 0.03, x1 - 0.03, front + 0.002, front + 0.006, 0.30, 0.31, "yr_liner_edge", "vis")

    # microwave on top: body, door glass on the left, handle + panel on the right (-x)
    mw = MICROWAVE
    my0, my1 = h + 0.003, h + 0.003 + mw["h"]
    b.box(x0, x1, mw["front"] - mw["depth"], mw["front"], my0, my1, "yr_black", "col", name="microwave")
    b.box(x0 + 0.13, x1 - 0.03, mw["front"], mw["front"] + 0.004, my0 + 0.04, my1 - 0.04, "yr_mw_glass", "vis")
    b.box(x0 + 0.03, x0 + 0.11, mw["front"], mw["front"] + 0.003, my0 + 0.06, my1 - 0.04, "yr_black_matte", "vis")
    b.box(x0 + 0.115, x0 + 0.13, mw["front"] + 0.004, mw["front"] + 0.028, my0 + 0.04, my1 - 0.04, "yr_brushed",
          "vis")

    # main door, hinged on its +x front corner: the leaf lies along -x from the pin and positive
    # rotation about -z swings it toward +y, into the room (same convention as the room door)
    door = _Body(b, "fridge_door", origin=(x1, face, 0))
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


# ---------------------------------------------------------------------------- light switch + fixture
def _switch(spec, w):
    s = SWITCH
    x, y, z = s["x"], s["y"], s["z"]
    w.box(x - 0.0375, x + 0.0375, y - 0.004, y + 0.008, z - 0.0605, z + 0.0605, "yr_plastic", "vis")
    w.box(x - 0.045, x + 0.045, y - 0.03, y - 0.004, z - 0.07, z + 0.07, "yr_wall", "vis", shadow=False)
    # The room starts with the light ON: qpos0 = ref = SWITCH_ON. The body is built pre-tilted by the
    # same angle, so the rocker's tilt from the plate always equals qpos (top pressed in when > 0).
    sb = _Body(w, "light_switch_body", origin=(x, y + 0.024, z),
               quat=[np.cos(SWITCH_ON / 2), np.sin(SWITCH_ON / 2), 0, 0])
    sb.b.add_joint(name="light_switch", type=HINGE, axis=[1, 0, 0], range=[-0.3, 0.3], ref=SWITCH_ON,
                   frictionloss=0.05, damping=0.01)
    sb.b.add_geom(type=BOX, size=[0.012, 0.008, 0.03], material="yr_plastic", mass=0.01, name="light_switch_rocker",
                  **_ROLE["col"])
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
def _hamper(w):
    """Round lattice laundry basket: a bottom disc and 14 wall staves (open top)."""
    hp = HAMPER
    x, y, r, h = hp["x"], hp["y"], hp["r"], hp["h"]
    c = _Body(w, "hamper", origin=(x, y, 0))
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


def _trash_bin(w):
    """The blue recycling bin: open-top box with 1.2 cm walls, label on the front."""
    tb = TRASH_BIN
    x0, x1, y0, y1, h = tb["x0"], tb["x1"], tb["y0"], tb["y1"], tb["h"]
    c = _Body(w, "trash_bin", origin=((x0 + x1) / 2, (y0 + y1) / 2, 0))
    t = 0.012
    c.box(x0, x1, y0, y1, 0, t, "yr_bin", "col")
    c.box(x0, x0 + t, y0, y1, 0, h, "yr_bin", "col")
    c.box(x1 - t, x1, y0, y1, 0, h, "yr_bin", "col")
    c.box(x0 + t, x1 - t, y0, y0 + t, 0, h, "yr_bin", "col")
    c.box(x0 + t, x1 - t, y1 - t, y1, 0, h, "yr_bin", "col")
    c.box(x0 + 0.05, x1 - 0.05, y1, y1 + 0.002, 0.12, 0.27, "yr_bin_label", "vis")
    c.site("trash_bin_opening", ((x0 + x1) / 2, (y0 + y1) / 2, h))


def _props(w):
    _hamper(w)
    _trash_bin(w)
    # laundry: flat rigid "cloth" boxes (same collision box/mass/friction as units_triple)
    # default spots (hinge tasks leave them here): on open carpet, clear of every spawn rect
    spots = [(0.05, -0.68, 0.3), (0.36, -0.45, -0.5), (0.22, -1.00, 1.1)]
    looks = [("shirt", "shirt_dark"), ("denim", "denim_dark"), ("towel", "towel_stripe")]
    for i, ((x, y, yaw), (m0, m1)) in enumerate(zip(spots, looks)):
        lb = _Body(w, f"laundry_{i}", origin=(x, y, 0.016), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        lb.b.add_freejoint(name=f"laundry_{i}_free")
        lb.b.add_geom(type=BOX, size=[0.14, 0.10, 0.015], material=f"yr_{m0}", mass=0.3, friction=[1.2, 0.01, 0.001],
                      **_ROLE["col"])
        detail = {0: [((0.06, 0.0), (0.03, 0.06))],                                  # collar band
                  1: [((0.0, 0.0), (0.13, 0.004)), ((0.12, 0.0), (0.012, 0.095))],  # seam, waistband
                  2: [((0.10, 0.0), (0.012, 0.095)), ((-0.10, 0.0), (0.012, 0.095))]}[i]
        for (px, py), (sx, sy) in detail:
            lb.b.add_geom(type=BOX, pos=[px, py, 0.017], size=[sx, sy, 0.002], material=f"yr_{m1}",
                          **_ROLE["vis"], density=0.0)
    tbag = _Body(w, "trash_bag", origin=(-0.12, -0.30, 0.076))
    tbag.b.add_freejoint(name="trash_bag_free")
    tbag.b.add_geom(type=ELLIPSOID, size=[0.10, 0.085, 0.075], material="yr_bag", mass=0.4, **_ROLE["col"])
    tbag.b.add_geom(type=ELLIPSOID, pos=[0, 0, 0.075], size=[0.025, 0.025, 0.03], material="yr_bag",
                    **_ROLE["vis"], density=0.0)


# ---------------------------------------------------------------------------- lights + cameras
def _lights(spec):
    wb = spec.worldbody
    spot, directional = mujoco.mjtLightType.mjLIGHT_SPOT, mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    # the ceiling fixture: the room's main light, casts the robot's shadows
    wb.add_light(name="ceiling_light", type=spot, pos=[LIGHT["x"], LIGHT["y"], CEIL_Z - 0.07], dir=[0, 0, -1],
                 diffuse=[0.56, 0.54, 0.49], specular=[0.12, 0.12, 0.11], ambient=[0.12, 0.12, 0.11],
                 attenuation=[1, 0, 0.02], cutoff=80, exponent=1, castshadow=True)
    # soft fill from the room side (no shadows), so the robot isn't flat black where the spot misses
    wb.add_light(name="room_fill", type=directional, pos=[0, 0, 3], dir=[0.35, 0.45, -0.82],
                 diffuse=[0.24, 0.24, 0.25], specular=[0.03, 0.03, 0.03], castshadow=False)
    # night city glow through the window (stays on with the switch OFF)
    wb.add_light(name="window_glow", type=spot, pos=[0.0, Y1 - 0.15, 1.9], dir=[0, -1, -0.45],
                 diffuse=[0.10, 0.12, 0.17], specular=[0, 0, 0], attenuation=[1, 0, 0.05], cutoff=80,
                 exponent=1, castshadow=False)
    spec.visual.headlight.ambient = [0.06, 0.06, 0.06]
    spec.visual.headlight.diffuse = [0.14, 0.14, 0.14]
    spec.visual.headlight.specular = [0.02, 0.02, 0.02]
    spec.stat.extent = 4.5
    spec.stat.center = [0.0, 0.0, 1.1]
    spec.visual.map.shadowclip = 0.9
    spec.visual.map.znear = 0.005
    spec.visual.global_.fovy = 60      # default free camera: the room is small


def _cameras(w):
    for name, eye, tgt, fovy in [
        # cam_door: under the entry soffit, looking past the open floor to the window wall
        ("cam_door", (0.05, -1.45, 2.35), (0.25, 1.20, 0.45), 75),
        # cam_window: high over the window desk, looking back at the door, closets, fridge, switch, bin
        ("cam_window", (0.0, 1.50, 2.35), (-0.35, -1.50, 0.70), 72),
        # cam_corner: in front of the loft's foot, looking across the floor to the bunk and the hamper
        ("cam_corner", (-0.80, -0.85, 2.40), (1.45, 0.25, 0.10), 64),
    ]:
        w.b.add_camera(name=name, pos=eye, quat=look_at_quat(eye, tgt), fovy=fovy)
    # straight down, orthographic, +x right / +y up; fovy is the frustum height in meters
    w.b.add_camera(name="cam_plan", pos=[0.0, 0.0, 8.0], quat=[1, 0, 0, 0], fovy=4.45,
                   proj=mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC)


# ---------------------------------------------------------------------------- entry points
def build_room(spec: mujoco.MjSpec) -> None:
    _materials(spec)
    w = _Body(spec.worldbody)
    _scan(spec, w)
    _backing(w)
    _proxies(w)
    _door(w)
    _fridge(w)
    _switch(spec, w)
    _props(w)
    w.site("robot_spawn", (*LAYOUT["robot_spawn"], 0.0), 0.03)
    _lights(spec)
    _cameras(w)


def sync_lights(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Ceiling light, its lens glow and the scan's self-illumination follow the wall switch."""
    on = data.joint("light_switch").qpos[0] > 0
    model.light("ceiling_light").active = on
    model.light("room_fill").active = on
    model.material("lightbox_lens").emission = 1.0 if on else 0.0
    for name, (e_on, e_off) in _EMISSION.items():
        model.material(name).emission = e_on if on else e_off
