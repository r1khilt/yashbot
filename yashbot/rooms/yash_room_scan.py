"""Our actual dorm room as the phone 3D scan itself (room "yash_room_scan"). The default room,
yash_room, is the same room rebuilt as clean parametric geometry; both share their measurements,
LAYOUT and parametric parts through yash_room_common.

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
  parametric drawn and colliding: door leaf, mini fridge + microwave (a free body) + fridge door, light switch,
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
    fridge_free        freejoint of body `fridge` (the fridge + microwave, 31 kg, on sliders)
  sites (all in site group 4, so default viewers don't draw them)
    door_handle, fridge_handle, light_switch_paddle,
    hamper_opening, trash_bin_opening (center of the open top), robot_spawn (floor),
    fridge_home, fridge_yash_spot (floor), fridge_front, fridge_grip_{fl,fr,lf,lb,rf,rb} (on the fridge)
  bodies
    hamper, trash_bin (static, open-top containers); fridge (free)
  lights / geoms / materials
    light ceiling_light, geom lightbox_lens, material lightbox_lens
  cameras
    cam_door, cam_window, cam_corner, cam_fridge (down the corridor: the fridge's nook and the
    loft's foot), cam_plan (orthographic, straight down: hide geom group 1)
sync_lights(model, data): with the switch OFF the ceiling light, its lens glow and most of the
scan's self-illumination go out (night outside: only a dim glow from the window remains).

Geom groups: 0 parametric parts (drawn + colliding), 1 all ceiling geometry (visual), 2 scan and
other visual detail, 3 invisible collision proxies (the G1's collision meshes also live there).
"""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .yash_room_common import (ALCOVE, BACKPACK, BEAM_W, BEAM_Z, BEAMS_X, BUNK, BUNK_HEAD_BAGS, CART, CEIL_Z,
                               CHAIRS, CLOSET_CLOTHES, CLOSET_Y, CORNER_BAG, FRIDGE, LAYOUT, LEFT_DRESSER, LIGHT,
                               LOFT, LOFT_DESK, PLANE, RIGHT_DRESSERS, ROLE, SOFFIT_Y, SOFFIT_Z, SWITCH, TOWELS,
                               TRASH_BIN, WINDOW, WINDOW_CLUTTER, WINDOW_DESK, X0, X1, Y0, Y1, Body, cameras,
                               door, fridge, part_materials, props, switch)

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "yash_room"

# scanned objects replaced by parametric ones: faces whose centroid is inside are dropped
CUTS = {
    "door": (-0.375, 0.558, -2.16, -1.97, 0.015, 2.395),
    "fridge": (-1.81, -1.305, -2.08, -1.49, 0.015, 1.085),
    "trash_bin": (-2.13, -1.82, -1.63, -1.27, 0.012, 0.43),
    "hamper": (1.58, 2.08, -0.90, -0.455, 0.012, 0.70),
    "switch": (SWITCH["x"] - 0.045, SWITCH["x"] + 0.045, SWITCH["y"] - 0.07, SWITCH["y"] + 0.06,
               SWITCH["z"] - 0.07, SWITCH["z"] + 0.07),               # scan noise over the plate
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


# ---------------------------------------------------------------------------- materials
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

    part_materials(spec, _mat)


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
                         rgba=[0, 0, 0, 0], **ROLE["proxy"])
    floor.castshadow = False

    walls = Body(w, "walls")
    T = 0.2
    walls.box(X0 - T, X0, Y0 - T, Y1 + T, 0, CEIL_Z)
    walls.box(X1, X1 + T, Y0 - T, Y1 + T, 0, CEIL_Z)
    walls.box(X0, ALCOVE["x0"], Y0 - T, Y0, 0, CEIL_Z)                 # entry wall, both sides of the door
    walls.box(ALCOVE["x1"], X1, Y0 - T, Y0, 0, CEIL_Z)
    walls.box(ALCOVE["x0"], ALCOVE["x1"], Y0 - T, Y0 - 0.05, SOFFIT_Z, CEIL_Z)   # above the door
    walls.box(X0, X1, Y1, Y1 + T, 0, CEIL_Z, name="window_glazing")  # window wall incl. the glass
    walls.box(WINDOW["x0"], WINDOW["x1"], WINDOW["sill_y"], Y1, 0, WINDOW["z0"])   # sill / heater box

    # entry: the two closet runs flanking the door alcove
    cc, tw = CLOSET_CLOTHES, TOWELS
    cl = Body(w, "closet_left")
    cl.box(ALCOVE["left"], ALCOVE["x0"], Y0, ALCOVE["y"], 0, SOFFIT_Z)  # end wall with the shelving
    cl.box(LEFT_DRESSER["x0"], LEFT_DRESSER["x1"], Y0, CLOSET_Y, 0, LEFT_DRESSER["h"])   # dresser
    cl.box(X0, ALCOVE["left"], cc["back"], cc["front"], cc["left_z0"], SOFFIT_Z)   # hanging clothes + shelves
    cl.box(X0, FRIDGE["x0"] - 0.005, Y0, TRASH_BIN["y0"] - 0.02, 0, cc["left_z0"])   # corner behind the bin
    cl.box(X0, X0 + 0.08, tw["y0"], tw["y1"], tw["z0"], tw["z1"])      # towels on the bar
    cr = Body(w, "closet_right")
    cr.box(ALCOVE["x1"], ALCOVE["right"], Y0, ALCOVE["y"], 0, SOFFIT_Z)  # end wall at the alcove
    cr.box(RIGHT_DRESSERS["x0"], RIGHT_DRESSERS["x1"], Y0, CLOSET_Y - 0.01, 0, RIGHT_DRESSERS["h"])  # two dressers
    cr.box(ALCOVE["right"], X1, cc["back"], cc["front"], cc["right_z0"], SOFFIT_Z)  # hanging clothes + shelves
    cr.box(CORNER_BAG["x0"], X1, Y0, CORNER_BAG["y1"], 0, CORNER_BAG["h"])   # bag + stuff in the corner
    cr.box(CART["x0"], CART["x1"], CART["y0"], CART["y1"], 0, CART["h"])     # wire cart with a tray

    # loft bed (-x wall) over a long desk; posts 8 cm, end frames are rung ladders
    lf, ld = LOFT, LOFT_DESK
    lo = Body(w, "loft")
    for x in ((lf["x0"], lf["x0"] + lf["post"]), (lf["x1"] - lf["post"], lf["x1"])):
        for y in ((lf["y0"], lf["y0"] + lf["post"]), (lf["y1"] - lf["post"], lf["y1"])):
            lo.box(*x, *y, 0, lf["h"])
    lo.box(lf["x0"], lf["x1"] - 0.01, lf["y0"] + 0.06, lf["y1"] - 0.06, lf["deck"], lf["top"])   # deck, mattress, bedding
    lo.box(lf["x1"] - lf["post"], lf["x1"] - 0.01, lf["y0"] + 0.06, lf["y1"] - 0.06, lf["top"], lf["rail"])  # guard rail
    for y0 in (lf["y0"], lf["y1"] - lf["post"]):                        # foot / head frame rungs
        lo.box(lf["x0"], lf["x1"] - 0.01, y0, y0 + lf["post"], lf["rungs"], lf["deck"])
    lo.box(ld["x0"], ld["x1"], ld["y0"], ld["y1"], ld["z0"], ld["z1"])  # desk top
    lo.box(ld["x0"], -1.24, ld["y0"], ld["y1"], 0, ld["z0"])            # pedestal, bins, cables

    # bunk (+x wall)
    bk = BUNK
    bu = Body(w, "bunk")
    for x in ((bk["x0"], bk["x0"] + bk["post"]), (bk["x1"] - bk["post"], bk["x1"])):
        for y in ((bk["y0"], bk["y0"] + bk["post"]), (bk["y1"] - bk["post"], bk["y1"])):
            bu.box(*x, *y, 0, bk["h"])
    bu.box(bk["x0"] + 0.01, X1, bk["y0"] + 0.05, bk["y1"] - 0.04, 0, bk["low"])   # lower bunk + stuff under it
    bu.box(bk["x0"] + 0.01, X1, bk["y0"] + 0.05, bk["y1"] - 0.04, bk["deck"], bk["top"])   # upper deck + mattress
    bu.box(bk["x0"], bk["x0"] + 0.06, bk["y0"] + 0.05, bk["y1"] - 0.04, bk["top"], bk["rail"])   # upper guard rail
    for y0 in (bk["y0"], bk["y1"] - bk["post"]):                        # foot / head frame rungs
        bu.box(bk["x0"], X1, y0, y0 + bk["post"], bk["low"], bk["deck"])

    # window desk + clutter along the window wall
    wk, wc, bh = WINDOW_DESK, WINDOW_CLUTTER, BUNK_HEAD_BAGS
    wd = Body(w, "window_desk")
    wd.box(wk["x0"], wk["x1"], wk["y0"], wk["y1"], wk["z0"], wk["z1"])
    wd.box(wk["x0"], wk["x1"], 1.30, wk["y1"], 0, wk["z0"])
    wd.box(wc["x0"], wc["x1"], wc["y0"], WINDOW["sill_y"], 0, wc["h"])   # cart, tower fan, lamp base
    wd.box(bh["x0"], bh["x1"], bh["y0"], Y1, 0, bh["h"])                 # bags by the bunk head

    # floor clutter: task chairs (star base + seat as a cylinder, back as a box) and a backpack
    fl = Body(w, "floor_clutter")
    for name, back in (("chair_loft_window", (-1.06, -0.98, 0.98, 1.44)), ("chair_loft_foot", (-1.07, -0.99, -0.43, 0.03)),
                       ("chair_window", (0.29, 0.73, 1.10, 1.18))):
        x, y = CHAIRS[name]
        fl.cyl((x, y, 0.0), (x, y, 0.53), 0.28, name=name)
        fl.box(*back, 0.53, 0.95)
    bp = BACKPACK
    fl.box(bp["x0"], bp["x1"], bp["y0"], bp["y1"], 0, bp["h"], name="backpack")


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


# ---------------------------------------------------------------------------- entry points
def build_room(spec: mujoco.MjSpec) -> None:
    _materials(spec)
    w = Body(spec.worldbody)
    _scan(spec, w)
    _backing(w)
    _proxies(w)
    door(w)
    fridge(w)
    switch(spec, w)
    props(w)
    w.site("robot_spawn", (*LAYOUT["robot_spawn"], 0.0), 0.03)
    _lights(spec)
    cameras(w)


def sync_lights(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Ceiling light, its lens glow and the scan's self-illumination follow the wall switch."""
    on = data.joint("light_switch").qpos[0] > 0
    model.light("ceiling_light").active = on
    model.light("room_fill").active = on
    model.material("lightbox_lens").emission = 1.0 if on else 0.0
    for name, (e_on, e_off) in _EMISSION.items():
        model.material(name).emission = e_on if on else e_off
