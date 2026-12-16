"""Measured dorm with EECS Time furniture and photo finishes. All distances in MuJoCo metres.

Looking from the hallway: +y toward the windows, -x loft/shelf, +x bunk/hinge.
Keep all operating parts in the simulation. Blender reads the same model and qpos.
"""
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from ..spec import look_at_quat
from . import yash_room as room
from . import yash_room_common as scan
from .hd_beds import build_beds, build_chair
from .hd_closets import build_closets
from .hd_entry import ENTRY_LEFT, ENTRY_RIGHT, LIGHTS_SPAWN, PLATE_Z, SHELF_MID, build_entry
from .hd_backpack import build_backpack
from .hd_purifier import build_purifier
from .hd_props import build_props
from .hd_shoes import build_shoes
from .hd_study import build_study
from .yash_room_common import Body, CEIL_Z, SOFFIT_Z, WINDOW, X0, X1, Y0, Y1

ASSETS = Path(__file__).resolve().parents[2] / "assets/dorm_hd"
LAYOUT = dict(scan.LAYOUT, spawn=dict(scan.LAYOUT["spawn"], lights_off=LIGHTS_SPAWN),
              task_camera=dict(scan.LAYOUT["task_camera"], lights_off="cam_shelf"))


@cache
def _pixels(name):
    with Image.open(ASSETS / name) as image:
        if name == "carpet.jpg":
            # Cycles gets the full, scan-registered 4K map. Keep policy rendering cheap.
            image.draft("RGB", (1024, 1001))
        image.thumbnail((1536, 1536))
        img = image.convert("RGB")
        return img.size, img.tobytes()


def _materials(spec):
    photos, _ = room._materials(spec)
    for tile in ("oak", "paint", "vinyl", "berkeley", "carpet"):
        (width, height), data = _pixels(tile + (".jpg" if tile == "carpet" else ".webp"))
        t = spec.add_texture(name="hd_" + tile, type=mujoco.mjtTexture.mjTEXTURE_2D,
                             width=width, height=height, nchannel=3)
        t.data = data
    for name, texture, meters, color in (
        ("wood", "oak", 1.8, (1, 1, 1)),
        ("maple_dark", "oak", 1.8, (.67, .58, .53)),
        ("wall", "paint", .96, (1, .99, .95)),
        ("white", "paint", .96, (1, 1, .99)),
        ("ceiling", "paint", .96, (1, 1, .98)),
    ):
        mat = spec.material("yr_" + name)
        mat.textures = ["", "hd_" + texture] + [""] * 8
        mat.texuniform = True
        mat.texrepeat = [1/meters] * 2
        mat.rgba = [*color, 1]
    room._mat(spec, "hd_floor", [1]*4, texture="hd_carpet", specular=0)
    room._mat(spec, "hd_hall", [1]*4, texture="hd_vinyl", texuniform=True, texrepeat=(1/.62, 1/.62))
    room._mat(spec, "hd_hall_light", [1, .92, .75, 1], emission=1.)
    room._mat(spec, "hd_view", [.82, .9, 1, 1], texture="hd_berkeley", emission=.95, specular=0)
    room._mat(spec, "hd_glazing", [.6, .77, .89, .08], specular=.85, shininess=.95)
    return photos


def _architecture(spec, w, photos):
    w.b.add_geom(name="floor", type=scan.PLANE, size=[2.3, 2.3, .05], **scan.ROLE["proxy"])
    room._quad(spec, w, "carpet", (X0, Y0, .0001), (X1-X0, 0, 0), (0, Y1-Y0, 0), "hd_floor")
    top, t = CEIL_Z + .02, .15
    a, b, h, k = (WINDOW[key] for key in ("x0", "x1", "z0", "z1"))
    for name, x, edge in (("loft_wall", X0, X0-t), ("bunk_wall", X1, X1+t)):
        wall = Body(w, name, (x, 0, 0))
        wall.box(x, edge, Y0-t, Y1+t, 0, top, "yr_wall", "col")
        sign = 1 if x == X0 else -1
        wall.box(x, x+sign*.011, scan.CLOSET_Y, Y1, 0, .1, "yr_cove", "vis")
        for j in range(4):
            start = -.48 + j*.522
            wall.box(x, x+sign*.011, start, start+.520, 1.43, 2.445, "yr_wall_tackboard", "vis")
    wall = Body(w, "window_wall")
    for x, xx, z, zz in ((X0, a, 0, top), (b, X1, 0, top), (a, b, 0, h), (a, b, k, top)):
        wall.box(x, xx, Y1, Y1+t, z, zz, "yr_wall", "col")
    wall = Body(w, "entry_wall")
    for x, xx, z in ((X0, ENTRY_LEFT, 0), (ENTRY_RIGHT, X1, 0), (ENTRY_LEFT, ENTRY_RIGHT, SOFFIT_Z)):
        wall.box(x, xx, Y0-t, Y0, z, top, "yr_wall", "col")
    room._ceiling(Body(w, "ceiling"))

    # A short return beyond the threshold gives the open door depth. The
    # hall is an illustrative continuation outside the measured room bounds.
    hall = Body(w, "hallway")
    hall.box(-2.4, 2.4, -3.91, Y0, -.04, 0, "hd_hall", "vis")
    hall.box(-2.4, 2.4, -3.96, -3.91, 0, 2.57, "yr_wall", "col")
    hall.box(-2.4, 2.4, -3.91, -3.894, 0, .106, "yr_cove", "vis")
    hall.box(-2.4, 2.4, -3.91, Y0-t, 2.57, 2.63, "yr_ceiling", "ceil")
    hall.box(-.59, .59, -3.26, -2.99, 2.54, 2.57, "hd_hall_light", "ceil", shadow=False)
    for side in (-1, 1):
        p = side * 2.4
        hall.box(p, p+side*.05, -3.91, Y0-t, 0, 2.57, "yr_wall", "col")
        hall.box(p*.54, p*.54+side*.88, -3.91, -3.88, 0, 2.25, "yr_door", "vis")
        hall.box(p*.54, p*.54+side*.88, -3.91, -3.87, 2.25, 2.30, "yr_trim", "vis")
    room._posters(spec, Body(w, "bunk_posters"), photos)


def _drapery(spec, w, label, edge, direction):
    """Hanging pleats with a soft uneven hem and gathers at the track."""
    s, v = np.meshgrid(np.linspace(0, 1, 129), np.linspace(0, 1, 21))
    angle = 2*np.pi * (11*s + .15*v*np.sin(24*s+v))
    x = edge + direction*(.45*s + .018*np.sin(v*4+s*3))
    y = 1.928 + (.039-.01*v)*np.cos(angle) + .007*np.sin(8*s + 3*v)
    z = 2.39 - v*(2.321+.017*np.sin(13*s)+.011*np.cos(angle))
    vertices = np.stack([x, y, z], -1)
    indices = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    a, b = indices, indices+1
    c, d = b+x.shape[1], a+x.shape[1]
    faces = np.vstack((np.c_[a, c, b], np.c_[a, d, c]))
    if direction < 0:
        faces = faces[:, ::-1]
    # The walkthrough pleat tile supplies color; modeled folds carry shadows.
    spec.add_mesh(name=label, uservert=vertices.ravel(), userface=faces.ravel(),
                  usertexcoord=np.stack([2*s, v*2.7], -1).ravel(),
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    w._add("vis", "yr_curtain", label, True, None, type=room.MESH, meshname=label)
    w.box(edge, edge+direction*.46, 1.88, 1.97, .065, 2.39)
    w.box(edge, edge+direction*.46, 1.904, 1.96, 2.37, 2.40, "yr_alu", "vis")


def _windows(spec, w):
    l, r, bottom, top = (WINDOW[k] for k in ("x0", "x1", "z0", "z1"))
    frame = Body(w, "window")
    # EECS Time's Berkeley hills panorama and exterior diagonal steel braces.
    room._quad(spec, frame, "view", (-6, 5, -1.7), (12, 0, 0), (0, 0, 6.766), "hd_view")
    for sign in (-1, 1):
        room._beam(frame, (0, 2.55, 3.06), (sign*1.73, 2.55, .59), .16, .19, (0, 1, 0), "yr_trim", "vis")
    for z in (bottom, top-.04):
        frame.box(l, r, 1.99, 2.135, z, z+.04, "yr_alu", "col")
    for x in (l, r-.044):
        frame.box(x, x+.044, 2.0, 2.135, bottom, top, "yr_alu", "col")

    # Two overlapping leaves on different tracks. Sash, grip and glass travel together.
    center = (l+r)/2
    for side, sign, edge in (("left", -1, l), ("right", 1, r)):
        outside, inside = sorted((edge-sign*.044, center+sign*.60))
        frame.box(outside, inside, 2.111, 2.117, bottom+.04, top-.04, "hd_glazing", "col")
        track = 2.035 if sign < 0 else 2.08
        panel = Body(frame, "sash_"+side, (center, track, bottom))
        panel.b.add_joint(name="window_"+side+"_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
                          axis=[sign, 0, 0], range=[0, .49], damping=7, frictionloss=2.0)
        for x in (center+sign*.606, center-sign*.014):
            panel.box(x-.016, x+.016, track-.016, track+.016, bottom+.042, top-.042,
                      "yr_alu", "col", mass=.54)
        for z in (bottom+.041, top-.073):
            panel.box(center, center+sign*.608, track-.015, track+.015, z, z+.032, "yr_alu", "col", mass=.35)
        panel.box(center, center+sign*.59, track-.003, track+.003, bottom+.072, top-.072,
                  "hd_glazing", "col", mass=7)
        x = center+sign*.606
        panel.box(x-.011, x+.011, track-.068, track-.016, 1.26, 1.40, "yr_closer", "col", mass=.12)
        panel.site("window_"+side+"_grip", (x, track-.055, 1.33))
        _drapery(spec, Body(w, "drape_"+side), "curtain_"+side, edge-sign*.089, sign)

    y = WINDOW["sill_y"]
    radiator = Body(w, "radiator")
    radiator.box(l, r, y, Y1, 0, bottom, "yr_heater", "col")
    radiator.box(l, r, y-.006, y, .1, bottom-.1, "yr_white", "vis")
    for i in range(8):
        z = .18 + i*.066
        radiator.box(l+.045, r-.045, y-.01, y-.006, z, z+.01, "yr_heater_slot", "vis")
    radiator.box(l+.05, r-.05, y+.018, y+.118, bottom, bottom+.003, "yr_shadow", "vis")
    for i in range(6):
        yc = y+.025+.016*i
        radiator.box(l+.05, r-.05, yc, yc+.011, bottom+.003, bottom+.009, "yr_heater", "vis")


def _window_items(spec, w):
    tower = Body(w, "tower_fan", (-.865, 1.73, 0))
    tower.cyl((-.865, 1.73, 0), (-.865, 1.73, .035), .103, "yr_fan", "col")
    tower.cyl((-.865, 1.73, .035), (-.865, 1.73, 1), .071, "yr_white", "col")
    tower.box(-.904, -.826, 1.655, 1.676, .18, .89, "yr_charcoal", "vis")
    for x in np.linspace(-.904, -.826, 10):
        tower.box(x-.001, x+.001, 1.653, 1.655, .18, .89, "yr_heater_slot", "vis")
    tower.cyl((-.865, 1.73, 1), (-.865, 1.73, 1.003), .06, "yr_screen_off", "vis")
    lamp = Body(w, "floor_lamp", (-.45, 1.71, 0))
    lamp.cyl((-.45, 1.71, 0), (-.45, 1.71, .02), .14, "yr_trim", "col")
    lamp.cyl((-.45, 1.71, .02), (-.45, 1.71, 1.375), .012, "yr_trim", "col")
    room._ell(lamp, (-.45, 1.71, 1.50), .145, "yr_lamp_globe", "col", shadow=False)
    heater = Body(w, "space_heater", (-.642, 1.705, 0))
    room._soft(spec, heater, (-.642, 1.705, .245), (.068, .094, .245), "yr_chair_black", e=.2)
    heater.box(-.710, -.574, 1.611, 1.799, 0, .49)
    for i in range(13):
        z = .09 + .026*i
        heater.box(-.692, -.592, 1.609, 1.619, z, z+.009, "yr_alu", "vis")
    suitcase = Body(w, "suitcase", (1, 1.69, 0))
    room._soft(spec, suitcase, (1, 1.69, .35), (.093, .14, .31), "yr_black_cloth", e=.16)
    suitcase.box(.907, 1.093, 1.55, 1.83, 0, .66)
    for x in (.94, 1.06):
        for y in (1.61, 1.78):
            room._ell(suitcase, (x, y, .024), .024, "yr_chair_black")
    bag = Body(w, "window_bag", (1, 1.69, .66))
    room._soft(spec, bag, (1, 1.69, .76), (.10, .155, .10), "yr_red", e=.52, yaw=.12)
    bag.box(.90, 1.10, 1.535, 1.845, .66, .86)


def _appliances(spec, w, photos):
    # Preserve the calibrated combined mass and gripping sites. The microwave
    # is fixed to the cabinet, and its glass and control panel face the aisle.
    fridge, _ = scan.fridge(w)
    spec.geom("microwave").material = "yr_microwave"
    f, mw = scan.FRIDGE, scan.MICROWAVE
    mid = (f["x0"]+f["x1"])/2
    room._decal(spec, fridge, photos, "fridge_front", (mid, f["front"]+f["door_t"]+.0015, .67),
                (0, 1, 0), size=(.46, .236))
    room._decal(spec, fridge, photos, "microwave_front", (mid, mw["front"]+.0045, .93),
                (0, 1, 0), size=(.468, .254))


def _cameras(w):
    scan.cameras(w)
    for name, eye, target, fov in [
        ("cam_interior", (-.077, -1.45, 1.315), (-.077, 1.12, 1.33), 90),
        ("cam_entry", (.52, 1.39, 1.50), (-.01, -1.46, 1.28), 63),
        ("cam_threshold", (.19, -2.76, 1.55), (-.15, -.78, 1.39), 60),
        ("cam_switch", (.21, -1.56, 1.395), (ENTRY_LEFT, SHELF_MID, PLATE_Z), 32),
        ("cam_desk", (-.20, -.64, 1.287), (-1.6, .35, 1.02), 42),
        ("cam_purifier", (.22, -.43, .606), (1.04, -.055, .222), 41),
        ("cam_fan", (.327, 1.18, 1.17), (.684, 1.645, .953), 45),
        ("cam_bunk", (-.55, -1.16, 1.56), (1.31, .55, 1.14), 65),
        ("cam_clamp", (.11, -.99, 1.84), (1.09, -.38, 1.968), 33),
        ("cam_wardrobe", (.90, -.78, 1.59), (1.305, -1.8, 1.58), 67),
    ]:
        w.b.add_camera(name=name, pos=eye, quat=look_at_quat(eye, target), fovy=fov)


def build_room(spec):
    spec.compiler.degree = False
    photos = _materials(spec)
    w = Body(spec.worldbody)
    _architecture(spec, w, photos)
    _windows(spec, w)
    _window_items(spec, w)
    build_entry(spec, w)
    build_closets(spec, w)
    build_beds(spec, w)
    build_shoes(spec, w)
    build_study(spec, w, photos)
    build_purifier(spec, w)
    build_backpack(spec, w)
    for name, (dx, dy, yaw) in room.CHAIR_POSE.items():
        x, y = scan.CHAIRS[name]
        # Slide the window chair under the laptop to clear the right-hand drawer bank.
        build_chair(spec, w, name, .17 if name == "chair_window" else x+dx, y+dy, yaw)
    _appliances(spec, w, photos)
    build_props(spec, w)
    w.site("robot_spawn", (*LAYOUT["robot_spawn"], 0), .03)
    _cameras(w)
    room._lights(spec)
    # Sky and hallway remain lit independently of the room switch.
    sky = spec.light("window_glow")
    # Directional sky and upward fill avoid back-facing spotlight artifacts
    # on the exterior panorama in the classic OpenGL viewer.
    sky.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    bounce = spec.light("ceiling_bounce")
    bounce.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    bounce.diffuse = [.32, .28, .23]
    spec.light("ceiling_light").diffuse = [.62, .565, .495]
    sky.diffuse = [.22, .29, .37]
    sky.ambient = [.09, .105, .13]
    sky.pos = [0, 1.97, 1.68]
    sky.attenuation = [1, 0, .036]
    spec.worldbody.add_light(name="hall_light", type=mujoco.mjtLightType.mjLIGHT_SPOT,
                             pos=[0, -2.83, 2.26], dir=[0, .25, -1], cutoff=76, exponent=1,
                             diffuse=[.40, .36, .28], attenuation=[1, 0, .14], castshadow=True)
    # Give every visible part and contact shape a stable label in the renderer
    # and segmentation output, including legacy chair and appliance details.
    for body in spec.bodies:
        for i, g in enumerate(body.geoms):
            if not g.name and g.material.startswith(("yr_", "hd_")):
                g.name = f"{body.name}_{g.material}_{i}"


def sync_lights(model, data):
    room.sync_lights(model, data)
