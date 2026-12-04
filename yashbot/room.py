"""The Units 1-3 triple as MuJoCo geometry.

STUB: crude boxes that satisfy the CONTRACT below so the env/tasks/visuals can
be built in parallel. The full-fidelity room replaces this file and must keep
every name in the contract.

CONTRACT -- build_room(spec) adds these to spec.worldbody:
  joints
    door_hinge         hinge, 0 = closed, + opens into the room, range [0, 96 deg]
    fridge_door_hinge  hinge, 0 = closed, + opens, range [0, 110 deg]
    light_switch       rocker hinge, range [-0.3, 0.3]; qpos > 0 = ON, < 0 = OFF; holds (frictionloss)
    laundry_{0,1,2}_free, trash_bag_free   freejoints (bodies laundry_{0,1,2}, trash_bag)
  sites
    door_handle, fridge_handle, light_switch_paddle,
    hamper_opening, trash_bin_opening (center of the open top), robot_spawn (floor)
  bodies
    hamper, trash_bin (static, open-top containers)
  lights / geoms / materials
    light ceiling_light, geom lightbox_lens, material lightbox_lens
  cameras
    cam_door, cam_window, cam_corner, cam_plan
sync_lights(model, data): ceiling light + lens glow follow the switch state.
"""
from math import radians

import mujoco
import numpy as np

from .spec import (BED, CLOSET, DESK, DOOR, DRESSER, FRIDGE, LAYOUT, LIGHTBOX, ROOM, rgba,
                   look_at_quat, size_mj, to_mj)

BOX, PLANE, CYL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_CYLINDER
HINGE = mujoco.mjtJoint.mjJNT_HINGE
L, W, H = ROOM["L"], ROOM["W"], ROOM["H"]


def _box(body, x0, x1, y0, y1, z0, z1, color, name=None, **kw):
    """Axis-aligned box from ROOM-frame extents, relative to body origin given in ROOM coords via kw['origin']."""
    origin = kw.pop("origin", None)
    c = to_mj((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    if origin is not None:
        c = c - origin
    return body.add_geom(name=name, type=BOX, pos=c, size=size_mj(x1 - x0, y1 - y0, z1 - z0),
                         rgba=rgba(color) if isinstance(color, str) else color, **kw)


def _container(wb, name, x, z, r, h, color):
    """Open-top square container centered at ROOM (x, z)."""
    b = wb.add_body(name=name, pos=to_mj(x, 0, z))
    o = to_mj(x, 0, z)
    t = 0.015
    _box(b, x - r, x + r, 0, t, z - r, z + r, color, origin=o)
    _box(b, x - r, x - r + t, 0, h, z - r, z + r, color, origin=o)
    _box(b, x + r - t, x + r, 0, h, z - r, z + r, color, origin=o)
    _box(b, x - r, x + r, 0, h, z - r, z - r + t, color, origin=o)
    _box(b, x - r, x + r, 0, h, z + r - t, z + r, color, origin=o)
    b.add_site(name=f"{name}_opening", pos=[0, 0, h], size=[0.02, 0, 0])
    return b


def build_room(spec: mujoco.MjSpec) -> None:
    wb = spec.worldbody
    t = ROOM["wallT"]

    # floor, ceiling, walls (door gap in the x=0 wall)
    wb.add_geom(name="floor", type=PLANE, size=[L / 2 + 1, W / 2 + 1, 0.1], rgba=rgba("carpet"))
    _box(wb, 0, L, H, H + 0.1, 0, W, "ceiling", contype=0, conaffinity=0)
    _box(wb, -t, 0, 0, H, 0, DOOR["z0"], "wall")
    _box(wb, -t, 0, DOOR["h"], H, DOOR["z0"], DOOR["hingeZ"], "wall")
    _box(wb, -t, 0, 0, H, DOOR["hingeZ"], W, "wall")
    _box(wb, L, L + t, 0, H, 0, W, "wall")
    _box(wb, 0, L, 0, H, -t, 0, "wall")
    _box(wb, 0, L, 0, H, W, W + t, "wall")

    # door: hinge at z=hingeZ on the x=0 wall, opens into +x
    hinge = to_mj(0, 0, DOOR["hingeZ"])
    door = wb.add_body(name="door", pos=hinge)
    door.add_joint(name="door_hinge", type=HINGE, axis=[0, 0, -1], range=[0, radians(DOOR["maxOpenDeg"])],
                   damping=2.0, frictionloss=0.5)
    _box(door, 0, DOOR["leafT"], 0, DOOR["h"], DOOR["z0"], DOOR["hingeZ"], "doorLeaf", origin=hinge,
         mass=15)
    door.add_site(name="door_handle", pos=to_mj(0.07, DOOR["leverY"], DOOR["z0"] + 0.08) - hinge,
                  size=[0.02, 0, 0])

    # light switch on the loft wall (z=0)
    sw = LAYOUT["switch"]
    sp = to_mj(sw["x"], sw["y"], 0.01)
    s = wb.add_body(name="light_switch_body", pos=sp)
    s.add_joint(name="light_switch", type=HINGE, axis=[1, 0, 0], range=[-0.3, 0.3], frictionloss=0.05,
                damping=0.01)
    s.add_geom(type=BOX, size=[0.012, 0.008, 0.03], rgba=rgba("trim"), mass=0.01)
    s.add_site(name="light_switch_paddle", pos=[0, -0.01, 0], size=[0.01, 0, 0])

    # ceiling light
    lb = LAYOUT["lightbox"]
    spec.add_material(name="lightbox_lens", rgba=rgba("lightLens"), emission=1.0)
    wb.add_geom(name="lightbox_lens", type=BOX, pos=to_mj(lb["x"], H - LIGHTBOX["h"] / 2, lb["z"]),
                size=size_mj(LIGHTBOX["w"], LIGHTBOX["h"], LIGHTBOX["d"]), material="lightbox_lens",
                contype=0, conaffinity=0)
    wb.add_light(name="ceiling_light", pos=to_mj(lb["x"], H - 0.15, lb["z"]), dir=[0, 0, -1],
                 diffuse=[0.8, 0.78, 0.72], castshadow=True, cutoff=80)

    # furniture (crude)
    bx = LAYOUT["loft"]["x"]
    _box(wb, bx, bx + BED["L"], BED["loft"]["deck"] - 0.2, BED["loft"]["deck"], 0, BED["W"], "wood")
    _box(wb, bx, bx + BED["L"], 0, BED["bunk"]["deckLo"] + 0.18, W - BED["W"], W, "mattress")
    for k in ("deskA", "deskB"):
        cx = LAYOUT[k]["cx"]
        _box(wb, cx - DESK["w"] / 2, cx + DESK["w"] / 2, 0, DESK["h"], 0.02, 0.02 + DESK["d"], "wood")
    _box(wb, L - 0.02 - DESK["d"], L - 0.02, 0, DESK["h"], 2.08 - DESK["w"] / 2, 2.08 + DESK["w"] / 2, "wood")
    _box(wb, 0, CLOSET["depth"], 0, CLOSET["headerY"], CLOSET["z0"], W, "partition")
    dx = LAYOUT["dresserBunk"]["x"]
    _box(wb, dx, dx + DRESSER["w"], 0, DRESSER["h"], W - 0.02 - DRESSER["d"], W - 0.02, "wood")

    # MicroChill fridge, door hinged on its +x side, opens toward +z
    fx, fz = LAYOUT["fridge"]["x"], LAYOUT["fridge"]["z"]
    _box(wb, fx, fx + FRIDGE["w"], 0, FRIDGE["h"], fz, fz + FRIDGE["d"] - 0.03, "fridge")
    fh = to_mj(fx + FRIDGE["w"], 0, fz + FRIDGE["d"])
    fd = wb.add_body(name="fridge_door", pos=fh)
    fd.add_joint(name="fridge_door_hinge", type=HINGE, axis=[0, 0, 1], range=[0, radians(110)],
                 damping=0.5, frictionloss=0.2)
    _box(fd, fx, fx + FRIDGE["w"], 0.02, FRIDGE["h"] - 0.02, fz + FRIDGE["d"] - 0.03, fz + FRIDGE["d"],
         "fridge", origin=fh, mass=2)
    fd.add_site(name="fridge_handle", pos=to_mj(fx + 0.04, 0.6, fz + FRIDGE["d"] + 0.02) - fh,
                size=[0.015, 0, 0])

    # containers + clutter
    hp, tb = LAYOUT["hamper"], LAYOUT["trash_bin"]
    _container(wb, "hamper", hp["x"], hp["z"], hp["r"], hp["h"], [0.85, 0.85, 0.82, 1])
    _container(wb, "trash_bin", tb["x"], tb["z"], tb["r"], tb["h"], [0.2, 0.2, 0.22, 1])
    fc = LAYOUT["floor_clear"]
    for i, c in enumerate([[0.8, 0.2, 0.2, 1], [0.2, 0.4, 0.8, 1], [0.9, 0.9, 0.9, 1]]):
        b = wb.add_body(name=f"laundry_{i}", pos=to_mj(fc["x0"] + 0.5 + 0.6 * i, 0.03, fc["z0"] + 0.4))
        b.add_freejoint(name=f"laundry_{i}_free")
        b.add_geom(type=BOX, size=[0.14, 0.10, 0.015], rgba=c, mass=0.3, friction=[1.2, 0.01, 0.001])
    b = wb.add_body(name="trash_bag", pos=to_mj(2.4, 0.12, 2.6))
    b.add_freejoint(name="trash_bag_free")
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.12, 0.1, 0.12], rgba=[0.1, 0.1, 0.1, 1],
               mass=0.5)

    rs = LAYOUT["robot_spawn"]
    wb.add_site(name="robot_spawn", pos=to_mj(rs["x"], 0, rs["z"]), size=[0.03, 0, 0])

    # cameras
    for name, eye, tgt in [
        ("cam_door", to_mj(0.3, 1.6, 0.6), to_mj(3.0, 0.8, 2.6)),
        ("cam_window", to_mj(3.9, 1.6, 3.4), to_mj(0.8, 0.8, 1.2)),
        ("cam_corner", to_mj(0.6, 2.4, 3.6), to_mj(2.6, 0.6, 1.2)),
        ("cam_plan", to_mj(L / 2, 6.5, W / 2), to_mj(L / 2, 0, W / 2 + 1e-3)),
    ]:
        wb.add_camera(name=name, pos=eye, quat=look_at_quat(eye, tgt), fovy=70)

    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]


def sync_lights(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Ceiling light + lens glow follow the wall switch."""
    on = data.joint("light_switch").qpos[0] > 0
    model.light("ceiling_light").active = on
    model.material("lightbox_lens").emission = 1.0 if on else 0.0
