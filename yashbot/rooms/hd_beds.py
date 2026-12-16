"""EECS Time beds and chairs fitted to the scan by tools/import_hd_beds.mjs.

World-space geometry is recentered per object for manipulation in a scene
editor. In the simulation the frames and textiles stay fixed, with separate
box contacts so reaching through a ladder rung or under a mattress works.
"""
import gzip
import json
from functools import cache
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np

from . import yash_room
from .yash_room_common import BUNK, LOFT, Body


@cache
def _parts():
    path = Path(__file__).resolve().parents[2] / "assets/dorm_hd/beds/parts.json.gz"
    with gzip.open(path) as file:
        return json.load(file)


def _mesh(spec, body, key, name, part, vertices):
    if spec.mesh(key) is None:
        spec.add_mesh(name=key, uservert=vertices, userface=part["f"],
                      usernormal=part["n"], usertexcoord=part["uv"],
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    body._add("vis", part["material"], name, True, None, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=key)


def build_woozoo(spec, w, name, position, yaw, scale=1):
    """Circulator anchored at the underside of its foot. Air outlet faces local +y."""
    base = yash_room._local(w.b.add_body(name=name, pos=position, quat=[cos(yaw/2), 0, 0, sin(yaw/2)]))
    head = yash_room._local(base.b.add_body(name=name + "_head"))
    head.b.add_joint(name=name + "_swivel", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                     range=[-pi/3, pi/3], damping=.08, frictionloss=.045)
    base.cyl((0, 0, 0), (0, 0, .024*scale), .100*scale, name=name + "_foot")
    head.cyl((0, 0, .026*scale), (0, 0, .095*scale), .051*scale, mass=.27, name=name + "_neck")
    head._add("proxy", "yr_proxy", name + "_contact", False, .94, type=mujoco.mjtGeom.mjGEOM_SPHERE,
              pos=[0, 0, .196*scale], size=[.113*scale, 0, 0])
    for key, part in _parts()["fan"].items():
        label = key.removeprefix("woozoo_")
        mount = base if label in ("base", "base_trim", "controls", "symbols", "indicators", "power", "joint") else head
        vertices = part["v"] if scale == 1 else np.asarray(part["v"]) * scale
        _mesh(spec, mount, f"{key}_{scale:g}", name + "_" + label, part, vertices)
    return base


def build_chair(spec, w, name, x, y, yaw):
    """Keep the measured room's free joint, mass distribution and rolling contacts."""
    chair = w.b.add_body(name=name, pos=[x, y, 0], quat=[cos(yaw / 2), 0, 0, sin(yaw / 2)])
    chair.add_freejoint(name=f"{name}_free")
    body = yash_room._local(chair)
    # Match yash_room._chair: three load-bearing caster contacts under
    # the centre of mass, a base disc, the gas lift, seat and tilted back.
    for k in range(3):
        a = pi / 3 + 2 * pi * k / 3
        center = (-0.072 + 0.25 * cos(a), -0.25 * sin(a), 0.027)
        yash_room._ell(body, center, 0.027, "yr_chair_black", "proxy", mass=0.1,
                       friction=[0.08, 0.005, 0.0001], priority=1)
    body.cyl((0, 0, 0.045), (0, 0, 0.09), 0.26, mass=1.5)
    body.cyl((0, 0, 0.09), (0, 0, 0.40), 0.025, mass=1.0)
    body.box(-0.245, 0.205, -0.235, 0.235, 0.395, 0.46, mass=4.0)
    up = np.array([-sin(0.12), 0, cos(0.12)])
    mid = np.array([-0.235, 0, 0.50]) + 0.30 * up
    edge = np.array([0, 0.22, 0])
    yash_room._beam(body, mid - edge, mid + edge, 0.44, 0.03, up, "yr_chair_black", "proxy", mass=2.0)
    for key, part in _parts()["chair"].items():
        _mesh(spec, body, key, key.replace("chair", name, 1), part, part["v"])


def build_beds(spec, w):
    wood = spec.material("yr_wood")
    # The source baked the meter scale into the UVs, including face-by-face
    # orientation of the grain on each post, rail and rung.
    spec.add_material(name="hd_bed_wood", rgba=wood.rgba, textures=list(wood.textures),
                      specular=wood.specular, shininess=wood.shininess)
    roots = {name: Body(w, name) for name in ("loft", "bunk")}
    parts = _parts()["beds"]
    for name, part in parts.items():
        vertices = np.asarray(part["v"]).reshape(-1, 3)
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        center = (low + high) / 2
        body = Body(roots[name.split("_")[0]], name, origin=center)
        _mesh(spec, body, name, name, part, (vertices - center).ravel())
        if name.endswith("_fan_tray"):
            # The fan base is a child of the actual mounting tray. Its foot
            # rests exactly on the top face even if the clamp height changes.
            build_woozoo(spec, body, name.replace("_fan_tray", "_clip_fan"),
                         (0, 0, high[2] - center[2]), part["yaw"])
            body.cyl((center[0], center[1], low[2]), (center[0], center[1], high[2]), .097,
                     name=name + "_contact")
            continue
        if name.endswith("_caddy"):
            # The soft sides have a little give. Keep the top open so a
            # hand can still reach the contents between the narrow walls.
            x0, y0, z0 = low
            x1, y1, z1 = high
            body.box(x0, x1, y0, y1, z0, z0 + .02, name=name + "_bottom")
            for i in (0, 1):
                x, y = (x0, y0) if i == 0 else (x1 - .012, y1 - .012)
                body.box(x, x + .012, y0, y1, z0, z1, name=f"{name}_x{i}")
                body.box(x0, x1, y, y + .012, z0, z1, name=f"{name}_y{i}")
        elif part["collision"]:
            body.box(*np.column_stack((low, high)).ravel(), name=name + "_contact")
        elif name.endswith("_duvet"):
            # The hanging hem reaches well below the mattress. It should
            # block the outer edge only, leaving the underside open.
            key = name.removesuffix("_duvet")
            x0, _, z0 = low
            x1, _, _ = high
            top = {"loft": LOFT["top"], "bunk_upper": BUNK["top"], "bunk_lower": BUNK["low"]}[key]
            cloth = np.vstack([np.asarray(parts[key + "_" + k]["v"]).reshape(-1, 3)
                               for k in ("duvet", "cuff", "bands", "throw")])
            y0, y1 = cloth[:, 1].min(), cloth[:, 1].max()
            body.box(x0, x1, y0, y1, top - 0.06, top, name=name + "_contact")
            folds = cloth[cloth[:, 2] > top + 0.045]
            if len(folds):
                a, b = folds.min(axis=0), folds.max(axis=0)
                body.box(a[0], b[0], a[1], b[1], top, top + 0.65 * (b[2] - top), name=name + "_folds")
            a, b = (x1 - 0.05, x1) if x1 < 0 else (x0, x0 + 0.05)
            body.box(a, b, y0, y1, z0, top - 0.06, name=name + "_hem")
