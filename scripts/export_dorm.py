"""Freeze a MuJoCo frame, with meshes, materials, body hierarchy and camera poses, for render_dorm.py."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from yashbot import viz
from yashbot.scene import build_model
from yashbot.spec import look_at_quat


def _slide_camera(data, feet):
    """Low front-left view in the stance frame, keeping the horizon level."""
    center = data.xpos[feet].mean(axis=0)
    forward = data.xmat[feet].reshape(2, 3, 3)[:, :, 0].mean(axis=0)
    yaw = np.arctan2(forward[1], forward[0])
    c, s = np.cos(yaw), np.sin(yaw)
    stance = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    eye = center + stance @ [.54, .39, .235]
    target = center + stance @ [.04, .004, .017]
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, look_at_quat(eye, target))
    return dict(pos=eye.tolist(), rot=rot.reshape(3, 3).tolist(), fovy=27., ortho=False)


def snapshot(model, data, folder):
    """Export a live HD training frame. Call after env.reset or env.step with env.model and env.data."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    m, d = model, data
    mujoco.mj_forward(m, d)
    lights_on = bool(d.joint("light_switch").qpos[0] > 0)
    bodies, materials, parts, cameras = [], {}, [], {}
    for i in range(m.nbody):
        start = m.body_jntadr[i]
        joints = [dict(name=m.joint(j).name, qpos=d.joint(j).qpos.tolist())
                  for j in range(start, start+m.body_jntnum[i])]
        bodies.append(dict(name=m.body(i).name, parent=int(m.body_parentid[i]), joints=joints,
                           pos=d.xpos[i].tolist(), quat=d.xquat[i].tolist()))
    for i in range(m.ncam):
        cameras[m.camera(i).name] = dict(pos=d.cam_xpos[i].tolist(), rot=d.cam_xmat[i].reshape(3, 3).tolist(),
                                         fovy=float(m.cam_fovy[i]), ortho=bool(m.cam_projection[i]))

    for i in range(m.ngeom):
        if m.geom_group[i] >= 3:  # invisible contact shapes
            continue
        mat = m.geom_matid[i]
        name = m.material(mat).name if mat >= 0 else f"plain_{i}"
        if name not in materials:
            rgb = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[i]
            desc = materials[name] = dict(color=rgb.tolist())
            t = m.mat_texid[mat, 1] if mat >= 0 else -1
            if t >= 0:
                desc.update(texture=m.texture(t).name + ".png", repeat=m.mat_texrepeat[mat].tolist())
                h, w, c = (int(arr[t]) for arr in (m.tex_height, m.tex_width, m.tex_nchannel))
                start = m.tex_adr[t]
                pixels = m.tex_data[start:start + h*w*c].reshape(h, w, c)
                Image.fromarray(pixels).save(folder / desc["texture"], compress_level=1)
        kind = mujoco.mjtGeom(m.geom_type[i]).name.removeprefix("mjGEOM_")
        parts.append(dict(id=i, name=m.geom(i).name, body=int(m.geom_bodyid[i]), kind=kind,
                          mesh=int(m.geom_dataid[i]), material=name, group=int(m.geom_group[i]),
                          pos=m.geom_pos[i].tolist(), quat=m.geom_quat[i].tolist(), size=m.geom_size[i].tolist()))
    slides = {"yash_slide_left": "left_ankle_roll_link", "yash_slide_right": "right_ankle_roll_link"}
    feet = [p["body"] for p in parts if slides.get(p["name"]) == bodies[p["body"]]["name"]]
    if len(feet) == 2:
        cameras["cam_slides"] = _slide_camera(d, feet)
    meta = dict(time=float(d.time), bodies=bodies, materials=materials, parts=parts, cameras=cameras, lights_on=lights_on)
    (folder / "scene.json").write_text(json.dumps(meta, indent=1))
    keys = ("vert", "face", "texcoord", "facetexcoord", "normal", "facenormal",
            "vertadr", "vertnum", "faceadr", "facenum", "texcoordadr", "normaladr")
    np.savez(folder / "meshes.npz", **{k: getattr(m, "mesh_" + k) for k in keys})
    print(f"{folder}: {len(parts)} visible parts, {len(bodies)} bodies, {len(cameras)} cameras")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("out/dorm/frame"))
    p.add_argument("--door", type=float, default=90, help="degrees open, 0–90")
    p.add_argument("--no-robot", action="store_true")
    p.add_argument("--lights-off", action="store_true")
    p.add_argument("--yaw", type=float, default=-115, help="robot heading in degrees from +x")
    args = p.parse_args()
    if not 0 <= args.door <= 90:
        p.error("--door must be between 0 and 90 degrees")
    model = build_model(room="yash_room_hd", robot=not args.no_robot)
    data = viz.standing_data(model, light_on=not args.lights_off, yaw=np.radians(args.yaw), settle=0.15)
    data.joint("door_hinge").qpos = np.radians(args.door)
    snapshot(model, data, args.output)
