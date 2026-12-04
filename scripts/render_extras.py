"""media/yash_room_proxies.png (what collides, over the render) and media/yash_room_parts.png (moving parts).

  .venv/bin/python scripts/render_extras.py [out_dir]
"""
import sys
from pathlib import Path
from math import radians
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from yashbot import viz
from yashbot.scene import build_model

ROOM = "yash_room"
OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "media")


def label(img, text):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    font = ImageFont.load_default(size=max(14, im.height // 26))
    _, _, tw, th = dr.textbbox((0, 0), text, font=font)
    dr.rectangle([0, 0, tw + 16, th + 14], fill=(0, 0, 0, 160))
    dr.text((8, 6), text, font=font, fill="white")
    return np.asarray(im)


m = build_model(room=ROOM, robot=False)
m.vis.global_.fovy = 62
d = viz.standing_data(m, settle=0.0)
floor = np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
collides = (m.geom_contype | m.geom_conaffinity) > 0
static = m.body_weldid[m.geom_bodyid] == 0


def overlay(cam, w, h, plan=False):
    """The normal render with every colliding geom x-rayed on top: static red, moving cyan."""
    base = viz.render(m, d, cam, w, h, hide_ceiling=plan, room=ROOM)
    r = mujoco.Renderer(m, h, w)
    r.enable_segmentation_rendering()
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = opt.geomgroup[3] = 1                    # colliding geoms live in groups 0 and 3
    opt.sitegroup[:] = 0
    groups = m.geom_group.copy()
    m.geom_group[~collides] = 5                                # hide visual-only geoms in groups 0/3
    m.geom_group[floor] = 5
    r.update_scene(d, cam, opt)
    seg = r.render()
    m.geom_group[:] = groups
    r.close()
    gid = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
    out = base.astype(float)
    for mask, col in (((gid >= 0) & static[gid.clip(0)], (235, 45, 35)), ((gid >= 0) & ~static[gid.clip(0)], (20, 210, 230))):
        out[mask] = 0.55 * out[mask] + 0.45 * np.array(col)
    # outlines where the geom id changes
    edge = np.zeros(gid.shape, bool)
    edge[1:] |= gid[1:] != gid[:-1]
    edge[:, 1:] |= gid[:, 1:] != gid[:, :-1]
    out[edge & (gid >= 0)] = 0.3 * out[edge & (gid >= 0)] + 0.7 * np.array([255, 255, 255])
    return out.astype(np.uint8)


# ---- proxies: plan + three views
W, H = 750, 500
tiles = [label(overlay("cam_plan", W, H, plan=True), "what collides: static (red), moving (cyan) - plan")]
for (eye, tgt), text in ((((-0.9, 1.6, 2.2), (0.6, -1.4, 0.6)), "toward the door + closets"),
                         (((1.0, -1.2, 2.1), (-1.4, 0.9, 0.7)), "loft + window desk"),
                         (((-1.0, -0.8, 2.1), (1.5, 0.8, 0.6)), "bunk + hamper")):
    tiles.append(label(overlay(viz.look_at(eye, tgt), W, H), text))
Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(f"{OUT}/yash_room_proxies.png", optimize=True)

# ---- moving parts: door, fridge door, switch ON / OFF (and a chair rolled out)
W, H = 640, 480


def shot(eye, tgt, text, door=0.0, fridge=0.0, on=True):
    dd = viz.standing_data(m, settle=0.0, light_on=on)
    dd.joint("door_hinge").qpos = door
    dd.joint("fridge_door_hinge").qpos = fridge
    mujoco.mj_forward(m, dd)
    return label(viz.render(m, dd, viz.look_at(eye, tgt), W, H, room=ROOM), text)


tiles = [shot((-0.75, -0.05, 1.85), (0.25, -1.75, 0.95), "door_hinge 80 deg", door=radians(80)),
         shot((-0.55, -0.75, 1.35), (-1.55, -1.75, 0.45), "fridge_door_hinge 95 deg", fridge=radians(95)),
         shot((-0.05, -0.95, 1.40), (-0.50, -1.45, 1.15), "light_switch ON", on=True),
         shot((-0.05, -0.95, 1.40), (-0.50, -1.45, 1.15), "light_switch OFF", on=False)]
Image.fromarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).save(f"{OUT}/yash_room_parts.png", optimize=True)
print("ok")
