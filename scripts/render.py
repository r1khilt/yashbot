"""Render the README media into media/.

  .venv/bin/python scripts/render.py                      # hero, views, lights, tour (+ gif)
  .venv/bin/python scripts/render.py --only hero,lights   # a subset
  .venv/bin/python scripts/render.py --width 1920 --height 1080

hero.png     wide shot of the G1 in the room (width x height)
views.png    2x2 contact sheet of the room's named cameras
lights.png   one shot with the wall switch ON vs OFF, side by side
tour.mp4     ~8 s dollhouse orbit: door + fridge swing open while the robot waves (+ tour.gif)
"""
import argparse
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yashbot import viz
from yashbot.robot import arm
from yashbot.scene import build_model
from yashbot.spec import ROOM

MEDIA = Path(__file__).resolve().parents[1] / "media"
HX, HY = ROOM["L"] / 2, ROOM["W"] / 2  # +x window wall, +y loft wall, -x door wall, -y bunk wall
FPS, SECONDS = 30, 8.0


def label(img, text):
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im, "RGBA")
    font = ImageFont.load_default(size=max(14, im.height // 22))
    pad = font.size // 2
    _, _, tw, th = draw.textbbox((0, 0), text, font=font)
    draw.rectangle([pad, pad, tw + 3 * pad, th + 3 * pad], fill=(0, 0, 0, 150))
    draw.text((2 * pad, 2 * pad), text, font=font, fill="white")
    return np.asarray(im)


def save_png(img, name):
    Image.fromarray(img).save(MEDIA / name, optimize=True)
    print(f"  {name}")


# Hero + lights: from the bunk-dresser corner (between the closet and the bunk), looking across
# the robot at the loft, fridge and window; the robot is turned to face the camera 3/4.
CORNER = (-HX + 0.70, -HY + 0.35)
FACE_CORNER = np.radians(215)


def hero(m, w, h):
    d = viz.standing_data(m, yaw=FACE_CORNER)
    hl = m.vis.headlight
    saved = hl.ambient.copy(), hl.diffuse.copy()
    hl.ambient[:], hl.diffuse[:] = 0.22, 0.30  # camera fill: the shot faces the window (backlit)
    save_png(viz.render(m, d, viz.look_at([*CORNER, 1.55], [0.75, 0.65, 0.75]), w, h), "hero.png")
    hl.ambient[:], hl.diffuse[:] = saved


def views(m, w, h):
    d = viz.standing_data(m)
    tiles = [label(viz.render(m, d, c, w // 2, h // 2, hide_ceiling=c == "cam_plan"), c)
             for c in ("cam_door", "cam_window", "cam_corner", "cam_plan")]
    save_png(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), "views.png")


def lights(m, w, h):
    cam = viz.look_at([*CORNER, 1.35], [0.75, 0.65, 1.75])  # tilted up to catch the ceiling lightbox
    tiles = [label(viz.render(m, viz.standing_data(m, light_on=on, yaw=FACE_CORNER), cam, w // 2, h // 2),
                   f"light switch {'ON' if on else 'OFF'}") for on in (True, False)]
    save_png(np.hstack(tiles), "lights.png")


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


def tour(m, w, h):
    d = viz.standing_data(m)
    # Dollhouse orbit: ceiling hidden, camera above wall height but inside the footprint (so the
    # walls never block it), sweeping from the window side, past the bunk, round to the closet side.
    cams = viz.orbit_cameras(int(SECONDS * FPS), [-0.3, 0.0, 0.5], radius=2.1, height=3.9, start=25,
                             sweep=-165, margin=0.15)
    door, fridge = m.joint("door_hinge"), m.joint("fridge_door_hinge")
    wave = [m.actuator(a).id for a in arm("right")[:4]]  # shoulder pitch/roll/yaw, elbow
    rest, t_start = d.ctrl[wave].copy(), d.time

    def frames():  # streamed straight into the encoder
        for i, cam in enumerate(cams):
            t = i / FPS
            for j, t0, t1 in ((door, 0.5, 3.5), (fridge, 3.0, 5.5)):  # kinematic swing to 85% open
                d.qpos[j.qposadr[0]] = 0.85 * j.range[1] * ease((t - t0) / (t1 - t0))
                d.qvel[j.dofadr[0]] = 0.0
            s = np.sin(2 * np.pi * 1.2 * t)  # raise the right arm, then wave the forearm
            d.ctrl[wave] = rest + ease(t / 1.2) * (np.array([-0.5, -2.2, 0.0, 0.5 + 0.45 * s]) - rest)
            while d.time - t_start < (i + 1) / FPS:
                mujoco.mj_step(m, d)
            yield viz.render(m, d, cam, w, h, hide_ceiling=True)

    mp4, gif = MEDIA / "tour.mp4", MEDIA / "tour.gif"
    viz.save_video(frames(), mp4, FPS)
    print("  tour.mp4")
    for fps, gw in ((15, 480), (12, 420), (10, 360)):  # shrink until the README preview is < 5 MB
        vf = (f"fps={fps},scale={gw}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
              "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf,
                        str(gif)], check=True)
        if gif.stat().st_size < 5e6:
            break
    print(f"  tour.gif ({gw}px @ {fps} fps)")


JOBS = dict(hero=hero, views=views, lights=lights, tour=tour)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default=",".join(JOBS), help=f"comma-separated subset of {','.join(JOBS)}")
    p.add_argument("--width", type=int, default=1600)
    p.add_argument("--height", type=int, default=900)
    a = p.parse_args()
    jobs = [j.strip() for j in a.only.split(",") if j.strip()]
    if bad := set(jobs) - set(JOBS):
        p.error(f"unknown --only item(s): {', '.join(sorted(bad))}")

    MEDIA.mkdir(exist_ok=True)
    m = build_model()
    for j in jobs:
        t = time.time()
        print(f"{j} ...")
        # free-camera fovy: wide for eye-level shots in a small room, tighter for the dollhouse tour
        m.vis.global_.fovy = 55 if j == "tour" else 65
        # the tour renders at 0.8x to keep the mp4 small (1280x720 by default)
        size = (a.width, a.height) if j != "tour" else (int(a.width * 0.8) // 2 * 2, int(a.height * 0.8) // 2 * 2)
        JOBS[j](m, *size)
        print(f"  ({time.time() - t:.1f}s)")
    for f in sorted(MEDIA.glob("*")):
        if f.stem in ("hero", "views", "lights", "tour"):
            print(f"{f.name:12s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
