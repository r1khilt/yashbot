"""Render the README media into media/.

  .venv/bin/python scripts/render.py                      # hero, views, lights, tour (+ gif)
  .venv/bin/python scripts/render.py --only hero,lights   # a subset
  .venv/bin/python scripts/render.py --width 1920 --height 1080
  .venv/bin/python scripts/render.py --room units_triple  # another room -> media/units_triple_*.png

hero.png     wide shot of the G1 in the room (width x height), from the room's LAYOUT["hero"]
views.png    2x2 contact sheet of the room's named cameras
lights.png   the hero shot tilted up, with the wall switch ON vs OFF, side by side
tour.mp4     ~8 s dollhouse orbit (LAYOUT["tour"]): door + fridge swing open while the robot waves
             (+ tour.gif)
The default room writes media/<file>; any other room writes media/<room>_<file>.
"""
import argparse
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from yashbot import rooms, viz
from yashbot.robot import arm
from yashbot.scene import build_model

MEDIA = Path(__file__).resolve().parents[1] / "media"
FPS, SECONDS = 30, 8.0
THREE_QUARTER = np.radians(26.5)  # hero/lights: the robot turns this far off facing the camera


def label(img, text):
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im, "RGBA")
    font = ImageFont.load_default(size=max(14, im.height // 22))
    pad = font.size // 2
    _, _, tw, th = draw.textbbox((0, 0), text, font=font)
    draw.rectangle([pad, pad, tw + 3 * pad, th + 3 * pad], fill=(0, 0, 0, 150))
    draw.text((2 * pad, 2 * pad), text, font=font, fill="white")
    return np.asarray(im)


def media_path(room, name):
    return MEDIA / (name if room == rooms.DEFAULT_ROOM else f"{room}_{name}")


def save_png(img, room, name):
    path = media_path(room, name)
    Image.fromarray(img).save(path, optimize=True)
    print(f"  {path.name}")


def hero_shot(room):
    """LAYOUT["hero"] eye and target, and a robot yaw that turns it 3/4 toward the camera."""
    layout = rooms.get(room).LAYOUT
    eye, target = (np.array(p, float) for p in layout["hero"])
    to_eye = eye[:2] - layout["robot_spawn"]
    return eye, target, np.arctan2(to_eye[1], to_eye[0]) - THREE_QUARTER


def hero(m, room, w, h):
    eye, target, yaw = hero_shot(room)
    d = viz.standing_data(m, yaw=yaw)
    hl = m.vis.headlight
    saved = hl.ambient.copy(), hl.diffuse.copy()
    hl.ambient[:], hl.diffuse[:] = 0.22, 0.30  # camera fill (the Units triple shot faces the window: backlit)
    save_png(viz.render(m, d, viz.look_at(eye, target), w, h, room=room), room, "hero.png")
    hl.ambient[:], hl.diffuse[:] = saved


def views(m, room, w, h):
    d = viz.standing_data(m)
    tiles = [label(viz.render(m, d, c, w // 2, h // 2, hide_ceiling=c == "cam_plan", room=room), c)
             for c in ("cam_door", "cam_window", "cam_corner", "cam_plan")]
    save_png(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]), room, "views.png")


def lights(m, room, w, h):
    eye, target, yaw = hero_shot(room)
    cam = viz.look_at(eye - [0, 0, 0.20], target + [0, 0, 1.0])  # tilted up to catch the ceiling light
    tiles = [label(viz.render(m, viz.standing_data(m, light_on=on, yaw=yaw), cam, w // 2, h // 2, room=room),
                   f"light switch {'ON' if on else 'OFF'}") for on in (True, False)]
    save_png(np.hstack(tiles), room, "lights.png")


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0))


def tour(m, room, w, h):
    d = viz.standing_data(m)
    # Dollhouse orbit: ceiling hidden, camera above wall height but inside the footprint (so the
    # walls never block it).
    layout = rooms.get(room).LAYOUT
    cams = viz.orbit_cameras(int(SECONDS * FPS), bounds=layout["bounds"], margin=0.15, **layout["tour"])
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
            yield viz.render(m, d, cam, w, h, hide_ceiling=True, room=room)

    mp4, gif = media_path(room, "tour.mp4"), media_path(room, "tour.gif")
    viz.save_video(frames(), mp4, FPS)
    print(f"  {mp4.name}")
    for fps, gw in ((15, 480), (12, 420), (10, 360)):  # shrink until the README preview is < 5 MB
        vf = (f"fps={fps},scale={gw}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
              "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf,
                        str(gif)], check=True)
        if gif.stat().st_size < 5e6:
            break
    print(f"  {gif.name} ({gw}px @ {fps} fps)")


JOBS = dict(hero=hero, views=views, lights=lights, tour=tour)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default=",".join(JOBS), help=f"comma-separated subset of {','.join(JOBS)}")
    p.add_argument("--width", type=int, default=1600)
    p.add_argument("--height", type=int, default=900)
    p.add_argument("--room", choices=rooms.ROOMS, default=rooms.DEFAULT_ROOM)
    a = p.parse_args()
    jobs = [j.strip() for j in a.only.split(",") if j.strip()]
    if bad := set(jobs) - set(JOBS):
        p.error(f"unknown --only item(s): {', '.join(sorted(bad))}")

    room = rooms.get(a.room).__name__.rpartition(".")[2]  # the room actually loaded (the default may fall back)
    MEDIA.mkdir(exist_ok=True)
    m = build_model(room=room)
    for j in jobs:
        t = time.time()
        print(f"{j} ...")
        # free-camera fovy: wide for eye-level shots in a small room, tighter for the dollhouse tour
        m.vis.global_.fovy = 55 if j == "tour" else 65
        # the tour renders at 0.8x to keep the mp4 small (1280x720 by default)
        size = (a.width, a.height) if j != "tour" else (int(a.width * 0.8) // 2 * 2, int(a.height * 0.8) // 2 * 2)
        JOBS[j](m, room, *size)
        print(f"  ({time.time() - t:.1f}s)")
    outputs = (media_path(room, f"{s}.{x}") for s in JOBS for x in ("png", "mp4", "gif"))
    for f in sorted(f for f in outputs if f.exists()):
        print(f"{f.name:25s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
