"""Rendering helpers: a standing robot, cached offscreen renderers, orbit cameras, video export."""
import imageio.v2 as imageio
import mujoco
import numpy as np

from . import rooms

_renderers: dict = {}  # (id(model), width, height) -> mujoco.Renderer (holds a ref to its model)


def set_light(model, data, on=True):
    """Flip the wall switch to the end of its range (ON = qpos > 0)."""
    j = model.joint("light_switch")
    data.qpos[j.qposadr[0]] = j.range[1] if on else j.range[0]


def standing_data(model, settle=0.5, light_on=True, yaw=0.0):
    """MjData with the G1 in its 'stand' keyframe (ctrl holding the pose), lights on, settled.

    yaw: robot heading in radians about +z (0 = facing the window, +x).
    """
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        data.ctrl[:] = data.qpos[7:7 + model.nu]
        if model.nmocap:
            data.mocap_pos[0], data.mocap_quat[0] = data.qpos[:3], data.qpos[3:7]
    set_light(model, data, light_on)
    for _ in range(int(settle / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return data


def look_at(eye, target):
    """Free MjvCamera at `eye` looking at `target` (MuJoCo world coords)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    v = target - eye
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target
    cam.distance = np.linalg.norm(v)
    cam.azimuth = np.degrees(np.arctan2(v[1], v[0]))
    cam.elevation = np.degrees(np.arcsin(v[2] / cam.distance))
    return cam


def orbit_cameras(n, center, radius, height, bounds, start=0.0, sweep=360.0, margin=0.25):
    """n free cameras on an arc (degrees, CCW from +x) around `center`, all looking at it.

    The pan eases in and out. Eyes are clamped to stay `margin` inside `bounds` (x0, x1, y0, y1,
    a room's LAYOUT["bounds"]), so a wide radius traces the room's outline.
    """
    x0, x1, y0, y1 = bounds
    s = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    cams = []
    for a in np.radians(start + sweep * s):
        eye = np.array([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a), height])
        eye[:2] = np.clip(eye[:2], [x0 + margin, y0 + margin], [x1 - margin, y1 - margin])
        cams.append(look_at(eye, center))
    return cams


def render(model, data, camera=-1, width=1280, height=720, hide_ceiling=False, room=rooms.DEFAULT_ROOM):
    """uint8 (height, width, 3) image. `camera`: name, id, or MjvCamera (-1 = default free camera).
    `room`: the room the model was built with (its sync_lights runs before rendering)."""
    key = (id(model), width, height)
    if key not in _renderers:
        g = model.vis.global_
        g.offwidth, g.offheight = max(g.offwidth, width), max(g.offheight, height)
        _renderers[key] = mujoco.Renderer(model, height, width)
    r = _renderers[key]
    rooms.get(room).sync_lights(model, data)
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = not hide_ceiling  # rooms keep the ceiling in geom group 1 (CONTRACT)
    opt.sitegroup[:] = 0  # task sites (robot_spawn, handles, openings) would draw as marker spheres
    r.update_scene(data, camera, opt)
    return r.render()


def save_video(frames, path, fps=30, crf=23):
    """H.264 / yuv420p mp4 (plays in QuickTime, Safari, and GitHub). `frames` may be a generator."""
    with imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", quality=None,
                            macro_block_size=2,
                            ffmpeg_params=["-crf", str(crf), "-preset", "slow", "-movflags", "+faststart"]
                            ) as w:
        for f in frames:
            w.append_data(f)
