"""Interactive viewer: the dorm room with the G1 standing, physics at real time.

  .venv/bin/mjpython scripts/view.py                     # robot standing (holonomic base)
  .venv/bin/mjpython scripts/view.py --base-mode free --door-open --lights-off
  .venv/bin/mjpython scripts/view.py --task <name> --policy random   # drive yashbot.env.YashBotEnv
  .venv/bin/mjpython scripts/view.py --room units_triple             # another room (default: yash_room)

On macOS the passive viewer needs `mjpython`; a plain `python` run re-execs itself under it.
The ceiling (geom group 1) starts hidden; press 1 in the viewer to toggle it.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from yashbot import rooms, viz
from yashbot.scene import BASE_MODES, build_model


def ensure_mjpython():
    if sys.platform != "darwin" or getattr(mujoco.viewer, "_MJPYTHON", None) is not None:
        return
    exe = Path(sys.executable).with_name("mjpython")
    exe = str(exe) if exe.exists() else shutil.which("mjpython")
    argv = [os.path.abspath(sys.argv[0]), *sys.argv[1:]]
    if exe:
        os.execv(exe, [exe, *argv])
    sys.exit("mujoco.viewer.launch_passive needs mjpython on macOS. Run:\n  mjpython " + " ".join(argv))


def env_stepper(args):
    """(model, data, step_fn, dt) driving YashBotEnv with a random/zero policy, or None if no env yet."""
    try:
        from yashbot.env import YashBotEnv
    except ImportError as e:
        print(f"[view] yashbot.env not available ({e}); showing the static scene instead.")
        return None
    import numpy as np
    env = YashBotEnv(task=args.task, base_mode=args.base_mode, room=args.room)
    env.reset(seed=0)
    u = env.unwrapped
    zero = np.zeros(env.action_space.shape, env.action_space.dtype)

    def step():
        a = env.action_space.sample() if args.policy == "random" else zero
        _, _, terminated, truncated, _ = env.step(a)
        if terminated or truncated:
            env.reset()

    return u.model, u.data, step, u.model.opt.timestep * getattr(u, "frame_skip", 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--room", choices=rooms.ROOMS, default=rooms.DEFAULT_ROOM)
    p.add_argument("--base-mode", choices=BASE_MODES, default="holonomic")
    p.add_argument("--no-robot", action="store_true")
    p.add_argument("--door-open", action="store_true")
    p.add_argument("--lights-off", action="store_true")
    p.add_argument("--task", help="run yashbot.env.YashBotEnv(task=...) instead of the static scene")
    p.add_argument("--policy", choices=("random", "zero"), default="random")
    args = p.parse_args()
    ensure_mjpython()
    room = rooms.get(args.room)

    stepper = env_stepper(args) if args.task else None
    if stepper:
        m, d, step, dt = stepper
    else:
        m = build_model(robot=not args.no_robot, base_mode=args.base_mode, room=args.room)
        d = viz.standing_data(m, settle=0.0)
        step, dt = (lambda: mujoco.mj_step(m, d)), m.opt.timestep
    if args.door_open:
        j = m.joint("door_hinge")
        d.qpos[j.qposadr[0]] = j.range[1]
    if args.lights_off:
        viz.set_light(m, d, False)
    mujoco.mj_forward(m, d)

    with mujoco.viewer.launch_passive(m, d) as v:
        with v.lock():
            v.opt.geomgroup[1] = 0  # hide the ceiling: dollhouse view from above
            x0, x1, y0, y1 = room.LAYOUT["bounds"]
            v.cam.lookat[:] = [(x0 + x1) / 2, (y0 + y1) / 2, 0.8]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 4.5, 90, -55
        t_sim, t0 = 0.0, time.perf_counter()
        while v.is_running():
            with v.lock():
                lag = time.perf_counter() - t0 - t_sim
                if lag > 0.25:  # can't keep up (or was paused): drop the backlog
                    t_sim += lag
                while t_sim < time.perf_counter() - t0:  # step physics to match the wall clock
                    step()
                    t_sim += dt
                room.sync_lights(m, d)
            v.sync()
            time.sleep(1 / 120)


if __name__ == "__main__":
    main()
