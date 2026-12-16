"""Turn off the HD room light with the G1's left index finger.

  .venv/bin/python scripts/press_shelf.py --seeds 10
  .venv/bin/python scripts/press_shelf.py --video out/switch.mp4

Scripted control with access to model state and the holonomic base. Only
env.step actions affect the live simulation. IK runs on a scratch MjData.
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from yashbot import YashBotEnv
from yashbot.env import CTRL_DT, MAX_LIN_VEL, MAX_YAW_RATE
from yashbot.tasks import wrap
from yashbot.rooms.hd_entry import ENTRY_LEFT, SHELF_BACK

INDEX = "left_hand_index_1_link"
TIP = np.array([0.052, 0.0028, 0.0])  # farthest point on the Dex3 distal phalanx, in its local frame


def _aim(env, target, pose):
    """Damped least squares for waist + left arm. Point the index along -x."""
    m = env.model
    d = mujoco.MjData(m)
    d.qpos[:] = env.data.qpos
    d.qpos[env._qadr] = pose
    q, v = env._qadr[:10], env._vadr[:10]
    finger = m.body(INDEX).id
    linear, angular = np.zeros((2, 3, m.nv))
    # Prefer arm motion over moving the waist. Keep orientation error in metres.
    weight = np.array([0.05, 0.02, 0.025] + [1.0] * 7)
    for _ in range(60):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        rot = d.xmat[finger].reshape(3, 3)
        tip, axis = d.xpos[finger] + rot @ TIP, rot[:, 0]
        error = np.r_[target - tip, 0.10 * ([-1, 0, 0] - axis)]
        if np.linalg.norm(error) < 1e-6:
            break
        mujoco.mj_jac(m, d, linear, angular, tip, finger)
        jac = np.vstack([linear[:, v], 0.10 * np.cross(angular[:, v].T, axis).T])
        delta = weight * (jac.T @ np.linalg.solve((jac * weight) @ jac.T + 1e-4 * np.eye(6), error))
        d.qpos[q] = np.clip(d.qpos[q] + delta.clip(-0.14, 0.14), *m.actuator_ctrlrange[env._act[:10]].T)
    mujoco.mj_forward(m, d)
    # Offset position targets by the static gravity load on each servo.
    pose = d.qpos[env._qadr]
    return pose, pose + d.qfrc_bias[env._vadr] / m.actuator_gainprm[env._act, 0]


def shelf_actions(env):
    """Yield normalized holonomic actions after a lights_off reset."""
    target = env.data.site("light_switch_paddle").xpos.copy()
    # First raise the hand in the aisle. Advance through the opening at
    # paddle height, keeping clear of the shelf boards and toiletries.
    reach = target[:2] + [0.504, 0.16]
    depth = ENTRY_LEFT - SHELF_BACK

    def steer(stance, steps, held):
        for _ in range(steps):
            a = held.copy()
            rot = env.base_rot[:2, :2]
            a[:2] = (stance - env.data.qpos[:2]) @ rot / (MAX_LIN_VEL * CTRL_DT * 4)
            yaw = np.arctan2(rot[1, 0], rot[0, 0])
            a[2] = wrap(np.pi - yaw) / (MAX_YAW_RATE * CTRL_DT * 4)
            yield a.clip(-1, 1)

    yield from steer(reach + [depth, 0], 40, np.zeros(env.action_space.shape))
    pose = env._stand.copy()
    pose[3:10] = [-0.9, 0.15, 0, -0.6, 0, 1, 0]  # elbow down
    pose[20:22] = -0.55  # curl the left middle finger away from the faceplate
    start = env._stand
    # Raise, approach, press the lower half, release.
    waypoints = ((0.083 + depth, -0.005, 70), (0.020, -0.005, 30), (-0.009, -0.001, 30), (0.065, 0, 30))
    for i, (dx, dz, steps) in enumerate(waypoints):
        pose, end = _aim(env, target + [dx, 0, dz], pose)
        for t in np.linspace(0, 1, steps):
            delta = (1 - t) * start + t * end - env._stand
            scale = np.where(delta > 0, env._up, env._down)
            action = np.r_[np.zeros(5), delta / np.maximum(scale, 1e-8)].clip(-1, 1)
            yield action
        if i == 0:
            yield from steer(reach, 40, action)
        start = end


def press_shelf(env, seed, writer=None):
    """Require both index-to-rocker contact and a successful task after release."""
    env.reset(seed=seed)
    finger, rocker = env.model.body(INDEX).id, env.model.body("light_switch_body").id
    pressed = False
    for i, action in enumerate(shelf_actions(env)):
        _, _, terminated, truncated, info = env.step(action)
        pairs = env.model.geom_bodyid[env.data.contact.geom]
        touching = any({a, b} == {finger, rocker} for a, b in pairs)
        pressed |= touching
        if writer is not None and i % 2 == 0:
            writer.append_data(env.render())
        if terminated or truncated:
            return False
    return pressed and not touching and info["is_success"] and not env.model.light("ceiling_light").active


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--video", type=Path, help="save the first episode")
    args = p.parse_args()
    if args.seeds < 1:
        p.error("--seeds must be positive")
    writer = None
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(args.video, fps=25, macro_block_size=2)
    with YashBotEnv("lights_off", room="yash_room_hd", render_mode="rgb_array" if writer else None,
                    width=1280, height=720) as env:
        try:
            count = sum(press_shelf(env, i, writer if i == 0 else None) for i in range(args.seeds))
        finally:
            if writer is not None:
                writer.close()
    print(f"Physical index-finger press and light off in {count}/{args.seeds} episodes")
    if count < args.seeds:
        raise SystemExit(1)
