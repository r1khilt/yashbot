"""Scripted (hand-coded, no learning) fridge chores for the holonomic G1, with the env's grip assist.

  move_fridge    Yash's daily ritual: closet nook -> foot of his loft
  return_fridge  the reverse

The nook boxes the fridge in on three sides and the loft leaves only ~0.4 m of floor in front of it,
so neither move fits in one straight pull or push. The script grips two cabinet edges at the top of
the fridge (palms on its faces, fingers down; grip_assist latches the closed hands) and moves fridge
and robot as one rigid assembly: with the pelvis welded to the hover base, it steers the base so the
fridge follows a planned path, with feedback on the fridge's measured pose. move_fridge:
  1. front grip: pull it 0.38 m straight out of the nook (the loft stops the robot there)
  2. from its +x side (standing north of the handhold), left hand only: drag it further out (+y)
  3. both hands on its +x side: clear of the nook, then east along the corridor onto the open floor
  4. front grip: swing it -90 deg there (the robot orbits it), so its front faces +x
  5. same grip: carry it west to the foot of the loft, let go, step aside
return_fridge: front grip, carry it east and swing it +90 deg; both hands on its side, drag it west
and into the nook's mouth; walk round to its front and shove it in with the body (no room for
arms-out there: the loft is behind the robot); then a front grip seats it.
Coordinates (SWING_X, ASIDE, the lanes) are the yash rooms' (units_triple can't run these chores).

  .venv/bin/python scripts/move_fridge.py                         # move_fridge, 10 seeds, default room
  .venv/bin/python scripts/move_fridge.py --task return_fridge --room yash_room_scan
  .venv/bin/python scripts/move_fridge.py --seeds 1 --video media/fridge.mp4 --gif media/fridge.gif
"""
import argparse
import time

import mujoco
import numpy as np

from yashbot import YashBotEnv, rooms, viz
from yashbot.env import GRIP_FLEX, MAX_LIN_VEL, MAX_YAW_RATE
from yashbot.robot import arm, hand
from yashbot.tasks import wrap

PALM_OFF = 0.005       # palm site past the grip site (2.5 cm off the face): presses the hand on
READY_OFF = 0.10       # palm-to-face distance while approaching / after letting go
REACH = 0.28           # palms this far ahead of the pelvis (the arms reach ~0.30 at the cabinet top)
CARRY_V, CARRY_W = 0.22, 0.45   # m/s, rad/s: fridge speed along a carry
SWING_X = -0.25        # x where the fridge swings round: open floor east of the loft's foot
ASIDE = (-0.62, -0.58)  # where the robot steps aside to after move_fridge
LEAN = 0.12            # holonomic lean action while handling the fridge (~0.14 rad: the arms reach further)
FINGERS_DOWN = np.array([0.0, 0.0, -1.0])


def se2(x, y, yaw):
    return np.array([x, y, yaw], float)


def compose(a, b):
    """Pose a o b (b expressed in a's frame)."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return se2(a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def inverse(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return se2(-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


class ArmIK:
    """Arm joint targets that put a palm at a base-frame point, facing `normal`, fingers along `fingers`
    (damped least squares on a scratch model with the pelvis at the origin; warm-started)."""

    def __init__(self, env):
        m = self.m = env.model
        self.d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, env._key)
        self.d.qpos[env._free_adr:env._free_adr + 7] = [0, 0, 0, 1, 0, 0, 0]
        self.jid = {s: np.array([m.joint(n).id for n in arm(s)]) for s in ("left", "right")}
        self.adr = {s: m.jnt_qposadr[j] for s, j in self.jid.items()}
        self.dof = {s: m.jnt_dofadr[j] for s, j in self.jid.items()}
        self.body = {s: m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
        # palm frame in the wrist link: site, palm normal (-y left / +y right), fingers (+x)
        self.palm = {s: np.array([0.10, 0.03 * k, 0.0]) for s, k in (("left", -1), ("right", 1))}
        self.normal = {"left": np.array([0, -1.0, 0]), "right": np.array([0, 1.0, 0])}
        # joint limits for the solver: the shoulder roll can't bring the upper arm in against the torso
        self.lim = {s: m.jnt_range[j].copy() for s, j in self.jid.items()}
        self.lim["left"][1, 0], self.lim["right"][1, 1] = -0.10, 0.10
        self.jac = np.zeros((3, m.nv))
        self.reset()

    def reset(self):
        """Warm start from a palms-forward, fingers-down pose (the solver stays on that branch)."""
        self.q = {s: np.array([-0.99, 0.0, 1.99 * k, 0.5, 0.26 * k, 0.81, 0.68 * k])
                  for s, k in (("left", 1), ("right", -1))}

    def solve(self, side, p, normal, fingers, iters=40):
        m, d = self.m, self.d
        adr, dof, b, lp = self.adr[side], self.dof[side], self.body[side], self.palm[side]
        d.qpos[adr] = self.q[side]
        pts = (lp, lp + 0.06 * self.normal[side], lp + [0.06, 0, 0])
        tgts = (p, p + 0.06 * normal, p + 0.06 * fingers)
        w = np.repeat([1.0, 0.5, 0.5], 3)
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R, x = d.xmat[b].reshape(3, 3), d.xpos[b]
            J, e = [], []
            for lpt, t in zip(pts, tgts):
                wp = x + R @ lpt
                mujoco.mj_jac(m, d, self.jac, None, wp, b)
                J.append(self.jac[:, dof].copy())
                e.append(t - wp)
            J, e = np.vstack(J) * w[:, None], np.concatenate(e) * w
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(9), e)
            d.qpos[adr] = np.clip(d.qpos[adr] + 0.7 * dq, *self.lim[side].T)
        self.q[side] = d.qpos[adr].copy()
        return self.q[side]


class FridgeScript:
    """Drives YashBotEnv(task in {move_fridge, return_fridge}, grip_assist=True) with hand-coded phases.
    Each phase is a generator of actions; run() steps the env with them."""

    def __init__(self, env, task):
        self.env, self.m, self.d = env, env.model, env.data
        self.chore = getattr(self, task)
        self.ik = ArmIK(env)
        self.task = env.task
        self._arm_act = {s: slice(8, 15) if s == "left" else slice(15, 22) for s in ("left", "right")}
        n0 = 5 + 3
        self._flex = {}
        for k, side in enumerate(("left", "right")):  # action index + closing sign of each flex joint
            names = hand(side)
            idx = [n0 + 14 + 7 * k + names.index(f"{side}_hand_{j}_joint") for j in GRIP_FLEX]
            ids = [self.m.actuator(f"{side}_hand_{j}_joint").id for j in GRIP_FLEX]
            lo, hi = self.m.actuator_ctrlrange[ids].T
            self._flex[side] = (np.array(idx), np.where(np.abs(lo) > np.abs(hi), -1.0, 1.0))
        self.a = np.zeros(env.action_space.shape)
        self._arm_targets = {}
        self.closure = 0.0
        self._fridge_geometry()

    # ------------------------------------------------------------ geometry
    def _fridge_geometry(self):
        """Fridge-frame (u = out of the front, v = 90 deg ccw) coordinates of its handholds (grip sites)."""
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        to_local = inverse(self.fridge_pose())
        self.site_uv = {k: compose(to_local, se2(*d.site(f"fridge_grip_{k}").xpos[:2], 0.0))[:2]
                        for k in ("fl", "fr", "lf", "lb", "rf", "rb")}
        self.grip_z = d.site("fridge_grip_fl").xpos[2]

    def fridge_pose(self):
        return se2(*self.task.pose(self.env))

    def base_pose(self):
        return se2(*self.d.mocap_pos[0, :2], self.env._yaw)

    def grip_config(self, kind, reach=REACH):
        """(robot pose in the fridge frame, {side: (palm uv, palm normal in the fridge frame)}) for a grip."""
        s = self.site_uv
        if kind == "front":       # facing the front, palms on it near both sides
            off = s["fl"][0] - PALM_OFF
            return (se2(off + reach, 0.0, np.pi),
                    {"left": ((off, s["fl"][1]), (-1, 0)), "right": ((off, s["fr"][1]), (-1, 0))})
        off = s["lf"][1] + PALM_OFF   # (its left side is at v < 0)
        if kind == "side":        # facing its left side (+x at home), palms near its front and back edges
            return (se2((s["lf"][0] + s["lb"][0]) / 2, off - reach, np.pi / 2),
                    {"left": ((s["lb"][0], off), (0, 1)), "right": ((s["lf"][0], off), (0, 1))})
        if kind == "corner":      # facing its left side from north of it, left palm on it near the front edge
            return (se2(s["lf"][0] + 0.12, off - reach, np.pi / 2), {"left": ((s["lf"][0], off), (0, 1))})
        raise ValueError(kind)

    # ------------------------------------------------------------ low-level control
    def _set_arms(self, palms, F, standoff=0.0, base=None):
        """Arm targets for palm targets given in the fridge frame (F = fridge pose), backed off along the
        palm normal by `standoff`, for the base at SE(2) pose `base` (default: where the pelvis is now)."""
        d, env = self.d, self.env
        if base is None:
            pel, R = d.xpos[env._pelvis], env.base_rot
        else:
            cy, sy, cp, sp = np.cos(base[2]), np.sin(base[2]), np.cos(env._pitch), np.sin(env._pitch)
            pel = np.array([base[0], base[1], d.xpos[env._pelvis, 2]])
            R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        c, s = np.cos(F[2]), np.sin(F[2])
        for side, (uv, n) in palms.items():
            n_w = np.array([c * n[0] - s * n[1], s * n[0] + c * n[1], 0.0])
            p = compose(F, se2(*uv, 0))[:2]
            p_w = np.array([p[0], p[1], self.grip_z]) - standoff * n_w
            self._arm_targets[side] = self.ik.solve(side, (p_w - pel) @ R, n_w @ R, FINGERS_DOWN @ R)

    def _arm_action(self):
        env = self.env
        for side, q in self._arm_targets.items():
            sl = self._arm_act[side]
            i = np.arange(sl.start, sl.stop) - 5
            dq = q - env._stand[i]
            self.a[sl] = np.where(dq >= 0, dq / np.maximum(env._up[i], 1e-9), dq / np.maximum(env._down[i], 1e-9))

    def _hand_action(self):
        for side, (idx, sign) in self._flex.items():
            self.a[idx] = self.closure * sign

    def _drive(self, target, vmax=0.4, wmax=0.8, k=3.0):
        """Base velocity command (robot frame, normalized) toward an SE(2) target."""
        B = self.base_pose()
        dv = (target[:2] - B[:2]) * k
        n = np.linalg.norm(dv)
        if n > vmax:
            dv *= vmax / n
        w = np.clip(k * wrap(target[2] - B[2]), -wmax, wmax)
        c, s = np.cos(B[2]), np.sin(B[2])
        self.a[0:2] = np.array([c * dv[0] + s * dv[1], -s * dv[0] + c * dv[1]]) / MAX_LIN_VEL
        self.a[2] = w / MAX_YAW_RATE
        return np.linalg.norm(target[:2] - B[:2]), abs(wrap(target[2] - B[2]))

    def _act(self):
        self._arm_action()
        self._hand_action()
        return np.clip(self.a, -1, 1)

    # ------------------------------------------------------------ phases (generators of actions)
    def stand_arms(self, n=25):
        start = {s: self._arm_targets.get(s, self.env._stand[(3 if s == "left" else 10):][:7]) for s in ("left", "right")}
        stand = {"left": self.env._stand[3:10], "right": self.env._stand[10:17]}
        self.a[:3] = 0
        self.a[4] = 0
        for k in range(n):
            t = (k + 1) / n
            self._arm_targets = {s: start[s] + t * (stand[s] - start[s]) for s in start}
            yield self._act()

    def goto(self, target, tol=(0.01, 0.03), timeout=400, vmax=0.4):
        for _ in range(timeout):
            e = self._drive(target, vmax=vmax)
            if e[0] < tol[0] and e[1] < tol[1]:
                break
            yield self._act()
        self.a[:3] = 0

    def grip(self, kind, via=(), **config):
        """Walk to the grip pose for `kind` (through world waypoints `via`), put the palms on, close."""
        rel, palms = self.grip_config(kind, **config)
        for w in via:
            yield from self.goto(w, tol=(0.05, 0.15))
        F = self.fridge_pose()
        target = compose(F, rel)
        self.ik.reset()
        self.a[4] = LEAN
        last = []
        for _ in range(500):       # walk in, arms ready for the grip pose (palms READY_OFF off the faces)
            e = self._drive(target)
            self._set_arms(palms, F, READY_OFF, base=target)
            last.append(self.base_pose())
            if (e[0] < 0.008 and e[1] < 0.02) or (len(last) > 20 and np.abs(last[-1] - last[-20]).max() < 0.002):
                break              # there, or the base clamp stopped it short
            yield self._act()
        self.a[:3] = 0
        for k in range(30):        # palms on
            self._drive(target)
            self._set_arms(palms, F, READY_OFF * (1 - (k + 1) / 30))
            yield self._act()
        want = np.array([s in palms for s in ("left", "right")])
        for k in range(40):        # close the hands; the grip assist latches them
            self.closure = min(0.6, 0.6 * (k + 1) / 10)
            self.a[:3] = 0
            yield self._act()
            if np.all(self.env.grips[want]):
                break

    def carry(self, path, v=CARRY_V, w=CARRY_W, tol=(0.012, 0.02), timeout=1500, turn=True):
        """Move the gripped fridge through fridge poses `path` (the base follows; arm targets held).
        turn=False only translates the base by the fridge's position error (for one-handed drags)."""
        for goal in path:
            goal = se2(*goal)
            Fd = self.fridge_pose()
            hist = []
            for _ in range(timeout):
                F, B = self.fridge_pose(), self.base_pose()
                step = goal - Fd
                step[2] = wrap(step[2])
                n = max(np.linalg.norm(step[:2]) / (v * 0.02), abs(step[2]) / (w * 0.02), 1.0)
                Fd = Fd + step / n
                Fd[2] = wrap(Fd[2])
                if turn:
                    target = compose(Fd, compose(inverse(F), B))     # base pose that puts the fridge at Fd
                else:
                    target = se2(*(B[:2] + Fd[:2] - F[:2]), B[2])
                self._drive(target, vmax=0.45, wmax=1.0, k=4.0)
                yield self._act()
                err = goal - F
                hist.append(F)
                if n <= 1.0 and ((np.linalg.norm(err[:2]) < tol[0] and abs(wrap(err[2])) < tol[1])
                                 or (len(hist) > 40 and np.abs(hist[-1] - hist[-40]).max() < 0.002)):
                    break      # there, or stuck
        self.a[:3] = 0

    def release(self, back=0.12):
        """Open the hands, lift the palms off, step back."""
        for k in range(15):
            self.closure = 0.6 * (1 - (k + 1) / 15)
            self.a[:3] = 0
            yield self._act()
        B = self.base_pose()
        target = compose(B, se2(-back, 0, 0))
        yield from self.goto(target, tol=(0.01, 0.05), timeout=60)
        yield from self.stand_arms()

    # ------------------------------------------------------------ the chores
    def move_fridge(self):
        lay = self.env.room.LAYOUT
        home, spot = se2(*lay["fridge_home"]), se2(*lay["fridge_yash_spot"])
        n = np.array([np.cos(home[2]), np.sin(home[2])])
        lane = home[1] + 0.96 * n[1]       # robot's y walking past the fridge's front (the loft is behind it)
        # 1. front grip: pull it straight out as far as the loft lets the robot back up
        yield from self.grip("front")
        yield from self.carry([home + [*(0.38 * n), 0]], v=0.18)
        yield from self.release(back=0.0)
        # 2. round to its +x side; left hand on that side near the front: drag it clear of the nook
        rel, _ = self.grip_config("corner")
        side = compose(self.fridge_pose(), rel)
        B = self.base_pose()
        yield from self.grip("corner", via=[se2(B[0], lane, B[2]), se2(side[0], lane, B[2]), se2(side[0], lane, side[2])])
        yield from self.carry([se2(*(home[:2] + 0.625 * n), home[2])], v=0.15, turn=False)
        yield from self.release(back=0.06)
        # 3. both hands on that side: drag it a bit further out, then east along the corridor onto the floor
        yield from self.grip("side")
        out = home[:2] + 0.765 * n
        yield from self.carry([se2(*out, home[2]), se2(SWING_X, out[1], home[2])])
        yield from self.release()
        # 4. front grip from the north: swing it -90 deg (front to +x) and 5. carry it to the loft's foot
        F = self.fridge_pose()
        rel, _ = self.grip_config("front")
        front = compose(F, rel)
        B = self.base_pose()
        yield from self.grip("front", via=[se2(B[0], front[1], B[2]), se2(B[0], front[1], front[2])])
        yield from self.carry([se2(F[0], spot[1], spot[2]), spot], tol=(0.008, 0.012))
        yield from self.release(back=0.15)
        # step aside onto the open floor and admire it
        B = self.base_pose()
        yield from self.goto(se2(ASIDE[0], B[1], B[2]), tol=(0.03, 0.1))
        yield from self.goto(se2(*ASIDE, np.arctan2(spot[1] - ASIDE[1], spot[0] - ASIDE[0])), tol=(0.02, 0.05))
        for _ in range(40):
            yield self._act()

    def return_fridge(self):
        lay = self.env.room.LAYOUT
        home, spot = se2(*lay["fridge_home"]), se2(*lay["fridge_yash_spot"])
        n = np.array([np.cos(home[2]), np.sin(home[2])])
        out = home[:2] + 0.765 * n
        # 1. front grip (from the east): carry it out onto the open floor and swing it +90 deg
        yield from self.grip("front")
        yield from self.carry([se2(SWING_X, spot[1], spot[2]), se2(SWING_X, out[1], home[2])])
        yield from self.release()
        # 2. both hands on its +x side: drag it west along the corridor, lined up with the nook, and into
        #    the nook's mouth as far as the robot can follow
        rel, _ = self.grip_config("side")
        side = compose(self.fridge_pose(), rel)
        B = self.base_pose()
        yield from self.grip("side", via=[se2(side[0], B[1], B[2]), se2(side[0], B[1], side[2])])
        x = home[0] + 0.003
        yield from self.carry([se2(x, out[1], home[2]), se2(x, home[1] + 0.565 * n[1], home[2])], tol=(0.005, 0.008))
        yield from self.release(back=0.0)
        # 3. round to its front: shove it in with the body (the loft is right behind the robot, so there's
        #    no room for arms-out yet)
        lane = home[1] + 0.97 * n[1]
        B = self.base_pose()
        push = home[2] + np.pi
        yield from self.goto(se2(B[0], lane, B[2]), tol=(0.01, 0.2))
        yield from self.goto(se2(B[0], lane, push), tol=(0.01, 0.03))     # face it, then sidestep across
        yield from self.goto(se2(x, lane, push), tol=(0.01, 0.03), vmax=0.25)
        yield from self.shove(home, depth=0.19)
        # 4. front grip, arms out: seat it home
        rel, _ = self.grip_config("front")
        front = compose(self.fridge_pose(), rel)
        yield from self.grip("front", via=[se2(*front[:2] + 0.05 * n, front[2])])
        yield from self.carry([home], v=0.10, tol=(0.004, 0.01))
        yield from self.release(back=0.0)
        for _ in range(40):
            yield self._act()

    def shove(self, home, depth, v=0.12):
        """Walk forward into the fridge's front (arms down), steering to keep it lined up with `home`,
        until it is within `depth` of home (or stops moving)."""
        n = np.array([np.cos(home[2]), np.sin(home[2])])
        perp = np.array([-n[1], n[0]])
        hist = []
        for _ in range(600):
            F, B = self.fridge_pose(), self.base_pose()
            if (F[:2] - home[:2]) @ n < depth:
                break
            # push off-center to turn it back square (a push left of center turns it right)
            aim = F[:2] @ perp + np.clip(0.4 * wrap(F[2] - home[2]), -0.08, 0.08)
            target = (B[:2] @ n - 0.05) * n + aim * perp
            self._drive(se2(*target, home[2] + np.pi), vmax=v)
            hist.append(F)
            if len(hist) > 40 and np.abs(hist[-1] - hist[-40])[:2].max() < 0.002:
                break
            yield self._act()
        self.a[:3] = 0
        yield from self.goto(compose(self.base_pose(), se2(-0.04, 0, 0)), tol=(0.01, 0.05), timeout=30)

    def run(self, on_step=None, max_steps=None):
        """Run the task's chore to the end. Returns (success at the end, steps, ever_succeeded)."""
        env = self.env
        max_steps = max_steps or env.max_episode_steps
        ever, steps, info = False, 0, {"is_success": False}
        for a in self.chore():
            _, _, term, trunc, info = env.step(a)
            steps += 1
            ever |= info["is_success"]
            if on_step:
                on_step(env, steps)
            if term or trunc or steps >= max_steps:
                break
        return bool(info["is_success"]), steps, ever


def run_seed(task, room, seed, on_step=None):
    """Run the scripted chore once. Returns (success at the end, steps, ever succeeded, fridge pose, env)."""
    env = YashBotEnv(task, room=room, grip_assist=True)
    env.reset(seed=seed)
    ok, steps, ever = FridgeScript(env, task).run(on_step=on_step)
    return ok, steps, ever, env.task.pose(env), env


def save_gif(frames, path, width, frame_ms, colors=128):
    """Small looping gif: downscaled, one shared palette (from a mid-video frame), no dithering."""
    from PIL import Image
    h = round(width * frames[0].shape[0] / frames[0].shape[1])
    ims = [Image.fromarray(f).resize((width, h), Image.LANCZOS) for f in frames]
    palette = ims[len(ims) // 2].quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    ims = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in ims]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=frame_ms, loop=0, optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="move_fridge", choices=["move_fridge", "return_fridge"])
    p.add_argument("--room", default=rooms.DEFAULT_ROOM, choices=rooms.ROOMS)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--video", help="mp4 of the first seed (time-lapse, --speedup x)")
    p.add_argument("--gif", help="gif of the first seed (half the video's frame rate and size)")
    p.add_argument("--camera", default="cam_fridge")
    p.add_argument("--speedup", type=int, default=4)
    args = p.parse_args()

    fps, size = 25, (1280, 720)
    every = round(50 * args.speedup / fps)       # sim steps per video frame (control runs at 50 Hz)
    wins = 0
    for seed in range(args.seed0, args.seed0 + args.seeds):
        t = time.perf_counter()
        frames = []

        def record(env, k):
            if k % every == 1:
                frames.append(viz.render(env.model, env.data, args.camera, *size, room=args.room))

        ok, steps, ever, pose, env = run_seed(args.task, args.room, seed,
                                              on_step=record if (args.video or args.gif) and not frames and
                                              seed == args.seed0 else None)
        wins += ok
        print(f"seed {seed}: success {ok!s:5}  steps {steps:5d}  fridge at ({pose[0]:+.3f}, {pose[1]:+.3f}, "
              f"{np.degrees(pose[2]):+6.1f} deg)  {time.perf_counter() - t:.1f} s")
        if frames:
            frames += [frames[-1]] * fps                 # hold the last frame for a second
            if args.video:
                viz.save_video(frames, args.video, fps=fps, crf=22)
                print(f"wrote {args.video} ({len(frames) / fps:.1f} s)")
            if args.gif:
                save_gif(frames[::2], args.gif, width=480, frame_ms=2000 // fps)
                print(f"wrote {args.gif}")
    print(f"{args.task} in {args.room}: {wins}/{args.seeds} succeeded")


if __name__ == "__main__":
    main()
