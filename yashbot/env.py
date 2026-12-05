"""Gymnasium env: the Unitree G1 doing chores in the dorm room.

Control runs at 50 Hz. Every action entry is in [-1, 1].

  holonomic  action = [vx, vy, yaw_rate, height, pitch] + 31 joint targets: WAIST(3), arm("left")(7),
             arm("right")(7), hand("left")(7), hand("right")(7) (name order from robot.py).
             vx, vy, yaw_rate move the `base_mocap` the pelvis is welded to, clamped to the open floor.
             height in [-1, 0] crouches (0 = straight legs, -1 = lowest the legs support at the current
             pitch; > 0 = 0); pitch in [0, 1] leans the pelvis forward up to MAX_PITCH (< 0 = upright).
             Both are rate-limited. The legs follow a closed-form IK that keeps the feet flat under
             the pelvis.
  free       action = 43 joint targets: LEGS(12) followed by the same 31 as above. Episode terminates
             if the pelvis drops below FALL_HEIGHT.
Either mode also terminates when the task says it failed (task.failed: e.g. the fridge tipped over).

Joint targets: a=0 is the stand pose, a=+1/-1 the upper/lower joint limit (piecewise linear).

grip_assist (default: the task's, on only for move_fridge): a stand-in for a real grasp on heavy
furniture. A hand latches onto the task's grip body (a weld equality, welded where it is) while its
palm is within GRIP_RADIUS of one of the task's grip sites and the hand is closed (mean commanded
flexion of its thumb/index/middle joints >= GRIP_CLOSED of the way to their limits); it lets go when
the hand opens. This is NOT physical: the weld holds any load the arm can carry.

room: a name from yashbot.rooms.ROOMS (default DEFAULT_ROOM). The env reads the room's geometry only
through its CONTRACT names and its LAYOUT (see yashbot/rooms/__init__.py).

Observation (float32), in order:
  base pos (3, world), yaw sin/cos (2), gravity in base frame (3), base lin vel (3) and ang vel (3)
  in base frame, [holonomic only: crouch depth (m) and pelvis pitch (rad), 2], controlled joint
  qpos (n), controlled joint qvel (n), left/right palm position in the base frame (6), then
  task.observe() (task.extra_obs_dim). n = 31 holonomic, 43 free.
"""
import time

import gymnasium as gym
import mujoco
import numpy as np

from . import rooms
from .robot import LEGS, WAIST, arm, hand
from .scene import build_spec
from .tasks import TASKS

CTRL_DT = 0.02
MAX_LIN_VEL = 0.5      # m/s, holonomic base command at |a| = 1
MAX_YAW_RATE = 1.0     # rad/s
BASE_RADIUS = 0.25     # m, the holonomic base keeps the pelvis this far from walls/furniture
BASE_HOVER = 0.01      # m, holonomic: weld the pelvis this much above stand height so the feet
                       # clear the carpet instead of dragging on it
MAX_PITCH = 1.2        # rad, holonomic forward lean of the pelvis at pitch = 1
MAX_PITCH_RATE = 1.5   # rad/s
MAX_KNEE_RATE = 3.0    # rad/s, crouch speed (rate-limited at the knee: near straight legs a few mm
                       # of drop is a large knee angle, so limiting the drop alone would snap the knee)
# Deepest crouch with the feet flat: the ankle's dorsiflexion limit (-0.87 rad) binds, and leaning
# moves the hips back over the heels, so the legs support more drop as the pitch grows.
DROP_MAX = (0.17, 0.10)  # m, m/rad: max drop = DROP_MAX[0] + DROP_MAX[1] * pitch
FALL_HEIGHT = 0.35     # m, free mode terminates when the pelvis drops below this
PALM_POS = (0.10, 0.03, 0.0)  # grasp center in {side}_wrist_yaw_link; y is -/+ for left/right
GRID_RES = 0.02        # m, open-floor occupancy grid for the holonomic clamp
GRIP_RADIUS = 0.03     # m, grip assist: palm-to-grip-site distance that latches a closed hand
GRIP_CLOSED = 0.5      # grip assist: commanded flexion fraction that counts as a closed hand
GRIP_FLEX = ("thumb_2", "middle_0", "middle_1", "index_0", "index_1")  # Dex3 joints that close the hand


class YashBotEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": int(1 / CTRL_DT)}

    def __init__(self, task="lights_off", base_mode="holonomic", render_mode=None, camera=None,
                 width=640, height=480, max_episode_steps=None, room=rooms.DEFAULT_ROOM, skin="yash",
                 grip_assist=None):
        assert task in TASKS, f"unknown task {task!r}; choose from {list(TASKS)}"
        assert base_mode in ("holonomic", "free"), base_mode
        assert render_mode is None or render_mode in self.metadata["render_modes"], render_mode
        self.task = TASKS[task]()
        self.room = rooms.get(room)
        missing = [k for k in self.task.layout_keys if k not in self.room.LAYOUT]
        if missing:
            raise ValueError(f"room {room!r} can't run task {task!r}: its LAYOUT has no {missing} "
                             f"(see the LAYOUT in {self.room.__name__})")
        self.grip_assist = self.task.grip_assist if grip_assist is None else bool(grip_assist)
        if self.grip_assist and not self.task.grip_body:
            raise ValueError(f"task {task!r} has nothing to grip (grip_assist needs task.grip_body)")
        self.base_mode = base_mode
        self.holonomic = base_mode == "holonomic"
        self.render_mode = render_mode
        self.camera = camera or self.room.LAYOUT["task_camera"][task]
        self.width, self.height = width, height
        self.max_episode_steps = max_episode_steps or self.task.max_episode_steps

        spec = build_spec(robot=True, base_mode=base_mode, room=room, skin=skin)
        for side, sy in (("left", -1), ("right", 1)):
            spec.body(f"{side}_wrist_yaw_link").add_site(
                name=f"{side}_palm", pos=[PALM_POS[0], sy * PALM_POS[1], PALM_POS[2]], size=[0.015, 0, 0])
            if self.grip_assist:  # off until the hand latches on (relpose is set then)
                spec.add_equality(name=f"grip_{side}", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                                  name1=f"{side}_wrist_yaw_link", name2=self.task.grip_body, active=False)
        m = self.model = spec.compile()
        d = self.data = mujoco.MjData(m)
        self.frame_skip = round(CTRL_DT / m.opt.timestep)
        self._key = m.key("stand").id
        m.camera(self.camera)  # KeyError if the camera doesn't exist

        joints = (LEGS if not self.holonomic else []) + WAIST + arm("left") + arm("right") + hand("left") + hand("right")
        self._act = np.array([m.actuator(j).id for j in joints])
        self._qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in joints])
        self._vadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in joints])
        self._stand_ctrl = m.key_ctrl[self._key].copy()
        self._stand = self._stand_ctrl[self._act]
        lo, hi = m.actuator_ctrlrange[self._act].T
        self._up, self._down = hi - self._stand, self._stand - lo

        self._pelvis = m.body("pelvis").id
        self._free_adr = m.jnt_qposadr[m.body_jntadr[self._pelvis]]
        self._free_vadr = m.jnt_dofadr[m.body_jntadr[self._pelvis]]
        self._palms = [m.site("left_palm").id, m.site("right_palm").id]
        self._robot_geom = m.body_rootid[m.geom_bodyid] == self._pelvis
        self._floor_geom = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        self._check_geom = self._robot_geom | np.isin(m.geom_bodyid, [m.body(b).id for b in self.task.props])
        if self.grip_assist:
            self._grip_eq = np.array([m.equality(f"grip_{side}").id for side in ("left", "right")])
            self._grip_sites = np.array([m.site(n).id for n in self.task.grip_sites])
            self._flex = []  # per hand: (actuator ids, the flexion limit of each joint)
            for side in ("left", "right"):
                ids = np.array([m.actuator(f"{side}_hand_{j}_joint").id for j in GRIP_FLEX])
                lo, hi = m.actuator_ctrlrange[ids].T
                self._flex.append((ids, np.where(np.abs(lo) > np.abs(hi), lo, hi)))
        mujoco.mj_resetDataKeyframe(m, d, self._key)
        mujoco.mj_forward(m, d)
        self._free_grid = self._open_floor_grid()
        self._stand_z = m.key_qpos[self._key, self._free_adr + 2]
        self._leg_geometry()

        nb = 5 if self.holonomic else 0
        self.action_space = gym.spaces.Box(-1.0, 1.0, (nb + len(joints),), np.float32)
        obs_dim = 14 + (2 if self.holonomic else 0) + 2 * len(joints) + 6 + self.task.extra_obs_dim
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)

        self._steps = 0
        self._yaw = self._drop = self._pitch = self._knee = 0.0
        self._renderer = None
        self._viewer = None
        self._last_sync = 0.0

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        for _ in range(100):
            mujoco.mj_resetDataKeyframe(m, d, self._key)
            self.task.reset(self, self.np_random)
            mujoco.mj_forward(m, d)
            if self.base_is_free(d.qpos[self._free_adr:self._free_adr + 2]) and not self.bad_contacts():
                break
        else:
            raise RuntimeError(f"{type(self.task).__name__}: no collision-free spawn in 100 tries")
        self.room.sync_lights(m, d)
        self._steps = 0
        if self.render_mode == "human":
            self.render()
        return self._obs(), {"is_success": bool(self.task.success(self))}

    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d.ctrl[:] = self._stand_ctrl
        if self.holonomic:
            self._move_base(a[:5])
            d.ctrl[self._ik_act] = np.tile(self.leg_ik(self._drop, self._pitch), 2)
            a = a[5:]
        d.ctrl[self._act] = self._stand + np.where(a >= 0, a * self._up, a * self._down)
        if self.grip_assist:
            self._update_grips()
        mujoco.mj_step(m, d, nstep=self.frame_skip)
        self.room.sync_lights(m, d)
        self._steps += 1

        self.task.after_step(self)
        parts = self.task.reward(self)
        success = bool(self.task.success(self))
        terminated = ((not self.holonomic) and d.xpos[self._pelvis, 2] < FALL_HEIGHT) or self.task.failed(self)
        truncated = self._steps >= self.max_episode_steps
        info = {"is_success": success, **{f"reward_{k}": float(v) for k, v in parts.items()}}
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(sum(parts.values())), bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, self.height, self.width)
            self._renderer.update_scene(self.data, camera=self.camera)
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer
                try:
                    self._viewer = viewer.launch_passive(self.model, self.data)
                except RuntimeError as e:
                    raise RuntimeError("render_mode='human' needs the MuJoCo viewer; on macOS run your script "
                                       "with `mjpython` (e.g. .venv/bin/mjpython script.py)") from e
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self._viewer.cam.fixedcamid = self.model.camera(self.camera).id
            time.sleep(max(0.0, CTRL_DT - (time.perf_counter() - self._last_sync)))  # ~real time
            self._viewer.sync()
            self._last_sync = time.perf_counter()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    # ---------------------------------------------------------------- helpers for tasks
    @property
    def base_rot(self):
        return self.data.xmat[self._pelvis].reshape(3, 3)

    def palm_pos(self):
        """(2, 3) world positions of the left/right palm sites."""
        return self.data.site_xpos[self._palms]

    def to_base(self, v):
        """Rotate world-frame vector(s) (..., 3) into the base (pelvis) frame."""
        return np.asarray(v) @ self.base_rot

    def rel_to_palms(self, p):
        """(6,) vector from each palm to world point p, in the base frame."""
        return self.to_base(np.asarray(p) - self.palm_pos()).ravel()

    def place_robot(self, xy, yaw):
        """Put the robot (standing) at world xy with heading yaw. Call before mj_forward."""
        d, a = self.data, self._free_adr
        pos = [xy[0], xy[1], self._stand_z + (BASE_HOVER if self.holonomic else 0)]
        quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[a:a + 3] = pos
        d.qpos[a + 3:a + 7] = quat
        if self.holonomic:
            d.mocap_pos[0] = pos
            d.mocap_quat[0] = quat
            self._yaw, self._drop, self._pitch, self._knee = yaw, 0.0, 0.0, 0.0

    def drop_range(self, pitch):
        """(min, max) pelvis drop below stand height at this pitch: min keeps the straight legs on
        the floor (leaning raises the hips), max is the deepest flat-footed crouch (DROP_MAX)."""
        return self._drop_at(0.0, pitch), DROP_MAX[0] + DROP_MAX[1] * pitch

    def _drop_at(self, knee, pitch):
        """Pelvis drop that puts the feet flat on the floor with this knee bend and pitch."""
        (hx, hz), (ax, az), l1, l2 = self._hip, self._ankle, self._thigh, self._shank
        c, s = np.cos(pitch), np.sin(pitch)
        u = hx * c + hz * s - ax
        return hz * c - hx * s - az - np.sqrt(l1 * l1 + l2 * l2 + 2 * l1 * l2 * np.cos(knee) - u * u)

    def leg_ik(self, drop, pitch):
        """Closed-form sagittal-plane IK -> (hip_pitch, knee, ankle_pitch) that keeps each foot flat
        at its stand position while the pelvis is lowered by `drop` and pitched forward by `pitch`."""
        (hx, hz), (ax, az), l1, l2 = self._hip, self._ankle, self._thigh, self._shank
        c, s = np.cos(pitch), np.sin(pitch)
        u = hx * c + hz * s - ax           # hip joint relative to the ankle joint: forward
        v = hz * c - hx * s - drop - az    # ... and up
        knee = np.arccos(np.clip((u * u + v * v - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1.0, 1.0))
        thigh = np.arctan2(u, v) - np.arctan2(l2 * np.sin(knee), l1 + l2 * np.cos(knee))  # vs vertical
        return np.array([thigh - pitch, knee, -(thigh + knee)])

    def base_is_free(self, xy):
        """True if world xy is open floor for the pelvis (BASE_RADIUS from walls and static furniture)."""
        x0, _, y0, _ = self.room.LAYOUT["bounds"]
        i, j = np.floor((np.asarray(xy) - [x0, y0]) / GRID_RES).astype(int)
        nx, ny = self._free_grid.shape
        return bool(0 <= i < nx and 0 <= j < ny and self._free_grid[i, j])

    @property
    def grips(self):
        """(2,) bool: is the left / right hand latched onto the grip body (grip assist; always False without)."""
        if not self.grip_assist:
            return np.zeros(2, bool)
        return self.data.eq_active[self._grip_eq].astype(bool)

    def hand_closure(self, side):
        """Commanded flexion of hand 0 (left) / 1 (right): 0 = open, 1 = closed (grip assist only)."""
        ids, limit = self._flex[side]
        return float(np.mean(self.data.ctrl[ids] / limit))

    def bad_contacts(self):
        """Number of contacts between the robot or the task's props and anything except the floor
        (robot self-contacts excluded)."""
        c = self.data.contact
        g1, g2 = c.geom1[:self.data.ncon], c.geom2[:self.data.ncon]
        involved = self._check_geom[g1] | self._check_geom[g2]
        floor = self._floor_geom[g1] | self._floor_geom[g2]
        self_contact = self._robot_geom[g1] & self._robot_geom[g2]
        return int(np.sum(involved & ~floor & ~self_contact))

    # ---------------------------------------------------------------- internals
    def _update_grips(self):
        """Grip assist: latch a closed hand whose palm is at a grip site (welded where it is); release
        an open one."""
        m, d = self.model, self.data
        for side, eq in enumerate(self._grip_eq):
            closed = self.hand_closure(side) >= GRIP_CLOSED
            if d.eq_active[eq] and not closed:
                d.eq_active[eq] = 0
            elif not d.eq_active[eq] and closed:
                gap = np.linalg.norm(d.site_xpos[self._grip_sites] - d.site_xpos[self._palms[side]], axis=1)
                if gap.min() < GRIP_RADIUS:
                    hand, obj = m.eq_obj1id[eq], m.eq_obj2id[eq]
                    palm = d.site_xpos[self._palms[side]]
                    q = np.zeros(4)
                    mujoco.mju_negQuat(q, d.xquat[hand])
                    # weld at the palm: the anchor in the object's frame [0:3] and in the hand's [3:6],
                    # and the object's orientation relative to the hand [6:10]
                    m.eq_data[eq, :3] = (palm - d.xpos[obj]) @ d.xmat[obj].reshape(3, 3)
                    m.eq_data[eq, 3:6] = (palm - d.xpos[hand]) @ d.xmat[hand].reshape(3, 3)
                    mujoco.mju_mulQuat(m.eq_data[eq, 6:10], q, d.xquat[obj])
                    d.eq_active[eq] = 1

    def _move_base(self, cmd):
        d = self.data
        dp, dk = MAX_PITCH_RATE * CTRL_DT, MAX_KNEE_RATE * CTRL_DT
        self._pitch += np.clip(max(cmd[4], 0.0) * MAX_PITCH - self._pitch, -dp, dp)
        lo, hi = self.drop_range(self._pitch)
        knee_target = self.leg_ik(lo + max(-cmd[3], 0.0) * (hi - lo), self._pitch)[1]
        self._knee += np.clip(knee_target - self._knee, -dk, dk)
        self._knee = min(self._knee, self.leg_ik(hi, self._pitch)[1])
        self._drop = self._drop_at(self._knee, self._pitch)
        d.mocap_pos[0, 2] = self._stand_z + BASE_HOVER - self._drop

        self._yaw += cmd[2] * MAX_YAW_RATE * CTRL_DT
        c, s = np.cos(self._yaw), np.sin(self._yaw)
        vx, vy = cmd[:2] * MAX_LIN_VEL * CTRL_DT
        p = d.mocap_pos[0, :2].copy()
        dp = np.array([c * vx - s * vy, s * vx + c * vy])
        for cand in (p + dp, p + [dp[0], 0], p + [0, dp[1]]):  # slide along obstacles
            if self.base_is_free(cand):
                d.mocap_pos[0, :2] = cand
                break
        mujoco.mju_mulQuat(d.mocap_quat[0], [np.cos(self._yaw / 2), 0, 0, np.sin(self._yaw / 2)],
                           [np.cos(self._pitch / 2), 0, np.sin(self._pitch / 2), 0])

    def _leg_geometry(self):
        """Sagittal leg geometry for leg_ik, read from the model at the stand pose (legs at zero)."""
        m, d = self.model, self.data
        p = d.xpos[self._pelvis]
        hip, knee, ankle = (((d.xpos[m.body(f"left_{b}").id] - p) @ self.base_rot)[[0, 2]]
                            for b in ("hip_pitch_link", "knee_link", "ankle_pitch_link"))
        # the closed form assumes hip, knee and ankle are stacked vertically at zero joint angles
        assert abs(hip[0] - knee[0]) < 1e-3 and abs(knee[0] - ankle[0]) < 1e-3
        self._hip, self._ankle = hip, ankle
        self._thigh, self._shank = hip[1] - knee[1], knee[1] - ankle[1]
        self._ik_act = np.array([m.actuator(f"{s}_{j}_joint").id for s in ("left", "right")
                                 for j in ("hip_pitch", "knee", "ankle_pitch")])

    def _obs(self):
        d = self.data
        R = self.base_rot
        a = self._free_adr
        yaw = np.arctan2(R[1, 0], R[0, 0])
        v = d.qvel[self._free_vadr:self._free_vadr + 6]  # world lin vel, local ang vel
        return np.concatenate([
            d.qpos[a:a + 3], [np.sin(yaw), np.cos(yaw)], -R[2], R.T @ v[:3], v[3:],
            [self._drop, self._pitch] if self.holonomic else [],
            d.qpos[self._qadr], d.qvel[self._vadr],
            self.to_base(self.palm_pos() - d.xpos[self._pelvis]).ravel(),
            self.task.observe(self),
        ]).astype(np.float32)

    def _geom_world_aabb(self):
        """(ngeom, 2, 3) world-frame [min, max] corners of every geom's bounding box."""
        m, d = self.model, self.data
        signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T  # (8, 3)
        local = m.geom_aabb[:, None, :3] + signs[None] * m.geom_aabb[:, None, 3:]  # (ngeom, 8, 3)
        world = np.einsum("gij,gkj->gki", d.geom_xmat.reshape(-1, 3, 3), local) + d.geom_xpos[:, None]
        return np.stack([world.min(1), world.max(1)], axis=1)

    def _open_floor_grid(self):
        """Boolean grid over the room interior (LAYOUT["bounds"]): True where the pelvis can be without
        the robot body hitting walls or static furniture (inflated by BASE_RADIUS)."""
        m = self.model
        x0, x1, y0, y1 = self.room.LAYOUT["bounds"]
        X, Y = np.meshgrid(np.arange(x0, x1, GRID_RES) + GRID_RES / 2,
                           np.arange(y0, y1, GRID_RES) + GRID_RES / 2, indexing="ij")
        r = BASE_RADIUS
        free = (X >= x0 + r) & (X <= x1 - r) & (Y >= y0 + r) & (Y <= y1 - r)
        aabb = self._geom_world_aabb()
        static = m.body_weldid[m.geom_bodyid] == 0
        collides = (m.geom_contype | m.geom_conaffinity) > 0
        # obstacles at robot-body height (the loft deck, shelves, ceiling are above the head)
        in_band = (aabb[:, 1, 2] > 0.05) & (aabb[:, 0, 2] < 1.35)
        for g in np.flatnonzero(static & collides & in_band & ~self._floor_geom & ~self._robot_geom):
            (x0, y0, _), (x1, y1, _) = aabb[g]
            free &= ~((X > x0 - r) & (X < x1 + r) & (Y > y0 - r) & (Y < y1 + r))
        return free
