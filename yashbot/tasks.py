"""Chores for YashBotEnv.

A task randomizes its initial state (robot spawn + object/joint states), adds task observations,
and defines dense reward + success. Rewards are returned as a dict of already-weighted
components; the env sums them and reports each as info["reward_<name>"]. Episodes don't end on
success (manipulation-benchmark style); the success bonus is paid every step the chore stays done.

Tasks know nothing about a room's geometry beyond its CONTRACT names (joints, sites, bodies) and
env.room.LAYOUT (spawn rects, floor_clear, container radii, fridge poses), all in MuJoCo world
coordinates. A task that needs optional LAYOUT keys lists them in layout_keys; rooms without them
can't run it (the env raises).
"""
from math import radians

import mujoco
import numpy as np

REACH_W, PROGRESS_W, SUCCESS_W = 1.0, 2.0, 5.0
ALIGN_W, TIP_W = 1.0, 5.0


def uniform_xy(rng, rect, margin=0.0):
    """Uniform world xy in rect (x0, x1, y0, y1), shrunk by `margin` on every side."""
    x0, x1, y0, y1 = rect
    return np.array([rng.uniform(x0 + margin, x1 - margin), rng.uniform(y0 + margin, y1 - margin)])


def reach_reward(dist):
    return REACH_W * (1 - np.tanh(5 * dist))


def wrap(a):
    """Angle(s) wrapped to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


class Task:
    max_episode_steps = 500
    extra_obs_dim = 0
    props = ()              # bodies the task moves; reset rejects spawns where they touch anything but the floor
    layout_keys = ()        # optional LAYOUT keys the task needs
    grip_assist = False     # the env's grip_assist default for this task
    grip_body, grip_sites = None, ()   # what the grip assist latches onto, and where (site names)

    def after_step(self, env):
        """Called once per env.step, after the physics and before reward / success."""

    def failed(self, env) -> bool:
        """End the episode (terminated=True), e.g. the chore went irrecoverably wrong."""
        return False

    def reset(self, env, rng):
        """Set the robot pose and object states in env.data (already reset to the stand keyframe)."""
        raise NotImplementedError

    def observe(self, env) -> np.ndarray:
        raise NotImplementedError

    def reward(self, env) -> dict:
        raise NotImplementedError

    def success(self, env) -> bool:
        raise NotImplementedError

    @staticmethod
    def spawn_robot(env, rng, rect, face=None, yaw_noise=0.35):
        """Stand the robot uniformly in world rect (x0, x1, y0, y1), heading toward world point
        `face` (+/- yaw_noise) or a random heading. Returns the world xy."""
        xy = uniform_xy(rng, rect)
        if face is None:
            yaw = rng.uniform(-np.pi, np.pi)
        else:
            yaw = np.arctan2(face[1] - xy[1], face[0] - xy[0]) + rng.uniform(-yaw_noise, yaw_noise)
        env.place_robot(xy, yaw)
        return xy


class _ReturnHinge(Task):
    """Bring a hinge joint from an open/on state back below a threshold (door, fridge, switch)."""
    joint = site = None
    start = (0.0, 0.0)        # initial qpos range
    done_below = 0.0          # success when qpos < done_below
    spawn = None              # key of the robot's spawn rect in the room's LAYOUT["spawn"]
    extra_obs_dim = 7

    def reset(self, env, rng):
        self.q0 = rng.uniform(*self.start)
        env.data.joint(self.joint).qpos = self.q0
        mujoco.mj_forward(env.model, env.data)
        self.spawn_robot(env, rng, env.room.LAYOUT["spawn"][self.spawn], face=env.data.site(self.site).xpos)

    def _q(self, env):
        return env.data.joint(self.joint).qpos[0]

    def observe(self, env):
        q_norm = self._q(env) / env.model.joint(self.joint).range[1]
        return np.concatenate([env.rel_to_palms(env.data.site(self.site).xpos), [q_norm]])

    def reward(self, env):
        dist = np.linalg.norm(env.palm_pos() - env.data.site(self.site).xpos, axis=1).min()
        return dict(reach=reach_reward(dist),
                    progress=PROGRESS_W * np.clip(1 - self._q(env) / self.q0, 0, 1),
                    success=SUCCESS_W * self.success(env))

    def success(self, env):
        return bool(self._q(env) < self.done_below)


class LightsOff(_ReturnHinge):
    """Switch starts ON; flip it OFF (light_switch < 0). Robot spawns near the switch by the door."""
    joint, site = "light_switch", "light_switch_paddle"
    start, done_below = (0.2, 0.3), 0.0
    spawn = "lights_off"
    max_episode_steps = 250


class CloseDoor(_ReturnHinge):
    """Door starts open 60-90 deg; push it closed (< 5 deg). Robot spawns past the free edge, on
    the handle (push) side of the leaf."""
    joint, site = "door_hinge", "door_handle"
    start, done_below = (radians(60), radians(90)), radians(5)
    spawn = "close_door"
    max_episode_steps = 400


class CloseFridge(_ReturnHinge):
    """MicroChill door (hinged on its entry side) starts open 60-100 deg; push it closed (< 5 deg).
    Robot spawns on the entry side of the open door, facing the handle on its outer face."""
    joint, site = "fridge_door_hinge", "fridge_handle"
    start, done_below = (radians(60), radians(100)), radians(5)
    spawn = "close_fridge"
    max_episode_steps = 300


class _PutIn(Task):
    """Carry free bodies `props` from the open floor into a container."""
    opening = None            # site at the center of the container's open top
    radius = None             # LAYOUT key of the container footprint (inscribed circle) around the opening
    spacing = 0.35            # min distance between items on the floor
    robot_clearance = 0.5     # min distance from the robot to any item at spawn

    @property
    def extra_obs_dim(self):
        return 10 * len(self.props)

    def reset(self, env, rng):
        m, d = env.model, env.data
        floor = env.room.LAYOUT["floor_clear"]
        placed = []
        for name in self.props:
            for _ in range(100):
                xy = uniform_xy(rng, floor, 0.15)
                if all(np.linalg.norm(xy - p) > self.spacing for p in placed):
                    break
            placed.append(xy)
            a = m.jnt_qposadr[m.body(name).jntadr[0]]
            yaw = rng.uniform(-np.pi, np.pi)
            d.qpos[a:a + 2] = xy          # keep the room's resting height and orientation, add a yaw
            mujoco.mju_mulQuat(d.qpos[a + 3:a + 7], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
                               m.qpos0[a + 3:a + 7])
        for _ in range(100):  # robot on the open floor, clear of the items, facing the nearest one
            xy = uniform_xy(rng, floor)
            dists = [np.linalg.norm(xy - p) for p in placed]
            if min(dists) > self.robot_clearance:
                break
        p = placed[int(np.argmin(dists))]
        env.place_robot(xy, np.arctan2(p[1] - xy[1], p[0] - xy[0]) + rng.uniform(-0.35, 0.35))

    def _items(self, env):
        """(k, 3) item centers of mass, (k,) inside-container flags, opening position."""
        pos = np.array([env.data.body(n).xipos for n in self.props])
        o = env.data.site(self.opening).xpos
        inside = (np.linalg.norm(pos[:, :2] - o[:2], axis=1) < env.room.LAYOUT[self.radius]) & (pos[:, 2] < o[2])
        return pos, inside, o

    def observe(self, env):
        pos, inside, o = self._items(env)
        return np.concatenate([np.concatenate([env.rel_to_palms(p), env.to_base(o - p), [f]])
                               for p, f in zip(pos, inside)])

    def reward(self, env):
        pos, inside, o = self._items(env)
        if inside.all():
            reach = REACH_W
        else:
            reach = reach_reward(np.linalg.norm(env.palm_pos()[:, None] - pos[~inside][None], axis=2).min())
        to_opening = np.linalg.norm(pos - o, axis=1)
        place = np.where(inside, 1.0, 0.5 * (1 - np.tanh(2 * to_opening)))
        return dict(reach=reach, progress=PROGRESS_W * place.mean(), success=SUCCESS_W * inside.all())

    def success(self, env):
        return bool(self._items(env)[1].all())


class Laundry(_PutIn):
    """3 laundry items scattered on the open floor; put them all in the hamper."""
    props = ("laundry_0", "laundry_1", "laundry_2")
    opening, radius = "hamper_opening", "hamper_r"
    max_episode_steps = 1500


class Trash(_PutIn):
    """Trash bag on the floor; put it in the trash bin."""
    props = ("trash_bag",)
    opening, radius = "trash_bin_opening", "trash_bin_r"
    max_episode_steps = 750


class _SlideFridge(Task):
    """Slide the fridge (free body `fridge`, ~31 kg with the microwave) from the LAYOUT pose `start`
    (plus uniform noise) to the LAYOUT pose `goal`. Poses are (x, y, yaw): the body origin and the
    heading of its front face. Success: within tol_xy and tol_yaw for HOLD_S. The episode terminates
    if the fridge's up axis tilts past TIP_LIMIT.

    Observation (23): fridge pose relative to the goal (dx, dy in the goal frame, sin/cos dyaw), fridge
    position (3) and heading sin/cos (2) in the base frame, front-face center (site fridge_front)
    minus each palm (6), nearest grip site minus each palm (6), grip-assist latched flags (2); vectors
    in the base frame."""
    props = ("fridge", "fridge_door")
    grip_body = "fridge"
    grip_sites = tuple(f"fridge_grip_{k}" for k in ("fl", "fr", "lf", "lb", "rf", "rb"))
    start = goal = None       # LAYOUT keys of the start and goal poses
    xy_noise = yaw_noise = 0.0
    tol_xy = tol_yaw = None
    reach_site = "fridge_front"   # the reach term pulls the palms here (None: to the nearest grip site)
    spawn = None              # key of the robot's spawn rect in LAYOUT["spawn"]
    HOLD_S = 0.5
    TIP_LIMIT = radians(15)
    extra_obs_dim = 23

    @property
    def layout_keys(self):
        return ("fridge_home", self.start, self.goal)

    def reset(self, env, rng):
        m, d = env.model, env.data
        lay = env.room.LAYOUT
        self._fridge = m.body("fridge").id
        self._adr = m.jnt_qposadr[m.body_jntadr[self._fridge]]
        q0 = m.qpos0[self._adr + 3:self._adr + 7]          # orientation at home
        self._R0 = np.zeros(9)
        mujoco.mju_quat2Mat(self._R0, q0)
        self._R0 = self._R0.reshape(3, 3)
        self._home_yaw = lay["fridge_home"][2]
        self._goal = np.array(lay[self.goal], float)
        x, y, yaw = lay[self.start]
        xy = np.array([x, y]) + rng.uniform(-self.xy_noise, self.xy_noise, 2)
        yaw += rng.uniform(-self.yaw_noise, self.yaw_noise)
        dq = [np.cos((yaw - self._home_yaw) / 2), 0, 0, np.sin((yaw - self._home_yaw) / 2)]
        d.qpos[self._adr:self._adr + 2] = xy                # keep the resting height
        mujoco.mju_mulQuat(d.qpos[self._adr + 3:self._adr + 7], dq, q0)
        mujoco.mj_kinematics(m, d)
        self._dist0 = max(np.linalg.norm(xy - self._goal[:2]), 1e-6)
        self._held = 0
        self._hold_steps = round(self.HOLD_S / (m.opt.timestep * env.frame_skip))
        self.spawn_robot(env, rng, lay["spawn"][self.spawn], face=d.site("fridge_front").xpos, yaw_noise=0.2)

    def pose(self, env):
        """The fridge's (x, y, yaw) now (yaw = heading of its front face)."""
        R = env.data.xmat[self._fridge].reshape(3, 3) @ self._R0.T
        return (*env.data.xpos[self._fridge, :2], float(wrap(self._home_yaw + np.arctan2(R[1, 0], R[0, 0]))))

    def tilt(self, env):
        """Angle (rad) between the fridge's up axis and the world's."""
        return float(np.arccos(np.clip(env.data.xmat[self._fridge, 8], -1.0, 1.0)))

    def _errors(self, env):
        x, y, yaw = self.pose(env)
        return np.linalg.norm([x - self._goal[0], y - self._goal[1]]), float(wrap(yaw - self._goal[2]))

    def after_step(self, env):
        dist, dyaw = self._errors(env)
        self._held = self._held + 1 if dist < self.tol_xy and abs(dyaw) < self.tol_yaw else 0

    def _grip_vectors(self, env):
        """(2, 3) world vectors from each palm to its nearest grip site."""
        sites = np.array([env.data.site(n).xpos for n in self.grip_sites])
        v = sites[None] - env.palm_pos()[:, None]                    # (palm, site, 3)
        return v[np.arange(2), np.linalg.norm(v, axis=2).argmin(1)]

    def observe(self, env):
        d = env.data
        x, y, yaw = self.pose(env)
        gx, gy, gyaw = self._goal
        c, s = np.cos(gyaw), np.sin(gyaw)
        dx, dy = x - gx, y - gy
        base_yaw = np.arctan2(env.base_rot[1, 0], env.base_rot[0, 0])
        rel_yaw = yaw - base_yaw
        return np.concatenate([
            [c * dx + s * dy, -s * dx + c * dy, np.sin(yaw - gyaw), np.cos(yaw - gyaw)],
            env.to_base(d.xpos[self._fridge] - d.xpos[env._pelvis]), [np.sin(rel_yaw), np.cos(rel_yaw)],
            env.rel_to_palms(d.site("fridge_front").xpos),
            env.to_base(self._grip_vectors(env)).ravel(),
            env.grips.astype(float),
        ])

    def reward(self, env):
        dist, dyaw = self._errors(env)
        if self.reach_site:
            reach = np.linalg.norm(env.palm_pos() - env.data.site(self.reach_site).xpos, axis=1).min()
        else:
            reach = np.linalg.norm(self._grip_vectors(env), axis=1).mean()
        return dict(reach=reach_reward(reach),
                    progress=PROGRESS_W * np.clip(1 - dist / self._dist0, 0, 1),
                    align=ALIGN_W * (1 - abs(dyaw) / np.pi),
                    tip=-TIP_W * self.tilt(env),
                    success=SUCCESS_W * self.success(env))

    def success(self, env):
        return self._held >= self._hold_steps

    def failed(self, env):
        return self.tilt(env) > self.TIP_LIMIT


class MoveFridge(_SlideFridge):
    """Yash's daily ritual: the fridge starts home in its closet nook (door closed, a few mm of noise); slide
    it to LAYOUT["fridge_yash_spot"] at the foot of his loft (within 8 cm / 10 deg). It's boxed in on three
    sides, so it has to be pulled out first: grip assist is on by default. The robot spawns in front of it."""
    start, goal = "fridge_home", "fridge_yash_spot"
    xy_noise, yaw_noise = 0.003, radians(0.5)
    tol_xy, tol_yaw = 0.08, radians(10)
    grip_assist = True
    reach_site = None
    spawn = "move_fridge"
    max_episode_steps = 3000


class ReturnFridge(_SlideFridge):
    """The reverse: the fridge starts at the foot of the loft (fridge_yash_spot, +-10 cm, +-10 deg); put it
    back home in its nook (within 4 cm / 5 deg). The robot spawns facing its front."""
    start, goal = "fridge_yash_spot", "fridge_home"
    xy_noise, yaw_noise = 0.10, radians(10)
    tol_xy, tol_yaw = 0.04, radians(5)
    spawn = "return_fridge"
    max_episode_steps = 3000


TASKS = {
    "lights_off": LightsOff,
    "close_door": CloseDoor,
    "close_fridge": CloseFridge,
    "laundry": Laundry,
    "trash": Trash,
    "move_fridge": MoveFridge,
    "return_fridge": ReturnFridge,
}
