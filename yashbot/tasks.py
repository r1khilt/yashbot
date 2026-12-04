"""Chores for YashBotEnv.

A task randomizes its initial state (robot spawn + object/joint states), adds task observations,
and defines dense reward + success. Rewards are returned as a dict of already-weighted
components; the env sums them and reports each as info["reward_<name>"]. Episodes don't end on
success (manipulation-benchmark style); the success bonus is paid every step the chore stays done.
"""
from math import radians

import mujoco
import numpy as np

from .spec import LAYOUT, to_mj

FLOOR_CLEAR = LAYOUT["floor_clear"]
FLOOR_RECT = (FLOOR_CLEAR["x0"], FLOOR_CLEAR["x1"], FLOOR_CLEAR["z0"], FLOOR_CLEAR["z1"])
REACH_W, PROGRESS_W, SUCCESS_W = 1.0, 2.0, 5.0


def room_xy(x, z):
    """ROOM-frame floor point (x, z) -> MuJoCo world xy."""
    return to_mj(x, 0, z)[:2]


def reach_reward(dist):
    return REACH_W * (1 - np.tanh(5 * dist))


class Task:
    camera = "cam_corner"   # default render camera
    max_episode_steps = 500
    extra_obs_dim = 0
    props = ()              # bodies the task moves; reset rejects spawns where they touch anything but the floor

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
        """Stand the robot uniformly in ROOM-frame rect (x0, x1, z0, z1), heading toward world point
        `face` (+/- yaw_noise) or a random heading. Returns the world xy."""
        xy = room_xy(rng.uniform(rect[0], rect[1]), rng.uniform(rect[2], rect[3]))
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
    spawn_rect = None         # ROOM-frame (x0, x1, z0, z1)
    extra_obs_dim = 7

    def reset(self, env, rng):
        self.q0 = rng.uniform(*self.start)
        env.data.joint(self.joint).qpos = self.q0
        mujoco.mj_forward(env.model, env.data)
        self.spawn_robot(env, rng, self.spawn_rect, face=env.data.site(self.site).xpos)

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
    spawn_rect = (0.30, 0.65, 0.30, 0.65)
    camera = "cam_window"
    max_episode_steps = 250


class CloseDoor(_ReturnHinge):
    """Door starts open 60-90 deg; push it closed (< 5 deg). Robot spawns past the free edge, on
    the handle (push) side of the leaf."""
    joint, site = "door_hinge", "door_handle"
    start, done_below = (radians(60), radians(90)), radians(5)
    spawn_rect = (1.15, 1.60, 1.10, 1.60)
    camera = "cam_window"
    max_episode_steps = 400


class CloseFridge(_ReturnHinge):
    """MicroChill door (hinged on its entry side) starts open 60-100 deg; push it closed (< 5 deg).
    Robot spawns on the entry side of the open door, facing the handle on its outer face."""
    joint, site = "fridge_door_hinge", "fridge_handle"
    start, done_below = (radians(60), radians(100)), radians(5)
    spawn_rect = (0.95, 1.35, 1.15, 1.55)
    camera = "cam_window"
    max_episode_steps = 300


class _PutIn(Task):
    """Carry free bodies `props` from the open floor into a container."""
    opening = None            # site at the center of the container's open top
    radius = 0.0              # container footprint (inscribed circle) around the opening
    spacing = 0.35            # min distance between items on the floor
    robot_clearance = 0.5     # min distance from the robot to any item at spawn

    @property
    def extra_obs_dim(self):
        return 10 * len(self.props)

    def reset(self, env, rng):
        m, d = env.model, env.data
        x0, x1, z0, z1 = FLOOR_RECT
        placed = []
        for name in self.props:
            for _ in range(100):
                xy = room_xy(rng.uniform(x0 + 0.15, x1 - 0.15), rng.uniform(z0 + 0.15, z1 - 0.15))
                if all(np.linalg.norm(xy - p) > self.spacing for p in placed):
                    break
            placed.append(xy)
            a = m.jnt_qposadr[m.body(name).jntadr[0]]
            yaw = rng.uniform(-np.pi, np.pi)
            d.qpos[a:a + 2] = xy          # keep the room's resting height and orientation, add a yaw
            mujoco.mju_mulQuat(d.qpos[a + 3:a + 7], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
                               m.qpos0[a + 3:a + 7])
        for _ in range(100):  # robot on the open floor, clear of the items, facing the nearest one
            xy = room_xy(rng.uniform(x0, x1), rng.uniform(z0, z1))
            dists = [np.linalg.norm(xy - p) for p in placed]
            if min(dists) > self.robot_clearance:
                break
        p = placed[int(np.argmin(dists))]
        env.place_robot(xy, np.arctan2(p[1] - xy[1], p[0] - xy[0]) + rng.uniform(-0.35, 0.35))

    def _items(self, env):
        """(k, 3) item centers of mass, (k,) inside-container flags, opening position."""
        pos = np.array([env.data.body(n).xipos for n in self.props])
        o = env.data.site(self.opening).xpos
        inside = (np.linalg.norm(pos[:, :2] - o[:2], axis=1) < self.radius) & (pos[:, 2] < o[2])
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
    opening, radius = "hamper_opening", LAYOUT["hamper"]["r"]
    camera = "cam_door"
    max_episode_steps = 1500


class Trash(_PutIn):
    """Trash bag on the floor; put it in the trash bin."""
    props = ("trash_bag",)
    opening, radius = "trash_bin_opening", LAYOUT["trash_bin"]["r"]
    max_episode_steps = 750


TASKS = {
    "lights_off": LightsOff,
    "close_door": CloseDoor,
    "close_fridge": CloseFridge,
    "laundry": Laundry,
    "trash": Trash,
}
