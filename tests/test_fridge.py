"""The fridge as a free body, the move_fridge / return_fridge chores, the grip assist and the scripted move."""
import importlib.util
import time
from math import radians
from pathlib import Path

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from yashbot import TASKS, YashBotEnv, rooms

SLIDE = ("move_fridge", "return_fridge")


def runs(task, room):
    """Can `room` run `task` (its LAYOUT has every key the task needs)?"""
    return all(k in rooms.get(room).LAYOUT for k in TASKS[task]().layout_keys)


def _fridge_contacts(env):
    m, d = env.model, env.data
    fam = {m.body("fridge").id, m.body("fridge_door").id}
    return [(c.geom1, c.geom2) for c in d.contact[:d.ncon]
            if m.geom_bodyid[c.geom1] in fam or m.geom_bodyid[c.geom2] in fam]


def _set_pose(env, x, y, yaw, tilt=0.0):
    """Teleport the fridge (resting height) to front heading `yaw`, tipped back by `tilt` about its side axis."""
    m, d = env.model, env.data
    a = m.jnt_qposadr[m.body("fridge").jntadr[0]]
    home_yaw = env.room.LAYOUT["fridge_home"][2]
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, [np.cos((yaw - home_yaw) / 2), 0, 0, np.sin((yaw - home_yaw) / 2)], m.qpos0[a + 3:a + 7])
    side = [-np.sin(yaw), np.cos(yaw), 0.0]
    tip = np.r_[np.cos(tilt / 2), np.sin(tilt / 2) * np.array(side)]
    mujoco.mju_mulQuat(d.qpos[a + 3:a + 7], tip, q)
    d.qpos[a:a + 3] = [x, y, m.qpos0[a + 2] + (0.3 * np.sin(tilt) if tilt else 0.0)]
    d.qvel[m.jnt_dofadr[m.body("fridge").jntadr[0]]:][:6] = 0
    mujoco.mj_forward(m, d)


def _hold(env, n):
    for _ in range(n):
        _, _, term, _, info = env.step(np.zeros(env.action_space.shape))
    return term, info


def test_fridge_is_a_heavy_free_body(room):
    env = YashBotEnv("close_fridge", room=room)
    m, d = env.model, env.data
    env.reset(seed=0)
    fridge = m.body("fridge")
    assert m.jnt_type[fridge.jntadr[0]] == mujoco.mjtJoint.mjJNT_FREE and m.joint("fridge_free").bodyid[0] == fridge.id
    assert m.body_parentid[m.joint("fridge_door_hinge").bodyid] == fridge.id      # the door still hangs on it
    assert 30 < fridge.mass[0] < 32 and fridge.ipos[2] < 0.6                       # fridge + microwave, mass low
    x, y, yaw = env.room.LAYOUT["fridge_home"]
    assert np.allclose(m.body_pos[fridge.id][:2], (x, y)) and np.allclose(d.site("fridge_home").xpos, (x, y, 0))
    front = d.site("fridge_front").xpos[:2] - d.xpos[fridge.id][:2]
    assert abs(np.arctan2(front[1], front[0]) - yaw) < 1e-6                         # yaw = the front's heading
    for k in ("fl", "fr", "lf", "lb", "rf", "rb"):
        d.site(f"fridge_grip_{k}")


def test_fridge_rests_still_in_its_nook(room):
    """5 s with the robot standing by: under 1 mm of motion, touching nothing but the floor."""
    env = YashBotEnv("laundry", room=room)
    m, d = env.model, env.data
    env.reset(seed=0)
    f = m.body("fridge").id
    p0 = d.xpos[f].copy()
    worst = 0.0
    for _ in range(250):
        env.step(np.zeros(env.action_space.shape))
        worst = max(worst, np.linalg.norm(d.xpos[f] - p0))
        assert all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for pair in _fridge_contacts(env) for g in pair
                   if m.geom_bodyid[g] not in (f, m.body("fridge_door").id))
    assert worst < 0.001, worst


def test_pushing_the_fridge_door_shut_barely_moves_the_fridge(room):
    """Push the open door shut with 40 N at its handle (it slams at ~6 m/s) and keep pushing: the wall backs
    the fridge."""
    env = YashBotEnv("close_fridge", room=room)
    m, d = env.model, env.data
    env.reset(seed=0)
    env.place_robot(env.room.LAYOUT["robot_spawn"], 0.0)   # out of the way
    mujoco.mj_forward(m, d)
    f, door = m.body("fridge").id, m.body("fridge_door").id
    hinge = m.joint("fridge_door_hinge")
    p0 = d.xpos[f].copy()
    jac = np.zeros((3, m.nv))
    for _ in range(150):
        mujoco.mj_jacSite(m, d, jac, None, m.site("fridge_handle").id)
        push = -jac[:, hinge.dofadr[0]]                    # the handle's closing direction
        d.qfrc_applied[:] = 0
        mujoco.mj_applyFT(m, d, 40 * push / np.linalg.norm(push), np.zeros(3), d.site("fridge_handle").xpos,
                          door, d.qfrc_applied)
        env.step(np.zeros(env.action_space.shape))
    assert d.joint("fridge_door_hinge").qpos[0] < radians(5)
    assert np.linalg.norm(d.xpos[f, :2] - p0[:2]) < 0.01


def test_robot_driving_into_the_fridge_stays_out_of_the_wall(room):
    """The fridge left the static occupancy grid; walls and furniture are still in it."""
    env = YashBotEnv("laundry", room=room)
    m, d = env.model, env.data
    env.reset(seed=0)
    x, y, yaw = env.room.LAYOUT["fridge_home"]
    n = np.array([np.cos(yaw), np.sin(yaw)])
    start = next(np.array([x, y]) + t * n for t in np.arange(0.5, 2.0, 0.05) if env.base_is_free(np.array([x, y]) + t * n))
    env.place_robot(start, yaw + np.pi)
    mujoco.mj_forward(m, d)
    a = np.zeros(env.action_space.shape)
    a[0] = 1.0
    for _ in range(150):
        env.step(a)
        assert env.base_is_free(d.mocap_pos[0, :2])
    assert np.isfinite(d.qpos).all()                  # nothing blew up
    assert (d.qpos[:2] - [x, y]) @ n > 0.25           # the pelvis never got into the nook


def test_slide_tasks_skip_rooms_without_the_spot():
    assert not runs("move_fridge", "units_triple")
    with pytest.raises(ValueError, match="fridge_yash_spot"):
        YashBotEnv("move_fridge", room="units_triple")


def test_grip_assist_defaults():
    assert YashBotEnv("move_fridge").grip_assist and not YashBotEnv("return_fridge").grip_assist
    assert not YashBotEnv("close_fridge").grip_assist
    assert not YashBotEnv("move_fridge", grip_assist=False).grips.any()
    with pytest.raises(ValueError):
        YashBotEnv("lights_off", grip_assist=True)


def test_check_env_move_fridge():
    check_env(YashBotEnv("move_fridge"), skip_render_check=True)


@pytest.mark.parametrize("task", SLIDE)
def test_slide_success(task, room):
    if not runs(task, room):
        pytest.skip(f"{room} has no {task}")
    env = YashBotEnv(task, room=room)
    _, info = env.reset(seed=0)
    assert not info["is_success"]
    env.place_robot(env.room.LAYOUT["robot_spawn"], 0.0)   # out of the way
    goal = env.room.LAYOUT[env.task.goal]
    _set_pose(env, *goal)
    term, info = _hold(env, 1)
    assert not info["is_success"] and not term          # it has to stay there 0.5 s
    term, info = _hold(env, 30)
    assert info["is_success"] and info["reward_success"] > 0 and not term
    gx, gy, gyaw = goal
    for pose in ((gx + 0.12 * np.cos(gyaw), gy + 0.12 * np.sin(gyaw), gyaw), (gx, gy, gyaw + radians(20))):
        _set_pose(env, *pose)
        assert not _hold(env, 1)[1]["is_success"]


@pytest.mark.parametrize("task", SLIDE)
def test_tipping_the_fridge_ends_the_episode(task):
    env = YashBotEnv(task)
    env.reset(seed=0)
    env.place_robot(env.room.LAYOUT["robot_spawn"], 0.0)
    _set_pose(env, *env.room.LAYOUT[env.task.start], tilt=radians(25))
    term, info = _hold(env, 1)
    assert term and info["reward_tip"] < 0


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "move_fridge.py"
    spec = importlib.util.spec_from_file_location("move_fridge_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scripted_move_fridge():
    """The hand-coded closet -> loft-foot move succeeds (and stays done) in the default room."""
    t = time.perf_counter()
    ok, steps, ever, pose, env = _script().run_seed("move_fridge", rooms.DEFAULT_ROOM, 0)
    assert ok, pose
    assert time.perf_counter() - t < 20
