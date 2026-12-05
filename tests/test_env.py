import gymnasium
import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import yashbot  # noqa: F401  (registers the gym ids)
from yashbot import TASKS, YashBotEnv, rooms
from yashbot.env import MAX_PITCH
from yashbot.robot import WAIST, arm

MODES = ("holonomic", "free")


def _center(rect):
    x0, x1, y0, y1 = rect
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2])


def _runs(task, room):
    """Skip the test if `room` can't run `task` (its LAYOUT lacks a key the task needs)."""
    missing = [k for k in TASKS[task]().layout_keys if k not in rooms.get(room).LAYOUT]
    if missing:
        pytest.skip(f"{room} has no {missing} for {task}")


def test_layout(room):
    """LAYOUT has everything the env, tasks and render.py read, and it fits the room."""
    env = YashBotEnv("laundry", room=room)
    lay = env.room.LAYOUT
    x0, x1, y0, y1 = lay["bounds"]
    for rect in (lay["floor_clear"], *lay["spawn"].values()):
        assert x0 <= rect[0] < rect[1] <= x1 and y0 <= rect[2] < rect[3] <= y1, rect
    assert env.base_is_free(lay["robot_spawn"])
    assert lay["hamper_r"] > 0 and lay["trash_bin_r"] > 0
    for key in ("fridge_home", "fridge_yash_spot"):
        if key in lay:
            assert len(lay[key]) == 3 and x0 < lay[key][0] < x1 and y0 < lay[key][1] < y1
    for task in TASKS:
        if all(k in lay for k in TASKS[task]().layout_keys):
            env.model.camera(lay["task_camera"][task])  # KeyError if missing
    assert all(len(p) == 3 for p in lay["hero"])
    assert {"center", "radius", "height"} <= set(lay["tour"])


def test_check_env(room):
    check_env(YashBotEnv("close_door", room=room), skip_render_check=True)


def test_gym_make(room):
    env = gymnasium.make("YashBot-LightsOff-v0", base_mode="free", room=room)
    assert env.unwrapped.room is rooms.get(room)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)


def test_gym_ids_default_to_default_room():
    assert gymnasium.make("YashBot-Trash-v0").unwrapped.room is rooms.get(rooms.DEFAULT_ROOM)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("task", list(TASKS))
def test_reset_and_random_steps(task, mode, room):
    _runs(task, room)
    env = YashBotEnv(task, mode, room=room)
    env.action_space.seed(0)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert env.bad_contacts() == 0
    assert info["is_success"] is False
    for _ in range(50):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == env.observation_space.shape and np.isfinite(obs).all()
        assert np.isfinite(r)
        assert "is_success" in info and any(k.startswith("reward_") for k in info)
        if term or trunc:
            obs, info = env.reset()


def _hold(env, n=25):
    for _ in range(n):
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    return info


def _hold_action(env, a, n):
    for _ in range(n):
        env.step(a)


def _put(env, body, pos):
    m, d = env.model, env.data
    a = m.jnt_qposadr[m.body(body).jntadr[0]]
    d.qpos[a:a + 3] = pos
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    d.qvel[m.jnt_dofadr[m.body(body).jntadr[0]]:][:6] = 0


@pytest.mark.parametrize("task, joint, value", [
    ("lights_off", "light_switch", -0.3),
    ("close_door", "door_hinge", 0.0),
    ("close_fridge", "fridge_door_hinge", 0.0),
])
def test_success_hinge(task, joint, value, room):
    env = YashBotEnv(task, room=room)
    _, info = env.reset(seed=0)
    assert not info["is_success"]
    env.data.joint(joint).qpos = value
    mujoco.mj_forward(env.model, env.data)
    info = _hold(env, 1)
    assert info["is_success"] and info["reward_success"] > 0
    if task == "lights_off":
        assert not env.model.light("ceiling_light").active


@pytest.mark.parametrize("task", ["laundry", "trash"])
def test_success_container(task, room):
    env = YashBotEnv(task, room=room)
    env.reset(seed=0)
    opening = {"laundry": "hamper_opening", "trash": "trash_bin_opening"}[task]
    o = env.data.site(opening).xpos.copy()
    assert not _hold(env, 1)["is_success"]
    for i, body in enumerate(env.task.props):  # stack them inside, below the rim
        _put(env, body, [o[0], o[1], o[2] - 0.3 + 0.08 * i])
    mujoco.mj_forward(env.model, env.data)
    assert _hold(env, 50)["is_success"]
    _put(env, env.task.props[0], [*_center(env.room.LAYOUT["floor_clear"]), 0.2])  # one item out again -> not done
    mujoco.mj_forward(env.model, env.data)
    assert not _hold(env, 1)["is_success"]


def test_holonomic_base_moves_and_stays_in_room(room):
    env = YashBotEnv("laundry", room=room)
    env.reset(seed=0)
    p0 = env.data.qpos[:2].copy()
    a = np.zeros(env.action_space.shape)
    a[0] = 1.0  # forward at full speed for 0.5 s -> ~0.25 m
    _hold_action(env, a, 25)
    assert np.linalg.norm(env.data.qpos[:2] - p0) > 0.15

    # drive hard in many directions for a long time; the base must stay on the open floor
    x0, x1, y0, y1 = env.room.LAYOUT["bounds"]
    rng = np.random.default_rng(0)
    for _ in range(8):
        a[:3] = rng.uniform(-1, 1, 3)
        a[0] = np.sign(a[0])
        for _ in range(150):
            env.step(a)
            x, y = env.data.qpos[:2]
            assert x0 + 0.15 < x < x1 - 0.15 and y0 + 0.15 < y < y1 - 0.15
            assert env.base_is_free(env.data.mocap_pos[0, :2])


def test_holonomic_cannot_leave_through_doorway(room):
    env = YashBotEnv("close_door", room=room)
    env.reset(seed=0)
    m, d = env.model, env.data
    door = m.jnt_bodyid[m.joint("door_hinge").id]
    m.geom_contype[m.geom_bodyid == door] = 0  # make the door leaf non-colliding: only the clamp can stop us
    m.geom_conaffinity[m.geom_bodyid == door] = 0
    # the closed leaf fills the doorway; its nearest wall is the one the doorway is in
    d.joint("door_hinge").qpos = 0.0
    mujoco.mj_forward(m, d)
    leaf = env._geom_world_aabb()[m.geom_bodyid == door]
    c = (leaf[:, 0, :2].min(0) + leaf[:, 1, :2].max(0)) / 2
    bounds = env.room.LAYOUT["bounds"]

    def inside(p):  # distance from p to each wall plane, inward
        return np.array([p[0] - bounds[0], bounds[1] - p[0], p[1] - bounds[2], bounds[3] - p[1]])

    k = int(np.argmin(np.abs(inside(c))))
    out = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]][k])
    start = c - 0.6 * out
    assert env.base_is_free(start)
    env.place_robot(start, np.arctan2(out[1], out[0]))  # 0.6 m in front of the doorway, facing out
    mujoco.mj_forward(m, d)
    a = np.zeros(env.action_space.shape)
    a[0] = 1.0
    _hold_action(env, a, 200)
    assert inside(d.qpos[:2])[k] > 0.15


@pytest.mark.parametrize("mode", MODES)
def test_zero_action_stands(mode, room):
    env = YashBotEnv("laundry", mode, room=room)
    env.reset(seed=0)
    z0 = env.data.qpos[2]
    for _ in range(100):  # 2 s
        obs, _, term, _, _ = env.step(np.zeros(env.action_space.shape))
        assert not term
    assert abs(env.data.qpos[2] - z0) < 0.02
    assert obs[7] < -0.99  # gravity along the base's -z: still upright


@pytest.mark.parametrize("task", list(TASKS))
def test_doing_nothing_does_not_succeed(task, room):
    _runs(task, room)
    env = YashBotEnv(task, room=room)
    env.reset(seed=0)
    info = _hold(env, 100)  # 2 s of zero action
    assert not info["is_success"]


def test_leg_ik_keeps_feet_flat_over_crouch_range(room):
    env = YashBotEnv("laundry", room=room)
    m, d = env.model, env.data
    env.reset(seed=0)
    ankle0 = d.body("left_ankle_pitch_link").xpos - d.qpos[:3]
    base = d.qpos.copy()
    legs = [m.joint(f"{s}_{j}_joint").id for s in ("left", "right") for j in ("hip_pitch", "knee", "ankle_pitch")]
    for pitch in np.linspace(0, MAX_PITCH, 5):
        lo, hi = env.drop_range(pitch)
        for drop in np.linspace(lo, hi, 4):
            d.qpos[:] = base
            d.qpos[2] -= drop
            mujoco.mju_mulQuat(d.qpos[3:7], base[3:7], [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
            q = np.tile(env.leg_ik(drop, pitch), 2)
            d.qpos[m.jnt_qposadr[legs]] = q
            mujoco.mj_kinematics(m, d)
            assert np.all(q >= m.jnt_range[legs, 0]) and np.all(q <= m.jnt_range[legs, 1])
            assert np.allclose(d.body("left_ankle_pitch_link").xpos - base[:3], ankle0, atol=2e-3)
            assert d.body("left_ankle_roll_link").xmat[8] > 0.999  # sole flat


def _palm_down_ik(env, target, forward):
    """Waist yaw/pitch + left-arm joint targets that put the left palm at `target`, fingers pointing
    along `forward`, palm facing down (damped least squares on a scratch copy of the state)."""
    m = env.model
    d = mujoco.MjData(m)
    d.qpos[:] = env.data.qpos
    names = [WAIST[0], WAIST[2]] + arm("left")
    jid = [m.joint(n).id for n in names]
    adr, dof = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    hand = m.body("left_wrist_yaw_link").id
    palm = m.site("left_palm").id
    jacs = [np.zeros((3, m.nv)) for _ in range(3)]
    for _ in range(300):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        R = d.xmat[hand].reshape(3, 3)
        tips, back = d.xpos[hand] + R @ [0.20, -0.03, 0], d.xpos[hand] + R @ [0.10, 0.02, 0]
        mujoco.mj_jacSite(m, d, jacs[0], None, palm)
        mujoco.mj_jac(m, d, jacs[1], None, tips, hand)
        mujoco.mj_jac(m, d, jacs[2], None, back, hand)
        J = np.vstack([jacs[0][:, dof], jacs[1][:, dof], 0.5 * jacs[2][:, dof]])
        err = np.concatenate([target - d.site_xpos[palm], target + 0.1 * forward - tips,
                              0.5 * (target + [0, 0, 0.05] - back)])
        d.qpos[adr] = np.clip(d.qpos[adr] + 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(9), err),
                              *m.jnt_range[jid].T)
    return d.qpos[m.jnt_qposadr[[m.joint(n).id for n in WAIST + arm("left")]]].copy()


def scripted_floor_reach(room=rooms.DEFAULT_ROOM):
    """Stand in the open, raise the left arm, crouch + lean fully, then lower the left palm onto a
    laundry item 0.40 m ahead of the feet. Returns (env, worst floor penetration, worst leg error)."""
    env = YashBotEnv("laundry", room=room)
    m, d = env.model, env.data
    env.reset(seed=0)
    env.place_robot(_center(env.room.LAYOUT["floor_clear"]), 0.0)  # middle of floor_clear, facing +x
    o = d.site("hamper_opening").xpos
    for i, body in enumerate(env.task.props):
        pos = d.qpos[:3] + [0.40, 0.15, 0] if i == 0 else o - [0, 0, 0.3 - 0.08 * i]  # others out of the way
        pos[2] = m.qpos0[m.jnt_qposadr[m.body(body).jntadr[0]] + 2] if i == 0 else pos[2]
        _put(env, body, pos)
    mujoco.mj_forward(m, d)
    legs = m.jnt_qposadr[[m.joint(f"{s}_{j}_joint").id for s in ("left", "right")
                          for j in ("hip_pitch", "knee", "ankle_pitch")]]
    stand, up, down = env._stand[:10], env._up[:10], env._down[:10]  # waist + left arm

    def to_action(q):
        return np.where(q >= stand, (q - stand) / np.maximum(up, 1e-9), (q - stand) / np.maximum(down, 1e-9))

    a = np.zeros(env.action_space.shape)
    worst = {"floor": 0.0, "leg": 0.0}

    def run(n=1):
        for _ in range(n):
            env.step(a)
            worst["leg"] = max(worst["leg"], np.abs(d.qpos[legs] - np.tile(env.leg_ik(env._drop, env._pitch), 2)).max())
            for c in d.contact[:d.ncon]:
                if env._robot_geom[c.geom1] != env._robot_geom[c.geom2] and (env._floor_geom[c.geom1] or env._floor_geom[c.geom2]):
                    worst["floor"] = min(worst["floor"], c.dist)

    raised = stand.copy()
    raised[3] = -1.2  # left shoulder pitch: arm forward, so the crouch doesn't trap it behind the knee
    for k in range(25):
        a[5:15] = to_action(raised) * (k + 1) / 25
        run()
    a[3], a[4] = -1.0, 1.0  # crouch + lean all the way
    run(50)
    item = d.body("laundry_0").xipos.copy()
    above = _palm_down_ik(env, item + [0, 0, 0.15], np.array([1.0, 0, 0]))
    onto = _palm_down_ik(env, item + [0, 0, 0.035], np.array([1.0, 0, 0]))
    for start, end in ((to_action(raised), to_action(above)), (to_action(above), to_action(onto))):
        for k in range(40):
            a[5:15] = start + (end - start) * (k + 1) / 40
            run()
    run(20)
    return env, worst["floor"], worst["leg"]


def test_crouch_and_lean_reach_laundry_on_floor(room):
    env, floor_pen, leg_err = scripted_floor_reach(room)
    m, d = env.model, env.data
    assert env._pitch == pytest.approx(MAX_PITCH) and env._drop == pytest.approx(env.drop_range(MAX_PITCH)[1])
    g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("laundry_0").id and m.geom_contype[g])
    local = (d.site("left_palm").xpos - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
    to_item = np.linalg.norm(local - np.clip(local, -m.geom_size[g], m.geom_size[g]))  # palm to item box
    assert to_item < 0.05, to_item
    assert d.site("left_palm").xpos[2] < 0.08
    assert floor_pen > -0.01, floor_pen  # nothing sinks into the floor
    assert leg_err < 0.1, leg_err        # legs track the crouch IK
