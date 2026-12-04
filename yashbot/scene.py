"""Compose a room + Unitree G1 into one MuJoCo model."""
import mujoco
import numpy as np

from . import rooms, skins
from .robot import ensure_g1

PELVIS_Z = 0.793  # menagerie 'stand' keyframe height
BASE_MODES = ("holonomic", "free")


def build_spec(robot: bool = True, base_mode: str = "holonomic", room: str = rooms.DEFAULT_ROOM,
               skin: str | None = "yash") -> mujoco.MjSpec:
    """Room (+ G1 standing at the room's LAYOUT["robot_spawn"]).

    room: a name from yashbot.rooms.ROOMS
    skin: a name from yashbot.skins.SKINS, or None for the stock G1 (visual only; physics identical)
    base_mode:
      holonomic  pelvis welded to mocap body `base_mocap`; move the robot by moving the mocap
                 (manipulation without needing a walking policy)
      free       full floating base; the policy has to balance/walk itself
    """
    assert base_mode in BASE_MODES, base_mode
    rm = rooms.get(room)
    spec = mujoco.MjSpec.from_file(str(ensure_g1())) if robot else mujoco.MjSpec()
    spec.modelname = "yashbot_" + rm.__name__.rpartition(".")[2]
    rm.build_room(spec)
    if robot:
        skins.apply(spec, skin)

    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.quality.shadowsize = 4096

    if robot:
        spawn = np.array([*rm.LAYOUT["robot_spawn"], PELVIS_Z])
        spec.body("pelvis").pos = spawn
        key = spec.key("stand")
        q = np.array(key.qpos)
        q[:3] = spawn
        key.qpos = q
        if base_mode == "holonomic":
            spec.worldbody.add_body(name="base_mocap", mocap=True, pos=spawn)
            spec.add_equality(name="base_weld", type=mujoco.mjtEq.mjEQ_WELD,
                              objtype=mujoco.mjtObj.mjOBJ_BODY, name1="base_mocap", name2="pelvis",
                              # stiff: pelvis tracks the mocap within ~3 mm (default lags ~15 cm)
                              solref=[0.005, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    return spec


def build_model(robot: bool = True, base_mode: str = "holonomic", room: str = rooms.DEFAULT_ROOM,
                skin: str | None = "yash") -> mujoco.MjModel:
    return build_spec(robot, base_mode, room, skin).compile()
