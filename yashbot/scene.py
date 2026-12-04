"""Compose the room + Unitree G1 into one MuJoCo model."""
import mujoco
import numpy as np

from . import room
from .robot import ensure_g1
from .spec import LAYOUT, to_mj

PELVIS_Z = 0.793  # menagerie 'stand' keyframe height
BASE_MODES = ("holonomic", "free")


def build_spec(robot: bool = True, base_mode: str = "holonomic") -> mujoco.MjSpec:
    """Room (+ G1 standing at robot_spawn).

    base_mode:
      holonomic  pelvis welded to mocap body `base_mocap`; move the robot by moving the mocap
                 (manipulation without needing a walking policy)
      free       full floating base; the policy has to balance/walk itself
    """
    assert base_mode in BASE_MODES, base_mode
    spec = mujoco.MjSpec.from_file(str(ensure_g1())) if robot else mujoco.MjSpec()
    spec.modelname = "yashbot_unit_triple"
    room.build_room(spec)

    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.quality.shadowsize = 4096

    if robot:
        rs = LAYOUT["robot_spawn"]
        spawn = to_mj(rs["x"], PELVIS_Z, rs["z"])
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


def build_model(robot: bool = True, base_mode: str = "holonomic") -> mujoco.MjModel:
    return build_spec(robot, base_mode).compile()
