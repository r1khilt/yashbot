"""YashBot: a Unitree G1 doing chores in a MuJoCo model of our dorm room.

Importing the package registers one gym id per task (holonomic base, default room):
  YashBot-LightsOff-v0, YashBot-CloseDoor-v0, YashBot-CloseFridge-v0, YashBot-Laundry-v0,
  YashBot-Trash-v0, YashBot-MoveFridge-v0, YashBot-ReturnFridge-v0 (the last two need a room with
  LAYOUT["fridge_yash_spot"]; MoveFridge turns grip_assist on)
e.g. gymnasium.make("YashBot-CloseDoor-v0", base_mode="free", render_mode="rgb_array"), or
gymnasium.make("YashBot-CloseDoor-v0", room="units_triple") for another room (yashbot.rooms.ROOMS).
"""
import gymnasium

from .tasks import TASKS

for _task in TASKS:
    _id = "YashBot-" + "".join(w.capitalize() for w in _task.split("_")) + "-v0"
    if _id not in gymnasium.registry:
        gymnasium.register(id=_id, entry_point="yashbot.env:YashBotEnv", kwargs={"task": _task})


def __getattr__(name):  # lazy, so `import yashbot.rooms` etc. doesn't build/import the env
    if name == "YashBotEnv":
        from .env import YashBotEnv
        return YashBotEnv
    raise AttributeError(name)


__all__ = ["YashBotEnv", "TASKS"]
