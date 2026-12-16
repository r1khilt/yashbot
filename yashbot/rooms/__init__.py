"""The rooms the G1 can do chores in. Pass a name as `room=` to build_spec/build_model, YashBotEnv,
gymnasium.make(...) and viz.render, or `--room` to the scripts.

A room is a module `yashbot.rooms.<name>` that exposes:
  build_room(spec)          add the room to an MjSpec's worldbody
  sync_lights(model, data)  make the lights follow the light_switch joint
  the CONTRACT names        joints, sites, bodies, lights and cameras the tasks rely on (listed in
                            the docstring of units_triple.py); the ceiling goes in geom group 1, the
                            floor is a plane, and the occupancy grid for the holonomic base is built
                            from the static colliding geoms, so furniture needs collision geoms
  LAYOUT                    dict, MuJoCo world coordinates (m), rects are (x0, x1, y0, y1):
    bounds        interior wall planes
    floor_clear   open carpet where laundry/trash (and the robot, for those tasks) are randomized
    robot_spawn   default pelvis (x, y)
    spawn         dict(lights_off=rect, close_door=rect, close_fridge=rect[, move_fridge=rect,
                  return_fridge=rect]): pelvis spawn rects
    fridge_home   (x, y, yaw): the fridge's at-rest pose in its nook (also floor site fridge_home). x, y
                  is the free body `fridge`'s origin (on the floor, mid-footprint), yaw the heading of
                  its front (door) face
    fridge_yash_spot  optional, same convention: where Yash moves the fridge every day (the foot of his
                  loft; also floor site fridge_yash_spot). move_fridge / return_fridge need it: a
                  room without it can't run them
    hamper_r, trash_bin_r   container opening radius around {hamper,trash_bin}_opening (success)
    task_camera   dict(task name -> camera name), the env's default render camera
    hero          (eye_xyz, target_xyz): README wide shot
    tour          dict(center=(x, y, z), radius=, height=[, start=, sweep=]): dollhouse orbit
                  (viz.orbit_cameras; start/sweep in degrees, default a full 360 from +x)
"""
import importlib

ROOMS = ("yash_room", "yash_room_hd", "yash_room_scan", "units_triple")
DEFAULT_ROOM = "yash_room"


def get(name: str = DEFAULT_ROOM):
    """The room module yashbot.rooms.<name>, imported on first use."""
    if name not in ROOMS:
        raise ValueError(f"unknown room {name!r}; choose from {ROOMS}")
    return importlib.import_module(f"{__name__}.{name}")
