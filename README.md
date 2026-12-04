# yashbot

Our roommate Yash is never here. So we're training a Unitree G1 humanoid to do his
chores instead, in a physics sim of our actual Units 1–3 triple.

![hero](media/hero.png)

![tour](media/tour.gif)

## Setup

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q        # first run downloads the G1 model (~38 MB, cached in ~/.cache/yashbot)
```

## Look at it

```sh
.venv/bin/mjpython scripts/view.py                          # interactive viewer (macOS needs mjpython)
.venv/bin/mjpython scripts/view.py --task laundry --policy random
.venv/bin/python scripts/render.py                          # regenerate everything in media/
.venv/bin/python scripts/rollout.py --task close_door --episodes 3 --video out/door.mp4
```

## Train on it

```python
import gymnasium as gym
import yashbot  # registers the envs

env = gym.make("YashBot-LightsOff-v0", render_mode="rgb_array")   # or base_mode="free"
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
info["is_success"]
```

| env id | chore | success when |
|---|---|---|
| `YashBot-LightsOff-v0` | turn off the ceiling light at the wall switch | switch is off |
| `YashBot-CloseDoor-v0` | close the door he left open | door < 5° |
| `YashBot-CloseFridge-v0` | close the MicroChill he left open | fridge door < 5° |
| `YashBot-Laundry-v0` | 3 pieces of laundry off the floor and into the hamper | all 3 in the hamper |
| `YashBot-Trash-v0` | trash bag off the floor and into the bin | bag in the bin |

Control runs at 50 Hz and actions are in [-1, 1]. Joint actions are position targets: 0 is the
stand pose and ±1 is the joint limit. Rewards are dense (reach + progress) plus a success bonus
every step the chore stays done. `info` has `is_success` and every reward term.

**Base modes**
- `holonomic` (default, 36-dim action): the pelvis is welded to a mocap "hover base". The action
  is `[vx, vy, yaw_rate, crouch, lean]` followed by 31 joint targets: waist (3), arms (7 + 7) and
  Dex3 hands (7 + 7). The legs follow a closed-form IK, so the feet stay planted when it crouches.
  Use this to learn the chores without first solving walking.
- `free` (43-dim action): full floating base with all 43 actuators, and the episode ends when the
  robot falls. This is the real-robot setting.

Holonomic mode can still reach the floor (crouch + lean + reach, scripted in `tests/`):

![crouch](media/crouch_reach.png)

Observations: base pose and velocity, joint positions and velocities, both palm positions in
the base frame, and task features (target minus palm, door/switch state, object minus
container). The exact layout is documented at the top of `yashbot/env.py`.

## The room

![views](media/views.png)

This is the Units 1–3 standard triple, 4.19 × 4.01 × 2.72 m (13′9″ × 13′2″). The dimensions
come from the Berkeley Housing room sheet and render; the measured spec lives in
`yashbot/spec.py`, ported from our Three.js reconstruction. What's in it:
- the bunk, the loft over two desks, the window desk, and three task chairs
- the two-bay closet run with dressers, and the bunk-foot dresser
- the MicroChill with a microwave on top
- the radiator, curtains, ribbed ceiling and corkboard
- a door, fridge door and light switch that actually move, and the ceiling light really
  turns off

![lights](media/lights.png)

## Layout

```
yashbot/spec.py    room dimensions + ROOM(y-up) -> MuJoCo(z-up) frame transform
yashbot/room.py    builds the room into an MjSpec; its docstring is the CONTRACT
                   (named joints/sites/cameras the tasks rely on)
yashbot/robot.py   fetches Unitree G1 + Dex3 hands from MuJoCo Menagerie (pinned commit)
yashbot/scene.py   room + robot + base mode -> MjModel
yashbot/tasks.py   the chores: reset / observe / reward / success
yashbot/env.py     Gymnasium env
yashbot/viz.py     render helpers
scripts/           view.py, render.py, rollout.py
```

## Credits

The Unitree G1 model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(BSD-3-Clause, © Unitree Robotics). It's downloaded at runtime, not vendored.
