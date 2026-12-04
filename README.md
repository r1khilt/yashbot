# yashbot

Our roommate Yash is never here. So we're training a Unitree G1 humanoid to do his
chores instead. It wears his face and his Brazil jersey, and it lives in a physics sim built
from an iPhone 3D scan of our actual room.

![hero](media/hero.png)

![tour](media/tour.gif)

## Setup

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"   # must be editable (-e): rooms load assets/ from the repo
.venv/bin/python -m pytest -q        # first run downloads the G1 model (~38 MB, cached in ~/.cache/yashbot)
```

## Meet Yash 2.0

| front | back | face |
|---|---|---|
| ![](media/yash_skin.png) | ![](media/yash_skin_back.png) | ![](media/yash_skin_face.png) |

The number on the back is 0, for the days he's spent in the room.

The skin (`yashbot/skins/yash.py`) is visual only, and a test checks that the physics is
bit-identical with and without it. Use `skin=None` for the stock G1.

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

env = gym.make("YashBot-LightsOff-v0", render_mode="rgb_array")   # options: base_mode="free",
                                                                  # room="units_triple", skin=None
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
info["is_success"]
```

| env id | chore | success when |
|---|---|---|
| `YashBot-LightsOff-v0` | turn off the ceiling light at the wall switch | switch is off |
| `YashBot-CloseDoor-v0` | close the door he left open | door < 5° |
| `YashBot-CloseFridge-v0` | close the mini fridge he left open | fridge door < 5° |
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

## The rooms

### `yash_room` (default): our actual room, from a 3D scan

![views](media/views.png)

An iPhone scan (Quietbit), straightened, centered and cropped by `tools/import_scan.py` into
`assets/yash_room/`. It measures 4.24 × 4.15 m, with a 2.87 m ceiling.
- **What you see is the scan:** the bunk, the loft over the desk, the closets with our actual
  clothes, the desks, chairs and floor clutter. It's visual only.
- **Collision:** about 50 invisible boxes fitted to the scan (red overlay below).
- **Moving parts:** the green door, the mini fridge door, the light switch, the hamper, the blue
  bin, the laundry and the trash bag. These are real bodies; the scanned copies are cut out of
  the mesh at build time.
- **Lights:** flipping the switch really darkens the room.

![proxies](media/yash_room_proxies.png)

![lights](media/lights.png)

The raw scan and the walkthrough video are too big for git, so they're attached to a release:
```sh
gh release download room-data-v1 --repo r1khilt/yashbot --dir refs/room
```

### `units_triple`: the hand-modeled Units 1–3 triple

![units triple](media/units_triple_views.png)

A parametric model of the Berkeley Housing spec room, 4.19 × 4.01 × 2.72 m. Dimensions are in
`yashbot/spec.py`. Use `room="units_triple"`, or `--room units_triple` on any script.

## Layout

```
yashbot/rooms/     one module per room; __init__.py documents the room interface (LAYOUT etc.)
  yash_room.py     scanned room (assets/yash_room/, built by tools/import_scan.py)
  units_triple.py  hand-modeled room; its docstring is the CONTRACT (joint/site/camera names)
yashbot/spec.py    units_triple dimensions + ROOM(y-up) -> MuJoCo(z-up) frame transform
yashbot/skins/     the Yash skin (assets/yash/)
yashbot/robot.py   fetches Unitree G1 + Dex3 hands from MuJoCo Menagerie (pinned commit)
yashbot/scene.py   room + robot + skin + base mode -> MjModel
yashbot/tasks.py   the chores: reset / observe / reward / success
yashbot/env.py     Gymnasium env
yashbot/viz.py     render helpers
scripts/           view.py, render.py, rollout.py
```

## Credits

The Unitree G1 model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(BSD-3-Clause, © Unitree Robotics). It's downloaded at runtime, not vendored.
