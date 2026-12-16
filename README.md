# yashbot

Our roommate Yash is never here. So we're training a Unitree G1 humanoid to do his
chores instead. It wears his face and his Brazil jersey, and it lives in a physics sim built
from our actual room: measured with an iPhone 3D scan, and textured with photos from a walkthrough
video.

[Explore the measured HD room](docs/dorm_hd.md) with an interactive Three.js walkthrough, an
[8K still](media/dorm_hd_8k.jpg) and a [scripted light-switch demo](media/dorm_hd/press_shelf.mp4).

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
.venv/bin/python scripts/render.py                          # regenerate media/ (add --room <name> for other rooms)
.venv/bin/python scripts/render_extras.py                   # collision-overlay + moving-parts images
.venv/bin/python scripts/rollout.py --task close_door --episodes 3 --video out/door.mp4
.venv/bin/python scripts/move_fridge.py                     # scripted: Yash's daily fridge move (+ media/fridge.*)
```

## Train on it

```python
import gymnasium as gym
import yashbot  # registers the envs

env = gym.make("YashBot-LightsOff-v0", render_mode="rgb_array")   # options: base_mode="free",
                                                                  # room="yash_room_hd" | "yash_room_scan" | "units_triple",
                                                                  # skin=None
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
| `YashBot-MoveFridge-v0` | **Yash's daily ritual**: drag the mini fridge out of the closet to the foot of his loft (don't ask why) | within 8 cm / 10° of his spot |
| `YashBot-ReturnFridge-v0` | put it back in the closet nook | within 4 cm / 5° of home |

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

**The fridge chores.** The fridge (31 kg with the microwave) is a real sliding body, sitting on
furniture sliders (friction 0.25). It's wedged into its nook, so the only way out is pulling it
from the front. The G1's finger motors are far too weak for that, so `move_fridge` turns on a
**grip assist** by default: a closed hand within 3 cm of one of the fridge's handholds locks onto
it until the hand opens. This is a sim shortcut, not real physics. A scripted demo moves it 10/10
times (`scripts/move_fridge.py`):

![fridge](media/fridge.gif)

Both fridge chores are skipped in `units_triple`, where the fridge already sits at the loft.

Holonomic mode can still reach the floor (crouch + lean + reach, scripted in `tests/`):

![crouch](media/crouch_reach.png)

Observations: base pose and velocity, joint positions and velocities, both palm positions in
the base frame, and task features (target minus palm, door/switch state, object minus
container). The exact layout is documented at the top of `yashbot/env.py`.

## The rooms

### `yash_room_hd` with the centered entry and rebuilt furniture

[![HD room from the doorway](media/dorm_hd/interior.jpg)](docs/dorm_hd.md)

Use `room="yash_room_hd"` with any of the seven chores. The door opens clockwise to the
right. The working light switch and outlet sit flush against the back of the left shelf.
[See the cameras, object motion, measurements and rendering commands.](docs/dorm_hd.md)

### `yash_room` (default): our actual room, rebuilt clean

![views](media/views.png)

Clean geometry for every piece of our room, each at the size and position the iPhone scan
measured (4.24 × 4.15 m, 2.87 m ceiling), with photo textures taken from our walkthrough video:
- **Furniture:** the bunk and loft (with ladders), the loft desk, the window desk, the dressers,
  both closet runs, the open shelving and the green door in its alcove.
- **Our stuff, from the video:** the clothes in both closets, the shelf contents, the bedding, the
  dual monitors and laptop, the Artemis poster, the Cal and Berkeley Engineering pennants, the
  fridge, the microwave and the carpet.
- **Moving parts:** the door, fridge door and light switch move, and the chairs roll. The hamper,
  blue bin, laundry and trash bag are real bodies.
- **Lights:** flipping the switch really darkens the room.

![lights](media/lights.png)

![collision](media/yash_room_proxies.png)

- **Shared numbers:** all measurements live in `yashbot/rooms/yash_room_common.py`, which both
  versions of our room use.
- **Textures:** `tools/extract_textures.py` re-extracts them from the video into
  `assets/yash_room_photos/`. It skips every frame with a person in it.

### `yash_room_scan`: the raw iPhone scan

![scan](media/yash_room_scan_views.png)

The same room, drawn straight from the scan (`tools/import_scan.py` → `assets/yash_room/`),
with invisible collision boxes fitted to it. It has more real clutter, but it's jagged and has
holes. Use `room="yash_room_scan"`.

The raw scan and walkthrough video are too big for git, so they're attached to a release:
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
  yash_room_hd.py   measured HD room, with hd_*.py and assets/dorm_hd/
  yash_room.py     our room, clean geometry + video photo textures (assets/yash_room_photos/)
  yash_room_scan.py  our room as the raw scan (assets/yash_room/, built by tools/import_scan.py)
  yash_room_common.py  shared measurements, LAYOUT and moving parts for both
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
