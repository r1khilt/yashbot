# YashBot

Our roommate Yash is never home. We gave a Unitree G1 his Brazil jersey and seven chores in a MuJoCo
replica of our Berkeley dorm.

[Run a demo](#setup) · [Walk through the room](#walk-through-the-room) · [Use Gymnasium](#use-gymnasium) · [Seven chores](#seven-chores) · [18 camera views](docs/dorm_hd.md) · [8K still](media/dorm_hd_8k.jpg)

[![YashBot in the aisle of our Berkeley triple, with the loft desk on the left and the bunk on the right](media/yashbot_hd.jpg)](docs/dorm_hd.md)

The [number on his back](media/yash_skin_back.png) is 0, for the days he's spent in the room.
Yash wears real Yeezys, so we gave YashBot [the same slides](media/dorm_hd/slides.jpg).

## Two chores in our dorm

| Turn off the light · 30/30 trials | Move the fridge · 10/10 trials · 4× speed |
| :---: | :---: |
| [![The G1 reaches into the middle shelf with its left index finger, presses the switch and withdraws](media/dorm_hd/press_shelf.gif)](media/dorm_hd/press_shelf.mp4) | [![The G1 pulls the fridge out of the closet nook and moves it to the foot of the loft](media/dorm_hd/move_fridge.gif)](media/dorm_hd/move_fridge.mp4) |
| [Watch in HD](media/dorm_hd/press_shelf.mp4) · [Controller](scripts/press_shelf.py) | [Watch in HD](media/dorm_hd/move_fridge.mp4) · [Controller](scripts/move_fridge.py) |

**The light switch sits at the back of a 22 cm deep shelf.** YashBot raises its hand in the aisle,
reaches between the toiletries and presses the lower half of the rocker. The demo checks for contact
with the left index finger, then checks that the finger has let go and the ceiling light is still off.

**Yash moves the mini fridge to the foot of his loft.** Don't ask why. The closet boxes it in on three
sides, so the robot has to pull first. The fridge and microwave weigh about 31 kg together in the
simulation. [Grip assist](#grip-assist) lets the G1 hold on while it slides them across the carpet.

Both clips show seed 0 in `yash_room_hd`. The controllers use simulator state and a guided base. These
runs test scripted behavior in MuJoCo. Policy training and hardware trials are still open.

## Setup

Use Git and [uv](https://docs.astral.sh/uv/). The commands below use Python 3.12 and a macOS or Linux
shell.

```sh
git clone https://github.com/r1khilt/yashbot.git
cd yashbot
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python scripts/press_shelf.py --seeds 1
```

The editable install lets the rooms find the repository's assets. The first run downloads the G1 with
Dex3-1 hands (about 38 MB) into `~/.cache/yashbot`. Set `YASHBOT_CACHE` to use another directory. The
switch test runs without a display and should print
`Physical index-finger press and light off in 1/1 episodes`.

**Choose the HD room explicitly.** Use `--room yash_room_hd` in the CLI or `room="yash_room_hd"` in
Python. The default remains `yash_room` for existing experiments. The shelf demo and Three.js
walkthrough select the HD room for you.

### Run MuJoCo

```sh
.venv/bin/python scripts/view.py --room yash_room_hd --door-open
```

On macOS the viewer relaunches under `mjpython` automatically. To run an episode without opening a
window, try the zero-action baseline. Expect the door to stay open through the 400-step time limit.

```sh
.venv/bin/python scripts/rollout.py --room yash_room_hd --task close_door --policy zero --episodes 1 --seed 0
```

<details>
<summary>Reproduce the two demos and record the first episode of each</summary>

```sh
.venv/bin/python scripts/press_shelf.py --seeds 30 --video out/switch.mp4
.venv/bin/python scripts/move_fridge.py --room yash_room_hd --seeds 10 --video out/fridge.mp4
```

These run seeds 0–29 and 0–9 respectively. Omit `--video` and the output path to skip rendering. The
fridge script also accepts `--task return_fridge` and `--speedup 1` for real-time playback.

</details>

## Walk through the room

The Three.js walkthrough needs Node.js and npm. After [setup](#setup), run these commands from the
repository root.

```sh
npm install --prefix out/dorm three@0.170.0
.venv/bin/python scripts/preview_dorm.py
python3 -m http.server 8793 --bind 127.0.0.1 --directory out/dorm/site
```

Open [the room](http://127.0.0.1:8793/?walk=1) in a WebGL 2 browser. Drag to look around, use **WASD**
to move and **Q / E** to change height. Click the door or light switch to operate it. Click an object
to inspect its MuJoCo name, part and any joint. Choose **Show Yashbot** to see the G1 for scale.

| [Under the loft](media/dorm_hd/desk.jpg) | [Five separate planters](media/dorm_hd/plants.jpg) |
| :---: | :---: |
| ![Desk, monitors and laptop beneath the loft bed](media/dorm_hd/desk.jpg) | ![Close view of the plants and figurine on the desk](media/dorm_hd/plants.jpg) |
| **[Entry from the window](media/dorm_hd/entry.jpg)** | **[Inside the middle shelf](media/dorm_hd/switch.jpg)** |
| ![The centered entry between the two open closets](media/dorm_hd/entry.jpg) | ![Toiletries flank the flush outlet and rocker switch on the back wall](media/dorm_hd/switch.jpg) |

To see edits as you work, leave the HTTP server running and start
`.venv/bin/python scripts/preview_dorm.py --watch` in another terminal. The browser reloads changes at
the selected camera. Try the [loft desk](http://127.0.0.1:8793/?walk=1&view=desk),
[switch](http://127.0.0.1:8793/?walk=1&view=switch) or
[G1 slides](http://127.0.0.1:8793/?walk=1&view=slides).

| Tool | What you see |
| --- | --- |
| [MuJoCo](scripts/view.py) | Live physics, contacts and joint motion. Add `--task close_door` to watch an episode. The demo videos use MuJoCo's RGB cameras. |
| [Three.js](tools/dorm/) | An interactive snapshot for exploring the room. You can fly through furniture and operate the door and light locally. |
| [Blender Cycles](docs/dorm_hd.md#render-a-frame-or-edit-it-in-blender) | A path-traced pose exported from MuJoCo. Use this for the cover image, [8K room still](media/dorm_hd_8k.jpg) or an editable, packed `.blend` file. |

## Use Gymnasium

Importing `yashbot` registers all seven environments. This example runs a seeded random policy for one
episode and tracks whether it ever met the goal.

```python
import gymnasium as gym
import yashbot

with gym.make("YashBot-LightsOff-v0", room="yash_room_hd") as env:
    obs, info = env.reset(seed=0)
    env.action_space.seed(0)
    ever_succeeded = info["is_success"]

    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        ever_succeeded |= info["is_success"]
        if terminated or truncated:
            break

    print("Ever succeeded", ever_succeeded)
    print("Still successful at the end", info["is_success"])
```

`obs` is a flat `float32` vector with base pose, gravity, velocities, controlled joint positions and
velocities, palm positions and task features. For camera frames, pass `render_mode="rgb_array"` to
`gym.make` and call `env.render()` after reset or a step. The observation stays a state vector.

### Seven chores

The last column gives the observation length for `holonomic` / `free` mode. At **50 Hz**, 250 steps
take five simulated seconds.

| Gymnasium ID | CLI task | Success condition | Steps | State |
| --- | --- | --- | ---: | ---: |
| `YashBot-LightsOff-v0` | `lights_off` | Rocker angle below 0° | 250 | 91 / 113 |
| `YashBot-CloseDoor-v0` | `close_door` | Entry door below 5° | 400 | 91 / 113 |
| `YashBot-CloseFridge-v0` | `close_fridge` | Fridge door below 5° | 300 | 91 / 113 |
| `YashBot-Laundry-v0` | `laundry` | All three pieces in the hamper | 1,500 | 114 / 136 |
| `YashBot-Trash-v0` | `trash` | Bag in the bin | 750 | 94 / 116 |
| `YashBot-MoveFridge-v0` | `move_fridge` | At the foot of the loft, within 8 cm and 10° for 0.5 s | 3,000 | 107 / 129 |
| `YashBot-ReturnFridge-v0` | `return_fridge` | Back in the nook, within 4 cm and 5° for 0.5 s | 3,000 | 107 / 129 |

**Success can be lost.** `info["is_success"]` describes the current step. If the door swings open
again, the bonus stops. Episodes continue until the time limit or a failure, such as tipping the fridge
past 15° on either relocation task.

The `reward_*` keys in `info` break down the total into reach, progress and a bonus for each successful
step. Fridge relocation adds an alignment reward and a tilt penalty.

### Control and balance

Each action is in `[-1, 1]`. For joint targets, zero means the standing pose and the endpoints map to
the lower and upper joint limits.

| `base_mode` | Actions | Who handles balance? |
| --- | ---: | --- |
| `"holonomic"` (default) | 36 | The simulator guides the pelvis. Command forward and lateral speed, yaw rate, crouch and lean, then 31 waist, arm and hand targets. Inverse kinematics moves the legs for [low reaches](media/crouch_reach.png). |
| `"free"` | 43 | The policy controls all joints, including 12 leg targets, on a floating base. A pelvis height below 35 cm ends the episode. |

### Grip assist

With `grip_assist=True`, closing a hand within 3 cm of a fridge grip site creates a temporary weld.
Opening the hand releases it. This bypasses the finger strength needed to pull the load. Gymnasium
enables it by default only for `move_fridge`. The [fridge script](scripts/move_fridge.py) enables it in
both directions. Pass `grip_assist=False` to `gym.make` to test an unassisted grasp.

## How we built the room

The iPhone scan gave us a **4.24 × 4.145 m** footprint and a **2.87 m** ceiling. We used the
walkthrough for furniture placement, clothing, graphics and surface colors, and brought the beds and
chairs over from EECS Time. The centered door swings clockwise to the right as you enter. At full swing
it's parallel to the open shelf on the left. Both closets have a
[mirror and towel rail](media/dorm_hd/mirror.jpg) beside them.

The HD room alone has **393 named bodies**, **1,568 visible parts** and **52 joints**. Of those joints,
25 are free, 14 slide and 13 hinge.

- **Movable** — The five pots move independently. The chairs and three-tier cart roll. Doors swing,
  drawers and windows slide, fans pivot and the light switch rocks.
- **Fixed or grouped** — The cart carries its accessories as a group. Hanging clothes, bedding, shoes,
  the purifier and most shelf items stay in place. The three laundry pieces in the task are rigid
  bodies.
- **Estimated** — The video can't tell us exact masses, friction, joint damping or hidden geometry. The
  simulation omits cloth deformation, airflow and electrical circuits.

[See all 18 views, measurements and source notes](docs/dorm_hd.md) · [Inspect the floor plan](media/dorm_hd/plan.jpg) · [Compare the scan](media/yash_room_scan_views.png)

### Choose a room

| `room` | Use it for | Tasks |
| --- | --- | ---: |
| [`yash_room_hd`](yashbot/rooms/yash_room_hd.py) | The measured rebuild shown above, including the recessed shelf reach | 7 |
| [`yash_room`](media/views.png) (default) | The earlier photo-textured room. [Tour](media/tour.gif) · [Lighting](media/lights.png) · [Collision shapes](media/yash_room_proxies.png) | 7 |
| [`yash_room_scan`](media/yash_room_scan_views.png) | The textured iPhone mesh with [simplified collision shapes](media/yash_room_scan_proxies.png) | 7 |
| [`units_triple`](media/units_triple_views.png) | A parametric Berkeley Housing triple. The fridge starts by the loft, so both relocation tasks are unavailable. | 5 |

<details>
<summary>Robot appearance and original room data</summary>

| [Front](media/yash_skin.png) | [Back](media/yash_skin_back.png) | [Face](media/yash_skin_face.png) |
| :---: | :---: | :---: |
| ![G1 wearing the Brazil jersey](media/yash_skin.png) | ![Yash and number 0 on the back](media/yash_skin_back.png) | ![YashBot head and hair](media/yash_skin_face.png) |

![YashBot wearing pale yellow-green foam slides in the dorm](media/dorm_hd/slides.jpg)

The [slides](yashbot/skins/slides.py) follow the pale pair beside the dresser at 0:11 in the
walkthrough. Each moves with its ankle. We estimated the tread, which the video doesn't show.
The G1 keeps its original floor contacts and friction.

Pass `skin=None` to use the stock G1. [The skin test](tests/test_skin.py) checks that the visual
changes leave the physics unchanged.

The repository includes the assets needed to run the rooms. To rebuild the scan or extract textures,
download the
[original iPhone capture and walkthrough](https://github.com/r1khilt/yashbot/releases/tag/room-data-v1)
with the GitHub CLI.

```sh
gh release download room-data-v1 --repo r1khilt/yashbot --dir refs/room
```

See [scan import](tools/import_scan.py), [walkthrough texture extraction](tools/extract_textures.py)
and [HD floor finishes](tools/scan_finishes.py).

</details>

## Development

| To change | Start here |
| --- | --- |
| Observations, stepping or controls | [Gymnasium environment](yashbot/env.py) · [Robot and actuator order](yashbot/robot.py) |
| Resets, rewards or success conditions | [Task definitions](yashbot/tasks.py) · [Environment registration](yashbot/__init__.py) |
| Furniture or room layout | [Room interface](yashbot/rooms/__init__.py) · [HD assembly](yashbot/rooms/yash_room_hd.py) · [Shared measurements](yashbot/rooms/yash_room_common.py) |
| Cameras, previews or renders | [Scene assembly](yashbot/scene.py) · [Snapshot export](scripts/export_dorm.py) · [Web viewer](scripts/preview_dorm.py) · [Cycles renderer](tools/render_dorm.py) |

Check [STATUS.md](STATUS.md) for ownership before editing shared files. Run the suite from the
repository root.

```sh
.venv/bin/python -m pytest -q
```

The G1 and Dex3-1 hands come from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1)
(BSD-3-Clause, © Unitree Robotics). See
[room sources and credits](docs/dorm_hd.md#measurements-and-source-material) for EECS Time geometry,
finishes and photography.
