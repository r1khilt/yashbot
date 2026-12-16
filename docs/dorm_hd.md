# The measured dorm

[Open the 8K room image](../media/dorm_hd_8k.jpg) · [Watch the shelf switch test](../media/dorm_hd/press_shelf.mp4)

![The room from the entry](../media/dorm_hd/interior.jpg)

The simulation, walkthrough and stills all start from the same MuJoCo room. The default remains
`yash_room` so existing runs keep their original observations. Choose `yash_room_hd` for this
reconstruction.

## Run the walkthrough

From the repository root, complete the [Python setup](../README.md#setup). The browser uses Three.js
r170. The build will also find an existing install at `../berkeleytime/node_modules/three`.

```sh
npm install --prefix out/dorm three@0.170.0
.venv/bin/python scripts/preview_dorm.py
python3 -m http.server 8793 --bind 127.0.0.1 --directory out/dorm/site
```

Open [Walk](http://127.0.0.1:8793/?walk=1) in a WebGL 2 browser. Drag to look, move with WASD
and change height with Q and E. Use the scroll wheel to move forward or zoom the plan. Click an
object to see its simulation name, part and joint where applicable. Click the door or switch to
operate it. **Details** jumps to the small objects. **Stills** opens the path-traced gallery.

Use `.venv/bin/python scripts/preview_dorm.py --watch` in a second terminal to follow room
and asset edits. The browser checks the build about every two seconds. A new model can take
several seconds to load. The camera can pass through furniture for inspection. The door and light
controls change the displayed snapshot. Use MuJoCo below for contacts and task rewards.

| Loft workstation | Five planters |
| --- | --- |
| ![Desktop](../media/dorm_hd/desk.jpg) | ![Planters and figurine](../media/dorm_hd/plants.jpg) |
| **Door from the hall** | **Flush switch and outlet** |
| ![Hallway](../media/dorm_hd/threshold.jpg) | ![Middle shelf](../media/dorm_hd/switch.jpg) |
| **Loft mirror and rail** | **Bunk mirror, cart and basket** |
| ![Loft side](../media/dorm_hd/mirror.jpg) | ![Bunk side](../media/dorm_hd/cart.jpg) |
| **Wardrobe** | **Hamper** |
| ![Clothing](../media/dorm_hd/wardrobe.jpg) | ![Hamper](../media/dorm_hd/hamper.jpg) |
| **Window appliances** | **Tower controls** |
| ![Disc lamp](../media/dorm_hd/lamp.jpg) | ![Tower fan](../media/dorm_hd/tower.jpg) |
| **Woozoo and controls** | **Bunk rail clamp** |
| ![Fan](../media/dorm_hd/fan.jpg) | ![Fan mount](../media/dorm_hd/clamp.jpg) |
| **Bunk** | **Purifier and power strip** |
| ![Bunk](../media/dorm_hd/bunk.jpg) | ![Filter](../media/dorm_hd/purifier.jpg) |
| **Entry from the window** | **Plan** |
| ![Closets](../media/dorm_hd/entry.jpg) | ![Plan](../media/dorm_hd/plan.jpg) |

## Use the simulation

All seven existing chore IDs accept the room. The G1 uses the usual holonomic base by default.
Pass `base_mode="free"` for a floating base. The observation vector contains state features.
The built-in RGB camera uses MuJoCo's renderer. Three.js lighting and Cycles path tracing
are separate visualization options.

```python
import gymnasium as gym
import yashbot
from scripts.export_dorm import snapshot

env = gym.make("YashBot-LightsOff-v0", room="yash_room_hd")
obs, info = env.reset(seed=12)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
snapshot(env.unwrapped.model, env.unwrapped.data, "out/dorm/step")
env.close()
```

The room alone has 393 named bodies plus the world, 1,568 visible parts and 52 joints.
There are 25 free joints, 14 slides and 13 hinges. The doors, windows, drawers, fan pivots,
light switch, rolling cart, chairs, fridge and selected loose items have motion. Each pot can
move independently. The cart's accessories move with it. Garments on the rod, shoes, bedding,
the purifier and most shelf decorations are fixed. Fabrics have modeled folds and simplified
contacts. The task laundry is rigid. The geometry does not simulate cloth, airflow or electricity.

```sh
.venv/bin/python scripts/press_shelf.py --seeds 30 --video out/dorm/press_shelf.mp4
.venv/bin/python -m pytest -q
```

The scripted controller uses state and inverse kinematics to place a finger, advance into the
open bay and release the switch. It checks physical contact and task success. It is a reachability
test. No policy training or real-world transfer is implied.

## Render a frame or edit it in Blender

Use Blender 5.2 with Cycles. On macOS the executable can be
`/Applications/Blender.app/Contents/MacOS/Blender`. The rendering script selects an available
Metal, OptiX, CUDA or HIP device and otherwise uses CPU rendering.

```sh
.venv/bin/python scripts/export_dorm.py --no-robot --door 90
blender -b --factory-startup --python-exit-code 1 -P tools/render_dorm.py -- \
  --frame out/dorm/frame --output out/dorm/stills --camera cam_interior \
  --width 7680 --samples 32 --save
blender -b --factory-startup --python-exit-code 1 -P tools/render_dorm.py -- \
  --frame out/dorm/frame --output out/dorm/stills --width 1920 --samples 21 \
  --camera cam_desk cam_plants cam_switch cam_tower cam_hamper cam_cart cam_wardrobe \
  cam_lamp cam_mirror cam_entry cam_threshold cam_plan cam_window cam_bunk cam_fan cam_clamp cam_purifier
```

The output is a 16-bit PNG per camera. With `--save` the first camera is active in the packed
`Yashbot.blend`. Body parents, object names and MuJoCo geom IDs are preserved. The Blender file
is an editable pose. Run the physics in MuJoCo. Omit `--no-robot` to include the G1, use
`--lights-off` for the other switch position, or point `--frame` at a snapshot such as
`out/dorm/step`. Rebuild the viewer after rendering if the watcher is off.

## Measurements and source material

- The iPhone scan fixes the 4.24 × 4.145 m footprint and 2.87 m ceiling. The origin lies on
  the carpet near the room center. Enter toward +Y with the loft at −X and the bunk at +X.
  The centered 0.855 m door pivots inward around its right jamb. At 90° it lies parallel to
  the shelf. The plate backs directly onto the wall at X = −0.68 m. Its center height of
  1.24 m is an estimate. The two side walls carry mirrors and towel rails.
- The walkthrough supplies layout references, fabric swatches, graphics and finish colors.
  The floor combines registered scan samples, a rectified carpet crop and a fiber tile.
  Rebuild it with `.venv/bin/python tools/scan_finishes.py`. The raw video stays outside Git.
- The EECS Time Unit triple at `berkeleytime` revision `b77386325` supplied the bed and chair
  geometry, finish maps and the base for the contact-shadow pass. The prebuilt archive is
  included. To rebuild it, run `node tools/import_hd_beds.mjs ../berkeleytime` with that
  checkout and its dependencies installed. Oak Veneer 01 by Jenelle van Heerden on Poly Haven
  and the Sather Tower photograph by Firstcultural were distributed there under CC0.
- The exterior panorama, short hallway, sun angle, hidden surfaces, unreadable labels, cable
  paths and some accessory shapes are illustrative. The laptop uses a redrawn screen. The
  scan and video cannot establish exact friction, mass, joint damping or camera response.
  Validate those independently before using a simulated result to predict robot behavior.
