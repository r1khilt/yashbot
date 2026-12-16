# STATUS: who's doing what

This is a shared coordination file for everyone working on this repo, humans and Claude
sessions alike. **Read it before you start; update it when you claim, finish, or block on
something.**

_Last updated: 2026-12-16 by Rikhil's Codex (Yash's slides)._

## Ownership

| Area | Files | Owner | Status |
|---|---|---|---|
| Yash's foam slides | `yashbot/skins/`, skin tests, dorm preview and export, render materials and README media | Rikhil's Codex | Done, see [G1 slides](media/dorm_hd/slides.jpg) |
| Repository guide | `README.md` and supporting media in `media/` | Rikhil's Codex | Done, see [HD demos](README.md#two-chores-in-our-dorm) |
| Measured HD dorm | New HD room, EECS Time assets, render/export tools and tests, room registration, HD guide and previews | Rikhil's Codex | Done, see [HD guide](docs/dorm_hd.md) |
| Scene / robot / infra | `yashbot/scene.py`, `yashbot/robot.py`, `pyproject.toml`, `README.md`, `STATUS.md` | Rikhil's Claude | done |
| Room model | `yashbot/rooms/units_triple.py`, constants in `yashbot/spec.py` | Rikhil's Claude (room agent) | ✅ done: full room, movable chairs, light switch really darkens the room |
| Env + tasks | `yashbot/env.py`, `yashbot/tasks.py`, `yashbot/__init__.py`, `tests/test_env.py`, `scripts/rollout.py` | Rikhil's Claude (env agent) | ✅ done: 5 tasks, holonomic and free base modes, crouch/lean |
| Visuals | `yashbot/viz.py`, `scripts/view.py`, `scripts/render.py`, `tests/test_viz.py`, `media/` | Rikhil's Claude (visuals agent) | ✅ done |
| **Real room from 3D scan** (new default room) | `yashbot/rooms/yash_room*.py`, `tools/import_scan.py`, `assets/yash_room/` | Rikhil's Claude (scan agent) | ✅ done: default room; scan visuals, ~50 collision proxies, real door/fridge/switch/hamper/bin |
| **Multi-room refactor** | `scene.py`, `env.py`, `tasks.py`, `__init__.py`, `viz.py`, `yashbot/rooms/__init__.py`, `rooms/units_triple.py` (moved from `room.py`), `scripts/`, `tests/` | Rikhil's Claude (refactor agent) | ✅ done: `room=` everywhere, per-room LAYOUT (MuJoCo coords), tests parametrized over rooms |
| **Yash skin** (his face, hair, Brazil jersey on the G1; visual only, physics unchanged) | `yashbot/skins/`, `assets/yash/`, `tests/test_skin.py` | Rikhil's Claude (skin agent) | ✅ done: on by default (`skin=None` for stock G1) |
| **Clean rebuild of our room** (scan looked rough → parametric geometry at scan measurements + photo textures from the video; scan kept as `yash_room_scan`) | `yashbot/rooms/yash_room*.py`, `rooms/__init__.py`, `media/` | Rikhil's Claude (rebuild agent) | ✅ done: new default `yash_room`; scan kept as `yash_room_scan`; shared numbers in `yash_room_common.py` |
| **Photo textures from the walkthrough video** | `assets/yash_room_photos/`, `tools/extract_textures.py` | Rikhil's Claude (texture agent) | ✅ done: 19 textures + 22 sampled colors; frames with people are excluded |
| **`move_fridge` chore** (fridge becomes a sliding body; push it back into its nook; scripted push demo) | `rooms/*.py` (fridge body only), `tasks.py`, `env.py`, `__init__.py`, `tests/`, `scripts/rollout.py`, `scripts/push_fridge.py`, `media/fridge.*` | Rikhil's Claude (fridge agent) | ✅ done: `move_fridge` (closet → loft foot, grip assist) + `return_fridge`; scripted demo works 10/10 |
| Policies / training | e.g. `train/`, `policies/` (create them) | **unclaimed** | not started. Rishabh, want it? |

The default is still `yash_room`. Select `yash_room_hd` for the iPhone scan measurements,
EECS Time furniture, centered door, flush shelf switch and the two mirrors. The full suite
passed with 196 tests and 8 skips. The scripted G1 reached and released the new switch in
30/30 trials. See [the demo](media/dorm_hd/press_shelf.mp4). Policy training remains open.

## Rules
1. **Claim before you edit.** Put your name on a row (or add a row), commit, and push
   `STATUS.md` *before* touching files someone else owns. Unclaimed new files and directories:
   claim them and go.
2. **`git pull --rebase` before starting, and run `.venv/bin/python -m pytest -q` before pushing.**
   Keep `main` green.
3. **Don't break the room CONTRACT.** The CONTRACT docstring in `yashbot/rooms/units_triple.py` (interface in `yashbot/rooms/__init__.py`) lists the
   joint, site and camera names the tasks depend on. Renaming one means updating `tasks.py` in
   the same commit.
4. **Coordinates:** room geometry is written in the ROOM frame (y-up, origin at the door-side
   corner) and converted with `spec.to_mj()`. See the top of `yashbot/spec.py`.
5. When you finish or get blocked, update your row and the sections below.

## Open questions (need humans)
- [x] Room scan + walkthrough video: received, and uploaded as release assets (too big for git):
      `gh release download room-data-v1 --repo r1khilt/yashbot --dir refs/room` (`refs/` is
      gitignored). The scan measures about 4.24 × 4.15 m, with a
      ceiling around 2.85 m.
- [ ] Photos of our actual stuff (posters, rug, lights, desk stuff) → `refs/room/`.
- [ ] Which bed, desk and closet are Yash's.
- [x] Yash photo for the robot skin: received (Brazil jersey selfie).
- [x] Yash's bed: the loft over the desk (the -x wall in `yash_room`).
- [ ] Yash's real chore list (the current 5 tasks are guesses).

## Known issues
- `yash_room_scan` (the raw scan) is jagged and has holes. It's kept for reference; the default
  clean room doesn't use the scan mesh.
- The light switch location in `yash_room` is a guess: room-side end of the left closet run,
  latch side of the door. Move it if the real one is somewhere else.
- Holonomic crouch: the arm has to be raised before a deep crouch, or it gets pinned behind the
  knee. The base clamp only checks the pelvis, so a leaning torso can still bump furniture.
- The fridge door hinges on its entry side (the spec's side was blocked by the loft post).
- Reward weights are untuned.
- `move_fridge` relies on a grip assist (a weld while the hand is closed near a handhold). It's a sim shortcut: the real G1's fingers couldn't drag 31 kg.
- Policies trained in `free` mode will have to learn to balance first. Random actions fall
  within about 1–2 s.

## Ideas backlog (claim a row above to take one)
- `be_yash` task: the reward is for leaving through the door and never coming back. The zero
  policy already scores 100%.
- Yash skin on the G1: his face as a decal on the head, his hoodie colors, a "YASH 2.0" name tag.
- Teleop or scripted demos for imitation learning.
- PPO baselines (SB3 or similar) per task, starting with `lights_off` and `close_door`.
