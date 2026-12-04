# STATUS: who's doing what

This is a shared coordination file for everyone working on this repo, humans and Claude
sessions alike. **Read it before you start; update it when you claim, finish, or block on
something.**

_Last updated: 2026-12-04 by Rikhil's Claude session._

## Ownership

| Area | Files | Owner | Status |
|---|---|---|---|
| Scene / robot / infra | `yashbot/scene.py`, `yashbot/robot.py`, `pyproject.toml`, `README.md`, `STATUS.md` | Rikhil's Claude | done |
| Room model | `yashbot/room.py`, constants in `yashbot/spec.py` | Rikhil's Claude (room agent) | 🟡 in progress: movable chairs, hamper camera, lighting contrast |
| Env + tasks | `yashbot/env.py`, `yashbot/tasks.py`, `yashbot/__init__.py`, `tests/test_env.py`, `scripts/rollout.py` | Rikhil's Claude (env agent) | 🟡 in progress: crouch/lean so the robot can reach the floor |
| Visuals | `yashbot/viz.py`, `scripts/view.py`, `scripts/render.py`, `tests/test_viz.py`, `media/` | Rikhil's Claude (visuals agent) | ✅ done, media gets re-rendered after the room lands |
| Policies / training | e.g. `train/`, `policies/` (create them) | **unclaimed** | not started. Rishabh, want it? |

`main` currently has only the skeleton. The room, env, tasks and visuals land in the next
push, once the two 🟡 rows finish. Until then, don't start editing those files.

## Rules
1. **Claim before you edit.** Put your name on a row (or add a row), commit, and push
   `STATUS.md` *before* touching files someone else owns. Unclaimed new files and directories:
   claim them and go.
2. **`git pull --rebase` before starting, and run `.venv/bin/python -m pytest -q` before pushing.**
   Keep `main` green.
3. **Don't break the room CONTRACT.** The docstring at the top of `yashbot/room.py` lists the
   joint, site and camera names the tasks depend on. Renaming one means updating `tasks.py` in
   the same commit.
4. **Coordinates:** room geometry is written in the ROOM frame (y-up, origin at the door-side
   corner) and converted with `spec.to_mj()`. See the top of `yashbot/spec.py`.
5. When you finish or get blocked, update your row and the sections below.

## Open questions (need humans)
- [ ] **Which room are we actually in?** The sim is the *Units 1–3 triple* (4.19 × 4.01 m).
      If that's wrong, send the building and room type.
- [ ] A room scan (iPhone Pro: Polycam or 3D Scanner App, export OBJ) or a slow 360° phone
      video plus three tape measurements (length, width, ceiling height). Drop it in `refs/room/`.
- [ ] Photos of our actual stuff (posters, rug, lights, desk stuff) → `refs/room/`.
- [ ] Which bed, desk and closet are Yash's.
- [ ] Yash's real chore list (the current 5 tasks are guesses), plus his face photo, hoodie
      and colors for the robot skin → `refs/yash/`. Ask him first.

## Known issues
- In holonomic mode the legs are locked at stand, so the hands can't get below about 0.5 m.
  That makes laundry and trash impossible for now. The env agent is adding a crouch and lean
  action to fix it.
- Reward weights are untuned.
- Policies trained in `free` mode will have to learn to balance first. Random actions fall
  within about 1–2 s.

## Ideas backlog (claim a row above to take one)
- `be_yash` task: the reward is for leaving through the door and never coming back. The zero
  policy already scores 100%.
- Yash skin on the G1: his face as a decal on the head, his hoodie colors, a "YASH 2.0" name tag.
- Teleop or scripted demos for imitation learning.
- PPO baselines (SB3 or similar) per task, starting with `lights_off` and `close_door`.
