# CLAUDE.md

Multiple people and Claude sessions work on this repo at the same time.

- **Read `STATUS.md` first.** It lists who owns which files and what's in progress.
- Before editing files someone else owns, claim them in `STATUS.md` (commit + push that first).
  Update your row when you finish or get blocked.
- `git pull --rebase` before starting; run `.venv/bin/python -m pytest -q` before pushing.
- Never rename names listed in the CONTRACT docstring of `yashbot/rooms/units_triple.py` (room interface: `yashbot/rooms/__init__.py`) without updating
  `yashbot/tasks.py` in the same commit.
- Room geometry uses the ROOM frame (y-up) → `spec.to_mj()`; see the top of `yashbot/spec.py`.
