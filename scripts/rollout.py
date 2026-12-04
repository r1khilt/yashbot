"""Roll out a random or zero policy in a YashBot env; print per-episode return/success and env steps/s.

  .venv/bin/python scripts/rollout.py --task close_door --base-mode free --episodes 3 --video out.mp4
  .venv/bin/python scripts/rollout.py --task laundry --room units_triple
"""
import argparse
import time

import imageio
import numpy as np

from yashbot import TASKS, YashBotEnv, rooms


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="lights_off", choices=list(TASKS))
    p.add_argument("--room", default=rooms.DEFAULT_ROOM, choices=rooms.ROOMS)
    p.add_argument("--base-mode", default="holonomic", choices=["holonomic", "free"])
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--policy", default="random", choices=["random", "zero"])
    p.add_argument("--video", help="write an mp4 of all episodes, rendered with env.render()")
    p.add_argument("--camera", help="room camera for the video (default: the task's)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env = YashBotEnv(args.task, args.base_mode, render_mode="rgb_array" if args.video else None,
                     camera=args.camera, room=args.room)
    env.action_space.seed(args.seed)
    writer = imageio.get_writer(args.video, fps=env.metadata["render_fps"]) if args.video else None
    total_steps, step_time = 0, 0.0
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        if writer:
            writer.append_data(env.render())
        ret, n, done = 0.0, 0, False
        while not done:
            a = env.action_space.sample() if args.policy == "random" else np.zeros(env.action_space.shape, np.float32)
            t = time.perf_counter()
            _, r, terminated, truncated, info = env.step(a)
            step_time += time.perf_counter() - t
            ret, n, done = ret + r, n + 1, terminated or truncated
            if writer:
                writer.append_data(env.render())
        total_steps += n
        print(f"episode {ep}: return {ret:9.2f}  success {info['is_success']!s:5}  steps {n:5d}"
              + ("  (fell)" if terminated else ""))
    room = env.room.__name__.rpartition(".")[2]  # the room actually loaded (the default may fall back)
    print(f"{room} / {args.task} / {args.base_mode} / {args.policy}: {total_steps / step_time:.0f} env steps/s "
          f"({env.frame_skip} physics steps each; rendering excluded)")
    if writer:
        writer.close()
        print(f"wrote {args.video}")
    env.close()


if __name__ == "__main__":
    main()
