#!/usr/bin/env python3
"""Watch a trained O6 policy pick the cube in the MuJoCo viewer.

    python scripts/watch_o6_pick.py                          # curriculum policy (50%)
    python scripts/watch_o6_pick.py --model out/o6_pick_sac_v2_best/best_model.zip
    python scripts/watch_o6_pick.py --episodes 5             # stop after 5 episodes

Controls in the viewer window: left-drag rotate, right-drag pan, scroll zoom,
Ctrl+right-drag apply a force, Space pause (if enabled), Esc close.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from o6_pick_env import O6PickEnv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(SIM, "out", "o6_pick_sac_cur_best", "best_model.zip"))
    ap.add_argument("--curriculum", action="store_true", default=True,
                    help="start the arm above the cube (matches the default model)")
    ap.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    ap.add_argument("--episodes", type=int, default=0, help="0 = keep going")
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time")
    args = ap.parse_args()

    import mujoco
    import mujoco.viewer
    from stable_baselines3 import SAC

    model = SAC.load(args.model, device="cpu")
    env = O6PickEnv(max_steps=200, seed=0, curriculum=args.curriculum)
    m, d = env.model, env.data

    print(f"policy: {args.model}")
    print("episode starts: arm hovering over the cube" if args.curriculum else "episode starts: arm at home")
    print("close the viewer window to stop\n", flush=True)

    obs, _ = env.reset(seed=0)
    ep, succ, done = 0, 0, False
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = (0.34, 0.06, 0.44)
        viewer.cam.distance = 1.05
        viewer.cam.azimuth = 148
        viewer.cam.elevation = -16
        while viewer.is_running():
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            viewer.sync()
            if term or trunc:
                ep += 1
                succ += int(info.get("is_success", False))
                tag = "SUCCESS" if info.get("is_success") else "fail"
                print(f"  episode {ep:3d}: {tag}  lift {info['lift']*1000:6.1f} mm  "
                      f"dist {info['d_cube']*1000:5.1f} mm   ({succ}/{ep} = {succ/ep:.0%})", flush=True)
                if args.episodes and ep >= args.episodes:
                    break
                obs, _ = env.reset(seed=ep + 1)
            time.sleep(0.02 / max(args.speed, 0.05))
    print(f"\nfinished {ep} episodes, {succ} successful")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
