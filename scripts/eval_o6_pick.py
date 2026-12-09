#!/usr/bin/env python3
"""Evaluate a trained O6 pick policy (greedy, fixed seeds by default).

    python scripts/eval_o6_pick.py                        # curriculum policy
    python scripts/eval_o6_pick.py --base-seed 500
    python scripts/eval_o6_pick.py --model out/o6_pick_sac_v2_best/best_model.zip
    python scripts/eval_o6_pick.py --no-curriculum        # baseline policy

The seeds are fixed so a given run is reproducible; change --base-seed to see
the spread (50% / 55% / 35% over three seed sets in practice).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from o6_pick_env import O6PickEnv  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(SIM, "out", "o6_pick_sac_cur_best", "best_model.zip"))
    ap.add_argument("--curriculum", action="store_true", default=True)
    ap.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--base-seed", type=int, default=200,
                    help="first reset seed (fixed by default => reproducible)")
    args = ap.parse_args()

    from stable_baselines3 import SAC
    model = SAC.load(args.model, device="cpu")
    env = O6PickEnv(max_steps=200, seed=0, curriculum=args.curriculum)

    succ, lifts, rewards = 0, [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.base_seed + ep)
        done, info, tot = False, {}, 0.0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            tot += r
            done = term or trunc
        succ += int(info.get("is_success", False))
        lifts.append(info.get("lift", 0.0) * 1000)
        rewards.append(tot)

    print(f"model : {args.model}")
    print(f"start : {'curriculum (arm above cube)' if args.curriculum else 'home'}, "
          f"seeds {args.base_seed}..{args.base_seed + args.episodes - 1}")
    print(f"result: success {succ}/{args.episodes} = {succ/args.episodes:.0%}")
    print(f"        lift mean {np.mean(lifts):6.1f} mm, max {np.max(lifts):6.1f} mm")
    print(f"        reward mean {np.mean(rewards):7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
