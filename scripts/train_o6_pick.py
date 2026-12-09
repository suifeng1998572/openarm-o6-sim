"""Train SAC on the O6 pick task.

    python scripts/train_o6_pick.py --timesteps 30000
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from o6_pick_env import O6PickEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=30000)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out", "o6_pick_sac"))
    ap.add_argument("--curriculum", action="store_true",
                    help="start the arm hovering over the cube (learn pinch+lift first)")
    args = ap.parse_args()

    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.ep_rewards, self.ep_lifts, self.ep_ok = [], [], []

        def _on_step(self):
            for info in self.locals.get("infos", []):
                if "episode" in info:
                    self.ep_rewards.append(info["episode"]["r"])
            info = self.locals.get("infos", [{}])[0]
            if self.locals.get("dones", [False])[0] and "is_success" in info:
                self.ep_lifts.append(info.get("lift", 0.0))
                self.ep_ok.append(bool(info.get("is_success")))
            if self.n_calls % 2000 == 0:
                r = np.mean(self.ep_rewards[-20:]) if self.ep_rewards else float("nan")
                k = np.mean(self.ep_ok[-20:]) if self.ep_ok else float("nan")
                lift = np.mean(self.ep_lifts[-20:]) * 1000 if self.ep_lifts else float("nan")
                print(f"[{self.n_calls:6d}] ep_reward {r:8.2f}  success {k:5.2f}  "
                      f"lift {lift:7.1f} mm  episodes {len(self.ep_rewards)}", flush=True)
            return True

    env = O6PickEnv(max_steps=200, seed=0, curriculum=args.curriculum)
    eval_env = O6PickEnv(max_steps=200, seed=999, curriculum=args.curriculum)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    model = SAC("MlpPolicy", env, verbose=0, device="cpu",
                learning_rate=3e-4, buffer_size=200000, batch_size=128,
                gamma=0.95, tau=0.02, train_freq=1, gradient_steps=1,
                learning_starts=1000,
                policy_kwargs=dict(net_arch=[256, 256]))

    from stable_baselines3.common.callbacks import EvalCallback
    best_dir = args.out + "_best"
    eval_cb = EvalCallback(eval_env, best_model_save_path=best_dir,
                           log_path=best_dir, eval_freq=2000,
                           n_eval_episodes=5, deterministic=True, verbose=0)

    print(f"training SAC for {args.timesteps} steps on the O6 pick task", flush=True)
    model.learn(total_timesteps=args.timesteps, callback=[Progress(), eval_cb],
                log_interval=1000, progress_bar=False)
    model.save(args.out)
    print("saved ->", args.out + ".zip", flush=True)
    print("best  ->", os.path.join(best_dir, "best_model.zip"), flush=True)


if __name__ == "__main__":
    main()
