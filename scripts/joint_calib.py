#!/usr/bin/env python3
"""对比仿真和真机的关节角，算出每个关节的「符号 + 零位偏移」。

    # 用几组"同一姿态"的关节角（仿真 vs 真机）做最小二乘
    python scripts/joint_calib.py --pairs pairs.yaml

    # 只有一组、想快速看差值
    python scripts/joint_calib.py --sim 0.1 0.2 0.3 1.0 0 0 0 --real 0.1 0.2 0.3 1.0 0 0 0

    # 自带一组合成数据，验证工具本身
    python scripts/joint_calib.py --demo

pairs.yaml 格式（几组都行，至少 2 组才能定符号）：

    - sim:  [0.00, 0.30, 0.00, 1.00, 0.00, 0.00, 0.00]
      real: [0.00, 1.87, 0.00, 1.00, 0.00, 0.00, 0.00]

输出 `out/joint_calib.yaml`：

    joint1: {sign: -1.0, offset: 3.1416, residual: 0.0004}
    ...

真机角度 = sign × 仿真角度 + offset
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
ARM = [f"openarm_left_joint{i}" for i in range(1, 8)]


def fit(sim, real):
    """每组数据各自拟合 sign/offset，返回 (sign, offset, residual, ambiguous)。"""
    sim = np.asarray(sim, float)
    real = np.asarray(real, float)
    if sim.ndim == 1:
        sim, real = sim[None, :], real[None, :]
    out = []
    for j in range(sim.shape[1]):
        best = None
        for sign in (1.0, -1.0):
            b = float(np.mean(real[:, j] - sign * sim[:, j]))
            res = float(np.max(np.abs(real[:, j] - (sign * sim[:, j] + b))))
            if best is None or res < best[2] - 1e-9:
                best = (sign, b, res)
        ambiguous = sim.shape[0] < 2 and abs(sim[0, j]) > 1e-6
        out.append((best[0], best[1], best[2], ambiguous))
    return out


def show(rows, verbose=True):
    print(f"{'joint':7s} {'sign':>5s} {'offset(rad)':>12s} {'offset(deg)':>12s} "
          f"{'residual':>9s}")
    for j, (sign, b, res, amb) in enumerate(rows, 1):
        flag = "  (单组数据，符号可能是反的)" if amb else ""
        print(f"joint{j:<2d} {sign:+5.0f} {b:12.3f} {np.degrees(b):12.1f} {res:9.4f}{flag}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", help="yaml/json: [{- sim: [...], real: [...]}, ...]")
    ap.add_argument("--sim", nargs=7, type=float, help="一组仿真关节角（rad）")
    ap.add_argument("--real", nargs=7, type=float, help="同一姿态的真机关节角（rad）")
    ap.add_argument("--demo", action="store_true", help="用合成数据自检")
    ap.add_argument("--out", default=os.path.join(SIM, "out", "joint_calib.yaml"))
    args = ap.parse_args()

    if args.demo:
        # 造 4 组：joint1 镜像、joint2 偏 +pi/2、其余一致，再加一点噪声
        rng = np.random.default_rng(0)
        sim = rng.uniform(-0.6, 0.6, (4, 7))
        real = sim.copy()
        real[:, 0] = -sim[:, 0] + np.pi
        real[:, 1] = sim[:, 1] + np.pi / 2
        real += rng.normal(0, 0.002, real.shape)
        print("合成数据自检（期望 joint1: sign -1, offset 3.14；joint2: sign +1, offset 1.57）")
    elif args.pairs:
        import yaml
        with open(args.pairs, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        sim = np.array([d["sim"] for d in data], float)
        real = np.array([d["real"] for d in data], float)
    elif args.sim and args.real:
        sim = np.array([args.sim])
        real = np.array([args.real])
    else:
        ap.error("给 --pairs / --sim+--real / --demo 之一")

    rows = fit(sim, real)
    print(f"用 {len(sim)} 组数据拟合（真机 = sign × 仿真 + offset）\n")
    show(rows)
    bad = [j for j, (s, b, r, a) in enumerate(rows, 1) if r > 0.01]
    if bad:
        print(f"\n⚠ joint{bad} 残差 > 0.01 rad：不是简单的符号+偏移能解释的，"
              f"可能是零位约定不同（比如 joint2 的 90°），要单独查")

    import json
    data = {f"joint{j}": {"sign": sign, "offset": round(b, 6), "residual": round(res, 5)}
            for j, (sign, b, res, _) in enumerate(rows, 1)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\nwrote {args.out}")
    print("用法：traj_for_real.py ... --calib " + os.path.relpath(args.out, SIM))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
