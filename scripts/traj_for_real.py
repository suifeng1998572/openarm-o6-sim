#!/usr/bin/env python3
"""把仿真录的轨迹转成真机能用的指令表（CSV），顺带做三件事：

    python scripts/traj_for_real.py out/pinch_traj.npz --rate 100

1. 重采样到真机的控制频率（默认 100 Hz）；
2. 检查 7 个臂关节是否越限、单步速度是否过大；
3. 把 5 个手关节换算成真机的 6 个通道值（0–255，255 = 完全张开）。

换算用的是官方映射（docs/o6_channel_mapping.md）：
    弧度 = max × (255 − 值) / 255   →   值 = 255 × (1 − 弧度 / max)
其中 thumb_ip 和 middle_dip 在真机上是被动关节，**不在**这 6 个通道里，
所以本脚本只把主动关节算回去，并把被动关节的偏差报出来提醒你标定联动比 k。
"""
import argparse
import csv
import re
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ARM = [f"openarm_left_joint{i}" for i in range(1, 8)]
#: 官方 6 通道 -> 关节（docs/o6_channel_mapping.md）
CH = [("thumb_cmc_pitch", 0.58), ("thumb_cmc_yaw", 1.36), ("index_mcp_pitch", 1.60),
      ("middle_mcp_pitch", 1.60), ("ring_mcp_pitch", 1.60), ("pinky_mcp_pitch", 1.60)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj", help="仿真导出的 .npz（watch_pinch_table.py --save）")
    ap.add_argument("--rate", type=float, default=100.0, help="目标控制频率 Hz")
    ap.add_argument("--out", default=None, help="输出 CSV，默认同名 .csv")
    ap.add_argument("--calib", default=None,
                    help="joint_calib.yaml：真机 = sign*仿真 + offset")
    ap.add_argument("--limits", default=None,
                    help="官方 joint_limits.yaml；用它核对，并自动纠正镜像的关节")
    args = ap.parse_args()

    z = np.load(args.traj, allow_pickle=True)
    qpos, dt = z["qpos"], float(z["dt"])
    names = [str(s) for s in z["joints"]]
    m = mujoco.MjModel.from_xml_path(os.path.join(SIM, "mjcf", "grasp_cube.xml"))

    def col(n):
        return names.index(n)

    t_src = np.arange(len(qpos)) * dt
    t_dst = np.arange(0.0, t_src[-1], 1.0 / args.rate)

    def sample(name):
        return np.interp(t_dst, t_src, qpos[:, col(name)])

    arm = np.stack([sample(n) for n in ARM], axis=1)
    if args.calib:
        import json
        cal = json.load(open(args.calib, encoding="utf-8"))
        for k in range(7):
            c = cal.get(f"joint{k+1}", {}) or {}
            sign, off = float(c.get("sign", 1.0)), float(c.get("offset", 0.0))
            arm[:, k] = sign * arm[:, k] + off
            if sign != 1.0 or abs(off) > 1e-6:
                print(f"  joint{k+1}: 应用标定 sign {sign:+.0f} offset {off:+.3f}")

    # --- 官方限位（如果给了 yaml）---------------------------------------- #
    official = {}
    if args.limits:
        cur = None
        for line in open(args.limits, encoding="utf-8"):
            t = line.strip()
            mm = re.match(r"joint(\d+):", t)
            if mm:
                cur = int(mm.group(1))
                continue
            for key in ("lower", "upper", "velocity"):
                mm = re.match(rf"{key}:\s*([-\d.eE+]+)", t)
                if mm and cur:
                    official.setdefault(cur, {})[key] = float(mm.group(1))

    # --- 限位 & 速度检查 ------------------------------------------------- #
    lo = np.array([m.joint(n).range[0] for n in ARM])
    hi = np.array([m.joint(n).range[1] for n in ARM])
    if official and not args.calib:
        # 模型里的 URDF 把 joint1/joint2 镜像了（range 上下界互换且反号），自动纠正
        for k in range(1, 8):
            if k not in official:
                continue
            olo, ohi = official[k]["lower"], official[k]["upper"]
            if (abs(lo[k-1] - olo) > 1e-3 and abs(lo[k-1] + ohi) < 1e-3
                    and abs(hi[k-1] + olo) < 1e-3):
                arm[:, k-1] = -arm[:, k-1]
                lo[k-1], hi[k-1] = -hi[k-1], -lo[k-1]
                print(f"  joint{k}: 模型与官方镜像，已反号")
            lo[k-1], hi[k-1] = max(lo[k-1], olo), min(hi[k-1], ohi)
    over = (arm < lo) | (arm > hi)
    vmax = np.abs(np.diff(arm, axis=0)).max(axis=0) * args.rate
    print(f"轨迹 {len(qpos)} 帧 / {t_src[-1]:.2f} s → 重采样到 {len(t_dst)} 行 @ {args.rate:.0f} Hz")
    print(f"  越限点数 {int(over.sum())}")
    print(f"  最大关节速度 (rad/s): {np.round(vmax, 2).tolist()}")
    if over.any():
        print("  ⚠ 有越限，真机上会被裁掉，先把轨迹收进限位内")

    # --- 手：5 个关节 -> 6 个通道 --------------------------------------- #
    pre = "left_lh_"
    hand = np.zeros((len(t_dst), 6))
    for i, (jn, mx) in enumerate(CH):
        try:
            q = sample(pre + jn)
        except ValueError:                      # 轨迹里没有这个手指关节
            q = np.zeros(len(t_dst))
        hand[:, i] = np.clip(255.0 * (1.0 - q / mx), 0, 255)

    # 被动关节偏差提醒
    for jn in ("thumb_ip", "middle_dip"):
        try:
            q = sample(pre + jn)
            print(f"  {jn}: 轨迹里最大 {np.degrees(np.abs(q).max()):.0f}° "
                  f"（真机被动联动，注意标定 k）")
        except ValueError:
            pass

    out = args.out or os.path.splitext(args.traj)[0] + ".csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + ARM + [f"ch{i+1}" for i in range(6)])
        for k in range(len(t_dst)):
            w.writerow([f"{t_dst[k]:.4f}"] + [f"{v:.4f}" for v in arm[k]] +
                       [f"{v:.1f}" for v in hand[k]])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
