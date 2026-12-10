#!/usr/bin/env python3
"""摆臂 + 手的起始姿态，并在窗口里看（不会执行抓取）。

    # 看某个手根位置（单位米），手的三轴欧拉角单位度
    python scripts/set_arm_pose.py --pos 0.15 0.30 0.25 --yaw 0 --pitch 90 --roll 0

    # 只想看数字，不开窗口
    python scripts/set_arm_pose.py --pos 0.15 0.30 0.25 --pitch 90 --check

    # 用"垂落"预设（手指朝下）
    python scripts/set_arm_pose.py --hang 0.12 0.30 0.25

打印 IK 误差和 7 个臂关节角；误差 >10 mm 说明这个位姿这条臂到不了，
换位置或换角度再试。

坐标系：x 向前（远离机器人）、y 向左、z 向上；单位米。
手根 = 手腕法兰中心（模型里的 left_lh_hand_base_link 原点）。
"""
import argparse
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from openarm_o6 import OpenArmO6  # noqa: E402
from ik import solve_ik  # noqa: E402

PRE = "left_lh_"


def rot(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ang = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pos", nargs=3, type=float, metavar=("X", "Y", "Z"),
                    help="手根位置，米，世界坐标")
    ap.add_argument("--hang", nargs=3, type=float, metavar=("X", "Y", "Z"),
                    help="预设：手根在这个位置、手指朝下")
    ap.add_argument("--yaw", type=float, default=0.0, help="绕 z 轴，度")
    ap.add_argument("--pitch", type=float, default=0.0, help="绕 y 轴，度（90 = 手指朝下）")
    ap.add_argument("--roll", type=float, default=0.0, help="绕 x 轴，度")
    ap.add_argument("--check", action="store_true", help="只打印，不开窗口")
    args = ap.parse_args()

    if args.hang:
        pos = np.array(args.hang)
        R = rot([0, 1, 0], 90)
    elif args.pos:
        pos = np.array(args.pos)
        R = rot([0, 0, 1], args.yaw) @ rot([0, 1, 0], args.pitch) @ rot([1, 0, 0], args.roll)
    else:
        ap.error("需要 --pos 或 --hang")

    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    q, err, er = solve_ik(robot, "left", pos, R, seed=robot.arm("left"), iters=1200)
    print(f"目标 手根 {np.round(pos,3)}  姿态误差 {np.degrees(er):.1f}°")
    print(f"IK 位置误差 {err*1000:.1f} mm  {'（可达）' if err < 0.01 else '（到不了，换位姿）'}")
    print("臂关节角（rad）:", np.round(q, 3).tolist())
    robot.set_arm("left", q)
    mujoco.mj_forward(m, d)
    hb = d.xpos[m.body(f"{PRE}hand_base_link").id]
    print(f"实际手根 {np.round(hb,3)}")

    if args.check:
        return 0 if err < 0.01 else 1

    import mujoco.viewer as mjv
    with mjv.launch_passive(m, d) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTSPLIT] = False
        viewer.cam.lookat[:] = pos
        viewer.cam.distance = 0.45
        viewer.cam.azimuth = 205
        viewer.cam.elevation = -12
        print("左键拖旋转、滚轮缩放，关窗口退出", flush=True)
        while viewer.is_running():
            mujoco.mj_step(m, d)
            viewer.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
