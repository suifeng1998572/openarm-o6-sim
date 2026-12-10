#!/usr/bin/env python3
"""Open the viewer with the hand joints set to explicit angles.

    python scripts/set_hand_pose.py                       # list the joints
    python scripts/set_hand_pose.py --set thumb_cmc_yaw=1.16 middle_mcp=0.59
    python scripts/set_hand_pose.py --set thumb_cmc_yaw=1.16 middle_mcp=0.59 --cube 57 --close

Why this exists: the real hand takes 6 channels on a 0-255 scale whose mapping to
the 11 URDF joints lives in LinkerHand's firmware, not in any repo here. So the
only faithful way to reproduce a pose from the photo is to type the joint angles
directly and look at it.

Contact points are drawn in the viewer (magenta), so you can see exactly which
face each pad lands on.
"""
import argparse
import os
import sys
import time

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from openarm_o6 import OpenArmO6, hand_joints  # noqa: E402

PRE = "left_lh_"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="*", default=[],
                    help="joint=angle pairs, e.g. thumb_cmc_yaw=1.16 (radians)")
    ap.add_argument("--cube", type=float, default=0.0,
                    help="if >0, put a cube of this edge (mm) in front of the hand")
    ap.add_argument("--close", action="store_true",
                    help="drive the joints with the actuators instead of posing them kinematically")
    args = ap.parse_args()

    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}

    if not args.set:
        print("left hand joints (name, range in rad):")
        for n in hand_joints("left"):
            lo, hi = m.joint(n).range
            short = n.replace(PRE, "")
            print(f"   {short:22s} {lo:5.2f} .. {hi:5.2f}")
        print("\nexample:")
        print("   python scripts/set_hand_pose.py --set thumb_cmc_yaw=1.16 "
              "thumb_cmc_pitch=0.11 thumb_ip=0.21 middle_mcp=0.59 middle_dip=0.53")
        return 0

    want = {}
    joints = hand_joints("left")
    for item in args.set:
        k, v = item.split("=")
        short = k.replace(PRE, "")
        cands = [j for j in joints if j == PRE + short]
        if not cands:                                  # allow "middle_mcp" for "middle_mcp_pitch"
            cands = [j for j in joints if j.replace(PRE, "").startswith(short)]
        if not cands:
            print(f"unknown joint: {short}")
            print("available:", ", ".join(j.replace(PRE, "") for j in joints))
            return 1
        if len(cands) > 1:
            print(f"'{short}' matches several joints: {[c.replace(PRE,'') for c in cands]}")
            return 1
        want[cands[0]] = float(v)

    print("joint angles set (rad / deg):")
    for k, v in want.items():
        lo, hi = m.joint(k).range
        print(f"   {k.replace(PRE,''):22s} {v:5.2f} / {np.degrees(v):6.1f}   (range {lo:.2f}..{hi:.2f})")

    if args.cube > 0:
        half = args.cube / 2000.0
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        m.geom_size[gid, :3] = [half, half, half]
        for name in ("face_U", "face_D", "face_R", "face_L", "face_F", "face_B"):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if g >= 0:
                m.geom_size[g, :2] = [half - 0.0001, half - 0.0001]
        cq = int(m.jnt_qposadr[m.joint("cube_free").id])
        base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
        d.qpos[cq:cq + 7] = [d.xpos[base][0] + 0.09, d.xpos[base][1], d.xpos[base][2], 1, 0, 0, 0]
        mujoco.mj_forward(m, d)

    import mujoco.viewer as mjv
    with mjv.launch_passive(m, d) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
        hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
        viewer.cam.lookat[:] = d.xpos[hand]
        viewer.cam.distance = 0.45
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -10

        if args.close:
            for n, a in act.items():
                if n.replace("act_", "").startswith(PRE) and n.replace("act_", "") in want:
                    jn = n.replace("act_", "")
                    lo, hi = m.joint(jn).range
                    d.ctrl[a] = np.clip(want[jn], lo, hi)
        else:
            for k, v in want.items():
                lo, hi = m.joint(k).range
                d.qpos[robot._qadr[k]] = np.clip(v, lo, hi)
            mujoco.mj_forward(m, d)

        print("\nleft-drag rotate, wheel zoom, close the window to exit", flush=True)
        while viewer.is_running():
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(0.002)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
