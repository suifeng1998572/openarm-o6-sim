#!/usr/bin/env python3
"""Open the viewer at the best pinch configuration so you can inspect it by hand.

    python scripts/watch_pinch.py
    python scripts/watch_pinch.py --thumb 0.6 --mid 0.8 --yaw 0.6 --spin 120
    python scripts/watch_pinch.py --open-only      # stop before closing the hand

What you see: the hand comes to the cube, then the thumb and the middle finger
close on it. Rotate with the left mouse button, zoom with the wheel, close the
window to exit. The console prints which body touches the cube and where, in the
cube's own frame, so you can check "is the pad on the face or on an edge".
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

from openarm_o6 import OpenArmO6  # noqa: E402
from ik import solve_ik  # noqa: E402
import pinch_vertical as PV  # noqa: E402

SIDE = "left"
PRE = f"{SIDE}_lh_"
OTHER = ("index", "ring", "pinky")
FIX_K, FIX_C = 200.0, 6.0


def angles(m, thumb, mid, yaw, others=0.0):
    out = {}
    for j in ("cmc_pitch", "ip"):
        lo, hi = m.joint(f"{PRE}thumb_{j}").range
        out[f"{PRE}thumb_{j}"] = lo + (hi - lo) * thumb
    for j in ("mcp_pitch", "dip"):
        lo, hi = m.joint(f"{PRE}middle_{j}").range
        out[f"{PRE}middle_{j}"] = lo + (hi - lo) * mid
    lo, hi = m.joint(f"{PRE}thumb_cmc_yaw").range
    out[f"{PRE}thumb_cmc_yaw"] = lo + (hi - lo) * yaw
    for f in OTHER:
        for seg in ("mcp_pitch", "dip"):
            n = f"{PRE}{f}_{seg}"
            lo, hi = m.joint(n).range
            out[n] = lo + (hi - lo) * others
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thumb", type=float, default=0.8)
    ap.add_argument("--mid", type=float, default=1.0)
    ap.add_argument("--yaw", type=float, default=1.0)
    ap.add_argument("--spin", type=float, default=180.0)
    ap.add_argument("--cube-size", type=float, default=60.0)
    ap.add_argument("--open-only", action="store_true",
                    help="only move the arm to the pose; do not close the fingers")
    args = ap.parse_args()

    import mujoco.viewer

    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
    th = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
    md = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    cq = int(m.jnt_qposadr[m.joint("cube_free").id])
    half = args.cube_size / 2000.0
    mg0 = m.body_mass[cb] * 9.81

    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    m.geom_size[gid, :3] = [half, half, half]
    for name in ("face_U", "face_D", "face_R", "face_L", "face_F", "face_B"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if g >= 0:
            m.geom_size[g, :2] = [half - 0.0001, half - 0.0001]
    m.body_mass[cb] = 0.15 * (args.cube_size / 60.0) ** 3

    for n, q in angles(m, args.thumb, args.mid, args.yaw).items():
        d.qpos[robot._qadr[n]] = q
    mujoco.mj_forward(m, d)
    a_hand = d.xpos[md] - d.xpos[th]
    pp = d.xmat[base].reshape(3, 3).T @ (0.5 * (d.xpos[th] + d.xpos[md]) - d.xpos[base])
    R = PV.hand_R_pointing_axis_up(a_hand, args.spin)
    centre = np.array([0.32, 0.08, 0.44])

    d.qpos[cq:cq + 7] = [centre[0], centre[1], centre[2], 1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    q_ik, e_pos, e_rot = solve_ik(robot, SIDE, centre - R @ pp, R, seed=robot.arm(SIDE), iters=1200)
    print(f"IK {e_pos*1000:.1f} mm / {np.degrees(e_rot):.1f} deg")
    if e_pos > 0.02:
        print("unreachable -- try another --spin")
        return 1
    robot.set_arm(SIDE, q_ik)
    for n, q in angles(m, args.thumb, args.mid, args.yaw, 0.0).items():
        d.ctrl[act[n]] = q

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
        viewer.cam.lookat[:] = centre
        viewer.cam.distance = 0.45
        viewer.cam.azimuth = 150
        viewer.cam.elevation = -5

        def step(n=1, hold=False):
            for _ in range(n):
                if hold:                     # keep the cube in place while the hand closes
                    pos = d.xpos[cb]
                    d.xfrc_applied[cb, :3] = -FIX_K * (pos - centre) - FIX_C * d.cvel[cb, 3:6]
                    d.xfrc_applied[cb, 2] += m.body_mass[cb] * 9.81
                mujoco.mj_step(m, d)
                viewer.sync()

        print("moving to the pose ...", flush=True)
        for _ in range(200):
            if not viewer.is_running():
                return 0
            step(1, hold=True)

        if not args.open_only:
            print("closing thumb + middle ...", flush=True)
            n_steps = int(0.8 / m.opt.timestep)
            for i in range(1, n_steps + 1):
                if not viewer.is_running():
                    return 0
                for name, q in angles(m, args.thumb * i / n_steps,
                                      args.mid * i / n_steps, args.yaw).items():
                    d.ctrl[act[name]] = q
                step(1, hold=True)

        d.xfrc_applied[cb, :] = 0.0
        Rc = d.xmat[cb].reshape(3, 3)
        names = [m.body(i).name for i in range(m.nbody)]
        print(f"\ncontacts (cube frame, half = {half*1000:.0f} mm):", flush=True)
        for c in range(d.ncon):
            g1, g2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
            if cb not in (g1, g2):
                continue
            og = g2 if g1 == cb else g1
            loc = (d.contact[c].pos - d.xpos[cb]) @ Rc * 1000
            print(f"   {names[og]:32s} {np.round(loc,1)}")
        print("\nrotate with the left mouse button, wheel to zoom, close the window to exit")

        while viewer.is_running():
            mujoco.mj_step(m, d)
            viewer.sync()
            time.sleep(0.002)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
