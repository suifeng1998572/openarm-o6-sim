#!/usr/bin/env python3
"""Close-up verification that the two fingers really pinch the cube.

    python scripts/verify_pinch.py
    python scripts/verify_pinch.py --view

Renders the pinch from a short distance (0.28 m) at four moments and prints, for
every contact, the position in the CUBE frame: a genuine pinch shows one hand
part at -half on one axis and the other at +half on the same axis.
"""
import argparse
import os
import sys

import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from openarm_o6 import OpenArmO6  # noqa: E402
from ik import solve_ik  # noqa: E402

SIDE = "left"
PRE = f"{SIDE}_lh_"
OTHER = ("index", "ring", "pinky")
YAW_FRAC = 0.30
FIX_K, FIX_C = 200.0, 6.0
CENTRE = np.array([0.32, 0.10, 0.44])
CUBE = 0.060


def hand_angles(m, s, others=0.0):
    out = {}
    for j in ("cmc_pitch", "ip"):
        lo, hi = m.joint(f"{PRE}thumb_{j}").range
        out[f"{PRE}thumb_{j}"] = lo + (hi - lo) * s
    for j in ("mcp_pitch", "dip"):
        lo, hi = m.joint(f"{PRE}middle_{j}").range
        out[f"{PRE}middle_{j}"] = lo + (hi - lo) * s
    lo, hi = m.joint(f"{PRE}thumb_cmc_yaw").range
    out[f"{PRE}thumb_cmc_yaw"] = lo + (hi - lo) * YAW_FRAC
    for f in OTHER:
        for seg in ("mcp_pitch", "dip"):
            n = f"{PRE}{f}_{seg}"
            lo, hi = m.joint(n).range
            out[n] = lo + (hi - lo) * others
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
    thumb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
    middle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
    cube_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    cube_q = int(m.jnt_qposadr[m.joint("cube_free").id])
    mg = m.body_mass[cube_b] * 9.81
    half = CUBE / 2
    names = [m.body(i).name for i in range(m.nbody)]

    for n, q in hand_angles(m, 1.0).items():
        d.qpos[robot._qadr[n]] = q
    mujoco.mj_forward(m, d)
    pp_local = d.xmat[base].reshape(3, 3).T @ (0.5 * (d.xpos[thumb] + d.xpos[middle]) - d.xpos[base])
    R_home = d.xmat[base].reshape(3, 3).copy()

    # orient the cube so one face normal is the thumb->middle axis, otherwise the
    # pads land on two opposite EDGES (the tips are separated diagonally)
    axis = d.xpos[middle] - d.xpos[thumb]
    axis /= np.linalg.norm(axis)
    tmp = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b = np.cross(axis, tmp); b /= np.linalg.norm(b)
    Rc0 = np.column_stack([axis, b, np.cross(axis, b)])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, Rc0.flatten(order="F"))
    d.qpos[cube_q:cube_q + 7] = [CENTRE[0], CENTRE[1], CENTRE[2],
                                 quat[0], quat[1], quat[2], quat[3]]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    print("pinch axis (world):", np.round(axis, 3))

    def fixture(on):
        if not on:
            d.xfrc_applied[cube_b, :] = 0.0
            return
        pos = d.xpos[cube_b]
        d.xfrc_applied[cube_b, :3] = -FIX_K * (pos - CENTRE) - FIX_C * d.cvel[cube_b, 3:6]
        d.xfrc_applied[cube_b, 2] += mg

    q_ik, e_pos, e_rot = solve_ik(robot, SIDE, CENTRE - R_home @ pp_local, R_home,
                                  seed=robot.arm(SIDE), iters=1200)
    robot.set_arm(SIDE, q_ik)
    for n, q in hand_angles(m, 0.0).items():
        d.ctrl[act[n]] = q
    for _ in range(200):
        fixture(True)
        robot.step(1)
    print(f"IK {e_pos*1000:.1f} mm / {np.degrees(e_rot):.1f} deg")

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CENTRE
    cam.distance = 0.28
    cam.azimuth = 135
    cam.elevation = -12

    frames, labels = [], []
    if args.view:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(m, d)
    else:
        rend = mujoco.Renderer(m, 640, 800)
        viewer = None

    def shot(tag):
        labels.append(tag)
        if viewer:
            viewer.sync()
        else:
            rend.update_scene(d, camera=cam)
            frames.append(rend.render().copy())

    shot("1. open, at the cube")
    n_steps = int(0.7 / m.opt.timestep)
    for i in range(1, n_steps + 1):
        fixture(True)
        for name, q in hand_angles(m, i / n_steps).items():
            d.ctrl[act[name]] = q
        robot.step(1)
        if i == n_steps // 2:
            shot("2. closing")
    for _ in range(60):
        fixture(True)
        robot.step(1)
    shot("3. closed (fixture on)")

    # --- report every contact in the cube frame ---------------------------
    Rc = d.xmat[cube_b].reshape(3, 3)
    print(f"\ncontacts right after closing (cube half = {half*1000:.0f} mm):")
    rows = []
    for c in range(d.ncon):
        g1, g2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
        if cube_b not in (g1, g2):
            continue
        og = g2 if g1 == cube_b else g1
        loc = (d.contact[c].pos - d.xpos[cube_b]) @ Rc * 1000
        rows.append((names[og], loc))
        print(f"   {names[og]:32s} local {np.round(loc,1)}")

    finger_loc = [loc for nm, loc in rows if nm.endswith(("thumb_distal", "middle_distal"))]
    if len(finger_loc) >= 2:
        axes = np.abs(np.array(finger_loc))
        spread = axes.max(axis=0) - axes.min(axis=0)
        print(f"   finger contact spread per axis (mm): {np.round(spread,1)}")
        print("   -> a real pinch spreads along ONE axis and sits at +/-half")

    off0 = (d.xpos[cube_b] - d.xpos[base]) @ d.xmat[base].reshape(3, 3) * 1000
    fixture(False)
    for _ in range(80):
        robot.step(1)
    q_up = robot.arm(SIDE).copy()
    q_up[1] -= 0.40
    robot.set_arm(SIDE, q_up)
    for _ in range(120):
        robot.step(1)
    off1 = (d.xpos[cube_b] - d.xpos[base]) @ d.xmat[base].reshape(3, 3) * 1000
    drift = float(np.linalg.norm(off1 - off0))
    shot("4. lifted")
    print(f"\ndrift under load {drift:.1f} mm -> {'HELD' if drift < 5 else 'SLIPPED'}")

    if args.view:
        print("close the window to exit")
        while viewer.is_running():
            robot.step(1)
            viewer.sync()
        viewer.close()
    else:
        rend.close()
        imgs = [Image.fromarray(f) for f in frames]
        w, h = imgs[0].size
        sheet = Image.new("RGB", (w * len(imgs), h))
        for k, im in enumerate(imgs):
            sheet.paste(im, (k * w, 0))
        out = os.path.join(SIM, "out", "pinch_closeup.png")
        sheet.save(out)
        print("wrote", out, "| frames:", labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
