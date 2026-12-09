#!/usr/bin/env python3
"""Put the two pads on the CENTRES of two opposite cube faces.

    python scripts/pinch_center.py
    python scripts/pinch_center.py --yaw 1.0 --spin 120

"One up, one down" means two opposite faces OF THE CUBE, not world up/down.
So this iterates the cube placement until the thumb contact and the middle
contact are both close to the centre of the faces they touch:

    1. close the hand on the (fixture-held) cube
    2. read where each pad touched, in the cube frame
    3. shift the cube by the error, repeat

It also reports which face each pad is on (the axis and sign of the contact),
and renders a close-up with the two contact points marked.
"""
import argparse
import os
import sys

import numpy as np
import mujoco
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from openarm_o6 import OpenArmO6  # noqa: E402
from ik import solve_ik  # noqa: E402
import pinch_vertical as PV  # noqa: E402

SIDE = "left"
PRE = f"{SIDE}_lh_"


def hand_angles(m, s, yaw):
    out = PV.hand_angles(m, s)
    lo, hi = m.joint(f"{PRE}thumb_cmc_yaw").range
    out[f"{PRE}thumb_cmc_yaw"] = lo + (hi - lo) * yaw
    return out


def trial(yaw, spin, cube, half, render=False):
    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
    th = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
    md = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    cq = int(m.jnt_qposadr[m.joint("cube_free").id])
    mg = m.body_mass[cb] * 9.81

    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    m.geom_size[gid, :3] = [half, half, half]

    for n, q in hand_angles(m, 1.0, yaw).items():
        d.qpos[robot._qadr[n]] = q
    mujoco.mj_forward(m, d)
    a_hand = d.xpos[md] - d.xpos[th]
    pp = d.xmat[base].reshape(3, 3).T @ (0.5 * (d.xpos[th] + d.xpos[md]) - d.xpos[base])
    R = PV.hand_R_pointing_axis_up(a_hand, spin)

    d.qpos[cq:cq + 7] = [cube[0], cube[1], cube[2], 1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    def fixture(on):
        if not on:
            d.xfrc_applied[cb, :] = 0.0
            return
        pos = d.xpos[cb]
        d.xfrc_applied[cb, :3] = -PV.FIX_K * (pos - cube) - PV.FIX_C * d.cvel[cb, 3:6]
        d.xfrc_applied[cb, 2] += mg

    q_ik, e_pos, e_rot = solve_ik(robot, SIDE, cube - R @ pp, R, seed=robot.arm(SIDE), iters=1200)
    if e_pos > 0.02:
        return None
    robot.set_arm(SIDE, q_ik)
    for n, q in hand_angles(m, 0.0, yaw).items():
        d.ctrl[act[n]] = q
    for _ in range(180):
        fixture(True)
        robot.step(1)
    n_steps = int(0.7 / m.opt.timestep)
    for i in range(1, n_steps + 1):
        fixture(True)
        for name, q in hand_angles(m, i / n_steps, yaw).items():
            d.ctrl[act[name]] = q
        robot.step(1)
    robot.hold(0.3)

    Rc = d.xmat[cb].reshape(3, 3)
    names = [m.body(i).name for i in range(m.nbody)]
    spots = {}
    for c in range(d.ncon):
        g1, g2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
        if cb not in (g1, g2):
            continue
        og = g2 if g1 == cb else g1
        nm = names[og].replace("left_lh_", "")
        loc = (d.contact[c].pos - d.xpos[cb]) @ Rc * 1000
        spots.setdefault(nm, []).append(loc)

    out = {"spots": {k: np.mean(v, axis=0) for k, v in spots.items()}, "act": act}

    if render:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = cube
        cam.distance = 0.26
        cam.azimuth = 145
        cam.elevation = -8
        r = mujoco.Renderer(m, 640, 800)
        r.update_scene(d, camera=cam)
        img = r.render().copy()
        r.close()

        R_wc = m.cam_mat0[m.camera("grasp").id].reshape(3, 3) @ np.diag([1, -1, -1])
        # use the render camera pose directly
        rcp = cam.lookat + cam.distance * np.array([
            np.cos(np.deg2rad(cam.elevation)) * np.sin(np.deg2rad(cam.azimuth)),
            -np.cos(np.deg2rad(cam.elevation)) * np.cos(np.deg2rad(cam.azimuth)),
            np.sin(np.deg2rad(cam.elevation))])
        f = cam.lookat - rcp
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, f)
        Rc_cam = np.column_stack([right, up, -f])

        drawn = Image.fromarray(img)
        dd = ImageDraw.Draw(drawn)
        for nm, loc in out["spots"].items():
            p_world = d.xpos[cb] + Rc @ (loc / 1000.0)
            q = Rc_cam.T @ (p_world - rcp)
            if q[2] <= 0:
                continue
            u = 400 + 400 * (q[0] / q[2]) / np.tan(np.deg2rad(m.cam_fovy[cam.id] if False else 45) / 2)
            v = 320 - 320 * (q[1] / q[2]) / np.tan(np.deg2rad(45) / 2)
            col = (255, 0, 255) if "thumb" in nm else (0, 255, 255)
            dd.ellipse([u - 6, v - 6, u + 6, v + 6], outline=col, width=2)
            dd.text((u + 8, v - 6), nm.replace("_distal", ""), fill=col)
        drawn.save(os.path.join(SIM, "out", "pinch_center.png"))
        out["image"] = os.path.join(SIM, "out", "pinch_center.png")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube-size", type=float, default=60.0)
    ap.add_argument("--yaw", type=float, default=1.0)
    ap.add_argument("--spin", type=float, default=120.0)
    ap.add_argument("--iters", type=int, default=4)
    args = ap.parse_args()

    half = args.cube_size / 2000.0
    cube = np.array([0.32, 0.08, 0.35 + half + 0.06])
    print(f"cube {args.cube_size:.0f} mm, yaw {args.yaw}, spin {args.spin}")
    print("iterating the cube placement so both pads land on face centres\n")

    for it in range(args.iters):
        res = trial(args.yaw, args.spin, cube, half, render=(it == args.iters - 1))
        if res is None:
            print("  unreachable"); return 1
        spots = res["spots"]
        t = spots.get("thumb_distal")
        md = spots.get("middle_distal")
        if t is None or md is None:
            print("  no two-finger contact:", {k: np.round(v, 0) for k, v in spots.items()})
            return 1
        # which face each pad is on
        def face_of(v):
            i = int(np.argmax(np.abs(v)))
            return f"{'xyz'[i]}{'+' if v[i] > 0 else '-'}"
        err = (t - np.array([0, 0, half * 1000])) + (md - np.array([0, 0, -half * 1000]))
        print(f"  iter {it}: thumb {np.round(t,0)} on {face_of(t)}, "
              f"middle {np.round(md,0)} on {face_of(md)}, residual {np.round(err/2,0)} mm")
        if np.linalg.norm(err / 2) < 3:
            break
        cube = cube - (err / 2) / 1000.0

    print(f"\nfinal cube position {np.round(cube,3)}")
    if "image" in res:
        print("wrote", res["image"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
