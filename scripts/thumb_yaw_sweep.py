#!/usr/bin/env python3
"""Sweep the thumb abduction (cmc_yaw) for the palm-down table grasp.

The thumb has its own 6th-DOF channel; it was pinned at 0.30 in every earlier
test. Rotating it changes which way the thumb pad faces, which is exactly what
decides whether it lands on a cube face or on an edge.

    python scripts/thumb_yaw_sweep.py                 # yaw x azimuth grid
    python scripts/thumb_yaw_sweep.py --thumb-yaw 0.6 # one value

For every combination it reports where the finger pads land on the cube (local
coordinates; a face-centre contact has one coordinate at +/-half and the other
two near zero) and whether the cube is actually carried.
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

SIDE = "left"
PRE = f"{SIDE}_lh_"
OTHER_FINGERS = ("index", "ring", "pinky")
TABLE_TOP = 0.35
CUBE_XY = (0.30, 0.06)


def build(cube_size):
    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    h = cube_size / 2.0
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    m.geom_size[gid, :3] = [h, h, h]
    m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")] = 0.15 * (cube_size / 0.06) ** 3
    for name in ("face_U", "face_D", "face_R", "face_L", "face_F", "face_B"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if g >= 0:
            m.geom_size[g, :2] = [h - 0.0001, h - 0.0001]
    cq = int(m.jnt_qposadr[m.joint("cube_free").id])
    d.qpos[cq:cq + 3] = [CUBE_XY[0], CUBE_XY[1], TABLE_TOP + h]
    d.qpos[cq + 3:cq + 7] = [1, 0, 0, 0]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    return robot, m, d, np.array([CUBE_XY[0], CUBE_XY[1], TABLE_TOP + h])


def angles(m, s, yaw, others=0.0):
    out = {}
    for j in ("cmc_pitch", "ip"):
        lo, hi = m.joint(f"{PRE}thumb_{j}").range
        out[f"{PRE}thumb_{j}"] = lo + (hi - lo) * s
    for j in ("mcp_pitch", "dip"):
        lo, hi = m.joint(f"{PRE}middle_{j}").range
        out[f"{PRE}middle_{j}"] = lo + (hi - lo) * s
    lo, hi = m.joint(f"{PRE}thumb_cmc_yaw").range
    out[f"{PRE}thumb_cmc_yaw"] = lo + (hi - lo) * yaw
    for f in OTHER_FINGERS:
        for seg in ("mcp_pitch", "dip"):
            n = f"{PRE}{f}_{seg}"
            lo, hi = m.joint(n).range
            out[n] = lo + (hi - lo) * others
    return out


def palm_down_R(az_deg):
    a = np.deg2rad(az_deg)
    z = np.array([np.cos(a), np.sin(a), 0.0])
    x = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, z])


def face_score(local, half):
    """0 = exactly on a face centre, 1 = on a corner."""
    d = np.abs(np.abs(local) - half)
    return float(np.sort(d)[1:].sum() / (2 * half))     # two smallest axes are off


def run(robot, m, d, cube, half, az, yaw, s_close=1.0):
    act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
    th = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
    md = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")

    for n, q in angles(m, s_close, yaw).items():
        d.qpos[robot._qadr[n]] = q
    mujoco.mj_forward(m, d)
    pp = d.xmat[base].reshape(3, 3).T @ (0.5 * (d.xpos[th] + d.xpos[md]) - d.xpos[base])

    R = palm_down_R(az)
    q, e_pos, e_rot = solve_ik(robot, SIDE, cube - R @ pp, R, seed=robot.arm(SIDE), iters=900)
    if e_pos > 0.02:
        return None

    robot.set_arm(SIDE, q)
    for n, qq in angles(m, 0.0, yaw).items():
        d.ctrl[act[n]] = qq
    robot.hold(0.8)

    n_steps = int(0.8 / m.opt.timestep)
    for i in range(1, n_steps + 1):
        for n, qq in angles(m, s_close * i / n_steps, yaw).items():
            d.ctrl[act[n]] = qq
        robot.step(1)
    robot.hold(0.3)

    score, bodies, ncon = [], set(), 0
    for c in range(d.ncon):
        g1, g2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
        if cb not in (g1, g2):
            continue
        og = g2 if g1 == cb else g1
        name = m.body(og).name
        if name == "world":
            continue
        ncon += 1
        bodies.add(name.replace("left_lh_", ""))
        if name.endswith(("thumb_distal", "middle_distal")):
            loc = (d.contact[c].pos - d.xpos[cb]) @ d.xmat[cb].reshape(3, 3) * 1000
            score.append(face_score(loc, half))

    z0 = float(d.xpos[cb][2])
    hb = d.xpos[base].copy()
    off0 = (d.xpos[cb] - d.xpos[base]) @ d.xmat[base].reshape(3, 3) * 1000
    qu, e_up, _ = solve_ik(robot, SIDE, hb + np.array([0, 0, 0.10]), R, seed=robot.arm(SIDE), iters=600)
    robot.set_arm(SIDE, qu)
    robot.hold(1.0)
    drift = float(np.linalg.norm((d.xpos[cb] - d.xpos[base]) @ d.xmat[base].reshape(3, 3) * 1000 - off0))
    rise = (float(d.xpos[cb][2]) - z0) * 1000
    return {"drift": drift, "rise": rise, "score": float(np.mean(score)) if score else 9.9,
            "bodies": sorted(bodies), "held": drift < 5 and rise > 25}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube-size", type=float, default=60.0)
    ap.add_argument("--thumb-yaw", type=float, default=None, help="single yaw, 0..1")
    ap.add_argument("--azimuths", type=float, nargs="*", default=[0, 30, 330])
    args = ap.parse_args()

    half = args.cube_size / 2.0
    yaws = [args.thumb_yaw] if args.thumb_yaw is not None else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    print(f"cube {args.cube_size:.0f} mm, palm down; score 0 = pads on face centres\n")
    best = None
    for yaw in yaws:
        for az in args.azimuths:
            robot, m, d, cube = build(args.cube_size / 1000.0)
            res = run(robot, m, d, cube, half, az, yaw)
            if res is None:
                print(f"  yaw {yaw:.1f} az {az:3.0f}: unreachable")
                continue
            flag = "HELD" if res["held"] else "slip"
            print(f"  yaw {yaw:.1f} az {az:3.0f}: score {res['score']:.2f}  "
                  f"drift {res['drift']:6.1f}  cube +{res['rise']:5.0f} mm  "
                  f"{flag:4s}  {res['bodies']}")
            if best is None or (res["held"], -res["score"]) > (best[0]["held"], -best[0]["score"]):
                best = (res, yaw, az)
    if best:
        print(f"\nbest: yaw {best[1]:.1f}, az {best[2]:.0f}, "
              f"score {best[0]['score']:.2f}, held={best[0]['held']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
