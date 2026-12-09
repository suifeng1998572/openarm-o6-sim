#!/usr/bin/env python3
"""Pinch a cube that is lying on the table, palm facing DOWN.

    python scripts/table_pinch.py                 # sweep every finger azimuth
    python scripts/table_pinch.py --azimuth 90    # only one approach
    python scripts/table_pinch.py --view          # watch the best one

The pinch itself is the verified two-finger one: thumb and middle press the two
opposite faces at their centres.  The new variable is the approach: the palm
normal points at the table (-z) and the fingers point sideways, so the hand has
to come in from above with the wrist in a valid pose.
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
YAW_FRAC = 0.30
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
    for f in OTHER_FINGERS:
        for seg in ("mcp_pitch", "dip"):
            n = f"{PRE}{f}_{seg}"
            lo, hi = m.joint(n).range
            out[n] = lo + (hi - lo) * others
    return out


def command(m, d, act, s, others=0.0):
    for n, q in hand_angles(m, s, others).items():
        d.ctrl[act[n]] = q


def palm_down_R(az_deg):
    """Columns are the hand's x (palm normal), y, z (finger direction) in world.

    Palm normal points at the floor; the finger direction is horizontal, rotated
    by az_deg about the vertical.
    """
    a = np.deg2rad(az_deg)
    z = np.array([np.cos(a), np.sin(a), 0.0])       # finger direction (horizontal)
    x = np.array([0.0, 0.0, -1.0])                  # palm normal, pointing down
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, z])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube-size", type=float, default=60.0, help="cube edge, mm")
    ap.add_argument("--azimuth", type=float, default=None, help="single approach angle")
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    robot, m, d, cube = build(args.cube_size / 1000.0)
    act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
    thumb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
    middle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
    cube_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    names = [m.body(i).name for i in range(m.nbody)]

    # pinch point in the hand frame at full closure
    for n, q in hand_angles(m, 1.0).items():
        d.qpos[robot._qadr[n]] = q
    mujoco.mj_forward(m, d)
    pp_local = d.xmat[base].reshape(3, 3).T @ (0.5 * (d.xpos[thumb] + d.xpos[middle]) - d.xpos[base])
    print(f"cube {args.cube_size:.0f} mm on the table at {np.round(cube, 3)}")
    print(f"pinch point in hand frame {np.round(pp_local*1000, 1)} mm")
    print("\npalm-down approach sweep (IK error at the cube, then a grasp test)\n")

    az_list = [args.azimuth] if args.azimuth is not None else list(range(0, 360, 30))
    rows = []
    for az in az_list:
        R = palm_down_R(az)
        target = cube - R @ pp_local
        q, e_pos, e_rot = solve_ik(robot, SIDE, target, R, seed=robot.arm(SIDE), iters=900)
        err = e_pos * 1000
        rot = np.degrees(e_rot)
        reachable = err < 20 and rot < 20
        note = ""
        if reachable:
            robot.set_arm(SIDE, q)
            command(m, d, act, 0.0)
            robot.hold(0.8)
            n = int(0.8 / m.opt.timestep)
            for i in range(1, n + 1):
                command(m, d, act, 1.0 * i / n)
                robot.step(1)
            robot.hold(0.3)
            hits = {}
            for c in range(d.ncon):
                b1, b2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
                if cube_b in (b1, b2):
                    other = b2 if b1 == cube_b else b1
                    hits[names[other]] = hits.get(names[other], 0) + 1
            off0 = (d.xpos[cube_b] - d.xpos[base]) @ d.xmat[base].reshape(3, 3) * 1000
            z_before = float(d.xpos[cube_b][2])
            hand_before = d.xpos[base].copy()
            # lift: move the hand straight up 10 cm, keeping the orientation
            target_up = hand_before + np.array([0.0, 0.0, 0.10])
            q_up, e_up, _ = solve_ik(robot, SIDE, target_up, R, seed=robot.arm(SIDE), iters=600)
            robot.set_arm(SIDE, q_up)
            robot.hold(1.0)
            off1 = (d.xpos[cube_b] - d.xpos[base]) @ d.xmat[base].reshape(3, 3) * 1000
            drift = float(np.linalg.norm(off1 - off0))
            hand_rise = (d.xpos[base][2] - hand_before[2]) * 1000
            cube_rise = (float(d.xpos[cube_b][2]) - z_before) * 1000
            note = (f"contacts {sorted(hits)}\n"
                    f"              drift {drift:5.1f} mm  hand +{hand_rise:5.0f} mm  "
                    f"cube +{cube_rise:5.0f} mm  -> "
                    f"{'HELD' if drift < 5 and cube_rise > 30 else 'SLIP'}")
            # reset the scene for the next azimuth
            robot2, m2, d2, _ = build(args.cube_size / 1000.0)
            robot, m, d = robot2, m2, d2
            base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
            thumb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
            middle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
            cube_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
            names = [m.body(i).name for i in range(m.nbody)]
            act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
            for n, q in hand_angles(m, 1.0).items():
                d.qpos[robot._qadr[n]] = q
            mujoco.mj_forward(m, d)
        print(f"  az {az:3.0f} deg: IK {err:6.1f} mm, rot {rot:5.1f} deg  "
              f"{'reachable' if reachable else 'unreachable'}  {note}")
        rows.append((az, err, reachable))

    good = [r for r in rows if r[2]]
    print(f"\n{len(good)}/{len(rows)} palm-down approaches reach the cube")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
