#!/usr/bin/env python3
"""Search hand configuration + orientation so both pads land on face CENTRES.

    python scripts/pinch_search.py
    python scripts/pinch_search.py --quick

Score per candidate = how far each pad contact is from the centre of the face it
touches (in the cube frame) + penalties for palm contact or wrong face.

The hand has spare DOF that earlier attempts never used together: thumb flexion,
thumb abduction (cmc_yaw), middle flexion and the hand's roll about the pinch
axis. Fixing the cube and searching the hand is the right way round, because the
cube placement follows from the closed hand's pinch point.
"""
import argparse
import itertools
import os
import sys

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
CUBE = 0.060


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


def evaluate(thumb, mid, yaw, spin, render=False):
    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
    th = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
    md = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    cq = int(m.jnt_qposadr[m.joint("cube_free").id])
    mg = m.body_mass[cb] * 9.81
    half = CUBE / 2
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    m.geom_size[gid, :3] = [half, half, half]

    for n, q in angles(m, thumb, mid, yaw).items():
        d.qpos[robot._qadr[n]] = q
    mujoco.mj_forward(m, d)
    a_hand = d.xpos[md] - d.xpos[th]
    pp = d.xmat[base].reshape(3, 3).T @ (0.5 * (d.xpos[th] + d.xpos[md]) - d.xpos[base])
    R = PV.hand_R_pointing_axis_up(a_hand, spin)
    centre = np.array([0.32, 0.08, 0.44])

    d.qpos[cq:cq + 7] = [centre[0], centre[1], centre[2], 1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    def fixture(on):
        if not on:
            d.xfrc_applied[cb, :] = 0.0
            return
        pos = d.xpos[cb]
        d.xfrc_applied[cb, :3] = -FIX_K * (pos - centre) - FIX_C * d.cvel[cb, 3:6]
        d.xfrc_applied[cb, 2] += mg

    q_ik, e_pos, e_rot = solve_ik(robot, SIDE, centre - R @ pp, R, seed=robot.arm(SIDE), iters=900)
    if e_pos > 0.02:
        return None
    robot.set_arm(SIDE, q_ik)
    for n, q in angles(m, thumb, mid, yaw, 0.0).items():
        d.ctrl[act[n]] = q
    for _ in range(160):
        fixture(True)
        robot.step(1)
    n_steps = int(0.7 / m.opt.timestep)
    for i in range(1, n_steps + 1):
        fixture(True)
        for name, q in angles(m, thumb * i / n_steps, mid * i / n_steps, yaw).items():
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
        spots.setdefault(nm, []).append((d.contact[c].pos - d.xpos[cb]) @ Rc * 1000)

    t = np.mean(spots["thumb_distal"], axis=0) if "thumb_distal" in spots else None
    md_ = np.mean(spots["middle_distal"], axis=0) if "middle_distal" in spots else None
    palm = "hand_base_link" in spots or "hand_base_link_geom0" in spots
    if t is None or md_ is None:
        return {"score": 999, "t": t, "m": md_, "palm": palm}

    # which axis is the pinch along, and how far each pad is from that face's centre
    k = int(np.argmax(np.abs(t - md_)))
    t_in = [abs(t[i]) for i in range(3) if i != k]
    m_in = [abs(md_[i]) for i in range(3) if i != k]
    score = sum(t_in) + sum(m_in) + (30 if palm else 0)
    return {"score": score, "t": t, "m": md_, "palm": palm, "axis": "xyz"[k]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    thumbs = (0.8, 1.0) if args.quick else (0.6, 0.8, 1.0)
    mids = (0.8, 1.0) if args.quick else (0.6, 0.8, 1.0)
    yaws = (0.4, 1.0) if args.quick else (0.2, 0.4, 0.7, 1.0)
    spins = (0, 120, 240) if args.quick else (0, 60, 120, 180, 240, 300)

    best = None
    total = len(thumbs) * len(mids) * len(yaws) * len(spins)
    print(f"searching {total} combinations (score = in-face offset of both pads)\n")
    for thumb, mid, yaw, spin in itertools.product(thumbs, mids, yaws, spins):
        r = evaluate(thumb, mid, yaw, spin)
        if r is None:
            continue
        if r["score"] < 900 and (best is None or r["score"] < best["score"]):
            best = dict(r, thumb=thumb, mid=mid, yaw=yaw, spin=spin)
            print(f"  thumb {thumb:.1f} mid {mid:.1f} yaw {yaw:.1f} spin {spin:3.0f}: "
                  f"score {r['score']:5.1f}  T {np.round(r['t'],0)}  M {np.round(r['m'],0)}  "
                  f"palm {r['palm']}  axis {r['axis']}")

    if best is None:
        print("\nno candidate produced a two-finger contact -- the pose search needs a wider net")
        return 1
    print(f"\nBEST: thumb {best['thumb']}, mid {best['mid']}, yaw {best['yaw']}, "
          f"spin {best['spin']}  -> score {best['score']:.1f}")
    print(f"  thumb contact {np.round(best['t'],1)}  middle {np.round(best['m'],1)} "
          f"(half = {CUBE*500:.0f} mm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
