#!/usr/bin/env python3
"""Table grasp: thumb + middle pinch a cube on the table and lift it.

    python scripts/pinch_table.py                 # run + report
    python scripts/pinch_table.py --render        # + out/table_pinch_lift.png
    python scripts/pinch_table.py --cube 50 --phi 120

The cube's two gripped faces are perpendicular to the measured tip-to-tip line
(see docs/o6_pinch_geometry.md), the hand is placed by IK, and the lift is a real
servo motion: IK writes qpos, so it is undone before the arm is commanded.

One trap this encodes: calling solve_ik() and then stepping the sim teleports the
arm to the IK solution. Any "lift" that does that drops the cube instantly and
looks like a grip failure.  Restore qpos, then ramp ctrl.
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
import pinch_reach as R  # noqa: E402

PRE = "left_lh_"
TABLE_Z = 0.35


def pose_hand(m, d, yaw, pitch, ip, mcp, dip, others=0.0):
    vals = {f"{PRE}thumb_cmc_yaw": yaw, f"{PRE}thumb_cmc_pitch": pitch, f"{PRE}thumb_ip": ip,
            f"{PRE}middle_mcp_pitch": mcp, f"{PRE}middle_dip": dip}
    for f in ("index", "ring", "pinky"):
        for seg in ("mcp_pitch", "dip"):
            lo, hi = m.joint(f"{PRE}{f}_{seg}").range
            vals[f"{PRE}{f}_{seg}"] = lo + (hi - lo) * others
    for n, q in vals.items():
        j = m.joint(n)
        d.qpos[m.jnt_qposadr[j.id]] = q
        d.ctrl[int(np.where(m.actuator_trnid[:, 0] == j.id)[0][0])] = q


def contacts(m, d):
    cb = m.body("cube").id
    Rc = d.xmat[cb].reshape(3, 3)
    names = [m.body(i).name for i in range(m.nbody)]
    out = {}
    for k in range(d.ncon):
        c = d.contact[k]
        g1, g2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if cb not in (g1, g2):
            continue
        og = g2 if g1 == cb else g1
        out.setdefault(names[og].replace(PRE, ""), []).append(
            Rc.T @ (c.pos - d.xpos[cb]) * 1000)
    return {k: np.mean(v, 0) for k, v in out.items()}


def run(yaw=1.28, pitch=0.28, ip=0.0, mcp=1.12, dip=0.0, phi=90.0, theta=90.0,
        cube=57.0, squeeze=0.15, lift=0.06, render=None):
    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    half = cube / 2000.0
    m.geom_size[m.geom("cube_geom").id, :3] = [half] * 3

    t, mm = R.thumb_tip(yaw, pitch, ip), R.middle_tip(mcp, dip)
    gap = float(np.linalg.norm(t - mm))
    u = (t - mm) / gap
    axis = np.array([np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta)), 0.0])
    Rh = R.axis_angle(axis, np.deg2rad(phi)) @ R._align(u, axis)
    mid = 0.5 * (t + mm) / 1000.0

    cube_c = np.array([0.30, 0.06, TABLE_Z + half])
    q, e, _ = solve_ik(robot, "left", cube_c - Rh @ mid, Rh, seed=robot.arm("left"), iters=700)
    if e > 0.01:
        return None
    robot.set_arm("left", q)

    cq = int(m.jnt_qposadr[m.joint("cube_free").id])
    d.qpos[cq:cq+3] = cube_c
    d.qpos[cq+3:cq+7] = [1, 0, 0, 0]
    d.qvel[:] = 0

    pose_hand(m, d, yaw, pitch, ip, mcp, dip)
    robot.hold(0.5)

    pre = contacts(m, d)
    pose_hand(m, d, *[v * (1 + squeeze) for v in (yaw, pitch, ip, mcp, dip)])
    robot.hold(0.4)

    idx = [m.jnt_qposadr[m.joint(f"openarm_left_joint{k}").id] for k in range(1, 8)]
    hb, cb = m.body(f"{PRE}hand_base_link").id, m.body("cube").id
    cube_before = contacts(m, d)
    shots = []
    if render:
        shots.append(_shot(m, d, cube_c))

    q_now = d.qpos[idx].copy()
    start = cube_c - Rh @ mid
    q1, e1, _ = solve_ik(robot, "left", start + np.array([0, 0, lift]), Rh,
                         seed=q_now, iters=800)
    d.qpos[idx] = q_now                      # undo the IK teleport
    robot.set_arm("left", q_now)
    mujoco.mj_forward(m, d)

    z_h0, z_c0 = d.xpos[hb][2], d.xpos[cb][2]
    n = int(1.2 / m.opt.timestep)
    for i in range(1, n + 1):
        robot.set_arm("left", q_now + (q1 - q_now) * i / n)
        robot.hold(m.opt.timestep)
        if render and i in (n // 3, 2 * n // 3):
            shots.append(_shot(m, d, cube_c))
    robot.hold(0.3)

    rise_h = (d.xpos[hb][2] - z_h0) * 1000
    rise_c = (d.xpos[cb][2] - z_c0) * 1000

    def report(name, spots):
        print(f"  {name}: " + ", ".join(
            f"{k}@{np.round(v,0)}" for k, v in spots.items()))

    print(f"tip gap {gap:.1f} mm, cube {cube:.0f} mm, lift IK {e1*1000:.1f} mm")
    report("contacts before lift", cube_before)
    print(f"hand +{rise_h:.1f} mm, cube +{rise_c:.1f} mm -> "
          f"{'HELD' if rise_c > 20 else 'DROPPED'}")

    if render:
        shots.append(_shot(m, d, cube_c))
        from PIL import Image
        sheet = Image.new("RGB", (640 * len(shots), 700), (255, 255, 255))
        for i, im in enumerate(shots):
            sheet.paste(im, (640 * i, 0))
        sheet.save(render)
        print("wrote", render)
    return dict(rise_c=rise_c, rise_h=rise_h, contacts=cube_before)


def _shot(m, d, cube_c):
    from PIL import Image, ImageDraw
    cb = m.body("cube").id
    rend = mujoco.Renderer(m, 640, 700)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cube_c + np.array([0, 0, 0.02])
    cam.azimuth, cam.elevation, cam.distance = 205, -10, 0.30
    rend.update_scene(d, camera=cam)
    img = Image.fromarray(rend.render().copy())
    dr = ImageDraw.Draw(img)
    dr.text((12, 12), "cube z %.0f mm" % (d.xpos[cb][2] * 1000), fill=(0, 255, 0))
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", type=float, default=57.0)
    ap.add_argument("--phi", type=float, default=90.0)
    ap.add_argument("--theta", type=float, default=90.0)
    ap.add_argument("--squeeze", type=float, default=0.15)
    ap.add_argument("--lift", type=float, default=0.06)
    ap.add_argument("--render", nargs="?", const=os.path.join(SIM, "out", "table_pinch_lift.png"),
                    default=None)
    args = ap.parse_args()
    if run(cube=args.cube, phi=args.phi, theta=args.theta, squeeze=args.squeeze,
           lift=args.lift, render=args.render) is None:
        print("hand pose not reachable by IK")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
