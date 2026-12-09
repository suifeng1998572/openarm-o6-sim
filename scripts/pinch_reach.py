#!/usr/bin/env python3
"""Is the O6 hand long enough for a thumb+middle pinch, and where do the pads land?

    python scripts/pinch_reach.py                 # geometry report (no physics)
    python scripts/pinch_reach.py --render        # + a close-up of the closed grip
    python scripts/pinch_reach.py --set yaw=1.28 --render

This settles a question that kept coming up: the previous "the model's fingers are
too short" conclusion came from sweeping ONE joint at a time.  The thumb and middle
tips can actually be brought to 4.5 mm of each other, and a 62 mm tip separation
with the two pads facing each other (164 deg apart) exists:

    yaw 1.28  pitch 0.28  ip 0.00  mcp 1.12  dip 0.00

The catch is the cube: its gripped faces must be perpendicular to the *measured*
tip-to-tip line, not to a world axis.  With the cube axis-aligned the pads land on
edges/corners; with the cube oriented from the tip line they land on the face
centres (measured 7-11 mm from centre on both faces).
"""
import argparse
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

PRE = "left_lh_"

# --- forward kinematics of the two chains (validated against MuJoCo to 0.0000 mm) --
TH_P = [np.array([10.457, -22.975, 30.794]),
        np.array([6.1649, -10.678, -4.891]),
        np.array([0.0, 3.7776, 45.368])]
TH_Q = np.array([0.809835, 0.526479, 0.14107, 0.216995])
MD_P = [np.array([0.52576, -6.34, 102.7]), np.array([-5.2516, 0.0, 36.625])]
TH_TIP = np.array([-2.4, 0.0, 30.6])      # farthest mesh vertex in the thumb distal frame
MD_TIP = np.array([-0.8, 0.0, 22.3])      # same for the middle distal


def _qmat(q):
    w, x, y, z = q
    s = 2.0 / (w*w + x*x + y*y + z*z)
    return np.array([[1-s*(y*y+z*z), s*(x*y-w*z), s*(x*z+w*y)],
                     [s*(x*y+w*z), 1-s*(x*x+z*z), s*(y*z-w*x)],
                     [s*(x*z-w*y), s*(y*z+w*x), 1-s*(x*x+y*y)]])


def axis_angle(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def rot_x(a): return axis_angle([1, 0, 0], a)
def rot_y(a): return axis_angle([0, 1, 0], a)
def rot_z(a): return axis_angle([0, 0, 1], a)


def thumb_tip(yaw, pitch, ip):
    """Tip position in the palm frame, mm."""
    p = TH_P[0] + rot_z(yaw) @ TH_P[1]
    R = rot_z(yaw) @ _qmat(TH_Q) @ rot_x(-pitch)
    p = p + R @ TH_P[2]
    R = R @ rot_x(-ip)
    return p + R @ TH_TIP


def middle_tip(mcp, dip):
    p = MD_P[0] + rot_y(mcp) @ MD_P[1]
    return p + rot_y(mcp + dip) @ MD_TIP


def pad_normals(yaw, pitch, ip, mcp, dip):
    """Unit normals of the two pads (thumb pad faces local +y, middle local +x).

    The two pads are the largest flat facets of the distal collision meshes.
    """
    nt = rot_z(yaw) @ _qmat(TH_Q) @ rot_x(-pitch) @ rot_x(-ip) @ np.array([0.0, 1.0, 0.0])
    nm = rot_y(mcp + dip) @ np.array([1.0, 0.0, 0.0])
    return nt, nm


def pose_hand(m, d, side, yaw, pitch, ip, mcp, dip, others=0.0):
    pre = f"{side}_lh_"
    vals = {pre+"thumb_cmc_yaw": yaw, pre+"thumb_cmc_pitch": pitch, pre+"thumb_ip": ip,
            pre+"middle_mcp_pitch": mcp, pre+"middle_dip": dip}
    for f in ("index", "ring", "pinky"):
        for seg in ("mcp_pitch", "dip"):
            lo, hi = m.joint(pre+f"{f}_{seg}").range
            vals[pre+f"{f}_{seg}"] = lo + (hi - lo) * others
    for n, q in vals.items():
        j = m.joint(n)
        d.qpos[m.jnt_qposadr[j.id]] = q
        d.ctrl[int(np.where(m.actuator_trnid[:, 0] == j.id)[0][0])] = q


def build(yaw, pitch, ip, mcp, dip, phi=90.0, theta=90.0, cube=57.0, squeeze=0.15,
          xml="grasp_cube.xml"):
    """Pose the hand, put the cube between the pads (faces normal to the tip line)."""
    from openarm_o6 import OpenArmO6
    from ik import solve_ik

    robot = OpenArmO6(os.path.join(SIM, "mjcf", xml))
    m, d = robot.model, robot.data
    half = cube / 2000.0
    m.geom_size[m.geom("cube_geom").id, :3] = [half] * 3

    t, mm = thumb_tip(yaw, pitch, ip), middle_tip(mcp, dip)
    gap = float(np.linalg.norm(t - mm))
    u = (t - mm) / gap
    axis = np.array([np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta)), 0.0])
    R = axis_angle(axis, np.deg2rad(phi)) @ _align(u, axis)
    mid = 0.5 * (t + mm) / 1000.0

    cube_c = np.array([0.30, 0.06, 0.35 + half])
    q, e_pos, _ = solve_ik(robot, "left", cube_c - R @ mid, R,
                           seed=robot.arm("left"), iters=700)
    robot.set_arm("left", q)
    pose_hand(m, d, "left", yaw, pitch, ip, mcp, dip)

    cq = int(m.jnt_qposadr[m.joint("cube_free").id])
    d.qpos[cq:cq+3] = cube_c
    d.qpos[cq+3:cq+7] = [1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    for i in range(60):
        robot.hold(m.opt.timestep)
    n = int(0.7 / m.opt.timestep)
    for i in range(1, n + 1):
        f = 1 + squeeze * i / n
        pose_hand(m, d, "left", yaw * f, pitch * f, ip * f, mcp * f, dip * f)
        robot.hold(m.opt.timestep)
    robot.hold(0.3)
    return robot, cube_c, dict(gap=gap, ik=e_pos)


def _align(a, b):
    a = a / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else axis_angle([0, 1, 0], np.pi)
    return axis_angle(v, np.arccos(np.clip(c, -1, 1)))


def contact_report(robot, cube_c, verbose=True):
    m, d = robot.model, robot.data
    cb = m.body("cube").id
    Rc = d.xmat[cb].reshape(3, 3)
    names = [m.body(i).name for i in range(m.nbody)]
    spots = {}
    for k in range(d.ncon):
        c = d.contact[k]
        g1, g2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if cb not in (g1, g2):
            continue
        og = g2 if g1 == cb else g1
        nm = names[og].replace(PRE, "").replace("left_", "")
        spots.setdefault(nm, []).append(Rc.T @ (c.pos - d.xpos[cb]) * 1000)
    out = {k: np.mean(v, axis=0) for k, v in spots.items()}
    if verbose:
        half = 28.5
        for k, v in out.items():
            i = int(np.argmax(np.abs(v)))
            face = f"{'xyz'[i]}{'+' if v[i] > 0 else '-'}"
            off = float(np.linalg.norm(np.delete(v, i)))
            print(f"   {k:16s} face {face:2s}  pos {np.round(v,1)}  {off:5.1f} mm off centre")
    return out


def render(robot, cube_c, path):
    from PIL import Image, ImageDraw
    m, d = robot.model, robot.data
    cb = m.body("cube").id
    names = [m.body(i).name for i in range(m.nbody)]
    hits = []
    for k in range(d.ncon):
        c = d.contact[k]
        g1, g2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if cb not in (g1, g2):
            continue
        og = g2 if g1 == cb else g1
        hits.append((names[og].replace(PRE, ""), c.pos.copy()))
    rend = mujoco.Renderer(m, 640, 700)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cube_c
    imgs = []
    for az, el, dist in ((150, -12, 0.22), (250, -5, 0.22), (200, -60, 0.22)):
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        rend.update_scene(d, camera=cam)
        im = Image.fromarray(rend.render().copy())
        dr = ImageDraw.Draw(im)
        rcp = cam.lookat + cam.distance * np.array([
            np.cos(np.deg2rad(el)) * np.sin(np.deg2rad(az)),
            -np.cos(np.deg2rad(el)) * np.cos(np.deg2rad(az)),
            np.sin(np.deg2rad(el))])
        f = cam.lookat - rcp
        f /= np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, f)
        Rc = np.column_stack([right, up, -f])
        for nm, p in hits:
            q = Rc.T @ (p - rcp)
            if q[2] <= 0:
                continue
            uu = 320 + 320 * (q[0] / q[2]) / np.tan(np.deg2rad(45) / 2)
            vv = 350 - 350 * (q[1] / q[2]) / np.tan(np.deg2rad(45) / 2)
            col = (255, 0, 255) if "thumb" in nm else (
                (0, 255, 255) if "middle" in nm else (255, 255, 0))
            dr.ellipse([uu-5, vv-5, uu+5, vv+5], outline=col, width=3)
        imgs.append(im)
    sheet = Image.new("RGB", (640 * len(imgs), 700), (255, 255, 255))
    for i, im in enumerate(imgs):
        sheet.paste(im, (640 * i, 0))
    sheet.save(path)
    print("wrote", path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaw", type=float, default=1.28)
    ap.add_argument("--pitch", type=float, default=0.28)
    ap.add_argument("--ip", type=float, default=0.0)
    ap.add_argument("--mcp", type=float, default=1.12)
    ap.add_argument("--dip", type=float, default=0.0)
    ap.add_argument("--phi", type=float, default=90.0, help="hand roll about the pinch axis")
    ap.add_argument("--cube", type=float, default=57.0)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    t = thumb_tip(args.yaw, args.pitch, args.ip)
    mm = middle_tip(args.mcp, args.dip)
    nt, nm = pad_normals(args.yaw, args.pitch, args.ip, args.mcp, args.dip)
    d = t - mm
    gap = float(np.linalg.norm(d))
    u = d / gap
    print(f"thumb tip  {np.round(t,1)} mm   pad normal {np.round(nt,2)}")
    print(f"middle tip {np.round(mm,1)} mm   pad normal {np.round(nm,2)}")
    print(f"tip separation {gap:.1f} mm,  pads {180-np.degrees(np.arccos(np.clip(nt@nm,-1,1))):.0f} deg apart,"
          f"  tip line {np.degrees(np.arccos(np.clip(u@nm,-1,1))):.1f} deg off the middle pad normal")

    g = np.arange(0, 1.61, 0.2)
    dists = [np.linalg.norm(thumb_tip(a, p, i) - middle_tip(m, dd))
             for a in g for p in g for i in g for m in g for dd in g]
    print(f"\ncoarse 5-D sweep: min |tip| = {min(dists):.1f} mm, max = {max(dists):.1f} mm")
    print("  -> the hand can close far past a 57 mm cube; length is not the limit")

    if not args.render:
        return 0
    robot, cube_c, info = build(args.yaw, args.pitch, args.ip, args.mcp, args.dip,
                                phi=args.phi, cube=args.cube)
    print(f"\ncube {args.cube:.0f} mm, IK {info['ik']*1000:.1f} mm; contacts (cube frame):")
    contact_report(robot, cube_c)
    render(robot, cube_c, os.path.join(SIM, "out", "pinch_facecentre.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
