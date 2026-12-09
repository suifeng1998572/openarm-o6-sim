#!/usr/bin/env python3
"""Two-finger pinch demo: thumb + middle press the two opposite faces of a cube
at their centres, and the cube is carried up.

    python scripts/pinch_demo.py                 # 57 mm cube
    python scripts/pinch_demo.py --cube-size 45
    python scripts/pinch_demo.py --view          # watch it live

The cube is held by a compliant fixture (a spring with gravity compensation)
until the fingers press it, then the fixture is switched off: from that moment
the cube's weight is carried by the two fingertips alone.  This is the same test
used to verify the pinch in the report (drift 2.2 mm), now with the other three
fingers extended so ONLY the thumb and the middle finger touch the cube.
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

SIDE = "left"
PRE = f"{SIDE}_lh_"
OTHER_FINGERS = ("index", "ring", "pinky")
YAW_FRAC = 0.30
FIX_K, FIX_C = 200.0, 6.0


class Pinch:
    def __init__(self, cube_size, others=0.0):
        self.robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
        self.m, self.d = self.robot.model, self.robot.data
        self.cube_size = cube_size
        self.others = others
        self.act = {self.m.joint(self.m.actuator_trnid[i, 0]).name: i for i in range(self.m.nu)}
        self.thumb = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
        self.middle = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
        self.base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
        self.cube = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self._resize_cube(cube_size)

    def _resize_cube(self, size):
        m = self.m
        h = size / 2.0
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        m.geom_size[gid, :3] = [h, h, h]
        mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_marker")
        if mid >= 0:
            m.geom_size[mid, :3] = [h * 0.83, h * 0.83, 0.0006]
            m.geom_pos[mid, 2] = h + 0.0006
        m.body_mass[self.cube] = 0.15 * (size / 0.06) ** 3

    def _angles(self, s):
        out = {}
        for j in ("cmc_pitch", "ip"):
            lo, hi = self.m.joint(f"{PRE}thumb_{j}").range
            out[f"{PRE}thumb_{j}"] = lo + (hi - lo) * s
        for j in ("mcp_pitch", "dip"):
            lo, hi = self.m.joint(f"{PRE}middle_{j}").range
            out[f"{PRE}middle_{j}"] = lo + (hi - lo) * s
        lo, hi = self.m.joint(f"{PRE}thumb_cmc_yaw").range
        out[f"{PRE}thumb_cmc_yaw"] = lo + (hi - lo) * YAW_FRAC
        for f in OTHER_FINGERS:
            for seg in ("mcp_pitch", "dip"):
                n = f"{PRE}{f}_{seg}"
                lo, hi = self.m.joint(n).range
                out[n] = lo + (hi - lo) * self.others
        return out

    def pose(self, s):
        for n, q in self._angles(s).items():
            self.d.qpos[self.robot._qadr[n]] = q
        mujoco.mj_forward(self.m, self.d)

    def command(self, s):
        for n, q in self._angles(s).items():
            self.d.ctrl[self.act[n]] = q

    def tip_gap(self):
        return float(np.linalg.norm(self.d.xpos[self.middle] - self.d.xpos[self.thumb]))

    def solve_flexion(self, ratio=0.99):
        target = self.cube_size * ratio
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            self.pose(mid)
            if self.tip_gap() > target:
                lo = mid
            else:
                hi = mid
        s = 0.5 * (lo + hi)
        self.pose(s)
        return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube-size", type=float, default=57.0, help="cube edge, mm")
    ap.add_argument("--view", action="store_true", help="watch in the MuJoCo viewer")
    args = ap.parse_args()

    p = Pinch(args.cube_size / 1000.0)
    m, d = p.m, p.d
    mg = m.body_mass[p.cube] * 9.81

    # pinch pose, press point, and the face-normal axis through it
    s = 1.0                       # full-close command; the cube blocks the fingers
    p.pose(s)
    pt, pm = d.xpos[p.thumb].copy(), d.xpos[p.middle].copy()
    centre = 0.5 * (pt + pm)
    axis = (pm - pt) / np.linalg.norm(pm - pt)
    print(f"cube {args.cube_size:.0f} mm | flexion {s:.3f} | free tip gap {p.tip_gap()*1000:.1f} mm")
    print(f"press point {np.round(centre,4)} | face axis {np.round(axis,3)}")

    # open hand
    p.command(0.0)
    for _ in range(120):
        p.robot.step(1)

    # put the cube between the tips, one face normal along the pinch axis
    tmp = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b = np.cross(axis, tmp)
    b /= np.linalg.norm(b)
    Rc = np.column_stack([axis, b, np.cross(axis, b)])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, Rc.flatten(order="F"))
    qadr = int(m.jnt_qposadr[m.joint("cube_free").id])
    dof = int(m.jnt_dofadr[m.joint("cube_free").id])
    d.qpos[qadr:qadr + 7] = [centre[0], centre[1], centre[2], quat[0], quat[1], quat[2], quat[3]]
    d.qvel[dof:dof + 6] = 0
    mujoco.mj_forward(m, d)
    target = centre.copy()

    names = [m.body(i).name for i in range(m.nbody)]

    def contacts():
        hits = {}
        for c in range(d.ncon):
            b1, b2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
            if p.cube in (b1, b2):
                other = b2 if b1 == p.cube else b1
                hits[names[other]] = hits.get(names[other], 0) + 1
        return hits

    def offset():
        return (d.xpos[p.cube] - d.xpos[p.base]) @ d.xmat[p.base].reshape(3, 3) * 1000

    def fixture(on):
        if not on:
            d.xfrc_applied[p.cube, :] = 0.0
            return
        pos = d.xpos[p.cube]
        d.xfrc_applied[p.cube, :3] = -FIX_K * (pos - target) - FIX_C * d.cvel[p.cube, 3:6]
        d.xfrc_applied[p.cube, 2] += mg

    frames, viewer = [], None
    if args.view:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(m, d)
    else:
        from PIL import Image  # noqa: F401
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = centre
        cam.distance = 0.38
        cam.azimuth = 120
        cam.elevation = -8
        rend = mujoco.Renderer(m, 640, 800)

        def shot():
            rend.update_scene(d, camera=cam)
            frames.append(rend.render().copy())

        shot()

    # close only thumb + middle while the fixture holds the cube
    n = int(0.7 / m.opt.timestep)
    for i in range(1, n + 1):
        fixture(True)
        p.command(s * i / n)
        p.robot.step(1)
        if viewer:
            viewer.sync()
        elif i % 90 == 0:
            shot()
    p.robot.hold(0.3)
    hits = contacts()
    print(f"  pressed: contacts {hits}")

    # release the fixture: the two fingers must now carry the cube's weight
    fixture(False)
    p.robot.hold(0.4)
    off0 = offset()

    q_up = p.robot.arm(SIDE).copy()
    q_up[1] -= 0.40
    p.robot.set_arm(SIDE, q_up)
    for _ in range(60):
        p.robot.step(1)
        if viewer:
            viewer.sync()
    p.robot.hold(0.5)
    off1 = offset()
    if not args.view:
        shot()

    drift = float(np.linalg.norm(off1 - off0))
    print(f"  after release {np.round(off0,1)} mm -> after lift {np.round(off1,1)} mm")
    print(f"\ndrift under load {drift:.1f} mm -> {'HELD' if drift < 5 else 'SLIPPED'}")
    allowed = {f"{PRE}thumb_distal", f"{PRE}thumb_metacarpals", f"{PRE}middle_distal",
               f"{PRE}middle_proximal", "world"}
    print("touching bodies:", sorted(hits))
    print("only thumb+middle:", set(hits) <= allowed)

    if args.view:
        print("\nclose the window to exit")
        while viewer.is_running():
            p.robot.step(1)
            viewer.sync()
        viewer.close()
    else:
        rend.close()
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        w, hh = imgs[0].size
        sheet = Image.new("RGB", (w * len(imgs), hh))
        for k, im in enumerate(imgs):
            sheet.paste(im, (k * w, 0))
        tag = int(args.cube_size)
        out = os.path.join(SIM, "out", f"pinch_demo_{tag}mm.png")
        gif = os.path.join(SIM, "out", f"pinch_demo_{tag}mm.gif")
        sheet.save(out)
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=400, loop=0)
        print("\nwrote", out)
        print("wrote", gif)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
