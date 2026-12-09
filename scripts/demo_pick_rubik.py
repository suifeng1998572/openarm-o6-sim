#!/usr/bin/env python3
"""End-to-end demo: see the cube, read its colours, pinch it, lift it.

    python scripts/demo_pick_rubik.py                  # 50 mm cube, random yaw
    python scripts/demo_pick_rubik.py --cube-size 57 --seed 3
    python scripts/demo_pick_rubik.py --view

Chain (every hop is a verified piece):
  1. render the grasp camera
  2. ArUco -> solvePnP -> cube pose in the base frame   (0.7 mm class)
  3. project the 9 sticker centres of each visible side face USING THE DETECTED
     POSE (not the simulator's ground truth) and classify the colours
  4. IK the hand so the pinch point lands on the detected centre
  5. close only thumb + middle, release the compliant fixture, lift
  6. report pose error, colour accuracy and the drift under load

The cube is presented in the air by a compliant fixture, because that is the
configuration in which the two-finger pinch is verified to hold; the palm-down
table grasp did not work with this hand model (see report section 18-20).
"""
import argparse
import colorsys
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
from aruco_marker import (ArucoLocator, MARKER_SIZE, camera_intrinsics,  # noqa: E402
                          pose_in_base)

SIDE = "left"
PRE = f"{SIDE}_lh_"
OTHER_FINGERS = ("index", "ring", "pinky")
YAW_FRAC = 0.30
FIX_K, FIX_C = 200.0, 6.0
W, H = 900, 640
# face texture u/v axes (same convention as the MJCF face geoms)
FACE_UV = {
    "U": ((1, 0, 0), (0, 1, 0)),
    "D": ((1, 0, 0), (0, 1, 0)),
    "R": ((0, 0, -1), (0, 1, 0)),
    "L": ((0, 0, 1), (0, 1, 0)),
    "F": ((1, 0, 0), (0, 0, -1)),
    "B": ((1, 0, 0), (0, 0, 1)),
}
FACES = {  # face -> (normal in cube frame)
    "U": np.array([0, 0, 1.0]), "D": np.array([0, 0, -1.0]),
    "R": np.array([1.0, 0, 0]), "L": np.array([-1.0, 0, 0]),
    "F": np.array([0, 1.0, 0]), "B": np.array([0, -1.0, 0]),
}
COLOR_REF = {
    "white": (238, 238, 235), "yellow": (250, 205, 15), "red": (185, 25, 25),
    "orange": (240, 120, 20), "green": (15, 150, 60), "blue": (15, 60, 175),
}


def classify(rgb):
    r, g, b = [v / 255.0 for v in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hd = h * 360.0
    if s < 0.22:
        return "white"
    if 35 <= hd < 70:
        return "yellow"
    if hd < 12 or hd >= 345:
        return "red"
    if 12 <= hd < 35:
        return "orange"
    if 70 <= hd < 170:
        return "green"
    if 170 <= hd < 270:
        return "blue"
    return "?"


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube-size", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cube_size = args.cube_size / 1000.0
    half = cube_size / 2

    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    act = {m.joint(m.actuator_trnid[i, 0]).name: i for i in range(m.nu)}
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}hand_base_link")
    thumb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}thumb_distal")
    middle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{PRE}middle_distal")
    cube_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    cube_q = int(m.jnt_qposadr[m.joint("cube_free").id])
    cube_dof = int(m.jnt_dofadr[m.joint("cube_free").id])
    mg = m.body_mass[cube_b] * 9.81

    # size the cube everywhere it matters
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    m.geom_size[gid, :3] = [half, half, half]
    for name in ("face_U", "face_D", "face_R", "face_L", "face_F", "face_B"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if g >= 0:
            m.geom_size[g, :2] = [half - 0.0001, half - 0.0001]
    mk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube_marker")
    m.geom_size[mk, :3] = [half * 0.83, half * 0.83, 0.0006]
    m.geom_pos[mk, 2] = half + 0.002   # clear of the sticker face geom
    m.body_mass[cube_b] = 0.15 * (cube_size / 0.06) ** 3

    # pinch geometry: closed hand -> pinch point in the hand frame
    for n, q in hand_angles(m, 1.0).items():
        d.qpos[robot._qadr[n]] = q
    mujoco.mj_forward(m, d)
    pp_local = d.xmat[base].reshape(3, 3).T @ (0.5 * (d.xpos[thumb] + d.xpos[middle]) - d.xpos[base])
    R_home = d.xmat[base].reshape(3, 3).copy()

    # a presentation point that is both well inside the grasp camera and reachable
    centre = np.array([0.32, 0.10, 0.44])
    yaw = rng.uniform(-np.pi, np.pi)
    d.qpos[cube_q:cube_q + 7] = [centre[0], centre[1], centre[2],
                                 np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    print(f"cube {args.cube_size:.0f} mm suspended at {np.round(centre, 3)}, yaw {np.degrees(yaw):.0f} deg")

    # ---- 1. perception ----------------------------------------------------
    cam_id = m.camera("grasp").id
    K = camera_intrinsics(m, cam_id, W, H)
    r = mujoco.Renderer(m, H, W)
    r.update_scene(d, camera=cam_id)
    img = r.render().copy()
    r.close()

    loc = ArucoLocator(K, size=MARKER_SIZE)
    res = loc.detect(img)
    if res is None:
        print("ArUco not detected -- aborting")
        return 1
    R_w, p_marker = pose_in_base(m, cam_id, res["R"], res["t"])
    # PnP returns the STICKER pose; the cube centre is that far below it
    marker_off = float(m.geom_pos[mk, 2])
    p_w = p_marker - R_w @ np.array([0.0, 0.0, marker_off])
    pose_err = np.linalg.norm(p_w - centre) * 1000
    print(f"perception: reproj {res['reproj_px']:.2f} px, cube-centre error {pose_err:.1f} mm, "
          f"yaw error {np.degrees(abs(np.arctan2(R_w[1, 0], R_w[0, 0]) - yaw)):.1f} deg")

    # ---- 2. read the colours of the visible side faces --------------------
    R_wc = m.cam_mat0[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    pc = m.cam_pos[cam_id]

    def project(p):
        q = R_wc.T @ (np.asarray(p) - pc)
        uv = K @ (q / q[2])
        return int(round(uv[0])), int(round(uv[1]))

    view = pc - p_w
    view /= np.linalg.norm(view)
    drawn = Image.fromarray(img)
    dd = ImageDraw.Draw(drawn)
    read = {}
    for face, nrm in FACES.items():
        n_world = R_w @ nrm
        if n_world @ view <= 0.12 or face == "U":      # skip the sticker-covered top
            continue
        u_ax = R_w @ np.array(FACE_UV[face][0], dtype=float)
        v_ax = R_w @ np.array(FACE_UV[face][1], dtype=float)
        step = half * 2 / 3
        grid = []
        for ri in range(3):
            row = []
            for ci in range(3):
                p = p_w + n_world * half + u_ax * ((ci - 1) * step) + v_ax * ((1 - ri) * step)
                uv = project(p)
                patch = img[max(0, uv[1] - 2):uv[1] + 3, max(0, uv[0] - 2):uv[0] + 3]
                if patch.size == 0:
                    row.append("?")
                    continue
                row.append(classify(patch.reshape(-1, patch.shape[-1]).mean(axis=0)))
                dd.ellipse([uv[0] - 3, uv[1] - 3, uv[0] + 3, uv[1] + 3], outline=(255, 0, 255))
            grid.append(row)
        read[face] = grid
    for face, grid in read.items():
        print(f"  face {face}: " + " | ".join(" ".join(c[:2] for c in row) for row in grid))

    # ---- 3. reach, pinch, release, lift -----------------------------------
    def fixture(on):
        if not on:
            d.xfrc_applied[cube_b, :] = 0.0
            return
        pos = d.xpos[cube_b]
        d.xfrc_applied[cube_b, :3] = -FIX_K * (pos - centre) - FIX_C * d.cvel[cube_b, 3:6]
        d.xfrc_applied[cube_b, 2] += mg

    target = p_w - R_home @ pp_local
    q_ik, e_pos, e_rot = solve_ik(robot, SIDE, target, R_home, seed=robot.arm(SIDE), iters=1200)
    robot.set_arm(SIDE, q_ik)
    for n, q in hand_angles(m, 0.0).items():
        d.ctrl[act[n]] = q
    for _ in range(200):          # keep the fixture on while the arm moves over
        fixture(True)
        robot.step(1)
    print(f"IK: pos err {e_pos*1000:.1f} mm, rot err {np.degrees(e_rot):.1f} deg")

    frames = []
    if args.view:
        import mujoco.viewer as mjv
        viewer = mjv.launch_passive(m, d)
        shot = lambda: viewer.sync()
    else:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = centre
        cam.distance = 0.95
        cam.azimuth = 140
        cam.elevation = -20
        rend = mujoco.Renderer(m, 640, 800)
        viewer = None

        def shot():
            rend.update_scene(d, camera=cam)
            frames.append(rend.render().copy())

    for _ in range(4):
        shot()
    n = int(0.7 / m.opt.timestep)
    for i in range(1, n + 1):
        fixture(True)
        for name, q in hand_angles(m, i / n).items():
            d.ctrl[act[name]] = q
        robot.step(1)
    for _ in range(60):
        fixture(True)
        robot.step(1)
    off0 = (d.xpos[cube_b] - d.xpos[base]) @ d.xmat[base].reshape(3, 3) * 1000
    for _ in range(4):
        shot()

    fixture(False)
    for _ in range(80):
        robot.step(1)
    q_up = robot.arm(SIDE).copy()
    q_up[1] -= 0.40
    robot.set_arm(SIDE, q_up)
    for _ in range(80):
        robot.step(1)
    for _ in range(60):
        robot.step(1)
    off1 = (d.xpos[cube_b] - d.xpos[base]) @ d.xmat[base].reshape(3, 3) * 1000
    drift = float(np.linalg.norm(off1 - off0))
    for _ in range(6):
        shot()
    print(f"pinch: drift under load {drift:.1f} mm -> {'HELD' if drift < 5 else 'SLIPPED'}")

    if args.view:
        print("close the window to exit")
        while viewer.is_running():
            robot.step(1)
            viewer.sync()
        viewer.close()
    else:
        rend.close()
        imgs = [Image.fromarray(f) for f in frames]
        keep = imgs[::max(1, len(imgs) // 4)][:4]
        w, h = keep[0].size
        sheet = Image.new("RGB", (w * len(keep), h))
        for k, im in enumerate(keep):
            sheet.paste(im, (k * w, 0))
        out = os.path.join(SIM, "out", "demo_pick_rubik.png")
        sheet.save(out)
        out2 = os.path.join(SIM, "out", "perception_annotated.png")
        drawn.save(out2)
        print("wrote", out)
        print("wrote", out2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
