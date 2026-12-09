#!/usr/bin/env python3
"""Route 2 in simulation: RGB camera + ArUco -> PnP -> top grasp of a 60 mm cube.

Pipeline (the same one that will run on the real cell, minus the hardware):

  1. render ``mjcf/grasp_cube.xml`` from the fixed ``grasp`` camera (RGB only)
  2. detect the ArUco sticker, ``solvePnP`` with the known marker size -> 6D pose
  3. camera -> base transform (in reality: the hand-eye calibration)
  4. plan the grasp: fold the cube yaw into the arm's reachable band, solve the
     grip width for a 60 mm cube, put the *pinch point* on the cube centre
  5. IK (``scripts/ik.py``) for pre-grasp / grasp / lift
  6. execute: approach, descend, close, pause, lift
  7. verify: ground-truth lift + the measured grip width (what replaces force
     sensing on the real O6, which only reports joint positions)

Usage
-----
    python3 scripts/grasp_sim.py                     # 8 randomised trials
    python3 scripts/grasp_sim.py --single --record   # one trial + GIF
    python3 scripts/grasp_sim.py --trials 12 --seed 3
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from aruco_marker import (  # noqa: E402
    ArucoLocator,
    MARKER_SIZE,
    camera_intrinsics,
    pose_in_base,
    yaw_of,
)
from ik import R_FINGERS_DOWN, rotation_from_yaw, solve_ik  # noqa: E402
from openarm_o6 import OpenArmO6  # noqa: E402

SCENE = os.path.join(SIM, "mjcf", "grasp_cube.xml")
OUT = os.path.join(SIM, "out", "grasp")

CAMERA = "grasp"
SIDE = "left"
W, H = 1280, 720

TABLE_TOP = 0.35
CUBE_SIZE = 0.060
CUBE_CENTER_Z = TABLE_TOP + CUBE_SIZE / 2

HOVER = 0.09          # pre-grasp clearance above the grasp pose [m]
LIFT = 0.10           # lift height after closing [m]
SQUEEZE = 0.003       # command the grip 3 mm narrower than the cube [m]
PINCH_DROP = -0.006   # aim the pinch point slightly below the cube centre [m]


def _hand_prefix(side: str) -> str:
    return f"{side}_{'lh' if side == 'left' else 'rh'}_"


class GraspSim:
    def __init__(self, scene: str = SCENE, seed: int = 0, side: str = SIDE):
        self.robot = OpenArmO6(scene)
        self.model, self.data = self.robot.model, self.robot.data
        self.side = side
        self.cam = self.model.camera(CAMERA).id
        self.K = camera_intrinsics(self.model, self.cam, W, H)
        self.cube_qadr = int(self.model.jnt_qposadr[self.model.joint("cube_free").id])
        self.marker_scale = self._calibrate_marker_size()
        self.locator = ArucoLocator(self.K, size=MARKER_SIZE * self.marker_scale)
        self.rng = np.random.default_rng(seed)
        self.hand = self.model.body(f"{side}_{'lh' if side == 'left' else 'rh'}_hand_base_link").id
        self.hand_joints = [
            _hand_prefix(side) + n
            for n in (
                "thumb_cmc_yaw", "thumb_cmc_pitch", "thumb_ip",
                "index_mcp_pitch", "index_dip",
                "middle_mcp_pitch", "middle_dip",
                "ring_mcp_pitch", "ring_dip",
                "pinky_mcp_pitch", "pinky_dip",
            )
        ]
        self.plan_pinch = np.zeros(3)

    # ------------------------------------------------------------------ #
    # hand geometry, measured from the meshes (no magic constants)
    # ------------------------------------------------------------------ #
    def _body_verts(self, body: str) -> np.ndarray:
        m, d = self.model, self.data
        bid = m.body(body).id
        out = []
        for g in range(m.body_geomadr[bid], m.body_geomadr[bid] + m.body_geomnum[bid]):
            mid = m.geom_dataid[g]
            adr, num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[adr:adr + num].reshape(-1, 3)
            out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        return np.vstack(out)

    def _set_hand_qpos(self, ch: float) -> None:
        """Pose the hand kinematically (no dynamics) at channel value ``ch``."""
        import mujoco

        for name in self.hand_joints:
            lo, hi = self.model.joint(name).range
            self.data.qpos[self.robot._qadr[name]] = lo + (hi - lo) * ch
        mujoco.mj_forward(self.model, self.data)

    def measure_pinch(self) -> tuple[float, np.ndarray]:
        """Grip width and pinch point (hand frame) for the current hand pose."""
        pre = _hand_prefix(self.side)
        vt = self._body_verts(pre + "thumb_distal")
        vi = self._body_verts(pre + "index_distal")
        dist = np.linalg.norm(vt[:, None, :] - vi[None, :, :], axis=2)
        a, b = np.unravel_index(np.argmin(dist), dist.shape)
        centre = 0.5 * (vt[a] + vi[b])
        base_p = self.data.xpos[self.hand].copy()
        base_R = self.data.xmat[self.hand].reshape(3, 3).copy()
        return float(dist[a, b]), base_R.T @ (centre - base_p)

    def solve_grip(self, width: float) -> tuple[float, np.ndarray, float]:
        """Smallest channel value whose grip width is <= ``width``."""
        for ch in np.arange(0.0, 0.81, 0.05):
            self._set_hand_qpos(ch)
            gap, pinch = self.measure_pinch()
            if gap <= width:
                return float(ch), pinch, gap
        self._set_hand_qpos(1.0)
        gap, pinch = self.measure_pinch()
        return 1.0, pinch, gap

    # ------------------------------------------------------------------ #
    # perception
    # ------------------------------------------------------------------ #
    def render(self):
        import mujoco

        r = mujoco.Renderer(self.model, H, W)
        r.update_scene(self.data, camera=self.cam)
        img = r.render().copy()
        r.close()
        return img

    def _marker_truth(self) -> np.ndarray:
        cube_R = self.data.xmat[self.model.body("cube").id].reshape(3, 3)
        return self.data.body("cube").xpos + cube_R @ np.array([0, 0, CUBE_SIZE / 2 + 0.001])

    def _calibrate_marker_size(self) -> float:
        """One-shot calibration of the sticker's *effective* size.

        Corner refinement pulls the detected quad a fraction of a pixel inwards,
        which shows up as a ~0.6 % depth bias. Measuring once against a known
        distance cancels it - on the real cell you do the same with calipers or a
        printed target.
        """
        import mujoco

        # The "home" keyframe has no entry for the cube's free joint, so a plain
        # reset leaves the cube at the world origin (under the table, invisible).
        # Put it at the nominal grasp pose first, otherwise nothing is detected
        # and the calibration silently falls back to 1.0.
        q = self.data.qpos[self.cube_qadr:self.cube_qadr + 7]
        q[:] = [0.30, 0.06, CUBE_CENTER_Z + 0.002, 1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        probe = ArucoLocator(self.K, size=MARKER_SIZE)
        res = probe.detect(self.render())
        if res is None:
            return 1.0
        true_d = float(np.linalg.norm(self._marker_truth() - self.model.cam_pos[self.cam]))
        pnp_d = float(np.linalg.norm(res["t"]))
        return float(np.clip(true_d / pnp_d, 0.9, 1.1))

    def perceive(self):
        img = self.render()
        res = self.locator.detect(img)
        if res is None:
            return None, img
        R, p = pose_in_base(self.model, self.cam, res["R"], res["t"])
        return {"R": R, "p": p, "yaw": yaw_of(R), "reproj_px": res["reproj_px"]}, img

    # ------------------------------------------------------------------ #
    # scene / plan / execute
    # ------------------------------------------------------------------ #
    def reset(self, xy=None, yaw=None):
        rng = self.rng
        if xy is None:
            xy = (0.30 + rng.uniform(-0.03, 0.03), 0.06 + rng.uniform(-0.03, 0.03))
        if yaw is None:
            yaw = rng.uniform(-np.pi, np.pi)
        self.robot.reset("home")
        q = self.data.qpos[self.cube_qadr:self.cube_qadr + 7]
        q[:] = [xy[0], xy[1], CUBE_CENTER_Z + 0.002, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qvel[:] = 0
        self.robot.hold(0.4)
        return np.array([xy[0], xy[1], yaw])

    def plan(self, p_marker, yaw_marker):
        cube_center = np.array([p_marker[0], p_marker[1], CUBE_CENTER_Z])
        # 4-fold symmetry: fold the yaw into [0, 90) deg, inside the wrist's
        # reachable band for this cell (see README).
        g_yaw = np.deg2rad(np.degrees(yaw_marker) % 90.0)
        R = rotation_from_yaw(g_yaw) @ R_FINGERS_DOWN

        ch, pinch, gap = self.solve_grip(CUBE_SIZE - SQUEEZE)
        target = cube_center + np.array([0, 0, PINCH_DROP]) - R @ pinch
        pre = target + np.array([0, 0, HOVER])
        lift = target + np.array([0, 0, LIFT])

        seed = self.robot.arm(self.side)
        q_pre, e0, _ = solve_ik(self.robot, self.side, pre, R, seed)
        q_g, e1, _ = solve_ik(self.robot, self.side, target, R, q_pre)
        q_l, e2, _ = solve_ik(self.robot, self.side, lift, R, q_g)
        return {
            "R": R, "yaw": g_yaw, "ch": ch, "pinch": pinch, "grip": gap,
            "cube_center": cube_center, "target": target,
            "q_pre": q_pre, "q_grasp": q_g, "q_lift": q_l,
            "ik_err": max(e0, e1, e2),
        }

    def _move(self, q_from, q_to, seconds, on_step=None):
        n = max(1, int(seconds / self.model.opt.timestep))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.robot.set_arm(self.side, (1 - s) * np.asarray(q_from) + s * np.asarray(q_to))
            self.robot.step(1)
            if on_step:
                on_step(self)

    def execute(self, plan, on_step=None):
        robot = self.robot
        robot.open_hand(self.side)
        self._move(robot.arm(self.side), plan["q_pre"], 2.0, on_step)
        self._move(plan["q_pre"], plan["q_grasp"], 1.5, on_step)
        n = int(0.8 / self.model.opt.timestep)
        for i in range(1, n + 1):
            robot.set_hand(self.side, np.full(6, plan["ch"] * i / n))
            robot.step(1)
            if on_step:
                on_step(self)
        robot.hold(0.4)
        grip = self.measure_pinch()[0]
        self._move(plan["q_grasp"], plan["q_lift"], 1.2, on_step)
        robot.hold(0.3)
        return {"grip_after_close": grip}

    def verify(self, cube_z0: float):
        cube_p = self.data.body("cube").xpos.copy()
        pinch_world = self.data.xpos[self.hand] + \
            self.data.xmat[self.hand].reshape(3, 3) @ self.plan_pinch
        return {
            "cube_z": float(cube_p[2]),
            "lifted": float(cube_p[2] - cube_z0),
            "dist_to_pinch": float(np.linalg.norm(cube_p - pinch_world)),
            "cube_pos": cube_p,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--outdir", default=OUT)
    args = ap.parse_args()

    from PIL import Image

    os.makedirs(args.outdir, exist_ok=True)
    sim = GraspSim(seed=args.seed)
    print(f"marker: nominal {MARKER_SIZE*1000:.2f} mm, effective "
          f"{MARKER_SIZE*sim.marker_scale*1000:.2f} mm (scale {sim.marker_scale:.4f})")

    n_trials = 1 if args.single else args.trials
    results = []
    for t in range(n_trials):
        cube_start = sim.reset()
        cube_z0 = float(sim.data.body("cube").xpos[2])
        percept, img = sim.perceive()
        recording = args.record or (args.single and t == 0)
        if recording:
            Image.fromarray(img).save(os.path.join(args.outdir, f"t{t}_view.png"))

        if percept is None:
            print(f"trial {t}: MARKER NOT DETECTED")
            results.append({"ok": False})
            continue

        err_mm = np.linalg.norm(percept["p"] - sim._marker_truth()) * 1000
        plan = sim.plan(percept["p"], percept["yaw"])
        sim.plan_pinch = plan["pinch"]

        frames: list = []
        state = {"n": 0}

        def hook(s, _every=40):
            state["n"] += 1
            if state["n"] % _every == 0 and len(frames) < 80:
                frames.append(s.render())

        info = sim.execute(plan, on_step=hook if recording else None)
        ver = sim.verify(cube_z0)
        ok = ver["lifted"] > 0.05 and ver["dist_to_pinch"] < 0.09
        results.append(
            {
                "ok": ok, "err_mm": err_mm, "ik_mm": plan["ik_err"] * 1000,
                "lift_mm": ver["lifted"] * 1000, "dist_mm": ver["dist_to_pinch"] * 1000,
                "grip_mm": info["grip_after_close"] * 1000, "ch": plan["ch"],
                "yaw": np.degrees(plan["yaw"]), "cube": cube_start,
            }
        )
        print(
            f"trial {t}: {'OK  ' if ok else 'FAIL'} "
            f"pnp {err_mm:4.1f}mm  ik {plan['ik_err']*1000:4.1f}mm  "
            f"yaw {np.degrees(plan['yaw']):5.1f}deg  ch {plan['ch']:.2f} "
            f"grip {info['grip_after_close']*1000:5.1f}mm  "
            f"lift {ver['lifted']*1000:5.1f}mm  dist {ver['dist_to_pinch']*1000:5.1f}mm"
        )
        if frames:
            gif = os.path.join(args.outdir, f"trial{t}.gif")
            imgs = [Image.fromarray(f) for f in frames]
            imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=120, loop=0)
            print("  wrote", os.path.relpath(gif, SIM))

    n_ok = sum(1 for r in results if r.get("ok"))
    print(f"\n{n_ok}/{len(results)} grasps succeeded")
    if any("err_mm" in r for r in results):
        e = [r["err_mm"] for r in results if "err_mm" in r]
        print(f"perception: mean {np.mean(e):.2f} mm, max {np.max(e):.2f} mm")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
