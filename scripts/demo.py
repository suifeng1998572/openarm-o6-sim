#!/usr/bin/env python3
"""Headless demo: scripted bimanual motion, rendered to PNG frames + a GIF.

    python3 scripts/demo.py                 # writes out/demo_*.png + out/demo.gif
    python3 scripts/demo.py --camera pair --seconds 5
    python3 scripts/demo.py --mp4           # needs ffmpeg on PATH

The script drives the same API a controller would use (``set_arm`` /
``set_hand`` with the LinkerHand 6-channel convention), so it doubles as an
integration test: it prints joint/tcp read-outs and the min distance between
the two hands.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openarm_o6 import SIDES, OpenArmO6  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
OUT = os.path.join(SIM, "out")

#: scripted waypoints: (time [s], arm q7 per side, hand 6ch per side)
WAYPOINTS = [
    (0.0, "home", "open"),
    (0.8, "home", "half"),
    (2.0, "home", "closed"),
    (3.2, "lift", "closed"),
    (4.2, "lift", "pinch"),
    (5.2, "home", "open"),
]

ARM_POSES = {
    # left arm joint angles [rad]; the right arm is the mirrored pose
    "home": [-0.635, -0.089, -0.067, 0.749, -0.013, -0.110, -0.175],
    "lift": [-0.45, -0.35, 0.05, 1.15, 0.0, -0.25, -0.25],
}
MIRROR = np.array([-1, -1, -1, 1, -1, -1, -1])


def hand_channels(kind: str) -> np.ndarray:
    if kind == "open":
        return np.zeros(6)
    if kind == "half":
        return np.full(6, 0.5)
    if kind == "closed":
        return np.full(6, 1.0)
    if kind == "pinch":
        return np.array([0.85, 0.35, 0.85, 0.0, 0.0, 0.0])
    raise ValueError(kind)


def smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


class Script:
    """Interpolate the waypoint list over simulated time."""

    def __init__(self):
        self.times = [w[0] for w in WAYPOINTS]
        self.poses = [(ARM_POSES[w[1]], hand_channels(w[2])) for w in WAYPOINTS]

    def at(self, t: float):
        if t <= self.times[0]:
            return self.poses[0]
        if t >= self.times[-1]:
            return self.poses[-1]
        i = max(i for i, tt in enumerate(self.times) if tt <= t)
        t0, t1 = self.times[i], self.times[i + 1]
        s = smooth((t - t0) / (t1 - t0))
        q0, c0 = self.poses[i]
        q1, c1 = self.poses[i + 1]
        return (1 - s) * np.asarray(q0) + s * np.asarray(q1), (1 - s) * c0 + s * c1

    def apply(self, robot: OpenArmO6, t: float) -> None:
        q, ch = self.at(t)
        for side in SIDES:
            robot.set_arm(side, q if side == "left" else q * MIRROR)
            robot.set_hand(side, ch)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="pair", choices=["hero", "front", "side", "top", "pair"])
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=15, help="captured frames per second")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--gif", dest="gif", action="store_true", default=True)
    ap.add_argument("--no-gif", dest="gif", action="store_false")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    robot = OpenArmO6()
    script = Script()
    dt = robot.model.opt.timestep
    frame_every = max(1, int(round(1.0 / (args.fps * dt))))

    renderer = mujoco_renderer(robot, args.height, args.width)
    frames, stamps = [], []
    n_steps = int(round(args.seconds / dt))
    hand_gap = []
    closed_snapshot = None
    for step in range(n_steps + 1):
        t = step * dt
        script.apply(robot, t)
        if closed_snapshot is None and t >= 2.0:
            closed_snapshot = robot.hand("left").copy()
        if step % frame_every == 0:
            robot.data.qvel[:] = 0.0 if step == 0 else robot.data.qvel
            renderer.update_scene(robot.data, camera=args.camera)
            frames.append(renderer.render().copy())
            stamps.append(t)
            hand_gap.append(float(np.linalg.norm(robot.tcp("left") - robot.tcp("right"))))
        robot.step(1)
    renderer.close()

    # -- write outputs --------------------------------------------------- #
    name = f"demo_{args.camera}"
    idx = np.linspace(0, len(frames) - 1, min(16, len(frames))).astype(int)
    sheet = contact_sheet([frames[i] for i in idx], cols=4)
    sheet.save(os.path.join(args.outdir, f"{name}_sheet.png"))
    gif_path = None
    if args.gif:
        gif_path = os.path.join(args.outdir, f"{name}.gif")
        imgs = [Image.fromarray(f) for f in frames]
        imgs = [im.resize((im.width // 2, im.height // 2), Image.LANCZOS) for im in imgs]
        imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=int(1000 / args.fps), loop=0)
    if shutil.which("ffmpeg"):
        mp4 = os.path.join(args.outdir, f"{name}.mp4")
        frames_dir = os.path.join(args.outdir, "_frames")
        os.makedirs(frames_dir, exist_ok=True)
        for i, f in enumerate(frames):
            Image.fromarray(f).save(os.path.join(frames_dir, f"f{i:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
             "-i", os.path.join(frames_dir, "f%04d.png"), "-pix_fmt", "yuv420p", mp4],
            check=False,
        )
        shutil.rmtree(frames_dir, ignore_errors=True)

    # -- report ---------------------------------------------------------- #
    print(robot.summary())
    for side in SIDES:
        print(f"{side:5s} tcp = {np.round(robot.tcp(side), 3)}")
    print(f"frames: {len(frames)} @ {args.fps} fps, camera={args.camera}")
    print(f"min hand-hand distance during the script: {min(hand_gap) * 100:.1f} cm")
    if closed_snapshot is not None:
        print("left hand joints at the closed waypoint [rad]:", np.round(closed_snapshot, 2))
    for f in (os.path.join(args.outdir, f"{name}_sheet.png"), gif_path):
        if f:
            print("wrote", os.path.relpath(f, SIM))
    return 0


def contact_sheet(frames: list[np.ndarray], cols: int = 4) -> Image.Image:
    if not frames:
        raise RuntimeError("no frames captured")
    h, w = frames[0].shape[:2]
    scale = 0.35
    tw, th = int(w * scale), int(h * scale)
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (16, 18, 22))
    for i, f in enumerate(frames):
        im = Image.fromarray(f).resize((tw, th), Image.LANCZOS)
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    return sheet


def mujoco_renderer(robot: OpenArmO6, height: int, width: int):
    import mujoco

    return mujoco.Renderer(robot.model, height, width)


if __name__ == "__main__":
    import mujoco  # noqa: F401  (imported for the renderer / step API)

    raise SystemExit(main())
