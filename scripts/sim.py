#!/usr/bin/env python3
"""Open the OpenArm + Linker Hand O6 scene in the MuJoCo viewer.

    python3 scripts/sim.py                  # interactive viewer at the home pose
    python3 scripts/sim.py --demo           # viewer + the scripted demo motion
    python3 scripts/sim.py --check          # no GUI: load the model, print a summary
    python3 scripts/sim.py --image out/x.png --camera front
    python3 scripts/sim.py --headless 3     # no GUI: step 3 s of physics

In the viewer: drag with the left mouse button to rotate, right-drag to pan,
scroll to zoom, Ctrl+right-drag applies a force (perturbation).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openarm_o6 import SIDES, OpenArmO6  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="front", help="named camera: hero | front | side | top | pair")
    ap.add_argument("--demo", action="store_true", help="play the scripted demo motion")
    ap.add_argument("--check", action="store_true", help="load the model and print a summary, then exit")
    ap.add_argument("--headless", type=float, default=0.0, metavar="SECONDS", help="step physics without a GUI")
    ap.add_argument("--image", default=None, help="render one PNG and exit")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    robot = OpenArmO6()
    print(robot.summary())
    for side in SIDES:
        print(f"  {side:5s} tcp = {np.round(robot.tcp(side), 3)}")

    if args.check:
        return 0

    if args.image:
        import mujoco
        from PIL import Image

        os.makedirs(os.path.dirname(os.path.abspath(args.image)), exist_ok=True)
        renderer = mujoco.Renderer(robot.model, args.height, args.width)
        renderer.update_scene(robot.data, camera=args.camera)
        Image.fromarray(renderer.render()).save(args.image)
        renderer.close()
        print("wrote", args.image)
        return 0

    if args.headless > 0:
        robot.hold(args.headless)
        print(f"stepped {args.headless}s, qpos finite: {bool(np.all(np.isfinite(robot.data.qpos)))}")
        for side in SIDES:
            print(f"  {side:5s} tcp = {np.round(robot.tcp(side), 3)}")
        return 0

    import mujoco
    import mujoco.viewer

    if args.demo:
        from demo import Script

        script = Script()
        t_end = script.times[-1]
    else:
        script = None
        t_end = 0.0

    dt = robot.model.opt.timestep
    t = 0.0
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = (0.15, 0.0, 0.65)
        viewer.cam.distance = 1.6
        viewer.cam.azimuth = 145
        viewer.cam.elevation = -12
        while viewer.is_running():
            if script is not None and t <= t_end:
                script.apply(robot, t)
                t += dt
            mujoco.mj_step(robot.model, robot.data)
            viewer.sync()
            time.sleep(dt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
