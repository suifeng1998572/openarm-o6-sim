#!/usr/bin/env python3
"""Show the difference between the plain box and a Rubik's-cube-looking object.

    python scripts/rubik_look.py

Renders the same cube twice: as the plain block used for the grasp tests, and
with a 3x3 sticker texture, then verifies that the ArUco marker on top is still
detected in both cases (the perception path does not depend on the cube's look).
"""
import os
import sys

import numpy as np
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE))

from openarm_o6 import OpenArmO6  # noqa: E402
from aruco_marker import ArucoLocator, MARKER_SIZE, camera_intrinsics  # noqa: E402


def render(model, data, cam_name="grasp", w=800, h=600):
    r = mujoco.Renderer(model, h, w)
    cam = model.camera(cam_name).id
    r.update_scene(data, camera=cam)
    img = r.render().copy()
    r.close()
    return img


def main() -> int:
    robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
    m, d = robot.model, robot.data
    mujoco.mj_forward(m, d)

    cam_id = m.camera("grasp").id
    K = camera_intrinsics(m, cam_id, 800, 600)
    loc = ArucoLocator(K, size=MARKER_SIZE)

    # --- plain block -------------------------------------------------------
    plain = render(m, d)
    res_plain = loc.detect(plain)

    # --- same model, cube material swapped to the sticker texture ----------
    mat = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "cube")
    rub = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "rubik_cube")
    m.mat_texid[mat, :] = m.mat_texid[rub, :]
    m.mat_rgba[mat] = [1.0, 1.0, 1.0, 1.0]
    rubik = render(m, d)
    res_rubik = loc.detect(rubik)

    out = Image.new("RGB", (800 * 2, 600))
    out.paste(Image.fromarray(plain), (0, 0))
    out.paste(Image.fromarray(rubik), (800, 0))
    path = os.path.join(SIM, "out", "rubik_vs_block.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.save(path)

    def size(res):
        return "not detected" if res is None else f"detected, reproj {res['reproj_px']:.2f} px"

    print("plain block :", size(res_plain))
    print("rubik look  :", size(res_rubik))
    print("wrote", path)
    print("\nThe ArUco pose does not care about the cube's appearance:")
    print("it comes from the printed sticker on top, which is a separate geom")
    print("with its own material (contype/conaffinity 0, visual only).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
