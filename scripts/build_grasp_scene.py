#!/usr/bin/env python3
"""Build the grasp scene: robot + table + 60 mm cube with an ArUco sticker + RGB camera.

    python3 scripts/build_grasp_scene.py      # -> mjcf/grasp_cube.xml

The scene is the plain robot MJCF (``mjcf/openarm_o6.xml``) with three things
injected, so the robot file stays clean:

* ``table``  - box, top surface at z = 0.35 m (the height the arms can actually
  reach; see README - the OpenArm cannot reach the floor, its workspace is a
  shell around z = 0.40 .. 0.50 for the hand base),
* ``cube``   - free-floating 60 mm cube (0.15 kg) with a thin marker sticker on
  its top face, no collision on the sticker,
* ``grasp``  - fixed eye-to-hand camera at 0.55 m looking down at the cube.

All coordinates are in the robot base frame.
"""

from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)

import sys
sys.path.insert(0, HERE)
from aruco_marker import MARKER_SIZE, STICKER_SIZE, write_marker  # noqa: E402

ROBOT_XML = os.path.join(SIM, "mjcf", "openarm_o6.xml")
SCENE_XML = os.path.join(SIM, "mjcf", "grasp_cube.xml")

TABLE_TOP = 0.35
TABLE_CENTER = (0.33, 0.0)
TABLE_HALF = (0.26, 0.24)
CUBE_SIZE = 0.060
CUBE_POS = (0.30, 0.06, TABLE_TOP + CUBE_SIZE / 2)   # centre
CUBE_MASS = 0.15

CAM_POS = (0.55, -0.02, 0.86)
CAM_LOOKAT = (0.30, 0.05, TABLE_TOP + 0.03)
CAM_FOVY = 38.0

#: marker sticker sits on the top face with a small gap to the edges
STICKER_HALF = STICKER_SIZE / 2


def look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)) -> str:
    pos = np.asarray(pos, float)
    z = pos - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return " ".join(f"{v:.6f}" for v in np.concatenate([x, y]))


def build(scene: str = SCENE_XML) -> str:
    write_marker()
    with open(ROBOT_XML) as f:
        xml = f.read()

    asset = f"""
    <!-- ---- grasp scene assets ------------------------------------------- -->
    <texture name="aruco" type="2d" file="../assets/markers/aruco_4x4_0.png"/>
    <material name="aruco" texture="aruco" specular="0.05" shininess="0.05"/>
    <material name="table" rgba="0.32 0.30 0.28 1" specular="0.1" shininess="0.1"/>
    <material name="cube" rgba="0.82 0.80 0.76 1" specular="0.15" shininess="0.15"/>
  </asset>"""
    xml = xml.replace("  </asset>", asset, 1)

    world = f"""
    <!-- ---- grasp scene -------------------------------------------------- -->
    <geom name="table" type="box" material="table" pos="{TABLE_CENTER[0]} {TABLE_CENTER[1]} {TABLE_TOP / 2}" size="{TABLE_HALF[0]} {TABLE_HALF[1]} {TABLE_TOP / 2}" condim="3" friction="1 0.005 0.0001"/>
    <camera name="grasp" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" xyaxes="{look_at_xyaxes(CAM_POS, CAM_LOOKAT)}" fovy="{CAM_FOVY}"/>
    <body name="cube" pos="{CUBE_POS[0]} {CUBE_POS[1]} {CUBE_POS[2]}" childclass="cube">
      <freejoint name="cube_free"/>
      <inertial pos="0 0 0" mass="{CUBE_MASS}" diaginertia="9e-05 9e-05 9e-05"/>
      <geom name="cube_geom" type="box" size="{CUBE_SIZE/2} {CUBE_SIZE/2} {CUBE_SIZE/2}" material="cube" condim="4" friction="1.4 0.02 0.001" solref="0.004 1"/>
      <geom name="cube_marker" type="box" size="{STICKER_HALF} {STICKER_HALF} 0.0006" pos="0 0 {CUBE_SIZE/2 + 0.0010}" material="aruco" contype="0" conaffinity="0"/>
    </body>
  </worldbody>"""
    xml = xml.replace("  </worldbody>", world, 1)

    # a cube default class keeps the sticker/box tuning in one place
    xml = xml.replace(
        "  </default>",
        """    <default class="cube">
      <geom contype="1" conaffinity="1" condim="4" friction="1.4 0.02 0.001" solref="0.004 1"
            solimp="0.95 0.98 0.001"/>
      <joint armature="0.001" damping="0.02"/>
    </default>
  </default>""",
        1,
    )

    with open(scene, "w") as f:
        f.write(xml)
    return scene


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=SCENE_XML)
    args = ap.parse_args()
    path = build(args.out)

    import mujoco

    model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f"wrote {os.path.relpath(path, SIM)}")
    print(f"  bodies={model.nbody} joints={model.njnt} nu={model.nu} ncam={model.ncam}")
    print(f"  marker size {MARKER_SIZE*1000:.1f} mm on a {STICKER_SIZE*1000:.0f} mm sticker, "
          f"cube {CUBE_SIZE*1000:.0f} mm, table top {TABLE_TOP*1000:.0f} mm")
    print(f"  cube z = {data.body('cube').xpos[2]:.3f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
