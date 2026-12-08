#!/usr/bin/env python3
"""Assemble the simulation robot: OpenArm v10 (bimanual) + 2x Linker Hand O6.

Inputs (official sources, see scripts/fetch_assets.py)
------------------------------------------------------
* assets/openarm_description  - OpenArm description package (xacro + STL meshes),
                                from https://github.com/enactic/openarm_description
* assets/o6/{left,right}      - Linker Hand O6 URDF + OBJ colliders,
                                from https://github.com/linker-bot/linkerhand-urdf

Outputs
-------
* urdf/openarm_bimanual.urdf  - flattened OpenArm only (xacro -> URDF, no hands)
* urdf/openarm_o6.urdf        - the robot used by the simulator (hands mounted)

Notes
-----
* The URDF is a *simulation* description: mesh paths are rewritten to relative
  `../assets/...` paths, MuJoCo-readable STL/OBJ are used everywhere (the
  upstream O6 uses glTF visuals, which MuJoCo cannot load), and the openarm
  `<gazebo>`/`<ros2_control>` blocks are dropped.
* `MOUNT` (flange -> hand base) and `TCP` are *nominal* values, not measured
  adapter-plate geometry. Adjust them here once the real adapter is known.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
ASSETS = os.path.join(SIM, "assets")
URDF_DIR = os.path.join(SIM, "urdf")

#: nominal OpenArm link7 flange -> O6 hand base transform (metres, radians)
MOUNT = {
    "left": {"xyz": "0 0 0.05", "rpy": "0 0 1.57079633"},
    "right": {"xyz": "0 0 0.05", "rpy": "0 0 -1.57079633"},
}

#: nominal palm / grasp-centre offsets in the hand base frame
TCP = {"xyz": "0 0 0.10", "rpy": "0 0 0"}

XACRO = "assets/openarm_description/urdf/robot/v10.urdf.xacro"
XACRO_ARGS = [
    "bimanual:=true",
    "hand:=false",
    "ee_type:=none",
    "ros2_control:=false",
    "arm_type:=v10",
    "body_type:=v10",
]


def run_xacro(dst: str) -> ET.Element:
    """Flatten the OpenArm bimanual xacro into plain URDF."""
    env = dict(os.environ)
    env["AMENT_PREFIX_PATH"] = os.pathsep.join(
        [os.path.join(ASSETS, "ros_env"), "/opt/ros/humble", env.get("AMENT_PREFIX_PATH", "")]
    ).strip(os.pathsep)
    cmd = ["xacro", os.path.join(SIM, XACRO), *XACRO_ARGS]
    print("[1/3] " + " ".join(["xacro", XACRO, *XACRO_ARGS]))
    try:
        out = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True).stdout
    except FileNotFoundError:
        print("!! `xacro` not found - source /opt/ros/<distro>/setup.bash first", file=sys.stderr)
        raise
    except subprocess.CalledProcessError as exc:
        print(exc.stderr[-3000:], file=sys.stderr)
        raise
    os.makedirs(URDF_DIR, exist_ok=True)
    with open(dst, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write(out)
    root = ET.fromstring(out)
    print(f"      -> {os.path.relpath(dst, SIM)}  ({len(root.findall('link'))} links, "
          f"{len(root.findall('joint'))} joints)")
    return root


def rewrite_meshes(root: ET.Element, mapper) -> None:
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename")
        if fn:
            mesh.set("filename", mapper(fn))


def openarm_mesh(fn: str) -> str:
    """package://openarm_description/... -> ../assets/openarm_description/... (STL only)."""
    rel = fn.replace("package://openarm_description/", "")
    rel = rel.replace("/visual/", "/visual/").replace(".dae", ".stl")
    return "../assets/openarm_description/" + rel


def hand_mesh(side: str):
    """O6 relative mesh path -> ../assets/o6/<side>/... , glTF visuals -> OBJ colliders."""

    def mapper(fn: str) -> str:
        rel = fn.lstrip("./")
        if rel.endswith(".glb"):
            rel = rel.replace("/visual/", "/collision/").replace("_vis.glb", "_col.obj")
        return f"../assets/o6/{side}/{rel}"

    return mapper


def fix_hand(root: ET.Element, side: str) -> None:
    """Prefix every O6 link/joint name with the side and point meshes at our assets."""
    prefix = side + "_"
    for link in root.findall("link"):
        link.set("name", prefix + link.get("name"))
        for vis in link.findall("visual"):
            vis.set("name", prefix + (vis.get("name") or "visual"))
        for col in link.findall("collision"):
            col.set("name", prefix + (col.get("name") or "collision"))
    for joint in root.findall("joint"):
        joint.set("name", prefix + joint.get("name"))
        joint.find("parent").set("link", prefix + joint.find("parent").get("link"))
        joint.find("child").set("link", prefix + joint.find("child").get("link"))
    rewrite_meshes(root, hand_mesh(side))


def add(el: ET.Element, tag: str, **attrs) -> ET.Element:
    child = ET.SubElement(el, tag, {k: str(v) for k, v in attrs.items()})
    return child


def build(out_path: str) -> None:
    bimanual_path = os.path.join(URDF_DIR, "openarm_bimanual.urdf")
    robot = run_xacro(bimanual_path)
    rewrite_meshes(robot, openarm_mesh)

    print("[2/3] mounting Linker Hand O6 (left + right)")
    for side in ("left", "right"):
        src = os.path.join(ASSETS, "o6", side, f"linkerhand_o6_{side}.urdf")
        hand = ET.parse(src).getroot()
        fix_hand(hand, side)
        for link in hand.findall("link"):
            robot.append(link)
        for joint in hand.findall("joint"):
            robot.append(joint)

        # flange -> hand base
        mount = add(robot, "joint", name=f"{side}_o6_mount_joint", type="fixed")
        add(mount, "parent", link=f"openarm_{side}_link7")
        add(mount, "child", link=f"{side}_{'lh' if side == 'left' else 'rh'}_hand_base_link")
        add(mount, "origin", **MOUNT[side])

        # hand base -> palm -> TCP frames (nominal, for task-space code)
        for frame in ("palm", "tcp"):
            add(robot, "link", name=f"{side}_o6_{frame}")
        for frame, xyz in (("palm", "0 0 0"), ("tcp", TCP["xyz"])):
            j = add(robot, "joint", name=f"{side}_o6_{frame}_joint", type="fixed")
            parent = (f"{side}_{'lh' if side == 'left' else 'rh'}_hand_base_link"
                      if frame == "palm" else f"{side}_o6_palm")
            add(j, "parent", link=parent)
            add(j, "child", link=f"{side}_o6_{frame}")
            add(j, "origin", xyz=xyz, rpy=TCP["rpy"] if frame == "tcp" else "0 0 0")

        n_j = len(hand.findall("joint"))
        print(f"      {side:5s}: {len(hand.findall('link'))} hand links, {n_j} DOF")

    print("[3/3] writing merged URDF")
    body = ET.tostring(robot, encoding="unicode")
    header = (
        '<?xml version="1.0"?>\n'
        "<!-- Generated by scripts/build_urdf.py - do not edit by hand.\n"
        "     OpenArm v10 bimanual (https://github.com/enactic/openarm_description)\n"
        "     + Linker Hand O6 x2 (https://github.com/linker-bot/linkerhand-urdf)\n"
        f"     mount flange->hand: {MOUNT['left']['xyz']} / {MOUNT['left']['rpy']} (left), \n"
        f"                          {MOUNT['right']['xyz']} / {MOUNT['right']['rpy']} (right)\n"
        "     mesh paths are relative to this file (../assets/...).\n"
        "-->\n"
    )
    with open(out_path, "w") as f:
        f.write(header + body + "\n")
    print(f"      -> {os.path.relpath(out_path, SIM)}  "
          f"({len(robot.findall('link'))} links, {len(robot.findall('joint'))} joints, "
          f"{os.path.getsize(out_path) / 1e3:.0f} kB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(URDF_DIR, "openarm_o6.urdf"))
    args = ap.parse_args()
    os.makedirs(URDF_DIR, exist_ok=True)
    build(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
