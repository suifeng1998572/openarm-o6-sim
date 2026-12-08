#!/usr/bin/env python3
"""Fetch the official Linker Hand O6 URDF + meshes from GitHub.

Sources
-------
* https://github.com/linker-bot/linkerhand-urdf  (O6/left, O6/right)  -> authoritative URDF
* https://github.com/linker-bot/linkerhand-sim   (linker_hand_mujoco_ros2/...) -> reference only

The upstream O6 URDF uses ``.glb`` for visuals and ``.obj`` for collision meshes.
MuJoCo cannot read glTF, so only the OBJ colliders are needed for the MuJoCo
pipeline; pass ``--with-glb`` if you also want the high-res visual meshes
(e.g. for RViz / Blender).

Layout produced::

    assets/o6/left/linkerhand_o6_left.urdf
    assets/o6/left/meshes/collision/*.obj
    assets/o6/right/...
    vendor/_meta/o6_urdf_tree.json      (download manifest, for reproducibility)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

REPO_URDF = "linker-bot/linkerhand-urdf"
REPO_SIM = "linker-bot/linkerhand-sim"
BRANCH = "main"

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
ASSETS = os.path.join(SIM, "assets", "o6")
META = os.path.join(SIM, "vendor", "_meta")


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "openarm-o6-sim"})
    with urllib.request.urlopen(req, timeout=60) as f:
        return json.load(f)


def download(url: str, dst: str, size: int | None = None) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and size and os.path.getsize(dst) == size:
        print(f"  = {os.path.relpath(dst, SIM)} (cached)")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "openarm-o6-sim"})
    with urllib.request.urlopen(req, timeout=120) as f, open(dst, "wb") as g:
        g.write(f.read())
    print(f"  + {os.path.relpath(dst, SIM)} ({os.path.getsize(dst) / 1e3:.0f} kB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-glb", action="store_true", help="also fetch glTF visual meshes (~30 MB)")
    args = ap.parse_args()

    os.makedirs(META, exist_ok=True)
    print(f"[1/3] listing {REPO_URDF}@{BRANCH}")
    tree = get_json(f"https://api.github.com/repos/{REPO_URDF}/git/trees/{BRANCH}?recursive=1")
    with open(os.path.join(META, "o6_urdf_tree.json"), "w") as f:
        json.dump(tree, f, indent=1)

    wanted = []
    for node in tree["tree"]:
        path = node["path"]
        if node["type"] != "blob":
            continue
        if not path.startswith("O6/"):
            continue
        keep = path.endswith(".urdf") or path.endswith("_col.obj")
        if args.with_glb and path.endswith(".glb"):
            keep = True
        if keep:
            wanted.append((path, node.get("size")))

    if not wanted:
        print("!! no matching files (API rate limited?)", file=sys.stderr)
        return 1

    print(f"[2/3] downloading {len(wanted)} files")
    for path, size in sorted(wanted):
        side = path.split("/")[1]  # left | right
        rel = path.split("/", 2)[2]  # linkerhand_o6_left.urdf | meshes/collision/x.obj
        url = f"https://raw.githubusercontent.com/{REPO_URDF}/{BRANCH}/{path}"
        download(url, os.path.join(ASSETS, side, rel), size)

    print("[3/3] fetching reference material from linkerhand-sim")
    try:
        for rel in (
            "linker_hand_mujoco_ros2/README_CN.MD",
            "linker_hand_mujoco_ros2/linker_hand_mujoco_ros2/linker_hand_mujoco_ros2.py",
            "linker_hand_mujoco_ros2/requirements.txt",
        ):
            url = f"https://raw.githubusercontent.com/{REPO_SIM}/{BRANCH}/{rel}"
            download(url, os.path.join(SIM, "vendor", "_meta", "linkerhand-sim", os.path.basename(rel)))
    except Exception as exc:  # reference material is optional
        print(f"  ! skipped: {exc}")

    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
