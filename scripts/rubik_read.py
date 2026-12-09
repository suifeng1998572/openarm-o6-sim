#!/usr/bin/env python3
"""Build a Rubik's cube in MuJoCo, read its colours back, and score the reading.

    python scripts/rubik_read.py                 # solved cube (one colour per face)
    python scripts/rubik_read.py --moves 12      # scrambled by 12 legal turns
    python scripts/rubik_read.py --moves 20 --seed 3

Pipeline
--------
1. keep a 3D sticker model (54 stickers with position + normal on a 3x3x3 grid)
   and scramble it with legal quarter turns, so the state is a real cube state;
2. write one 3x3 texture per face from that state, and a scene file that points
   at them;
3. render the cube and, for each visible face, project the 9 sticker centres,
   sample the pixel and classify it (HSV thresholds, the same thing you would
   do on the real robot);
4. compare against the ground truth the model started from.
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

# face -> (normal axis, sign, colour)
FACES = {
    "U": (2, +1, "white"),
    "D": (2, -1, "yellow"),
    "F": (1, +1, "green"),
    "B": (1, -1, "blue"),
    "R": (0, +1, "red"),
    "L": (0, -1, "orange"),
}
COLOR_RGB = {
    "white": (238, 238, 235),
    "yellow": (250, 205, 15),
    "red": (185, 25, 25),
    "orange": (240, 120, 20),
    "green": (15, 150, 60),
    "blue": (15, 60, 175),
}
FACE_ORDER = ["U", "D", "F", "B", "L", "R"]


def rot(axis, pos):
    """+90 deg about a coordinate axis (right-handed)."""
    x, y, z = pos
    if axis == 0:
        return (x, -z, y)
    if axis == 1:
        return (z, y, -x)
    return (-y, x, z)


def initial_stickers():
    out = []
    for name, (ax, sign, colour) in FACES.items():
        normal = [0, 0, 0]
        normal[ax] = sign
        for u in (-1, 0, 1):
            for v in (-1, 0, 1):
                p = [0, 0, 0]
                p[ax] = sign
                other = [i for i in range(3) if i != ax]
                p[other[0]] = u
                p[other[1]] = v
                out.append({"pos": tuple(p), "normal": tuple(normal),
                            "colour": colour, "face": name})
    return out


def scramble(stickers, moves, rng):
    for _ in range(moves):
        axis = int(rng.integers(0, 3))
        layer = int(rng.choice([-1, 1]))
        turns = int(rng.choice([1, 2, 3]))
        for _ in range(turns):
            for s in stickers:
                if s["pos"][axis] == layer:
                    s["pos"] = rot(axis, s["pos"])
                    s["normal"] = rot(axis, s["normal"])
    return stickers


# texture (u, v) axes on each face geom, derived from the quats used in the MJCF:
# a box is thin along its local z, and its texture u/v are its local x/y.
FACE_UV = {
    "U": ((1, 0, 0), (0, 1, 0)),
    "D": ((1, 0, 0), (0, 1, 0)),
    "R": ((0, 0, -1), (0, 1, 0)),
    "L": ((0, 0, 1), (0, 1, 0)),
    "F": ((1, 0, 0), (0, 0, -1)),
    "B": ((1, 0, 0), (0, 0, 1)),
}


def face_grid(stickers, face):
    """3x3 colour names for one face, in the face texture's own u/v frame."""
    ax, sign, _ = FACES[face]
    u_ax, v_ax = FACE_UV[face]
    normal = [0, 0, 0]
    normal[ax] = sign
    grid = [["?" for _ in range(3)] for _ in range(3)]
    for s in stickers:
        if s["pos"][ax] != sign or s["normal"] != tuple(normal):
            continue
        cu = sum(s["pos"][i] * u_ax[i] for i in range(3))
        cv = sum(s["pos"][i] * v_ax[i] for i in range(3))
        grid[1 - int(round(cv))][1 + int(round(cu))] = s["colour"]
    return grid


def check_valid(stickers):
    """A legal cube state keeps every cubie together: corners have 3 stickers at
    one position, edges 2, centres 1, and each colour appears exactly 9 times."""
    from collections import Counter
    per_pos = Counter(s["pos"] for s in stickers)
    want = {3: 8, 2: 12, 1: 6}          # 8 corners, 12 edges, 6 centres
    got = Counter(per_pos.values())
    counts = Counter(s["colour"] for s in stickers)
    ok = got == want and all(c == 9 for c in counts.values()) and len(counts) == 6
    return ok, got, dict(counts)


def write_face_texture(grid, path, size=512, gap=12):
    tile = (size - gap * 4) // 3
    img = Image.new("RGB", (size, size), (8, 8, 10))
    d = ImageDraw.Draw(img)
    for r in range(3):
        for c in range(3):
            x = gap + c * (tile + gap)
            y = gap + r * (tile + gap)
            d.rounded_rectangle([x, y, x + tile, y + tile], radius=16,
                                fill=COLOR_RGB[grid[r][c]])
    img.save(path)


def classify(rgb):
    r, g, b = [v / 255.0 for v in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hd = h * 360.0
    if s < 0.22 and v > 0.25:
        return "white"
    if s < 0.25:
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--moves", type=int, default=0,
                    help="random quarter turns; 0 = solved cube (one colour per face)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    stickers = scramble(initial_stickers(), args.moves, rng)
    truth = {f: face_grid(stickers, f) for f in FACE_ORDER}
    ok, per_pos, counts = check_valid(stickers)
    print(f"scrambled with {args.moves} moves (seed {args.seed})")
    print(f"  cubie sticker counts {dict(per_pos)} (want 3:8 corners, 2:12 edges, 1:6 centres)")
    print(f"  colour counts {sorted(counts.values())}")
    print(f"  -> {'valid cube state' if ok else 'INVALID'}")

    # textures + scene file
    tmp = os.path.join(SIM, "out", "rubik_tmp")
    os.makedirs(tmp, exist_ok=True)
    for f in FACE_ORDER:
        write_face_texture(truth[f], os.path.join(tmp, f"face_{f}.png"))

    src = open(os.path.join(SIM, "mjcf", "grasp_cube.xml"), encoding="utf-8").read()
    assets = os.path.join(SIM, "assets").replace("\\", "/")
    # the generated scene lives in out/, so make every asset path absolute
    src = src.replace('meshdir="../assets"', f'meshdir="{assets}"')
    src = src.replace('file="../assets/', f'file="{assets}/')
    # drop the ArUco sticker: it would cover the top face's stickers
    import re as _re
    src = _re.sub(r'\s*<geom name="cube_marker"[^/]*/>', "", src)
    for name, face in zip(["white", "yellow", "red", "orange", "green", "blue"],
                          ["U", "D", "R", "L", "F", "B"]):
        src = src.replace(
            f'file="{assets}/markers/rubik_{name}.png"',
            'file="' + os.path.join(tmp, f"face_{face}.png").replace("\\", "/") + '"')
    scene = os.path.join(tmp, "rubik_scene.xml")
    open(scene, "w", encoding="utf-8").write(src)

    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    # render
    cam = m.camera("grasp").id
    W, H = 900, 640
    r = mujoco.Renderer(m, H, W)
    r.update_scene(d, camera=cam)
    img = r.render().copy()
    r.close()

    # camera model (same convention as the ArUco code)
    R_wc = m.cam_mat0[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    pc = m.cam_pos[cam]
    fovy = np.deg2rad(m.cam_fovy[cam])
    fy = 0.5 * H / np.tan(fovy / 2)
    fx = fy
    K = np.array([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1]])

    def project(p):
        q = R_wc.T @ (np.asarray(p) - pc)
        uv = K @ (q / q[2])
        return int(round(uv[0])), int(round(uv[1]))

    cube = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")].copy()
    half = 0.03
    view_dir = pc - cube
    view_dir /= np.linalg.norm(view_dir)

    drawn = Image.fromarray(img)
    dd = ImageDraw.Draw(drawn)
    result, hits, total = {}, 0, 0
    for face, (ax, sign, _) in FACES.items():
        normal = np.zeros(3)
        normal[ax] = sign
        if normal @ view_dir <= 0.15:          # not facing the camera enough
            continue
        other = [i for i in range(3) if i != ax]
        u_ax, v_ax = [np.array(v, dtype=float) for v in FACE_UV[face]]
        step = half * 2 / 3
        grid = []
        for r_i in range(3):
            row = []
            for c_i in range(3):
                p = cube + normal * half + u_ax * ((c_i - 1) * step) + v_ax * ((1 - r_i) * step)
                uv = project(p)
                if not (0 <= uv[0] < W and 0 <= uv[1] < H):
                    row.append("?")
                    continue
                patch = img[max(0, uv[1] - 3):uv[1] + 4, max(0, uv[0] - 3):uv[0] + 4]
                mean = patch.reshape(-1, patch.shape[-1]).mean(axis=0)
                cname = classify(mean)
                row.append(cname)
                total += 1
                hits += int(cname == truth[face][r_i][c_i])
                dd.ellipse([uv[0] - 4, uv[1] - 4, uv[0] + 4, uv[1] + 4], outline=(255, 0, 255))
            grid.append(row)
        result[face] = grid

    for face, grid in result.items():
        print(f"\nface {face} (read)")
        for row in grid:
            print("   " + " ".join(f"{c:6s}" for c in row))
        print(f"   truth")
        for row in truth[face]:
            print("   " + " ".join(f"{c:6s}" for c in row))

    print(f"\nsticker colour accuracy: {hits}/{total} = {hits/max(total,1):.1%}")
    out = os.path.join(SIM, "out", "rubik_read.png")
    drawn.save(out)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
