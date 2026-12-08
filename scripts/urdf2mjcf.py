#!/usr/bin/env python3
"""Convert sim/urdf/openarm_o6.urdf into a ready-to-run MuJoCo scene.

Why a custom converter instead of ``mujoco.MjModel.from_xml_path("...urdf")``?
  * URDF has no actuators - MuJoCo's URDF loader gives you a passive ragdoll;
  * mesh ``scale`` (OpenArm meshes are exported in millimetres), per-link
    colours, collision filtering, damping/armature and a home keyframe all
    need to be authored anyway;
  * we want one self-contained, human-editable MJCF file.

Output: ``mjcf/openarm_o6.xml`` (meshdir is ``../assets``).

    python3 scripts/urdf2mjcf.py            # collision meshes  (fast, default)
    python3 scripts/urdf2mjcf.py --pretty   # visual  meshes   (slower, nicer)
"""

from __future__ import annotations

import argparse
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
URDF = os.path.join(SIM, "urdf", "openarm_o6.urdf")
MJCF = os.path.join(SIM, "mjcf", "openarm_o6.xml")

#: colours (rgba) per body part - MuJoCo has no URDF material support for the
#: openarm links (they are plain STL), so we paint them here.
PALETTE = {
    "body": "0.72 0.73 0.75 1",
    "arm": "0.55 0.57 0.60 1",
    "joint": "0.20 0.21 0.23 1",
    "hand": "0.50 0.50 0.52 1",
    "dark": "0.15 0.15 0.15 1",
}

#: home keyframe (left arm; the right arm is the mirror image).
#: Palms face each other, fingers point forward (+x), elbows bent ~43 deg.
#: Solved with a damped-least-squares IK on the TCP frame; every arm joint is in
#: the URDF limit range, and the two hands stay clear of the torso.
HOME_LEFT = [-0.635, -0.089, -0.067, 0.749, -0.013, -0.110, -0.175]
#: the OpenArm right arm mirrors this by negating every joint except the elbow
MIRROR_SIGN = [-1, -1, -1, 1, -1, -1, -1]

CAMERAS = [
    # name, pos, target
    ("hero", (0.85, -0.72, 0.88), (0.22, 0.0, 0.58)),
    ("front", (1.05, -0.90, 0.95), (0.20, 0.0, 0.55)),
    ("side", (1.35, 0.05, 0.85), (0.15, 0.0, 0.55)),
    ("top", (0.05, 0.01, 1.90), (0.15, 0.0, 0.55)),
    ("pair", (0.85, -0.50, 0.60), (0.32, 0.0, 0.46)),
]


# --------------------------------------------------------------------------- #
# small math helpers
# --------------------------------------------------------------------------- #
def rpy_to_quat(rpy: str) -> np.ndarray:
    r, p, y = (float(v) for v in (rpy or "0 0 0").split())
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def fmt(arr) -> str:
    return " ".join(f"{v:.6g}" for v in np.ravel(arr))


def look_at(pos, target, up=(0.0, 0.0, 1.0)) -> str:
    pos = np.asarray(pos, float)
    z = pos - np.asarray(target, float)  # camera looks down -z
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return fmt(np.concatenate([x, y]))


# --------------------------------------------------------------------------- #
# URDF model
# --------------------------------------------------------------------------- #
class Urdf:
    def __init__(self, path: str):
        self.root = ET.parse(path).getroot()
        self.links = {l.get("name"): l for l in self.root.findall("link")}
        self.joints = {j.get("name"): j for j in self.root.findall("joint")}
        self.children = {n: [] for n in self.links}
        for j in self.joints.values():
            self.children[j.find("parent").get("link")].append(j)
        self.mesh_scale = {}  # asset name -> (file, scale)
        self.materials = {"silver": "0.50 0.50 0.52 1", "BlackAccent": "0.15 0.15 0.15 1"}

    def root_link(self) -> str:
        children = {j.find("child").get("link") for j in self.joints.values()}
        roots = [n for n in self.links if n not in children]
        return roots[0] if roots else next(iter(self.links))


def mesh_asset(urdf: Urdf, mesh: ET.Element) -> str:
    """Register a <mesh> element and return the MJCF mesh name."""
    fname = mesh.get("filename")
    # the URDF points at ../assets/...; MJCF resolves file names against meshdir="../assets"
    if fname.startswith("../assets/"):
        fname = fname[len("../assets/"):]
    scale = mesh.get("scale") or "1 1 1"
    key = (fname, scale)
    for name, k in urdf.mesh_scale.items():
        if k == key:
            return name
    base = os.path.splitext(os.path.basename(fname))[0].replace(".", "_")
    name = base
    i = 1
    while name in urdf.mesh_scale:
        i += 1
        name = f"{base}_{i}"
    urdf.mesh_scale[name] = key
    return name


def link_class(name: str) -> str:
    """MuJoCo default class: side-specific so the two arms never self-collide."""
    if "body" in name:
        return "body"
    kind = "hand" if ("_lh_" in name or "_rh_" in name) else "arm"
    side = "left" if "left" in name else ("right" if "right" in name else "both")
    return f"{kind}_{side}"


def link_colour(name: str) -> str:
    if "body" in name:
        return PALETTE["body"]
    if "hand_link" in name or "_o6" in name or name.startswith(("left_lh", "right_rh")):
        return PALETTE["hand"]
    return PALETTE["arm"]


# --------------------------------------------------------------------------- #
# MJCF writer
# --------------------------------------------------------------------------- #
class Writer:
    def __init__(self, urdf: Urdf, pretty: bool):
        self.urdf = urdf
        self.pretty = pretty
        self.out: list[str] = []
        self.actuators: list[str] = []
        self.joint_ranges: dict[str, tuple[float, float]] = {}
        self.joint_effort: dict[str, float] = {}
        self.actuated: dict[str, dict] = {}

    def w(self, level: int, text: str) -> None:
        self.out.append("  " * level + text)

    # -- bodies ---------------------------------------------------------- #
    def body(self, link_name: str, pos: str, quat: str, level: int, joint: ET.Element | None) -> None:
        link = self.urdf.links[link_name]
        cls = link_class(link_name)
        attrs = f'name="{link_name}" pos="{pos}" quat="{quat}" childclass="{cls}"'
        self.w(level, f"<body {attrs}>")

        if joint is not None and joint.get("type") != "fixed":
            self.joint(joint, level + 1)

        inertial = link.find("inertial")
        if inertial is not None:
            self.inertial(inertial, level + 1)

        for geom in self.geoms(link, link_name):
            self.w(level + 1, geom)

        if link_name.endswith("_o6_tcp"):
            self.w(level + 1, f'<site name="{link_name}" pos="0 0 0" size="0.008" rgba="1 0.2 0.2 0.6"/>')

        if link_name in ("left_lh_hand_base_link", "right_rh_hand_base_link"):
            side = "left" if link_name.startswith("left") else "right"
            self.w(
                level + 1,
                f'<camera name="{side}_wrist" pos="0 -0.035 0.06" '
                f'xyaxes="{fmt(np.concatenate([np.array([1.0, 0, 0]), np.array([0, 0, 1.0])]))}" fovy="75"/>',
            )

        for child_joint in self.urdf.children[link_name]:
            origin = child_joint.find("origin")
            xyz = origin.get("xyz") if origin is not None else "0 0 0"
            rpy = origin.get("rpy") if origin is not None else "0 0 0"
            self.body(
                child_joint.find("child").get("link"),
                xyz or "0 0 0",
                fmt(rpy_to_quat(rpy)),
                level + 1,
                child_joint,
            )
        self.w(level, "</body>")

    def joint(self, joint: ET.Element, level: int) -> None:
        name = joint.get("name")
        axis = joint.find("axis")
        axis_xyz = axis.get("xyz") if axis is not None else "0 0 1"
        limit = joint.find("limit")
        rng = (float(limit.get("lower", "0")), float(limit.get("upper", "0"))) if limit is not None else (-math.pi, math.pi)
        effort = float(limit.get("effort", "10")) if limit is not None else 10.0
        self.joint_ranges[name] = rng
        self.joint_effort[name] = effort
        jtype = "hinge" if joint.get("type") in ("revolute", "continuous") else "slide"
        self.w(
            level,
            f'<joint name="{name}" type="{jtype}" pos="0 0 0" axis="{axis_xyz}" '
            f'range="{rng[0]:.6g} {rng[1]:.6g}" limited="true"/>',
        )
        self.actuated[name] = {"range": rng, "effort": effort}

    def inertial(self, inertial: ET.Element, level: int) -> None:
        origin = inertial.find("origin")
        pos = origin.get("xyz") if origin is not None else "0 0 0"
        rpy = origin.get("rpy") if origin is not None else "0 0 0"
        mass = float(inertial.find("mass").get("value"))
        i = inertial.find("inertia")
        vals = [float(i.get(k, "0")) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
        # MJCF rejects fullinertia together with an inertial orientation, so rotate
        # the URDF tensor into the body frame and drop the quaternion.
        r = quat_to_mat(rpy_to_quat(rpy))
        ii = np.array(
            [
                [vals[0], vals[3], vals[4]],
                [vals[3], vals[1], vals[5]],
                [vals[4], vals[5], vals[2]],
            ]
        )
        ii = r @ ii @ r.T
        vals = [ii[0, 0], ii[1, 1], ii[2, 2], ii[0, 1], ii[0, 2], ii[1, 2]]
        self.w(
            level,
            f'<inertial pos="{pos}" mass="{mass:.6g}" fullinertia="{fmt(vals)}"/>',
        )

    def geoms(self, link: ET.Element, link_name: str) -> list[str]:
        """Collision (or visual) elements -> MJCF <geom> strings."""
        tag = "visual" if (self.pretty or "body" in link_name) else "collision"
        elems = link.findall(tag) or link.findall("collision") or link.findall("visual")
        out = []
        for idx, el in enumerate(elems):
            mesh = el.find("geometry/mesh")
            box = el.find("geometry/box")
            cyl = el.find("geometry/cylinder")
            sph = el.find("geometry/sphere")
            origin = el.find("origin")
            pos = origin.get("xyz") if origin is not None else "0 0 0"
            quat = fmt(rpy_to_quat(origin.get("rpy") if origin is not None else "0 0 0"))
            rgba = link_colour(link_name)
            mat = el.find("material")
            if mat is not None and mat.get("name") in self.urdf.materials:
                rgba = self.urdf.materials[mat.get("name")]
            name = f"{link_name}_geom{idx}"
            if mesh is not None:
                asset = mesh_asset(self.urdf, mesh)
                out.append(
                    f'<geom name="{name}" type="mesh" mesh="{asset}" pos="{pos}" '
                    f'quat="{quat}" rgba="{rgba}"/>'
                )
            elif box is not None:
                size = np.array([float(v) for v in box.get("size").split()]) / 2
                out.append(
                    f'<geom name="{name}" type="box" size="{fmt(size)}" pos="{pos}" '
                    f'quat="{quat}" rgba="{rgba}"/>'
                )
            elif cyl is not None:
                r, h = float(cyl.get("radius")), float(cyl.get("length")) / 2
                out.append(
                    f'<geom name="{name}" type="cylinder" size="{r:.6g} {h:.6g}" '
                    f'pos="{pos}" quat="{quat}" rgba="{rgba}"/>'
                )
            elif sph is not None:
                out.append(
                    f'<geom name="{name}" type="sphere" size="{float(sph.get("radius")):.6g}" '
                    f'pos="{pos}" quat="{quat}" rgba="{rgba}"/>'
                )
        return out

    def prepare(self) -> None:
        """Register every mesh that ``geoms()`` will reference, before <asset> is written."""
        for link_name, link in self.urdf.links.items():
            tag = "visual" if (self.pretty or "body" in link_name) else "collision"
            for el in link.findall(tag) or link.findall("collision") or link.findall("visual"):
                mesh = el.find("geometry/mesh")
                if mesh is not None:
                    mesh_asset(self.urdf, mesh)

    # -- document -------------------------------------------------------- #
    def write(self) -> str:
        self.prepare()
        self.w(0, '<mujoco model="openarm_o6">')
        self.w(1, '<!-- Generated by scripts/urdf2mjcf.py from urdf/openarm_o6.urdf -->')
        self.w(1, '<compiler angle="radian" autolimits="true" meshdir="../assets" balanceinertia="true" discardvisual="false"/>')
        self.w(1, '<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>')
        self.w(1, '<size njmax="2000" nconmax="400"/>')
        self.w(1, '<statistic center="0 0 0.8" extent="1.3"/>')
        self.w(1, '<visual>')
        self.w(2, '<global offwidth="1920" offheight="1080" fovy="45"/>')
        self.w(2, '<quality shadowsize="2048" offsamples="4"/>')
        self.w(2, '<map znear="0.01" zfar="30"/>')
        self.w(1, '</visual>')

        # defaults ------------------------------------------------------- #
        # contact masks: bit 0 = world/objects, bit 1 = left chain, bit 2 = right chain.
        # A chain only collides with the world and with the *other* chain, so the
        # approximated collision meshes of one arm never fight each other.
        masks = {
            "arm_left": (2, 5),
            "hand_left": (2, 5),
            "arm_right": (4, 3),
            "hand_right": (4, 3),
            "body": (1, 7),
        }
        self.w(1, '<default>')
        for cls, (ct, ca) in masks.items():
            self.w(2, f'<default class="{cls}">')
            if cls.startswith("arm"):
                self.w(3, '<joint armature="0.05" damping="2.0" frictionloss="0.2"/>')
                self.w(3, f'<geom contype="{ct}" conaffinity="{ca}" condim="3" solref="0.005 1" '
                         'solimp="0.9 0.95 0.001" friction="1 0.005 0.0001"/>')
                self.w(3, '<position kp="800" kv="40" ctrllimited="true" forcelimited="true"/>')
            elif cls.startswith("hand"):
                self.w(3, '<joint armature="0.002" damping="0.05" frictionloss="0.005"/>')
                self.w(3, f'<geom contype="{ct}" conaffinity="{ca}" condim="4" solref="0.008 1" '
                         'solimp="0.95 0.98 0.001" friction="1.5 0.02 0.001"/>')
                self.w(3, '<position kp="8" kv="0.5" ctrllimited="true" forcelimited="true"/>')
            else:
                self.w(3, f'<geom contype="{ct}" conaffinity="{ca}" condim="3" '
                         'solref="0.005 1" solimp="0.9 0.95 0.001" friction="1 0.005 0.0001"/>')
            self.w(2, '</default>')
        self.w(1, '</default>')

        # assets --------------------------------------------------------- #
        self.w(1, '<asset>')
        self.w(2, '<texture name="sky" type="skybox" builtin="gradient" rgb1="0.32 0.38 0.46" '
                 'rgb2="0.05 0.06 0.08" width="256" height="256"/>')
        self.w(2, '<texture name="grid" type="2d" builtin="checker" rgb1="0.22 0.26 0.32" '
                 'rgb2="0.88 0.89 0.90" width="512" height="512"/>')
        self.w(2, '<material name="grid" texture="grid" texrepeat="4 4" specular="0.2" shininess="0.2" reflectance="0.05"/>')
        self.w(2, '<material name="metal" rgba="0.55 0.57 0.60 1" specular="0.6" shininess="0.6"/>')
        for name, (fname, scale) in self.urdf.mesh_scale.items():
            self.w(2, f'<mesh name="{name}" file="{os.path.normpath(fname)}" scale="{scale}"/>')
        self.w(1, '</asset>')

        # world ---------------------------------------------------------- #
        root = self.urdf.root_link()
        self.w(1, '<worldbody>')
        self.w(2, '<light name="key" pos="1.2 -1.4 2.2" dir="-0.4 0.5 -0.75" directional="false" '
                 'diffuse="0.9 0.9 0.9" specular="0.3 0.3 0.3" castshadow="true"/>')
        self.w(2, '<light name="fill" pos="-1.6 1.2 1.8" dir="0.5 -0.4 -0.6" directional="false" '
                 'diffuse="0.35 0.35 0.38" castshadow="false"/>')
        self.w(2, '<geom name="floor" type="plane" size="3 3 0.05" material="grid" '
                 'contype="1" conaffinity="7" condim="3" friction="1 0.005 0.0001"/>')
        for name, pos, target in CAMERAS:
            self.w(2, f'<camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" '
                      f'xyaxes="{look_at(pos, target)}" fovy="42"/>')
        if root == "world":  # URDF "world" link == MuJoCo worldbody
            for child_joint in self.urdf.children.get("world", []):
                origin = child_joint.find("origin")
                xyz = (origin.get("xyz") if origin is not None else "0 0 0") or "0 0 0"
                rpy = (origin.get("rpy") if origin is not None else "0 0 0") or "0 0 0"
                self.body(child_joint.find("child").get("link"), xyz, fmt(rpy_to_quat(rpy)), 2, child_joint)
        else:
            self.body(root, "0 0 0", "1 0 0 0", 2, None)
        self.w(1, '</worldbody>')

        # actuators ------------------------------------------------------ #
        self.w(1, '<actuator>')
        for name, info in self.actuated.items():
            cls = link_class(name)
            effort = info["effort"] if cls.startswith("arm") else min(info["effort"], 3.0)
            self.w(
                2,
                f'<position name="act_{name}" joint="{name}" class="{cls}" '
                f'ctrlrange="{info["range"][0]:.6g} {info["range"][1]:.6g}" '
                f'forcerange="{-effort:.6g} {effort:.6g}"/>',
            )
        self.w(1, '</actuator>')
        self.w(1, '<sensor>')
        for name in ("left_o6_tcp", "right_o6_tcp"):
            self.w(2, f'<framepos name="{name}_pos" objtype="site" objname="{name}"/>')
        self.w(1, '</sensor>')
        self.w(0, '</mujoco>')
        return "\n".join(self.out)


# --------------------------------------------------------------------------- #
# keyframe injection (needs a compiled model to know the qpos layout)
# --------------------------------------------------------------------------- #
def inject_keyframe(xml: str, model) -> str:
    names = [model.joint(i).name for i in range(model.njnt)]
    pose = {n: 0.0 for n in names}
    for idx, val in enumerate(HOME_LEFT, start=1):
        for side, sign in (("left", 1.0), ("right", float(MIRROR_SIGN[idx - 1]))):
            name = f"openarm_{side}_joint{idx}"
            lo, hi = model.joint(name).range
            pose[name] = float(np.clip(sign * val, lo, hi))
    qpos = []
    for j in range(model.njnt):
        name = model.joint(j).name
        if model.jnt_type[j] == 0:  # free joint
            qpos += [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            continue
        qpos.append(pose[name])
    key = '  <keyframe>\n    <key name="home" qpos="' + fmt(qpos) + '"/>\n  </keyframe>\n'
    return xml.replace("</mujoco>", key + "</mujoco>")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", default=URDF)
    ap.add_argument("--out", default=MJCF)
    ap.add_argument("--pretty", action="store_true", help="use the high-res visual meshes")
    args = ap.parse_args()

    urdf = Urdf(args.urdf)
    writer = Writer(urdf, pretty=args.pretty)
    xml = writer.write()

    import mujoco

    # from_xml_string resolves meshdir against the CWD, so run from the output dir
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    os.chdir(os.path.dirname(os.path.abspath(args.out)))

    model = mujoco.MjModel.from_xml_string(xml)
    xml = inject_keyframe(xml, model)
    model = mujoco.MjModel.from_xml_string(xml)  # re-compile: validates the keyframe
    with open(args.out, "w") as f:
        f.write(xml.replace('meshdir="../assets"', 'meshdir="../assets"') + "\n")

    print(f"wrote {os.path.relpath(args.out, SIM)}")
    print(f"  bodies={model.nbody} joints={model.njnt} actuators={model.nu} "
          f"meshes={model.nmesh} dofs={model.nv}")
    print(f"  keyframes={model.nkey}  timestep={model.opt.timestep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
