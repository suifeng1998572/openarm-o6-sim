#!/usr/bin/env python3
"""Python API for the OpenArm + Linker Hand O6 MuJoCo model.

    from openarm_o6 import OpenArmO6
    robot = OpenArmO6()                     # loads mjcf/openarm_o6.xml at "home"
    robot.set_arm("left", [0, 0.3, 0, 1.2, 0, 0, 0])
    robot.close_hand("right", 0.8)
    robot.hold(1.0)
    print(robot.tcp("right"))

Joint naming (kept from the URDFs, so ROS code maps 1:1):

* arm   ``openarm_left_joint1 .. 7`` / ``openarm_right_joint1 .. 7``
* hand  ``left_lh_<finger>_mcp_pitch``, ``left_lh_<finger>_dip``,
        ``left_lh_thumb_cmc_yaw``, ``left_lh_thumb_cmc_pitch``, ``left_lh_thumb_ip``
        (``right_rh_...`` for the right hand)
* actuator ``act_<joint name>`` - one position actuator per joint
"""

from __future__ import annotations

import os
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
DEFAULT_XML = os.path.join(SIM, "mjcf", "openarm_o6.xml")

SIDES = ("left", "right")
FINGERS = ("index", "middle", "ring", "pinky")
#: 6-channel command order of the LinkerHand SDK (L6 / O6): 0..1 per channel
CHANNELS = ("thumb_flex", "thumb_yaw", "index", "middle", "ring", "pinky")


def hand_prefix(side: str) -> str:
    return f"{side}_{'lh' if side == 'left' else 'rh'}_"


def arm_joints(side: str) -> list[str]:
    return [f"openarm_{side}_joint{i}" for i in range(1, 8)]


def hand_joints(side: str) -> list[str]:
    p = hand_prefix(side)
    names = [p + "thumb_cmc_yaw", p + "thumb_cmc_pitch", p + "thumb_ip"]
    for f in FINGERS:
        names += [p + f"{f}_mcp_pitch", p + f"{f}_dip"]
    return names


class OpenArmO6:
    """Bimanual OpenArm v10 with two Linker Hand O6 hands."""

    def __init__(self, xml: str | os.PathLike = DEFAULT_XML, keyframe: str = "home"):
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self._qadr: dict[str, int] = {}
        self._dadr: dict[str, int] = {}
        self._aadr: dict[str, int] = {}
        for i in range(self.model.nu):
            jnt = self.model.actuator_trnid[i, 0]
            name = self.model.joint(jnt).name
            self._aadr[name] = i
            self._qadr[name] = int(self.model.jnt_qposadr[jnt])
            self._dadr[name] = int(self.model.jnt_dofadr[jnt])
        self.reset(keyframe)

    # -- state ----------------------------------------------------------- #
    def reset(self, keyframe: str | None = "home") -> None:
        if keyframe and self.model.nkey > 0:
            key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
            mujoco.mj_resetDataKeyframe(self.model, self.data, max(key, 0))
        else:
            mujoco.mj_resetData(self.model, self.data)
        self.sync_ctrl()
        mujoco.mj_forward(self.model, self.data)

    def sync_ctrl(self) -> None:
        """Hold the current pose (position actuators follow qpos)."""
        for name, a in self._aadr.items():
            self.data.ctrl[a] = self.data.qpos[self._qadr[name]]

    def qpos(self, name: str) -> float:
        return float(self.data.qpos[self._qadr[name]])

    def qvel(self, name: str) -> float:
        return float(self.data.qvel[self._dadr[name]])

    def set_joint(self, name: str, value: float) -> None:
        lo, hi = self.model.joint(name).range
        self.data.ctrl[self._aadr[name]] = float(np.clip(value, lo, hi))

    def set_arm(self, side: str, q: np.ndarray | list[float]) -> None:
        for name, value in zip(arm_joints(side), np.ravel(q)):
            self.set_joint(name, value)

    def arm(self, side: str) -> np.ndarray:
        return np.array([self.qpos(n) for n in arm_joints(side)])

    # -- hand: 6 SDK channels -> 11 joints ------------------------------- #
    def set_hand(self, side: str, channels: np.ndarray | list[float]) -> None:
        """Drive the O6 like the LinkerHand SDK: 6 channels in 0..1.

        ``[thumb_flex, thumb_yaw, index, middle, ring, pinky]``

        The URDF exposes 11 joints (2 per finger + 3 for the thumb); the real
        hand couples them, so each channel drives its joints proportionally to
        their range - the same convention the LinkerHand SDK uses.
        """
        ch = dict(zip(CHANNELS, np.clip(np.ravel(channels), 0.0, 1.0)))
        p = hand_prefix(side)
        self.set_joint(p + "thumb_cmc_yaw", self._frac(p + "thumb_cmc_yaw", ch["thumb_yaw"]))
        self.set_joint(p + "thumb_cmc_pitch", self._frac(p + "thumb_cmc_pitch", ch["thumb_flex"]))
        self.set_joint(p + "thumb_ip", self._frac(p + "thumb_ip", ch["thumb_flex"]))
        for f in FINGERS:
            self.set_joint(p + f"{f}_mcp_pitch", self._frac(p + f"{f}_mcp_pitch", ch[f]))
            self.set_joint(p + f"{f}_dip", self._frac(p + f"{f}_dip", ch[f]))

    def _frac(self, joint: str, fraction: float) -> float:
        lo, hi = self.model.joint(joint).range
        return float(lo + (hi - lo) * fraction)

    def hand(self, side: str) -> np.ndarray:
        return np.array([self.qpos(n) for n in hand_joints(side)])

    def open_hand(self, side: str) -> None:
        self.set_hand(side, np.zeros(6))

    def close_hand(self, side: str, fraction: float = 1.0) -> None:
        self.set_hand(side, np.full(6, fraction))

    def pinch(self, side: str, fraction: float = 0.8) -> None:
        """Thumb + index only - handy for a quick visual check."""
        self.set_hand(side, [fraction, 0.4 * fraction, fraction, 0, 0, 0])

    # -- simulation ------------------------------------------------------ #
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def hold(self, seconds: float, callback=None) -> None:
        """Step the sim for ``seconds`` of simulated time (callback each step)."""
        n = max(1, int(round(seconds / self.model.opt.timestep)))
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            if callback is not None:
                callback(self)

    def realtime_hold(self, seconds: float) -> None:
        """Same as hold() but paced by the wall clock."""
        t0 = time.time()
        while time.time() - t0 < seconds:
            self.step(5)
            time.sleep(self.model.opt.timestep * 5)

    # -- frames ---------------------------------------------------------- #
    def tcp(self, side: str) -> np.ndarray:
        return self.data.site(f"{side}_o6_tcp").xpos.copy()

    def hand_pose(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """Position and 3x3 rotation of the hand base (palm frame)."""
        body = f"{side}_{'lh' if side == 'left' else 'rh'}_hand_base_link"
        bid = self.model.body(body).id
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    # -- info ------------------------------------------------------------ #
    def summary(self) -> str:
        m = self.model
        return (
            f"bodies={m.nbody} joints={m.njnt} actuators={m.nu} meshes={m.nmesh} "
            f"timestep={m.opt.timestep}s keyframes={m.nkey}"
        )


if __name__ == "__main__":
    robot = OpenArmO6()
    print(robot.summary())
    for side in SIDES:
        print(f"{side:5s} tcp={np.round(robot.tcp(side), 3)}")
    print("arm joints:", arm_joints("left"))
    print("hand joints:", hand_joints("right"))
