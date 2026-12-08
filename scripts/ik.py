#!/usr/bin/env python3
"""Damped-least-squares IK for the OpenArm arms (no external solver needed)."""

from __future__ import annotations

import numpy as np


def _rot_err(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    Re = R_target @ R.T
    ang = np.arccos(np.clip((np.trace(Re) - 1) / 2, -1.0, 1.0))
    if ang < 1e-9:
        return np.zeros(3)
    ax = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    n = np.linalg.norm(ax)
    return np.zeros(3) if n < 1e-12 else ax / n * ang


def hand_body(robot, side: str) -> str:
    return f"{side}_{'lh' if side == 'left' else 'rh'}_hand_base_link"


def solve_ik(
    robot,
    side: str,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    seed: np.ndarray | None = None,
    iters: int = 800,
    tol: float = 1e-3,
    rot_weight: float = 0.3,
) -> tuple[np.ndarray, float, float]:
    """Solve joint angles so the hand base reaches ``target_pos`` / ``target_R``.

    Returns ``(q7, position_error_m, rotation_error_rad)``.
    """
    import mujoco

    m, d = robot.model, robot.data
    names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
    jids = [m.joint(n).id for n in names]
    qadr = np.array([m.jnt_qposadr[j] for j in jids])
    dadr = np.array([m.jnt_dofadr[j] for j in jids])
    lo, hi = m.jnt_range[jids][:, 0], m.jnt_range[jids][:, 1]
    body = m.body(hand_body(robot, side)).id

    if seed is None:
        seed = np.array([0.0, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0])
        if side == "right":
            seed = seed * np.array([-1, -1, -1, 1, -1, -1, -1])
    d.qpos[qadr] = np.clip(seed, lo, hi)

    e_pos = e_rot = np.ones(3)
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        pos = d.xpos[body].copy()
        R = d.xmat[body].reshape(3, 3).copy()
        e_pos = target_pos - pos
        e_rot = _rot_err(target_R, R)
        err = np.concatenate([e_pos, rot_weight * e_rot])
        if np.linalg.norm(err) < tol:
            break
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jp, jr, body)
        J = np.vstack([jp[:, dadr], rot_weight * jr[:, dadr]])
        dq = J.T @ np.linalg.solve(J @ J.T + 0.01 * np.eye(6), err)
        d.qpos[qadr] = np.clip(d.qpos[qadr] + 0.5 * dq, lo, hi)

    mujoco.mj_forward(m, d)
    return d.qpos[qadr].copy(), float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))


def rotation_from_yaw(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


#: fingers straight down (-z), pinch axis along world y, palm facing -x.
#: This is the only top-grasp orientation that stays inside the wrist limits
#: out to x ~= 0.34 m (see README).
R_FINGERS_DOWN = np.array(
    [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
)
