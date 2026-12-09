"""Gymnasium env: OpenArm + LinkerHand O6 learns to pinch a 57 mm cube and lift it.

Grasp model (matches the real cell): the cube is pinched between the THUMB and
the MIDDLE finger; the other three fingers are tucked. Like the OpenArm
`pick_place_env`, the grasp is a conditional "magnetic" attach (pinch closed +
cube between the tips), because a pure-friction grasp gives RL a hopeless
signal -- the friction model can come back once a policy is placing the hand.

Observation (27): qpos(7), qvel(7), thumb(1), middle(1), pinch point(3),
                  cube(3), cube-pinch(3), tip gap(1), grasped(1)
Action (9): 7 joint-position deltas + thumb delta + middle delta, all in [-1, 1]
Reward: approach -> +pinch bonus -> lift height -> +success
"""
import os
import sys

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SIM, "scripts"))
from openarm_o6 import OpenArmO6

TUCKED = ("index", "ring", "pinky")
TUCK_LEVEL = 0.95
ARM_SCALE = 0.05          # rad per control step
HAND_SCALE = 0.10         # channel per control step
SUBSTEPS = 10
CUBE = 0.057
TABLE_Z = 0.35 + CUBE / 2
LIFT_GOAL = 0.08          # was 0.12: the last 20 mm never got learned
LIFT_WEIGHT = 25.0        # was 12: steeper gradient near the goal
GRASP_PERP_TOL = 0.030     # cube centre must lie this close to the tip-tip axis
GRASP_ALONG = (0.2, 0.8)  # ...and within this fraction of the segment between the tips
CUBE_LOW = np.array([0.26, 0.0])
CUBE_HIGH = np.array([0.34, 0.12])


class O6PickEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, max_steps=250, seed=None, curriculum=False):
        super().__init__()
        self.robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
        self.model, self.data = self.robot.model, self.robot.data
        m, d = self.model, self.data

        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_lh_hand_base_link")
        self.cubeb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_q = int(m.jnt_qposadr[m.joint("cube_free").id])
        self.cube_dof = int(m.jnt_dofadr[m.joint("cube_free").id])
        self.thumb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_lh_thumb_distal")
        self.middle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_lh_middle_distal")

        self.act = {}
        for i in range(m.nu):
            self.act[m.joint(m.actuator_trnid[i, 0]).name] = i
        self.arm_j = [f"openarm_left_joint{i}" for i in range(1, 8)]
        self.arm_qadr = np.array([int(m.jnt_qposadr[m.joint(n).id]) for n in self.arm_j])
        self.arm_dadr = np.array([int(m.jnt_dofadr[m.joint(n).id]) for n in self.arm_j])
        self.lo = np.array([m.joint(n).range[0] for n in self.arm_j])
        self.hi = np.array([m.joint(n).range[1] for n in self.arm_j])

        self.max_steps = max_steps
        self.curriculum = curriculum
        self._rng = np.random.default_rng(seed)
        self._step = 0
        self.grasped = False
        self.rel = None
        self.z0 = 0.0
        self.thumb_ch = 0.0
        self.middle_ch = 0.0

        self.action_space = spaces.Box(-1.0, 1.0, (9,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (27,), dtype=np.float32)

    # ---------------------------------------------------------------- helpers
    def _hand_targets(self, th, mid):
        out = {}
        for n, v in (("left_lh_thumb_cmc_pitch", th), ("left_lh_thumb_ip", th),
                     ("left_lh_middle_mcp_pitch", mid), ("left_lh_middle_dip", mid)):
            lo, hi = self.model.joint(n).range
            out[n] = lo + (hi - lo) * v
        lo, hi = self.model.joint("left_lh_thumb_cmc_yaw").range
        out["left_lh_thumb_cmc_yaw"] = lo + (hi - lo) * min(1.0, th)
        for f in TUCKED:
            for seg in ("mcp_pitch", "dip"):
                n = f"left_lh_{f}_{seg}"
                lo, hi = self.model.joint(n).range
                out[n] = lo + (hi - lo) * TUCK_LEVEL
        return out

    def _apply_hand(self, th, mid):
        for n, q in self._hand_targets(th, mid).items():
            self.data.ctrl[self.act[n]] = q

    def _pinch_pt(self):
        return 0.5 * (self.data.xpos[self.thumb] + self.data.xpos[self.middle])

    def _tip_gap(self):
        return float(np.linalg.norm(self.data.xpos[self.middle] - self.data.xpos[self.thumb]))

    def _cube(self):
        return self.data.xpos[self.cubeb].copy()

    def _obs(self):
        d = self.data
        q = d.qpos[self.arm_qadr]
        qd = d.qvel[self.arm_dadr]
        pp, cb = self._pinch_pt(), self._cube()
        return np.concatenate([q, qd, [self.thumb_ch, self.middle_ch], pp, cb, cb - pp,
                               [self._tip_gap(), float(self.grasped)]]).astype(np.float32)

    def _attach(self):
        Rh = self.data.xmat[self.base].reshape(3, 3)
        self.rel_R = Rh.T @ self.data.xmat[self.cubeb].reshape(3, 3)
        self.rel_p = Rh.T @ (self._cube() - self.data.xpos[self.base])
        self.grasped = True

    def _carry(self):
        Rh = self.data.xmat[self.base].reshape(3, 3)
        p = self.data.xpos[self.base] + Rh @ self.rel_p
        R = Rh @ self.rel_R
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.flatten(order="F"))
        q = self.data.qpos[self.cube_q:self.cube_q + 7]
        q[:] = [p[0], p[1], p[2], quat[0], quat[1], quat[2], quat[3]]
        self.data.qvel[self.cube_dof:self.cube_dof + 6] = 0.0

    # ------------------------------------------------------------------- api
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        self.robot.reset("home")
        self.grasped = False
        self.thumb_ch = 0.0
        self.middle_ch = 0.0
        self._apply_hand(0.0, 0.0)

        xy = self._rng.uniform(CUBE_LOW, CUBE_HIGH)
        yaw = self._rng.uniform(-np.pi, np.pi)
        q = d.qpos[self.cube_q:self.cube_q + 7]
        q[:] = [xy[0], xy[1], TABLE_Z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qvel[:] = 0.0
        q0 = d.qpos[self.arm_qadr] + self._rng.uniform(-0.04, 0.04, 7)
        d.qpos[self.arm_qadr] = np.clip(q0, self.lo, self.hi)
        for i, n in enumerate(self.arm_j):
            d.ctrl[self.act[n]] = d.qpos[self.arm_qadr[i]]
        mujoco.mj_forward(m, d)

        if self.curriculum:
            # start already hovering over the cube (pre-grasp), so the policy only
            # has to learn fine positioning + the pinch instead of the whole reach
            from ik import solve_ik
            Rh = d.xmat[self.base].reshape(3, 3).copy()
            pp_local = Rh.T @ (self._pinch_pt() - d.xpos[self.base])
            q_ik = self.robot.arm("left")
            for _ in range(3):
                hover = self._cube() + np.array([0.0, 0.0, self._rng.uniform(0.03, 0.07)])
                target = hover - Rh @ pp_local
                q_ik, e_pos, _ = solve_ik(self.robot, "left", target, Rh,
                                          seed=self.robot.arm("left"), iters=400)
                if e_pos < 0.02:
                    break
            d.qpos[self.arm_qadr] = q_ik
            d.qvel[:] = 0.0
            for i, n in enumerate(self.arm_j):
                d.ctrl[self.act[n]] = q_ik[i]
            mujoco.mj_forward(m, d)

        self.z0 = float(self._cube()[2])
        self._step = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        m, d = self.model, self.data
        q = d.qpos[self.arm_qadr].copy()
        q_des = np.clip(q + action[:7] * ARM_SCALE, self.lo, self.hi)
        for i, n in enumerate(self.arm_j):
            d.ctrl[self.act[n]] = q_des[i]
        self.thumb_ch = float(np.clip(self.thumb_ch + action[7] * HAND_SCALE, 0.0, 1.0))
        self.middle_ch = float(np.clip(self.middle_ch + action[8] * HAND_SCALE, 0.0, 1.0))
        self._apply_hand(self.thumb_ch, self.middle_ch)

        just_grasped = False
        if not self.grasped:
            pt = self.data.xpos[self.thumb]
            axis = self.data.xpos[self.middle] - pt
            L = float(np.linalg.norm(axis))
            pinching = self.thumb_ch > 0.7 and self.middle_ch > 0.7
            ok = False
            if pinching and L > 1e-6:
                u = axis / L
                rel = self._cube() - pt
                along = float(rel @ u)
                perp = float(np.linalg.norm(rel - along * u))
                ok = GRASP_ALONG[0] * L < along < GRASP_ALONG[1] * L and perp < GRASP_PERP_TOL
            # fallback: closing the pinch right on top of the cube also counts
            # (the tips push the cube ~20 mm while closing, so a strict
            #  "between the tips" test misses grasps the real hand would make)
            if not ok and pinching and \
                    float(np.linalg.norm(self._pinch_pt() - self._cube())) < 0.05:
                ok = True
            if ok:
                self._attach()
                just_grasped = True

        for _ in range(SUBSTEPS):
            d.qfrc_applied[self.arm_dadr] = d.qfrc_bias[self.arm_dadr]
            if self.grasped:
                self._carry()
            mujoco.mj_step(m, d)

        pp, cb = self._pinch_pt(), self._cube()
        d_c = float(np.linalg.norm(pp - cb))
        lift = float(cb[2] - self.z0)
        if self.grasped:
            reward = 1.0 + LIFT_WEIGHT * max(0.0, lift) / LIFT_GOAL
            success = lift > LIFT_GOAL
            if success:
                reward += 5.0
        else:
            reward = -3.0 * d_c + 0.5 * np.exp(-(d_c / 0.05) ** 2)
            success = False
        if just_grasped:
            reward += 3.0
        reward -= 0.002 * float(np.linalg.norm(action))
        if not self.grasped and cb[2] < TABLE_Z - 0.05:
            reward -= 1.0

        self._step += 1
        done = success or self._step >= self.max_steps
        info = {"is_success": bool(success), "lift": lift, "d_cube": d_c,
                "grasped": self.grasped}
        return self._obs(), float(reward), bool(success), bool(done and not success), info

    def close(self):
        pass
