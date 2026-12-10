#!/usr/bin/env python3
"""在 MuJoCo 窗口里看「拇指+中指」把桌面上的魔方夹起来。

    python scripts/watch_pinch_table.py                 # 循环：接近 → 合拢 → 夹起 → 放回
    python scripts/watch_pinch_table.py --phi 135       # 掌心更朝下
    python scripts/watch_pinch_table.py --cube 50 --once
    python scripts/watch_pinch_table.py --save out\\pinch_traj.npz   # 导出关节轨迹

窗口里的操作（MuJoCo 被动查看器）：
    鼠标左键拖   旋转视角
    鼠标右键拖   平移视角
    滚轮         缩放
    双击刚体     选中它（会在左边显示名字）
    Ctrl+右键拖  施加外力（perturb，可以推一下手/方块）
    左侧面板     Rendering（接触点、线框、阴影…）、Physics（重力、时间步）
本脚本自己的键：
    空格  暂停 / 继续
    r     重来（跑完一轮或停在 --once 状态时按）
    q     退出（或者直接关窗口）

这里写死了两条规矩，都是踩坑换来的（详见 docs/o6_pinch_geometry.md 第 4 节）：

* ``solve_ik()`` 会写 ``qpos``。它只能用来在**空手**时把手臂瞬移过去；
  夹着东西之后的任何移动，都必须先把 qpos 还原、再插值 ``ctrl``。
* **夹住之后不要再写手指关节的 ``qpos``**：那等于把手指变成刚性夹具，
  方块会被"钉住"而不是"带走"，看起来就像夹不住。
"""
import argparse
import os
import sys
import time

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from openarm_o6 import OpenArmO6  # noqa: E402
from aruco_marker import (ArucoLocator, MARKER_SIZE, camera_intrinsics,  # noqa: E402
                          pose_in_base)
from ik import solve_ik  # noqa: E402
import pinch_reach as R  # noqa: E402

PRE = "left_lh_"
TABLE_Z = 0.35
HANG_POS = np.array([0.12, 0.06, 0.25])   # 垂落位（实测可达的那个）
LIFT_POS = np.array([0.25, 0.12, 0.62])   # 抬小臂之后要先到高处，再垂直下抓
HAND_KEYS = ("yaw", "pitch", "ip", "mcp", "dip")
BASE_BACK = 0.60          # 垂落前底盘后退多少（米）：0.35 时手会顶到机器人自己的躯干

# ── 代码结构（中文速查）──────────────────────────────────────────────
# Demo.__init__   : 载模型 → 由指尖连线算出抓取位 → 把方块摆到桌面上
# Demo.move()     : 只动 ctrl，插值到 IK 目标（夹着东西时唯一安全的移动方式）
# Demo.startup()  : 垂落 → 弯腕 40° → 抬小臂（实验性；当前场景接不上抓取）
# Demo.sequence() : 完整一轮：接近 → 下降 → 合拢 → 抬起 → 放回 → 退回
# main()          : 先"录"一遍物理再"回放"，避免接触求解器在窗口里把方块弹飞
# ------------------------------------------------------------------


def pose_hand(m, d, yaw, pitch, ip, mcp, dip, others=0.0):
    vals = {f"{PRE}thumb_cmc_yaw": yaw, f"{PRE}thumb_cmc_pitch": pitch, f"{PRE}thumb_ip": ip,
            f"{PRE}middle_mcp_pitch": mcp, f"{PRE}middle_dip": dip}
    for f in ("index", "ring", "pinky"):
        for seg in ("mcp_pitch", "dip"):
            lo, hi = m.joint(f"{PRE}{f}_{seg}").range
            vals[f"{PRE}{f}_{seg}"] = lo + (hi - lo) * others
    for n, q in vals.items():
        j = m.joint(n)
        d.qpos[m.jnt_qposadr[j.id]] = q
        d.ctrl[int(np.where(m.actuator_trnid[:, 0] == j.id)[0][0])] = q


def cube_from_chest(m, d, width=640, height=480):
    """胸口相机 → ArUco → solvePnP → 方块中心的世界坐标。失败返回 None。"""
    cam = m.camera("chest").id
    K = camera_intrinsics(m, cam, width, height)
    rend = mujoco.Renderer(m, height, width)
    rend.update_scene(d, camera=cam)
    rgb = rend.render().copy()
    rend.close()
    res = ArucoLocator(K, size=MARKER_SIZE).detect(rgb)
    if res is None:
        return None, 0.0
    R_w, p_marker = pose_in_base(m, cam, res["R"], res["t"])
    off = float(m.geom_pos[m.geom("cube_marker").id, 2])
    return p_marker - R_w @ np.array([0.0, 0.0, off]), float(res["reproj_px"])


class Demo:
    def __init__(self, cube=57.0, phi=90.0, theta=90.0, yaw=1.28, pitch=0.28,
                 ip=0.0, mcp=1.12, dip=0.0, squeeze=0.15, lift=0.06):
        self.robot = OpenArmO6(os.path.join(SIM, "mjcf", "grasp_cube.xml"))
        self.m, self.d = self.robot.model, self.robot.data
        self.half = cube / 2000.0          # cube is given in mm
        self.m.geom_size[self.m.geom("cube_geom").id, :3] = [self.half] * 3
        self.arm_idx = [self.m.jnt_qposadr[self.m.joint(f"openarm_left_joint{k}").id]
                        for k in range(1, 8)]
        self.hand = dict(yaw=yaw, pitch=pitch, ip=ip, mcp=mcp, dip=dip)
        self.squeeze = squeeze
        self.lift = lift
        self.paused = lambda: False
        self.q_home = self.robot.arm("left").copy()   # 回家位姿：IK 掉进坏分支时拿它当种子
        self.rec = None

        t, mm = R.thumb_tip(yaw, pitch, ip), R.middle_tip(mcp, dip)
        self.gap = float(np.linalg.norm(t - mm))
        u = (t - mm) / self.gap
        axis = np.array([np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta)), 0.0])
        self.Rh = R.axis_angle(axis, np.deg2rad(phi)) @ R._align(u, axis)
        self.mid = 0.5 * (t + mm) / 1000.0
        self.cube_c = np.array([0.30, 0.06, TABLE_Z + self.half])
        self.grasp = self.cube_c - self.Rh @ self.mid
        self.rest = np.array([0.391, 0.197, 0.482])      # home hand-base position
        self.place_cube()

    # -- basics ---------------------------------------------------------- #
    def place_cube(self):
        cq = int(self.m.jnt_qposadr[self.m.joint("cube_free").id])
        self.d.qpos[cq:cq + 3] = self.cube_c
        self.d.qpos[cq + 3:cq + 7] = [1, 0, 0, 0]
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)

    def reset(self):
        self.robot.reset("home")
        self.place_cube()

    def settle(self, seconds, viewer=None):
        n = int(seconds / self.m.opt.timestep)
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            self.record()
            if viewer is not None:
                viewer.sync()
            while self.paused():
                time.sleep(0.01)

    def record(self):
        if self.rec is not None:
            self.rec.append(self.d.qpos.copy())

    def teleport(self, target, scale):
        """Jump the arm (only when nothing is grasped): IK, write qpos + ctrl."""
        q, err, _ = solve_ik(self.robot, "left", target, self.Rh,
                             seed=self.robot.arm("left"), iters=600)
        self.d.qpos[self.arm_idx] = q
        self.robot.set_arm("left", q)
        pose_hand(self.m, self.d, *[self.hand[k] * scale for k in HAND_KEYS])
        mujoco.mj_forward(self.m, self.d)
        return err

    def move(self, target, seconds, scale=None, viewer=None, R=None, correct=True):
        """Ramp ctrl from the current arm pose to the IK pose for *target*.

        ``scale`` poses the fingers (teleport onto ``self.hand * scale``); pass
        None to leave the hand alone (mandatory once the cube is gripped).
        ``R`` overrides the hand orientation (default: the pinch orientation).

        位置伺服有稳态偏差（垂落位实测 47 mm），所以到位后再量一次实际手根、
        把目标反向补偿、重走一遍，最多 3 次 —— 这就是真机上的笛卡尔闭环。
        """
        d, m = self.d, self.m
        R = self.Rh if R is None else R
        hb = m.body(f"{PRE}hand_base_link").id
        cmd = np.array(target, float)
        err = 0.0
        for _ in range(3 if correct else 1):
            q_now = d.qpos[self.arm_idx].copy()
            q_goal, err, _ = solve_ik(self.robot, "left", cmd, R,
                                      seed=q_now, iters=500)
            if err > 0.01:                  # 掉进坏分支了：换 home / 随机种子重来
                for seed in (self.q_home, self.q_home * -1.0):
                    q_alt, err_alt, _ = solve_ik(self.robot, "left", cmd, R,
                                                 seed=seed, iters=1200)
                    if err_alt < err:
                        q_goal, err = q_alt, err_alt
            d.qpos[self.arm_idx] = q_now                 # undo the IK teleport
            self.robot.set_arm("left", q_now)
            mujoco.mj_forward(m, d)
            n = max(1, int(seconds / m.opt.timestep))
            for i in range(1, n + 1):
                self.robot.set_arm("left", q_now + (q_goal - q_now) * i / n)
                if scale is not None:
                    pose_hand(m, d, *[self.hand[k] * scale for k in HAND_KEYS])
                mujoco.mj_step(m, d)
                self.record()
                if viewer is not None:
                    viewer.sync()
                while self.paused():
                    time.sleep(0.01)
            drift = d.xpos[hb] - cmd
            if not correct or np.linalg.norm(drift) < 0.004:
                break
            cmd = cmd - drift                # 补偿稳态偏差再来一次
        return err

    def close_hand(self, s0, s1, seconds, viewer=None):
        """缓慢合拢：只动 ctrl，不写 qpos —— 这样窗口里能看到手指一点点压上去。"""
        m, d = self.m, self.d
        names = ("thumb_cmc_yaw", "thumb_cmc_pitch", "thumb_ip",
                 "middle_mcp_pitch", "middle_dip")
        n = max(1, int(seconds / m.opt.timestep))
        for i in range(1, n + 1):
            f = s0 + (s1 - s0) * i / n
            for k, jn in zip(HAND_KEYS, names):
                j = m.joint(f"{PRE}{jn}")
                d.ctrl[int(np.where(m.actuator_trnid[:, 0] == j.id)[0][0])] = self.hand[k] * f
            mujoco.mj_step(m, d)
            self.record()
            if viewer is not None:
                viewer.sync()
        self.settle(0.3, viewer)

    # -- startup: back up, hang, bend the wrist, lift, drive back in ------ #
    def move_base(self, dx, seconds, viewer=None):
        """把底盘（躯干 + 两个臂基座）沿 x 平移 dx 米 —— 相当于轮子前后移动。"""
        bodies = [self.m.body(n).id for n in
                  ("openarm_body_link0", "openarm_left_link0", "openarm_right_link0")]
        p0 = [self.m.body_pos[b].copy() for b in bodies]
        n = max(1, int(seconds / self.m.opt.timestep))
        for i in range(1, n + 1):
            for b, p in zip(bodies, p0):
                self.m.body_pos[b] = p + np.array([dx * i / n, 0, 0])
            mujoco.mj_step(self.m, self.d)
            self.record()
            if viewer is not None:
                viewer.sync()
            while self.paused():
                time.sleep(0.01)

    def ik_multi(self, pos, Rm, n=8):
        """多起点解 IK（单起点会掉进局部极小值，之前就把'手指朝下'误判成不可达）。"""
        lo = self.m.jnt_range[[self.m.joint(f"openarm_left_joint{k}").id
                               for k in range(1, 8)]][:, 0]
        hi = self.m.jnt_range[[self.m.joint(f"openarm_left_joint{k}").id
                               for k in range(1, 8)]][:, 1]
        rng = np.random.default_rng(1)
        best = (1e9, None)
        for i in range(n):
            seed = self.robot.arm("left").copy() if i == 0 else rng.uniform(lo, hi)
            q, e, _ = solve_ik(self.robot, "left", pos, Rm, seed=seed, iters=1200)
            if e < best[0]:
                best = (e, q)
        return best[1], best[0]

    def ramp_joints(self, q_target, seconds, viewer=None):
        """关节空间插值到 q_target（不跑 IK，跨底盘移动时用这个）。"""
        d = self.d
        q_now = d.qpos[self.arm_idx].copy()
        n = max(1, int(seconds / self.m.opt.timestep))
        for i in range(1, n + 1):
            self.robot.set_arm("left", q_now + (q_target - q_now) * i / n)
            mujoco.mj_step(self.m, d)
            self.record()
            if viewer is not None:
                viewer.sync()
            while self.paused():
                time.sleep(0.01)

    def startup(self, viewer=None, speed=1.0, open_s=0.2):
        """底盘后退 → 手垂下 → 腕弯 40° → 小臂抬起 → 底盘前进到桌前。

        桌子挡着的时候手放不下去，所以先退开；等手举起来了再开回来。
        三个姿态的关节角**先在原位算好**，底盘一动就只在关节空间插值——
        底盘移动后再解 IK 会换到另一个分支（实测误差 184 mm）。
        """
        base = np.column_stack([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])   # 手指朝下
        R_hang = R.axis_angle([0, 0, 1], np.deg2rad(240)) @ base       # 换个掌面朝向才可达
        R_bent = R.axis_angle([0, 1, 0], np.deg2rad(40)) @ R_hang

        q_hang, e1 = self.ik_multi(HANG_POS, R_hang)
        q_wrist, e2 = self.ik_multi(HANG_POS, R_bent)
        q_lift = self.q_home                       # 抬回 home 位姿（不要另找分支）
        print(f"  垂下/弯腕 IK 误差 {e1*1000:.0f}/{e2*1000:.0f} mm",
              flush=True)

        self.move_base(-BASE_BACK, 1.6 * speed, viewer)                # 后退
        self.ramp_joints(q_hang, 1.2 * speed, viewer)                  # 垂下
        hb = self.m.body(f"{PRE}hand_base_link").id
        p = self.d.xpos[hb]
        print(f"  垂下到位 ({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:.2f}) m", flush=True)
        self.ramp_joints(q_wrist, 0.7 * speed, viewer)                 # 弯腕
        self.ramp_joints(q_lift, 1.0 * speed, viewer)                  # 抬小臂
        self.move_base(+BASE_BACK, 1.6 * speed, viewer)                # 前进到桌前

    # -- the cycle ------------------------------------------------------- #
    def sequence(self, viewer, speed=1.0, hold=0.35, put_back=True, startup=False):
        """完整一轮。startup=True 时先走"垂落→弯腕→抬小臂"（实验性）。"""
        cb = self.m.body("cube").id
        close_s = 1.0 + self.squeeze
        open_s = 0.5
        pre = self.grasp + np.array([0, 0, 0.12])       # 抓取位正上方 12 cm
        z0 = self.d.xpos[cb][2]

        if startup:
            self.startup(viewer, speed)                  # 垂落 → 腕 → 小臂
        self.move(pre, 1.2 * speed, scale=open_s, viewer=viewer)          # 移到方块上方
        self.move(self.grasp, 0.8 * speed, scale=open_s, viewer=viewer)   # 垂直下降
        self.settle(0.35 * speed, viewer)      # 等伺服收敛，不然闭合时手还在飘
        hb = self.m.body(f"{PRE}hand_base_link").id
        land = np.linalg.norm(self.d.xpos[hb] - self.grasp) * 1000
        print(f"  落位误差 {land:4.1f} mm  （手根离计划抓取位多远；>3 mm 就可能夹空）",
              flush=True)
        self.close_hand(open_s, close_s, 0.8 * speed, viewer)   # 缓慢合拢（只动 ctrl）（位置直接给到位）
        self.settle(0.45 * speed, viewer)
        # 抬臂：只动臂的 ctrl，手保持合拢状态（不要碰手指 qpos）
        self.move(self.grasp + np.array([0, 0, self.lift]), 1.2 * speed, None, viewer)
        time.sleep(hold * speed)
        rise = (self.d.xpos[cb][2] - z0) * 1000
        print(f"  held: cube rose {rise:5.1f} mm", flush=True)

        if put_back:
            self.move(self.grasp, 1.2 * speed, None, viewer)             # 放回原位
            self.move(self.grasp, 0.6 * speed, scale=open_s, viewer=viewer)  # 张开
            self.move(pre, 0.8 * speed, scale=open_s, viewer=viewer)     # 退回上方
        return rise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cube", type=float, default=57.0, help="cube edge, mm")
    ap.add_argument("--phi", type=float, default=90.0, help="palm roll about the pinch axis")
    ap.add_argument("--theta", type=float, default=90.0, help="pinch axis direction (deg)")
    ap.add_argument("--squeeze", type=float, default=0.15)
    ap.add_argument("--lift", type=float, default=0.06, help="lift height, m")
    ap.add_argument("--speed", type=float, default=1.0, help="2 = twice as slow")
    ap.add_argument("--live", action="store_true", help="step physics inside the window")
    ap.add_argument("--startup", dest="startup", action="store_true", default=False,
                    help="从垂落姿态开始（实验性：先后退 0.6 m）")
    ap.add_argument("--no-startup", dest="startup", action="store_false",
                    help="跳过垂落，直接从桌面上方接近")
    ap.add_argument("--hang", nargs=3, type=float, metavar=("X", "Y", "Z"),
                    help="垂落时手根的位置（米），覆盖默认值")
    ap.add_argument("--save", type=str, default=None, help="write the recorded joint trajectory to this .npz")
    ap.add_argument("--once", action="store_true", help="one cycle, then hold it up")
    ap.add_argument("--from-camera", action="store_true",
                    help="用胸口相机估方块位姿，而不是写死坐标")
    ap.add_argument("--trials", type=int, default=0, help="跑 N 次，统计成功率（不开窗口）")
    ap.add_argument("--jitter", type=float, default=0.0, help="每次随机挪动方块 ±J mm")
    args = ap.parse_args()

    demo = Demo(cube=args.cube, phi=args.phi, theta=args.theta,
                squeeze=args.squeeze, lift=args.lift)
    if args.from_camera:
        est, reproj = cube_from_chest(demo.m, demo.d)
        if est is None:
            print("胸口相机没看到 ArUco，退回写死坐标", flush=True)
        else:
            truth = demo.d.xpos[demo.m.body("cube").id].copy()
            print(f"相机估位姿 {np.round(est,3)}（重投影 {reproj:.2f} px，"
                  f"误差 {np.linalg.norm(est - truth)*1000:.1f} mm）", flush=True)
            demo.cube_c = est
            demo.grasp = demo.cube_c - demo.Rh @ demo.mid

    print(f"tip gap {demo.gap:.1f} mm, cube {args.cube:.0f} mm, phi {args.phi:.0f}")
    print("left-drag rotate, wheel zoom, space=pause, r=restart, q=quit", flush=True)

    state = {"pause": False, "restart": False, "quit": False}

    def on_key(key):
        k = chr(key) if isinstance(key, int) else str(key)
        if k == " ":
            state["pause"] = not state["pause"]
        elif k in ("r", "R"):
            state["restart"] = True
        elif k in ("q", "Q"):
            state["quit"] = True

    if args.hang:
        global HANG_POS
        HANG_POS = np.array(args.hang)
        print(f"垂落位改为 {np.round(HANG_POS,3)}", flush=True)

    if args.trials:
        cb = demo.m.body("cube").id
        cq = int(demo.m.jnt_qposadr[demo.m.joint("cube_free").id])
        rng = np.random.default_rng(0)
        ok, rises = 0, []
        for i in range(args.trials):
            demo.reset()
            j = args.jitter / 1000.0
            demo.d.qpos[cq] += rng.uniform(-j, j)
            demo.d.qpos[cq + 1] += rng.uniform(-j, j)
            demo.d.qpos[cq + 2] += rng.uniform(-j, j)
            mujoco.mj_forward(demo.m, demo.d)
            demo.cube_c = demo.d.qpos[cq:cq + 3].copy()
            demo.grasp = demo.cube_c - demo.Rh @ demo.mid
            rise = demo.sequence(None, speed=args.speed, put_back=False,
                                 startup=args.startup)
            rises.append(round(rise, 1))
            ok += rise > 30
            print(f"  第 {i+1} 次: 抬起 {rise:5.1f} mm", flush=True)
        print(f"成功率 {ok}/{args.trials}   抬升 {rises}", flush=True)
        return 0

    if not args.live:                       # default: record first, then replay
        print("先录一段物理（约 10 秒，窗口随后打开）...", flush=True)
        cb = demo.m.body("cube").id
        traj = None
        for attempt in range(1, 5):
            demo.reset()
            demo.rec = []
            z0 = demo.cube_c[2]
            rise = demo.sequence(None, speed=args.speed, put_back=not args.once,
                                 startup=args.startup)
            print(f"  attempt {attempt}: cube rose {rise:.1f} mm", flush=True)
            if 20.0 < rise < 90.0:
                traj = demo.rec
                break
        demo.rec = None
        if traj is None:
            print("no stable run recorded - the contact solver is misbehaving; "
                  "try --once or --live", flush=True)
            return 1
        if args.save:
            arr = np.array(traj)
            names = [demo.m.joint(i).name for i in range(demo.m.njnt)]
            np.savez_compressed(args.save, qpos=arr, dt=demo.m.opt.timestep,
                                joints=np.array(names))
            print(f"wrote {args.save}: {arr.shape[0]} frames x {arr.shape[1]} qpos, "
                  f"dt={demo.m.opt.timestep}", flush=True)
        print(f"replaying {len(traj)} frames", flush=True)

    import mujoco.viewer as mjv
    try:
        ctx = mjv.launch_passive(demo.m, demo.d, key_callback=on_key)
    except TypeError:                                   # older mujoco
        ctx = mjv.launch_passive(demo.m, demo.d)
    with ctx as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTSPLIT] = False
        viewer.cam.lookat[:] = demo.cube_c + np.array([0, 0, 0.02])
        viewer.cam.distance = 0.5
        viewer.cam.azimuth = 205
        viewer.cam.elevation = -12
        demo.paused = lambda: state["pause"]

        def hold_until_key():
            """停住不动，等 r（重来）或 q（退出）。"""
            while viewer.is_running() and not state["quit"] and not state["restart"]:
                mujoco.mj_step(demo.m, demo.d)
                viewer.sync()
                time.sleep(0.002)

        if args.live:                       # 边算边显示（可能不稳定）
            while viewer.is_running() and not state["quit"]:
                if state["restart"]:
                    state["restart"] = False
                    demo.reset()
                if args.from_camera:          # 每轮重新看一眼方块
                    est, rep = cube_from_chest(demo.m, demo.d)
                    if est is not None:
                        demo.cube_c = est
                        demo.grasp = demo.cube_c - demo.Rh @ demo.mid
                demo.sequence(viewer, speed=args.speed, put_back=not args.once,
                              startup=args.startup)
                if args.once:
                    hold_until_key()
        else:                               # 回放录好的轨迹（稳）
            while viewer.is_running() and not state["quit"]:
                if state["restart"]:
                    state["restart"] = False
                for frame in traj:
                    if not viewer.is_running() or state["quit"] or state["restart"]:
                        break
                    while state["pause"]:
                        viewer.sync()
                        time.sleep(0.01)
                    demo.d.qpos[:] = frame
                    mujoco.mj_forward(demo.m, demo.d)
                    viewer.sync()
                    time.sleep(demo.m.opt.timestep)
                if args.once:
                    hold_until_key()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())