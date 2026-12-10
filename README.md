# OpenArm + Linker Hand O6 · MuJoCo 仿真

一个可以直接打开的 MuJoCo 场景：**OpenArm v10 双臂 + 灵心巧手 O6 灵巧手 ×2**。
URDF 全部来自官方仓库，转换脚本、交互窗口、无界面渲染 demo、Python 控制接口都在这里。

![OpenArm + Linker Hand O6](docs/hero.png)

---

## 0. 新机器上跑起来（Windows / 只想看抓取的先看这节）

```powershell
# 1) 克隆到「纯英文路径」——MuJoCo 在 Windows 上打不开中文路径
git clone https://github.com/suifeng1998572/openarm-o6-sim.git E:\o6sim
cd E:\o6sim

# 2) 建虚拟环境、装依赖（约 3 分钟，mujoco 自带渲染后端，不用 ROS）
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3) 先自检，再跑抓取演示
.\.venv\Scripts\python.exe scripts\pinch_reach.py                # 只算几何，2 秒
.\.venv\Scripts\python.exe scripts\pinch_table.py --render       # 抓一次 + 出四帧图
.\.venv\Scripts\python.exe scripts\watch_pinch_table.py --live   # 窗口演示
```

模型、网格、贴图都在仓库里（`assets/`，81 个文件），**不需要联网拉资源**。

如果工作区路径里有中文，两种办法：克隆到 `E:\o6sim` 这类英文路径；
或者建一个目录联接 `mklink /J E:\o6sim <中文路径>`，然后**从 `E:\o6sim` 进去跑**。

常见坑：

| 报错 | 原因 |
|---|---|
| `Error opening file` / 路径成乱码 | 当前目录是中文路径，MuJoCo 的 C++ 层读不了 |
| `No module named mujoco` | 用了系统 Python，要用 `.venv\Scripts\python.exe` |
| `out/` 不存在 | `out/` 不入库，`mkdir out` 或在脚本里改输出路径 |

更细的文档：`docs/PROBLEMS_AND_FIXES.md`（踩过的坑）、`docs/o6_pinch_geometry.md`（几何）、
`docs/sim2real.md`（上真机）、`docs/CHANGELOG.md`（版本）。

---

## 1. 快速开始

```bash
git clone https://github.com/suifeng1998572/openarm-o6-sim.git
cd openarm-o6-sim
python3 -m pip install -r requirements.txt

make check     # 无界面自检：加载模型、打印自由度 / 执行器 / TCP
make view      # 打开 MuJoCo 交互窗口（鼠标左键旋转、右键平移、滚轮缩放、Ctrl+右键施力）
make demo      # 窗口里播放脚本动作：张手 -> 握拳 -> 抬臂 -> 张开
make demo-front # 不弹窗，直接渲染 PNG 帧 + GIF 到 out/
python3 scripts/demo.py --camera pair   # 手部特写版本
```

依赖：`mujoco>=3.0`、`numpy`、`Pillow`；重新生成 URDF 时需要 ROS 2 的 `xacro`
（本机 `/opt/ros/humble`）；渲染 MP4 需要 `ffmpeg`（可选）。

查看器/渲染在本机走 Mesa 软件渲染（`libGL error: failed to load driver: iris` 属正常噪声）。

## 2. 目录结构

```
sim/
├── assets/
│   ├── openarm_description/     # OpenArm 官方描述包（urdf/xacro + STL 网格）
│   ├── o6/{left,right}/         # Linker Hand O6 官方 URDF + OBJ 碰撞网格
│   └── ros_env/                 # 假的 ament 前缀，让 xacro 的 $(find openarm_description) 可用
├── urdf/
│   ├── openarm_bimanual.urdf    # ① xacro 展开结果：只有 OpenArm 双臂
│   └── openarm_o6.urdf          # ② 装上两只 O6 的完整 URDF（仿真用，相对路径网格）
├── mjcf/
│   └── openarm_o6.xml           # ③ MuJoCo 场景（地面/灯光/相机/执行器/keyframe）
├── scripts/
│   ├── fetch_assets.py          # 从 GitHub 拉 O6 的 URDF + 网格
│   ├── build_urdf.py            # xacro 展开 + 安装手 + 改写网格路径
│   ├── urdf2mjcf.py             # URDF -> MJCF（网格 scale、材质、接触掩码、执行器、home）
│   ├── openarm_o6.py            # Python API：OpenArmO6
│   ├── sim.py                   # 交互窗口 / 单帧渲染 / 无界面步进
│   └── demo.py                  # 脚本动作 + 渲染成 PNG/GIF/MP4
├── vendor/                      # 上游仓库的只读副本与元数据（不参与运行）
└── out/                         # 渲染输出
```

## 3. 数据来源（都是官方仓库）

| 部件 | 仓库 | 用到的内容 |
|---|---|---|
| OpenArm v10（本体 + 双臂） | `github.com/enactic/openarm_description` | `urdf/robot/v10.urdf.xacro` + STL 网格 |
| 灵心巧手 O6 | `github.com/linker-bot/linkerhand-urdf` | `O6/{left,right}/linkerhand_o6_*.urdf` + `meshes/collision/*.obj` |
| 参考实现 | `github.com/linker-bot/linkerhand-sim` | `linker_hand_mujoco_ros2`（关节限位、执行器/接触参数的参考，见 `vendor/_meta/`） |

`scripts/fetch_assets.py` 只下载 O6 的 URDF 与 OBJ 碰撞网格（约 400 kB）。上游的**可视网格是
`.glb`**，MuJoCo 读不了 glTF，所以仿真里 O6 的几何用官方 OBJ 碰撞网格（低模、形状正确），
需要高模再执行 `python3 scripts/fetch_assets.py --with-glb`。

## 4. 模型规格

* 46 个 body、**36 个关节 / 36 个位置执行器**：每条臂 7 个 + 每只手 11 个
* 时间步 2 ms，`implicitfast` 积分器，`elliptic` 锥 + `impratio=10`（方便抓取）
* 关键帧 `home`：双肘微屈、掌心相对、手指朝前，双臂镜像对称
* 关节名与 URDF 完全一致（ROS 代码可直接对齐）：

```
openarm_left_joint1 ... openarm_left_joint7      # 右臂 right
left_lh_thumb_cmc_yaw / _cmc_pitch / _ip          # 拇指 3 DOF
left_lh_{index,middle,ring,pinky}_mcp_pitch       # 四指根部
left_lh_{index,middle,ring,pinky}_dip             # 四指末端
# 右手前缀为 right_rh_*
```

执行器名统一为 `act_<joint>`，`ctrl` 即目标关节角（rad），`forcerange` 取自 URDF 的 effort。

**接触掩码**：位 0 = 地面/物体，位 1 = 左链，位 2 = 右链。左链只与「地面 + 右链」碰撞，
右链只与「地面 + 左链」碰撞——因为碰撞网格是简化件，同一条链内部自碰会打架
（原模型在 home 处腕部会互相嵌入 3 mm）。这样既消除抖动，又保留双手互碰和抓取。全零初始接触，
重力下沉 < 1 cm。

## 5. 工作流（改了参数就重跑）

```
xacro  v10.urdf.xacro (bimanual)  ──┐
                                    ├─ ① build_urdf.py ── ② urdf2mjcf.py ──> mjcf/openarm_o6.xml
O6 URDF (left/right)  ──────────────┘
```

```bash
make urdf   # ① 展开 OpenArm xacro、安装两只 O6、把 package:// 与 glb 改写成相对路径
make mjcf   # ② 转 MuJoCo：网格 scale(mm)、惯性张量旋转到 body 系、材质、接触掩码、执行器、home
make all    # 两步一起
```

* **安装位姿**在 `scripts/build_urdf.py` 的 `MOUNT`（法兰 → 手基座）与 `TCP`（指尖中心）里，
  当前是**名义值**：`xyz = 0 0 0.05`，`rpy = 0 0 ±90°`。换真实转接板后改这里并重建。
* **home 姿态**在 `scripts/urdf2mjcf.py` 的 `HOME_LEFT` / `MIRROR_SIGN`（右臂镜像规则：除肘关节外全部取反），
  用阻尼最小二乘 IK 解出来的。
* 手部 11 个关节在真机上是由 6 个电机耦合驱动的，仿真里**全部独立可驱动**，
  `OpenArmO6.set_hand()` 按 LinkerHand SDK 的 6 通道约定做比例映射（见下）。

## 6. Python 用法

```python
import sys; sys.path.insert(0, "scripts")
from openarm_o6 import OpenArmO6, arm_joints, hand_joints

robot = OpenArmO6()                       # 加载 mjcf/openarm_o6.xml，回到 home
robot.set_arm("left", [0, 0.3, 0, 1.2, 0, 0, 0])   # 7 个关节角 [rad]
robot.set_hand("right", [1, 0.3, 0.8, 0, 0, 0])    # 6 通道 0..1
robot.hold(1.0)                                   # 走 1 s 物理
print(robot.tcp("right"))                         # 指尖位姿（site: *_o6_tcp）
```

`set_hand` 的 6 个通道与 LinkerHand SDK 一致：
`[拇指弯曲, 拇指横摆, 食指弯曲, 中指弯曲, 无名指弯曲, 小指弯曲]`，
每个通道按各关节自身行程的比例分配到对应关节（拇指 3 个、其余手指各 2 个）。
另有 `open_hand / close_hand / pinch` 快捷方法。

想在 MuJoCo 里挂自己的控制器，直接读 `robot.model` / `robot.data` 即可；
`ctrl` 顺序与 `model.actuator(i).name` 对应，可以用
`robot.data.ctrl[robot._aadr["openarm_left_joint1"]] = q` 这种写法。

## 7. 和 ROS 2 工作区的关系

原项目中的 `openarm_o6_ws` 是 ROS 2 工作区（本仓库未包含）（MoveIt、ros2_control、真机驱动）；这里只做 MuJoCo 仿真，
两者独立。仿真里的关节名/前缀与那个工作区的 `openarm_o6_description` 保持一致，
以后要做「仿真联调 ROS 2」时可以把 `mjcf/openarm_o6.xml` 的 `ctrl` 桥到 `joint_states`。

## 8. 已知限制

1. **安装位姿与 TCP 是名义值**，不是实测转接板几何；换硬件后必须更新 `MOUNT` / `TCP`。
2. O6 可视网格是 `.glb`，MuJoCo 不支持，仿真用 OBJ 碰撞网格代替（外观略糙，形状正确）。
3. 6 通道 → 11 关节的映射是按行程的比例近似，不是 LinkerHand 固件里的标定曲线。
4. 手部关节在真机上 6 电机耦合，仿真里当作 11 个独立电机；做抓取规划时请注意这点。
5. 本机无独立显卡，交互窗口和渲染走软件渲染（Mesa/llvmpipe），帧率不高属正常。

## 9. 视觉抓取仿真

仓库包含可直接加载的 `urdf/` 与 `mjcf/` 模型，以及 RGB 相机 + ArUco 位姿估计 + IK 抓取脚本。运行已有模型不需要 ROS 2；重新展开 xacro 时才需要 ROS 2。

```bash
python3 scripts/grasp_sim.py --single
python3 scripts/grasp_sim.py --single --record
# 修改场景后重新生成：
python3 scripts/build_grasp_scene.py
```

无显示器渲染可尝试 `MUJOCO_GL=egl`；软件渲染可尝试 `MUJOCO_GL=osmesa`，需系统提供对应的 OpenGL 库。

`out/` 为运行生成目录，不随仓库上传。上游模型、网格和参考代码的来源见第 3 节；其授权以对应上游仓库为准。
