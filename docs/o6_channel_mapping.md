# O6 的 6 通道 → 11 关节映射（官方，实测可用）

来源：**github.com/openarmx/openarmx_hands**
`openarmx_linker_o6_c/hands_description/src/description/joint_mapping.cpp`

```cpp
kO6LeftMax    = {0.58, 1.36, 1.60, 1.60, 1.60, 1.60};   // 六个通道各自的最大弧度
kO6LeftDirect = {-1, -1, -1, -1, -1, -1};                // 全部反向
kOpenPose     = {200, 255, 255, 255, 255, 255};          // 张开位
```

## 换算

```
弧度_i = Max_i × (255 − 界面值_i) / 255        （Direct = -1，即 255 = 完全张开）
```

| 通道 | URDF 关节 | 最大值 |
|---|---|---|
| 1 拇指弯曲 | `thumb_cmc_pitch` | 0.58 rad (33°) |
| 2 拇指横摆 | `thumb_cmc_yaw` | 1.36 rad (78°) |
| 3 食指 | `index_mcp_pitch` | 1.60 rad (92°) |
| 4 中指 | `middle_mcp_pitch` | 1.60 rad |
| 5 无名指 | `ring_mcp_pitch` | 1.60 rad |
| 6 小指 | `pinky_mcp_pitch` | 1.60 rad |

## 两个关键结论

1. **只有 6 个关节被驱动。** `thumb_ip` 和四个 `*_dip` **不在映射表里** ——
   真机上它们是肌腱联动的被动关节，不是独立电机。
   仿真里若把它们当独立关节按比例驱动，等于装了 11 个电机，姿态必然不对。
2. **DIP 必须跟 MCP 联动**（`dip = k × mcp`）。k 的具体值代码里没有，
   实测 k=0（不联动）时指尖距 93 mm，k=1.2 时 72 mm —— **联不联动差 20 mm**，
   所以这一项不能省。k 的精确值需要实机测量。

## 按官方映射算出的模型极限

用真机那组 `161 / 37 / 255 / 161 / 250 / 250`：

```
thumb_cmc_pitch 0.214 rad (12°)
thumb_cmc_yaw   1.163 rad (67°)
index_mcp       0      (255 = 完全伸直)
middle_mcp      0.590 rad (34°)
ring/pinky_mcp  0.031 rad
```

- 中指只弯 34° —— 这不是握持姿态，更像半张开；
- 即使把中指弯到极限（界面值 0 → 92°），**模型里拇指-中指指尖距最小也只有 66 mm**；
- 魔方 57 mm，**夹不到**。

→ 模型的指尖可达距离比真机短约 **9 mm**（或拇指伸展不足）。
这一条需要用真机实测确认：真机握住 57 mm 魔方时，拇指尖到中指尖的距离应该正好 ≈ 57 mm。
