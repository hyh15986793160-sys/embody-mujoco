# LIMO MuJoCo 巡检 · WIP 分支说明

> 分支：`feature/limo-patrol-wip`  
> 基线：`main` / `211a862`  
> 状态：**开发中草稿，不是最终验收版本**。请勿把本分支合并到 `main` 当作完成品。

## 本分支已经写好的模块

| 路径 | 作用 | 当前状态 |
|---|---|---|
| `env/assets/limo/limo.xml` | 按课程 LIMO URDF 参数手写的四轮差速 MJCF；0.14 轮距、0.20 轴距、0.045 轮半径、2.1557 kg 底盘 + 4×0.5 kg 车轮；4 个速度执行器、4 个 `jointvel` 传感器 | 本机加载通过；直行/转向数值冒烟通过 |
| `env/assets/limo/scene_template.xml` | `map_builder` 的地图障碍注入模板 | 已写 |
| `env/robot.py` | 保留原 `Robot`，追加 `LimoRobot`，提供 `set_ctrl/get_state/get_pos/get_yaw/get_wheel_speeds/is_collid` | 本机直行/转向冒烟通过 |
| `env/limo_env.py` | LIMO 的 MuJoCo 环境封装，默认 20 Hz 控制（10×5 ms 物理步） | 已写，未做正式自动测试 |
| `utils/gridmap_2d.py` | 追加 `GridMap2D`：从 ROS occupancy 图像构造与 A* 同接口的栅格；翻 y 轴、未知区保守阻挡、按机器人外接圆+余量+半格膨胀 | 逻辑检查通过 |
| `scripts/map_builder.py` | pgm+yaml → `ob_*` box 障碍（矩形合并）+ 四面边界墙 + 膨胀规划栅格 `.npz/.npy` | 在 6 m×6 m demo 上通过 |
| `maps/demo_map.pgm/.yaml`、`demo_waypoints.yaml` | 120×120、0.05 m 分辨率的 6 m 测试地图与 A/B/C 巡检点 | 可用于单测 |
| `scripts/run_patrol.py` | A* + 路径 shortcut/圆角平滑 + 现有 `MPCController` + 四轮 LIMO 的巡检原型 | **部分通过，回程未通过** |
| `gazebo_mapping/` | 可选、项目内自包含的 Gazebo Classic 建图工具：独立 ROS 2 包 `limo_patrol_mapping`、嵌入的官方 `limo_description` 四轮差速模型、8 m×8 m 测试 arena、通用 `run_mapping.py` | Gazebo 已从“仅后轮驱动”修正为官方四轮差速；待虚拟机重编译验证 |
| `gazebo_mapping/run_mapping.py --auto` | 自动司机节点：`/odom` 闭环转向/直行/减速，按 `config/arena_tour.yaml` 覆盖当前 arena，完成后自动保存/退出 | 已写并推送分支；待虚拟机实跑验证 |

## 目前已经验证的

- 宿主机隔离 Python 3.12 环境，版本与虚拟机一致：MuJoCo 4.2.0、NumPy 2.5.5、SciPy 1.18.1、CasADi 3.8.2。
- LIMO 总质量 4.1557 kg；执行器/传感器数量为 4。
- 开环直行 2 m：位置误差约 0.7 mm，满足 <5 cm。
- 原地转向：模型可稳定完成转向，但四轮滑移转向存在低速死区和明显转向迟滞，不能当理想单轮车直接跟踪。
- demo 地图：120×120，占用 1869、空闲 12055、未知 476 格；默认安全膨胀后 A/B/C 均落在自由区，A* 三段均有解。
- `map_builder` 在 demo 上生成 8 个合并障碍 + 4 个边界墙，共 12 个 `ob_*` geom；生成场景可被 MuJoCo 加载。
- 巡检原型在本机已让 LIMO 无碰撞到达 **A→B、B→C**，到点误差约 0.15–0.18 m（贴近当前容差），并已加入原地对准下一段航向的逻辑。

## 尚未完成 / 已知失败

- **C→A 尚未通过**：低速转向死区、较大的最小转弯半径与回程连续弯叠加，原型会偏离并碰到 `ob_*` 障碍；需要做曲率降速、转向指令补偿或合适的分段停车对准。
- 到点半径暂时依赖 0.17–0.18 m 才稳定，余量偏小，需要继续调控制器。
- `test_limo_map.py` 正式自动断言还没写。
- `gazebo_mapping/` 的独立 ROS 工作区尚未在虚拟机重新编译/完整回归；此前旧 `yolo-ros` 分支上的同名建图包已实测 `/scan≈9.99 Hz`、`/odom≈100 Hz`、`slam_toolbox` 收到扫描并生成地图。
- 虚拟机已保存第一张 `maps/my_map.pgm`、`maps/my_map.yaml`（158×158、0.05 m、origin≈[-3.94,-3.94,0]）；尚未做栅格连通性/噪点/巡检点适用性检查，也尚未提交到本分支。
- 早期手搭的 `limo_car + 仅后轮 diff_drive` Gazebo 模型不是官方驱动方式，已由嵌入的官方 `limo_description/urdf/limo_four_diff.xacro`（四轮差速插件）取代；官方模型自带 `/imu/data`，但当前巡检/SLAM 只依赖激光与里程计。
- 尚未用真实 SLAM 地图验证；GUI viewer / 录制 / 最终 README 与实验报告尚未补全。

## 在虚拟机中快速验证本分支现有部分

```bash
cd ~/embody-mujoco
source .venv/bin/activate

# 1) 直接加载 LIMO 模型（不生成地图场景）
python scripts/map_builder.py --map maps/demo_map.yaml

# 2) 生成 demo 场景和膨胀栅格；查看脚本输出里的 scene / grid_file
python - <<'PY'
import mujoco
m = mujoco.MjModel.from_xml_path("env/assets/limo/limo.xml")
print("nbody", m.nbody, "nu", m.nu, "nsensor", m.nsensor)
print("mass", m.body_subtreemass[1])
PY

# 3) 跑当前巡检原型（预期：能到 B、C，C→A 会失败；所以命令最终返回非 0）
python scripts/run_patrol.py --headless --arrival-radius 0.18 --report reports/wip_patrol.json || true
```

> 注：`run_patrol.py` 目前仍是开发原型，上面命令用于复现进度和日志，不代表验收通过。
