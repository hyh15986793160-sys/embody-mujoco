# MuJoCo Car Project

这是一个基于 MuJoCo 的差分驱动机器人仿真与控制研究项目。

## 项目概览

本项目实现了从物理仿真、环境封装到路径规划和控制器的完整技术栈：

- **`env/`**: 基于 MuJoCo 的物理仿真环境封装。
  - `DiffDrive_Env.py`: Gym 风格的环境接口。
  - `robot.py`: 机器人状态获取与底层控制 API。
- **`planning/`**: 路径规划算法。
  - `a_star.py`: 2D 网格地图上的 A* 算法。
  - `RRT/`: RRT 及其变体实现。
- **`control/`**: 控制器实现。
  - `mpc_casadi.py`: 基于 CasADi 和 IPOPT 的模型预测控制 (MPC)。
- **`utils/`**: 通用工具。
  - `gridmap_2d.py`: 2D 栅格地图构建与查询。

## 环境安装

本项目使用 [uv](https://github.com/astral-sh/uv) 进行依赖管理。

1. **安装 uv** : 以管理员身份打开PowerShell，执行：

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **同步依赖**: 在项目根目录下运行：

    ```powershell
    uv sync
    ```

## 快速开始

可以使用 `uv run` 直接运行示例脚本来查看仿真效果：

### 1. A* 规划与 MPC 跟踪

演示在栅格地图上进行 A* 寻路，并使用 MPC 跟踪生成的路径：

```powershell
uv run test_a_star.py
```

| ![原始栅格地图](media/grid_map.png) | ![A*规划路径叠加结果](media/grid_map_with_path.png) |
| :--------------------------------- | :----------------------------------------------- |

*左：原始栅格地图 | 右：A*规划路径*  

**演示视频**  
![A*规划与MPC跟踪演示](media/videos/A_Star_MPC.gif)  

### 2. 其他示例

你可以探索项目根目录下的其他测试脚本：

- `test_rrt.py`: RRT 路径规划+ MPC跟踪
![RRT*规划与MPC跟踪演示](media/videos/RRT_Star_MPC.gif)  
- `test_mpc.py`: 单独的 MPC 跟踪测试
![MPC跟踪演示](media/videos/mpc.gif)  
- `test_rl.py`: PPO模型测试
![RL演示](media/videos/rl.gif)  
- `test_dwa.py`: 动态窗口法 (DWA) 路径规划+ MPC跟踪


---

## 本次改进与新增（2026-12-16）

本项目在上游基础上完成了轨迹跟踪相关的功能拓展与控制优化，详见根目录 `实验报告.md`：

- **实时轨迹显示**：窗口内红色细点为参考轨迹、亮青色曲线为小车实际轨迹，并按真实控制周期（20 Hz）播放；
- **离线更换轨迹**：在 `control/TrajectoryGenerator.py` 中新增 `custom` 点列轨迹类型；
- **图片笔迹 → 轨迹**：`utils/image_to_path.py` 支持将外部线稿/笔迹图片转为轨迹（背景色分割、骨架化、欧拉路径排序、闭环判定、样条平滑、尺度映射），配套 `test_track_image.py`；
- **优化版跟踪**：`utils/speed_profile.py` 实现曲率感知速度规划与参考速度前馈，`test_track_image_opt.py` 提供可调 MPC 参数与 `--headless` 指标评测；
- 修复 `env/mujoco_visualization.py` 中 `draw_line_segment` 的几何计数 bug。

快速运行（Windows 原生，conda 环境需含 mujoco / numpy / scipy / casadi / matplotlib / mediapy / opencv-python-headless / scikit-image）：

```bat
python utils/image_to_path.py --image media/case_scribble.png --world-width 4
python test_track_image.py --image media/case_scribble.png --duration 45
python test_track_image_opt.py --image media/case_scribble.png
python test_track_image_opt.py --image media/case_scribble.png --headless
```

原始项目来自 [Hucheyu1/Mujoco_MobileRobot](https://github.com/Hucheyu1/Mujoco_MobileRobot)（上游仓库未附许可证，仅用于课程学习与实验），本仓库在此基础上进行修改与扩展。

---

## LIMO MuJoCo 巡检项目（课程实车 URDF）

本分支在原有 MuJoCo 移动机器人项目上新增了完整的课程 LIMO 巡检子项目：

- **模型/适配**：`env/assets/limo/limo.xml`（四轮差速，track 0.14、wheelbase 0.20、r 0.045、base 2.1557 kg + 四轮各 0.5 kg）、`env/robot.py::LimoRobot`、`env/limo_env.py`。
- **地图转换**：`scripts/map_builder.py` 把 ROS `map_server` 的 `pgm+yaml` 转成 `GridMap2D` 规划栅格和带 `ob_*` boxes 的 MuJoCo 场景。
- **巡检主程序**：`scripts/run_patrol.py`，A* + 安全平滑 + 原有 `MPCController`，支持 `--headless` 验收、MuJoCo GUI 与 `--realtime-factor` 慢放。
- **质量与标定**：`scripts/check_map.py` 自动检查地图；`scripts/annotate_waypoints.py` 在浏览器中按顺序点选巡检过程点、自动分类转角并验证 A* 连通。
- **Gazebo 建图工具**：`gazebo_mapping/`（项目内自包含，不再依赖旧 yolo 仓库）；使用官方 `limo_description/limo_four_diff.xacro` 四轮差速模型、自写 8 m×8 m arena、`slam_toolbox` 与 `nav2_map_server`。支持手动建图流程与已知场地的固定路线 `--auto` 模式。
- **自动验收**：`test_limo_map.py`（11项测试）；`maps/demo_map.*` 为自测兜底，`maps/my_map.*` 与 `maps/waypoints.*` 为虚拟机上真实验收地图/路线。
- **报告与待办**：
  - [LIMO巡检_任务报告.md](LIMO巡检_任务报告.md)：我们做了什么、做到什么程度、具体怎么建图/标注/在MuJoCo运行、官方依据和 sim-to-real 差异。
  - [LIMO巡检_实车部署TODO.md](LIMO巡检_实车部署TODO.md)：后续真实小车闭环待做清单，本轮未实施。

阶段状态：**Gazebo/SLAM 建图 → 地图验收 → 关键点标定 → MuJoCo 五点闭环巡检全部通过自动验收；实车部署仍为待办。**
