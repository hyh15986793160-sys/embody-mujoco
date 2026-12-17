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
