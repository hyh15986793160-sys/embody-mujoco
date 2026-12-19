# Gazebo 建图工具（可选、项目内自包含）

这个目录只服务于方案阶段 2.5：**借用 Gazebo Classic 产生一张 ROS `map_server` 格式的 `pgm+yaml`**。
它不是 `embody-mujoco` 的 MuJoCo 运行依赖，主流程的 Python 环境仍然是仓库根目录的 `.venv`。
建图完成后，MuJoCo 的地图导入、规划、控制和巡检都在仓库根目录及 `maps/` 内完成。

## 为什么放在这里

- 当前任务仓库是 `embody-mujoco`；地图默认直接存到 `../maps/`，不写入旧 yolo 项目。
- 仅依赖系统安装的 ROS 2 Humble、Gazebo Classic 11、`slam_toolbox`、`nav2_map_server`、
  `teleop_twist_keyboard`、`rviz2`（apt 软件，不是另一个课程仓库）。
- `ros_ws/src/limo_patrol_mapping` 是只负责建图的精简 ROS 包，不包含手势识别、UDP 桥或旧控制节点。
- `ros_ws/src/limo_description` 是从官方 `agilexrobotics/limo_ros2`（`humble`）嵌入的
  official LIMO description，当前实际使用 `urdf/limo_four_diff.xacro`：**四轮差速模式**，
  通过官方 `libgazebo_ros_diff_drive.so` 同时驱动前左/前右/后左/后右四个车轮。
  这是对官方源码的唯一集成改动：删除其 `odom:=/odometry` 重映射，让话题保持本项目的 `/odom`。
  保留全部 xacro 与两个 DAE 网格，去掉未使用的 STL；不再使用旧 `limo_car` 的“仅后轮驱动”。
- 官方 `agilexrobotics/Agilex-College` 的 `mujoco_demo/limo_pro` 也是四轮差速（四个 wheel hinge
  直接驱动）；本项目 MuJoCo LIMO 与之同为四轮差速，但尺寸/质量继续使用课程实车的 URDF 数值
  （track 0.14、wheelbase 0.20、r 0.045、base 2.1557 kg、wheel 0.5 kg），不照搬 LIMO Pro 的 0.13/0.05/3 kg。
- 这里的 `build/install/log` 都由 `.gitignore` 排除，可随时重建。

## 首次编译

必须在**系统 Python 3.10**下构建，不要在 `(embody-mujoco)` venv 里运行 ROS：

```bash
cd ~/embody-mujoco
deactivate 2>/dev/null || true
source /opt/ros/humble/setup.bash

cd ~/embody-mujoco/gazebo_mapping/ros_ws
colcon build --symlink-install --parallel-workers 2 --event-handlers console_direct+
```

## 一键建图（通用会话脚本）

```bash
cd ~/embody-mujoco
python3 gazebo_mapping/run_mapping.py
```

脚本会：

1. 如工作区还未编译，自动在这里 `colcon build`；
2. 清理残留 `gzserver/gzclient`，以 `gui:=false rviz:=true` 启动默认 `patrol_world.world`；
3. 等 `/map` 真正发布后，尝试新开一个 `LIMO Teleop` 终端运行键盘遥操作；
4. 你开完一圈回到运行脚本的终端按 Enter；
5. 自动发送零速，在 SLAM 仍在线时调用 `map_saver_cli` 保存到 `maps/my_map.pgm/.yaml`；
6. 关闭 launch/Gazebo，并调用项目 `.venv/bin/python scripts/map_builder.py --map ...` 生成 MuJoCo 场景/规划栅格。

常用参数：

```text
--world PATH       任意 Gazebo .world 文件；默认本包 patrol_world.world
--out PREFIX       输出地图前缀；默认 ~/embody-mujoco/maps/my_map
--no-rviz          不启动 RViz（虚拟机更省资源）
--no-convert       只保存 pgm+yaml，不自动调用 MuJoCo map_builder
--no-quality       转换但不运行自动质量验收
--build            源码变化后强制重建 ROS 工作区
--teleop manual    不自动开新窗口，只提示你在另一个终端运行 teleop
--keep-existing    不自动 pkill 残留 gzserver/gzclient
--auto             无人值守自动行驶扫图：走完覆盖路线后自动停车、保存、退出
--auto-route PATH  自动司机的路线 YAML；默认包内 config/arena_tour.yaml
```

例：换一个世界、换一个输出名、无 RViz：

```bash
python3 gazebo_mapping/run_mapping.py \
  --world /absolute/path/to/another.world \
  --out maps/another_map --no-rviz
```

键盘遥操作：终端先 `z` 降速；`i` 前进、`,` 后退、`j` 左转、`l` 右转、`k` 立刻停车。
若自动弹窗失败，脚本会打印手动开 teleop 的完整命令。

## 全自动建图（当前 arena 无需键盘）

```bash
cd ~/embody-mujoco
python3 gazebo_mapping/run_mapping.py --auto --out maps/my_map_auto
```

`--auto` 会启动 `limo_patrol_mapping/auto_mapper`：它订阅 `/odom`、只向 `/cmd_vel` 发
`linear.x/angular.z`，逐点“原地转向 → 直线行驶并修正航向 → 近点减速 → 停稳”，按
`config/arena_tour.yaml` 自动走完 8 m×8 m arena（包括两个西侧房间），回起点后停车。
随后 `run_mapping.py` 在 SLAM 仍在线时自动保存地图、关闭 launch、调用 `map_builder`。
无需人工按 Enter，也无需遥操作窗口。

自动模式默认路线时限已设为 480 s（看门狗 540 s）。如果仍然超时、司机异常退出或只走了
部分路线，脚本**不会直接丢图**：它会先停车，再把当前 `/map` 保存为
`<输出前缀>_partial.pgm/.yaml` 并照样生成 MuJoCo 网格，最后以非 0 状态码说明未完整完成。
只有日志出现 `AUTO_MAPPER_DONE success=True ... reason=route_complete`，才表示自动化路线
11/11 全部到位并已保存为正常输出名。随后 `run_mapping.py` 会自动调用
`scripts/check_map.py` 对落盘地图做质量硬检查并输出 `reports/<地图名>_quality.json`；
最终日志 `QUALITY=PASS` 且进程返回 0，才表示“路线完成 + 地图质量自动验收通过”。

## 自动地图质量验收 `scripts/check_map.py`

```bash
cd ~/embody-mujoco
.venv/bin/python scripts/check_map.py \
  --map maps/my_map_auto.yaml \
  --waypoints maps/my_waypoints.yaml \
  --json-out reports/my_map_auto_quality.json
```

`--profile patrol_world`（默认）会检查默认 8×8 m 场地的期望覆盖率、四面外墙、两面隔墙、
中央柱的表面是否都被占据栅格扫到；generic world 用 `--profile generic`。
两种 profile 都检查已知区域比例、空闲面积、小碎点噪声比例、最大自由连通区域是否被墙闭合。
提供 `--waypoints` 时再检查每个巡检点原始占用为自由且在安全膨胀栅格内空闲、
每段相邻点及 `loop: true` 回程的 A* 连通性并给出各段规划长度。
阈值可通过 `--min-known`、`--min-free`、`--max-noise`、`--min-boundary-wall` 等显式覆盖。
退出码 `0` 通过、`1` 未通过、`2` 输入无法解析。

说明：`--auto` 的默认路线是为 `patrol_world.world` 设计的无碰撞覆盖路线；换完全不同的
world 时，通过 `--auto-route another_route.yaml` 提供该场的路线（坐标为 odom/map 世界坐标）。
它在已有边界/障碍的已知场地内自动行驶，**不是**在任意未知迷宫里做 frontier exploration。
自动司机到达每个 waypoint 的日志、命令和总时间都会打印，并按 odom 闭环控制，不靠盲定时。

## 手工方式（排错用）

终端 A：

```bash
source /opt/ros/humble/setup.bash
source ~/embody-mujoco/gazebo_mapping/ros_ws/install/setup.bash
ros2 launch limo_patrol_mapping mapping_sim.launch.py gui:=false rviz:=true
```

终端 B：

```bash
source /opt/ros/humble/setup.bash
source ~/embody-mujoco/gazebo_mapping/ros_ws/install/setup.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

终端 C（建图 launch 仍运行时保存）：

```bash
bash ~/embody-mujoco/gazebo_mapping/ros_ws/src/limo_patrol_mapping/scripts/save_map.sh \
  ~/embody-mujoco/maps/my_map
```

## 默认世界 `patrol_world.world`

8 m×8 m 封闭场地：外边墙 + 两面房间隔墙 + 中央障碍，墙高 0.8 m、厚 0.15 m，
门洞/通道 >2 m；初始位姿 `(0,0,0)`，四周留足激光建图特征。
LIMO 使用官方 `limo_description/urdf/limo_four_diff.xacro`：四个轮子都由差速插件驱动，
`laser_link` Sensor 输出 `/scan`（10 Hz，120 线，0.3–15 m，带 0.01 m 高斯噪声），
`/imu/data` 由官方模型发布，`/odom` 由四轮差速插件发布。**不启动**
`gesture_commander`、fake、`limo_base`。官方不同历史模型文件的轮距字段并不一致
（旧 `limo_ackerman` 用 0.14，`limo_four_diff` 用 0.13/插件 0.172，实车驱动源码用 0.172）；
本项目 MuJoCo 明确按课程 URDF 的 0.14 建模，Gazebo 直接采用官方四差速模型默认值。
