# LIMO 巡检 · 实车闭环待做清单（TODO）

> 状态：**尚未实施，仅记录下一阶段方案**。  
> 当前已完成并验收的是 MuJoCo 仿真闭环，以及从 Gazebo/SLAM 得到真实 `pgm+yaml` 后在地图上标定、导入 MuJoCo 巡检的工具链。  
> 本文件把“实车现场建图 → 标注巡检过程点 → 实车按点巡检”列为后续工作，**不在本次提交中新增实车控制代码**。

## 0. 目标使用流程

```text
实车现场（LIMO + 激光 + 官方 limo_base 驱动）
        │
        ├─ 手动遥控 / 官方建图工具走一圈
        ▼
/scan + /odom → slam_toolbox → /map → map_saver_cli
        │
        ▼
maps/my_map.pgm + maps/my_map.yaml
        │  本项目 scripts/check_map.py --profile generic（+ robot_radius/margin 实车值）
        ▼
scripts/annotate_waypoints.py 现场标定过程点 → maps/waypoints.yaml
        │
        ▼
实车巡检后端：读取实车 odom，复用 A* / 平滑 / MPC，仅输出 /cmd_vel
        │
        ▼
实车沿过程点巡检（限速、失控/偏离/超时保护、人工急停优先）
```

当前 MuJoCo `run_patrol.py` 与真实小车的差异、以及哪些工具可复用，见 [LIMO巡检_任务报告.md](LIMO巡检_任务报告.md)。

## 1. 官方参考与合并原则

优先参考 AgileX 官方仓库 `agilexrobotics/limo_ros2` 的 `humble` 分支；只读取/嵌入需要的内容，不修改官方上游：

- 硬件驱动：[limo_base](https://github.com/agilexrobotics/limo_ros2/tree/humble/limo_base)
  - [limo_base.launch.py](https://github.com/agilexrobotics/limo_ros2/blob/humble/limo_base/launch/limo_base.launch.py)：官方实车驱动节点、串口/里程计/IMU/状态发布入口；
  - [start_limo.launch.py](https://github.com/agilexrobotics/limo_ros2/blob/humble/limo_base/launch/start_limo.launch.py) 与 [open_ydlidar_launch.py](https://github.com/agilexrobotics/limo_ros2/blob/humble/limo_base/launch/open_ydlidar_launch.py)：整机/激光辅助 launch；
  - [limo_driver.cpp](https://github.com/agilexrobotics/limo_ros2/blob/humble/limo_base/src/limo_driver.cpp)、[limo_driver.h](https://github.com/agilexrobotics/limo_ros2/blob/humble/limo_base/include/limo_base/limo_driver.h)：`/cmd_vel` → 运动模式处理、`/odom`、`/limo_status`、`/imu`；
  - [limo_protocol.h](https://github.com/agilexrobotics/limo_ros2/blob/humble/limo_base/include/limo_base/limo_protocol.h)：`MODE_FOUR_DIFF=0x00`、`MODE_ACKERMANN=0x01`、`MODE_MCNAMU=0x02`。
- 官方模型：[limo_description](https://github.com/agilexrobotics/limo_ros2/tree/humble/limo_description)；其中本项目 Gazebo 已在用 `urdf/limo_four_diff.xacro`。
- 原方案边界提醒：原《Agent 方案》写的是“只在 MuJoCo 内部闭环，不做 ROS 2 桥接”。**实车后端是后来新增的部署目标，应作为独立可选模块合并，不能把 ROS/rclpy 依赖塞进 MuJoCo 核心 `env/`/`planning/`/`control/`。**

合并方式建议：

1. 在 `gazebo_mapping/ros_ws/src/limo_patrol_mapping` 中新增实车 launch/配置，复用官方 `limo_base` 与 `ydlidar` launch；不 fork 或改写官方驱动；
2. 仿真的 `mapping_sim.launch.py` 保持不动，实车用单独的 `mapping_real.launch.py`，避免 `run_mapping.py --real` 误启 Gazebo/spawn/RViz 仿真模型；
3. `slam_toolbox`、`save_map.sh`、`check_map.py --profile generic`、`annotate_waypoints.py` 属于通用地图工具，直接复用；
4. 真实巡检后端单独成进程/入口，接口与 MuJoCo 后端保持同一高度：输入地图+waypoints，输出 `/cmd_vel`，便于回归替换。

## 2. P0：先确认实车可运行前提（上电前/后）

- [ ] 记录实车型号、固件版本、官方仓库 commit；确认主板/机载计算平台与 ROS 2 Humble 环境。
- [ ] 启动官方 `limo_base.launch.py`（确认真实串口设备与波特率；不能使用当前 VM 的 `/dev/ttylimo` 假设）并确认：
  - [ ] `/odom` 有数据，数值方向与物理前进/左转一致，记录频率；
  - [ ] `/limo_status` 有数据，记录 `motion_mode`；
  - [ ] `/imu` 或 `/imu/data` 按实车实际话题记录（不强行套仿真名称）；
  - [ ] 实际 2D 激光驱动已启动，`/scan` 有数据，记录 frame_id、频率、量程、角度范围；若是不同雷达话题，用可配置 remap。
- [ ] **确认运动模式**：`ros2 topic echo /limo_status --once --field motion_mode`
  - `0 (MODE_FOUR_DIFF)`：才可使用当前四轮差速的原地旋转/直线控制器原型；
  - `1 (MODE_ACKERMANN)`：不能用当前 `linear.x=0, angular.z≠0` 原地差速；需另做阿克曼/弧线轨迹与转向角约束；
  - `2 (MODE_MCNAMU)`：全向模式，需要相应控制器。
- [ ] 确认 `/cmd_vel` 只有巡检节点一个发布者；关闭自动手势/UDP桥等旧节点；准备独立物理急停或遥控器一键停车。

## 3. P0：实车手动建图入口 `mapping_real.launch.py`

当前缺少。建议放在项目内 `gazebo_mapping/ros_ws/src/limo_patrol_mapping/launch/mapping_real.launch.py`（或独立实车包），职责：

- [ ] `IncludeLaunchDescription` 官方 `limo_base` 驱动/雷达相关 launch，或提供 `external_driver:=true` 选项用于复用已经手动启动的驱动；
- [ ] 仅启动 `slam_toolbox`（`online_async_launch.py`，`use_sim_time:=false`）与可选 RViz；**不启动 Gazebo、不 spawn、不加载仿真 URDF**；
- [ ] `scan_topic`、`odom_topic`、`base_frame` 可通过 launch 参数覆盖；RViz fixed frame `map`，显示真实 `/scan`、`/map`；
- [ ] 记录实车 `map` 坐标系与里程计 TF 是否由官方驱动/雷达正确发布；若 TF 缺链，需要单独静态 TF 校准（先确认官方现有发布链，禁止重复发布）。
- [ ] 现场手动遥控：官方允许的 teleop 或遥控器（若软件 teleop，只用 `/cmd_vel` 一个控制源）；
- [ ] 保证 `save_map.sh` 在 SLAM 仍运行时可保存到 `~/embody-mujoco/maps/实车地图名`。

验收：实车现场停车后 `/map` 可见墙体/障碍闭合，保存的 `yaml+pgm` 可被 `check_map.py --map ... --profile generic` 正常解析；机器人在 RViz 上里程计轨迹无明显漂移。

## 4. P0：`run_mapping.py --real` 模式或独立脚本

当前 `run_mapping.py` 只能启动 Gazebo `mapping_sim.launch.py`；不要直接把 `--world` 指向实车。建议二选一：

- [ ] 新增 `gazebo_mapping/run_mapping_real.py`（更清晰），或给 `run_mapping.py` 增加 `--real`；
- [ ] `--real` 不调用 `pkill gzserver/gzclient`、不启动仿真、不检查 `/clock`/仿真时钟；
- [ ] 检查实车 `/scan`、`/odom` 话题存在且有频率；提示用户确认 `motion_mode==0`；
- [ ] 手动模式：调用 `mapping_real.launch.py`，开 teleop/RViz，现场走完后控制台按 Enter；
- [ ] 保存调用现有 `save_map.sh`；随后使用 **`check_map.py --profile generic`**（可设实车 `--robot-radius/--margin`），不要用 `patrol_world` 固定墙体验收；
- [ ] 可选自动路径只对已知实车场地提供路线 YAML；未知现场默认手动，不做盲目固定路线。
- [ ] 地图质量不达标时给出具体项（覆盖/噪声/闭合/连通）并保留原始文件，不自动假定可用。

## 5. P0：实车巡检后端（必须新写，当前 `run_patrol.py` 只驱动 MuJoCo）

现有 `run_patrol.py` 的定位、轮速、碰撞检测来自 `env.limo_env.LimoEnv`，不能直接用于实车。建议新增 `scripts/run_patrol_real.py` 或可选 `--backend ros2`，不要改坏现有仿真验收：

- [ ] I/O：订阅实车 `/odom`（可配置 topic）取 `(x,y,yaw)`；发布 `/cmd_vel` (`geometry_msgs/Twist`，只用 `linear.x` 与 `angular.z`)；
- [ ] 复用：`load_map_info/load_map/to_gridmap`、`Astar`、`build_reference_trajectory`、`MPCController`、到达/航向/超时/重规划判定逻辑；尽量提取共用模块，避免两套规划器/坐标；
- [ ] **Python 环境隔离**：MuJoCo `.venv` 是 3.12，系统 ROS Humble `rclpy` 是系统 Python3.10。禁止往系统 Python 再 `pip install` 新依赖。可实现：
  - 方案 A：真实驱动节点/桥用系统 Python3.10 仅处理 ROS I/O，`.venv` 进程跑 MPC，经本机 IPC/管道交换状态与控制（推荐，保持控制算法单源）；
  - 方案 B：单独新建兼容 Python3.10 的隔离环境并谨慎处理 ROS 扩展 ABI（不推荐先做）。
- [ ] 安全：心跳/控制看门狗（失联/超时/异常立即发布零速）；速度上限可配置；`--max-speed` 实车调低；避开仿真用的 `kv=5`,`armature` 等模型内部假设，改为标定过的命令增益；
- [ ] 真实碰撞没有 MuJoCo `data.contact`：用激光 `/scan` 最近障碍/膨胀栅格占用、里程计偏差、命令与位移长期不符作为停车/重规划依据；硬件急停/遥控优先级最高；
- [ ] 起点设置：真实小车不能像 `env.reset` 一样瞬移到第一个 waypoint。方案需明确：
  - 起步前把实车人工摆到第一个过程点/或把第一个点设当前位置附近；
  - 依据实车 odom yaw 初始对齐；路线的 `loop:true` 回 W1 终点后发送零速；
- [ ] 实车默认不使用 MuJoCo 专用 `w_gain`/优化后的仿真增益，需要重新标定。

验收：架空轮子验证前进/左转符号；低高度低速地面分别完成直行、原地/弧线转向与停车距离测量；最后短路线实车自主巡检，有安全员随时遥控急停。

## 6. P1：实车标定与现场流程

- [ ] 直行标定：命令固定低速 5–10 s，测实际前进距离、左右偏航，估计轮径/左右轮速补偿。
- [ ] 转向标定：实车 `mode=0` 下小角度原地转子，记录实际 yaw rate、odom yaw、死区、超调和刹车距离；建立合适的闭环角速度增益/上限（不能照搬仿真结果）。
- [ ] 速度与停车标定：低速（建议先 ≤0.12–0.15 m/s 级别，现场空地确认）测滑行距离，调 `arrival_radius`/`acceptance_radius` 并保证 <0.2 m 或按现场标准。
- [ ] 标定时使用现场实际 `--robot-radius/--margin`：MuJoCo 当前 0.18 m 是含车轮外廓的仿真规划半径，实车需加保险余量（现场可用 0.22–0.30 m 或实测外接圆），不要让安全膨胀小于真实车体。
- [ ] 实车地图：`check_map.py --profile generic` 通过；如实际现场有独特立柱/隔墙可另写 profile；处理动态障碍、人、玻璃/反光等 SLAM 噪点。
- [ ] `annotate_waypoints.py`：实车现场标点流程保持“点转角/关键过程点 → 自动转角分类 → A* 连通 → 保存”，首次 `--out maps/waypoints_real.yaml` 与当前仿真 `maps/waypoints.yaml` 分开；可增加实车地图命名参数。
- [ ] 实车录制/日志：保存 `/odom`,`/cmd_vel`,`/scan` 摘要、每段耗时/误差，为调参留证。

## 7. P1：实车测试与回归

- [ ] 新增 `test_real_backend_mock.py`：用离线模拟 odom 验证入库坐标→规划→控制输出符号/限幅/失联零速；无需真实硬件也可跑。
- [ ] 在实车上先从单段路线 W1→W2 告警测试，再逐段增加，不直接整圈。
- [ ] 记录真实 `motion_mode`、雷达型号、舵机/驱动参数；若必须用阿克曼模式，另立 TODO：改用后轴/前轮运动学、曲率受限 A* / Hybrid A* / 纯追踪或 MPC 转向模型，当前 `auto_mapper` 原地转也不可用。

## 8. P2：可选升级（非当前实车手动流程必需）

- [ ] 未知 world/frontier exploration 自动建图（订阅 `/map` 找 frontier→聚类→选点→避障规划→结束条件）；当前 `--auto` 只是已知场地固定路线，不是真正未知环境探索。
- [ ] 实车视频/演示录制（需在 `.venv` 安装 mediapy 等可选包）。
- [ ] 多地图管理、现场任务配置与报告生成。

## 9. 明确暂不做

- 不在本次提交中修改官方 `limo_ros2` 或往系统 Python 安装新包。
- 不修改现有 MuJoCo `run_patrol.py` 的仿真验收与已通过测试。
- 不把 Gazebo 仿真 launch 当实车 launch；不假设实车 `motion_mode` 一定为 0。
- 不宣称仿真到实车可无标定直接开跑。
