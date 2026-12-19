#!/usr/bin/env python3
"""通用 Gazebo Classic + slam_toolbox 建图会话脚本（LIMO 巡检项目的可选工具）。

运行在系统 Python 3.10 即可，不导入 rclpy；ROS/Gazebo 由子进程调用。

流程：
  1. 缺省/需要时在 gazebo_mapping/ros_ws 里 colcon build（只使用本仓库源码）；
  2. 清理残留 gzserver/gzclient，启动任意指定 SDF world 的 mapping_sim.launch.py；
  3. 等 /map 真正出现，自动打开（或提示手动打开）teleop_twist_keyboard；
  4. 你开完一圈回来按 Enter，脚本先发零速，在 SLAM 仍运行时保存到 maps/<name>；
  5. 关闭 launch，校验 PGM/YAML，并尝试调用项目 .venv 的 map_builder.py 转换。

例：
  python3 gazebo_mapping/run_mapping.py
  python3 gazebo_mapping/run_mapping.py --world /path/to/other.world --out maps/other_map --no-rviz
  python3 gazebo_mapping/run_mapping.py --build       # 源码变化后强制重建工作区
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
ROS_WS = HERE / "ros_ws"
INSTALL_SETUP = ROS_WS / "install" / "setup.bash"
PACKAGE_NAME = "limo_patrol_mapping"
PACKAGE_DIR = ROS_WS / "src" / PACKAGE_NAME
DEFAULT_WORLD = PACKAGE_DIR / "worlds" / "patrol_world.world"
SAVE_SCRIPT = PACKAGE_DIR / "scripts" / "save_map.sh"
DEFAULT_OUT = REPO_ROOT / "maps" / "my_map"
LOG_DIR = HERE / "logs"


def clean_env():
    """Drop inherited ROS/venv state so Humble always uses system Python 3.10."""
    env = os.environ.copy()
    for key in list(env):
        if (
            key.startswith("ROS_")
            or key.startswith("AMENT_")
            or key.startswith("COLCON_")
            or key
            in {
                "CMAKE_PREFIX_PATH",
                "PYTHONPATH",
                "PYTHONHOME",
                "VIRTUAL_ENV",
                "CONDA_PREFIX",
                "LD_LIBRARY_PATH",
                "RMW_IMPLEMENTATION",
            }
        ):
            env.pop(key, None)
    env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def sourced(command):
    """Shell snippet: ROS Humble first, then only this repo's gazebo workspace."""
    return (
        f"source /opt/ros/humble/setup.bash && "
        f"source {shlex.quote(str(INSTALL_SETUP))} && {command}"
    )


def q(path):
    return shlex.quote(str(path))


def build_workspace():
    print("[mapping] 首次运行或 --build：在 gazebo_mapping/ros_ws 编译本项目 ROS 包 ...", flush=True)
    cmd = (
        f"cd {q(ROS_WS)} && source /opt/ros/humble/setup.bash && "
        "colcon build --symlink-install --parallel-workers 2 --event-handlers console_direct+"
    )
    result = subprocess.run(["bash", "-c", cmd], env=clean_env())
    if result.returncode != 0 or not INSTALL_SETUP.exists():
        raise RuntimeError("colcon build 失败；请查看上面输出。确认没有激活项目 venv，且已安装 ROS Humble 依赖。")


def stop_stale_gazebo():
    for name in ("gzclient", "gzserver"):
        subprocess.run(["pkill", "-x", name], env=clean_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)


def map_ready(timeout_s=8):
    probe = sourced("timeout 6 ros2 topic echo /map --once --field info.resolution")
    try:
        r = subprocess.run(
            ["bash", "-c", probe], env=clean_env(), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0 and any(ch.isdigit() for ch in r.stdout or "")


def stop_robot():
    msg = "'{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}'"
    cmd = sourced(f"timeout 5 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist {msg}")
    subprocess.run(["bash", "-c", cmd], env=clean_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def launch_teleop_window(env):
    """Best-effort new GNOME Terminal running teleop; returns True if spawned."""
    if not env.get("DISPLAY"):
        return False
    terminal = shutil.which("gnome-terminal", path=env["PATH"])
    if not terminal:
        return False
    teleop = sourced("ros2 run teleop_twist_keyboard teleop_twist_keyboard")
    cmd = (
        "unset VIRTUAL_ENV PYTHONHOME CONDA_PREFIX; "
        "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; "
        + teleop
    )
    try:
        proc = subprocess.Popen(
            [terminal, "--title=LIMO Teleop",
             "--", "bash", "-c", cmd],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        time.sleep(1.0)
        return proc.poll() is None
    except Exception as exc:
        print(f"[mapping] 自动打开遥操作终端失败: {exc}")
        return False


def stop_process_tree(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
    # gzserver normally dies with the launch; remove any orphan left by gz.
    for name in ("gzclient", "gzserver"):
        subprocess.run(["pkill", "-x", name], env=clean_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="一键 Gazebo+slam_toolbox 建图（保存到 embody-mujoco/maps）")
    p.add_argument("--world", default=str(DEFAULT_WORLD), help="任意 Gazebo SDF .world 路径")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="地图输出前缀，默认 maps/my_map")
    p.add_argument("--rviz", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--build", action="store_true", help="强制重新 colcon build 本仓库 ROS 工作区")
    p.add_argument("--keep-existing", action="store_true", help="不清理已有 gzserver/gzclient")
    p.add_argument("--teleop", choices=("auto", "manual", "none"), default="auto",
                   help="auto=尝试新开终端，manual=只提示，none=不启动")
    p.add_argument("--auto", action="store_true",
                   help="无人值守：用 odom 闭环自动司机走覆盖路线，走完自动停车/保存/退出")
    p.add_argument("--auto-route", default=None,
                   help="自动司机路线 YAML；默认包内 config/arena_tour.yaml")
    p.add_argument("--auto-timeout", type=float, default=540.0,
                   help="外层看门狗时间；节点自身路线时限默认 480 s，先于看门狗结束")
    p.add_argument("--ready-timeout", type=float, default=120.0)
    p.add_argument("--no-convert", action="store_true", help="保存后不调用 MuJoCo map_builder")
    p.add_argument("--no-quality", action="store_true", help="保存后不运行 check_map.py 自动质量验收")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    world = Path(args.world).expanduser().resolve()
    if not world.is_file():
        raise SystemExit(f"[mapping] world 文件不存在: {world}")
    out = args.out
    if out in ("maps/my_map", str(DEFAULT_OUT)):
        out = str(DEFAULT_OUT)
    out_path = Path(out).expanduser().resolve()
    if out_path.suffix.lower() in (".yaml", ".pgm"):
        out_path = out_path.with_suffix("")
    prefix = str(out_path)
    script_missing = not SAVE_SCRIPT.is_file()
    if script_missing:
        raise SystemExit(f"[mapping] 缺少 {SAVE_SCRIPT}")

    if args.build or not INSTALL_SETUP.exists():
        try:
            build_workspace()
        except Exception as exc:
            print(f"[mapping] ERROR: {exc}", file=sys.stderr)
            return 2

    env = clean_env()
    if not args.keep_existing:
        stop_stale_gazebo()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "last_mapping.log"
    log_file = log_path.open("w", encoding="utf-8")
    print(f"[mapping] world = {world}")
    print(f"[mapping] output = {prefix}.{{pgm,yaml}}")
    print(f"[mapping] launch log = {log_path}")
    launch_cmd = (
        f"source /opt/ros/humble/setup.bash && source {q(INSTALL_SETUP)} && "
        f"exec ros2 launch {PACKAGE_NAME} mapping_sim.launch.py "
        f"gui:=false rviz:={'true' if args.rviz else 'false'} use_sim_time:=true "
        f"world:={q(world)}"
    )
    proc = subprocess.Popen(
        ["bash", "-c", launch_cmd], env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
    )

    def tee():
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()

    reader = threading.Thread(target=tee, daemon=True)
    reader.start()
    mapper = None
    mapper_reader = None
    saved = False
    save_prefix = prefix
    auto_failed = False
    try:
        print(f"[mapping] 等待 {PACKAGE_NAME} 启动、Gazebo spawn 和 SLAM 激活（最多 {args.ready_timeout:.0f} s）...", flush=True)
        start = time.time()
        ready = False
        while time.time() - start < args.ready_timeout:
            if proc.poll() is not None:
                raise RuntimeError(f"mapping launch 提前退出，exit={proc.returncode}；见上方日志 {log_path}")
            if map_ready():
                ready = True
                break
            time.sleep(1.5)
        if not ready:
            raise RuntimeError(f"等待 /map 超时；见日志 {log_path}")

        print("\n" + "=" * 72)
        print("[mapping] 已就绪：/map 正在发布。保持本终端运行，不要 Ctrl+C。")
        if args.auto:
            route = Path(args.auto_route).expanduser().resolve() if args.auto_route else (
                PACKAGE_DIR / "config" / "arena_tour.yaml"
            )
            if not route.is_file():
                raise RuntimeError(f"自动建图路线文件不存在: {route}")
            print(f"[mapping] --auto 自动司机启动；route={route}")
            mapper_cmd = sourced(
                f"exec ros2 run {PACKAGE_NAME} auto_mapper --ros-args -p route_file:={q(route)}"
            )
            mapper = subprocess.Popen(
                ["bash", "-c", mapper_cmd], env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
            )

            def tee_mapper():
                for line in mapper.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_file.write(line)
                    log_file.flush()

            mapper_reader = threading.Thread(target=tee_mapper, daemon=True)
            mapper_reader.start()
            print("[mapping] 自动沿覆盖路线行驶，无需键盘；走完会自动保存并退出。", flush=True)
            m_start = time.time()
            watchdog_timed_out = False
            while mapper.poll() is None:
                if time.time() - m_start > args.auto_timeout:
                    watchdog_timed_out = True
                    print(f"[mapping] 自动司机达到外层时限 {args.auto_timeout:.0f}s，停止电机并保留当前地图 ...", flush=True)
                    try:
                        os.killpg(mapper.pid, signal.SIGINT)
                        mapper.wait(timeout=5)
                    except Exception:
                        try:
                            os.killpg(mapper.pid, signal.SIGKILL)
                        except Exception:
                            pass
                    break
                if proc.poll() is not None:
                    raise RuntimeError(f"自动行驶中 mapping launch 退出，exit={proc.returncode}")
                time.sleep(0.25)
            mapper_reader.join(timeout=3)
            if watchdog_timed_out or mapper.returncode != 0:
                auto_failed = True
                save_prefix = prefix + "_partial"
                print(
                    f"[mapping] 自动司机未完整走完路线（exit={mapper.returncode}）。"
                    f"不退出丢失数据：仍将保存当前 /map 到 {save_prefix}.{{pgm,yaml}}，"
                    "然后自动转换为 MuJoCo 场景。",
                    flush=True,
                )
            # Always stop the motors, including the timeout/partial-map path.
            stop_robot()
            time.sleep(2.0)
            print("[mapping] 开始保存地图 ...", flush=True)
        else:
            opened = False
            if args.teleop == "auto":
                opened = launch_teleop_window(env)
            if args.teleop != "none" and not opened:
                print("[mapping] 请另开终端 C 执行:")
                print(f"  source /opt/ros/humble/setup.bash && source {INSTALL_SETUP}")
                print("  ros2 run teleop_twist_keyboard teleop_twist_keyboard")
                print("  i 前进 / , 后退 / j 左转 / l 右转 / k 立即停车；先用 z 降速。")
            elif opened:
                print("[mapping] 已尝试打开新终端 'LIMO Teleop'；若没弹出，请按上面的命令手动开。")
            print("  RViz 中关闭 TF 可减少坐标轴和标签遮挡。")
            print("=" * 72)
            input("\n[mapping] 扫图完成、车停稳后，回到本终端按 Enter 保存地图: ")
            stop_robot()
            time.sleep(0.3)
        save_attempts = 0
        while True:
            save_attempts += 1
            rc = subprocess.run(["bash", str(SAVE_SCRIPT), save_prefix], env=env).returncode
            if rc == 0:
                saved = True
                break
            if args.auto and save_attempts >= 2:
                print("[mapping] 自动保存连续失败，停止。", file=sys.stderr)
                break
            if args.auto:
                print("[mapping] 自动保存失败，1 秒后重试 ...", flush=True)
                time.sleep(1.0)
                continue
            try:
                ans = input("[mapping] 保存失败。直接 Enter 重试，输入 q 放弃: ").strip().lower()
            except EOFError:
                ans = "q"
            if ans == "q":
                break
    except KeyboardInterrupt:
        print("\n[mapping] 已取消；未保存地图。")
    except Exception as exc:
        print(f"\n[mapping] ERROR: {exc}", file=sys.stderr)
    finally:
        if mapper is not None and mapper.poll() is None:
            try:
                os.killpg(mapper.pid, signal.SIGINT)
                mapper.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(mapper.pid, signal.SIGKILL)
                except Exception:
                    pass
        if mapper_reader is not None:
            mapper_reader.join(timeout=2)
        print("[mapping] 关闭 ROS launch / Gazebo ...", flush=True)
        stop_process_tree(proc)
        reader.join(timeout=3)
        log_file.close()
        if proc.poll() is None:
            print("[mapping] WARN: launch 进程仍未退出", flush=True)

    if not saved:
        return 1
    pgm, yaml = Path(save_prefix + ".pgm"), Path(save_prefix + ".yaml")
    if not (pgm.is_file() and pgm.stat().st_size > 0 and yaml.is_file() and yaml.stat().st_size > 0):
        print("[mapping] ERROR: 保存结果缺失或为空", file=sys.stderr)
        return 1
    print(f"[mapping] 已保存: {pgm} ({pgm.stat().st_size} bytes), {yaml} ({yaml.stat().st_size} bytes)")
    if auto_failed:
        print("[mapping] WARN: 路线未全部完成；已保留部分地图。可继续查看 RViz/日志或调大时间后重跑。", flush=True)
        # Convert the partial map too: often the arena is already fully covered
        # even though a final return leg timed out.
    quality_ok = None
    if not args.no_convert:
        venv_python = REPO_ROOT / ".venv" / "bin" / "python"
        if venv_python.is_file():
            print("[mapping] 尝试用项目 .venv 的 map_builder.py 生成 MuJoCo 场景与膨胀栅格 ...", flush=True)
            conv = subprocess.run(
                [str(venv_python), str(REPO_ROOT / "scripts" / "map_builder.py"), "--map", str(yaml)],
                cwd=str(REPO_ROOT),
            )
            if conv.returncode != 0:
                print("[mapping] WARN: 地图已保存，但自动转换失败；MuJoCo 主流程不受影响。")
            elif not args.no_quality:
                checker = REPO_ROOT / "scripts" / "check_map.py"
                if checker.is_file():
                    report = REPO_ROOT / "reports" / f"{yaml.stem}_quality.json"
                    report.parent.mkdir(parents=True, exist_ok=True)
                    print("[mapping] 运行 check_map.py 自动质量验收 ...", flush=True)
                    check_cmd = [str(venv_python), str(checker), "--map", str(yaml), "--json-out", str(report)]
                    waypoint_yaml = REPO_ROOT / "maps" / "my_waypoints.yaml"
                    if waypoint_yaml.is_file():
                        check_cmd += ["--waypoints", str(waypoint_yaml)]
                    quality = subprocess.run(check_cmd, cwd=str(REPO_ROOT))
                    quality_ok = quality.returncode == 0
                    if quality_ok:
                        print(f"[mapping] QUALITY=PASS report={report}")
                    else:
                        print(f"[mapping] WARN: QUALITY=FAIL，地图已保留但未通过自动验收；见 {report}")
                else:
                    quality_ok = False
                    print(f"[mapping] WARN: 缺少自动质量检查脚本 {checker}")
        else:
            print("[mapping] 未找到项目 .venv，跳过自动 map_builder 转换。")
    if auto_failed:
        return 1
    if quality_ok is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
