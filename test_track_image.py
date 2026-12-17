"""从图片导入笔迹轨迹，并用 MPC 让 MuJoCo 差速小车跟踪该轨迹。

用法（在仓库根目录）:
  python test_track_image.py --image media/sample_open_stroke.png
  python test_track_image.py --image media/sample_closed_stroke.png --world-width 4 --speed 0.4
"""
import argparse
import os
import time

import mujoco
import numpy as np

from control.mpc_casadi import MPCController
from control.TrajectoryGenerator import TrajectoryGenerator
from env.mujoco_visualization import MujocoViewer
from env.robot import Robot
from utils.image_to_path import image_to_trajectory, save_overlay
from utils.utils import wrap_pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="笔迹图片路径")
    ap.add_argument("--world-width", type=float, default=4.0, help="整张图宽度映射到多少米")
    ap.add_argument("--speed", type=float, default=0.5, help="期望参考速度 m/s（用于估算 duration）")
    ap.add_argument("--duration", type=float, default=0.0, help=">0 时直接指定跑完一圈的时间")
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--thresh", type=float, default=60.0)
    ap.add_argument("--closed", action="store_true", help="强制按闭环处理")
    ap.add_argument("--no-overlay", action="store_true")
    args = ap.parse_args()

    points, info, res_px = image_to_trajectory(
        args.image, world_width=args.world_width, n_points=args.n_points,
        thresh=args.thresh, closed=True if args.closed else None)
    if not args.no_overlay:
        overlay = os.path.splitext(args.image)[0] + "_overlay.png"
        save_overlay(args.image, res_px, overlay)
        print(f"[image_to_path] 提取结果叠加图: {overlay}")

    path_length = info["path_length"]
    duration = args.duration if args.duration > 0 else max(4.0, path_length / args.speed)
    print(f"[image_to_path] closed={info['closed']} points={len(points)} "
          f"path_len={path_length:.2f}m duration={duration:.1f}s "
          f"(avg speed={path_length / duration:.2f}m/s)")

    # ---- 场景与机器人 ----
    model = mujoco.MjModel.from_xml_path("env/assets/rl_scene.xml")
    data = mujoco.MjData(model)
    mjv = MujocoViewer(model, data)
    robot1 = Robot(model, data, robot_body_name="pusher1", actuator_names=["forward", "turn"],
                   max_v=1.0, max_w=1.0)

    traj = TrajectoryGenerator("custom",
                               params={"points": points, "closed": info["closed"]},
                               duration=duration, repeat=info["closed"])
    start_ref = traj.update(0)
    start_x, start_y = start_ref["x"]
    robot1.set_state(np.array([start_x, start_y, 0.03]), start_ref["theta"])
    mujoco.mj_forward(model, data)
    mjv.render()
    x0 = robot1.get_state()
    u0 = robot1.get_ctrl()
    controller = MPCController(x0, u0)

    ts = np.linspace(0, duration, 1000)
    ref_points = np.array([traj.update(t)["x"] for t in ts])
    ref_points = np.hstack((ref_points, 0.02 * np.ones((ref_points.shape[0], 1))))
    mjv.draw_traj(ref_points, size=0.015, rgba=np.array([1.0, 0.25, 0.25, 1.0]))
    last_pt = None

    t = data.time
    k_step = int(round(controller.dt / model.opt.timestep))
    y_ref = np.zeros((controller.horizon, 5))

    while mjv.is_running():
        t_wall0 = time.perf_counter()

        for j in range(controller.horizon):
            traj_state = traj.update(t + j * controller.dt)
            xr, yr = traj_state["x"]
            thr = traj_state["theta"]
            y_ref[j] = [xr, yr, x0[2] + wrap_pi(thr - x0[2]), 0, 0]

        traj_state = traj.update(t + controller.horizon * controller.dt)
        xN, yN = traj_state["x"]
        thN = traj_state["theta"]
        y_refN = np.array([xN, yN, x0[2] + wrap_pi(thN - x0[2]), 0, 0])

        u0 = controller.step(x0, y_ref, y_refN)
        for _ in range(k_step):
            robot1.set_ctrl(u0[0], u0[1])
            mujoco.mj_step(model, data)

        t = data.time
        x0 = robot1.get_state()

        cur_pt = np.array([x0[0], x0[1], 0.09])
        if last_pt is None:
            mjv.draw_point(cur_pt, size=0.02, rgba=np.array([0.1, 0.8, 1.0, 1.0]))
        else:
            mjv.draw_line_segment(last_pt, cur_pt, width=3.0,
                                  rgba=np.array([0.1, 0.8, 1.0, 1.0]))
        last_pt = cur_pt

        mjv.render()
        time.sleep(max(0.0, controller.dt - (time.perf_counter() - t_wall0)))


if __name__ == "__main__":
    main()
