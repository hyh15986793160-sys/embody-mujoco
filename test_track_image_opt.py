"""优化版：图片笔迹轨迹 + 曲率感知速度规划 + MPC 参考速度前馈 + 可调 MPC 参数。

相对 test_track_image.py 的改动：
  1. 前馈：把参考线速度 v_ref / 参考角速度 w_ref 填进 MPC 的 y_ref（原来全是 0）
  2. 速度规划：按曲率限速 v <= w_limit / |kappa| + 加速度双向约束，急弯自动减速
  3. MPC 参数可调：--horizon / --q-theta / --r-v / --r-w / --max-w，默认采用调优后的预设

用法：
  python test_track_image_opt.py --image media/sample_open_stroke.png
  python test_track_image_opt.py --image "C:/Users/黄宇豪/Desktop/test.png" --headless
"""
import argparse
import os
import time

import mujoco
import numpy as np

from control.mpc_casadi import MPCController
from env.mujoco_visualization import MujocoViewer
from env.robot import Robot
from utils.image_to_path import image_to_trajectory, save_overlay
from utils.speed_profile import SpeedProfiledTrajectory
from utils.utils import wrap_pi


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--world-width", type=float, default=4.0)
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--thresh", type=float, default=60.0)
    ap.add_argument("--closed", action="store_true")
    ap.add_argument("--no-overlay", action="store_true")
    # 速度规划
    ap.add_argument("--v-max", type=float, default=0.5, help="参考线速度上限 m/s")
    ap.add_argument("--a-max", type=float, default=0.5, help="速度规划加减速上限 m/s^2")
    ap.add_argument("--w-limit", type=float, default=0.8, help="曲率限速用的角速度上限 rad/s")
    ap.add_argument("--v-min", type=float, default=0.12, help="曲率限速最低速度 m/s")
    # MPC 参数
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--q-theta", type=float, default=8.0, help="朝向误差权重（位置权重固定 20）")
    ap.add_argument("--r-v", type=float, default=0.1)
    ap.add_argument("--r-w", type=float, default=0.1)
    ap.add_argument("--max-w", type=float, default=1.0)
    ap.add_argument("--headless", action="store_true", help="无窗口跑完并输出跟踪指标")
    return ap


def main():
    args = build_parser().parse_args()

    points, info, res_px = image_to_trajectory(
        args.image, world_width=args.world_width, n_points=args.n_points,
        thresh=args.thresh, closed=True if args.closed else None)
    if not args.no_overlay and not args.headless:
        overlay = os.path.splitext(args.image)[0] + "_overlay.png"
        save_overlay(args.image, res_px, overlay)
        print(f"[opt] 提取结果叠加图: {overlay}")

    w_limit = min(args.w_limit, args.max_w)
    traj = SpeedProfiledTrajectory(points, closed=info["closed"], v_max=args.v_max,
                                   a_max=args.a_max, w_limit=w_limit, v_min=args.v_min)
    T = traj.duration
    print(f"[opt] closed={info['closed']} len={info['path_length']:.2f}m "
          f"duration={T:.2f}s (avg {info['path_length'] / T:.2f}m/s) "
          f"v_range=[{float(traj.v.min()):.2f},{float(traj.v.max()):.2f}]m/s w_limit={w_limit:.2f}rad/s")

    model = mujoco.MjModel.from_xml_path("env/assets/rl_scene.xml")
    data = mujoco.MjData(model)
    mjv = None if args.headless else MujocoViewer(model, data)
    robot = Robot(model, data, robot_body_name="pusher1", actuator_names=["forward", "turn"],
                  max_v=1.0, max_w=1.0)
    s0 = traj.update(0)
    robot.set_state(np.array([s0["x"][0], s0["x"][1], 0.03]), s0["theta"])
    mujoco.mj_forward(model, data)
    x0 = robot.get_state()
    if mjv is not None:
        mjv.render()

    Q = np.diag([20.0, 20.0, args.q_theta])
    R = np.diag([args.r_v, args.r_w])
    controller = MPCController(x0, robot.get_ctrl(), horizon=args.horizon, dt=args.dt,
                               Q=Q, R=R, max_v=1.0, max_w=args.max_w)
    print(f"[opt] MPC horizon={controller.horizon} dt={controller.dt} Q={np.diag(Q)} "
          f"R={np.diag(R)} max_w={args.max_w}")

    ref_dense = np.array([traj.update(t)["x"] for t in np.linspace(0.0, T, 1500)])
    last_pt = None
    if mjv is not None:
        ref_pts = np.hstack((ref_dense, 0.02 * np.ones((ref_dense.shape[0], 1))))
        mjv.draw_traj(ref_pts, size=0.015, rgba=np.array([1.0, 0.25, 0.25, 1.0]))

    t = data.time
    k_step = int(round(controller.dt / model.opt.timestep))
    y_ref = np.zeros((controller.horizon, 5))
    max_steps = int(np.ceil(T / controller.dt)) + 2

    errs, nearest, solve_times, controls = [], [], [], []
    k = 0
    while True:
        if mjv is not None and not mjv.is_running():
            break
        if mjv is None and k >= max_steps:
            break
        k += 1
        t_wall0 = time.perf_counter()

        # 参考轨迹 + 参考速度前馈
        for j in range(controller.horizon):
            s = traj.update(t + j * controller.dt)
            y_ref[j] = [s["x"][0], s["x"][1], x0[2] + wrap_pi(s["theta"] - x0[2]),
                        s["v_ref"], float(np.clip(s["w_ref"], -args.max_w, args.max_w))]
        sN = traj.update(t + controller.horizon * controller.dt)
        y_refN = np.array([sN["x"][0], sN["x"][1], x0[2] + wrap_pi(sN["theta"] - x0[2]),
                           sN["v_ref"], float(np.clip(sN["w_ref"], -args.max_w, args.max_w))])

        t_solve0 = time.perf_counter()
        u0 = controller.step(x0, y_ref, y_refN)
        solve_times.append((time.perf_counter() - t_solve0) * 1000.0)

        for _ in range(k_step):
            robot.set_ctrl(u0[0], u0[1])
            mujoco.mj_step(model, data)

        t = data.time
        x0 = robot.get_state()
        ref_now = traj.update(t)["x"]
        errs.append(float(np.hypot(*(x0[:2] - ref_now))))
        nearest.append(float(np.sqrt(((ref_dense - x0[:2]) ** 2).sum(1)).min()))
        controls.append(u0)

        if mjv is not None:
            cur_pt = np.array([x0[0], x0[1], 0.09])
            if last_pt is None:
                mjv.draw_point(cur_pt, size=0.02, rgba=np.array([0.1, 0.8, 1.0, 1.0]))
            else:
                mjv.draw_line_segment(last_pt, cur_pt, width=3.0,
                                      rgba=np.array([0.1, 0.8, 1.0, 1.0]))
            last_pt = cur_pt
            mjv.render()
            time.sleep(max(0.0, controller.dt - (time.perf_counter() - t_wall0)))
            # 开口轨迹跑完一遍自动结束；闭环跑完继续循环
            if not info["closed"] and t >= T + 0.1:
                break

    errs = np.asarray(errs)
    nearest = np.asarray(nearest)
    solve_times = np.asarray(solve_times)
    controls = np.asarray(controls)
    if len(errs) > 0:
        print(f"[opt] steps={len(errs)} time_aligned_RMSE={np.sqrt(np.mean(errs ** 2)):.3f}m "
              f"max={errs.max():.3f}m | nearest_RMSE={np.sqrt(np.mean(nearest ** 2)):.3f}m "
              f"max={nearest.max():.3f}m | solve_ms avg={solve_times.mean():.1f} "
              f"max={solve_times.max():.1f} | mean|dv|={np.abs(np.diff(controls[:, 0])).mean():.4f} "
              f"mean|dw|={np.abs(np.diff(controls[:, 1])).mean():.4f}")


if __name__ == "__main__":
    main()
