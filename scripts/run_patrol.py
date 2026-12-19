#!/usr/bin/env python3
"""LIMO autonomous map-based patrol in MuJoCo.

One command:
    python scripts/run_patrol.py --headless

The pipeline is:
  ROS map (pgm+yaml) -> inflated GridMap2D + MuJoCo box scene
  -> A* for each leg -> smooth/resampled reference -> existing MPCController
  -> four-wheel LIMO MuJoCo plant -> arrival / collision / stuck checks.

With ``loop: true`` in the waypoint file the robot starts at waypoint 0,
visits the remaining waypoints in order, and returns to waypoint 0 to complete
one lap.  ``--laps`` may request more than one lap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from control.mpc_casadi import MPCController  # noqa: E402
from env.limo_env import LimoEnv  # noqa: E402
from planning.a_star import Astar  # noqa: E402
from scripts.map_builder import (  # noqa: E402
    DEFAULT_MARGIN,
    DEFAULT_ROBOT_RADIUS,
    DEFAULT_WALL_HEIGHT,
    DEFAULT_WALL_THICKNESS,
    build_scene,
    load_map,
    load_map_info,
    to_gridmap,
)
from utils.utils import interpolate_path, wrap_pi  # noqa: E402


def load_waypoints(path):
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    frame_id = str(raw.get("frame_id", "map"))
    if frame_id != "map":
        raise ValueError(f"[patrol] waypoints frame_id must be 'map', got {frame_id!r}.")
    waypoints = []
    for idx, item in enumerate(raw.get("waypoints") or []):
        name = str(item.get("name", chr(ord("A") + idx)))
        wp = {"name": name, "x": float(item["x"]), "y": float(item["y"])}
        if "yaw" in item and item["yaw"] is not None:
            wp["yaw"] = float(item["yaw"])
        if not (np.isfinite(wp["x"]) and np.isfinite(wp["y"])):
            raise ValueError(f"[patrol] waypoint {name} has non-finite coordinates.")
        waypoints.append(wp)
    if len(waypoints) < 2:
        raise ValueError("[patrol] need at least two waypoints for a patrol route.")
    names = [w["name"] for w in waypoints]
    if len(set(names)) != len(names):
        raise ValueError("[patrol] waypoint names must be unique.")
    return {"frame_id": frame_id, "loop": bool(raw.get("loop", True)), "waypoints": waypoints}


def _compress_collinear(points, tol=1e-9):
    pts = [np.asarray(p, dtype=float) for p in points]
    if len(pts) <= 2:
        return np.asarray(pts)
    kept = [pts[0]]
    for i in range(1, len(pts) - 1):
        v1 = pts[i] - kept[-1]
        v2 = pts[i + 1] - pts[i]
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        if abs(cross) <= tol and float(np.dot(v1, v2)) > 0.0:
            continue
        kept.append(pts[i])
    kept.append(pts[-1])
    return np.asarray(kept)


def _arclength(points):
    diffs = np.diff(points, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate([[0.0], np.cumsum(seg)])


def _resample_polyline(points, ds):
    pts = np.asarray(points, dtype=float)
    s = _arclength(pts)
    keep = np.concatenate([[True], np.diff(s) > 1e-12])
    pts, s = pts[keep], s[keep]
    if len(pts) < 2:
        return pts.copy()
    total = s[-1]
    n = max(2, int(math.ceil(total / ds)) + 1)
    s_new = np.linspace(0.0, total, n)
    return np.column_stack((np.interp(s_new, s, pts[:, 0]), np.interp(s_new, s, pts[:, 1])))


def _segment_is_free(gridmap, a, b, sample_step=None):
    """Check a straight world-frame segment against the inflated raster."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    length = float(np.linalg.norm(b - a))
    if length <= 1e-12:
        return True
    step = (sample_step or min(0.005, gridmap.resolution / 4.0))
    n = max(2, int(math.ceil(length / step)) + 1)
    for t in np.linspace(0.0, 1.0, n):
        p = a + t * (b - a)
        if not gridmap.is_free_world(p[0], p[1]):
            return False
    return True


def _shortcut_path(raw_path, gridmap):
    """Greedy line-of-sight shortcut on the inflated planning raster.

    A* returns cell-centre staircases (diagonal steps alternate x/y).  Passing
    those zig-zags directly as a heading reference makes the controller
    oscillate, so first collapse every visible sub-chain into one safe
    straight segment.  Only segments sampled entirely inside free inflated
    cells are accepted.
    """
    raw = np.asarray(raw_path, dtype=float)
    if len(raw) <= 2:
        return raw.copy()
    kept = [raw[0]]
    i = 0
    last = len(raw) - 1
    while i < last:
        j = last
        while j > i + 1:
            if _segment_is_free(gridmap, raw[i], raw[j]):
                break
            j -= 1
        kept.append(raw[j])
        i = j
    return np.asarray(kept)


def _round_polyline(points, radius, dense_ds):
    """Round sharp polyline corners with tangent-continuous quadratic Beziers.

    Each interior vertex is replaced by a small quadratic Bezier entirely
    inside the corner triangle.  ``radius`` is the maximum trim distance from
    the vertex along either adjacent segment.  This avoids the large global
    overshoot of an interpolating cubic spline on stair-step A* paths.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) <= 2:
        return pts.copy()
    result = [pts[0]]
    for i in range(1, len(pts) - 1):
        prev, p, nxt = pts[i - 1], pts[i], pts[i + 1]
        vin = p - prev
        vout = nxt - p
        lin, lout = float(np.linalg.norm(vin)), float(np.linalg.norm(vout))
        if lin < 1e-9 or lout < 1e-9:
            continue
        cos_turn = float(np.clip(np.dot(vin, vout) / (lin * lout), -1.0, 1.0))
        turn = math.acos(cos_turn)
        if turn < math.radians(4.0):
            result.append(p)
            continue
        d = min(radius, 0.45 * lin, 0.45 * lout)
        entry = p - (vin / lin) * d
        exit_ = p + (vout / lout) * d
        # Tangent-continuous joins: incoming line -> Bezier -> outgoing line.
        if float(np.linalg.norm(result[-1] - entry)) > 1e-9:
            result.append(entry)
        samples = max(3, int(math.ceil((d * turn) / dense_ds)))
        for t in np.linspace(0.0, 1.0, samples + 1)[1:]:
            q = (1.0 - t) ** 2 * entry + 2.0 * (1.0 - t) * t * p + t**2 * exit_
            result.append(q)
    result.append(pts[-1])
    return np.asarray(result, dtype=float)


@dataclass
class ReferenceTrajectory:
    xy: np.ndarray
    yaw: np.ndarray
    curvature: np.ndarray
    arclength: np.ndarray
    ds: float
    length: float
    planning_method: str
    astar_expansions: int
    raw_points: int
    shortcut_points: int

    def sample_heading(self, s):
        theta = float(np.interp(s, self.arclength, self.yaw))
        kappa = float(np.interp(s, self.arclength, self.curvature))
        return theta, kappa


def build_reference_trajectory(raw_path, gridmap, ds=0.02, tangent_smooth_m=0.10):
    """Turn an A* polyline into a collision-free, arclength-indexed reference.

    The repository's B-spline ``interpolate_path`` is tried first.  If it
    overshoots the clearance corridor, local quadratic-Bezier corner rounding
    (with decreasing trim radii) is tried; the largest collision-free radius
    wins.  Finally the shortcut polyline itself is the safe fallback.  Every
    dense curve sample is checked against the same inflated planning grid as
    A*.  No unchecked spline is sent to the controller near walls.
    """
    raw = np.asarray(raw_path, dtype=float)
    simplified = _shortcut_path(raw, gridmap)
    candidates = []
    if len(simplified) >= 3:
        try:
            spline = np.asarray(interpolate_path(simplified, resolution=ds), dtype=float)
            if spline.ndim == 2 and spline.shape[0] >= 2:
                candidates.append(("bspline", spline[:, :2]))
        except Exception as exc:  # numerical spline error -> safe linear fallback
            candidates.append((f"bspline_failed:{type(exc).__name__}", None))
    chosen_name, chosen_pts = "linear_shortcut", simplified
    for name, pts in candidates:
        if pts is None:
            continue
        dense = _resample_polyline(pts, ds * 0.5)
        if all(gridmap.is_free_world(p[0], p[1]) for p in dense):
            chosen_name, chosen_pts = name, dense
            break
    if chosen_name not in {"bspline"}:
        for radius in (0.60, 0.50, 0.40, 0.30, 0.22, 0.15, 0.09, 0.05):
            rounded = _round_polyline(simplified, radius, ds * 0.5)
            dense = _resample_polyline(rounded, ds * 0.5)
            if all(gridmap.is_free_world(p[0], p[1]) for p in dense):
                chosen_name, chosen_pts = f"rounded_bezier_{radius:.2f}", dense
                break

    pts = _resample_polyline(chosen_pts, ds)
    s = _arclength(pts)
    length = float(s[-1])
    if length < 1e-6:
        raise ValueError("[patrol] zero-length reference trajectory.")
    # Central-difference tangent; gradients are in metres of arclength.
    dx = np.gradient(pts[:, 0], s, edge_order=1)
    dy = np.gradient(pts[:, 1], s, edge_order=1)
    yaw = np.unwrap(np.arctan2(dy, dx))
    # Curvature from smoothed heading; the actual heading reference remains
    # the geometric path tangent.
    sigma_pts = max(0.5, tangent_smooth_m / ds)
    yaw_for_curvature = gaussian_filter1d(yaw, sigma=sigma_pts, mode="nearest")
    curvature = np.gradient(yaw_for_curvature, s)
    # End-point tangent extrapolation is noisy on grid polylines; the first
    # and last few centimetres use zero curvature feed-forward.
    curvature[:3] = curvature[-3:] = 0.0
    return ReferenceTrajectory(
        xy=pts,
        yaw=yaw,
        curvature=curvature,
        arclength=s,
        ds=float(ds),
        length=length,
        planning_method=chosen_name,
        astar_expansions=0,
        raw_points=int(len(raw)),
        shortcut_points=int(len(simplified)),
    )


def _auto_default(name_primary, name_fallback):
    primary = ROOT / "maps" / name_primary
    return primary if primary.exists() else ROOT / "maps" / name_fallback


def _trajectory_reference(traj, s_idx, state_yaw, speed, horizon, dt, ff_w_scale):
    """Build ``(N,5)`` local reference and terminal reference for MPC."""
    n = int(horizon)
    s0 = float(traj.arclength[s_idx])
    s_samples = np.minimum(s0 + speed * dt * np.arange(1, n + 1), traj.length)
    xs = np.interp(s_samples, traj.arclength, traj.xy[:, 0])
    ys = np.interp(s_samples, traj.arclength, traj.xy[:, 1])
    thetas_raw, curv = zip(*(traj.sample_heading(v) for v in s_samples))
    thetas_raw = np.asarray(thetas_raw)
    near_theta = float(traj.yaw[s_idx])
    shift = 2.0 * np.pi * round((state_yaw - near_theta) / (2.0 * np.pi))
    thetas = thetas_raw + shift
    v_ref = np.full(n, speed)
    w_ref = ff_w_scale * np.asarray(curv) * speed
    ref = np.column_stack((xs, ys, thetas, v_ref, w_ref))
    terminal = ref[-1].copy()
    terminal[3] = 0.0
    terminal[4] = 0.0
    return ref, terminal


class PatrolRunner:
    def __init__(self, args):
        self.args = args
        self.map_yaml = Path(args.map_yaml).expanduser().resolve()
        self.waypoints_path = Path(args.waypoints).expanduser().resolve()
        self.info = load_map_info(self.map_yaml)
        self.occupancy = load_map(None, self.map_yaml)
        if abs(wrap_pi(self.info["origin"][2])) > 1e-9:
            raise ValueError("[patrol] only north-up maps (origin yaw = 0) are supported.")
        self.gridmap = to_gridmap(
            self.occupancy, self.info["resolution"], self.info["origin"],
            robot_radius=args.robot_radius, margin=args.margin,
        )
        # Search with a little extra breathing room when the map allows it.
        # The actual collision guarantee still uses self.gridmap; the buffer
        # only gives the local corner-rounding stage space to stay smooth
        # instead of being pinned to the inflated-cell boundary.
        self.path_grid = to_gridmap(
            self.occupancy, self.info["resolution"], self.info["origin"],
            robot_radius=args.robot_radius + max(0.0, args.curve_clearance),
            margin=args.margin,
        )
        stem = self.map_yaml.stem
        self.generated_dir = ROOT / "maps" / "generated"
        self.scene_xml = Path(args.scene).expanduser().resolve() if args.scene else (
            self.generated_dir / f"{stem}_scene.xml"
        )
        self.scene_stats = build_scene(
            self.occupancy, self.info["resolution"], self.info["origin"], self.scene_xml,
            wall_height=args.wall_height, boundary=True,
        )
        self.route = load_waypoints(self.waypoints_path)
        self.plan_counter = 0
        self.commands_log = []
        self.collision_free = True
        self.total_collision_steps = 0

    def _log(self, msg):
        if not self.args.quiet:
            print(msg, flush=True)

    def plan_and_trajectory(self, start, goal):
        search_grid = self.path_grid if self.path_grid.is_free_world(*start) else self.gridmap
        path, expansions = Astar(start, goal, search_grid)
        if path is None and search_grid is not self.gridmap:
            path, expansions = Astar(start, goal, self.gridmap)
        if path is None:
            raise RuntimeError(f"[patrol] A* found no free path from {start} to {goal}.")
        traj = build_reference_trajectory(path, self.gridmap, ds=self.args.reference_ds)
        traj.planning_grid = "padded" if search_grid is not self.gridmap else "base"
        traj.astar_expansions = int(expansions)
        self.plan_counter += 1
        return traj

    def _nearest_progress(self, traj, state_xy, prev_idx):
        ds = traj.ds
        n = len(traj.xy)
        back = max(0, prev_idx - 3)
        fwd = min(n, prev_idx + max(12, int(self.args.progress_window_m / ds)))
        window = traj.xy[back:fwd]
        d = np.linalg.norm(window - state_xy[None, :], axis=1)
        idx = back + int(np.argmin(d))
        return idx, float(d[idx - back])

    def _pivot_to_heading(self, env, state, desired_yaw, viewer=None):
        """Low-speed in-place alignment used before a leg / after a replan.

        The existing MPC only moves forward and plans on a unicycle.  At a
        waypoint the next leg may point almost backwards, so first rotate on
        the spot with direct bounded wheel commands.  This helper is not a
        second trajectory controller: once aligned, MPC alone tracks the leg.
        """
        args = self.args
        steps = 0
        collisions = 0
        elapsed = 0.0
        max_w = float(min(args.pivot_max_w, env.robot.max_w))
        while elapsed < args.pivot_timeout:
            err = float(wrap_pi(desired_yaw - state[2]))
            if abs(err) <= math.radians(args.pivot_tol_deg):
                break
            mag = min(max_w, args.pivot_min_w + args.pivot_kp * abs(err))
            raw = math.copysign(mag, err)
            state, collided = env.step((0.0, raw))
            collisions += int(bool(collided))
            steps += 1
            elapsed += env.dt
            if collided:
                self.collision_free = False
            self.total_collision_steps += int(bool(collided))
            if args.log_commands:
                self.commands_log.append([float(state[0]), float(state[1]), float(state[2]),
                                          0.0, 0.0, 0.0, float(raw), None, "pivot"])
            if viewer is not None:
                try:
                    viewer.draw_point([state[0], state[1], 0.02], size=0.009,
                                      rgba=np.array([0.95, 0.15, 0.1, 1.0]))
                    if viewer.is_running():
                        viewer.viewer.sync()
                    else:
                        viewer = None
                except Exception:
                    viewer = None
        final_error = math.degrees(float(wrap_pi(desired_yaw - state[2])))
        return state, steps, collisions, elapsed, final_error

    def _make_viewer(self, env, waypoints, traj):
        """Optional passive viewer with waypoint spheres and planned route."""
        try:
            from env.mujoco_visualization import MujocoViewer

            viewer = MujocoViewer(env.model, env.data)
            env.viewer = viewer
            for idx, wp in enumerate(waypoints):
                viewer.draw_point([wp["x"], wp["y"], 0.035], size=0.055,
                                  rgba=np.array([0.1, 0.9, 0.25, 1.0]))
            z = 0.018
            for i in range(0, len(traj.xy), max(1, int(0.04 / traj.ds))):
                p = traj.xy[i]
                viewer.draw_point([p[0], p[1], z], size=0.012,
                                  rgba=np.array([0.1, 0.55, 1.0, 1.0]))
            viewer.render()
            # Slow the *display* without changing controller timing or metrics.
            env.set_realtime_factor(self.args.realtime_factor)
            return viewer
        except Exception as exc:
            self._log(f"[patrol] Viewer unavailable ({type(exc).__name__}: {exc}); continuing headless.")
            env.viewer = None
            return None

    def run(self):
        args = self.args
        wps = self.route["waypoints"]
        loop = self.route["loop"] if args.loop is None else bool(args.loop)
        if not loop:
            self._log("[patrol] loop disabled by route/CLI; robot will stop at the last waypoint.")
        first = wps[0]
        if not self.gridmap.is_free_world(first["x"], first["y"]):
            raise RuntimeError(f"[patrol] start waypoint {first['name']} is blocked in inflated grid.")
        for wp in wps:
            if not self.gridmap.is_free_world(wp["x"], wp["y"]):
                raise RuntimeError(f"[patrol] waypoint {wp['name']} is blocked/too close to an obstacle in inflated grid.")

        target_seq = []
        for _lap in range(max(1, args.laps)):
            target_seq.extend(wps[1:])
            if loop:
                target_seq.append(wps[0])
        if not target_seq:
            raise ValueError("[patrol] nothing to visit; provide more waypoints or enable loop.")

        env = LimoEnv(self.scene_xml, dt=args.control_dt, render=False,
                      max_v=args.robot_max_v, max_w=args.robot_max_w)
        # Choose deterministic initial heading along the first planned leg.
        first_target = target_seq[0]
        initial = self.plan_and_trajectory(
            (first["x"], first["y"]), (first_target["x"], first_target["y"])
        )
        init_yaw = float(first.get("yaw", initial.yaw[0]))
        state = env.reset([first["x"], first["y"], init_yaw])
        self._log(
            f"[patrol] map={self.map_yaml.name} size={self.gridmap.width:.2f}x{self.gridmap.height:.2f}m "
            f"res={self.info['resolution']} occupied_boxes={self.scene_stats['obstacle_geoms']} "
            f"robot_radius={args.robot_radius} margin={args.margin}"
        )
        self._log(
            f"[patrol] LIMO mass={env.robot.BASE_MASS + 4 * env.robot.WHEEL_MASS:.4f}kg "
            f"track={env.robot.TRACK} wheelbase={env.robot.WHEELBASE} "
            f"radius={env.robot.WHEEL_RADIUS} wheel_width={env.robot.WHEEL_WIDTH} "
            f"control={1.0/env.dt:.1f}Hz physics={env.model.opt.timestep*1000:.1f}ms"
        )
        viewer = None
        if not args.headless:
            viewer = self._make_viewer(env, wps, initial)

        report = {
            "success": False,
            "collision_free": True,
            "collision_steps": 0,
            "map_yaml": str(self.map_yaml),
            "scene_xml": str(self.scene_xml),
            "waypoints_yaml": str(self.waypoints_path),
            "frame_id": self.route["frame_id"],
            "loop": loop,
            "laps_requested": int(max(1, args.laps)),
            "robot": {
                "base_mass": env.robot.BASE_MASS, "wheel_mass": env.robot.WHEEL_MASS,
                "wheelbase": env.robot.WHEELBASE, "track": env.robot.TRACK,
                "wheel_radius": env.robot.WHEEL_RADIUS, "wheel_width": env.robot.WHEEL_WIDTH,
                "total_mass": float(env.model.body_subtreemass[env.robot.robot_id]),
                "control_hz": float(1.0 / env.dt), "physics_timestep": float(env.model.opt.timestep),
            },
            "scene": self.scene_stats,
            "planning": {
                "occupied_cells": int(np.sum(self.occupancy == 1)),
                "free_cells": int(np.sum(self.occupancy == 0)),
                "unknown_cells": int(np.sum(self.occupancy == -1)),
                "inflation_radius_m": self.gridmap.inflation_radius,
            },
            "controller": {
                "type": "existing MPCController (CasADi/IPOPT)",
                "horizon": int(args.horizon), "dt": float(args.control_dt),
                "speed_ref": float(args.speed), "max_v": float(args.mpc_max_v),
                "viewer_realtime_factor": float(args.realtime_factor),
                "max_w": float(args.mpc_max_w),
                "w_feedforward_scale": float(args.w_feedforward_scale),
                "w_command_gain": float(args.w_gain), "v_command_gain": float(args.v_gain),
                "w_boost": float(args.w_boost), "w_boost_scale": float(args.w_boost_scale),
                "brake_trigger_radius_m": float(args.arrival_radius),
                "acceptance_radius_m": float(args.acceptance_radius),
            },
            "initial_state": [float(v) for v in state],
            "visited_waypoints": [first["name"]],
            "segments": [],
            "replans_total": 0,
            "stop_reason": None,
        }
        try:
            traj = initial
            mpc = None
            completed = 0
            for seg_i, goal_wp in enumerate(target_seq):
                goal = np.array([goal_wp["x"], goal_wp["y"]], dtype=float)
                from_name = report["visited_waypoints"][-1] if report["segments"] else first["name"]
                if seg_i > 0:
                    traj = self.plan_and_trajectory(tuple(state[:2]), tuple(goal))
                    if viewer is not None:
                        for idx in range(0, len(traj.xy), max(1, int(0.06 / traj.ds))):
                            p = traj.xy[idx]
                            try:
                                viewer.draw_point([p[0], p[1], 0.018], size=0.010,
                                                  rgba=np.array([0.1, 0.55, 1.0, 1.0]))
                            except Exception:
                                break
                # MPC re-created for each leg with the leg's local warm start.
                mpc = MPCController(
                    state, np.zeros((2, args.horizon)), horizon=args.horizon,
                    dt=env.dt, Q=np.diag([args.q_x, args.q_y, args.q_theta]),
                    R=np.diag([args.r_v, args.r_w]), max_v=args.mpc_max_v,
                    max_w=args.mpc_max_w, can_backward=False,
                )
                prev_idx = 0
                goal_tol = args.arrival_radius
                no_progress = 0.0
                seg_time = 0.0
                seg_collisions = 0
                replans = 0
                best_progress = 0.0
                arrived = False
                failure_reason = None
                plan_count_before = self.plan_counter
                arrival_dist = None
                heading_err = None
                final_heading_ref = None
                leg_wall_start = env.sim_time
                pivot_info = {"steps": 0, "time_s": 0.0, "heading_error_deg": 0.0}
                self._log(
                    f"[patrol] leg {seg_i + 1}/{len(target_seq)}: {from_name} -> {goal_wp['name']} "
                    f"len={traj.length:.3f}m method={traj.planning_method} "
                    f"raw={traj.raw_points}pts astar_exp={traj.astar_expansions}"
                )
                # Align to the new leg's initial tangent before MPC tracking.
                state, p_steps, p_coll, p_time, p_err = self._pivot_to_heading(
                    env, state, float(traj.yaw[0]), viewer
                )
                pivot_info = {"steps": int(p_steps), "time_s": float(p_time),
                              "heading_error_deg": float(p_err)}
                seg_collisions += int(p_coll)
                if p_steps:
                    self._log(
                        f"[patrol] pivot on the spot: {p_time:.2f}s -> residual {p_err:+.2f}deg"
                    )
                if abs(p_err) > math.radians(args.pivot_tol_deg) + 0.5:
                    failure_reason = "pivot timeout"
                seg_time += p_time
                while seg_time < args.max_segment_time:
                    idx, nearest_dist = self._nearest_progress(traj, state[:2], prev_idx)
                    prev_idx = idx
                    progress_m = float(traj.arclength[idx])
                    dist_goal = float(np.linalg.norm(goal - state[:2]))
                    final_heading_ref = float(traj.yaw[-1])
                    heading_err = float(wrap_pi(state[2] - final_heading_ref))
                    if goal_wp.get("yaw") is not None:
                        heading_err = float(wrap_pi(state[2] - goal_wp["yaw"]))
                        final_heading_ref = float(goal_wp["yaw"])
                    if (dist_goal <= goal_tol
                            and abs(heading_err) <= math.radians(args.max_heading_error_deg)):
                        arrived = True
                        arrival_dist = dist_goal
                        break

                    ref, terminal = _trajectory_reference(
                        traj, idx, state[2], args.speed, args.horizon, env.dt,
                        args.w_feedforward_scale,
                    )
                    # Heading at the exact goal (not only the final horizon point).
                    terminal[:2] = goal
                    terminal[2] = goal_wp.get("yaw", float(traj.yaw[-1]))
                    terminal[2] = float(state[2] + wrap_pi(terminal[2] - state[2]))
                    v_mpc, w_mpc = mpc.step(state, ref, terminal)
                    if not (np.isfinite(v_mpc) and np.isfinite(w_mpc)):
                        failure_reason = "MPC returned non-finite control"
                        break
                    # LIMO's four-wheel skid steering produces less yaw rate
                    # than a unicycle for the same wheel speed difference.
                    # Apply calibrated, bounded command shaping at the plant
                    # boundary while retaining MPC as the only planner.
                    v_app = float(np.clip(v_mpc * args.v_gain, 0.0, env.robot.max_v))
                    # Small velocity-servo commands sit below the tyres'
                    # skid-steer breakaway threshold.  A smooth odd boost
                    # compensates that dead zone; tanh fades relative to the
                    # linear term for large commands so this is continuous.
                    w_boost = args.w_boost * math.tanh(w_mpc / max(1e-6, args.w_boost_scale))
                    w_unclipped = args.w_gain * w_mpc + w_boost
                    w_app = float(np.clip(w_unclipped, -env.robot.max_w, env.robot.max_w))
                    next_state, collided = env.step((v_app, w_app))
                    seg_time += env.dt
                    seg_collisions += int(bool(collided))
                    if collided:
                        self.collision_free = False
                    self.total_collision_steps += int(bool(collided))
                    state = next_state
                    if args.log_commands:
                        self.commands_log.append([float(state[0]), float(state[1]), float(state[2]),
                                                  float(v_mpc), float(w_mpc), v_app, w_app,
                                                  float(dist_goal), "mpc"])
                    if viewer is not None:
                        try:
                            viewer.draw_point([state[0], state[1], 0.02], size=0.009,
                                              rgba=np.array([0.95, 0.15, 0.1, 1.0]))
                            if viewer.is_running():
                                viewer.viewer.sync()
                            else:
                                viewer = None
                        except Exception:
                            viewer = None
                    if progress_m > best_progress + 0.04:
                        best_progress = progress_m
                        no_progress = 0.0
                    else:
                        no_progress += env.dt

                    # Fault recovery: stuck or clearly off the free reference.
                    bad_tracking = nearest_dist > args.max_deviation_m
                    stalled = no_progress >= args.stuck_timeout and dist_goal > goal_tol * 0.6
                    if (stalled or bad_tracking) and seg_time < args.max_segment_time:
                        self._log(
                            f"[patrol] recovery: {'stalled' if stalled else 'off-path'} at "
                            f"({state[0]:.2f},{state[1]:.2f}); replanning leg {seg_i + 1}"
                        )
                        replans += 1
                        if replans > args.max_replans:
                            failure_reason = "stuck/off-path after repeated replans"
                            break
                        try:
                            traj = self.plan_and_trajectory(tuple(state[:2]), tuple(goal))
                        except RuntimeError as exc:
                            failure_reason = str(exc)
                            break
                        state, p_steps, p_coll, p_time, p_err = self._pivot_to_heading(
                            env, state, float(traj.yaw[0]), viewer
                        )
                        seg_time += p_time
                        seg_collisions += int(p_coll)
                        pivot_info["steps"] += int(p_steps)
                        pivot_info["time_s"] += float(p_time)
                        pivot_info["heading_error_deg"] = float(p_err)
                        if p_steps:
                            self._log(
                                f"[patrol] recovery pivot: {p_time:.2f}s -> residual {p_err:+.2f}deg"
                            )
                        prev_idx = 0
                        best_progress = 0.0
                        no_progress = 0.0
                        # Fresh optimizer state at the measured pose.
                        mpc = MPCController(
                            state, np.zeros((2, args.horizon)), horizon=args.horizon,
                            dt=env.dt, Q=np.diag([args.q_x, args.q_y, args.q_theta]),
                            R=np.diag([args.r_v, args.r_w]), max_v=args.mpc_max_v,
                            max_w=args.mpc_max_w, can_backward=False,
                        )
                        # Logically the leg's geometry changed; keep collision
                        # count and total effort but reset timing-to-arrival basis
                        # is not needed for acceptance.
                        continue
                    if seg_collisions > 0:
                        failure_reason = "collision with ob_* geometry"
                        break
                    if seg_time >= args.max_segment_time:
                        failure_reason = f"segment timeout ({args.max_segment_time:.1f}s)"
                        break

                # Stop / dwell with the simulated wheel brakes active.
                if arrived:
                    dwell_steps = max(1, int(round(args.dwell / env.dt)))
                    for _ in range(dwell_steps):
                        state, collided = env.step((0.0, 0.0))
                        seg_collisions += int(bool(collided))
                        if collided:
                            self.collision_free = False
                        if viewer is not None and viewer.is_running():
                            viewer.viewer.sync()
                    # Recompute metrics after dwell, against final reference.
                    arrival_dist = float(np.linalg.norm(goal - state[:2]))
                    heading_ref = goal_wp.get("yaw", float(final_heading_ref))
                    heading_err = float(wrap_pi(state[2] - heading_ref))
                    seg_record = {
                        "index": seg_i + 1, "from": from_name, "to": goal_wp["name"],
                        # ``arrival_radius`` triggers braking; a few millimetres
                        # of coasting during the dwell is allowed as long as the
                        # final parked error remains inside the plan's <0.20 m
                        # acceptance bound (default acceptance: 0.195 m).
                        "success": bool(arrival_dist <= args.acceptance_radius and abs(heading_err) <= math.radians(args.max_heading_error_deg)),
                        "arrival_distance_m": arrival_dist,
                        "heading_error_deg": float(math.degrees(heading_err)),
                        "arrival_time_s": float(seg_time),
                        "sim_time_after_dwell_s": float(env.sim_time),
                        "planned_astar_points": traj.raw_points,
                        "reference_points": int(len(traj.xy)),
                        "reference_length_m": float(traj.length),
                        "planning_method": traj.planning_method,
                        "astar_grid": getattr(traj, "planning_grid", "base"),
                        "astar_expansions": int(traj.astar_expansions),
                        "replans": int(replans),
                        "collision_steps": int(seg_collisions),
                        "final_state": [float(v) for v in state],
                        "final_goal_heading_ref": float(heading_ref),
                        "pivot": pivot_info,
                    }
                    report["segments"].append(seg_record)
                    report["replans_total"] += int(replans)
                    report["visited_waypoints"].append(goal_wp["name"])
                    self._log(
                        f"[patrol] arrived {goal_wp['name']}: dist={arrival_dist:.4f}m "
                        f"heading_err={math.degrees(heading_err):+.2f}deg time={seg_time:.2f}s "
                        f"replans={replans} collisions={seg_collisions}"
                    )
                    if not seg_record["success"]:
                        failure_reason = "arrival tolerance not met"
                        break
                    completed += 1
                else:
                    report["segments"].append({
                        "index": seg_i + 1, "from": from_name, "to": goal_wp["name"],
                        "success": False, "failure_reason": failure_reason or "not arrived",
                        "arrival_distance_m": float(np.linalg.norm(goal - state[:2])),
                        "heading_error_deg": None if heading_err is None else float(math.degrees(heading_err)),
                        "arrival_time_s": float(seg_time), "replans": int(replans),
                        "collision_steps": int(seg_collisions), "final_state": [float(v) for v in state],
                        "planned_astar_points": traj.raw_points,
                        "reference_length_m": float(traj.length),
                        "planning_method": traj.planning_method,
                        "astar_grid": getattr(traj, "planning_grid", "base"),
                        "astar_expansions": int(traj.astar_expansions),
                        "pivot": pivot_info,
                    })
                    report["replans_total"] += int(replans)
                    report["stop_reason"] = failure_reason or "not arrived"
                    break

            report["total_sim_time_s"] = float(env.sim_time)
            report["total_control_steps"] = int(round(env.sim_time / env.dt))
            report["collision_free"] = bool(self.collision_free and self.total_collision_steps == 0)
            report["collision_steps"] = int(self.total_collision_steps)
            report["arrivals_required"] = len(target_seq)
            report["arrivals_completed"] = int(completed)
            report["actual_service_time_s"] = float(
                env.sim_time - sum(args.dwell for _ in report["segments"] if _.get("success"))
            )
            report["final_state"] = [float(v) for v in state]
            report["max_segment_arrival_error_m"] = max(
                (s.get("arrival_distance_m", float("inf")) for s in report["segments"]), default=None
            )
            report["max_arrival_heading_error_deg"] = max(
                (abs(s["heading_error_deg"]) for s in report["segments"] if s.get("heading_error_deg") is not None),
                default=None,
            )
            report["success"] = bool(
                completed == len(target_seq)
                and all(s.get("success") for s in report["segments"])
                and report["collision_free"]
            )
            if report["success"]:
                report["stop_reason"] = "route_complete"
        finally:
            # Always leave the physical plant stopped if an exception occurs.
            try:
                env.zero_control()
            except Exception:
                pass
            env.close()
        report["commands_log"] = self.commands_log
        return report


def save_plot(report, runner, plot_path):
    """Save a north-up diagnostic plot: occupancy, boxes, A* legs, actual path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    info = runner.info
    occ = runner.occupancy
    h, w = occ.shape
    res = info["resolution"]
    ox, oy = info["origin"][:2]
    fig, ax = plt.subplots(figsize=(8, 8))
    # image display with origin lower: flip vertically.
    disp = np.full((h, w, 3), 1.0)
    up = occ[::-1, :]
    disp[up == 0] = [0.97, 0.97, 0.97]
    disp[up == 1] = [0.12, 0.14, 0.18]
    disp[up == -1] = [0.72, 0.72, 0.72]
    ax.imshow(disp, origin="lower", extent=[ox, ox + w * res, oy, oy + h * res], interpolation="nearest")
    # inflated planning cells shown as translucent red overlay.
    infl = (runner.gridmap.grid != 0) & (up == 0)
    overlay = np.zeros((h, w, 4))
    overlay[infl] = [1.0, 0.25, 0.2, 0.28]
    ax.imshow(overlay, origin="lower", extent=[ox, ox + w * res, oy, oy + h * res], interpolation="nearest")
    # MuJoCo obstacle boxes (world axes, bottom-left origin).
    for idx in range(runner.env_model_ngeom if hasattr(runner, "env_model_ngeom") else 0):
        pass
    cmd = np.asarray(report.get("commands_log") or [])
    if cmd.size:
        ax.plot(cmd[:, 0], cmd[:, 1], color="#e53935", lw=2.0, label="robot trajectory")
    for wp in runner.route["waypoints"]:
        ax.plot(wp["x"], wp["y"], "o", ms=10, mfc="#22a447", mec="black", mew=1.0)
        ax.text(wp["x"] + 0.08, wp["y"] + 0.08, str(wp["name"]), fontsize=12, weight="bold")
    step_legend = 0.5
    x = ox
    while x <= ox + w * res + 1e-9:
        ax.axvline(x, color="grey", lw=step_legend, alpha=0.15)
        x += res * 5
    y = oy
    while y <= oy + h * res + 1e-9:
        ax.axhline(y, color="grey", lw=step_legend, alpha=0.15)
        y += res * 5
    ax.set_xlim(ox - 0.15, ox + w * res + 0.15)
    ax.set_ylim(oy - 0.15, oy + h * res + 0.15)
    ax.set_aspect("equal")
    ax.set_xlabel("map x [m]")
    ax.set_ylabel("map y [m]")
    ax.set_title("LIMO patrol | occupancy, inflation and executed trajectory")
    ax.legend(loc="upper right")
    fig.tight_layout()
    plot_path = Path(plot_path).expanduser().resolve()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    return str(plot_path)


def build_arg_parser():
    p = argparse.ArgumentParser(description="LIMO MuJoCo patrol: A* + existing MPCController")
    p.add_argument("--headless", action="store_true", help="no MuJoCo window; deterministic metrics")
    p.add_argument("--map-yaml", default=None, help="ROS map yaml (default my_map.yaml if present else demo_map.yaml)")
    p.add_argument("--waypoints", default=None, help="waypoints yaml (default waypoints.yaml if present else demo_waypoints.yaml)")
    p.add_argument("--scene", default=None, help="generated scene XML path (default maps/generated/<map stem>_scene.xml)")
    p.add_argument("--report", default=str(ROOT / "reports" / "patrol_report.json"))
    p.add_argument("--plot", default=None, help="optional matplotlib PNG path")
    p.add_argument("--log-commands", action="store_true", help="include per-step command log in report (large)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--loop", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--laps", type=int, default=1)
    p.add_argument("--speed", type=float, default=0.24)
    p.add_argument("--realtime-factor", type=float, default=0.8,
                   help="GUI播放倍率：1=实时，0.5=半速慢动作，0.8=默认略慢于实时；headless 不受影响")
    p.add_argument("--horizon", type=int, default=14)
    p.add_argument("--mpc-max-v", type=float, default=0.25)
    p.add_argument("--mpc-max-w", type=float, default=1.20)
    p.add_argument("--robot-max-v", type=float, default=1.0)
    p.add_argument("--robot-max-w", type=float, default=1.5)
    p.add_argument("--q-x", type=float, default=20.0)
    p.add_argument("--q-y", type=float, default=20.0)
    p.add_argument("--q-theta", type=float, default=4.0)
    p.add_argument("--r-v", type=float, default=0.1)
    p.add_argument("--r-w", type=float, default=0.1)
    p.add_argument("--w-feedforward-scale", type=float, default=0.0)
    p.add_argument("--v-gain", type=float, default=1.0)
    p.add_argument("--w-gain", type=float, default=1.0)
    p.add_argument("--w-boost", type=float, default=0.0)
    p.add_argument("--w-boost-scale", type=float, default=0.08)
    p.add_argument("--robot-radius", type=float, default=DEFAULT_ROBOT_RADIUS)
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--curve-clearance", type=float, default=0.06,
                   help="extra clearance used only while searching so curves can be rounded")
    p.add_argument("--wall-height", type=float, default=DEFAULT_WALL_HEIGHT)
    p.add_argument("--control-dt", type=float, default=0.05)
    p.add_argument("--reference-ds", type=float, default=0.02)
    # 0.18 m remains within the plan's required <0.20 m arrival accuracy and
    # leaves margin for the ~1-3 mm braking coast during the dwell interval.
    p.add_argument("--arrival-radius", type=float, default=0.18)
    p.add_argument("--acceptance-radius", type=float, default=0.195,
                   help="停车驻留后的最终合格半径，必须小于方案要求的 0.20 m")
    p.add_argument("--max-heading-error-deg", type=float, default=20.0)
    p.add_argument("--dwell", type=float, default=0.6)
    p.add_argument("--max-segment-time", type=float, default=100.0)
    p.add_argument("--stuck-timeout", type=float, default=4.0)
    p.add_argument("--max-deviation-m", type=float, default=0.35)
    p.add_argument("--max-replans", type=int, default=4)
    p.add_argument("--progress-window-m", type=float, default=0.8)
    p.add_argument("--pivot-kp", type=float, default=4.0)
    p.add_argument("--pivot-min-w", type=float, default=0.25)
    p.add_argument("--pivot-max-w", type=float, default=1.20)
    p.add_argument("--pivot-tol-deg", type=float, default=3.0)
    p.add_argument("--pivot-timeout", type=float, default=20.0)
    return p


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.laps < 1:
        raise SystemExit("--laps must be >= 1")
    if args.realtime_factor <= 0:
        raise SystemExit("--realtime-factor must be positive")
    if not (0.0 < args.arrival_radius <= args.acceptance_radius < 0.20):
        raise SystemExit("--arrival-radius must be >0 and <= --acceptance-radius, which must be <0.20 m")
    if args.map_yaml is None:
        args.map_yaml = str(_auto_default("my_map.yaml", "demo_map.yaml"))
    if args.waypoints is None:
        args.waypoints = str(_auto_default("waypoints.yaml", "demo_waypoints.yaml"))
    started = time.time()
    runner = PatrolRunner(args)
    report = runner.run()
    report["wall_time_s"] = float(time.time() - started)
    report_path = Path(args.report).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep command log optional; write summary report without giant arrays unless requested.
    serializable = dict(report)
    if not args.log_commands:
        serializable.pop("commands_log", None)
    report_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.plot:
        report["plot"] = save_plot(report, runner, args.plot)
        serializable["plot"] = report["plot"]
        report_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.quiet:
        print(f"[patrol] success={report['success']} collision_free={report['collision_free']} "
              f"visited={'->'.join(report['visited_waypoints'])} "
              f"sim_time={report['total_sim_time_s']:.2f}s report={report_path}")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
