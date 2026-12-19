"""Odometry-closed-loop automatic tour driver for hands-free Gazebo mapping.

This node only publishes geometry_msgs/Twist on /cmd_vel (linear.x, angular.z).
It follows a YAML list of world/odom-frame waypoints: rotate in place toward the
next waypoint, drive straight with heading correction, slow down near it, stop,
and continue.  It is intentionally separate from the MuJoCo /cmd_vel consumer:
both sides use the same Twist interface only.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class AutoMapper(Node):
    def __init__(self):
        super().__init__("limo_auto_mapper")
        default_route = str(
            Path(get_package_share_directory("limo_patrol_mapping")) / "config" / "arena_tour.yaml"
        )
        self.declare_parameter("route_file", default_route)
        self.route_file = Path(self.get_parameter("route_file").value).expanduser().resolve()
        if not self.route_file.is_file():
            raise FileNotFoundError(f"auto route YAML not found: {self.route_file}")
        data = yaml.safe_load(self.route_file.read_text(encoding="utf-8")) or {}

        def num(name, default):
            return float(data.get(name, default))

        self.max_v = num("max_linear_speed", 0.26)
        self.max_w = num("max_angular_speed", 0.50)
        self.k_heading = num("heading_gain", 1.15)
        self.k_drive_heading = num("drive_heading_gain", 1.05)
        self.max_corr_w = num("max_drive_yaw_correction", 0.24)
        self.k_approach = num("approach_gain", 0.72)
        self.rot_tol = math.radians(num("heading_tolerance_deg", 5.0))
        self.reacquire = math.radians(num("reacquire_heading_deg", 18.0))
        self.arrival_tol = num("arrival_tolerance", 0.085)
        self.settle = num("settle_time", 0.45)
        self.waypoint_timeout = num("waypoint_timeout", 45.0)
        self.max_total = num("max_total_time", 300.0)
        self.log_interval = num("log_interval", 2.0)

        self.waypoints = []
        for i, item in enumerate(data.get("waypoints") or []):
            self.waypoints.append({
                "name": str(item.get("name", f"wp{i + 1}")),
                "x": float(item["x"]),
                "y": float(item["y"]),
            })
        if not self.waypoints:
            raise ValueError("auto route YAML has no waypoints")

        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._odom_cb, 20)
        self.pose = None
        self.wp_idx = 0
        self.mode = "rotate"
        self.success = False
        self.finished = False
        self.start_time = None
        self.wp_start_time = None
        self.last_log_time = 0.0
        self.reached_started = None
        self.last_state = None
        self._timer = self.create_timer(0.05, self._control)
        print(
            f"[auto_mapper] route={self.route_file} waypoints={len(self.waypoints)} "
            f"max_v={self.max_v:.2f}m/s max_w={self.max_w:.2f}rad/s",
            flush=True,
        )
        print(
            f"[auto_mapper] AUTO_MAPPER_START route={self.route_file.name} "
            f"waypoints={len(self.waypoints)}",
            flush=True,
        )

    def _odom_cb(self, msg):
        position = msg.pose.pose.position
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.pose = (float(position.x), float(position.y), float(math.atan2(siny, cosy)))
        if self.start_time is None:
            self.start_time = time.monotonic()
            self.wp_start_time = self.start_time

    def _publish(self, v, w):
        msg = Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.pub.publish(msg)

    def _stop(self):
        self._publish(0.0, 0.0)

    def _finish(self, success, reason):
        if self.finished:
            return
        self.finished = True
        self.success = bool(success)
        self._stop()
        elapsed = 0.0 if self.start_time is None else time.monotonic() - self.start_time
        print(
            f"[auto_mapper] AUTO_MAPPER_DONE success={self.success} "
            f"elapsed={elapsed:.1f}s reached={self.wp_idx}/{len(self.waypoints)} reason={reason}",
            flush=True,
        )
        if self._timer is not None:
            self._timer.cancel()

    def _control(self):
        if self.finished or self.pose is None:
            return
        now = time.monotonic()
        if now - self.start_time > self.max_total:
            self._finish(False, "max_total_time")
            return
        if now - self.wp_start_time > self.waypoint_timeout:
            self._finish(False, f"waypoint_timeout:{self.waypoints[self.wp_idx]['name']}")
            return

        x, y, yaw = self.pose
        if self.reached_started is not None:
            self._stop()
            if now - self.reached_started >= self.settle:
                self.reached_started = None
                self.wp_idx += 1
                if self.wp_idx >= len(self.waypoints):
                    self._finish(True, "route_complete")
                    return
                self.mode = "rotate"
                self.wp_start_time = now
                self.last_log_time = 0.0
            return

        wp = self.waypoints[self.wp_idx]
        dx, dy = wp["x"] - x, wp["y"] - y
        dist = math.hypot(dx, dy)
        if dist <= self.arrival_tol:
            self._stop()
            self.reached_started = now
            print(
                f"[auto_mapper] REACHED {self.wp_idx + 1}/{len(self.waypoints)} {wp['name']} "
                f"x={x:.3f} y={y:.3f} yaw={math.degrees(yaw):.1f}deg "
                f"dist={dist:.3f}m t={now - self.start_time:.1f}s",
                flush=True,
            )
            return

        bearing = math.atan2(dy, dx)
        herr = wrap_angle(bearing - yaw)

        if self.mode == "rotate":
            if abs(herr) <= self.rot_tol:
                self.mode = "drive"
            else:
                w = max(-self.max_w, min(self.max_w, self.k_heading * herr))
                self._publish(0.0, w)
                self._maybe_log(now, wp, dist, herr, 0.0, w)
                return

        if self.mode == "drive":
            if abs(herr) > self.reacquire:
                self.mode = "rotate"
                self._publish(0.0, max(-self.max_w, min(self.max_w, self.k_heading * herr)))
                return
            # Proportional slowdown near the goal; rotate in place again if
            # a small overshoot turns the line-of-sight outside the tolerance.
            v = min(self.max_v, self.k_approach * dist)
            w = max(-self.max_corr_w, min(self.max_corr_w, self.k_drive_heading * herr))
            self._publish(v, w)
            self._maybe_log(now, wp, dist, herr, v, w)

    def _maybe_log(self, now, wp, dist, herr, v, w):
        if now - self.last_log_time < self.log_interval:
            return
        self.last_log_time = now
        x, y, yaw = self.pose
        print(
            f"[auto_mapper] {self.wp_idx + 1}/{len(self.waypoints)} {wp['name']} "
            f"pos=({x:.2f},{y:.2f}) yaw={math.degrees(yaw):.1f}deg "
            f"dist_goal={dist:.2f}m herr={math.degrees(herr):+.1f}deg "
            f"cmd=({v:.2f},{w:+.2f}) mode={self.mode} t={now - self.start_time:.1f}s",
            flush=True,
        )


def main(args=None):
    rclpy.init(args=args)
    node = None
    rc = 0
    try:
        node = AutoMapper()
        # Do not call rclpy.shutdown() from inside a timer callback (that can
        # make the console-script exit nonzero after a successful route).
        # Leave the context alive until the main loop observes ``finished``
        # and returns the explicit exit code.
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        if rclpy.ok():
            print(f"[auto_mapper] ERROR: {type(exc).__name__}: {exc}", flush=True)
            rc = 2
    finally:
        if node is not None:
            try:
                node._stop()
            except Exception:
                pass
            if not node.finished:
                elapsed = 0.0 if node.start_time is None else time.monotonic() - node.start_time
                print(
                    f"[auto_mapper] AUTO_MAPPER_DONE success=False "
                    f"elapsed={elapsed:.1f}s reached={node.wp_idx}/{len(node.waypoints)} reason=interrupted",
                    flush=True,
                )
                rc = 1
            elif not node.success:
                rc = 1
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
