#!/usr/bin/env python3
"""Formal acceptance tests for the LIMO MuJoCo patrol project.

Run in the project venv (vmware Ubuntu):
    .venv/bin/python -m unittest -v test_limo_map.py

Covers:
  1. LIMO MJCF geometry/mass/actuators/sensors + straight 2 m and 90 deg turn.
  2. Demo ROS map orientation, A* planning, and generated MuJoCo scene alignment.
  3. Real saved map quality (check_map.py) and end-to-end headless patrol metrics.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.limo_env import LimoEnv  # noqa: E402
from env.robot import LimoRobot  # noqa: E402
from planning.a_star import Astar  # noqa: E402
from scripts.map_builder import load_map, load_map_info, to_gridmap, build_scene  # noqa: E402


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _real_artifacts():
    """Prefer canonical delivered artifacts, fall back to first automatic map."""
    candidates = [
        (ROOT / "maps" / "my_map.yaml", ROOT / "maps" / "waypoints.yaml"),
        (ROOT / "maps" / "my_map_auto_partial.yaml", ROOT / "maps" / "my_waypoints.yaml"),
        (ROOT / "maps" / "my_map_auto.yaml", ROOT / "maps" / "my_waypoints.yaml"),
    ]
    for map_yaml, waypoint_yaml in candidates:
        if map_yaml.is_file() and waypoint_yaml.is_file():
            return map_yaml, waypoint_yaml
    return None, None


class TestLimoModelAndMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xml = ROOT / "env" / "assets" / "limo" / "limo.xml"
        cls.model = mujoco.MjModel.from_xml_path(str(cls.xml))
        cls.data = mujoco.MjData(cls.model)

    def test_01_mjcf_parameters_match_course_urdf(self):
        m = self.model
        d = self.data
        self.assertAlmostEqual(float(m.opt.timestep), 0.005, places=9)
        self.assertEqual(int(m.opt.integrator), int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST))
        self.assertEqual(m.nu, 4)
        self.assertEqual(m.nsensor, 4)

        r = LimoRobot(m, d)
        self.assertAlmostEqual(float(m.body_mass[r.robot_id]), 2.1557, places=4)
        for name in LimoRobot.WHEEL_BODIES:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            self.assertGreaterEqual(bid, 0, name)
            self.assertAlmostEqual(float(m.body_mass[bid]), 0.5, places=6)
        self.assertAlmostEqual(float(m.body_subtreemass[r.robot_id]), 2.1557 + 4 * 0.5, places=4)

        # Relative wheel placement: x=+-wheelbase/2, y=+-track/2, z=-0.100998.
        expected = {
            "front_left_wheel": (0.10, 0.07),
            "front_right_wheel": (0.10, -0.07),
            "rear_left_wheel": (-0.10, 0.07),
            "rear_right_wheel": (-0.10, -0.07),
        }
        for name, (ex, ey) in expected.items():
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            np.testing.assert_allclose(m.body_pos[bid], [ex, ey, -0.100998], atol=1e-6)
        self.assertAlmostEqual(float(m.body_pos[r.robot_id][2]), 0.145998, places=6)

        # Collision box half extents and wheel radius/half width.
        base_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "base_collision")
        np.testing.assert_allclose(m.geom_size[base_gid], [0.065, 0.06, 0.05], atol=1e-6)
        for wheel in ("front_left", "front_right", "rear_left", "rear_right"):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, wheel + "_tyre")
            self.assertEqual(int(m.geom_type[gid]), int(mujoco.mjtGeom.mjGEOM_CYLINDER))
            self.assertAlmostEqual(float(m.geom_size[gid][0]), 0.045, places=6)
            self.assertAlmostEqual(float(m.geom_size[gid][1]), 0.0225, places=6)
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, wheel + "_joint")
            np.testing.assert_allclose(m.jnt_axis[jid], [0, 1, 0], atol=1e-9)
        for aid in r.ctrl_idx:
            np.testing.assert_allclose(m.actuator_ctrlrange[aid], [-30, 30])
        for sid in range(m.nsensor):
            self.assertEqual(int(m.sensor_type[sid]), int(mujoco.mjtSensor.mjSENS_JOINTVEL))

    def test_02_four_wheel_command_mapping(self):
        mujoco.mj_resetData(self.model, self.data)
        r = LimoRobot(self.model, self.data, max_v=0.5, max_w=1.0)
        targets = r.set_ctrl(0.2, 0.0)
        np.testing.assert_allclose(targets, [0.2 / 0.045] * 4, atol=1e-9)
        # +w is left/CCW: left wheels slower (negative at v=0), right positive.
        targets = r.set_ctrl(0.0, 0.4)
        np.testing.assert_allclose(
            targets, [-0.4 * 0.07 / 0.045, 0.4 * 0.07 / 0.045, -0.4 * 0.07 / 0.045, 0.4 * 0.07 / 0.045], atol=1e-9
        )
        np.testing.assert_allclose(r.get_wheel_speed_targets(), targets, atol=1e-9)
        # max_v/max_w clamps are active
        targets = r.set_ctrl(99.0, -99.0)
        self.assertLessEqual(np.max(np.abs(targets)), 30.0 + 1e-9)

    def test_03_straight_two_metres(self):
        m = mujoco.MjModel.from_xml_path(str(self.xml))
        d = mujoco.MjData(m)
        r = LimoRobot(m, d, max_v=0.5, max_w=1.0)
        mujoco.mj_forward(m, d)
        self.assertEqual(r.get_state().shape, (3,))
        r.set_ctrl(0.25, 0.0)
        t = 0.0
        max_dz = 0.0
        while t < 12.0 and r.get_pos()[0] < 2.0:
            mujoco.mj_step(m, d)
            t += float(m.opt.timestep)
            max_dz = max(max_dz, abs(float(r.get_pos()[2]) - r.BASE_Z))
        self.assertGreaterEqual(r.get_pos()[0], 2.0, "LIMO 未能在 12 s 内直行 2 m")
        self.assertLess(abs(float(r.get_pos()[0]) - 2.0), 0.05)
        self.assertLess(abs(float(r.get_pos()[1])), 0.02)
        self.assertLess(abs(math.degrees(float(r.get_yaw()))), 3.0)
        self.assertLess(max_dz, 0.02, "直行时车体离地/失稳")
        self.assertFalse(r.is_collid(), "独立场景不应有 ob_* 碰撞")
        measured = r.get_wheel_speeds()
        np.testing.assert_allclose(measured, [0.25 / 0.045] * 4, atol=0.15)

    def test_04_in_place_turn_ninety_degrees(self):
        m = mujoco.MjModel.from_xml_path(str(self.xml))
        d = mujoco.MjData(m)
        r = LimoRobot(m, d, max_v=0.5, max_w=1.0)
        r.set_ctrl(0.0, 0.4)
        unwrapped, prev, t = 0.0, float(r.get_yaw()), 0.0
        min_upright = 1.0
        while t < 25.0 and unwrapped < math.pi / 2.0:
            mujoco.mj_step(m, d)
            t += float(m.opt.timestep)
            cur = float(r.get_yaw())
            unwrapped += float(_wrap(cur - prev))
            prev = cur
            qw, qx, qy, qz = d.qpos[3:7]
            min_upright = min(min_upright, 1.0 - 2.0 * (qx * qx + qy * qy))
        self.assertGreaterEqual(unwrapped, math.pi / 2.0, "25 s 内未完成左转 90 度")
        self.assertLess(abs(math.degrees(unwrapped - math.pi / 2.0)), 5.0)
        self.assertGreater(min_upright, math.cos(math.radians(15.0)), "转向时翻车/倾斜过大")
        self.assertLess(abs(float(r.get_pos()[2]) - r.BASE_Z), 0.03)
        # Same four wheels on each side are commanded; left negative/right positive.
        cmd = r.get_wheel_speed_targets()
        self.assertLess(cmd[0], 0.0)
        self.assertLess(cmd[2], 0.0)
        self.assertGreater(cmd[1], 0.0)
        self.assertGreater(cmd[3], 0.0)
        self.assertAlmostEqual(cmd[0], cmd[2], places=9)
        self.assertAlmostEqual(cmd[1], cmd[3], places=9)

    def test_05_limo_env_control_period(self):
        env = LimoEnv(self.xml, dt=0.05)
        state = env.reset([-1.0, -1.0, 0.2])
        np.testing.assert_allclose(state, [-1.0, -1.0, 0.2], atol=1e-10)
        self.assertEqual(env.frame_skip, 10)
        self.assertAlmostEqual(env.dt, 0.05)
        next_state, collided = env.step((0.0, 0.0))
        self.assertFalse(collided)
        self.assertAlmostEqual(float(env.sim_time), 0.05)
        np.testing.assert_allclose(next_state[:2], [-1.0, -1.0], atol=0.01)


class TestMapConversionAndAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yaml_path = ROOT / "maps" / "demo_map.yaml"
        cls.info = load_map_info(cls.yaml_path)
        cls.occ = load_map(None, cls.yaml_path)
        cls.grid = to_gridmap(cls.occ, cls.info["resolution"], cls.info["origin"])
        cls.waypoints_path = ROOT / "maps" / "demo_waypoints.yaml"
        cls.route = yaml.safe_load(cls.waypoints_path.read_text(encoding="utf-8"))
        cls.points = [(float(w["x"]), float(w["y"])) for w in cls.route["waypoints"]]

    def test_01_demo_map_orientation_known_points(self):
        self.assertEqual(self.occ.shape, (120, 120))
        self.assertEqual(self.info["resolution"], 0.05)
        self.assertEqual(self.info["origin"][:2], [-3.0, -3.0])
        counts = {int(v): int(c) for v, c in zip(*np.unique(self.occ, return_counts=True))}
        self.assertEqual(counts, {-1: 476, 0: 12055, 1: 1869})
        # World -> row/col checks chosen asymmetrically so a vertical flip fails.
        probes = [
            ("pillar_centre", 1.50, 0.0, 1),
            ("south_divider_low", -0.425, -1.0, 1),
            ("north_divider_west", 0.775, 1.5, 1),
            ("free_A", -2.0, 0.5, 0),
            ("free_B", 2.0, 1.5, 0),
            ("outside_unknown", -2.975, -2.975, -1),
            # Below n/s mirrored positions must NOT be occupied.
            ("pillar_mirror_free", 1.5, 1.5, 0),
            ("south_divider_mirror_free", -0.425, 1.5, 0),
            ("north_divider_mirror_free", 0.775, -1.5, 0),
        ]
        for name, x, y, expected in probes:
            with self.subTest(name=name):
                self.assertEqual(self.grid.cell_status_at(x, y), expected)

    def test_02_inflation_and_waypoints_free(self):
        self.assertAlmostEqual(self.grid.inflation_radius, 0.18 + 0.04 + 0.025)
        for (x, y), w in zip(self.points, self.route["waypoints"]):
            with self.subTest(name=w["name"]):
                self.assertTrue(self.grid.is_free_world(x, y))
        # A point only 0.1 m from an occupied cell boundary must be inflated blocked.
        self.assertFalse(self.grid.is_free_world(-0.3, -1.0))
        self.assertEqual(self.grid.grid.shape, (120, 120))
        self.assertEqual(int(self.grid.grid.size), 120 * 120)

    def test_03_astar_paths_connected_and_stay_free(self):
        self.assertTrue(bool(self.route["loop"]))
        pairs = [(self.points[i], self.points[i + 1]) for i in range(len(self.points) - 1)]
        if self.route.get("loop", True):
            pairs.append((self.points[-1], self.points[0]))
        for a, b in pairs:
            with self.subTest(start=a, goal=b):
                path, expansions = Astar(a, b, self.grid)
                self.assertIsNotNone(path)
                self.assertGreater(len(path), 2)
                self.assertGreater(expansions, 0)
                np.testing.assert_allclose(path[0], a, atol=1e-9)
                np.testing.assert_allclose(path[-1], b, atol=1e-9)
                for p in path:
                    self.assertTrue(self.grid.is_free_world(float(p[0]), float(p[1])))

    def test_04_generated_scene_boxes_match_occupancy(self):
        with tempfile.TemporaryDirectory(prefix="limo_map_test_") as td:
            out = Path(td) / "demo_scene.xml"
            stats = build_scene(
                self.occ, self.info["resolution"], self.info["origin"], out,
                wall_height=0.8, wall_thickness=0.10, boundary=True,
            )
            self.assertTrue(out.is_file())
            self.assertEqual(stats["rectangles"], 8)
            self.assertEqual(stats["boundary_geoms"], 4)
            self.assertEqual(stats["obstacle_geoms"], 12)
            m = mujoco.MjModel.from_xml_path(str(out))
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(m.ngeom)]
            ob_ids = [i for i, n in enumerate(names) if n and n.startswith("ob_")]
            self.assertEqual(len(ob_ids), 12)
            for suffix in ("south", "north", "west", "east"):
                self.assertIn("ob_boundary_" + suffix, names)
            self.assertAlmostEqual(float(m.body_subtreemass[1]), 4.1557, places=4)

            def inside_box(x, y):
                for gid in ob_ids:
                    if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX:
                        continue
                    p = m.geom_pos[gid]
                    s = m.geom_size[gid]
                    if abs(x - p[0]) <= s[0] + 1e-9 and abs(y - p[1]) <= s[1] + 1e-9:
                        return True
                return False

            # Occupied structural points map onto physical ob_* boxes.
            for x, y in [(1.5, 0.0), (-0.425, -1.0), (0.775, 1.5)]:
                self.assertTrue(inside_box(x, y), (x, y))
            # Mirrored coordinates are free and outside every obstacle box.
            for x, y in [(1.5, 1.5), (-0.425, 1.5), (0.775, -1.5)]:
                self.assertEqual(self.grid.cell_status_at(x, y), 0)
                self.assertFalse(inside_box(x, y), (x, y))
            for x, y in self.points:
                self.assertFalse(inside_box(x, y), (x, y))
            # All boxes have at least 0.10 m thickness and wall height 0.8 m.
            for gid in ob_ids:
                self.assertGreaterEqual(min(m.geom_size[gid][0], m.geom_size[gid][1]) * 2.0, 0.099999)
                self.assertAlmostEqual(float(m.geom_size[gid][2]), 0.4, places=6)


class TestRealMapAndPatrol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map_yaml, cls.waypoint_yaml = _real_artifacts()

    def test_01_real_slam_map_quality_gates(self):
        if self.map_yaml is None:
            self.skipTest("尚未保存真实 SLAM 地图和 maps/waypoints.yaml")
        with tempfile.TemporaryDirectory(prefix="limo_quality_test_") as td:
            report = Path(td) / "quality.json"
            cmd = [sys.executable, str(ROOT / "scripts" / "check_map.py"),
                   "--map", str(self.map_yaml), "--waypoints", str(self.waypoint_yaml),
                   "--json-out", str(report)]
            cp = subprocess.run(cmd, cwd=str(ROOT), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(cp.returncode, 0, cp.stdout)
            self.assertIn("RESULT=PASS", cp.stdout)
            q = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(q["ok"])
            for name, check in q["checks"].items():
                self.assertTrue(check["ok"], name)
            wp = q["waypoints"]
            self.assertTrue(wp["ok"])
            self.assertGreaterEqual(len(wp["points"]), 3)
            for leg in wp["legs"]:
                self.assertTrue(leg["ok"], leg)
                self.assertGreater(leg["length_m"], 0.0)

    def test_02_full_loop_headless_arrival_metrics(self):
        if self.map_yaml is None:
            self.skipTest("尚未保存真实 SLAM 地图和 maps/waypoints.yaml")
        with tempfile.TemporaryDirectory(prefix="limo_patrol_test_") as td:
            report_path = Path(td) / "patrol_report.json"
            cmd = [
                sys.executable, str(ROOT / "scripts" / "run_patrol.py"),
                "--map-yaml", str(self.map_yaml),
                "--waypoints", str(self.waypoint_yaml),
                "--headless", "--quiet", "--report", str(report_path),
            ]
            cp = subprocess.run(cmd, cwd=str(ROOT), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(cp.returncode, 0, cp.stdout[-4000:])
            r = json.loads(report_path.read_text(encoding="utf-8"))
            route = yaml.safe_load(self.waypoint_yaml.read_text(encoding="utf-8"))
            names = [str(w["name"]) for w in route["waypoints"]]
            expected = list(names)
            if bool(route.get("loop", True)):
                expected.append(names[0])
            self.assertTrue(r["success"], r.get("stop_reason"))
            self.assertTrue(r["collision_free"])
            self.assertEqual(int(r["collision_steps"]), 0)
            self.assertEqual(r["visited_waypoints"], expected)
            self.assertEqual(len(r["segments"]), len(expected) - 1)
            self.assertEqual(r["replans_total"], 0)
            for seg in r["segments"]:
                with self.subTest(leg=f"{seg['from']}->{seg['to']}"):
                    self.assertTrue(seg["success"])
                    self.assertEqual(seg["collision_steps"], 0)
                    self.assertLess(seg["arrival_distance_m"], 0.20)
                    self.assertLessEqual(abs(seg["heading_error_deg"]), 20.0)
                    self.assertGreater(seg["reference_length_m"], 0.0)
            self.assertLess(float(r["max_segment_arrival_error_m"]), 0.20)
            self.assertLessEqual(float(r["max_arrival_heading_error_deg"]), 20.0)
            self.assertGreater(float(r["total_sim_time_s"]), 0.0)
            self.assertAlmostEqual(float(r["robot"]["total_mass"]), 4.1557, places=4)
            rendered_scene = Path(r["scene_xml"])
            self.assertTrue(rendered_scene.is_file())
            # Laser update is at 10 Hz, planning inflation matches map_builder defaults.
            self.assertAlmostEqual(float(r["planning"]["inflation_radius_m"]), 0.245, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
