"""MuJoCo environment wrapper for the four-wheel-drive LIMO patrol robot."""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np

from .robot import LimoRobot

LIMO_XML = Path(__file__).resolve().parent / "assets" / "limo" / "limo.xml"


class LimoEnv:
    """Small Gym-like wrapper around a generated LIMO MuJoCo scene.

    Control runs at ``20 Hz`` by default (``dt=0.05``, ten 5 ms physics steps).
    Use ``env.robot.set_ctrl(v, w)`` for direct access or ``env.step((v, w))``
    for a frame-skipped simulation step.
    """

    def __init__(self, xml_path=None, dt=0.05, render=False, max_v=1.0, max_w=1.5):
        self.xml_path = str(Path(xml_path).resolve()) if xml_path is not None else str(LIMO_XML)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        timestep = float(self.model.opt.timestep)
        self.frame_skip = max(1, int(round(float(dt) / timestep)))
        if abs(self.frame_skip * timestep - float(dt)) > 1e-9:
            raise ValueError(f"[LimoEnv] dt={dt} is not an integer multiple of model timestep {timestep}.")
        self.dt = self.frame_skip * timestep
        self.robot = LimoRobot(self.model, self.data, max_v=max_v, max_w=max_w)
        self.base_z = float(self.model.body_pos[self.robot.robot_id][2])
        self.sim_time = 0.0
        # Optional wall-clock pacing for an interactive viewer.  None = run as
        # fast as possible (used by headless tests).  1.0 = real time, 0.5 =
        # slow motion: one simulated second takes two wall-clock seconds.
        self.realtime_factor = None
        self._wall_base = time.monotonic()
        self.viewer = None
        if render:
            from .mujoco_visualization import MujocoViewer

            self.viewer = MujocoViewer(self.model, self.data)

    def reset(self, state=None):
        """Reset the complete physics state and optionally set ``[x, y, yaw]``."""
        mujoco.mj_resetData(self.model, self.data)
        if state is None:
            x, y, z, yaw = 0.0, 0.0, self.base_z, 0.0
        else:
            values = np.asarray(state, dtype=float).reshape(-1)
            if values.size == 3:
                x, y, yaw = values
                z = self.base_z
            elif values.size == 4:
                x, y, z, yaw = values
            else:
                raise ValueError("[LimoEnv] state must be [x, y, yaw] or [x, y, z, yaw].")
        a = self.robot.adr
        self.data.qpos[a : a + 3] = [x, y, z]
        self.data.qpos[a + 3 : a + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        self.data.qpos[a + 7 :] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.sim_time = 0.0
        self._wall_base = time.monotonic()
        mujoco.mj_forward(self.model, self.data)
        if self.viewer is not None:
            self.viewer.reset()
        return self.get_state()

    def set_realtime_factor(self, factor):
        """Enable slow-motion/real-time pacing, or pass None to disable it."""
        if factor is not None:
            factor = float(factor)
            if not np.isfinite(factor) or factor <= 0.0:
                raise ValueError("[LimoEnv] realtime factor must be positive or None.")
        self.realtime_factor = factor
        if factor is not None:
            self._wall_base = time.monotonic() - self.sim_time / factor

    def get_state(self):
        return self.robot.get_state()

    def step(self, action):
        """Apply ``(v, w)`` for one control period.

        Returns ``(state[x,y,yaw], collided_with_obstacle)``.
        """
        v, w = action
        for _ in range(self.frame_skip):
            self.robot.set_ctrl(v, w)
            mujoco.mj_step(self.model, self.data)
        self.sim_time += self.dt
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.render()
        if self.realtime_factor is not None:
            target_wall = self._wall_base + self.sim_time / self.realtime_factor
            delay = target_wall - time.monotonic()
            if delay > 0.0:
                time.sleep(delay)
        return self.get_state(), bool(self.robot.is_collid())

    def zero_control(self):
        self.robot.set_ctrl(0.0, 0.0)
        self.data.ctrl[self.robot.ctrl_idx] = 0.0

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
