import numpy as np


class TrajectoryGenerator:
    """
    General 2D trajectory generator with time parameterization.
    Supports: line, circle, ellipse, lemniscate (∞), s_curve, figure8.
    Provides position, velocity, acceleration, jerk, snap, and yaw.
    """

    def __init__(
        self,
        traj_type="circle",
        center=(0.0, 0.0),
        params=None,
        duration=10.0,
        yaw_mode="tangent",
        phase=0.0,
        repeat=True,
    ):
        """
        Args:
            traj_type: str, one of ['line', 'circle', 'ellipse', 'lemniscate', 's_curve', 'figure8']
            center   : (x,y), 轨迹的世界坐标中心
            params   : dict, type-specific parameters
            duration : 跑完一圈所需的总时间(周期 T)
            yaw_mode : 机器人朝向模式 'tangent' (车头始终朝向切线方向（也就是前进方向）)
                        or 'sin' (车头按正弦波摆动)
            phase    : float, phase offset in seconds
            repeat   : True: 时间会循环(t%T), 轨迹会不断重复跑。
                       False: 时间会卡在 duration(min(t, T))，跑完一圈后停在终点
        """
        self.traj_type = traj_type
        self.center = np.array(center, dtype=float)
        self.params = params or {}
        self.duration = duration
        self.phase = phase
        self.repeat = repeat
        self.omega = 2 * np.pi / duration
        self.yaw_mode = yaw_mode

    # ------------------------------------------------
    def update(self, t):
        """Compute trajectory state at time t."""
        # --- ✅ 1️⃣ Clamp or wrap time ---
        if not self.repeat:
            # 不重复模式：时间到顶就停
            t = min(t, self.duration)
        else:
            # 重复模式：时间取余，实现循环
            t = t % self.duration

        tau = self.omega * (t + self.phase)

        # --- 2️⃣ Generate trajectory by type ---
        if self.traj_type == "circle":
            r = self.params.get("radius", 1.0)
            x = self.center + np.array([r * np.cos(tau), r * np.sin(tau)])
            x_dot = np.array([-r * self.omega * np.sin(tau), r * self.omega * np.cos(tau)])
            x_ddot = np.array([-r * (self.omega**2) * np.cos(tau), -r * (self.omega**2) * np.sin(tau)])
            x_dddot = np.array([r * (self.omega**3) * np.sin(tau), -r * (self.omega**3) * np.cos(tau)])
            x_ddddot = np.array([r * (self.omega**4) * np.cos(tau), r * (self.omega**4) * np.sin(tau)])

        elif self.traj_type == "ellipse":
            a = self.params.get("a", 1.0)
            b = self.params.get("b", 0.5)
            x = self.center + np.array([a * np.cos(tau), b * np.sin(tau)])
            x_dot = np.array([-a * self.omega * np.sin(tau), b * self.omega * np.cos(tau)])
            x_ddot = np.array([-a * (self.omega**2) * np.cos(tau), -b * (self.omega**2) * np.sin(tau)])
            x_dddot = np.array([a * (self.omega**3) * np.sin(tau), -b * (self.omega**3) * np.cos(tau)])
            x_ddddot = np.array([a * (self.omega**4) * np.cos(tau), b * (self.omega**4) * np.sin(tau)])

        elif self.traj_type == "line":
            start = np.array(self.params.get("start", [-1.0, 0.0]))
            end = np.array(self.params.get("end", [1.0, 0.0]))
            T = self.duration
            alpha = np.clip(t / T, 0, 1)
            x = (1 - alpha) * start + alpha * end
            x_dot = (end - start) / T
            x_ddot = x_dddot = x_ddddot = np.zeros(2)

        elif self.traj_type == "lemniscate":
            a = self.params.get("a", 1.0)
            x = self.center + np.array([a * np.cos(tau), a * np.sin(tau) * np.cos(tau)])
            x_dot = np.array([-a * self.omega * np.sin(tau), a * self.omega * np.cos(2 * tau)])
            x_ddot = np.array([-a * (self.omega**2) * np.cos(tau), -2 * a * (self.omega**2) * np.sin(2 * tau)])
            x_dddot = np.array([a * (self.omega**3) * np.sin(tau), -4 * a * (self.omega**3) * np.cos(2 * tau)])
            x_ddddot = np.array([a * (self.omega**4) * np.cos(tau), 8 * a * (self.omega**4) * np.sin(2 * tau)])

        elif self.traj_type == "figure8":
            a = self.params.get("a", 1.0)
            x = self.center + np.array([a * np.sin(tau), 0.5 * a * np.sin(2 * tau)])
            x_dot = np.array([a * self.omega * np.cos(tau), a * self.omega * np.cos(2 * tau)])
            x_ddot = np.array([-a * (self.omega**2) * np.sin(tau), -2 * a * (self.omega**2) * np.sin(2 * tau)])
            x_dddot = np.array([-a * (self.omega**3) * np.cos(tau), -4 * a * (self.omega**3) * np.cos(2 * tau)])
            x_ddddot = np.array([a * (self.omega**4) * np.sin(tau), 8 * a * (self.omega**4) * np.sin(2 * tau)])

        elif self.traj_type == "s_curve":
            L = self.params.get("length", 4.0)
            H = self.params.get("height", 1.0)
            x = self.center + np.array([L * (tau / (2 * np.pi) - 0.5), H * np.sin(tau)])
            x_dot = np.array([L * self.omega / (2 * np.pi), H * self.omega * np.cos(tau)])
            x_ddot = np.array([0, -H * (self.omega**2) * np.sin(tau)])
            x_dddot = np.array([0, -H * (self.omega**3) * np.cos(tau)])
            x_ddddot = np.array([0, H * (self.omega**4) * np.sin(tau)])

        elif self.traj_type == "custom":
            # 自定义点列轨迹：params["points"] 为 (N,2) 世界坐标点，按总弧长等参数化，
            # 时间 t 映射到 s = t / duration；closed=True 时首尾相连、可配合 repeat=True 循环。
            pts = np.asarray(self.params["points"], dtype=float)
            if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] != 2:
                raise ValueError("custom 轨迹需要 params['points'] 形状为 (N,2) 且 N>=2")
            closed = bool(self.params.get("closed", False))
            seg = np.hypot(*np.diff(pts, axis=0).T)
            u = np.r_[0.0, np.cumsum(seg)]
            u = u / u[-1]
            s = float(np.clip(t / self.duration, 0.0, 1.0))

            def _pos(sq):
                return np.array([np.interp(sq, u, pts[:, 0]),
                                 np.interp(sq, u, pts[:, 1])])

            x = _pos(s)
            eps = 1e-3
            if closed:
                s_a = (s - eps) % 1.0
                s_b = (s + eps) % 1.0
                x_dot = (_pos(s_b) - _pos(s_a)) / (2.0 * eps * self.duration)
            else:
                s0 = max(0.0, s - eps)
                s1 = min(1.0, s + eps)
                x_dot = (_pos(s1) - _pos(s0)) / ((s1 - s0) * self.duration)
            x_ddot = x_dddot = x_ddddot = np.zeros(2)

        else:
            raise ValueError(f"Unknown trajectory type '{self.traj_type}'")

        # --- 3️⃣ heading (yaw) ---
        if self.yaw_mode == "tangent":
            theta = np.arctan2(x_dot[1], x_dot[0])
        elif self.yaw_mode == "sin":
            theta = np.sin(self.omega * t)
        else:
            theta = 0.0

        return dict(x=x, x_dot=x_dot, x_ddot=x_ddot, x_dddot=x_dddot, x_ddddot=x_ddddot, theta=theta, t=t)


# ------------------ test -------------------
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    traj = TrajectoryGenerator("figure8", params={"a": 2.0}, duration=60.0, repeat=False)
    ts = np.linspace(0, 60, 400)
    pts = np.array([traj.update(t)["x"] for t in ts])

    plt.figure()
    plt.plot(pts[:, 0], pts[:, 1], "r")
    plt.axis("equal")
    plt.title("Figure-8 Trajectory with Duration Clamping")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()
