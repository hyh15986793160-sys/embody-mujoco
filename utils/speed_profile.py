"""曲率感知速度规划 + 参考速度前馈的时间参数化轨迹。

给定一串二维路径点（例如图片提取的笔迹），计算：
  1. 每个点的切线角与曲率 kappa(s)
  2. 曲率限速 v <= w_limit / |kappa|，再按加速度上限双向扫出平滑速度剖面 v(s)
  3. 积分得到时间-弧长映射 t(s)，以及 total duration T
update(t) 返回与 TrajectoryGenerator 兼容的 dict，并新增 v_ref / w_ref 供 MPC 前馈使用。
"""
import numpy as np


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _smooth_cyclic(arr, k):
    if k <= 1:
        return arr
    k = int(k) | 1
    half = k // 2
    ext = np.take(arr, range(-half, len(arr) + half), mode="wrap")
    return np.convolve(ext, np.ones(k) / k, mode="valid")


def _smooth_edge(arr, k):
    if k <= 1:
        return arr
    k = int(k) | 1
    half = k // 2
    padded = np.pad(arr, (half, half), mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


class SpeedProfiledTrajectory:
    def __init__(self, points, closed=False, v_max=0.5, a_max=0.5,
                 w_limit=0.8, v_min=0.12, smooth_win=5, n_fine=900):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 2:
            raise ValueError("points 需要 (N,2) 且 N>=2")
        keep = np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-9]
        pts = pts[keep]
        self.closed = bool(closed)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.w_limit = float(w_limit)
        self.v_min = float(min(v_min, v_max))

        seg = np.hypot(*np.diff(pts, axis=0).T)
        s0 = np.r_[0.0, np.cumsum(seg)]
        self.length = float(s0[-1])

        if self.closed:
            # 周期网格：等弧长、不含重复端点；闭合段补到周期里
            m = max(60, int(n_fine))
            ds = self.length / m
            s_grid = np.arange(m) * ds
            px = np.interp(s_grid, s0, pts[:, 0])
            py = np.interp(s_grid, s0, pts[:, 1])
            dx = (np.roll(px, -1) - np.roll(px, 1)) / (2.0 * ds)
            dy = (np.roll(py, -1) - np.roll(py, 1)) / (2.0 * ds)
            heading = np.unwrap(np.arctan2(dy, dx))
            kappa = np.array([wrap_pi(heading[(i + 1) % m] - heading[i - 1]) / (2.0 * ds) for i in range(m)])
            kappa = _smooth_cyclic(kappa, smooth_win)
            v = np.minimum(self.v_max, self.w_limit / np.maximum(np.abs(kappa), 1e-6))
            v = np.clip(v, self.v_min, self.v_max)
            for _ in range(3):
                # 反向：进弯前提前减速
                for i in range(m - 1, -1, -1):
                    nxt = (i + 1) % m
                    v[i] = min(v[i], np.sqrt(v[nxt] ** 2 + 2.0 * self.a_max * ds))
                # 正向：出弯逐渐加速
                for i in range(m):
                    prv = (i - 1) % m
                    v[i] = min(v[i], np.sqrt(v[prv] ** 2 + 2.0 * self.a_max * ds))
            # 时间积分（周期，含最后一段回到起点）
            v_next = np.roll(v, -1)
            dt_seg = ds / np.maximum(0.5 * (v + v_next), 1e-6)
            t_grid = np.r_[0.0, np.cumsum(dt_seg)]
            # 末尾补一个起点副本，便于在 [0,T] 上连续插值
            px = np.r_[px, px[0]]
            py = np.r_[py, py[0]]
            kappa = np.r_[kappa, kappa[0]]
            v = np.r_[v, v[0]]
            wind = int(round((heading[-1] - heading[0]) / (2.0 * np.pi)))
            heading = np.r_[heading, heading[0] + 2.0 * np.pi * wind]
        else:
            s_grid = np.linspace(0.0, self.length, max(200, int(n_fine)))
            px = np.interp(s_grid, s0, pts[:, 0])
            py = np.interp(s_grid, s0, pts[:, 1])
            dx = np.gradient(px, s_grid)
            dy = np.gradient(py, s_grid)
            heading = np.unwrap(np.arctan2(dy, dx))
            kappa = np.gradient(heading, s_grid)
            kappa = _smooth_edge(kappa, smooth_win)
            v = np.minimum(self.v_max, self.w_limit / np.maximum(np.abs(kappa), 1e-6))
            v = np.clip(v, self.v_min, self.v_max)
            ds = np.diff(s_grid)
            for _ in range(2):
                for i in range(len(v) - 2, -1, -1):
                    v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * self.a_max * ds[i]))
                for i in range(1, len(v)):
                    v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2.0 * self.a_max * ds[i - 1]))
            dt_seg = ds / np.maximum(0.5 * (v[:-1] + v[1:]), 1e-6)
            t_grid = np.r_[0.0, np.cumsum(dt_seg)]

        self.t_grid = t_grid
        self.duration = float(t_grid[-1])
        self.px = px
        self.py = py
        self.heading = heading
        self.kappa = kappa
        self.v = v

    def update(self, t):
        t = float(t)
        if self.closed:
            t = t % self.duration
        else:
            t = min(max(t, 0.0), self.duration)
        x = float(np.interp(t, self.t_grid, self.px))
        y = float(np.interp(t, self.t_grid, self.py))
        th = float(np.interp(t, self.t_grid, self.heading))
        v = float(np.interp(t, self.t_grid, self.v))
        kap = float(np.interp(t, self.t_grid, self.kappa))
        theta = wrap_pi(th)
        w = v * kap
        return {
            "x": np.array([x, y]),
            "x_dot": np.array([v * np.cos(theta), v * np.sin(theta)]),
            "theta": theta,
            "v_ref": v,
            "w_ref": w,
            "t": t,
        }
