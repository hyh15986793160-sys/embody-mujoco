"""把线稿/笔迹图片转成可用于 MPC 跟踪的二维轨迹点列。

流程: 读图 -> 前景掩码(按边框背景色距离) -> 闭运算/去小噪点 -> 骨架化
      -> 骨架像素图按欧拉路径排序(支持自交/多环笔迹)
      -> 样条平滑 -> 等弧长重采样 -> 像素坐标转世界坐标

命令行用法（在仓库根目录）:
  python utils/image_to_path.py --image media/sample_open_stroke.png --world-width 4
"""
import argparse
import math
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import splprep, splev
from skimage.measure import label
from skimage.morphology import (closing, disk, remove_small_holes,
                                remove_small_objects, skeletonize)


def _load_rgb(path, max_dim=900):
    """读图并对过大的图片等比缩小（与后续掩码/叠加图保持同一尺寸）。"""
    img = Image.open(path)
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    if max_dim and max(img.size) > max_dim:
        scale = max_dim / max(img.size)
        img = img.resize((max(1, int(round(img.width * scale))),
                          max(1, int(round(img.height * scale)))), Image.Resampling.BILINEAR)
    return img


def load_mask(path, thresh=60.0, max_dim=900):
    """前景掩码：与边框背景色 RGB 距离大于阈值的像素算笔迹。"""
    rgb_img = _load_rgb(path, max_dim)
    rgb = np.asarray(rgb_img, dtype=np.float32)
    border = np.concatenate([
        rgb[0:2].reshape(-1, 3), rgb[-2:].reshape(-1, 3),
        rgb[:, 0:2].reshape(-1, 3), rgb[:, -2:].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg_rgb, axis=2)
    mask = dist > thresh
    if mask.mean() > 0.5:  # 保险：前景判反时翻转
        mask = ~mask
    return mask


def _hierholzer(edges, adj_e, start):
    """Hierholzer 求欧拉路径/回路；遇到交叉口优先直行，减少无谓拐弯。"""
    used = [False] * len(edges)
    stack = [(start, None)]  # (当前点, 上一点)
    path = []
    while stack:
        u, prev = stack[-1]
        best_eid = None
        best_score = -2.0
        for eid in adj_e[u]:
            if used[eid]:
                continue
            a, b = edges[eid]
            v = b if a == u else a
            if prev is None:
                best_eid = eid
                break
            din = (u[0] - prev[0], u[1] - prev[1])
            dout = (v[0] - u[0], v[1] - u[1])
            n1 = math.hypot(*din)
            n2 = math.hypot(*dout)
            sc = (din[0] * dout[0] + din[1] * dout[1]) / (n1 * n2) if n1 and n2 else -2.0
            if sc > best_score:
                best_score = sc
                best_eid = eid
        if best_eid is None:
            path.append(stack.pop()[0])
        else:
            used[best_eid] = True
            a, b = edges[best_eid]
            v = b if a == u else a
            stack.append((v, u))
    path.reverse()
    return path


def order_skeleton(skel):
    """把 1px 骨架像素排成一条连续路径，返回 (N,2) 像素坐标 (x, y) 和是否闭环。

    用欧拉路径思想：像素是节点、相邻像素是边；手绘单笔迹在自交处度数为偶数，
    一次欧拉回路正好把所有墨迹各走一遍（交叉口优先直行，尽量还原原笔顺）。
    骨架像素化偶尔产生奇度点，用最近配对虚边补齐。
    """
    ys, xs = np.nonzero(skel)
    if len(ys) == 0:
        raise ValueError("图片中没有提取到有效轨迹")
    pixset = set(zip(xs.tolist(), ys.tolist()))

    def neighbours(p):
        x, y = p
        out = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                q = (x + dx, y + dy)
                if q not in pixset:
                    continue
                if dx != 0 and dy != 0:
                    # 避免骨架斜向相邻形成的小三角形旁路
                    if (x + dx, y) in pixset or (x, y + dy) in pixset:
                        continue
                out.append((q, math.hypot(dx, dy)))
        return out

    adj = {p: neighbours(p) for p in pixset}

    # 2-core：反复剥离度<=1的骨架毛刺，核心非空说明笔迹是闭环
    active = set(pixset)
    stack = [p for p in active if len(adj[p]) <= 1]
    while stack:
        p = stack.pop()
        if p not in active:
            continue
        active.remove(p)
        for q, _ in adj[p]:
            if q in active and sum(1 for qq, _ in adj[q] if qq in active) <= 1:
                stack.append(q)
    # 只有「核心外只剩极短毛刺」时才当闭环；若核心外还有长尾巴，
    # 说明是带自交的开笔迹（如涂鸦），必须全图走欧拉路径才能覆盖两端
    removed = len(pixset) - len(active)
    closed = len(active) > 0 and removed <= max(40, int(0.05 * len(pixset)))
    nodes = active if closed else set(pixset)

    # 建无向边
    edges = []
    adj_e = {p: [] for p in nodes}
    seen = set()
    for u in nodes:
        for v, _ in adj[u]:
            if v not in nodes:
                continue
            key = (u, v) if u < v else (v, u)
            if key in seen:
                continue
            seen.add(key)
            eid = len(edges)
            edges.append((u, v))
            adj_e[u].append(eid)
            adj_e[v].append(eid)
    if not edges:
        return np.asarray([next(iter(pixset))], dtype=float), False

    def add_virtual(a, b):
        eid = len(edges)
        edges.append((a, b))
        adj_e[a].append(eid)
        adj_e[b].append(eid)

    def pair_and_fill(odd_list):
        rest = sorted(odd_list)
        while len(rest) >= 2:
            a = rest.pop(0)
            j = min(range(len(rest)),
                    key=lambda k: (rest[k][0] - a[0]) ** 2 + (rest[k][1] - a[1]) ** 2)
            b = rest.pop(j)
            add_virtual(a, b)

    odd = [p for p in nodes if len(adj_e[p]) % 2 == 1]
    if closed:
        pair_and_fill(odd)
        start = next(p for p in nodes if adj_e[p])
        path = _hierholzer(edges, adj_e, start)
        if path and path[0] != path[-1]:
            path.append(path[0])
    else:
        if len(odd) > 2:
            # 多于两个奇度点（骨架分叉）：最远的一对当起终点，其余就近配对
            bi, bj, best = 0, 1, -1.0
            for i in range(len(odd)):
                for j in range(i + 1, len(odd)):
                    dd = (odd[i][0] - odd[j][0]) ** 2 + (odd[i][1] - odd[j][1]) ** 2
                    if dd > best:
                        bi, bj, best = i, j, dd
            endpoints = [odd[bi], odd[bj]]
            pair_and_fill([p for p in odd if p not in endpoints])
        elif len(odd) == 2:
            endpoints = odd
        else:
            a = next(iter(nodes))
            b = max(nodes, key=lambda q: (q[0] - a[0]) ** 2 + (q[1] - a[1]) ** 2)
            endpoints = [a, b]
        path = _hierholzer(edges, adj_e, endpoints[0])

    return np.asarray(path, dtype=float), closed


def smooth_resample(pix_xy, closed, n_points=300, smooth_px=1.2):
    """在像素坐标系下做样条平滑，并等弧长重采样为 n_points 个点。"""
    pts = np.asarray(pix_xy, dtype=float)
    if len(pts) > 1:
        keep = np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 1e-9]
        pts = pts[keep]
    if len(pts) < 3:
        idx = np.linspace(0, len(pts) - 1, n_points).round().astype(int)
        return pts[idx]

    if closed:
        if np.hypot(*(pts[0] - pts[-1])) > 1e-6:
            pts = np.vstack([pts, pts[0]])
        u = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        u /= u[-1]
        fit_pts, fit_u = pts[:-1], u[:-1]
        tck, _ = splprep([fit_pts[:, 0], fit_pts[:, 1]], u=fit_u,
                         s=smooth_px ** 2 * len(fit_pts), per=1, k=3)
    else:
        u = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        u /= u[-1]
        tck, _ = splprep([pts[:, 0], pts[:, 1]], u=u,
                         s=smooth_px ** 2 * len(pts), per=0, k=3)
    uu = np.linspace(0.0, 1.0, max(2000, 8 * len(pts)))
    xs, ys = splev(uu, tck)
    dense = np.stack([xs, ys], axis=1)

    # 保护：样条过冲异常时退回折线
    span = pts.max(axis=0) - pts.min(axis=0)
    margin = 0.5 * float(max(span)) + 10.0
    if (np.any(dense.min(axis=0) < pts.min(axis=0) - margin) or
            np.any(dense.max(axis=0) > pts.max(axis=0) + margin)):
        dense = pts

    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(dense, axis=0).T))]
    targets = np.linspace(0.0, cum[-1], n_points)
    out = np.column_stack([np.interp(targets, cum, dense[:, 0]),
                           np.interp(targets, cum, dense[:, 1])])
    if closed:
        out[-1] = out[0]
    return out


def image_to_trajectory(path, world_width=4.0, n_points=300, smooth_px=1.2,
                        thresh=60.0, closed=None, max_dim=900):
    """图片 -> 世界坐标轨迹点 (n_points, 2)，同时返回 info 与像素点（用于叠加图）。"""
    mask = load_mask(path, thresh=thresh, max_dim=max_dim)
    mask = closing(mask, disk(2))
    mask = remove_small_holes(mask, max_size=64)
    mask = remove_small_objects(mask, max_size=40)
    # 只保留面积最大的连通笔迹，去掉零散噪点/第二笔
    lab = label(mask, connectivity=2)
    if lab.max() > 1:
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        mask = lab == counts.argmax()
    skel = skeletonize(mask)
    if not skel.any():
        raise ValueError("图片中没有提取到有效轨迹（二值化/去噪后为空）")

    pix, auto_closed = order_skeleton(skel)
    is_closed = auto_closed if closed is None else bool(closed)
    res_px = smooth_resample(pix, is_closed, n_points=n_points, smooth_px=smooth_px)

    h, w = mask.shape
    scale = world_width / float(w)  # 整张图宽对应 world_width 米
    world = np.column_stack([
        (res_px[:, 0] - w / 2.0) * scale,
        -(res_px[:, 1] - h / 2.0) * scale,  # 图片 y 向下，世界 y 向上
    ])
    seg = np.hypot(*np.diff(world, axis=0).T)
    info = {
        "closed": is_closed,
        "image_size": (w, h),
        "meters_per_pixel": scale,
        "path_length": float(seg.sum()),
        "skeleton_pixels": int(skel.sum()),
        "trajectory_pixels": int(len(res_px)),
        "bbox": (float(world[:, 0].min()), float(world[:, 0].max()),
                 float(world[:, 1].min()), float(world[:, 1].max())),
    }
    return world, info, res_px


def save_overlay(image_path, res_px, out_path, max_dim=900):
    """把提取并重采样后的轨迹叠加画在原图上，用于检查提取效果。"""
    img = _load_rgb(image_path, max_dim=max_dim).copy()
    draw = ImageDraw.Draw(img)
    pts = [(float(x), float(y)) for x, y in res_px]
    draw.line(pts, fill=(220, 30, 30), width=3)
    x0, y0 = pts[0]
    draw.ellipse([x0 - 6, y0 - 6, x0 + 6, y0 + 6], fill=(0, 170, 0))
    if np.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 2:
        xe, ye = pts[-1]
        draw.rectangle([xe - 6, ye - 6, xe + 6, ye + 6], fill=(30, 80, 220))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--world-width", type=float, default=4.0)
    ap.add_argument("--n-points", type=int, default=300)
    ap.add_argument("--thresh", type=float, default=60.0)
    ap.add_argument("--closed", action="store_true", help="强制按闭合轨迹处理")
    ap.add_argument("--overlay", default="")
    args = ap.parse_args()

    pts, info, res_px = image_to_trajectory(
        args.image, world_width=args.world_width, n_points=args.n_points,
        thresh=args.thresh, closed=True if args.closed else None)
    overlay = args.overlay or os.path.splitext(args.image)[0] + "_overlay.png"
    save_overlay(args.image, res_px, overlay)
    print(f"closed={info['closed']} image={info['image_size']} "
          f"skel_px={info['skeleton_pixels']} m/px={info['meters_per_pixel']:.5f}")
    print(f"points={pts.shape} length={info['path_length']:.2f}m "
          f"bbox=x[{info['bbox'][0]:.2f},{info['bbox'][1]:.2f}] y[{info['bbox'][2]:.2f},{info['bbox'][3]:.2f}]")
    print(f"overlay saved: {overlay}")
