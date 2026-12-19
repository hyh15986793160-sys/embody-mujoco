#!/usr/bin/env python3
"""对 slam_toolbox 保存的 pgm+yaml 做可复现的质量检查。

检查两类内容：
1. 栅格本身：可解析、自由/占用/未知比例、最大连通自由区域是否被墙封闭、
   小碎点噪声比例、预期场地覆盖率以及默认 arena 的外墙/隔墙/柱体表面是否被扫到；
2. 巡检语义（可选）：标注的 waypoints 是否落在空闲且未膨胀的格子，A* 各段
   （以及 loop 的回程）是否可达。

默认 profile=patrol_world 对应仓库内 8m×8m 测试场地；其它 world 用 --profile generic。
退出码：0=通过，1=地图质量或巡检语义不通过，2=输入无法解析。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planning.a_star import Astar  # noqa: E402
from scripts.map_builder import (  # noqa: E402
    DEFAULT_MARGIN,
    DEFAULT_ROBOT_RADIUS,
    load_map,
    load_map_info,
    to_gridmap,
)


def _fraction(hit, total):
    return float(hit) / float(total) if total else 0.0


def _route_length(points):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))


def _boundary_wall_fraction(occupancy_up, resolution=0.05, gap_tolerance_m=0.10):
    """Largest 4-connected free region: fraction of its boundary touching occupied."""
    free = occupancy_up == 0
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    labels, n = ndimage.label(free, structure=structure)
    if n == 0:
        return 0.0, 0, 0
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    largest_label = int(np.argmax(counts))
    component = labels == largest_label
    comp_pad = np.pad(component, 1, mode="constant", constant_values=False)
    occ_pad = np.pad(occupancy_up, 1, mode="constant", constant_values=-1)
    ring = ndimage.binary_dilation(comp_pad, structure=structure) & ~comp_pad
    # SLAM 栅格墙线经常是隔格、毛边的；容忍最多 gap_tolerance_m 的
    # 小缺口用于判断“闭合”，不会把真正宽的门口当作墙。
    occupied = occ_pad == 1
    gap_cells = max(0, int(math.ceil(gap_tolerance_m / resolution)))
    occupied_near = ndimage.binary_dilation(
        occupied, structure=structure, iterations=gap_cells
    ) if gap_cells > 0 else occupied
    touched_occ = int(np.count_nonzero(ring & occupied_near))
    leaked = int(np.count_nonzero(ring & ~occupied_near))
    return _fraction(touched_occ, touched_occ + leaked), int(counts[largest_label]), int(n)


def _noise_ratio(occupancy_up, small_pixels=8):
    occupied = occupancy_up == 1
    labels, n = ndimage.label(occupied, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return 0.0, 0, 0
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    total = int(sizes.sum())
    small = int(sizes[sizes < small_pixels].sum())
    return _fraction(small, total), int(total), int(n)


def _surface_hit_fraction(gridmap, a, b, tolerance_m):
    """Fraction of points along a known box centerline with occupied pixels nearby."""
    resolution = gridmap.resolution
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    samples = max(2, int(math.ceil(length / (resolution * 0.5))) + 1)
    radius_cells = int(math.ceil(tolerance_m / resolution))
    occ = gridmap.occupancy_up
    height, width = occ.shape
    hits = 0
    for t in np.linspace(0.0, 1.0, samples):
        x = a[0] + t * (b[0] - a[0])
        y = a[1] + t * (b[1] - a[1])
        r, c = gridmap.coor_to_index((x, y))
        if not gridmap.is_valid_index((r, c)):
            # map_saver_cli 会裁掉贴边的部分墙格，外墙面中心可能刚好
            # 位于图像边界外约一格。只允许在容差半径内夹回边缘搜索。
            if (
                r < -radius_cells or r >= height + radius_cells
                or c < -radius_cells or c >= width + radius_cells
            ):
                continue
            r = int(min(max(r, 0), height - 1))
            c = int(min(max(c, 0), width - 1))
        r0, r1 = max(0, r - radius_cells), min(height, r + radius_cells + 1)
        c0, c1 = max(0, c - radius_cells), min(width, c + radius_cells + 1)
        rr, cc = np.ogrid[r0:r1, c0:c1]
        disk = (rr - r) ** 2 + (cc - c) ** 2 <= radius_cells**2
        if np.any((occ[r0:r1, c0:c1] == 1) & disk):
            hits += 1
    return _fraction(hits, samples)


def _patrol_world_structure(gridmap):
    """Expected occupied surfaces of gazebo_mapping/.../patrol_world.world."""
    t = 0.16
    result = {}
    outer = {
        "south": ((0.0, -4.0), (0.0, -4.0)),
    }
    # Sample the complete wall rectangles by four side segments.
    outer_segments = {
        "south": [(-4.075, -4.0), (4.075, -4.0)],
        "north": [(-4.075, 4.0), (4.075, 4.0)],
        "west": [(-4.0, -4.075), (-4.0, 4.075)],
        "east": [(4.0, -4.075), (4.0, 4.075)],
    }
    result["arena_outer_walls"] = {
        name: _surface_hit_fraction(gridmap, *seg, t) for name, seg in outer_segments.items()
    }
    result["arena_inner_walls"] = {
        "divider_south": _surface_hit_fraction(gridmap, (-1.5, -3.925), (-1.5, 0.30), t),
        "divider_west": _surface_hit_fraction(gridmap, (-3.925, 2.5), (-0.80, 2.5), t),
    }
    pillar_sides = [
        ((0.90, -0.60), (1.70, -0.60)),
        ((1.70, -0.60), (1.70, 0.60)),
        ((1.70, 0.60), (0.90, 0.60)),
        ((0.90, 0.60), (0.90, -0.60)),
    ]
    result["central_pillar"] = {
        f"side_{i + 1}": _surface_hit_fraction(gridmap, *seg, t)
        for i, seg in enumerate(pillar_sides)
    }
    xs = gridmap.min_x + (np.arange(gridmap.grid_width) + 0.5) * gridmap.resolution
    ys = gridmap.min_y + (np.arange(gridmap.grid_height) + 0.5) * gridmap.resolution
    inside = (
        (xs[None, :] >= -3.925) & (xs[None, :] <= 3.925)
        & (ys[:, None] >= -3.925) & (ys[:, None] <= 3.925)
    )
    known = gridmap.occupancy_up != -1
    expected_coverage = _fraction(np.count_nonzero(inside & known), np.count_nonzero(inside))
    return result, expected_coverage


def _check_waypoints(gridmap, waypoint_path):
    raw = yaml.safe_load(Path(waypoint_path).read_text(encoding="utf-8")) or {}
    wps = raw.get("waypoints") or []
    loop = bool(raw.get("loop", True))
    report = {
        "path": str(Path(waypoint_path).expanduser().resolve()),
        "frame_id": raw.get("frame_id", "map"),
        "loop": loop,
        "count": len(wps),
        "points": [],
        "legs": [],
        "ok": True,
    }
    if len(wps) < 2:
        report["ok"] = False
        report["error"] = "waypoints少于2个"
        return report
    for item in wps:
        name = str(item.get("name", "?"))
        x, y = float(item["x"]), float(item["y"])
        status = gridmap.cell_status_at(x, y)
        free = bool(gridmap.is_free_world(x, y))
        ok = free and status == 0
        report["points"].append({"name": name, "x": x, "y": y, "raw_status": status,
                                 "inflated_free": free, "ok": ok})
        if not ok:
            report["ok"] = False
    legs = [(wps[i], wps[i + 1]) for i in range(len(wps) - 1)]
    if loop:
        legs.append((wps[-1], wps[0]))
    for a, b in legs:
        start = (float(a["x"]), float(a["y"]))
        goal = (float(b["x"]), float(b["y"]))
        leg = {"from": str(a.get("name", "?")), "to": str(b.get("name", "?"))}
        if not gridmap.is_free_world(*start) or not gridmap.is_free_world(*goal):
            leg.update({"ok": False, "reason": "endpoint_blocked"})
        else:
            path, expansions = Astar(start, goal, gridmap)
            if path is None:
                leg.update({"ok": False, "reason": "no_path", "astar_expansions": int(expansions)})
            else:
                leg.update({"ok": True, "points": int(len(path)), "astar_expansions": int(expansions),
                            "length_m": _route_length(path)})
        report["legs"].append(leg)
        if not leg["ok"]:
            report["ok"] = False
    report["total_planned_length_m"] = float(sum(x.get("length_m", 0.0) for x in report["legs"]))
    return report


def _status(ok, value, threshold, detail=None):
    out = {"ok": bool(ok), "value": value, "threshold": threshold}
    if detail:
        out["detail"] = detail
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="check_map: 自动检查保存的 pgm+yaml 与巡检点连通性")
    p.add_argument("--map", required=True, help="地图 yaml 路径")
    p.add_argument("--waypoints", default=None, help="可选巡检点 yaml；提供则检查点和 A* 连通性")
    p.add_argument("--profile", choices=("patrol_world", "generic"), default="patrol_world")
    p.add_argument("--robot-radius", type=float, default=DEFAULT_ROBOT_RADIUS)
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    p.add_argument("--json-out", default=None)
    p.add_argument("--min-known", type=float, default=0.35)
    p.add_argument("--min-free", type=float, default=0.20)
    p.add_argument("--max-noise", type=float, default=0.20)
    p.add_argument("--min-boundary-wall", type=float, default=0.85)
    p.add_argument("--min-coverage", type=float, default=0.90)
    p.add_argument("--min-outer-wall", type=float, default=0.80)
    p.add_argument("--min-inner-wall", type=float, default=0.65)
    p.add_argument("--min-pillar", type=float, default=0.65)
    args = p.parse_args(argv)
    map_yaml = Path(args.map).expanduser().resolve()
    try:
        info = load_map_info(map_yaml)
        occ = load_map(None, map_yaml)
        gridmap = to_gridmap(occ, info["resolution"], info["origin"],
                             robot_radius=args.robot_radius, margin=args.margin)
    except Exception as exc:
        print(f"[check_map] ERROR: 无法加载地图: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    shape = list(occ.shape)
    total = int(occ.size)
    counts = {name: int(np.sum(occ == code)) for name, code in
              (("occupied", 1), ("free", 0), ("unknown", -1))}
    ratios = {name + "_ratio": _fraction(counts[name], total) for name in counts}
    occupied_up = occ[::-1, :]
    wall_fraction, largest_free, free_components = _boundary_wall_fraction(
        occupied_up, info["resolution"], gap_tolerance_m=0.10
    )
    noise_ratio, occupied_total, occupied_components = _noise_ratio(occupied_up)
    checks = {
        "known_area": _status(1.0 - ratios["unknown_ratio"] >= args.min_known,
                              1.0 - ratios["unknown_ratio"], f">={args.min_known}"),
        "free_area": _status(ratios["free_ratio"] >= args.min_free, ratios["free_ratio"],
                             f">={args.min_free}"),
        "occupied_noise": _status(noise_ratio <= args.max_noise, noise_ratio,
                                  f"<={args.max_noise} (small components <8 px)"),
        "free_region_closed_by_walls": _status(wall_fraction >= args.min_boundary_wall,
                                                wall_fraction, f">={args.min_boundary_wall}"),
    }
    if ratios["occupied_ratio"] <= 0.0:
        checks["has_occupied_walls"] = _status(False, 0, ">0")
    report = {
        "ok": True,
        "status": "pass",
        "profile": args.profile,
        "map_yaml": str(map_yaml),
        "pgm_path": info["pgm"],
        "resolution": info["resolution"],
        "origin": info["origin"],
        "shape_hw": shape,
        "extent_m": [shape[1] * info["resolution"], shape[0] * info["resolution"]],
        "counts": counts,
        "ratios": ratios,
        "largest_free_component_cells": int(largest_free),
        "free_components": int(free_components),
        "occupied_cells_total": int(occupied_total),
        "occupied_components": int(occupied_components),
        "noise_pixels": int(round(noise_ratio * occupied_total)),
        "safe_inflation_radius_m": gridmap.inflation_radius,
        "free_cells_after_inflation": int(np.count_nonzero(gridmap.grid == 0)),
        "checks": checks,
    }
    if args.profile == "patrol_world":
        structure, expected_coverage = _patrol_world_structure(gridmap)
        outer_ok = all(v >= args.min_outer_wall for v in structure["arena_outer_walls"].values())
        inner_ok = all(v >= args.min_inner_wall for v in structure["arena_inner_walls"].values())
        pillar_ok = all(v >= args.min_pillar for v in structure["central_pillar"].values())
        checks["expected_arena_coverage"] = _status(
            expected_coverage >= args.min_coverage, expected_coverage, f">={args.min_coverage}"
        )
        checks["outer_wall_surfaces"] = _status(outer_ok, structure["arena_outer_walls"],
                                                f"each>={args.min_outer_wall}")
        checks["inner_wall_surfaces"] = _status(inner_ok, structure["arena_inner_walls"],
                                                f"each>={args.min_inner_wall}")
        checks["central_pillar_surfaces"] = _status(pillar_ok, structure["central_pillar"],
                                                     f"each>={args.min_pillar}")
        report["expected_arena_known_coverage"] = expected_coverage
        report["structure_hit_fractions"] = structure
    if args.waypoints:
        w = _check_waypoints(gridmap, args.waypoints)
        report["waypoints"] = w
        checks["waypoints_free_and_connected"] = _status(w["ok"], w.get("count", 0), "all free & A* reachable")
    else:
        report["waypoints"] = {"checked": False, "hint": "传入 --waypoints maps/my_waypoints.yaml 检查巡检语义"}
    report["ok"] = all(bool(v["ok"]) for v in checks.values())
    report["status"] = "pass" if report["ok"] else "fail"
    if args.json_out:
        out = Path(args.json_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[check_map] map={map_yaml.name} shape={shape[1]}x{shape[0]} res={info['resolution']} origin={info['origin']}")
    print(f"[check_map] occupied={counts['occupied']} free={counts['free']} unknown={counts['unknown']}  "
          f"noise_ratio={noise_ratio:.3f} boundary_wall={wall_fraction:.3f}")
    for name, c in checks.items():
        val = c["value"]
        vtxt = f"{val:.3f}" if isinstance(val, float) else str(val)
        print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {name}: {vtxt}  (need {c['threshold']})")
    if w := report.get("waypoints"):
        if w.get("checked") is False:
            print(f"  [SKIP] waypoints: {w.get('hint', '')}")
        else:
            for pt in w["points"]:
                print(f"  waypoint {pt['name']}: ({pt['x']:.3f},{pt['y']:.3f}) "
                      f"raw={pt['raw_status']} inflated_free={pt['inflated_free']} {'OK' if pt['ok'] else 'FAIL'}")
            for leg in w["legs"]:
                if leg["ok"]:
                    print(f"  A* leg {leg['from']}->{leg['to']}: OK len={leg['length_m']:.3f}m pts={leg['points']}")
                else:
                    print(f"  A* leg {leg['from']}->{leg['to']}: FAIL {leg.get('reason')}")
    print(f"[check_map] RESULT={report['status'].upper()}  passed={sum(1 for c in checks.values() if c['ok'])}/{len(checks)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
