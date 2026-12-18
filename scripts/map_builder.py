#!/usr/bin/env python3
"""Convert a ROS map (pgm + yaml) to a MuJoCo scene and planning raster.

Examples
--------
    python scripts/map_builder.py
    python scripts/map_builder.py --map maps/my_map.yaml \
        --out maps/generated/my_scene.xml --grid-out maps/generated/my_grid.npz

Image convention (ROS map_server): black=occupied, white=free, gray=unknown.
The returned occupancy array has image order, shape (H, W):
    1 occupied, 0 free, -1 unknown.
The world transform is ``y = origin_y + (H - 1 - row) * resolution`` and
``x = origin_x + col * resolution``; the planning grid flips the image once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.gridmap_2d import GridMap2D  # noqa: E402

TEMPLATE_PATH = ROOT / "env" / "assets" / "limo" / "scene_template.xml"
MAP_PLACEHOLDER = "<!-- MAP_OBSTACLES -->"

# Defaults from the course LIMO footprint; the inflation is only a planning
# clearance, not a claim about the physical collision shape.
# Circumscribed footprint of the 0.13 x 0.12 m base plus four wheels at
# x=+-0.145 m / y=+-0.0925 m is sqrt(0.145^2 + 0.0925^2) ~= 0.172 m.
# A small extra margin gives a conservative planning disc (0.18 + 0.04 m).
DEFAULT_ROBOT_RADIUS = 0.18
DEFAULT_MARGIN = 0.04
DEFAULT_WALL_HEIGHT = 0.80
DEFAULT_WALL_THICKNESS = 0.10
DEFAULT_MAX_GEOMS = 2000


def load_map_info(yaml_path):
    """Read ROS ``map_server`` metadata and resolve the image path."""
    yaml_path = Path(yaml_path).expanduser().resolve()
    with yaml_path.open("r", encoding="utf-8") as f:
        meta = yaml.safe_load(f) or {}
    if not isinstance(meta, dict):
        raise ValueError(f"[map] {yaml_path} is not a YAML mapping.")
    image_name = meta.get("image", yaml_path.with_suffix(".pgm").name)
    image_path = Path(image_name)
    if not image_path.is_absolute():
        image_path = (yaml_path.parent / image_path).resolve()
    origin = meta.get("origin", [0.0, 0.0, 0.0])
    if len(origin) != 3:
        raise ValueError("[map] origin must be [x, y, yaw].")
    resolution = float(meta["resolution"])
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("[map] resolution must be a positive number.")
    info = {
        "yaml": str(yaml_path),
        "pgm": str(image_path),
        "resolution": resolution,
        "origin": [float(v) for v in origin],
        "negate": int(meta.get("negate", 0)),
        "occupied_thresh": float(meta.get("occupied_thresh", 0.65)),
        "free_thresh": float(meta.get("free_thresh", 0.196)),
        "mode": str(meta.get("mode", "trinary")).lower(),
    }
    if info["negate"] not in (0, 1):
        raise ValueError("[map] negate must be 0 or 1.")
    if not 0.0 <= info["free_thresh"] <= info["occupied_thresh"] <= 1.0:
        raise ValueError("[map] require 0 <= free_thresh <= occupied_thresh <= 1.")
    return info


def load_map(pgm_path=None, yaml_path=None):
    """Load a PGM occupancy image through its map yaml.

    Returns
    -------
    ndarray, shape (H, W), dtype int8
        ``1`` occupied, ``0`` free, ``-1`` unknown.
    """
    if yaml_path is None:
        if pgm_path is None:
            raise ValueError("Provide yaml_path (and optionally pgm_path).")
        yaml_path = pgm_path
    info = load_map_info(yaml_path)
    image_path = Path(info["pgm"])
    if pgm_path is not None:
        supplied = Path(pgm_path).expanduser().resolve()
        # Accept either an explicit image file or the yaml's default image.
        if supplied.is_file():
            image_path = supplied
        elif supplied != Path(info["yaml"]):
            raise FileNotFoundError(f"[map] PGM not found: {supplied}")
    if not image_path.is_file():
        raise FileNotFoundError(f"[map] image listed in yaml not found: {image_path}")

    from PIL import Image

    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"[map] expected a 2-D grayscale PGM, got shape {arr.shape}.")

    probability = arr / 255.0 if info["negate"] == 1 else (255.0 - arr) / 255.0
    occupancy = np.full(arr.shape, -1, dtype=np.int8)
    occupancy[probability > info["occupied_thresh"]] = 1
    occupancy[probability < info["free_thresh"]] = 0
    return occupancy


def to_gridmap(
    occupancy,
    resolution,
    origin=(0.0, 0.0, 0.0),
    robot_radius=DEFAULT_ROBOT_RADIUS,
    margin=DEFAULT_MARGIN,
):
    """Build the inflated planning grid used by A* from raw occupancy."""
    return GridMap2D(occupancy, resolution, origin, robot_radius=robot_radius, margin=margin)


def merge_occupied_rectangles(occupancy):
    """Greedy maximal-rectangle cover of occupied cells.

    Returns rectangles as inclusive ``(row0, row1, col0, col1)`` indices in
    the internal bottom-up orientation.  Unknown cells are not turned into
    collisions; the planning grid treats them conservatively as blocked.
    """
    occ = np.asarray(occupancy)
    remaining = (occ[::-1, :] == 1).copy()
    height, width = remaining.shape
    rectangles = []
    for row in range(height):
        col = 0
        while col < width:
            if not remaining[row, col]:
                col += 1
                continue
            c1 = col
            while c1 + 1 < width and remaining[row, c1 + 1]:
                c1 += 1
            r1 = row
            while r1 + 1 < height and np.all(remaining[r1 + 1, col : c1 + 1]):
                r1 += 1
            remaining[row : r1 + 1, col : c1 + 1] = False
            rectangles.append((row, r1, col, c1))
            col = c1 + 1
    return rectangles


def _fmt(values):
    return " ".join(f"{float(v):.6f}" for v in values)


def build_scene(
    occupancy,
    resolution,
    origin=(0.0, 0.0, 0.0),
    out_xml="scene.xml",
    *,
    wall_height=DEFAULT_WALL_HEIGHT,
    wall_thickness=DEFAULT_WALL_THICKNESS,
    boundary=True,
    max_geoms=DEFAULT_MAX_GEOMS,
    template_path=TEMPLATE_PATH,
):
    """Generate a self-contained MuJoCo scene with named ``ob_*`` boxes.

    The scene includes the LIMO robot, ground/light and all merged occupied
    cells.  Four boundary boxes (also named ``ob_*``) seal the map edges.
    """
    occ = np.asarray(occupancy)
    if occ.ndim != 2:
        raise ValueError("[map_builder] occupancy must be (H, W).")
    resolution = float(resolution)
    origin = np.asarray(origin, dtype=float).reshape(-1)
    if origin.size == 2:
        origin = np.concatenate([origin, [0.0]])
    if origin.size != 3 or not np.all(np.isfinite(origin)):
        raise ValueError("[map_builder] origin must be finite [x, y, yaw].")
    yaw = (origin[2] + np.pi) % (2 * np.pi) - np.pi
    if abs(yaw) > 1e-9:
        raise ValueError("[map_builder] only yaw=0 map origins are supported.")
    if wall_height <= 0 or wall_thickness <= 0:
        raise ValueError("[map_builder] wall dimensions must be positive.")

    height, width = occ.shape
    extent_x, extent_y = width * resolution, height * resolution
    rectangles = merge_occupied_rectangles(occ)
    boundary_count = 4 if boundary else 0
    geom_count = len(rectangles) + boundary_count
    if extent_x > 50.0 or extent_y > 50.0 or geom_count > int(max_geoms):
        raise ValueError(
            "[map_builder] map too large for a full collision mesh: "
            f"{extent_x:.1f}x{extent_y:.1f} m, {len(rectangles)} merged rectangles + "
            f"{boundary_count} boundary boxes, limit {max_geoms}. "
            "Use a smaller/north-up SLAM map or raise max_geoms explicitly."
        )

    half_z = wall_height / 2.0
    min_x, min_y = float(origin[0]), float(origin[1])
    lines = []
    for idx, (r0, r1, c0, c1) in enumerate(rectangles):
        width_m = (c1 - c0 + 1) * resolution
        height_m = (r1 - r0 + 1) * resolution
        cx = min_x + (c0 + c1 + 1) * resolution / 2.0
        cy = min_y + (r0 + r1 + 1) * resolution / 2.0
        hx = max(width_m / 2.0, wall_thickness / 2.0)
        hy = max(height_m / 2.0, wall_thickness / 2.0)
        lines.append(
            f'    <geom name="ob_{idx:05d}" type="box" pos="{_fmt((cx, cy, half_z))}" '
            f'size="{_fmt((hx, hy, half_z))}" rgba="0.18 0.52 0.72 1" '
            'friction="0.9 0.005 0.0001"/>'
        )

    if boundary:
        max_x, max_y = min_x + extent_x, min_y + extent_y
        half_t = wall_thickness / 2.0
        boundary_specs = [
            ("south", (min_x + extent_x / 2.0, min_y - half_t, half_z),
             (extent_x / 2.0 + wall_thickness, half_t, half_z)),
            ("north", (min_x + extent_x / 2.0, max_y + half_t, half_z),
             (extent_x / 2.0 + wall_thickness, half_t, half_z)),
            ("west", (min_x - half_t, min_y + extent_y / 2.0, half_z),
             (half_t, extent_y / 2.0 + wall_thickness, half_z)),
            ("east", (max_x + half_t, min_y + extent_y / 2.0, half_z),
             (half_t, extent_y / 2.0 + wall_thickness, half_z)),
        ]
        for name, pos, size in boundary_specs:
            lines.append(
                f'    <geom name="ob_boundary_{name}" type="box" pos="{_fmt(pos)}" '
                f'size="{_fmt(size)}" rgba="0.90 0.48 0.16 1" '
                'friction="0.9 0.005 0.0001"/>'
            )

    template = Path(template_path).read_text(encoding="utf-8")
    if template.count(MAP_PLACEHOLDER) != 1:
        raise ValueError(f"[map_builder] template {template_path} must contain one {MAP_PLACEHOLDER}.")
    scene_text = template.replace(MAP_PLACEHOLDER, "\n".join(lines))
    out_path = Path(out_xml).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(scene_text, encoding="utf-8")
    return {
        "scene": str(out_path),
        "rectangles": len(rectangles),
        "boundary_geoms": boundary_count,
        "obstacle_geoms": len(lines),
        "extent_m": [extent_x, extent_y],
        "wall_height": wall_height,
        "wall_thickness": wall_thickness,
        "origin": [float(v) for v in origin],
        "resolution": resolution,
    }


def _save_grid(gridmap, grid_out):
    path = Path(grid_out).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    snap = gridmap.snapshot()
    if path.suffix.lower() == ".npz":
        np.savez_compressed(path, **snap)
    else:
        np.save(path, snap["grid"])
    return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="ROS pgm+yaml -> MuJoCo scene + inflated planning raster")
    parser.add_argument("--map", "--yaml", dest="yaml", default=str(ROOT / "maps" / "demo_map.yaml"),
                        help="map yaml (default: maps/demo_map.yaml)")
    parser.add_argument("--pgm", default=None, help="optional explicit PGM path")
    parser.add_argument("--out", default=None, help="output MuJoCo scene XML")
    parser.add_argument("--grid-out", default=None, help="output planning raster (.npz or .npy)")
    parser.add_argument("--robot-radius", type=float, default=DEFAULT_ROBOT_RADIUS)
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--wall-height", type=float, default=DEFAULT_WALL_HEIGHT)
    parser.add_argument("--no-boundary-walls", action="store_true")
    parser.add_argument("--max-geoms", type=int, default=DEFAULT_MAX_GEOMS)
    args = parser.parse_args(argv)

    info = load_map_info(args.yaml)
    occ = load_map(args.pgm, args.yaml)
    stem = Path(args.yaml).stem
    generated = ROOT / "maps" / "generated"
    out_xml = args.out or str(generated / f"{stem}_scene.xml")
    grid_out = args.grid_out or str(generated / f"{stem}_grid.npz")

    scene = build_scene(
        occ, info["resolution"], info["origin"], out_xml,
        wall_height=args.wall_height, boundary=not args.no_boundary_walls,
        max_geoms=args.max_geoms,
    )
    gridmap = to_gridmap(
        occ, info["resolution"], info["origin"],
        robot_radius=args.robot_radius, margin=args.margin,
    )
    saved_grid = _save_grid(gridmap, grid_out)
    stats = {
        "source": info,
        "shape_hw": list(occ.shape),
        "occupied_cells": int(np.sum(occ == 1)),
        "free_cells": int(np.sum(occ == 0)),
        "unknown_cells": int(np.sum(occ == -1)),
        "inflation_radius_m": gridmap.inflation_radius,
        "blocked_after_inflation": int(np.sum(gridmap.grid != 0)),
        "scene": scene,
        "grid_file": saved_grid,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
