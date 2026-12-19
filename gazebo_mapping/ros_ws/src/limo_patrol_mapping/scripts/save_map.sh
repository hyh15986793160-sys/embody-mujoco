#!/usr/bin/env bash
# Save the live /map produced by slam_toolbox and verify both output files.
#
# Usage while mapping is still running:
#   bash save_map.sh [OUTPUT_PREFIX]
# Default OUTPUT_PREFIX: <embody-mujoco>/maps/my_map
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_WS="$(cd "$SCRIPT_DIR/../../.." && pwd)"
REPO_ROOT="$(cd "$ROS_WS/../.." && pwd)"

OUT="${1:-$REPO_ROOT/maps/my_map}"
if [[ "$OUT" != /* ]]; then
  OUT="$PWD/$OUT"
fi
OUT="${OUT%.pgm}"
OUT="${OUT%.yaml}"
OUT_DIR="$(dirname "$OUT")"
OUT_BASE="$(basename "$OUT")"
YAML="${OUT}.yaml"
PGM="${OUT}.pgm"

mkdir -p "$OUT_DIR"

# ROS 2 Humble uses the system Python 3.10; do not activate the project venv.
unset VIRTUAL_ENV PYTHONHOME CONDA_PREFIX
export PATH="/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/humble/setup.bash
if [[ -f "$ROS_WS/install/setup.bash" ]]; then
  # shellcheck disable=SC1090
  source "$ROS_WS/install/setup.bash"
fi

if ! command -v ros2 >/dev/null 2>&1; then
  echo "[save_map] ERROR: ros2 not found after sourcing /opt/ros/humble/setup.bash" >&2
  exit 2
fi

echo "[save_map] saving /map -> ${OUT}.{pgm,yaml}"
echo "[save_map] keep the mapping launch running until this command exits."

# 10 s allows map_saver_cli to receive the live /map message from slam_toolbox.
if ! timeout 35 ros2 run nav2_map_server map_saver_cli \
  -f "$OUT" \
  --ros-args -p save_map_timeout:=10000.0 -p free_thresh_default:=0.25 -p occupied_thresh_default:=0.65; then
  echo "[save_map] ERROR: map_saver_cli failed. Is mapping running and /map being published?" >&2
  exit 1
fi

if [[ ! -s "$YAML" || ! -s "$PGM" ]]; then
  echo "[save_map] ERROR: expected non-empty $YAML and $PGM" >&2
  ls -l "$YAML" "$PGM" 2>/dev/null >&2 || true
  exit 1
fi

# Keep the pair portable: yaml.image is always the PGM basename.
python3 - "$YAML" "${OUT_BASE}.pgm" <<'PY'
import re
import sys
from pathlib import Path

yaml_path = Path(sys.argv[1])
image_name = sys.argv[2]
text = yaml_path.read_text(encoding="utf-8")
new_text, count = re.subn(r"(?m)^image\s*:.*$", f"image: {image_name}", text)
if count == 0:
    new_text = f"image: {image_name}\n" + text
yaml_path.write_text(new_text, encoding="utf-8")
print(f"[save_map] normalized {yaml_path.name}: image -> {image_name}")
PY

echo "[save_map] OK"
ls -lh "$PGM" "$YAML"
sed -n '1,12p' "$YAML"
