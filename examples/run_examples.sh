#!/usr/bin/env bash
# Regenerates the detect-backend example overlays/traces (serial only).
set -euo pipefail
cd "$(dirname "$0")/.."
run() { n=$1; img=$2; cls=$3; shift 3
  echo -n "$n: "; uv run qtinspect.py examples/$img --classes "$cls" "$@" --out examples/${n}_out.png 2>&1 | grep -v -i -E "warn|redirect"; }
run street         street.jpg         person,car     --max-depth 3 --min-score 0.4
run road_cracks    road_cracks.jpg    crack,pothole  --max-depth 3 --min-depth 2 --min-score 0.4
run road_potholes  road_potholes.jpg  pothole,crack  --max-depth 3 --min-depth 2 --min-score 0.4
