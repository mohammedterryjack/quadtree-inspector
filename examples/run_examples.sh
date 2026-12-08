#!/usr/bin/env bash
# Regenerates the example overlays/traces. Each run: serial, then 4 workers x 1 engine thread.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { n=$1; img=$2; cls=$3; shift 3
  echo "## $n serial";            uv run qtinspect.py examples/$img --classes "$cls" "$@" --out examples/${n}_out.png 2>&1 | grep -v Warning
  echo "## $n parallel 4w/1t";    uv run qtinspect.py examples/$img --classes "$cls" "$@" --workers 4 --engine-threads 1 --out /tmp/${n}_par.png 2>&1 | grep -v Warning; }
run street         street.jpg         person,car     --max-depth 4 --min-score 0.4
run road_cracks    road_cracks.jpg    crack,pothole  --max-depth 4 --min-depth 2 --min-score 0.4
run road_potholes  road_potholes.jpg  pothole,crack  --max-depth 4 --min-depth 2 --min-score 0.4
