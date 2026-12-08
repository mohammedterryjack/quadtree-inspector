#!/usr/bin/env bash
# serial vs parallel on one image: ./bench.sh IMAGE CLASSES [extra qtinspect args]
img=$1; cls=$2; shift 2
for cfg in "1 0" "4 1" "8 1"; do
  set -- $cfg "$@"; w=$1; t=$2; shift 2
  echo -n "workers=$w engine_threads=$t: "
  uv run qtinspect.py "$img" --classes "$cls" --workers "$w" --engine-threads "$t" --out /tmp/bench.png "$@" 2>&1 | grep -v Warning
done
