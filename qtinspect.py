"""Quad-tree inspection CLI.  uv run qtinspect.py IMAGE --classes "crack,pothole" --out out.png"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from qt.agent import DEFAULT_PROMPT
from qt.judge import DEFAULT_JEV_PROMPT
from qt.render import render
from qt.tree import load_image, run_tree


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("--classes", required=True, help="comma-separated, e.g. crack,scratch,dent")
    ap.add_argument("--backend", choices=["detect", "decide", "jev", "sam3"], default="detect")
    ap.add_argument("--prompt", default=None, help="decide: {classes}; jev: {cls} {where} {depth} {listing}")
    ap.add_argument("--annotations", default=None, help="jev/sam3: JSON with annotations[].bbox (x0,y0,x1,y1 px)")
    ap.add_argument("--out", default="out.png")
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--min-size", type=int, default=64)
    ap.add_argument("--min-depth", type=int, default=0, help="always split regions above this depth, whatever the verdict")
    ap.add_argument("--workers", type=int, default=1, help="1 = serial (default; see README)")
    ap.add_argument("--engine-threads", type=int, default=None,
                    help="threads per Mirage engine; with --workers N try 1 (default: engine auto)")
    ap.add_argument("--executor", choices=["process", "thread"], default="process")
    ap.add_argument("--min-score", type=float, default=0.3, help="detect: min object score")
    ap.add_argument("--fill", type=float, default=0.5, help="detect: crop coverage that counts as FAIL")
    ap.add_argument("--confidence", type=float, default=0.6, help="decide: min top-label probability")
    a = ap.parse_args()
    if a.prompt is not None and a.backend == "detect":
        ap.error("--prompt does not apply to --backend detect (Mirage detection has no text prompt)")
    if a.prompt is not None and a.backend == "sam3":
        ap.error("--prompt does not apply to --backend sam3 (detector matching has no text prompt)")
    if (a.backend in ("jev", "sam3")) != (a.annotations is not None):
        ap.error("--annotations is required for --backend jev/sam3 and only used by them")
    classes = [c.strip() for c in a.classes.split(",") if c.strip()]
    if not classes:
        ap.error("--classes is empty")
    annotations = None
    if a.backend in ("jev", "sam3"):
        doc = json.loads(Path(a.annotations).read_text())
        annotations = [[float(v) for v in x["bbox"]] for x in doc["annotations"]]
        kw: dict[str, object] = dict(backend=a.backend)
        if a.backend == "jev":
            kw["prompt"] = a.prompt
    else:
        kw = dict(backend=a.backend, min_score=a.min_score, fill=a.fill, confidence=a.confidence)
        if a.prompt is not None:
            kw["prompt"] = a.prompt

    nodes, size, wall = run_tree(a.image, classes, kw, max_depth=a.max_depth, min_size=a.min_size, min_depth=a.min_depth,
                                 workers=a.workers, engine_threads=a.engine_threads, executor=a.executor,
                                 annotations=annotations)
    render(load_image(a.image), nodes, a.out, annotations)
    counts = Counter(n.verdict for n in nodes)
    leaves = Counter(n.verdict for n in nodes if n.verdict != "MORE_DETAIL")
    trace = dict(image=a.image, size=size, classes=classes, backend=a.backend, wall_s=round(wall, 3),
                 workers=a.workers, engine_threads=a.engine_threads, executor=a.executor, max_depth=a.max_depth, min_size=a.min_size, min_depth=a.min_depth,
                 prompt=kw.get("prompt") or (DEFAULT_PROMPT if a.backend == "decide" else DEFAULT_JEV_PROMPT if a.backend == "jev" else None),
                 annotations_file=a.annotations,
                 nodes_total=len(nodes), max_depth_reached=max(n.depth for n in nodes),
                 verdict_counts=dict(counts), leaf_counts=dict(leaves),
                 nodes=[n.trace() for n in nodes])
    Path(a.out).with_suffix(".json").write_text(json.dumps(trace, indent=1))
    print(f"{len(nodes)} nodes, depth {trace['max_depth_reached']}, "
          f"PASS {counts['PASS']} FAIL {counts['FAIL']} MORE_DETAIL {counts['MORE_DETAIL']} "
          f"UNDECIDED {counts['UNDECIDED']}, "
          f"{wall:.2f}s ({a.workers} {a.executor if a.workers > 1 else 'serial'}) -> {a.out}")


if __name__ == "__main__":
    main()
