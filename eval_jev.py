"""Run an annotation-judge backend over data/variants/* and score agreement with gt.json.

One process, one model load, serial (MLX memory-capped; see qt/judge.py).
  uv run eval_jev.py --max-depth 3 --min-depth 1 --out-dir runs/jev [--only widerperson_000810]
Leaf truth: a leaf is "broken" if it overlaps a ground-truth broken region by >= 10% of the smaller
of the two areas, else "clean". Reported per variant: PASS/FAIL/UNDECIDED leaf counts,
broken-area marked FAIL, clean-area marked PASS, undecided area, and break recall
(share of GT broken regions whose overlapping leaves include a FAIL).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from qt import tree
from qt.render import render
from qt.tree import load_image, run_tree

V = Path("data/variants")


def inter(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def touches(leaf, region):
    return inter(leaf, region) >= 0.10 * max(1.0, min(area(leaf), area(region)))


def _auc(labels, scores):
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return None
    wins = ties = 0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                ties += 1
    return round((wins + 0.5 * ties) / (len(pos) * len(neg)), 3)


def _node_error_score(n):
    extra = n.extra or {}
    if "error_score" in extra:
        return float(extra["error_score"])
    if "probs" in extra:
        p = extra["probs"]
        return float(p.get("B", 0.0))
    return 1.0 if n.verdict == "FAIL" else 0.0


def score(nodes, regions):
    leaves = [n for n in nodes if n.verdict in ("PASS", "FAIL", "UNDECIDED")]
    tot = Counter(); fail_b = pass_c = und = 0.0
    labels = []; scores = []
    for n in leaves:
        broken = any(touches(n.bbox, r["bbox"]) for r in regions)
        labels.append(broken); scores.append(_node_error_score(n))
        a = area(n.bbox)
        tot["broken" if broken else "clean"] += a
        fail_b += a if broken and n.verdict == "FAIL" else 0
        pass_c += a if not broken and n.verdict == "PASS" else 0
        und += a if n.verdict == "UNDECIDED" else 0
    recall = [any(n.verdict == "FAIL" and touches(n.bbox, r["bbox"]) for n in leaves) for r in regions]
    pct = lambda x, t: round(100 * x / t, 1) if t else None
    return dict(broken_area_FAIL_pct=pct(fail_b, tot["broken"]), clean_area_PASS_pct=pct(pass_c, tot["clean"]),
                undecided_area_pct=pct(und, tot["broken"] + tot["clean"]),
                break_recall=f"{sum(recall)}/{len(recall)}" if regions else None,
                auc=_auc(labels, scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--min-depth", type=int, default=1)
    ap.add_argument("--min-size", type=int, default=64)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--backend", choices=["jev", "sam3"], default="jev")
    ap.add_argument("--only", default=None)
    ap.add_argument("--out-dir", default="runs/jev")
    a = ap.parse_args()
    gt = json.loads((V / "gt.json").read_text())
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in sorted(gt):
        if a.only and not name.startswith(a.only):
            continue
        doc = json.loads((V / f"{name}.json").read_text())
        img = str((V / doc["image"]).resolve())
        anns = [x["bbox"] for x in doc["annotations"]]
        agent = tree._ctx.get("agent")
        agent_kw = dict(backend=a.backend)
        if a.backend == "jev":
            agent_kw["prompt"] = a.prompt
        nodes, size, wall = run_tree(img, doc["classes"], agent_kw,
                                     max_depth=a.max_depth, min_size=a.min_size, min_depth=a.min_depth,
                                     annotations=anns, reuse_agent=agent)
        render(load_image(img), nodes, str(out / f"{name}.png"), anns)
        c = Counter(n.verdict for n in nodes)
        row = dict(variant=name, nodes=len(nodes), depth=max(n.depth for n in nodes),
                   PASS=c["PASS"], FAIL=c["FAIL"], MORE=c["MORE_DETAIL"], UNDECIDED=c["UNDECIDED"],
                   wall_s=round(wall, 1), **score(nodes, gt[name]))
        rows.append(row); print(json.dumps(row), flush=True)
        (out / f"{name}.json").write_text(json.dumps(dict(row=row, gt=gt[name], nodes=[n.trace() for n in nodes]), indent=1))
    aucs = [r["auc"] for r in rows if r["auc"] is not None]
    (out / "summary.json").write_text(json.dumps(dict(args=vars(a), rows=rows,
                                                       mean_auc=round(sum(aucs) / len(aucs), 3) if aucs else None), indent=1))


if __name__ == "__main__":
    main()
