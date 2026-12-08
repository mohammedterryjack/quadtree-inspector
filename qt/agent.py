"""The inspection agent: one Cactus Mirage call per image crop -> PASS / FAIL / MORE_DETAIL.

Mirage (51M params, 2-bit, ~21 MB) is not a chat model: it has no free-text prompt.
Its two usable interfaces are `describe` (open-vocabulary objects + boxes + scores, vocabulary
biased by `keywords`) and `extract` (an enum "decision" scored over labels you supply).
Both are wrapped here behind the same `inspect()` and parsed strictly; anything unexpected raises.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Literal

os.environ.setdefault("CACTUS_TELEMETRY", "0")

Verdict = Literal["PASS", "FAIL", "MORE_DETAIL"]
VERDICTS = ("PASS", "FAIL", "MORE_DETAIL")
DEFAULT_PROMPT = "Is any of these present: {classes}?"


@dataclass(frozen=True)
class Result:
    verdict: Verdict
    cls: str | None
    reason: str
    latency_ms: float


class InspectionError(RuntimeError):
    pass


def _num(x, what):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise InspectionError(f"unparseable model output: {what}={x!r}")
    return float(x)


def _coverage(boxes) -> float:
    """Fraction of the crop covered by the union of boxes (0..1000 coords), on a 100x100 grid."""
    g = [[False] * 100 for _ in range(100)]
    for x0, y0, x1, y1 in boxes:
        for y in range(max(0, int(y0 / 10)), min(100, math.ceil(y1 / 10))):
            for x in range(max(0, int(x0 / 10)), min(100, math.ceil(x1 / 10))):
                g[y][x] = True
    return sum(map(sum, g)) / 1e4


class MirageAgent:
    """backend='detect': FAIL if a requested class is detected and fills the crop, PASS if none is
    detected, MORE_DETAIL if a class is detected but only covers part of the crop (needs localising).
    backend='decide': Mirage's enum decision over ["none", *classes]; low confidence or abstain
    -> MORE_DETAIL."""

    def __init__(self, backend: str = "detect", prompt: str = DEFAULT_PROMPT,
                 min_score: float = 0.3, fill: float = 0.5, confidence: float = 0.6):
        if backend not in ("detect", "decide"):
            raise ValueError(f"unknown backend {backend!r}")
        import cactus  # fails loudly if cactus-compute / weights are missing
        self.model = cactus.Mirage()
        self.backend, self.prompt = backend, prompt
        self.min_score, self.fill, self.confidence = min_score, fill, confidence

    def inspect(self, crop, classes: list[str], *, position: tuple[float, float] = (0.5, 0.5),
                depth: int = 0, force: bool = False) -> Result:
        """position/depth are accepted and recorded by the caller but NOT given to the model:
        Mirage has no text context channel, so they can't influence the decision."""
        t0 = time.perf_counter()
        fn = self._detect if self.backend == "detect" else self._decide
        verdict, cls, reason = fn(crop, classes, force)
        if verdict not in VERDICTS or (force and verdict == "MORE_DETAIL"):
            raise InspectionError(f"invalid verdict {verdict!r} (force={force})")
        return Result(verdict, cls, reason, (time.perf_counter() - t0) * 1000)

    def _detect(self, crop, classes, force):
        # conf is set low on purpose: only at low conf does `keywords` rename e.g. "man" -> "person".
        res = self.model.describe(crop, sections=["objects"], fields=["bbox", "score"],
                                  keywords=classes, conf=min(0.15, self.min_score), max_objects=30)
        if not isinstance(res, dict) or not isinstance(res.get("objects"), list):
            raise InspectionError(f"unparseable model output: {res!r:.200}")
        hits = []
        for o in res["objects"]:
            if not isinstance(o, dict) or not isinstance(o.get("name"), str):
                raise InspectionError(f"unparseable object: {o!r:.200}")
            bbox, score = o.get("bbox"), _num(o.get("score"), "score")
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise InspectionError(f"unparseable bbox: {bbox!r}")
            x0, y0, x1, y1 = (_num(v, "bbox") for v in bbox)  # 0..1000 relative coords
            name = o["name"].lower()
            cls = next((c for c in classes if c.lower() in name), None)
            if cls and score >= self.min_score:
                hits.append((cls, score, (x0, y0, x1, y1)))
        if not hits:
            return "PASS", None, "no requested class detected"
        cls, score, _ = max(hits, key=lambda h: h[1] * _coverage([h[2]]))
        cover = _coverage([h[2] for h in hits])
        why = f"{cls} detected (score {score:.2f}, ~{cover:.0%} of crop)"
        if cover >= self.fill or force:
            return "FAIL", cls, why
        return "MORE_DETAIL", cls, why + ", partial -> localise"

    def _decide(self, crop, classes, force):
        question = self.prompt.format(classes=", ".join(classes))
        labels = ["none", *classes]
        res = self.model.extract(crop, {question: {"enum": labels}})
        try:
            field = res["form"][question]
            probs = field["probabilities"]
            p = {k: _num(probs[k], k) for k in (*labels, "-")}
        except (KeyError, TypeError) as e:
            raise InspectionError(f"unparseable model output: {res!r:.300}") from e
        best = max(labels, key=p.get)
        why = f"{best} p={p[best]:.2f} (abstain {p['-']:.2f})"
        if not force and (field.get("value") is None or p[best] < self.confidence):
            return "MORE_DETAIL", None, "uncertain: " + why
        return ("PASS", None, why) if best == "none" else ("FAIL", best, why)
