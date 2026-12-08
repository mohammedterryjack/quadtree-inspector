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
import base64
import io
import json
import urllib.request
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageOps

os.environ.setdefault("CACTUS_TELEMETRY", "0")

Verdict = Literal["PASS", "FAIL", "MORE_DETAIL", "UNDECIDED"]
VERDICTS = ("PASS", "FAIL", "MORE_DETAIL")   # what a model may answer; the tree turns MORE_DETAIL at the
                                             # depth/size limit into UNDECIDED (never forced to PASS/FAIL)
DEFAULT_PROMPT = "Is any of these present: {classes}?"


@dataclass(frozen=True)
class Result:
    verdict: Verdict
    cls: str | None
    reason: str
    latency_ms: float
    extra: dict | None = None   # backend-specific detail for the trace (e.g. A/B/C probabilities)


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
                depth: int = 0, annotations=None) -> Result:
        """position/depth are accepted and recorded by the caller but NOT given to the model:
        Mirage has no text context channel, so they can't influence the decision."""
        t0 = time.perf_counter()
        fn = self._detect if self.backend == "detect" else self._decide
        verdict, cls, reason = fn(crop, classes)
        if verdict not in VERDICTS:
            raise InspectionError(f"invalid verdict {verdict!r}")
        return Result(verdict, cls, reason, (time.perf_counter() - t0) * 1000)

    def _detect(self, crop, classes):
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
        if cover >= self.fill:
            return "FAIL", cls, why
        return "MORE_DETAIL", cls, why + ", partial -> localise"

    def _decide(self, crop, classes):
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
        if field.get("value") is None or p[best] < self.confidence:
            return "MORE_DETAIL", None, "uncertain: " + why
        return ("PASS", None, why) if best == "none" else ("FAIL", best, why)


def _box_area(b) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _box_inter(a, b) -> float:
    return max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0]))) * \
        max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))


def _box_iou(a, b) -> float:
    inter = _box_inter(a, b)
    return inter / max(1e-9, _box_area(a) + _box_area(b) - inter)


def _clip_box(b, crop_box):
    return [max(float(b[0]), crop_box[0]), max(float(b[1]), crop_box[1]),
            min(float(b[2]), crop_box[2]), min(float(b[3]), crop_box[3])]


class Sam3Agent:
    """Annotation-vs-detector judge using the already-running local SAM3 sidecar.

    It runs SAM3 once per full image, clips those detections into each quad-tree crop, then compares
    detector boxes with supplied annotation boxes. Unmatched detector boxes mean a missing annotation;
    unmatched annotation boxes mean a false, shifted, or too-tight annotation. Borderline disagreements
    ask for MORE_DETAIL before the hard tree limit turns them into UNDECIDED.
    """

    _CACHE: dict[str, tuple[int, int, list[list[float]]]] = {}

    def __init__(self, server_url: str = "http://127.0.0.1:8113", min_visible: float = 0.2,
                 iou_ok: float = 0.25, ann_cover_ok: float = 0.55, det_cover_ok: float = 0.50,
                 pass_score: float = 0.45, fail_score: float = 0.55, uncertain_depth: int = 3,
                 image_path: str | None = None):
        self.server_url = server_url.rstrip("/")
        self.min_visible = min_visible
        self.iou_ok = iou_ok
        self.ann_cover_ok = ann_cover_ok
        self.det_cover_ok = det_cover_ok
        self.pass_score = pass_score
        self.fail_score = fail_score
        self.uncertain_depth = uncertain_depth
        self.image_path: str | None = None
        self.image_size: tuple[int, int] | None = None
        self.detections: list[list[float]] = []
        if image_path is not None:
            self.set_image(image_path)

    def set_image(self, image_path: str) -> None:
        if self.image_path == image_path:
            return
        if image_path in self._CACHE:
            w, h, boxes = self._CACHE[image_path]
            self.image_path, self.image_size, self.detections = image_path, (w, h), boxes
            return
        t0 = time.perf_counter()
        with Image.open(image_path) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        body = json.dumps({
            "meta": {"objects": ["person"]},
            "frames": [{"frame_id": 0, "data": base64.b64encode(buf.getvalue()).decode("ascii")}],
        }).encode("utf-8")
        req = urllib.request.Request(f"{self.server_url}/predict", data=body,
                                     headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read())
        if not res.get("success"):
            raise InspectionError(f"SAM3 predict failed: {res.get('error')!r}")
        frames = res.get("predictions", {}).get("frames")
        if not isinstance(frames, list) or not frames:
            raise InspectionError(f"SAM3 returned no frame predictions: {res!r}")
        boxes = []
        for b in frames[0].get("boxes", []):
            boxes.append([float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]), float(b["conf"])])
        self._CACHE[image_path] = (*im.size, boxes)
        self.image_path, self.image_size, self.detections = image_path, im.size, boxes
        self.detect_latency_ms = (time.perf_counter() - t0) * 1000

    def _quality(self, a, d) -> tuple[float, dict]:
        inter = _box_inter(a, d)
        ann_cov = inter / max(1e-9, _box_area(a))
        det_cov = inter / max(1e-9, _box_area(d))
        iou = _box_iou(a, d)
        ok = iou >= self.iou_ok or (ann_cov >= self.ann_cover_ok and det_cov >= self.det_cover_ok)
        quality = 1.0 if ok else max(iou / self.iou_ok, min(ann_cov / self.ann_cover_ok, det_cov / self.det_cover_ok))
        return min(1.0, quality), {"iou": round(iou, 3), "ann_cover": round(ann_cov, 3), "det_cover": round(det_cov, 3)}

    def inspect(self, crop, classes, *, position=(0.5, 0.5), depth=0, annotations=None, origin=(0, 0)) -> Result:
        if annotations is None:
            raise InspectionError("sam3 backend needs annotations")
        if len(classes) != 1 or classes[0].lower() != "person":
            raise InspectionError(f"sam3 backend currently judges one class, person; got {classes}")
        if self.image_path is None:
            raise InspectionError("sam3 backend was not initialised with an image path")
        t0 = time.perf_counter()
        ox, oy = origin
        w, h = crop.size
        crop_box = [float(ox), float(oy), float(ox + w), float(oy + h)]
        anns = []
        for a in annotations:
            c = _clip_box(a, crop_box)
            if _box_area(c) >= self.min_visible * max(1e-9, _box_area(a)):
                anns.append(c)
        dets = []
        for d in self.detections:
            c = _clip_box(d, crop_box)
            if _box_area(c) >= self.min_visible * max(1e-9, _box_area(d)):
                dets.append([*c, d[4]])

        issues = []
        worst_score = 0.0
        for i, a in enumerate(anns, 1):
            best = max(((*self._quality(a, d), d[4]) for d in dets), key=lambda x: x[0]) if dets else (0.0, {}, None)
            score = 1.0 - best[0]
            worst_score = max(worst_score, score)
            if score >= self.pass_score:
                issues.append({"type": "bad_annotation", "annotation": i, "score": round(score, 3),
                               "best": best[1], "det_conf": None if best[2] is None else round(best[2], 3)})
        for i, d in enumerate(dets, 1):
            best = max((self._quality(a, d) for a in anns), key=lambda x: x[0]) if anns else (0.0, {})
            score = 1.0 - best[0]
            worst_score = max(worst_score, score)
            if score >= self.pass_score:
                issues.append({"type": "missing_annotation", "detection": i, "score": round(score, 3),
                               "det_conf": round(d[4], 3), "best": best[1]})

        reason = f"SAM3 compare: {len(anns)} annotations vs {len(dets)} detections, error_score {worst_score:.2f}"
        extra = {"error_score": round(worst_score, 4), "annotations_in_crop": len(anns),
                 "detections_in_crop": len(dets), "issues": issues[:8], "image_detections": len(self.detections)}
        latency = (time.perf_counter() - t0) * 1000
        if worst_score >= self.fail_score:
            return Result("FAIL", classes[0], reason, latency, extra)
        if worst_score >= self.pass_score and depth < self.uncertain_depth:
            return Result("MORE_DETAIL", classes[0], "borderline " + reason, latency, extra)
        return Result("PASS", None, reason, latency, extra)


class JevAgent:
    """Annotation judge (see qt/judge.py): A correct -> PASS, B clearly incorrect -> FAIL,
    C need more detail -> MORE_DETAIL. Sees the crop with its annotations drawn on + a text listing."""

    LETTER = {"A": "PASS", "B": "FAIL", "C": "MORE_DETAIL"}

    def __init__(self, prompt: str | None = None, min_visible: float = 0.2, model: str | None = None):
        from .judge import DEFAULT_JEV_PROMPT, MODELS, QwenJudge
        name, rev = MODELS[model or "4bit"]
        self.judge = QwenJudge(prompt or DEFAULT_JEV_PROMPT, model=name, revision=rev)
        self.min_visible = min_visible

    def inspect(self, crop, classes, *, position=(0.5, 0.5), depth=0, annotations=None, origin=(0, 0)) -> Result:
        if annotations is None:
            raise InspectionError("jev backend needs annotations")
        if len(classes) != 1:
            raise InspectionError(f"jev backend judges one class at a time, got {classes}")
        ox, oy = origin
        w, h = crop.size
        boxes = []
        for a in annotations:   # clip to the crop; drop slivers (< min_visible of the box inside)
            x0, y0, x1, y1 = a
            cx0, cy0, cx1, cy1 = max(x0, ox), max(y0, oy), min(x1, ox + w), min(y1, oy + h)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            if (cx1 - cx0) * (cy1 - cy0) < self.min_visible * max(1e-6, (x1 - x0) * (y1 - y0)):
                continue
            boxes.append([cx0 - ox, cy0 - oy, cx1 - ox, cy1 - oy])
        horiz = "left" if position[0] < 0.34 else "right" if position[0] > 0.66 else "centre"
        vert = "top" if position[1] < 0.34 else "bottom" if position[1] > 0.66 else "middle"
        where = "whole image" if depth == 0 else f"{vert}-{horiz}"
        r = self.judge.judge(crop, boxes, classes[0], where=where, depth=depth)
        p = r["probs"]
        return Result(self.LETTER[r["choice"]], classes[0] if r["choice"] == "B" else None,
                      f"{r['choice']} (A {p['A']:.2f} B {p['B']:.2f} C {p['C']:.2f}), {len(boxes)} boxes in crop",
                      r["latency_ms"], {"choice": r["choice"], "probs": p, "abc_mass": r["abc_mass"],
                                        "boxes_in_crop": len(boxes)})
