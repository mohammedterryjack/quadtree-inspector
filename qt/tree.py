"""Quad-tree recursion, level by level, optionally in parallel (one Mirage per worker)."""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from PIL import Image, ImageOps

from .agent import JevAgent, MirageAgent, Sam3Agent

Box = tuple[int, int, int, int]


@dataclass
class Node:
    id: int
    parent: int | None
    bbox: Box
    depth: int
    verdict: str = ""
    cls: str | None = None
    reason: str = ""
    latency_ms: float = 0.0
    at_limit: bool = False
    extra: dict | None = None
    children: list[int] = field(default_factory=list)

    def trace(self) -> dict:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d


def load_image(path: str) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def split(b: Box) -> list[Box]:
    x0, y0, x1, y1 = b
    mx, my = (x0 + x1) // 2, (y0 + y1) // 2
    return [(x0, y0, mx, my), (mx, y0, x1, my), (x0, my, mx, y1), (mx, my, x1, y1)]


def can_split(b: Box, min_size: int) -> bool:
    return (b[2] - b[0]) // 2 >= min_size and (b[3] - b[1]) // 2 >= min_size


# --- worker side: each worker (process or the main thread) owns one agent + the image ---
_ctx: dict = {}


def _init(path, agent_kwargs, classes, engine_threads=None, annotations=None):
    if engine_threads is not None:  # 0 = engine's automatic count (default)
        import cactus
        cactus.set_threads(engine_threads)
    kw = dict(agent_kwargs)
    backend = kw.pop("backend")
    if backend == "jev":
        agent = JevAgent(**kw)
    elif backend == "sam3":
        agent = Sam3Agent(**kw, image_path=path)
    else:
        agent = MirageAgent(**agent_kwargs)
    _ctx.update(agent=agent, image=load_image(path), classes=classes, annotations=annotations)


def _run(task):
    bbox, depth = task
    im = _ctx["image"]
    W, H = im.size
    pos = ((bbox[0] + bbox[2]) / 2 / W, (bbox[1] + bbox[3]) / 2 / H)
    kw = {}
    if _ctx["annotations"] is not None:
        kw = dict(annotations=_ctx["annotations"], origin=bbox[:2])
    return _ctx["agent"].inspect(im.crop(bbox), _ctx["classes"], position=pos, depth=depth, **kw)


def run_tree(path: str, classes: list[str], agent_kwargs: dict, *, max_depth: int = 3,
             min_size: int = 64, min_depth: int = 0, workers: int = 1, engine_threads: int | None = None, executor: str = "process",
             annotations=None, reuse_agent=None):
    """Returns (nodes, size, wall_seconds). workers=1 runs serially in this process.
    Hard limits: a node at max_depth or too small to split never splits; if the model still
    answers MORE_DETAIL there, the node is UNDECIDED."""
    if agent_kwargs.get("backend") == "jev" and workers != 1:
        raise ValueError("jev backend runs one MLX model process only (workers must be 1)")
    size = load_image(path).size
    root = Node(0, None, (0, 0, *size), 0)
    nodes, level = [root], [root]
    t0 = time.perf_counter()
    if workers == 1 and reuse_agent is not None:   # eval loops: keep one loaded model
        if hasattr(reuse_agent, "set_image"):
            reuse_agent.set_image(path)
        _ctx.update(agent=reuse_agent, image=load_image(path), classes=classes, annotations=annotations)
        pool, mapper = None, map
    elif workers == 1:
        _init(path, agent_kwargs, classes, engine_threads, annotations)
        pool, mapper = None, map
    elif executor == "process":
        pool = ProcessPoolExecutor(workers, initializer=_init, initargs=(path, agent_kwargs, classes, engine_threads, annotations))
        mapper = pool.map
    elif executor == "thread":
        _init(path, agent_kwargs, classes, engine_threads, annotations)  # threads share one agent (cactus serialises calls)
        pool = ThreadPoolExecutor(workers)
        mapper = pool.map
    else:
        raise ValueError(f"unknown executor {executor!r}")
    try:
        while level:
            tasks = []
            for n in level:
                n.at_limit = n.depth >= max_depth or not can_split(n.bbox, min_size)
                tasks.append((n.bbox, n.depth))
            nxt = []
            for n, r in zip(level, mapper(_run, tasks)):
                n.verdict, n.cls, n.reason, n.latency_ms = r.verdict, r.cls, r.reason, round(r.latency_ms, 1)
                n.extra = r.extra
                if n.verdict == "MORE_DETAIL" and n.at_limit:
                    n.verdict = "UNDECIDED"   # hard limit reached: do not force PASS/FAIL
                    n.reason = f"at depth/size limit; model still wants more detail: {r.reason}"
                    continue
                if r.verdict in ("PASS", "FAIL") and n.depth < min_depth:  # explicit user option, recorded in the trace
                    n.verdict, n.reason = "MORE_DETAIL", f"forced split (min-depth {min_depth}); model said {r.verdict}: {r.reason}"
                if n.verdict == "MORE_DETAIL":
                    for b in split(n.bbox):
                        c = Node(len(nodes), n.id, b, n.depth + 1)
                        nodes.append(c); n.children.append(c.id); nxt.append(c)
            level = nxt
    finally:
        if pool:
            pool.shutdown()
    return nodes, size, time.perf_counter() - t0
