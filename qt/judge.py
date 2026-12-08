"""Annotation judge: Qwen3.5-2B (multimodal, MLX 4-bit) scores a constrained A/B/C choice.

Why not Open-Jev itself: Open-Jev-2B keeps only `full.model.language_model` of Qwen3.5-2B and drops
the vision tower (see OSTVAL vendor/zefan-open-jev/jev/model.py), so its decision head is text-only
and cannot see the image. We use the same Qwen3.5-2B base with its vision tower, and read a typed
decision the Jev way - no free text: one forward pass, then softmax over the logits of the single
tokens "A", "B", "C" at the answer position (thinking disabled, empty <think></think>).
"""
from __future__ import annotations

import time

import mlx.core as mx
from PIL import Image, ImageDraw, ImageFont

MODELS = {  # MLX conversions of Qwen/Qwen3.5-2B (pinned revisions)
    "4bit": ("mlx-community/Qwen3.5-2B-MLX-4bit", "93760be4f1f69842a46bc13dbdc0f19e291392a3"),
    "8bit": ("mlx-community/Qwen3.5-2B-MLX-8bit", "e6ffd0033d03c9efa880984e611028e0da63905f"),
}
MODEL, REVISION = MODELS["4bit"]
MEMORY_LIMIT_GB, CACHE_LIMIT_GB = 5, 1             # keep the 24 GB Mac mini safe next to other GPU services
VIEW = 448                                         # crops are resized so the long side is this many px

# Tuned a little on depth-1 quadrants (see README); the first draft ("A correct / B clearly
# incorrect / C need more detail") answered A for everything.
DEFAULT_JEV_PROMPT = (
    "Red numbered boxes are annotations of every {cls} in this image crop "
    "(region {where} of a larger image, zoom level {depth}).\n"
    "Annotations (x0,y0,x1,y1 in 0-1000 crop coordinates):\n{listing}\n\n"
    "Look carefully. Is there an annotation error in this crop: a {cls} with no red box, a red box that "
    "contains no {cls}, or a red box that only covers part of its {cls}? Boxes cut by the crop edge are fine.\n"
    "A) no error, all {cls}s are boxed correctly\n"
    "B) yes, there is a clear error\n"
    "C) cannot tell, need a closer look\n"
    "Answer with a single letter."
)


class JudgeError(RuntimeError):
    pass


def draw_annotations(crop: Image.Image, boxes: list[list[float]], width: int = 3) -> Image.Image:
    """boxes are already in crop pixel coords; numbered 1..N in red."""
    im = crop.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=max(12, min(im.size) // 22))
    for i, b in enumerate(boxes, 1):
        d.rectangle(b, outline=(255, 0, 0), width=width)
        d.text((b[0] + 3, b[1] + 2), str(i), fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return im


class QwenJudge:
    def __init__(self, prompt: str = DEFAULT_JEV_PROMPT, model: str = MODEL, revision: str = REVISION):
        if mx.default_device() != mx.gpu:
            raise JudgeError(f"MLX default device is {mx.default_device()}, expected gpu (Metal)")
        mx.set_memory_limit(MEMORY_LIMIT_GB * 2**30)
        mx.set_cache_limit(CACHE_LIMIT_GB * 2**30)
        from mlx_vlm import load
        self.model, self.proc = load(model, revision=revision)
        self.prompt = prompt
        tok = self.proc.tokenizer
        ids = [tok.encode(c, add_special_tokens=False) for c in "ABC"]
        if any(len(i) != 1 for i in ids):
            raise JudgeError(f"A/B/C are not single tokens: {ids}")
        self.choice_ids = mx.array([i[0] for i in ids])

    def judge(self, crop: Image.Image, boxes: list[list[float]], cls: str, *, where: str, depth: int) -> dict:
        """Returns {"choice": "A"|"B"|"C", "probs": {"A":..,"B":..,"C":..}, "latency_ms": ..}."""
        from mlx_vlm.utils import prepare_inputs
        t0 = time.perf_counter()
        w, h = crop.size
        s = VIEW / max(w, h)
        view = draw_annotations(crop.resize((max(1, round(w * s)), max(1, round(h * s)))),
                                [[v * s for v in b] for b in boxes])
        listing = "\n".join(
            f"{i}. {cls} ({round(b[0]/w*1000)},{round(b[1]/h*1000)},{round(b[2]/w*1000)},{round(b[3]/h*1000)})"
            for i, b in enumerate(boxes, 1)) or "(none - no annotation boxes in this crop)"
        text = self.prompt.format(cls=cls, where=where, depth=depth, listing=listing, nboxes=len(boxes))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        chat = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False)
        if not chat.rstrip().endswith("</think>"):
            raise JudgeError(f"unexpected chat template tail: {chat[-60:]!r}")
        inp = prepare_inputs(self.proc, images=[view], prompts=[chat])
        lm = self.model.language_model
        for attr in ("_position_ids", "_rope_deltas"):   # reset mRoPE state between independent calls
            if hasattr(lm, attr):
                setattr(lm, attr, None)
        extra = {k: v for k, v in inp.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        out = self.model(inp["input_ids"], inp["pixel_values"], mask=inp.get("attention_mask"), **extra)
        logits = out.logits[0, -1].astype(mx.float32)
        p = mx.softmax(logits[self.choice_ids]).tolist()
        mass = mx.softmax(logits)[self.choice_ids].sum().item()   # how much the model wanted A/B/C at all
        probs = dict(zip("ABC", (round(x, 4) for x in p)))
        if any(x != x for x in p):
            raise JudgeError(f"NaN probabilities: {probs}")
        mx.clear_cache()
        return {"choice": max(probs, key=probs.get), "probs": probs, "abc_mass": round(mass, 4),
                "latency_ms": (time.perf_counter() - t0) * 1000}
