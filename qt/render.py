from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

RED, GREEN = (230, 30, 30), (30, 190, 60)


def render(image: Image.Image, nodes, out: str) -> None:
    """Overlay leaf regions: FAIL red (alpha 110) with class label, PASS green (alpha 60), thin borders."""
    base = image.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = ImageFont.load_default(size=max(10, min(base.size) // 50))
    for n in nodes:
        if n.verdict == "MORE_DETAIL":
            continue
        rgb, alpha = (RED, 110) if n.verdict == "FAIL" else (GREEN, 60)
        d.rectangle(n.bbox, fill=(*rgb, alpha), outline=(*rgb, 255), width=1)
        if n.verdict == "FAIL" and n.cls:
            x, y = n.bbox[0] + 3, n.bbox[1] + 2
            tb = d.textbbox((x, y), n.cls, font=font)
            d.rectangle(tb, fill=(0, 0, 0, 150))
            d.text((x, y), n.cls, fill=(255, 255, 255, 255), font=font)
    Image.alpha_composite(base, layer).convert("RGB").save(out)
