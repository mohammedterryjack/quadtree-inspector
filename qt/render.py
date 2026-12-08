from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

RED, GREEN, YELLOW, BLUE = (230, 30, 30), (30, 190, 60), (255, 200, 0), (40, 120, 255)
STYLE = {"FAIL": (RED, 110), "PASS": (GREEN, 60), "UNDECIDED": (YELLOW, 110)}


def render(image: Image.Image, nodes, out: str, annotations=None) -> None:
    """Overlay leaf regions: FAIL red (+class label), PASS green, UNDECIDED yellow, thin borders.
    If annotations are given (jev backend) they are drawn on top as blue boxes."""
    base = image.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = ImageFont.load_default(size=max(10, min(base.size) // 50))
    for n in nodes:
        if n.verdict not in STYLE:
            continue
        rgb, alpha = STYLE[n.verdict]
        d.rectangle(n.bbox, fill=(*rgb, alpha), outline=(*rgb, 255), width=1)
        label = n.cls if n.verdict == "FAIL" else "?" if n.verdict == "UNDECIDED" else None
        if label:
            x, y = n.bbox[0] + 3, n.bbox[1] + 2
            tb = d.textbbox((x, y), label, font=font)
            d.rectangle(tb, fill=(0, 0, 0, 150))
            d.text((x, y), label, fill=(255, 255, 255, 255), font=font)
    for b in annotations or []:
        d.rectangle(b, outline=(*BLUE, 255), width=2)
    Image.alpha_composite(base, layer).convert("RGB").save(out)
