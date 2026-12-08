"""Make 3 annotation variants per person2-0 sample + a ground-truth record of what was broken.

  original : annotations as in R2
  broken   : delete ~25% of boxes, shift 1-2, shrink 1, add 2 false boxes on background
  subtle   : one box subtly off (shifted by ~20% of its width)
Ground truth (gt.json): per variant, the image-space regions that were broken, with the edit kind.
"""
import json, random
from pathlib import Path
from PIL import Image

SRC, OUT = Path(__file__).parent / "person2-0", Path(__file__).parent / "variants"


def iou_any(b, boxes):
    return any(not (b[2] <= o[0] or o[2] <= b[0] or b[3] <= o[1] or o[3] <= b[1]) for o in boxes)


def union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def clamp(b, W, H):
    return [max(0, min(W, b[0])), max(0, min(H, b[1])), max(0, min(W, b[2])), max(0, min(H, b[3]))]


def main():
    OUT.mkdir(exist_ok=True)
    gt = {}
    for ann_path in sorted(SRC.glob("*.json")):
        a = json.loads(ann_path.read_text())
        stem = ann_path.stem
        W, H = Image.open(SRC / f"{stem}.jpg").size
        rng = random.Random(stem)
        boxes = [[float(v) for v in x["bbox"]] for x in a["annotations"]]
        # pick edits among reasonably sized boxes so breaks are visible
        big = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
        big = big[:max(4, len(big) // 2)]
        rng.shuffle(big)
        n_del = max(1, len(boxes) // 4)
        dels, shifts, shrink = big[:n_del], big[n_del:n_del + 2], big[n_del + 2:n_del + 3]
        broken, regions = [], []
        for i, b in enumerate(boxes):
            w, h = b[2] - b[0], b[3] - b[1]
            if i in dels:
                regions.append({"kind": "deleted", "bbox": b}); continue
            if i in shifts:
                dx = rng.choice([-1, 1]) * 0.8 * w
                nb = clamp([b[0] + dx, b[1] + 0.3 * h, b[2] + dx, b[3] + 0.3 * h], W, H)
                regions.append({"kind": "shifted", "bbox": union(b, nb)}); broken.append(nb); continue
            if i in shrink:
                nb = [b[0] + 0.3 * w, b[1] + 0.3 * h, b[2] - 0.3 * w, b[3] - 0.3 * h]
                regions.append({"kind": "shrunk", "bbox": b}); broken.append(nb); continue
            broken.append(b)
        # 2 false boxes on background (no overlap with any original box)
        med_w = sorted(b[2] - b[0] for b in boxes)[len(boxes) // 2]
        med_h = sorted(b[3] - b[1] for b in boxes)[len(boxes) // 2]
        added = 0
        for _ in range(2000):
            x, y = rng.uniform(0, W - med_w), rng.uniform(0, H - med_h)
            fb = [x, y, x + med_w, y + med_h]
            if not iou_any(fb, boxes + [r["bbox"] for r in regions if r["kind"] == "false_box"]):
                broken.append(fb); regions.append({"kind": "false_box", "bbox": fb}); added += 1
                if added == 2: break
        # subtle: one mid/large box shifted by ~20% of its width
        j = big[-1]
        b = boxes[j]; w = b[2] - b[0]
        sb = clamp([b[0] + 0.2 * w, b[1], b[2] + 0.2 * w, b[3]], W, H)
        subtle = [sb if i == j else bb for i, bb in enumerate(boxes)]
        for name, bxs, reg in (("original", boxes, []), ("broken", broken, regions),
                               ("subtle", subtle, [{"kind": "subtle_shift", "bbox": union(b, sb)}])):
            doc = dict(image=f"../person2-0/{stem}.jpg", classes=a["objects"],
                       annotations=[{"bbox": [round(v, 1) for v in x], "class": "person"} for x in bxs])
            (OUT / f"{stem}__{name}.json").write_text(json.dumps(doc, indent=1))
            gt[f"{stem}__{name}"] = reg
        print(stem, len(boxes), "boxes; broken edits:", [r["kind"] for r in regions])
    (OUT / "gt.json").write_text(json.dumps(gt, indent=1))


if __name__ == "__main__":
    main()
