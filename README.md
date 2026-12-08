# quadtree-inspector

Quad-tree inspection: each image region gets one verdict, `PASS`, `FAIL` (with class) or `MORE_DETAIL`
(split into 4 and re-inspect). There is a hard limit (`--max-depth`, default 3, and `--min-size`,
default 64 px): a region at the limit never splits, and if the model still answers MORE_DETAIL it becomes
**`UNDECIDED`**. It is never forced to PASS or FAIL.
Output: the image with PASS (green), FAIL (red + class), UNDECIDED (yellow, "?") regions, plus a JSON trace
(every node: bbox, depth, verdict, class, reason, latency_ms, backend extras such as A/B/C probabilities).

    uv sync
    uv run qtinspect.py examples/road_cracks.jpg --classes "crack,pothole" --out out.png              # detect
    uv run qtinspect.py data/person2-0/widerperson_000810.jpg --classes person --backend jev \
        --annotations data/variants/widerperson_000810__broken.json --max-depth 3 --min-depth 2 --out out.png
    uv run qtinspect.py data/person2-0/widerperson_000810.jpg --classes person --backend sam3 \
        --annotations data/variants/widerperson_000810__broken.json --max-depth 3 --min-depth 2 --out out.png
    uv run eval_jev.py --max-depth 3 --min-depth 2 --out-dir runs/jev      # all 18 annotation variants + scores
    uv run eval_jev.py --backend sam3 --max-depth 3 --min-depth 2 --out-dir runs/sam3

(The script is `qtinspect.py`, not `inspect.py`: a file called `inspect.py` shadows the stdlib module.)
`--min-depth N` always splits regions above depth N whatever the verdict (a coarse view misses small things).

## Backends
### `detect` (default): Cactus Mirage, finds defect classes
`Cactus-Compute/mirage` (51M params, 2-bit, 21 MB) in-process via `cactus-compute` (CPU, `CACTUS_TELEMETRY=0`).
Mirage has no free-text prompt. `describe(objects)` with `keywords=classes`: nothing found -> PASS, class covers
>= `--fill` of the crop -> FAIL, partial -> MORE_DETAIL. Strict parsing; anything unexpected raises.
`--backend decide` (Mirage enum decision) is kept for experiments but is useless (answers follow the prompt wording).

### `jev`: annotation judge, A correct / B clearly incorrect / C need more detail (`qt/judge.py`)
- **Not Open-Jev itself.** Open-Jev-2B (used by OSTVAL, `vendor/zefan-open-jev/jev/model.py`) loads
  Qwen3.5-2B and keeps only `full.model.language_model`: the vision tower is deleted, so its decision head
  is **text-only and cannot see images**.
- Instead: the same base, **Qwen/Qwen3.5-2B (multimodal)**, as the MLX 4-bit conversion
  `mlx-community/Qwen3.5-2B-MLX-4bit@93760be` (`--jev-model`-style switch in code: `MODELS["8bit"]` =
  `mlx-community/Qwen3.5-2B-MLX-8bit@e6ffd00`), run with `mlx-vlm` 0.8.4 on Metal (GPU). It fails loudly if MLX's
  default device isn't the GPU. One forward pass per region, thinking off, then softmax over the logits of the single
  tokens `A`, `B`, `C` at the answer position (Jev style: a typed choice, no free text). argmax -> verdict.
  The OSTVAL pin (`Qwen/Qwen3.5-2B@15852e8`) is in the HF cache but not used: torch/mps bf16 ran out of GPU memory next
  to the Mac mini's other GPU services, and a self-made MLX conversion of it gave garbage with mlx-vlm 0.6.4
  (the old version was forced by transformers==5.10.2). mlx-community's conversion revision is not verified
  to match 15852e8.
- Memory safety (the Mac mini panicked once during testing): `mx.set_memory_limit(5 GB)`, `set_cache_limit(1 GB)`,
  one model process, `--workers` must be 1 for jev. Peak is about 2.5 GB.
- Per region the model sees the crop resized to 448 px with that region's annotation boxes (clipped, slivers
  < 20% dropped) drawn as red numbered boxes, plus a text listing of the boxes (0-1000 crop coords), the class,
  the region position (e.g. "top-left") and zoom level. Prompt: `DEFAULT_JEV_PROMPT` (`--prompt` overrides; fields
  `{cls} {where} {depth} {listing} {nboxes}`).
- The overlay also draws the annotation boxes (blue).

## Test data (`data/`)
6 images and annotations copied read-only from R2 `realworld-benchmark-data/person2-0/` (2 CrowdHuman,
2 WiderPerson, 1 VisDrone, 1 MOT20; the images are git-ignored). `data/make_variants.py` writes 3 variants each
into `data/variants/`: `original`, `broken` (about 25% of boxes deleted, 2 shifted, 1 shrunk, 2 false boxes on
background; crowdhuman_1bb had no room for false boxes) and `subtle` (1 box shifted by 20% of its width).
`gt.json` records every broken region.

## Results: jev, 4-bit, max-depth 3, min-depth 2 (`runs/jev/summary.json`)
Leaf truth: a leaf is broken if it overlaps a GT broken region (>= 10% of the smaller area).
21 nodes per image (the forced split to depth 2, then the model never asked for more detail), about 0.6 s/region,
about 11 s/image.

| image | variant | PASS | FAIL | UNDEC | broken-area FAIL % | clean-area PASS % | break recall |
|---|---|---|---|---|---|---|---|
| crowdhuman_1bb | original / broken / subtle | 16/16/16 | 0/0/0 | 0 | - / 0 / 0 | 100 / - / 100 | - / 0/4 / 0/1 |
| crowdhuman_1bd | original / broken / subtle | 16/16/16 | 0/0/0 | 0 | - / 0 / 0 | 100 / 100 / 100 | - / 0/6 / 0/1 |
| mot20 | original / broken / subtle | 12/14/12 | 4/2/4 | 0 | - / 20 / 100 | 75 / 100 / 86 | - / 6/13 / 1/1 |
| visdrone | original / broken / subtle | 15/15/16 | 1/1/0 | 0 | - / 17 / 0 | 94 / 100 / 100 | - / 4/6 / 0/1 |
| widerperson_810 | original / broken / subtle | 15/16/15 | 1/0/1 | 0 | - / 0 / 25 | 94 / 100 / 100 | - / 0/8 / 1/1 |
| widerperson_1077 | original / broken / subtle | 16/16/16 | 0/0/0 | 0 | - / 0 / 0 | 100 / 100 / 100 | - / 0/8 / 0/1 |

**Read: no useful signal.** The model says A almost everywhere. Original images get *more* FAIL leaves (6)
than broken ones (3), and the few hits (mot20, visdrone) come from dense crowds, where it says B whatever the
annotations are. It never chose C, so UNDECIDED never came from jev. (The detect example `street` has one UNDECIDED.)
Prompt tuning on 48 depth-1 quadrants (P(error) for broken vs clean quadrants):
first prompt AUC 0.52 (all A), error-question prompt 0.48, swapped letters 0.47 (letter-A bias), count prompt 0.44.
Depth-2 crops 0.32 / 0.51. 8-bit model: 0.51 / 0.58. All about chance.
A 2B VLM can't judge box correctness this way. Next things to try: a bigger VLM, per-box questions
("does box 3 tightly contain one person?"), or a detector-vs-annotation comparison.

### `sam3`: annotation-vs-detector judge (`qt/agent.py`)
Uses the already-running local SAM3 sidecar at `127.0.0.1:8113`; it does not start another model process.
SAM3 is run once per full image, then each quad-tree crop compares clipped detections with clipped annotation
boxes. Unmatched annotations are false/shifted/too-tight boxes; unmatched detections are missing annotations.
Borderline overlap returns MORE_DETAIL until the tree limit, where normal UNDECIDED semantics apply.

Current eval (`uv run eval_jev.py --backend sam3 --max-depth 3 --min-depth 2 --out-dir runs/sam3`):
broken-region recall 46/51 (90.2%), original clean PASS 89.6%, all clean PASS 90.3%, mean AUC 0.77.
See `RESULTS.md` for the before/after table and example overlays.

## Parallelism
Default is serial. Mirage (detect) already uses all cores per call; process workers (`--workers N
--engine-threads 1`) were at best about 1.3x faster on 225-node trees (`bench.sh`). jev is single-process only.
Don't run parallel model workers on the Mac mini alongside its GPU services.

## Detect examples
`examples/run_examples.sh` regenerates `examples/*_out.png|json`. Notes: people are localised well; "car" fires on
the bus and buildings; cracks are partly found (the long lower crack in road_cracks is missed).
