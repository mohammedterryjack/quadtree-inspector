# Results

Method: `sam3` annotation-vs-detector backend.

Instead of asking Qwen3.5-2B-VL to directly judge A/B/C, the new backend calls the already-running local SAM3 sidecar at `127.0.0.1:8113` once per full image for `person` detections. Each quad-tree crop then compares clipped annotation boxes against clipped SAM3 detections:

- unmatched annotation -> false, shifted, missing-detector-support, or too-tight box
- unmatched detector -> likely missing annotation
- borderline detector/annotation overlap -> `MORE_DETAIL` until the hard tree limit; at the limit this remains `UNDECIDED`

The quad-tree and hard `UNDECIDED` semantics are unchanged. No extra model process is started by this backend.

Eval command:

    uv run eval_jev.py --backend sam3 --max-depth 3 --min-depth 2 --out-dir runs/sam3

Before / after on `data/variants/gt.json`:

    backend            broken-region recall   original clean PASS   all clean PASS   broken-area FAIL   AUC
    jev 4-bit          12/51 = 23.5%          93.8%                 97.0%            13.5%              ~0.5 chance
    sam3 detector      46/51 = 90.2%          89.6%                 90.3%            46.2%              0.77

Notes:

- The new backend catches most deliberately broken/deleted/false boxes.
- Clean PASS is lower than the old VLM because SAM3/dataset disagreements create some false FAILs on dense or tiny-person scenes.
- Subtle 20%-width shifts are still mixed: 3/6 subtle variants were recalled; the detector boxes are often close enough that tiny shifts are not clearly separable.
- One region became `UNDECIDED` in this run (`widerperson_000810__broken`) from a borderline disagreement at the depth/size limit.

Example overlays from this run:

    runs/sam3/widerperson_000810__broken.png
    runs/sam3/mot20_MOT20-01_000001__broken.png
    runs/sam3/visdrone_test-dev_0000078_06363_d_0000017__broken.png

Single-image command:

    uv run qtinspect.py data/person2-0/widerperson_000810.jpg --classes person --backend sam3 --annotations data/variants/widerperson_000810__broken.json --max-depth 3 --min-depth 2 --out out.png
