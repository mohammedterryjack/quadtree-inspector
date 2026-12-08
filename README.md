
## Observed quality (3 public images, `detect`)
- `road_cracks`: the clear top-left crack is found and localised; the long crack in the lower half is missed (PASS).
- `road_potholes`: whole road is a mesh of cracks -> big FAIL "crack" blocks; real pothole is inside a FAIL block
  (labelled crack, not pothole). Top-right (car, snow) correctly PASS.
- `street` (person,car): people localised well; "car" fires on the bus and on buildings (keywords bias the
  open-vocabulary naming), so many false FAILs. The model has no real "none of these" ability.
- The coarse root view often says PASS for small defects (hence `--min-depth`). Scores are not calibrated.
