# ANALYSIS

## GT sensor coverage

Compute what fraction of a ground-truth point cloud was visible to the sonar
along a saved DUFOMap session trajectory (frustum and optional line-of-sight).

```bash
python3 scripts/analysis/compute_gt_sensor_coverage.py \
  --config configs/analysis_coverage_beckholmen.yaml --mode frustum
```

See [docs/GT_COVERAGE.md](../../docs/GT_COVERAGE.md) for full usage.

## Sensor distortion

Paired native-beam range images (measured vs GT), residual maps, ML dataset export,
and bias LUT for online correction.

```bash
python3 scripts/analysis/compute_sensor_distortion.py \
  --config configs/analysis_distortion_beckholmen.yaml
```

See [docs/SENSOR_DISTORTION.md](../../docs/SENSOR_DISTORTION.md) for full usage.

### Comparison visualization

```bash
# During analysis
python3 scripts/analysis/compute_sensor_distortion.py \
  --config configs/analysis_distortion_beckholmen.yaml --viz-html

# From existing export
python3 scripts/analysis/view_distortion_comparison.py \
  --distortion-dir scripts/analysis/output/beckholmen_distortion
```

## GEOREFERENCING
TODO: document how georeferencing is achieved with:
- scripts/analysis/pc_geo_reference_transform.py
- scripts/analysis/compose_transforms_model_registration.py

### pc_geo_reference_transform.py
#### Both from files (simplest survey workflow)
--geo-ref-file geo_reference.json --survey-file survey_point.json

#### File + CLI odom
--geo-ref-file geo_reference.json --map-odom x y z qx qy qz qw

#### CLI + survey file
--model-map x y z qx qy qz qw --survey-file survey_point.json

#### Both CLI (original usage)
--model-map x y z qx qy qz qw --map-odom x y z qx qy qz qw

Default:
python3 compose_transforms_model_registration.py \
    --geo-ref-file geo_reference.json \
    --survey-file survey_point.json

