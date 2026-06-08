# ANALYSIS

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

