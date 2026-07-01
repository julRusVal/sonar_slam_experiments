# Range Mask Generator

A small local tool for interactively creating masks from 2D range/depth images.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy opencv-python
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install numpy opencv-python
```

## Run

For `.npy` range images:

```bash
python range_mask_generator.py --input range_image.npy --output mask.png --overlay overlay.png
```

For 16-bit PNG/TIFF stored in millimetres:

```bash
python range_mask_generator.py --input range.png --scale 0.001 --output mask.png --overlay overlay.png
```

## Controls

| Control | Action |
|---|---|
| Left click | Add a range-connected segment |
| Right click | Subtract a range-connected segment |
| `b` | Draw rectangular ROI |
| `p` | Draw polygon ROI |
| `Enter` | Finish polygon ROI |
| Right click in polygon mode | Remove last polygon vertex |
| `f` | Reset ROI to full image |
| `+` / `-` | Increase/decrease range threshold |
| `]` / `[` | Increase/decrease local jump threshold |
| `c` | Clear mask |
| `u` | Undo last mask edit |
| `s` | Save outputs |
| `q` or `Esc` | Quit |

## Suggested starting values

If your range values are in metres:

```bash
python range_mask_generator.py \
  --input range_image.npy \
  --output mask.png \
  --overlay overlay.png \
  --threshold 0.25 \
  --local-jump 0.05
```

If the mask leaks across nearby surfaces, reduce `--threshold` or `--local-jump`.

If the mask is too small, increase `--threshold`.

## Output

The main output is a binary PNG:

- `0` = background
- `255` = selected object

Optional outputs:

```bash
--overlay overlay.png
--contours-json contours.json
```

The contour JSON is not full COCO. It is a simple external-contour export that can be converted to COCO, CVAT XML, or another annotation format later.
