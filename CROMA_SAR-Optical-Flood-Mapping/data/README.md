# Data

The Sen1Floods11 dataset is not redistributed here. Obtain it from https://github.com/cloudtostreet/Sen1Floods11
(Bonafilia et al., CVPR Workshops 2020) and tile the 512 x 512 chips into four non-overlapping 256 x 256 patches
(file suffix `_1` to `_4`).

The split files in `splits/` use paths relative to one data root, which is passed to the scripts as the working
directory (training) or as `--data_root` (`test/evaluate.py`):

```
<data root>/
├── S1Weak256/                 Sentinel-1 VV/VH, weakly labeled chips
├── S2Weak256/                 Sentinel-2 (13 bands; Cirrus/B10 is removed by the scripts)
├── S1OtsuLabelWeak256/        weak reference masks (Otsu threshold on Sentinel-1)
├── S1Hand256/                 Sentinel-1, hand-labeled chips
├── S2Hand256/                 Sentinel-2, hand-labeled chips
└── S1OtsuLabelHand256/        reference masks used for the hand-labeled chips
```

Reference masks are valid only where they are exactly 0 or 1; every other value (for example -1 or 255) is excluded
from training and evaluation.
