# CROMA-Based Flood Mapping

Code for the manuscript **“Self-Supervised Flood Mapping Using CROMA-Based SAR–Optical Feature Integration and Cross-Regional Performance Evaluation”**, currently under review at *Remote Sensing* (MDPI).

## Overview

This repository compares three CROMA-based segmentation configurations with a UNet++ baseline for flood mapping using paired Sentinel-1 SAR and Sentinel-2 optical imagery from **Sen1Floods11**.

| Model | Encoder | Decoder |
|---|---|---|
| CROMA (frozen) | Frozen CROMA | Lightweight convolutional head |
| CROMA (fine-tuned) | Fine-tuned CROMA | Lightweight convolutional head |
| CROMA + UPerNet | Fine-tuned CROMA | UPerNet |
| Baseline | MobileNetV2 | UNet++ |

## Dataset and preprocessing

Sen1Floods11 is not included. Download it from the [official repository](https://github.com/cloudtostreet/Sen1Floods11) or its [Google Cloud Storage bucket](https://console.cloud.google.com/storage/browser/sen1floods11).

- **Inputs:** Sentinel-1 VV/VH (2 channels) and Sentinel-2 (12 bands; Cirrus/B10 removed).
- **Labels:** `S1OtsuLabelWeak`, generated using Otsu thresholding on Sentinel-1 VH.
- **Patches:** 512 × 512 tiles are divided into four non-overlapping 256 × 256 patches.
- **Normalization:** Per-channel statistics are calculated from valid training pixels only and reused for validation and test data.
- **Label assessment:** In addition to evaluation against the Otsu-derived labels, results were also assessed against manually annotated labels; similar performance was observed.

## Geographic split

The same event-based split is used for all models.

| Subset | Events | Patches |
|---|---|---:|
| Train | Bolivia, Colombia, Ghana, Nigeria, Pakistan, Paraguay, Somalia, Spain, USA | 9,496 |
| Validation | Sri Lanka | 760 |
| Test | India, Mekong (Cambodia) | 7,280 |

Split files are provided in `splits/` (`train.json`, `val.json`, `test.json`).

## Repository contents

- `croma_frozen_light_head.py` — frozen CROMA encoder with a lightweight decoder
- `croma_full_light_head.py` — fine-tuned CROMA encoder with a lightweight decoder
- `croma_full_upernet.py` — fine-tuned CROMA with UPerNet
- `unetpp_mobilenetv2.py` — UNet++ baseline
- `splits/` — event-based data split files

## Setup

```bash
git clone https://github.com/<username>/<repository>.git
cd <repository>
pip install -r requirements.txt
```

Download the **CROMA-Base** checkpoint separately from the [official CROMA repository](https://github.com/antofuller/croma) / [Hugging Face](https://huggingface.co/antofuller/CROMA). The pretrained weights are not redistributed here.

## Running the baseline

Run from the directory containing `S1Weak256/`, `S2Weak256/`, and `S1OtsuLabelWeak256/`:

```bash
python /path/to/repository/unetpp_mobilenetv2.py \
  --train_json /path/to/repository/splits/train.json \
  --val_json /path/to/repository/splits/val.json \
  --test_json /path/to/repository/splits/test.json \
  --out_dir runs/unetpp_mobilenetv2
```

For the CROMA scripts, run `python <script_name> --help` to see the available command-line arguments.

## Evaluation

The validation set is used for model selection and threshold selection. The test set is held out for final evaluation. Reported segmentation metrics include IoU, F1-score, precision, and recall.

## Citation

The manuscript is currently under review. Citation details will be added after publication. Please cite the original **Sen1Floods11** and **CROMA** papers when using the corresponding dataset and pretrained model.
