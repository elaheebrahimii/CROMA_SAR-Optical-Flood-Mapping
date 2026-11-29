# CROMA-Based Flood Mapping

Code, split files and evaluation results for the manuscript **“Self-Supervised Flood Mapping Using CROMA-Based SAR–Optical Feature Integration and Cross-Regional Performance Evaluation”**, currently under review at *Remote Sensing* (MDPI).

## Overview

The repository compares three CROMA-based segmentation configurations with two UNet++ baselines (MobileNetV2 and ResNet-50 encoders) for flood mapping from paired Sentinel-1 SAR and Sentinel-2 optical imagery (**Sen1Floods11**). All five experiments use the same event-based split, the same preprocessing and the same training protocol.

| Experiment | Encoder | Decoder |
|---|---|---|
| `croma_frozen_light` | CROMA-Base (frozen) | Lightweight convolutional head |
| `croma_full_light` | CROMA-Base (fine-tuned) | Lightweight convolutional head |
| `croma_full_upernet` | CROMA-Base (fine-tuned) | UPerNet |
| `unetpp_mobilenetv2` | MobileNetV2 | UNet++ (baseline) |
| `unetpp_resnet50` | ResNet-50 | UNet++ (baseline) |

## Repository structure

```
.
├── train/
│   ├── croma_frozen_light/      training script (weights/ and logs/ are added after training)
│   ├── croma_full_light/
│   ├── croma_full_upernet/
│   ├── unetpp_mobilenetv2/
│   └── unetpp_resnet50/
├── test/
│   ├── evaluate.py              single evaluation script for all models
│   └── results/<experiment>/    Test_Weak_Labels/, Test_Hand_Labels/, evaluation_info.json
├── splits/                      JSON split files
├── data/README.md               how to obtain and arrange the data
├── tools/                       protocol and consistency checks
├── requirements.txt
└── LICENSE
```

- `train/<experiment>/logs/` holds the run outputs (`experiment_config.json`, `norm_stats.json`, `split_audit.json`, `history.csv`, `metrics_summary.csv`, `test_results.json`, figures, ...).
- `train/<experiment>/weights/` holds the trained checkpoint `best_checkpoint.pth` (EMA weights of the epoch selected on validation); see [Trained weights](#trained-weights).
- `test/results/<experiment>/` holds the output of `test/evaluate.py` (see [Evaluation](#evaluation)).

## Data

Sen1Floods11 is **not** included. See [`data/README.md`](data/README.md) for download instructions and the expected folder layout.

- **Inputs:** Sentinel-1 VV/VH (2 channels) and Sentinel-2 (12 bands; Cirrus/B10 removed).
- **Labels:** `S1OtsuLabelWeak` (Otsu thresholding on Sentinel-1 VH).
- **Patches:** each 512 × 512 tile is divided into four non-overlapping 256 × 256 patches (file suffix `_1`–`_4`).
- **Normalization:** per-channel statistics are computed from valid training pixels only and reused for validation and test data.
- **Hand-labeled chips:** additional evaluation uses the Sen1Floods11 hand-labeled chips listed in `splits/Evaluate Hand Label Data/` (`S1Hand256`, `S2Hand256`; reference masks from `S1OtsuLabelHand256`).

## Geographic split

The same event-based split is used for all experiments. No event appears in more than one subset.

| Subset | Events | Patches | File |
|---|---|---:|---|
| Train | Bolivia, Colombia, Ghana, Nigeria, Pakistan, Paraguay, Somalia, Spain, USA | 9,496 | `splits/train.json` |
| Validation | Sri Lanka | 760 | `splits/val.json` |
| Test | India, Mekong (Cambodia) | 7,280 | `splits/test.json` |

Cross-regional evaluation uses the two test regions separately: Region 1 = India (1,868 patches, `splits/Evaluate Weak Label Data/region1_india.json`) and Region 2 = Mekong (5,412 patches, `splits/Evaluate Weak Label Data/region2_mekong.json`). Hand-labeled chips: `splits/Evaluate Hand Label Data/region1_india_hand.json` (272) and `region2_mekong_hand.json` (120). Split files use paths relative to the data root (see `data/README.md`).

## Setup

```bash
git clone https://github.com/elaheebrahimii/CROMA_SAR-Optical-Flood-Mapping.git
cd CROMA_SAR-Optical-Flood-Mapping
pip install -r requirements.txt
```

### Pretrained CROMA weights

The CROMA experiments start from the self-supervised **CROMA-Base** checkpoint (`CROMA_base.pt`). It is not redistributed here:

- Code: https://github.com/antofuller/croma
- Weights: https://huggingface.co/antofuller/CROMA/tree/main (file `CROMA_base.pt`)

## Training

Run from the data root (the folder that contains `S1Weak256/`, `S2Weak256/` and `S1OtsuLabelWeak256/`), with `REPO` pointing to this repository:

```bash
# CROMA experiments (example: UPerNet head)
python $REPO/train/croma_full_upernet/croma_full_upernet.py \
  --croma_ckpt /path/to/CROMA_base.pt \
  --train_json $REPO/splits/train.json \
  --val_json   $REPO/splits/val.json \
  --test_json  $REPO/splits/test.json \
  --out_dir runs/croma_full_upernet

# Baselines (ResNet-50: add --encoder_name resnet50 and use --out_dir runs/unetpp_resnet50)
python $REPO/train/unetpp_mobilenetv2/unetpp_mobilenetv2.py \
  --train_json $REPO/splits/train.json \
  --val_json   $REPO/splits/val.json \
  --test_json  $REPO/splits/test.json \
  --out_dir runs/unetpp_mobilenetv2
```

Run `python <script> --help` for all options. The validation set is used for model and threshold selection; the test set is held out for final evaluation.

## Evaluation

One command evaluates one model on every evaluation set: the weakly labeled test regions (Region 1 India, Region 2 Mekong, and both pooled) and the hand-labeled chips.

```bash
python test/evaluate.py \
  --checkpoint train/croma_full_upernet/weights/best_checkpoint.pth \
  --data_root  /path/to/data \
  --out_dir    test/results/croma_full_upernet
```

The same script is used for all five models (it also evaluates `unetpp_resnet50` checkpoints); the architecture, normalization statistics and preprocessing are read from the checkpoint. Output:

```
<out_dir>/Test_Weak_Labels/   per_patch_metrics.csv, region_summary.csv, timing_per_patch.csv, figures/
<out_dir>/Test_Hand_Labels/   per_patch_metrics.csv, region_summary.csv, timing_per_patch.csv, figures/
<out_dir>/evaluation_info.json
```

Protocol, identical for every model:

- The decision threshold is the arg-max of the validation IoU (grid 0.30-0.80, step 0.01) and is applied unchanged to all evaluation sets.
- Only reference pixels equal to 0 or 1 count; pixels with invalid Sentinel-1/Sentinel-2 input are excluded as in training. Chips without any valid pixel stay in the tables and contribute no pixel.
- Inference uses fp32, no test-time augmentation, one chip at a time.
- Reported: IoU, F1, precision, recall, accuracy, specificity, FPR, FNR, MCC, kappa, a 95% bootstrap interval of the IoU over chips (1000 resamples), per-chip IoU statistics, false alarms on flood-free chips, a threshold-sensitivity diagnostic (never used for selection) and per-chip timing.

Run `python test/evaluate.py --help` for all options (`--weak` / `--hand` replace the default region files, `--skip_weak` / `--skip_hand` restrict the sets).

## Trained weights

Trained checkpoints (`best_checkpoint.pth` of each experiment) are available on the [Releases page](https://github.com/elaheebrahimii/CROMA_SAR-Optical-Flood-Mapping/releases). Download the file for an experiment and place it in `train/<experiment>/weights/`. `latest_checkpoint.pth` (used only to resume training) is not published.

## Consistency checks

```bash
python tools/check_protocol.py train/croma_frozen_light/logs train/croma_full_light/logs \
  train/croma_full_upernet/logs train/unetpp_mobilenetv2/logs
python tools/verify_experiment_scripts.py
python tools/test_pipeline.py            # add --static_only to skip the runtime checks
```

The first command checks that all runs used identical split files, split sizes, normalization statistics and shared arguments; the second checks that the four training scripts implement one common protocol; the third runs static and runtime self-tests of the scripts and of the evaluation script.

## Citation

citation details will be added after publication. When using the dataset or the pretrained model, please also cite:

- Bonafilia et al., *Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1*, CVPR Workshops, 2020.
- Fuller, Millard and Green, *CROMA: Remote Sensing Representations with Contrastive Radar-Optical Masked Autoencoders*, NeurIPS, 2023.
