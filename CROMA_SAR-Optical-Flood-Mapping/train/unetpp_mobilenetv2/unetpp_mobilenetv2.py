"""UNet++ (MobileNetV2) baseline for Sentinel-1 / Sentinel-2 flood segmentation.

This script is the convolutional baseline of the study. It shares its data handling, normalisation, loss, optimiser
type, learning-rate schedule, EMA, model selection and evaluation code with the three CROMA experiment scripts
(croma_frozen_light_head.py, croma_full_light_head.py, croma_full_upernet.py), and it uses the same default values for
every hyper-parameter that is not specific to the network. Only the network and the learning rate differ: the CROMA
runs fine-tune pretrained weights with small learning rates, whereas this network is trained with a single learning
rate of 1e-3 for both encoder and decoder (--encoder_lr / --decoder_lr).

Input: Sentinel-1 (VV, VH) and Sentinel-2 bands concatenated along the channel axis (2 + 12 = 14 channels by default;
the Cirrus/B10 band is removed exactly as for CROMA, and --s2_drop_band -1 keeps all bands of the file).
Network: segmentation_models_pytorch UnetPlusPlus with a MobileNetV2 encoder and one output channel. The encoder is
randomly initialised by default (--encoder_weights none).

Normalisation (--norm, default 'croma_stats'): clip((x - (mean - 2*std)) / (4*std), 0, 1) with per-channel statistics
computed on the training split over valid pixels only (NaN/Inf and the NoData value declared by each raster are
excluded). Invalid pixels are set to 0.5.

Labels must be 0/1. With --mask_nodata ignore (default), label pixels with any other value (e.g. -1) are excluded from
the loss, the metrics and the threshold selection. With --input_nodata ignore (default), pixels with an invalid value in
any S1 or S2 channel are excluded in the same way. Batches with fewer than --min_valid_pixels valid pixels are skipped
before the backward pass.

Protocol: normalisation statistics come from the training split; the epoch and the decision threshold are selected on
the validation split only; the test split is evaluated once, after both are fixed.
"""
import os
import json
import shutil
import hashlib
import contextlib
import argparse
import platform
import random
import csv
import math
import re
from collections import OrderedDict

import numpy as np
import rasterio
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


NORM_MODES = ("croma_stats", "global", "croma")

NORM_FORMULAS = {
    "croma_stats": "clip((x-(mean-2*std))/(4*std), 0, 1) with TRAIN-set per-channel statistics over valid pixels; invalid pixels -> 0.5",
    "global": "(x-mean)/std with TRAIN-set per-channel statistics over valid pixels; invalid pixels -> 0.0",
    "croma": "per-image, per-channel clip((x-(m-2s))/(4s), 0, 1) with the image's valid-pixel statistics; invalid pixels -> 0.5",
}


def _nodata_per_band(src):
    """NoData value of every band as declared in the raster metadata (None if undeclared)."""
    vals = list(src.nodatavals) if getattr(src, "nodatavals", None) else [None] * src.count
    if all(v is None for v in vals) and src.nodata is not None:
        vals = [src.nodata] * src.count
    return vals


def read_raster_valid(path):
    """Read all bands as float32 [C,H,W] plus a boolean validity mask [C,H,W].

    A pixel is INVALID when it is NaN/Inf or equal to the NoData value declared for its band.
    NoData is read from the metadata of every raster; it is never assumed to be NaN.
    """
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        nodata = _nodata_per_band(src)
        descriptions = list(src.descriptions) if src.descriptions else None
    valid = np.isfinite(arr)
    with np.errstate(over="ignore", invalid="ignore"):
        for c, nd in enumerate(nodata):
            if nd is not None and np.isfinite(nd):
                valid[c] &= arr[c] != np.float32(nd)
    return arr, valid, descriptions


def read_s2_valid(path, cirrus_band_index=10):
    """Sentinel-2 bands [C,H,W] plus validity mask.

    A 13-band stack loses band `cirrus_band_index` (zero-based B10/cirrus) when it is not None (12 bands remain, as in
    the CROMA experiments); with cirrus_band_index=None every band of the file is kept (12 or 13 bands).
    """
    arr, valid, descriptions = read_raster_valid(path)
    if arr.shape[0] == 13 and cirrus_band_index is not None:
        if not (0 <= cirrus_band_index < 13):
            raise ValueError(f"cirrus band index must be in [0, 12], got {cirrus_band_index}. File: {path}")
        arr = np.delete(arr, cirrus_band_index, axis=0)
        valid = np.delete(valid, cirrus_band_index, axis=0)
    elif arr.shape[0] not in (12, 13):
        raise ValueError(f"Expected 12 or 13 Sentinel-2 bands, got {arr.shape[0]}: {path}")
    return arr, valid, descriptions


def read_mask_binary(path, mode="error"):
    """Read a flood mask. Returns (flood float32 [H,W] in {0,1}, valid bool [H,W]).

    Valid pixels are exactly those with value 0 or 1. Anything else (NaN/Inf, -1, 255, ...) is invalid.
    mode='error'  : raise a clear error if any invalid pixel exists (strictly binary masks are assumed)
    mode='ignore' : invalid pixels are excluded from loss and metrics.
    A NoData value declared as 0 or 1 is treated as a real label (GDAL often tags label rasters with nodata=0).
    """
    with rasterio.open(path) as src:
        m = src.read(1).astype(np.float32)
    valid = np.isfinite(m) & ((m == 0.0) | (m == 1.0))
    if mode == "error" and not valid.all():
        vals = np.unique(m[~valid])
        raise ValueError(
            f"Mask contains {int((~valid).sum())} pixels that are neither 0 nor 1 (values: {vals[:8].tolist()}): {path}. "
            f"Fix the labels or run with --mask_nodata ignore to exclude such pixels from loss and metrics."
        )
    flood = np.where(valid & (m == 1.0), 1.0, 0.0).astype(np.float32)
    return flood, valid


def input_valid_mask(s1_valid, s2_valid):
    """[H,W] bool: True only where every S1 channel and every S2 channel is valid at that pixel."""
    return s1_valid.all(axis=0) & s2_valid.all(axis=0)


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def stats_meta(json_path, s2_drop_band, max_samples, seed):
    """Identity of the data/settings a statistics file was computed from."""
    with open(json_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return {
        "train_json": os.path.abspath(json_path),
        "train_json_sha256": digest,
        "s2_drop_band": s2_drop_band,
        "stats_samples": max_samples,
        "seed": seed,
        "valid_pixel_rule": "finite and != NoData declared for the band",
    }


class RunningStats:
    """Numerically stable per-channel mean/variance over valid pixels (Chan et al. parallel update)."""
    def __init__(self, channels):
        self.n = np.zeros(channels, dtype=np.float64)
        self.mean = np.zeros(channels, dtype=np.float64)
        self.m2 = np.zeros(channels, dtype=np.float64)
        self.total = np.zeros(channels, dtype=np.float64)

    def update(self, arr, valid):
        for c in range(arr.shape[0]):
            self.total[c] += valid[c].size
            v = arr[c][valid[c]].astype(np.float64)
            nb = v.size
            if nb == 0:
                continue
            mb = float(v.mean())
            m2b = float(((v - mb) ** 2).sum())
            na = self.n[c]
            n = na + nb
            d = mb - self.mean[c]
            self.mean[c] += d * nb / n
            self.m2[c] += m2b + d * d * na * nb / n
            self.n[c] = n

    def finalize(self):
        if (self.n == 0).any():
            raise ValueError("A channel has no valid pixels; cannot compute normalization statistics.")
        std = np.sqrt(self.m2 / self.n)  # population std
        return self.mean.copy(), std, self.n / np.maximum(self.total, 1.0)


def validate_stats(stats):
    """All channels must have finite mean and finite, non-zero standard deviation."""
    for key, channels in (("s1", 2), ("s2", len(stats["s2_mean"]))):
        mean = np.asarray(stats[f"{key}_mean"], dtype=np.float64)
        std = np.asarray(stats[f"{key}_std"], dtype=np.float64)
        if mean.shape != (channels,) or std.shape != (channels,):
            raise ValueError(f"{key}: expected {channels} channels, got mean{mean.shape} std{std.shape}")
        bad = ~np.isfinite(mean) | ~np.isfinite(std) | (std <= 1e-8)
        if bad.any():
            raise ValueError(
                f"Invalid normalization statistics for {key} channels {np.where(bad)[0].tolist()}: "
                f"mean={mean[bad].tolist()}, std={std[bad].tolist()} (std must be finite and > 0)."
            )


def compute_global_stats(json_path, s2_drop_band, max_samples=None, seed=0):
    """Per-channel mean/std over the training set only, using valid pixels only
    (finite and not equal to the NoData value declared in each raster band)."""
    with open(json_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    if max_samples:
        rng = random.Random(seed)
        rng.shuffle(items)
        items = items[:max_samples]
    s1_stats, s2_stats = RunningStats(2), None
    for it in tqdm(items, desc="Computing normalization statistics (train only)"):
        s1, s1_valid, _ = read_raster_valid(it["s1_path"])
        if s1.shape[0] != 2:
            raise ValueError(f"Expected 2 S1 bands, got {s1.shape[0]}: {it['s1_path']}")
        s2, s2_valid, _ = read_s2_valid(it["s2_path"], s2_drop_band)
        if s2_stats is None:
            s2_stats = RunningStats(s2.shape[0])
        s1_stats.update(s1, s1_valid)
        s2_stats.update(s2, s2_valid)
    m1, d1, f1 = s1_stats.finalize()
    m2, d2, f2 = s2_stats.finalize()
    stats = {"s1_mean": m1.tolist(), "s1_std": d1.tolist(), "s2_mean": m2.tolist(), "s2_std": d2.tolist(),
             "s1_valid_fraction": f1.tolist(), "s2_valid_fraction": f2.tolist(),
             "n_images": len(items), "meta": stats_meta(json_path, s2_drop_band, max_samples, seed)}
    validate_stats(stats)
    return stats


def normalize_arrays(s1, s1_valid, s2, s2_valid, norm="croma_stats", stats=None):
    """NumPy-only normalisation. Returns float32 arrays; invalid pixels get a neutral value
    (0.5 for the [0,1] modes, 0.0 for the z-score mode)."""
    if norm not in NORM_MODES:
        raise ValueError(f"Unknown normalization '{norm}'; choose from {NORM_MODES}")

    def per_stat(x, v, mean, std, mode):
        mean = np.asarray(mean, np.float32).reshape(-1, 1, 1)
        std = np.asarray(std, np.float32).reshape(-1, 1, 1)
        with np.errstate(invalid="ignore", over="ignore"):
            if mode == "croma_stats":
                out = np.clip((x - (mean - 2.0 * std)) / (4.0 * std), 0.0, 1.0)
                neutral = 0.5
            else:
                out = (x - mean) / std
                neutral = 0.0
        return np.where(v, out, neutral).astype(np.float32)

    def per_image(x, v):
        out = np.full(x.shape, 0.5, dtype=np.float32)
        for c in range(x.shape[0]):
            vals = x[c][v[c]]
            if vals.size < 2:
                continue
            mean = float(vals.mean())
            std = float(vals.std(ddof=1))
            lo, hi = mean - 2.0 * std, mean + 2.0 * std
            denom = max(hi - lo, 1e-6)
            ch = np.clip((x[c] - lo) / denom, 0.0, 1.0)
            out[c] = np.where(v[c], ch, 0.5)
        return out

    if norm in ("croma_stats", "global"):
        if stats is None:
            raise ValueError(f"norm='{norm}' requires training-set statistics")
        validate_stats(stats)
        a = per_stat(s1, s1_valid, stats["s1_mean"], stats["s1_std"], norm)
        b = per_stat(s2, s2_valid, stats["s2_mean"], stats["s2_std"], norm)
    else:
        a, b = per_image(s1, s1_valid), per_image(s2, s2_valid)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Normalization produced non-finite values")
    return a, b


def normalize_pair(s1_np, s2_np, norm="croma_stats", stats=None, s1_valid=None, s2_valid=None):
    """Torch wrapper around normalize_arrays. Without validity masks, finite pixels are treated as valid."""
    if s1_valid is None:
        s1_valid = np.isfinite(s1_np)
    if s2_valid is None:
        s2_valid = np.isfinite(s2_np)
    a, b = normalize_arrays(s1_np, s1_valid, s2_np, s2_valid, norm, stats)
    return torch.from_numpy(a), torch.from_numpy(b)


class FloodDataset(Dataset):
    def __init__(self, json_path, s2_drop_band=10, norm="croma_stats", stats=None, augment=False,
                 image_size=256, mask_nodata="error", input_nodata="ignore", n_s2=None):
        with open(json_path, "r", encoding="utf-8") as f:
            self.items = json.load(f)
        if norm not in NORM_MODES:
            raise ValueError(f"Unknown normalization '{norm}'; choose from {NORM_MODES}")
        if norm in ("croma_stats", "global"):
            if stats is None:
                raise ValueError(f"norm='{norm}' requires training-set statistics")
            validate_stats(stats)
        if mask_nodata not in ("error", "ignore"):
            raise ValueError("mask_nodata must be 'error' or 'ignore'")
        if input_nodata not in ("ignore", "keep"):
            raise ValueError("input_nodata must be 'ignore' or 'keep'")
        self.s2_drop_band = s2_drop_band
        self.norm = norm
        self.stats = stats
        self.augment = augment
        self.image_size = image_size
        self.mask_nodata = mask_nodata
        self.input_nodata = input_nodata
        self.n_s2 = n_s2

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        s1, s1_valid, _ = read_raster_valid(item["s1_path"])
        s2, s2_valid, _ = read_s2_valid(item["s2_path"], self.s2_drop_band)
        flood, mask_valid = read_mask_binary(item["mask_path"], mode=self.mask_nodata)

        if s1.shape[0] != 2:
            raise ValueError(f"Expected 2 S1 bands, got {s1.shape[0]}: {item['s1_path']}")
        if self.n_s2 is not None and s2.shape[0] != self.n_s2:
            raise ValueError(f"Expected {self.n_s2} S2 bands, got {s2.shape[0]}: {item['s2_path']}")
        if s1.shape[-2:] != s2.shape[-2:] or s1.shape[-2:] != flood.shape[-2:]:
            raise ValueError(f"Spatial mismatch in sample {idx}: S1={s1.shape}, S2={s2.shape}, mask={flood.shape}")
        if s1.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(f"Expected {self.image_size}x{self.image_size} chips, got {s1.shape[-2:]}: {item['s1_path']}")

        if self.input_nodata == "ignore":
            # pixels without valid S1/S2 input must not take part in the loss or the metrics
            mask_valid = mask_valid & input_valid_mask(s1_valid, s2_valid)
            flood = np.where(mask_valid, flood, 0.0).astype(np.float32)

        s1_t, s2_t = normalize_pair(s1, s2, self.norm, self.stats, s1_valid, s2_valid)
        mask = torch.from_numpy(flood).unsqueeze(0)
        valid = torch.from_numpy(mask_valid.astype(np.float32)).unsqueeze(0)

        if self.augment:  # identical geometric transform for S1, S2, mask and validity mask
            if random.random() < 0.5:
                s1_t, s2_t, mask, valid = s1_t.flip(-1), s2_t.flip(-1), mask.flip(-1), valid.flip(-1)
            if random.random() < 0.5:
                s1_t, s2_t, mask, valid = s1_t.flip(-2), s2_t.flip(-2), mask.flip(-2), valid.flip(-2)
            k = random.randint(0, 3)
            if k:
                s1_t, s2_t, mask, valid = [torch.rot90(t, k, (-2, -1)) for t in (s1_t, s2_t, mask, valid)]
        return {"s1": s1_t.contiguous(), "s2": s2_t.contiguous(),
                "mask": mask.contiguous(), "valid": valid.contiguous()}


class UNetPPFlood(nn.Module):
    """UNet++ with a MobileNetV2 encoder. Input: channel concatenation [S1 (2 bands) | S2 (12 or 13 bands)]."""
    def __init__(self, in_channels, encoder_name="mobilenet_v2", encoder_weights=None, classes=1):
        super().__init__()
        self.in_channels = int(in_channels)
        self.net = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=self.in_channels,
            classes=classes,
            activation=None,
        )

    def forward(self, s1, s2):
        return self.net(torch.cat([s1, s2], dim=1))


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets, valid=None):
        # Batch-level Dice over valid pixels (a per-image Dice is unstable for chips without flood)
        probs = torch.sigmoid(logits.float())
        targets = targets.float()
        if valid is not None:
            v = valid.float()
            probs = probs * v
            targets = targets * v
        probs = probs.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


def segmentation_loss(logits, targets, valid=None):
    """BCE + Dice. Pixels with valid == 0 (no reference label) contribute to neither term."""
    bce_map = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    if valid is None:
        bce = bce_map.mean()
    else:
        v = valid.float()
        bce = (bce_map * v).sum() / v.sum().clamp_min(1.0)
    return bce + DiceLoss()(logits, targets, valid)


@torch.no_grad()
def confusion_from_logits(logits, targets, threshold=0.5, valid=None):
    probs = torch.sigmoid(logits.float())
    preds = (probs >= threshold).bool()
    targets = targets.bool()
    ok = torch.ones_like(targets) if valid is None else valid.bool()

    tp = (preds & targets & ok).sum().item()
    fp = (preds & ~targets & ok).sum().item()
    fn = (~preds & targets & ok).sum().item()
    tn = (~preds & ~targets & ok).sum().item()

    return tp, fp, fn, tn


def metrics_from_confusion(tp, fp, fn, tn):
    eps = 1e-7

    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    acc = (tp + tn) / (tp + tn + fp + fn + eps)

    return {
        "iou": iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "acc": acc,
    }


def normalization_record(norm, stats):
    """What is stored in checkpoints: mode, human-readable formula and the training-set statistics."""
    return {"mode": norm, "formula": NORM_FORMULAS[norm], "stats": stats}


def _module_groups(model):
    return OrderedDict([
        ("encoder", model.net.encoder),
        ("decoder", model.net.decoder),
        ("segmentation_head", model.net.segmentation_head),
    ])


def parameter_report(model):
    """Parameter counts per component; every parameter of the network must be trainable."""
    rep = OrderedDict()
    for name, mod in _module_groups(model).items():
        params = list(mod.parameters())
        rep[name] = {
            "tensors": len(params),
            "trainable_tensors": sum(1 for p in params if p.requires_grad),
            "total": sum(p.numel() for p in params),
            "trainable": sum(p.numel() for p in params if p.requires_grad),
        }
    rep["model_total"] = sum(p.numel() for p in model.parameters())
    rep["model_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rep["unaccounted_parameters"] = rep["model_total"] - sum(rep[n]["total"] for n in _module_groups(model))
    problems = []
    if rep["unaccounted_parameters"] != 0:
        problems.append(f"{rep['unaccounted_parameters']} parameters belong to no encoder/decoder/head module")
    for name in _module_groups(model):
        if rep[name]["trainable"] != rep[name]["total"] or rep[name]["total"] == 0:
            problems.append(f"{name} is not fully trainable: {rep[name]['trainable']}/{rep[name]['total']}")
    if problems:
        raise RuntimeError("Parameter check failed:\n  - " + "\n  - ".join(problems))
    return rep


def print_parameter_report(rep):
    print("\nParameter report (UNet++ / MobileNetV2, all parameters trainable):")
    for name in ("encoder", "decoder", "segmentation_head"):
        r = rep[name]
        print(f"  {name:<18} total {r['total'] / 1e6:8.3f}M | trainable {r['trainable'] / 1e6:8.3f}M "
              f"({r['trainable_tensors']}/{r['tensors']} tensors)")
    pct = 100.0 * rep["model_trainable"] / max(rep["model_total"], 1)
    print(f"  {'MODEL':<18} total {rep['model_total'] / 1e6:8.3f}M | trainable {rep['model_trainable'] / 1e6:8.3f}M ({pct:.1f}%)")


def check_optimizer_coverage(model, optimizer):
    """Every trainable parameter must appear in the optimizer exactly once, and nothing else may."""
    trainable = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    seen = {}
    for gi, group in enumerate(optimizer.param_groups):
        for p in group["params"]:
            if id(p) in seen:
                raise RuntimeError(f"Parameter appears more than once in the optimizer: {trainable.get(id(p), '?')}")
            seen[id(p)] = gi
    missing = [n for pid, n in trainable.items() if pid not in seen]
    extra = [pid for pid in seen if pid not in trainable]
    if missing or extra:
        raise RuntimeError(f"Optimizer/trainable mismatch: {len(missing)} trainable tensors missing "
                           f"(e.g. {missing[:3]}), {len(extra)} non-trainable tensors present.")
    return {"param_groups": len(optimizer.param_groups), "tensors": len(seen)}


class GradFlowChecker:
    """Verifies once that finite, non-zero gradients reach the encoder, the decoder and the segmentation head.
    Call it after backward (and after scaler.unscale_ under AMP) and before clipping/stepping."""
    def __init__(self, model, max_attempts=5, strict_unused=False):
        self.groups = _module_groups(model)
        self.max_attempts = max_attempts
        self.strict_unused = strict_unused
        self.attempts = 0
        self.done = False
        self.report = None

    @torch.no_grad()
    def check(self, amp=False):
        self.attempts += 1
        report, problems, retry = OrderedDict(), [], False
        for name, mod in self.groups.items():
            named = [(n, p) for n, p in mod.named_parameters() if p.requires_grad]
            if not named:
                problems.append(f"{name}: no trainable parameters")
                continue
            missing = [n for n, p in named if p.grad is None]
            grads = [p.grad for n, p in named if p.grad is not None]
            n_nonfinite = sum(0 if bool(torch.isfinite(g).all()) else 1 for g in grads)
            gnorm = float(torch.sqrt(sum((g.detach().float() ** 2).sum() for g in grads))) if grads else 0.0
            report[name] = {"trainable_tensors": len(named), "without_grad": len(missing),
                            "nonfinite_tensors": n_nonfinite, "grad_norm": gnorm}
            if missing:
                msg = f"{name}: {len(missing)} trainable tensors received no gradient (e.g. {missing[:3]})"
                if self.strict_unused:
                    problems.append(msg)
                else:
                    print("WARNING (unused parameters, allowed):", msg)
            if n_nonfinite:
                if amp and self.attempts < self.max_attempts:
                    retry = True  # AMP overflow in early iterations: the scaler skips the step
                else:
                    problems.append(f"{name}: {n_nonfinite} tensors have non-finite gradients")
            elif gnorm == 0.0:
                problems.append(f"{name}: all gradients are exactly zero")
        if problems:
            raise RuntimeError("Gradient-flow check FAILED:\n  - " + "\n  - ".join(problems))
        if retry:
            return "retry"
        self.done = True
        self.report = report
        print("\nGradient-flow check passed (finite, non-zero gradients):")
        for name, r in report.items():
            print(f"  {name:<18} tensors {r['trainable_tensors']:>4} | grad norm {r['grad_norm']:.4e}")
        return "ok"


RESUME_CRITICAL_KEYS = ("encoder_name", "encoder_weights", "in_channels", "image_size", "s2_drop_band", "norm",
                        "encoder_lr", "decoder_lr", "weight_decay", "batch_size", "accum_steps", "warmup_steps",
                        "epochs", "clip_grad", "ema_decay", "mask_nodata", "input_nodata", "min_valid_pixels",
                        "stats_samples", "seed")


def _close(a, b):
    return np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), rtol=1e-6, atol=1e-9)


def verify_resume_compatibility(checkpoint, current_args, current_norm_record, current_schedule=None, force=False):
    """Refuse to resume when architecture / optimiser / normalisation / schedule differ from the checkpoint."""
    problems = []
    old_args = checkpoint.get("args") or {}
    cur = vars(current_args) if not isinstance(current_args, dict) else current_args
    for k in RESUME_CRITICAL_KEYS:
        if k in old_args and k in cur and old_args[k] != cur[k]:
            problems.append(f"argument '{k}': checkpoint={old_args[k]!r} current={cur[k]!r}")
    old_norm = checkpoint.get("normalization") or {}
    old_mode = old_norm.get("mode", old_norm.get("method"))
    if old_mode is not None and old_mode != current_norm_record["mode"]:
        problems.append(f"normalization mode: checkpoint={old_mode!r} current={current_norm_record['mode']!r}")
    old_stats, cur_stats = old_norm.get("stats"), current_norm_record.get("stats")
    if (old_stats is None) != (cur_stats is None):
        problems.append("normalization statistics exist in only one of checkpoint / current run")
    elif cur_stats is not None:
        for key in ("s1_mean", "s1_std", "s2_mean", "s2_std"):
            if not _close(old_stats[key], cur_stats[key]):
                problems.append(f"normalization statistic '{key}' differs from the checkpoint")
    old_sched = checkpoint.get("schedule")
    if current_schedule is not None and old_sched is not None:
        for k in ("total_steps", "warmup_steps", "accum_steps", "steps_per_epoch"):
            if k in old_sched and old_sched[k] != current_schedule.get(k):
                problems.append(f"schedule '{k}': checkpoint={old_sched[k]!r} current={current_schedule.get(k)!r}")
    if problems:
        msg = ("Resume checkpoint is not compatible with the current configuration:\n  - "
               + "\n  - ".join(problems)
               + "\nUse a fresh --out_dir, or pass --force_resume only if you understand the consequences.")
        if not force:
            raise RuntimeError(msg)
        print("WARNING (forced resume):\n" + msg)
    return problems


SWEEP_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

SELECTION_PROTOCOL = {
    "normalization_statistics": "training split only",
    "epoch_selection": "validation split only (EMA weights, best IoU over SWEEP_THRESHOLDS)",
    "threshold_selection": "validation split only (fine sweep on the selected checkpoint)",
    "test_usage": "evaluated once, after model and threshold were frozen; never used for any selection or tuning decision",
}


class ModelEMA:
    """Exponential moving average of all model weights; used for validation/test."""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.num_updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.detach().clone() for k, v in sd.items()}

    @contextlib.contextmanager
    def swap_in(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(backup)


def lr_factor(step, warmup_steps, total_steps, min_factor=0.01):
    """Multiplicative LR factor at optimizer update `step` (0-based): linear warmup then cosine decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_factor + (1.0 - min_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def resolve_warmup(warmup_steps, total_steps):
    """Warmup may never exceed half of the optimizer updates, so a cosine phase always exists."""
    requested = max(0, int(warmup_steps))
    cap = max(int(total_steps) // 2, 0)
    if requested > cap:
        print(f"Warning: warmup_steps={requested} exceeds half of the {total_steps} optimizer updates; using {cap}.")
        return cap
    return requested


def make_warmup_cosine(optimizer, warmup_steps, total_steps, min_factor=0.01):
    warmup_steps = resolve_warmup(warmup_steps, total_steps)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup_steps, total_steps, min_factor))


def train_one_epoch(model, loader, optimizer, device, scaler=None, threshold=0.5,
                    accum_steps=1, scheduler=None, ema=None, clip_grad=1.0, grad_checker=None,
                    min_valid_pixels=1):
    """One epoch. Batches with fewer than `min_valid_pixels` valid pixels are skipped before backward.
    If a gradient-accumulation group lost some batches this way, its gradients are rescaled by
    group_size / n_used_batches (so they equal the mean over the used batches); a group with no usable batch
    triggers no optimizer / scheduler / EMA update."""
    model.train()

    total_loss = 0.0
    sample_count = 0
    tp_total = fp_total = fn_total = tn_total = 0
    updates = skipped = 0
    empty_batches = 0   # batches skipped for lack of valid pixels
    empty_groups = 0    # accumulation groups without any usable batch
    pending = 0         # usable (back-propagated) batches in the current accumulation group
    trainable = [p for p in model.parameters() if p.requires_grad]
    min_valid_pixels = max(1, int(min_valid_pixels))

    n_batches = len(loader)
    pbar = tqdm(loader, desc="Train")
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(pbar):
        # size of the accumulation group this batch belongs to (the last group of an epoch may be smaller)
        group_start = (step // accum_steps) * accum_steps
        group_size = min(accum_steps, n_batches - group_start)
        is_group_end = (step + 1) % accum_steps == 0 or (step + 1) == n_batches

        # counted on the CPU tensor: no GPU synchronisation and no transfer for unusable batches
        n_valid = int((batch["valid"] > 0).sum().item()) if "valid" in batch else int(batch["mask"].numel())
        usable = n_valid >= min_valid_pixels

        if usable:
            s1 = batch["s1"].to(device, non_blocking=True)
            s2 = batch["s2"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True) if "valid" in batch else None

            if scaler is not None:
                with torch.autocast(device_type="cuda"):
                    logits = model(s1, s2)
                loss = segmentation_loss(logits.float(), mask, valid)
                scaler.scale(loss / group_size).backward()
            else:
                logits = model(s1, s2)
                loss = segmentation_loss(logits, mask, valid)
                (loss / group_size).backward()
            pending += 1
        else:
            empty_batches += 1

        if is_group_end:
            if pending == 0:
                empty_groups += 1  # nothing was back-propagated: no update at all
                optimizer.zero_grad(set_to_none=True)
            else:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                if pending < group_size:
                    rescale = group_size / pending
                    for p in trainable:
                        if p.grad is not None:
                            p.grad.mul_(rescale)
                if grad_checker is not None and not grad_checker.done:
                    grad_checker.check(amp=scaler is not None)
                if clip_grad and clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                stepped = True
                if scaler is not None:
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    # AMP lowers the loss scale when it skips a step because of inf/NaN gradients
                    stepped = scaler.get_scale() >= scale_before
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if stepped:
                    updates += 1
                    if scheduler is not None:
                        scheduler.step()
                    if ema is not None:
                        ema.update(model)
                else:
                    skipped += 1
            pending = 0

        if not usable:
            pbar.set_postfix(empty_batches=empty_batches)
            continue

        bs = s1.size(0)
        total_loss += loss.item() * bs
        sample_count += bs

        tp, fp, fn, tn = confusion_from_logits(logits.detach().float(), mask.detach(), threshold, valid)
        tp_total += tp
        fp_total += fp
        fn_total += fn
        tn_total += tn

        running_metrics = metrics_from_confusion(tp_total, fp_total, fn_total, tn_total)
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            iou=f"{running_metrics['iou']:.4f}",
            f1=f"{running_metrics['f1']:.4f}",
        )

    if empty_batches:
        print(f"Skipped {empty_batches}/{n_batches} batch(es) with fewer than {min_valid_pixels} valid pixel(s) "
              f"({empty_groups} accumulation group(s) without any usable batch).")
    if skipped:
        print(f"AMP skipped {skipped} optimizer step(s) this epoch (inf/NaN gradients); {updates} updates applied.")
    avg_loss = total_loss / max(sample_count, 1)
    avg_metrics = metrics_from_confusion(tp_total, fp_total, fn_total, tn_total)
    return avg_loss, avg_metrics


@torch.no_grad()
def evaluate_sweep(model, loader, device, thresholds, desc="Val"):
    """One forward pass over the loader; confusion matrices (valid pixels only) for several thresholds."""
    model.eval()
    total_loss = 0.0
    sample_count = 0
    acc = torch.zeros(len(thresholds), 4, device=device, dtype=torch.float64)

    for batch in tqdm(loader, desc=desc):
        if "valid" in batch and not bool((batch["valid"] > 0).any()):
            continue  # no valid pixel in this batch: contributes to neither loss nor metrics
        s1 = batch["s1"].to(device, non_blocking=True)
        s2 = batch["s2"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True) if "valid" in batch else None

        logits = model(s1, s2)
        loss = segmentation_loss(logits, mask, valid)
        bs = s1.size(0)
        total_loss += loss.item() * bs
        sample_count += bs

        probs = torch.sigmoid(logits.float())
        tgt = mask.bool()
        ok = torch.ones_like(tgt) if valid is None else valid.bool()
        for i, t in enumerate(thresholds):
            pred = probs >= t
            acc[i, 0] += (pred & tgt & ok).sum()
            acc[i, 1] += (pred & ~tgt & ok).sum()
            acc[i, 2] += (~pred & tgt & ok).sum()
            acc[i, 3] += (~pred & ~tgt & ok).sum()

    results = {t: metrics_from_confusion(*acc[i].tolist()) for i, t in enumerate(thresholds)}
    return total_loss / max(sample_count, 1), results


@torch.no_grad()
def evaluate(model, loader, device, desc="Val", threshold=0.5):
    model.eval()

    total_loss = 0.0
    sample_count = 0

    tp_total = 0
    fp_total = 0
    fn_total = 0
    tn_total = 0

    pbar = tqdm(loader, desc=desc)

    for batch in pbar:
        if "valid" in batch and not bool((batch["valid"] > 0).any()):
            continue  # no valid pixel in this batch: contributes to neither loss nor metrics
        s1 = batch["s1"].to(device, non_blocking=True)
        s2 = batch["s2"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True) if "valid" in batch else None

        logits = model(s1, s2)
        loss = segmentation_loss(logits, mask, valid)

        bs = s1.size(0)
        total_loss += loss.item() * bs
        sample_count += bs

        tp, fp, fn, tn = confusion_from_logits(logits, mask, threshold, valid)
        tp_total += tp
        fp_total += fp
        fn_total += fn
        tn_total += tn

        running_metrics = metrics_from_confusion(tp_total, fp_total, fn_total, tn_total)
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            iou=f"{running_metrics['iou']:.4f}",
            f1=f"{running_metrics['f1']:.4f}",
        )

    avg_loss = total_loss / max(sample_count, 1)
    avg_metrics = metrics_from_confusion(tp_total, fp_total, fn_total, tn_total)

    return avg_loss, avg_metrics


@torch.no_grad()
def find_best_threshold(model, loader, device, thresholds):
    """One forward pass over the loader; confusion matrices for all thresholds at once."""
    thresholds = [float(t) for t in thresholds]
    _, results = evaluate_sweep(model, loader, device, thresholds, desc="Val threshold sweep")
    best_threshold = max(results.keys(), key=lambda t: results[t]["iou"])
    return best_threshold, results


def print_metrics(prefix, loss, metrics):
    print(
        f"{prefix} | "
        f"loss={loss:.4f} | "
        f"IoU={metrics['iou']:.4f} | "
        f"F1={metrics['f1']:.4f} | "
        f"P={metrics['precision']:.4f} | "
        f"R={metrics['recall']:.4f} | "
        f"Acc={metrics['acc']:.4f}"
    )


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def make_json_safe(obj):
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    try:
        if torch.is_tensor(obj):
            if obj.numel() == 1:
                return obj.detach().cpu().item()
            return obj.detach().cpu().tolist()
    except Exception:
        pass
    return str(obj)


def save_json(path, data):
    ensure_dir(os.path.dirname(path))
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(make_json_safe(data), f, indent=2)
        f.write("\n")
    os.replace(tmp_path, path)


def write_history_csv(path, history):
    ensure_dir(os.path.dirname(path))
    fieldnames = [
        "epoch",
        "train_loss",
        "train_iou",
        "train_f1",
        "train_precision",
        "train_recall",
        "train_acc",
        "val_loss",
        "val_iou",
        "val_f1",
        "val_precision",
        "val_recall",
        "val_acc",
        "val_best_threshold",
        "val_best_iou",
    ]

    tmp_path = path + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            train_m = row["train_metrics"]
            val_m = row["val_metrics"]
            writer.writerow(
                {
                    "epoch": row["epoch"],
                    "train_loss": row["train_loss"],
                    "train_iou": train_m["iou"],
                    "train_f1": train_m["f1"],
                    "train_precision": train_m["precision"],
                    "train_recall": train_m["recall"],
                    "train_acc": train_m["acc"],
                    "val_loss": row["val_loss"],
                    "val_iou": val_m["iou"],
                    "val_f1": val_m["f1"],
                    "val_precision": val_m["precision"],
                    "val_recall": val_m["recall"],
                    "val_acc": val_m["acc"],
                    "val_best_threshold": row.get("val_best_threshold", ""),
                    "val_best_iou": row.get("val_best_iou", ""),
                }
            )
    os.replace(tmp_path, path)


def write_summary_csv(path, rows):
    ensure_dir(os.path.dirname(path))
    fieldnames = ["split", "threshold", "loss", "iou", "f1", "precision", "recall", "acc"]
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp_path, path)


def plot_history(history, out_dir):
    if not history:
        return

    ensure_dir(out_dir)
    epochs = [r["epoch"] for r in history]

    series = {
        "loss": ([r["train_loss"] for r in history], [r["val_loss"] for r in history]),
        "iou": ([r["train_metrics"]["iou"] for r in history], [r["val_metrics"]["iou"] for r in history]),
        "f1": ([r["train_metrics"]["f1"] for r in history], [r["val_metrics"]["f1"] for r in history]),
        "precision": ([r["train_metrics"]["precision"] for r in history], [r["val_metrics"]["precision"] for r in history]),
        "recall": ([r["train_metrics"]["recall"] for r in history], [r["val_metrics"]["recall"] for r in history]),
    }

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=200)
    axes = axes.flatten()

    for ax, (name, (train_values, val_values)) in zip(axes, series.items()):
        ax.plot(epochs, train_values, label="Train", linewidth=2.2)
        ax.plot(epochs, val_values, label="Validation", linewidth=2.2)
        ax.set_title(name.upper())
        ax.set_xlabel("Epoch")
        ax.set_ylabel(name)
        ax.legend(frameon=True)

    axes[-1].axis("off")
    fig.suptitle("UNet++ MobileNetV2 Training Curves", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out_dir, "training_curves_all.png"), bbox_inches="tight")
    plt.close(fig)

    for name, (train_values, val_values) in series.items():
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
        ax.plot(epochs, train_values, label="Train", linewidth=2.4)
        ax.plot(epochs, val_values, label="Validation", linewidth=2.4)
        ax.set_title(f"{name.upper()} Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(name.upper())
        ax.legend(frameon=True)
        ax.grid(True, alpha=0.35)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"curve_{name}.png"), bbox_inches="tight")
        plt.close(fig)


def plot_threshold_results(threshold_results, out_dir):
    ensure_dir(out_dir)
    thresholds = sorted(threshold_results.keys())
    metrics = ["iou", "f1", "precision", "recall"]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    for metric in metrics:
        ax.plot(
            thresholds,
            [threshold_results[t][metric] for t in thresholds],
            marker="o",
            linewidth=2.2,
            label=metric.upper(),
        )

    best_threshold = max(thresholds, key=lambda t: threshold_results[t]["iou"])
    ax.axvline(best_threshold, color="black", linestyle="--", linewidth=1.5, label=f"Best threshold = {best_threshold:.2f}")
    ax.set_title("Validation Threshold Sweep")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Metric")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "threshold_sweep.png"), bbox_inches="tight")
    plt.close(fig)


def percentile_normalize(x, low=2, high=98):
    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(x, [low, high])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def make_s2_rgb(s2):
    if s2.shape[0] >= 4:
        rgb = np.stack([s2[3], s2[2], s2[1]], axis=-1)
    elif s2.shape[0] >= 3:
        rgb = np.stack([s2[2], s2[1], s2[0]], axis=-1)
    else:
        rgb = np.repeat(s2[0][..., None], 3, axis=-1)

    channels = [percentile_normalize(rgb[..., i]) for i in range(3)]
    return np.stack(channels, axis=-1)


def make_s1_rgb(s1):
    vv = percentile_normalize(s1[0])
    vh = percentile_normalize(s1[1])
    ratio = percentile_normalize(s1[0] - s1[1])
    return np.stack([vv, vh, ratio], axis=-1)


def prepare_single_sample(item, s2_drop_band=10, norm="croma_stats", stats=None, mask_nodata="ignore", input_nodata="ignore"):
    """Raw arrays for plotting + normalised batch-of-one tensors. Mask pixels without a valid label are NaN."""
    s1_raw, s1_valid, _ = read_raster_valid(item["s1_path"])
    s2_raw, s2_valid, _ = read_s2_valid(item["s2_path"], s2_drop_band)
    flood, mask_valid = read_mask_binary(item["mask_path"], mode=mask_nodata)

    if s1_raw.shape[0] != 2:
        raise ValueError(f"Expected 2 S1 channels, got {s1_raw.shape[0]}")
    s1_tensor, s2_tensor = normalize_pair(s1_raw, s2_raw, norm, stats, s1_valid, s2_valid)
    if input_nodata == "ignore":
        mask_valid = mask_valid & input_valid_mask(s1_valid, s2_valid)
    mask = np.where(mask_valid, flood, np.nan).astype(np.float32)
    return s1_raw, s2_raw, mask, s1_tensor.unsqueeze(0), s2_tensor.unsqueeze(0)


@torch.no_grad()
def save_qualitative_predictions(model, dataset, args, device, threshold, out_dir, split_name="test", max_samples=12):
    ensure_dir(out_dir)
    model.eval()

    n = len(dataset.items)
    if n == 0 or max_samples <= 0:
        return []

    indices = np.linspace(0, n - 1, min(max_samples, n), dtype=int).tolist()
    records = []

    for rank, idx in enumerate(indices, start=1):
        item = dataset.items[idx]
        s1_raw, s2_raw, mask, s1_tensor, s2_tensor = prepare_single_sample(item, dataset.s2_drop_band, dataset.norm, dataset.stats,
                                                                                dataset.mask_nodata, dataset.input_nodata)

        s1_tensor = s1_tensor.to(device)
        s2_tensor = s2_tensor.to(device)

        logits = model(s1_tensor, s2_tensor)
        prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
        pred = (prob >= threshold).astype(np.float32)

        tp = np.logical_and(pred == 1, mask == 1)
        fp = np.logical_and(pred == 1, mask == 0)
        fn = np.logical_and(pred == 0, mask == 1)

        denom = (tp | fp | fn).sum()  # valid pixels only (invalid pixels are NaN in `mask`)
        sample_iou = float(tp.sum() / (denom + 1e-7))

        error_rgb = np.zeros((*mask.shape, 3), dtype=np.float32)
        error_rgb[..., 1] = tp.astype(np.float32)
        error_rgb[..., 0] = fp.astype(np.float32)
        error_rgb[..., 2] = fn.astype(np.float32)

        fig, axes = plt.subplots(1, 6, figsize=(18, 3.4), dpi=220)
        axes[0].imshow(make_s2_rgb(s2_raw))
        axes[0].set_title("Sentinel-2 RGB")
        axes[1].imshow(make_s1_rgb(s1_raw))
        axes[1].set_title("Sentinel-1 VV/VH")
        axes[2].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title("Reference")
        axes[3].imshow(prob, cmap="viridis", vmin=0, vmax=1)
        axes[3].set_title("Flood probability")
        axes[4].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[4].set_title(f"Prediction T={threshold:.2f}")
        axes[5].imshow(error_rgb)
        axes[5].set_title(f"Error map IoU={sample_iou:.3f}")

        for ax in axes:
            ax.axis("off")

        base = os.path.splitext(os.path.basename(item["mask_path"]))[0]
        fig.suptitle(f"{split_name.upper()} sample {rank}: {base}", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        out_path = os.path.join(out_dir, f"{split_name}_sample_{rank:02d}_{base}.png")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

        records.append(
            {
                "rank": rank,
                "dataset_index": int(idx),
                "sample_iou": sample_iou,
                "s1_path": item["s1_path"],
                "s2_path": item["s2_path"],
                "mask_path": item["mask_path"],
                "figure_path": out_path,
            }
        )

    save_json(os.path.join(out_dir, f"{split_name}_qualitative_samples.json"), records)
    return records


def save_training_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    best_val_iou,
    history,
    normalization,
    args,
    ema=None,
    epochs_no_improve=0,
    best_val_threshold=None,
    schedule=None,
):
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": ema.state_dict() if ema is not None else None,
        "ema_updates": ema.num_updates if ema is not None else 0,
        "epochs_no_improve": epochs_no_improve,
        "best_val_iou": best_val_iou,
        "best_val_threshold": best_val_threshold,
        "history": history,
        "normalization": normalization,
        "schedule": schedule,
        "args": vars(args),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            [s.detach().cpu().to(torch.uint8) for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }

    torch.save(checkpoint, path)


def load_training_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    ema=None,
    device="cuda",
    current_args=None,
    current_norm_record=None,
    current_schedule=None,
    force=False,
):
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    if current_args is not None and current_norm_record is not None:
        verify_resume_compatibility(checkpoint, current_args, current_norm_record, current_schedule, force)

    model.load_state_dict(checkpoint["model"])

    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])

    if ema is not None:
        if checkpoint.get("ema") is not None:
            ema.load_state_dict(checkpoint["ema"])
            ema.num_updates = int(checkpoint.get("ema_updates", 0))
        else:
            ema.load_state_dict(model.state_dict())

    if checkpoint.get("torch_rng_state") is not None:
        try:
            torch_state = checkpoint["torch_rng_state"]
            if torch.is_tensor(torch_state):
                torch.set_rng_state(torch_state.detach().cpu().to(torch.uint8))
            else:
                print("Warning: torch RNG state format is invalid. Skipping torch RNG restore.")
        except Exception as exc:
            print(f"Warning: Could not restore torch RNG state: {exc}")

    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
        try:
            cuda_states = checkpoint["cuda_rng_state"]

            if torch.is_tensor(cuda_states):
                cuda_states = [cuda_states]

            if isinstance(cuda_states, (list, tuple)) and all(torch.is_tensor(s) for s in cuda_states):
                cuda_states = [s.detach().cpu().to(torch.uint8) for s in cuda_states]
                torch.cuda.set_rng_state_all(cuda_states)
            else:
                print("Warning: CUDA RNG state format is invalid. Skipping CUDA RNG restore.")
        except Exception as exc:
            print(f"Warning: Could not restore CUDA RNG state: {exc}")

    if checkpoint.get("numpy_rng_state") is not None:
        np.random.set_state(checkpoint["numpy_rng_state"])

    if checkpoint.get("python_rng_state") is not None:
        random.setstate(checkpoint["python_rng_state"])

    start_epoch = checkpoint["epoch"] + 1
    best_val_iou = checkpoint.get("best_val_iou", -1.0)
    history = checkpoint.get("history", [])

    return (start_epoch, best_val_iou, history,
            int(checkpoint.get("epochs_no_improve", 0)), checkpoint.get("best_val_threshold"))


def _event_key(item, pattern):
    """Event identifier of a chip (e.g. 'Bolivia'), taken from the file names with `pattern`."""
    rx = re.compile(pattern)
    for field in ("mask_path", "s1_path", "s2_path"):
        name = os.path.splitext(os.path.basename(item[field]))[0]
        m = rx.match(name)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    return os.path.splitext(os.path.basename(item["mask_path"]))[0]


def audit_splits(train_json, val_json, test_json, out_dir, event_pattern=r"^([A-Za-z-]+)_\d+", strict_event=False):
    """Independence check of the three splits.
    - the same file (S1, S2 or mask) in two splits  -> error (direct leakage)
    - the same flood event in two splits           -> warning (spatial/temporal leakage), error with strict_event"""
    splits = {}
    for name, p in (("train", train_json), ("validation", val_json), ("test", test_json)):
        with open(p, "r", encoding="utf-8") as f:
            splits[name] = json.load(f)

    file_owner = {}
    for name, items in splits.items():
        for it in items:
            for field in ("s1_path", "s2_path", "mask_path"):
                key = os.path.normcase(os.path.abspath(it[field]))
                file_owner.setdefault(key, set()).add(name)
    shared_files = sorted(k for k, v in file_owner.items() if len(v) > 1)

    events = {name: {_event_key(it, event_pattern) for it in items} for name, items in splits.items()}
    pairs = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        pairs[f"{a}&{b}"] = sorted(events[a] & events[b])

    report = {
        "chips": {n: len(v) for n, v in splits.items()},
        "events": {n: len(v) for n, v in events.items()},
        "event_key_pattern": event_pattern,
        "shared_files": len(shared_files),
        "shared_files_examples": shared_files[:5],
        "shared_events": {k: len(v) for k, v in pairs.items()},
        "shared_events_examples": {k: v[:5] for k, v in pairs.items()},
    }
    save_json(os.path.join(out_dir, "split_audit.json"), report)

    print("\nSplit audit:", {n: f"{c} chips / {report['events'][n]} events" for n, c in report["chips"].items()})
    if shared_files:
        raise RuntimeError(f"Data leakage: {len(shared_files)} file(s) appear in more than one split, e.g. {shared_files[:3]}")
    overlapping = {k: v for k, v in pairs.items() if v}
    if overlapping:
        msg = ("Events shared between splits (event key = regex '" + event_pattern + "'): "
               + ", ".join(f"{k}: {len(v)} (e.g. {v[:3]})" for k, v in overlapping.items()))
        if strict_event:
            raise RuntimeError("Event-level leakage. " + msg)
        print("WARNING: " + msg + "\n  Chips of one event in different splits make validation/test optimistic.")
    else:
        print("No file or event is shared between train / validation / test.")
    return report


def scan_validity(json_path, s2_drop_band, split_name):
    """Pixel-level validity statistics of one split (what the loss and the metrics will actually see)."""
    with open(json_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    c = {"chips": len(items), "pixels": 0, "label_invalid": 0, "input_invalid": 0,
         "label_valid_but_input_invalid": 0, "final_valid": 0, "flood_among_final_valid": 0,
         "chips_without_valid_pixel": 0, "chips_with_any_invalid_pixel": 0}
    for it in tqdm(items, desc=f"Scan {split_name}"):
        _, s1_valid, _ = read_raster_valid(it["s1_path"])
        _, s2_valid, _ = read_s2_valid(it["s2_path"], s2_drop_band)
        flood, mask_valid = read_mask_binary(it["mask_path"], mode="ignore")
        in_valid = input_valid_mask(s1_valid, s2_valid)
        final = mask_valid & in_valid
        c["pixels"] += int(final.size)
        c["label_invalid"] += int((~mask_valid).sum())
        c["input_invalid"] += int((~in_valid).sum())
        c["label_valid_but_input_invalid"] += int((mask_valid & ~in_valid).sum())
        c["final_valid"] += int(final.sum())
        c["flood_among_final_valid"] += int((flood.astype(bool) & final).sum())
        c["chips_without_valid_pixel"] += int(final.sum() == 0)
        c["chips_with_any_invalid_pixel"] += int(not final.all())
    px = max(c["pixels"], 1)
    c["label_invalid_pct"] = 100.0 * c["label_invalid"] / px
    c["input_invalid_pct"] = 100.0 * c["input_invalid"] / px
    c["label_valid_but_input_invalid_pct"] = 100.0 * c["label_valid_but_input_invalid"] / px
    c["final_valid_pct"] = 100.0 * c["final_valid"] / px
    c["flood_pct_of_final_valid"] = 100.0 * c["flood_among_final_valid"] / max(c["final_valid"], 1)
    print(f"  {split_name:<11} chips={c['chips']} | label-invalid {c['label_invalid_pct']:.3f}% | input-invalid {c['input_invalid_pct']:.3f}% "
          f"| label-valid but input-invalid {c['label_valid_but_input_invalid_pct']:.3f}% | usable {c['final_valid_pct']:.3f}% "
          f"| flood {c['flood_pct_of_final_valid']:.2f}% | chips without valid pixel {c['chips_without_valid_pixel']}")
    return c


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--val_json", type=str, required=True)
    parser.add_argument("--test_json", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--encoder_name", type=str, default="mobilenet_v2")
    parser.add_argument("--encoder_weights", type=str, default="none", choices=["none", "imagenet"],
                        help="none = random initialisation; imagenet = ImageNet weights (downloaded on first use).")

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--encoder_lr", type=float, default=1e-3, help="Peak learning rate of the encoder.")
    parser.add_argument("--decoder_lr", type=float, default=1e-3, help="Peak learning rate of the decoder and head.")
    parser.add_argument("--weight_decay", type=float, default=0.01)

    parser.add_argument("--image_size", type=int, default=256)

    parser.add_argument("--s2_drop_band", type=int, default=10,
                        help="Zero-based Cirrus/B10 band index removed from 13-band S2 TIFFs (10 gives 12 bands, as for CROMA). -1 keeps all bands of the file.")
    parser.add_argument("--norm", type=str, default="croma_stats", choices=list(NORM_MODES),
                        help="croma_stats (default) = clip((x-(m-2s))/(4s),0,1) with TRAIN-set statistics; global = TRAIN-set z-score; croma = per-image variant.")
    parser.add_argument("--stats_samples", type=int, default=None, help="Use a random subset of train images for stats (default: all).")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True, help="Random flips/rot90 on the training set only (disable: --no-augment).")
    parser.add_argument("--no_augment", action="store_false", dest="augment", help=argparse.SUPPRESS)
    parser.add_argument("--accum_steps", type=int, default=2, help="Gradient accumulation; effective batch = batch_size * accum_steps.")
    parser.add_argument("--warmup_steps", type=int, default=300, help="Optimizer steps of linear LR warmup.")
    parser.add_argument("--clip_grad", type=float, default=1.0, help="Max grad norm (0 disables).")
    parser.add_argument("--ema_decay", type=float, default=0.999, help="EMA decay; EMA weights are used for validation and test.")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience in epochs (0 disables).")
    parser.add_argument("--mask_nodata", type=str, default="ignore", choices=["error", "ignore"],
                        help="ignore (default) = exclude non-0/1 label pixels (e.g. -1) from loss and metrics; error = masks must be strictly 0/1.")
    parser.add_argument("--input_nodata", type=str, default="ignore", choices=["ignore", "keep"],
                        help="ignore (default) = also exclude pixels with NaN/Inf/NoData in any S1 or S2 channel from loss and metrics; keep = old behaviour.")
    parser.add_argument("--min_valid_pixels", type=int, default=1,
                        help="Training batches with fewer valid pixels than this are skipped before backward (>= 1).")
    parser.add_argument("--scan_only", action="store_true",
                        help="Audit the splits (leakage) and report label/input validity statistics per split, then exit.")
    parser.add_argument("--strict_event_split", action="store_true",
                        help="Raise an error (instead of a warning) when the same flood event appears in more than one split.")
    parser.add_argument("--event_key_regex", type=str, default=r"^([A-Za-z-]+)_\d+",
                        help="Regex applied to the file names to extract the event id (default: the event name before the chip id, e.g. 'Bolivia' for Bolivia_103757_S2Hand).")
    parser.add_argument("--gradient_check", action=argparse.BooleanOptionalAction, default=True,
                        help="Verify real gradient flow into every trainable component on the first optimizer update.")
    parser.add_argument("--strict_unused_params", action="store_true",
                        help="Fail (instead of warn) when a trainable tensor receives no gradient.")
    parser.add_argument("--force_resume", action="store_true", help="Resume even if the checkpoint configuration differs (not recommended).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Mixed precision (disable: --no-amp).")
    parser.add_argument("--no_amp", action="store_false", dest="amp", help=argparse.SUPPRESS)
    parser.add_argument("--smoke_test", action="store_true", help="Build the model, run one forward/backward pass on a single sample, then exit.")

    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--auto_resume", action="store_true", default=False)
    parser.add_argument("--no_auto_resume", action="store_false", dest="auto_resume")
    parser.add_argument("--num_visual_samples", type=int, default=12)
    parser.add_argument("--save_figures", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no_save_figures", action="store_false", dest="save_figures")
    parser.add_argument("--threshold_min", type=float, default=0.30)
    parser.add_argument("--threshold_max", type=float, default=0.80)
    parser.add_argument("--threshold_step", type=float, default=0.01)
    parser.add_argument("--fixed_threshold", type=float, default=None)
    args = parser.parse_args()
    if args.image_size % 32 != 0:
        raise ValueError("image_size must be divisible by 32 (encoder downsampling factor).")
    if args.batch_size < 1 or args.accum_steps < 1 or args.epochs < 1:
        raise ValueError("batch_size, accum_steps and epochs must be >= 1.")
    if not (0.0 < args.threshold_min < args.threshold_max < 1.0) or args.threshold_step <= 0:
        raise ValueError("Require 0 < threshold_min < threshold_max < 1 and threshold_step > 0.")
    if args.fixed_threshold is not None and not (0.0 < args.fixed_threshold < 1.0):
        raise ValueError("fixed_threshold must be in (0, 1).")
    if args.num_visual_samples < 0:
        raise ValueError("num_visual_samples must be >= 0.")
    if args.min_valid_pixels < 1:
        raise ValueError("min_valid_pixels must be >= 1.")

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    print(f"\nUNet++ | encoder={args.encoder_name} | encoder weights={args.encoder_weights} | input chip size={args.image_size}")
    print("S2 handling: 13 bands -> remove zero-based band", args.s2_drop_band, "(-1 = keep all bands of the file)")

    drop_band = None if args.s2_drop_band < 0 else args.s2_drop_band

    ensure_dir(args.out_dir)
    audit_splits(args.train_json, args.val_json, args.test_json, args.out_dir,
                 event_pattern=args.event_key_regex, strict_event=args.strict_event_split)
    if args.scan_only:
        print("\nValidity scan (label = valid 0/1 pixel; input = every S1 and S2 channel finite and != NoData):")
        scan = {name: scan_validity(p, drop_band, name)
                for name, p in (("train", args.train_json), ("validation", args.val_json), ("test", args.test_json))}
        save_json(os.path.join(args.out_dir, "validity_scan.json"), scan)
        print("Saved:", os.path.join(args.out_dir, "validity_scan.json"))
        return

    stats = None
    if args.norm in ("global", "croma_stats"):
        stats_path = os.path.join(args.out_dir, "norm_stats.json")
        expected_meta = stats_meta(args.train_json, drop_band, args.stats_samples, args.seed)
        if os.path.exists(stats_path):
            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
            if stats.get("meta") != expected_meta:
                print("norm_stats.json does not match the current train split / settings -> recomputing.")
                stats = None
            else:
                print("Loaded matching global stats from", stats_path)
        if stats is None:
            stats = compute_global_stats(args.train_json, drop_band, args.stats_samples, args.seed)
            save_json(stats_path, stats)
            print("Saved global stats to", stats_path)
        validate_stats(stats)  # finite, non-zero std for every channel
        print("S1 mean/std:", stats["s1_mean"], stats["s1_std"])
        print("S2 mean:", [round(v, 2) for v in stats["s2_mean"]])
    print("Normalization:", args.norm, "| augmentation:", args.augment, "| mask NoData mode:", args.mask_nodata,
          "| input NoData mode:", args.input_nodata, "| min valid pixels/batch:", args.min_valid_pixels)
    norm_record = normalization_record(args.norm, stats)

    train_ds = FloodDataset(args.train_json, s2_drop_band=drop_band, norm=args.norm, stats=stats, augment=args.augment, image_size=args.image_size, mask_nodata=args.mask_nodata, input_nodata=args.input_nodata)
    val_ds = FloodDataset(args.val_json, s2_drop_band=drop_band, norm=args.norm, stats=stats, image_size=args.image_size, mask_nodata=args.mask_nodata, input_nodata=args.input_nodata)
    test_ds = FloodDataset(args.test_json, s2_drop_band=drop_band, norm=args.norm, stats=stats, image_size=args.image_size, mask_nodata=args.mask_nodata, input_nodata=args.input_nodata)

    n_s2 = read_s2_valid(train_ds.items[0]["s2_path"], drop_band)[0].shape[0]
    args.n_s2 = n_s2
    args.in_channels = 2 + n_s2
    train_ds.n_s2 = val_ds.n_s2 = test_ds.n_s2 = n_s2
    print(f"Model input: S1 (2 bands) + S2 ({n_s2} bands) = {args.in_channels} channels")

    # Dedicated generator: batch order and augmentation streams do not depend on how many random numbers the
    # model initialisation consumed, so runs with different networks see identical training batches.
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        drop_last=False,  # the final incomplete batch is used
    )

    if len(train_loader) == 0:
        raise ValueError("Training DataLoader is empty: the training json contains no samples.")

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model = UNetPPFlood(
        in_channels=args.in_channels,
        encoder_name=args.encoder_name,
        encoder_weights=None if args.encoder_weights == "none" else args.encoder_weights,
    )
    model = model.to(device)
    param_rep = parameter_report(model)
    print_parameter_report(param_rep)

    if args.smoke_test:
        print("\nRunning one-sample UNet++ smoke test...")
        sample = train_ds[0]
        sample_s1 = sample["s1"].unsqueeze(0).to(device)
        sample_s2 = sample["s2"].unsqueeze(0).to(device)
        model.eval()
        with torch.no_grad():
            with torch.autocast(device_type="cuda", enabled=bool(args.amp) and device.type == "cuda"):
                sample_logits = model(sample_s1, sample_s2)
        print("S1 input:", tuple(sample_s1.shape))
        print("S2 input:", tuple(sample_s2.shape))
        print("Output logits:", tuple(sample_logits.shape))
        if tuple(sample_logits.shape) != (1, 1, args.image_size, args.image_size):
            raise RuntimeError("Smoke test failed: model output has an unexpected spatial shape")
        if not torch.isfinite(sample_logits).all():
            raise RuntimeError("Smoke test failed: non-finite logits")
        print("Forward pass OK: logits finite, shape", tuple(sample_logits.shape))
        model.train()
        smoke_mask = sample["mask"].unsqueeze(0).to(device)
        smoke_valid = sample["valid"].unsqueeze(0).to(device)
        with torch.autocast(device_type="cuda", enabled=bool(args.amp) and device.type == "cuda"):
            smoke_logits = model(sample_s1, sample_s2)
        segmentation_loss(smoke_logits.float(), smoke_mask, smoke_valid).backward()
        GradFlowChecker(model, strict_unused=args.strict_unused_params).check(amp=False)
        model.zero_grad(set_to_none=True)
        print("SMOKE TEST PASSED. No training was started.")
        return

    encoder_params = list(model.net.encoder.parameters())
    decoder_params = list(model.net.decoder.parameters()) + list(model.net.segmentation_head.parameters())
    param_groups = [
        {"params": encoder_params, "lr": args.encoder_lr},
        {"params": decoder_params, "lr": args.decoder_lr},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    cov = check_optimizer_coverage(model, optimizer)
    print(f"Optimizer: AdamW with {cov['param_groups']} parameter group(s) covering {cov['tensors']} trainable tensors exactly once.")
    save_json(os.path.join(args.out_dir, "experiment_config.json"), {
        "mode": "unetpp_mobilenetv2_full_training",
        "encoder": args.encoder_name, "encoder_weights": args.encoder_weights,
        "in_channels": args.in_channels, "s2_bands": args.n_s2,
        "parameters": param_rep,
        "encoder_lr": args.encoder_lr, "decoder_lr": args.decoder_lr,
        "normalization": norm_record,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "rasterio": rasterio.__version__, "segmentation_models_pytorch": smp.__version__,
                        "cuda_available": torch.cuda.is_available()},
        "split_files_sha256": {"train": file_sha256(args.train_json), "validation": file_sha256(args.val_json),
                               "test": file_sha256(args.test_json)},
        "args": vars(args),
    })

    steps_per_epoch = math.ceil(len(train_loader) / args.accum_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = resolve_warmup(args.warmup_steps, total_steps)
    scheduler = make_warmup_cosine(optimizer, warmup_steps, total_steps)
    schedule_config = {"steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
                       "warmup_steps": warmup_steps, "accum_steps": args.accum_steps}
    ema = ModelEMA(model, args.ema_decay)
    print(f"Effective batch = {args.batch_size * args.accum_steps} | optimizer steps/epoch = {steps_per_epoch} | total = {total_steps}")

    scaler = torch.amp.GradScaler("cuda") if args.amp and device.type == "cuda" else None

    best_val_iou = -1.0
    best_val_threshold = None
    best_path = os.path.join(args.out_dir, "best_checkpoint.pth")
    latest_path = os.path.join(args.out_dir, "latest_checkpoint.pth")
    history_path = os.path.join(args.out_dir, "history.json")
    history_csv_path = os.path.join(args.out_dir, "history.csv")
    figures_dir = ensure_dir(os.path.join(args.out_dir, "figures"))
    qualitative_dir = ensure_dir(os.path.join(figures_dir, "qualitative_predictions"))

    history = []
    start_epoch = 1
    epochs_no_improve = 0

    resume_path = args.resume
    if resume_path is None and args.auto_resume and os.path.exists(latest_path):
        resume_path = latest_path

    if resume_path is not None and os.path.exists(resume_path):
        print(f"\nResuming training from: {resume_path}")
        start_epoch, best_val_iou, history, epochs_no_improve, best_val_threshold = load_training_checkpoint(
            resume_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ema=ema,
            device=device,
            current_args=args,
            current_norm_record=norm_record,
            current_schedule=schedule_config,
            force=args.force_resume,
        )
        print(f"Resumed from epoch {start_epoch - 1}")
        resume_best = os.path.join(os.path.dirname(os.path.abspath(resume_path)), os.path.basename(best_path))
        if not os.path.exists(best_path) and os.path.exists(resume_best):
            shutil.copy2(resume_best, best_path)
            print(f"Copied best checkpoint from resume directory: {resume_best}")
        print(f"Best Val IoU so far: {best_val_iou:.4f}")
    elif resume_path is not None:
        print(f"\nResume checkpoint not found: {resume_path}")
        print("Starting from scratch.")

    grad_checker = GradFlowChecker(model, strict_unused=args.strict_unused_params) if args.gradient_check else None

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler=scaler,
            threshold=0.5,
            accum_steps=args.accum_steps,
            scheduler=scheduler,
            ema=ema,
            clip_grad=args.clip_grad,
            grad_checker=grad_checker,
            min_valid_pixels=args.min_valid_pixels,
        )

        # Validation uses the EMA weights; the best epoch is chosen by IoU at the best threshold of the sweep.
        with ema.swap_in(model):
            val_loss, val_sweep = evaluate_sweep(model, val_loader, device, SWEEP_THRESHOLDS, desc="Val sweep (EMA)")
        val_metrics = val_sweep[0.5]
        epoch_thr = max(val_sweep, key=lambda t: val_sweep[t]["iou"])
        epoch_score = val_sweep[epoch_thr]["iou"]

        print_metrics("Train", train_loss, train_metrics)
        print_metrics("Val@0.5", val_loss, val_metrics)
        print(f"Val best threshold in sweep: {epoch_thr:.2f} -> IoU={epoch_score:.4f}")

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_metrics": train_metrics,
            "val_loss": val_loss,
            "val_metrics": val_metrics,
            "val_best_threshold": epoch_thr,
            "val_best_iou": epoch_score,
        }
        history.append(row)

        save_json(history_path, history)
        write_history_csv(history_csv_path, history)
        if args.save_figures:
            plot_history(history, figures_dir)

        if epoch_score > best_val_iou:
            best_val_iou = epoch_score
            best_val_threshold = epoch_thr
            epochs_no_improve = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model": ema.state_dict(),  # EMA weights
                    "val_loss": val_loss,
                    "val_metrics": val_sweep[epoch_thr],
                    "val_threshold": epoch_thr,
                    "best_val_iou": best_val_iou,
                    "normalization": norm_record,
                    "best_val_threshold": epoch_thr,
                    "model_config": {"encoder_name": args.encoder_name, "encoder_weights": args.encoder_weights,
                                     "in_channels": args.in_channels, "image_size": args.image_size},
                    "args": vars(args),
                },
                best_path,
            )
            print(f"Saved best checkpoint (EMA weights): {best_path}")

            save_json(
                os.path.join(args.out_dir, "best_validation_results.json"),
                {
                    "epoch": epoch,
                    "best_val_iou": best_val_iou,
                    "val_threshold": epoch_thr,
                    "val_loss": val_loss,
                    "val_metrics": val_sweep[epoch_thr],
                    "checkpoint_path": best_path,
                },
            )
        else:
            epochs_no_improve += 1

        save_training_checkpoint(
            latest_path,
            epoch,
            model,
            optimizer,
            scheduler,
            scaler,
            best_val_iou,
            history,
            norm_record,
            args,
            ema=ema,
            epochs_no_improve=epochs_no_improve,
            best_val_threshold=best_val_threshold,
            schedule=schedule_config,
        )
        print(f"Saved latest checkpoint: {latest_path}")

        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs (best IoU {best_val_iou:.4f}).")
            break

    print("\nLoading best checkpoint for threshold tuning and test...")
    if not os.path.exists(best_path):
        raise FileNotFoundError(f"Best checkpoint was not found: {best_path}")

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])

    if args.fixed_threshold is not None:
        thresholds = [round(float(args.fixed_threshold), 4)]
    else:
        thresholds = [
            round(float(t), 4)
            for t in np.arange(
                args.threshold_min,
                args.threshold_max + args.threshold_step * 0.5,
                args.threshold_step,
            )
        ]

    print("\nFinding best threshold on validation set...")
    best_threshold, threshold_results = find_best_threshold(
        model,
        val_loader,
        device,
        thresholds=thresholds,
    )

    print(f"\nBest validation threshold: {best_threshold:.4f}")
    for th in thresholds:
        print_metrics(f"Val@{th:.4f}", 0.0, threshold_results[th])

    if args.save_figures:
        plot_threshold_results(threshold_results, figures_dir)

    # Model (epoch) and threshold are fixed and written to disk before the test split is read.
    save_json(os.path.join(args.out_dir, "selected_model_and_threshold.json"), {
        "selected_epoch": best.get("epoch"),
        "checkpoint": best_path,
        "threshold": best_threshold,
        "val_iou_at_threshold": threshold_results[best_threshold]["iou"],
        "selection_protocol": SELECTION_PROTOCOL,
    })
    print(f"Model and threshold frozen (epoch {best.get('epoch')}, T={best_threshold:.2f}); evaluating the test split once.")

    test_loss, test_metrics = evaluate(
        model,
        test_loader,
        device,
        desc=f"Test@{best_threshold:.2f}",
        threshold=best_threshold,
    )

    print_metrics("Test ", test_loss, test_metrics)

    val_best_metrics = threshold_results[best_threshold]
    write_summary_csv(
        os.path.join(args.out_dir, "metrics_summary.csv"),
        [
            {
                "split": "validation_best_threshold",
                "threshold": best_threshold,
                "loss": "",
                "iou": val_best_metrics["iou"],
                "f1": val_best_metrics["f1"],
                "precision": val_best_metrics["precision"],
                "recall": val_best_metrics["recall"],
                "acc": val_best_metrics["acc"],
            },
            {
                "split": "test",
                "threshold": best_threshold,
                "loss": test_loss,
                "iou": test_metrics["iou"],
                "f1": test_metrics["f1"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "acc": test_metrics["acc"],
            },
        ],
    )

    qualitative_records = []
    if args.save_figures:
        qualitative_records = save_qualitative_predictions(
            model,
            test_ds,
            args,
            device,
            threshold=best_threshold,
            out_dir=qualitative_dir,
            split_name="test",
            max_samples=args.num_visual_samples,
        )

    test_result_path = os.path.join(args.out_dir, "test_results.json")
    save_json(
        test_result_path,
        {
            "selection_protocol": SELECTION_PROTOCOL,
            "test_loss": test_loss,
            "test_metrics": test_metrics,
            "best_val_iou": best_val_iou,
            "best_threshold": best_threshold,
            "validation_metrics_at_best_threshold": val_best_metrics,
            "threshold_results": {str(k): v for k, v in threshold_results.items()},
            "normalization": norm_record,
            "args": vars(args),
            "best_checkpoint": best_path,
            "latest_checkpoint": latest_path,
            "history_json": history_path,
            "history_csv": history_csv_path,
            "metrics_summary_csv": os.path.join(args.out_dir, "metrics_summary.csv"),
            "figures_dir": figures_dir,
            "qualitative_predictions": qualitative_records,
        },
    )

    print("Test results saved:", test_result_path)
    print("Metrics summary saved:", os.path.join(args.out_dir, "metrics_summary.csv"))
    print("Figures saved:", figures_dir)


if __name__ == "__main__":
    main()
