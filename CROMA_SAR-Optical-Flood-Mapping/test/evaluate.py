"""Evaluation of a trained flood-segmentation model on the held-out test regions and on the hand-labelled chips.

One command evaluates one model on every evaluation set of the study and writes the complete result folder:

    <out_dir>/Test_Weak_Labels/   Region1 (India), Region2 (Mekong) and ALL, weakly labelled test chips
    <out_dir>/Test_Hand_Labels/   Region1 (India), Region2 (Mekong) and ALL, hand-labelled chips
        per_patch_metrics.csv     confusion counts and metrics of every chip
        region_summary.csv        pixel-aggregated metrics, bootstrap interval, per-chip statistics, timing
        timing_per_patch.csv      per-chip timing
    <out_dir>/evaluation_info.json   provenance: checkpoint hash, threshold, split hashes, leakage and coverage checks

The same script evaluates every model of the study (croma_frozen_light_head.py, croma_full_light_head.py,
croma_full_upernet.py and unetpp_mobilenetv2.py). The architecture, the normalisation statistics and the preprocessing
options are read from the checkpoint; the data code and the metric code of the matching training script are imported,
which guarantees that preprocessing and label handling are identical to training.

Label and input handling (identical to training, not configurable):
  * a reference pixel is valid only if its value is exactly 0 or 1; any other value (e.g. -1, 255, NaN) is excluded
    from every count (mask_nodata = ignore);
  * a pixel with NaN/Inf/NoData in any S1 or S2 channel is excluded in the same way (input_nodata = ignore);
  * a chip without any valid pixel stays in the tables (outcome "no valid reference pixels") and is counted in
    patches_without_valid_labels; it contributes no pixel to any metric.

Protocol:
  * the checkpoint must be best_checkpoint.pth (EMA weights of the epoch selected on the validation split);
  * the decision threshold is the arg-max of the validation IoU over --threshold_min..--threshold_max with step
    --threshold_step (the rule used by the training scripts), computed with the training function on --val_json,
    and it is applied unchanged to every evaluated set. No threshold is ever chosen on an evaluated set;
  * inference is fp32, without test-time augmentation, one chip at a time (the same for every model).

Run from anywhere; --data_root is the folder that contains S1Weak256/, S2Weak256/, S1OtsuLabelWeak256/ and the
hand-label folders referenced by the split files.

Example:
  python test/evaluate.py --checkpoint train/croma_full_upernet/weights/best_checkpoint.pth \\
      --data_root /path/to/data --out_dir test/results/croma_full_upernet
"""
import os
import re
import sys
import csv
import json
import math
import time
import hashlib
import argparse
import datetime
import importlib
import platform
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

MASK_NODATA = "ignore"
INPUT_NODATA = "ignore"
UNETPP_SCRIPT = "unetpp_mobilenetv2.py"
CROMA_SCRIPTS = {
    ("light", True): "croma_frozen_light_head.py",
    ("light", False): "croma_full_light_head.py",
    ("upernet", False): "croma_full_upernet.py",
}
POOLED = "ALL"
REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "splits"

WEAK_GROUP = "Test_Weak_Labels"
HAND_GROUP = "Test_Hand_Labels"
DEFAULT_REGIONS = {
    WEAK_GROUP: [("Region1", SPLITS / "Evaluate Weak Label Data" / "region1_india.json"),
                 ("Region2", SPLITS / "Evaluate Weak Label Data" / "region2_mekong.json")],
    HAND_GROUP: [("Region1", SPLITS / "Evaluate Hand Label Data" / "region1_india_hand.json"),
                 ("Region2", SPLITS / "Evaluate Hand Label Data" / "region2_mekong_hand.json")],
}

PATCH_COLUMNS = ["patch_id", "region", "index_in_region", "s1_path", "s2_path", "mask_path", "threshold", "tp", "fp",
                 "fn", "tn", "n_pixels", "gt_flood_pixels", "pred_flood_pixels", "gt_flood_frac", "pred_flood_frac",
                 "iou", "f1_dice", "precision", "recall", "accuracy", "specificity", "outcome"]
TIMING_COLUMNS = ["patch_id", "region", "index_in_region", "load_normalize_ms", "host_to_gpu_ms", "model_inference_ms",
                  "threshold_counts_ms", "total_ms"]
SUMMARY_COLUMNS = ["region", "n_patches", "patches_without_valid_labels", "threshold", "iou", "f1", "precision",
                   "recall", "accuracy", "specificity", "fpr", "fnr", "mcc", "kappa", "iou_ci95_low", "iou_ci95_high",
                   "patches_with_flood", "macro_iou_mean", "macro_iou_median", "macro_iou_p25", "macro_iou_p75",
                   "pct_patches_iou_below_0.5", "flood_free_patches", "flood_free_pct_with_false_alarm",
                   "flood_free_mean_pred_frac", "oracle_threshold_diagnostic", "oracle_iou", "gap_to_oracle_iou",
                   "global_threshold_within_0.01_of_best", "total_ms_mean", "total_ms_median", "total_ms_p95",
                   "infer_ms_mean", "infer_ms_median", "infer_ms_p95", "load_ms_mean", "load_ms_median",
                   "load_ms_p95", "throughput_patches_per_s_total", "throughput_patches_per_s_model_only"]


# ----------------------------------------------------------------------------- generic helpers
def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def clean(obj):
    """Make an object JSON-safe: numpy types become Python types and NaN/Inf become None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def fmt(x, nd=6):
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (float, np.floating)):
        return "" if not math.isfinite(float(x)) else f"{float(x):.{nd}f}"
    return x


def fmt_trim(x):
    """Per-chip ratios: six decimals without trailing zeros (0.5, 1, 0); undefined ratios are empty."""
    if x is None or not math.isfinite(float(x)):
        return ""
    text = f"{float(x):.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def write_csv(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def base_name(path):
    return re.split(r"[\\/]", str(path))[-1]


def parse_regions(specs, group):
    regions, seen = [], set()
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"Expected NAME=PATH_TO_JSON, got '{spec}'")
        name, path = (s.strip().strip('"') for s in spec.split("=", 1))
        if not name or name == POOLED or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            raise SystemExit(f"Invalid region name '{name}' (letters, digits, '.', '_', '-'; '{POOLED}' is reserved).")
        if name in seen:
            raise SystemExit(f"Duplicate region name '{name}' in {group}.")
        seen.add(name)
        regions.append((name, Path(path)))
    return regions


# ----------------------------------------------------------------------------- metrics (all from confusion counts)
def _div(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=np.broadcast_to(b > 0, out.shape))
    return out


def count_metrics(tp, fp, fn, tn):
    """Pixel-aggregated metrics from confusion counts. Undefined ratios are NaN, never 0."""
    tp, fp, fn, tn = (float(x) for x in (tp, fp, fn, tn))
    n = tp + fp + fn + tn
    spec = float(_div(tn, tn + fp))
    rec = float(_div(tp, tp + fn))
    den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 0.0))
    mcc = (tp * tn - fp * fn) / den if den > 0 else float("nan")
    if n > 0:
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
        kappa = ((tp + tn) / n - pe) / (1.0 - pe) if pe != 1.0 else float("nan")
    else:
        kappa = float("nan")
    return {"iou": float(_div(tp, tp + fp + fn)), "f1": float(_div(2 * tp, 2 * tp + fp + fn)),
            "precision": float(_div(tp, tp + fp)), "recall": rec, "accuracy": float(_div(tp + tn, n)),
            "specificity": spec, "fpr": 1.0 - spec, "fnr": 1.0 - rec, "mcc": mcc, "kappa": kappa}


def bootstrap_iou_ci(counts, n_boot, seed, alpha=0.05, block=100):
    """95% percentile interval of the pooled IoU, resampling chips with replacement."""
    counts = np.asarray(counts, dtype=np.float64)
    units = counts.shape[0]
    if units < 2 or n_boot < 1:
        return None
    rng = np.random.default_rng(seed)
    parts = []
    for start in range(0, n_boot, block):
        b = min(block, n_boot - start)
        sums = counts[rng.integers(0, units, size=(b, units))].sum(axis=1)
        parts.append(_div(sums[:, 0], sums[:, 0] + sums[:, 1] + sums[:, 2]))
    v = np.concatenate(parts)
    if not np.isfinite(v).any():
        return None
    return [float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2)))]


def chip_iou(counts):
    counts = np.asarray(counts, dtype=np.float64)
    return _div(counts[:, 0], counts[:, 0] + counts[:, 1] + counts[:, 2])


def threshold_grid(lo, hi, step):
    """Same expression as the training scripts, so that the validation thresholds are identical."""
    return [round(float(t), 4) for t in np.arange(lo, hi + step * 0.5, step)]


# ----------------------------------------------------------------------------- tables
def patch_outcome(tp, fp, fn, n_valid):
    if tp + fn > 0:
        return "flood present"
    if n_valid == 0:
        return "no valid reference pixels"
    return "flood-free: false alarm" if tp + fp > 0 else "flood-free: clean"


def patch_rows(region, items, counts, threshold):
    rows = []
    for i, it in enumerate(items):
        tp, fp, fn, tn = (int(x) for x in counts[i])
        n = tp + fp + fn + tn
        rows.append({
            "patch_id": f"{region}_{i:05d}", "region": region, "index_in_region": i,
            "s1_path": base_name(it["s1_path"]), "s2_path": base_name(it["s2_path"]),
            "mask_path": base_name(it["mask_path"]), "threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n_pixels": n, "gt_flood_pixels": tp + fn, "pred_flood_pixels": tp + fp,
            "gt_flood_frac": fmt_trim(_div(tp + fn, n)), "pred_flood_frac": fmt_trim(_div(tp + fp, n)),
            "iou": fmt_trim(_div(tp, tp + fp + fn)), "f1_dice": fmt_trim(_div(2 * tp, 2 * tp + fp + fn)),
            "precision": fmt_trim(_div(tp, tp + fp)), "recall": fmt_trim(_div(tp, tp + fn)),
            "accuracy": fmt_trim(_div(tp + tn, n)), "specificity": fmt_trim(_div(tn, tn + fp)),
            "outcome": patch_outcome(tp, fp, fn, n)})
    return rows


def timing_rows(region, times):
    return [{"patch_id": f"{region}_{i:05d}", "region": region, "index_in_region": i,
             "load_normalize_ms": fmt(float(t[0]), 3), "host_to_gpu_ms": fmt(float(t[1]), 3),
             "model_inference_ms": fmt(float(t[2]), 3), "threshold_counts_ms": fmt(float(t[3]), 3),
             "total_ms": fmt(float(t[4]), 3)} for i, t in enumerate(times)]


def summary_row(region, counts, times, sweep, sweep_grid, threshold, n_boot, seed):
    """One row of region_summary.csv from the per-chip confusion counts, timings and sensitivity counts."""
    m = count_metrics(*counts.sum(axis=0))
    iou = chip_iou(counts)
    n_valid = counts.sum(axis=1)
    reference = counts[:, 0] + counts[:, 2]
    predicted = counts[:, 0] + counts[:, 1]
    pred_frac = predicted / np.maximum(n_valid, 1)
    has_flood = reference > 0
    free = (reference == 0) & (n_valid > 0)
    ci = bootstrap_iou_ci(counts, n_boot, seed) or [float("nan"), float("nan")]

    row = {"region": region, "n_patches": int(len(counts)),
           "patches_without_valid_labels": int((n_valid == 0).sum()), "threshold": threshold}
    row.update({k: fmt(m[k]) for k in ("iou", "f1", "precision", "recall", "accuracy", "specificity", "fpr", "fnr",
                                       "mcc", "kappa")})
    row.update({"iou_ci95_low": fmt(ci[0]), "iou_ci95_high": fmt(ci[1]), "patches_with_flood": int(has_flood.sum())})
    if has_flood.any():
        v = iou[has_flood]
        row.update({"macro_iou_mean": fmt(np.nanmean(v)), "macro_iou_median": fmt(np.nanmedian(v)),
                    "macro_iou_p25": fmt(np.nanpercentile(v, 25)), "macro_iou_p75": fmt(np.nanpercentile(v, 75)),
                    "pct_patches_iou_below_0.5": fmt(100 * np.mean(v < 0.5), 2)})
    else:
        row.update({k: "" for k in ("macro_iou_mean", "macro_iou_median", "macro_iou_p25", "macro_iou_p75",
                                    "pct_patches_iou_below_0.5")})
    row["flood_free_patches"] = int(free.sum())
    row["flood_free_pct_with_false_alarm"] = fmt(100 * np.mean(predicted[free] > 0), 2) if free.any() else ""
    row["flood_free_mean_pred_frac"] = fmt(pred_frac[free].mean()) if free.any() else ""

    s_iou = _div(sweep[:, 0], sweep[:, 0] + sweep[:, 1] + sweep[:, 2])
    if np.isfinite(s_iou).any():
        best = int(np.nanargmax(s_iou))
        gap = float(s_iou[best] - m["iou"])
        row.update({"oracle_threshold_diagnostic": float(sweep_grid[best]), "oracle_iou": fmt(s_iou[best]),
                    "gap_to_oracle_iou": fmt(gap), "global_threshold_within_0.01_of_best": fmt(gap <= 0.01)})
    else:
        row.update({k: "" for k in ("oracle_threshold_diagnostic", "oracle_iou", "gap_to_oracle_iou",
                                    "global_threshold_within_0.01_of_best")})

    for prefix, col in (("total", 4), ("infer", 2), ("load", 0)):
        t = times[:, col]
        row[f"{prefix}_ms_mean"] = fmt(t.mean(), 3)
        row[f"{prefix}_ms_median"] = fmt(np.median(t), 3)
        row[f"{prefix}_ms_p95"] = fmt(np.percentile(t, 95), 3)
    row["throughput_patches_per_s_total"] = fmt(1000.0 / times[:, 4].mean(), 2)
    row["throughput_patches_per_s_model_only"] = fmt(1000.0 / times[:, 2].mean(), 2)
    return row


# ----------------------------------------------------------------------------- checkpoint, model, data
def load_train_module(path):
    """Import a training script by file path under its real module name (needed by DataLoader workers)."""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise SystemExit(f"Training script not found: {path} (use --train_script)")
    folder, stem = os.path.dirname(path), os.path.splitext(os.path.basename(path))[0]
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module(stem)


def read_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "model" not in ck:
        raise SystemExit(f"'model' weights not found in {path}.")
    if "optimizer" in ck:
        raise SystemExit(f"{path} is a resumable training checkpoint whose 'model' entry holds the raw weights, not "
                         f"the EMA weights selected on the validation split. Evaluate best_checkpoint.pth instead.")
    return ck


def find_script(name):
    hits = sorted(REPO.glob(f"train/*/{name}")) + [Path(__file__).resolve().parent / name]
    for h in hits:
        if h.is_file():
            return str(h)
    raise SystemExit(f"Training script {name} not found under {REPO / 'train'}; pass --train_script.")


def select_train_script(cfg, override):
    if override:
        return override
    if "encoder_name" in cfg:
        return find_script(UNETPP_SCRIPT)
    key = (cfg.get("head"), bool(cfg.get("freeze_encoder")))
    if key not in CROMA_SCRIPTS:
        raise SystemExit(f"No training script is registered for head={key[0]!r}, freeze_encoder={key[1]}; "
                         f"pass --train_script.")
    return find_script(CROMA_SCRIPTS[key])


def build_model(T, ck, cfg, cargs):
    image_size = int(cfg.get("image_size", cargs.get("image_size", 256)))
    if "encoder_name" in cfg:
        model = T.UNetPPFlood(in_channels=int(cfg["in_channels"]), encoder_name=cfg["encoder_name"],
                              encoder_weights=None)
        description = {"family": "unetpp", "encoder": cfg["encoder_name"], "in_channels": int(cfg["in_channels"])}
    else:
        model = T.CromaFloodSegmentation(image_size=image_size, dim=768,
                                         decoder_channels=int(cfg.get("decoder_channels", 256)),
                                         head=cfg["head"], freeze_encoder=bool(cfg.get("freeze_encoder", False)))
        description = {"family": "croma", "head": cfg["head"], "freeze_encoder": bool(cfg.get("freeze_encoder", False))}
    model.load_state_dict(ck["model"], strict=True)
    description["parameters"] = int(sum(p.numel() for p in model.parameters()))
    return model, image_size, description


def make_dataset(T, json_path, prep):
    kwargs = dict(s2_drop_band=prep["s2_drop_band"], norm=prep["norm"], stats=prep["stats"], augment=False,
                  image_size=prep["image_size"], mask_nodata=MASK_NODATA, input_nodata=INPUT_NODATA)
    if prep["n_s2"] is not None:
        kwargs["n_s2"] = prep["n_s2"]
    return T.FloodDataset(str(json_path), **kwargs)


def mask_key(item):
    return os.path.normcase(os.path.abspath(item["mask_path"]))


# ----------------------------------------------------------------------------- figures
@torch.no_grad()
def save_figure(T, model, device, item, prep, threshold, out_path, title, dpi):
    s1_raw, s2_raw, mask, s1_t, s2_t = T.prepare_single_sample(
        item, prep["s2_drop_band"], prep["norm"], prep["stats"], MASK_NODATA, INPUT_NODATA)
    prob = torch.sigmoid(model(s1_t.to(device), s2_t.to(device)).float())[0, 0].cpu().numpy()
    pred = (prob >= threshold).astype(np.float32)
    tp = (pred == 1) & (mask == 1)
    fp = (pred == 1) & (mask == 0)
    fn = (pred == 0) & (mask == 1)
    denom = int(tp.sum() + fp.sum() + fn.sum())
    iou = float(tp.sum() / denom) if denom > 0 else float("nan")
    error_map = np.zeros((*mask.shape, 3), dtype=np.float32)
    error_map[..., 0], error_map[..., 1], error_map[..., 2] = fp, tp, fn
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.4), dpi=dpi)
    axes[0].imshow(T.make_s2_rgb(s2_raw))
    axes[0].set_title("Sentinel-2 RGB")
    axes[1].imshow(T.make_s1_rgb(s1_raw))
    axes[1].set_title("Sentinel-1 VV/VH")
    axes[2].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Reference")
    axes[3].imshow(prob, cmap="viridis", vmin=0, vmax=1)
    axes[3].set_title("Flood probability")
    axes[4].imshow(pred, cmap="gray", vmin=0, vmax=1)
    axes[4].set_title(f"Prediction T={threshold:.2f}")
    axes[5].imshow(error_map)
    axes[5].set_title(f"TP green / FP red / FN blue  IoU={iou:.3f}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def figure_plan(iou, min_iou, num, draw_all, include_worst, rng):
    """[(kind, [chip indices])]. 'best', 'random' and 'all' use chips with IoU >= min_iou; 'worst' ignores it."""
    iou = np.asarray(iou, dtype=np.float64)
    defined = np.where(np.isfinite(iou))[0]
    candidates = defined[iou[defined] >= min_iou]
    candidates = candidates[np.argsort(-iou[candidates], kind="stable")]
    plan = []
    if draw_all:
        plan.append(("all", candidates.tolist()))
    elif num > 0:
        plan.append(("best", candidates[:num].tolist()))
        picked = rng.choice(candidates, size=min(num, len(candidates)), replace=False).tolist() if len(candidates) else []
        plan.append(("random", picked))
    if include_worst and num > 0:
        plan.append(("worst", defined[np.argsort(iou[defined], kind="stable")][:num].tolist()))
    return plan, int(len(candidates))


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def run_split(name, ds, model, device, threshold, sweep_t):
    """One chip at a time: confusion counts at the fixed threshold, timing, and counts over the sensitivity grid."""
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    n = len(ds.items)
    counts = np.zeros((n, 4), dtype=np.int64)
    times = np.zeros((n, 5), dtype=np.float64)
    sweep = torch.zeros(sweep_t.shape[0], 4, dtype=torch.float64, device=device)
    for i in tqdm(range(n), desc=f"Evaluating {name}"):
        t0 = time.perf_counter()
        sample = ds[i]
        t1 = time.perf_counter()
        s1 = sample["s1"].unsqueeze(0).to(device)
        s2 = sample["s2"].unsqueeze(0).to(device)
        tgt = sample["mask"].unsqueeze(0).to(device) > 0.5
        ok = sample["valid"].unsqueeze(0).to(device) > 0.5
        sync()
        t2 = time.perf_counter()
        probs = torch.sigmoid(model(s1, s2).float())
        sync()
        t3 = time.perf_counter()
        pred = probs >= threshold
        counts[i] = torch.stack([(pred & tgt & ok).sum(), (pred & ~tgt & ok).sum(),
                                 (~pred & tgt & ok).sum(), (~pred & ~tgt & ok).sum()]).cpu().numpy()
        t4 = time.perf_counter()
        times[i] = [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3, (t4 - t0) * 1e3]
        pm = probs[0, 0].unsqueeze(0) >= sweep_t
        tg, okk = tgt[0, 0].unsqueeze(0), ok[0, 0].unsqueeze(0)
        sweep += torch.stack([(pm & tg & okk).flatten(1).sum(1), (pm & ~tg & okk).flatten(1).sum(1),
                              (~pm & tg & okk).flatten(1).sum(1), (~pm & ~tg & okk).flatten(1).sum(1)], 1).double()
    return counts, times, sweep.cpu().numpy()


# ----------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained flood model on every evaluation set of the study.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--checkpoint", required=True, help="best_checkpoint.pth written by a training script.")
    p.add_argument("--out_dir", required=True, help="Result folder; Test_Weak_Labels/ and Test_Hand_Labels/ are created.")
    p.add_argument("--data_root", default=None,
                   help="Folder that contains S1Weak256/, S2Weak256/, ...; the split files use paths relative to it.")
    p.add_argument("--val_json", default=str(SPLITS / "val.json"), help="Validation split that fixes the threshold.")
    p.add_argument("--train_json", default=str(SPLITS / "train.json"), help="Training split, used only for the leakage check.")
    p.add_argument("--test_json", default=str(SPLITS / "test.json"),
                   help="Full test split, used only to check that the weak regions cover it exactly.")
    p.add_argument("--weak", action="append", default=None, metavar="REGION=JSON",
                   help="Weakly labelled test region; repeat per region (default: Region1 India, Region2 Mekong).")
    p.add_argument("--hand", action="append", default=None, metavar="REGION=JSON",
                   help="Hand-labelled region; repeat per region (default: Region1 India, Region2 Mekong).")
    p.add_argument("--skip_weak", action="store_true", help="Do not evaluate the weakly labelled regions.")
    p.add_argument("--skip_hand", action="store_true", help="Do not evaluate the hand-labelled regions.")
    p.add_argument("--train_script", default=None, help="Training script that defines the model (default: inferred).")
    p.add_argument("--threshold", type=float, default=None,
                   help="Fix the threshold manually instead of selecting it on --val_json (recorded in the report).")
    p.add_argument("--threshold_min", type=float, default=0.30)
    p.add_argument("--threshold_max", type=float, default=0.80)
    p.add_argument("--threshold_step", type=float, default=0.01)
    p.add_argument("--sweep_min", type=float, default=0.10, help="Range of the threshold-sensitivity diagnostic.")
    p.add_argument("--sweep_max", type=float, default=0.95)
    p.add_argument("--sweep_step", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=4, help="Used only for the validation threshold sweep.")
    p.add_argument("--num_workers", type=int, default=4, help="Used only for the validation threshold sweep.")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=10, help="Untimed forward passes before the timed loop.")
    p.add_argument("--num_figures", type=int, default=12, help="Figures per kind (best, random) and region; 0 disables.")
    p.add_argument("--fig_min_iou", type=float, default=0.60, help="Best/random figures use chips with IoU >= this value.")
    p.add_argument("--fig_all", action="store_true", help="Draw every chip with IoU >= --fig_min_iou.")
    p.add_argument("--fig_worst", action="store_true", help="Also draw the worst chips (diagnostic).")
    p.add_argument("--fig_dpi", type=int, default=200)
    p.add_argument("--limit", type=int, default=None, help="Debug only: use the first N chips of every region.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.threshold is None and not os.path.isfile(args.val_json):
        p.error(f"validation json not found: {args.val_json} (pass --val_json or --threshold)")
    if not (0.0 < args.threshold_min < args.threshold_max < 1.0) or args.threshold_step <= 0:
        p.error("require 0 < threshold_min < threshold_max < 1 and threshold_step > 0")
    if not (0.0 < args.sweep_min < args.sweep_max < 1.0) or args.sweep_step <= 0:
        p.error("require 0 < sweep_min < sweep_max < 1 and sweep_step > 0")
    if args.threshold is not None and not (0.0 < args.threshold < 1.0):
        p.error("--threshold must be in (0, 1)")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >= 1")
    if args.skip_weak and args.skip_hand:
        p.error("nothing to evaluate: --skip_weak and --skip_hand are both set")
    return args


def main():
    args = parse_args()

    groups = []
    if not args.skip_weak:
        groups.append((WEAK_GROUP, parse_regions(args.weak, WEAK_GROUP) if args.weak else DEFAULT_REGIONS[WEAK_GROUP]))
    if not args.skip_hand:
        groups.append((HAND_GROUP, parse_regions(args.hand, HAND_GROUP) if args.hand else DEFAULT_REGIONS[HAND_GROUP]))
    for group, regions in groups:
        for name, path in regions:
            if not path.is_file():
                raise SystemExit(f"{group}/{name}: split file not found: {path}")

    out_dir = os.path.abspath(args.out_dir)
    checkpoint_path = os.path.abspath(args.checkpoint)
    val_json = os.path.abspath(args.val_json) if os.path.isfile(args.val_json) else None
    train_json = os.path.abspath(args.train_json) if os.path.isfile(args.train_json) else None
    test_json = os.path.abspath(args.test_json) if os.path.isfile(args.test_json) else None
    groups = [(g, [(n, p.resolve()) for n, p in regions]) for g, regions in groups]
    train_script_arg = os.path.abspath(args.train_script) if args.train_script else None
    if args.data_root:
        if not os.path.isdir(args.data_root):
            raise SystemExit(f"--data_root is not a folder: {args.data_root}")
        os.chdir(args.data_root)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = read_checkpoint(checkpoint_path)
    cargs, cfg = ck.get("args") or {}, ck.get("model_config") or {}
    train_script = select_train_script(cfg, train_script_arg)
    T = load_train_module(train_script)
    T.set_seed(args.seed)

    model, image_size, description = build_model(T, ck, cfg, cargs)
    model.to(device).eval()

    drop = cargs.get("s2_drop_band", 10)
    norm_record = ck.get("normalization") or {}
    norm, stats = norm_record.get("mode"), norm_record.get("stats")
    if norm not in T.NORM_MODES:
        raise SystemExit(f"Unknown or missing normalisation mode in the checkpoint: {norm!r}")
    if norm in ("global", "croma_stats"):
        if stats is None:
            raise SystemExit("The checkpoint lacks the training-split normalisation statistics.")
        T.validate_stats(stats)
    prep = {"s2_drop_band": None if drop is None or drop < 0 else int(drop), "norm": norm, "stats": stats,
            "image_size": image_size,
            "n_s2": int(cfg["in_channels"]) - 2 if description["family"] == "unetpp" else None}
    print(f"Device: {device} | model: {description} | normalisation: {norm} | checkpoint epoch: {ck.get('epoch')}")
    print(f"Label rule: only reference values 0/1 count; pixels with invalid S1/S2 input are excluded "
          f"(mask_nodata={MASK_NODATA}, input_nodata={INPUT_NODATA}, as in training).")
    for key in ("mask_nodata", "input_nodata"):
        if key in cargs and cargs[key] != (MASK_NODATA if key == "mask_nodata" else INPUT_NODATA):
            print(f"WARNING: the model was trained with {key}={cargs[key]!r}; evaluation always uses 'ignore'.")
    if args.limit:
        print(f"WARNING: --limit {args.limit} is set; the results are NOT a complete evaluation.")

    # ---- datasets of every region of every group
    datasets, region_json = {}, {}
    for group, regions in groups:
        for name, path in regions:
            ds = make_dataset(T, path, prep)
            if args.limit:
                ds.items = ds.items[:args.limit]
            if len(ds.items) == 0:
                raise SystemExit(f"{group}/{name} contains no chips.")
            datasets[(group, name)] = ds
            region_json[(group, name)] = path
            print(f"{group} / {name}: {len(ds.items)} chips ({path.name})")

    # ---- integrity checks: leakage against the training and validation splits, overlap between sets, test coverage
    reference_sets = {}
    for label, path in (("train", train_json or cargs.get("train_json")), ("validation", val_json or cargs.get("val_json"))):
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                reference_sets[label] = {mask_key(it) for it in json.load(f)}
    keys = {key: {mask_key(it) for it in ds.items} for key, ds in datasets.items()}
    leakage = {}
    for (group, name), ks in keys.items():
        for label, ref in reference_sets.items():
            leakage[f"{group}/{name}_vs_{label}"] = len(ks & ref)
    ordered = list(keys)
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            leakage[f"{'/'.join(ordered[i])}_vs_{'/'.join(ordered[j])}"] = len(keys[ordered[i]] & keys[ordered[j]])
    print("Leakage check (identical mask paths):", leakage)
    if any(v > 0 for v in leakage.values()):
        print("WARNING: some chips appear in more than one set; see the leakage check above.")

    weak_covers_test = None
    if test_json and any(g == WEAK_GROUP for g, _ in groups) and not args.limit:
        with open(test_json, "r", encoding="utf-8") as f:
            test_keys = {mask_key(it) for it in json.load(f)}
        weak_union = set().union(*[ks for (g, _), ks in keys.items() if g == WEAK_GROUP])
        weak_covers_test = weak_union == test_keys
        print(f"The weak regions {'cover' if weak_covers_test else 'DO NOT cover'} the full test split exactly.")

    val_matches = None
    recorded_file = os.path.join(os.path.dirname(checkpoint_path), "experiment_config.json")
    if val_json and os.path.isfile(recorded_file):
        with open(recorded_file, "r", encoding="utf-8") as f:
            recorded = (json.load(f) or {}).get("split_files_sha256") or {}
        if recorded.get("validation"):
            val_matches = recorded["validation"] == sha256_file(val_json)
            if not val_matches:
                print("WARNING: --val_json differs from the validation split recorded at training time.")

    # ---- one decision threshold, fixed on the validation split with the training function
    if args.threshold is not None:
        threshold = round(float(args.threshold), 4)
        threshold_info = {"mode": "manual", "threshold": threshold}
    else:
        val_ds = make_dataset(T, val_json, prep)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                                pin_memory=device.type == "cuda", drop_last=False)
        grid = threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)
        threshold, val_results = T.find_best_threshold(model, val_loader, device, grid)
        threshold = round(float(threshold), 4)
        threshold_info = {"mode": "validation_argmax_iou", "threshold": threshold, "validation_json": os.path.basename(val_json),
                          "grid": [grid[0], grid[-1], args.threshold_step],
                          "validation_iou_at_threshold": float(val_results[threshold]["iou"]),
                          "validation_curve": {str(t): float(val_results[t]["iou"]) for t in grid}}
        if threshold in (grid[0], grid[-1]):
            print(f"WARNING: the validation optimum lies at the edge of the searched range {grid[0]}-{grid[-1]}.")
        stored = os.path.join(os.path.dirname(checkpoint_path), "selected_model_and_threshold.json")
        if os.path.isfile(stored):
            with open(stored, "r", encoding="utf-8") as f:
                stored_threshold = json.load(f).get("threshold")
            threshold_info["threshold_recorded_at_training"] = stored_threshold
            if stored_threshold is not None and abs(float(stored_threshold) - threshold) > 1e-9:
                print(f"WARNING: recomputed threshold {threshold:.2f} differs from the one recorded at training "
                      f"({stored_threshold}).")
    print(f"Decision threshold for every set: {threshold:.2f} [{threshold_info['mode']}]")

    # ---- inference
    sweep_grid = np.array(threshold_grid(args.sweep_min, args.sweep_max, args.sweep_step), dtype=np.float64)
    sweep_t = torch.tensor(sweep_grid, dtype=torch.float32, device=device).view(-1, 1, 1)
    with torch.no_grad():
        warm = next(iter(datasets.values()))[0]
        w1, w2 = warm["s1"].unsqueeze(0).to(device), warm["s2"].unsqueeze(0).to(device)
        for _ in range(max(args.warmup, 0)):
            model(w1, w2)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    raw = {key: run_split(f"{key[0]} / {key[1]}", ds, model, device, threshold, sweep_t) for key, ds in datasets.items()}

    # ---- tables, one folder per group
    summaries, outputs = {}, []
    for group, regions in groups:
        group_dir = os.path.join(out_dir, group)
        os.makedirs(group_dir, exist_ok=True)
        patches, timings, summary = [], [], []
        for name, _ in regions:
            counts, times, sweep = raw[(group, name)]
            patches += patch_rows(name, datasets[(group, name)].items, counts, threshold)
            timings += timing_rows(name, times)
            summary.append(summary_row(name, counts, times, sweep, sweep_grid, threshold, args.bootstrap, args.seed))
        if len(regions) > 1:
            parts = [raw[(group, name)] for name, _ in regions]
            summary.append(summary_row(POOLED, np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts]),
                                       sum(x[2] for x in parts), sweep_grid, threshold, args.bootstrap, args.seed))
        write_csv(os.path.join(group_dir, "per_patch_metrics.csv"), patches, PATCH_COLUMNS)
        write_csv(os.path.join(group_dir, "region_summary.csv"), summary, SUMMARY_COLUMNS)
        write_csv(os.path.join(group_dir, "timing_per_patch.csv"), timings, TIMING_COLUMNS)
        summaries[group] = summary
        outputs += [f"{group}/per_patch_metrics.csv", f"{group}/region_summary.csv", f"{group}/timing_per_patch.csv"]

    # ---- figures
    n_figures = 0
    if args.num_figures > 0 or args.fig_all:
        rng = np.random.default_rng(args.seed)
        for group, regions in groups:
            fig_dir = os.path.join(out_dir, group, "figures")
            os.makedirs(fig_dir, exist_ok=True)
            for name, _ in regions:
                ds = datasets[(group, name)]
                iou = chip_iou(raw[(group, name)][0])
                plan, n_candidates = figure_plan(iou, args.fig_min_iou, args.num_figures, args.fig_all, args.fig_worst, rng)
                print(f"[{group} / {name}] {n_candidates} of {len(ds.items)} chips have IoU >= {args.fig_min_iou:.2f}")
                for kind, ids in plan:
                    for rank, i in enumerate(tqdm(ids, desc=f"Figures {name} {kind}"), 1):
                        base = os.path.splitext(base_name(ds.items[i]["mask_path"]))[0]
                        path = os.path.join(fig_dir, f"{name}_{kind}_{rank:04d}_iou{iou[i]:.3f}_{base}.png")
                        save_figure(T, model, device, ds.items[i], prep, threshold, path,
                                    f"{name} {kind} #{rank}: {base} (IoU {iou[i]:.3f})", args.fig_dpi)
                        n_figures += 1

    # ---- provenance
    info = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "device": str(device),
                        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                        "gpu_peak_memory_gb": float(torch.cuda.max_memory_allocated() / 1024 ** 3)
                        if device.type == "cuda" else None},
        "model": description, "training_script": os.path.basename(train_script),
        "checkpoint": os.path.basename(checkpoint_path), "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_epoch": ck.get("epoch"),
        "preprocessing": {"normalisation": norm, "s2_drop_band": prep["s2_drop_band"], "image_size": image_size},
        "protocol": {
            "label_rule": "reference pixels must be exactly 0 or 1; all other values and pixels with invalid S1/S2 input "
                          "are excluded from every count (mask_nodata=ignore, input_nodata=ignore, as in training)",
            "inference": "fp32, no test-time augmentation, batch size 1 per chip",
            "threshold_rule": "arg-max validation IoU, one threshold for every set (never chosen on an evaluated set)",
            "metrics": "pixel-aggregated over valid pixels; undefined ratios are empty; bootstrap over chips",
            "chips_without_valid_pixels": "kept in the tables, contribute no pixel",
            "limit": args.limit},
        "threshold": threshold_info,
        "validation_json_matches_training_record": val_matches,
        "weak_regions_cover_test_json": weak_covers_test,
        "sets": {f"{g}/{n}": {"json": region_json[(g, n)].name, "json_sha256": sha256_file(region_json[(g, n)]),
                              "n_chips": len(datasets[(g, n)].items)} for g, n in datasets},
        "leakage_check": leakage,
        "bootstrap": {"resamples": args.bootstrap, "seed": args.seed},
        "sensitivity_grid": [float(sweep_grid[0]), float(sweep_grid[-1]), args.sweep_step],
        "n_figures": n_figures, "outputs": outputs,
    }
    with open(os.path.join(out_dir, "evaluation_info.json"), "w", encoding="utf-8") as f:
        json.dump(clean(info), f, indent=2, ensure_ascii=False)
        f.write("\n")

    # ---- console summary
    print("\n================ EVALUATION REPORT ================")
    print(f"Model: {description} | threshold {threshold:.2f} [{threshold_info['mode']}]")
    for group, _ in groups:
        print(f"\n{group}")
        for r in summaries[group]:
            print(f"  [{r['region']}] chips={r['n_patches']} (no valid labels: {r['patches_without_valid_labels']}) | "
                  f"IoU {r['iou']} [{r['iou_ci95_low']}, {r['iou_ci95_high']}] | F1 {r['f1']} | P {r['precision']} | "
                  f"R {r['recall']} | MCC {r['mcc']} | {r['total_ms_mean']} ms/chip")
    print("\nSaved to:", out_dir)


if __name__ == "__main__":
    main()
