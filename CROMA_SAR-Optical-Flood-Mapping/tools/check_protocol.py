"""Verify that experiment runs were produced under the same protocol.

Reads experiment_config.json (and, when present, split_audit.json and norm_stats.json) from each run directory and
checks that

  1. the three split files (train, validation, test) are byte-identical across runs (SHA-256),
  2. the number of chips per split and the normalisation statistics are identical across runs,
  3. every argument that is not part of the experiment definition is identical across all runs, and
  4. the learning rates and the decoder width are identical across the CROMA runs.

Arguments that define an experiment (fine-tuning mode, head, encoder, pretrained weights, baseline learning rates)
and bookkeeping arguments (paths, workers, figures) are allowed to differ.

Exit status is 0 if all checks pass and 1 otherwise.

Example:
    python scripts/check_protocol.py outputs/croma_frozen_light outputs/croma_full_light outputs/croma_full_upernet \
        outputs/unetpp
"""
import argparse
import json
import sys
from pathlib import Path

EXPERIMENT_DEFINING = {"freeze_encoder", "head", "encoder_name", "encoder_weights", "croma_ckpt", "in_channels",
                       "n_s2", "strict_unused_params"}
CROMA_ONLY_MUST_MATCH = {"encoder_lr", "decoder_lr", "decoder_channels", "no_sdpa"}
BOOKKEEPING = {"out_dir", "train_json", "val_json", "test_json", "resume", "auto_resume", "force_resume",
               "num_workers", "num_visual_samples", "save_figures", "smoke_test", "scan_only", "gradient_check",
               "event_key_regex", "strict_event_split"}


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def close(a, b):
    return len(a) == len(b) and all(abs(x - y) <= 1e-9 + 1e-6 * abs(y) for x, y in zip(a, b))


def dumps(v):
    return json.dumps(v, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="run directories (the --out_dir of each run)")
    args = parser.parse_args()
    if len(args.runs) < 2:
        parser.error("give at least two run directories")

    runs = {}
    for r in args.runs:
        cfg = Path(r) / "experiment_config.json"
        if not cfg.is_file():
            print(f"ERROR: {cfg} not found")
            return 1
        opt = lambda n: read_json(Path(r) / n) if (Path(r) / n).is_file() else None  # noqa: E731
        runs[r] = {"cfg": read_json(cfg), "audit": opt("split_audit.json"), "stats": opt("norm_stats.json")}

    problems = []
    names = list(runs)

    # 1. split files
    sha = {r: d["cfg"].get("split_files_sha256") for r, d in runs.items()}
    if any(v is None for v in sha.values()):
        problems.append("split_files_sha256 missing in at least one run: split identity cannot be verified")
    else:
        for r in names[1:]:
            for split in ("train", "validation", "test"):
                if sha[r][split] != sha[names[0]][split]:
                    problems.append(f"[{r}] {split} split file differs from [{names[0]}]")

    # 2. split sizes and normalisation statistics
    audits = {r: d["audit"].get("chips") for r, d in runs.items() if d["audit"]}
    if len(audits) != len(runs):
        problems.append("split_audit.json missing in at least one run: chip counts cannot be compared")
    elif len({dumps(v) for v in audits.values()}) > 1:
        problems.append(f"chip counts per split differ between runs: {audits}")
    stats = {r: d["stats"] for r, d in runs.items() if d["stats"]}
    if len(stats) == len(runs):
        for r in names[1:]:
            for k in ("s1_mean", "s1_std", "s2_mean", "s2_std"):
                if k not in stats[r] or not close(stats[r][k], stats[names[0]][k]):
                    problems.append(f"[{r}] normalisation statistic '{k}' differs from [{names[0]}]")

    # 3. arguments shared by all experiments
    arg_sets = {r: d["cfg"].get("args", {}) for r, d in runs.items()}
    keys = set().union(*[set(a) for a in arg_sets.values()])
    shared = keys - EXPERIMENT_DEFINING - BOOKKEEPING - CROMA_ONLY_MUST_MATCH
    for key in sorted(shared):
        values = {r: a.get(key, "<absent>") for r, a in arg_sets.items()}
        if len({dumps(v) for v in values.values()}) > 1:
            problems.append(f"argument '{key}' differs between runs: {values}")

    # 4. CROMA runs: learning rates, decoder width, attention implementation
    croma = [r for r, a in arg_sets.items() if "croma_ckpt" in a]
    for key in sorted(CROMA_ONLY_MUST_MATCH):
        values = {r: arg_sets[r].get(key, "<absent>") for r in croma}
        if len({dumps(v) for v in values.values()}) > 1:
            problems.append(f"argument '{key}' differs between CROMA runs: {values}")

    print("Runs:")
    for r, d in runs.items():
        a = d["cfg"].get("args", {})
        print(f"  {r}: mode={d['cfg'].get('mode')}, head={a.get('head', '-')}, encoder_lr={a.get('encoder_lr')}, "
              f"decoder_lr={a.get('decoder_lr')}")
    print(f"Chips per split: {next(iter(audits.values())) if audits else 'n/a'}")
    if problems:
        print(f"\nFAILED: {len(problems)} difference(s) found")
        for p in problems:
            print("  -", p)
        return 1
    print("\nPASSED: split files, split sizes, normalisation statistics and all shared arguments are identical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
