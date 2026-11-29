"""Self-test of the training scripts and of the comparability of the experiments.

    python test_pipeline.py                                  # static checks, then runtime checks of every script
    python test_pipeline.py --module croma_full_upernet     # runtime checks of one script only
    python test_pipeline.py --croma_ckpt path/to/CROMA_base.pt   # additionally test strict pretrained loading

Static checks (no dependencies beyond the standard library) verify that the four training scripts
(croma_frozen_light_head.py, croma_full_light_head.py, croma_full_upernet.py, unetpp_mobilenetv2.py) are comparable:
shared code is identical, shared hyper-parameter defaults are equal, and no machine-specific paths remain.

Runtime checks need torch and rasterio. They use small random models (64x64 chips, CPU) and synthetic GeoTIFFs, so
neither the dataset nor a GPU is required.
"""
import os
import sys
import re
import ast
import copy
import json
import types
import argparse
import tempfile
import importlib
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(REPO, "train")
EVALUATE_PATH = os.path.join(REPO, "test", "evaluate.py")


def script_path(module_name):
    for folder in sorted(os.listdir(TRAIN_DIR)) if os.path.isdir(TRAIN_DIR) else []:
        candidate = os.path.join(TRAIN_DIR, folder, module_name + ".py")
        if os.path.isfile(candidate):
            return candidate
    raise OSError(f"{module_name}.py not found under {TRAIN_DIR}")
CROMA_MODULES = ["croma_frozen_light_head", "croma_full_light_head", "croma_full_upernet"]
UNETPP_MODULE = "unetpp_mobilenetv2"
ALL_MODULES = CROMA_MODULES + [UNETPP_MODULE]

# Names whose implementation differs between the CROMA scripts and the UNet++ script because the network or the
# number of Sentinel-2 channels differs. Every other shared function and class must be identical.
MODEL_SPECIFIC = {"FloodDataset", "GradFlowChecker", "_module_groups", "compute_global_stats", "main",
                  "parameter_report", "plot_history", "print_parameter_report", "scan_validity", "validate_stats",
                  "prepare_single_sample", "read_s2_valid", "read_s2_12bands_valid"}
# Hyper-parameters that are allowed to differ between CROMA and UNet++ (a pretrained backbone versus training from
# scratch needs different learning rates).
ALLOWED_DEFAULT_DIFFERENCES = {"--encoder_lr", "--decoder_lr"}
CROMA_ONLY_ARGS = {"--croma_ckpt", "--decoder_channels", "--no_sdpa"}
UNETPP_ONLY_ARGS = {"--encoder_name", "--encoder_weights", "--strict_unused_params"}
# Windows drive paths (a letter that is not part of a word, then ":\" and a name) and user home directories.
PERSONAL_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:\\[A-Za-z]|/home/|/Users/")


# ----------------------------------------------------------------------------- static checks
def parse_module(name):
    path = script_path(name)
    with open(path, "r", encoding="utf-8") as f:
        source = f.read()
    return source, ast.parse(source)


def top_level_definitions(tree):
    return {n.name: ast.dump(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def top_level_constants(tree):
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = ast.dump(n.value)
    return out


def cli_defaults(tree):
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args:
            first = n.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.startswith("--"):
                kw = {k.arg: ast.unparse(k.value) for k in n.keywords if k.arg}
                out[first.value] = (kw.get("default"), kw.get("action"), kw.get("choices"), kw.get("type"))
    return out


def strip_docstring(tree):
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]
    return body


def static_checks(results):
    def record(name, ok, detail=""):
        results.append(("PASS" if ok else "FAIL", name, detail))
        print(f"{results[-1][0]:<5} {name}" + (f"  [{detail}]" if detail and not ok else ""), flush=True)

    parsed = {}
    for m in ALL_MODULES:
        try:
            parsed[m] = parse_module(m)
        except (OSError, SyntaxError) as exc:
            record(f"S1 {m}: file can be parsed", False, str(exc))
    record("S1 all four training scripts parse", len(parsed) == len(ALL_MODULES))
    if len(parsed) != len(ALL_MODULES):
        return

    bad = [m for m, (src, _) in parsed.items() if any(ord(c) > 127 for c in src)]
    record("S2 scripts contain only ASCII characters", not bad, ", ".join(bad))
    bad = [(m, hit.group(0)) for m, (src, _) in parsed.items() for hit in [PERSONAL_PATH.search(src)] if hit]
    record("S3 no machine-specific paths", not bad, str(bad))

    # the three CROMA scripts differ only in the module docstring and in the HEAD / FREEZE_ENCODER constants
    def normalised(tree):
        body = copy.deepcopy(strip_docstring(tree))
        for n in body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("HEAD", "FREEZE_ENCODER"):
                n.value = ast.Constant(value=None)
        return [ast.dump(n) for n in body]

    ref = normalised(parsed[CROMA_MODULES[0]][1])
    different = [m for m in CROMA_MODULES[1:] if normalised(parsed[m][1]) != ref]
    record("S4 CROMA scripts are identical except HEAD, FREEZE_ENCODER and the docstring", not different, ", ".join(different))

    experiment = {m: {k: v for k, v in top_level_constants(parsed[m][1]).items() if k in ("HEAD", "FREEZE_ENCODER")}
                  for m in CROMA_MODULES}
    expected = {"croma_frozen_light_head": ("'light'", "True"), "croma_full_light_head": ("'light'", "False"),
                "croma_full_upernet": ("'upernet'", "False")}
    ok = True
    for m, (head, freeze) in expected.items():
        got = experiment[m]
        ok &= "value='%s'" % head.strip("'") in got.get("HEAD", "") and ("value=%s" % freeze) in got.get("FREEZE_ENCODER", "")
    record("S5 experiment definitions: frozen+light, full+light, full+UPerNet", ok, str(experiment))

    # shared implementation between CROMA and UNet++
    croma_defs = top_level_definitions(parsed[CROMA_MODULES[0]][1])
    unet_defs = top_level_definitions(parsed[UNETPP_MODULE][1])
    shared = sorted(set(croma_defs) & set(unet_defs))
    differing = sorted(n for n in shared if croma_defs[n] != unet_defs[n])
    unexpected = [n for n in differing if n not in MODEL_SPECIFIC]
    record("S6 shared training/evaluation code is identical in the UNet++ script", not unexpected,
           f"differs: {unexpected}")
    record("S6b shared code covers the loss, optimiser schedule, EMA, evaluation and checkpointing",
           all(n in shared and n not in differing for n in (
               "segmentation_loss", "DiceLoss", "train_one_epoch", "evaluate_sweep", "evaluate", "find_best_threshold",
               "ModelEMA", "lr_factor", "resolve_warmup", "make_warmup_cosine", "normalize_arrays", "read_mask_binary",
               "read_raster_valid", "input_valid_mask", "audit_splits", "save_training_checkpoint",
               "load_training_checkpoint", "metrics_from_confusion", "confusion_from_logits")))

    # module-level constants shared by both families (SWEEP_THRESHOLDS, NORM_MODES, ...)
    c_const, u_const = top_level_constants(parsed[CROMA_MODULES[0]][1]), top_level_constants(parsed[UNETPP_MODULE][1])
    diff_const = sorted(k for k in set(c_const) & set(u_const) if c_const[k] != u_const[k] and k != "RESUME_CRITICAL_KEYS")
    record("S7 shared module-level constants are equal", not diff_const, str(diff_const))
    common_keys = ("norm", "epochs", "batch_size", "accum_steps", "warmup_steps", "weight_decay", "clip_grad",
                   "ema_decay", "mask_nodata", "input_nodata", "min_valid_pixels", "image_size", "s2_drop_band", "seed")
    resume_keys = {"croma": c_const.get("RESUME_CRITICAL_KEYS", ""), "unetpp": u_const.get("RESUME_CRITICAL_KEYS", "")}
    missing = [(family, k) for family, dumped in resume_keys.items() for k in common_keys if repr(k) not in dumped]
    record("S7b resume compatibility covers every shared hyper-parameter in both families", not missing, str(missing[:4]))

    # command-line defaults
    cli = {m: cli_defaults(parsed[m][1]) for m in ALL_MODULES}
    bad = []
    for m in CROMA_MODULES[1:]:
        if cli[m] != cli[CROMA_MODULES[0]]:
            bad.append(m)
    record("S8 all CROMA scripts have identical command-line options and defaults", not bad, ", ".join(bad))
    c, u = cli[CROMA_MODULES[0]], cli[UNETPP_MODULE]
    differing_defaults = sorted(k for k in set(c) & set(u) if c[k] != u[k])
    record("S9 UNet++ shares every default with CROMA except the learning rates",
           set(differing_defaults) <= ALLOWED_DEFAULT_DIFFERENCES, f"differs: {differing_defaults}")
    only_c, only_u = set(c) - set(u), set(u) - set(c)
    record("S10 options present in only one family are the expected ones",
           only_c <= CROMA_ONLY_ARGS and only_u <= UNETPP_ONLY_ARGS, f"croma-only {sorted(only_c)}, unetpp-only {sorted(only_u)}")
    shared_options = sorted(set(c) & set(u))
    record("S11 comparable hyper-parameters exist in both families", all(
        k in shared_options for k in ("--epochs", "--batch_size", "--accum_steps", "--warmup_steps", "--weight_decay",
                                      "--clip_grad", "--ema_decay", "--patience", "--norm", "--augment", "--amp",
                                      "--mask_nodata", "--input_nodata", "--min_valid_pixels", "--seed",
                                      "--threshold_min", "--threshold_max", "--threshold_step", "--s2_drop_band",
                                      "--image_size")))

    # evaluation script
    eval_path = EVALUATE_PATH
    if os.path.isfile(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            src = f.read()
        ast.parse(src)
        record("S12 evaluate.py parses, is ASCII and has no machine-specific paths",
               all(ord(ch) < 128 for ch in src) and not PERSONAL_PATH.search(src))
        record("S13 evaluation fixes the label rule to the training rule (ignore)",
              'MASK_NODATA = "ignore"' in src and 'INPUT_NODATA = "ignore"' in src)


# ----------------------------------------------------------------------------- runtime checks
class Skip(Exception):
    pass


def runtime_checks(module_name, croma_ckpt, results):
    import numpy as np
    import torch

    sys.path.insert(0, os.path.dirname(script_path(module_name)))
    T = importlib.import_module(module_name)
    is_croma = hasattr(T, "CromaFloodSegmentation")
    head = getattr(T, "HEAD", None)
    frozen = bool(getattr(T, "FREEZE_ENCODER", False))
    torch.manual_seed(0)
    np.random.seed(0)
    S = 64
    n_s2 = 12
    tag = module_name

    def run(name, fn):
        try:
            fn()
            results.append(("PASS", f"[{tag}] {name}", ""))
        except Skip as e:
            results.append(("SKIP", f"[{tag}] {name}", str(e)))
        except Exception as e:
            results.append(("FAIL", f"[{tag}] {name}", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"))
        print(f"{results[-1][0]:<5} {results[-1][1]}" + (f"  [{results[-1][2].splitlines()[0]}]" if results[-1][2] else ""), flush=True)

    def make_model(**kw):
        if is_croma:
            kw.setdefault("freeze_encoder", False)
            return T.CromaFloodSegmentation(image_size=S, head=head, **kw)
        return T.UNetPPFlood(in_channels=2 + n_s2, encoder_name="mobilenet_v2", encoder_weights=None)

    def batch(b=2):
        return (torch.randn(b, 2, S, S), torch.randn(b, n_s2, S, S),
                (torch.rand(b, 1, S, S) > 0.7).float(), torch.ones(b, 1, S, S))

    # ---- model
    def t_init():
        m = make_model(freeze_encoder=frozen) if is_croma else make_model()
        if not is_croma:
            assert m.in_channels == 2 + n_s2
            return
        sd = m.state_dict()
        assert m.patch_size == 8 and m.num_heads == 16
        assert tuple(sd["s1_encoder.linear_input.weight"].shape) == (768, 2 * 8 * 8)
        assert tuple(sd["s2_encoder.linear_input.weight"].shape) == (768, 12 * 8 * 8)
        assert (m.s1_encoder.depth, m.s2_encoder.depth, len(m.joint_encoder.layers)) == (6, 12, 6)
        assert m.freeze_encoder is frozen
        names = {type(mod).__name__ for mod in m.modules()}
        if head == "light":
            assert "LightConvHead" in names and "UPerNetHead" not in names
        else:
            assert "UPerNetHead" in names and "PyramidPoolingModule" in names and "LightConvHead" not in names
    run("model initialisation and configuration", t_init)

    def t_pretrained():
        if not is_croma:
            raise Skip("not a CROMA model")
        if not croma_ckpt or not os.path.exists(croma_ckpt):
            raise Skip("pass --croma_ckpt to test strict loading of the pretrained weights")
        T.load_croma_pretrained(make_model(freeze_encoder=frozen), croma_ckpt)
    run("strict pretrained loading", t_pretrained)

    def t_forward():
        m = (make_model(freeze_encoder=frozen) if is_croma else make_model()).eval()
        s1, s2, _, _ = batch(2)
        with torch.no_grad():
            out = m(s1, s2)
        assert tuple(out.shape) == (2, 1, S, S), tuple(out.shape)
        assert torch.isfinite(out).all()
    run("forward pass: shape [B,1,H,W], finite logits", t_forward)

    def t_trainable_state():
        if not is_croma:
            m = make_model().train()
            s1, s2, y, v = batch(2)
            T.segmentation_loss(m(s1, s2), y, v).backward()
            chk = T.GradFlowChecker(m)
            assert chk.check(amp=False) == "ok" and chk.done
            T.parameter_report(m)
            return
        m = make_model(freeze_encoder=frozen).train()
        s1, s2, y, v = batch(2)
        T.parameter_report(m, freeze_encoder=frozen)
        fingerprint = T.encoder_fingerprint(m)
        T.segmentation_loss(m(s1, s2), y, v).backward()
        chk = T.GradFlowChecker(m, expect_encoders_trainable=not frozen)
        assert chk.check(amp=False) == "ok" and chk.done
        encoders = ("s1_encoder", "s2_encoder", "joint_encoder")
        if frozen:
            assert all(p.grad is None for n in encoders for p in getattr(m, n).parameters())
            assert all(not getattr(m, n).training for n in encoders), "frozen encoders must stay in eval mode"
            opt = torch.optim.AdamW(m.decoder.parameters(), lr=1e-2)
        else:
            assert all(chk.report[n]["grad_norm"] > 0 for n in encoders)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        opt.step()
        changed = T.encoder_fingerprint(m) != fingerprint
        assert changed is (not frozen), "encoder weights must change exactly when the encoder is trainable"
    run("trainable state: gradients reach the expected modules, encoders frozen or updated accordingly", t_trainable_state)

    def t_detects_wrong_freeze():
        if not is_croma:
            raise Skip("not a CROMA model")
        m = make_model(freeze_encoder=False).train()
        for p in m.s2_encoder.parameters():
            p.requires_grad = False
        try:
            T.parameter_report(m, freeze_encoder=False)
        except RuntimeError:
            return
        raise AssertionError("an unexpectedly frozen encoder was not detected")
    run("parameter report detects an unexpectedly frozen encoder", t_detects_wrong_freeze)

    def t_optimizer():
        m = make_model(freeze_encoder=False) if is_croma else make_model()
        if is_croma:
            enc = [p for n in ("s1_encoder", "s2_encoder", "joint_encoder") for p in getattr(m, n).parameters()]
            rest = list(m.decoder.parameters())
        else:
            enc = list(m.net.encoder.parameters())
            rest = list(m.net.decoder.parameters()) + list(m.net.segmentation_head.parameters())
        opt = torch.optim.AdamW([{"params": enc, "lr": 5e-6}, {"params": rest, "lr": 1e-4}], weight_decay=0.01)
        assert T.check_optimizer_coverage(m, opt)["tensors"] == len([p for p in m.parameters() if p.requires_grad])
        bad = torch.optim.AdamW([{"params": enc}, {"params": enc[:1]}], lr=1e-4)
        try:
            T.check_optimizer_coverage(m, bad)
        except RuntimeError:
            return
        raise AssertionError("duplicate or missing parameters were not detected")
    run("optimiser contains every trainable parameter exactly once", t_optimizer)

    # ---- data
    stats = {"s1_mean": [-11.0, -18.0], "s1_std": [4.5, 5.2], "s2_mean": [1500.0] * n_s2, "s2_std": [400.0] * n_s2}

    def t_norm():
        s1 = np.random.randn(2, S, S).astype(np.float32) * 5 - 11
        s2 = np.random.randn(n_s2, S, S).astype(np.float32) * 400 + 1500
        v1, v2 = np.ones_like(s1, bool), np.ones_like(s2, bool)
        s1[0, :4, :4] = -9999.0
        v1[0, :4, :4] = False
        s2[:, 8:10, 8:10] = np.nan
        v2[:, 8:10, 8:10] = False
        a, b = T.normalize_arrays(s1, v1, s2, v2, "croma_stats", stats)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert a.min() >= 0 and a.max() <= 1 and b.min() >= 0 and b.max() <= 1
        assert np.allclose(a[0, :4, :4], 0.5) and np.allclose(b[:, 8:10, 8:10], 0.5)
    run("normalisation: finite, in [0,1], invalid pixels -> 0.5", t_norm)

    def t_label_rules():
        import rasterio
        from rasterio.transform import from_origin
        tmp = tempfile.mkdtemp()

        def write(path, arr, nodata):
            arr = np.asarray(arr, dtype=np.float32)
            arr = arr[None] if arr.ndim == 2 else arr
            with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                               dtype="float32", nodata=nodata, crs="EPSG:4326",
                               transform=from_origin(0, 1, 1 / S, 1 / S)) as dst:
                dst.write(arr)

        items = []
        for i in range(3):
            s1 = np.random.randn(2, S, S) * 4 - 12
            s2 = np.random.randn(13, S, S) * 300 + 1500
            s1[0, :3, :3] = -9999.0          # 9 pixels without S1 input
            s2[:, 5:8, 5:8] = -9999.0        # 9 pixels without S2 input
            m = (np.random.rand(S, S) > 0.7).astype(np.float32)
            paths = {k: os.path.join(tmp, f"{k}_{i}.tif") for k in ("s1", "s2", "m")}
            write(paths["s1"], s1, -9999.0)
            write(paths["s2"], s2, -9999.0)
            write(paths["m"], m, None)
            items.append({"s1_path": paths["s1"], "s2_path": paths["s2"], "mask_path": paths["m"]})
        jp = os.path.join(tmp, "train.json")
        json.dump(items, open(jp, "w"))
        st = T.compute_global_stats(jp, 10)
        assert -40 < st["s1_mean"][0] < 0, "NoData sentinel leaked into the S1 statistics"
        assert all(500 < mu < 3000 for mu in st["s2_mean"]), "NoData sentinel leaked into the S2 statistics"
        ds = T.FloodDataset(jp, s2_drop_band=10, norm="croma_stats", stats=st, image_size=S,
                            mask_nodata="ignore", input_nodata="ignore")
        s = ds[0]
        assert s["s1"].shape == (2, S, S) and s["s2"].shape == (12, S, S)
        assert torch.allclose(s["s1"][0, :3, :3], torch.tensor(0.5)) and torch.allclose(s["s2"][:, 5:8, 5:8], torch.tensor(0.5))
        assert int(s["valid"].sum()) == S * S - 18, "pixels without valid input must be excluded"
        keep = T.FloodDataset(jp, s2_drop_band=10, norm="croma_stats", stats=st, image_size=S,
                              mask_nodata="ignore", input_nodata="keep")
        assert int(keep[0]["valid"].sum()) == S * S, "input_nodata=keep must not exclude input pixels"

        # labels other than 0/1 (here 255 and -1) are excluded, strict mode refuses them
        bad = np.zeros((S, S), np.float32)
        bad[:4, :4] = 255
        bad[10:12, 10:12] = -1
        bad[20, 20] = 1
        write(items[0]["mask_path"], bad, 255.0)
        strict = T.FloodDataset(jp, s2_drop_band=10, norm="croma_stats", stats=st, image_size=S, mask_nodata="error")
        try:
            strict[0]
            raise AssertionError("strict mask mode did not refuse labels 255 and -1")
        except ValueError:
            pass
        ds2 = T.FloodDataset(jp, s2_drop_band=10, norm="croma_stats", stats=st, image_size=S,
                             mask_nodata="ignore", input_nodata="ignore", augment=True)
        s = ds2[0]
        invalid = np.zeros((S, S), bool)
        invalid[:4, :4] = True
        invalid[10:12, 10:12] = True
        invalid[:3, :3] = True
        invalid[5:8, 5:8] = True
        assert int(s["valid"].sum()) == S * S - int(invalid.sum()), "labels other than 0/1 must be excluded"
        assert float(s["mask"].sum()) <= 1.0, "excluded labels must not count as flood"
    run("label rules: only 0/1 are valid, others (255, -1, NoData input) are excluded; strict mode refuses", t_label_rules)

    def t_loss_valid():
        torch.manual_seed(1)
        logits = torch.randn(2, 1, S, S)
        y = (torch.rand(2, 1, S, S) > 0.5).float()
        valid = torch.ones_like(y)
        valid[:, :, :16, :] = 0
        l1 = T.segmentation_loss(logits, y, valid)
        logits2, y2 = logits.clone(), y.clone()
        logits2[:, :, :16, :] = 50.0
        y2[:, :, :16, :] = 1 - y2[:, :, :16, :]
        assert torch.allclose(l1, T.segmentation_loss(logits2, y2, valid), atol=1e-6), "loss depends on invalid pixels"
        assert T.confusion_from_logits(logits, y, 0.5, valid) == T.confusion_from_logits(logits2, y2, 0.5, valid)
        assert sum(T.confusion_from_logits(logits, y, 0.5, valid)) == int(valid.sum())
    run("loss and metrics ignore invalid pixels", t_loss_valid)

    # ---- optimisation
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2 + n_s2, 1, 1)

        def forward(self, s1, s2):
            return self.conv(torch.cat([s1, s2], 1))

    def tiny_batches(n, valid_fn=None):
        out = []
        for k in range(n):
            valid = torch.ones(2, 1, 8, 8) if valid_fn is None else valid_fn(k)
            out.append({"s1": torch.randn(2, 2, 8, 8), "s2": torch.randn(2, n_s2, 8, 8),
                        "mask": (torch.rand(2, 1, 8, 8) > 0.5).float(), "valid": valid})
        return out

    def group_gradient_step(ref, group, lr):
        grads = None
        for b in group:
            loss = T.segmentation_loss(ref(b["s1"], b["s2"]), b["mask"], b["valid"])
            g = torch.autograd.grad(loss, list(ref.parameters()))
            grads = g if grads is None else [x + y for x, y in zip(grads, g)]
        with torch.no_grad():
            for p, g in zip(ref.parameters(), grads):
                p -= lr * g / len(group)

    def t_accum():
        torch.manual_seed(3)
        model = Tiny()
        ref = copy.deepcopy(model)
        batches = tiny_batches(5)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        T.train_one_epoch(model, batches, opt, "cpu", scaler=None, accum_steps=2, scheduler=None, ema=None, clip_grad=0.0)
        for start in range(0, 5, 2):
            group_gradient_step(ref, batches[start:start + 2], 0.1)
        for p, q in zip(model.parameters(), ref.parameters()):
            assert torch.allclose(p, q, atol=1e-6), "accumulated update differs from the per-group mean gradient"
    run("gradient accumulation (incomplete final group divided by its own size)", t_accum)

    def t_empty_batches():
        torch.manual_seed(4)
        model = Tiny()
        ref = copy.deepcopy(model)
        empty = lambda k: torch.zeros(2, 1, 8, 8) if k in (1, 2, 3) else torch.ones(2, 1, 8, 8)
        batches = tiny_batches(6, empty)           # groups [0,1] [2,3] [4,5]: usable [0] [] [4,5]
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        sched = T.make_warmup_cosine(opt, 0, 100)
        ema = T.ModelEMA(model, 0.9)
        T.train_one_epoch(model, batches, opt, "cpu", scaler=None, accum_steps=2, scheduler=sched, ema=ema, clip_grad=0.0)
        group_gradient_step(ref, [batches[0]], 0.1)
        group_gradient_step(ref, [batches[4], batches[5]], 0.1)
        for p, q in zip(model.parameters(), ref.parameters()):
            assert torch.allclose(p, q, atol=1e-6), "batches without valid pixels must be skipped and groups rescaled"
        assert sched.last_epoch == 2 and ema.num_updates == 2, "a group without usable batch must not update anything"
    run("batches without valid pixels are skipped; a group without usable batch makes no update", t_empty_batches)

    def t_scheduler():
        model = Tiny()
        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        sch = T.make_warmup_cosine(opt, 300, 10)
        lrs = []
        for _ in range(10):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sch.step()
        assert max(lrs) <= 1.0 + 1e-9 and min(lrs) > 0 and lrs[-1] < max(lrs), lrs
        assert T.resolve_warmup(300, 10) <= 5
        assert abs(T.lr_factor(4999, 300, 5000) - 0.01) < 1e-3
    run("scheduler: warmup never exceeds half of the updates; cosine reached", t_scheduler)

    def t_amp_skip():
        class FakeScaler:
            def __init__(self, skips):
                self.skips, self.n, self.scale_value, self._skip = list(skips), 0, 1024.0, False

            def scale(self, loss):
                return loss

            def unscale_(self, opt):
                pass

            def get_scale(self):
                return self.scale_value

            def step(self, opt):
                self._skip = self.skips[self.n]
                self.n += 1
                if not self._skip:
                    opt.step()

            def update(self):
                if self._skip:
                    self.scale_value *= 0.5
        model = Tiny()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        sch = T.make_warmup_cosine(opt, 0, 100)
        ema = T.ModelEMA(model, 0.9)
        T.train_one_epoch(model, tiny_batches(6), opt, "cpu", scaler=FakeScaler([True, False, False]), accum_steps=2,
                          scheduler=sch, ema=ema, clip_grad=0.0)
        assert sch.last_epoch == 2 and ema.num_updates == 2, (sch.last_epoch, ema.num_updates)
    run("AMP-skipped optimiser steps do not advance the scheduler or the EMA", t_amp_skip)

    def t_checkpoint():
        norm_rec = T.normalization_record("croma_stats", {**stats})
        a = types.SimpleNamespace(head=head, freeze_encoder=frozen, norm="croma_stats", epochs=15, batch_size=4,
                                  accum_steps=2, warmup_steps=300, image_size=S, decoder_channels=256, s2_drop_band=10,
                                  encoder_lr=5e-6, decoder_lr=1e-4, weight_decay=0.01, clip_grad=1.0, ema_decay=0.999,
                                  mask_nodata="ignore", input_nodata="ignore", min_valid_pixels=1, stats_samples=None, seed=42)
        sched_cfg = {"steps_per_epoch": 10, "total_steps": 150, "warmup_steps": 5, "accum_steps": 2}
        m1 = Tiny()
        o1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
        s1_ = T.make_warmup_cosine(o1, 5, 150)
        e1 = T.ModelEMA(m1, 0.99)
        T.train_one_epoch(m1, tiny_batches(4), o1, "cpu", accum_steps=2, scheduler=s1_, ema=e1, clip_grad=0.0)
        path = os.path.join(tempfile.mkdtemp(), "latest.pth")
        T.save_training_checkpoint(path, 3, m1, o1, s1_, None, 0.9, [{"epoch": 1}], norm_rec, a, ema=e1,
                                   epochs_no_improve=2, best_val_threshold=0.45, schedule=sched_cfg)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("model", "ema", "optimizer", "scheduler", "scaler", "epoch", "best_val_iou", "best_val_threshold",
                    "normalization", "torch_rng_state", "numpy_rng_state", "python_rng_state", "args", "schedule"):
            assert key in ck, f"checkpoint lacks '{key}'"
        m2 = Tiny()
        o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
        s2_ = T.make_warmup_cosine(o2, 5, 150)
        e2 = T.ModelEMA(m2, 0.99)
        out = T.load_training_checkpoint(path, m2, o2, s2_, None, e2, device="cpu", current_args=a,
                                         current_norm_record=norm_rec, current_schedule=sched_cfg)
        assert out[0] == 4 and abs(out[1] - 0.9) < 1e-12 and out[3] == 2 and out[4] == 0.45
        assert e2.num_updates == e1.num_updates and s2_.last_epoch == s1_.last_epoch
        for p, q in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p, q)
        refused = 0
        for change in ({"epochs": 99}, {"mask_nodata": "error"}, {"freeze_encoder": not frozen} if is_croma else {"encoder_lr": 1.0}):
            b = types.SimpleNamespace(**{**vars(a), **change})
            try:
                T.load_training_checkpoint(path, Tiny(), None, None, None, None, device="cpu", current_args=b,
                                           current_norm_record=norm_rec, current_schedule=sched_cfg)
            except RuntimeError:
                refused += 1
        assert refused == 3, "an incompatible resume was not refused"
    run("checkpoint save/resume (model, EMA, optimiser, scheduler, RNG, normalisation) and refusal of incompatible resume", t_checkpoint)


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", default=None, choices=ALL_MODULES, help="Run the runtime checks for one script only.")
    ap.add_argument("--croma_ckpt", default=None, help="Path of CROMA_base.pt (optional, enables the strict-loading test).")
    ap.add_argument("--static_only", action="store_true", help="Skip the runtime checks.")
    args = ap.parse_args()

    results = []
    print("Static checks")
    static_checks(results)

    if not args.static_only:
        try:
            import torch  # noqa: F401
            import rasterio  # noqa: F401
        except ImportError as exc:
            print(f"\nRuntime checks skipped: {exc}")
            results.append(("SKIP", "runtime checks", f"missing dependency: {exc}"))
        else:
            for module_name in ([args.module] if args.module else ALL_MODULES):
                print(f"\nRuntime checks: {module_name}")
                runtime_checks(module_name, args.croma_ckpt, results)

    counts = {k: sum(1 for r in results if r[0] == k) for k in ("PASS", "FAIL", "SKIP")}
    print(f"\nSUMMARY: {counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
    for status, name, msg in results:
        if status in ("FAIL", "SKIP") and msg:
            print(f"\n[{status}] {name}\n{msg}")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
