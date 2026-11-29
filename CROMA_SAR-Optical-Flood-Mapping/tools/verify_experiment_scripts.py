"""Static check that the four experiment scripts implement one common protocol.

1. The three CROMA scripts must be identical after removing the module docstring and the two experiment-definition
   constants (HEAD, FREEZE_ENCODER).
2. Between the CROMA scripts and the UNet++ baseline, every function and class they have in common must be identical,
   except for a short list of components that are model-specific by construction.
3. Every command-line argument they have in common must have the same default, except for the arguments listed in
   ALLOWED_DEFAULT_DIFFERENCES (learning rates of the baseline).

Exit status is 0 if all checks pass and 1 otherwise.

Example:
    python scripts/verify_experiment_scripts.py
"""
import ast
import hashlib
import sys
from pathlib import Path

TRAIN = Path(__file__).resolve().parents[1] / "train"
CROMA = ["croma_frozen_light_head.py", "croma_full_light_head.py", "croma_full_upernet.py"]
BASELINE = "unetpp_mobilenetv2.py"
DEFINITION_CONSTANTS = {"HEAD", "FREEZE_ENCODER"}

# Components that differ between a CROMA script and the baseline only because the networks differ (band counts,
# parameter groups, report layout, plot title). Anything else that differs is reported as an error.
MODEL_SPECIFIC = {"FloodDataset", "GradFlowChecker", "_module_groups", "compute_global_stats", "main",
                  "parameter_report", "print_parameter_report", "plot_history", "prepare_single_sample",
                  "scan_validity", "validate_stats"}
# Arguments whose defaults legitimately differ: baseline learning rates (trained from scratch), architecture options.
ALLOWED_DEFAULT_DIFFERENCES = {"--encoder_lr", "--decoder_lr"}


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def strip_docstrings(node):
    for x in ast.walk(node):
        if isinstance(x, (ast.Module, ast.FunctionDef, ast.ClassDef)) and x.body:
            first = x.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
                    and isinstance(first.value.value, str):
                x.body = x.body[1:] or [ast.Pass()]
    return node


def digest(node):
    return hashlib.sha256(ast.dump(strip_docstrings(node)).encode()).hexdigest()


def normalized_module(tree):
    tree = strip_docstrings(tree)
    tree.body = [n for n in tree.body
                 if not (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                         and n.targets[0].id in DEFINITION_CONSTANTS)]
    return digest(tree)


def definitions(tree):
    return {n.name: digest(ast.parse(ast.get_source_segment(SOURCES[id(tree)], n)).body[0])
            for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def arguments(tree):
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument":
            names = [a.value for a in n.args if isinstance(a, ast.Constant) and str(a.value).startswith("--")]
            if names:
                out[names[0]] = {k.arg: ast.unparse(k.value) for k in n.keywords
                                 if k.arg in ("default", "action", "required", "choices", "type")}
    return out


SOURCES = {}


def locate(name):
    hits = sorted(TRAIN.glob(f"*/{name}"))
    if not hits:
        raise SystemExit(f"{name} not found under {TRAIN}")
    return hits[0]


def load(name):
    path = locate(name)
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    SOURCES[id(tree)] = text
    return tree


def main():
    problems = []
    croma = {n: load(n) for n in CROMA}
    base = load(BASELINE)

    ref_name = CROMA[0]
    ref = normalized_module(ast.parse(SOURCES[id(croma[ref_name])]))
    for n in CROMA[1:]:
        if normalized_module(ast.parse(SOURCES[id(croma[n])])) != ref:
            problems.append(f"{n} differs from {ref_name} beyond HEAD / FREEZE_ENCODER and the module docstring")
    print(f"CROMA scripts identical except HEAD / FREEZE_ENCODER and docstring: "
          f"{'yes' if not problems else 'NO'}")

    c_defs, b_defs = definitions(croma[ref_name]), definitions(base)
    common = sorted(set(c_defs) & set(b_defs))
    differing = [n for n in common if c_defs[n] != b_defs[n]]
    unexpected = [n for n in differing if n not in MODEL_SPECIFIC]
    for n in unexpected:
        problems.append(f"'{n}' differs between the CROMA scripts and {BASELINE} but is not model-specific")
    print(f"Shared functions/classes: {len(common)}; identical: {len(common) - len(differing)}; "
          f"model-specific differences: {sorted(set(differing) & MODEL_SPECIFIC)}")

    c_args, b_args = arguments(croma[ref_name]), arguments(base)
    shared_args = sorted(set(c_args) & set(b_args))
    arg_diff = [a for a in shared_args if c_args[a] != b_args[a] and a not in ALLOWED_DEFAULT_DIFFERENCES]
    for a in arg_diff:
        problems.append(f"argument {a}: CROMA {c_args[a]} vs baseline {b_args[a]}")
    print(f"Shared command-line arguments: {len(shared_args)}; with different definition: "
          f"{sorted(a for a in shared_args if c_args[a] != b_args[a])}")

    if problems:
        print(f"\nFAILED: {len(problems)} problem(s)")
        for p in problems:
            print("  -", p)
        return 1
    print("\nPASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
