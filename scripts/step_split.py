"""Where does each stretch of training put its change: hidden layers or readout?

Tests the "direction" step of the kernel story (notes, sec:kernel-view): a slow
readout should make the optimiser move the hidden layers more. For every pair of
neighbouring checkpoints a -> b of one run, the change is split by swapping
layers between the two states,

    hidden part   = model(hidden_b, readout_a) - model(a)
    readout part  = model(hidden_a, readout_b) - model(a)
    interaction   = model(b) - model(a) - hidden part - readout part,

where "readout" is the last linear layer and "hidden" is everything else. The
split is measured on the run's own weighted loss residuals r (rows
sqrt(w_k / n_k) r_k(x_i), the same as scripts/kernel_spectrum.py) on a fixed
Sobol point set, both as the change in loss L = sum r^2 and as the size of the
change in r. Needs no training: it reads the checkpoints train.py wrote.

Checkpoints used, in order: the init (rebuilt from the weight seed, as in
kernel_spectrum.py), checkpoints/checkpoint_step*.pt up to the end of Adam
(--checkpoint-every), checkpoints/lbfgs_step*.pt (--save-at-lbfgs-steps), then
final.pt. Writes <run_dir>/step_split.json and prints it between markers
(===BEGIN_STEP_SPLIT:<run>=== ... ===END_STEP_SPLIT===) so a Colab output can be
read back.

Usage:
    python scripts/step_split.py results/pinn_models/<run> [--n-interior 2000 --n-bc 200 --n-ic 200]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kernel_spectrum import build_init, point_set  # noqa: E402
from src.pinn.losses import pde_residuals  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="Run folder with final.pt and checkpoints/.")
    p.add_argument("--n-interior", type=int, default=2000)
    p.add_argument("--n-bc", type=int, default=200)
    p.add_argument("--n-ic", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def checkpoint_list(run_dir: str, adam_steps: int) -> list[tuple[str, str, int, str]]:
    """(label, phase, step, path) in training order. step counts Adam epochs in
    the Adam phase and L-BFGS steps in the L-BFGS phase."""
    out = []
    for path in glob.glob(os.path.join(run_dir, "checkpoints", "checkpoint_step*.pt")):
        n = int(re.search(r"checkpoint_step(\d+)\.pt$", path).group(1))
        if n < adam_steps:  # later ones are L-BFGS closure counts, not steps
            out.append((f"adam{n}", "adam", n, path))
    out.sort(key=lambda c: c[2])
    lb = []
    for path in glob.glob(os.path.join(run_dir, "checkpoints", "lbfgs_step*.pt")):
        n = int(re.search(r"lbfgs_step(\d+)\.pt$", path).group(1))
        if n == 0:
            out.append((f"adam{adam_steps}", "adam", adam_steps, path))
        else:
            lb.append((f"lbfgs{n}", "lbfgs", n, path))
    out += sorted(lb, key=lambda c: c[2])
    out.append(("final", "lbfgs", -1, os.path.join(run_dir, "final.pt")))
    return out


def residual_fn(model, pts: dict, args: dict):
    """Returns r(model): the weighted residual vector on the fixed points."""
    pde = args.get("pde", "ch")
    hard = args.get("hard_ic", False)
    n_int, n_bc, n_ic = len(pts["interior"]), len(pts["bc"]), len(pts["ic"])
    w_u = math.sqrt(args.get("pde_u_weight", 1.0) / n_int)
    w_mu = math.sqrt(args.get("pde_mu_weight", 1.0) / n_int)
    w_bc = math.sqrt(args.get("bc_weight", 1.0) / n_bc)
    w_ic = None if hard else math.sqrt(
        args.get("ic_weight", 1.0) / (n_ic * float(torch.mean(pts["ic_values"] ** 2))))
    axes = torch.tensor(pts["bc_axes"], device=pts["bc"].device).unsqueeze(1)

    def r() -> torch.Tensor:
        x = pts["interior"].clone().requires_grad_(True)
        r_u, r_mu = pde_residuals(model, x, epsilon=args["epsilon"], pde=pde)
        parts = [w_u * r_u.flatten(), w_mu * r_mu.flatten()]
        xb = pts["bc"].clone().requires_grad_(True)
        out = model(xb)
        for k in range(2):
            g = torch.autograd.grad(out[:, k].sum(), xb, retain_graph=True)[0]
            parts.append(w_bc * g.gather(1, axes).flatten())
        if w_ic is not None:
            parts.append(w_ic * (model(pts["ic"])[:, 0] - pts["ic_values"][:, 0]))
        return torch.cat(parts).detach()

    return r


def main() -> None:
    opts = parse_args()
    run_dir = opts.run_dir.rstrip("/\\")
    run = os.path.basename(run_dir)
    final_path = os.path.join(run_dir, "final.pt")
    init, model, args = build_init(final_path)
    adam_steps = torch.load(final_path, map_location="cpu", weights_only=False)["adam_steps"]
    dev = torch.device(opts.device)
    model = model.to(dev)
    for p in model.parameters():
        p.requires_grad_(False)

    pts = point_set(args, opts.n_interior, opts.n_bc, opts.n_ic, opts.seed)
    pts = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in pts.items()}
    r_of = residual_fn(model, pts, args)

    readout_prefix = f"model.{len(model.model) - 1}."
    states = [("adam0", "adam", 0, {k: v.to(dev) for k, v in init.state_dict().items()})]
    for label, phase, step, path in checkpoint_list(run_dir, adam_steps):
        sd = torch.load(path, map_location=dev, weights_only=False)["model_state"]
        sd = {k: v.to(dev, torch.float64) if v.is_floating_point() else v.to(dev) for k, v in sd.items()}
        if all(torch.equal(sd[k], states[-1][3][k]) for k in sd):
            continue  # identical to the previous state (e.g. final == last lbfgs_step)
        states.append((label, phase, step, sd))
    print(f"[{run}] {len(states)} states: " + " ".join(s[0] for s in states))

    def evaluate(sd: dict) -> torch.Tensor:
        model.load_state_dict(sd)
        return r_of()

    def norm_part(a: dict, b: dict, readout: bool) -> float:
        keys = [k for k in a if k.startswith(readout_prefix) == readout and a[k].is_floating_point()]
        d = math.sqrt(sum(float(((b[k] - a[k]) ** 2).sum()) for k in keys))
        n = math.sqrt(sum(float((a[k] ** 2).sum()) for k in keys))
        return d / n if n > 0 else float("nan")

    t0 = time.perf_counter()
    intervals = []
    r_a = evaluate(states[0][3])
    for (la, pa, sa, A), (lb, pb, sb, Bs) in zip(states[:-1], states[1:]):
        hb = {k: (A[k] if k.startswith(readout_prefix) else Bs[k]) for k in A}
        rb = {k: (Bs[k] if k.startswith(readout_prefix) else A[k]) for k in A}
        r_h, r_r, r_b = evaluate(hb), evaluate(rb), evaluate(Bs)
        L_a, L_h, L_r, L_b = (float((v ** 2).sum()) for v in (r_a, r_h, r_r, r_b))
        d_h, d_r, d_b = r_h - r_a, r_r - r_a, r_b - r_a
        intervals.append({
            "from": la, "to": lb, "phase": pb,
            "L_from": L_a, "L_to": L_b,
            "dL": L_b - L_a, "dL_hidden": L_h - L_a, "dL_readout": L_r - L_a,
            "dL_interaction": (L_b - L_a) - (L_h - L_a) - (L_r - L_a),
            "dr": float(d_b.norm()), "dr_hidden": float(d_h.norm()), "dr_readout": float(d_r.norm()),
            "dr_interaction": float((d_b - d_h - d_r).norm()),
            "dw_hidden_rel": norm_part(A, Bs, readout=False), "dw_readout_rel": norm_part(A, Bs, readout=True),
        })
        r_a = r_b
    print(f"[{run}] {len(intervals)} intervals in {time.perf_counter() - t0:.0f} s")

    summary = {}
    for phase in ("adam", "lbfgs"):
        iv = [i for i in intervals if i["phase"] == phase]
        if not iv:
            continue
        dh, dr = sum(i["dr_hidden"] for i in iv), sum(i["dr_readout"] for i in iv)
        summary[phase] = {
            "n_intervals": len(iv),
            "dL": sum(i["dL"] for i in iv),
            "dL_hidden": sum(i["dL_hidden"] for i in iv),
            "dL_readout": sum(i["dL_readout"] for i in iv),
            "dL_interaction": sum(i["dL_interaction"] for i in iv),
            "hidden_share_dr": dh / (dh + dr) if dh + dr > 0 else float("nan"),
        }
        s = summary[phase]
        print(f"[{run}] {phase:5s} dL {s['dL']:.4g} = hidden {s['dL_hidden']:.4g} + readout {s['dL_readout']:.4g}"
              f" + interaction {s['dL_interaction']:.4g} | hidden share of |dr| {s['hidden_share_dr']:.3f}")

    result = {"run": run, "points": {"n_interior": opts.n_interior, "n_bc": opts.n_bc, "n_ic": opts.n_ic,
                                     "seed": opts.seed},
              "s_u": model.output_scale, "s_mu": model.output_scale_mu,
              "output_init_scale": args.get("output_init_scale", 1.0),
              "summary": summary, "intervals": intervals}
    with open(os.path.join(run_dir, "step_split.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"===BEGIN_STEP_SPLIT:{run}===")
    print(json.dumps(result))
    print("===END_STEP_SPLIT===")


if __name__ == "__main__":
    main()
