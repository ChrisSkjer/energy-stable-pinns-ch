"""Is the kernel learned during training aimed at the error that is left?

Tests the "useful direction" claim of the kernel story (notes, sec:scale-summary):
the scaled runs end with more usable kernel directions, but do those directions
point where the error is, and so speed up training?

At every saved state t of a run, with e_t the run's weighted residual vector
(the same rows sqrt(w_k / n_k) r_k(x_i) as scripts/kernel_spectrum.py, so the
loss is |e_t|^2 on the fixed point set) and K = J J^T the gradient-flow kernel,

    aim(K, e) = (e^T K e / |e|^2) / (tr K / n)

is the rate at which gradient flow shrinks e, relative to the kernel's average
eigenvalue: 1 for a direction that is typical for K, above 1 when e lies in the
fast directions. It is trace-normalised, so it compares across output scales,
across states and across runs. The test is

    gain_t = aim(K_t, e_t) / aim(K_0, e_t),

the same error through the kernel learned so far and through the initial
kernel. gain > 1: training has turned the kernel towards the current error.
This is conservative: e_t is what training left behind, so it is biased towards
the slow directions of the kernels the run used, which favours K_0.

Computed for the full kernel (what the run trains with), the feature kernel
(readout Jacobian / s, the Gram matrix of the last hidden features; changes only
through the hidden weights, and is free of s) and the hidden part. Also the
share of e_t in the top-k eigenvectors of K_t and K_0.

States used: init (rebuilt from the weight seed), checkpoints/checkpoint_step*.pt
up to the end of Adam, checkpoints/lbfgs_step*.pt, final.pt, as in
scripts/step_split.py. With no checkpoints it does init and final only. Writes
<run_dir>/kernel_alignment.json and prints it between markers
(===BEGIN_KERNEL_ALIGN:<run>=== ... ===END_KERNEL_ALIGN===) so a Colab output can
be read back.

Usage:
    python scripts/kernel_alignment.py results/pinn_models/<run> [--max-states 30]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kernel_spectrum import build_init, jacobian, point_set  # noqa: E402
from step_split import checkpoint_list  # noqa: E402

TOP_K = (10, 50)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="Run folder with final.pt and (optionally) checkpoints/.")
    p.add_argument("--n-interior", type=int, default=0, help="Interior points (default 500 in 2D, 300 in 1D).")
    p.add_argument("--n-bc", type=int, default=0, help="Boundary points (default 80 in 2D, 40 in 1D).")
    p.add_argument("--n-ic", type=int, default=0, help="IC points for soft-IC runs (default 100 in 2D, 60 in 1D).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-states", type=int, default=0,
                   help="Keep at most this many states (init and final always kept; 0 = all).")
    return p.parse_args()


def aim(K: torch.Tensor, e: torch.Tensor) -> float:
    return float((e @ K @ e) / (e @ e) / (torch.trace(K) / K.shape[0]))


def top_share(K: torch.Tensor, e: torch.Tensor) -> dict:
    lam, V = torch.linalg.eigh(K)
    V = V.flip(1)
    p = (V.T @ e) ** 2
    p = p / p.sum()
    return {f"top{k}": float(p[:k].sum()) for k in TOP_K}


def kernels(R: dict) -> dict:
    return {"full": R["K_hidden"] + R["K_readout"], "feature": R["K_feature"], "hidden": R["K_hidden"]}


def thin(states: list, n: int) -> list:
    """Keep n states spread evenly over the list, first and last included."""
    if n <= 0 or len(states) <= n:
        return states
    idx = sorted({round(i * (len(states) - 1) / (n - 1)) for i in range(n)})
    return [states[i] for i in idx]


def main() -> None:
    opts = parse_args()
    run_dir = opts.run_dir.rstrip("/\\")
    run = os.path.basename(run_dir)
    final_path = os.path.join(run_dir, "final.pt")
    init, model, args = build_init(final_path)
    adam_steps = torch.load(final_path, map_location="cpu", weights_only=False)["adam_steps"]
    for p in model.parameters():
        p.requires_grad_(True)

    dim = args.get("dim", 2)
    pts = point_set(args, opts.n_interior or (500 if dim == 2 else 300), opts.n_bc or (80 if dim == 2 else 40),
                    opts.n_ic or (100 if dim == 2 else 60), opts.seed)

    states = [("adam0", "adam", 0, None)]
    ckpts = [c for c in checkpoint_list(run_dir, adam_steps) if os.path.exists(c[3])]
    states += thin(ckpts, opts.max_states - 1 if opts.max_states else 0)
    print(f"[{run}] {len(states)} states: " + " ".join(s[0] for s in states))

    t0 = time.perf_counter()
    R0 = jacobian(init, pts, args)
    K0 = kernels(R0)
    rows = []
    prev = None
    for label, phase, step, path in states:
        if path is None:
            R = R0
        else:
            sd = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
            sd = {k: v.double() if v.is_floating_point() else v for k, v in sd.items()}
            if prev is not None and all(torch.equal(sd[k], prev[k]) for k in sd):
                continue  # identical to the previous state (e.g. final == last lbfgs_step)
            prev = sd
            model.load_state_dict(sd)
            R = jacobian(model, pts, args)
        e = R["r"]
        Kt = kernels(R)
        row = {"state": label, "phase": phase, "step": step, "loss_on_points": float(e @ e)}
        for name in ("full", "feature", "hidden"):
            a_t, a_0 = aim(Kt[name], e), aim(K0[name], e)
            row[name] = {"aim_t": a_t, "aim_0": a_0, "gain": a_t / a_0,
                         "top_t": top_share(Kt[name], e), "top_0": top_share(K0[name], e)}
        rows.append(row)
        f, h = row["full"], row["feature"]
        print(f"[{run}] {label:>9s} loss {row['loss_on_points']:.3g} | full aim {f['aim_t']:.3g} vs K0 "
              f"{f['aim_0']:.3g} gain {f['gain']:.2f} | feature aim {h['aim_t']:.3g} vs K0 {h['aim_0']:.3g} "
              f"gain {h['gain']:.2f} | top10 share {f['top_t']['top10']:.2f} vs {f['top_0']['top10']:.2f}",
              flush=True)
    print(f"[{run}] {len(rows)} states in {time.perf_counter() - t0:.0f} s")

    result = {"run": run, "points": {"n_interior": len(pts["interior"]), "n_bc": len(pts["bc"]),
                                     "n_ic": len(pts["ic"]), "seed": opts.seed, "rows": len(R0["r"])},
              "s_u": init.output_scale, "s_mu": init.output_scale_mu,
              "output_init_scale": args.get("output_init_scale", 1.0), "states": rows}
    with open(os.path.join(run_dir, "kernel_alignment.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"===BEGIN_KERNEL_ALIGN:{run}===")
    print(json.dumps(result))
    print("===END_KERNEL_ALIGN===")


if __name__ == "__main__":
    main()
