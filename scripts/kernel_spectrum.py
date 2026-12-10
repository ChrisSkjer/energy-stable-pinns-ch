"""Tangent-kernel spectrum of a trained PINN at its initialisation and at the end.

Tests step 4 of the kernel story in the research notes (sec:kernel-view): does
training change the kernel K = J J^T, and do the directions that were slow at
the start become faster? Needs no training: the init is rebuilt from the run's
weight seed (the same torch.manual_seed + PINN(...) sequence as train.py), the
end state is final.pt.

Rows of J are the weighted loss residuals on a fixed point set,

    rows = sqrt(w_k / n_k) * r_k(x_i),   loss ~ sum(rows^2),

so K is the kernel of plain gradient flow on the run's own loss, loss weights
included. The Jacobian is split into
    hidden  = all layers but the last,
    readout = the last linear layer, as the run's parametrisation sees it
              (this part carries the output scale s, K_readout ~ s^2),
    feature = the readout Jacobian divided by s per output row, i.e. the Gram
              matrix of the last hidden features pushed through the PDE
              operator. It depends only on the hidden weights, so it compares
              across runs with different s.

Usage:
    python scripts/kernel_spectrum.py --label ch_noise_ablation \
        --run none=<run_dir> --run full=<run_dir> ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.initial_conditions import set_noise_amplitude_2d, set_noise_mean_2d  # noqa: E402
from src.pinn.evaluate import load_model  # noqa: E402
from src.pinn.ic_torch import hard_ic_kwargs  # noqa: E402
from src.pinn.losses import pde_residuals  # noqa: E402
from src.pinn.model import PINN  # noqa: E402
from src.pinn.sampling import domain_bounds, ic_targets  # noqa: E402

OUT_ROOT = os.path.join("results", "kernel_analysis")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR",
                   help="Short name and run folder (with final.pt); repeat for each run.")
    p.add_argument("--label", required=True, help="Output folder name under results/kernel_analysis/.")
    p.add_argument("--n-interior", type=int, default=0, help="Interior points (default 500 in 2D, 300 in 1D).")
    p.add_argument("--n-bc", type=int, default=0, help="Boundary points in total (default 80 in 2D, 40 in 1D).")
    p.add_argument("--n-ic", type=int, default=0, help="IC points for soft-IC runs (default 100 in 2D, 60 in 1D).")
    p.add_argument("--seed", type=int, default=0, help="Seed of the point set (the same for every run).")
    return p.parse_args()


# ----------------------------------------------------------------------------- models

def build_init(final_path: str) -> tuple[PINN, PINN, dict]:
    """(model at init, model at the end, train args). The init repeats train.py:
    torch.manual_seed(weight_seed), PINN(...), then output layer x output_init_scale."""
    final = load_model(final_path, device="cpu")
    args = torch.load(final_path, map_location="cpu", weights_only=False)["args"]
    if args.get("noise_amplitude") is not None:
        set_noise_amplitude_2d(args["noise_amplitude"])
    set_noise_mean_2d(args.get("noise_mean", 0.0))
    lower, upper = domain_bounds(args.get("dim", 2), args["x_max"], args["y_max"], args["t_max"])
    torch.manual_seed(args.get("weight_seed", 0))
    init = PINN(
        lower_bound=lower, upper_bound=upper, input_dim=len(lower), output_dim=2,
        hidden_layers=args["hidden_layers"], hidden_width=args["hidden_width"],
        **hard_ic_kwargs(args),
        output_scale=args.get("output_scale", 1.0), output_scale_mu=args.get("output_scale_mu"),
    )
    oi = args.get("output_init_scale", 1.0)
    if oi != 1.0:
        with torch.no_grad():
            init.model[-1].weight.mul_(oi)
    init.eval()
    return init.double(), final.double(), args


def weight_change(init: PINN, final: PINN) -> list[float]:
    """||W - W0|| / ||W0|| per linear layer (weights only)."""
    out = []
    for a, b in zip(init.model, final.model):
        if isinstance(a, torch.nn.Linear):
            out.append(float((b.weight - a.weight).norm() / a.weight.norm()))
    return out


# ----------------------------------------------------------------------------- points

def point_set(args: dict, n_int: int, n_bc: int, n_ic: int, seed: int) -> dict:
    dim = args.get("dim", 2)
    lower, upper = domain_bounds(dim, args["x_max"], args["y_max"], args["t_max"])
    lo = torch.tensor(lower, dtype=torch.float64)
    hi = torch.tensor(upper, dtype=torch.float64)
    d = len(lower)
    sob = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed)
    interior = lo + (hi - lo) * sob.draw(n_int, dtype=torch.float64)

    # Walls: one block per (axis, side), points uniform over the other space axis and t.
    n_walls = 2 * (d - 1)
    per_wall = max(n_bc // n_walls, 1)
    bc, axes = [], []
    sob_bc = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed + 1)
    for k in range(n_walls):
        axis, side = k // 2, k % 2
        pts = lo + (hi - lo) * sob_bc.draw(per_wall, dtype=torch.float64)
        pts[:, axis] = hi[axis] if side else lo[axis]
        bc.append(pts)
        axes += [axis] * per_wall
    bc = torch.cat(bc)

    sob_ic = torch.quasirandom.SobolEngine(d - 1, scramble=True, seed=seed + 2)
    ic = torch.cat([lo[:-1] + (hi[:-1] - lo[:-1]) * sob_ic.draw(n_ic, dtype=torch.float64),
                    torch.full((n_ic, 1), float(lo[-1]), dtype=torch.float64)], dim=1)
    ic_values = ic_targets(ic, ic=args["ic"], epsilon=args["epsilon"], ic_seed=args.get("ic_seed", 0))
    return {"interior": interior, "bc": bc, "bc_axes": axes, "ic": ic, "ic_values": ic_values}


# ----------------------------------------------------------------------------- Jacobian

def jacobian(model: PINN, pts: dict, args: dict) -> dict:
    """Rows of J (weighted residual derivatives w.r.t. all parameters), the
    weighted residual vector, and the row block of each row."""
    params = list(model.parameters())
    readout = model.model[-1]
    n_readout = readout.weight.numel() + readout.bias.numel()
    scale = torch.tensor([model.output_scale, model.output_scale_mu], dtype=torch.float64)
    # Per readout parameter: the s of its output row (weight rows, then bias).
    s_per_param = torch.cat([scale.repeat_interleave(readout.weight.shape[1]), scale])
    pde = args.get("pde", "ch")
    hard = args.get("hard_ic", False)

    n_int, n_bc, n_ic = len(pts["interior"]), len(pts["bc"]), len(pts["ic"])
    w = {
        "pde_u": math.sqrt(args.get("pde_u_weight", 1.0) / n_int),
        "pde_mu": math.sqrt(args.get("pde_mu_weight", 1.0) / n_int),
        "bc": math.sqrt(args.get("bc_weight", 1.0) / n_bc),
    }
    if not hard:
        w["ic"] = math.sqrt(args.get("ic_weight", 1.0) / (n_ic * float(torch.mean(pts["ic_values"] ** 2))))

    rows, values, blocks = [], [], []

    def add(value: torch.Tensor, block: str) -> None:
        g = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        g = torch.cat([(gi if gi is not None else torch.zeros_like(p)).reshape(-1) for gi, p in zip(g, params)])
        rows.append(w[block] * g)
        values.append(w[block] * float(value.detach()))
        blocks.append(block)

    for x in pts["interior"]:
        x = x.unsqueeze(0).clone().requires_grad_(True)
        r_u, r_mu = pde_residuals(model, x, epsilon=args["epsilon"], pde=pde)
        add(r_u.squeeze(), "pde_u")
        add(r_mu.squeeze(), "pde_mu")
    for x, axis in zip(pts["bc"], pts["bc_axes"]):
        x = x.unsqueeze(0).clone().requires_grad_(True)
        out = model(x)
        for k in range(2):
            g = torch.autograd.grad(out[0, k], x, create_graph=True)[0]
            add(g[0, axis], "bc")
    if not hard:
        for x, u0 in zip(pts["ic"], pts["ic_values"]):
            add(model(x.unsqueeze(0))[0, 0] - u0[0], "ic")

    J = torch.stack(rows)
    J_hidden, J_readout = J[:, :-n_readout], J[:, -n_readout:]
    # Readout params are the last two tensors (weight, bias) in parameter order.
    assert params[-2] is readout.weight and params[-1] is readout.bias
    return {
        "K_hidden": J_hidden @ J_hidden.T,
        "K_readout": J_readout @ J_readout.T,
        "K_feature": (J_readout / s_per_param) @ (J_readout / s_per_param).T,
        "r": torch.tensor(values, dtype=torch.float64),
        "blocks": blocks,
    }


# ----------------------------------------------------------------------------- measures

def eff_rank(lam: np.ndarray) -> float:
    """exp(entropy) of the normalised eigenvalues (Roy & Vetterli 2007)."""
    p = np.clip(lam, 0, None)
    p = p / p.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def spectrum_stats(K: torch.Tensor, r: torch.Tensor) -> dict:
    lam, V = torch.linalg.eigh(K)
    lam, V = lam.flip(0).clamp(min=0), V.flip(1)
    lam_np = lam.numpy()
    lmax = lam_np[0]
    proj = (V.T @ r) ** 2
    slow = lam < 1e-4 * lmax
    return {
        "eig": lam_np,
        "V": V,
        "trace": float(lam.sum()),
        "eff_rank": eff_rank(lam_np),
        "n_above": {f"1e-{k}": int((lam_np > 10 ** -k * lmax).sum()) for k in (2, 4, 6, 8)},
        # Share of the current residual in directions gradient flow barely moves.
        "residual_in_slow": float(proj[slow].sum() / proj.sum()),
        # Rate at which gradient flow shrinks this residual, relative to the fastest direction.
        "residual_rate_rel": float((proj * lam).sum() / proj.sum() / lmax),
    }


def speedup(K0: torch.Tensor, KT: torch.Tensor, n_bins: int = 10) -> dict:
    """Trace-normalised speed of each initial eigendirection v_i at the end,
    over its speed at init: q_i = (v_i^T KT v_i / tr KT) / (lambda_i / tr K0).
    q > 1: the direction got faster relative to the kernel as a whole."""
    lam0, V0 = torch.linalg.eigh(K0)
    lam0, V0 = lam0.flip(0), V0.flip(1)
    speed_T = torch.einsum("ij,ik,kj->j", V0, KT, V0) / torch.trace(KT)
    speed_0 = lam0 / torch.trace(K0)
    keep = lam0 > 1e-12 * lam0[0]  # below that, lambda_i is round-off
    q = (speed_T / speed_0.clamp(min=1e-300)).numpy()
    q[~keep.numpy()] = np.nan
    # Bins by initial speed relative to the fastest direction (decades).
    rel = (lam0 / lam0[0]).numpy()
    edges = 10.0 ** np.arange(0, -13, -1)
    binned = []
    for hi, lo in zip(edges[:-1], edges[1:]):
        m = (rel <= hi) & (rel > lo) & keep.numpy()
        binned.append({"lam_rel_hi": float(hi), "lam_rel_lo": float(lo), "n": int(m.sum()),
                       "median_q": float(np.median(q[m])) if m.any() else None})
    return {"q": q, "lam0_rel": rel, "binned": binned}


def rel_change(K0: torch.Tensor, KT: torch.Tensor) -> dict:
    n0 = K0 / torch.trace(K0)
    nT = KT / torch.trace(KT)
    return {
        "raw": float(torch.linalg.norm(KT - K0) / torch.linalg.norm(K0)),  # Geiger et al.'s measure
        "trace_normalised": float(torch.linalg.norm(nT - n0) / torch.linalg.norm(n0)),
        # Kernel alignment <K0, KT>_F / (|K0| |KT|): 1 = same shape.
        "alignment": float((K0 * KT).sum() / (torch.linalg.norm(K0) * torch.linalg.norm(KT))),
    }


def block_traces(K: torch.Tensor, blocks: list[str]) -> dict:
    d = torch.diagonal(K)
    names = sorted(set(blocks), key=blocks.index)
    return {b: float(d[[i for i, x in enumerate(blocks) if x == b]].sum()) for b in names}


# ----------------------------------------------------------------------------- main

def analyse(name: str, run_dir: str, opts: argparse.Namespace) -> tuple[dict, dict]:
    final_path = os.path.join(run_dir, "final.pt")
    init, final, args = build_init(final_path)
    dim = args.get("dim", 2)
    n_int = opts.n_interior or (500 if dim == 2 else 300)
    n_bc = opts.n_bc or (80 if dim == 2 else 40)
    n_ic = opts.n_ic or (100 if dim == 2 else 60)
    pts = point_set(args, n_int, n_bc, n_ic, opts.seed)

    t0 = time.perf_counter()
    res = {}
    for state, model in (("init", init), ("final", final)):
        res[state] = jacobian(model, pts, args)
    print(f"[{name}] Jacobians: {time.perf_counter() - t0:.0f} s, rows {len(res['init']['r'])}")

    summary = {"run": os.path.basename(run_dir), "s_u": init.output_scale, "s_mu": init.output_scale_mu,
               "output_init_scale": args.get("output_init_scale", 1.0),
               "weight_change": weight_change(init, final)}
    curves = {}
    for state in ("init", "final"):
        R = res[state]
        K = R["K_hidden"] + R["K_readout"]
        st = spectrum_stats(K, R["r"])
        sf = spectrum_stats(R["K_feature"], R["r"])
        summary[state] = {
            "loss_on_points": float((R["r"] ** 2).sum()),
            "readout_trace_share": float(torch.trace(R["K_readout"]) / torch.trace(K)),
            "block_trace": block_traces(K, R["blocks"]),
            "full": {k: v for k, v in st.items() if k not in ("eig", "V")},
            "feature": {k: v for k, v in sf.items() if k not in ("eig", "V")},
        }
        curves[f"eig_full_{state}"] = st["eig"]
        curves[f"eig_feature_{state}"] = sf["eig"]
        curves[f"eig_hidden_{state}"] = torch.linalg.eigvalsh(R["K_hidden"]).flip(0).clamp(min=0).numpy()

    K0 = res["init"]["K_hidden"] + res["init"]["K_readout"]
    KT = res["final"]["K_hidden"] + res["final"]["K_readout"]
    summary["change_full"] = rel_change(K0, KT)
    summary["change_feature"] = rel_change(res["init"]["K_feature"], res["final"]["K_feature"])
    summary["change_hidden"] = rel_change(res["init"]["K_hidden"], res["final"]["K_hidden"])
    sp = speedup(K0, KT)
    sp_f = speedup(res["init"]["K_feature"], res["final"]["K_feature"])
    summary["speedup_full"] = sp["binned"]
    summary["speedup_feature"] = sp_f["binned"]
    curves.update({"q_full": sp["q"], "lam0_rel_full": sp["lam0_rel"],
                   "q_feature": sp_f["q"], "lam0_rel_feature": sp_f["lam0_rel"],
                   "blocks": np.array(res["init"]["blocks"])})
    return summary, curves


def main() -> None:
    opts = parse_args()
    out_dir = os.path.join(OUT_ROOT, opts.label)
    os.makedirs(out_dir, exist_ok=True)
    all_summary = {}
    for spec in opts.run:
        name, run_dir = spec.split("=", 1)
        summary, curves = analyse(name, run_dir, opts)
        all_summary[name] = summary
        np.savez(os.path.join(out_dir, f"{name}.npz"), **curves)
        s = summary
        print(f"[{name}] readout share init {s['init']['readout_trace_share']:.3f} final "
              f"{s['final']['readout_trace_share']:.3f} | eff rank full {s['init']['full']['eff_rank']:.1f} -> "
              f"{s['final']['full']['eff_rank']:.1f}, feature {s['init']['feature']['eff_rank']:.1f} -> "
              f"{s['final']['feature']['eff_rank']:.1f} | change raw {s['change_full']['raw']:.2f} "
              f"align {s['change_full']['alignment']:.3f}")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(all_summary, f, indent=2)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
