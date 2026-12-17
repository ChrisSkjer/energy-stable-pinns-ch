"""Training loop for the Cahn-Hilliard PINN (baseline and enhanced).

Adam followed by L-BFGS. Runs end-to-end on CPU for a few iterations as a
local smoke test; real training happens on Colab (GPU) — see
docs/colab_workflow.md.
"""

from __future__ import annotations

import argparse
import datetime
import os
import time

import torch

import src.common.initial_conditions as ics_module
from src.common.initial_conditions import INITIAL_CONDITIONS, INITIAL_CONDITIONS_1D
from src.pinn.losses import (
    DEFAULT_EPSILON,
    bc_loss,
    bc_squared_normals,
    energy_stability_loss,
    ic_loss,
    ic_mass,
    mass_conservation_loss,
    quadrature_grid,
    ic_squared_errors,
    pde_residual_losses,
    pde_residuals,
    time_binned_mean,
)
from src.pinn.layer_stats import LayerStatsLog, update_ratios, weight_snapshot
from src.pinn.ic_fit import IC_FIT_CACHE_DIR, cache_key, fit_ic_field, load_or_fit_ic_field
from src.pinn.ic_torch import exact_ic_field, hard_ic_kwargs
from src.pinn.model import HARD_IC_FORMS, PINN
from src.pinn.self_adaptive import SA_MASKS, SA_TERMS, SelfAdaptiveWeights
from src.pinn.run_paths import checkpoints_dir_for, final_path_for, run_dir_for
from src.pinn.collocation import (
    COLLOCATION_STRATEGIES,
    RESAMPLABLE,
    AdaptiveSampler,
    FixedSampler,
    SobolSampler,
    heldout_points,
    make_sampler,
    with_time_window,
)
from src.pinn.sampling import (
    TrainingPoints,
    domain_bounds,
    heldout_ic_bc_points,
    ic_targets,
    sample_points,
    with_pde_at_t0,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Cahn-Hilliard PINN")
    parser.add_argument(
        "--dim",
        type=int,
        default=2,
        choices=(1, 2),
        help="Space dimension: 2 trains u(x, y, t) on [0, x-max] x [0, y-max], "
        "1 trains u(x, t) on [0, x-max] (--y-max is then ignored). The network "
        "input is (x, [y,] t); the output is (u, mu) either way.",
    )
    parser.add_argument("--hidden-layers", type=int, default=5)
    parser.add_argument("--hidden-width", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1000, help="Adam epochs before L-BFGS")
    parser.add_argument(
        "--ic-pretrain-epochs",
        type=int,
        default=0,
        help="Adam epochs on the IC loss alone before the main training, to "
        "precondition the network on the initial condition (0 = off, e.g. "
        "500 to turn it on). Uses "
        "its own Adam optimizer at --lr; not part of `history`, logged under "
        "the checkpoint's 'ic_pretrain' key.",
    )
    parser.add_argument(
        "--ic-pretrain-bc",
        action="store_true",
        help="Also include the BC loss in the --ic-pretrain-epochs phase.",
    )
    parser.add_argument(
        "--lbfgs-steps",
        type=int,
        default=100,
        help="L-BFGS refinement steps. Each one is a .step(closure) call "
        "running up to 20 inner iterations, so this is an upper bound of "
        "~20x that many closure evaluations -- see --lbfgs-patience.",
    )
    parser.add_argument(
        "--lbfgs-tol",
        type=float,
        default=1e-6,
        help="Relative improvement in the total loss below which an L-BFGS "
        "step counts as stalled (early-stopping threshold).",
    )
    parser.add_argument(
        "--lbfgs-patience",
        type=int,
        default=3,
        help="Stop L-BFGS after this many consecutive stalled steps. "
        "0 disables early stopping and always runs --lbfgs-steps.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--adam-tol",
        type=float,
        default=1e-4,
        help="Relative improvement in the total loss below which an Adam "
        "epoch counts as stalled. Shared by --plateau-patience and "
        "--adam-patience.",
    )
    parser.add_argument(
        "--plateau-patience",
        type=int,
        default=0,
        help="ReduceLROnPlateau: multiply the Adam lr by --plateau-factor "
        "after this many stalled epochs. 0 disables (constant lr).",
    )
    parser.add_argument("--plateau-factor", type=float, default=0.5, help="LR multiplier on each plateau")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="Lower bound for the plateau-reduced lr")
    parser.add_argument(
        "--adam-patience",
        type=int,
        default=0,
        help="Stop Adam after this many consecutive stalled epochs and restore "
        "the best weights seen before moving on to L-BFGS. 0 disables. "
        "Set it well above --plateau-patience so the lr gets a chance to drop "
        "a few times first.",
    )
    parser.add_argument(
        "--energy-penalty",
        action="store_true",
        help="Enable the energy-stability penalty term (enhanced model). "
        "Omit for the baseline PINN.",
    )
    parser.add_argument("--energy-weight", type=float, default=1.0)
    parser.add_argument(
        "--mass-penalty",
        action="store_true",
        help="Enable the mass-conservation penalty: drift of int u dx from the "
        "exact IC mass, on the --physics-grid slices (enhanced model).",
    )
    parser.add_argument("--mass-weight", type=float, default=1.0)
    parser.add_argument(
        "--physics-grid",
        type=int,
        default=64,
        help="Trapezoid grid points per spatial axis for the energy/mass "
        "integrals (--energy-penalty, --mass-penalty).",
    )
    parser.add_argument(
        "--physics-times",
        type=int,
        default=16,
        help="Evenly spaced time slices over [0, t-max], both ends included, "
        "that the energy/mass penalties are evaluated at. Fixed for the run.",
    )
    parser.add_argument(
        "--pde-u-weight",
        type=float,
        default=1.0,
        help="Weight on the u-equation PDE residual, m*laplacian(mu) - u_t",
    )
    parser.add_argument(
        "--pde-mu-weight",
        type=float,
        default=3000.0,
        help="Weight on the mu-equation PDE residual, mu - f'(u) + eps^2*laplacian(u)",
    )
    parser.add_argument("--ic-weight", type=float, default=3000, help="Weight on the initial-condition loss term")
    parser.add_argument("--bc-weight", type=float, default=10, help="Weight on the boundary-condition loss term")
    parser.add_argument(
        "--pde",
        choices=("ch", "heat"),
        default="ch",
        help="PDE in the residual: ch = Cahn-Hilliard; heat = u_t = m lap(u) in "
        "the same mixed form (mu-equation mu = u). Same IC, BC, points and "
        "training; a control problem. Not with --energy-penalty (CH energy).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=DEFAULT_EPSILON,
        help="Cahn-Hilliard interface half-width, used for both the PDE "
        "residual and the initial-condition profile.",
    )
    parser.add_argument(
        "--ic",
        type=str,
        default=None,
        help="Initial condition (see src/common/initial_conditions.py). "
        f"--dim 2: {sorted(INITIAL_CONDITIONS)}, default 'cross' -- 'cross' "
        "(Swiss-flag cross relaxing to a circle), 'two_circles' (coarsening, "
        "the small circle feeds the big one), 'noise' (smooth random "
        "perturbation, spinodal decomposition). "
        f"--dim 1: {sorted(INITIAL_CONDITIONS_1D)}, default 'cosine' -- "
        "'step' (stationary equilibrium interface), 'two_intervals', 'noise', "
        "'cosine' (single growing mode with an analytic early-time solution), "
        "'cosine_large' (-cos(4 pi x), the Wight & Zhao 1D IC). "
        "Use the same --ic for the FEM ground truth.",
    )
    parser.add_argument(
        "--ic-seed",
        type=int,
        default=42,
        help="Random seed for --ic noise; must match the FEM --seed (default 42 "
        "on both) for a valid comparison.",
    )
    parser.add_argument(
        "--hard-ic",
        action="store_true",
        help="Impose the IC exactly: u = u0(x) + g(t) * N(x, t) with g(0) = 0 "
        "(see src/pinn/model.py), so there is no IC loss term (--ic-weight has "
        "no effect). mu stays a free network output.",
    )
    parser.add_argument(
        "--hard-ic-tau",
        type=float,
        default=0.0,
        help="Time scale of the hard IC: g(t) = 1 - exp(-t/tau) for tau > 0, "
        "g(t) = t / t_max for 0 (default).",
    )
    parser.add_argument(
        "--hard-ic-form",
        choices=HARD_IC_FORMS,
        default="add",
        help="add: u = u0 + g N. blend: u = (1 - g) u0 + g N, so kinks of u0 "
        "(cross, two_circles, two_intervals) fade out like exp(-t/tau); needs "
        "--hard-ic-tau > 0.",
    )
    parser.add_argument(
        "--hard-ic-fit",
        action="store_true",
        help="With --hard-ic: use a frozen tanh MLP M0(x) fitted to u0 "
        "(src/pinn/ic_fit.py) instead of the exact u0, so u0's corner "
        "singularities (cross: eps^2 Lap u0 ~ 1/r) don't reach the PDE "
        "residual. u(x, 0) = M0(x) exactly; M0 is fitted before training.",
    )
    parser.add_argument("--hard-ic-fit-layers", type=int, default=4, help="Hidden layers of M0.")
    parser.add_argument("--hard-ic-fit-width", type=int, default=100, help="Hidden width of M0.")
    parser.add_argument("--hard-ic-fit-points", type=int, default=40000, help="Sobol points M0 is fitted on.")
    parser.add_argument("--hard-ic-fit-epochs", type=int, default=5000, help="Full-batch Adam epochs for M0.")
    parser.add_argument("--hard-ic-fit-lbfgs-steps", type=int, default=500, help="L-BFGS steps for M0 after Adam.")
    parser.add_argument(
        "--hard-ic-fit-refit",
        action="store_true",
        help="Fit M0 again even if ic_fits/ already has a fit for this IC and "
        "these settings (and overwrite it). Without it the cached fit is loaded.",
    )
    parser.add_argument(
        "--output-scale",
        type=float,
        default=1.0,
        help="Multiply the network's raw output (u and mu) by A: u = A N "
        "(soft IC), u = u0 + g A N (hard IC). Keeps N O(1) for small-amplitude "
        "solutions; the PDE and losses stay in u.",
    )
    parser.add_argument(
        "--output-scale-ic",
        action="store_true",
        help="Set --output-scale to max|u0| of the initial condition (on a fine "
        "grid). The resolved value is stored as output_scale in the checkpoint.",
    )
    parser.add_argument(
        "--output-scale-mu",
        type=float,
        default=None,
        help="Scale for the mu output alone: mu = A_mu N_mu (default: the same "
        "as --output-scale / --output-scale-ic). Slows the mu readout on its own. "
        "The resolved value is stored as output_scale_mu in the checkpoint.",
    )
    parser.add_argument(
        "--output-init-scale",
        type=float,
        default=1.0,
        help="Multiply the output layer's initial weights (Xavier) by F. Init "
        "only; training is unchanged. Under Adam, --output-scale A is exactly "
        "the same as F = A plus a last-layer lr x A, so this splits the two: "
        "F = A without --output-scale = init effect only; --output-scale A with "
        "F = 1/A = slow last layer only (same initial function as no scaling).",
    )
    parser.add_argument(
        "--noise-amplitude",
        type=float,
        default=None,
        help="Amplitude of the 2D noise IC (default: _NOISE_AMPLITUDE_2D in "
        "src/common/initial_conditions.py). max|u0| ~0.244 * amplitude. The "
        "resolved value is stored as noise_amplitude in the checkpoint.",
    )
    parser.add_argument(
        "--noise-mean",
        type=float,
        default=0.0,
        help="Mean of the 2D noise IC (default 0). With a nonzero mean, "
        "max|u0| (--output-scale-ic) and the spread max|u0 - mean| differ. "
        "Stored as noise_mean in the checkpoint.",
    )
    parser.add_argument("--x-max", type=float, default=1.0, help="Domain upper bound in x (lower is 0)")
    parser.add_argument("--y-max", type=float, default=1.0, help="Domain upper bound in y (lower is 0)")
    parser.add_argument("--t-max", type=float, default=0.01, help="Domain upper bound in t (lower is 0)")
    parser.add_argument(
        "--n-collocation",
        type=int,
        default=20000,
        help="Interior PDE points (for --collocation grid: only picks the "
        "default --grid-shape, round(n^(1/(dim+1))) per axis)",
    )
    parser.add_argument(
        "--collocation",
        type=str,
        default="random",
        choices=sorted(COLLOCATION_STRATEGIES),
        help="Collocation point strategy (see src/pinn/collocation.py): "
        "'random' (independent uniform draws), 'sobol' (scrambled Sobol "
        "quasi-random, more evenly spread), 'grid' (cell-centred regular "
        "(x, [y,] t) grid).",
    )
    parser.add_argument(
        "--resample-every",
        type=int,
        default=0,
        help="Redraw the interior collocation points every this many Adam "
        "epochs (random/sobol only; 0 = never). L-BFGS keeps the last set "
        "(or --lbfgs-n-collocation's) unless --lbfgs-resample-every is set.",
    )
    parser.add_argument(
        "--lbfgs-resample-every",
        type=int,
        default=0,
        help="Redraw the interior collocation points every this many L-BFGS "
        "steps (random/sobol only; 0 = never), from --lbfgs-n-collocation's "
        "sampler if set, else Adam's. Only between .step() calls -- each one "
        "runs up to 20 iterations on one fixed set, as its line search needs "
        "a deterministic loss. Each redraw also restarts L-BFGS (fresh "
        "curvature history) and its early-stopping count, since curvature "
        "pairs and losses from different point sets don't mix.",
    )
    parser.add_argument(
        "--lbfgs-n-collocation",
        type=int,
        default=0,
        help="Switch to a fresh set of this many interior PDE points (same "
        "--collocation strategy) for the L-BFGS phase, e.g. a denser set than "
        "Adam used. 0 = keep Adam's last set. For --collocation grid this only "
        "picks the default --lbfgs-grid-shape.",
    )
    parser.add_argument(
        "--lbfgs-grid-shape",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="Points per axis of the L-BFGS grid for --collocation grid with "
        "--lbfgs-n-collocation: NX NY NT, or NX NT for --dim 1. Defaults to "
        "round(lbfgs_n_collocation^(1/(dim+1))) on each axis.",
    )
    parser.add_argument(
        "--dense-window",
        type=float,
        nargs=2,
        default=None,
        metavar=("T_START", "T_END"),
        help="Add --dense-window-n extra PDE points in the time window "
        "T_START < t < T_END (same --collocation strategy, over the whole "
        "spatial domain), e.g. 0 1e-4 for the initial layer right after the "
        "IC. No point lands exactly on t = T_START. The window points are "
        "redrawn with the interior points (--resample-every, "
        "--lbfgs-resample-every) and also added to --lbfgs-n-collocation's set.",
    )
    parser.add_argument(
        "--dense-window-n",
        type=int,
        default=0,
        help="Number of extra PDE points in --dense-window (for --collocation "
        "grid: only picks the window grid shape, round(n^(1/(dim+1))) per axis).",
    )
    parser.add_argument(
        "--dense-window-reweight",
        action="store_true",
        help="Weight the PDE loss so --dense-window counts by its share of the "
        "time interval, fraction * mean(window) + (1 - fraction) * "
        "mean(rest), instead of by its number of points: the extra points "
        "then add resolution in the window but no extra weight. The held-out "
        "residual is a plain mean either way.",
    )
    parser.add_argument(
        "--adaptive-every",
        type=int,
        default=0,
        help="Adaptive sampling after Wight & Zhao (2020): every this many "
        "Adam epochs, evaluate the PDE residual on --adaptive-pool fresh "
        "candidate points (same random/sobol strategy, own seed) and add the "
        "--adaptive-n worst to the training set (0 = off). Added points "
        "accumulate, survive --resample-every, and carry over to L-BFGS "
        "(also to --lbfgs-n-collocation's set). Ranked by --adaptive-score.",
    )
    parser.add_argument(
        "--adaptive-score",
        type=str,
        default="weighted",
        choices=("weighted", "unweighted", "u", "mu"),
        help="Pointwise residual the adaptive candidates are ranked by: "
        "'weighted' = pde_u_weight * r_u^2 + pde_mu_weight * r_mu^2 (as in the "
        "loss), 'unweighted' = r_u^2 + r_mu^2, 'u' = r_u^2, 'mu' = r_mu^2.",
    )
    parser.add_argument(
        "--lbfgs-adaptive-every",
        type=int,
        default=0,
        help="Same adaptive refinement every this many L-BFGS steps (0 = "
        "off). Like --lbfgs-resample-every it restarts L-BFGS, since the "
        "point set changes.",
    )
    parser.add_argument("--adaptive-n", type=int, default=500, help="Points added per adaptive round")
    parser.add_argument(
        "--adaptive-max-points",
        type=int,
        default=0,
        help="Stop adaptive refinement (Adam and L-BFGS together) once this "
        "many points have been added (0 = no cap), e.g. 2000 with "
        "--adaptive-n 500 for four rounds.",
    )
    parser.add_argument(
        "--adaptive-pool", type=int, default=20000, help="Candidate points scored per adaptive round"
    )
    parser.add_argument(
        "--adaptive-reweight-bins",
        type=int,
        default=0,
        help="Weight the PDE loss over this many equal time bins, each by its "
        "share of the time interval, sum_k (1/K) * mean(bin k), instead of by "
        "its number of points (0 = off, plain mean): the adaptive points then "
        "add resolution where they cluster in t but no extra weight, like "
        "--dense-window-reweight. E.g. 100 bins of 1e-4 for --t-max 0.01. "
        "The held-out residual is a plain mean either way.",
    )
    parser.add_argument(
        "--ic-adaptive-every",
        type=int,
        default=0,
        help="Adaptive IC sampling: every this many Adam epochs, evaluate the "
        "pointwise IC error (u(x, 0) - u0(x))^2 on --ic-adaptive-pool fresh "
        "Sobol points on t = 0 and add the --ic-adaptive-n worst to the IC "
        "grid (0 = off). Added points accumulate and carry over to L-BFGS.",
    )
    parser.add_argument(
        "--lbfgs-ic-adaptive-every",
        type=int,
        default=0,
        help="Same adaptive IC refinement every this many L-BFGS steps (0 = "
        "off); restarts L-BFGS, like --lbfgs-adaptive-every.",
    )
    parser.add_argument("--ic-adaptive-n", type=int, default=500, help="IC points added per adaptive round")
    parser.add_argument(
        "--ic-adaptive-max-points",
        type=int,
        default=0,
        help="Stop adaptive IC refinement (Adam and L-BFGS together) once this "
        "many IC points have been added (0 = no cap).",
    )
    parser.add_argument(
        "--ic-adaptive-pool", type=int, default=10000, help="Candidate IC points scored per adaptive round"
    )
    parser.add_argument(
        "--ic-reweight-bins",
        type=int,
        default=0,
        help="Take the IC loss as the mean over K x K equal spatial cells (K "
        "in 1D), each cell counting by its area, not its number of points (0 "
        "= off, plain mean): the adaptive IC points then add resolution where "
        "they cluster but no extra weight, the spatial analogue of "
        "--adaptive-reweight-bins. Keep K <= --n-ic so every cell holds grid "
        "points. The held-out IC loss is a plain mean either way.",
    )
    parser.add_argument(
        "--sa-terms",
        nargs="+",
        default=[],
        choices=SA_TERMS,
        help="Self-adaptive point weights (SA-PINN, McClenny & Braga-Neto) on "
        "these loss terms: each training point gets a trainable lambda, the "
        "term becomes mean(m(lambda) * r^2) (times its --*-weight), and the "
        "lambdas are trained by gradient *ascent* during Adam, then frozen "
        "for L-BFGS. The term's points must stay fixed, so resampling them is "
        "not allowed; adaptive refinement is (new points get the mean lambda), "
        "and so is --adaptive-reweight-bins. History logs the plain "
        "term under its name and the weighted one under sa_<term>.",
    )
    parser.add_argument(
        "--sa-mask",
        default="polynomial",
        choices=SA_MASKS,
        help="Mask m(lambda): polynomial = lambda^q (unbounded), sigmoid = "
        "s * sigmoid(lambda) (bounded by s).",
    )
    parser.add_argument("--sa-mask-q", type=float, default=2.0, help="Exponent q of the polynomial mask")
    parser.add_argument(
        "--sa-mask-scale", type=float, default=10.0, help="Cap s of the sigmoid mask (must be > 1)"
    )
    parser.add_argument(
        "--sa-init",
        type=float,
        default=None,
        help="Initial lambda for every point. Default: the lambda with m = 1 "
        "(1 for polynomial, logit(1/s) for sigmoid), so training starts from "
        "the plain loss.",
    )
    parser.add_argument(
        "--sa-lr", type=float, default=None, help="Learning rate of the lambda optimiser (default: --lr)"
    )
    parser.add_argument(
        "--sa-optimizer",
        default="adam",
        choices=("adam", "sgd"),
        help="Optimiser for the lambdas (gradient ascent). Adam normalises "
        "each lambda's step, and since dL/dlambda >= 0 always, every lambda "
        "then grows at about --sa-lr per epoch whatever its residual; sgd "
        "keeps steps proportional to the residual but needs a --sa-lr matched "
        "to the term's scale (gradient is weight * m'(lambda) * r^2 / N).",
    )
    parser.add_argument(
        "--grid-shape",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="Points per axis for --collocation grid: NX NY NT, or NX NT for "
        "--dim 1. Defaults to round(n_collocation^(1/(dim+1))) on each axis.",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=0,
        help="Seed for the collocation draw (and the t=0 PDE point choice), "
        "so a run's points can be reproduced.",
    )
    parser.add_argument(
        "--weight-seed",
        type=int,
        default=0,
        help="Seed for the network's initial weights, so runs that differ "
        "only in other settings start from the same initialisation.",
    )
    parser.add_argument(
        "--heldout-every",
        type=int,
        default=25,
        help="Log the unweighted PDE residuals, IC loss and BC loss on fixed "
        "sets of fresh uniform random points (never trained on) every this "
        "many Adam epochs and L-BFGS steps. "
        "Stored under the checkpoint's 'heldout' key. See --no-heldout.",
    )
    parser.add_argument(
        "--no-heldout",
        action="store_true",
        help="Turn the held-out logging off (same as --heldout-every 0).",
    )
    parser.add_argument("--heldout-n", type=int, default=20000, help="Number of held-out points")
    parser.add_argument("--heldout-n-ic", type=int, default=10000, help="Number of held-out IC points on t=0")
    parser.add_argument(
        "--heldout-n-bc", type=int, default=2500, help="Number of held-out BC points per spatial edge"
    )
    parser.add_argument(
        "--layer-stats-every",
        type=int,
        default=0,
        help="Log per-layer statistics (gradient norm of each loss term, "
        "weight norm, update ratio, tanh saturation -- see "
        "src/pinn/layer_stats.py) every this many Adam epochs and L-BFGS "
        "steps, to check for vanishing gradients. 0 = off. Costs one extra "
        "backward pass per loss term at each logged step. Stored under the "
        "checkpoint's 'layer_stats' key.",
    )
    parser.add_argument(
        "--n-ic", type=int, default=100, help="IC points per spatial axis (n x n in 2D, n in 1D)"
    )
    parser.add_argument(
        "--n-bc",
        type=int,
        default=100,
        help="BC points per axis on each wall (n x n over (space, t) per edge "
        "in 2D, n times at each end in 1D)",
    )
    parser.add_argument(
        "--pde-at-t0",
        type=int,
        default=0,
        help="Also enforce the PDE residual at this many t=0 points (0 = none; "
        "extra t=0 points tend to spoil the IC fit)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Defaults to 'cuda' when a GPU is available (Colab), else 'cpu'.",
    )
    parser.add_argument("--checkpoint-every", type=int, default=500, help="Epochs between checkpoints")
    parser.add_argument(
        "--save-at-lbfgs-steps",
        type=int,
        nargs="+",
        default=[],
        metavar="N",
        help="Also save checkpoints/lbfgs_step<N>.pt after exactly N completed "
        "L-BFGS steps (with a held-out entry at that step), e.g. 400 in a "
        "1000-step run, to compare budgets within one run. N = 0 saves the "
        "end of Adam, the model L-BFGS starts from.",
    )
    parser.add_argument(
        "--save-at-adam-steps",
        type=int,
        nargs="+",
        default=[],
        metavar="N",
        help="Also save checkpoints/checkpoint_step<N>.pt after exactly N completed "
        "Adam steps (same file names as --checkpoint-every), e.g. 0 1 2 5 10 for "
        "the first steps. N = 0 saves the init.",
    )
    parser.add_argument("--log-every", type=int, default=100, help="Epochs between progress prints")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Unique name for this run's output folder, "
        "results/pinn_models/<run-name>/. Defaults to a timestamp.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run a handful of iterations only")
    args = parser.parse_args()
    if args.no_heldout:
        args.heldout_every = 0
    if args.resample_every and args.collocation not in RESAMPLABLE:
        parser.error(f"--resample-every needs a random strategy, not --collocation {args.collocation}")
    if args.lbfgs_resample_every and args.collocation not in RESAMPLABLE:
        parser.error(f"--lbfgs-resample-every needs a random strategy, not --collocation {args.collocation}")
    if (args.adaptive_every or args.lbfgs_adaptive_every) and args.collocation not in RESAMPLABLE:
        parser.error(f"adaptive sampling needs a random strategy for its candidates, not --collocation {args.collocation}")
    if args.grid_shape is not None and args.collocation != "grid":
        parser.error("--grid-shape only applies to --collocation grid")
    if args.grid_shape is not None and len(args.grid_shape) != args.dim + 1:
        parser.error(f"--grid-shape needs {args.dim + 1} values for --dim {args.dim}")
    if args.lbfgs_grid_shape is not None:
        if args.collocation != "grid" or not args.lbfgs_n_collocation:
            parser.error("--lbfgs-grid-shape only applies to --collocation grid with --lbfgs-n-collocation")
        if len(args.lbfgs_grid_shape) != args.dim + 1:
            parser.error(f"--lbfgs-grid-shape needs {args.dim + 1} values for --dim {args.dim}")
    if (args.dense_window is None) != (args.dense_window_n == 0):
        parser.error("--dense-window and --dense-window-n go together")
    if args.dense_window_reweight and args.dense_window is None:
        parser.error("--dense-window-reweight needs --dense-window")
    if args.adaptive_reweight_bins < 0:
        parser.error("--adaptive-reweight-bins must be >= 0")
    if args.adaptive_reweight_bins and not (args.adaptive_every or args.lbfgs_adaptive_every):
        parser.error("--adaptive-reweight-bins needs --adaptive-every or --lbfgs-adaptive-every")
    if args.adaptive_reweight_bins and args.dense_window_reweight:
        parser.error("--adaptive-reweight-bins and --dense-window-reweight are two ways to weight the PDE loss; pick one")
    if args.ic_reweight_bins < 0:
        parser.error("--ic-reweight-bins must be >= 0")
    if args.ic_reweight_bins and not (args.ic_adaptive_every or args.lbfgs_ic_adaptive_every):
        parser.error("--ic-reweight-bins needs --ic-adaptive-every or --lbfgs-ic-adaptive-every")
    if args.ic_reweight_bins > args.n_ic:
        parser.error(f"--ic-reweight-bins ({args.ic_reweight_bins}) above --n-ic ({args.n_ic}) leaves cells without grid points")
    if args.dense_window is not None:
        t_start, t_end = args.dense_window
        if not 0 <= t_start < t_end <= args.t_max:
            parser.error(f"--dense-window needs 0 <= T_START < T_END <= --t-max ({args.t_max})")
    if args.hard_ic_tau < 0:
        parser.error("--hard-ic-tau must be >= 0")
    if args.noise_amplitude is not None and args.noise_amplitude <= 0:
        parser.error("--noise-amplitude must be > 0")
    if not -1.0 < args.noise_mean < 1.0:
        parser.error("--noise-mean must be in (-1, 1)")
    if args.output_scale <= 0:
        parser.error("--output-scale must be > 0")
    if args.output_scale_ic and args.output_scale != 1.0:
        parser.error("use either --output-scale or --output-scale-ic, not both")
    if args.output_scale_mu is not None and args.output_scale_mu <= 0:
        parser.error("--output-scale-mu must be > 0")
    if args.output_init_scale <= 0:
        parser.error("--output-init-scale must be > 0")
    if args.hard_ic_fit and not args.hard_ic:
        parser.error("--hard-ic-fit needs --hard-ic")
    if args.hard_ic:
        if args.hard_ic_form == "blend" and args.hard_ic_tau == 0:
            parser.error("--hard-ic-form blend needs --hard-ic-tau > 0")
        for flag, value in (
            ("--ic-pretrain-epochs", args.ic_pretrain_epochs),
            ("--ic-adaptive-every", args.ic_adaptive_every),
            ("--lbfgs-ic-adaptive-every", args.lbfgs_ic_adaptive_every),
            ("--ic-reweight-bins", args.ic_reweight_bins),
        ):
            if value:
                parser.error(f"{flag} has no IC loss to act on with --hard-ic")
    sa_pde = [t for t in args.sa_terms if t in ("pde_u", "pde_mu")]
    if sa_pde:
        for flag, value in (
            ("--resample-every", args.resample_every),
            ("--lbfgs-resample-every", args.lbfgs_resample_every),
            ("--lbfgs-n-collocation", args.lbfgs_n_collocation),
            ("--dense-window-reweight", args.dense_window_reweight),
        ):
            if value:
                parser.error(f"{flag} changes or reweights the PDE points; not with --sa-terms {' '.join(sa_pde)}")
    if "ic" in args.sa_terms:
        for flag, value in (
            ("--hard-ic", args.hard_ic),
            ("--ic-adaptive-every", args.ic_adaptive_every),
            ("--lbfgs-ic-adaptive-every", args.lbfgs_ic_adaptive_every),
            ("--ic-reweight-bins", args.ic_reweight_bins),
        ):
            if value:
                parser.error(f"{flag} changes, reweights or removes the IC points; not with --sa-terms ic")
    if args.sa_terms and args.sa_mask == "sigmoid" and args.sa_mask_scale <= 1:
        parser.error("--sa-mask-scale must be > 1")
    if any(n < 0 or n > args.lbfgs_steps for n in args.save_at_lbfgs_steps):
        parser.error(f"--save-at-lbfgs-steps must be within 0..--lbfgs-steps ({args.lbfgs_steps})")
    if args.sa_lr is None:
        args.sa_lr = args.lr
    ics = INITIAL_CONDITIONS if args.dim == 2 else INITIAL_CONDITIONS_1D
    if args.ic is None:
        args.ic = "cross" if args.dim == 2 else "cosine"
    if args.ic not in ics:
        parser.error(f"--ic {args.ic!r} is not a {args.dim}D initial condition; choose from {sorted(ics)}")
    return args


def ic_max_abs(args: argparse.Namespace) -> float:
    """max|u0| of the run's initial condition on a fine grid over the domain
    (401^2 points in 2D, 4001 in 1D) -- the scale for --output-scale-ic."""
    xs = torch.linspace(0.0, args.x_max, 401 if args.dim == 2 else 4001)
    if args.dim == 2:
        gx, gy = torch.meshgrid(xs, torch.linspace(0.0, args.y_max, 401), indexing="ij")
        points = torch.stack([gx.ravel(), gy.ravel(), torch.zeros(gx.numel())], dim=1)
    else:
        points = torch.stack([xs, torch.zeros_like(xs)], dim=1)
    u0 = ic_targets(points, ic=args.ic, epsilon=args.epsilon, ic_seed=args.ic_seed)
    return float(u0.abs().max())


def is_improvement(total: float, best: float | None, tol: float) -> bool:
    """Whether `total` beats the best total loss so far by enough to count.

    Args:
        total: the total loss after the Adam epoch or L-BFGS step just taken.
        best: the lowest total seen so far, or None before any step.
        tol: minimum *relative* improvement, as a fraction of |best|.
            Relative rather than absolute so the same threshold works
            whether a run plateaus at 1e-1 or 1e-6.

    Returns:
        True for the first step (best is None) and whenever `total` is at
        least `tol * abs(best)` below `best`. False for NaN, since every
        comparison against NaN is False -- a diverged run reads as stalled
        rather than as endless improvement.
    """
    if best is None:
        return True
    return total < best - tol * abs(best)


def train(args: argparse.Namespace) -> None:
    run_name = args.run_name or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoints_dir = checkpoints_dir_for(run_name)
    final_path = final_path_for(run_name)
    os.makedirs(checkpoints_dir, exist_ok=True)
    print(f"run directory: {run_dir_for(run_name)}")

    device = torch.device(args.device)
    # Recorded in the checkpoint (and metrics.json): Colab hands out T4 or A100,
    # which changes the wall-clock times.
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    print(f"device: {device_name}")
    lower, upper = domain_bounds(args.dim, args.x_max, args.y_max, args.t_max)

    # Before anything evaluates u0. Resolved and stored for every run, so
    # load_model can restore it even if the code default changes later.
    if args.noise_amplitude is None:
        args.noise_amplitude = ics_module._NOISE_AMPLITUDE_2D
    ics_module.set_noise_amplitude_2d(args.noise_amplitude)
    ics_module.set_noise_mean_2d(args.noise_mean)
    if args.ic == "noise" and args.dim == 2:
        print(f"noise IC amplitude: {args.noise_amplitude:g}, mean: {args.noise_mean:g}")

    if args.output_scale_ic:
        # Written back into args, so the checkpoint (and load_model) has the number.
        args.output_scale = ic_max_abs(args)
        print(f"output scale: A = max|u0| = {args.output_scale:.4g}")
    elif args.output_scale != 1.0:
        print(f"output scale: A = {args.output_scale:g}")
    if args.output_scale_mu is None:
        # Resolved like output_scale, so the checkpoint has the number.
        args.output_scale_mu = args.output_scale
    else:
        print(f"output scale for mu: A_mu = {args.output_scale_mu:g}")

    torch.manual_seed(args.weight_seed)
    model = PINN(
        lower_bound=lower,
        upper_bound=upper,
        input_dim=len(lower),
        output_dim=2,  # u (phase field) and mu (chemical potential)
        hidden_layers=args.hidden_layers,
        hidden_width=args.hidden_width,
        **hard_ic_kwargs(vars(args)),
        output_scale=args.output_scale,
        output_scale_mu=args.output_scale_mu,
    ).to(device)
    if args.output_init_scale != 1.0:
        # Init only (the bias starts at zero): the state_dict is unchanged, so
        # load_model needs nothing; the value stays in the checkpoint's args.
        with torch.no_grad():
            model.model[-1].weight.mul_(args.output_init_scale)
        print(f"output layer init: Xavier weights x {args.output_init_scale:g}")
    hard_ic_fit_stats = None
    if args.hard_ic:
        g = f"1 - exp(-t/{args.hard_ic_tau:g})" if args.hard_ic_tau else "t/t_max"
        u = "u0 + g N" if args.hard_ic_form == "add" else "(1 - g) u0 + g N"
        print(f"hard IC: u = {u}, g = {g}; no IC loss term")
        if args.hard_ic_fit:
            # Own generator inside: the PINN weights above and the sampling below
            # see the same global RNG as a run with the exact u0.
            print(f"hard IC: u0 = frozen MLP M0 ({args.hard_ic_fit_layers}x{args.hard_ic_fit_width}) fitted to the exact u0")
            target = exact_ic_field(vars(args)).to(device)
            if args.smoke_test:  # tiny fit, never cached
                hard_ic_fit_stats = fit_ic_field(
                    model.hard_ic, target, epsilon=args.epsilon, n_points=500, adam_epochs=3, lbfgs_steps=2,
                    lr=args.lr, seed=args.weight_seed,
                )
            else:
                hard_ic_fit_stats = load_or_fit_ic_field(
                    model.hard_ic, target, cache_key(vars(args)), IC_FIT_CACHE_DIR, refit=args.hard_ic_fit_refit,
                    epsilon=args.epsilon, n_points=args.hard_ic_fit_points, adam_epochs=args.hard_ic_fit_epochs,
                    lbfgs_steps=args.hard_ic_fit_lbfgs_steps, lr=args.lr, seed=args.weight_seed,
                )

    n_collocation = 100 if args.smoke_test else args.n_collocation
    n_ic = 10 if args.smoke_test else args.n_ic
    n_bc = 10 if args.smoke_test else args.n_bc
    # Seeds the t=0 PDE point choice in sample_points; the collocation
    # samplers carry their own generators.
    torch.manual_seed(args.sampling_seed)
    sampler = make_sampler(
        args.collocation,
        lower,
        upper,
        n_collocation,
        seed=args.sampling_seed,
        resample_every=args.resample_every,
        grid_shape=args.grid_shape,
        device=device,
    )
    n_dense_window = 50 if args.smoke_test else args.dense_window_n
    # Seeds +4/+5 for the window points: +1/+2 are the held-out sets, +3
    # L-BFGS's fresh set.
    sampler = with_time_window(
        sampler, args.collocation, lower, upper, args.dense_window, n_dense_window,
        seed=args.sampling_seed + 4, device=device,
    )
    adaptive: AdaptiveSampler | None = None
    if args.adaptive_every or args.lbfgs_adaptive_every:

        w_u, w_mu = {
            "weighted": (args.pde_u_weight, args.pde_mu_weight),
            "unweighted": (1.0, 1.0),
            "u": (1.0, 0.0),
            "mu": (0.0, 1.0),
        }[args.adaptive_score]

        def residual_score(model: torch.nn.Module, candidates: torch.Tensor) -> torch.Tensor:
            r_u, r_mu = pde_residuals(model, candidates.detach().requires_grad_(True), epsilon=args.epsilon, pde=args.pde)
            return w_u * r_u.detach() ** 2 + w_mu * r_mu.detach() ** 2

        # Seed +6 for the candidates: +1..+5 are taken (see below and above).
        pool = make_sampler(
            args.collocation, lower, upper, 200 if args.smoke_test else args.adaptive_pool,
            seed=args.sampling_seed + 6, device=device,
        )
        sampler = adaptive = AdaptiveSampler(
            sampler, pool, 10 if args.smoke_test else args.adaptive_n, residual_score,
            every=2 if args.smoke_test and args.adaptive_every else args.adaptive_every,
            max_points=args.adaptive_max_points,
        )
    collocation = sampler.sample()
    print(f"collocation: {args.collocation}, {collocation.shape[0]} interior points")
    if args.dense_window is not None:
        approx = " (rounded to a grid)" if args.collocation == "grid" else ""
        print(
            f"dense window: {n_dense_window}{approx} of them in "
            f"{args.dense_window[0]:g} < t < {args.dense_window[1]:g}"
        )
    if adaptive is not None:
        print(
            f"adaptive: +{adaptive.n_add} worst of {adaptive.pool.n} candidates every "
            f"{adaptive.every} Adam epochs / {args.lbfgs_adaptive_every} L-BFGS steps (0 = off), "
            f"ranked by {args.adaptive_score} residual"
        )
    points = sample_points(
        lower=lower,
        upper=upper,
        collocation=collocation,
        n_ic=n_ic,
        n_bc=n_bc,
        device=device,
        pde_at_t0=args.pde_at_t0,
        epsilon=args.epsilon,
        ic=args.ic,
        ic_seed=args.ic_seed,
    )

    # Adaptive IC refinement: the IC grid as a fixed base, a Sobol pool on
    # the t = t_lo slice of the box (zero-width time axis), ranked by the
    # pointwise IC error.
    ic_adaptive: AdaptiveSampler | None = None
    if args.ic_adaptive_every or args.lbfgs_ic_adaptive_every:

        def ic_error_score(model: torch.nn.Module, candidates: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                u = model(candidates)[:, 0:1]
            target = ic_targets(candidates, ic=args.ic, epsilon=args.epsilon, ic_seed=args.ic_seed)
            return (u - target) ** 2

        # Seed +7 for the IC candidates: +1..+6 are taken (see above).
        ic_pool = SobolSampler(
            lower, (*upper[:-1], lower[-1]), 200 if args.smoke_test else args.ic_adaptive_pool,
            seed=args.sampling_seed + 7, device=device,
        )
        ic_adaptive = AdaptiveSampler(
            FixedSampler(points.ic_points), ic_pool, 10 if args.smoke_test else args.ic_adaptive_n,
            ic_error_score,
            every=2 if args.smoke_test and args.ic_adaptive_every else args.ic_adaptive_every,
            max_points=args.ic_adaptive_max_points,
        )
        ic_adaptive.sample()
        print(
            f"ic adaptive: +{ic_adaptive.n_add} worst of {ic_pool.n} Sobol candidates on t = {lower[-1]:g} every "
            f"{ic_adaptive.every} Adam epochs / {args.lbfgs_ic_adaptive_every} L-BFGS steps (0 = off)"
        )

    def set_ic_points(ic_points: torch.Tensor) -> None:
        points.ic_points = ic_points
        points.ic_values = ic_targets(ic_points, ic=args.ic, epsilon=args.epsilon, ic_seed=args.ic_seed)

    # (t_start, t_end, share of [0, t_max]) for --dense-window-reweight.
    pde_window = None
    if args.dense_window_reweight:
        t_start, t_end = args.dense_window
        pde_window = (t_start, t_end, (t_end - t_start) / (upper[-1] - lower[-1]))
        print(f"dense window reweighted to {pde_window[2]:.4g} of the PDE loss")
    # Equal time-bin edges for --adaptive-reweight-bins.
    pde_t_bins = None
    if args.adaptive_reweight_bins:
        pde_t_bins = torch.linspace(lower[-1], upper[-1], args.adaptive_reweight_bins + 1, device=device)
        print(f"PDE loss reweighted over {args.adaptive_reweight_bins} time bins of {(upper[-1] - lower[-1]) / args.adaptive_reweight_bins:.4g}")

    # Spatial cells for --ic-reweight-bins (smoke test: its 10 x 10 grid caps K).
    ic_bins = None
    if args.ic_reweight_bins:
        k = min(args.ic_reweight_bins, n_ic)
        ic_bins = (lower[:-1], upper[:-1], k)
        print(f"IC loss reweighted over {k}^{len(lower) - 1} spatial cells")

    # --sa-terms: one trainable lambda per point of each self-adaptive term.
    sa: SelfAdaptiveWeights | None = None
    sa_optimizer: torch.optim.Optimizer | None = None
    if args.sa_terms:
        n_points = {
            "pde_u": points.collocation.shape[0],
            "pde_mu": points.collocation.shape[0],
            "ic": points.ic_points.shape[0],
            "bc": points.bc_points.shape[0],
        }
        sa = SelfAdaptiveWeights(
            {term: n_points[term] for term in args.sa_terms},
            kind=args.sa_mask, q=args.sa_mask_q, scale=args.sa_mask_scale, init=args.sa_init, device=device,
        )
        optimizer_cls = torch.optim.Adam if args.sa_optimizer == "adam" else torch.optim.SGD
        sa_optimizer = optimizer_cls(sa.parameters(), lr=args.sa_lr, maximize=True)
        sa_optimizer_cls = optimizer_cls
        mask_desc = f"lambda^{args.sa_mask_q:g}" if args.sa_mask == "polynomial" else f"{args.sa_mask_scale:g} sigmoid(lambda)"
        print(
            f"self-adaptive weights on {', '.join(args.sa_terms)}: m = {mask_desc}, "
            f"{args.sa_optimizer} ascent at lr {args.sa_lr:g} during Adam, frozen in L-BFGS"
        )

    def set_collocation(new_collocation: torch.Tensor) -> None:
        """Swap in a refined collocation set. Refinement only appends points
        after the old interior ones (before the t = 0 PDE points), so with
        self-adaptive PDE terms the new points get new lambdas there."""
        nonlocal sa_optimizer
        n_old = points.collocation.shape[0]
        points.collocation = with_pde_at_t0(new_collocation, points.t0_points)
        n_new = points.collocation.shape[0] - n_old
        if sa is not None and n_new and ("pde_u" in sa or "pde_mu" in sa):
            index = n_old - points.t0_points.shape[0]
            for term in ("pde_u", "pde_mu"):
                sa.insert(term, index, n_new)
            if sa_optimizer is not None:
                # New Parameters: a fresh optimiser (its moments are lost).
                sa_optimizer = sa_optimizer_cls(sa.parameters(), lr=args.sa_lr, maximize=True)

    # Fixed space-time quadrature grid for the integral penalties, and the
    # exact IC mass the mass penalty holds M(t) to.
    physics_grid = None
    if args.pde == "heat" and args.energy_penalty:
        raise SystemExit("--energy-penalty uses the Cahn-Hilliard energy; not with --pde heat")
    if args.energy_penalty or args.mass_penalty:
        n_grid = 8 if args.smoke_test else args.physics_grid
        n_times = 3 if args.smoke_test else args.physics_times
        physics_grid = quadrature_grid(lower, upper, n_grid, n_times, device=device)
        n_slice = physics_grid.weights.numel()
        u0_grid = ic_targets(physics_grid.points[:n_slice], ic=args.ic, epsilon=args.epsilon, ic_seed=args.ic_seed)
        mass0, u0_sq_mean = ic_mass(physics_grid, u0_grid)
        terms = " + ".join(name for name, on in (("energy", args.energy_penalty), ("mass", args.mass_penalty)) if on)
        print(
            f"physics penalties ({terms}): {n_grid}^{len(lower) - 1} trapezoid grid at {n_times} "
            f"time slices; IC mass M0 = {mass0:.6g}"
        )

    def compute_loss(points: TrainingPoints) -> dict[str, torch.Tensor]:
        if sa is not None and ("pde_u" in sa or "pde_mu" in sa):
            r_u, r_mu = pde_residuals(model, points.collocation, epsilon=args.epsilon, pde=args.pde)
            mean = torch.mean
            if pde_t_bins is not None:
                t = points.collocation[:, -1:]
                mean = lambda values: time_binned_mean(values, t, pde_t_bins)  # noqa: E731
            losses = {
                "pde_u": sa.term("pde_u", r_u**2, args.pde_u_weight, mean),
                "pde_mu": sa.term("pde_mu", r_mu**2, args.pde_mu_weight, mean),
            }
        else:
            loss_pde_u, loss_pde_mu = pde_residual_losses(
                model, points.collocation, epsilon=args.epsilon, pde=args.pde, window=pde_window, t_bins=pde_t_bins
            )
            losses = {
                "pde_u": args.pde_u_weight * loss_pde_u,
                "pde_mu": args.pde_mu_weight * loss_pde_mu,
            }
        # With --hard-ic the IC holds by construction: the term is ~0 with no
        # gradient, so it is left out (held-out IC still logs it as a check).
        if not args.hard_ic:
            if sa is not None and "ic" in sa:
                squared = ic_squared_errors(model, points.ic_points, points.ic_values)
                losses["ic"] = sa.term("ic", squared, args.ic_weight / torch.mean(points.ic_values**2))
            else:
                losses["ic"] = args.ic_weight * ic_loss(model, points.ic_points, points.ic_values, space_bins=ic_bins)
        if sa is not None and "bc" in sa:
            losses["bc"] = sa.term("bc", bc_squared_normals(model, points.bc_points), args.bc_weight)
        else:
            losses["bc"] = args.bc_weight * bc_loss(model, points.bc_points)
        if args.energy_penalty:
            losses["energy"] = args.energy_weight * energy_stability_loss(model, physics_grid, epsilon=args.epsilon)
        if args.mass_penalty:
            losses["mass"] = args.mass_weight * mass_conservation_loss(model, physics_grid, mass0, u0_sq_mean)
        losses["total"] = sum(losses.values())
        return losses

    def format_losses(losses: dict[str, torch.Tensor]) -> str:
        return " ".join(f"{name} {value.item():.4e}" for name, value in losses.items())

    epochs = 5 if args.smoke_test else args.epochs
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = None
    if args.plateau_patience:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.plateau_factor,
            patience=args.plateau_patience,
            threshold=args.adam_tol,
            threshold_mode="rel",
            min_lr=args.min_lr,
        )
    history: dict[str, list[float]] = {}

    def record(losses: dict[str, torch.Tensor]) -> None:
        for name, value in losses.items():
            if sa is not None and name in sa:
                # The plain term under its own name, comparable with runs
                # without --sa-terms; the optimised one under sa_<name>.
                history.setdefault(f"sa_{name}", []).append(value.item())
                value = sa.plain[name]
            history.setdefault(name, []).append(value.item())

    # Unweighted PDE residuals and IC/BC losses on fixed fresh points,
    # against the history step they were taken at -- the training loss alone
    # can't show the network overfitting its own collocation/IC/BC points.
    heldout: dict[str, list[float]] | None = None
    if args.heldout_every:
        heldout = {"step": [], "pde_u": [], "pde_mu": [], "ic": [], "bc": []}
        x_heldout = heldout_points(lower, upper, args.heldout_n, seed=args.sampling_seed + 1, device=device)
        ic_heldout, ic_values_heldout, bc_heldout = heldout_ic_bc_points(
            lower,
            upper,
            args.heldout_n_ic,
            args.heldout_n_bc,
            seed=args.sampling_seed + 2,
            epsilon=args.epsilon,
            ic=args.ic,
            ic_seed=args.ic_seed,
            device=device,
        )

    def record_heldout() -> None:
        loss_u, loss_mu = pde_residual_losses(model, x_heldout, epsilon=args.epsilon, pde=args.pde)
        heldout["step"].append(len(history["total"]))
        heldout["pde_u"].append(loss_u.item())
        heldout["pde_mu"].append(loss_mu.item())
        heldout["ic"].append(ic_loss(model, ic_heldout, ic_values_heldout).item())
        heldout["bc"].append(bc_loss(model, bc_heldout).item())

    layer_stats = LayerStatsLog(model) if args.layer_stats_every else None
    # Wall-clock seconds per optimizer phase (including logging/checkpoint
    # overhead), for comparing training cost against FEM.
    timing = {"ic_pretrain_seconds": 0.0, "adam_seconds": 0.0, "lbfgs_seconds": 0.0}
    # Kept out of `history` so its indices (and adam_steps) still mean the
    # main Adam + L-BFGS phases only.
    ic_pretrain: dict[str, list[float]] = {}
    # History indices where L-BFGS switched to a fresh or refined collocation
    # set (--lbfgs-resample-every, --lbfgs-adaptive-every); the loss jumps there.
    lbfgs_resample_steps: list[int] = []

    def checkpoint_extras() -> dict:
        extras = {"timing": dict(timing), "device_name": device_name}
        if hard_ic_fit_stats is not None:
            extras["hard_ic_fit"] = hard_ic_fit_stats
        if ic_pretrain:
            extras["ic_pretrain"] = ic_pretrain
        if lbfgs_resample_steps:
            extras["lbfgs_resample_steps"] = lbfgs_resample_steps
        if adaptive is not None and adaptive.added is not None:
            # Where the refinement put its points, and at which history step.
            extras["adaptive"] = {"points": adaptive.added.cpu(), "step": adaptive.added_step.clone()}
        if ic_adaptive is not None and ic_adaptive.added is not None:
            extras["ic_adaptive"] = {"points": ic_adaptive.added.cpu(), "step": ic_adaptive.added_step.clone()}
        if layer_stats is not None:
            extras["layer_stats"] = layer_stats.as_dict()
        if sa is not None:
            # m(lambda) per term with the points it belongs to.
            term_points = {"pde_u": points.collocation, "pde_mu": points.collocation, "ic": points.ic_points, "bc": points.bc_points}
            extras["sa"] = {
                name: {"weights": w, "points": term_points[name].detach().cpu()} for name, w in sa.as_dict().items()
            }
        return extras

    def activation_points() -> torch.Tensor:
        return points.collocation[:5000]

    # IC-only (optionally + BC) warm-up: fit u(x, 0) before the PDE terms
    # start pulling on the network. A fresh Adam so its moment estimates
    # don't carry over into the main phase.
    pretrain_epochs = min(3, args.ic_pretrain_epochs) if args.smoke_test else args.ic_pretrain_epochs
    if pretrain_epochs:
        pretrain_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        pretrain_start = time.perf_counter()
        for epoch in range(pretrain_epochs):
            pretrain_optimizer.zero_grad()
            losses = {"ic": args.ic_weight * ic_loss(model, points.ic_points, points.ic_values, space_bins=ic_bins)}
            if args.ic_pretrain_bc:
                losses["bc"] = args.bc_weight * bc_loss(model, points.bc_points)
            losses["total"] = sum(losses.values())
            losses["total"].backward()
            pretrain_optimizer.step()
            for name, value in losses.items():
                ic_pretrain.setdefault(name, []).append(value.item())
            if epoch % args.log_every == 0 or epoch == pretrain_epochs - 1:
                print(f"[ic-pretrain] epoch {epoch:5d}/{pretrain_epochs} {format_losses(losses)}")
        timing["ic_pretrain_seconds"] = time.perf_counter() - pretrain_start

    best_adam_total: float | None = None
    best_adam_state: dict[str, torch.Tensor] | None = None
    adam_stalled = 0
    save_adam_at = set(args.save_at_adam_steps)
    if 0 in save_adam_at:
        save_checkpoint(
            model, os.path.join(checkpoints_dir, "checkpoint_step000000.pt"), args, history, heldout,
            adam_steps=0, extras=checkpoint_extras(),
        )
    adam_start = time.perf_counter()
    for epoch in range(epochs):
        stats_now = layer_stats is not None and (
            epoch % args.layer_stats_every == 0 or epoch == epochs - 1
        )
        optimizer.zero_grad()
        if sa_optimizer is not None:
            sa_optimizer.zero_grad()
        losses = compute_loss(points)
        if stats_now:
            # Index of this epoch's entry in history: the stats belong to the
            # weights the loss was evaluated at, i.e. before the update.
            layer_stats.record(len(history.get("total", [])), "adam", model, losses, activation_points())
            weights_before = weight_snapshot(model)
        losses["total"].backward()
        # The loss belongs to the weights *before* this update, so snapshot
        # them now in case they turn out to be the best seen.
        if args.adam_patience:
            pre_step_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        optimizer.step()
        if sa_optimizer is not None:
            sa_optimizer.step()
        if stats_now:
            layer_stats.add_update_ratio(update_ratios(model, weights_before))
        record(losses)
        total = losses["total"].item()
        lr = optimizer.param_groups[0]["lr"]
        if epoch % args.log_every == 0 or epoch == epochs - 1:
            print(f"[adam] epoch {epoch:5d}/{epochs} lr {lr:.2e} {format_losses(losses)}")
        if heldout is not None and (epoch % args.heldout_every == 0 or epoch == epochs - 1):
            record_heldout()
        if epoch % args.checkpoint_every == 0 or len(history["total"]) in save_adam_at:
            checkpoint_path = os.path.join(checkpoints_dir, f"checkpoint_step{len(history['total']):06d}.pt")
            timing["adam_seconds"] = time.perf_counter() - adam_start
            save_checkpoint(
                model, checkpoint_path, args, history, heldout,
                adam_steps=len(history["total"]), extras=checkpoint_extras(),
            )

        new_collocation = sampler.update(model, epoch + 1)
        if new_collocation is not None:
            set_collocation(new_collocation)
            if adaptive is not None and adaptive.every and (epoch + 1) % adaptive.every == 0:
                print(f"[adam] epoch {epoch:5d}/{epochs} refined: {points.collocation.shape[0]} points")
        if ic_adaptive is not None:
            new_ic = ic_adaptive.update(model, epoch + 1)
            if new_ic is not None:
                set_ic_points(new_ic)
                print(f"[adam] epoch {epoch:5d}/{epochs} ic refined: {points.ic_points.shape[0]} IC points")

        if scheduler is not None:
            scheduler.step(total)
            new_lr = optimizer.param_groups[0]["lr"]
            if new_lr < lr:
                print(f"[adam] epoch {epoch:5d}/{epochs} plateau: lr {lr:.2e} -> {new_lr:.2e}")

        if args.adam_patience:
            if is_improvement(total, best_adam_total, args.adam_tol):
                best_adam_total = total
                best_adam_state = pre_step_state
                adam_stalled = 0
            else:
                adam_stalled += 1
                if adam_stalled >= args.adam_patience:
                    print(
                        f"[adam] early stop after epoch {epoch}/{epochs}: total loss improved by "
                        f"less than {args.adam_tol:g} (relative) for {adam_stalled} consecutive epochs"
                    )
                    break
    timing["adam_seconds"] = time.perf_counter() - adam_start

    if best_adam_state is not None:
        model.load_state_dict(best_adam_state)
        print(f"[adam] restored best weights (total {best_adam_total:.4e})")
    # --adam-patience can end Adam before --epochs, so history alone can't
    # tell where L-BFGS took over; checkpoints carry it from here on.
    adam_steps = len(history.get("total", []))
    if 0 in args.save_at_lbfgs_steps:
        # The model L-BFGS starts from (end of Adam, after any best-state restore).
        if heldout is not None and heldout["step"][-1] != adam_steps:
            record_heldout()
        save_checkpoint(
            model, os.path.join(checkpoints_dir, "lbfgs_step0000.pt"), args, history, heldout,
            adam_steps=adam_steps, extras=checkpoint_extras(),
        )
        print("[adam] saved lbfgs_step0000.pt (end of Adam)")

    if args.lbfgs_n_collocation:
        # Fresh points, not more draws from Adam's sampler: its own seed
        # (+1/+2 are the held-out sets) so they don't repeat Adam's first set.
        lbfgs_sampler = make_sampler(
            args.collocation,
            lower,
            upper,
            200 if args.smoke_test else args.lbfgs_n_collocation,
            seed=args.sampling_seed + 3,
            grid_shape=args.lbfgs_grid_shape,
            device=device,
        )
        lbfgs_sampler = with_time_window(
            lbfgs_sampler, args.collocation, lower, upper, args.dense_window, n_dense_window,
            seed=args.sampling_seed + 5, device=device,
        )
        if adaptive is not None:
            # Swap the base set but keep the points refinement has added.
            adaptive.base = lbfgs_sampler
            lbfgs_sampler = adaptive
        points.collocation = with_pde_at_t0(lbfgs_sampler.sample(), points.t0_points)
        print(f"[lbfgs] collocation: {args.collocation}, {points.collocation.shape[0]} points")
    else:
        lbfgs_sampler = sampler

    if sa is not None:
        sa.freeze()
        sa_optimizer = None
        weights = sa.as_dict()
        print("[lbfgs] self-adaptive weights frozen: " + ", ".join(
            f"{name} m in [{w.min().item():.3g}, {w.max().item():.3g}], mean {w.mean().item():.3g}"
            for name, w in weights.items()
        ))

    def make_lbfgs() -> torch.optim.LBFGS:
        return torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=20, line_search_fn="strong_wolfe")

    lbfgs_steps = 2 if args.smoke_test else args.lbfgs_steps
    lbfgs = make_lbfgs()
    last_losses: dict[str, torch.Tensor] = {}

    def closure() -> torch.Tensor:
        nonlocal last_losses
        lbfgs.zero_grad()
        losses = compute_loss(points)
        losses["total"].backward()
        record(losses)
        last_losses = losses
        return losses["total"]

    best_total: float | None = None
    stalled = 0
    lbfgs_start = time.perf_counter()
    for lbfgs_step in range(lbfgs_steps):
        resample_now = args.lbfgs_resample_every and lbfgs_step > 0 and lbfgs_step % args.lbfgs_resample_every == 0
        refine_now = (
            args.lbfgs_adaptive_every and lbfgs_step > 0 and lbfgs_step % args.lbfgs_adaptive_every == 0
            and not adaptive.full
        )
        refine_ic_now = (
            args.lbfgs_ic_adaptive_every and lbfgs_step > 0 and lbfgs_step % args.lbfgs_ic_adaptive_every == 0
            and not ic_adaptive.full
        )
        if resample_now or refine_now or refine_ic_now:
            if resample_now:
                new_collocation = lbfgs_sampler.sample()
            if refine_now:
                new_collocation = adaptive.refine(model, len(history["total"]))
            if resample_now or refine_now:
                set_collocation(new_collocation)
            if refine_ic_now:
                set_ic_points(ic_adaptive.refine(model, len(history["total"])))
            # A fresh optimizer: kept, the next step would pair this set's
            # gradient with the last set's into a bogus curvature update.
            lbfgs = make_lbfgs()
            best_total, stalled = None, 0
            lbfgs_resample_steps.append(len(history["total"]))
            action = " and ".join(
                a for a, now in (("resampled", resample_now), ("refined", refine_now), ("ic refined", refine_ic_now))
                if now
            )
            print(
                f"[lbfgs] step {lbfgs_step + 1:3d}/{lbfgs_steps} {action}: {points.collocation.shape[0]} points, "
                f"{points.ic_points.shape[0]} IC points"
            )
        stats_now = layer_stats is not None and lbfgs_step % args.layer_stats_every == 0
        if stats_now:
            # The step's first closure call evaluates these same weights, so
            # this lines up with that history entry.
            layer_stats.record(len(history["total"]), "lbfgs", model, compute_loss(points), activation_points())
            weights_before = weight_snapshot(model)
        lbfgs.step(closure)
        if stats_now:
            layer_stats.add_update_ratio(update_ratios(model, weights_before))
        timing["lbfgs_seconds"] = time.perf_counter() - lbfgs_start
        print(f"[lbfgs] step {lbfgs_step + 1:3d}/{lbfgs_steps} {format_losses(last_losses)}")
        if heldout is not None and (lbfgs_step + 1) % args.heldout_every == 0:
            record_heldout()
        if lbfgs_step + 1 in args.save_at_lbfgs_steps:
            if heldout is not None and heldout["step"][-1] != len(history["total"]):
                record_heldout()
            save_checkpoint(
                model, os.path.join(checkpoints_dir, f"lbfgs_step{lbfgs_step + 1:04d}.pt"), args, history, heldout,
                adam_steps=adam_steps, extras=checkpoint_extras(),
            )
            print(f"[lbfgs] step {lbfgs_step + 1:3d}/{lbfgs_steps} saved lbfgs_step{lbfgs_step + 1:04d}.pt")
        if lbfgs_step % args.checkpoint_every == 0:
            checkpoint_path = os.path.join(checkpoints_dir, f"checkpoint_step{len(history['total']):06d}.pt")
            save_checkpoint(
                model, checkpoint_path, args, history, heldout, adam_steps=adam_steps, extras=checkpoint_extras()
            )

        total = last_losses["total"].item()
        if is_improvement(total, best_total, args.lbfgs_tol):
            best_total = total
            stalled = 0
        else:
            stalled += 1
            if args.lbfgs_patience and stalled >= args.lbfgs_patience:
                print(
                    f"[lbfgs] early stop after step {lbfgs_step + 1}/{lbfgs_steps}: "
                    f"total loss improved by less than {args.lbfgs_tol:g} (relative) "
                    f"for {stalled} consecutive steps"
                )
                break

    if heldout is not None and (not heldout["step"] or heldout["step"][-1] != len(history["total"])):
        record_heldout()
    save_checkpoint(model, final_path, args, history, heldout, adam_steps=adam_steps, extras=checkpoint_extras())
    print(f"final model: {final_path}")


def save_checkpoint(
    model: torch.nn.Module,
    path: str,
    args: argparse.Namespace,
    history: dict[str, list[float]],
    heldout: dict[str, list[float]] | None = None,
    adam_steps: int | None = None,
    extras: dict | None = None,
) -> None:
    """Save model weights plus the metadata needed to reload them.

    Bundling `args` (the exact CLI flags this run used) and `history` (each
    weighted loss component -- "pde_u", "pde_mu", "ic", "bc", "total", and "energy" when
    --energy-penalty is enabled -- per optimizer step) alongside the weights
    means evaluate.py can reconstruct the right architecture and domain
    bounds on its own instead of having them re-supplied by hand -- and the
    loss curve survives past the training process instead of being discarded
    when it exits.

    `heldout` (with --heldout-every) is saved under its own key rather than
    in `history`: it is logged every K steps, not every step, so it can't
    share history's one-value-per-step lists. Keys are "step" (index into
    history), "pde_u" and "pde_mu" (unweighted).

    `adam_steps` is saved as "adam_steps": how many leading history entries
    are Adam epochs, the rest being L-BFGS closure evaluations (see
    src/pinn/run_summary.py::adam_step_count).

    `extras` are merged in as further top-level keys: train.py passes
    "timing" (adam_seconds, lbfgs_seconds) and, with --layer-stats-every,
    "layer_stats" (src/pinn/layer_stats.py::LayerStatsLog.as_dict).
    """
    checkpoint = {"model_state": model.state_dict(), "args": vars(args), "history": history}
    if heldout is not None:
        checkpoint["heldout"] = heldout
    if adam_steps is not None:
        checkpoint["adam_steps"] = adam_steps
    if extras:
        checkpoint.update(extras)
    torch.save(checkpoint, path)


if __name__ == "__main__":
    cli_args = parse_args()
    train(cli_args)
