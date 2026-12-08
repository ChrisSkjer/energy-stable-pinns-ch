"""Exact 1D heat-equation reference for a --pde heat PINN run.

Solves u_t = m u_xx on [0, L] with no-flux walls exactly as a cosine series,

    u(x, t) = sum_k c_k cos(k pi x / L) exp(-m (k pi / L)^2 t),

with c_k the cosine coefficients of the 1D initial condition (exact for
"cosine": one mode), and writes them as results/heat_exact_dim1_<ic>_t<T>/
fem_fields.npz in the FEM's 1D format (x, t, u, mu), mu = u as in the mixed
heat residual. So it drops in wherever a 1D FEM run goes:

    python scripts/heat_exact_1d.py --ic cosine --t-max 0.01
    python -m src.pinn.plot_1d --checkpoint <run>.pt \
        --fem-fields results/heat_exact_dim1_cosine_t0.01/fem_fields.npz

No diagnostics CSV is written: the CH free energy does not apply to heat.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common.initial_conditions import initial_condition_1d  # noqa: E402
from src.pinn.losses import DEFAULT_EPSILON  # noqa: E402


def cosine_coefficients(u0: np.ndarray, x: np.ndarray, length: float, n_modes: int) -> np.ndarray:
    """(n_modes,) coefficients c_k, k = 0.., of u0 on the uniform grid x,
    by the trapezoid rule: c_0 = mean, c_k = (2/L) int u0 cos(k pi x/L) dx."""
    w = np.full(x.size, x[1] - x[0])
    w[[0, -1]] *= 0.5
    k = np.arange(n_modes)
    basis = np.cos(np.pi * np.outer(k, x) / length)
    c = 2.0 / length * basis @ (w * u0)
    c[0] *= 0.5
    return c


def heat_solution(c: np.ndarray, x: np.ndarray, t: np.ndarray, length: float, m: float) -> np.ndarray:
    """(nt, nx) u(x, t) of the cosine series."""
    q = np.pi * np.arange(c.size) / length
    decay = np.exp(-m * np.outer(t, q**2))  # (nt, K)
    return (decay * c) @ np.cos(np.outer(q, x))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ic", default="cosine")
    p.add_argument("--ic-seed", type=int, default=0)
    p.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON, help="Only for the IC profile")
    p.add_argument("--m", type=float, default=1.0, help="Diffusivity (the PINN's mobility m)")
    p.add_argument("--x-max", type=float, default=1.0)
    p.add_argument("--t-max", type=float, default=0.01)
    p.add_argument("--nx", type=int, default=1001)
    p.add_argument("--nt", type=int, default=1001)
    p.add_argument("--n-modes", type=int, default=200, help="Cosine modes kept (cosine IC needs 5)")
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    x = np.linspace(0.0, args.x_max, args.nx)
    t = np.linspace(0.0, args.t_max, args.nt)
    u0 = initial_condition_1d(args.ic, x, epsilon=args.epsilon, seed=args.ic_seed)
    c = cosine_coefficients(u0, x, args.x_max, args.n_modes)
    u = heat_solution(c, x, t, args.x_max, args.m)
    print(f"IC reconstruction max error: {np.abs(u[0] - u0).max():.2e} (max|u0| {np.abs(u0).max():.2e})")

    out = args.output_dir or os.path.join("results", f"heat_exact_dim1_{args.ic}_t{args.t_max:g}")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "fem_fields.npz")
    np.savez(path, x=x, t=t, u=u, mu=u)
    print(f"wrote {path}: u(T) / u(0) max ratio {np.abs(u[-1]).max() / np.abs(u0).max():.3f}")


if __name__ == "__main__":
    main()
