"""Does the first Adam step overwrite the random readout direction?

For one or more runs, prints per checkpoint (in training order) the readout
u-row and mu-row: cosine to the init row and the row norm, plus the total
training loss at that step. The init comes from checkpoints/checkpoint_step000000.pt
(--save-at-adam-steps 0) or, if missing, is rebuilt from the weight seed as in
kernel_spectrum.py. Needs no training.

Readout-overwrite hypothesis: a readout weight starts at ~0.147*oi (Xavier std
sqrt(2/102) times --output-init-scale) and Adam moves each weight by ~lr per
step, so for oi < lr/0.147 the first step replaces the init direction (cos to
init near chance, ~0.1 in 100-D) and for oi >> lr/0.147 it is kept.

Usage:
    python scripts/readout_direction.py <run_name_or_dir> [<run> ...]
"""

from __future__ import annotations

import glob
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kernel_spectrum import build_init  # noqa: E402
from src.pinn.run_paths import run_dir_for  # noqa: E402


def readout(state: dict) -> torch.Tensor:
    keys = [k for k in state if k.endswith(".weight") and k.startswith("model.")]
    last = max(keys, key=lambda k: int(k.split(".")[1]))
    return state[last].detach().double().cpu()


def checkpoints(run_dir: str, adam_steps: int) -> list[tuple[str, int, str]]:
    """(label, history index, path) in training order."""
    out = []
    for path in glob.glob(os.path.join(run_dir, "checkpoints", "checkpoint_step*.pt")):
        n = int(re.search(r"checkpoint_step(\d+)\.pt$", path).group(1))
        if n <= adam_steps:
            out.append((f"adam{n}", n, path))
    out.sort(key=lambda c: c[1])
    lb = []
    for path in glob.glob(os.path.join(run_dir, "checkpoints", "lbfgs_step*.pt")):
        n = int(re.search(r"lbfgs_step(\d+)\.pt$", path).group(1))
        if n > 0:
            lb.append((f"lbfgs{n}", -1, path))
    out += sorted(lb, key=lambda c: int(c[0][5:]))
    out.append(("final", -1, os.path.join(run_dir, "final.pt")))
    return out


def main() -> None:
    for run in sys.argv[1:]:
        run_dir = run if os.path.isdir(run) else run_dir_for(run)
        final_path = os.path.join(run_dir, "final.pt")
        final = torch.load(final_path, map_location="cpu", weights_only=False)
        adam_steps = final.get("adam_steps", len(final["history"]["total"]))
        total = final["history"]["total"]
        init_path = os.path.join(run_dir, "checkpoints", "checkpoint_step000000.pt")
        if os.path.exists(init_path):
            w0 = readout(torch.load(init_path, map_location="cpu", weights_only=False)["model_state"])
        else:
            init, _, _ = build_init(final_path)
            w0 = readout(init.state_dict())
        args = final["args"]
        print(f"\n{os.path.basename(run_dir)}")
        print(f"  lr {args.get('lr')}  oi {args.get('output_init_scale', 1.0)}  s {args.get('output_scale', 1.0)}"
              f"  Adam steps {adam_steps}  threshold lr/0.147 = {args.get('lr', 1e-3) / 0.147:.2g}")
        print(f"  {'state':>10} {'loss':>10} {'cos_u':>7} {'|W_u|':>9} {'cos_mu':>7} {'|W_mu|':>9}")
        print(f"  {'init':>10} {'':>10} {1.0:7.3f} {w0[0].norm():9.3g} {1.0:7.3f} {w0[1].norm():9.3g}")
        seen = set()
        for label, idx, path in checkpoints(run_dir, adam_steps):
            if label in seen or not os.path.exists(path):
                continue
            seen.add(label)
            w = readout(torch.load(path, map_location="cpu", weights_only=False)["model_state"])
            # Checkpoint after n Adam steps: history[n] is the loss at exactly these weights.
            loss = f"{total[idx]:.4g}" if 0 <= idx < len(total) else ""
            if label == "adam0":
                continue
            cos = [float(torch.nn.functional.cosine_similarity(w[i], w0[i], dim=0)) for i in range(2)]
            print(f"  {label:>10} {loss:>10} {cos[0]:7.3f} {w[0].norm():9.3g} {cos[1]:7.3f} {w[1].norm():9.3g}")


if __name__ == "__main__":
    main()
