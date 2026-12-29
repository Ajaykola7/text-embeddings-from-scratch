"""Train a text embedding model on story halves.

    python3 train.py --run main        # or small-batch, nested, tenth

Needs TinyStoriesV2-GPT4-train.txt in ../datasets/tinystories/download. Writes weights/<run>.pt and
results/training_<run>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch

from embed import data
from embed.model import Embedder, save

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = {
    "main": {},
    "small-batch": {"rows": 32},                      # 31 wrong passages to refuse at each step in place of 255
    "nested": {"nested": (32, 64, 128, 192)},         # the first 32, 64 and 128 numbers must work on their own too
    "tenth": {"stories": 10_000},                     # a tenth of the stories
}


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def fit(model, first, second, steps, rows, device, seed=0, peak=5e-4, report=False, every=500):
    """Train on pairs of token rows. Each step draws `rows` stories; the other stories in the batch are the wrong answers."""
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.AdamW(model.parameters(), peak, weight_decay=0.01)
    first, second = torch.from_numpy(first), torch.from_numpy(second)
    history = []
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = peak * min(1.0, (step + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        pick = torch.from_numpy(rng.choice(len(first), rows, replace=False))
        model.train()
        loss = model.loss(first[pick].to(device), second[pick].to(device))
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if (step + 1) % every == 0 or step + 1 == steps:
            history.append({"step": step + 1, "loss": loss.item(), "temperature": 1 / model.sharpness.exp().item()})
            if report:
                print("  ".join(f"{k} {v:.4g}" for k, v in history[-1].items()), flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=RUNS, default="main")
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--steps", type=int, default=3000)
    arguments = parser.parse_args()
    settings = {"rows": 256, "nested": (), "stories": 100_000, **RUNS[arguments.run]}
    device = pick_device()
    try:
        first, second, vocabulary = data.prepare(arguments.data)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    first, second = first[:settings["stories"]], second[:settings["stories"]]
    torch.manual_seed(0)
    model = Embedder(len(vocabulary), nested=settings["nested"]).to(device)
    begin = time.time()
    history = fit(model, first, second, arguments.steps, settings["rows"], device, report=True)
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    save(model.cpu(), ROOT / f"weights/{arguments.run}.pt", run=arguments.run)
    record = {"run": arguments.run, "settings": {**settings, "nested": list(settings["nested"])}, "steps": arguments.steps, "vocabulary": len(vocabulary),
              "parameters": sum(p.numel() for p in model.parameters()), "minutes": (time.time() - begin) / 60, "history": history}
    (ROOT / f"results/training_{arguments.run}.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
