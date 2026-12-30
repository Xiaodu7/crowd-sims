"""Teach a small network to stand in a queue like the following model.

python imitation/train_queue.py                     # a few minutes on a CPU
python imitation/train_queue.py --only-distance     # for comparison: gap -> speed, the old design

The same steps as in train_following.py, only the scene is different:
1. The teacher (py/queue.py, following model) runs the queue many times.
2. Every frame we write down what each person sees and how they accelerate.
3. The network learns: what I see -> my acceleration.
Whole runs are kept apart for validation. evaluate_queue.py tests with other seeds.
Saves queue_following/policy.pt.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes.queue_following import MAX_ACCEL, STATE_NAMES, TIMESTEP, TeacherQueue
from train_bc import BCPolicy

OUT = Path(__file__).resolve().parent / "queue_following"
TRAIN_SEEDS, VALIDATION_SEEDS = range(1001, 1061), range(1061, 1076)
PEOPLE = (8, 20)                 # a different length in every run
SPACING = (0.5, 1.6)             # different distances at the start (m)
DISTURB = 0.02
HIDDEN = (32, 32)                # same size as the other networks
MAX_SPEED = 1.0                  # scale for the old design


def collect(seeds, disturb):
    states, actions = [], []
    for seed in seeds:
        random.seed(seed)
        sim = TeacherQueue(random.randint(*PEOPLE), disturb, SPACING)
        while not sim.done():
            sim.frame()
        states += sim.states
        actions += sim.actions
    return np.array(states, np.float32), np.array(actions, np.float32)


def load_policy(name="policy"):
    """Return a function: states (n, 5) -> accelerations (n,)."""
    saved = torch.load(OUT / f"{name}.pt", weights_only=True)
    model = BCPolicy(len(saved["columns"]), 1, HIDDEN)
    model.load_state_dict(saved["model"])
    model.eval()

    def policy(states):
        x = (torch.as_tensor(states[:, saved["columns"]]) - saved["mean"]) / saved["std"]
        with torch.no_grad():
            out = model(x)[:, 0].numpy()
        if "own_speed" not in saved["sees"]:       # old design: the answer is a speed
            return (out * MAX_SPEED - states[:, 1]) / TIMESTEP
        return out * MAX_ACCEL
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-distance", action="store_true")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    print("Collecting examples from the teacher")
    x, y = collect(TRAIN_SEEDS, DISTURB)
    xv, yv = collect(VALIDATION_SEEDS, 0.0)
    print(f"{len(x)} training and {len(xv)} validation examples")

    sees = ["gap", "first"] if args.only_distance else list(STATE_NAMES)
    columns = [STATE_NAMES.index(name) for name in sees]
    print("The network sees:", ", ".join(sees))
    scale, target = MAX_ACCEL, "acceleration"
    if args.only_distance:             # the speed in the next frame instead
        y, yv = x[:, 1] + y * TIMESTEP, xv[:, 1] + yv * TIMESTEP
        scale, target = MAX_SPEED, "speed"
    x, xv = torch.tensor(x[:, columns]), torch.tensor(xv[:, columns])
    y, yv = torch.tensor(y)[:, None] / scale, torch.tensor(yv)[:, None] / scale
    mean, std = x.mean(0), x.std(0)
    x, xv = (x - mean) / std, (xv - mean) / std

    torch.manual_seed(args.seed)
    model = BCPolicy(len(columns), 1, HIDDEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best, best_state = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in torch.randperm(len(x)).split(2048):
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x[batch]), y[batch]).backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            error = nn.functional.mse_loss(model(xv), yv).item()
        if error < best:
            best = error
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch}: explains {100 * (1 - error / yv.var().item()):.1f}% "
                  f"of the {target} on unseen runs", flush=True)

    name = "policy_only_distance" if args.only_distance else "policy"
    torch.save({"model": best_state, "mean": mean, "std": std, "columns": columns, "sees": sees},
               OUT / f"{name}.pt")
    print(f"Best: {100 * (1 - best / yv.var().item()):.1f}%. Saved {OUT / name}.pt")


if __name__ == "__main__":
    main()
