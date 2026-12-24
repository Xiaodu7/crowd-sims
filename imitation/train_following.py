"""Teach a small network to walk in the airplane aisle like the following model.

python imitation/train_following.py                     # a few minutes on a CPU
python imitation/train_following.py --only-distance     # for comparison: gap -> speed, the old design

1. The teacher (following model) empties the airplane several times.
2. Every frame we write down what each person sees and how they accelerate.
3. The network learns: what I see -> my acceleration.
Whole runs are kept apart for validation, as in train_bc.py.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes.airplane_following import MAX_ACCEL, STATE_NAMES, TIMESTEP, TeacherScene
from train_bc import BCPolicy

OUT = Path(__file__).resolve().parent / "airplane_following"
TRAIN_SEEDS = range(1, 13)
VALIDATION_SEEDS = range(13, 16)       # evaluate_following.py uses seeds from 101
MAX_TIME = 400
DISTURB = 0.02
HIDDEN = (32, 32)                      # same size as the earlier airplane network
MAX_SPEED = 1.6                        # scale for the old design


def collect(seeds, disturb):
    states, actions = [], []
    for seed in seeds:
        random.seed(seed)
        scene = TeacherScene(disturb=disturb)
        while scene.time < MAX_TIME and not scene.done():
            scene.step()
        states += scene.states
        actions += scene.actions
        print(f"  seed {seed}: airplane empty after {scene.time:.0f} s, "
              f"{len(states)} examples so far", flush=True)
    return np.array(states, np.float32), np.array(actions, np.float32)


def load_policy(name="policy"):
    """Return a function: states (n, 4) -> accelerations (n,)."""
    saved = torch.load(OUT / f"{name}.pt", weights_only=True)
    model = BCPolicy(len(saved["columns"]), 1, HIDDEN)
    model.load_state_dict(saved["model"])
    model.eval()
    columns = saved["columns"]

    def policy(states):
        x = (torch.as_tensor(states[:, columns]) - saved["mean"]) / saved["std"]
        with torch.no_grad():
            out = model(x)[:, 0].numpy()
        if columns == [0]:             # old design: the answer is a speed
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

    data_file = OUT / "teacher_data.npz"
    if data_file.exists():
        data = np.load(data_file)
        x, y, xv, yv = (data[k] for k in ("x", "y", "xv", "yv"))
        print("Using", data_file)
    else:
        print("Collecting examples from the teacher")
        x, y = collect(TRAIN_SEEDS, DISTURB)
        xv, yv = collect(VALIDATION_SEEDS, 0.0)
        np.savez_compressed(data_file, x=x, y=y, xv=xv, yv=yv)
    print(f"{len(x)} training and {len(xv)} validation examples")

    columns = [0] if args.only_distance else list(range(len(STATE_NAMES)))
    print("The network sees:", ", ".join(STATE_NAMES[c] for c in columns))
    torch.manual_seed(args.seed)
    scale, target = MAX_ACCEL, "acceleration"
    if args.only_distance:             # the speed in the next frame instead
        y, yv = x[:, 1] + y * TIMESTEP, xv[:, 1] + yv * TIMESTEP
        scale, target = MAX_SPEED, "speed"
    x, xv = torch.tensor(x[:, columns]), torch.tensor(xv[:, columns])
    y, yv = torch.tensor(y)[:, None] / scale, torch.tensor(yv)[:, None] / scale
    mean, std = x.mean(0), x.std(0)
    x, xv = (x - mean) / std, (xv - mean) / std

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
    torch.save({"model": best_state, "mean": mean, "std": std, "columns": columns},
               OUT / f"{name}.pt")
    print(f"Best: {100 * (1 - best / yv.var().item()):.1f}%. Saved {OUT / name}.pt")


if __name__ == "__main__":
    main()
