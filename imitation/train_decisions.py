"""Teach two small networks the yes/no decisions in the airplane.

python imitation/train_decisions.py

step_out: do I step into the aisle now?
give_way: do I stop and let a waiting row go first?
The teacher is the same as in train_following.py. Walking itself is learned there.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes.airplane_following import GIVE_WAY_NAMES, STEP_OUT_NAMES, TeacherScene
from train_following import DISTURB, HIDDEN, MAX_TIME, OUT, TRAIN_SEEDS, VALIDATION_SEEDS

NAMES = {"step_out": STEP_OUT_NAMES, "give_way": GIVE_WAY_NAMES}


def make_network(inputs):
    return nn.Sequential(nn.Linear(inputs, HIDDEN[0]), nn.ReLU(),
                         nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(),
                         nn.Linear(HIDDEN[1], 1))          # above 0 means yes


def collect(seeds, disturb):
    logs = {"step_out": [], "give_way": []}
    for seed in seeds:
        random.seed(seed)
        scene = TeacherScene(disturb=disturb)
        while scene.time < MAX_TIME and not scene.done():
            scene.step()
        logs["step_out"] += scene.step_out_log
        logs["give_way"] += scene.give_way_log
        print(f"  seed {seed} done", flush=True)
    return {name: (np.array([s for s, _ in log], np.float32),
                   np.array([a for _, a in log], np.float32)) for name, log in logs.items()}


def load_decision(name):
    """Return a function: one state -> True or False. Plain numpy, because it is
    asked very often with one person at a time."""
    saved = torch.load(OUT / f"{name}.pt", weights_only=True)
    w = [saved["model"][f"{i}.{part}"].numpy() for i in (0, 2, 4) for part in ("weight", "bias")]
    mean, std = saved["mean"].numpy(), saved["std"].numpy()

    def decide(state):
        x = (np.asarray(state, np.float32) - mean) / std
        x = np.maximum(w[0] @ x + w[1], 0)
        x = np.maximum(w[2] @ x + w[3], 0)
        return bool((w[4] @ x + w[5])[0] > 0)
    return decide


def train(name, data, validation, epochs):
    x, y = (torch.tensor(a) for a in data)
    xv, yv = (torch.tensor(a) for a in validation)
    print(f"\n{name}: {len(x)} examples, {100 * y.mean():.1f}% yes")
    print("The network sees:", ", ".join(NAMES[name]))
    mean, std = x.mean(0), x.std(0)
    x, xv = (x - mean) / std, (xv - mean) / std
    model = make_network(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    # "Yes" is rare. Count each one more, so the network does not always say no.
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.sqrt((1 - y.mean()) / y.mean()))
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(x)).split(2048):
            optimizer.zero_grad()
            loss(model(x[batch])[:, 0], y[batch]).backward()
            optimizer.step()
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0:
            with torch.no_grad():
                said_yes = model(xv)[:, 0] > 0
            yes = yv > 0.5
            print(f"epoch {epoch}: teacher yes -> network yes {100 * said_yes[yes].float().mean():.1f}%, "
                  f"teacher no -> network no {100 * (~said_yes[~yes]).float().mean():.1f}%", flush=True)
    torch.save({"model": model.state_dict(), "mean": mean, "std": std}, OUT / f"{name}.pt")
    print("Saved", OUT / f"{name}.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    print("Collecting examples from the teacher")
    data = collect(TRAIN_SEEDS, DISTURB)
    validation = collect(VALIDATION_SEEDS, 0.0)
    torch.manual_seed(args.seed)
    for name in NAMES:
        train(name, data[name], validation[name], args.epochs)


if __name__ == "__main__":
    main()
