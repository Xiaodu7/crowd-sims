"""Teach the walking network with real people instead of our rules.

python imitation/train_people.py        # needs the data, see people_data.py

The network sees the same four numbers as in train_following.py. The difference:
real bodies swing with every step, so the acceleration of one moment is mostly
noise. We teach how the speed changes over the next second instead.

On the oval nobody ever stands still with free space ahead, but in an airplane
people do. For situations the experiment does not contain, and only for those,
we add examples from our rules (--no-fill leaves them out).
Then the network walks on the oval by itself, in runs it has never seen.
Saves airplane_following/policy_people.pt and people_learned.png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from people_data import AROUND, FRAME, load_runs
from scenes.airplane_following import MAX_ACCEL, MAX_GAP
from train_bc import BCPolicy
from train_following import HIDDEN, OUT, load_policy

from airplane import CLOSE_GAP_M, CLOSE_UP_S, FOLLOW_RANGE_M, MIN_GAP_M      # py/airplane.py
from following import FollowingModel                                        # py/following.py

LOOK = round(1.0 / FRAME)        # learn the change of speed over the next second
EDGE = 100                       # leave out the first and last 4 s of every run


def see(gap, speed, leader_speed, v_pref):
    """The same four numbers as observe() in scenes/airplane_following.py."""
    far = gap >= MAX_GAP
    return np.stack([np.minimum(gap, MAX_GAP), speed, np.where(far, v_pref, leader_speed),
                     np.broadcast_to(v_pref, gap.shape)], axis=-1).astype(np.float32)


def examples(runs):
    x, y, weight = [], [], []
    for run in runs:
        t = np.arange(EDGE, len(run["speed"]) - EDGE, 3)
        speed = run["speed"]
        x.append(see(run["gap"][t], speed[t], speed[t][:, run["leader"]],
                     run["v_pref"]).reshape(-1, 4))
        y.append(((speed[t + LOOK] - speed[t]) / (LOOK * FRAME)).ravel())
        # Runs with 40 people have ten times more examples than runs with 4.
        weight.append(np.full(y[-1].shape, len(y[-1]) ** -0.5))
    return [torch.tensor(np.concatenate(a).astype(np.float32)) for a in (x, y, weight)]


def situation(x):
    """Sort examples into boxes by gap, own speed and speed of the leader."""
    box = np.floor(np.asarray(x)[:, :3] / (0.25, 0.15, 0.15)).astype(int).clip(0, 99)
    return box @ (10000, 100, 1)


def fill_gaps(x):
    """Examples from our rules for situations that (almost) no real person was in."""
    if not (OUT / "teacher_data.npz").exists():
        raise SystemExit("Run train_following.py first: it writes the examples of our rules.")
    data = np.load(OUT / "teacher_data.npz")
    boxes, count = np.unique(situation(x), return_counts=True)
    new = ~np.isin(situation(data["x"]), boxes[count >= 20])
    print(f"{new.sum()} examples from our rules for situations missing in the experiment")
    return torch.tensor(data["x"][new]), torch.tensor(data["y"][new])


def train(runs, epochs, seed, fill=True):
    torch.manual_seed(seed)
    x, y, weight = examples([r for r in runs if not r["test"]])
    print(f"{len(x)} examples from {sum(not r['test'] for r in runs)} runs")
    if fill:
        more_x, more_y = fill_gaps(x)
        x, y = torch.cat([x, more_x]), torch.cat([y, more_y])
        weight = torch.cat([weight, torch.full((len(more_x),), weight.mean().item())])
    y, weight = y[:, None] / MAX_ACCEL, weight[:, None] / weight.mean()
    mean, std = x.mean(0), x.std(0)
    x = (x - mean) / std
    model = BCPolicy(4, 1, HIDDEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(1, epochs + 1):
        total = 0.0
        for batch in torch.randperm(len(x)).split(4096):
            optimizer.zero_grad()
            loss = (weight[batch] * (model(x[batch]) - y[batch]) ** 2).mean()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        scheduler.step()
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch}: error {1000 * total / len(x):.3f}", flush=True)
    torch.save({"model": model.state_dict(), "mean": mean, "std": std, "columns": [0, 1, 2, 3]},
               OUT / "policy_people.pt")


# ---------- Walking on the oval without help ----------
def walk_network(run, policy, seconds=100, real_speeds=False):
    """Everyone starts at their real place, standing still or with their real speed."""
    place = run["place"][EDGE].copy()
    leader = run["leader"]
    wrap = run["gap"][EDGE] - (place[leader] - place)
    speed = run["speed"][EDGE].copy() if real_speeds else np.zeros(len(place))
    places, speeds = [], []
    for _ in range(round(seconds / FRAME)):
        gap = place[leader] + wrap - place
        speed = np.maximum(speed + policy(see(gap, speed, speed[leader], run["v_pref"])) * FRAME, 0)
        place = place + speed * FRAME
        places.append(place)
        speeds.append(speed)
    return np.array(places), np.array(speeds)


def walk_rules(run, seconds=100, dt=0.01):
    """The rules of py/airplane.py on the same oval."""
    model = FollowingModel(dt=dt, px_per_m=1.0, min_gap_m=MIN_GAP_M)
    order = np.argsort(-(run["place"][EDGE] % AROUND))             # front to back
    place, speed = (run["place"][EDGE] % AROUND)[order], np.zeros(len(order))
    v_pref, places, speeds = run["v_pref"][order], [], []
    for step in range(round(seconds / dt)):
        # On a circle the last person is also ahead of the first one.
        lane = [{"id": "image", "s": place[-1] + AROUND, "v": speed[-1], "v_pref": v_pref[-1]}]
        lane += [{"id": i, "s": place[i], "v": speed[i], "v_pref": v_pref[i]}
                 for i in range(len(place))]
        wanted = model.step(lane)
        new_place, ahead = place.copy(), place[-1] + AROUND
        for i in range(len(place)):
            v, gap = wanted[i], ahead - place[i]
            if gap > FOLLOW_RANGE_M:
                v = speed[i] + (v_pref[i] - speed[i]) / 0.5 * dt
            elif gap > CLOSE_GAP_M:
                v = max(v, min((gap - CLOSE_GAP_M) / CLOSE_UP_S, v_pref[i], speed[i] + dt))
            new_place[i] = max(place[i], min(place[i] + v * dt, ahead - MIN_GAP_M))
            ahead = new_place[i]
        speed, place = (new_place - place) / dt, new_place
        if step % 4 == 0:
            places.append(place)
            speeds.append(speed)
    return np.array(places), np.array(speeds)


def test(runs, out):
    policy = load_policy("policy_people")
    tests = sorted((r for r in runs if r["test"]), key=lambda r: len(r["people"]))
    late = slice(round(40 / FRAME), None)              # after everyone got going
    count, real, network, rules = [], [], [], []
    shown = {}
    print("\nMean speed on the oval, runs never used for training (m/s)")
    for run in tests:
        n = len(run["people"])
        a, b = walk_network(run, policy), walk_rules(run)
        count.append(n)
        real.append(run["speed"][EDGE:-EDGE].mean())
        network.append(a[1][late].mean())
        rules.append(b[1][late].mean())
        print(f"  {n:2d} people: real {real[-1]:.2f}, network {network[-1]:.2f}, "
              f"our rules {rules[-1]:.2f}", flush=True)
        shown[n] = (run, a, b)
    real, network, rules = map(np.array, (real, network, rules))
    print(f"Mean error: network {np.abs(network - real).mean():.3f}, "
          f"our rules {np.abs(rules - real).mean():.3f}")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), layout="constrained")
    ax = axes[0]
    ax.plot(count, real, "o", color="black", ms=9, label="real people")
    ax.plot(count, network, "^", color="#2a78d6", ms=8, label="network")
    ax.plot(count, rules, "x", color="#d6602a", ms=8, mew=2, label="our rules")
    ax.set(xlabel="people on the oval (15 m)", ylabel="mean speed (m/s)",
           title="Runs the network has never seen", ylim=(0, None))
    ax.legend()
    run, a, b = shown[20]
    window = slice(EDGE + 1000, EDGE + 2000)
    views = [("real people", run["place"][window], run["speed"][window]),
             ("network", a[0][1000:2000], a[1][1000:2000]),
             ("our rules", b[0][1000:2000], b[1][1000:2000])]
    for ax, (name, place, speed) in zip(axes[1:], views):
        t = np.repeat(np.arange(len(place))[::5, None] * FRAME, place.shape[1], axis=1)
        points = ax.scatter(t, place[::5] % AROUND, c=speed[::5], s=2, vmin=0, vmax=0.8)
        ax.set(title=f"{name}, 20 people", xlabel="time (s)")
    axes[1].set_ylabel("position on the oval (m)")
    fig.colorbar(points, ax=axes[3], label="speed (m/s)")
    fig.savefig(out, dpi=110)
    print("Saved", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-fill", action="store_true")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--out", default="people_learned.png")
    args = parser.parse_args()
    runs = load_runs()
    if not args.test_only:
        train(runs, args.epochs, args.seed, not args.no_fill)
    test(runs, args.out)


if __name__ == "__main__":
    main()
