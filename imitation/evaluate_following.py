"""Did the network learn the following dynamics? Let it drive the passengers.

python imitation/evaluate_following.py

Test 1: a leader walks, stops for 3 s and walks on; seven people follow.
        The teacher and the network get exactly the same situation.
Test 2: the full airplane with random seeds the network has never seen.
Saves following_learned.png.
"""
import argparse
import itertools
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes.airplane_following import (AISLE_X, EXIT_Y, EXITED, EXITING, PX_PER_M,
                                       LearnedScene, TeacherScene)
from train_decisions import load_decision
from train_following import load_policy


def line_test(scene):
    """Speeds of eight people in a line; the first one stops from 4 s to 7 s."""
    line = scene.agents[:8]
    for i, agent in enumerate(line):
        agent.state, agent.in_aisle, agent.polite = EXITING, True, False
        agent.position.x, agent.position.y = AISLE_X, 270 - i * 15
        agent.velocity.y = 0.0
        agent.v_pref = (1.0 + 0.04 * i) * PX_PER_M
    scene.agents = line
    scene.orders = [[] for _ in scene.orders]
    scene.leftRows = scene.rightRows = [[] for _ in scene.leftRows]
    speeds, places = [], []
    while scene.time < 12:
        if abs(scene.time - 4) < 0.01:
            line[0].luggage = 3.0
        scene.step()
        speeds.append([a.velocity.y / PX_PER_M for a in line])
        places.append([(a.position.y - 165) / PX_PER_M for a in line])
    return np.array(speeds), np.array(places)


def full_test(scene, max_time=400):
    dots, min_gap, backward, frame, last = [], 99.0, 0, 0, {}
    speeds = []
    while scene.time < max_time and not scene.done():
        scene.step()
        frame += 1
        lane = scene.get_lane()
        for a in lane:
            backward += a.position.y < last.get(a.id, -1) - 0.01
            last[a.id] = a.position.y
            if a.in_aisle:
                speeds.append(a.velocity.y / PX_PER_M)
            if frame % 4 == 0:
                dots.append((scene.time, (EXIT_Y - a.position.y) / PX_PER_M,
                             a.velocity.y / PX_PER_M))
        for a, b in itertools.pairwise(lane):
            min_gap = min(min_gap, (a.position - b.position).length() / PX_PER_M)
    return {"out": sum(a.state == EXITED for a in scene.agents), "time": scene.time,
            "speed": np.mean(speeds), "standing": np.mean(np.array(speeds) < 0.05),
            "min_gap": min_gap, "backward": backward,
            "limit": 100 * getattr(scene, "stopped_by_limit", 0)
            / max(1, 5 * getattr(scene, "decisions", 1))}, dots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    parser.add_argument("--out", default="following_learned.png")
    args = parser.parse_args()

    learned, distance = load_policy("policy"), load_policy("policy_only_distance")
    step_out, give_way = load_decision("step_out"), load_decision("give_way")
    makers = {"teacher (following model)": TeacherScene,
              "networks": lambda: LearnedScene(learned, step_out, give_way),
              "old design: distance -> speed": lambda: LearnedScene(distance)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharey="row", layout="constrained")

    print("Test 1: a line behind a leader who stops")
    teacher = None
    for ax, (name, make) in zip(axes[0], makers.items()):
        random.seed(0)
        speeds, places = line_test(make())
        if teacher is None:
            teacher = speeds, places
        else:
            print(f"  {name}: speed off by {np.abs(speeds - teacher[0])[:, 1:].mean():.3f} m/s, "
                  f"position off by {np.abs(places - teacher[1])[:, 1:].mean():.2f} m on average")
        t = np.arange(1, len(speeds) + 1) * 0.05
        for i in range(8):
            ax.plot(t, speeds[:, i], color=plt.cm.viridis(i / 8), lw=2 if i == 0 else 1.3,
                    label="leader" if i == 0 else f"person {i + 1}" if i in (1, 7) else None)
        ax.set_title(name)
        ax.set_xlabel("time (s)")
    axes[0, 0].set_ylabel("speed (m/s), the leader stops at 4 s")
    axes[0, 0].legend(loc="lower right")

    print("Test 2: the full airplane, unseen seeds")
    for ax, (name, make) in zip(axes[1], makers.items()):
        for seed in args.seeds:
            random.seed(seed)
            r, dots = full_test(make())
            print(f"  {name}, seed {seed}: {r['out']}/102 out in {r['time']:.0f} s, "
                  f"mean speed {r['speed']:.2f} m/s, standing {100 * r['standing']:.0f}%, "
                  f"min gap {r['min_gap']:.2f} m, backward {r['backward']}, "
                  f"limit used {r['limit']:.1f}%", flush=True)
            if seed == args.seeds[0]:
                t, y, v = zip(*dots)
                points = ax.scatter(t, y, c=v, s=1.5, cmap="viridis", vmin=0, vmax=1.3)
        ax.set_xlabel("time (s)")
        ax.set_xlim(0, 250)
    axes[1, 0].set_ylabel("distance to the exit (m)")
    axes[1, 0].set_ylim(17, 0)
    fig.colorbar(points, ax=axes[1], label="speed (m/s)")
    fig.savefig(args.out, dpi=120)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
