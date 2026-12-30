"""Do the networks stand in a queue like the following model?

python imitation/evaluate_queue.py

Test 1: a line of eight people. The first one walks, stops for 3 s and walks on.
        Everybody gets exactly the same situation.
Test 2: the whole queue, 15 people at a counter, with seeds that were not used for training.
Compared: the teacher, the network trained on the queue, the two walking networks
from the airplane (never trained on a queue; for them a rule brings the first
person to the counter) and the old design that only sees distances.
Saves queue_learned.png.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_following import load_policy as load_walk     # imports torch first
from train_queue import load_policy
from scenes.queue_following import PX_PER_M, TIMESTEP, LearnedQueue, TeacherQueue, rules

MOVING, STANDING = 0.10, 0.05    # m/s
MAX_TIME = 300


def line_test(make):
    """Speeds of eight people. The first one is moved by hand, the others decide."""
    random.seed(0)
    sim = make(8)
    for i, agent in enumerate(sim.agents):
        agent.position.x = 100 - i * 0.9 * PX_PER_M
        agent.max_speed = (0.60 + 0.02 * i) * PX_PER_M
        agent.setData("service", 1e9)
    front, speeds = sim.agents[0], []
    for frame in range(round(14 / TIMESTEP)):
        t = frame * TIMESTEP
        wanted = 0.0 if 5 <= t < 8 else 0.6
        now = front.velocity.x / PX_PER_M
        x = front.position.x + now * PX_PER_M * TIMESTEP
        now += np.clip(wanted - now, -TIMESTEP, TIMESTEP)     # 1 m/s^2
        sim.frame()
        front.position.x, front.velocity.x = x, now * PX_PER_M
        speeds.append([a.velocity.x / PX_PER_M for a in sim.agents])
    return np.array(speeds)


def start_delays(speed):
    """After the person ahead starts to walk: how long until I start (s)?

    speed: frames x people, front person first, NaN when somebody is gone.
    """
    starts = []
    for column in speed.T:
        found, standing = [], True
        for f, v in enumerate(column):
            if v > MOVING and standing:
                found.append(f)
                standing = False
            elif v < STANDING:
                standing = True
        starts.append(np.array(found))
    delays = []
    for ahead, me in zip(starts, starts[1:]):
        for f in ahead:
            later = me[(me >= f) & (me < f + 3 / TIMESTEP)]
            if len(later):
                delays.append((later[0] - f) * TIMESTEP)
    return delays


def queue_test(make, seed):
    random.seed(seed)
    sim = make(15)
    everyone = list(sim.agents)
    speeds, places, gaps, backward = [], [], [], 0
    while not sim.done() and sim.time < MAX_TIME:
        last = [a.position.x for a in everyone]
        sim.frame()
        backward += sum(a.position.x < x - 0.01 for a, x in zip(everyone, last))
        waiting = {a.id for a in sim.agents}
        speeds.append([a.velocity.x / PX_PER_M if a.id in waiting else np.nan for a in everyone])
        places.append([(a.position.x - rules.COUNTER_X) / PX_PER_M if a.id in waiting else np.nan
                       for a in everyone])
        gaps += [(a.position.x - b.position.x) / PX_PER_M for a, b in zip(sim.agents, sim.agents[1:])]
    speeds, places = np.array(speeds), np.array(places)
    return {"done": sim.done(), "time": sim.time, "smallest gap": min(gaps),
            "mean gap": np.mean(gaps), "delay": np.median(start_delays(speeds) or [np.nan]),
            "standing": np.mean(speeds[~np.isnan(speeds)] < STANDING),
            "backward": backward,
            "limit": 100 * getattr(sim, "stopped_by_limit", 0) / max(1, getattr(sim, "decisions", 1)),
            }, speeds, places


def earlier_version():
    """The student's network, from its recording on the website (10 people)."""
    replay = json.loads((HERE.parent / "data" / "replays" / "queue-10.json").read_text())
    x = np.full((len(replay["frames"]), 10), np.nan)
    for f, frame in enumerate(replay["frames"]):
        for i, px, *_ in frame:
            x[f, i] = (px - rules.COUNTER_X) / PX_PER_M
    return np.gradient(x, TIMESTEP, axis=0), x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 111)))
    parser.add_argument("--out", default="queue_learned.png")
    args = parser.parse_args()

    queue, distance = load_policy("policy"), load_policy("policy_only_distance")
    rule_walk, people_walk = load_walk("policy"), load_walk("policy_people")
    makers = {
        "teacher (following model)": lambda n: TeacherQueue(n),
        "network trained on the queue": lambda n: LearnedQueue(queue, n),
        "airplane network, our rules": lambda n: LearnedQueue(rule_walk, n, True),
        "airplane network, real people": lambda n: LearnedQueue(people_walk, n, True),
        "old design: distance -> speed": lambda n: LearnedQueue(distance, n, True),
    }

    print("Test 1: a line behind somebody who stops for 3 s")
    lines = {name: line_test(make) for name, make in makers.items()}
    teacher = lines["teacher (following model)"]
    for name, speeds in lines.items():
        print(f"  {name:32s} speed off by {np.abs(speeds - teacher)[:, 1:].mean():.3f} m/s")

    print(f"Test 2: 15 people at the counter, mean of {len(args.seeds)} unseen seeds")
    shown = {}
    for name, make in makers.items():
        results = [queue_test(make, seed) for seed in args.seeds]
        r = [result[0] for result in results]
        shown[name] = results[0][1:]
        mean = {k: np.mean([x[k] for x in r]) for k in r[0]}
        print(f"  {name:32s} done {sum(x['done'] for x in r)}/{len(r)}, {mean['time']:.0f} s, "
              f"gap {mean['mean gap']:.2f} m (smallest {min(x['smallest gap'] for x in r):.2f}), "
              f"start delay {mean['delay']:.2f} s, standing {100 * mean['standing']:.0f}%, "
              f"backward {mean['backward']:.0f}, limit {mean['limit']:.1f}%", flush=True)
    old_speed, old_place = earlier_version()
    print(f"  {'earlier version (student)':32s} start delay "
          f"{np.median(start_delays(old_speed) or [np.nan]):.2f} s, "
          f"standing {100 * np.mean(old_speed[~np.isnan(old_speed)] < STANDING):.0f}%")
    shown["earlier version (student)"] = old_speed, old_place

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes.flat, ["earlier version (student)", *makers]):
        speed, place = shown[name]
        frames = np.arange(len(place))[:: 2]
        for i in range(place.shape[1]):
            points = ax.scatter(frames * TIMESTEP, place[frames, i], c=speed[frames, i], s=2,
                                cmap="viridis", vmin=0, vmax=0.6)
        ax.set(title=name, xlim=(0, 40), ylim=(-13, 0.5))
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("distance to the counter (m)")
    fig.colorbar(points, ax=axes, label="speed (m/s)")
    fig.savefig(args.out, dpi=110)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
