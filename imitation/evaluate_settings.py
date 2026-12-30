"""Is one network with a flag as good as a separate network for every setting?

python imitation/evaluate_settings.py                 # needs the networks of train_settings.py

Test 1: every setting with runs that were not used for training.
Test 2: the same queue, only the flag changes. Does the flag control how people walk?
Test 3: one person stands behind somebody who stands. Who starts to close the gap?
Saves settings_compared.png.
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_following as airplane                   # imports torch first
import evaluate_queue as queue
import train_people as oval
from people_data import FRAME, load_runs
from scenes.airplane_following import LearnedScene, TeacherScene
from scenes.queue_following import LearnedQueue, TeacherQueue
from train_decisions import load_decision
from train_settings import OUT, SETTINGS, load_policy

QUEUE_SEEDS, AIRPLANE_SEEDS = range(101, 106), range(101, 104)
LATE = slice(round(40 / FRAME), None)                   # oval: after everyone got going
DOOR = load_decision("step_out"), load_decision("give_way")


def stop_error(setting, walk):
    """Mean speed difference to the teacher in a line behind somebody who stops (m/s)."""
    if setting == "queue":
        a = queue.line_test(lambda n: LearnedQueue(walk, n))
        b = queue.line_test(TeacherQueue)
    else:
        random.seed(0)
        a, _ = airplane.line_test(LearnedScene(walk, *DOOR))
        random.seed(0)
        b, _ = airplane.line_test(TeacherScene())
    return np.abs(a - b)[:, 1:].mean()


def test_all(policies, runs):
    """policies: setting -> walk function. Returns one number per test."""
    r = {"queue stop": stop_error("queue", policies["queue"])}
    q = [queue.queue_test(lambda n: LearnedQueue(policies["queue"], n), s)[0] for s in QUEUE_SEEDS]
    r["queue time"] = np.mean([x["time"] for x in q])
    r["queue gap"] = np.mean([x["mean gap"] for x in q])
    r["queue done"] = np.mean([x["done"] for x in q])
    r["airplane stop"] = stop_error("airplane", policies["airplane"])
    a = []
    for s in AIRPLANE_SEEDS:
        random.seed(s)
        a.append(airplane.full_test(LearnedScene(policies["airplane"], *DOOR))[0])
    r["airplane time"] = np.mean([x["time"] for x in a])
    r["airplane out"] = np.mean([x["out"] for x in a])
    r["oval error"] = np.mean([abs(oval.walk_network(run, policies["oval"])[1][LATE].mean()
                                   - run["speed"][oval.EDGE:-oval.EDGE].mean()) for run in runs])
    return r


def teacher():
    q = [queue.queue_test(TeacherQueue, s)[0] for s in QUEUE_SEEDS]
    a = []
    for s in AIRPLANE_SEEDS:
        random.seed(s)
        a.append(airplane.full_test(TeacherScene())[0])
    return {"queue time": np.mean([x["time"] for x in q]), "queue gap": np.mean([x["mean gap"] for x in q]),
            "airplane time": np.mean([x["time"] for x in a])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="trainings to compare")
    parser.add_argument("--small", action="store_true", help="also the flag networks with 32 units")
    parser.add_argument("--out", default="settings_compared.png")
    args = parser.parse_args()
    # Without the runs with 4 people: they also tell us everyone's preferred speed.
    runs = [r for r in load_runs() if r["test"] and len(r["people"]) > 4]

    kinds = {"separate networks": "policy_only_{}", "one network, flag": "policy",
             "one network, no flag": "policy_no_flag"}
    if args.small:
        kinds |= {"flag, 32 units": "policy_32units", "no flag, 32 units": "policy_no_flag_32units"}
    results = {"our rules": [teacher()]}
    print("  ".join(f"{k}: {v:.2f}" for k, v in results["our rules"][0].items()))
    for kind, file in kinds.items():
        results[kind] = []
        for seed in args.seeds:
            name = file + (f"_{seed}" if seed else "")
            r = test_all({s: load_policy(name.format(s), s) for s in SETTINGS}, runs)
            results[kind].append(r)
            print(f"{kind:22s} {seed}  " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)

    print("\nThe same queue, only the flag changes")
    for flag in SETTINGS:
        gaps, times, delays = [], [], []
        for seed in args.seeds:
            walk = load_policy("policy" + (f"_{seed}" if seed else ""), flag)
            for s in QUEUE_SEEDS:
                r = queue.queue_test(lambda n: LearnedQueue(walk, n, first_by_rule=True), s)[0]
                gaps.append(r["mean gap"]), times.append(r["time"]), delays.append(r["delay"])
        print(f"  flag {flag:9s} gap {np.mean(gaps):.2f} m, {np.mean(times):.0f} s, "
              f"start delay {np.mean(delays):.2f} s")

    shown = [("queue stop", "Queue: speed error (m/s)"), ("airplane stop", "Airplane: speed error (m/s)"),
             ("oval error", "Oval, real people: speed error (m/s)")]
    colors = ["#8a8f98", "#2a78d6", "#d6602a"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), layout="constrained")
    for ax, (key, title) in zip(axes, shown):
        for i, kind in enumerate(list(kinds)[:3]):
            values = [r[key] for r in results[kind]]
            ax.bar(i, np.mean(values), color=colors[i], width=0.65)
            ax.plot([i] * len(values), values, "o", color="black", ms=4)
        ax.set_xticks(range(3), ["separate\nnetworks", "one network\nwith flag", "one network\nno flag"])
        ax.set(title=title, ylim=(0, 0.18))
        ax.spines[["top", "right"]].set_visible(False)

    print("\nStanding behind somebody who stands: acceleration (m/s^2) with every flag")
    ax, gap = axes[3], np.linspace(0.45, 1.5, 106)
    still = np.zeros_like(gap)
    for setting, color in zip(SETTINGS, ("#7b4fa3", "#b8860b", "#2f8f5b")):
        states = np.c_[gap, still, still, still + 0.8, still]
        a = np.mean([load_policy("policy" + (f"_{seed}" if seed else ""), setting)(states)
                     for seed in args.seeds], axis=0)
        print(f"  flag {setting:9s}" + "  ".join(f"{g:.1f} m: {np.interp(g, gap, a):5.2f}"
                                                  for g in (0.5, 0.7, 0.9, 1.2)))
        ax.plot(gap, a, color=color, lw=2.2, label=f"flag: {setting}")
    ax.set(title="Same network, same situation, other flag",
           xlabel="gap to a person who stands (m)", ylabel="starts to walk (m/s²)", ylim=(-0.6, 1.2))
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.out, dpi=130)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
