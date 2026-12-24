"""Subway: boarding in files vs everyone looking for a way to the door.

python py/plot_subway.py                 # numbers for seeds 1-5, plot of the first
"""
import argparse
import itertools
import math
import random

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt

from subway_crowd import CrowdSubwayScene
from subway_following import (ARRIVED, DOOR_X, DOORS, GONE, THROUGH, UNITS_PER_M,
                              SubwayScene, wall_boxes)

SCENES = {"before: following in files": SubwayScene,
          "now, normal": lambda: CrowdSubwayScene("normal"),
          "now, rush": lambda: CrowdSubwayScene("rush")}


def simulate(name, seed, max_time=90):
    random.seed(seed)
    scene = SCENES[name]()
    boarding = [p for p in scene.people if p.boarding]
    paths = {p.id: [] for p in scene.people}
    start, started = {}, set()   # distance to the door when boarding starts there
    crossed = {}                 # id -> time and place of stepping in
    off_done, min_dist, most_abreast, mixed = {}, float("inf"), 0, 0
    while scene.time < max_time and not scene.done():
        scene.step()
        for p in scene.visible():
            paths[p.id].append((p.x, p.y))
        for d in range(len(DOORS)):      # who stands where when boarding starts at a door
            if d not in started and any(p.door == d and p.state == THROUGH for p in boarding):
                started.add(d)
                start.update({p.id: math.dist((p.x, p.y), (DOOR_X, DOORS[d]))
                              for p in boarding if p.door == d})
        for p in scene.people:
            if p.boarding and p.x > DOOR_X and p.id not in crossed:
                crossed[p.id] = (scene.time, p.y - DOORS[p.door])
            if not p.boarding and p.x < DOOR_X:
                off_done.setdefault(p.id, scene.time)
        here = scene.visible()
        for a, b in itertools.combinations(here, 2):
            if abs(a.x - b.x) < 2:
                min_dist = min(min_dist, math.dist((a.x, a.y), (b.x, b.y)))
        for d in range(len(DOORS)):
            in_door = [p for p in here if p.door == d and abs(p.x - DOOR_X) < 1.5]
            most_abreast = max(most_abreast, sum(p.boarding for p in in_door))
            mixed += len({p.boarding for p in in_door}) == 2

    # Overtaking: pairs at one door who got in in the other order than they stood.
    swaps = pairs = 0
    for a, b in itertools.combinations(boarding, 2):
        if (a.door == b.door and a.id in crossed and b.id in crossed
                and a.id in start and b.id in start):
            pairs += 1
            swaps += (start[a.id] - start[b.id]) * (crossed[a.id][0] - crossed[b.id][0]) < 0
    inside = sum(p.state == ARRIVED for p in scene.people)
    out = sum(p.state == GONE for p in scene.people)
    last_in = max(t for t, _ in crossed.values()) if crossed else 0
    print(f"seed {seed}  {name}: {inside}/{len(boarding)} on, {out}/{len(scene.people) - len(boarding)} off, "
          f"last off {max(off_done.values()):.1f} s, last on {last_in:.1f} s, "
          f"overtaking {100 * swaps / max(1, pairs):.0f}% of pairs, "
          f"most side by side in a door {most_abreast}, "
          f"both directions in a door {mixed * 0.05 / len(DOORS):.1f} s, "
          f"min distance {min_dist / UNITS_PER_M:.2f} m", flush=True)
    return paths, boarding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--out", default="subway_compare.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharex=True, sharey=True,
                             layout="constrained")
    for seed in args.seeds:
        for ax, name in zip(axes, SCENES):
            paths, boarding = simulate(name, seed)
            if seed != args.seeds[0]:
                continue
            for x0, y0, x1, y1 in wall_boxes():
                ax.fill([x0, x1, x1, x0], [y0, y0, y1, y1], color="0.3")
            for p in boarding:
                x, y = zip(*paths[p.id])
                ax.plot(x, y, lw=1.1, alpha=0.8)
            ax.set_title(name)
            ax.set_aspect("equal")
            ax.set_xlim(15, 50)
            ax.set_ylim(-24, 24)                           # the two middle doors
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Paths of the people boarding (platform left, train right)")
    fig.savefig(args.out, dpi=130)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
