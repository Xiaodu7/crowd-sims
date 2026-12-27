"""Walkway: original vs following. Prints numbers and saves a space-time plot.

python py/plot_walkway.py                  # seeds 1 2 3
python py/plot_walkway.py --seeds 1
"""
import argparse
import itertools
import math
import random

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt
from pygame.math import Vector2

import utils
from agent import Agent
from physics import update_agent
from wall import Wall
from walkway_following import BELT_WIDTH, BELT_X, BELT_Y, LEAVE_X, PX_PER_M, WalkwayScene

TIMESTEP = 0.05


class OriginalScene:
    """The rules of walkway.py without a window (that file runs on import)."""

    def __init__(self):
        self.time = 0.0
        self.walls = [Wall(180, True, Vector2(300, y)) for y in (345, 330, 270, 255)]
        self.agents = [Agent(i, utils.get_position(150, 210, 150, 450), 3, 15, 90, 15, 3, 15, 15)
                       for i in range(75)]

    def step(self):
        for a in self.agents:
            a.position.y = min(max(a.position.y, 3), 597)
            a.target.y = 337.5 if a.position.y > 300 else 262.5
            a.target.x = 202.5
            if 210 <= a.position.x <= 390:
                boost = 255 < a.position.y < 345 and a.position.y != 300
                a.max_speed = 22.5 if boost else 15
            near_entry = abs(a.position.x - 202.5) <= 22.5
            in_walkway = 330 < a.position.y < 345 or 255 < a.position.y < 270
            if (in_walkway and (near_entry or a.position.x >= 210)) or a.position.x >= 375:
                a.target.x = 900
        for a in self.agents:
            update_agent(a, self.agents, TIMESTEP)
        for a in self.agents:
            for wall in self.walls:
                wall.collision_resolve(a)
        self.time += TIMESTEP

    def visible(self):
        return [a for a in self.agents if a.position.x < LEAVE_X * PX_PER_M]

    def done(self):
        return not self.visible()


SCENES = {
    "original": OriginalScene,
    "airport, following only": lambda: WalkwayScene("airport", passing=False, pairs=False),
    "airport, with passing": lambda: WalkwayScene("airport", pairs=False),
    "airport, passing and pairs": lambda: WalkwayScene("airport"),
    "40% stand right, walk left": lambda: WalkwayScene("stand right"),
}


def simulate(name, seed, max_time):
    random.seed(seed)
    scene = SCENES[name]()
    dots = []                    # time, place, speed on the lower walkway
    last, entered, trips, walkers = {}, {}, [], []
    backward, min_dist, last_exit = 0, float("inf"), 0.0
    frame = 0
    while scene.time < max_time and not scene.done():
        scene.step()
        frame += 1
        now, on_belt = {}, []
        for p in scene.visible():
            x, y = p.position.x / PX_PER_M, p.position.y / PX_PER_M
            now[p.id] = x
            for belt, center in enumerate(BELT_Y):
                if BELT_X[0] <= x <= BELT_X[1] and abs(y - center) < BELT_WIDTH / 2:
                    on_belt.append((belt, x, y))
                    entered.setdefault(p.id, scene.time)
                    if p.id in last:
                        speed = (x - last[p.id]) / TIMESTEP
                        backward += speed < -0.01
                        if belt == 1 and frame % 4 == 0:
                            dots.append((scene.time, x - BELT_X[0], speed))
            if x > BELT_X[1] and last.get(p.id, 99) <= BELT_X[1] and p.id in entered:
                trips.append(scene.time - entered[p.id])
                last_exit = scene.time
                if not getattr(p, "stands", False):
                    walkers.append(trips[-1])
        for a, b in itertools.combinations(on_belt, 2):
            if a[0] == b[0]:
                min_dist = min(min_dist, math.dist(a[1:], b[1:]))
        last = now
    average = sum(trips) / max(1, len(trips))
    walking = sum(walkers) / max(1, len(walkers))
    print(f"seed {seed}  {name}: {len(trips)}/75 through, last at {last_exit:.0f} s, "
          f"time on belt {average:.1f} s (walkers {walking:.1f} s), "
          f"min distance {min_dist:.2f} m, backward {backward}, "
          f"side changes {getattr(scene, 'lane_changes', 0)}", flush=True)
    return dots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--max-time", type=float, default=120)
    parser.add_argument("--out", default="walkway_compare.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 5, figsize=(21, 4.4), sharex=True, sharey=True,
                             layout="constrained")
    for seed in args.seeds:
        for ax, name in zip(axes, SCENES):
            dots = simulate(name, seed, args.max_time)
            if seed == args.seeds[0] and dots:             # plot the first seed
                t, x, v = zip(*dots)
                points = ax.scatter(t, x, c=v, s=3, cmap="viridis", vmin=0, vmax=2)
                ax.set_title(name)
                ax.set_xlabel("time (s)")
    axes[0].set_ylabel("position along the walkway (m)")
    fig.colorbar(points, ax=axes, label="speed over the ground (m/s)")
    fig.savefig(args.out, dpi=130)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
