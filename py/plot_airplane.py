"""Space-time plot of the airplane aisle: original, following, and following with luggage.

python py/plot_airplane.py                  # first 450 simulated seconds
python py/plot_airplane.py --max-time 120
"""
import argparse
import random

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt

from airplane import AirplaneScene, DOOR_OPENS_S, EXITING, EXITED, EXIT_Y, PX_PER_M


def simulate(name, model, luggage, seed, max_time):
    random.seed(seed)
    scene = AirplaneScene(model, luggage)
    times, places, speeds = [], [], []
    last_y = {}                  # id -> y in the previous frame
    backward = 0                 # times someone in the aisle moved backward
    min_dist = float("inf")      # smallest distance between neighbors
    frame = 0

    while scene.time < max_time and not scene.done():
        scene.step()
        frame += 1
        lane = [a for a in scene.agents if a.state == EXITING]
        lane.sort(key=lambda a: a.position.y, reverse=True)

        for a in lane:
            if a.id in last_y and a.position.y < last_y[a.id] - 0.01:
                backward += 1
            last_y[a.id] = a.position.y
        for front, back in zip(lane, lane[1:]):
            dist = (front.position - back.position).length() / PX_PER_M
            min_dist = min(min_dist, dist)

        if frame % 4 == 0:       # record every 0.2 s
            for a in lane:
                times.append(scene.time)
                places.append((EXIT_Y - a.position.y) / PX_PER_M)
                speeds.append(max(0.0, a.velocity.y) / PX_PER_M)
        if frame % 400 == 0:
            print(f"  {name}: {scene.time:.0f} s simulated")

    out = sum(a.state == EXITED for a in scene.agents)
    since_open = scene.time - (DOOR_OPENS_S if luggage else 0)
    print(f"{name}: {out}/{len(scene.agents)} out after {scene.time:.0f} s "
          f"({60 * out / since_open:.0f} per minute after the door opened), "
          f"min distance {min_dist:.2f} m, backward moves {backward}")
    return times, places, speeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-time", type=float, default=450)
    parser.add_argument("--out", default="airplane_compare.png")
    args = parser.parse_args()

    scenes = [("original", "original", False),
              ("following, no luggage", "following", False),
              ("following, with luggage", "following", True)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (name, model, luggage) in zip(axes, scenes):
        times, places, speeds = simulate(name, model, luggage, args.seed, args.max_time)
        dots = ax.scatter(times, places, c=speeds, s=2, cmap="viridis",
                          vmin=0, vmax=1.3)
        ax.set_title(name)
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("distance to exit (m)")
    axes[0].set_ylim(17, 0)      # exit at the top
    fig.colorbar(dots, ax=axes, label="speed along the aisle (m/s)")
    fig.savefig(args.out, dpi=150)
    print("Saved", args.out)


if __name__ == "__main__":
    main()