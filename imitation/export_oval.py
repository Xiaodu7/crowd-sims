"""Export the Juelich oval for the web replay viewer: real people next to the network.

python imitation/export_oval.py         # needs the data, see people_data.py

Left oval: the real people. Right oval: the network that learned from real people
(policy_people.pt). Both start with the same people, the same places and the same
speeds. After that the network walks alone and never sees the real people again.
Only runs that were not used for training.
When there is a video of the run (oval_video.py), it lies to the left of both ovals.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_people import EDGE, load_policy, walk_network     # imports torch first
from people_data import CURVE, FRAME, SMOOTH_S, STRAIGHT, load_runs, path_xy
from oval_video import AREA
from replay_export import write_web_replay

# One run for every number of people, all from the same series. The runs with 4
# people are left out: they also tell us everyone's preferred speed.
RUNS = [f"single_file_gender_random_1_{i}" for i in (6, 8, 9, 11, 12, 14)]
SECONDS = 100
FPS = 20                         # the data has 25 frames per second
PX_PER_M = 10                    # true size: the characters are 18 px (6 units) = 1.8 m tall
APART = 5.6                      # metres between the middles of the two ovals
PATH_WIDTH = 0.8                 # metres, from the experiment
SIZE = 600


def to_frames(values):
    """From 25 to 20 frames per second."""
    old, new = np.arange(len(values)) * FRAME, np.arange(SECONDS * FPS) / FPS
    return np.stack([np.interp(new, old, column) for column in values.T], axis=1)


def oval(label, middle, x, y, speed, first_id, way):
    """Pixels for the replay. y points up in the data and down in the replay."""
    return {
        "px": to_frames(SIZE / 2 + (middle + x) * PX_PER_M),
        "py": to_frames(SIZE / 2 - y * PX_PER_M),
        "info": {
            "label": label, "center": [SIZE / 2 + middle * PX_PER_M, SIZE / 2],
            "straight": STRAIGHT * PX_PER_M, "radius": CURVE * PX_PER_M,
            "width": PATH_WIDTH * PX_PER_M, "way": way,
            "ids": [first_id, first_id + x.shape[1] - 1],
            # mean speed of everyone in every second (m/s)
            "speed": [round(float(s.mean()), 2)
                      for s in np.split(speed[:round(SECONDS / FRAME)], SECONDS)],
        },
    }


def main():
    runs, policy = {run["name"]: run for run in load_runs()}, load_policy("policy_people")
    print("people   mean speed (m/s)   smallest gap (m)   speed goes up and down by (m/s)")
    print("          real  network       real  network       real  network")
    for name in RUNS:
        run = runs[name]
        assert run["test"], f"{name} was used for training"
        n = len(run["people"])
        place, speed = walk_network(run, policy, SECONDS, real_speeds=True)
        real = slice(EDGE + 1, EDGE + 1 + len(place))         # the same moments
        x, y = (gaussian_filter1d(run[k], SMOOTH_S / FRAME, axis=0, mode="nearest")[real]
                for k in "xy")
        ovals = [oval("Real people", -APART / 2, x, y, run["speed"][real], 0, run["way"]),
                 oval("Network", APART / 2, *path_xy(place * run["way"]), speed, n, run["way"])]

        wrap = run["gap"][EDGE] - (run["place"][EDGE][run["leader"]] - run["place"][EDGE])
        gap = place[:, run["leader"]] + wrap - place
        print(f"{n:6d}   {run['speed'][real].mean():7.2f}  {speed.mean():7.2f}"
              f"    {run['gap'][real].min():7.2f}  {gap.min():7.2f}"
              f"    {run['speed'][real].std(0).mean():7.2f}  {speed.std(0).mean():7.2f}")

        px, py = (np.concatenate([o[k] for o in ovals], axis=1).round(2) for k in ("px", "py"))
        replay = {
            "version": 1, "scene": "oval", "agent_count": n,
            "width": SIZE, "height": SIZE, "fps": FPS, "complete": True,
            "checkpoint": "airplane_following/policy_people.pt",
            "source": "Paetzke et al., Forschungszentrum Jülich, doi:10.34735/ped.2021.5",
            "run": name, "walls": [],
            "ovals": [o["info"] for o in ovals],
            "frames": [[[i, float(px[f, i]), float(py[f, i]), 4] for i in range(2 * n)]
                       for f in range(len(px))],
        }
        video = f"videos/oval-{n}.mp4"
        if (HERE.parent / "data" / video).exists():
            w, h = (2 * a * PX_PER_M for a in AREA)
            replay["video"] = {"file": video, "label": "Original video",
                               "rect": [SIZE / 2 - 1.5 * APART * PX_PER_M - w / 2, (SIZE - h) / 2, w, h]}
        write_web_replay(replay, HERE.parent)


if __name__ == "__main__":
    main()
