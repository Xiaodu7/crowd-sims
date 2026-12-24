"""Check the pushing rules of subway_crowd.py against real people.

python py/entrance_data.py             # numbers and entrance_compare.png

Real people walk toward a 0.5 m wide entrance gate, 11 to 75 at a time, once in a
hurry and once relaxed. We put our simulated people at the same starting places,
in front of the same gate, and compare.

Data, Forschungszentrum Juelich, Pedestrian Dynamics Data Archive (name the source):
    Adrian, Boltes, Holl, Sieben, Seyfried, doi:10.34735/ped.2018.1  (tracks)
    Lugering, Uesten, Sieben, doi:10.34735/ped.2022.4               (who pushes)
Put trajectories_txt.zip and 2022_effect_on_pushing_rating_data.zip into
imitation/people_data/. Reading the ratings needs: pip install openpyxl
"""
import argparse
import io
import itertools
import math
import random
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # save to a file, no window
import matplotlib.pyplot as plt
import numpy as np

import subway_crowd
import subway_following
from subway_crowd import CrowdSubwayScene
from subway_following import DOOR_X, GONE, THROUGH, UNITS_PER_M, Person

FOLDER = Path(__file__).resolve().parent.parent / "imitation" / "people_data"
FPS = 25
GATE_M = 0.5
NAMES = {1: "falling behind", 2: "just walking", 3: "mild pushing", 4: "strong pushing"}


# ---------- Real people ----------
def load_runs():
    runs = {}
    with zipfile.ZipFile(FOLDER / "trajectories_txt.zip") as files:
        for name in sorted(files.namelist()):
            if not name.endswith(".txt") or "MACOSX" in name:
                continue
            rows = np.loadtxt(io.TextIOWrapper(files.open(name)))
            people = {}
            for i in np.unique(rows[:, 0]):
                track = rows[rows[:, 0] == i]
                people[int(i)] = track[np.argsort(track[:, 1])][:, 1:4]      # frame, x, y
            number, _, width, mood = Path(name).stem.split("_")
            runs[number] = {"people": people, "width": int(width) / 10,
                            "crowd": "normal" if mood == "h-" else "rush"}
    return runs


def load_ratings():
    import openpyxl
    ratings = {}
    with zipfile.ZipFile(FOLDER / "2022_effect_on_pushing_rating_data.zip") as files:
        for name in files.namelist():
            if name.endswith("jointversion.xlsx") and "MACOSX" not in name:
                sheet = openpyxl.load_workbook(io.BytesIO(files.read(name)))["Tabelle2"]
                ratings[Path(name).name[:3]] = [
                    row for row in sheet.iter_rows(min_row=2, max_col=3, values_only=True)
                    if None not in row and row[2] > 0]
    return ratings


def positions(run):
    """Everyone's place in every frame: (frames, people, 2), empty = not there."""
    ids = list(run["people"])
    last = int(max(t[-1, 0] for t in run["people"].values())) + 1
    places = np.full((last, len(ids), 2), np.nan)
    for k, i in enumerate(ids):
        track = run["people"][i]
        places[track[:, 0].astype(int), k] = track[:, 1:]
    return ids, places


def who_pushes(runs, ratings):
    print("Real people, share of all rated seconds and of all people")
    for crowd in ("normal", "rush"):
        seconds, people, near = [], [], {True: [], False: []}
        for number, rows in ratings.items():
            if runs[number]["crowd"] != crowd:
                continue
            ids, places = positions(runs[number])
            column = {i: k for k, i in enumerate(ids)}
            pushing = {}
            for i, frame, rating in rows:
                seconds.append(rating)
                pushing.setdefault(i, []).append(rating >= 3)
                if i in column and frame < len(places):
                    here = places[frame]
                    me = here[column[i]]
                    if me[1] > 0.3:                       # still in front of the gate
                        distance = np.hypot(*(here - me).T)
                        distance[column[i]] = np.nan
                        if not np.isnan(distance).all():
                            near[rating >= 3].append(np.nanmin(distance))
            people += [np.mean(v) for v in pushing.values()]
        seconds, people = np.array(seconds), np.array(people)
        print(f"  {crowd}: " + ", ".join(f"{NAMES[k]} {100 * np.mean(seconds == k):.0f}%"
                                         for k in NAMES))
        print(f"    never push {100 * np.mean(people == 0):.0f}%, more than half of the time "
              f"{100 * np.mean(people > 0.5):.0f}%, nearest person: pushing "
              f"{np.median(near[True]):.2f} m, not pushing {np.median(near[False]):.2f} m")


# ---------- Our people in the same experiment ----------
class EntranceScene(CrowdSubwayScene):
    """subway_crowd.py with one 0.5 m door, no train and nobody getting off."""

    def __init__(self, places, width, crowd):
        subway_following.OFF_PER_DOOR = subway_following.ON_PER_DOOR = 0
        super().__init__(crowd)
        half, side = GATE_M / 2 * UNITS_PER_M, width / 2 * UNITS_PER_M
        self.walls = [(DOOR_X - 0.5, half, DOOR_X + 0.5, 60), (DOOR_X - 0.5, -60, DOOR_X + 0.5, -half),
                      (-60, side, DOOR_X, 60), (-60, -60, DOOR_X, -side)]
        for x, y in places:
            person = Person(len(self.people), DOOR_X - y * UNITS_PER_M, x * UNITS_PER_M, 0, True)
            self.add_crowd_traits(person)
            self.people.append(person)

    def train_offset(self):
        return 0.0

    def door_opening(self):
        return 1.0

    def step(self):
        super().step()
        for p in self.people:
            if p.x > DOOR_X + 1.5:
                p.state = GONE


def measure(ids, places, seconds):
    """Same measurements for real and simulated people. places in metres, gate at y = 0."""
    start = np.array([np.hypot(*places[np.flatnonzero(~np.isnan(places[:, k, 0]))[0], k])
                      for k in range(len(ids))])
    passed = np.full(len(ids), np.nan)
    for k in range(len(ids)):
        through = np.flatnonzero(places[:, k, 1] < 0)
        if len(through):
            passed[k] = through[0] * seconds
    done = np.flatnonzero(~np.isnan(passed))
    pairs = [(start[a] - start[b]) * (passed[a] - passed[b]) < 0
             for a, b in itertools.combinations(done, 2)]
    near = []
    for here in places[::round(1 / seconds)]:
        waiting = here[here[:, 1] > 0.3]
        for a in range(len(waiting)):
            distance = np.hypot(*(waiting - waiting[a]).T)
            distance[a] = np.inf
            if len(waiting) > 1:
                near.append(distance.min())
    times = np.sort(passed[done])
    return {"through": len(done), "last": times[-1], "swaps": 100 * np.mean(pairs),
            "flow": (len(times) - 1) / (times[-1] - times[0]), "near": np.median(near)}


def simulate(run, seed):
    random.seed(seed)
    places = [track[0, 1:] for track in run["people"].values()]
    scene = EntranceScene(places, run["width"], run["crowd"])
    frames = []
    while not scene.done() and scene.time < 200:
        frames.append([[p.y / UNITS_PER_M, (DOOR_X - p.x) / UNITS_PER_M] if p.state != GONE
                       else ([0, -0.01] if p.id not in gone else [np.nan, np.nan])
                       for gone in [getattr(scene, "gone", set())] for p in scene.people])
        scene.gone = {p.id for p in scene.people if p.state == GONE}
        scene.step()
    frames.append([[0, -0.01] if p.state == GONE and p.id not in scene.gone else [np.nan, np.nan]
                   for p in scene.people])
    return np.array(frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="entrance_compare.png")
    args = parser.parse_args()
    subway_following.DOORS[:] = [0]                       # one door for this test
    subway_crowd.DOOR_HALF = GATE_M / 2 * UNITS_PER_M

    runs = load_runs()
    who_pushes(runs, load_ratings())
    print("\nThe same experiment, real people / our people")
    results = {"normal": [], "rush": []}
    for number, run in runs.items():
        ids, places = positions(run)
        real = measure(ids, places, 1 / FPS)
        ours = measure(ids, simulate(run, 1), subway_following.TIMESTEP)
        results[run["crowd"]].append((len(ids), real, ours))
        print(f"  {number} {run['crowd']:6s} {len(ids)} people, {run['width']} m wide: "
              f"last {real['last']:.0f} / {ours['last']:.0f} s, "
              f"flow {real['flow']:.2f} / {ours['flow']:.2f} per s, "
              f"overtaking {real['swaps']:.0f} / {ours['swaps']:.0f}%, "
              f"nearest person {real['near']:.2f} / {ours['near']:.2f} m"
              + ("" if ours["through"] == len(ids) else f"  ONLY {ours['through']} THROUGH"),
              flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for ax, (key, title) in zip(axes, [("flow", "People through the gate per second"),
                                       ("swaps", "Overtaking (% of pairs)"),
                                       ("near", "Distance to the nearest person (m)")]):
        for crowd, color in (("normal", "#2a78d6"), ("rush", "#d6602a")):
            real = [r[key] for _, r, _ in results[crowd]]
            ours = [o[key] for _, _, o in results[crowd]]
            ax.plot(real, ours, "o", color=color, label=crowd)
            print(f"{title}, {crowd}: real {np.mean(real):.2f}, ours {np.mean(ours):.2f}")
        top = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, top], [0, top], color="0.6", lw=1)
        ax.set(title=title, xlabel="real people", ylabel="our people", xlim=(0, top), ylim=(0, top))
        ax.set_aspect("equal")
    axes[0].legend(title="dots on the line = same")
    fig.savefig(args.out, dpi=120)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
