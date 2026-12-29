"""Real people walking in a line: read the Juelich oval experiment.

Data: S. Paetzke, M. Beermann, M. Chraibi, A. Seyfried, A. Sieben, "Gender
Composition in Single-File Experiments", Pedestrian Dynamics Data Archive,
Forschungszentrum Juelich, doi:10.34735/ped.2021.5. Please name the source.

Put 2021oval_trajectories_txt_left.zip and ..._right.zip into imitation/people_data/.
4 to 40 people walk behind each other on an oval path; overtaking is not allowed.
A camera above gives everyone's position 25 times per second.
"""
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

FOLDER = Path(__file__).resolve().parent / "people_data"
FRAME = 1 / 25                   # seconds
STRAIGHT, CURVE = 2.3, 1.65      # length of the straight parts, radius of the curves (m)
AROUND = 2 * STRAIGHT + 2 * np.pi * CURVE          # once around: 14.97 m
CENTERS = {"left": (-3.0, 3.03), "right": (3.05, 3.06)}
SMOOTH_S = 0.3                   # removes the small swing of the body with every step
SKIP = {"single_file_gender_female_1_2"}           # two people are mixed up in this file
# Never used for training: from few to many people.
TEST_RUNS = ({f"single_file_gender_random_1_{i}" for i in (3, 6, 8, 9, 11, 12, 14)}
             | {f"single_file_gender_2_{i}" for i in (3, 7, 8, 9)})


def along_path(x, y):
    """Straighten the oval: position (m) along the middle of the path."""
    up, down = y > STRAIGHT / 2, y < -STRAIGHT / 2
    half = STRAIGHT + np.pi * CURVE
    return np.select(
        [up, down, x > 0],
        [STRAIGHT + CURVE * np.arctan2(y - STRAIGHT / 2, x),
         half + STRAIGHT + CURVE * np.arctan2(-(y + STRAIGHT / 2), -x),
         y + STRAIGHT / 2],
        half + STRAIGHT / 2 - y)


def path_xy(place):
    """The other way round: x, y (m) of a position along the middle of the path.

    The middle of the oval is (0, 0).
    """
    s, half = np.asarray(place) % AROUND, STRAIGHT + np.pi * CURVE
    back = s >= half                                   # second half: same shape, turned around
    s = np.where(back, s - half, s)
    angle = np.maximum(s - STRAIGHT, 0) / CURVE
    x = CURVE * np.cos(angle)
    y = np.minimum(s, STRAIGHT) - STRAIGHT / 2 + CURVE * np.sin(angle)
    return np.where(back, -x, x), np.where(back, -y, y)


def read_run(text, side, name):
    rows = np.loadtxt(text, comments="#")
    ids = np.unique(rows[:, 0])
    tracks = [rows[rows[:, 0] == i] for i in ids]
    frames = np.arange(max(t[0, 1] for t in tracks), min(t[-1, 1] for t in tracks) + 1)
    cx, cy = CENTERS[side]
    x = np.stack([np.interp(frames, t[:, 1], t[:, 2]) - cx for t in tracks], axis=1)
    y = np.stack([np.interp(frames, t[:, 1], t[:, 3]) - cy for t in tracks], axis=1)
    place = np.unwrap(along_path(x, y), period=AROUND, axis=0)
    way = 1                                            # 1 = counterclockwise, seen from above
    if place[-1].mean() < place[0].mean():             # walked the other way round
        place, way = -place, -1
    place = gaussian_filter1d(place, SMOOTH_S / FRAME, axis=0, mode="nearest")
    order = np.argsort(place[0] % AROUND)
    leader = np.empty(len(ids), int)
    leader[order] = np.roll(order, -1)                 # who walks in front of whom
    gap = place[:, leader] - place
    gap -= np.floor(gap[0] / AROUND) * AROUND
    return {"name": name, "people": [int(t[0, 5]) for t in tracks], "leader": leader,
            "place": place, "gap": gap, "speed": np.gradient(place, FRAME, axis=0),
            "x": x, "y": y, "way": way, "test": name in TEST_RUNS}


def load_runs():
    runs = []
    for side in CENTERS:
        with zipfile.ZipFile(FOLDER / f"2021oval_trajectories_txt_{side}.zip") as files:
            for file in sorted(files.namelist()):
                name = Path(file).stem
                if file.endswith(".txt") and name not in SKIP:
                    with files.open(file) as text:
                        runs.append(read_run(text, side, name))
    # Everyone also walked with only 3 others around. That is their own speed.
    alone = {}
    for run in runs:
        if len(run["people"]) == 4:
            for k, person in enumerate(run["people"]):
                alone.setdefault(person, []).append(np.median(run["speed"][100:-100, k]))
    usual = np.mean([np.mean(v) for v in alone.values()])
    for run in runs:
        run["v_pref"] = np.array([np.mean(alone.get(p, usual)) for p in run["people"]])
    return runs
