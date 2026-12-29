"""Prepare the original video of one oval run for the web replay viewer.

python imitation/oval_video.py VIDEO.mp4      # needs ffmpeg and the data, see people_data.py

The name of the video must be the name of the run (single_file_gender_random_1_9.mp4).
1. Find the green caps in some frames and match them with the measured positions.
   This tells us where a place on the oval is in the picture.
2. Check the time: shifted by some frames, the match must get worse.
3. Cut out the oval, seen straight from above, for the same 100 s as in export_oval.py.
Saves data/videos/oval-<people>.mp4, without sound.
"""
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from people_data import CENTERS, FOLDER

W, H = 1280, 720                 # size for finding the caps
START, SECONDS = 101, 100        # first frame (EDGE + 1) and length, as in export_oval.py
AREA = (2.75, 3.1)               # metres from the middle to the side and to the top
OUT_SIZE = (550, 620)            # pixels, 100 per metre
CHECK = range(0, 3000, 250)      # frames for the matching


def picture(video, frame):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(frame / 25), "-i", str(video), "-frames:v", "1",
         "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(int)


def caps(video, frame):
    """x, y (pixels) of the green caps in the left half of the picture."""
    r, g, b = np.moveaxis(picture(video, frame), 2, 0)
    green = ndimage.binary_closing((g > 70) & (g > r * 1.05) & (g > b * 1.6), iterations=2)
    spots, count = ndimage.label(green)
    numbers = range(1, count + 1)
    found = np.array(ndimage.center_of_mass(green, spots, numbers))[:, ::-1]
    return found[(ndimage.sum(green, spots, numbers) > 60) & (found[:, 0] < 0.535 * W)]


def to_picture(matrix, places):
    p = np.c_[places, np.ones(len(places))] @ matrix.T
    return p[:, :2] / p[:, 2:]


def match(matrix, places, spots, limit=np.inf):
    distance = np.linalg.norm(to_picture(matrix, places)[:, None] - spots[None], axis=2)
    i, j = linear_sum_assignment(distance)
    near = distance[i, j] < limit
    return i[near], j[near], distance[i, j][near]


def fit(pairs):
    """The perspective that takes metres to pixels, from all matched pairs."""
    rows = []
    for (x, y), (u, v) in pairs:
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    return np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)


def main():
    video = Path(sys.argv[1])
    with zipfile.ZipFile(FOLDER / "2021oval_trajectories_txt_left.zip") as files:
        rows = np.loadtxt(files.open(f"{video.stem}.txt"), comments="#")
    places = {f: rows[rows[:, 1] == f][:, 2:4] - CENTERS["left"]
              for f in np.unique(rows[:, 1]).astype(int)}
    check = [f for f in CHECK if f in places]
    spots = {f: caps(video, f) for f in check}

    matrix = np.array([[90, 0, 385], [0, -90, 360], [0, 0, 1.0]])       # rough first guess
    for turn in range(40):
        pairs = []
        for f in check:
            i, j, _ = match(matrix, places[f], spots[f], 150 if turn < 8 else 60)
            pairs += list(zip(places[f][i], spots[f][j]))
        matrix = fit(pairs)
    per_metre = np.linalg.norm(to_picture(matrix, np.array([[1, 0]])) - to_picture(matrix, np.array([[0, 0]])))
    print("shift in frames, distance between caps and measured positions (cm):")
    for shift in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
        d = np.concatenate([match(matrix, places[f + shift], spots[f])[2] for f in check[1:]])
        print(f"  {shift:4d}  {100 * np.median(d) / per_metre:5.1f}")

    x, y = AREA
    corners = to_picture(matrix, np.array([[-x, y], [x, y], [-x, -y], [x, -y]]))
    size = np.array([1920, 1080])                                      # enough, and faster than 4K
    room = 300                                                         # black border around the picture
    corners = corners / (W, H) * size + room
    people = len(np.unique(rows[:, 0]))
    out = HERE.parent / "data" / "videos" / f"oval-{people}.mp4"
    out.parent.mkdir(exist_ok=True)
    where = ":".join(f"x{k}={cx:.1f}:y{k}={cy:.1f}" for k, (cx, cy) in enumerate(corners))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(START / 25), "-t", str(SECONDS), "-i", str(video),
         "-an", "-vf", f"scale={size[0]}:{size[1]},pad=iw+{2 * room}:ih+{2 * room}:{room}:{room},"
         f"perspective={where}:sense=source,scale={OUT_SIZE[0]}:{OUT_SIZE[1]},eq=gamma=1.6:saturation=1.1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "27", "-preset", "slow", "-g", "25",
         "-movflags", "+faststart", str(out)], check=True)
    print("Saved", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
