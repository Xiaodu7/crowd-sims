"""Who stands and who walks on a real moving walkway? Measured from a video.

python py/walkway_video.py video.mp4       # finding people takes a while on a CPU

Video: Denver airport, time lapse from a balcony (reddit.com/r/Airports, 1y99uqr).
The camera hardly moves and both belts are visible. The video is not in the repo.
Needs: pip install ultralytics opencv-python

1. Find every person in every frame (YOLO) and remove the small camera shake.
2. Turn the feet position into metres along the belt. The two edges of a belt are
   parallel, so they give the horizon; the belt width (1.4 m, a guess) the scale.
3. Connect the positions of each person from frame to frame.
4. People who stand all move with the belt. They form their own peak of speeds.
The share of people who stand does not depend on the guessed belt width.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# ---------- This camera view (pixels in the first frame) ----------
BELT_END = 1290                  # yellow line
HORIZON = 35
# Left and right belt: x of the inner and outer edge at the yellow line, and how
# much x changes per pixel further up.
EDGES = [((488, 0.0342), (200, 0.2595)), ((620, -0.0443), (915, -0.2848))]
SEARCH = (430, 1750)             # rows of the picture where we look for people
FAR = 480                        # people above this row are too small
FOCAL = 1324                     # pixels, typical phone camera
BELT_WIDTH = 1.4                 # m, a guess
STANDS_BELOW = 0.85              # m per frame, the valley between the two peaks


def scale():
    tilt = np.arctan((960 - HORIZON) / FOCAL)
    width = EDGES[0][0][0] - EDGES[0][1][0]
    height = BELT_WIDTH * (BELT_END - HORIZON) * np.cos(tilt) / width
    return height * FOCAL / np.cos(tilt) ** 2


def find_people(video):
    from ultralytics import YOLO
    model, orb = YOLO("yolo11m.pt"), cv2.ORB_create(4000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    capture, first, people, frame = cv2.VideoCapture(str(video)), None, [], 0
    while True:
        ok, picture = capture.read()
        if not ok:
            return np.array(people)
        points, marks = orb.detectAndCompute(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), None)
        if first is None:
            first, still = (points, marks), np.array([[1.0, 0, 0], [0, 1.0, 0]])
        else:
            pairs = matcher.match(marks, first[1])
            still, _ = cv2.estimateAffinePartial2D(
                np.float32([points[m.queryIdx].pt for m in pairs]),
                np.float32([first[0][m.trainIdx].pt for m in pairs]), ransacReprojThreshold=4)
        found = model.predict(picture[SEARCH[0]:SEARCH[1]], imgsz=1088, classes=[0], conf=0.2,
                              iou=0.6, verbose=False)[0].boxes
        for x0, y0, x1, y1 in found.xyxy.numpy():
            feet, tall = np.array([(x0 + x1) / 2, y1 + SEARCH[0]]), y1 - y0
            top = feet[1] - 0.85 * tall
            shirt = picture[int(max(0, top)):int(feet[1] - 0.35 * tall),
                            int(max(0, feet[0] - 0.13 * tall)):int(feet[0] + 0.13 * tall) + 1]
            color = np.zeros(48)
            if shirt.size:
                lab = cv2.cvtColor(shirt, cv2.COLOR_BGR2LAB)
                color = np.concatenate([np.histogram(lab[..., i], 16, (0, 256))[0]
                                        for i in range(3)]) / lab[..., 0].size
            people.append([frame, *(still @ [*feet, 1]), tall, *color])
        frame += 1
        if frame % 50 == 0:
            print(f"  {frame} frames", flush=True)


def on_belts(people):
    """Rows of: frame, belt, metres in walking direction, side (0 left, 1 right),
    relative height, shirt color."""
    rows, k = [], scale()
    for person in people:
        frame, x, y, tall = person[:4]
        if not FAR < y < BELT_END + 190:
            continue
        for belt, ((inner, a), (outer, b)) in enumerate(EDGES):
            left, right = inner + a * (BELT_END - y), outer + b * (BELT_END - y)
            side = (x - left) / (right - left)         # the outer edge is on people's right
            if -0.09 < side < 1.06:
                along = k * (1 / (y - HORIZON) - 1 / (BELT_END - HORIZON))
                rows.append([frame, belt, along * (1 if belt else -1), side,
                             tall / (y - HORIZON), *person[4:]])
    return np.array(rows)


def connect(rows):
    """Follow each person. Returns (speed, distance, side) for everyone."""
    result = []
    for belt in (0, 1):
        mine = rows[(rows[:, 1] == belt) & (rows[:, 2] * (1 if belt else -1) > -0.3)]
        tracks, live = [], []
        for frame in range(int(rows[:, 0].max()) + 1):
            now = list(np.flatnonzero(mine[:, 0] == frame))
            live = [t for t in live if frame - mine[t[-1], 0] <= 2]
            cost = np.full((len(live), len(now)), 9.0)
            for i, track in enumerate(live):
                last, usual = mine[track[-1]], None
                if len(track) > 1:
                    steps = np.diff(mine[track][:, [0, 2]], axis=0)
                    usual = np.median(steps[:, 1] / steps[:, 0])
                for j, n in enumerate(now):
                    wait = frame - last[0]
                    speed = (mine[n, 2] - last[2]) / wait
                    side, tall = abs(mine[n, 3] - last[3]), abs(mine[n, 4] - last[4])
                    if not 0.15 < speed < 2.9 or side > 0.35 or tall > 0.09:
                        continue
                    color = np.abs(mine[n, 5:] - last[5:]).sum() / 6
                    change = 0.15 * abs(speed - 1.3) if usual is None else 0.8 * abs(speed - usual)
                    cost[i, j] = 2.2 * color + 1.5 * side + 6 * tall + change + 0.2 * (wait - 1)
            used = set()
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1.5:
                    live[i].append(now[j])
                    used.add(j)
            for j, n in enumerate(now):
                if j not in used:
                    live.append([n])
                    tracks.append(live[-1])
        for track in tracks:
            if len(track) >= 4:
                part = mine[track]
                result.append((np.polyfit(part[:, 0], part[:, 2], 1)[0],
                               abs(part[-1, 2] - part[0, 2]), np.median(part[:, 3])))
    return np.array(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    saved = args.video.with_suffix(".npy")             # keep the slow part
    if not saved.exists():
        np.save(saved, find_people(args.video))
    speed, distance, side = connect(on_belts(np.load(saved))).T

    stands = speed < STANDS_BELOW
    count, _ = np.histogram(speed, np.arange(0, 2.5, 0.1))
    print("People per speed (steps of 0.1 m per frame):", *count)
    # Weight by distance: a person who is lost and found again counts only once.
    print(f"Standing: {100 * distance[stands].sum() / distance.sum():.1f}% of the people")
    belt, walk = np.median(speed[stands]), np.median(speed[~stands])
    print(f"Belt {belt:.2f} m per frame, people who walk {walk:.2f}: "
          f"their own speed is {(walk - belt) / belt:.2f} x the belt speed")
    for name, group in (("Standing", stands), ("Walking", ~stands)):
        d = distance[group]
        print(f"{name}: {100 * d[side[group] < 1 / 3].sum() / d.sum():.0f}% left, "
              f"{100 * d[(side[group] >= 1 / 3) & (side[group] <= 2 / 3)].sum() / d.sum():.0f}% middle, "
              f"{100 * d[side[group] > 2 / 3].sum() / d.sum():.0f}% right")


if __name__ == "__main__":
    main()
