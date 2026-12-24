"""Export the subway scene without following for the web replay viewer.

python py/export_subway_crowd.py          # normal
python py/export_subway_crowd.py --rush   # people are in a hurry
"""
import argparse
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "imitation"))

from replay_export import capture_frame, write_web_replay
from subway_crowd import CrowdSubwayScene
from subway_following import TIMESTEP, door_rects, wall_rects

SEED = 3
MAX_TIME = 120
EXTRA_FRAMES = 40                # keep the last 2 seconds on screen

parser = argparse.ArgumentParser()
parser.add_argument("--rush", action="store_true")
rush = parser.parse_args().rush

random.seed(SEED)
scene = CrowdSubwayScene("rush" if rush else "normal")
count = len(scene.people)
frames, offsets, openings = [], [], []


def record():
    offset = scene.train_offset() * 3                # pixels
    frame = capture_frame(scene.visible())
    for person, row in zip(scene.visible(), frame):
        if not person.boarding:
            row[2] = round(row[2] + offset, 3)       # riders move with the train
    frames.append(frame)
    offsets.append(round(offset, 3))
    openings.append(round(scene.door_opening(), 3))


record()
while not scene.done() and scene.time < MAX_TIME:
    scene.step()
    record()
complete = scene.done()
for _ in range(EXTRA_FRAMES):
    record()

replay = {
    "version": 1,
    "scene": "subway-rush" if rush else "subway-crowd",
    "agent_count": count,
    "width": 600,
    "height": 600,
    "fps": round(1 / TIMESTEP),  # 20 = real time
    "complete": complete,
    "walls": wall_rects(),
    "frames": frames,
    # Extra fields for the moving train (see js/replay3d.js)
    "view": [210, 144, 243, 312],                    # area to show: x, y, w, h
    "train": {"offsets": offsets, "doors": door_rects(), "openings": openings},
}
print("Saved", write_web_replay(replay, REPO), "frames:", len(frames))
