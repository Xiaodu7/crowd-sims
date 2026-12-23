"""Export the new walkway scene for the web replay viewer."""
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "imitation"))

from replay_export import capture_frame, write_web_replay
from walkway_following import (BELT_SPEED, PX_PER_M, TIMESTEP, WalkwayScene,
                               belt_rects, rail_rects)

SEED = 1
MAX_TIME = 120

random.seed(SEED)
scene = WalkwayScene()
count = len(scene.people)
frames = [capture_frame(scene.visible())]
while not scene.done() and scene.time < MAX_TIME:
    scene.step()
    if scene.visible():
        frames.append(capture_frame(scene.visible()))

replay = {
    "version": 1,
    "scene": "walkway-following",
    "agent_count": count,
    "width": 600,
    "height": 600,
    "fps": round(1 / TIMESTEP),  # 20 = real time
    "complete": scene.done(),
    "walls": rail_rects(),
    "wall_height": 1.8,          # handrails, not walls (world units)
    "frames": frames,
    "view": [140, 140, 450, 320],                    # area to show: x, y, w, h
    # Moving belts (see js/replay3d.js); speed in pixels per frame
    "belts": {"rects": belt_rects(), "speed": BELT_SPEED * PX_PER_M * TIMESTEP},
}
print("Saved", write_web_replay(replay, REPO), "frames:", len(frames))
