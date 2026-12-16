"""Export the following-model airplane scene for the web replay viewer."""
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "imitation"))

from airplane import AirplaneScene, SCREEN_WIDTH, SCREEN_HEIGHT, TIMESTEP
from replay_export import capture_frame, write_web_replay

SEED = 1
MAX_TIME = 400

random.seed(SEED)
scene = AirplaneScene("following")
DOOR_X = 380                     # past the door: leave the replay


def capture():
    return capture_frame([a for a in scene.agents if a.position.x < DOOR_X])


frames = [capture()]

# Run until the last person has left through the door.
while scene.time < MAX_TIME:
    scene.step()
    frames.append(capture())
    if not frames[-1]:
        break

replay = {
    "version": 1,
    "scene": "airplane-following",   # new name: keeps the old replays
    "agent_count": len(scene.agents),
    "width": SCREEN_WIDTH,
    "height": SCREEN_HEIGHT,
    "fps": round(1 / TIMESTEP),      # 20 = real time
    "complete": scene.done(),
    "walls": [list(wall.rect) for wall in scene.walls],
    "frames": frames,
}
print("Saved", write_web_replay(replay, REPO), "frames:", len(frames))