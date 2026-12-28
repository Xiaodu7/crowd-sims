"""Export the following-model airplane for the web replay viewer.

python py/export_airplane.py      # saves two replays: with and without luggage
"""
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "imitation"))

from airplane import (AirplaneScene, DOOR_MOVES_S, DOOR_OPENS_S, DOOR_RECT,
                      SCREEN_HEIGHT, SCREEN_WIDTH, TIMESTEP)
from replay_export import capture_frame, write_web_replay

SEED = 1
MAX_TIME = 600
DOOR_X = 380                     # past the door: leave the replay


def export(name, luggage):
    random.seed(SEED)
    scene = AirplaneScene("following", luggage)

    def capture():
        return capture_frame([a for a in scene.agents if a.position.x < DOOR_X])

    frames = [capture()]
    bags = {}                    # id -> [first frame, last frame] of taking the bag

    # Run until the last person has left through the door.
    while scene.time < MAX_TIME:
        scene.step()
        for agent in scene.agents:
            if agent.suitcase and scene.taking_luggage(agent):
                bags.setdefault(agent.id, [len(frames), 0])[1] = len(frames) + 1
        frames.append(capture())
        if not frames[-1]:
            break

    replay = {
        "version": 1,
        "scene": name,
        "agent_count": len(scene.agents),
        "width": SCREEN_WIDTH,
        "height": SCREEN_HEIGHT,
        "fps": round(1 / TIMESTEP),      # 20 = real time
        "complete": scene.done(),
        "walls": [list(wall.rect) for wall in scene.walls],
        "frames": frames,
    }
    if bags:
        replay["luggage"] = bags
        # Fully open when the first person may leave (see js/replay3d.js).
        opened = round(DOOR_OPENS_S / TIMESTEP)
        replay["door"] = {"rect": DOOR_RECT,
                          "open": [opened - round(DOOR_MOVES_S / TIMESTEP), opened]}
    print("Saved", write_web_replay(replay, REPO), "frames:", len(frames))


export("airplane-following", luggage=False)
export("airplane-luggage", luggage=True)
