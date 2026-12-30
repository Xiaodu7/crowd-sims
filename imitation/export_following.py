"""Export the airplane driven by the three trained networks for the web replay viewer.

python imitation/export_following.py            # walking learned from our rules
python imitation/export_following.py --people   # walking learned from real people
Add --luggage: people take their things from the overhead bins, and the door opens
after 20 s, as in py/airplane.py. The networks were trained without luggage.
"""
import argparse
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay_export import capture_frame, write_web_replay
from scenes.airplane_following import TIMESTEP, LearnedScene
from airplane import DOOR_MOVES_S, DOOR_OPENS_S, DOOR_RECT     # py/airplane.py
from train_decisions import load_decision
from train_following import load_policy

SEED = 101                       # not used for training
MAX_TIME = 700
DOOR_X = 380                     # past the door: leave the replay

parser = argparse.ArgumentParser()
parser.add_argument("--people", action="store_true")
parser.add_argument("--luggage", action="store_true")
args = parser.parse_args()
people_walk = args.people
walk = "policy_people" if people_walk else "policy"

random.seed(SEED)
scene = LearnedScene(load_policy(walk), load_decision("step_out"), load_decision("give_way"),
                     luggage=args.luggage)
frames = []
bags = {}                        # id -> [first frame, last frame] of taking the bag
while scene.time < MAX_TIME:
    people = [a for a in scene.agents if a.position.x < DOOR_X]
    if not people:
        break
    frames.append(capture_frame(people))
    scene.step()
    for agent in scene.agents:
        if args.luggage and agent.suitcase and scene.taking_luggage(agent):
            bags.setdefault(agent.id, [len(frames), 0])[1] = len(frames) + 1

name = "airplane-learned-people" if people_walk else "airplane-learned-following"
replay = {
    "version": 1,
    "scene": name + ("-luggage" if args.luggage else ""),
    "agent_count": len(scene.agents),
    "width": 600,
    "height": 600,
    "fps": round(1 / TIMESTEP),  # 20 = real time
    "complete": scene.done(),
    "checkpoint": f"airplane_following/{walk}.pt, step_out.pt, give_way.pt",
    "seed": SEED,
    "walls": [list(wall.rect) for wall in scene.walls],
    "frames": frames,
}
if args.luggage:
    replay["luggage"] = bags
    opened = round(DOOR_OPENS_S / TIMESTEP)
    replay["door"] = {"rect": DOOR_RECT, "open": [opened - round(DOOR_MOVES_S / TIMESTEP), opened]}
print("Saved", write_web_replay(replay, HERE.parent), "frames:", len(frames))
