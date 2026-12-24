"""Export the airplane driven by the three trained networks for the web replay viewer.

python imitation/export_following.py            # walking learned from our rules
python imitation/export_following.py --people   # walking learned from real people
"""
import argparse
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay_export import capture_frame, write_web_replay
from scenes.airplane_following import TIMESTEP, LearnedScene
from train_decisions import load_decision
from train_following import load_policy

SEED = 101                       # not used for training
MAX_TIME = 400
DOOR_X = 380                     # past the door: leave the replay

parser = argparse.ArgumentParser()
parser.add_argument("--people", action="store_true")
people_walk = parser.parse_args().people
walk = "policy_people" if people_walk else "policy"

random.seed(SEED)
scene = LearnedScene(load_policy(walk), load_decision("step_out"), load_decision("give_way"))
frames = []
while scene.time < MAX_TIME:
    people = [a for a in scene.agents if a.position.x < DOOR_X]
    if not people:
        break
    frames.append(capture_frame(people))
    scene.step()

replay = {
    "version": 1,
    "scene": "airplane-learned-people" if people_walk else "airplane-learned-following",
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
print("Saved", write_web_replay(replay, HERE.parent), "frames:", len(frames))
