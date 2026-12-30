"""Export the queue driven by a trained network for the web replay viewer.

python imitation/export_queue.py            # trained on the queue
python imitation/export_queue.py --people   # the network that learned from real people on
                                            # the oval, not trained again for the queue
"""
import argparse
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_following import load_policy as load_walk     # imports torch first
from train_queue import load_policy
from replay_export import capture_frame, queue_picture, write_web_replay
from scenes.queue_following import TIMESTEP, LearnedQueue, rules

SEED = 101                       # not used for training
COUNT = 15
MAX_TIME = 300

parser = argparse.ArgumentParser()
parser.add_argument("--people", action="store_true")
people = parser.parse_args().people

random.seed(SEED)
# The oval has no counter, so there a rule brings the first person to the counter.
sim = (LearnedQueue(load_walk("policy_people"), COUNT, first_by_rule=True) if people
       else LearnedQueue(load_policy(), COUNT))
frames = [capture_frame(sim.visible())]
while not sim.done() and sim.time < MAX_TIME:
    sim.frame()
    frames.append(capture_frame(sim.visible()))

replay = {
    "version": 1,
    "scene": "queue-learned-people" if people else "queue-learned",
    "agent_count": COUNT,
    "width": rules.SCREEN_WIDTH,
    "height": rules.SCREEN_HEIGHT,
    "fps": round(1 / TIMESTEP),  # 20 = real time
    "complete": sim.done(),
    "checkpoint": "airplane_following/policy_people.pt" if people else "queue_following/policy.pt",
    "seed": SEED,
    "walls": [],
    **queue_picture(frames, rules.PX_PER_M, rules.COUNTER_X, rules.SCREEN_WIDTH / 2),
}
print("Saved", write_web_replay(replay, HERE.parent), "frames:", len(frames))
