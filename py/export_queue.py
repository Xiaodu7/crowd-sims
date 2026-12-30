"""Export the following-model queue scene for the web replay viewer."""
import importlib.util
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "imitation"))

from replay_export import capture_frame, queue_picture, write_web_replay

# Load py/queue.py by path: Python has its own module named "queue".
spec = importlib.util.spec_from_file_location("queue_scene", REPO / "py" / "queue.py")
queue_scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue_scene)

SEED = 1
COUNT = 15
MAX_TIME = 300

random.seed(SEED)
sim = queue_scene.FollowingQueue(queue_scene.build_agents(COUNT))
substeps = round(queue_scene.TIMESTEP / queue_scene.FOLLOW_TIMESTEP)

frames = [capture_frame(sim.visible())]
while not sim.done() and len(frames) * queue_scene.TIMESTEP < MAX_TIME:
    for _ in range(substeps):
        if not sim.done():
            sim.step()
    frames.append(capture_frame(sim.visible()))

replay = {
    "version": 1,
    "scene": "queue-following",
    "agent_count": COUNT,
    "width": queue_scene.SCREEN_WIDTH,
    "height": queue_scene.SCREEN_HEIGHT,
    "fps": round(1 / queue_scene.TIMESTEP),   # 20 = real time
    "complete": sim.done(),
    "walls": [],
    **queue_picture(frames, queue_scene.PX_PER_M, queue_scene.COUNTER_X,
                    queue_scene.SCREEN_WIDTH / 2),
}
print("Saved", write_web_replay(replay, REPO), "frames:", len(frames))