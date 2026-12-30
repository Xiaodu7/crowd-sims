"""Write the network with the flag as JSON, so that it can run in the browser.

python imitation/export_settings.py        # saves data/networks/settings.json

js/flag-sim.js reads it. The file also has a few examples with the right answers,
to check that the browser and Python give the same result.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scenes.queue_following import MAX_ACCEL, MAX_GAP, MIN_GAP_M, STATE_NAMES, TIMESTEP
from train_settings import OUT, SETTINGS, load_policy


def numbers(tensor):
    return np.asarray(tensor, float).round(6).tolist()


saved = torch.load(OUT / "policy.pt", weights_only=True)
weights = list(saved["model"].values())
random = np.random.default_rng(0)
examples = []
for setting in SETTINGS:
    states = random.uniform((0.45, 0, 0, 0.5, 0), (3, 1.2, 1.2, 1.2, 0), (5, 5)).astype(np.float32)
    answers = load_policy("policy", setting)(states)
    examples += [{"setting": setting, "state": numbers(s), "acceleration": round(float(a), 5)}
                 for s, a in zip(states, answers)]
network = {
    "settings": SETTINGS, "inputs": STATE_NAMES, "max_gap": MAX_GAP, "min_gap": MIN_GAP_M,
    "max_acceleration": MAX_ACCEL, "timestep": TIMESTEP,
    "mean": numbers(saved["mean"]), "std": numbers(saved["std"]),
    "layers": [{"weights": numbers(w), "bias": numbers(b)} for w, b in zip(weights[::2], weights[1::2])],
    "examples": examples,
}
file = HERE.parent / "data" / "networks" / "settings.json"
file.parent.mkdir(exist_ok=True)
file.write_text(json.dumps(network, separators=(",", ":")))
print("Saved", file, f"{file.stat().st_size / 1000:.0f} kB")
