"""The learned queue: the trained network serves everyone, nobody walks backward."""
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_queue import load_policy      # imports torch first
from scenes.queue_following import MIN_GAP_M, PX_PER_M, LearnedQueue


class LearnedQueueTests(unittest.TestCase):
    def test_everyone_is_served(self):
        random.seed(5)
        sim, last = LearnedQueue(load_policy(), 6), {}
        while not sim.done() and sim.time < 100:
            sim.frame()
            for a in sim.agents:
                self.assertGreaterEqual(a.position.x, last.get(a.id, -1e9))
                last[a.id] = a.position.x
            for ahead, me in zip(sim.agents, sim.agents[1:]):
                self.assertGreaterEqual(ahead.position.x - me.position.x, MIN_GAP_M * PX_PER_M - 1e-6)
        self.assertTrue(sim.done())


if __name__ == "__main__":
    unittest.main()
