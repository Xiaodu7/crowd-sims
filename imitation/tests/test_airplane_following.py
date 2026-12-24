import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenes.airplane_following import MAX_GAP, LearnedScene, TeacherScene, observe
from train_decisions import load_decision
from train_following import load_policy


class AirplaneFollowingTests(unittest.TestCase):
    def test_nobody_ahead_looks_like_a_far_leader(self):
        random.seed(1)
        person = TeacherScene().agents[0]
        gap, own, leader, v_pref = observe(person, None)
        self.assertEqual((gap, own), (MAX_GAP, 0.0))
        self.assertEqual(leader, v_pref)

    def test_network_reacts_to_the_speed_of_the_leader(self):
        same_gap = np.array([[1.0, 0.8, 0.0, 1.0], [1.0, 0.8, 1.2, 1.0]], np.float32)
        slower, faster = load_policy()(same_gap)
        self.assertLess(slower, -0.1)
        self.assertGreater(faster, 0.1)

    def test_network_from_real_people(self):
        walk = load_policy("policy_people")
        start, blocked = walk(np.array([[MAX_GAP, 0.0, 1.0, 1.0],
                                        [0.4, 0.6, 0.0, 1.0]], np.float32))
        self.assertGreater(start, 0.2)                     # free aisle: start walking
        self.assertLess(blocked, -0.2)                     # someone stands there: brake

    def test_step_out_only_when_the_aisle_is_free(self):
        step_out = load_decision("step_out")
        self.assertTrue(step_out((MAX_GAP, MAX_GAP, 0.0)))
        self.assertFalse(step_out((0.2, MAX_GAP, 0.0)))    # someone just ahead
        self.assertFalse(step_out((MAX_GAP, 0.9, 1.2)))    # someone comes fast

    def test_only_polite_people_give_way(self):
        give_way = load_decision("give_way")
        self.assertTrue(give_way((0.85, MAX_GAP, 0.0, 1.0)))
        self.assertFalse(give_way((0.85, MAX_GAP, 0.0, 0.0)))

    def test_networks_empty_the_airplane(self):
        random.seed(101)
        scene = LearnedScene(load_policy(), load_decision("step_out"), load_decision("give_way"))
        while scene.time < 300 and not scene.done():
            scene.step()
        self.assertTrue(scene.done())


if __name__ == "__main__":
    unittest.main()
