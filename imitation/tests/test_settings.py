"""One network, several settings: the flag must change what the network does."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_settings import SETTINGS, flag, load_policy


class SettingsTests(unittest.TestCase):
    def test_flag_is_one_switch_per_setting(self):
        np.testing.assert_array_equal(np.vstack([flag(s, 1) for s in SETTINGS]), np.eye(len(SETTINGS)))

    def test_flag_changes_the_answer(self):
        # Standing 0.9 m behind somebody who stands: wait in a queue, close up in an airplane.
        state = np.array([[0.9, 0.0, 0.0, 0.8]], np.float32)
        self.assertLess(abs(load_policy("policy", "queue")(state)[0]), 0.2)
        self.assertGreater(load_policy("policy", "airplane")(state)[0], 0.5)


if __name__ == "__main__":
    unittest.main()
