"""The oval of the Juelich experiment: along the path and back to x, y."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from people_data import AROUND, along_path, path_xy


class OvalTests(unittest.TestCase):
    def test_there_and_back(self):
        place = np.linspace(0.01, AROUND - 0.01, 500)
        np.testing.assert_allclose(along_path(*path_xy(place)) % AROUND, place, atol=1e-9)

    def test_steps_keep_their_length(self):
        x, y = path_xy(np.arange(-20, 40, 0.01))
        np.testing.assert_allclose(np.hypot(np.diff(x), np.diff(y)), 0.01, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
