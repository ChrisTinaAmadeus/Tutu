import unittest

import numpy as np

from tutu.ranking import top_indices


class RankedSelectionTest(unittest.TestCase):
    def test_identical_to_stable_full_sort(self):
        rng = np.random.default_rng(42)
        for scores in [rng.integers(-5, 6, 1377).astype(float),
                       np.full(100, -np.inf), np.array([]), np.array([.5])]:
            for limit in (0, 1, 3, 48, len(scores), len(scores) + 5):
                with self.subTest(n=len(scores), limit=limit):
                    order = np.argsort(-scores, kind="stable")
                    np.testing.assert_array_equal(top_indices(scores, limit), order[:limit])
