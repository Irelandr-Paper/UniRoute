import math
import unittest

import numpy as np
from scipy.spatial.distance import jensenshannon

from utils.distribution_metrics import histogram_js_distance


class HistogramJSTests(unittest.TestCase):
    def test_identical_distribution_and_sample_count_invariance(self):
        gt = np.array([1., 2., 3., 4.])
        self.assertAlmostEqual(histogram_js_distance(gt, gt), 0.)
        self.assertAlmostEqual(histogram_js_distance(np.tile(gt, 3), gt), 0.)

    def test_tail_mass_matches_known_probabilities(self):
        # GT mass: 1/2 in each interior bin. GEN: 1/4 underflow,
        # 1/4 in each interior bin, 1/4 overflow.
        actual = histogram_js_distance([0., 1., 2., 3.], [1., 2.], bins=3)
        expected = jensenshannon([.25, .25, .25, .25], [0., .5, .5, 0.])
        self.assertAlmostEqual(actual, expected)

    def test_all_outside_gt_range_is_maximal_distance(self):
        for gen in ([-5., -1.], [20., 30.], [-5., 30.]):
            self.assertAlmostEqual(histogram_js_distance(gen, [1., 2.]), math.sqrt(math.log(2)))

    def test_gt_maximum_is_not_overflow(self):
        maximum = 2.
        just_above = np.nextafter(maximum, np.inf)
        self.assertLess(histogram_js_distance([maximum], [1., maximum]),
                        histogram_js_distance([just_above], [1., maximum]))

    def test_constant_gt_preserves_below_equal_above(self):
        self.assertEqual(histogram_js_distance([5., 5.], [5., 5.]), 0.)
        for gen in ([4., 4.], [6., 6.]):
            self.assertAlmostEqual(histogram_js_distance(gen, [5., 5.]), math.sqrt(math.log(2)))
        self.assertAlmostEqual(histogram_js_distance([4., 5., 6.], [5., 5.]),
                               jensenshannon([1/3, 1/3, 1/3], [0., 1., 0.]))

    def test_invalid_data_does_not_look_like_perfect_match(self):
        for gen, gt in (([], [1.]), ([1.], []), ([np.nan], [1.]), ([1.], [np.inf])):
            with self.assertRaises(ValueError):
                histogram_js_distance(gen, gt)
        with self.assertRaises(ValueError):
            histogram_js_distance([1.], [1.], bins=1)

if __name__ == "__main__":
    unittest.main()
