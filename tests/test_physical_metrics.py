import unittest

import numpy as np

from utils.metrics import TrajectoryMetrics


class PhysicalMetricsTests(unittest.TestCase):
    def setUp(self):
        lengths = np.log1p([100., 900., 1000.]) / np.log1p(1000.)
        midpoints = np.array([[116., 40.], [116.001, 40.], [116.002, 40.]])
        shapes = np.empty(3, dtype=object)
        for road, point in enumerate(midpoints):
            shapes[road] = np.array([point, point + [0., .001]])
        self.metric = TrajectoryMetrics(lengths, shapes, midpoints, lambda message: None)

    def test_two_shorter_segments_have_the_same_distance_as_one_long_segment(self):
        actual = self.metric.compute_distances(np.array([[0, 1, -1], [2, -1, -1]]), [2, 1])
        np.testing.assert_allclose(actual, [1000., 1000.], atol=1e-8)

    def test_duration_follows_generated_clock_and_excludes_start_and_padding(self):
        truth = dict(roads=np.array([[0, 1, 2, -1]]), deltas=np.array([[0., 1., 2., 0.]]),
                     mask=np.array([[1, 1, 1, 0]]))
        generated = dict(roads=truth["roads"][None], deltas=np.array([[[99., .1, 2.9, np.nan]]]),
                         finish_steps=np.array([[2]]))
        scores = self.metric.evaluate([generated], [truth])
        self.assertAlmostEqual(scores["js_duration"], 0.)
        self.assertAlmostEqual(scores["dest_acc"], 1.)
