import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from models.UniRoute import Model


class CandidateContextTests(unittest.TestCase):
    def setUp(self):
        # 0 -> 1 -> 2 is two 100 m steps. Road 4 leads back to road 1;
        # road 3 is a dead end reachable from the origin.
        lengths = np.array([800., 100., 100., 30., 200.])
        neighbors = [[1, 4, 3], [2, 4], [], [], [1]]
        inf = np.inf
        distances = np.array([[0, 100, 200, 30, 200], [inf, 0, 100, inf, 200],
                              [inf, inf, 0, inf, inf], [inf, inf, inf, 0, inf],
                              [inf, 100, 200, inf, 0]])
        angles = np.zeros((5, 5, 3))
        angles[0, 1] = [0., 1., 0.]
        scale = np.log1p(1000.)
        edges = [(i, j) for i, row in enumerate(neighbors) for j in row]
        static = (
            np.arange(5), neighbors, np.zeros((5, 1), dtype=int), [1], np.log1p(lengths[:, None]) / scale,
            np.array(edges).T, np.ones(len(edges)), np.zeros((len(edges), 3)),
            np.log1p(distances) / scale, np.log1p(200.) / scale, np.zeros((5, 2)), None,
            [[0, 1], [0, 0]], [0], [1.], 0, angles,
        )
        args = SimpleNamespace(traj_emb_dim=8, attr_dim=4, gat_layers=1, gat_heads=1, hyper_layers=1,
                               ar_layers=1, ar_heads=1, ar_dropout=0., gnn_dropout=0.,
                               lambda_time=0.25, logger=lambda message: None)
        self.model = Model(args, static).eval()
        self.model.set_static_info_from_dataset(static)

    def context(self, paths, destinations, mask):
        paths = torch.tensor(paths)
        candidates, valid = self.model.get_road_candidates(paths)
        return self.model.build_candidate_context(paths, torch.tensor(destinations), torch.tensor(mask),
                                                  candidates, valid)

    def test_path_lengths_detours_eos_and_padding(self):
        features = self.context([[0, 1, 2, 0]], [2], [[1, 1, 1, 0]])[0]
        # Candidate 1 at the origin completes the 200 m route with no detour.
        torch.testing.assert_close(features[0, 0], torch.tensor([0., 1., 0., .5, 0., 0., 0., 0., 0.]))
        # At road 1 the prefix has traveled 100 m. Going via road 4 adds
        # 200 m for road 4 and 200 m of remaining shortest path.
        torch.testing.assert_close(features[1, 1, 3:], torch.tensor([1., .5, math.log(2.5), math.log(4.), 0., 0.]))
        torch.testing.assert_close(features[1, 0, 3:], torch.tensor([0., .5, 0., 0., 0., 1.]))
        torch.testing.assert_close(features[1, 2, 3:], torch.tensor([.5, .5, 0., 0., 1., 0.]))
        torch.testing.assert_close(features[2, 0, 3:], torch.tensor([0., 1., 0., 0., 1., 0.]))
        self.assertEqual(features[1, 3].count_nonzero().item(), 0)
        self.assertEqual(features[3].count_nonzero().item(), 0)

    def test_unreachable_candidate_and_zero_distance_denominators(self):
        features = self.context([[0, 3], [1, 1]], [2, 1], [[1, 1], [1, 0]])
        # The unreachable remaining path uses 10 times the 200 m OD distance.
        detour = math.log(2030. / 200.)
        torch.testing.assert_close(features[0, 0, 2, 3:], torch.tensor([10., 0., detour, detour, 0., 0.]))
        torch.testing.assert_close(features[0, 1, 0, 3:], torch.tensor([10., .15, math.log(10.15), 0., 1., 0.]))
        # At a zero-distance OD both OD and local divisors use 1e-6 m.
        detour = math.log(300. / 1e-6)
        torch.testing.assert_close(features[1, 0, 1, 3:], torch.tensor([100. / 1e-6, 0., detour, detour, 0., 0.]))
        self.assertTrue(torch.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
