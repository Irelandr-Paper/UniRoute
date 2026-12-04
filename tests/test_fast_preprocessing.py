"""Numerical and command-line tests for road graph preprocessing."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts/preprocess' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


spl = load_script('build_dist_matrix')
hyper = load_script('build_hyperedges')


class RoadGraphPreprocessingTests(unittest.TestCase):
    def test_all_pairs_distances_on_a_directed_road_graph(self):
        src = np.array([0, 0, 0, 1, 0, 2, 2])
        dst = np.array([1, 1, 1, 2, 2, 0, 3])
        weights = np.array([5., 2., 6., 0., 4., 3., .5], dtype=np.float32)
        inf = np.inf
        expected = np.array([
            [0.,  2.,  2., 2.5, inf],
            [3.,  0.,  0.,  .5, inf],
            [3.,  5.,  0.,  .5, inf],
            [inf, inf, inf, 0., inf],
            [inf, inf, inf, inf, 0.],
        ], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'distances.npy'
            actual, metadata = spl.build_distance_matrix(5, src, dst, weights, path)
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(np.load(path), expected)
            self.assertEqual(metadata['backend'], 'networkx')
            self.assertEqual(metadata['source_count'], 5)
            self.assertEqual(metadata['graph_num_edges'], 5)
            del actual

    def test_distance_cli_weight_modes_summary_and_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            city = root / 'SyntheticCity'
            city.mkdir()
            pd.DataFrame({'geo_id': [2, 0, 1], 'length': [20., 2., 7.]}).to_csv(city / 'road_info.csv', index=False)
            pd.DataFrame({'origin_id': [0, 1], 'destination_id': [1, 2],
                          'geographical_dist': [1.25, 2.5]}).to_csv(city / 'adj_info.csv', index=False)
            command = [sys.executable, str(ROOT / 'scripts/preprocess/build_dist_matrix.py'),
                       '--root_path', str(root), '--dataset_name', 'SyntheticCity']
            subprocess.run(command, check=True, capture_output=True, text=True)
            inf = np.inf
            np.testing.assert_array_equal(np.load(city / 'SPL.npy'), [[0., 7., 27.], [inf, 0., 20.], [inf, inf, 0.]])
            summary = json.loads((city / 'SPL_summary.json').read_text())
            self.assertEqual(summary['backend'], 'networkx')
            self.assertEqual(summary['weight_mode'], 'dst_length')
            self.assertEqual(summary['graph_num_edges'], 2)
            self.assertEqual(summary['finite_count'], 6)
            self.assertEqual(summary['inf_count'], 3)
            self.assertEqual(summary['diag_zero'], 3)
            protected = (city / 'SPL.npy').read_bytes()
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertEqual((city / 'SPL.npy').read_bytes(), protected)
            subprocess.run(command + ['--overwrite'], check=True, capture_output=True)
            subprocess.run(command + ['--weight_mode', 'edge_dist', '--no_summary'], check=True, capture_output=True)
            np.testing.assert_array_equal(np.load(city / 'dist_matrix.npy'),
                                          [[0., 1.25, 3.75], [inf, 0., 2.5], [inf, inf, 0.]])
            self.assertFalse((city / 'dist_matrix_summary.json').exists())
            pd.DataFrame({'geo_id': [0, 0, 2], 'length': [2., 7., 20.]}).to_csv(city / 'road_info.csv', index=False)
            with self.assertRaises(ValueError):
                spl.load_edge_arrays(city / 'road_info.csv', city / 'adj_info.csv', 'dst_length')

    def test_san_francisco_distances_use_only_retained_roads(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'SanFrancisco'
            cleaned = Path(directory) / 'cleaned'
            source.mkdir()
            pd.DataFrame({
                'geo_id': [0, 1, 2, 3, 4],
                'highway': [1, 14, 1, 1, 1],
                'length': [3., 1., 8., 5., 9.],
            }).to_csv(source / 'road_info.csv', index=False)
            pd.DataFrame({
                'origin_id': [0, 1, 0, 2, 1],
                'destination_id': [1, 3, 2, 3, 4],
                'geographical_dist': [1., 2., 6., 7.5, 2.],
            }).to_csv(source / 'adj_info.csv', index=False)
            neighbors = {'0': [1, 2], '1': [3, 4], '2': [3], '3': [], '4': []}
            (source / 'road_neighbor.json').write_text(json.dumps(neighbors))
            subprocess.run([sys.executable, str(ROOT / 'scripts/preprocess/sanitize_sf_highway14.py'),
                            '--input_dir', str(source), '--output_dir', str(cleaned)], check=True, capture_output=True)
            inf = np.inf
            for filename, first, second in [('SPL.npy', 8., 5.), ('dist_matrix.npy', 6., 7.5)]:
                with self.subTest(matrix=filename):
                    expected = [[0., first, first + second, inf], [inf, 0., second, inf],
                                [inf, inf, 0., inf], [inf, inf, inf, 0.]]
                    np.testing.assert_array_equal(np.load(cleaned / filename), expected)

    def test_exact_betweenness_on_directed_unweighted_graphs(self):
        graph = nx.DiGraph([('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd'), ('d', 'a'), ('b', 'b')])
        graph.add_nodes_from(['isolate', 'source', 'sink'])
        graph.add_edge('source', 'sink')
        graphs = [graph, nx.gnp_random_graph(41, .09, seed=42, directed=True)]
        for graph in graphs:
            expected = nx.betweenness_centrality(graph, normalized=False, endpoints=False)
            actual = hyper.exact_betweenness_networkit(graph, threads=2)
            np.testing.assert_allclose([actual[node] for node in graph], [expected[node] for node in graph],
                                       rtol=1e-10, atol=1e-10)

    def test_exact_centrality_normalization_and_cache_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            city = Path(directory)
            neighbors = {'0': [1, 2], '1': [3], '2': [3], '3': [0], '4': []}
            (city / 'road_neighbor.json').write_text(json.dumps(neighbors))
            frame = pd.DataFrame({'geo_id': list(range(5))})
            graph = hyper.build_road_graph(city, [str(x) for x in range(5)])
            expected = nx.betweenness_centrality(graph, normalized=False, endpoints=False)
            for backend in ['networkit', 'networkx']:
                with self.subTest(backend=backend):
                    actual = hyper.ensure_edge_betweenness('fixture', city, frame.copy(), 'geo_id', False,
                                                           hyper.CityLog('fixture'), threads=2, backend=backend)
                    np.testing.assert_allclose(actual['edge_betweenness'], [expected[str(x)] / 20 for x in range(5)],
                                               rtol=1e-10, atol=1e-12)
            before = (city / 'road_info.csv').read_bytes()
            cached = pd.read_csv(city / 'road_info.csv')
            reused = hyper.ensure_edge_betweenness('fixture', city, cached, 'geo_id', True,
                                                   hyper.CityLog('fixture'), threads=2)
            self.assertIs(reused, cached)
            self.assertEqual((city / 'road_info.csv').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
