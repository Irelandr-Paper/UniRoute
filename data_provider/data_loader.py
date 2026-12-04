import json
import os
import ast
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from data_provider.cache_utils import get_cached_trajectory, load_or_build_static_cache
from utils.util import calculate_bearing, angle_diff, angle_to_features, calculate_segment_tortuosity

HYPEREDGE_TYPE_TO_ID = {
    "ROAD_TYPE": 0,
    "INDEGREE": 1,
    "OUTDEGREE": 2,
    "CENTRALITY": 3,
    "SAME_REGION": 4,
    "FUNCTION_SIMILAR_REGION": 5,
}



class DatasetVecCity(Dataset):
    """
    VecCity-style road-network trajectory dataset.

    traj: ['id', 'path', 'tlist', 'length', 'speed', 'duration', 'hop', 'usr_id', 'traj_id', 'vflag', 'start_time']
    road: ['geo_id', 'type', 'coordinates', 'highway', 'lanes', 'tunnel', 'bridge', 'roundabout', 'oneway', 'maxspeed',
    'indegree', 'outdegree', 'length', 'u', 'v', 's_lon', 's_lat', 'e_lon', 'e_lat', 'm_lon', 'm_lat']
    adj: ['rel_id', 'type', 'origin_id', 'destination_id', 'geographical_dist', 'geographical_weight']
    """

    def __init__(self, traj, path, flag, norm, traj_cache=None):
        if not isinstance(norm, ZScoreNormalizer):
            raise TypeError("DatasetVecCity requires a source-training ZScoreNormalizer")
        self.deltas_scaler = norm
        self.path = path
        self.flag = flag
        self.traj_cache = traj_cache
        self.__process_data__(traj)
        # The cache is only needed during construction to avoid repeated string parsing.
        # Keeping the full-city cache attached to every train/val/test Dataset would
        # unnecessarily pin a large Python dict in memory for the whole experiment.
        self.traj_cache = None
        self.loss_weights = np.ones(len(self.paths), dtype=np.float32)
        self.deltas = self.deltas_scaler.norm(self.deltas)

    @classmethod
    def load_static(cls, path, use_cache=False, logger=None):
        if use_cache:
            return load_or_build_static_cache(path, lambda: cls._build_static(path), logger=logger)
        return cls._build_static(path)

    @classmethod
    def _build_static(cls, path):
        # Create an uninitialized instance via __new__ so __init__ is not executed.
        dataset = cls.__new__(cls)
        dataset.path = path
        dataset.__construct_static__()
        return dataset.get_static()

    def __construct_static__(self):
        road_info = pd.read_csv(os.path.join(self.path, 'road_info.csv'))
        num_roads = len(road_info)

        # Road id/order/index.
        self.road_ids = np.arange(num_roads)

        # Road reachability constraints and adjacent-road table.
        with open(os.path.join(self.path, 'road_neighbor.json'), "r") as f:
            road_adjacency = json.load(f)  # Returns {'road_id': [adj_road_ids]}.
        self.adj_ids_list = [np.array(adj_roads, dtype=np.int32) for road_id, adj_roads in road_adjacency.items()]

        # Road coordinates.
        self.m_coords = road_info[["m_lon", "m_lat"]].to_numpy(dtype=np.float32)  # (N, 2) midpoint lon/lat.
        parsed_coords = [np.array(ast.literal_eval(c), dtype=np.float32) for c in road_info['coordinates']]
        self.coordinates = np.array(parsed_coords, dtype=object)  # (N, [M,2]) full polyline lon/lat.
        # Compute continuous road tortuosity from coordinates.
        tortuosity = []
        for seg in self.coordinates:
            tortuosity.append(calculate_segment_tortuosity(seg))
        self.tortuosity = np.array(tortuosity)

        # Road static attributes: handle discrete ID embeddings and continuous physical features separately.
        discrete_cols = ['highway', 'tunnel', 'bridge', 'roundabout', 'oneway', ]
        self.discrete_feat = road_info[discrete_cols].values.astype(int)
        # The road tokenizer uses the same categorical embedding sizes across cities.
        self.discrete_feat_max = np.array([12, 1, 1, 1, 1], dtype=int)
        # Physical Normalization + log-scale
        continuous_cols = ['length', 'lanes', 'maxspeed', 'indegree', 'outdegree', ]
        continuous_feat = road_info[continuous_cols].values.astype(float)
        self.continuous_feat = np.column_stack((continuous_feat, self.tortuosity))  # (N, 6)
        max_vals = np.array([1000, 8, 8, 6, 6, 1], dtype=float)  # Empirical upper bounds from road-network data.
        self.continuous_feat = np.log1p(self.continuous_feat) / np.log1p(max_vals)  # Compress long-tailed values.

        # Road-network topology.
        adj_info = pd.read_csv(os.path.join(self.path, 'adj_info.csv'))
        # Extract source and destination nodes.
        src = adj_info['origin_id'].values.astype(int)
        dst = adj_info['destination_id'].values.astype(int)
        # Convert to edge_index format (2, num_edges).
        self.edge_index = np.stack([src, dst], axis=0)
        self.edge_weight = adj_info['geographical_weight'].values.astype(float)  # Edge weight derived from distance for GAT topology modeling, 0~1 (E,).
        self.edge_dist = adj_info['geographical_dist'].values.astype(float)  # Edge distance, inversely related to weight, 0~1 (E,).
        # Direction-angle difference between adjacent roads.
        E = len(src)
        angles = np.zeros(E, dtype=float)
        for k in range(E):
            s = self.coordinates[src[k]]  # M,2
            d = self.coordinates[dst[k]]  # M,2
            a_src = calculate_bearing(s[-2, 0], s[-2, 1], s[-1, 0], s[-1, 1])  # Heading of the source road's last segment.
            a_dst = calculate_bearing(d[0, 0], d[0, 1], d[1, 0], d[1, 1])  # Heading of the destination road's first segment.
            angles[k] = angle_diff(a_src, a_dst)
        self.edge_angle = angle_to_features(angles).astype(np.float32)  # (E, 3) [sin(delta), cos(delta), abs(delta)/pi]
        self.angle_matrix = np.zeros((num_roads, num_roads, 3), dtype=np.float32)
        self.angle_matrix[src, dst] = self.edge_angle  # (N, N, 3)

        # Shortest-path distances used by the route-aware candidate context in Appendix B.4.
        self.dist_matrix = np.load(os.path.join(self.path, "SPL.npy"))  # Built with destination-road length by default.
        self.dist_matrix = np.log1p(self.dist_matrix) / np.log1p(max_vals[0])  # Scale consistently with length.
        self.max_dist = float(np.max(self.dist_matrix[np.isfinite(self.dist_matrix)]))  # Precompute max finite graph-path distance.

        # Hypergraph attribute construction.
        self.__construct_hypergraph__(num_roads)

        print('[Data] Construct static information finish.')

    def __construct_hypergraph__(self, num_roads):
        hyperedge_path = os.path.join(self.path, "hyperedges.csv")
        if not os.path.exists(hyperedge_path):
            raise FileNotFoundError(f"Missing hyperedge file: {hyperedge_path}")

        hyperedges = pd.read_csv(hyperedge_path)
        node_ids, edge_ids, edge_types, edge_weights = [], [], [], []
        valid_edge_id = 0
        for _, row in hyperedges.iterrows():
            hyperedge_type = str(row["hyperedge_type"])
            type_id = HYPEREDGE_TYPE_TO_ID.get(hyperedge_type)  # Look up the hyperedge type id.
            if type_id is None:
                raise ValueError(f"Unknown hyperedge_type={hyperedge_type} in {hyperedge_path}")

            road_ids = ast.literal_eval(row["road_ids"])
            road_ids = sorted({int(road_id) for road_id in road_ids if 0 <= int(road_id) < num_roads})
            if len(road_ids) < 2:
                continue

            node_ids.extend(road_ids)  # Add all roads belonging to this hyperedge.
            edge_ids.extend([valid_edge_id] * len(road_ids))  # Mark which hyperedge each road belongs to.
            edge_types.append(type_id)
            edge_weights.append(1.0 / np.sqrt(len(road_ids)))  # Dampen large hyperedges to avoid over-smoothing.
            valid_edge_id += 1

        if valid_edge_id == 0:
            raise ValueError(f"No valid hyperedges found in {hyperedge_path}")
        else:
            self.hyperedge_index = np.stack(
                [np.asarray(node_ids, dtype=np.int64), np.asarray(edge_ids, dtype=np.int64)],
                axis=0,
            )
            self.hyperedge_type = np.asarray(edge_types, dtype=np.int64)
            self.hyperedge_weight = np.asarray(edge_weights, dtype=np.float32)
        self.hyperedge_type_max = len(HYPEREDGE_TYPE_TO_ID) - 1  # Type ids must start at 0 and increase by 1.

    def get_static(self):
        return self.road_ids, self.adj_ids_list, self.discrete_feat, self.discrete_feat_max, self.continuous_feat, \
            self.edge_index, self.edge_weight, self.edge_angle, self.dist_matrix, self.max_dist, self.m_coords, \
            self.coordinates, self.hyperedge_index, self.hyperedge_type, self.hyperedge_weight, \
            self.hyperedge_type_max, self.angle_matrix

    def __process_data__(self, traj):
        """
        Process trajectory data and derive per-point auxiliary features.
        """
        self.max_seq_len = 0
        self.paths = []
        self.timestamps = []
        self.deltas = []
        for path_str, ts_str in tqdm(zip(traj['path'], traj['tlist']), total=traj.shape[0],
                                     desc='[Data] Process trajectory'):
            cached = get_cached_trajectory(self.traj_cache, path_str, ts_str)
            if cached is None:
                # Parse on demand when caching is disabled or the sample is not present in cache.
                path_ids = np.fromiter(ast.literal_eval(path_str), dtype=np.int64)  # Road ids.
                ts_arr = np.fromiter(ast.literal_eval(ts_str), dtype=np.int64)  # Unix timestamps.
                delta = np.zeros(len(path_ids), dtype=np.float32)
                delta[1:] = ts_arr[1:] - ts_arr[:-1]  # Time intervals.
                delta = np.log1p(delta)
            else:
                path_ids, ts_arr, delta = cached

            L = len(path_ids)
            if L > self.max_seq_len:
                self.max_seq_len = L  # Set batch padding length; this is independent of generation length.

            # Store parsed trajectory arrays.
            self.paths.append(path_ids)
            self.timestamps.append(ts_arr)
            self.deltas.append(delta)

        print(f'[Data] Process <{self.flag}> trajectory data finish.')

    def __len__(self):
        return len(self.paths)  # Number of trajectories.

    def set_loss_weights(self, weights):
        weights = np.asarray(weights, dtype=np.float32)
        if weights.shape[0] != len(self.paths):
            raise ValueError(f"loss_weights length mismatch: {weights.shape[0]} != {len(self.paths)}")
        self.loss_weights = weights

    def __getitem__(self, idx):
        roads = self.paths[idx]
        ts = self.timestamps[idx]
        delta = self.deltas[idx]

        # Valid trajectory length and dataset-level max length.
        L = roads.shape[0]
        T = self.max_seq_len

        PAD = 0  # Use a common recognizable padding value for model handling.

        # Build padding and masks for trajectories shorter than max_seq_len.
        road_ids = np.full(T, PAD, dtype=np.int64)
        road_ids[:L] = roads
        timestamps = np.full(T, PAD, dtype=np.int64)
        timestamps[:L] = ts
        deltas = np.full(T, PAD, dtype=np.float32)
        deltas[:L] = delta
        mask = np.zeros(T, dtype=np.float32)
        mask[:L] = 1

        return {
            "paths": torch.from_numpy(road_ids),
            "timestamps": torch.from_numpy(timestamps),
            "deltas": torch.from_numpy(deltas),
            "mask": torch.from_numpy(mask),
            "dest_road": road_ids[L - 1],
            "loss_weight": torch.tensor(self.loss_weights[idx], dtype=torch.float32),
        }


class ZScoreNormalizer:
    """Scale trajectory time deltas using the source-training mean and standard deviation."""

    def __init__(self, mean: float, std: float):
        self.mean = float(mean)
        self.std = float(std)
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std <= 0:
            raise ValueError("Time normalization requires a finite mean and a finite, positive standard deviation")

    def norm(self, data):
        if isinstance(data, list):
            return [self.norm(values) for values in data]
        return (data - self.mean) / self.std

    def denorm(self, data):
        if isinstance(data, list):
            return [self.denorm(values) for values in data]
        return data * self.std + self.mean
