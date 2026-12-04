import hashlib
import math
import numpy as np
from scipy.special import rel_entr
from tqdm import tqdm

from utils.util import haversine_distance
from utils.distribution_metrics import histogram_js_distance


class TrajectoryMetrics:
    def __init__(self, road_lengths, coordinates, m_coords, logger, grid_size_m=500.0):
        """
        Args:
            road_lengths: [N] model features log1p(length_m) / log1p(1000).
                Convert each segment back to meters before summing a trajectory.
            coordinates: [N] road LineString coordinate sequences
            m_coords: [N, 2] road midpoint lon/lat
            logger: logger instance
            grid_size_m: fixed grid size in meters for grid-level macro metrics
        """
        self.road_lengths = np.expm1(
            np.asarray(road_lengths, dtype=np.float64) * np.log1p(1000.0)
        )
        self.coordinates = coordinates
        self.m_coords = m_coords
        self.logger = logger
        self.grid_size_m = grid_size_m

        self.road_to_grid, self.num_grids, self.grid_meta = self._build_road_to_grid()

    def _build_road_to_grid(self):
        lon = self.m_coords[:, 0].astype(np.float64)
        lat = self.m_coords[:, 1].astype(np.float64)
        lon_min, lon_max = lon.min(), lon.max()
        lat_min, lat_max = lat.min(), lat.max()
        lat0 = math.radians((lat_min + lat_max) / 2)

        x = (lon - lon_min) * 111320.0 * math.cos(lat0)
        y = (lat - lat_min) * 110540.0
        nx = max(1, int(math.floor(x.max() / self.grid_size_m)) + 1)
        ny = max(1, int(math.floor(y.max() / self.grid_size_m)) + 1)

        ix = np.clip((x / self.grid_size_m).astype(np.int64), 0, nx - 1)
        iy = np.clip((y / self.grid_size_m).astype(np.int64), 0, ny - 1)
        road_to_grid = (iy * nx + ix).astype(np.int64)

        grid_meta = {
            "grid_size_m": float(self.grid_size_m),
            "grid_nx": int(nx),
            "grid_ny": int(ny),
            "num_grids": int(nx * ny),
        }
        return road_to_grid, nx * ny, grid_meta

    def compute_distances(self, roads, valid_lens):
        """Sum physical segment lengths, excluding padding, for [..., L] roads."""
        mask = np.arange(roads.shape[-1]) < np.asarray(valid_lens)[..., None]
        return (self.road_lengths[np.where(mask, roads, 0)] * mask).sum(axis=-1)

    def compute_traj_features(self, roads, deltas, valid_lens, generated=False):
        """
        Extract macro trajectory features:
        distance, radius, duration and grid visit frequency.
        """
        if roads.ndim == 3:
            num_samples, batch_size, max_len = roads.shape
            roads = roads.reshape(num_samples * batch_size, max_len)
            deltas = deltas.reshape(num_samples * batch_size, max_len)
            valid_lens = valid_lens.reshape(num_samples * batch_size)
        else:
            _, max_len = roads.shape

        arange = np.arange(max_len)[None, :]
        mask = arange < valid_lens[:, None]

        distances = self.compute_distances(roads, valid_lens)

        radii = np.empty(roads.shape[0], dtype=float)
        for i in range(roads.shape[0]):
            road_ids = roads[i, :valid_lens[i]]
            coords = np.concatenate(self.coordinates.take(road_ids, axis=0), axis=0)
            lon = coords[:, 0]
            lat = coords[:, 1]
            center_lon = np.mean(lon)
            center_lat = np.mean(lat)
            center_distances = haversine_distance(lon, lat, center_lon, center_lat)
            radii[i] = np.mean(center_distances)

        if generated:
            # Mirror each integer clock update; the start, EOS and padding add no time.
            transition_mask = mask & (arange > 0)
            transition_deltas = np.where(transition_mask, deltas, 0.0)
            seconds = np.where(transition_mask, np.floor(np.maximum(transition_deltas, 1.0)), 0.0)
            durations = seconds.sum(axis=1, dtype=np.float64)
        else:
            durations = np.where(mask, deltas, 0.0).sum(axis=1)

        valid_grids = self.road_to_grid[roads[mask]].astype(np.int64)
        locfreqs_grid = np.bincount(valid_grids, minlength=self.num_grids)

        return distances, radii, durations, locfreqs_grid

    @staticmethod
    def compute_distribution_metrics(gen, gt, bins=100):
        """Compute JS distance from GT-defined histogram probability masses."""
        return histogram_js_distance(gen, gt, bins=bins)

    @staticmethod
    def compute_lcss(gen_traj, gt_traj):
        """Compute normalized LCSS similarity for road-id sequences."""
        if len(gen_traj) == 0 or len(gt_traj) == 0:
            return 0.0

        prev = np.zeros(len(gt_traj) + 1, dtype=np.int32)
        curr = np.zeros(len(gt_traj) + 1, dtype=np.int32)
        for gen_road in gen_traj:
            for j, gt_road in enumerate(gt_traj, 1):
                if gen_road == gt_road:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(prev[j], curr[j - 1])
            prev, curr = curr, prev
            curr.fill(0)
        return float(prev[-1]) / max(1, min(len(gen_traj), len(gt_traj)))

    @classmethod
    def compute_trajectory_similarity(cls, gen_roads, gen_finish_steps, gt_roads, gt_mask, *, per_condition=False):
        """Compute trajectory-level DestACC and LCSS over sampled generations."""
        num_samples, batch_size, _ = gen_roads.shape
        metrics_collect = {
            "dest_acc_mean": [],
            "dest_acc_best": [],
            "lcss_mean": [],
            "lcss_best": [],
        }

        for batch_idx in range(batch_size):
            gt_len = int(gt_mask[batch_idx].sum())
            gt_traj = gt_roads[batch_idx, :gt_len]
            dest_acc_values = []
            lcss_values = []

            for sample_idx in range(num_samples):
                gen_len = int(gen_finish_steps[sample_idx, batch_idx]) + 1
                gen_traj = gen_roads[sample_idx, batch_idx, :gen_len]

                if len(gen_traj) and len(gt_traj):
                    dest_acc_values.append(float(gen_traj[-1] == gt_traj[-1]))
                    lcss_values.append(cls.compute_lcss(gen_traj, gt_traj))
                else:
                    dest_acc_values.append(0.0)
                    lcss_values.append(0.0)

            metrics_collect["dest_acc_mean"].append(np.mean(dest_acc_values))
            metrics_collect["dest_acc_best"].append(np.max(dest_acc_values))
            metrics_collect["lcss_mean"].append(np.mean(lcss_values))
            metrics_collect["lcss_best"].append(np.max(lcss_values))

        if per_condition:
            return {key: np.asarray(values) for key, values in metrics_collect.items()}
        return {key: np.mean(values) for key, values in metrics_collect.items()}

    @staticmethod
    def _join_features(parts):
        distances, radii, durations, visits = zip(*parts)
        return (np.concatenate(distances), np.concatenate(radii),
                np.concatenate(durations),
                np.sum(visits, axis=0))

    @staticmethod
    def _grid_js_distance(counts, reference_counts):
        p, q = counts / counts.sum(), reference_counts / reference_counts.sum()
        midpoint = (p + q) / 2
        contrast = np.divide(p - q, 2 * midpoint, out=np.zeros_like(midpoint), where=midpoint > 0)
        close = np.abs(contrast) < 1e-3
        # For nearly equal probabilities, the two KL terms cancel to leading
        # order. Their mean per unit midpoint is z²/2 + z⁴/12 + O(z⁶),
        # where z is the contrast.
        squared = contrast[close] ** 2
        divergence = (midpoint[close] * squared * (0.5 + squared / 12)).sum()
        other = midpoint[~close]
        divergence += (rel_entr(p[~close], other) + rel_entr(q[~close], other)).sum() / 2
        return float(np.sqrt(divergence))

    def _distribution_scores(self, generated, reference):
        distance, radius, duration, visits = generated
        gt_distance, gt_radius, gt_duration, gt_visits = reference
        return {
            "js_distance": self.compute_distribution_metrics(distance, gt_distance),
            "js_radius": self.compute_distribution_metrics(radius, gt_radius),
            "js_duration": self.compute_distribution_metrics(duration, gt_duration),
            "js_locfreqs_grid": self._grid_js_distance(visits + 1e-10, gt_visits + 1e-10),
        }

    def finish_pool(self, pooled):
        """Score all generated samples against one copy of the fixed reference."""
        metrics = self._distribution_scores(self._join_features(pooled["generated"]), pooled["reference"])
        for key in ("dest_acc", "lcss"):
            condition_scores = np.stack([repeat[key + "_mean"] for repeat in pooled["micro"]])
            metrics[key] = float(condition_scores.mean())
            metrics[key + "_mean"] = metrics[key]
            metrics[key + "_best"] = float(condition_scores.max(axis=0).mean())
        return metrics

    def evaluate(self, gen_batches, gt_batches, *, pooled=None):
        """Score a run and optionally retain its features for a pooled UniRoute report."""
        self.logger("Computing macro and selected micro metrics...")
        self.logger(
            f"Use fixed grid metrics with grid_size={self.grid_meta['grid_size_m']:.0f}m "
            f"({self.grid_meta['grid_nx']}x{self.grid_meta['grid_ny']}, num_grids={self.grid_meta['num_grids']})."
        )

        gen_parts, gt_parts = [], []
        need_reference = not pooled
        condition_hash = hashlib.sha256() if pooled is not None else None
        micro_collect = []

        for gen_batch, gt_batch in tqdm(zip(gen_batches, gt_batches, strict=True), total=len(gen_batches)):
            if pooled is not None:
                if gen_batch["roads"].shape[:2] != (1, len(gt_batch["roads"])):
                    raise ValueError("Expected one generated trajectory per fixed test condition per repeat")
                for key in ("roads", "mask", "deltas"):
                    condition_hash.update(np.ascontiguousarray(gt_batch[key]))
            gen_parts.append(self.compute_traj_features(
                gen_batch["roads"],
                gen_batch["deltas"],
                gen_batch["finish_steps"] + 1,
                generated=True,
            ))
            if need_reference:
                gt_parts.append(self.compute_traj_features(
                    gt_batch["roads"], gt_batch["deltas"],
                    gt_batch["mask"].sum(axis=-1).astype(int),
                ))
            micro_collect.append(self.compute_trajectory_similarity(
                gen_batch["roads"], gen_batch["finish_steps"], gt_batch["roads"],
                gt_batch["mask"], per_condition=True,
            ))

        generated = self._join_features(gen_parts)
        if need_reference:
            reference = self._join_features(gt_parts)
        else:
            if condition_hash.digest() != pooled["condition_hash"]:
                raise ValueError("Ground-truth batches or test condition order changed between repeats")
            reference = pooled["reference"]
        metrics = self._distribution_scores(generated, reference)
        micro = {key: np.concatenate([batch[key] for batch in micro_collect])
                 for key in ("dest_acc_mean", "dest_acc_best", "lcss_mean", "lcss_best")}
        metrics.update({key: values.mean() for key, values in micro.items()})
        metrics["dest_acc"] = metrics["dest_acc_mean"]
        metrics["lcss"] = metrics["lcss_mean"]
        if pooled is not None:
            if need_reference:
                pooled.update(reference=reference, condition_hash=condition_hash.digest(), generated=[], micro=[])
            pooled["generated"].append(generated)
            pooled["micro"].append(micro)

        self.logger("Evaluation Results:")
        self.logger("=== Macro (distribution-level) metrics ===")

        macro_keys = [
            "js_distance",
            "js_radius",
            "js_duration",
            "js_locfreqs_grid",
        ]
        macro_headers = [
            "js_distance_lower",
            "js_radius_lower",
            "js_duration_lower",
            "js_locfreqs_grid_lower",
        ]

        # Excel-friendly: copy one row directly into four adjacent cells.
        self.logger("\t".join(macro_headers))
        self.logger("\t".join(f"{metrics[k]:.4f}" for k in macro_keys))

        self.logger("=== Micro (trajectory-level) metrics ===")
        micro_keys = [
            "dest_acc_mean",
            "dest_acc_best",
            "lcss_mean",
            "lcss_best",
        ]
        micro_headers = [
            "dest_acc_mean_higher",
            "dest_acc_best_higher",
            "lcss_mean_higher",
            "lcss_best_higher",
        ]
        self.logger("\t".join(micro_headers))
        self.logger("\t".join(f"{metrics[k]:.4f}" for k in micro_keys))

        return metrics
