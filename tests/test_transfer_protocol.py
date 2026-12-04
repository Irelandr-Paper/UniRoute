"""Numerical and data-access checks for the shared transfer protocol."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data_provider import transfer_data as data
from data_provider.transfer_data import (
    budget_split,
    pooled_time_statistics,
    trajectory_log_deltas,
    validate_time_metadata,
)


def trajectory_frame(size, step, points=3):
    rows = []
    for i in range(size):
        timestamps = [1000 + j * (step + i) for j in range(points)]
        rows.append({"id": i, "path": repr(list(range(points))), "tlist": repr(timestamps)})
    return pd.DataFrame(rows)


def arguments(**changes):
    values = dict(root_path="unused", traj_file="traj.csv", data_cache=False,
                  transfer_split_ratio=[0.8, 0.2], source_train_ratio=0.5,
                  target_variant="zeroshot", fewshot_ratio=0.5, seed=42,
                  train_bs=2, infer_bs=2, num_workers=0, od_loss_reweight=False,
                  logger=lambda message: None)
    values.update(changes)
    return SimpleNamespace(**values)


class TransferProtocolTests(unittest.TestCase):
    def test_datasets_require_source_time_scale(self):
        frame = trajectory_frame(2, 5)
        for flag in ("train", "val", "infer"):
            with self.subTest(flag=flag), self.assertRaisesRegex(TypeError, "source-training"):
                data.DatasetVecCity(frame, "unused", flag, norm=None)

        normalizer = data.ZScoreNormalizer(mean=4., std=2.)
        array = np.array([2., 4., 8.], dtype=np.float32)
        tensor = torch.tensor([2., 4., 8.])
        scaled = normalizer.norm([array, tensor])
        np.testing.assert_array_equal(scaled[0], [-1., 0., 2.])
        torch.testing.assert_close(scaled[1], torch.tensor([-1., 0., 2.]))
        restored = normalizer.denorm(scaled)
        np.testing.assert_array_equal(restored[0], array)
        torch.testing.assert_close(restored[1], tensor)

    def test_pooled_moments_weight_timepoints_not_city_means(self):
        groups = [np.array([0., 2.]), np.array([0., 4., 6., 8.])]
        expected = np.concatenate(groups)
        stats = pooled_time_statistics(iter(groups))
        self.assertEqual(stats["count"], 6)
        self.assertAlmostEqual(stats["mean"], expected.mean())
        self.assertAlmostEqual(stats["std"], expected.std() + 1e-8)
        self.assertNotEqual(stats["mean"], np.mean([g.mean() for g in groups]))
        with self.assertRaises(ValueError):
            pooled_time_statistics([np.array([np.nan])])
        with self.assertRaises(ValueError):
            trajectory_log_deltas("[100, 99]")

    def test_budget_validation_is_contained_deterministic_and_disjoint(self):
        frame = trajectory_frame(100, 5)
        train, val, metadata = budget_split(frame, 0.1, 42, "Target")
        self.assertEqual((len(train), len(val), metadata["total_budget"]), (9, 1, 10))
        self.assertFalse(set(train.id) & set(val.id))
        self.assertEqual(set(train.id) | set(val.id), set(range(10)))
        again = budget_split(frame, 0.1, 42, "Target")
        pd.testing.assert_frame_equal(train, again[0])
        pd.testing.assert_frame_equal(val, again[1])
        self.assertEqual(metadata, again[2])
        with self.assertRaises(ValueError):
            budget_split(frame, 0.01, 42)

    def test_fixed_test_exclusion_preserves_duplicate_multiplicity_and_nulls(self):
        full = pd.DataFrame({"path": ["a", "a", "b"], "value": [np.nan, np.nan, 3.]})
        remaining = data._exclude_rows(full, full.iloc[[0]])
        self.assertEqual(remaining.path.tolist(), ["a", "b"])

    def fixture(self, args, sources, targets, metadata=None):
        frames = {"A": trajectory_frame(10, 2, points=2),
                  "B": trajectory_frame(14, 20, points=4),
                  "Target": trajectory_frame(21, 100000, points=3)}
        tests = {f"{city}-test.csv": frame.iloc[[0]].copy() for city, frame in frames.items()}
        calls = {"loads": [], "static": []}

        def load_frame(root, city, filename):
            calls["loads"].append(city)
            return frames[city]

        def load_static(path, **kwargs):
            calls["static"].append(path)
            return (path,)

        with patch.object(data, "_load_city_df", side_effect=load_frame), \
                patch.object(data, "_build_city_test_specs", side_effect=lambda args, city: [
                    ("natural", f"{city}-test.csv")]), \
                patch.object(data.pd, "read_csv", side_effect=lambda path, **kwargs: tests[path].copy()), \
                patch.object(data.DatasetVecCity, "load_static", side_effect=load_static):
            result = data.build_experiment_data(args, sources, targets, time_metadata=metadata)
            if args.target_variant == "zeroshot":
                self.assertTrue(all(p["test_context"].static_info is None for p in result[1]
                                    if p["city"] not in sources))
            # A held-out city's static network is loaded on demand.
            before = len(calls["static"])
            for plan in result[1]:
                data.materialize_static_info(args, plan["test_context"])
            unseen = set(targets) - set(sources)
            if args.target_variant == "zeroshot":
                self.assertEqual(len(calls["static"]) - before, len(unseen))
        return result, frames, calls

    def test_source_ratio_is_applied_before_fitting_and_target_pool_is_unread(self):
        args = arguments()
        (contexts, plans, metadata), frames, calls = self.fixture(args, ["A", "B"], ["Target"])
        self.assertEqual(calls["loads"], ["A", "B"])
        # A: 9 non-test rows -> 7 reference train -> 3 actual source rows.
        # B: 13 non-test rows -> 10 reference train -> 5 actual source rows.
        expected = np.concatenate([
            trajectory_log_deltas(t) for city, end in [("A", 4), ("B", 6)]
            for t in frames[city].iloc[1:end].tlist
        ]).astype(np.float64)
        self.assertAlmostEqual(metadata["mean"], expected.mean())
        self.assertAlmostEqual(metadata["std"], expected.std() + 1e-8)
        self.assertEqual(metadata["count"], expected.size)
        self.assertEqual([c.train_size for c in contexts], [3, 5])
        normalizer = contexts[0].normalizer
        self.assertTrue(all(c.normalizer is normalizer for c in contexts))
        self.assertTrue(all(p["test_context"].normalizer is normalizer for p in plans))
        for context in contexts:
            for loader in [context.train_loader, context.val_loader]:
                self.assertIs(loader.dataset.deltas_scaler, normalizer)
        normalized = contexts[0].train_loader.dataset.deltas[0]
        raw = trajectory_log_deltas(frames["A"].iloc[1].tlist)
        np.testing.assert_allclose(normalizer.denorm(normalized), raw, atol=1e-6)

    def test_inference_restores_scaler_without_source_or_target_training_data(self):
        args = arguments()
        (_, _, metadata), _, _ = self.fixture(args, ["A"], [])
        (contexts, plans, restored), _, calls = self.fixture(args, [], ["Target"], metadata)
        self.assertEqual(contexts, [])
        self.assertEqual(calls["loads"], [])
        self.assertEqual(restored, metadata)
        self.assertEqual(plans[0]["test_context"].normalizer.mean, metadata["mean"])
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            data.build_experiment_data(args, [], ["Target"])
        with self.assertRaises(ValueError):
            validate_time_metadata(dict(metadata, std=0.0))
        with self.assertRaises(ValueError):
            validate_time_metadata(dict(metadata, kind="unsupported_scale"))

    def test_fewshot_reuses_source_scale_and_never_uses_external_validation(self):
        args = arguments(target_variant="fewshot", source_train_ratio=1.0)
        (sources, plans, metadata), frames, calls = self.fixture(args, ["A"], ["Target"])
        adaptation = plans[0]["train_context"]
        self.assertEqual([plan["mode"] for plan in plans], ["natural"])
        self.assertIs(adaptation.normalizer, plans[0]["test_context"].normalizer)
        self.assertIs(adaptation.normalizer, sources[0].normalizer)
        self.assertEqual((adaptation.train_size, adaptation.val_size), (7, 1))
        split = adaptation.split_metadata
        # 21 rows minus fixed test -> 20; reference train=16, half budget=8.
        self.assertEqual((split["reference_train_rows"], split["total_budget"]), (16, 8))
        train_positions, val_positions = set(split["train_positions"]), set(split["val_positions"])
        self.assertFalse(train_positions & val_positions)
        self.assertEqual(train_positions | val_positions, set(range(8)))
        self.assertEqual(split["train_rows"] + split["val_rows"], split["total_budget"])
        self.assertEqual(calls["loads"], ["A", "Target"])
        source_values = np.concatenate([trajectory_log_deltas(t) for t in frames["A"].iloc[1:8].tlist])
        self.assertAlmostEqual(metadata["mean"], source_values.astype(np.float64).mean())

    def test_warm_start_adds_source_cities_without_refitting_the_checkpoint_scale(self):
        args = arguments()
        (_, _, metadata), _, _ = self.fixture(args, ["A"], [])
        (contexts, plans, restored), frames, calls = self.fixture(args, ["A", "B"], ["Target"], metadata)
        self.assertEqual(calls["loads"], ["A", "B"])
        self.assertEqual(restored, metadata)
        self.assertEqual(restored["source_cities"], ["A"])
        self.assertEqual([context.city for context in contexts], ["A", "B"])
        scaler = contexts[0].normalizer
        self.assertIs(contexts[1].normalizer, scaler)
        self.assertEqual(scaler.mean, metadata["mean"])
        self.assertEqual(scaler.std, metadata["std"])
        raw = trajectory_log_deltas(frames["B"].iloc[1].tlist)
        np.testing.assert_allclose(scaler.denorm(contexts[1].train_loader.dataset.deltas[0]), raw, atol=1e-6)
        self.assertTrue(all(plan["test_context"].normalizer is scaler for plan in plans))

    def test_gpu_prepared_test_context_does_not_reload_cpu_network(self):
        args = arguments()
        normalizer = data.ZScoreNormalizer(mean=0., std=1.)
        context = data.CityDataContext("Target", None, None, None, None, normalizer,
                                       model_static_info=object())
        with patch.object(data.pd, "read_csv", return_value=trajectory_frame(2, 5)), \
                patch.object(data.DatasetVecCity, "load_static", side_effect=AssertionError("duplicate SPL load")):
            data.materialize_test_loader(args, context, "test.csv")
        self.assertEqual(context.test_size, 2)
        self.assertIsNone(context.static_info)


if __name__ == "__main__":
    unittest.main()
