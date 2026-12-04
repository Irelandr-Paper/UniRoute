import csv
import json
from pathlib import Path
import pickle
import statistics
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from exp.exp_transfer import ExpTransfer
from utils.evaluation_report import collect_metrics, export_reports, log_summary, summarize, METRIC_SOURCES
from utils.metrics import TrajectoryMetrics


class EvaluationTests(unittest.TestCase):
    def rows(self, city="Beijing"):
        return [dict(run_id="test", model="UniRoute", seed=42, city=city, mode="natural",
                     checkpoint="model.pth", test_path="test.csv", repeat=i,
                     requested_repeats=3, num_od=10, result_path=f"{i}.pkl",
                     **{key: value for key in METRIC_SOURCES})
                for i, value in enumerate([0.1, 0.2, 0.3], 1)]

    def test_statistics_exports_and_micro_columns(self):
        raw_metrics = {
            "js_distance": 0.123456, "js_radius": 0.123456, "js_duration": 0.123456,
            "js_locfreqs_grid": 0.123456,
            "dest_acc": 0.123456, "lcss": 0.123456,
        }
        mapped = collect_metrics(raw_metrics)
        self.assertEqual(len(mapped), 6)
        self.assertFalse(any(key.endswith(("_mean", "_best")) for key in mapped))
        self.assertEqual(mapped["Dest_ACC"], 0.123456)
        self.assertEqual(mapped["LCSS"], 0.123456)
        rows = self.rows()
        result = summarize(rows)
        self.assertAlmostEqual(result["Dest_ACC_mean"], 0.2)
        self.assertAlmostEqual(result["LCSS_std"], 0.1)
        self.assertIsNone(summarize(rows[:1])["LCSS_std"])
        with tempfile.TemporaryDirectory() as directory:
            export_reports(directory, rows + self.rows("Porto"))
            with open(Path(directory) / "evaluation_summary.csv", encoding="utf-8-sig") as stream:
                summaries = list(csv.DictReader(stream))
            self.assertEqual(len(summaries), 2)
            self.assertEqual(summaries[0]["Dest_ACC_mean"], "0.2000")
            self.assertEqual(summaries[0]["LCSS_std"], "0.1000")
            saved = json.loads((Path(directory) / "evaluation_metrics.json").read_text())
            self.assertEqual(len(saved["runs"]), 6)
            self.assertEqual(saved["std_ddof"], 1)
        messages = []
        log_summary(messages.append, rows)
        self.assertTrue(any("\tstd\t0.1000" in line for line in messages))
        self.assertTrue(any("Dest_ACC\tLCSS" in line for line in messages))


class GenerationEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.experiment = ExpTransfer.__new__(ExpTransfer)
        self.experiment.args = SimpleNamespace(
            num_samples=3, seed=42, run_id="run", model="UniRoute", output_dir=directory.name,
            logger=lambda message: None, inference_results="samples", target_variant="zeroshot",
        )
        self.experiment.device = torch.device("cpu")
        self.experiment.experiment_mode = "source_training"
        self.experiment.source_cities = ["Source"]
        self.experiment.trained_cities = {"Source"}
        self.experiment.tokenizer_cities = ["Source"]
        self.experiment.time_metadata = {"source_cities": ["Source"]}
        self.experiment._activate_city = Mock()

        lengths = np.log1p([100., 200., 300.]) / np.log1p(1000.)
        midpoints = np.array([[116. + i * .01, 40.] for i in range(3)])
        coordinates = np.empty(3, dtype=object)
        for i, midpoint in enumerate(midpoints):
            coordinates[i] = np.array([midpoint, midpoint + [0., .001]])
        self.static = (lengths, coordinates, midpoints)

    def context(self):
        batches = []
        # Only the first of these uneven batches contains a trip ending at road 2.
        for paths in ([[0, 1], [0, 2]], [[0, 1]]):
            roads = torch.tensor(paths)
            batches.append(dict(paths=roads, deltas=torch.zeros_like(roads, dtype=torch.float),
                                mask=torch.ones_like(roads)))
        return SimpleNamespace(test_loader=batches, test_size=3, model_static_info=(),
                               metric_static_info=self.static, normalizer=SimpleNamespace(denorm=lambda x: x))

    def generated_destinations(self, destinations):
        # Each entry supplies the generated destination for one batch call.
        per_call = iter(destinations)

        def infer(batch, normalizer, num_samples):
            self.assertEqual(num_samples, 1)
            dest = next(per_call)
            if isinstance(dest, Exception):
                raise dest
            roads = batch["paths"].clone().unsqueeze(0)
            roads[:, :, 1] = dest
            return roads, batch["deltas"].unsqueeze(0), torch.ones(roads.shape[:2], dtype=torch.long)

        self.experiment.batch_inference = Mock(side_effect=infer)

    def evaluate(self, city, context):
        return self.experiment._run_target_inference(context, city, "natural", "test.csv", "model.pth")

    def report(self):
        return json.loads((self.output / "evaluation_metrics.json").read_text())

    def test_pool_matches_same_saved_repeats_and_weights_each_condition_equally(self):
        self.generated_destinations([1, 1, 2, 2, 1, 1])
        context = self.context()
        result = self.evaluate("A", context)
        self.assertIsNone(context.test_loader)
        self.assertEqual(self.experiment.batch_inference.call_count, 6)
        saved = self.report()
        runs = saved["runs"]
        pooled, = saved["pooled"]
        self.assertEqual(saved["primary_result"], "pooled")
        self.assertEqual(result["pooled"], pooled)
        self.assertEqual([r["repeat"] for r in runs], [1, 2, 3])
        np.testing.assert_allclose([r["Dest_ACC"] for r in runs], [2 / 3, 1 / 3, 2 / 3])
        self.assertAlmostEqual(pooled["Dest_ACC"], 5 / 9)
        self.assertAlmostEqual(pooled["LCSS"], 7 / 9)
        self.assertEqual(pooled["Dest_ACC_best"], 1.)
        self.assertEqual(pooled["LCSS_best"], 1.)
        self.assertEqual(pooled["num_od"], 3)
        self.assertEqual(pooled["num_generated"], 9)

        # Each repeat favors one road length, but pooling all 9 samples
        # reproduces the true 2:1 length distribution exactly.
        self.assertAlmostEqual(pooled["js_distance"], 0.)
        self.assertGreater(result["js_distance_mean"], 0.1)
        for name in METRIC_SOURCES:
            self.assertAlmostEqual(result[name + "_mean"], statistics.mean(r[name] for r in runs))
            self.assertAlmostEqual(result[name + "_std"], statistics.stdev(r[name] for r in runs))

        repeats = []
        self.assertEqual(pooled["result_paths"], [r["result_path"] for r in runs])
        for index, path in enumerate(pooled["result_paths"], 1):
            with open(path, "rb") as stream:
                payload = pickle.load(stream)
            self.assertEqual(payload["repeat"], index)
            self.assertEqual(payload["samples_per_od"], 1)
            repeats.append(payload)
        # Stack the saved draws along the sample axis and score all repeats together.
        merged = []
        for batch_index in range(len(repeats[0]["gen_batches"])):
            draws = [p["gen_batches"][batch_index] for p in repeats]
            merged.append({key: np.concatenate([draw[key] for draw in draws]) for key in draws[0]})
        metric = TrajectoryMetrics(*self.static, logger=lambda line: None)
        direct = metric.evaluate(merged, repeats[0]["gt_batches"])
        for name, source in METRIC_SOURCES.items():
            self.assertAlmostEqual(pooled[name], direct[source], msg=name)
        with (self.output / "evaluation_pooled.csv").open(encoding="utf-8-sig") as stream:
            record, = csv.DictReader(stream)
        self.assertEqual(json.loads(record["result_paths"]), pooled["result_paths"])
        self.assertEqual(record["js_distance"], "0.0000")
        self.assertEqual(record["Dest_ACC_best"], "1.0000")
        self.assertEqual(len(list(self.output.glob("*.pkl"))), 3)

    def test_single_sample_and_interrupted_group_preserve_completed_results(self):
        self.experiment.args.num_samples = 1
        self.generated_destinations([1, 1])
        single = self.evaluate("A", self.context())
        saved = self.report()
        pooled, = saved["pooled"]
        run, = saved["runs"]
        for name in METRIC_SOURCES:
            self.assertAlmostEqual(pooled[name], run[name])
            self.assertIsNone(single[name + "_std"])
        self.assertAlmostEqual(pooled["Dest_ACC_best"], run["Dest_ACC"])
        self.assertAlmostEqual(pooled["LCSS_best"], run["LCSS"])

        self.experiment.args.num_samples = 3
        self.generated_destinations([2, 2, RuntimeError("generation interrupted")])
        context = self.context()
        with self.assertRaisesRegex(RuntimeError, "generation interrupted"):
            self.evaluate("B", context)
        self.assertIsNone(context.test_loader)
        saved = self.report()
        self.assertEqual([r["city"] for r in saved["pooled"]], ["A"])
        self.assertEqual([r["city"] for r in saved["runs"]], ["A", "B"])
        partial = next(s for s in saved["summaries"] if s["city"] == "B")
        self.assertEqual((partial["completed_repeats"], partial["requested_repeats"]), (1, 3))
        self.assertIsNone(partial["js_distance_std"])
        self.experiment.args.num_samples = 0
        with self.assertRaises(ValueError):
            self.evaluate("B", self.context())

    def test_reordered_ground_truth_cannot_contribute_to_best_of_k(self):
        metric = TrajectoryMetrics(*self.static, logger=lambda line: None)
        roads = np.array([[0, 1], [0, 2]])
        gt = dict(roads=roads, deltas=np.zeros_like(roads), mask=np.ones_like(roads))
        gen = dict(roads=roads[None], deltas=gt["deltas"][None], finish_steps=np.ones((1, 2), dtype=int))
        pool = {}
        metric.evaluate([gen], [gt], pooled=pool)
        before = metric.finish_pool(pool)
        swapped = {name: values[::-1] for name, values in gt.items()}
        with self.assertRaisesRegex(ValueError, "condition order"):
            metric.evaluate([gen], [swapped], pooled=pool)
        self.assertEqual(metric.finish_pool(pool), before)


if __name__ == "__main__":
    unittest.main()
