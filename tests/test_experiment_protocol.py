"""Check evaluation semantics and warm-start provenance without a road graph."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from exp.exp_transfer import ExpTransfer
from run import _mode_tag
from utils.util import (
    load_checkpoint,
    make_checkpoint_metadata,
    read_checkpoint_metadata,
    save_checkpoint,
    transfer_mode,
)


class ExperimentProtocolTests(unittest.TestCase):
    def setUp(self):
        self.time_metadata = {
            "version": 1, "kind": "zscore_log1p_delta", "mean": 1.5,
            "std": 0.5, "count": 40, "source_cities": ["Source"],
        }

    def test_transfer_mode_selection(self):
        self.assertEqual(transfer_mode([], "zeroshot", True), "evaluation")
        self.assertEqual(transfer_mode([], "fewshot", True), "fewshot")
        self.assertEqual(transfer_mode(["Source"], "zeroshot", True), "source_training")
        args = SimpleNamespace(stage="transfer", source_cities=[], target_variant="zeroshot", ckpt_path="adapted.pth")
        self.assertEqual(_mode_tag(args), "evaluation")

    def constructor(self, directory, metadata, source_cities, target_variant="zeroshot"):
        args = SimpleNamespace(
            ckpt_path="saved.pth", source_cities=source_cities, target_cities=["Target"],
            target_variant=target_variant, gpu=0, output_dir=directory,
            logger=lambda message: None, tokenizer_ckpt_path="", freeze_tokenizer=False,
        )
        target = SimpleNamespace(static_info=("static",))
        plans = [{"city": "Target", "train_context": None, "test_context": target}]
        sources = [SimpleNamespace(city=city, static_info=("static",)) for city in source_cities]
        checkpoint = {"model_state": {}, "protocol_metadata": metadata}
        with patch("exp.exp_transfer.torch.load", return_value=checkpoint), \
                patch("exp.exp_transfer.build_experiment_data", return_value=(sources, plans, self.time_metadata)) as factory, \
                patch("exp.exp_transfer.materialize_static_info", return_value=target), \
                patch.object(ExpTransfer, "_build_model"), \
                patch.object(ExpTransfer, "_cache_city_static_infos"):
            experiment = ExpTransfer(args)
        experiment.model = SimpleNamespace(load_state_dict=Mock())
        return experiment, factory

    def test_adapted_checkpoint_evaluates_without_source_data_or_retraining(self):
        metadata = make_checkpoint_metadata(self.time_metadata, ["Source", "Target"], ["Source", "Target"])
        with TemporaryDirectory() as directory:
            experiment, factory = self.constructor(directory, metadata, [])
            self.assertEqual(factory.call_args.args[1], [])
            self.assertEqual(factory.call_args.kwargs["time_metadata"], self.time_metadata)
            experiment._initialize_weights()
            experiment.model.load_state_dict.assert_called_once_with({})
            self.assertEqual(experiment.experiment_mode, "evaluation")
            self.assertEqual(experiment.trained_cities, {"Source", "Target"})
            saved = json.loads((Path(directory) / "data_protocol.json").read_text())
            self.assertEqual(saved["source_cities"], ["Source"])
            self.assertEqual(saved["trained_cities_at_start"], ["Source", "Target"])
            self.assertEqual(experiment._checkpoint_metadata()["trained_cities"], ["Source", "Target"])

    def test_expanded_warm_start_keeps_scaler_sources_separate_from_training_sources(self):
        metadata = make_checkpoint_metadata(self.time_metadata, ["Source"], ["Source", "Other"])
        with TemporaryDirectory() as directory:
            experiment, factory = self.constructor(directory, metadata, ["Source", "Other"])
            self.assertEqual(factory.call_args.args[1], ["Source", "Other"])
            experiment._initialize_weights()
            saved = experiment._checkpoint_metadata(["Source", "Other"])
            self.assertEqual(saved["source_cities"], ["Source", "Other"])
            self.assertEqual(saved["time_normalizer"]["source_cities"], ["Source"])
            self.assertEqual(saved["time_normalizer"], self.time_metadata)
            self.assertEqual(saved["trained_cities"], ["Other", "Source"])
            self.assertEqual(experiment.experiment_mode, "source_training")

    def test_fewshot_reuse_is_controlled_by_configuration(self):
        metadata = make_checkpoint_metadata(self.time_metadata, ["Source", "Target"], ["Source"])
        with TemporaryDirectory() as directory:
            experiment, factory = self.constructor(directory, metadata, [], target_variant="fewshot")
            experiment._initialize_weights()
            self.assertEqual(experiment.experiment_mode, "fewshot")
            self.assertEqual(factory.call_args.kwargs["time_metadata"], self.time_metadata)
            experiment.model.load_state_dict.assert_called_once_with({})

    def test_warm_start_records_all_trained_cities(self):
        metadata = make_checkpoint_metadata(self.time_metadata, ["Source", "Target"], ["Source"])
        with TemporaryDirectory() as directory:
            experiment, factory = self.constructor(directory, metadata, ["Source", "Other"])
            self.assertEqual(experiment.trained_cities, {"Source", "Target"})
            self.assertEqual(factory.call_args.args[1], ["Source", "Other"])
            self.assertEqual(factory.call_args.kwargs["time_metadata"], self.time_metadata)

    def test_checkpoint_round_trip_restores_weights_optimizer_and_time_scale(self):
        model = torch.nn.Linear(2, 1)
        model.logger = Mock()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        metadata = make_checkpoint_metadata(self.time_metadata, ["Source", "Target"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            save_checkpoint(model, path, optimizer, metadata=metadata)
            checkpoint = torch.load(path, map_location="cpu")
            self.assertEqual(read_checkpoint_metadata(checkpoint, path), metadata)
            self.assertEqual(metadata["tokenizer_cities"], [])
            restored = torch.nn.Linear(2, 1)
            restored.logger = Mock()
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.001)
            load_checkpoint(restored, path, restored_optimizer)
            torch.testing.assert_close(restored.weight, model.weight)
            torch.testing.assert_close(restored.bias, model.bias)
            self.assertEqual(restored_optimizer.param_groups[0]["lr"], 0.002)
            torch.testing.assert_close(restored_optimizer.state[restored.weight]["exp_avg"],
                                       optimizer.state[model.weight]["exp_avg"])

    def test_checkpoint_requires_model_parameters_protocol_and_fitted_scale(self):
        metadata = make_checkpoint_metadata(self.time_metadata, ["Source"])
        for field in metadata:
            incomplete = dict(metadata)
            del incomplete[field]
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, field):
                read_checkpoint_metadata({"model_state": {}, "protocol_metadata": incomplete}, "model.pth")
        for changes in ({"protocol_version": "unsupported"}, {"trained_cities": "Source"},
                        {"time_normalizer": dict(self.time_metadata, std=0)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                read_checkpoint_metadata({"model_state": {}, "protocol_metadata": metadata | changes}, "model.pth")
        with self.assertRaisesRegex(ValueError, "model_state"):
            read_checkpoint_metadata({"protocol_metadata": metadata}, "model.pth")
        with self.assertRaisesRegex(ValueError, "protocol_metadata"):
            read_checkpoint_metadata({"model_state": {}}, "model.pth")


if __name__ == "__main__":
    unittest.main()
