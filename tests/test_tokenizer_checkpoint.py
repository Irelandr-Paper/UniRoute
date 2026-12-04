import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data_provider.data_loader import DatasetVecCity
from exp.exp_tokenizer import ExpTokenizer
from models.UniRoute import Model
from run import get_args
from utils.util import PROTOCOL_VERSION


class TokenizerCheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "best_tokenizer.pth"
        with patch.object(sys, "argv", ["run.py", "--tokenizer_cities", "Source", "--traj_emb_dim", "16",
                                         "--gat_layers", "2", "--gat_heads", "2", "--hyper_layers", "2"]):
            args = get_args()
        args.logger = lambda message: None
        args.protocol_version = PROTOCOL_VERSION
        static = (
            [0, 1], [[1], []], np.array([[0], [1]]), [1], np.array([[4.], [5.]]),
            [[0], [1]], [1.], [[0., 0., 0.]], [[0., 5.], [np.inf, 0.]], 5.,
            np.zeros((2, 2)), None, [[0, 1], [0, 0]], [0], [1.], 0, np.zeros((2, 2, 3)),
        )
        with patch.object(DatasetVecCity, "load_static", return_value=static), \
                patch("torch.cuda.is_available", return_value=False):
            pretraining = ExpTokenizer(args)
        pretraining.save_tokenizer(self.path, step=1, validation_loss=1.)
        self.saved = torch.load(self.path, weights_only=True)
        self.model = Model(args, static).eval()
        self.model.set_static_info_from_cache(pretraining.contexts[0].model_static_info)

    def test_round_trip_restores_all_road_view_branches_and_preserves_city_mask(self):
        weights = self.saved["tokenizer_state"]
        self.assertEqual({name.split(".")[0] for name in weights}, {
            "attr_discrete_embeddings", "attr_continuous_projections", "mlp_attr",
            "gnn_topo", "gnn_topo_norm", "hgnn_hyper",
        })
        encoder = self.model.trajectory_encoder
        local_state = {name: value.clone() for name, value in encoder.state_dict().items() if name not in weights}
        self.model.get_road_embeddings()
        cities = self.model.load_tokenizer_checkpoint(self.path, map_location="cpu")
        self.assertEqual(cities, ["Source"])
        self.assertIsNone(self.model.road_embeddings)
        self.assertIsNone(encoder._road_bank_cache)
        self.assertEqual(encoder.cand_mask.tolist(), [[True, True], [True, False]])
        self.model.freeze_tokenizer()
        for name, value in encoder.state_dict().items():
            torch.testing.assert_close(value, weights[name] if name in weights else local_state[name], rtol=0, atol=0)
        for name, param in encoder.named_parameters():
            self.assertEqual(param.requires_grad, name not in weights)

    def test_rejects_incorrect_checkpoint_or_tensor_before_loading(self):
        weights = self.saved["tokenizer_state"]
        first, *_, last = weights
        missing_weight = weights.copy()
        del missing_weight[last]
        bad_shape = dict(weights)
        bad_shape[last] = torch.empty(0)
        invalid_checkpoints = [
            ({"model_state": self.model.state_dict()}, "--ckpt_path"),
            (weights, "--tokenizer_ckpt_path"),
            (dict(self.saved, tokenizer_state=missing_weight), "parameter names"),
            (dict(self.saved, tokenizer_state=dict(weights, extra=torch.ones(1))), "parameter names"),
            (dict(self.saved, tokenizer_state=bad_shape), last),
            (dict(self.saved, tokenizer_cities=["Other"]), "metadata"),
            (dict(self.saved, protocol_metadata=dict(self.saved["protocol_metadata"], protocol_version=None)), "metadata"),
        ]
        first_before = self.model.tokenizer_state_dict()[first].clone()
        for checkpoint, message in invalid_checkpoints:
            with self.subTest(message=message):
                torch.save(checkpoint, self.path)
                with self.assertRaisesRegex(ValueError, message):
                    self.model.load_tokenizer_checkpoint(self.path, map_location="cpu")
                torch.testing.assert_close(self.model.tokenizer_state_dict()[first], first_before, rtol=0, atol=0)
