import os
import time
import gc
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from data_provider.data_loader import DatasetVecCity
from models import UniRoute
from models.TrajectoryEncoder import TrajectoryEncoder


def _tokenizer_checkpoint_metadata(args, cities, step, validation_loss):
    """Record the data actually used by this static-network pretraining run."""
    return {
        "schema_version": 1,
        "protocol_version": args.protocol_version,
        "stage": "tokenizer_pretrain",
        "tokenizer_cities": list(cities),
        "data_usage": "static_road_networks_only",
        "model_config": {
            name: getattr(args, name)
            for name in (
                "model", "traj_emb_dim", "attr_dim", "gat_layers", "gat_heads",
                "gnn_dropout", "hyper_layers",
            )
        },
        "pretraining": {
            name: getattr(args, name)
            for name in (
                "seed", "tokenizer_bs", "tokenizer_tau", "tokenizer_recon_lambda",
                "lr", "weight_decay",
            )
        },
        "selection": {
            "metric": "mean_city_tokenizer_loss",
            "step": int(step),
            "value": float(validation_loss),
        },
    }


class TokenizerCityContext:
    def __init__(self, city, static_info, model_static_info=None):
        self.city = city
        self.static_info = static_info
        self.model_static_info = model_static_info


class ExpTokenizer:
    def __init__(self, args):
        self.args = args
        if not args.tokenizer_cities:
            raise ValueError("--tokenizer_cities must contain at least one city.")
        if len(set(args.tokenizer_cities)) != len(args.tokenizer_cities):
            raise ValueError("--tokenizer_cities must not contain duplicate cities.")
        self._acquire_device()
        self.contexts = [self._build_city_context(city) for city in args.tokenizer_cities]
        self.model_static_info = self.contexts[0].static_info
        self._build_model()
        self._cache_city_static_infos()
        self._select_optimizer()

    def _acquire_device(self):
        if torch.cuda.is_available():
            self.device = torch.device(f'cuda:{self.args.gpu}')
            self.args.logger(f'[Device] Use GPU: cuda:{self.args.gpu}')
        else:
            self.device = torch.device('cpu')
            self.args.logger('[Device] Use CPU')

    def _build_city_context(self, city):
        dataset_root = os.path.join(self.args.root_path, city)
        static_info = DatasetVecCity.load_static(dataset_root, use_cache=self.args.data_cache, logger=self.args.logger)
        self.args.logger(
            f"[TokenizerData] city={city} roads={len(static_info[0])} hyperedges={len(static_info[13])}"
        )
        return TokenizerCityContext(city=city, static_info=static_info)

    def _build_model(self):
        self.model = UniRoute.Model(self.args, self.model_static_info).to(self.device)
        d = self.args.traj_emb_dim
        self.attr_decoder = nn.Linear(d * 2, d).to(self.device)
        total_params = sum(p.numel() for p in self.model.parameters())
        decoder_params = sum(p.numel() for p in self.attr_decoder.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad) + decoder_params
        self.args.logger(f"[Model] Build tokenizer pretrain model: {self.args.model}.")
        self.args.logger(
            f"[Model] Total params: {total_params:,} | "
            f"Trainable params include. tokenizer attr decoder: {trainable_params:,}."
        )

    def _cache_city_static_infos(self):
        for context in self.contexts:
            context.model_static_info = TrajectoryEncoder.prepare_static_info(context.static_info, self.device)
            context.static_info = None
        self.model_static_info = None
        gc.collect()
        self.args.logger(
            f"[StaticCache] Cached tokenizer static tensors on {self.device} for: "
            f"{', '.join(context.city for context in self.contexts)}. Released CPU static_info."
        )

    def _select_optimizer(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        params.extend(p for p in self.attr_decoder.parameters() if p.requires_grad)
        self.optimizer = AdamW(params, lr=self.args.lr, weight_decay=self.args.weight_decay)
        self.args.logger(f'[Optimizer] Use AdamW of lr: {self.args.lr}, weight_decay: {self.args.weight_decay}.')

    def _activate_city(self, context):
        self.model.set_static_info_from_cache(context.model_static_info)
        self.model.train()
        self.attr_decoder.train()

    def _sample_train_roads(self, num_roads):
        bs = min(self.args.tokenizer_bs, num_roads)
        return torch.randperm(num_roads, device=self.device)[:bs]

    def _contrastive_loss(self, z_topo, z_hyper, idx):
        # Symmetric InfoNCE. Positive pairs are the same road under topo/hyper views;
        # negatives are other sampled roads from the same city.
        topo = F.normalize(z_topo[idx], dim=-1)
        hyper = F.normalize(z_hyper[idx], dim=-1)
        sim = topo @ hyper.T
        logits = sim / self.args.tokenizer_tau
        labels = torch.arange(idx.size(0), device=self.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        return loss, self._contrastive_metrics(loss, sim)

    @staticmethod
    def _empty_metric_sums():
        return {
            "loss": 0.0,
            "loss_contrast": 0.0,
            "loss_recon": 0.0,
            "loss_total": 0.0,
            "pos_sim": 0.0,
            "neg_sim": 0.0,
            "sim_gap": 0.0,
            "weight": 0.0,
        }

    @staticmethod
    def _add_metric_sums(metric_sums, metrics, weight):
        for key, value in metrics.items():
            metric_sums[key] += value * weight
        metric_sums["weight"] += weight

    @staticmethod
    def _mean_metrics(metric_sums):
        weight = max(metric_sums["weight"], 1.0)
        return {
            key: value / weight
            for key, value in metric_sums.items()
            if key != "weight"
        }

    @torch.no_grad()
    def _contrastive_metrics(self, loss, sim):
        batch_size = sim.size(0)
        pos_sim = sim.diag().mean()
        if batch_size > 1:
            neg_sim = (sim.sum() - sim.diag().sum()) / (batch_size * (batch_size - 1))
        else:
            neg_sim = sim.new_tensor(0.0)
        return {
            "loss": loss.detach().item(),
            "pos_sim": pos_sim.item(),  # Most useful similarity metric when comparing across tau values.
            "neg_sim": neg_sim.item(),
            "sim_gap": (pos_sim - neg_sim).item(),
        }

    def _tokenizer_loss(self, z_topo, z_hyper, x, idx):
        """
        Appendix B.3 tokenizer objective: symmetric cross-view contrastive loss
        plus reconstruction of the original attribute representation.
        """
        # Contrastive loss.
        loss_contrast, metrics = self._contrastive_loss(z_topo, z_hyper, idx)
        # Reconstruction loss.
        z_pair = torch.cat([z_topo, z_hyper], dim=-1)
        x_hat = self.attr_decoder(z_pair)
        loss_recon = F.mse_loss(x_hat, x.detach())
        # Weighted objective.
        loss = loss_contrast + self.args.tokenizer_recon_lambda * loss_recon
        metrics["loss"] = loss.detach().item()
        metrics["loss_contrast"] = loss_contrast.detach().item()
        metrics["loss_recon"] = loss_recon.detach().item()
        metrics["loss_total"] = loss.detach().item()
        return loss, metrics

    def run(self):
        best_loss = float('inf')
        best_path = os.path.join(self.args.output_dir, "best_tokenizer.pth")
        patience_counter = 0
        time_now = time.time()
        pbar = tqdm(range(1, self.args.max_steps + 1), desc="tokenizer", dynamic_ncols=True)

        for step in pbar:
            self.optimizer.zero_grad()
            step_metrics = self._empty_metric_sums()

            for context in self.contexts:
                # Algorithm 1: every optimizer step receives one road minibatch
                # from each tokenizer-pretraining city and averages city losses.
                self._activate_city(context)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16) if self.args.use_amp else nullcontext():
                    z_topo, z_hyper, x = self.model.trajectory_encoder.compute_road_views(
                        tokenizer_training=True)
                    idx = self._sample_train_roads(z_topo.size(0))
                    loss, metrics = self._tokenizer_loss(z_topo, z_hyper, x, idx)
                (loss / len(self.contexts)).backward()
                self._add_metric_sums(step_metrics, metrics, weight=idx.size(0))

            self.optimizer.step()
            avg_step_metrics = self._mean_metrics(step_metrics)

            pbar.set_postfix(
                loss=f"{avg_step_metrics['loss']:.4f}",
                contrast=f"{avg_step_metrics['loss_contrast']:.4f}",
                recon=f"{avg_step_metrics['loss_recon']:.4f}",
                gap=f"{avg_step_metrics['sim_gap']:.3f}",
                best=f"{best_loss:.4f}",
            )
            if step % self.args.log_interval == 0 or step == 1:
                speed = (time.time() - time_now) / max(1, self.args.log_interval if step > 1 else 1)
                self.args.logger(
                    f"[TokenizerTrain] step={step}/{self.args.max_steps} "
                    f"loss={avg_step_metrics['loss']:.4f} "
                    f"loss_contrast={avg_step_metrics['loss_contrast']:.4f} "
                    f"loss_recon={avg_step_metrics['loss_recon']:.4f} "
                    f"recon_lambda={self.args.tokenizer_recon_lambda:.4f} "
                    f"pos_sim={avg_step_metrics['pos_sim']:.4f} "
                    f"neg_sim={avg_step_metrics['neg_sim']:.4f} "
                    f"sim_gap={avg_step_metrics['sim_gap']:.4f} "
                    f"speed={speed:.4f}s/step"
                )
                time_now = time.time()

            if step % self.args.val_steps != 0 and step != self.args.max_steps:
                continue

            val_loss = self.validate()
            if val_loss < best_loss:
                self.args.logger(
                    f"[TokenizerCheckpoint] loss decreased ({best_loss:.4f} -> {val_loss:.4f}). Save tokenizer."
                )
                best_loss = val_loss
                patience_counter = 0
                self.save_tokenizer(best_path, step=step, validation_loss=val_loss)
            elif step >= self.args.min_steps:
                patience_counter += 1
                self.args.logger(
                    f"[TokenizerEarlyStop] No improvement after min_steps. "
                    f"Patience {patience_counter}/{self.args.patience}"
                )

            if step >= self.args.min_steps and patience_counter >= self.args.patience:
                self.args.logger(f"[TokenizerEarlyStop] Triggered at step {step}.")
                break

        pbar.close()
        self.args.logger(f"[TokenizerTrain] Finished. Best tokenizer path: {best_path}")

    @torch.no_grad()
    def validate(self):
        city_metric_list = []
        self.model.eval()
        self.attr_decoder.eval()
        for context in self.contexts:
            self.model.set_static_info_from_cache(context.model_static_info)
            z_topo, z_hyper, x = self.model.trajectory_encoder.compute_road_views(
                tokenizer_training=True)
            city_metric_sums = self._empty_metric_sums()
            city_batches = 0
            num_roads = z_topo.size(0)
            for start in range(0, num_roads, self.args.tokenizer_bs):  # Validate over the full road network.
                end = min(start + self.args.tokenizer_bs, num_roads)
                if end - start < 2:
                    continue
                idx = torch.arange(start, end, device=self.device)
                _, metrics = self._tokenizer_loss(z_topo, z_hyper, x, idx)
                self._add_metric_sums(city_metric_sums, metrics, weight=idx.size(0))
                city_batches += 1
            city_metrics = self._mean_metrics(city_metric_sums)
            city_metric_list.append(city_metrics)
            self.args.logger(
                f"[TokenizerVal] city={context.city} "
                f"loss={city_metrics['loss']:.4f} "
                f"loss_contrast={city_metrics['loss_contrast']:.4f} "
                f"loss_recon={city_metrics['loss_recon']:.4f} "
                f"pos_sim={city_metrics['pos_sim']:.4f} "
                f"neg_sim={city_metrics['neg_sim']:.4f} "
                f"sim_gap={city_metrics['sim_gap']:.4f} "
                f"batches={city_batches}"
            )
        mean_metrics = {
            key: sum(city_metrics[key] for city_metrics in city_metric_list) / len(city_metric_list)
            for key in city_metric_list[0]
        }
        self.args.logger(
            f"[TokenizerVal] mean_loss={mean_metrics['loss']:.4f} "
            f"loss_contrast={mean_metrics['loss_contrast']:.4f} "
            f"loss_recon={mean_metrics['loss_recon']:.4f} "
            f"pos_sim={mean_metrics['pos_sim']:.4f} "
            f"neg_sim={mean_metrics['neg_sim']:.4f} "
            f"sim_gap={mean_metrics['sim_gap']:.4f}"
        )
        return mean_metrics["loss"]

    def save_tokenizer(self, path, *, step, validation_loss):
        # Save only the road-tokenizer encoders needed to instantiate road views.
        # Pretraining-only projection/decoder heads are omitted, and the Eq. (4)
        # fusion layer is left for trajectory-generator training.
        tokenizer_state = {
            key: value.detach().cpu()
            for key, value in self.model.tokenizer_state_dict().items()
        }
        cities = [context.city for context in self.contexts]
        metadata = _tokenizer_checkpoint_metadata(self.args, cities, step, validation_loss)
        torch.save(
            {
                "tokenizer_state": tokenizer_state,
                "tokenizer_cities": cities,
                "protocol_metadata": metadata,
            },
            path,
        )
        self.args.logger(f"[TokenizerCheckpoint] Saved tokenizer to {path}")
