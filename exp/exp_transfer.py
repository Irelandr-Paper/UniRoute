import os
import pickle
import time
import gc
from contextlib import nullcontext
import json
import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm

from data_provider.transfer_data import (
    CyclingBatchLoader,
    build_experiment_data,
    materialize_static_info,
    materialize_test_loader,
)
from models import UniRoute
from utils.evaluation_report import collect_metrics, export_reports, log_summary
from utils.metrics import TrajectoryMetrics
from utils.util import (
    load_checkpoint,
    make_checkpoint_metadata,
    read_checkpoint_metadata,
    save_checkpoint,
    shift_left,
    transfer_mode,
)


class ExpTransfer:
    def __init__(self, args):
        self.args = args
        self._acquire_device()
        self.target_cities = self._resolve_target_cities()
        self.experiment_mode = transfer_mode(args.source_cities, args.target_variant, bool(args.ckpt_path))
        self.evaluation_only = self.experiment_mode == "evaluation"
        self._initial_checkpoint = None
        metadata = None
        if args.ckpt_path:
            self._initial_checkpoint = torch.load(args.ckpt_path, map_location="cpu")
            metadata = read_checkpoint_metadata(self._initial_checkpoint, args.ckpt_path)
        self.source_cities = list(args.source_cities or (metadata["source_cities"] if metadata else []))
        self.source_contexts, self.target_plans, self.time_metadata = build_experiment_data(
            args, args.source_cities, self.target_cities,
            time_metadata=metadata["time_normalizer"] if metadata else None,
        )
        self.trained_cities = set(metadata["trained_cities"] if metadata else [])
        self.tokenizer_cities = metadata["tokenizer_cities"] if metadata else []
        if self.evaluation_only:
            self.args.logger(
                f"[Evaluation] Checkpoint={args.ckpt_path}, trained_cities={sorted(self.trained_cities)}"
            )
        if self.args.target_variant == 'fewshot':
            fewshot_contexts = {
                plan["city"]: plan["train_context"]
                for plan in self.target_plans
                if plan["train_context"] is not None
            }
            sizes = ", ".join(
                f"{city}:train={ctx.train_size},val={ctx.val_size}"
                for city, ctx in fewshot_contexts.items()
            )
            self.args.logger(
                f"[TargetFewShot] Adaptation splits exclude all fixed target test sets. {sizes}"
            )
        self._write_protocol_metadata()
        # Initialize model shapes using the first available source or target graph.
        if self.source_contexts:
            self.model_static_info = self.source_contexts[0].static_info
        else:
            context = materialize_static_info(args, self.target_plans[0]["test_context"])
            self.model_static_info = context.static_info
        self._build_model()
        self._cache_city_static_infos()

    def _resolve_target_cities(self):
        if getattr(self.args, "target_cities", None):
            return list(self.args.target_cities)
        raise ValueError("Transfer stage requires --target_cities.")

    def _acquire_device(self):
        if torch.cuda.is_available():
            device = torch.device(f'cuda:{self.args.gpu}')
            self.args.logger(f'[Device] Use GPU: cuda:{self.args.gpu}')
        else:
            device = torch.device('cpu')
            self.args.logger('[Device] Use CPU')
        self.device = device

    def _build_model(self):
        self.model = UniRoute.Model(self.args, self.model_static_info).to(self.device)
        self.args.logger(f"[Model] Build transfer model: {self.args.model}.")
        self._initialize_weights()
        self._log_model_trainability("init")
        self._save_model_metadata()

    def _initialize_weights(self):
        # Full-model checkpoints include the tokenizer weights.
        if self._initial_checkpoint is not None:
            self.model.load_state_dict(self._initial_checkpoint["model_state"])
            self.args.logger(f"[Checkpoint] Restored model and source time scale from {self.args.ckpt_path}")
            self._initial_checkpoint = None
        elif self.args.tokenizer_ckpt_path:
            self.tokenizer_cities = self.model.load_tokenizer_checkpoint(
                self.args.tokenizer_ckpt_path,
                map_location="cpu",
            )
        if self.args.freeze_tokenizer:
            self.model.freeze_tokenizer()

    def _checkpoint_metadata(self, training_cities=()):
        return make_checkpoint_metadata(
            self.time_metadata, self.trained_cities | set(training_cities), self.tokenizer_cities,
            source_cities=self.source_cities,
        )

    def _write_protocol_metadata(self):
        path = os.path.join(self.args.output_dir, "data_protocol.json")
        splits = {
            plan["city"]: plan["train_context"].split_metadata
            for plan in self.target_plans if plan["train_context"] is not None
        }
        with open(path, "w", encoding="utf-8") as stream:
            json.dump({"experiment_mode": self.experiment_mode,
                       "source_cities": self.source_cities,
                       "trained_cities_at_start": sorted(self.trained_cities),
                       "time_normalizer": self.time_metadata, "fewshot_splits": splits},
                      stream, indent=2, ensure_ascii=False, allow_nan=False)

    def _log_model_trainability(self, label):
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        trainable_ratio = trainable_params / total_params * 100 if total_params else 0.0
        self.args.logger(f"[Model][{label}] Total params: {total_params:,} | "
                         f"Trainable: {trainable_params:,} ({trainable_ratio:.2f}%).")
        for name, module in self.model.named_children():
            module_total = sum(p.numel() for p in module.parameters())
            module_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            if module_total == 0:
                continue
            module_ratio = module_trainable / module_total * 100
            self.args.logger(f"[Model][{label}]   {name}: total={module_total:,}, "
                             f"trainable={module_trainable:,} ({module_ratio:.2f}%).")

    def _save_model_metadata(self):
        arch_path = os.path.join(self.args.output_dir, "model_arch.txt")
        with open(arch_path, "w", encoding="utf-8") as f:
            f.write(str(self.model))
            f.write("\n")

        trainable_params = {name for name, param in self.model.named_parameters() if param.requires_grad}
        shapes = {}
        for name, tensor in self.model.state_dict().items():
            shapes[name] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "requires_grad": name in trainable_params,
            }

        shapes_path = os.path.join(self.args.output_dir, "model_state_shapes.json")
        with open(shapes_path, "w", encoding="utf-8") as f:
            json.dump(shapes, f, indent=2, ensure_ascii=False)

        self.args.logger(f"[Model] Saved architecture to {arch_path}")
        self.args.logger(f"[Model] Saved state shapes to {shapes_path}")

    def _cache_city_static_infos(self):
        self._city_static_cache = {}
        for context in self.source_contexts:
            self._prepare_city_static(context)
        for plan in self.target_plans:
            for context in (plan["train_context"], plan["test_context"]):
                if context is not None and context.city in self._city_static_cache:
                    self._prepare_city_static(context)
        # In checkpoint-only inference the first target supplied model shapes.
        if not self.source_contexts:
            self._prepare_city_static(self.target_plans[0]["test_context"])
        self.model_static_info = None
        gc.collect()
        self.args.logger(
            f"[StaticCache] Prepared {list(self._city_static_cache)}; unseen target networks "
            "are loaded only when adaptation or evaluation starts."
        )

    def _prepare_city_static(self, context):
        if context.city not in self._city_static_cache:
            materialize_static_info(self.args, context)
            static = context.static_info
            metric_static = (static[4][:, 0].copy(), static[11].copy(), static[10].copy())
            model_static = self.model.trajectory_encoder.prepare_static_info(static, self.device)
            self._city_static_cache[context.city] = (model_static, metric_static)
        context.model_static_info, context.metric_static_info = self._city_static_cache[context.city]
        context.static_info = None
        context.static_cache.clear()

    def _release_city_static(self, city):
        self._city_static_cache.pop(city, None)
        contexts = list(self.source_contexts)
        for plan in self.target_plans:
            contexts.extend((plan["train_context"], plan["test_context"]))
        for context in contexts:
            if context is not None and context.city == city:
                context.static_info = None
                context.model_static_info = None
                context.metric_static_info = None
                context.static_cache.clear()
        if getattr(self, "_active_city", None) == city:
            self.model.clear_static_info()
            self._active_city = None

    def _select_optimizer(self):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if len(trainable_params) == 0:
            self.optimizer = None
            self.args.logger('[Optimizer] No trainable parameters. Skip optimizer creation.')
            return
        self.optimizer = AdamW(trainable_params, lr=self.args.lr, weight_decay=self.args.weight_decay)
        self.args.logger(f'[Optimizer] Use AdamW of lr: {self.args.lr}, weight_decay: {self.args.weight_decay}.')

    def _activate_city(self, context, training):
        # A target graph is loaded when first used and shared by adaptation and evaluation.
        if context.model_static_info is None:
            self._prepare_city_static(context)
        self.model.set_static_info_from_cache(context.model_static_info)
        self._active_city = context.city
        self.model.train(training)
        self.model.get_road_embeddings()

    def _to_device(self, batch):
        return {k: v.to(self.device) for k, v in batch.items()}

    def _compute_val_metrics(self, loader, context):
        # Teacher-forcing validation:
        # Road accuracy includes EOS. Time error covers road transitions only.
        self._activate_city(context, training=False)
        token_correct_sum, token_ae_sum, road_count, time_count = 0, 0.0, 0, 0
        traj_acc_sum, traj_mae_sum, traj_count = 0.0, 0.0, 0

        for batch in loader:
            batch = self._to_device(batch)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16) if self.args.use_amp else nullcontext():
                logits, time_pred = self.model.forward(batch)

            labels = batch["paths"]
            mask = batch["mask"]
            cand_mat, _ = self.model.get_road_candidates(labels)
            traj_count += labels.size(0)

            shifted_mask = shift_left(mask, PAD=0).bool()
            shifted_labels = shift_left(labels, PAD=0)
            shifted_deltas = shift_left(batch["deltas"], PAD=0)
            last_one_idx = shifted_mask.sum(dim=1).unsqueeze(1)
            shifted_mask.scatter_(1, last_one_idx, 1)
            shifted_labels.scatter_(1, last_one_idx, -1)
            road_count += shifted_mask.sum().item()

            label_idx = (cand_mat == shifted_labels.unsqueeze(-1)).long().argmax(dim=-1)
            pred_idx = torch.argmax(logits, dim=-1)
            road_correct = (pred_idx == label_idx) & shifted_mask
            road_counts = shifted_mask.sum(dim=1).clamp(min=1)
            traj_acc_sum += (road_correct.sum(dim=1).float() / road_counts).sum().item()
            token_correct_sum += road_correct.sum().item()

            time_pred = torch.gather(time_pred, dim=-1, index=label_idx.unsqueeze(-1)).squeeze(-1)
            time_pred = torch.expm1(context.normalizer.denorm(time_pred))
            shifted_deltas = torch.expm1(context.normalizer.denorm(shifted_deltas))
            shifted_mask.scatter_(1, last_one_idx, 0)
            time_count += shifted_mask.sum().item()

            abs_error = torch.abs(time_pred - shifted_deltas) * shifted_mask
            time_counts = shifted_mask.sum(dim=1).clamp(min=1)
            traj_mae_sum += (abs_error.sum(dim=1) / time_counts).sum().item()
            token_ae_sum += abs_error.sum().item()

        acc_token = token_correct_sum / road_count if road_count > 0 else 0.0
        mae_token = token_ae_sum / time_count if time_count > 0 else 0.0
        acc_traj = traj_acc_sum / traj_count if traj_count > 0 else 0.0
        mae_traj = traj_mae_sum / traj_count if traj_count > 0 else 0.0
        return {
            "acc_traj": acc_traj,
            "mae_traj": mae_traj,
            "acc_token": acc_token,
            "mae_token": mae_token,
            "traj_count": traj_count,
        }

    def _validate_contexts(self, contexts, step, stage_label):
        # Average the trajectory-level validation accuracy of each city equally.
        city_accs = []
        city_maes = []
        for context in contexts:
            metrics = self._compute_val_metrics(context.val_loader, context)
            city_accs.append(metrics["acc_traj"])
            city_maes.append(metrics["mae_traj"])
            self.args.logger(
                f"[Val][{stage_label}] step={step} city={context.city} "
                f"Road Acc(traj)={metrics['acc_traj']:.4f}, Time MAE(traj)={metrics['mae_traj']:.4f}, "
                f"Road Acc(token)={metrics['acc_token']:.4f}, Time MAE(token)={metrics['mae_token']:.4f}"
            )

        mean_acc = float(np.mean(city_accs)) if city_accs else 0.0
        mean_mae = float(np.mean(city_maes)) if city_maes else 0.0
        self.args.logger(
            f"[Val][{stage_label}] step={step} mean_city_acc={mean_acc:.4f}, mean_city_mae={mean_mae:.4f}"
        )
        return mean_acc, mean_mae

    def _train_contexts(self, train_contexts, val_contexts, best_model_path, stage_label):
        if not train_contexts:
            raise ValueError(f"No training contexts provided for stage {stage_label}.")

        # Reset the optimizer before each new training stage.
        self._select_optimizer()
        batchers = {ctx.city: CyclingBatchLoader(ctx.train_loader) for ctx in train_contexts}
        sampling_strategy = getattr(self.args, "city_sampling_strategy", "balanced")
        train_sizes = np.asarray([ctx.train_size for ctx in train_contexts], dtype=np.float64)
        if np.any(train_sizes <= 0):
            bad_cities = [ctx.city for ctx in train_contexts if ctx.train_size <= 0]
            raise ValueError(f"Training contexts with empty train split: {bad_cities}")
        city_probs = train_sizes / train_sizes.sum()
        sampled_city_counts = {ctx.city: 0 for ctx in train_contexts}
        if sampling_strategy == "natural":
            prob_text = ", ".join(
                f"{ctx.city}:{prob:.4f}({ctx.train_size})"
                for ctx, prob in zip(train_contexts, city_probs)
            )
            self.args.logger(
                f"[Train][{stage_label}] city_sampling_strategy=natural. "
                f"Each optimizer step samples {len(train_contexts)} city batches by train_size: {prob_text}"
            )
        else:
            self.args.logger(
                f"[Train][{stage_label}] city_sampling_strategy=balanced. "
                "Each optimizer step uses one batch from every training city."
            )
        best_val_acc = float('-inf')
        patience_counter = 0
        time_now = time.time()
        pbar = tqdm(range(1, self.args.max_steps + 1), desc=f"train[{stage_label}]", dynamic_ncols=True)

        for step in pbar:
            self.optimizer.zero_grad()
            step_loss = 0.0

            if sampling_strategy == "natural":
                sampled_cities = []
                for _ in train_contexts:
                    city_idx = int(np.random.choice(len(train_contexts), p=city_probs))
                    context = train_contexts[city_idx]
                    sampled_city_counts[context.city] += 1
                    sampled_cities.append(context.city)
                    batch = self._to_device(batchers[context.city].next_batch())
                    self._activate_city(context, training=True)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16) if self.args.use_amp else nullcontext():
                        logits, time_pred = self.model.forward(batch)
                        loss = self.model.compute_loss(batch, logits, time_pred)
                    (loss / len(train_contexts)).backward()
                    step_loss += loss.item()
                avg_step_loss = step_loss / len(train_contexts)
                sampled_city = "+".join(sampled_cities)
            else:
                for context in train_contexts:
                    # Take one batch per city to keep the loss balanced across cities.
                    batch = self._to_device(batchers[context.city].next_batch())
                    self._activate_city(context, training=True)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16) if self.args.use_amp else nullcontext():
                        logits, time_pred = self.model.forward(batch)
                        loss = self.model.compute_loss(batch, logits, time_pred)
                    (loss / len(train_contexts)).backward()
                    step_loss += loss.item()
                    sampled_city_counts[context.city] += 1
                avg_step_loss = step_loss / len(train_contexts)
                sampled_city = "all"

            self.optimizer.step()
            best_display = "NA" if best_val_acc == float('-inf') else f"{best_val_acc:.4f}"
            pbar.set_postfix(loss=f"{avg_step_loss:.4f}", city=sampled_city,
                             best=best_display, patience=patience_counter)

            if step % self.args.log_interval == 0 or step == 1:
                speed = (time.time() - time_now) / max(1, self.args.log_interval if step > 1 else 1)
                sampled_total = max(1, sum(sampled_city_counts.values()))
                city_mix = ", ".join(
                    f"{city}:{count / sampled_total:.4f}"
                    for city, count in sampled_city_counts.items()
                )
                self.args.logger(
                    f"[Train][{stage_label}] step={step}/{self.args.max_steps} "
                    f"loss={avg_step_loss:.4f} city={sampled_city} "
                    f"sampled_city_mix=[{city_mix}] speed={speed:.4f}s/step"
                )
                time_now = time.time()

            if step % self.args.val_steps != 0 and step != self.args.max_steps:
                continue

            val_acc, _ = self._validate_contexts(val_contexts, step, stage_label)
            if val_acc > best_val_acc:
                self.args.logger(
                    f"[Checkpoint][{stage_label}] ACC increased ({best_val_acc:.4f} -> {val_acc:.4f}). Save model."
                )
                best_val_acc = val_acc
                patience_counter = 0
                save_checkpoint(self.model, best_model_path, self.optimizer,
                                metadata=self._checkpoint_metadata(ctx.city for ctx in train_contexts))
            elif step >= self.args.min_steps:
                patience_counter += 1
                self.args.logger(
                    f"[EarlyStop][{stage_label}] No improvement after min_steps. "
                    f"Patience {patience_counter}/{self.args.patience}"
                )

            if step >= self.args.min_steps and patience_counter >= self.args.patience:
                self.args.logger(f"[EarlyStop][{stage_label}] Triggered at step {step}.")
                break

            best_display = "NA" if best_val_acc == float('-inf') else f"{best_val_acc:.4f}"
            pbar.set_postfix(loss=f"{avg_step_loss:.4f}", best=best_display, patience=patience_counter)
            time_now = time.time()

        pbar.close()
        load_checkpoint(self.model, best_model_path)
        self.trained_cities.update(ctx.city for ctx in train_contexts)
        return best_model_path

    def _result_file_name(self, city, mode):
        prefix = f"{city}_{mode}" if mode else city
        if prefix:
            return f"{prefix}_{self.args.inference_results}.pkl"
        return f"{self.args.inference_results}.pkl"

    @torch.no_grad()
    def _run_target_inference(self, context, city, mode, test_path, checkpoint):
        if self.args.num_samples < 1:
            raise ValueError("num_samples must be positive")
        if not hasattr(self, "_evaluation_rows"):
            self._evaluation_rows = []
            self._pooled_evaluation_rows = []
        rows = []
        try:
            self._activate_city(context, training=False)
            materialize_test_loader(self.args, context, test_path)
            evaluator = self._target_metrics(context)
            pool = {}
            group = {
                "run_id": self.args.run_id, "model": self.args.model, "seed": self.args.seed,
                "city": city, "mode": mode, "checkpoint": checkpoint, "test_path": test_path,
            }
            provenance = {
                "experiment_mode": self.experiment_mode,
                "trained_cities": "+".join(sorted(self.trained_cities)),
            }
            # Evaluation draws use one continuous random stream.
            for repeat in range(1, self.args.num_samples + 1):
                self.args.logger(
                    f"[Generation][{city}][{mode}] repeat={repeat}/{self.args.num_samples}; "
                    "one trajectory per OD; no reseeding")
                gen_batches, gt_batches = [], []
                for batch in tqdm(context.test_loader):
                    gt_batches.append({
                        "roads": batch["paths"].numpy(),
                        "deltas": torch.expm1(context.normalizer.denorm(batch["deltas"])).numpy(),
                        "mask": batch["mask"].numpy(),
                    })
                    batch = self._to_device(batch)
                    gen_roads, gen_deltas, finish_steps = self.batch_inference(
                        batch, context.normalizer, num_samples=1)
                    gen_batches.append({
                        "roads": gen_roads.cpu().numpy(),
                        "deltas": torch.expm1(context.normalizer.denorm(gen_deltas.float())).cpu().numpy(),
                        "finish_steps": finish_steps.cpu().numpy(),
                    })
                stem, extension = os.path.splitext(self._result_file_name(city, mode))
                save_path = os.path.join(self.args.output_dir, f"{stem}_repeat{repeat}{extension}")
                with open(save_path, "wb") as stream:
                    pickle.dump({
                        "city": city, "mode": mode, "repeat": repeat,
                        "num_repeats": self.args.num_samples, "samples_per_od": 1,
                        "checkpoint": checkpoint, "test_path": test_path,
                        "protocol": "independent_evaluation_one_per_od",
                        "protocol_metadata": self._checkpoint_metadata(),
                        "gen_batches": gen_batches, "gt_batches": gt_batches,
                    }, stream)
                self.args.logger(f"[Inference][{city}][{mode}][repeat={repeat}] Saved results to {save_path}")
                metrics = evaluator.evaluate(gen_batches, gt_batches, pooled=pool)
                del gen_batches, gt_batches
                row = {
                    **group, "repeat": repeat, "requested_repeats": self.args.num_samples,
                    "num_od": context.test_size, "result_path": save_path,
                    **provenance, **collect_metrics(metrics),
                }
                rows.append(row)
                self._evaluation_rows.append(row)
                # Save each completed evaluation, including partial experiments.
                export_reports(self.args.output_dir, self._evaluation_rows, self._pooled_evaluation_rows)

            pooled_row = {
                **group, **provenance, "requested_repeats": self.args.num_samples, "num_od": context.test_size,
                "samples_per_od": len(rows), "num_generated": len(rows) * context.test_size,
                "result_paths": [row["result_path"] for row in rows],
                **collect_metrics(evaluator.finish_pool(pool), pooled=True),
            }
            self._pooled_evaluation_rows.append(pooled_row)
            export_reports(self.args.output_dir, self._evaluation_rows, self._pooled_evaluation_rows)
            summary = log_summary(self.args.logger, rows, pooled_row)
            self.args.logger(f"[EvaluationExport] CSV/JSON saved to {self.args.output_dir}")
            return summary
        finally:
            context.test_loader = None
            context.test_size = 0
            gc.collect()

    @torch.no_grad()
    def batch_inference(self, batch, normalizer, num_samples=1):
        all_roads, all_deltas, all_finish_steps = [], [], []
        with torch.amp.autocast('cuda', dtype=torch.bfloat16) if self.args.use_amp else nullcontext():
            for _ in range(num_samples):
                gen_roads, gen_deltas, finish_steps = self.model.generate(
                    start_road=batch["paths"][:, 0],
                    dest_road=batch["dest_road"],
                    start_delta=batch["deltas"][:, 0],
                    start_timestamp=batch["timestamps"][:, 0],
                    max_gen_len=self.args.max_gen_len,
                    temperature=self.args.temperature,
                    top_k=self.args.top_k,
                    top_p=self.args.top_p,
                    strategy=self.args.strategy,
                    normalizer=normalizer,
                )
                all_roads.append(gen_roads)
                all_deltas.append(gen_deltas)
                all_finish_steps.append(finish_steps)

        return torch.stack(all_roads), torch.stack(all_deltas), torch.stack(all_finish_steps)

    def _target_metrics(self, context):
        return TrajectoryMetrics(
            road_lengths=context.metric_static_info[0],
            coordinates=context.metric_static_info[1],
            m_coords=context.metric_static_info[2],
            logger=self.args.logger,
        )

    def _plans_by_city(self):
        grouped = {}
        for plan in self.target_plans:
            grouped.setdefault(plan["city"], []).append(plan)
        return grouped

    def run(self):
        if self.source_contexts:
            # Select the shared source checkpoint by mean city validation accuracy.
            source_best_path = os.path.join(self.args.output_dir, "best_source_model.pth")
            self._train_contexts(
                train_contexts=self.source_contexts,
                val_contexts=self.source_contexts,
                best_model_path=source_best_path,
                stage_label="source",
            )
        else:
            source_best_path = self.args.ckpt_path
            self.args.logger(f"[Stage] Source model: {source_best_path}")

        # Keep only the graphs needed for target evaluation or adaptation.
        for city in set(self._city_static_cache) - set(self.target_cities):
            self._release_city_static(city)

        if self.args.target_variant == 'zeroshot':
            # Evaluate each target city using the source checkpoint.
            for city, plans in self._plans_by_city().items():
                for plan in plans:
                    self.args.logger(f"[Target][{city}][{plan['mode']}] Use test file: {plan['path']}")
                    self._run_target_inference(plan["test_context"], city, plan["mode"], plan["path"], source_best_path)
                self._release_city_static(city)
            return

        # Start each target adaptation from the same source checkpoint.
        source_training_cities = set(self.trained_cities)
        for city, plans in self._plans_by_city().items():
            train_context = plans[0]["train_context"]
            if train_context is None:
                raise ValueError(f"Missing few-shot train context for target city: {city}")
            self.args.logger(f"[Target][{city}] Few-shot adaptation excludes all fixed test sets.")
            load_checkpoint(self.model, source_best_path)
            self.trained_cities = set(source_training_cities)
            target_best_path = os.path.join(self.args.output_dir, f"best_target_{city}.pth")
            self._train_contexts(
                train_contexts=[train_context],
                val_contexts=[train_context],
                best_model_path=target_best_path,
                stage_label=f"target-{city}",
            )
            for plan in plans:
                self.args.logger(f"[Target][{city}][{plan['mode']}] Evaluate on test file: {plan['path']}")
                load_checkpoint(self.model, target_best_path)
                self._run_target_inference(plan["test_context"], city, plan["mode"], plan["path"], target_best_path)
            self._release_city_static(city)
