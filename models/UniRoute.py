import heapq
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from models.TrajectoryEncoder import TrajectoryEncoder
from utils.util import PROTOCOL_VERSION, shift_left, select_next_token


def _distance_in_meters(encoded):
    """Invert the static road network's log1p(distance) / log1p(1000) encoding."""
    if encoded.dtype in (torch.float16, torch.bfloat16):
        encoded = encoded.float()
    return torch.expm1(encoded * math.log1p(1000.0))


class Model(nn.Module):
    TOKENIZER_MODULES = (
        "attr_discrete_embeddings",
        "attr_continuous_projections",
        "mlp_attr",
        "gnn_topo",
        "gnn_topo_norm",
        "hgnn_hyper",
    )

    @classmethod
    def is_tokenizer_param_key(cls, key):
        return key.partition(".")[0] in cls.TOKENIZER_MODULES

    def tokenizer_state_dict(self):
        return {name: tensor for name, tensor in self.trajectory_encoder.state_dict().items()
                if self.is_tokenizer_param_key(name)}

    def __init__(self, configs, static_info):
        super().__init__()
        self.logger = configs.logger
        self.lambda_time = configs.lambda_time
        d = configs.traj_emb_dim
        self.IGNORE_INDEX = -100
        # Paper Sec. 3.1-3.2: TrajectoryEncoder contains the universal road
        # tokenizer, timestamp embedding, destination-prefix autoregressive
        # encoder, and STRoPE-equipped Transformer blocks.
        self.trajectory_encoder = TrajectoryEncoder(configs, static_info)
        self.road_embeddings = None  # Cached road representations.
        # Paper Sec. 3.2, Eq. (14)-(15): hidden-state projections for road
        # logits and candidate-conditioned time increments.
        self.road_hidden_projector = nn.Linear(d, d)
        self.time_hidden_projector = nn.Linear(d, d)
        # Paper Sec. 3.2, Eq. (13) and Eq. (15): fuse each candidate road token
        # v_a^c with its deterministic candidate context g_{i,a}.
        self.road_candidate_projector = nn.Linear(d + 9, d)
        self.time_candidate_projector = nn.Linear(d + 9, d)
        self.time_increment_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def set_static_info_from_dataset(self, static_info):
        # Reuse the cache path to set static information for the current dataset.
        cached_static_info = self.trajectory_encoder.prepare_static_info(static_info, self.device)
        self.set_static_info_from_cache(cached_static_info)

    def set_static_info_from_cache(self, cached_static_info):
        # Transfer pre-cache path: switch cities by replacing static graph references already on device.
        self.trajectory_encoder.set_static_info_from_cache(cached_static_info)
        self.road_embeddings = None

    def clear_static_info(self):
        self.trajectory_encoder.clear_static_info()
        self.road_embeddings = None

    def load_tokenizer_checkpoint(self, ckpt_path, map_location=None):
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        if not isinstance(ckpt, dict) or ckpt.keys() != {"tokenizer_state", "tokenizer_cities", "protocol_metadata"}:
            raise ValueError("Expected a tokenizer_pretrain checkpoint for --tokenizer_ckpt_path. "
                             "Use --ckpt_path for a complete model.")
        metadata = ckpt["protocol_metadata"]
        cities = ckpt["tokenizer_cities"]
        if (not isinstance(metadata, dict) or metadata.get("stage") != "tokenizer_pretrain"
                or metadata.get("schema_version") != 1 or metadata.get("protocol_version") != PROTOCOL_VERSION
                or not isinstance(cities, list) or not cities
                or not all(isinstance(city, str) and city for city in cities)
                or len(cities) != len(set(cities)) or metadata.get("tokenizer_cities") != cities):
            raise ValueError(f"Invalid tokenizer pretraining metadata in {ckpt_path}")
        state = ckpt["tokenizer_state"]
        expected = self.tokenizer_state_dict()
        if not isinstance(state, dict) or state.keys() != expected.keys():
            raise ValueError(f"Tokenizer parameter names do not match the configured encoder: {ckpt_path}")
        for name, target in expected.items():
            value = state[name]
            if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Invalid tokenizer tensor for {name}: {ckpt_path}")
        self.trajectory_encoder.load_state_dict(state, strict=False)
        self.trajectory_encoder._road_bank_cache = None
        self.road_embeddings = None
        self.logger(f"[Tokenizer] Loaded road tokenizer from {ckpt_path}")
        return cities

    def freeze_tokenizer(self):
        frozen, trainable = 0, 0
        for name, param in self.trajectory_encoder.named_parameters():
            if self.is_tokenizer_param_key(name):
                param.requires_grad = False
                frozen += param.numel()
            elif param.requires_grad:
                trainable += param.numel()
        self.logger(
            f"[Tokenizer] Frozen road-tokenizer params: {frozen:,}. "
            f"Other trainable trajectory-encoder params: {trainable:,}."
        )

    def get_road_candidates(self, road_ids):
        """Get candidate next-road sets."""
        return self.trajectory_encoder.cand_mat[road_ids], self.trajectory_encoder.cand_mask[road_ids]

    def get_road_embeddings(self):
        """Compute and cache road embeddings."""
        self.road_embeddings = self.trajectory_encoder.compute_road_embeddings()
        if not self.training:
            self.logger(f"Cached full-map road segment embedding: {self.road_embeddings.shape}")

    def compute_loss(self, batch, logits, time_pred):
        """
        Teacher-forcing objective for the shared autoregressive generator.

        Paper Sec. 3.2, Eq. (16): road prediction uses the constrained
        next-token distribution and time prediction uses a regression loss.
        Paper Sec. 3.3, Eq. (17)-(20): losses are normalized at trajectory level,
        then optional OD-balanced trajectory weights are applied when supplied
        by the data loader.
        """
        labels = batch["paths"]  # (B, T)
        mask = batch["mask"]
        cand_mat, _ = self.get_road_candidates(labels)  # (B, T, M)

        # Shift mask, labels, and deltas to align targets.
        shifted_mask = shift_left(mask, PAD=0).bool()
        shifted_labels = shift_left(labels, PAD=0)
        shifted_deltas = shift_left(batch["deltas"], PAD=0)
        # --- EOS as the stopping target ---
        last_one_idx = shifted_mask.sum(dim=1).unsqueeze(1)  # (B, 1) end index after shifting.
        shifted_mask.scatter_(1, last_one_idx, 1)  # Treat terminal EOS positions as valid.
        shifted_labels.scatter_(1, last_one_idx, -1)  # Set terminal ground truth to EOS, represented by -1.
        # Trajectory-mean loss is better suited than token-mean loss for cross-city training:
        # each trajectory contributes equally, avoiding bias toward long trajectories.
        label_idx = (cand_mat == shifted_labels.unsqueeze(-1)).long().argmax(dim=-1)  # (B, T)
        masked_labels = torch.where(shifted_mask, label_idx, self.IGNORE_INDEX)  # Add IGNORE_INDEX to invalid positions by mask.
        # Spatial prediction loss: cross entropy.
        road_loss_tokens = F.cross_entropy(
            logits.view(-1, self.trajectory_encoder.max_cand_len),  # (B*T, M)
            masked_labels.view(-1),  # (B*T,)
            ignore_index=self.IGNORE_INDEX,
            reduction='none'
        ).view_as(masked_labels)
        loss_weight = batch.get("loss_weight")
        if loss_weight is None:
            loss_weight = torch.ones(labels.size(0), device=labels.device, dtype=road_loss_tokens.dtype)
        else:
            loss_weight = loss_weight.to(device=labels.device, dtype=road_loss_tokens.dtype)

        road_counts = shifted_mask.sum(dim=1).clamp(min=1)
        road_loss_traj = road_loss_tokens.sum(dim=1) / road_counts
        loss_road = (road_loss_traj * loss_weight).mean()

        # Gather the predicted time for the ground-truth candidate.
        time_pred = torch.gather(time_pred, dim=-1, index=label_idx.unsqueeze(-1)).squeeze(-1)  # (B, T) M->1
        # --- EOS as stopping target ---
        shifted_mask.scatter_(1, last_one_idx, 0)  # EOS positions do not require time prediction.
        # Time prediction loss: Smooth L1.
        time_loss_tokens = F.smooth_l1_loss(time_pred, shifted_deltas, reduction='none') * shifted_mask  # (B, T)
        time_counts = shifted_mask.sum(dim=1).clamp(min=1)
        time_loss_traj = time_loss_tokens.sum(dim=1) / time_counts  # (B,)
        loss_time = (time_loss_traj * loss_weight).mean()
        return loss_road + self.lambda_time * loss_time

    def build_candidate_context(self, road_ids, dest_road, mask, cand_mat, cand_mask):
        """
        Build deterministic candidate context g_{i,a} for every feasible next hop.

        Paper Sec. 3.2, Eq. (12)-(13): each next-road decision is restricted
        to A_i^c = N_c^+(r_i) union {EOS}, and every candidate representation
        is augmented with g_{i,a}.

        Appendix B.4, Eq. (32)-(36): g_{i,a} contains three turn-angle
        features, four route-aware statistics, and two candidate-type flags
        (EOS and destination), giving shape (B, T, M, 9).
        """
        is_eos = (cand_mat == -1) & cand_mask
        is_dest = (cand_mat == dest_road[:, None, None]) & cand_mask

        # EOS stays on the current road and adds no road length.
        is_road = cand_mat >= 0
        candidate_ids = torch.where(is_road, cand_mat, road_ids.unsqueeze(-1))
        lengths = self.trajectory_encoder.continuous_feat[:, 0]
        step_m = _distance_in_meters(lengths[road_ids])
        step_m[:, 0] = 0
        walked_m = (step_m * mask).cumsum(dim=1).unsqueeze(-1)
        candidate_m = _distance_in_meters(lengths[candidate_ids]).masked_fill(~is_road, 0)

        # Decode only the shortest-path entries used by these prefixes and candidates.
        distances = self.trajectory_encoder.dist_matrix
        eps_m = 1e-6
        od_m = _distance_in_meters(distances[road_ids[:, 0], dest_road])[:, None, None].clamp_min(eps_m)
        current_m = _distance_in_meters(distances[road_ids, dest_road[:, None]]).unsqueeze(-1)
        remaining_m = _distance_in_meters(distances[candidate_ids, dest_road[:, None, None]])
        unreachable_m = 10 * od_m
        current_m = torch.where(torch.isfinite(current_m), current_m, unreachable_m)
        remaining_m = torch.where(torch.isfinite(remaining_m), remaining_m, unreachable_m)

        remain_ratio = remaining_m / od_m
        walked_ratio = (walked_m / od_m).expand_as(remain_ratio)
        detour_delta_ratio = (walked_m + candidate_m + remaining_m) / od_m - 1
        local_detour_delta = (candidate_m + remaining_m) / current_m.clamp_min(eps_m) - 1
        local_detour_delta = local_detour_delta.masked_fill(is_eos, 0)

        route_ctx_feat = torch.stack([
            remain_ratio,
            walked_ratio,
            torch.log1p(detour_delta_ratio.clamp_min(0.0)),  # Compress long-tailed and extreme values.
            torch.log1p(local_detour_delta.clamp_min(0.0)),
            is_eos.to(remain_ratio.dtype),
            is_dest.to(remain_ratio.dtype),
        ], dim=-1)  # (B, T, M, 6)
        angle_feat = self.trajectory_encoder.cand_angle[road_ids]
        context = torch.cat([angle_feat, route_ctx_feat], dim=-1)
        valid = cand_mask & mask.bool().unsqueeze(-1)
        return context.masked_fill(~valid.unsqueeze(-1), 0)

    def forward(self, batch):
        # ------ Shared autoregressive modeling ------
        # Paper Sec. 3.2, Eq. (5)-(11): destination-prefix encoding with STRoPE.
        road_ids = batch["paths"]  # (B, T)
        out_hidden = self.trajectory_encoder(road_ids, batch['mask'], batch["dest_road"], batch["timestamps"])

        # ------ Candidate-aware constrained decoding ------
        # Paper Sec. 3.2, Eq. (12): candidate matrix is the city-specific
        # feasible action space A_i^c = N_c^+(r_i) union {EOS}.
        road_h = self.road_hidden_projector(out_hidden)  # (B, T, d)
        cand_mat, cand_mask = self.get_road_candidates(road_ids)  # (B, T, M)
        cand_emb = self.road_embeddings[cand_mat]  # (B, T, M, d)
        cand_ctx_feat = self.build_candidate_context(
            road_ids, batch["dest_road"], batch["mask"], cand_mat, cand_mask
        )
        # Paper Eq. (13): c_{i,a}^{road} = W^{road}[v_a^c; g_{i,a}].
        road_cand_input = torch.cat([cand_emb, cand_ctx_feat], dim=-1)  # (B, T, M, d+9)
        road_cand_h = self.road_candidate_projector(road_cand_input)  # (B, T, M, d)
        # Paper Eq. (14): candidate matching logits over valid actions only.
        logits = torch.einsum('BTd, BTMd -> BTM', road_h, road_cand_h)  # Dot-product logits.
        logits.masked_fill_(~cand_mask, float('-inf'))

        # ------ Candidate-conditioned travel-time increment ------
        # Paper Sec. 3.2, Eq. (15): predict delta t for each candidate.
        time_h = self.time_hidden_projector(out_hidden)[..., None, :].expand(-1, -1, cand_emb.size(2), -1)  # (B, T, 1->M, d)
        # detach(): Stop temporal loss from updating road embeddings
        time_cand_input = torch.cat([cand_emb.detach(), cand_ctx_feat], dim=-1)
        time_cand_h = self.time_candidate_projector(time_cand_input)
        time_pred = self.time_increment_head(torch.cat([time_h, time_cand_h], dim=-1)).squeeze(-1)  # (B, T, M)
        return logits, time_pred

    @torch.no_grad()
    def generate(self, start_road, dest_road, start_delta, start_timestamp, max_gen_len,
                 temperature, top_k, top_p, strategy="top-k-p", normalizer=None):
        """
        Candidate-aware constrained generation with batch parallelism.

        Paper Algorithm 3: instantiate city-specific road embeddings, encode
        the current prefix with the shared autoregressive generator, normalize
        over A_i^c, sample a road candidate, predict its
        time increment, and stop when EOS is sampled.

        Args:
            start_road: [B] origin road_id
            dest_road: [B] destination road_id
            start_delta: [B] initial time-interval delta
            start_timestamp: [B] initial Unix timestamp
            max_gen_len: maximum generation length
            temperature: sampling temperature
            top_k: candidate k value
            top_p: cumulative probability p value
            strategy: generation strategy ("greedy"/"sample"/"top-k"/"top-p"/"top-k-p")
            normalizer: delta normalizer, expected to provide denorm
        Returns:
            gen_roads, gen_deltas, finish_steps: [B, maxL], [B, maxL], [B,]
        """
        if strategy == "search":  # Search-based generation directly calls the search routine.
            return self.generate_search(start_road, dest_road, start_delta, start_timestamp, max_gen_len,
                                        temperature, top_k, top_p, normalizer=normalizer)

        B = start_road.size(0)
        # Initialize tensors.
        datatype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else start_delta.dtype
        roads = torch.full((B, max_gen_len), fill_value=-1, dtype=torch.long, device=self.device)
        deltas = torch.zeros((B, max_gen_len), dtype=datatype, device=self.device)
        timestamps = torch.zeros((B, max_gen_len), dtype=torch.long, device=self.device)

        # Origin point.
        roads[:, 0] = start_road
        deltas[:, 0] = start_delta
        timestamps[:, 0] = start_timestamp

        # Generation-finished flags and finish steps.
        finished = torch.zeros(B, dtype=torch.bool, device=self.device)
        finish_steps = torch.full((B,), max_gen_len - 1, dtype=torch.long, device=self.device)

        for t in range(1, max_gen_len):
            # ---- Sample only unfinished items ----
            if finished.all():  # Generation termination check.
                break
            active = ~finished  # Boolean mask for samples that still need generation.
            active_idx = active.nonzero(as_tuple=True)[0]  # Global indices (B_active,).

            # Build one-step input batch.
            batch = {
                "paths": roads[active, :t],  # One-step input (B_active, t).
                "timestamps": timestamps[active, :t],
                "deltas": deltas[active, :t],
                "mask": (roads[active, :t] != -1).long(),  # (B_active, t)
                "dest_road": dest_road[active]  # Destination roads.
            }

            # ---- Model forward ----
            logits, time_pred = self.forward(batch)
            # Take the last-step prediction.
            logits_step = logits[:, -1, :]  # [B_active, M]
            next_delta = time_pred[:, -1]  # [B_active, M]
            # Next-hop candidate road set.
            cand_mat, _ = self.get_road_candidates(roads[active, t - 1])  # (B_active, M)

            # Algorithm 3, line 11: sample from the constrained distribution
            # using temperature, top-k filtering, and nucleus filtering.
            next_road_idx_active = select_next_token(logits_step, temperature, top_k, top_p, strategy)
            idx_active = next_road_idx_active.view(-1, 1)  # (B_active, 1) view only.
            next_road_active = torch.gather(cand_mat, dim=1, index=idx_active).squeeze(1)  # (B_active,)

            # Algorithm 3, line 15: use the selected candidate's predicted time increment.
            next_delta_active = torch.gather(next_delta, dim=1, index=idx_active).squeeze(1)  # (B_active,)
            # Denormalize for temporal-cycle features; clamp to at least 1 second.
            next_delta_denorm = torch.expm1(normalizer.denorm(next_delta_active.float())).clamp(min=1.0).long()
            # Update timestamp/cycle.
            next_timestamp = timestamps[active, t - 1] + next_delta_denorm  # (B_active,)

            # ---- Write back sequences for active samples only ----
            roads[active, t] = next_road_active
            deltas[active, t] = next_delta_active
            timestamps[active, t] = next_timestamp

            # Check EOS stopping condition and update.
            newly_finished = next_road_active == -1  # (B_active,) -1 is EOS; only EOS stops generation.
            finish_steps[active_idx[newly_finished]] = t - 1  # EOS is not part of the route sequence.
            finished[active_idx[newly_finished]] = True

        return roads, deltas, finish_steps  # Used as mask information downstream.

    @torch.no_grad()
    def generate_search(self, start_road, dest_road, start_delta, start_timestamp, max_gen_len,
                        temperature=1.0, top_k=0, top_p=0.0, strategy="top-k-p", normalizer=None,
                        max_expand=1000):
        B = start_road.size(0)
        device = self.device

        roads = torch.full((B, max_gen_len), fill_value=-1, dtype=torch.long, device=device)
        deltas = torch.zeros((B, max_gen_len), dtype=start_delta.dtype, device=device)
        timestamps = torch.zeros((B, max_gen_len), dtype=torch.long, device=device)
        finish_steps = torch.full((B,), max_gen_len - 1, dtype=torch.long, device=device)

        for b in tqdm(range(B)):
            pq = []
            counter = 0
            dest = int(dest_road[b].item())
            init_roads = [int(start_road[b].item())]
            init_deltas = [float(start_delta[b].item())]
            init_timestamps = [int(start_timestamp[b].item())]
            init_logprob = 0.0
            heapq.heappush(pq, (-init_logprob, counter, (init_roads, init_deltas, init_timestamps, init_logprob)))
            counter += 1

            path_roads, path_deltas, path_timestamps = init_roads, init_deltas, init_timestamps
            expanded = 0
            found_path = None

            while pq:
                _, _, (path_roads, path_deltas, path_timestamps, path_logprob) = heapq.heappop(pq)
                expanded += 1
                if expanded > max_expand:
                    break
                if len(path_roads) >= max_gen_len:
                    continue

                cand_ids = self.trajectory_encoder.cand_mat[path_roads[-1]]
                cand_mask = self.trajectory_encoder.cand_mask[path_roads[-1]]
                if not cand_mask.any().item():
                    continue

                L = len(path_roads)
                batch = {
                    "paths": torch.tensor(path_roads, dtype=torch.long, device=device).view(1, L),
                    "timestamps": torch.tensor(path_timestamps, dtype=torch.long, device=device).view(1, L),
                    "deltas": torch.tensor(path_deltas, dtype=torch.float32, device=device).view(1, L),
                    "mask": torch.ones((1, L), dtype=torch.long, device=device),
                    "dest_road": torch.tensor([dest], dtype=torch.long, device=device)
                }

                logits, time_pred = self.forward(batch)
                logits_step = logits[0, -1, :]
                time_step = time_pred[0, -1]
                logits_step_masked = logits_step.clone()
                logits_step_masked[~cand_mask.to(device)] = float('-inf')
                logp = F.log_softmax(logits_step_masked, dim=-1)

                valid_indices = torch.nonzero(cand_mask, as_tuple=True)[0]
                for idx in valid_indices.tolist():
                    cand_road = int(cand_ids[idx].item())
                    logpi = float(logp[idx].cpu().item())
                    if math.isinf(logpi) and logpi < 0:
                        continue
                    new_logprob = path_logprob + logpi
                    norm_delta = float(time_step[idx].cpu().item())
                    denorm_sec = int(
                        torch.expm1(normalizer.denorm(torch.tensor(norm_delta, device=device))).clamp(min=1.0).item()
                    )
                    new_timestamp = path_timestamps[-1] + denorm_sec

                    new_roads = path_roads + [cand_road]
                    new_deltas = path_deltas + [norm_delta]
                    new_timestamps = path_timestamps + [new_timestamp]
                    if cand_road == dest:
                        found_path = (new_roads, new_deltas, new_timestamps)
                        break
                    if cand_road != -1:
                        heapq.heappush(
                            pq,
                            (-new_logprob, counter, (new_roads, new_deltas, new_timestamps, new_logprob))
                        )
                        counter += 1

                if found_path is not None:
                    break

            if found_path is not None:
                path_roads, path_deltas, path_timestamps = found_path

            L = min(len(path_roads), max_gen_len)
            roads[b, :L] = torch.tensor(path_roads[:L], dtype=torch.long, device=device)
            deltas[b, :L] = torch.tensor(path_deltas[:L], dtype=deltas.dtype, device=device)
            timestamps[b, :L] = torch.tensor(path_timestamps[:L], dtype=torch.long, device=device)
            finish_steps[b] = path_roads.index(dest) if dest in path_roads else L - 1

        return roads, deltas, finish_steps

    @property
    def device(self):
        return next(self.parameters()).device
